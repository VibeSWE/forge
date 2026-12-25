#!/bin/sh
# Self-hosts Forge through a verified Stage 2 native PGO pipeline for one
# toolchain and host target:
#
#   Stage 1 (LLVM)     -> bootstrap librustc_codegen_forge.{dylib,so}
#   Stage 2-gen (PGO)  -> instrumented plugin (+ bin/forge when BUILD_FORGE_BIN=1)
#                         with FORGE_LTO=1, FORGE_DYLIB_LTO=1, FORGE_DYLIB_EXPORTS
#   Training workload  -> deterministic release compile + CLI workload -> merged.fprof
#   Stage 2-use (PGO)  -> final optimized release plugin (+ bin/forge)
#   Sanity & smoke     -> log checks, export count, cold sections, unwind execution
#
# Required environment:
#   TOOLCHAIN        rustc toolchain name (e.g. nightly-2026-11-13, 1.101.0, 1.100.1, 1.99.1)
#   TARGET           host target triple (aarch64-apple-darwin,
#                    x86_64-unknown-linux-gnu, aarch64-unknown-linux-gnu)
#   OUT_DIR          directory receiving ONLY final release artifact(s)
#
# Optional environment:
#   BUILD_FORGE_BIN  1 to also build bin/forge (default 0)
#   RUSTC_BOOTSTRAP  1 for stable toolchains (1.101.0, 1.100.1, 1.99.1)
#   FORGE_BUILD_TAG / FORGE_BUILD_CHANNEL / FORGE_BUILD_SHA
#   WORK_DIR         scratch directory (auto-created and removed unless KEEP_WORK=1)
#   KEEP_WORK        1 to preserve WORK_DIR after completion (default 0)
#   CARGO / RUSTC / PYTHON
set -eu

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd -P)
ROOT=$(cd "$SCRIPT_DIR/../.." && pwd -P)

: "${TOOLCHAIN:?TOOLCHAIN is required}"
: "${TARGET:?TARGET is required}"
: "${OUT_DIR:?OUT_DIR is required}"

BUILD_FORGE_BIN=${BUILD_FORGE_BIN:-0}
KEEP_WORK=${KEEP_WORK:-0}
CARGO=${CARGO:-cargo}
RUSTC=${RUSTC:-rustc}
PYTHON=${PYTHON:-python3}
EXPORTS=${FORGE_DYLIB_EXPORTS:-__rustc_codegen_backend,rust_metadata_*}

case "$TARGET" in
    aarch64-apple-darwin)
        PLUGIN=librustc_codegen_forge.dylib
        OBJ_FORMAT=macho
        EXPORT_BACKEND=___rustc_codegen_backend
        EXPORT_META_PREFIX=_rust_metadata_rustc_codegen_forge_
        ;;
    x86_64-unknown-linux-gnu|aarch64-unknown-linux-gnu)
        PLUGIN=librustc_codegen_forge.so
        OBJ_FORMAT=elf
        EXPORT_BACKEND=__rustc_codegen_backend
        EXPORT_META_PREFIX=rust_metadata_rustc_codegen_forge_
        ;;
    *)
        echo "build-stage2-pgo.sh: unsupported self-host target '$TARGET'" >&2
        exit 1
        ;;
esac

if [ "${RUSTC_BOOTSTRAP:-}" = "1" ]; then
    export RUSTC_BOOTSTRAP=1
else
    unset RUSTC_BOOTSTRAP
fi

# Isolate from caller environment so LTO/PGO flags are strictly controlled per stage.
unset RUSTFLAGS FORGE_LTO FORGE_DYLIB_LTO FORGE_DYLIB_EXPORTS \
    FORGE_PGO_GEN FORGE_PGO_USE FORGE_PGO_GEN_OUT FORGE_PGO_ATOMIC \
    FORGE_TIME FORGE_CODEGEN_THREADS __FORGE_LTO_CACHE __FORGE_LTO_CACHE_ID __FORGE_LAZY_LIB

mkdir -p "$OUT_DIR"
OUT_DIR=$(cd "$OUT_DIR" && pwd -P)

if [ -n "${WORK_DIR:-}" ]; then
    mkdir -p "$WORK_DIR"
    WORK_DIR=$(cd "$WORK_DIR" && pwd -P)
else
    WORK_DIR=$(mktemp -d "${TMPDIR:-/tmp}/forge-stage2-pgo.XXXXXX")
    WORK_DIR=$(cd "$WORK_DIR" && pwd -P)
fi

cleanup() {
    if [ "$KEEP_WORK" != "1" ]; then
        rm -rf "$WORK_DIR"
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

say() {
    printf '[stage2-pgo %s %s] %s\n' "$TOOLCHAIN" "$TARGET" "$*"
}

die() {
    printf '[stage2-pgo %s %s] ERROR: %s\n' "$TOOLCHAIN" "$TARGET" "$*" >&2
    exit 1
}

# Portable hex-to-decimal ELF `.text.unlikely*` section size sum without GNU awk `strtonum`.
elf_unlikely_bytes_py() {
    "$PYTHON" - "$@" <<'PY'
import subprocess, sys

total = 0
for path in sys.argv[1:]:
    out = subprocess.check_output(["readelf", "-SW", path], text=True)
    for line in out.splitlines():
        s = line.strip()
        if not s.startswith("["):
            continue
        rb = s.find("]")
        if rb == -1:
            continue
        fields = s[rb + 1:].split()
        if len(fields) >= 5 and (fields[0] == ".text.unlikely" or fields[0].startswith(".text.unlikely.")):
            total += int(fields[4], 16)
print(total)
PY
}

cd "$ROOT"

# ---------------------------------------------------------------------------
# Stage 1: Bootstrap plugin with standard LLVM
# ---------------------------------------------------------------------------
say "Stage 1: building bootstrap $PLUGIN with LLVM"
CARGO_TARGET_DIR="$WORK_DIR/stage1" \
    "$CARGO" "+$TOOLCHAIN" build --release --locked -p rustc_codegen_forge
STAGE1_PLUGIN="$WORK_DIR/stage1-plugin/$PLUGIN"
mkdir -p "$WORK_DIR/stage1-plugin"
cp "$WORK_DIR/stage1/release/$PLUGIN" "$STAGE1_PLUGIN"
rm -rf "$WORK_DIR/stage1"

# ---------------------------------------------------------------------------
# Stage 2-gen: Build PGO-instrumented plugin (+ bin/forge) with Stage 1 Forge
# ---------------------------------------------------------------------------
PROF_RAW_DIR="$WORK_DIR/prof-raw"
PROF_MERGED="$WORK_DIR/merged.fprof"
mkdir -p "$PROF_RAW_DIR"

say "Stage 2-gen: building PGO-instrumented artifacts with Stage 1 Forge"
GEN_LOG="$WORK_DIR/stage2-gen.log"
if [ "$BUILD_FORGE_BIN" = "1" ]; then
    set -- -p forge-tool -p rustc_codegen_forge
else
    set -- -p rustc_codegen_forge
fi
if ! env \
    RUSTFLAGS="-Zcodegen-backend=$STAGE1_PLUGIN" \
    CARGO_TARGET_DIR="$WORK_DIR/stage2-gen" \
    FORGE_LTO=1 \
    FORGE_DYLIB_LTO=1 \
    FORGE_DYLIB_EXPORTS="$EXPORTS" \
    FORGE_PGO_GEN="$PROF_RAW_DIR" \
    FORGE_TIME=1 \
    "$CARGO" "+$TOOLCHAIN" build --release --locked "$@" >"$GEN_LOG" 2>&1
then
    cat "$GEN_LOG" >&2
    die "Stage 2-gen build failed"
fi
grep -E "whole program|pgo-gen:|Finished" "$GEN_LOG" || true

mkdir -p "$WORK_DIR/stage2-gen-bin"
GEN_PLUGIN="$WORK_DIR/stage2-gen-bin/$PLUGIN"
cp "$WORK_DIR/stage2-gen/release/$PLUGIN" "$GEN_PLUGIN"
GEN_FORGE=""
if [ "$BUILD_FORGE_BIN" = "1" ]; then
    GEN_FORGE="$WORK_DIR/stage2-gen-bin/forge"
    cp "$WORK_DIR/stage2-gen/release/forge" "$GEN_FORGE"
    chmod 755 "$GEN_FORGE"
fi
rm -rf "$WORK_DIR/stage2-gen"

# ---------------------------------------------------------------------------
# Deterministic Training Workload
# ---------------------------------------------------------------------------
# Wipe any stray `.fprof` written by build scripts during Stage 2-gen so the
# merged profile comes strictly from the deterministic training workload.
rm -rf "$PROF_RAW_DIR"
mkdir -p "$PROF_RAW_DIR"

if [ "$BUILD_FORGE_BIN" = "1" ]; then
    say "Training: exercising Stage 2-gen bin/forge IR driver and Cargo wrapper"
    TRAIN_CLI="$WORK_DIR/train-cli"
    mkdir -p "$TRAIN_CLI"
    FORGE_PGO_GEN_OUT="$PROF_RAW_DIR" "$GEN_FORGE" --forge-version >/dev/null
    FORGE_PGO_GEN_OUT="$PROF_RAW_DIR" "$GEN_FORGE" gen "$TRAIN_CLI/gen400.fir" 400 >/dev/null
    FORGE_PGO_GEN_OUT="$PROF_RAW_DIR" "$GEN_FORGE" gen "$TRAIN_CLI/gen60big.fir" 60 --big >/dev/null
    FORGE_PGO_GEN_OUT="$PROF_RAW_DIR" FORGE_CODEGEN_THREADS=1 \
        "$GEN_FORGE" compile "$TRAIN_CLI/gen400.fir" -O2 -o "$TRAIN_CLI/gen400.O2.o" >/dev/null
    FORGE_PGO_GEN_OUT="$PROF_RAW_DIR" FORGE_CODEGEN_THREADS=1 \
        "$GEN_FORGE" compile "$TRAIN_CLI/gen400.fir" -O3 -o "$TRAIN_CLI/gen400.O3.o" >/dev/null
    FORGE_PGO_GEN_OUT="$PROF_RAW_DIR" FORGE_CODEGEN_THREADS=1 \
        "$GEN_FORGE" compile "$TRAIN_CLI/gen60big.fir" -O3 -o "$TRAIN_CLI/gen60big.O3.o" >/dev/null

    FORGE_HOME="$TRAIN_CLI/forge-home" \
        FORGE_STORE="$TRAIN_CLI/forge-store" \
        FORGE_PGO_GEN_OUT="$PROF_RAW_DIR" \
        "$GEN_FORGE" setup --backend "$GEN_PLUGIN" >/dev/null
    FORGE_HOME="$TRAIN_CLI/forge-home" \
        FORGE_STORE="$TRAIN_CLI/forge-store" \
        FORGE_PGO_GEN_OUT="$PROF_RAW_DIR" \
        PATH="$TRAIN_CLI/forge-home/bin:$PATH" \
        "$TRAIN_CLI/forge-home/bin/forge" doctor >/dev/null
    FORGE_HOME="$TRAIN_CLI/forge-home" \
        FORGE_STORE="$TRAIN_CLI/forge-store" \
        FORGE_PGO_GEN_OUT="$PROF_RAW_DIR" \
        FORGE_CODEGEN_THREADS=1 \
        "$TRAIN_CLI/forge-home/bin/forge" "+$TOOLCHAIN" build --release --locked --no-store \
            -p forge-ir --target-dir "$TRAIN_CLI/forge-ir-target"
    rm -rf "$TRAIN_CLI"
fi

say "Training: compiling workspace crates in --release with Stage 2-gen plugin"
env \
    RUSTFLAGS="-Zcodegen-backend=$GEN_PLUGIN" \
    CARGO_TARGET_DIR="$WORK_DIR/train-target" \
    FORGE_LTO=1 \
    FORGE_CODEGEN_THREADS=1 \
    FORGE_PGO_GEN_OUT="$PROF_RAW_DIR" \
    "$CARGO" "+$TOOLCHAIN" build --release --locked \
        -p forge-opt -p forge-codegen -p forge-aarch64 -p forge-x86_64 -p forge-tool

rm -rf "$WORK_DIR/train-target" "$WORK_DIR/stage2-gen-bin"

say "Training: merging and verifying .fprof profiles"
"$PYTHON" "$SCRIPT_DIR/merge-fprof.py" "$PROF_RAW_DIR" "$PROF_MERGED"
rm -rf "$PROF_RAW_DIR"
[ -s "$PROF_MERGED" ] || die "merged profile $PROF_MERGED is missing or empty"

# ---------------------------------------------------------------------------
# Stage 2-use: Build final PGO-optimized release artifacts with Stage 1 Forge
# ---------------------------------------------------------------------------
say "Stage 2-use: building final PGO release artifacts"
USE_LOG="$WORK_DIR/stage2-use.log"
USE_RUSTFLAGS="-Zcodegen-backend=$STAGE1_PLUGIN"
if [ "$OBJ_FORMAT" = "elf" ]; then
    # Keep object files inside the scratch target dir so ELF cold-section checks
    # remain verifiable even when ld.bfd merges `.text.unlikely.*` into `.text`.
    USE_RUSTFLAGS="$USE_RUSTFLAGS -C save-temps"
fi

if [ "$BUILD_FORGE_BIN" = "1" ]; then
    set -- -p forge-tool -p rustc_codegen_forge
else
    set -- -p rustc_codegen_forge
fi
if ! env \
    RUSTFLAGS="$USE_RUSTFLAGS" \
    CARGO_TARGET_DIR="$WORK_DIR/stage2-use" \
    FORGE_LTO=1 \
    FORGE_DYLIB_LTO=1 \
    FORGE_DYLIB_EXPORTS="$EXPORTS" \
    FORGE_PGO_USE="$PROF_MERGED" \
    FORGE_TIME=1 \
    "$CARGO" "+$TOOLCHAIN" build --release --locked "$@" >"$USE_LOG" 2>&1
then
    cat "$USE_LOG" >&2
    die "Stage 2-use build failed"
fi
grep -E "whole program|pgo:|Finished" "$USE_LOG" || true

FINAL_PLUGIN="$OUT_DIR/$PLUGIN"
cp "$WORK_DIR/stage2-use/release/$PLUGIN" "$FINAL_PLUGIN"
chmod 644 "$FINAL_PLUGIN"

FINAL_FORGE=""
if [ "$BUILD_FORGE_BIN" = "1" ]; then
    FINAL_FORGE="$OUT_DIR/forge"
    cp "$WORK_DIR/stage2-use/release/forge" "$FINAL_FORGE"
    chmod 755 "$FINAL_FORGE"
fi

# ---------------------------------------------------------------------------
# Release Sanity & Smoke Gates
# ---------------------------------------------------------------------------
say "Gate 1: verifying Stage 2-use LTO export & PGO match diagnostics"
grep -Eq 'dylib exporting 2([^0-9]|$)' "$USE_LOG" \
    || die "expected 'dylib exporting 2' in Stage 2-use build log"
if grep -q "FORGE_DYLIB_EXPORTS: pattern" "$USE_LOG"; then
    grep "FORGE_DYLIB_EXPORTS: pattern" "$USE_LOG" >&2 || true
    die "unmatched FORGE_DYLIB_EXPORTS pattern warning in Stage 2-use build log"
fi
"$PYTHON" - "$USE_LOG" "$BUILD_FORGE_BIN" <<'PY'
import re, sys

log = open(sys.argv[1], encoding="utf-8", errors="replace").read()
want_modules = 2 if sys.argv[2] == "1" else 1
matches = re.findall(r"\[forge\] pgo: matched (\d+)/(\d+) fns \((\d+) hot, (\d+) cold, (\d+) mismatched\)", log)
if not matches:
    raise SystemExit("missing '[forge] pgo: matched ...' lines in Stage 2-use log")
whole_prog = [tuple(int(x) for x in m) for m in matches if int(m[1]) >= 10000]
if len(whole_prog) < want_modules:
    raise SystemExit(
        f"expected at least {want_modules} whole-program PGO module(s) (>=10000 fns), got {whole_prog}"
    )
for matched, total, hot, cold, mismatched in whole_prog:
    rate = matched / total
    if rate < 0.95 or hot <= 0 or cold <= 0:
        raise SystemExit(
            f"whole-program PGO match too low: {matched}/{total} ({rate:.1%}, {hot} hot, {cold} cold, {mismatched} mismatched)"
        )
    print(f"pgo-gate: matched {matched}/{total} fns ({rate:.1%}, {hot} hot, {cold} cold, {mismatched} mismatched)")
PY

say "Gate 2: verifying exported symbol contract on $FINAL_PLUGIN"
EXPORTS_LIST="$WORK_DIR/exports.txt"
if [ "$OBJ_FORMAT" = "macho" ]; then
    nm -gU "$FINAL_PLUGIN" | awk 'NF >= 3 { print $3 }' | sort >"$EXPORTS_LIST"
else
    nm -D --defined-only "$FINAL_PLUGIN" | awk 'NF >= 3 { print $3 }' | sort >"$EXPORTS_LIST"
fi
EXPORT_COUNT=$(wc -l < "$EXPORTS_LIST" | tr -d ' ')
if [ "$EXPORT_COUNT" -ne 2 ]; then
    cat "$EXPORTS_LIST" >&2
    die "expected exactly 2 exported symbols in $FINAL_PLUGIN, got $EXPORT_COUNT"
fi
grep -qx "$EXPORT_BACKEND" "$EXPORTS_LIST" \
    || { cat "$EXPORTS_LIST" >&2; die "missing $EXPORT_BACKEND export"; }
grep -q "^$EXPORT_META_PREFIX" "$EXPORTS_LIST" \
    || { cat "$EXPORTS_LIST" >&2; die "missing ${EXPORT_META_PREFIX}* export"; }
say "export-gate: ok ($EXPORT_COUNT exports: $EXPORT_BACKEND + ${EXPORT_META_PREFIX}*)"

say "Gate 3: verifying non-empty PGO cold section and outlined .cold. symbols"
if [ "$OBJ_FORMAT" = "macho" ]; then
    COLD_BYTES=$(size -m "$FINAL_PLUGIN" | awk '/Section __text_cold:/ { print $3; exit }')
    [ -n "$COLD_BYTES" ] && [ "$COLD_BYTES" -gt 0 ] \
        || die "expected non-empty __text_cold section in $FINAL_PLUGIN (got '${COLD_BYTES:-0}')"
    COLD_SYMS=$(nm "$FINAL_PLUGIN" | grep -c '\.cold\.' || true)
    [ "$COLD_SYMS" -gt 0 ] \
        || die "expected outlined .cold. symbols in $FINAL_PLUGIN"
    say "cold-gate: ok ($PLUGIN __text_cold=$COLD_BYTES bytes, .cold. syms=$COLD_SYMS)"
    if [ "$BUILD_FORGE_BIN" = "1" ]; then
        FORGE_COLD_BYTES=$(size -m "$FINAL_FORGE" | awk '/Section __text_cold:/ { print $3; exit }')
        [ -n "$FORGE_COLD_BYTES" ] && [ "$FORGE_COLD_BYTES" -gt 0 ] \
            || die "expected non-empty __text_cold section in $FINAL_FORGE (got '${FORGE_COLD_BYTES:-0}')"
        FORGE_COLD_SYMS=$(nm "$FINAL_FORGE" | grep -c '\.cold\.' || true)
        [ "$FORGE_COLD_SYMS" -gt 0 ] \
            || die "expected outlined .cold. symbols in $FINAL_FORGE"
        say "cold-gate: ok (bin/forge __text_cold=$FORGE_COLD_BYTES bytes, .cold. syms=$FORGE_COLD_SYMS)"
    fi
else
    COLD_BYTES=$(elf_unlikely_bytes_py "$FINAL_PLUGIN")
    if [ "$COLD_BYTES" -gt 0 ]; then
        say "cold-gate: ok ($PLUGIN .text.unlikely=$COLD_BYTES bytes)"
    else
        # Both GNU ld.bfd (2.42) and LLD (18) merge `.text.unlikely.*` into
        # `.text` while keeping cold subsections grouped separately; verify the
        # saved Stage 2-use `.rcgu.o` files. Cargo's build-dir layout differs
        # across toolchains (`deps/` on 1.99.1 vs `build/<pkg>/<hash>/out/` on
        # 1.100.1+/nightly), so locate the saved objects recursively.
        OBJ_COLD_BYTES=0
        set -f
        # shellcheck disable=SC2046
        set -- $(find "$WORK_DIR/stage2-use/release" -type f -name '*rustc_codegen_forge*.rcgu.o')
        set +f
        if [ "$#" -gt 0 ]; then
            OBJ_COLD_BYTES=$(elf_unlikely_bytes_py "$@")
        fi
        [ "$OBJ_COLD_BYTES" -gt 0 ] \
            || die "expected non-empty .text.unlikely section in $FINAL_PLUGIN or its Stage 2-use .o files"
        say "cold-gate: ok (Stage 2-use .o .text.unlikely.*=$OBJ_COLD_BYTES bytes)"
    fi
    COLD_SYMS=$(readelf -sW "$FINAL_PLUGIN" | grep -c '\.cold\.' || true)
    [ "$COLD_SYMS" -gt 0 ] \
        || die "expected outlined .cold. symbols in $FINAL_PLUGIN"
    say "cold-gate: ok ($PLUGIN .cold. syms=$COLD_SYMS)"
    if [ "$BUILD_FORGE_BIN" = "1" ]; then
        FORGE_COLD_SYMS=$(readelf -sW "$FINAL_FORGE" | grep -c '\.cold\.' || true)
        [ "$FORGE_COLD_SYMS" -gt 0 ] \
            || die "expected outlined .cold. symbols in $FINAL_FORGE"
        say "cold-gate: ok (bin/forge .cold. syms=$FORGE_COLD_SYMS)"
    fi
fi

# Reclaim Stage 2-use build tree before running smoke tests.
rm -rf "$WORK_DIR/stage2-use" "$WORK_DIR/stage1-plugin" "$PROF_MERGED"

say "Gate 4: compiling and executing Rust smoke binary (including panic=unwind)"
SMOKE_DIR="$WORK_DIR/smoke"
mkdir -p "$SMOKE_DIR"
cat > "$SMOKE_DIR/smoke.rs" <<'RS'
use std::sync::atomic::{AtomicUsize, Ordering};

static DROPS: AtomicUsize = AtomicUsize::new(0);

struct Guard(u64);
impl Drop for Guard {
    fn drop(&mut self) {
        DROPS.fetch_add(self.0 as usize, Ordering::SeqCst);
    }
}

#[inline(never)]
fn hot_hash(n: u64) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for i in 0..n {
        h ^= i.wrapping_mul(0x9e3779b97f4a7c15);
        h = h.rotate_left(13).wrapping_mul(0x100000001b3);
    }
    h
}

#[inline(never)]
fn trigger_unwind(depth: u64) -> u64 {
    let _g = Guard(depth);
    if depth == 0 {
        panic!("expected smoke unwind");
    }
    trigger_unwind(depth - 1)
}

fn main() {
    std::panic::set_hook(Box::new(|_| {}));
    let h = hot_hash(10_000);
    let caught = std::panic::catch_unwind(|| trigger_unwind(4)).is_err();
    let drops = DROPS.load(Ordering::SeqCst);
    assert!(caught, "catch_unwind must catch panic");
    assert_eq!(drops, 10, "expected 4+3+2+1+0=10 drop weight, got {drops}");
    println!("smoke_ok hash={h:#018x} drops={drops}");
}
RS

"$RUSTC" "+$TOOLCHAIN" --edition=2021 -O -C panic=unwind \
    -Zcodegen-backend="$FINAL_PLUGIN" \
    "$SMOKE_DIR/smoke.rs" -o "$SMOKE_DIR/smoke_bin"
SMOKE_OUT=$("$SMOKE_DIR/smoke_bin")
case "$SMOKE_OUT" in
    smoke_ok\ hash=0x*\ drops=10) say "smoke-gate: ok ($SMOKE_OUT)" ;;
    *) die "unexpected smoke binary output: $SMOKE_OUT" ;;
esac

if [ "$BUILD_FORGE_BIN" = "1" ]; then
    "$FINAL_FORGE" --forge-version >/dev/null
    "$FINAL_FORGE" gen "$SMOKE_DIR/smoke.fir" 40 >/dev/null
    "$FINAL_FORGE" compile "$SMOKE_DIR/smoke.fir" -O3 -o "$SMOKE_DIR/smoke.o" >/dev/null
    [ -s "$SMOKE_DIR/smoke.o" ] || die "Stage 2 PGO bin/forge produced empty smoke.o"
    say "smoke-gate: ok (bin/forge gen+compile -O3)"
fi

say "Gate 5: verifying no .fprof files leaked into $OUT_DIR"
LEAKED=$(find "$OUT_DIR" -name '*.fprof' -print)
[ -z "$LEAKED" ] || die "leaked .fprof file(s) in $OUT_DIR: $LEAKED"

say "SUCCESS: Stage 2 PGO artifacts ready in $OUT_DIR"
