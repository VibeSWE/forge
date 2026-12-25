#!/bin/sh
# AVX512-VBMI byte permutes and multishift (#1188). tests/rust/x86_avx512_vbmi.rs
# checks every form against a scalar model and prints a digest of the results.
# Forge masks AVX512-VBMI in CPUID, so its builds run with --emulated
# (tests/x86_host.sh): the default build lowers the intrinsics to `vpermb`,
# `vpermi2b` and `vpmultishiftqb` and runs where the CPU has AVX512-VBMI and
# AVX512-VL; the FORGE_NO_V512=1 build models them and runs on any CPU. On a
# CPU with both, LLVM's build (the real instructions, found by detection) and
# both of Forge's must print the same digest.
#
# RUNNER runs the binaries; HOST_AVX512=1 or 0 overrides the host check.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
TOOLCHAIN=${FORGE_TOOLCHAIN:-$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")}
PLUGIN=${PLUGIN:-$ROOT/target-plugin/release/librustc_codegen_forge.dylib}
OUT=${OUT:-$ROOT/target-tests/x86-avx512-vbmi}
TARGET=${TARGET:-x86_64-apple-darwin}
RUSTC=${RUSTC:-$(command -v rustc || printf '%s/.cargo/bin/rustc' "$HOME")}
RUNNER=${RUNNER:-}
SRC=$ROOT/tests/rust/x86_avx512_vbmi.rs
. "$ROOT/tests/x86_host.sh"
mkdir -p "$OUT"

full=0
if host_has avx512vbmi avx512vl; then
    full=1
fi
emulated=
if [ "$full" = 1 ]; then
    emulated=--emulated
fi

digest() {
    sed -n 's/.* digest=\([0-9a-f]*\)$/\1/p' "$1"
}

for opt in ${OPTS:-0 1 2 3}; do
    # shellcheck disable=SC2086
    "$RUSTC" "+$TOOLCHAIN" --edition=2021 --target "$TARGET" -Copt-level="$opt" ${RUSTFLAGS_EXTRA:-} \
        "$SRC" -o "$OUT/llvm-$opt"
    # shellcheck disable=SC2086
    "$RUSTC" "+$TOOLCHAIN" --edition=2021 --target "$TARGET" -Copt-level="$opt" ${RUSTFLAGS_EXTRA:-} \
        "-Zcodegen-backend=$PLUGIN" "$SRC" -o "$OUT/forge-$opt"
    # shellcheck disable=SC2086
    FORGE_NO_V512=1 "$RUSTC" "+$TOOLCHAIN" --edition=2021 --target "$TARGET" -Copt-level="$opt" ${RUSTFLAGS_EXTRA:-} \
        "-Zcodegen-backend=$PLUGIN" "$SRC" -o "$OUT/forge-nov512-$opt"

    $RUNNER "$OUT/llvm-$opt" > "$OUT/llvm-$opt.txt"
    # shellcheck disable=SC2086 # $emulated is empty or one word
    $RUNNER "$OUT/forge-$opt" $emulated > "$OUT/forge-$opt.txt"
    $RUNNER "$OUT/forge-nov512-$opt" --emulated > "$OUT/forge-nov512-$opt.txt"
    echo "x86 AVX512-VBMI $TARGET O$opt: LLVM $(cat "$OUT/llvm-$opt.txt")"
    echo "x86 AVX512-VBMI $TARGET O$opt: Forge $(cat "$OUT/forge-$opt.txt")"
    echo "x86 AVX512-VBMI $TARGET O$opt: Forge without V512 $(cat "$OUT/forge-nov512-$opt.txt")"
    if ! grep -q '512=1 vl=1' "$OUT/forge-nov512-$opt.txt"; then
        echo "the FORGE_NO_V512=1 build did not run every group at O$opt" >&2
        exit 1
    fi
    if [ "$full" = 1 ]; then
        if ! grep -q '512=1 vl=1' "$OUT/llvm-$opt.txt"; then
            echo "LLVM's build did not run every group at O$opt" >&2
            exit 1
        fi
        for build in forge forge-nov512; do
            if [ "$(digest "$OUT/llvm-$opt.txt")" != "$(digest "$OUT/$build-$opt.txt")" ]; then
                echo "$build differs from LLVM at O$opt" >&2
                exit 1
            fi
        done
    fi
done

# Each intrinsic is one instruction at each width in the default build, which
# never calls `abort`; without V512 there is no VBMI instruction and no `zmm`.
if command -v objdump >/dev/null 2>&1; then
    for build in forge-2 forge-nov512-2; do
        objdump -d -M intel "$OUT/$build" > "$OUT/$build.asm" 2>/dev/null \
            || objdump -d --x86-asm-syntax=intel "$OUT/$build" > "$OUT/$build.asm"
        own_asm "$OUT/$build.asm" x86_avx512_vbmi > "$OUT/$build.own.asm"
    done
    for reg in zmm ymm xmm; do
        for op in vpermb 'vperm[it]2b' vpmultishiftqb; do
            if ! grep -Eq "[[:space:]]$op[[:space:]]+$reg" "$OUT/forge-2.own.asm"; then
                echo "expected $op $reg in $OUT/forge-2.own.asm" >&2
                exit 1
            fi
        done
    done
    for build in forge-2 forge-nov512-2; do
        own_asm "$OUT/$build.asm" vbmi_shuffle_four_planes > "$OUT/$build.four-planes.asm"
    done
    if ! grep -Eq '[[:space:]]vperm[it]2b[[:space:]]+zmm' "$OUT/forge-2.four-planes.asm"; then
        echo "expected zmm VBMI permute in the generic four-plane shuffle" >&2
        exit 1
    fi
    if grep -Eq 'vperm[it]2b|zmm' "$OUT/forge-nov512-2.four-planes.asm"; then
        echo "unexpected VBMI permute or zmm in the fallback four-plane shuffle" >&2
        exit 1
    fi
    if grep -Eq 'vpermb|vperm[it]2b|vpmultishiftqb|zmm' "$OUT/forge-nov512-2.own.asm"; then
        echo "unexpected VBMI instruction or zmm in $OUT/forge-nov512-2.own.asm" >&2
        exit 1
    fi
    for build in forge-2 forge-nov512-2; do
        if grep -Eq 'call.*<_?abort' "$OUT/$build.own.asm"; then
            echo "unexpected abort call in $OUT/$build.own.asm" >&2
            exit 1
        fi
    done
    echo "x86 AVX512-VBMI disassembly check: OK"
fi
