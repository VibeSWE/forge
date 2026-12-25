#!/bin/sh
# AArch64 pairwise long adds, absolute differences and pairwise reductions
# compared with LLVM and scalar models, and checked to be native instructions.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
# The plugin links against the pinned nightly's rustc (rust-toolchain.toml), not whatever `nightly` is today.
TOOLCHAIN=${FORGE_TOOLCHAIN:-$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")}
PLUGIN=${PLUGIN:-$ROOT/target-plugin/release/librustc_codegen_forge.dylib}
OUT=$(mktemp -d "${TMPDIR:-/tmp}/forge-neon-pairwise.XXXXXX")
trap 'rm -rf "$OUT"' EXIT HUP INT TERM
TARGET=${TARGET:-aarch64-apple-darwin}
RUSTC_BIN=${RUSTC_BIN:-$([ -x "$HOME/.cargo/bin/rustc" ] && echo "$HOME/.cargo/bin/rustc" || command -v rustc)}
for opt in ${OPTS:-0 1 2 3}; do
    for backend in llvm forge; do
        set --
        [ "$backend" = llvm ] || set -- "-Zcodegen-backend=$PLUGIN"
        "$RUSTC_BIN" "+$TOOLCHAIN" --edition=2021 --target "$TARGET" -Copt-level="$opt" "$@" \
            "$ROOT/tests/rust/neon_pairwise_abd.rs" -o "$OUT/$backend-$opt"
        "$OUT/$backend-$opt" > "$OUT/$backend-$opt.txt"
    done
    cmp "$OUT/llvm-$opt.txt" "$OUT/forge-$opt.txt"
    echo "NEON pairwise and abd $TARGET O$opt: LLVM and Forge match"
done

if command -v objdump >/dev/null 2>&1; then
    objdump -d --no-show-raw-insn "$OUT/forge-2" \
        | awk '/^[0-9a-f]+ <.*>:$/ { keep = index($0, "neon_pairwise_abd") > 0 } keep' > "$OUT/forge-2.s"
    for op in uaddlp saddlp uadalp sadalp uabd sabd addp smaxp umaxp sminp uminp faddp fmaxp fminp fmaxnmp fminnmp; do
        if ! grep -Eq "[[:space:]]$op[.[:space:]]" "$OUT/forge-2.s"; then
            echo "expected $op in Forge's neon_pairwise_abd code" >&2
            exit 1
        fi
    done
    for reg in s d; do
        for op in frecpe frsqrte frecps frsqrts; do
            if ! grep -Eq "[[:space:]]$op[[:space:]]+${reg}[0-9]" "$OUT/forge-2.s"; then
                echo "expected scalar $op (${reg}N) in Forge's neon_pairwise_abd code" >&2
                exit 1
            fi
        done
    done
    echo "NEON pairwise and abd disassembly check: OK"
fi
