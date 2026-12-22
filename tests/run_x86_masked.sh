#!/bin/sh
# Masked loads and stores (`simd_masked_load`/`simd_masked_store`).
#
# tests/rust/simd_masked_x86.rs checks the full-register forms against their
# definition. tests/rust/x86_masked_three_lanes.rs has three lanes in a four-
# lane register, with the mask of the padding set and a guard page behind the
# last lane: LLVM's and Forge's builds must print the same lines at every opt
# level. Its AVX-512 forms are only disassembled: each must clear the padding's
# mask bit (`and 7`, as LLVM's mask constant) before the masked move.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
TOOLCHAIN=${FORGE_TOOLCHAIN:-$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")}
case "$(uname -s)" in
    Darwin) DEFAULT_TARGET=x86_64-apple-darwin; DYLIB=dylib ;;
    *) DEFAULT_TARGET=x86_64-unknown-linux-gnu; DYLIB=so ;;
esac
PLUGIN=${PLUGIN:-$ROOT/target-plugin/release/librustc_codegen_forge.$DYLIB}
OUT=${OUT:-$ROOT/target-tests/x86-masked}
TARGET=${TARGET:-$DEFAULT_TARGET}
OBJDUMP=${OBJDUMP:-objdump}
. "$ROOT/tests/x86_host.sh"
mkdir -p "$OUT"
for opt in ${OPTS:-0 1 2 3}; do
    for t in simd_masked_x86 x86_masked_three_lanes; do
        "$HOME/.cargo/bin/rustc" "+$TOOLCHAIN" --edition=2024 --target "$TARGET" -Copt-level="$opt" \
            "$ROOT/tests/rust/$t.rs" -o "$OUT/$t-llvm-$opt"
        "$HOME/.cargo/bin/rustc" "+$TOOLCHAIN" --edition=2024 --target "$TARGET" -Copt-level="$opt" \
            "-Zcodegen-backend=$PLUGIN" "$ROOT/tests/rust/$t.rs" -o "$OUT/$t-forge-$opt"
        "$OUT/$t-llvm-$opt" > "$OUT/$t-llvm-$opt.txt"
        "$OUT/$t-forge-$opt" > "$OUT/$t-forge-$opt.txt"
        cmp "$OUT/$t-llvm-$opt.txt" "$OUT/$t-forge-$opt.txt"
    done
    # An object file: the linker drops the functions nothing calls.
    "$HOME/.cargo/bin/rustc" "+$TOOLCHAIN" --edition=2024 --target "$TARGET" -Copt-level="$opt" --emit=obj --crate-type=rlib \
        -Ccodegen-units=1 "-Zcodegen-backend=$PLUGIN" "$ROOT/tests/rust/x86_masked_three_lanes.rs" -o "$OUT/three-$opt.o"
    "$OBJDUMP" -d --no-show-raw-insn -M intel "$OUT/three-$opt.o" > "$OUT/three-$opt.s"
    for f in evex_load_i32 evex_store_i32 evex_load_f64 evex_store_f64; do
        own_asm "$OUT/three-$opt.s" "$f" > "$OUT/$f-$opt.s"
        # The first masked move, and the `and` that must come before it.
        awk '/and .*,0x7$/ { masked = 1 } /\{k[1-7]\}/ { seen = 1; if (!masked) exit 1; exit 0 } END { if (!seen) exit 1 }' "$OUT/$f-$opt.s" || {
            echo "$f O$opt: no masked move behind \`and 7\`:" >&2
            cat "$OUT/$f-$opt.s" >&2
            exit 1
        }
    done
    echo "x86 masked moves $TARGET O$opt: LLVM and Forge match ($(wc -l < "$OUT/x86_masked_three_lanes-forge-$opt.txt" | tr -d ' ') three-lane lines, 4 AVX-512 forms)"
done
