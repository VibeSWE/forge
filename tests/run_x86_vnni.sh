#!/bin/sh
# AVX-VNNI / AVX-VNNI-INT8 / AVX-VNNI-INT16 / AVX512-VNNI dot products against
# a scalar model. LLVM's build runs each group when the CPU has the feature.
# Forge emulates them: its FORGE_NO_V512=1 build runs them on any CPU
# (--emulated), its default build when the CPU has AVX512-VNNI
# (tests/x86_host.sh). The default build has VEX vpdp* instructions, which
# fault on a CPU with AVX512-VNNI but no AVX-VNNI (Zen 4, Ice Lake): there
# FORGE_NO_NATIVE_GFNI_VNNI=1 keeps the emulation.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
TOOLCHAIN=${FORGE_TOOLCHAIN:-$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")}
PLUGIN=${PLUGIN:-$ROOT/target-plugin/release/librustc_codegen_forge.dylib}
OUT=${OUT:-$ROOT/target-tests/x86-vnni}
TARGET=${TARGET:-x86_64-apple-darwin}
. "$ROOT/tests/x86_host.sh"
mkdir -p "$OUT"
zmm=
no_native=
if host_has avx512f avx512_vnni; then
    zmm=--emulated
    host_has avx_vnni || no_native=1
fi
for opt in ${OPTS:-0 1 2 3}; do
    "$HOME/.cargo/bin/rustc" "+$TOOLCHAIN" --edition=2021 --target "$TARGET" -Copt-level="$opt" \
        "$ROOT/tests/rust/x86_vnni.rs" -o "$OUT/llvm-$opt"
    env ${no_native:+FORGE_NO_NATIVE_GFNI_VNNI=1} "$HOME/.cargo/bin/rustc" "+$TOOLCHAIN" --edition=2021 --target "$TARGET" \
        -Copt-level="$opt" "-Zcodegen-backend=$PLUGIN" "$ROOT/tests/rust/x86_vnni.rs" -o "$OUT/forge-$opt"
    FORGE_NO_V512=1 FORGE_NO_NATIVE_GFNI_VNNI=1 "$HOME/.cargo/bin/rustc" "+$TOOLCHAIN" --edition=2021 --target "$TARGET" -Copt-level="$opt" \
        "-Zcodegen-backend=$PLUGIN" "$ROOT/tests/rust/x86_vnni.rs" -o "$OUT/forge-nov512-$opt"
    llvm_out=$("$OUT/llvm-$opt")
    # shellcheck disable=SC2086 # $zmm is empty or one word
    forge_out=$("$OUT/forge-$opt" $zmm)
    nov512_out=$("$OUT/forge-nov512-$opt" --emulated)
    echo "VNNI $TARGET O$opt: LLVM $llvm_out, Forge $forge_out, Forge without V512 $nov512_out"
done
