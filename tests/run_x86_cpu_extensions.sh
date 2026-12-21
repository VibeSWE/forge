#!/bin/sh
# The x86-64 extensions Forge exposes to run-time detection by default
# (CMPXCHG16B, MOVBE, RDRAND, RDSEED, ADX, ERMSB, F16C, GFNI, VAES and
# AVX-VNNI; docs/x86-64-cpu-features.md): tests/rust/x86_cpu_extensions.rs
# runs each one the CPU has, and LLVM's and Forge's builds must print the
# same detection line and digests at every optimization level.
# tests/rust/x86_cmpxchg16b.rs calls `core::arch::x86_64::cmpxchg16b`, which
# Forge must link without libatomic, -O0 included. A build with
# FORGE_X86_EXPOSE=avx,avx2,fma,avx512 must detect none of these extensions
# but F16C, which follows AVX.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
TOOLCHAIN=${FORGE_TOOLCHAIN:-$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")}
PLUGIN=${PLUGIN:-$ROOT/target-plugin/release/librustc_codegen_forge.dylib}
OUT=${OUT:-$ROOT/target-tests/x86-cpu-extensions}
TARGET=${TARGET:-x86_64-apple-darwin}
. "$ROOT/tests/x86_host.sh"
mkdir -p "$OUT"

# `build OPT NAME TEST [RUSTC ARGS...]`
build() {
    opt=$1 name=$2 test=$3
    shift 3
    "$HOME/.cargo/bin/rustc" "+$TOOLCHAIN" --edition=2021 --target "$TARGET" -Copt-level="$opt" "$@" \
        "$ROOT/tests/rust/$test.rs" -o "$OUT/$name"
}

# Run AVX-VNNI dot products whenever LLVM does (with AVX-VNNI, or AVX512-VNNI
# and AVX512VL). On hosts with AVX512-VNNI but not VEX AVX-VNNI (e.g. Zen 4,
# Ice Lake), force the emulated path when passing --emulated so VEX vpdp*
# does not SIGILL.
vnni=
vnni_env=
if host_has avx_vnni; then
    vnni=--emulated
elif host_has avx512_vnni avx512vl; then
    vnni=--emulated
    vnni_env=1
fi
for opt in ${OPTS:-0 1 2 3}; do
    build "$opt" "llvm-$opt" x86_cpu_extensions
    if [ -n "$vnni_env" ]; then
        FORGE_NO_NATIVE_GFNI_VNNI=1 build "$opt" "forge-$opt" x86_cpu_extensions "-Zcodegen-backend=$PLUGIN"
    else
        build "$opt" "forge-$opt" x86_cpu_extensions "-Zcodegen-backend=$PLUGIN"
    fi
    "$OUT/llvm-$opt" > "$OUT/llvm-$opt.txt"
    # shellcheck disable=SC2086 # $vnni is empty or one word
    "$OUT/forge-$opt" $vnni > "$OUT/forge-$opt.txt"
    cmp "$OUT/llvm-$opt.txt" "$OUT/forge-$opt.txt"
    echo "x86-64 extensions $TARGET O$opt: LLVM and Forge match ($(head -n 1 "$OUT/forge-$opt.txt"))"
    build "$opt" "cmpxchg16b-$opt" x86_cmpxchg16b "-Zcodegen-backend=$PLUGIN"
    echo "x86-64 core::arch cmpxchg16b $TARGET O$opt: $("$OUT/cmpxchg16b-$opt")"
done

FORGE_X86_EXPOSE=avx,avx2,fma,avx512 "$HOME/.cargo/bin/rustc" "+$TOOLCHAIN" --edition=2021 --target "$TARGET" \
    -Copt-level=2 "-Zcodegen-backend=$PLUGIN" "$ROOT/tests/rust/x86_cpu_extensions.rs" -o "$OUT/forge-rollback-2"
"$OUT/forge-rollback-2" > "$OUT/forge-rollback-2.txt"
detected=$(head -n 1 "$OUT/forge-rollback-2.txt")
case "$(printf %s "$detected" | sed 's/ f16c=[01]//')" in
    *=1*)
        echo "FORGE_X86_EXPOSE=avx,avx2,fma,avx512 left an extension visible: $detected" >&2
        exit 1
        ;;
esac
echo "x86-64 extensions $TARGET FORGE_X86_EXPOSE=avx,avx2,fma,avx512: masked ($detected)"
