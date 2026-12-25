#!/bin/sh
# Check native BF16 selection and the feature-off fallback in a real
# stdarch caller. This is an object-only check; no BF16-capable CPU needed.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
TOOLCHAIN=${FORGE_TOOLCHAIN:-$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")}
PLUGIN=${PLUGIN:?set PLUGIN to the pinned Forge backend}
RUSTC=${RUSTC:-$(rustup which --toolchain "$TOOLCHAIN" rustc)}
OBJDUMP=${OBJDUMP:-objdump}
TARGET=${TARGET:-x86_64-unknown-linux-gnu}
OUT=$(mktemp -d "${TMPDIR:-/tmp}/forge-avx512-bf16.XXXXXX")
trap 'rm -rf "$OUT"' EXIT HUP INT TERM
export FORGE_NO_LLVM_FALLBACK=1
for rollback in 0 1; do
    FORGE_NO_V512=$rollback "$RUSTC" --target "$TARGET" --edition=2024 --crate-type=lib --emit=obj \
        -Copt-level=3 -Cpanic=abort -Ctarget-feature=+avx512f,+avx512bf16 \
        "-Zcodegen-backend=$PLUGIN" "$ROOT/tests/rust/avx512_bf16.rs" -o "$OUT/probe-$rollback.o"
    "$OBJDUMP" -d "$OUT/probe-$rollback.o" >"$OUT/probe-$rollback.s"
done
awk '/^[[:xdigit:]]+ <.*>:$/ { keep = $0 ~ /<forge_test_bf16_dot>:/ } keep' "$OUT/probe-0.s" >"$OUT/caller.s"
grep -q '[[:space:]]vdpbf16ps[[:space:]]' "$OUT/caller.s"
if grep -Eq '[[:space:]]callq?[[:space:]]' "$OUT/caller.s"; then
    echo 'BF16 wrapper should inline into the caller' >&2
    exit 1
fi
if grep -q '[[:space:]]vdpbf16ps[[:space:]]' "$OUT/probe-1.s"; then
    echo 'FORGE_NO_V512=1 must keep the BF16 dot fallback' >&2
    exit 1
fi
echo 'AVX512 BF16: native in caller, exact fallback with FORGE_NO_V512=1'
