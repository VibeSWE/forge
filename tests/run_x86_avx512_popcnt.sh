#!/bin/sh
# Build with no global AVX-512 flags: only the tested functions enable them.
# PLUGIN and a working x86-64 objdump are required. An explicit RUSTC may
# refer directly to the pinned toolchain's rustc instead of the rustup shim.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
TOOLCHAIN=${FORGE_TOOLCHAIN:-$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")}
OUT=${OUT:-$ROOT/target-tests/x86-avx512-popcnt}
OBJDUMP=${OBJDUMP:-objdump}
: "${PLUGIN:?set PLUGIN to the Forge codegen backend}"
. "$ROOT/tests/x86_host.sh"
mkdir -p "$OUT"

compile() {
    if [ -n "${RUSTC:-}" ]; then
        "$RUSTC" "$@"
    else
        rustc "+$TOOLCHAIN" "$@"
    fi
}

SRC=$ROOT/tests/rust/x86_avx512_popcnt.rs
FORGE_NO_LLVM_FALLBACK=1 compile --edition=2024 -Copt-level=3 -Cpanic=abort "$SRC" "-Zcodegen-backend=$PLUGIN" -o "$OUT/forge"
FORGE_NO_LLVM_FALLBACK=1 FORGE_NO_V512=1 compile --edition=2024 -Copt-level=3 -Cpanic=abort "$SRC" \
    "-Zcodegen-backend=$PLUGIN" -o "$OUT/forge-no-v512"
compile --edition=2024 -Copt-level=3 -Cpanic=abort "$SRC" -o "$OUT/llvm"

dump() {
    "$OBJDUMP" -d -M intel "$1" 2>/dev/null || "$OBJDUMP" -d --x86-asm-syntax=intel "$1"
}

dump "$OUT/forge" > "$OUT/native.asm"
dump "$OUT/forge-no-v512" > "$OUT/no-v512.asm"
for sfx in d q; do
    for pair in '128 xmm' '256 ymm' '512 zmm'; do
        set -- $pair
        insns=$(own_asm "$OUT/native.asm" "packed_count_${sfx}$1")
        printf '%s\n' "$insns" | grep -Eq "vpopcnt${sfx}[[:space:]]+$2"
        if printf '%s\n' "$insns" | grep -Eq 'kmov|\{k[0-7]\}'; then
            echo "unexpected mask on VPOPCNT${sfx} $2" >&2
            exit 1
        fi
    done
done
if own_asm "$OUT/native.asm" packed_count_no_ | grep -Eq 'vpopcnt[dq]'; then
    echo "a missing feature did not block VPOPCNTD/Q" >&2
    exit 1
fi
if own_asm "$OUT/no-v512.asm" packed_count_ | grep -Eq 'vpopcnt[dq]|zmm'; then
    echo "FORGE_NO_V512=1 did not block VPOPCNTD/Q" >&2
    exit 1
fi

if host_has avx512f avx512vl avx512_vpopcntdq; then
    for build in llvm forge forge-no-v512; do
        "$OUT/$build"
    done
else
    echo "Host lacks AVX512VL/VPOPCNTDQ: opcode tests passed, execution skipped."
fi
