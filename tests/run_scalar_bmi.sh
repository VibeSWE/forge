#!/bin/sh
# Ordinary Rust scalar BMI instruction selection, with per-function and CPU
# feature gating. Object checks do not require a BMI-capable processor.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
TOOLCHAIN=${FORGE_TOOLCHAIN:-$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")}
PLUGIN=${PLUGIN:?set PLUGIN to the pinned Forge backend}
RUSTC=${RUSTC:-$(rustup which --toolchain "$TOOLCHAIN" rustc)}
OBJDUMP=${OBJDUMP:-objdump}
CC=${CC:-cc}
OUT=$(mktemp -d "${TMPDIR:-/tmp}/forge-scalar-bmi.XXXXXX")
trap 'rm -rf "$OUT"' EXIT HUP INT TERM
export FORGE_NO_LLVM_FALLBACK=1
compile() {
    out=$1
    shift
    "$RUSTC" --edition=2024 --target x86_64-unknown-linux-gnu --crate-type=lib --emit=obj \
        -Copt-level=3 -Cpanic=abort "-Zcodegen-backend=$PLUGIN" "$@" \
        "$ROOT/tests/rust/scalar_bmi.rs" -o "$OUT/$out.o"
    "$OBJDUMP" -d "$OUT/$out.o" > "$OUT/$out.s"
}
compile local -Ctarget-cpu=x86-64-v2
compile global -Ctarget-cpu=x86-64-v3
compile off -Ctarget-cpu=x86-64-v3 -Ctarget-feature=-bmi1,-bmi2,-lzcnt
body() {
    awk -v fn="$2" '/^[[:xdigit:]]+ <.*>:$/ { keep = ($0 ~ ("<" fn ">:")) } keep' "$OUT/$1.s"
}
for fn in enabled64 enabled32; do
    body local "$fn" > "$OUT/body"
    for insn in shlx shrx sarx andn blsi blsr bzhi lzcnt tzcnt; do
        grep -Eq "[[:space:]]$insn[[:space:]]" "$OUT/body"
    done
done
for fn in disabled64 disabled32; do
    body global "$fn" > "$OUT/body"
    for insn in shlx shrx sarx andn blsi blsr bzhi lzcnt tzcnt; do
        grep -Eq "[[:space:]]$insn[[:space:]]" "$OUT/body"
    done
    for mode in local off; do
        if body "$mode" "$fn" | grep -Eq '[[:space:]](shlx|shrx|sarx|andn|blsi|blsr|bzhi|lzcnt|tzcnt|rorx)[[:space:]]'; then
            echo "unexpected BMI instruction in $mode/$fn" >&2
            exit 1
        fi
    done
done
body local bit_ops > "$OUT/repro"
for insn in shlx shrx andn bzhi lzcnt tzcnt; do
    grep -Eq "[[:space:]]$insn[[:space:]]" "$OUT/repro"
done
echo 'Scalar BMI: ordinary Rust and feature gating verified'
# Native tests use the same v2 object, containing both enabled and fallback
# functions. Execute only on a Linux host with the required ISA.
if [ "$(uname -s)" = Linux ] && [ "$(uname -m)" = x86_64 ] &&
    grep -m1 '^flags' /proc/cpuinfo | grep -qw bmi1 &&
    grep -m1 '^flags' /proc/cpuinfo | grep -qw bmi2 &&
    grep -m1 '^flags' /proc/cpuinfo | grep -Eq '(^| )(abm|lzcnt)( |$)'; then
    "$CC" -O2 "$ROOT/tests/rust/scalar_bmi_oracle.c" "$OUT/local.o" -o "$OUT/oracle"
    "$OUT/oracle"
fi
