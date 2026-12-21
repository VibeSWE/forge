#!/bin/sh
# Code of a `#![no_builtins]` crate that an ordinary crate compiles: a
# generic it instantiates, a function rustc's MIR inliner put into one of its
# own. No pass may turn its loops into a `memcpy` or `memset` call, since the
# program's `memcpy` and `memset` may be made of them (they are here, and
# would call themselves until the stack is gone).
#
# Each case is two or three crates and a program that defines `memcpy` or
# `memset` and checks what they do: with many codegen units (which Forge
# merges before it optimizes), with one, with `-C incremental` (where each
# unit is optimized on its own), and under `-C lto=fat`, where the code comes
# from a dependency's module. The same loops in a program without such a crate
# still become the calls.
#
#   tests/run_no_builtins.sh [path/to/librustc_codegen_forge.{dylib,so}]
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
case "$(uname -s)" in Darwin) EXT=dylib ;; *) EXT=so ;; esac
PLUGIN=${1:-${PLUGIN:-$ROOT/target-plugin/release/librustc_codegen_forge.$EXT}}
TOOLCHAIN=$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")
TOOLCHAIN=${FORGE_TOOLCHAIN:-$TOOLCHAIN}
[ -f "$PLUGIN" ] || { echo "no plugin at $PLUGIN"; exit 2; }
T=$(mktemp -d "${TMPDIR:-/tmp}/forge-no-builtins.XXXXXX")
if [ -z "${FORGE_TEST_KEEP:-}" ]; then trap 'rm -rf "$T"' EXIT; else echo "keeping $T"; fi
unset RUSTFLAGS FORGE_TOOLCHAIN FORGE_TEST_KEEP FORGE_LTO FORGE_DYLIB_LTO FORGE_DYLIB_EXPORTS __FORGE_LTO_CACHE __FORGE_LTO_CACHE_ID __FORGE_LAZY_LIB
cd "$T"
# A stack overflow is the failure looked for: no core file of it.
ulimit -c 0
export RUSTC_BOOTSTRAP=1
# A call of itself in tail position is a loop, not a stack overflow.
if command -v timeout > /dev/null; then
    limit() { timeout "$@"; }
else
    limit() { perl -e 'alarm shift; exec @ARGV or exit 127' "$@"; }
fi
rustc() { limit 120 rustc "+$TOOLCHAIN" --edition=2024 -Copt-level=3 -Aunexpected_cfgs -Zcodegen-backend="$PLUGIN" "$@"; }

cat > nb.rs <<'RS'
//! The `no_builtins` crate.
#![no_std]
#![no_builtins]

/// A raw-pointer copy, bottom-tested.
#[inline(never)]
pub unsafe fn copy<T: Copy>(d: *mut T, s: *const T, n: usize) {
    unsafe { copy_inline(d, s, n) }
}
/// A slice copy, through `core`'s iterators (which are not `no_builtins`).
#[inline(never)]
pub fn copy_slice<T: Copy>(d: &mut [T], s: &[T]) {
    for (a, b) in d.iter_mut().zip(s) {
        *a = *b;
    }
}
#[inline(never)]
pub unsafe fn fill<T: Copy>(d: *mut T, v: T, n: usize) {
    unsafe { fill_inline(d, v, n) }
}
#[inline(always)]
pub unsafe fn copy_inline<T: Copy>(d: *mut T, s: *const T, n: usize) {
    let mut i = 0;
    if n == 0 {
        return;
    }
    loop {
        unsafe { *d.add(i) = *s.add(i) };
        i += 1;
        if i == n {
            break;
        }
    }
}
#[inline(always)]
pub unsafe fn fill_inline<T: Copy>(d: *mut T, v: T, n: usize) {
    let mut i = 0;
    while i < n {
        unsafe { *d.add(i) = v };
        i += 1;
    }
}
RS
cat > mid.rs <<'RS'
//! An ordinary library that instantiates and inlines them.
#[inline(never)]
pub unsafe fn copy(d: *mut u8, s: *const u8, n: usize) {
    unsafe { nb::copy::<u8>(d, s, n) }
}
#[inline(never)]
pub unsafe fn fill(d: *mut u8, v: u8, n: usize) {
    unsafe { nb::fill_inline::<u8>(d, v, n) }
}
RS
cat > main.rs <<'RS'
use std::ffi::{c_int, c_void};

#[cfg(copies)]
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn memcpy(dst: *mut c_void, src: *const c_void, n: usize) -> *mut c_void {
    let (d, s) = (dst.cast::<u8>(), src.cast::<u8>());
    #[cfg(case = "copy")]
    unsafe { nb::copy::<u8>(d, s, n) };
    #[cfg(case = "copy-slice")]
    nb::copy_slice::<u8>(unsafe { std::slice::from_raw_parts_mut(d, n) }, unsafe { std::slice::from_raw_parts(s, n) });
    #[cfg(case = "copy-inlined")]
    unsafe { helper(d, s, n) };
    #[cfg(case = "copy-library")]
    unsafe { mid::copy(d, s, n) };
    dst
}
#[cfg(case = "copy-inlined")]
#[inline(never)]
unsafe fn helper(d: *mut u8, s: *const u8, n: usize) {
    unsafe { nb::copy_inline::<u8>(d, s, n) }
}

#[cfg(fills)]
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn memset(dst: *mut c_void, v: c_int, n: usize) -> *mut c_void {
    let (d, v) = (dst.cast::<u8>(), v as u8);
    #[cfg(case = "fill")]
    unsafe { nb::fill::<u8>(d, v, n) };
    #[cfg(case = "fill-inlined")]
    unsafe { helper(d, v, n) };
    #[cfg(case = "fill-library")]
    unsafe { mid::fill(d, v, n) };
    dst
}
#[cfg(case = "fill-inlined")]
#[inline(never)]
unsafe fn helper(d: *mut u8, v: u8, n: usize) {
    unsafe { nb::fill_inline::<u8>(d, v, n) }
}

fn main() {
    for n in [0usize, 1, 7, 16, 63, 100, 4097] {
        let n = std::hint::black_box(n);
        let s: Vec<u8> = (0..n + 2).map(|i| (i * 7 + 3) as u8).collect();
        let mut d = vec![0xa5u8; n + 2];
        #[cfg(copies)]
        unsafe { memcpy(d.as_mut_ptr().add(1).cast(), s.as_ptr().add(1).cast(), n) };
        #[cfg(fills)]
        unsafe { memset(d.as_mut_ptr().add(1).cast(), 0x1c3, n) };
        for (i, &b) in d.iter().enumerate() {
            let inside = i != 0 && i != n + 1;
            let want = if !inside { 0xa5 } else if cfg!(copies) { s[i] } else { 0xc3 };
            assert_eq!(b, want, "{n} bytes, byte {i}");
        }
    }
    println!("ok");
}
RS
cat > plain.rs <<'RS'
//! The same loops with no `no_builtins` crate about.
#[unsafe(no_mangle)]
pub unsafe fn plain_copy(d: *mut u8, s: *const u8, n: usize) {
    let mut i = 0;
    if n == 0 {
        return;
    }
    loop {
        unsafe { *d.add(i) = *s.add(i) };
        i += 1;
        if i == n {
            break;
        }
    }
}
#[unsafe(no_mangle)]
pub unsafe fn plain_fill(d: *mut u8, v: u8, n: usize) {
    for i in 0..n {
        unsafe { *d.add(i) = v };
    }
}
RS

# One line per case and mode, in `result-<mode>-<case>`.
run_case() { # run_case <mode> <case> <rustc flags...>
    mode=$1 case=$2
    shift 2
    case $case in copy*) kind=copies ;; *) kind=fills ;; esac
    if ! rustc "$@" --cfg "$kind" --cfg "case=\"$case\"" main.rs -L "$mode" --extern "nb=$mode/libnb.rlib" --extern "mid=$mode/libmid.rlib" -o "$mode/$case" > "$mode/$case.log" 2>&1; then
        echo "FAIL  $case, $mode: does not build: $(grep -m1 '^error' "$mode/$case.log")"
    elif out=$(limit 20 "$mode/$case" 2>&1) && [ "$out" = ok ]; then
        echo "ok    $case, $mode"
    else
        echo "FAIL  $case, $mode: $(echo "$out" | grep -m1 . || echo 'no output, or out of time')"
    fi > "result-$mode-$case"
}
run_mode() { # run_mode <mode> <flags of the libraries> <flags of the program>
    mode=$1 lib=$2 bin=$3 inc=''
    mkdir "$mode"
    if [ "$mode" = incremental ]; then inc=1; fi
    # shellcheck disable=SC2086
    rustc $lib ${inc:+"-Cincremental=$mode/inc-nb"} --crate-type=rlib nb.rs --out-dir "$mode"
    # shellcheck disable=SC2086
    rustc $lib ${inc:+"-Cincremental=$mode/inc-mid"} --crate-type=rlib mid.rs --extern "nb=$mode/libnb.rlib" --out-dir "$mode"
    for c in copy copy-slice copy-inlined copy-library fill fill-inlined fill-library; do
        # shellcheck disable=SC2086
        run_case "$mode" "$c" $bin ${inc:+"-Cincremental=$mode/inc-$c"} &
    done
    wait
}
run_mode units "-Ccodegen-units=16" "-Ccodegen-units=16" &
run_mode unit "-Ccodegen-units=1" "-Ccodegen-units=1" &
run_mode incremental "-Ccodegen-units=256" "-Ccodegen-units=256" &
run_mode lto "-Ccodegen-units=1 -Cpanic=abort -Clinker-plugin-lto" "-Ccodegen-units=1 -Cpanic=abort -Clto=fat" &
wait
cat result-*
fails=$(cat result-* | grep -c '^FAIL' || true)
[ "$(cat result-* | wc -l)" -eq 28 ] || { echo "FAIL  not every case ran"; fails=$((fails + 1)); }

rustc -Ccodegen-units=1 --crate-type=lib --emit=obj plain.rs -o plain.o
for call in memcpy memset; do
    if nm -u plain.o | grep -q -E "(^| )_?$call\$"; then
        echo "ok    a plain loop calls $call"
    else
        echo "FAIL  a plain loop does not call $call"
        fails=$((fails + 1))
    fi
done
[ "$fails" = 0 ] || { echo "no_builtins: $fails failed"; exit 1; }
echo "no_builtins: all passed"
