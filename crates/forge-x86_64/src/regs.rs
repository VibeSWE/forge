//! x86-64 register numbering and the allocator's register description.
//!
//! Physical register numbers: `0..=15` are the GPRs in hardware encoding
//! order (rax, rcx, rdx, rbx, rsp, rbp, rsi, rdi, r8-r15), `16..=31` are
//! xmm0-xmm15.
//!
//! `32..=47` are xmm16-xmm31 (`EVEX` only) and `48..=55` the opmask
//! registers k0-k7. Neither is an [`is_ra_preg`]: no instruction names one
//! before register allocation. The allocator gives xmm16-xmm31 to the
//! vector values of AVX-512VL functions that only `EVEX`-capable
//! instructions touch (see [`crate::upper`]); [`hw`] refuses them.

use forge_codegen::{PReg, PRegSet, Reg, RegEnv};

pub const RAX: PReg = PReg(0);
pub const RCX: PReg = PReg(1);
pub const RDX: PReg = PReg(2);
pub const RBX: PReg = PReg(3);
pub const RSP: PReg = PReg(4);
pub const RBP: PReg = PReg(5);
pub const RSI: PReg = PReg(6);
pub const RDI: PReg = PReg(7);
pub const R8: PReg = PReg(8);
pub const R9: PReg = PReg(9);
pub const R10: PReg = PReg(10);
/// Integer scratch register reserved for the emitter (never allocated):
/// parallel-move cycles, two-address fix-ups, pseudo-instruction temps.
pub const R11: PReg = PReg(11);
pub const R12: PReg = PReg(12);
pub const R13: PReg = PReg(13);
pub const R14: PReg = PReg(14);
pub const R15: PReg = PReg(15);
/// SSE scratch register reserved for the emitter (never allocated).
pub const XMM15: PReg = PReg(31);

#[inline]
pub const fn xmm(n: u8) -> PReg {
    PReg(16 + n)
}
#[inline]
pub fn rr(p: PReg) -> Reg {
    Reg::preg(p)
}
/// The SIMD register `n` (0-31): xmm0-xmm15 are allocator-visible,
/// xmm16-xmm31 are reserved numbers that only `EVEX` can encode.
#[inline]
pub const fn simd(n: u8) -> PReg {
    assert!(n < 32);
    PReg(16 + n)
}
/// The opmask register `k<n>` (0-7).
#[inline]
pub const fn k(n: u8) -> PReg {
    assert!(n < 8);
    PReg(48 + n)
}
#[inline]
pub fn is_xmm(p: PReg) -> bool {
    p.0 >= 16 && p.0 < 48
}
/// One of xmm16-xmm31, which only `EVEX` can name.
#[inline]
pub fn is_upper(p: PReg) -> bool {
    p.0 >= 32 && p.0 < 48
}
#[inline]
pub fn is_k(p: PReg) -> bool {
    p.0 >= 48 && p.0 < 56
}
/// Hardware register number (0-15) of a GPR or of xmm0-xmm15, for the
/// legacy and `VEX` encoders. Panics on xmm16-xmm31 and the opmask
/// registers, which those encodings cannot name (four bits would name
/// xmm0-xmm15 instead): use [`hw5`] for `EVEX`.
#[inline]
pub const fn hw(p: PReg) -> u8 {
    assert!(p.0 < 32, "xmm16-xmm31 and opmask registers have no legacy or VEX encoding");
    p.0 & 15
}
/// Full hardware register number: 0-15 for a GPR, 0-31 for a SIMD register,
/// 0-7 for an opmask register. For the `EVEX` encoder, which takes five-bit
/// register numbers.
#[inline]
pub const fn hw5(p: PReg) -> u8 {
    match p.0 {
        0..=15 => p.0,
        16..=47 => p.0 - 16,
        _ => p.0 - 48,
    }
}

/// Registers a System V call may clobber.
pub fn caller_saved() -> PRegSet {
    call_clobbers(false)
}

/// Volatile GPRs and XMM registers of the selected ABI.
pub(crate) fn call_clobbers(win64: bool) -> PRegSet {
    let mut s = PRegSet::EMPTY;
    for p in [RAX, RCX, RDX, R8, R9, R10, R11] {
        s.insert(p);
    }
    if !win64 {
        s.insert(RSI);
        s.insert(RDI);
    }
    for i in 0..if win64 { 6 } else { 16 } {
        s.insert(xmm(i));
    }
    // Both conventions preserve none of xmm16-xmm31.
    for i in 16..32 {
        s.insert(simd(i));
    }
    s
}

/// Callee-saved GPRs in push order (rbp is the frame pointer).
pub const CALLEE_SAVED: [PReg; 5] = [RBX, R12, R13, R14, R15];

pub(crate) fn saved_gprs(win64: bool) -> &'static [PReg] {
    if win64 { &[RBX, R12, R13, R14, R15, RSI, RDI] } else { &CALLEE_SAVED }
}

pub fn callee_saved() -> PRegSet {
    let mut s = PRegSet::EMPTY;
    for p in CALLEE_SAVED {
        s.insert(p);
    }
    s
}

pub fn reg_env() -> RegEnv {
    let ints = vec![RAX, RCX, RDX, RSI, RDI, R8, R9, R10, RBX, R14, R15, R12, R13];
    let mut floats: Vec<PReg> = (0..8).rev().map(xmm).collect();
    floats.extend((8..15).map(xmm));
    RegEnv {
        allocatable: [ints, floats],
        callee_saved: callee_saved(),
        partially_saved: PRegSet::EMPTY,
        vector_units: 2,
    }
}

/// Register environment for System V functions using 256-bit `ymm` vectors.
/// Cross-ABI calls to `win64cc` callees preserve only the lower 128 bits of
/// `xmm6..xmm15` (and emit `vzeroupper`), so those registers are marked
/// [`RegEnv::partially_saved`] to ensure 256-bit vectors spill across them;
/// System V calls already clobber all `xmm0..xmm15`.
pub fn avx_reg_env() -> RegEnv {
    let mut env = reg_env();
    env.vector_units = 4;
    for r in 6..16 {
        env.partially_saved.insert(xmm(r));
    }
    env
}

/// Register environment for functions using the Microsoft x64 calling convention.
/// `RSI`/`RDI` and `XMM6..14` are callee-saved, and `XMM5` is reserved as the
/// emitter's volatile float scratch (with `XMM15` reserved as fallback).
pub fn win64_reg_env() -> RegEnv {
    let mut env = reg_env();
    // Win64 also preserves RSI and RDI. Keep volatile GPRs first.
    env.allocatable[0].retain(|r| !matches!(*r, RSI | RDI));
    env.allocatable[0].extend([RSI, RDI]);
    env.callee_saved = env.callee_saved.with(RSI).with(RDI);
    // XMM5 is the emitter's volatile scratch. Win64 preserves the
    // low 128 bits of XMM6..15, enough for 128-bit vectors.
    env.allocatable[1] = (0..5).rev().chain(6..15).map(xmm).collect();
    for r in 6..15 {
        env.callee_saved.insert(xmm(r));
    }
    env
}

/// Register environment for Microsoft x64 functions using 256-bit `ymm` vectors.
/// Calls preserve only the lower 128 bits of `xmm6..xmm15`, so those registers
/// are marked [`RegEnv::partially_saved`] and 256-bit vectors spill across calls
/// into 32-byte (4-unit) slots.
pub fn win64_avx_reg_env() -> RegEnv {
    let mut env = win64_reg_env();
    env.vector_units = 4;
    for r in 6..16 {
        env.partially_saved.insert(xmm(r));
    }
    env
}

/// Register environment for System V functions using 512-bit `zmm` vectors:
/// [`avx_reg_env`] with 64-byte (8-unit) vector spill slots (`xmm15` is the
/// scratch register; [`with_upper`] adds `xmm16..xmm31`). A `win64cc`
/// callee keeps only the low 128 bits of `xmm6..xmm15`, so a `v512` live
/// across such a call spills.
pub fn avx512_reg_env() -> RegEnv {
    let mut env = avx_reg_env();
    env.vector_units = 8;
    env
}

/// Register environment for Microsoft x64 functions using 512-bit `zmm`
/// vectors: [`win64_avx_reg_env`] with 64-byte vector spill slots. The
/// prologue saves the low 128 bits of `xmm6..xmm15`, all the convention
/// asks; a vector wider than that is spilled across every call.
pub fn win64_avx512_reg_env() -> RegEnv {
    let mut env = win64_avx_reg_env();
    env.vector_units = 8;
    env
}

/// `env` with `xmm16..xmm31` after its other vector registers, for a
/// function that allocates them (see [`crate::upper`]): every call
/// clobbers them, and only the values [`forge_codegen::RaFunc::upper_ok`]
/// marks may take one.
pub fn with_upper(env: &RegEnv) -> RegEnv {
    let mut env = env.clone();
    env.allocatable[1].extend((16..32).map(simd));
    env
}

/// `env` for a function without a frame record, which may allocate rbp as
/// one more callee-saved GPR (the last choice).
pub fn with_rbp(env: &RegEnv) -> RegEnv {
    let mut env = env.clone();
    env.allocatable[0].push(RBP);
    env.callee_saved = env.callee_saved.with(RBP);
    env
}

/// Allocatable-or-ABI register (appears as an allocator operand).
/// `rbp` is allocatable in frameless functions (see `LowerCtx::allow_rbp`).
#[inline]
pub fn is_ra_preg(p: PReg) -> bool {
    p.0 < 32 && p != RSP && p != R11 && p != XMM15
}

/// The registers of `s` that [`is_ra_preg`] accepts, one bit each.
#[inline]
pub(crate) fn ra_pregs(s: PRegSet) -> u32 {
    s.0[0] as u32 & !((1 << RSP.0) | (1 << R11.0) | (1 << XMM15.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ra_pregs_keeps_what_is_ra_preg_accepts() {
        let one_by_one = |s: PRegSet| s.iter().filter(|&p| is_ra_preg(p)).fold(0u32, |m, p| m | 1 << p.0);
        let mut all = PRegSet::EMPTY;
        for n in 0..128 {
            let s = PRegSet::EMPTY.with(PReg(n));
            assert_eq!(ra_pregs(s), one_by_one(s), "{:?}", PReg(n));
            all.insert(PReg(n));
        }
        for s in [all, PRegSet::EMPTY, call_clobbers(false), call_clobbers(true), callee_saved()] {
            assert_eq!(ra_pregs(s), one_by_one(s), "{s:?}");
        }
        assert_eq!(ra_pregs(all).count_ones(), 29);
    }
}
