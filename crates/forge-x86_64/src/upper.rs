//! `xmm16..xmm31` for the values whose every instruction can name them.
//!
//! The upper sixteen SIMD registers exist only in `EVEX` encodings. In a
//! function that may execute AVX-512VL the allocator may give one to a
//! vector value when every instruction that reads or writes it is one that
//! [`takes_upper`] accepts: an `EVEX` instruction, a vector move, load,
//! store or constant, a 256-bit `VEX` instruction whose `EVEX` twin
//! ([`as_evex`]) computes the same function, or a `vpblendd`, which
//! becomes a bit select of `vpternlogq`. The allocator moves, spills
//! and reloads such a value with `EVEX` moves. The emitter encodes these
//! instructions with `EVEX` only when one of their registers is an upper
//! one, and keeps the shorter `VEX` forms otherwise.
//!
//! [`crate::regs::hw`] refuses an upper register: an instruction that
//! reaches a `VEX` or legacy encoder with one fails to compile instead of
//! naming `xmm0..xmm15` in its place.

use forge_codegen::{PRegSet, Reg};

use crate::X86Features;
use crate::encode::VecLen;
use crate::evex::{self, EvexOp};
use crate::inst::{LoadOp, MInst, SseOp, StoreOp, sse};
use crate::regs::{is_upper, simd};

/// `FORGE_X86_NO_UPPER_XMM=1`: the allocator keeps to `xmm0..xmm14`.
fn disabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("FORGE_X86_NO_UPPER_XMM").is_ok_and(|v| !v.is_empty() && v != "0"))
}

/// Whether a function with `features` allocates the upper registers: it
/// may execute AVX-512VL, and `FORGE_NO_V512` (no `EVEX` instruction the
/// IR did not ask for) is off.
pub(crate) fn enabled(features: &X86Features) -> bool {
    features.avx512f && features.avx512vl && !crate::no_v512() && !disabled()
}

/// The `vpternlog` truth table of `mask ? b : a` over (destination,
/// second input, third input) = (`a`, `b`, `mask`): `vpblendd` on
/// `xmm16..xmm31`, with a mask of the dwords it takes from `b`.
pub(crate) const BLEND_SELECT: u8 = 0xD8;

/// `xmm16..xmm31`.
pub(crate) fn regs() -> PRegSet {
    (16..32).fold(PRegSet::EMPTY, |s, n| s.with(simd(n)))
}

/// Whether the emitter can encode `mi` with any of its vector registers
/// in `xmm16..xmm31`, in a function with `features`. Depends on the
/// instruction only, never on its registers.
pub(crate) fn takes_upper(mi: &MInst, features: &X86Features) -> bool {
    match *mi {
        MInst::Evex { .. }
        | MInst::EvexTern { .. }
        | MInst::EvexTernMem { .. }
        | MInst::EvexMem { .. }
        | MInst::EvexPoolBcst { .. }
        | MInst::EvexTernPoolBcst { .. }
        | MInst::EvexUnMem { .. }
        | MInst::EvexBinMem { .. }
        | MInst::VpermbZeroConst { .. }
        | MInst::VMov { .. } => true,
        MInst::Load { op: LoadOp::V128 | LoadOp::V256 | LoadOp::V512, .. }
        | MInst::Store { op: StoreOp::V128 | StoreOp::V256 | StoreOp::V512, .. } => true,
        MInst::VConst { .. } | MInst::VConst256 { .. } | MInst::VConst512 { .. } => true,
        // Its `EVEX` twin with the same literal operand.
        MInst::VexAluPool256 { op, .. } => alu(op).is_some_and(|e| e.enabled(VecLen::L256, features)),
        // `vpternlogq` selecting the bits of a mask from the literal pool
        // (`Emit::blend_upper`).
        MInst::VexAluImm256 { op: sse::VPBLENDD, .. } => true,
        _ => matches!(as_evex(mi), Some(MInst::Evex { op, ll, .. }) if op.enabled(ll, features)),
    }
}

/// Whether `mi`, which [`takes_upper`], takes more instructions with an
/// upper register than without: `vpblendd` becomes a mask load from the
/// literal pool and `vpternlogq` ([`BLEND_SELECT`]), often after a copy.
pub(crate) fn dearer_upper(mi: &MInst) -> bool {
    matches!(mi, MInst::VexAluImm256 { op: sse::VPBLENDD, .. })
}

/// The `EVEX` twin of `mi` together with whether any register operand of
/// the original instruction is in `xmm16..xmm31`.
fn as_evex_inner(mi: &MInst) -> Option<(MInst, bool)> {
    let ll = VecLen::L256;
    let up = |r: Reg| r.as_preg().is_some_and(is_upper);
    Some(match *mi {
        MInst::VexAlu256 { op, rd, rn, rm } => {
            (MInst::Evex { op: alu(op)?, ll, rd, rn, rm, imm: 0 }, up(rd) || up(rn) || up(rm))
        }
        MInst::VexAluImm256 { op: sse::PALIGNR, rd, rn, rm, imm } => {
            (MInst::Evex { op: &evex::VPALIGNR, ll, rd, rn, rm, imm }, up(rd) || up(rn) || up(rm))
        }
        // Each 128-bit half of `vperm2i128` is either half of either
        // input; `vshufi64x2` takes its low half from its first input and
        // its high half from its second: pass the inputs the halves come
        // from. No twin when a half is zeroed instead.
        MInst::VexAluImm256 { op: sse::VPERM2I128, rd, rn, rm, imm } if imm & 0x88 == 0 => {
            let from = |bit: u8| if imm & bit != 0 { rm } else { rn };
            (
                MInst::Evex { op: &evex::VSHUFI64X2, ll, rd, rn: from(0x02), rm: from(0x20), imm: (imm & 1) | (imm >> 4 & 1) << 1 },
                up(rd) || up(rn) || up(rm),
            )
        }
        MInst::VConcat { rd, lo, hi } => {
            (MInst::Evex { op: &evex::VINSERTI32X4, ll, rd, rn: lo, rm: hi, imm: 1 }, up(rd) || up(lo) || up(hi))
        }
        MInst::VHalfHi { rd, rn } => {
            (MInst::Evex { op: &evex::VEXTRACTI32X4, ll, rd, rn, rm: rn, imm: 1 }, up(rd) || up(rn))
        }
        MInst::VexUn256 { op: sse::VPBROADCASTD, rd, rn } => {
            (MInst::Evex { op: &evex::VPBROADCASTD, ll, rd, rn, rm: rn, imm: 0 }, up(rd) || up(rn))
        }
        MInst::VexUn256 { op: sse::VPBROADCASTQ, rd, rn } => {
            (MInst::Evex { op: &evex::VPBROADCASTQ, ll, rd, rn, rm: rn, imm: 0 }, up(rd) || up(rn))
        }
        MInst::VexUnImm256 { op, rd, rn, imm } => {
            (MInst::Evex { op: un_imm(op)?, ll, rd, rn, rm: rn, imm }, up(rd) || up(rn))
        }
        MInst::VexShiftImm256 { op, ext, rd, rn, amt } => {
            (MInst::Evex { op: shift_imm(op, ext)?, ll, rd, rn, rm: rn, imm: amt }, up(rd) || up(rn))
        }
        _ => return None,
    })
}

/// The `EVEX` instruction that computes what the 256-bit `VEX` instruction
/// `mi` computes, on the same registers.
pub(crate) fn as_evex(mi: &MInst) -> Option<MInst> {
    as_evex_inner(mi).map(|(twin, _)| twin)
}

/// The `EVEX` twin of `mi` when any register operand of the original
/// instruction is in `xmm16..xmm31`.
///
/// Checked on the original instruction rather than the twin: a twin may
/// drop an unread input register (such as `vperm2i128` -> `vshufi64x2` when
/// both halves come from one input), and falling back to `VEX` on the
/// original instruction would still attempt to encode that dropped upper
/// register.
pub(crate) fn as_evex_for_upper(mi: &MInst) -> Option<MInst> {
    let (twin, has_upper) = as_evex_inner(mi)?;
    has_upper.then_some(twin)
}

/// `rd = op(rn, rm)`: the `EVEX` row with the same opcode and lanes.
pub(crate) fn alu(op: SseOp) -> Option<&'static EvexOp> {
    Some(match op {
        sse::PADDD => &evex::VPADDD,
        sse::PADDQ => &evex::VPADDQ,
        sse::PSUBD => &evex::VPSUBD,
        sse::PSUBQ => &evex::VPSUBQ,
        sse::PMULLD => &evex::VPMULLD,
        sse::PMULUDQ => &evex::VPMULUDQ,
        sse::PMULDQ => &evex::VPMULDQ,
        // Bitwise: every lane width computes the same bits.
        sse::PAND => &evex::VPANDQ,
        sse::PANDN => &evex::VPANDNQ,
        sse::POR => &evex::VPORQ,
        sse::PXOR => &evex::VPXORQ,
        sse::PUNPCKLDQ => &evex::VPUNPCKLDQ,
        sse::PUNPCKHDQ => &evex::VPUNPCKHDQ,
        sse::PUNPCKLQDQ => &evex::VPUNPCKLQDQ,
        sse::PUNPCKHQDQ => &evex::VPUNPCKHQDQ,
        _ => return None,
    })
}

/// `rd = op(rn, imm)`.
fn un_imm(op: SseOp) -> Option<&'static EvexOp> {
    Some(match op {
        sse::VPERMQ => &evex::VPERMQ_I,
        sse::PSHUFD => &evex::VPSHUFD,
        _ => return None,
    })
}

/// `rd = rn` shifted by an immediate: the shift group `op` and its `/ext`.
fn shift_imm(op: SseOp, ext: u8) -> Option<&'static EvexOp> {
    Some(match (op, ext) {
        (sse::PSHIFTD, 2) => &evex::VPSRLD_I,
        (sse::PSHIFTD, 4) => &evex::VPSRAD_I,
        (sse::PSHIFTD, 6) => &evex::VPSLLD_I,
        (sse::PSHIFTQ, 2) => &evex::VPSRLQ_I,
        (sse::PSHIFTQ, 6) => &evex::VPSLLQ_I,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::VexMap;
    use crate::regs::simd;
    use forge_codegen::Reg;

    pub(super) fn r(n: u8) -> Reg {
        Reg::preg(simd(n))
    }

    /// Every twin has the opcode map, prefix and opcode byte of its `VEX`
    /// form (a shift also its `/ext`), and an operand order that reads the
    /// same registers: the two encodings differ in their prefix only.
    #[test]
    fn evex_twins_share_the_vex_opcode() {
        let ops = [
            sse::PADDD, sse::PADDQ, sse::PSUBD, sse::PSUBQ, sse::PMULLD, sse::PMULUDQ, sse::PMULDQ, sse::PAND, sse::PANDN,
            sse::POR, sse::PXOR, sse::PUNPCKLDQ, sse::PUNPCKHDQ, sse::PUNPCKLQDQ, sse::PUNPCKHQDQ,
        ];
        let same = |op: SseOp, e: &EvexOp| {
            let (map, pp, _, opc) = op.to_vex().unwrap();
            assert!(map == e.map && pp == e.pp && opc == e.opcode, "{op:?} vs {}", e.name);
        };
        for op in ops {
            let Some(MInst::Evex { op: e, ll: VecLen::L256, rd, rn, rm, imm: 0 }) =
                as_evex(&MInst::VexAlu256 { op, rd: r(1), rn: r(2), rm: r(3) })
            else {
                panic!("{op:?} has no twin")
            };
            same(op, e);
            assert_eq!((rd, rn, rm), (r(1), r(2), r(3)));
        }
        for op in [sse::VPERMQ, sse::PSHUFD] {
            let Some(MInst::Evex { op: e, rd, rm, imm: 0x4E, .. }) = as_evex(&MInst::VexUnImm256 { op, rd: r(1), rn: r(2), imm: 0x4E }) else {
                panic!("{op:?} has no twin")
            };
            same(op, e);
            assert!(e.form.vvvv.is_none());
            assert_eq!((rd, rm), (r(1), r(2)));
        }
        for (op, ext) in [(sse::PSHIFTD, 2), (sse::PSHIFTD, 4), (sse::PSHIFTD, 6), (sse::PSHIFTQ, 2), (sse::PSHIFTQ, 6)] {
            let Some(MInst::Evex { op: e, rd, rm, imm: 7, .. }) =
                as_evex(&MInst::VexShiftImm256 { op, ext, rd: r(1), rn: r(2), amt: 7 })
            else {
                panic!("{op:?} /{ext} has no twin")
            };
            same(op, e);
            assert_eq!(e.form.reg, evex::RegSlot::Digit(ext));
            assert_eq!((rd, rm), (r(1), r(2)));
        }
        let Some(MInst::Evex { op: e, .. }) =
            as_evex(&MInst::VexAluImm256 { op: sse::PALIGNR, rd: r(1), rn: r(2), rm: r(3), imm: 8 })
        else {
            panic!("palignr has no twin")
        };
        same(sse::PALIGNR, e);
        assert_eq!(e.map, VexMap::Of3a);
        // No twin: a `VEX` blend has no `EVEX` form with an immediate.
        assert!(as_evex(&MInst::VexAluImm256 { op: sse::VPBLENDD, rd: r(1), rn: r(2), rm: r(3), imm: 8 }).is_none());
    }

    /// `vpternlog` on 64 bits: bit `i` of the result is bit
    /// `a_i << 2 | b_i << 1 | c_i` of `imm`.
    fn tern(imm: u8, a: u64, b: u64, c: u64) -> u64 {
        (0..64).fold(0, |r, i| {
            let idx = (a >> i & 1) << 2 | (b >> i & 1) << 1 | (c >> i & 1);
            r | u64::from(imm >> idx & 1) << i
        })
    }

    /// The blend of `xmm16..xmm31` takes the bits of `b` under the mask and
    /// those of `a` elsewhere, from a destination holding either input.
    #[test]
    fn blend_select_takes_b_under_the_mask() {
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..1000 {
            let mut next = || {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                x
            };
            let (a, b, m) = (next(), next(), next());
            let want = (m & b) | (!m & a);
            assert_eq!(tern(BLEND_SELECT, a, b, m), want);
            assert_eq!(tern(crate::inst::tern_permute(BLEND_SELECT, [1, 0, 2]), b, a, m), want);
        }
    }

    /// `vshufi64x2` on the twin's inputs picks the 128-bit halves
    /// `vperm2i128` picks, for every immediate that zeroes no half.
    #[test]
    fn vperm2i128_twin_picks_the_same_halves() {
        // Halves 0, 1 of `a` (register 1) and 2, 3 of `b` (register 2).
        let half = |r: Reg, h: u8| if r == super::tests::r(1) { h } else { 2 + h };
        for imm in 0..=255u8 {
            let mi = MInst::VexAluImm256 { op: sse::VPERM2I128, rd: r(0), rn: r(1), rm: r(2), imm };
            let twin = as_evex(&mi);
            if imm & 0x88 != 0 {
                assert!(twin.is_none(), "{imm:#x} zeroes a half");
                continue;
            }
            let Some(MInst::Evex { op, rn, rm, imm: i, .. }) = twin else { panic!("{imm:#x}") };
            assert_eq!(op.name, "vshufi64x2");
            let want = [imm & 3, imm >> 4 & 3];
            let got = [half(rn, i & 1), half(rm, i >> 1 & 1)];
            assert_eq!(got, want, "{imm:#x}");
        }
    }

    /// Any upper register in the original `vperm2i128` selects its EVEX twin,
    /// even when the twin drops that unread input (`imm & 0x22 == 0` drops
    /// `rm`, `imm & 0x22 == 0x22` drops `rn`).
    #[test]
    fn vperm2i128_upper_operand_always_selects_evex_twin() {
        for imm in 0..=255u8 {
            if imm & 0x88 != 0 {
                continue;
            }
            for mask in 0..8u8 {
                let rd = if mask & 1 != 0 { 16 } else { 1 };
                let rn = if mask & 2 != 0 { 18 } else { 2 };
                let rm = if mask & 4 != 0 { 31 } else { 3 };
                let mi = MInst::VexAluImm256 { op: sse::VPERM2I128, rd: r(rd), rn: r(rn), rm: r(rm), imm };
                let twin = as_evex_for_upper(&mi);
                if mask == 0 {
                    assert!(twin.is_none(), "all-low vperm2i128 imm={imm:#x} should stay VEX");
                } else {
                    assert_eq!(twin, as_evex(&mi), "upper vperm2i128 mask={mask:#b} imm={imm:#x} must take EVEX twin");
                }
            }
        }
    }

    /// A twin is used only where the function may execute it.
    #[test]
    fn twins_need_their_features() {
        let palignr = MInst::VexAluImm256 { op: sse::PALIGNR, rd: r(1), rn: r(2), rm: r(3), imm: 8 };
        let add = MInst::VexAlu256 { op: sse::PADDQ, rd: r(1), rn: r(2), rm: r(3) };
        let vl = X86Features { avx: true, avx2: true, avx512f: true, avx512vl: true, ..X86Features::default() };
        let bw = X86Features { avx512bw: true, ..vl };
        let no_vl = X86Features { avx512vl: false, ..vl };
        assert!(takes_upper(&add, &vl) && !takes_upper(&add, &no_vl));
        assert!(!takes_upper(&palignr, &vl) && takes_upper(&palignr, &bw));
    }
}
