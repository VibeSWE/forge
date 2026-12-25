//! Lowering of the 512-bit vector instructions to AVX-512 (`zmm`).
//!
//! Only a function with AVX512F gets here: `Lower::run` refuses a `v512`
//! in any other. An operation is one `EVEX.512` instruction when the
//! function has the feature that instruction needs (AVX512BW for byte and
//! word lanes, AVX512DQ for a few 64-bit ones). Otherwise, and for the
//! operations AVX-512 has no instruction for, the two 256-bit halves go
//! through the 256-bit lowering (AVX512F implies AVX2) and are joined
//! again: `vextracti64x4` / `vinserti64x4`. The result is the same, only
//! slower.
//!
//! Comparisons write the opmask scratch `k1`, which never outlives the
//! machine instruction that writes it (`MInst::EvexCmpVec`,
//! `MInst::EvexToGpr`): masks reach the IR as vectors or integers only.

use super::*;
use crate::encode::{KWidth, VecLen};
use crate::evex::{self, EvexOp};

const L512: VecLen = VecLen::L512;

/// Index of a lane size in the `[b, w, d, q]` instruction tables.
fn lane_index(shape: VecShape) -> usize {
    shape.lane_bits().trailing_zeros() as usize - 3
}

/// The `vpcmp` predicate of `cc`, and whether it is the unsigned form.
fn icmp_predicate(cc: IntCC) -> (u8, bool) {
    match cc {
        IntCC::Eq => (0, false),
        IntCC::Ne => (4, false),
        IntCC::Slt => (1, false),
        IntCC::Sle => (2, false),
        IntCC::Sge => (5, false),
        IntCC::Sgt => (6, false),
        IntCC::Ult => (1, true),
        IntCC::Ule => (2, true),
        IntCC::Uge => (5, true),
        IntCC::Ugt => (6, true),
    }
}

/// The `vcmpp{s,d}` predicate of `cc` and whether the operands swap: the
/// predicates of the 128- and 256-bit lowering, so all widths agree on
/// NaNs (`ne` is true for unordered lanes, the others false).
fn fcmp_predicate(cc: FloatCC) -> (u8, bool) {
    match cc {
        FloatCC::Eq => (0, false),
        FloatCC::Lt => (1, false),
        FloatCC::Le => (2, false),
        FloatCC::Uno => (3, false),
        FloatCC::Ne => (4, false),
        FloatCC::Ord => (7, false),
        FloatCC::Gt => (1, true),
        FloatCC::Ge => (2, true),
    }
}

impl<'a> Lower<'a> {
    /// Whether `inst` reads or produces a 512-bit vector and so belongs to
    /// [`Self::lower_vector512`].
    pub(super) fn is_v512_inst(&self, inst: Inst) -> bool {
        match *self.f.inst(inst) {
            InstData::Splat { shape, .. }
            | InstData::ExtractLane { shape, .. }
            | InstData::InsertLane { shape, .. }
            | InstData::VUnary { shape, .. }
            | InstData::VBinary { shape, .. }
            | InstData::VIcmp { shape, .. }
            | InstData::VFcmp { shape, .. }
            | InstData::VReduce { shape, .. }
            | InstData::VBitmask { shape, .. } => shape.bits() == 512,
            InstData::VSelect { args } => self.ty(args[0]) == Type::V512,
            InstData::VConcat { args } => self.ty(args[0]) == Type::V256,
            InstData::VHalf { arg, .. } => self.ty(arg) == Type::V512,
            _ => false,
        }
    }

    pub(super) fn lower_vector512(&mut self, inst: Inst) -> R<()> {
        let f = self.f;
        let rd = self.vreg(f.first_result(inst));
        match *f.inst(inst) {
            InstData::VConcat { args: [lo, hi] } => {
                // A constant tree (`vconcat` of `vconcat`s of constants) is one constant.
                if let (Some(l), Some(h)) = (self.const_words(lo), self.const_words(hi)) {
                    let mut bits = [0u64; 8];
                    bits[..4].copy_from_slice(&l);
                    bits[4..].copy_from_slice(&h);
                    self.consume(lo);
                    self.consume(hi);
                    self.const512_into(rd, bits);
                    return Ok(());
                }
                let lo = self.reg(lo);
                let hi = self.reg(hi);
                self.join256(rd, lo, hi)?;
            }
            InstData::VHalf { hi, arg } => {
                let rn = self.reg(arg);
                if hi {
                    self.evex(&evex::VEXTRACTI64X4, rd, rn, rn, 1)?;
                } else {
                    self.emit(MInst::VMov { rd, rn });
                }
            }
            InstData::Splat { shape, arg } => {
                if let Some(c) = self.iconst(arg) {
                    self.consume(arg);
                    let w = Self::lane_splat(shape, c)[0];
                    self.const512_into(rd, [w; 8]);
                    return Ok(());
                }
                let rn = self.reg(arg);
                self.splat512(shape, rd, rn)?;
            }
            InstData::ExtractLane { shape, lane, arg } => {
                let rn = self.reg(arg);
                let per = (128 / shape.lane_bits()) as u8;
                let q = self.quarter(rn, lane / per)?;
                self.extract_lane(shape.half(), lane % per, rd, q);
            }
            InstData::InsertLane { shape, lane, args } => {
                let rn = self.reg(args[0]);
                let rm = self.reg(args[1]);
                let per = (128 / shape.lane_bits()) as u8;
                let q = self.quarter(rn, lane / per)?;
                let t = self.new_vec();
                self.insert_lane(shape.half(), lane % per, t, q, rm);
                self.evex(&evex::VINSERTI32X4, rd, rn, t, lane / per)?;
            }
            InstData::VUnary { op, shape, arg } => {
                if op == UnaryOp::Bnot && self.fuse_ternlog_dag(inst, 512, rd) {
                    return Ok(());
                }
                let rn = self.reg(arg);
                self.vunary512(op, shape, rd, rn)?;
            }
            InstData::VBinary { op, shape, args } => self.lower_vbinary512(inst, op, shape, args, rd)?,
            InstData::VIcmp { cc, shape, args } => {
                let rn = self.reg(args[0]);
                let rm = self.reg(args[1]);
                let (imm, unsigned) = icmp_predicate(cc);
                let s = lane_index(shape);
                let cmp: &'static EvexOp = if unsigned {
                    [&evex::VPCMPUB, &evex::VPCMPUW, &evex::VPCMPUD, &evex::VPCMPUQ][s]
                } else {
                    [&evex::VPCMPB, &evex::VPCMPW, &evex::VPCMPD, &evex::VPCMPQ][s]
                };
                match self.mask_to_vec(shape) {
                    Some(to_vec) if self.has(cmp) => self.emit(MInst::EvexCmpVec { cmp, to_vec, rd, rn, rm, imm }),
                    // Byte and word lanes without AVX512BW: two 256-bit compares.
                    _ => {
                        let half = shape.narrower().expect("512-bit shape");
                        let (a_hi, b_hi) = (self.hi256(rn)?, self.hi256(rm)?);
                        let (r_lo, r_hi) = (self.new_vec(), self.new_vec());
                        self.vicmp256(cc, half, r_lo, rn, rm);
                        self.vicmp256(cc, half, r_hi, a_hi, b_hi);
                        self.join256(rd, r_lo, r_hi)?;
                    }
                }
            }
            InstData::VFcmp { cc, shape, args } => {
                let (imm, swap) = fcmp_predicate(cc);
                let (a, b) = if swap { (args[1], args[0]) } else { (args[0], args[1]) };
                let rn = self.reg(a);
                let rm = self.reg(b);
                let cmp: &'static EvexOp = if shape == VecShape::F32x16 { &evex::VCMPPS } else { &evex::VCMPPD };
                let to_vec = self.mask_to_vec(shape).expect("32- and 64-bit lanes convert with AVX512F");
                self.emit(MInst::EvexCmpVec { cmp, to_vec, rd, rn, rm, imm });
            }
            InstData::VSelect { args: [m, a, b] } => {
                // Bitwise `m ? a : b`, which is what `vselect` is: one
                // `vpternlogq` with `m` as its destination operand.
                let rm = self.reg(m);
                let ra = self.reg(a);
                let rb = self.reg(b);
                self.ternary(rd, rm, ra, rb, 0xCA)?;
            }
            InstData::VBitmask { shape, arg } => {
                if self.fuse_compare_bitmask(shape, arg, inst, rd) || self.fuse_blend_bitmask(shape, arg, inst, rd) {
                    return Ok(());
                }
                let rn = self.reg(arg);
                self.vbitmask512(shape, rd, rn)?;
            }
            InstData::VReduce { op, shape, arg } => {
                if shape == VecShape::I64x8 && let Some((native, ll)) = self.packed_qword_minmax(op, VecShape::I64x4) {
                    let rn = self.reg(arg);
                    let (hi, sum) = (self.new_vec(), self.new_vec());
                    self.evex(&evex::VEXTRACTI64X4, hi, rn, rn, 1)?;
                    self.emit(MInst::Evex { op: native, ll, rd: sum, rn, rm: hi, imm: 0 });
                    assert!(self.vreduce_tree(op, VecShape::I64x4, rd, sum)?);
                    return Ok(());
                }
                // In lane order, as the 128- and 256-bit lowering does
                // (float addition is not associative): each 128-bit
                // quarter is extracted once, its lanes one by one.
                let rn = self.reg(arg);
                let lt = shape.lane_ty();
                let half = shape.half();
                let per = half.lanes() as u8;
                let mut acc = None;
                for q in 0..4u8 {
                    let part = self.quarter(rn, q)?;
                    for k in 0..per {
                        let x = self.new_vreg(class_of(lt));
                        self.extract_lane(half, k, x, part);
                        acc = Some(match acc {
                            None => x,
                            Some(a) => {
                                let last = q == 3 && k + 1 == per;
                                let r = if last { rd } else { self.new_vreg(class_of(lt)) };
                                self.binary_rrr(op, lt, r, a, x)?;
                                r
                            }
                        });
                    }
                }
            }
            _ => return unsupported("512-bit vector instruction"),
        }
        Ok(())
    }

    /// `VHalf` of a `v256` that is itself a `VHalf` of a `v512`: one
    /// 128-bit quarter, a single `vextracti32x4` (or a move of the low one).
    pub(super) fn fold_quarter(&mut self, inst: Inst, hi: bool, arg: Value, rd: Reg) -> R<bool> {
        let Some(d) = self.fusable(arg, inst) else { return Ok(false) };
        let InstData::VHalf { hi: upper, arg: x } = *self.f.inst(d) else { return Ok(false) };
        if self.ty(x) != Type::V512 {
            return Ok(false);
        }
        self.fuse(d);
        let rn = self.reg(x);
        let q = 2 * u8::from(upper) + u8::from(hi);
        if q == 0 {
            self.emit(MInst::VMov { rd, rn });
        } else {
            self.evex(&evex::VEXTRACTI32X4, rd, rn, rn, q)?;
        }
        Ok(true)
    }

    // ------------------------------------------------------------ helpers

    /// Whether the function's features enable `op` at 512 bits.
    fn has(&self, op: &EvexOp) -> bool {
        op.enabled(L512, &self.c.features)
    }

    /// `op` at 512 bits; see `MInst::Evex` for the operand roles. A form
    /// the function's features do not enable is a clean error, never an
    /// instruction (the callers check first; this is the backstop).
    fn evex(&mut self, op: &'static EvexOp, rd: Reg, rn: Reg, rm: Reg, imm: u8) -> R<()> {
        if !self.has(op) {
            return unsupported(format!("`{}` on 512-bit vectors without the target feature it needs", op.name));
        }
        self.emit(MInst::Evex { op, ll: L512, rd, rn, rm, imm });
        Ok(())
    }

    /// `rd = op(ra, rb, rc, imm)` for an instruction that reads its
    /// destination (`vpternlogq`).
    fn ternary(&mut self, rd: Reg, ra: Reg, rb: Reg, rc: Reg, imm: u8) -> R<()> {
        let op = &evex::VPTERNLOGQ;
        if !self.has(op) {
            return unsupported("`vpternlogq` without AVX512F");
        }
        self.emit(MInst::EvexTern { op, ll: L512, rd, ra, rb, rc, imm });
        Ok(())
    }

    /// The instruction that turns the `k1` of a compare on `shape` into a
    /// vector of all-ones and zero lanes, if the function can do it.
    fn mask_to_vec(&self, shape: VecShape) -> Option<&'static EvexOp> {
        let s = lane_index(shape);
        let m2v: &'static EvexOp = [&evex::VPMOVM2B, &evex::VPMOVM2W, &evex::VPMOVM2D, &evex::VPMOVM2Q][s];
        if self.has(m2v) {
            return Some(m2v);
        }
        // AVX512F alone: `vpternlog{d,q} rd{k1}{z}, rd, rd, $0xff`.
        match s {
            2 => Some(&evex::VPTERNLOGD),
            3 => Some(&evex::VPTERNLOGQ),
            _ => None,
        }
    }

    /// Interns the words of a 512-bit constant.
    pub(super) fn const512_idx(&mut self, bits: [u64; 8]) -> u32 {
        let pool = &mut self.c.consts512;
        let idx = pool.iter().position(|c| *c == bits).unwrap_or_else(|| {
            pool.push(bits);
            pool.len() - 1
        });
        idx as u32
    }

    /// Interns the words of a 256-bit literal.
    pub(super) fn const256_idx(&mut self, bits: [u64; 4]) -> u32 {
        let pool = &mut self.c.consts256;
        let idx = pool.iter().position(|c| *c == bits).unwrap_or_else(|| {
            pool.push(bits);
            pool.len() - 1
        });
        idx as u32
    }

    pub(super) fn const512_into(&mut self, rd: Reg, bits: [u64; 8]) {
        let idx = self.const512_idx(bits);
        self.emit(MInst::VConst512 { rd, idx });
    }

    fn const512(&mut self, bits: [u64; 8]) -> Reg {
        let c = self.new_vec();
        self.const512_into(c, bits);
        c
    }

    /// A 512-bit constant with `lane` in every lane of `shape`.
    fn splat_const512(&mut self, shape: VecShape, lane: u64) -> Reg {
        let w = Self::lane_splat(shape, lane)[0];
        self.const512([w; 8])
    }

    /// The 64-bit words of `v` if it is a constant vector: a `vconst`, a
    /// `splat` of an integer constant, or a `vconcat` of those, at any width.
    pub(super) fn const_words(&self, v: Value) -> Option<SmallVec<[u64; 8]>> {
        match *self.f.value_inst_data(self.f.resolve(v))? {
            InstData::Vconst { bits } => Some(SmallVec::from_slice(&bits)),
            InstData::Splat { shape, arg } => {
                let w = Self::lane_splat(shape, self.iconst(arg)?)[0];
                Some(SmallVec::from_elem(w, shape.bits() as usize / 64))
            }
            InstData::VConcat { args: [lo, hi] } => {
                let mut w = self.const_words(lo)?;
                w.extend_from_slice(&self.const_words(hi)?);
                Some(w)
            }
            _ => None,
        }
    }

    /// The constant every lane of the `v512` `v` holds when read as
    /// `shape`, if it is a constant splat there.
    fn const_splat512(&self, v: Value, shape: VecShape) -> Option<u64> {
        let bits = self.const_words(v)?;
        if bits.len() != 8 {
            return None;
        }
        let lb = shape.lane_bits();
        let mask = shape.lane_ty().mask();
        let lane = |i: u32| (bits[(i * lb / 64) as usize] >> (i * lb % 64)) & mask;
        (1..shape.lanes()).all(|i| lane(i) == lane(0)).then(|| lane(0))
    }

    /// The high 256 bits of the `v512` in `rn`. Its low half is `rn`
    /// itself, read as a `ymm`.
    fn hi256(&mut self, rn: Reg) -> R<Reg> {
        let t = self.new_vec();
        self.evex(&evex::VEXTRACTI64X4, t, rn, rn, 1)?;
        Ok(t)
    }

    /// `rd = hi:lo`, two `v256` into a `v512`.
    fn join256(&mut self, rd: Reg, lo: Reg, hi: Reg) -> R<()> {
        self.evex(&evex::VINSERTI64X4, rd, lo, hi, 1)
    }

    /// The 128-bit quarter `q` of the `v512` in `rn` (`rn` itself for the
    /// lowest one, read as an `xmm`).
    fn quarter(&mut self, rn: Reg, q: u8) -> R<Reg> {
        if q == 0 {
            return Ok(rn);
        }
        let t = self.new_vec();
        self.evex(&evex::VEXTRACTI32X4, t, rn, rn, q)?;
        Ok(t)
    }

    fn splat512(&mut self, shape: VecShape, rd: Reg, rn: Reg) -> R<()> {
        let op: &'static EvexOp = match shape {
            VecShape::I8x64 => &evex::VPBROADCASTB_R,
            VecShape::I16x32 => &evex::VPBROADCASTW_R,
            VecShape::I32x16 => &evex::VPBROADCASTD_R,
            VecShape::I64x8 => &evex::VPBROADCASTQ_R,
            // The float is in an `xmm`: broadcast its low lane.
            VecShape::F32x16 => &evex::VPBROADCASTD,
            VecShape::F64x8 => &evex::VPBROADCASTQ,
            _ => unreachable!("512-bit shape expected"),
        };
        if self.has(op) {
            return self.evex(op, rd, rn, rn, 0);
        }
        // Bytes and words without AVX512BW: a 128-bit splat, then its
        // lane into all four (`vshufi64x2 $0`).
        let t = self.new_vec();
        self.splat(shape.half(), t, rn);
        self.evex(&evex::VSHUFI64X2, rd, t, t, 0)
    }

    fn vunary512(&mut self, op: UnaryOp, shape: VecShape, rd: Reg, rn: Reg) -> R<()> {
        let s = lane_index(shape);
        let f32s = shape == VecShape::F32x16;
        match op {
            // ~x: `vpternlogq` with x in both sources: `$0x33` is `~B`, B
            // being the `vvvv` operand (the old `rd` is ignored).
            UnaryOp::Bnot => return self.evex(&evex::VPTERNLOGQ, rd, rn, rn, 0x33),
            UnaryOp::Ineg if self.has([&evex::VPSUBB, &evex::VPSUBW, &evex::VPSUBD, &evex::VPSUBQ][s]) => {
                let z = self.const512([0; 8]);
                return self.evex([&evex::VPSUBB, &evex::VPSUBW, &evex::VPSUBD, &evex::VPSUBQ][s], rd, z, rn, 0);
            }
            UnaryOp::Fneg | UnaryOp::Fabs => {
                let sign = 1u64 << (shape.lane_bits() - 1);
                let (mask, o): (u64, &'static EvexOp) = match (op == UnaryOp::Fneg, f32s) {
                    (true, true) => (sign, &evex::VPXORD),
                    (true, false) => (sign, &evex::VPXORQ),
                    (false, true) => (!sign & 0xffff_ffff, &evex::VPANDD),
                    (false, false) => (!sign, &evex::VPANDQ),
                };
                self.emit(MInst::EvexPoolBcst { op: o, ll: L512, rd, rn, bits: mask });
                return Ok(());
            }
            UnaryOp::Sqrt => return self.evex(if f32s { &evex::VSQRTPS } else { &evex::VSQRTPD }, rd, rn, rn, 0),
            UnaryOp::SToF | UnaryOp::UToF => {
                let o: &'static EvexOp = match (op, f32s) {
                    (UnaryOp::SToF, true) => &evex::VCVTDQ2PS,
                    (UnaryOp::UToF, true) => &evex::VCVTUDQ2PS,
                    (UnaryOp::SToF, false) => &evex::VCVTQQ2PD,
                    _ => &evex::VCVTUQQ2PD,
                };
                if self.has(o) {
                    return self.evex(o, rd, rn, rn, 0);
                }
            }
            _ => {}
        }
        // Rounding, saturating conversions, and anything without its
        // feature: the 256-bit lowering on each half.
        let half = shape.narrower().expect("512-bit shape");
        let hi = self.hi256(rn)?;
        let (r_lo, r_hi) = (self.new_vec(), self.new_vec());
        self.vunary(op, half, r_lo, rn)?;
        self.vunary(op, half, r_hi, hi)?;
        self.join256(rd, r_lo, r_hi)
    }

    fn lower_vbinary512(&mut self, inst: Inst, op: BinaryOp, shape: VecShape, args: [Value; 2], rd: Reg) -> R<()> {
        if self.try_lower_qword_minmax(inst, op, shape, args, rd) {
            return Ok(());
        }
        // Bitwise select `a ^ ((a ^ b) & m)` / `(b & m) | (a & ~m)`: `vpternlogq`.
        if matches!(op, BinaryOp::Bxor | BinaryOp::Bor) && self.fuse_bitselect(inst, op, 512, args, rd) {
            return Ok(());
        }
        // Generalized 3-input bitwise DAGs -> single `vpternlogq` (before `fuse_xor3`
        // so e.g. `(a & b) ^ (a & c) ^ (b & c)` fuses all 5 ops into one `vpternlogq $0xe8`).
        if matches!(op, BinaryOp::Band | BinaryOp::Bor | BinaryOp::Bxor) && self.fuse_ternlog_dag(inst, 512, rd) {
            return Ok(());
        }
        // a ^ b ^ c: `vpternlogq $0x96`.
        if op == BinaryOp::Bxor && self.fuse_xor3(inst, 512, args, rd) {
            return Ok(());
        }
        let s = lane_index(shape);
        // (~a) & b, a & (~b): `vpandnq`.
        if op == BinaryOp::Band {
            for (k, other) in [(0, 1), (1, 0)] {
                if let Some(x) = self.fuse_bnot512(args[k], inst) {
                    let rn = self.reg(x);
                    let rm = self.reg(args[other]);
                    return self.evex(&evex::VPANDNQ, rd, rn, rm, 0);
                }
            }
        }
        if matches!(op, BinaryOp::Ishl | BinaryOp::Ushr | BinaryOp::Sshr) && s > 0 {
            let which = match op {
                BinaryOp::Ishl => 0,
                BinaryOp::Ushr => 1,
                _ => 2,
            };
            // By a constant: the immediate form.
            if let Some(k) = self.const_splat512(args[1], shape) {
                let imm: [[&'static EvexOp; 3]; 3] = [
                    [&evex::VPSLLW_I, &evex::VPSRLW_I, &evex::VPSRAW_I],
                    [&evex::VPSLLD_I, &evex::VPSRLD_I, &evex::VPSRAD_I],
                    [&evex::VPSLLQ_I, &evex::VPSRLQ_I, &evex::VPSRAQ_I],
                ];
                let o = imm[s - 1][which];
                if self.has(o) {
                    self.consume(args[1]);
                    let rn = self.reg(args[0]);
                    let k = (k % u64::from(shape.lane_bits())) as u8;
                    if k == 0 {
                        self.emit(MInst::VMov { rd, rn });
                        return Ok(());
                    }
                    // `x << 1` is `x + x`, which more ports execute.
                    let add = [&evex::VPADDW, &evex::VPADDD, &evex::VPADDQ][s - 1];
                    if which == 0 && k == 1 && self.has(add) {
                        return self.evex(add, rd, rn, rn, 0);
                    }
                    return self.evex(o, rd, rn, rn, k);
                }
            }
            // By a vector: the count of each lane, modulo the lane width.
            let var: [[&'static EvexOp; 3]; 3] = [
                [&evex::VPSLLVW, &evex::VPSRLVW, &evex::VPSRAVW],
                [&evex::VPSLLVD, &evex::VPSRLVD, &evex::VPSRAVD],
                [&evex::VPSLLVQ, &evex::VPSRLVQ, &evex::VPSRAVQ],
            ];
            let o = var[s - 1][which];
            if self.has(o) {
                let rn = self.reg(args[0]);
                let rm = self.reg(args[1]);
                let m = self.splat_const512(shape, u64::from(shape.lane_bits() - 1));
                let count = self.new_vec();
                self.evex(&evex::VPANDQ, count, rm, m, 0)?;
                return self.evex(o, rd, rn, count, 0);
            }
        }
        if self.try_fuse_evex_bcst_binary(inst, op, shape, args, rd) {
            return Ok(());
        }
        let rn = self.reg(args[0]);
        let rm = self.reg(args[1]);
        self.vbinary512(op, shape, rd, rn, rm)
    }

    fn vbinary512(&mut self, op: BinaryOp, shape: VecShape, rd: Reg, rn: Reg, rm: Reg) -> R<()> {
        let s = lane_index(shape);
        let f32s = shape == VecShape::F32x16;
        let native: Option<&'static EvexOp> = match op {
            BinaryOp::Iadd => Some([&evex::VPADDB, &evex::VPADDW, &evex::VPADDD, &evex::VPADDQ][s]),
            BinaryOp::Isub => Some([&evex::VPSUBB, &evex::VPSUBW, &evex::VPSUBD, &evex::VPSUBQ][s]),
            BinaryOp::Imul => [None, Some(&evex::VPMULLW), Some(&evex::VPMULLD), Some(&evex::VPMULLQ)][s],
            BinaryOp::Band => Some(&evex::VPANDQ),
            BinaryOp::Bor => Some(&evex::VPORQ),
            BinaryOp::Bxor => Some(&evex::VPXORQ),
            BinaryOp::Smin => Some([&evex::VPMINSB, &evex::VPMINSW, &evex::VPMINSD, &evex::VPMINSQ][s]),
            BinaryOp::Smax => Some([&evex::VPMAXSB, &evex::VPMAXSW, &evex::VPMAXSD, &evex::VPMAXSQ][s]),
            BinaryOp::Umin => Some([&evex::VPMINUB, &evex::VPMINUW, &evex::VPMINUD, &evex::VPMINUQ][s]),
            BinaryOp::Umax => Some([&evex::VPMAXUB, &evex::VPMAXUW, &evex::VPMAXUD, &evex::VPMAXUQ][s]),
            BinaryOp::Fadd => Some(if f32s { &evex::VADDPS } else { &evex::VADDPD }),
            BinaryOp::Fsub => Some(if f32s { &evex::VSUBPS } else { &evex::VSUBPD }),
            BinaryOp::Fmul => Some(if f32s { &evex::VMULPS } else { &evex::VMULPD }),
            BinaryOp::Fdiv => Some(if f32s { &evex::VDIVPS } else { &evex::VDIVPD }),
            _ => None,
        };
        if let Some(o) = native.filter(|o| self.has(o)) {
            return self.evex(o, rd, rn, rm, 0);
        }
        if op == BinaryOp::Imul && shape == VecShape::I64x8 {
            // No `vpmullq` (AVX512DQ): the low 64 bits of the product from
            // three 32x32 multiplies, `lo(a)*lo(b) + (hi(a)*lo(b) + lo(a)*hi(b)) << 32`.
            let (a_hi, b_hi) = (self.new_vec(), self.new_vec());
            self.evex(&evex::VPSRLQ_I, a_hi, rn, rn, 32)?;
            self.evex(&evex::VPSRLQ_I, b_hi, rm, rm, 32)?;
            let (lo, t1, t2) = (self.new_vec(), self.new_vec(), self.new_vec());
            self.evex(&evex::VPMULUDQ, lo, rn, rm, 0)?;
            self.evex(&evex::VPMULUDQ, t1, a_hi, rm, 0)?;
            self.evex(&evex::VPMULUDQ, t2, rn, b_hi, 0)?;
            let (cross, shifted) = (self.new_vec(), self.new_vec());
            self.evex(&evex::VPADDQ, cross, t1, t2, 0)?;
            self.evex(&evex::VPSLLQ_I, shifted, cross, cross, 32)?;
            return self.evex(&evex::VPADDQ, rd, lo, shifted, 0);
        }
        if op == BinaryOp::Fcopysign {
            // The sign of `rm`, the rest of `rn`: `vpternlog{d,q} $0xD8` with `{1toN}` broadcast sign mask.
            let sign = 1u64 << (shape.lane_bits() - 1);
            let o: &'static EvexOp = if f32s { &evex::VPTERNLOGD } else { &evex::VPTERNLOGQ };
            self.emit(MInst::EvexTernPoolBcst { op: o, ll: L512, rd, ra: rn, rb: rm, bits: sign, imm: 0xD8 });
            return Ok(());
        }
        // Rust float min/max (NaN and signed-zero rules), 8-bit shifts and
        // multiplies, and byte/word lanes without AVX512BW: two halves.
        let half = shape.narrower().expect("512-bit shape");
        let (a_hi, b_hi) = (self.hi256(rn)?, self.hi256(rm)?);
        let (r_lo, r_hi) = (self.new_vec(), self.new_vec());
        self.vbinary256(op, half, r_lo, rn, rm)?;
        self.vbinary256(op, half, r_hi, a_hi, b_hi)?;
        self.join256(rd, r_lo, r_hi)
    }

    /// If `v` is a fusable `~x` (`vbnot`, or `vbxor` with all ones), fuses
    /// it and returns `x`.
    fn fuse_bnot512(&mut self, v: Value, user: Inst) -> Option<Value> {
        let d = self.fusable(v, user)?;
        match *self.f.inst(d) {
            InstData::VUnary { op: UnaryOp::Bnot, arg, .. } => {
                self.fuse(d);
                Some(arg)
            }
            InstData::VBinary { op: BinaryOp::Bxor, args: [a, b], .. } => {
                let ones = |me: &Self, x: Value| me.const_words(x).is_some_and(|w| w.len() == 8 && w.iter().all(|&w| w == u64::MAX));
                let (x, c) = if ones(self, b) {
                    (a, b)
                } else if ones(self, a) {
                    (b, a)
                } else {
                    return None;
                };
                self.fuse(d);
                self.consume(c);
                Some(x)
            }
            _ => None,
        }
    }

    /// The bitmask of a compare whose lanes are as wide as the mask's,
    /// used by nothing else: one `vpcmp`/`vcmpp*` into `k1`, and `kmov` to
    /// `rd`, with no mask vector in between (`simd_bitmask(simd_lt(a, b))`,
    /// what the AVX-512 `_mm512_cmp*_mask` intrinsics are).
    fn fuse_compare_bitmask(&mut self, shape: VecShape, arg: Value, user: Inst, rd: Reg) -> bool {
        let Some(d) = self.fusable(arg, user) else { return false };
        let (cmp, imm, a, b): (&'static EvexOp, u8, Value, Value) = match *self.f.inst(d) {
            InstData::VIcmp { cc, shape: cs, args } if cs.lane_bits() == shape.lane_bits() => {
                let (imm, unsigned) = icmp_predicate(cc);
                let s = lane_index(cs);
                let cmp: &'static EvexOp = if unsigned {
                    [&evex::VPCMPUB, &evex::VPCMPUW, &evex::VPCMPUD, &evex::VPCMPUQ][s]
                } else {
                    [&evex::VPCMPB, &evex::VPCMPW, &evex::VPCMPD, &evex::VPCMPQ][s]
                };
                (cmp, imm, args[0], args[1])
            }
            InstData::VFcmp { cc, shape: cs, args } if cs.lane_bits() == shape.lane_bits() => {
                let (imm, swap) = fcmp_predicate(cc);
                let cmp: &'static EvexOp = if cs == VecShape::F32x16 { &evex::VCMPPS } else { &evex::VCMPPD };
                let (a, b) = if swap { (args[1], args[0]) } else { (args[0], args[1]) };
                (cmp, imm, a, b)
            }
            _ => return false,
        };
        // 32 and 64 lanes are bytes and words, whose compares need
        // AVX512BW, which `kmovd`/`kmovq` need too.
        let kw = match shape.lanes() {
            64 => KWidth::Q,
            32 => KWidth::D,
            _ => KWidth::W,
        };
        if !self.has(cmp) {
            return false;
        }
        self.fuse(d);
        let rn = self.reg(a);
        let rm = self.reg(b);
        self.emit(MInst::EvexToGpr { op: cmp, ll: L512, kw, rd, rn, rm, imm });
        true
    }

    /// `rd` (a general register) = the sign bit of every lane of `rn`.
    fn vbitmask512(&mut self, shape: VecShape, rd: Reg, rn: Reg) -> R<()> {
        let s = lane_index(shape);
        let kw = [KWidth::Q, KWidth::D, KWidth::W, KWidth::W][s];
        let k_ok = match kw {
            KWidth::W => true,
            _ => self.c.features.avx512bw,
        };
        let to_k: &'static EvexOp = [&evex::VPMOVB2M, &evex::VPMOVW2M, &evex::VPMOVD2M, &evex::VPMOVQ2M][s];
        if k_ok && self.has(to_k) {
            self.emit(MInst::EvexToGpr { op: to_k, ll: VecLen::L512, kw, rd, rn, rm: rn, imm: 0 });
            return Ok(());
        }
        if s >= 2 {
            // AVX512F alone: the lanes below zero (`vpcmp{d,q} $1`).
            let z = self.const512([0; 8]);
            let op = if s == 2 { &evex::VPCMPD } else { &evex::VPCMPQ };
            self.emit(MInst::EvexToGpr { op, ll: VecLen::L512, kw, rd, rn, rm: z, imm: 1 });
            return Ok(());
        }
        // Bytes and words without AVX512BW: each 128-bit quarter, shifted
        // into place.
        let half = shape.half();
        let n = half.lanes() as u8;
        let sz = if shape.lanes() == 64 { Sz::Q } else { Sz::L };
        let mut acc = None;
        for q in 0..4u8 {
            let part = self.quarter(rn, q)?;
            let m = self.new_int();
            self.vbitmask128(half, m, part);
            let shifted = if q == 0 {
                m
            } else {
                let t = self.new_int();
                self.emit(MInst::ShiftImm { op: ShOp::Shl, sz, rd: t, rn: m, amt: q * n });
                t
            };
            acc = Some(match acc {
                None => shifted,
                Some(a) => {
                    let r = if q == 3 { rd } else { self.new_int() };
                    self.emit(MInst::Alu { op: AluOp::Or, sz, flags: false, rd: r, rn: a, rm: shifted });
                    r
                }
            });
        }
        Ok(())
    }
}
