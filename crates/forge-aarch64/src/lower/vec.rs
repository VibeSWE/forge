//! NEON lowering of the 128-bit vector instructions (`v128` values in q
//! registers, lane views per instruction via `VecShape`).
//!
//! Destructive two-address forms (`ins`, `bsl/bit/bif`) are single machine
//! instructions with an ordinary late def: emission picks the form that
//! needs no copy for the registers the allocator chose (the allocator is
//! hinted to reuse the operand that usually dies, `INST_REUSE_HINT`).
//! Constants created by the lowering itself (masks, `tbl` indices) are
//! hoisted to the outermost loop preheader like IR constants.

use super::*;
use crate::encode::vec_logic_imm;

/// log2 of the lane size in bytes.
pub(super) fn esize(shape: VecShape) -> u8 {
    match shape.lane_bits() {
        8 => 0,
        16 => 1,
        32 => 2,
        _ => 3,
    }
}

/// The pairwise instruction for a lane-wise `op` of `shape`: `addp` for any
/// integer lanes, `umaxp`/`uminp`/`smaxp`/`sminp` for lanes of up to 32
/// bits, `faddp` (whose first operand of each pair is the even lane).
pub(super) fn pairwise_op(op: BinaryOp, shape: VecShape) -> Option<VecOp3> {
    let narrow = !shape.is_float() && shape.lane_bits() <= 32;
    Some(match op {
        BinaryOp::Iadd if !shape.is_float() => VecOp3::Addp,
        BinaryOp::Umax if narrow => VecOp3::Umaxp,
        BinaryOp::Umin if narrow => VecOp3::Uminp,
        BinaryOp::Smax if narrow => VecOp3::Smaxp,
        BinaryOp::Smin if narrow => VecOp3::Sminp,
        BinaryOp::Fadd if matches!(shape, VecShape::F32x4 | VecShape::F64x2) => VecOp3::Faddp,
        _ => return None,
    })
}

fn splat_bits(lane_bits: u32, x: u64) -> u128 {
    let m = u128::MAX >> (128 - lane_bits);
    let e = x as u128 & m;
    (0..128 / lane_bits).fold(0u128, |a, i| a | e << (i * lane_bits))
}

fn halves(bits: u128) -> [u64; 2] {
    [bits as u64, (bits >> 64) as u64]
}

fn lane_of(bits: u128, lane_bits: u32, i: u32) -> u64 {
    ((bits >> (i * lane_bits)) & (u128::MAX >> (128 - lane_bits))) as u64
}

/// Where a widening multiply finds the lanes it extends.
#[derive(Copy, Clone)]
enum LongSrc {
    /// The low (or the high) half of a register.
    Half(Value, bool),
    /// A constant: its lanes, repeated in both halves.
    Const(u128),
    /// The low half of every wide lane of a value (`xtn` brings them together).
    Narrow(Value),
}

/// An operand of a lane-wise multiply whose lanes are extended from lanes
/// half as wide (see [`Lower::long_arg`]).
struct LongArg {
    src: LongSrc,
    /// What computed the extension, of no use once the multiply reads `src`.
    fuse: SmallVec<[Inst; 3]>,
    /// Operands of the fused instructions that are no longer read.
    unread: SmallVec<[Value; 3]>,
}

struct NeonLaneSplat {
    src: Value,
    lane: u8,
    defs: SmallVec<[Inst; 2]>,
    unread: Option<Value>,
}

fn fcc_swap(cc: FloatCC) -> FloatCC {
    match cc {
        FloatCC::Lt => FloatCC::Gt,
        FloatCC::Gt => FloatCC::Lt,
        FloatCC::Le => FloatCC::Ge,
        FloatCC::Ge => FloatCC::Le,
        c => c,
    }
}

impl<'a> Lower<'a> {
    /// Bits of a scalar constant (`iconst`, `fconst`).
    fn scalar_const_bits(&self, v: Value) -> Option<u64> {
        if let Some(c) = self.iconst(v) {
            return Some(c);
        }
        match *self.f.value_inst_data(self.f.resolve(v))? {
            InstData::Fconst { ty, bits } => Some(if ty == Type::F32 { bits & 0xffff_ffff } else { bits }),
            _ => None,
        }
    }

    /// The 128 bits of `v` if it is a `vconst` or a `splat` of a constant.
    pub(super) fn vconst_bits(&self, v: Value) -> Option<u128> {
        match *self.f.value_inst_data(self.f.resolve(v))? {
            InstData::Vconst { bits } => Some(bits[0] as u128 | (bits[1] as u128) << 64),
            InstData::Splat { shape, arg } => Some(splat_bits(shape.lane_bits(), self.scalar_const_bits(arg)?)),
            _ => None,
        }
    }

    /// True if `v` can never be a signaling NaN (in any lane, for vectors
    /// viewed as `shape`): results of float arithmetic are quiet.
    pub(super) fn never_snan(&self, v: Value, shape: Option<VecShape>) -> bool {
        let is_snan = |bits: u64, ty: Type| {
            if ty == Type::F16 {
                bits & 0x7c00 == 0x7c00 && bits & 0x3ff != 0 && bits & 0x200 == 0
            } else if ty == Type::F32 {
                let b = bits as u32;
                b & 0x7f80_0000 == 0x7f80_0000 && b & 0x007f_ffff != 0 && b & 0x0040_0000 == 0
            } else {
                bits & 0x7ff0_0000_0000_0000 == 0x7ff0_0000_0000_0000
                    && bits & 0x000f_ffff_ffff_ffff != 0
                    && bits & 0x0008_0000_0000_0000 == 0
            }
        };
        use BinaryOp as B;
        use UnaryOp as U;
        match *self.f.value_inst_data(self.f.resolve(v)).unwrap_or(&InstData::Trap { code: TrapCode(0) }) {
            InstData::Binary { op: B::Fadd | B::Fsub | B::Fmul | B::Fdiv | B::Fmin | B::Fmax, .. }
            | InstData::VBinary { op: B::Fadd | B::Fsub | B::Fmul | B::Fdiv | B::Fmin | B::Fmax, .. }
            | InstData::VReduce { op: B::Fadd | B::Fmin | B::Fmax, .. } => true,
            InstData::Unary {
                op: U::Sqrt | U::Floor | U::Ceil | U::FTrunc | U::Nearest | U::Round | U::SToF | U::UToF | U::FPromote | U::FDemote,
                ..
            }
            | InstData::VUnary {
                op: U::Sqrt | U::Floor | U::Ceil | U::FTrunc | U::Nearest | U::Round | U::SToF | U::UToF,
                ..
            } => true,
            InstData::Fconst { ty, bits } => !is_snan(bits, ty),
            InstData::Splat { shape: s, arg } => shape == Some(s) && self.never_snan(arg, None),
            InstData::Vconst { bits } => match shape {
                Some(s) if s.is_float() => {
                    let b = bits[0] as u128 | (bits[1] as u128) << 64;
                    let lb = s.lane_bits();
                    (0..s.lanes()).all(|i| !is_snan(lane_of(b, lb, i), s.lane_ty()))
                }
                _ => false,
            },
            _ => false,
        }
    }

    /// `v` with signaling NaN lanes quieted (`fminnm v, v, v`), unless it
    /// cannot hold one: Rust's (and the IR's) min/max ignore NaNs of both
    /// kinds, while `fminnm` returns NaN for a signaling operand.
    fn quiet_vec(&mut self, v: Value, shape: VecShape) -> Reg {
        let r = self.reg(v);
        if self.never_snan(v, Some(shape)) {
            return r;
        }
        let t = self.new_vreg(RegClass::Vector);
        self.emit(MInst::VecRRR { op: VecOp3::Fminnm, size: esize(shape), rd: t, rn: r, rm: r });
        t
    }

    /// True if `d` (a `splat`) has a constant operand (hoisted like constants).
    pub(super) fn is_const_splat(f: &Function, d: &InstData) -> bool {
        match *d {
            InstData::Splat { arg, .. } => {
                matches!(f.value_inst_data(f.resolve(arg)), Some(InstData::Iconst { .. } | InstData::Fconst { .. }))
            }
            _ => false,
        }
    }

    /// A register holding the constant `bits`. Inside a loop it is
    /// materialized once in the outermost loop's preheader (shared by every
    /// use of the same constant there).
    fn vec_const_reg(&mut self, bits: u128) -> Reg {
        let pre = self.c.block_hoist.get(self.cur_block as usize).copied().unwrap_or(NONE);
        if pre != NONE {
            let bits = halves(bits);
            for &(p, mi) in &self.c.late_consts {
                if p == pre && let MInst::VecLoadConst { rd, bits: b } = mi && b == bits {
                    return rd;
                }
            }
            let r = self.new_vreg(RegClass::Vector);
            self.c.late_consts.push((pre, MInst::VecLoadConst { rd: r, bits }));
            return r;
        }
        let r = self.new_vreg(RegClass::Vector);
        self.emit(MInst::VecLoadConst { rd: r, bits: halves(bits) });
        r
    }

    /// A GPR holding `addr + offset` (for `ld1r`, which has no offset form).
    pub(super) fn addr_reg(&mut self, addr: Value, offset: i64, size: u32, user: Inst) -> Reg {
        let mem = self.amode(addr, offset, size, user);
        let rd = self.new_int();
        match mem {
            AMode::RegOff { rn, off: 0 } => return rn,
            AMode::RegOff { rn, off } => {
                let (op, mag) = if off >= 0 { (AluOp::Add, off as u64) } else { (AluOp::Sub, off.unsigned_abs()) };
                if let Some((imm, lsl12)) = imm12(mag) {
                    self.emit(MInst::AluRRImm12 { op, sz: Size::X, rd, rn, imm, lsl12 });
                } else {
                    let c = self.load_const(Size::X, off as u64);
                    self.emit(MInst::AluRRR { op: AluOp::Add, sz: Size::X, rd, rn, rm: c });
                }
            }
            AMode::RegReg { rn, rm, scaled } => {
                let amt = if scaled { size.trailing_zeros() as u8 } else { 0 };
                self.emit(MInst::AluRRRShift { op: AluOp::Add, sz: Size::X, rd, rn, rm, shift: ShiftOp::Lsl, amt });
            }
            AMode::RegExt { rn, rm, signed, scaled } => {
                let amt = if scaled { size.trailing_zeros() as u8 } else { 0 };
                let ext = if signed { ExtOp::Sxtw } else { ExtOp::Uxtw };
                self.emit(MInst::AluRRRExt { op: AluOp::Add, sz: Size::X, rd, rn, rm, ext, amt });
            }
            AMode::Slot { slot, off } => self.emit(MInst::StackAddr { rd, slot, off }),
            AMode::Symbol { data, off } => {
                self.emit(MInst::SymbolAddr { rd, target: forge_codegen::RelocTarget::Data(data), offset: off, got: false });
            }
            AMode::OutArg { .. } | AMode::InArg { .. } => unreachable!("amode of an IR address"),
        }
        rd
    }

    /// Whether `addr` reaches an access as a plain register: no stack slot,
    /// symbol or sum that [`Lower::amode`] could fold, so an access at
    /// offset 0 is `[rn]` with no `add` in front.
    fn plain_address(&self, addr: Value) -> bool {
        let addr = self.f.resolve(addr);
        [addr, self.strip_nonnull(addr)].into_iter().all(|v| {
            !matches!(
                self.f.value_inst_data(v),
                Some(
                    InstData::StackAddr { .. }
                        | InstData::SymbolAddr { .. }
                        | InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub, .. }
                )
            )
        })
    }

    pub(super) fn lower_vector(&mut self, inst: Inst) -> R<()> {
        let f = self.f;
        let res = f.first_result(inst);
        match *f.inst(inst) {
            InstData::Vconst { bits } => {
                let rd = self.vreg(res);
                self.emit(MInst::VecLoadConst { rd, bits });
            }
            InstData::Splat { shape, arg } => self.lower_splat(inst, shape, arg, res),
            InstData::ExtractLane { shape, lane, arg } => self.lower_extract(inst, shape, lane, arg, res),
            InstData::InsertLane { shape, lane, args } => self.lower_insert(inst, shape, lane, args[0], args[1], res),
            InstData::VUnary { op, shape, arg } => self.lower_vunary(op, shape, arg, res)?,
            InstData::VBinary { op, shape, args } => self.lower_vbinary(inst, op, shape, args[0], args[1], res)?,
            InstData::VIcmp { cc, shape, args } => {
                let rd = self.vreg(res);
                self.vicmp_into(inst, cc, shape, args[0], args[1], rd);
            }
            InstData::VFcmp { cc, shape, args } => {
                let rd = self.vreg(res);
                self.vfcmp_into(cc, shape, args[0], args[1], rd);
            }
            InstData::VSelect { args } => self.lower_vselect(inst, args, res),
            InstData::Shuffle { args, idx } => self.lower_shuffle(inst, args[0], args[1], idx, res),
            InstData::VReduce { op, shape, arg } => self.lower_vreduce(op, shape, arg, res)?,
            InstData::VBitmask { shape, arg } => self.lower_vbitmask(shape, arg, res),
            _ => unreachable!(),
        }
        Ok(())
    }

    // ------------------------------------------------------- lanes

    fn lower_splat(&mut self, inst: Inst, shape: VecShape, arg: Value, res: Value) {
        let rd = self.vreg(res);
        let size = esize(shape);
        if shape == VecShape::F64x2 && !self.c.high_vector[res.index()] {
            let rn = self.reg(arg);
            self.emit(MInst::VecLane0 { rd, rn });
            return;
        }
        if let Some(c) = self.scalar_const_bits(arg) {
            self.consume(arg);
            self.emit(MInst::VecLoadConst { rd, bits: halves(splat_bits(shape.lane_bits(), c)) });
            return;
        }
        // Splat of a lane of another vector: dup from that lane.
        if let Some(d) = self.fusable(arg, inst)
            && let InstData::ExtractLane { shape: s2, lane, arg: w } = *self.f.inst(d)
            && s2.lane_bits() == shape.lane_bits()
        {
            self.fuse(d);
            let rn = self.reg(w);
            self.emit(MInst::VecDupElem { size, rd, rn, lane, scalar: false });
            return;
        }
        // Splat of a single-use load: ld1r.
        if let Some(d) = self.fusable(arg, inst)
            && let InstData::Load { ty, addr, offset, .. } = *self.f.inst(d)
            && ty == shape.lane_ty()
        {
            self.fuse(d);
            let rn = self.addr_reg(addr, offset as i64, ty.bytes(), d);
            self.emit(MInst::VecLd1r { size, rd, rn });
            return;
        }
        let rn = self.reg(arg);
        if shape.is_float() {
            self.emit(MInst::VecDupElem { size, rd, rn, lane: 0, scalar: false });
        } else {
            self.emit(MInst::VecDupGpr { size, rd, rn });
        }
    }

    // Match a single-use byte comparison mask, optionally through the
    // u16 round trip of the two separate Rust simd_bitmask calls.
    fn byte_mask_for_join(&self, mut at: Inst, mut v: Value) -> Option<(Value, SmallVec<[Inst; 3]>)> {
        let mut fused = SmallVec::new();
        let d = self.fusable(v, at)?;
        if let InstData::Unary { op: UnaryOp::Uext, ty: Type::I32, arg } = *self.f.inst(d) {
            let t = self.fusable(arg, d)?;
            let InstData::Unary { op: UnaryOp::Trunc, ty: Type::I16, arg } = *self.f.inst(t) else {
                return None;
            };
            fused.extend([d, t]);
            at = t;
            v = arg;
        }
        let d = self.fusable(v, at)?;
        let InstData::VBitmask { shape: VecShape::I8x16, arg } = *self.f.inst(d) else {
            return None;
        };
        fused.push(d);
        Some((arg, fused))
    }

    /// The low word of three pairwise adds is the packed sign bits of both
    /// byte vectors: [sum(a[0..8]), sum(a[8..16]), sum(b[0..8]), sum(b[8..16])].
    /// Weight each eight-lane group by distinct powers of two so no add
    /// overflows a byte. ADDP can draw the first reduction stage from both
    /// registers instead of doing two reductions and joining in a GPR.
    pub(super) fn joined_byte_masks(&mut self, inst: Inst, a: Value, b: Value) -> Option<Reg> {
        let (lo, hi, dl, dh, ds, count) = [(a, b), (b, a)].into_iter().find_map(|(lo, hi)| {
            let ds = self.fusable(hi, inst)?;
            let InstData::Binary { op: BinaryOp::Ishl, args: [hi, count] } = *self.f.inst(ds) else {
                return None;
            };
            if self.iconst(count) != Some(16) {
                return None;
            }
            let (lo, dl) = self.byte_mask_for_join(inst, lo)?;
            let (hi, dh) = self.byte_mask_for_join(ds, hi)?;
            Some((lo, hi, dl, dh, ds, count))
        })?;
        self.fuse(ds);
        self.consume(count);
        for d in dl.into_iter().chain(dh) {
            self.fuse(d);
        }
        let weight = self.vec_const_reg(splat_bits(64, 0x8040_2010_0804_0201));
        let [lo, hi] = [lo, hi].map(|v| {
            let mut r = self.reg(v);
            if !matches!(self.f.value_inst_data(self.f.resolve(v)), Some(InstData::VIcmp { shape: VecShape::I8x16, .. })) {
                // An arbitrary IR byte contributes its sign, not the bit
                // at the position of that lane's weight.
                let m = self.new_vreg(RegClass::Vector);
                self.emit(MInst::VecShiftImm { op: VecShiftOp::Sshr, size: 0, rd: m, rn: r, amt: 7 });
                r = m;
            }
            let m = self.new_vreg(RegClass::Vector);
            self.emit(MInst::VecRRR { op: VecOp3::And, size: 0, rd: m, rn: r, rm: weight });
            m
        });
        let mut r = lo;
        for i in 0..3 {
            let t = self.new_vreg(RegClass::Vector);
            self.emit(MInst::VecRRR { op: VecOp3::Addp, size: 0, rd: t, rn: r, rm: if i == 0 { hi } else { r } });
            r = t;
        }
        Some(r)
    }

    /// Sign bits of the lanes: each 64-bit half keeps its sign bits, and one
    /// multiply gathers them in the top bits of the product (no two partial
    /// products meet, so nothing carries).
    fn lower_vbitmask(&mut self, shape: VecShape, arg: Value, res: Value) {
        let rd = self.vreg(res);
        let rn = self.reg(arg);
        let w = shape.lane_bits();
        let k = 64 / w;
        let (lo, hi) = (self.new_int(), self.new_int());
        self.emit(MInst::MovFromFpu { sz: FSize::D, rd: lo, rn });
        self.emit(MInst::VecUmov { size: 3, rd: hi, rn, lane: 1 });
        let mut half = [lo, hi];
        if k > 1 {
            let mut signs = 0u64;
            let mut mul = 0u64;
            for j in 0..k {
                signs |= 1 << (j * w + w - 1);
                mul |= 1 << (64 - k - (w - 1) * (j + 1));
            }
            let (signs, mul) = (self.load_const(Size::X, signs), self.load_const(Size::X, mul));
            for h in &mut half {
                let (a, p) = (self.new_int(), self.new_int());
                self.emit(MInst::AluRRR { op: AluOp::And, sz: Size::X, rd: a, rn: *h, rm: signs });
                self.emit(MInst::AluRRRR { op: Alu3Op::Madd, sz: Size::X, rd: p, rn: a, rm: mul, ra: zr() });
                *h = p;
            }
        }
        // lsr #(64 - k)
        let s = (64 - k) as u8;
        let (l, h) = (self.new_int(), self.new_int());
        self.emit(MInst::Bfm { signed: false, sz: Size::X, rd: l, rn: half[0], immr: s, imms: 63 });
        self.emit(MInst::Bfm { signed: false, sz: Size::X, rd: h, rn: half[1], immr: s, imms: 63 });
        self.emit(MInst::AluRRRShift { op: AluOp::Orr, sz: Size::W, rd, rn: l, rm: h, shift: ShiftOp::Lsl, amt: k as u8 });
    }

    fn lower_extract(&mut self, inst: Inst, shape: VecShape, lane: u8, arg: Value, res: Value) {
        let rd = self.vreg(res);
        let size = esize(shape);
        let lty = shape.lane_ty();
        // Lane of a single-use vector load: a scalar load.
        if let Some(d) = self.fusable(arg, inst)
            && let InstData::Load { ty: Type::V128, addr, offset, .. } = *self.f.inst(d)
        {
            self.fuse(d);
            let off = offset as i64 + lane as i64 * lty.bytes() as i64;
            let mem = self.amode(addr, off, lty.bytes(), d);
            self.emit(MInst::Load { op: load_op(lty), rd, mem });
            return;
        }
        let rn = self.reg(arg);
        if shape.is_float() {
            if lane == 0 {
                self.emit(MInst::VecLane0 { rd, rn });
            } else {
                self.emit(MInst::VecDupElem { size, rd, rn, lane, scalar: true });
            }
        } else if lane == 0 && size >= 2 {
            let sz = if size == 3 { FSize::D } else { FSize::S };
            self.emit(MInst::MovFromFpu { sz, rd, rn });
        } else {
            self.emit(MInst::VecUmov { size, rd, rn, lane });
        }
    }

    fn lower_insert(&mut self, inst: Inst, shape: VecShape, lane: u8, v: Value, x: Value, res: Value) {
        let rd = self.vreg(res);
        let size = esize(shape);
        // The lane comes from another vector's lane of the same width.
        if let Some(d) = self.fusable(x, inst)
            && let InstData::ExtractLane { shape: s2, lane: l2, arg: w } = *self.f.inst(d)
            && s2.lane_bits() == shape.lane_bits()
        {
            self.fuse(d);
            let rn = self.reg(v);
            let rm = self.reg(w);
            self.emit(MInst::VecInsElem { size, rd, rn, rm, dst: lane, src: l2 });
            return;
        }
        // Both lanes of an f64x2 from scalars: lane 0 is its scalar's
        // register (no dup; the insert replaces the other lane).
        if shape == VecShape::F64x2
            && lane == 1
            && let Some(d) = self.fusable(v, inst)
            && let InstData::Splat { shape: VecShape::F64x2, arg } = *self.f.inst(d)
            && self.scalar_const_bits(arg).is_none()
            && self.ty(arg) == Type::F64
        {
            self.fuse(d);
            let rn = self.reg(arg);
            let rm = self.reg(x);
            self.emit(MInst::VecInsElem { size, rd, rn, rm, dst: 1, src: 0 });
            return;
        }
        let rn = self.reg(v);
        if shape.is_float() {
            let rm = self.reg(x);
            self.emit(MInst::VecInsElem { size, rd, rn, rm, dst: lane, src: 0 });
        } else {
            let rm = if self.iconst(x) == Some(0) {
                self.consume(x);
                zr()
            } else {
                self.reg(x)
            };
            self.emit(MInst::VecInsGpr { size, rd, rn, rm, lane });
        }
    }

    // ------------------------------------------------------- lane-wise

    fn lower_vunary(&mut self, op: UnaryOp, shape: VecShape, arg: Value, res: Value) -> R<()> {
        use UnaryOp::*;
        let vop = match op {
            Ineg => VecOp2::Neg,
            Bnot => VecOp2::Not,
            Popcnt => VecOp2::Cnt,
            Clz if matches!(shape, VecShape::I8x16 | VecShape::I16x8 | VecShape::I32x4) => VecOp2::Clz,
            // RBIT reverses bits within each byte, valid only on byte lanes.
            Bitrev if shape == VecShape::I8x16 => VecOp2::Rbit,
            Fneg => VecOp2::Fneg,
            Fabs => VecOp2::Fabs,
            Sqrt => VecOp2::Fsqrt,
            Floor => VecOp2::Frintm,
            Ceil => VecOp2::Frintp,
            FTrunc => VecOp2::Frintz,
            Nearest => VecOp2::Frintn,
            Round => VecOp2::Frinta,
            SToF => VecOp2::Scvtf,
            UToF => VecOp2::Ucvtf,
            FToSSat => VecOp2::Fcvtzs,
            FToUSat => VecOp2::Fcvtzu,
            _ => return unsupported(format!("v{}.{shape}", op.name())),
        };
        let rd = self.vreg(res);
        let rn = self.reg(arg);
        self.emit(MInst::VecRR { op: vop, size: esize(shape), rd, rn });
        Ok(())
    }

    /// `v` is a single-use `vbnot` foldable into `user`: its operand.
    fn fusable_not(&self, v: Value, user: Inst) -> Option<(Inst, Value)> {
        let d = self.fusable(v, user)?;
        match *self.f.inst(d) {
            InstData::VUnary { op: UnaryOp::Bnot, arg, .. } => Some((d, arg)),
            _ => None,
        }
    }

    /// `(m & x) | (!m & y)`, the operands of `inst` (a `vbor`) in any
    /// order, with both ANDs and the NOT fusable: the ANDs, the NOT, and
    /// `(m, x, y)`.
    #[allow(clippy::type_complexity)]
    fn or_as_bsl(&self, inst: Inst, a: Value, b: Value) -> Option<([Inst; 2], Inst, Value, Value, Value)> {
        let and = |v: Value| match self.fusable(v, inst).map(|d| (d, *self.f.inst(d))) {
            Some((d, InstData::VBinary { op: BinaryOp::Band, args, .. })) => Some((d, args)),
            _ => None,
        };
        let ((d0, p0), (d1, p1)) = (and(a)?, and(b)?);
        if d0 == d1 {
            return None;
        }
        for ((dp, p), (dq, q)) in [((d0, p0), (d1, p1)), ((d1, p1), (d0, p0))] {
            for i in 0..2 {
                for j in 0..2 {
                    if let Some((n, m)) = self.fusable_not(q[j], dq)
                        && self.f.resolve(m) == self.f.resolve(p[i])
                    {
                        return Some(([dp, dq], n, p[i], p[1 - i], q[1 - j]));
                    }
                }
            }
        }
        None
    }

    /// `y ^ (m & (x ^ y))`, the masked merge (`subtle`'s constant-time
    /// `conditional_select`, `a ^ (mask & (a ^ b))`), the operands of `inst`
    /// (a `vbxor`), of the AND and of the inner XOR in any order, with the
    /// AND and the inner XOR fusable: the AND, the inner XOR and `(m, x, y)`.
    /// Bit for bit it is `x` where `m` is set and `y` where it is clear:
    /// one `bsl` (or `bit` / `bif`) instead of `eor` + `and` + `eor`.
    fn xor_as_bsl(&self, inst: Inst, a: Value, b: Value) -> Option<(Inst, Inst, Value, Value, Value)> {
        let r = |v: Value| self.f.resolve(v);
        for (y, t) in [(a, b), (b, a)] {
            let Some(d_and) = self.fusable(t, inst) else { continue };
            let InstData::VBinary { op: BinaryOp::Band, args: [p, q], .. } = *self.f.inst(d_and) else { continue };
            for (s, m) in [(p, q), (q, p)] {
                let Some(d_xor) = self.fusable(s, d_and) else { continue };
                let InstData::VBinary { op: BinaryOp::Bxor, args: [u, w], .. } = *self.f.inst(d_xor) else { continue };
                let x = if r(u) == r(y) {
                    w
                } else if r(w) == r(y) {
                    u
                } else {
                    continue;
                };
                if r(x) != r(y) {
                    return Some((d_and, d_xor, m, x, y));
                }
            }
        }
        None
    }

    /// `eor`s of carry-less products (`b ^ (pmull(..) ^ pmull2(..))`, one
    /// step of a CRC or GHASH fold): each multiplication right before the
    /// `eor` that takes its product, which that `eor` overwrites. Apple
    /// cores run such a pair as one operation (M4, per 16 folded streams:
    /// 4.2 ns with the products `eor`ed together first, 2.2 ns this way).
    /// The order of `eor`s is free, and so is the place of a multiplication
    /// that reads registers only.
    fn lower_mul_eor(&mut self, inst: Inst, a: Value, b: Value, rd: Reg) -> bool {
        if self.f.value_type(self.f.first_result(inst)) != Type::V128 || self.f.resolve(a) == self.f.resolve(b) {
            return false;
        }
        // The operands of `inst` and of the `eor`s only it uses.
        let mut leaves: SmallVec<[Value; 4]> = SmallVec::new();
        let mut inner: SmallVec<[Inst; 2]> = SmallVec::new();
        for v in [a, b] {
            match self.fusable(v, inst).map(|d| (d, *self.f.inst(d))) {
                Some((d, InstData::VBinary { op: BinaryOp::Bxor, args, .. })) if self.f.resolve(args[0]) != self.f.resolve(args[1]) => {
                    inner.push(d);
                    leaves.extend(args);
                }
                _ => leaves.push(v),
            }
        }
        let muls: SmallVec<[Option<super::ops::Pmull>; 4]> = leaves.iter().map(|&l| self.pmull_for(l, inst)).collect();
        let mut left = muls.iter().flatten().count();
        if left == 0 {
            return false;
        }
        for &d in &inner {
            self.fuse(d);
        }
        // The other operands first: they join the first product.
        let mut acc: Option<Reg> = None;
        for (&l, m) in leaves.iter().zip(&muls) {
            if m.is_some() {
                continue;
            }
            let r = self.reg(l);
            acc = Some(match acc {
                None => r,
                Some(p) => {
                    let t = self.new_vreg(RegClass::Float);
                    self.emit(MInst::VecRRR { op: VecOp3::Eor, size: 0, rd: t, rn: p, rm: r });
                    t
                }
            });
        }
        for (&l, m) in leaves.iter().zip(&muls) {
            let Some((d, [x, y])) = *m else { continue };
            left -= 1;
            let product = self.vreg(self.f.resolve(l));
            self.lower_pmull64(d, x, y);
            self.fuse(d);
            acc = Some(match acc {
                None => product,
                Some(p) => {
                    let t = if left == 0 { rd } else { self.new_vreg(RegClass::Float) };
                    self.emit(MInst::VecEorMul { rd: t, rn: product, rm: p });
                    t
                }
            });
        }
        true
    }

    /// The operands of the `viadd` `add` of `shape` lanes, if they are the
    /// even and the odd lanes of one vector `t` of lanes half as wide, each
    /// extended to a lane of `shape`: `band(t, low) + ushr(t, w)`, or
    /// `sshr(ishl(t, w), w) + sshr(t, w)`. Returns what to fuse, `t` and
    /// whether the extension is signed.
    fn pairwise_ext(&self, add: Inst, a: Value, b: Value, shape: VecShape) -> Option<(SmallVec<[Inst; 3]>, Value, bool)> {
        let lb = shape.lane_bits();
        if shape.is_float() || lb < 16 {
            return None;
        }
        let w = (lb / 2) as u64;
        let (da, db) = (self.fusable(a, add)?, self.fusable(b, add)?);
        let by = |c: Value| self.vconst_bits(c) == Some(splat_bits(lb, w));
        let bin = |d: Inst| match *self.f.inst(d) {
            InstData::VBinary { op, shape: s, args } if s == shape => Some((op, args)),
            _ => None,
        };
        for (even, odd) in [(da, db), (db, da)] {
            let (Some((eop, [e0, e1])), Some((oop, [o0, o1]))) = (bin(even), bin(odd)) else { continue };
            if !by(o1) {
                continue;
            }
            let t = self.f.resolve(o0);
            match (eop, oop) {
                (BinaryOp::Band, BinaryOp::Ushr) => {
                    let low = Some(splat_bits(lb, (1 << w) - 1));
                    let (x, m) = if self.f.resolve(e0) == t { (e0, e1) } else { (e1, e0) };
                    if self.f.resolve(x) == t && self.vconst_bits(m) == low {
                        return Some((SmallVec::from_slice(&[even, odd]), t, false));
                    }
                }
                (BinaryOp::Sshr, BinaryOp::Sshr) if by(e1) => {
                    if let Some(up) = self.fusable(e0, even)
                        && let Some((BinaryOp::Ishl, [s0, s1])) = bin(up)
                        && self.f.resolve(s0) == t
                        && by(s1)
                    {
                        return Some((SmallVec::from_slice(&[even, odd, up]), t, true));
                    }
                }
                _ => {}
            }
        }
        None
    }

    /// Match the loop vectorizer's deinterleave plus zero-extension
    /// shuffles as one widening pairwise sum. The address and width of
    /// the original vector load are unchanged.
    fn shuffled_pairwise_ext(&mut self, add: Inst, a: Value, b: Value, shape: VecShape, rd: Reg) -> bool {
        if shape != VecShape::I16x8 || self.f.resolve(a) == self.f.resolve(b) {
            return false;
        }
        // Source operand for each output byte, or None for a proven zero.
        let find = |value, user, odd: usize| {
            let d = self.fusable(value, user)?;
            let InstData::Shuffle { args, idx } = *self.f.inst(d) else { return None };
            let mut inner = None;
            let mut src = None;
            for (j, byte) in idx.into_iter().enumerate() {
                let v = args[usize::from(byte / 16)];
                let k = byte % 16;
                let value = if self.vconst_bits(v) == Some(0) {
                    None
                } else if let Some(di) = self.fusable(v, d)
                    && let InstData::Shuffle { args: ia, idx: ii } = *self.f.inst(di)
                {
                    if inner.is_some_and(|other| other != di) { return None; }
                    inner = Some(di);
                    let byte = ii[usize::from(k)];
                    let iv = ia[usize::from(byte / 16)];
                    (self.vconst_bits(iv) != Some(0)).then_some((self.f.resolve(iv), byte % 16))
                } else {
                    Some((self.f.resolve(v), k))
                };
                if j % 2 == 1 {
                    if value.is_some() { return None; }
                } else {
                    let (v, k) = value?;
                    if usize::from(k) != j + odd || src.is_some_and(|other| other != v) {
                        return None;
                    }
                    src = Some(v);
                }
            }
            Some((d, inner, src?))
        };
        let halves = |x, ux, y, uy| {
            [0, 1].into_iter().find_map(|odd| {
                let l = find(x, ux, odd)?;
                let r = find(y, uy, 1 - odd)?;
                (l.2 == r.2 && l.0 != r.0 && (l.1.is_none() || l.1 != r.1)).then_some((l, r))
            })
        };
        // Associative wrapping add: a serial sum can put the previous
        // row's accumulator inside this row's two widened halves.
        let Some(((left, right), accumulate)) = halves(a, add, b, add).map(|lr| (lr, None)).or_else(|| {
            [(a, b), (b, a)].into_iter().find_map(|(partial, y)| {
                let d = self.fusable(partial, add)?;
                let InstData::VBinary { op: BinaryOp::Iadd, shape: VecShape::I16x8, args: [u, v] } = *self.f.inst(d) else { return None };
                [(u, v), (v, u)].into_iter().find_map(|(x, acc)| halves(x, d, y, add).map(|lr| (lr, Some((d, acc)))))
            })
        }) else { return false };
        let src = left.2;
        if let Some((d, _)) = accumulate {
            self.fuse(d);
        }
        // Remove every input edge of the matched instructions, then
        // introduce the single original vector read.
        for (d, di, _) in [left, right] {
            let InstData::Shuffle { args, .. } = *self.f.inst(d) else { unreachable!() };
            self.fuse(d);
            for v in args {
                if self.f.value_inst(self.f.resolve(v)) != di || di.is_none() {
                    self.consume(v);
                }
            }
            if let Some(di) = di {
                let InstData::Shuffle { args, .. } = *self.f.inst(di) else { unreachable!() };
                self.fuse(di);
                for v in args { self.consume(v); }
            }
        }
        self.c.uses[src.index()] += 1;
        let rn = self.reg(src);
        if let Some((_, acc)) = accumulate {
            let acc = self.reg(acc);
            self.emit(MInst::VecAccum { op: VecAccOp::Uadalp, size: 0, hi: false, rd, acc, rn, rm: rn });
        } else {
            self.emit(MInst::VecRR { op: VecOp2::Uaddlp, size: 0, rd, rn });
        }
        true
    }

    /// Fuses what [`Lower::pairwise_ext`] matched: of their operands only
    /// `t` is read, once.
    fn fuse_pairwise(&mut self, fused: &[Inst], t: Value) {
        let mut reads = 0;
        for &d in fused {
            self.fuse(d);
            let InstData::VBinary { args, .. } = *self.f.inst(d) else { unreachable!() };
            for x in args {
                // A constant, or `t`; the `ishl` of the signed form is fused.
                if self.f.resolve(x) == t {
                    reads += 1;
                } else if self.vconst_bits(x).is_some() {
                    self.consume(x);
                }
            }
        }
        for _ in 1..reads {
            self.consume(t);
        }
    }

    /// `v`, an operand of the lane-wise multiply `user` of `shape` lanes, if
    /// every lane of it is a lane half as wide, zero-extended (`signed`:
    /// sign-extended): where a widening multiply reads those lanes.
    ///
    /// * A shuffle that puts lanes of `x` next to zeros (the sign-extended
    ///   form: in the high half of each lane, shifted back down). Its lanes
    ///   are the low or the high half of `x`, or of `y` when `x` repeats
    ///   one 64-bit lane of `y`.
    /// * A constant whose lanes fit.
    /// * 64-bit lanes only, as a wider multiply is one instruction there:
    ///   any value with the high halves masked or shifted out.
    fn long_arg(&self, v: Value, user: Inst, shape: VecShape, signed: bool) -> Option<LongArg> {
        self.long_arg_used(v, user, shape, signed, 1)
    }

    /// [`Lower::long_arg`] for an operand the multiply reads `uses` times
    /// (`2` when both operands are the same extension chain).
    fn long_arg_used(&self, v: Value, user: Inst, shape: VecShape, signed: bool, uses: u32) -> Option<LongArg> {
        let f = self.f;
        let lb = shape.lane_bits();
        let (w, wb, n) = (lb / 2, (lb / 16) as usize, shape.lanes() as usize);
        let plain = |src| Some(LongArg { src, fuse: SmallVec::new(), unread: SmallVec::new() });
        if let Some(c) = self.vconst_bits(v) {
            let half = |i: u32| lane_of(c, lb, i) & ((1 << w) - 1);
            let fits = (0..n as u32).all(|i| {
                let ext = if signed { ((half(i) << (64 - w)) as i64 >> (64 - w)) as u64 & (u64::MAX >> (64 - lb)) } else { half(i) };
                lane_of(c, lb, i) == ext
            });
            if !fits {
                return None;
            }
            let lanes = (0..2 * n as u32).fold(0u128, |a, i| a | (half(i % n as u32) as u128) << (i * w));
            return Some(LongArg { src: LongSrc::Const(lanes), fuse: SmallVec::new(), unread: SmallVec::from_slice(&[v]) });
        }
        let by = |c: Value| self.vconst_bits(c) == Some(splat_bits(lb, w as u64));
        // The lanes of the low or high half of one operand of a shuffle, at
        // byte `at` of each wide lane: (operand, high half).
        let lanes_of = |idx: &[u8; 16], at: usize| {
            let first = idx[at] as usize;
            let hi = first % 16 >= 8;
            let ok = (0..n).all(|j| (0..wb).all(|t| idx[j * 2 * wb + at + t] as usize == (first & !15) + (hi as usize * n + j) * wb + t));
            ok.then_some((first / 16, hi))
        };
        let d = self.fusable_used(v, user, uses);
        // The match, and how often its shuffle reads the operand with the lanes.
        let mut arg = None;
        match d.map(|d| *f.inst(d)) {
            Some(InstData::Shuffle { args, idx }) if !signed => {
                // The other bytes come from a zero operand.
                let zero = |k: usize| self.vconst_bits(args[k]) == Some(0);
                let zeros = (0..n).all(|j| (wb..2 * wb).all(|t| zero(idx[j * 2 * wb + t] as usize / 16)));
                if zeros && let Some((k, hi)) = lanes_of(&idx, 0) && !zero(k) {
                    arg = Some((LongArg { src: LongSrc::Half(args[k], hi), fuse: SmallVec::from_slice(&[d.unwrap()]), unread: SmallVec::from_slice(&[args[1 - k]]) }, 1));
                }
            }
            Some(InstData::VBinary { op: BinaryOp::Sshr, shape: s, args: [x, c] }) if signed && s == shape && by(c) => {
                if let Some(ds) = self.fusable(x, d.unwrap())
                    && let InstData::Shuffle { args, idx } = *f.inst(ds)
                    && let Some((k, hi)) = lanes_of(&idx, wb)
                {
                    let reads = 1 + u32::from(f.resolve(args[0]) == f.resolve(args[1]));
                    arg = Some((LongArg { src: LongSrc::Half(args[k], hi), fuse: SmallVec::from_slice(&[d.unwrap(), ds]), unread: SmallVec::from_slice(&[c, args[1 - k]]) }, reads));
                }
            }
            _ => {}
        }
        if let Some((mut la, reads)) = arg {
            // Both halves of a splat of a 64-bit lane are that lane.
            let LongSrc::Half(x, _) = la.src else { unreachable!() };
            if let Some(dx) = self.fusable_used(x, la.fuse[la.fuse.len() - 1], reads)
                && let InstData::Splat { shape: sx, arg: s } = *f.inst(dx)
                && sx.lane_bits() == 64
            {
                if let Some(de) = self.fusable(s, dx)
                    && let InstData::ExtractLane { shape: se, lane, arg: y } = *f.inst(de)
                    && se.lane_bits() == 64
                {
                    la.fuse.extend([dx, de]);
                    la.src = LongSrc::Half(y, lane == 1);
                } else if self.ty(s) == Type::F64 && self.scalar_const_bits(s).is_none() {
                    // A scalar in a vector register: its low half.
                    la.fuse.push(dx);
                    la.src = LongSrc::Half(s, false);
                }
            }
            return Some(la);
        }
        if shape != VecShape::I64x2 {
            return None;
        }
        match *f.value_inst_data(f.resolve(v))? {
            InstData::VBinary { op: BinaryOp::Ushr, shape: s, args: [_, c] } if !signed && s == shape && by(c) => plain(LongSrc::Narrow(v)),
            InstData::VBinary { op: BinaryOp::Sshr, shape: s, args: [_, c] } if signed && s == shape && by(c) => plain(LongSrc::Narrow(v)),
            InstData::VBinary { op: BinaryOp::Band, shape: s, args: [x, y] } if !signed && s == shape => {
                let low = |m: Value| self.vconst_bits(m).is_some_and(|c| (0..n as u32).all(|i| lane_of(c, lb, i) >> w == 0));
                (low(x) || low(y)).then_some(())?;
                plain(LongSrc::Narrow(v))
            }
            InstData::Shuffle { args, idx } if !signed => {
                let zero = |k: usize| self.vconst_bits(args[k]) == Some(0);
                (0..n).all(|j| (wb..2 * wb).all(|t| zero(idx[j * 2 * wb + t] as usize / 16))).then_some(())?;
                plain(LongSrc::Narrow(v))
            }
            _ => None,
        }
    }

    /// The lane-wise multiply `mul` of `x` and `y` (`shape` lanes), if it
    /// multiplies lanes half as wide, both zero- or both sign-extended:
    /// `umull`/`smull` read them where they are. Returns the signedness.
    fn match_mull(&self, mul: Inst, shape: VecShape, x: Value, y: Value) -> Option<(bool, LongArg, LongArg)> {
        if shape.is_float() || shape.lane_bits() < 16 {
            return None;
        }
        let same = self.f.resolve(x) == self.f.resolve(y);
        [false, true].into_iter().find_map(|signed| {
            let (a, b) = if same {
                // A self-square reads its extension chain twice. Fuse the
                // chain once; a constant/narrow fallback keeps its own
                // unread accounting for each operand.
                let a = self.long_arg_used(x, mul, shape, signed, 2)?;
                let b = if a.fuse.is_empty() {
                    self.long_arg_used(y, mul, shape, signed, 2)?
                } else {
                    LongArg { src: a.src, fuse: SmallVec::new(), unread: SmallVec::new() }
                };
                (a, b)
            } else {
                (self.long_arg(x, mul, shape, signed)?, self.long_arg(y, mul, shape, signed)?)
            };
            // Nothing to gain: a constant product, or two more narrowings
            // than the multiply the lanes already have.
            let apart = |l: &LongArg| matches!(l.src, LongSrc::Half(..));
            let narrow = |l: &LongArg| matches!(l.src, LongSrc::Narrow(_));
            let gain = if shape == VecShape::I64x2 { apart(&a) || apart(&b) || narrow(&a) || narrow(&b) } else { apart(&a) || apart(&b) };
            gain.then_some((signed, a, b))
        })
    }

    /// Fuses the extensions of a matched widening multiply and returns the
    /// registers its halves are read from: `(high halves, rn, rm)`.
    fn mull_regs(&mut self, shape: VecShape, args: [LongArg; 2]) -> (bool, Reg, Reg) {
        for la in &args {
            for &d in &la.fuse {
                self.fuse(d);
            }
            for &v in &la.unread {
                self.consume(v);
            }
        }
        // The high halves when no operand has its lanes in the low half.
        let hi = args.iter().all(|la| !matches!(la.src, LongSrc::Half(_, false) | LongSrc::Narrow(_)))
            && args.iter().any(|la| matches!(la.src, LongSrc::Half(_, true)));
        let mut regs = [zr(); 2];
        for (r, la) in regs.iter_mut().zip(&args) {
            *r = match la.src {
                LongSrc::Half(v, h) => {
                    let rv = self.reg(v);
                    if h && !hi {
                        // The other operand's lanes are in its low half.
                        let t = self.new_vreg(RegClass::Vector);
                        self.emit(MInst::VecExt { rd: t, rn: rv, rm: rv, imm: 8 });
                        t
                    } else {
                        rv
                    }
                }
                LongSrc::Const(bits) => self.vec_const_reg(bits),
                LongSrc::Narrow(v) => {
                    let rv = self.reg(v);
                    let t = self.new_vreg(RegClass::Vector);
                    self.emit(MInst::VecRR { op: VecOp2::Xtn, size: esize(shape) - 1, rd: t, rn: rv });
                    t
                }
            };
        }
        (hi, regs[0], regs[1])
    }

    /// A `viadd` of `shape` lanes that adds lanes half as wide, extended:
    /// in pairs (`uaddlp`; onto an accumulator `uadalp`, and `udot` by ones
    /// when the pairs are themselves pairs of bytes), or multiplied onto an
    /// accumulator (`umlal`). The signed forms likewise.
    fn lower_long_add(&mut self, inst: Inst, shape: VecShape, a: Value, b: Value, rd: Reg) -> bool {
        if self.shuffled_pairwise_ext(inst, a, b, shape, rd) {
            return true;
        }
        let size = esize(shape);
        for (acc, p) in [(a, b), (b, a)] {
            let Some(d) = self.fusable(p, inst) else { continue };
            match *self.f.inst(d) {
                InstData::VBinary { op: BinaryOp::Iadd, shape: s, args: [x, y] } if s == shape => {
                    let Some((fused, t, signed)) = self.pairwise_ext(d, x, y, shape) else { continue };
                    self.fuse(d);
                    self.fuse_pairwise(&fused, t);
                    if shape == VecShape::I32x4
                        && self.dotprod
                        && let Some(d2) = self.fusable(t, d)
                        && let InstData::VBinary { op: BinaryOp::Iadd, shape: VecShape::I16x8, args: [x2, y2] } = *self.f.inst(d2)
                        && let Some((fused2, bytes, signed2)) = self.pairwise_ext(d2, x2, y2, VecShape::I16x8)
                        && signed2 == signed
                    {
                        self.fuse(d2);
                        self.fuse_pairwise(&fused2, bytes);
                        let ones = self.vec_const_reg(splat_bits(8, 1));
                        let racc = self.reg(acc);
                        let rn = self.reg(bytes);
                        let op = if signed { VecAccOp::Sdot } else { VecAccOp::Udot };
                        self.emit(MInst::VecAccum { op, size: 0, hi: false, rd, acc: racc, rn, rm: ones });
                        return true;
                    }
                    let racc = self.reg(acc);
                    let rn = self.reg(t);
                    let op = if signed { VecAccOp::Sadalp } else { VecAccOp::Uadalp };
                    self.emit(MInst::VecAccum { op, size: size - 1, hi: false, rd, acc: racc, rn, rm: rn });
                    return true;
                }
                InstData::VBinary { op: BinaryOp::Imul, shape: s, args: [x, y] } if s == shape => {
                    let Some((signed, la, lb)) = self.match_mull(d, shape, x, y) else { continue };
                    self.fuse(d);
                    let (hi, rn, rm) = self.mull_regs(shape, [la, lb]);
                    let racc = self.reg(acc);
                    let op = if signed { VecAccOp::Smlal } else { VecAccOp::Umlal };
                    self.emit(MInst::VecAccum { op, size: size - 1, hi, rd, acc: racc, rn, rm });
                    return true;
                }
                _ => {}
            }
        }
        if let Some((fused, t, signed)) = self.pairwise_ext(inst, a, b, shape) {
            self.fuse_pairwise(&fused, t);
            let rn = self.reg(t);
            let op = if signed { VecOp2::Saddlp } else { VecOp2::Uaddlp };
            self.emit(MInst::VecRR { op, size: size - 1, rd, rn });
            return true;
        }
        false
    }

    /// The two operands `[x, y]` when `a` and `b` are single-use shuffles
    /// in this block that take the even and the odd lanes of `shape` from
    /// the concatenation `x:y` (`uzp1` and `uzp2`): `a` the even ones, or
    /// either one when `commutes`. Also returns the shuffles.
    fn pairwise_halves(&self, inst: Inst, a: Value, b: Value, shape: VecShape, commutes: bool) -> Option<([Inst; 2], Value, Value)> {
        let lb = (shape.lane_bits() / 8) as usize;
        let shuffle = |v: Value| {
            let d = self.fusable(v, inst)?;
            let InstData::Shuffle { args: [p, q], idx } = *self.f.inst(d) else { return None };
            Some((d, [self.f.resolve(p), self.f.resolve(q)], idx))
        };
        let (da, aa, ia) = shuffle(a)?;
        let (db, ab, ib) = shuffle(b)?;
        if da == db {
            return None;
        }
        // The source register and byte of output byte `k` of a shuffle.
        let src = |args: [Value; 2], idx: [u8; 16], k: usize| (idx[k] < 32).then(|| (args[usize::from(idx[k] >= 16)], idx[k] % 16));
        // `x` supplies the low half of each result, `y` the high half.
        let x = src(aa, ia, 0)?.0;
        let y = src(aa, ia, 8)?.0;
        // Byte `k` of the even (`odd` = 0) or odd (1) lanes of `x:y`.
        let want = |odd: usize, k: usize| {
            let c = (2 * (k / lb) + odd) * lb + k % lb;
            (if c < 16 { x } else { y }, (c % 16) as u8)
        };
        let is = |args, idx, odd| (0..16).all(|k| src(args, idx, k) == Some(want(odd, k)));
        if is(aa, ia, 0) && is(ab, ib, 1) || commutes && is(aa, ia, 1) && is(ab, ib, 0) {
            Some(([da, db], x, y))
        } else {
            None
        }
    }

    /// A single-use same-shape packed right shift by one uniform nonzero
    /// masked constant count.
    fn packed_shift_amount(&self, c: Value, shape: VecShape) -> Option<u8> {
        let bits = self.vconst_bits(c)?;
        let lane_bits = shape.lane_bits();
        let mask = lane_bits - 1;
        let amount = lane_of(bits, lane_bits, 0) as u32 & mask;
        (amount != 0 && (0..shape.lanes()).all(|i| (lane_of(bits, lane_bits, i) as u32 & mask) == amount))
            .then_some(amount as u8)
    }

    fn packed_shift_acc(&self, inst: Inst, shape: VecShape, a: Value, b: Value) -> Option<(Inst, Value, bool, u8)> {
        if shape.is_float() {
            return None;
        }
        for (acc, shifted) in [(a, b), (b, a)] {
            let Some(d) = self.fusable(shifted, inst) else { continue };
            let InstData::VBinary { op, shape: s, args: [_, count] } = *self.f.inst(d) else { continue };
            let signed = match op {
                BinaryOp::Ushr if s == shape => false,
                BinaryOp::Sshr if s == shape => true,
                _ => continue,
            };
            if let Some(amount) = self.packed_shift_amount(count, shape) {
                return Some((d, acc, signed, amount));
            }
        }
        None
    }

    fn lower_packed_shift_acc(&mut self, inst: Inst, shape: VecShape, a: Value, b: Value, rd: Reg) -> bool {
        let Some((shift, acc, signed, amount)) = self.packed_shift_acc(inst, shape, a, b) else { return false };
        let InstData::VBinary { args: [src, count], .. } = *self.f.inst(shift) else { unreachable!() };
        self.fuse(shift);
        self.consume(count);
        let rn = self.reg(src);
        let racc = self.reg(acc);
        self.emit(MInst::VecShiftAccum { signed, size: esize(shape), rd, acc: racc, rn, amt: amount });
        true
    }

    /// `(x & y) + ((x ^ y) >> 1) + ((x ^ y) & 1)` is the unsigned
    /// rounded-up average without overflow: the widened sum is
    /// `2*(x & y) + (x ^ y)`, so the low XOR bit is its rounding bit.
    fn lower_urhadd(&mut self, inst: Inst, shape: VecShape, a: Value, b: Value, rd: Reg) -> bool {
        if !matches!(shape, VecShape::I8x16 | VecShape::I16x8 | VecShape::I32x4) {
            return false;
        }
        let f = self.f;
        let one = splat_bits(shape.lane_bits(), 1);
        let is_one = |v| self.vconst_bits(v) == Some(one);
        let arms = |inner, outer| {
            let add = self.fusable(inner, inst)?;
            let InstData::VBinary { op: BinaryOp::Iadd, shape: s, args: [x, y] } = *f.inst(add) else { return None };
            if s != shape {
                return None;
            }
            let leaves = [(x, add), (y, add), (outer, inst)];
            for (j, &(v, user)) in leaves.iter().enumerate() {
                let Some(half) = self.fusable(v, user) else { continue };
                let InstData::VBinary { op: BinaryOp::Ushr, shape: s, args: [xor, shift] } = *f.inst(half) else { continue };
                if s != shape || !is_one(shift) {
                    continue;
                }
                let xor = f.resolve(xor);
                let Some(InstData::VBinary { op: BinaryOp::Bxor, args: [x, y], .. }) = f.value_inst_data(xor) else {
                    continue;
                };
                let (x, y) = (f.resolve(*x), f.resolve(*y));
                for (k, l) in [((j + 1) % 3, (j + 2) % 3), ((j + 2) % 3, (j + 1) % 3)] {
                    let Some(parity) = self.fusable(leaves[k].0, leaves[k].1) else { continue };
                    let Some(carry) = self.fusable(leaves[l].0, leaves[l].1) else { continue };
                    let (
                        InstData::VBinary { op: BinaryOp::Band, args: parity_args, .. },
                        InstData::VBinary { op: BinaryOp::Band, args: carry_args, .. },
                    ) = (*f.inst(parity), *f.inst(carry)) else { continue };
                    let [ca, cb] = carry_args.map(|v| f.resolve(v));
                    if !((x == ca && y == cb) || (x == cb && y == ca)) {
                        continue;
                    }
                    let [p, q] = parity_args.map(|v| f.resolve(v));
                    let mask = if p == xor { q } else if q == xor { p } else { continue };
                    if is_one(mask) {
                        return Some(([add, half, parity, carry], xor, shift, mask, x, y));
                    }
                }
            }
            None
        };
        let Some((dead, xor, shift, mask, x, y)) = arms(a, b).or_else(|| arms(b, a)) else { return false };
        for d in dead {
            self.fuse(d);
        }
        self.consume(shift);
        self.consume(mask);
        if let Some(d) = self.fusable_used(xor, inst, 2) {
            self.fuse(d);
            self.consume(x);
            self.consume(y);
        } else {
            // Another user may still need the XOR, or it may live in
            // another block. Remove only the two matched edges.
            self.consume(xor);
            self.consume(xor);
        }
        let (rn, rm) = (self.reg(x), self.reg(y));
        self.emit(MInst::VecRRR { op: VecOp3::Urhadd, size: esize(shape), rd, rn, rm });
        true
    }

    fn lower_vbinary(&mut self, inst: Inst, op: BinaryOp, shape: VecShape, a: Value, b: Value, res: Value) -> R<()> {
        use BinaryOp::*;
        let size = esize(shape);
        let rd = self.vreg(res);
        if op == Bxor && self.lower_mul_eor(inst, a, b, rd) {
            return Ok(());
        }
        if op == Bxor
            && let Some((d_and, d_xor, m, x, y)) = self.xor_as_bsl(inst, a, b)
        {
            self.fuse(d_and);
            self.fuse(d_xor);
            // Both XORs read `y`; `bsl` reads it once.
            self.consume(y);
            let hint = self.bsl_hint(Some(m), x, y);
            let mr = self.reg(m);
            let xr = self.reg(x);
            let yr = self.reg(y);
            self.emit(MInst::VecBsl { rd, mask: mr, a: xr, b: yr, hint });
            return Ok(());
        }
        if op == Iadd && self.lower_urhadd(inst, shape, a, b, rd) {
            return Ok(());
        }
        if op == Iadd && size >= 1 && !shape.is_float() && self.lower_long_add(inst, shape, a, b, rd) {
            return Ok(());
        }
        if op == Iadd && !shape.is_float() && self.lower_packed_shift_acc(inst, shape, a, b, rd) {
            return Ok(());
        }
        // A full-width subtraction of a widened product can stay in one
        // accumulator op, including 64-bit destination lanes.
        if op == Isub && size >= 1 && !shape.is_float()
            && let Some(d) = self.fusable(b, inst)
            && let InstData::VBinary { op: Imul, shape: ms, args: [x, y] } = *self.f.inst(d)
            && ms == shape
            && let Some((signed, la, lb)) = self.match_mull(d, shape, x, y)
        {
            self.fuse(d);
            let (hi, rn, rm) = self.mull_regs(shape, [la, lb]);
            let acc = self.reg(a);
            let op = if signed { VecAccOp::Smlsl } else { VecAccOp::Umlsl };
            self.emit(MInst::VecAccum { op, size: size - 1, hi, rd, acc, rn, rm });
            return Ok(());
        }
        if op == Imul
            && let Some((signed, la, lb)) = self.match_mull(inst, shape, a, b)
        {
            let (hi, rn, rm) = self.mull_regs(shape, [la, lb]);
            self.emit(MInst::VecMull { signed, size: size - 1, hi, rd, rn, rm });
            return Ok(());
        }
        // acc +/- x * y: mla / mls.
        if matches!(op, Iadd | Isub) && size < 3 {
            let cands: &[(Value, Value)] = if op == Iadd { &[(a, b), (b, a)] } else { &[(a, b)] };
            for &(acc, p) in cands {
                if let Some(d) = self.fusable(p, inst)
                    && let InstData::VBinary { op: Imul, shape: ms, args: [x, y] } = *self.f.inst(d)
                    && ms.lane_bits() == shape.lane_bits()
                {
                    self.fuse(d);
                    let racc = self.reg(acc);
                    let rn = self.reg(x);
                    let rm = if self.f.resolve(x) == self.f.resolve(y) {
                        self.consume(y);
                        rn
                    } else {
                        self.reg(y)
                    };
                    self.emit(MInst::VecMla { sub: op == Isub, size, rd, acc: racc, rn, rm });
                    return Ok(());
                }
            }
        }
        // op(uzp1(x, y), uzp2(x, y)) = [x0 op x1, x2 op x3, .., y0 op y1, ..]:
        // one pairwise instruction (`addp`, `umaxp`, ..., `faddp`), what the
        // `vpaddq`/`vpmaxq`/`vpminq` intrinsics become (`vpmaxq_u8(v, v)`:
        // `x == y`, both shuffles read one operand).
        if let Some(pop) = pairwise_op(op, shape)
            && let Some((fused, x, y)) = self.pairwise_halves(inst, a, b, shape, op != Fadd)
        {
            for d in fused {
                let InstData::Shuffle { args: [p, q], .. } = *self.f.inst(d) else { unreachable!() };
                self.fuse(d);
                self.consume(p);
                self.consume(q);
            }
            self.c.uses[x.index()] += 1;
            self.c.uses[y.index()] += 1;
            let rn = self.reg(x);
            let rm = self.reg(y);
            self.emit(MInst::VecRRR { op: pop, size, rd, rn, rm });
            return Ok(());
        }
        // i32x4 multiply by an exact repeated lane from one shuffle source.
        // Keep this same-block/single-use: shared or cross-block shuffles retain
        // their ordinary lowering, and no narrower integer lane forms are implied.
        if op == Imul && shape == VecShape::I32x4 {
            for (x, s) in [(a, b), (b, a)] {
                let Some(d) = self.fusable(s, inst) else { continue };
                let InstData::Shuffle { args, idx } = *self.f.inst(d) else { continue };
                let from_a = idx[0] < 16;
                let start = usize::from(idx[0] & 15);
                if start % 4 != 0 || !(0..16).all(|i| {
                    let expected = start + i % 4;
                    usize::from(idx[i]) == expected + if from_a { 0 } else { 16 }
                }) {
                    continue;
                }
                let source = args[usize::from(!from_a)];
                self.fuse(d);
                // Ordinary shuffle lowering consumes the unused input exactly once.
                self.consume(args[usize::from(from_a)]);
                let rn = self.reg(x);
                let rm = self.reg(source);
                self.emit(MInst::VecMulElem { rd, rn, rm, lane: (start / 4) as u8 });
                return Ok(());
            }
        }
        // x * splat(s): FMUL by element, with no DUP. Match the exact float
        // shape, since the scalar in an integer splat lives in a GPR.
        if op == Fmul && matches!(shape, VecShape::F32x4 | VecShape::F64x2) {
            for (swapped, (x, s)) in [(a, b), (b, a)].into_iter().enumerate() {
                // Keep operand NaN priority for strict f32 IR. The existing
                // f64 selector accepts either orientation.
                if shape == VecShape::F32x4 && swapped != 0 && !self.decls.commute_float_nans {
                    break;
                }
                let Some(d) = self.fusable(s, inst) else { continue };
                let InstData::Splat { shape: splat_shape, arg } = *self.f.inst(d) else { continue };
                if splat_shape != shape || self.scalar_const_bits(arg).is_some() {
                    continue;
                }
                let elem = self.fusable(arg, d);
                // LD1R already folds the scalar load and DUP into one.
                if shape == VecShape::F32x4 && elem.is_some_and(|e| matches!(self.f.inst(e), InstData::Load { .. })) {
                    continue;
                }
                self.fuse(d);
                let (rm, lane) = match elem.map(|e| (e, *self.f.inst(e))) {
                    Some((e, InstData::ExtractLane { shape: extract_shape, lane, arg: w })) if extract_shape == shape => {
                        self.fuse(e);
                        (self.reg(w), lane)
                    }
                    _ => (self.reg(arg), 0),
                };
                let rn = self.reg(x);
                self.emit(MInst::VecFmulElem { size, rd, rn, rm, lane, scalar: false });
                return Ok(());
            }
        }
        let op3 = match op {
            Iadd => VecOp3::Add,
            Isub => {
                // umax(x, b) - b -> uqsub (unsigned saturating subtraction).
                if let Some(d) = self.fusable(a, inst)
                    && let InstData::VBinary { op: BinaryOp::Umax, shape: s2, args: [x, y] } = *self.f.inst(d)
                    && s2 == shape
                {
                    let b_r = self.f.resolve(b);
                    let (lhs, dup) = if self.f.resolve(y) == b_r {
                        (Some(x), y)
                    } else if self.f.resolve(x) == b_r {
                        (Some(y), x)
                    } else {
                        (None, y)
                    };
                    if let Some(lhs) = lhs {
                        self.fuse(d);
                        let rn = self.reg(lhs);
                        let rm = self.reg(b);
                        self.consume(dup);
                        self.emit(MInst::VecRRR { op: VecOp3::Uqsub, size, rd, rn, rm });
                        return Ok(());
                    }
                }
                VecOp3::Sub
            }
            Imul if size < 3 => VecOp3::Mul,
            Band | Bor => {
                // (m & x) | (!m & y): one `bsl` (`vbslq_*` where instcombine
                // has not made it a `vselect`, as at -O0).
                if op == Bor
                    && let Some(([d0, d1], n, m, x, y)) = self.or_as_bsl(inst, a, b)
                {
                    self.fuse(d0);
                    self.fuse(d1);
                    self.fuse(n);
                    // The AND and the NOT both read `m`; `bsl` reads it once.
                    self.consume(m);
                    let hint = self.bsl_hint(Some(m), x, y);
                    let mr = self.reg(m);
                    let xr = self.reg(x);
                    let yr = self.reg(y);
                    self.emit(MInst::VecBsl { rd, mask: mr, a: xr, b: yr, hint });
                    return Ok(());
                }
                // and/orr with an inverted operand: bic/orn.
                let (inv, fold) = if op == Band { (VecOp3::Bic, VecOp3::And) } else { (VecOp3::Orn, VecOp3::Orr) };
                for (x, y) in [(a, b), (b, a)] {
                    if let Some((d, z)) = self.fusable_not(y, inst) {
                        self.fuse(d);
                        let rn = self.reg(x);
                        let rm = self.reg(z);
                        self.emit(MInst::VecRRR { op: inv, size: 0, rd, rn, rm });
                        return Ok(());
                    }
                }
                let bic = op == Band;
                for (x, k) in [(a, b), (b, a)] {
                    // Keep the register form when its constant setup is shared
                    // or hoisted, or when the immediate form risks a copy of x.
                    if self.c.uses[self.f.resolve(x).index()] != 1 || self.fusable(k, inst).is_none() {
                        continue;
                    }
                    if let Some(bits) = self.vconst_bits(k)
                        && let Some((cmode, imm)) = vec_logic_imm(if bic { !bits } else { bits })
                    {
                        self.consume(k);
                        let rn = self.reg(x);
                        self.emit(MInst::VecLogicImm { bic, cmode, imm, rd, rn });
                        return Ok(());
                    }
                }
                fold
            }
            Bxor => VecOp3::Eor,
            Sqdmulh => VecOp3::Sqdmulh,
            Sqrdmulh => VecOp3::Sqrdmulh,
            Swizzle => VecOp3::Tbl,
            Smin if size < 3 => VecOp3::Smin,
            Smax if size < 3 => VecOp3::Smax,
            Umin if size < 3 => VecOp3::Umin,
            Umax if size < 3 => VecOp3::Umax,
            Fadd => VecOp3::Fadd,
            Fsub => VecOp3::Fsub,
            Fmul => VecOp3::Fmul,
            Fdiv => VecOp3::Fdiv,
            Fmin | Fmax => {
                let vop = if op == Fmin { VecOp3::Fminnm } else { VecOp3::Fmaxnm };
                if self.f.resolve(a) == self.f.resolve(b) {
                    // min(x, x): fminnm already returns a (quiet) NaN for NaN.
                    let rn = self.reg(a);
                    self.consume(b);
                    self.emit(MInst::VecRRR { op: vop, size, rd, rn, rm: rn });
                } else {
                    let rn = self.quiet_vec(a, shape);
                    let rm = self.quiet_vec(b, shape);
                    self.emit(MInst::VecRRR { op: vop, size, rd, rn, rm });
                }
                return Ok(());
            }
            Ishl | Ushr | Sshr => {
                self.lower_vshift(op, shape, a, b, rd);
                return Ok(());
            }
            Smin | Smax | Umin | Umax => {
                // 64-bit lanes: compare + bitwise select.
                let ra = self.reg(a);
                let rb = self.reg(b);
                let m = self.new_vreg(RegClass::Vector);
                let (cop, x, y) = match op {
                    Smin => (VecOp3::Cmgt, rb, ra),
                    Smax => (VecOp3::Cmgt, ra, rb),
                    Umin => (VecOp3::Cmhi, rb, ra),
                    _ => (VecOp3::Cmhi, ra, rb),
                };
                self.emit(MInst::VecRRR { op: cop, size, rd: m, rn: x, rm: y });
                self.emit(MInst::VecBsl { rd, mask: m, a: ra, b: rb, hint: 0 });
                return Ok(());
            }
            Imul => {
                // i64x2: no NEON multiply; two scalar multiplies.
                let ra = self.reg(a);
                let rb = self.reg(b);
                let mut p = [zr(); 2];
                for (k, pk) in p.iter_mut().enumerate() {
                    let (x, y) = (self.new_int(), self.new_int());
                    if k == 0 {
                        self.emit(MInst::MovFromFpu { sz: FSize::D, rd: x, rn: ra });
                        self.emit(MInst::MovFromFpu { sz: FSize::D, rd: y, rn: rb });
                    } else {
                        self.emit(MInst::VecGetHi { rd: x, rn: ra });
                        self.emit(MInst::VecGetHi { rd: y, rn: rb });
                    }
                    *pk = self.new_int();
                    self.emit(MInst::AluRRRR { op: Alu3Op::Madd, sz: Size::X, rd: *pk, rn: x, rm: y, ra: zr() });
                }
                self.emit(MInst::VecFromHalves { rd, lo: p[0], hi: p[1] });
                return Ok(());
            }
            Fcopysign => {
                let mag = if size == 2 { splat_bits(32, 0x7fff_ffff) } else { splat_bits(64, 0x7fff_ffff_ffff_ffff) };
                let hint = self.bsl_hint(None, a, b);
                let m = self.vec_const_reg(mag);
                let ra = self.reg(a);
                let rb = self.reg(b);
                self.emit(MInst::VecBsl { rd, mask: m, a: ra, b: rb, hint });
                return Ok(());
            }
            _ => return unsupported(format!("v{}.{shape}", op.name())),
        };
        let rn = self.reg(a);
        let rm = self.reg(b);
        self.emit(MInst::VecRRR { op: op3, size, rd, rn, rm });
        Ok(())
    }

    /// Lane-wise shifts; amounts are taken modulo the lane width.
    fn lower_vshift(&mut self, op: BinaryOp, shape: VecShape, a: Value, b: Value, rd: Reg) {
        let size = esize(shape);
        let lb = shape.lane_bits();
        let n = shape.lanes();
        if let Some(c) = self.vconst_bits(b) {
            self.consume(b);
            let amts: SmallVec<[u64; 16]> = (0..n).map(|i| lane_of(c, lb, i) & (lb as u64 - 1)).collect();
            let rn = self.reg(a);
            if amts.iter().all(|&k| k == amts[0]) {
                let k = amts[0] as u8;
                if k == 0 {
                    self.emit(MInst::VMov { rd, rn });
                } else {
                    let sop = match op {
                        BinaryOp::Ishl => VecShiftOp::Shl,
                        BinaryOp::Ushr => VecShiftOp::Ushr,
                        _ => VecShiftOp::Sshr,
                    };
                    self.emit(MInst::VecShiftImm { op: sop, size, rd, rn, amt: k });
                }
                return;
            }
            // Per-lane constant amounts: ushl/sshl by a (negated) constant.
            let neg = op != BinaryOp::Ishl;
            let bits = (0..n).fold(0u128, |acc, i| {
                let k = if neg { amts[i as usize].wrapping_neg() } else { amts[i as usize] };
                acc | ((k as u128 & (u128::MAX >> (128 - lb))) << (i * lb))
            });
            let m = self.vec_const_reg(bits);
            let sop = if op == BinaryOp::Sshr { VecOp3::Sshl } else { VecOp3::Ushl };
            self.emit(MInst::VecRRR { op: sop, size, rd, rn, rm: m });
            return;
        }
        let mask = self.vec_const_reg(splat_bits(lb, lb as u64 - 1));
        let rn = self.reg(a);
        let rb = self.reg(b);
        let t = self.new_vreg(RegClass::Vector);
        self.emit(MInst::VecRRR { op: VecOp3::And, size: 0, rd: t, rn: rb, rm: mask });
        let amt = if op == BinaryOp::Ishl {
            t
        } else {
            let t2 = self.new_vreg(RegClass::Vector);
            self.emit(MInst::VecRR { op: VecOp2::Neg, size, rd: t2, rn: t });
            t2
        };
        let sop = if op == BinaryOp::Sshr { VecOp3::Sshl } else { VecOp3::Ushl };
        self.emit(MInst::VecRRR { op: sop, size, rd, rn, rm: amt });
    }

    // ------------------------------------------------------- compares

    fn vicmp_into(&mut self, inst: Inst, cc: IntCC, shape: VecShape, a: Value, b: Value, rd: Reg) {
        let size = esize(shape);
        let (mut a, mut b, mut cc) = (a, b, cc);
        if self.vconst_bits(a) == Some(0) && self.vconst_bits(b) != Some(0) {
            std::mem::swap(&mut a, &mut b);
            cc = cc.swap();
        }
        if self.vconst_bits(b) == Some(0) {
            self.consume(b);
            // CMTST tests the lane-wise intersection without materializing it.
            if matches!(cc, IntCC::Ne | IntCC::Ugt)
                && let Some(and) = self.fusable(a, inst)
                && let InstData::VBinary { op: BinaryOp::Band, shape: and_shape, args: [x, y] } = *self.f.inst(and)
                && shape == and_shape
            {
                self.fuse(and);
                let rn = self.reg(x);
                let rm = self.reg(y);
                self.emit(MInst::VecRRR { op: VecOp3::Cmtst, size, rd, rn, rm });
                return;
            }
            let zop = match cc {
                IntCC::Eq | IntCC::Ule => Some(VecOp2::Cmeq0),
                IntCC::Sgt => Some(VecOp2::Cmgt0),
                IntCC::Sge => Some(VecOp2::Cmge0),
                IntCC::Slt => Some(VecOp2::Cmlt0),
                IntCC::Sle => Some(VecOp2::Cmle0),
                _ => None,
            };
            if let Some(op) = zop {
                let rn = self.reg(a);
                self.emit(MInst::VecRR { op, size, rd, rn });
                return;
            }
            match cc {
                IntCC::Ne | IntCC::Ugt => {
                    let rn = self.reg(a);
                    self.emit(MInst::VecRRR { op: VecOp3::Cmtst, size, rd, rn, rm: rn });
                }
                IntCC::Uge => {
                    self.consume(a);
                    self.emit(MInst::VecLoadConst { rd, bits: [u64::MAX; 2] });
                }
                _ => {
                    // ult 0
                    self.consume(a);
                    self.emit(MInst::VecLoadConst { rd, bits: [0; 2] });
                }
            }
            return;
        }
        let ra = self.reg(a);
        let rb = if self.f.resolve(a) == self.f.resolve(b) {
            self.consume(b);
            ra
        } else {
            self.reg(b)
        };
        let (op, x, y) = match cc {
            IntCC::Eq | IntCC::Ne => (VecOp3::Cmeq, ra, rb),
            IntCC::Sgt => (VecOp3::Cmgt, ra, rb),
            IntCC::Sge => (VecOp3::Cmge, ra, rb),
            IntCC::Slt => (VecOp3::Cmgt, rb, ra),
            IntCC::Sle => (VecOp3::Cmge, rb, ra),
            IntCC::Ugt => (VecOp3::Cmhi, ra, rb),
            IntCC::Uge => (VecOp3::Cmhs, ra, rb),
            IntCC::Ult => (VecOp3::Cmhi, rb, ra),
            IntCC::Ule => (VecOp3::Cmhs, rb, ra),
        };
        if cc == IntCC::Ne {
            let t = self.new_vreg(RegClass::Vector);
            self.emit(MInst::VecRRR { op, size, rd: t, rn: x, rm: y });
            self.emit(MInst::VecRR { op: VecOp2::Not, size: 0, rd, rn: t });
        } else {
            self.emit(MInst::VecRRR { op, size, rd, rn: x, rm: y });
        }
    }

    fn vfcmp_into(&mut self, cc: FloatCC, shape: VecShape, a: Value, b: Value, rd: Reg) {
        let size = esize(shape);
        let (mut a, mut b, mut cc) = (a, b, cc);
        // IEEE comparisons treat +0 and -0 alike. Immediate zero forms
        // also cover constants mixing the two signs in different lanes.
        let sign = splat_bits(shape.lane_bits(), 1u64 << (shape.lane_bits() - 1));
        let a_zero = self.vconst_bits(a).is_some_and(|bits| bits & !sign == 0);
        let b_zero = self.vconst_bits(b).is_some_and(|bits| bits & !sign == 0);
        if a_zero && !b_zero {
            std::mem::swap(&mut a, &mut b);
            cc = fcc_swap(cc);
        }
        if (a_zero || b_zero) && !matches!(cc, FloatCC::Ord | FloatCC::Uno) {
            self.consume(b);
            let rn = self.reg(a);
            let op = match cc {
                FloatCC::Eq | FloatCC::Ne => VecOp2::Fcmeq0,
                FloatCC::Gt => VecOp2::Fcmgt0,
                FloatCC::Ge => VecOp2::Fcmge0,
                FloatCC::Lt => VecOp2::Fcmlt0,
                _ => VecOp2::Fcmle0,
            };
            if cc == FloatCC::Ne {
                let t = self.new_vreg(RegClass::Vector);
                self.emit(MInst::VecRR { op, size, rd: t, rn });
                self.emit(MInst::VecRR { op: VecOp2::Not, size: 0, rd, rn: t });
            } else {
                self.emit(MInst::VecRR { op, size, rd, rn });
            }
            return;
        }
        // Ordered/unordered compares against a constant known not to be
        // NaN in *any* lane need test only the other operand. This does
        // not use never_snan: quiet NaNs must still make lanes unordered.
        if matches!(cc, FloatCC::Ord | FloatCC::Uno) {
            let (exp, frac) = match shape {
                VecShape::F32x4 => (0x7f80_0000, 0x007f_ffff),
                VecShape::F64x2 => (0x7ff0_0000_0000_0000, 0x000f_ffff_ffff_ffff),
                _ => unreachable!("NEON vector float compare requires f32 or f64 lanes"),
            };
            let no_nan = |v| {
                self.vconst_bits(v).is_some_and(|bits| {
                    (0..shape.lanes()).all(|i| {
                        let k = lane_of(bits, shape.lane_bits(), i);
                        k & exp != exp || k & frac == 0
                    })
                })
            };
            if no_nan(a) || no_nan(b) {
                let (x, k) = if no_nan(b) { (a, b) } else { (b, a) };
                self.consume(k);
                let rn = self.reg(x);
                let out = if cc == FloatCC::Ord { rd } else { self.new_vreg(RegClass::Vector) };
                self.emit(MInst::VecRRR { op: VecOp3::Fcmeq, size, rd: out, rn, rm: rn });
                if cc == FloatCC::Uno {
                    self.emit(MInst::VecRR { op: VecOp2::Not, size: 0, rd, rn: out });
                }
                return;
            }
        }
        let same = self.f.resolve(a) == self.f.resolve(b);
        let ra = self.reg(a);
        let rb = if same {
            self.consume(b);
            ra
        } else {
            self.reg(b)
        };
        let invert = matches!(cc, FloatCC::Ne | FloatCC::Uno);
        let out = if invert { self.new_vreg(RegClass::Vector) } else { rd };
        match cc {
            FloatCC::Ord | FloatCC::Uno => {
                if same {
                    self.emit(MInst::VecRRR { op: VecOp3::Fcmeq, size, rd: out, rn: ra, rm: ra });
                } else {
                    let t1 = self.new_vreg(RegClass::Vector);
                    let t2 = self.new_vreg(RegClass::Vector);
                    self.emit(MInst::VecRRR { op: VecOp3::Fcmeq, size, rd: t1, rn: ra, rm: ra });
                    self.emit(MInst::VecRRR { op: VecOp3::Fcmeq, size, rd: t2, rn: rb, rm: rb });
                    self.emit(MInst::VecRRR { op: VecOp3::And, size: 0, rd: out, rn: t1, rm: t2 });
                }
            }
            _ => {
                let (op, x, y) = match cc {
                    FloatCC::Eq | FloatCC::Ne => (VecOp3::Fcmeq, ra, rb),
                    FloatCC::Gt => (VecOp3::Fcmgt, ra, rb),
                    FloatCC::Ge => (VecOp3::Fcmge, ra, rb),
                    FloatCC::Lt => (VecOp3::Fcmgt, rb, ra),
                    _ => (VecOp3::Fcmge, rb, ra),
                };
                self.emit(MInst::VecRRR { op, size, rd: out, rn: x, rm: y });
            }
        }
        if invert {
            self.emit(MInst::VecRR { op: VecOp2::Not, size: 0, rd, rn: out });
        }
    }

    // ------------------------------------------------------- select

    /// Which `bsl` operand the result should reuse (0 mask, 1 a, 2 b): one
    /// whose value dies here.
    fn bsl_hint(&self, mask: Option<Value>, a: Value, b: Value) -> u8 {
        let single = |v: Value| self.c.uses[self.f.resolve(v).index()] == 1;
        if let Some(m) = mask
            && single(m)
        {
            return 0;
        }
        if single(b) {
            2
        } else if single(a) {
            1
        } else {
            0
        }
    }

    /// select(a cc b, a-b, b-a), with the larger operand first in each
    /// subtraction. Equality needs no special case: both arms return zero.
    fn lower_absdiff_select(&mut self, inst: Inst, args: [Value; 3], rd: Reg) -> Option<()> {
        let [m, t, f] = args;
        let d = self.fusable(m, inst)?;
        let InstData::VIcmp { cc, shape, args: [a, b] } = *self.f.inst(d) else { return None };
        if shape.is_float() || shape.lane_bits() > 32 { return None; }
        let (op, greater) = match cc {
            IntCC::Ugt | IntCC::Uge => (VecOp3::Uabd, true),
            IntCC::Ult | IntCC::Ule => (VecOp3::Uabd, false),
            IntCC::Sgt | IntCC::Sge => (VecOp3::Sabd, true),
            IntCC::Slt | IntCC::Sle => (VecOp3::Sabd, false),
            _ => return None,
        };
        let (a, b) = (self.f.resolve(a), self.f.resolve(b));
        let (hi, lo) = if greater { (a, b) } else { (b, a) };
        let sub = |v, expect| {
            let s = self.fusable(v, inst)?;
            let InstData::VBinary { op: BinaryOp::Isub, shape: s2, args: [x, y] } = *self.f.inst(s)
                else { return None };
            (s2 == shape && (self.f.resolve(x), self.f.resolve(y)) == expect).then_some(s)
        };
        let st = sub(t, (hi, lo))?;
        let sf = sub(f, (lo, hi))?;
        self.fuse(d);
        self.fuse(st);
        self.fuse(sf);
        // The compare and two subtracts read each operand three times.
        for _ in 0..2 {
            self.consume(a);
            self.consume(b);
        }
        let rn = self.reg(a);
        let rm = self.reg(b);
        self.emit(MInst::VecRRR { op, size: esize(shape), rd, rn, rm });
        Some(())
    }

    /// `x < 0 ? -x : x` (including equivalent signed compare spellings).
    /// NEON ABS, like the IR negation, wraps on the most negative lane.
    fn lower_wrapping_abs(&mut self, inst: Inst, mask: Value, a: Value, b: Value, rd: Reg) -> bool {
        let Some(cmp) = self.fusable(mask, inst) else { return false };
        let InstData::VIcmp { mut cc, shape, args: [mut x, mut zero] } = *self.f.inst(cmp) else { return false };
        if !matches!(cc, IntCC::Slt | IntCC::Sle | IntCC::Sgt | IntCC::Sge) {
            return false;
        }
        if self.vconst_bits(zero) != Some(0) {
            if self.vconst_bits(x) != Some(0) {
                return false;
            }
            std::mem::swap(&mut x, &mut zero);
            cc = cc.swap();
        }
        let (negative, positive) = if matches!(cc, IntCC::Slt | IntCC::Sle) { (a, b) } else { (b, a) };
        if self.f.resolve(positive) != self.f.resolve(x) {
            return false;
        }
        let Some(neg) = self.fusable(negative, inst) else { return false };
        let InstData::VUnary { op: UnaryOp::Ineg, shape: neg_shape, arg } = *self.f.inst(neg) else { return false };
        if neg_shape != shape || self.f.resolve(arg) != self.f.resolve(x) {
            return false;
        }
        self.fuse(cmp);
        self.fuse(neg);
        self.consume(zero);
        // The compare, negation and select each read x; ABS reads it once.
        self.consume(x);
        self.consume(x);
        let rn = self.reg(x);
        self.emit(MInst::VecRR { op: VecOp2::Abs, size: esize(shape), rd, rn });
        true
    }

    fn lower_vselect(&mut self, inst: Inst, args: [Value; 3], res: Value) {
        let rd = self.vreg(res);
        if self.lower_absdiff_select(inst, args, rd).is_some() {
            return;
        }
        let [m, mut a, mut b] = args;
        if self.lower_wrapping_abs(inst, m, a, b, rd) {
            return;
        }
        // select(x cc y, x, y) is a lane-wise integer min/max.
        if let Some(d) = self.fusable(m, inst)
            && let InstData::VIcmp { cc, shape, args: [x, y] } = *self.f.inst(d)
            && shape != VecShape::I64x2
        {
            let r = |v: Value| self.f.resolve(v);
            let same = (r(a), r(b)) == (r(x), r(y));
            let swapped = (r(a), r(b)) == (r(y), r(x));
            let op = match cc {
                IntCC::Sgt | IntCC::Sge => Some(VecOp3::Smax),
                IntCC::Slt | IntCC::Sle => Some(VecOp3::Smin),
                IntCC::Ugt | IntCC::Uge => Some(VecOp3::Umax),
                IntCC::Ult | IntCC::Ule => Some(VecOp3::Umin),
                _ => None,
            };
            if let Some(op) = op
                && (same || swapped)
            {
                let op = if same {
                    op
                } else {
                    match op {
                        VecOp3::Smax => VecOp3::Smin,
                        VecOp3::Smin => VecOp3::Smax,
                        VecOp3::Umax => VecOp3::Umin,
                        _ => VecOp3::Umax,
                    }
                };
                self.fuse(d);
                let rn = self.reg(a);
                let rm = if r(a) == r(b) {
                    self.consume(b);
                    rn
                } else {
                    self.reg(b)
                };
                self.emit(MInst::VecRRR { op, size: esize(shape), rd, rn, rm });
                return;
            }
        }
        // An inverted mask (vbnot, or a compare lowered as not(...)) is
        // folded by swapping the arms.
        let mut mreg: Option<Reg> = None;
        if let Some((d, z)) = self.fusable_not(m, inst) {
            self.fuse(d);
            mreg = Some(self.reg(z));
            std::mem::swap(&mut a, &mut b);
        } else if let Some(d) = self.fusable(m, inst) {
            match *self.f.inst(d) {
                InstData::VIcmp { cc: IntCC::Ne, shape, args: ca }
                    if self.vconst_bits(ca[0]) != Some(0) && self.vconst_bits(ca[1]) != Some(0) =>
                {
                    self.fuse(d);
                    let t = self.new_vreg(RegClass::Vector);
                    self.vicmp_into(d, IntCC::Eq, shape, ca[0], ca[1], t);
                    mreg = Some(t);
                    std::mem::swap(&mut a, &mut b);
                }
                InstData::VFcmp { cc: cc @ (FloatCC::Ne | FloatCC::Uno), shape, args: ca } => {
                    self.fuse(d);
                    let t = self.new_vreg(RegClass::Vector);
                    let inv = if cc == FloatCC::Ne { FloatCC::Eq } else { FloatCC::Ord };
                    self.vfcmp_into(inv, shape, ca[0], ca[1], t);
                    mreg = Some(t);
                    std::mem::swap(&mut a, &mut b);
                }
                _ => {}
            }
        }
        let fresh_mask = mreg.is_some();
        let (ca, cb) = (self.vconst_bits(a), self.vconst_bits(b));
        let logic = match (ca, cb) {
            (_, Some(0)) => Some((VecOp3::And, true, false)), // m & a
            (Some(0), _) => Some((VecOp3::Bic, false, false)), // b & !m
            (Some(u128::MAX), _) => Some((VecOp3::Orr, false, false)), // m | b
            (_, Some(u128::MAX)) => Some((VecOp3::Orn, true, true)), // a | !m
            _ => None,
        };
        if let Some((op, keep_a, a_first)) = logic {
            let mr = match mreg {
                Some(r) => r,
                None => self.reg(m),
            };
            let (rn, rm) = if keep_a {
                self.consume(b);
                let ra = self.reg(a);
                if a_first { (ra, mr) } else { (mr, ra) }
            } else {
                self.consume(a);
                let rb = self.reg(b);
                if op == VecOp3::Bic { (rb, mr) } else { (mr, rb) }
            };
            self.emit(MInst::VecRRR { op, size: 0, rd, rn, rm });
            return;
        }
        let hint = if fresh_mask { 0 } else { self.bsl_hint(Some(m), a, b) };
        let mr = match mreg {
            Some(r) => r,
            None => self.reg(m),
        };
        let ra = self.reg(a);
        let rb = self.reg(b);
        self.emit(MInst::VecBsl { rd, mask: mr, a: ra, b: rb, hint });
    }

    // ------------------------------------------------------- shuffles

    /// Fold a per-lane rounding bias, right shift and truncation. Adding
    /// the bias may wrap, but the removed carry is above the narrow lane
    /// after any shift encodable by RSHRN (at most the narrow lane size).
    fn lower_rounding_narrow(&mut self, inst: Inst, args: [Value; 2], idx: [u8; 16], rd: Reg) -> bool {
        for (src, zero) in [(0, 1), (1, 0)] {
            if self.vconst_bits(args[zero]) != Some(0) || !idx[8..].iter().all(|&b| usize::from(b / 16) == zero) {
                continue;
            }
            let Some(shift) = self.fusable(args[src], inst) else { continue };
            let InstData::VBinary { op: BinaryOp::Ushr, shape, args: [biased, count] } = *self.f.inst(shift) else { continue };
            let size = match shape {
                VecShape::I16x8 => 0,
                VecShape::I32x4 => 1,
                VecShape::I64x2 => 2,
                _ => continue,
            };
            let narrow_bytes = 1 << size;
            if !idx[..8].iter().enumerate().all(|(j, &b)| usize::from(b) == 16 * src + 2 * (j / narrow_bytes) * narrow_bytes + j % narrow_bytes) {
                continue;
            }
            let Some(amt) = self.packed_shift_amount(count, shape).filter(|&n| usize::from(n) <= 8 * narrow_bytes) else { continue };
            let Some(add) = self.fusable(biased, shift) else { continue };
            let InstData::VBinary { op: BinaryOp::Iadd, shape: s, args: [x, y] } = *self.f.inst(add) else { continue };
            if s != shape {
                continue;
            }
            let bias = Some(splat_bits(shape.lane_bits(), 1 << (amt - 1)));
            let (input, k) = if self.vconst_bits(y) == bias {
                (x, y)
            } else if self.vconst_bits(x) == bias {
                (y, x)
            } else {
                continue;
            };
            self.fuse(shift);
            self.fuse(add);
            self.consume(args[zero]);
            self.consume(k);
            self.consume(count);
            let rn = self.reg(input);
            self.emit(MInst::VecShiftImm { op: VecShiftOp::Rshrn, size, rd, rn, amt });
            return true;
        }
        false
    }

    /// An 8-byte splat used to carry the extracted high half of a vector.
    fn neon_high_half(&self, user: Inst, v: Value) -> Option<(Value, SmallVec<[Inst; 2]>)> {
        let d = self.fusable(v, user)?;
        match *self.f.inst(d) {
            InstData::Splat { shape: VecShape::F64x2, arg }
                if let Some(e) = self.fusable(arg, d)
                    && let InstData::ExtractLane { shape: VecShape::F64x2 | VecShape::I64x2, lane: 1, arg: src } = *self.f.inst(e) =>
            {
                Some((src, SmallVec::from_slice(&[d, e])))
            }
            _ => None,
        }
    }

    /// Constant lane replicated by an extract/splat or a single-source shuffle.
    fn neon_lane_splat(&self, user: Inst, v: Value, shape: VecShape) -> Option<NeonLaneSplat> {
        let d = self.fusable(v, user)?;
        match *self.f.inst(d) {
            InstData::Splat { shape: s, arg } if s == shape => {
                let e = self.fusable(arg, d)?;
                let InstData::ExtractLane { shape: t, lane, arg: src } = *self.f.inst(e) else { return None };
                (t == shape).then(|| NeonLaneSplat { src, lane, defs: SmallVec::from_slice(&[d, e]), unread: None })
            }
            InstData::Shuffle { args, idx } => {
                let es = (shape.lane_bits() / 8) as u8;
                let k = idx[0];
                let lane = (k % 16) / es;
                let side = usize::from(k >= 16);
                (k < 32 && k.is_multiple_of(es) && idx.iter().enumerate().all(|(i, &b)| b == k + i as u8 % es))
                    .then(|| NeonLaneSplat { src: args[side], lane, defs: SmallVec::from_slice(&[d]), unread: Some(args[1 - side]) })
            }
            _ => None,
        }
    }

    pub(super) fn try_neon_raw_fold(&mut self, inst: Inst, spec: &str, args: &[Value]) -> bool {
        if let ("0e617800_Dn_v128v128", &[a]) = (spec, args)
            && let Some((src, defs)) = self.neon_high_half(inst, a)
        {
            for d in defs { self.fuse(d); }
            let rd = self.vreg(self.f.first_result(inst));
            let rn = self.reg(src);
            self.emit(MInst::Neon { enc: 0x4E61_7800, rd, rn, rm: None, acc: None });
            return true;
        }

        let shape = match spec {
            "4e20cc00_Dnmt_v128v128v128v128" => VecShape::F32x4,
            "4e60cc00_Dnmt_v128v128v128v128" => VecShape::F64x2,
            _ => return false,
        };
        let &[mut a, b, acc] = args else { return false };
        // FMLS negates the first multiplicand, as does stdarch's vfmsq.
        // This only rewrites an existing fused operation.
        let neg = self.fusable(a, inst).and_then(|d| match *self.f.inst(d) {
            InstData::VUnary { op: UnaryOp::Fneg, shape: s, arg } if s == shape => Some((d, arg)),
            _ => None,
        });
        if let Some((_, arg)) = neg { a = arg; }
        let Some(NeonLaneSplat { src, lane, defs, unread }) = self.neon_lane_splat(inst, b, shape) else { return false };
        if let Some((d, _)) = neg { self.fuse(d); }
        for d in defs { self.fuse(d); }
        if let Some(v) = unread { self.consume(v); }
        let rd = self.vreg(self.f.first_result(inst));
        let rn = self.reg(a);
        let rm = self.reg(src);
        let acc = self.reg(acc);
        let enc = 0x4F80_1000 | (u32::from(neg.is_some()) << 14) | if shape == VecShape::F64x2 {
            (1 << 22) | (u32::from(lane) << 11)
        } else {
            (u32::from(lane & 1) << 21) | (u32::from(lane >> 1) << 11)
        };
        self.emit(MInst::Neon { enc, rd, rn, rm: Some(rm), acc: Some(acc) });
        true
    }

    /// A generated raw instruction (not inline assembly) with one user,
    /// in the same effect interval. This lets a saturating narrow retain its
    /// cumulative saturation flag without moving past an FP status observer.
    fn neon_raw_def(&self, v: Value, inst: Inst) -> Option<(Inst, u32, &str, &[Value])> {
        let v = self.f.resolve(v);
        let d = self.f.value_inst(v)?;
        if self.c.uses[v.index()] != 1
            || self.c.fused[d.index()]
            || self.c.inst_block[d.index()] != self.c.inst_block[inst.index()]
            || self.c.inst_color[d.index()] != self.c.inst_color[inst.index()]
        {
            return None;
        }
        let InstData::Call { callee, args } = *self.f.inst(d) else { return None };
        if forge_codegen::legalize::func_id_libcall(callee).is_some() { return None; }
        let spec = self.decls.func(callee).name.strip_prefix("__forge_a64_raw_")?;
        let (word, desc) = spec.split_once('_')?;
        Some((d, u32::from_str_radix(word, 16).ok()?, desc, self.f.list(args)))
    }

    /// Expose a vector underneath the frontend's 64-bit vector ABI adapter.
    /// This result is only suitable for consumers of the low 64 bits.
    fn neon_unwrap_low(&self, user: Inst, v: Value) -> (Value, SmallVec<[Inst; 2]>) {
        if let Some(d) = self.fusable(v, user)
            && let InstData::Splat { shape: VecShape::F64x2, arg } = *self.f.inst(d)
            && self.scalar_const_bits(arg).is_none()
        {
            if let Some(e) = self.fusable(arg, d)
                && let InstData::ExtractLane { shape: VecShape::F64x2, lane: 0, arg: src } = *self.f.inst(e)
            {
                return (src, SmallVec::from_slice(&[d, e]));
            }
            return (arg, SmallVec::from_slice(&[d]));
        }
        (v, SmallVec::new())
    }

    fn try_neon_long_absdiff(&mut self, inst: Inst, a: Value, b: Value, idx: &[u8; 16], res: Value) -> bool {
        for (data, zero, base) in [(a, b, 0u8), (b, a, 16)] {
            if self.vconst_bits(zero) != Some(0) { continue; }
            for lg in 0..=2 {
                let es = 1u8 << lg;
                if !(0..16u8).all(|i| {
                    if i % (2 * es) < es {
                        idx[i as usize] == base + (i / (2 * es)) * es + (i % es)
                    } else {
                        (idx[i as usize] < 16) == (base == 16)
                    }
                }) {
                    continue;
                }
                let (src, peel) = self.neon_unwrap_low(inst, data);
                let user = peel.last().copied().unwrap_or(inst);
                let Some((d, word, "Dnm_v128v128v128", &[x, y])) = self.neon_raw_def(src, user) else { continue; };
                if word != (0x2E20_7400 | (lg << 22)) { continue; }
                let Some((x, xd)) = self.neon_high_half(d, x) else { continue; };
                let Some((y, yd)) = self.neon_high_half(d, y) else { continue; };
                if xd.iter().any(|d| yd.contains(d)) { continue; }
                for q in peel.into_iter().chain([d]).chain(xd).chain(yd) { self.fuse(q); }
                self.consume(zero);
                let rd = self.vreg(res);
                let rn = self.reg(x);
                let rm = self.reg(y);
                self.emit(MInst::Neon { enc: 0x6E20_7000 | (lg << 22), rd, rn, rm: Some(rm), acc: None });
                return true;
            }
        }
        false
    }

    fn try_neon_narrow_high(&mut self, inst: Inst, a: Value, b: Value, idx: &[u8; 16], res: Value) -> bool {
        let (lo, hi) = if idx.iter().copied().eq((0..8).chain(16..24)) { (a, b) }
        else if idx.iter().copied().eq((16..24).chain(0..8)) { (b, a) }
        else { return false; };
        if self.f.resolve(lo) == self.f.resolve(hi) { return false; }
        let (src, peel) = self.neon_unwrap_low(inst, hi);
        let user = peel.last().copied().unwrap_or(inst);
        let existing = self.neon_raw_def(src, user).and_then(|(d, word, desc, args)| {
            let &[wide] = args else { return None; };
            let narrow = word & !(3 << 22);
            (desc == "Dn_v128v128"
                && matches!(narrow, 0x0E21_2800 | 0x0E21_4800 | 0x2E21_4800 | 0x2E21_2800)
                && (word >> 22) & 3 != 3
                && self.c.inst_color[d.index()] == self.c.inst_color[inst.index()])
                .then_some((d, word, wide, None))
        });
        let shuffle = || {
            let d = self.fusable(src, user)?;
            let InstData::Shuffle { args: [x, y], idx } = *self.f.inst(d) else { return None; };
            for lg in 0..=2 {
                let es = 1u8 << lg;
                for (wide, other, base) in [(x, y, 0u8), (y, x, 16)] {
                    if (0..8u8).all(|i| {
                        let k = base + (i / es) * 2 * es + i % es;
                        idx[i as usize] == k || (self.f.resolve(x) == self.f.resolve(y) && idx[i as usize] == (k ^ 16))
                    }) {
                        return Some((d, 0x0E21_2800 | (lg << 22), wide, Some(other)));
                    }
                }
            }
            None
        };
        let Some((d, word, wide, other)) = existing.or_else(shuffle) else { return false; };
        for p in peel.into_iter().chain([d]) { self.fuse(p); }
        if let Some(v) = other { self.consume(v); }
        let rd = self.vreg(res);
        let rn = self.reg(wide);
        let (lo, defs) = self.neon_unwrap_low(inst, lo);
        for d in defs { self.fuse(d); }
        let acc = self.reg(lo);
        self.emit(MInst::Neon { enc: word | (1 << 30), rd, rn, rm: None, acc: Some(acc) });
        true
    }

    fn lower_shuffle(&mut self, inst: Inst, a: Value, b: Value, idx: [u8; 16], res: Value) {
        if self.try_neon_narrow_high(inst, a, b, &idx, res) || self.try_neon_long_absdiff(inst, a, b, &idx, res) {
            return;
        }
        let rd = self.vreg(res);
        let (a, b) = (self.f.resolve(a), self.f.resolve(b));
        if self.lower_rounding_narrow(inst, [a, b], idx, rd) {
            return;
        }
        let mut idx = idx;
        if a == b {
            for i in idx.iter_mut() {
                *i &= 15;
            }
        }
        // A scalar DUP of a D lane clears the high 64 bits. When the
        // upper bytes all select a zero operand, avoid materializing it
        // and avoid a table mask, regardless of which zero bytes are named.
        if a != b {
            for (data, zero, base) in [(a, b, 0u8), (b, a, 16)] {
                if self.vconst_bits(zero) != Some(0)
                    || !idx[8..].iter().all(|&i| (i < 16) != (base == 0))
                {
                    continue;
                }
                for lane in 0..2u8 {
                    if idx[..8].iter().copied().eq(base + lane * 8..base + lane * 8 + 8) {
                        self.consume(zero);
                        let rn = self.reg(data);
                        self.emit(MInst::VecDupElem { size: 3, rd, rn, lane, scalar: true });
                        return;
                    }
                }
            }
        }
        let uses_a = idx.iter().any(|&i| i < 16);
        let uses_b = idx.iter().any(|&i| i >= 16);
        // Sources: x (indices 0..16) and y (16..32); single-source shuffles
        // use x only.
        let (x, y, two) = if a == b || !uses_b {
            self.consume(b);
            (a, a, false)
        } else if !uses_a {
            self.consume(a);
            for i in idx.iter_mut() {
                *i -= 16;
            }
            (b, b, false)
        } else {
            (a, b, true)
        };
        // A shuffle splat of a single-use, nontrapping vector load needs
        // only the selected lane. fusable also excludes volatile loads
        // and prevents moving a load across an intervening memory effect.
        // `ld1r` has no offset form: fold only a lane at the address itself
        // in a plain register, so it replaces both the `ldr q` and the
        // `dup`. Any other lane or address needs an `add` first, which
        // saves nothing and puts address arithmetic ahead of the load.
        let first = idx[0] as usize;
        if !two
            && let Some(d) = self.fusable(x, inst)
            && let InstData::Load { ty: Type::V128, addr, offset, flags } = *self.f.inst(d)
            && flags.contains(MemFlags::NOTRAP)
            && offset as i64 + first as i64 == 0
            && self.plain_address(addr)
            && let Some(lg) = (0..4u8).find(|&lg| {
                let es = 1usize << lg;
                first.is_multiple_of(es) && idx.iter().enumerate().all(|(i, &k)| k as usize == first + i % es)
            })
        {
            self.fuse(d);
            let rn = self.reg(addr);
            self.emit(MInst::VecLd1r { size: lg, rd, rn });
            return;
        }
        let rx = self.reg(x);
        let ry = if two { self.reg(y) } else { rx };
        let x_zero = self.vconst_bits(x) == Some(0);
        let y_zero = two && self.vconst_bits(y) == Some(0);
        // Lane-level patterns, widest lanes first.
        for lg in (0..4u8).rev() {
            let es = 1usize << lg;
            let n = 16 / es;
            let nn = n as u8;
            let mut l = [0u8; 16];
            let mut ok = true;
            for j in 0..n {
                // Any combination of bytes from a known-zero operand yields a
                // zero lane (Lean 4 Wave 27 T24–T28).
                if x_zero && (0..es).all(|t| idx[j * es + t] < 16) {
                    l[j] = 0;
                    continue;
                }
                if y_zero && (0..es).all(|t| idx[j * es + t] >= 16) {
                    l[j] = nn;
                    continue;
                }
                let k = idx[j * es] as usize;
                if !k.is_multiple_of(es) || (0..es).any(|t| idx[j * es + t] as usize != k + t) {
                    ok = false;
                    break;
                }
                l[j] = (k / es) as u8;
            }
            if !ok {
                continue;
            }
            let l = &l[..n];
            let lane_eq = |k: u8, exp: u8| {
                k == exp || (x_zero && k < nn && exp < nn) || (y_zero && k >= nn && exp >= nn)
            };
            let src = |k: u8| if k < nn { rx } else { ry };
            // identity / move
            for (p, r) in [(0u8, rx), (nn, ry)] {
                if (p == 0 || two) && l.iter().enumerate().all(|(i, &k)| lane_eq(k, p + i as u8)) {
                    self.emit(MInst::VMov { rd, rn: r });
                    return;
                }
            }
            // dup lane
            if l.iter().all(|&k| lane_eq(k, l[0])) {
                self.emit(MInst::VecDupElem { size: lg, rd, rn: src(l[0]), lane: l[0] % nn, scalar: false });
                return;
            }
            // zip / uzp / trn (operands in either order; zero-operand lanes are
            // interchangeable per Lean 4 Wave 27 T24–T28, turning zero-extend
            // widening shuffles like `WIDEN_LOW_U32`/`WIDEN_HIGH_U32` into
            // single-cycle `zip1`/`zip2` instead of `tbl` + 16B literal load).
            let cands: &[(u8, u8, Reg, Reg)] = if two { &[(0, nn, rx, ry), (nn, 0, ry, rx)] } else { &[(0, 0, rx, rx)] };
            let h = nn / 2;
            for &(p, q, r1, r2) in cands {
                let pats: [(VecOp3, &dyn Fn(u8) -> u8); 6] = [
                    (VecOp3::Zip1, &|i| if i % 2 == 0 { p + i / 2 } else { q + i / 2 }),
                    (VecOp3::Zip2, &|i| if i % 2 == 0 { p + h + i / 2 } else { q + h + i / 2 }),
                    (VecOp3::Uzp1, &|i| if i < h { p + 2 * i } else { q + 2 * (i - h) }),
                    (VecOp3::Uzp2, &|i| if i < h { p + 2 * i + 1 } else { q + 2 * (i - h) + 1 }),
                    (VecOp3::Trn1, &|i| if i % 2 == 0 { p + i } else { q + i - 1 }),
                    (VecOp3::Trn2, &|i| if i % 2 == 0 { p + i + 1 } else { q + i }),
                ];
                for (op, pat) in pats {
                    if l.iter().enumerate().all(|(i, &k)| lane_eq(k, pat(i as u8))) {
                        self.emit(MInst::VecRRR { op, size: lg, rd, rn: r1, rm: r2 });
                        return;
                    }
                }
            }
            // rev16/32/64 within one source
            if !two {
                for (op, cbytes) in [(VecOp2::Rev64, 8usize), (VecOp2::Rev32, 4), (VecOp2::Rev16, 2)] {
                    if cbytes > es && l.iter().enumerate().all(|(i, &k)| k as usize == i ^ (cbytes / es - 1)) {
                        self.emit(MInst::VecRR { op, size: lg, rd, rn: rx });
                        return;
                    }
                }
            }
            // one lane differs from a source: ins
            for (p, r) in [(0u8, rx), (nn, ry)] {
                if p != 0 && !two {
                    continue;
                }
                let diff: SmallVec<[usize; 2]> = (0..n).filter(|&i| l[i] != p + i as u8).collect();
                if diff.len() == 1 {
                    let j = diff[0];
                    self.emit(MInst::VecInsElem { size: lg, rd, rn: r, rm: src(l[j]), dst: j as u8, src: l[j] % nn });
                    return;
                }
            }
        }
        // ext: a byte rotation of x:y (or y:x, or x:x).
        for s in 1..16u8 {
            if two {
                if idx.iter().enumerate().all(|(i, &k)| k == s + i as u8) {
                    self.emit(MInst::VecExt { rd, rn: rx, rm: ry, imm: s });
                    return;
                }
                if idx.iter().enumerate().all(|(i, &k)| k == (16 + s + i as u8) % 32) {
                    self.emit(MInst::VecExt { rd, rn: ry, rm: rx, imm: s });
                    return;
                }
            } else if idx.iter().enumerate().all(|(i, &k)| k == (s + i as u8) % 16) {
                self.emit(MInst::VecExt { rd, rn: rx, rm: rx, imm: s });
                return;
            }
        }
        // Reverse all lanes in a single register without loading a TBL mask.
        // In hot loops with a preheader, keep the existing hoisted mask plus
        // one TBL per iteration. Half swaps (64-bit lanes) already use EXT.
        if !two && self.c.block_hoist.get(self.cur_block as usize).copied().unwrap_or(NONE) == NONE {
            for lg in 0..3u8 {
                let es = 1usize << lg;
                if idx.iter().enumerate().all(|(i, &k)| k as usize == (i ^ (16 - es))) {
                    let half = self.new_vreg(RegClass::Vector);
                    self.emit(MInst::VecRR { op: VecOp2::Rev64, size: lg, rd: half, rn: rx });
                    self.emit(MInst::VecExt { rd, rn: half, rm: half, imm: 8 });
                    return;
                }
            }
        }
        // tbl: out-of-range indices give zero, so a zero second (or first)
        // operand needs only one table register.
        let bytes = |v: &[u8; 16]| v.iter().enumerate().fold(0u128, |acc, (i, &k)| acc | (k as u128) << (8 * i));
        if !two {
            let t = self.vec_const_reg(bytes(&idx));
            self.emit(MInst::VecRRR { op: VecOp3::Tbl, size: 0, rd, rn: rx, rm: t });
            return;
        }
        if self.vconst_bits(y) == Some(0) || self.vconst_bits(x) == Some(0) {
            let (r, base) = if self.vconst_bits(y) == Some(0) { (rx, 0u8) } else { (ry, 16u8) };
            let mut ix = [0xffu8; 16];
            for (i, &k) in idx.iter().enumerate() {
                if k >= base && k < base + 16 {
                    ix[i] = k - base;
                }
            }
            let t = self.vec_const_reg(bytes(&ix));
            self.emit(MInst::VecRRR { op: VecOp3::Tbl, size: 0, rd, rn: r, rm: t });
            return;
        }
        let ib: [u8; 16] = std::array::from_fn(|i| idx[i].wrapping_sub(16));
        let ia = self.vec_const_reg(bytes(&idx));
        let ibr = self.vec_const_reg(bytes(&ib));
        self.emit(MInst::VecTbl2 { rd, a: rx, b: ry, ia, ib: ibr });
    }

    // ------------------------------------------------------- reductions

    fn lower_vreduce(&mut self, op: BinaryOp, shape: VecShape, arg: Value, res: Value) -> R<()> {
        use BinaryOp::*;
        let rd = self.vreg(res);
        let size = esize(shape);
        let rn = if matches!(op, Fmin | Fmax) { self.quiet_vec(arg, shape) } else { self.reg(arg) };
        let to_gpr = |me: &mut Self, rop: VecRedOp| {
            let t = me.new_vreg(RegClass::Float);
            me.emit(MInst::VecReduce { op: rop, size, rd: t, rn });
            let sz = if size == 3 { FSize::D } else { FSize::S };
            me.emit(MInst::MovFromFpu { sz, rd, rn: t });
        };
        match (op, shape) {
            (Iadd, VecShape::I64x2) => to_gpr(self, VecRedOp::Addp),
            (Iadd, _) => to_gpr(self, VecRedOp::Addv),
            (Smin | Smax | Umin | Umax, VecShape::I64x2) => {
                let (lo, hi) = (self.new_int(), self.new_int());
                self.emit(MInst::MovFromFpu { sz: FSize::D, rd: lo, rn });
                self.emit(MInst::VecGetHi { rd: hi, rn });
                self.emit(MInst::AluRRR { op: AluOp::Subs, sz: Size::X, rd: zr(), rn: lo, rm: hi });
                let cond = match op {
                    Smin => Cond::Le,
                    Smax => Cond::Ge,
                    Umin => Cond::Ls,
                    _ => Cond::Hs,
                };
                self.emit(MInst::CSel { op: CselOp::Csel, sz: Size::X, cond, rd, rn: lo, rm: hi });
            }
            (Smin, _) => to_gpr(self, VecRedOp::Sminv),
            (Smax, _) => to_gpr(self, VecRedOp::Smaxv),
            (Umin, _) => to_gpr(self, VecRedOp::Uminv),
            (Umax, _) => to_gpr(self, VecRedOp::Umaxv),
            (Fadd, VecShape::F64x2) => self.emit(MInst::VecReduce { op: VecRedOp::Faddp, size: 3, rd, rn }),
            (Fmin, VecShape::F64x2) => self.emit(MInst::VecReduce { op: VecRedOp::Fminnmp, size: 3, rd, rn }),
            (Fmax, VecShape::F64x2) => self.emit(MInst::VecReduce { op: VecRedOp::Fmaxnmp, size: 3, rd, rn }),
            (Fmin, VecShape::F32x4) => self.emit(MInst::VecReduce { op: VecRedOp::Fminnmv, size: 2, rd, rn }),
            (Fmax, VecShape::F32x4) => self.emit(MInst::VecReduce { op: VecRedOp::Fmaxnmv, size: 2, rd, rn }),
            (Fadd, VecShape::F32x4) => {
                // Strictly in lane order: ((l0 + l1) + l2) + l3.
                let s01 = self.new_vreg(RegClass::Float);
                self.emit(MInst::VecReduce { op: VecRedOp::Faddp, size: 2, rd: s01, rn });
                let l2 = self.new_vreg(RegClass::Float);
                self.emit(MInst::VecDupElem { size: 2, rd: l2, rn, lane: 2, scalar: true });
                let s012 = self.new_vreg(RegClass::Float);
                self.emit(MInst::FpuRRR { op: FpuOp2::Add, sz: FSize::S, rd: s012, rn: s01, rm: l2 });
                let l3 = self.new_vreg(RegClass::Float);
                self.emit(MInst::VecDupElem { size: 2, rd: l3, rn, lane: 3, scalar: true });
                self.emit(MInst::FpuRRR { op: FpuOp2::Add, sz: FSize::S, rd, rn: s012, rm: l3 });
            }
            _ => return unsupported(format!("vreduce_{}.{shape}", op.name())),
        }
        Ok(())
    }
}
