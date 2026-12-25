//! Instruction encoders (pure functions of hardware register numbers and
//! immediates) and immediate-encodability helpers.

use crate::inst::*;

// ------------------------------------------------------------ immediates

/// `add/sub` immediate: 12 bits, optionally shifted left by 12.
#[inline]
pub fn imm12(v: u64) -> Option<(u16, bool)> {
    if v < 0x1000 {
        Some((v as u16, false))
    } else if v & 0xfff == 0 && v >> 12 < 0x1000 {
        Some(((v >> 12) as u16, true))
    } else {
        None
    }
}

#[inline]
fn is_shifted_mask(v: u64) -> bool {
    v != 0 && ((v | (v - 1)).wrapping_add(1) & (v | (v - 1))) == 0
}

/// Logical (bitmask) immediate encoding `N:immr:imms` for a register of
/// `reg_bits` (32 or 64). `imm` must fit in `reg_bits`.
pub fn logical_imm(imm: u64, reg_bits: u32) -> Option<u16> {
    let imm = if reg_bits == 32 { imm & 0xffff_ffff } else { imm };
    if imm == 0 || imm == u64::MAX || (reg_bits == 32 && imm == 0xffff_ffff) {
        return None;
    }
    let mut size = reg_bits;
    loop {
        size /= 2;
        let mask = (1u64 << size) - 1;
        if (imm & mask) != ((imm >> size) & mask) {
            size *= 2;
            break;
        }
        if size <= 2 {
            break;
        }
    }
    let mask = u64::MAX >> (64 - size);
    let mut imm = imm & mask;
    let (i, cto);
    if is_shifted_mask(imm) {
        i = imm.trailing_zeros();
        cto = (imm >> i).trailing_ones();
    } else {
        imm |= !mask;
        if !is_shifted_mask(!imm) {
            return None;
        }
        let clo = imm.leading_ones();
        i = 64 - clo;
        cto = clo + imm.trailing_ones() - (64 - size);
    }
    let immr = (size - i) & (size - 1);
    let mut nimms = (!(size - 1)) << 1;
    nimms |= cto - 1;
    let n = ((nimms >> 6) & 1) ^ 1;
    Some(((n << 12) | (immr << 6) | (nimms & 0x3f)) as u16)
}

/// Expand the N:immr:imms field of a logical immediate.
pub(crate) fn decode_logical_imm(bits: u16, sz: Size) -> Option<u64> {
    let n = u32::from(bits >> 12);
    let s = u32::from(bits & 63);
    let len = (n << 6) | (!s & 63);
    if len < 2 { return None; }
    let width = 1 << len.ilog2();
    let ones = (s & (width - 1)) + 1;
    if width > sz.bits() || ones == width { return None; }
    let r = u32::from(bits >> 6) & (width - 1);
    let element = ((1u64 << ones) - 1).rotate_right(r);
    let mask = u64::MAX >> (64 - width);
    let rotated = (element | (element >> (64 - width))) & mask;
    Some((0..sz.bits()).step_by(width as usize).fold(0, |v, j| v | (rotated << j)))
}

/// The 8-bit `fmov` immediate for `bits` (raw IEEE), if representable.
pub fn fp_imm8(bits: u64, sz: FSize) -> Option<u8> {
    match sz {
        FSize::H => None,
        FSize::D => {
            if bits & 0xffff_ffff_ffff != 0 {
                return None;
            }
            let a = (bits >> 63) & 1;
            let b = (bits >> 62) & 1;
            let rep = (bits >> 54) & 0xff;
            let cdefgh = (bits >> 48) & 0x3f;
            let want = if b == 1 { 0 } else { 0xff };
            if rep != want {
                return None;
            }
            Some(((a << 7) | ((1 - b) << 6) | cdefgh) as u8)
        }
        FSize::S => {
            let bits = bits & 0xffff_ffff;
            if bits & 0x7ffff != 0 {
                return None;
            }
            let a = (bits >> 31) & 1;
            let b = (bits >> 30) & 1;
            let rep = (bits >> 25) & 0x1f;
            let cdefgh = (bits >> 19) & 0x3f;
            let want = if b == 1 { 0 } else { 0x1f };
            if rep != want {
                return None;
            }
            Some(((a << 7) | ((1 - b) << 6) | cdefgh) as u8)
        }
    }
}

/// Instructions needed by [`materialize_const`].
pub fn const_cost(value: u64, sz: Size) -> u32 {
    let mut n = 0;
    materialize_const(0, value, sz, |_| n += 1);
    n
}

/// Emits the shortest movz/movn/movk (or orr #imm) sequence for `value`.
pub fn materialize_const(rd: u32, value: u64, sz: Size, mut emit: impl FnMut(u32)) {
    // The common small constants need no search over halfwords.
    if value <= 0xffff {
        emit(enc_movwide(2, sz, rd, value as u32, 0));
        return;
    }
    let (value, halves) = match sz {
        Size::W => (value & 0xffff_ffff, 2u32),
        Size::X => (value, 4u32),
    };
    let hw = |i: u32| ((value >> (16 * i)) & 0xffff) as u32;
    let zeros = (0..halves).filter(|&i| hw(i) == 0).count() as u32;
    let ones = (0..halves).filter(|&i| hw(i) == 0xffff).count() as u32;
    let use_movn = ones > zeros;
    let fill = if use_movn { 0xffff } else { 0 };
    let needed = halves - zeros.max(ones);
    if needed > 1
        && let Some(bits) = logical_imm(value, sz.bits())
    {
        emit(enc_logic_imm(AluOp::Orr, sz, rd, 31, bits));
        return;
    }
    // A W write clears the high half of X. If the X form would take two
    // moves, try a single W instruction for a zero-extended word.
    if needed == 2 && sz == Size::X && value <= u32::MAX as u64 {
        for i in 0..2 {
            if hw(1 - i) == 0xffff {
                emit(enc_movwide(0, Size::W, rd, !hw(i) & 0xffff, i));
                return;
            }
        }
        if let Some(bits) = logical_imm(value, 32) {
            emit(enc_logic_imm(AluOp::Orr, Size::W, rd, 31, bits));
            return;
        }
    }
    if needed == 0 {
        emit(enc_movwide(if use_movn { 0 } else { 2 }, sz, rd, 0, 0));
        return;
    }
    if needed >= 3 && sz == Size::X {
        // Two instructions instead of three or four (SWAR masks such as
        // 0xfefefefefefefeff):
        // a bitmask immediate that differs in one 16-bit piece, then `movk`;
        for i in 0..4 {
            for j in 0..4 {
                let cand = (value & !(0xffffu64 << (16 * i))) | ((hw(j) as u64) << (16 * i));
                if j != i
                    && let Some(bits) = logical_imm(cand, 64)
                {
                    emit(enc_logic_imm(AluOp::Orr, sz, rd, 31, bits));
                    emit(enc_movwide(3, sz, rd, hw(i), i));
                    return;
                }
            }
        }
        // or the same byte eight times, as the `orr` of two bitmask
        // immediates (0x5c.. = 0x1c.. | 0x40..).
        let b = value & 0xff;
        let rep = |x: u64| x * 0x0101_0101_0101_0101;
        if value == rep(b) {
            let mut sub = b;
            while sub != 0 {
                // `sub` runs over the non-empty subsets of the bits of b.
                if sub != b
                    && let (Some(l1), Some(l2)) = (logical_imm(rep(sub), 64), logical_imm(rep(b & !sub), 64))
                {
                    emit(enc_logic_imm(AluOp::Orr, sz, rd, 31, l1));
                    emit(enc_logic_imm(AluOp::Orr, sz, rd, rd, l2));
                    return;
                }
                sub = (sub - 1) & b;
            }
        }
    }
    let mut first = true;
    for i in 0..halves {
        let h = hw(i);
        if h == fill {
            continue;
        }
        if first {
            if use_movn {
                emit(enc_movwide(0, sz, rd, (!h) & 0xffff, i));
            } else {
                emit(enc_movwide(2, sz, rd, h, i));
            }
            first = false;
        } else {
            emit(enc_movwide(3, sz, rd, h, i));
        }
    }
}

// ------------------------------------------------------------- encoders

#[inline]
pub fn enc_movwide(opc: u32, sz: Size, rd: u32, imm16: u32, hw: u32) -> u32 {
    // opc: 0 = movn, 2 = movz, 3 = movk
    (sz.sf() << 31) | (opc << 29) | 0x1280_0000 | (hw << 21) | (imm16 << 5) | rd
}

fn alu_base(op: AluOp) -> (u32, u32) {
    // (opc:S bits for add/sub family at 30..29, or logical opc/N)
    match op {
        AluOp::Add => (0b00, 0),
        AluOp::Adds => (0b01, 0),
        AluOp::Sub => (0b10, 0),
        AluOp::Subs => (0b11, 0),
        AluOp::And => (0b00, 0),
        AluOp::Bic => (0b00, 1),
        AluOp::Orr => (0b01, 0),
        AluOp::Orn => (0b01, 1),
        AluOp::Eor => (0b10, 0),
        AluOp::Eon => (0b10, 1),
        AluOp::Ands => (0b11, 0),
        AluOp::Bics => (0b11, 1),
        _ => unreachable!("{op:?}"),
    }
}

#[inline]
fn is_addsub(op: AluOp) -> bool {
    matches!(op, AluOp::Add | AluOp::Sub | AluOp::Adds | AluOp::Subs)
}

pub fn enc_alu_rrr(op: AluOp, sz: Size, rd: u32, rn: u32, rm: u32) -> u32 {
    let sf = sz.sf() << 31;
    let dp2 = |opcode: u32| sf | 0x1AC0_0000 | (rm << 16) | (opcode << 10) | (rn << 5) | rd;
    match op {
        AluOp::Udiv => dp2(0b000010),
        AluOp::Sdiv => dp2(0b000011),
        AluOp::Lslv => dp2(0b001000),
        AluOp::Lsrv => dp2(0b001001),
        AluOp::Asrv => dp2(0b001010),
        AluOp::Rorv => dp2(0b001011),
        AluOp::Smulh => 0x9B40_7C00 | (rm << 16) | (rn << 5) | rd,
        AluOp::Umulh => 0x9BC0_7C00 | (rm << 16) | (rn << 5) | rd,
        // crc32{b,h,w,x} / crc32c{b,h,w,x}: sf is set for the x forms only.
        AluOp::Crc32b => 0x1AC0_4000 | (rm << 16) | (rn << 5) | rd,
        AluOp::Crc32h => 0x1AC0_4400 | (rm << 16) | (rn << 5) | rd,
        AluOp::Crc32w => 0x1AC0_4800 | (rm << 16) | (rn << 5) | rd,
        AluOp::Crc32x => 0x9AC0_4C00 | (rm << 16) | (rn << 5) | rd,
        AluOp::Crc32cb => 0x1AC0_5000 | (rm << 16) | (rn << 5) | rd,
        AluOp::Crc32ch => 0x1AC0_5400 | (rm << 16) | (rn << 5) | rd,
        AluOp::Crc32cw => 0x1AC0_5800 | (rm << 16) | (rn << 5) | rd,
        AluOp::Crc32cx => 0x9AC0_5C00 | (rm << 16) | (rn << 5) | rd,
        AluOp::Adc => sf | 0x1A00_0000 | (rm << 16) | (rn << 5) | rd,
        AluOp::Sbc => sf | 0x5A00_0000 | (rm << 16) | (rn << 5) | rd,
        _ => enc_alu_rrr_shift(op, sz, rd, rn, rm, ShiftOp::Lsl, 0),
    }
}

pub fn enc_alu_rrr_shift(op: AluOp, sz: Size, rd: u32, rn: u32, rm: u32, shift: ShiftOp, amt: u8) -> u32 {
    let (opc, n) = alu_base(op);
    let sf = sz.sf() << 31;
    let base = if is_addsub(op) { 0x0B00_0000 } else { 0x0A00_0000 };
    sf | (opc << 29) | base | ((shift as u32) << 22) | (n << 21) | (rm << 16) | ((amt as u32) << 10) | (rn << 5) | rd
}

pub fn enc_alu_rrr_ext(op: AluOp, sz: Size, rd: u32, rn: u32, rm: u32, ext: ExtOp, amt: u8) -> u32 {
    let (opc, _) = alu_base(op);
    debug_assert!(is_addsub(op));
    (sz.sf() << 31) | (opc << 29) | 0x0B20_0000 | (rm << 16) | ((ext as u32) << 13) | ((amt as u32) << 10) | (rn << 5) | rd
}

pub fn enc_alu_imm12(op: AluOp, sz: Size, rd: u32, rn: u32, imm: u16, lsl12: bool) -> u32 {
    let (opc, _) = alu_base(op);
    debug_assert!(is_addsub(op));
    (sz.sf() << 31) | (opc << 29) | 0x1100_0000 | ((lsl12 as u32) << 22) | ((imm as u32) << 10) | (rn << 5) | rd
}

pub fn enc_logic_imm(op: AluOp, sz: Size, rd: u32, rn: u32, bits: u16) -> u32 {
    let (opc, n) = alu_base(op);
    debug_assert!(n == 0 && !is_addsub(op));
    (sz.sf() << 31) | (opc << 29) | 0x1200_0000 | ((bits as u32) << 10) | (rn << 5) | rd
}

pub fn enc_alu3(op: Alu3Op, sz: Size, rd: u32, rn: u32, rm: u32, ra: u32) -> u32 {
    let base = match op {
        Alu3Op::Madd => 0x1B00_0000 | (sz.sf() << 31),
        Alu3Op::Msub => 0x1B00_8000 | (sz.sf() << 31),
        Alu3Op::Smaddl => 0x9B20_0000,
        Alu3Op::Umaddl => 0x9BA0_0000,
        Alu3Op::Smsubl => 0x9B20_8000,
        Alu3Op::Umsubl => 0x9BA0_8000,
    };
    base | (rm << 16) | (ra << 10) | (rn << 5) | rd
}

pub fn enc_bit(op: BitOp, sz: Size, rd: u32, rn: u32) -> u32 {
    let opcode = match (op, sz) {
        (BitOp::Rbit, _) => 0,
        (BitOp::Rev16, _) => 1,
        (BitOp::Rev32, _) => 2,
        (BitOp::Rev, Size::W) => 2,
        (BitOp::Rev, Size::X) => 3,
        (BitOp::Clz, _) => 4,
        (BitOp::Cls, _) => 5,
    };
    (sz.sf() << 31) | 0x5AC0_0000 | (opcode << 10) | (rn << 5) | rd
}

pub fn enc_bfm(signed: bool, sz: Size, rd: u32, rn: u32, immr: u8, imms: u8) -> u32 {
    let opc = if signed { 0 } else { 2 };
    (sz.sf() << 31) | (opc << 29) | 0x1300_0000 | (sz.sf() << 22) | ((immr as u32) << 16) | ((imms as u32) << 10) | (rn << 5) | rd
}

pub fn enc_bfm_insert(sz: Size, rd: u32, rn: u32, immr: u8, imms: u8) -> u32 {
    (sz.sf() << 31) | (1 << 29) | 0x1300_0000 | (sz.sf() << 22) | ((immr as u32) << 16) | ((imms as u32) << 10) | (rn << 5) | rd
}

pub fn enc_extr(sz: Size, rd: u32, rn: u32, rm: u32, lsb: u8) -> u32 {
    (sz.sf() << 31) | 0x1380_0000 | (sz.sf() << 22) | (rm << 16) | ((lsb as u32) << 10) | (rn << 5) | rd
}

pub fn enc_csel(op: CselOp, sz: Size, cond: Cond, rd: u32, rn: u32, rm: u32) -> u32 {
    let (o, o2) = match op {
        CselOp::Csel => (0, 0),
        CselOp::Csinc => (0, 1),
        CselOp::Csinv => (1, 0),
        CselOp::Csneg => (1, 1),
    };
    (sz.sf() << 31) | (o << 30) | 0x1A80_0000 | (rm << 16) | ((cond as u32) << 12) | (o2 << 10) | (rn << 5) | rd
}

pub fn enc_ccmp(sz: Size, rn: u32, rm: u32, nzcv: u8, cond: Cond) -> u32 {
    (sz.sf() << 31) | 0x7A40_0000 | (rm << 16) | ((cond as u32) << 12) | (rn << 5) | nzcv as u32
}

pub fn enc_ccmp_imm(sz: Size, rn: u32, imm: u8, nzcv: u8, cond: Cond) -> u32 {
    debug_assert!(imm < 32);
    (sz.sf() << 31) | 0x7A40_0800 | ((imm as u32) << 16) | ((cond as u32) << 12) | (rn << 5) | nzcv as u32
}

pub fn enc_ccmn_imm(sz: Size, rn: u32, imm: u8, nzcv: u8, cond: Cond) -> u32 {
    debug_assert!(imm < 32);
    (sz.sf() << 31) | 0x3A40_0800 | ((imm as u32) << 16) | ((cond as u32) << 12) | (rn << 5) | nzcv as u32
}

/// Load/store opcode bits for the unsigned-offset form (`size:V:opc` at
/// 31..22 including the fixed 111x01 pattern).
pub fn ldst_base_load(op: LoadOp) -> u32 {
    match op {
        LoadOp::U8 => 0x3940_0000,
        LoadOp::S8X => 0x3980_0000,
        LoadOp::S8W => 0x39C0_0000,
        LoadOp::U16 => 0x7940_0000,
        LoadOp::S16X => 0x7980_0000,
        LoadOp::S16W => 0x79C0_0000,
        LoadOp::U32 => 0xB940_0000,
        LoadOp::S32 => 0xB980_0000,
        LoadOp::X64 => 0xF940_0000,
        LoadOp::F16 => 0x7D40_0000,
        LoadOp::F32 => 0xBD40_0000,
        LoadOp::F64 => 0xFD40_0000,
        LoadOp::Q128 => 0x3DC0_0000,
    }
}
pub fn ldst_base_store(op: StoreOp) -> u32 {
    match op {
        StoreOp::B8 => 0x3900_0000,
        StoreOp::H16 => 0x7900_0000,
        StoreOp::W32 => 0xB900_0000,
        StoreOp::X64 => 0xF900_0000,
        StoreOp::F16 => 0x7D00_0000,
        StoreOp::F32 => 0xBD00_0000,
        StoreOp::F64 => 0xFD00_0000,
        StoreOp::Q128 => 0x3D80_0000,
    }
}

/// `[rn, #imm12 * size]`
#[inline]
pub fn enc_ldst_uimm(base: u32, rt: u32, rn: u32, imm12: u32) -> u32 {
    base | (imm12 << 10) | (rn << 5) | rt
}
/// `[rn, #simm9]` (ldur/stur)
#[inline]
pub fn enc_ldst_simm9(base: u32, rt: u32, rn: u32, simm9: i32) -> u32 {
    (base & !0x0100_0000) | (((simm9 as u32) & 0x1ff) << 12) | (rn << 5) | rt
}
/// `[rn, rm, {lsl|uxtw|sxtw|sxtx} {#s}]`; option: 2 = uxtw, 3 = lsl, 6 = sxtw, 7 = sxtx
#[inline]
pub fn enc_ldst_reg(base: u32, rt: u32, rn: u32, rm: u32, option: u32, s: bool) -> u32 {
    (base & !0x0100_0000) | 0x0020_0800 | (rm << 16) | (option << 13) | ((s as u32) << 12) | (rn << 5) | rt
}

/// ldp/stp, 64-bit GPR or D registers. `mode`: 1 = post-index, 2 = signed offset, 3 = pre-index.
pub fn enc_ldp_stp(load: bool, fp: bool, mode: u32, rt: u32, rt2: u32, rn: u32, off: i32) -> u32 {
    enc_pair(load, fp, 3, mode, rt, rt2, rn, off)
}

/// Pair transfer of W/S, X/D or Q registers with a signed scaled offset.
#[allow(clippy::too_many_arguments)]
pub fn enc_pair(load: bool, fp: bool, log2: u32, mode: u32, rt: u32, rt2: u32, rn: u32, off: i32) -> u32 {
    let opc = match (log2, fp) {
        (2, _) => 0,
        (3, true) => 1,
        (3, false) | (4, true) => 2,
        _ => unreachable!("invalid pair width"),
    };
    let imm7 = (off >> log2) as u32 & 0x7f;
    (opc << 30) | (0b101 << 27) | ((fp as u32) << 26) | (mode << 23) | ((load as u32) << 22) | (imm7 << 15) | (rt2 << 10) | (rn << 5) | rt
}

/// ldp/stp of w registers (signed offset; a load zero-extends both).
pub fn enc_ldp_stp_w(load: bool, rt: u32, rt2: u32, rn: u32, off: i32) -> u32 {
    enc_ldp_stp_32(load, false, rt, rt2, rn, off)
}

/// ldp/stp of two 32-bit integer (w) or floating-point (s) registers.
pub fn enc_ldp_stp_32(load: bool, fp: bool, rt: u32, rt2: u32, rn: u32, off: i32) -> u32 {
    enc_pair(load, fp, 2, 2, rt, rt2, rn, off)
}

/// ldp/stp of q registers (signed offset), used by inline memcpy.
pub fn enc_ldp_stp_q(load: bool, rt: u32, rt2: u32, rn: u32, off: i32) -> u32 {
    enc_pair(load, true, 4, 2, rt, rt2, rn, off)
}

pub fn enc_fpu_rr(op: FpuOp1, sz: FSize, rd: u32, rn: u32) -> u32 {
    let opcode = match op {
        FpuOp1::Abs => 0b000001,
        FpuOp1::Neg => 0b000010,
        FpuOp1::Sqrt => 0b000011,
        FpuOp1::CvtTo(to) => 0b000100 | to.ftype(),
        FpuOp1::Cvt => match sz {
            FSize::H => 0b000100,
            FSize::S => 0b000101, // to double
            FSize::D => 0b000100, // to single
        },
        FpuOp1::RintN => 0b001000,
        FpuOp1::RintP => 0b001001,
        FpuOp1::RintM => 0b001010,
        FpuOp1::RintZ => 0b001011,
        FpuOp1::RintA => 0b001100,
    };
    0x1E20_4000 | (sz.ftype() << 22) | (opcode << 15) | (rn << 5) | rd
}

pub fn enc_fmov_rr(rd: u32, rn: u32) -> u32 {
    0x1E60_4000 | (rn << 5) | rd
}

/// Crypto extension instructions; two-operand forms ignore `rm`, and only
/// `eor3`/`bcax` use `ra`.
pub fn enc_crypto(op: CryptoOp, rd: u32, rn: u32, rm: u32, ra: u32) -> u32 {
    let sha512 = |opc: u32| 0xCE60_8000 | (rm << 16) | (opc << 10) | (rn << 5) | rd;
    let three = |opc: u32| 0x5E00_0000 | (rm << 16) | (opc << 12) | (rn << 5) | rd;
    let two = |base: u32| base | (rn << 5) | rd;
    match op {
        CryptoOp::Sha1c => three(0),
        CryptoOp::Sha1p => three(1),
        CryptoOp::Sha1m => three(2),
        CryptoOp::Sha1su0 => three(3),
        CryptoOp::Sha256h => three(4),
        CryptoOp::Sha256h2 => three(5),
        CryptoOp::Sha256su1 => three(6),
        CryptoOp::Sha1h => two(0x5E28_0800),
        CryptoOp::Sha1su1 => two(0x5E28_1800),
        CryptoOp::Sha256su0 => two(0x5E28_2800),
        CryptoOp::Aese => two(0x4E28_4800),
        CryptoOp::Aesd => two(0x4E28_5800),
        CryptoOp::Aesmc => two(0x4E28_6800),
        CryptoOp::Aesimc => two(0x4E28_7800),
        CryptoOp::Pmull64 => 0x0EE0_E000 | (rm << 16) | (rn << 5) | rd,
        CryptoOp::Pmull2 => 0x4EE0_E000 | (rm << 16) | (rn << 5) | rd,
        CryptoOp::Sha512h => sha512(0),
        CryptoOp::Sha512h2 => sha512(1),
        CryptoOp::Sha512su1 => sha512(2),
        CryptoOp::Rax1 => sha512(3),
        CryptoOp::Sha512su0 => two(0xCEC0_8000),
        CryptoOp::Eor3 => 0xCE00_0000 | (rm << 16) | (ra << 10) | (rn << 5) | rd,
        CryptoOp::Bcax => 0xCE20_0000 | (rm << 16) | (ra << 10) | (rn << 5) | rd,
        CryptoOp::Xar(imm6) => {
            debug_assert!(imm6 < 64);
            0xCE80_0000 | (rm << 16) | ((u32::from(imm6) & 0x3F) << 10) | (rn << 5) | rd
        }
    }
}

/// mov vd.16b, vn.16b (orr vd.16b, vn.16b, vn.16b)
pub fn enc_vmov16b(rd: u32, rn: u32) -> u32 {
    0x4EA0_1C00 | (rn << 16) | (rn << 5) | rd
}

/// mov xd, vn.d[1] (umov)
pub fn enc_umov_d1(rd: u32, rn: u32) -> u32 {
    0x4E18_3C00 | (rn << 5) | rd
}

/// mov vd.d[1], xn (ins, general register)
pub fn enc_ins_d1(rd: u32, rn: u32) -> u32 {
    0x4E18_1C00 | (rn << 5) | rd
}

pub fn enc_fpu_rrr(op: FpuOp2, sz: FSize, rd: u32, rn: u32, rm: u32) -> u32 {
    let opcode = match op {
        FpuOp2::Mul => 0,
        FpuOp2::Div => 1,
        FpuOp2::Add => 2,
        FpuOp2::Sub => 3,
        FpuOp2::Max => 4,
        FpuOp2::Min => 5,
        FpuOp2::MaxNm => 6,
        FpuOp2::MinNm => 7,
    };
    0x1E20_0800 | (sz.ftype() << 22) | (rm << 16) | (opcode << 12) | (rn << 5) | rd
}

pub fn enc_fcmp(sz: FSize, rn: u32, rm: u32) -> u32 {
    0x1E20_2000 | (sz.ftype() << 22) | (rm << 16) | (rn << 5)
}

pub fn enc_fccmp(sz: FSize, rn: u32, rm: u32, nzcv: u8, cond: Cond) -> u32 {
    debug_assert!(nzcv < 16);
    0x1E20_0400 | (sz.ftype() << 22) | (rm << 16) | ((cond as u32) << 12) | (rn << 5) | nzcv as u32
}

pub fn enc_fcsel(sz: FSize, cond: Cond, rd: u32, rn: u32, rm: u32) -> u32 {
    0x1E20_0C00 | (sz.ftype() << 22) | (rm << 16) | ((cond as u32) << 12) | (rn << 5) | rd
}

pub fn enc_fmov_imm(sz: FSize, rd: u32, imm8: u8) -> u32 {
    0x1E20_1000 | (sz.ftype() << 22) | ((imm8 as u32) << 13) | rd
}

/// movi vd.2d, #0 (128-bit zero idiom; clears the full Q register including d)
pub fn enc_movi_zero(rd: u32) -> u32 {
    0x6F00_E400 | rd
}

/// fmov h/s <- w, or d <- x
pub fn enc_mov_to_fpu(sz: FSize, rd: u32, rn: u32) -> u32 {
    match sz {
        FSize::H => 0x1EE7_0000 | (rn << 5) | rd,
        FSize::S => 0x1E27_0000 | (rn << 5) | rd,
        FSize::D => 0x9E67_0000 | (rn << 5) | rd,
    }
}
/// fmov w <- h/s, or x <- d
pub fn enc_mov_from_fpu(sz: FSize, rd: u32, rn: u32) -> u32 {
    match sz {
        FSize::H => 0x1EE6_0000 | (rn << 5) | rd,
        FSize::S => 0x1E26_0000 | (rn << 5) | rd,
        FSize::D => 0x9E66_0000 | (rn << 5) | rd,
    }
}

pub fn enc_int_to_fpu(signed: bool, isz: Size, fsz: FSize, rd: u32, rn: u32) -> u32 {
    let base = if signed { 0x1E22_0000 } else { 0x1E23_0000 };
    base | (isz.sf() << 31) | (fsz.ftype() << 22) | (rn << 5) | rd
}

pub fn enc_fpu_to_int(signed: bool, isz: Size, fsz: FSize, rd: u32, rn: u32) -> u32 {
    let base = if signed { 0x1E38_0000 } else { 0x1E39_0000 };
    base | (isz.sf() << 31) | (fsz.ftype() << 22) | (rn << 5) | rd
}

pub fn enc_cnt8b(rd: u32, rn: u32) -> u32 {
    0x0E20_5800 | (rn << 5) | rd
}
pub fn enc_addv8b(rd: u32, rn: u32) -> u32 {
    0x0E31_B800 | (rn << 5) | rd
}
/// bsl vd.8b, vn.8b, vm.8b
pub fn enc_bsl8b(rd: u32, rn: u32, rm: u32) -> u32 {
    0x2E60_1C00 | (rm << 16) | (rn << 5) | rd
}

pub fn enc_lse(op: AtomicOp, size: u8, ord: Ordering, rs: u32, rt: u32, rn: u32) -> u32 {
    let (o3, opc) = match op {
        AtomicOp::Add => (0, 0),
        AtomicOp::Clr => (0, 1),
        AtomicOp::Eor => (0, 2),
        AtomicOp::Set => (0, 3),
        AtomicOp::Smax => (0, 4),
        AtomicOp::Smin => (0, 5),
        AtomicOp::Umax => (0, 6),
        AtomicOp::Umin => (0, 7),
        AtomicOp::Swp => (1, 0),
    };
    0x3820_0000
        | ((size as u32) << 30)
        | ((ord.acquire as u32) << 23)
        | ((ord.release as u32) << 22)
        | (rs << 16)
        | (o3 << 15)
        | (opc << 12)
        | (rn << 5)
        | rt
}

pub fn enc_cas(size: u8, ord: Ordering, rs: u32, rt: u32, rn: u32) -> u32 {
    0x08A0_7C00 | ((size as u32) << 30) | ((ord.acquire as u32) << 22) | (rs << 16) | ((ord.release as u32) << 15) | (rn << 5) | rt
}

/// ldxr / ldaxr rt, [rn]
pub fn enc_ldxr(size: u8, acquire: bool, rt: u32, rn: u32) -> u32 {
    0x085F_7C00 | ((size as u32) << 30) | ((acquire as u32) << 15) | (rn << 5) | rt
}
/// stxr / stlxr ws, rt, [rn] (`ws` = 0 when the store succeeded; it must
/// differ from `rt` and `rn`)
pub fn enc_stxr(size: u8, release: bool, rs: u32, rt: u32, rn: u32) -> u32 {
    0x0800_7C00 | ((size as u32) << 30) | (rs << 16) | ((release as u32) << 15) | (rn << 5) | rt
}

pub fn enc_ldar(size: u8, rt: u32, rn: u32) -> u32 {
    0x08DF_FC00 | ((size as u32) << 30) | (rn << 5) | rt
}
pub fn enc_stlr(size: u8, rt: u32, rn: u32) -> u32 {
    0x089F_FC00 | ((size as u32) << 30) | (rn << 5) | rt
}

pub const DMB_ISH: u32 = 0xD503_3BBF;
pub const DMB_ISHLD: u32 = 0xD503_39BF;
pub const RET: u32 = 0xD65F_03C0;
pub const NOP: u32 = 0xD503_201F;
/// `mrs x0, tpidr_el0`; OR the destination register number into bits 4..0.
pub const MRS_TPIDR_EL0: u32 = 0xD53B_D040;

pub fn enc_brk(imm: u16) -> u32 {
    0xD420_0000 | ((imm as u32) << 5)
}
pub fn enc_b(off: i64) -> u32 {
    0x1400_0000 | (((off >> 2) as u32) & 0x03ff_ffff)
}
pub fn enc_bl(off: i64) -> u32 {
    0x9400_0000 | (((off >> 2) as u32) & 0x03ff_ffff)
}
pub fn enc_bcond(cond: Cond, off: i64) -> u32 {
    0x5400_0000 | ((((off >> 2) as u32) & 0x7ffff) << 5) | cond as u32
}
pub fn enc_cbz(nz: bool, sz: Size, rt: u32, off: i64) -> u32 {
    0x3400_0000 | (sz.sf() << 31) | ((nz as u32) << 24) | ((((off >> 2) as u32) & 0x7ffff) << 5) | rt
}
pub fn enc_tbz(nz: bool, rt: u32, bit: u8, off: i64) -> u32 {
    let b = bit as u32;
    0x3600_0000 | ((b >> 5) << 31) | ((nz as u32) << 24) | ((b & 31) << 19) | ((((off >> 2) as u32) & 0x3fff) << 5) | rt
}
pub fn enc_br(rn: u32) -> u32 {
    0xD61F_0000 | (rn << 5)
}
pub fn enc_blr(rn: u32) -> u32 {
    0xD63F_0000 | (rn << 5)
}
pub fn enc_adr(rd: u32, off: i64) -> u32 {
    let imm = off as u32;
    0x1000_0000 | ((imm & 3) << 29) | (((imm >> 2) & 0x7ffff) << 5) | rd
}
pub fn enc_adrp(rd: u32) -> u32 {
    0x9000_0000 | rd
}

/// Patches the branch offset of an already encoded branch word.
pub fn patch_branch(word: u32, off: i64) -> Option<u32> {
    if word & 0x7C00_0000 == 0x1400_0000 {
        // b / bl: imm26
        if !(-(1 << 27)..(1 << 27)).contains(&off) {
            return None;
        }
        return Some((word & 0xFC00_0000) | (((off >> 2) as u32) & 0x03ff_ffff));
    }
    if word & 0xFF00_0010 == 0x5400_0000 || word & 0x7E00_0000 == 0x3400_0000 {
        // b.cond / cbz / cbnz: imm19
        if !(-(1 << 20)..(1 << 20)).contains(&off) {
            return None;
        }
        return Some((word & 0xFF00_001F) | ((((off >> 2) as u32) & 0x7ffff) << 5));
    }
    if word & 0x7E00_0000 == 0x3600_0000 {
        // tbz / tbnz: imm14
        if !(-(1 << 15)..(1 << 15)).contains(&off) {
            return None;
        }
        return Some((word & 0xFFF8_001F) | ((((off >> 2) as u32) & 0x3fff) << 5));
    }
    if word & 0x9F00_0000 == 0x1000_0000 {
        // adr
        if !(-(1 << 20)..(1 << 20)).contains(&off) {
            return None;
        }
        let rd = word & 31;
        return Some(enc_adr(rd, off));
    }
    None
}

// ------------------------------------------------------------------ NEON
//
// All vector forms below operate on full 128-bit registers (Q = 1); `size`
// is log2 of the lane size in bytes (0 = .16b, 1 = .8h, 2 = .4s, 3 = .2d).

/// Three registers, same arrangement.
pub fn enc_vec_rrr(op: VecOp3, size: u8, rd: u32, rn: u32, rm: u32) -> u32 {
    use VecOp3::*;
    let sz = size as u32;
    let fsz = (sz == 3) as u32; // float: bit 22 = double
    // (U, bits 23:22, opcode) for the "three same" group.
    let same = |u: u32, s: u32, opc: u32| 0x4E20_0400 | (u << 29) | (s << 22) | (rm << 16) | (opc << 11) | (rn << 5) | rd;
    let perm = |opc: u32| 0x4E00_0800 | (sz << 22) | (rm << 16) | (opc << 12) | (rn << 5) | rd;
    match op {
        Add => same(0, sz, 0b10000),
        Sub => same(1, sz, 0b10000),
        Uqsub => same(1, sz, 0b00101),
        Urhadd => {
            debug_assert!(sz < 3);
            same(1, sz, 0b00010)
        },
        Uabd => same(1, sz, 0b01110),
        Sabd => same(0, sz, 0b01110),
        Mul => same(0, sz, 0b10011),
        And => same(0, 0b00, 0b00011),
        Bic => same(0, 0b01, 0b00011),
        Orr => same(0, 0b10, 0b00011),
        Orn => same(0, 0b11, 0b00011),
        Eor => same(1, 0b00, 0b00011),
        Smax => same(0, sz, 0b01100),
        Smin => same(0, sz, 0b01101),
        Umax => same(1, sz, 0b01100),
        Umin => same(1, sz, 0b01101),
        Cmgt => same(0, sz, 0b00110),
        Cmge => same(0, sz, 0b00111),
        Cmhi => same(1, sz, 0b00110),
        Cmhs => same(1, sz, 0b00111),
        Cmeq => same(1, sz, 0b10001),
        Cmtst => same(0, sz, 0b10001),
        Sshl => same(0, sz, 0b01000),
        Ushl => same(1, sz, 0b01000),
        Fadd => same(0, fsz, 0b11010),
        Faddp => same(1, fsz, 0b11010),
        Addp => same(0, sz, 0b10111),
        Smaxp => same(0, sz, 0b10100),
        Sminp => same(0, sz, 0b10101),
        Umaxp => same(1, sz, 0b10100),
        Uminp => same(1, sz, 0b10101),
        Fsub => same(0, 0b10 | fsz, 0b11010),
        Fmul => same(1, fsz, 0b11011),
        Fdiv => same(1, fsz, 0b11111),
        Fmaxnm => same(0, fsz, 0b11000),
        Fminnm => same(0, 0b10 | fsz, 0b11000),
        Fcmeq => same(0, fsz, 0b11100),
        Fcmge => same(1, fsz, 0b11100),
        Fcmgt => same(1, 0b10 | fsz, 0b11100),
        Uzp1 => perm(0b001),
        Trn1 => perm(0b010),
        Zip1 => perm(0b011),
        Uzp2 => perm(0b101),
        Trn2 => perm(0b110),
        Zip2 => perm(0b111),
        Tbl => 0x4E00_0000 | (rm << 16) | (rn << 5) | rd,
        Sqdmulh => same(0, sz, 0b10110),
        Sqrdmulh => same(1, sz, 0b10110),
    }
}

/// mla (`sub` = false) / mls vd.T, vn.T, vm.T (vd += / -= vn * vm)
pub fn enc_mla(sub: bool, size: u8, rd: u32, rn: u32, rm: u32) -> u32 {
    0x4E20_9400 | ((sub as u32) << 29) | ((size as u32) << 22) | (rm << 16) | (rn << 5) | rd
}

/// umull / smull vd, vn, vm: the lanes of `size` in the low halves of the
/// operands (`hi`: umull2 / smull2, the high halves), to twice the width.
pub fn enc_vec_mull(signed: bool, size: u8, hi: bool, rd: u32, rn: u32, rm: u32) -> u32 {
    0x0E20_C000 | ((hi as u32) << 30) | ((!signed as u32) << 29) | ((size as u32) << 22) | (rm << 16) | (rn << 5) | rd
}

/// umlal / smlal (`hi`: umlal2 / smlal2) vd, vn, vm, operand lanes of `size`.
pub fn enc_vec_mlal(signed: bool, size: u8, hi: bool, rd: u32, rn: u32, rm: u32) -> u32 {
    0x0E20_8000 | ((hi as u32) << 30) | ((!signed as u32) << 29) | ((size as u32) << 22) | (rm << 16) | (rn << 5) | rd
}

/// umlsl / smlsl (`hi`: umlsl2 / smlsl2) vd, vn, vm.
pub fn enc_vec_mlsl(signed: bool, size: u8, hi: bool, rd: u32, rn: u32, rm: u32) -> u32 {
    enc_vec_mlal(signed, size, hi, rd, rn, rm) | 0x2000
}

/// uadalp / sadalp vd, vn, operand lanes of `size`.
pub fn enc_vec_adalp(signed: bool, size: u8, rd: u32, rn: u32) -> u32 {
    0x4E20_6800 | ((!signed as u32) << 29) | ((size as u32) << 22) | (rn << 5) | rd
}

/// udot / sdot vd.4s, vn.16b, vm.16b (FEAT_DotProd).
pub fn enc_vec_dot(signed: bool, rd: u32, rn: u32, rm: u32) -> u32 {
    0x4E80_9400 | ((!signed as u32) << 29) | (rm << 16) | (rn << 5) | rd
}

/// sdot / udot / usdot (2s or 4s) and smmla / ummla / usmmla (4s).
pub fn enc_vec_dot_mmla(op: DotMmlaOp, rd: u32, rn: u32, rm: u32) -> u32 {
    op.base_encoding() | (rm << 16) | (rn << 5) | rd
}

/// tbx vd.16b, {vn.16b}, vm.16b
pub fn enc_tbx(rd: u32, rn: u32, rm: u32) -> u32 {
    0x4E00_1000 | (rm << 16) | (rn << 5) | rd
}

/// bsl (op 1) / bit (2) / bif (3): vd.16b, vn.16b, vm.16b
pub fn enc_bsl_family(kind: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    0x6E20_1C00 | (kind << 22) | (rm << 16) | (rn << 5) | rd
}

/// Two-register miscellaneous ops.
pub fn enc_vec_rr(op: VecOp2, size: u8, rd: u32, rn: u32) -> u32 {
    use VecOp2::*;
    let sz = size as u32;
    let fsz = (sz == 3) as u32;
    let misc = |u: u32, s: u32, opc: u32| 0x4E20_0800 | (u << 29) | (s << 22) | (opc << 12) | (rn << 5) | rd;
    match op {
        Rev64 => misc(0, sz, 0b00000),
        Rev16 => misc(0, sz, 0b00001),
        Rev32 => misc(1, sz, 0b00000),
        Saddlp => misc(0, sz, 0b00010),
        Uaddlp => misc(1, sz, 0b00010),
        // Q = 0: the result is a 64-bit vector.
        Xtn => misc(0, sz, 0b10010) & !(1 << 30),
        Cnt => misc(0, 0, 0b00101),
        Rbit => misc(1, 1, 0b101),
        Not => misc(1, 0, 0b00101),
        Abs => misc(0, sz, 0b01011),
        Neg => misc(1, sz, 0b01011),
        Clz => misc(1, sz, 0b00100),
        Cmgt0 => misc(0, sz, 0b01000),
        Cmeq0 => misc(0, sz, 0b01001),
        Cmlt0 => misc(0, sz, 0b01010),
        Cmge0 => misc(1, sz, 0b01000),
        Cmle0 => misc(1, sz, 0b01001),
        Fabs => misc(0, 0b10 | fsz, 0b01111),
        Fneg => misc(1, 0b10 | fsz, 0b01111),
        Fsqrt => misc(1, 0b10 | fsz, 0b11111),
        Frintn => misc(0, fsz, 0b11000),
        Frintm => misc(0, fsz, 0b11001),
        Frintp => misc(0, 0b10 | fsz, 0b11000),
        Frintz => misc(0, 0b10 | fsz, 0b11001),
        Frinta => misc(1, fsz, 0b11000),
        Scvtf => misc(0, fsz, 0b11101),
        Ucvtf => misc(1, fsz, 0b11101),
        Fcvtzs => misc(0, 0b10 | fsz, 0b11011),
        Fcvtzu => misc(1, 0b10 | fsz, 0b11011),
        Fcmgt0 => misc(0, 0b10 | fsz, 0b01100),
        Fcmeq0 => misc(0, 0b10 | fsz, 0b01101),
        Fcmlt0 => misc(0, 0b10 | fsz, 0b01110),
        Fcmge0 => misc(1, 0b10 | fsz, 0b01100),
        Fcmle0 => misc(1, 0b10 | fsz, 0b01101),
    }
}

/// Across-lanes reductions and scalar pairwise ops.
pub fn enc_vec_reduce(op: VecRedOp, size: u8, rd: u32, rn: u32) -> u32 {
    use VecRedOp::*;
    let sz = size as u32;
    let fsz = (sz == 3) as u32;
    let across = |u: u32, s: u32, opc: u32| 0x4E30_0800 | (u << 29) | (s << 22) | (opc << 12) | (rn << 5) | rd;
    let pair = |u: u32, s: u32, opc: u32| 0x5E30_0800 | (u << 29) | (s << 22) | (opc << 12) | (rn << 5) | rd;
    match op {
        Addv => across(0, sz, 0b11011),
        Smaxv => across(0, sz, 0b01010),
        Sminv => across(0, sz, 0b11010),
        Umaxv => across(1, sz, 0b01010),
        Uminv => across(1, sz, 0b11010),
        Fmaxnmv => across(1, 0b00, 0b01100),
        Fminnmv => across(1, 0b10, 0b01100),
        Addp => pair(0, 0b11, 0b11011),
        Faddp => pair(1, fsz, 0b01101),
        Fmaxnmp => pair(1, fsz, 0b01100),
        Fminnmp => pair(1, 0b10 | fsz, 0b01100),
    }
}

/// shl / ushr / sshr by an immediate (`amt` < lane bits for shl, 1..=lane
/// bits for the right shifts).
pub fn enc_vec_shift_imm(op: VecShiftOp, size: u8, rd: u32, rn: u32, amt: u8) -> u32 {
    let esize = 8u32 << size;
    if op == VecShiftOp::Rshrn {
        debug_assert!(size < 3 && (1..=esize).contains(&u32::from(amt)));
        let immhb = 2 * esize - u32::from(amt);
        return 0x0F00_8C00 | (immhb << 16) | (rn << 5) | rd;
    }
    let (u, opc, immhb) = match op {
        VecShiftOp::Rshrn => unreachable!(),
        VecShiftOp::Shl => (0, 0b01010, esize + amt as u32),
        VecShiftOp::Ushr => (1, 0b00000, 2 * esize - amt as u32),
        VecShiftOp::Sshr => (0, 0b00000, 2 * esize - amt as u32),
    };
    0x4F00_0400 | (u << 29) | (immhb << 16) | (opc << 11) | (rn << 5) | rd
}

/// usra / ssra vd.T, vn.T, #amt: vd += vn >> amt.
pub fn enc_vec_shift_acc(signed: bool, size: u8, rd: u32, rn: u32, amt: u8) -> u32 {
    let esize = 8u32 << size;
    let immhb = 2 * esize - amt as u32;
    0x4F00_0400 | ((!signed as u32) << 29) | (immhb << 16) | (0b00010 << 11) | (rn << 5) | rd
}

/// ext vd.16b, vn.16b, vm.16b, #imm
pub fn enc_vec_ext(rd: u32, rn: u32, rm: u32, imm: u8) -> u32 {
    0x6E00_0000 | (rm << 16) | ((imm as u32 & 15) << 11) | (rn << 5) | rd
}

#[inline]
fn imm5(size: u8, lane: u8) -> u32 {
    ((lane as u32) << (size + 1)) | (1 << size)
}

/// dup vd.T, wn/xn
pub fn enc_dup_gpr(size: u8, rd: u32, rn: u32) -> u32 {
    0x4E00_0C00 | (imm5(size, 0) << 16) | (rn << 5) | rd
}

/// fmul.4s/.2d vd, vn, vm.s/d[lane] (or the scalar form)
pub fn enc_fmul_elem(size: u8, rd: u32, rn: u32, rm: u32, lane: u8, scalar: bool) -> u32 {
    let base = if scalar { 0x5F80_9000 } else { 0x4F80_9000 };
    let d = size == 3;
    let lane = lane as u32;
    debug_assert!(matches!(size, 2 | 3) && lane < if d { 2 } else { 4 });
    let hl = if d { (lane & 1) << 11 } else { ((lane & 2) << 10) | ((lane & 1) << 21) };
    base | ((d as u32) << 22) | hl | (rm << 16) | (rn << 5) | rd
}

/// mul vd.4s, vn.4s, vm.s[lane]
pub fn enc_mul_elem_s(rd: u32, rn: u32, rm: u32, lane: u8) -> u32 {
    debug_assert!(lane < 4);
    0x4F80_8000 | ((lane as u32 & 1) << 21) | ((lane as u32 & 2) << 10) | (rm << 16) | (rn << 5) | rd
}

/// dup vd.T, vn.T[lane] (`scalar`: dup b/h/s/d, vn.T[lane])
pub fn enc_dup_elem(size: u8, rd: u32, rn: u32, lane: u8, scalar: bool) -> u32 {
    let base = if scalar { 0x5E00_0400 } else { 0x4E00_0400 };
    base | (imm5(size, lane) << 16) | (rn << 5) | rd
}

/// umov wd, vn.T[lane] (xd for 64-bit lanes)
pub fn enc_umov(size: u8, rd: u32, rn: u32, lane: u8) -> u32 {
    let q = if size == 3 { 1 << 30 } else { 0 };
    0x0E00_3C00 | q | (imm5(size, lane) << 16) | (rn << 5) | rd
}

/// ins vd.T[lane], wn/xn
pub fn enc_ins_gpr(size: u8, rd: u32, rn: u32, lane: u8) -> u32 {
    0x4E00_1C00 | (imm5(size, lane) << 16) | (rn << 5) | rd
}

/// ins vd.T[dst], vn.T[src]
pub fn enc_ins_elem(size: u8, rd: u32, rn: u32, dst: u8, src: u8) -> u32 {
    0x6E00_0400 | (imm5(size, dst) << 16) | (((src as u32) << size) << 11) | (rn << 5) | rd
}

/// ld1r {vt.T}, [xn]
pub fn enc_ld1r(size: u8, rt: u32, rn: u32) -> u32 {
    0x4D40_C000 | ((size as u32) << 10) | (rn << 5) | rt
}

/// ldr qt, <pc + off> (literal; `off` is a multiple of 4 within +-1 MiB)
pub fn enc_ldr_q_literal(rt: u32, off: i64) -> u32 {
    enc_ldr_fp_literal(4, rt, off)
}

/// ldr st / dt / qt (`log2` = 2, 3, 4), <pc + off> (literal)
pub fn enc_ldr_fp_literal(log2: u32, rt: u32, off: i64) -> u32 {
    let opc = log2 - 2;
    0x1C00_0000 | (opc << 30) | ((((off >> 2) as u32) & 0x7ffff) << 5) | rt
}

/// ldr wt / xt, <pc + off> (literal).
pub fn enc_ldr_int_literal(sz: Size, rt: u32, off: i64) -> u32 {
    let base = if sz == Size::X { 0x5800_0000 } else { 0x1800_0000 };
    base | (((off / 4) as u32 & 0x7ffff) << 5) | rt
}

/// Patches an LDR literal or a word-aligned ADR to a literal. Both encode
/// displacement bits 20..2 in the same field (ADR's low bits stay zero).
pub fn patch_literal(word: u32, off: i64) -> Option<u32> {
    if off % 4 != 0 || !(-(1 << 20)..(1 << 20)).contains(&off) {
        return None;
    }
    Some((word & !(0x7ffff << 5)) | ((((off >> 2) as u32) & 0x7ffff) << 5))
}

/// A NEON modified immediate (`movi`/`mvni`/`fmov` vector) producing the
/// 128-bit constant `bits`: `(op, cmode, imm8)`.
pub fn vec_modimm(bits: u128) -> Option<(u8, u8, u8)> {
    let x = bits as u64;
    if (bits >> 64) as u64 != x {
        return None;
    }
    let bytes = x.to_le_bytes();
    // 64-bit: every byte 0x00 or 0xff (covers zero and all ones).
    if bytes.iter().all(|&b| b == 0 || b == 0xff) {
        let imm = bytes.iter().enumerate().fold(0u8, |a, (i, &b)| a | (((b == 0xff) as u8) << i));
        return Some((1, 0b1110, imm));
    }
    // 8-bit splat.
    if bytes.iter().all(|&b| b == bytes[0]) {
        return Some((0, 0b1110, bytes[0]));
    }
    let w = x as u32;
    if (x >> 32) as u32 == w {
        // 32-bit lanes: one nonzero byte, shifted (movi) or inverted (mvni).
        for (op, v) in [(0u8, w), (1, !w)] {
            for k in 0..4 {
                if v & !(0xff << (8 * k)) == 0 {
                    return Some((op, (2 * k) as u8, (v >> (8 * k)) as u8));
                }
            }
            // Shifting ones (MSL #8 / #16).
            if v & 0xffff_00ff == 0xff {
                return Some((op, 0b1100, (v >> 8) as u8));
            }
            if v & 0xff00_ffff == 0xffff {
                return Some((op, 0b1101, (v >> 16) as u8));
            }
        }
        if let Some(i8) = fp_imm8(w as u64, FSize::S) {
            return Some((0, 0b1111, i8));
        }
    }
    let h = x as u16;
    if (0..4).all(|k| (x >> (16 * k)) as u16 == h) {
        for (op, v) in [(0u8, h), (1, !h)] {
            for k in 0..2 {
                if v & !(0xff << (8 * k)) == 0 {
                    return Some((op, 0b1000 | (2 * k) as u8, (v >> (8 * k)) as u8));
                }
            }
        }
    }
    if let Some(i8) = fp_imm8(x, FSize::D) {
        return Some((1, 0b1111, i8));
    }
    None
}

/// MOVI / MVNI / ORR / BIC / FMOV (vector, immediate) with Q = 1.
pub fn enc_vec_modimm(rd: u32, op: u8, cmode: u8, imm8: u8) -> u32 {
    let (abc, defgh) = ((imm8 >> 5) as u32, (imm8 & 31) as u32);
    0x4F00_0400 | ((op as u32) << 29) | (abc << 16) | ((cmode as u32) << 12) | (defgh << 5) | rd
}

/// ORR/BIC accept only a byte at a byte-aligned position in a repeated
/// halfword or word. `bits` is the mask to set (ORR) or clear (BIC).
pub fn vec_logic_imm(bits: u128) -> Option<(u8, u8)> {
    if bits == 0 {
        return None;
    }
    for (width, mode) in [(32, 0), (16, 8)] {
        let lane_mask = (1u128 << width) - 1;
        let lane = bits & lane_mask;
        if bits == lane * (u128::MAX / lane_mask) {
            let shift = lane.trailing_zeros() & !7;
            if let Ok(imm) = u8::try_from(lane >> shift) {
                return Some((mode | (shift / 4) as u8 | 1, imm));
            }
        }
    }
    None
}

#[cfg(test)]
mod half_tests {
    use super::*;
    #[test]
    fn i32_multiply_by_element_encodings() {
        assert_eq!(enc_mul_elem_s(0, 1, 2, 0), 0x4f82_8020);
        assert_eq!(enc_mul_elem_s(0, 1, 2, 1), 0x4fa2_8020);
        assert_eq!(enc_mul_elem_s(0, 1, 2, 2), 0x4f82_8820);
        assert_eq!(enc_mul_elem_s(0, 1, 2, 3), 0x4fa2_8820);
    }

    #[test]
    fn scalar_half_encodings() {
        assert_eq!(enc_fpu_rrr(FpuOp2::Add, FSize::H, 0, 1, 2), 0x1ee22820);
        assert_eq!(enc_fpu_rr(FpuOp1::CvtTo(FSize::H), FSize::D, 0, 1), 0x1e63c020);
        assert_eq!(enc_fpu_rr(FpuOp1::CvtTo(FSize::D), FSize::H, 0, 1), 0x1ee2c020);
        assert_eq!(enc_mov_to_fpu(FSize::H, 0, 1), 0x1ee70020);
        assert_eq!(ldst_base_load(LoadOp::F16), 0x7d400000);
        assert_eq!(ldst_base_store(StoreOp::F16), 0x7d000000);
        assert_eq!(LoadOp::F16.log2(), 1);
    }
}
