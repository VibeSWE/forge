//! Constant folding of every pure operation, exactly per the IR semantics
//! (wrapping arithmetic, shift amounts modulo the width, saturating
//! float->int conversions, i8 0/1 flags). Values are bit patterns in `u128`
//! (integers zero-extended, floats as raw bits). Operations with undefined
//! behaviour (division by zero, `MIN / -1`) are not folded.

use forge_ir::*;

use crate::util::{mask, sext};

fn smin_of(ty: Type) -> i128 {
    if ty.bits() == 128 { i128::MIN } else { -(1i128 << (ty.bits() - 1)) }
}
fn smax_of(ty: Type) -> i128 {
    if ty.bits() == 128 { i128::MAX } else { (1i128 << (ty.bits() - 1)) - 1 }
}

fn f32b(b: u128) -> f32 {
    f32::from_bits(b as u32)
}
fn f64b(b: u128) -> f64 {
    f64::from_bits(b as u64)
}

/// True if `bits` is a NaN of the float type `ty`.
fn is_nan(ty: Type, bits: u128) -> bool {
    match ty {
        Type::F32 => f32b(bits).is_nan(),
        Type::F64 => f64b(bits).is_nan(),
        _ => false,
    }
}

/// The NaN `bits` quieted: the quiet bit set, sign and payload kept.
fn quiet(ty: Type, bits: u128) -> u128 {
    match ty {
        Type::F32 => bits | 1 << 22,
        Type::F64 => bits | 1 << 51,
        _ => bits,
    }
}

fn mulhi_u128(a: u128, b: u128) -> u128 {
    let (al, ah) = (a & u64::MAX as u128, a >> 64);
    let (bl, bh) = (b & u64::MAX as u128, b >> 64);
    let ll = al * bl;
    let lh = al * bh;
    let hl = ah * bl;
    let hh = ah * bh;
    let carry = ((ll >> 64) + (lh & u64::MAX as u128) + (hl & u64::MAX as u128)) >> 64;
    hh + (lh >> 64) + (hl >> 64) + carry
}

pub fn unary(op: UnaryOp, from: Type, to: Type, x: u128) -> Option<u128> {
    if from == Type::F16 || to == Type::F16 { return None; }
    use UnaryOp::*;
    let w = from.bits();
    let x = if from.is_int() { mask(from, x) } else { x };
    // The NaN of an invalid operation is the target's (see `binary`).
    if op == Sqrt {
        let (nan_in, nan_out) = if from == Type::F32 {
            (f32b(x).is_nan(), f32b(x).sqrt().is_nan())
        } else {
            (f64b(x).is_nan(), f64b(x).sqrt().is_nan())
        };
        if nan_out && !nan_in {
            return None;
        }
    }
    // A rounding operation returns a NaN operand quieted on both targets
    // (`roundss`/`roundsd`, `frintm/p/z/n/a`). The host library may keep the
    // signaling encoding, and which lowering it gets is not stable even
    // between two crates of one binary, so quiet it here (the interpreter
    // does the same) rather than fold a NaN no target would produce.
    let rounds = matches!(op, Sqrt | Floor | Ceil | FTrunc | Nearest | Round);
    let x = if rounds && is_nan(from, x) { quiet(from, x) } else { x };
    let fl = |r32: fn(f32) -> f32, r64: fn(f64) -> f64| -> u128 {
        if from == Type::F32 { r32(f32b(x)).to_bits() as u128 } else { r64(f64b(x)).to_bits() as u128 }
    };
    Some(match op {
        Ineg => mask(to, x.wrapping_neg()),
        Bnot => mask(to, !x),
        Clz => (x.leading_zeros() - (128 - w)) as u128,
        Ctz => {
            if x == 0 {
                w as u128
            } else {
                x.trailing_zeros() as u128
            }
        }
        Popcnt => x.count_ones() as u128,
        Bswap => x.swap_bytes() >> (128 - w),
        Bitrev => x.reverse_bits() >> (128 - w),
        Sext => mask(to, sext(from, x) as u128),
        Uext => x,
        Trunc => mask(to, x),
        NonNull => x,
        Fneg => fl(|a| -a, |a| -a),
        Fabs => fl(f32::abs, f64::abs),
        Sqrt => fl(f32::sqrt, f64::sqrt),
        Floor => fl(f32::floor, f64::floor),
        Ceil => fl(f32::ceil, f64::ceil),
        FTrunc => fl(f32::trunc, f64::trunc),
        Nearest => fl(f32::round_ties_even, f64::round_ties_even),
        Round => fl(f32::round, f64::round),
        SToF => {
            let s = sext(from, x);
            if to == Type::F32 { (s as f32).to_bits() as u128 } else { (s as f64).to_bits() as u128 }
        }
        UToF => {
            if to == Type::F32 {
                (x as f32).to_bits() as u128
            } else {
                (x as f64).to_bits() as u128
            }
        }
        FToSSat | FToUSat => {
            let v = if from == Type::F32 { f32b(x) as f64 } else { f64b(x) };
            let signed = op == FToSSat;
            match (to, signed) {
                (Type::I8, true) => v as i8 as u8 as u128,
                (Type::I16, true) => v as i16 as u16 as u128,
                (Type::I32, true) => v as i32 as u32 as u128,
                (Type::I64, true) => v as i64 as u64 as u128,
                (Type::I128, true) => v as i128 as u128,
                (Type::I8, false) => v as u8 as u128,
                (Type::I16, false) => v as u16 as u128,
                (Type::I32, false) => v as u32 as u128,
                (Type::I64, false) => v as u64 as u128,
                (_, false) => v as u128,
                _ => return None,
            }
        }
        FPromote => (f32b(x) as f64).to_bits() as u128,
        FDemote => (f64b(x) as f32).to_bits() as u128,
        Bitcast => {
            if to.is_float() {
                x
            } else {
                mask(to, x)
            }
        }
    })
}

/// Folds a binary op; `None` for undefined behaviour.
pub fn binary(op: BinaryOp, ty: Type, a: u128, b: u128) -> Option<u128> {
    if ty == Type::F16 { return None; }
    use BinaryOp::*;
    let w = ty.bits();
    if matches!(op, Fmin | Fmax) {
        return Some(float_minmax_bits(ty, a, b, op == Fmax));
    }
    if op.is_float() {
        // A NaN an arithmetic operation makes is the target's, not the
        // host's: an invalid operation (`0/0`, `inf - inf`) gives the
        // default NaN with the sign clear on AArch64 and set on x86, and of
        // two different NaN operands they do not return the same one. Left
        // to run time (the sign is observable: `fcopysign`, `bitcast`).
        if matches!(op, Fadd | Fsub | Fmul | Fdiv) {
            let (nx, ny, nr) = if ty == Type::F32 {
                let (x, y) = (f32b(a), f32b(b));
                let r = match op {
                    Fadd => x + y,
                    Fsub => x - y,
                    Fmul => x * y,
                    _ => x / y,
                };
                (x.is_nan(), y.is_nan(), r.is_nan())
            } else {
                let (x, y) = (f64b(a), f64b(b));
                let r = match op {
                    Fadd => x + y,
                    Fsub => x - y,
                    Fmul => x * y,
                    _ => x / y,
                };
                (x.is_nan(), y.is_nan(), r.is_nan())
            };
            if nr && ((!nx && !ny) || (nx && ny && a != b)) {
                return None;
            }
        }
        let r = if ty == Type::F32 {
            let (x, y) = (f32b(a), f32b(b));
            (match op {
                Fadd => x + y,
                Fsub => x - y,
                Fmul => x * y,
                Fdiv => x / y,
                _ => x.copysign(y),
            })
            .to_bits() as u128
        } else {
            let (x, y) = (f64b(a), f64b(b));
            (match op {
                Fadd => x + y,
                Fsub => x - y,
                Fmul => x * y,
                Fdiv => x / y,
                _ => x.copysign(y),
            })
            .to_bits() as u128
        };
        return Some(r);
    }
    let (a, b) = (mask(ty, a), mask(ty, b));
    let (sa, sb) = (sext(ty, a), sext(ty, b));
    let amt = (b % w as u128) as u32;
    Some(match op {
        Iadd => mask(ty, a.wrapping_add(b)),
        Isub => mask(ty, a.wrapping_sub(b)),
        Imul => mask(ty, a.wrapping_mul(b)),
        Umulhi => {
            if w == 128 {
                mulhi_u128(a, b)
            } else {
                mask(ty, a.wrapping_mul(b) >> w)
            }
        }
        Smulhi => {
            if w == 128 {
                let mut h = mulhi_u128(a, b);
                if sa < 0 {
                    h = h.wrapping_sub(b);
                }
                if sb < 0 {
                    h = h.wrapping_sub(a);
                }
                h
            } else {
                mask(ty, (sa.wrapping_mul(sb) >> w) as u128)
            }
        }
        Udiv => a.checked_div(b)?,
        Urem => a.checked_rem(b)?,
        Sdiv | Srem => {
            if b == 0 || (sa == smin_of(ty) && sb == -1) {
                return None;
            }
            mask(ty, if op == Sdiv { sa / sb } else { sa % sb } as u128)
        }
        Band => a & b,
        Bor => a | b,
        Bxor => a ^ b,
        Ishl => mask(ty, a << amt),
        Ushr => a >> amt,
        Sshr => mask(ty, (sa >> amt) as u128),
        Rotl => {
            if amt == 0 {
                a
            } else {
                mask(ty, (a << amt) | (a >> (w - amt)))
            }
        }
        Rotr => {
            if amt == 0 {
                a
            } else {
                mask(ty, (a >> amt) | (a << (w - amt)))
            }
        }
        Smin => {
            if sa < sb {
                a
            } else {
                b
            }
        }
        Smax => {
            if sa > sb {
                a
            } else {
                b
            }
        }
        Umin => a.min(b),
        Umax => a.max(b),
        Sqdmulh | Sqrdmulh => {
            // `2 * sa * sb` does not fit i128 for 64-bit lanes: it is 2^127
            // when both lanes are MIN. Halve the fraction instead,
            // (2p + 2^(w-1)) >> w == (p + 2^(w-2)) >> (w-1), and saturate the
            // quotient to the lane: MIN * MIN is the one product whose
            // result leaves it.
            let p = sa * sb;
            let r = if op == Sqrdmulh { (p + (1i128 << (w - 2))) >> (w - 1) } else { p >> (w - 1) };
            mask(ty, r.clamp(smin_of(ty), smax_of(ty)) as u128)
        }
        _ => unreachable!(),
    })
}

/// `(value, overflowed)`.
pub fn overflow(op: OverflowOp, ty: Type, a: u128, b: u128) -> (u128, bool) {
    use OverflowOp::*;
    let w = ty.bits();
    let (a, b) = (mask(ty, a), mask(ty, b));
    let (sa, sb) = (sext(ty, a), sext(ty, b));
    let sfit = |v: i128| v < smin_of(ty) || v > smax_of(ty);
    if w == 128 {
        return match op {
            Uadd => a.overflowing_add(b),
            Usub => a.overflowing_sub(b),
            Umul => a.overflowing_mul(b),
            Sadd => {
                let (r, o) = sa.overflowing_add(sb);
                (r as u128, o)
            }
            Ssub => {
                let (r, o) = sa.overflowing_sub(sb);
                (r as u128, o)
            }
            Smul => {
                let (r, o) = sa.overflowing_mul(sb);
                (r as u128, o)
            }
        };
    }
    match op {
        Uadd => {
            let r = a + b;
            (mask(ty, r), r != mask(ty, r))
        }
        Usub => (mask(ty, a.wrapping_sub(b)), b > a),
        Umul => {
            let r = a * b; // a, b < 2^64
            (mask(ty, r), r != mask(ty, r))
        }
        Sadd => {
            let r = sa + sb;
            (mask(ty, r as u128), sfit(r))
        }
        Ssub => {
            let r = sa - sb;
            (mask(ty, r as u128), sfit(r))
        }
        Smul => {
            let r = sa * sb;
            (mask(ty, r as u128), sfit(r))
        }
    }
}

pub fn icmp(cc: IntCC, ty: Type, a: u128, b: u128) -> bool {
    let (a, b) = (mask(ty, a), mask(ty, b));
    let (sa, sb) = (sext(ty, a), sext(ty, b));
    match cc {
        IntCC::Eq => a == b,
        IntCC::Ne => a != b,
        IntCC::Ult => a < b,
        IntCC::Ule => a <= b,
        IntCC::Ugt => a > b,
        IntCC::Uge => a >= b,
        IntCC::Slt => sa < sb,
        IntCC::Sle => sa <= sb,
        IntCC::Sgt => sa > sb,
        IntCC::Sge => sa >= sb,
    }
}

/// Inclusive bounds for a lower and an upper integer comparison. The
/// caller checks whether the bounds are ordered, using the returned signedness.
pub(crate) fn inclusive_bounds(
    ty: Type,
    (lower, lo): (IntCC, u128),
    (upper, hi): (IntCC, u128),
) -> Option<(u128, u128, bool)> {
    use IntCC::*;
    if lower.is_signed() != upper.is_signed() && lower != Ne && upper != Ne {
        return None;
    }
    let signed = lower.is_signed() || upper.is_signed();
    let (min, max) = if signed {
        (signed_min_bits(ty), signed_max_bits(ty))
    } else {
        (0, mask(ty, u128::MAX))
    };
    // A strict comparison at an extreme can already have become `ne`.
    let lo = match lower {
        Uge | Sge => lo,
        Ugt | Sgt if lo != max => mask(ty, lo.wrapping_add(1)),
        Ne if lo == min => mask(ty, lo.wrapping_add(1)),
        _ => return None,
    };
    let hi = match upper {
        Ule | Sle => hi,
        Ult | Slt if hi != min => mask(ty, hi.wrapping_sub(1)),
        Ne if hi == max => mask(ty, hi.wrapping_sub(1)),
        _ => return None,
    };
    Some((lo, hi, signed))
}

pub fn fcmp(cc: FloatCC, ty: Type, a: u128, b: u128) -> bool {
    // Decode binary16 numerically; its raw bits are not a binary64 value.
    let half = |v: u128| {
        let b = v as u16;
        let e = (b >> 10) & 31;
        let m = (b & 1023) as f64;
        let x = if e == 31 {
            if m == 0.0 { f64::INFINITY } else { f64::NAN }
        } else if e == 0 {
            m * 2f64.powi(-24)
        } else {
            (1024.0 + m) * 2f64.powi(e as i32 - 25)
        };
        if b & 0x8000 != 0 { -x } else { x }
    };
    let (x, y) = if ty == Type::F16 {
        (half(a), half(b))
    } else if ty == Type::F32 {
        (f32b(a) as f64, f32b(b) as f64)
    } else {
        (f64b(a), f64b(b))
    };
    match cc {
        FloatCC::Eq => x == y,
        FloatCC::Ne => x != y,
        FloatCC::Lt => x < y,
        FloatCC::Le => x <= y,
        FloatCC::Gt => x > y,
        FloatCC::Ge => x >= y,
        FloatCC::Ord => !(x.is_nan() || y.is_nan()),
        FloatCC::Uno => x.is_nan() || y.is_nan(),
    }
}

/// Minimum and maximum signed values of `ty` as bit patterns.
pub fn signed_min_bits(ty: Type) -> u128 {
    mask(ty, smin_of(ty) as u128)
}
pub fn signed_max_bits(ty: Type) -> u128 {
    mask(ty, smax_of(ty) as u128)
}

// ------------------------------------------------------------------ vectors
//
// Lane-wise folding of the 128-bit vector instructions, following the
// interpreter's reference semantics (`forge_interp::eval`): a `v128` value is
// a `u128` with lane 0 in the least significant bits.

/// Lane `i` of `v` viewed as `shape` (zero-extended bits).
#[inline]
pub fn lane(shape: VecShape, v: u128, i: u32) -> u128 {
    debug_assert!(shape.bits() == 128);
    mask(shape.lane_ty(), v >> (i * shape.lane_bits()))
}

/// `v` with lane `i` replaced by `x`.
#[inline]
pub fn set_lane(shape: VecShape, v: u128, i: u32, x: u128) -> u128 {
    debug_assert!(shape.bits() == 128);
    let w = shape.lane_bits();
    let m = mask(shape.lane_ty(), u128::MAX) << (i * w);
    (v & !m) | ((x << (i * w)) & m)
}

pub fn vsplat(shape: VecShape, x: u128) -> u128 {
    debug_assert!(shape.bits() == 128);
    (0..shape.lanes()).fold(0, |v, i| set_lane(shape, v, i, x))
}

fn lanewise(shape: VecShape, mut f: impl FnMut(u32) -> Option<u128>) -> Option<u128> {
    debug_assert!(shape.bits() == 128);
    let mut v = 0;
    for i in 0..shape.lanes() {
        v = set_lane(shape, v, i, f(i)?);
    }
    Some(v)
}

/// Lane-wise unary op; for conversions `shape` is the result shape and the
/// operand has same-width lanes of the other kind.
pub fn vunary(op: UnaryOp, shape: VecShape, x: u128) -> Option<u128> {
    debug_assert!(shape.bits() == 128);
    let from = match op {
        UnaryOp::SToF | UnaryOp::UToF => shape.as_int(),
        UnaryOp::FToSSat | UnaryOp::FToUSat => shape.as_float()?,
        _ => shape,
    };
    lanewise(shape, |i| unary(op, from.lane_ty(), shape.lane_ty(), lane(from, x, i)))
}

pub fn vbinary(op: BinaryOp, shape: VecShape, a: u128, b: u128) -> Option<u128> {
    debug_assert!(shape.bits() == 128);
    if op.can_trap() {
        return None;
    }
    if op == BinaryOp::Swizzle {
        return lanewise(shape, |i| {
            let k = lane(shape, b, i);
            Some(if k < 16 { lane(shape, a, k as u32) } else { 0 })
        });
    }
    lanewise(shape, |i| binary(op, shape.lane_ty(), lane(shape, a, i), lane(shape, b, i)))
}

/// Wide (128/256/512-bit) constant folder for vector binary ops.
/// For `BinaryOp::Swizzle` on `VecShape::I8x32`, performs independent 2x16-byte
/// in-lane lookups (`k < 16 ? a[w][k] : 0`) matching AVX2 `vpshufb` lanes.
pub fn vbinary_wide(op: BinaryOp, shape: VecShape, a: [u128; 4], b: [u128; 4]) -> Option<[u128; 4]> {
    let h = shape.half();
    let words = (shape.bits() / 128) as usize;
    let mut out = [0u128; 4];
    for w in 0..words {
        out[w] = vbinary(op, h, a[w], b[w])?;
    }
    Some(out)
}

pub fn vicmp(cc: IntCC, shape: VecShape, a: u128, b: u128) -> u128 {
    debug_assert!(shape.bits() == 128);
    let t = shape.lane_ty();
    let ones = mask(t, u128::MAX);
    lanewise(shape, |i| Some(if icmp(cc, t, lane(shape, a, i), lane(shape, b, i)) { ones } else { 0 })).unwrap()
}

pub fn vfcmp(cc: FloatCC, shape: VecShape, a: u128, b: u128) -> u128 {
    debug_assert!(shape.bits() == 128);
    let t = shape.lane_ty();
    let ones = mask(t, u128::MAX);
    lanewise(shape, |i| Some(if fcmp(cc, t, lane(shape, a, i), lane(shape, b, i)) { ones } else { 0 })).unwrap()
}

#[inline]
pub fn vselect(m: u128, a: u128, b: u128) -> u128 {
    (m & a) | (!m & b)
}

pub fn shuffle(a: u128, b: u128, idx: &[u8; 16]) -> u128 {
    let mut r = 0u128;
    for (i, &k) in idx.iter().enumerate() {
        let byte = if k < 16 { (a >> (k * 8)) & 0xff } else { (b >> ((k - 16) * 8)) & 0xff };
        r |= byte << (i * 8);
    }
    r
}

/// Sequential left fold over the lanes: `op(op(l0, l1), l2) ...`.
pub fn vreduce(op: BinaryOp, shape: VecShape, v: u128) -> Option<u128> {
    debug_assert!(shape.bits() == 128);
    let t = shape.lane_ty();
    let mut acc = lane(shape, v, 0);
    for i in 1..shape.lanes() {
        acc = binary(op, t, acc, lane(shape, v, i))?;
    }
    Some(acc)
}

/// If every lane of `v` (as `shape`) holds the same bits, those bits.
pub fn splat_value(shape: VecShape, v: u128) -> Option<u128> {
    debug_assert!(shape.bits() == 128);
    let x = lane(shape, v, 0);
    (vsplat(shape, x) == v).then_some(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vector_bitrev_folds_bytes_and_matches_scalar_word_oracle() {
        let bytes = [
            0x12u8, 0x34, 0x56, 0x78, 0x9a, 0xbc, 0xde, 0xf0, 0x01, 0x80, 0x7f, 0xff, 0x00, 0x55, 0xaa, 0x37,
        ];
        let x = u128::from_le_bytes(bytes);
        let expected_bytes: [u8; 16] = std::array::from_fn(|i| bytes[i].reverse_bits());
        let want = u128::from_le_bytes(expected_bytes);
        assert_eq!(vunary(UnaryOp::Bitrev, VecShape::I8x16, x), Some(want));
        assert_eq!(vunary(UnaryOp::Bitrev, VecShape::I8x16, 0), Some(0));
        assert_eq!(vunary(UnaryOp::Bitrev, VecShape::I8x16, u128::MAX), Some(u128::MAX));
        for (i, &b) in expected_bytes.iter().enumerate() {
            assert_eq!(lane(VecShape::I8x16, want, i as u32), b as u128, "byte {i}");
        }

        let bitrev_oracle = |v: u128, bits: u32| {
            (0..bits).fold(0u128, |acc, b| (acc << 1) | ((v >> b) & 1))
        };
        for (ty, bits, values) in [
            (Type::I8, 8u32, [0u128, 1, 2, 0x80, 0x12, 0x37, 0xff]),
            (Type::I16, 16, [0, 1, 0x1234, 0x8000, 0x00ff, 0xabcd, 0xffff]),
            (Type::I32, 32, [0, 1, 0x1234_5678, 0x8000_0000, 0xdead_beef, 0xffff_ffff, 0x0000_8001]),
        ] {
            for v in values {
                assert_eq!(unary(UnaryOp::Bitrev, ty, ty, v), Some(bitrev_oracle(v, bits)), "{ty} {v:#x}");
            }
        }

        for (w, ty, shape) in [(2usize, Type::I16, VecShape::I16x8), (4, Type::I32, VecShape::I32x4)] {
            let mask = std::array::from_fn(|i| i as u8 ^ (w as u8 - 1));
            let shuffled = shuffle(x, x, &mask);
            let got = vunary(UnaryOp::Bitrev, VecShape::I8x16, shuffled).unwrap();
            for i in 0..shape.lanes() {
                assert_eq!(
                    lane(shape, got, i),
                    unary(UnaryOp::Bitrev, ty, ty, lane(shape, x, i)).unwrap(),
                    "width {w} lane {i}"
                );
            }
        }
    }

    #[test]
    fn strict_bounds_stop_at_integer_extremes() {
        use IntCC::*;
        for ty in [Type::I8, Type::I16, Type::I32, Type::I64, Type::I128] {
            let umax = mask(ty, u128::MAX);
            let (smin, smax) = (signed_min_bits(ty), signed_max_bits(ty));
            assert_eq!(inclusive_bounds(ty, (Ugt, umax), (Ule, umax)), None);
            assert_eq!(inclusive_bounds(ty, (Uge, 0), (Ult, 0)), None);
            assert_eq!(inclusive_bounds(ty, (Sgt, smax), (Sle, smax)), None);
            assert_eq!(inclusive_bounds(ty, (Sge, smin), (Slt, smin)), None);
            assert_eq!(inclusive_bounds(ty, (Sgt, umax), (Slt, 1)), Some((0, 0, true)));
            assert_eq!(inclusive_bounds(ty, (Ne, 0), (Ult, umax)), Some((1, umax - 1, false)));
            assert_eq!(inclusive_bounds(ty, (Sge, 0), (Ule, umax)), None);
        }
    }

    #[test]
    fn sqdmulh_saturates_without_wrapping_the_doubled_product() {
        // MIN * MIN is 2^126, so the doubled product is 2^127: past i128::MAX.
        let min = 1u128 << 63;
        let max = min - 1;
        assert_eq!(binary(BinaryOp::Sqdmulh, Type::I64, min, min), Some(max));
        assert_eq!(binary(BinaryOp::Sqrdmulh, Type::I64, min, min), Some(max));
        // MIN * (MIN + 1) stays just below the maximum.
        assert_eq!(binary(BinaryOp::Sqdmulh, Type::I64, min, min + 1), Some(max));
        assert_eq!(binary(BinaryOp::Sqrdmulh, Type::I64, min, min + 1), Some(max));
        // The narrow lanes keep their results.
        let i32_min = 1u128 << 31;
        assert_eq!(binary(BinaryOp::Sqdmulh, Type::I32, i32_min, i32_min), Some((1u128 << 31) - 1));
    }

    #[test]
    fn half_constants_are_not_double_bits() {
        assert_eq!(unary(UnaryOp::Fneg, Type::F16, Type::F16, 0x3c00), None);
        assert_eq!(binary(BinaryOp::Fadd, Type::F16, 0x3c00, 0x3c00), None);
        assert!(fcmp(FloatCC::Lt, Type::F16, 0xbc00, 0));
        assert!(fcmp(FloatCC::Eq, Type::F16, 0x8000, 0));
        assert!(fcmp(FloatCC::Uno, Type::F16, 0x7c01, 0));
    }

    #[test]
    fn swizzle_i8x32_const_fold_in_lane() {
        let lo_tbl = u128::from_le_bytes(std::array::from_fn(|i| 0x10u8 + i as u8));
        let hi_tbl = u128::from_le_bytes(std::array::from_fn(|i| 0xA0u8 + i as u8));
        let lo_idx = u128::from_le_bytes([0, 15, 16, 127, 128, 255, 3, 7, 1, 2, 4, 5, 6, 8, 9, 10]);
        let hi_idx = u128::from_le_bytes([15, 0, 17, 128, 5, 200, 14, 16, 0, 1, 2, 3, 4, 5, 6, 7]);
        let res = vbinary_wide(BinaryOp::Swizzle, VecShape::I8x32, [lo_tbl, hi_tbl, 0, 0], [lo_idx, hi_idx, 0, 0]).unwrap();
        let lo_out = res[0].to_le_bytes();
        let hi_out = res[1].to_le_bytes();
        assert_eq!(lo_out[0], 0x10);
        assert_eq!(lo_out[1], 0x1F);
        assert_eq!(lo_out[2], 0); // idx 16 -> 0
        assert_eq!(lo_out[3], 0); // idx 127 -> 0
        assert_eq!(lo_out[4], 0); // idx 128 -> 0
        assert_eq!(lo_out[5], 0); // idx 255 -> 0
        assert_eq!(hi_out[0], 0xAF);
        assert_eq!(hi_out[1], 0xA0);
        assert_eq!(hi_out[2], 0); // idx 17 -> 0
        assert_eq!(hi_out[4], 0xA5);
    }
}
