//! Exact semantics of the pure Forge IR operations on raw bit patterns.
//!
//! Every value is held as a `u128` bit pattern: integers are zero-extended
//! (masked to their width), `f32` uses the low 32 bits, `f64` the low 64.
//! This module is deliberately independent of `forge-opt`'s constant folder so
//! that differential tests compare two separate implementations.

use forge_ir::*;

use crate::Trap;

#[inline]
pub fn mask(ty: Type, bits: u128) -> u128 {
    let w = ty.bits();
    if w >= 128 { bits } else { bits & ((1u128 << w) - 1) }
}

/// Sign-extends the low `ty.bits()` bits to i128.
#[inline]
pub fn sext(ty: Type, bits: u128) -> i128 {
    let s = 128 - ty.bits();
    ((bits << s) as i128) >> s
}

/// NaNs of x86 (SSE) arithmetic instead of AArch64's, for programs checked
/// against x86_64 code. The two differ in what an operation makes of NaNs:
/// * an invalid operation (`0/0`, `inf - inf`, `inf * 0`, `sqrt(-1)`)
///   gives the default NaN with the sign bit clear on AArch64 and set on
///   x86 ("real indefinite");
/// * of two NaN operands AArch64 returns a signaling one first, x86 always
///   the first operand (quieted either way).
///
/// The sign and payload of such a NaN are observable (`fcopysign`,
/// `bitcast`, vector lanes read as integers). Process-wide: a test binary
/// checks one target.
static X86_NANS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn set_x86_nans(on: bool) {
    X86_NANS.store(on, std::sync::atomic::Ordering::Relaxed);
}

#[inline]
fn x86_nans() -> bool {
    X86_NANS.load(std::sync::atomic::Ordering::Relaxed)
}

/// The result `r` of an arithmetic operation on `x` (and `y`) under the
/// x86 rules above.
#[inline]
fn x86_nan32(r: f32, x: f32, y: Option<f32>) -> f32 {
    const QUIET: u32 = 0x0040_0000;
    if !r.is_nan() {
        r
    } else if x.is_nan() {
        f32::from_bits(x.to_bits() | QUIET)
    } else if let Some(y) = y.filter(|y| y.is_nan()) {
        f32::from_bits(y.to_bits() | QUIET)
    } else {
        f32::from_bits(0xFFC0_0000)
    }
}

#[inline]
fn x86_nan16(r: f16, x: f16, y: Option<f16>) -> f16 {
    const QUIET: u16 = 0x0200;
    if !r.is_nan() {
        r
    } else if x.is_nan() {
        f16::from_bits(x.to_bits() | QUIET)
    } else if let Some(y) = y.filter(|y| y.is_nan()) {
        f16::from_bits(y.to_bits() | QUIET)
    } else {
        f16::from_bits(0xFE00)
    }
}

#[inline]
fn x86_nan64(r: f64, x: f64, y: Option<f64>) -> f64 {
    const QUIET: u64 = 0x0008_0000_0000_0000;
    if !r.is_nan() {
        r
    } else if x.is_nan() {
        f64::from_bits(x.to_bits() | QUIET)
    } else if let Some(y) = y.filter(|y| y.is_nan()) {
        f64::from_bits(y.to_bits() | QUIET)
    } else {
        f64::from_bits(0xFFF8_0000_0000_0000)
    }
}

#[inline]
fn f16_of(bits: u128) -> f16 {
    f16::from_bits(bits as u16)
}
#[inline]
fn of_f16(x: f16) -> u128 {
    x.to_bits() as u128
}
#[inline]
fn f32_of(bits: u128) -> f32 {
    f32::from_bits(bits as u32)
}
#[inline]
fn f64_of(bits: u128) -> f64 {
    f64::from_bits(bits as u64)
}

/// True if `bits` is a NaN of the float type `ty`.
fn is_nan(ty: Type, bits: u128) -> bool {
    match ty {
        Type::F16 => f16_of(bits).is_nan(),
        Type::F32 => f32_of(bits).is_nan(),
        _ => f64_of(bits).is_nan(),
    }
}

/// The NaN `bits` quieted: the quiet bit set, sign and payload kept.
fn quiet(ty: Type, bits: u128) -> u128 {
    bits | match ty {
        Type::F16 => 0x0200,
        Type::F32 => 1 << 22,
        _ => 1 << 51,
    }
}
/// A float of type `ty` as an `f64`: exact for f16 and f32.
#[inline]
fn float_as_f64(ty: Type, bits: u128) -> f64 {
    match ty {
        Type::F16 => f16_of(bits) as f64,
        Type::F32 => f32_of(bits) as f64,
        _ => f64_of(bits),
    }
}
#[inline]
fn of_f32(x: f32) -> u128 {
    x.to_bits() as u128
}
#[inline]
fn of_f64(x: f64) -> u128 {
    x.to_bits() as u128
}

fn signed_min(ty: Type) -> i128 {
    if ty.bits() >= 128 { i128::MIN } else { -(1i128 << (ty.bits() - 1)) }
}
fn signed_max(ty: Type) -> i128 {
    if ty.bits() >= 128 { i128::MAX } else { (1i128 << (ty.bits() - 1)) - 1 }
}

/// High 128 bits of the unsigned 256-bit product.
pub fn umulhi128(a: u128, b: u128) -> u128 {
    let (a0, a1) = (a as u64 as u128, a >> 64);
    let (b0, b1) = (b as u64 as u128, b >> 64);
    let p00 = a0 * b0;
    let p01 = a0 * b1;
    let p10 = a1 * b0;
    let p11 = a1 * b1;
    let mid = (p00 >> 64) + (p01 as u64 as u128) + (p10 as u64 as u128);
    p11 + (p01 >> 64) + (p10 >> 64) + (mid >> 64)
}

pub fn smulhi128(a: u128, b: u128) -> u128 {
    let mut hi = umulhi128(a, b);
    if (a as i128) < 0 {
        hi = hi.wrapping_sub(b);
    }
    if (b as i128) < 0 {
        hi = hi.wrapping_sub(a);
    }
    hi
}

pub fn unary(op: UnaryOp, from: Type, to: Type, x: u128) -> u128 {
    use UnaryOp::*;
    let w = from.bits();
    match op {
        Ineg => mask(to, 0u128.wrapping_sub(x)),
        Bnot => mask(to, !x),
        Clz => (mask(from, x).leading_zeros() - (128 - w)) as u128,
        Ctz => {
            let x = mask(from, x);
            if x == 0 { w as u128 } else { x.trailing_zeros() as u128 }
        }
        Popcnt => mask(from, x).count_ones() as u128,
        Bswap => mask(to, mask(from, x).swap_bytes() >> (128 - w)),
        Bitrev => mask(to, mask(from, x).reverse_bits() >> (128 - w)),
        Sext => mask(to, sext(from, x) as u128),
        Uext => mask(from, x),
        Trunc => mask(to, x),
        NonNull => mask(to, x),
        Fneg | Fabs | Sqrt | Floor | Ceil | FTrunc | Nearest | Round => {
            // Forge's x86 `round` is `addsd` + `roundsd`, which quiet a
            // signaling NaN. The host's `round` need not: glibc's does, the
            // Windows UCRT's does not.
            let rounds = matches!(op, Sqrt | Floor | Ceil | FTrunc | Nearest | Round);
            let quiet_x86 = x86_nans() && rounds;
            // A rounding operation returns a NaN operand quieted on every
            // target (`frintp`, `roundss`). The host's may keep the
            // signaling encoding, and which lowering it gets is not stable
            // even between two crates of one binary, so do it here.
            let x = if rounds && is_nan(from, x) { quiet(from, x) } else { x };
            if from == Type::F16 {
                let a = f16_of(x);
                let r = match op {
                    Fneg => -a,
                    Fabs => a.abs(),
                    Sqrt => a.sqrt(),
                    Floor => a.floor(),
                    Ceil => a.ceil(),
                    FTrunc => a.trunc(),
                    Nearest => a.round_ties_even(),
                    _ => a.round(),
                };
                of_f16(if quiet_x86 { x86_nan16(r, a, None) } else { r })
            } else if from == Type::F32 {
                let a = f32_of(x);
                let r = match op {
                    Fneg => -a,
                    Fabs => a.abs(),
                    Sqrt => a.sqrt(),
                    Floor => a.floor(),
                    Ceil => a.ceil(),
                    FTrunc => a.trunc(),
                    Nearest => a.round_ties_even(),
                    _ => a.round(),
                };
                of_f32(if quiet_x86 { x86_nan32(r, a, None) } else { r })
            } else {
                let a = f64_of(x);
                let r = match op {
                    Fneg => -a,
                    Fabs => a.abs(),
                    Sqrt => a.sqrt(),
                    Floor => a.floor(),
                    Ceil => a.ceil(),
                    FTrunc => a.trunc(),
                    Nearest => a.round_ties_even(),
                    _ => a.round(),
                };
                of_f64(if quiet_x86 { x86_nan64(r, a, None) } else { r })
            }
        }
        // Direct i128/u128 to f16 casts need runtime helpers missing on arm64 macOS.
        // f32 is exact for every integer up to the binary16 overflow threshold (65520)
        // in magnitude. Larger magnitudes still round to signed infinity.
        SToF => {
            let v = sext(from, x);
            match to {
                Type::F16 => of_f16(v as f32 as f16),
                Type::F32 => of_f32(v as f32),
                _ => of_f64(v as f64),
            }
        }
        UToF => {
            let v = mask(from, x);
            match to {
                Type::F16 => of_f16(v as f32 as f16),
                Type::F32 => of_f32(v as f32),
                _ => of_f64(v as f64),
            }
        }
        FToSSat => {
            let f = float_as_f64(from, x);
            // f32 -> f64 is exact, so converting through f64 gives the same result.
            let r: i128 = match to {
                Type::I8 => f as i8 as i128,
                Type::I16 => f as i16 as i128,
                Type::I32 => f as i32 as i128,
                Type::I64 => f as i64 as i128,
                _ => f as i128,
            };
            mask(to, r as u128)
        }
        FToUSat => {
            let f = float_as_f64(from, x);
            let r: u128 = match to {
                Type::I8 => f as u8 as u128,
                Type::I16 => f as u16 as u128,
                Type::I32 => f as u32 as u128,
                Type::I64 => f as u64 as u128,
                _ => f as u128,
            };
            r
        }
        // f16 -> f32 -> f64 are exact; demoting rounds once, to the target.
        FPromote | FDemote => match (from, to) {
            (Type::F16, Type::F32) => of_f32(f16_of(x) as f32),
            (Type::F16, _) => of_f64(f16_of(x) as f64),
            (Type::F32, Type::F16) => of_f16(f32_of(x) as f16),
            (Type::F32, _) => of_f64(f32_of(x) as f64),
            (_, Type::F16) => of_f16(f64_of(x) as f16),
            _ => of_f32(f64_of(x) as f32),
        },
        Bitcast => mask(to, x),
    }
}

pub fn binary(op: BinaryOp, ty: Type, a: u128, b: u128) -> Result<u128, Trap> {
    use BinaryOp::*;
    let w = ty.bits();
    let (a, b) = (mask(ty, a), mask(ty, b));
    let sa = || sext(ty, a);
    let sb = || sext(ty, b);
    Ok(match op {
        Iadd => mask(ty, a.wrapping_add(b)),
        Isub => mask(ty, a.wrapping_sub(b)),
        Imul => mask(ty, a.wrapping_mul(b)),
        Umulhi => {
            if w == 128 {
                umulhi128(a, b)
            } else {
                mask(ty, (a * b) >> w)
            }
        }
        Smulhi => {
            if w == 128 {
                smulhi128(a, b)
            } else {
                mask(ty, ((sa() * sb()) >> w) as u128)
            }
        }
        Udiv | Urem => {
            if b == 0 {
                return Err(Trap::DivByZero);
            }
            if op == Udiv { a / b } else { a % b }
        }
        Sdiv | Srem => {
            if b == 0 {
                return Err(Trap::DivByZero);
            }
            if sa() == signed_min(ty) && sb() == -1 {
                return Err(Trap::IntOverflow);
            }
            mask(ty, if op == Sdiv { sa() / sb() } else { sa() % sb() } as u128)
        }
        Band => a & b,
        Bor => a | b,
        Bxor => a ^ b,
        Ishl => mask(ty, a << (b % w as u128)),
        Ushr => a >> (b % w as u128),
        Sshr => mask(ty, (sa() >> (b % w as u128)) as u128),
        Rotl | Rotr => {
            let mut amt = (b % w as u128) as u32;
            if op == Rotr {
                amt = (w - amt) % w;
            }
            if amt == 0 { a } else { mask(ty, (a << amt) | (a >> (w - amt))) }
        }
        Smin => {
            if sa() <= sb() {
                a
            } else {
                b
            }
        }
        Smax => {
            if sa() >= sb() {
                a
            } else {
                b
            }
        }
        Umin => a.min(b),
        Umax => a.max(b),
        Sqdmulh | Sqrdmulh => {
            // Only MIN * MIN leaves the lane's range: it saturates to MAX.
            if sa() == signed_min(ty) && sb() == signed_min(ty) {
                mask(ty, !(1u128 << (w - 1)))
            } else {
                let p = sa() * sb() * 2;
                let p = if op == Sqrdmulh { p + (1i128 << (w - 1)) } else { p };
                mask(ty, (p >> w) as u128)
            }
        }
        Swizzle => unreachable!("swizzle is not lane-wise"),
        Fadd | Fsub | Fmul | Fdiv if x86_nans() => {
            if ty == Type::F16 {
                let (x, y) = (f16_of(a), f16_of(b));
                let r = match op {
                    Fadd => x + y,
                    Fsub => x - y,
                    Fmul => x * y,
                    _ => x / y,
                };
                of_f16(x86_nan16(r, x, Some(y)))
            } else if ty == Type::F32 {
                let (x, y) = (f32_of(a), f32_of(b));
                let r = match op {
                    Fadd => x + y,
                    Fsub => x - y,
                    Fmul => x * y,
                    _ => x / y,
                };
                of_f32(x86_nan32(r, x, Some(y)))
            } else {
                let (x, y) = (f64_of(a), f64_of(b));
                let r = match op {
                    Fadd => x + y,
                    Fsub => x - y,
                    Fmul => x * y,
                    _ => x / y,
                };
                of_f64(x86_nan64(r, x, Some(y)))
            }
        }
        Fmin | Fmax => float_minmax_bits(ty, a, b, op == Fmax),
        Fadd | Fsub | Fmul | Fdiv | Fcopysign => {
            if ty == Type::F16 {
                let (x, y) = (f16_of(a), f16_of(b));
                of_f16(match op {
                    Fadd => x + y,
                    Fsub => x - y,
                    Fmul => x * y,
                    Fdiv => x / y,
                    _ => x.copysign(y),
                })
            } else if ty == Type::F32 {
                let (x, y) = (f32_of(a), f32_of(b));
                of_f32(match op {
                    Fadd => x + y,
                    Fsub => x - y,
                    Fmul => x * y,
                    Fdiv => x / y,
                    _ => x.copysign(y),
                })
            } else {
                let (x, y) = (f64_of(a), f64_of(b));
                of_f64(match op {
                    Fadd => x + y,
                    Fsub => x - y,
                    Fmul => x * y,
                    Fdiv => x / y,
                    _ => x.copysign(y),
                })
            }
        }
    })
}

/// Returns `(value, overflow flag)`.
pub fn overflow(op: OverflowOp, ty: Type, a: u128, b: u128) -> (u128, bool) {
    use OverflowOp::*;
    let w = ty.bits();
    let (a, b) = (mask(ty, a), mask(ty, b));
    let (sa, sb) = (sext(ty, a), sext(ty, b));
    let in_srange = |v: i128| v >= signed_min(ty) && v <= signed_max(ty);
    match op {
        Uadd => {
            let (r, o) = a.overflowing_add(b);
            (mask(ty, r), o || (w < 128 && r > ty_mask(ty)))
        }
        Usub => (mask(ty, a.wrapping_sub(b)), a < b),
        Umul => {
            if w == 128 {
                let (r, o) = a.overflowing_mul(b);
                (r, o)
            } else {
                let r = a * b;
                (mask(ty, r), r > ty_mask(ty))
            }
        }
        Sadd => {
            if w == 128 {
                let (r, o) = (a as i128).overflowing_add(b as i128);
                (r as u128, o)
            } else {
                let r = sa + sb;
                (mask(ty, r as u128), !in_srange(r))
            }
        }
        Ssub => {
            if w == 128 {
                let (r, o) = (a as i128).overflowing_sub(b as i128);
                (r as u128, o)
            } else {
                let r = sa - sb;
                (mask(ty, r as u128), !in_srange(r))
            }
        }
        Smul => {
            if w == 128 {
                let (r, o) = (a as i128).overflowing_mul(b as i128);
                (r as u128, o)
            } else {
                let r = sa * sb;
                (mask(ty, r as u128), !in_srange(r))
            }
        }
    }
}

fn ty_mask(ty: Type) -> u128 {
    mask(ty, u128::MAX)
}

pub fn icmp(cc: IntCC, ty: Type, a: u128, b: u128) -> bool {
    let (a, b) = (mask(ty, a), mask(ty, b));
    let (sa, sb) = (sext(ty, a), sext(ty, b));
    match cc {
        IntCC::Eq => a == b,
        IntCC::Ne => a != b,
        IntCC::Slt => sa < sb,
        IntCC::Sle => sa <= sb,
        IntCC::Sgt => sa > sb,
        IntCC::Sge => sa >= sb,
        IntCC::Ult => a < b,
        IntCC::Ule => a <= b,
        IntCC::Ugt => a > b,
        IntCC::Uge => a >= b,
    }
}

pub fn fcmp(cc: FloatCC, ty: Type, a: u128, b: u128) -> bool {
    let (x, y) = (float_as_f64(ty, a), float_as_f64(ty, b));
    match cc {
        FloatCC::Eq => x == y,
        FloatCC::Ne => x != y,
        FloatCC::Lt => x < y,
        FloatCC::Le => x <= y,
        FloatCC::Gt => x > y,
        FloatCC::Ge => x >= y,
        FloatCC::Ord => !x.is_nan() && !y.is_nan(),
        FloatCC::Uno => x.is_nan() || y.is_nan(),
    }
}

pub fn atomic_rmw(op: AtomicRmwOp, ty: Type, old: u128, v: u128) -> u128 {
    use AtomicRmwOp::*;
    let (o, v) = (mask(ty, old), mask(ty, v));
    mask(
        ty,
        match op {
            Xchg => v,
            Add => o.wrapping_add(v),
            Sub => o.wrapping_sub(v),
            And => o & v,
            Nand => !(o & v),
            Or => o | v,
            Xor => o ^ v,
            Smin => {
                if sext(ty, o) <= sext(ty, v) {
                    o
                } else {
                    v
                }
            }
            Smax => {
                if sext(ty, o) >= sext(ty, v) {
                    o
                } else {
                    v
                }
            }
            Umin => o.min(v),
            Umax => o.max(v),
        },
    )
}

// ---- vectors (128-bit, 256-bit and 512-bit) ----

/// Lane `i` of 128-bit `v` viewed as `shape` (zero-extended bits).
pub fn lane(shape: VecShape, v: u128, i: u32) -> u128 {
    debug_assert!(shape.bits() == 128);
    let w = shape.lane_bits();
    (v >> (i * w)) & ty_mask(shape.lane_ty())
}

/// 128-bit `v` with lane `i` replaced by `x`.
pub fn set_lane(shape: VecShape, v: u128, i: u32, x: u128) -> u128 {
    debug_assert!(shape.bits() == 128);
    let w = shape.lane_bits();
    let m = ty_mask(shape.lane_ty()) << (i * w);
    (v & !m) | ((x << (i * w)) & m)
}

pub fn splat(shape: VecShape, x: u128) -> u128 {
    debug_assert!(shape.bits() == 128);
    (0..shape.lanes()).fold(0, |v, i| set_lane(shape, v, i, x))
}

fn lanewise(shape: VecShape, f: impl Fn(u32) -> u128) -> u128 {
    debug_assert!(shape.bits() == 128);
    (0..shape.lanes()).fold(0, |v, i| set_lane(shape, v, i, f(i)))
}

/// Lane-wise unary op; for conversions `shape` is the result shape and the
/// operand has same-width lanes of the other kind.
pub fn vunary(op: UnaryOp, shape: VecShape, x: u128) -> u128 {
    debug_assert!(shape.bits() == 128);
    let from = match op {
        UnaryOp::SToF | UnaryOp::UToF => shape.as_int(),
        UnaryOp::FToSSat | UnaryOp::FToUSat => shape.as_float().expect("ftos on a shape without float lanes"),
        _ => shape,
    };
    lanewise(shape, |i| unary(op, from.lane_ty(), shape.lane_ty(), lane(from, x, i)))
}

pub fn vbinary(op: BinaryOp, shape: VecShape, a: u128, b: u128) -> u128 {
    debug_assert!(shape.bits() == 128);
    if op == BinaryOp::Swizzle {
        return lanewise(shape, |i| {
            let k = lane(shape, b, i);
            if k < 16 { lane(shape, a, k as u32) } else { 0 }
        });
    }
    lanewise(shape, |i| {
        binary(op, shape.lane_ty(), lane(shape, a, i), lane(shape, b, i)).expect("trapping vector binary op")
    })
}

pub fn vicmp(cc: IntCC, shape: VecShape, a: u128, b: u128) -> u128 {
    debug_assert!(shape.bits() == 128);
    let t = shape.lane_ty();
    lanewise(shape, |i| if icmp(cc, t, lane(shape, a, i), lane(shape, b, i)) { ty_mask(t) } else { 0 })
}

pub fn vfcmp(cc: FloatCC, shape: VecShape, a: u128, b: u128) -> u128 {
    debug_assert!(shape.bits() == 128);
    let t = shape.lane_ty();
    lanewise(shape, |i| if fcmp(cc, t, lane(shape, a, i), lane(shape, b, i)) { ty_mask(t) } else { 0 })
}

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

/// Bit `i` = most significant bit of lane `i`.
pub fn vbitmask(shape: VecShape, v: u128) -> u128 {
    debug_assert!(shape.bits() == 128);
    let w = shape.lane_bits();
    (0..shape.lanes()).fold(0, |acc, i| acc | ((v >> (i * w + w - 1)) & 1) << i)
}

/// Sequential left fold over the lanes: `op(op(l0, l1), l2) ...`.
pub fn vreduce(op: BinaryOp, shape: VecShape, v: u128) -> u128 {
    debug_assert!(shape.bits() == 128);
    let t = shape.lane_ty();
    (1..shape.lanes()).fold(lane(shape, v, 0), |acc, i| {
        binary(op, t, acc, lane(shape, v, i)).expect("trapping vector reduction")
    })
}

// The functions below take any shape. A value is four 128-bit words, least
// significant first; a shape narrower than 512 bits uses the low words and
// leaves the others zero. Each word holds whole lanes, so every lane-wise
// operation runs word by word on the 128-bit shape of the same lane type.

/// Number of 128-bit words a value of `shape` occupies: 1, 2 or 4.
#[inline]
fn words_of(shape: VecShape) -> usize {
    (shape.bits() / 128) as usize
}

fn wordwise(shape: VecShape, f: impl Fn(VecShape, usize) -> u128) -> [u128; 4] {
    let h = shape.half();
    let mut out = [0u128; 4];
    for (w, word) in out.iter_mut().enumerate().take(words_of(shape)) {
        *word = f(h, w);
    }
    out
}

pub fn splat_wide(shape: VecShape, x: u128) -> [u128; 4] {
    let word = splat(shape.half(), x);
    wordwise(shape, |_, _| word)
}

pub fn lane_wide(shape: VecShape, v: [u128; 4], i: u32) -> u128 {
    let h = shape.half();
    lane(h, v[(i / h.lanes()) as usize], i % h.lanes())
}

pub fn set_lane_wide(shape: VecShape, mut v: [u128; 4], i: u32, x: u128) -> [u128; 4] {
    let h = shape.half();
    let w = (i / h.lanes()) as usize;
    v[w] = set_lane(h, v[w], i % h.lanes(), x);
    v
}

pub fn vunary_wide(op: UnaryOp, shape: VecShape, x: [u128; 4]) -> [u128; 4] {
    wordwise(shape, |h, w| vunary(op, h, x[w]))
}

/// Word-wise vector binary op. For `BinaryOp::Swizzle` on `VecShape::I8x32`,
/// each 128-bit word performs an independent 16-byte in-lane lookup (`k < 16 ? a[w][k] : 0`),
/// matching AVX2 `vpshufb` in-lane semantics (with `k >= 16` zero-clamping).
pub fn vbinary_wide(op: BinaryOp, shape: VecShape, a: [u128; 4], b: [u128; 4]) -> [u128; 4] {
    wordwise(shape, |h, w| vbinary(op, h, a[w], b[w]))
}

pub fn vicmp_wide(cc: IntCC, shape: VecShape, a: [u128; 4], b: [u128; 4]) -> [u128; 4] {
    wordwise(shape, |h, w| vicmp(cc, h, a[w], b[w]))
}

pub fn vfcmp_wide(cc: FloatCC, shape: VecShape, a: [u128; 4], b: [u128; 4]) -> [u128; 4] {
    wordwise(shape, |h, w| vfcmp(cc, h, a[w], b[w]))
}

pub fn vselect_wide(m: [u128; 4], a: [u128; 4], b: [u128; 4]) -> [u128; 4] {
    std::array::from_fn(|w| vselect(m[w], a[w], b[w]))
}

/// Bit `i` = most significant bit of lane `i` (up to 64 lanes).
pub fn vbitmask_wide(shape: VecShape, v: [u128; 4]) -> u128 {
    let h = shape.half();
    (0..words_of(shape)).fold(0, |acc, w| acc | (vbitmask(h, v[w]) << (w as u32 * h.lanes())))
}

/// Sequential left fold over all the lanes, lowest lane first.
pub fn vreduce_wide(op: BinaryOp, shape: VecShape, v: [u128; 4]) -> u128 {
    let t = shape.lane_ty();
    (1..shape.lanes()).fold(lane_wide(shape, v, 0), |acc, i| {
        binary(op, t, acc, lane_wide(shape, v, i)).expect("trapping vector reduction")
    })
}

/// Bits of an `iconst`/`fconst`/`vconst` instruction.
pub fn const_bits(d: &InstData) -> Option<u128> {
    match *d {
        InstData::Iconst { ty, imm } => Some(mask(ty, imm as i128 as u128)),
        InstData::Fconst { ty, bits } => Some(match ty {
            Type::F16 => bits as u16 as u128,
            Type::F32 => bits as u32 as u128,
            _ => bits as u128,
        }),
        InstData::Vconst { bits } => Some(bits[0] as u128 | (bits[1] as u128) << 64),
        _ => None,
    }
}

#[cfg(test)]
mod nan_tests {
    use super::*;

    #[test]
    fn f16_is_binary16() {
        let (one, two, half) = (0x3c00u128, 0x4000u128, 0x3800u128);
        assert_eq!(unary(UnaryOp::Fneg, Type::F16, Type::F16, one), 0xbc00);
        assert_eq!(unary(UnaryOp::Sqrt, Type::F16, Type::F16, 0x4400), two); // sqrt(4)
        assert_eq!(binary(BinaryOp::Fadd, Type::F16, one, one), Ok(two));
        assert_eq!(binary(BinaryOp::Fdiv, Type::F16, one, two), Ok(half));
        // 65504 + 32 rounds to infinity in binary16.
        assert_eq!(binary(BinaryOp::Fadd, Type::F16, 0x7bff, 0x5000), Ok(0x7c00));
        assert!(fcmp(FloatCC::Uno, Type::F16, 0x7c01, 0) && fcmp(FloatCC::Lt, Type::F16, 0xbc00, 0));
        assert!(fcmp(FloatCC::Eq, Type::F16, 0x8000, 0));
        // Conversions round once, to binary16.
        assert_eq!(unary(UnaryOp::FPromote, Type::F16, Type::F32, one), 1.0f32.to_bits() as u128);
        assert_eq!(unary(UnaryOp::FPromote, Type::F16, Type::F64, half), 0.5f64.to_bits() as u128);
        assert_eq!(unary(UnaryOp::FDemote, Type::F32, Type::F16, 1.0f32.to_bits() as u128), one);
        assert_eq!(unary(UnaryOp::FDemote, Type::F64, Type::F16, 1e9f64.to_bits() as u128), 0x7c00);
        assert_eq!(unary(UnaryOp::SToF, Type::I32, Type::F16, (-2i32) as u32 as u128), 0xc000);
        assert_eq!(unary(UnaryOp::FToSSat, Type::F16, Type::I32, 0xc500), (-5i32) as u32 as u128);
        assert_eq!(const_bits(&InstData::Fconst { ty: Type::F16, bits: 0x3c00 }), Some(one));
    }

    #[test]
    fn wide_integer_to_f16_rounding() {
        let signed = |v: i128| unary(UnaryOp::SToF, Type::I128, Type::F16, v as u128);
        let unsigned = |v| unary(UnaryOp::UToF, Type::I128, Type::F16, v);
        // Halfway between representable values: ties select the even significand.
        assert_eq!(unsigned(2049), 0x6800); // 2048
        assert_eq!(signed(-2051), 0xe802); // -2052
        assert_eq!(unsigned(65519), 0x7bff);
        assert_eq!(unsigned(65520), 0x7c00);
        assert_eq!(signed(-65519), 0xfbff);
        assert_eq!(signed(-65520), 0xfc00);
        assert_eq!(unsigned(u128::MAX), 0x7c00);
        assert_eq!(signed(i128::MIN), 0xfc00);
    }

    #[test]
    fn rounding_a_nan_operand_quiets_it() {
        use UnaryOp::*;
        // Both targets' rounding operations (`frintp`, `roundss`) return a
        // NaN operand quieted; the host library may keep the signaling
        // encoding, and which lowering it gets is not stable even between
        // two crates of one binary.
        let cases = [
            (Type::F16, 0x7c01u128, 0x7e01u128), // signaling, positive
            (Type::F16, 0xfc02, 0xfe02),         // signaling, negative
            (Type::F16, 0x7e03, 0x7e03),         // quiet: unchanged
            (Type::F32, 0x7f80_0001, 0x7fc0_0001),
            (Type::F32, 0xffa2_800c, 0xffe2_800c),
            (Type::F32, 0x7fc0_0003, 0x7fc0_0003),
            (Type::F64, 0x7ff0_0000_0000_0001, 0x7ff8_0000_0000_0001),
            (Type::F64, 0xfff0_0000_0000_0002, 0xfff8_0000_0000_0002),
            (Type::F64, 0x7ff8_0000_0000_0003, 0x7ff8_0000_0000_0003),
        ];
        for op in [Sqrt, Floor, Ceil, FTrunc, Nearest, Round] {
            for (ty, input, want) in cases {
                // Not constants the compiler could fold with its own rules.
                let got = unary(std::hint::black_box(op), ty, ty, std::hint::black_box(input));
                assert_eq!(got, want, "{op:?} {ty} {input:#x}");
            }
        }
        // The bit operations keep the encoding as it is.
        assert_eq!(unary(Fneg, Type::F32, Type::F32, 0x7f80_0001), 0xff80_0001);
        assert_eq!(unary(Fabs, Type::F32, Type::F32, 0xff80_0001), 0x7f80_0001);
    }

    #[test]
    fn x86_nans() {
        let inf = f64::INFINITY;
        // Invalid operations: the default NaN, sign set.
        assert_eq!(x86_nan64(inf / inf, inf, Some(inf)).to_bits(), 0xfff8_0000_0000_0000);
        assert_eq!(x86_nan64((-1.0f64).sqrt(), -1.0, None).to_bits(), 0xfff8_0000_0000_0000);
        assert_eq!(x86_nan32(f32::NAN, 0.0, Some(0.0)).to_bits(), 0xffc0_0000);
        // NaN operands: the first one, quieted.
        let (q, s) = (f64::from_bits(0x7ff8_0000_0000_0001), f64::from_bits(0xfff0_0000_0000_0002));
        assert_eq!(x86_nan64(q + s, q, Some(s)).to_bits(), q.to_bits());
        assert_eq!(x86_nan64(s + q, s, Some(q)).to_bits(), 0xfff8_0000_0000_0002);
        assert_eq!(x86_nan64(1.0 + s, 1.0, Some(s)).to_bits(), 0xfff8_0000_0000_0002);
        // Anything else is left alone.
        assert_eq!(x86_nan64(1.0 + 2.0, 1.0, Some(2.0)), 3.0);
        assert_eq!(x86_nan32(1.0 / 0.0, 1.0, Some(0.0)), f32::INFINITY);
    }

    #[test]
    fn swizzle_i8x32_in_lane_semantics() {
        let lo_tbl = u128::from_le_bytes(std::array::from_fn(|i| 0x20u8 + i as u8));
        let hi_tbl = u128::from_le_bytes(std::array::from_fn(|i| 0x80u8 + i as u8));
        let lo_idx = u128::from_le_bytes([0, 15, 16, 127, 128, 255, 2, 9, 0, 0, 0, 0, 0, 0, 0, 0]);
        let hi_idx = u128::from_le_bytes([15, 0, 16, 127, 128, 255, 4, 11, 0, 0, 0, 0, 0, 0, 0, 0]);
        let out = vbinary_wide(BinaryOp::Swizzle, VecShape::I8x32, [lo_tbl, hi_tbl, 0, 0], [lo_idx, hi_idx, 0, 0]);
        let lo = out[0].to_le_bytes();
        let hi = out[1].to_le_bytes();
        assert_eq!(&lo[0..8], &[0x20, 0x2F, 0, 0, 0, 0, 0x22, 0x29]);
        assert_eq!(&hi[0..8], &[0x8F, 0x80, 0, 0, 0, 0, 0x84, 0x8B]);
    }
}
