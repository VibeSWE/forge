//! Magic numbers for division by constants (Granlund & Montgomery 1994;
//! Hacker's Delight ch. 10).

/// Unsigned division of a `n`-bit value known to be `< 2^input_bits` by `d`
/// (not a power of two, `1 < d < 2^n`, `n <= 64`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum UMagic {
    /// `q = umulhi(x >> pre, m) >> post`
    Simple { pre: u32, m: u128, post: u32 },
    /// `t = umulhi(x, m); q = (((x - t) >> 1) + t) >> post`
    Add { m: u128, post: u32 },
}

fn ceil_log2(d: u128) -> u32 {
    128 - (d - 1).leading_zeros()
}

/// A reciprocal small enough for a low multiply, with no product overflow.
/// For p = 2^shift and e = m*d - p, x*m/p = x/d + x*e/(p*d).
/// Keeping max*e < p therefore cannot round up to the next quotient.
/// Use the actual bound: for x <= 70, division by 7 needs only 37/256.
pub fn low_product(d: u128, width: u32, max: u128) -> Option<(u128, u32)> {
    debug_assert!(width <= 64 && d > 1 && d < 1u128 << width && !d.is_power_of_two());
    // e >= 1, so the first possible p is strictly greater than max.
    for shift in 128 - max.leading_zeros()..width {
        let p = 1u128 << shift;
        let m = p.div_ceil(d);
        if m > i32::MAX as u128 || max * m >= 1u128 << width {
            break;
        }
        if max * (m * d - p) < p {
            return Some((m, shift));
        }
    }
    None
}

/// Finds `(m, s)` with `m < 2^n` such that `floor(x * m / 2^(n+s)) == x / d`
/// for all `x < 2^input_bits`.
fn find_simple(d: u128, n: u32, input_bits: u32) -> Option<(u128, u32)> {
    // For 2^s >= d the multiplier no longer fits n bits. This also keeps
    // n+s <= 127, including divisors in the top half of the u64 range.
    for s in 0..ceil_log2(d) {
        let p = 1u128 << (n + s);
        let m = p.div_ceil(d);
        let e = m * d - p;
        // x*e < p keeps the quotient exact even when x % d == d-1.
        let bound = 1u128 << (n + s - input_bits);
        if e > bound {
            continue;
        }
        // A bounded dividend can leave precision to spare. Round up to a
        // single nonzero halfword when the same error proof still holds.
        // AArch64 then materializes the reciprocal with one MOVZ.
        if input_bits < n && m > u16::MAX as u128 {
            let unit = 1u128 << (m.ilog2() / 16 * 16);
            let short = (m + unit - 1) & !(unit - 1);
            if short < (1u128 << n) && short * d - p <= bound {
                return Some((short, s));
            }
        }
        return Some((m, s));
    }
    None
}

/// `floor(2^exp / d)` for `d > 1`: the low 128 bits of the quotient and
/// whether it has bit 128 set (the quotient is below `2^129`).
fn pow2_div(exp: u32, d: u128) -> (u128, bool) {
    let mut q = 0u128;
    let mut hi = false;
    let mut r = 0u128;
    for i in (0..=exp).rev() {
        let carry = r >> 127 != 0;
        r = (r << 1) | (i == exp) as u128;
        if carry || r >= d {
            r = r.wrapping_sub(d);
            if i >= 128 {
                debug_assert!(i == 128, "quotient does not fit 129 bits");
                hi = true;
            } else {
                q |= 1u128 << i;
            }
        }
    }
    (q, hi)
}

pub fn unsigned(d: u128, n: u32, input_bits: u32) -> UMagic {
    debug_assert!(d > 1 && !d.is_power_of_two() && n <= 128 && input_bits <= n);
    debug_assert!(n == 128 || d < (1u128 << n));
    if n > 64 {
        // No low multiply fits 128 bits: the add form always applies.
        let l = ceil_log2(d);
        let (q, hi) = pow2_div(n + l, d);
        let m = q.wrapping_add(1);
        if !hi && m != 0 {
            return UMagic::Simple { pre: 0, m, post: l };
        }
        return UMagic::Add { m, post: l - 1 };
    }
    if let Some((m, s)) = find_simple(d, n, input_bits) {
        return UMagic::Simple { pre: 0, m, post: s };
    }
    let tz = d.trailing_zeros();
    if tz > 0
        && let Some((m, s)) = find_simple(d >> tz, n, input_bits.saturating_sub(tz))
    {
        return UMagic::Simple { pre: tz, m, post: s };
    }
    let l = ceil_log2(d);
    // ceil(2^(n+l)/d) - 2^n, without forming 2^128 for a large u64 d.
    let m = (((1u128 << l) - d) << n).div_ceil(d);
    UMagic::Add { m, post: l - 1 }
}

/// Signed magic for `n`-bit division by `d` (`|d| >= 2`, not a power of two).
/// Returns `(m, s)` with `m` an `n`-bit pattern (sign matters).
/// `q = smulhi(x, m); if d > 0 && m < 0 { q += x }; if d < 0 && m > 0 { q -= x };
///  q >>= s (arith); q += q >>> (n-1)`.
pub fn signed(d: i64, n: u32) -> (u128, u32) {
    let maskn: u128 = if n == 128 { u128::MAX } else { (1u128 << n) - 1 };
    let two_n1: u128 = 1u128 << (n - 1);
    let ad: u128 = (d as i128).unsigned_abs();
    let t: u128 = two_n1 + if d < 0 { 1 } else { 0 };
    let anc = t - 1 - t % ad;
    let mut p = n - 1;
    let mut q1 = two_n1 / anc;
    let mut r1 = two_n1 - q1 * anc;
    let mut q2 = two_n1 / ad;
    let mut r2 = two_n1 - q2 * ad;
    loop {
        p += 1;
        q1 = (2 * q1) & maskn;
        r1 = (2 * r1) & maskn;
        if r1 >= anc {
            q1 = (q1 + 1) & maskn;
            r1 = (r1 - anc) & maskn;
        }
        q2 = (2 * q2) & maskn;
        r2 = (2 * r2) & maskn;
        if r2 >= ad {
            q2 = (q2 + 1) & maskn;
            r2 = (r2 - ad) & maskn;
        }
        let delta = ad - r2;
        if !(q1 < delta || (q1 == delta && r1 == 0)) {
            break;
        }
    }
    let mut m = (q2 + 1) & maskn;
    if d < 0 {
        m = m.wrapping_neg() & maskn;
    }
    (m, p - n)
}

/// Multiplicative inverse of odd `d` modulo `2^bits` (`1 <= bits <= 128`).
pub fn mod_inv(d: u128, bits: u32) -> u128 {
    debug_assert!(d & 1 == 1 && (1..=128).contains(&bits));
    let mask = if bits == 128 { u128::MAX } else { (1u128 << bits) - 1 };
    let d = d & mask;
    // `d * ((d * 3) ^ 2) == 1 (mod 16)` for every odd `d`; 6 Newton steps reach 128+ bits.
    let mut inv = d.wrapping_mul(3) ^ 2;
    let mut i = 0;
    while i < 6 {
        inv = inv.wrapping_mul(2u128.wrapping_sub(d.wrapping_mul(inv)));
        i += 1;
    }
    inv & mask
}

/// Parameters for Granlund-Montgomery unsigned exact divisibility:
/// `x % c == 0  <=>  rotr(x * inv, shift) <=u qmax`
/// (omit `rotr` when `shift == 0`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct UDivisible {
    pub inv: u128,
    pub shift: u32,
    pub qmax: u128,
}

/// Compute Granlund-Montgomery exact-divisibility parameters for unsigned
/// `x % c == 0` on `bits`-wide integers (`c` non-zero, non-one, non-pow2).
pub fn unsigned_divisible(c: u128, bits: u32) -> Option<UDivisible> {
    if !(2..=128).contains(&bits) {
        return None;
    }
    let mask = if bits == 128 { u128::MAX } else { (1u128 << bits) - 1 };
    let c = c & mask;
    if c <= 1 || c.is_power_of_two() {
        return None;
    }
    let shift = c.trailing_zeros();
    let c_odd = c >> shift;
    let inv = mod_inv(c_odd, bits);
    let qmax = mask / c;
    Some(UDivisible { inv, shift, qmax })
}

/// Parameters for Granlund-Montgomery signed exact divisibility:
/// `x.srem(c) == 0  <=>  rotr(x * inv + addend, shift) <=u bound`
/// where `addend = (a << shift) & mask`, `bound = 2 * a`, `a = SMAX / |c|`
/// (omit `rotr` when `shift == 0`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct SDivisible {
    pub inv: u128,
    pub addend: u128,
    pub shift: u32,
    pub bound: u128,
}

/// Compute Granlund-Montgomery exact-divisibility parameters for signed
/// `x % c == 0` on `bits`-wide integers (`c ∉ {0, ±1, INT_MIN}`, `|c|` non-pow2).
pub fn signed_divisible(c: i128, bits: u32) -> Option<SDivisible> {
    if !(2..=128).contains(&bits) {
        return None;
    }
    let mask = if bits == 128 { u128::MAX } else { (1u128 << bits) - 1 };
    let smax = mask >> 1;
    let d = c.unsigned_abs();
    if d <= 1 || d > smax || d.is_power_of_two() {
        return None;
    }
    let shift = d.trailing_zeros();
    let d_odd = d >> shift;
    let inv = mod_inv(d_odd, bits);
    let a = smax / d;
    let addend = (a << shift) & mask;
    let bound = a + a;
    Some(SDivisible { inv, addend, shift, bound })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn eval_u(mg: UMagic, x: u128, n: u32) -> u128 {
        let mask = if n == 128 { u128::MAX } else { (1u128 << n) - 1 };
        let mulhi = |a: u128, b: u128| -> u128 {
            if n < 128 {
                return (a * b) >> n;
            }
            let m = u128::from(u64::MAX);
            let (a0, a1) = (a & m, a >> 64);
            let (b0, b1) = (b & m, b >> 64);
            let (p00, p01, p10, p11) = (a0 * b0, a0 * b1, a1 * b0, a1 * b1);
            let mid = (p00 >> 64) + (p01 & m) + (p10 & m);
            p11 + (p01 >> 64) + (p10 >> 64) + (mid >> 64)
        };
        match mg {
            UMagic::Simple { pre, m, post } => mulhi(x >> pre, m) >> post,
            UMagic::Add { m, post } => {
                let t = mulhi(x, m);
                ((((x - t) & mask) >> 1) + t) >> post
            }
        }
    }

    fn sx(v: u128, n: u32) -> i128 {
        let s = 128 - n;
        ((v << s) as i128) >> s
    }

    fn eval_s(m: u128, s: u32, d: i64, x: i128, n: u32) -> i128 {
        let ms = sx(m, n);
        let mut q = (x * ms) >> n;
        if d > 0 && ms < 0 {
            q += x;
        }
        if d < 0 && ms > 0 {
            q -= x;
        }
        q >>= s;
        let qn = (q as u128) & ((1u128 << n) - 1);
        q + (qn >> (n - 1)) as i128
    }

    #[test]
    fn low_product_respects_rounding_and_register_width() {
        assert_eq!(low_product(7, 32, 70), Some((37, 8)));
        assert_ne!(low_product(7, 32, 90), Some((37, 8))); // 90*37 >> 8 = 13, not 12
        for d in 3..256u128 {
            if d.is_power_of_two() {
                continue;
            }
            for max in d..256 {
                if let Some((m, shift)) = low_product(d, 8, max) {
                    assert!(max * m <= 255);
                    for x in 0..=max {
                        assert_eq!((x * m) >> shift, x / d);
                    }
                }
            }
        }
    }

    #[test]
    fn unsigned_exhaustive_8_and_16() {
        for n in [8u32, 16] {
            let lim = 1u128 << n;
            let step = if n == 8 { 1 } else { 97 };
            let mut d = 3u128;
            while d < lim {
                if !d.is_power_of_two() {
                    let mg = unsigned(d, n, n);
                    let xs: Vec<u128> = if n == 8 { (0..256).collect() } else { (0..lim).step_by(13).chain([lim - 1]).collect() };
                    for x in xs {
                        assert_eq!(eval_u(mg, x, n), x / d, "n={n} d={d} x={x} {mg:?}");
                    }
                }
                d += step;
            }
        }
    }

    #[test]
    fn unsigned_32_samples() {
        let n = 32;
        for d in [3u128, 5, 6, 7, 10, 12, 25, 100, 641, 1000, 7919, 0x7fff_ffff, 0x8000_0001, 0xffff_fffe, 0xffff_fffd] {
            let mg = unsigned(d, n, n);
            for x in [0u128, 1, 2, 3, 99, 1000, 0x7fff_ffff, 0x8000_0000, 0xffff_ffff, 0xffff_fffe, 123456789, 0xdead_beef] {
                assert_eq!(eval_u(mg, x, n), x / d, "d={d} x={x} {mg:?}");
            }
        }
        // 7 needs the add form for full 32-bit inputs, but not for 8-bit inputs.
        assert!(matches!(unsigned(7, 32, 32), UMagic::Add { .. }));
        assert!(matches!(unsigned(7, 32, 8), UMagic::Simple { .. }));
    }

    #[test]
    fn byte_quotient_and_remainder_share_a_single_reciprocal() {
        use forge_interp::{Interpreter, Trap, Val};
        use forge_ir::{BinaryOp, InstData};
        for ty in [forge_ir::Type::I32, forge_ir::Type::I64] {
            for d in [0, 7, 10, 100] {
                let src = format!(r#"
func @digits(i8) -> {ty}, {ty} export {{
block0(byte: i8):
  x = uext.{ty} byte
  d = iconst.{ty} {d}
  q = udiv x, d
  r = urem x, d
  return q, r
}}"#);
                let mut m = forge_ir::parse::parse_module(&src).unwrap();
                let id = m.decls.func_by_name("digits").unwrap();
                let f = m.bodies[id.index()].as_mut().unwrap();
                let cx = crate::PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
                crate::run_passes(&["instcombine", "cse", "dce"], f, &cx);
                forge_ir::verify::verify_function(f, Some(&m.decls)).unwrap();
                if d == 0 {
                    assert_eq!(Interpreter::new(&m).call("digits", &[Val::i8(1)]), Err(Trap::DivByZero));
                    continue;
                }
                // A bounded dividend uses the short multiply-high form; the
                // full-width form has the halfword multiplier. Either way
                // one reciprocal feeds the quotient and, through it, the
                // remainder (the exhaustive check below).
                let umulhi: Vec<_> = f.layout_insts().filter_map(|(_, i)| match *f.inst(i) {
                    InstData::Binary { op: BinaryOp::Umulhi, args: [_, k] } => f.iconst_value(k),
                    _ => None,
                }).collect();
                let imuls = f.layout_insts().filter(|(_, i)| matches!(*f.inst(*i), InstData::Binary { op: BinaryOp::Imul, .. })).count();
                assert!(umulhi.len() <= 1, "{f}");
                if let [k] = umulhi[..] {
                    let k = k as u64;
                    assert_eq!((0..4).filter(|i| (k >> (16 * i)) & 0xffff != 0).count(), 1, "{f}");
                } else {
                    assert!(imuls <= 2, "{f}");
                }
                for x in 0..=255 {
                    let qr = Interpreter::new(&m).call("digits", &[Val::i8(x as i8)]).unwrap();
                    assert_eq!(qr, [Val::new(ty, x / d), Val::new(ty, x % d)]);
                }
            }
        }
    }

    #[test]
    fn unsigned_64_quotient_boundaries() {
        // Both the simple multiplier at shift 63 and the add form at
        // ceil(log2(d)) == 64 are needed for full-width divisors.
        let add = 0xc000_0000_0000_0003;
        assert!(matches!(unsigned(add as u128, 64, 64), UMagic::Add { .. }));
        for d in [3, 7, 10, 25, 100, 1000, i64::MAX as u64, (1 << 63) + 1, add, u64::MAX - 1, u64::MAX] {
            for bits in [1, 8, 16, 32, 48, 63, 64] {
                let magic = unsigned(d as u128, 64, bits);
                let max = (1u128 << bits) - 1;
                let d = u128::from(d);
                for x in [0, d, (max / 2 / d) * d, (max / d) * d, max] {
                    for x in [x.saturating_sub(1), x, x + 1].into_iter().filter(|&x| x <= max) {
                        assert_eq!(eval_u(magic, x, 64), x / d, "bits={bits} x={x} d={d} {magic:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn unsigned_128_samples() {
        for d in [
            3u128, 5, 6, 7, 10, 12, 25, 100, 641, 1000, 7919,
            u64::MAX as u128, (1u128 << 64) + 1, (1u128 << 127) - 1,
            (1u128 << 127) + 1, u128::MAX - 1, u128::MAX,
        ] {
            if d < 3 || d.is_power_of_two() {
                continue;
            }
            let mg = unsigned(d, 128, 128);
            let mut xs = vec![
                0u128, 1, d - 1, d, d.wrapping_add(1), u128::MAX, u128::MAX - 1,
                1u128 << 127, (1u128 << 127) + 1, 0x0123_4567_89ab_cdef_0fed_cba9_8765_4321,
            ];
            let mut x = 1u128;
            for _ in 0..64 {
                x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                xs.push(x);
            }
            for x in xs {
                assert_eq!(eval_u(mg, x, 128), x / d, "d={d} x={x} {mg:?}");
            }
        }
    }

    #[test]
    fn signed_exhaustive_8() {
        let n = 8;
        for d in -128i64..128 {
            if d.unsigned_abs() < 2 || d.unsigned_abs().is_power_of_two() {
                continue;
            }
            let (m, s) = signed(d, n);
            for x in -128i128..128 {
                assert_eq!(eval_s(m, s, d, x, n), x / d as i128, "d={d} x={x} m={m:#x} s={s}");
            }
        }
    }

    #[test]
    fn signed_16_and_32_samples() {
        for n in [16u32, 32] {
            let half = 1i64 << (n - 1);
            for d in [3i64, -3, 5, 7, -7, 10, 100, -100, 641, 1000, 7919, half - 1, -(half - 1)] {
                let (m, s) = signed(d, n);
                for x in [0i128, 1, -1, 2, 99, -99, 1000, (half - 1) as i128, -(half as i128), -(half as i128) + 1, 12345, -54321] {
                    if x < -(half as i128) || x >= half as i128 {
                        continue;
                    }
                    assert_eq!(eval_s(m, s, d, x, n), x / d as i128, "n={n} d={d} x={x}");
                }
            }
        }
    }

    #[test]
    fn granlund_montgomery_exact_divisibility_exhaustive_8_and_samples() {
        let rotr = |v: u128, k: u32, bits: u32| -> u128 {
            let mask = if bits == 128 { u128::MAX } else { (1u128 << bits) - 1 };
            let v = v & mask;
            if k == 0 { v } else { ((v >> k) | (v << (bits - k))) & mask }
        };
        for c in 0u128..256 {
            let Some(p) = unsigned_divisible(c, 8) else {
                assert!(c <= 1 || c.is_power_of_two(), "c={c}");
                continue;
            };
            for x in 0u128..256 {
                let lhs = rotr(x.wrapping_mul(p.inv), p.shift, 8);
                assert_eq!(lhs <= p.qmax, x % c == 0, "u8 c={c} x={x} {p:?}");
            }
        }
        for c in -128i128..128 {
            let Some(p) = signed_divisible(c, 8) else {
                let d = c.unsigned_abs();
                assert!(d <= 1 || d == 128 || d.is_power_of_two(), "c={c}");
                continue;
            };
            for x in -128i128..128 {
                let xu = (x as u128) & 0xff;
                let lhs = rotr(xu.wrapping_mul(p.inv).wrapping_add(p.addend), p.shift, 8);
                assert_eq!(lhs <= p.bound, x % c == 0, "i8 c={c} x={x} {p:?}");
            }
        }
        for bits in [32u32, 64] {
            let mask = (1u128 << bits) - 1;
            let smin = -(1i128 << (bits - 1));
            let smax = (1i128 << (bits - 1)) - 1;
            for &c in &[3u128, 5, 6, 7, 10, 12, 24, 100, 400, 1000, mask, mask - 1] {
                let p = unsigned_divisible(c, bits).unwrap();
                for x in [0u128, 1, c - 1, c, c.wrapping_add(1) & mask, (mask / c) * c, mask, mask - 1] {
                    let lhs = rotr(x.wrapping_mul(p.inv), p.shift, bits);
                    assert_eq!(lhs <= p.qmax, x % c == 0, "u{bits} c={c} x={x}");
                }
            }
            for &c in &[3i128, -3, 6, -6, 10, -10, 12, -12, 100, -100, 400, -400, smax, -smax] {
                let p = signed_divisible(c, bits).unwrap();
                for x in [smin, smin + 1, -c * 2, -c, -3, -1, 0, 1, 3, c - 1, c, c + 1, smax - 1, smax] {
                    if x < smin || x > smax {
                        continue;
                    }
                    let xu = (x as u128) & mask;
                    let lhs = rotr(xu.wrapping_mul(p.inv).wrapping_add(p.addend), p.shift, bits);
                    assert_eq!(lhs <= p.bound, x % c == 0, "i{bits} c={c} x={x}");
                }
            }
        }
    }
}
