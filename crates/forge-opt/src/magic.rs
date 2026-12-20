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

/// Signed magic for `n`-bit division by `d` (`2 <= |d| < 2^(n-1)`, `|d|`
/// not a power of two, `n <= 128`; Hacker's Delight fig. 10-1).
/// Returns `(m, s)` with `m` an `n`-bit pattern (sign matters).
/// `q = smulhi(x, m); if d > 0 && m < 0 { q += x }; if d < 0 && m > 0 { q -= x };
///  q >>= s (arith); q += q >>> (n-1)`.
///
/// All intermediate values are `n`-bit unsigned, as in the reference: the
/// doublings of `q1`/`q2` may wrap past `2^n` and are reduced mod `2^n`
/// (`wrapping_mul` for `n == 128`); `r1 < anc <= 2^(n-1)` and
/// `r2 < |d| < 2^(n-1)` never do.
pub fn signed(d: i128, n: u32) -> (u128, u32) {
    debug_assert!((2..=128).contains(&n));
    let maskn: u128 = if n == 128 { u128::MAX } else { (1u128 << n) - 1 };
    let two_n1: u128 = 1u128 << (n - 1);
    let ad: u128 = d.unsigned_abs();
    debug_assert!(ad >= 2 && ad < two_n1 && !ad.is_power_of_two());
    let t: u128 = two_n1 + u128::from(d < 0);
    let anc = t - 1 - t % ad;
    let mut p = n - 1;
    let mut q1 = two_n1 / anc;
    let mut r1 = two_n1 - q1 * anc;
    let mut q2 = two_n1 / ad;
    let mut r2 = two_n1 - q2 * ad;
    loop {
        p += 1;
        q1 = q1.wrapping_mul(2) & maskn;
        r1 = r1.wrapping_mul(2) & maskn;
        if r1 >= anc {
            q1 = q1.wrapping_add(1) & maskn;
            r1 = r1.wrapping_sub(anc) & maskn;
        }
        q2 = q2.wrapping_mul(2) & maskn;
        r2 = r2.wrapping_mul(2) & maskn;
        if r2 >= ad {
            q2 = q2.wrapping_add(1) & maskn;
            r2 = r2.wrapping_sub(ad) & maskn;
        }
        let delta = ad - r2;
        if !(q1 < delta || (q1 == delta && r1 == 0)) {
            break;
        }
    }
    let mut m = q2.wrapping_add(1) & maskn;
    if d < 0 {
        m = m.wrapping_neg() & maskn;
    }
    (m, p - n)
}

/// A 256-bit unsigned value as `(high, low)` 128-bit halves; tuple order
/// is numeric order.
type U256 = (u128, u128);

/// The 256-bit product `a * b`.
fn mul_wide(a: u128, b: u128) -> U256 {
    let m = u128::from(u64::MAX);
    let (a0, a1) = (a & m, a >> 64);
    let (b0, b1) = (b & m, b >> 64);
    let (p00, p01, p10, p11) = (a0 * b0, a0 * b1, a1 * b0, a1 * b1);
    let mid = (p00 >> 64) + (p01 & m) + (p10 & m);
    ((p11 + (p01 >> 64) + (p10 >> 64) + (mid >> 64)), (p00 & m) | (mid << 64))
}

/// `v * 2^p`, or `None` when it reaches `2^256`.
fn shl_wide(v: u128, p: u32) -> Option<U256> {
    match p {
        0 => Some((0, v)),
        1..128 => Some((v >> (128 - p), v << p)),
        128 => Some((v, 0)),
        129..256 => (v >> (256 - p) == 0).then(|| (v << (p - 128), 0)),
        _ => (v == 0).then_some((0, 0)),
    }
}

/// Whether the signed magic `(m, s)` for `n`-bit division by `d` passes the
/// exactness criterion of `wave31_i128_div.lean` (`magic_guard_sound`):
/// the multiplier `M` that the pattern `m` stands for (`m` for `d > 0`,
/// `2^n - m` for `d < 0`) has `e = M*|d| - 2^(n+s) > 0`, and for the
/// dividend magnitudes up to `L` that need a strict (`c = 1`) or a
/// non-strict (`c = 0`) bound, the two points that dominate all others,
/// `L - (L+1) % |d|` and `L`, satisfy `z*e + c <= (|d| - z % |d|) * 2^(n+s)`.
/// With `N = 2^(n-1)`: `d > 0` needs `L = N-1` strict and `L = N`
/// non-strict; `d < 0` needs `L = N` strict and `L = N-1` non-strict.
/// [`signed`] always passes (the Hacker's Delight theorem); the check makes
/// the rewrite sound for every divisor by the Lean proof alone.
pub fn signed_magic_exact(d: i128, n: u32, m: u128, s: u32) -> bool {
    if !(2..=128).contains(&n) {
        return false;
    }
    let maskn: u128 = if n == 128 { u128::MAX } else { (1u128 << n) - 1 };
    let half: u128 = 1u128 << (n - 1);
    let ad = d.unsigned_abs();
    if ad < 2 || ad >= half || m & !maskn != 0 {
        return false;
    }
    let big_m = if d > 0 { m } else { m.wrapping_neg() & maskn };
    let p = n + s;
    let (Some(pow), true) = (shl_wide(1, p), big_m != 0) else { return false };
    let md = mul_wide(big_m, ad);
    if md <= pow {
        return false;
    }
    // e = M*|d| - 2^p, at most |d| for the magic `signed` returns.
    let (e_hi, e_lo) = if md.1 >= pow.1 { (md.0 - pow.0, md.1 - pow.1) } else { (md.0 - pow.0 - 1, md.1.wrapping_sub(pow.1)) };
    if e_hi != 0 {
        return false;
    }
    let e = e_lo;
    let check = |l: u128, c: u128| -> bool {
        let Some(anc) = l.checked_sub((l + 1) % ad) else { return false };
        [anc, l].into_iter().all(|z| {
            let (hi, lo) = mul_wide(z, e);
            let (lo, carry) = lo.overflowing_add(c);
            let Some(hi) = hi.checked_add(u128::from(carry)) else { return false };
            match shl_wide(ad - z % ad, p) {
                Some(rhs) => (hi, lo) <= rhs,
                None => true,
            }
        })
    };
    if d > 0 { check(half - 1, 1) && check(half, 0) } else { check(half, 1) && check(half - 1, 0) }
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
            let (m, s) = signed(i128::from(d), n);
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
                let (m, s) = signed(i128::from(d), n);
                for x in [0i128, 1, -1, 2, 99, -99, 1000, (half - 1) as i128, -(half as i128), -(half as i128) + 1, 12345, -54321] {
                    if x < -(half as i128) || x >= half as i128 {
                        continue;
                    }
                    assert_eq!(eval_s(m, s, d, x, n), x / d as i128, "n={n} d={d} x={x}");
                }
            }
        }
    }

    /// `smulhi` of two 128-bit values: the unsigned high half minus the
    /// sign corrections (`mulhs(a, b) = mulhu(a, b) - [a<0]b - [b<0]a`).
    fn smulhi128(a: i128, b: i128) -> i128 {
        let m = u128::from(u64::MAX);
        let (ua, ub) = (a as u128, b as u128);
        let (a0, a1) = (ua & m, ua >> 64);
        let (b0, b1) = (ub & m, ub >> 64);
        let (p00, p01, p10, p11) = (a0 * b0, a0 * b1, a1 * b0, a1 * b1);
        let mid = (p00 >> 64) + (p01 & m) + (p10 & m);
        let mut h = p11 + (p01 >> 64) + (p10 >> 64) + (mid >> 64);
        if a < 0 {
            h = h.wrapping_sub(ub);
        }
        if b < 0 {
            h = h.wrapping_sub(ua);
        }
        h as i128
    }

    /// The exact IR sequence `sdiv_magic` emits at `n = 128`, in wrapping
    /// 128-bit arithmetic.
    fn eval_s128(m: u128, s: u32, d: i128, x: i128) -> i128 {
        let ms = m as i128;
        let mut q = smulhi128(x, ms);
        if d > 0 && ms < 0 {
            q = q.wrapping_add(x);
        }
        if d < 0 && ms > 0 {
            q = q.wrapping_sub(x);
        }
        q >>= s;
        q.wrapping_add(((q as u128) >> 127) as i128)
    }

    fn edge_dividends_128(d: i128) -> Vec<i128> {
        let mut xs = vec![
            0, 1, -1, 2, -2, 3, -3, i128::MIN, i128::MIN + 1, i128::MIN + 2, i128::MAX, i128::MAX - 1,
            i128::from(i64::MIN), i128::from(i64::MAX), i128::from(u64::MAX), -i128::from(u64::MAX),
            1 << 64, -(1 << 64), d, -d, d.wrapping_add(1), d.wrapping_sub(1), d.wrapping_neg().wrapping_add(1),
            (i128::MAX / d) * d, (i128::MIN / d) * d, (i128::MAX / d) * d - 1, (i128::MIN / d) * d + 1,
        ];
        let mut x = 0x0123_4567_89ab_cdefu128;
        for _ in 0..96 {
            x = x.wrapping_mul(0x2360_ed05_1fc6_5da4_4385_df64_9fcc_f645).wrapping_add(0x5851_f42d_4c95_7f2d_1405_7b7e_f767_814f);
            xs.push(x as i128);
            xs.push(((x as i128) / d) * d);
            xs.push((((x as i128) / d) * d).wrapping_sub(1));
        }
        xs
    }

    #[test]
    fn signed_128_magic_matches_native_division() {
        let mut ds: Vec<i128> = vec![
            3, 5, 6, 7, 10, 12, 25, 100, 641, 1000, 7919, 1_000_000_007, 10_000_000_000_000_000_000,
            i128::from(i64::MAX), i128::from(u64::MAX), (1 << 64) + 1, (1 << 126) + 1, (1 << 126) - 1,
            i128::MAX, i128::MAX - 1, i128::MAX - 2,
        ];
        ds.extend(ds.clone().into_iter().map(|d| -d));
        for d in ds {
            let (m, s) = signed(d, 128);
            for x in edge_dividends_128(d) {
                assert_eq!(eval_s128(m, s, d, x), x / d, "d={d} x={x} m={m:#x} s={s}");
            }
        }
    }

    #[test]
    fn signed_128_and_64_agree_with_the_narrow_magic() {
        // The widened `signed` keeps the multipliers it gave i64 divisors at
        // n = 64 (the doublings only wrap at n = 128) and, at n = 128, the
        // shift for a small divisor is the same as at n = 64.
        for d in [3i128, -3, 7, -7, 10, 641, -1000, i128::from(i64::MAX), -i128::from(i64::MAX)] {
            let (m64, s64) = signed(d, 64);
            let (m128, s128) = signed(d, 128);
            for x in [0i128, 1, -1, i128::from(i64::MIN), i128::from(i64::MAX), 12345, -98765] {
                assert_eq!(eval_s(m64, s64, d as i64, x, 64), x / d, "n=64 d={d} x={x}");
                assert_eq!(eval_s128(m128, s128, d, x), x / d, "n=128 d={d} x={x}");
            }
        }
    }

    /// The power-of-two sequence `sdiv_const` emits: `(a + bias) >>s s`,
    /// `bias = (a >>s (w-1)) >>u (w-s)`, negated for a negative divisor.
    fn eval_pow2_128(x: i128, s: u32, neg: bool) -> i128 {
        let sign = x >> 127;
        let bias = ((sign as u128) >> (128 - s)) as i128;
        let q = x.wrapping_add(bias) >> s;
        if neg { q.wrapping_neg() } else { q }
    }

    #[test]
    fn signed_128_power_of_two_bias_shift_is_exact_through_min() {
        for s in 1..=127u32 {
            let k = 1i128.checked_shl(s).filter(|&k| k > 0);
            for x in edge_dividends_128(3).into_iter().chain([1i128 << (s.min(126)), -(1i128 << s.min(126))]) {
                if let Some(k) = k {
                    assert_eq!(eval_pow2_128(x, s, false), x / k, "k=2^{s} x={x}");
                    assert_eq!(eval_pow2_128(x, s, true), x / -k, "k=-2^{s} x={x}");
                } else {
                    // s = 127: only `-2^127 = MIN` is a divisor; the negated
                    // bias shift equals `x == MIN ? 1 : 0`.
                    assert_eq!(eval_pow2_128(x, 127, true), x.wrapping_div(i128::MIN), "x={x}");
                    assert_eq!(eval_pow2_128(x, 127, true), i128::from(x == i128::MIN));
                }
            }
        }
        // Without the trailing negation, the s = 127 shift is the quotient by
        // +2^127 (not an i128): -1 for MIN, which is not MIN / MIN.
        assert_eq!(eval_pow2_128(i128::MIN, 127, false), -1);
        assert_ne!(eval_pow2_128(i128::MIN, 127, false), i128::MIN / i128::MIN);
    }

    #[test]
    fn signed_magic_passes_the_proved_exactness_check() {
        for d in -128i128..128 {
            if d.unsigned_abs() < 2 || d.unsigned_abs().is_power_of_two() {
                continue;
            }
            let (m, s) = signed(d, 8);
            assert!(signed_magic_exact(d, 8, m, s), "n=8 d={d}");
        }
        let mut ds: Vec<i128> = vec![3, 5, 6, 7, 10, 12, 25, 100, 641, 1000, 7919, 1_000_000_007, i128::from(i64::MAX), (1 << 126) + 1, i128::MAX - 2];
        let mut x = 0x0bad_5eed_u128;
        for _ in 0..200 {
            x = x.wrapping_mul(0x2360_ed05_1fc6_5da4_4385_df64_9fcc_f645).wrapping_add(0x5851_f42d_4c95_7f2d_1405_7b7e_f767_814f);
            ds.push((x >> (x % 126)) as i128);
        }
        ds.extend(ds.clone().into_iter().map(|d| -d));
        for n in [16u32, 32, 64, 128] {
            for &d in &ds {
                let ad = d.unsigned_abs();
                if ad < 2 || ad.is_power_of_two() || ad >= 1u128 << (n - 1) {
                    continue;
                }
                let (m, s) = signed(d, n);
                assert!(signed_magic_exact(d, n, m, s), "n={n} d={d} m={m:#x} s={s}");
                if n == 128 {
                    for x in edge_dividends_128(d).into_iter().take(12) {
                        assert_eq!(eval_s128(m, s, d, x), x / d, "d={d} x={x}");
                    }
                }
            }
        }
    }

    #[test]
    fn signed_128_pins_the_lean_certificates() {
        // `wave31_i128_div.lean` `magicSigned_*`: the kernel evaluates the
        // transliterated algorithm to these values and checks `Guard` on them.
        let pinned: &[(i128, u128, u32)] = &[
            (3, 0x5555_5555_5555_5555_5555_5555_5555_5556, 0),
            (-3, 0x5555_5555_5555_5555_5555_5555_5555_5555, 1),
            (7, 0x9249_2492_4924_9249_2492_4924_9249_2493, 2),
            (-7, 0x6db6_db6d_b6db_6db6_db6d_b6db_6db6_db6d, 2),
            (10, 0x6666_6666_6666_6666_6666_6666_6666_6667, 2),
            (-10, 0x9999_9999_9999_9999_9999_9999_9999_9999, 2),
            (100, 0x28f5_c28f_5c28_f5c2_8f5c_28f5_c28f_5c29, 4),
            (641, 0x663d_80ff_99c2_7f00_663d_80ff_99c2_7f01, 8),
            (1_000_000_007, 0x8970_5f31_12a2_8fe4_7bf3_e6ef_a8f2_bf63, 29),
            (-1_000_000_007, 0x768f_a0ce_ed5d_701b_840c_1910_570d_409d, 29),
            (1_000_000_000_000_000_000, 0x0939_2ee8_e921_d5d0_73af_f322_e624_39fd, 55),
            (i64::MAX as i128, 0x8000_0000_0000_0001_0000_0000_0000_0003, 62),
            (-(i64::MAX as i128), 0x7fff_ffff_ffff_fffe_ffff_ffff_ffff_fffd, 62),
            ((1 << 126) + 1, 0x7fff_ffff_ffff_ffff_ffff_ffff_ffff_ffff, 125),
            (i128::MAX - 2, 0x2000_0000_0000_0000_0000_0000_0000_0001, 124),
        ];
        for &(d, m, s) in pinned {
            assert_eq!(signed(d, 128), (m, s), "d={d}");
            assert!(signed_magic_exact(d, 128, m, s), "d={d}");
        }
    }

    #[test]
    fn signed_magic_exactness_check_rejects_wrong_magic() {
        // One too small: e <= 0. A shift one short: the bound fails.
        for (d, n) in [(7i128, 32u32), (-7, 32), (10, 64), (641, 128), (-1_000_000_007, 128)] {
            let (m, s) = signed(d, n);
            let maskn = if n == 128 { u128::MAX } else { (1u128 << n) - 1 };
            let smaller = if d > 0 { m.wrapping_sub(1) & maskn } else { m.wrapping_add(1) & maskn };
            assert!(!signed_magic_exact(d, n, smaller, s), "d={d} n={n}");
            if s > 0 {
                assert!(!signed_magic_exact(d, n, m, s - 1), "d={d} n={n}");
            }
        }
        // At n = 8, every wrong `(m, s)` the check accepts is still exact.
        for d in -127i128..128 {
            if d.unsigned_abs() < 2 || d.unsigned_abs().is_power_of_two() {
                continue;
            }
            for s in 0..8u32 {
                for m in 0..256u128 {
                    if signed_magic_exact(d, 8, m, s) {
                        for x in -128i128..128 {
                            assert_eq!(eval_s(m, s, d as i64, x, 8), x / d, "d={d} m={m} s={s} x={x}");
                        }
                    }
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
