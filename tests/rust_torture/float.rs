// Float torture: f32/f64 arithmetic on NaN, infinities, -0.0, subnormals
// and huge values; min/max/clamp, comparisons and total_cmp; saturating
// float->int casts of every width (fptosi/fptoui), int->float (sitofp/
// uitofp, i128 too), f32<->f64, rounding functions, fma, copysign, abs/neg
// and bit patterns. NaN payloads are not compared (only `is_nan`), nor the
// sign of a zero `min`/`max` returns (Rust leaves it unspecified).

#![feature(float_minimum_maximum)]

use std::hint::black_box as bb;
include!("common.rs");

fn canon32(x: f32) -> u128 {
    if x.is_nan() { 0x7fc0_0000 } else { x.to_bits() as u128 }
}
fn canon64(x: f64) -> u128 {
    if x.is_nan() { 0x7ff8_0000_0000_0000 } else { x.to_bits() as u128 }
}

macro_rules! float_suite {
    ($t:ty, $canon:ident, $name:literal, $vals:expr) => {{
        #[inline(never)]
        fn bin(a: $t, b: $t, h: &mut Hash) {
            h.add($canon(a + b));
            h.add($canon(a - b));
            h.add($canon(a * b));
            h.add($canon(a / b));
            h.add($canon(a % b));
            // `min`/`max` may return either zero for (+0.0, -0.0): `+ 0.0`
            // makes both +0.0.
            h.add($canon(a.min(b) + 0.0));
            h.add($canon(a.max(b) + 0.0));
            // These order the zeros.
            h.add($canon(a.minimum(b)));
            h.add($canon(a.maximum(b)));
            h.add($canon(a.copysign(b)));
            h.add($canon(a.mul_add(b, 1.0)));
            h.add($canon(a.hypot(b)));
            h.add($canon(a.atan2(b)));
            h.add($canon(a.powf(b)));
            h.add((a < b) as u128 | ((a <= b) as u128) << 1 | ((a == b) as u128) << 2 | ((a != b) as u128) << 3 | ((a > b) as u128) << 4 | ((a >= b) as u128) << 5);
            h.add(a.partial_cmp(&b).map_or(9, |o| o as i8 as u8 as u128));
            h.add(a.total_cmp(&b) as i8 as u8 as u128);
            h.add($canon(if a < b { a } else { b }));
            h.add($canon(if a > b { a } else { b }));
            h.add($canon(if !(a >= b) { a - b } else { b - a }));
            if !b.is_nan() && !(b < 0.0) && !(b == 0.0 && b.is_sign_negative()) {
                let lo = -b;
                h.add($canon(a.clamp(lo, b)));
            }
        }
        #[inline(never)]
        fn un(a: $t, h: &mut Hash) {
            h.add($canon(-a));
            h.add($canon(a.abs()));
            h.add($canon(a.sqrt()));
            h.add($canon(a.floor()));
            h.add($canon(a.ceil()));
            h.add($canon(a.round()));
            h.add($canon(a.round_ties_even()));
            h.add($canon(a.trunc()));
            h.add($canon(a.fract()));
            h.add($canon(a.recip()));
            h.add($canon(a.signum()));
            h.add($canon(a.exp()));
            h.add($canon(a.ln()));
            h.add($canon(a.sin()));
            h.add($canon(a.powi(3)));
            h.add($canon(a.powi(-2)));
            h.add(a.is_nan() as u128 | (a.is_infinite() as u128) << 1 | (a.is_finite() as u128) << 2 | (a.is_normal() as u128) << 3 | (a.is_subnormal() as u128) << 4 | (a.is_sign_negative() as u128) << 5 | (a.is_sign_positive() as u128) << 6);
            h.add(a.classify() as u8 as u128);
            // Saturating casts to every integer width.
            h.add(a as i8 as u8 as u128 | (a as u8 as u128) << 8 | (a as i16 as u16 as u128) << 16 | (a as u16 as u128) << 32 | (a as i32 as u32 as u128) << 48 | (a as u32 as u128) << 80);
            h.add(a as i64 as u64 as u128 | (a as u64 as u128) << 64);
            h.add(a as i128 as u128);
            h.add(a as u128);
            h.add(a as isize as u128 ^ (a as usize as u128) << 3);
            h.add(canon32(a as f32) ^ canon64(a as f64) << 32);
            h.add($canon(a * 0.0));
            h.add($canon(a + 0.0));
            h.add($canon(a - 0.0));
            h.add($canon(0.0 - a));
        }
        let vals: Vec<$t> = $vals;
        let mut hb = Hash::new(concat!($name, ".binary"));
        let mut hu = Hash::new(concat!($name, ".unary"));
        for &a in &vals {
            un(bb(a), &mut hu);
            for &b in &vals {
                bin(bb(a), bb(b), &mut hb);
            }
        }
    }};
}

#[inline(never)]
fn to_float(x: u128, h: &mut Hash) {
    h.add(canon32(x as f32) ^ canon64(x as f64) << 32);
    h.add(canon32(x as i128 as f32) ^ canon64(x as i128 as f64) << 32);
    h.add(canon32(x as u64 as f32) ^ canon64(x as u64 as f64) << 32);
    h.add(canon32(x as i64 as f32) ^ canon64(x as i64 as f64) << 32);
    h.add(canon32(x as u32 as f32) ^ canon64(x as u32 as f64) << 32);
    h.add(canon32(x as i32 as f32) ^ canon64(x as i32 as f64) << 32);
    h.add(canon32(x as u16 as f32) ^ canon64(x as i16 as f64) << 32);
    h.add(canon32(x as i8 as f32) ^ canon64(x as u8 as f64) << 32);
    h.add(canon32(f32::from_bits(x as u32)) ^ canon64(f64::from_bits(x as u64)) << 32);
}

// Reductions where the order of operations matters (no reassociation).
#[inline(never)]
fn kahan(xs: &[f64]) -> f64 {
    let (mut s, mut c) = (0.0f64, 0.0f64);
    for &x in xs {
        let y = x - c;
        let t = s + y;
        c = (t - s) - y;
        s = t;
    }
    s
}
#[inline(never)]
fn fmax_loop(xs: &[f32]) -> f32 {
    let mut m = f32::NEG_INFINITY;
    for &x in xs {
        m = m.max(x);
    }
    m
}
#[inline(never)]
fn fmin_cmp_loop(xs: &[f64]) -> f64 {
    let mut m = f64::INFINITY;
    for &x in xs {
        if x < m {
            m = x;
        }
    }
    m
}

fn main() {
    let mut r = Rng::new(77);
    let mut v64: Vec<f64> = vec![
        0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 1.5, 2.5, -2.5, 3.5, 0.49999999999999994, f64::NAN, -f64::NAN, f64::INFINITY, f64::NEG_INFINITY,
        f64::MIN_POSITIVE, -f64::MIN_POSITIVE, 5e-324, -5e-324, f64::MAX, f64::MIN, f64::EPSILON, 127.9, 128.0, 255.5, 256.0, -128.5, -129.0,
        32767.5, 65535.9, 2147483647.0, 2147483648.0, -2147483649.0, 4294967295.5, 4294967296.0, 9.223372036854775e18, 9.223372036854776e18,
        -9.223372036854776e18, 1.8446744073709552e19, 1.7e38, 3.5e38, 1.7014118346046923e38, -1.7014118346046923e38, 3.402823669209385e38, 1e300,
    ];
    for _ in 0..20 {
        v64.push(f64::from_bits(r.next()));
        v64.push((r.next() as i64) as f64 / 1e6);
    }
    let v32: Vec<f32> = v64.iter().map(|&x| x as f32).chain([f32::from_bits(1), f32::from_bits(0x8000_0001), 16777217.0, f32::MAX, f32::MIN]).collect();
    float_suite!(f64, canon64, "f64", v64.clone());
    float_suite!(f32, canon32, "f32", v32.clone());
    let mut h = Hash::new("int_to_float");
    for x in inputs(78, 300) {
        to_float(bb(x), &mut h);
    }
    drop(h);
    let mut h = Hash::new("reductions");
    for len in 0..v64.len() {
        let finite: Vec<f64> = v64[..len].iter().copied().filter(|x| x.is_finite()).collect();
        h.add(canon64(kahan(bb(&finite))));
        h.add(canon32(fmax_loop(bb(&v32[..len])) + 0.0));
        h.add(canon64(fmin_cmp_loop(bb(&v64[..len]))));
    }
}
