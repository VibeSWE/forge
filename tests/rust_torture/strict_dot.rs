// Strict dot torture: three fused f64 dot products of four lanes each, whose
// packed AVX2 accumulators stay live across the scalar tail, at every length
// around the vector loop, in an outer loop that feeds each sum back, without
// and with a call between the tail and the sums (the accumulators then spill).
// NaN payloads are not compared (only `is_nan`).

include!("common.rs");

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::hint::black_box as bb;

    #[inline(never)]
    fn opaque(x: f64) -> f64 {
        bb(x)
    }

    macro_rules! dot3 {
        ($name:ident, $after:expr) => {
            #[inline(never)]
            #[target_feature(enable = "avx2")]
            pub unsafe fn $name(a: *const f64, b: *const f64, c: *const f64, n: usize, rows: usize) -> [f64; 3] {
                let z = -0.0f64;
                let mut sum = [z; 3];
                for _ in 0..rows {
                    let (mut p0, mut p1, mut p2, mut p3) = (sum[0], z, z, z);
                    let (mut q0, mut q1, mut q2, mut q3) = (sum[1], z, z, z);
                    let (mut r0, mut r1, mut r2, mut r3) = (sum[2], z, z, z);
                    let mut i = 0usize;
                    while i < n & !3 {
                        let (x, y, w) = (a.add(i), b.add(i), c.add(i));
                        p0 += *x * *y;
                        p1 += *x.add(1) * *y.add(1);
                        p2 += *x.add(2) * *y.add(2);
                        p3 += *x.add(3) * *y.add(3);
                        q0 += *x * *w;
                        q1 += *x.add(1) * *w.add(1);
                        q2 += *x.add(2) * *w.add(2);
                        q3 += *x.add(3) * *w.add(3);
                        r0 += *y * *w;
                        r1 += *y.add(1) * *w.add(1);
                        r2 += *y.add(2) * *w.add(2);
                        r3 += *y.add(3) * *w.add(3);
                        i = i.wrapping_add(4);
                    }
                    let (mut t0, mut t1, mut t2) = (z, z, z);
                    while i < n {
                        let (x, y, w) = (*a.add(i), *b.add(i), *c.add(i));
                        t0 += x * y;
                        t1 += x * w;
                        t2 += y * w;
                        i = i.wrapping_add(1);
                    }
                    t0 = $after(t0);
                    sum[0] = ((p0 + p1) + (p2 + p3)) + t0;
                    sum[1] = ((q0 + q1) + (q2 + q3)) + t1;
                    sum[2] = ((r0 + r1) + (r2 + r3)) + t2;
                }
                sum
            }
        };
    }
    dot3!(plain, |x: f64| x);
    dot3!(calls, opaque);

    fn check(h: &mut super::Hash, v: &[Vec<f64>; 3]) {
        let (a, b, c, n) = (bb(v[0].as_ptr()), bb(v[1].as_ptr()), bb(v[2].as_ptr()), bb(v[0].len()));
        for rows in 1..3 {
            for sum in unsafe { [plain(a, b, c, n, bb(rows)), calls(a, b, c, n, bb(rows))] } {
                for x in sum {
                    h.add(if x.is_nan() { 0x7ff8_0000_0000_0000 } else { x.to_bits() as u128 });
                }
            }
        }
    }

    pub fn run() {
        // Rounding tells every other order of the lanes apart.
        const INPUT: [f64; 7] = [0.1, -0.7, 1.3, 1e3 / 7.0, -1.9, 0.3, 11.7];
        for (name, x) in [("finite", 0.1), ("nan", f64::NAN), ("inf", f64::INFINITY), ("subnormal", 5e-324)] {
            let mut h = super::Hash::new(name);
            for n in 0..=13 {
                let finite = [0, 3, 5].map(|s| (0..n).map(|k| INPUT[(k + s) % 7]).collect::<Vec<_>>());
                check(&mut h, &finite);
                for arg in 0..3 {
                    for pos in 0..n {
                        let mut v = finite.clone();
                        v[arg][pos] = x;
                        check(&mut h, &v);
                    }
                }
            }
        }
        let mut h = super::Hash::new("negative_zero");
        for n in 0..=13 {
            check(&mut h, &[-0.0, 1.0, 1.0].map(|x| vec![x; n]));
        }
    }
}

fn main() {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        return x86::run();
    }
    println!("no avx2");
}
