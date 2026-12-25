#![feature(core_intrinsics, repr_simd, f16)]
#![allow(internal_features)]
#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::{arch::x86_64::*, hint::black_box, mem::transmute};
    #[repr(simd)]
    #[derive(Copy, Clone)]
    struct H([f16; 4]);
    #[repr(simd)]
    #[derive(Copy, Clone)]
    struct F([f32; 4]);
    #[repr(simd)]
    #[derive(Copy, Clone)]
    struct HN<const N: usize>([f16; N]);
    #[repr(simd)]
    #[derive(Copy, Clone)]
    struct FN<const N: usize>([f32; N]);
    #[repr(simd)]
    struct Idx<const N: usize>([u32; N]);
    /// `simd_cast` both ways on `N` lanes, in a function with F16C.
    #[inline(never)]
    #[target_feature(enable = "f16c")]
    unsafe fn cast_up<const N: usize>(a: &[u16; N], out: &mut [u32; N]) {
        unsafe {
            let x = HN::<N>(std::mem::transmute_copy(a));
            let y: FN<N> = core::intrinsics::simd::simd_cast(x);
            std::ptr::copy_nonoverlapping((&raw const y).cast(), out.as_mut_ptr(), N);
        }
    }
    #[inline(never)]
    #[target_feature(enable = "f16c")]
    unsafe fn cast_down<const N: usize>(a: &[u32; N], out: &mut [u16; N]) {
        unsafe {
            let x = FN::<N>(std::mem::transmute_copy(a));
            let y: HN<N> = core::intrinsics::simd::simd_cast(x);
            std::ptr::copy_nonoverlapping((&raw const y).cast(), out.as_mut_ptr(), N);
        }
    }
    /// The casts of `N` lanes agree with the lane-wise reference and, for
    /// narrowing, with `_mm_cvtps_ph` rounding to nearest.
    fn check_casts<const N: usize>(hash: &mut u64) {
        let mut state = 0x9e37_79b9u32 ^ N as u32;
        for round in 0..4096u32 {
            let h: [u16; N] = std::array::from_fn(|i| (round * 16 + i as u32) as u16);
            let mut up = [0u32; N];
            unsafe { cast_up(black_box(&h), &mut up) };
            for i in 0..N {
                assert_eq!(up[i], reference(h[i]), "{N} lanes: {:04x}", h[i]);
            }
            let f: [u32; N] = std::array::from_fn(|i| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                // Half values one `f32` step around a tie, and any bits.
                if i % 2 == 0 { reference(state as u16).wrapping_add(0x1000 - 1 + (state >> 30)) } else { state }
            });
            let mut down = [0u16; N];
            unsafe { cast_down(black_box(&f), &mut down) };
            for i in 0..N {
                let one = unsafe { truncate::<0>([f32::from_bits(f[i]), 0.0, 0.0, 0.0]) }[0];
                assert_eq!(down[i], one, "{N} lanes: {:08x}", f[i]);
                *hash = hash.rotate_left(7) ^ down[i] as u64;
            }
        }
    }
    /// Shuffles of half lanes move their bits, signaling NaNs included.
    fn check_shuffles(hash: &mut u64) {
        use core::intrinsics::simd::simd_shuffle;
        for base in (0..65536u32).step_by(16) {
            let h: [u16; 16] = std::array::from_fn(|i| (base + i as u32) as u16);
            let x: HN<16> = unsafe { transmute(black_box(h)) };
            let (a, b): (HN<8>, HN<8>) = unsafe { transmute(black_box(h)) };
            let pick = |idx: &[usize]| idx.iter().map(|&i| h[i]).collect::<Vec<_>>();
            unsafe {
                let r: HN<4> = simd_shuffle(a, b, const { Idx([0u32, 1, 2, 3]) });
                assert_eq!(transmute::<_, [u16; 4]>(r)[..], pick(&[0, 1, 2, 3]));
                let r: HN<4> = simd_shuffle(a, b, const { Idx([4u32, 5, 6, 7]) });
                assert_eq!(transmute::<_, [u16; 4]>(r)[..], pick(&[4, 5, 6, 7]));
                let r: HN<4> = simd_shuffle(a, b, const { Idx([8u32, 9, 10, 11]) });
                assert_eq!(transmute::<_, [u16; 4]>(r)[..], pick(&[8, 9, 10, 11]));
                let r: HN<4> = simd_shuffle(a, b, const { Idx([3u32, 12, 0, 9]) });
                assert_eq!(transmute::<_, [u16; 4]>(r)[..], pick(&[3, 12, 0, 9]));
                let lo: HN<4> = simd_shuffle(a, a, const { Idx([0u32, 1, 2, 3]) });
                let hi: HN<4> = simd_shuffle(b, b, const { Idx([4u32, 5, 6, 7]) });
                let r: HN<8> = simd_shuffle(lo, hi, const { Idx([0u32, 1, 2, 3, 4, 5, 6, 7]) });
                assert_eq!(transmute::<_, [u16; 8]>(r)[..], pick(&[0, 1, 2, 3, 12, 13, 14, 15]));
                let r: HN<8> = simd_shuffle(a, b, const { Idx([15u32, 0, 14, 1, 13, 2, 12, 3]) });
                assert_eq!(transmute::<_, [u16; 8]>(r)[..], pick(&[15, 0, 14, 1, 13, 2, 12, 3]));
                let r: HN<8> = simd_shuffle(x, x, const { Idx([0u32, 1, 2, 3, 4, 5, 6, 7]) });
                assert_eq!(transmute::<_, [u16; 8]>(r)[..], h[..8]);
                let r: HN<8> = simd_shuffle(x, x, const { Idx([8u32, 9, 10, 11, 12, 13, 14, 15]) });
                assert_eq!(transmute::<_, [u16; 8]>(r)[..], h[8..]);
                let r: HN<16> = simd_shuffle(a, b, const { Idx([8u32, 9, 10, 11, 12, 13, 14, 15, 7, 6, 5, 4, 3, 2, 1, 0]) });
                let r: [u16; 16] = transmute(r);
                assert_eq!(r[..], pick(&[8, 9, 10, 11, 12, 13, 14, 15, 7, 6, 5, 4, 3, 2, 1, 0]));
                *hash = r.iter().fold(*hash, |a, &h| a.rotate_left(7) ^ h as u64);
            }
        }
    }
    #[inline(never)]
    fn portable(a: [u16; 4]) -> [f32; 4] {
        unsafe {
            let x: H = transmute(a);
            let y: F = core::intrinsics::simd::simd_cast(x);
            transmute(y)
        }
    }
    #[target_feature(enable = "f16c")]
    unsafe fn native(a: [u16; 8]) -> [f32; 8] {
        unsafe { transmute(_mm256_cvtph_ps(transmute(a))) }
    }
    #[target_feature(enable = "f16c")]
    unsafe fn truncate<const MODE: i32>(a: [f32; 4]) -> [u16; 8] {
        unsafe { transmute(_mm_cvtps_ph::<MODE>(transmute(a))) }
    }
    #[target_feature(enable = "f16c")]
    unsafe fn truncate8<const MODE: i32>(a: [f32; 8]) -> [u16; 8] {
        unsafe { transmute(_mm256_cvtps_ph::<MODE>(transmute(a))) }
    }
    fn reference(h: u16) -> u32 {
        let sign = ((h & 0x8000) as u32) << 16;
        let e = (h >> 10) & 31;
        let m = h & 1023;
        if e == 0 {
            return sign | ((m as f32) * (1.0 / 16777216.0)).to_bits();
        }
        if e == 31 {
            return sign | 0x7f800000 | ((m as u32) << 13) | if m != 0 { 0x400000 } else { 0 };
        }
        sign | (((e as u32) + 112) << 23) | ((m as u32) << 13)
    }
    // `simd_cast` without F16C may keep a signaling NaN (LLVM calls
    // compiler-rt's `__extendhfsf2`, which does) or quiet it (Forge).
    fn normalized(x: f32) -> u32 { if x.is_nan() { x.to_bits() | 0x400000 } else { x.to_bits() } }
    pub fn run() {
        if std::env::args().any(|s| s == "features") {
            println!("{}", std::is_x86_feature_detected!("f16c"));
            return;
        }
        let hardware = std::env::args().any(|s| s == "native");
        let mut hash = 0u64;
        check_shuffles(&mut hash);
        for base in (0..65536u32).step_by(8) {
            let h: [u16; 8] = std::array::from_fn(|i| (base + i as u32) as u16);
            for half in h.chunks_exact(4) {
                let got = portable(black_box(half.try_into().unwrap()));
                for i in 0..4 {
                    assert_eq!(normalized(got[i]), reference(half[i]), "{:04x}", half[i]);
                    hash = hash.rotate_left(7) ^ normalized(got[i]) as u64;
                }
            }
            if hardware {
                let got = unsafe { native(black_box(h)) };
                for i in 0..8 {
                    // `vcvtph2ps` quiets a signaling NaN: exact bits.
                    assert_eq!(got[i].to_bits(), reference(h[i]), "{:04x}", h[i]);
                }
            }
        }
        if hardware {
            check_casts::<1>(&mut hash);
            check_casts::<2>(&mut hash);
            check_casts::<4>(&mut hash);
            check_casts::<8>(&mut hash);
            check_casts::<16>(&mut hash);
            check_casts::<32>(&mut hash);
            let mut state = 13u32;
            for _ in 0..2000 {
                let a: [f32; 8] = std::array::from_fn(|i| {
                    state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                    // Any bits, and half values one `f32` step around a tie.
                    let tie = reference(state as u16).wrapping_add(0x1000 - 1 + (state >> 30));
                    f32::from_bits(if i % 2 == 0 { state } else { tie })
                });
                let a = black_box(a);
                let low = a[..4].try_into().unwrap();
                let all = unsafe {
                    [
                        truncate::<0>(low),
                        truncate::<1>(low),
                        truncate::<2>(low),
                        truncate::<3>(low),
                        truncate::<4>(low),
                        truncate8::<0>(a),
                        truncate8::<1>(a),
                        truncate8::<2>(a),
                        truncate8::<3>(a),
                        truncate8::<4>(a),
                    ]
                };
                for (i, out) in all.iter().enumerate() {
                    if i < 5 {
                        assert_eq!(&out[4..], &[0; 4]);
                    }
                    for h in out {
                        hash = hash.rotate_left(7) ^ *h as u64;
                    }
                }
            }
        }
        println!("{hash:016x}");
    }
}
fn main() {
    #[cfg(target_arch = "x86_64")]
    x86::run();
}
