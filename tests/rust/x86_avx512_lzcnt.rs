//! Compare every VPLZCNTD/Q width against scalar lane counts.
#![feature(core_intrinsics, repr_simd)]
#![allow(internal_features)]

use core::intrinsics::simd::simd_ctlz;

macro_rules! define {
    ($name:ident, $v:ident, $lane:ty, $n:literal, $feat:literal) => {
        #[repr(simd)]
        #[derive(Copy, Clone)]
        struct $v([$lane; $n]);

        #[unsafe(no_mangle)]
        #[inline(never)]
        #[target_feature(enable = $feat)]
        unsafe extern "C" fn $name(input: *const $lane, output: *mut $lane) {
            unsafe {
                let x = input.cast::<$v>().read_unaligned();
                output.cast::<$v>().write_unaligned(simd_ctlz(x));
            }
        }
    };
}

define!(packed_lzcnt_d128, D128, u32, 4, "avx512cd,avx512vl");
define!(packed_lzcnt_d256, D256, u32, 8, "avx512cd,avx512vl");
define!(packed_lzcnt_d512, D512, u32, 16, "avx512cd");
define!(packed_lzcnt_q128, Q128, i64, 2, "avx512cd,avx512vl");
define!(packed_lzcnt_q256, Q256, u64, 4, "avx512cd,avx512vl");
define!(packed_lzcnt_q512, Q512, u64, 8, "avx512cd");
define!(packed_lzcnt_no_vl, NoVl, u64, 4, "avx512cd");
define!(packed_lzcnt_no_cd, NoCd, u64, 4, "avx512f,avx512vl");

fn main() {
    let mut seed = 0x67a9_a4e7_e755_fafdu64;
    let mut rng = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    // Run only after the harness checks for the required host features.
    macro_rules! check {
        ($fn:ident, $lane:ty, $lanes:literal) => {
            for case in 0..128 {
                let input: [$lane; $lanes] = core::array::from_fn(|i| {
                    if case < 64 {
                        (1 as $lane).wrapping_shl(((case + i) % <$lane>::BITS as usize) as u32)
                    } else {
                        match (case + i) % 4 {
                            0 => 0,
                            1 => !0,
                            2 => <$lane>::MAX,
                            _ => rng() as $lane,
                        }
                    }
                });
                let mut out = [0; $lanes];
                unsafe { $fn(input.as_ptr(), out.as_mut_ptr()) };
                assert_eq!(out, input.map(|v| v.leading_zeros() as $lane), "{} case {case}", stringify!($fn));
            }
        };
    }
    check!(packed_lzcnt_d128, u32, 4);
    check!(packed_lzcnt_d256, u32, 8);
    check!(packed_lzcnt_d512, u32, 16);
    check!(packed_lzcnt_q128, i64, 2);
    check!(packed_lzcnt_q256, u64, 4);
    check!(packed_lzcnt_q512, u64, 8);
    check!(packed_lzcnt_no_vl, u64, 4);
    check!(packed_lzcnt_no_cd, u64, 4);
    println!("1,024 packed leading-zero vectors match scalar leading-zero counts");
}
