// AVX512-VBMI: `_mm*_permutexvar_epi8`, `_mm*_permutex2var_epi8` and
// `_mm*_multishift_epi64_epi8` with their mask, maskz and mask2 forms at 512,
// 256 and 128 bits, against scalar models on random inputs, and the byte
// slide `fearless_simd` builds from `_mm256_permutex2var_epi8` (#1188: each
// of these calls was an `abort()` under Forge). Forge masks AVX512-VBMI in
// CPUID, so its builds run with `--emulated`, which calls the VBMI functions
// whatever detection says: Forge's default build lowers them to `vpermb`,
// `vpermi2b` and `vpmultishiftqb` and needs a CPU with AVX512-VBMI and
// AVX512-VL; its `FORGE_NO_V512=1` build models them and runs on any CPU with
// AVX2. Without `--emulated`, each group runs when the CPU has its features.
#![cfg_attr(target_arch = "x86_64", feature(core_intrinsics, repr_simd))]
#![allow(internal_features)]

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::{arch::x86_64::*, array::from_fn, hint::black_box, mem::transmute};

    /// The ten results of one width, in the order of the functions below.
    const OPS: usize = 10;

    fn permvar<const N: usize>(a: [u8; N], idx: [u8; N]) -> [u8; N] {
        from_fn(|i| a[idx[i] as usize % N])
    }

    fn permi2<const N: usize>(a: [u8; N], idx: [u8; N], b: [u8; N]) -> [u8; N] {
        from_fn(|i| {
            let j = idx[i] as usize % (2 * N);
            if j < N { a[j] } else { b[j - N] }
        })
    }

    /// Byte `i` of each quadword of `data`, from bit `control[i] mod 64` up,
    /// wrapping around.
    fn multishift<const N: usize>(control: [u8; N], data: [u8; N]) -> [u8; N] {
        from_fn(|i| {
            let q = i / 8 * 8;
            let d = u64::from_le_bytes(data[q..q + 8].try_into().unwrap());
            d.rotate_right(u32::from(control[i] % 64)) as u8
        })
    }

    fn select<const N: usize>(k: u64, v: [u8; N], src: [u8; N]) -> [u8; N] {
        from_fn(|i| if k >> i & 1 == 1 { v[i] } else { src[i] })
    }

    fn models<const N: usize>(k: u64, a: [u8; N], idx: [u8; N], b: [u8; N]) -> [[u8; N]; OPS] {
        let zero = [0; N];
        let (p, p2, ms) = (permvar(a, idx), permi2(a, idx, b), multishift(idx, a));
        [
            p,
            select(k, p, b),
            select(k, p, zero),
            p2,
            select(k, p2, a),
            select(k, p2, idx),
            select(k, p2, zero),
            ms,
            select(k, ms, b),
            select(k, ms, zero),
        ]
    }

    macro_rules! vbmi {
        ($name:ident, $feat:literal, $n:literal, $v:ty, $k:ty,
         $pv:ident, $mpv:ident, $zpv:ident, $p2:ident, $mp2:ident, $m2p2:ident, $zp2:ident,
         $ms:ident, $mms:ident, $zms:ident) => {
            #[target_feature(enable = $feat)]
            unsafe fn $name(k: u64, a: [u8; $n], idx: [u8; $n], b: [u8; $n]) -> [[u8; $n]; OPS] {
                let (a, i, b): ($v, $v, $v) = (transmute(a), transmute(idx), transmute(b));
                let k = k as $k;
                [
                    transmute($pv(i, a)),
                    transmute($mpv(b, k, i, a)),
                    transmute($zpv(k, i, a)),
                    transmute($p2(a, i, b)),
                    transmute($mp2(a, k, i, b)),
                    transmute($m2p2(a, i, k, b)),
                    transmute($zp2(k, a, i, b)),
                    transmute($ms(i, a)),
                    transmute($mms(b, k, i, a)),
                    transmute($zms(k, i, a)),
                ]
            }
        };
    }

    vbmi!(
        vbmi512, "avx512vbmi", 64, __m512i, __mmask64,
        _mm512_permutexvar_epi8, _mm512_mask_permutexvar_epi8, _mm512_maskz_permutexvar_epi8,
        _mm512_permutex2var_epi8, _mm512_mask_permutex2var_epi8, _mm512_mask2_permutex2var_epi8,
        _mm512_maskz_permutex2var_epi8,
        _mm512_multishift_epi64_epi8, _mm512_mask_multishift_epi64_epi8, _mm512_maskz_multishift_epi64_epi8
    );
    vbmi!(
        vbmi256, "avx512vbmi,avx512vl", 32, __m256i, __mmask32,
        _mm256_permutexvar_epi8, _mm256_mask_permutexvar_epi8, _mm256_maskz_permutexvar_epi8,
        _mm256_permutex2var_epi8, _mm256_mask_permutex2var_epi8, _mm256_mask2_permutex2var_epi8,
        _mm256_maskz_permutex2var_epi8,
        _mm256_multishift_epi64_epi8, _mm256_mask_multishift_epi64_epi8, _mm256_maskz_multishift_epi64_epi8
    );
    vbmi!(
        vbmi128, "avx512vbmi,avx512vl", 16, __m128i, __mmask16,
        _mm_permutexvar_epi8, _mm_mask_permutexvar_epi8, _mm_maskz_permutexvar_epi8,
        _mm_permutex2var_epi8, _mm_mask_permutex2var_epi8, _mm_mask2_permutex2var_epi8,
        _mm_maskz_permutex2var_epi8,
        _mm_multishift_epi64_epi8, _mm_mask_multishift_epi64_epi8, _mm_maskz_multishift_epi64_epi8
    );

    /// `fearless_simd`'s `slide_f32x8` on AVX-512: lanes `SHIFT..SHIFT + 8`
    /// of `a:b` with one `_mm256_permutex2var_epi8`, its index a constant.
    #[target_feature(enable = "avx512vbmi,avx512vl")]
    unsafe fn slide_f32x8<const SHIFT: usize>(a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
        let idx = _mm256_add_epi8(
            _mm256_setr_epi8(
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
                26, 27, 28, 29, 30, 31,
            ),
            _mm256_set1_epi8((SHIFT * 4) as i8),
        );
        transmute(_mm256_permutex2var_epi8(transmute(a), idx, transmute(b)))
    }

    fn check_slide<const SHIFT: usize>(a: [f32; 8], b: [f32; 8], digest: &mut u64) {
        let got = unsafe { slide_f32x8::<SHIFT>(black_box(a), black_box(b)) };
        let want: [f32; 8] = from_fn(|i| if SHIFT + i < 8 { a[SHIFT + i] } else { b[SHIFT + i - 8] });
        assert_eq!(got.map(f32::to_bits), want.map(f32::to_bits), "slide_f32x8::<{SHIFT}>");
        for x in got {
            mix(digest, &x.to_le_bytes());
        }
    }

    #[repr(simd)]
    struct ByteTable([u8; 64]);

    #[repr(simd)]
    struct ShuffleIndex([u32; 64]);

    const FOUR_PLANE_SHUFFLE: ShuffleIndex = {
        let mut out = [0; 64];
        let mut i = 0;
        while i < 64 {
            out[i] = ((i % 4) * 32 + (i / 4)) as u32;
            i += 1;
        }
        ShuffleIndex(out)
    };

    /// Interleave the low 16 samples of four 32-byte planes held in two
    /// tables: [r0..r31, g0..g31] and [b0..b31, a0..a31].
    #[no_mangle]
    #[inline(never)]
    #[target_feature(enable = "avx512vbmi")]
    unsafe fn vbmi_shuffle_four_planes(a: [u8; 64], b: [u8; 64]) -> [u8; 64] {
        let v: ByteTable = unsafe {
            core::intrinsics::simd::simd_shuffle(ByteTable(a), ByteTable(b), FOUR_PLANE_SHUFFLE)
        };
        transmute(v)
    }

    fn mix(digest: &mut u64, bytes: &[u8]) {
        for &b in bytes {
            *digest = (*digest ^ u64::from(b)).wrapping_mul(0x100_0000_01b3);
        }
    }

    fn check<const N: usize>(
        what: &str,
        f: unsafe fn(u64, [u8; N], [u8; N], [u8; N]) -> [[u8; N]; OPS],
        k: u64,
        a: [u8; N],
        idx: [u8; N],
        b: [u8; N],
        digest: &mut u64,
    ) {
        let got = unsafe { f(black_box(k), black_box(a), black_box(idx), black_box(b)) };
        let want = models(k, a, idx, b);
        for (op, (g, w)) in got.iter().zip(&want).enumerate() {
            assert_eq!(g, w, "{what} op {op} k={k:#x} a={a:x?} idx={idx:x?} b={b:x?}");
            mix(digest, g);
        }
    }

    pub fn run() {
        let emulated = std::env::args().any(|a| a == "--emulated");
        let vbmi = is_x86_feature_detected!("avx512vbmi");
        let has512 = emulated || vbmi;
        let has_vl = emulated || (vbmi && is_x86_feature_detected!("avx512vl"));
        if !(has512 || has_vl) {
            println!("vbmi: skipped");
            return;
        }
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let mut digest = 0xcbf2_9ce4_8422_2325u64;
        let mut checked = 0;
        for n in 0..300 {
            let mut bytes = || -> [u8; 64] { from_fn(|_| next() as u8) };
            let (a, mut idx, b) = (bytes(), bytes(), bytes());
            // Now and then indices that stay in the first table or in range.
            if n % 5 == 0 {
                idx = idx.map(|i| i & 0x3f);
            }
            let k = next();
            if has512 {
                check("512", vbmi512, k, a, idx, b, &mut digest);
                let got = unsafe { vbmi_shuffle_four_planes(black_box(a), black_box(b)) };
                let want = from_fn(|i| match i % 4 {
                    0 => a[i / 4],
                    1 => a[32 + i / 4],
                    2 => b[i / 4],
                    _ => b[32 + i / 4],
                });
                assert_eq!(got, want, "four-plane byte shuffle");
                mix(&mut digest, &got);
                checked += OPS + 1;
            }
            if has_vl {
                let half = |v: [u8; 64]| -> [u8; 32] { v[..32].try_into().unwrap() };
                let quarter = |v: [u8; 64]| -> [u8; 16] { v[..16].try_into().unwrap() };
                check("256", vbmi256, k, half(a), half(idx), half(b), &mut digest);
                check("128", vbmi128, k, quarter(a), quarter(idx), quarter(b), &mut digest);
                checked += 2 * OPS;
            }
        }
        if has_vl {
            let a: [f32; 8] = from_fn(|i| i as f32 + 0.5);
            let b: [f32; 8] = from_fn(|i| -(i as f32) - 100.25);
            check_slide::<0>(a, b, &mut digest);
            check_slide::<1>(a, b, &mut digest);
            check_slide::<3>(a, b, &mut digest);
            check_slide::<4>(a, b, &mut digest);
            check_slide::<7>(a, b, &mut digest);
            checked += 5;
        }
        println!(
            "vbmi: 512={} vl={} checked={checked} digest={digest:016x}",
            u8::from(has512),
            u8::from(has_vl)
        );
    }
}

fn main() {
    #[cfg(target_arch = "x86_64")]
    x86::run();
}
