// AVX-VNNI, AVX-VNNI-INT8, AVX-VNNI-INT16 and AVX512-VNNI dot products
// (`_mm*_dp*_epi32`) against a scalar model of the SDM pseudo-code. Forge
// lowers 128-/256-bit `dpbusd` natively with VEX `vpdpbusd` when `avxvnni` is
// enabled, so that form only runs when `avxvnni` is detected; the remaining
// forms are emulated, so `--emulated` runs them whatever the CPU has (its
// default build still needs AVX-512F for the `zmm` registers of the 512-bit
// forms, its `FORGE_NO_V512=1` build nothing); otherwise each group only runs
// when the CPU has the feature.
#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::{arch::x86_64::*, hint::black_box};

    /// `elem` is 1 (bytes) or 2 (words); `sa`/`sb` the operand signedness.
    fn model(
        src: &[u8],
        a: &[u8],
        b: &[u8],
        elem: usize,
        sa: bool,
        sb: bool,
        sat: bool,
    ) -> Vec<u8> {
        let get = |v: &[u8], i: usize, signed: bool| -> i64 {
            match (elem, signed) {
                (1, true) => v[i] as i8 as i64,
                (1, false) => v[i] as i64,
                (_, true) => i16::from_le_bytes([v[i], v[i + 1]]) as i64,
                (_, false) => u16::from_le_bytes([v[i], v[i + 1]]) as i64,
            }
        };
        let unsigned = !sa && !sb;
        let mut out = Vec::new();
        for lane in 0..src.len() / 4 {
            let s = u32::from_le_bytes(src[4 * lane..4 * lane + 4].try_into().unwrap());
            let mut sum = if unsigned { s as i64 } else { s as i32 as i64 };
            for k in (0..4).step_by(elem) {
                sum += get(a, 4 * lane + k, sa) * get(b, 4 * lane + k, sb);
            }
            if sat {
                sum = if unsigned {
                    sum.clamp(0, u32::MAX as i64)
                } else {
                    sum.clamp(i32::MIN as i64, i32::MAX as i64)
                };
            }
            out.extend_from_slice(&(sum as u32).to_le_bytes());
        }
        out
    }

    fn data(seed: u64, n: usize) -> Vec<u8> {
        let mut s = seed;
        (0..n)
            .map(|i| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                // Extreme values often enough to reach the saturation bounds.
                match (s >> 40) % 8 {
                    0 => 0x80,
                    1 => 0x7f,
                    2 => 0xff,
                    3 if i % 4 == 3 => 0x7f,
                    _ => s as u8,
                }
            })
            .collect()
    }

    type Op128 = unsafe fn(__m128i, __m128i, __m128i) -> __m128i;
    type Op256 = unsafe fn(__m256i, __m256i, __m256i) -> __m256i;
    type Op512 = unsafe fn(__m512i, __m512i, __m512i) -> __m512i;

    // (name, feature group, element size, a signed, b signed, saturating)
    #[rustfmt::skip]
    const FORMS: [(&str, usize, usize, bool, bool, bool); 16] = [
        ("dpbusd", 0, 1, false, true, false), ("dpbusds", 0, 1, false, true, true),
        ("dpwssd", 0, 2, true, true, false), ("dpwssds", 0, 2, true, true, true),
        ("dpbssd", 1, 1, true, true, false), ("dpbssds", 1, 1, true, true, true),
        ("dpbsud", 1, 1, true, false, false), ("dpbsuds", 1, 1, true, false, true),
        ("dpbuud", 1, 1, false, false, false), ("dpbuuds", 1, 1, false, false, true),
        ("dpwsud", 2, 2, true, false, false), ("dpwsuds", 2, 2, true, false, true),
        ("dpwusd", 2, 2, false, true, false), ("dpwusds", 2, 2, false, true, true),
        ("dpwuud", 2, 2, false, false, false), ("dpwuuds", 2, 2, false, false, true),
    ];

    #[rustfmt::skip]
    fn ops() -> [(Op128, Op256); 16] {
        [
            (_mm_dpbusd_avx_epi32, _mm256_dpbusd_avx_epi32), (_mm_dpbusds_avx_epi32, _mm256_dpbusds_avx_epi32),
            (_mm_dpwssd_avx_epi32, _mm256_dpwssd_avx_epi32), (_mm_dpwssds_avx_epi32, _mm256_dpwssds_avx_epi32),
            (_mm_dpbssd_epi32, _mm256_dpbssd_epi32), (_mm_dpbssds_epi32, _mm256_dpbssds_epi32),
            (_mm_dpbsud_epi32, _mm256_dpbsud_epi32), (_mm_dpbsuds_epi32, _mm256_dpbsuds_epi32),
            (_mm_dpbuud_epi32, _mm256_dpbuud_epi32), (_mm_dpbuuds_epi32, _mm256_dpbuuds_epi32),
            (_mm_dpwsud_epi32, _mm256_dpwsud_epi32), (_mm_dpwsuds_epi32, _mm256_dpwsuds_epi32),
            (_mm_dpwusd_epi32, _mm256_dpwusd_epi32), (_mm_dpwusds_epi32, _mm256_dpwusds_epi32),
            (_mm_dpwuud_epi32, _mm256_dpwuud_epi32), (_mm_dpwuuds_epi32, _mm256_dpwuuds_epi32),
        ]
    }

    #[target_feature(enable = "avx512vnni,avx512f")]
    unsafe fn run512(op: Op512, s: &[u8], a: &[u8], b: &[u8]) -> [u8; 64] {
        let ld = |v: &[u8]| _mm512_loadu_si512(v.as_ptr().cast());
        std::mem::transmute(op(ld(s), ld(a), ld(b)))
    }

    pub fn run() {
        let emulated = std::env::args().any(|a| a == "--emulated");
        let has_avxvnni = is_x86_feature_detected!("avxvnni");
        let groups = [
            emulated || has_avxvnni,
            emulated || is_x86_feature_detected!("avxvnniint8"),
            emulated || is_x86_feature_detected!("avxvnniint16"),
            emulated || (is_x86_feature_detected!("avx512vnni") && is_x86_feature_detected!("avx512f")),
        ];
        let mut checked = 0;
        for (&(name, group, elem, sa, sb, sat), (op128, op256)) in FORMS.iter().zip(ops()) {
            if !groups[group] || (group == 0 && name == "dpbusd" && !has_avxvnni) {
                continue;
            }
            for seed in 1..40u64 {
                let (s, a, b) = (
                    data(seed, 32),
                    data(seed * 77 + 5, 32),
                    data(seed * 31 + 9, 32),
                );
                let (s, a, b) = (black_box(s), black_box(a), black_box(b));
                let want = model(&s, &a, &b, elem, sa, sb, sat);
                let r: [u8; 16] = unsafe {
                    let ld = |v: &[u8]| _mm_loadu_si128(v.as_ptr().cast());
                    std::mem::transmute(op128(ld(&s), ld(&a), ld(&b)))
                };
                assert_eq!(&r[..], &want[..16], "{name} 128 seed {seed}");
                let r: [u8; 32] = unsafe {
                    let ld = |v: &[u8]| _mm256_loadu_si256(v.as_ptr().cast());
                    std::mem::transmute(op256(ld(&s), ld(&a), ld(&b)))
                };
                assert_eq!(&r[..], &want[..], "{name} 256 seed {seed}");
                checked += 12;
            }
        }
        if groups[3] {
            let ops512: [Op512; 4] = [
                _mm512_dpbusd_epi32,
                _mm512_dpbusds_epi32,
                _mm512_dpwssd_epi32,
                _mm512_dpwssds_epi32,
            ];
            for (&(name, _, elem, sa, sb, sat), op512) in FORMS[..4].iter().zip(ops512) {
                for seed in 1..40u64 {
                    let (s, a, b) = (
                        data(seed, 64),
                        data(seed * 77 + 5, 64),
                        data(seed * 31 + 9, 64),
                    );
                    let (s, a, b) = (black_box(s), black_box(a), black_box(b));
                    let want = model(&s, &a, &b, elem, sa, sb, sat);
                    let r = unsafe { run512(op512, &s, &a, &b) };
                    assert_eq!(&r[..], &want[..], "{name} 512 seed {seed}");
                    checked += 16;
                }
            }
        }
        println!("vnni {groups:?}: {checked} dwords ok");
    }
}

fn main() {
    #[cfg(target_arch = "x86_64")]
    x86::run();
}
