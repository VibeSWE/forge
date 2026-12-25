// The x86-64 extensions Forge exposes to run-time detection by default
// (CMPXCHG16B, MOVBE, RDRAND, RDSEED, ADX, ERMSB, F16C, GFNI, VAES and
// AVX-VNNI): each `core::arch` intrinsic (or, without one, the instruction in
// inline assembly) runs behind `is_x86_feature_detected!`, and the program
// prints what it detected and a digest of every result, which must be the
// same with LLVM and with Forge.
//
// Forge lowers 128-/256-bit AVX-VNNI `dpbusd` natively (VEX `vpdpbusd`) and
// emulates the remaining VNNI forms (including AVX512-VNNI). When the CPU has
// AVX-VNNI both LLVM and Forge run `avxvnni` directly; when the CPU lacks
// AVX-VNNI but has AVX512-VNNI and AVX512VL (e.g. AMD Zen 4), LLVM detects
// those and runs `avx512vnni_vl`, while Forge masks AVX512-VNNI so
// `--emulated` selects the emulated `avx512vnni_vl` path so both print one
// digest without executing VEX `vpdpbusd`.
#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;
    use std::hint::black_box;
    use std::mem::transmute;

    struct Digest(u64);

    impl Digest {
        fn bytes(&mut self, bytes: &[u8]) {
            for &b in bytes {
                self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
            }
        }
        fn val<T: Copy>(&mut self, v: T) {
            let bytes = unsafe { std::slice::from_raw_parts((&v as *const T).cast::<u8>(), size_of::<T>()) };
            self.bytes(bytes);
        }
    }

    fn digest() -> Digest {
        Digest(0xcbf2_9ce4_8422_2325)
    }

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn fill<const N: usize>(&mut self) -> [u8; N] {
            let mut out = [0; N];
            for chunk in out.chunks_mut(8) {
                let v = self.next().to_le_bytes();
                chunk.copy_from_slice(&v[..chunk.len()]);
            }
            out
        }
    }

    // ------------------------------------------------------------ ADX

    /// `a + b + c_in` over 256-bit numbers with `adcx`/`adox` intrinsics,
    /// then `sum - b - c_in` with `sbb`: carries in and out of every limb.
    #[inline(never)]
    #[target_feature(enable = "adx")]
    fn adx_u64(a: [u64; 4], b: [u64; 4], c_in: u8) -> ([u64; 4], u8, [u64; 4], u8) {
        let (mut sum, mut c) = ([0; 4], c_in);
        for i in 0..4 {
            c = _addcarryx_u64(c, a[i], b[i], &mut sum[i]);
        }
        let (mut diff, mut borrow) = ([0; 4], c_in);
        for i in 0..4 {
            borrow = _subborrow_u64(borrow, sum[i], b[i], &mut diff[i]);
        }
        (sum, c, diff, borrow)
    }

    #[inline(never)]
    #[target_feature(enable = "adx")]
    fn adx_u32(a: [u32; 4], b: [u32; 4], c_in: u8) -> ([u32; 4], u8) {
        let (mut sum, mut c) = ([0; 4], c_in);
        for i in 0..4 {
            c = _addcarryx_u32(c, a[i], b[i], &mut sum[i]);
        }
        (sum, c)
    }

    fn adx(rng: &mut Rng, d: &mut Digest) {
        for round in 0..64 {
            let pick = |rng: &mut Rng| match round % 4 {
                0 => u64::MAX,
                1 => 0,
                _ => rng.next(),
            };
            let a = [pick(rng), rng.next(), pick(rng), rng.next()];
            let b = [rng.next(), pick(rng), rng.next(), pick(rng)];
            // A carry in of 2 or 255 counts as 1, as `adcx` sees it.
            let c_in = [0u8, 1, 2, 255][round % 4];
            let (sum, c, diff, borrow) = unsafe { adx_u64(black_box(a), black_box(b), black_box(c_in)) };
            assert_eq!((diff, borrow), (a, c), "subtracting b again gives a back, with the carry as borrow");
            d.val(sum);
            d.val(c);
            let a32 = a.map(|v| v as u32);
            let b32 = b.map(|v| (v >> 32) as u32);
            let (sum32, c32) = unsafe { adx_u32(black_box(a32), black_box(b32), black_box(c_in)) };
            d.val(sum32);
            d.val(c32);
        }
    }

    // ------------------------------------------------------- CMPXCHG16B

    /// `lock cmpxchg16b`, written as `portable-atomic` does.
    #[inline(never)]
    #[target_feature(enable = "cmpxchg16b")]
    unsafe fn cas128(dst: *mut u128, old: u128, new: u128) -> (u128, bool) {
        let (prev_lo, prev_hi): (u64, u64);
        let ok: u8;
        unsafe {
            std::arch::asm!(
                "xchg {rbx_tmp}, rbx",
                "lock cmpxchg16b xmmword ptr [{dst}]",
                "sete {ok}",
                "mov rbx, {rbx_tmp}",
                dst = in(reg) dst,
                rbx_tmp = inout(reg) new as u64 => _,
                ok = out(reg_byte) ok,
                in("rcx") (new >> 64) as u64,
                inout("rax") old as u64 => prev_lo,
                inout("rdx") (old >> 64) as u64 => prev_hi,
                options(nostack),
            );
        }
        ((u128::from(prev_hi) << 64) | u128::from(prev_lo), ok != 0)
    }

    fn cmpxchg16b(rng: &mut Rng, d: &mut Digest) {
        #[repr(align(16))]
        struct Cell(u128);
        let mut cell = Cell(0);
        for _ in 0..32 {
            let cur = cell.0;
            let new = (u128::from(rng.next()) << 64) | u128::from(rng.next());
            let wrong = cur ^ (1 << (rng.next() % 128));
            let miss = unsafe { cas128(&mut cell.0, black_box(wrong), new) };
            assert_eq!(miss, (cur, false), "failed compare-exchange returns the current value");
            let hit = unsafe { cas128(&mut cell.0, black_box(cur), new) };
            assert_eq!(hit, (cur, true), "compare-exchange succeeds");
            assert_eq!(cell.0, new);
            d.val(miss.0);
            d.val(hit.0);
        }
    }

    // ---------------------------------------------------------- MOVBE

    #[inline(never)]
    #[target_feature(enable = "movbe")]
    unsafe fn movbe(src: &[u8; 16], dst: &mut [u8; 16]) -> (u16, u32, u64) {
        let (w, l, q): (u16, u32, u64);
        unsafe {
            std::arch::asm!(
                "movbe {w:x}, word ptr [{src}]",
                "movbe {l:e}, dword ptr [{src} + 2]",
                "movbe {q}, qword ptr [{src} + 6]",
                "movbe word ptr [{dst}], {w:x}",
                "movbe dword ptr [{dst} + 2], {l:e}",
                "movbe qword ptr [{dst} + 6], {q}",
                src = in(reg) src.as_ptr(),
                dst = in(reg) dst.as_mut_ptr(),
                w = out(reg) w,
                l = out(reg) l,
                q = out(reg) q,
                options(nostack, preserves_flags),
            );
        }
        (w, l, q)
    }

    fn movbe_test(rng: &mut Rng, d: &mut Digest) {
        for _ in 0..32 {
            let src: [u8; 16] = rng.fill();
            let mut dst = [0u8; 16];
            let (w, l, q) = unsafe { movbe(black_box(&src), &mut dst) };
            assert_eq!(w, u16::from_be_bytes([src[0], src[1]]));
            assert_eq!(l, u32::from_be_bytes(src[2..6].try_into().unwrap()));
            assert_eq!(q, u64::from_be_bytes(src[6..14].try_into().unwrap()));
            assert_eq!(dst[..14], src[..14], "a big-endian store undoes a big-endian load");
            d.val(w);
            d.val(l);
            d.val(q);
            d.val(_bswap(l as i32));
            d.val(_bswap64(q as i64));
        }
    }

    // ---------------------------------------------------------- ERMSB

    /// ERMSB adds no instruction: it makes `rep movsb` fast.
    #[inline(never)]
    unsafe fn rep_movsb(dst: *mut u8, src: *const u8, len: usize) {
        unsafe {
            std::arch::asm!(
                "rep movsb",
                inout("rdi") dst => _,
                inout("rsi") src => _,
                inout("rcx") len => _,
                options(nostack, preserves_flags),
            );
        }
    }

    fn ermsb(rng: &mut Rng, d: &mut Digest) {
        let src: [u8; 512] = rng.fill();
        for len in [0usize, 1, 7, 16, 63, 64, 255, 511] {
            let mut dst = [0xa5u8; 512];
            let offset = (rng.next() % 2) as usize;
            unsafe { rep_movsb(dst.as_mut_ptr().add(offset), black_box(src.as_ptr()), len) };
            assert_eq!(dst[offset..offset + len], src[..len]);
            assert!(dst[offset + len..].iter().all(|&b| b == 0xa5));
            d.bytes(&dst);
        }
    }

    // ------------------------------------------------- RDRAND, RDSEED

    /// Each `_rd*_step` succeeds within a few tries and, when it does,
    /// writes a value; the values themselves are random, so only their
    /// success is part of the digest.
    #[inline(never)]
    #[target_feature(enable = "rdrand")]
    fn rdrand() -> [bool; 3] {
        let mut ok = [false; 3];
        let mut seen = std::collections::HashSet::new();
        for _ in 0..100 {
            let (mut w, mut l, mut q) = (0u16, 0u32, 0u64);
            ok[0] |= _rdrand16_step(&mut w) == 1;
            ok[1] |= _rdrand32_step(&mut l) == 1;
            if _rdrand64_step(&mut q) == 1 {
                ok[2] = true;
                seen.insert(q);
            }
        }
        assert!(seen.len() > 1, "rdrand64 returns the same value: {seen:?}");
        ok
    }

    #[inline(never)]
    #[target_feature(enable = "rdseed")]
    fn rdseed() -> [bool; 3] {
        let mut ok = [false; 3];
        let mut seen = std::collections::HashSet::new();
        for _ in 0..1000 {
            let (mut w, mut l, mut q) = (0u16, 0u32, 0u64);
            ok[0] |= _rdseed16_step(&mut w) == 1;
            ok[1] |= _rdseed32_step(&mut l) == 1;
            if _rdseed64_step(&mut q) == 1 {
                ok[2] = true;
                seen.insert(q);
            }
        }
        assert!(seen.len() > 1, "rdseed64 returns the same value: {seen:?}");
        ok
    }

    // ----------------------------------------------------------- F16C

    #[inline(never)]
    #[target_feature(enable = "f16c")]
    fn f16c_convert(x: [f32; 8], h: [u16; 8]) -> ([[u16; 8]; 8], [u32; 8], [u32; 4]) {
        unsafe {
            let x4: __m128 = transmute::<[f32; 4], _>(x[..4].try_into().unwrap());
            let x8: __m256 = transmute(x);
            let h: __m128i = transmute(h);
            let narrow = [
                transmute(_mm_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(x4)),
                transmute(_mm_cvtps_ph::<_MM_FROUND_TO_NEG_INF>(x4)),
                transmute(_mm_cvtps_ph::<_MM_FROUND_TO_POS_INF>(x4)),
                transmute(_mm_cvtps_ph::<_MM_FROUND_TO_ZERO>(x4)),
                transmute(_mm_cvtps_ph::<_MM_FROUND_CUR_DIRECTION>(x4)),
                transmute(_mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(x8)),
                transmute(_mm256_cvtps_ph::<_MM_FROUND_TO_ZERO>(x8)),
                transmute(_mm256_cvtps_ph::<_MM_FROUND_CUR_DIRECTION>(x8)),
            ];
            (narrow, transmute(_mm256_cvtph_ps(h)), transmute(_mm_cvtph_ps(h)))
        }
    }

    fn f16c(rng: &mut Rng, d: &mut Digest) {
        let specials = [
            0.0f32, -0.0, 1.0, -2.5, 65504.0, 65520.0, 1e9, -1e9, 5.96e-8, 2.9e-8, 6.1e-5, 1e-40,
            f32::INFINITY, f32::NEG_INFINITY, f32::NAN, f32::from_bits(0x7f80_0001),
        ];
        for round in 0..64 {
            let x: [f32; 8] = if round < 2 {
                specials[round * 8..round * 8 + 8].try_into().unwrap()
            } else {
                // Every exponent on odd rounds; on even ones, those around
                // the binary16 range (normal, subnormal, overflow).
                std::array::from_fn(|_| {
                    let bits = rng.next() as u32;
                    let exp = if round % 2 == 0 { 95 + (bits >> 23) % 40 } else { (bits >> 23) & 0xff };
                    f32::from_bits((bits & 0x807f_ffff) | (exp << 23))
                })
            };
            let h: [u16; 8] = if round == 0 {
                [0, 0x8000, 0x0001, 0x7d55, 0x7c00, 0xfc00, 0x7e01, 0x03ff]
            } else {
                std::array::from_fn(|_| rng.next() as u16)
            };
            let (narrow, wide, wide4) = unsafe { f16c_convert(black_box(x), black_box(h)) };
            assert_eq!(wide[..4], wide4, "_mm_cvtph_ps is the low half of _mm256_cvtph_ps");
            if round == 0 {
                // A signaling NaN comes out quiet, payload kept.
                assert_eq!(wide4[3], 0x7fea_a000, "_mm_cvtph_ps(0x7d55)");
                assert_eq!(&wide[4..], &[0x7f80_0000, 0xff80_0000, 0x7fc0_2000, 0x387f_c000]);
            }
            d.val(narrow);
            d.val(wide);
        }
    }

    // ----------------------------------------------------------- GFNI

    type V512 = [u8; 64];

    #[inline(never)]
    #[target_feature(enable = "gfni")]
    fn gfni128(a: V512, b: V512) -> [[u8; 16]; 3] {
        unsafe {
            let x: __m128i = transmute::<[u8; 16], _>(a[..16].try_into().unwrap());
            let y: __m128i = transmute::<[u8; 16], _>(b[..16].try_into().unwrap());
            [
                transmute(_mm_gf2p8mul_epi8(x, y)),
                transmute(_mm_gf2p8affine_epi64_epi8::<0x63>(x, y)),
                transmute(_mm_gf2p8affineinv_epi64_epi8::<0x05>(x, y)),
            ]
        }
    }

    #[inline(never)]
    #[target_feature(enable = "gfni,avx")]
    fn gfni256(a: V512, b: V512) -> [[u8; 32]; 3] {
        unsafe {
            let x: __m256i = transmute::<[u8; 32], _>(a[..32].try_into().unwrap());
            let y: __m256i = transmute::<[u8; 32], _>(b[..32].try_into().unwrap());
            [
                transmute(_mm256_gf2p8mul_epi8(x, y)),
                transmute(_mm256_gf2p8affine_epi64_epi8::<0x00>(x, y)),
                transmute(_mm256_gf2p8affineinv_epi64_epi8::<0xff>(x, y)),
            ]
        }
    }

    #[inline(never)]
    #[target_feature(enable = "gfni,avx512f")]
    fn gfni512(a: V512, b: V512) -> [V512; 3] {
        unsafe {
            let (x, y): (__m512i, __m512i) = (transmute(a), transmute(b));
            [
                transmute(_mm512_gf2p8mul_epi8(x, y)),
                transmute(_mm512_gf2p8affine_epi64_epi8::<0x1f>(x, y)),
                transmute(_mm512_gf2p8affineinv_epi64_epi8::<0x80>(x, y)),
            ]
        }
    }

    #[inline(never)]
    #[target_feature(enable = "gfni,avx512bw,avx512f")]
    fn gfni512_mask(a: V512, b: V512, src: V512, k: u64) -> [V512; 6] {
        unsafe {
            let (x, y, s): (__m512i, __m512i, __m512i) = (transmute(a), transmute(b), transmute(src));
            [
                transmute(_mm512_mask_gf2p8mul_epi8(s, k, x, y)),
                transmute(_mm512_maskz_gf2p8mul_epi8(k, x, y)),
                transmute(_mm512_mask_gf2p8affine_epi64_epi8::<0x63>(s, k, x, y)),
                transmute(_mm512_maskz_gf2p8affine_epi64_epi8::<0x63>(k, x, y)),
                transmute(_mm512_mask_gf2p8affineinv_epi64_epi8::<0x11>(s, k, x, y)),
                transmute(_mm512_maskz_gf2p8affineinv_epi64_epi8::<0x11>(k, x, y)),
            ]
        }
    }

    #[inline(never)]
    #[target_feature(enable = "gfni,avx512bw,avx512vl")]
    fn gfni_vl_mask(a: V512, b: V512, src: V512, k: u64) -> ([[u8; 16]; 6], [[u8; 32]; 6]) {
        unsafe {
            let x: __m128i = transmute::<[u8; 16], _>(a[..16].try_into().unwrap());
            let y: __m128i = transmute::<[u8; 16], _>(b[..16].try_into().unwrap());
            let s: __m128i = transmute::<[u8; 16], _>(src[..16].try_into().unwrap());
            let k16 = k as u16;
            let narrow = [
                transmute(_mm_mask_gf2p8mul_epi8(s, k16, x, y)),
                transmute(_mm_maskz_gf2p8mul_epi8(k16, x, y)),
                transmute(_mm_mask_gf2p8affine_epi64_epi8::<0x63>(s, k16, x, y)),
                transmute(_mm_maskz_gf2p8affine_epi64_epi8::<0x63>(k16, x, y)),
                transmute(_mm_mask_gf2p8affineinv_epi64_epi8::<0x11>(s, k16, x, y)),
                transmute(_mm_maskz_gf2p8affineinv_epi64_epi8::<0x11>(k16, x, y)),
            ];
            let x: __m256i = transmute::<[u8; 32], _>(a[32..].try_into().unwrap());
            let y: __m256i = transmute::<[u8; 32], _>(b[32..].try_into().unwrap());
            let s: __m256i = transmute::<[u8; 32], _>(src[32..].try_into().unwrap());
            let k32 = (k >> 32) as u32;
            let wide = [
                transmute(_mm256_mask_gf2p8mul_epi8(s, k32, x, y)),
                transmute(_mm256_maskz_gf2p8mul_epi8(k32, x, y)),
                transmute(_mm256_mask_gf2p8affine_epi64_epi8::<0x63>(s, k32, x, y)),
                transmute(_mm256_maskz_gf2p8affine_epi64_epi8::<0x63>(k32, x, y)),
                transmute(_mm256_mask_gf2p8affineinv_epi64_epi8::<0x11>(s, k32, x, y)),
                transmute(_mm256_maskz_gf2p8affineinv_epi64_epi8::<0x11>(k32, x, y)),
            ];
            (narrow, wide)
        }
    }

    /// The GFNI forms run (128-bit, 256-bit, 512-bit, 512-bit masked, VL
    /// masked) and the digest of their results.
    fn gfni(rng: &mut Rng, d: &mut Digest) -> [bool; 5] {
        let ran = [
            true,
            is_x86_feature_detected!("avx"),
            is_x86_feature_detected!("avx512f"),
            is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512f"),
            is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vl"),
        ];
        for _ in 0..32 {
            let (a, b, src): (V512, V512, V512) = (rng.fill(), rng.fill(), rng.fill());
            let k = rng.next();
            let (a, b, src, k) = (black_box(a), black_box(b), black_box(src), black_box(k));
            d.val(unsafe { gfni128(a, b) });
            if ran[1] {
                d.val(unsafe { gfni256(a, b) });
            }
            if ran[2] {
                d.val(unsafe { gfni512(a, b) });
            }
            if ran[3] {
                d.val(unsafe { gfni512_mask(a, b, src, k) });
            }
            if ran[4] {
                d.val(unsafe { gfni_vl_mask(a, b, src, k) });
            }
        }
        ran
    }

    // ----------------------------------------------------------- VAES

    #[inline(never)]
    #[target_feature(enable = "vaes")]
    fn vaes256(a: V512, k: V512) -> [[u8; 32]; 4] {
        unsafe {
            let x: __m256i = transmute::<[u8; 32], _>(a[..32].try_into().unwrap());
            let y: __m256i = transmute::<[u8; 32], _>(k[..32].try_into().unwrap());
            [
                transmute(_mm256_aesenc_epi128(x, y)),
                transmute(_mm256_aesenclast_epi128(x, y)),
                transmute(_mm256_aesdec_epi128(x, y)),
                transmute(_mm256_aesdeclast_epi128(x, y)),
            ]
        }
    }

    #[inline(never)]
    #[target_feature(enable = "vaes,avx512f")]
    fn vaes512(a: V512, k: V512) -> [V512; 4] {
        unsafe {
            let (x, y): (__m512i, __m512i) = (transmute(a), transmute(k));
            [
                transmute(_mm512_aesenc_epi128(x, y)),
                transmute(_mm512_aesenclast_epi128(x, y)),
                transmute(_mm512_aesdec_epi128(x, y)),
                transmute(_mm512_aesdeclast_epi128(x, y)),
            ]
        }
    }

    /// Ten rounds of AES-128 on two blocks at once with `vaesenc`, against
    /// FIPS-197 C.1, whose round keys come from AES-NI.
    #[inline(never)]
    #[target_feature(enable = "vaes,aes")]
    fn vaes_fips197() -> [u8; 32] {
        unsafe {
            let mut rk = [_mm_setzero_si128(); 11];
            rk[0] = _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
            macro_rules! expand {
                ($i:expr, $rcon:expr) => {{
                    let k = rk[$i - 1];
                    let a = _mm_shuffle_epi32::<0xff>(_mm_aeskeygenassist_si128::<$rcon>(k));
                    let k = _mm_xor_si128(k, _mm_slli_si128::<4>(k));
                    let k = _mm_xor_si128(k, _mm_slli_si128::<8>(k));
                    rk[$i] = _mm_xor_si128(k, a);
                }};
            }
            expand!(1, 0x01);
            expand!(2, 0x02);
            expand!(3, 0x04);
            expand!(4, 0x08);
            expand!(5, 0x10);
            expand!(6, 0x20);
            expand!(7, 0x40);
            expand!(8, 0x80);
            expand!(9, 0x1b);
            expand!(10, 0x36);
            let plain = _mm_setr_epi8(0, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, -0x78, -0x67, -0x56, -0x45, -0x34, -0x23, -0x12, -1);
            let wide = |k: __m128i| _mm256_set_m128i(k, k);
            let mut s = _mm256_xor_si256(_mm256_set_m128i(plain, plain), wide(rk[0]));
            for k in &rk[1..10] {
                s = _mm256_aesenc_epi128(s, wide(*k));
            }
            transmute(_mm256_aesenclast_epi128(s, wide(rk[10])))
        }
    }

    fn vaes(rng: &mut Rng, d: &mut Digest) -> [bool; 2] {
        let cipher = [0x69, 0xc4, 0xe0, 0xd8, 0x6a, 0x7b, 0x04, 0x30, 0xd8, 0xcd, 0xb7, 0x80, 0x70, 0xb4, 0xc5, 0x5a];
        let two = unsafe { vaes_fips197() };
        assert_eq!((&two[..16], &two[16..]), (&cipher[..], &cipher[..]), "FIPS-197 C.1 with vaesenc");
        let ran = [true, is_x86_feature_detected!("avx512f")];
        for _ in 0..32 {
            let (a, k): (V512, V512) = (rng.fill(), rng.fill());
            d.val(unsafe { vaes256(black_box(a), black_box(k)) });
            if ran[1] {
                d.val(unsafe { vaes512(black_box(a), black_box(k)) });
            }
        }
        ran
    }

    // -------------------------------------------------------- AVX-VNNI

    type Vnni = ([[i32; 4]; 4], [[i32; 8]; 4]);

    #[inline(never)]
    #[target_feature(enable = "avxvnni")]
    fn avxvnni(src: V512, a: V512, b: V512) -> Vnni {
        unsafe {
            let s: __m128i = transmute::<[u8; 16], _>(src[..16].try_into().unwrap());
            let x: __m128i = transmute::<[u8; 16], _>(a[..16].try_into().unwrap());
            let y: __m128i = transmute::<[u8; 16], _>(b[..16].try_into().unwrap());
            let narrow = [
                transmute(_mm_dpbusd_avx_epi32(s, x, y)),
                transmute(_mm_dpbusds_avx_epi32(s, x, y)),
                transmute(_mm_dpwssd_avx_epi32(s, x, y)),
                transmute(_mm_dpwssds_avx_epi32(s, x, y)),
            ];
            let s: __m256i = transmute::<[u8; 32], _>(src[32..].try_into().unwrap());
            let x: __m256i = transmute::<[u8; 32], _>(a[32..].try_into().unwrap());
            let y: __m256i = transmute::<[u8; 32], _>(b[32..].try_into().unwrap());
            let wide = [
                transmute(_mm256_dpbusd_avx_epi32(s, x, y)),
                transmute(_mm256_dpbusds_avx_epi32(s, x, y)),
                transmute(_mm256_dpwssd_avx_epi32(s, x, y)),
                transmute(_mm256_dpwssds_avx_epi32(s, x, y)),
            ];
            (narrow, wide)
        }
    }

    /// The same dot products with AVX512-VNNI and AVX512VL (`EVEX`).
    #[inline(never)]
    #[target_feature(enable = "avx512vnni,avx512vl")]
    fn avx512vnni_vl(src: V512, a: V512, b: V512) -> Vnni {
        unsafe {
            let s: __m128i = transmute::<[u8; 16], _>(src[..16].try_into().unwrap());
            let x: __m128i = transmute::<[u8; 16], _>(a[..16].try_into().unwrap());
            let y: __m128i = transmute::<[u8; 16], _>(b[..16].try_into().unwrap());
            let narrow = [
                transmute(_mm_dpbusd_epi32(s, x, y)),
                transmute(_mm_dpbusds_epi32(s, x, y)),
                transmute(_mm_dpwssd_epi32(s, x, y)),
                transmute(_mm_dpwssds_epi32(s, x, y)),
            ];
            let s: __m256i = transmute::<[u8; 32], _>(src[32..].try_into().unwrap());
            let x: __m256i = transmute::<[u8; 32], _>(a[32..].try_into().unwrap());
            let y: __m256i = transmute::<[u8; 32], _>(b[32..].try_into().unwrap());
            let wide = [
                transmute(_mm256_dpbusd_epi32(s, x, y)),
                transmute(_mm256_dpbusds_epi32(s, x, y)),
                transmute(_mm256_dpwssd_epi32(s, x, y)),
                transmute(_mm256_dpwssds_epi32(s, x, y)),
            ];
            (narrow, wide)
        }
    }

    /// Dword `i` of `src` plus the four byte (or two word) products of dword
    /// `i` of `a` (unsigned bytes, signed words) and `b` (signed), the `s`
    /// forms saturated: `vpdpbusd[s]` and `vpdpwssd[s]`.
    fn vnni_model(src: &[u8], a: &[u8], b: &[u8]) -> Vec<[i32; 4]> {
        let lanes = src.len() / 4;
        let mut out = vec![[0; 4]; lanes];
        for i in 0..lanes {
            let s = i64::from(i32::from_le_bytes(src[4 * i..4 * i + 4].try_into().unwrap()));
            let busd: i64 = (0..4).map(|j| i64::from(a[4 * i + j]) * i64::from(b[4 * i + j] as i8)).sum();
            let word = |v: &[u8], j: usize| i64::from(i16::from_le_bytes([v[4 * i + 2 * j], v[4 * i + 2 * j + 1]]));
            let wssd: i64 = (0..2).map(|j| word(a, j) * word(b, j)).sum();
            let sat = |v: i64| v.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
            out[i] = [(s + busd) as i32, sat(s + busd), (s + wssd) as i32, sat(s + wssd)];
        }
        out
    }

    fn check_vnni(r: &Vnni, src: &V512, a: &V512, b: &V512) {
        let narrow = vnni_model(&src[..16], &a[..16], &b[..16]);
        let wide = vnni_model(&src[32..], &a[32..], &b[32..]);
        for form in 0..4 {
            for lane in 0..4 {
                assert_eq!(r.0[form][lane], narrow[lane][form], "128-bit form {form}, lane {lane}");
            }
            for lane in 0..8 {
                assert_eq!(r.1[form][lane], wide[lane][form], "256-bit form {form}, lane {lane}");
            }
        }
    }

    /// Which implementation ran (`avxvnni`, `avx512vnni-emulated`, `avx512vnni`
    /// or none) and the digest of the results.
    fn vnni(rng: &mut Rng, d: &mut Digest, emulated: bool) -> &'static str {
        let path = if is_x86_feature_detected!("avxvnni") {
            "avxvnni"
        } else if emulated {
            "avx512vnni-emulated"
        } else if is_x86_feature_detected!("avx512vnni") && is_x86_feature_detected!("avx512vl") {
            "avx512vnni"
        } else {
            return "none";
        };
        for round in 0..64 {
            let (src, a, b): (V512, V512, V512) = if round == 0 {
                // Saturating sums: the largest products, from the largest
                // and smallest accumulators.
                let mut src = [0u8; 64];
                for (i, c) in src.chunks_mut(4).enumerate() {
                    c.copy_from_slice(&(if i % 2 == 0 { i32::MAX } else { i32::MIN }).to_le_bytes());
                }
                (src, [0xff; 64], std::array::from_fn(|i| if i % 4 < 2 { 0x7f } else { 0x80 }))
            } else {
                (rng.fill(), rng.fill(), rng.fill())
            };
            let (src, a, b) = (black_box(src), black_box(a), black_box(b));
            let r = if path == "avxvnni" { unsafe { avxvnni(src, a, b) } } else { unsafe { avx512vnni_vl(src, a, b) } };
            check_vnni(&r, &src, &a, &b);
            d.val(r);
        }
        path
    }

    pub fn run() {
        let emulated = std::env::args().any(|a| a == "--emulated");
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        let features = [
            ("cmpxchg16b", is_x86_feature_detected!("cmpxchg16b")),
            ("movbe", is_x86_feature_detected!("movbe")),
            ("rdrand", is_x86_feature_detected!("rdrand")),
            ("rdseed", is_x86_feature_detected!("rdseed")),
            ("adx", is_x86_feature_detected!("adx")),
            ("ermsb", is_x86_feature_detected!("ermsb")),
            ("f16c", is_x86_feature_detected!("f16c")),
            ("gfni", is_x86_feature_detected!("gfni")),
            ("vaes", is_x86_feature_detected!("vaes")),
            ("avxvnni", is_x86_feature_detected!("avxvnni")),
        ];
        let line: Vec<String> = features.iter().map(|(name, on)| format!("{name}={}", u8::from(*on))).collect();
        println!("detected {}", line.join(" "));
        let has = |name: &str| features.iter().any(|&(n, on)| n == name && on);

        let mut d = digest();
        if has("adx") {
            adx(&mut rng, &mut d);
        }
        println!("adx {:016x}", d.0);
        let mut d = digest();
        if has("cmpxchg16b") {
            cmpxchg16b(&mut rng, &mut d);
        }
        println!("cmpxchg16b {:016x}", d.0);
        let mut d = digest();
        if has("movbe") {
            movbe_test(&mut rng, &mut d);
        }
        println!("movbe {:016x}", d.0);
        let mut d = digest();
        if has("ermsb") {
            ermsb(&mut rng, &mut d);
        }
        println!("ermsb {:016x}", d.0);
        let rdrand_ok = if has("rdrand") { unsafe { rdrand() } } else { [false; 3] };
        let rdseed_ok = if has("rdseed") { unsafe { rdseed() } } else { [false; 3] };
        println!("rdrand {rdrand_ok:?} rdseed {rdseed_ok:?}");
        let mut d = digest();
        if has("f16c") {
            f16c(&mut rng, &mut d);
        }
        println!("f16c {:016x}", d.0);
        let mut d = digest();
        let ran = if has("gfni") { gfni(&mut rng, &mut d) } else { [false; 5] };
        println!("gfni {ran:?} {:016x}", d.0);
        let mut d = digest();
        let ran = if has("vaes") && is_x86_feature_detected!("aes") { vaes(&mut rng, &mut d) } else { [false; 2] };
        println!("vaes {ran:?} {:016x}", d.0);
        let mut d = digest();
        let path = vnni(&mut rng, &mut d, emulated);
        // Which path ran differs between builds; the results do not.
        eprintln!("vnni path {path}");
        println!("vnni {:016x}", d.0);
    }
}

fn main() {
    #[cfg(target_arch = "x86_64")]
    x86::run();
    #[cfg(not(target_arch = "x86_64"))]
    println!("not x86_64");
}
