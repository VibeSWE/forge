// Pairwise long adds (`vpaddl`, `vpadal`), absolute differences (`vabd`)
// and pairwise reductions (`vpadd`, `vpmax`, `vpmin`, `vpmaxnm`, `vpminnm`)
// against scalar models, on every lane width, signed and unsigned, 8- and
// 16-byte vectors. The 8-bit forms see every pair of lane values; the wider
// ones see their boundaries plus pseudo-random lanes. Each operation prints
// a hash of all its results, so the LLVM and Forge outputs also compare
// bit for bit (NaN payloads and signed zeros included).
#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::*;
    use std::hint::black_box;
    use std::mem::transmute;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    struct Hash(u64);
    impl Hash {
        fn bytes(&mut self, b: &[u8]) {
            for &x in b {
                self.0 = (self.0 ^ u64::from(x)).wrapping_mul(0x100_0000_01b3);
            }
        }
    }

    /// 16 bytes per vector: every value pair once for 8-bit lanes when
    /// `exhaustive`, then the edges of every lane width and random bytes.
    fn inputs(exhaustive: bool) -> Vec<[u8; 16]> {
        let mut out = Vec::new();
        if exhaustive {
            // Lane i of vector k of `a` is (k*16+i) / 256, of `b` its
            // remainder: across a and b that covers all 65536 byte pairs.
            for k in 0..4096u32 {
                out.push(std::array::from_fn(|i| ((k * 16 + i as u32) >> 8) as u8));
                out.push(std::array::from_fn(|i| (k * 16 + i as u32) as u8));
            }
        }
        let edges: [u64; 12] = [
            0,
            u64::MAX,
            0x8000_0000_0000_0000,
            0x7fff_ffff_ffff_ffff,
            0x8000_8000_8000_8000,
            0x7fff_7fff_7fff_7fff,
            0x8000_0000_8000_0000,
            0x7fff_ffff_7fff_ffff,
            0x8080_8080_8080_8080,
            0x7f7f_7f7f_7f7f_7f7f,
            0x0001_0001_0001_0001,
            0xffff_0000_ffff_0000,
        ];
        for &x in &edges {
            for &y in &edges {
                let mut v = [0u8; 16];
                v[..8].copy_from_slice(&x.to_le_bytes());
                v[8..].copy_from_slice(&y.to_le_bytes());
                out.push(v);
            }
        }
        let mut r = Rng(0x9e37_79b9_7f4a_7c15);
        for _ in 0..20_000 {
            let mut v = [0u8; 16];
            v[..8].copy_from_slice(&r.next().to_le_bytes());
            v[8..].copy_from_slice(&r.next().to_le_bytes());
            out.push(v);
        }
        out
    }

    fn float_inputs() -> Vec<[u8; 16]> {
        let f32s: [u32; 14] = [
            0, 0x8000_0000, 0x3f80_0000, 0xbf80_0000, 0x7f80_0000, 0xff80_0000, 0x7fc0_0000,
            0xffc1_2345, 0x7f81_2345, 0x0000_0001, 0x8000_0001, 0x7f7f_ffff, 0xff7f_ffff, 0x4049_0fdb,
        ];
        let f64s: [u64; 10] = [
            0,
            0x8000_0000_0000_0000,
            0x3ff0_0000_0000_0000,
            0x7ff0_0000_0000_0000,
            0xfff0_0000_0000_0000,
            0x7ff8_0000_0000_0000,
            0xfff8_0000_0012_3456,
            0x7ff0_0000_0012_3456,
            0x0000_0000_0000_0001,
            0xffef_ffff_ffff_ffff,
        ];
        let mut out = Vec::new();
        // All four f32 lanes and both f64 lanes walk the special values.
        for i in 0..f32s.len() {
            for j in 0..f32s.len() {
                let lanes = [f32s[i], f32s[j], f32s[(i + j) % f32s.len()], f32s[(i * 3 + 1) % f32s.len()]];
                out.push(unsafe { transmute::<[u32; 4], [u8; 16]>(lanes) });
            }
        }
        for &x in &f64s {
            for &y in &f64s {
                out.push(unsafe { transmute::<[u64; 2], [u8; 16]>([x, y]) });
            }
        }
        let mut r = Rng(0x2545_f491_4f6c_dd1d);
        for _ in 0..5_000 {
            let v = [r.next(), r.next()];
            out.push(unsafe { transmute::<[u64; 2], [u8; 16]>(v) });
        }
        out
    }

    // `$f(a, b)` on every consecutive pair of inputs; the closure gets the
    // pair as the intrinsic's argument types and returns its result.
    macro_rules! run2 {
        ($name:expr, $data:expr, $t:ty, $r:ty, $f:expr, $model:expr) => {{
            let data = $data;
            let model = $model;
            let mut h = Hash(0xcbf2_9ce4_8422_2325);
            for w in data.chunks_exact(2) {
                let a: $t = transmute::<[u8; 16], _>(w[0]);
                let b: $t = transmute::<[u8; 16], _>(w[1]);
                let r: $r = black_box($f)(black_box(a), black_box(b));
                let bytes: [u8; 16] = transmute(r);
                let expected: [u8; 16] = model(w[0], w[1]);
                assert_eq!(bytes, expected, "{} {:?} {:?}", $name, w[0], w[1]);
                h.bytes(&bytes);
            }
            println!("{} {:016x}", $name, h.0);
        }};
    }

    // Lanes as little-endian integers of `bits`.
    fn lanes(v: [u8; 16], bits: u32) -> Vec<u64> {
        let n = (bits / 8) as usize;
        v.chunks_exact(n).map(|c| c.iter().rev().fold(0u64, |acc, &b| (acc << 8) | u64::from(b))).collect()
    }
    fn signed(x: u64, bits: u32) -> i128 {
        i128::from((x << (64 - bits)) as i64 >> (64 - bits))
    }
    fn pack(ls: &[u64], bits: u32) -> [u8; 16] {
        let n = (bits / 8) as usize;
        let mut out = [0u8; 16];
        for (i, &l) in ls.iter().enumerate() {
            out[i * n..i * n + n].copy_from_slice(&l.to_le_bytes()[..n]);
        }
        out
    }
    fn mask(bits: u32) -> u64 {
        if bits == 64 { u64::MAX } else { (1 << bits) - 1 }
    }
    /// `vpaddl`/`vpadal` model: pairs of `bits` lanes of `b` widened and
    /// added (to `acc`'s lanes when given), on the low `bytes` bytes.
    fn paddl(acc: Option<[u8; 16]>, b: [u8; 16], bits: u32, sign: bool, bytes: usize) -> [u8; 16] {
        let mut b = b;
        b[bytes..].fill(0);
        let l = lanes(b, bits);
        let wide: Vec<u64> = l
            .chunks_exact(2)
            .enumerate()
            .map(|(i, p)| {
                let s = if sign { signed(p[0], bits) + signed(p[1], bits) } else { i128::from(p[0]) + i128::from(p[1]) };
                let a = acc.map_or(0, |acc| lanes(acc, bits * 2)[i]);
                ((s as u64).wrapping_add(a)) & mask(bits * 2)
            })
            .collect();
        let mut out = pack(&wide, bits * 2);
        out[bytes..].fill(0);
        out
    }
    fn abd(a: [u8; 16], b: [u8; 16], bits: u32, sign: bool, bytes: usize) -> [u8; 16] {
        let (x, y) = (lanes(a, bits), lanes(b, bits));
        let r: Vec<u64> = x
            .iter()
            .zip(&y)
            .map(|(&p, &q)| {
                let d = if sign { (signed(p, bits) - signed(q, bits)).unsigned_abs() } else { (i128::from(p) - i128::from(q)).unsigned_abs() };
                d as u64 & mask(bits)
            })
            .collect();
        let mut out = pack(&r, bits);
        out[bytes..].fill(0);
        out
    }
    /// Pairwise integer op on the concatenation of `a` and `b` (low `bytes`
    /// bytes of each).
    fn pairwise(a: [u8; 16], b: [u8; 16], bits: u32, bytes: usize, op: fn(i128, i128) -> i128, sign: bool) -> [u8; 16] {
        let mut cat = Vec::new();
        cat.extend_from_slice(&a[..bytes]);
        cat.extend_from_slice(&b[..bytes]);
        let mut cat16 = [0u8; 32];
        cat16[..cat.len()].copy_from_slice(&cat);
        let ls: Vec<u64> = lanes(cat16[..16].try_into().unwrap(), bits)
            .into_iter()
            .chain(lanes(cat16[16..].try_into().unwrap(), bits))
            .take(cat.len() * 8 / bits as usize)
            .collect();
        let v = |x: u64| if sign { signed(x, bits) } else { i128::from(x) };
        let r: Vec<u64> = ls.chunks_exact(2).map(|p| op(v(p[0]), v(p[1])) as u64 & mask(bits)).collect();
        let mut out = pack(&r, bits);
        out[bytes..].fill(0);
        out
    }

    macro_rules! paddl_all {
        ($($name:ident: $t:ty => $r:ty, $bits:expr, $sign:expr, $bytes:expr, $ex:expr;)+) => {$(
            run2!(stringify!($name), inputs($ex), $t, $r, |a: $t, _b: $t| $name(a),
                |a, _b| paddl(None, a, $bits, $sign, $bytes));
        )+};
    }
    macro_rules! padal_all {
        ($($name:ident: $acc:ty, $t:ty, $bits:expr, $sign:expr, $bytes:expr, $ex:expr;)+) => {$(
            run2!(stringify!($name), inputs($ex), $acc, $acc, |a: $acc, b: $acc| $name(a, transmute::<$acc, $t>(b)),
                |a, b| paddl(Some(a), b, $bits, $sign, $bytes));
        )+};
    }
    macro_rules! abd_all {
        ($($name:ident: $t:ty, $bits:expr, $sign:expr, $bytes:expr, $ex:expr;)+) => {$(
            run2!(stringify!($name), inputs($ex), $t, $t, |a: $t, b: $t| $name(a, b),
                |a, b| abd(a, b, $bits, $sign, $bytes));
        )+};
    }
    macro_rules! pairwise_all {
        ($($name:ident: $t:ty, $bits:expr, $sign:expr, $bytes:expr, $op:expr;)+) => {$(
            run2!(stringify!($name), inputs($bits == 8), $t, $t, |a: $t, b: $t| $name(a, b),
                |a, b| pairwise(a, b, $bits, $bytes, $op, $sign));
        )+};
    }
    macro_rules! float_pairwise {
        ($($name:ident: $t:ty;)+) => {$(
            {
                let data = float_inputs();
                let mut h = Hash(0xcbf2_9ce4_8422_2325);
                let mut first = None;
                for w in data.chunks_exact(2) {
                    let a: $t = transmute::<[u8; 16], _>(w[0]);
                    let b: $t = transmute::<[u8; 16], _>(w[1]);
                    let r: $t = black_box(|a: $t, b: $t| $name(a, b))(black_box(a), black_box(b));
                    let bytes: [u8; 16] = transmute(r);
                    first.get_or_insert(bytes);
                    h.bytes(&bytes);
                }
                println!("{} {:016x} {:02x?}", stringify!($name), h.0, first.unwrap());
            }
        )+};
    }

    pub fn run() {
        unsafe {
            paddl_all! {
                vpaddlq_u8: uint8x16_t => uint16x8_t, 8, false, 16, true;
                vpaddlq_s8: int8x16_t => int16x8_t, 8, true, 16, true;
                vpaddlq_u16: uint16x8_t => uint32x4_t, 16, false, 16, false;
                vpaddlq_s16: int16x8_t => int32x4_t, 16, true, 16, false;
                vpaddlq_u32: uint32x4_t => uint64x2_t, 32, false, 16, false;
                vpaddlq_s32: int32x4_t => int64x2_t, 32, true, 16, false;
            }
            // The 8-byte forms take the low half of each 16-byte input.
            run2!("vpaddl_u8", inputs(true), uint8x16_t, uint16x8_t,
                |a: uint8x16_t, _b: uint8x16_t| vcombine_u16(vpaddl_u8(vget_low_u8(a)), vdup_n_u16(0)),
                |a, _b| paddl(None, a, 8, false, 8));
            run2!("vpaddl_s8", inputs(true), int8x16_t, int16x8_t,
                |a: int8x16_t, _b: int8x16_t| vcombine_s16(vpaddl_s8(vget_low_s8(a)), vdup_n_s16(0)),
                |a, _b| paddl(None, a, 8, true, 8));
            run2!("vpaddl_u16", inputs(false), uint16x8_t, uint32x4_t,
                |a: uint16x8_t, _b: uint16x8_t| vcombine_u32(vpaddl_u16(vget_low_u16(a)), vdup_n_u32(0)),
                |a, _b| paddl(None, a, 16, false, 8));
            run2!("vpaddl_s16", inputs(false), int16x8_t, int32x4_t,
                |a: int16x8_t, _b: int16x8_t| vcombine_s32(vpaddl_s16(vget_low_s16(a)), vdup_n_s32(0)),
                |a, _b| paddl(None, a, 16, true, 8));
            run2!("vpaddl_u32", inputs(false), uint32x4_t, uint64x2_t,
                |a: uint32x4_t, _b: uint32x4_t| vcombine_u64(vpaddl_u32(vget_low_u32(a)), vdup_n_u64(0)),
                |a, _b| paddl(None, a, 32, false, 8));
            run2!("vpaddl_s32", inputs(false), int32x4_t, int64x2_t,
                |a: int32x4_t, _b: int32x4_t| vcombine_s64(vpaddl_s32(vget_low_s32(a)), vdup_n_s64(0)),
                |a, _b| paddl(None, a, 32, true, 8));
            padal_all! {
                vpadalq_u8: uint16x8_t, uint8x16_t, 8, false, 16, true;
                vpadalq_s8: int16x8_t, int8x16_t, 8, true, 16, true;
                vpadalq_u16: uint32x4_t, uint16x8_t, 16, false, 16, false;
                vpadalq_s16: int32x4_t, int16x8_t, 16, true, 16, false;
                vpadalq_u32: uint64x2_t, uint32x4_t, 32, false, 16, false;
                vpadalq_s32: int64x2_t, int32x4_t, 32, true, 16, false;
            }
            run2!("vpadal_u8", inputs(true), uint16x8_t, uint16x8_t,
                |a: uint16x8_t, b: uint16x8_t| vcombine_u16(vpadal_u8(vget_low_u16(a), vget_low_u8(vreinterpretq_u8_u16(b))), vdup_n_u16(0)),
                |a, b| paddl(Some(a), b, 8, false, 8));
            run2!("vpadal_s16", inputs(false), int32x4_t, int32x4_t,
                |a: int32x4_t, b: int32x4_t| vcombine_s32(vpadal_s16(vget_low_s32(a), vget_low_s16(vreinterpretq_s16_s32(b))), vdup_n_s32(0)),
                |a, b| paddl(Some(a), b, 16, true, 8));
            run2!("vpadal_u32", inputs(false), uint64x2_t, uint64x2_t,
                |a: uint64x2_t, b: uint64x2_t| vcombine_u64(vpadal_u32(vget_low_u64(a), vget_low_u32(vreinterpretq_u32_u64(b))), vdup_n_u64(0)),
                |a, b| paddl(Some(a), b, 32, false, 8));
            abd_all! {
                vabdq_u8: uint8x16_t, 8, false, 16, true;
                vabdq_s8: int8x16_t, 8, true, 16, true;
                vabdq_u16: uint16x8_t, 16, false, 16, false;
                vabdq_s16: int16x8_t, 16, true, 16, false;
                vabdq_u32: uint32x4_t, 32, false, 16, false;
                vabdq_s32: int32x4_t, 32, true, 16, false;
            }
            run2!("vabd_u8", inputs(true), uint8x16_t, uint8x16_t,
                |a: uint8x16_t, b: uint8x16_t| vcombine_u8(vabd_u8(vget_low_u8(a), vget_low_u8(b)), vdup_n_u8(0)),
                |a, b| abd(a, b, 8, false, 8));
            run2!("vabd_s16", inputs(false), int16x8_t, int16x8_t,
                |a: int16x8_t, b: int16x8_t| vcombine_s16(vabd_s16(vget_low_s16(a), vget_low_s16(b)), vdup_n_s16(0)),
                |a, b| abd(a, b, 16, true, 8));
            run2!("vabd_s32", inputs(false), int32x4_t, int32x4_t,
                |a: int32x4_t, b: int32x4_t| vcombine_s32(vabd_s32(vget_low_s32(a), vget_low_s32(b)), vdup_n_s32(0)),
                |a, b| abd(a, b, 32, true, 8));
            let add: fn(i128, i128) -> i128 = |x, y| x + y;
            let max: fn(i128, i128) -> i128 = |x, y| x.max(y);
            let min: fn(i128, i128) -> i128 = |x, y| x.min(y);
            pairwise_all! {
                vpaddq_u8: uint8x16_t, 8, false, 16, add;
                vpaddq_s16: int16x8_t, 16, true, 16, add;
                vpaddq_u32: uint32x4_t, 32, false, 16, add;
                vpaddq_s64: int64x2_t, 64, true, 16, add;
                vpmaxq_u8: uint8x16_t, 8, false, 16, max;
                vpmaxq_s8: int8x16_t, 8, true, 16, max;
                vpmaxq_u16: uint16x8_t, 16, false, 16, max;
                vpmaxq_s32: int32x4_t, 32, true, 16, max;
                vpminq_u8: uint8x16_t, 8, false, 16, min;
                vpminq_s16: int16x8_t, 16, true, 16, min;
                vpminq_u32: uint32x4_t, 32, false, 16, min;
                vpminq_s32: int32x4_t, 32, true, 16, min;
            }
            macro_rules! pairwise_d {
                ($($name:ident: $q:ty, $d:ty, $lo:ident, $comb:ident, $dup:ident, $bits:expr, $sign:expr, $op:expr;)+) => {$(
                    run2!(stringify!($name), inputs($bits == 8), $q, $q,
                        |a: $q, b: $q| $comb($name($lo(a), $lo(b)), $dup(0)),
                        |a, b| pairwise(a, b, $bits, 8, $op, $sign));
                )+};
            }
            pairwise_d! {
                vpadd_u8: uint8x16_t, uint8x8_t, vget_low_u8, vcombine_u8, vdup_n_u8, 8, false, add;
                vpadd_s16: int16x8_t, int16x4_t, vget_low_s16, vcombine_s16, vdup_n_s16, 16, true, add;
                vpadd_u32: uint32x4_t, uint32x2_t, vget_low_u32, vcombine_u32, vdup_n_u32, 32, false, add;
                vpmax_s8: int8x16_t, int8x8_t, vget_low_s8, vcombine_s8, vdup_n_s8, 8, true, max;
                vpmax_u16: uint16x8_t, uint16x4_t, vget_low_u16, vcombine_u16, vdup_n_u16, 16, false, max;
                vpmax_s32: int32x4_t, int32x2_t, vget_low_s32, vcombine_s32, vdup_n_s32, 32, true, max;
                vpmin_u8: uint8x16_t, uint8x8_t, vget_low_u8, vcombine_u8, vdup_n_u8, 8, false, min;
                vpmin_s16: int16x8_t, int16x4_t, vget_low_s16, vcombine_s16, vdup_n_s16, 16, true, min;
                vpmin_u32: uint32x4_t, uint32x2_t, vget_low_u32, vcombine_u32, vdup_n_u32, 32, false, min;
            }
            // Float pairwise forms: NaN propagation (`fmaxp`) against the
            // number-preferring `fmaxnmp`, signed zeros and payloads.
            float_pairwise! {
                vpaddq_f32: float32x4_t;
                vpmaxq_f32: float32x4_t;
                vpminq_f32: float32x4_t;
                vpmaxnmq_f32: float32x4_t;
                vpminnmq_f32: float32x4_t;
                vpaddq_f64: float64x2_t;
                vpmaxq_f64: float64x2_t;
                vpminq_f64: float64x2_t;
                vpmaxnmq_f64: float64x2_t;
                vpminnmq_f64: float64x2_t;
            }
            macro_rules! float_d {
                ($($name:ident: $lo:ident, $comb:ident, $dup:ident;)+) => {$(
                    {
                        let data = float_inputs();
                        let mut h = Hash(0xcbf2_9ce4_8422_2325);
                        for w in data.chunks_exact(2) {
                            let a: float32x4_t = transmute::<[u8; 16], _>(w[0]);
                            let b: float32x4_t = transmute::<[u8; 16], _>(w[1]);
                            let r = black_box(|a: float32x4_t, b: float32x4_t| $comb($name($lo(a), $lo(b)), $dup(0.0)))(black_box(a), black_box(b));
                            h.bytes(&transmute::<float32x4_t, [u8; 16]>(r));
                        }
                        println!("{} {:016x}", stringify!($name), h.0);
                    }
                )+};
            }
            float_d! {
                vpadd_f32: vget_low_f32, vcombine_f32, vdup_n_f32;
                vpmax_f32: vget_low_f32, vcombine_f32, vdup_n_f32;
                vpmin_f32: vget_low_f32, vcombine_f32, vdup_n_f32;
                vpmaxnm_f32: vget_low_f32, vcombine_f32, vdup_n_f32;
                vpminnm_f32: vget_low_f32, vcombine_f32, vdup_n_f32;
            }
            // Compare scalar reciprocal estimates and steps bit for bit, including
            // zero times infinity, subnormals, signed zeros and NaNs.
            macro_rules! reciprocal {
                ($ty:ty, $rec:ident, $rsqrt:ident, $rec_step:ident, $rsqrt_step:ident) => {{
                    let mut rng = Rng(0x42ac_02a3_9f10_900d);
                    let mut h = Hash(0xcbf2_9ce4_8422_2325);
                    let edges = [0.0, -0.0, 1.0, -2.0, <$ty>::INFINITY, <$ty>::NEG_INFINITY, <$ty>::NAN, <$ty>::from_bits(1)];
                    let pairs = edges.into_iter().flat_map(|x| edges.into_iter().map(move |y| (x, y)));
                    for (a, b) in pairs.chain((0..4096).map(|_| (<$ty>::from_bits(rng.next() as _), <$ty>::from_bits(rng.next() as _)))) {
                        let (a, b) = (black_box(a), black_box(b));
                        for value in [$rec(a), $rsqrt(a), $rec_step(a, b), $rsqrt_step(a, b)] {
                            h.bytes(&value.to_le_bytes());
                        }
                    }
                    println!("scalar reciprocal {} {:016x}", stringify!($ty), h.0);
                }};
            }
            reciprocal!(f32, vrecpes_f32, vrsqrtes_f32, vrecpss_f32, vrsqrtss_f32);
            reciprocal!(f64, vrecped_f64, vrsqrted_f64, vrecpsd_f64, vrsqrtsd_f64);
            for (lanes, expected) in [
                ([1e30, 1.0, -1e30, 1.0], 0.0_f32),
                ([1e30, -1e30, 1.0, 1.0], 2.0),
                ([-0.0; 4], -0.0),
            ] {
                let sum = vaddvq_f32(vld1q_f32(black_box(&lanes).as_ptr()));
                assert_eq!(sum.to_bits(), expected.to_bits(), "{lanes:?}");
            }
            // A NaN lane must come out of `fmaxp`/`fminp` as a NaN.
            let nan = vld1q_f32([f32::NAN, 1.0, -0.0, 0.0].as_ptr());
            let m: [u32; 4] = transmute(vpmaxq_f32(black_box(nan), black_box(nan)));
            assert!(f32::from_bits(m[0]).is_nan() && f32::from_bits(m[2]).is_nan(), "{m:x?}");
            let m: [u32; 2] = transmute(vpmin_f32(black_box(vget_low_f32(nan)), black_box(vget_high_f32(nan))));
            assert!(f32::from_bits(m[0]).is_nan(), "{m:x?}");
            println!("NaN propagation {m:x?}");
        }
    }
}

fn main() {
    #[cfg(target_arch = "aarch64")]
    neon::run();
}
