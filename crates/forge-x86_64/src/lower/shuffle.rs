//! Constant vector shuffle and constant-mask `pshufb`/`vpshufb` lowering.
//!
//! Recognizes exact immediate and fixed-pattern x86-64 shuffle instructions
//! (`pslldq`/`psrldq`, `palignr`, `pshufd`, `pshuflw`/`pshufhw`, `punpck*`,
//! `shufps`/`shufpd`, `pblendw`/`vpblendd`, `pmovzx*`, `vpbroadcast*`,
//! `vpermq`, `vperm2i128`/`vperm2f128`, `packssdw`/`packuswb` odd-lane unzips,
//! and `pand` zero-masking) across:
//! - 128-bit `InstData::Shuffle`
//! - 128-bit and 256-bit constant-mask `pshufb` / `vpshufb` intrinsics
//! - Disjoint `vbor`/`vbxor`/`viadd` combinations of two constant shuffles
//! - 256-bit `VConcat(Shuffle, Shuffle)` combinations
//! - 256-bit duplicated `zext.u16x4 << 8` chains lowered to `vpmovzxbd` +
//!   `vpshufb` (one widening and one byte shuffle instead of widen+permute+shift);
//!   the shuffle mask is materialized once in a YMM register at function entry
//!   when pre-scanned, so the hot loop uses register-source `vpshufb` with no
//!   per-block mask memory load.
//!
//! Other patterns that need `pshufb`/`vpshufb` fold non-zero masks into a
//! RIP-relative constant-pool memory operand (`VAluPoolV` / `VexAluPool256`)
//! instead of materializing a separate mask register.

use super::*;

/// Which logical input supplies a byte in an in-lane shuffle.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub(super) enum LaneSrc {
    A,
    B,
}

/// Abstract per-byte source within a 128-bit lane.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub(super) enum LaneByte {
    /// Constant `0x00` byte.
    Zero,
    /// Byte `idx` (`0..16`) of `src` within the same 128-bit lane.
    Src(LaneSrc, u8),
}

/// Selected x86-64 instruction plan for an in-lane 128-bit or 256-bit shuffle.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub(super) enum InLanePlan {
    /// All bytes are zero (`xorps` / `vxorps`).
    Zero,
    /// Identity copy (`VMov`).
    Identity(LaneSrc),
    /// Per-lane byte shift with zero fill (`pslldq`/`psrldq` or `vpslldq`/`vpsrldq`).
    /// `ext == 7` is left shift (`pslldq`), `ext == 3` is right shift (`psrldq`).
    ByteShift { src: LaneSrc, ext: u8, amt: u8 },
    /// 128-bit only zero-extension (`pmovzx{bw,bd,bq,wd,wq,dq}`).
    Pmovzx { src: LaneSrc, op: SseOp },
    /// Unary immediate permute (`pshufd`/`vpermilps`, `pshuflw`, `pshufhw`).
    UnImm { src: LaneSrc, op: SseOp, imm: u8 },
    /// 128-bit AVX2 lane-0 broadcast (`vpbroadcastb` / `vpbroadcastw`).
    Broadcast128 { src: LaneSrc, op: SseOp },
    /// Per-lane unpack (`punpck*` / `vpunpck*` / `vunpck*ps/pd`).
    Unpack { op: SseOp, rn: LaneSrc, rm: LaneSrc },
    /// Binary immediate shuffle, align, or blend (`shufps`, `shufpd`, `palignr`,
    /// `pblendw`, `vpblendd`, `vblendps`).
    BinImm { op: SseOp, rn: LaneSrc, rm: LaneSrc, imm: u8 },
    /// 16-bit odd-lane unzip (`[a1,a3,a5,a7, b1,b3,b5,b7]` per 128-bit lane)
    /// via `psrad 16` + `packssdw` (0 `pshufb`, 0 rodata).
    UnzipHi16 { rn: LaneSrc, rm: LaneSrc },
    /// 8-bit odd-lane unzip (`[a1,a3,...,a15, b1,b3,...,b15]` per 128-bit lane)
    /// via `psrlw 8` + `packuswb` (0 `pshufb`, 0 rodata).
    UnzipHi8 { rn: LaneSrc, rm: LaneSrc },
    /// In-place zero-masking via `pand` / `vpand` with a constant pool mask.
    AndMask { src: LaneSrc, mask: [u8; 32] },
    /// Single-source `pshufb` / `vpshufb` with normalized control mask.
    Pshufb1 { src: LaneSrc, mask: [u8; 32] },
    /// Two-source `pshufb(a, ma) | pshufb(b, mb)` with normalized control masks.
    Pshufb2 { ma: [u8; 32], mb: [u8; 32] },
}

impl InLanePlan {
    /// Whether this plan reads `LaneSrc::A` / `LaneSrc::B`.
    fn reads(self) -> (bool, bool) {
        let mut a = false;
        let mut b = false;
        let mut mark = |s: LaneSrc| match s {
            LaneSrc::A => a = true,
            LaneSrc::B => b = true,
        };
        match self {
            Self::Zero => {}
            Self::Identity(s)
            | Self::ByteShift { src: s, .. }
            | Self::Pmovzx { src: s, .. }
            | Self::UnImm { src: s, .. }
            | Self::Broadcast128 { src: s, .. }
            | Self::AndMask { src: s, .. }
            | Self::Pshufb1 { src: s, .. } => mark(s),
            Self::Unpack { rn, rm, .. }
            | Self::BinImm { rn, rm, .. }
            | Self::UnzipHi16 { rn, rm }
            | Self::UnzipHi8 { rn, rm } => {
                mark(rn);
                mark(rm);
            }
            Self::Pshufb2 { .. } => {
                a = true;
                b = true;
            }
        }
        (a, b)
    }
}

/// Converts a hardware `pshufb`/`vpshufb` control byte to a `LaneByte`.
/// Bit 7 (`0x80`) zeroes the lane; bits 3..0 select the source byte (`0..16`).
#[inline]
pub(super) fn pshufb_byte(src: LaneSrc, ctrl: u8) -> LaneByte {
    if ctrl & 0x80 != 0 {
        LaneByte::Zero
    } else {
        LaneByte::Src(src, ctrl & 0x0f)
    }
}

/// Packs 16 bytes into two little-endian `u64` words.
#[inline]
fn bytes_to_qwords_128(b: &[u8; 16]) -> [u64; 2] {
    [
        u64::from_le_bytes(b[0..8].try_into().unwrap()),
        u64::from_le_bytes(b[8..16].try_into().unwrap()),
    ]
}

/// Packs 32 bytes into four little-endian `u64` words.
#[inline]
fn bytes_to_qwords_256(b: &[u8; 32]) -> [u64; 4] {
    [
        u64::from_le_bytes(b[0..8].try_into().unwrap()),
        u64::from_le_bytes(b[8..16].try_into().unwrap()),
        u64::from_le_bytes(b[16..24].try_into().unwrap()),
        u64::from_le_bytes(b[24..32].try_into().unwrap()),
    ]
}

/// Mask that maps 8 widened bytes `[b0..b7]` to duplicated 16-bit pairs
/// `[0,b0,b1,0]` at byte positions 1..2 of each dword in both 128-bit lanes.
pub(super) const DUPLICATED_U16_SHIFT_MASK: [u8; 32] = [
    0x80, 0, 4, 0x80, 0x80, 0, 4, 0x80, 0x80, 8, 12, 0x80, 0x80, 8, 12, 0x80,
    0x80, 0, 4, 0x80, 0x80, 0, 4, 0x80, 0x80, 8, 12, 0x80, 0x80, 8, 12, 0x80,
];

/// The duplicated-u16 shuffle mask as `VConst256` qwords.
#[inline]
pub(super) fn duplicated_u16_shift_mask_qwords() -> [u64; 4] {
    bytes_to_qwords_256(&DUPLICATED_U16_SHIFT_MASK)
}

/// Returns `Some(s)` if every non-zero byte in `lanes` comes from the single
/// source `s` (and at least one non-zero byte exists).
fn single_source(lanes: &[[LaneByte; 16]]) -> Option<LaneSrc> {
    let mut found = None;
    for lane in lanes {
        for &b in lane {
            if let LaneByte::Src(s, _) = b {
                match found {
                    None => found = Some(s),
                    Some(prev) if prev == s => {}
                    Some(_) => return None,
                }
            }
        }
    }
    found
}

/// Matches a zero-extending shuffle in a single 128-bit lane (`pmovzx*`).
fn match_pmovzx_128(lane: &[LaneByte; 16], src: LaneSrc) -> Option<SseOp> {
    const KINDS: &[(usize, usize, SseOp)] = &[
        (1, 2, sse::PMOVZXBW),
        (1, 4, sse::PMOVZXBD),
        (1, 8, sse::PMOVZXBQ),
        (2, 4, sse::PMOVZXWD),
        (2, 8, sse::PMOVZXWQ),
        (4, 8, sse::PMOVZXDQ),
    ];
    for &(from_b, to_b, op) in KINDS {
        let count = 16 / to_b;
        let ok = (0..count).all(|k| {
            let src_start = k * from_b;
            (0..from_b).all(|b| lane[k * to_b + b] == LaneByte::Src(src, (src_start + b) as u8))
                && (from_b..to_b).all(|b| lane[k * to_b + b] == LaneByte::Zero)
        });
        if ok {
            return Some(op);
        }
    }
    None
}

/// Checks whether `lane[start..start + width]` is an intact `width`-byte
/// element from `src` starting at aligned byte offset `base` (`base % width == 0`).
#[inline]
fn intact_elem(lane: &[LaneByte; 16], start: usize, width: usize) -> Option<(LaneSrc, u8)> {
    let LaneByte::Src(src, base) = lane[start] else {
        return None;
    };
    if !(base as usize).is_multiple_of(width) || (base as usize) + width > 16 {
        return None;
    }
    if (1..width).all(|j| lane[start + j] == LaneByte::Src(src, base + j as u8)) {
        Some((src, base))
    } else {
        None
    }
}

/// Selects the best x86-64 in-lane shuffle plan for `lanes` (`len == 1` for
/// 128-bit, `len == 2` for 256-bit).
///
/// Feature gates are strictly enforced:
/// - 128-bit baseline is x86-64-v2 (SSE2, SSSE3, SSE4.1, SSE4.2); `vpbroadcastb/w`
///   additionally requires `avx2`.
/// - 256-bit float-domain shuffles (`vshufps`, `vshufpd`, `vunpck*ps/pd`,
///   `vpermilps`, `vblendps`) require `avx`.
/// - 256-bit integer `vp*` instructions (`vpslldq`/`vpsrldq`, `vpalignr`,
///   `vpshufd`, `vpshuflw`/`vpshufhw`, `vpunpck*`, `vpblendd`/`vpblendw`,
///   `vpsrad`+`vpackssdw`, `vpsrlw`+`vpackuswb`, `vpand`, `vpshufb`) require `avx2`.
pub(super) fn plan_in_lane(
    lanes: &[[LaneByte; 16]],
    avx: bool,
    avx2: bool,
    allow_and_mask: bool,
    allow_pshufb1: bool,
    allow_pshufb2: bool,
) -> Option<InLanePlan> {
    debug_assert!(lanes.len() == 1 || lanes.len() == 2);
    let wide = lanes.len() == 2;
    if wide && !avx {
        return None;
    }
    let uniform = !wide || lanes[0] == lanes[1];
    let lane0 = &lanes[0];
    let int_wide_ok = !wide || avx2;

    // 0. All-zero vector.
    if lanes.iter().all(|l| l.iter().all(|&b| b == LaneByte::Zero)) {
        return Some(InLanePlan::Zero);
    }

    // 1. Identity copy.
    for src in [LaneSrc::A, LaneSrc::B] {
        if lanes.iter().all(|l| (0..16).all(|i| l[i] == LaneByte::Src(src, i as u8))) {
            return Some(InLanePlan::Identity(src));
        }
    }

    let single = single_source(lanes);

    // 2. Per-lane byte shifts with zero fill (`pslldq`/`psrldq`, `vpslldq`/`vpsrldq`).
    if uniform && int_wide_ok
        && let Some(src) = single
    {
        for k in 1..16usize {
            let is_shl = (0..k).all(|i| lane0[i] == LaneByte::Zero)
                && (k..16).all(|i| lane0[i] == LaneByte::Src(src, (i - k) as u8));
            if is_shl {
                return Some(InLanePlan::ByteShift { src, ext: 7, amt: k as u8 });
            }
            let is_shr = (0..16 - k).all(|i| lane0[i] == LaneByte::Src(src, (i + k) as u8))
                && (16 - k..16).all(|i| lane0[i] == LaneByte::Zero);
            if is_shr {
                return Some(InLanePlan::ByteShift { src, ext: 3, amt: k as u8 });
            }
        }
    }

    // 3. 128-bit zero-extension (`pmovzx*`). Never applies to 256-bit in-lane
    //    shuffles because `vpmovzx* ymm, xmm` widens across lanes.
    if !wide
        && let Some(src) = single
        && let Some(op) = match_pmovzx_128(lane0, src)
    {
        return Some(InLanePlan::Pmovzx { src, op });
    }

    // 4. Single-source in-lane dword permute (`pshufd` / `vpshufd` / AVX1 `vpermilps`).
    if uniform
        && let Some(src) = single
    {
        let mut imm = 0u8;
        let mut ok = true;
        for d in 0..4usize {
            if let Some((s, base)) = intact_elem(lane0, d * 4, 4)
                && s == src
            {
                imm |= (base / 4) << (2 * d);
            } else {
                ok = false;
                break;
            }
        }
        if ok {
            let op = if wide && !avx2 { sse::PERMILPS_IMM } else { sse::PSHUFD };
            return Some(InLanePlan::UnImm { src, op, imm });
        }
    }

    // 5. Single-source low/high word permutes (`pshuflw`/`vpshuflw`, `pshufhw`/`vpshufhw`).
    if uniform && int_wide_ok
        && let Some(src) = single
    {
        if (8..16).all(|i| lane0[i] == LaneByte::Src(src, i as u8)) {
            let mut imm = 0u8;
            let mut ok = true;
            for w in 0..4usize {
                if let Some((s, base)) = intact_elem(lane0, w * 2, 2)
                    && s == src
                    && base < 8
                {
                    imm |= (base / 2) << (2 * w);
                } else {
                    ok = false;
                    break;
                }
            }
            if ok {
                return Some(InLanePlan::UnImm { src, op: sse::PSHUFLW, imm });
            }
        }
        if (0..8).all(|i| lane0[i] == LaneByte::Src(src, i as u8)) {
            let mut imm = 0u8;
            let mut ok = true;
            for w in 0..4usize {
                if let Some((s, base)) = intact_elem(lane0, 8 + w * 2, 2)
                    && s == src
                    && base >= 8
                {
                    imm |= ((base - 8) / 2) << (2 * w);
                } else {
                    ok = false;
                    break;
                }
            }
            if ok {
                return Some(InLanePlan::UnImm { src, op: sse::PSHUFHW, imm });
            }
        }
    }

    // 6. 128-bit AVX2 lane-0 byte/word broadcast (`vpbroadcastb` / `vpbroadcastw`).
    //    Never applies to 256-bit in-lane shuffles (256-bit vpbroadcast crosses lanes).
    if !wide && avx2
        && let Some(src) = single
    {
        if lane0.iter().all(|&b| b == LaneByte::Src(src, 0)) {
            return Some(InLanePlan::Broadcast128 { src, op: sse::VPBROADCASTB });
        }
        if (0..8).all(|w| lane0[2 * w] == LaneByte::Src(src, 0) && lane0[2 * w + 1] == LaneByte::Src(src, 1)) {
            return Some(InLanePlan::Broadcast128 { src, op: sse::VPBROADCASTW });
        }
    }

    // 7. In-lane unpacks / interleaves (`punpck{l,h}{bw,wd,dq,qdq}` or AVX1 `vunpck*ps/pd`).
    //    Also matches single-source self-unpacks like `[0,0,1,1,2,2,...]` (`punpcklbw a, a`).
    if uniform {
        const UNPACKS: &[(usize, bool, SseOp, Option<SseOp>)] = &[
            (8, false, sse::PUNPCKLQDQ, Some(sse::UNPCKLPD)),
            (8, true, sse::PUNPCKHQDQ, Some(sse::UNPCKHPD)),
            (4, false, sse::PUNPCKLDQ, Some(sse::UNPCKLPS)),
            (4, true, sse::PUNPCKHDQ, Some(sse::UNPCKHPS)),
            (2, false, sse::PUNPCKLWD, None),
            (2, true, sse::PUNPCKHWD, None),
            (1, false, sse::PUNPCKLBW, None),
            (1, true, sse::PUNPCKHBW, None),
        ];
        for &(ew, high, int_op, avx1_op) in UNPACKS {
            let op = if int_wide_ok {
                int_op
            } else if let Some(fp_op) = avx1_op {
                fp_op
            } else {
                continue;
            };
            let off = if high { 8usize } else { 0 };
            for &(s0, s1) in &[(LaneSrc::A, LaneSrc::B), (LaneSrc::B, LaneSrc::A), (LaneSrc::A, LaneSrc::A), (LaneSrc::B, LaneSrc::B)] {
                let matches = (0..16 / ew).all(|e| {
                    let s = if e % 2 == 0 { s0 } else { s1 };
                    let src_elem = e / 2;
                    (0..ew).all(|b| lane0[e * ew + b] == LaneByte::Src(s, (off + src_elem * ew + b) as u8))
                });
                if matches {
                    return Some(InLanePlan::Unpack { op, rn: s0, rm: s1 });
                }
            }
        }
    }

    // 8. In-lane two-source dword shuffle (`shufps` / `vshufps`, AVX1+):
    //    lanes 0..1 from one source, lanes 2..3 from the other (e.g. `unzip_low` / `unzip_high`).
    if uniform
        && let (Some((s0, b0)), Some((s1, b1)), Some((s2, b2)), Some((s3, b3))) = (
            intact_elem(lane0, 0, 4),
            intact_elem(lane0, 4, 4),
            intact_elem(lane0, 8, 4),
            intact_elem(lane0, 12, 4),
        )
        && s0 == s1
        && s2 == s3
        && s0 != s2
    {
        let imm = (b0 / 4) | ((b1 / 4) << 2) | ((b2 / 4) << 4) | ((b3 / 4) << 6);
        return Some(InLanePlan::BinImm { op: sse::SHUFPS, rn: s0, rm: s2, imm });
    }

    // 9. In-lane two-source qword shuffle (`shufpd` / `vshufpd`, AVX1+):
    //    handles independent qword picks in each 128-bit half of a 256-bit vector.
    {
        let mut imm = 0u8;
        let mut srcs: Option<(LaneSrc, LaneSrc)> = None;
        let mut ok = true;
        for (h, lane) in lanes.iter().enumerate() {
            if let (Some((s0, b0)), Some((s1, b1))) = (intact_elem(lane, 0, 8), intact_elem(lane, 8, 8)) {
                match srcs {
                    None => srcs = Some((s0, s1)),
                    Some((p0, p1)) if p0 == s0 && p1 == s1 => {}
                    _ => {
                        ok = false;
                        break;
                    }
                }
                imm |= ((b0 / 8) << (2 * h)) | ((b1 / 8) << (2 * h + 1));
            } else {
                ok = false;
                break;
            }
        }
        if ok && let Some((rn, rm)) = srcs {
            return Some(InLanePlan::BinImm { op: sse::SHUFPD, rn, rm, imm });
        }
    }

    // 10. Concatenate-and-shift-right (`palignr` / `vpalignr`):
    //     `vpalignr dst, hi, lo, k` shifts `hi:lo` right by `k` bytes, producing
    //     `[lo[k..16], hi[0..k]]` in each 128-bit lane.
    if uniform && int_wide_ok {
        for &(hi, lo) in &[
            (LaneSrc::B, LaneSrc::A),
            (LaneSrc::A, LaneSrc::B),
            (LaneSrc::A, LaneSrc::A),
            (LaneSrc::B, LaneSrc::B),
        ] {
            for k in 1..16usize {
                let ok = (0..16 - k).all(|i| lane0[i] == LaneByte::Src(lo, (i + k) as u8))
                    && (16 - k..16).all(|i| lane0[i] == LaneByte::Src(hi, (i + k - 16) as u8));
                if ok {
                    return Some(InLanePlan::BinImm { op: sse::PALIGNR, rn: hi, rm: lo, imm: k as u8 });
                }
            }
        }
    }

    // 11. In-lane dword blend (`vpblendd` under AVX2, `vblendps` under AVX1).
    //     Works across both halves even when lo and hi halves pick differently.
    if wide {
        let mut imm = 0u8;
        let mut ok = true;
        for (h, lane) in lanes.iter().enumerate() {
            for d in 0..4usize {
                let off = (d * 4) as u8;
                if let Some((s, base)) = intact_elem(lane, d * 4, 4)
                    && base == off
                {
                    if s == LaneSrc::B {
                        imm |= 1 << (h * 4 + d);
                    }
                } else {
                    ok = false;
                    break;
                }
            }
            if !ok {
                break;
            }
        }
        if ok {
            let op = if avx2 { sse::VPBLENDD } else { sse::BLENDPS };
            return Some(InLanePlan::BinImm { op, rn: LaneSrc::A, rm: LaneSrc::B, imm });
        }
    }

    // 12. In-lane word blend (`pblendw` SSE4.1 / `vpblendw` AVX2).
    if uniform && int_wide_ok {
        let mut imm = 0u8;
        let mut ok = true;
        for w in 0..8usize {
            let off = (w * 2) as u8;
            if let Some((s, base)) = intact_elem(lane0, w * 2, 2)
                && base == off
            {
                if s == LaneSrc::B {
                    imm |= 1 << w;
                }
            } else {
                ok = false;
                break;
            }
        }
        if ok {
            return Some(InLanePlan::BinImm { op: sse::PBLENDW, rn: LaneSrc::A, rm: LaneSrc::B, imm });
        }
    }

    // 13. Odd-lane 16-bit and 8-bit unzips (0 `pshufb`, 0 rodata).
    if uniform && int_wide_ok {
        for &(s0, s1) in &[
            (LaneSrc::A, LaneSrc::B),
            (LaneSrc::B, LaneSrc::A),
            (LaneSrc::A, LaneSrc::A),
            (LaneSrc::B, LaneSrc::B),
        ] {
            // 16-bit odd unzip: `[s0[1], s0[3], s0[5], s0[7], s1[1], s1[3], s1[5], s1[7]]`.
            let is_unzip_hi16 = (0..4usize).all(|w| {
                let base = (w * 4 + 2) as u8;
                lane0[w * 2] == LaneByte::Src(s0, base)
                    && lane0[w * 2 + 1] == LaneByte::Src(s0, base + 1)
                    && lane0[8 + w * 2] == LaneByte::Src(s1, base)
                    && lane0[8 + w * 2 + 1] == LaneByte::Src(s1, base + 1)
            });
            if is_unzip_hi16 {
                return Some(InLanePlan::UnzipHi16 { rn: s0, rm: s1 });
            }
            // 8-bit odd unzip: `[s0[1], s0[3], ..., s0[15], s1[1], s1[3], ..., s1[15]]`.
            let is_unzip_hi8 = (0..8usize).all(|b| {
                let src_b = (b * 2 + 1) as u8;
                lane0[b] == LaneByte::Src(s0, src_b) && lane0[8 + b] == LaneByte::Src(s1, src_b)
            });
            if is_unzip_hi8 {
                return Some(InLanePlan::UnzipHi8 { rn: s0, rm: s1 });
            }
        }
    }

    // 14. In-place byte zero-masking (`pand` / `vpand` with pool constant):
    //     avoids shuffle-port contention when no byte moves position.
    if allow_and_mask && int_wide_ok
        && let Some(src) = single
        && lanes.iter().all(|l| {
            (0..16).all(|i| l[i] == LaneByte::Zero || l[i] == LaneByte::Src(src, i as u8))
        })
    {
        let mut mask = [0u8; 32];
        for (h, lane) in lanes.iter().enumerate() {
            for (i, &b) in lane.iter().enumerate() {
                mask[h * 16 + i] = if b == LaneByte::Zero { 0x00 } else { 0xff };
            }
        }
        return Some(InLanePlan::AndMask { src, mask });
    }

    // 15. Fallback: single-source `pshufb` / `vpshufb`.
    if allow_pshufb1 && int_wide_ok
        && let Some(src) = single
    {
        let mut mask = [0x80u8; 32];
        for (h, lane) in lanes.iter().enumerate() {
            for (i, &b) in lane.iter().enumerate() {
                if let LaneByte::Src(_, k) = b {
                    mask[h * 16 + i] = k;
                }
            }
        }
        return Some(InLanePlan::Pshufb1 { src, mask });
    }

    // 16. Fallback: two-source `pshufb(a, ma) | pshufb(b, mb)`.
    if allow_pshufb2 && int_wide_ok {
        let mut ma = [0x80u8; 32];
        let mut mb = [0x80u8; 32];
        for (h, lane) in lanes.iter().enumerate() {
            for (i, &b) in lane.iter().enumerate() {
                match b {
                    LaneByte::Zero => {}
                    LaneByte::Src(LaneSrc::A, k) => ma[h * 16 + i] = k,
                    LaneByte::Src(LaneSrc::B, k) => mb[h * 16 + i] = k,
                }
            }
        }
        return Some(InLanePlan::Pshufb2 { ma, mb });
    }

    None
}

/// Abstract per-byte source for a full 256-bit shuffle (possibly cross-lane).
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
enum WideByte {
    Zero,
    /// Byte `idx` (`0..32`) of `src`.
    Src(LaneSrc, u8),
}

/// Cross-lane 256-bit shuffle plans beyond in-lane plans.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
enum CrossLanePlan {
    /// `vpermq ymm, ymm, imm8` (AVX2).
    Vpermq { src: LaneSrc, imm: u8 },
    /// `vperm2i128` (AVX2) or `vperm2f128` (AVX1).
    Vperm2x128 { op: SseOp, rn: LaneSrc, rm: LaneSrc, imm: u8 },
}

fn plan_cross_lane_256(bytes: &[WideByte; 32], avx: bool, avx2: bool) -> Option<CrossLanePlan> {
    if !avx {
        return None;
    }
    // 1. 128-bit lane permute / zero (`vperm2i128` / `vperm2f128`).
    let half_code = |slice: &[WideByte]| -> Option<u8> {
        if slice.iter().all(|&b| b == WideByte::Zero) {
            return Some(8);
        }
        for (code, (src, base)) in [
            (LaneSrc::A, 0u8),
            (LaneSrc::A, 16u8),
            (LaneSrc::B, 0u8),
            (LaneSrc::B, 16u8),
        ]
        .into_iter()
        .enumerate()
        {
            if (0..16).all(|i| slice[i] == WideByte::Src(src, base + i as u8)) {
                return Some(code as u8);
            }
        }
        None
    };
    if let (Some(c0), Some(c1)) = (half_code(&bytes[0..16]), half_code(&bytes[16..32])) {
        // Avoid emitting vperm2i128 for all-zero or identity (in-lane handles those).
        let is_all_zero = c0 == 8 && c1 == 8;
        let is_ident_a = c0 == 0 && c1 == 1;
        let is_ident_b = c0 == 2 && c1 == 3;
        if !is_all_zero && !is_ident_a && !is_ident_b {
            let op = if avx2 { sse::VPERM2I128 } else { sse::PERM2F128 };
            let uses_a = (c0 < 2) || (c1 < 2);
            let uses_b = (2..4).contains(&c0) || (2..4).contains(&c1);
            let (rn, rm, imm) = match (uses_a, uses_b) {
                (true, true) => (LaneSrc::A, LaneSrc::B, c0 | (c1 << 4)),
                (true, false) => (LaneSrc::A, LaneSrc::A, c0 | (c1 << 4)),
                (false, true) => {
                    let remap = |c: u8| if c == 8 { 8 } else { c - 2 };
                    (LaneSrc::B, LaneSrc::B, remap(c0) | (remap(c1) << 4))
                }
                (false, false) => unreachable!(),
            };
            return Some(CrossLanePlan::Vperm2x128 { op, rn, rm, imm });
        }
    }

    // 2. Single-source 4x64 cross-lane permute (`vpermq`, AVX2).
    if avx2 {
        for src in [LaneSrc::A, LaneSrc::B] {
            let mut imm = 0u8;
            let mut ok = true;
            for q in 0..4usize {
                if let WideByte::Src(s, base) = bytes[q * 8]
                    && s == src
                    && base % 8 == 0
                    && (1..8).all(|j| bytes[q * 8 + j] == WideByte::Src(src, base + j as u8))
                {
                    imm |= (base / 8) << (2 * q);
                } else {
                    ok = false;
                    break;
                }
            }
            if ok && imm != 0xe4 {
                return Some(CrossLanePlan::Vpermq { src, imm });
            }
        }
    }

    None
}

/// Converts a 32-byte `WideByte` array to in-lane `[[LaneByte; 16]; 2]` if no
/// byte crosses the 128-bit lane boundary.
fn wide_to_in_lane(bytes: &[WideByte; 32]) -> Option<[[LaneByte; 16]; 2]> {
    let mut out = [[LaneByte::Zero; 16]; 2];
    for h in 0..2usize {
        let lo = (h * 16) as u8;
        let hi = lo + 16;
        for i in 0..16usize {
            out[h][i] = match bytes[h * 16 + i] {
                WideByte::Zero => LaneByte::Zero,
                WideByte::Src(s, k) if (lo..hi).contains(&k) => LaneByte::Src(s, k - lo),
                WideByte::Src(..) => return None,
            };
        }
    }
    Some(out)
}

/// Extracted single-source in-lane byte shuffle from a fusable IR instruction.
struct FusableShuffle {
    inst: Inst,
    src: Value,
    /// Original IR operand values to consume when `inst` is fused.
    orig_args: SmallVec<[Value; 2]>,
    lanes: [[LaneByte; 16]; 2],
    from_band: bool,
}

impl<'a> Lower<'a> {
    /// Extracts the 16 constant bytes of a `v128` constant vector, if known.
    pub(super) fn const_bytes_128(&self, v: Value) -> Option<[u8; 16]> {
        if self.ty(v) != Type::V128 {
            return None;
        }
        let q = self.const_qwords(v)?;
        if q.len() != 2 {
            return None;
        }
        let mut out = [0u8; 16];
        out[0..8].copy_from_slice(&q[0].to_le_bytes());
        out[8..16].copy_from_slice(&q[1].to_le_bytes());
        Some(out)
    }

    /// Extracts the 32 constant bytes of a `v256` constant vector, if known.
    pub(super) fn const_bytes_256(&self, v: Value) -> Option<[u8; 32]> {
        if self.ty(v) != Type::V256 {
            return None;
        }
        let q = self.const_qwords(v)?;
        if q.len() != 4 {
            return None;
        }
        let mut out = [0u8; 32];
        for i in 0..4 {
            out[i * 8..(i + 1) * 8].copy_from_slice(&q[i].to_le_bytes());
        }
        Some(out)
    }

    /// Emits a single `pshufb` / `vpshufb` with a constant mask, using an
    /// all-zero register (`xorps`/`vxorps`, 0 rodata) when the mask is all
    /// zeros and a RIP-relative pool memory operand otherwise.
    fn emit_const_pshufb(&mut self, wide: bool, rd: Reg, rn: Reg, mask: &[u8; 32]) {
        if wide {
            let bits = bytes_to_qwords_256(mask);
            if bits == [0; 4] {
                let z = self.vconst256([0; 4]);
                self.emit(MInst::VexAlu256 { op: sse::PSHUFB, rd, rn, rm: z });
            } else {
                let idx = self.const256_idx(bits);
                self.emit(MInst::VexAluPool256 { op: sse::PSHUFB, rd, rn, idx });
            }
        } else {
            let m16: [u8; 16] = mask[0..16].try_into().unwrap();
            let bits = bytes_to_qwords_128(&m16);
            if bits == [0, 0] {
                let z = self.vconst([0, 0]);
                self.emit(MInst::VAlu { op: sse::PSHUFB, comm: false, rd, rn, rm: z });
            } else {
                self.emit(MInst::VAluPoolV { op: sse::PSHUFB, rd, rn, bits, wide: false });
            }
        }
    }

    /// Emits `plan` given physical/virtual register selectors for `A` and `B`.
    fn emit_in_lane_plan(&mut self, wide: bool, plan: InLanePlan, rd: Reg, ra: Option<Reg>, rb: Option<Reg>) {
        let pick = |s: LaneSrc| match s {
            LaneSrc::A => ra.expect("plan reads LaneSrc::A"),
            LaneSrc::B => rb.expect("plan reads LaneSrc::B"),
        };
        match plan {
            InLanePlan::Zero => {
                if wide {
                    self.emit(MInst::VConst256 { rd, bits: [0; 4] });
                } else {
                    self.emit(MInst::VConst { rd, bits: [0, 0] });
                }
            }
            InLanePlan::Identity(s) => {
                self.emit(MInst::VMov { rd, rn: pick(s) });
            }
            InLanePlan::ByteShift { src, ext, amt } => {
                let rn = pick(src);
                if wide {
                    self.emit(MInst::VexShiftImm256 { op: sse::PSHIFTQ, ext, rd, rn, amt });
                } else {
                    self.emit(MInst::VShiftImm { op: sse::PSHIFTQ, ext, rd, rn, amt });
                }
            }
            InLanePlan::Pmovzx { src, op } => {
                debug_assert!(!wide);
                self.emit(MInst::VUn { op, rd, rn: pick(src) });
            }
            InLanePlan::UnImm { src, op, imm } => {
                let rn = pick(src);
                if wide {
                    self.emit(MInst::VexUnImm256 { op, rd, rn, imm });
                } else {
                    self.emit(MInst::VUnImm { op, rd, rn, imm });
                }
            }
            InLanePlan::Broadcast128 { src, op } => {
                debug_assert!(!wide && self.c.avx2);
                self.emit(MInst::VUn { op, rd, rn: pick(src) });
            }
            InLanePlan::Unpack { op, rn, rm } => {
                let (rn, rm) = (pick(rn), pick(rm));
                if wide {
                    self.emit(MInst::VexAlu256 { op, rd, rn, rm });
                } else {
                    self.emit(MInst::VAlu { op, comm: false, rd, rn, rm });
                }
            }
            InLanePlan::BinImm { op, rn, rm, imm } => {
                let (rn, rm) = (pick(rn), pick(rm));
                if wide {
                    self.emit(MInst::VexAluImm256 { op, rd, rn, rm, imm });
                } else {
                    self.emit(MInst::VAluImm { op, rd, rn, rm, imm });
                }
            }
            InLanePlan::UnzipHi16 { rn, rm } => {
                let r0 = pick(rn);
                let r1 = pick(rm);
                let t0 = self.new_vec();
                if wide {
                    self.emit(MInst::VexShiftImm256 { op: sse::PSHIFTD, ext: 4, rd: t0, rn: r0, amt: 16 });
                    let t1 = if rn == rm {
                        t0
                    } else {
                        let t = self.new_vec();
                        self.emit(MInst::VexShiftImm256 { op: sse::PSHIFTD, ext: 4, rd: t, rn: r1, amt: 16 });
                        t
                    };
                    self.emit(MInst::VexAlu256 { op: sse::PACKSSDW, rd, rn: t0, rm: t1 });
                } else {
                    self.emit(MInst::VShiftImm { op: sse::PSHIFTD, ext: 4, rd: t0, rn: r0, amt: 16 });
                    let t1 = if rn == rm {
                        t0
                    } else {
                        let t = self.new_vec();
                        self.emit(MInst::VShiftImm { op: sse::PSHIFTD, ext: 4, rd: t, rn: r1, amt: 16 });
                        t
                    };
                    self.emit(MInst::VAlu { op: sse::PACKSSDW, comm: false, rd, rn: t0, rm: t1 });
                }
            }
            InLanePlan::UnzipHi8 { rn, rm } => {
                let r0 = pick(rn);
                let r1 = pick(rm);
                let t0 = self.new_vec();
                if wide {
                    self.emit(MInst::VexShiftImm256 { op: sse::PSHIFTW, ext: 2, rd: t0, rn: r0, amt: 8 });
                    let t1 = if rn == rm {
                        t0
                    } else {
                        let t = self.new_vec();
                        self.emit(MInst::VexShiftImm256 { op: sse::PSHIFTW, ext: 2, rd: t, rn: r1, amt: 8 });
                        t
                    };
                    self.emit(MInst::VexAlu256 { op: sse::PACKUSWB, rd, rn: t0, rm: t1 });
                } else {
                    self.emit(MInst::VShiftImm { op: sse::PSHIFTW, ext: 2, rd: t0, rn: r0, amt: 8 });
                    let t1 = if rn == rm {
                        t0
                    } else {
                        let t = self.new_vec();
                        self.emit(MInst::VShiftImm { op: sse::PSHIFTW, ext: 2, rd: t, rn: r1, amt: 8 });
                        t
                    };
                    self.emit(MInst::VAlu { op: sse::PACKUSWB, comm: false, rd, rn: t0, rm: t1 });
                }
            }
            InLanePlan::AndMask { src, mask } => {
                let rn = pick(src);
                if wide {
                    let idx = self.const256_idx(bytes_to_qwords_256(&mask));
                    self.emit(MInst::VexAluPool256 { op: sse::PAND, rd, rn, idx });
                } else {
                    let m16: [u8; 16] = mask[0..16].try_into().unwrap();
                    self.emit(MInst::VAluPoolV { op: sse::PAND, rd, rn, bits: bytes_to_qwords_128(&m16), wide: false });
                }
            }
            InLanePlan::Pshufb1 { src, mask } => {
                self.emit_const_pshufb(wide, rd, pick(src), &mask);
            }
            InLanePlan::Pshufb2 { ma, mb } => {
                let r_a = pick(LaneSrc::A);
                let r_b = pick(LaneSrc::B);
                let ta = self.new_vec();
                let tb = self.new_vec();
                self.emit_const_pshufb(wide, ta, r_a, &ma);
                self.emit_const_pshufb(wide, tb, r_b, &mb);
                if wide {
                    self.emit(MInst::VexAlu256 { op: sse::POR, rd, rn: ta, rm: tb });
                } else {
                    self.emit(MInst::VAlu { op: sse::POR, comm: true, rd, rn: ta, rm: tb });
                }
            }
        }
    }

    /// Lower the loop vectorizer's f32-to-u8 saturating cast:
    /// four u32-saturating casts, clamp to 255, then pack the low bytes.
    fn try_pack_f32_to_u8(&mut self, inst: Inst, args: [Value; 2], idx: [u8; 16], rd: Reg) -> bool {
        use crate::encode::VecLen::L128;
        use crate::evex::{VCVTTPS2UDQ, VMAXPS, VPMOVUSDB};
        if !VPMOVUSDB.enabled(L128, &self.c.features)
            || crate::no_v512()
            || idx[..4] != [0, 4, 8, 12]
            || idx[4..].iter().any(|&i| i < 16)
            || self.zero_vector(args[1]) != Some(Type::V128)
        {
            return false;
        }
        let Some(clamp) = self.fusable(args[0], inst) else { return false };
        let InstData::VBinary { op: BinaryOp::Umin, shape: VecShape::I32x4, args: [a, b] } = *self.f.inst(clamp) else {
            return false;
        };
        let cap = |v| self.const_qwords(v).is_some_and(|q| q.as_slice() == [0x0000_00ff_0000_00ff; 2]);
        let (cast, cap) = if cap(b) { (a, b) } else if cap(a) { (b, a) } else { return false };
        let Some(cvt) = self.fusable(cast, clamp) else { return false };
        let InstData::VUnary { op: UnaryOp::FToUSat, shape: VecShape::I32x4, arg } = *self.f.inst(cvt) else { return false };
        self.fuse(clamp);
        self.fuse(cvt);
        self.consume(cap);

        // x86 MAXPS returns its second operand for a NaN or equal operands,
        // so use +0 as the second operand. CVTTPS2UDQ truncates positive
        // inputs and returns UINT32_MAX on overflow (+infinity included).
        // VPMOVUSDB saturates to 255 and clears the twelve unused bytes.
        let x = self.reg(arg);
        let zero = self.reg(args[1]);
        let positive = self.new_vec();
        let wide = self.new_vec();
        self.emit(MInst::Evex { op: &VMAXPS, ll: L128, rd: positive, rn: x, rm: zero, imm: 0 });
        self.emit(MInst::Evex { op: &VCVTTPS2UDQ, ll: L128, rd: wide, rn: positive, rm: positive, imm: 0 });
        self.emit(MInst::Evex { op: &VPMOVUSDB, ll: L128, rd, rn: wide, rm: wide, imm: 0 });
        true
    }

    /// Lowers 128-bit `InstData::Shuffle { args, idx }`.
    pub(super) fn lower_shuffle128(&mut self, inst: Inst, args: [Value; 2], idx: [u8; 16], rd: Reg) {
        if self.try_pack_f32_to_u8(inst, args, idx, rd) {
            return;
        }
        // Keep the specialized `widen_low_dwords` (`LoadOp::Z32x2` fusion) path.
        if self.widens_low_dwords(args, idx) {
            self.consume(args[1]);
            self.widen_low_dwords(rd, args[0], inst);
            return;
        }
        let f = self.f;
        let same = f.resolve(args[0]) == f.resolve(args[1]);
        let a_zero = self.zero_vector(args[0]) == Some(Type::V128);
        let b_zero = self.zero_vector(args[1]) == Some(Type::V128);

        let lane: [LaneByte; 16] = std::array::from_fn(|i| {
            let k = idx[i];
            if k < 16 {
                if a_zero { LaneByte::Zero } else { LaneByte::Src(LaneSrc::A, k) }
            } else if b_zero {
                LaneByte::Zero
            } else if same {
                LaneByte::Src(LaneSrc::A, k - 16)
            } else {
                LaneByte::Src(LaneSrc::B, k - 16)
            }
        });

        let plan = plan_in_lane(&[lane], self.c.avx, self.c.avx2, true, true, true)
            .expect("128-bit shuffle always has a valid plan");
        let (reads_a, reads_b) = plan.reads();
        if let InLanePlan::Pmovzx { src, op } = plan
            && let Some(read_bytes) = Self::pmovzx_read_bytes_128(op)
        {
            let src_arg = match src {
                LaneSrc::A => 0,
                LaneSrc::B => 1,
            };
            if let Some(mem) = self.pmovzx_mem_operand(args[src_arg], inst, read_bytes) {
                if !reads_a {
                    self.consume(args[0]);
                }
                if !reads_b {
                    self.consume(args[1]);
                }
                self.consume(args[src_arg]);
                self.emit(MInst::VUnMem { op, rd, mem });
                return;
            }
        }
        if !reads_a {
            self.consume(args[0]);
        }
        if !reads_b {
            self.consume(args[1]);
        }
        if self.c.avx
            && let InLanePlan::UnImm { src, op: sse::PSHUFD, imm } = plan
        {
            let src_arg = match src {
                LaneSrc::A => args[0],
                LaneSrc::B => args[1],
            };
            let src_val = self.f.resolve(src_arg);
            let lane = imm & 3;
            if imm == lane * 0x55
                && let Some(d_load) = self.f.value_inst(src_val)
                && self.c.inst_block[d_load.index()] == self.c.inst_block[inst.index()]
                && self.c.inst_color[d_load.index()] == self.c.inst_color[inst.index()]
                && let InstData::Load { ty: Type::V128, flags, addr, offset } = *self.f.inst(d_load)
                && !flags.contains(MemFlags::VOLATILE)
                && let Some(off) = offset.checked_add(i32::from(lane) * 4)
            {
                let addr_r = self.f.resolve(addr);
                self.consume(src_arg);
                self.c.uses[addr_r.index()] += 1;
                let base = self.reg(addr_r);
                self.emit(MInst::VexBroadcastMem {
                    op: sse::BROADCASTSS,
                    wide: false,
                    rd,
                    mem: AMode::Base { base, disp: off },
                });
                return;
            }
            let fp_domain = matches!(
                self.f.value_inst_data(src_val),
                Some(
                    InstData::VBinary { shape: VecShape::F32x4 | VecShape::F64x2, .. }
                    | InstData::VUnary { shape: VecShape::F32x4 | VecShape::F64x2, .. }
                    | InstData::Splat { shape: VecShape::F32x4 | VecShape::F64x2, .. }
                    | InstData::VFcmp { .. }
                    | InstData::VSelect { .. }
                    | InstData::Load { ty: Type::V128, .. },
                )
            );
            if fp_domain {
                let rn = self.reg(src_val);
                self.emit(MInst::VAluImm { op: sse::SHUFPS, rd, rn, rm: rn, imm });
                return;
            }
        }
        let ra = reads_a.then(|| self.reg(args[0]));
        let rb = reads_b.then(|| self.reg(args[1]));
        self.emit_in_lane_plan(false, plan, rd, ra, rb);
    }

    /// Lowers `__forge_x86_pshufb(src, mask)` when `mask` is a known 128-bit constant.
    /// Returns `true` if lowered.
    pub(super) fn try_lower_const_pshufb_128(&mut self, src: Value, mask_val: Value, rd: Reg) -> bool {
        let Some(mask) = self.const_bytes_128(mask_val) else {
            return false;
        };
        let src_zero = self.zero_vector(src) == Some(Type::V128);
        let lane: [LaneByte; 16] = std::array::from_fn(|i| {
            if src_zero { LaneByte::Zero } else { pshufb_byte(LaneSrc::A, mask[i]) }
        });
        let Some(plan) = plan_in_lane(&[lane], self.c.avx, self.c.avx2, true, true, false) else {
            return false;
        };
        let (reads_a, _) = plan.reads();
        self.consume(mask_val);
        if !reads_a {
            self.consume(src);
        }
        let ra = reads_a.then(|| self.reg(src));
        self.emit_in_lane_plan(false, plan, rd, ra, None);
        true
    }

    /// Lowers `__forge_x86_vpshufb_256(src, mask)` when `mask` is a known 256-bit constant.
    /// Caller must have already verified `self.c.avx2`. Returns `true` if lowered.
    pub(super) fn try_lower_const_vpshufb_256(&mut self, src: Value, mask_val: Value, rd: Reg) -> bool {
        debug_assert!(self.c.avx2);
        let Some(mask) = self.const_bytes_256(mask_val) else {
            return false;
        };
        let src_zero = self.zero_vector(src) == Some(Type::V256);
        let lanes: [[LaneByte; 16]; 2] = std::array::from_fn(|h| {
            std::array::from_fn(|i| {
                if src_zero {
                    LaneByte::Zero
                } else {
                    pshufb_byte(LaneSrc::A, mask[h * 16 + i])
                }
            })
        });
        let Some(plan) = plan_in_lane(&lanes, self.c.avx, self.c.avx2, true, true, false) else {
            return false;
        };
        let (reads_a, _) = plan.reads();
        self.consume(mask_val);
        if !reads_a {
            self.consume(src);
        }
        let ra = reads_a.then(|| self.reg(src));
        self.emit_in_lane_plan(true, plan, rd, ra, None);
        true
    }

    /// Recognizes the general widening/duplication idiom
    /// `((zext_u16x4(x)) duplicated twice per lane) << 8` fed from an 8-byte
    /// load, represented as `vishl(vpermd(vconcat(shuffle(splat(load))), dup), 8)`.
    ///
    /// The same 32-byte result is a byte shuffle of the eight loaded bytes:
    /// `vpmovzxbd ymm, [mem]` widens each byte to its dword lane, then one
    /// `vpshufb` places each pair in byte positions 1 and 2 of two adjacent
    /// dwords. That removes the widening+permute+shift chain (3 ops) in favor
    /// of a single widen plus shuffle (2 ops).
    /// Read-only pre-scan counterpart of
    /// [`Self::try_lower_duplicated_u16_shift_256`]: true when `inst` is a
    /// duplicated-u16 shift chain that the lowering will rewrite. Used before
    /// lowering to reserve one mask register and emit `VConst256` once at
    /// function entry (no fusing/mutation here).
    pub(super) fn matches_duplicated_u16_shift_256(&self, inst: Inst) -> bool {
        if !self.c.avx2 {
            return false;
        }
        let f = self.f;
        let InstData::VBinary { op, shape, args } = *f.inst(inst) else { return false };
        if op != BinaryOp::Ishl || shape != VecShape::I32x8 {
            return false;
        }
        let Some(shift) = self.const_qwords(args[1]) else { return false };
        if shift.len() != 4 || shift.iter().any(|&q| q as u32 != 8 || (q >> 32) as u32 != 8) {
            return false;
        }
        let src = f.resolve(args[0]);
        let Some(d_perm) = self.fusable(src, inst) else { return false };
        let InstData::Call { callee, args: perm_args } = *f.inst(d_perm) else { return false };
        if self.decls.func(callee).name != "__forge_x86_vpermd_256" {
            return false;
        }
        let plist = f.list(perm_args);
        if plist.len() != 2 {
            return false;
        }
        let perm_data = f.resolve(plist[0]);
        let perm_idx = f.resolve(plist[1]);
        let Some(q) = self.const_qwords(perm_idx) else { return false };
        if q.len() != 4 {
            return false;
        }
        let lanes = [
            q[0] as u32,
            (q[0] >> 32) as u32,
            q[1] as u32,
            (q[1] >> 32) as u32,
            q[2] as u32,
            (q[2] >> 32) as u32,
            q[3] as u32,
            (q[3] >> 32) as u32,
        ];
        if lanes != [0, 0, 1, 1, 2, 2, 3, 3] {
            return false;
        }
        let Some(d_concat) = self.fusable(perm_data, d_perm) else { return false };
        let InstData::VConcat { args: [lo, hi] } = *f.inst(d_concat) else { return false };
        let (lo, hi) = (f.resolve(lo), f.resolve(hi));
        if lo != hi || self.c.uses[lo.index()] != 2 {
            return false;
        }
        let Some(d_shuffle) = f.value_inst(lo) else { return false };
        if self.c.inst_block[d_shuffle.index()] != self.c.inst_block[inst.index()]
            || self.c.fused[d_shuffle.index()]
            || self.c.hoist_to[d_shuffle.index()] != NONE
        {
            return false;
        }
        let InstData::Shuffle { args: [sh_a, sh_b], idx } = *f.inst(d_shuffle) else { return false };
        if idx != [0, 1, 16, 17, 2, 3, 18, 19, 4, 5, 20, 21, 6, 7, 22, 23] {
            return false;
        }
        if self.zero_vector(sh_b) != Some(Type::V128) {
            return false;
        }
        // Read-only equivalent of `pmovzx_mem_operand(sh_a, inst, 8)`: the
        // splat and its load fold into the widening when both are single-use
        // in the user's block and memory color.
        let src = f.resolve(sh_a);
        let Some(d_splat) = self.fusable(src, inst) else { return false };
        let InstData::Splat { shape: sp_shape, arg } = *f.inst(d_splat) else { return false };
        if !matches!(sp_shape, VecShape::I64x2 | VecShape::F64x2) {
            return false;
        }
        let arg = f.resolve(arg);
        let Some(d_load) = self.fusable(arg, d_splat) else { return false };
        if self.c.inst_color[d_load.index()] != self.c.inst_color[inst.index()] {
            return false;
        }
        matches!(*f.inst(d_load), InstData::Load { ty: Type::I64 | Type::F64, flags, .. } if !flags.contains(MemFlags::VOLATILE))
    }

    pub(super) fn try_lower_duplicated_u16_shift_256(
        &mut self,
        inst: Inst,
        op: BinaryOp,
        shape: VecShape,
        args: [Value; 2],
        rd: Reg,
    ) -> bool {
        if !self.c.avx2 || op != BinaryOp::Ishl || shape != VecShape::I32x8 {
            return false;
        }
        let Some(shift) = self.const_qwords(args[1]) else { return false };
        if shift.len() != 4 || shift.iter().any(|&q| q as u32 != 8 || (q >> 32) as u32 != 8) {
            return false;
        }
        let f = self.f;
        let src = f.resolve(args[0]);
        let Some(d_perm) = self.fusable(src, inst) else { return false };
        let InstData::Call { callee, args: perm_args } = *f.inst(d_perm) else { return false };
        if self.decls.func(callee).name != "__forge_x86_vpermd_256" {
            return false;
        }
        let plist = f.list(perm_args);
        if plist.len() != 2 {
            return false;
        }
        let perm_data = f.resolve(plist[0]);
        let perm_idx = f.resolve(plist[1]);
        let Some(q) = self.const_qwords(perm_idx) else { return false };
        if q.len() != 4 {
            return false;
        }
        let lanes = [
            q[0] as u32,
            (q[0] >> 32) as u32,
            q[1] as u32,
            (q[1] >> 32) as u32,
            q[2] as u32,
            (q[2] >> 32) as u32,
            q[3] as u32,
            (q[3] >> 32) as u32,
        ];
        if lanes != [0, 0, 1, 1, 2, 2, 3, 3] {
            return false;
        }
        let Some(d_concat) = self.fusable(perm_data, d_perm) else { return false };
        let InstData::VConcat { args: [lo, hi] } = *f.inst(d_concat) else { return false };
        let (lo, hi) = (f.resolve(lo), f.resolve(hi));
        if lo != hi || self.c.uses[lo.index()] != 2 {
            return false;
        }
        let Some(d_shuffle) = f.value_inst(lo) else { return false };
        if self.c.inst_block[d_shuffle.index()] != self.c.inst_block[inst.index()]
            || self.c.fused[d_shuffle.index()]
            || self.c.hoist_to[d_shuffle.index()] != NONE
        {
            return false;
        }
        let InstData::Shuffle { args: [sh_a, sh_b], idx } = *f.inst(d_shuffle) else { return false };
        if idx != [0, 1, 16, 17, 2, 3, 18, 19, 4, 5, 20, 21, 6, 7, 22, 23] {
            return false;
        }
        if self.zero_vector(sh_b) != Some(Type::V128) {
            return false;
        }
        let Some(mem) = self.pmovzx_mem_operand(sh_a, inst, 8) else { return false };
        self.fuse(d_perm);
        self.fuse(d_concat);
        self.fuse(d_shuffle);
        self.consume(args[1]);
        self.consume(perm_idx);
        self.consume(sh_b);
        let tmp = self.new_vec();
        self.emit(MInst::VexUnMem256 { op: sse::PMOVZXBD, rd: tmp, mem });
        if let Some(mask_reg) = self.c.pshufb_mask {
            self.emit(MInst::VexAlu256 { op: sse::PSHUFB, rd, rn: tmp, rm: mask_reg });
        } else {
            self.emit_const_pshufb(true, rd, tmp, &DUPLICATED_U16_SHIFT_MASK);
        }
        true
    }

    /// Lowers edge cases of `__forge_x86_vpalignr_256_<imm>(hi, lo)` (zero input,
    /// `imm == 0`, `imm == 16`, `imm > 16`). Caller must verify `self.c.avx2`.
    pub(super) fn try_lower_vpalignr_256_edge(&mut self, hi: Value, lo: Value, imm: u8, rd: Reg) -> bool {
        debug_assert!(self.c.avx2);
        if imm >= 32 {
            self.consume(hi);
            self.consume(lo);
            self.emit(MInst::VConst256 { rd, bits: [0; 4] });
            return true;
        }
        if imm == 0 {
            self.consume(hi);
            let rn = self.reg(lo);
            self.emit(MInst::VMov { rd, rn });
            return true;
        }
        if imm == 16 {
            self.consume(lo);
            let rn = self.reg(hi);
            self.emit(MInst::VMov { rd, rn });
            return true;
        }
        if imm > 16 {
            // `hi:lo >> imm` with `17..=31` discards `lo` and shifts `hi` right by `imm - 16`.
            self.consume(lo);
            let rn = self.reg(hi);
            self.emit(MInst::VexShiftImm256 { op: sse::PSHIFTQ, ext: 3, rd, rn, amt: imm - 16 });
            return true;
        }
        // `1..=15`: check if either operand is constant zero.
        let hi_zero = self.zero_vector(hi) == Some(Type::V256);
        let lo_zero = self.zero_vector(lo) == Some(Type::V256);
        if hi_zero && lo_zero {
            self.consume(hi);
            self.consume(lo);
            self.emit(MInst::VConst256 { rd, bits: [0; 4] });
            return true;
        }
        if hi_zero {
            self.consume(hi);
            let rn = self.reg(lo);
            self.emit(MInst::VexShiftImm256 { op: sse::PSHIFTQ, ext: 3, rd, rn, amt: imm });
            return true;
        }
        if lo_zero {
            self.consume(lo);
            let rn = self.reg(hi);
            self.emit(MInst::VexShiftImm256 { op: sse::PSHIFTQ, ext: 7, rd, rn, amt: 16 - imm });
            return true;
        }
        false
    }

    /// Inspects a single-use instruction feeding a `vbor`/`vbxor`/`viadd` to see
    /// if it is a single-source in-lane constant byte shuffle or byte-masked `band`.
    fn match_fusable_in_lane_shuffle(&self, v: Value, user: Inst, wide: bool) -> Option<FusableShuffle> {
        let d = self.fusable(v, user)?;
        match *self.f.inst(d) {
            InstData::Call { callee, args } => {
                let decl = self.decls.funcs.get(callee.index())?;
                if decl.linkage != Linkage::Import {
                    return None;
                }
                let (spec, imm) = crate::lookup_x86_intrinsic(&decl.name)?;
                let list = self.f.list(args);
                if wide {
                    if !self.c.avx2 {
                        return None;
                    }
                    match spec.name {
                        "vpshufb_256" if list.len() == 2 => {
                            let mask = self.const_bytes_256(list[1])?;
                            let src_zero = self.zero_vector(list[0]) == Some(Type::V256);
                            let lanes = std::array::from_fn(|h| {
                                std::array::from_fn(|i| {
                                    if src_zero {
                                        LaneByte::Zero
                                    } else {
                                        pshufb_byte(LaneSrc::A, mask[h * 16 + i])
                                    }
                                })
                            });
                            Some(FusableShuffle {
                                inst: d,
                                src: list[0],
                                orig_args: SmallVec::from_slice(list),
                                lanes,
                                from_band: false,
                            })
                        }
                        "vpslldq_256" if list.len() == 1 => {
                            let k = usize::from(imm?);
                            let src_zero = self.zero_vector(list[0]) == Some(Type::V256);
                            let lane = std::array::from_fn(|i| {
                                if src_zero || i < k || k >= 16 {
                                    LaneByte::Zero
                                } else {
                                    LaneByte::Src(LaneSrc::A, (i - k) as u8)
                                }
                            });
                            Some(FusableShuffle {
                                inst: d,
                                src: list[0],
                                orig_args: SmallVec::from_slice(list),
                                lanes: [lane, lane],
                                from_band: false,
                            })
                        }
                        "vpsrldq_256" if list.len() == 1 => {
                            let k = usize::from(imm?);
                            let src_zero = self.zero_vector(list[0]) == Some(Type::V256);
                            let lane = std::array::from_fn(|i| {
                                if src_zero || i + k >= 16 {
                                    LaneByte::Zero
                                } else {
                                    LaneByte::Src(LaneSrc::A, (i + k) as u8)
                                }
                            });
                            Some(FusableShuffle {
                                inst: d,
                                src: list[0],
                                orig_args: SmallVec::from_slice(list),
                                lanes: [lane, lane],
                                from_band: false,
                            })
                        }
                        _ => None,
                    }
                } else if spec.name == "pshufb" && list.len() == 2 {
                    let mask = self.const_bytes_128(list[1])?;
                    let src_zero = self.zero_vector(list[0]) == Some(Type::V128);
                    let lane = std::array::from_fn(|i| {
                        if src_zero { LaneByte::Zero } else { pshufb_byte(LaneSrc::A, mask[i]) }
                    });
                    Some(FusableShuffle {
                        inst: d,
                        src: list[0],
                        orig_args: SmallVec::from_slice(list),
                        lanes: [lane, lane],
                        from_band: false,
                    })
                } else {
                    None
                }
            }
            InstData::Shuffle { args, idx } if !wide => {
                let a_zero = self.zero_vector(args[0]) == Some(Type::V128);
                let b_zero = self.zero_vector(args[1]) == Some(Type::V128);
                let (src, src_hi) = if b_zero {
                    (args[0], false)
                } else if a_zero {
                    (args[1], true)
                } else {
                    return None;
                };
                let src_zero = a_zero && b_zero;
                let lane = std::array::from_fn(|i| {
                    if src_zero {
                        return LaneByte::Zero;
                    }
                    let k = idx[i];
                    if !src_hi && k < 16 {
                        LaneByte::Src(LaneSrc::A, k)
                    } else if src_hi && k >= 16 {
                        LaneByte::Src(LaneSrc::A, k - 16)
                    } else {
                        LaneByte::Zero
                    }
                });
                Some(FusableShuffle {
                    inst: d,
                    src,
                    orig_args: SmallVec::from_slice(&args),
                    lanes: [lane, lane],
                    from_band: false,
                })
            }
            InstData::VBinary { op: BinaryOp::Band, shape, args }
                if (wide && shape.bits() == 256 && self.c.avx2) || (!wide && shape.bits() == 128) =>
            {
                let extract_mask = |v: Value| -> Option<[u8; 32]> {
                    if wide {
                        self.const_bytes_256(v)
                    } else {
                        let m = self.const_bytes_128(v)?;
                        let mut out = [0u8; 32];
                        out[0..16].copy_from_slice(&m);
                        out[16..32].copy_from_slice(&m);
                        Some(out)
                    }
                };
                let (src, mask) = if let Some(m) = extract_mask(args[1]) {
                    (args[0], m)
                } else {
                    let m = extract_mask(args[0])?;
                    (args[1], m)
                };
                let nbytes = if wide { 32 } else { 16 };
                if !mask[..nbytes].iter().all(|&b| b == 0x00 || b == 0xff) {
                    return None;
                }
                let src_zero = self.zero_vector(src) == Some(if wide { Type::V256 } else { Type::V128 });
                let lanes = std::array::from_fn(|h| {
                    std::array::from_fn(|i| {
                        if src_zero || mask[h * 16 + i] == 0 {
                            LaneByte::Zero
                        } else {
                            LaneByte::Src(LaneSrc::A, i as u8)
                        }
                    })
                });
                Some(FusableShuffle {
                    inst: d,
                    src,
                    orig_args: SmallVec::from_slice(&args),
                    lanes,
                    from_band: true,
                })
            }
            _ => None,
        }
    }

    /// Fuses `vbor`/`vbxor`/`viadd` of two disjoint single-source constant byte
    /// shuffles (e.g. `vpshufb_256(a, ma) | vpshufb_256(b, mb)` from 256-bit
    /// integer `simd_shuffle`, or `vpsrldq(a, k) | vpslldq(b, 16-k)`) into a
    /// single immediate/fixed-pattern instruction (`vshufps`, `vpalignr`,
    /// `vpunpck*`, `vpslldq`/`vpsrldq`, `vpblendd`/`vpblendw`, `vpshufd`, etc.).
    pub(super) fn try_fuse_disjoint_shuffles(
        &mut self,
        inst: Inst,
        op: BinaryOp,
        shape: VecShape,
        args: [Value; 2],
        rd: Reg,
    ) -> bool {
        if shape.is_float() || !matches!(op, BinaryOp::Bor | BinaryOp::Bxor | BinaryOp::Iadd) {
            return false;
        }
        let wide = match shape.bits() {
            128 => false,
            256 if self.c.avx2 => true,
            _ => return false,
        };
        let (Some(s0), Some(s1)) = (
            self.match_fusable_in_lane_shuffle(args[0], inst, wide),
            self.match_fusable_in_lane_shuffle(args[1], inst, wide),
        ) else {
            return false;
        };
        if s0.inst == s1.inst {
            return false;
        }
        let same_src = self.f.resolve(s0.src) == self.f.resolve(s1.src);
        let nlanes = if wide { 2 } else { 1 };
        let mut combined = [[LaneByte::Zero; 16]; 2];
        for h in 0..nlanes {
            for i in 0..16usize {
                combined[h][i] = match (s0.lanes[h][i], s1.lanes[h][i]) {
                    (LaneByte::Zero, LaneByte::Zero) => LaneByte::Zero,
                    (LaneByte::Src(_, k), LaneByte::Zero) => LaneByte::Src(LaneSrc::A, k),
                    (LaneByte::Zero, LaneByte::Src(_, k)) => {
                        let dst_src = if same_src { LaneSrc::A } else { LaneSrc::B };
                        LaneByte::Src(dst_src, k)
                    }
                    // Non-disjoint byte position: OR/XOR/ADD mixes two bytes.
                    (LaneByte::Src(..), LaneByte::Src(..)) => return false,
                };
            }
        }

        // Only replace if the combined plan is strictly better than two separate
        // instructions + `por` (never emit `Pshufb2`, and don't turn two `band`s
        // into `Pshufb1`).
        let allow_pshufb1 = !(s0.from_band && s1.from_band);
        let slice = &combined[..nlanes];
        let Some(plan) = plan_in_lane(slice, self.c.avx, self.c.avx2, true, allow_pshufb1, false) else {
            return false;
        };

        let (reads_a, reads_b) = plan.reads();
        self.fuse(s0.inst);
        self.fuse(s1.inst);
        if reads_a {
            let a = self.f.resolve(s0.src);
            self.c.uses[a.index()] += 1;
        }
        if reads_b {
            let b = self.f.resolve(s1.src);
            self.c.uses[b.index()] += 1;
        }
        for &v in s0.orig_args.iter().chain(s1.orig_args.iter()) {
            self.consume(v);
        }
        let ra = reads_a.then(|| self.reg(s0.src));
        let rb = reads_b.then(|| self.reg(s1.src));
        self.emit_in_lane_plan(wide, plan, rd, ra, rb);
        true
    }

    /// Fuses 256-bit `VConcat(lo, hi)` when:
    /// - one half is zero and the other is a `VHalf` of a `V256` (`vperm2i128`/`vperm2f128`),
    /// - `lo` and `hi` are identical 128-bit lane-0 broadcasts of a `V128` (`vpbroadcast* ymm, xmm`), or
    /// - `lo` and `hi` are 128-bit `Shuffle`s (or `VHalf`s / zeros) over 1 or 2 `V256` values
    ///   (`vpermq`, `vperm2i128`/`vperm2f128`, or any 256-bit in-lane shuffle).
    pub(super) fn try_vconcat_shuffle(&mut self, inst: Inst, lo: Value, hi: Value, rd: Reg) -> bool {
        if !self.c.avx {
            return false;
        }
        let f = self.f;
        let (rlo, rhi) = (f.resolve(lo), f.resolve(hi));

        // Case 0: `vconcat(vhalf.hi(a), zero)` or `vconcat(zero, vhalf.lo/hi(a))` -> single `vperm2i128`/`vperm2f128`.
        let half_of = |v: Value| match f.value_inst_data(f.resolve(v)) {
            Some(&InstData::VHalf { hi, arg }) if f.value_type(arg) == Type::V256 => Some((f.resolve(arg), hi)),
            _ => None,
        };
        let lo_zero = self.zero_vector(lo) == Some(Type::V128);
        let hi_zero = self.zero_vector(hi) == Some(Type::V128);
        if let (Some((a, true)), true) = (half_of(lo), hi_zero) {
            self.c.uses[a.index()] += 1;
            self.consume(lo);
            self.consume(hi);
            let rn = self.reg(a);
            let op = if self.c.avx2 { sse::VPERM2I128 } else { sse::PERM2F128 };
            self.emit(MInst::VexAluImm256 { op, rd, rn, rm: rn, imm: 0x81 });
            return true;
        }
        if let (true, Some((a, a_hi))) = (lo_zero, half_of(hi)) {
            self.c.uses[a.index()] += 1;
            self.consume(lo);
            self.consume(hi);
            let rn = self.reg(a);
            let op = if self.c.avx2 { sse::VPERM2I128 } else { sse::PERM2F128 };
            let imm = 0x08 | (u8::from(a_hi) << 4);
            self.emit(MInst::VexAluImm256 { op, rd, rn, rm: rn, imm });
            return true;
        }

        // Gather fusable `Shuffle` definitions for `lo` and `hi`.
        let same_half = rlo == rhi;
        let (d_lo, d_hi): (Option<Inst>, Option<Inst>) = if same_half {
            let d = f.value_inst(rlo).filter(|&d| {
                self.c.inst_block[d.index()] == self.c.inst_block[inst.index()]
                    && self.c.uses[rlo.index()] == 2
                    && !self.c.fused[d.index()]
                    && self.c.hoist_to[d.index()] == NONE
                    && matches!(f.inst(d), InstData::Shuffle { .. })
            });
            (d, d)
        } else {
            let get = |v: Value| {
                self.fusable(v, inst)
                    .filter(|&d| matches!(f.inst(d), InstData::Shuffle { .. }))
            };
            (get(lo), get(hi))
        };

        // At least one half must be a fusable `Shuffle`.
        if d_lo.is_none() && d_hi.is_none() {
            return false;
        }

        // Case 1: AVX2 128-bit -> 256-bit lane-0 broadcast (`vpbroadcast{b,w,d,q} ymm, xmm`).
        if self.c.avx2
            && let (Some(dl), Some(dh)) = (d_lo, d_hi)
            && let (InstData::Shuffle { args: al, idx: il }, InstData::Shuffle { args: ah, idx: ih }) =
                (*f.inst(dl), *f.inst(dh))
            && il == ih
        {
            let mut single_v128 = None;
            let mut ok = true;
            let mut norm_idx = [0u8; 16];
            for i in 0..16usize {
                let (v, b) = if il[i] < 16 { (al[0], il[i]) } else { (al[1], il[i] - 16) };
                let (vh, _) = if ih[i] < 16 { (ah[0], ih[i]) } else { (ah[1], ih[i] - 16) };
                if f.resolve(v) != f.resolve(vh) {
                    ok = false;
                    break;
                }
                match single_v128 {
                    None => single_v128 = Some(v),
                    Some(prev) if f.resolve(prev) == f.resolve(v) => {}
                    _ => {
                        ok = false;
                        break;
                    }
                }
                norm_idx[i] = b;
            }
            if ok && let Some(src) = single_v128 {
                for (ew, op) in [
                    (1usize, sse::VPBROADCASTB),
                    (2, sse::VPBROADCASTW),
                    (4, sse::VPBROADCASTD),
                    (8, sse::VPBROADCASTQ),
                ] {
                    if norm_idx.iter().enumerate().all(|(i, &b)| b == (i % ew) as u8) {
                        let rsrc = f.resolve(src);
                        self.c.uses[rsrc.index()] += 1;
                        self.fuse(dl);
                        self.consume(al[0]);
                        self.consume(al[1]);
                        if dl != dh {
                            self.fuse(dh);
                            self.consume(ah[0]);
                            self.consume(ah[1]);
                        }
                        let rn = self.reg(src);
                        self.emit(MInst::VexUn256 { op, rd, rn });
                        return true;
                    }
                }
            }
        }

        // Case 2: Both halves are built from `VHalf`s of up to two `V256` values (and/or zeros).
        let mut srcs: SmallVec<[Value; 2]> = SmallVec::new();
        let mut wide_bytes = [WideByte::Zero; 32];
        let mut register_src = |w: Value| -> Option<LaneSrc> {
            let rw = f.resolve(w);
            if let Some(pos) = srcs.iter().position(|&s| f.resolve(s) == rw) {
                return Some(if pos == 0 { LaneSrc::A } else { LaneSrc::B });
            }
            if srcs.len() < 2 {
                srcs.push(w);
                Some(if srcs.len() == 1 { LaneSrc::A } else { LaneSrc::B })
            } else {
                None
            }
        };

        let mut fill_half = |h: usize, v: Value, d: Option<Inst>| -> bool {
            if let Some(d) = d {
                let InstData::Shuffle { args: a, idx } = *f.inst(d) else {
                    return false;
                };
                for i in 0..16usize {
                    let (src_v, byte_in_half) = if idx[i] < 16 { (a[0], idx[i]) } else { (a[1], idx[i] - 16) };
                    if self.zero_vector(src_v) == Some(Type::V128) {
                        wide_bytes[h * 16 + i] = WideByte::Zero;
                    } else if let Some((w, is_hi)) = half_of(src_v) {
                        let Some(ls) = register_src(w) else { return false };
                        wide_bytes[h * 16 + i] = WideByte::Src(ls, byte_in_half + if is_hi { 16 } else { 0 });
                    } else {
                        return false;
                    }
                }
                true
            } else if self.zero_vector(v) == Some(Type::V128) {
                for i in 0..16usize {
                    wide_bytes[h * 16 + i] = WideByte::Zero;
                }
                true
            } else if let Some((w, is_hi)) = half_of(v) {
                let Some(ls) = register_src(w) else { return false };
                let off = if is_hi { 16u8 } else { 0 };
                for i in 0..16usize {
                    wide_bytes[h * 16 + i] = WideByte::Src(ls, off + i as u8);
                }
                true
            } else {
                false
            }
        };

        if !fill_half(0, lo, d_lo) || !fill_half(1, hi, d_hi) {
            return false;
        }

        // Helper to commit fusion and update use counts accurately.
        let commit_fusion = |me: &mut Self, reads_a: bool, reads_b: bool| -> (Option<Reg>, Option<Reg>) {
            if reads_a {
                let a = me.f.resolve(srcs[0]);
                me.c.uses[a.index()] += 1;
            }
            if reads_b {
                let b = me.f.resolve(srcs[1]);
                me.c.uses[b.index()] += 1;
            }
            if same_half {
                let dl = d_lo.unwrap();
                let InstData::Shuffle { args: a, .. } = *me.f.inst(dl) else { unreachable!() };
                me.fuse(dl);
                me.consume(a[0]);
                me.consume(a[1]);
            } else {
                for (v, d) in [(lo, d_lo), (hi, d_hi)] {
                    if let Some(d) = d {
                        let InstData::Shuffle { args: a, .. } = *me.f.inst(d) else { unreachable!() };
                        me.fuse(d);
                        me.consume(a[0]);
                        me.consume(a[1]);
                    } else {
                        me.consume(v);
                    }
                }
            }
            let ra = reads_a.then(|| me.reg(srcs[0]));
            let rb = reads_b.then(|| me.reg(srcs[1]));
            (ra, rb)
        };

        // Try in-lane 256-bit plans first (preferred over cross-lane when applicable).
        if let Some(in_lanes) = wide_to_in_lane(&wide_bytes)
            && let Some(plan) = plan_in_lane(&in_lanes, self.c.avx, self.c.avx2, true, true, true)
        {
            let (reads_a, reads_b) = plan.reads();
            let (ra, rb) = commit_fusion(self, reads_a, reads_b);
            self.emit_in_lane_plan(true, plan, rd, ra, rb);
            return true;
        }

        // Try cross-lane 256-bit plans (`vperm2i128`/`vperm2f128`, `vpermq`).
        if let Some(plan) = plan_cross_lane_256(&wide_bytes, self.c.avx, self.c.avx2) {
            match plan {
                CrossLanePlan::Vpermq { src, imm } => {
                    let (ra, rb) = commit_fusion(self, src == LaneSrc::A, src == LaneSrc::B);
                    let rn = if src == LaneSrc::A { ra.unwrap() } else { rb.unwrap() };
                    self.emit(MInst::VexUnImm256 { op: sse::VPERMQ, rd, rn, imm });
                    return true;
                }
                CrossLanePlan::Vperm2x128 { op, rn, rm, imm } => {
                    let reads_a = rn == LaneSrc::A || rm == LaneSrc::A;
                    let reads_b = rn == LaneSrc::B || rm == LaneSrc::B;
                    let (ra, rb) = commit_fusion(self, reads_a, reads_b);
                    let pick = |s: LaneSrc| if s == LaneSrc::A { ra.unwrap() } else { rb.unwrap() };
                    self.emit(MInst::VexAluImm256 { op, rd, rn: pick(rn), rm: pick(rm), imm });
                    return true;
                }
            }
        }

        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_codegen::{CodegenContext, TargetIsa, Triple};

    /// Reference evaluator for `InLanePlan` on concrete 16-byte or 32-byte inputs.
    fn eval_in_lane_plan(plan: InLanePlan, wide: bool, a: &[u8; 32], b: &[u8; 32]) -> [u8; 32] {
        let pick = |s: LaneSrc| match s {
            LaneSrc::A => a,
            LaneSrc::B => b,
        };
        let nlanes = if wide { 2 } else { 1 };
        let mut out = [0u8; 32];
        match plan {
            InLanePlan::Zero => {}
            InLanePlan::Identity(s) => out[..nlanes * 16].copy_from_slice(&pick(s)[..nlanes * 16]),
            InLanePlan::ByteShift { src, ext, amt } => {
                let x = pick(src);
                let k = usize::from(amt);
                for h in 0..nlanes {
                    let off = h * 16;
                    for i in 0..16 {
                        out[off + i] = if ext == 7 {
                            if i < k { 0 } else { x[off + i - k] }
                        } else if i + k < 16 {
                            x[off + i + k]
                        } else {
                            0
                        };
                    }
                }
            }
            InLanePlan::Pmovzx { src, op } => {
                assert!(!wide);
                let x = pick(src);
                let (from_b, to_b) = match op {
                    sse::PMOVZXBW => (1, 2),
                    sse::PMOVZXBD => (1, 4),
                    sse::PMOVZXBQ => (1, 8),
                    sse::PMOVZXWD => (2, 4),
                    sse::PMOVZXWQ => (2, 8),
                    sse::PMOVZXDQ => (4, 8),
                    _ => panic!("unexpected pmovzx op: {op:?}"),
                };
                for k in 0..16 / to_b {
                    out[k * to_b..k * to_b + from_b].copy_from_slice(&x[k * from_b..(k + 1) * from_b]);
                }
            }
            InLanePlan::UnImm { src, op, imm } => {
                let x = pick(src);
                for h in 0..nlanes {
                    let off = h * 16;
                    match op {
                        sse::PSHUFD | sse::PERMILPS_IMM => {
                            for d in 0..4 {
                                let sel = usize::from((imm >> (2 * d)) & 3);
                                out[off + d * 4..off + d * 4 + 4].copy_from_slice(&x[off + sel * 4..off + sel * 4 + 4]);
                            }
                        }
                        sse::PSHUFLW => {
                            out[off + 8..off + 16].copy_from_slice(&x[off + 8..off + 16]);
                            for w in 0..4 {
                                let sel = usize::from((imm >> (2 * w)) & 3);
                                out[off + w * 2..off + w * 2 + 2].copy_from_slice(&x[off + sel * 2..off + sel * 2 + 2]);
                            }
                        }
                        sse::PSHUFHW => {
                            out[off..off + 8].copy_from_slice(&x[off..off + 8]);
                            for w in 0..4 {
                                let sel = usize::from((imm >> (2 * w)) & 3);
                                out[off + 8 + w * 2..off + 8 + w * 2 + 2]
                                    .copy_from_slice(&x[off + 8 + sel * 2..off + 8 + sel * 2 + 2]);
                            }
                        }
                        _ => panic!("unexpected UnImm op: {op:?}"),
                    }
                }
            }
            InLanePlan::Broadcast128 { src, op } => {
                assert!(!wide);
                let x = pick(src);
                let ew = if op == sse::VPBROADCASTB { 1 } else { 2 };
                for i in 0..16 {
                    out[i] = x[i % ew];
                }
            }
            InLanePlan::Unpack { op, rn, rm } => {
                let (x, y) = (pick(rn), pick(rm));
                let (ew, high) = match op {
                    sse::PUNPCKLBW => (1, false),
                    sse::PUNPCKHBW => (1, true),
                    sse::PUNPCKLWD => (2, false),
                    sse::PUNPCKHWD => (2, true),
                    sse::PUNPCKLDQ | sse::UNPCKLPS => (4, false),
                    sse::PUNPCKHDQ | sse::UNPCKHPS => (4, true),
                    sse::PUNPCKLQDQ | sse::UNPCKLPD => (8, false),
                    sse::PUNPCKHQDQ | sse::UNPCKHPD => (8, true),
                    _ => panic!("unexpected unpack op: {op:?}"),
                };
                let base = if high { 8 } else { 0 };
                for h in 0..nlanes {
                    let off = h * 16;
                    for e in 0..16 / ew {
                        let s = if e % 2 == 0 { x } else { y };
                        let se = e / 2;
                        out[off + e * ew..off + (e + 1) * ew]
                            .copy_from_slice(&s[off + base + se * ew..off + base + (se + 1) * ew]);
                    }
                }
            }
            InLanePlan::BinImm { op, rn, rm, imm } => {
                let (x, y) = (pick(rn), pick(rm));
                for h in 0..nlanes {
                    let off = h * 16;
                    match op {
                        sse::SHUFPS => {
                            for d in 0..4 {
                                let s = if d < 2 { x } else { y };
                                let sel = usize::from((imm >> (2 * d)) & 3);
                                out[off + d * 4..off + d * 4 + 4].copy_from_slice(&s[off + sel * 4..off + sel * 4 + 4]);
                            }
                        }
                        sse::SHUFPD => {
                            let s0 = usize::from((imm >> (2 * h)) & 1);
                            let s1 = usize::from((imm >> (2 * h + 1)) & 1);
                            out[off..off + 8].copy_from_slice(&x[off + s0 * 8..off + s0 * 8 + 8]);
                            out[off + 8..off + 16].copy_from_slice(&y[off + s1 * 8..off + s1 * 8 + 8]);
                        }
                        sse::PALIGNR => {
                            // `vpalignr dst, hi(x), lo(y), imm`
                            let mut cat = [0u8; 32];
                            cat[0..16].copy_from_slice(&y[off..off + 16]);
                            cat[16..32].copy_from_slice(&x[off..off + 16]);
                            let k = usize::from(imm);
                            for i in 0..16 {
                                out[off + i] = cat.get(i + k).copied().unwrap_or(0);
                            }
                        }
                        sse::PBLENDW => {
                            for w in 0..8 {
                                let s = if (imm >> w) & 1 != 0 { y } else { x };
                                out[off + w * 2..off + w * 2 + 2].copy_from_slice(&s[off + w * 2..off + w * 2 + 2]);
                            }
                        }
                        sse::VPBLENDD | sse::BLENDPS => {
                            for d in 0..4 {
                                let s = if (imm >> (h * 4 + d)) & 1 != 0 { y } else { x };
                                out[off + d * 4..off + d * 4 + 4].copy_from_slice(&s[off + d * 4..off + d * 4 + 4]);
                            }
                        }
                        _ => panic!("unexpected BinImm op: {op:?}"),
                    }
                }
            }
            InLanePlan::UnzipHi16 { rn, rm } => {
                let (x, y) = (pick(rn), pick(rm));
                for h in 0..nlanes {
                    let off = h * 16;
                    for d in 0..4 {
                        let ax = i32::from_le_bytes(x[off + d * 4..off + d * 4 + 4].try_into().unwrap()) >> 16;
                        let bx = i32::from_le_bytes(y[off + d * 4..off + d * 4 + 4].try_into().unwrap()) >> 16;
                        let sa = (ax.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16).to_le_bytes();
                        let sb = (bx.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16).to_le_bytes();
                        out[off + d * 2..off + d * 2 + 2].copy_from_slice(&sa);
                        out[off + 8 + d * 2..off + 8 + d * 2 + 2].copy_from_slice(&sb);
                    }
                }
            }
            InLanePlan::UnzipHi8 { rn, rm } => {
                let (x, y) = (pick(rn), pick(rm));
                for h in 0..nlanes {
                    let off = h * 16;
                    for w in 0..8 {
                        let aw = (u16::from_le_bytes(x[off + w * 2..off + w * 2 + 2].try_into().unwrap()) >> 8) as i16;
                        let bw = (u16::from_le_bytes(y[off + w * 2..off + w * 2 + 2].try_into().unwrap()) >> 8) as i16;
                        out[off + w] = aw.clamp(0, 255) as u8;
                        out[off + 8 + w] = bw.clamp(0, 255) as u8;
                    }
                }
            }
            InLanePlan::AndMask { src, mask } => {
                let x = pick(src);
                for i in 0..nlanes * 16 {
                    out[i] = x[i] & mask[i];
                }
            }
            InLanePlan::Pshufb1 { src, mask } => {
                let x = pick(src);
                for h in 0..nlanes {
                    let off = h * 16;
                    for i in 0..16 {
                        let c = mask[off + i];
                        out[off + i] = if c & 0x80 != 0 { 0 } else { x[off + usize::from(c & 15)] };
                    }
                }
            }
            InLanePlan::Pshufb2 { ma, mb } => {
                for h in 0..nlanes {
                    let off = h * 16;
                    for i in 0..16 {
                        let ca = ma[off + i];
                        let cb = mb[off + i];
                        let va = if ca & 0x80 != 0 { 0 } else { a[off + usize::from(ca & 15)] };
                        let vb = if cb & 0x80 != 0 { 0 } else { b[off + usize::from(cb & 15)] };
                        out[off + i] = va | vb;
                    }
                }
            }
        }
        out
    }

    fn eval_lanes(lanes: &[[LaneByte; 16]], a: &[u8; 32], b: &[u8; 32]) -> [u8; 32] {
        let mut out = [0u8; 32];
        for (h, lane) in lanes.iter().enumerate() {
            for (i, &lb) in lane.iter().enumerate() {
                out[h * 16 + i] = match lb {
                    LaneByte::Zero => 0,
                    LaneByte::Src(LaneSrc::A, k) => a[h * 16 + usize::from(k)],
                    LaneByte::Src(LaneSrc::B, k) => b[h * 16 + usize::from(k)],
                };
            }
        }
        out
    }

    fn check_plan(lanes: &[[LaneByte; 16]], avx: bool, avx2: bool) -> InLanePlan {
        let a: [u8; 32] = std::array::from_fn(|i| 0x10u8.wrapping_add(i as u8 * 3));
        let b: [u8; 32] = std::array::from_fn(|i| 0x90u8.wrapping_add(i as u8 * 5));
        let plan = plan_in_lane(lanes, avx, avx2, true, true, true).expect("plan");
        let want = eval_lanes(lanes, &a, &b);
        let got = eval_in_lane_plan(plan, lanes.len() == 2, &a, &b);
        assert_eq!(got, want, "plan {plan:?} mismatched reference for {lanes:?}");
        plan
    }

    fn lower(ir: &str) -> Vec<MInst> {
        lower_with_fast(ir, false)
    }

    fn lower_with_fast(ir: &str, fast: bool) -> Vec<MInst> {
        let m = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("{e}\n{ir}"));
        forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{ir}"));
        let (_, f) = m.defined_funcs().next().unwrap();
        let wide = f.uses_v256();
        let features = crate::X86Features::of(&m.decls, f);
        let mut c = LowerCtx { fast, ..LowerCtx::default() };
        c.set_features(features, wide, false);
        Lower { f, decls: &m.decls, c: &mut c, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
        c.insts
    }

    fn compile_x64(ir: &str) -> Result<Vec<u8>, forge_codegen::CodegenError> {
        let m = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("{e}\n{ir}"));
        forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{ir}"));
        let (_, f) = m.defined_funcs().next().unwrap();
        let isa = crate::X64Isa::new(Triple::parse("x86_64-unknown-linux-gnu").unwrap());
        let mut ctx = CodegenContext::default();
        Ok(isa.compile_function(&m.decls, f, &mut ctx)?.code)
    }

    #[test]
    fn exhaustive_plan_semantics_for_all_patterns() {
        // Byte shifts (1..=15) left and right, 128-bit and 256-bit AVX2.
        for k in 1..16u8 {
            let shl: [LaneByte; 16] = std::array::from_fn(|i| {
                if (i as u8) < k { LaneByte::Zero } else { LaneByte::Src(LaneSrc::A, i as u8 - k) }
            });
            assert_eq!(check_plan(&[shl], false, false), InLanePlan::ByteShift { src: LaneSrc::A, ext: 7, amt: k });
            assert_eq!(check_plan(&[shl, shl], true, true), InLanePlan::ByteShift { src: LaneSrc::A, ext: 7, amt: k });
            let shr: [LaneByte; 16] = std::array::from_fn(|i| {
                if (i as u8) + k < 16 { LaneByte::Src(LaneSrc::A, i as u8 + k) } else { LaneByte::Zero }
            });
            assert_eq!(check_plan(&[shr], false, false), InLanePlan::ByteShift { src: LaneSrc::A, ext: 3, amt: k });
            assert_eq!(check_plan(&[shr, shr], true, true), InLanePlan::ByteShift { src: LaneSrc::A, ext: 3, amt: k });
        }

        // PALIGNR (1..=15) for both operand orders and self-rotation.
        for k in 1..16u8 {
            let ab: [LaneByte; 16] = std::array::from_fn(|i| {
                if (i as u8) + k < 16 {
                    LaneByte::Src(LaneSrc::A, i as u8 + k)
                } else {
                    LaneByte::Src(LaneSrc::B, i as u8 + k - 16)
                }
            });
            if k == 8 {
                // `[a[8..16], b[0..8]]` is `[a2, a3, b0, b1]`: `shufps` (AVX1+, 1 cycle).
                assert_eq!(
                    check_plan(&[ab], false, false),
                    InLanePlan::BinImm { op: sse::SHUFPS, rn: LaneSrc::A, rm: LaneSrc::B, imm: 0x4E }
                );
                assert_eq!(
                    check_plan(&[ab, ab], true, true),
                    InLanePlan::BinImm { op: sse::SHUFPS, rn: LaneSrc::A, rm: LaneSrc::B, imm: 0x4E }
                );
            } else {
                assert_eq!(
                    check_plan(&[ab], false, false),
                    InLanePlan::BinImm { op: sse::PALIGNR, rn: LaneSrc::B, rm: LaneSrc::A, imm: k }
                );
                assert_eq!(
                    check_plan(&[ab, ab], true, true),
                    InLanePlan::BinImm { op: sse::PALIGNR, rn: LaneSrc::B, rm: LaneSrc::A, imm: k }
                );
            }

            // Self-rotation: multiples of 4 become PSHUFD, others PALIGNR.
            let rot: [LaneByte; 16] = std::array::from_fn(|i| LaneByte::Src(LaneSrc::A, ((i as u8) + k) & 15));
            let plan = check_plan(&[rot, rot], true, true);
            if k % 4 == 0 {
                assert!(matches!(plan, InLanePlan::UnImm { op: sse::PSHUFD, .. }), "k={k}: {plan:?}");
            } else {
                assert_eq!(plan, InLanePlan::BinImm { op: sse::PALIGNR, rn: LaneSrc::A, rm: LaneSrc::A, imm: k });
            }
        }

        // SHUFPS unzip_low (`0x88`) and unzip_high (`0xDD`).
        let unzip_lo_32: [LaneByte; 16] = [
            LaneByte::Src(LaneSrc::A, 0), LaneByte::Src(LaneSrc::A, 1), LaneByte::Src(LaneSrc::A, 2), LaneByte::Src(LaneSrc::A, 3),
            LaneByte::Src(LaneSrc::A, 8), LaneByte::Src(LaneSrc::A, 9), LaneByte::Src(LaneSrc::A, 10), LaneByte::Src(LaneSrc::A, 11),
            LaneByte::Src(LaneSrc::B, 0), LaneByte::Src(LaneSrc::B, 1), LaneByte::Src(LaneSrc::B, 2), LaneByte::Src(LaneSrc::B, 3),
            LaneByte::Src(LaneSrc::B, 8), LaneByte::Src(LaneSrc::B, 9), LaneByte::Src(LaneSrc::B, 10), LaneByte::Src(LaneSrc::B, 11),
        ];
        assert_eq!(
            check_plan(&[unzip_lo_32, unzip_lo_32], true, false),
            InLanePlan::BinImm { op: sse::SHUFPS, rn: LaneSrc::A, rm: LaneSrc::B, imm: 0x88 }
        );
        let unzip_hi_32: [LaneByte; 16] = [
            LaneByte::Src(LaneSrc::A, 4), LaneByte::Src(LaneSrc::A, 5), LaneByte::Src(LaneSrc::A, 6), LaneByte::Src(LaneSrc::A, 7),
            LaneByte::Src(LaneSrc::A, 12), LaneByte::Src(LaneSrc::A, 13), LaneByte::Src(LaneSrc::A, 14), LaneByte::Src(LaneSrc::A, 15),
            LaneByte::Src(LaneSrc::B, 4), LaneByte::Src(LaneSrc::B, 5), LaneByte::Src(LaneSrc::B, 6), LaneByte::Src(LaneSrc::B, 7),
            LaneByte::Src(LaneSrc::B, 12), LaneByte::Src(LaneSrc::B, 13), LaneByte::Src(LaneSrc::B, 14), LaneByte::Src(LaneSrc::B, 15),
        ];
        assert_eq!(
            check_plan(&[unzip_hi_32, unzip_hi_32], true, true),
            InLanePlan::BinImm { op: sse::SHUFPS, rn: LaneSrc::A, rm: LaneSrc::B, imm: 0xDD }
        );

        // SHUFPD with asymmetric 256-bit halves (`[a1, b0]` in lo, `[a0, b1]` in hi -> imm = 0x09).
        let q_lo: [LaneByte; 16] = std::array::from_fn(|i| {
            if i < 8 { LaneByte::Src(LaneSrc::A, 8 + i as u8) } else { LaneByte::Src(LaneSrc::B, (i - 8) as u8) }
        });
        let q_hi: [LaneByte; 16] = std::array::from_fn(|i| {
            if i < 8 { LaneByte::Src(LaneSrc::A, i as u8) } else { LaneByte::Src(LaneSrc::B, i as u8) }
        });
        assert_eq!(
            check_plan(&[q_lo, q_hi], true, false),
            InLanePlan::BinImm { op: sse::SHUFPD, rn: LaneSrc::A, rm: LaneSrc::B, imm: 0x09 }
        );

        // All 8 unpacks (`punpck{l,h}{bw,wd,dq,qdq}`).
        for (ew, high, op) in [
            (1usize, false, sse::PUNPCKLBW),
            (1, true, sse::PUNPCKHBW),
            (2, false, sse::PUNPCKLWD),
            (2, true, sse::PUNPCKHWD),
            (4, false, sse::PUNPCKLDQ),
            (4, true, sse::PUNPCKHDQ),
            (8, false, sse::PUNPCKLQDQ),
            (8, true, sse::PUNPCKHQDQ),
        ] {
            let off = if high { 8 } else { 0 };
            let lane: [LaneByte; 16] = std::array::from_fn(|i| {
                let e = i / ew;
                let s = if e % 2 == 0 { LaneSrc::A } else { LaneSrc::B };
                LaneByte::Src(s, (off + (e / 2) * ew + (i % ew)) as u8)
            });
            assert_eq!(check_plan(&[lane], false, false), InLanePlan::Unpack { op, rn: LaneSrc::A, rm: LaneSrc::B });
            assert_eq!(check_plan(&[lane, lane], true, true), InLanePlan::Unpack { op, rn: LaneSrc::A, rm: LaneSrc::B });
        }

        // PSHUFLW & PSHUFHW.
        let lw: [LaneByte; 16] = [
            LaneByte::Src(LaneSrc::A, 6), LaneByte::Src(LaneSrc::A, 7),
            LaneByte::Src(LaneSrc::A, 4), LaneByte::Src(LaneSrc::A, 5),
            LaneByte::Src(LaneSrc::A, 2), LaneByte::Src(LaneSrc::A, 3),
            LaneByte::Src(LaneSrc::A, 0), LaneByte::Src(LaneSrc::A, 1),
            LaneByte::Src(LaneSrc::A, 8), LaneByte::Src(LaneSrc::A, 9),
            LaneByte::Src(LaneSrc::A, 10), LaneByte::Src(LaneSrc::A, 11),
            LaneByte::Src(LaneSrc::A, 12), LaneByte::Src(LaneSrc::A, 13),
            LaneByte::Src(LaneSrc::A, 14), LaneByte::Src(LaneSrc::A, 15),
        ];
        assert_eq!(check_plan(&[lw, lw], true, true), InLanePlan::UnImm { src: LaneSrc::A, op: sse::PSHUFLW, imm: 0x1B });
        let hw: [LaneByte; 16] = [
            LaneByte::Src(LaneSrc::A, 0), LaneByte::Src(LaneSrc::A, 1),
            LaneByte::Src(LaneSrc::A, 2), LaneByte::Src(LaneSrc::A, 3),
            LaneByte::Src(LaneSrc::A, 4), LaneByte::Src(LaneSrc::A, 5),
            LaneByte::Src(LaneSrc::A, 6), LaneByte::Src(LaneSrc::A, 7),
            LaneByte::Src(LaneSrc::A, 14), LaneByte::Src(LaneSrc::A, 15),
            LaneByte::Src(LaneSrc::A, 12), LaneByte::Src(LaneSrc::A, 13),
            LaneByte::Src(LaneSrc::A, 10), LaneByte::Src(LaneSrc::A, 11),
            LaneByte::Src(LaneSrc::A, 8), LaneByte::Src(LaneSrc::A, 9),
        ];
        assert_eq!(check_plan(&[hw, hw], true, true), InLanePlan::UnImm { src: LaneSrc::A, op: sse::PSHUFHW, imm: 0x1B });

        // 16-bit and 8-bit odd unzips (`UnzipHi16`, `UnzipHi8`).
        let unzip_hi_16: [LaneByte; 16] = std::array::from_fn(|i| {
            let s = if i < 8 { LaneSrc::A } else { LaneSrc::B };
            let w = (i % 8) / 2;
            LaneByte::Src(s, (w * 4 + 2 + (i % 2)) as u8)
        });
        assert_eq!(check_plan(&[unzip_hi_16, unzip_hi_16], true, true), InLanePlan::UnzipHi16 { rn: LaneSrc::A, rm: LaneSrc::B });

        let unzip_hi_8: [LaneByte; 16] = std::array::from_fn(|i| {
            let s = if i < 8 { LaneSrc::A } else { LaneSrc::B };
            LaneByte::Src(s, ((i % 8) * 2 + 1) as u8)
        });
        assert_eq!(check_plan(&[unzip_hi_8, unzip_hi_8], true, true), InLanePlan::UnzipHi8 { rn: LaneSrc::A, rm: LaneSrc::B });

        // Word blend (`PBLENDW`) and 256-bit asymmetric dword blend (`VPBLENDD` / `BLENDPS`).
        let bw: [LaneByte; 16] = std::array::from_fn(|i| {
            let s = if (i / 2) % 2 == 1 { LaneSrc::B } else { LaneSrc::A };
            LaneByte::Src(s, i as u8)
        });
        assert_eq!(
            check_plan(&[bw, bw], true, true),
            InLanePlan::BinImm { op: sse::PBLENDW, rn: LaneSrc::A, rm: LaneSrc::B, imm: 0xAA }
        );
        let bd_lo: [LaneByte; 16] = std::array::from_fn(|i| {
            LaneByte::Src(if i < 4 { LaneSrc::B } else { LaneSrc::A }, i as u8)
        });
        let bd_hi: [LaneByte; 16] = std::array::from_fn(|i| {
            LaneByte::Src(if i >= 12 { LaneSrc::B } else { LaneSrc::A }, i as u8)
        });
        assert_eq!(
            check_plan(&[bd_lo, bd_hi], true, true),
            InLanePlan::BinImm { op: sse::VPBLENDD, rn: LaneSrc::A, rm: LaneSrc::B, imm: 0x81 }
        );
        assert_eq!(
            check_plan(&[bd_lo, bd_hi], true, false),
            InLanePlan::BinImm { op: sse::BLENDPS, rn: LaneSrc::A, rm: LaneSrc::B, imm: 0x81 }
        );

        // Zero-masking in-place (`AndMask`).
        let mask_lane: [LaneByte; 16] = std::array::from_fn(|i| {
            if i % 4 == 3 { LaneByte::Zero } else { LaneByte::Src(LaneSrc::A, i as u8) }
        });
        assert!(matches!(check_plan(&[mask_lane, mask_lane], true, true), InLanePlan::AndMask { .. }));
    }

    #[test]
    fn pshufb_edge_cases_high_bit_zeroing_and_low_4bit_wrap() {
        // Control bytes in 0x10..=0x7F wrap modulo 16; 0x80..=0xFF zero the output byte.
        // Mask `[0x80, 0xFF, 0x10, 0x21, 0x32, 0x43, 0x54, 0x65, 0x76, 0x17, 0x28, 0x39, 0x4A, 0x5B, 0x6C, 0x7D]`
        // is semantically identical to `pslldq x, 2`!
        let ctrl: [u8; 16] = [0x80, 0xFF, 0x10, 0x21, 0x32, 0x43, 0x54, 0x65, 0x76, 0x17, 0x28, 0x39, 0x4A, 0x5B, 0x6C, 0x7D];
        let lane: [LaneByte; 16] = std::array::from_fn(|i| pshufb_byte(LaneSrc::A, ctrl[i]));
        assert_eq!(check_plan(&[lane], false, false), InLanePlan::ByteShift { src: LaneSrc::A, ext: 7, amt: 2 });
        assert_eq!(check_plan(&[lane, lane], true, true), InLanePlan::ByteShift { src: LaneSrc::A, ext: 7, amt: 2 });

        // Mixed zero + permuted bytes MUST stay `Pshufb1`, never miscompiled to shift or mask!
        let mixed: [u8; 16] = [0x80, 3, 2, 0x81, 1, 0, 0xFF, 7, 6, 5, 4, 0x80, 15, 14, 13, 12];
        let mixed_lane: [LaneByte; 16] = std::array::from_fn(|i| pshufb_byte(LaneSrc::A, mixed[i]));
        assert!(matches!(check_plan(&[mixed_lane, mixed_lane], true, true), InLanePlan::Pshufb1 { .. }));

        // All high-bit-set mask -> Zero.
        let all_hi: [LaneByte; 16] = std::array::from_fn(|i| pshufb_byte(LaneSrc::A, 0x80 + i as u8));
        assert_eq!(check_plan(&[all_hi, all_hi], true, true), InLanePlan::Zero);

        // 256-bit broadcast of byte 0 in each lane (`[0; 32]`) must NOT become cross-lane `vpbroadcastb`!
        let b0: [LaneByte; 16] = [LaneByte::Src(LaneSrc::A, 0); 16];
        assert!(matches!(check_plan(&[b0, b0], true, true), InLanePlan::Pshufb1 { .. }));
        // Whereas 128-bit with AVX2 CAN become `vpbroadcastb xmm, xmm`.
        assert_eq!(check_plan(&[b0], true, true), InLanePlan::Broadcast128 { src: LaneSrc::A, op: sse::VPBROADCASTB });
        // And 128-bit WITHOUT AVX2 must NOT emit `vpbroadcastb`!
        assert!(matches!(check_plan(&[b0], true, false), InLanePlan::Pshufb1 { .. }));
    }

    #[test]
    fn feature_gate_negative_tests_avx1_vs_avx2() {
        // Without AVX2 (AVX1 only), 256-bit byte shifts, palignr, pshufd, pshuflw,
        // punpcklbw, and pshufb must NOT emit AVX2 integer YMM instructions.
        let shl2: [LaneByte; 16] = std::array::from_fn(|i| {
            if i < 2 { LaneByte::Zero } else { LaneByte::Src(LaneSrc::A, (i - 2) as u8) }
        });
        assert!(plan_in_lane(&[shl2, shl2], true, false, true, true, true).is_none());

        let palignr3: [LaneByte; 16] = std::array::from_fn(|i| {
            if i + 3 < 16 { LaneByte::Src(LaneSrc::A, (i + 3) as u8) } else { LaneByte::Src(LaneSrc::B, (i + 3 - 16) as u8) }
        });
        assert!(plan_in_lane(&[palignr3, palignr3], true, false, true, true, true).is_none());

        let unpcklbw: [LaneByte; 16] = std::array::from_fn(|i| {
            LaneByte::Src(if i % 2 == 0 { LaneSrc::A } else { LaneSrc::B }, (i / 2) as u8)
        });
        assert!(plan_in_lane(&[unpcklbw, unpcklbw], true, false, true, true, true).is_none());

        // Under AVX1, 256-bit dword permute uses `vpermilps` (AVX1), NOT `vpshufd` (AVX2).
        let drev: [LaneByte; 16] = std::array::from_fn(|i| {
            let d = 3 - (i / 4);
            LaneByte::Src(LaneSrc::A, (d * 4 + (i % 4)) as u8)
        });
        assert_eq!(
            check_plan(&[drev, drev], true, false),
            InLanePlan::UnImm { src: LaneSrc::A, op: sse::PERMILPS_IMM, imm: 0x1B }
        );

        // Under AVX1, `VConcat(Shuffle, Shuffle)` doing byte shift must NOT emit `vpslldq ymm`,
        // and cross-lane 4x64 permute must NOT emit `vpermq`.
        let ir_avx1_shl = r#"
func @f(v256) -> v256 export target_features "avx" {
block0(a: v256):
  z = vconst 0, 0
  al = vhalf.lo a
  ah = vhalf.hi a
  r0 = shuffle al, z, [16, 16, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
  r1 = shuffle ah, z, [16, 16, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
  r = vconcat r0, r1
  return r
}
"#;
        let insts = lower(ir_avx1_shl);
        assert!(
            !insts.iter().any(|i| matches!(i, MInst::VexShiftImm256 { .. } | MInst::VexUnImm256 { op: sse::VPERMQ, .. })),
            "AVX1-only must not emit AVX2 256-bit integer ops: {insts:#?}"
        );
        // Each 128-bit half still uses VEX.128 `vpslldq xmm` (which IS valid on AVX1!).
        assert_eq!(
            insts.iter().filter(|i| matches!(i, MInst::VShiftImm { op: sse::PSHIFTQ, ext: 7, amt: 2, .. })).count(),
            2,
            "{insts:#?}"
        );
        compile_x64(ir_avx1_shl).expect("AVX1 compiles cleanly");

        // Same IR with `+avx2` fuses into a single `vpslldq ymm, ymm, 2`!
        let ir_avx2_shl = ir_avx1_shl.replace("target_features \"avx\"", "target_features \"avx2\"");
        let insts2 = lower(&ir_avx2_shl);
        assert_eq!(
            insts2.iter().filter(|i| matches!(i, MInst::VexShiftImm256 { op: sse::PSHIFTQ, ext: 7, amt: 2, .. })).count(),
            1,
            "{insts2:#?}"
        );
        assert!(!insts2.iter().any(|i| matches!(i, MInst::VHalfHi { .. } | MInst::VConcat { .. })), "{insts2:#?}");
        compile_x64(&ir_avx2_shl).expect("AVX2 compiles cleanly");

        // Cross-lane `vpermq` on AVX1 vs AVX2:
        let ir_vpermq_avx1 = r#"
func @f(v256) -> v256 export target_features "avx" {
block0(a: v256):
  al = vhalf.lo a
  ah = vhalf.hi a
  r0 = shuffle al, ah, [8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31]
  r1 = shuffle al, ah, [0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23]
  r = vconcat r0, r1
  return r
}
"#;
        let insts_p1 = lower(ir_vpermq_avx1);
        assert!(!insts_p1.iter().any(|i| matches!(i, MInst::VexUnImm256 { op: sse::VPERMQ, .. })), "{insts_p1:#?}");
        let ir_vpermq_avx2 = ir_vpermq_avx1.replace("target_features \"avx\"", "target_features \"avx2\"");
        let insts_p2 = lower(&ir_vpermq_avx2);
        assert_eq!(
            insts_p2.iter().filter(|i| matches!(i, MInst::VexUnImm256 { op: sse::VPERMQ, imm: 0x8D, .. })).count(),
            1,
            "{insts_p2:#?}"
        );
    }

    #[test]
    fn j2k_style_slide_within_blocks_and_unzip_eliminates_vpshufb() {
        // Models j2k's AVX2 Tier-1 direct decode shuffle cluster:
        // 1. `slide_within_blocks::<2>` (left shift by 8 bytes with zero via `vpshufb_256`)
        // 2. `slide_within_blocks::<3>` (left shift by 12 bytes with zero via `vpshufb_256`)
        // 3. Sliding window across two vectors via `vpshufb_256(a, ma) | vpshufb_256(b, mb)` -> `vpalignr`
        // 4. `u32x8::unzip_low` via `vpshufb_256(a, ma) | vpshufb_256(b, mb)` -> `vshufps 0x88`
        // 5. `u32x8::unzip_high` via `vpshufb_256(a, ma) | vpshufb_256(b, mb)` -> `vshufps 0xDD`
        // 6. `u16x16::unzip_high` via `vpshufb_256(a, ma) | vpshufb_256(b, mb)` -> `vpsrad 16` + `vpackssdw`
        // 7. Constant-mask `vpshufb_256` dword reverse -> `vpshufd 0x1B`
        // 8. Genuine arbitrary byte permutation -> stays 1 `vpshufb` with pool memory operand (`VexAluPool256`)!
        let ir = r#"
decl @__forge_x86_vpshufb_256(v256, v256) -> v256 import nounwind

func @j2k_shuffles(v256, v256) -> v256 export target_features "avx2" {
block0(a: v256, b: v256):
  ; 1. slide_within_blocks::<2> on u32x8 (shift left 8 bytes, zero fill)
  m1_lo = vconst 0x8080808080808080, 0x0706050403020100
  m1 = vconcat m1_lo, m1_lo
  s1 = call @__forge_x86_vpshufb_256(a, m1)

  ; 2. slide_within_blocks::<3> on u32x8 (shift left 12 bytes, zero fill)
  m2_lo = vconst 0x8080808080808080, 0x0302010080808080
  m2 = vconcat m2_lo, m2_lo
  s2 = call @__forge_x86_vpshufb_256(b, m2)

  ; 3. Sliding align across (a, b) by 4 bytes: `[a[4..16], b[0..4]]` -> `vpalignr b, a, 4`
  ma3_lo = vconst 0x0b0a090807060504, 0x808080800f0e0d0c
  ma3 = vconcat ma3_lo, ma3_lo
  mb3_lo = vconst 0x8080808080808080, 0x0302010080808080
  mb3 = vconcat mb3_lo, mb3_lo
  t3a = call @__forge_x86_vpshufb_256(s1, ma3)
  t3b = call @__forge_x86_vpshufb_256(s2, mb3)
  s3 = vbor.i8x32 t3a, t3b

  ; 4. u32x8 unzip_low: `[a0, a2, b0, b2]` -> `vshufps 0x88`
  ma4_lo = vconst 0x0b0a090803020100, 0x8080808080808080
  ma4 = vconcat ma4_lo, ma4_lo
  mb4_lo = vconst 0x8080808080808080, 0x0b0a090803020100
  mb4 = vconcat mb4_lo, mb4_lo
  t4a = call @__forge_x86_vpshufb_256(s3, ma4)
  t4b = call @__forge_x86_vpshufb_256(a, mb4)
  s4 = vbor.i8x32 t4a, t4b

  ; 5. u32x8 unzip_high: `[a1, a3, b1, b3]` -> `vshufps 0xDD`
  ma5_lo = vconst 0x0f0e0d0c07060504, 0x8080808080808080
  ma5 = vconcat ma5_lo, ma5_lo
  mb5_lo = vconst 0x8080808080808080, 0x0f0e0d0c07060504
  mb5 = vconcat mb5_lo, mb5_lo
  t5a = call @__forge_x86_vpshufb_256(s4, ma5)
  t5b = call @__forge_x86_vpshufb_256(b, mb5)
  s5 = vbor.i8x32 t5a, t5b

  ; 6. u16x16 unzip_high -> `vpsrad 16` + `vpackssdw`
  ma6_lo = vconst 0x0f0e0b0a07060302, 0x8080808080808080
  ma6 = vconcat ma6_lo, ma6_lo
  mb6_lo = vconst 0x8080808080808080, 0x0f0e0b0a07060302
  mb6 = vconcat mb6_lo, mb6_lo
  t6a = call @__forge_x86_vpshufb_256(s5, ma6)
  t6b = call @__forge_x86_vpshufb_256(a, mb6)
  s6 = vbor.i8x32 t6a, t6b

  ; 7. Dword reverse -> `vpshufd 0x1B`
  m7_lo = vconst 0x0b0a09080f0e0d0c, 0x0302010007060504
  m7 = vconcat m7_lo, m7_lo
  s7 = call @__forge_x86_vpshufb_256(s6, m7)

  ; 8. Genuine arbitrary byte LUT (must stay 1 `vpshufb` with pool operand)
  m8_lo = vconst 0x0002010703050406, 0x800f0e0d0c0b0a09
  m8 = vconcat m8_lo, m8_lo
  s8 = call @__forge_x86_vpshufb_256(s7, m8)
  return s8
}
"#;
        let insts = lower(ir);
        let pshufb_reg = insts.iter().filter(|i| matches!(i, MInst::VexAlu256 { op: sse::PSHUFB, .. })).count();
        let pshufb_pool = insts.iter().filter(|i| matches!(i, MInst::VexAluPool256 { op: sse::PSHUFB, .. })).count();
        let vconst256 = insts.iter().filter(|i| matches!(i, MInst::VConst256 { .. })).count();
        // Out of 12 original `vpshufb_256` calls + 12 `VConst256` loads:
        // 0 register-mask `vpshufb`, 0 `VConst256`, and only 1 pool-folded `vpshufb`!
        assert_eq!(pshufb_reg, 0, "unexpected register vpshufb: {insts:#?}");
        assert_eq!(pshufb_pool, 1, "expected exactly 1 pool vpshufb: {insts:#?}");
        assert_eq!(vconst256, 0, "all constant loads should be eliminated or folded: {insts:#?}");
        assert_eq!(insts.iter().filter(|i| matches!(i, MInst::VexShiftImm256 { op: sse::PSHIFTQ, ext: 7, amt: 8, .. })).count(), 1);
        assert_eq!(insts.iter().filter(|i| matches!(i, MInst::VexShiftImm256 { op: sse::PSHIFTQ, ext: 7, amt: 12, .. })).count(), 1);
        assert_eq!(insts.iter().filter(|i| matches!(i, MInst::VexAluImm256 { op: sse::PALIGNR, imm: 4, .. })).count(), 1);
        assert_eq!(insts.iter().filter(|i| matches!(i, MInst::VexAluImm256 { op: sse::SHUFPS, imm: 0x88, .. })).count(), 1);
        assert_eq!(insts.iter().filter(|i| matches!(i, MInst::VexAluImm256 { op: sse::SHUFPS, imm: 0xDD, .. })).count(), 1);
        assert_eq!(insts.iter().filter(|i| matches!(i, MInst::VexAlu256 { op: sse::PACKSSDW, .. })).count(), 1);
        assert_eq!(insts.iter().filter(|i| matches!(i, MInst::VexUnImm256 { op: sse::PSHUFD, imm: 0x1B, .. })).count(), 1);
        compile_x64(ir).expect("j2k shuffle cluster compiles cleanly");
    }

    #[test]
    fn non_disjoint_vpshufb_bor_is_not_mis_fused() {
        // Both masks write to byte 0 (`ma[0] = 0`, `mb[0] = 0`): MUST NOT fuse!
        let ir = r#"
decl @__forge_x86_vpshufb_256(v256, v256) -> v256 import nounwind

func @overlap(v256, v256) -> v256 export target_features "avx2" {
block0(a: v256, b: v256):
  m_lo = vconst 0x8080808080808000, 0x8080808080808080
  m = vconcat m_lo, m_lo
  ta = call @__forge_x86_vpshufb_256(a, m)
  tb = call @__forge_x86_vpshufb_256(b, m)
  r = vbor.i8x32 ta, tb
  return r
}
"#;
        let insts = lower(ir);
        assert_eq!(insts.iter().filter(|i| matches!(i, MInst::VexAlu256 { op: sse::POR, .. })).count(), 1, "{insts:#?}");
        // Each side individually simplifies to `vpand [rip+const]` (in-place byte 0 mask), not fused!
        assert_eq!(insts.iter().filter(|i| matches!(i, MInst::VexAluPool256 { op: sse::PAND, .. })).count(), 2, "{insts:#?}");
    }

    #[test]
    fn shuffle128_byte_shifts_unpacks_word_shuffles_and_blends() {
        let ir = r#"
func @shuf128(v128, v128) -> v128 export {
block0(a: v128, b: v128):
  z = vconst 0, 0
  ; pslldq 3
  s1 = shuffle a, z, [16, 16, 16, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
  ; psrldq 5
  s2 = shuffle s1, z, [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 16, 16, 16, 16]
  ; punpcklbw
  s3 = shuffle s2, b, [0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23]
  ; pshuflw 0x1B
  s4 = shuffle s3, s3, [6, 7, 4, 5, 2, 3, 0, 1, 8, 9, 10, 11, 12, 13, 14, 15]
  ; pshufhw 0x1B
  s5 = shuffle s4, s4, [0, 1, 2, 3, 4, 5, 6, 7, 14, 15, 12, 13, 10, 11, 8, 9]
  ; pblendw 0xAA
  s6 = shuffle s5, b, [0, 1, 18, 19, 4, 5, 22, 23, 8, 9, 26, 27, 12, 13, 30, 31]
  ; punpckldq
  s7 = shuffle s6, a, [0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23]
  return s7
}
"#;
        let insts = lower(ir);
        assert_eq!(insts.iter().filter(|i| matches!(i, MInst::VAlu { op: sse::PSHUFB, .. } | MInst::VAluPoolV { op: sse::PSHUFB, .. })).count(), 0, "{insts:#?}");
        assert_eq!(insts.iter().filter(|i| matches!(i, MInst::VShiftImm { op: sse::PSHIFTQ, ext: 7, amt: 3, .. })).count(), 1, "{insts:#?}");
        assert_eq!(insts.iter().filter(|i| matches!(i, MInst::VShiftImm { op: sse::PSHIFTQ, ext: 3, amt: 5, .. })).count(), 1, "{insts:#?}");
        assert_eq!(insts.iter().filter(|i| matches!(i, MInst::VAlu { op: sse::PUNPCKLBW, .. })).count(), 1, "{insts:#?}");
        assert_eq!(insts.iter().filter(|i| matches!(i, MInst::VUnImm { op: sse::PSHUFLW, imm: 0x1B, .. })).count(), 1, "{insts:#?}");
        assert_eq!(insts.iter().filter(|i| matches!(i, MInst::VUnImm { op: sse::PSHUFHW, imm: 0x1B, .. })).count(), 1, "{insts:#?}");
        assert_eq!(insts.iter().filter(|i| matches!(i, MInst::VAluImm { op: sse::PBLENDW, imm: 0xAA, .. })).count(), 1, "{insts:#?}");
        assert_eq!(insts.iter().filter(|i| matches!(i, MInst::VAlu { op: sse::PUNPCKLDQ, .. })).count(), 1, "{insts:#?}");
        compile_x64(ir).expect("128-bit shuffles compile cleanly");
    }

    #[test]
    fn vpsrldq_or_vpslldq_fuses_to_vpalignr() {
        let ir = r#"
decl @__forge_x86_vpsrldq_256_6(v256) -> v256 import nounwind
decl @__forge_x86_vpslldq_256_10(v256) -> v256 import nounwind

func @slide(v256, v256) -> v256 export target_features "avx2" {
block0(a: v256, b: v256):
  lo = call @__forge_x86_vpsrldq_256_6(a)
  hi = call @__forge_x86_vpslldq_256_10(b)
  r = vbor.i8x32 lo, hi
  return r
}
"#;
        let insts = lower(ir);
        assert_eq!(
            insts.iter().filter(|i| matches!(i, MInst::VexAluImm256 { op: sse::PALIGNR, imm: 6, .. })).count(),
            1,
            "{insts:#?}"
        );
        assert!(!insts.iter().any(|i| matches!(i, MInst::VexShiftImm256 { .. } | MInst::VexAlu256 { op: sse::POR, .. })), "{insts:#?}");
        compile_x64(ir).expect("vpalignr fusion compiles cleanly");
    }

    #[test]
    fn fast_o0_mode_compiles_shuffles_cleanly() {
        let ir = r#"
decl @__forge_x86_vpshufb_256(v256, v256) -> v256 import nounwind

func @o0_shuf(v256, v256) -> v256 export target_features "avx2" {
block0(a: v256, b: v256):
  m_lo = vconst 0x8080808080808080, 0x0706050403020100
  m = vconcat m_lo, m_lo
  s = call @__forge_x86_vpshufb_256(a, m)
  return s
}
"#;
        let insts = lower_with_fast(ir, true);
        assert_eq!(
            insts.iter().filter(|i| matches!(i, MInst::VexShiftImm256 { op: sse::PSHIFTQ, ext: 7, amt: 8, .. })).count(),
            1,
            "{insts:#?}"
        );
    }

    #[test]
    fn const_pshufb_128_and_vpalignr_256_edge_cases() {
        let ir128 = r#"
decl @__forge_x86_pshufb(v128, v128) -> v128 import nounwind

func @pshufb128(v128) -> v128 export {
block0(a: v128):
  m_shl = vconst 0x05040302010080ff, 0x0d0c0b0a09080706
  s1 = call @__forge_x86_pshufb(a, m_shl)
  m_zext = vconst 0x8003800280018000, 0x8007800680058004
  s2 = call @__forge_x86_pshufb(s1, m_zext)
  m_rot = vconst 0x0a09080706050403, 0x0201000f0e0d0c0b
  s3 = call @__forge_x86_pshufb(s2, m_rot)
  m_lut = vconst 0x0002010703050406, 0x800f0e0d0c0b0a09
  s4 = call @__forge_x86_pshufb(s3, m_lut)
  return s4
}
"#;
        let insts = lower(ir128);
        assert_eq!(insts.iter().filter(|i| matches!(i, MInst::VShiftImm { op: sse::PSHIFTQ, ext: 7, amt: 2, .. })).count(), 1, "{insts:#?}");
        assert_eq!(insts.iter().filter(|i| matches!(i, MInst::VUn { op: sse::PMOVZXBW, .. })).count(), 1, "{insts:#?}");
        assert_eq!(insts.iter().filter(|i| matches!(i, MInst::VAluImm { op: sse::PALIGNR, imm: 3, .. })).count(), 1, "{insts:#?}");
        assert_eq!(insts.iter().filter(|i| matches!(i, MInst::VAluPoolV { op: sse::PSHUFB, wide: false, .. })).count(), 1, "{insts:#?}");
        assert_eq!(insts.iter().filter(|i| matches!(i, MInst::VAlu { op: sse::PSHUFB, .. })).count(), 0, "{insts:#?}");
        assert_eq!(insts.iter().filter(|i| matches!(i, MInst::VConst { .. })).count(), 0, "{insts:#?}");
        compile_x64(ir128).expect("128-bit const pshufb compiles cleanly");

        let ir_align = r#"
decl @__forge_x86_vpalignr_256_0(v256, v256) -> v256 import nounwind
decl @__forge_x86_vpalignr_256_4(v256, v256) -> v256 import nounwind
decl @__forge_x86_vpalignr_256_6(v256, v256) -> v256 import nounwind
decl @__forge_x86_vpalignr_256_16(v256, v256) -> v256 import nounwind
decl @__forge_x86_vpalignr_256_20(v256, v256) -> v256 import nounwind

func @align_edges(v256, v256) -> v256 export target_features "avx2" {
block0(a: v256, b: v256):
  z128 = vconst 0, 0
  z = vconcat z128, z128
  s1 = call @__forge_x86_vpalignr_256_4(z, a)
  s2 = call @__forge_x86_vpalignr_256_6(s1, z)
  s3 = call @__forge_x86_vpalignr_256_20(s2, b)
  s4 = call @__forge_x86_vpalignr_256_0(b, s3)
  s5 = call @__forge_x86_vpalignr_256_16(s4, b)
  return s5
}
"#;
        let insts2 = lower(ir_align);
        assert_eq!(insts2.iter().filter(|i| matches!(i, MInst::VexAluImm256 { op: sse::PALIGNR, .. })).count(), 0, "{insts2:#?}");
        // `vpalignr(0, a, 4)` -> `vpsrldq 4`; `vpalignr(s1, 0, 6)` -> `vpslldq 10`; `vpalignr(s2, b, 20)` -> `vpsrldq 4`.
        assert_eq!(insts2.iter().filter(|i| matches!(i, MInst::VexShiftImm256 { op: sse::PSHIFTQ, ext: 3, amt: 4, .. })).count(), 2, "{insts2:#?}");
        assert_eq!(insts2.iter().filter(|i| matches!(i, MInst::VexShiftImm256 { op: sse::PSHIFTQ, ext: 7, amt: 10, .. })).count(), 1, "{insts2:#?}");
        compile_x64(ir_align).expect("vpalignr edge cases compile cleanly");
    }

    #[test]
    fn vconcat_broadcast_and_vperm2i128_zero_and_avx512_compile() {
        let ir_bcast = r#"
func @bcast(v128) -> v256 export target_features "avx2" {
block0(a: v128):
  s = shuffle a, a, [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
  r = vconcat s, s
  return r
}
"#;
        let insts = lower(ir_bcast);
        assert_eq!(insts.iter().filter(|i| matches!(i, MInst::VexUn256 { op: sse::VPBROADCASTB, .. })).count(), 1, "{insts:#?}");

        let ir_zero_perm = r#"
func @hi_zero(v256) -> v256 export target_features "avx2" {
block0(a: v256):
  z = vconst 0, 0
  ah = vhalf.hi a
  r = vconcat ah, z
  return r
}
"#;
        let insts2 = lower(ir_zero_perm);
        assert_eq!(insts2.iter().filter(|i| matches!(i, MInst::VexAluImm256 { op: sse::VPERM2I128, imm: 0x81, .. })).count(), 1, "{insts2:#?}");

        // Verify full compilation (including regalloc + upper.rs EVEX interaction) across all triples and AVX2/AVX512.
        let template = r#"
decl @__forge_x86_vpshufb_256(v256, v256) -> v256 import nounwind

func @shuf_full(v256, v256) -> v256 export target_features "{feat}" {
block0(a: v256, b: v256):
  m1_lo = vconst 0x8080808080808080, 0x0706050403020100
  m1 = vconcat m1_lo, m1_lo
  s1 = call @__forge_x86_vpshufb_256(a, m1)
  ma_lo = vconst 0x0b0a090803020100, 0x8080808080808080
  ma = vconcat ma_lo, ma_lo
  mb_lo = vconst 0x8080808080808080, 0x0b0a090803020100
  mb = vconcat mb_lo, mb_lo
  ta = call @__forge_x86_vpshufb_256(s1, ma)
  tb = call @__forge_x86_vpshufb_256(b, mb)
  s2 = vbor.i8x32 ta, tb
  m3_lo = vconst 0x0002010703050406, 0x800f0e0d0c0b0a09
  m3 = vconcat m3_lo, m3_lo
  s3 = call @__forge_x86_vpshufb_256(s2, m3)
  return s3
}
"#;
        for triple_str in ["x86_64-unknown-linux-gnu", "x86_64-apple-darwin", "x86_64-pc-windows-msvc"] {
            let isa = crate::X64Isa::new(Triple::parse(triple_str).unwrap());
            let mut ctx = CodegenContext::default();
            for feat in ["avx2", "avx512f,avx512vl,avx512bw,avx512dq"] {
                let src = template.replace("{feat}", feat);
                let m = forge_ir::parse::parse_module(&src).unwrap();
                forge_ir::verify::verify_module(&m).unwrap();
                let (_, f) = m.defined_funcs().next().unwrap();
                isa.compile_function(&m.decls, f, &mut ctx).unwrap_or_else(|e| panic!("{triple_str} {feat}: {e:?}"));
            }
        }
    }

    #[test]
    fn avx_broadcast_shuffle_of_load_v128_emits_vbroadcastss() {
        let ir = r#"func @f(i64) -> v128 export target_features "avx" {
block0(p: i64):
  v = load.v128 notrap p
  b0 = shuffle v, v, [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3]
  b2 = shuffle v, v, [8, 9, 10, 11, 8, 9, 10, 11, 8, 9, 10, 11, 8, 9, 10, 11]
  r = vfadd.f32x4 b0, b2
  return r
}
"#;
        let insts = lower(ir);
        let bcasts = insts.iter().filter(|i| matches!(i, MInst::VexBroadcastMem { op: sse::BROADCASTSS, wide: false, .. })).count();
        assert_eq!(bcasts, 2, "expected 2 vbroadcastss memory ops:\n{insts:#?}");
    }

}
