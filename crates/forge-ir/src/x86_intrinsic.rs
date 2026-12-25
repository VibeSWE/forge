//! Shared registry of `__forge_x86_*` backend pseudo-op intrinsics.
//!
//! Calls to imported functions whose names start with [`X86_INTRINSIC_PREFIX`]
//! are lowered in place by `forge-x86_64` instead of emitting a normal call.
//! Keeping the canonical table in `forge-ir` lets `forge-opt` (purity,
//! `no_write`, inline cost) and `forge-x86_64` (instruction selection) share
//! one source of truth with zero drift.

/// Prefix for backend-lowered x86-64 instruction pseudo-ops.
pub const X86_INTRINSIC_PREFIX: &str = "__forge_x86_";

/// Prefix for in-place x86-64 inline `asm!` blocks (not part of the pseudo-op
/// table; always treated as impure and position-sensitive).
pub const X86_ASM_PREFIX: &str = "__forge_x86_asm_";

/// Immediate suffix rule for a pseudo-op entry.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum X86ImmKind {
    /// Exact symbol `__forge_x86_<name>` with no `_<imm>` suffix.
    None,
    /// `__forge_x86_<name>_<imm>` with any `u8` immediate (`0..=255`).
    U8,
    /// `__forge_x86_<name>_<imm>` with a `u8` immediate strictly below `max`.
    U8Below(u8),
}

/// High-level lowering family of an x86-64 backend pseudo-op.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum X86IntrinsicKind {
    /// Raw fixed-ABI call (`cpuid`, `xgetbv`) with call clobbers.
    RawCall,
    /// Advisory cache prefetch hint (`prefetch`).
    Prefetch,
    /// Hardware x86-64 fence instruction (`mfence`, `lfence`, `sfence`).
    Fence,
    /// Two-operand 128-bit SSE/SSSE3/SSE4.1/AES/SHA vector ALU instruction.
    SseBinary,
    /// Two-operand 128-bit SSE/PCLMUL/SHA/SSE4.1 instruction with an immediate byte.
    SseBinaryImm,
    /// One-operand 128-bit SSE/AES/SSE4.1 vector instruction.
    SseUnary,
    /// One-operand 128-bit AES/SSE4.1 vector instruction with an immediate byte.
    SseUnaryImm,
    /// Native SSE reciprocal or reciprocal-square-root estimate.
    SseEstimate,
    /// Native SSE packed float-to-i32 conversion.
    SseConvert,
    /// Native SSE scalar float-to-i32/i64 conversion.
    SseScalarCvtToSi,
    /// SHA-NI `sha256rnds2` (three `v128` inputs, implicit `xmm0`).
    Sha256Rnds2,
    /// BMI1/BMI2 32- or 64-bit three-operand scalar bit manipulation.
    Bmi,
    /// SSE4.2 CRC-32C accumulation (8/16/32/64-bit source).
    Crc32,
    /// Two-operand 256-bit AVX2 integer vector op, or `vpermps`: `(v256, v256) -> v256`.
    Avx2Binary256,
    /// Two-operand 256-bit AVX2 integer vector op with an immediate byte: `(v256, v256) -> v256`.
    Avx2BinaryImm256,
    /// 256-bit AVX2 packed shift by 128-bit count operand: `(v256, v128) -> v256`.
    Avx2ShiftCount256,
    /// 256-bit AVX2 immediate byte shift (`vpslldq`/`vpsrldq`): `(v256) -> v256`.
    Avx2ShiftImm256,
    /// One-operand 256-bit AVX2 integer vector op (`vpabsb/w/d`): `(v256) -> v256`.
    Avx2Unary256,
    /// One-operand 256-bit AVX2 immediate shuffle/permute (`vpshufd/hw/lw`, `vpermq`): `(v256) -> v256`.
    Avx2UnaryImm256,
    /// 128-bit to 256-bit AVX2 broadcast or sign/zero-extension (`vpbroadcast*`, `vpmovsx/zx*`): `(v128) -> v256`.
    Avx2Widen128To256,
    /// 256-bit AVX2 128-bit lane insert (`vinserti128`): `(v256, v128) -> v256`.
    Avx2Insert128,
    /// 256-bit AVX2 variable byte blend (`vpblendvb`): `(v256, v256, v256) -> v256`.
    Avx2Blendv256,
    /// 256-bit VPCLMULQDQ carry-less multiply of one qword per 128-bit lane
    /// (`+vpclmulqdq`, which implies `+avx`): `(v256, v256) -> v256`.
    Vpclmulqdq256,
    /// 256-bit AVX packed bit test (`vptest` + `setz`/`setc`/`seta`): `(v256, v256) -> i32`.
    AvxPtest256,
    /// Two-operand 128-bit AVX2 variable per-lane shift (`vpsllvd/q`, `vpsrlvd/q`, `vpsravd`): `(v128, v128) -> v128`.
    Avx2Binary128,
    /// FMA3 ternary op (`+fma`): scalar `f32`/`f64`, 128-bit `v128`, or 256-bit `v256`.
    Fma,
    /// 256-bit AVX float two-operand op: `(v256, v256) -> v256`.
    AvxFloatBinary256,
    /// 128-bit AVX float two-operand op: `(v128, v128) -> v128`.
    AvxFloatBinary128,
    /// 256-bit AVX float two-operand immediate op: `(v256, v256) -> v256`.
    AvxFloatBinaryImm256,
    /// 128-bit AVX float two-operand immediate op (e.g. `vcmp*` 0..32): `(v128, v128) -> v128`.
    AvxFloatBinaryImm128,
    /// 256-bit AVX float unary op: `(v256) -> v256`.
    AvxFloatUnary256,
    /// 256-bit AVX float unary immediate op: `(v256) -> v256`.
    AvxFloatUnaryImm256,
    /// 128-bit AVX float unary immediate op (`vpermilps`/`pd`): `(v128) -> v128`.
    AvxFloatUnaryImm128,
    /// Width-changing AVX float conversion (`v128 -> v256` or `v256 -> v128`).
    AvxFloatConvert,
    /// F16C half-to-float conversion (`vcvtph2ps`, `+f16c`): `(v128) -> v`,
    /// the low four half lanes (`_128`) or all eight (`_256`).
    F16cExtend,
    /// F16C float-to-half conversion (`vcvtps2ph`, `+f16c`): `(v) -> v128`.
    /// The immediate is the rounding mode; the bits above the converted
    /// lanes are zero.
    F16cTruncate,
    /// 128-bit or 256-bit AVX variable float blend (`vblendvps`/`vblendvpd`).
    AvxBlendv,
    /// 128-bit or 256-bit AVX sign-bit test (`vtestps`/`vtestpd`): `(v, v) -> i32`.
    AvxVtest,
    /// 256-bit AVX float sign-bit mask extraction (`vmovmskps`/`vmovmskpd`): `(v256) -> i32`.
    AvxMovmsk256,
    /// AVX memory broadcast (`vbroadcastss`/`sd`/`f128`): `(ptr) -> v128|v256`.
    AvxBroadcastMem,
    /// AVX masked load (`vmaskmovps`/`pd`, or the AVX2 integer
    /// `vpmaskmovd`/`q` of the `maskload_{d,q}_*` names): `(ptr, mask) ->
    /// v128|v256`. Lane `i` is loaded where the sign bit of mask lane `i`
    /// is set and zero elsewhere; a lane the mask clears never faults.
    AvxMaskLoad,
    /// AVX masked store (`vmaskmovps`/`pd`, or the AVX2 integer
    /// `vpmaskmovd`/`q`): `(ptr, mask, val) -> ()`. A lane the mask clears
    /// is never written and never faults.
    AvxMaskStore,
    /// AVX-VNNI dot product (`VEX` `vpdpbusd{,s}`/`vpdpwssd{,s}`,
    /// `+avxvnni`): `(acc, a, b) -> v128|v256`, dword `i` is `acc[i]` plus the
    /// four `u8 * s8` (or two `s16 * s16`) products of dword `i` of `a` and
    /// `b`, wrapping (the `s` forms saturate to a signed dword).
    AvxVnni,
    /// GFNI byte op (`gf2p8mulb`, `gf2p8affineqb`, `gf2p8affineinvqb`,
    /// `+gfni`) at 128 bits (legacy SSE, or `VEX.128` with AVX) or 256 bits
    /// (`VEX.256`, which also needs AVX): `(v, v) -> v`, the affine forms
    /// with the immediate byte that is XORed into every result byte.
    Gfni,
    /// AVX2 gather (`vpgather{dd,dq,qd,qq}`, `vgather{dps,dpd,qps,qpd}`):
    /// `(src, ptr, idx, mask) -> v`, lane `i` is `[ptr + idx[i] << imm]`
    /// where the sign bit of mask lane `i` is set and `src[i]` elsewhere
    /// (the lanes past the ones the index vector covers are zero). The
    /// immediate is the scale's shift (`0..4`). A lane the mask clears is
    /// never read and never faults; the caller's mask is not changed.
    Avx2Gather,
    /// AVX-512 two-operand op at the width of the name's suffix
    /// (`_128`, `_256`, `_512`): `(v, v) -> v`.
    EvexBinary,
    /// AVX-512 two-operand op with an immediate byte: `(v, v) -> v`.
    EvexBinaryImm,
    /// AVX-512 one-operand op with an immediate byte: `(v) -> v`.
    EvexUnaryImm,
    /// AVX-512 unary op: `(v) -> v`.
    EvexUnary,
    /// AVX-512 `vinserti32x4`: `(v512, v128) -> v512`, the immediate picks
    /// the 128-bit block.
    EvexInsert,
    /// AVX-512 `vpermi2*`: `(a, idx, b) -> v`, each lane of the result is
    /// the lane of `a:b` its index selects.
    EvexTernary,
    /// AVX-512 `vpternlog{d,q}`: `(a, b, c) -> v`, the immediate is the
    /// truth table.
    EvexTernaryImm,
    /// AVX-512 float fused multiply-add (`vfmadd{132,213,231}{ps,pd}`):
    /// `(a, b, c) -> v`, each lane `a * b + c` rounded once.
    EvexFma,
    /// AVX512-IFMA `vpmadd52{l,h}uq`: `(acc, b, c) -> v`, per qword `acc`
    /// plus the low or high 52 bits of the 104-bit product of the low 52
    /// bits of `b` and `c`. Also the AVX512-VNNI dot products
    /// `vpdp{bus,wss}d{,s}` (`(acc, a, b) -> v`), which accumulate into
    /// their destination the same way.
    EvexMadd52,
    /// AVX-512 BF16 dot product: `(acc, a, b) -> v512`, accumulating each
    /// pair of BF16 products into the corresponding FP32 lane.
    EvexDot,
    /// AVX-512 shift by the count in the low quadword of an `xmm`:
    /// `(v, v128) -> v`.
    EvexShiftCount,
    /// AVX-512 compare into an opmask, read back as an integer:
    /// `(v, v) -> iN` (`N` = lanes, at least 8), the immediate is the
    /// predicate.
    EvexCmpMask,
    /// AVX-512 blend by an integer mask: `(mask, a, b) -> v`, lane `i` is
    /// `b`'s where bit `i` of `mask` is set and `a`'s elsewhere.
    EvexBlendMask,
    /// AVX-512 compress under an integer mask: `(a, src, mask) -> v`, the
    /// lanes of `a` the mask selects packed at the bottom, the rest `src`.
    EvexCompress,
    /// AVX-512 expand under an integer mask: `(a, src, mask) -> v`, the low
    /// lanes of `a` spread to the lanes the mask selects, the rest `src`.
    EvexExpand,
    /// AVX-512 narrowing move (`vpmov*`, truncating or saturating) under an
    /// integer mask: `(a, src, mask) -> v128|v256`, the lanes the mask
    /// clears keep `src`'s.
    EvexNarrow,
    /// AVX-512 one-source lane-wise op under an integer mask (`vrcp14*`,
    /// `vrsqrt14*`, and `vrndscale*` with its immediate byte):
    /// `(a, src, mask) -> v`, lane `i` is the op on `a[i]` where bit `i` of
    /// `mask` is set and `src[i]` elsewhere.
    EvexUnaryMask,
    /// AVX-512 byte permutation with zero-masking: `(a, indices, mask) -> v`.
    EvexPermuteZero,
    /// AVX-512 masked load (`vmovdqu{8,16,32,64}` with `{k}`):
    /// `(ptr, mask, src) -> v`. The processor suppresses faults on the lanes
    /// the mask clears and never reads them; they keep `src`'s.
    EvexMaskLoad,
    /// AVX-512 masked store (`vmovdqu{8,16,32,64}` with `{k}`):
    /// `(ptr, mask, v) -> ()`. Lanes the mask clears are never written and
    /// never fault.
    EvexMaskStore,
}

/// CPU features an x86-64 pseudo-op needs beyond what its kind implies.
///
/// The backend rejects a pseudo-op whose features the function does not
/// enable (`CodegenError::Unsupported`), so an `EVEX` instruction can never
/// reach a function that may run on a CPU without it.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Default)]
pub struct X86Req(u16);

impl X86Req {
    /// Nothing beyond the kind's own gate.
    pub const NONE: Self = Self(0);
    /// AVX512F.
    pub const F: Self = Self(1);
    /// AVX512F and AVX512BW (byte and word lanes).
    pub const BW: Self = Self(1 | 2);
    /// AVX512F and AVX512DQ.
    pub const DQ: Self = Self(1 | 4);
    /// AVX512VL: the 128- and 256-bit `EVEX` forms.
    pub const VL: Self = Self(8);
    /// AVX512F and AVX512IFMA.
    pub const IFMA: Self = Self(1 | 16);
    /// AVX512F and VPCLMULQDQ: the `EVEX` carry-less multiply.
    pub const VPCLMULQDQ: Self = Self(1 | 32);
    /// AVX512F and AVX512VBMI: byte permutes and `vpmultishiftqb`.
    pub const VBMI: Self = Self(1 | 64);
    /// AVX512F and AVX512VNNI: the `EVEX` dot products `vpdp{bus,wss}d{,s}`.
    pub const VNNI: Self = Self(1 | 128);
    /// GFNI: `gf2p8mulb` and the affine transforms. Not an AVX-512
    /// feature: with [`X86Req::F`] it asks for the `EVEX` forms.
    pub const GFNI: Self = Self(256);
    /// AVX-VNNI: the `VEX` dot products `vpdp{bus,wss}d{,s}` (no AVX-512).
    pub const AVX_VNNI: Self = Self(512);
    /// AVX512F and AVX512VPOPCNTDQ: packed dword/qword population count.
    pub const VPOPCNTDQ: Self = Self(1 | 1024);
    /// AVX512F and AVX512BF16.
    pub const BF16: Self = Self(1 | 2048);
    /// AVX512F and AVX512CD.
    pub const CD: Self = Self(1 | 4096);

    /// Both sets of features.
    #[must_use]
    pub const fn with(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Whether every feature of `other` is in `self`.
    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    /// Whether this needs AVX512F.
    pub const fn avx512f(self) -> bool {
        self.0 & 1 != 0
    }

    /// Whether this needs AVX512BW.
    pub const fn avx512bw(self) -> bool {
        self.0 & 2 != 0
    }

    /// Whether this needs AVX512DQ.
    pub const fn avx512dq(self) -> bool {
        self.0 & 4 != 0
    }

    /// Whether this needs AVX512VL.
    pub const fn avx512vl(self) -> bool {
        self.0 & 8 != 0
    }

    /// Whether this needs AVX512IFMA.
    pub const fn avx512ifma(self) -> bool {
        self.0 & 16 != 0
    }

    /// Whether this needs VPCLMULQDQ.
    pub const fn vpclmulqdq(self) -> bool {
        self.0 & 32 != 0
    }

    /// Whether this needs AVX512VBMI.
    pub const fn avx512vbmi(self) -> bool {
        self.0 & 64 != 0
    }

    /// Whether this needs AVX512VNNI.
    pub const fn avx512vnni(self) -> bool {
        self.0 & 128 != 0
    }

    /// Whether this needs GFNI.
    pub const fn gfni(self) -> bool {
        self.0 & 256 != 0
    }

    /// Whether this needs AVX-VNNI.
    pub const fn avxvnni(self) -> bool {
        self.0 & 512 != 0
    }

    /// The raw feature bits (stable: `cache_features`-style keys may hash them).
    pub const fn bits(self) -> u16 {
        self.0
    }

    /// Whether this needs AVX512VPOPCNTDQ.
    pub const fn avx512vpopcntdq(self) -> bool {
        self.0 & 1024 != 0
    }

    /// Whether this needs AVX512BF16.
    pub const fn avx512bf16(self) -> bool {
        self.0 & 2048 != 0
    }

    /// Whether this needs AVX512CD.
    pub const fn avx512cd(self) -> bool {
        self.0 & 4096 != 0
    }
}

/// Declarative entry in [`X86_INTRINSICS`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct X86IntrinsicSpec {
    /// Suffix after [`X86_INTRINSIC_PREFIX`] (omitting `_<imm>` when `imm != X86ImmKind::None`).
    pub name: &'static str,
    /// Lowering family.
    pub kind: X86IntrinsicKind,
    /// Immediate suffix rule.
    pub imm: X86ImmKind,
    /// Whether the lowered instruction is pure register-to-register with no
    /// memory effects, control flow, or call-clobber overhead.
    pub pure: bool,
    /// Features the function must enable, beyond the kind's own gate.
    pub req: X86Req,
}

const fn spec(name: &'static str, kind: X86IntrinsicKind, imm: X86ImmKind, pure: bool) -> X86IntrinsicSpec {
    X86IntrinsicSpec { name, kind, imm, pure, req: X86Req::NONE }
}

/// A pure AVX-512 entry: one `EVEX` instruction (after a `kmov` into the
/// opmask scratch when it takes a mask) on registers.
const fn evex(name: &'static str, kind: X86IntrinsicKind, imm: X86ImmKind, req: X86Req) -> X86IntrinsicSpec {
    X86IntrinsicSpec { name, kind, imm, pure: true, req }
}

/// An AVX-512 entry that reads or writes memory.
const fn evex_mem(name: &'static str, kind: X86IntrinsicKind, imm: X86ImmKind, req: X86Req) -> X86IntrinsicSpec {
    X86IntrinsicSpec { name, kind, imm, pure: false, req }
}

/// A pure non-`EVEX` entry that needs a CPU feature beyond its kind's
/// gate (GFNI, AVX-VNNI): one register instruction.
const fn feat(name: &'static str, kind: X86IntrinsicKind, imm: X86ImmKind, req: X86Req) -> X86IntrinsicSpec {
    X86IntrinsicSpec { name, kind, imm, pure: true, req }
}

impl X86IntrinsicSpec {
    /// The vector width in bits of an AVX-512 entry (one whose features
    /// include AVX512F), from its `_128`, `_256` or `_512` suffix (`None`
    /// for the other kinds, the `VEX` GFNI and AVX-VNNI entries included).
    pub fn evex_bits(&self) -> Option<u32> {
        if !self.req.avx512f() {
            return None;
        }
        match self.name.rsplit_once('_')?.1 {
            "128" => Some(128),
            "256" => Some(256),
            "512" => Some(512),
            _ => None,
        }
    }
}

/// Canonical table of all `__forge_x86_*` backend pseudo-ops.
///
/// Extending Forge with new pseudo-ops (such as Phase 2 256-bit `_256` VEX
/// instructions) starts by adding entries here; `forge-opt` picks up their
/// purity automatically and `forge-x86_64`'s lowering tests verify coverage.
pub const X86_INTRINSICS: &[X86IntrinsicSpec] = &[
    // Side-effecting / fixed-ABI instructions (not pure).
    spec("cpuid", X86IntrinsicKind::RawCall, X86ImmKind::None, false),
    spec("xgetbv", X86IntrinsicKind::RawCall, X86ImmKind::None, false),
    spec("prefetch", X86IntrinsicKind::Prefetch, X86ImmKind::None, false),
    spec("mfence", X86IntrinsicKind::Fence, X86ImmKind::None, false),
    spec("lfence", X86IntrinsicKind::Fence, X86ImmKind::None, false),
    spec("sfence", X86IntrinsicKind::Fence, X86ImmKind::None, false),

    // SSE / SSSE3 / SSE4.1 / AES-NI / SHA-NI binary vector ops: (v128, v128) -> v128.
    spec("pmulhw", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("pmulhuw", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("pmaddubsw", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("psignb", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("psignw", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("psignd", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("pmulhrsw", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("packusdw", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("pshufb", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("pavgb", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("pavgw", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("pmaddwd", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("psadbw", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("packsswb", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("packssdw", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("packuswb", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("minps", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("maxps", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("minss", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("maxss", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("minpd", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("maxpd", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("minsd", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("maxsd", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("psllw", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("pslld", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("psllq", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("psrlw", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("psrld", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("psrlq", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("psraw", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("psrad", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("aesenc", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("aesenclast", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("aesdec", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("aesdeclast", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("sha1nexte", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("sha1msg1", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("sha1msg2", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("sha256msg1", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),
    spec("sha256msg2", X86IntrinsicKind::SseBinary, X86ImmKind::None, true),

    // SSE / PCLMUL / SHA-NI / SSE4.1 binary immediate ops: (v128, v128) -> v128.
    spec("pclmulqdq", X86IntrinsicKind::SseBinaryImm, X86ImmKind::U8, true),
    spec("sha1rnds4", X86IntrinsicKind::SseBinaryImm, X86ImmKind::U8Below(4), true),
    spec("roundss", X86IntrinsicKind::SseBinaryImm, X86ImmKind::U8, true),
    spec("roundsd", X86IntrinsicKind::SseBinaryImm, X86ImmKind::U8, true),
    spec("insertps", X86IntrinsicKind::SseBinaryImm, X86ImmKind::U8, true),
    spec("dpps", X86IntrinsicKind::SseBinaryImm, X86ImmKind::U8, true),
    spec("dppd", X86IntrinsicKind::SseBinaryImm, X86ImmKind::U8, true),
    spec("mpsadbw", X86IntrinsicKind::SseBinaryImm, X86ImmKind::U8, true),
    spec("cmpps", X86IntrinsicKind::SseBinaryImm, X86ImmKind::U8Below(8), true),
    spec("cmpss", X86IntrinsicKind::SseBinaryImm, X86ImmKind::U8Below(8), true),
    spec("cmppd", X86IntrinsicKind::SseBinaryImm, X86ImmKind::U8Below(8), true),
    spec("cmpsd", X86IntrinsicKind::SseBinaryImm, X86ImmKind::U8Below(8), true),

    // AES-NI / SSE4.1 unary vector ops: (v128) -> v128.
    spec("aesimc", X86IntrinsicKind::SseUnary, X86ImmKind::None, true),
    spec("phminposuw", X86IntrinsicKind::SseUnary, X86ImmKind::None, true),

    // AES-NI / SSE4.1 unary immediate ops: (v128) -> v128.
    spec("aeskeygenassist", X86IntrinsicKind::SseUnaryImm, X86ImmKind::U8, true),
    spec("roundps", X86IntrinsicKind::SseUnaryImm, X86ImmKind::U8, true),
    spec("roundpd", X86IntrinsicKind::SseUnaryImm, X86ImmKind::U8, true),

    // Native SSE estimates: (v128) -> v128.
    spec("rcpps", X86IntrinsicKind::SseEstimate, X86ImmKind::None, true),
    spec("rcpss", X86IntrinsicKind::SseEstimate, X86ImmKind::None, true),
    spec("rsqrtps", X86IntrinsicKind::SseEstimate, X86ImmKind::None, true),
    spec("rsqrtss", X86IntrinsicKind::SseEstimate, X86ImmKind::None, true),

    // Native SSE packed float-to-i32 conversions: (v128) -> v128.
    spec("cvtps2dq", X86IntrinsicKind::SseConvert, X86ImmKind::None, true),
    spec("cvttps2dq", X86IntrinsicKind::SseConvert, X86ImmKind::None, true),
    spec("cvtpd2dq", X86IntrinsicKind::SseConvert, X86ImmKind::None, true),
    spec("cvttpd2dq", X86IntrinsicKind::SseConvert, X86ImmKind::None, true),

    // Native SSE scalar float-to-int conversions: (v128) -> i32|i64.
    spec("cvtss2si", X86IntrinsicKind::SseScalarCvtToSi, X86ImmKind::None, true),
    spec("cvttss2si", X86IntrinsicKind::SseScalarCvtToSi, X86ImmKind::None, true),
    spec("cvtss2si64", X86IntrinsicKind::SseScalarCvtToSi, X86ImmKind::None, true),
    spec("cvttss2si64", X86IntrinsicKind::SseScalarCvtToSi, X86ImmKind::None, true),
    spec("cvtsd2si", X86IntrinsicKind::SseScalarCvtToSi, X86ImmKind::None, true),
    spec("cvttsd2si", X86IntrinsicKind::SseScalarCvtToSi, X86ImmKind::None, true),
    spec("cvtsd2si64", X86IntrinsicKind::SseScalarCvtToSi, X86ImmKind::None, true),
    spec("cvttsd2si64", X86IntrinsicKind::SseScalarCvtToSi, X86ImmKind::None, true),

    // SHA-NI ternary: (v128, v128, v128) -> v128.
    spec("sha256rnds2", X86IntrinsicKind::Sha256Rnds2, X86ImmKind::None, true),

    // BMI1 / BMI2 scalar bit manipulation: (i32|i64, i32|i64) -> i32|i64.
    spec("bextr_32", X86IntrinsicKind::Bmi, X86ImmKind::None, true),
    spec("bextr_64", X86IntrinsicKind::Bmi, X86ImmKind::None, true),
    spec("bzhi_32", X86IntrinsicKind::Bmi, X86ImmKind::None, true),
    spec("bzhi_64", X86IntrinsicKind::Bmi, X86ImmKind::None, true),
    spec("pdep_32", X86IntrinsicKind::Bmi, X86ImmKind::None, true),
    spec("pdep_64", X86IntrinsicKind::Bmi, X86ImmKind::None, true),
    spec("pext_32", X86IntrinsicKind::Bmi, X86ImmKind::None, true),
    spec("pext_64", X86IntrinsicKind::Bmi, X86ImmKind::None, true),

    // SSE4.2 CRC-32C accumulation: (i32, i8|i16|i32) -> i32 / (i64, i64) -> i64.
    spec("crc32_8", X86IntrinsicKind::Crc32, X86ImmKind::None, true),
    spec("crc32_16", X86IntrinsicKind::Crc32, X86ImmKind::None, true),
    spec("crc32_32", X86IntrinsicKind::Crc32, X86ImmKind::None, true),
    spec("crc32_64", X86IntrinsicKind::Crc32, X86ImmKind::None, true),

    // AVX2 256-bit integer binary ops: (v256, v256) -> v256.
    spec("vpaddsb_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpaddsw_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpaddusb_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpaddusw_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpsubsb_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpsubsw_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpsubusb_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpsubusw_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpavgb_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpavgw_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpsignb_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpsignw_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpsignd_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpmulhw_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpmulhuw_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpmulhrsw_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpmuludq_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpmuldq_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpmaddwd_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpmaddubsw_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpsadbw_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vphaddw_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vphaddd_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vphaddsw_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vphsubw_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vphsubd_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vphsubsw_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpsllvd_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpsllvq_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpsrlvd_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpsrlvq_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpsravd_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpshufb_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpacksswb_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpackssdw_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpackuswb_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpackusdw_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpunpcklbw_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpunpcklwd_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpunpckldq_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpunpcklqdq_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpunpckhbw_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpunpckhwd_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpunpckhdq_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpunpckhqdq_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpermd_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),
    spec("vpermps_256", X86IntrinsicKind::Avx2Binary256, X86ImmKind::None, true),

    // AVX2 256-bit integer binary immediate ops: (v256, v256) -> v256.
    spec("vpalignr_256", X86IntrinsicKind::Avx2BinaryImm256, X86ImmKind::U8, true),
    spec("vpblendw_256", X86IntrinsicKind::Avx2BinaryImm256, X86ImmKind::U8, true),
    spec("vpblendd_256", X86IntrinsicKind::Avx2BinaryImm256, X86ImmKind::U8, true),
    spec("vperm2i128_256", X86IntrinsicKind::Avx2BinaryImm256, X86ImmKind::U8, true),
    spec("vmpsadbw_256", X86IntrinsicKind::Avx2BinaryImm256, X86ImmKind::U8, true),


    // VPCLMULQDQ 256-bit carry-less multiply (`+vpclmulqdq`): (v256, v256) -> v256.
    spec("vpclmulqdq_256", X86IntrinsicKind::Vpclmulqdq256, X86ImmKind::U8, true),

    // AVX2 256-bit packed shift by 128-bit count operand: (v256, v128) -> v256.
    spec("vpsllw_256", X86IntrinsicKind::Avx2ShiftCount256, X86ImmKind::None, true),
    spec("vpslld_256", X86IntrinsicKind::Avx2ShiftCount256, X86ImmKind::None, true),
    spec("vpsllq_256", X86IntrinsicKind::Avx2ShiftCount256, X86ImmKind::None, true),
    spec("vpsrlw_256", X86IntrinsicKind::Avx2ShiftCount256, X86ImmKind::None, true),
    spec("vpsrld_256", X86IntrinsicKind::Avx2ShiftCount256, X86ImmKind::None, true),
    spec("vpsrlq_256", X86IntrinsicKind::Avx2ShiftCount256, X86ImmKind::None, true),
    spec("vpsraw_256", X86IntrinsicKind::Avx2ShiftCount256, X86ImmKind::None, true),
    spec("vpsrad_256", X86IntrinsicKind::Avx2ShiftCount256, X86ImmKind::None, true),

    // AVX2 256-bit in-lane byte shifts by immediate: (v256) -> v256.
    spec("vpslldq_256", X86IntrinsicKind::Avx2ShiftImm256, X86ImmKind::U8, true),
    spec("vpsrldq_256", X86IntrinsicKind::Avx2ShiftImm256, X86ImmKind::U8, true),

    // AVX2 256-bit unary integer ops: (v256) -> v256.
    spec("vpabsb_256", X86IntrinsicKind::Avx2Unary256, X86ImmKind::None, true),
    spec("vpabsw_256", X86IntrinsicKind::Avx2Unary256, X86ImmKind::None, true),
    spec("vpabsd_256", X86IntrinsicKind::Avx2Unary256, X86ImmKind::None, true),

    // AVX2 256-bit unary immediate ops: (v256) -> v256.
    spec("vpshufd_256", X86IntrinsicKind::Avx2UnaryImm256, X86ImmKind::U8, true),
    spec("vpshufhw_256", X86IntrinsicKind::Avx2UnaryImm256, X86ImmKind::U8, true),
    spec("vpshuflw_256", X86IntrinsicKind::Avx2UnaryImm256, X86ImmKind::U8, true),
    spec("vpermq_256", X86IntrinsicKind::Avx2UnaryImm256, X86ImmKind::U8, true),

    // AVX2 128-bit -> 256-bit broadcasts & sign/zero-extensions: (v128) -> v256.
    spec("vpbroadcastb_256", X86IntrinsicKind::Avx2Widen128To256, X86ImmKind::None, true),
    spec("vpbroadcastw_256", X86IntrinsicKind::Avx2Widen128To256, X86ImmKind::None, true),
    spec("vpbroadcastd_256", X86IntrinsicKind::Avx2Widen128To256, X86ImmKind::None, true),
    spec("vpbroadcastq_256", X86IntrinsicKind::Avx2Widen128To256, X86ImmKind::None, true),
    spec("vpmovsxbw_256", X86IntrinsicKind::Avx2Widen128To256, X86ImmKind::None, true),
    spec("vpmovsxbd_256", X86IntrinsicKind::Avx2Widen128To256, X86ImmKind::None, true),
    spec("vpmovsxbq_256", X86IntrinsicKind::Avx2Widen128To256, X86ImmKind::None, true),
    spec("vpmovsxwd_256", X86IntrinsicKind::Avx2Widen128To256, X86ImmKind::None, true),
    spec("vpmovsxwq_256", X86IntrinsicKind::Avx2Widen128To256, X86ImmKind::None, true),
    spec("vpmovsxdq_256", X86IntrinsicKind::Avx2Widen128To256, X86ImmKind::None, true),
    spec("vpmovzxbw_256", X86IntrinsicKind::Avx2Widen128To256, X86ImmKind::None, true),
    spec("vpmovzxbd_256", X86IntrinsicKind::Avx2Widen128To256, X86ImmKind::None, true),
    spec("vpmovzxbq_256", X86IntrinsicKind::Avx2Widen128To256, X86ImmKind::None, true),
    spec("vpmovzxwd_256", X86IntrinsicKind::Avx2Widen128To256, X86ImmKind::None, true),
    spec("vpmovzxwq_256", X86IntrinsicKind::Avx2Widen128To256, X86ImmKind::None, true),
    spec("vpmovzxdq_256", X86IntrinsicKind::Avx2Widen128To256, X86ImmKind::None, true),

    // AVX2 128-bit lane insert into 256-bit vector: (v256, v128) -> v256.
    spec("vinserti128_256", X86IntrinsicKind::Avx2Insert128, X86ImmKind::U8Below(2), true),

    // AVX2 256-bit variable byte blend: (v256, v256, v256) -> v256.
    spec("vpblendvb_256", X86IntrinsicKind::Avx2Blendv256, X86ImmKind::None, true),

    // AVX 256-bit packed bit test: (v256, v256) -> i32.
    spec("vptestz_256", X86IntrinsicKind::AvxPtest256, X86ImmKind::None, true),
    spec("vptestc_256", X86IntrinsicKind::AvxPtest256, X86ImmKind::None, true),
    spec("vptestnzc_256", X86IntrinsicKind::AvxPtest256, X86ImmKind::None, true),

    // AVX2 128-bit variable per-lane shifts: (v128, v128) -> v128.
    spec("vpsllvd_128", X86IntrinsicKind::Avx2Binary128, X86ImmKind::None, true),
    spec("vpsllvq_128", X86IntrinsicKind::Avx2Binary128, X86ImmKind::None, true),
    spec("vpsrlvd_128", X86IntrinsicKind::Avx2Binary128, X86ImmKind::None, true),
    spec("vpsrlvq_128", X86IntrinsicKind::Avx2Binary128, X86ImmKind::None, true),
    spec("vpsravd_128", X86IntrinsicKind::Avx2Binary128, X86ImmKind::None, true),

    // FMA3 (`+fma`): scalar (f32/f64 x 3) -> f32/f64, 128-bit (v128 x 3) -> v128, 256-bit (v256 x 3) -> v256.
    spec("vfmadd_ss", X86IntrinsicKind::Fma, X86ImmKind::None, true),
    spec("vfmadd_sd", X86IntrinsicKind::Fma, X86ImmKind::None, true),
    spec("vfmsub_ss", X86IntrinsicKind::Fma, X86ImmKind::None, true),
    spec("vfmsub_sd", X86IntrinsicKind::Fma, X86ImmKind::None, true),
    spec("vfnmadd_ss", X86IntrinsicKind::Fma, X86ImmKind::None, true),
    spec("vfnmadd_sd", X86IntrinsicKind::Fma, X86ImmKind::None, true),
    spec("vfnmsub_ss", X86IntrinsicKind::Fma, X86ImmKind::None, true),
    spec("vfnmsub_sd", X86IntrinsicKind::Fma, X86ImmKind::None, true),
    spec("vfmadd_ps_128", X86IntrinsicKind::Fma, X86ImmKind::None, true),
    spec("vfmadd_pd_128", X86IntrinsicKind::Fma, X86ImmKind::None, true),
    spec("vfmsub_ps_128", X86IntrinsicKind::Fma, X86ImmKind::None, true),
    spec("vfmsub_pd_128", X86IntrinsicKind::Fma, X86ImmKind::None, true),
    spec("vfnmadd_ps_128", X86IntrinsicKind::Fma, X86ImmKind::None, true),
    spec("vfnmadd_pd_128", X86IntrinsicKind::Fma, X86ImmKind::None, true),
    spec("vfnmsub_ps_128", X86IntrinsicKind::Fma, X86ImmKind::None, true),
    spec("vfnmsub_pd_128", X86IntrinsicKind::Fma, X86ImmKind::None, true),
    spec("vfmaddsub_ps_128", X86IntrinsicKind::Fma, X86ImmKind::None, true),
    spec("vfmaddsub_pd_128", X86IntrinsicKind::Fma, X86ImmKind::None, true),
    spec("vfmsubadd_ps_128", X86IntrinsicKind::Fma, X86ImmKind::None, true),
    spec("vfmsubadd_pd_128", X86IntrinsicKind::Fma, X86ImmKind::None, true),
    spec("vfmadd_ps_256", X86IntrinsicKind::Fma, X86ImmKind::None, true),
    spec("vfmadd_pd_256", X86IntrinsicKind::Fma, X86ImmKind::None, true),
    spec("vfmsub_ps_256", X86IntrinsicKind::Fma, X86ImmKind::None, true),
    spec("vfmsub_pd_256", X86IntrinsicKind::Fma, X86ImmKind::None, true),
    spec("vfnmadd_ps_256", X86IntrinsicKind::Fma, X86ImmKind::None, true),
    spec("vfnmadd_pd_256", X86IntrinsicKind::Fma, X86ImmKind::None, true),
    spec("vfnmsub_ps_256", X86IntrinsicKind::Fma, X86ImmKind::None, true),
    spec("vfnmsub_pd_256", X86IntrinsicKind::Fma, X86ImmKind::None, true),
    spec("vfmaddsub_ps_256", X86IntrinsicKind::Fma, X86ImmKind::None, true),
    spec("vfmaddsub_pd_256", X86IntrinsicKind::Fma, X86ImmKind::None, true),
    spec("vfmsubadd_ps_256", X86IntrinsicKind::Fma, X86ImmKind::None, true),
    spec("vfmsubadd_pd_256", X86IntrinsicKind::Fma, X86ImmKind::None, true),

    // AVX 256-bit float binary ops (`+avx`): (v256, v256) -> v256.
    spec("minps_256", X86IntrinsicKind::AvxFloatBinary256, X86ImmKind::None, true),
    spec("maxps_256", X86IntrinsicKind::AvxFloatBinary256, X86ImmKind::None, true),
    spec("minpd_256", X86IntrinsicKind::AvxFloatBinary256, X86ImmKind::None, true),
    spec("maxpd_256", X86IntrinsicKind::AvxFloatBinary256, X86ImmKind::None, true),
    spec("haddps_256", X86IntrinsicKind::AvxFloatBinary256, X86ImmKind::None, true),
    spec("haddpd_256", X86IntrinsicKind::AvxFloatBinary256, X86ImmKind::None, true),
    spec("hsubps_256", X86IntrinsicKind::AvxFloatBinary256, X86ImmKind::None, true),
    spec("hsubpd_256", X86IntrinsicKind::AvxFloatBinary256, X86ImmKind::None, true),
    spec("addsubps_256", X86IntrinsicKind::AvxFloatBinary256, X86ImmKind::None, true),
    spec("addsubpd_256", X86IntrinsicKind::AvxFloatBinary256, X86ImmKind::None, true),
    spec("unpcklps_256", X86IntrinsicKind::AvxFloatBinary256, X86ImmKind::None, true),
    spec("unpckhps_256", X86IntrinsicKind::AvxFloatBinary256, X86ImmKind::None, true),
    spec("unpcklpd_256", X86IntrinsicKind::AvxFloatBinary256, X86ImmKind::None, true),
    spec("unpckhpd_256", X86IntrinsicKind::AvxFloatBinary256, X86ImmKind::None, true),
    spec("permilvar_ps_256", X86IntrinsicKind::AvxFloatBinary256, X86ImmKind::None, true),
    spec("permilvar_pd_256", X86IntrinsicKind::AvxFloatBinary256, X86ImmKind::None, true),

    // AVX 128-bit float binary ops (`+avx`): (v128, v128) -> v128.
    spec("permilvar_ps_128", X86IntrinsicKind::AvxFloatBinary128, X86ImmKind::None, true),
    spec("permilvar_pd_128", X86IntrinsicKind::AvxFloatBinary128, X86ImmKind::None, true),

    // AVX 256-bit float binary immediate ops (`+avx`): (v256, v256) -> v256.
    spec("cmpps_256", X86IntrinsicKind::AvxFloatBinaryImm256, X86ImmKind::U8Below(32), true),
    spec("cmppd_256", X86IntrinsicKind::AvxFloatBinaryImm256, X86ImmKind::U8Below(32), true),
    spec("dpps_256", X86IntrinsicKind::AvxFloatBinaryImm256, X86ImmKind::U8, true),
    spec("blendps_256", X86IntrinsicKind::AvxFloatBinaryImm256, X86ImmKind::U8, true),
    spec("blendpd_256", X86IntrinsicKind::AvxFloatBinaryImm256, X86ImmKind::U8, true),
    spec("shufps_256", X86IntrinsicKind::AvxFloatBinaryImm256, X86ImmKind::U8, true),
    spec("shufpd_256", X86IntrinsicKind::AvxFloatBinaryImm256, X86ImmKind::U8, true),
    spec("perm2f128_256", X86IntrinsicKind::AvxFloatBinaryImm256, X86ImmKind::U8, true),

    // AVX 128-bit float binary immediate ops (`+avx`, 0..32 predicates): (v128, v128) -> v128.
    spec("vcmpps_128", X86IntrinsicKind::AvxFloatBinaryImm128, X86ImmKind::U8Below(32), true),
    spec("vcmppd_128", X86IntrinsicKind::AvxFloatBinaryImm128, X86ImmKind::U8Below(32), true),
    spec("vcmpss", X86IntrinsicKind::AvxFloatBinaryImm128, X86ImmKind::U8Below(32), true),
    spec("vcmpsd", X86IntrinsicKind::AvxFloatBinaryImm128, X86ImmKind::U8Below(32), true),

    // AVX 256-bit float unary ops (`+avx`): (v256) -> v256.
    spec("rcpps_256", X86IntrinsicKind::AvxFloatUnary256, X86ImmKind::None, true),
    spec("rsqrtps_256", X86IntrinsicKind::AvxFloatUnary256, X86ImmKind::None, true),
    spec("movsldup_256", X86IntrinsicKind::AvxFloatUnary256, X86ImmKind::None, true),
    spec("movshdup_256", X86IntrinsicKind::AvxFloatUnary256, X86ImmKind::None, true),
    spec("movddup_256", X86IntrinsicKind::AvxFloatUnary256, X86ImmKind::None, true),
    spec("cvtdq2ps_256", X86IntrinsicKind::AvxFloatUnary256, X86ImmKind::None, true),
    spec("cvtps2dq_256", X86IntrinsicKind::AvxFloatUnary256, X86ImmKind::None, true),
    spec("cvttps2dq_256", X86IntrinsicKind::AvxFloatUnary256, X86ImmKind::None, true),

    // AVX 256-bit float unary immediate ops (`+avx`): (v256) -> v256.
    spec("roundps_256", X86IntrinsicKind::AvxFloatUnaryImm256, X86ImmKind::U8, true),
    spec("roundpd_256", X86IntrinsicKind::AvxFloatUnaryImm256, X86ImmKind::U8, true),
    spec("permilps_256", X86IntrinsicKind::AvxFloatUnaryImm256, X86ImmKind::U8, true),
    spec("permilpd_256", X86IntrinsicKind::AvxFloatUnaryImm256, X86ImmKind::U8, true),

    // AVX 128-bit float unary immediate ops (`+avx`): (v128) -> v128.
    spec("permilps_128", X86IntrinsicKind::AvxFloatUnaryImm128, X86ImmKind::U8, true),
    spec("permilpd_128", X86IntrinsicKind::AvxFloatUnaryImm128, X86ImmKind::U8, true),

    // AVX width-changing float conversions (`+avx`).
    spec("cvtdq2pd_256", X86IntrinsicKind::AvxFloatConvert, X86ImmKind::None, true),
    spec("cvtps2pd_256", X86IntrinsicKind::AvxFloatConvert, X86ImmKind::None, true),
    spec("cvtpd2dq_256", X86IntrinsicKind::AvxFloatConvert, X86ImmKind::None, true),
    spec("cvttpd2dq_256", X86IntrinsicKind::AvxFloatConvert, X86ImmKind::None, true),
    spec("cvtpd2ps_256", X86IntrinsicKind::AvxFloatConvert, X86ImmKind::None, true),

    // F16C conversions (`+f16c`): (v128) -> v, (v) -> v128.
    spec("vcvtph2ps_128", X86IntrinsicKind::F16cExtend, X86ImmKind::None, true),
    spec("vcvtph2ps_256", X86IntrinsicKind::F16cExtend, X86ImmKind::None, true),
    spec("vcvtps2ph_128", X86IntrinsicKind::F16cTruncate, X86ImmKind::U8, true),
    spec("vcvtps2ph_256", X86IntrinsicKind::F16cTruncate, X86ImmKind::U8, true),

    // AVX variable float blends (`+avx`, `is4`): (v, v, mask) -> v.
    spec("blendvps_128", X86IntrinsicKind::AvxBlendv, X86ImmKind::None, true),
    spec("blendvpd_128", X86IntrinsicKind::AvxBlendv, X86ImmKind::None, true),
    spec("blendvps_256", X86IntrinsicKind::AvxBlendv, X86ImmKind::None, true),
    spec("blendvpd_256", X86IntrinsicKind::AvxBlendv, X86ImmKind::None, true),

    // AVX sign-bit tests (`+avx`): (v, v) -> i32.
    spec("vtestz_ps_128", X86IntrinsicKind::AvxVtest, X86ImmKind::None, true),
    spec("vtestc_ps_128", X86IntrinsicKind::AvxVtest, X86ImmKind::None, true),
    spec("vtestnzc_ps_128", X86IntrinsicKind::AvxVtest, X86ImmKind::None, true),
    spec("vtestz_pd_128", X86IntrinsicKind::AvxVtest, X86ImmKind::None, true),
    spec("vtestc_pd_128", X86IntrinsicKind::AvxVtest, X86ImmKind::None, true),
    spec("vtestnzc_pd_128", X86IntrinsicKind::AvxVtest, X86ImmKind::None, true),
    spec("vtestz_ps_256", X86IntrinsicKind::AvxVtest, X86ImmKind::None, true),
    spec("vtestc_ps_256", X86IntrinsicKind::AvxVtest, X86ImmKind::None, true),
    spec("vtestnzc_ps_256", X86IntrinsicKind::AvxVtest, X86ImmKind::None, true),
    spec("vtestz_pd_256", X86IntrinsicKind::AvxVtest, X86ImmKind::None, true),
    spec("vtestc_pd_256", X86IntrinsicKind::AvxVtest, X86ImmKind::None, true),
    spec("vtestnzc_pd_256", X86IntrinsicKind::AvxVtest, X86ImmKind::None, true),

    // AVX 256-bit float sign-bit mask extraction (`+avx`): (v256) -> i32.
    spec("movmskps_256", X86IntrinsicKind::AvxMovmsk256, X86ImmKind::None, true),
    spec("movmskpd_256", X86IntrinsicKind::AvxMovmsk256, X86ImmKind::None, true),

    // AVX memory broadcasts (`+avx`, read memory -> not pure): (ptr) -> v128|v256.
    spec("broadcastss_128", X86IntrinsicKind::AvxBroadcastMem, X86ImmKind::None, false),
    spec("broadcastss_256", X86IntrinsicKind::AvxBroadcastMem, X86ImmKind::None, false),
    spec("broadcastsd_256", X86IntrinsicKind::AvxBroadcastMem, X86ImmKind::None, false),
    spec("broadcastf128_256", X86IntrinsicKind::AvxBroadcastMem, X86ImmKind::None, false),

    // AVX masked float loads (`+avx`, read memory -> not pure): (ptr, mask) -> v128|v256.
    spec("maskload_ps_128", X86IntrinsicKind::AvxMaskLoad, X86ImmKind::None, false),
    spec("maskload_pd_128", X86IntrinsicKind::AvxMaskLoad, X86ImmKind::None, false),
    spec("maskload_ps_256", X86IntrinsicKind::AvxMaskLoad, X86ImmKind::None, false),
    spec("maskload_pd_256", X86IntrinsicKind::AvxMaskLoad, X86ImmKind::None, false),
    // AVX2 integer masked loads (`vpmaskmovd`/`q`, `+avx2`): (ptr, mask) -> v128|v256.
    spec("maskload_d_128", X86IntrinsicKind::AvxMaskLoad, X86ImmKind::None, false),
    spec("maskload_q_128", X86IntrinsicKind::AvxMaskLoad, X86ImmKind::None, false),
    spec("maskload_d_256", X86IntrinsicKind::AvxMaskLoad, X86ImmKind::None, false),
    spec("maskload_q_256", X86IntrinsicKind::AvxMaskLoad, X86ImmKind::None, false),

    // AVX masked float stores (`+avx`, write memory -> not pure): (ptr, mask, val) -> ().
    spec("maskstore_ps_128", X86IntrinsicKind::AvxMaskStore, X86ImmKind::None, false),
    spec("maskstore_pd_128", X86IntrinsicKind::AvxMaskStore, X86ImmKind::None, false),
    spec("maskstore_ps_256", X86IntrinsicKind::AvxMaskStore, X86ImmKind::None, false),
    spec("maskstore_pd_256", X86IntrinsicKind::AvxMaskStore, X86ImmKind::None, false),
    // AVX2 integer masked stores (`vpmaskmovd`/`q`, `+avx2`): (ptr, mask, val) -> ().
    spec("maskstore_d_128", X86IntrinsicKind::AvxMaskStore, X86ImmKind::None, false),
    spec("maskstore_q_128", X86IntrinsicKind::AvxMaskStore, X86ImmKind::None, false),
    spec("maskstore_d_256", X86IntrinsicKind::AvxMaskStore, X86ImmKind::None, false),
    spec("maskstore_q_256", X86IntrinsicKind::AvxMaskStore, X86ImmKind::None, false),

    // AVX-VNNI `VEX` dot products (`+avxvnni`): (acc, a, b) -> v128|v256.
    feat("vpdpbusd_avx_128", X86IntrinsicKind::AvxVnni, X86ImmKind::None, X86Req::AVX_VNNI),
    feat("vpdpbusd_avx_256", X86IntrinsicKind::AvxVnni, X86ImmKind::None, X86Req::AVX_VNNI),
    feat("vpdpbusds_avx_128", X86IntrinsicKind::AvxVnni, X86ImmKind::None, X86Req::AVX_VNNI),
    feat("vpdpbusds_avx_256", X86IntrinsicKind::AvxVnni, X86ImmKind::None, X86Req::AVX_VNNI),
    feat("vpdpwssd_avx_128", X86IntrinsicKind::AvxVnni, X86ImmKind::None, X86Req::AVX_VNNI),
    feat("vpdpwssd_avx_256", X86IntrinsicKind::AvxVnni, X86ImmKind::None, X86Req::AVX_VNNI),
    feat("vpdpwssds_avx_128", X86IntrinsicKind::AvxVnni, X86ImmKind::None, X86Req::AVX_VNNI),
    feat("vpdpwssds_avx_256", X86IntrinsicKind::AvxVnni, X86ImmKind::None, X86Req::AVX_VNNI),

    // GFNI legacy SSE / `VEX` byte ops (`+gfni`; 256 bits also `+avx`): (v, v) -> v.
    feat("gf2p8mulb_128", X86IntrinsicKind::Gfni, X86ImmKind::None, X86Req::GFNI),
    feat("gf2p8mulb_256", X86IntrinsicKind::Gfni, X86ImmKind::None, X86Req::GFNI),
    feat("gf2p8affineqb_128", X86IntrinsicKind::Gfni, X86ImmKind::U8, X86Req::GFNI),
    feat("gf2p8affineqb_256", X86IntrinsicKind::Gfni, X86ImmKind::U8, X86Req::GFNI),
    feat("gf2p8affineinvqb_128", X86IntrinsicKind::Gfni, X86ImmKind::U8, X86Req::GFNI),
    feat("gf2p8affineinvqb_256", X86IntrinsicKind::Gfni, X86ImmKind::U8, X86Req::GFNI),

    // AVX2 gathers (`+avx2`, read memory -> not pure): (src, ptr, idx, mask) -> v,
    // the immediate is the scale's shift; the width is `VEX.L`.
    spec("vpgatherdd_128", X86IntrinsicKind::Avx2Gather, X86ImmKind::U8Below(4), false),
    spec("vpgatherdd_256", X86IntrinsicKind::Avx2Gather, X86ImmKind::U8Below(4), false),
    spec("vpgatherdq_128", X86IntrinsicKind::Avx2Gather, X86ImmKind::U8Below(4), false),
    spec("vpgatherdq_256", X86IntrinsicKind::Avx2Gather, X86ImmKind::U8Below(4), false),
    spec("vpgatherqd_128", X86IntrinsicKind::Avx2Gather, X86ImmKind::U8Below(4), false),
    spec("vpgatherqd_256", X86IntrinsicKind::Avx2Gather, X86ImmKind::U8Below(4), false),
    spec("vpgatherqq_128", X86IntrinsicKind::Avx2Gather, X86ImmKind::U8Below(4), false),
    spec("vpgatherqq_256", X86IntrinsicKind::Avx2Gather, X86ImmKind::U8Below(4), false),
    spec("vgatherdps_128", X86IntrinsicKind::Avx2Gather, X86ImmKind::U8Below(4), false),
    spec("vgatherdps_256", X86IntrinsicKind::Avx2Gather, X86ImmKind::U8Below(4), false),
    spec("vgatherdpd_128", X86IntrinsicKind::Avx2Gather, X86ImmKind::U8Below(4), false),
    spec("vgatherdpd_256", X86IntrinsicKind::Avx2Gather, X86ImmKind::U8Below(4), false),
    spec("vgatherqps_128", X86IntrinsicKind::Avx2Gather, X86ImmKind::U8Below(4), false),
    spec("vgatherqps_256", X86IntrinsicKind::Avx2Gather, X86ImmKind::U8Below(4), false),
    spec("vgatherqpd_128", X86IntrinsicKind::Avx2Gather, X86ImmKind::U8Below(4), false),
    spec("vgatherqpd_256", X86IntrinsicKind::Avx2Gather, X86ImmKind::U8Below(4), false),

    // AVX-512 two-operand ops: (v, v) -> v at the width of the suffix.
    evex("vpshufb_512", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::BW),
    evex("vpsadbw_512", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::BW),
    evex("vpmaddubsw_512", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::BW),
    evex("vpmaddwd_512", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::BW),
    evex("vpacksswb_512", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::BW),
    evex("vpackssdw_512", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::BW),
    evex("vpackuswb_512", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::BW),
    evex("vpackusdw_512", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::BW),
    evex("vpavgb_512", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::BW),
    evex("vpavgw_512", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::BW),
    evex("vpmulhw_512", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::BW),
    evex("vpmulhuw_512", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::BW),
    evex("vpmulhrsw_512", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::BW),
    evex("vpunpcklbw_512", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::BW),
    evex("vpunpcklwd_512", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::BW),
    evex("vpunpckhbw_512", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::BW),
    evex("vpunpckhwd_512", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::BW),
    evex("vpunpckldq_512", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::F),
    evex("vpunpcklqdq_512", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::F),
    evex("vpunpckhdq_512", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::F),
    evex("vpunpckhqdq_512", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::F),
    evex("vpsllvd_512", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::F),
    evex("vpsllvq_512", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::F),
    evex("vpsrlvd_512", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::F),
    evex("vpsrlvq_512", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::F),
    evex("vpsravd_512", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::F),
    evex("vpermvard_512", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::F),
    evex("vpermvarps_512", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::F),
    evex("vpermvarq_256", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vpermvarq_512", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::F),
    evex("vpermvarpd_256", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vpermvarpd_512", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::F),
    evex("vpermvarw_128", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::BW.with(X86Req::VL)),
    evex("vpermvarw_256", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::BW.with(X86Req::VL)),
    evex("vpermvarw_512", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::BW),
    // AVX512-VBMI `vpermb` (`(a, idx)`, LLVM's order) and `vpmultishiftqb`
    // (`(control, data)`).
    evex("vpermvarb_128", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::VBMI.with(X86Req::VL)),
    evex("vpermvarb_256", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::VBMI.with(X86Req::VL)),
    evex("vpermvarb_512", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::VBMI),
    evex("vpermb_zero_512", X86IntrinsicKind::EvexPermuteZero, X86ImmKind::None, X86Req::VBMI),
    evex("vpmultishiftqb_128", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::VBMI.with(X86Req::VL)),
    evex("vpmultishiftqb_256", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::VBMI.with(X86Req::VL)),
    evex("vpmultishiftqb_512", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::VBMI),
    evex("vpsravq_128", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vpsravq_256", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vpsravq_512", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::F),
    evex("vprolvd_128", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vprolvd_256", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vprolvd_512", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::F),
    evex("vprolvq_128", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vprolvq_256", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vprolvq_512", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::F),
    evex("vprorvd_128", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vprorvd_256", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vprorvd_512", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::F),
    evex("vprorvq_128", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vprorvq_256", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vprorvq_512", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::F),
    evex("vpsllvw_128", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::BW.with(X86Req::VL)),
    evex("vpsllvw_256", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::BW.with(X86Req::VL)),
    evex("vpsllvw_512", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::BW),
    evex("vpsrlvw_128", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::BW.with(X86Req::VL)),
    evex("vpsrlvw_256", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::BW.with(X86Req::VL)),
    evex("vpsrlvw_512", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::BW),
    evex("vpsravw_128", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::BW.with(X86Req::VL)),
    evex("vpsravw_256", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::BW.with(X86Req::VL)),
    evex("vpsravw_512", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::BW),
    // `vmaxp*`/`vminp*`: lane `i` is `a[i] > b[i] ? a[i] : b[i]` (`<` for
    // min), so `b`'s where either is a NaN or both are zeros. Not commutative.
    evex("vmaxps_512", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::F),
    evex("vmaxpd_512", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::F),
    evex("vminps_512", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::F),
    evex("vminpd_512", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::F),
    // `vpermilps`/`vpermilpd` with a variable control `(a, control)`, inside
    // each 128-bit lane.
    evex("vpermilvarps_512", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::F),
    evex("vpermilvarpd_512", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::F),

    // AVX-512 two-operand ops with an immediate byte: (v, v) -> v.
    evex("vshufi32x4_512", X86IntrinsicKind::EvexBinaryImm, X86ImmKind::U8, X86Req::F),
    evex("vshufi64x2_512", X86IntrinsicKind::EvexBinaryImm, X86ImmKind::U8, X86Req::F),
    evex("vshufps_512", X86IntrinsicKind::EvexBinaryImm, X86ImmKind::U8, X86Req::F),
    evex("vshufpd_512", X86IntrinsicKind::EvexBinaryImm, X86ImmKind::U8, X86Req::F),
    evex("vpalignr_512", X86IntrinsicKind::EvexBinaryImm, X86ImmKind::U8, X86Req::BW),

    // AVX-512 one-operand ops with an immediate byte: (v) -> v.
    evex("vplzcntd_128", X86IntrinsicKind::EvexUnary, X86ImmKind::None, X86Req::CD.with(X86Req::VL)),
    evex("vplzcntd_256", X86IntrinsicKind::EvexUnary, X86ImmKind::None, X86Req::CD.with(X86Req::VL)),
    evex("vplzcntd_512", X86IntrinsicKind::EvexUnary, X86ImmKind::None, X86Req::CD),
    evex("vplzcntq_128", X86IntrinsicKind::EvexUnary, X86ImmKind::None, X86Req::CD.with(X86Req::VL)),
    evex("vplzcntq_256", X86IntrinsicKind::EvexUnary, X86ImmKind::None, X86Req::CD.with(X86Req::VL)),
    evex("vplzcntq_512", X86IntrinsicKind::EvexUnary, X86ImmKind::None, X86Req::CD),
    evex("vpshufd_512", X86IntrinsicKind::EvexUnaryImm, X86ImmKind::U8, X86Req::F),
    evex("vpermqi_512", X86IntrinsicKind::EvexUnaryImm, X86ImmKind::U8, X86Req::F),
    evex("vpermpdi_512", X86IntrinsicKind::EvexUnaryImm, X86ImmKind::U8, X86Req::F),
    evex("vpshufhw_512", X86IntrinsicKind::EvexUnaryImm, X86ImmKind::U8, X86Req::BW),
    evex("vpshuflw_512", X86IntrinsicKind::EvexUnaryImm, X86ImmKind::U8, X86Req::BW),
    evex("vprold_128", X86IntrinsicKind::EvexUnaryImm, X86ImmKind::U8, X86Req::F.with(X86Req::VL)),
    evex("vprold_256", X86IntrinsicKind::EvexUnaryImm, X86ImmKind::U8, X86Req::F.with(X86Req::VL)),
    evex("vprold_512", X86IntrinsicKind::EvexUnaryImm, X86ImmKind::U8, X86Req::F),
    evex("vprolq_128", X86IntrinsicKind::EvexUnaryImm, X86ImmKind::U8, X86Req::F.with(X86Req::VL)),
    evex("vprolq_256", X86IntrinsicKind::EvexUnaryImm, X86ImmKind::U8, X86Req::F.with(X86Req::VL)),
    evex("vprolq_512", X86IntrinsicKind::EvexUnaryImm, X86ImmKind::U8, X86Req::F),
    evex("vprord_128", X86IntrinsicKind::EvexUnaryImm, X86ImmKind::U8, X86Req::F.with(X86Req::VL)),
    evex("vprord_256", X86IntrinsicKind::EvexUnaryImm, X86ImmKind::U8, X86Req::F.with(X86Req::VL)),
    evex("vprord_512", X86IntrinsicKind::EvexUnaryImm, X86ImmKind::U8, X86Req::F),
    evex("vprorq_128", X86IntrinsicKind::EvexUnaryImm, X86ImmKind::U8, X86Req::F.with(X86Req::VL)),
    evex("vprorq_256", X86IntrinsicKind::EvexUnaryImm, X86ImmKind::U8, X86Req::F.with(X86Req::VL)),
    evex("vprorq_512", X86IntrinsicKind::EvexUnaryImm, X86ImmKind::U8, X86Req::F),

    // AVX-512 128-bit block insert: (v512, v128) -> v512.
    evex("vinserti32x4_512", X86IntrinsicKind::EvexInsert, X86ImmKind::U8Below(4), X86Req::F),

    // AVX-512 three-operand permutes `vpermi2*`: (a, idx, b) -> v.
    evex("vfmaddps_512", X86IntrinsicKind::EvexFma, X86ImmKind::None, X86Req::F),
    evex("vfmaddpd_512", X86IntrinsicKind::EvexFma, X86ImmKind::None, X86Req::F),
    evex("vpermi2d_128", X86IntrinsicKind::EvexTernary, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vpermi2d_256", X86IntrinsicKind::EvexTernary, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vpermi2d_512", X86IntrinsicKind::EvexTernary, X86ImmKind::None, X86Req::F),
    evex("vpermi2q_128", X86IntrinsicKind::EvexTernary, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vpermi2q_256", X86IntrinsicKind::EvexTernary, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vpermi2q_512", X86IntrinsicKind::EvexTernary, X86ImmKind::None, X86Req::F),
    evex("vpermi2ps_128", X86IntrinsicKind::EvexTernary, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vpermi2ps_256", X86IntrinsicKind::EvexTernary, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vpermi2ps_512", X86IntrinsicKind::EvexTernary, X86ImmKind::None, X86Req::F),
    evex("vpermi2pd_128", X86IntrinsicKind::EvexTernary, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vpermi2pd_256", X86IntrinsicKind::EvexTernary, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vpermi2pd_512", X86IntrinsicKind::EvexTernary, X86ImmKind::None, X86Req::F),
    evex("vpermi2w_128", X86IntrinsicKind::EvexTernary, X86ImmKind::None, X86Req::BW.with(X86Req::VL)),
    evex("vpermi2w_256", X86IntrinsicKind::EvexTernary, X86ImmKind::None, X86Req::BW.with(X86Req::VL)),
    evex("vpermi2w_512", X86IntrinsicKind::EvexTernary, X86ImmKind::None, X86Req::BW),
    evex("vpermi2b_128", X86IntrinsicKind::EvexTernary, X86ImmKind::None, X86Req::VBMI.with(X86Req::VL)),
    evex("vpermi2b_256", X86IntrinsicKind::EvexTernary, X86ImmKind::None, X86Req::VBMI.with(X86Req::VL)),
    evex("vpermi2b_512", X86IntrinsicKind::EvexTernary, X86ImmKind::None, X86Req::VBMI),

    // AVX-512 ternary logic: (v, v, v) -> v, the immediate is the truth table.
    evex("vpternlogd_128", X86IntrinsicKind::EvexTernaryImm, X86ImmKind::U8, X86Req::F.with(X86Req::VL)),
    evex("vpternlogd_256", X86IntrinsicKind::EvexTernaryImm, X86ImmKind::U8, X86Req::F.with(X86Req::VL)),
    evex("vpternlogd_512", X86IntrinsicKind::EvexTernaryImm, X86ImmKind::U8, X86Req::F),
    evex("vpternlogq_128", X86IntrinsicKind::EvexTernaryImm, X86ImmKind::U8, X86Req::F.with(X86Req::VL)),
    evex("vpternlogq_256", X86IntrinsicKind::EvexTernaryImm, X86ImmKind::U8, X86Req::F.with(X86Req::VL)),
    evex("vpternlogq_512", X86IntrinsicKind::EvexTernaryImm, X86ImmKind::U8, X86Req::F),

    // AVX512-IFMA 52-bit multiply-adds: (acc, b, c) -> v.
    evex("vpmadd52luq_128", X86IntrinsicKind::EvexMadd52, X86ImmKind::None, X86Req::IFMA.with(X86Req::VL)),
    evex("vpmadd52luq_256", X86IntrinsicKind::EvexMadd52, X86ImmKind::None, X86Req::IFMA.with(X86Req::VL)),
    evex("vpmadd52luq_512", X86IntrinsicKind::EvexMadd52, X86ImmKind::None, X86Req::IFMA),
    evex("vpmadd52huq_128", X86IntrinsicKind::EvexMadd52, X86ImmKind::None, X86Req::IFMA.with(X86Req::VL)),
    evex("vpmadd52huq_256", X86IntrinsicKind::EvexMadd52, X86ImmKind::None, X86Req::IFMA.with(X86Req::VL)),
    evex("vpmadd52huq_512", X86IntrinsicKind::EvexMadd52, X86ImmKind::None, X86Req::IFMA),
    evex("vdpbf16ps_512", X86IntrinsicKind::EvexDot, X86ImmKind::None, X86Req::BF16),

    // VPCLMULQDQ `EVEX.512` carry-less multiply of one qword per 128-bit lane: (v512, v512) -> v512.
    evex("vpclmulqdq_512", X86IntrinsicKind::EvexBinaryImm, X86ImmKind::U8, X86Req::VPCLMULQDQ),

    // AVX-512 shifts by the count in the low quadword of an xmm: (v, v128) -> v.
    evex("vpsllw_512", X86IntrinsicKind::EvexShiftCount, X86ImmKind::None, X86Req::BW),
    evex("vpsrlw_512", X86IntrinsicKind::EvexShiftCount, X86ImmKind::None, X86Req::BW),
    evex("vpsraw_512", X86IntrinsicKind::EvexShiftCount, X86ImmKind::None, X86Req::BW),
    evex("vpslld_512", X86IntrinsicKind::EvexShiftCount, X86ImmKind::None, X86Req::F),
    evex("vpsllq_512", X86IntrinsicKind::EvexShiftCount, X86ImmKind::None, X86Req::F),
    evex("vpsrld_512", X86IntrinsicKind::EvexShiftCount, X86ImmKind::None, X86Req::F),
    evex("vpsrlq_512", X86IntrinsicKind::EvexShiftCount, X86ImmKind::None, X86Req::F),
    evex("vpsrad_512", X86IntrinsicKind::EvexShiftCount, X86ImmKind::None, X86Req::F),
    evex("vpsraq_128", X86IntrinsicKind::EvexShiftCount, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vpsraq_256", X86IntrinsicKind::EvexShiftCount, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vpsraq_512", X86IntrinsicKind::EvexShiftCount, X86ImmKind::None, X86Req::F),

    // AVX-512 compares into an opmask, then a general register: (v, v) -> iN, the immediate is the predicate.
    evex("vpcmpb_mask_128", X86IntrinsicKind::EvexCmpMask, X86ImmKind::U8Below(8), X86Req::BW.with(X86Req::VL)),
    evex("vpcmpb_mask_256", X86IntrinsicKind::EvexCmpMask, X86ImmKind::U8Below(8), X86Req::BW.with(X86Req::VL)),
    evex("vpcmpb_mask_512", X86IntrinsicKind::EvexCmpMask, X86ImmKind::U8Below(8), X86Req::BW),
    evex("vpcmpub_mask_128", X86IntrinsicKind::EvexCmpMask, X86ImmKind::U8Below(8), X86Req::BW.with(X86Req::VL)),
    evex("vpcmpub_mask_256", X86IntrinsicKind::EvexCmpMask, X86ImmKind::U8Below(8), X86Req::BW.with(X86Req::VL)),
    evex("vpcmpub_mask_512", X86IntrinsicKind::EvexCmpMask, X86ImmKind::U8Below(8), X86Req::BW),
    evex("vpcmpw_mask_128", X86IntrinsicKind::EvexCmpMask, X86ImmKind::U8Below(8), X86Req::BW.with(X86Req::VL)),
    evex("vpcmpw_mask_256", X86IntrinsicKind::EvexCmpMask, X86ImmKind::U8Below(8), X86Req::BW.with(X86Req::VL)),
    evex("vpcmpw_mask_512", X86IntrinsicKind::EvexCmpMask, X86ImmKind::U8Below(8), X86Req::BW),
    evex("vpcmpuw_mask_128", X86IntrinsicKind::EvexCmpMask, X86ImmKind::U8Below(8), X86Req::BW.with(X86Req::VL)),
    evex("vpcmpuw_mask_256", X86IntrinsicKind::EvexCmpMask, X86ImmKind::U8Below(8), X86Req::BW.with(X86Req::VL)),
    evex("vpcmpuw_mask_512", X86IntrinsicKind::EvexCmpMask, X86ImmKind::U8Below(8), X86Req::BW),
    evex("vpcmpd_mask_128", X86IntrinsicKind::EvexCmpMask, X86ImmKind::U8Below(8), X86Req::F.with(X86Req::VL)),
    evex("vpcmpd_mask_256", X86IntrinsicKind::EvexCmpMask, X86ImmKind::U8Below(8), X86Req::F.with(X86Req::VL)),
    evex("vpcmpd_mask_512", X86IntrinsicKind::EvexCmpMask, X86ImmKind::U8Below(8), X86Req::F),
    evex("vpcmpud_mask_128", X86IntrinsicKind::EvexCmpMask, X86ImmKind::U8Below(8), X86Req::F.with(X86Req::VL)),
    evex("vpcmpud_mask_256", X86IntrinsicKind::EvexCmpMask, X86ImmKind::U8Below(8), X86Req::F.with(X86Req::VL)),
    evex("vpcmpud_mask_512", X86IntrinsicKind::EvexCmpMask, X86ImmKind::U8Below(8), X86Req::F),
    evex("vpcmpq_mask_128", X86IntrinsicKind::EvexCmpMask, X86ImmKind::U8Below(8), X86Req::F.with(X86Req::VL)),
    evex("vpcmpq_mask_256", X86IntrinsicKind::EvexCmpMask, X86ImmKind::U8Below(8), X86Req::F.with(X86Req::VL)),
    evex("vpcmpq_mask_512", X86IntrinsicKind::EvexCmpMask, X86ImmKind::U8Below(8), X86Req::F),
    evex("vpcmpuq_mask_128", X86IntrinsicKind::EvexCmpMask, X86ImmKind::U8Below(8), X86Req::F.with(X86Req::VL)),
    evex("vpcmpuq_mask_256", X86IntrinsicKind::EvexCmpMask, X86ImmKind::U8Below(8), X86Req::F.with(X86Req::VL)),
    evex("vpcmpuq_mask_512", X86IntrinsicKind::EvexCmpMask, X86ImmKind::U8Below(8), X86Req::F),
    evex("vcmpps_mask_128", X86IntrinsicKind::EvexCmpMask, X86ImmKind::U8Below(32), X86Req::F.with(X86Req::VL)),
    evex("vcmpps_mask_256", X86IntrinsicKind::EvexCmpMask, X86ImmKind::U8Below(32), X86Req::F.with(X86Req::VL)),
    evex("vcmpps_mask_512", X86IntrinsicKind::EvexCmpMask, X86ImmKind::U8Below(32), X86Req::F),
    evex("vcmppd_mask_128", X86IntrinsicKind::EvexCmpMask, X86ImmKind::U8Below(32), X86Req::F.with(X86Req::VL)),
    evex("vcmppd_mask_256", X86IntrinsicKind::EvexCmpMask, X86ImmKind::U8Below(32), X86Req::F.with(X86Req::VL)),
    evex("vcmppd_mask_512", X86IntrinsicKind::EvexCmpMask, X86ImmKind::U8Below(32), X86Req::F),

    // AVX-512 blends by an integer mask: (mask, a, b) -> v, lane i is b where bit i is set.
    evex("vpblendmb_128", X86IntrinsicKind::EvexBlendMask, X86ImmKind::None, X86Req::BW.with(X86Req::VL)),
    evex("vpblendmb_256", X86IntrinsicKind::EvexBlendMask, X86ImmKind::None, X86Req::BW.with(X86Req::VL)),
    evex("vpblendmb_512", X86IntrinsicKind::EvexBlendMask, X86ImmKind::None, X86Req::BW),
    evex("vpblendmw_128", X86IntrinsicKind::EvexBlendMask, X86ImmKind::None, X86Req::BW.with(X86Req::VL)),
    evex("vpblendmw_256", X86IntrinsicKind::EvexBlendMask, X86ImmKind::None, X86Req::BW.with(X86Req::VL)),
    evex("vpblendmw_512", X86IntrinsicKind::EvexBlendMask, X86ImmKind::None, X86Req::BW),
    evex("vpblendmd_128", X86IntrinsicKind::EvexBlendMask, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vpblendmd_256", X86IntrinsicKind::EvexBlendMask, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vpblendmd_512", X86IntrinsicKind::EvexBlendMask, X86ImmKind::None, X86Req::F),
    evex("vpblendmq_128", X86IntrinsicKind::EvexBlendMask, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vpblendmq_256", X86IntrinsicKind::EvexBlendMask, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vpblendmq_512", X86IntrinsicKind::EvexBlendMask, X86ImmKind::None, X86Req::F),

    // AVX-512 compress and expand under an integer mask: (a, src, mask) -> v.
    evex("vpcompressd_128", X86IntrinsicKind::EvexCompress, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vpcompressd_256", X86IntrinsicKind::EvexCompress, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vpcompressd_512", X86IntrinsicKind::EvexCompress, X86ImmKind::None, X86Req::F),
    evex("vpcompressq_128", X86IntrinsicKind::EvexCompress, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vpcompressq_256", X86IntrinsicKind::EvexCompress, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vpcompressq_512", X86IntrinsicKind::EvexCompress, X86ImmKind::None, X86Req::F),
    evex("vcompressps_128", X86IntrinsicKind::EvexCompress, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vcompressps_256", X86IntrinsicKind::EvexCompress, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vcompressps_512", X86IntrinsicKind::EvexCompress, X86ImmKind::None, X86Req::F),
    evex("vcompresspd_128", X86IntrinsicKind::EvexCompress, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vcompresspd_256", X86IntrinsicKind::EvexCompress, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vcompresspd_512", X86IntrinsicKind::EvexCompress, X86ImmKind::None, X86Req::F),
    evex("vpexpandd_128", X86IntrinsicKind::EvexExpand, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vpexpandd_256", X86IntrinsicKind::EvexExpand, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vpexpandd_512", X86IntrinsicKind::EvexExpand, X86ImmKind::None, X86Req::F),
    evex("vpexpandq_128", X86IntrinsicKind::EvexExpand, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vpexpandq_256", X86IntrinsicKind::EvexExpand, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vpexpandq_512", X86IntrinsicKind::EvexExpand, X86ImmKind::None, X86Req::F),
    evex("vexpandps_128", X86IntrinsicKind::EvexExpand, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vexpandps_256", X86IntrinsicKind::EvexExpand, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vexpandps_512", X86IntrinsicKind::EvexExpand, X86ImmKind::None, X86Req::F),
    evex("vexpandpd_128", X86IntrinsicKind::EvexExpand, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vexpandpd_256", X86IntrinsicKind::EvexExpand, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vexpandpd_512", X86IntrinsicKind::EvexExpand, X86ImmKind::None, X86Req::F),

    // AVX-512 14-bit reciprocal and reciprocal square root estimates under an integer mask: (a, src, mask) -> v.
    evex("vpopcntd_128", X86IntrinsicKind::EvexUnaryMask, X86ImmKind::None, X86Req::VPOPCNTDQ.with(X86Req::VL)),
    evex("vpopcntd_256", X86IntrinsicKind::EvexUnaryMask, X86ImmKind::None, X86Req::VPOPCNTDQ.with(X86Req::VL)),
    evex("vpopcntd_512", X86IntrinsicKind::EvexUnaryMask, X86ImmKind::None, X86Req::VPOPCNTDQ),
    evex("vpopcntq_128", X86IntrinsicKind::EvexUnaryMask, X86ImmKind::None, X86Req::VPOPCNTDQ.with(X86Req::VL)),
    evex("vpopcntq_256", X86IntrinsicKind::EvexUnaryMask, X86ImmKind::None, X86Req::VPOPCNTDQ.with(X86Req::VL)),
    evex("vpopcntq_512", X86IntrinsicKind::EvexUnaryMask, X86ImmKind::None, X86Req::VPOPCNTDQ),
    evex("vrcp14ps_128", X86IntrinsicKind::EvexUnaryMask, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vrcp14ps_256", X86IntrinsicKind::EvexUnaryMask, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vrcp14ps_512", X86IntrinsicKind::EvexUnaryMask, X86ImmKind::None, X86Req::F),
    evex("vrcp14pd_128", X86IntrinsicKind::EvexUnaryMask, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vrcp14pd_256", X86IntrinsicKind::EvexUnaryMask, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vrcp14pd_512", X86IntrinsicKind::EvexUnaryMask, X86ImmKind::None, X86Req::F),
    evex("vrsqrt14ps_128", X86IntrinsicKind::EvexUnaryMask, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vrsqrt14ps_256", X86IntrinsicKind::EvexUnaryMask, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vrsqrt14ps_512", X86IntrinsicKind::EvexUnaryMask, X86ImmKind::None, X86Req::F),
    evex("vrsqrt14pd_128", X86IntrinsicKind::EvexUnaryMask, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vrsqrt14pd_256", X86IntrinsicKind::EvexUnaryMask, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vrsqrt14pd_512", X86IntrinsicKind::EvexUnaryMask, X86ImmKind::None, X86Req::F),

    // AVX-512 round to a multiple of 2^-imm[7:4] under an integer mask: (a, src, mask) -> v, the immediate says how.
    evex("vrndscaleps_128", X86IntrinsicKind::EvexUnaryMask, X86ImmKind::U8, X86Req::F.with(X86Req::VL)),
    evex("vrndscaleps_256", X86IntrinsicKind::EvexUnaryMask, X86ImmKind::U8, X86Req::F.with(X86Req::VL)),
    evex("vrndscaleps_512", X86IntrinsicKind::EvexUnaryMask, X86ImmKind::U8, X86Req::F),
    evex("vrndscalepd_128", X86IntrinsicKind::EvexUnaryMask, X86ImmKind::U8, X86Req::F.with(X86Req::VL)),
    evex("vrndscalepd_256", X86IntrinsicKind::EvexUnaryMask, X86ImmKind::U8, X86Req::F.with(X86Req::VL)),
    evex("vrndscalepd_512", X86IntrinsicKind::EvexUnaryMask, X86ImmKind::U8, X86Req::F),

    // AVX-512 narrowing moves (truncating, signed and unsigned saturating) under an integer mask: (a, src, mask) -> v128|v256.
    evex("vpmovqb_128", X86IntrinsicKind::EvexNarrow, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vpmovqb_256", X86IntrinsicKind::EvexNarrow, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vpmovqb_512", X86IntrinsicKind::EvexNarrow, X86ImmKind::None, X86Req::F),
    evex("vpmovqw_128", X86IntrinsicKind::EvexNarrow, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vpmovqw_256", X86IntrinsicKind::EvexNarrow, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vpmovqw_512", X86IntrinsicKind::EvexNarrow, X86ImmKind::None, X86Req::F),
    evex("vpmovqd_128", X86IntrinsicKind::EvexNarrow, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vpmovqd_256", X86IntrinsicKind::EvexNarrow, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vpmovqd_512", X86IntrinsicKind::EvexNarrow, X86ImmKind::None, X86Req::F),
    evex("vpmovdb_128", X86IntrinsicKind::EvexNarrow, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vpmovdb_256", X86IntrinsicKind::EvexNarrow, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vpmovdb_512", X86IntrinsicKind::EvexNarrow, X86ImmKind::None, X86Req::F),
    evex("vpmovdw_128", X86IntrinsicKind::EvexNarrow, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vpmovdw_256", X86IntrinsicKind::EvexNarrow, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vpmovdw_512", X86IntrinsicKind::EvexNarrow, X86ImmKind::None, X86Req::F),
    evex("vpmovwb_128", X86IntrinsicKind::EvexNarrow, X86ImmKind::None, X86Req::BW.with(X86Req::VL)),
    evex("vpmovwb_256", X86IntrinsicKind::EvexNarrow, X86ImmKind::None, X86Req::BW.with(X86Req::VL)),
    evex("vpmovwb_512", X86IntrinsicKind::EvexNarrow, X86ImmKind::None, X86Req::BW),
    evex("vpmovsqb_128", X86IntrinsicKind::EvexNarrow, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vpmovsqb_256", X86IntrinsicKind::EvexNarrow, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vpmovsqb_512", X86IntrinsicKind::EvexNarrow, X86ImmKind::None, X86Req::F),
    evex("vpmovsqw_128", X86IntrinsicKind::EvexNarrow, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vpmovsqw_256", X86IntrinsicKind::EvexNarrow, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vpmovsqw_512", X86IntrinsicKind::EvexNarrow, X86ImmKind::None, X86Req::F),
    evex("vpmovsqd_128", X86IntrinsicKind::EvexNarrow, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vpmovsqd_256", X86IntrinsicKind::EvexNarrow, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vpmovsqd_512", X86IntrinsicKind::EvexNarrow, X86ImmKind::None, X86Req::F),
    evex("vpmovsdb_128", X86IntrinsicKind::EvexNarrow, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vpmovsdb_256", X86IntrinsicKind::EvexNarrow, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vpmovsdb_512", X86IntrinsicKind::EvexNarrow, X86ImmKind::None, X86Req::F),
    evex("vpmovsdw_128", X86IntrinsicKind::EvexNarrow, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vpmovsdw_256", X86IntrinsicKind::EvexNarrow, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vpmovsdw_512", X86IntrinsicKind::EvexNarrow, X86ImmKind::None, X86Req::F),
    evex("vpmovswb_128", X86IntrinsicKind::EvexNarrow, X86ImmKind::None, X86Req::BW.with(X86Req::VL)),
    evex("vpmovswb_256", X86IntrinsicKind::EvexNarrow, X86ImmKind::None, X86Req::BW.with(X86Req::VL)),
    evex("vpmovswb_512", X86IntrinsicKind::EvexNarrow, X86ImmKind::None, X86Req::BW),
    evex("vpmovusqb_128", X86IntrinsicKind::EvexNarrow, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vpmovusqb_256", X86IntrinsicKind::EvexNarrow, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vpmovusqb_512", X86IntrinsicKind::EvexNarrow, X86ImmKind::None, X86Req::F),
    evex("vpmovusqw_128", X86IntrinsicKind::EvexNarrow, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vpmovusqw_256", X86IntrinsicKind::EvexNarrow, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vpmovusqw_512", X86IntrinsicKind::EvexNarrow, X86ImmKind::None, X86Req::F),
    evex("vpmovusqd_128", X86IntrinsicKind::EvexNarrow, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vpmovusqd_256", X86IntrinsicKind::EvexNarrow, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vpmovusqd_512", X86IntrinsicKind::EvexNarrow, X86ImmKind::None, X86Req::F),
    evex("vpmovusdb_128", X86IntrinsicKind::EvexNarrow, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vpmovusdb_256", X86IntrinsicKind::EvexNarrow, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vpmovusdb_512", X86IntrinsicKind::EvexNarrow, X86ImmKind::None, X86Req::F),
    evex("vpmovusdw_128", X86IntrinsicKind::EvexNarrow, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vpmovusdw_256", X86IntrinsicKind::EvexNarrow, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex("vpmovusdw_512", X86IntrinsicKind::EvexNarrow, X86ImmKind::None, X86Req::F),
    evex("vpmovuswb_128", X86IntrinsicKind::EvexNarrow, X86ImmKind::None, X86Req::BW.with(X86Req::VL)),
    evex("vpmovuswb_256", X86IntrinsicKind::EvexNarrow, X86ImmKind::None, X86Req::BW.with(X86Req::VL)),
    evex("vpmovuswb_512", X86IntrinsicKind::EvexNarrow, X86ImmKind::None, X86Req::BW),

    // AVX512-VNNI `EVEX` dot products: (acc, a, b) -> v, dword i is acc[i] plus
    // the products of dword i of a and b (the `s` forms saturate).
    evex("vpdpbusd_128", X86IntrinsicKind::EvexMadd52, X86ImmKind::None, X86Req::VNNI.with(X86Req::VL)),
    evex("vpdpbusd_256", X86IntrinsicKind::EvexMadd52, X86ImmKind::None, X86Req::VNNI.with(X86Req::VL)),
    evex("vpdpbusd_512", X86IntrinsicKind::EvexMadd52, X86ImmKind::None, X86Req::VNNI),
    evex("vpdpbusds_128", X86IntrinsicKind::EvexMadd52, X86ImmKind::None, X86Req::VNNI.with(X86Req::VL)),
    evex("vpdpbusds_256", X86IntrinsicKind::EvexMadd52, X86ImmKind::None, X86Req::VNNI.with(X86Req::VL)),
    evex("vpdpbusds_512", X86IntrinsicKind::EvexMadd52, X86ImmKind::None, X86Req::VNNI),
    evex("vpdpwssd_128", X86IntrinsicKind::EvexMadd52, X86ImmKind::None, X86Req::VNNI.with(X86Req::VL)),
    evex("vpdpwssd_256", X86IntrinsicKind::EvexMadd52, X86ImmKind::None, X86Req::VNNI.with(X86Req::VL)),
    evex("vpdpwssd_512", X86IntrinsicKind::EvexMadd52, X86ImmKind::None, X86Req::VNNI),
    evex("vpdpwssds_128", X86IntrinsicKind::EvexMadd52, X86ImmKind::None, X86Req::VNNI.with(X86Req::VL)),
    evex("vpdpwssds_256", X86IntrinsicKind::EvexMadd52, X86ImmKind::None, X86Req::VNNI.with(X86Req::VL)),
    evex("vpdpwssds_512", X86IntrinsicKind::EvexMadd52, X86ImmKind::None, X86Req::VNNI),

    // GFNI `EVEX.512` byte ops (`+gfni` and `+avx512f`): (v512, v512) -> v512.
    evex("gf2p8mulb_512", X86IntrinsicKind::EvexBinary, X86ImmKind::None, X86Req::F.with(X86Req::GFNI)),
    evex("gf2p8affineqb_512", X86IntrinsicKind::EvexBinaryImm, X86ImmKind::U8, X86Req::F.with(X86Req::GFNI)),
    evex("gf2p8affineinvqb_512", X86IntrinsicKind::EvexBinaryImm, X86ImmKind::U8, X86Req::F.with(X86Req::GFNI)),

    // AVX-512 masked loads (fault-suppressing, read memory, not pure): (ptr, mask, src) -> v.
    evex_mem("maskload_epi8_128", X86IntrinsicKind::EvexMaskLoad, X86ImmKind::None, X86Req::BW.with(X86Req::VL)),
    evex_mem("maskload_epi8_256", X86IntrinsicKind::EvexMaskLoad, X86ImmKind::None, X86Req::BW.with(X86Req::VL)),
    evex_mem("maskload_epi8_512", X86IntrinsicKind::EvexMaskLoad, X86ImmKind::None, X86Req::BW),
    evex_mem("maskload_epi16_128", X86IntrinsicKind::EvexMaskLoad, X86ImmKind::None, X86Req::BW.with(X86Req::VL)),
    evex_mem("maskload_epi16_256", X86IntrinsicKind::EvexMaskLoad, X86ImmKind::None, X86Req::BW.with(X86Req::VL)),
    evex_mem("maskload_epi16_512", X86IntrinsicKind::EvexMaskLoad, X86ImmKind::None, X86Req::BW),
    evex_mem("maskload_epi32_128", X86IntrinsicKind::EvexMaskLoad, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex_mem("maskload_epi32_256", X86IntrinsicKind::EvexMaskLoad, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex_mem("maskload_epi32_512", X86IntrinsicKind::EvexMaskLoad, X86ImmKind::None, X86Req::F),
    evex_mem("maskload_epi64_128", X86IntrinsicKind::EvexMaskLoad, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex_mem("maskload_epi64_256", X86IntrinsicKind::EvexMaskLoad, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex_mem("maskload_epi64_512", X86IntrinsicKind::EvexMaskLoad, X86ImmKind::None, X86Req::F),

    // AVX-512 masked stores (fault-suppressing, write memory, not pure): (ptr, mask, v) -> ().
    evex_mem("maskstore_epi8_128", X86IntrinsicKind::EvexMaskStore, X86ImmKind::None, X86Req::BW.with(X86Req::VL)),
    evex_mem("maskstore_epi8_256", X86IntrinsicKind::EvexMaskStore, X86ImmKind::None, X86Req::BW.with(X86Req::VL)),
    evex_mem("maskstore_epi8_512", X86IntrinsicKind::EvexMaskStore, X86ImmKind::None, X86Req::BW),
    evex_mem("maskstore_epi16_128", X86IntrinsicKind::EvexMaskStore, X86ImmKind::None, X86Req::BW.with(X86Req::VL)),
    evex_mem("maskstore_epi16_256", X86IntrinsicKind::EvexMaskStore, X86ImmKind::None, X86Req::BW.with(X86Req::VL)),
    evex_mem("maskstore_epi16_512", X86IntrinsicKind::EvexMaskStore, X86ImmKind::None, X86Req::BW),
    evex_mem("maskstore_epi32_128", X86IntrinsicKind::EvexMaskStore, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex_mem("maskstore_epi32_256", X86IntrinsicKind::EvexMaskStore, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex_mem("compressstore_epi32_512", X86IntrinsicKind::EvexMaskStore, X86ImmKind::None, X86Req::F),
    evex_mem("maskstore_epi32_512", X86IntrinsicKind::EvexMaskStore, X86ImmKind::None, X86Req::F),
    evex_mem("maskstore_epi64_128", X86IntrinsicKind::EvexMaskStore, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex_mem("maskstore_epi64_256", X86IntrinsicKind::EvexMaskStore, X86ImmKind::None, X86Req::F.with(X86Req::VL)),
    evex_mem("maskstore_epi64_512", X86IntrinsicKind::EvexMaskStore, X86ImmKind::None, X86Req::F),

];

/// Resolves a `__forge_x86_*` symbol name against [`X86_INTRINSICS`].
///
/// Returns the matching [`X86IntrinsicSpec`] and, for immediate-suffixed ops,
/// the parsed `u8` immediate (already validated against [`X86ImmKind`]).
pub fn lookup_x86_intrinsic(symbol: &str) -> Option<(&'static X86IntrinsicSpec, Option<u8>)> {
    let rest = symbol.strip_prefix(X86_INTRINSIC_PREFIX)?;
    if rest.starts_with("asm_") {
        return None;
    }
    if let Some(s) = X86_INTRINSICS.iter().find(|s| s.imm == X86ImmKind::None && s.name == rest) {
        return Some((s, None));
    }
    let (base, raw_imm) = rest.rsplit_once('_')?;
    let imm = raw_imm.parse::<u8>().ok()?;
    let s = X86_INTRINSICS.iter().find(|s| s.imm != X86ImmKind::None && s.name == base)?;
    match s.imm {
        X86ImmKind::U8 => Some((s, Some(imm))),
        X86ImmKind::U8Below(max) if imm < max => Some((s, Some(imm))),
        X86ImmKind::None | X86ImmKind::U8Below(_) => None,
    }
}

/// Whether `symbol` names a pure register-to-register `__forge_x86_*` pseudo-op.
#[inline]
pub fn is_pure_x86_intrinsic(symbol: &str) -> bool {
    lookup_x86_intrinsic(symbol).is_some_and(|(s, _)| s.pure)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn registry_has_unique_names_and_roundtrips() {
        let mut seen = HashSet::new();
        for entry in X86_INTRINSICS {
            assert!(seen.insert(entry.name), "duplicate x86 intrinsic name `{}`", entry.name);
            let sample = match entry.imm {
                X86ImmKind::None => format!("{X86_INTRINSIC_PREFIX}{}", entry.name),
                X86ImmKind::U8 | X86ImmKind::U8Below(_) => format!("{X86_INTRINSIC_PREFIX}{}_0", entry.name),
            };
            let (found, imm) = lookup_x86_intrinsic(&sample)
                .unwrap_or_else(|| panic!("failed to resolve `{sample}`"));
            assert_eq!(found, entry);
            assert_eq!(imm.is_some(), entry.imm != X86ImmKind::None);
            assert_eq!(is_pure_x86_intrinsic(&sample), entry.pure);

            if let X86ImmKind::U8Below(max) = entry.imm {
                let valid = format!("{X86_INTRINSIC_PREFIX}{}_{}", entry.name, max - 1);
                assert!(lookup_x86_intrinsic(&valid).is_some(), "`{valid}` should be valid");
                let invalid = format!("{X86_INTRINSIC_PREFIX}{}_{max}", entry.name);
                assert!(lookup_x86_intrinsic(&invalid).is_none(), "`{invalid}` should be rejected");
            }
        }
    }

    #[test]
    fn f16c_conversions_are_pure_and_take_any_rounding_immediate() {
        for width in ["128", "256"] {
            let extend = format!("{X86_INTRINSIC_PREFIX}vcvtph2ps_{width}");
            let (spec, imm) = lookup_x86_intrinsic(&extend).unwrap();
            assert_eq!((spec.kind, spec.pure, imm), (X86IntrinsicKind::F16cExtend, true, None));
            assert!(lookup_x86_intrinsic(&format!("{extend}_0")).is_none(), "`vcvtph2ps` has no immediate");

            let truncate = format!("{X86_INTRINSIC_PREFIX}vcvtps2ph_{width}");
            for round in 0..=255u8 {
                let (spec, imm) = lookup_x86_intrinsic(&format!("{truncate}_{round}")).unwrap();
                assert_eq!((spec.kind, spec.pure, imm), (X86IntrinsicKind::F16cTruncate, true, Some(round)));
            }
            for bad in [truncate.clone(), format!("{truncate}_256"), format!("{truncate}_-1")] {
                assert!(lookup_x86_intrinsic(&bad).is_none(), "`{bad}` should be rejected");
            }
        }
    }

    #[test]
    fn evex_entries_name_their_width_and_features() {
        let evex_kinds = [
            X86IntrinsicKind::EvexBinary,
            X86IntrinsicKind::EvexBinaryImm,
            X86IntrinsicKind::EvexUnaryImm,
            X86IntrinsicKind::EvexUnary,
            X86IntrinsicKind::EvexInsert,
            X86IntrinsicKind::EvexTernary,
            X86IntrinsicKind::EvexTernaryImm,
            X86IntrinsicKind::EvexMadd52,
            X86IntrinsicKind::EvexDot,
            X86IntrinsicKind::EvexFma,
            X86IntrinsicKind::EvexShiftCount,
            X86IntrinsicKind::EvexCmpMask,
            X86IntrinsicKind::EvexBlendMask,
            X86IntrinsicKind::EvexCompress,
            X86IntrinsicKind::EvexExpand,
            X86IntrinsicKind::EvexNarrow,
            X86IntrinsicKind::EvexUnaryMask,
            X86IntrinsicKind::EvexPermuteZero,
            X86IntrinsicKind::EvexMaskLoad,
            X86IntrinsicKind::EvexMaskStore,
        ];
        let mut count = 0;
        for entry in X86_INTRINSICS {
            let is_evex = evex_kinds.contains(&entry.kind);
            assert_eq!(is_evex, entry.req.avx512f(), "`{}`: an AVX-512 kind and its features go together", entry.name);
            if !is_evex {
                assert_eq!(entry.evex_bits(), None);
                // Only GFNI and AVX-VNNI gate a non-`EVEX` entry on a feature.
                let feat = matches!(entry.kind, X86IntrinsicKind::Gfni | X86IntrinsicKind::AvxVnni);
                assert_eq!(feat, entry.req != X86Req::NONE, "`{}`", entry.name);
                continue;
            }
            count += 1;
            let bits = entry.evex_bits().unwrap_or_else(|| panic!("`{}` has no width suffix", entry.name));
            assert!(entry.req.avx512f(), "`{}` needs AVX512F", entry.name);
            // Below 512 bits an EVEX instruction needs AVX512VL; at 512 it must not ask for it.
            assert_eq!(entry.req.avx512vl(), bits < 512, "`{}`", entry.name);
            let memory = matches!(entry.kind, X86IntrinsicKind::EvexMaskLoad | X86IntrinsicKind::EvexMaskStore);
            assert_eq!(entry.pure, !memory, "`{}`: register forms are pure, memory forms are not", entry.name);
        }
        assert!(count > 200, "{count} AVX-512 entries");
        assert!(X86Req::BW.contains(X86Req::F) && X86Req::DQ.contains(X86Req::F));
        assert!(!X86Req::F.contains(X86Req::BW) && X86Req::BW.with(X86Req::VL).avx512vl());
        let (spec, imm) = lookup_x86_intrinsic("__forge_x86_vpcmpub_mask_512_6").unwrap();
        assert_eq!((spec.kind, imm), (X86IntrinsicKind::EvexCmpMask, Some(6)));
        assert!(lookup_x86_intrinsic("__forge_x86_vpcmpub_mask_512_8").is_none(), "integer predicates are 0..8");
        assert!(lookup_x86_intrinsic("__forge_x86_vinserti32x4_512_4").is_none());
        assert!(!is_pure_x86_intrinsic("__forge_x86_maskload_epi32_512"));
        assert!(is_pure_x86_intrinsic("__forge_x86_vpternlogq_512_150"));
        let (spec, imm) = lookup_x86_intrinsic("__forge_x86_vrndscaleps_512_255").unwrap();
        assert_eq!((spec.kind, spec.req, imm), (X86IntrinsicKind::EvexUnaryMask, X86Req::F, Some(255)));
        assert!(is_pure_x86_intrinsic("__forge_x86_vrndscalepd_128_4"));
        assert!(lookup_x86_intrinsic("__forge_x86_vrndscaleps_512").is_none(), "`vrndscale` takes its immediate");
        assert!(X86Req::IFMA.avx512f() && X86Req::IFMA.avx512ifma() && !X86Req::IFMA.vpclmulqdq());
        assert!(X86Req::VPCLMULQDQ.avx512f() && X86Req::VPCLMULQDQ.vpclmulqdq() && !X86Req::VPCLMULQDQ.avx512vl());
        assert!(X86Req::VBMI.avx512f() && X86Req::VBMI.avx512vbmi() && !X86Req::VBMI.avx512ifma() && !X86Req::IFMA.avx512vbmi());
        for (sym, req) in [
            ("__forge_x86_vpmadd52luq_256", X86Req::IFMA.with(X86Req::VL)),
            ("__forge_x86_vpmadd52huq_512", X86Req::IFMA),
            ("__forge_x86_vpclmulqdq_512_17", X86Req::VPCLMULQDQ),
            ("__forge_x86_vpermvarb_512", X86Req::VBMI),
            ("__forge_x86_vpermi2b_256", X86Req::VBMI.with(X86Req::VL)),
            ("__forge_x86_vpmultishiftqb_128", X86Req::VBMI.with(X86Req::VL)),
        ] {
            let (spec, _) = lookup_x86_intrinsic(sym).unwrap();
            assert_eq!(spec.req, req, "`{sym}`");
            assert!(spec.pure, "`{sym}`");
        }
    }

    /// Wave 32: the GFNI, VNNI, integer masked and gather entries, and the
    /// widened feature set (`X86Req` grew past eight bits).
    #[test]
    fn wave32_entries_and_features() {
        assert!(X86Req::VNNI.avx512f() && X86Req::VNNI.avx512vnni() && !X86Req::VNNI.avxvnni());
        assert!(X86Req::GFNI.gfni() && !X86Req::GFNI.avx512f());
        assert!(X86Req::AVX_VNNI.avxvnni() && !X86Req::AVX_VNNI.avx512f() && !X86Req::AVX_VNNI.avx512vnni());
        assert_eq!(X86Req::AVX_VNNI.bits(), 512, "a bit past u8");
        for (sym, kind, req, pure) in [
            ("__forge_x86_vpdpbusd_512", X86IntrinsicKind::EvexMadd52, X86Req::VNNI, true),
            ("__forge_x86_vpdpwssds_128", X86IntrinsicKind::EvexMadd52, X86Req::VNNI.with(X86Req::VL), true),
            ("__forge_x86_vpdpbusds_avx_256", X86IntrinsicKind::AvxVnni, X86Req::AVX_VNNI, true),
            ("__forge_x86_gf2p8mulb_128", X86IntrinsicKind::Gfni, X86Req::GFNI, true),
            ("__forge_x86_gf2p8affineqb_256_99", X86IntrinsicKind::Gfni, X86Req::GFNI, true),
            ("__forge_x86_gf2p8affineinvqb_512_0", X86IntrinsicKind::EvexBinaryImm, X86Req::F.with(X86Req::GFNI), true),
            ("__forge_x86_maskload_q_256", X86IntrinsicKind::AvxMaskLoad, X86Req::NONE, false),
            ("__forge_x86_maskstore_d_128", X86IntrinsicKind::AvxMaskStore, X86Req::NONE, false),
            ("__forge_x86_vpgatherqd_256_3", X86IntrinsicKind::Avx2Gather, X86Req::NONE, false),
        ] {
            let (spec, _) = lookup_x86_intrinsic(sym).unwrap_or_else(|| panic!("`{sym}`"));
            assert_eq!((spec.kind, spec.req, spec.pure), (kind, req, pure), "`{sym}`");
        }
        assert_eq!(lookup_x86_intrinsic("__forge_x86_vpdpbusd_avx_128").unwrap().0.evex_bits(), None);
        assert_eq!(lookup_x86_intrinsic("__forge_x86_gf2p8mulb_512").unwrap().0.evex_bits(), Some(512));
        // A gather's scale is 1, 2, 4 or 8: shifts 0..4 only.
        assert!(lookup_x86_intrinsic("__forge_x86_vgatherdps_256_4").is_none());
        assert!(lookup_x86_intrinsic("__forge_x86_vgatherdps_256").is_none());
    }

    #[test]
    fn impure_and_non_intrinsic_symbols_are_not_pure() {
        for sym in [
            "__forge_x86_cpuid",
            "__forge_x86_xgetbv",
            "__forge_x86_prefetch",
            "__forge_x86_asm_90",
            "__forge_x86_aes_sbox",
            "__forge_x86_cmpps_8",
            "__forge_x86_sha1rnds4_4",
            "__forge_x86_avx2_nonexistent",
            "__forge_x86_unknown",
            "memcpy",
        ] {
            assert!(!is_pure_x86_intrinsic(sym), "`{sym}` must not be classified as pure");
        }
    }
}
