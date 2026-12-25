//! AArch64 machine instructions (before and after register allocation).
//!
//! Instructions are created with virtual registers by `lower.rs`; after
//! allocation, `visit_operands` rewrites them in place to physical
//! registers and `emit.rs` encodes them. A few variants are pseudo
//! instructions expanded at emission time using the reserved scratch
//! registers x16/x17 (constant materialization, CAS, memcpy, ...).

use forge_codegen::{OperandKind, PRegSet, Reg, RelocTarget};

use crate::regs::is_ra_preg;

/// Operand size of an integer instruction.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum Size {
    W,
    X,
}

impl Size {
    #[inline]
    pub fn sf(self) -> u32 {
        match self {
            Size::W => 0,
            Size::X => 1,
        }
    }
    #[inline]
    pub fn bits(self) -> u32 {
        match self {
            Size::W => 32,
            Size::X => 64,
        }
    }
    pub fn from_bits(bits: u32) -> Size {
        if bits > 32 { Size::X } else { Size::W }
    }
}

/// Scalar float size.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum FSize {
    H,
    S,
    D,
}

impl FSize {
    #[inline]
    pub fn ftype(self) -> u32 {
        match self {
            FSize::H => 3,
            FSize::S => 0,
            FSize::D => 1,
        }
    }
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum AluOp {
    Add,
    Sub,
    Adds,
    Subs,
    And,
    Orr,
    Eor,
    Ands,
    Bic,
    Orn,
    Eon,
    Bics,
    // 2-source data processing (register form only)
    Udiv,
    Sdiv,
    Lslv,
    Lsrv,
    Asrv,
    Rorv,
    Smulh,
    Umulh,
    // CRC32 extension: rd(w) = crc(rn(w), low 8/16/32/64 bits of rm);
    // the `c` forms use the Castagnoli polynomial.
    Crc32b,
    Crc32h,
    Crc32w,
    Crc32x,
    Crc32cb,
    Crc32ch,
    Crc32cw,
    Crc32cx,
    // Add / subtract with carry: rd = rn + rm + C, rd = rn - rm - !C. They
    // read NZCV (and leave it alone).
    Adc,
    Sbc,
}

impl AluOp {
    /// Reads NZCV (`adc` / `sbc`).
    pub fn reads_flags(self) -> bool {
        matches!(self, AluOp::Adc | AluOp::Sbc)
    }
}

/// Crypto extension instructions (AES, SHA-1, SHA-256, SHA-512, SHA-3,
/// and 64-bit polynomial multiply), reached through `core::arch` intrinsics.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum CryptoOp {
    Sha1c,
    Sha1p,
    Sha1m,
    Sha1su0,
    Sha256h,
    Sha256h2,
    Sha256su1,
    Sha1h,
    Sha1su1,
    Sha256su0,
    Aese,
    Aesd,
    Aesmc,
    Aesimc,
    /// pmull vd.1q, vn.1d, vm.1d
    Pmull64,
    /// pmull2 vd.1q, vn.2d, vm.2d: the product of the two high lanes
    Pmull2,
    Sha512h,
    Sha512h2,
    Sha512su1,
    Sha512su0,
    /// rd = rn ^ rol64(rm, 1)
    Rax1,
    /// rd = rn ^ rm ^ ra (`acc` is `ra`)
    Eor3,
    /// rd = rn ^ (rm & !ra) (`acc` is `ra`)
    Bcax,
    /// xar vd.2d, vn.2d, vm.2d, #imm6: ror64(vn ^ vm, imm6) per lane
    Xar(u8),
}

impl CryptoOp {
    /// True if the instruction updates `rd` in place (its first source).
    pub fn destructive(self) -> bool {
        use CryptoOp::*;
        !matches!(self, Sha1h | Aesmc | Aesimc | Pmull64 | Pmull2 | Rax1 | Eor3 | Bcax | Xar(_))
    }
    pub fn from_name(name: &str) -> Option<CryptoOp> {
        if let Some(rest) = name.strip_prefix("xar_") {
            if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) {
                let imm: u8 = rest.parse().ok()?;
                if imm < 64 && rest.len() == if imm < 10 { 1 } else { 2 } {
                    return Some(CryptoOp::Xar(imm));
                }
            }
            return None;
        }
        Some(match name {
            "sha1c" => CryptoOp::Sha1c,
            "sha1p" => CryptoOp::Sha1p,
            "sha1m" => CryptoOp::Sha1m,
            "sha1su0" => CryptoOp::Sha1su0,
            "sha256h" => CryptoOp::Sha256h,
            "sha256h2" => CryptoOp::Sha256h2,
            "sha256su1" => CryptoOp::Sha256su1,
            "sha1h" => CryptoOp::Sha1h,
            "sha1su1" => CryptoOp::Sha1su1,
            "sha256su0" => CryptoOp::Sha256su0,
            "aese" => CryptoOp::Aese,
            "aesd" => CryptoOp::Aesd,
            "aesmc" => CryptoOp::Aesmc,
            "aesimc" => CryptoOp::Aesimc,
            "pmull64" => CryptoOp::Pmull64,
            "sha512h" => CryptoOp::Sha512h,
            "sha512h2" => CryptoOp::Sha512h2,
            "sha512su1" => CryptoOp::Sha512su1,
            "sha512su0" => CryptoOp::Sha512su0,
            "rax1" => CryptoOp::Rax1,
            "eor3" => CryptoOp::Eor3,
            "bcax" => CryptoOp::Bcax,
            _ => return None,
        })
    }
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum Alu3Op {
    Madd,
    Msub,
    /// 64 = ra + 32 x 32 signed
    Smaddl,
    /// 64 = ra + 32 x 32 unsigned
    Umaddl,
    /// 64 = ra - 32 x 32 signed
    Smsubl,
    /// 64 = ra - 32 x 32 unsigned
    Umsubl,
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum BitOp {
    Rbit,
    Rev16,
    Rev32,
    Rev,
    Clz,
    Cls,
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum ShiftOp {
    Lsl = 0,
    Lsr = 1,
    Asr = 2,
    Ror = 3,
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum ExtOp {
    Uxtb = 0,
    Uxth = 1,
    Uxtw = 2,
    Uxtx = 3,
    Sxtb = 4,
    Sxth = 5,
    Sxtw = 6,
    Sxtx = 7,
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum CselOp {
    Csel,
    Csinc,
    Csinv,
    Csneg,
}

#[derive(Copy, Clone, PartialEq, Eq, Debug, Hash)]
#[repr(u8)]
pub enum Cond {
    Eq = 0,
    Ne = 1,
    Hs = 2,
    Lo = 3,
    Mi = 4,
    Pl = 5,
    Vs = 6,
    Vc = 7,
    Hi = 8,
    Ls = 9,
    Ge = 10,
    Lt = 11,
    Gt = 12,
    Le = 13,
    Al = 14,
}

impl Cond {
    #[inline]
    pub fn invert(self) -> Cond {
        use Cond::*;
        match self {
            Eq => Ne,
            Ne => Eq,
            Hs => Lo,
            Lo => Hs,
            Mi => Pl,
            Pl => Mi,
            Vs => Vc,
            Vc => Vs,
            Hi => Ls,
            Ls => Hi,
            Ge => Lt,
            Lt => Ge,
            Gt => Le,
            Le => Gt,
            Al => Al,
        }
    }
    pub fn name(self) -> &'static str {
        use Cond::*;
        match self {
            Eq => "eq",
            Ne => "ne",
            Hs => "hs",
            Lo => "lo",
            Mi => "mi",
            Pl => "pl",
            Vs => "vs",
            Vc => "vc",
            Hi => "hi",
            Ls => "ls",
            Ge => "ge",
            Lt => "lt",
            Gt => "gt",
            Le => "le",
            Al => "al",
        }
    }
}

/// Load kinds (destination width / extension).
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum LoadOp {
    /// ldrb (zero-extends)
    U8,
    /// ldrsb into W
    S8W,
    /// ldrsb into X
    S8X,
    U16,
    S16W,
    S16X,
    /// ldr w (zero-extends)
    U32,
    /// ldrsw
    S32,
    X64,
    F16,
    F32,
    F64,
    /// ldr q (128-bit vector)
    Q128,
}

impl LoadOp {
    /// log2 of the access size.
    pub fn log2(self) -> u32 {
        match self {
            LoadOp::U8 | LoadOp::S8W | LoadOp::S8X => 0,
            LoadOp::F16 | LoadOp::U16 | LoadOp::S16W | LoadOp::S16X => 1,
            LoadOp::U32 | LoadOp::S32 | LoadOp::F32 => 2,
            LoadOp::X64 | LoadOp::F64 => 3,
            LoadOp::Q128 => 4,
        }
    }
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum StoreOp {
    B8,
    H16,
    W32,
    X64,
    F16,
    F32,
    F64,
    /// str q (128-bit vector)
    Q128,
}

impl StoreOp {
    pub fn log2(self) -> u32 {
        match self {
            StoreOp::B8 => 0,
            StoreOp::H16 | StoreOp::F16 => 1,
            StoreOp::W32 | StoreOp::F32 => 2,
            StoreOp::X64 | StoreOp::F64 => 3,
            StoreOp::Q128 => 4,
        }
    }
}

/// Addressing modes.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum AMode {
    /// `[rn, #off]` (scaled, unscaled or materialized offset).
    RegOff { rn: Reg, off: i64 },
    /// `[rn, rm{, lsl #log2(size)}]`
    RegReg { rn: Reg, rm: Reg, scaled: bool },
    /// `[rn, wm, uxtw|sxtw {#log2(size)}]`
    RegExt { rn: Reg, rm: Reg, signed: bool, scaled: bool },
    /// Mach-O data access with the low 12 address bits in the memory operand.
    Symbol { data: forge_ir::DataId, off: i64 },
    /// IR stack slot + offset (SP-relative once the frame is laid out).
    Slot { slot: u32, off: i64 },
    /// Outgoing argument area: `[sp, #off]`.
    OutArg { off: i64 },
    /// Incoming stack argument: offset from the caller's SP at the call.
    InArg { off: i64 },
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum FpuOp1 {
    Abs,
    Neg,
    Sqrt,
    /// frintn (nearest, ties even)
    RintN,
    /// frintp (ceil)
    RintP,
    /// frintm (floor)
    RintM,
    /// frintz (trunc)
    RintZ,
    /// frinta (nearest, ties away)
    RintA,
    /// fcvt between single and double precision, or half to single when
    /// `sz == FSize::H` (`sz` is the source size).
    Cvt,
    /// fcvt to the selected destination size (`sz` is the source size),
    /// including half-precision conversions.
    CvtTo(FSize),
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum FpuOp2 {
    Mul,
    Div,
    Add,
    Sub,
    Max,
    Min,
    MaxNm,
    MinNm,
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum AtomicOp {
    Add,
    Clr,
    Eor,
    Set,
    Smax,
    Smin,
    Umax,
    Umin,
    Swp,
}

/// How the address of a thread-local variable is computed.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum TlsModel {
    /// Mach-O: call the variable's TLV descriptor.
    Tlv,
    /// ELF: TLS descriptor call (relaxed by the linker in executables).
    Desc,
    /// Windows: the module's TLS block from the TEB, plus the variable's
    /// offset in the `.tls` section.
    WinTeb,
}

/// Memory ordering suffix of LSE / CAS instructions.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct Ordering {
    pub acquire: bool,
    pub release: bool,
}

/// Conditional branch kinds.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum CondBrKind {
    Cond(Cond),
    Zero(Reg, Size),
    NotZero(Reg, Size),
    /// tbz (`set == false`) / tbnz (`set == true`)
    TestBit(Reg, u8, bool),
}

impl CondBrKind {
    pub fn invert(self) -> CondBrKind {
        match self {
            CondBrKind::Cond(c) => CondBrKind::Cond(c.invert()),
            CondBrKind::Zero(r, s) => CondBrKind::NotZero(r, s),
            CondBrKind::NotZero(r, s) => CondBrKind::Zero(r, s),
            CondBrKind::TestBit(r, b, s) => CondBrKind::TestBit(r, b, !s),
        }
    }
}

/// Register uses/defs/clobbers of a call or return (side table).
#[derive(Copy, Clone, PartialEq, Eq, Debug, Default)]
pub struct CallInfo {
    pub uses: PRegSet,
    pub defs: PRegSet,
    pub clobbers: PRegSet,
}

/// NEON three-register ops on full 128-bit vectors (`size` = log2 of the
/// lane bytes; float ops use 2 = `.4s`, 3 = `.2d`).
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum VecOp3 {
    Add,
    Sub,
    Uqsub,
    /// Unsigned rounding halving add, for 8-, 16- and 32-bit lanes.
    Urhadd,
    Uabd,
    Sabd,
    Mul,
    And,
    Orr,
    Eor,
    Bic,
    Orn,
    Smin,
    Smax,
    Umin,
    Umax,
    Cmeq,
    Cmgt,
    Cmge,
    Cmhi,
    Cmhs,
    /// (a & b) != 0
    Cmtst,
    Sshl,
    Ushl,
    Fadd,
    /// `faddp vd.T, vn.T, vm.T`: `[n0 + n1, .., m0 + m1, ..]`
    Faddp,
    /// `addp vd.T, vn.T, vm.T`: `[n0 + n1, .., m0 + m1, ..]` (all lane sizes)
    Addp,
    /// `umaxp`/`uminp`/`smaxp`/`sminp`: the pairwise maxima / minima, in the
    /// order of `addp` (8-, 16- and 32-bit lanes)
    Umaxp,
    Uminp,
    Smaxp,
    Sminp,
    Fsub,
    Fmul,
    Fdiv,
    Fminnm,
    Fmaxnm,
    Fcmeq,
    Fcmgt,
    Fcmge,
    Zip1,
    Zip2,
    Uzp1,
    Uzp2,
    Trn1,
    Trn2,
    /// `tbl vd.16b, {vn.16b}, vm.16b`
    Tbl,
    Sqdmulh,
    Sqrdmulh,
}

/// NEON two-register (misc) ops on full 128-bit vectors.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum VecOp2 {
    Abs,
    Neg,
    Clz,
    /// mvn / not (`.16b`)
    Not,
    /// cnt (`.16b`)
    Cnt,
    /// rbit (`.16b`)
    Rbit,
    Rev16,
    Rev32,
    Rev64,
    /// `uaddlp`: lanes `2k` and `2k + 1` (of `size`) zero-extended and
    /// added, as one lane of twice the width.
    Uaddlp,
    /// `saddlp`: the same with sign extension.
    Saddlp,
    /// `xtn`: the low half of every lane (lanes of `size` out, in the low
    /// 64 bits of the result; the high 64 bits are zero).
    Xtn,
    Cmeq0,
    Cmgt0,
    Cmge0,
    Cmlt0,
    Cmle0,
    Fneg,
    Fabs,
    Fsqrt,
    Frintn,
    Frintm,
    Frintp,
    Frintz,
    Frinta,
    Scvtf,
    Ucvtf,
    Fcvtzs,
    Fcvtzu,
    Fcmeq0,
    Fcmgt0,
    Fcmge0,
    Fcmlt0,
    Fcmle0,
}

/// NEON ops that add to an accumulator of wider lanes than the ones they
/// read ([`MInst::VecAccum`]).
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum VecAccOp {
    /// `umlal`: the product of the lanes, zero-extended to twice the width.
    Umlal,
    /// `smlal`: the same with sign extension.
    Smlal,
    /// `umlsl` / `smlsl`: subtract the widening product.
    Umlsl,
    Smlsl,
    /// `uadalp`: lanes `2k` and `2k + 1` of `rn`, zero-extended and added.
    Uadalp,
    /// `sadalp`: the same with sign extension.
    Sadalp,
    /// `udot` by ones: bytes `4k .. 4k + 4` of `rn`, zero-extended and
    /// added, onto 32-bit lanes. `rm` holds the bytes 1.
    Udot,
    /// `sdot` by ones: the same with sign extension.
    Sdot,
}

impl VecAccOp {
    pub fn signed(self) -> bool {
        matches!(self, VecAccOp::Smlal | VecAccOp::Smlsl | VecAccOp::Sadalp | VecAccOp::Sdot)
    }
}

/// NEON dot product (`FEAT_DotProd` / `FEAT_I8MM`) and 8-bit integer matrix
/// multiply-accumulate (`FEAT_I8MM`) ops ([`MInst::VecDotMmla`]).
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum DotMmlaOp {
    Sdot2s,
    Sdot4s,
    Udot2s,
    Udot4s,
    Usdot2s,
    Usdot4s,
    Smmla,
    Ummla,
    Usmmla,
}

impl DotMmlaOp {
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "sdot_2s" => Self::Sdot2s,
            "sdot_4s" => Self::Sdot4s,
            "udot_2s" => Self::Udot2s,
            "udot_4s" => Self::Udot4s,
            "usdot_2s" => Self::Usdot2s,
            "usdot_4s" => Self::Usdot4s,
            "smmla" => Self::Smmla,
            "ummla" => Self::Ummla,
            "usmmla" => Self::Usmmla,
            _ => return None,
        })
    }

    /// True for 64-bit `.2s, .8b, .8b` forms that read only the low 64 bits
    /// of their vector operands.
    pub fn is_64bit(self) -> bool {
        matches!(self, Self::Sdot2s | Self::Udot2s | Self::Usdot2s)
    }

    /// Base 32-bit AArch64 encoding with Rd, Rn, Rm fields zeroed.
    pub fn base_encoding(self) -> u32 {
        match self {
            Self::Sdot2s => 0x0E80_9400,
            Self::Sdot4s => 0x4E80_9400,
            Self::Udot2s => 0x2E80_9400,
            Self::Udot4s => 0x6E80_9400,
            Self::Usdot2s => 0x0E80_9C00,
            Self::Usdot4s => 0x4E80_9C00,
            Self::Smmla => 0x4E80_A400,
            Self::Ummla => 0x6E80_A400,
            Self::Usmmla => 0x4E80_AC00,
        }
    }
}

/// Horizontal ops: the scalar result lands in the low lane of `rd` (upper
/// bits cleared).
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum VecRedOp {
    Addv,
    Sminv,
    Smaxv,
    Uminv,
    Umaxv,
    /// `.4s` only
    Fminnmv,
    Fmaxnmv,
    /// `addp d, v.2d`
    Addp,
    /// `faddp s, v.2s` (size 2) / `faddp d, v.2d` (size 3)
    Faddp,
    Fminnmp,
    Fmaxnmp,
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum VecShiftOp {
    Shl,
    Ushr,
    Sshr,
    /// Round and narrow into the low 64 bits, clearing the high half.
    /// `size` denotes the narrow lane size.
    Rshrn,
}

/// An operand of [`MInst::MemInline`]: a register (an address, or the
/// value a fill stores), or the address of an IR stack slot + offset.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum Place {
    Reg(Reg),
    Slot { slot: u32, off: i32 },
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum MemKind {
    Copy,
    Move,
    Set,
}

/// Whether `word`, with its register fields zero, is a load or store of
/// multiple structures with no offset that [`MInst::VecLdSt`] can stand
/// for: `ld1`/`st1` of 2..4 registers or `ld2`..`ld4`/`st2`..`st4`, and not
/// a reserved `.1d` arrangement of the last.
pub fn ldst_valid(word: u32) -> bool {
    let opcode = (word >> 12) & 0xF;
    let one_d = word & (1 << 30) == 0 && (word >> 10) & 3 == 3;
    word & 0xBFBF_03FF == 0x0C00_0000 && matches!(opcode, 0b0000 | 0b0010 | 0b0100 | 0b0110 | 0b1000 | 0b1010) && !(one_d && opcode & 0b0011 == 0)
}

/// Whether the AdvSIMD instruction `enc` reads only the low 64 bits of
/// each vector source: "three same" or "two-register miscellaneous" with
/// Q=0, except the narrowing forms (`xtn`, `sqxtn`, `uqxtn`, `sqxtun`,
/// `fcvtn`, `fcvtxn`), which read a whole 128-bit source.
pub fn raw_reads_low64(enc: u32) -> bool {
    let three_same = enc & 0xDF20_0400 == 0x0E20_0400;
    let two_misc = enc & 0xDF3E_0C00 == 0x0E20_0800 && !matches!((enc >> 12) & 0x1F, 0b10010 | 0b10100 | 0b10110);
    three_same || two_misc
}

/// Number of registers [`MInst::VecLdSt`] loads or stores.
pub fn ldst_regs(word: u32) -> u8 {
    match (word >> 12) & 0xF {
        0b0000 | 0b0010 => 4,
        0b0100 | 0b0110 => 3,
        _ => 2,
    }
}

/// Whether [`MInst::VecLdSt`] loads (else it stores).
pub fn ldst_is_load(word: u32) -> bool {
    word & (1 << 22) != 0
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum MInst {
    AluRRR { op: AluOp, sz: Size, rd: Reg, rn: Reg, rm: Reg },
    AluRRRShift { op: AluOp, sz: Size, rd: Reg, rn: Reg, rm: Reg, shift: ShiftOp, amt: u8 },
    AluRRRExt { op: AluOp, sz: Size, rd: Reg, rn: Reg, rm: Reg, ext: ExtOp, amt: u8 },
    AluRRImm12 { op: AluOp, sz: Size, rd: Reg, rn: Reg, imm: u16, lsl12: bool },
    /// Logical immediate; `bits` is the 13-bit N:immr:imms field.
    AluRRImmLogic { op: AluOp, sz: Size, rd: Reg, rn: Reg, bits: u16 },
    AluRRRR { op: Alu3Op, sz: Size, rd: Reg, rn: Reg, rm: Reg, ra: Reg },
    BitRR { op: BitOp, sz: Size, rd: Reg, rn: Reg },
    /// sbfm (`signed`) / ubfm
    Bfm { signed: bool, sz: Size, rd: Reg, rn: Reg, immr: u8, imms: u8 },
    /// bfm (bfi / bfxil): inserts bits from `src` into `base` in `rd`
    /// (destructive on `rd`, wants to reuse `base`).
    BfmInsert { sz: Size, rd: Reg, base: Reg, src: Reg, immr: u8, imms: u8 },
    Extr { sz: Size, rd: Reg, rn: Reg, rm: Reg, lsb: u8 },
    /// Materialize an integer constant (movz/movn/movk/orr sequence).
    LoadConst { sz: Size, rd: Reg, value: u64 },
    /// 64-bit register copy.
    Mov { rd: Reg, rm: Reg },
    CSel { op: CselOp, sz: Size, cond: Cond, rd: Reg, rn: Reg, rm: Reg },
    /// ccmp rn, rm, #nzcv, cond
    CCmp { sz: Size, rn: Reg, rm: Reg, nzcv: u8, cond: Cond },
    /// ccmp / ccmn rn, #imm5, #nzcv, cond (`neg`: `ccmn`)
    CCmpImm { sz: Size, rn: Reg, imm: u8, nzcv: u8, cond: Cond, neg: bool },
    Load { op: LoadOp, rd: Reg, mem: AMode },
    Store { op: StoreOp, rt: Reg, mem: AMode },
    /// ldp (ldpsw for S32): rd1 = [mem], rd2 = [mem + size]
    /// (two loads if the offset does not fit).
    LoadPair { op: LoadOp, rd1: Reg, rd2: Reg, mem: AMode },
    /// stp: [mem] = rt1, [mem + size] = rt2.
    StorePair { op: StoreOp, rt1: Reg, rt2: Reg, mem: AMode },

    FpuRR { op: FpuOp1, sz: FSize, rd: Reg, rn: Reg },
    FpuRRR { op: FpuOp2, sz: FSize, rd: Reg, rn: Reg, rm: Reg },
    FpuCmp { sz: FSize, rn: Reg, rm: Reg },
    /// fccmp rn, rm, #nzcv, cond
    FpuCCmp { sz: FSize, rn: Reg, rm: Reg, nzcv: u8, cond: Cond },
    FpuCsel { sz: FSize, cond: Cond, rd: Reg, rn: Reg, rm: Reg },
    /// 64-bit FP register copy.
    FMov { rd: Reg, rn: Reg },
    /// 128-bit vector register copy (`mov vd.16b, vn.16b`).
    VMov { rd: Reg, rn: Reg },
    /// rd (vector) = `lo` | `hi` << 64: `fmov d, x_lo; mov v.d[1], x_hi`
    /// (`lo`/`hi` are GPRs, so `rd` never shares a register with them).
    VecFromHalves { rd: Reg, lo: Reg, hi: Reg },
    /// rd (GPR) = high 64 bits of vector rn (`mov x, v.d[1]`).
    VecGetHi { rd: Reg, rn: Reg },
    FpuLoadConst { sz: FSize, rd: Reg, bits: u64 },
    /// fmov h/s <- w, or d <- x
    MovToFpu { sz: FSize, rd: Reg, rn: Reg },
    /// fmov w <- h/s, or x <- d
    MovFromFpu { sz: FSize, rd: Reg, rn: Reg },
    /// scvtf / ucvtf
    IntToFpu { signed: bool, isz: Size, fsz: FSize, rd: Reg, rn: Reg },
    /// fcvtzs / fcvtzu
    FpuToInt { signed: bool, isz: Size, fsz: FSize, rd: Reg, rn: Reg },
    /// rd (early def) = copysign(rn, rm)
    FCopysign { sz: FSize, rd: Reg, rn: Reg, rm: Reg },
    /// cnt v.8b
    VecCnt { rd: Reg, rn: Reg },
    /// addv b, v.8b
    VecAddv { rd: Reg, rn: Reg },

    // ---- NEON (128-bit `v128` values; `size` = log2 lane bytes) ----
    VecRRR { op: VecOp3, size: u8, rd: Reg, rn: Reg, rm: Reg },
    VecRR { op: VecOp2, size: u8, rd: Reg, rn: Reg },
    /// Horizontal reduction; `rd` holds a scalar (Float class).
    VecReduce { op: VecRedOp, size: u8, rd: Reg, rn: Reg },
    VecShiftImm { op: VecShiftOp, size: u8, rd: Reg, rn: Reg, amt: u8 },
    /// `usra` / `ssra`: `rd = acc + (rn >> amt)`, with same-width lanes.
    VecShiftAccum { signed: bool, size: u8, rd: Reg, acc: Reg, rn: Reg, amt: u8 },
    /// ORR/BIC with a vector modified immediate; reads the old destination.
    VecLogicImm { bic: bool, cmode: u8, imm: u8, rd: Reg, rn: Reg },
    /// ext vd.16b, vn.16b, vm.16b, #imm
    VecExt { rd: Reg, rn: Reg, rm: Reg, imm: u8 },
    /// dup vd.T, wn/xn
    VecDupGpr { size: u8, rd: Reg, rn: Reg },
    /// dup vd.T, vn.T[lane] (`scalar`: dup s/d/h/b, vn.T[lane], i.e. a
    /// scalar `mov`)
    VecDupElem { size: u8, rd: Reg, rn: Reg, lane: u8, scalar: bool },
    /// fmul vd.T, vn.T, vm.T[lane] (`scalar`: fmul s/d, s/d, vm.s/d[lane])
    VecFmulElem { size: u8, rd: Reg, rn: Reg, rm: Reg, lane: u8, scalar: bool },
    /// mul vd.4s, vn.4s, vm.s[lane]
    VecMulElem { rd: Reg, rn: Reg, rm: Reg, lane: u8 },
    /// umov wd/xd, vn.T[lane] (zero-extends)
    VecUmov { size: u8, rd: Reg, rn: Reg, lane: u8 },
    /// rd = rn with lane `lane` = GPR rm (`mov rd, rn` first if they differ).
    VecInsGpr { size: u8, rd: Reg, rn: Reg, rm: Reg, lane: u8 },
    /// rd = rn with lane `dst` = lane `src` of vector rm.
    VecInsElem { size: u8, rd: Reg, rn: Reg, rm: Reg, dst: u8, src: u8 },
    /// rd = (mask & a) | (!mask & b): bsl / bit / bif depending on which
    /// operand shares rd's register. `hint` (0 = mask, 1 = a, 2 = b) is the
    /// operand rd prefers (visited second, see `INST_REUSE_HINT`).
    VecBsl { rd: Reg, mask: Reg, a: Reg, b: Reg, hint: u8 },
    /// rd = acc + rn * rm (`sub`: acc - rn * rm), lanes of 8-32 bits:
    /// mla/mls when rd shares acc's register, else mov+mla or mul+add/sub.
    VecMla { sub: bool, size: u8, rd: Reg, acc: Reg, rn: Reg, rm: Reg },
    /// rd = rn * rm, the lanes of `size` in the low halves (`hi`: the high
    /// halves) extended to twice their width: umull/smull, umull2/smull2.
    VecMull { signed: bool, size: u8, hi: bool, rd: Reg, rn: Reg, rm: Reg },
    /// rd = acc + what `op` makes of the `size` lanes of rn (and rm), in
    /// lanes wider than those. One instruction when rd shares acc's
    /// register, a `mov` first when it shares none, and the sum computed
    /// apart and added when it shares rn's or rm's. `hi`: `umlal2`/`smlal2`.
    VecAccum { op: VecAccOp, size: u8, hi: bool, rd: Reg, acc: Reg, rn: Reg, rm: Reg },
    /// rd = op(acc, rn, rm) for NEON dot product (sdot/udot/usdot) and 8-bit
    /// matrix multiply-accumulate (smmla/ummla/usmmla). One instruction when
    /// rd shares acc's register (`INST_REUSE_HINT`), mov+op when rd shares
    /// none, or x16/x17-assisted save/restore of acc when rd aliases rn or rm.
    VecDotMmla { op: DotMmlaOp, rd: Reg, acc: Reg, rn: Reg, rm: Reg },
    /// Register-only NEON operation with an optional two-address accumulator.
    /// The register fields in `enc` are zero. The accumulator is a reuse
    /// hint, not an early-def constraint; emission handles an aliasing result.
    Neon { enc: u32, rd: Reg, rn: Reg, rm: Option<Reg>, acc: Option<Reg> },
    /// One instruction given by its encoding (register fields zero) with up
    /// to four registers put into fields at `shifts`: `regs[..ndef]` are
    /// written (early defs), `regs[ndef..n]` read. Stands for an instruction
    /// of inline assembly; flags and memory count as clobbered. `tied` (1:
    /// general, 2: vector register) says the instruction also reads its
    /// first result register, which must start as `regs[n]`.
    Raw { enc: u32, regs: [Reg; 4], shifts: [u8; 4], n: u8, ndef: u8, tied: u8 },
    /// A load or store of 1..4 vectors in consecutive registers (`ld1`..`ld4`,
    /// `st1`..`st4`, multiple structures, no offset) at the address in `rn`.
    /// `word` is the encoding with its register fields zero. The vectors are
    /// in the fixed registers `v<first>`.. (see [`ldst_regs`]): a load
    /// defines them and a store reads them, with moves to or from the
    /// values' own registers around it.
    VecLdSt { word: u32, rn: Reg, first: u8 },
    /// Crypto instruction on vector registers. Destructive ops compute
    /// `rd = op(acc, rn, rm)` with `rd` (an early def) first set to `acc`;
    /// the others ignore `acc`, except `eor3`/`bcax` whose third source it
    /// is. Two-operand forms repeat `rn` as `rm`.
    VecCrypto { op: CryptoOp, rd: Reg, acc: Reg, rn: Reg, rm: Reg },
    /// rd = rn ^ rm (`eor`, 128 bits), rn being the product of the
    /// `pmull`/`pmull2` just before: Apple cores run the two as one when the
    /// `eor` follows its multiplication and overwrites the product, so rd
    /// prefers rn's register (`INST_REUSE_HINT`).
    VecEorMul { rd: Reg, rn: Reg, rm: Reg },
    /// rd (early def) = tbl {a}, ia; tbx {b}, ib (two-source byte shuffle).
    VecTbl2 { rd: Reg, a: Reg, b: Reg, ia: Reg, ib: Reg },
    /// 128-bit constant (movi/mvni/fmov, GPR + dup, or literal pool).
    VecLoadConst { rd: Reg, bits: [u64; 2] },
    /// ld1r {vd.T}, [rn]
    VecLd1r { size: u8, rd: Reg, rn: Reg },
    /// Float scalar rd = lane 0 of vector rn (`fmov`, free when allocated
    /// to the same register). A move for the allocator's hints, but not a
    /// full copy for emission-time copy tracking.
    VecLane0 { rd: Reg, rn: Reg },

    /// Atomic read-modify-write: rt = old value of [rn]; [rn] = op([rn], rs).
    /// One LSE instruction when `lse`; otherwise an exclusive load/store
    /// loop (ARMv8.0), in which `rt` is an early def.
    AtomicRmw { op: AtomicOp, size: u8, ord: Ordering, rs: Reg, rt: Reg, rn: Reg, lse: bool },
    /// rd = old value. With `lse`: `mov x16, rexp; cas x16, rnew, [rn]; mov
    /// rd, x16`; otherwise an exclusive load/store loop (`rd` early def).
    AtomicCas { size: u8, ord: Ordering, rd: Reg, rexp: Reg, rnew: Reg, rn: Reg, lse: bool },
    /// rd (early def) = old value; [rn] = !(old & rv), via a CAS loop
    /// (`lse`) or an exclusive load/store loop.
    AtomicNand { size: u8, ord: Ordering, rd: Reg, rn: Reg, rv: Reg, lse: bool },
    /// ldar
    LoadAcquire { size: u8, rt: Reg, rn: Reg },
    /// stlr
    StoreRelease { size: u8, rt: Reg, rn: Reg },
    /// dmb ish (`ld == false`) / dmb ishld
    Fence { ld: bool },
    /// Prevent memory-access pairing/reordering without a CPU fence.
    CompilerBarrier,

    SymbolAddr { rd: Reg, target: RelocTarget, offset: i64, got: bool },
    /// x0 = address of the thread-local `target`, computed using `model`
    /// (Mach-O TLV, ELF TLS descriptor, or Windows TEB).
    TlsAddr { target: RelocTarget, info: u32, model: TlsModel },
    /// rd = sp + offset of IR stack slot + off
    StackAddr { rd: Reg, slot: u32, off: i64 },

    Call { target: RelocTarget, info: u32 },
    CallInd { rn: Reg, info: u32 },
    Ret { info: u32 },
    /// Epilogue, then `b target`: a call in tail position. `info.uses` are
    /// the argument registers.
    TailCall { target: RelocTarget, info: u32 },
    /// Epilogue, then `br rn`: an indirect call in tail position. `info.uses`
    /// are the argument registers.
    TailCallInd { rn: Reg, info: u32 },

    Jump { target: u32 },
    /// Ends a block right after its call: the call returns to `normal`
    /// (a block holding the result moves) or unwinds to the landing pad
    /// `pad`. Emitted as a jump to `normal`; records the call site.
    /// `noreturn`: the call never returns (the normal edge is dead).
    Invoke { normal: u32, pad: u32, catch: bool, noreturn: bool },
    CondBr { kind: CondBrKind, taken: u32, not_taken: u32 },
    /// Three-way branch on unsigned compare flags: `eq` if equal, `lt` if
    /// lower (`lo`), `gt` if higher (`hi`).
    CmpBr3 { eq: u32, lt: u32, gt: u32 },
    /// Indirect jump through an inline table; `idx` must be in range and
    /// zero-extended to 64 bits. Targets are `jt_targets[start..start+len]`.
    JumpTable { idx: Reg, sz: Size, start: u32, len: u32 },
    /// `after_noreturn`: the instruction before it is a call that never
    /// returns; no code is emitted when that call is what precedes it.
    Trap { code: u16, after_noreturn: bool },

    /// Inline memcpy/memmove/memset of `len` constant bytes. For `Set`, `src`
    /// holds the byte value.
    MemInline { kind: MemKind, dst: Place, src: Place, len: u32 },
}

const _: () = assert!(std::mem::size_of::<MInst>() <= 32);

impl MInst {
    /// Calls `f` for each register operand, in a fixed order, skipping
    /// physical registers the allocator does not manage. For moves the
    /// destination comes first.
    #[inline]
    pub fn visit_operands(&mut self, infos: &[CallInfo], f: &mut impl FnMut(&mut Reg, OperandKind)) {
        use OperandKind::*;
        #[inline(always)]
        fn amode_mut(m: &mut AMode, v: &mut impl FnMut(&mut Reg, OperandKind)) {
            match m {
                AMode::RegOff { rn, .. } => v(rn, Use),
                AMode::RegReg { rn, rm, .. } | AMode::RegExt { rn, rm, .. } => {
                    v(rn, Use);
                    v(rm, Use)
                }
                AMode::Slot { .. } | AMode::OutArg { .. } | AMode::InArg { .. } | AMode::Symbol { .. } => {}
            }
        }
        let mut v = |r: &mut Reg, k: OperandKind| {
            if r.is_virtual() || is_ra_preg(r.to_preg()) {
                f(r, k)
            }
        };
        let amode = amode_mut;
        match self {
            MInst::AluRRR { rd, rn, rm, .. }
            | MInst::AluRRRShift { rd, rn, rm, .. }
            | MInst::AluRRRExt { rd, rn, rm, .. }
            | MInst::Extr { rd, rn, rm, .. }
            | MInst::CSel { rd, rn, rm, .. }
            | MInst::FpuRRR { rd, rn, rm, .. }
            | MInst::FpuCsel { rd, rn, rm, .. } => {
                v(rd, Def);
                v(rn, Use);
                v(rm, Use)
            }
            MInst::AluRRImm12 { rd, rn, .. }
            | MInst::AluRRImmLogic { rd, rn, .. }
            | MInst::BitRR { rd, rn, .. }
            | MInst::Bfm { rd, rn, .. }
            | MInst::FpuRR { rd, rn, .. }
            | MInst::MovToFpu { rd, rn, .. }
            | MInst::MovFromFpu { rd, rn, .. }
            | MInst::IntToFpu { rd, rn, .. }
            | MInst::FpuToInt { rd, rn, .. }
            | MInst::VecCnt { rd, rn }
            | MInst::VecAddv { rd, rn }
            | MInst::VecRR { rd, rn, .. }
            | MInst::VecReduce { rd, rn, .. }
            | MInst::VecShiftImm { rd, rn, .. }
            | MInst::VecLogicImm { rd, rn, .. }
            | MInst::VecDupGpr { rd, rn, .. }
            | MInst::VecDupElem { rd, rn, .. }
            | MInst::VecUmov { rd, rn, .. }
            | MInst::VecLd1r { rd, rn, .. }
            | MInst::VecLane0 { rd, rn } => {
                v(rd, Def);
                v(rn, Use)
            }
            MInst::VecRRR { rd, rn, rm, .. } | MInst::VecExt { rd, rn, rm, .. } | MInst::VecFmulElem { rd, rn, rm, .. } | MInst::VecMulElem { rd, rn, rm, .. } => {
                v(rd, Def);
                v(rn, Use);
                v(rm, Use)
            }
            // Destructive on rd: the operand rd should reuse comes second.
            MInst::VecInsGpr { rd, rn, rm, .. } | MInst::VecInsElem { rd, rn, rm, .. } | MInst::BfmInsert { rd, base: rn, src: rm, .. } => {
                v(rd, Def);
                v(rn, Use);
                v(rm, Use)
            }
            MInst::VecBsl { rd, mask, a, b, hint } => {
                v(rd, Def);
                match *hint {
                    1 => {
                        v(a, Use);
                        v(mask, Use);
                        v(b, Use)
                    }
                    2 => {
                        v(b, Use);
                        v(mask, Use);
                        v(a, Use)
                    }
                    _ => {
                        v(mask, Use);
                        v(a, Use);
                        v(b, Use)
                    }
                }
            }
            MInst::VecMla { rd, acc, rn, rm, .. }
            | MInst::VecAccum { rd, acc, rn, rm, .. }
            | MInst::VecDotMmla { rd, acc, rn, rm, .. } => {
                v(rd, Def);
                v(acc, Use);
                v(rn, Use);
                v(rm, Use)
            }
            MInst::VecShiftAccum { rd, acc, rn, .. } => {
                v(rd, Def);
                v(acc, Use);
                v(rn, Use)
            }
            MInst::VecMull { rd, rn, rm, .. } => {
                v(rd, Def);
                v(rn, Use);
                v(rm, Use)
            }
            MInst::Neon { rd, rn, rm, acc, .. } => {
                v(rd, Def);
                if let Some(acc) = acc { v(acc, Use); }
                v(rn, Use);
                if let Some(rm) = rm { v(rm, Use); }
            }
            MInst::Raw { regs, n, ndef, tied, .. } => {
                let (n, ndef) = (*n as usize + usize::from(*tied != 0), *ndef as usize);
                for (i, r) in regs.iter_mut().enumerate().take(n) {
                    v(r, if i < ndef { EarlyDef } else { Use });
                }
            }
            MInst::VecLdSt { word, rn, first } => {
                let kind = if ldst_is_load(*word) { Def } else { Use };
                for k in 0..ldst_regs(*word) {
                    v(&mut Reg::preg(crate::regs::v(*first + k)), kind);
                }
                v(rn, Use)
            }
            MInst::VecCrypto { op, rd, acc, rn, rm } => {
                v(rd, if op.destructive() { EarlyDef } else { Def });
                v(acc, Use);
                v(rn, Use);
                v(rm, Use)
            }
            MInst::VecEorMul { rd, rn, rm } => {
                v(rd, Def);
                v(rn, Use);
                v(rm, Use)
            }
            MInst::VecTbl2 { rd, a, b, ia, ib } => {
                v(rd, EarlyDef);
                v(a, Use);
                v(b, Use);
                v(ia, Use);
                v(ib, Use)
            }
            MInst::VecLoadConst { rd, .. } => v(rd, Def),
            MInst::Mov { rd, rm } => {
                v(rd, Def);
                v(rm, Use)
            }
            MInst::FMov { rd, rn } | MInst::VMov { rd, rn } | MInst::VecGetHi { rd, rn } => {
                v(rd, Def);
                v(rn, Use)
            }
            MInst::VecFromHalves { rd, lo, hi } => {
                v(rd, Def);
                v(lo, Use);
                v(hi, Use)
            }
            MInst::AluRRRR { rd, rn, rm, ra, .. } => {
                v(rd, Def);
                v(rn, Use);
                v(rm, Use);
                v(ra, Use)
            }
            MInst::LoadConst { rd, .. } | MInst::FpuLoadConst { rd, .. } => v(rd, Def),
            MInst::CCmp { rn, rm, .. } | MInst::FpuCmp { rn, rm, .. } | MInst::FpuCCmp { rn, rm, .. } => {
                v(rn, Use);
                v(rm, Use)
            }
            MInst::CCmpImm { rn, .. } => v(rn, Use),
            MInst::Load { rd, mem, .. } => {
                v(rd, Def);
                amode(mem, &mut v)
            }
            MInst::Store { rt, mem, .. } => {
                v(rt, Use);
                amode(mem, &mut v)
            }
            MInst::LoadPair { rd1, rd2, mem, .. } => {
                v(rd1, Def);
                v(rd2, Def);
                amode(mem, &mut v)
            }
            MInst::StorePair { rt1, rt2, mem, .. } => {
                v(rt1, Use);
                v(rt2, Use);
                amode(mem, &mut v)
            }
            MInst::FCopysign { rd, rn, rm, .. } => {
                v(rd, EarlyDef);
                v(rn, Use);
                v(rm, Use)
            }
            MInst::AtomicRmw { rs, rt, rn, lse, .. } => {
                v(rt, if *lse { Def } else { EarlyDef });
                v(rs, Use);
                v(rn, Use)
            }
            MInst::AtomicCas { rd, rexp, rnew, rn, lse, .. } => {
                v(rd, if *lse { Def } else { EarlyDef });
                v(rexp, Use);
                v(rnew, Use);
                v(rn, Use)
            }
            MInst::AtomicNand { rd, rn, rv, .. } => {
                v(rd, EarlyDef);
                v(rn, Use);
                v(rv, Use)
            }
            MInst::LoadAcquire { rt, rn, .. } => {
                v(rt, Def);
                v(rn, Use)
            }
            MInst::StoreRelease { rt, rn, .. } => {
                v(rt, Use);
                v(rn, Use)
            }
            MInst::Fence { .. } | MInst::CompilerBarrier | MInst::Jump { .. } | MInst::Invoke { .. } | MInst::Trap { .. } | MInst::CmpBr3 { .. } => {}
            MInst::SymbolAddr { rd, .. } | MInst::StackAddr { rd, .. } => v(rd, Def),
            MInst::TlsAddr { info, .. } | MInst::Call { info, .. } | MInst::Ret { info } | MInst::TailCall { info, .. } => {
                let ci = infos[*info as usize];
                for p in ci.uses.iter() {
                    v(&mut Reg::preg(p), Use)
                }
                for p in ci.defs.iter() {
                    v(&mut Reg::preg(p), Def)
                }
            }
            MInst::CallInd { rn, info } | MInst::TailCallInd { rn, info } => {
                v(rn, Use);
                let ci = infos[*info as usize];
                for p in ci.uses.iter() {
                    v(&mut Reg::preg(p), Use)
                }
                for p in ci.defs.iter() {
                    v(&mut Reg::preg(p), Def)
                }
            }
            MInst::CondBr { kind, .. } => match kind {
                CondBrKind::Cond(_) => {}
                CondBrKind::Zero(r, _) | CondBrKind::NotZero(r, _) | CondBrKind::TestBit(r, _, _) => v(r, Use),
            },
            MInst::JumpTable { idx, .. } => v(idx, Use),
            MInst::MemInline { dst, src, .. } => {
                for p in [dst, src] {
                    if let Place::Reg(r) = p {
                        v(r, Use)
                    }
                }
            }
        }
    }

    /// Read-only version of [`Self::visit_operands`]: avoids copying the
    /// instruction when callers only inspect operands.
    #[inline]
    pub fn visit_operands_ref(&self, infos: &[CallInfo], mut f: impl FnMut(Reg, OperandKind)) {
        use OperandKind::*;
        #[inline(always)]
        fn amode_ref(m: AMode, v: &mut impl FnMut(Reg, OperandKind)) {
            match m {
                AMode::RegOff { rn, .. } => v(rn, Use),
                AMode::RegReg { rn, rm, .. } | AMode::RegExt { rn, rm, .. } => {
                    v(rn, Use);
                    v(rm, Use)
                }
                AMode::Slot { .. } | AMode::OutArg { .. } | AMode::InArg { .. } | AMode::Symbol { .. } => {}
            }
        }
        let mut v = |r: Reg, k: OperandKind| {
            if r.is_virtual() || is_ra_preg(r.to_preg()) {
                f(r, k)
            }
        };
        match *self {
            MInst::AluRRR { rd, rn, rm, .. }
            | MInst::AluRRRShift { rd, rn, rm, .. }
            | MInst::AluRRRExt { rd, rn, rm, .. }
            | MInst::Extr { rd, rn, rm, .. }
            | MInst::CSel { rd, rn, rm, .. }
            | MInst::FpuRRR { rd, rn, rm, .. }
            | MInst::FpuCsel { rd, rn, rm, .. } => {
                v(rd, Def);
                v(rn, Use);
                v(rm, Use)
            }
            MInst::AluRRImm12 { rd, rn, .. }
            | MInst::AluRRImmLogic { rd, rn, .. }
            | MInst::BitRR { rd, rn, .. }
            | MInst::Bfm { rd, rn, .. }
            | MInst::FpuRR { rd, rn, .. }
            | MInst::MovToFpu { rd, rn, .. }
            | MInst::MovFromFpu { rd, rn, .. }
            | MInst::IntToFpu { rd, rn, .. }
            | MInst::FpuToInt { rd, rn, .. }
            | MInst::VecCnt { rd, rn }
            | MInst::VecAddv { rd, rn }
            | MInst::VecRR { rd, rn, .. }
            | MInst::VecReduce { rd, rn, .. }
            | MInst::VecShiftImm { rd, rn, .. }
            | MInst::VecLogicImm { rd, rn, .. }
            | MInst::VecDupGpr { rd, rn, .. }
            | MInst::VecDupElem { rd, rn, .. }
            | MInst::VecUmov { rd, rn, .. }
            | MInst::VecLd1r { rd, rn, .. }
            | MInst::VecLane0 { rd, rn } => {
                v(rd, Def);
                v(rn, Use)
            }
            MInst::VecRRR { rd, rn, rm, .. }
            | MInst::VecExt { rd, rn, rm, .. }
            | MInst::VecFmulElem { rd, rn, rm, .. }
            | MInst::VecMulElem { rd, rn, rm, .. }
            | MInst::VecInsGpr { rd, rn, rm, .. }
            | MInst::VecInsElem { rd, rn, rm, .. }
            | MInst::BfmInsert { rd, base: rn, src: rm, .. } => {
                v(rd, Def);
                v(rn, Use);
                v(rm, Use)
            }
            MInst::VecBsl { rd, mask, a, b, hint } => {
                v(rd, Def);
                match hint {
                    1 => {
                        v(a, Use);
                        v(mask, Use);
                        v(b, Use)
                    }
                    2 => {
                        v(b, Use);
                        v(mask, Use);
                        v(a, Use)
                    }
                    _ => {
                        v(mask, Use);
                        v(a, Use);
                        v(b, Use)
                    }
                }
            }
            MInst::VecMla { rd, acc, rn, rm, .. }
            | MInst::VecAccum { rd, acc, rn, rm, .. }
            | MInst::VecDotMmla { rd, acc, rn, rm, .. } => {
                v(rd, Def);
                v(acc, Use);
                v(rn, Use);
                v(rm, Use)
            }
            MInst::VecShiftAccum { rd, acc, rn, .. } => {
                v(rd, Def);
                v(acc, Use);
                v(rn, Use)
            }
            MInst::VecMull { rd, rn, rm, .. } => {
                v(rd, Def);
                v(rn, Use);
                v(rm, Use)
            }
            MInst::Neon { rd, rn, rm, acc, .. } => {
                v(rd, Def);
                if let Some(acc) = acc { v(acc, Use); }
                v(rn, Use);
                if let Some(rm) = rm { v(rm, Use); }
            }
            MInst::Raw { regs, n, ndef, tied, .. } => {
                let (n, ndef) = (n as usize + usize::from(tied != 0), ndef as usize);
                for (i, &r) in regs.iter().enumerate().take(n) {
                    v(r, if i < ndef { EarlyDef } else { Use });
                }
            }
            MInst::VecLdSt { word, rn, first } => {
                let kind = if ldst_is_load(word) { Def } else { Use };
                for k in 0..ldst_regs(word) {
                    v(Reg::preg(crate::regs::v(first + k)), kind);
                }
                v(rn, Use)
            }
            MInst::VecCrypto { op, rd, acc, rn, rm } => {
                v(rd, if op.destructive() { EarlyDef } else { Def });
                v(acc, Use);
                v(rn, Use);
                v(rm, Use)
            }
            MInst::VecEorMul { rd, rn, rm } => {
                v(rd, Def);
                v(rn, Use);
                v(rm, Use)
            }
            MInst::VecTbl2 { rd, a, b, ia, ib } => {
                v(rd, EarlyDef);
                v(a, Use);
                v(b, Use);
                v(ia, Use);
                v(ib, Use)
            }
            MInst::VecLoadConst { rd, .. } | MInst::LoadConst { rd, .. } | MInst::FpuLoadConst { rd, .. } => v(rd, Def),
            MInst::Mov { rd, rm } => {
                v(rd, Def);
                v(rm, Use)
            }
            MInst::FMov { rd, rn } | MInst::VMov { rd, rn } | MInst::VecGetHi { rd, rn } => {
                v(rd, Def);
                v(rn, Use)
            }
            MInst::VecFromHalves { rd, lo, hi } => {
                v(rd, Def);
                v(lo, Use);
                v(hi, Use)
            }
            MInst::AluRRRR { rd, rn, rm, ra, .. } => {
                v(rd, Def);
                v(rn, Use);
                v(rm, Use);
                v(ra, Use)
            }
            MInst::CCmp { rn, rm, .. } | MInst::FpuCmp { rn, rm, .. } | MInst::FpuCCmp { rn, rm, .. } => {
                v(rn, Use);
                v(rm, Use)
            }
            MInst::CCmpImm { rn, .. } => v(rn, Use),
            MInst::Load { rd, mem, .. } => {
                v(rd, Def);
                amode_ref(mem, &mut v)
            }
            MInst::Store { rt, mem, .. } => {
                v(rt, Use);
                amode_ref(mem, &mut v)
            }
            MInst::LoadPair { rd1, rd2, mem, .. } => {
                v(rd1, Def);
                v(rd2, Def);
                amode_ref(mem, &mut v)
            }
            MInst::StorePair { rt1, rt2, mem, .. } => {
                v(rt1, Use);
                v(rt2, Use);
                amode_ref(mem, &mut v)
            }
            MInst::FCopysign { rd, rn, rm, .. } => {
                v(rd, EarlyDef);
                v(rn, Use);
                v(rm, Use)
            }
            MInst::AtomicRmw { rs, rt, rn, lse, .. } => {
                v(rt, if lse { Def } else { EarlyDef });
                v(rs, Use);
                v(rn, Use)
            }
            MInst::AtomicCas { rd, rexp, rnew, rn, lse, .. } => {
                v(rd, if lse { Def } else { EarlyDef });
                v(rexp, Use);
                v(rnew, Use);
                v(rn, Use)
            }
            MInst::AtomicNand { rd, rn, rv, .. } => {
                v(rd, EarlyDef);
                v(rn, Use);
                v(rv, Use)
            }
            MInst::LoadAcquire { rt, rn, .. } => {
                v(rt, Def);
                v(rn, Use)
            }
            MInst::StoreRelease { rt, rn, .. } => {
                v(rt, Use);
                v(rn, Use)
            }
            MInst::Fence { .. } | MInst::CompilerBarrier | MInst::Jump { .. } | MInst::Invoke { .. } | MInst::Trap { .. } | MInst::CmpBr3 { .. } => {}
            MInst::SymbolAddr { rd, .. } | MInst::StackAddr { rd, .. } => v(rd, Def),
            MInst::TlsAddr { info, .. } | MInst::Call { info, .. } | MInst::Ret { info } | MInst::TailCall { info, .. } => {
                let ci = infos[info as usize];
                for p in ci.uses.iter() {
                    v(Reg::preg(p), Use)
                }
                for p in ci.defs.iter() {
                    v(Reg::preg(p), Def)
                }
            }
            MInst::CallInd { rn, info } | MInst::TailCallInd { rn, info } => {
                v(rn, Use);
                let ci = infos[info as usize];
                for p in ci.uses.iter() {
                    v(Reg::preg(p), Use)
                }
                for p in ci.defs.iter() {
                    v(Reg::preg(p), Def)
                }
            }
            MInst::CondBr { kind, .. } => match kind {
                CondBrKind::Cond(_) => {}
                CondBrKind::Zero(r, _) | CondBrKind::NotZero(r, _) | CondBrKind::TestBit(r, _, _) => v(r, Use),
            },
            MInst::JumpTable { idx, .. } => v(idx, Use),
            MInst::MemInline { dst, src, .. } => {
                for p in [dst, src] {
                    if let Place::Reg(r) = p {
                        v(r, Use)
                    }
                }
            }
        }
    }

    pub fn is_move(&self) -> bool {
        matches!(self, MInst::Mov { .. } | MInst::FMov { .. } | MInst::VMov { .. } | MInst::VecLane0 { .. })
    }

    /// Destructive two-address instruction whose first operand (a def)
    /// should share the register of its second (a use).
    pub fn wants_reuse(&self) -> bool {
        matches!(
            self,
            MInst::BfmInsert { .. }
                | MInst::VecInsGpr { .. }
                | MInst::VecInsElem { .. }
                | MInst::VecBsl { .. }
                | MInst::VecMla { .. }
                | MInst::VecLogicImm { .. }
                | MInst::VecEorMul { .. }
                | MInst::VecAccum { .. }
                | MInst::VecShiftAccum { .. }
                | MInst::VecDotMmla { .. }
                | MInst::Neon { acc: Some(_), .. }
        )
    }

    pub fn clobbers(&self, infos: &[CallInfo]) -> Option<PRegSet> {
        match self {
            MInst::Call { info, .. } | MInst::CallInd { info, .. } | MInst::TlsAddr { info, .. } => {
                Some(infos[*info as usize].clobbers)
            }
            _ => None,
        }
    }

    pub fn is_call(&self) -> bool {
        matches!(self, MInst::Call { .. } | MInst::CallInd { .. } | MInst::TlsAddr { .. })
    }
}
