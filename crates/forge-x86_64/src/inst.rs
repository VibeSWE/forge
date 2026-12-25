//! x86-64 machine instructions (before and after register allocation).
//!
//! Instructions are created with virtual registers by `lower.rs` in a
//! three-address form (`rd = rn op rm`); after allocation `visit_operands`
//! rewrites them in place and `emit.rs` turns each one into real
//! two-address x86 code: `op rd, rm` when the allocator put `rd` in `rn`'s
//! register (it is asked to, see `INST_REUSE_HINT`), `mov rd, rn; op rd, rm`
//! otherwise, going through the reserved scratch registers (r11 and the
//! per-function SSE scratch register) when `rd` shares a register with another
//! input. Fixed-register
//! instructions (`div`, shifts by `cl`, `cmpxchg`) name rax/rdx/rcx as
//! physical operands; the lowering surrounds them with moves.

use forge_codegen::{OperandKind, PRegSet, Reg, RelocTarget};

use crate::encode::{KWidth, VecLen};
use crate::evex::EvexOp;
use crate::regs::*;

/// What a masked `EVEX` instruction (`MInst::EvexK`,
/// `MInst::EvexMaskLoad`) leaves in the lanes its mask clears.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum KMode {
    /// `{k1}`: the lanes of `src`. The emitter copies `src` into `rd`
    /// first, so `rd` wants `src`'s register.
    Merge,
    /// `{k1}{z}`: zero.
    Zero,
    /// `{k1}` on an instruction that does not read its destination: a
    /// blend (`vpblendm*`) picks its first source there.
    Blend,
}

/// Operand size of an integer instruction.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum Sz {
    B,
    W,
    L,
    Q,
}

impl Sz {
    #[inline]
    pub fn bits(self) -> u32 {
        match self {
            Sz::B => 8,
            Sz::W => 16,
            Sz::L => 32,
            Sz::Q => 64,
        }
    }
    #[inline]
    pub fn bytes(self) -> u32 {
        self.bits() / 8
    }
    pub fn from_bits(bits: u32) -> Sz {
        match bits {
            8 => Sz::B,
            16 => Sz::W,
            32 => Sz::L,
            _ => Sz::Q,
        }
    }
    /// 32-bit operations for everything narrower than 64 bits.
    pub fn op(bits: u32) -> Sz {
        if bits > 32 { Sz::Q } else { Sz::L }
    }
}

/// Scalar float size.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum FSz {
    H,
    S,
    D,
}

/// Software IEEE-754 scalar binary16 conversion.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum F16CvtKind {
    /// `f16 -> f32` (exact for all binary16 bit patterns).
    HToS,
    /// `f32 -> f16` (round-to-nearest-even).
    SToH,
    /// `f64 -> f16` (single-rounded round-to-nearest-even).
    DToH,
}

/// Condition codes (hardware encoding), plus two compound float conditions.
#[derive(Copy, Clone, PartialEq, Eq, Debug, Hash)]
#[repr(u8)]
pub enum Cc {
    O = 0,
    No = 1,
    B = 2,
    Ae = 3,
    E = 4,
    Ne = 5,
    Be = 6,
    A = 7,
    S = 8,
    Ns = 9,
    P = 10,
    Np = 11,
    L = 12,
    Ge = 13,
    Le = 14,
    G = 15,
    /// After `ucomis`: equal and ordered (`ZF && !PF`).
    FEq = 16,
    /// After `ucomis`: not equal or unordered (`!ZF || PF`).
    FNe = 17,
}

impl Cc {
    pub fn invert(self) -> Cc {
        use Cc::*;
        match self {
            O => No,
            No => O,
            B => Ae,
            Ae => B,
            E => Ne,
            Ne => E,
            Be => A,
            A => Be,
            S => Ns,
            Ns => S,
            P => Np,
            Np => P,
            L => Ge,
            Ge => L,
            Le => G,
            G => Le,
            FEq => FNe,
            FNe => FEq,
        }
    }
    #[inline]
    pub fn enc(self) -> u8 {
        debug_assert!((self as u8) < 16);
        self as u8
    }
}

/// Two-operand integer ALU ops (the value is the x86 opcode group number).
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum AluOp {
    Add = 0,
    Or = 1,
    /// `adc` / `sbb` also read the carry flag.
    Adc = 2,
    Sbb = 3,
    And = 4,
    Sub = 5,
    Xor = 6,
    /// `imul r, r/m` (no 8-bit form).
    Imul = 8,
}

impl AluOp {
    pub fn commutes(self) -> bool {
        !matches!(self, AluOp::Sub | AluOp::Sbb)
    }
}

/// Opcode extension for the immediate memory bit update (0F BA /n).
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum BitMemOp {
    Set = 5,
    Reset = 6,
    Complement = 7,
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum UnOp {
    Neg,
    /// `neg` emitted for its `CF = (rn != 0)` side effect; not pure-def-eliminable.
    NegFlags,
    Not,
    Bswap,
}

/// Shift ops (the value is the opcode extension).
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum ShOp {
    Rol = 0,
    Ror = 1,
    Shl = 4,
    Shr = 5,
    Sar = 7,
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum BitOp {
    /// Count leading zeros (`bsr`, operand width when the input is 0).
    Clz,
    /// Count trailing zeros (`bsf`, operand width when the input is 0).
    Ctz,
    ClzNonZero,
    CtzNonZero,
    /// Index of the highest set bit of a nonzero input.
    Bsr,
    Popcnt,
    Lzcnt,
    Tzcnt,
}

/// Immediate 64-bit single-bit mutation ops (`0F BA /ext imm8`).
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum BitMutOp {
    /// `bts r64, imm8` (`0F BA /5`): sets bit `imm8 & 63` (`x | (1 << k)`).
    Bts = 5,
    /// `btr r64, imm8` (`0F BA /6`): clears bit `imm8 & 63` (`x & ~(1 << k)`).
    Btr = 6,
    /// `btc r64, imm8` (`0F BA /7`): toggles bit `imm8 & 63` (`x ^ (1 << k)`).
    Btc = 7,
}

/// BMI1 / BMI2 three-operand VEX GPR instructions.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum BmiOp {
    /// `bextr rd, rn, rm` (`RMV`: `rn` = src, `rm` = control; modifies flags).
    Bextr,
    /// `bzhi rd, rn, rm` (`RMV`: `rn` = src, `rm` = index; modifies flags).
    Bzhi,
    /// `pdep rd, rn, rm` (`RVM`: `rn` = src, `rm` = mask; preserves flags).
    Pdep,
    /// `pext rd, rn, rm` (`RVM`: `rn` = src, `rm` = mask; preserves flags).
    Pext,
    /// BMI2 `shlx rd, rn, rm` (`RMV`: `rd = rn << rm`; preserves flags).
    Shlx,
    /// BMI2 `shrx rd, rn, rm` (`RMV`: `rd = rn >>u rm`; preserves flags).
    Shrx,
    /// BMI2 `sarx rd, rn, rm` (`RMV`: `rd = rn >>s rm`; preserves flags).
    Sarx,
    /// BMI1 `andn rd, rn, rm` (`RVM`: `rd = ~rn & rm`; sets ZF/SF, clears CF/OF, PF undef).
    Andn,
}

/// BMI1 unary VEX GPR instructions (`VEX.LZ.0F38.W0/W1 F3 /ext`, `VM` encoding: `vvvv = rd`, `rm = rn`).
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum BmiUnOp {
    /// `blsr rd, rn`: `rn & (rn - 1)` (`/1`; sets ZF/SF, CF=(rn==0), OF=0, PF undef).
    Blsr,
    /// `blsmsk rd, rn`: `rn ^ (rn - 1)` (`/2`; sets ZF=0, SF, CF=(rn==0), OF=0, PF undef).
    Blsmsk,
    /// `blsi rd, rn`: `rn & -rn` (`/3`; sets ZF/SF, CF=(rn!=0), OF=0, PF undef).
    Blsi,
}

/// Load kinds (destination width / extension).
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum LoadOp {
    U8,
    U16,
    U32,
    S8L,
    S8Q,
    S16L,
    S16Q,
    S32Q,
    Q64,
    /// Big-endian 32-bit zero-extending load (`movbe r32, m32`).
    Be32,
    /// Big-endian 64-bit load (`movbe r64, m64`).
    Be64,
    F16,
    F32,
    F64,
    V128,
    V256,
    V512,
    Z32x2,
}

impl LoadOp {
    pub fn bytes(self) -> u32 {
        match self {
            LoadOp::U8 | LoadOp::S8L | LoadOp::S8Q => 1,
            LoadOp::U16 | LoadOp::S16L | LoadOp::S16Q | LoadOp::F16 => 2,
            LoadOp::U32 | LoadOp::S32Q | LoadOp::Be32 | LoadOp::F32 => 4,
            LoadOp::Q64 | LoadOp::Be64 | LoadOp::F64 | LoadOp::Z32x2 => 8,
            LoadOp::V128 => 16,
            LoadOp::V256 => 32,
            LoadOp::V512 => 64,
        }
    }
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum StoreOp {
    B8,
    W16,
    L32,
    Q64,
    /// Big-endian 16-bit store (`movbe m16, r16`).
    Be16,
    /// Big-endian 32-bit store (`movbe m32, r32`).
    Be32,
    /// Big-endian 64-bit store (`movbe m64, r64`).
    Be64,
    F16,
    F32,
    F64,
    V128,
    V256,
    V512,
}

/// Addressing modes.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum AMode {
    /// `[base + disp]`
    Base { base: Reg, disp: i32 },
    /// `[base + index << shift + disp]`
    Index { base: Reg, index: Reg, shift: u8, disp: i32 },
    /// IR stack slot + offset (slots at or beyond the function's own are
    /// the lowering's scratch slots).
    Slot { slot: u32, off: i32 },
    /// IR stack slot with a scaled register index.
    SlotIndex { slot: u32, off: i32, index: Reg, shift: u8 },
    /// Outgoing argument area: `[rsp + off]`.
    OutArg { off: i32 },
    /// Incoming stack argument: offset from the caller's rsp at the call.
    InArg { off: i32 },
    /// Post-RA register-allocator spill slot folded directly into a memory operand.
    Spill(u32),
}

/// An AVX-VNNI / AVX512-VNNI dot product.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum VnniOp {
    /// `vpdpbusd`: four `u8 * s8` products, wrapping.
    Busd,
    /// `vpdpbusds`: four `u8 * s8` products, saturating to a signed dword.
    Busds,
    /// `vpdpwssd`: two `s16 * s16` products, wrapping.
    Wssd,
    /// `vpdpwssds`: two `s16 * s16` products, saturating to a signed dword.
    Wssds,
}

impl VnniOp {
    /// The opcode byte (`VEX`/`EVEX` `.66.0F38.W0`).
    pub const fn opcode(self) -> u8 {
        match self {
            VnniOp::Busd => 0x50,
            VnniOp::Busds => 0x51,
            VnniOp::Wssd => 0x52,
            VnniOp::Wssds => 0x53,
        }
    }

    /// The mnemonic.
    pub const fn name(self) -> &'static str {
        match self {
            VnniOp::Busd => "vpdpbusd",
            VnniOp::Busds => "vpdpbusds",
            VnniOp::Wssd => "vpdpwssd",
            VnniOp::Wssds => "vpdpwssds",
        }
    }
}

/// An AVX2 gather: index and element sizes (`d` = 32, `q` = 64 bits).
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum GatherOp {
    /// `vpgatherdd`: dword indices, dword elements.
    Dd,
    /// `vpgatherdq`: dword indices, qword elements.
    Dq,
    /// `vpgatherqd`: qword indices, dword elements.
    Qd,
    /// `vpgatherqq`: qword indices, qword elements.
    Qq,
    /// `vgatherdps`.
    Dps,
    /// `vgatherdpd`.
    Dpd,
    /// `vgatherqps`.
    Qps,
    /// `vgatherqpd`.
    Qpd,
}

impl GatherOp {
    /// `(opcode, VEX.W)` of `VEX.66.0F38.W* 90..93 /r` (VSIB).
    pub const fn encoding(self) -> (u8, bool) {
        match self {
            GatherOp::Dd => (0x90, false),
            GatherOp::Dq => (0x90, true),
            GatherOp::Qd => (0x91, false),
            GatherOp::Qq => (0x91, true),
            GatherOp::Dps => (0x92, false),
            GatherOp::Dpd => (0x92, true),
            GatherOp::Qps => (0x93, false),
            GatherOp::Qpd => (0x93, true),
        }
    }

    /// The mnemonic.
    pub const fn name(self) -> &'static str {
        match self {
            GatherOp::Dd => "vpgatherdd",
            GatherOp::Dq => "vpgatherdq",
            GatherOp::Qd => "vpgatherqd",
            GatherOp::Qq => "vpgatherqq",
            GatherOp::Dps => "vgatherdps",
            GatherOp::Dpd => "vgatherdpd",
            GatherOp::Qps => "vgatherqps",
            GatherOp::Qpd => "vgatherqpd",
        }
    }

    /// Whether the destination (and mask) is a `ymm` register at `VEX.L`
    /// = `wide`: a qword-indexed gather of dwords fills half as many bytes
    /// as its index vector.
    pub const fn dst_wide(self, wide: bool) -> bool {
        wide && !matches!(self, GatherOp::Qd | GatherOp::Qps)
    }

    /// Whether the index is a `ymm` register at `VEX.L` = `wide`: a
    /// dword-indexed gather of qwords reads half as many index bytes.
    pub const fn idx_wide(self, wide: bool) -> bool {
        wide && !matches!(self, GatherOp::Dq | GatherOp::Dpd)
    }
}

/// An SSE opcode: mandatory prefix (0, 0x66, 0xF2, 0xF3) in the top byte,
/// opcode bytes (with their 0F / 0F38 / 0F3A escapes) below.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct SseOp(pub u32);

impl SseOp {
    /// Bit 23 indicates `VEX.W = 1` for VEX-encoded opcodes (e.g. `vpsllvq`, `vpermq`).
    const VEX_W: u32 = 1 << 23;

    pub const fn new(pfx: u8, opc: u32) -> SseOp {
        SseOp((pfx as u32) << 24 | opc)
    }
    pub const fn new_w(pfx: u8, opc: u32) -> SseOp {
        SseOp((pfx as u32) << 24 | Self::VEX_W | opc)
    }
    #[inline]
    pub fn pfx(self) -> u8 {
        (self.0 >> 24) as u8
    }
    #[inline]
    pub fn opc(self) -> u32 {
        self.0 & 0x007f_ffff
    }
    /// Decomposes an SSE/VEX opcode into `(VexMap, VexPp, vex_w, opcode_byte)`.
    #[inline]
    pub const fn to_vex(self) -> Option<(crate::encode::VexMap, crate::encode::VexPp, bool, u8)> {
        use crate::encode::{VexMap, VexPp};
        let pp = VexPp::from_pfx((self.0 >> 24) as u8);
        let w = (self.0 & Self::VEX_W) != 0;
        let opc = self.0 & 0x007f_ffff;
        let map = match opc >> 8 {
            0x0F => VexMap::Of,
            0x0F38 => VexMap::Of38,
            0x0F3A => VexMap::Of3a,
            _ => return None,
        };
        Some((map, pp, w, (opc & 0xff) as u8))
    }
}

#[allow(dead_code)]
pub mod sse {
    use super::SseOp;
    const fn p(opc: u32) -> SseOp {
        SseOp::new(0x66, opc)
    }
    const fn pw(opc: u32) -> SseOp {
        SseOp::new_w(0x66, opc)
    }
    const fn n(opc: u32) -> SseOp {
        SseOp::new(0, opc)
    }
    const fn s(opc: u32) -> SseOp {
        SseOp::new(0xF3, opc)
    }
    const fn d(opc: u32) -> SseOp {
        SseOp::new(0xF2, opc)
    }
    pub const ADDSS: SseOp = s(0x0F58);
    pub const ADDSD: SseOp = d(0x0F58);
    pub const ADDPS: SseOp = n(0x0F58);
    pub const ADDPD: SseOp = p(0x0F58);
    /// SSE3: `[d0 + d1, s0 + s1]`.
    pub const HADDPS: SseOp = d(0x0F7C);
    pub const HADDPD: SseOp = p(0x0F7C);
    pub const HSUBPS: SseOp = d(0x0F7D);
    pub const HSUBPD: SseOp = p(0x0F7D);
    pub const ADDSUBPS: SseOp = d(0x0FD0);
    pub const ADDSUBPD: SseOp = p(0x0FD0);
    pub const MULSS: SseOp = s(0x0F59);
    pub const MULSD: SseOp = d(0x0F59);
    pub const MULPS: SseOp = n(0x0F59);
    pub const MULPD: SseOp = p(0x0F59);
    pub const SUBSS: SseOp = s(0x0F5C);
    pub const SUBSD: SseOp = d(0x0F5C);
    pub const SUBPS: SseOp = n(0x0F5C);
    pub const SUBPD: SseOp = p(0x0F5C);
    pub const MINSS: SseOp = s(0x0F5D);
    pub const MINSD: SseOp = d(0x0F5D);
    pub const MINPS: SseOp = n(0x0F5D);
    pub const MINPD: SseOp = p(0x0F5D);
    pub const DIVSS: SseOp = s(0x0F5E);
    pub const DIVSD: SseOp = d(0x0F5E);
    pub const DIVPS: SseOp = n(0x0F5E);
    pub const DIVPD: SseOp = p(0x0F5E);
    pub const MAXSS: SseOp = s(0x0F5F);
    pub const MAXSD: SseOp = d(0x0F5F);
    pub const MAXPS: SseOp = n(0x0F5F);
    pub const MAXPD: SseOp = p(0x0F5F);
    pub const RCPPS: SseOp = n(0x0F53);
    pub const RCPSS: SseOp = s(0x0F53);
    pub const RSQRTPS: SseOp = n(0x0F52);
    pub const RSQRTSS: SseOp = s(0x0F52);
    pub const SQRTSS: SseOp = s(0x0F51);
    pub const SQRTSD: SseOp = d(0x0F51);
    pub const SQRTPS: SseOp = n(0x0F51);
    pub const SQRTPD: SseOp = p(0x0F51);
    pub const CVTSS2SD: SseOp = s(0x0F5A);
    pub const CVTSD2SS: SseOp = d(0x0F5A);
    pub const UCOMISS: SseOp = n(0x0F2E);
    pub const UCOMISD: SseOp = p(0x0F2E);
    pub const ANDPS: SseOp = n(0x0F54);
    pub const ANDNPS: SseOp = n(0x0F55);
    pub const ORPS: SseOp = n(0x0F56);
    pub const XORPS: SseOp = n(0x0F57);
    pub const MOVAPS: SseOp = n(0x0F28);
    pub const MOVUPS: SseOp = n(0x0F10);
    pub const MOVUPS_ST: SseOp = n(0x0F11);
    pub const MOVSS: SseOp = s(0x0F10);
    pub const MOVSS_ST: SseOp = s(0x0F11);
    pub const MOVSD: SseOp = d(0x0F10);
    pub const MOVSD_ST: SseOp = d(0x0F11);
    pub const MOVLHPS: SseOp = n(0x0F16);
    pub const MOVHLPS: SseOp = n(0x0F12);
    /// SSE3: `[s0, s0]` (FP-domain `f64x2` splat).
    pub const MOVDDUP: SseOp = d(0x0F12);
    pub const MOVSLDUP: SseOp = s(0x0F12);
    pub const MOVSHDUP: SseOp = s(0x0F16);
    pub const UNPCKLPS: SseOp = n(0x0F14);
    pub const UNPCKHPS: SseOp = n(0x0F15);
    pub const UNPCKLPD: SseOp = p(0x0F14);
    pub const UNPCKHPD: SseOp = p(0x0F15);
    pub const ROUNDPS: SseOp = p(0x0F3A08);
    pub const ROUNDPD: SseOp = p(0x0F3A09);
    pub const ROUNDSS: SseOp = p(0x0F3A0A);
    pub const ROUNDSD: SseOp = p(0x0F3A0B);
    pub const DPPS: SseOp = p(0x0F3A40);
    pub const DPPD: SseOp = p(0x0F3A41);
    pub const MPSADBW: SseOp = p(0x0F3A42);
    pub const PCLMULQDQ: SseOp = p(0x0F3A44);
    pub const CMPPS: SseOp = n(0x0FC2);
    pub const CMPPD: SseOp = p(0x0FC2);
    pub const CMPSS: SseOp = s(0x0FC2);
    pub const CMPSD: SseOp = d(0x0FC2);
    pub const SHUFPS: SseOp = n(0x0FC6);
    pub const SHUFPD: SseOp = p(0x0FC6);
    pub const CVTDQ2PS: SseOp = n(0x0F5B);
    pub const CVTTPS2DQ: SseOp = s(0x0F5B);
    pub const CVTPS2DQ: SseOp = p(0x0F5B);
    pub const CVTPD2DQ: SseOp = d(0x0FE6);
    pub const CVTTPD2DQ: SseOp = p(0x0FE6);
    pub const CVTDQ2PD: SseOp = s(0x0FE6);
    pub const CVTPS2PD: SseOp = n(0x0F5A);
    pub const CVTPD2PS: SseOp = p(0x0F5A);
    /// F16C (`VEX` only): low half lanes of `rm` to `f32`.
    pub const VCVTPH2PS: SseOp = p(0x0F3813);
    pub const BLENDPS: SseOp = p(0x0F3A0C);
    pub const BLENDPD: SseOp = p(0x0F3A0D);
    pub const BLENDVPS: SseOp = p(0x0F3A4A);
    pub const BLENDVPD: SseOp = p(0x0F3A4B);
    pub const PERMILPS_IMM: SseOp = p(0x0F3A04);
    pub const PERMILPD_IMM: SseOp = p(0x0F3A05);
    pub const PERMILPS_VAR: SseOp = p(0x0F380C);
    pub const PERMILPD_VAR: SseOp = p(0x0F380D);
    pub const PERM2F128: SseOp = p(0x0F3A06);
    pub const BROADCASTSS: SseOp = p(0x0F3818);
    pub const BROADCASTSD: SseOp = p(0x0F3819);
    pub const BROADCASTF128: SseOp = p(0x0F381A);
    pub const VBROADCASTI128: SseOp = p(0x0F385A);
    pub const VTESTPS: SseOp = p(0x0F380E);
    pub const VTESTPD: SseOp = p(0x0F380F);
    /// SSE4.1 `ptest` (`vptest` with VEX): `ZF = (a & b) == 0`, `CF = (!a & b) == 0`.
    pub const PTEST: SseOp = p(0x0F3817);
    pub const PXOR: SseOp = p(0x0FEF);
    pub const PAND: SseOp = p(0x0FDB);
    pub const PANDN: SseOp = p(0x0FDF);
    pub const POR: SseOp = p(0x0FEB);
    pub const PADDB: SseOp = p(0x0FFC);
    pub const PADDW: SseOp = p(0x0FFD);
    pub const PADDD: SseOp = p(0x0FFE);
    pub const PADDQ: SseOp = p(0x0FD4);
    pub const PSUBB: SseOp = p(0x0FF8);
    pub const PSUBW: SseOp = p(0x0FF9);
    pub const PSUBD: SseOp = p(0x0FFA);
    pub const PSUBQ: SseOp = p(0x0FFB);
    pub const PSUBUSB: SseOp = p(0x0FD8);
    pub const PSUBUSW: SseOp = p(0x0FD9);
    pub const PADDSB: SseOp = p(0x0FEC);
    pub const PADDSW: SseOp = p(0x0FED);
    pub const PADDUSB: SseOp = p(0x0FDC);
    pub const PADDUSW: SseOp = p(0x0FDD);
    pub const PSUBSB: SseOp = p(0x0FE8);
    pub const PSUBSW: SseOp = p(0x0FE9);
    pub const PAVGB: SseOp = p(0x0FE0);
    pub const PAVGW: SseOp = p(0x0FE3);
    pub const PABSB: SseOp = p(0x0F381C);
    pub const PABSW: SseOp = p(0x0F381D);
    pub const PABSD: SseOp = p(0x0F381E);
    pub const PMULLW: SseOp = p(0x0FD5);
    pub const PMULLD: SseOp = p(0x0F3840);
    pub const PMULUDQ: SseOp = p(0x0FF4);
    pub const PMULDQ: SseOp = p(0x0F3828);
    pub const PMADDWD: SseOp = p(0x0FF5);
    pub const PHADDW: SseOp = p(0x0F3801);
    pub const PHADDD: SseOp = p(0x0F3802);
    pub const PHADDSW: SseOp = p(0x0F3803);
    pub const PHSUBW: SseOp = p(0x0F3805);
    pub const PHSUBD: SseOp = p(0x0F3806);
    pub const PHSUBSW: SseOp = p(0x0F3807);
    pub const VPSLLVD: SseOp = p(0x0F3847);
    pub const VPSLLVQ: SseOp = pw(0x0F3847);
    pub const VPSRLVD: SseOp = p(0x0F3845);
    pub const VPSRLVQ: SseOp = pw(0x0F3845);
    pub const VPSRAVD: SseOp = p(0x0F3846);
    pub const PACKSSWB: SseOp = p(0x0F63);
    pub const PACKSSDW: SseOp = p(0x0F6B);
    pub const PACKUSWB: SseOp = p(0x0F67);
    pub const VPBLENDVB: SseOp = p(0x0F3A4C);
    pub const PBLENDW: SseOp = p(0x0F3A0E);
    pub const VPBLENDD: SseOp = p(0x0F3A02);
    pub const VPERMQ: SseOp = pw(0x0F3A00);
    pub const VPERMD: SseOp = p(0x0F3836);
    pub const VPERMPS: SseOp = p(0x0F3816);
    pub const VPERM2I128: SseOp = p(0x0F3A46);
    pub const VINSERTI128: SseOp = p(0x0F3A38);
    pub const VPBROADCASTB: SseOp = p(0x0F3878);
    pub const VPBROADCASTW: SseOp = p(0x0F3879);
    pub const VPBROADCASTD: SseOp = p(0x0F3858);
    pub const VPBROADCASTQ: SseOp = p(0x0F3859);
    pub const PMOVSXBW: SseOp = p(0x0F3820);
    pub const PMOVSXBD: SseOp = p(0x0F3821);
    pub const PMOVSXBQ: SseOp = p(0x0F3822);
    pub const PMOVSXWD: SseOp = p(0x0F3823);
    pub const PMOVSXWQ: SseOp = p(0x0F3824);
    pub const PMOVSXDQ: SseOp = p(0x0F3825);
    pub const PMOVZXBW: SseOp = p(0x0F3830);
    pub const PMOVZXBD: SseOp = p(0x0F3831);
    pub const PMOVZXBQ: SseOp = p(0x0F3832);
    pub const PMOVZXWD: SseOp = p(0x0F3833);
    pub const PMOVZXWQ: SseOp = p(0x0F3834);
    pub const PMOVZXDQ: SseOp = p(0x0F3835);
    pub const PCMPEQB: SseOp = p(0x0F74);
    pub const PCMPEQW: SseOp = p(0x0F75);
    pub const PCMPEQD: SseOp = p(0x0F76);
    pub const PCMPEQQ: SseOp = p(0x0F3829);
    pub const PCMPGTB: SseOp = p(0x0F64);
    pub const PCMPGTW: SseOp = p(0x0F65);
    pub const PCMPGTD: SseOp = p(0x0F66);
    pub const PCMPGTQ: SseOp = p(0x0F3837);
    pub const PMINUB: SseOp = p(0x0FDA);
    pub const PMAXUB: SseOp = p(0x0FDE);
    pub const PMINSW: SseOp = p(0x0FEA);
    pub const PMAXSW: SseOp = p(0x0FEE);
    pub const PMINSB: SseOp = p(0x0F3838);
    pub const PMINSD: SseOp = p(0x0F3839);
    pub const PMINUW: SseOp = p(0x0F383A);
    pub const PMINUD: SseOp = p(0x0F383B);
    pub const PMAXSB: SseOp = p(0x0F383C);
    pub const PMAXSD: SseOp = p(0x0F383D);
    pub const PMAXUW: SseOp = p(0x0F383E);
    pub const PMAXUD: SseOp = p(0x0F383F);
    pub const PMULHW: SseOp = p(0x0FE5);
    pub const PMULHUW: SseOp = p(0x0FE4);
    pub const PMADDUBSW: SseOp = p(0x0F3804);
    pub const PSIGNB: SseOp = p(0x0F3808);
    pub const PSIGNW: SseOp = p(0x0F3809);
    pub const PSIGND: SseOp = p(0x0F380A);
    pub const PMULHRSW: SseOp = p(0x0F380B);
    pub const PACKUSDW: SseOp = p(0x0F382B);
    pub const PHMINPOSUW: SseOp = p(0x0F3841);
    pub const PSHUFB: SseOp = p(0x0F3800);
    pub const PSHUFD: SseOp = p(0x0F70);
    pub const PSHUFLW: SseOp = d(0x0F70);
    pub const PSHUFHW: SseOp = s(0x0F70);
    pub const PUNPCKLBW: SseOp = p(0x0F60);
    pub const PUNPCKLWD: SseOp = p(0x0F61);
    pub const PUNPCKLDQ: SseOp = p(0x0F62);
    pub const PUNPCKLQDQ: SseOp = p(0x0F6C);
    pub const PUNPCKHBW: SseOp = p(0x0F68);
    pub const PUNPCKHWD: SseOp = p(0x0F69);
    pub const PUNPCKHDQ: SseOp = p(0x0F6A);
    pub const PUNPCKHQDQ: SseOp = p(0x0F6D);
    pub const PSADBW: SseOp = p(0x0FF6);
    pub const PALIGNR: SseOp = p(0x0F3A0F);
    /// Variable-count packed shifts (XMM register or 128-bit memory source).
    pub const PSLLW: SseOp = p(0x0FF1);
    pub const PSLLD: SseOp = p(0x0FF2);
    pub const PSLLQ: SseOp = p(0x0FF3);
    pub const PSRLW: SseOp = p(0x0FD1);
    pub const PSRLD: SseOp = p(0x0FD2);
    pub const PSRLQ: SseOp = p(0x0FD3);
    pub const PSRAW: SseOp = p(0x0FE1);
    pub const PSRAD: SseOp = p(0x0FE2);
    /// Shift-by-immediate groups: `/n` goes in the ModRM reg field.
    pub const PSHIFTW: SseOp = p(0x0F71);
    pub const PSHIFTD: SseOp = p(0x0F72);
    pub const PSHIFTQ: SseOp = p(0x0F73);
    pub const PINSRB: SseOp = p(0x0F3A20);
    pub const PINSRW: SseOp = p(0x0FC4);
    pub const PINSRD: SseOp = p(0x0F3A22);
    pub const PEXTRB: SseOp = p(0x0F3A14);
    pub const PEXTRW: SseOp = p(0x0F3A15);
    pub const PEXTRD: SseOp = p(0x0F3A16);
    pub const INSERTPS: SseOp = p(0x0F3A21);
    pub const MOVMSKPS: SseOp = n(0x0F50);
    pub const MOVMSKPD: SseOp = p(0x0F50);
    pub const PMOVMSKB: SseOp = p(0x0FD7);
    pub const AESIMC: SseOp = p(0x0F38DB);
    pub const AESENC: SseOp = p(0x0F38DC);
    /// GFNI `gf2p8mulb` (`66 0F 38 CF /r`; `VEX.66.0F38.W0 CF`).
    pub const GF2P8MULB: SseOp = p(0x0F38CF);
    /// GFNI `gf2p8affineqb` (`66 0F 3A CE /r ib`; `VEX.66.0F3A.W1 CE`).
    pub const GF2P8AFFINEQB: SseOp = pw(0x0F3ACE);
    /// GFNI `gf2p8affineinvqb` (`66 0F 3A CF /r ib`; `VEX.66.0F3A.W1 CF`).
    pub const GF2P8AFFINEINVQB: SseOp = pw(0x0F3ACF);
    pub const AESENCLAST: SseOp = p(0x0F38DD);
    pub const AESDEC: SseOp = p(0x0F38DE);
    pub const AESDECLAST: SseOp = p(0x0F38DF);
    pub const AESKEYGENASSIST: SseOp = p(0x0F3ADF);
    pub const SHA1NEXTE: SseOp = n(0x0F38C8);
    pub const SHA1MSG1: SseOp = n(0x0F38C9);
    pub const SHA1MSG2: SseOp = n(0x0F38CA);
    pub const SHA256RNDS2: SseOp = n(0x0F38CB);
    pub const SHA256MSG1: SseOp = n(0x0F38CC);
    pub const SHA256MSG2: SseOp = n(0x0F38CD);
    pub const SHA1RNDS4: SseOp = n(0x0F3ACC);
}

/// Atomic read-modify-write ops implemented with a `cmpxchg` loop.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum RmwOp {
    And,
    Nand,
    Or,
    Xor,
    Smin,
    Smax,
    Umin,
    Umax,
}

/// Register uses/defs/clobbers of a call or return (side table).
#[derive(Copy, Clone, PartialEq, Eq, Debug, Default)]
pub struct CallInfo {
    pub uses: PRegSet,
    pub defs: PRegSet,
    pub clobbers: PRegSet,
    /// `mov eax, n` before a variadic call (number of vector registers).
    pub vararg_xmm: Option<u8>,
    /// A direct target whose IR declaration rules out unwinding.
    pub nounwind: bool,
    /// Call passes a `v256` or `v512` argument in `ymm`/`zmm`, or the return
    /// produces one, so `vzeroupper` must not precede this instruction.
    pub keeps_ymm: bool,
    /// Call returns a `v256` or `v512` value in `ymm`/`zmm`, so upper vector
    /// state is dirty immediately after the call returns.
    pub returns_ymm: bool,
    /// A hot direct call (or tail call) of a likely-dynamic external C/FFI
    /// function or libc memory routine on ELF: through its GOT entry
    /// (`call [rip + f@GOTPCREL]`, 6 bytes, `R_X86_64_GOTPCRELX`) to skip the
    /// PLT stub. Locally-bound Rust/runtime symbols, compiler-builtins
    /// libcalls, cold calls, and size-optimized builds stay 5-byte `call rel32`
    /// (`R_X86_64_PLT32`) to avoid 6-byte `addr32 call` bloat after linker
    /// relaxation.
    pub got: bool,
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum MemKind {
    Copy,
    Move,
    Set,
    /// Constant-zero `memset` (`len >= 16`): zeroes `xscratch` directly via
    /// `vxorps`/`xorps` without a GPR zero operand or `movq`/`punpcklqdq`.
    SetZero,
}

/// FMA3 operation kind (`+fma`).
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum FmaOp {
    /// `+(a * b) + c`
    Fmadd = 0,
    /// `+(a * b) - c`
    Fmsub = 1,
    /// `-(a * b) + c`
    Fnmadd = 2,
    /// `-(a * b) - c`
    Fnmsub = 3,
    /// Odd lanes `+(a * b) + c`, even lanes `+(a * b) - c` (packed only).
    Fmaddsub = 4,
    /// Odd lanes `+(a * b) - c`, even lanes `+(a * b) + c` (packed only).
    Fmsubadd = 5,
}

/// FMA3 operand shape (scalar `f32`/`f64`, 128-bit `ps`/`pd`, or 256-bit `ps`/`pd`).
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum FmaKind {
    Ss,
    Sd,
    Ps128,
    Pd128,
    Ps256,
    Pd256,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PermuteSrc {
    Reg(Reg),
    Mem(AMode),
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum MInst {
    // ---------------------------------------------------------- integer
    /// 64-bit register copy.
    Mov { rd: Reg, rm: Reg },
    /// Materialize an integer constant (`sz` is L or Q).
    MovImm { sz: Sz, rd: Reg, value: u64 },
    /// rd = rn op rm. `flags`: the carry/overflow flags are read afterwards
    /// (no `lea` or `neg`+`add` substitutions).
    Alu { op: AluOp, sz: Sz, flags: bool, rd: Reg, rn: Reg, rm: Reg },
    /// rd = rn op imm
    AluImm { op: AluOp, sz: Sz, flags: bool, rd: Reg, rn: Reg, imm: i32 },
    /// rd = rn op [mem]
    AluMem { op: AluOp, sz: Sz, rd: Reg, rn: Reg, mem: AMode },
    /// [mem] = [mem] op imm, optionally with a LOCK prefix.
    AluMemImm { sz: Sz, op: AluOp, mem: AMode, imm: i32, locked: bool },
    /// Full qword single-bit update: BTR/BTS/BTC with an immediate bit
    /// index. Does not expose the carry flag to subsequent instructions.
    BitMemImm { op: BitMemOp, mem: AMode, bit: u8 },
    /// [mem] = [mem] op rs
    AluMemReg { sz: Sz, op: AluOp, mem: AMode, rs: Reg },
    /// rd = [mem] * imm (`sz` L or Q)
    ImulMemImm { sz: Sz, rd: Reg, mem: AMode, imm: i32 },
    Cmp { sz: Sz, rn: Reg, rm: Reg },
    CmpImm { sz: Sz, rn: Reg, imm: i32 },
    /// cmp [mem], imm
    CmpMemImm { sz: Sz, mem: AMode, imm: i32 },
    /// cmp rn, [mem]
    CmpMem { sz: Sz, rn: Reg, mem: AMode },
    /// Reverse memory compare (`cmp [mem], rm` = `0x39 /r`, computes `[mem] - rm`).
    CmpMemRev { sz: Sz, mem: AMode, rm: Reg },
    Test { sz: Sz, rn: Reg, rm: Reg },
    /// test [mem], rn
    TestMem { sz: Sz, rn: Reg, mem: AMode },
    TestImm { sz: Sz, rn: Reg, imm: i32 },
    TestMemImm { sz: Sz, mem: AMode, imm: i32 },
    /// CF = bit `bit` of rn. Only a carry condition may consume this test.
    BtImm { rn: Reg, bit: u8 },
    /// CF = bit rm (modulo the width) of rn. Only a carry condition may
    /// consume this test.
    Bt { sz: Sz, rn: Reg, rm: Reg },
    /// rd = rn | (1 << (rm modulo width)); sets CF, other flags undefined.
    Bts { sz: Sz, rd: Reg, rn: Reg, rm: Reg },
    Un { op: UnOp, sz: Sz, rd: Reg, rn: Reg },
    /// rd = rn shifted by `cl` (rcx is an implicit use).
    Shift { op: ShOp, sz: Sz, rd: Reg, rn: Reg },
    ShiftImm { op: ShOp, sz: Sz, rd: Reg, rn: Reg, amt: u8 },
    /// SHLD/SHRD: shift rn, taking new bits from rm. None uses CL.
    DoubleShift { left: bool, sz: Sz, rd: Reg, rn: Reg, rm: Reg, amt: Option<u8> },
    /// rd = address of `mem` (`sz` L or Q).
    Lea { sz: Sz, rd: Reg, mem: AMode },
    /// `lea disp32(, index, 1 << shift), rd` (`sz` L or Q, `shift` in 1..=3):
    /// single-instruction `(index << shift) + disp` without a base register.
    LeaIndex { sz: Sz, rd: Reg, index: Reg, shift: u8, disp: i32 },
    /// Zero/sign extension of the low `from` bits into a `to`-sized register
    /// (32-bit results zero the upper half).
    Ext { signed: bool, from: Sz, to: Sz, rd: Reg, rn: Reg },
    Load { op: LoadOp, rd: Reg, mem: AMode },
    LoadSymbol { op: LoadOp, rd: Reg, target: RelocTarget, offset: i32 },
    /// `mov rd, qword ptr fs:[disp]` (the stack-protector guard of the
    /// Linux thread control block).
    LoadFs { rd: Reg, disp: i32 },
    /// `mov rd, qword ptr fs:[disp32]`, the disp32 relocated against a
    /// thread-local symbol in the local-exec model: a `TlsExec` address
    /// folded into the 64-bit load that reads through it.
    TlsLoad { rd: Reg, target: RelocTarget, offset: i32 },
    /// `mov qword ptr fs:[disp32], rs`, as [`MInst::TlsLoad`].
    TlsStore { rs: Reg, target: RelocTarget, offset: i32 },
    Store { op: StoreOp, rs: Reg, mem: AMode },
    StoreImm { sz: Sz, imm: i32, mem: AMode },
    /// rd = cc ? 1 : 0 (zero-extended to 32 bits)
    Setcc { cc: Cc, rd: Reg },
    /// `sbb rd, rd`: `-1` if `CF == 1`, `0` otherwise (`sz` is L or Q).
    SbbMask { sz: Sz, rd: Reg },
    /// rd = cc ? rn : rm
    Cmov { sz: Sz, cc: Cc, rd: Reg, rn: Reg, rm: Reg },
    /// rd = cc ? rn : rm on xmm registers (a branch over a move).
    FCmov { cc: Cc, rd: Reg, rn: Reg, rm: Reg },
    /// rdx = sign of rax (`cdq`/`cqo`)
    Cqo { sz: Sz },
    /// rax = rdx:rax / rm, rdx = rdx:rax % rm
    Div { signed: bool, sz: Sz, rm: Reg },
    /// rdx:rax = rax * rm
    Mul1 { signed: bool, sz: Sz, rm: Reg },
    Bit { op: BitOp, sz: Sz, rd: Reg, rn: Reg },
    /// 64-bit single-bit set/reset/complement by immediate (`bts`/`btr`/`btc r64, bit`).
    BitMutImm { op: BitMutOp, rd: Reg, rn: Reg, bit: u8 },
    /// BMI1 / BMI2 non-destructive 3-address VEX GPR op (`sz` is L or Q).
    Bmi { op: BmiOp, sz: Sz, rd: Reg, rn: Reg, rm: Reg },
    /// BMI1 non-destructive unary VEX GPR op (`blsr`/`blsi`/`blsmsk`, `sz` is L or Q).
    BmiUn { op: BmiUnOp, sz: Sz, rd: Reg, rn: Reg },
    /// BMI2 non-destructive flag-preserving rotate right by immediate (`rorx rd, rn, amt`, `sz` is L or Q).
    Rorx { sz: Sz, rd: Reg, rn: Reg, amt: u8 },
    /// BMI2 unsigned widening multiply (`mulx hi, lo, rm` with implicit `edx`/`rdx`, preserves flags).
    /// When `lo` is `None`, encodes `mulx hi, hi, rm` (single output `umulhi`).
    Mulx { sz: Sz, hi: Reg, lo: Option<Reg>, rm: Reg },
    /// SSE4.2 CRC-32C: `rd = crc32(rn, rm)` with source width `sz`
    /// (`B`/`W`/`L` use a 32-bit accumulator; `Q` uses 64-bit).
    Crc32 { sz: Sz, rd: Reg, rn: Reg, rm: Reg },
    /// SSE4.2 CRC-32C with memory source operand: `rd = crc32(rn, [mem])`
    /// with exact load width `sz` (`wave28_affine_range_bce.lean`: `crc32_fold_refines`).
    Crc32Mem { sz: Sz, rd: Reg, rn: Reg, mem: AMode },

    // ------------------------------------------------- SSE scalar / vector
    /// Scalar float register copy.
    FMov { rd: Reg, rn: Reg },
    /// 128-bit register copy.
    VMov { rd: Reg, rn: Reg },
    /// Scalar float constant (literal pool; `xorps` for +0).
    FConst { sz: FSz, rd: Reg, bits: u64 },
    /// 128-bit constant (literal pool; `xorps` / `pcmpeqd` for 0 / all ones).
    VConst { rd: Reg, bits: [u64; 2] },
    /// 256-bit constant (32-byte literal pool; `vxorps` / `vpcmpeqd` for 0 / all ones).
    VConst256 { rd: Reg, bits: [u64; 4] },
    /// 256-bit concatenation `rd = (hi << 128) | lo` (`vinserti128`/`vinsertf128 ..., 1`).
    VConcat { rd: Reg, lo: Reg, hi: Reg },
    /// 256-bit concatenation from memory `rd = ([mem] << 128) | lo` (`vinserti128`/`vinsertf128 rd, lo, [mem], 1`).
    VConcatMem { rd: Reg, lo: Reg, mem: AMode },
    /// High 128-bit half `rd = rn[255:128]` (`vextracti128`/`vextractf128 ..., 1`).
    VHalfHi { rd: Reg, rn: Reg },
    /// Store high 128-bit half `[mem] = rn[255:128]` (`vextracti128`/`vextractf128 [mem], rn, 1`).
    VHalfHiStore { rn: Reg, mem: AMode },
    /// 256-bit non-destructive VEX 3-operand op: `rd = op(rn, rm)` (`L=1`).
    VexAlu256 { op: SseOp, rd: Reg, rn: Reg, rm: Reg },
    /// 256-bit non-destructive VEX 3-operand op with unaligned memory operand: `rd = op(rn, [mem])` (`L=1`).
    VexAluMem256 { op: SseOp, rd: Reg, rn: Reg, mem: AMode },
    /// 256-bit non-destructive VEX 3-operand op with immediate: `rd = op(rn, rm, imm)` (`L=1`).
    VexAluImm256 { op: SseOp, rd: Reg, rn: Reg, rm: Reg, imm: u8 },
    /// 256-bit non-destructive VEX 2-operand op: `rd = op(rn)` (`L=1`).
    VexUn256 { op: SseOp, rd: Reg, rn: Reg },
    /// 256-bit non-destructive VEX 2-operand op with unaligned memory operand: `rd = op([mem])` (`L=1`).
    VexUnMem256 { op: SseOp, rd: Reg, mem: AMode },
    /// 256-bit non-destructive VEX 2-operand op with immediate: `rd = op(rn, imm)` (`L=1`).
    VexUnImm256 { op: SseOp, rd: Reg, rn: Reg, imm: u8 },
    /// F16C `vcvtps2ph rd, rn, imm`: the `f32` lanes of `rn` (`ymm` when
    /// `wide`) to half lanes of the `xmm` register `rd`, zero above them.
    /// The source is ModRM.reg and the destination ModRM.rm.
    Vcvtps2ph { wide: bool, rd: Reg, rn: Reg, imm: u8 },
    /// 256-bit non-destructive VEX shift-by-immediate (`VEX.NDD.256`, `op` is PSHIFT group, `ext` is `/n`).
    VexShiftImm256 { op: SseOp, ext: u8, rd: Reg, rn: Reg, amt: u8 },
    /// 256-bit non-destructive VEX 4-operand `is4` blend (`vpblendvb`): `rd = op(rn, rm, mask)`.
    VexBlendv256 { op: SseOp, rd: Reg, rn: Reg, rm: Reg, mask: Reg },
    /// 256-bit VEX movemask to 32-bit GPR (`vpmovmskb`, `vmovmskps`, `vmovmskpd`).
    VexMovmsk256 { op: SseOp, rd: Reg, rn: Reg },
    /// 256-bit AVX `vptest rn, rm` followed by `setcc rd; movzx rd, dl` (modifies flags).
    VexPtest256 { cc: Cc, rd: Reg, rn: Reg, rm: Reg },
    /// AVX 4-operand variable blend (`vblendvps`/`vblendvpd`, `is4`):
    /// `rd = sign(mask) ? rm : rn`.
    VexBlendv { op: SseOp, wide: bool, rd: Reg, rn: Reg, rm: Reg, mask: Reg },
    /// AVX sign-bit test (`vtestps`/`vtestpd`), or the test of all bits
    /// (`ptest`/`vptest`): sets `ZF` and `CF`. A 128-bit `ptest` has the
    /// legacy SSE4.1 encoding in a function without AVX.
    VTest { op: SseOp, wide: bool, rn: Reg, rm: Reg },
    /// AVX memory broadcast (`vbroadcastss`/`sd`/`f128`/`i128`): `rd = broadcast([mem])`.
    VexBroadcastMem { op: SseOp, wide: bool, rd: Reg, mem: AMode },
    /// AVX RIP-relative symbol broadcast (`vbroadcastss`/`sd`/`f128`/`i128`): `rd = broadcast([rip + target + offset])`.
    VexBroadcastSym { op: SseOp, wide: bool, rd: Reg, target: RelocTarget, offset: i32 },
    /// AVX masked load: `rd = maskload([mem], mask)`, lane `i` loaded where
    /// the sign bit of `mask[i]` is set and zero elsewhere (a lane the mask
    /// clears never faults). `int: false` is AVX `vmaskmovps`/`pd`
    /// (`VEX.66.0F38.W0 2C/2D`); `int: true` is AVX2 `vpmaskmovd`/`q`
    /// (`VEX.66.0F38.W0/W1 8C`, `pd` selecting the quadword form).
    VexMaskLoad { pd: bool, int: bool, wide: bool, rd: Reg, mask: Reg, mem: AMode },
    /// AVX masked store: `maskstore([mem], mask, rs)`, a lane the mask clears
    /// is never written and never faults. `int: false` is `vmaskmovps`/`pd`
    /// (`2E/2F`); `int: true` is AVX2 `vpmaskmovd`/`q` (`W0/W1 8E`).
    VexMaskStore { pd: bool, int: bool, wide: bool, rs: Reg, mask: Reg, mem: AMode },
    /// AVX-VNNI dot product (`VEX.66.0F38.W0 50..53 /r`: `vpdpbusd`,
    /// `vpdpbusds`, `vpdpwssd`, `vpdpwssds`): `rd = ra + dot(rb, rc)` per
    /// dword. The instruction accumulates into its destination, so `rd`
    /// wants `ra`'s register; the emitter copies `ra` into `rd` (through the
    /// SSE scratch register when `rd` holds `rb` or `rc`).
    VexDot { op: VnniOp, wide: bool, rd: Reg, ra: Reg, rb: Reg, rc: Reg },
    /// AVX2 gather (`vpgather{dd,dq,qd,qq}`, `vgather{dps,dpd,qps,qpd}`):
    /// `rd = src` with lane `i` replaced by `[base + idx[i] << scale + disp]`
    /// where the sign bit of `mask[i]` is set. `wide` is `VEX.L`.
    ///
    /// The hardware raises `#UD` when any two of its destination, index and
    /// mask registers are the same, and zeroes the mask register it reads.
    /// So `rd` and the mask scratch `mt` are early defs (never sharing a
    /// register with `src`, `idx`, `mask` or each other) and the emitter
    /// runs `rd = src; mt = mask; vpgather rd, [base + idx*s], mt`: no `#UD`
    /// for any allocation, and the caller's `mask` survives
    /// (`wave32_explicit_simd.lean`, `gather_alloc_safe`).
    VexGather { op: GatherOp, wide: bool, rd: Reg, src: Reg, base: Reg, idx: Reg, scale: u8, disp: i32, mask: Reg, mt: Reg },
    /// 512-bit constant. The eight words would not fit in an `MInst`:
    /// `idx` indexes `LowerCtx::consts512`. `vpxord` for zero, `vpternlogd
    /// $0xff` for all ones, a 64-byte literal otherwise.
    VConst512 { rd: Reg, idx: u32 },
    /// An `EVEX` instruction on vector registers, without a write mask: `rd`
    /// is the destination, `rm` the ModRM.rm source (the ModRM.reg source
    /// of a form that writes ModRM.rm, such as `vextracti64x4`) and `rn`
    /// the `EVEX.vvvv` source. A form without `vvvv` ignores `rn`, which
    /// the lowering sets to `rm`.
    Evex { op: &'static EvexOp, ll: VecLen, rd: Reg, rn: Reg, rm: Reg, imm: u8 },
    /// A three-operand EVEX instruction with a full-width r/m source.
    EvexBinMem { op: &'static EvexOp, ll: VecLen, rd: Reg, rn: Reg, mem: AMode },
    /// An `EVEX` instruction that also reads its destination
    /// (`vpternlog`): `rd = op(ra, rb, rc, imm)`, `rd` in `ra`'s register
    /// when the allocator can (the emitter copies `ra` otherwise).
    EvexTern { op: &'static EvexOp, ll: VecLen, rd: Reg, ra: Reg, rb: Reg, rc: Reg, imm: u8 },
    /// A unary EVEX operation with one full-width memory operand.
    EvexUnMem { op: &'static EvexOp, ll: VecLen, rd: Reg, mem: AMode },
    /// An EVEX operation that reads its destination and a memory operand:
    /// `rd = op(ra, rb, [mem], imm)`, `rd` in `ra`'s register when the
    /// allocator can (`rb`'s if `vpternlog` can swap the inputs). `bcst`:
    /// EVEX `{1toN}` broadcast of a 32/64-bit element.
    EvexTernMem { op: &'static EvexOp, ll: VecLen, rd: Reg, ra: Reg, rb: Reg, mem: AMode, bcst: bool, imm: u8 },
    /// An `EVEX` instruction with a memory operand (optionally `{1toN}` broadcast):
    /// `rd = op(rn, [mem]{1toN}, imm)` (`rn` ignored when the form has no `vvvv`).
    EvexMem { op: &'static EvexOp, ll: VecLen, rd: Reg, rn: Reg, mem: AMode, bcst: bool, imm: u8 },
    /// An `EVEX` instruction with a 4-byte (`!op.w`) or 8-byte (`op.w`) RIP-relative
    /// `{1toN}` broadcast scalar literal: `rd = op(rn, [rip+disp]{1toN})`.
    EvexPoolBcst { op: &'static EvexOp, ll: VecLen, rd: Reg, rn: Reg, bits: u64 },
    /// `vpternlog` with a 4-byte (`!op.w`) or 8-byte (`op.w`) RIP-relative
    /// `{1toN}` broadcast scalar literal as its third input `C`:
    /// `rd = op(ra, rb, [rip+disp]{1toN}, imm)`.
    EvexTernPoolBcst { op: &'static EvexOp, ll: VecLen, rd: Reg, ra: Reg, rb: Reg, bits: u64, imm: u8 },
    /// Full-width zero-masked byte permute with a known mask.
    VpermbZeroConst { rd: Reg, index: Reg, source: PermuteSrc, mask: u64 },
    /// A compare into the opmask scratch `k1` (`cmp k1, rn, rm, imm`), then
    /// each lane of `rd` all ones where `k1` is set and zero elsewhere:
    /// `to_vec` is `vpmovm2{b,w,d,q}`, or `vpternlog{d,q}` with `{k1}{z}`
    /// and `$0xff` when the function has no AVX512BW/DQ. 512-bit.
    EvexCmpVec { cmp: &'static EvexOp, to_vec: &'static EvexOp, rd: Reg, rn: Reg, rm: Reg, imm: u8 },
    /// An `EVEX` instruction that writes the opmask scratch `k1` (a compare
    /// `op k1, rn, rm, imm`, or `vpmov{b,w,d,q}2m k1, rn` which ignores
    /// `rm`) at vector length `ll`, then `kmov{kw} rd, k1`: the lane mask
    /// in a general register, zero-extended.
    EvexToGpr { op: &'static EvexOp, ll: VecLen, kw: KWidth, rd: Reg, rn: Reg, rm: Reg, imm: u8 },
    /// `kmov{kw} k1, k` (`k` a general register holding the lane mask),
    /// then `op rd{k1}, rn, rm, imm` at `ll`, the operands by role as in
    /// `MInst::Evex`; `mode` says what the lanes `k1` clears hold (`src`
    /// is read only for `KMode::Merge`). `k1` is dead after it.
    EvexK { op: &'static EvexOp, ll: VecLen, kw: KWidth, mode: KMode, k: Reg, rd: Reg, src: Reg, rn: Reg, rm: Reg, imm: u8 },
    /// `kmov{kw} k1, k`, then the masked load `op rd{k1}, [mem]`
    /// (`vmovdqu{8,16,32,64}`): the lanes `k1` clears are neither read nor
    /// able to fault, and hold `src` (`merge`) or zero (`{z}`).
    EvexMaskLoad { op: &'static EvexOp, ll: VecLen, kw: KWidth, merge: bool, k: Reg, rd: Reg, src: Reg, mem: AMode },
    /// `kmov{kw} k1, k`, then the masked store `op [mem]{k1}, rs`: the
    /// lanes `k1` clears are neither written nor able to fault.
    EvexMaskStore { op: &'static EvexOp, ll: VecLen, kw: KWidth, k: Reg, rs: Reg, mem: AMode },
    /// FMA3 ternary operation (`+fma`): `rd = op(ra, rb, rc)` (`±(ra * rb) ± rc`).
    Fma { op: FmaOp, kind: FmaKind, rd: Reg, ra: Reg, rb: Reg, rc: Reg },
    /// Destructive SSE op: rd = rn op rm.
    VAlu { op: SseOp, comm: bool, rd: Reg, rn: Reg, rm: Reg },
    /// Unsigned byte horizontal sum against a shared zero vector:
    /// `rd = (v)psadbw(rn, 0)` (reusing any known-zero XMM or `xscratch`,
    /// avoiding repeated per-use `vxorps` rematerializations; Wave 7).
    VPsadbwZero { wide256: bool, rd: Reg, rn: Reg },
    /// SSE op with unaligned memory operand: rd = op([mem]).
    VUnMem { op: SseOp, rd: Reg, mem: AMode },
    /// Destructive SSE op with an immediate: rd = op(rn, rm, imm).
    VAluImm { op: SseOp, rd: Reg, rn: Reg, rm: Reg, imm: u8 },
    /// SHA-NI `sha256rnds2 rd, rm, <xmm0>`: `rd = sha256rnds2(rn, rm, xmm0)`
    /// (`xmm0` is an implicit use).
    Sha256Rnds2 { rd: Reg, rn: Reg, rm: Reg },
    /// rd = op(rn, [mem]) (the memory operand need not be aligned only for
    /// scalar ops; packed ops are used with 16-byte aligned memory).
    VAluMem { op: SseOp, rd: Reg, rn: Reg, mem: AMode },
    /// Destructive scalar SSE op with a literal-pool memory operand:
    /// `rd = op(rn, [rip + disp32])` (`size` is 4 for f32 or 8 for f64).
    VAluPool { op: SseOp, rd: Reg, rn: Reg, bits: u64, size: u8 },
    /// Packed SSE op with a 16-byte literal-pool memory operand:
    /// `rd = op(rn, [rip + disp32])`. `wide` is the VEX.256 form, whose
    /// 32-byte literal holds `bits` in both 128-bit halves.
    VAluPoolV { op: SseOp, rd: Reg, rn: Reg, bits: [u64; 2], wide: bool },
    /// `VEX.256` op with a 32-byte literal-pool memory operand:
    /// `rd = op(rn, [rip + disp32])`. `idx` indexes `LowerCtx::consts256`,
    /// the words of the literal (low first).
    VexAluPool256 { op: SseOp, rd: Reg, rn: Reg, idx: u32 },
    /// Non-destructive: rd = op(rn).
    VUn { op: SseOp, rd: Reg, rn: Reg },
    /// Non-destructive with immediate: rd = op(rn, imm) (`pshufd`, `roundsd`).
    VUnImm { op: SseOp, rd: Reg, rn: Reg, imm: u8 },
    /// rd = rn shifted by imm (`op` is a PSHIFT group, `ext` its /n).
    VShiftImm { op: SseOp, ext: u8, rd: Reg, rn: Reg, amt: u8 },
    /// rd = rn with lane `lane` = GPR rm (`size` = log2 lane bytes).
    VInsr { size: u8, rd: Reg, rn: Reg, rm: Reg, lane: u8 },
    /// rd (GPR, zero-extended) = lane `lane` of rn.
    VExtr { size: u8, rd: Reg, rn: Reg, lane: u8 },
    /// rd (scalar f64) = high 64-bit lane of f64x2 vector rn
    /// (`unpckhpd rd, rd` when `rd == rn`, `xorps rd, rd; movhlps rd, rn`
    /// otherwise, so that it does not depend on the old `rd`).
    VExtrHiF64 { rd: Reg, rn: Reg },
    /// rd (GPR) = sign-bit mask of rn (`pmovmskb`, `movmskps`, `movmskpd`).
    VMovmsk { op: SseOp, rd: Reg, rn: Reg },
    /// rd = -rn (`abs`: |rn|).
    FNegAbs { abs: bool, sz: FSz, rd: Reg, rn: Reg },
    /// rd (early def) = copysign(rn, rm)
    FCopysign { sz: FSz, rd: Reg, rn: Reg, rm: Reg },
    /// rd (early def) = Rust `min`/`max` (NaN-ignoring, -0 < +0, or either
    /// of the two zeros with `any_zero`).
    FMinMax { max: bool, any_zero: bool, sz: FSz, rd: Reg, rn: Reg, rm: Reg },
    /// rd (early def) = round half away from zero.
    FRoundAway { sz: FSz, rd: Reg, rn: Reg },
    /// `ucomiss/ucomisd rn, rm`
    FCmp { sz: FSz, rn: Reg, rm: Reg },
    /// `ucomiss/ucomisd rn, [mem]`
    FCmpMem { sz: FSz, rn: Reg, mem: AMode },
    /// Signed int -> float (`isz` L or Q).
    IntToF { isz: Sz, fsz: FSz, rd: Reg, rn: Reg },
    /// Unsigned 64-bit int -> float.
    U64ToF { fsz: FSz, rd: Reg, rn: Reg },
    /// Saturating float -> int (NaN -> 0); `isz` L or Q.
    FToInt { signed: bool, isz: Sz, fsz: FSz, rd: Reg, rn: Reg },
    /// Native scalar float -> signed int (`cvt{,t}{ss,sd}2si`); `isz` L or Q.
    CvtFToSi { truncate: bool, isz: Sz, fsz: FSz, rd: Reg, rn: Reg },
    /// movd/movq xmm <- gpr (`sz` W, L, or Q); zeroes the rest of the register.
    GprToXmm { sz: Sz, rd: Reg, rn: Reg },
    /// movd/movq gpr <- xmm (`sz` W, L, or Q).
    XmmToGpr { sz: Sz, rd: Reg, rn: Reg },
    /// Software IEEE-754 scalar binary16 conversion (clobbers RAX, RCX, RDX, R11, and FLAGS).
    F16Cvt { kind: F16CvtKind, rd: Reg, rn: Reg },

    // ---------------------------------------------------------- atomics
    /// `lock cmpxchg [mem], rnew`: rax = expected in, old value out.
    LockCmpxchg { sz: Sz, mem: AMode, rnew: Reg },
    /// rd = old value of [mem]; [mem] += rs (`sub`: -= rs).
    LockXadd { sz: Sz, sub: bool, rd: Reg, rs: Reg, mem: AMode },
    /// rd = old value of [mem]; [mem] = rs.
    Xchg { sz: Sz, rd: Reg, rs: Reg, mem: AMode },
    /// rax (early def) = old value of [mem]; [mem] = op(old, rs), via a
    /// `cmpxchg` loop.
    AtomicRmwLoop { op: RmwOp, sz: Sz, mem: AMode, rs: Reg },
    /// Full memory barrier emitted as `lock or qword ptr [rsp], 0` (clobbers EFLAGS).
    SeqCstFence,
    /// Explicit hardware `mfence` instruction (`0F AE F0`).
    Mfence,
    /// Explicit hardware `lfence` instruction (`0F AE E8`).
    Lfence,
    /// Explicit hardware `sfence` instruction (`0F AE F8`).
    Sfence,
    /// Non-faulting cache hint: ModRM extension 0=NTA, 1=T0, 2=T1, 3=T2.
    Prefetch { hint: u8, mem: AMode },

    // -------------------------------------------------------- addresses
    SymbolAddr { rd: Reg, target: RelocTarget, offset: i32, got: bool },
    /// rax = address of the thread-local `target`.
    TlsAddr { target: RelocTarget, info: u32 },
    /// rd = fs:[0] + offset of ELF thread-local `target`: local exec (`lea`) or initial exec (`add`, sets flags).
    TlsExec { rd: Reg, target: RelocTarget, initial: bool },
    StackAddr { rd: Reg, slot: u32, off: i32 },

    // ---------------------------------------------------------- control
    Call { target: RelocTarget, info: u32 },
    /// An instruction with the register interface of a call (see
    /// `X86_INTRINSIC_PREFIX`): 0 = `cpuid`, 1 = `xgetbv`. `win64_args`:
    /// the call arguments use the Win64 ABI registers.
    RawCall { kind: u8, win64_args: bool, info: u32 },
    /// Inline `asm!` code `LowerCtx::asm[idx]` with the register interface of `info`.
    Asm { idx: u32, info: u32 },
    CallInd { rn: Reg, info: u32 },
    /// Non-tail indirect call through memory (`call qword ptr [mem]`): folds a
    /// single-use, non-volatile, same-color load directly into the call.
    CallIndMem { mem: AMode, info: u32 },
    Ret { info: u32 },
    /// Epilogue, then `jmp target`: a call in tail position.
    TailCall { target: RelocTarget, info: u32 },
    /// Epilogue, then `jmp *rn`: an indirect call in tail position.
    TailCallInd { rn: Reg, info: u32 },
    /// Epilogue, then `jmp [mem]`: an indirect call in tail position to
    /// the target a load reads, the load's one use (`jmp qword ptr [rdi]`
    /// instead of `mov rax, [rdi]; jmp rax`).
    TailCallIndMem { mem: AMode, info: u32 },
    Jump { target: u32 },
    /// Ends a block right after its call: the call returns to `normal`
    /// (a block holding the result moves) or unwinds to the landing pad
    /// `pad`. Emitted as a jump to `normal`; records the call site.
    /// `noreturn`: the call never returns (the normal edge is dead).
    Invoke { normal: u32, pad: u32, catch: bool, noreturn: bool },
    CondBr { cc: Cc, taken: u32, not_taken: u32 },
    /// Three-way branch on unsigned compare flags: `eq` if equal, `lt` if
    /// below, `gt` if above.
    CmpBr3 { eq: u32, lt: u32, gt: u32 },
    /// Indirect jump through an inline table; `idx` is in range, zero
    /// extended, and dead afterwards (the instruction overwrites it).
    JumpTable { idx: Reg, tmp: Reg, start: u32, len: u32 },
    /// rd = element `idx` (zero extended, in range) of a constant array
    /// in read-only data: `op`-sized elements of `table_values`.
    LoadTable { op: LoadOp, rd: Reg, idx: Reg, start: u32, len: u32 },
    /// `after_noreturn`: the instruction before it is a call that never
    /// returns; no code is emitted when that call is what precedes it.
    Trap { code: u16, after_noreturn: bool },
    /// Inline memcpy/memmove/memset of `len` constant bytes. For `Set`,
    /// `src` holds the byte replicated to 64 bits; for `SetZero`, `src` is unused.
    MemInline { kind: MemKind, dst: Reg, src: Reg, len: u32 },
    /// Atomic 32-byte AVX non-overlapping copy via `Frame::xscratch`
    /// (`vmovups ymm(xscratch), [src]; vmovups [dst], ymm(xscratch)`).
    /// Allocates no YMM vreg, so it is sound even when `LowerCtx::ymm == false`
    /// (`wave27_memory_avx_memops_and_copies.lean` §1 `T1_1`, §3 `T3_3`).
    MemCopy256 { dst: AMode, src: AMode },
    /// `rep movsb` (`F3 A4`, `DF = 0` per SysV/Win64 ABI): non-overlapping copy
    /// of `rcx` bytes from `[rsi]` to `[rdi]`, advancing `rdi`/`rsi` and zeroing `rcx`.
    /// Strictly for `MemOpKind::Copy`, NEVER overlapping `MemOpKind::Move`.
    RepMovsb,
    /// `rep stosb` (`F3 AA`, `DF = 0` per SysV/Win64 ABI): fill `rcx` bytes at
    /// `[rdi]` with `al`, advancing `rdi` and zeroing `rcx`.
    RepStosb,
}

const _: () = assert!(std::mem::size_of::<MInst>() <= 40);

impl MInst {
    /// Calls `f` for each register operand, in a fixed order, skipping
    /// physical registers the allocator does not manage. A def that wants
    /// to reuse an input's register comes first, that input second.
    pub fn visit_operands(&mut self, infos: &[CallInfo], f: &mut impl FnMut(&mut Reg, OperandKind)) {
        use OperandKind::*;
        let mut v = |r: &mut Reg, k: OperandKind| {
            if r.is_virtual() || is_ra_preg(r.to_preg()) {
                f(r, k)
            }
        };
        fn amode(m: &mut AMode, v: &mut dyn FnMut(&mut Reg, OperandKind)) {
            match m {
                AMode::Base { base, .. } => v(base, Use),
                AMode::Index { base, index, .. } => {
                    v(base, Use);
                    v(index, Use)
                }
                AMode::SlotIndex { index, .. } => v(index, Use),
                AMode::Slot { .. } | AMode::OutArg { .. } | AMode::InArg { .. } | AMode::Spill(_) => {}
            }
        }
        match self {
            MInst::Mov { rd, rm } => {
                v(rd, Def);
                v(rm, Use)
            }
            MInst::MovImm { rd, .. }
            | MInst::Setcc { rd, .. }
            | MInst::SbbMask { rd, .. }
            | MInst::FConst { rd, .. }
            | MInst::VConst { rd, .. }
            | MInst::VConst256 { rd, .. }
            | MInst::VConst512 { rd, .. }
            | MInst::LoadSymbol { rd, .. }
            | MInst::VexBroadcastSym { rd, .. }
            | MInst::LoadFs { rd, .. }
            | MInst::TlsLoad { rd, .. }
            | MInst::SymbolAddr { rd, .. }
            | MInst::TlsExec { rd, .. }
            | MInst::StackAddr { rd, .. } => v(rd, Def),
            MInst::Alu { rd, rn, rm, .. } | MInst::Bts { rd, rn, rm, .. } | MInst::Bmi { rd, rn, rm, .. } | MInst::Crc32 { rd, rn, rm, .. } | MInst::Cmov { rd, rn, rm, .. } | MInst::FCmov { rd, rn, rm, .. } | MInst::VAlu { rd, rn, rm, .. } | MInst::VAluImm { rd, rn, rm, .. } | MInst::VInsr { rd, rn, rm, .. } | MInst::VexAlu256 { rd, rn, rm, .. } | MInst::VexAluImm256 { rd, rn, rm, .. } | MInst::VexPtest256 { rd, rn, rm, .. } => {
                v(rd, Def);
                v(rn, Use);
                v(rm, Use)
            }
            MInst::Evex { rd, rn, rm, .. } | MInst::EvexCmpVec { rd, rn, rm, .. } | MInst::EvexToGpr { rd, rn, rm, .. } => {
                v(rd, Def);
                v(rn, Use);
                v(rm, Use)
            }
            MInst::EvexTern { rd, ra, rb, rc, .. } => {
                v(rd, Def);
                v(ra, Use);
                v(rb, Use);
                v(rc, Use)
            }
            MInst::EvexK { mode, k, rd, src, rn, rm, .. } => {
                v(rd, Def);
                if *mode == KMode::Merge {
                    v(src, Use);
                }
                v(k, Use);
                v(rn, Use);
                v(rm, Use)
            }
            MInst::EvexMaskLoad { merge, k, rd, src, mem, .. } => {
                v(rd, Def);
                if *merge {
                    v(src, Use);
                }
                v(k, Use);
                amode(mem, &mut v)
            }
            MInst::EvexMaskStore { k, rs, mem, .. } => {
                v(rs, Use);
                v(k, Use);
                amode(mem, &mut v)
            }
            MInst::VexBlendv256 { rd, rn, rm, mask, .. } | MInst::VexBlendv { rd, rn, rm, mask, .. } => {
                v(rd, Def);
                v(rn, Use);
                v(rm, Use);
                v(mask, Use)
            }
            MInst::Fma { rd, ra, rb, rc, .. } => {
                v(rd, Def);
                v(rc, Use);
                v(ra, Use);
                v(rb, Use)
            }
            MInst::VConcat { rd, lo, hi } => {
                v(rd, Def);
                v(lo, Use);
                v(hi, Use)
            }
            MInst::Sha256Rnds2 { rd, rn, rm } => {
                v(rd, Def);
                v(rn, Use);
                v(rm, Use);
                v(&mut rr(xmm(0)), Use)
            }
            MInst::AluImm { rd, rn, .. }
            | MInst::Un { rd, rn, .. }
            | MInst::ShiftImm { rd, rn, .. }
            | MInst::LeaIndex { rd, index: rn, .. }
            | MInst::BmiUn { rd, rn, .. }
            | MInst::Rorx { rd, rn, .. }
            | MInst::Ext { rd, rn, .. }
            | MInst::Bit { rd, rn, .. }
            | MInst::BitMutImm { rd, rn, .. }
            | MInst::EvexPoolBcst { rd, rn, .. }
            | MInst::FMov { rd, rn }
            | MInst::VMov { rd, rn }
            | MInst::VHalfHi { rd, rn }
            | MInst::VexUn256 { rd, rn, .. }
            | MInst::VexUnImm256 { rd, rn, .. }
            | MInst::Vcvtps2ph { rd, rn, .. }
            | MInst::VexShiftImm256 { rd, rn, .. }
            | MInst::VexMovmsk256 { rd, rn, .. }
            | MInst::VAluPool { rd, rn, .. }
            | MInst::VAluPoolV { rd, rn, .. }
            | MInst::VexAluPool256 { rd, rn, .. }
            | MInst::VPsadbwZero { rd, rn, .. }
            | MInst::VUn { rd, rn, .. }
            | MInst::VUnImm { rd, rn, .. }
            | MInst::VShiftImm { rd, rn, .. }
            | MInst::VExtr { rd, rn, .. }
            | MInst::VExtrHiF64 { rd, rn }
            | MInst::VMovmsk { rd, rn, .. }
            | MInst::FNegAbs { rd, rn, .. }
            | MInst::IntToF { rd, rn, .. }
            | MInst::U64ToF { rd, rn, .. }
            | MInst::FToInt { rd, rn, .. }
            | MInst::CvtFToSi { rd, rn, .. }
            | MInst::GprToXmm { rd, rn, .. }
            | MInst::XmmToGpr { rd, rn, .. }
            | MInst::F16Cvt { rd, rn, .. } => {
                v(rd, Def);
                v(rn, Use)
            }
            MInst::AluMem { rd, rn, mem, .. }
            | MInst::Crc32Mem { rd, rn, mem, .. }
            | MInst::VAluMem { rd, rn, mem, .. }
            | MInst::VexAluMem256 { rd, rn, mem, .. }
            | MInst::EvexMem { rd, rn, mem, .. } => {
                v(rd, Def);
                v(rn, Use);
                amode(mem, &mut v)
            }
            MInst::EvexTernPoolBcst { rd, ra, rb, .. } => {
                v(rd, Def);
                v(ra, Use);
                v(rb, Use)
            }
            MInst::VConcatMem { rd, lo, mem } => {
                v(rd, Def);
                v(lo, Use);
                amode(mem, &mut v)
            }
            MInst::VHalfHiStore { rn, mem } => {
                v(rn, Use);
                amode(mem, &mut v)
            }
            MInst::VpermbZeroConst { rd, index, source, .. } => {
                v(rd, Def);
                v(index, Use);
                match source {
                    PermuteSrc::Reg(r) => v(r, Use),
                    PermuteSrc::Mem(mem) => amode(mem, &mut v),
                }
            }
            MInst::EvexUnMem { rd, mem, .. } => {
                v(rd, Def);
                amode(mem, &mut v)
            }
            MInst::EvexBinMem { rd, rn, mem, .. } => {
                v(rd, Def);
                v(rn, Use);
                amode(mem, &mut v);
            }
            MInst::EvexTernMem { rd, ra, rb, mem, .. } => {
                v(rd, Def);
                v(ra, Use);
                v(rb, Use);
                amode(mem, &mut v)
            }
            MInst::Cmp { rn, rm, .. } | MInst::Test { rn, rm, .. } | MInst::Bt { rn, rm, .. } | MInst::FCmp { rn, rm, .. } | MInst::VTest { rn, rm, .. } => {
                v(rn, Use);
                v(rm, Use)
            }
            MInst::CmpImm { rn, .. } | MInst::TestImm { rn, .. } | MInst::BtImm { rn, .. } => v(rn, Use),
            MInst::AluMemImm { mem, .. } | MInst::BitMemImm { mem, .. } | MInst::TestMemImm { mem, .. } | MInst::CmpMemImm { mem, .. } | MInst::StoreImm { mem, .. } | MInst::Prefetch { mem, .. } => amode(mem, &mut v),
            MInst::AluMemReg { rs, mem, .. } => {
                v(rs, Use);
                amode(mem, &mut v);
            }
            MInst::CmpMem { rn, mem, .. } | MInst::CmpMemRev { mem, rm: rn, .. } | MInst::TestMem { rn, mem, .. } | MInst::FCmpMem { rn, mem, .. } => {
                v(rn, Use);
                amode(mem, &mut v)
            }
            MInst::Shift { rd, rn, .. } => {
                v(rd, Def);
                v(rn, Use);
                v(&mut rr(RCX), Use)
            }
            MInst::DoubleShift { rd, rn, rm, amt, .. } => {
                v(rd, Def);
                v(rn, Use);
                v(rm, Use);
                if amt.is_none() { v(&mut rr(RCX), Use); }
            }
            MInst::Lea { rd, mem, .. } | MInst::ImulMemImm { rd, mem, .. } | MInst::Load { rd, mem, .. } | MInst::VexBroadcastMem { rd, mem, .. } | MInst::VUnMem { rd, mem, .. } | MInst::VexUnMem256 { rd, mem, .. } => {
                v(rd, Def);
                amode(mem, &mut v)
            }
            MInst::VexMaskLoad { rd, mask, mem, .. } => {
                v(rd, Def);
                v(mask, Use);
                amode(mem, &mut v)
            }
            MInst::VexMaskStore { rs, mask, mem, .. } => {
                v(rs, Use);
                v(mask, Use);
                amode(mem, &mut v)
            }
            MInst::VexDot { rd, ra, rb, rc, .. } => {
                v(rd, Def);
                v(ra, Use);
                v(rb, Use);
                v(rc, Use)
            }
            MInst::VexGather { rd, src, base, idx, mask, mt, .. } => {
                // No reuse hint: `rd` and `mt` interfere with every input.
                v(rd, EarlyDef);
                v(mt, EarlyDef);
                v(src, Use);
                v(base, Use);
                v(idx, Use);
                v(mask, Use)
            }
            MInst::TlsStore { rs, .. } => v(rs, Use),
            MInst::Store { rs, mem, .. } => {
                v(rs, Use);
                amode(mem, &mut v)
            }
            MInst::Cqo { .. } => {
                v(&mut rr(RAX), Use);
                v(&mut rr(RDX), Def)
            }
            MInst::Div { rm, .. } => {
                v(&mut rr(RAX), Use);
                v(&mut rr(RDX), Use);
                v(rm, Use);
                v(&mut rr(RAX), Def);
                v(&mut rr(RDX), Def)
            }
            MInst::Mul1 { rm, .. } => {
                v(&mut rr(RAX), Use);
                v(rm, Use);
                v(&mut rr(RAX), Def);
                v(&mut rr(RDX), Def)
            }
            MInst::Mulx { hi, lo, rm, .. } => {
                v(hi, Def);
                if let Some(lo) = lo {
                    v(lo, Def);
                }
                v(&mut rr(RDX), Use);
                v(rm, Use)
            }
            MInst::FCopysign { rd, rn, rm, .. } | MInst::FMinMax { rd, rn, rm, .. } => {
                v(rd, EarlyDef);
                v(rn, Use);
                v(rm, Use)
            }
            MInst::FRoundAway { rd, rn, .. } => {
                v(rd, EarlyDef);
                v(rn, Use)
            }
            MInst::LockCmpxchg { mem, rnew, .. } => {
                v(&mut rr(RAX), Use);
                amode(mem, &mut v);
                v(rnew, Use);
                v(&mut rr(RAX), Def)
            }
            MInst::LockXadd { rd, rs, mem, .. } | MInst::Xchg { rd, rs, mem, .. } => {
                v(rd, Def);
                v(rs, Use);
                amode(mem, &mut v)
            }
            MInst::AtomicRmwLoop { mem, rs, .. } => {
                v(&mut rr(RAX), EarlyDef);
                amode(mem, &mut v);
                v(rs, Use)
            }
            MInst::SeqCstFence
            | MInst::Mfence
            | MInst::Lfence
            | MInst::Sfence
            | MInst::Jump { .. }
            | MInst::Invoke { .. }
            | MInst::Trap { .. }
            | MInst::CondBr { .. }
            | MInst::CmpBr3 { .. } => {}
            MInst::Call { info, .. }
            | MInst::RawCall { info, .. }
            | MInst::Asm { info, .. }
            | MInst::TlsAddr { info, .. }
            | MInst::Ret { info }
            | MInst::TailCall { info, .. } => {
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
            MInst::CallIndMem { mem, info } | MInst::TailCallIndMem { mem, info } => {
                amode(mem, &mut v);
                let ci = infos[*info as usize];
                for p in ci.uses.iter() {
                    v(&mut Reg::preg(p), Use)
                }
                for p in ci.defs.iter() {
                    v(&mut Reg::preg(p), Def)
                }
            }
            MInst::JumpTable { idx, tmp, .. } => { v(idx, Use); v(tmp, Def); }
            MInst::LoadTable { rd, idx, .. } => {
                v(rd, Def);
                v(idx, Use)
            }
            MInst::MemInline { kind: MemKind::SetZero, dst, .. } => {
                v(dst, Use);
            }
            MInst::MemInline { dst, src, .. } => {
                v(dst, Use);
                v(src, Use)
            }
            MInst::MemCopy256 { dst, src } => {
                amode(dst, &mut v);
                amode(src, &mut v);
            }
            MInst::RepMovsb => {
                v(&mut rr(RDI), Use);
                v(&mut rr(RSI), Use);
                v(&mut rr(RCX), Use);
                v(&mut rr(RDI), Def);
                v(&mut rr(RSI), Def);
                v(&mut rr(RCX), Def);
            }
            MInst::RepStosb => {
                v(&mut rr(RDI), Use);
                v(&mut rr(RAX), Use);
                v(&mut rr(RCX), Use);
                v(&mut rr(RDI), Def);
                v(&mut rr(RCX), Def);
            }
        }
    }

    pub fn is_move(&self) -> bool {
        self.copy_regs().is_some()
    }

    pub(crate) fn copy_regs(&self) -> Option<(Reg, Reg)> {
        match *self {
            MInst::Mov { rd, rm } => Some((rd, rm)),
            MInst::FMov { rd, rn } | MInst::VMov { rd, rn } => Some((rd, rn)),
            _ => None,
        }
    }

    /// Two-address instruction: the def (first operand) should share the
    /// register of the first input (second operand).
    pub fn wants_reuse(&self) -> bool {
        self.wants_reuse_for(false)
    }

    /// Two-address reuse hint parameterized by `avx`: under AVX (`avx == true`),
    /// true 3-operand non-destructive VEX instructions (`VAlu`, `VAluImm`,
    /// `VAluMem`, `VAluPool`, `VAluPoolV { wide: false }`, `VShiftImm`, `VInsr`,
    /// `FNegAbs`) do not require `rd == rn` (`gap_closure_proofs.lean` §2),
    /// letting regalloc coalesce directly with loop-carried phi registers.
    pub fn wants_reuse_for(&self, avx: bool) -> bool {
        use crate::emit::{Vex128Kind, vex128_kind};
        match *self {
            MInst::Alu { .. }
            | MInst::Bts { .. }
            | MInst::AluImm { .. }
            | MInst::AluMem { .. }
            | MInst::Crc32 { .. }
            | MInst::Crc32Mem { .. }
            | MInst::Un { .. }
            | MInst::Shift { .. }
            | MInst::ShiftImm { .. }
            | MInst::BitMutImm { .. }
            | MInst::DoubleShift { .. }
            | MInst::Cmov { .. }
            | MInst::FCmov { .. }
            | MInst::Sha256Rnds2 { .. }
            | MInst::Fma { .. }
            | MInst::EvexTern { .. }
            | MInst::EvexTernMem { .. }
            | MInst::EvexTernPoolBcst { .. }
            | MInst::EvexK { mode: KMode::Merge, .. }
            | MInst::EvexMaskLoad { merge: true, .. }
            | MInst::VexDot { .. } => true,
            MInst::VAlu { op, .. } => {
                !(avx && matches!(vex128_kind(op), Some(Vex128Kind::V3 | Vex128Kind::V2MemOnly)))
            }
            MInst::VAluImm { op, .. }
            | MInst::VAluMem { op, .. }
            | MInst::VAluPool { op, .. }
            | MInst::VAluPoolV { op, wide: false, .. } => {
                !(avx && vex128_kind(op) == Some(Vex128Kind::V3))
            }
            MInst::VShiftImm { .. } | MInst::VInsr { .. } | MInst::FNegAbs { .. } => !avx,
            _ => false,
        }
    }

    /// With [`MInst::wants_reuse`]: `rd` may take `rm`'s register as well
    /// as `rn`'s, because the emitter then swaps the inputs (`op rd, rn`).
    pub fn reuse_commutes(&self) -> bool {
        match self {
            MInst::Alu { op, .. } => op.commutes(),
            MInst::VAlu { comm, .. } => *comm,
            // `cmov` inverts its condition when `rd` holds `rn`.
            MInst::Cmov { cc, .. } => !matches!(cc, Cc::FEq | Cc::FNe),
            // `fcmov` skips its initial move when `rd` holds `rm`, inverting `cc`
            // (`jump_if8` is an exact complement for all `Cc`, including `FEq`/`FNe`).
            MInst::FCmov { .. } => true,
            // `vpternlog` permutes its truth table (`tern_permute`) when
            // `rd` holds another input, and `vpermi2*` becomes `vpermt2*`
            // when `rd` holds the first table. (`vpmadd52*` reads a
            // different operand from its destination.)
            MInst::EvexTern { op, .. } => is_ternlog(op) || fma213(op).is_some() || permt2(op).is_some(),
            MInst::EvexTernMem { op, .. } => is_ternlog(op),
            MInst::EvexTernPoolBcst { .. } => true,
            _ => false,
        }
    }

    pub fn clobbers(&self, infos: &[CallInfo]) -> Option<PRegSet> {
        match self {
            MInst::Call { info, .. }
            | MInst::RawCall { info, .. }
            | MInst::Asm { info, .. }
            | MInst::CallInd { info, .. }
            | MInst::CallIndMem { info, .. }
            | MInst::TlsAddr { info, .. } => {
                Some(infos[*info as usize].clobbers)
            }
            MInst::F16Cvt { .. } => Some(PRegSet::EMPTY.with(RAX).with(RCX).with(RDX)),
            _ => None,
        }
    }

    /// Reads the condition flags set by an earlier instruction.
    pub fn reads_flags(&self) -> bool {
        matches!(
            self,
            MInst::Setcc { .. }
                | MInst::SbbMask { .. }
                | MInst::Cmov { .. }
                | MInst::FCmov { .. }
                | MInst::CondBr { .. }
                | MInst::CmpBr3 { .. }
                | MInst::Alu { op: AluOp::Adc | AluOp::Sbb, .. }
                | MInst::AluImm { op: AluOp::Adc | AluOp::Sbb, .. }
        )
    }

    /// Leaves the condition flags untouched (so a flag-setting instruction
    /// before it still reaches a reader after it).
    pub fn keeps_flags(&self) -> bool {
        // The compound float predicate combines two SETcc bytes with AND/OR.
        if matches!(self, MInst::Setcc { cc: Cc::FEq | Cc::FNe, .. }) {
            return false;
        }
        matches!(
            self,
            MInst::Mov { .. }
                | MInst::MovImm { .. }
                | MInst::Lea { .. }
                | MInst::LeaIndex { .. }
                | MInst::Ext { .. }
                | MInst::LoadSymbol { .. }
                | MInst::LoadFs { .. }
                | MInst::TlsLoad { .. }
                | MInst::TlsStore { .. }
                | MInst::LoadTable { .. }
                | MInst::Load { .. }
                | MInst::Store { .. }
                | MInst::StoreImm { .. }
                | MInst::MemCopy256 { .. }
                | MInst::RepMovsb
                | MInst::RepStosb
                | MInst::Prefetch { .. }
                | MInst::Setcc { .. }
                | MInst::Cmov { .. }
                | MInst::FCmov { .. }
                | MInst::FMov { .. }
                | MInst::VMov { .. }
                | MInst::FConst { .. }
                | MInst::VConst { .. }
                | MInst::VConst256 { .. }
                | MInst::VConst512 { .. }
                | MInst::Evex { .. }
                | MInst::EvexBinMem { .. }
                | MInst::EvexTern { .. }
                | MInst::EvexTernMem { .. }
                | MInst::EvexMem { .. }
                | MInst::EvexPoolBcst { .. }
                | MInst::EvexTernPoolBcst { .. }
                | MInst::VpermbZeroConst { .. }
                | MInst::EvexUnMem { .. }
                | MInst::EvexCmpVec { .. }
                | MInst::EvexToGpr { .. }
                | MInst::EvexK { .. }
                | MInst::EvexMaskLoad { .. }
                | MInst::EvexMaskStore { .. }
                | MInst::VConcat { .. }
                | MInst::VConcatMem { .. }
                | MInst::VHalfHi { .. }
                | MInst::VHalfHiStore { .. }
                | MInst::VexAlu256 { .. }
                | MInst::VPsadbwZero { .. }
                | MInst::VexAluMem256 { .. }
                | MInst::VexAluImm256 { .. }
                | MInst::VexUn256 { .. }
                | MInst::VexUnMem256 { .. }
                | MInst::VUnMem { .. }
                | MInst::VexUnImm256 { .. }
                | MInst::Vcvtps2ph { .. }
                | MInst::VexShiftImm256 { .. }
                | MInst::VexBlendv256 { .. }
                | MInst::VexBlendv { .. }
                | MInst::VexMovmsk256 { .. }
                | MInst::VexBroadcastMem { .. }
                | MInst::VexBroadcastSym { .. }
                | MInst::VexMaskLoad { .. }
                | MInst::VexMaskStore { .. }
                | MInst::VexDot { .. }
                | MInst::VexGather { .. }
                | MInst::Fma { .. }
                | MInst::SymbolAddr { .. }
                | MInst::TlsExec { initial: false, .. }
                | MInst::StackAddr { .. }
                | MInst::GprToXmm { .. }
                | MInst::XmmToGpr { .. }
                | MInst::Bmi { op: BmiOp::Pdep | BmiOp::Pext | BmiOp::Shlx | BmiOp::Shrx | BmiOp::Sarx, .. }
                | MInst::Rorx { .. }
                | MInst::Mulx { .. }
                | MInst::Crc32 { .. }
                | MInst::Crc32Mem { .. }
                | MInst::Sha256Rnds2 { .. }
        )
    }
}

/// `vpternlogd` or `vpternlogq`: a truth table of its three inputs, which
/// [`tern_permute`] can take in any order.
pub fn is_ternlog(op: &crate::evex::EvexOp) -> bool {
    op.name == crate::evex::VPTERNLOGQ.name || op.name == crate::evex::VPTERNLOGD.name
}

/// The `vfmadd213` form of a `vfmadd231` row, which `MInst::EvexTern` uses
/// when its result takes the register of a factor instead of the addend:
/// `vfmadd231 d, a, b` is `d = a * b + d` and `vfmadd213 d, a, b` is
/// `d = a * d + b`, the same product either way.
pub fn fma213(op: &crate::evex::EvexOp) -> Option<&'static crate::evex::EvexOp> {
    use crate::evex::*;
    const PAIRS: [(&EvexOp, &EvexOp); 8] = [
        (&VFMADD231PS, &VFMADD213PS),
        (&VFMADD231PD, &VFMADD213PD),
        (&VFMSUB231PS, &VFMSUB213PS),
        (&VFMSUB231PD, &VFMSUB213PD),
        (&VFNMADD231PS, &VFNMADD213PS),
        (&VFNMADD231PD, &VFNMADD213PD),
        (&VFNMSUB231PS, &VFNMSUB213PS),
        (&VFNMSUB231PD, &VFNMSUB213PD),
    ];
    PAIRS.iter().find(|(a, _)| a.name == op.name).map(|&(_, b)| b)
}

/// The `vpermt2*` form of a `vpermi2*` row, which `MInst::EvexTern` uses
/// when its result takes the first table instead of the index. `vpermi2*`
/// overwrites the index (`rd` = index, `vvvv` = first table, `rm` = second)
/// and `vpermt2*` overwrites the first table (`rd` = first table, `vvvv` =
/// index, `rm` = second): the same permute with the two-address operand
/// swapped.
pub fn permt2(op: &crate::evex::EvexOp) -> Option<&'static crate::evex::EvexOp> {
    use crate::evex::*;
    const PAIRS: [(&EvexOp, &EvexOp); 6] = [
        (&VPERMI2B, &VPERMT2B),
        (&VPERMI2W, &VPERMT2W),
        (&VPERMI2D, &VPERMT2D),
        (&VPERMI2Q, &VPERMT2Q),
        (&VPERMI2PS, &VPERMT2PS),
        (&VPERMI2PD, &VPERMT2PD),
    ];
    PAIRS.iter().find(|(a, _)| a.name == op.name).map(|&(_, b)| b)
}

/// The `vpternlog` immediate that computes `imm`'s function of the inputs
/// `(a, b, c)` when they are given in the order `order` names (`order[k]` is
/// the original index, 0 for `a`, of the new input `k`). Bit `a << 2 | b << 1
/// | c` of an immediate is the result for those input bits; `a` is the input
/// that `vpternlog` reads from its destination.
pub fn tern_permute(imm: u8, order: [usize; 3]) -> u8 {
    let mut out = 0u8;
    for i in 0..8usize {
        let new = [(i >> 2) & 1, (i >> 1) & 1, i & 1];
        let mut old = [0usize; 3];
        for k in 0..3 {
            old[order[k]] = new[k];
        }
        let j = old[0] << 2 | old[1] << 1 | old[2];
        out |= ((imm >> j) & 1) << i;
    }
    out
}

#[cfg(test)]
mod tern_tests {
    use super::tern_permute;

    /// The truth table `imm` of inputs `(a, b, c)` (bit `a << 2 | b << 1 | c`).
    fn eval(imm: u8, a: usize, b: usize, c: usize) -> u8 {
        (imm >> (a << 2 | b << 1 | c)) & 1
    }

    /// For every table and every order of the inputs, the permuted table
    /// of the reordered inputs computes what the table did.
    #[test]
    fn tern_permute_computes_the_same_function_of_reordered_inputs() {
        let orders = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
        for imm in 0..=255u8 {
            for order in orders {
                let p = tern_permute(imm, order);
                for bits in 0..8usize {
                    let old = [(bits >> 2) & 1, (bits >> 1) & 1, bits & 1];
                    // New operand `k` is old operand `order[k]`.
                    let new = [old[order[0]], old[order[1]], old[order[2]]];
                    assert_eq!(eval(p, new[0], new[1], new[2]), eval(imm, old[0], old[1], old[2]), "{imm:#x} {order:?}");
                }
            }
            assert_eq!(tern_permute(imm, [0, 1, 2]), imm);
        }
    }
}
