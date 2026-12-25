//! x86-64 instruction encoding primitives: legacy prefix, REX, VEX, EVEX,
//! opcode, ModRM, SIB, displacement, immediate.
//!
//! Registers are hardware numbers: 0-15 for the legacy, REX and VEX forms,
//! 0-31 for the SIMD registers of the EVEX forms. An opcode is a `u32`
//! holding its bytes big-endian with the escapes included: `0x89`, `0x0FAF`,
//! `0x0F3840`.

/// "No register" marker for [`Mem::base`] (RIP-relative) and [`Mem::index`].
pub const NONE: u8 = 0xff;

/// A memory operand `[base + index << shift + disp]`; `base == NONE` is
/// `[rip + disp32]`.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct Mem {
    pub base: u8,
    pub index: u8,
    pub shift: u8,
    pub disp: i32,
}

impl Mem {
    #[inline]
    pub fn base(base: u8, disp: i32) -> Mem {
        Mem { base, index: NONE, shift: 0, disp }
    }
    #[inline]
    pub fn rip() -> Mem {
        Mem { base: NONE, index: NONE, shift: 0, disp: 0 }
    }
    pub fn uses(&self, r: u8) -> bool {
        self.base == r || self.index == r
    }
    /// Canonicalize `[rbp/r13 + idx]` (with `shift == 0`, `disp == 0`, and
    /// `idx` not `rbp`/`r13`/`rsp`) to `[idx + rbp/r13]`: omits the mandatory
    /// `disp8 = 0` byte on `rbp`/`r13` base and keeps `LEA` 1-cycle fast.
    #[inline]
    pub fn canonicalize(mut self) -> Mem {
        if self.base != NONE
            && self.index != NONE
            && self.shift == 0
            && self.disp == 0
            && (self.base & 7) == 5
            && (self.index & 7) != 5
            && self.index != 4
        {
            std::mem::swap(&mut self.base, &mut self.index);
        }
        self
    }
}

#[inline]
fn put_opc(code: &mut Vec<u8>, opc: u32) {
    if opc > 0xffff {
        code.push((opc >> 16) as u8);
    }
    if opc > 0xff {
        code.push((opc >> 8) as u8);
    }
    code.push(opc as u8);
}

/// Register-register form: ModRM.reg = `reg`, ModRM.rm = `rm`. `pfx` is a
/// mandatory/operand-size prefix (0 for none), `w` is REX.W. `byte` forces
/// a REX prefix when an operand is one of spl/bpl/sil/dil: bit 0 says
/// `reg` is a byte register, bit 1 says `rm` is.
pub fn rr(code: &mut Vec<u8>, pfx: u8, w: bool, opc: u32, reg: u8, rm: u8, byte: u8) {
    if pfx != 0 {
        code.push(pfx);
    }
    let rex = 0x40 | (w as u8) << 3 | (reg >> 3) << 2 | (rm >> 3);
    let force = (byte & 1 != 0 && (4..8).contains(&reg)) || (byte & 2 != 0 && (4..8).contains(&rm));
    if rex != 0x40 || force {
        code.push(rex);
    }
    put_opc(code, opc);
    code.push(0xC0 | (reg & 7) << 3 | (rm & 7));
}

/// Register-memory form: ModRM.reg = `reg`, r/m = `m`. Returns the offset
/// of the 32-bit displacement for RIP-relative operands (to be patched or
/// relocated), 0 otherwise. `byte`: `reg` is a byte register.
pub fn rm(code: &mut Vec<u8>, pfx: u8, w: bool, opc: u32, reg: u8, m: Mem, byte: bool) -> usize {
    let m = m.canonicalize();
    if pfx != 0 {
        code.push(pfx);
    }
    let (b, x) = (if m.base == NONE { 0 } else { m.base >> 3 }, if m.index == NONE { 0 } else { m.index >> 3 });
    let rex = 0x40 | (w as u8) << 3 | (reg >> 3) << 2 | x << 1 | b;
    if rex != 0x40 || (byte && (4..8).contains(&reg)) {
        code.push(rex);
    }
    put_opc(code, opc);
    modrm_mem(code, reg, m)
}

#[inline]
fn modrm_mem(code: &mut Vec<u8>, reg: u8, m: Mem) -> usize {
    modrm_mem_scaled(code, reg, m, 1)
}

/// ModRM, SIB and displacement of a memory operand whose one-byte
/// displacement counts in units of `n` bytes: 1 for the legacy and VEX
/// forms, the tuple size for EVEX (`disp8*N`). The one-byte form is used
/// only for a displacement that is a multiple of `n` whose quotient fits
/// in `i8`; any other displacement takes four bytes.
fn modrm_mem_scaled(code: &mut Vec<u8>, reg: u8, m: Mem, n: i32) -> usize {
    debug_assert!(n > 0);
    let r = (reg & 7) << 3;
    if m.base == NONE {
        code.push(r | 5);
        let at = code.len();
        code.extend_from_slice(&m.disp.to_le_bytes());
        return at;
    }
    let base = m.base & 7;
    let md = if m.disp == 0 && base != 5 {
        0
    } else if m.disp % n == 0 && (-128..=127).contains(&(m.disp / n)) {
        1
    } else {
        2
    };
    if m.index != NONE || base == 4 {
        debug_assert!(m.index != 4, "rsp cannot be an index register");
        code.push(md << 6 | r | 4);
        let idx = if m.index == NONE { 4 } else { m.index & 7 };
        code.push(m.shift << 6 | idx << 3 | base);
    } else {
        code.push(md << 6 | r | base);
    }
    match md {
        1 => code.push((m.disp / n) as u8),
        2 => code.extend_from_slice(&m.disp.to_le_bytes()),
        _ => {}
    }
    0
}

/// VEX opcode map (`mmmmm` field of 3-byte VEX).
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum VexMap {
    /// `0F`
    Of = 1,
    /// `0F 38`
    Of38 = 2,
    /// `0F 3A`
    Of3a = 3,
}

impl VexMap {
    #[inline]
    pub const fn from_u8(m: u8) -> Self {
        match m {
            1 => VexMap::Of,
            2 => VexMap::Of38,
            3 => VexMap::Of3a,
            _ => panic!("invalid VEX map"),
        }
    }
}

/// VEX implied mandatory SIMD prefix (`pp` field).
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum VexPp {
    None = 0,
    P66 = 1,
    PF3 = 2,
    PF2 = 3,
}

impl VexPp {
    #[inline]
    pub const fn from_pfx(pfx: u8) -> Self {
        match pfx {
            0x66 => VexPp::P66,
            0xF3 => VexPp::PF3,
            0xF2 => VexPp::PF2,
            _ => VexPp::None,
        }
    }

    #[inline]
    pub const fn from_u8(pp: u8) -> Self {
        match pp {
            0 => VexPp::None,
            1 => VexPp::P66,
            2 => VexPp::PF3,
            3 => VexPp::PF2,
            _ => panic!("invalid VEX pp"),
        }
    }
}

/// Emits a 2-byte (`0xC5`) or 3-byte (`0xC4`) VEX prefix followed by the
/// 1-byte opcode `op`.
///
/// Chooses the 2-byte form whenever `map == 0F`, `w == false`, and neither
/// `rm` nor `index` requires bit 3 (`< 8`). Pass `vvvv = 0` when `VEX.vvvv`
/// is unused (encodes as `1111b`). For RIP-relative operands (`Mem::base ==
/// NONE`), pass `rm = 0` and `index = 0`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn vex_prefix(
    code: &mut Vec<u8>,
    map: VexMap,
    pp: VexPp,
    w: bool,
    l: bool,
    reg: u8,
    vvvv: u8,
    rm: u8,
    index: u8,
    op: u8,
) {
    debug_assert!(reg < 16 && vvvv < 16 && rm < 16 && index < 16);
    let r = (!reg & 8) << 4;
    let b2 = ((w as u8) << 7) | ((!vvvv & 15) << 3) | ((l as u8) << 2) | (pp as u8);
    if map == VexMap::Of && !w && rm < 8 && index < 8 {
        code.extend_from_slice(&[0xC5, r | b2, op]);
    } else {
        let b1 = r | ((!index & 8) << 3) | ((!rm & 8) << 2) | (map as u8);
        code.extend_from_slice(&[0xC4, b1, b2, op]);
    }
}

/// Unified VEX register-register form: `ModRM.reg = reg`, `VEX.vvvv = vvvv`, `ModRM.rm = rm`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn vex_rr(code: &mut Vec<u8>, map: VexMap, pp: VexPp, w: bool, l: bool, op: u8, reg: u8, vvvv: u8, rm: u8) {
    vex_prefix(code, map, pp, w, l, reg, vvvv, rm, 0, op);
    code.push(0xC0 | ((reg & 7) << 3) | (rm & 7));
}

/// Unified VEX register-memory form: `ModRM.reg = reg`, `VEX.vvvv = vvvv`, `ModRM.rm = mem`.
/// Returns the byte offset of the 32-bit displacement for RIP-relative operands
/// (`mem.base == NONE`), or `0` otherwise.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn vex_rm(code: &mut Vec<u8>, map: VexMap, pp: VexPp, w: bool, l: bool, op: u8, reg: u8, vvvv: u8, mem: Mem) -> usize {
    let mem = mem.canonicalize();
    let base = if mem.base == NONE { 0 } else { mem.base };
    let index = if mem.index == NONE { 0 } else { mem.index };
    vex_prefix(code, map, pp, w, l, reg, vvvv, base, index, op);
    modrm_mem(code, reg, mem)
}

/// VEX form with a VSIB memory operand `[base + vindex*2^shift + disp]`, the
/// addressing of the AVX2 gathers: `ModRM.reg = reg`, `VEX.vvvv = vvvv`,
/// `ModRM.rm = 100` with a SIB byte whose index field names the vector
/// register `vindex` (`xmm`/`ymm`, 0-15, extended by `VEX.X`).
///
/// A SIB byte is always present (VSIB has no SIB-less form). `base` is a
/// general register: `rbp`/`r13` take a displacement byte even at zero
/// (`mod = 00` with base `101` would mean "no base"). There is no
/// RIP-relative form.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn vex_vsib(
    code: &mut Vec<u8>,
    map: VexMap,
    pp: VexPp,
    w: bool,
    l: bool,
    op: u8,
    reg: u8,
    vvvv: u8,
    base: u8,
    vindex: u8,
    shift: u8,
    disp: i32,
) {
    debug_assert!(base < 16 && vindex < 16 && shift < 4);
    // The 3-byte prefix: the 2-byte form cannot encode map 0F38 or `VEX.X`.
    let r = (!reg & 8) << 4;
    let b1 = r | ((!vindex & 8) << 3) | ((!base & 8) << 2) | (map as u8);
    let b2 = ((w as u8) << 7) | ((!vvvv & 15) << 3) | ((l as u8) << 2) | (pp as u8);
    code.extend_from_slice(&[0xC4, b1, b2, op]);
    let md: u8 = if disp == 0 && (base & 7) != 5 {
        0
    } else if (-128..=127).contains(&disp) {
        1
    } else {
        2
    };
    code.push(md << 6 | (reg & 7) << 3 | 4);
    code.push(shift << 6 | (vindex & 7) << 3 | (base & 7));
    match md {
        1 => code.push(disp as u8),
        2 => code.extend_from_slice(&disp.to_le_bytes()),
        _ => {}
    }
}


/// VEX register-register form with an `is4` 4th register operand in bits `[7:4]`
/// of the trailing immediate byte (e.g. `vblendvps`/`vblendvpd`/`vpblendvb`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn vex_rr_is4(code: &mut Vec<u8>, map: VexMap, pp: VexPp, w: bool, l: bool, op: u8, reg: u8, vvvv: u8, rm: u8, is4: u8) {
    debug_assert!(is4 < 16);
    vex_rr(code, map, pp, w, l, op, reg, vvvv, rm);
    code.push(is4 << 4);
}

/// VEX register-memory form with an `is4` 4th register operand in bits `[7:4]`
/// of the trailing immediate byte.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn vex_rm_is4(code: &mut Vec<u8>, map: VexMap, pp: VexPp, w: bool, l: bool, op: u8, reg: u8, vvvv: u8, mem: Mem, is4: u8) -> usize {
    debug_assert!(is4 < 16);
    let at = vex_rm(code, map, pp, w, l, op, reg, vvvv, mem);
    code.push(is4 << 4);
    at
}

/// Emits `vzeroupper` (`C5 F8 77`).
#[inline]
pub fn vzeroupper(code: &mut Vec<u8>) {
    code.extend_from_slice(&[0xC5, 0xF8, 0x77]);
}

// ---------------------------------------------------------------- EVEX
//
// The four-byte prefix, then one opcode byte, ModRM, SIB, displacement and
// an optional immediate byte:
//
// ```text
// 62
// P0 = R' X' B' R4' 0 m m m    (R', X', B', R4' inverted; mmm = opcode map)
// P1 = W  v' v' v' v' 1 p p    (vvvv inverted; pp = mandatory prefix)
// P2 = z  L' L  b  V4' a a a   (V4' inverted; aaa = opmask register)
// ```
//
// `R4'` and `V4'` are bit 4 of ModRM.reg and of `vvvv`. Bit 4 of a register
// in ModRM.rm travels in `X'`, which a memory operand uses for bit 3 of its
// index register instead.

/// EVEX vector length (`L'L`).
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
#[repr(u8)]
pub enum VecLen {
    /// 128 bits, `xmm`.
    L128 = 0,
    /// 256 bits, `ymm`.
    L256 = 1,
    /// 512 bits, `zmm`.
    L512 = 2,
}

impl VecLen {
    pub const ALL: [VecLen; 3] = [VecLen::L128, VecLen::L256, VecLen::L512];

    #[inline]
    pub const fn bits(self) -> u32 {
        128 << self as u32
    }
    #[inline]
    pub const fn bytes(self) -> u32 {
        16 << self as u32
    }
    /// The length of a vector of `bits` bits.
    pub const fn from_bits(bits: u32) -> Option<VecLen> {
        match bits {
            128 => Some(VecLen::L128),
            256 => Some(VecLen::L256),
            512 => Some(VecLen::L512),
            _ => None,
        }
    }
}

/// EVEX write mask: the opmask register `k1..k7` that selects the lanes an
/// instruction writes, and what happens to the others. `k0` cannot be a
/// write mask: its number encodes "no masking".
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub struct Mask {
    /// Opmask register number (`aaa`), 0 for no masking.
    pub k: u8,
    /// Zero the lanes the mask leaves out (`{z}`) instead of keeping them.
    pub zeroing: bool,
}

impl Mask {
    /// No masking: every lane is written.
    pub const NONE: Mask = Mask { k: 0, zeroing: false };

    /// `{k}`: lanes the mask leaves out keep their value.
    #[inline]
    pub const fn merge(k: u8) -> Mask {
        Mask { k, zeroing: false }
    }
    /// `{k}{z}`: lanes the mask leaves out are zeroed.
    #[inline]
    pub const fn zero(k: u8) -> Mask {
        Mask { k, zeroing: true }
    }
}

/// What ModRM.rm addresses, for the register-extension bits of an EVEX prefix.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum EvexRm {
    /// A register, 0-31.
    Reg(u8),
    /// A memory operand: its base and index registers (0-15, 0 if absent).
    Mem { base: u8, index: u8 },
}

/// Emits the four-byte EVEX prefix followed by the one-byte opcode `op`.
///
/// `reg` and `vvvv` are five-bit register numbers; pass `vvvv = 0` when the
/// instruction has no such operand (it encodes as all ones). `b` is the
/// broadcast bit for a memory operand (`{1toN}`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn evex_prefix(
    code: &mut Vec<u8>,
    map: VexMap,
    pp: VexPp,
    w: bool,
    ll: VecLen,
    reg: u8,
    vvvv: u8,
    rm: EvexRm,
    mask: Mask,
    b: bool,
    op: u8,
) {
    // Checked in release builds too: a register number past its field
    // would spill into the neighbouring prefix bits.
    assert!(reg < 32 && vvvv < 32 && mask.k < 8, "EVEX operand out of range");
    assert!(mask.k != 0 || !mask.zeroing, "zeroing needs a write mask");
    // The extension bits of ModRM.rm: B is bit 3, X is bit 4 of a register
    // or bit 3 of a memory operand's index.
    let (x, bb) = match rm {
        EvexRm::Reg(r) => {
            assert!(r < 32, "EVEX rm register out of range");
            (r >> 4 & 1, r >> 3 & 1)
        }
        EvexRm::Mem { base, index } => {
            assert!(base < 16 && index < 16, "EVEX base or index register out of range");
            (index >> 3, base >> 3)
        }
    };
    let p0 = ((!reg & 8) << 4) | ((x ^ 1) << 6) | ((bb ^ 1) << 5) | (!reg & 16) | (map as u8);
    let p1 = ((w as u8) << 7) | ((!vvvv & 15) << 3) | 4 | (pp as u8);
    let p2 = ((mask.zeroing as u8) << 7) | ((ll as u8) << 5) | ((b as u8) << 4) | ((!vvvv & 16) >> 1) | mask.k;
    code.extend_from_slice(&[0x62, p0, p1, p2, op]);
}

/// EVEX register-register form: `ModRM.reg = reg`, `EVEX.vvvv = vvvv`,
/// `ModRM.rm = rm`, all five-bit register numbers.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn evex_rr(code: &mut Vec<u8>, map: VexMap, pp: VexPp, w: bool, ll: VecLen, op: u8, reg: u8, vvvv: u8, rm: u8, mask: Mask) {
    evex_prefix(code, map, pp, w, ll, reg, vvvv, EvexRm::Reg(rm), mask, false, op);
    code.push(0xC0 | ((reg & 7) << 3) | (rm & 7));
}

/// [`evex_rr`] followed by an immediate byte.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn evex_rr_imm8(
    code: &mut Vec<u8>,
    map: VexMap,
    pp: VexPp,
    w: bool,
    ll: VecLen,
    op: u8,
    reg: u8,
    vvvv: u8,
    rm: u8,
    mask: Mask,
    imm: u8,
) {
    evex_rr(code, map, pp, w, ll, op, reg, vvvv, rm, mask);
    code.push(imm);
}

/// EVEX register-memory form: `ModRM.reg = reg`, `EVEX.vvvv = vvvv`,
/// `ModRM.rm = mem`. `n` is the instruction's `disp8*N` scale: the size in
/// bytes of the memory operand's tuple, or of one element when `bcst`
/// broadcasts it (`{1toN}`).
///
/// Returns the byte offset of the 32-bit displacement for RIP-relative
/// operands (`mem.base == NONE`), or `0` otherwise.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn evex_rm(
    code: &mut Vec<u8>,
    map: VexMap,
    pp: VexPp,
    w: bool,
    ll: VecLen,
    op: u8,
    reg: u8,
    vvvv: u8,
    mem: Mem,
    n: u32,
    mask: Mask,
    bcst: bool,
) -> usize {
    let mem = mem.canonicalize();
    let base = if mem.base == NONE { 0 } else { mem.base };
    let index = if mem.index == NONE { 0 } else { mem.index };
    evex_prefix(code, map, pp, w, ll, reg, vvvv, EvexRm::Mem { base, index }, mask, bcst, op);
    modrm_mem_scaled(code, reg, mem, n as i32)
}

/// [`evex_rm`] followed by an immediate byte.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn evex_rm_imm8(
    code: &mut Vec<u8>,
    map: VexMap,
    pp: VexPp,
    w: bool,
    ll: VecLen,
    op: u8,
    reg: u8,
    vvvv: u8,
    mem: Mem,
    n: u32,
    mask: Mask,
    bcst: bool,
    imm: u8,
) -> usize {
    let at = evex_rm(code, map, pp, w, ll, op, reg, vvvv, mem, n, mask, bcst);
    code.push(imm);
    at
}

// ------------------------------------------------------ opmask registers
//
// The instructions on `k0..k7` alone are VEX-encoded. Their width suffix
// picks the prefix and `VEX.W`, and the feature they need: `w` is AVX512F,
// `b` AVX512DQ, `d` and `q` AVX512BW.

/// Width of an opmask instruction: the `b`/`w`/`d`/`q` mnemonic suffix.
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum KWidth {
    /// 8 bits (AVX512DQ).
    B,
    /// 16 bits (AVX512F).
    W,
    /// 32 bits (AVX512BW).
    D,
    /// 64 bits (AVX512BW).
    Q,
}

impl KWidth {
    pub const ALL: [KWidth; 4] = [KWidth::B, KWidth::W, KWidth::D, KWidth::Q];

    #[inline]
    pub const fn bits(self) -> u32 {
        match self {
            KWidth::B => 8,
            KWidth::W => 16,
            KWidth::D => 32,
            KWidth::Q => 64,
        }
    }
    /// `pp` and `W` of the forms between opmask registers and memory.
    #[inline]
    const fn kk(self) -> (VexPp, bool) {
        match self {
            KWidth::B => (VexPp::P66, false),
            KWidth::W => (VexPp::None, false),
            KWidth::D => (VexPp::P66, true),
            KWidth::Q => (VexPp::None, true),
        }
    }
    /// `pp` and `W` of the forms that move to or from a general register.
    #[inline]
    const fn kg(self) -> (VexPp, bool) {
        match self {
            KWidth::B => (VexPp::P66, false),
            KWidth::W => (VexPp::None, false),
            KWidth::D => (VexPp::PF2, false),
            KWidth::Q => (VexPp::PF2, true),
        }
    }
}

/// `kmov{b,w,d,q} dst, src` between two opmask registers.
pub fn kmov_kk(code: &mut Vec<u8>, width: KWidth, dst: u8, src: u8) {
    assert!(dst < 8 && src < 8, "opmask operand out of range");
    let (pp, w) = width.kk();
    vex_rr(code, VexMap::Of, pp, w, false, 0x90, dst, 0, src);
}

/// `kmov{b,w,d,q} k, [mem]`. Returns the displacement offset like [`vex_rm`].
pub fn kmov_km(code: &mut Vec<u8>, width: KWidth, k: u8, mem: Mem) -> usize {
    assert!(k < 8, "opmask operand out of range");
    let (pp, w) = width.kk();
    vex_rm(code, VexMap::Of, pp, w, false, 0x90, k, 0, mem)
}

/// `kmov{b,w,d,q} [mem], k`. Returns the displacement offset like [`vex_rm`].
pub fn kmov_mk(code: &mut Vec<u8>, width: KWidth, mem: Mem, k: u8) -> usize {
    assert!(k < 8, "opmask operand out of range");
    let (pp, w) = width.kk();
    vex_rm(code, VexMap::Of, pp, w, false, 0x91, k, 0, mem)
}

/// `kmov{b,w,d,q} k, gpr`: the low bits of a general register (32-bit
/// operand, 64-bit for `q`) into an opmask register.
pub fn kmov_kg(code: &mut Vec<u8>, width: KWidth, k: u8, gpr: u8) {
    assert!(k < 8 && gpr < 16, "opmask operand out of range");
    let (pp, w) = width.kg();
    vex_rr(code, VexMap::Of, pp, w, false, 0x92, k, 0, gpr);
}

/// `kmov{b,w,d,q} gpr, k`: an opmask register, zero-extended, into a
/// general register.
pub fn kmov_gk(code: &mut Vec<u8>, width: KWidth, gpr: u8, k: u8) {
    assert!(k < 8 && gpr < 16, "opmask operand out of range");
    let (pp, w) = width.kg();
    vex_rr(code, VexMap::Of, pp, w, false, 0x93, gpr, 0, k);
}

/// `kortest{b,w,d,q} a, b`: ZF if `a | b` is zero, CF if it is all ones.
pub fn kortest(code: &mut Vec<u8>, width: KWidth, a: u8, b: u8) {
    assert!(a < 8 && b < 8, "opmask operand out of range");
    let (pp, w) = width.kk();
    vex_rr(code, VexMap::Of, pp, w, false, 0x98, a, 0, b);
}

/// `ktest{b,w,d,q} a, b`: ZF if `a & b` is zero, CF if `!a & b` is zero.
/// The `w` form needs AVX512DQ, unlike the other `w` forms.
pub fn ktest(code: &mut Vec<u8>, width: KWidth, a: u8, b: u8) {
    assert!(a < 8 && b < 8, "opmask operand out of range");
    let (pp, w) = width.kk();
    vex_rr(code, VexMap::Of, pp, w, false, 0x99, a, 0, b);
}

/// Bitwise operation between opmask registers.
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
#[repr(u8)]
pub enum KLogic {
    And = 0x41,
    /// `!a & b`.
    Andn = 0x42,
    Or = 0x45,
    Xnor = 0x46,
    Xor = 0x47,
}

impl KLogic {
    pub const ALL: [KLogic; 5] = [KLogic::And, KLogic::Andn, KLogic::Or, KLogic::Xnor, KLogic::Xor];
}

/// `k{and,andn,or,xnor,xor}{b,w,d,q} dst, a, b`.
pub fn k_logic(code: &mut Vec<u8>, op: KLogic, width: KWidth, dst: u8, a: u8, b: u8) {
    assert!(dst < 8 && a < 8 && b < 8, "opmask operand out of range");
    let (pp, w) = width.kk();
    vex_rr(code, VexMap::Of, pp, w, true, op as u8, dst, a, b);
}

/// `knot{b,w,d,q} dst, src`.
pub fn knot(code: &mut Vec<u8>, width: KWidth, dst: u8, src: u8) {
    assert!(dst < 8 && src < 8, "opmask operand out of range");
    let (pp, w) = width.kk();
    vex_rr(code, VexMap::Of, pp, w, false, 0x44, dst, 0, src);
}

/// 3-byte VEX (L=0) register-register form for GPR instructions (BMI1/BMI2).
/// The high byte of `op` selects the map (`1` = 0F, `2` = 0F38, `3` = 0F3A)
/// and the low byte is the opcode; `pp` is `0` = none, `1` = 66, `2` = F3,
/// `3` = F2; `w` is VEX.W (`false` = 32-bit, `true` = 64-bit).
pub fn vex_gpr_rr(code: &mut Vec<u8>, op: u16, pp: u8, w: bool, reg: u8, vvvv: u8, rm: u8) {
    vex_rr(code, VexMap::from_u8((op >> 8) as u8), VexPp::from_u8(pp), w, false, op as u8, reg, vvvv, rm);
}

/// `[index << shift + disp32]` without a base register (for `lea`).
pub fn rm_index_only(code: &mut Vec<u8>, w: bool, opc: u32, reg: u8, index: u8, shift: u8, disp: i32) {
    let rex = 0x40 | (w as u8) << 3 | (reg >> 3) << 2 | (index >> 3) << 1;
    if rex != 0x40 {
        code.push(rex);
    }
    put_opc(code, opc);
    code.push((reg & 7) << 3 | 4);
    code.push(shift << 6 | (index & 7) << 3 | 5);
    code.extend_from_slice(&disp.to_le_bytes());
}

#[inline]
pub fn imm8(code: &mut Vec<u8>, v: i32) {
    code.push(v as u8);
}
#[inline]
pub fn imm16(code: &mut Vec<u8>, v: i32) {
    code.extend_from_slice(&(v as u16).to_le_bytes());
}
#[inline]
pub fn imm32(code: &mut Vec<u8>, v: i32) {
    code.extend_from_slice(&v.to_le_bytes());
}
#[inline]
pub fn imm64(code: &mut Vec<u8>, v: u64) {
    code.extend_from_slice(&v.to_le_bytes());
}

/// Opcode with the register in its low 3 bits (`push`, `pop`, `mov r, imm`,
/// `bswap`).
pub fn op_plus_reg(code: &mut Vec<u8>, w: bool, opc: u32, reg: u8) {
    let rex = 0x40 | (w as u8) << 3 | (reg >> 3);
    if rex != 0x40 {
        code.push(rex);
    }
    put_opc(code, opc + (reg & 7) as u32);
}
