//! Inline `asm!` blocks emitted in place; the callee-name format is in docs/engineering-notes.md ("Inline assembly on x86-64").

use forge_codegen::{PReg, PRegSet, RelocKind};
use forge_ir::Type;

use crate::regs::{R11, RBP, RSP, XMM15, xmm};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AsmArg {
    /// A value placed in this register before the code.
    Reg(Type, PReg),
    /// A `symbol_addr` that relocations of the code refer to.
    Sym,
    /// A tls_addr whose symbol an ELF TPOFF32 relocation names.
    TlsSym,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AsmReloc {
    pub offset: u32,
    pub kind: RelocKind,
    pub arg: usize,
    pub addend: i64,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AsmDesc {
    pub code: Vec<u8>,
    pub args: Vec<AsmArg>,
    pub rets: Vec<(Type, PReg)>,
    pub clobbers: PRegSet,
    pub relocs: Vec<AsmReloc>,
    /// No `nostack`: the code may push, so it needs an aligned frame.
    pub stack: bool,
    /// The code starts at a multiple of this (0: anywhere): the assembler padded its alignment
    /// directives for that start. A power of two up to [`X86_ASM_MAX_ALIGN`].
    pub align: u32,
}

/// The largest code alignment a block may ask of its function; each such block costs
/// `align - 1` bytes of NOP padding.
pub const X86_ASM_MAX_ALIGN: u32 = 64;

fn typed(t: u8) -> Option<Type> {
    Some(match t {
        b'l' => Type::I32,
        b'q' => Type::I64,
        b's' => Type::F32,
        b'd' => Type::F64,
        b'v' => Type::V128,
        _ => return None,
    })
}

fn preg(vector: bool, n: &str) -> Option<PReg> {
    let n: u8 = n.parse().ok().filter(|n| *n < 16)?;
    Some(if vector { xmm(n) } else { PReg(n) })
}

/// Only the frame/stack pointers (`rsp`, `rbp`) cannot carry inline-asm operands;
/// `r11` and `xmm15` are staged through per-asm stack slots inside `emit`.
fn value_reg(p: PReg) -> bool {
    p != RSP && p != RBP
}

fn int(s: &str) -> Option<i64> {
    match s.strip_prefix('m') {
        Some(n) => n.parse::<i64>().ok().map(|n| -n),
        None => s.parse().ok(),
    }
}

/// Parses the part of the callee name after [`crate::X86_ASM_PREFIX`].
pub fn parse(desc: &str) -> Option<AsmDesc> {
    let mut tokens = desc.split('_');
    let hex = tokens.next()?.as_bytes();
    if hex.len() % 2 != 0 {
        return None;
    }
    let code = hex
        .chunks(2)
        .map(|c| u8::from_str_radix(std::str::from_utf8(c).ok()?, 16).ok())
        .collect::<Option<Vec<u8>>>()?;
    let mut d = AsmDesc { code, ..Default::default() };
    let (mut in_scratch, mut out_scratch) = (PRegSet::EMPTY, PRegSet::EMPTY);
    for tok in tokens {
        let (head, rest) = tok.split_at_checked(1)?;
        match head {
            "i" | "o" => {
                let ty = typed(*rest.as_bytes().first()?)?;
                let p = preg(ty.is_float() || ty == Type::V128, &rest[1..]).filter(|p| value_reg(*p))?;
                if head == "i" {
                    if (p == R11 || p == XMM15) && in_scratch.contains(p) {
                        return None;
                    }
                    in_scratch.insert(p);
                    d.args.push(AsmArg::Reg(ty, p));
                } else {
                    if (p == R11 || p == XMM15) && out_scratch.contains(p) {
                        return None;
                    }
                    out_scratch.insert(p);
                    d.rets.push((ty, p));
                }
            }
            "s" if rest.is_empty() => d.args.push(AsmArg::Sym),
            "k" => {
                let vector = match rest.as_bytes().first()? {
                    b'g' => false,
                    b'x' => true,
                    _ => return None,
                };
                let p = preg(vector, &rest[1..]).filter(|p| *p != RSP && *p != RBP)?;
                d.clobbers.insert(p);
            }
            "r" => {
                let k = rest.find(|c: char| !c.is_ascii_digit())?;
                let offset: u32 = rest[..k].parse().ok()?;
                let kind = match rest.as_bytes()[k] {
                    b'c' => RelocKind::X86CallPc32,
                    b'p' => RelocKind::X86PcRel32,
                    b'g' => RelocKind::X86GotPcRel32,
                    b't' => RelocKind::X86TpOff32,
                    _ => return None,
                };
                let (arg, addend) = rest[k + 1..].split_once('a')?;
                d.relocs.push(AsmReloc { offset, kind, arg: arg.parse().ok()?, addend: int(addend)? });
            }
            "t" if rest.is_empty() => d.stack = true,
            "t" if rest == "ls" => d.args.push(AsmArg::TlsSym),
            "a" if d.align == 0 => {
                let a: u32 = rest.parse().ok().filter(|a: &u32| a.is_power_of_two() && (2..=X86_ASM_MAX_ALIGN).contains(a))?;
                d.align = a;
            }
            _ => return None,
        }
    }
    let fits = |r: &AsmReloc| {
        let arg = if r.kind == RelocKind::X86TpOff32 { AsmArg::TlsSym } else { AsmArg::Sym };
        r.offset as usize + 4 <= d.code.len() && d.args.get(r.arg) == Some(&arg)
    };
    d.relocs.iter().all(fits).then_some(d)
}

/// Re-encode one register-only packed f64 add or multiply in VEX form.
/// The original destination is VEX src1, so NaN payload priority is unchanged.
/// AVX clears the destination's upper half, unlike legacy SSE. The exact
/// input/output descriptor below proves that only the low 128 bits are
/// exchanged and that no other asm instruction observes those upper bits.
pub(crate) fn vex_packed_f64(d: &mut AsmDesc) {
    let [0x66, 0x0f, op @ (0x58 | 0x59), modrm @ 0xc0..=0xff] = d.code.as_slice() else { return };
    if d.stack || d.align != 0 || !d.relocs.is_empty() || d.clobbers != PRegSet::EMPTY {
        return;
    }
    let dst = (modrm >> 3) & 7;
    let src = modrm & 7;
    let da = AsmArg::Reg(Type::V128, xmm(dst));
    let sa = AsmArg::Reg(Type::V128, xmm(src));
    if d.rets.as_slice() != [(Type::V128, xmm(dst))]
        || (d.args.as_slice() != [da, sa] && d.args.as_slice() != [sa, da])
    {
        return;
    }
    // Two-byte VEX: map 0F, pp=66, L=0, inverted vvvv=dst, inverted R=1.
    let vex = [0xc5, 0xf9 ^ (dst << 3), *op, *modrm];
    d.code.copy_from_slice(&vex);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::regs::{R10, RAX, RDX};

    #[test]
    fn vex_packed_f64_requires_an_exact_narrow_asm_contract() {
        for (desc, bytes) in [
            ("660f58c1_iv0_ov0_iv1", [0xc5, 0xf9, 0x58, 0xc1]),
            ("660f59d3_iv3_iv2_ov2", [0xc5, 0xe9, 0x59, 0xd3]),
        ] {
            let mut d = parse(desc).unwrap();
            vex_packed_f64(&mut d);
            assert_eq!(d.code, bytes);
        }
        for desc in [
            "660f58c190_iv0_ov0_iv1",
            "660f5801_iv0_ov0_iv1",
            "660f58c1_id0_od0_id1",
            "660f58c1_iv0_ov2_iv1",
            "660f58c1_iv0_ov0_iv1_kx2",
            "660f58c1_iv0_ov0_iv1_a16",
            "660f58c1_iv0_ov0_iv1_t",
        ] {
            let mut d = parse(desc).unwrap();
            let old = d.clone();
            vex_packed_f64(&mut d);
            assert_eq!(d, old, "{desc}");
        }
    }

    #[test]
    fn local_exec_relocation_requires_a_tls_operand() {
        let desc = parse("64488b042500000000_oq0_tls_r5t0a8").unwrap();
        assert_eq!(desc.args, [AsmArg::TlsSym]);
        assert_eq!(desc.relocs, [AsmReloc { offset: 5, kind: RelocKind::X86TpOff32, arg: 0, addend: 8 }]);
        assert!(parse("64488b042500000000_oq0_s_r5t0a8").is_none());
        assert!(parse("64488b042500000000_oq0_tls_r5p0a8").is_none());
    }

    #[test]
    fn parses_registers_relocations_and_stack_use() {
        let d = parse("488d0500000000_iq10_s_ol0_od1_kg2_kx15_r3p1am4_t").unwrap();
        assert_eq!(d.code, [0x48, 0x8d, 0x05, 0, 0, 0, 0]);
        assert_eq!(d.args, [AsmArg::Reg(Type::I64, R10), AsmArg::Sym]);
        assert_eq!(d.rets, [(Type::I32, RAX), (Type::F64, xmm(1))]);
        assert!(d.clobbers.contains(RDX) && d.clobbers.contains(XMM15));
        assert_eq!(d.relocs, [AsmReloc { offset: 3, kind: RelocKind::X86PcRel32, arg: 1, addend: -4 }]);
        assert!(d.stack && d.align == 0);
        assert_eq!(parse("90_a32").unwrap().align, 32);
        assert_eq!(parse("90_t_a2").unwrap().align, 2);
        assert_eq!(parse("f390").unwrap(), AsmDesc { code: vec![0xf3, 0x90], ..Default::default() });
        assert_eq!(parse("").unwrap().code, Vec::<u8>::new());
    }

    #[test]
    fn rejects_frame_registers_duplicates_and_stray_relocations() {
        for bad in ["90_iq4", "90_oq5", "90_kg4", "90_kg5", "90_iq11_iq11", "90_oq11_ol11", "90_iv15_id15", "90_ov15_os15", "9", "90_x", "90_r0p0a0", "488d0500000000_iq0_r3p0a0", "90_s_r0p0a0", "90_a0", "90_a1", "90_a3", "90_a24", "90_a128", "90_a", "90_am4", "90_a16_a16"] {
            assert!(parse(bad).is_none(), "{bad}");
        }
        assert!(parse("90_kg11").is_some());
        let d = parse("90_iq11_oq11_iv15_od15").unwrap();
        assert_eq!(d.args, [AsmArg::Reg(Type::I64, R11), AsmArg::Reg(Type::V128, XMM15)]);
        assert_eq!(d.rets, [(Type::I64, R11), (Type::F64, XMM15)]);
    }
}
