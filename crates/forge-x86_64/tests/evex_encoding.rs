//! Compares the EVEX and opmask encoders with LLVM, in both directions.
//!
//! Every case is one instruction: the bytes Forge encodes for it and its
//! Intel-syntax text. The text is assembled by the system assembler
//! (`clang --target=x86_64-apple-darwin -c -x assembler`, LLVM's integrated
//! assembler) and the bytes must be equal. Forge's bytes are then read back
//! by `llvm-objdump`, which must decode each case as that one instruction.
//!
//! The cases come from the instruction table itself ([`evex::ALL`]): every
//! row is swept at every vector length it has over
//!
//! * every register of each operand (`xmm0..xmm31`, `ymm0..ymm31`,
//!   `zmm0..zmm31`, `k0..k7`, the sixteen general registers);
//! * memory operands on the bases that need a SIB byte or a displacement
//!   (`rsp`, `r12`, `rbp`, `r13`), with and without an index, RIP-relative,
//!   at the displacements around the `disp8*N` limits of the row's tuple;
//! * the write masks `{k1}`, `{k7}`, `{k1}{z}`, `{k5}{z}`;
//! * `{1toN}` broadcasts and the immediates `0x00`, `0x11`, `0x96`, `0xFF`
//!   where the row has them.
//!
//! A few rows of each operand layout are also taken through the full
//! cross product of the register numbers where an extension bit changes,
//! and through every base, index and scale.
//!
//! Without a `clang` that assembles x86-64 the tests are skipped; without
//! an `llvm-objdump` only the read-back is.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;

use forge_x86_64::encode::{self as enc, KLogic, KWidth, Mask, Mem, NONE, VecLen};
use forge_x86_64::evex::{self, Dst, EvexArgs, EvexOp, Masking, Opd, RegMem, RegSlot, RmKind, Tuple};
use object::{Object, ObjectSection, ObjectSymbol};

// ----------------------------------------------------------------- names

const G64: [&str; 16] =
    ["rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15"];
const G32: [&str; 16] = [
    "eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi", "r8d", "r9d", "r10d", "r11d", "r12d", "r13d", "r14d", "r15d",
];

const RAX: u8 = 0;
const RCX: u8 = 1;
const RSP: u8 = 4;
const RBP: u8 = 5;
const R9: u8 = 9;
const R12: u8 = 12;
const R13: u8 = 13;

fn reg_name(class: Opd, ll: VecLen, n: u8) -> String {
    match class {
        Opd::Vl => format!("{}{n}", ["xmm", "ymm", "zmm"][ll as usize]),
        Opd::Half => format!("{}{n}", if ll == VecLen::L512 { "ymm" } else { "xmm" }),
        Opd::Xmm => format!("xmm{n}"),
        Opd::Ymm => format!("ymm{n}"),
        Opd::K => format!("k{n}"),
        Opd::Gpr32 => G32[n as usize].to_string(),
        Opd::Gpr64 => G64[n as usize].to_string(),
    }
}

/// The size keyword of a memory operand of `bytes` bytes.
fn ptr(bytes: u32) -> &'static str {
    match bytes {
        1 => "byte ptr",
        2 => "word ptr",
        4 => "dword ptr",
        8 => "qword ptr",
        16 => "xmmword ptr",
        32 => "ymmword ptr",
        64 => "zmmword ptr",
        _ => panic!("no size keyword for {bytes} bytes"),
    }
}

/// `[base + scale*index + disp]` the way `llvm-objdump` prints it.
fn mem_text(m: Mem) -> String {
    let m = m.canonicalize();
    let mut s = String::from("[");
    s += if m.base == NONE { "rip" } else { G64[m.base as usize] };
    if m.index != NONE {
        match m.shift {
            0 => write!(s, " + {}", G64[m.index as usize]).unwrap(),
            sh => write!(s, " + {}*{}", 1 << sh, G64[m.index as usize]).unwrap(),
        }
    }
    match m.disp {
        0 => {}
        d if d < 0 => write!(s, " - {:#x}", -i64::from(d)).unwrap(),
        d => write!(s, " + {d:#x}").unwrap(),
    }
    s + "]"
}

fn mask_text(mask: Mask) -> String {
    match (mask.k, mask.zeroing) {
        (0, _) => String::new(),
        (k, false) => format!(" {{k{k}}}"),
        (k, true) => format!(" {{k{k}}} {{z}}"),
    }
}

/// Predicate names of `vcmpps`/`vcmppd`, by immediate.
const FP_PRED: [&str; 32] = [
    "eq", "lt", "le", "unord", "neq", "nlt", "nle", "ord", "eq_uq", "nge", "ngt", "false", "neq_oq", "ge", "gt", "true",
    "eq_os", "lt_oq", "le_oq", "unord_s", "neq_us", "nlt_uq", "nle_uq", "ord_s", "eq_us", "nge_uq", "ngt_uq", "false_os",
    "neq_os", "ge_oq", "gt_oq", "true_us",
];

// ----------------------------------------------------------------- cases

struct Case {
    /// What Forge encodes.
    bytes: Vec<u8>,
    /// The instruction, for the assembler.
    asm: String,
    /// The instruction as the disassembler prints it.
    dis: String,
    /// The assembler needs `{evex}` to pick this encoding over a VEX one.
    evex: bool,
}

/// Size in bytes of the memory operand of `op`, for its size keyword.
fn mem_bytes(op: &EvexOp, ll: VecLen, bcst: bool) -> u32 {
    // Compress and expand address a whole vector but count their
    // displacement in elements.
    if matches!(op.tuple, Tuple::Scalar(_)) && op.form.rm == Opd::Vl {
        ll.bytes()
    } else {
        op.disp8_scale(ll, bcst)
    }
}

fn case(op: &EvexOp, a: EvexArgs) -> Case {
    assert!(op.accepts(&a), "{}: the matrix built invalid operands {a:?}", op.name);
    let mut bytes = Vec::new();
    op.encode(&mut bytes, a);

    let f = &op.form;
    let mask = mask_text(a.mask);
    let reg = match f.reg {
        RegSlot::Opd(c) => reg_name(c, a.ll, a.reg),
        RegSlot::Digit(_) => String::new(),
    };
    let vvvv = f.vvvv.map(|c| reg_name(c, a.ll, a.vvvv));
    let (rm, mem_dst) = match a.rm {
        RegMem::Reg(r) => (reg_name(f.rm, a.ll, r), false),
        RegMem::Mem(m) => {
            let mut s = format!("{} {}", ptr(mem_bytes(op, a.ll, a.bcst)), mem_text(m));
            if a.bcst {
                write!(s, "{{1to{}}}", op.bcst_lanes(a.ll)).unwrap();
            }
            (s, f.dst == Dst::Rm)
        }
    };
    assert!(!(mem_dst && a.mask.zeroing));
    let mut ops: Vec<String> = match f.dst {
        Dst::Reg => std::iter::once(reg + &mask).chain(vvvv).chain([rm]).collect(),
        Dst::Rm => vec![rm + &mask, reg],
        Dst::Vvvv => vec![vvvv.unwrap() + &mask, rm],
    };
    let asm = if f.imm8 {
        ops.push(format!("{:#x}", a.imm));
        format!("{} {}", op.name, ops.join(", "))
    } else {
        format!("{} {}", op.name, ops.join(", "))
    };
    // The disassembler folds a compare's predicate into the mnemonic.
    let folded = |stem: &str, pred: &str| {
        format!("{stem}{pred}{} {}", &op.name[stem.len()..], ops[..ops.len() - 1].join(", "))
    };
    let is_compare = f.reg == RegSlot::Opd(Opd::K) && f.imm8;
    let dis = match a.imm {
        imm @ (0 | 1 | 2 | 4 | 5 | 6) if is_compare && op.name.starts_with("vpcmp") => {
            folded("vpcmp", ["eq", "lt", "le", "", "neq", "nlt", "nle"][imm as usize])
        }
        imm @ 0..32 if is_compare && op.name.starts_with("vcmp") => folded("vcmp", FP_PRED[imm as usize]),
        _ => asm.clone(),
    };
    Case { bytes, asm, dis, evex: true }
}

/// A case of an opmask instruction, which is VEX-encoded.
fn k_case(cases: &mut Vec<Case>, asm: String, f: impl FnOnce(&mut Vec<u8>)) {
    let mut bytes = Vec::new();
    f(&mut bytes);
    cases.push(Case { bytes, dis: asm.clone(), asm, evex: false });
}

/// Register numbers on both sides of each extension bit.
const EDGES: [u8; 8] = [0, 7, 8, 15, 16, 23, 24, 31];

/// The register numbers of `EDGES` that class `c` has.
fn edges(c: Opd) -> impl Iterator<Item = u8> {
    EDGES.into_iter().filter(move |&n| n < c.count())
}

fn mem(base: u8, index: u8, shift: u8, disp: i32) -> RegMem {
    RegMem::Mem(Mem { base, index, shift, disp })
}

/// Displacements around the limits of a one-byte displacement in units of
/// `n` bytes, and one that never fits.
fn disps(n: u32) -> Vec<i32> {
    let n = n as i32;
    let mut v = vec![0, 1, n - 1, n, 127 * n, 128 * n, -n, -128 * n, -129 * n, 0x1234_5678];
    v.sort_unstable();
    v.dedup();
    v
}

/// Operands of `op` at `ll` with low registers everywhere and a register in
/// ModRM.rm when the row has a register form.
fn base_args(op: &EvexOp, ll: VecLen) -> EvexArgs {
    let f = &op.form;
    EvexArgs {
        ll,
        reg: 1,
        vvvv: if f.vvvv.is_some() { 2 } else { 0 },
        rm: if f.rm_kind == RmKind::Mem { mem(RAX, NONE, 0, 0) } else { RegMem::Reg(3) },
        mask: Mask::NONE,
        bcst: false,
        imm: 0x96,
    }
}

/// The write masks `op` takes for a register (`mem_dst == false`) or
/// memory destination.
fn masks(op: &EvexOp, mem_dst: bool) -> Vec<Mask> {
    match op.masking {
        Masking::None => vec![],
        Masking::Zero if !mem_dst => vec![Mask::merge(1), Mask::merge(7), Mask::zero(1), Mask::zero(5)],
        _ => vec![Mask::merge(1), Mask::merge(7)],
    }
}

/// Every case of one table row at one vector length.
fn row_cases(op: &EvexOp, ll: VecLen, out: &mut Vec<Case>) {
    let f = &op.form;
    let base = base_args(op, ll);
    let has_reg = f.rm_kind != RmKind::Mem;
    let has_mem = f.rm_kind != RmKind::Reg;
    let mem_dst = f.dst == Dst::Rm;
    // The same operands with the highest registers, for the memory cases.
    let high = EvexArgs {
        reg: match f.reg {
            RegSlot::Opd(c) => c.count() - 1,
            RegSlot::Digit(_) => base.reg,
        },
        vvvv: f.vvvv.map_or(0, |c| c.count() - 2),
        ..base
    };

    // Every register of each operand.
    if let RegSlot::Opd(c) = f.reg {
        out.extend((0..c.count()).map(|reg| case(op, EvexArgs { reg, ..base })));
    }
    if let Some(c) = f.vvvv {
        out.extend((0..c.count()).map(|vvvv| case(op, EvexArgs { vvvv, ..base })));
    }
    if has_reg {
        out.extend((0..f.rm.count()).map(|rm| case(op, EvexArgs { rm: RegMem::Reg(rm), ..base })));
        out.push(case(op, EvexArgs { rm: RegMem::Reg(f.rm.count() - 1), ..high }));
    }

    // Memory operands.
    if has_mem {
        let n = op.disp8_scale(ll, false);
        for (i, disp) in disps(n).into_iter().enumerate() {
            let regs = if i % 2 == 0 { base } else { high };
            for b in [RAX, RSP, RBP, R12, R13] {
                out.push(case(op, EvexArgs { rm: mem(b, NONE, 0, disp), ..regs }));
            }
            for (b, x, shift) in [(RAX, RCX, 0), (RAX, R9, 3), (R13, RCX, 0), (R13, R9, 3), (RSP, R9, 3)] {
                out.push(case(op, EvexArgs { rm: mem(b, x, shift, disp), ..regs }));
            }
        }
        for disp in [0, n as i32, -(n as i32), 0x1234_5678] {
            out.push(case(op, EvexArgs { rm: mem(NONE, NONE, 0, disp), ..high }));
        }
    }

    // Write masks.
    if has_reg {
        out.extend(masks(op, false).into_iter().map(|mask| case(op, EvexArgs { mask, ..base })));
    }
    if has_mem {
        let rm = mem(R12, NONE, 0, op.disp8_scale(ll, false) as i32);
        out.extend(masks(op, mem_dst).into_iter().map(|mask| case(op, EvexArgs { rm, mask, ..high })));
    }

    // Broadcasts: the displacement counts in elements.
    if op.bcst {
        let n = op.disp8_scale(ll, true);
        for (i, disp) in disps(n).into_iter().enumerate() {
            let regs = if i % 2 == 0 { high } else { base };
            for (b, x, shift) in [(RAX, NONE, 0), (R13, NONE, 0), (RSP, NONE, 0), (RAX, R9, 3)] {
                out.push(case(op, EvexArgs { rm: mem(b, x, shift, disp), bcst: true, ..regs }));
            }
        }
        out.push(case(op, EvexArgs { rm: mem(NONE, NONE, 0, n as i32), bcst: true, ..base }));
        let rm = mem(RBP, NONE, 0, -(n as i32));
        out.extend(masks(op, false).into_iter().map(|mask| case(op, EvexArgs { rm, mask, bcst: true, ..base })));
    }

    // Immediates.
    if f.imm8 {
        for imm in [0x00, 0x11, 0x96, 0xFF, 0x01, 0x05] {
            if has_reg {
                out.push(case(op, EvexArgs { imm, ..base }));
            }
            if has_mem {
                out.push(case(op, EvexArgs { rm: mem(R13, R9, 2, 0x40), imm, ..high }));
            }
        }
    }
}

fn table_cases() -> Vec<Case> {
    let mut out = Vec::new();
    for op in evex::ALL {
        let before = out.len();
        for ll in VecLen::ALL {
            if op.has_len(ll) {
                row_cases(op, ll, &mut out);
            }
        }
        assert!(out.len() > before, "{} has no vector length", op.name);
    }
    out
}

/// Rows of each operand layout through the cross product of the register
/// numbers around every extension bit, with and without a write mask.
fn cross_cases() -> Vec<Case> {
    let mut out = Vec::new();
    let rows = [
        evex::VPADDD,
        evex::VPXORQ,
        evex::VPTERNLOGQ,
        evex::VPMADD52LUQ,
        evex::VPMADD52HUQ,
        evex::VPCLMULQDQ,
        evex::VMOVDQU64,
        evex::VMOVDQU32,
        evex::VMOVDQA64,
        evex::VPSLLQ,
        evex::VPSLLD_I,
        evex::VPCMPUQ,
        evex::VPBLENDMD,
        evex::VPCOMPRESSD,
        evex::VPMOVQB,
        evex::VPMOVZXBQ,
        evex::VEXTRACTI32X4,
        evex::VINSERTI64X4,
        evex::VPBROADCASTD,
        evex::VPBROADCASTQ_R,
        evex::VPMOVM2B,
        evex::VPMOVB2M,
    ];
    for op in &rows {
        let f = &op.form;
        for ll in VecLen::ALL.into_iter().filter(|&ll| op.has_len(ll)) {
            let base = base_args(op, ll);
            let regs: Vec<u8> = match f.reg {
                RegSlot::Opd(c) => edges(c).collect(),
                RegSlot::Digit(_) => vec![base.reg],
            };
            let vs: Vec<u8> = f.vvvv.map_or(vec![0], |c| edges(c).collect());
            let rms: Vec<u8> = if f.rm_kind == RmKind::Mem { vec![] } else { edges(f.rm).collect() };
            let mut mask_list = vec![Mask::NONE];
            mask_list.extend(masks(op, false).into_iter().take(1));
            mask_list.extend(masks(op, false).into_iter().rev().take(1));
            mask_list.dedup();
            for &reg in &regs {
                for &vvvv in &vs {
                    for &rm in &rms {
                        for &mask in &mask_list {
                            out.push(case(op, EvexArgs { reg, vvvv, rm: RegMem::Reg(rm), mask, ..base }));
                        }
                    }
                    // The same registers around a memory operand that
                    // needs both a SIB byte and the X and B bits.
                    if f.rm_kind != RmKind::Reg {
                        let n = op.disp8_scale(ll, false) as i32;
                        for rm in [mem(R13, R9, 3, n), mem(RAX, NONE, 0, -n), mem(NONE, NONE, 0, 0x100)] {
                            out.push(case(op, EvexArgs { reg, vvvv, rm, ..base }));
                        }
                    }
                }
            }
        }
    }
    out
}

/// Every base, index and scale, on a full-vector, a broadcast and a store
/// operand.
fn addressing_cases() -> Vec<Case> {
    let mut out = Vec::new();
    for (op, bcst) in [(evex::VMOVDQU64, false), (evex::VPADDD, true), (evex::VMOVDQU8_ST, false), (evex::VPSLLD_I, true)] {
        for ll in VecLen::ALL {
            let base = EvexArgs { bcst, ..base_args(&op, ll) };
            let n = op.disp8_scale(ll, bcst) as i32;
            for b in 0..16 {
                for disp in [0, n, 0x1000] {
                    out.push(case(&op, EvexArgs { rm: mem(b, NONE, 0, disp), ..base }));
                }
                for x in (0..16).filter(|&x| x != RSP) {
                    for shift in 0..4 {
                        let disp = [0, n, -n, 0x1000][((b + x + shift) % 4) as usize];
                        out.push(case(&op, EvexArgs { rm: mem(b, x, shift, disp), ..base }));
                    }
                }
            }
        }
    }
    // Every opmask register as a write mask, merging and zeroing.
    for ll in VecLen::ALL {
        for k in 1..8 {
            for op in [evex::VPADDD, evex::VMOVDQU64, evex::VPTERNLOGQ, evex::VPMADD52LUQ] {
                let base = base_args(&op, ll);
                out.push(case(&op, EvexArgs { mask: Mask::merge(k), ..base }));
                out.push(case(&op, EvexArgs { mask: Mask::zero(k), ..base }));
                out.push(case(&op, EvexArgs { mask: Mask::zero(k), rm: mem(RAX, NONE, 0, 0), ..base }));
            }
            let base = base_args(&evex::VMOVDQU64_ST, ll);
            out.push(case(&evex::VMOVDQU64_ST, EvexArgs { mask: Mask::merge(k), ..base }));
            for dst in 0..8 {
                let base = base_args(&evex::VPCMPD, ll);
                out.push(case(&evex::VPCMPD, EvexArgs { reg: dst, mask: Mask::merge(k), imm: dst, ..base }));
            }
        }
    }
    // Every compare predicate the disassembler names.
    for op in [evex::VPCMPB, evex::VPCMPUW, evex::VPCMPD, evex::VPCMPUQ, evex::VCMPPS, evex::VCMPPD] {
        for imm in 0..40 {
            out.push(case(&op, EvexArgs { imm, ..base_args(&op, VecLen::L512) }));
        }
    }
    out
}

/// The VEX-encoded instructions on opmask registers.
fn opmask_cases() -> Vec<Case> {
    let mut out = Vec::new();
    let mems = [
        Mem::base(RAX, 0),
        Mem::base(RSP, 8),
        Mem::base(RBP, 0),
        Mem::base(R12, -128),
        Mem::base(R13, 0x100),
        Mem { base: RAX, index: R9, shift: 3, disp: 64 },
        Mem { base: R13, index: RCX, shift: 0, disp: -129 },
        Mem { base: NONE, index: NONE, shift: 0, disp: 0x1234_5678 },
    ];
    for width in KWidth::ALL {
        let sfx = ["b", "w", "d", "q"][KWidth::ALL.iter().position(|&w| w == width).unwrap()];
        // A general register operand is 32 bits wide, 64 for `q`.
        let gpr = if width == KWidth::Q { G64 } else { G32 };
        for k in 0..8u8 {
            for g in 0..16u8 {
                k_case(&mut out, format!("kmov{sfx} k{k}, {}", gpr[g as usize]), |c| enc::kmov_kg(c, width, k, g));
                k_case(&mut out, format!("kmov{sfx} {}, k{k}", gpr[g as usize]), |c| enc::kmov_gk(c, width, g, k));
            }
            for m in mems {
                let p = format!("{} {}", ptr(width.bits() / 8), mem_text(m));
                k_case(&mut out, format!("kmov{sfx} k{k}, {p}"), |c| {
                    enc::kmov_km(c, width, k, m);
                });
                k_case(&mut out, format!("kmov{sfx} {p}, k{k}"), |c| {
                    enc::kmov_mk(c, width, m, k);
                });
            }
            for j in 0..8u8 {
                k_case(&mut out, format!("kmov{sfx} k{k}, k{j}"), |c| enc::kmov_kk(c, width, k, j));
                k_case(&mut out, format!("kortest{sfx} k{k}, k{j}"), |c| enc::kortest(c, width, k, j));
                k_case(&mut out, format!("ktest{sfx} k{k}, k{j}"), |c| enc::ktest(c, width, k, j));
                k_case(&mut out, format!("knot{sfx} k{k}, k{j}"), |c| enc::knot(c, width, k, j));
                for op in KLogic::ALL {
                    let name = match op {
                        KLogic::And => "kand",
                        KLogic::Andn => "kandn",
                        KLogic::Or => "kor",
                        KLogic::Xnor => "kxnor",
                        KLogic::Xor => "kxor",
                    };
                    for i in [0, 3, 7] {
                        k_case(&mut out, format!("{name}{sfx} k{k}, k{j}, k{i}"), |c| enc::k_logic(c, op, width, k, j, i));
                    }
                }
            }
        }
    }
    out
}

// --------------------------------------------------------------- harness

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect::<Vec<_>>().join(" ")
}

fn clang(src: &Path, obj: &Path) -> Option<std::process::Output> {
    Command::new("clang").args(["--target=x86_64-apple-darwin", "-c", "-x", "assembler"]).arg(src).arg("-o").arg(obj).output().ok()
}

fn tmp(name: &str) -> PathBuf {
    Path::new(env!("CARGO_TARGET_TMPDIR")).join(name)
}

/// Whether `clang` assembles x86-64 code on this machine.
fn have_assembler(tag: &str) -> bool {
    let (s, o) = (tmp(&format!("evex-{tag}-probe.s")), tmp(&format!("evex-{tag}-probe.o")));
    std::fs::write(&s, ".intel_syntax noprefix\n.text\n\tnop\n").unwrap();
    let ok = clang(&s, &o).is_some_and(|out| out.status.success());
    let _ = std::fs::remove_file(&s);
    let _ = std::fs::remove_file(&o);
    ok
}

/// Assembles `lines[i]` after the symbol `fc_<i>` and returns the object.
fn assemble(tag: &str, lines: impl Iterator<Item = String>) -> Vec<u8> {
    let (s, o) = (tmp(&format!("evex-{tag}.s")), tmp(&format!("evex-{tag}.o")));
    let mut src = String::from(".intel_syntax noprefix\n.text\n");
    let mut n = 0;
    for line in lines {
        writeln!(src, "fc_{n}:\n\t{line}").unwrap();
        n += 1;
    }
    writeln!(src, "fc_{n}:").unwrap();
    std::fs::write(&s, &src).unwrap();
    let out = clang(&s, &o).expect("clang ran a moment ago");
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        let head: String = err.lines().take(40).collect::<Vec<_>>().join("\n");
        panic!("the assembler rejected {}:\n{head}", s.display());
    }
    let data = std::fs::read(&o).unwrap();
    let _ = std::fs::remove_file(&s);
    data
}

/// The bytes between the symbols `fc_<i>` and `fc_<i + 1>` of `object`.
fn case_bytes(object: &[u8], count: usize) -> Vec<Vec<u8>> {
    let file = object::File::parse(object).unwrap();
    let text = file.section_by_name("__text").unwrap();
    let bytes = text.data().unwrap();
    let mut start = vec![usize::MAX; count + 1];
    for sym in file.symbols() {
        let Ok(name) = sym.name() else { continue };
        if let Some(i) = name.trim_start_matches('_').strip_prefix("fc_").and_then(|n| n.parse::<usize>().ok()) {
            start[i] = (sym.address() - text.address()) as usize;
        }
    }
    assert!(start.iter().all(|&a| a != usize::MAX), "missing case symbols");
    (0..count).map(|i| bytes[start[i]..start[i + 1]].to_vec()).collect()
}

/// `llvm-objdump`: `$LLVM_OBJDUMP`, the one on `PATH`, or the one of the
/// toolchain's `llvm-tools` component.
fn objdump() -> Option<PathBuf> {
    let runs = |p: &Path| Command::new(p).arg("--version").output().is_ok_and(|o| o.status.success());
    if let Some(p) = std::env::var_os("LLVM_OBJDUMP").map(PathBuf::from) {
        return runs(&p).then_some(p);
    }
    let on_path = PathBuf::from("llvm-objdump");
    if runs(&on_path) {
        return Some(on_path);
    }
    let out = Command::new("rustc").arg("--print").arg("sysroot").current_dir(env!("CARGO_MANIFEST_DIR")).output().ok()?;
    let sysroot = PathBuf::from(String::from_utf8(out.stdout).ok()?.trim());
    std::fs::read_dir(sysroot.join("lib/rustlib"))
        .ok()?
        .filter_map(|e| Some(e.ok()?.path().join("bin").join(format!("llvm-objdump{}", std::env::consts::EXE_SUFFIX))))
        .find(|p| runs(p))
}

/// The instructions `llvm-objdump` decodes after each `fc_<i>` symbol of
/// the object at `obj`, without their comments.
fn disassemble(objdump: &Path, obj: &Path) -> HashMap<usize, Vec<String>> {
    let out = Command::new(objdump)
        .args(["-d", "--no-show-raw-insn", "--x86-asm-syntax=intel"])
        .arg("--mattr=+avx512f,+avx512vl,+avx512bw,+avx512dq,+avx512ifma,+vpclmulqdq")
        .arg(obj)
        .output()
        .expect("llvm-objdump ran a moment ago");
    assert!(out.status.success(), "llvm-objdump failed: {}", String::from_utf8_lossy(&out.stderr));
    let text = String::from_utf8_lossy(&out.stdout);
    let mut by_case: HashMap<usize, Vec<String>> = HashMap::new();
    let mut cur = None;
    for line in text.lines() {
        if let Some(label) = line.strip_suffix(">:").and_then(|l| l.rsplit_once('<')).map(|(_, name)| name) {
            cur = label.trim_start_matches('_').strip_prefix("fc_").and_then(|n| n.parse::<usize>().ok());
        } else if let (Some(i), Some((_, inst))) = (cur, line.split_once(":\t").or_else(|| line.split_once(": "))) {
            let inst = inst.split("##").next().unwrap();
            let inst = inst.split_whitespace().collect::<Vec<_>>().join(" ");
            if !inst.is_empty() {
                by_case.entry(i).or_default().push(inst);
            }
        }
    }
    by_case
}

fn check(tag: &str, cases: &[Case]) {
    assert!(!cases.is_empty());
    if !have_assembler(tag) {
        eprintln!("clang cannot assemble x86-64 here; skipping the EVEX encoding test ({tag})");
        return;
    }
    let mut report = String::new();
    let mut failed = 0;

    // Forge against the assembler.
    let object = assemble(tag, cases.iter().map(|c| if c.evex { format!("{{evex}} {}", c.asm) } else { c.asm.clone() }));
    let _ = std::fs::remove_file(tmp(&format!("evex-{tag}.o")));
    for (i, (c, want)) in cases.iter().zip(case_bytes(&object, cases.len())).enumerate() {
        if c.bytes != want {
            failed += 1;
            if failed <= 60 {
                writeln!(report, "case {i}: {}\n  forge: {}\n  clang: {}", c.asm, hex(&c.bytes), hex(&want)).unwrap();
            }
        }
    }
    assert!(failed == 0, "{failed} of {} encodings differ from the assembler ({tag}):\n{report}", cases.len());

    // Forge's bytes through the disassembler.
    let Some(objdump) = objdump() else {
        eprintln!("EVEX encoding ({tag}): {} cases match the assembler; no llvm-objdump to read them back", cases.len());
        return;
    };
    let rtag = format!("{tag}-readback");
    let bytes = cases.iter().map(|c| format!(".byte {}", c.bytes.iter().map(|b| format!("{b:#04x}")).collect::<Vec<_>>().join(", ")));
    assemble(&rtag, bytes);
    let obj = tmp(&format!("evex-{rtag}.o"));
    let decoded = disassemble(&objdump, &obj);
    let _ = std::fs::remove_file(&obj);
    for (i, c) in cases.iter().enumerate() {
        let got = decoded.get(&i).map(Vec::as_slice).unwrap_or_default();
        if got != [c.dis.as_str()] {
            failed += 1;
            if failed <= 60 {
                writeln!(report, "case {i}: {}\n  bytes:   {}\n  objdump: {}", c.dis, hex(&c.bytes), got.join(" ; ")).unwrap();
            }
        }
    }
    assert!(failed == 0, "{failed} of {} encodings read back differently ({tag}):\n{report}", cases.len());
    eprintln!("EVEX encoding ({tag}): {} cases match the assembler and the disassembler", cases.len());
}

// ----------------------------------------------------------------- tests

#[test]
fn every_table_row_matches_the_assembler() {
    let cases = table_cases();
    // Each quarter of the table is assembled on its own thread.
    let quarter = cases.len().div_ceil(4);
    std::thread::scope(|s| {
        for (i, chunk) in cases.chunks(quarter).enumerate() {
            s.spawn(move || check(&format!("table-{i}"), chunk));
        }
    });
}

#[test]
fn register_cross_products_match_the_assembler() {
    check("cross", &cross_cases());
}

#[test]
fn addressing_modes_masks_and_predicates_match_the_assembler() {
    check("addressing", &addressing_cases());
}

#[test]
fn opmask_instructions_match_the_assembler() {
    check("opmask", &opmask_cases());
}

/// The reference vectors of the design, spelled out: these do not depend
/// on an assembler being installed.
#[test]
fn reference_vectors() {
    let rr = |ll, reg, vvvv, rm| EvexArgs { ll, reg, vvvv, rm: RegMem::Reg(rm), mask: Mask::NONE, bcst: false, imm: 0 };
    let enc_op = |op: &EvexOp, a| case(op, a).bytes;
    use VecLen::{L256, L512};
    assert_eq!(enc_op(&evex::VPXORQ, rr(L512, 0, 1, 2)), [0x62, 0xF1, 0xF5, 0x48, 0xEF, 0xC2]);
    assert_eq!(
        enc_op(&evex::VMOVDQU64, EvexArgs { rm: mem(RAX, NONE, 0, 0), ..rr(L512, 0, 0, 0) }),
        [0x62, 0xF1, 0xFE, 0x48, 0x6F, 0x00]
    );
    assert_eq!(
        enc_op(&evex::VMOVDQU64, EvexArgs { rm: mem(RAX, NONE, 0, 64), ..rr(L512, 0, 0, 0) }),
        [0x62, 0xF1, 0xFE, 0x48, 0x6F, 0x40, 0x01]
    );
    assert_eq!(enc_op(&evex::VPCLMULQDQ, EvexArgs { imm: 0x11, ..rr(L512, 0, 1, 2) }), [0x62, 0xF3, 0x75, 0x48, 0x44, 0xC2, 0x11]);
    assert_eq!(enc_op(&evex::VPTERNLOGQ, EvexArgs { imm: 0x96, ..rr(L512, 0, 1, 2) }), [0x62, 0xF3, 0xF5, 0x48, 0x25, 0xC2, 0x96]);
    assert_eq!(enc_op(&evex::VPMADD52LUQ, rr(L256, 0, 1, 2)), [0x62, 0xF2, 0xF5, 0x28, 0xB4, 0xC2]);
    assert_eq!(enc_op(&evex::VPMADD52HUQ, rr(L256, 0, 1, 2)), [0x62, 0xF2, 0xF5, 0x28, 0xB5, 0xC2]);
    assert_eq!(
        enc_op(&evex::VPBLENDMD, EvexArgs { mask: Mask::merge(1), ..rr(L512, 0, 1, 2) }),
        [0x62, 0xF2, 0x75, 0x49, 0x64, 0xC2]
    );
    assert_eq!(enc_op(&evex::VPADDD, rr(L512, 16, 17, 18)), [0x62, 0xA1, 0x75, 0x40, 0xFE, 0xC2]);
    // `vrndscalep{s,d}`: map 0F3A, no `vvvv`, the immediate last.
    assert_eq!(enc_op(&evex::VRNDSCALEPS, EvexArgs { imm: 0x11, ..rr(L512, 0, 0, 1) }), [0x62, 0xF3, 0x7D, 0x48, 0x08, 0xC1, 0x11]);
    assert_eq!(enc_op(&evex::VRNDSCALEPD, EvexArgs { imm: 0x11, ..rr(L512, 0, 0, 1) }), [0x62, 0xF3, 0xFD, 0x48, 0x09, 0xC1, 0x11]);
    assert_eq!(
        enc_op(&evex::VRNDSCALEPS, EvexArgs { mask: Mask::zero(1), imm: 4, ..rr(VecLen::L128, 3, 0, 17) }),
        [0x62, 0xB3, 0x7D, 0x89, 0x08, 0xD9, 0x04]
    );

    let k = |f: &dyn Fn(&mut Vec<u8>)| {
        let mut code = Vec::new();
        f(&mut code);
        code
    };
    assert_eq!(k(&|c| enc::kmov_kg(c, KWidth::Q, 1, RAX)), [0xC4, 0xE1, 0xFB, 0x92, 0xC8]);
    assert_eq!(k(&|c| enc::kmov_gk(c, KWidth::Q, RAX, 1)), [0xC4, 0xE1, 0xFB, 0x93, 0xC1]);
    assert_eq!(k(&|c| enc::kmov_kg(c, KWidth::W, 1, RAX)), [0xC5, 0xF8, 0x92, 0xC8]);
}

#[test]
fn evex_bcst_and_vpternlog_match_clang() {
    use VecLen::{L128, L256, L512};
    let mut cases = Vec::new();
    // EVEX `{1toN}` broadcast forms with disp8*4 / disp8*8 compressed displacement and disp32 fallback.
    for (op, ll, disp, rd, rn) in [
        (&evex::VPXORD, L512, 4, 0u8, 1u8),
        (&evex::VPANDD, L512, 508, 16, 17),
        (&evex::VPXORQ, L512, 8, 2, 3),
        (&evex::VPANDQ, L512, 1016, 20, 21),
        (&evex::VADDPS, L256, 12, 4, 5),
        (&evex::VMULPD, L128, 16, 18, 19),
        (&evex::VPADDD, L512, 6, 6, 7), // non-multiple of 4 -> disp32!
        (&evex::VPTERNLOGD, L512, 4, 0, 1),
        (&evex::VPTERNLOGQ, L256, 8, 16, 17),
        (&evex::VPTERNLOGD, L128, 0, 2, 3),
    ] {
        let imm = if op.form.imm8 { 0xD8 } else { 0 };
        cases.push(case(
            op,
            EvexArgs { ll, reg: rd, vvvv: rn, rm: mem(RAX, NONE, 0, disp), mask: Mask::NONE, bcst: true, imm },
        ));
    }
    // RIP-relative `{1toN}` broadcast for `vpternlogd`/`vpternlogq` (`Fcopysign`) and `vpxord`/`vpandq` (`Fneg`/`Fabs`).
    for (op, ll, rd, rn, imm) in [
        (&evex::VPXORD, L512, 0u8, 1u8, 0u8),
        (&evex::VPANDD, L256, 16, 17, 0),
        (&evex::VPXORQ, L128, 2, 3, 0),
        (&evex::VPTERNLOGD, L512, 0, 1, 0xD8),
        (&evex::VPTERNLOGD, L256, 20, 21, 0xE4),
        (&evex::VPTERNLOGQ, L512, 2, 3, 0xD8),
        (&evex::VPTERNLOGQ, L128, 18, 19, 0xE4),
    ] {
        cases.push(case(
            op,
            EvexArgs { ll, reg: rd, vvvv: rn, rm: mem(NONE, NONE, 0, 0), mask: Mask::NONE, bcst: true, imm },
        ));
    }
    check("bcst-vpternlog", &cases);
}
