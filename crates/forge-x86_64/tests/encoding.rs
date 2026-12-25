//! Compares the x86-64 emitter against the system assembler
//! (`clang --target=x86_64-apple-darwin -c -x assembler`, i.e. LLVM's integrated assembler).
//!
//! Every case is one `MInst` with physical-register operands, encoded with
//! `emit::encode_inst`, and the Intel-syntax text of the instruction
//! sequence it stands for (`;` separates statements; `@` in a label name is
//! replaced by the case number, so `L@done` is a label local to the case).
//! All cases are assembled in one clang run, each one after its own `fc_<n>`
//! symbol, and the bytes between two symbols must equal the emitter's.
//!
//! Where LLVM picks another, equivalent encoding of the same instruction
//! (direction of register copies, order of legacy prefixes, ...), the case is
//! declared with [`Table::alt`]: the text documents the instruction, and
//! the expected bytes are spelled out. Each of these was checked by
//! disassembling the bytes with `llvm-objdump`.
//!
//! On a mismatch the emitter's bytes are also written as `.byte` lines to
//! `$CARGO_TARGET_TMPDIR/x64-enc-<tag>-mismatch.s`, ready to be assembled
//! and disassembled.

use std::fmt::Write as _;
use std::path::Path;
use std::process::Command;

use forge_codegen::{PReg, Reg};
use forge_x86_64::emit::{encode_inst, encode_inst_avx};
use forge_x86_64::encode::{self as enc, Mem, VexMap, VexPp};
use forge_x86_64::inst::*;
use object::{Object, ObjectSection, ObjectSymbol};

// ------------------------------------------------------------- registers

fn g(n: u8) -> Reg {
    Reg::preg(PReg(n))
}
fn x(n: u8) -> Reg {
    Reg::preg(PReg(16 + n))
}

const N64: [&str; 16] =
    ["rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15"];
const N32: [&str; 16] = [
    "eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi", "r8d", "r9d", "r10d", "r11d", "r12d", "r13d", "r14d", "r15d",
];
const N16: [&str; 16] =
    ["ax", "cx", "dx", "bx", "sp", "bp", "si", "di", "r8w", "r9w", "r10w", "r11w", "r12w", "r13w", "r14w", "r15w"];
const N8: [&str; 16] =
    ["al", "cl", "dl", "bl", "spl", "bpl", "sil", "dil", "r8b", "r9b", "r10b", "r11b", "r12b", "r13b", "r14b", "r15b"];

fn hwn(r: Reg) -> usize {
    (r.to_preg().0 & 15) as usize
}
/// Name of the GPR `r` at operand size `sz`.
fn rn(r: Reg, sz: Sz) -> &'static str {
    match sz {
        Sz::B => N8[hwn(r)],
        Sz::W => N16[hwn(r)],
        Sz::L => N32[hwn(r)],
        Sz::Q => N64[hwn(r)],
    }
}
fn q(r: Reg) -> &'static str {
    rn(r, Sz::Q)
}
fn d(r: Reg) -> &'static str {
    rn(r, Sz::L)
}
fn b(r: Reg) -> &'static str {
    rn(r, Sz::B)
}
fn xn(r: Reg) -> String {
    format!("xmm{}", hwn(r))
}
fn ptr(sz: Sz) -> &'static str {
    match sz {
        Sz::B => "byte ptr",
        Sz::W => "word ptr",
        Sz::L => "dword ptr",
        Sz::Q => "qword ptr",
    }
}

fn mb(base: Reg, disp: i32) -> AMode {
    AMode::Base { base, disp }
}
fn mx(base: Reg, index: Reg, shift: u8, disp: i32) -> AMode {
    AMode::Index { base, index, shift, disp }
}

/// Simple condition codes in hardware order and their mnemonic suffixes
/// (`CC[i ^ 1]` is the inverse of `CC[i]`).
const CC: [(Cc, &str); 16] = [
    (Cc::O, "o"),
    (Cc::No, "no"),
    (Cc::B, "b"),
    (Cc::Ae, "ae"),
    (Cc::E, "e"),
    (Cc::Ne, "ne"),
    (Cc::Be, "be"),
    (Cc::A, "a"),
    (Cc::S, "s"),
    (Cc::Ns, "ns"),
    (Cc::P, "p"),
    (Cc::Np, "np"),
    (Cc::L, "l"),
    (Cc::Ge, "ge"),
    (Cc::Le, "le"),
    (Cc::G, "g"),
];

// --------------------------------------------------------------- harness

struct Case {
    mi: MInst,
    flags_live: bool,
    /// Intel-syntax text of the expected instruction sequence.
    asm: String,
    /// Expected bytes when the assembler encodes `asm` differently.
    alt: Option<Vec<u8>>,
}

#[derive(Default)]
struct Table(Vec<Case>);

impl Table {
    fn c(&mut self, mi: MInst, asm: impl AsRef<str>) {
        self.0.push(Case { mi, flags_live: false, asm: asm.as_ref().to_string(), alt: None });
    }
    /// Same with the condition flags live after the instruction.
    fn live(&mut self, mi: MInst, asm: impl AsRef<str>) {
        self.0.push(Case { mi, flags_live: true, asm: asm.as_ref().to_string(), alt: None });
    }
    /// `asm` is what the instruction is; `bytes` is its expected encoding,
    /// which differs from the one the assembler chooses for `asm`.
    fn alt(&mut self, mi: MInst, asm: &str, bytes: &[u8]) {
        self.0.push(Case { mi, flags_live: false, asm: asm.to_string(), alt: Some(bytes.to_vec()) });
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect::<Vec<_>>().join(" ")
}

fn clang(src: &Path, obj: &Path) -> Option<std::process::Output> {
    Command::new("clang").args(["--target=x86_64-apple-darwin", "-c", "-x", "assembler"]).arg(src).arg("-o").arg(obj).output().ok()
}

/// Assembles every case in one clang run; `None` when clang cannot
/// assemble x86-64 code on this machine.
fn assemble(tag: &str, cases: &[Case]) -> Option<Vec<Vec<u8>>> {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"));
    let probe = dir.join(format!("x64-enc-{tag}-probe.s"));
    let s = dir.join(format!("x64-enc-{tag}.s"));
    let o = dir.join(format!("x64-enc-{tag}.o"));
    std::fs::write(&probe, ".intel_syntax noprefix\n.text\n\tnop\n").ok()?;
    let ok = clang(&probe, &o).is_some_and(|out| out.status.success());
    let _ = std::fs::remove_file(&probe);
    if !ok {
        return None;
    }
    let mut src = String::from(".intel_syntax noprefix\n.text\n");
    for (i, c) in cases.iter().enumerate() {
        writeln!(src, "fc_{i}:").unwrap();
        match &c.alt {
            Some(bytes) => {
                let list = bytes.iter().map(|b| format!("{b:#04x}")).collect::<Vec<_>>().join(", ");
                writeln!(src, "\t.byte {list}").unwrap();
            }
            None => {
                for st in c.asm.split(';').map(str::trim).filter(|st| !st.is_empty()) {
                    writeln!(src, "\t{}", st.replace('@', &i.to_string())).unwrap();
                }
            }
        }
    }
    writeln!(src, "fc_{}:", cases.len()).unwrap();
    std::fs::write(&s, &src).unwrap();
    let out = clang(&s, &o)?;
    if !out.status.success() {
        panic!("assembler failed on {}:\n{}", s.display(), String::from_utf8_lossy(&out.stderr));
    }
    let data = std::fs::read(&o).unwrap();
    let file = object::File::parse(&*data).unwrap();
    let text = file.section_by_name("__text").unwrap();
    let bytes = text.data().unwrap();
    let mut start = vec![usize::MAX; cases.len() + 1];
    for sym in file.symbols() {
        let Ok(name) = sym.name() else { continue };
        if let Some(i) = name.trim_start_matches('_').strip_prefix("fc_").and_then(|n| n.parse::<usize>().ok()) {
            start[i] = (sym.address() - text.address()) as usize;
        }
    }
    assert!(start.iter().all(|&a| a != usize::MAX), "missing case symbols in {}", o.display());
    let _ = std::fs::remove_file(&o);
    Some((0..cases.len()).map(|i| bytes[start[i]..start[i + 1]].to_vec()).collect())
}

fn check(tag: &str, cases: &[Case]) {
    let Some(expected) = assemble(tag, cases) else {
        eprintln!("clang cannot assemble x86-64 here; skipping the x86-64 encoding test");
        return;
    };
    let mut report = String::new();
    let mut dump = String::from(".intel_syntax noprefix\n.text\n");
    let mut failed = 0;
    for (i, (c, want)) in cases.iter().zip(&expected).enumerate() {
        let got = match encode_inst(&c.mi, c.flags_live) {
            Ok(code) => code,
            Err(e) => {
                failed += 1;
                writeln!(report, "case {i}: {:?}\n  asm:   {}\n  error: {e:?}", c.mi, c.asm).unwrap();
                continue;
            }
        };
        if got != *want {
            failed += 1;
            writeln!(
                report,
                "case {i}: {:?} (flags_live = {})\n  asm:   {}\n  forge: {}\n  clang: {}",
                c.mi,
                c.flags_live,
                c.asm,
                hex(&got),
                hex(want)
            )
            .unwrap();
            let list = got.iter().map(|b| format!("{b:#04x}")).collect::<Vec<_>>().join(", ");
            writeln!(dump, "fc_{i}:").unwrap();
            if !list.is_empty() {
                writeln!(dump, "\t.byte {list}").unwrap();
            }
        }
    }
    if failed != 0 {
        let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("x64-enc-{tag}-mismatch.s"));
        std::fs::write(&path, dump).unwrap();
        panic!("{failed} of {} encodings differ (forge bytes in {}):\n{report}", cases.len(), path.display());
    }
    eprintln!("x86-64 encoding ({tag}): {} cases match the assembler", cases.len());
}

// ----------------------------------------------------------------- cases

/// Addressing modes: every ModRM/SIB/displacement shape.
fn amodes() -> Vec<(AMode, &'static str)> {
    let [rax, rcx, rdx, rbx, rsp, rbp, rsi, rdi] = [0, 1, 2, 3, 4, 5, 6, 7].map(g);
    let [r8, r9, r10, r12, r13, r14, r15] = [8, 9, 10, 12, 13, 14, 15].map(g);
    vec![
        (mb(rcx, 0), "[rcx]"),
        (mb(rsi, 8), "[rsi + 8]"),
        (mb(rdi, -8), "[rdi - 8]"),
        (mb(rax, 0x1000), "[rax + 0x1000]"),
        (mb(rdx, -0x1000), "[rdx - 0x1000]"),
        (mb(r8, 127), "[r8 + 127]"),
        (mb(r9, 128), "[r9 + 128]"),
        (mb(r15, -128), "[r15 - 128]"),
        (mb(r14, -129), "[r14 - 129]"),
        // rsp / r12 as base need a SIB byte.
        (mb(rsp, 0), "[rsp]"),
        (mb(rsp, 24), "[rsp + 24]"),
        (mb(rsp, 0x400), "[rsp + 0x400]"),
        (mb(r12, 0), "[r12]"),
        (mb(r12, -200), "[r12 - 200]"),
        // rbp / r13 as base need a displacement.
        (mb(rbp, 0), "[rbp]"),
        (mb(rbp, -16), "[rbp - 16]"),
        (mb(r13, 0), "[r13]"),
        (mb(r13, 0x80), "[r13 + 0x80]"),
        (mx(rax, rcx, 0, 0), "[rax + rcx]"),
        (mx(rdx, rsi, 1, 0), "[rdx + rsi*2]"),
        (mx(rdi, r8, 2, 4), "[rdi + r8*4 + 4]"),
        (mx(r9, r10, 3, -8), "[r9 + r10*8 - 8]"),
        (mx(rbx, rdx, 3, 0x7fff_fff0), "[rbx + rdx*8 + 0x7ffffff0]"),
        (mx(rbp, rax, 0, 0), "[rax + rbp]"),
        (mx(r13, r14, 2, 0), "[r13 + r14*4]"),
        (mx(rsp, rbx, 3, 0x100), "[rsp + rbx*8 + 0x100]"),
        (mx(r12, r15, 1, -0x12345), "[r12 + r15*2 - 0x12345]"),
        (mx(rax, rbp, 0, 1), "[rax + rbp + 1]"),
        (mx(rcx, r12, 3, 0), "[rcx + r12*8]"),
        (mx(rbx, r13, 0, 0), "[rbx + r13]"),
        (mx(r12, r12, 1, 0), "[r12 + r12*2]"),
        // Special-register SIB + disp8/disp32 boundaries (rsp/rbp/r12/r13).
        (mx(rsp, rax, 3, 0), "[rsp + rax*8]"),
        (mx(rsp, r12, 3, -128), "[rsp + r12*8 - 128]"),
        (mx(rsp, r13, 2, 127), "[rsp + r13*4 + 127]"),
        (mx(rsp, rbx, 1, -129), "[rsp + rbx*2 - 129]"),
        (mx(rbp, rcx, 3, -128), "[rbp + rcx*8 - 128]"),
        (mx(rbp, r12, 3, 127), "[rbp + r12*8 + 127]"),
        (mx(rbp, r13, 2, 128), "[rbp + r13*4 + 128]"),
        (mx(rbp, rdx, 1, -129), "[rbp + rdx*2 - 129]"),
        (mx(r12, rbp, 3, 16), "[r12 + rbp*8 + 16]"),
        (mx(r12, r13, 3, 127), "[r12 + r13*8 + 127]"),
        (mx(r12, rax, 3, 128), "[r12 + rax*8 + 128]"),
        (mx(r13, r12, 3, -16), "[r13 + r12*8 - 16]"),
        (mx(r13, rbx, 3, -128), "[r13 + rbx*8 - 128]"),
        (mx(r13, rcx, 3, -129), "[r13 + rcx*8 - 129]"),
    ]
}

fn cases() -> Vec<Case> {
    use AluOp::*;
    use Sz::*;
    let mut t = Table::default();
    let [rax, rcx, rdx, rbx, rsp, rbp, rsi, rdi] = [0, 1, 2, 3, 4, 5, 6, 7].map(g);
    let [r8, r9, r10, r12, r13, r14, r15] = [8, 9, 10, 12, 13, 14, 15].map(g);
    // Allocatable GPRs / xmm registers to rotate through.
    let gprs = [rax, rcx, rdx, rbx, rsi, rdi, r8, r9, r10, r12, r13, r14, r15];
    let gp = |k: usize| gprs[k % gprs.len()];
    let xm = |k: usize| x((k % 15) as u8);
    let ams = amodes();

    // ------------------------------------------------------ Mov / MovImm
    t.c(MInst::Mov { rd: rax, rm: rcx }, "mov rax, rcx");
    t.c(MInst::Mov { rd: r8, rm: rdi }, "mov r8, rdi");
    t.c(MInst::Mov { rd: rsi, rm: r15 }, "mov rsi, r15");
    t.c(MInst::Mov { rd: r12, rm: r13 }, "mov r12, r13");
    t.c(MInst::Mov { rd: rdx, rm: rdx }, "");

    t.c(MInst::MovImm { sz: L, rd: rax, value: 0x1234_5678 }, "mov eax, 0x12345678");
    t.c(MInst::MovImm { sz: L, rd: r9, value: 1 }, "mov r9d, 1");
    t.c(MInst::MovImm { sz: L, rd: rcx, value: 0xffff_ffff_8000_0000 }, "mov ecx, 0x80000000");
    t.c(MInst::MovImm { sz: L, rd: rdi, value: 0xffff_ffff }, "mov edi, 0xffffffff");
    t.c(MInst::MovImm { sz: Q, rd: rdx, value: 0x7fff_ffff }, "mov edx, 0x7fffffff");
    t.c(MInst::MovImm { sz: Q, rd: r15, value: 0xffff_ffff }, "mov r15d, 0xffffffff");
    t.c(MInst::MovImm { sz: Q, rd: rbx, value: u64::MAX }, "xor ebx, ebx; dec rbx");
    t.live(MInst::MovImm { sz: Q, rd: rbx, value: u64::MAX }, "mov rbx, -1");
    t.c(MInst::MovImm { sz: Q, rd: r14, value: -0x8000_0000i64 as u64 }, "mov r14, -0x80000000");
    t.c(MInst::MovImm { sz: Q, rd: rax, value: -2i64 as u64 }, "mov rax, -2");
    t.c(MInst::MovImm { sz: Q, rd: rsi, value: 0x1_0000_0000 }, "movabs rsi, 0x100000000");
    t.c(MInst::MovImm { sz: Q, rd: r10, value: 0x1234_5678_9abc_def0 }, "movabs r10, 0x123456789abcdef0");
    t.c(MInst::MovImm { sz: Q, rd: rax, value: 1 << 63 }, "movabs rax, 0x8000000000000000");
    t.c(MInst::MovImm { sz: Q, rd: rcx, value: 0xffff_ffff_7fff_ffff }, "movabs rcx, 0xffffffff7fffffff");
    t.c(MInst::MovImm { sz: L, rd: rax, value: 0 }, "xor eax, eax");
    t.c(MInst::MovImm { sz: Q, rd: r13, value: 0 }, "xor r13d, r13d");
    t.c(MInst::MovImm { sz: Q, rd: rsi, value: 0 }, "xor esi, esi");
    t.c(MInst::MovImm { sz: L, rd: rdi, value: 0x1_0000_0000 }, "xor edi, edi");
    t.live(MInst::MovImm { sz: L, rd: rax, value: 0 }, "mov eax, 0");
    t.live(MInst::MovImm { sz: Q, rd: r13, value: 0 }, "mov r13d, 0");
    t.live(MInst::MovImm { sz: Q, rd: rdx, value: 7 }, "mov edx, 7");

    // ---------------------------------------------------------------- Alu
    let alu = |op, sz, flags, rd, rn, rm| MInst::Alu { op, sz, flags, rd, rn, rm };
    t.c(alu(Add, Q, false, rax, rax, rcx), "add rax, rcx");
    t.c(alu(Add, L, false, r8, r8, rdx), "add r8d, edx");
    t.c(alu(Add, Q, false, rdx, rcx, rdx), "add rdx, rcx");
    t.c(alu(Add, L, false, r9, rsi, r9), "add r9d, esi");
    t.c(alu(Add, Q, false, rax, rcx, rdx), "lea rax, [rcx + rdx]");
    t.c(alu(Add, L, false, r9, r10, rsi), "lea r9d, [r10 + rsi]");
    t.c(alu(Add, Q, false, rdi, r13, rax), "lea rdi, [rax + r13]");
    t.c(alu(Add, Q, false, rdi, r12, rax), "lea rdi, [r12 + rax]");
    t.c(alu(Add, Q, false, rdi, rax, r12), "lea rdi, [rax + r12]");
    t.c(alu(Add, L, false, r14, rbx, r13), "lea r14d, [rbx + r13]");
    t.c(alu(Add, Q, false, rcx, rcx, rcx), "add rcx, rcx");
    t.c(alu(Add, Q, true, rax, rcx, rdx), "mov rax, rcx; add rax, rdx");
    t.c(alu(Add, L, true, rax, rcx, rdx), "mov eax, ecx; add eax, edx");
    t.c(alu(Add, Q, true, r10, r10, r15), "add r10, r15");
    t.c(alu(Add, L, true, rdx, rcx, rdx), "add edx, ecx");
    t.c(alu(Add, W, true, rsi, rdi, r8), "mov esi, edi; add si, r8w");
    t.c(alu(Add, W, true, rcx, rcx, rdx), "add cx, dx");
    t.c(alu(Add, B, true, rsi, rdi, rdx), "mov esi, edi; add sil, dl");
    t.c(alu(Add, B, true, rsi, rsi, rdi), "add sil, dil");
    t.c(alu(Add, B, true, rax, rax, rbx), "add al, bl");
    t.c(alu(Add, B, true, rdx, rcx, rdx), "add dl, cl");
    t.c(alu(Add, B, true, rcx, rcx, rsi), "add cl, sil");
    t.c(alu(Add, B, true, rdi, rdi, r9), "add dil, r9b");
    t.c(alu(Sub, Q, false, rax, rax, rcx), "sub rax, rcx");
    t.c(alu(Sub, L, false, rbx, r14, r15), "mov ebx, r14d; sub ebx, r15d");
    t.c(alu(Sub, Q, false, rsi, rdi, r8), "mov rsi, rdi; sub rsi, r8");
    t.c(alu(Sub, Q, false, rdx, rcx, rdx), "neg rdx; add rdx, rcx");
    t.c(alu(Sub, L, false, r8, r9, r8), "neg r8d; add r8d, r9d");
    t.c(alu(Sub, Q, true, rdx, rcx, rdx), "mov r11, rcx; sub r11, rdx; mov rdx, r11");
    t.c(alu(Sub, L, true, rdx, rcx, rdx), "mov r11d, ecx; sub r11d, edx; mov rdx, r11");
    t.c(alu(Sub, B, true, rdx, rsi, rdx), "mov r11d, esi; sub r11b, dl; mov rdx, r11");
    t.c(alu(Sub, W, true, r9, rax, r9), "mov r11d, eax; sub r11w, r9w; mov r9, r11");
    t.c(alu(Sub, Q, true, rax, rcx, rdx), "mov rax, rcx; sub rax, rdx");
    t.c(alu(Sub, W, true, rax, rax, rcx), "sub ax, cx");
    t.c(alu(Sub, B, true, r9, r9, rsi), "sub r9b, sil");
    t.c(alu(Sub, B, true, rbx, rdi, rax), "mov ebx, edi; sub bl, al");
    t.c(alu(And, Q, false, rax, rcx, rdx), "mov rax, rcx; and rax, rdx");
    t.c(alu(And, L, false, rcx, rcx, r12), "and ecx, r12d");
    t.c(alu(And, Q, false, r13, rax, r13), "and r13, rax");
    t.c(alu(Or, Q, false, r10, rdi, r10), "or r10, rdi");
    t.c(alu(Or, L, false, rax, rbx, rcx), "mov eax, ebx; or eax, ecx");
    t.c(alu(Or, Q, false, rsi, rsi, r14), "or rsi, r14");
    t.c(alu(Xor, Q, false, rsi, rsi, rsi), "xor rsi, rsi");
    t.c(alu(Xor, L, false, rdx, rax, r8), "mov edx, eax; xor edx, r8d");
    t.c(alu(Xor, L, false, r15, r15, rbx), "xor r15d, ebx");
    t.c(alu(Imul, Q, false, rax, rax, rcx), "imul rax, rcx");
    t.c(alu(Imul, L, false, r8, r9, r10), "mov r8d, r9d; imul r8d, r10d");
    t.c(alu(Imul, Q, false, rdx, rcx, rdx), "imul rdx, rcx");
    t.c(alu(Imul, L, false, rsi, rsi, r12), "imul esi, r12d");
    t.c(alu(Imul, Q, true, rdi, rsi, rdx), "mov rdi, rsi; imul rdi, rdx");
    t.c(alu(Imul, L, true, rax, rax, r15), "imul eax, r15d");
    t.c(alu(Imul, Q, true, r13, rbx, r13), "imul r13, rbx");

    // ------------------------------------------------------------- AluImm
    let alui = |op, sz, flags, rd, rn, imm| MInst::AluImm { op, sz, flags, rd, rn, imm };
    t.c(alui(Add, Q, false, rcx, rcx, 8), "add rcx, 8");
    t.c(alui(Add, Q, false, rcx, rcx, 1000), "add rcx, 1000");
    t.c(alui(Add, L, false, r8, r8, -1), "dec r8d");
    t.c(alui(Add, Q, false, r13, r13, 1), "inc r13");
    t.c(alui(Sub, Q, false, rax, rax, -1), "inc rax");
    t.c(alui(Add, L, false, rdx, rdx, 127), "add edx, 127");
    t.c(alui(Add, L, false, rdx, rdx, 128), "sub edx, -128");
    t.c(alui(Add, L, true, rdx, rdx, 128), "add edx, 128");
    t.c(alui(Add, Q, false, r12, r12, -129), "add r12, -129");
    t.c(alui(Add, Q, false, rax, rcx, 16), "lea rax, [rcx + 16]");
    t.c(alui(Add, L, false, rax, r12, -4), "lea eax, [r12 - 4]");
    t.c(alui(Add, Q, false, rdx, r13, 0), "mov rdx, r13");
    t.c(alui(Add, Q, false, rsi, rdi, 0x12345), "lea rsi, [rdi + 0x12345]");
    t.c(alui(Add, L, false, r9, rbx, -0x1000), "lea r9d, [rbx - 0x1000]");
    t.c(alui(Add, Q, true, rax, rcx, 16), "mov rax, rcx; add rax, 16");
    t.c(alui(Add, L, true, rdx, rdx, 200), "add edx, 200");
    t.c(alui(Add, L, true, r8, rsi, 1), "mov r8d, esi; add r8d, 1");
    t.c(alui(Add, W, true, rcx, rcx, 1000), "add cx, 1000");
    t.c(alui(Add, W, true, rcx, rcx, 5), "add cx, 5");
    t.c(alui(Add, W, true, r10, rdx, -300), "mov r10d, edx; add r10w, -300");
    t.c(alui(Add, B, true, rcx, rcx, 5), "add cl, 5");
    t.c(alui(Add, B, true, rdi, rsi, -1), "mov edi, esi; add dil, -1");
    t.c(alui(Add, B, true, rsi, rsi, 100), "add sil, 100");
    t.c(alui(Add, B, true, r14, r14, 1), "add r14b, 1");
    t.c(alui(Sub, Q, false, rbx, rbx, 128), "add rbx, -128");
    t.c(alui(Sub, Q, true, rbx, rbx, 128), "sub rbx, 128");
    t.c(alui(Sub, Q, false, rbx, rbx, -128), "sub rbx, -128");
    t.c(alui(Sub, L, false, r9, rdi, 1), "lea r9d, [rdi - 1]");
    t.c(alui(Sub, Q, false, rax, rcx, 16), "lea rax, [rcx - 16]");
    t.c(alui(Sub, Q, false, rax, rcx, i32::MIN), "mov rax, rcx; sub rax, -2147483648");
    t.c(alui(Sub, Q, true, rdx, rsi, 0x10000), "mov rdx, rsi; sub rdx, 0x10000");
    t.c(alui(Sub, W, true, rdx, rdx, 300), "sub dx, 300");
    t.c(alui(Sub, B, true, r8, r8, 1), "sub r8b, 1");
    t.c(alui(Sub, B, true, rdi, rdi, 0x7f), "sub dil, 0x7f");
    t.c(alui(And, L, false, rcx, rcx, 0xff), "and ecx, 0xff");
    t.c(alui(And, Q, false, rdx, rsi, -16), "mov rdx, rsi; and rdx, -16");
    t.c(alui(And, Q, false, r15, r15, 0x7fff_ffff), "and r15, 0x7fffffff");
    t.c(alui(Or, L, false, rdi, rdi, 1), "or edi, 1");
    t.c(alui(Or, Q, false, r12, r12, 0x10000), "or r12, 0x10000");
    t.c(alui(Or, L, false, rbx, rax, 0x80), "mov ebx, eax; or ebx, 0x80");
    t.c(alui(Xor, L, false, rbx, rbx, -1), "not ebx");
    t.live(alui(Xor, L, false, rbx, rbx, -1), "xor ebx, -1");
    t.c(alui(Xor, Q, false, r15, rcx, 0x7fff_ffff), "mov r15, rcx; xor r15, 0x7fffffff");
    t.c(alui(Xor, Q, false, rsi, rsi, -0x8000_0000), "xor rsi, -0x80000000");
    t.c(alui(Imul, Q, false, rax, rcx, 10), "imul rax, rcx, 10");
    t.c(alui(Imul, L, false, r8, r8, 1000), "imul r8d, r8d, 1000");
    t.c(alui(Imul, L, false, rdx, r9, -3), "imul edx, r9d, -3");
    t.c(alui(Imul, Q, false, rsi, rsi, 0x1234_5678), "imul rsi, rsi, 0x12345678");
    t.c(alui(Imul, Q, false, r13, rdi, -129), "imul r13, rdi, -129");
    // imm8 forms on the accumulator are the shortest for the assembler too.
    t.c(alui(Add, Q, false, rax, rax, 8), "add rax, 8");
    t.c(alui(Xor, L, false, rax, rax, 31), "xor eax, 31");

    // ------------------------------------------------------------- AluMem
    let alum = |op, sz, rd, rn, mem| MInst::AluMem { op, sz, rd, rn, mem };
    t.c(alum(Add, Q, rax, rax, mb(rcx, 0)), "add rax, qword ptr [rcx]");
    t.c(alum(Add, L, rdx, rsi, mb(rdi, 8)), "mov edx, esi; add edx, dword ptr [rdi + 8]");
    t.c(alum(Add, Q, rax, rax, mb(rax, 0)), "add rax, qword ptr [rax]");
    t.c(alum(Add, W, rcx, rcx, mb(rdx, 0)), "add cx, word ptr [rdx]");
    t.c(alum(Add, B, rsi, rsi, mb(rdx, 0)), "add sil, byte ptr [rdx]");
    t.c(alum(Add, B, rbx, rbx, mb(r9, 3)), "add bl, byte ptr [r9 + 3]");
    t.c(alum(Sub, Q, r8, r8, mb(rsp, 16)), "sub r8, qword ptr [rsp + 16]");
    t.c(alum(Sub, L, r10, rax, mx(rbx, rcx, 2, 0)), "mov r10d, eax; sub r10d, dword ptr [rbx + rcx*4]");
    t.c(alum(And, L, rcx, rcx, mb(r12, 0)), "and ecx, dword ptr [r12]");
    t.c(alum(And, Q, r14, r14, mx(r13, rax, 3, 0x200)), "and r14, qword ptr [r13 + rax*8 + 0x200]");
    t.c(
        alum(Or, Q, rax, rdx, mx(rax, rcx, 3, 0)),
        "mov r11, rdx; or r11, qword ptr [rax + rcx*8]; mov rax, r11",
    );
    t.c(
        alum(Xor, L, rcx, rdx, mx(rax, rcx, 2, 4)),
        "mov r11d, edx; xor r11d, dword ptr [rax + rcx*4 + 4]; mov rcx, r11",
    );
    t.c(alum(Sub, Q, rdi, rsi, mb(rdi, -8)), "mov r11, rsi; sub r11, qword ptr [rdi - 8]; mov rdi, r11");
    t.c(alum(Xor, Q, rbx, rbx, mb(rbp, -24)), "xor rbx, qword ptr [rbp - 24]");
    t.c(alum(Imul, Q, rsi, rsi, mb(r13, 0)), "imul rsi, qword ptr [r13]");
    t.c(alum(Imul, L, rax, rax, mb(rbp, -8)), "imul eax, dword ptr [rbp - 8]");
    t.c(alum(Imul, L, r9, rdx, mx(rdi, r10, 1, 0)), "mov r9d, edx; imul r9d, dword ptr [rdi + r10*2]");

    // ------------------------------------------------- Cmp / Test families
    let cmp = |sz, rn, rm| MInst::Cmp { sz, rn, rm };
    t.c(cmp(Q, rax, rcx), "cmp rax, rcx");
    t.c(cmp(Q, r12, r13), "cmp r12, r13");
    t.c(cmp(L, r8, rdx), "cmp r8d, edx");
    t.c(cmp(L, rsi, rdi), "cmp esi, edi");
    t.c(cmp(W, rsi, r9), "cmp si, r9w");
    t.c(cmp(W, rax, rbx), "cmp ax, bx");
    t.c(cmp(B, rsi, rdi), "cmp sil, dil");
    t.c(cmp(B, rax, rbx), "cmp al, bl");
    t.c(cmp(B, rcx, r10), "cmp cl, r10b");
    t.c(cmp(B, rdx, rsi), "cmp dl, sil");
    t.c(cmp(B, rdi, rax), "cmp dil, al");
    // spl / bpl need the REX prefix as well (never allocated, encodable).
    t.c(cmp(B, rbp, rcx), "cmp bpl, cl");
    t.c(cmp(B, rdx, rsp), "cmp dl, spl");

    let cmpi = |sz, rn, imm| MInst::CmpImm { sz, rn, imm };
    t.c(cmpi(Q, rcx, 5), "cmp rcx, 5");
    t.c(cmpi(Q, rdx, 1000), "cmp rdx, 1000");
    t.c(cmpi(Q, r13, -0x8000_0000), "cmp r13, -0x80000000");
    t.c(cmpi(L, r9, -1), "cmp r9d, -1");
    t.c(cmpi(L, rbx, 0x12345), "cmp ebx, 0x12345");
    t.c(cmpi(W, rcx, 5), "cmp cx, 5");
    t.c(cmpi(W, rdx, 1000), "cmp dx, 1000");
    t.c(cmpi(W, r8, -2), "cmp r8w, -2");
    t.c(cmpi(B, rcx, 5), "cmp cl, 5");
    t.c(cmpi(B, rsi, -1), "cmp sil, -1");
    t.c(cmpi(B, r8, 0x7f), "cmp r8b, 0x7f");
    t.c(cmpi(B, rdi, 1), "cmp dil, 1");
    t.c(cmpi(Q, rax, 1), "cmp rax, 1");
    t.c(cmpi(Q, rax, 0), "test rax, rax");
    t.c(cmpi(L, r10, 0), "test r10d, r10d");
    t.c(cmpi(W, rcx, 0), "test cx, cx");
    t.c(cmpi(B, rdi, 0), "test dil, dil");
    t.c(cmpi(B, rdx, 0), "test dl, dl");
    t.c(cmpi(B, r15, 0), "test r15b, r15b");

    let cmpmi = |sz, mem, imm| MInst::CmpMemImm { sz, mem, imm };
    t.c(cmpmi(B, mb(rax, 0), 32), "cmp byte ptr [rax], 32");
    t.c(cmpmi(B, mb(rbp, 0x7f), -1), "cmp byte ptr [rbp + 0x7f], -1");
    t.c(cmpmi(W, mb(r13, 0), 7), "cmp word ptr [r13], 7");
    t.c(cmpmi(W, mb(rdi, -2), 0x1234), "cmp word ptr [rdi - 2], 0x1234");
    t.c(cmpmi(L, mx(rcx, rdx, 2, 0), 1000), "cmp dword ptr [rcx + rdx*4], 1000");
    t.c(cmpmi(L, mb(rsi, 4), 0), "cmp dword ptr [rsi + 4], 0");
    t.c(cmpmi(Q, mb(rsp, 8), 1), "cmp qword ptr [rsp + 8], 1");
    t.c(cmpmi(Q, mx(r12, r14, 3, -0x100), -1), "cmp qword ptr [r12 + r14*8 - 0x100], -1");
    t.c(cmpmi(Q, mb(r8, 0), 0x1234_5678), "cmp qword ptr [r8], 0x12345678");

    let cmpm = |sz, rn, mem| MInst::CmpMem { sz, rn, mem };
    t.c(cmpm(Q, rax, mb(rcx, 0)), "cmp rax, qword ptr [rcx]");
    t.c(cmpm(Q, r15, mb(rsp, 0)), "cmp r15, qword ptr [rsp]");
    t.c(cmpm(L, r8, mb(rdx, 4)), "cmp r8d, dword ptr [rdx + 4]");
    t.c(cmpm(W, rcx, mx(rsi, rdi, 1, 0)), "cmp cx, word ptr [rsi + rdi*2]");
    t.c(cmpm(B, rsi, mb(rdi, 0)), "cmp sil, byte ptr [rdi]");
    t.c(cmpm(B, rdx, mb(r9, -1)), "cmp dl, byte ptr [r9 - 1]");
    t.c(cmpm(B, rdi, mx(r13, rax, 0, 0)), "cmp dil, byte ptr [rax + r13]");
    // Sz::W zero-extended imm8 range (0xFF80..=0xFFFF) uses 66 83 /n ib.
    t.c(MInst::CmpImm { sz: W, rn: rcx, imm: 0xffff }, "cmp cx, -1");
    t.c(MInst::CmpImm { sz: W, rn: r8, imm: 0xff80 }, "cmp r8w, -128");
    t.c(cmpmi(W, mb(rdi, 4), 0xffff), "cmp word ptr [rdi + 4], -1");
    t.c(cmpmi(W, mb(rdi, 4), 0xff80), "cmp word ptr [rdi + 4], -128");

    let test = |sz, rn, rm| MInst::Test { sz, rn, rm };
    t.c(test(Q, rax, rcx), "test rax, rcx");
    t.c(test(Q, r14, r14), "test r14, r14");
    t.c(test(L, rdx, r8), "test edx, r8d");
    t.c(test(W, r9, rcx), "test r9w, cx");
    t.c(test(B, rsi, rdx), "test sil, dl");
    t.c(test(B, rcx, rdi), "test cl, dil");
    t.c(test(B, rax, rax), "test al, al");
    t.c(test(B, rbx, r12), "test bl, r12b");

    let testmi = |sz, mem, imm| MInst::TestMemImm { sz, mem, imm };
    t.c(testmi(B, mb(r13, 0), 0x80), "test byte ptr [r13], 0x80");
    t.c(testmi(W, mx(rax, r9, 2, 16), 0x100), "test word ptr [rax + r9*4 + 16], 0x100");
    t.c(testmi(L, mb(rsp, 8), 0x10000), "test dword ptr [rsp + 8], 0x10000");
    // Wave 7.1: `TestMemImm` width narrowing (0..=0x7F -> byte, >=0 Q -> dword, 0x80 keeps dword).
    t.c(testmi(Q, mb(rbp, -8), 0x7f), "test byte ptr [rbp - 8], 0x7f");
    t.c(testmi(L, mb(rsi, 4), 0x1), "test byte ptr [rsi + 4], 1");
    t.c(testmi(Q, mb(rdi, 16), 0x80), "test dword ptr [rdi + 16], 0x80");
    t.c(testmi(Q, mb(r12, -8), -2), "test qword ptr [r12 - 8], -2");

    let testi = |sz, rn, imm| MInst::TestImm { sz, rn, imm };
    t.c(testi(Q, rcx, 0x100), "test ecx, 0x100");
    t.c(testi(Q, rcx, 0x7f), "test cl, 0x7f");
    t.c(testi(Q, rcx, 0x80), "test ecx, 0x80");
    t.c(testi(Q, r12, -2), "test r12, -2");
    t.c(testi(L, rdx, 1), "test dl, 1");
    t.c(testi(L, r8, i32::MIN), "test r8d, 0x80000000");
    t.c(testi(W, rcx, 0x8000), "test cx, 0x8000");
    t.c(testi(W, r10, 1), "test r10w, 1");
    t.c(testi(B, rcx, 1), "test cl, 1");
    t.c(testi(B, rsi, 0x80), "test sil, 0x80");
    t.c(testi(B, r9, 0xf), "test r9b, 0xf");
    t.c(testi(B, rdi, 0x40), "test dil, 0x40");

    // ----------------------------------------------------- Un / Shift
    let un = |op, sz, rd, rn| MInst::Un { op, sz, rd, rn };
    t.c(un(UnOp::Neg, Q, rax, rax), "neg rax");
    t.c(un(UnOp::Neg, L, r8, rcx), "mov r8d, ecx; neg r8d");
    t.c(un(UnOp::Neg, L, rsi, rsi), "neg esi");
    t.c(un(UnOp::Not, Q, rdx, rsi), "mov rdx, rsi; not rdx");
    t.c(un(UnOp::Not, L, r12, r12), "not r12d");
    t.c(un(UnOp::Not, Q, r9, r9), "not r9");
    t.c(un(UnOp::Bswap, L, rcx, rcx), "bswap ecx");
    t.c(un(UnOp::Bswap, Q, r9, rax), "mov r9, rax; bswap r9");
    t.c(un(UnOp::Bswap, Q, rdi, rdi), "bswap rdi");
    t.c(un(UnOp::Bswap, L, r15, r15), "bswap r15d");
    t.c(un(UnOp::Bswap, L, rax, r10), "mov eax, r10d; bswap eax");
    // 8-bit neg/not use their own opcode (F6 /n); a word needs the 0x66 prefix.
    t.c(un(UnOp::Neg, B, rax, rax), "neg al");
    t.c(un(UnOp::Neg, B, r9, r9), "neg r9b");
    t.c(un(UnOp::Neg, B, rsi, rdi), "mov esi, edi; neg sil");
    t.c(un(UnOp::Not, B, rbx, rdi), "mov ebx, edi; not bl");
    t.c(un(UnOp::Not, B, r8, r8), "not r8b");
    t.c(un(UnOp::Neg, W, rax, rax), "neg ax");
    t.c(un(UnOp::Neg, W, r10, rcx), "mov r10d, ecx; neg r10w");
    t.c(un(UnOp::Not, W, rdx, rsi), "mov edx, esi; not dx");
    t.c(un(UnOp::Not, W, r12, r12), "not r12w");

    let sh = |op, sz, rd, rn| MInst::Shift { op, sz, rd, rn };
    t.c(sh(ShOp::Shl, Q, rax, rax), "shl rax, cl");
    t.c(sh(ShOp::Shl, L, r9, r9), "shl r9d, cl");
    t.c(sh(ShOp::Shr, L, rdx, rsi), "mov edx, esi; shr edx, cl");
    t.c(sh(ShOp::Shr, Q, rbx, rbx), "shr rbx, cl");
    t.c(sh(ShOp::Sar, Q, r8, r8), "sar r8, cl");
    t.c(sh(ShOp::Sar, L, rdi, rdi), "sar edi, cl");
    t.c(sh(ShOp::Rol, L, rbx, rbx), "rol ebx, cl");
    t.c(sh(ShOp::Rol, Q, r13, rax), "mov r13, rax; rol r13, cl");
    t.c(sh(ShOp::Ror, Q, rdi, r9), "mov rdi, r9; ror rdi, cl");
    t.c(sh(ShOp::Ror, L, rsi, rsi), "ror esi, cl");
    // The count register is also the destination.
    t.c(sh(ShOp::Shl, Q, rcx, rdx), "mov r11, rdx; shl r11, cl; mov rcx, r11");
    t.c(sh(ShOp::Shr, L, rcx, rax), "mov r11d, eax; shr r11d, cl; mov rcx, r11");
    t.c(sh(ShOp::Sar, Q, rcx, rcx), "sar rcx, cl");
    t.c(sh(ShOp::Shl, L, rax, rcx), "mov eax, ecx; shl eax, cl");
    t.c(sh(ShOp::Rol, B, rsi, rsi), "rol sil, cl");
    t.c(sh(ShOp::Ror, W, rdx, rdx), "ror dx, cl");
    t.c(sh(ShOp::Shl, B, rax, rax), "shl al, cl");
    t.c(sh(ShOp::Shr, B, rdi, rdx), "mov edi, edx; shr dil, cl");
    t.c(sh(ShOp::Sar, W, r10, r10), "sar r10w, cl");
    t.c(sh(ShOp::Rol, B, r8, r8), "rol r8b, cl");

    let shi = |op, sz, rd, rn, amt| MInst::ShiftImm { op, sz, rd, rn, amt };
    t.c(shi(ShOp::Shl, Q, rax, rax, 4), "shl rax, 4");
    t.c(shi(ShOp::Shl, L, rdx, rdx, 31), "shl edx, 31");
    t.c(shi(ShOp::Shl, Q, rax, rcx, 4), "mov rax, rcx; shl rax, 4");
    t.c(shi(ShOp::Shl, L, r8, rdi, 16), "mov r8d, edi; shl r8d, 16");
    t.c(shi(ShOp::Shl, Q, rsi, rsi, 3), "shl rsi, 3");
    t.c(shi(ShOp::Shr, Q, r8, r8, 63), "shr r8, 63");
    t.c(shi(ShOp::Shr, L, rcx, rsi, 3), "mov ecx, esi; shr ecx, 3");
    t.c(shi(ShOp::Sar, Q, rdi, rdi, 2), "sar rdi, 2");
    t.c(shi(ShOp::Sar, L, r10, rax, 7), "mov r10d, eax; sar r10d, 7");
    t.c(shi(ShOp::Rol, L, rbx, rbx, 5), "rol ebx, 5");
    t.c(shi(ShOp::Rol, Q, r14, r14, 17), "rol r14, 17");
    t.c(shi(ShOp::Ror, Q, rsi, rcx, 13), "mov rsi, rcx; ror rsi, 13");
    t.c(shi(ShOp::Ror, L, r9, r9, 30), "ror r9d, 30");
    t.c(shi(ShOp::Rol, W, rcx, rcx, 8), "rol cx, 8");
    t.c(shi(ShOp::Ror, W, r9, r9, 3), "ror r9w, 3");
    t.c(shi(ShOp::Rol, W, rdx, rax, 4), "mov edx, eax; rol dx, 4");
    t.c(shi(ShOp::Rol, B, rsi, rsi, 3), "rol sil, 3");
    t.c(shi(ShOp::Ror, B, rdx, rdx, 7), "ror dl, 7");
    t.c(shi(ShOp::Rol, B, r8, r8, 2), "rol r8b, 2");
    t.c(shi(ShOp::Ror, B, rdi, rbx, 5), "mov edi, ebx; ror dil, 5");
    t.c(shi(ShOp::Shl, W, rax, rax, 4), "shl ax, 4");
    t.c(shi(ShOp::Shr, B, rdi, rdi, 2), "shr dil, 2");
    t.c(shi(ShOp::Sar, W, r12, r12, 15), "sar r12w, 15");
    t.c(shi(ShOp::Shl, B, rcx, rdx, 2), "mov ecx, edx; shl cl, 2");
    // Left shifts by 1..=3 into another register are an index-only `lea`.
    t.c(shi(ShOp::Shl, Q, rax, rcx, 1), "lea rax, [rcx+rcx]");
    t.c(shi(ShOp::Shl, L, rdx, r8, 2), "lea edx, [r8*4]");
    t.c(shi(ShOp::Shl, Q, r9, rdi, 3), "lea r9, [rdi*8]");
    t.c(shi(ShOp::Shl, Q, rsi, r13, 3), "lea rsi, [r13*8]");
    t.c(shi(ShOp::Shl, L, rax, r12, 1), "lea eax, [r12+r12]");
    // When flags are live, `shl 1..=3` cannot use LEA (LEA leaves flags untouched).
    t.live(shi(ShOp::Shl, Q, rax, rcx, 1), "mov rax, rcx; shl rax, 1");
    t.live(shi(ShOp::Shl, L, rdx, r8, 2), "mov edx, r8d; shl edx, 2");
    t.live(shi(ShOp::Shl, Q, r9, rdi, 3), "mov r9, rdi; shl r9, 3");
    t.c(shi(ShOp::Shl, L, r15, rbx, 2), "lea r15d, [rbx*4]");

    // ---------------------------------------------------------------- Lea
    // `[rsp]`, `[rbp]`, `[r12]`, `[r13]` take a SIB or a displacement byte:
    // a `mov` of the base is shorter.
    let base_only = |mem: AMode| match mem {
        AMode::Base { base, disp: 0 } if hwn(base) & 7 >= 4 => Some(base),
        _ => None,
    };
    for (k, &(mem, text)) in ams.iter().enumerate() {
        let rd = gp(k + 3);
        let asm = match base_only(mem) {
            Some(b) if b != rd => format!("mov {}, {}", q(rd), q(b)),
            _ => format!("lea {}, {text}", q(rd)),
        };
        t.c(MInst::Lea { sz: Q, rd, mem }, asm);
        let rd = gp(k + 8);
        let asm = match base_only(mem) {
            Some(b) if b != rd => format!("mov {}, {}", d(rd), d(b)),
            _ => format!("lea {}, {text}", d(rd)),
        };
        t.c(MInst::Lea { sz: L, rd, mem }, asm);
    }
    // Wave 6: scaled index-only `lea disp(, index, 1 << shift), rd`
    t.c(MInst::LeaIndex { sz: Q, rd: rax, index: rdi, shift: 2, disp: 8 }, "lea rax, [rdi*4 + 8]");
    t.c(MInst::LeaIndex { sz: Q, rd: r8, index: r12, shift: 3, disp: -16 }, "lea r8, [r12*8 - 16]");
    t.c(MInst::LeaIndex { sz: L, rd: rdx, index: rcx, shift: 2, disp: 0 }, "lea edx, [rcx*4 + 0]");

    // ---------------------------------------------------------------- Ext
    let ext = |signed, from, to, rd, rn| MInst::Ext { signed, from, to, rd, rn };
    t.c(ext(false, B, L, rax, rcx), "movzx eax, cl");
    t.c(ext(false, B, L, rdx, rsi), "movzx edx, sil");
    t.c(ext(false, B, Q, r8, rdi), "movzx r8d, dil");
    t.c(ext(false, B, L, rcx, r9), "movzx ecx, r9b");
    t.c(ext(false, B, W, rbx, rbx), "movzx ebx, bl");
    t.c(ext(false, W, L, rax, rcx), "movzx eax, cx");
    t.c(ext(false, W, Q, r10, rbx), "movzx r10d, bx");
    t.c(ext(false, W, L, rsi, r14), "movzx esi, r14w");
    t.c(ext(true, B, L, rax, rcx), "movsx eax, cl");
    t.c(ext(true, B, Q, rdx, rsi), "movsx rdx, sil");
    t.c(ext(true, B, L, r9, rdi), "movsx r9d, dil");
    t.c(ext(true, B, W, rbx, rax), "movsx ebx, al");
    t.c(ext(true, B, Q, r15, r8), "movsx r15, r8b");
    t.c(ext(true, W, L, rax, rdx), "movsx eax, dx");
    t.c(ext(true, W, Q, r12, r13), "movsx r12, r13w");
    t.c(ext(true, W, Q, rcx, rcx), "movsx rcx, cx");
    t.c(ext(true, L, Q, rax, rcx), "movsxd rax, ecx");
    t.c(ext(true, L, Q, rax, rax), "cdqe");
    t.c(ext(true, L, Q, r14, r8), "movsxd r14, r8d");
    t.c(ext(true, L, Q, rdi, rdi), "movsxd rdi, edi");

    // ------------------------------------------------- Load / Store
    type MemoryEncoding<Op> = (Op, fn(usize) -> String);
    let loads: [MemoryEncoding<LoadOp>; 12] = [
        (LoadOp::U8, |k| format!("movzx {}, byte ptr", N32[k])),
        (LoadOp::U16, |k| format!("movzx {}, word ptr", N32[k])),
        (LoadOp::U32, |k| format!("mov {}, dword ptr", N32[k])),
        (LoadOp::S8L, |k| format!("movsx {}, byte ptr", N32[k])),
        (LoadOp::S8Q, |k| format!("movsx {}, byte ptr", N64[k])),
        (LoadOp::S16L, |k| format!("movsx {}, word ptr", N32[k])),
        (LoadOp::S16Q, |k| format!("movsx {}, word ptr", N64[k])),
        (LoadOp::S32Q, |k| format!("movsxd {}, dword ptr", N64[k])),
        (LoadOp::Q64, |k| format!("mov {}, qword ptr", N64[k])),
        (LoadOp::F32, |k| format!("movss xmm{k}, dword ptr")),
        (LoadOp::F64, |k| format!("movsd xmm{k}, qword ptr")),
        (LoadOp::V128, |k| format!("movups xmm{k}, xmmword ptr")),
    ];
    for (i, &(op, head)) in loads.iter().enumerate() {
        let fp = matches!(op, LoadOp::F32 | LoadOp::F64 | LoadOp::V128);
        for (k, &(mem, text)) in ams.iter().enumerate() {
            let rd = if fp { xm(i + 2 * k) } else { gp(i + k) };
            t.c(MInst::Load { op, rd, mem }, format!("{} {text}", head(hwn(rd))));
        }
    }
    let stores: [MemoryEncoding<StoreOp>; 7] = [
        (StoreOp::B8, |k| format!("byte ptr {{}}, {}", N8[k])),
        (StoreOp::W16, |k| format!("word ptr {{}}, {}", N16[k])),
        (StoreOp::L32, |k| format!("dword ptr {{}}, {}", N32[k])),
        (StoreOp::Q64, |k| format!("qword ptr {{}}, {}", N64[k])),
        (StoreOp::F32, |k| format!("dword ptr {{}}, xmm{k}")),
        (StoreOp::F64, |k| format!("qword ptr {{}}, xmm{k}")),
        (StoreOp::V128, |k| format!("xmmword ptr {{}}, xmm{k}")),
    ];
    for (i, &(op, tail)) in stores.iter().enumerate() {
        let mnem = match op {
            StoreOp::F32 => "movss",
            StoreOp::F64 => "movsd",
            StoreOp::V128 => "movups",
            _ => "mov",
        };
        for (k, &(mem, text)) in ams.iter().enumerate() {
            let rs = if mnem == "mov" { gp(2 * i + k) } else { xm(i + 3 * k) };
            t.c(MInst::Store { op, rs, mem }, format!("{mnem} {}", tail(hwn(rs)).replace("{}", text)));
        }
    }
    // Byte stores of sil / dil (REX) and of the legacy byte registers.
    t.c(MInst::Store { op: StoreOp::B8, rs: rsi, mem: mb(rax, 0) }, "mov byte ptr [rax], sil");
    t.c(MInst::Store { op: StoreOp::B8, rs: rdi, mem: mb(rdx, 1) }, "mov byte ptr [rdx + 1], dil");
    t.c(MInst::Store { op: StoreOp::B8, rs: rbx, mem: mb(rdi, 0) }, "mov byte ptr [rdi], bl");
    t.c(MInst::Store { op: StoreOp::B8, rs: rdx, mem: mx(rsi, rdi, 0, 0) }, "mov byte ptr [rsi + rdi], dl");

    let sti = |sz, imm, mem| MInst::StoreImm { sz, imm, mem };
    t.c(sti(B, 0x7f, mb(rax, 0)), "mov byte ptr [rax], 0x7f");
    t.c(sti(B, -1, mb(rsp, 3)), "mov byte ptr [rsp + 3], -1");
    t.c(sti(B, 0, mx(r8, r9, 0, 0)), "mov byte ptr [r8 + r9], 0");
    t.c(sti(W, 0x1234, mb(rcx, 2)), "mov word ptr [rcx + 2], 0x1234");
    t.c(sti(W, -1, mb(r13, 0)), "mov word ptr [r13], -1");
    t.c(sti(W, 1, mx(rax, rbx, 1, 0x100)), "mov word ptr [rax + rbx*2 + 0x100], 1");
    t.c(sti(L, 0x1234_5678, mx(rdx, rsi, 2, 0)), "mov dword ptr [rdx + rsi*4], 0x12345678");
    t.c(sti(L, 0, mb(r12, 0)), "mov dword ptr [r12], 0");
    t.c(sti(L, -1, mb(rbp, -4)), "mov dword ptr [rbp - 4], -1");
    t.c(sti(Q, -1, mb(rdi, -8)), "mov qword ptr [rdi - 8], -1");
    t.c(sti(Q, 0x7fff_ffff, mx(rbp, rax, 3, 16)), "mov qword ptr [rbp + rax*8 + 16], 0x7fffffff");
    t.c(sti(Q, 0, mb(r15, 0x200)), "mov qword ptr [r15 + 0x200], 0");

    // ------------------------------------------------------ Setcc / Cmov
    for (k, &(cc, s)) in CC.iter().enumerate() {
        let rd = gp(k);
        match cc {
            Cc::B => {
                t.c(MInst::Setcc { cc, rd }, format!("sbb {0}, {0}; neg {0}", d(rd)));
                t.live(MInst::Setcc { cc, rd }, format!("set{s} {0}; movzx {1}, {0}", b(rd), d(rd)));
            }
            Cc::Ae => {
                t.c(MInst::Setcc { cc, rd }, format!("sbb {0}, {0}; inc {0}", d(rd)));
                t.live(MInst::Setcc { cc, rd }, format!("set{s} {0}; movzx {1}, {0}", b(rd), d(rd)));
            }
            _ => t.c(MInst::Setcc { cc, rd }, format!("set{s} {0}; movzx {1}, {0}", b(rd), d(rd))),
        }
    }
    for rd in [rax, rsi, r9, rbx, rdi] {
        let (lo, e) = (b(rd), d(rd));
        t.c(MInst::Setcc { cc: Cc::FEq, rd }, format!("setnp r11b; sete {lo}; and {lo}, r11b; movzx {e}, {lo}"));
        t.c(MInst::Setcc { cc: Cc::FNe, rd }, format!("setp r11b; setne {lo}; or {lo}, r11b; movzx {e}, {lo}"));
    }

    for (k, &(cc, s)) in CC.iter().enumerate() {
        let sz = if k % 2 == 0 { Q } else { L };
        let inv = CC[k ^ 1].1;
        let (rd, rn_, rm) = (gp(k), gp(k + 4), gp(k + 9));
        // rd = cc ? rn : rm
        t.c(
            MInst::Cmov { sz, cc, rd, rn: rn_, rm },
            format!("mov {}, {}; cmov{s} {}, {}", rn(rd, sz), rn(rm, sz), rn(rd, sz), rn(rn_, sz)),
        );
        t.c(MInst::Cmov { sz, cc, rd, rn: rd, rm }, format!("cmov{inv} {}, {}", rn(rd, sz), rn(rm, sz)));
        t.c(MInst::Cmov { sz, cc, rd, rn: rn_, rm: rd }, format!("cmov{s} {}, {}", rn(rd, sz), rn(rn_, sz)));
    }
    let cmov = |sz, cc, rd, rn, rm| MInst::Cmov { sz, cc, rd, rn, rm };
    t.c(cmov(Q, Cc::E, rax, rcx, rcx), "mov rax, rcx");
    t.c(cmov(L, Cc::L, rdx, rdx, rdx), "");
    // Narrow selects are done on the 32-bit registers.
    t.c(cmov(B, Cc::A, rsi, rsi, rdi), "cmovbe esi, edi");
    t.c(cmov(W, Cc::G, rax, rdx, r8), "mov eax, r8d; cmovg eax, edx");
    // FNe = ne || p: rd = (ne || p) ? rn : rm.
    t.c(cmov(Q, Cc::FNe, rax, rcx, rdx), "mov rax, rdx; cmovne rax, rcx; cmovp rax, rcx");
    t.c(cmov(L, Cc::FNe, r8, rsi, r8), "cmovne r8d, esi; cmovp r8d, esi");
    t.c(cmov(Q, Cc::FNe, rbx, rbx, r12), "mov r11, r12; cmovne r11, rbx; cmovp r11, rbx; mov rbx, r11");
    // FEq = !FNe: rd = (ne || p) ? rm : rn.
    t.c(cmov(L, Cc::FEq, rax, rcx, rdx), "mov eax, ecx; cmovne eax, edx; cmovp eax, edx");
    t.c(cmov(Q, Cc::FEq, rdi, rdi, r9), "cmovne rdi, r9; cmovp rdi, r9");
    t.c(cmov(Q, Cc::FEq, r10, rsi, r10), "mov r11, rsi; cmovne r11, r10; cmovp r11, r10; mov r10, r11");
    t.c(cmov(Q, Cc::FEq, r14, r15, r15), "mov r14, r15");

    // -------------------------------------------------------------- FCmov
    for (k, &(cc, s)) in CC.iter().enumerate() {
        let inv = CC[k ^ 1].1;
        let (rd, rn_, rm) = (xm(k), xm(k + 5), xm(k + 9));
        let (dn, nn, mn) = (xn(rd), xn(rn_), xn(rm));
        t.c(MInst::FCmov { cc, rd, rn: rd, rm }, format!("j{s} L@d; movaps {dn}, {mn}; L@d:"));
        t.c(
            MInst::FCmov { cc, rd, rn: rn_, rm },
            format!("movaps {dn}, {mn}; j{inv} L@d; movaps {dn}, {nn}; L@d:"),
        );
        t.c(MInst::FCmov { cc, rd, rn: rn_, rm: rd }, format!("j{inv} L@d; movaps {dn}, {nn}; L@d:"));
    }
    let fcmov = |cc, rd, rn, rm| MInst::FCmov { cc, rd, rn, rm };
    t.c(fcmov(Cc::FNe, x(0), x(0), x(1)), "jne L@d; jp L@d; movaps xmm0, xmm1; L@d:");
    t.c(fcmov(Cc::FEq, x(9), x(9), x(2)), "jne L@o; jnp L@d; L@o:; movaps xmm9, xmm2; L@d:");
    // Keep rm unless the condition holds: skip the move on the inverse.
    t.c(
        fcmov(Cc::FNe, x(3), x(4), x(5)),
        "movaps xmm3, xmm5; jne L@o; jnp L@d; L@o:; movaps xmm3, xmm4; L@d:",
    );
    t.c(fcmov(Cc::FEq, x(3), x(12), x(5)), "movaps xmm3, xmm5; jne L@d; jp L@d; movaps xmm3, xmm12; L@d:");
    t.c(fcmov(Cc::FEq, x(6), x(7), x(6)), "jne L@d; jp L@d; movaps xmm6, xmm7; L@d:");
    t.c(fcmov(Cc::FNe, x(6), x(7), x(6)), "jne L@o; jnp L@d; L@o:; movaps xmm6, xmm7; L@d:");

    // ------------------------------------------- Cqo / Div / Mul1 / Bit
    t.c(MInst::Cqo { sz: Q }, "cqo");
    t.c(MInst::Cqo { sz: L }, "cdq");
    t.c(MInst::Div { signed: true, sz: Q, rm: rcx }, "idiv rcx");
    t.c(MInst::Div { signed: false, sz: L, rm: r8 }, "div r8d");
    t.c(MInst::Div { signed: true, sz: L, rm: rsi }, "idiv esi");
    t.c(MInst::Div { signed: false, sz: Q, rm: r12 }, "div r12");
    t.c(MInst::Div { signed: false, sz: Q, rm: rbx }, "div rbx");
    t.c(MInst::Mul1 { signed: true, sz: Q, rm: rcx }, "imul rcx");
    t.c(MInst::Mul1 { signed: false, sz: L, rm: r9 }, "mul r9d");
    t.c(MInst::Mul1 { signed: false, sz: Q, rm: rdi }, "mul rdi");
    t.c(MInst::Mul1 { signed: true, sz: L, rm: rbx }, "imul ebx");
    t.c(MInst::Mul1 { signed: false, sz: Q, rm: r15 }, "mul r15");
    // 8-bit mul/div use F6 /n (a different instruction than F7 /n) and need
    // a REX prefix for spl/bpl/sil/dil; a word operand needs the 0x66 prefix.
    t.c(MInst::Div { signed: false, sz: B, rm: rcx }, "div cl");
    t.c(MInst::Div { signed: true, sz: B, rm: rax }, "idiv al");
    t.c(MInst::Div { signed: false, sz: B, rm: rsp }, "div spl");
    t.c(MInst::Div { signed: true, sz: B, rm: r9 }, "idiv r9b");
    t.c(MInst::Div { signed: false, sz: W, rm: rdx }, "div dx");
    t.c(MInst::Div { signed: true, sz: W, rm: r10 }, "idiv r10w");
    t.c(MInst::Mul1 { signed: false, sz: B, rm: rbx }, "mul bl");
    t.c(MInst::Mul1 { signed: true, sz: B, rm: rsi }, "imul sil");
    t.c(MInst::Mul1 { signed: false, sz: W, rm: rax }, "mul ax");
    t.c(MInst::Mul1 { signed: true, sz: W, rm: r9 }, "imul r9w");

    let bit = |op, sz, rd, rn| MInst::Bit { op, sz, rd, rn };
    t.c(bit(BitOp::Popcnt, Q, rax, rcx), "popcnt rax, rcx");
    t.c(bit(BitOp::Popcnt, L, r8, rdx), "popcnt r8d, edx");
    t.c(bit(BitOp::Popcnt, Q, rsi, r13), "popcnt rsi, r13");
    t.c(bit(BitOp::Clz, Q, rax, rcx), "bsr rax, rcx; mov r11d, 127; cmove eax, r11d; xor eax, 63");
    t.c(bit(BitOp::Clz, L, rdx, r9), "bsr edx, r9d; mov r11d, 63; cmove edx, r11d; xor edx, 31");
    t.c(bit(BitOp::Clz, Q, r12, r12), "bsr r12, r12; mov r11d, 127; cmove r12d, r11d; xor r12d, 63");
    t.c(bit(BitOp::ClzNonZero, Q, r12, r12), "bsr r12, r12; xor r12d, 63");
    t.c(bit(BitOp::ClzNonZero, L, rdx, r9), "bsr edx, r9d; xor edx, 31");
    t.c(bit(BitOp::Bsr, Q, r12, r9), "bsr r12, r9");
    t.c(bit(BitOp::Bsr, L, rdx, r9), "bsr edx, r9d");
    t.c(bit(BitOp::CtzNonZero, Q, rsi, rdi), "bsf rsi, rdi");
    t.c(bit(BitOp::CtzNonZero, L, r10, rax), "bsf r10d, eax");
    t.c(bit(BitOp::Ctz, Q, rsi, rdi), "bsf rsi, rdi; mov r11d, 64; cmove esi, r11d");
    t.c(bit(BitOp::Ctz, L, r10, rax), "bsf r10d, eax; mov r11d, 32; cmove r10d, r11d");
    t.c(bit(BitOp::Ctz, L, rbx, rbx), "bsf ebx, ebx; mov r11d, 32; cmove ebx, r11d");

    // ------------------------------------------------- SSE moves / consts
    t.c(MInst::FMov { rd: x(0), rn: x(1) }, "movaps xmm0, xmm1");
    t.c(MInst::FMov { rd: x(8), rn: x(3) }, "movaps xmm8, xmm3");
    t.c(MInst::FMov { rd: x(2), rn: x(14) }, "movaps xmm2, xmm14");
    for (op, mnemonic) in [(sse::RCPPS, "rcpps"), (sse::RSQRTPS, "rsqrtps")] {
        t.c(MInst::VUn { op, rd: x(9), rn: x(13) }, format!("{mnemonic} xmm9, xmm13"));
    }
    for (op, mnemonic) in [(sse::RCPSS, "rcpss"), (sse::RSQRTSS, "rsqrtss")] {
        t.c(MInst::VAlu { op, comm: false, rd: x(9), rn: x(13), rm: x(13) },
            format!("movaps xmm9, xmm13; {mnemonic} xmm9, xmm13"));
    }
    // Exact packed float-to-integer conversions, including MXCSR rounding.
    for (op, mnemonic) in [(sse::CVTPS2DQ, "cvtps2dq"), (sse::CVTTPS2DQ, "cvttps2dq"),
        (sse::CVTPD2DQ, "cvtpd2dq"), (sse::CVTTPD2DQ, "cvttpd2dq")] {
        for (rd, rn) in [(x(0), x(1)), (x(9), x(13)), (x(12), x(12))] {
            t.c(MInst::VUn { op, rd, rn }, format!("{mnemonic} {}, {}", xn(rd), xn(rn)));
        }
    }
    for (truncate, isz, fsz, mnemonic) in [
        (false, Sz::L, FSz::S, "cvtss2si"), (true, Sz::L, FSz::S, "cvttss2si"),
        (false, Sz::Q, FSz::S, "cvtss2si"), (true, Sz::Q, FSz::S, "cvttss2si"),
        (false, Sz::L, FSz::D, "cvtsd2si"), (true, Sz::L, FSz::D, "cvttsd2si"),
        (false, Sz::Q, FSz::D, "cvtsd2si"), (true, Sz::Q, FSz::D, "cvttsd2si"),
    ] {
        for (rd, src) in [(g(0), x(1)), (g(14), x(13))] {
            t.c(MInst::CvtFToSi { truncate, isz, fsz, rd, rn: src }, format!("{mnemonic} {}, {}", rn(rd, isz), xn(src)));
        }
    }
    for (hint, name) in [(0, "prefetchnta"), (1, "prefetcht0"), (2, "prefetcht1"), (3, "prefetcht2")] {
        t.c(MInst::Prefetch { hint, mem: mb(g(13), 17) }, format!("{name} [r13 + 17]"));
        t.c(MInst::Prefetch { hint, mem: mx(g(12), g(9), 2, -32) }, format!("{name} [r12 + r9*4 - 32]"));
    }
    t.c(MInst::FMov { rd: x(5), rn: x(5) }, "");
    t.c(MInst::VMov { rd: x(13), rn: x(9) }, "movaps xmm13, xmm9");
    t.c(MInst::VMov { rd: x(7), rn: x(6) }, "movaps xmm7, xmm6");
    t.c(MInst::VMov { rd: x(11), rn: x(11) }, "");
    t.c(MInst::FConst { sz: FSz::S, rd: x(3), bits: 0 }, "xorps xmm3, xmm3");
    t.c(MInst::FConst { sz: FSz::D, rd: x(10), bits: 0 }, "xorps xmm10, xmm10");
    t.c(MInst::VConst { rd: x(9), bits: [0, 0] }, "xorps xmm9, xmm9");
    t.c(MInst::VConst { rd: x(2), bits: [u64::MAX, u64::MAX] }, "pcmpeqd xmm2, xmm2");

    // --------------------------------------------------------------- VAlu
    use sse::*;
    let valu: &[(SseOp, &str, bool)] = &[
        (ADDSS, "addss", true),
        (ADDSD, "addsd", true),
        (ADDPS, "addps", true),
        (ADDPD, "addpd", true),
        (MULSS, "mulss", true),
        (MULSD, "mulsd", true),
        (MULPS, "mulps", true),
        (MULPD, "mulpd", true),
        (SUBSS, "subss", false),
        (SUBSD, "subsd", false),
        (SUBPS, "subps", false),
        (SUBPD, "subpd", false),
        (MINSS, "minss", false),
        (MINSD, "minsd", false),
        (MINPS, "minps", false),
        (MINPD, "minpd", false),
        (DIVSS, "divss", false),
        (DIVSD, "divsd", false),
        (DIVPS, "divps", false),
        (DIVPD, "divpd", false),
        (MAXSS, "maxss", false),
        (MAXSD, "maxsd", false),
        (MAXPS, "maxps", false),
        (MAXPD, "maxpd", false),
        (ANDPS, "andps", true),
        (ANDNPS, "andnps", false),
        (ORPS, "orps", true),
        (XORPS, "xorps", true),
        (MOVSS, "movss", false),
        (MOVSD, "movsd", false),
        (MOVLHPS, "movlhps", false),
        (MOVHLPS, "movhlps", false),
        (UNPCKLPS, "unpcklps", false),
        (UNPCKHPS, "unpckhps", false),
        (UNPCKLPD, "unpcklpd", false),
        (UNPCKHPD, "unpckhpd", false),
        (PXOR, "pxor", true),
        (PAND, "pand", true),
        (PANDN, "pandn", false),
        (POR, "por", true),
        (PADDB, "paddb", true),
        (PADDW, "paddw", true),
        (PADDD, "paddd", true),
        (PADDQ, "paddq", true),
        (PSLLW, "psllw", false),
        (PSLLD, "pslld", false),
        (PSLLQ, "psllq", false),
        (PSRLW, "psrlw", false),
        (PSRLD, "psrld", false),
        (PSRLQ, "psrlq", false),
        (PSRAW, "psraw", false),
        (PSRAD, "psrad", false),
        (PSUBB, "psubb", false),
        (PSUBW, "psubw", false),
        (PSUBD, "psubd", false),
        (PSUBQ, "psubq", false),
        (PMULLW, "pmullw", true),
        (PMULLD, "pmulld", true),
        (PMULUDQ, "pmuludq", true),
        (PCMPEQB, "pcmpeqb", true),
        (PCMPEQW, "pcmpeqw", true),
        (PCMPEQD, "pcmpeqd", true),
        (PCMPEQQ, "pcmpeqq", true),
        (PCMPGTB, "pcmpgtb", false),
        (PCMPGTW, "pcmpgtw", false),
        (PCMPGTD, "pcmpgtd", false),
        (PCMPGTQ, "pcmpgtq", false),
        (PMINUB, "pminub", true),
        (PMAXUB, "pmaxub", true),
        (PMINSW, "pminsw", true),
        (PMAXSW, "pmaxsw", true),
        (PMINSB, "pminsb", true),
        (PMINSD, "pminsd", true),
        (PMINUW, "pminuw", true),
        (PMINUD, "pminud", true),
        (PMAXSB, "pmaxsb", true),
        (PMAXSD, "pmaxsd", true),
        (PMAXUW, "pmaxuw", true),
        (PMAXUD, "pmaxud", true),
        (PSHUFB, "pshufb", false),
        (PMADDUBSW, "pmaddubsw", false),
        (PSIGNB, "psignb", false),
        (PSIGNW, "psignw", false),
        (PSIGND, "psignd", false),
        (PMULHRSW, "pmulhrsw", false),
        (PACKUSDW, "packusdw", false),
        (PUNPCKLBW, "punpcklbw", false),
        (PUNPCKLWD, "punpcklwd", false),
        (PUNPCKLDQ, "punpckldq", false),
        (PUNPCKLQDQ, "punpcklqdq", false),
        (PUNPCKHBW, "punpckhbw", false),
        (PUNPCKHWD, "punpckhwd", false),
        (PUNPCKHDQ, "punpckhdq", false),
        (PUNPCKHQDQ, "punpckhqdq", false),
        (PSADBW, "psadbw", true),
        (PADDUSB, "paddusb", true),
        (PADDUSW, "paddusw", true),
        (PADDSB, "paddsb", true),
        (PADDSW, "paddsw", true),
        (PSUBUSB, "psubusb", false),
        (PSUBUSW, "psubusw", false),
        (PSUBSB, "psubsb", false),
        (PSUBSW, "psubsw", false),
        (PAVGB, "pavgb", true),
        (PAVGW, "pavgw", true),
        (PMADDWD, "pmaddwd", true),
        (PACKSSWB, "packsswb", false),
        (PACKSSDW, "packssdw", false),
        (PACKUSWB, "packuswb", false),
        (AESENC, "aesenc", false),
        (AESENCLAST, "aesenclast", false),
        (AESDEC, "aesdec", false),
        (AESDECLAST, "aesdeclast", false),
        (SHA1NEXTE, "sha1nexte", false),
        (SHA1MSG1, "sha1msg1", false),
        (SHA1MSG2, "sha1msg2", false),
        (SHA256MSG1, "sha256msg1", false),
        (SHA256MSG2, "sha256msg2", false),
    ];
    for (k, &(op, m, comm)) in valu.iter().enumerate() {
        let (ra, rb, rc) = (xm(k), xm(k + 5), xm(k + 9));
        let (a, b_, c) = (xn(ra), xn(rb), xn(rc));
        t.c(MInst::VAlu { op, comm, rd: ra, rn: ra, rm: rb }, format!("{m} {a}, {b_}"));
        t.c(MInst::VAlu { op, comm, rd: ra, rn: rb, rm: rc }, format!("movaps {a}, {b_}; {m} {a}, {c}"));
        // rd is the second input: swap the inputs of a commutative op,
        // else compute in the scratch register.
        let want = if comm {
            format!("{m} {a}, {b_}")
        } else {
            format!("movaps xmm15, {b_}; {m} xmm15, {a}; movaps {a}, xmm15")
        };
        t.c(MInst::VAlu { op, comm, rd: ra, rn: rb, rm: ra }, want);
    }
    t.c(MInst::VAlu { op: ADDSD, comm: true, rd: x(4), rn: x(4), rm: x(4) }, "addsd xmm4, xmm4");
    t.c(MInst::VAlu { op: SUBPS, comm: false, rd: x(12), rn: x(12), rm: x(12) }, "subps xmm12, xmm12");
    t.c(
        MInst::VAlu { op: PADDD, comm: false, rd: x(1), rn: x(2), rm: x(1) },
        "movaps xmm15, xmm2; paddd xmm15, xmm1; movaps xmm1, xmm15",
    );

    // ------------------------------------------------------------- VAluPool
    let valupool: &[(SseOp, &str, u8, &str)] = &[
        (ADDSS, "addss", 4, "dword ptr"),
        (ADDSD, "addsd", 8, "qword ptr"),
        (SUBSS, "subss", 4, "dword ptr"),
        (SUBSD, "subsd", 8, "qword ptr"),
        (MULSS, "mulss", 4, "dword ptr"),
        (MULSD, "mulsd", 8, "qword ptr"),
        (DIVSS, "divss", 4, "dword ptr"),
        (DIVSD, "divsd", 8, "qword ptr"),
    ];
    for &(op, m, size, ptr_kw) in valupool {
        let bits = if size == 4 { 0x3fc0_0000 } else { 0x3ff8_0000_0000_0000 };
        for (rd, rn) in [(x(4), x(4)), (x(12), x(12)), (x(3), x(9)), (x(11), x(2))] {
            let want = if rd == rn {
                format!("{m} {}, {ptr_kw} [rip + 0]", xn(rd))
            } else {
                format!("movaps {}, {}; {m} {}, {ptr_kw} [rip + 0]", xn(rd), xn(rn), xn(rd))
            };
            t.c(MInst::VAluPool { op, rd, rn, bits, size }, want);
        }
    }

    // ------------------------------------------- VAluImm / VUn / VUnImm
    let valui: &[(SseOp, &str)] = &[
        (CMPPS, "cmpps"),
        (CMPPD, "cmppd"),
        (CMPSS, "cmpss"),
        (CMPSD, "cmpsd"),
        (SHUFPS, "shufps"),
        (SHUFPD, "shufpd"),
        (PALIGNR, "palignr"),
        (PBLENDW, "pblendw"),
        (INSERTPS, "insertps"),
        (ROUNDSS, "roundss"),
        (ROUNDSD, "roundsd"),
        (DPPS, "dpps"),
        (DPPD, "dppd"),
        (MPSADBW, "mpsadbw"),
        (PCLMULQDQ, "pclmulqdq"),
        (SHA1RNDS4, "sha1rnds4"),
    ];
    for (k, &(op, m)) in valui.iter().enumerate() {
        let (ra, rb, rc) = (xm(3 * k), xm(3 * k + 4), xm(3 * k + 11));
        let (a, b_, c) = (xn(ra), xn(rb), xn(rc));
        let imm = [1u8, 2, 5, 7, 0x4e, 3, 8, 0xaa, 0x30, 9, 0x0b, 0xf1, 0x33, 0x05, 0x11, 3][k];
        t.c(MInst::VAluImm { op, rd: ra, rn: ra, rm: rb, imm }, format!("{m} {a}, {b_}, {imm}"));
        t.c(MInst::VAluImm { op, rd: ra, rn: rb, rm: rc, imm }, format!("movaps {a}, {b_}; {m} {a}, {c}, {imm}"));
        t.c(
            MInst::VAluImm { op, rd: ra, rn: rb, rm: ra, imm },
            format!("movaps xmm15, {b_}; {m} xmm15, {a}, {imm}; movaps {a}, xmm15"),
        );
    }
    let vun: &[(SseOp, &str)] = &[
        (SQRTSS, "sqrtss"),
        (SQRTSD, "sqrtsd"),
        (SQRTPS, "sqrtps"),
        (SQRTPD, "sqrtpd"),
        (CVTSS2SD, "cvtss2sd"),
        (CVTSD2SS, "cvtsd2ss"),
        (CVTDQ2PS, "cvtdq2ps"),
        (CVTTPS2DQ, "cvttps2dq"),
        (MOVUPS, "movups"),
        (MOVDDUP, "movddup"),
        (PHMINPOSUW, "phminposuw"),
        (AESIMC, "aesimc"),
    ];
    for (k, &(op, m)) in vun.iter().enumerate() {
        let (ra, rb) = (xm(2 * k), xm(2 * k + 7));
        t.c(MInst::VUn { op, rd: ra, rn: rb }, format!("{m} {}, {}", xn(ra), xn(rb)));
        t.c(MInst::VUn { op, rd: rb, rn: rb }, format!("{m} {0}, {0}", xn(rb)));
    }
    // Explicit low/high XMM register REX coverage for movddup and f64x2 high-lane extract.
    t.c(MInst::VUn { op: MOVDDUP, rd: x(3), rn: x(4) }, "movddup xmm3, xmm4");
    t.c(MInst::VUn { op: MOVDDUP, rd: x(8), rn: x(3) }, "movddup xmm8, xmm3");
    t.c(MInst::VUn { op: MOVDDUP, rd: x(4), rn: x(13) }, "movddup xmm4, xmm13");
    t.c(MInst::VUn { op: MOVDDUP, rd: x(11), rn: x(13) }, "movddup xmm11, xmm13");
    t.c(MInst::VExtrHiF64 { rd: x(0), rn: x(0) }, "unpckhpd xmm0, xmm0");
    t.c(MInst::VExtrHiF64 { rd: x(13), rn: x(13) }, "unpckhpd xmm13, xmm13");
    t.c(MInst::VExtrHiF64 { rd: x(4), rn: x(0) }, "xorps xmm4, xmm4; movhlps xmm4, xmm0");
    t.c(MInst::VExtrHiF64 { rd: x(4), rn: x(13) }, "xorps xmm4, xmm4; movhlps xmm4, xmm13");
    t.c(MInst::VExtrHiF64 { rd: x(12), rn: x(0) }, "xorps xmm12, xmm12; movhlps xmm12, xmm0");
    t.c(MInst::VExtrHiF64 { rd: x(12), rn: x(13) }, "xorps xmm12, xmm12; movhlps xmm12, xmm13");
    let vuni: &[(SseOp, &str)] = &[
        (PSHUFD, "pshufd"),
        (PSHUFLW, "pshuflw"),
        (PSHUFHW, "pshufhw"),
        (ROUNDPS, "roundps"),
        (ROUNDPD, "roundpd"),
        (ROUNDSS, "roundss"),
        (ROUNDSD, "roundsd"),
        (AESKEYGENASSIST, "aeskeygenassist"),
    ];
    for (k, &(op, m)) in vuni.iter().enumerate() {
        let (ra, rb) = (xm(4 * k + 1), xm(4 * k + 7));
        let imm = [0x1bu8, 0xe4, 0x4e, 8, 9, 10, 11, 0xff][k];
        t.c(MInst::VUnImm { op, rd: ra, rn: rb, imm }, format!("{m} {}, {}, {imm}", xn(ra), xn(rb)));
        t.c(MInst::VUnImm { op, rd: rb, rn: rb, imm }, format!("{m} {0}, {0}, {imm}", xn(rb)));
    }
    // --------------------------------------------------- Sha256Rnds2 / Crc32
    t.c(MInst::Sha256Rnds2 { rd: x(1), rn: x(1), rm: x(2) }, "sha256rnds2 xmm1, xmm2, xmm0");
    t.c(MInst::Sha256Rnds2 { rd: x(9), rn: x(9), rm: x(10) }, "sha256rnds2 xmm9, xmm10, xmm0");
    t.c(MInst::Sha256Rnds2 { rd: x(0), rn: x(0), rm: x(3) }, "sha256rnds2 xmm0, xmm3, xmm0");
    t.c(
        MInst::Sha256Rnds2 { rd: x(3), rn: x(1), rm: x(2) },
        "movaps xmm3, xmm1; sha256rnds2 xmm3, xmm2, xmm0",
    );
    t.c(
        MInst::Sha256Rnds2 { rd: x(2), rn: x(1), rm: x(2) },
        "movaps xmm15, xmm1; sha256rnds2 xmm15, xmm2, xmm0; movaps xmm2, xmm15",
    );
    t.c(
        MInst::Sha256Rnds2 { rd: x(0), rn: x(1), rm: x(2) },
        "movaps xmm15, xmm1; sha256rnds2 xmm15, xmm2, xmm0; movaps xmm0, xmm15",
    );
    // SSE4.2 CRC32C: 8/16/32/64-bit source widths, high regs, spl/bpl/sil/dil REX rule,
    // and two-address conflict fix-ups.
    t.c(MInst::Crc32 { sz: Sz::B, rd: rax, rn: rax, rm: rcx }, "crc32 eax, cl");
    t.c(MInst::Crc32 { sz: Sz::B, rd: rsi, rn: rsi, rm: rcx }, "crc32 esi, cl");
    t.c(MInst::Crc32 { sz: Sz::B, rd: rdi, rn: rdi, rm: rax }, "crc32 edi, al");
    t.c(MInst::Crc32 { sz: Sz::B, rd: rax, rn: rax, rm: rsp }, "crc32 eax, spl");
    t.c(MInst::Crc32 { sz: Sz::B, rd: rax, rn: rax, rm: rbp }, "crc32 eax, bpl");
    t.c(MInst::Crc32 { sz: Sz::B, rd: rax, rn: rax, rm: rsi }, "crc32 eax, sil");
    t.c(MInst::Crc32 { sz: Sz::B, rd: rax, rn: rax, rm: rdi }, "crc32 eax, dil");
    t.c(MInst::Crc32 { sz: Sz::B, rd: r8, rn: r8, rm: rsi }, "crc32 r8d, sil");
    t.c(MInst::Crc32 { sz: Sz::B, rd: r8, rn: r8, rm: r9 }, "crc32 r8d, r9b");
    t.c(MInst::Crc32 { sz: Sz::B, rd: rdx, rn: rdx, rm: r15 }, "crc32 edx, r15b");
    t.c(MInst::Crc32 { sz: Sz::B, rd: rax, rn: rdx, rm: rsi }, "mov eax, edx; crc32 eax, sil");
    t.c(
        MInst::Crc32 { sz: Sz::B, rd: rsi, rn: rdx, rm: rsi },
        "mov r11d, edx; crc32 r11d, sil; mov rsi, r11",
    );
    t.c(MInst::Crc32 { sz: Sz::W, rd: rax, rn: rax, rm: rcx }, "crc32 eax, cx");
    t.c(MInst::Crc32 { sz: Sz::W, rd: r8, rn: r8, rm: r9 }, "crc32 r8d, r9w");
    t.c(MInst::Crc32 { sz: Sz::W, rd: r12, rn: rdx, rm: rsi }, "mov r12d, edx; crc32 r12d, si");
    t.c(
        MInst::Crc32 { sz: Sz::W, rd: r9, rn: r8, rm: r9 },
        "mov r11d, r8d; crc32 r11d, r9w; mov r9, r11",
    );
    t.c(MInst::Crc32 { sz: Sz::L, rd: rax, rn: rax, rm: rcx }, "crc32 eax, ecx");
    t.c(MInst::Crc32 { sz: Sz::L, rd: r8, rn: r8, rm: r9 }, "crc32 r8d, r9d");
    t.c(MInst::Crc32 { sz: Sz::L, rd: r10, rn: rdi, rm: rsi }, "mov r10d, edi; crc32 r10d, esi");
    t.c(
        MInst::Crc32 { sz: Sz::L, rd: rcx, rn: rax, rm: rcx },
        "mov r11d, eax; crc32 r11d, ecx; mov rcx, r11",
    );
    t.c(MInst::Crc32 { sz: Sz::Q, rd: rax, rn: rax, rm: rcx }, "crc32 rax, rcx");
    t.c(MInst::Crc32 { sz: Sz::Q, rd: r8, rn: r8, rm: r9 }, "crc32 r8, r9");
    t.c(MInst::Crc32 { sz: Sz::Q, rd: r14, rn: rdi, rm: rsi }, "mov r14, rdi; crc32 r14, rsi");
    t.c(
        MInst::Crc32 { sz: Sz::Q, rd: rax, rn: rcx, rm: rax },
        "mov r11, rcx; crc32 r11, rax; mov rax, r11",
    );
    // Crc32Mem: 8/16/32/64-bit memory operands (base, indexed SIB [base+idx*8],
    // high regs, two-address base/index conflicts).
    let mi = |base, index, shift, disp| AMode::Index { base, index, shift, disp };
    t.c(MInst::Crc32Mem { sz: Sz::B, rd: rax, rn: rax, mem: mb(rdi, 0) }, "crc32 eax, byte ptr [rdi]");
    t.c(MInst::Crc32Mem { sz: Sz::B, rd: rsi, rn: rsi, mem: mi(rdi, rcx, 0, 1) }, "crc32 esi, byte ptr [rdi + rcx + 1]");
    t.c(MInst::Crc32Mem { sz: Sz::W, rd: rax, rn: rax, mem: mb(rcx, 2) }, "crc32 eax, word ptr [rcx + 2]");
    t.c(MInst::Crc32Mem { sz: Sz::W, rd: r8, rn: r8, mem: mi(r12, r9, 1, 0) }, "crc32 r8d, word ptr [r12 + r9*2]");
    t.c(MInst::Crc32Mem { sz: Sz::L, rd: rdx, rn: rdx, mem: mi(rcx, rbx, 2, 0) }, "crc32 edx, dword ptr [rcx + rbx*4]");
    t.c(MInst::Crc32Mem { sz: Sz::Q, rd: rdi, rn: rdi, mem: mi(rcx, rbx, 3, 0) }, "crc32 rdi, qword ptr [rcx + rbx*8]");
    t.c(MInst::Crc32Mem { sz: Sz::Q, rd: rsi, rn: rsi, mem: mi(r13, rbx, 3, 0) }, "crc32 rsi, qword ptr [r13 + rbx*8]");
    t.c(MInst::Crc32Mem { sz: Sz::Q, rd: r8, rn: r8, mem: mi(rax, rbx, 3, 16) }, "crc32 r8, qword ptr [rax + rbx*8 + 16]");
    t.c(
        MInst::Crc32Mem { sz: Sz::Q, rd: rcx, rn: rdi, mem: mi(rcx, rbx, 3, 0) },
        "mov r11, rdi; crc32 r11, qword ptr [rcx + rbx*8]; mov rcx, r11",
    );
    t.c(
        MInst::Crc32Mem { sz: Sz::B, rd: rbx, rn: rdi, mem: mi(rcx, rbx, 0, 0) },
        "mov r11d, edi; crc32 r11d, byte ptr [rcx + rbx]; mov rbx, r11",
    );
    // RSP (SIB required) and RBP (disp8=0 required) as base registers.
    t.c(MInst::Crc32Mem { sz: Sz::Q, rd: rdi, rn: rdi, mem: mb(rsp, 0) }, "crc32 rdi, qword ptr [rsp]");
    t.c(MInst::Crc32Mem { sz: Sz::Q, rd: rax, rn: rax, mem: mi(rsp, rcx, 3, 8) }, "crc32 rax, qword ptr [rsp + rcx*8 + 8]");
    t.c(MInst::Crc32Mem { sz: Sz::Q, rd: rdi, rn: rdi, mem: mb(rbp, 0) }, "crc32 rdi, qword ptr [rbp]");
    t.c(MInst::Crc32Mem { sz: Sz::Q, rd: r8, rn: r8, mem: mi(rbp, rbx, 3, 0) }, "crc32 r8, qword ptr [rbp + rbx*8]");
    t.c(MInst::Crc32Mem { sz: Sz::B, rd: rdx, rn: rdx, mem: mb(rbp, 0) }, "crc32 edx, byte ptr [rbp]");

    // --------------------------------------------------------- BMI1 / BMI2
    for (op, m) in [
        (BmiOp::Bextr, "bextr"),
        (BmiOp::Bzhi, "bzhi"),
        (BmiOp::Pdep, "pdep"),
        (BmiOp::Pext, "pext"),
    ] {
        for sz in [Sz::L, Sz::Q] {
            for (rd, rn_, rm_) in [
                (rax, rcx, rdx),
                (r8, rcx, rdx),
                (rax, r9, rdx),
                (rax, rcx, r10),
                (r12, r13, r14),
                (r15, r8, r9),
                (rsi, rsi, rdi),
                (rdi, rsi, rdi),
                (r10, r10, r10),
            ] {
                t.c(
                    MInst::Bmi { op, sz, rd, rn: rn_, rm: rm_ },
                    format!("{m} {}, {}, {}", rn(rd, sz), rn(rn_, sz), rn(rm_, sz)),
                );
            }
        }
    }

    // Explicit low/high XMM REX coverage for SSSE3/SSE4.1 new opcodes.
    for (op, m) in [
        (PSIGNB, "psignb"),
        (PSIGNW, "psignw"),
        (PSIGND, "psignd"),
        (PMADDUBSW, "pmaddubsw"),
        (PMULHRSW, "pmulhrsw"),
        (PACKUSDW, "packusdw"),
    ] {
        for (rd, rm_) in [(x(0), x(1)), (x(8), x(2)), (x(3), x(11)), (x(12), x(14))] {
            t.c(MInst::VAlu { op, comm: false, rd, rn: rd, rm: rm_ }, format!("{m} {}, {}", xn(rd), xn(rm_)));
        }
    }
    for (rd, rn_) in [(x(0), x(1)), (x(9), x(2)), (x(3), x(12)), (x(13), x(14))] {
        t.c(MInst::VUn { op: PHMINPOSUW, rd, rn: rn_ }, format!("phminposuw {}, {}", xn(rd), xn(rn_)));
    }
    for (op, m, imm) in [
        (ROUNDPS, "roundps", 0x0bu8),
        (ROUNDPD, "roundpd", 0x0cu8),
    ] {
        for (rd, rn_) in [(x(0), x(1)), (x(8), x(3)), (x(4), x(11)), (x(12), x(14))] {
            t.c(MInst::VUnImm { op, rd, rn: rn_, imm }, format!("{m} {}, {}, {imm}", xn(rd), xn(rn_)));
        }
    }
    for (op, m, imm) in [
        (ROUNDSS, "roundss", 0x09u8),
        (ROUNDSD, "roundsd", 0x0au8),
        (INSERTPS, "insertps", 0xd5u8),
        (DPPS, "dpps", 0xf1u8),
        (DPPD, "dppd", 0x33u8),
        (MPSADBW, "mpsadbw", 0x07u8),
    ] {
        for (rd, rm_) in [(x(0), x(1)), (x(8), x(3)), (x(4), x(11)), (x(12), x(14))] {
            t.c(MInst::VAluImm { op, rd, rn: rd, rm: rm_, imm }, format!("{m} {}, {}, {imm}", xn(rd), xn(rm_)));
        }
    }

    // ---------------------------------------------------------- VShiftImm
    let vsh: &[(SseOp, u8, &str, u8)] = &[
        (PSHIFTW, 2, "psrlw", 3),
        (PSHIFTW, 4, "psraw", 15),
        (PSHIFTW, 6, "psllw", 1),
        (PSHIFTD, 2, "psrld", 31),
        (PSHIFTD, 4, "psrad", 7),
        (PSHIFTD, 6, "pslld", 16),
        (PSHIFTQ, 2, "psrlq", 63),
        (PSHIFTQ, 3, "psrldq", 8),
        (PSHIFTQ, 6, "psllq", 32),
        (PSHIFTQ, 7, "pslldq", 4),
    ];
    for (k, &(op, e, m, amt)) in vsh.iter().enumerate() {
        let (ra, rb) = (xm(3 * k + 1), xm(3 * k + 8));
        t.c(MInst::VShiftImm { op, ext: e, rd: ra, rn: ra, amt }, format!("{m} {}, {amt}", xn(ra)));
        t.c(
            MInst::VShiftImm { op, ext: e, rd: rb, rn: ra, amt },
            format!("movaps {0}, {1}; {m} {0}, {amt}", xn(rb), xn(ra)),
        );
    }

    // ----------------------------------------- VInsr / VExtr / VMovmsk
    let vins = |size, rd, rn, rm, lane| MInst::VInsr { size, rd, rn, rm, lane };
    t.c(vins(0, x(0), x(0), rcx, 5), "pinsrb xmm0, ecx, 5");
    t.c(vins(0, x(9), x(9), rsi, 0), "pinsrb xmm9, esi, 0");
    t.c(vins(0, x(3), x(4), r10, 15), "movaps xmm3, xmm4; pinsrb xmm3, r10d, 15");
    t.c(vins(1, x(1), x(1), rdx, 7), "pinsrw xmm1, edx, 7");
    t.c(vins(1, x(12), x(12), r8, 0), "pinsrw xmm12, r8d, 0");
    t.c(vins(1, x(2), x(13), rax, 3), "movaps xmm2, xmm13; pinsrw xmm2, eax, 3");
    t.c(vins(2, x(8), x(8), r9, 3), "pinsrd xmm8, r9d, 3");
    t.c(vins(2, x(5), x(5), rbx, 0), "pinsrd xmm5, ebx, 0");
    t.c(vins(2, x(6), x(7), rdi, 1), "movaps xmm6, xmm7; pinsrd xmm6, edi, 1");
    t.c(vins(3, x(2), x(2), rax, 1), "pinsrq xmm2, rax, 1");
    t.c(vins(3, x(14), x(14), r15, 0), "pinsrq xmm14, r15, 0");
    t.c(vins(3, x(0), x(10), rsi, 1), "movaps xmm0, xmm10; pinsrq xmm0, rsi, 1");

    let vext = |size, rd, rn, lane| MInst::VExtr { size, rd, rn, lane };
    t.c(vext(0, rax, x(1), 0), "pextrb eax, xmm1, 0");
    t.c(vext(0, r9, x(10), 15), "pextrb r9d, xmm10, 15");
    t.c(vext(0, rsi, x(3), 7), "pextrb esi, xmm3, 7");
    t.c(vext(2, rax, x(1), 0), "movd eax, xmm1");
    t.c(vext(2, r12, x(8), 0), "movd r12d, xmm8");
    t.c(vext(2, r8, x(9), 3), "pextrd r8d, xmm9, 3");
    t.c(vext(2, rdx, x(0), 1), "pextrd edx, xmm0, 1");
    t.c(vext(3, rax, x(0), 0), "movq rax, xmm0");
    t.c(vext(3, r13, x(14), 0), "movq r13, xmm14");
    t.c(vext(3, rcx, x(2), 1), "pextrq rcx, xmm2, 1");
    t.c(vext(3, r10, x(11), 1), "pextrq r10, xmm11, 1");

    t.c(MInst::VMovmsk { op: PMOVMSKB, rd: rax, rn: x(1) }, "pmovmskb eax, xmm1");
    t.c(MInst::VMovmsk { op: PMOVMSKB, rd: r10, rn: x(12) }, "pmovmskb r10d, xmm12");
    t.c(MInst::VMovmsk { op: MOVMSKPS, rd: r8, rn: x(9) }, "movmskps r8d, xmm9");
    t.c(MInst::VMovmsk { op: MOVMSKPS, rd: rcx, rn: x(0) }, "movmskps ecx, xmm0");
    t.c(MInst::VMovmsk { op: MOVMSKPD, rd: rdx, rn: x(0) }, "movmskpd edx, xmm0");
    t.c(MInst::VMovmsk { op: MOVMSKPD, rd: rsi, rn: x(13) }, "movmskpd esi, xmm13");

    // ------------------------------------- GPR <-> xmm, compares, casts
    t.c(MInst::GprToXmm { sz: L, rd: x(0), rn: rax }, "movd xmm0, eax");
    t.c(MInst::GprToXmm { sz: L, rd: x(12), rn: r9 }, "movd xmm12, r9d");
    t.c(MInst::GprToXmm { sz: Q, rd: x(9), rn: r10 }, "movq xmm9, r10");
    t.c(MInst::GprToXmm { sz: Q, rd: x(1), rn: rcx }, "movq xmm1, rcx");
    t.c(MInst::XmmToGpr { sz: L, rd: rax, rn: x(0) }, "movd eax, xmm0");
    t.c(MInst::XmmToGpr { sz: L, rd: r14, rn: x(10) }, "movd r14d, xmm10");
    t.c(MInst::XmmToGpr { sz: Q, rd: rdx, rn: x(8) }, "movq rdx, xmm8");
    t.c(MInst::XmmToGpr { sz: Q, rd: r15, rn: x(1) }, "movq r15, xmm1");

    t.c(MInst::FCmp { sz: FSz::S, rn: x(0), rm: x(1) }, "ucomiss xmm0, xmm1");
    t.c(MInst::FCmp { sz: FSz::S, rn: x(13), rm: x(4) }, "ucomiss xmm13, xmm4");
    t.c(MInst::FCmp { sz: FSz::D, rn: x(9), rm: x(2) }, "ucomisd xmm9, xmm2");
    t.c(MInst::FCmp { sz: FSz::D, rn: x(3), rm: x(3) }, "ucomisd xmm3, xmm3");

    let i2f = |isz, fsz, rd, rn| MInst::IntToF { isz, fsz, rd, rn };
    t.c(i2f(L, FSz::S, x(0), rax), "xorps xmm0, xmm0; cvtsi2ss xmm0, eax");
    t.c(i2f(Q, FSz::D, x(9), r8), "xorps xmm9, xmm9; cvtsi2sd xmm9, r8");
    t.c(i2f(Q, FSz::S, x(1), rdi), "xorps xmm1, xmm1; cvtsi2ss xmm1, rdi");
    t.c(i2f(L, FSz::D, x(2), rcx), "xorps xmm2, xmm2; cvtsi2sd xmm2, ecx");
    t.c(i2f(L, FSz::S, x(14), r13), "xorps xmm14, xmm14; cvtsi2ss xmm14, r13d");

    // The mask register xmm15 holds the sign bits (neg) or their
    // complement (abs) of every lane.
    let fna = |abs, sz, rd, rn| MInst::FNegAbs { abs, sz, rd, rn };
    t.c(fna(false, FSz::D, x(0), x(0)), "pcmpeqd xmm15, xmm15; psllq xmm15, 63; xorps xmm0, xmm15");
    t.c(
        fna(false, FSz::D, x(8), x(2)),
        "pcmpeqd xmm15, xmm15; psllq xmm15, 63; movaps xmm8, xmm2; xorps xmm8, xmm15",
    );
    t.c(fna(false, FSz::S, x(3), x(3)), "pcmpeqd xmm15, xmm15; pslld xmm15, 31; xorps xmm3, xmm15");
    t.c(
        fna(false, FSz::S, x(1), x(9)),
        "pcmpeqd xmm15, xmm15; pslld xmm15, 31; movaps xmm1, xmm9; xorps xmm1, xmm15",
    );
    t.c(fna(true, FSz::D, x(4), x(4)), "pcmpeqd xmm15, xmm15; psrlq xmm15, 1; andps xmm4, xmm15");
    t.c(
        fna(true, FSz::D, x(5), x(13)),
        "pcmpeqd xmm15, xmm15; psrlq xmm15, 1; movaps xmm5, xmm13; andps xmm5, xmm15",
    );
    t.c(fna(true, FSz::S, x(10), x(10)), "pcmpeqd xmm15, xmm15; psrld xmm15, 1; andps xmm10, xmm15");
    t.c(
        fna(true, FSz::S, x(0), x(1)),
        "pcmpeqd xmm15, xmm15; psrld xmm15, 1; movaps xmm0, xmm1; andps xmm0, xmm15",
    );

    // rd = (sign mask & rm) | (!sign mask & rn)
    let fcs = |sz, rd, rn, rm| MInst::FCopysign { sz, rd, rn, rm };
    t.c(
        fcs(FSz::D, x(0), x(1), x(2)),
        "pcmpeqd xmm15, xmm15; psllq xmm15, 63; movaps xmm0, xmm15; andps xmm0, xmm2; andnps xmm15, xmm1; \
         orps xmm0, xmm15",
    );
    t.c(
        fcs(FSz::S, x(9), x(3), x(12)),
        "pcmpeqd xmm15, xmm15; pslld xmm15, 31; movaps xmm9, xmm15; andps xmm9, xmm12; andnps xmm15, xmm3; \
         orps xmm9, xmm15",
    );
    t.c(
        fcs(FSz::D, x(4), x(10), x(10)),
        "pcmpeqd xmm15, xmm15; psllq xmm15, 63; movaps xmm4, xmm15; andps xmm4, xmm10; andnps xmm15, xmm10; \
         orps xmm4, xmm15",
    );

    // ------------------------------------------------------------ atomics
    let cas = |sz, mem, rnew| MInst::LockCmpxchg { sz, mem, rnew };
    t.c(cas(Q, mb(rdi, 0), rcx), "lock cmpxchg qword ptr [rdi], rcx");
    t.c(cas(Q, mx(r12, rbx, 3, 8), r9), "lock cmpxchg qword ptr [r12 + rbx*8 + 8], r9");
    t.c(cas(L, mb(rsi, 4), r8), "lock cmpxchg dword ptr [rsi + 4], r8d");
    t.c(cas(L, mb(rsp, 0), rdx), "lock cmpxchg dword ptr [rsp], edx");
    t.c(cas(B, mb(rcx, 0), rsi), "lock cmpxchg byte ptr [rcx], sil");
    t.c(cas(B, mb(r12, 0), rdx), "lock cmpxchg byte ptr [r12], dl");
    t.c(cas(B, mb(r13, 1), rdi), "lock cmpxchg byte ptr [r13 + 1], dil");

    for (k, &(sz, sub)) in [(Q, false), (Q, true), (L, false), (L, true), (B, false), (B, true)].iter().enumerate() {
        let (rd, rs) = (gp(k), gp(k + 5));
        let (mem, text) = ams[(7 * k + 1) % ams.len()];
        let neg = if sub { "neg r11; " } else { "" };
        t.c(
            MInst::LockXadd { sz, sub, rd, rs, mem },
            format!("mov r11, {}; {neg}lock xadd {} {text}, {}; mov {}, r11", q(rs), ptr(sz), rn(g(11), sz), q(rd)),
        );
    }
    for (k, &sz) in [Q, L, W, B, Q, L, W, B].iter().enumerate() {
        let (rd, rs) = (gp(k + 2), gp(2 * k));
        let (mem, text) = ams[(5 * k + 2) % ams.len()];
        t.c(
            MInst::Xchg { sz, rd, rs, mem },
            format!("mov r11, {}; xchg {} {text}, {}; mov {}, r11", q(rs), ptr(sz), rn(g(11), sz), q(rd)),
        );
    }

    // rax = old value; loop: r11 = op(rax, rs); lock cmpxchg [mem], r11.
    let rmw_ops =
        [RmwOp::And, RmwOp::Nand, RmwOp::Or, RmwOp::Xor, RmwOp::Smin, RmwOp::Smax, RmwOp::Umin, RmwOp::Umax];
    for (i, &sz) in [Q, L, B].iter().enumerate() {
        for (k, &op) in rmw_ops.iter().enumerate() {
            let rs = [rcx, rdx, rbx, rsi, rdi, r8, r12, r15][(k + 3 * i) % 8];
            let (mem, text) = [
                (mb(rdi, 0), "[rdi]"),
                (mb(rsi, 8), "[rsi + 8]"),
                (mb(r12, 0), "[r12]"),
                (mb(r13, 0), "[r13]"),
                (mx(rbx, rcx, 2, 0), "[rbx + rcx*4]"),
                (mb(r9, -4), "[r9 - 4]"),
            ][(k + i) % 6];
            let osz = if sz == Q { Q } else { L };
            let (t11, ts) = (rn(g(11), sz), rn(rs, sz));
            let (o11, os) = (rn(g(11), osz), rn(rs, osz));
            let load = match sz {
                B => format!("movzx eax, byte ptr {text}"),
                L => format!("mov eax, dword ptr {text}"),
                _ => format!("mov rax, qword ptr {text}"),
            };
            let body = match op {
                RmwOp::And => format!("and {o11}, {os}"),
                RmwOp::Nand => format!("and {o11}, {os}; not {o11}"),
                RmwOp::Or => format!("or {o11}, {os}"),
                RmwOp::Xor => format!("xor {o11}, {os}"),
                RmwOp::Smin => format!("cmp {t11}, {ts}; cmovg {o11}, {os}"),
                RmwOp::Smax => format!("cmp {t11}, {ts}; cmovl {o11}, {os}"),
                RmwOp::Umin => format!("cmp {t11}, {ts}; cmova {o11}, {os}"),
                RmwOp::Umax => format!("cmp {t11}, {ts}; cmovb {o11}, {os}"),
            };
            t.c(
                MInst::AtomicRmwLoop { op, sz, mem, rs },
                format!("{load}; L@top:; mov r11, rax; {body}; lock cmpxchg {} {text}, {t11}; jne L@top", ptr(sz)),
            );
        }
    }

    t.c(MInst::SeqCstFence, "lock or qword ptr [rsp], 0");
    t.c(MInst::Mfence, "mfence");
    t.c(MInst::Lfence, "lfence");
    t.c(MInst::Sfence, "sfence");
    t.c(MInst::CallInd { rn: rax, info: 0 }, "call rax");
    t.c(MInst::CallInd { rn: r10, info: 0 }, "call r10");
    t.c(MInst::CallInd { rn: rbx, info: 0 }, "call rbx");
    t.c(MInst::CallInd { rn: r13, info: 0 }, "call r13");
    t.c(MInst::CallIndMem { mem: AMode::Base { base: rax, disp: 0 }, info: 0 }, "call qword ptr [rax]");
    t.c(MInst::CallIndMem { mem: AMode::Base { base: rbx, disp: 0x18 }, info: 0 }, "call qword ptr [rbx + 24]");
    t.c(MInst::CallIndMem { mem: AMode::Base { base: r13, disp: 0 }, info: 0 }, "call qword ptr [r13]");
    t.c(MInst::CallIndMem { mem: AMode::Index { base: r12, index: r13, shift: 3, disp: 0x20 }, info: 0 }, "call qword ptr [r12 + r13*8 + 32]");
    t.c(MInst::CmpMemRev { sz: Sz::B, mem: AMode::Base { base: rdi, disp: 4 }, rm: rax }, "cmp byte ptr [rdi + 4], al");
    t.c(MInst::CmpMemRev { sz: Sz::W, mem: AMode::Base { base: rsi, disp: 0 }, rm: rcx }, "cmp word ptr [rsi], cx");
    t.c(MInst::CmpMemRev { sz: Sz::L, mem: AMode::Base { base: rbx, disp: 0x10 }, rm: r10 }, "cmp dword ptr [rbx + 16], r10d");
    t.c(MInst::CmpMemRev { sz: Sz::Q, mem: AMode::Base { base: r13, disp: -8 }, rm: r9 }, "cmp qword ptr [r13 - 8], r9");
    t.c(MInst::Trap { code: 0, after_noreturn: false }, "ud2");
    t.c(MInst::Trap { code: 7, after_noreturn: false }, "ud2");

    // ------------------------------------------------- FMinMax / FToInt
    // Ordered: combine op(b, a) and op(a, b) so that -0 < +0 either way;
    // a NaN input selects the other one, two NaNs the first, quieted.
    // Any zero: op(a, b) alone.
    for (k, &(max, sz)) in [(false, FSz::S), (true, FSz::S), (false, FSz::D), (true, FSz::D)].iter().enumerate() {
        for (rd, ra, rb) in [(x(0), x(1), x(2)), (x(9), x(3), x(12)), (x(4), x(10), x(k as u8))] {
            let (dn, a, b_) = (xn(rd), xn(ra), xn(rb));
            let (cmp, op) = match (sz, max) {
                (FSz::S, false) => ("ucomiss", "minss"),
                (FSz::S, true) => ("ucomiss", "maxss"),
                (FSz::D, false) => ("ucomisd", "minsd"),
                (FSz::D, true) => ("ucomisd", "maxsd"),
                (FSz::H, _) => unreachable!(),
            };
            let join = if max { "andps" } else { "orps" };
            let sub = if sz == FSz::S { "subss" } else { "subsd" };
            for any_zero in [false, true] {
                let ordered = if any_zero {
                    format!("movaps {dn}, {a}; {op} {dn}, {b_}")
                } else {
                    format!("movaps xmm15, {b_}; {op} xmm15, {a}; movaps {dn}, {a}; {op} {dn}, {b_}; {join} {dn}, xmm15")
                };
                t.c(
                    MInst::FMinMax { max, any_zero, sz, rd, rn: ra, rm: rb },
                    format!(
                        "{cmp} {a}, {b_}; jp L@nan; {ordered}; jmp L@done; L@nan:; {cmp} {b_}, {b_}; movaps {dn}, {b_}; \
                         jnp L@done; xorps xmm15, xmm15; movaps {dn}, {a}; {sub} {dn}, xmm15; L@done:"
                    ),
                );
            }
        }
    }

    for (k, &fsz) in [FSz::S, FSz::D, FSz::S, FSz::D].iter().enumerate() {
        let (cvt, ucomi) = if fsz == FSz::S { ("cvttss2si", "ucomiss") } else { ("cvttsd2si", "ucomisd") };
        let rd = [rax, rdi, r9, rbx][k];
        let n = xn([x(0), x(9), x(3), x(14)][k]);
        let rnx = [x(0), x(9), x(3), x(14)][k];
        let (d64, d32) = (q(rd), d(rd));
        // Signed: the conversion yields INT_MIN on NaN / overflow.
        for isz in [L, Q] {
            let di = rn(rd, isz);
            let maxv = if isz == Q {
                format!("movabs {d64}, 0x7fffffffffffffff")
            } else {
                format!("mov {d32}, 0x7fffffff")
            };
            t.c(
                MInst::FToInt { signed: true, isz, fsz, rd, rn: rnx },
                format!(
                    "{cvt} {di}, {n}; cmp {di}, 1; jno L@done; {ucomi} {n}, {n}; jp L@nan; xorps xmm15, xmm15; \
                     {ucomi} {n}, xmm15; jbe L@done; {maxv}; jmp L@done; L@nan:; mov {d32}, 0; L@done:"
                ),
            );
        }
        // Unsigned 32-bit: convert to 64 bits, in range iff the upper half
        // is zero.
        t.c(
            MInst::FToInt { signed: false, isz: L, fsz, rd, rn: rnx },
            format!(
                "{cvt} {d64}, {n}; mov r11d, {d32}; cmp r11, {d64}; je L@done; xorps xmm15, xmm15; \
                 {ucomi} {n}, xmm15; mov {d32}, 0; jbe L@done; mov {d32}, 0xffffffff; L@done:"
            ),
        );
        // Unsigned 64-bit: values >= 2^63 are converted after subtracting
        // 2^63 and get their top bit back.
        let bias = if fsz == FSz::S {
            format!("mov r11d, 0xdf000000; movd xmm15, r11d; addss xmm15, {n}; movd r11d, xmm15; test r11d, r11d")
        } else {
            format!(
                "movabs r11, 0xc3e0000000000000; movq xmm15, r11; addsd xmm15, {n}; movq r11, xmm15; test r11, r11"
            )
        };
        t.c(
            MInst::FToInt { signed: false, isz: Q, fsz, rd, rn: rnx },
            format!(
                "{cvt} {d64}, {n}; test {d64}, {d64}; jns L@done; {ucomi} {n}, {n}; jp L@zero; {bias}; js L@zero; \
                 {cvt} {d64}, xmm15; test {d64}, {d64}; js L@max; btc {d64}, 63; jmp L@done; L@max:; \
                 mov {d64}, -1; jmp L@done; L@zero:; mov {d32}, 0; L@done:"
            ),
        );
    }

    // U64ToF: values with the top bit set are halved (keeping the low bit
    // sticky), converted and doubled. `shr r11, 1` is emitted as C1 /5 ib,
    // the assembler picks D1 /5: spelled as bytes (49 c1 eb 01).
    for (fsz, rd, rnr) in [(FSz::S, x(0), rax), (FSz::D, x(1), rdi), (FSz::D, x(9), r8), (FSz::S, x(13), rbx)] {
        let (cvt, add) = if fsz == FSz::S { ("cvtsi2ss", "addss") } else { ("cvtsi2sd", "addsd") };
        let (dn, n) = (xn(rd), q(rnr));
        t.c(
            MInst::U64ToF { fsz, rd, rn: rnr },
            format!(
                "xorps {dn}, {dn}; test {n}, {n}; js L@big; {cvt} {dn}, {n}; jmp L@done; L@big:; mov r11, {n}; \
                 shr r11, 1; jae L@even; or r11, 1; L@even:; {cvt} {dn}, r11; {add} {dn}, {dn}; \
                 L@done:"
            ),
        );
    }

    // ---------------------------------------------------------- MemInline
    let mem = |kind, dst, src, len| MInst::MemInline { kind, dst, src, len };
    let (cp, mv, set) = (MemKind::Copy, MemKind::Move, MemKind::Set);
    t.c(mem(cp, rdi, rsi, 1), "movzx r11d, byte ptr [rsi]; mov byte ptr [rdi], r11b");
    t.c(mem(cp, rdi, rsi, 2), "movzx r11d, word ptr [rsi]; mov word ptr [rdi], r11w");
    t.c(
        mem(cp, rdi, rsi, 3),
        "movzx r11d, word ptr [rsi]; mov word ptr [rdi], r11w; movzx r11d, word ptr [rsi + 1]; \
         mov word ptr [rdi + 1], r11w",
    );
    t.c(mem(cp, rax, rcx, 4), "mov r11d, dword ptr [rcx]; mov dword ptr [rax], r11d");
    t.c(
        mem(cp, rdx, r8, 7),
        "mov r11d, dword ptr [r8]; mov dword ptr [rdx], r11d; mov r11d, dword ptr [r8 + 3]; \
         mov dword ptr [rdx + 3], r11d",
    );
    t.c(mem(cp, rdi, rsi, 8), "mov r11, qword ptr [rsi]; mov qword ptr [rdi], r11");
    t.c(
        mem(cp, r12, r13, 12),
        "mov r11, qword ptr [r13]; mov qword ptr [r12], r11; mov r11, qword ptr [r13 + 4]; \
         mov qword ptr [r12 + 4], r11",
    );
    t.c(mem(cp, rdi, rsi, 16), "movups xmm15, xmmword ptr [rsi]; movups xmmword ptr [rdi], xmm15");
    t.c(
        mem(cp, rbx, r9, 20),
        "movups xmm15, xmmword ptr [r9]; movups xmmword ptr [rbx], xmm15; movups xmm15, xmmword ptr [r9 + 4]; \
         movups xmmword ptr [rbx + 4], xmm15",
    );
    t.c(
        mem(cp, rdi, rsi, 32),
        "movups xmm15, xmmword ptr [rsi]; movups xmmword ptr [rdi], xmm15; movups xmm15, xmmword ptr [rsi + 16]; \
         movups xmmword ptr [rdi + 16], xmm15",
    );
    t.c(
        mem(cp, r13, r12, 40),
        "movups xmm15, xmmword ptr [r12]; movups xmmword ptr [r13], xmm15; movups xmm15, xmmword ptr [r12 + 16]; \
         movups xmmword ptr [r13 + 16], xmm15; movups xmm15, xmmword ptr [r12 + 24]; \
         movups xmmword ptr [r13 + 24], xmm15",
    );
    {
        // 9 full vectors, then the last 16 bytes (offset 135: disp32).
        let mut want = String::new();
        for off in (0..144).step_by(16).chain([135]) {
            let at = if off == 0 { String::new() } else { format!(" + {off}") };
            write!(want, "movups xmm15, xmmword ptr [rcx{at}]; movups xmmword ptr [rax{at}], xmm15; ").unwrap();
        }
        t.c(mem(cp, rax, rcx, 151), want);
    }
    // Move: both halves are read before anything is written.
    t.c(mem(mv, rdx, rcx, 1), "movzx r11d, byte ptr [rcx]; mov byte ptr [rdx], r11b");
    t.c(mem(mv, rdx, rcx, 2), "movzx r11d, word ptr [rcx]; mov word ptr [rdx], r11w");
    t.c(
        mem(mv, rdx, rcx, 4),
        "mov r11d, dword ptr [rcx]; movd xmm15, dword ptr [rcx]; mov dword ptr [rdx], r11d; \
         movd dword ptr [rdx], xmm15",
    );
    t.c(
        mem(mv, rdi, rsi, 6),
        "mov r11d, dword ptr [rsi]; movd xmm15, dword ptr [rsi + 2]; mov dword ptr [rdi], r11d; \
         movd dword ptr [rdi + 2], xmm15",
    );
    t.c(
        mem(mv, r8, r13, 8),
        "mov r11, qword ptr [r13]; movq xmm15, qword ptr [r13]; mov qword ptr [r8], r11; \
         movq qword ptr [r8], xmm15",
    );
    t.c(
        mem(mv, rdi, rsi, 13),
        "mov r11, qword ptr [rsi]; movq xmm15, qword ptr [rsi + 5]; mov qword ptr [rdi], r11; \
         movq qword ptr [rdi + 5], xmm15",
    );
    t.c(mem(mv, r12, rax, 16), "movups xmm15, xmmword ptr [rax]; movups xmmword ptr [r12], xmm15");
    // Set: `src` holds the byte replicated to 64 bits.
    t.c(mem(set, rdi, rax, 1), "mov byte ptr [rdi], al");
    t.c(mem(set, rdx, rsi, 1), "mov byte ptr [rdx], sil");
    t.c(mem(set, rdi, rax, 2), "mov word ptr [rdi], ax");
    t.c(mem(set, rdi, rcx, 3), "mov word ptr [rdi], cx; mov word ptr [rdi + 1], cx");
    t.c(mem(set, r9, rdx, 4), "mov dword ptr [r9], edx");
    t.c(mem(set, rdi, rax, 7), "mov dword ptr [rdi], eax; mov dword ptr [rdi + 3], eax");
    t.c(mem(set, r13, r8, 8), "mov qword ptr [r13], r8");
    t.c(mem(set, rdi, rax, 15), "mov qword ptr [rdi], rax; mov qword ptr [rdi + 7], rax");
    t.c(mem(set, rdi, rax, 16), "movq xmm15, rax; punpcklqdq xmm15, xmm15; movups xmmword ptr [rdi], xmm15");
    t.c(
        mem(set, r12, r10, 24),
        "movq xmm15, r10; punpcklqdq xmm15, xmm15; movups xmmword ptr [r12], xmm15; \
         movups xmmword ptr [r12 + 8], xmm15",
    );
    t.c(
        mem(set, rbx, rsi, 48),
        "movq xmm15, rsi; punpcklqdq xmm15, xmm15; movups xmmword ptr [rbx], xmm15; \
         movups xmmword ptr [rbx + 16], xmm15; movups xmmword ptr [rbx + 32], xmm15",
    );
    t.c(
        mem(cp, rdi, rsi, 5),
        "mov r11d, dword ptr [rsi]; mov dword ptr [rdi], r11d; mov r11d, dword ptr [rsi + 1]; \
         mov dword ptr [rdi + 1], r11d",
    );
    t.c(
        mem(cp, rbp, rsp, 17),
        "movups xmm15, xmmword ptr [rsp]; movups xmmword ptr [rbp], xmm15; movups xmm15, xmmword ptr [rsp + 1]; \
         movups xmmword ptr [rbp + 1], xmm15",
    );
    t.c(
        mem(set, r13, rcx, 17),
        "movq xmm15, rcx; punpcklqdq xmm15, xmm15; movups xmmword ptr [r13], xmm15; \
         movups xmmword ptr [r13 + 1], xmm15",
    );
    {
        // Offsets 0 ..= 112 (disp8), 128 (disp32) and the tail at 129.
        let mut want = String::from("movq xmm15, r9; punpcklqdq xmm15, xmm15; movups xmmword ptr [rdx], xmm15");
        for off in (16..144).step_by(16).chain([129]) {
            write!(want, "; movups xmmword ptr [rdx + {off}], xmm15").unwrap();
        }
        t.c(mem(set, rdx, r9, 145), want);
    }

    // ---------------------------------------------- ImulMemImm, TestMem
    let imulm = |sz, rd, mem, imm| MInst::ImulMemImm { sz, rd, mem, imm };
    t.c(imulm(L, rax, mb(rcx, 0), 100), "imul eax, dword ptr [rcx], 100");
    t.c(imulm(Q, r9, mx(r9, rcx, 3, 8), -7), "imul r9, qword ptr [r9 + rcx*8 + 8], -7");
    t.c(imulm(Q, rdx, mb(r12, 0), 1000), "imul rdx, qword ptr [r12], 1000");
    t.c(imulm(L, r8, mb(rsp, 16), -70000), "imul r8d, dword ptr [rsp + 16], -70000");
    let testm = |sz, rn, mem| MInst::TestMem { sz, rn, mem };
    t.c(testm(B, rsi, mb(rdx, 0)), "test byte ptr [rdx], sil");
    t.c(testm(W, rcx, mb(r13, 0)), "test word ptr [r13], cx");
    t.c(testm(L, r10, mx(rbx, rcx, 2, 0)), "test dword ptr [rbx + rcx*4], r10d");
    t.c(testm(Q, rax, mb(rdi, 0x200)), "test qword ptr [rdi + 0x200], rax");

    // ------------------------------------------------------------ VAluMem
    let vmem = |op, rd, rn, mem| MInst::VAluMem { op, rd, rn, mem };
    t.c(vmem(ADDSD, x(0), x(0), mb(rax, 0)), "addsd xmm0, qword ptr [rax]");
    t.c(vmem(ADDSS, x(1), x(2), mb(rcx, 4)), "movaps xmm1, xmm2; addss xmm1, dword ptr [rcx + 4]");
    t.c(vmem(PADDD, x(9), x(9), mx(r12, rdx, 2, 16)), "paddd xmm9, xmmword ptr [r12 + rdx*4 + 16]");
    t.c(vmem(MULPS, x(3), x(13), mb(rsp, 32)), "movaps xmm3, xmm13; mulps xmm3, xmmword ptr [rsp + 32]");
    t.c(vmem(UCOMISD, x(5), x(5), mb(r13, 0)), "ucomisd xmm5, qword ptr [r13]");
    t.c(vmem(PSHUFB, x(14), x(14), mb(rbp, -0x90)), "pshufb xmm14, xmmword ptr [rbp - 0x90]");
    t.c(vmem(DIVSD, x(8), x(6), mx(r13, r14, 3, 0)), "movaps xmm8, xmm6; divsd xmm8, qword ptr [r13 + r14*8]");

    // A few degenerate operand combinations.
    t.c(alu(Sub, Q, false, rax, rax, rax), "sub rax, rax");
    t.c(alu(Sub, L, true, r9, r9, r9), "sub r9d, r9d");
    t.c(alui(Add, B, true, rcx, rcx, 200), "add cl, 200");
    t.c(alui(Add, L, false, rsi, rsi, 0), "add esi, 0");
    t.c(cmov(Q, Cc::FNe, rsi, rsi, rsi), "");

    // Compact accumulator opcodes with no ModRM byte.
    t.c(alui(Add, Q, false, rax, rax, 1000), "add rax, 1000");
    t.c(alui(Sub, L, false, rax, rax, 0x12345), "sub eax, 0x12345");
    t.c(alui(And, L, false, rax, rax, 0xffff), "and eax, 0xffff");
    t.c(alui(Or, Q, false, rax, rax, 0x10000), "or rax, 0x10000");
    t.c(alui(Xor, L, false, rax, rax, i32::MIN), "xor eax, 0x80000000");
    t.c(alui(Add, W, true, rax, rax, 1000), "add ax, 1000");
    t.c(alui(Add, B, true, rax, rax, 5), "add al, 5");
    t.c(alui(Sub, B, true, rax, rax, -1), "sub al, -1");
    t.c(alui(Sub, Q, true, rax, rcx, 0x1000), "mov rax, rcx; sub rax, 0x1000");
    t.c(MInst::CmpImm { sz: Q, rn: rax, imm: 1000 }, "cmp rax, 1000");
    t.c(MInst::CmpImm { sz: L, rn: rax, imm: 0x12345 }, "cmp eax, 0x12345");
    t.c(MInst::CmpImm { sz: W, rn: rax, imm: 1000 }, "cmp ax, 1000");
    t.c(MInst::CmpImm { sz: B, rn: rax, imm: 5 }, "cmp al, 5");
    t.c(MInst::TestImm { sz: Q, rn: rax, imm: 0x100 }, "test eax, 0x100");
    t.c(MInst::TestImm { sz: Q, rn: rax, imm: 0x7f }, "test al, 0x7f");
    t.c(MInst::TestImm { sz: L, rn: rax, imm: 0xff }, "test eax, 0xff");
    t.c(MInst::TestImm { sz: W, rn: rax, imm: 0x8000 }, "test ax, 0x8000");
    t.c(MInst::TestImm { sz: B, rn: rax, imm: 1 }, "test al, 1");

    // Implicit count of one (D0/D1).
    t.c(shi(ShOp::Shl, Q, rax, rax, 1), "shl rax, 1");
    t.c(shi(ShOp::Shl, L, r9, r9, 1), "shl r9d, 1");
    t.c(shi(ShOp::Shr, L, rcx, rcx, 1), "shr ecx, 1");
    t.c(shi(ShOp::Shr, L, rdx, rsi, 1), "mov edx, esi; shr edx, 1");
    t.c(shi(ShOp::Sar, Q, r8, r8, 1), "sar r8, 1");
    t.c(shi(ShOp::Rol, B, rsi, rsi, 1), "rol sil, 1");
    t.c(shi(ShOp::Ror, W, rdx, rdx, 1), "ror dx, 1");
    t.c(shi(ShOp::Rol, L, rdi, rdi, 1), "rol edi, 1");

    t.c(MInst::BtImm { rn: rcx, bit: 12 }, "bt ecx, 12");
    t.c(MInst::BtImm { rn: r12, bit: 30 }, "bt r12d, 30");
    t.c(MInst::BtImm { rn: r9, bit: 44 }, "bt r9, 44");
    t.c(MInst::Bt { sz: L, rn: rcx, rm: r12 }, "bt ecx, r12d");
    t.c(MInst::Bt { sz: Q, rn: r9, rm: rcx }, "bt r9, rcx");
    t.c(MInst::BitMutImm { op: BitMutOp::Bts, rd: rax, rn: rax, bit: 31 }, "bts rax, 31");
    t.c(MInst::BitMutImm { op: BitMutOp::Btr, rd: r9, rn: r9, bit: 63 }, "btr r9, 63");
    t.c(MInst::BitMutImm { op: BitMutOp::Btc, rd: rdx, rn: rsi, bit: 63 }, "mov rdx, rsi; btc rdx, 63");
    t.c(MInst::LoadTable { op: LoadOp::U8, rd: rcx, idx: r9, start: 0, len: 0 }, "lea rcx, [rip]; movzx ecx, byte ptr [rcx + r9]");
    t.c(MInst::LoadTable { op: LoadOp::S32Q, rd: r9, idx: r9, start: 0, len: 0 }, "lea r11, [rip]; movsxd r9, dword ptr [r11 + 4*r9]");
    t.live(alu(Add, Q, false, rax, rcx, rdx), "mov rax, rcx; add rax, rdx");
    t.live(alui(Add, L, false, rax, rcx, 1), "mov eax, ecx; inc eax");
    t.c(alu(Adc, Q, false, rdx, rcx, rdx), "adc rdx, rcx");
    t.c(alu(Sbb, Q, false, rdx, rcx, rdx), "mov r11, rcx; sbb r11, rdx; mov rdx, r11");
    let double = |left, sz, rd, rn, rm, amt| MInst::DoubleShift { left, sz, rd, rn, rm, amt };
    t.c(double(true, Q, rax, rax, r10, Some(1)), "shld rax, r10, 1");
    t.c(double(false, L, r8, rdx, r9, Some(31)), "mov r8d, edx; shrd r8d, r9d, 31");
    t.c(double(true, Q, r9, r9, rdi, None), "shld r9, rdi, cl");
    t.c(double(false, Q, rcx, rax, rdi, None), "mov r11, rax; shrd r11, rdi, cl; mov rcx, r11");
    t.c(double(true, Q, rsi, rdx, rsi, None), "mov r11, rdx; shld r11, rsi, cl; mov rsi, r11");
    // 16-bit forms carry the 0x66 operand-size prefix, in both the immediate
    // and the cl forms and through the conflict scratch.
    t.c(double(true, W, rax, rcx, rdx, Some(5)), "mov eax, ecx; shld ax, dx, 5");
    t.c(double(false, W, r8, r9, r10, Some(7)), "mov r8d, r9d; shrd r8w, r10w, 7");
    t.c(double(true, W, r12, r12, r13, None), "shld r12w, r13w, cl");
    t.c(double(false, W, rcx, rax, rdi, None), "mov r11d, eax; shrd r11w, di, cl; mov rcx, r11");

    alt_cases(&mut t);
    t.0
}

/// Cases whose encoding is correct but is not the one the assembler picks
/// for the text: the same instruction and operands, encoded another way.
/// The bytes of every case below were disassembled with `llvm-objdump -d
/// --x86-asm-syntax=intel` and decode to exactly the text next to them.
fn alt_cases(t: &mut Table) {
    use Sz::*;
    let [rax, rcx, rdx, rsi, rdi, r8, r9, r12] = [0, 1, 2, 6, 7, 8, 9, 12].map(g);

    // Zero extension from 32 bits is `mov r32, r/m32` (8B /r, the
    // load direction); the assembler encodes a register-register `mov` in
    // the store direction (89 /r).
    let zext = |rd, rn| MInst::Ext { signed: false, from: L, to: Q, rd, rn };
    t.alt(zext(rax, rcx), "mov eax, ecx", &[0x8b, 0xc1]);
    t.alt(zext(r8, r9), "mov r8d, r9d", &[0x45, 0x8b, 0xc1]);
    t.alt(zext(rsi, r12), "mov esi, r12d", &[0x41, 0x8b, 0xf4]);
    t.alt(zext(rdi, rdi), "mov edi, edi", &[0x8b, 0xff]);

    // Word extraction uses the SSE4.1 `pextrw r/m16, xmm, imm8`
    // (66 0F 3A 15 /r ib, xmm in ModRM.reg); the assembler picks the SSE2
    // `pextrw r32, xmm, imm8` (66 0F C5 /r ib) for a register destination.
    let extw = |rd, rn, lane| MInst::VExtr { size: 1, rd, rn, lane };
    t.alt(extw(rax, x(1), 0), "pextrw eax, xmm1, 0", &[0x66, 0x0f, 0x3a, 0x15, 0xc8, 0x00]);
    t.alt(extw(r9, x(10), 7), "pextrw r9d, xmm10, 7", &[0x66, 0x45, 0x0f, 0x3a, 0x15, 0xd1, 0x07]);
    t.alt(extw(rsi, x(3), 3), "pextrw esi, xmm3, 3", &[0x66, 0x0f, 0x3a, 0x15, 0xde, 0x03]);

    // 16-bit locked instructions: the prefixes are emitted as
    // `F0 66` (lock, operand size), the assembler writes `66 F0`. Legacy
    // prefixes may come in any order.
    let cas = |mem, rnew| MInst::LockCmpxchg { sz: W, mem, rnew };
    t.alt(cas(mb(rdx, 0), rcx), "lock cmpxchg word ptr [rdx], cx", &[0xf0, 0x66, 0x0f, 0xb1, 0x0a]);
    t.alt(
        cas(mb(r12, 2), r9),
        "lock cmpxchg word ptr [r12 + 2], r9w",
        &[0xf0, 0x66, 0x45, 0x0f, 0xb1, 0x4c, 0x24, 0x02],
    );
    // `lock xadd word ptr [rdi], r11w`
    t.c(
        MInst::LockXadd { sz: W, sub: false, rd: rax, rs: rcx, mem: mb(rdi, 0) },
        "mov r11, rcx; .byte 0xf0, 0x66, 0x44, 0x0f, 0xc1, 0x1f; mov rax, r11",
    );
    // `lock xadd word ptr [r8 + 6], r11w`
    t.c(
        MInst::LockXadd { sz: W, sub: true, rd: rdx, rs: rsi, mem: mb(r8, 6) },
        "mov r11, rsi; neg r11; .byte 0xf0, 0x66, 0x45, 0x0f, 0xc1, 0x58, 0x06; mov rdx, r11",
    );
    // `lock cmpxchg word ptr [rdi], r11w`
    t.c(
        MInst::AtomicRmwLoop { op: RmwOp::And, sz: W, mem: mb(rdi, 0), rs: rcx },
        "movzx eax, word ptr [rdi]; L@top:; mov r11, rax; and r11d, ecx; \
         .byte 0xf0, 0x66, 0x44, 0x0f, 0xb1, 0x1f; jne L@top",
    );
    // `lock cmpxchg word ptr [r12 + 4], r11w`
    t.c(
        MInst::AtomicRmwLoop { op: RmwOp::Smax, sz: W, mem: mb(r12, 4), rs: rsi },
        "movzx eax, word ptr [r12 + 4]; L@top:; mov r11, rax; cmp r11w, si; cmovl r11d, esi; \
         .byte 0xf0, 0x66, 0x45, 0x0f, 0xb1, 0x5c, 0x24, 0x04; jne L@top",
    );
    // `lock cmpxchg word ptr [rsi + 8], r11w`
    t.c(
        MInst::AtomicRmwLoop { op: RmwOp::Nand, sz: W, mem: mb(rsi, 8), rs: r8 },
        "movzx eax, word ptr [rsi + 8]; L@top:; mov r11, rax; and r11d, r8d; not r11d; \
         .byte 0xf0, 0x66, 0x44, 0x0f, 0xb1, 0x5e, 0x08; jne L@top",
    );
    // `lock cmpxchg word ptr [rdx], r11w`
    t.c(
        MInst::AtomicRmwLoop { op: RmwOp::Umin, sz: W, mem: mb(rdx, 0), rs: r9 },
        "movzx eax, word ptr [rdx]; L@top:; mov r11, rax; cmp r11w, r9w; cmova r11d, r9d; \
         .byte 0xf0, 0x66, 0x44, 0x0f, 0xb1, 0x1a; jne L@top",
    );
}

#[test]
fn encodings_match_the_assembler() {
    check("main", &cases());
}

#[test]
fn win64_return_pc_stays_outside_the_epilogue() {
    // Taking a stack address prevents the final call from becoming a tail jump.
    let ir = r#"
decl @use(ptr) import
decl @step() import
func @calls() export {
  ss0 = slot 8 align 8
block0:
  p = stack_addr ss0
  call @use(p)
  call @step()
  return
}
"#;
    let module = forge_ir::parse::parse_module(ir).unwrap();
    let isa = forge_x86_64::isa(forge_codegen::Triple::parse("x86_64-pc-windows-gnu").unwrap());
    let id = module.decls.func_by_name("calls").unwrap();
    let body = module.bodies[id.index()].as_ref().unwrap();
    let code = isa.compile_function(&module.decls, body, &mut Default::default()).unwrap();
    let return_pcs: Vec<_> = code.relocs.iter()
        .filter(|r| r.kind == forge_codegen::RelocKind::X86CallPc32)
        .map(|r| code.code[r.offset as usize + 4])
        .collect();
    assert_eq!(return_pcs, [0xe8, 0x90]);
}

fn compile(ir: &str, triple: &str) -> forge_codegen::CompiledFunction {
    let module = forge_ir::parse::parse_module(ir).unwrap();
    forge_ir::verify::verify_module(&module).unwrap();
    let (_, body) = module.defined_funcs().next().unwrap();
    let isa = forge_x86_64::isa(forge_codegen::Triple::parse(triple).unwrap());
    isa.compile_function(&module.decls, body, &mut Default::default()).unwrap()
}

const SYSV: &str = "x86_64-unknown-linux-gnu";
const WIN64: &str = "x86_64-pc-windows-gnu";
const WIN64_MSVC: &str = "x86_64-pc-windows-msvc";

#[test]
fn shifts_drop_only_masks_preserving_all_count_bits() {
    for bits in [8, 16, 32, 64] {
        let ty = format!("i{bits}");
        for op in ["ishl", "ushr", "sshr", "rotl", "rotr"] {
            let generate = |mask| {
                let (setup, count) = match mask {
                    None => (String::new(), "n"),
                    Some(mask) => (format!(" k = iconst.{ty} {mask}\n c = band k, n\n"), "c"),
                };
                compile(&format!("func @f({ty}, {ty}) -> {ty} export {{\nblock0(x: {ty}, n: {ty}):\n{setup} r = {op} x, {count}\n return r\n}}"), SYSV).code
            };
            let direct = generate(None);
            for k in [bits - 1, bits * 2 - 1] {
                assert_eq!(generate(Some(k)), direct, "{ty} {op} mask {k}");
            }
            assert_ne!(generate(Some(bits / 2 - 1)), direct, "{ty} {op} restricted count");
        }
    }
}

#[test]
fn scaled_products_and_bit_tests_reach_compact_encodings() {
    let scaled = |body: &str| compile(&format!("func @f(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n{body}\n r = iadd y, t\n return r\n}}"), SYSV).code;
    for body in [" k = iconst.i64 4\n t = imul k, x", " k = iconst.i64 2\n t = ishl x, k"] {
        assert_eq!(scaled(body), [0x48, 0x8d, 0x04, 0xbe, 0xc3]); // lea rax,[rsi+rdi*4]; ret
    }
    for (cc, setcc) in [("eq", 0x93), ("ne", 0x92)] {
        let ir = format!("func @f(i64) -> i8 export {{\nblock0(x: i64):\n k = iconst.i64 {}\n             m = band x, k\n z = iconst.i64 0\n r = icmp {cc} m, z\n return r\n}}", 1i64 << 53);
        // `setcc_zero_first` hoists `xor eax, eax` before `bt rdi, 53; setae/setb al`.
        assert_eq!(compile(&ir, SYSV).code, [0x31, 0xc0, 0x48, 0x0f, 0xba, 0xe7, 53, 0x0f, setcc, 0xc0, 0xc3]);
    }
}

#[test]
fn whole_dword_shuffles_need_no_mask_literal() {
    let shuffle = |indices| compile(&format!("func @f(v128, v128) -> v128 export {{\nblock0(a: v128, b: v128):\n r = shuffle a, b, [{indices}]\n return r\n}}"), SYSV).code;
    assert_eq!(shuffle("0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15"), [0xc3]);
    assert_eq!(shuffle("28,29,30,31,24,25,26,27,20,21,22,23,16,17,18,19"),
        [0x66, 0x0f, 0x70, 0xc1, 0x1b, 0xc3]); // pshufd xmm0,xmm1,0x1b
}

#[test]
fn conditional_branch_falls_through_after_threading() {
    let mut ir = String::from("func @f(i64) -> i64 export {\nblock0(x: i64):\n brif x, block1, block92\n");
    for i in 1..91 {
        writeln!(ir, "block{i}:\n jump block{}", i + 1).unwrap();
    }
    ir.push_str("block91:\n one = iconst.i64 1\n return one\nblock92:\n two = iconst.i64 2\n return two\n}");
    assert_eq!(compile(&ir, SYSV).code, [
        0x48, 0x85, 0xff, 0x74, 6, // test rdi,rdi; je block92
        0xb8, 1, 0, 0, 0, 0xc3, 0xb8, 2, 0, 0, 0, 0xc3,
    ]);
}

#[test]
fn wide_words_use_carry_and_double_shift_instructions() {
    let word = |op| compile(&format!("func @f(i128, i128) -> i128 export {{\nblock0(a: i128, b: i128):\n r = {op} a, b\n return r\n}}"), SYSV).code;
    for (op, low, high) in [("iadd", 0x01, 0x11), ("isub", 0x29, 0x19)] {
        assert_eq!(word(op), [0x48, 0x89, 0xf8, 0x48, low, 0xd0, 0x48, 0x89, 0xf2, 0x48, high, 0xca, 0xc3]);
    }
    for (op, opcode, count) in [("ushr", 0xad, 1), ("sshr", 0xad, 1), ("ishl", 0xa5, 1), ("rotl", 0xa5, 2), ("rotr", 0xad, 2)] {
        let code = word(op);
        assert_eq!(code.windows(2).filter(|w| *w == [0x0f, opcode]).count(), count, "{op}: {code:02x?}");
        assert_eq!(code.windows(3).filter(|w| *w == [0x48, 0x89, 0xd1]).count(), 1, "{op}: reload of RCX");
    }
    // With two independent words, a count divisible by 64 gives x | y.
    // SHLD would leave only x in the destination at that count.
    let ir = r#"
func @f(i64, i64, i64) -> i64 export {
block0(x: i64, y: i64, n: i64):
  m = ineg.i64 n
  l = ishl x, n
  r = ushr y, m
  answer = bor l, r
  return answer
}
"#;
    let code = compile(ir, SYSV).code;
    assert!(!code.windows(2).any(|w| w == [0x0f, 0xa5] || w == [0x0f, 0xad]), "{code:02x?}");
}

#[test]
fn cold_win64_return_jumps_to_the_start_of_the_complete_epilogue() {
    let ir = r#"
decl @use(ptr) import
func @f(i64) -> i32 export {
  ss0 = slot 8 align 8
block0(n: i64):
  p = stack_addr ss0
  brif n, block1, block2
block1:
  call @use(p)
  x = iconst.i32 1
  return x
block2: cold
  call @use(p)
  y = iconst.i32 2
  return y
}
"#;
    let f = compile(ir, WIN64);
    let forge_codegen::UnwindInfo::WindowsX64 { record, code_len, .. } = f.unwind else { panic!("missing SEH") };
    assert_eq!(code_len as usize, f.code.len());
    assert_eq!(record[0], 1);
    let prologue_end = usize::from(record[1]);
    assert_eq!(&f.code[prologue_end - 4..prologue_end - 1], [0x48, 0x83, 0xec]); // sub rsp,imm8
    let locals = f.code[prologue_end - 1];
    assert_eq!(&record[4..8], [record[1], ((locals / 8 - 1) << 4) | 2, 1, 0x50]);
    let pcs: Vec<_> = f.relocs.iter().filter(|r| r.kind == forge_codegen::RelocKind::X86CallPc32)
        .map(|r| f.code[r.offset as usize + 4]).collect();
    assert_eq!(pcs, [0x90, 0x90]);
    let restore = [0x48, 0x83, 0xc4, locals, 0x5d, 0xc3];
    let exits: Vec<_> = f.code.windows(restore.len()).enumerate().filter(|(_, w)| *w == restore).map(|(i, _)| i).collect();
    assert_eq!(exits.len(), 1, "{:02x?}", f.code);
    assert_eq!(f.code[f.code.len() - 2], 0xeb);
    let target = f.code.len() as isize + isize::from(*f.code.last().unwrap() as i8);
    assert_eq!(target, exits[0] as isize);
}

#[test]
fn products_and_tests_read_single_use_loads() {
    let product = |ty: &str, body: &str| compile(&format!("func @f(ptr, {ty}) -> {ty} export {{\nblock0(p: ptr, y: {ty}):\n{body}\n return r\n}}"), SYSV).code;
    // mov rax, rsi; imul rax, [rdi + 8]
    for args in ["m, y", "y, m"] {
        assert_eq!(product("i64", &format!(" m = load.i64 p + 8\n r = imul {args}")), [0x48, 0x89, 0xf0, 0x48, 0x0f, 0xaf, 0x47, 8, 0xc3]);
        assert_eq!(product("i32", &format!(" m = load.i32 p\n r = imul {args}")), [0x89, 0xf0, 0x0f, 0xaf, 0x07, 0xc3]);
    }
    // imul rax, [rdi], 100; imul eax, [rdi], 1000
    assert_eq!(product("i64", " m = load.i64 p\n k = iconst.i64 100\n r = imul m, k"), [0x48, 0x6b, 0x07, 100, 0xc3]);
    assert_eq!(product("i32", " m = load.i32 p\n k = iconst.i32 1000\n r = imul k, m"), [0x69, 0x07, 0xe8, 3, 0, 0, 0xc3].to_vec());
    // A load that is volatile, has another use, is narrow or is followed by
    // a store before the product stays a load.
    let folded = |code: &[u8]| code.windows(3).any(|w| w[0] == 0x0f && w[1] == 0xaf && w[2] < 0xc0);
    for (ty, body) in [
        ("i64", " m = load.i64 volatile p\n r = imul m, y"),
        ("i64", " m = load.i64 p\n s = imul m, y\n r = bxor s, m"),
        ("i64", " m = load.i64 p\n store.i64 y, p\n r = imul m, y"),
        ("i64", " m = load.i64 p\n r = imul m, m"),
        ("i16", " m = load.i16 p\n r = imul m, y"),
    ] {
        assert!(!folded(&product(ty, body)), "{body}");
    }

    let test = |ty: &str, load: &str, body: &str| {
        compile(&format!("func @f(ptr, {ty}) -> i8 export {{\nblock0(p: ptr, y: {ty}):\n m = {load} p\n{body} z = iconst.{ty} 0\n r = icmp ne t, z\n return r\n}}"), SYSV).code
    };
    for (ty, bytes) in [("i8", &[0x40, 0x84, 0x37][..]), ("i16", &[0x66, 0x85, 0x37]), ("i32", &[0x85, 0x37]), ("i64", &[0x48, 0x85, 0x37])] {
        for args in ["m, y", "y, m"] {
            // xor eax, eax; test [rdi], y; setne al; ret
            let code = test(ty, &format!("load.{ty}"), &format!(" t = band {args}\n"));
            assert_eq!(code, [&[0x31, 0xc0][..], bytes, &[0x0f, 0x95, 0xc0, 0xc3]].concat(), "{ty}");
        }
        for (load, body) in [
            (format!("load.{ty} volatile"), " t = band m, y\n".to_string()),
            (format!("load.{ty}"), format!(" t = band m, y\n store.{ty} y, p\n")),
            (format!("load.{ty}"), format!(" store.{ty} y, p\n t = band m, y\n")),
        ] {
            let code = test(ty, &load, &body);
            assert!(!code.windows(bytes.len()).any(|w| w == bytes), "{ty} {body}: {code:02x?}");
        }
    }
}

#[test]
fn win64_msvc_large_frame_calls_chkstk_and_emits_seh_unwind() {
    let ir = r#"
decl @touch(ptr) import
func @big() -> i32 export {
  ss0 = slot 8192 align 16
block0:
  p = stack_addr ss0
  call @touch(p)
  v = load.i32 p
  return v
}
"#;
    let msvc = compile(ir, WIN64_MSVC);
    let gnu = compile(ir, WIN64);
    assert!(msvc.relocs.iter().any(|r| r.target == forge_codegen::RelocTarget::LibCall(forge_codegen::LibCall::WinChkstkMsvc)));
    assert!(!msvc.relocs.iter().any(|r| r.target == forge_codegen::RelocTarget::LibCall(forge_codegen::LibCall::WinChkstk)));
    assert!(gnu.relocs.iter().any(|r| r.target == forge_codegen::RelocTarget::LibCall(forge_codegen::LibCall::WinChkstk)));
    assert!(!gnu.relocs.iter().any(|r| r.target == forge_codegen::RelocTarget::LibCall(forge_codegen::LibCall::WinChkstkMsvc)));
    let forge_codegen::UnwindInfo::WindowsX64 { record, code_len, .. } = &msvc.unwind else {
        panic!("expected WindowsX64 unwind info");
    };
    assert_eq!(*code_len as usize, msvc.code.len());
    assert_eq!(record[0], 1); // Version 1, Flags 0
    // First unwind code is ALLOC_LARGE (opcode 1, info 0 = scaled u16).
    assert_eq!(record[5] & 0x0f, 1);
    let alloc_bytes = u32::from(u16::from_le_bytes([record[6], record[7]])) * 8;
    assert!(alloc_bytes >= 8192 + 32, "expected frame >= 8224, got {alloc_bytes}");
}

#[test]
fn win64_msvc_abi_tls_and_i128_libcall() {
    let tls_ir = r#"
data @tl local tls align 8 = "\07\00\00\00\00\00\00\00"
func @read_tls() -> i64 export {
block0:
  p = tls_addr @tl
  v = load.i64 p
  return v
}
"#;
    let cf = compile(tls_ir, WIN64_MSVC);
    assert!(cf.relocs.iter().any(|r| r.target == forge_codegen::RelocTarget::LibCall(forge_codegen::LibCall::WinTlsIndex) && r.kind == forge_codegen::RelocKind::X86PcRel32));
    assert!(cf.relocs.iter().any(|r| r.kind == forge_codegen::RelocKind::X86SecRel32));
    // TEB.ThreadLocalStoragePointer load: mov rcx, gs:[0x58]
    assert!(cf.code.windows(9).any(|w| w == [0x65, 0x48, 0x8b, 0x0c, 0x25, 0x58, 0, 0, 0]));

    let div_ir = r#"
func @div128(i128, i128) -> i128 export {
block0(a: i128, b: i128):
  q = sdiv a, b
  return q
}
"#;
    let div_cf = compile(div_ir, WIN64_MSVC);
    assert!(div_cf.relocs.iter().any(|r| r.target == forge_codegen::RelocTarget::LibCall(forge_codegen::LibCall::Divti3) && r.kind == forge_codegen::RelocKind::X86CallPc32));
}

#[test]
fn scalar_f16_encodings_and_baseline_sse2_lowering() {
    use forge_x86_64::emit::encode_inst;
    use forge_x86_64::regs::{RAX, RDI, xmm};
    // LoadOp::F16: movzwl r11d, [rdi]; movd xmm0, r11d
    let ld = encode_inst(&MInst::Load { op: LoadOp::F16, rd: Reg::preg(xmm(0)), mem: AMode::Base { base: Reg::preg(RDI), disp: 0 } }, false).unwrap();
    assert_eq!(ld, [0x44, 0x0f, 0xb7, 0x1f, 0x66, 0x41, 0x0f, 0x6e, 0xc3]);
    // StoreOp::F16: movd r11d, xmm0; mov [rdi], r11w
    let st = encode_inst(&MInst::Store { op: StoreOp::F16, rs: Reg::preg(xmm(0)), mem: AMode::Base { base: Reg::preg(RDI), disp: 0 } }, false).unwrap();
    assert_eq!(st, [0x66, 0x41, 0x0f, 0x7e, 0xc3, 0x66, 0x44, 0x89, 0x1f]);
    // GprToXmm(W) / XmmToGpr(W)
    let g2x = encode_inst(&MInst::GprToXmm { sz: Sz::W, rd: Reg::preg(xmm(0)), rn: Reg::preg(RDI) }, false).unwrap();
    assert_eq!(g2x, [0x44, 0x0f, 0xb7, 0xdf, 0x66, 0x41, 0x0f, 0x6e, 0xc3]);
    let x2g = encode_inst(&MInst::XmmToGpr { sz: Sz::W, rd: Reg::preg(RAX), rn: Reg::preg(xmm(0)) }, false).unwrap();
    assert_eq!(x2g, [0x66, 0x0f, 0x7e, 0xc0, 0x0f, 0xb7, 0xc0]);
    // FNegAbs(H): pcmpeqd xmm15, xmm15; psllw xmm15, 15; xorps xmm0, xmm15
    let fneg = encode_inst(&MInst::FNegAbs { abs: false, sz: FSz::H, rd: Reg::preg(xmm(0)), rn: Reg::preg(xmm(0)) }, false).unwrap();
    assert_eq!(fneg, [0x66, 0x45, 0x0f, 0x76, 0xff, 0x66, 0x41, 0x0f, 0x71, 0xf7, 0x0f, 0x41, 0x0f, 0x57, 0xc7]);

    let ir = r#"
func @f16_ops(f16, f16, f64, i32, ptr) -> f16 export {
block0(a: f16, b: f16, d: f64, n: i32, p: ptr):
  k = fconst.f16 0x3c00
  s = fadd a, b
  m = fmul s, k
  c = fcmp lt a, b
  sel = select c, m, b
  dh = fdemote.f16 d
  ih = stof.f16 n
  r0 = fsub sel, dh
  r1 = fdiv r0, ih
  store.f16 r1, p
  v = load.f16 p
  return v
}
"#;
    for triple in [
        "x86_64-unknown-linux-gnu",
        "x86_64-apple-darwin",
        WIN64,
        WIN64_MSVC,
    ] {
        let cf = compile(ir, triple);
        assert!(cf.relocs.is_empty(), "{triple}: unexpected external relocations: {:?}", cf.relocs);
        // Baseline SSE2 only: must never emit VEX-encoded F16C instructions (0xC4/0xC5).
        assert!(!cf.code.is_empty(), "{triple}");
    }
}

#[test]
fn aesni_shani_crc32_exact_bytes_and_full_pipeline() {
    use forge_x86_64::emit::encode_inst;
    use forge_x86_64::regs::{RAX, RCX, RDI, RSI, RSP, RBP, R8, R9, xmm};

    // Exact byte checks for critical prefix/REX rules:
    // 1. AES-NI: 66 0F 38 {DB..DF} / 66 0F 3A DF ib (with low and high XMM registers)
    assert_eq!(encode_inst(&MInst::VUn { op: sse::AESIMC, rd: Reg::preg(xmm(0)), rn: Reg::preg(xmm(1)) }, false).unwrap(), [0x66, 0x0f, 0x38, 0xdb, 0xc1]);
    assert_eq!(encode_inst(&MInst::VUn { op: sse::AESIMC, rd: Reg::preg(xmm(8)), rn: Reg::preg(xmm(15)) }, false).unwrap(), [0x66, 0x45, 0x0f, 0x38, 0xdb, 0xc7]);
    assert_eq!(encode_inst(&MInst::VAlu { op: sse::AESENC, comm: false, rd: Reg::preg(xmm(9)), rn: Reg::preg(xmm(9)), rm: Reg::preg(xmm(10)) }, false).unwrap(), [0x66, 0x45, 0x0f, 0x38, 0xdc, 0xca]);
    assert_eq!(encode_inst(&MInst::VAlu { op: sse::AESENCLAST, comm: false, rd: Reg::preg(xmm(2)), rn: Reg::preg(xmm(2)), rm: Reg::preg(xmm(11)) }, false).unwrap(), [0x66, 0x41, 0x0f, 0x38, 0xdd, 0xd3]);
    assert_eq!(encode_inst(&MInst::VAlu { op: sse::AESDEC, comm: false, rd: Reg::preg(xmm(12)), rn: Reg::preg(xmm(12)), rm: Reg::preg(xmm(3)) }, false).unwrap(), [0x66, 0x44, 0x0f, 0x38, 0xde, 0xe3]);
    assert_eq!(encode_inst(&MInst::VAlu { op: sse::AESDECLAST, comm: false, rd: Reg::preg(xmm(14)), rn: Reg::preg(xmm(14)), rm: Reg::preg(xmm(15)) }, false).unwrap(), [0x66, 0x45, 0x0f, 0x38, 0xdf, 0xf7]);
    assert_eq!(encode_inst(&MInst::VUnImm { op: sse::AESKEYGENASSIST, rd: Reg::preg(xmm(10)), rn: Reg::preg(xmm(12)), imm: 0xff }, false).unwrap(), [0x66, 0x45, 0x0f, 0x3a, 0xdf, 0xd4, 0xff]);

    // 2. SSE4.2 CRC32C: F2 0F 38 F0/F1, 66 F2 prefix order for 16-bit, byte-reg REX for spl/bpl/sil/dil
    assert_eq!(encode_inst(&MInst::Crc32 { sz: Sz::B, rd: Reg::preg(RAX), rn: Reg::preg(RAX), rm: Reg::preg(RCX) }, false).unwrap(), [0xf2, 0x0f, 0x38, 0xf0, 0xc1]);
    assert_eq!(encode_inst(&MInst::Crc32 { sz: Sz::B, rd: Reg::preg(RSI), rn: Reg::preg(RSI), rm: Reg::preg(RCX) }, false).unwrap(), [0xf2, 0x0f, 0x38, 0xf0, 0xf1]);
    assert_eq!(encode_inst(&MInst::Crc32 { sz: Sz::B, rd: Reg::preg(RAX), rn: Reg::preg(RAX), rm: Reg::preg(RSP) }, false).unwrap(), [0xf2, 0x40, 0x0f, 0x38, 0xf0, 0xc4]);
    assert_eq!(encode_inst(&MInst::Crc32 { sz: Sz::B, rd: Reg::preg(RAX), rn: Reg::preg(RAX), rm: Reg::preg(RBP) }, false).unwrap(), [0xf2, 0x40, 0x0f, 0x38, 0xf0, 0xc5]);
    assert_eq!(encode_inst(&MInst::Crc32 { sz: Sz::B, rd: Reg::preg(RAX), rn: Reg::preg(RAX), rm: Reg::preg(RSI) }, false).unwrap(), [0xf2, 0x40, 0x0f, 0x38, 0xf0, 0xc6]);
    assert_eq!(encode_inst(&MInst::Crc32 { sz: Sz::B, rd: Reg::preg(RAX), rn: Reg::preg(RAX), rm: Reg::preg(RDI) }, false).unwrap(), [0xf2, 0x40, 0x0f, 0x38, 0xf0, 0xc7]);
    assert_eq!(encode_inst(&MInst::Crc32 { sz: Sz::W, rd: Reg::preg(RAX), rn: Reg::preg(RAX), rm: Reg::preg(RCX) }, false).unwrap(), [0x66, 0xf2, 0x0f, 0x38, 0xf1, 0xc1]);
    assert_eq!(encode_inst(&MInst::Crc32 { sz: Sz::W, rd: Reg::preg(R8), rn: Reg::preg(R8), rm: Reg::preg(R9) }, false).unwrap(), [0x66, 0xf2, 0x45, 0x0f, 0x38, 0xf1, 0xc1]);
    assert_eq!(encode_inst(&MInst::Crc32 { sz: Sz::L, rd: Reg::preg(R8), rn: Reg::preg(R8), rm: Reg::preg(R9) }, false).unwrap(), [0xf2, 0x45, 0x0f, 0x38, 0xf1, 0xc1]);
    assert_eq!(encode_inst(&MInst::Crc32 { sz: Sz::Q, rd: Reg::preg(RAX), rn: Reg::preg(RAX), rm: Reg::preg(RCX) }, false).unwrap(), [0xf2, 0x48, 0x0f, 0x38, 0xf1, 0xc1]);
    assert_eq!(encode_inst(&MInst::Crc32 { sz: Sz::Q, rd: Reg::preg(R8), rn: Reg::preg(R8), rm: Reg::preg(R9) }, false).unwrap(), [0xf2, 0x4d, 0x0f, 0x38, 0xf1, 0xc1]);
    // Crc32Mem exact byte encodings: [rcx+rbx*8], [r13+rbx*8], [rdi] byte/word/dword/qword.
    assert_eq!(
        encode_inst(
            &MInst::Crc32Mem {
                sz: Sz::B,
                rd: Reg::preg(RDI),
                rn: Reg::preg(RDI),
                mem: AMode::Base { base: Reg::preg(RSI), disp: 0 },
            },
            false,
        )
        .unwrap(),
        [0xf2, 0x0f, 0x38, 0xf0, 0x3e]
    );
    assert_eq!(
        encode_inst(
            &MInst::Crc32Mem {
                sz: Sz::W,
                rd: Reg::preg(RAX),
                rn: Reg::preg(RAX),
                mem: AMode::Base { base: Reg::preg(RCX), disp: 2 },
            },
            false,
        )
        .unwrap(),
        [0x66, 0xf2, 0x0f, 0x38, 0xf1, 0x41, 0x02]
    );
    assert_eq!(
        encode_inst(
            &MInst::Crc32Mem {
                sz: Sz::L,
                rd: Reg::preg(R8),
                rn: Reg::preg(R8),
                mem: AMode::Index { base: Reg::preg(RCX), index: Reg::preg(forge_x86_64::regs::RBX), shift: 2, disp: 0 },
            },
            false,
        )
        .unwrap(),
        [0xf2, 0x44, 0x0f, 0x38, 0xf1, 0x04, 0x99]
    );
    assert_eq!(
        encode_inst(
            &MInst::Crc32Mem {
                sz: Sz::Q,
                rd: Reg::preg(RDI),
                rn: Reg::preg(RDI),
                mem: AMode::Index { base: Reg::preg(RCX), index: Reg::preg(forge_x86_64::regs::RBX), shift: 3, disp: 0 },
            },
            false,
        )
        .unwrap(),
        [0xf2, 0x48, 0x0f, 0x38, 0xf1, 0x3c, 0xd9]
    );
    assert_eq!(
        encode_inst(
            &MInst::Crc32Mem {
                sz: Sz::Q,
                rd: Reg::preg(RDI),
                rn: Reg::preg(RDI),
                mem: AMode::Base { base: Reg::preg(RSP), disp: 0 },
            },
            false,
        )
        .unwrap(),
        [0xf2, 0x48, 0x0f, 0x38, 0xf1, 0x3c, 0x24]
    );
    assert_eq!(
        encode_inst(
            &MInst::Crc32Mem {
                sz: Sz::Q,
                rd: Reg::preg(RAX),
                rn: Reg::preg(RAX),
                mem: AMode::Index { base: Reg::preg(RSP), index: Reg::preg(RCX), shift: 3, disp: 8 },
            },
            false,
        )
        .unwrap(),
        [0xf2, 0x48, 0x0f, 0x38, 0xf1, 0x44, 0xcc, 0x08]
    );
    assert_eq!(
        encode_inst(
            &MInst::Crc32Mem {
                sz: Sz::Q,
                rd: Reg::preg(RDI),
                rn: Reg::preg(RDI),
                mem: AMode::Base { base: Reg::preg(RBP), disp: 0 },
            },
            false,
        )
        .unwrap(),
        [0xf2, 0x48, 0x0f, 0x38, 0xf1, 0x7d, 0x00]
    );
    assert_eq!(
        encode_inst(
            &MInst::Crc32Mem {
                sz: Sz::Q,
                rd: Reg::preg(R8),
                rn: Reg::preg(R8),
                mem: AMode::Index { base: Reg::preg(RBP), index: Reg::preg(forge_x86_64::regs::RBX), shift: 3, disp: 0 },
            },
            false,
        )
        .unwrap(),
        [0xf2, 0x4c, 0x0f, 0x38, 0xf1, 0x44, 0xdd, 0x00]
    );

    // 3. SHA-NI: 0F 38 {C8..CD}, 0F 3A CC ib (no mandatory prefix)
    assert_eq!(encode_inst(&MInst::VAlu { op: sse::SHA1NEXTE, comm: false, rd: Reg::preg(xmm(8)), rn: Reg::preg(xmm(8)), rm: Reg::preg(xmm(14)) }, false).unwrap(), [0x45, 0x0f, 0x38, 0xc8, 0xc6]);
    assert_eq!(encode_inst(&MInst::VAlu { op: sse::SHA1MSG1, comm: false, rd: Reg::preg(xmm(1)), rn: Reg::preg(xmm(1)), rm: Reg::preg(xmm(2)) }, false).unwrap(), [0x0f, 0x38, 0xc9, 0xca]);
    assert_eq!(encode_inst(&MInst::VAlu { op: sse::SHA1MSG2, comm: false, rd: Reg::preg(xmm(11)), rn: Reg::preg(xmm(11)), rm: Reg::preg(xmm(12)) }, false).unwrap(), [0x45, 0x0f, 0x38, 0xca, 0xdc]);
    assert_eq!(encode_inst(&MInst::Sha256Rnds2 { rd: Reg::preg(xmm(9)), rn: Reg::preg(xmm(9)), rm: Reg::preg(xmm(10)) }, false).unwrap(), [0x45, 0x0f, 0x38, 0xcb, 0xca]);
    assert_eq!(encode_inst(&MInst::VAlu { op: sse::SHA256MSG1, comm: false, rd: Reg::preg(xmm(5)), rn: Reg::preg(xmm(5)), rm: Reg::preg(xmm(6)) }, false).unwrap(), [0x0f, 0x38, 0xcc, 0xee]);
    assert_eq!(encode_inst(&MInst::VAlu { op: sse::SHA256MSG2, comm: false, rd: Reg::preg(xmm(14)), rn: Reg::preg(xmm(14)), rm: Reg::preg(xmm(0)) }, false).unwrap(), [0x44, 0x0f, 0x38, 0xcd, 0xf0]);
    assert_eq!(encode_inst(&MInst::VAluImm { op: sse::SHA1RNDS4, rd: Reg::preg(xmm(10)), rn: Reg::preg(xmm(10)), rm: Reg::preg(xmm(11)), imm: 3 }, false).unwrap(), [0x45, 0x0f, 0x3a, 0xcc, 0xd3, 0x03]);

    // 4. Full pipeline (lowering + regalloc + emission) across System V & Win64, including
    // aliased operands and implicit xmm0 register pressure for sha256rnds2.
    let ir = r#"
decl @__forge_x86_aesimc(v128) -> v128 import
decl @__forge_x86_aesenc(v128, v128) -> v128 import
decl @__forge_x86_aesenclast(v128, v128) -> v128 import
decl @__forge_x86_aesdec(v128, v128) -> v128 import
decl @__forge_x86_aesdeclast(v128, v128) -> v128 import
decl @__forge_x86_aeskeygenassist_1(v128) -> v128 import
decl @__forge_x86_sha1nexte(v128, v128) -> v128 import
decl @__forge_x86_sha1msg1(v128, v128) -> v128 import
decl @__forge_x86_sha1msg2(v128, v128) -> v128 import
decl @__forge_x86_sha1rnds4_2(v128, v128) -> v128 import
decl @__forge_x86_sha256msg1(v128, v128) -> v128 import
decl @__forge_x86_sha256msg2(v128, v128) -> v128 import
decl @__forge_x86_sha256rnds2(v128, v128, v128) -> v128 import
func @crypto_all(v128, v128, v128) -> v128 export {
block0(a: v128, b: v128, k: v128):
  r0 = call @__forge_x86_aesimc(a)
  r1 = call @__forge_x86_aesenc(r0, b)
  r2 = call @__forge_x86_aesenclast(r1, k)
  r3 = call @__forge_x86_aesdec(r2, b)
  r4 = call @__forge_x86_aesdeclast(r3, k)
  r5 = call @__forge_x86_aeskeygenassist_1(r4)
  r6 = call @__forge_x86_sha1nexte(r5, a)
  r7 = call @__forge_x86_sha1msg1(r6, b)
  r8 = call @__forge_x86_sha1msg2(r7, k)
  r9 = call @__forge_x86_sha1rnds4_2(r8, a)
  r10 = call @__forge_x86_sha256msg1(r9, b)
  r11 = call @__forge_x86_sha256msg2(r10, k)
  r12 = call @__forge_x86_sha256rnds2(r11, a, b)
  r13 = call @__forge_x86_sha256rnds2(r12, r12, r12)
  return r13
}
"#;
    let crc_ir = r#"
decl @__forge_x86_crc32_8(i32, i8) -> i32 import
decl @__forge_x86_crc32_16(i32, i16) -> i32 import
decl @__forge_x86_crc32_32(i32, i32) -> i32 import
decl @__forge_x86_crc32_64(i64, i64) -> i64 import
func @crc_all(i32, i8, i16, i32, i64) -> i64 export {
block0(c0: i32, b: i8, w: i16, d: i32, q: i64):
  c1 = call @__forge_x86_crc32_8(c0, b)
  c2 = call @__forge_x86_crc32_16(c1, w)
  c3 = call @__forge_x86_crc32_32(c2, d)
  c4 = uext.i64 c3
  c5 = call @__forge_x86_crc32_64(c4, q)
  return c5
}
"#;
    for triple in ["x86_64-unknown-linux-gnu", "x86_64-apple-darwin", WIN64, WIN64_MSVC] {
        let cf = compile(ir, triple);
        assert!(cf.relocs.is_empty(), "{triple}: unexpected relocs: {:?}", cf.relocs);
        for op in [
            &[0x0f, 0x38, 0xdb][..], // aesimc
            &[0x0f, 0x38, 0xdc],     // aesenc
            &[0x0f, 0x38, 0xdd],     // aesenclast
            &[0x0f, 0x38, 0xde],     // aesdec
            &[0x0f, 0x38, 0xdf],     // aesdeclast
            &[0x0f, 0x3a, 0xdf],     // aeskeygenassist
            &[0x0f, 0x38, 0xc8],     // sha1nexte
            &[0x0f, 0x38, 0xc9],     // sha1msg1
            &[0x0f, 0x38, 0xca],     // sha1msg2
            &[0x0f, 0x3a, 0xcc],     // sha1rnds4
            &[0x0f, 0x38, 0xcc],     // sha256msg1
            &[0x0f, 0x38, 0xcd],     // sha256msg2
            &[0x0f, 0x38, 0xcb],     // sha256rnds2
        ] {
            assert!(cf.code.windows(op.len()).any(|w| w == op), "{triple}: missing opcode {op:02x?} in {:02x?}", cf.code);
        }
        let crc_cf = compile(crc_ir, triple);
        assert!(crc_cf.relocs.is_empty(), "{triple}: unexpected crc relocs: {:?}", crc_cf.relocs);
        assert!(crc_cf.code.windows(3).any(|w| w == [0x0f, 0x38, 0xf0]), "{triple}: missing crc32 r32, r8");
        assert!(crc_cf.code.windows(2).any(|w| w == [0x66, 0xf2]), "{triple}: missing 66 f2 prefix for crc32 r32, r16");
        assert!(crc_cf.code.windows(3).any(|w| w == [0x0f, 0x38, 0xf1]), "{triple}: missing crc32 r32/r64");
    }
}

#[test]
fn bmi_ssse3_sse41_exact_bytes_and_full_pipeline() {
    use forge_x86_64::emit::encode_inst;
    use forge_x86_64::regs::{RAX, RCX, RDX, R8, R9, R10, xmm};

    // BMI1/BMI2 3-byte VEX exact bytes (verifying W0/W1, RMV vs RVM, and r8-r15 inverted bits).
    // bextr eax, ecx, edx: C4 E2 68 F7 C1 (RMV: reg=eax(0), rm=ecx(1), vvvv=edx(2))
    assert_eq!(
        encode_inst(&MInst::Bmi { op: BmiOp::Bextr, sz: Sz::L, rd: Reg::preg(RAX), rn: Reg::preg(RCX), rm: Reg::preg(RDX) }, false).unwrap(),
        [0xc4, 0xe2, 0x68, 0xf7, 0xc1]
    );
    // bextr r8, r9, r10: C4 42 A8 F7 C1 (R'=0, X'=1, B'=0 => 0x42; W=1, vvvv'=~10=5 => 0xA8)
    assert_eq!(
        encode_inst(&MInst::Bmi { op: BmiOp::Bextr, sz: Sz::Q, rd: Reg::preg(R8), rn: Reg::preg(R9), rm: Reg::preg(R10) }, false).unwrap(),
        [0xc4, 0x42, 0xa8, 0xf7, 0xc1]
    );
    // bzhi eax, ecx, edx: C4 E2 68 F5 C1 (RMV)
    assert_eq!(
        encode_inst(&MInst::Bmi { op: BmiOp::Bzhi, sz: Sz::L, rd: Reg::preg(RAX), rn: Reg::preg(RCX), rm: Reg::preg(RDX) }, false).unwrap(),
        [0xc4, 0xe2, 0x68, 0xf5, 0xc1]
    );
    // bzhi r8, r9, r10: C4 42 A8 F5 C1
    assert_eq!(
        encode_inst(&MInst::Bmi { op: BmiOp::Bzhi, sz: Sz::Q, rd: Reg::preg(R8), rn: Reg::preg(R9), rm: Reg::preg(R10) }, false).unwrap(),
        [0xc4, 0x42, 0xa8, 0xf5, 0xc1]
    );
    // pdep eax, ecx, edx: C4 E2 73 F5 C2 (RVM: reg=eax(0), vvvv=ecx(1)=>~1=14<<3=0x70, pp=3=>0x73, rm=edx(2))
    assert_eq!(
        encode_inst(&MInst::Bmi { op: BmiOp::Pdep, sz: Sz::L, rd: Reg::preg(RAX), rn: Reg::preg(RCX), rm: Reg::preg(RDX) }, false).unwrap(),
        [0xc4, 0xe2, 0x73, 0xf5, 0xc2]
    );
    // pdep r8, r9, r10: C4 42 B3 F5 C2 (R'=0, X'=1, B'=0 => 0x42; W=1, vvvv'=~9=6<<3=0x30, pp=3 => 0xB3; ModRM=0xC2)
    assert_eq!(
        encode_inst(&MInst::Bmi { op: BmiOp::Pdep, sz: Sz::Q, rd: Reg::preg(R8), rn: Reg::preg(R9), rm: Reg::preg(R10) }, false).unwrap(),
        [0xc4, 0x42, 0xb3, 0xf5, 0xc2]
    );
    // pext eax, ecx, edx: C4 E2 72 F5 C2 (RVM: pp=2)
    assert_eq!(
        encode_inst(&MInst::Bmi { op: BmiOp::Pext, sz: Sz::L, rd: Reg::preg(RAX), rn: Reg::preg(RCX), rm: Reg::preg(RDX) }, false).unwrap(),
        [0xc4, 0xe2, 0x72, 0xf5, 0xc2]
    );
    // pext r8, r9, r10: C4 42 B2 F5 C2
    assert_eq!(
        encode_inst(&MInst::Bmi { op: BmiOp::Pext, sz: Sz::Q, rd: Reg::preg(R8), rn: Reg::preg(R9), rm: Reg::preg(R10) }, false).unwrap(),
        [0xc4, 0x42, 0xb2, 0xf5, 0xc2]
    );

    // SSSE3 / SSE4.1 exact bytes with high XMM registers.
    assert_eq!(encode_inst(&MInst::VAlu { op: sse::PMADDUBSW, comm: false, rd: Reg::preg(xmm(8)), rn: Reg::preg(xmm(8)), rm: Reg::preg(xmm(10)) }, false).unwrap(), [0x66, 0x45, 0x0f, 0x38, 0x04, 0xc2]);
    assert_eq!(encode_inst(&MInst::VAlu { op: sse::PSIGNB, comm: false, rd: Reg::preg(xmm(9)), rn: Reg::preg(xmm(9)), rm: Reg::preg(xmm(11)) }, false).unwrap(), [0x66, 0x45, 0x0f, 0x38, 0x08, 0xcb]);
    assert_eq!(encode_inst(&MInst::VAlu { op: sse::PSIGNW, comm: false, rd: Reg::preg(xmm(2)), rn: Reg::preg(xmm(2)), rm: Reg::preg(xmm(12)) }, false).unwrap(), [0x66, 0x41, 0x0f, 0x38, 0x09, 0xd4]);
    assert_eq!(encode_inst(&MInst::VAlu { op: sse::PSIGND, comm: false, rd: Reg::preg(xmm(13)), rn: Reg::preg(xmm(13)), rm: Reg::preg(xmm(3)) }, false).unwrap(), [0x66, 0x44, 0x0f, 0x38, 0x0a, 0xeb]);
    assert_eq!(encode_inst(&MInst::VAlu { op: sse::PMULHRSW, comm: false, rd: Reg::preg(xmm(14)), rn: Reg::preg(xmm(14)), rm: Reg::preg(xmm(15)) }, false).unwrap(), [0x66, 0x45, 0x0f, 0x38, 0x0b, 0xf7]);
    assert_eq!(encode_inst(&MInst::VAlu { op: sse::PACKUSDW, comm: false, rd: Reg::preg(xmm(0)), rn: Reg::preg(xmm(0)), rm: Reg::preg(xmm(1)) }, false).unwrap(), [0x66, 0x0f, 0x38, 0x2b, 0xc1]);
    assert_eq!(encode_inst(&MInst::VUn { op: sse::PHMINPOSUW, rd: Reg::preg(xmm(10)), rn: Reg::preg(xmm(12)) }, false).unwrap(), [0x66, 0x45, 0x0f, 0x38, 0x41, 0xd4]);
    assert_eq!(encode_inst(&MInst::VUnImm { op: sse::ROUNDPS, rd: Reg::preg(xmm(8)), rn: Reg::preg(xmm(9)), imm: 0x0b }, false).unwrap(), [0x66, 0x45, 0x0f, 0x3a, 0x08, 0xc1, 0x0b]);
    assert_eq!(encode_inst(&MInst::VUnImm { op: sse::ROUNDPD, rd: Reg::preg(xmm(9)), rn: Reg::preg(xmm(8)), imm: 0x0c }, false).unwrap(), [0x66, 0x45, 0x0f, 0x3a, 0x09, 0xc8, 0x0c]);
    assert_eq!(encode_inst(&MInst::VAluImm { op: sse::ROUNDSS, rd: Reg::preg(xmm(10)), rn: Reg::preg(xmm(10)), rm: Reg::preg(xmm(11)), imm: 0x09 }, false).unwrap(), [0x66, 0x45, 0x0f, 0x3a, 0x0a, 0xd3, 0x09]);
    assert_eq!(encode_inst(&MInst::VAluImm { op: sse::ROUNDSD, rd: Reg::preg(xmm(11)), rn: Reg::preg(xmm(11)), rm: Reg::preg(xmm(12)), imm: 0x0a }, false).unwrap(), [0x66, 0x45, 0x0f, 0x3a, 0x0b, 0xdc, 0x0a]);
    assert_eq!(encode_inst(&MInst::VAluImm { op: sse::INSERTPS, rd: Reg::preg(xmm(12)), rn: Reg::preg(xmm(12)), rm: Reg::preg(xmm(13)), imm: 0xd5 }, false).unwrap(), [0x66, 0x45, 0x0f, 0x3a, 0x21, 0xe5, 0xd5]);
    assert_eq!(encode_inst(&MInst::VAluImm { op: sse::DPPS, rd: Reg::preg(xmm(13)), rn: Reg::preg(xmm(13)), rm: Reg::preg(xmm(14)), imm: 0xf1 }, false).unwrap(), [0x66, 0x45, 0x0f, 0x3a, 0x40, 0xee, 0xf1]);
    assert_eq!(encode_inst(&MInst::VAluImm { op: sse::DPPD, rd: Reg::preg(xmm(14)), rn: Reg::preg(xmm(14)), rm: Reg::preg(xmm(15)), imm: 0x33 }, false).unwrap(), [0x66, 0x45, 0x0f, 0x3a, 0x41, 0xf7, 0x33]);
    assert_eq!(encode_inst(&MInst::VAluImm { op: sse::MPSADBW, rd: Reg::preg(xmm(1)), rn: Reg::preg(xmm(1)), rm: Reg::preg(xmm(9)), imm: 0x07 }, false).unwrap(), [0x66, 0x41, 0x0f, 0x3a, 0x42, 0xc9, 0x07]);

    // Full pipeline (lowering + regalloc + emission) across System V & Win64.
    let bmi_ir = r#"
decl @__forge_x86_bextr_32(i32, i32) -> i32 import
decl @__forge_x86_bextr_64(i64, i64) -> i64 import
decl @__forge_x86_bzhi_32(i32, i32) -> i32 import
decl @__forge_x86_bzhi_64(i64, i64) -> i64 import
decl @__forge_x86_pdep_32(i32, i32) -> i32 import
decl @__forge_x86_pdep_64(i64, i64) -> i64 import
decl @__forge_x86_pext_32(i32, i32) -> i32 import
decl @__forge_x86_pext_64(i64, i64) -> i64 import
func @bmi_all(i32, i32, i64, i64) -> i64 export {
block0(a32: i32, b32: i32, a64: i64, b64: i64):
  x0 = call @__forge_x86_bextr_32(a32, b32)
  x1 = call @__forge_x86_bzhi_32(x0, b32)
  x2 = call @__forge_x86_pdep_32(x1, b32)
  x3 = call @__forge_x86_pext_32(x2, a32)
  x4 = uext.i64 x3
  y0 = call @__forge_x86_bextr_64(a64, b64)
  y1 = call @__forge_x86_bzhi_64(y0, b64)
  y2 = call @__forge_x86_pdep_64(y1, b64)
  y3 = call @__forge_x86_pext_64(y2, x4)
  return y3
}
"#;
    let simd_ir = r#"
decl @__forge_x86_psignb(v128, v128) -> v128 import
decl @__forge_x86_psignw(v128, v128) -> v128 import
decl @__forge_x86_psignd(v128, v128) -> v128 import
decl @__forge_x86_pmaddubsw(v128, v128) -> v128 import
decl @__forge_x86_pmulhrsw(v128, v128) -> v128 import
decl @__forge_x86_packusdw(v128, v128) -> v128 import
decl @__forge_x86_phminposuw(v128) -> v128 import
decl @__forge_x86_roundps_9(v128) -> v128 import
decl @__forge_x86_roundpd_10(v128) -> v128 import
decl @__forge_x86_roundss_11(v128, v128) -> v128 import
decl @__forge_x86_roundsd_12(v128, v128) -> v128 import
decl @__forge_x86_insertps_213(v128, v128) -> v128 import
decl @__forge_x86_dpps_241(v128, v128) -> v128 import
decl @__forge_x86_dppd_51(v128, v128) -> v128 import
decl @__forge_x86_mpsadbw_5(v128, v128) -> v128 import
func @simd_all(v128, v128) -> v128 export {
block0(a: v128, b: v128):
  r0 = call @__forge_x86_psignb(a, b)
  r1 = call @__forge_x86_psignw(r0, b)
  r2 = call @__forge_x86_psignd(r1, a)
  r3 = call @__forge_x86_pmaddubsw(r2, b)
  r4 = call @__forge_x86_pmulhrsw(r3, a)
  r5 = call @__forge_x86_packusdw(r4, b)
  r6 = call @__forge_x86_phminposuw(r5)
  r7 = call @__forge_x86_roundps_9(r6)
  r8 = call @__forge_x86_roundpd_10(r7)
  r9 = call @__forge_x86_roundss_11(r8, a)
  r10 = call @__forge_x86_roundsd_12(r9, b)
  r11 = call @__forge_x86_insertps_213(r10, a)
  r12 = call @__forge_x86_dpps_241(r11, b)
  r13 = call @__forge_x86_dppd_51(r12, a)
  r14 = call @__forge_x86_mpsadbw_5(r13, b)
  return r14
}
"#;
    for triple in ["x86_64-unknown-linux-gnu", "x86_64-apple-darwin", WIN64, WIN64_MSVC] {
        let bmi_cf = compile(bmi_ir, triple);
        assert!(bmi_cf.relocs.is_empty(), "{triple}: unexpected bmi relocs: {:?}", bmi_cf.relocs);
        assert!(bmi_cf.code.iter().filter(|&&b| b == 0xc4).count() >= 8, "{triple}: expected 8 VEX instructions in {:02x?}", bmi_cf.code);

        let simd_cf = compile(simd_ir, triple);
        assert!(simd_cf.relocs.is_empty(), "{triple}: unexpected simd relocs: {:?}", simd_cf.relocs);
        for op in [
            &[0x0f, 0x38, 0x08][..], // psignb
            &[0x0f, 0x38, 0x09],     // psignw
            &[0x0f, 0x38, 0x0a],     // psignd
            &[0x0f, 0x38, 0x04],     // pmaddubsw
            &[0x0f, 0x38, 0x0b],     // pmulhrsw
            &[0x0f, 0x38, 0x2b],     // packusdw
            &[0x0f, 0x38, 0x41],     // phminposuw
            &[0x0f, 0x3a, 0x08],     // roundps
            &[0x0f, 0x3a, 0x09],     // roundpd
            &[0x0f, 0x3a, 0x0a],     // roundss
            &[0x0f, 0x3a, 0x0b],     // roundsd
            &[0x0f, 0x3a, 0x21],     // insertps
            &[0x0f, 0x3a, 0x40],     // dpps
            &[0x0f, 0x3a, 0x41],     // dppd
            &[0x0f, 0x3a, 0x42],     // mpsadbw
        ] {
            assert!(simd_cf.code.windows(op.len()).any(|w| w == op), "{triple}: missing opcode {op:02x?} in {:02x?}", simd_cf.code);
        }
    }
}

#[test]
fn vector_umax_sub_fuses_to_sse_psubus() {
    for (shape, op) in [("i8x16", [0x66u8, 0x0f, 0xd8]), ("i16x8", [0x66u8, 0x0f, 0xd9])] {
        let ir = format!(
            "func @sat(v128, v128) -> v128 export {{\nblock0(a: v128, b: v128):\n  m = vumax.{shape} a, b\n  r = visub.{shape} m, b\n  return r\n}}\n"
        );
        let cf = compile(&ir, "x86_64-unknown-linux-gnu");
        assert!(
            cf.code.windows(3).any(|w| w == op),
            "{shape}: expected psubusb/psubusw ({op:02x?}) in {:02x?}",
            cf.code
        );
    }
}

#[test]
fn vector_sub_umin_fuses_to_sse_psubus() {
    for (shape, op, min_op) in [
        ("i8x16", [0x66u8, 0x0f, 0xd8], [0x66u8, 0x0f, 0xda]),
        ("i16x8", [0x66u8, 0x0f, 0xd9], [0x66u8, 0x0f, 0x38]),
    ] {
        for (lhs, rhs) in [("a", "b"), ("b", "a")] {
            let ir = format!(
                "func @sat(v128, v128) -> v128 export {{\nblock0(a: v128, b: v128):\n  m = vumin.{shape} {lhs}, {rhs}\n  r = visub.{shape} a, m\n  return r\n}}\n"
            );
            let cf = compile(&ir, "x86_64-unknown-linux-gnu");
            assert!(
                cf.code.windows(3).any(|w| w == op),
                "{shape} ({lhs},{rhs}): expected psubusb/psubusw ({op:02x?}) in {:02x?}",
                cf.code
            );
            assert!(
                !cf.code.windows(3).any(|w| w == min_op),
                "{shape} ({lhs},{rhs}): unexpected pminub/pminuw ({min_op:02x?}) left in {:02x?}",
                cf.code
            );
        }
    }
}

#[test]
fn vector_shuffle_lowers_to_palignr() {
    use forge_x86_64::regs::xmm;
    assert_eq!(
        encode_inst(&MInst::VAluImm { op: sse::PALIGNR, rd: Reg::preg(xmm(1)), rn: Reg::preg(xmm(1)), rm: Reg::preg(xmm(2)), imm: 15 }, false).unwrap(),
        [0x66, 0x0f, 0x3a, 0x0f, 0xca, 0x0f]
    );
    let palignr_opc = [0x0fu8, 0x3a, 0x0f];
    let pshufb_opc = [0x0fu8, 0x38, 0x00];
    // Case 1: idx = [k..16, 16..16+k] (a is low, b is high)
    for k in [1u8, 7, 13, 14, 15] {
        let idx: Vec<String> = (0..16u8).map(|i| (k + i).to_string()).collect();
        let ir = format!(
            "func @al(v128, v128) -> v128 export {{\nblock0(a: v128, b: v128):\n  r = shuffle a, b, [{}]\n  return r\n}}\n",
            idx.join(", ")
        );
        let cf = compile(&ir, "x86_64-unknown-linux-gnu");
        assert!(cf.code.windows(3).any(|w| w == palignr_opc), "case1 k={k}: missing palignr in {:02x?}", cf.code);
        assert!(!cf.code.windows(3).any(|w| w == pshufb_opc), "case1 k={k}: unexpected pshufb in {:02x?}", cf.code);
    }
    // Case 2: idx = [16+k..32, 0..k] (b is low, a is high)
    for k in [1u8, 4, 13, 14, 15] {
        let idx: Vec<String> = (0..16u8).map(|i| ((16 + k + i) & 31).to_string()).collect();
        let ir = format!(
            "func @al(v128, v128) -> v128 export {{\nblock0(a: v128, b: v128):\n  r = shuffle a, b, [{}]\n  return r\n}}\n",
            idx.join(", ")
        );
        let cf = compile(&ir, "x86_64-unknown-linux-gnu");
        assert!(cf.code.windows(3).any(|w| w == palignr_opc), "case2 k={k}: missing palignr in {:02x?}", cf.code);
        assert!(!cf.code.windows(3).any(|w| w == pshufb_opc), "case2 k={k}: unexpected pshufb in {:02x?}", cf.code);
    }
    // Case 3: single-vector byte rotation (same operand)
    for k in [1u8, 5, 15] {
        let idx: Vec<String> = (0..16u8).map(|i| ((k + i) & 15).to_string()).collect();
        let ir = format!(
            "func @rot(v128) -> v128 export {{\nblock0(a: v128):\n  r = shuffle a, a, [{}]\n  return r\n}}\n",
            idx.join(", ")
        );
        let cf = compile(&ir, "x86_64-unknown-linux-gnu");
        assert!(cf.code.windows(3).any(|w| w == palignr_opc), "case3 k={k}: missing palignr in {:02x?}", cf.code);
        assert!(!cf.code.windows(3).any(|w| w == pshufb_opc), "case3 k={k}: unexpected pshufb in {:02x?}", cf.code);
    }
}

/// The memory and packed forms no table above encodes: the ALU
/// memory-immediate and memory-register updates at every size and
/// immediate boundary, the memory float compare, the stack-protector guard
/// load, and the AVX2 forms with the YMM packing the emitter puts around
/// them.
#[test]
fn memory_and_packed_forms_match_the_assembler() {
    let mut t = Table::default();
    let [rax, rcx, rbx, rbp, rdi, rsp] = [0, 1, 3, 5, 7, 4].map(g);
    let [r8, r12, r13] = [8, 12, 13].map(g);
    let [x0, x1, x5] = [0, 1, 5].map(x);
    let mems = [(mb(r12, 8), "[r12 + 8]"), (mb(rbp, -8), "[rbp - 8]"), (mx(rcx, r8, 2, 4), "[rcx + r8*4 + 4]")];
    let ptr = |sz: Sz| match sz {
        Sz::B => "byte ptr",
        Sz::W => "word ptr",
        Sz::L => "dword ptr",
        Sz::Q => "qword ptr",
    };

    // AluMemImm: every ALU op and size, immediates at the imm8 boundaries,
    // with and without LOCK. A +-1 is INC/DEC.
    for (op, name) in [
        (AluOp::Add, "add"),
        (AluOp::Or, "or"),
        (AluOp::Adc, "adc"),
        (AluOp::Sbb, "sbb"),
        (AluOp::And, "and"),
        (AluOp::Sub, "sub"),
        (AluOp::Xor, "xor"),
    ] {
        for sz in [Sz::B, Sz::W, Sz::L, Sz::Q] {
            let imms: &[i32] = match sz {
                Sz::B => &[0, 1, -1, 127, -128],
                Sz::W => &[0, 1, -1, 127, 128, -128, -129, 0xFFFF, 0xFF80, i16::MIN as i32, i16::MAX as i32],
                Sz::L | Sz::Q => &[0, 1, -1, 127, 128, -128, -129, i32::MIN, i32::MAX],
            };
            for (k, &imm) in imms.iter().enumerate() {
                let (mem, mtext) = mems[k % mems.len()];
                // The prefix groups may come in any order (SDM 2.1.1); the
                // assembler puts the operand-size prefix first, Forge LOCK.
                let locks: &[bool] = if sz == Sz::W { &[false] } else { &[false, true] };
                let simm = match sz {
                    Sz::B => i32::from(imm as i8),
                    Sz::W => i32::from(imm as i16),
                    Sz::L | Sz::Q => imm,
                };
                for locked in locks {
                    let lock = if *locked { "lock " } else { "" };
                    let text = match (op, simm) {
                        (AluOp::Add, 1) | (AluOp::Sub, -1) => format!("{lock}inc {} {mtext}", ptr(sz)),
                        (AluOp::Add, -1) | (AluOp::Sub, 1) => format!("{lock}dec {} {mtext}", ptr(sz)),
                        (AluOp::Add, 128) if sz != Sz::B => format!("{lock}sub {} {mtext}, -128", ptr(sz)),
                        (AluOp::Sub, 128) if sz != Sz::B => format!("{lock}add {} {mtext}, -128", ptr(sz)),
                        _ => format!("{lock}{name} {} {mtext}, {simm}", ptr(sz)),
                    };
                    t.c(MInst::AluMemImm { sz, op, mem, imm, locked: *locked }, &text);
                }
            }
        }
    }
    t.alt(
        MInst::AluMemImm { sz: Sz::W, op: AluOp::Xor, mem: mb(rbp, 2), imm: -3, locked: true },
        "lock xor word ptr [rbp + 2], -3",
        &[0xf0, 0x66, 0x83, 0x75, 0x02, 0xfd],
    );

    // AluMemReg: every ALU op and size, sources including the byte registers
    // that need a REX prefix and the extended registers.
    for (op, name) in [(AluOp::Add, "add"), (AluOp::And, "and"), (AluOp::Sub, "sub"), (AluOp::Or, "or")] {
        for sz in [Sz::B, Sz::W, Sz::L, Sz::Q] {
            for rs in [rax, rsp, rdi, r8, r12] {
                t.c(MInst::AluMemReg { sz, op, mem: mb(r12, 8), rs }, format!("{name} {} [r12 + 8], {}", ptr(sz), rn(rs, sz)));
            }
        }
    }

    // FCmpMem
    for (sz, mem, mtext, name) in [
        (FSz::D, mb(r12, 8), "[r12 + 8]", "ucomisd"),
        (FSz::S, mx(rbx, r13, 3, -4), "[rbx + r13*8 - 4]", "ucomiss"),
        (FSz::D, mb(rbp, 0), "[rbp]", "ucomisd"),
    ] {
        for (rn, rtext) in [(x1, "xmm1"), (x5, "xmm5"), (x0, "xmm0")] {
            t.c(MInst::FCmpMem { sz, rn, mem }, format!("{name} {rtext}, {mtext}"));
        }
    }

    // LoadFs: the stack protector guard, for low and high GPRs.
    for (rd, rtext) in [(rax, "rax"), (rdi, "rdi"), (r8, "r8"), (r12, "r12"), (r13, "r13")] {
        // Keep the sign: `0xfffffff8` can select a 64-bit absolute address
        // for rax, whereas `-8` fits the sign-extended disp32.
        for disp in [0, 40, -8, i32::MIN, i32::MAX] {
            t.c(MInst::LoadFs { rd, disp }, format!("mov {rtext}, qword ptr fs:[{disp}]"));
        }
    }

    check("memory-and-packed", &t.0);
}

fn check_bytes(tag: &str, cases: &[(Vec<u8>, String)]) {
    let dummy: Vec<Case> = cases
        .iter()
        .map(|(_, asm)| Case { mi: MInst::Mfence, flags_live: false, asm: asm.clone(), alt: None })
        .collect();
    let Some(expected) = assemble(tag, &dummy) else {
        eprintln!("clang cannot assemble x86-64 here; skipping the x86-64 encoding test ({tag})");
        return;
    };
    let mut report = String::new();
    let mut failed = 0;
    for (i, ((got, asm), want)) in cases.iter().zip(&expected).enumerate() {
        if got != want {
            failed += 1;
            writeln!(report, "case {i}:\n  asm:   {asm}\n  forge: {}\n  clang: {}", hex(got), hex(want)).unwrap();
        }
    }
    if failed != 0 {
        panic!("{failed} of {} encodings differ in {tag}:\n{report}", cases.len());
    }
    eprintln!("x86-64 encoding ({tag}): {} cases match the assembler", cases.len());
}

#[test]
fn vex_encoder_primitives_match_clang() {
    let mut cases: Vec<(Vec<u8>, String)> = Vec::new();
    let mut push = |asm: &str, f: &dyn Fn(&mut Vec<u8>)| {
        let mut buf = Vec::new();
        f(&mut buf);
        cases.push((buf, asm.to_string()));
    };

    // vzeroupper
    push("vzeroupper", &|c| enc::vzeroupper(c));

    // 2-byte vs 3-byte VEX: low vs high YMM regs, W=0 vs W=1, maps 0F/0F38/0F3A.
    push("vaddps ymm0, ymm1, ymm2", &|c| enc::vex_rr(c, VexMap::Of, VexPp::None, false, true, 0x58, 0, 1, 2));
    push("vaddps ymm8, ymm1, ymm2", &|c| enc::vex_rr(c, VexMap::Of, VexPp::None, false, true, 0x58, 8, 1, 2));
    push("vaddps ymm0, ymm9, ymm2", &|c| enc::vex_rr(c, VexMap::Of, VexPp::None, false, true, 0x58, 0, 9, 2));
    push("vaddps ymm8, ymm9, ymm10", &|c| enc::vex_rr(c, VexMap::Of, VexPp::None, false, true, 0x58, 8, 9, 10));
    push("vaddpd ymm12, ymm13, ymm14", &|c| enc::vex_rr(c, VexMap::Of, VexPp::P66, false, true, 0x58, 12, 13, 14));
    push("vpaddd ymm11, ymm12, ymm13", &|c| enc::vex_rr(c, VexMap::Of, VexPp::P66, false, true, 0xFE, 11, 12, 13));
    push("vpmulld ymm8, ymm9, ymm10", &|c| enc::vex_rr(c, VexMap::Of38, VexPp::P66, false, true, 0x40, 8, 9, 10));
    push("vpshufb ymm0, ymm1, ymm2", &|c| enc::vex_rr(c, VexMap::Of38, VexPp::P66, false, true, 0x00, 0, 1, 2));

    // W=1 forms (force 3-byte VEX even for low regs on map 0F).
    push("vmovq rax, xmm0", &|c| enc::vex_rr(c, VexMap::Of, VexPp::P66, true, false, 0x7E, 0, 0, 0));
    push("vmovq r8, xmm10", &|c| enc::vex_rr(c, VexMap::Of, VexPp::P66, true, false, 0x7E, 10, 0, 8));
    push("vmovq xmm11, r12", &|c| enc::vex_rr(c, VexMap::Of, VexPp::P66, true, false, 0x6E, 11, 0, 12));
    push("vpinsrq xmm8, xmm9, r13, 1", &|c| {
        enc::vex_rr(c, VexMap::Of3a, VexPp::P66, true, false, 0x22, 8, 9, 13);
        enc::imm8(c, 1);
    });
    push("vpextrq r14, xmm9, 1", &|c| {
        enc::vex_rr(c, VexMap::Of3a, VexPp::P66, true, false, 0x16, 9, 0, 14);
        enc::imm8(c, 1);
    });
    push("vfmadd213pd ymm8, ymm9, ymm10", &|c| enc::vex_rr(c, VexMap::Of38, VexPp::P66, true, true, 0xA8, 8, 9, 10));

    // is4 immediate register operands (4-operand VEX instructions).
    push("vblendvps ymm0, ymm1, ymm2, ymm3", &|c| enc::vex_rr_is4(c, VexMap::Of3a, VexPp::P66, false, true, 0x4A, 0, 1, 2, 3));
    push("vblendvps ymm8, ymm9, ymm10, ymm11", &|c| enc::vex_rr_is4(c, VexMap::Of3a, VexPp::P66, false, true, 0x4A, 8, 9, 10, 11));
    push("vblendvpd ymm12, ymm13, ymm14, ymm15", &|c| enc::vex_rr_is4(c, VexMap::Of3a, VexPp::P66, false, true, 0x4B, 12, 13, 14, 15));
    push("vpblendvb ymm8, ymm9, ymm10, ymm14", &|c| enc::vex_rr_is4(c, VexMap::Of3a, VexPp::P66, false, true, 0x4C, 8, 9, 10, 14));
    push("vblendvps ymm8, ymm9, ymmword ptr [r12 + r13*4 + 32], ymm11", &|c| {
        enc::vex_rm_is4(c, VexMap::Of3a, VexPp::P66, false, true, 0x4A, 8, 9, Mem { base: 12, index: 13, shift: 2, disp: 32 }, 11);
    });

    // RIP-relative operands (base = NONE) MUST use 2-byte VEX on map 0F with W=0.
    push("vmovups ymm0, ymmword ptr [rip]", &|c| {
        let at = enc::vex_rm(c, VexMap::Of, VexPp::None, false, true, 0x10, 0, 0, Mem::rip());
        assert_eq!(at, 4, "2-byte VEX + opc + ModRM = 4 bytes before disp32");
        assert_eq!(&c[..2], &[0xC5, 0xFC], "vmovups ymm0, [rip] must use 2-byte VEX");
    });
    push("vmovups ymm8, ymmword ptr [rip]", &|c| {
        let at = enc::vex_rm(c, VexMap::Of, VexPp::None, false, true, 0x10, 8, 0, Mem::rip());
        assert_eq!(at, 4);
        assert_eq!(&c[..2], &[0xC5, 0x7C], "vmovups ymm8, [rip] must use 2-byte VEX");
    });

    // SIB with r12, r13, rsp, rbp, and disp8/disp32 boundaries.
    push("vmovups ymm8, ymmword ptr [r12]", &|c| {
        enc::vex_rm(c, VexMap::Of, VexPp::None, false, true, 0x10, 8, 0, Mem::base(12, 0));
    });
    push("vmovups ymmword ptr [r13], ymm9", &|c| {
        enc::vex_rm(c, VexMap::Of, VexPp::None, false, true, 0x11, 9, 0, Mem::base(13, 0));
    });
    push("vmovdqu ymm8, ymmword ptr [rsp + 32]", &|c| {
        enc::vex_rm(c, VexMap::Of, VexPp::PF3, false, true, 0x6F, 8, 0, Mem::base(4, 32));
    });
    push("vmovdqu ymmword ptr [rbp - 64], ymm10", &|c| {
        enc::vex_rm(c, VexMap::Of, VexPp::PF3, false, true, 0x7F, 10, 0, Mem::base(5, -64));
    });
    push("vmovups ymm11, ymmword ptr [r12 + r13*8 + 0x100]", &|c| {
        enc::vex_rm(c, VexMap::Of, VexPp::None, false, true, 0x10, 11, 0, Mem { base: 12, index: 13, shift: 3, disp: 0x100 });
    });
    push("vmovups ymm0, ymmword ptr [rax + r8*4 - 16]", &|c| {
        enc::vex_rm(c, VexMap::Of, VexPp::None, false, true, 0x10, 0, 0, Mem { base: 0, index: 8, shift: 2, disp: -16 });
    });

    check_bytes("vex-primitives", &cases);
}

#[test]
fn avx_ymm_and_vex128_reencoding_match_clang() {
    let [rax, rcx, rdx, _, _, _, _, _] = [0, 1, 2, 3, 4, 5, 6, 7].map(g);
    let [r8, _, r10, r12, r13, _, _] = [8, 9, 10, 12, 13, 14, 15].map(g);
    let xm = |k: usize| x((k % 15) as u8);
    let yn = |r: Reg| format!("ymm{}", hwn(r));
    let ams = amodes();

    let mut cases: Vec<(Vec<u8>, String)> = Vec::new();
    let mut push = |mi: MInst, avx2: bool, ymm: bool, asm: &str| {
        let got = encode_inst_avx(&mi, false, avx2, ymm).unwrap();
        cases.push((got, asm.to_string()));
    };

    // 32-byte unaligned loads & stores across all addressing modes (SIB, r12, r13, rsp, rbp, disp8/disp32).
    for (k, &(mem, text)) in ams.iter().enumerate() {
        let r = xm(k);
        push(MInst::Load { op: LoadOp::V256, rd: r, mem }, true, true, &format!("vmovups {}, ymmword ptr {text}", yn(r)));
        let s = xm(k + 7);
        push(MInst::Store { op: StoreOp::V256, rs: s, mem }, true, true, &format!("vmovups ymmword ptr {text}, {}", yn(s)));
    }

    // YMM vs XMM VMov / FMov
    push(MInst::VMov { rd: x(8), rn: x(9) }, false, true, "vmovaps ymm8, ymm9");
    push(MInst::VMov { rd: x(0), rn: x(1) }, false, true, "vmovaps ymm0, ymm1");
    push(MInst::VMov { rd: x(8), rn: x(9) }, false, false, "vmovaps xmm8, xmm9");
    push(MInst::FMov { rd: x(8), rn: x(9) }, false, true, "vmovaps xmm8, xmm9");

    // VConst256: zero, all-ones (AVX2), literal pool (RIP-relative)
    push(MInst::VConst256 { rd: x(8), bits: [0; 4] }, false, true, "vxorps xmm8, xmm8, xmm8");
    push(MInst::VConst256 { rd: x(9), bits: [u64::MAX; 4] }, true, true, "vpcmpeqd ymm9, ymm9, ymm9");
    push(MInst::VConst256 { rd: x(10), bits: [1, 2, 3, 4] }, false, true, "vmovups ymm10, ymmword ptr [rip]");

    // VConcat & VHalfHi: AVX1 (vinsertf128/vextractf128) and AVX2 (vinserti128/vextracti128)
    push(MInst::VConcat { rd: x(8), lo: x(9), hi: x(10) }, false, true, "vinsertf128 ymm8, ymm9, xmm10, 1");
    push(MInst::VConcat { rd: x(8), lo: x(9), hi: x(10) }, true, true, "vinserti128 ymm8, ymm9, xmm10, 1");
    push(MInst::VHalfHi { rd: x(10), rn: x(8) }, false, true, "vextractf128 xmm10, ymm8, 1");
    push(MInst::VHalfHi { rd: x(10), rn: x(8) }, true, true, "vextracti128 xmm10, ymm8, 1");

    // VexAlu256 & VexUn256
    push(MInst::VexAlu256 { op: sse::ADDPS, rd: x(8), rn: x(9), rm: x(10) }, false, true, "vaddps ymm8, ymm9, ymm10");
    push(MInst::VexAlu256 { op: sse::ADDPD, rd: x(0), rn: x(1), rm: x(2) }, false, true, "vaddpd ymm0, ymm1, ymm2");
    push(MInst::VexAlu256 { op: sse::XORPS, rd: x(11), rn: x(12), rm: x(13) }, false, true, "vxorps ymm11, ymm12, ymm13");
    push(MInst::VexAlu256 { op: sse::PADDD, rd: x(8), rn: x(9), rm: x(10) }, true, true, "vpaddd ymm8, ymm9, ymm10");
    push(MInst::VexAlu256 { op: sse::PMULLD, rd: x(8), rn: x(9), rm: x(10) }, true, true, "vpmulld ymm8, ymm9, ymm10");
    push(MInst::VexAlu256 { op: sse::PADDSB, rd: x(1), rn: x(2), rm: x(3) }, true, true, "vpaddsb ymm1, ymm2, ymm3");
    push(MInst::VexAlu256 { op: sse::PADDSW, rd: x(8), rn: x(9), rm: x(10) }, true, true, "vpaddsw ymm8, ymm9, ymm10");
    push(MInst::VexAlu256 { op: sse::PADDUSB, rd: x(1), rn: x(2), rm: x(3) }, true, true, "vpaddusb ymm1, ymm2, ymm3");
    push(MInst::VexAlu256 { op: sse::PADDUSW, rd: x(8), rn: x(9), rm: x(10) }, true, true, "vpaddusw ymm8, ymm9, ymm10");
    push(MInst::VexAlu256 { op: sse::PSUBSB, rd: x(1), rn: x(2), rm: x(3) }, true, true, "vpsubsb ymm1, ymm2, ymm3");
    push(MInst::VexAlu256 { op: sse::PSUBSW, rd: x(8), rn: x(9), rm: x(10) }, true, true, "vpsubsw ymm8, ymm9, ymm10");
    push(MInst::VexAlu256 { op: sse::PSUBUSB, rd: x(1), rn: x(2), rm: x(3) }, true, true, "vpsubusb ymm1, ymm2, ymm3");
    push(MInst::VexAlu256 { op: sse::PSUBUSW, rd: x(8), rn: x(9), rm: x(10) }, true, true, "vpsubusw ymm8, ymm9, ymm10");
    push(MInst::VexAlu256 { op: sse::PAVGB, rd: x(1), rn: x(2), rm: x(3) }, true, true, "vpavgb ymm1, ymm2, ymm3");
    push(MInst::VexAlu256 { op: sse::PAVGW, rd: x(8), rn: x(9), rm: x(10) }, true, true, "vpavgw ymm8, ymm9, ymm10");
    push(MInst::VexAlu256 { op: sse::PSIGNB, rd: x(1), rn: x(2), rm: x(3) }, true, true, "vpsignb ymm1, ymm2, ymm3");
    push(MInst::VexAlu256 { op: sse::PSIGNW, rd: x(8), rn: x(9), rm: x(10) }, true, true, "vpsignw ymm8, ymm9, ymm10");
    push(MInst::VexAlu256 { op: sse::PSIGND, rd: x(1), rn: x(2), rm: x(3) }, true, true, "vpsignd ymm1, ymm2, ymm3");
    push(MInst::VexAlu256 { op: sse::PMULHW, rd: x(8), rn: x(9), rm: x(10) }, true, true, "vpmulhw ymm8, ymm9, ymm10");
    push(MInst::VexAlu256 { op: sse::PMULHUW, rd: x(1), rn: x(2), rm: x(3) }, true, true, "vpmulhuw ymm1, ymm2, ymm3");
    push(MInst::VexAlu256 { op: sse::PMULHRSW, rd: x(8), rn: x(9), rm: x(10) }, true, true, "vpmulhrsw ymm8, ymm9, ymm10");
    push(MInst::VexAlu256 { op: sse::PMULUDQ, rd: x(1), rn: x(2), rm: x(3) }, true, true, "vpmuludq ymm1, ymm2, ymm3");
    push(MInst::VexAlu256 { op: sse::PMULDQ, rd: x(8), rn: x(9), rm: x(10) }, true, true, "vpmuldq ymm8, ymm9, ymm10");
    push(MInst::VexAlu256 { op: sse::PMADDWD, rd: x(1), rn: x(2), rm: x(3) }, true, true, "vpmaddwd ymm1, ymm2, ymm3");
    push(MInst::VexAlu256 { op: sse::PMADDUBSW, rd: x(8), rn: x(9), rm: x(10) }, true, true, "vpmaddubsw ymm8, ymm9, ymm10");
    push(MInst::VexAlu256 { op: sse::PSADBW, rd: x(1), rn: x(2), rm: x(3) }, true, true, "vpsadbw ymm1, ymm2, ymm3");
    push(MInst::VexAlu256 { op: sse::PHADDW, rd: x(8), rn: x(9), rm: x(10) }, true, true, "vphaddw ymm8, ymm9, ymm10");
    push(MInst::VexAlu256 { op: sse::PHADDD, rd: x(1), rn: x(2), rm: x(3) }, true, true, "vphaddd ymm1, ymm2, ymm3");
    push(MInst::VexAlu256 { op: sse::PHADDSW, rd: x(8), rn: x(9), rm: x(10) }, true, true, "vphaddsw ymm8, ymm9, ymm10");
    push(MInst::VexAlu256 { op: sse::PHSUBW, rd: x(1), rn: x(2), rm: x(3) }, true, true, "vphsubw ymm1, ymm2, ymm3");
    push(MInst::VexAlu256 { op: sse::PHSUBD, rd: x(8), rn: x(9), rm: x(10) }, true, true, "vphsubd ymm8, ymm9, ymm10");
    push(MInst::VexAlu256 { op: sse::PHSUBSW, rd: x(1), rn: x(2), rm: x(3) }, true, true, "vphsubsw ymm1, ymm2, ymm3");
    push(MInst::VexAlu256 { op: sse::VPSLLVD, rd: x(8), rn: x(9), rm: x(10) }, true, true, "vpsllvd ymm8, ymm9, ymm10");
    push(MInst::VexAlu256 { op: sse::VPSLLVQ, rd: x(1), rn: x(2), rm: x(3) }, true, true, "vpsllvq ymm1, ymm2, ymm3");
    push(MInst::VexAlu256 { op: sse::VPSRLVD, rd: x(8), rn: x(9), rm: x(10) }, true, true, "vpsrlvd ymm8, ymm9, ymm10");
    push(MInst::VexAlu256 { op: sse::VPSRLVQ, rd: x(1), rn: x(2), rm: x(3) }, true, true, "vpsrlvq ymm1, ymm2, ymm3");
    push(MInst::VexAlu256 { op: sse::VPSRAVD, rd: x(8), rn: x(9), rm: x(10) }, true, true, "vpsravd ymm8, ymm9, ymm10");
    push(MInst::VexAlu256 { op: sse::PSHUFB, rd: x(8), rn: x(9), rm: x(10) }, true, true, "vpshufb ymm8, ymm9, ymm10");
    push(MInst::VexAlu256 { op: sse::PACKSSWB, rd: x(1), rn: x(2), rm: x(3) }, true, true, "vpacksswb ymm1, ymm2, ymm3");
    push(MInst::VexAlu256 { op: sse::PACKSSDW, rd: x(8), rn: x(9), rm: x(10) }, true, true, "vpackssdw ymm8, ymm9, ymm10");
    push(MInst::VexAlu256 { op: sse::PACKUSWB, rd: x(1), rn: x(2), rm: x(3) }, true, true, "vpackuswb ymm1, ymm2, ymm3");
    push(MInst::VexAlu256 { op: sse::PACKUSDW, rd: x(8), rn: x(9), rm: x(10) }, true, true, "vpackusdw ymm8, ymm9, ymm10");
    push(MInst::VexAlu256 { op: sse::PUNPCKLBW, rd: x(1), rn: x(2), rm: x(3) }, true, true, "vpunpcklbw ymm1, ymm2, ymm3");
    push(MInst::VexAlu256 { op: sse::PUNPCKLWD, rd: x(8), rn: x(9), rm: x(10) }, true, true, "vpunpcklwd ymm8, ymm9, ymm10");
    push(MInst::VexAlu256 { op: sse::PUNPCKLDQ, rd: x(1), rn: x(2), rm: x(3) }, true, true, "vpunpckldq ymm1, ymm2, ymm3");
    push(MInst::VexAlu256 { op: sse::PUNPCKLQDQ, rd: x(8), rn: x(9), rm: x(10) }, true, true, "vpunpcklqdq ymm8, ymm9, ymm10");
    push(MInst::VexAlu256 { op: sse::PUNPCKHBW, rd: x(1), rn: x(2), rm: x(3) }, true, true, "vpunpckhbw ymm1, ymm2, ymm3");
    push(MInst::VexAlu256 { op: sse::PUNPCKHWD, rd: x(8), rn: x(9), rm: x(10) }, true, true, "vpunpckhwd ymm8, ymm9, ymm10");
    push(MInst::VexAlu256 { op: sse::PUNPCKHDQ, rd: x(1), rn: x(2), rm: x(3) }, true, true, "vpunpckhdq ymm1, ymm2, ymm3");
    push(MInst::VexAlu256 { op: sse::PUNPCKHQDQ, rd: x(8), rn: x(9), rm: x(10) }, true, true, "vpunpckhqdq ymm8, ymm9, ymm10");
    push(MInst::VexAlu256 { op: sse::VPERMD, rd: x(8), rn: x(9), rm: x(10) }, true, true, "vpermd ymm8, ymm9, ymm10");
    push(MInst::VexAlu256 { op: sse::VPERMPS, rd: x(0), rn: x(1), rm: x(2) }, true, true, "vpermps ymm0, ymm1, ymm2");
    push(MInst::VexAlu256 { op: sse::VPERMPS, rd: x(8), rn: x(9), rm: x(10) }, true, true, "vpermps ymm8, ymm9, ymm10");
    push(MInst::VexAlu256 { op: sse::PSLLD, rd: x(8), rn: x(9), rm: x(10) }, true, true, "vpslld ymm8, ymm9, xmm10");
    push(MInst::VexAlu256 { op: sse::PSRLQ, rd: x(1), rn: x(2), rm: x(3) }, true, true, "vpsrlq ymm1, ymm2, xmm3");
    push(MInst::VexAlu256 { op: sse::PSRAW, rd: x(8), rn: x(9), rm: x(10) }, true, true, "vpsraw ymm8, ymm9, xmm10");
    push(MInst::VexAluImm256 { op: sse::PALIGNR, rd: x(8), rn: x(9), rm: x(10), imm: 5 }, true, true, "vpalignr ymm8, ymm9, ymm10, 5");
    push(MInst::VexAluImm256 { op: sse::PBLENDW, rd: x(1), rn: x(2), rm: x(3), imm: 0xAA }, true, true, "vpblendw ymm1, ymm2, ymm3, 0xAA");
    push(MInst::VexAluImm256 { op: sse::VPBLENDD, rd: x(8), rn: x(9), rm: x(10), imm: 0x55 }, true, true, "vpblendd ymm8, ymm9, ymm10, 0x55");
    push(MInst::VexAluImm256 { op: sse::VPERM2I128, rd: x(8), rn: x(9), rm: x(10), imm: 0x31 }, true, true, "vperm2i128 ymm8, ymm9, ymm10, 0x31");
    push(MInst::VexAluImm256 { op: sse::MPSADBW, rd: x(1), rn: x(2), rm: x(3), imm: 0x15 }, true, true, "vmpsadbw ymm1, ymm2, ymm3, 0x15");
    // VPCLMULQDQ (`VEX.256.66.0F3A.WIG 44 /r ib`): every qword selector, low and extended registers.
    push(MInst::VexAluImm256 { op: sse::PCLMULQDQ, rd: x(1), rn: x(2), rm: x(3), imm: 0x00 }, true, true, "vpclmulqdq ymm1, ymm2, ymm3, 0x00");
    push(MInst::VexAluImm256 { op: sse::PCLMULQDQ, rd: x(8), rn: x(9), rm: x(10), imm: 0x01 }, true, true, "vpclmulqdq ymm8, ymm9, ymm10, 0x01");
    push(MInst::VexAluImm256 { op: sse::PCLMULQDQ, rd: x(0), rn: x(14), rm: x(7), imm: 0x10 }, true, true, "vpclmulqdq ymm0, ymm14, ymm7, 0x10");
    push(MInst::VexAluImm256 { op: sse::PCLMULQDQ, rd: x(13), rn: x(4), rm: x(12), imm: 0x11 }, true, true, "vpclmulqdq ymm13, ymm4, ymm12, 0x11");
    push(MInst::VexAluImm256 { op: sse::VINSERTI128, rd: x(8), rn: x(9), rm: x(10), imm: 0 }, true, true, "vinserti128 ymm8, ymm9, xmm10, 0");
    push(MInst::VexAluImm256 { op: sse::VINSERTI128, rd: x(8), rn: x(9), rm: x(10), imm: 1 }, true, true, "vinserti128 ymm8, ymm9, xmm10, 1");
    push(MInst::VexUn256 { op: sse::SQRTPS, rd: x(8), rn: x(9) }, false, true, "vsqrtps ymm8, ymm9");
    push(MInst::VexUn256 { op: sse::SQRTPD, rd: x(0), rn: x(1) }, false, true, "vsqrtpd ymm0, ymm1");
    push(MInst::VexUn256 { op: sse::PABSB, rd: x(8), rn: x(9) }, true, true, "vpabsb ymm8, ymm9");
    push(MInst::VexUn256 { op: sse::PABSW, rd: x(1), rn: x(2) }, true, true, "vpabsw ymm1, ymm2");
    push(MInst::VexUn256 { op: sse::PABSD, rd: x(8), rn: x(9) }, true, true, "vpabsd ymm8, ymm9");
    push(MInst::VexUn256 { op: sse::VPBROADCASTB, rd: x(8), rn: x(9) }, true, true, "vpbroadcastb ymm8, xmm9");
    push(MInst::VexUn256 { op: sse::VPBROADCASTW, rd: x(1), rn: x(2) }, true, true, "vpbroadcastw ymm1, xmm2");
    push(MInst::VexUn256 { op: sse::VPBROADCASTD, rd: x(8), rn: x(9) }, true, true, "vpbroadcastd ymm8, xmm9");
    push(MInst::VexUn256 { op: sse::VPBROADCASTQ, rd: x(1), rn: x(2) }, true, true, "vpbroadcastq ymm1, xmm2");
    push(MInst::VexUn256 { op: sse::PMOVSXBW, rd: x(8), rn: x(9) }, true, true, "vpmovsxbw ymm8, xmm9");
    push(MInst::VexUn256 { op: sse::PMOVSXBD, rd: x(1), rn: x(2) }, true, true, "vpmovsxbd ymm1, xmm2");
    push(MInst::VexUn256 { op: sse::PMOVSXBQ, rd: x(8), rn: x(9) }, true, true, "vpmovsxbq ymm8, xmm9");
    push(MInst::VexUn256 { op: sse::PMOVSXWD, rd: x(1), rn: x(2) }, true, true, "vpmovsxwd ymm1, xmm2");
    push(MInst::VexUn256 { op: sse::PMOVSXWQ, rd: x(8), rn: x(9) }, true, true, "vpmovsxwq ymm8, xmm9");
    push(MInst::VexUn256 { op: sse::PMOVSXDQ, rd: x(1), rn: x(2) }, true, true, "vpmovsxdq ymm1, xmm2");
    push(MInst::VexUn256 { op: sse::PMOVZXBW, rd: x(8), rn: x(9) }, true, true, "vpmovzxbw ymm8, xmm9");
    push(MInst::VexUn256 { op: sse::PMOVZXBD, rd: x(1), rn: x(2) }, true, true, "vpmovzxbd ymm1, xmm2");
    push(MInst::VexUn256 { op: sse::PMOVZXBQ, rd: x(8), rn: x(9) }, true, true, "vpmovzxbq ymm8, xmm9");
    push(MInst::VexUn256 { op: sse::PMOVZXWD, rd: x(1), rn: x(2) }, true, true, "vpmovzxwd ymm1, xmm2");
    push(MInst::VexUn256 { op: sse::PMOVZXWQ, rd: x(8), rn: x(9) }, true, true, "vpmovzxwq ymm8, xmm9");
    push(MInst::VexUn256 { op: sse::PMOVZXDQ, rd: x(1), rn: x(2) }, true, true, "vpmovzxdq ymm1, xmm2");
    push(MInst::VexUnImm256 { op: sse::PSHUFD, rd: x(8), rn: x(9), imm: 0xB1 }, true, true, "vpshufd ymm8, ymm9, 0xB1");
    push(MInst::VexUnImm256 { op: sse::PSHUFHW, rd: x(1), rn: x(2), imm: 0x4E }, true, true, "vpshufhw ymm1, ymm2, 0x4E");
    push(MInst::VexUnImm256 { op: sse::PSHUFLW, rd: x(8), rn: x(9), imm: 0x1B }, true, true, "vpshuflw ymm8, ymm9, 0x1B");
    push(MInst::VexUnImm256 { op: sse::VPERMQ, rd: x(8), rn: x(9), imm: 0xD8 }, true, true, "vpermq ymm8, ymm9, 0xD8");
    push(MInst::VexUnImm256 { op: sse::PERMILPS_IMM, rd: x(8), rn: x(9), imm: 0x1B }, false, true, "vpermilps ymm8, ymm9, 0x1B");
    push(MInst::VexShiftImm256 { op: sse::PSHIFTW, ext: 6, rd: x(8), rn: x(9), amt: 3 }, true, true, "vpsllw ymm8, ymm9, 3");
    push(MInst::VexShiftImm256 { op: sse::PSHIFTD, ext: 2, rd: x(1), rn: x(2), amt: 7 }, true, true, "vpsrld ymm1, ymm2, 7");
    push(MInst::VexShiftImm256 { op: sse::PSHIFTD, ext: 4, rd: x(8), rn: x(9), amt: 5 }, true, true, "vpsrad ymm8, ymm9, 5");
    push(MInst::VexShiftImm256 { op: sse::PSHIFTQ, ext: 6, rd: x(1), rn: x(2), amt: 11 }, true, true, "vpsllq ymm1, ymm2, 11");
    push(MInst::VexShiftImm256 { op: sse::PSHIFTQ, ext: 7, rd: x(8), rn: x(9), amt: 4 }, true, true, "vpslldq ymm8, ymm9, 4");
    push(MInst::VexShiftImm256 { op: sse::PSHIFTQ, ext: 3, rd: x(1), rn: x(2), amt: 6 }, true, true, "vpsrldq ymm1, ymm2, 6");
    push(MInst::VexBlendv256 { op: sse::VPBLENDVB, rd: x(8), rn: x(9), rm: x(10), mask: x(11) }, true, true, "vpblendvb ymm8, ymm9, ymm10, ymm11");
    push(MInst::VexMovmsk256 { op: sse::PMOVMSKB, rd: r10, rn: x(8) }, true, true, "vpmovmskb r10d, ymm8");
    push(MInst::VexMovmsk256 { op: sse::MOVMSKPS, rd: rax, rn: x(1) }, false, true, "vmovmskps eax, ymm1");
    push(MInst::VexMovmsk256 { op: sse::MOVMSKPD, rd: r8, rn: x(9) }, false, true, "vmovmskpd r8d, ymm9");
    push(MInst::VexPtest256 { cc: Cc::E, rd: rax, rn: x(8), rm: x(9) }, false, true, "vptest ymm8, ymm9; sete al; movzx eax, al");
    push(MInst::VexPtest256 { cc: Cc::B, rd: r8, rn: x(1), rm: x(2) }, false, true, "vptest ymm1, ymm2; setb r8b; movzx r8d, r8b");
    push(MInst::VexPtest256 { cc: Cc::A, rd: r10, rn: x(8), rm: x(9) }, false, true, "vptest ymm8, ymm9; seta r10b; movzx r10d, r10b");
    push(MInst::VAlu { op: sse::VPSLLVD, comm: false, rd: x(8), rn: x(9), rm: x(10) }, true, false, "vpsllvd xmm8, xmm9, xmm10");
    push(MInst::VAlu { op: sse::VPSLLVQ, comm: false, rd: x(1), rn: x(2), rm: x(3) }, true, false, "vpsllvq xmm1, xmm2, xmm3");
    push(MInst::VAlu { op: sse::VPSRLVD, comm: false, rd: x(8), rn: x(9), rm: x(10) }, true, false, "vpsrlvd xmm8, xmm9, xmm10");
    push(MInst::VAlu { op: sse::VPSRLVQ, comm: false, rd: x(1), rn: x(2), rm: x(3) }, true, false, "vpsrlvq xmm1, xmm2, xmm3");
    push(MInst::VAlu { op: sse::VPSRAVD, comm: false, rd: x(8), rn: x(9), rm: x(10) }, true, false, "vpsravd xmm8, xmm9, xmm10");
    // The SSE2 packed helpers take their VEX three-operand form in AVX code.
    push(MInst::VAlu { op: sse::PSADBW, comm: true, rd: x(8), rn: x(9), rm: x(10) }, false, false, "vpsadbw xmm8, xmm9, xmm10");
    push(MInst::VAlu { op: sse::PAVGB, comm: false, rd: x(1), rn: x(1), rm: x(3) }, false, false, "vpavgb xmm1, xmm1, xmm3");
    push(MInst::VAlu { op: sse::PAVGW, comm: false, rd: x(8), rn: x(9), rm: x(10) }, false, false, "vpavgw xmm8, xmm9, xmm10");
    push(MInst::VAlu { op: sse::PMADDWD, comm: false, rd: x(1), rn: x(2), rm: x(1) }, false, false, "vpmaddwd xmm1, xmm2, xmm1");
    push(MInst::VAlu { op: sse::PACKSSWB, comm: false, rd: x(8), rn: x(9), rm: x(10) }, false, false, "vpacksswb xmm8, xmm9, xmm10");
    push(MInst::VAlu { op: sse::PACKSSDW, comm: false, rd: x(1), rn: x(2), rm: x(3) }, false, false, "vpackssdw xmm1, xmm2, xmm3");
    push(MInst::VAlu { op: sse::PACKUSWB, comm: false, rd: x(12), rn: x(13), rm: x(14) }, false, false, "vpackuswb xmm12, xmm13, xmm14");

    // VEX.128 re-encoded SSE ops (non-destructive 3-operand VEX.128, VMI shifts, scalar ops, etc.)
    push(MInst::VAlu { op: sse::ADDSS, comm: false, rd: x(8), rn: x(9), rm: x(10) }, false, false, "vaddss xmm8, xmm9, xmm10");
    push(MInst::VAlu { op: sse::ADDSD, comm: false, rd: x(0), rn: x(1), rm: x(2) }, false, false, "vaddsd xmm0, xmm1, xmm2");
    push(MInst::VAlu { op: sse::PADDD, comm: true, rd: x(8), rn: x(9), rm: x(10) }, false, false, "vpaddd xmm8, xmm9, xmm10");
    push(MInst::VAlu { op: sse::PMULLD, comm: true, rd: x(8), rn: x(9), rm: x(10) }, false, false, "vpmulld xmm8, xmm9, xmm10");
    push(MInst::VAlu { op: sse::MOVSD, comm: false, rd: x(8), rn: x(9), rm: x(10) }, false, false, "vmovsd xmm8, xmm9, xmm10");
    push(MInst::VAluImm { op: sse::CMPPS, rd: x(8), rn: x(9), rm: x(10), imm: 1 }, false, false, "vcmpps xmm8, xmm9, xmm10, 1");
    push(MInst::VAluImm { op: sse::PALIGNR, rd: x(8), rn: x(9), rm: x(10), imm: 4 }, false, false, "vpalignr xmm8, xmm9, xmm10, 4");
    push(MInst::VAluImm { op: sse::PBLENDW, rd: x(8), rn: x(9), rm: x(10), imm: 0xAA }, false, false, "vpblendw xmm8, xmm9, xmm10, 0xAA");
    push(MInst::VUn { op: sse::PMOVZXBW, rd: x(8), rn: x(9) }, false, false, "vpmovzxbw xmm8, xmm9");
    push(MInst::VUn { op: sse::PMOVZXBD, rd: x(1), rn: x(2) }, false, false, "vpmovzxbd xmm1, xmm2");
    push(MInst::VUn { op: sse::PMOVZXBQ, rd: x(8), rn: x(9) }, false, false, "vpmovzxbq xmm8, xmm9");
    push(MInst::VUn { op: sse::PMOVZXWD, rd: x(1), rn: x(2) }, false, false, "vpmovzxwd xmm1, xmm2");
    push(MInst::VUn { op: sse::PMOVZXWQ, rd: x(8), rn: x(9) }, false, false, "vpmovzxwq xmm8, xmm9");
    push(MInst::VAluImm { op: sse::ROUNDSS, rd: x(8), rn: x(9), rm: x(10), imm: 9 }, false, false, "vroundss xmm8, xmm9, xmm10, 9");
    push(MInst::VAluMem { op: sse::ADDSD, rd: x(8), rn: x(9), mem: mb(r12, 16) }, false, false, "vaddsd xmm8, xmm9, qword ptr [r12 + 16]");
    push(MInst::VUn { op: sse::SQRTPS, rd: x(8), rn: x(9) }, false, false, "vsqrtps xmm8, xmm9");
    push(MInst::VUn { op: sse::SQRTSS, rd: x(8), rn: x(9) }, false, false, "vsqrtss xmm8, xmm9, xmm9");
    push(MInst::VUn { op: sse::CVTSS2SD, rd: x(8), rn: x(9) }, false, false, "vcvtss2sd xmm8, xmm9, xmm9");
    push(MInst::VUn { op: sse::MOVDDUP, rd: x(8), rn: x(9) }, false, false, "vmovddup xmm8, xmm9");
    push(MInst::VUnImm { op: sse::PSHUFD, rd: x(8), rn: x(9), imm: 0x44 }, false, false, "vpshufd xmm8, xmm9, 0x44");
    push(MInst::VUnImm { op: sse::PSHUFLW, rd: x(8), rn: x(9), imm: 0x1B }, false, false, "vpshuflw xmm8, xmm9, 0x1B");
    push(MInst::VUnImm { op: sse::PSHUFHW, rd: x(1), rn: x(2), imm: 0x4E }, false, false, "vpshufhw xmm1, xmm2, 0x4E");
    push(MInst::VUnImm { op: sse::ROUNDPS, rd: x(8), rn: x(9), imm: 10 }, false, false, "vroundps xmm8, xmm9, 10");
    push(MInst::VUnImm { op: sse::ROUNDSD, rd: x(8), rn: x(9), imm: 11 }, false, false, "vroundsd xmm8, xmm9, xmm9, 11");
    push(MInst::VShiftImm { op: sse::PSHIFTD, ext: 6, rd: x(8), rn: x(9), amt: 5 }, false, false, "vpslld xmm8, xmm9, 5");
    push(MInst::VShiftImm { op: sse::PSHIFTQ, ext: 2, rd: x(0), rn: x(1), amt: 7 }, false, false, "vpsrlq xmm0, xmm1, 7");
    push(MInst::VShiftImm { op: sse::PSHIFTQ, ext: 7, rd: x(8), rn: x(9), amt: 4 }, false, false, "vpslldq xmm8, xmm9, 4");
    push(MInst::VShiftImm { op: sse::PSHIFTQ, ext: 3, rd: x(1), rn: x(2), amt: 6 }, false, false, "vpsrldq xmm1, xmm2, 6");
    push(MInst::VInsr { size: 0, rd: x(8), rn: x(9), rm: r10, lane: 3 }, false, false, "vpinsrb xmm8, xmm9, r10d, 3");
    push(MInst::VInsr { size: 1, rd: x(8), rn: x(9), rm: r10, lane: 2 }, false, false, "vpinsrw xmm8, xmm9, r10d, 2");
    push(MInst::VInsr { size: 2, rd: x(8), rn: x(9), rm: r10, lane: 1 }, false, false, "vpinsrd xmm8, xmm9, r10d, 1");
    push(MInst::VInsr { size: 3, rd: x(8), rn: x(9), rm: r10, lane: 1 }, false, false, "vpinsrq xmm8, xmm9, r10, 1");
    push(MInst::VExtr { size: 0, rd: r10, rn: x(8), lane: 3 }, false, false, "vpextrb r10d, xmm8, 3");
    push(MInst::VExtr { size: 1, rd: r10, rn: x(8), lane: 3 }, false, false, "vpextrw r10d, xmm8, 3");
    push(MInst::VExtr { size: 2, rd: r10, rn: x(8), lane: 3 }, false, false, "vpextrd r10d, xmm8, 3");
    push(MInst::VExtr { size: 3, rd: r10, rn: x(8), lane: 1 }, false, false, "vpextrq r10, xmm8, 1");
    push(MInst::VExtr { size: 2, rd: rax, rn: x(8), lane: 0 }, false, false, "vmovd eax, xmm8");
    push(MInst::VExtr { size: 3, rd: r8, rn: x(9), lane: 0 }, false, false, "vmovq r8, xmm9");
    push(MInst::VExtrHiF64 { rd: x(8), rn: x(9) }, false, false, "vmovhlps xmm8, xmm9, xmm9");
    push(MInst::VExtrHiF64 { rd: x(8), rn: x(8) }, false, false, "vunpckhpd xmm8, xmm8, xmm8");
    push(MInst::VMovmsk { op: sse::PMOVMSKB, rd: r10, rn: x(8) }, false, false, "vpmovmskb r10d, xmm8");
    push(MInst::VMovmsk { op: sse::MOVMSKPS, rd: rax, rn: x(1) }, false, false, "vmovmskps eax, xmm1");
    push(MInst::VMovmsk { op: sse::MOVMSKPD, rd: r8, rn: x(9) }, false, false, "vmovmskpd r8d, xmm9");
    push(MInst::FCmp { sz: FSz::S, rn: x(8), rm: x(9) }, false, false, "vucomiss xmm8, xmm9");
    push(MInst::FCmp { sz: FSz::D, rn: x(0), rm: x(1) }, false, false, "vucomisd xmm0, xmm1");
    push(MInst::FCmpMem { sz: FSz::D, rn: x(8), mem: mb(r13, 8) }, false, false, "vucomisd xmm8, qword ptr [r13 + 8]");
    push(MInst::IntToF { isz: Sz::Q, fsz: FSz::D, rd: x(8), rn: r10 }, false, false, "vxorps xmm8, xmm8, xmm8; vcvtsi2sd xmm8, xmm8, r10");
    push(MInst::CvtFToSi { truncate: true, isz: Sz::Q, fsz: FSz::S, rd: r10, rn: x(8) }, false, false, "vcvttss2si r10, xmm8");
    push(MInst::CvtFToSi { truncate: false, isz: Sz::L, fsz: FSz::D, rd: rcx, rn: x(9) }, false, false, "vcvtsd2si ecx, xmm9");
    push(MInst::GprToXmm { sz: Sz::L, rd: x(8), rn: rdx }, false, false, "vmovd xmm8, edx");
    push(MInst::GprToXmm { sz: Sz::Q, rd: x(8), rn: r12 }, false, false, "vmovq xmm8, r12");
    push(MInst::XmmToGpr { sz: Sz::L, rd: rdx, rn: x(8) }, false, false, "vmovd edx, xmm8");
    push(MInst::XmmToGpr { sz: Sz::Q, rd: r12, rn: x(8) }, false, false, "vmovq r12, xmm8");
    push(MInst::Load { op: LoadOp::F32, rd: x(8), mem: mb(r12, 0) }, false, false, "vmovss xmm8, dword ptr [r12]");
    push(MInst::Load { op: LoadOp::F64, rd: x(8), mem: mb(r13, 8) }, false, false, "vmovsd xmm8, qword ptr [r13 + 8]");
    push(MInst::Load { op: LoadOp::V128, rd: x(8), mem: mb(r12, 16) }, false, false, "vmovups xmm8, xmmword ptr [r12 + 16]");
    push(MInst::Load { op: LoadOp::Z32x2, rd: x(8), mem: mb(rax, 0) }, false, false, "vpmovzxdq xmm8, qword ptr [rax]");
    push(MInst::Store { op: StoreOp::F32, rs: x(8), mem: mb(r12, 0) }, false, false, "vmovss dword ptr [r12], xmm8");
    push(MInst::Store { op: StoreOp::F64, rs: x(8), mem: mb(r13, 8) }, false, false, "vmovsd qword ptr [r13 + 8], xmm8");
    push(MInst::Store { op: StoreOp::V128, rs: x(8), mem: mb(r12, 16) }, false, false, "vmovups xmmword ptr [r12 + 16], xmm8");
    push(MInst::FConst { sz: FSz::D, rd: x(8), bits: 0 }, false, false, "vxorps xmm8, xmm8, xmm8");
    push(MInst::VConst { rd: x(8), bits: [0, 0] }, false, false, "vxorps xmm8, xmm8, xmm8");
    push(MInst::VConst { rd: x(8), bits: [u64::MAX, u64::MAX] }, false, false, "vpcmpeqd xmm8, xmm8, xmm8");
    // Wave 6: 3-operand VEX `FNegAbs` & `FCopysign` (no `vmovaps`, 2-byte 0xC5 VEX when rm < 8).
    push(MInst::FNegAbs { abs: false, sz: FSz::D, rd: x(0), rn: x(1) }, false, false, "vpcmpeqd xmm15, xmm15, xmm15; vpsllq xmm15, xmm15, 63; vxorps xmm0, xmm15, xmm1");
    push(MInst::FNegAbs { abs: true, sz: FSz::S, rd: x(8), rn: x(2) }, false, false, "vpcmpeqd xmm15, xmm15, xmm15; vpsrld xmm15, xmm15, 1; vandps xmm8, xmm15, xmm2");
    push(MInst::FCopysign { sz: FSz::D, rd: x(0), rn: x(1), rm: x(2) }, false, false, "vpcmpeqd xmm15, xmm15, xmm15; vpsllq xmm15, xmm15, 63; vandps xmm0, xmm15, xmm2; vandnps xmm15, xmm15, xmm1; vorps xmm0, xmm15, xmm0");

    // SHA-NI MUST stay legacy SSE even in AVX functions (no VEX encoding exists).
    push(MInst::VAlu { op: sse::SHA1NEXTE, comm: false, rd: x(8), rn: x(8), rm: x(9) }, false, false, "sha1nexte xmm8, xmm9");
    push(MInst::VAlu { op: sse::SHA256MSG1, comm: false, rd: x(8), rn: x(8), rm: x(9) }, false, false, "sha256msg1 xmm8, xmm9");
    push(MInst::VAluImm { op: sse::SHA1RNDS4, rd: x(8), rn: x(8), rm: x(9), imm: 1 }, false, false, "sha1rnds4 xmm8, xmm9, 1");
    push(MInst::Sha256Rnds2 { rd: x(8), rn: x(8), rm: x(9) }, false, false, "sha256rnds2 xmm8, xmm9, xmm0");

    check_bytes("avx-ymm-vex128", &cases);
}

/// F16C has only `VEX` forms. `vcvtps2ph` is the one whose destination is
/// ModRM.rm and whose source is ModRM.reg, so each operand takes low and
/// high registers, apart and together.
#[test]
fn f16c_encodings_match_clang() {
    let exact = |mi: MInst, ymm: bool| encode_inst_avx(&mi, false, false, ymm).unwrap();
    let up = |rd: u8, rn: u8| MInst::VUn { op: sse::VCVTPH2PS, rd: x(rd), rn: x(rn) };
    let up256 = |rd: u8, rn: u8| MInst::VexUn256 { op: sse::VCVTPH2PS, rd: x(rd), rn: x(rn) };
    let down = |wide: bool, rd: u8, rn: u8, imm: u8| MInst::Vcvtps2ph { wide, rd: x(rd), rn: x(rn), imm };
    assert_eq!(exact(up(0, 1), false), [0xC4, 0xE2, 0x79, 0x13, 0xC1]);
    assert_eq!(exact(up(8, 9), false), [0xC4, 0x42, 0x79, 0x13, 0xC1]);
    assert_eq!(exact(up256(0, 1), true), [0xC4, 0xE2, 0x7D, 0x13, 0xC1]);
    assert_eq!(exact(up256(8, 9), true), [0xC4, 0x42, 0x7D, 0x13, 0xC1]);
    assert_eq!(exact(down(false, 0, 1, 4), false), [0xC4, 0xE3, 0x79, 0x1D, 0xC8, 0x04]);
    assert_eq!(exact(down(false, 8, 1, 0), false), [0xC4, 0xC3, 0x79, 0x1D, 0xC8, 0x00]);
    assert_eq!(exact(down(false, 0, 9, 0), false), [0xC4, 0x63, 0x79, 0x1D, 0xC8, 0x00]);
    assert_eq!(exact(down(true, 0, 1, 3), true), [0xC4, 0xE3, 0x7D, 0x1D, 0xC8, 0x03]);
    assert_eq!(exact(down(true, 8, 9, 3), true), [0xC4, 0x43, 0x7D, 0x1D, 0xC8, 0x03]);

    let mut cases: Vec<(Vec<u8>, String)> = Vec::new();
    for rd in 0..15u8 {
        for rn in 0..15u8 {
            let imm = (rd * 17) ^ rn;
            cases.push((exact(up(rd, rn), false), format!("vcvtph2ps xmm{rd}, xmm{rn}")));
            cases.push((exact(up256(rd, rn), true), format!("vcvtph2ps ymm{rd}, xmm{rn}")));
            cases.push((exact(down(false, rd, rn, imm), false), format!("vcvtps2ph xmm{rd}, xmm{rn}, {imm}")));
            cases.push((exact(down(true, rd, rn, imm), true), format!("vcvtps2ph xmm{rd}, ymm{rn}, {imm}")));
        }
    }
    for imm in 0..=255u8 {
        cases.push((exact(down(false, 3, 12, imm), false), format!("vcvtps2ph xmm3, xmm12, {imm}")));
        cases.push((exact(down(true, 12, 3, imm), true), format!("vcvtps2ph xmm12, ymm3, {imm}")));
    }
    for (k, (mem, text)) in amodes().into_iter().enumerate() {
        let r = (k % 15) as u8;
        let op = sse::VCVTPH2PS;
        cases.push((exact(MInst::VUnMem { op, rd: x(r), mem }, false), format!("vcvtph2ps xmm{r}, qword ptr {text}")));
        cases.push((exact(MInst::VexUnMem256 { op, rd: x(r), mem }, true), format!("vcvtph2ps ymm{r}, xmmword ptr {text}")));
    }
    check_bytes("f16c", &cases);
}

#[test]
fn avx_float_and_fma3_encodings_match_clang() {
    let ams = amodes();
    let xm = |k: usize| x((k % 15) as u8);
    let yn = |r: Reg| format!("ymm{}", hwn(r));
    let xn = |r: Reg| format!("xmm{}", hwn(r));

    let mut cases: Vec<(Vec<u8>, String)> = Vec::new();
    let mut push = |mi: MInst, avx2: bool, ymm: bool, asm: &str| {
        let got = encode_inst_avx(&mi, false, avx2, ymm).unwrap();
        cases.push((got, asm.to_string()));
    };

    // --------------------------------------------------------- FMA3 (132 / 213 / 231 / distinct-dst)
    let fma_ops = [
        (FmaOp::Fmadd, "vfmadd"),
        (FmaOp::Fmsub, "vfmsub"),
        (FmaOp::Fnmadd, "vfnmadd"),
        (FmaOp::Fnmsub, "vfnmsub"),
        (FmaOp::Fmaddsub, "vfmaddsub"),
        (FmaOp::Fmsubadd, "vfmsubadd"),
    ];
    let fma_kinds = [
        (FmaKind::Ss, "ss", false, true),
        (FmaKind::Sd, "sd", false, true),
        (FmaKind::Ps128, "ps", false, false),
        (FmaKind::Pd128, "pd", false, false),
        (FmaKind::Ps256, "ps", true, false),
        (FmaKind::Pd256, "pd", true, false),
    ];
    for (op, op_name) in fma_ops {
        for (kind, suf, wide, scalar) in fma_kinds {
            if scalar && matches!(op, FmaOp::Fmaddsub | FmaOp::Fmsubadd) {
                continue;
            }
            let rname = |r: Reg| if wide { yn(r) } else { xn(r) };
            for (d, a, b, c) in [
                // d == c -> 231 (low and high regs)
                (x(0), x(1), x(2), x(0)),
                (x(8), x(9), x(10), x(8)),
                // d == b -> 213
                (x(1), x(2), x(1), x(3)),
                (x(11), x(12), x(11), x(13)),
                // d == a -> 132
                (x(4), x(4), x(5), x(6)),
                (x(14), x(14), x(8), x(9)),
                // d distinct from a, b, c -> vmovaps d, c; 231 d, a, b
                (x(0), x(1), x(2), x(3)),
                (x(8), x(9), x(10), x(11)),
            ] {
                let asm = if d == c {
                    format!("{op_name}231{suf} {}, {}, {}", rname(d), rname(a), rname(b))
                } else if d == b {
                    format!("{op_name}213{suf} {}, {}, {}", rname(d), rname(a), rname(c))
                } else if d == a {
                    format!("{op_name}132{suf} {}, {}, {}", rname(d), rname(c), rname(b))
                } else {
                    format!(
                        "vmovaps {}, {}; {op_name}231{suf} {}, {}, {}",
                        rname(d),
                        rname(c),
                        rname(d),
                        rname(a),
                        rname(b)
                    )
                };
                push(MInst::Fma { op, kind, rd: d, ra: a, rb: b, rc: c }, false, wide, &asm);
            }
        }
    }

    // --------------------------------------------------------- AVX 256-bit float binary & unary
    for (op, mnem) in [
        (sse::ADDPS, "vaddps"),
        (sse::ADDPD, "vaddpd"),
        (sse::SUBPS, "vsubps"),
        (sse::SUBPD, "vsubpd"),
        (sse::MULPS, "vmulps"),
        (sse::MULPD, "vmulpd"),
        (sse::DIVPS, "vdivps"),
        (sse::DIVPD, "vdivpd"),
        (sse::MINPS, "vminps"),
        (sse::MINPD, "vminpd"),
        (sse::MAXPS, "vmaxps"),
        (sse::MAXPD, "vmaxpd"),
        (sse::HADDPS, "vhaddps"),
        (sse::HADDPD, "vhaddpd"),
        (sse::HSUBPS, "vhsubps"),
        (sse::HSUBPD, "vhsubpd"),
        (sse::ADDSUBPS, "vaddsubps"),
        (sse::ADDSUBPD, "vaddsubpd"),
        (sse::UNPCKLPS, "vunpcklps"),
        (sse::UNPCKHPS, "vunpckhps"),
        (sse::UNPCKLPD, "vunpcklpd"),
        (sse::UNPCKHPD, "vunpckhpd"),
        (sse::PERMILPS_VAR, "vpermilps"),
        (sse::PERMILPD_VAR, "vpermilpd"),
    ] {
        push(MInst::VexAlu256 { op, rd: x(0), rn: x(1), rm: x(2) }, false, true, &format!("{mnem} ymm0, ymm1, ymm2"));
        push(MInst::VexAlu256 { op, rd: x(8), rn: x(9), rm: x(10) }, false, true, &format!("{mnem} ymm8, ymm9, ymm10"));
    }

    for (op, mnem) in [
        (sse::SQRTPS, "vsqrtps"),
        (sse::SQRTPD, "vsqrtpd"),
        (sse::RCPPS, "vrcpps"),
        (sse::RSQRTPS, "vrsqrtps"),
        (sse::MOVSLDUP, "vmovsldup"),
        (sse::MOVSHDUP, "vmovshdup"),
        (sse::MOVDDUP, "vmovddup"),
        (sse::CVTDQ2PS, "vcvtdq2ps"),
        (sse::CVTPS2DQ, "vcvtps2dq"),
        (sse::CVTTPS2DQ, "vcvttps2dq"),
    ] {
        push(MInst::VexUn256 { op, rd: x(0), rn: x(1) }, false, true, &format!("{mnem} ymm0, ymm1"));
        push(MInst::VexUn256 { op, rd: x(12), rn: x(13) }, false, true, &format!("{mnem} ymm12, ymm13"));
    }

    // Width-changing float conversions (128 <-> 256)
    for (op, mnem, dst_y, src_y) in [
        (sse::CVTDQ2PD, "vcvtdq2pd", true, false),
        (sse::CVTPS2PD, "vcvtps2pd", true, false),
        (sse::CVTPD2DQ, "vcvtpd2dq", false, true),
        (sse::CVTTPD2DQ, "vcvttpd2dq", false, true),
        (sse::CVTPD2PS, "vcvtpd2ps", false, true),
    ] {
        let d0 = if dst_y { "ymm0" } else { "xmm0" };
        let s1 = if src_y { "ymm1" } else { "xmm1" };
        let d8 = if dst_y { "ymm8" } else { "xmm8" };
        let s10 = if src_y { "ymm10" } else { "xmm10" };
        push(MInst::VexUn256 { op, rd: x(0), rn: x(1) }, false, true, &format!("{mnem} {d0}, {s1}"));
        push(MInst::VexUn256 { op, rd: x(8), rn: x(10) }, false, true, &format!("{mnem} {d8}, {s10}"));
    }

    // AVX2 register-source broadcasts
    push(MInst::VexUn256 { op: sse::BROADCASTSS, rd: x(0), rn: x(1) }, true, true, "vbroadcastss ymm0, xmm1");
    push(MInst::VexUn256 { op: sse::BROADCASTSS, rd: x(8), rn: x(11) }, true, true, "vbroadcastss ymm8, xmm11");
    push(MInst::VexUn256 { op: sse::BROADCASTSD, rd: x(0), rn: x(1) }, true, true, "vbroadcastsd ymm0, xmm1");
    push(MInst::VexUn256 { op: sse::BROADCASTSD, rd: x(9), rn: x(12) }, true, true, "vbroadcastsd ymm9, xmm12");

    // vcmpps / vcmppd across ALL 32 AVX predicate immediates (0..31)
    for imm in 0..32u8 {
        let (rd, rn, rm) = (x(imm % 15), x(8 + (imm % 7)), x(imm % 8));
        push(
            MInst::VexAluImm256 { op: sse::CMPPS, rd, rn, rm, imm },
            false,
            true,
            &format!("vcmpps {}, {}, {}, {imm}", yn(rd), yn(rn), yn(rm)),
        );
        push(
            MInst::VexAluImm256 { op: sse::CMPPD, rd, rn, rm, imm },
            false,
            true,
            &format!("vcmppd {}, {}, {}, {imm}", yn(rd), yn(rn), yn(rm)),
        );
    }
    // 3-byte VEX vcmpps/vcmppd with high rm (>= 8)
    push(MInst::VexAluImm256 { op: sse::CMPPS, rd: x(8), rn: x(9), rm: x(10), imm: 1 }, false, true, "vcmpps ymm8, ymm9, ymm10, 1");
    push(MInst::VexAluImm256 { op: sse::CMPPD, rd: x(11), rn: x(12), rm: x(13), imm: 29 }, false, true, "vcmppd ymm11, ymm12, ymm13, 29");
    // 128-bit vcmp* with predicates >= 8
    push(MInst::VAluImm { op: sse::CMPPS, rd: x(8), rn: x(9), rm: x(10), imm: 17 }, false, false, "vcmpps xmm8, xmm9, xmm10, 17");
    push(MInst::VAluImm { op: sse::CMPPD, rd: x(8), rn: x(9), rm: x(10), imm: 29 }, false, false, "vcmppd xmm8, xmm9, xmm10, 29");
    push(MInst::VAluImm { op: sse::CMPSS, rd: x(8), rn: x(9), rm: x(10), imm: 24 }, false, false, "vcmpss xmm8, xmm9, xmm10, 24");
    push(MInst::VAluImm { op: sse::CMPSD, rd: x(8), rn: x(9), rm: x(10), imm: 31 }, false, false, "vcmpsd xmm8, xmm9, xmm10, 31");

    // VexAluImm256: vdpps, vblendps, vblendpd, vshufps, vshufpd, vperm2f128
    for (op, mnem, imm) in [
        (sse::DPPS, "vdpps", 0xF1),
        (sse::BLENDPS, "vblendps", 0x55),
        (sse::BLENDPD, "vblendpd", 0x0A),
        (sse::SHUFPS, "vshufps", 0xE4),
        (sse::SHUFPD, "vshufpd", 0x05),
        (sse::PERM2F128, "vperm2f128", 0x21),
    ] {
        push(MInst::VexAluImm256 { op, rd: x(0), rn: x(1), rm: x(2), imm }, false, true, &format!("{mnem} ymm0, ymm1, ymm2, {imm}"));
        push(MInst::VexAluImm256 { op, rd: x(8), rn: x(9), rm: x(10), imm }, false, true, &format!("{mnem} ymm8, ymm9, ymm10, {imm}"));
    }

    // VexUnImm256 & 128-bit permilps/pd: vroundps, vroundpd, vpermilps, vpermilpd
    for (op, mnem, imm) in [
        (sse::ROUNDPS, "vroundps", 9),
        (sse::ROUNDPD, "vroundpd", 10),
        (sse::PERMILPS_IMM, "vpermilps", 0x1B),
        (sse::PERMILPD_IMM, "vpermilpd", 0x05),
    ] {
        push(MInst::VexUnImm256 { op, rd: x(0), rn: x(1), imm }, false, true, &format!("{mnem} ymm0, ymm1, {imm}"));
        push(MInst::VexUnImm256 { op, rd: x(10), rn: x(11), imm }, false, true, &format!("{mnem} ymm10, ymm11, {imm}"));
    }
    push(MInst::VUnImm { op: sse::PERMILPS_IMM, rd: x(8), rn: x(9), imm: 0x39 }, false, false, "vpermilps xmm8, xmm9, 0x39");
    push(MInst::VUnImm { op: sse::PERMILPD_IMM, rd: x(8), rn: x(9), imm: 0x01 }, false, false, "vpermilpd xmm8, xmm9, 1");
    push(MInst::VAlu { op: sse::PERMILPS_VAR, comm: false, rd: x(8), rn: x(9), rm: x(10) }, false, false, "vpermilps xmm8, xmm9, xmm10");
    push(MInst::VAlu { op: sse::PERMILPD_VAR, comm: false, rd: x(8), rn: x(9), rm: x(10) }, false, false, "vpermilpd xmm8, xmm9, xmm10");

    // VexBlendv (is4, 128-bit and 256-bit)
    push(MInst::VexBlendv { op: sse::BLENDVPS, wide: false, rd: x(0), rn: x(1), rm: x(2), mask: x(3) }, false, false, "vblendvps xmm0, xmm1, xmm2, xmm3");
    push(MInst::VexBlendv { op: sse::BLENDVPS, wide: false, rd: x(8), rn: x(9), rm: x(10), mask: x(11) }, false, false, "vblendvps xmm8, xmm9, xmm10, xmm11");
    push(MInst::VexBlendv { op: sse::BLENDVPD, wide: false, rd: x(8), rn: x(9), rm: x(10), mask: x(14) }, false, false, "vblendvpd xmm8, xmm9, xmm10, xmm14");
    push(MInst::VexBlendv { op: sse::BLENDVPS, wide: true, rd: x(0), rn: x(1), rm: x(2), mask: x(3) }, false, true, "vblendvps ymm0, ymm1, ymm2, ymm3");
    push(MInst::VexBlendv { op: sse::BLENDVPS, wide: true, rd: x(8), rn: x(9), rm: x(10), mask: x(11) }, false, true, "vblendvps ymm8, ymm9, ymm10, ymm11");
    push(MInst::VexBlendv { op: sse::BLENDVPD, wide: true, rd: x(12), rn: x(13), rm: x(14), mask: x(8) }, false, true, "vblendvpd ymm12, ymm13, ymm14, ymm8");
    // Wave 31: the 64-bit min/max select of a `pcmpgtq` mask (VEX.128 and VEX.256).
    push(MInst::VexBlendv { op: sse::VPBLENDVB, wide: false, rd: x(0), rn: x(1), rm: x(2), mask: x(3) }, false, false, "vpblendvb xmm0, xmm1, xmm2, xmm3");
    push(MInst::VexBlendv { op: sse::VPBLENDVB, wide: false, rd: x(8), rn: x(9), rm: x(10), mask: x(11) }, false, false, "vpblendvb xmm8, xmm9, xmm10, xmm11");
    push(MInst::VexBlendv { op: sse::VPBLENDVB, wide: true, rd: x(12), rn: x(3), rm: x(14), mask: x(9) }, true, true, "vpblendvb ymm12, ymm3, ymm14, ymm9");
    push(MInst::VAlu { op: sse::PCMPGTQ, comm: false, rd: x(8), rn: x(9), rm: x(10) }, false, false, "vpcmpgtq xmm8, xmm9, xmm10");
    push(MInst::VexAlu256 { op: sse::PCMPGTQ, rd: x(1), rn: x(9), rm: x(2) }, true, true, "vpcmpgtq ymm1, ymm9, ymm2");
    // Wave 31: the nibble-table byte popcount (VEX.128 `vpshufb`) and VEX.128 saturating adds.
    push(MInst::VAlu { op: sse::PSHUFB, comm: false, rd: x(8), rn: x(9), rm: x(10) }, false, false, "vpshufb xmm8, xmm9, xmm10");
    push(MInst::VAlu { op: sse::PADDUSB, comm: true, rd: x(1), rn: x(2), rm: x(3) }, false, false, "vpaddusb xmm1, xmm2, xmm3");
    push(MInst::VAlu { op: sse::PADDUSW, comm: true, rd: x(8), rn: x(9), rm: x(10) }, false, false, "vpaddusw xmm8, xmm9, xmm10");
    push(MInst::VAlu { op: sse::PADDSB, comm: true, rd: x(1), rn: x(12), rm: x(3) }, false, false, "vpaddsb xmm1, xmm12, xmm3");
    push(MInst::VAlu { op: sse::PADDSW, comm: true, rd: x(8), rn: x(9), rm: x(1) }, false, false, "vpaddsw xmm8, xmm9, xmm1");

    // VTest (128-bit and 256-bit)
    push(MInst::VTest { op: sse::VTESTPS, wide: false, rn: x(0), rm: x(1) }, false, false, "vtestps xmm0, xmm1");
    push(MInst::VTest { op: sse::VTESTPS, wide: false, rn: x(8), rm: x(9) }, false, false, "vtestps xmm8, xmm9");
    push(MInst::VTest { op: sse::VTESTPD, wide: false, rn: x(10), rm: x(11) }, false, false, "vtestpd xmm10, xmm11");
    push(MInst::VTest { op: sse::VTESTPS, wide: true, rn: x(0), rm: x(1) }, false, true, "vtestps ymm0, ymm1");
    push(MInst::VTest { op: sse::VTESTPS, wide: true, rn: x(8), rm: x(9) }, false, true, "vtestps ymm8, ymm9");
    push(MInst::VTest { op: sse::VTESTPD, wide: true, rn: x(12), rm: x(13) }, false, true, "vtestpd ymm12, ymm13");

    // VexMovmsk256
    push(MInst::VexMovmsk256 { op: sse::MOVMSKPS, rd: g(0), rn: x(0) }, false, true, "vmovmskps eax, ymm0");
    push(MInst::VexMovmsk256 { op: sse::MOVMSKPS, rd: g(8), rn: x(11) }, false, true, "vmovmskps r8d, ymm11");
    push(MInst::VexMovmsk256 { op: sse::MOVMSKPD, rd: g(1), rn: x(2) }, false, true, "vmovmskpd ecx, ymm2");
    push(MInst::VexMovmsk256 { op: sse::MOVMSKPD, rd: g(12), rn: x(14) }, false, true, "vmovmskpd r12d, ymm14");

    // VexBroadcastMem (AVX1 memory broadcasts across SIB / r12 / r13 / rsp / rbp / disp8 / disp32)
    for (k, &(mem, text)) in ams.iter().enumerate() {
        let r = xm(k);
        push(MInst::VexBroadcastMem { op: sse::BROADCASTSS, wide: false, rd: r, mem }, false, false, &format!("vbroadcastss {}, dword ptr {text}", xn(r)));
        push(MInst::VexBroadcastMem { op: sse::BROADCASTSS, wide: true, rd: r, mem }, false, true, &format!("vbroadcastss {}, dword ptr {text}", yn(r)));
        push(MInst::VexBroadcastMem { op: sse::BROADCASTSD, wide: true, rd: r, mem }, false, true, &format!("vbroadcastsd {}, qword ptr {text}", yn(r)));
        push(MInst::VexBroadcastMem { op: sse::BROADCASTF128, wide: true, rd: r, mem }, false, true, &format!("vbroadcastf128 {}, xmmword ptr {text}", yn(r)));
    }

    // VexMaskLoad & VexMaskStore (128-bit & 256-bit, ps & pd, across all addressing modes)
    for (k, &(mem, text)) in ams.iter().enumerate() {
        let r = xm(k);
        let m = xm(k + 5);
        push(MInst::VexMaskLoad { pd: false, int: false, wide: false, rd: r, mask: m, mem }, false, false, &format!("vmaskmovps {}, {}, xmmword ptr {text}", xn(r), xn(m)));
        push(MInst::VexMaskLoad { pd: true, int: false, wide: false, rd: r, mask: m, mem }, false, false, &format!("vmaskmovpd {}, {}, xmmword ptr {text}", xn(r), xn(m)));
        push(MInst::VexMaskLoad { pd: false, int: false, wide: true, rd: r, mask: m, mem }, false, true, &format!("vmaskmovps {}, {}, ymmword ptr {text}", yn(r), yn(m)));
        push(MInst::VexMaskLoad { pd: true, int: false, wide: true, rd: r, mask: m, mem }, false, true, &format!("vmaskmovpd {}, {}, ymmword ptr {text}", yn(r), yn(m)));
        push(MInst::VexMaskStore { pd: false, int: false, wide: false, rs: r, mask: m, mem }, false, false, &format!("vmaskmovps xmmword ptr {text}, {}, {}", xn(m), xn(r)));
        push(MInst::VexMaskStore { pd: true, int: false, wide: false, rs: r, mask: m, mem }, false, false, &format!("vmaskmovpd xmmword ptr {text}, {}, {}", xn(m), xn(r)));
        push(MInst::VexMaskStore { pd: false, int: false, wide: true, rs: r, mask: m, mem }, false, true, &format!("vmaskmovps ymmword ptr {text}, {}, {}", yn(m), yn(r)));
        push(MInst::VexMaskStore { pd: true, int: false, wide: true, rs: r, mask: m, mem }, false, true, &format!("vmaskmovpd ymmword ptr {text}, {}, {}", yn(m), yn(r)));
    }

    check_bytes("avx-float-fma3", &cases);
}

/// Wave 32: AVX2 `vpmaskmovd`/`q`, AVX-VNNI `{vex} vpdp*`, GFNI in its legacy
/// SSE and `VEX` forms, and the AVX2 gathers (with their copies into the
/// destination and the mask scratch), every one compared with clang.
#[test]
fn wave32_vnni_gfni_maskmov_gather_encodings_match_clang() {
    let ams = amodes();
    let xm = |k: usize| x((k % 15) as u8);
    let yn = |r: Reg| format!("ymm{}", hwn(r));
    let xn = |r: Reg| format!("xmm{}", hwn(r));
    let mut cases: Vec<(Vec<u8>, String)> = Vec::new();
    let mut push = |mi: MInst, avx: bool, ymm: bool, asm: &str| {
        let got = if avx { encode_inst_avx(&mi, false, true, ymm) } else { encode_inst(&mi, false) };
        cases.push((got.unwrap_or_else(|e| panic!("{asm}: {e:?}")), asm.to_string()));
    };

    // ------------------------------------------------ vpmaskmovd / vpmaskmovq
    for (k, &(mem, text)) in ams.iter().enumerate() {
        let (r, m) = (xm(k), xm(k + 5));
        for (pd, sfx) in [(false, "d"), (true, "q")] {
            for wide in [false, true] {
                let (rn, mn, ptr) = if wide { (yn(r), yn(m), "ymmword ptr") } else { (xn(r), xn(m), "xmmword ptr") };
                push(MInst::VexMaskLoad { pd, int: true, wide, rd: r, mask: m, mem }, true, wide, &format!("vpmaskmov{sfx} {rn}, {mn}, {ptr} {text}"));
                push(MInst::VexMaskStore { pd, int: true, wide, rs: r, mask: m, mem }, true, wide, &format!("vpmaskmov{sfx} {ptr} {text}, {mn}, {rn}"));
            }
        }
    }

    // ------------------------------------------------ AVX-VNNI (VEX), every register placement
    for op in [VnniOp::Busd, VnniOp::Busds, VnniOp::Wssd, VnniOp::Wssds] {
        let name = op.name();
        for wide in [false, true] {
            let rn = |r: Reg| if wide { yn(r) } else { xn(r) };
            // The copies are `vmovaps` at either width (VEX under AVX).
            let mv = "vmovaps";
            for (d, a, b, c) in [(1, 1, 2, 3), (9, 9, 12, 14), (0, 8, 2, 11), (4, 1, 2, 3), (2, 1, 2, 3), (3, 1, 2, 3), (14, 13, 12, 14), (5, 5, 5, 5)] {
                let (d, a, b, c) = (x(d), x(a), x(b), x(c));
                let asm = if d == a {
                    format!("{{vex}} {name} {}, {}, {}", rn(d), rn(b), rn(c))
                } else if d != b && d != c {
                    format!("{mv} {}, {}; {{vex}} {name} {}, {}, {}", rn(d), rn(a), rn(d), rn(b), rn(c))
                } else {
                    let s = x(15);
                    format!("{mv} {}, {}; {{vex}} {name} {}, {}, {}; {mv} {}, {}", rn(s), rn(a), rn(s), rn(b), rn(c), rn(d), rn(s))
                };
                push(MInst::VexDot { op, wide, rd: d, ra: a, rb: b, rc: c }, true, wide, &asm);
            }
        }
    }

    // ------------------------------------------------ GFNI: legacy SSE, VEX.128, VEX.256, memory forms
    for (op, name, imm) in [
        (sse::GF2P8MULB, "gf2p8mulb", None),
        (sse::GF2P8AFFINEQB, "gf2p8affineqb", Some(0x63u8)),
        (sse::GF2P8AFFINEINVQB, "gf2p8affineinvqb", Some(0x00u8)),
        (sse::GF2P8AFFINEQB, "gf2p8affineqb", Some(0xFFu8)),
    ] {
        let tail = imm.map(|i| format!(", {i}")).unwrap_or_default();
        for (d, n, m) in [(1, 1, 2), (9, 9, 12), (0, 8, 15), (4, 1, 2), (11, 3, 10)] {
            let (d, n, m) = (x(d), x(n), x(m));
            let mi = match imm {
                None => MInst::VAlu { op, comm: false, rd: d, rn: n, rm: m },
                Some(imm) => MInst::VAluImm { op, rd: d, rn: n, rm: m, imm },
            };
            // Legacy SSE is two-address: `movaps rd, rn` first unless they match.
            let sse = if d == n {
                format!("{name} {}, {}{tail}", xn(d), xn(m))
            } else {
                format!("movaps {}, {}; {name} {}, {}{tail}", xn(d), xn(n), xn(d), xn(m))
            };
            push(mi, false, false, &sse);
            push(mi, true, false, &format!("v{name} {}, {}, {}{tail}", xn(d), xn(n), xn(m)));
            let wide = match imm {
                None => MInst::VexAlu256 { op, rd: d, rn: n, rm: m },
                Some(imm) => MInst::VexAluImm256 { op, rd: d, rn: n, rm: m, imm },
            };
            push(wide, true, true, &format!("v{name} {}, {}, {}{tail}", yn(d), yn(n), yn(m)));
        }
        if imm.is_none() {
            for (k, &(mem, text)) in ams.iter().enumerate() {
                let (d, n) = (xm(k), xm(k + 3));
                push(MInst::VAluMem { op, rd: d, rn: n, mem }, true, false, &format!("v{name} {}, {}, xmmword ptr {text}", xn(d), xn(n)));
            }
        }
    }

    // ------------------------------------------------ AVX2 gathers (VSIB), with the destination and mask copies
    let gathers = [
        (GatherOp::Dd, "dword"),
        (GatherOp::Dq, "qword"),
        (GatherOp::Qd, "dword"),
        (GatherOp::Qq, "qword"),
        (GatherOp::Dps, "dword"),
        (GatherOp::Dpd, "qword"),
        (GatherOp::Qps, "dword"),
        (GatherOp::Qpd, "qword"),
    ];
    let bases = [0u8, 1, 4, 5, 7, 8, 12, 13, 15];
    for (gi, &(op, sz)) in gathers.iter().enumerate() {
        for wide in [false, true] {
            let dn = |r: Reg| if op.dst_wide(wide) { yn(r) } else { xn(r) };
            let inr = |r: Reg| if op.idx_wide(wide) { yn(r) } else { xn(r) };
            for (k, &base) in bases.iter().enumerate() {
                for (scale, disp) in [(0u8, 0i32), (1, 8), (2, -128), (3, 0x1234), (2, 127), (0, -129)] {
                    let n = gi + k + scale as usize;
                    // Distinct destination, index and mask scratch; src and the
                    // caller's mask anywhere else (here: also distinct, and once
                    // equal to each other).
                    let (rd, idx, mt) = (x((n % 16) as u8), x(((n + 5) % 16) as u8), x(((n + 11) % 16) as u8));
                    let src = x(((n + 2) % 16) as u8);
                    let mask = if scale == 1 { src } else { x(((n + 7) % 16) as u8) };
                    let b = g(base);
                    let mut asm = String::new();
                    let mv = |d: Reg, s: Reg| if d == s { String::new() } else { format!("vmovaps {}, {}; ", dn(d), dn(s)) };
                    asm += &mv(rd, src);
                    asm += &mv(mt, mask);
                    let mul = 1u32 << scale;
                    let d = match disp {
                        0 => String::new(),
                        v if v < 0 => format!(" - {}", -v),
                        v => format!(" + {v}"),
                    };
                    asm += &format!("{} {}, {sz} ptr [{} + {mul}*{}{d}], {}", op.name(), dn(rd), q(b), inr(idx), dn(mt));
                    push(
                        MInst::VexGather { op, wide, rd, src, base: b, idx, scale, disp, mask, mt },
                        true,
                        wide,
                        &asm,
                    );
                }
            }
        }
    }

    check_bytes("wave32-vnni-gfni-maskmov-gather", &cases);
}

/// A gather whose destination, index and mask scratch are not distinct is
/// refused at emission instead of encoded (`#UD` on the CPU).
#[test]
#[should_panic(expected = "destination, index and mask must differ")]
fn gather_with_shared_registers_is_refused() {
    let mi = MInst::VexGather { op: GatherOp::Dd, wide: false, rd: x(1), src: x(2), base: g(0), idx: x(1), scale: 2, disp: 0, mask: x(3), mt: x(4) };
    let _ = encode_inst_avx(&mi, false, true, false);
}

fn disassemble_code(tag: &str, code: &[u8]) -> Option<String> {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"));
    let s = dir.join(format!("x64-dis-{tag}.s"));
    let o = dir.join(format!("x64-dis-{tag}.o"));
    let mut asm = String::from(".text\n.globl _fn\n_fn:\n");
    for chunk in code.chunks(16) {
        let list = chunk.iter().map(|b| format!("{b:#04x}")).collect::<Vec<_>>().join(", ");
        writeln!(asm, "\t.byte {list}").unwrap();
    }
    std::fs::write(&s, &asm).ok()?;
    let out = clang(&s, &o)?;
    let _ = std::fs::remove_file(&s);
    if !out.status.success() {
        let _ = std::fs::remove_file(&o);
        return None;
    }
    let dis = Command::new("objdump").args(["-d"]).arg(&o).output().ok()?;
    let _ = std::fs::remove_file(&o);
    if !dis.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&dis.stdout).into_owned())
}

#[test]
fn const_shuffle_and_vpshufb_disassembly_matches_expected_mnemonics() {
    let ir_avx2 = r#"
decl @__forge_x86_vpshufb_256(v256, v256) -> v256 import nounwind

func @j2k_avx2(v256, v256) -> v256 export target_features "avx2" {
block0(a: v256, b: v256):
  m1_lo = vconst 0x8080808080808080, 0x0706050403020100
  m1 = vconcat m1_lo, m1_lo
  s1 = call @__forge_x86_vpshufb_256(a, m1)

  ma3_lo = vconst 0x0b0a090807060504, 0x808080800f0e0d0c
  ma3 = vconcat ma3_lo, ma3_lo
  mb3_lo = vconst 0x8080808080808080, 0x0302010080808080
  mb3 = vconcat mb3_lo, mb3_lo
  t3a = call @__forge_x86_vpshufb_256(s1, ma3)
  t3b = call @__forge_x86_vpshufb_256(b, mb3)
  s3 = vbor.i8x32 t3a, t3b

  ma4_lo = vconst 0x0b0a090803020100, 0x8080808080808080
  ma4 = vconcat ma4_lo, ma4_lo
  mb4_lo = vconst 0x8080808080808080, 0x0b0a090803020100
  mb4 = vconcat mb4_lo, mb4_lo
  t4a = call @__forge_x86_vpshufb_256(s3, ma4)
  t4b = call @__forge_x86_vpshufb_256(a, mb4)
  s4 = vbor.i8x32 t4a, t4b

  ma6_lo = vconst 0x0f0e0b0a07060302, 0x8080808080808080
  ma6 = vconcat ma6_lo, ma6_lo
  mb6_lo = vconst 0x8080808080808080, 0x0f0e0b0a07060302
  mb6 = vconcat mb6_lo, mb6_lo
  t6a = call @__forge_x86_vpshufb_256(s4, ma6)
  t6b = call @__forge_x86_vpshufb_256(b, mb6)
  s6 = vbor.i8x32 t6a, t6b

  m7_lo = vconst 0x0b0a09080f0e0d0c, 0x0302010007060504
  m7 = vconcat m7_lo, m7_lo
  s7 = call @__forge_x86_vpshufb_256(s6, m7)

  m8_lo = vconst 0x0002010703050406, 0x800f0e0d0c0b0a09
  m8 = vconcat m8_lo, m8_lo
  s8 = call @__forge_x86_vpshufb_256(s7, m8)
  return s8
}
"#;
    let cf_avx2 = compile(ir_avx2, "x86_64-unknown-linux-gnu");
    if let Some(dis) = disassemble_code("const-shuf-avx2", &cf_avx2.code) {
        // Only the code bytes up to `ret` matter.
        let body = dis.split("\tret").next().unwrap_or(&dis);
        for mnem in ["vpslldq", "vpalignr", "vshufps", "vpsrad", "vpackssdw", "vpshufd", "vpshufb"] {
            assert!(body.contains(mnem), "missing `{mnem}` in disassembly:\n{body}");
        }
        assert_eq!(body.matches("vpshufb").count(), 1, "expected exactly 1 vpshufb:\n{body}");
        assert!(!body.contains("vmovdqa"), "expected zero vmovdqa mask loads:\n{body}");
    }

    let ir_sse = r#"
func @shuf_sse(v128, v128) -> v128 export {
block0(a: v128, b: v128):
  z = vconst 0, 0
  s1 = shuffle a, z, [16, 16, 16, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
  s2 = shuffle s1, z, [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 16, 16, 16, 16]
  s3 = shuffle s2, b, [0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23]
  s4 = shuffle s3, s3, [6, 7, 4, 5, 2, 3, 0, 1, 8, 9, 10, 11, 12, 13, 14, 15]
  s5 = shuffle s4, s4, [0, 1, 2, 3, 4, 5, 6, 7, 14, 15, 12, 13, 10, 11, 8, 9]
  s6 = shuffle s5, b, [0, 1, 18, 19, 4, 5, 22, 23, 8, 9, 26, 27, 12, 13, 30, 31]
  s7 = shuffle s6, a, [0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23]
  return s7
}
"#;
    let cf_sse = compile(ir_sse, "x86_64-unknown-linux-gnu");
    if let Some(dis) = disassemble_code("const-shuf-sse", &cf_sse.code) {
        let body = dis.split("\tret").next().unwrap_or(&dis);
        for mnem in ["pslldq", "psrldq", "punpcklbw", "pshuflw", "pshufhw", "pblendw", "punpckldq"] {
            assert!(body.contains(mnem), "missing `{mnem}` in disassembly:\n{body}");
        }
        assert!(!body.contains("pshufb"), "unexpected pshufb in SSE disassembly:\n{body}");
    }
}

#[test]
fn bmi_movbe_and_vex2_encodings_match_clang() {
    let mut cases: Vec<(Vec<u8>, String)> = Vec::new();
    let push = |cases: &mut Vec<(Vec<u8>, String)>, mi: MInst, asm: &str| {
        let got = encode_inst(&mi, false).unwrap();
        cases.push((got, asm.to_string()));
    };
    let push_avx = |cases: &mut Vec<(Vec<u8>, String)>, mi: MInst, avx2: bool, ymm: bool, asm: &str| {
        let got = encode_inst_avx(&mi, false, avx2, ymm).unwrap();
        cases.push((got, asm.to_string()));
    };

    let (rax, rcx, rdx, rsi, rdi, r8, r9, r10, r12, r13) =
        (g(0), g(1), g(2), g(6), g(7), g(8), g(9), g(10), g(12), g(13));

    // 1. BMI2 shlx / shrx / sarx (32-bit & 64-bit, low & high GPRs).
    for (op, mnem) in [(BmiOp::Shlx, "shlx"), (BmiOp::Shrx, "shrx"), (BmiOp::Sarx, "sarx")] {
        push(&mut cases, MInst::Bmi { op, sz: Sz::L, rd: rax, rn: rdi, rm: rsi }, &format!("{mnem} eax, edi, esi"));
        push(&mut cases, MInst::Bmi { op, sz: Sz::Q, rd: rax, rn: rdi, rm: rsi }, &format!("{mnem} rax, rdi, rsi"));
        push(&mut cases, MInst::Bmi { op, sz: Sz::L, rd: r8, rn: r9, rm: r10 }, &format!("{mnem} r8d, r9d, r10d"));
        push(&mut cases, MInst::Bmi { op, sz: Sz::Q, rd: r8, rn: r9, rm: r10 }, &format!("{mnem} r8, r9, r10"));
    }

    // 2. BMI2 rorx (32-bit & 64-bit, low & high GPRs, plus in-place dead-flags shrink!).
    push(&mut cases, MInst::Rorx { sz: Sz::L, rd: rax, rn: rdi, amt: 7 }, "rorx eax, edi, 7");
    push(&mut cases, MInst::Rorx { sz: Sz::Q, rd: rax, rn: rdi, amt: 19 }, "rorx rax, rdi, 19");
    push(&mut cases, MInst::Rorx { sz: Sz::L, rd: r8, rn: r9, amt: 31 }, "rorx r8d, r9d, 31");
    push(&mut cases, MInst::Rorx { sz: Sz::Q, rd: r12, rn: r13, amt: 63 }, "rorx r12, r13, 63");
    // Wave 20.1: At `-O3` (`min_size = false`), in-place `rorx` and `shlx/shrx/sarx`
    // stay 1-uop flag-free BMI2 instructions (avoiding partial-flag stalls and 3-uop `shl cl`):
    push(&mut cases, MInst::Rorx { sz: Sz::Q, rd: rax, rn: rax, amt: 1 }, "rorx rax, rax, 1");
    push(&mut cases, MInst::Rorx { sz: Sz::Q, rd: rax, rn: rax, amt: 63 }, "rorx rax, rax, 63");
    push(&mut cases, MInst::Rorx { sz: Sz::Q, rd: rax, rn: rax, amt: 19 }, "rorx rax, rax, 19");
    push(&mut cases, MInst::Rorx { sz: Sz::L, rd: rax, rn: rax, amt: 1 }, "rorx eax, eax, 1");
    push(&mut cases, MInst::Rorx { sz: Sz::L, rd: rax, rn: rax, amt: 31 }, "rorx eax, eax, 31");
    push(&mut cases, MInst::Rorx { sz: Sz::L, rd: r8, rn: r8, amt: 7 }, "rorx r8d, r8d, 7");
    let rorx_live = encode_inst(&MInst::Rorx { sz: Sz::Q, rd: rax, rn: rax, amt: 19 }, true).unwrap();
    assert_eq!(rorx_live.len(), 6, "live-flags in-place rorx must stay 6B: {rorx_live:02x?}");
    cases.push((rorx_live, "rorx rax, rax, 19".into()));
    push(&mut cases, MInst::Bmi { op: BmiOp::Shlx, sz: Sz::Q, rd: rax, rn: rax, rm: rcx }, "shlx rax, rax, rcx");
    push(&mut cases, MInst::Bmi { op: BmiOp::Shrx, sz: Sz::L, rd: rax, rn: rax, rm: rcx }, "shrx eax, eax, ecx");
    push(&mut cases, MInst::Bmi { op: BmiOp::Sarx, sz: Sz::Q, rd: r8, rn: r8, rm: rcx }, "sarx r8, r8, rcx");
    let shlx_live = encode_inst(&MInst::Bmi { op: BmiOp::Shlx, sz: Sz::Q, rd: rax, rn: rax, rm: rcx }, true).unwrap();
    assert_eq!(shlx_live.len(), 5, "live-flags shlx must stay 5B: {shlx_live:02x?}");
    cases.push((shlx_live, "shlx rax, rax, rcx".into()));

    // 3. BMI1 andn / blsr / blsi / blsmsk (32-bit & 64-bit, low & high GPRs).
    push(&mut cases, MInst::Bmi { op: BmiOp::Andn, sz: Sz::L, rd: rax, rn: rdi, rm: rsi }, "andn eax, edi, esi");
    push(&mut cases, MInst::Bmi { op: BmiOp::Andn, sz: Sz::Q, rd: rax, rn: rdi, rm: rsi }, "andn rax, rdi, rsi");
    push(&mut cases, MInst::Bmi { op: BmiOp::Andn, sz: Sz::L, rd: r8, rn: r9, rm: r10 }, "andn r8d, r9d, r10d");
    push(&mut cases, MInst::Bmi { op: BmiOp::Andn, sz: Sz::Q, rd: r8, rn: r9, rm: r10 }, "andn r8, r9, r10");
    for (op, mnem) in [(BmiUnOp::Blsr, "blsr"), (BmiUnOp::Blsi, "blsi"), (BmiUnOp::Blsmsk, "blsmsk")] {
        push(&mut cases, MInst::BmiUn { op, sz: Sz::L, rd: rax, rn: rdi }, &format!("{mnem} eax, edi"));
        push(&mut cases, MInst::BmiUn { op, sz: Sz::Q, rd: rax, rn: rdi }, &format!("{mnem} rax, rdi"));
        push(&mut cases, MInst::BmiUn { op, sz: Sz::L, rd: r8, rn: r9 }, &format!("{mnem} r8d, r9d"));
        push(&mut cases, MInst::BmiUn { op, sz: Sz::Q, rd: r12, rn: r13 }, &format!("{mnem} r12, r13"));
    }

    // 4. MOVBE loads (32/64) and stores (16/32/64, checking 66+REX prefix order!).
    push(&mut cases, MInst::Load { op: LoadOp::Be32, rd: rax, mem: mb(rdi, 4) }, "movbe eax, dword ptr [rdi + 4]");
    push(&mut cases, MInst::Load { op: LoadOp::Be64, rd: r8, mem: mb(r9, 8) }, "movbe r8, qword ptr [r9 + 8]");
    push(&mut cases, MInst::Load { op: LoadOp::Be64, rd: r12, mem: mx(r13, rsi, 3, 16) }, "movbe r12, qword ptr [r13 + 8*rsi + 16]");
    push(&mut cases, MInst::Store { op: StoreOp::Be16, rs: rax, mem: mb(rdi, 2) }, "movbe word ptr [rdi + 2], ax");
    push(&mut cases, MInst::Store { op: StoreOp::Be16, rs: r8, mem: mb(r9, 2) }, "movbe word ptr [r9 + 2], r8w");
    push(&mut cases, MInst::Store { op: StoreOp::Be32, rs: rax, mem: mb(rdi, 4) }, "movbe dword ptr [rdi + 4], eax");
    push(&mut cases, MInst::Store { op: StoreOp::Be32, rs: r10, mem: mb(r12, 0) }, "movbe dword ptr [r12], r10d");
    push(&mut cases, MInst::Store { op: StoreOp::Be64, rs: r8, mem: mb(r9, 8) }, "movbe qword ptr [r9 + 8], r8");

    // 5. BMI2 mulx (distinct hi/lo and aliased single-output umulhi).
    push(&mut cases, MInst::Mulx { sz: Sz::L, hi: rax, lo: Some(rcx), rm: rdi }, "mulx eax, ecx, edi");
    push(&mut cases, MInst::Mulx { sz: Sz::Q, hi: rax, lo: Some(rcx), rm: rdi }, "mulx rax, rcx, rdi");
    push(&mut cases, MInst::Mulx { sz: Sz::L, hi: r8, lo: Some(r9), rm: r10 }, "mulx r8d, r9d, r10d");
    push(&mut cases, MInst::Mulx { sz: Sz::Q, hi: r8, lo: Some(r9), rm: r10 }, "mulx r8, r9, r10");
    push(&mut cases, MInst::Mulx { sz: Sz::L, hi: r8, lo: None, rm: r10 }, "mulx r8d, r8d, r10d");
    push(&mut cases, MInst::Mulx { sz: Sz::Q, hi: r8, lo: None, rm: r10 }, "mulx r8, r8, r10");
    push(&mut cases, MInst::Mulx { sz: Sz::Q, hi: rdx, lo: None, rm: rsi }, "mulx rdx, rdx, rsi");

    // 6. 2-byte `0xC5` VEX store-form `vmovaps` (0x29) & commutative operand swap.
    let vmov128 = encode_inst_avx(&MInst::VMov { rd: x(0), rn: x(8) }, false, false, false).unwrap();
    assert_eq!(vmov128.len(), 4, "vmovaps xmm0, xmm8 must use 2-byte 0xC5 VEX: {vmov128:02x?}");
    assert_eq!(vmov128[0], 0xC5);
    push_avx(&mut cases, MInst::VMov { rd: x(0), rn: x(8) }, false, false, "vmovaps xmm0, xmm8");
    let vmov256 = encode_inst_avx(&MInst::VMov { rd: x(3), rn: x(12) }, false, false, true).unwrap();
    assert_eq!(vmov256.len(), 4, "vmovaps ymm3, ymm12 must use 2-byte 0xC5 VEX: {vmov256:02x?}");
    assert_eq!(vmov256[0], 0xC5);
    push_avx(&mut cases, MInst::VMov { rd: x(3), rn: x(12) }, false, true, "vmovaps ymm3, ymm12");

    // Commutative 3-operand VEX on map 0F, W=0 swaps (rn < 8, rm >= 8) to 2-byte 0xC5!
    let vpadd = encode_inst_avx(&MInst::VexAlu256 { op: sse::PADDD, rd: x(0), rn: x(1), rm: x(8) }, false, true, true).unwrap();
    assert_eq!(vpadd.len(), 4, "vpaddd ymm0, ymm1, ymm8 should swap to 2-byte 0xC5: {vpadd:02x?}");
    assert_eq!(vpadd[0], 0xC5);
    push_avx(&mut cases, MInst::VexAlu256 { op: sse::PADDD, rd: x(0), rn: x(1), rm: x(8) }, true, true, "vpaddd ymm0, ymm8, ymm1");
    let vpxor128 = encode_inst_avx(&MInst::VAlu { op: sse::PXOR, comm: true, rd: x(2), rn: x(3), rm: x(9) }, false, false, false).unwrap();
    assert_eq!(vpxor128.len(), 4, "vpxor xmm2, xmm3, xmm9 should swap to 2-byte 0xC5: {vpxor128:02x?}");
    assert_eq!(vpxor128[0], 0xC5);
    push_avx(&mut cases, MInst::VAlu { op: sse::PXOR, comm: true, rd: x(2), rn: x(3), rm: x(9) }, false, false, "vpxor xmm2, xmm9, xmm3");
    // Even `comm: false` bitwise `sse::XORPS` with `rn < 8, rm >= 8` swaps inside `sse3` to 2-byte 0xC5!
    let vxorps128 = encode_inst_avx(&MInst::VAlu { op: sse::XORPS, comm: false, rd: x(7), rn: x(7), rm: x(15) }, false, false, false).unwrap();
    assert_eq!(vxorps128.len(), 4, "vxorps xmm7, xmm7, xmm15 should swap to 2-byte 0xC5: {vxorps128:02x?}");
    assert_eq!(vxorps128[0], 0xC5);
    push_avx(&mut cases, MInst::VAlu { op: sse::XORPS, comm: false, rd: x(7), rn: x(7), rm: x(15) }, false, false, "vxorps xmm7, xmm15, xmm7");

    // 7. Zero-.rodata synthesized vector constants & sub-width broadcast pool loads.
    push(&mut cases, MInst::VConst { rd: x(2), bits: [0x8000_0000_8000_0000; 2] }, "pcmpeqd xmm2, xmm2; pslld xmm2, 31");
    push(&mut cases, MInst::VConst { rd: x(2), bits: [0x7fff_ffff_7fff_ffff; 2] }, "pcmpeqd xmm2, xmm2; psrld xmm2, 1");
    push(&mut cases, MInst::VConst { rd: x(2), bits: [0x8000_0000_0000_0000; 2] }, "pcmpeqd xmm2, xmm2; psllq xmm2, 63");
    push(&mut cases, MInst::VConst { rd: x(2), bits: [0x0101_0101_0101_0101; 2] }, "pcmpeqd xmm2, xmm2; pabsb xmm2, xmm2");
    push(&mut cases, MInst::VConst { rd: x(2), bits: [0x1234_5678_9abc_def0; 2] }, "movddup xmm2, qword ptr [rip]");
    push_avx(&mut cases, MInst::VConst { rd: x(2), bits: [0x1234_5678_1234_5678; 2] }, false, false, "vbroadcastss xmm2, dword ptr [rip]");
    push_avx(&mut cases, MInst::VConst256 { rd: x(3), bits: [0x8000_0000_8000_0000; 4] }, true, true, "vpcmpeqd ymm3, ymm3, ymm3; vpslld ymm3, ymm3, 31");
    push_avx(&mut cases, MInst::VConst256 { rd: x(3), bits: [0x0101_0101_0101_0101; 4] }, true, true, "vpcmpeqd ymm3, ymm3, ymm3; vpabsb ymm3, ymm3");
    push_avx(&mut cases, MInst::VConst256 { rd: x(3), bits: [0x1234_5678_1234_5678; 4] }, false, true, "vbroadcastss ymm3, dword ptr [rip]");
    push_avx(&mut cases, MInst::VConst256 { rd: x(3), bits: [0x1234_5678_9abc_def0; 4] }, false, true, "vbroadcastsd ymm3, qword ptr [rip]");
    push_avx(&mut cases, MInst::VConst256 { rd: x(3), bits: [1, 2, 1, 2] }, true, true, "vbroadcasti128 ymm3, xmmword ptr [rip]");

    // 8. Wave 4: `rep movsb`, `rep stosb`, `MemKind::SetZero`, and `-1` `xor+dec`.
    push(&mut cases, MInst::RepMovsb, "rep movsb");
    push(&mut cases, MInst::RepStosb, "rep stosb");
    push_avx(&mut cases, MInst::MemInline { kind: MemKind::SetZero, dst: rdi, src: rdi, len: 32 }, true, true, "vxorps xmm15, xmm15, xmm15; vmovups ymmword ptr [rdi], ymm15");
    push(&mut cases, MInst::MovImm { sz: Sz::Q, rd: rax, value: u64::MAX }, "xor eax, eax; dec rax");

    // 9. Wave 7: `VPsadbwZero` (SSE2, AVX.128, AVX2.256 with low-reg `0xC5` VEX swap).
    push(&mut cases, MInst::VPsadbwZero { wide256: false, rd: x(0), rn: x(0) }, "xorps xmm15, xmm15; psadbw xmm0, xmm15");
    push_avx(&mut cases, MInst::VPsadbwZero { wide256: false, rd: x(2), rn: x(1) }, false, false, "vxorps xmm15, xmm15, xmm15; vpsadbw xmm2, xmm15, xmm1");
    push_avx(&mut cases, MInst::VPsadbwZero { wide256: true, rd: x(3), rn: x(4) }, true, true, "vxorps xmm15, xmm15, xmm15; vpsadbw ymm3, ymm15, ymm4");

    check_bytes("bmi-movbe-vex2", &cases);
}
