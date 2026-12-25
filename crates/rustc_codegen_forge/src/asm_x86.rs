//! x86-64 inline assembly, assembled by the system assembler and emitted in the function ([`inline`]); an assembled wrapper call is the fallback.
use super::*;
use rustc_ast::InlineAsmOptions;
use rustc_target::asm::X86InlineAsmRegClass;
use std::fmt::Write;

const GPRS: [&str; 16] = [
    "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12", "r13",
    "r14", "r15",
];
const GPR32: [&str; 8] = ["eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi"];
const GPR16: [&str; 8] = ["ax", "cx", "dx", "bx", "sp", "bp", "si", "di"];
const GPR8: [&str; 8] = ["al", "cl", "dl", "bl", "spl", "bpl", "sil", "dil"];
// Caller saved first; RSP and RBP are the frame's; R11 is last because the x86-64
// backend stages it through a stack slot when used in place.
const POOL: [u32; 14] = [10, 8, 9, 1, 6, 7, 0, 2, 3, 12, 13, 14, 15, 11];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VecWidth {
    Xmm,
    Ymm,
    Zmm,
}
impl VecWidth {
    fn bytes(self) -> usize {
        match self {
            Self::Xmm => 16,
            Self::Ymm => 32,
            Self::Zmm => 64,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RegKind {
    Gpr { byte: bool },
    Vec(VecWidth),
    /// AVX-512 opmask `k1..k7`, staged with `kmovq` when the function has
    /// AVX-512BW (`wide`: rustc admits 32- and 64-bit `kreg` values only then)
    /// and `kmovw` otherwise. Volatile on SysV and Win64.
    Mask { wide: bool },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Reg {
    kind: RegKind,
    n: u32,
}
impl Reg {
    fn is_vector(self) -> bool {
        matches!(self.kind, RegKind::Vec(_))
    }
    fn is_gpr(self) -> bool {
        matches!(self.kind, RegKind::Gpr { .. })
    }
    /// The allocation bank (vector or not) and bit: opmasks take bits `16..23`
    /// of the general register bank.
    fn bit(self) -> (bool, u32) {
        match self.kind {
            RegKind::Mask { .. } => (false, 16 + self.n),
            _ => (self.is_vector(), self.n),
        }
    }
    /// True for YMM/ZMM registers and upper AVX-512 registers (`16..31`).
    fn is_wide_vector(self) -> bool {
        matches!(self.kind, RegKind::Vec(VecWidth::Ymm | VecWidth::Zmm))
            || (self.is_vector() && self.n >= 16)
    }
    /// Vector load/store width used by the out-of-line wrapper.
    /// Upper registers `16..31` use 512-bit `vmovdqu64` (AVX-512F baseline, no AVX-512VL needed).
    fn transfer_width(self) -> Option<VecWidth> {
        match self.kind {
            RegKind::Gpr { .. } | RegKind::Mask { .. } => None,
            RegKind::Vec(_) if self.n >= 16 => Some(VecWidth::Zmm),
            RegKind::Vec(w) => Some(w),
        }
    }
    /// The `kmov` suffix and memory size that stage an opmask operand.
    fn kmov(self) -> Option<(char, &'static str)> {
        match self.kind {
            RegKind::Mask { wide: true } => Some(('q', "qword")),
            RegKind::Mask { wide: false } => Some(('w', "word")),
            _ => None,
        }
    }
    fn transfer_bytes(self) -> usize {
        self.transfer_width().map_or(8, VecWidth::bytes)
    }
    fn slot_bytes(self) -> usize {
        self.transfer_width().map_or(16, VecWidth::bytes)
    }
    fn class(self) -> Class {
        if self.is_vector() { Class::Vreg } else { Class::Gpr }
    }
    fn name(self, modifier: Option<char>) -> Option<String> {
        match self.kind {
            RegKind::Mask { .. } => modifier.is_none().then(|| format!("k{}", self.n)),
            RegKind::Vec(width) => {
                let prefix = match modifier {
                    None => match width {
                        VecWidth::Xmm => "xmm",
                        VecWidth::Ymm => "ymm",
                        VecWidth::Zmm => "zmm",
                    },
                    Some('x') => "xmm",
                    Some('y') => "ymm",
                    Some('z') => "zmm",
                    _ => return None,
                };
                Some(format!("{prefix}{}", self.n))
            }
            RegKind::Gpr { byte } => {
                let n = self.n as usize;
                Some(
                    match modifier.unwrap_or(if byte { 'l' } else { 'r' }) {
                        'r' => GPRS[n].into(),
                        'e' if n < 8 => GPR32[n].into(),
                        'e' => format!("r{n}d"),
                        'x' if n < 8 => GPR16[n].into(),
                        'x' => format!("r{n}w"),
                        'l' if n < 8 => GPR8[n].into(),
                        'l' => format!("r{n}b"),
                        'h' if n < 4 => ["ah", "ch", "dh", "bh"][n].into(),
                        _ => return None,
                    },
                )
            }
        }
    }
}
fn explicit(name: &str) -> Option<Reg> {
    for (prefix, width) in [("xmm", VecWidth::Xmm), ("ymm", VecWidth::Ymm), ("zmm", VecWidth::Zmm)] {
        if let Some(n) = name.strip_prefix(prefix).and_then(|s| parse_reg_index(s, 32)) {
            return Some(Reg {
                kind: RegKind::Vec(width),
                n,
            });
        }
    }
    // `k0` is not an operand register (rustc's `kreg0`): only a clobber.
    if let Some(n) = name.strip_prefix('k').and_then(|s| parse_reg_index(s, 8)) {
        return (n != 0).then_some(Reg { kind: RegKind::Mask { wide: false }, n });
    }
    for n in 0..16 {
        let r = Reg {
            kind: RegKind::Gpr { byte: false },
            n,
        };
        if ['r', 'e', 'x', 'l']
            .iter()
            .any(|&m| r.name(Some(m)).as_deref() == Some(name))
        {
            return (n != 4 && n != 5).then_some(r);
        }
    }
    None
}
fn parse_reg_index(s: &str, limit: u32) -> Option<u32> {
    (!s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
        .then(|| s.parse::<u32>().ok())
        .flatten()
        .filter(|&n| n < limit)
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Clobber {
    /// Tracked in `ops` (and `used` masks): GPR `0..15` or XMM `0..15`.
    Tracked(Reg),
    /// Upper vector register `16..31`: volatile on SysV & Win64 (not tracked in `ops`),
    /// but still occupies bit `n` in the vector `used` masks during allocation.
    UpperVec(u32),
    /// Opmask `k0..7`: volatile and never live across a Forge instruction, so
    /// only `kreg` operands of the same block must avoid it.
    Mask(u32),
    /// Volatile register not tracked by Forge's x86-64 allocator (`st(0..7)`, `mm0..7`, `tmm0..7`).
    Ignored,
}
/// Resolve an explicit register name for a clobber (`Out { place: None }`).
/// Wide vector clobbers on `0..15` (including from `clobber_abi`) alias `xmm0..15`
/// without forcing AVX/AVX-512 save/restore or `vzeroupper`.
fn explicit_clobber(name: &str) -> Option<Clobber> {
    if let Some(n) = name.strip_prefix('k').and_then(|s| parse_reg_index(s, 8)) {
        return Some(Clobber::Mask(n));
    }
    if let Some(r) = explicit(name) {
        return Some(match r.kind {
            RegKind::Vec(_) if r.n < 16 => Clobber::Tracked(Reg {
                kind: RegKind::Vec(VecWidth::Xmm),
                n: r.n,
            }),
            RegKind::Vec(_) => Clobber::UpperVec(r.n),
            RegKind::Gpr { .. } => Clobber::Tracked(r),
            RegKind::Mask { .. } => Clobber::Mask(r.n),
        });
    }
    if let Some(n) = ["ah", "ch", "dh", "bh"].iter().position(|&r| r == name) {
        return Some(Clobber::Tracked(Reg {
            kind: RegKind::Gpr { byte: false },
            n: n as u32,
        }));
    }
    if name
        .strip_prefix("st(")
        .and_then(|s| s.strip_suffix(')'))
        .and_then(|s| parse_reg_index(s, 8))
        .is_some()
    {
        return Some(Clobber::Ignored);
    }
    if ["mm", "tmm"]
        .iter()
        .any(|p| name.strip_prefix(p).and_then(|s| parse_reg_index(s, 8)).is_some())
    {
        return Some(Clobber::Ignored);
    }
    None
}
#[derive(Clone, Debug, PartialEq)]
enum Op {
    Reg(Reg),
    Text(String),
    Ignored,
}
#[derive(Clone, Copy)]
struct Pending {
    idx: usize,
    kind: RegKind,
    abcd: bool,
    early: bool,
    late: bool,
}
fn mark_used_idx(vector: bool, n: u32, early: bool, late: bool, early_used: &mut [u32; 2], late_used: &mut [u32; 2]) {
    let bit = 1u32 << n;
    if early {
        early_used[vector as usize] |= bit;
    }
    if late {
        late_used[vector as usize] |= bit;
    }
}
fn mark_used(reg: Reg, early: bool, late: bool, early_used: &mut [u32; 2], late_used: &mut [u32; 2]) {
    let (vector, n) = reg.bit();
    mark_used_idx(vector, n, early, late, early_used, late_used);
}
fn allocate_pending(
    ops: &mut [Op],
    mut pending: Vec<Pending>,
    mut early_used: [u32; 2],
    mut late_used: [u32; 2],
) -> bool {
    // Allocate narrower classes first (so 16-register ymm_reg/xmm_reg operands don't starve
    // behind 32-register zmm_reg operands), then operands live across both phases.
    pending.sort_by_key(|p| (p.kind == RegKind::Vec(VecWidth::Zmm), !(p.early && p.late), !p.abcd));
    for p in pending {
        let pool: Vec<u32> = match p.kind {
            RegKind::Vec(VecWidth::Zmm) => (0..32).collect(),
            RegKind::Vec(VecWidth::Ymm) => (0..16).collect(),
            RegKind::Vec(VecWidth::Xmm) => (0..16).collect(),
            RegKind::Gpr { .. } => POOL.into_iter().filter(|n| !p.abcd || *n < 4).collect(),
            RegKind::Mask { .. } => (17..24).collect(),
        };
        let v = matches!(p.kind, RegKind::Vec(_)) as usize;
        let conflict = (if p.early { early_used[v] } else { 0 })
            | (if p.late { late_used[v] } else { 0 });
        let both = early_used[v] | late_used[v];
        let Some(n) = pool
            .iter()
            .copied()
            .find(|n| both & (1u32 << n) == 0)
            .or_else(|| pool.into_iter().find(|n| conflict & (1u32 << n) == 0))
        else {
            return false;
        };
        let n = if matches!(p.kind, RegKind::Mask { .. }) { n - 16 } else { n };
        let reg = Reg { kind: p.kind, n };
        mark_used(reg, p.early, p.late, &mut early_used, &mut late_used);
        ops[p.idx] = Op::Reg(reg);
    }
    true
}

/// Byte offsets of each operand's slot in the wrapper's buffer, plus total buffer size.
/// Operands that are neither inputs nor outputs (clobbers, consts, syms) take 0 bytes.
/// The wrapper uses unaligned moves (`movdqu`/`vmovdqu`/`vmovdqu64`), so 16-byte buffer
/// alignment is sufficient and avoids over-aligned frame realignment in callers.
fn buffer_layout(ops: &[Op], inputs: &[bool], outputs: &[bool]) -> (Vec<usize>, usize) {
    let mut offs = vec![0usize; ops.len()];
    let mut size = 0usize;
    for (i, op) in ops.iter().enumerate() {
        let Op::Reg(r) = op else { continue };
        if !inputs[i] && !outputs[i] {
            continue;
        }
        let slot = r.slot_bytes();
        size = size.next_multiple_of(slot);
        offs[i] = size;
        size += slot;
    }
    (offs, size.max(16))
}

/// The `label` operands of a block: how many, and the target's prefix of
/// assembler-local labels.
#[derive(Clone, Copy)]
struct Exits {
    labels: usize,
    local: &'static str,
}

impl Exits {
    #[cfg(test)]
    const NONE: Exits = Exits { labels: 0, local: ".L" };
}

/// Render the wrapper independently of rustc so register preservation and
/// input/output staging can be tested directly. With `label` operands it
/// returns in rax which one the code jumped to (see `exit_stubs`), recorded
/// in its frame: the code keeps every register.
fn wrapper(body: &str, ops: &[Op], inputs: &[bool], outputs: &[bool], att: bool, win64: bool, exits: Exits) -> String {
    let buffer = if win64 { "rcx" } else { "rdi" };
    let (buf_offs, _) = buffer_layout(ops, inputs, outputs);
    let any_wide_vec = ops.iter().any(|o| matches!(o, Op::Reg(r) if r.is_wide_vector()));
    let preserved: &[u32] = if win64 { &[3, 6, 7, 12, 13, 14, 15] } else { &[3, 12, 13, 14, 15] };
    let saved: Vec<u32> = preserved.iter().copied()
        .filter(|n| {
            ops.iter()
                .any(|o| matches!(o, Op::Reg(r) if r.is_gpr() && r.n == *n))
        })
        .collect();
    // Buffer pointer at -8, callee saves from -16, then output staging.
    let vectors: Vec<_> = (6..16)
        .filter(|n| win64 && ops.iter().any(|op| matches!(op, Op::Reg(r) if r.is_vector() && r.n == *n)))
        .collect();
    let gp_end = 16 + 8 * saved.len();
    let vec_base = gp_end.next_multiple_of(16);
    let staging = if vectors.is_empty() { gp_end } else { vec_base + 16 * vectors.len() };
    let mut stage_cursor = staging;
    let mut stage_offs = vec![0usize; ops.len()];
    for (i, op) in ops.iter().enumerate() {
        let Op::Reg(r) = op else { continue };
        if !outputs[i] {
            continue;
        }
        stage_cursor += r.slot_bytes();
        stage_offs[i] = stage_cursor;
    }
    let selector = (exits.labels > 0).then(|| {
        stage_cursor += 8;
        stage_cursor
    });
    let shadow = if win64 { 32 } else { 0 };
    let frame = (stage_cursor + shadow).next_multiple_of(16);
    let mut w = if win64 {
        format!("\t.intel_syntax noprefix\n\tpush rbp\n\t.seh_pushreg rbp\n\tmov rbp, rsp\n\tsub rsp, {frame}\n\t.seh_stackalloc {frame}\n")
    } else {
        format!("\t.intel_syntax noprefix\n\t.cfi_startproc\n\tpush rbp\n\t.cfi_def_cfa_offset 16\n\t.cfi_offset rbp, -16\n\tmov rbp, rsp\n\t.cfi_def_cfa_register rbp\n\tsub rsp, {frame}\n")
    };
    for (k, n) in saved.iter().enumerate() {
        let off = 16 + 8 * k;
        let reg = GPRS[*n as usize];
        let _ = writeln!(w, "\tmov qword ptr [rbp - {off}], {reg}");
        if win64 {
            let _ = writeln!(w, "\t.seh_savereg {reg}, {}", frame - off);
        } else {
            let _ = writeln!(w, "\t.cfi_offset {reg}, -{}", off + 16);
        }
    }
    for (k, n) in vectors.iter().enumerate() {
        let off = vec_base + 16 * (k + 1);
        let _ = writeln!(w, "\tmovdqu xmmword ptr [rbp - {off}], xmm{n}\n\t.seh_savexmm xmm{n}, {}", frame - off);
    }
    if win64 { w.push_str("\t.seh_endprologue\n"); }
    let _ = writeln!(w, "\tmov qword ptr [rbp - 8], {buffer}");
    // Load the input that overwrites the buffer register last.
    for last in [false, true] {
        for (i, op) in ops.iter().enumerate() {
            let Op::Reg(r) = op else { continue };
            if !inputs[i] || (r.is_gpr() && GPRS[r.n as usize] == buffer) != last {
                continue;
            }
            let off = buf_offs[i];
            if let Some((k, size)) = r.kmov() {
                let _ = writeln!(w, "\tkmov{k} k{}, {size} ptr [{buffer} + {off}]", r.n);
                continue;
            }
            match r.transfer_width() {
                None => {
                    let _ = writeln!(w, "\tmov {}, qword ptr [{buffer} + {off}]", GPRS[r.n as usize]);
                }
                Some(VecWidth::Xmm) => {
                    let _ = writeln!(w, "\tmovdqu xmm{}, xmmword ptr [{buffer} + {off}]", r.n);
                }
                Some(VecWidth::Ymm) => {
                    let _ = writeln!(w, "\tvmovdqu ymm{}, ymmword ptr [{buffer} + {off}]", r.n);
                }
                Some(VecWidth::Zmm) => {
                    let _ = writeln!(w, "\tvmovdqu64 zmm{}, zmmword ptr [{buffer} + {off}]", r.n);
                }
            }
        }
    }
    if att {
        w.push_str("\t.att_syntax prefix\n");
    }
    w.push_str(body);
    w.push_str("\n\t.intel_syntax noprefix\n");
    if let Some(off) = selector {
        w.push_str(&exit_stubs(exits.local, exits.labels, "jmp", |k| format!("\tmov qword ptr [rbp - {off}], {k}\n")));
    }
    // Save ALL outputs before borrowing a register to reload the buffer.
    for (i, op) in ops.iter().enumerate() {
        let Op::Reg(r) = op else { continue };
        if !outputs[i] {
            continue;
        }
        let off = stage_offs[i];
        if let Some((k, size)) = r.kmov() {
            let _ = writeln!(w, "\tkmov{k} {size} ptr [rbp - {off}], k{}", r.n);
            continue;
        }
        match r.transfer_width() {
            None => {
                let _ = writeln!(w, "\tmov qword ptr [rbp - {off}], {}", GPRS[r.n as usize]);
            }
            Some(VecWidth::Xmm) => {
                let _ = writeln!(w, "\tmovdqu xmmword ptr [rbp - {off}], xmm{}", r.n);
            }
            Some(VecWidth::Ymm) => {
                let _ = writeln!(w, "\tvmovdqu ymmword ptr [rbp - {off}], ymm{}", r.n);
            }
            Some(VecWidth::Zmm) => {
                let _ = writeln!(w, "\tvmovdqu64 zmmword ptr [rbp - {off}], zmm{}", r.n);
            }
        }
    }
    if outputs.iter().any(|o| *o) {
        w.push_str("\tmov rax, qword ptr [rbp - 8]\n");
        for (i, op) in ops.iter().enumerate() {
            let Op::Reg(r) = op else { continue };
            if !outputs[i] {
                continue;
            }
            let off = stage_offs[i];
            let buf_off = buf_offs[i];
            for part in 0..(r.transfer_bytes() / 8) {
                let _ = writeln!(
                    w,
                    "\tmov rdx, qword ptr [rbp - {}]\n\tmov qword ptr [rax + {}], rdx",
                    off - 8 * part,
                    buf_off + 8 * part
                );
            }
        }
    }
    // Clear upper YMM/ZMM state before legacy SSE restores (Win64 xmm6..15) or return.
    if any_wide_vec {
        w.push_str("\tvzeroupper\n");
    }
    for (k, n) in vectors.iter().enumerate() {
        let off = vec_base + 16 * (k + 1);
        let _ = writeln!(w, "\tmovdqu xmm{n}, xmmword ptr [rbp - {off}]");
    }
    for (k, n) in saved.iter().enumerate().rev() {
        let reg = GPRS[*n as usize];
        let _ = writeln!(w, "\tmov {reg}, qword ptr [rbp - {}]", 16 + 8 * k);
        if !win64 { let _ = writeln!(w, "\t.cfi_restore {reg}"); }
    }
    if let Some(off) = selector {
        let _ = writeln!(w, "\tmov rax, qword ptr [rbp - {off}]");
    }
    if win64 {
        let _ = writeln!(w, "\tadd rsp, {frame}\n\tpop rbp\n\tret\n\t.att_syntax prefix");
    } else {
        w.push_str("\tmov rsp, rbp\n\tpop rbp\n\t.cfi_def_cfa rsp, 8\n\t.cfi_restore rbp\n\tret\n\t.cfi_endproc\n\t.att_syntax prefix\n");
    }
    w
}

/// A Win64 helper in its own `discard` COMDAT, with its unwind records.
/// For MSVC (assembled by clang) the COMDAT is named after the helper: clang
/// then makes `.pdata` / `.xdata` associative to it, so they go when the
/// linker keeps another object's copy. With `.linkonce` they are plain
/// sections, which lld-link refuses ("relocation against symbol in discarded
/// section"). GNU as only takes `.linkonce`.
fn coff_wrapper(sym: &str, body: &str, msvc: bool) -> String {
    let section = if msvc {
        format!("\t.section .text${sym},\"xr\",discard,{sym}\n")
    } else {
        format!("\t.section .text${sym},\"xr\"\n\t.linkonce discard\n")
    };
    format!("{section}\t.globl {sym}\n\t.p2align 4\n\t.seh_proc {sym}\n{sym}:\n{body}\n\t.seh_endproc\n")
}

pub(crate) fn codegen<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    template: &[InlineAsmTemplatePiece],
    operands: &[InlineAsmOperand<'tcx>],
    options: InlineAsmOptions,
    span: rustc_span::Span,
    allow_wrapper: bool,
) -> Option<Emitted> {
    if fx.tcx.sess.target.arch != rustc_target::spec::Arch::X86_64 {
        return None;
    }
    let darwin = fx.tcx.sess.target.is_like_darwin;
    let win64 = crate::is_win64(&fx.tcx.sess.target);
    let elf = fx.tcx.sess.target.binary_format == rustc_target::spec::BinaryFormat::Elf;
    if !darwin && !win64 && !elf {
        return None;
    }
    let mut exits = Exits { labels: 0, local: local_label_prefix(darwin) };
    let mut early_used = [0u32; 2];
    let mut late_used = [0u32; 2];
    let mut ops = Vec::new();
    let mut pending = Vec::new();
    let mut syms = Vec::new();
    for (i, op) in operands.iter().enumerate() {
        let (early, late) = match op {
            InlineAsmOperand::In { .. } => (true, false),
            InlineAsmOperand::Out { late: true, .. } => (false, true),
            InlineAsmOperand::Out { late: false, .. } | InlineAsmOperand::InOut { .. } => {
                (true, true)
            }
            _ => (false, false),
        };
        let parsed = match op {
            InlineAsmOperand::In { reg, .. }
            | InlineAsmOperand::Out { reg, .. }
            | InlineAsmOperand::InOut { reg, .. } => match reg {
                InlineAsmRegOrRegClass::RegClass(InlineAsmRegClass::X86(c)) => {
                    let (kind, abcd) = match c {
                        X86InlineAsmRegClass::reg => (RegKind::Gpr { byte: false }, false),
                        X86InlineAsmRegClass::reg_abcd => (RegKind::Gpr { byte: false }, true),
                        X86InlineAsmRegClass::reg_byte => (RegKind::Gpr { byte: true }, false),
                        X86InlineAsmRegClass::xmm_reg => (RegKind::Vec(VecWidth::Xmm), false),
                        X86InlineAsmRegClass::ymm_reg => (RegKind::Vec(VecWidth::Ymm), false),
                        X86InlineAsmRegClass::zmm_reg => (RegKind::Vec(VecWidth::Zmm), false),
                        X86InlineAsmRegClass::kreg => (RegKind::Mask { wide: false }, false),
                        _ => return None,
                    };
                    pending.push(Pending {
                        idx: i,
                        kind,
                        abcd,
                        early,
                        late,
                    });
                    Op::Ignored
                }
                InlineAsmRegOrRegClass::Reg(r) => {
                    if matches!(op, InlineAsmOperand::Out { place: None, .. }) {
                        match explicit_clobber(&r.name()) {
                            Some(Clobber::Tracked(reg)) => {
                                mark_used(reg, early, late, &mut early_used, &mut late_used);
                                Op::Reg(reg)
                            }
                            Some(Clobber::UpperVec(n)) => {
                                mark_used_idx(true, n, early, late, &mut early_used, &mut late_used);
                                Op::Ignored
                            }
                            Some(Clobber::Mask(n)) => {
                                mark_used_idx(false, 16 + n, early, late, &mut early_used, &mut late_used);
                                Op::Ignored
                            }
                            Some(Clobber::Ignored) => Op::Ignored,
                            None => return None,
                        }
                    } else {
                        let reg = explicit(&r.name())?;
                        mark_used(reg, early, late, &mut early_used, &mut late_used);
                        Op::Reg(reg)
                    }
                }
                _ => return None,
            },
            InlineAsmOperand::Const { value } => match crate::asm::const_operand_text(fx, value)? {
                ConstText::Int(text) => Op::Text(text),
                ConstText::Addr { target, offset } => {
                    let sym = inline::Sym::new(fx.tcx, target, darwin);
                    let text = symbol_text(&sym.name, offset, darwin);
                    syms.push(sym);
                    Op::Text(text)
                }
            },
            InlineAsmOperand::SymFn { value } => {
                let sym = inline::Sym::new(fx.tcx, SymTarget::Fn(sym_fn(fx, value)?), darwin);
                let text = symbol_text(&sym.name, 0, darwin);
                syms.push(sym);
                Op::Text(text)
            }
            InlineAsmOperand::SymStatic { def_id } => {
                // Only ELF exposes thread-local storage under the static's own name.
                if fx.tcx.is_thread_local_static(*def_id) && !elf {
                    return None;
                }
                let sym = inline::Sym::new(fx.tcx, SymTarget::Static(*def_id), darwin);
                let text = symbol_text(&sym.name, 0, darwin);
                syms.push(sym);
                Op::Text(text)
            }
            InlineAsmOperand::Label { .. } => {
                exits.labels += 1;
                Op::Text(exit_label(exits.local, exits.labels))
            }
        };
        ops.push(parsed);
    }
    if !allocate_pending(&mut ops, pending, early_used, late_used) {
        return None;
    }
    let wide_masks = crate::simd::has_x86_feature(fx, "avx512bw");
    for op in &mut ops {
        if let Op::Reg(Reg { kind: RegKind::Mask { wide }, .. }) = op {
            *wide = wide_masks;
        }
    }
    let att = options.contains(InlineAsmOptions::ATT_SYNTAX);
    let mut body = String::new();
    for piece in template {
        match piece {
            InlineAsmTemplatePiece::String(s) => body.push_str(s),
            InlineAsmTemplatePiece::Placeholder {
                operand_idx,
                modifier,
                ..
            } => match &ops[*operand_idx] {
                Op::Reg(r) => {
                    let name = r.name(*modifier)?;
                    if att {
                        body.push('%');
                    }
                    body.push_str(&name);
                }
                Op::Text(t) => body.push_str(t),
                Op::Ignored => return None,
            },
        }
    }
    let inputs: Vec<_> = operands
        .iter()
        .map(|o| {
            matches!(
                o,
                InlineAsmOperand::In { .. } | InlineAsmOperand::InOut { .. }
            )
        })
        .collect();
    let outputs: Vec<_> = operands
        .iter()
        .map(|o| {
            matches!(
                o,
                InlineAsmOperand::Out { place: Some(_), .. }
                    | InlineAsmOperand::InOut {
                        out_place: Some(_),
                        ..
                    }
            )
        })
        .collect();
    // std's Windows fast-fail template spells the immediate with LLVM's
    // dollar escaping. GAS Intel syntax takes the unprefixed immediate.
    if win64 && !att && body.trim() == "int $$0x29" {
        body = "int 0x29".into();
    }
    let in_place = inline::codegen(fx, &body, att, &ops, operands, options, &syms, exits);
    let reason = match in_place {
        inline::Outcome::Inlined(selector) => return Some(Emitted { selector }),
        inline::Outcome::Failed => return None,
        inline::Outcome::OutOfLine(_) if !allow_wrapper => return None,
        inline::Outcome::OutOfLine(reason) => reason,
    };
    // Out of line, `rsp`, `rbp` and the current address would be the wrapper's.
    if inline::reads_frame(&body) {
        fx.tcx.dcx().span_fatal(
            span,
            format!("rustc_codegen_forge cannot emit this `asm!` in place ({reason}), and it reads rsp, rbp or a rip-relative address that a wrapper function would change"),
        );
    }
    for s in &syms {
        fx.mcx.asm_syms.push(s.name.clone());
    }
    let w = wrapper(&body, &ops, &inputs, &outputs, att, win64, exits);
    let may_unwind = options.contains(InlineAsmOptions::MAY_UNWIND);
    let name = super::out_of_line_wrapper_name(
        if may_unwind { "__forge_asm_x86_unwind_" } else { "__forge_asm_x86_" },
        &w,
        fx.tcx.stable_crate_id(rustc_hir::def_id::LOCAL_CRATE).as_u64(),
    );
    let w = unique_exit_labels(&w, &name);
    let sym = if darwin {
        format!("_{name}")
    } else {
        name.clone()
    };
    let text = if win64 {
        coff_wrapper(&sym, &w, fx.tcx.sess.target.is_like_msvc)
    } else if darwin {
        format!(
            "\t.section __TEXT,__text,regular,pure_instructions\n\t.globl {sym}\n\t.private_extern {sym}\n\t.weak_definition {sym}\n\t.p2align 4\n{sym}:\n{w}"
        )
    } else {
        format!(
            "\t.section .text.{sym},\"axG\",@progbits,{sym},comdat\n\t.weak {sym}\n\t.hidden {sym}\n\t.type {sym},@function\n\t.p2align 4\n{sym}:\n{w}\t.size {sym}, .-{sym}\n"
        )
    };
    enum OutKind {
        Scalar(Type),
        WideVec,
    }
    let (buf_offs, buf_size) = buffer_layout(&ops, &inputs, &outputs);
    let buf = fx.create_stack_slot(buf_size as u32, 16);
    let mut outs = Vec::new();
    for (i, op) in operands.iter().enumerate() {
        let Op::Reg(r) = ops[i] else { continue };
        let (input, output) = match op {
            InlineAsmOperand::In { value, .. } => (Some(value), None),
            InlineAsmOperand::InOut {
                in_value,
                out_place,
                ..
            } => (Some(in_value), *out_place),
            InlineAsmOperand::Out { place, .. } => (None, *place),
            _ => (None, None),
        };
        let slot = buf.offset_i64(fx, buf_offs[i] as i64);
        if let Some(value) = input {
            let v = codegen_operand(fx, value);
            let layout = v.layout();
            let bytes = layout.size.bytes();
            if let Some(width) = r.transfer_width() {
                let width_bytes = width.bytes() as u64;
                if bytes > width_bytes {
                    return None;
                }
                if bytes > 16 {
                    if !matches!(bytes, 32 | 64)
                        || !matches!(layout.backend_repr, BackendRepr::SimdVector { .. })
                    {
                        return None;
                    }
                    let (src_ptr, _) = v.force_stack(fx);
                    fx.emit_memcpy(slot, src_ptr, bytes, layout.align.bytes().min(16));
                    if bytes < width_bytes {
                        let z = zero(fx, Type::V128);
                        let mut off = bytes;
                        while off < width_bytes {
                            slot.offset_i64(fx, off as i64)
                                .store(fx, z, forge_ir::MemFlags::default());
                            off += 16;
                        }
                    }
                } else {
                    let (carrier, v) = to_carrier(fx, v, Class::Vreg)?;
                    if carrier != Type::V128 || width_bytes > 16 {
                        let z = zero(fx, Type::V128);
                        let mut off = if carrier == Type::V128 { 16 } else { 0 };
                        while off < width_bytes {
                            slot.offset_i64(fx, off as i64)
                                .store(fx, z, forge_ir::MemFlags::default());
                            off += 16;
                        }
                    }
                    slot.store(fx, v, forge_ir::MemFlags::default());
                }
            } else {
                let (carrier, mut v) = to_carrier(fx, v, Class::Gpr)?;
                if carrier != Type::I64 {
                    v = fx.bcx.int_cast(v, Type::I64, false);
                }
                slot.store(fx, v, forge_ir::MemFlags::default());
            }
        }
        if let Some(place) = output {
            let place = codegen_place(fx, place);
            let layout = place.layout();
            let bytes = layout.size.bytes();
            let out_kind = if let Some(width) = r.transfer_width() {
                let width_bytes = width.bytes() as u64;
                if bytes > width_bytes {
                    return None;
                }
                if bytes > 16 {
                    if !matches!(bytes, 32 | 64)
                        || !matches!(layout.backend_repr, BackendRepr::SimdVector { .. })
                    {
                        return None;
                    }
                    OutKind::WideVec
                } else {
                    let carrier = carrier_of(fx, layout, Class::Vreg)?;
                    OutKind::Scalar(carrier)
                }
            } else {
                let carrier = carrier_of(fx, layout, Class::Gpr)?;
                OutKind::Scalar(carrier)
            };
            outs.push((i, out_kind, place));
        }
    }
    if !fx.mcx.asm.iter().any(|(n, _)| *n == name) {
        fx.mcx.asm.push((name.clone(), text));
    }
    let addr = buf.get_addr(fx);
    let selector = call_wrapper(fx, &name, addr, exits.labels > 0, may_unwind);
    for (i, out_kind, place) in outs {
        let slot = buf.offset_i64(fx, buf_offs[i] as i64);
        match out_kind {
            OutKind::Scalar(carrier) => {
                let v = slot.load(fx, carrier, forge_ir::MemFlags::default());
                let v = from_carrier(fx, v, place.layout());
                place.write_cvalue(fx, CValue::by_val(v, place.layout()));
            }
            OutKind::WideVec => {
                place.write_cvalue(fx, CValue::by_ref(slot, place.layout()));
            }
        }
    }
    Some(Emitted { selector })
}

#[path = "asm_x86_inline.rs"]
pub(super) mod inline;

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn win64_helpers_live_in_a_discard_comdat() {
        let msvc = coff_wrapper("__forge_asm_x86_1", "\tret", true);
        assert!(msvc.starts_with("\t.section .text$__forge_asm_x86_1,\"xr\",discard,__forge_asm_x86_1\n"), "{msvc}");
        assert!(!msvc.contains(".linkonce"), "{msvc}");
        let gnu = coff_wrapper("__forge_asm_x86_1", "\tret", false);
        assert!(gnu.starts_with("\t.section .text$__forge_asm_x86_1,\"xr\"\n\t.linkonce discard\n"), "{gnu}");
        for text in [msvc, gnu] {
            assert!(text.contains("\t.seh_proc __forge_asm_x86_1\n__forge_asm_x86_1:\n\tret\n\t.seh_endproc\n"), "{text}");
        }
    }
    #[test]
    fn register_aliases_and_modifiers() {
        assert_eq!(explicit("ax"), explicit("eax"));
        assert_eq!(explicit("dx"), explicit("rdx"));
        assert_eq!(
            explicit("r11").unwrap().name(Some('e')).as_deref(),
            Some("r11d")
        );
        assert_eq!(
            explicit("cx").unwrap().name(Some('h')).as_deref(),
            Some("ch")
        );
        assert!(explicit("r12").unwrap().name(Some('h')).is_none());
        assert!(explicit("rsp").is_none() && explicit("rbp").is_none());
        assert!(explicit("ah").is_none());
        // Vector register classes and modifiers (:x, :y, :z, default).
        for (name, def, x, y, z) in [
            ("xmm3", "xmm3", "xmm3", "ymm3", "zmm3"),
            ("ymm7", "ymm7", "xmm7", "ymm7", "zmm7"),
            ("zmm0", "zmm0", "xmm0", "ymm0", "zmm0"),
            ("zmm23", "zmm23", "xmm23", "ymm23", "zmm23"),
        ] {
            let r = explicit(name).unwrap();
            assert_eq!(r.name(None).as_deref(), Some(def));
            assert_eq!(r.name(Some('x')).as_deref(), Some(x));
            assert_eq!(r.name(Some('y')).as_deref(), Some(y));
            assert_eq!(r.name(Some('z')).as_deref(), Some(z));
            assert!(r.name(Some('r')).is_none());
        }
    }
    #[test]
    fn division_wrapper_stages_outputs_and_preserves_callee_saves() {
        let regs = ["r10", "rdx", "rax", "rdi", "r12"].map(|n| Op::Reg(explicit(n).unwrap()));
        let w = wrapper(
            "div r10",
            &regs,
            &[true, true, true, true, false],
            &[false, true, true, true, true],
            false, false, Exits::NONE,
        );
        assert!(
            w.find("mov rdx, qword ptr [rdi + 16]").unwrap()
                < w.find("mov rdi, qword ptr [rdi + 48]").unwrap()
        );
        let reload = w.find("mov rax, qword ptr [rbp - 8]").unwrap();
        for r in ["rdx", "rax", "rdi", "r12"] {
            assert!(w[..reload].contains(&format!("], {r}")));
        }
        assert!(w.contains("mov qword ptr [rbp - 16], r12"));
        assert!(w.contains("mov r12, qword ptr [rbp - 16]"));
        assert!(w.contains(".cfi_startproc") && w.contains(".cfi_endproc"));
        assert!(!w.contains("vzeroupper"), "non-vector wrapper must not emit vzeroupper: {w}");
    }
    #[test]
    fn label_wrapper_records_its_exit_in_the_frame_and_returns_it() {
        use super::super::label_tests::{assert_exits_are_local, clang};
        let ops = ["r10", "rax", "r12"].map(|n| Op::Reg(explicit(n).unwrap()));
        for (triple, darwin, win64) in [("x86_64-unknown-linux-gnu", false, false), ("x86_64-apple-darwin", true, false), ("x86_64-pc-windows-msvc", false, true)] {
            let local = local_label_prefix(darwin);
            let body = format!("lea rax, [r10 + r10]\nmov r12, rax\ntest r10, r10\njz {}\njs {}", exit_label(local, 1), exit_label(local, 2));
            let w = wrapper(&body, &ops, &[true, false, false], &[false, true, true], false, win64, Exits { labels: 2, local });
            // Saved r12 at -16, staged rax and r12 at -40 and -56: the record is the next slot.
            let record = |k: usize| format!("\tmov qword ptr [rbp - 64], {k}\n");
            let end = format!("{local}forge_asm_exit_end");
            let stubs = format!(
                "{}\tjmp {end}\n{}:\n{}\tjmp {end}\n{}:\n{}{end}:\n",
                record(0),
                exit_label(local, 1),
                record(1),
                exit_label(local, 2),
                record(2)
            );
            let at = w.find(&stubs).unwrap_or_else(|| panic!("{w}"));
            // The stubs follow the template, in Intel syntax, and every way out stages the outputs.
            assert!(w[..at].ends_with(&format!("{body}\n\t.intel_syntax noprefix\n")), "{w}");
            let staged = at + stubs.len();
            assert!(w[staged..].starts_with("\tmov qword ptr [rbp - 40], rax\n\tmov qword ptr [rbp - 56], r12\n"), "{w}");
            // The record is the return value, read once the outputs are in the buffer.
            let load = "\tmov rax, qword ptr [rbp - 64]\n";
            let ret = w.find(load).unwrap_or_else(|| panic!("{w}"));
            assert!(ret > w.find("mov qword ptr [rax + 32], rdx").unwrap(), "{w}");
            assert!(w[ret + load.len()..].contains("\tret\n") && !w[ret + load.len()..].contains("rax"), "{w}");
            assert!(w.contains(&format!("sub rsp, {}\n", if win64 { 96 } else { 64 })), "{w}");

            // Two copies in one file, as two blocks of a crate: the labels are each wrapper's own.
            let names = ["__forge_asm_x86_00000000000000aa", "__forge_asm_x86_00000000000000bb"];
            let text: String = names
                .iter()
                .map(|name| {
                    let w = unique_exit_labels(&w, name);
                    assert!(w.contains(&format!("{local}forge_asm_exit_{}_end:\n", &name[16..])), "{w}");
                    if win64 { coff_wrapper(name, &w, true) } else { format!("\t.text\n{}:\n{w}", crate::asm_symbol_name(name, darwin)) }
                })
                .collect();
            let Some(object) = clang(triple, &text) else { return };
            assert_exits_are_local(triple, &object);
        }
    }
    #[test]
    fn explicit_clobbers_alias_and_ignore_soundly() {
        // High-byte GPR clobbers map to exact GPRS table indices: [rax, rcx, rdx, rbx].
        for (high, full, idx) in [("ah", "rax", 0), ("ch", "rcx", 1), ("dh", "rdx", 2), ("bh", "rbx", 3)] {
            assert_eq!(GPRS[idx], full);
            assert!(explicit(high).is_none());
            assert_eq!(
                explicit_clobber(high),
                Some(Clobber::Tracked(Reg { kind: RegKind::Gpr { byte: false }, n: idx as u32 }))
            );
        }
        // ymm0..15 and zmm0..15 are valid value operands and alias xmm0..15 as clobbers.
        for n in 0..16u32 {
            let xmm = Reg { kind: RegKind::Vec(VecWidth::Xmm), n };
            for (prefix, width) in [("ymm", VecWidth::Ymm), ("zmm", VecWidth::Zmm)] {
                let name = format!("{prefix}{n}");
                assert_eq!(explicit(&name), Some(Reg { kind: RegKind::Vec(width), n }));
                assert_eq!(explicit_clobber(&name), Some(Clobber::Tracked(xmm)));
            }
        }
        // Upper AVX-512 registers (16..31) are valid value operands and tracked only in allocation masks as clobbers.
        for n in 16..32u32 {
            for (prefix, width) in [("xmm", VecWidth::Xmm), ("ymm", VecWidth::Ymm), ("zmm", VecWidth::Zmm)] {
                let name = format!("{prefix}{n}");
                assert_eq!(explicit(&name), Some(Reg { kind: RegKind::Vec(width), n }));
                assert_eq!(explicit_clobber(&name), Some(Clobber::UpperVec(n)));
            }
        }
        // x87, MMX and tile clobbers are non-aliasing caller-saved.
        for n in 0..8u32 {
            for name in [format!("st({n})"), format!("mm{n}"), format!("tmm{n}")] {
                assert!(explicit(&name).is_none());
                assert_eq!(explicit_clobber(&name), Some(Clobber::Ignored));
            }
            // Opmasks are caller-saved too; `k1..k7` are also `kreg` operands, `k0` never.
            let k = format!("k{n}");
            assert_eq!(explicit(&k), (n != 0).then_some(Reg { kind: RegKind::Mask { wide: false }, n }));
            assert_eq!(explicit_clobber(&k), Some(Clobber::Mask(n)));
        }
        // Frame registers and out-of-range / invalid names are rejected.
        for bad in [
            "rsp", "rbp", "rip", "xmm32", "ymm32", "zmm32", "st(8)", "st", "mm8", "k8", "tmm8",
            "ymm+0", "xmm-1", "foo", "",
        ] {
            assert_eq!(explicit_clobber(bad), None, "{bad} must be rejected");
        }
    }
    #[test]
    fn win64_wrapper_saves_xmm6_for_wide_vector_clobber_without_loads_or_stores() {
        for clobber in ["ymm6", "zmm6"] {
            let Some(Clobber::Tracked(reg)) = explicit_clobber(clobber) else {
                panic!("expected tracked clobber for {clobber}");
            };
            let ops = [Op::Reg(reg)];
            let w = wrapper("vpxor ymm6, ymm6, ymm6", &ops, &[false], &[false], false, true, Exits::NONE);
            assert!(w.contains("movdqu xmmword ptr [rbp - "), "{w}");
            assert!(w.contains(", xmm6\n\t.seh_savexmm xmm6, "), "{w}");
            assert!(w.contains("movdqu xmm6, xmmword ptr [rbp - "), "{w}");
            assert!(!w.contains("[rcx + "), "clobber must not emit input load: {w}");
            assert!(!w.contains("mov rax, qword ptr [rbp - 8]"), "clobber must not emit output writeback: {w}");
            assert!(!w.contains("vzeroupper"), "clobber-only wrapper must stay SSE2-safe: {w}");
        }
    }
    #[test]
    fn zmm_vpdpbusd_and_ymm_wrappers_stage_and_assemble() {
        use object::Object;
        // Exact rten-gemm #242 pattern: vpdpbusd zmm0, zmm1, zmm2 (inout, in, in).
        let zmm_ops = ["zmm0", "zmm1", "zmm2"].map(|n| Op::Reg(explicit(n).unwrap()));
        let w_sysv = wrapper(
            "vpdpbusd zmm0, zmm1, zmm2",
            &zmm_ops,
            &[true, true, true],
            &[true, false, false],
            false,
            false,
            Exits::NONE,
        );
        assert!(w_sysv.contains("vmovdqu64 zmm0, zmmword ptr [rdi + 0]"), "{w_sysv}");
        assert!(w_sysv.contains("vmovdqu64 zmm1, zmmword ptr [rdi + 64]"), "{w_sysv}");
        assert!(w_sysv.contains("vmovdqu64 zmm2, zmmword ptr [rdi + 128]"), "{w_sysv}");
        assert!(w_sysv.contains("vmovdqu64 zmmword ptr [rbp - 80], zmm0"), "{w_sysv}");
        assert!(w_sysv.contains("mov qword ptr [rax + 56], rdx"), "{w_sysv}");
        assert!(w_sysv.contains("\tvzeroupper\n"), "{w_sysv}");

        // Win64 with callee-saved zmm6 + upper zmm16: saves/restores xmm6 around vzeroupper.
        let win_ops = ["zmm6", "zmm16", "ymm7"].map(|n| Op::Reg(explicit(n).unwrap()));
        let w_win = wrapper(
            "vpdpbusd zmm6, zmm6, zmm16",
            &win_ops,
            &[true, true, true],
            &[true, false, true],
            false,
            true,
            Exits::NONE,
        );
        assert!(w_win.contains(".seh_savexmm xmm6, "), "{w_win}");
        assert!(w_win.contains(".seh_savexmm xmm7, "), "{w_win}");
        assert!(!w_win.contains("xmm16"), "zmm16 is volatile on Win64: {w_win}");
        assert!(w_win.contains("vmovdqu64 zmm6, zmmword ptr [rcx + 0]"), "{w_win}");
        assert!(w_win.contains("vmovdqu64 zmm16, zmmword ptr [rcx + 64]"), "{w_win}");
        assert!(w_win.contains("vmovdqu ymm7, ymmword ptr [rcx + 128]"), "{w_win}");
        assert!(w_win.contains("vmovdqu ymmword ptr [rbp - "), "{w_win}");
        let vzu = w_win.find("\tvzeroupper\n").expect("must emit vzeroupper");
        let restore_xmm6 = w_win.find("movdqu xmm6, xmmword ptr [rbp - ").expect("must restore xmm6");
        assert!(vzu < restore_xmm6, "vzeroupper must precede legacy SSE xmm6 restore: {w_win}");

        // Assemble both wrappers with the system assembler when clang is available.
        let targets = [
            ("x86_64-unknown-linux-gnu", format!("\t.text\n\t.globl f\nf:\n{w_sysv}")),
            ("x86_64-apple-darwin", format!("\t.text\n\t.globl _f\n_f:\n{w_sysv}")),
            ("x86_64-pc-windows-msvc", coff_wrapper("__forge_test_zmm", &w_win, true)),
        ];
        if std::process::Command::new("clang").arg("--version").output().is_ok_and(|o| o.status.success()) {
            let dir = super::inline::TempDir::new().expect("create private temp dir");
            for (triple, asm_src) in targets {
                let s = dir.path().join(format!("{triple}.s"));
                let o = dir.path().join(format!("{triple}.o"));
                std::fs::write(&s, &asm_src).unwrap();
                let status = std::process::Command::new("clang")
                    .args(["-target", triple, "-c"])
                    .arg(&s)
                    .arg("-o")
                    .arg(&o)
                    .status()
                    .unwrap();
                assert!(status.success(), "clang failed to assemble {triple} wrapper:\n{asm_src}");
                let bytes = std::fs::read(&o).unwrap();
                let parsed = object::File::parse(&*bytes).unwrap_or_else(|e| panic!("invalid object for {triple}: {e}"));
                assert_eq!(parsed.architecture(), object::Architecture::X86_64);
            }
        }
    }
    #[test]
    fn kreg_operands_take_k1_to_k7_and_stage_through_kmov() {
        use super::super::label_tests::clang;
        use object::Object;
        // `kreg` never gets k0, avoids an early `k1` clobber, and shares no
        // bit with the general registers of the same number.
        let mut early = [0u32; 2];
        let mut late = [0u32; 2];
        let Some(Clobber::Mask(1)) = explicit_clobber("k1") else { panic!("k1 is a mask clobber") };
        mark_used_idx(false, 16 + 1, true, true, &mut early, &mut late);
        mark_used(explicit("rcx").unwrap(), true, true, &mut early, &mut late);
        let mask = |idx| Pending { idx, kind: RegKind::Mask { wide: false }, abcd: false, early: true, late: true };
        let mut ops = vec![Op::Ignored; 6];
        assert!(allocate_pending(&mut ops, (0..6).map(mask).collect(), early, late));
        let ks: Vec<u32> = ops.iter().map(|op| match op { Op::Reg(r) => r.n, _ => panic!("{op:?}") }).collect();
        assert_eq!(ks, [2, 3, 4, 5, 6, 7]);
        let mut ops = vec![Op::Ignored; 8];
        assert!(!allocate_pending(&mut ops, (0..8).map(mask).collect(), [0; 2], [0; 2]), "only seven kreg registers");
        assert_eq!(Reg { kind: RegKind::Mask { wide: true }, n: 3 }.name(Some('r')), None, "kreg takes no modifier");

        // inout(kreg) k3 (a 64-bit mask: AVX-512BW) + in("k1") (16-bit) + in(reg) rbx-free GPRs.
        let k3 = Reg { kind: RegKind::Mask { wide: true }, n: 3 };
        let k1 = Reg { kind: RegKind::Mask { wide: false }, n: 1 };
        let ops = [Op::Reg(k3), Op::Reg(k1), Op::Reg(explicit("rcx").unwrap())];
        let body = "kandq k3, k3, k1\n\tkmovq rax, k3";
        for win64 in [false, true] {
            let w = wrapper(body, &ops, &[true, true, true], &[true, false, false], false, win64, Exits::NONE);
            let buffer = if win64 { "rcx" } else { "rdi" };
            assert!(w.contains(&format!("kmovq k3, qword ptr [{buffer} + 0]")), "{w}");
            assert!(w.contains(&format!("kmovw k1, word ptr [{buffer} + 16]")), "{w}");
            assert!(w.contains("kmovq qword ptr [rbp - "), "{w}");
            assert!(w.find("kmovw k1").unwrap() < w.find("mov rcx, qword ptr").unwrap(), "the buffer register loads last: {w}");
            // Opmasks are volatile: k3 and k1 save neither rbx nor rcx, and need no vzeroupper.
            assert!(!w.contains("], rbx"), "{w}");
            assert!(!w.contains("vzeroupper"), "{w}");
            let triple = if win64 { "x86_64-pc-windows-msvc" } else { "x86_64-unknown-linux-gnu" };
            let text = if win64 { coff_wrapper("__forge_test_kreg", &w, true) } else { format!("\t.text\n\t.globl f\nf:\n{w}") };
            let Some(object) = clang(triple, &text) else { continue };
            assert_eq!(object::File::parse(&*object).unwrap().architecture(), object::Architecture::X86_64);
        }
    }
    #[test]
    fn phase_aware_allocation_respects_early_clobbers_and_allows_clobber_abi_inputs() {
        // Early ymm0 clobber blocks xmm0 for in(xmm_reg).
        let mut early = [0u32; 2];
        let mut late = [0u32; 2];
        let Some(Clobber::Tracked(ymm0)) = explicit_clobber("ymm0") else {
            panic!("expected tracked clobber");
        };
        mark_used(ymm0, true, true, &mut early, &mut late);
        let mut ops = vec![Op::Ignored, Op::Reg(ymm0)];
        assert!(allocate_pending(
            &mut ops,
            vec![Pending { idx: 0, kind: RegKind::Vec(VecWidth::Xmm), abcd: false, early: true, late: false }],
            early,
            late,
        ));
        assert_eq!(ops[0], Op::Reg(Reg { kind: RegKind::Vec(VecWidth::Xmm), n: 1 }));

        // Late clobbers on all xmm0..15 (as from clobber_abi("C")) still allow in(xmm_reg)
        // operands without colliding with explicit in("xmm0").
        let mut early = [0u32; 2];
        let mut late = [0u32; 2];
        let xmm0 = explicit("xmm0").unwrap();
        mark_used(xmm0, true, false, &mut early, &mut late);
        for n in 0..16u32 {
            mark_used(Reg { kind: RegKind::Vec(VecWidth::Xmm), n }, false, true, &mut early, &mut late);
        }
        let mut ops = vec![Op::Reg(xmm0), Op::Ignored, Op::Ignored];
        assert!(allocate_pending(
            &mut ops,
            vec![
                Pending { idx: 1, kind: RegKind::Vec(VecWidth::Xmm), abcd: false, early: true, late: false },
                Pending { idx: 2, kind: RegKind::Vec(VecWidth::Xmm), abcd: false, early: true, late: false },
            ],
            early,
            late,
        ));
        assert_eq!(ops[1], Op::Reg(Reg { kind: RegKind::Vec(VecWidth::Xmm), n: 1 }));
        assert_eq!(ops[2], Op::Reg(Reg { kind: RegKind::Vec(VecWidth::Xmm), n: 2 }));

        // Mixed ymm_reg + 20 zmm_reg operands: ymm_reg gets a low reg (< 16), zmm_reg spills into 16..31,
        // and early UpperVec clobber on zmm16 is respected.
        let mut early = [0u32; 2];
        let mut late = [0u32; 2];
        mark_used_idx(true, 16, true, true, &mut early, &mut late);
        let mut ops = vec![Op::Ignored; 21];
        let mut pending: Vec<Pending> = (0..20)
            .map(|idx| Pending { idx, kind: RegKind::Vec(VecWidth::Zmm), abcd: false, early: true, late: true })
            .collect();
        pending.push(Pending { idx: 20, kind: RegKind::Vec(VecWidth::Ymm), abcd: false, early: true, late: true });
        assert!(allocate_pending(&mut ops, pending, early, late));
        let Op::Reg(ymm_assigned) = ops[20] else { panic!("expected reg") };
        assert!(ymm_assigned.n < 16, "ymm_reg must get 0..15: {ymm_assigned:?}");
        for op in &ops[..20] {
            let Op::Reg(r) = op else { panic!("expected reg") };
            assert_ne!(r.n, 16, "early zmm16 clobber must not be allocated");
        }

        // 16 single-phase in(ymm_reg) + 1 inout(zmm_reg): ymm_reg must take 0..15 first
        // so inout(zmm_reg) spills cleanly to zmm16 rather than starving a ymm_reg operand.
        let mut ops = vec![Op::Ignored; 17];
        let mut pending: Vec<Pending> = (0..16)
            .map(|idx| Pending { idx, kind: RegKind::Vec(VecWidth::Ymm), abcd: false, early: true, late: false })
            .collect();
        pending.push(Pending { idx: 16, kind: RegKind::Vec(VecWidth::Zmm), abcd: false, early: true, late: true });
        assert!(allocate_pending(&mut ops, pending, [0; 2], [0; 2]));
        for op in &ops[..16] {
            let Op::Reg(r) = op else { panic!("expected ymm reg") };
            assert!(r.n < 16, "ymm_reg must get 0..15: {r:?}");
        }
        assert_eq!(ops[16], Op::Reg(Reg { kind: RegKind::Vec(VecWidth::Zmm), n: 16 }));

        // Full 14-GPR and 16-XMM allocation falls back to r11 and xmm15 last.
        let mut ops = vec![Op::Ignored; 14];
        let pending: Vec<Pending> = (0..14)
            .map(|idx| Pending { idx, kind: RegKind::Gpr { byte: false }, abcd: false, early: true, late: true })
            .collect();
        assert!(allocate_pending(&mut ops, pending, [0; 2], [0; 2]));
        assert_eq!(ops[13], Op::Reg(Reg { kind: RegKind::Gpr { byte: false }, n: 11 }));

        let mut ops = vec![Op::Ignored; 16];
        let pending: Vec<Pending> = (0..16)
            .map(|idx| Pending { idx, kind: RegKind::Vec(VecWidth::Xmm), abcd: false, early: true, late: true })
            .collect();
        assert!(allocate_pending(&mut ops, pending, [0; 2], [0; 2]));
        assert_eq!(ops[15], Op::Reg(Reg { kind: RegKind::Vec(VecWidth::Xmm), n: 15 }));
    }

    #[test]
    fn bun_highway_brotli_lengths_wrapper_and_assembly() {
        // Mirrors `bun_highway`'s `brotli_lengths_x64.s` operand set:
        // 7 const operands + 13 explicit GPRs (all except rsp/rbp/rbx) +
        // full SysV `clobber_abi("C")` clobbers + push rbx/rax + .p2align 4 +
        // numeric local labels + .rept 7 + BMI1/BMI2 instructions.
        let mut early = [0u32; 2];
        let mut late = [0u32; 2];
        let mut ops = Vec::new();
        let mut inputs = Vec::new();
        let mut outputs = Vec::new();

        for c in [0u64, 1, 7, 15, 32, 64, 256] {
            ops.push(Op::Text(c.to_string()));
            inputs.push(false);
            outputs.push(false);
        }
        // in("rdi"), in("rsi"), inout("rax"), out("rcx") _, out("rdx"), inout("r8".."r15")
        let gprs: &[(&str, bool, bool)] = &[
            ("rdi", true, false),
            ("rsi", true, false),
            ("rax", true, true),
            ("rcx", false, false),
            ("rdx", false, true),
            ("r8", true, true),
            ("r9", true, true),
            ("r10", true, true),
            ("r11", true, true),
            ("r12", true, true),
            ("r13", true, true),
            ("r14", true, true),
            ("r15", true, true),
        ];
        for &(name, is_in, is_out) in gprs {
            let reg = if !is_in && !is_out {
                let Clobber::Tracked(reg) = explicit_clobber(name).unwrap() else {
                    panic!("expected tracked GPR clobber for {name}");
                };
                reg
            } else {
                explicit(name).unwrap()
            };
            mark_used(reg, is_in || !is_out, is_out || !is_in, &mut early, &mut late);
            ops.push(Op::Reg(reg));
            inputs.push(is_in);
            outputs.push(is_out);
        }
        // Full `clobber_abi("C")` non-GPR clobbers on x86-64 SysV, as rustc names them.
        let vectors = (0..16).map(|n| format!("xmm{n}")).chain((16..32).map(|n| format!("zmm{n}")));
        for name in vectors.chain((0..8).map(|n| format!("k{n}"))) {
            match explicit_clobber(&name).unwrap() {
                Clobber::Tracked(reg) => {
                    mark_used(reg, false, true, &mut early, &mut late);
                    ops.push(Op::Reg(reg));
                }
                Clobber::UpperVec(v) => {
                    mark_used_idx(true, v, false, true, &mut early, &mut late);
                    ops.push(Op::Ignored);
                }
                Clobber::Mask(k) => {
                    mark_used_idx(false, 16 + k, false, true, &mut early, &mut late);
                    ops.push(Op::Ignored);
                }
                Clobber::Ignored => ops.push(Op::Ignored),
            }
            inputs.push(false);
            outputs.push(false);
        }
        for n in 0..8 {
            for name in [format!("st({n})"), format!("mm{n}"), format!("tmm{n}")] {
                assert_eq!(explicit_clobber(&name), Some(Clobber::Ignored));
                ops.push(Op::Ignored);
                inputs.push(false);
                outputs.push(false);
            }
        }
        assert!(allocate_pending(&mut ops, Vec::new(), early, late));

        let body = "\
/* brotli lengths x64 loop
 * (push/pop rbx & rax, mentions rsp/rbp in comment only, no caller rsp read) */
\tpush rbx
\tpush rax
\t.p2align 4
2:
\tshlx r8, r9, r10
\tandn r11, r12, r13
\tbextr r14, r15, rcx
\tshrx rdx, rdi, rsi
\t.rept 7
\tadd rbx, 1
\t.endr
\tcmp r8, 256
\tja 4f
\tjmp 2b
4:
\tpop rax
\tpop rbx";
        assert!(!inline::reads_frame(body));

        let w = wrapper(body, &ops, &inputs, &outputs, false, false, Exits::NONE);
        // Frame base is rbp; callee-saved r12..r15 are saved & restored; rbx is
        // preserved by the template's own push/pop below the wrapper frame.
        for reg in ["r12", "r13", "r14", "r15"] {
            assert!(w.contains(&format!("], {reg}\n")), "missing save for {reg}:\n{w}");
            assert!(w.contains(&format!("mov {reg}, qword ptr [rbp - ")), "missing restore for {reg}:\n{w}");
        }
        // Buffer register (rdi) is loaded last among inputs.
        let rdi_load = w.find("mov rdi, qword ptr [rdi + ").unwrap();
        for reg in ["rsi", "rax", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15"] {
            let pos = w.find(&format!("mov {reg}, qword ptr [rdi + ")).unwrap();
            assert!(pos < rdi_load, "{reg} must load before rdi:\n{w}");
        }
        // `out("rcx") _` and `clobber_abi` XMM clobbers emit neither loads nor stores.
        assert!(!w.contains("mov rcx, qword ptr [rdi + "), "{w}");
        assert!(!w.contains("], rcx\n"), "{w}");
        assert!(!w.contains("xmm0"), "{w}");
        // All 10 outputs (including rax, rdx, r11, r12..r15) are staged to [rbp - ...]
        // before reloading the buffer pointer into rax.
        let reload = w.find("mov rax, qword ptr [rbp - 8]").unwrap();
        for reg in ["rax", "rdx", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15"] {
            assert!(w[..reload].contains(&format!("], {reg}\n")), "missing output stage for {reg}:\n{w}");
        }

        // Verify the full ELF wrapper assembles cleanly (including BMI1/BMI2,
        // `.p2align 4`, `.rept 7`, and numeric local labels) whenever an
        // x86_64-unknown-linux-gnu assembler is available on the host.
        let sym = "__forge_asm_x86_bun_highway_test";
        let elf_asm = format!(
            "\t.section .text.{sym},\"axG\",@progbits,{sym},comdat\n\t.weak {sym}\n\t.hidden {sym}\n\t.type {sym},@function\n\t.p2align 4\n{sym}:\n{w}\t.size {sym}, .-{sym}\n"
        );
        let triple = "x86_64-unknown-linux-gnu";
        let dir = super::inline::TempDir::new().expect("create private temp dir");
        let src = dir.path().join("test.s");
        let obj_path = dir.path().join("test.o");
        std::fs::write(&src, &elf_asm).unwrap();
        let target = crate::driver::AssemblerTarget { rust: triple, llvm: triple };
        if let Ok(out) = crate::driver::run_assembler(target, &src, &obj_path) {
            assert!(
                out.status.success(),
                "assembler failed on bun_highway wrapper:\n{}",
                String::from_utf8_lossy(&out.stderr)
            );
            let bytes = std::fs::read(&obj_path).unwrap();
            let file = object::File::parse(&*bytes).unwrap();
            use object::Object as _;
            assert!(file.section_by_name(&format!(".text.{sym}")).is_some());
        }
    }
}

/// The MinGW x64 Rust target guarantees cmpxchg16b. Write the observed
/// pair back to expected on both paths, just like the outlined AArch64 CAS.
pub(crate) fn win64_compare_exchange_128(fx: &mut FunctionCx<'_, '_, '_>, ptr: Value, expected: Value, desired: Value) {
    const NAME: &str = "__forge_win64_cmpxchg16b";
    if !fx.mcx.asm.iter().any(|(name, _)| name == NAME) {
        let body = r#"
    .intel_syntax noprefix
    push rbx
    .seh_pushreg rbx
    .seh_endprologue
    mov r10, rcx
    mov r11, rdx
    mov rax, [r11]
    mov rdx, [r11 + 8]
    mov rbx, [r8]
    mov rcx, [r8 + 8]
    lock cmpxchg16b [r10]
    mov [r11], rax
    mov [r11 + 8], rdx
    pop rbx
    ret
    .att_syntax prefix
"#;
        fx.mcx.asm.push((NAME.into(), coff_wrapper(NAME, body, fx.tcx.sess.target.is_like_msvc)));
    }
    fx.lib_call(NAME, &[Type::PTR; 3], &[], &[ptr, expected, desired]);
}

/// `lock cmpxchg16b` for the System V ABI (Linux, macOS): `*ptr == *expected`
/// stores `*desired`, and the observed pair goes back to `expected` on both
/// paths, as in [`win64_compare_exchange_128`]. Rust reaches a 128-bit
/// compare-exchange on x86-64 through `core::arch::x86_64::cmpxchg16b`, whose
/// caller guarantees the instruction (`target_feature(enable =
/// "cmpxchg16b")`, selected at run time by `is_x86_feature_detected!`), as
/// LLVM assumes when it emits it inline. Neither Linux nor macOS links a
/// `libatomic` for `__atomic_compare_exchange`.
pub(crate) fn sysv_compare_exchange_128(fx: &mut FunctionCx<'_, '_, '_>, ptr: Value, expected: Value, desired: Value) {
    const NAME: &str = "__forge_sysv_cmpxchg16b";
    if !fx.mcx.asm.iter().any(|(name, _)| name == NAME) {
        let body = "\t.intel_syntax noprefix\n\t.cfi_startproc\n\tpush rbx\n\t.cfi_adjust_cfa_offset 8\n\t.cfi_offset rbx, -16\n\tmov r8, rdx\n\tmov rax, [rsi]\n\tmov rdx, [rsi + 8]\n\tmov rbx, [r8]\n\tmov rcx, [r8 + 8]\n\tlock cmpxchg16b [rdi]\n\tmov [rsi], rax\n\tmov [rsi + 8], rdx\n\tpop rbx\n\t.cfi_adjust_cfa_offset -8\n\t.cfi_restore rbx\n\tret\n\t.cfi_endproc\n\t.att_syntax prefix\n";
        let text = if fx.tcx.sess.target.is_like_darwin {
            let sym = format!("_{NAME}");
            format!(
                "\t.section __TEXT,__text,regular,pure_instructions\n\t.globl {sym}\n\t.private_extern {sym}\n\t.weak_definition {sym}\n\t.p2align 4\n{sym}:\n{body}"
            )
        } else {
            format!(
                "\t.section .text.{NAME},\"axG\",@progbits,{NAME},comdat\n\t.weak {NAME}\n\t.hidden {NAME}\n\t.type {NAME},@function\n\t.p2align 4\n{NAME}:\n{body}\t.size {NAME}, .-{NAME}\n"
            )
        };
        fx.mcx.asm.push((NAME.into(), text));
    }
    fx.lib_call(NAME, &[Type::PTR; 3], &[], &[ptr, expected, desired]);
}

/// Conversion of contiguous half/float lanes. Extension needs baseline x86
/// only; explicit F16C truncation uses packed chunks and a bounded scalar tail.
fn f16_body(from_half: bool, lanes: u64, rounding: u8, win64: bool) -> String {
    let mut s = String::from("\t.intel_syntax noprefix\n");
    let (src, dst, end) = if win64 {
        s.push_str("\t.seh_endprologue\n\tmov r10, rcx\n\tmov r11, rdx\n");
        ("r10", "r11", "")
    } else {
        s.push_str("\t.cfi_startproc\n");
        ("rdi", "rsi", "\t.cfi_endproc\n")
    };
    if from_half {
        // Baseline x86-64: simd_cast does not itself promise F16C. Every
        // binary16 value is exactly representable in f32; normalize the
        // ten-bit subnormal significand with BSR, keep NaN payloads and
        // quiet a signaling NaN as `vcvtph2ps` does (label 4: a nonzero
        // payload gets bit 9, `((payload + 1023) >> 1) & 512`, which the
        // shift makes the f32 quiet bit).
        let _ = writeln!(
            s,
            "\txor r9d, r9d\n2:\n\tmovzx eax, word ptr [{src} + r9*2]\n\tmov edx, eax\n\tand edx, 32768\n\tshl edx, 16\n\tand eax, 32767\n\tcmp eax, 31744\n\tjae 4f\n\tcmp eax, 1024\n\tjb 3f\n\tshl eax, 13\n\tadd eax, 939524096\n\tjmp 6f\n3:\n\ttest eax, eax\n\tjz 6f\n\tbsr ecx, eax\n\tlea r8d, [rcx + 103]\n\tshl r8d, 23\n\tneg ecx\n\tadd ecx, 23\n\tshl eax, cl\n\tand eax, 8388607\n\tor eax, r8d\n\tjmp 6f\n4:\n\tand eax, 1023\n\tlea ecx, [rax + 1023]\n\tshr ecx, 1\n\tand ecx, 512\n\tor eax, ecx\n\tshl eax, 13\n\tor eax, 2139095040\n6:\n\tor eax, edx\n\tmov dword ptr [{dst} + r9*4], eax\n\tinc r9\n\tcmp r9, {lanes}\n\tjb 2b\n\tret\n{end}\t.att_syntax prefix"
        );
        return s;
    }
    let mut i = 0;
    while i + 4 <= lanes {
        let _ = writeln!(s, "\tvmovups xmm0, xmmword ptr [{src} + {}]\n\tvcvtps2ph xmm0, xmm0, {rounding}\n\tvmovq qword ptr [{dst} + {}], xmm0", i * 4, i * 2);
        i += 4;
    }
    while i < lanes {
        let _ = writeln!(s, "\tvmovss xmm0, dword ptr [{src} + {}]\n\tvcvtps2ph xmm0, xmm0, {rounding}\n\tvmovd eax, xmm0\n\tmov word ptr [{dst} + {}], ax", i * 4, i * 2);
        i += 1;
    }
    let _ = writeln!(s, "\tvzeroupper\n\tret\n{end}\t.att_syntax prefix\n");
    s
}

pub(crate) fn f16_convert(
    fx: &mut FunctionCx<'_, '_, '_>,
    from_half: bool,
    lanes: u64,
    rounding: u8,
    src: Value,
    dst: Value,
) {
    let name = format!(
        "__forge_f16_{}_{}_{rounding}",
        if from_half { "extend" } else { "truncate" },
        lanes
    );
    if !fx.mcx.asm.iter().any(|(n, _)| *n == name) {
        let win64 = crate::is_win64(&fx.tcx.sess.target);
        let w = f16_body(from_half, lanes, rounding, win64);
        let darwin = fx.tcx.sess.target.is_like_darwin;
        let sym = if darwin {
            format!("_{name}")
        } else {
            name.clone()
        };
        let text = if win64 {
            coff_wrapper(&sym, &w, fx.tcx.sess.target.is_like_msvc)
        } else if darwin {
            format!(
                "\t.section __TEXT,__text,regular,pure_instructions\n\t.globl {sym}\n\t.private_extern {sym}\n\t.weak_definition {sym}\n\t.p2align 4\n{sym}:\n{w}"
            )
        } else {
            format!(
                "\t.section .text.{sym},\"axG\",@progbits,{sym},comdat\n\t.weak {sym}\n\t.hidden {sym}\n\t.type {sym},@function\n\t.p2align 4\n{sym}:\n{w}\t.size {sym}, .-{sym}\n"
            )
        };
        fx.mcx.asm.push((name.clone(), text));
    }
    fx.lib_call(&name, &[Type::PTR, Type::PTR], &[], &[src, dst]);
}

#[cfg(test)]
mod half_tests {
    use super::*;
    #[test]
    fn half_conversion_chunks_tails_and_rounding() {
        for lanes in 1..=9 {
            let s = f16_body(true, lanes, 0, false);
            assert!(!s.contains("vcvtph2ps"));
            assert!(s.contains("lea ecx, [rax + 1023]\n\tshr ecx, 1\n\tand ecx, 512\n\tor eax, ecx\n\tshl eax, 13"), "signaling NaNs are quieted");
            assert!(s.contains("word ptr [rdi + r9*2]"));
            assert!(s.contains(&format!("cmp r9, {lanes}")));
            let s = f16_body(false, lanes, 3, false);
            assert_eq!(
                s.matches("vcvtps2ph xmm0, xmm0, 3").count() as u64,
                lanes / 4 + lanes % 4
            );
            if lanes % 4 != 0 {
                assert!(s.contains(&format!("mov word ptr [rsi + {}], ax", (lanes - 1) * 2)));
            }
        }
    }
}
