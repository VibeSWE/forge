//! `asm!` in place: the template, with its operands' registers, is assembled once by the system assembler, and its bytes and relocations travel to the x86-64 backend in the callee name of a call (`forge_x86_64::asm`).
use super::*;
use crate::driver::AssemblerTarget;
use std::sync::{Arc, Mutex, OnceLock};

/// `forge_x86_64::X86_ASM_PREFIX`.
const PREFIX: &str = "__forge_x86_asm_";

/// A symbol the template names (a `sym` operand, or a `const` operand that is an address).
pub(super) struct Sym<'tcx> {
    /// Its canonical (Forge IR) name.
    pub name: String,
    /// Its name in the assembler's object.
    pub link: String,
    pub target: SymTarget<'tcx>,
}

impl<'tcx> Sym<'tcx> {
    pub(super) fn new(tcx: rustc_middle::ty::TyCtxt<'tcx>, target: SymTarget<'tcx>, darwin: bool) -> Self {
        let name = target.symbol_name(tcx);
        Sym { name: name.to_string(), link: crate::asm_symbol_name(name, darwin), target }
    }
}

pub(super) enum Outcome {
    /// With the selector of a block that has `label` operands (`Emitted`).
    Inlined(Option<Value>),
    /// An operand has no carrier type, after code for the operands was emitted.
    Failed,
    OutOfLine(&'static str),
}

#[derive(Debug, PartialEq)]
struct Assembled {
    code: Vec<u8>,
    /// Alignment of the text section: the assembler's padding assumes the code starts at a multiple of it.
    align: u64,
    /// (offset of the 32-bit field, kind `c`/`p`/`g`/`t`, symbol, ELF addend).
    relocs: Vec<(u32, char, String, i64)>,
}

/// The machine code of `text` alone, or why it cannot go in place.
fn assemble(target: AssemblerTarget<'_>, text: &str) -> Result<Arc<Assembled>, &'static str> {
    type Cache = Mutex<rustc_hash::FxHashMap<(String, String, String), Result<Arc<Assembled>, &'static str>>>;
    static CACHE: OnceLock<Cache> = OnceLock::new();
    let key = (target.rust.to_owned(), target.llvm.to_owned(), text.to_owned());
    if let Some(r) = CACHE.get_or_init(Default::default).lock().unwrap().get(&key) {
        return r.clone();
    }
    let r = run_assembler(target, text).and_then(|o| extract(&o)).map(Arc::new);
    CACHE.get_or_init(Default::default).lock().unwrap().insert(key, r.clone());
    r
}

pub(crate) struct TempDir(std::path::PathBuf);

impl TempDir {
    pub(crate) fn new() -> Result<Self, &'static str> {
        use std::collections::hash_map::RandomState;
        use std::hash::{BuildHasher, Hasher};
        use std::sync::atomic::{AtomicU64, Ordering};
        static N: AtomicU64 = AtomicU64::new(0);
        let base = std::env::temp_dir();
        let pid = std::process::id();
        #[cfg(unix)]
        let builder = {
            use std::os::unix::fs::DirBuilderExt as _;
            let mut builder = std::fs::DirBuilder::new();
            builder.mode(0o700);
            builder
        };
        #[cfg(not(unix))]
        let builder = std::fs::DirBuilder::new();
        for _ in 0..32 {
            let mut h = RandomState::new().build_hasher();
            h.write_u64(N.fetch_add(1, Ordering::Relaxed));
            let path = base.join(format!("forge-inline-asm-{pid}-{:016x}", h.finish()));
            match builder.create(&path) {
                Ok(()) => return Ok(Self(path)),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(_) => break,
            }
        }
        Err("cannot create temporary directory for inline assembly")
    }

    #[cfg(test)]
    pub(crate) fn path(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn run_assembler(target: AssemblerTarget<'_>, text: &str) -> Result<Vec<u8>, &'static str> {
    let dir = TempDir::new()?;
    let src = dir.0.join("in.s");
    let out = dir.0.join("out.o");
    crate::driver::write_assembly(target, &src, text).map_err(|_| "cannot write temporary assembly file")?;
    let ok = crate::driver::run_assembler(target, &src, &out).map_err(|_| "no system assembler")?.status.success();
    let bytes = std::fs::read(&out);
    match bytes {
        Ok(b) if ok => Ok(b),
        _ => Err("the system assembler rejects the template alone"),
    }
}

/// One non-empty text section, no data, no symbol definitions, relocations only against undefined symbols.
fn extract(obj: &[u8]) -> Result<Assembled, &'static str> {
    use object::{Object, ObjectSection, ObjectSymbol, RelocationFlags, RelocationTarget, SectionKind, SymbolKind};
    let file = object::File::parse(obj).map_err(|_| "unreadable assembler output")?;
    let mut text = None;
    for s in file.sections() {
        match s.kind() {
            _ if s.size() == 0 => {}
            SectionKind::Text if text.is_none() => text = Some(s),
            SectionKind::Metadata | SectionKind::Note | SectionKind::Linker | SectionKind::Debug | SectionKind::DebugString | SectionKind::OtherString => {}
            _ => return Err("the template emits data or a second section"),
        }
    }
    if file.symbols().any(|s| s.section_index().is_some() && !matches!(s.kind(), SymbolKind::Section | SymbolKind::File)) {
        return Err("the template defines a symbol");
    }
    let Some(text) = text else { return Ok(Assembled { code: Vec::new(), align: 1, relocs: Vec::new() }) };
    let align = text.align().max(1);
    let mut code = text.data().map_err(|_| "unreadable assembler output")?.to_vec();
    let mut relocs = Vec::new();
    for (offset, r) in text.relocations() {
        let RelocationTarget::Symbol(idx) = r.target() else { return Err("a relocation that is not against a symbol") };
        let sym = file.symbol_by_index(idx).map_err(|_| "unreadable assembler output")?;
        // object does not infer a size for this ELF TLS relocation.
        let tpoff = matches!(r.flags(), RelocationFlags::Elf { r_type: object::elf::R_X86_64_TPOFF32 });
        let kind = match r.flags() {
            _ if (!tpoff && r.size() != 32) || !sym.is_undefined() => return Err("a relocation that is not a 32-bit reference to an operand"),
            RelocationFlags::Elf { r_type: object::elf::R_X86_64_PC32 } => 'p',
            RelocationFlags::Elf { r_type: object::elf::R_X86_64_TPOFF32 } => 't',
            RelocationFlags::Elf { r_type: object::elf::R_X86_64_PLT32 } => 'c',
            RelocationFlags::Elf {
                r_type: object::elf::R_X86_64_GOTPCREL | object::elf::R_X86_64_GOTPCRELX | object::elf::R_X86_64_REX_GOTPCRELX,
            } => 'g',
            // COFF has one PC-relative kind for calls and data: the Forge
            // COFF writer turns both `c` and `p` into REL32.
            RelocationFlags::Coff {
                typ:
                    object::pe::IMAGE_REL_AMD64_REL32
                    | object::pe::IMAGE_REL_AMD64_REL32_1
                    | object::pe::IMAGE_REL_AMD64_REL32_2
                    | object::pe::IMAGE_REL_AMD64_REL32_3
                    | object::pe::IMAGE_REL_AMD64_REL32_4
                    | object::pe::IMAGE_REL_AMD64_REL32_5,
            } => 'p',
            _ => return Err("a relocation kind the x86-64 backend does not emit"),
        };
        let mut addend = r.addend();
        if r.has_implicit_addend() {
            // COFF keeps the rest of the addend in the field; it moves to the relocation.
            let field = usize::try_from(offset).ok().and_then(|at| code.get_mut(at..at + 4)).ok_or("unreadable assembler output")?;
            addend += i64::from(i32::from_le_bytes([field[0], field[1], field[2], field[3]]));
            field.fill(0);
        }
        let name = sym.name().map_err(|_| "unreadable assembler output")?.to_string();
        relocs.push((u32::try_from(offset).map_err(|_| "template too large")?, kind, name, addend));
    }
    Ok(Assembled { code, align, relocs })
}

/// Lowercase statements of a template, comments removed.
fn statements(body: &str) -> Vec<String> {
    let lower = body.to_ascii_lowercase();
    let mut stripped = String::with_capacity(lower.len());
    let mut rest = lower.as_str();
    while !rest.is_empty() {
        if rest.starts_with('"') || rest.starts_with('\'') {
            let quote = rest.as_bytes()[0] as char;
            stripped.push(quote);
            rest = &rest[1..];
            let mut escaped = false;
            while let Some(c) = rest.chars().next() {
                stripped.push(c);
                rest = &rest[c.len_utf8()..];
                if escaped {
                    escaped = false;
                } else if c == '\\' {
                    escaped = true;
                } else if c == quote || c == '\n' {
                    break;
                }
            }
        } else if let Some(after) = rest.strip_prefix("/*") {
            let (comment, next) = match after.find("*/") {
                Some(e) => (&after[..e], &after[e + 2..]),
                None => (after, ""),
            };
            stripped.push(if comment.contains('\n') { '\n' } else { ' ' });
            rest = next;
        } else if rest.starts_with("//") || rest.starts_with('#') {
            rest = rest.find('\n').map_or("", |e| &rest[e..]);
        } else {
            let c = rest.chars().next().unwrap();
            stripped.push(c);
            rest = &rest[c.len_utf8()..];
        }
    }
    let mut out = Vec::new();
    for line in stripped.lines() {
        out.extend(line.split(';').map(str::trim).filter(|s| !s.is_empty()).map(String::from));
    }
    out
}

fn tokens(s: &str) -> impl Iterator<Item = &str> {
    s.split(|c: char| !(c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '$'))).filter(|t| !t.is_empty())
}

/// `.align`, `.balign[wl]`, `.p2align[wl]`: padding that depends on where the code starts.
fn aligns_code(body: &str) -> bool {
    statements(body).iter().any(|s| tokens(s).any(|t| matches!(t, ".align" | ".balign" | ".balignw" | ".balignl" | ".p2align" | ".p2alignw" | ".p2alignl")))
}

/// The largest alignment an in-place template may ask of its function (`forge_x86_64::X86_ASM_MAX_ALIGN`).
const MAX_ALIGN: u64 = 64;

/// Baseline `.text` alignment the system assembler assigns to an unaligned template.
fn default_text_align(target: AssemblerTarget<'_>) -> u64 {
    assemble(target, ".intel_syntax noprefix\nnop\n").map_or(1, |a| a.align)
}

/// Alignment required of the template's start offset (`1` when unaligned).
/// Checks both explicit directives and the assembled section's alignment so
/// directives hidden inside macros or `.bundle_align_mode` are never missed.
fn required_align(target: AssemblerTarget<'_>, body: &str, assembled_align: u64) -> u64 {
    if aligns_code(body) || assembled_align > default_text_align(target) { assembled_align } else { 1 }
}

const FRAME_POINTER: [&str; 4] = ["rbp", "ebp", "bp", "bpl"];
const STACK_POINTER: [&str; 4] = ["rsp", "esp", "sp", "spl"];

fn names_register(body: &str, regs: &[&str]) -> bool {
    statements(body).iter().any(|s| tokens(s).any(|t| regs.contains(&t.trim_start_matches('$'))))
}

fn keyword(t: &str) -> bool {
    let t = t.trim_start_matches('$');
    let numbered = |p: &str, max: u32| t.strip_prefix(p).and_then(|n| n.parse::<u32>().ok()).is_some_and(|n| n < max);
    let gpr = |n: &str| n.strip_prefix('r').and_then(|n| n.trim_end_matches(['d', 'w', 'b']).parse::<u32>().ok()).is_some_and(|n| (8..16).contains(&n));
    GPRS.contains(&t) || GPR32.contains(&t) || GPR16.contains(&t) || GPR8.contains(&t) || gpr(t)
        || ["ah", "bh", "ch", "dh", "rip", "eip", "cs", "ds", "es", "fs", "gs", "ss", "st", "ptr", "offset", "byte", "word", "dword", "qword", "tbyte", "fword", "oword", "xmmword", "ymmword", "zmmword", "lock", "rep", "repe", "repz", "repne", "repnz", "notrack"].contains(&t)
        || numbered("xmm", 32) || numbered("ymm", 32) || numbered("zmm", 32) || numbered("mm", 8) || numbered("k", 8)
}

/// An operand naming a symbol or local label (`sym`, `1f`, `.Lx`), as opposed to registers and numbers.
fn symbolic(t: &str) -> bool {
    let t = t.trim_start_matches('$');
    let label = t.len() > 1 && t[..t.len() - 1].bytes().all(|b| b.is_ascii_digit()) && t.ends_with(['f', 'b']);
    label || (t.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_' || c == '.') && t != "." && !keyword(t))
}

/// Strip leading `label:` prefixes from a trimmed assembly statement.
fn strip_labels(mut s: &str) -> &str {
    loop {
        let Some((head, tail)) = s.split_once(':') else { return s };
        let head = head.trim();
        if !head.is_empty() && head.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'$')) {
            s = tail.trim_start();
        } else {
            return s;
        }
    }
}

/// Reads `rsp`, `rbp` (any width), or the current address: a rip-relative operand without a symbol.
pub(super) fn reads_frame(body: &str) -> bool {
    names_register(body, &FRAME_POINTER) || names_register(body, &STACK_POINTER)
        || statements(body).iter().any(|s| {
            let s = strip_labels(s);
            let rest: Vec<&str> = tokens(s).skip_while(|t| keyword(t)).skip(1).collect();
            rest.iter().any(|t| matches!(*t, "rip" | "eip")) && !rest.iter().any(|t| symbolic(t))
        })
}

fn hex(code: &[u8]) -> String {
    code.iter().fold(String::with_capacity(code.len() * 2), |mut s, b| {
        let _ = write!(s, "{b:02x}");
        s
    })
}

pub(super) fn codegen<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    body: &str,
    att: bool,
    ops: &[Op],
    operands: &[InlineAsmOperand<'tcx>],
    options: InlineAsmOptions,
    syms: &[Sym<'tcx>],
    exits: Exits,
) -> Outcome {
    if options.contains(InlineAsmOptions::MAY_UNWIND) {
        return Outcome::OutOfLine("it may unwind");
    }
    for op in ops {
        if matches!(op, Op::Reg(r) if r.is_wide_vector()) {
            return Outcome::OutOfLine("a wide vector operand");
        }
        if matches!(op, Op::Reg(Reg { kind: RegKind::Mask { .. }, .. })) {
            return Outcome::OutOfLine("an opmask operand");
        }
    }
    if statements(body).iter().any(|s| tokens(s).any(|t| t == ".org")) {
        return Outcome::OutOfLine("the template sets its location counter");
    }
    // With `label` operands, a register no operand uses tells which label the code jumped to.
    let selector = match exits.labels {
        0 => None,
        _ => match selector_register(ops) {
            Some(r) => Some(r),
            None => return Outcome::OutOfLine("its operands leave no register to tell which label it jumped to"),
        },
    };
    let stubs = selector.map_or(String::new(), |r| {
        let name = r.name(Some('e')).unwrap();
        format!(".intel_syntax noprefix\n{}", exit_stubs(exits.local, exits.labels, "jmp", |k| format!("mov {name}, {k}\n")))
    });
    let text = format!(".intel_syntax noprefix\n{}{body}\n{stubs}", if att { ".att_syntax prefix\n" } else { "" });
    let triple = rustc_codegen_ssa::back::versioned_llvm_target(fx.tcx.sess);
    let target = AssemblerTarget { rust: fx.tcx.sess.opts.target_triple.tuple(), llvm: &triple };
    let asm = match assemble(target, &text) {
        Ok(a) => a,
        Err(e) => return Outcome::OutOfLine(e),
    };
    if !asm.relocs.is_empty() && !matches!(fx.tcx.sess.target.binary_format, rustc_target::spec::BinaryFormat::Elf | rustc_target::spec::BinaryFormat::Coff) {
        return Outcome::OutOfLine("symbol operands outside ELF and COFF");
    }
    let mut referenced: Vec<usize> = Vec::new();
    let mut referenced_tls: Vec<&str> = Vec::new();
    for (_, kind, name, _) in &asm.relocs {
        let operand = syms.iter().position(|s| s.link == *name);
        if let Some(k) = operand {
            let tls = matches!(syms[k].target, SymTarget::Static(id) if fx.tcx.is_thread_local_static(id));
            if tls != (*kind == 't') {
                return Outcome::OutOfLine("relocation does not match the symbol's TLS model");
            }
        }
        if *kind == 't' {
            // GAS's local-exec @tpoff operand can name an undefined ELF
            // TLS symbol supplied by a separate object (e.g. global_asm).
            // Keep the original relocation and do not materialize its address.
            let decls = &fx.mcx.module.decls;
            if decls.func_by_name(name).is_some()
                || decls.data_by_name(name).is_some_and(|id| decls.data(id).kind != forge_ir::DataKind::ThreadLocal)
            {
                return Outcome::OutOfLine("local-exec relocation against a non-TLS symbol");
            }
            if !referenced_tls.contains(&name.as_str()) {
                referenced_tls.push(name);
            }
            continue;
        }
        let Some(k) = operand else {
            return Outcome::OutOfLine("the template names a symbol that is not an operand");
        };
        if !referenced.contains(&k) {
            referenced.push(k);
        }
    }
    // The assembler padded as if the code started at a multiple of the section's alignment: the
    // backend starts it at such an offset of a function aligned at least as much.
    let align = required_align(target, body, asm.align);
    if align > MAX_ALIGN || !align.is_power_of_two() {
        return Outcome::OutOfLine("the template aligns its code to more than 64 bytes");
    }
    let mut desc = format!("{PREFIX}{}", hex(&asm.code));
    let (mut params, mut args, mut rets, mut outs) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (i, op) in operands.iter().enumerate() {
        let Op::Reg(r) = ops[i] else { continue };
        let (input, output, clobbered) = match op {
            InlineAsmOperand::In { value, .. } => (Some(value), None, false),
            InlineAsmOperand::InOut { in_value, out_place, .. } => (Some(in_value), *out_place, out_place.is_none()),
            InlineAsmOperand::Out { place, .. } => (None, *place, place.is_none()),
            _ => (None, None, false),
        };
        let letter = |t: Type| match t {
            Type::F32 => 's',
            Type::F64 => 'd',
            Type::V128 => 'v',
            _ => 'q',
        };
        if let Some(value) = input {
            let v = codegen_operand(fx, value);
            let Some((carrier, mut v)) = to_carrier(fx, v, r.class()) else { return Outcome::Failed };
            let ty = if r.is_vector() { carrier } else { Type::I64 };
            if ty != carrier {
                v = fx.bcx.int_cast(v, ty, false);
            }
            let _ = write!(desc, "_i{}{}", letter(ty), r.n);
            params.push(ty);
            args.push(v);
        }
        if let Some(place) = output {
            let place = codegen_place(fx, place);
            let Some(carrier) = carrier_of(fx, place.layout(), r.class()) else { return Outcome::Failed };
            let ty = if r.is_vector() { carrier } else { Type::I64 };
            let _ = write!(desc, "_o{}{}", letter(ty), r.n);
            rets.push(ty);
            outs.push(place);
        } else if clobbered {
            let _ = write!(desc, "_k{}{}", if r.is_vector() { 'x' } else { 'g' }, r.n);
        }
    }
    if let Some(r) = selector {
        let _ = write!(desc, "_oq{}", r.n);
        rets.push(Type::I64);
    }
    for &k in &referenced {
        let sym = match syms[k].target {
            SymTarget::Fn(f) => forge_ir::Symbol::Func(fx.mcx.get_func(f)),
            SymTarget::Static(def_id) => forge_ir::Symbol::Data(crate::constant::data_id_for_static(fx.mcx, def_id, false)),
        };
        desc.push_str("_s");
        params.push(Type::PTR);
        args.push(fx.symbol_addr(sym));
    }
    let regs = args.len() - referenced.len();
    for name in &referenced_tls {
        let d = fx.mcx.module.declare_data(name, forge_ir::Linkage::Import, forge_ir::DataKind::ThreadLocal);
        desc.push_str("_tls");
        params.push(Type::PTR);
        args.push(fx.bcx.tls_addr(d));
        // The assembler refers to the exact symbol name, not a private alias.
        fx.mcx.asm_syms.push((*name).to_owned());
    }
    for (offset, kind, name, addend) in &asm.relocs {
        let (arg, addend) = if *kind == 't' {
            (regs + referenced.len() + referenced_tls.iter().position(|&n| n == name).unwrap(), *addend)
        } else {
            // PC-relative relocations in the backend omit the 4-byte field bias.
            (regs + referenced.iter().position(|&k| syms[k].link == *name).unwrap(), addend + 4)
        };
        let _ = write!(desc, "_r{offset}{kind}{arg}a{}{}", if addend < 0 { "m" } else { "" }, addend.unsigned_abs());
    }
    if !options.contains(InlineAsmOptions::NOSTACK) || names_register(body, &FRAME_POINTER) {
        desc.push_str("_t");
    }
    if align > 1 {
        let _ = write!(desc, "_a{align}");
    }
    let results = fx.lib_call(&desc, &params, &rets, &args);
    let selector = selector.and_then(|_| results.last().copied());
    for (v, place) in results.into_iter().zip(outs) {
        let v = from_carrier(fx, v, place.layout());
        place.write_cvalue(fx, CValue::by_val(v, place.layout()));
    }
    Outcome::Inlined(selector)
}

/// A general register no operand of the block is in, caller-saved first.
fn selector_register(ops: &[Op]) -> Option<Reg> {
    let taken = |n: u32| ops.iter().any(|op| matches!(op, Op::Reg(r) if r.is_gpr() && r.n == n));
    POOL.into_iter().find(|n| !taken(*n)).map(|n| Reg { kind: RegKind::Gpr { byte: false }, n })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    #[test]
    fn extracts_elf_local_exec_tls_with_its_absolute_addend() {
        let text = ".att_syntax prefix\nmovq %fs:forge_test_tls@tpoff+8, %rax\n";
        let triple = "x86_64-unknown-linux-gnu";
        let a = assemble(AssemblerTarget { rust: triple, llvm: triple }, text).unwrap();
        assert_eq!(a.relocs, [(5, 't', "forge_test_tls".to_owned(), 8)]);
    }

    #[test]
    fn frame_reads_and_bare_rip() {
        for t in [
            "mov rax, rsp",
            "mov r10, rbp",
            "lea rax, [rip]",
            "1: lea rax, [rip]",
            "1: 2: leaq (%rip), %rax",
            ".L0: lea rdx, [rip + 0x10]",
            "movq %rsp, %rax",
            "lea rdx, [rip + 0x10]",
            "leaq (%rip), %rax",
            "mov eax, esp",
            "push rax\nmov rax, qword ptr [rsp]",
            ".p2align 4\n.ascii \"/*\"\nmov rax, qword ptr [rsp + 8]\n.ascii \"*/\"",
        ] {
            assert!(reads_frame(t), "{t}");
        }
        for t in [
            "lea rax, [rip + _ZN4core3VAL17h0E]",
            "1: lea rax, [rip + VAL]",
            "leaq VAL(%rip), %rax",
            "lea rax, [rip + 1f]\n1:",
            "rdtsc",
            "pause",
            "add rax, rcx // rsp",
            "/*\n * mentions rsp, rbp and [rip] across lines\n */\npush rbx\npop rbx",
            "cmp dword ptr [rip + .Lx], 5",
        ] {
            assert!(!reads_frame(t), "{t}");
        }
        assert!(names_register("mov {}, rbp", &FRAME_POINTER) && !names_register("mov rax, rsp", &FRAME_POINTER));
    }

    #[test]
    fn alignment_directives() {
        for t in [".p2align 5", "nop\n.p2align 5, , 9", ".balign 16, 0xcc", ".align 8", "1: .balignw 4, 0x9066", ".p2alignl 3"] {
            assert!(aligns_code(t), "{t}");
        }
        // A string that spells a directive only costs padding: the text section's alignment is right either way.
        for t in ["nop // .p2align 4", "/* .balign 8 */ nop", "mov rax, 16", ".org 4", "call aligned"] {
            assert!(!aligns_code(t), "{t}");
        }
    }

    /// The section alignment covers every directive, `max_skip` included: the padding assumes it.
    #[test]
    fn aligned_templates_record_their_alignment() {
        let triple = match () {
            _ if cfg!(all(target_os = "linux", target_arch = "x86_64")) => {
                AssemblerTarget { rust: "x86_64-unknown-linux-gnu", llvm: "x86_64-unknown-linux-gnu" }
            }
            _ if cfg!(target_vendor = "apple") => {
                AssemblerTarget { rust: "x86_64-apple-darwin", llvm: "x86_64-apple-macosx10.12.0" }
            }
            _ => return,
        };
        let a = assemble(triple, ".intel_syntax noprefix\n.p2align 5\n2:\ndec rcx\njnz 2b\n").unwrap();
        assert_eq!((a.align, a.code.len()), (32, 5));
        let a = assemble(triple, ".intel_syntax noprefix\nnop\n.p2align 5, , 9\nnop\n").unwrap();
        assert_eq!((a.align, &a.code[..]), (32, &[0x90, 0x90][..]));
        let a = assemble(triple, ".intel_syntax noprefix\nnop\n.balign 16, 0xcc\nnop\n").unwrap();
        assert_eq!(a.align, 16);
        assert!(a.code.len() == 17 && a.code[1..16].iter().all(|&b| b == 0xcc));
        let a = assemble(triple, ".intel_syntax noprefix\nnop\n.p2align 4, , 15\nnop\n").unwrap();
        assert_eq!((a.align, a.code.len()), (16, 17));
        // Alignment hidden inside a macro is still detected via the section's alignment,
        // while an unaligned template stays at alignment 1.
        let plain = assemble(triple, ".intel_syntax noprefix\nadd rax, rcx\n").unwrap();
        assert_eq!(required_align(triple, "add rax, rcx", plain.align), 1);
        let macro_body = ".macro d x\n.p2\\x 5\n.endm\nnop\nd align\nnop";
        assert!(!aligns_code(macro_body));
        let m = assemble(triple, &format!(".intel_syntax noprefix\n{macro_body}\n")).unwrap();
        assert_eq!(required_align(triple, macro_body, m.align), 32);
    }

    #[test]
    fn assembled_templates_keep_code_and_symbol_relocations() {
        let triple = AssemblerTarget { rust: "x86_64-unknown-linux-gnu", llvm: "x86_64-unknown-linux-gnu" };
        if !cfg!(all(target_os = "linux", target_arch = "x86_64")) {
            return;
        }
        let a = assemble(triple, ".intel_syntax noprefix\nlea rax, [rip]\nmov r10, rsp\nrdtsc\n").unwrap();
        assert_eq!(a.code, [0x48, 0x8D, 0x05, 0, 0, 0, 0, 0x49, 0x89, 0xE2, 0x0F, 0x31]);
        assert!(a.relocs.is_empty());
        let a = assemble(triple, ".intel_syntax noprefix\nlea rax, [rip + VALUE]\ncmp dword ptr [rip + VALUE], 5\ncall f\n").unwrap();
        assert_eq!(a.relocs, [(3, 'p', "VALUE".into(), -4), (9, 'p', "VALUE".into(), -5), (15, 'c', "f".into(), -4)]);
        let a = assemble(triple, ".intel_syntax noprefix\n2:\nsub rax, 1\njnz 2b\n").unwrap();
        assert!(a.relocs.is_empty() && a.code.len() == 6);
        for out_of_line in [".intel_syntax noprefix\n.pushsection .data\n.quad 1\n.popsection\n", ".intel_syntax noprefix\nfoo:\nret\n", ".intel_syntax noprefix\nmov eax, offset VALUE\n", ".intel_syntax noprefix\nnot an instruction\n"] {
            assert!(assemble(triple, out_of_line).is_err(), "{out_of_line}");
        }
    }

    #[test]
    fn selector_register_is_one_no_operand_uses() {
        let reg = |n: &str| Op::Reg(explicit(n).unwrap());
        assert_eq!(selector_register(&[]).map(|r| r.n), Some(10));
        assert_eq!(selector_register(&[reg("r10"), reg("r8"), Op::Text("1".into()), reg("xmm9")]).map(|r| r.n), Some(9));
        // rsp and rbp are never candidates.
        let all: Vec<Op> = GPRS.iter().filter(|n| !matches!(**n, "rsp" | "rbp")).map(|n| reg(n)).collect();
        assert_eq!(selector_register(&all[1..]).map(|r| r.n), Some(0));
        assert!(selector_register(&all).is_none());
    }

    #[test]
    fn label_templates_assemble_in_place_with_their_exit_stubs() {
        // The stubs `codegen` appends: the selector register gets 0, 1 or 2.
        let text = |local: &str| {
            format!(
                ".intel_syntax noprefix\ntest rdi, rdi\njz {}\njs {}\n.intel_syntax noprefix\n{}",
                exit_label(local, 1),
                exit_label(local, 2),
                exit_stubs(local, 2, "jmp", |k| format!("mov r10d, {k}\n"))
            )
        };
        let native = if cfg!(target_os = "macos") { "darwin" } else { std::env::consts::OS };
        for (triple, local) in [("x86_64-unknown-linux-gnu", ".L"), ("x86_64-apple-darwin", "L"), ("x86_64-pc-windows-msvc", ".L")] {
            let a = match assemble(AssemblerTarget { rust: triple, llvm: triple }, &text(local)) {
                Err("no system assembler") => return,
                // Elsewhere the system assembler may be for the host only.
                Err(_) if !(cfg!(target_arch = "x86_64") && triple.contains(native)) => continue,
                a => a.unwrap_or_else(|e| panic!("{triple}: {e}")),
            };
            // No symbol, no relocation: the code is position independent and goes in the function as is.
            assert!(a.relocs.is_empty(), "{triple}: {:?}", a.relocs);
            let mov = |k: u8| [0x41, 0xBA, k, 0, 0, 0];
            #[rustfmt::skip]
            let expected = [
                &[0x48, 0x85, 0xFF][..],      // test rdi, rdi
                &[0x74, 0x0A],                // jz exit 1
                &[0x78, 0x10],                // js exit 2
                &mov(0), &[0xEB, 0x0E],       // fall through
                &mov(1), &[0xEB, 0x06],       // exit 1
                &mov(2),                      // exit 2
            ]
            .concat();
            assert_eq!(a.code, expected, "{triple}");
        }
    }

    #[test]
    fn coff_templates_keep_symbol_relocations_with_elf_addends() {
        let triple = AssemblerTarget { rust: "x86_64-pc-windows-msvc", llvm: "x86_64-pc-windows-msvc" };
        if !cfg!(all(windows, target_arch = "x86_64")) {
            return;
        }
        let a = match assemble(triple, ".intel_syntax noprefix\nlea rax, [rip + VALUE]\ncmp dword ptr [rip + VALUE], 5\ncall f\n") {
            Err("no system assembler") => return,
            a => a.unwrap(),
        };
        // REL32_1 and the field's own bias come out as ELF addends, and the field is cleared.
        assert_eq!(a.relocs, [(3, 'p', "VALUE".into(), -4), (9, 'p', "VALUE".into(), -5), (15, 'p', "f".into(), -4)]);
        assert!(a.code[3..7].iter().chain(&a.code[9..13]).chain(&a.code[15..19]).all(|&b| b == 0), "{:x?}", a.code);
        let a = assemble(triple, ".intel_syntax noprefix\nlea rax, [rip + VALUE + 8]\n").unwrap();
        assert_eq!(a.relocs, [(3, 'p', "VALUE".into(), 4)]);
        assert_eq!(a.code[3..7], [0, 0, 0, 0]);
    }

    #[test]
    fn inline_asm_branches_with_distinct_syms_compile_under_o3() {
        use object::{Object, ObjectSection, ObjectSymbol, RelocationTarget};
        let ir = r#"
data @a export rodata align 8 = "\01\00\00\00\00\00\00\00"
data @b export rodata align 8 = "\02\00\00\00\00\00\00\00"
decl @__forge_x86_asm_488d0500000000_s_oq0_r3p0a0(i64) -> i64 import nounwind
func @pick(i64) -> i64 export {
block0(cond: i64):
  zero = iconst.i64 0
  cmp = icmp ne cond, zero
  brif cmp, block1, block2
block1:
  sa = symbol_addr @a
  r1 = call @__forge_x86_asm_488d0500000000_s_oq0_r3p0a0(sa)
  return r1
block2:
  sb = symbol_addr @b
  r2 = call @__forge_x86_asm_488d0500000000_s_oq0_r3p0a0(sb)
  return r2
}
"#;
        let m = forge_ir::parse::parse_module(ir).unwrap();
        let options = forge::CompileOptions {
            triple: "x86_64-unknown-linux-gnu".into(),
            opt_level: forge::OptLevel::O3,
            verify: true,
            ..Default::default()
        };
        let obj_bytes = forge::compile_module(m, &options).expect("O3 compilation must not merge inline asm sym calls");
        let obj = object::File::parse(&*obj_bytes).unwrap();
        let text = obj.section_by_name(".text.pick").unwrap();
        let mut targets: Vec<String> = text
            .relocations()
            .filter_map(|(_, r)| match r.target() {
                RelocationTarget::Symbol(idx) => obj.symbol_by_index(idx).ok().and_then(|s| s.name().ok()).map(str::to_string),
                _ => None,
            })
            .collect();
        targets.sort();
        assert_eq!(targets, ["a", "b"]);
    }

    #[test]
    fn inline_asm_cold_blocks_and_merged_funcs_compile_under_opt_levels() {
        use object::{Object, ObjectSection, ObjectSymbol, RelocationTarget};
        // 1) Cold-outline regression: 6 functions with a cold block calling
        // `__forge_x86_asm_*` with distinct `symbol_addr`s before a noreturn call.
        let mut cold_ir = String::from(
            "decl @__forge_x86_asm_488d0500000000_s_oq0_r3p0a0(ptr) -> i64 import nounwind\n\
             decl @stop(i64) import noreturn\n",
        );
        for n in 0..6 {
            cold_ir += &format!(
                "data @c{n} export rodata align 8 = \"\\0{n}\\00\\00\\00\\00\\00\\00\\00\"\n\
                 func @cold_site{n}(i64, i8) -> i64 export {{\n\
                 block0(v0: i64, v1: i8):\n\
                   brif v1, block1, block2\n\
                 block1:\n\
                   return v0\n\
                 block2: cold\n\
                   k = iconst.i64 7\n\
                   a = iadd v0, k\n\
                   s = symbol_addr @c{n}\n\
                   r = call @__forge_x86_asm_488d0500000000_s_oq0_r3p0a0(s)\n\
                   b = iadd a, r\n\
                   call @stop(b)\n\
                   trap 1\n\
                 }}\n"
            );
        }
        for policy in [forge::InlinePolicy::Default, forge::InlinePolicy::Size, forge::InlinePolicy::MinSize] {
            let m = forge_ir::parse::parse_module(&cold_ir).unwrap();
            let options = forge::CompileOptions {
                triple: "x86_64-unknown-linux-gnu".into(),
                opt_level: forge::OptLevel::O2,
                inline_policy: policy,
                verify: true,
                ..Default::default()
            };
            let obj_bytes = forge::compile_module(m, &options).unwrap_or_else(|e| panic!("cold_outline failed ({policy:?}): {e}"));
            let obj = object::File::parse(&*obj_bytes).unwrap();
            let mut syms: Vec<String> = obj
                .sections()
                .flat_map(|sec| sec.relocations())
                .filter_map(|(_, r)| match r.target() {
                    RelocationTarget::Symbol(idx) => obj.symbol_by_index(idx).ok().and_then(|s| s.name().ok()).map(str::to_string),
                    _ => None,
                })
                .filter(|name| matches!(name.as_str(), "c0" | "c1" | "c2" | "c3" | "c4" | "c5"))
                .collect();
            syms.sort();
            syms.dedup();
            assert_eq!(syms, ["c0", "c1", "c2", "c3", "c4", "c5"], "policy={policy:?}");
        }

        // 2) merge_funcs regression: 3 local functions differing ONLY in the
        // `symbol_addr` passed to `__forge_x86_asm_*`.
        let mut merge_ir = String::from(
            "decl @__forge_x86_asm_488d0500000000_s_oq0_r3p0a0(ptr) -> i64 import nounwind\n\
             decl @step(i64) -> i64 import nounwind\n",
        );
        for k in 0..3 {
            merge_ir += &format!("data @m{k} export rodata align 8 = \"\\0{k}\\00\\00\\00\\00\\00\\00\\00\"\n");
            merge_ir += &format!(
                "func @mf{k}(i64) -> i64 local cold noinline {{\n\
                 block0(x: i64):\n\
                   a1 = call @step(x)\n\
                   a2 = call @step(a1)\n\
                   a3 = call @step(a2)\n\
                   a4 = call @step(a3)\n\
                   s = symbol_addr @m{k}\n\
                   r = call @__forge_x86_asm_488d0500000000_s_oq0_r3p0a0(s)\n\
                   t1 = iadd a4, r\n\
                   t2 = bxor t1, a3\n\
                   t3 = imul t2, a2\n\
                   return t3\n\
                 }}\n"
            );
        }
        merge_ir += "func @entry(i64) -> i64 export {\nblock0(x: i64):\n  a = call @mf0(x)\n  b = call @mf1(a)\n  c = call @mf2(b)\n  return c\n}\n";
        for (whole, policy) in [
            (true, forge::InlinePolicy::Default),
            (false, forge::InlinePolicy::Size),
            (true, forge::InlinePolicy::MinSize),
        ] {
            let mut m = forge_ir::parse::parse_module(&merge_ir).unwrap();
            m.decls.whole_program = whole;
            let options = forge::CompileOptions {
                triple: "x86_64-unknown-linux-gnu".into(),
                opt_level: forge::OptLevel::O2,
                inline_policy: policy,
                verify: true,
                ..Default::default()
            };
            let obj_bytes = forge::compile_module(m, &options).unwrap_or_else(|e| panic!("merge_funcs failed (whole={whole}, {policy:?}): {e}"));
            let obj = object::File::parse(&*obj_bytes).unwrap();
            let mut targets: Vec<String> = obj
                .sections()
                .flat_map(|sec| sec.relocations())
                .filter_map(|(_, r)| match r.target() {
                    RelocationTarget::Symbol(idx) => obj.symbol_by_index(idx).ok().and_then(|s| s.name().ok()).map(str::to_string),
                    _ => None,
                })
                .filter(|name| matches!(name.as_str(), "m0" | "m1" | "m2"))
                .collect();
            targets.sort();
            targets.dedup();
            assert_eq!(targets, ["m0", "m1", "m2"], "whole={whole}, {policy:?}");
        }
    }
}
