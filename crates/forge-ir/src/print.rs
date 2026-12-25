//! Textual form of Forge IR. The output is accepted by [`crate::parse`].
//!
//! ```text
//! decl @puts(i64) -> i32 import
//! data @msg local rodata align 1 = "hi\00"
//!
//! func @add(i64, i64) -> i64 export {
//!   ss0 = slot 16 align 8
//! block0(v0: i64, v1: i64):
//!   v2 = iadd v0, v1
//!   return v2
//! }
//! ```

use std::fmt::{self, Write};

use crate::entity::*;
use crate::function::*;
use crate::inst::*;
use crate::module::*;
use crate::types::*;

pub fn sig_to_string(sig: &Signature) -> String {
    let mut s = String::new();
    write_sig(&mut s, sig);
    s
}

fn write_sig(s: &mut String, sig: &Signature) {
    s.push('(');
    for (i, p) in sig.params.iter().enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        if sig.variadic_from.map(usize::from) == Some(i) {
            s.push_str("... ");
        }
        write_param(s, p);
    }
    if sig.variadic_from.map(usize::from) == Some(sig.params.len()) {
        if !sig.params.is_empty() {
            s.push_str(", ");
        }
        s.push_str("...");
    }
    s.push(')');
    if !sig.returns.is_empty() {
        s.push_str(" -> ");
        for (i, p) in sig.returns.iter().enumerate() {
            if i > 0 {
                s.push_str(", ");
            }
            write_param(s, p);
        }
    }
    match sig.call_conv {
        CallConv::Default => {}
        CallConv::Fast => s.push_str(" fastcc"),
        CallConv::Cold => s.push_str(" coldcc"),
        CallConv::SysV64 => s.push_str(" sysv64"),
        CallConv::Win64 => s.push_str(" win64cc"),
    }
}

fn write_param(s: &mut String, p: &AbiParam) {
    s.push_str(p.ty.name());
    match p.ext {
        ArgExt::None => {}
        ArgExt::Zext => s.push_str(" zext"),
        ArgExt::Sext => s.push_str(" sext"),
    }
    match p.purpose {
        ArgPurpose::Normal => {}
        ArgPurpose::StructReturn => s.push_str(" sret"),
        ArgPurpose::Aggregate { members, stride } => {
            let _ = write!(s, " aggregate {members} {stride}");
        }
        ArgPurpose::ByVal { size, align } => { let _ = write!(s, " byval {size} {align}"); }
        ArgPurpose::ByRef => s.push_str(" byref"),
    }
}

pub fn escape_bytes(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() + 2);
    write_bytes(&mut s, bytes);
    s
}

fn write_bytes(s: &mut String, bytes: &[u8]) {
    s.push('"');
    for &b in bytes {
        match b {
            b'"' => s.push_str("\\\""),
            b'\\' => s.push_str("\\\\"),
            0x20..=0x7e => s.push(b as char),
            _ => {
                const HEX: &[u8; 16] = b"0123456789abcdef";
                s.push('\\');
                s.push(HEX[(b >> 4) as usize] as char);
                s.push(HEX[(b & 15) as usize] as char);
            }
        }
    }
    s.push('"');
}

/// Prints a whole module. The functions of a large module are printed on
/// several threads (the text is the same).
pub fn module_to_string(m: &Module) -> String {
    let mut out = String::new();
    write_decls(&mut out, &m.decls, |id| m.body(id).is_some()).unwrap();
    let funcs: Vec<(FuncId, &Function)> = m.defined_funcs().collect();
    let print = |funcs: &[(FuncId, &Function)], out: &mut String| {
        for &(id, f) in funcs {
            out.push('\n');
            write_function(out, f, Some(&m.decls), Some(id)).unwrap();
        }
    };
    // Groups of consecutive functions, taken by the threads in turn; a
    // group's text goes where the group is.
    const GROUP: usize = 32;
    let insts: usize = funcs.iter().map(|(_, f)| f.insts.len()).sum();
    let threads = crate::threads::limit().min(funcs.len() / (2 * GROUP));
    if threads <= 1 || insts < 50_000 {
        print(&funcs, &mut out);
        return out;
    }
    let groups: Vec<&[(FuncId, &Function)]> = funcs.chunks(GROUP).collect();
    let texts: Vec<std::sync::OnceLock<String>> = groups.iter().map(|_| std::sync::OnceLock::new()).collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    crate::threads::run(threads, || {
        loop {
            let g = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let Some(group) = groups.get(g) else { break };
            let mut text = String::new();
            print(group, &mut text);
            let _ = texts[g].set(text);
        }
    });
    out.reserve(texts.iter().map(|t| t.get().map_or(0, |t| t.len())).sum());
    for t in &texts {
        out.push_str(t.get().expect("a group was not printed"));
    }
    out
}

fn write_decls(out: &mut String, d: &ModuleDecls, has_body: impl Fn(FuncId) -> bool) -> fmt::Result {
    if d.ptr_32 {
        writeln!(out, "ptr32")?;
    }
    for keyword in d.wasm_features.keywords() {
        writeln!(out, "{keyword}")?;
    }
    if d.unwind {
        writeln!(out, "unwind")?;
    }
    if d.no_trap_after_noreturn {
        writeln!(out, "no_trap_after_noreturn")?;
    }
    if d.unreachable_traps {
        writeln!(out, "unreachable_traps")?;
    }
    if d.no_builtins {
        writeln!(out, "no_builtins")?;
    }
    if d.commute_float_nans {
        writeln!(out, "commute_float_nans")?;
    }
    if d.unordered_float_zeros {
        writeln!(out, "unordered_float_zeros")?;
    }
    if d.whole_program {
        writeln!(out, "whole_program")?;
    }
    if let Some(p) = d.personality {
        writeln!(out, "personality @{}", d.funcs[p.index()].name)?;
    }
    if !d.home.is_empty() {
        write!(out, "home")?;
        for h in &d.home {
            write!(out, " {h}")?;
        }
        writeln!(out)?;
    }
    if let Some(dbg) = &d.debug {
        let esc = |s: &str| escape_bytes(s.as_bytes());
        write!(out, "debug {} {} {}", esc(&dbg.producer), esc(&dbg.name), esc(&dbg.comp_dir))?;
        match dbg.level {
            crate::DebugLevel::Full => {}
            crate::DebugLevel::Limited => write!(out, " limited")?,
            crate::DebugLevel::LineTablesOnly => write!(out, " line_tables_only")?,
        }
        writeln!(out)?;
        for f in &dbg.files {
            writeln!(out, "dfile {}", esc(f))?;
        }
        for f in &dbg.funcs {
            let sym = &d.funcs[f.func.index()].name;
            write!(out, "dfunc @{sym} {} {} {}", esc(&f.name), f.file, f.line)?;
            if f.linkage_name != *sym {
                write!(out, " {}", esc(&f.linkage_name))?;
            }
            writeln!(out)?;
        }
    }
    for (i, f) in d.funcs.iter().enumerate() {
        if has_body(FuncId::new(i)) {
            continue;
        }
        write!(out, "decl @{}", f.name)?;
        write_sig(out, &f.sig);
        out.push(' ');
        out.push_str(f.linkage.name());
        write_func_attrs(out, f);
        out.push('\n');
    }
    for dd in &d.datas {
        write!(out, "data @{} {} {} align {}", dd.name, dd.linkage.name(), dd.kind.name(), dd.align)?;
        if dd.kind == DataKind::Zeroed {
            write!(out, " zero {}", dd.bytes.len())?;
        } else {
            out.push_str(" = ");
            write_bytes(out, &dd.bytes);
            for r in &dd.relocs {
                write!(out, " reloc {} {}", r.offset, sym_name(Some(d), r.target))?;
                if r.addend != 0 {
                    write!(out, "{:+}", r.addend)?;
                }
            }
        }
        if dd.used {
            out.push_str(" used");
        }
        if dd.compiler_used {
            out.push_str(" compiler_used");
        }
        if let Some(s) = &dd.section {
            out.push_str(" section ");
            write_bytes(out, s.as_bytes());
        }
        writeln!(out)?;
    }
    for a in &d.data_aliases {
        writeln!(out, "data_alias @{} {} @{}", a.name, a.linkage.name(), d.datas[a.target.index()].name)?;
    }
    Ok(())
}

fn write_func_attrs(s: &mut String, f: &FuncDecl) {
    match f.inline {
        InlineHint::None => {}
        InlineHint::Hint => s.push_str(" inlinehint"),
        InlineHint::Always => s.push_str(" alwaysinline"),
        InlineHint::Never => s.push_str(" noinline"),
    }
    if f.cold {
        s.push_str(" cold");
    }
    if f.noreturn {
        s.push_str(" noreturn");
    }
    if f.nounwind {
        s.push_str(" nounwind");
    }
    if f.drop_glue {
        s.push_str(" dropglue");
    }
    if let Some(tf) = &f.target_features {
        s.push_str(" target_features ");
        write_bytes(s, tf.as_slice().join(",").as_bytes());
    }
    if f.explicit_target_features {
        s.push_str(" explicit_target_features");
    }
    if f.align != 0 {
        let _ = write!(s, " align {}", f.align);
    }
    if let Some(import) = &f.wasm_import {
        s.push_str(" wasmimport ");
        write_bytes(s, import.module.as_bytes());
        s.push(' ');
        write_bytes(s, import.name.as_bytes());
    }
}

pub fn function_to_string(f: &Function, decls: Option<&ModuleDecls>) -> String {
    let mut s = String::new();
    write_function(&mut s, f, decls, None).unwrap();
    s
}

pub fn write_function(out: &mut String, f: &Function, decls: Option<&ModuleDecls>, id: Option<FuncId>) -> fmt::Result {
    write!(out, "func @{}", f.name)?;
    write_sig(out, &f.sig);
    out.push(' ');
    if let (Some(d), Some(id)) = (decls, id) {
        let decl = d.func(id);
        out.push_str(decl.linkage.name());
        write_func_attrs(out, decl);
    } else {
        out.push_str("local");
    }
    out.push_str(" {\n");
    let pairs = |out: &mut String, kw: &str, l: &[(u32, u32)]| -> fmt::Result {
        if !l.is_empty() {
            write!(out, "  {kw}")?;
            for &(a, b) in l {
                write!(out, " {a} {b}")?;
            }
            writeln!(out)?;
        }
        Ok(())
    };
    if let Some(enabled) = f.aarch64_fp16 {
        writeln!(out, "  aarch64_fp16 {}", u8::from(enabled))?;
    }
    if f.stack_protector != crate::StackProtector::None {
        writeln!(out, "  stack_protector {}", f.stack_protector.name())?;
    }
    if f.opt_cap != 0 {
        writeln!(out, "  opt_cap {}", f.opt_cap)?;
    }
    if f.opt_size != crate::OptSize::None {
        writeln!(out, "  opt_size {}", f.opt_size.name())?;
    }
    if f.pre_opt {
        writeln!(out, "  pre_opt {}", f.heap_promoted)?;
    } else if f.heap_promoted != 0 {
        writeln!(out, "  heap_promoted {}", f.heap_promoted)?;
    }
    pairs(out, "ro_args", &f.ro_args)?;
    pairs(out, "deref_args", &f.deref_args)?;
    if !f.noalias_args.is_empty() {
        out.push_str("  noalias_args");
        for a in &f.noalias_args {
            write!(out, " {a}")?;
        }
        out.push('\n');
    }
    if !f.ro_slices.is_empty() {
        out.push_str("  ro_slices");
        for &(p, l, e) in &f.ro_slices {
            write!(out, " {p} {l} {e}")?;
        }
        out.push('\n');
    }
    for (i, s) in f.slots.iter().enumerate() {
        writeln!(out, "  ss{} = slot {} align {}", i, s.size, s.align)?;
    }
    for (i, s) in f.sigs.iter().enumerate() {
        write!(out, "  sig{i} = ")?;
        write_sig(out, s);
        out.push('\n');
    }
    // The source location of the instructions that follow: `loc <file>
    // <line> <column>` (`loc 0`: none). (`loc` and one number other than
    // 0 is a location of before columns: read, never written.)
    let mut loc = 0u64;
    for &b in &f.layout {
        write!(out, "{b}")?;
        let params = f.block_params(b);
        if !params.is_empty() {
            out.push('(');
            for (i, &p) in params.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write!(out, "{}: {}", p, f.value_type(p))?;
            }
            out.push(')');
        }
        out.push(':');
        if f.blocks[b.index()].cold {
            out.push_str(" cold");
        }
        if f.blocks[b.index()].aside {
            out.push_str(" aside");
        }
        out.push('\n');
        for &inst in f.block_insts(b) {
            if !f.locs.is_empty() {
                let l = f.locs.get(inst.index()).copied().unwrap_or(0);
                if l != loc {
                    if l == 0 {
                        out.push_str("  loc 0\n");
                    } else {
                        let (file, line, col) = crate::unpack_loc(l);
                        writeln!(out, "  loc {file} {line} {col}")?;
                    }
                    loc = l;
                }
            }
            out.push_str("  ");
            write_inst(out, f, decls, inst)?;
            out.push('\n');
        }
    }
    if !f.ro_slice_loads.is_empty() {
        out.push_str("  ro_slice_loads");
        for &(p, l, e) in &f.ro_slice_loads {
            write!(out, " {p} {l} {e}")?;
        }
        out.push('\n');
    }
    writeln!(out, "}}")
}

fn sym_name(decls: Option<&ModuleDecls>, s: Symbol) -> impl fmt::Display {
    fmt::from_fn(move |out| {
        if let Some(d) = decls {
            let name = d.symbol_name(s);
            // Functions and data have separate name spaces, so one name can
            // be both: say which is meant (a bare `@name` is the function).
            let shared = match s {
                Symbol::Func(_) => d.data_by_name(name).is_some(),
                Symbol::Data(_) => d.func_by_name(name).is_some(),
            };
            if shared {
                out.write_str(if matches!(s, Symbol::Func(_)) { "func " } else { "data " })?;
            }
        }
        out.write_char('@')?;
        match (decls, s) {
            (Some(d), _) => out.write_str(d.symbol_name(s)),
            (None, Symbol::Func(id)) => write!(out, "{id}"),
            (None, Symbol::Data(id)) => write!(out, "{id}"),
        }
    })
}

fn write_list(out: &mut String, f: &Function, l: ValueList) -> fmt::Result {
    for (i, &v) in f.list(l).iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        write!(out, "{}", f.resolve(v))?;
    }
    Ok(())
}

fn write_bc(out: &mut String, f: &Function, bc: &BlockCall) -> fmt::Result {
    write!(out, "{}", bc.block)?;
    if !bc.args.is_empty() {
        out.push('(');
        write_list(out, f, bc.args)?;
        out.push(')');
    }
    Ok(())
}

fn write_flags(out: &mut String, flags: MemFlags) {
    for &(n, fl) in MemFlags::NAMES {
        if flags.contains(fl) {
            out.push(' ');
            out.push_str(n);
        }
    }
}

fn off(o: i64) -> impl fmt::Display {
    fmt::from_fn(move |out| if o == 0 { Ok(()) } else { write!(out, "{o:+}") })
}

pub fn write_inst(out: &mut String, f: &Function, decls: Option<&ModuleDecls>, inst: Inst) -> fmt::Result {
    let n = f.num_results(inst);
    if n > 0 {
        for (i, r) in f.inst_results(inst).enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            write!(out, "{r}")?;
        }
        out.push_str(" = ");
    }
    let r = |v: Value| f.resolve(v);
    let d = f.inst(inst);
    match *d {
        InstData::Iconst { ty, imm } => write!(out, "iconst.{ty} {imm}"),
        InstData::Fconst { ty, bits } => {
            if ty == Type::F16 {
                write!(out, "fconst.f16 {:#x}", bits as u16)
            } else if ty == Type::F32 {
                write!(out, "fconst.f32 {:#x} ; {}", bits as u32, f32::from_bits(bits as u32))
            } else {
                write!(out, "fconst.f64 {:#x} ; {}", bits, f64::from_bits(bits))
            }
        }
        InstData::Unary { op, ty, arg } => write!(out, "{}.{} {}", op.name(), ty, r(arg)),
        InstData::Binary { op, args } => write!(out, "{} {}, {}", op.name(), r(args[0]), r(args[1])),
        InstData::Overflow { op, args } => write!(out, "{} {}, {}", op.name(), r(args[0]), r(args[1])),
        InstData::Icmp { cc, args } => write!(out, "icmp {} {}, {}", cc.name(), r(args[0]), r(args[1])),
        InstData::Fcmp { cc, args } => write!(out, "fcmp {} {}, {}", cc.name(), r(args[0]), r(args[1])),
        InstData::Select { cond, args } => write!(out, "select {}, {}, {}", r(cond), r(args[0]), r(args[1])),
        InstData::Load { ty, flags, addr, offset } => {
            write!(out, "load.{ty}")?;
            write_flags(out, flags);
            write!(out, " {}{}", r(addr), off(offset as i64))
        }
        InstData::Store { flags, value, addr, offset } => {
            out.push_str("store");
            write_flags(out, flags);
            write!(out, " {}, {}{}", r(value), r(addr), off(offset as i64))
        }
        InstData::VariadicStart => write!(out, "variadic_start"),
        InstData::StackAddr { slot, offset } => write!(out, "stack_addr {}{}", slot, off(offset as i64)),
        InstData::Lifetime { kind, slot } => write!(out, "{} {}", kind.name(), slot),
        InstData::SymbolAddr { sym, offset } => write!(out, "symbol_addr {}{}", sym_name(decls, sym), off(offset as i64)),
        InstData::TlsAddr { data } => write!(out, "tls_addr {}", sym_name(decls, Symbol::Data(data))),
        InstData::Call { callee, args } => {
            write!(out, "call {}(", sym_name(decls, Symbol::Func(callee)))?;
            write_list(out, f, args)?;
            out.push(')');
            Ok(())
        }
        InstData::CallIndirect { sig, callee, args } => {
            write!(out, "call_indirect {}, {}(", sig, r(callee))?;
            write_list(out, f, args)?;
            out.push(')');
            Ok(())
        }
        InstData::MemOp { kind, args } => write!(out, "{} {}, {}, {}", kind.name(), r(args[0]), r(args[1]), r(args[2])),
        InstData::AtomicLoad { ty, order, addr } => write!(out, "atomic_load.{} {} {}", ty, order.name(), r(addr)),
        InstData::AtomicStore { order, value, addr } => {
            write!(out, "atomic_store {} {}, {}", order.name(), r(value), r(addr))
        }
        InstData::AtomicRmw { op, ty, order, addr, value } => {
            write!(out, "atomic_rmw.{} {} {} {}, {}", ty, op.name(), order.name(), r(addr), r(value))
        }
        InstData::AtomicCas { ty, order, addr, expected, replacement } => write!(
            out,
            "atomic_cas.{} {} {}, {}, {}",
            ty,
            order.name(),
            r(addr),
            r(expected),
            r(replacement)
        ),
        InstData::Fence { order } => write!(out, "fence {}", order.name()),
        InstData::Vconst { bits } => write!(out, "vconst {:#x}, {:#x}", bits[0], bits[1]),
        InstData::Splat { shape, arg } => write!(out, "splat.{shape} {}", r(arg)),
        InstData::ExtractLane { shape, lane, arg } => write!(out, "extractlane.{shape} {}, {lane}", r(arg)),
        InstData::InsertLane { shape, lane, args } => {
            write!(out, "insertlane.{shape} {}, {}, {lane}", r(args[0]), r(args[1]))
        }
        InstData::VUnary { op, shape, arg } => write!(out, "v{}.{shape} {}", op.name(), r(arg)),
        InstData::VBinary { op, shape, args } => write!(out, "v{}.{shape} {}, {}", op.name(), r(args[0]), r(args[1])),
        InstData::VIcmp { cc, shape, args } => write!(out, "vicmp.{shape} {} {}, {}", cc.name(), r(args[0]), r(args[1])),
        InstData::VFcmp { cc, shape, args } => write!(out, "vfcmp.{shape} {} {}, {}", cc.name(), r(args[0]), r(args[1])),
        InstData::VSelect { args } => write!(out, "vselect {}, {}, {}", r(args[0]), r(args[1]), r(args[2])),
        InstData::Shuffle { args, idx } => {
            write!(out, "shuffle {}, {}, [", r(args[0]), r(args[1]))?;
            for (i, b) in idx.iter().enumerate() {
                write!(out, "{}{b}", if i > 0 { ", " } else { "" })?;
            }
            write!(out, "]")
        }
        InstData::VBitmask { shape, arg } => write!(out, "vbitmask.{shape} {}", r(arg)),
        InstData::VReduce { op, shape, arg } => write!(out, "vreduce_{}.{shape} {}", op.name(), r(arg)),
        InstData::VConcat { args } => write!(out, "vconcat {}, {}", r(args[0]), r(args[1])),
        InstData::VHalf { hi, arg } => write!(out, "vhalf.{} {}", if hi { "hi" } else { "lo" }, r(arg)),
        InstData::Jump { ref dest } => {
            out.push_str("jump ");
            write_bc(out, f, dest)
        }
        InstData::Brif { cond, ref then_dest, ref else_dest } => {
            write!(out, "brif {}, ", r(cond))?;
            write_bc(out, f, then_dest)?;
            out.push_str(", ");
            write_bc(out, f, else_dest)
        }
        InstData::Switch { arg, table } => {
            let t = &f.switches[table.index()];
            write!(out, "switch {}, ", r(arg))?;
            write_bc(out, f, &t.default)?;
            out.push_str(" [");
            for (i, (v, bc)) in t.cases.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write!(out, "{v}: ")?;
                write_bc(out, f, bc)?;
            }
            out.push(']');
            Ok(())
        }
        InstData::Return { args } => {
            out.push_str("return");
            if !args.is_empty() {
                out.push(' ');
                write_list(out, f, args)?;
            }
            Ok(())
        }
        InstData::Trap { code } => write!(out, "trap {}", code.0),
        InstData::LandingPad => {
            out.push_str("landingpad");
            Ok(())
        }
        InstData::Invoke { ref normal, ref unwind, catch } => {
            out.push_str("invoke ");
            write_bc(out, f, normal)?;
            out.push_str(if catch { ", catch " } else { ", unwind " });
            write_bc(out, f, unwind)
        }
    }
}

impl fmt::Display for Function {
    fn fmt(&self, fmt: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt.write_str(&function_to_string(self, None))
    }
}

impl fmt::Display for Module {
    fn fmt(&self, fmt: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt.write_str(&module_to_string(self))
    }
}
