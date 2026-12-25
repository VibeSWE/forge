//! Inline assembly on aarch64: a small assembler for straight-line templates.
//!
//! Each instruction of the template becomes a call to
//! `__forge_a64_asm_<encoding>_<fields>_<types>`, which the aarch64 backend
//! replaces by that one instruction (`forge_ir::a64_intrinsic::A64_ASM_PREFIX`):
//! `<encoding>` is the instruction word with its register fields zero, and
//! `<fields>` names the field of each result (upper case) and argument
//! (lower case): `d` bits 0-4, `n` 5-9, `a` 10-14, `m` 16-20; a last
//! argument `t` is the old value of the first result's register, for
//! instructions that update it in place (`fcvtn2`).
//!
//! The operands of the `asm!` block are threaded through the instructions
//! as values: an instruction reads the current value of the operands it
//! uses and defines a new value for the ones it writes. That is what the
//! template computes as long as it is straight-line code; the register
//! allocator then picks the registers per instruction. Flags set by one
//! instruction and read by the next survive because the calls are adjacent
//! and the backend treats a raw instruction as clobbering the flags.
//!
//! Supported: scalar floating point arithmetic and conversions (`fsqrt`,
//! `fmadd`, `frintn`, `fcvt`, ...), integer arithmetic and logic on
//! registers and bitmask immediates, compares and conditional selects,
//! `mrs`/`msr`, barriers and hints, loads/stores through a base register,
//! and a few vector instructions (bitwise, compares, `shrn`, `fcvtl`,
//! `fcvtn`). Everything else (labels and branches, explicit registers,
//! exclusive load/store loops, directives) goes out of line, to the system
//! assembler: see [`codegen_out_of_line`], [`codegen_global_asm`] for
//! `global_asm!` and [`codegen_naked_fn`] for naked functions.

use forge_ir::{InstData, Type, Value};
use rustc_abi::BackendRepr;
use rustc_ast::InlineAsmTemplatePiece;
use rustc_middle::mir::InlineAsmOperand;
use rustc_target::asm::{AArch64InlineAsmRegClass, InlineAsmRegClass, InlineAsmRegOrRegClass};

use crate::base::{FunctionCx, codegen_operand, codegen_place};
use crate::place::{CPlace, CValue};

/// Identical wrappers in separate crates must not collide at link time.
/// Hashing the crate ID still deduplicates repeated wrappers within one crate.
fn out_of_line_wrapper_name(prefix: &str, wrapper: &str, stable_crate_id: u64) -> String {
    use std::hash::{Hash, Hasher};

    let mut h = std::collections::hash_map::DefaultHasher::new();
    stable_crate_id.hash(&mut h);
    wrapper.hash(&mut h);
    format!("{prefix}{:016x}", h.finish())
}

#[cfg(test)]
mod wrapper_tests {
    #[test]
    fn out_of_line_wrapper_names_are_crate_unique() {
        for prefix in ["__forge_asm_", "__forge_asm_x86_"] {
            let name = super::out_of_line_wrapper_name(prefix, "ret", 1);
            assert_eq!(name, super::out_of_line_wrapper_name(prefix, "ret", 1));
            assert_ne!(name, super::out_of_line_wrapper_name(prefix, "ret", 2));
        }
    }
}

/// An emitted `asm!` block. With `label` operands, `selector` says how its
/// code ended: 0 when it fell through, `k` when it jumped to the `k`-th
/// `label` operand (counted from 1); see [`exit_stubs`].
pub(crate) struct Emitted {
    pub selector: Option<Value>,
}

/// What a `sym` operand, or a `const` operand that is an address, names.
#[derive(Clone, Copy)]
pub(crate) enum SymTarget<'tcx> {
    Fn(rustc_middle::ty::Instance<'tcx>),
    Static(rustc_span::def_id::DefId),
}

impl<'tcx> SymTarget<'tcx> {
    /// The canonical (Forge IR) name of the symbol.
    pub(crate) fn symbol_name(self, tcx: rustc_middle::ty::TyCtxt<'tcx>) -> &'tcx str {
        let instance = match self {
            SymTarget::Fn(f) => f,
            SymTarget::Static(def_id) => rustc_middle::ty::Instance::mono(tcx, def_id),
        };
        crate::instance_symbol_name(tcx, instance)
    }
}

/// The function a `sym` operand names. Like rustc, what a pointer to the
/// function calls: a `#[track_caller]` function through its shim, the item
/// the collector asked for.
pub(crate) fn sym_fn<'tcx>(fx: &FunctionCx<'_, '_, 'tcx>, value: &rustc_middle::mir::ConstOperand<'tcx>) -> Option<rustc_middle::ty::Instance<'tcx>> {
    let ty = fx.monomorphize(value.const_.ty());
    let &rustc_middle::ty::FnDef(def_id, args) = ty.kind() else { return None };
    rustc_middle::ty::Instance::resolve_for_fn_ptr(fx.tcx, rustc_middle::ty::TypingEnv::fully_monomorphized(), def_id, args.no_bound_vars()?)
}

/// A symbol as assembly text names it. A name with characters outside
/// `[0-9A-Za-z_$.]` (`exit@GLIBC_2.2.5`, a `#[link_name]` of any text) is
/// quoted, as LLVM prints it (rustc's `escape_symbol_name`): bare, the
/// assembler would read it as something else than one symbol.
fn escape_symbol(symbol: &str) -> String {
    if !symbol.is_empty() && symbol.bytes().all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'$' | b'.')) {
        return symbol.to_string();
    }
    let mut escaped = String::with_capacity(symbol.len() + 2);
    escaped.push('"');
    for c in symbol.chars() {
        match c {
            '\n' => escaped.push_str("\\\n"),
            '"' => escaped.push_str("\\\""),
            '\\' => escaped.push_str("\\\\"),
            c => escaped.push(c),
        }
    }
    escaped.push('"');
    escaped
}

/// Assembly text for the symbol of canonical name `name`, `offset` bytes in.
pub(crate) fn symbol_text(name: &str, offset: i64, darwin: bool) -> String {
    let mut text = escape_symbol(&crate::asm_symbol_name(name, darwin));
    if offset != 0 {
        use std::fmt::Write;
        let _ = write!(text, "{offset:+}");
    }
    text
}

/// A `const` operand.
pub(crate) enum ConstText<'tcx> {
    /// A number, as LLVM's backend writes it.
    Int(String),
    /// An address (`asm_const_ptr`), written `symbol+offset`.
    Addr { target: SymTarget<'tcx>, offset: i64 },
}

/// The symbol and offset of a `const` operand that is an address; `Err` is
/// the number LLVM's backend writes for an address with nothing behind it
/// (rustc's `asm_const_ptr_clean`).
pub(crate) fn const_ptr<'tcx>(
    tcx: rustc_middle::ty::TyCtxt<'tcx>,
    ptr: rustc_middle::mir::interpret::Pointer,
    span: rustc_span::Span,
) -> Result<(SymTarget<'tcx>, i64), u64> {
    use rustc_middle::mir::interpret::GlobalAlloc;
    let (prov, offset) = ptr.prov_and_relative_offset();
    let pointer_size = tcx.data_layout.pointer_size();
    let signed = pointer_size.sign_extend(u128::from(offset.bytes())) as i64;
    match tcx.global_alloc(prov.alloc_id()) {
        GlobalAlloc::Static(def_id) => Ok((SymTarget::Static(def_id), signed)),
        GlobalAlloc::Function { instance, .. } => Ok((SymTarget::Fn(instance), signed)),
        GlobalAlloc::TypeId { .. } => Err(offset.bytes()),
        GlobalAlloc::Memory(alloc) if alloc.inner().len() == 0 => {
            Err(pointer_size.truncate(u128::from(alloc.inner().align.bytes().wrapping_add(offset.bytes()))) as u64)
        }
        // Their data has a name of its own in each codegen unit only.
        GlobalAlloc::Memory(_) | GlobalAlloc::VTable(..) => tcx.dcx().span_fatal(
            span,
            "rustc_codegen_forge does not support an assembly `const` operand that points into an unnamed constant; point it to a `static` or a function",
        ),
    }
}

/// The text of an `asm!` `const` operand, as LLVM's backend writes it
/// (`asm_const_to_str`): a negative `i8`..`i32` is negative, not the
/// unsigned bits the constant is stored with.
pub(crate) fn const_operand_text<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, value: &rustc_middle::mir::ConstOperand<'tcx>) -> Option<ConstText<'tcx>> {
    use rustc_middle::mir::ConstValue;
    use rustc_middle::mir::interpret::Scalar;
    if let (ConstValue::Scalar(Scalar::Ptr(ptr, _)), _) = crate::constant::eval_constant(fx, value) {
        return Some(match const_ptr(fx.tcx, ptr, value.span) {
            Ok((target, offset)) => ConstText::Addr { target, offset },
            Err(bits) => ConstText::Int(bits.to_string()),
        });
    }
    let v = crate::constant::codegen_constant_operand(fx, value);
    let layout = v.layout();
    if !layout.backend_repr.is_scalar() {
        return None;
    }
    let v = v.load_scalar(fx);
    let &InstData::Iconst { imm, .. } = fx.bcx.func.value_inst_data(v)? else { return None };
    // Narrow constants hold their bits masked to the width; wider ones the
    // low 64 bits sign-extended.
    let bits = (imm as i128 as u128) & layout.size.unsigned_int_max();
    let int = rustc_middle::ty::ScalarInt::try_from_uint(bits, layout.size)?;
    Some(ConstText::Int(rustc_codegen_ssa::common::asm_const_to_str(fx.tcx, value.span, int, layout)))
}

/// The stem of the labels a block with `label` operands jumps to. An
/// out-of-line wrapper adds its own hash: the labels of every wrapper of a
/// crate live in one assembly file.
pub(crate) const EXIT_LABEL: &str = "forge_asm_exit_";

/// The prefix of a label the assembler keeps out of the symbol table.
pub(crate) fn local_label_prefix(darwin: bool) -> &'static str {
    if darwin { "L" } else { ".L" }
}

/// The label the template names for its `k`-th `label` operand (from 1).
pub(crate) fn exit_label(local: &str, k: usize) -> String {
    format!("{local}{EXIT_LABEL}{k}")
}

/// What follows the template of a block with `labels` `label` operands.
/// Code that falls through records 0; each label is a stub that records its
/// number; all meet at one end, where the caller reads the record and
/// branches on it. `record(k)` is the instruction that records `k` (it must
/// leave every operand register alone), `jump` the unconditional branch.
pub(crate) fn exit_stubs(local: &str, labels: usize, jump: &str, record: impl Fn(usize) -> String) -> String {
    use std::fmt::Write;
    let end = format!("{local}{EXIT_LABEL}end");
    let mut s = format!("{}\t{jump} {end}\n", record(0));
    for k in 1..=labels {
        let _ = write!(s, "{}:\n{}", exit_label(local, k), record(k));
        if k < labels {
            let _ = writeln!(s, "\t{jump} {end}");
        }
    }
    let _ = writeln!(s, "{end}:");
    s
}

#[derive(Clone, Copy, PartialEq)]
enum Class {
    /// `reg`: x0-x30.
    Gpr,
    /// `vreg`: v0-v31.
    Vreg,
}

/// One operand of the `asm!` block.
enum Slot<'tcx> {
    Reg {
        /// Type the value travels in: i32/i64 in general registers,
        /// f32/f64/v128 in vector registers.
        carrier: Type,
        /// Current value (`None`: an output nothing has written yet).
        value: Option<Value>,
        out: Option<CPlace<'tcx>>,
    },
    Ignored,
}

/// One parsed operand of an instruction.
#[derive(Debug)]
enum Arg {
    /// `{op:modifier}suffix`
    Reg { op: usize, modifier: Option<char>, suffix: String },
    Imm(i64),
    /// `[{op}]`
    Mem(usize),
    Name(String),
}

/// An assembled instruction: the word and the operands in its fields.
struct Enc {
    word: u32,
    defs: Vec<(char, usize)>,
    uses: Vec<(char, usize)>,
}

const PH_OPEN: char = '\u{1}';
const PH_CLOSE: char = '\u{2}';

/// Translates the block if every instruction is supported. Returns false,
/// having emitted nothing that matters, to let the caller handle it.
pub(crate) fn try_codegen_aarch64<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    template: &[InlineAsmTemplatePiece],
    operands: &[InlineAsmOperand<'tcx>],
    options: rustc_ast::InlineAsmOptions,
) -> bool {
    // Template text with placeholders marked, comments removed.
    let mut text = String::new();
    for piece in template {
        match piece {
            InlineAsmTemplatePiece::String(s) => text.push_str(s),
            InlineAsmTemplatePiece::Placeholder { operand_idx, modifier, .. } => {
                text.push(PH_OPEN);
                text.push_str(&operand_idx.to_string());
                text.push(':');
                if let Some(m) = modifier {
                    text.push(*m);
                }
                text.push(PH_CLOSE);
            }
        }
    }
    // Like LLVM's assemblers: on Darwin `;` starts a comment and `%%`
    // separates statements; elsewhere `;` separates them.
    let darwin = fx.tcx.sess.target.is_like_darwin;
    let text = strip_comments(&text, darwin);
    let text = if darwin { text.replace("%%", "\n") } else { text.replace(';', "\n") };
    let statements: Vec<&str> = text.split('\n').map(str::trim).filter(|s| !s.is_empty()).collect();
    if statements.is_empty() {
        return false;
    }
    // Operand classes and constants (no code yet).
    let mut kinds: Vec<Option<(Class, bool)>> = Vec::new(); // (class, is constant)
    let mut consts: Vec<Option<i64>> = Vec::new();
    for op in operands {
        let class = |reg: &InlineAsmRegOrRegClass| match reg {
            InlineAsmRegOrRegClass::RegClass(InlineAsmRegClass::AArch64(AArch64InlineAsmRegClass::reg)) => Some(Class::Gpr),
            InlineAsmRegOrRegClass::RegClass(InlineAsmRegClass::AArch64(
                AArch64InlineAsmRegClass::vreg | AArch64InlineAsmRegClass::vreg_low16,
            )) => Some(Class::Vreg),
            _ => None,
        };
        let (kind, c) = match op {
            // An explicit register: no placeholder can name it and none of
            // the supported instructions uses a register implicitly, so an
            // input or a clobber is just dropped (objc2's marker pins a
            // value to x0). An output would need the register's value.
            InlineAsmOperand::In { reg: InlineAsmRegOrRegClass::Reg(_), .. }
            | InlineAsmOperand::Out { reg: InlineAsmRegOrRegClass::Reg(_), place: None, .. }
            | InlineAsmOperand::InOut { reg: InlineAsmRegOrRegClass::Reg(_), out_place: None, .. } => (None, None),
            InlineAsmOperand::In { reg, .. } | InlineAsmOperand::Out { reg, .. } | InlineAsmOperand::InOut { reg, .. } => {
                let Some(c) = class(reg) else { return false };
                (Some((c, false)), None)
            }
            InlineAsmOperand::Const { value } => {
                let Some(ConstText::Int(text)) = const_operand_text(fx, value) else { return false };
                let Some(c) = parse_int(&text) else { return false };
                (Some((Class::Gpr, true)), Some(c))
            }
            InlineAsmOperand::SymFn { .. } | InlineAsmOperand::SymStatic { .. } | InlineAsmOperand::Label { .. } => return false,
        };
        kinds.push(kind);
        consts.push(c);
    }
    let class_of = |op: usize| kinds.get(op).copied().flatten().filter(|k| !k.1).map(|k| k.0);
    // Assemble everything first: nothing is emitted for a block with an
    // unsupported instruction.
    let mut encs = Vec::new();
    for st in &statements {
        let (mn, rest) = st.split_once(char::is_whitespace).unwrap_or((st, ""));
        let mut args = Vec::new();
        for a in split_operands(rest) {
            let Some(arg) = parse_arg(a, &consts) else { return false };
            args.push(arg);
        }
        let Some(enc) = assemble(&mn.to_ascii_lowercase(), &args, &class_of) else { return false };
        encs.push(enc);
    }
    // Operand values.
    let mut slots: Vec<Slot<'tcx>> = Vec::new();
    for (i, op) in operands.iter().enumerate() {
        let slot = match op {
            _ if kinds[i].is_none() => Slot::Ignored,
            InlineAsmOperand::Const { .. } => Slot::Ignored,
            InlineAsmOperand::In { value, .. } => {
                let v = codegen_operand(fx, value);
                let Some((carrier, v)) = to_carrier(fx, v, class_of(i).unwrap()) else { return false };
                Slot::Reg { carrier, value: Some(v), out: None }
            }
            InlineAsmOperand::InOut { in_value, out_place, .. } => {
                let v = codegen_operand(fx, in_value);
                let Some((carrier, v)) = to_carrier(fx, v, class_of(i).unwrap()) else { return false };
                let out = out_place.map(|p| codegen_place(fx, p));
                Slot::Reg { carrier, value: Some(v), out }
            }
            InlineAsmOperand::Out { place, .. } => {
                let class = class_of(i).unwrap();
                let out = place.map(|p| codegen_place(fx, p));
                let carrier = match &out {
                    Some(p) => match carrier_of(fx, p.layout(), class) {
                        Some(c) => c,
                        None => return false,
                    },
                    None if class == Class::Gpr => Type::I64,
                    None => Type::V128,
                };
                Slot::Reg { carrier, value: None, out }
            }
            _ => unreachable!(),
        };
        slots.push(slot);
    }
    // Validate carrier widths for dotprod / i8mm instructions before emitting
    // any IR so a mismatched width falls back cleanly to out-of-line assembly.
    for enc in &encs {
        if let Some((_, is_64)) = dot_mmla_intrinsic(enc.word) {
            for &(_, op) in enc.defs.iter().chain(&enc.uses) {
                let Slot::Reg { carrier, .. } = slots[op] else { return false };
                let ok = if is_64 { matches!(carrier, Type::F64 | Type::V128) } else { carrier == Type::V128 };
                if !ok {
                    return false;
                }
            }
        }
    }
    let nomem = options.contains(rustc_ast::InlineAsmOptions::NOMEM);
    // One call per instruction.
    for enc in encs {
        if nomem && let Some((sym, is_64)) = dot_mmla_intrinsic(enc.word) {
            let od = enc.defs[0].1;
            let on = enc.uses[0].1;
            let om = enc.uses[1].1;
            let load_arg = |fx: &mut FunctionCx<'_, '_, 'tcx>, slots: &[Slot<'tcx>], op: usize| -> Value {
                let Slot::Reg { carrier, value, .. } = slots[op] else { unreachable!() };
                let v = match value {
                    Some(v) => v,
                    None => zero(fx, carrier),
                };
                if is_64 && carrier == Type::F64 {
                    fx.bcx.splat(forge_ir::VecShape::F64x2, v)
                } else {
                    v
                }
            };
            let acc = load_arg(fx, &slots, od);
            let a = load_arg(fx, &slots, on);
            let b = load_arg(fx, &slots, om);
            let mut r = fx.lib_call(sym, &[Type::V128; 3], &[Type::V128], &[acc, a, b])[0];
            let Slot::Reg { carrier, value, .. } = &mut slots[od] else { unreachable!() };
            if is_64 && *carrier == Type::F64 {
                r = fx.bcx.extract_lane(forge_ir::VecShape::F64x2, r, 0);
            }
            *value = Some(r);
            continue;
        }
        let mut fields = String::new();
        let mut types = String::new();
        let (mut params, mut rets, mut vals) = (Vec::new(), Vec::new(), Vec::new());
        for &(f, op) in &enc.defs {
            let Slot::Reg { carrier, .. } = slots[op] else { unreachable!() };
            fields.push(f.to_ascii_uppercase());
            types.push_str(&carrier.to_string());
            rets.push(carrier);
        }
        for &(f, op) in &enc.uses {
            let Slot::Reg { carrier, value, .. } = slots[op] else { unreachable!() };
            let v = match value {
                Some(v) => v,
                // Reading an output before writing it: any value will do.
                None => zero(fx, carrier),
            };
            fields.push(f);
            types.push_str(&carrier.to_string());
            params.push(carrier);
            vals.push(v);
        }
        let name = format!("{}{:08x}_{fields}_{types}", forge_ir::a64_intrinsic::A64_ASM_PREFIX, enc.word);
        let results = fx.lib_call(&name, &params, &rets, &vals);
        for (&(_, op), r) in enc.defs.iter().zip(results) {
            let Slot::Reg { value, .. } = &mut slots[op] else { unreachable!() };
            *value = Some(r);
        }
    }
    // Outputs.
    for slot in slots {
        let Slot::Reg { carrier, value, out: Some(place), .. } = slot else { continue };
        let v = match value {
            Some(v) => v,
            None => zero(fx, carrier),
        };
        let v = from_carrier(fx, v, place.layout());
        place.write_cvalue(fx, CValue::by_val(v, place.layout()));
    }
    true
}

fn strip_comments(text: &str, semicolon: bool) -> String {
    let mut out = String::new();
    let mut rest = text;
    while !rest.is_empty() {
        if let Some(r) = rest.strip_prefix("/*") {
            rest = r.find("*/").map_or("", |e| &r[e + 2..]);
            out.push(' ');
        } else if rest.starts_with("//") || (semicolon && rest.starts_with(';')) {
            rest = rest.find('\n').map_or("", |e| &rest[e..]);
        } else {
            let c = rest.chars().next().unwrap();
            out.push(c);
            rest = &rest[c.len_utf8()..];
        }
    }
    out
}

/// Splits at commas outside brackets.
fn split_operands(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let (mut depth, mut start) = (0, 0);
    for (i, c) in s.char_indices() {
        match c {
            '[' => depth += 1,
            ']' => depth -= 1,
            ',' if depth == 0 => {
                out.push(s[start..i].trim());
                start = i + 1;
            }
            _ => {}
        }
    }
    let last = s[start..].trim();
    if !last.is_empty() || !out.is_empty() {
        out.push(last);
    }
    out
}

fn parse_int(s: &str) -> Option<i64> {
    let s = s.trim();
    let (neg, s) = match s.strip_prefix('-') {
        Some(r) => (true, r),
        None => (false, s),
    };
    // Up to 64 bits, kept as their two's complement value.
    let v = match s.strip_prefix("0x") {
        Some(h) => u64::from_str_radix(h, 16).ok()?,
        None => s.parse::<u64>().ok()?,
    } as i64;
    Some(if neg { v.wrapping_neg() } else { v })
}

fn parse_arg(s: &str, consts: &[Option<i64>]) -> Option<Arg> {
    let placeholder = |s: &str| -> Option<(usize, Option<char>, String)> {
        let body = s.strip_prefix(PH_OPEN)?;
        let (inner, suffix) = body.split_once(PH_CLOSE)?;
        let (idx, modifier) = inner.split_once(':')?;
        Some((idx.parse().ok()?, modifier.chars().next(), suffix.trim().to_ascii_lowercase()))
    };
    let s = s.trim();
    if let Some(inner) = s.strip_prefix('[') {
        let (op, modifier, suffix) = placeholder(inner.strip_suffix(']')?.trim())?;
        return (suffix.is_empty() && matches!(modifier, None | Some('x')) && consts.get(op)?.is_none()).then_some(Arg::Mem(op));
    }
    let imm = s.strip_prefix('#').unwrap_or(s).trim();
    if let Some((op, modifier, suffix)) = placeholder(imm) {
        return match consts.get(op)? {
            Some(c) => suffix.is_empty().then_some(Arg::Imm(*c)),
            None if imm.len() == s.len() => Some(Arg::Reg { op, modifier, suffix }),
            None => None,
        };
    }
    if let Some(v) = parse_int(imm) {
        return Some(Arg::Imm(v));
    }
    let name = s.to_ascii_lowercase();
    (!name.is_empty() && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')).then_some(Arg::Name(name))
}

fn cond_code(name: &str) -> Option<u32> {
    Some(match name {
        "eq" => 0,
        "ne" => 1,
        "cs" | "hs" => 2,
        "cc" | "lo" => 3,
        "mi" => 4,
        "pl" => 5,
        "vs" => 6,
        "vc" => 7,
        "hi" => 8,
        "ls" => 9,
        "ge" => 10,
        "lt" => 11,
        "gt" => 12,
        "le" => 13,
        "al" => 14,
        _ => return None,
    })
}

/// `(op0 - 2) : op1 : CRn : CRm : op2` of a system register.
fn sysreg(name: &str) -> Option<u32> {
    let enc = |op0: u32, op1: u32, crn: u32, crm: u32, op2: u32| ((op0 - 2) << 14) | (op1 << 11) | (crn << 7) | (crm << 3) | op2;
    Some(match name {
        "nzcv" => enc(3, 3, 4, 2, 0),
        "daif" => enc(3, 3, 4, 2, 1),
        "dit" => enc(3, 3, 4, 2, 5),
        "fpcr" => enc(3, 3, 4, 4, 0),
        "fpsr" => enc(3, 3, 4, 4, 1),
        "tpidr_el0" => enc(3, 3, 13, 0, 2),
        "tpidrro_el0" => enc(3, 3, 13, 0, 3),
        "cntfrq_el0" => enc(3, 3, 14, 0, 0),
        "cntpct_el0" => enc(3, 3, 14, 0, 1),
        "cntvct_el0" => enc(3, 3, 14, 0, 2),
        "ctr_el0" => enc(3, 3, 0, 0, 1),
        "dczid_el0" => enc(3, 3, 0, 0, 7),
        "midr_el1" => enc(3, 0, 0, 0, 0),
        "id_aa64pfr0_el1" => enc(3, 0, 0, 4, 0),
        "id_aa64pfr1_el1" => enc(3, 0, 0, 4, 1),
        "id_aa64isar0_el1" => enc(3, 0, 0, 6, 0),
        "id_aa64isar1_el1" => enc(3, 0, 0, 6, 1),
        "id_aa64isar2_el1" => enc(3, 0, 0, 6, 2),
        "id_aa64mmfr2_el1" => enc(3, 0, 0, 7, 2),
        _ => {
            // s<op0>_<op1>_c<n>_c<m>_<op2>
            let mut it = name.strip_prefix('s')?.split('_');
            let op0: u32 = it.next()?.parse().ok()?;
            let op1: u32 = it.next()?.parse().ok()?;
            let crn: u32 = it.next()?.strip_prefix('c')?.parse().ok()?;
            let crm: u32 = it.next()?.strip_prefix('c')?.parse().ok()?;
            let op2: u32 = it.next()?.parse().ok()?;
            if it.next().is_some() || !(2..=3).contains(&op0) || op1 > 7 || crn > 15 || crm > 15 || op2 > 7 {
                return None;
            }
            enc(op0, op1, crn, crm, op2)
        }
    })
}

fn barrier_option(name: &str) -> Option<u32> {
    Some(match name {
        "sy" => 15,
        "st" => 14,
        "ld" => 13,
        "ish" => 11,
        "ishst" => 10,
        "ishld" => 9,
        "nsh" => 7,
        "nshst" => 6,
        "nshld" => 5,
        "osh" => 3,
        "oshst" => 2,
        "oshld" => 1,
        _ => return None,
    })
}

/// `N:immr:imms` of a bitmask immediate: a rotated run of ones repeated
/// every 2, 4, .. or 64 bits.
fn logical_imm(value: u64, wide: bool) -> Option<u32> {
    if !wide && value >> 32 != 0 {
        return None;
    }
    let v = if wide { value } else { value | (value << 32) };
    if v == 0 || v == u64::MAX {
        return None;
    }
    // The smallest element whose repetition gives `v`.
    let mut size = 64u32;
    while size > 2 {
        let half = size / 2;
        let mask = (1u64 << half) - 1;
        if v & mask != (v >> half) & mask {
            break;
        }
        size = half;
    }
    let mask = if size == 64 { u64::MAX } else { (1u64 << size) - 1 };
    let e = v & mask;
    let ones = e.count_ones();
    for r in 0..size {
        let rot = if r == 0 { e } else { ((e >> r) | (e << (size - r))) & mask };
        if rot == (1u64 << ones) - 1 {
            let immr = (size - r) % size;
            let imms = (!(size * 2 - 1) & 0x3f) | (ones - 1);
            return Some((u32::from(size == 64) << 12) | (immr << 6) | imms);
        }
    }
    None
}

/// A general register operand: `Ok((operand, is 64-bit))`, or `Err(is
/// 64-bit)` for the zero register written out.
type Gpr = Result<(usize, bool), bool>;

fn assemble(mn: &str, args: &[Arg], class_of: &dyn Fn(usize) -> Option<Class>) -> Option<Enc> {
    let gpr = |a: &Arg| -> Option<Gpr> {
        match a {
            Arg::Reg { op, modifier, suffix } if suffix.is_empty() && class_of(*op) == Some(Class::Gpr) => match modifier {
                None | Some('x') => Some(Ok((*op, true))),
                Some('w') => Some(Ok((*op, false))),
                _ => None,
            },
            Arg::Name(n) if n == "xzr" => Some(Err(true)),
            Arg::Name(n) if n == "wzr" => Some(Err(false)),
            _ => None,
        }
    };
    // Scalar floating point register: (operand, ftype) with ftype 0 = s, 1 = d, 3 = h.
    let fpr = |a: &Arg| -> Option<(usize, u32)> {
        match a {
            Arg::Reg { op, modifier, suffix } if suffix.is_empty() && class_of(*op) == Some(Class::Vreg) => match modifier {
                Some('s') => Some((*op, 0)),
                Some('d') => Some((*op, 1)),
                Some('h') => Some((*op, 3)),
                _ => None,
            },
            _ => None,
        }
    };
    // Vector register with an arrangement: (operand, Q, size).
    let vec = |a: &Arg| -> Option<(usize, u32, u32)> {
        match a {
            Arg::Reg { op, modifier: None | Some('v'), suffix } if class_of(*op) == Some(Class::Vreg) => {
                let (q, size) = match suffix.as_str() {
                    ".16b" => (1, 0),
                    ".8b" => (0, 0),
                    ".8h" => (1, 1),
                    ".4h" => (0, 1),
                    ".4s" => (1, 2),
                    ".2s" => (0, 2),
                    ".2d" => (1, 3),
                    _ => return None,
                };
                Some((*op, q, size))
            }
            _ => None,
        }
    };
    let mem = |a: &Arg| match a {
        Arg::Mem(op) if class_of(*op) == Some(Class::Gpr) => Some(*op),
        _ => None,
    };
    let is64 = |g: &Gpr| match g {
        Ok((_, w)) | Err(w) => *w,
    };
    // Builds an encoding from general registers in fields; `Err` (the zero
    // register) sets the field to 31. All registers must have one width.
    let int = |base: u32, defs: &[(char, &Gpr)], uses: &[(char, &Gpr)], sized: bool| -> Option<Enc> {
        let wide = is64(defs.first().or(uses.first())?.1);
        if defs.iter().chain(uses).any(|(_, g)| is64(g) != wide) {
            return None;
        }
        let mut e = Enc { word: base | if sized && wide { 1 << 31 } else { 0 }, defs: Vec::new(), uses: Vec::new() };
        let shift = |f: char| match f {
            'd' => 0,
            'n' => 5,
            'a' => 10,
            _ => 16,
        };
        for (f, g) in defs {
            match g {
                Ok((op, _)) => e.defs.push((*f, *op)),
                Err(_) => e.word |= 31 << shift(*f),
            }
        }
        for (f, g) in uses {
            match g {
                Ok((op, _)) => e.uses.push((*f, *op)),
                Err(_) => e.word |= 31 << shift(*f),
            }
        }
        Some(e)
    };
    let plain = |word: u32| Some(Enc { word, defs: Vec::new(), uses: Vec::new() });
    let zr64: Gpr = Err(true);
    let zr32: Gpr = Err(false);
    let zr_like = |g: &Gpr| if is64(g) { zr64 } else { zr32 };

    match (mn, args) {
        // ---- hints and barriers
        ("nop", []) => plain(0xD503_201F),
        ("yield", []) => plain(0xD503_203F),
        ("sb", []) => plain(0xD503_30FF),
        ("csdb", []) => plain(0xD503_229F),
        ("isb", []) => plain(0xD503_3FDF),
        ("isb", [Arg::Name(n)]) if n == "sy" => plain(0xD503_3FDF),
        ("dsb", [Arg::Name(n)]) => plain(0xD503_309F | (barrier_option(n)? << 8)),
        ("dmb", [Arg::Name(n)]) => plain(0xD503_30BF | (barrier_option(n)? << 8)),

        // ---- system registers
        ("mrs", [d, Arg::Name(n)]) => match gpr(d)? {
            Ok((op, true)) => Some(Enc { word: 0xD530_0000 | (sysreg(n)? << 5), defs: vec![('d', op)], uses: Vec::new() }),
            _ => None,
        },
        ("msr", [Arg::Name(n), Arg::Imm(v)]) if (0..16).contains(v) => {
            let (op1, op2) = match n.as_str() {
                "dit" => (3, 2),
                "ssbs" => (3, 1),
                "tco" => (3, 4),
                _ => return None,
            };
            plain(0xD500_401F | (op1 << 16) | ((*v as u32) << 8) | (op2 << 5))
        }
        ("msr", [Arg::Name(n), t]) => match gpr(t)? {
            Ok((op, true)) => Some(Enc { word: 0xD510_0000 | (sysreg(n)? << 5), defs: Vec::new(), uses: vec![('d', op)] }),
            Err(true) => plain(0xD510_0000 | (sysreg(n)? << 5) | 31),
            _ => None,
        },

        // ---- scalar floating point
        ("fmov", [d, n]) if gpr(d).is_some() || gpr(n).is_some() => {
            // Between a general and a floating point register, bit for bit.
            if let (Some(Ok((od, wide))), Some((on, t))) = (gpr(d), fpr(n)) {
                let word = match (wide, t) {
                    (true, 1) => 0x9E66_0000,
                    (false, 0) => 0x1E26_0000,
                    _ => return None,
                };
                Some(Enc { word, defs: vec![('d', od)], uses: vec![('n', on)] })
            } else if let (Some((od, t)), Some(Ok((on, wide)))) = (fpr(d), gpr(n)) {
                let word = match (wide, t) {
                    (true, 1) => 0x9E67_0000,
                    (false, 0) => 0x1E27_0000,
                    _ => return None,
                };
                Some(Enc { word, defs: vec![('d', od)], uses: vec![('n', on)] })
            } else {
                None
            }
        }

        ("fmov" | "fabs" | "fneg" | "fsqrt" | "frintn" | "frintp" | "frintm" | "frintz" | "frinta" | "frintx" | "frinti", [d, n]) => {
            let ((od, td), (on, tn)) = (fpr(d)?, fpr(n)?);
            let opcode = match mn {
                "fmov" => 0,
                "fabs" => 1,
                "fneg" => 2,
                "fsqrt" => 3,
                "frintn" => 8,
                "frintp" => 9,
                "frintm" => 10,
                "frintz" => 11,
                "frinta" => 12,
                "frintx" => 14,
                _ => 15,
            };
            (td == tn).then(|| Enc { word: 0x1E20_4000 | (td << 22) | (opcode << 15), defs: vec![('d', od)], uses: vec![('n', on)] })
        }
        ("fcvt", [d, n]) => {
            let ((od, td), (on, tn)) = (fpr(d)?, fpr(n)?);
            let opcode = match td {
                0 => 4,
                1 => 5,
                _ => 7,
            };
            (td != tn).then(|| Enc { word: 0x1E20_4000 | (tn << 22) | (opcode << 15), defs: vec![('d', od)], uses: vec![('n', on)] })
        }
        ("fmul" | "fdiv" | "fadd" | "fsub" | "fmax" | "fmin" | "fmaxnm" | "fminnm" | "fnmul", [d, n, m]) => {
            let ((od, td), (on, tn), (om, tm)) = (fpr(d)?, fpr(n)?, fpr(m)?);
            let base = match mn {
                "fmul" => 0x1E20_0800,
                "fdiv" => 0x1E20_1800,
                "fadd" => 0x1E20_2800,
                "fsub" => 0x1E20_3800,
                "fmax" => 0x1E20_4800,
                "fmin" => 0x1E20_5800,
                "fmaxnm" => 0x1E20_6800,
                "fminnm" => 0x1E20_7800,
                _ => 0x1E20_8800,
            };
            (td == tn && td == tm).then(|| Enc { word: base | (td << 22), defs: vec![('d', od)], uses: vec![('n', on), ('m', om)] })
        }
        ("fmadd" | "fmsub" | "fnmadd" | "fnmsub", [d, n, m, a]) => {
            let ((od, td), (on, tn), (om, tm), (oa, ta)) = (fpr(d)?, fpr(n)?, fpr(m)?, fpr(a)?);
            let base = match mn {
                "fmadd" => 0x1F00_0000,
                "fmsub" => 0x1F00_8000,
                "fnmadd" => 0x1F20_0000,
                _ => 0x1F20_8000,
            };
            (td == tn && td == tm && td == ta)
                .then(|| Enc { word: base | (td << 22), defs: vec![('d', od)], uses: vec![('n', on), ('m', om), ('a', oa)] })
        }

        // ---- vectors
        ("and" | "orr" | "eor" | "bic" | "orn" | "cmeq" | "cmgt" | "cmge" | "cmhi" | "cmhs" | "add" | "sub", [d, n, m]) if vec(d).is_some() => {
            let ((od, qd, sd), (on, qn, sn), (om, qm, sm)) = (vec(d)?, vec(n)?, vec(m)?);
            let (base, sized) = match mn {
                "and" => (0x0E20_1C00, false),
                "orr" => (0x0EA0_1C00, false),
                "eor" => (0x2E20_1C00, false),
                "bic" => (0x0E60_1C00, false),
                "orn" => (0x0EE0_1C00, false),
                "cmeq" => (0x2E20_8C00, true),
                "cmgt" => (0x0E20_3400, true),
                "cmge" => (0x0E20_3C00, true),
                "cmhi" => (0x2E20_3400, true),
                "cmhs" => (0x2E20_3C00, true),
                "add" => (0x0E20_8400, true),
                _ => (0x2E20_8400, true),
            };
            // Bitwise operations exist on bytes only.
            ((qd, sd) == (qn, sn) && (qd, sd) == (qm, sm) && (sized || sd == 0)).then(|| Enc {
                word: base | (qd << 30) | if sized { sd << 22 } else { 0 },
                defs: vec![('d', od)],
                uses: vec![('n', on), ('m', om)],
            })
        }
        ("smmla" | "ummla" | "usmmla", [d, n, m]) => {
            let ((od, qd, sd), (on, qn, sn), (om, qm, sm)) = (vec(d)?, vec(n)?, vec(m)?);
            ((qd, sd) == (1, 2) && (qn, sn) == (1, 0) && (qm, sm) == (1, 0)).then(|| {
                let word = match mn {
                    "smmla" => 0x4E80_A400,
                    "ummla" => 0x6E80_A400,
                    _ => 0x4E80_AC00,
                };
                Enc { word, defs: vec![('d', od)], uses: vec![('n', on), ('m', om), ('t', od)] }
            })
        }
        ("sdot" | "udot" | "usdot", [d, n, m]) => {
            let ((od, qd, sd), (on, qn, sn), (om, qm, sm)) = (vec(d)?, vec(n)?, vec(m)?);
            (sd == 2 && sn == 0 && sm == 0 && qn == qd && qm == qd).then(|| {
                let base = match mn {
                    "sdot" => 0x0E80_9400,
                    "udot" => 0x2E80_9400,
                    _ => 0x0E80_9C00,
                };
                Enc { word: base | (qd << 30), defs: vec![('d', od)], uses: vec![('n', on), ('m', om), ('t', od)] }
            })
        }
        ("shrn", [d, n, Arg::Imm(k)]) => {
            let ((od, qd, sd), (on, qn, sn)) = (vec(d)?, vec(n)?);
            let esize = 8i64 << sd;
            (qd == 0 && qn == 1 && sn == sd + 1 && sd < 3 && (1..=esize).contains(k)).then(|| Enc {
                word: 0x0F00_8400 | (((2 * esize - *k) as u32) << 16),
                defs: vec![('d', od)],
                uses: vec![('n', on)],
            })
        }
        ("fcvtl" | "fcvtl2" | "fcvtn" | "fcvtn2", [d, n]) => {
            let ((od, qd, sd), (on, qn, sn)) = (vec(d)?, vec(n)?);
            let second = mn.ends_with('2');
            // The wide side has 4 s or 2 d lanes; the narrow side half that
            // width, in the low half or (`2` forms) the high half.
            let (wide, narrow) = if mn.starts_with("fcvtl") { ((qd, sd), (qn, sn)) } else { ((qn, sn), (qd, sd)) };
            if wide.0 != 1 || !(2..=3).contains(&wide.1) || narrow.1 + 1 != wide.1 || narrow.0 != u32::from(second) {
                return None;
            }
            let base = if mn.starts_with("fcvtl") { 0x0E21_7800 } else { 0x0E21_6800 };
            let word = base | (u32::from(second) << 30) | ((wide.1 - 2) << 22);
            let mut uses = vec![('n', on)];
            if mn == "fcvtn2" {
                // Keeps the low half of the destination.
                uses.push(('t', od));
            }
            Some(Enc { word, defs: vec![('d', od)], uses })
        }

        // ---- integer arithmetic and logic
        ("and" | "orr" | "eor" | "ands", [d, n, Arg::Imm(v)]) => {
            let base = match mn {
                "and" => 0x1200_0000,
                "orr" => 0x3200_0000,
                "eor" => 0x5200_0000,
                _ => 0x7200_0000,
            };
            let (d, n) = (gpr(d)?, gpr(n)?);
            let bits = logical_imm(*v as u64, is64(&d))?;
            // Register 31 is the stack pointer as the destination of all but `ands`.
            ((d.is_ok() || mn == "ands") && n.is_ok()).then(|| int(base | (bits << 10), &[('d', &d)], &[('n', &n)], true)).flatten()
        }
        ("tst", [n, Arg::Imm(v)]) => {
            let n = gpr(n)?;
            let bits = logical_imm(*v as u64, is64(&n))?;
            n.is_ok().then(|| int(0x7200_001F | (bits << 10), &[], &[('n', &n)], true)).flatten()
        }
        ("add" | "adds" | "sub" | "subs", [d, n, Arg::Imm(v)]) if (0..4096).contains(v) => {
            let base = match mn {
                "add" => 0x1100_0000,
                "adds" => 0x3100_0000,
                "sub" => 0x5100_0000,
                _ => 0x7100_0000,
            };
            // Register 31 is the stack pointer here: no zero register.
            let (d, n) = (gpr(d)?, gpr(n)?);
            (d.is_ok() && n.is_ok()).then(|| int(base | ((*v as u32) << 10), &[('d', &d)], &[('n', &n)], true)).flatten()
        }
        ("cmp" | "cmn", [n, Arg::Imm(v)]) if (0..4096).contains(v) => {
            let base = if mn == "cmp" { 0x7100_001F } else { 0x3100_001F };
            let n = gpr(n)?;
            n.is_ok().then(|| int(base | ((*v as u32) << 10), &[], &[('n', &n)], true)).flatten()
        }
        ("add" | "adds" | "sub" | "subs" | "and" | "ands" | "orr" | "eor" | "bic" | "bics" | "orn" | "eon" | "mul" | "udiv" | "sdiv" | "lsl"
        | "lsr" | "asr" | "ror" | "adc" | "adcs" | "sbc" | "sbcs", [d, n, m]) => {
            let base = match mn {
                "add" => 0x0B00_0000,
                "adds" => 0x2B00_0000,
                "sub" => 0x4B00_0000,
                "subs" => 0x6B00_0000,
                "and" => 0x0A00_0000,
                "orr" => 0x2A00_0000,
                "eor" => 0x4A00_0000,
                "ands" => 0x6A00_0000,
                "bic" => 0x0A20_0000,
                "orn" => 0x2A20_0000,
                "eon" => 0x4A20_0000,
                "bics" => 0x6A20_0000,
                "mul" => 0x1B00_7C00,
                "udiv" => 0x1AC0_0800,
                "sdiv" => 0x1AC0_0C00,
                "lsl" => 0x1AC0_2000,
                "lsr" => 0x1AC0_2400,
                "asr" => 0x1AC0_2800,
                "ror" => 0x1AC0_2C00,
                "adc" => 0x1A00_0000,
                "adcs" => 0x3A00_0000,
                "sbc" => 0x5A00_0000,
                _ => 0x7A00_0000,
            };
            int(base, &[('d', &gpr(d)?)], &[('n', &gpr(n)?), ('m', &gpr(m)?)], true)
        }
        ("crc32b" | "crc32h" | "crc32w" | "crc32x" | "crc32cb" | "crc32ch" | "crc32cw" | "crc32cx", [d, n, m]) => {
            let (d, n, m) = (gpr(d)?, gpr(n)?, gpr(m)?);
            let castagnoli = mn.starts_with("crc32c");
            let (sz, wide) = match mn.as_bytes()[mn.len() - 1] {
                b'b' => (0, false),
                b'h' => (1, false),
                b'w' => (2, false),
                _ => (3, true),
            };
            // crc32x wd, wn, xm: only the data register is 64-bit.
            if is64(&d) || is64(&n) || is64(&m) != wide || d.is_err() {
                return None;
            }
            let word = 0x1AC0_4000 | (u32::from(wide) << 31) | (u32::from(castagnoli) << 12) | (sz << 10);
            let mut e = int(word, &[('d', &d)], &[('n', &n)], false)?;
            match m {
                Ok((op, _)) => e.uses.push(('m', op)),
                Err(_) => e.word |= 31 << 16,
            }
            Some(e)
        }
        ("umulh" | "smulh", [d, n, m]) => {
            let base = if mn == "umulh" { 0x9BC0_7C00 } else { 0x9B40_7C00 };
            let (d, n, m) = (gpr(d)?, gpr(n)?, gpr(m)?);
            is64(&d).then(|| int(base, &[('d', &d)], &[('n', &n), ('m', &m)], false)).flatten()
        }
        ("cmp" | "cmn" | "tst", [n, m]) => {
            let base = match mn {
                "cmp" => 0x6B00_001F,
                "cmn" => 0x2B00_001F,
                _ => 0x6A00_001F,
            };
            int(base, &[], &[('n', &gpr(n)?), ('m', &gpr(m)?)], true)
        }
        // `mov fp, fp` and the like: a marker with no effect (objc2 puts
        // one after calls whose result the Objective-C runtime may claim).
        ("mov", [Arg::Name(a), Arg::Name(b)]) if a == b => {
            let n: u32 = match a.as_str() {
                "fp" => 29,
                "lr" => 30,
                r => r.strip_prefix('x')?.parse().ok().filter(|n| *n < 31)?,
            };
            plain(0xAA00_03E0 | (n << 16) | n)
        }
        ("mov", [d, Arg::Imm(v)]) => {
            let d = gpr(d)?;
            if (0..0x1_0000).contains(v) {
                int(0x5280_0000 | ((*v as u32) << 5), &[('d', &d)], &[], true)
            } else if (-0x1_0000..0).contains(v) {
                int(0x1280_0000 | (((!*v) as u32 & 0xffff) << 5), &[('d', &d)], &[], true)
            } else {
                None
            }
        }
        ("mov" | "mvn" | "neg" | "negs", [d, m]) => {
            let base = match mn {
                "mov" => 0x2A00_0000,
                "mvn" => 0x2A20_0000,
                "neg" => 0x4B00_0000,
                _ => 0x6B00_0000,
            };
            let (d, m) = (gpr(d)?, gpr(m)?);
            int(base, &[('d', &d)], &[('n', &zr_like(&d)), ('m', &m)], true)
        }
        ("clz" | "cls" | "rbit" | "rev", [d, n]) => {
            let (d, n) = (gpr(d)?, gpr(n)?);
            let base = match mn {
                "clz" => 0x5AC0_1000,
                "cls" => 0x5AC0_1400,
                "rbit" => 0x5AC0_0000,
                _ if is64(&d) => 0x5AC0_0C00,
                _ => 0x5AC0_0800,
            };
            int(base, &[('d', &d)], &[('n', &n)], true)
        }
        ("csel" | "csinc" | "csinv" | "csneg", [d, n, m, Arg::Name(c)]) => {
            let base = match mn {
                "csel" => 0x1A80_0000,
                "csinc" => 0x1A80_0400,
                "csinv" => 0x5A80_0000,
                _ => 0x5A80_0400,
            };
            int(base | (cond_code(c)? << 12), &[('d', &gpr(d)?)], &[('n', &gpr(n)?), ('m', &gpr(m)?)], true)
        }
        ("cset" | "csetm", [d, Arg::Name(c)]) => {
            let base = if mn == "cset" { 0x1A80_0400 } else { 0x5A80_0000 };
            let d = gpr(d)?;
            let z = zr_like(&d);
            int(base | ((cond_code(c)? ^ 1) << 12), &[('d', &d)], &[('n', &z), ('m', &z)], true)
        }
        ("cinc" | "cinv" | "cneg", [d, n, Arg::Name(c)]) => {
            let base = match mn {
                "cinc" => 0x1A80_0400,
                "cinv" => 0x5A80_0000,
                _ => 0x5A80_0400,
            };
            let (d, n) = (gpr(d)?, gpr(n)?);
            int(base | ((cond_code(c)? ^ 1) << 12), &[('d', &d)], &[('n', &n), ('m', &n)], true)
        }

        // ---- memory through a base register
        ("ldr" | "ldar", [t, m]) => {
            let (t, base) = (gpr(t)?, mem(m)?);
            let word = match (mn, is64(&t)) {
                ("ldr", true) => 0xF940_0000,
                ("ldr", false) => 0xB940_0000,
                (_, true) => 0xC8DF_FC00,
                (_, false) => 0x88DF_FC00,
            };
            int(word, &[('d', &t)], &[('n', &Ok((base, is64(&t))))], false)
        }
        ("ldrb" | "ldrh" | "ldarb" | "ldarh", [t, m]) => {
            let (t, base) = (gpr(t)?, mem(m)?);
            let word = match mn {
                "ldrb" => 0x3940_0000,
                "ldrh" => 0x7940_0000,
                "ldarb" => 0x08DF_FC00,
                _ => 0x48DF_FC00,
            };
            (!is64(&t)).then(|| int(word, &[('d', &t)], &[('n', &Ok((base, false)))], false)).flatten()
        }
        ("str" | "stlr", [t, m]) => {
            let (t, base) = (gpr(t)?, mem(m)?);
            let word = match (mn, is64(&t)) {
                ("str", true) => 0xF900_0000,
                ("str", false) => 0xB900_0000,
                (_, true) => 0xC89F_FC00,
                (_, false) => 0x889F_FC00,
            };
            int(word, &[], &[('d', &t), ('n', &Ok((base, is64(&t))))], false)
        }
        ("strb" | "strh" | "stlrb" | "stlrh", [t, m]) => {
            let (t, base) = (gpr(t)?, mem(m)?);
            let word = match mn {
                "strb" => 0x3900_0000,
                "strh" => 0x7900_0000,
                "stlrb" => 0x089F_FC00,
                _ => 0x489F_FC00,
            };
            (!is64(&t)).then(|| int(word, &[], &[('d', &t), ('n', &Ok((base, false)))], false)).flatten()
        }
        ("ldp", [t, t2, m]) => {
            let (t, t2, base) = (gpr(t)?, gpr(t2)?, mem(m)?);
            let word = if is64(&t) { 0xA940_0000 } else { 0x2940_0000 };
            // Two results: both must be operands, and different ones.
            let (Ok((a, _)), Ok((b, _))) = (t, t2) else { return None };
            (a != b && is64(&t) == is64(&t2)).then(|| int(word, &[('d', &t), ('a', &t2)], &[('n', &Ok((base, is64(&t))))], false)).flatten()
        }
        ("stp", [t, t2, m]) => {
            let (t, t2, base) = (gpr(t)?, gpr(t2)?, mem(m)?);
            let word = if is64(&t) { 0xA900_0000 } else { 0x2900_0000 };
            (is64(&t) == is64(&t2)).then(|| int(word, &[], &[('d', &t), ('a', &t2), ('n', &Ok((base, is64(&t))))], false)).flatten()
        }
        _ => None,
    }
}

/// Maps a dotprod / i8mm base encoding produced by [`assemble`] to the pure
/// `__forge_a64_*` intrinsic lowered by `MInst::VecDotMmla` (and whether it is
/// a 64-bit `.2s` form).
fn dot_mmla_intrinsic(word: u32) -> Option<(&'static str, bool)> {
    Some(match word {
        0x0E80_9400 => ("__forge_a64_sdot_2s", true),
        0x4E80_9400 => ("__forge_a64_sdot_4s", false),
        0x2E80_9400 => ("__forge_a64_udot_2s", true),
        0x6E80_9400 => ("__forge_a64_udot_4s", false),
        0x0E80_9C00 => ("__forge_a64_usdot_2s", true),
        0x4E80_9C00 => ("__forge_a64_usdot_4s", false),
        0x4E80_A400 => ("__forge_a64_smmla", false),
        0x6E80_A400 => ("__forge_a64_ummla", false),
        0x4E80_AC00 => ("__forge_a64_usmmla", false),
        _ => return None,
    })
}

/// The carrier type of a value of this layout in a register of `class`.
fn carrier_of<'tcx>(fx: &FunctionCx<'_, '_, 'tcx>, layout: rustc_abi::TyAndLayout<'tcx, rustc_middle::ty::Ty<'tcx>>, class: Class) -> Option<Type> {
    let bytes = layout.size.bytes();
    let float = match layout.backend_repr {
        BackendRepr::Scalar(s) => fx.scalar_ty(s).is_float(),
        BackendRepr::SimdVector { .. } => false,
        _ => return None,
    };
    Some(match (class, bytes) {
        (Class::Gpr, 1 | 2 | 4) => Type::I32,
        (Class::Gpr, 8) => Type::I64,
        (Class::Vreg, 16) if !float => Type::V128,
        (Class::Vreg, 8) => Type::F64,
        (Class::Vreg, 1 | 2 | 4) => Type::F32,
        _ => return None,
    })
}

fn int_of(bits: u32) -> Type {
    Type::int(bits).unwrap_or(Type::I64)
}

/// Converts an operand's value to its carrier type: narrow integers are
/// zero-extended, and values change between integer and float registers
/// bit for bit.
fn to_carrier<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, v: CValue<'tcx>, class: Class) -> Option<(Type, Value)> {
    let carrier = carrier_of(fx, v.layout(), class)?;
    let mut x = v.load_scalar(fx);
    let ty = fx.bcx.ty(x);
    if ty == carrier {
        return Some((carrier, x));
    }
    if carrier == Type::V128 {
        return None;
    }
    // To an integer of the value's size, widened to the carrier's size.
    if ty.is_float() {
        x = fx.bitcast_to(x, int_of(ty.bits()));
    } else if ty.is_vector() {
        return None;
    }
    x = fx.bcx.int_cast(x, int_of(carrier.bits()), false);
    Some((carrier, fx.bitcast_to(x, carrier)))
}

/// The inverse of [`to_carrier`] for an output of this layout.
fn from_carrier<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, v: Value, layout: rustc_abi::TyAndLayout<'tcx, rustc_middle::ty::Ty<'tcx>>) -> Value {
    let ty = match layout.backend_repr {
        BackendRepr::Scalar(s) => fx.scalar_ty(s),
        // 8-byte vectors travel as an f64, like the rest of the plugin has them.
        _ if layout.size.bytes() == 8 => Type::F64,
        _ => Type::V128,
    };
    let from = fx.bcx.ty(v);
    if from == ty {
        return v;
    }
    let mut x = fx.bitcast_to(v, int_of(from.bits()));
    x = fx.bcx.int_cast(x, int_of(ty.bits()), false);
    fx.bitcast_to(x, ty)
}

fn zero(fx: &mut FunctionCx<'_, '_, '_>, ty: Type) -> Value {
    if ty == Type::V128 {
        let z = fx.bcx.fconst_bits(Type::F64, 0);
        fx.bcx.splat(forge_ir::VecShape::F64x2, z)
    } else if ty.is_float() {
        fx.bcx.fconst_bits(ty, 0)
    } else {
        fx.bcx.iconst(ty, 0)
    }
}

// ================================================== aarch64 target features
//
// LLVM assembles an `asm!` block with the target features of its function
// (`#[target_feature(enable = "i8mm")]`, `-Ctarget-feature`), and module
// assembly with those of the crate. The system assembler starts from its
// default (Apple's clang: an M1; GNU `as` and LLVM elsewhere: armv8-a) and
// knows only what the text enables. Text that may use more gets an
// `.arch_extension` per feature first (#1198).
//
// LLVM always inlines an `#[inline(always)]` function, so its blocks are
// assembled with the features of its callers (sha2 0.10's `asm!` versions of
// the SHA intrinsics, called from `#[target_feature(enable = "sha2")]`
// functions). rustc gives each codegen unit that calls one its own copy, and
// Forge assembles its blocks before inlining: they get the target features
// of every function of the codegen unit.
//
// Directives only add features on LLVM/Apple assemblers: a later block of the
// same file may be assembled with more than its function enables, never with
// less. Turning them off again (`.arch_extension no...`) would take away what
// the assembler's default has and rustc's baseline does not name (`dotprod` on
// macOS), and LLVM's assembler turns off with a feature every feature that
// implies it. On GNU `as`, when a feature requires `.arch armv8.X-a`
// (`AARCH64_GNU_AS_MIN_ARCH`), `.arch` resets the assembler's architecture
// state first, so `arch_extension_lines` emits `.arch` strictly before
// re-emitting all active non-`neon` `.arch_extension` directives for the block.

/// The `.arch_extension` names of rustc's aarch64 target features, for the
/// features whose name both LLVM's assembler (Apple's clang too) and GNU
/// `as` 2.42 (Ubuntu 24.04's, as on CI's arm64 runner) take: an extension
/// the assembler does not know fails the whole file, even when no
/// instruction needs it. `feature_tests` assembles every name, and an
/// instruction of each stable feature, with clang and with GNU `as`, where
/// they are installed. Not here (common table), handled separately or omitted:
/// - `vh`, `dpb`, `fcma`, `jsconv`, `dit`, `rcpc2`, `dpb2`, `flagm2`,
///   `frintts`, `wfxt`: either have no GNU `as` `.arch_extension` name or use
///   names rejected by binutils 2.38/2.40; enabled via `.arch armv8.X-a` when
///   `uses_gnu_as` is true (`AARCH64_GNU_AS_MIN_ARCH`).
/// - `sme-fa64`: LLVM name only.
/// - `faminmax`, `fp8`, `fp8dot2`, `fp8dot4`, `fp8fma`, `lut`, `sme-b16b16`,
///   `sme-f16f16`, `sme-f8f16`, `sme-f8f32`, `sme-lutv2`, `sme2p1`,
///   `ssve-fp8dot2`, `ssve-fp8dot4`, `ssve-fp8fma`, `sve-b16b16`, `sve2p1`:
///   newer than GNU `as` 2.42, which rejects them.
/// - `bti`, `lse2`, `pauth-lr`, `v8.2a`, ...: no extension of their own
///   needed for assembly.
///
/// Before binutils 2.41, GNU `as` also wants an architecture version for
/// some of them (armv8.2-a for `dotprod`, `i8mm`, `sha3`; armv8.5-a for
/// `memtag`), and fails these instructions after `.arch_extension` alone,
/// as it does after GCC's own `.arch armv8-a+i8mm`.
const AARCH64_ARCH_EXTENSIONS: &[(&str, &str)] = &[
    ("aes", "aes"),
    ("bf16", "bf16"),
    ("crc", "crc"),
    ("cssc", "cssc"),
    ("dotprod", "dotprod"),
    ("f32mm", "f32mm"),
    ("f64mm", "f64mm"),
    ("fhm", "fp16fml"),
    ("flagm", "flagm"),
    ("fp16", "fp16"),
    ("hbc", "hbc"),
    ("i8mm", "i8mm"),
    ("lor", "lor"),
    ("lse", "lse"),
    ("lse128", "lse128"),
    ("mops", "mops"),
    ("mte", "memtag"),
    ("neon", "simd"),
    ("paca", "pauth"),
    ("pacg", "pauth"),
    ("pan", "pan"),
    ("rand", "rng"),
    ("ras", "ras"),
    ("rcpc", "rcpc"),
    ("rcpc3", "rcpc3"),
    ("rdm", "rdm"),
    ("sb", "sb"),
    ("sha2", "sha2"),
    ("sha3", "sha3"),
    ("sm4", "sm4"),
    ("sme", "sme"),
    ("sme-f64f64", "sme-f64f64"),
    ("sme-i16i64", "sme-i16i64"),
    ("sme2", "sme2"),
    ("spe", "profile"),
    ("ssbs", "ssbs"),
    ("sve", "sve"),
    ("sve2", "sve2"),
    ("sve2-aes", "sve2-aes"),
    ("sve2-bitperm", "sve2-bitperm"),
    ("sve2-sha3", "sve2-sha3"),
    ("sve2-sm4", "sve2-sm4"),
];

/// Minimum `.arch` level GNU `as` needs for rustc features that either have no
/// `.arch_extension` name (`vh`, `dpb`, `dit`, `dpb2`) or whose
/// `.arch_extension` name (`fcma`, `flagm2`, `frintts`, `jscvt`, `rcpc2`,
/// `wfxt`) is not recognized by older GNU `as` releases such as binutils
/// 2.38/2.40 (Ubuntu 22.04 / Debian 12). Emitting `.arch armv8.X-a` works
/// across binutils 2.38, 2.40, 2.42, and 2.44.
const AARCH64_GNU_AS_MIN_ARCH: &[(&str, u8, &str)] = &[
    ("vh", 1, "armv8.1-a"),
    ("dpb", 2, "armv8.2-a"),
    ("fcma", 3, "armv8.3-a"),
    ("jsconv", 3, "armv8.3-a"),
    ("dit", 4, "armv8.4-a"),
    ("rcpc2", 4, "armv8.4-a"),
    ("dpb2", 5, "armv8.5-a"),
    ("flagm2", 5, "armv8.5-a"),
    ("frintts", 5, "armv8.5-a"),
    ("wfxt", 7, "armv8.7-a"),
];

fn gnu_as_min_arch(feature: &str) -> Option<(u8, &'static str)> {
    AARCH64_GNU_AS_MIN_ARCH.iter().find(|&&(f, _, _)| f == feature).map(|&(_, level, arch)| (level, arch))
}

/// `.arch` / `.arch_extension` lines for the rustc features in `features` that
/// are not in `baseline` and have an extension: each extension once, in order.
/// When `gnu_as` is true and any non-baseline feature appears in
/// [`AARCH64_GNU_AS_MIN_ARCH`], emits a single highest `.arch armv8.X-a`
/// strictly before all `.arch_extension` lines. Because `.arch` resets the
/// assembler's architecture (clearing earlier optional extensions), all active
/// non-`neon` `.arch_extension` directives in `features` (including baseline
/// ones) are re-emitted after it.
fn arch_extension_lines<'a>(features: impl IntoIterator<Item = &'a str>, baseline: &[&str], gnu_as: bool) -> String {
    let features: Vec<&'a str> = features.into_iter().collect();
    let arch = if gnu_as {
        features
            .iter()
            .filter(|f| !baseline.contains(f))
            .filter_map(|f| gnu_as_min_arch(f))
            .max_by_key(|&(level, _)| level)
            .map(|(_, name)| name)
    } else {
        None
    };
    let mut seen: Vec<&str> = Vec::new();
    let mut lines = String::new();
    if let Some(arch) = arch {
        lines.push_str("\t.arch ");
        lines.push_str(arch);
        lines.push('\n');
    }
    for feature in features {
        // `.arch armv8.X-a` resets previously enabled optional extensions back
        // to the architecture default (which always includes `simd` / `neon`),
        // so only skip `neon` when `.arch` was emitted.
        if arch.is_some() {
            if feature == "neon" {
                continue;
            }
        } else if baseline.contains(&feature) {
            continue;
        }
        let Some(&(_, ext)) = AARCH64_ARCH_EXTENSIONS.iter().find(|(f, _)| *f == feature) else { continue };
        if !seen.contains(&ext) {
            seen.push(ext);
            lines.push_str("\t.arch_extension ");
            lines.push_str(ext);
            lines.push('\n');
        }
    }
    lines
}

/// The features `-Ctarget-feature` turns on, in order: a later `-x` turns
/// an earlier `+x` off.
fn cli_enabled_features(flags: &str) -> Vec<&str> {
    let mut on: Vec<&str> = Vec::new();
    for flag in flags.split(',').map(str::trim) {
        if let Some(name) = flag.strip_prefix('+') {
            if !on.contains(&name) {
                on.push(name);
            }
        } else if let Some(name) = flag.strip_prefix('-') {
            on.retain(|f| *f != name);
        }
    }
    on
}

/// The `.arch` / `.arch_extension` lines that text assembled for `def_id` (or,
/// with `None`, for the crate) needs on aarch64: its `#[target_feature]`s,
/// those of the functions it is inlined into (`callers`), `-Ctarget-cpu`
/// and `-Ctarget-feature`, less the target's own default features, which
/// the assembler starts with. Empty on other targets.
pub(crate) fn aarch64_feature_directives(
    tcx: rustc_middle::ty::TyCtxt<'_>,
    def_id: Option<rustc_hir::def_id::DefId>,
    callers: &[rustc_span::Symbol],
) -> String {
    if tcx.sess.target.arch != rustc_target::spec::Arch::AArch64 {
        return String::new();
    }
    let baseline = crate::aarch64_default_target_features(&tcx.sess.target);
    let mut features: Vec<&str> = crate::base::target_features(tcx, def_id).collect();
    features.extend(callers.iter().map(rustc_span::Symbol::as_str));
    features.extend(cli_enabled_features(&tcx.sess.opts.cg.target_feature));
    let gnu_as = !tcx.sess.target.is_like_darwin
        && features.iter().any(|f| !baseline.contains(f) && gnu_as_min_arch(f).is_some())
        && crate::driver::uses_gnu_as(crate::driver::AssemblerTarget {
            rust: tcx.sess.opts.target_triple.tuple(),
            llvm: &tcx.sess.target.llvm_target,
        });
    arch_extension_lines(features, &baseline, gnu_as)
}

// ===================================================== out-of-line assembly
//
// Templates the instruction-by-instruction path cannot take (labels and
// branches, explicit registers, exclusive load/store loops, any instruction
// the small assembler does not know) are emitted as text: a wrapper function
// per `asm!` block, assembled by the system assembler together with the
// crate's `global_asm!` (see `driver::assemble_text`) and called with the
// address of a buffer holding the operands, 16 bytes each.
//
//     stp x29, x30, [sp, #-F]!      frame: fp, lr, buffer, x0 scratch,
//     mov x29, sp                   callee-saved registers the block uses
//     str x0, [x29, #16]
//     <save callee-saved operands>
//     <load the inputs from the buffer, x0 last>
//     <template>
//     <store the outputs to the buffer, through x0, with x30 as scratch>
//     <restore>; mov sp, x29; ldp x29, x30, [sp], #F; ret
//
// The wrapper starts with the `.arch_extension`s of its function's target
// features, and in an `#[inline(always)]` function those of the codegen
// unit (see `aarch64_feature_directives`).
//
// Explicit registers are honored as written; `reg`/`vreg` operands get
// registers no explicit operand names (each its own). Wrappers are named by
// a hash of their text and are weak and hidden: copies of one block in
// several objects merge.
//
// A `label` operand is a label of the wrapper, after the template (see
// `exit_stubs`): the wrapper returns in x0 which one the code jumped to, or
// 0, and the caller branches on that once the outputs are back.

enum OolOp {
    Reg { class: Class, n: u32 },
    Text(String),
    Ignored,
}

/// LLVM accepts whitespace before the direction of a numeric local label.
/// GNU as requires that the direction be part of the number's token.
/// Restrict this spelling translation to standalone branch instructions in
/// ELF inline-assembly wrappers; do not rewrite directives or quoted operands.
fn aarch64_branch_labels(body: &str) -> String {
    use std::fmt::Write;

    let mut out = String::with_capacity(body.len());
    // Leave templates with block comments to the assembler: a line inside a
    // comment is not an instruction.
    if body.contains("/*") {
        return body.to_owned();
    }
    for line in body.split_inclusive('\n') {
        let code = line.split_once("//").map_or(line, |(code, _)| code);
        let instr = code.trim_start();
        let Some((mnemonic, operands)) = instr.split_once(char::is_whitespace) else {
            out.push_str(line);
            continue;
        };
        let target = match mnemonic {
            "cbz" | "cbnz" | "tbz" | "tbnz" => operands.rsplit_once(',').map(|(_, target)| target),
            "b" | "bl" => Some(operands),
            _ if mnemonic.starts_with("b.") => Some(operands),
            _ => None,
        };
        if let Some(target) = target {
            let mut fields = target.split_ascii_whitespace();
            if let (Some(digits), Some(direction @ ("b" | "f")), None) =
                (fields.next(), fields.next(), fields.next())
                && digits.bytes().all(|b| b.is_ascii_digit())
            {
                let start = code.len() - target.trim_start().len();
                let end = code.trim_end().len();
                let _ = write!(out, "{}{digits}{direction}{}", &line[..start], &line[end..]);
                continue;
            }
        }
        out.push_str(line);
    }
    out
}

#[test]
fn aarch64_branch_label_spelling() {
    let input = "  cbnz x4, 2 b\nb.eq 97\tf // label\n\tb 1f\nadr x0, 6 f\n.asciz \"b 1 f\"\ncbnz x0, #4 b\n";
    let expected = "  cbnz x4, 2b\nb.eq 97f // label\n\tb 1f\nadr x0, 6 f\n.asciz \"b 1 f\"\ncbnz x0, #4 b\n";
    assert_eq!(aarch64_branch_labels(input), expected);
    assert_eq!(aarch64_branch_labels("/*\nb 1 f\n*/"), "/*\nb 1 f\n*/");
}

/// Emits the block as a call to an assembled wrapper. Returns `None` (having
/// emitted nothing that matters) for what it does not support: targets
/// other than aarch64 Mach-O, ELF and COFF, thread-local `sym` operands
/// outside ELF, predicate registers.
pub(crate) fn codegen_out_of_line<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    template: &[InlineAsmTemplatePiece],
    operands: &[InlineAsmOperand<'tcx>],
    options: rustc_ast::InlineAsmOptions,
) -> Option<Emitted> {
    use std::fmt::Write;
    if fx.tcx.sess.target.arch != rustc_target::spec::Arch::AArch64 {
        return None;
    }
    let darwin = fx.tcx.sess.target.is_like_darwin;
    let coff = fx.tcx.sess.target.binary_format == rustc_target::spec::BinaryFormat::Coff;
    let elf = fx.tcx.sess.target.binary_format == rustc_target::spec::BinaryFormat::Elf;
    if !darwin && !coff && !elf {
        return None;
    }
    let local = local_label_prefix(darwin);
    let mut labels = 0;
    // Registers: explicit ones first, then one per class operand.
    let mut used = [0u32; 2];
    let mut ops: Vec<OolOp> = Vec::new();
    let mut pending: Vec<(usize, Class, bool)> = Vec::new();
    for (i, op) in operands.iter().enumerate() {
        let o = match op {
            InlineAsmOperand::In { reg, .. } | InlineAsmOperand::Out { reg, .. } | InlineAsmOperand::InOut { reg, .. } => {
                let clobber = matches!(op, InlineAsmOperand::Out { place: None, .. });
                match reg {
                    InlineAsmRegOrRegClass::RegClass(InlineAsmRegClass::AArch64(c)) => {
                        let (class, low16) = match c {
                            AArch64InlineAsmRegClass::reg => (Class::Gpr, false),
                            AArch64InlineAsmRegClass::vreg => (Class::Vreg, false),
                            AArch64InlineAsmRegClass::vreg_low16 => (Class::Vreg, true),
                            _ => return None,
                        };
                        pending.push((i, class, low16));
                        OolOp::Reg { class, n: 0 }
                    }
                    InlineAsmRegOrRegClass::Reg(r) => {
                        let name = r.name().to_string();
                        let num = |p: char| name.strip_prefix(p).and_then(|d| d.parse::<u32>().ok()).filter(|&n| n < 32);
                        match (num('x'), num('v')) {
                            (Some(n), _) if n != 29 && n != 31 => {
                                used[0] |= 1 << n;
                                OolOp::Reg { class: Class::Gpr, n }
                            }
                            (_, Some(n)) => {
                                used[1] |= 1 << n;
                                OolOp::Reg { class: Class::Vreg, n }
                            }
                            // Predicate registers and the like: nothing to
                            // preserve around a call.
                            _ if clobber => OolOp::Ignored,
                            _ => return None,
                        }
                    }
                    _ => return None,
                }
            }
            InlineAsmOperand::Const { value } => match const_operand_text(fx, value)? {
                ConstText::Int(text) => OolOp::Text(text),
                ConstText::Addr { target, offset } => {
                    let name = target.symbol_name(fx.tcx);
                    fx.mcx.asm_syms.push(name.to_string());
                    OolOp::Text(symbol_text(name, offset, darwin))
                }
            },
            InlineAsmOperand::SymFn { value } => {
                let name = SymTarget::Fn(sym_fn(fx, value)?).symbol_name(fx.tcx);
                fx.mcx.asm_syms.push(name.to_string());
                OolOp::Text(symbol_text(name, 0, darwin))
            }
            InlineAsmOperand::SymStatic { def_id } => {
                // The template applies the relocations of the target's
                // thread-local model to the symbol; only ELF has it under
                // the static's own name.
                if fx.tcx.is_thread_local_static(*def_id) && !elf {
                    return None;
                }
                let name = SymTarget::Static(*def_id).symbol_name(fx.tcx);
                fx.mcx.asm_syms.push(name.to_string());
                OolOp::Text(symbol_text(name, 0, darwin))
            }
            InlineAsmOperand::Label { .. } => {
                labels += 1;
                OolOp::Text(exit_label(local, labels))
            }
        };
        ops.push(o);
    }
    // Caller-saved registers first; x18, x19 and x29 are never handed out.
    const GPRS: [u32; 27] = [8, 9, 10, 11, 12, 13, 14, 15, 1, 2, 3, 4, 5, 6, 7, 0, 16, 17, 20, 21, 22, 23, 24, 25, 26, 27, 28];
    const VREGS: [u32; 32] =
        [16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
    for (i, class, low16) in pending {
        let (pool, mask): (&[u32], &mut u32) = match class {
            Class::Gpr => (&GPRS, &mut used[0]),
            Class::Vreg => (&VREGS, &mut used[1]),
        };
        let &n = pool.iter().find(|&&n| *mask & (1 << n) == 0 && !(low16 && n >= 16))?;
        *mask |= 1 << n;
        ops[i] = OolOp::Reg { class, n };
    }
    // The template with its placeholders filled in.
    let mut body = String::new();
    for piece in template {
        match piece {
            InlineAsmTemplatePiece::String(s) => body.push_str(s),
            InlineAsmTemplatePiece::Placeholder { operand_idx, modifier, .. } => match &ops[*operand_idx] {
                OolOp::Reg { class: Class::Gpr, n } => {
                    let _ = write!(body, "{}{n}", if *modifier == Some('w') { 'w' } else { 'x' });
                }
                OolOp::Reg { class: Class::Vreg, n } => {
                    let _ = write!(body, "{}{n}", modifier.filter(|m| "bhsdq".contains(*m)).unwrap_or('v'));
                }
                OolOp::Text(t) => body.push_str(t),
                OolOp::Ignored => return None,
            },
        }
    }
    // Operands by direction.
    let is_in = |i: usize| matches!(operands[i], InlineAsmOperand::In { .. } | InlineAsmOperand::InOut { .. });
    let is_out = |i: usize| {
        matches!(operands[i], InlineAsmOperand::Out { place: Some(_), .. } | InlineAsmOperand::InOut { out_place: Some(_), .. })
    };
    let reg_name = |class: Class, n: u32| match class {
        Class::Gpr => format!("x{n}"),
        Class::Vreg => format!("q{n}"),
    };
    let saved_g: Vec<u32> = (19..=28).filter(|n| used[0] & (1 << n) != 0).collect();
    let saved_v: Vec<u32> = (8..=15).filter(|n| used[1] & (1 << n) != 0).collect();
    // Past the saved registers: which label the code jumped to.
    let selector = 32 + 8 * (saved_g.len() + saved_v.len());
    let frame = (selector + if labels > 0 { 8 } else { 0 } + 15) & !15;
    // The function's target features first: they are part of the text the
    // name hashes, so a block assembled with other features is another wrapper.
    use rustc_attr_ir::InlineAttr;
    let inlined = matches!(fx.tcx.codegen_instance_attrs(fx.instance.def).inline, InlineAttr::Always | InlineAttr::Force { .. });
    let callers: &[rustc_span::Symbol] = if inlined { &fx.mcx.cgu_target_features } else { &[] };
    let mut w = aarch64_feature_directives(fx.tcx, Some(fx.instance.def_id()), callers);
    let saves: Vec<String> = saved_g.iter().map(|n| format!("x{n}")).chain(saved_v.iter().map(|n| format!("d{n}"))).collect();
    let seh_save = |r: &str| if r.starts_with('d') { ".seh_save_freg" } else { ".seh_save_reg" };
    if coff {
        // Save everything relative to sp before establishing fp. The
        // unwinder first recovers sp even when the template adjusts it.
        let _ = writeln!(w, "\tstp x29, x30, [sp, #-{frame}]!\n\t.seh_save_fplr_x {frame}");
        for (k, r) in saves.iter().enumerate() {
            let off = 32 + 8 * k;
            let _ = writeln!(w, "\tstr {r}, [sp, #{off}]\n\t{} {r}, {off}", seh_save(r));
        }
        w.push_str("\tmov x29, sp\n\t.seh_set_fp\n\t.seh_endprologue\n\tstr x0, [x29, #16]\n");
    } else {
        let _ = writeln!(
            w,
            "\t.cfi_startproc\n\tstp x29, x30, [sp, #-{frame}]!\n\t.cfi_def_cfa_offset {frame}\n\t.cfi_offset x29, -{frame}\n\t.cfi_offset x30, -{}\n\tmov x29, sp\n\t.cfi_def_cfa_register x29\n\tstr x0, [x29, #16]",
            frame - 8
        );
        for (k, r) in saves.iter().enumerate() {
            let off = 32 + 8 * k;
            let _ = writeln!(w, "\tstr {r}, [x29, #{off}]\n\t.cfi_offset {r}, -{}", frame - off);
        }
    }
    let mut x0_in = None;
    for (i, op) in ops.iter().enumerate() {
        let OolOp::Reg { class, n } = *op else { continue };
        if !is_in(i) {
            continue;
        }
        if class == Class::Gpr && n == 0 {
            x0_in = Some(i);
        } else {
            let _ = writeln!(w, "\tldr {}, [x0, #{}]", reg_name(class, n), 16 * i);
        }
    }
    if let Some(i) = x0_in {
        let _ = writeln!(w, "\tldr x0, [x0, #{}]", 16 * i);
    }
    if elf {
        w.push_str(&aarch64_branch_labels(&body));
    } else {
        w.push_str(&body);
    }
    w.push('\n');
    let any_out = (0..ops.len()).any(|i| is_out(i) && matches!(ops[i], OolOp::Reg { .. }));
    if labels > 0 {
        // x0 may be an output: it is saved first, and holds the number until the end.
        w.push_str(&aarch64_exit_stubs(local, labels, selector));
    }
    if any_out {
        if labels == 0 {
            w.push_str("\tstr x0, [x29, #24]\n");
        }
        w.push_str("\tldr x0, [x29, #16]\n");
        let mut x0_out = None;
        for (i, op) in ops.iter().enumerate() {
            let OolOp::Reg { class, n } = *op else { continue };
            if !is_out(i) {
                continue;
            }
            if class == Class::Gpr && n == 0 {
                x0_out = Some(i);
            } else {
                let _ = writeln!(w, "\tstr {}, [x0, #{}]", reg_name(class, n), 16 * i);
            }
        }
        if let Some(i) = x0_out {
            let _ = writeln!(w, "\tldr x30, [x29, #24]\n\tstr x30, [x0, #{}]", 16 * i);
        }
    }
    if labels > 0 {
        let _ = writeln!(w, "\tldr x0, [x29, #{selector}]");
    }
    if coff {
        w.push_str("\t.seh_startepilogue\n\tmov sp, x29\n\t.seh_set_fp\n");
        for (k, r) in saves.iter().enumerate().rev() {
            let off = 32 + 8 * k;
            let _ = writeln!(w, "\tldr {r}, [sp, #{off}]\n\t{} {r}, {off}", seh_save(r));
        }
        let _ = writeln!(w, "\tldp x29, x30, [sp], #{frame}\n\t.seh_save_fplr_x {frame}\n\t.seh_endepilogue\n\tret");
    } else {
        for (k, r) in saves.iter().enumerate() {
            let _ = writeln!(w, "\tldr {r}, [x29, #{}]\n\t.cfi_restore {r}", 32 + 8 * k);
        }
        let _ = writeln!(w, "\tmov sp, x29\n\tldp x29, x30, [sp], #{frame}\n\t.cfi_def_cfa sp, 0\n\t.cfi_restore x29\n\t.cfi_restore x30\n\tret\n\t.cfi_endproc");
    }
    let may_unwind = options.contains(rustc_ast::InlineAsmOptions::MAY_UNWIND);
    let name = out_of_line_wrapper_name(
        if may_unwind { "__forge_asm_unwind_" } else { "__forge_asm_" },
        &w,
        fx.tcx.stable_crate_id(rustc_hir::def_id::LOCAL_CRATE).as_u64(),
    );
    let w = unique_exit_labels(&w, &name);
    let sym = if darwin { format!("_{name}") } else { name.clone() };
    let text = if darwin {
        format!(
            "\t.section __TEXT,__text,regular,pure_instructions\n\t.globl {sym}\n\t.private_extern {sym}\n\t.weak_definition {sym}\n\t.p2align 2\n{sym}:\n{w}"
        )
    } else if coff {
        format!("\t.section .text${sym},\"xr\",discard,{sym}\n\t.globl {sym}\n\t.p2align 2\n\t.seh_proc {sym}\n{sym}:\n{w}\t.seh_endproc\n")
    } else {
        format!(
            "\t.section .text.{sym},\"axG\",%progbits,{sym},comdat\n\t.weak {sym}\n\t.hidden {sym}\n\t.type {sym},%function\n\t.p2align 2\n{sym}:\n{w}\t.size {sym}, .-{sym}\n"
        )
    };
    // The call: inputs into the buffer, outputs out of it.
    let buf = fx.create_stack_slot(16 * ops.len().max(1) as u32, 16);
    let mut outs = Vec::new();
    for (i, op) in operands.iter().enumerate() {
        let OolOp::Reg { class, .. } = ops[i] else { continue };
        let (input, output) = match op {
            InlineAsmOperand::In { value, .. } => (Some(value), None),
            InlineAsmOperand::InOut { in_value, out_place, .. } => (Some(in_value), *out_place),
            InlineAsmOperand::Out { place, .. } => (None, *place),
            _ => (None, None),
        };
        if let Some(value) = input {
            let v = codegen_operand(fx, value);
            let (carrier, mut v) = to_carrier(fx, v, class)?;
            // The wrapper loads the whole x register: no stale stack bytes
            // in its upper half.
            if class == Class::Gpr && carrier != Type::I64 {
                v = fx.bcx.int_cast(v, Type::I64, false);
            }
            buf.offset_i64(fx, 16 * i as i64).store(fx, v, forge_ir::MemFlags::default());
        }
        if let Some(place) = output {
            let place = codegen_place(fx, place);
            let carrier = carrier_of(fx, place.layout(), class)?;
            outs.push((i, carrier, place));
        }
    }
    if !fx.mcx.asm.iter().any(|(n, _)| *n == name) {
        fx.mcx.asm.push((name.clone(), text));
    }
    let addr = buf.get_addr(fx);
    let selector = call_wrapper(fx, &name, addr, labels > 0, may_unwind);
    for (i, carrier, place) in outs {
        let v = buf.offset_i64(fx, 16 * i as i64).load(fx, carrier, forge_ir::MemFlags::default());
        let v = from_carrier(fx, v, place.layout());
        place.write_cvalue(fx, CValue::by_val(v, place.layout()));
    }
    Some(Emitted { selector })
}

/// [`exit_stubs`] of an aarch64 wrapper: x0, saved at its usual place in the
/// frame first since it may be an output, carries the number to the frame
/// slot at `selector`.
fn aarch64_exit_stubs(local: &str, labels: usize, selector: usize) -> String {
    use std::fmt::Write;
    let mut s = exit_stubs(local, labels, "b", |k| format!("\tstr x0, [x29, #24]\n\tmov x0, #{k}\n"));
    let _ = writeln!(s, "\tstr x0, [x29, #{selector}]");
    s
}

/// The labels of [`exit_stubs`] in the text of the wrapper `name`, made its
/// own: the hash in the name tells the wrappers of an assembly file apart.
fn unique_exit_labels(wrapper: &str, name: &str) -> String {
    let hash = name.rsplit('_').next().unwrap_or(name);
    wrapper.replace(EXIT_LABEL, &format!("{EXIT_LABEL}{hash}_"))
}

/// Calls the out-of-line wrapper `name` with the address of its operand
/// buffer. With `label` operands the wrapper returns the selector (see
/// [`Emitted`]).
fn call_wrapper(fx: &mut FunctionCx<'_, '_, '_>, name: &str, buffer: Value, labels: bool, may_unwind: bool) -> Option<Value> {
    let rets: &[Type] = if labels { &[Type::I64] } else { &[] };
    let id = fx.mcx.lib_func(name, &[Type::I64], rets);
    if may_unwind {
        fx.mcx.module.decls.funcs[id.index()].nounwind = false;
    }
    let call = fx.bcx.call(id, &[buffer], rets);
    let selector = fx.bcx.func.inst_results(call).next();
    crate::base::invoke_after_call(fx, may_unwind);
    selector
}

/// `global_asm!`: the text, for the system assembler.
pub(crate) fn codegen_global_asm<'tcx>(mcx: &mut crate::base::ModuleCx<'tcx>, item_id: rustc_hir::ItemId) {
    use rustc_middle::ty::{self, Instance};
    let tcx = mcx.tcx;
    let item = tcx.hir_item(item_id);
    let rustc_hir::ItemKind::GlobalAsm { asm, .. } = item.kind else { unreachable!() };
    let darwin = tcx.sess.target.is_like_darwin;
    let x86_64 = tcx.sess.target.arch == rustc_target::spec::Arch::X86_64;
    // `-Ctarget-feature` (#1198).
    let mut text = aarch64_feature_directives(tcx, None, &[]);
    if x86_64 {
        text.push_str("\t.text\n");
        if !asm.options.contains(rustc_ast::InlineAsmOptions::ATT_SYNTAX) {
            text.push_str("\t.intel_syntax noprefix\n");
        }
    }
    for piece in asm.template {
        match piece {
            InlineAsmTemplatePiece::String(s) => text.push_str(s),
            InlineAsmTemplatePiece::Placeholder { operand_idx, span, .. } => match &asm.operands[*operand_idx].0 {
                rustc_hir::InlineAsmOperand::Const { anon_const } => match tcx.const_eval_poly(anon_const.def_id.to_def_id()) {
                    Ok(rustc_middle::mir::ConstValue::Scalar(rustc_middle::mir::interpret::Scalar::Int(int))) => {
                        let ty = tcx.typeck_body(anon_const.body).node_type(anon_const.hir_id);
                        let layout = tcx.layout_of(ty::TypingEnv::fully_monomorphized().as_query_input(ty)).unwrap();
                        text.push_str(&rustc_codegen_ssa::common::asm_const_to_str(tcx, *span, int, layout));
                    }
                    Ok(rustc_middle::mir::ConstValue::Scalar(rustc_middle::mir::interpret::Scalar::Ptr(ptr, _))) => {
                        push_const_ptr(mcx, &mut text, ptr, *span, darwin)
                    }
                    Ok(_) => tcx.dcx().span_fatal(*span, "unsupported global_asm! const operand"),
                    Err(_) => {}
                },
                rustc_hir::InlineAsmOperand::SymFn { expr } => {
                    let ty = tcx.typeck(item_id.owner_id).expr_ty(expr);
                    let &ty::FnDef(def_id, args) = ty.kind() else { tcx.dcx().span_fatal(*span, "asm sym is not a function") };
                    let instance = Instance::expect_resolve(tcx, ty::TypingEnv::fully_monomorphized(), def_id, args.no_bound_vars().unwrap(), expr.span);
                    let name = crate::instance_symbol_name(tcx, instance);
                    text.push_str(&symbol_text(name, 0, darwin));
                    mcx.asm_syms.push(name.to_string());
                }
                rustc_hir::InlineAsmOperand::SymStatic { def_id, .. } => {
                    let instance = Instance::mono(tcx, *def_id);
                    let name = crate::instance_symbol_name(tcx, instance);
                    text.push_str(&symbol_text(name, 0, darwin));
                    mcx.asm_syms.push(name.to_string());
                }
                _ => tcx.dcx().span_fatal(*span, "unsupported global_asm! operand"),
            },
        }
    }
    text.push('\n');
    if x86_64 { text.push_str("\t.att_syntax prefix\n"); }
    mcx.asm.push((String::new(), text));
}

/// Bind imports to this CGU's local assembly definitions before merging IR.
/// The assembler knows which names are local, including after macros, section
/// changes and visibility directives. Leave those names and all references to
/// them alone. A hidden alias gives the separate Rust object the same address.
pub(crate) fn bind_local_labels(
    decls: &mut forge_ir::ModuleDecls,
    cgu: &str,
    bytes: &[u8],
) -> Result<String, object::Error> {
    use object::{BinaryFormat, Object, ObjectSymbol, SymbolKind};
    use std::fmt::Write;

    let file = object::File::parse(bytes)?;
    let darwin = file.format() == BinaryFormat::MachO;
    let mut aliases = String::new();
    for sym in file.symbols() {
        // is_definition() misses zero-sized STT_NOTYPE labels on ELF.
        if !sym.is_local() || sym.section_index().is_none() || matches!(sym.kind(), SymbolKind::Section | SymbolKind::File) {
            continue;
        }
        let Ok(raw) = sym.name() else { continue };
        let name = crate::lto::object_symbol_to_canonical(raw, darwin);
        let func = decls.func_by_name(&name).filter(|&id| !decls.func(id).linkage.is_definition());
        let data = decls.data_by_name(&name).filter(|&id| !decls.data(id).linkage.is_definition());
        if func.is_none() && data.is_none() {
            continue;
        }

        // rustc's CGU name includes the crate disambiguator. Hidden symbols
        // still share a linker namespace, so even private aliases need this.
        let mut key = crate::lto::Key::new();
        key.field(cgu.as_bytes());
        key.field(raw.as_bytes());
        let alias = format!("__forge_asm_local_{}", key.hex());
        // The definition is known. Even a weak import must pull the
        // assembly member out of an rlib.
        if let Some(id) = func {
            let d = &mut decls.funcs[id.index()];
            d.name.clone_from(&alias);
            d.linkage = forge_ir::Linkage::Import;
        }
        if let Some(id) = data {
            let d = &mut decls.datas[id.index()];
            d.name.clone_from(&alias);
            d.linkage = forge_ir::Linkage::Import;
        }
        let symbol = crate::asm_symbol_name(&alias, darwin);
        writeln!(aliases, "\t.globl {symbol}").unwrap();
        match file.format() {
            BinaryFormat::Elf => writeln!(aliases, "\t.hidden {symbol}").unwrap(),
            BinaryFormat::MachO => writeln!(aliases, "\t.private_extern {symbol}").unwrap(),
            _ => {} // COFF externals are private to the image by default.
        }
        writeln!(aliases, "\t.set {symbol}, {}", escape_symbol(raw)).unwrap();
    }
    if !aliases.is_empty() {
        decls.rebuild_indices();
    }
    Ok(aliases)
}

/// Writes a `const` operand that is an address into module-level assembly.
fn push_const_ptr(
    mcx: &mut crate::base::ModuleCx<'_>,
    text: &mut String,
    ptr: rustc_middle::mir::interpret::Pointer,
    span: rustc_span::Span,
    darwin: bool,
) {
    match const_ptr(mcx.tcx, ptr, span) {
        Ok((target, offset)) => {
            let name = target.symbol_name(mcx.tcx);
            text.push_str(&symbol_text(name, offset, darwin));
            mcx.asm_syms.push(name.to_string());
        }
        Err(bits) => text.push_str(&bits.to_string()),
    }
}

/// A naked function: its body is the template of its `naked_asm!` block,
/// emitted as text under the function's symbol. The symbol is always
/// visible to the linker (the callers are in the module's own object) and
/// hidden unless the function is exported.
pub(crate) fn codegen_naked_fn<'tcx>(
    mcx: &mut crate::base::ModuleCx<'tcx>,
    instance: rustc_middle::ty::Instance<'tcx>,
    linkage: rustc_attr_ir::Linkage,
    visibility: rustc_middle::mono::Visibility,
) {
    use std::fmt::Write;

    use rustc_attr_ir::Linkage;
    use rustc_middle::mir::interpret::Scalar;
    use rustc_middle::mir::{ConstValue, START_BLOCK, TerminatorKind};
    use rustc_middle::ty::{self, Instance};
    let tcx = mcx.tcx;
    let mir = tcx.instance_mir(instance.def);
    let TerminatorKind::InlineAsm { template, ref operands, options, .. } = mir.basic_blocks[START_BLOCK].terminator().kind else {
        tcx.dcx().fatal("a naked function must be one naked_asm! block")
    };
    let env = ty::TypingEnv::fully_monomorphized();
    let darwin = tcx.sess.target.is_like_darwin;
    let coff = tcx.sess.target.binary_format == rustc_target::spec::BinaryFormat::Coff;
    let win64 = crate::is_win64(&tcx.sess.target);
    if !darwin && !coff && tcx.sess.target.binary_format != rustc_target::spec::BinaryFormat::Elf {
        tcx.dcx().fatal("naked functions are not supported by rustc_codegen_forge on this target yet");
    }
    let sym = crate::asm_symbol_name(crate::instance_symbol_name(tcx, instance), darwin);
    let attrs = tcx.codegen_instance_attrs(instance.def);
    let align = attrs.alignment.map_or(if coff { 16 } else { 4 }, |a| a.bytes()).max(4);
    let weak = matches!(linkage, Linkage::WeakAny | Linkage::WeakODR | Linkage::LinkOnceAny | Linkage::LinkOnceODR);
    let hidden = linkage == Linkage::Internal || visibility == rustc_middle::mono::Visibility::Hidden;
    let format = if darwin {
        rustc_target::spec::BinaryFormat::MachO
    } else if coff {
        rustc_target::spec::BinaryFormat::Coff
    } else {
        rustc_target::spec::BinaryFormat::Elf
    };
    let function_sections = tcx.sess.opts.unstable_opts.function_sections.unwrap_or(tcx.sess.target.function_sections);
    let link_section = attrs.link_section;
    let section_dir = naked_section_directive(
        format,
        &sym,
        link_section.as_ref().map(|s| s.as_str()),
        function_sections,
        weak,
        win64,
    );
    // The function's target features, as LLVM gives them to its naked body (#1198).
    let mut text = aarch64_feature_directives(tcx, Some(instance.def_id()), &[]);
    if darwin {
        let _ = writeln!(text, "{section_dir}\n\t.globl {sym}");
        if hidden {
            let _ = writeln!(text, "\t.private_extern {sym}");
        }
        if weak {
            let _ = writeln!(text, "\t.weak_definition {sym}");
        }
    } else if coff {
        let _ = writeln!(text, "\t.def {sym}\n\t.scl 2\n\t.type 32\n\t.endef\n{section_dir}");
        let _ = writeln!(text, "\t.{} {sym}", if weak && !win64 { "weak" } else { "globl" });
    } else {
        let _ = writeln!(text, "{section_dir}\n\t.{} {sym}", if weak { "weak" } else { "globl" });
        if hidden {
            let _ = writeln!(text, "\t.hidden {sym}");
        }
        let _ = writeln!(text, "\t.type {sym},%function");
    }
    let _ = writeln!(text, "\t.balign {align}\n{sym}:");
    let x86_64 = tcx.sess.target.arch == rustc_target::spec::Arch::X86_64;
    if x86_64_intel_naked(&tcx.sess.target.arch, options) {
        text.push_str("\t.intel_syntax noprefix\n");
    }
    for piece in template {
        match piece {
            InlineAsmTemplatePiece::String(s) => text.push_str(s),
            InlineAsmTemplatePiece::Placeholder { operand_idx, span, .. } => match &operands[*operand_idx] {
                InlineAsmOperand::Const { value } => {
                    let c = instance
                        .instantiate_mir_and_normalize_erasing_regions(tcx, env, ty::EarlyBinder::bind(tcx, value.const_))
                        .eval(tcx, env, value.span)
                        .expect("erroneous constant missed by mono item collection");
                    let ty = instance.instantiate_mir_and_normalize_erasing_regions(tcx, env, ty::EarlyBinder::bind(tcx, value.ty()));
                    let int = match c {
                        ConstValue::Scalar(Scalar::Int(int)) => int,
                        ConstValue::Scalar(Scalar::Ptr(ptr, _)) => {
                            push_const_ptr(mcx, &mut text, ptr, *span, darwin);
                            continue;
                        }
                        _ => tcx.dcx().span_fatal(*span, "unsupported naked_asm! const operand"),
                    };
                    let layout = tcx.layout_of(env.as_query_input(ty)).unwrap();
                    text.push_str(&rustc_codegen_ssa::common::asm_const_to_str(tcx, *span, int, layout));
                }
                InlineAsmOperand::SymFn { value } => {
                    let ty = instance.instantiate_mir_and_normalize_erasing_regions(tcx, env, ty::EarlyBinder::bind(tcx, value.ty()));
                    let &ty::FnDef(def_id, args) = ty.kind() else { tcx.dcx().span_fatal(*span, "asm sym is not a function") };
                    let f = Instance::expect_resolve(tcx, env, def_id, args.no_bound_vars().unwrap(), value.span);
                    let name = crate::instance_symbol_name(tcx, f);
                    text.push_str(&symbol_text(name, 0, darwin));
                    mcx.asm_syms.push(name.to_string());
                }
                InlineAsmOperand::SymStatic { def_id } => {
                    let name = crate::instance_symbol_name(tcx, Instance::mono(tcx, *def_id));
                    text.push_str(&symbol_text(name, 0, darwin));
                    mcx.asm_syms.push(name.to_string());
                }
                _ => tcx.dcx().span_fatal(*span, "invalid operand for naked_asm!"),
            },
        }
    }
    text.push('\n');
    if x86_64 { text.push_str("\t.att_syntax prefix\n"); }
    text.push_str(&naked_section_epilogue(format, &sym));
    mcx.asm.push((String::new(), text));
}

fn naked_section_epilogue(format: rustc_target::spec::BinaryFormat, sym: &str) -> String {
    match format {
        rustc_target::spec::BinaryFormat::MachO => "\t.popsection\n".to_string(),
        rustc_target::spec::BinaryFormat::Coff => String::new(),
        _ => format!("\t.size {sym}, . - {sym}\n\t.popsection\n"),
    }
}

fn naked_section_directive(
    format: rustc_target::spec::BinaryFormat,
    sym: &str,
    link_section: Option<&str>,
    function_sections: bool,
    weak: bool,
    win64: bool,
) -> String {
    match format {
        rustc_target::spec::BinaryFormat::MachO => match link_section {
            None => "\t.pushsection __TEXT,__text,regular,pure_instructions".to_string(),
            Some(sec) if sec.split(',').count() < 3 => format!("\t.pushsection {sec},regular,pure_instructions"),
            Some(sec) => format!("\t.pushsection {sec}"),
        },
        rustc_target::spec::BinaryFormat::Coff => {
            if let Some(sec) = link_section {
                format!("\t.section {sec},\"xr\"")
            } else if function_sections {
                // Each function owns its COMDAT. A weak definition may occur in
                // several codegen units, while a strong duplicate is a link error.
                let selection = if weak { "discard" } else { "one_only" };
                if win64 {
                    format!("\t.section .text${sym},\"xr\"\n\t.linkonce {selection}")
                } else {
                    format!("\t.section .text${sym},\"xr\",{selection},{sym}")
                }
            } else {
                "\t.text".to_string()
            }
        }
        _ => match link_section {
            None => format!("\t.pushsection .text.{sym},\"ax\",%progbits"),
            Some(sec) => format!("\t.pushsection {sec},\"ax\",%progbits"),
        },
    }
}

fn x86_64_intel_naked(arch: &rustc_target::spec::Arch, options: rustc_ast::InlineAsmOptions) -> bool {
    *arch == rustc_target::spec::Arch::X86_64 && !options.contains(rustc_ast::InlineAsmOptions::ATT_SYNTAX)
}

#[cfg(test)]
pub(crate) mod label_tests {
    use super::*;

    /// `text` assembled by clang for `triple`; `None` on a host whose clang
    /// is missing or lacks the target.
    pub(crate) fn clang(triple: &str, text: &str) -> Option<Vec<u8>> {
        clang_result(triple, text).map(|r| r.unwrap_or_else(|stderr| panic!("clang rejects this for {triple}:\n{text}\n{stderr}")))
    }

    /// Like [`clang`], with clang's errors when it rejects `text`.
    pub(crate) fn clang_result(triple: &str, text: &str) -> Option<Result<Vec<u8>, String>> {
        use std::process::Command;
        if !Command::new("clang").arg("--version").output().is_ok_and(|o| o.status.success()) {
            return None;
        }
        let dir = x86::inline::TempDir::new().expect("create private temp dir");
        let (src, obj) = (dir.path().join("in.s"), dir.path().join("out.o"));
        std::fs::write(&src, text).unwrap();
        let out = Command::new("clang").args(["-target", triple, "-c"]).arg(&src).arg("-o").arg(&obj).output().unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        if !out.status.success() && (stderr.contains("unable to create target") || stderr.contains("No available targets")) {
            return None;
        }
        Some(if out.status.success() { Ok(std::fs::read(&obj).unwrap()) } else { Err(stderr.into_owned()) })
    }

    #[test]
    fn global_asm_aliases_only_local_imports() {
        use forge_ir::{DataKind, Linkage, ModuleDecls, Signature};
        use object::{Object, ObjectSymbol, SymbolScope};

        for triple in ["x86_64-unknown-linux-gnu", "aarch64-unknown-linux-gnu", "aarch64-apple-darwin", "x86_64-pc-windows-msvc"] {
            let darwin = triple.contains("apple");
            let p = if darwin { "_" } else { "" };
            let elf = triple.contains("linux");
            let ty = if elf { ".type pointer,%object\n.size pointer,8\n" } else { "" };
            let text = format!(
                ".text\n{p}entry:\nret\n.globl {p}public\n{p}public:\nret\n.data\n\
                 {ty}{p}pointer:\n.quad {p}entry\n{p}unused:\n.quad {p}outside\n"
            );
            let Some(bytes) = clang(triple, &text) else { continue };
            let mut decls = ModuleDecls::default();
            let entry = decls.declare_func("entry", Signature::new(&[], &[]), Linkage::Import);
            let pointer = decls.declare_data("pointer", Linkage::WeakImport, DataKind::ReadOnly);
            decls.declare_data("unused", Linkage::Local, DataKind::ReadOnly);
            decls.declare_data("outside", Linkage::Import, DataKind::ReadOnly);
            decls.declare_func("public", Signature::new(&[], &[]), Linkage::Import);
            let mut other = decls.clone();
            let aliases = bind_local_labels(&mut decls, "crate.abc-cgu.0", &bytes).unwrap();
            assert_ne!(aliases, bind_local_labels(&mut other, "crate.abc-cgu.1", &bytes).unwrap());
            assert!(bind_local_labels(&mut decls, "crate.abc-cgu.0", &bytes).unwrap().is_empty());
            assert_eq!(aliases.matches(".set ").count(), 2);
            assert_eq!(decls.func_by_name(&decls.func(entry).name), Some(entry));
            assert_eq!(decls.data_by_name(&decls.data(pointer).name), Some(pointer));
            assert_eq!(decls.data(pointer).linkage, Linkage::Import);
            let joined = clang(triple, &(text + &aliases)).unwrap();
            let obj = object::File::parse(&*joined).unwrap();
            for (name, alias) in [("entry", &decls.func(entry).name), ("pointer", &decls.data(pointer).name)] {
                let local = obj.symbol_by_name(&format!("{p}{name}")).unwrap();
                let bound = obj.symbol_by_name(&format!("{p}{alias}")).unwrap();
                assert!(local.is_local());
                if elf && name == "pointer" {
                    assert_eq!((local.kind(), local.size()), (object::SymbolKind::Data, 8));
                }
                assert_eq!(bound.scope(), SymbolScope::Linkage, "{triple}");
                assert_eq!((local.section(), local.address()), (bound.section(), bound.address()));
            }
        }
    }

    /// The assembler resolved every branch to an exit label and kept the
    /// labels out of the object.
    pub(crate) fn assert_exits_are_local(triple: &str, object: &[u8]) {
        use object::{Object, ObjectSection, ObjectSymbol, SectionKind};
        let file = object::File::parse(object).unwrap_or_else(|e| panic!("invalid object for {triple}: {e}"));
        assert!(file.symbols().all(|s| !s.name().unwrap_or("").contains(EXIT_LABEL)), "{triple}: an exit label is a symbol");
        assert!(
            file.sections().filter(|s| s.kind() == SectionKind::Text).all(|s| s.relocations().next().is_none()),
            "{triple}: a branch to an exit label is a relocation"
        );
    }

    #[test]
    fn exit_stubs_record_which_label_the_code_took() {
        let stubs = exit_stubs(".L", 2, "jmp", |k| format!("\tmov eax, {k}\n"));
        assert_eq!(
            stubs,
            "\tmov eax, 0\n\tjmp .Lforge_asm_exit_end\n\
             .Lforge_asm_exit_1:\n\tmov eax, 1\n\tjmp .Lforge_asm_exit_end\n\
             .Lforge_asm_exit_2:\n\tmov eax, 2\n\
             .Lforge_asm_exit_end:\n"
        );
        assert_eq!(exit_label(local_label_prefix(false), 1), ".Lforge_asm_exit_1");
        assert_eq!(exit_label(local_label_prefix(true), 3), "Lforge_asm_exit_3");
    }

    #[test]
    fn aarch64_wrappers_of_one_file_branch_to_their_own_exits() {
        for (triple, darwin) in [("aarch64-unknown-linux-gnu", false), ("aarch64-apple-darwin", true), ("aarch64-pc-windows-msvc", false)] {
            let local = local_label_prefix(darwin);
            let body = format!("\tcbz x1, {}\n\ttbnz x1, #63, {}\n", exit_label(local, 1), exit_label(local, 2));
            let stubs = aarch64_exit_stubs(local, 2, 40);
            // x0 is saved before it carries the number, on every way out.
            assert_eq!(stubs.matches("\tstr x0, [x29, #24]\n\tmov x0, #").count(), 3, "{stubs}");
            assert!(stubs.ends_with(&format!("{local}forge_asm_exit_end:\n\tstr x0, [x29, #40]\n")), "{stubs}");
            let wrapper = |name: &str| unique_exit_labels(&format!("{name}:\n{body}{stubs}\tret\n"), name);
            let (a, b) = (wrapper("__forge_asm_00000000000000aa"), wrapper("__forge_asm_00000000000000bb"));
            for k in ["1", "2", "end"] {
                assert!(a.contains(&format!("{local}forge_asm_exit_00000000000000aa_{k}:\n")), "{a}");
            }
            assert!(a.contains(&format!("\tcbz x1, {local}forge_asm_exit_00000000000000aa_1\n")), "{a}");
            assert!(!b.contains("00000000000000aa"), "{b}");
            // The same block twice in one file would otherwise define its labels twice.
            let Some(object) = clang(triple, &format!("\t.text\n{a}{b}")) else { return };
            assert_exits_are_local(triple, &object);
        }
    }

    #[test]
    fn symbols_are_quoted_when_the_assembler_would_split_them() {
        assert_eq!(symbol_text("_ZN4core3fmt5write17h0123456789abcdefE", 0, false), "_ZN4core3fmt5write17h0123456789abcdefE");
        assert_eq!(symbol_text("WORDS", 16, true), "_WORDS+16");
        assert_eq!(symbol_text("WORDS", -8, false), "WORDS-8");
        assert_eq!(symbol_text("exit@GLIBC_2.2.5", 0, false), "\"exit@GLIBC_2.2.5\"");
        assert_eq!(symbol_text("a b", 8, true), "\"_a b\"+8");
        assert_eq!(symbol_text("say \"hi\"\\", 0, false), "\"say \\\"hi\\\"\\\\\"");
        assert_eq!(symbol_text("\x01raw", 0, true), "raw");
        assert_eq!(symbol_text("", 0, false), "\"\"");

        use object::{Object, ObjectSymbol};
        for (triple, darwin) in [("x86_64-unknown-linux-gnu", false), ("x86_64-apple-darwin", true), ("aarch64-unknown-linux-gnu", false)] {
            let names = ["forge-asm goto: quoted fn", "exit@GLIBC_2.2.5"];
            let text = format!("\t.data\n\t.quad {}\n\t.quad {}\n", symbol_text(names[0], 0, darwin), symbol_text(names[1], 8, darwin));
            let Some(bytes) = clang(triple, &text) else { return };
            let file = object::File::parse(&*bytes).unwrap();
            let mut undefined: Vec<_> = file.symbols().filter(|s| s.is_undefined()).filter_map(|s| s.name().ok()).filter(|n| !n.is_empty()).collect();
            undefined.sort_unstable();
            let mut expected = names.map(|n| crate::asm_symbol_name(n, darwin));
            expected.sort_unstable();
            assert_eq!(undefined, expected, "{triple}");
        }
    }
}

#[cfg(test)]
mod feature_tests {
    use super::label_tests::clang_result;
    use super::{AARCH64_ARCH_EXTENSIONS, AARCH64_GNU_AS_MIN_ARCH, Arg, Class, arch_extension_lines, assemble, cli_enabled_features};

    #[test]
    fn features_beyond_the_baseline_get_an_arch_extension() {
        // rten-gemm's int8 kernels (#1198).
        assert_eq!(arch_extension_lines(["i8mm"], &[], false), "\t.arch_extension i8mm\n");
        // The assemblers' names, each once, none for the session's features.
        assert_eq!(
            arch_extension_lines(["neon", "fp16", "fhm", "paca", "pacg", "rand", "mte", "spe", "dotprod"], &["neon", "fp-armv8", "fp16"], false),
            "\t.arch_extension fp16fml\n\t.arch_extension pauth\n\t.arch_extension rng\n\t.arch_extension memtag\n\t.arch_extension profile\n\t.arch_extension dotprod\n"
        );
        // Non-GNU-as path (Apple clang / LLVM): no GNU-as `.arch` directives.
        assert_eq!(
            arch_extension_lines(
                ["fcma", "flagm2", "jsconv", "frintts", "rcpc2", "wfxt", "dpb", "dpb2", "dit", "vh", "bti", "v8.2a", "outline-atomics"],
                &[],
                false,
            ),
            ""
        );
        // Newer than GNU `as` 2.42.
        assert_eq!(arch_extension_lines(["sve2p1", "sme2p1", "fp8", "faminmax", "lut"], &[], false), "");
        assert_eq!(arch_extension_lines(["sve2p1", "sme2p1", "fp8", "faminmax", "lut"], &[], true), "");
        for (feature, ext) in AARCH64_ARCH_EXTENSIONS {
            assert!(!ext.is_empty() && !ext.starts_with("no"), "{feature}: {ext}");
        }
        for &(feature, level, arch) in AARCH64_GNU_AS_MIN_ARCH {
            assert_eq!(arch, format!("armv8.{level}-a"), "{feature}: {arch}");
            assert!(
                !AARCH64_ARCH_EXTENSIONS.iter().any(|&(f, _)| f == feature),
                "{feature} must not appear in both AARCH64_ARCH_EXTENSIONS and AARCH64_GNU_AS_MIN_ARCH"
            );
            assert!(
                GNU_AS_PROBES.iter().any(|&(f, _)| f == feature),
                "{feature} in AARCH64_GNU_AS_MIN_ARCH is missing a probe in GNU_AS_PROBES"
            );
        }
    }

    #[test]
    fn gnu_as_emits_arch_before_extensions() {
        // Each GNU `as` minimum architecture level emits `.arch armv8.X-a`
        // (compatible with binutils 2.38/2.40/2.42/2.44).
        assert_eq!(arch_extension_lines(["vh"], &["neon", "fp-armv8"], true), "\t.arch armv8.1-a\n");
        assert_eq!(arch_extension_lines(["dpb"], &["neon", "fp-armv8"], true), "\t.arch armv8.2-a\n");
        assert_eq!(arch_extension_lines(["jsconv"], &["neon", "fp-armv8"], true), "\t.arch armv8.3-a\n");
        assert_eq!(arch_extension_lines(["fcma"], &["neon", "fp-armv8"], true), "\t.arch armv8.3-a\n");
        assert_eq!(arch_extension_lines(["dit"], &["neon", "fp-armv8"], true), "\t.arch armv8.4-a\n");
        assert_eq!(arch_extension_lines(["rcpc2"], &["neon", "fp-armv8"], true), "\t.arch armv8.4-a\n");
        assert_eq!(arch_extension_lines(["dpb2"], &["neon", "fp-armv8"], true), "\t.arch armv8.5-a\n");
        assert_eq!(arch_extension_lines(["flagm2"], &["neon", "fp-armv8"], true), "\t.arch armv8.5-a\n");
        assert_eq!(arch_extension_lines(["frintts"], &["neon", "fp-armv8"], true), "\t.arch armv8.5-a\n");
        assert_eq!(arch_extension_lines(["wfxt"], &["neon", "fp-armv8"], true), "\t.arch armv8.7-a\n");
        // Single `.arch` emitted strictly BEFORE `.arch_extension` so nothing is reset.
        assert_eq!(
            arch_extension_lines(["i8mm", "dpb", "jsconv"], &["neon", "fp-armv8"], true),
            "\t.arch armv8.3-a\n\t.arch_extension i8mm\n"
        );
        // Highest required `.arch` wins (`dpb2`/`flagm2`/`frintts` -> armv8.5-a; `wfxt` -> armv8.7-a).
        assert_eq!(
            arch_extension_lines(["neon", "vh", "dpb", "jsconv", "dit", "dpb2", "aes", "rcpc2"], &["neon", "fp-armv8"], true),
            "\t.arch armv8.5-a\n\t.arch_extension aes\n"
        );
        assert_eq!(
            arch_extension_lines(["jsconv", "rcpc2", "flagm2", "fcma", "frintts", "wfxt", "i8mm"], &["neon", "fp-armv8"], true),
            "\t.arch armv8.7-a\n\t.arch_extension i8mm\n"
        );
        // Baseline features do not trigger `.arch`.
        assert_eq!(arch_extension_lines(["neon", "dpb", "jsconv"], &["neon", "dpb", "jsconv"], true), "");
        // When `.arch` is emitted, non-neon baseline extensions are re-emitted
        // after `.arch` so `.arch` cannot drop them.
        assert_eq!(
            arch_extension_lines(["neon", "aes", "jsconv"], &["neon", "aes"], true),
            "\t.arch armv8.3-a\n\t.arch_extension aes\n"
        );
    }

    #[test]
    fn the_last_target_feature_flag_wins() {
        assert_eq!(cli_enabled_features("+i8mm, +sve2,-i8mm,+bf16,+bf16"), ["sve2", "bf16"]);
        assert_eq!(cli_enabled_features("-neon,+lse"), ["lse"]);
        assert!(cli_enabled_features("").is_empty());
    }

    /// An instruction of each stable feature in the table.
    const PROBES: &[(&str, &str)] = &[
        ("aes", "aese v0.16b, v1.16b"),
        ("bf16", "bfdot v0.4s, v1.8h, v2.8h"),
        ("crc", "crc32cx w0, w1, x2"),
        ("dotprod", "udot v0.4s, v1.16b, v2.16b"),
        ("f32mm", "fmmla z0.s, z1.s, z2.s"),
        ("f64mm", "fmmla z0.d, z1.d, z2.d"),
        ("fhm", "fmlal v0.4s, v1.4h, v2.4h"),
        ("flagm", "cfinv"),
        ("fp16", "fadd v0.8h, v1.8h, v2.8h"),
        ("i8mm", "ummla v16.4s, v17.16b, v18.16b"),
        ("lor", "ldlarb w0, [x1]"),
        ("lse", "ldadd x0, x1, [x2]"),
        ("mte", "irg x0, x1"),
        ("paca", "pacia x0, x1"),
        ("pacg", "pacga x0, x1, x2"),
        ("pan", "msr PAN, #1"),
        ("rand", "mrs x0, RNDR"),
        ("ras", "esb"),
        ("rcpc", "ldapr x0, [x1]"),
        ("rdm", "sqrdmlah v0.4s, v1.4s, v2.4s"),
        ("sb", "sb"),
        ("sha2", "sha256h q0, q1, v2.4s"),
        ("sha3", "eor3 v0.16b, v1.16b, v2.16b, v3.16b"),
        ("sm4", "sm4e v0.4s, v1.4s"),
        ("spe", "psb csync"),
        ("ssbs", "msr SSBS, #1"),
        ("sve", "add z0.s, z1.s, z2.s"),
        ("sve2", "sqdmlalb z0.s, z1.h, z2.h"),
        ("sve2-aes", "aese z0.b, z0.b, z1.b"),
        ("sve2-bitperm", "bdep z0.s, z1.s, z2.s"),
        ("sve2-sha3", "rax1 z0.d, z1.d, z2.d"),
        ("sve2-sm4", "sm4e z0.s, z0.s, z1.s"),
    ];

    /// Instructions requiring GNU-as `.arch armv8.X-a` directives.
    const GNU_AS_PROBES: &[(&str, &str)] = &[
        ("vh", "mrs x0, sctlr_el12"),
        ("dpb", "dc cvap, x0"),
        ("fcma", "fcmla v0.4s, v1.4s, v2.4s, #0"),
        ("jsconv", "fjcvtzs w0, d0"),
        ("dit", "msr dit, #1"),
        ("rcpc2", "ldapur x0, [x1, #8]"),
        ("dpb2", "dc cvadp, x0"),
        ("flagm2", "axflag"),
        ("frintts", "frint32z d0, d1"),
        ("wfxt", "wfet x0"),
    ];

    /// Every extension of the table, in a file of its own: the assembler
    /// reports each name it does not know.
    fn every_extension(gnu_as: bool) -> String {
        let arch_features = if gnu_as { AARCH64_GNU_AS_MIN_ARCH } else { &[] };
        let all = arch_extension_lines(
            AARCH64_ARCH_EXTENSIONS
                .iter()
                .map(|&(feature, _)| feature)
                .chain(arch_features.iter().map(|&(feature, _, _)| feature)),
            &[],
            gnu_as,
        );
        format!("{all}\t.text\n\tnop\n")
    }

    #[test]
    fn arch_extensions_enable_their_instructions() {
        for triple in ["aarch64-apple-darwin", "aarch64-unknown-linux-gnu"] {
            // Not even Apple's default (an M1) has i8mm.
            let ummla = "\t.text\n\tummla v16.4s, v17.16b, v18.16b\n";
            let Some(without) = clang_result(triple, ummla) else { continue };
            assert!(without.is_err_and(|e| e.contains("i8mm")), "{triple}: ummla assembled without i8mm");
            let all = every_extension(false);
            if let Some(Err(e)) = clang_result(triple, &all) {
                panic!("{triple}: clang rejects an extension of the table:\n{all}{e}");
            }
            for (feature, instruction) in PROBES {
                let text = format!("\t.text\n{}\t{instruction}\n", arch_extension_lines([*feature], &[], false));
                if let Some(Err(e)) = clang_result(triple, &text) {
                    panic!("{triple}: {feature}:\n{text}{e}");
                }
            }
        }
    }

    /// `text` assembled by GNU `as` for aarch64 (`aarch64-linux-gnu-as`, or
    /// `as` on an aarch64 Linux host), with its errors when it rejects it.
    /// `None` without one, or with one older than `min_version`.
    fn gnu_as_result(text: &str, min_version: (u32, u32)) -> Option<Result<(), String>> {
        use std::process::Command;
        let native = cfg!(all(target_os = "linux", target_arch = "aarch64"));
        let (program, banner) = ["aarch64-linux-gnu-as"].into_iter().chain(native.then_some("as")).find_map(|program| {
            let out = Command::new(program).arg("--version").output().ok().filter(|o| o.status.success())?;
            let banner = String::from_utf8_lossy(&out.stdout).lines().next()?.to_owned();
            banner.starts_with("GNU assembler").then_some((program, banner))
        })?;
        // "GNU assembler (GNU Binutils for Ubuntu) 2.42", "... version 2.41-37.fc40".
        let mut version = banner.split_whitespace().last()?.split(|c: char| !c.is_ascii_digit()).map(str::parse::<u32>);
        if let (Some(Ok(major)), Some(Ok(minor))) = (version.next(), version.next())
            && (major, minor) < min_version
        {
            return None;
        }
        let dir = super::x86::inline::TempDir::new().expect("create private temp dir");
        let (src, obj) = (dir.path().join("in.s"), dir.path().join("out.o"));
        std::fs::write(&src, text).unwrap();
        let out = Command::new(program).arg(&src).arg("-o").arg(&obj).output().unwrap();
        Some(if out.status.success() { Ok(()) } else { Err(String::from_utf8_lossy(&out.stderr).into_owned()) })
    }

    #[test]
    fn gnu_as_takes_every_extension_and_its_instructions() {
        // `.arch armv8.X-a` directives work on binutils 2.38/2.40+ (Ubuntu 22.04 / Debian 12).
        for (feature, instruction) in GNU_AS_PROBES {
            let text = format!("\t.text\n{}\t{instruction}\n", arch_extension_lines([*feature], &[], true));
            let Some(result) = gnu_as_result(&text, (2, 38)) else { return };
            if let Err(e) = result {
                panic!("GNU `as`: {feature}:\n{text}{e}");
            }
        }
        // `.arch` emitted before `.arch_extension` preserves extensions like `i8mm`
        // and enables `i8mm` even on binutils 2.38/2.40 (which require >= armv8.2-a).
        let combined = format!(
            "\t.text\n{}\tdc cvadp, x0\n\tfjcvtzs w0, d0\n\tldapur x0, [x1, #8]\n\twfet x0\n\tummla v16.4s, v17.16b, v18.16b\n",
            arch_extension_lines(["i8mm", "dpb", "dpb2", "jsconv", "rcpc2", "wfxt"], &["neon", "fp-armv8"], true)
        );
        if let Some(Err(e)) = gnu_as_result(&combined, (2, 38)) {
            panic!("GNU `as`: combined wfxt+i8mm:\n{combined}{e}");
        }
        // The full `.arch_extension` table targets GNU `as` 2.42+.
        let all = every_extension(true);
        let Some(result) = gnu_as_result(&all, (2, 42)) else { return };
        if let Err(e) = result {
            panic!("GNU `as` rejects an extension of the table:\n{all}{e}");
        }
        for (feature, instruction) in PROBES {
            let text = format!("\t.text\n{}\t{instruction}\n", arch_extension_lines([*feature], &[], true));
            if let Some(Err(e)) = gnu_as_result(&text, (2, 42)) {
                panic!("GNU `as`: {feature}:\n{text}{e}");
            }
        }
    }

    #[test]
    fn assemble_dot_and_mmla_instructions() {
        let vreg = |op: usize, suffix: &str| Arg::Reg { op, modifier: Some('v'), suffix: suffix.to_string() };
        let class_of = |_: usize| Some(Class::Vreg);
        let cases = [
            ("smmla", ".4s", ".16b", ".16b", 0x4E80_A400u32),
            ("ummla", ".4s", ".16b", ".16b", 0x6E80_A400),
            ("usmmla", ".4s", ".16b", ".16b", 0x4E80_AC00),
            ("sdot", ".2s", ".8b", ".8b", 0x0E80_9400),
            ("sdot", ".4s", ".16b", ".16b", 0x4E80_9400),
            ("udot", ".2s", ".8b", ".8b", 0x2E80_9400),
            ("udot", ".4s", ".16b", ".16b", 0x6E80_9400),
            ("usdot", ".2s", ".8b", ".8b", 0x0E80_9C00),
            ("usdot", ".4s", ".16b", ".16b", 0x4E80_9C00),
        ];
        for (mn, sd, sn, sm, want) in cases {
            let enc = assemble(mn, &[vreg(0, sd), vreg(1, sn), vreg(2, sm)], &class_of)
                .unwrap_or_else(|| panic!("failed to assemble {mn} {sd}, {sn}, {sm}"));
            assert_eq!(enc.word, want, "{mn} {sd}");
            assert_eq!(enc.defs, vec![('d', 0)]);
            assert_eq!(enc.uses, vec![('n', 1), ('m', 2), ('t', 0)]);
        }
        // Invalid arrangements must be rejected cleanly.
        assert!(assemble("smmla", &[vreg(0, ".2s"), vreg(1, ".8b"), vreg(2, ".8b")], &class_of).is_none());
        assert!(assemble("sdot", &[vreg(0, ".4s"), vreg(1, ".8b"), vreg(2, ".16b")], &class_of).is_none());
        assert!(assemble("udot", &[vreg(0, ".2s"), vreg(1, ".16b"), vreg(2, ".16b")], &class_of).is_none());
    }
}

#[cfg(test)]
mod naked_tests {
    use rustc_ast::InlineAsmOptions;
    use rustc_target::spec::{Arch, BinaryFormat};

    use super::{naked_section_directive, naked_section_epilogue, x86_64_intel_naked};

    #[test]
    fn naked_intel_syntax_enabled_for_all_x86_64_targets() {
        assert!(x86_64_intel_naked(&Arch::X86_64, InlineAsmOptions::empty()));
        assert!(!x86_64_intel_naked(&Arch::X86_64, InlineAsmOptions::ATT_SYNTAX));
        assert!(!x86_64_intel_naked(&Arch::AArch64, InlineAsmOptions::empty()));
    }

    #[test]
    fn naked_section_directive_elf_honors_link_section() {
        assert_eq!(
            naked_section_directive(BinaryFormat::Elf, "boot_entry", None, true, false, false),
            "\t.pushsection .text.boot_entry,\"ax\",%progbits"
        );
        assert_eq!(
            naked_section_directive(BinaryFormat::Elf, "boot_entry", Some(".custom_boot"), true, false, false),
            "\t.pushsection .custom_boot,\"ax\",%progbits"
        );
    }

    #[test]
    fn naked_section_directive_darwin_honors_link_section() {
        assert_eq!(
            naked_section_directive(BinaryFormat::MachO, "_boot_entry", None, true, false, false),
            "\t.pushsection __TEXT,__text,regular,pure_instructions"
        );
        assert_eq!(
            naked_section_directive(BinaryFormat::MachO, "_boot_entry", Some("__TEXT,__custom"), true, false, false),
            "\t.pushsection __TEXT,__custom,regular,pure_instructions"
        );
        assert_eq!(
            naked_section_directive(
                BinaryFormat::MachO,
                "_boot_entry",
                Some("__TEXT,__custom,regular,pure_instructions"),
                true,
                false,
                false,
            ),
            "\t.pushsection __TEXT,__custom,regular,pure_instructions"
        );
    }

    #[test]
    fn naked_section_epilogue_restores_section_for_elf_and_darwin() {
        assert_eq!(naked_section_epilogue(BinaryFormat::MachO, "_boot_entry"), "\t.popsection\n");
        assert_eq!(naked_section_epilogue(BinaryFormat::Elf, "boot_entry"), "\t.size boot_entry, . - boot_entry\n\t.popsection\n");
        assert_eq!(naked_section_epilogue(BinaryFormat::Coff, "boot_entry"), "");
    }

    #[test]
    fn naked_section_directive_coff_honors_link_section() {
        assert_eq!(
            naked_section_directive(BinaryFormat::Coff, "boot_entry", None, false, false, true),
            "\t.text"
        );
        assert_eq!(
            naked_section_directive(BinaryFormat::Coff, "boot_entry", None, true, false, true),
            "\t.section .text$boot_entry,\"xr\"\n\t.linkonce one_only"
        );
        assert_eq!(
            naked_section_directive(BinaryFormat::Coff, "boot_entry", None, true, true, false),
            "\t.section .text$boot_entry,\"xr\",discard,boot_entry"
        );
        assert_eq!(
            naked_section_directive(BinaryFormat::Coff, "boot_entry", Some(".q1code"), true, false, true),
            "\t.section .q1code,\"xr\""
        );
    }
}

#[path = "asm_gnu.rs"]
pub(crate) mod gnu;

#[path = "asm_x86.rs"]
mod x86;
pub(crate) use x86::{
    codegen as codegen_x86, f16_convert as x86_f16_convert, sysv_compare_exchange_128, win64_compare_exchange_128,
};
