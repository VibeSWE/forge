//! IR verifier: structural, type and SSA-dominance checks.

use crate::analysis::{Cfg, DomTree};
use crate::entity::*;
use crate::function::*;
use crate::inst::*;
use crate::module::*;
use crate::types::*;

#[derive(Debug, Clone)]
pub struct VerifyError {
    pub func: String,
    pub msg: String,
}

impl std::fmt::Display for VerifyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "verifier error in {}: {}", self.func, self.msg)
    }
}
impl std::error::Error for VerifyError {}

pub fn verify_module(m: &Module) -> Result<(), VerifyError> {
    check_decls(&m.decls).map_err(|msg| VerifyError { func: "<module>".into(), msg })?;
    for (_, f) in m.defined_funcs() {
        verify_function(f, Some(&m.decls))?;
    }
    Ok(())
}

/// Module declarations the object writers can trust: symbols in range and
/// free of NUL bytes, power-of-two data alignments and every data relocation on an
/// initialized pointer-sized slot (the writers patch addends in place).
/// The text parser enforces the same; the binary decoders call this.
pub fn check_decls(d: &ModuleDecls) -> Result<(), String> {
    let (nf, nd) = (d.funcs.len(), d.datas.len());
    let ptr = d.ptr_bytes() as usize;
    if d.personality.is_some_and(|p| p.index() >= nf) {
        return Err("personality out of range".into());
    }
    // Object string tables are NUL-terminated.
    if let Some(name) = d
        .funcs
        .iter()
        .map(|f| &f.name)
        .chain(d.datas.iter().map(|d| &d.name))
        .chain(d.data_aliases.iter().map(|a| &a.name))
        .find(|n| n.contains('\0'))
    {
        return Err(format!("symbol name {name:?} contains a NUL byte"));
    }
    for func in &d.funcs {
        if func.align != 0 && (!func.align.is_power_of_two() || func.align > (1 << 29)) {
            return Err(format!("@{}: function alignment {} is not a power of two up to 2^29", func.name, func.align));
        }
        if func.explicit_target_features && func.target_features.is_none() {
            return Err(format!("@{}: explicit_target_features requires target_features", func.name));
        }
        if let Some(tf) = &func.target_features
            && let Some(bad) = tf.as_slice().iter().find(|name| !TargetFeatures::is_valid_name(name))
        {
            return Err(format!("@{}: invalid target feature {bad:?}", func.name));
        }
    }
    if d.debug.as_ref().is_some_and(|dbg| dbg.funcs.iter().any(|f| f.func.index() >= nf)) {
        return Err("debug function out of range".into());
    }
    if d.debug.as_ref().is_some_and(|dbg| dbg.vars.iter().any(|v| v.func.index() >= nf)) {
        return Err("debug variable function out of range".into());
    }
    if d.debug.as_ref().is_some_and(|dbg| !dbg.vars.is_sorted_by_key(|v| v.func)) {
        return Err("debug variables not sorted by function".into());
    }
    for data in &d.datas {
        if !data.align.is_power_of_two() {
            return Err(format!("@{}: alignment {} is not a power of two", data.name, data.align));
        }
        for r in &data.relocs {
            let in_range = match r.target {
                Symbol::Func(id) => id.index() < nf,
                Symbol::Data(id) => id.index() < nd,
            };
            if !in_range {
                return Err(format!("@{}: relocation target out of range", data.name));
            }
            if data.kind == DataKind::Zeroed || data.bytes.len().saturating_sub(r.offset as usize) < ptr {
                return Err(format!("@{}: relocation has no initialized pointer-sized slot", data.name));
            }
        }
    }
    for alias in &d.data_aliases {
        if alias.target.index() >= nd {
            return Err(format!("@{}: data alias target out of range", alias.name));
        }
        if !alias.linkage.is_definition() {
            return Err(format!("@{}: data alias must have a definition linkage", alias.name));
        }
        if !d.datas[alias.target.index()].linkage.is_definition() {
            return Err(format!("@{}: data alias target @{} is not defined", alias.name, d.datas[alias.target.index()].name));
        }
    }
    Ok(())
}

const MAX_SLOT_ALIGN: u32 = 1 << 29;

/// Every entity a function names is in range: values, instructions,
/// blocks, value lists, stack slots, signatures, switch tables and (with
/// `decls`) symbols; value aliases form no cycle. The other checks (and
/// every pass) index with these freely, so a body decoded from disk must
/// pass this before anything else looks at it.
pub fn check_indices(f: &Function, decls: Option<&ModuleDecls>) -> Result<(), String> {
    let nv = f.values.len();
    let (ni, nb) = (f.insts.len(), f.blocks.len());
    let value = |v: Value| if v.index() < nv { Ok(()) } else { Err(format!("{v} out of range")) };
    let block = |b: Block| if b.index() < nb { Ok(()) } else { Err(format!("{b} out of range")) };
    let list = |l: ValueList| -> Result<(), String> {
        let end = l.start as usize + l.len as usize;
        let vals = f.pool.get(l.start as usize..end).ok_or_else(|| "value list out of range".to_string())?;
        vals.iter().try_for_each(|&v| value(v))
    };
    let call = |bc: &BlockCall| -> Result<(), String> {
        block(bc.block)?;
        list(bc.args)
    };
    let func = |id: FuncId| match decls {
        Some(d) if id.index() >= d.funcs.len() => Err(format!("{id} out of range")),
        _ => Ok(()),
    };
    let data = |id: DataId| match decls {
        Some(d) if id.index() >= d.datas.len() => Err(format!("{id} out of range")),
        _ => Ok(()),
    };
    if f.results.len() != ni {
        return Err("result table does not match the instructions".into());
    }
    for r in &f.results {
        if r.first as usize + r.len as usize > nv {
            return Err("instruction results out of range".into());
        }
    }
    for (k, vd) in f.values.iter().enumerate() {
        // Passes leave a dead value's position stale (a removed block
        // parameter); the defining entity must still exist.
        match vd.def {
            ValueDef::Result(i, _) if i.index() >= ni => {
                return Err(format!("v{k}: result of an invalid instruction"));
            }
            ValueDef::Param(b, _) if b.index() >= nb => {
                return Err(format!("v{k}: parameter of an invalid block"));
            }
            ValueDef::Alias(t) => {
                value(t)?;
                // An alias renames a value: `replace_uses` (the only way a
                // pass makes one) asserts that the two types are equal.
                // Passes read an operand's own type without resolving it
                // (codegen takes the width of a store from
                // `value_type(value)`), so a body decoded from disk must
                // not give the alias another type.
                if vd.ty != f.values[t.index()].ty {
                    return Err(format!(
                        "v{k}: alias of {t} has type {}, but {t} is {}",
                        vd.ty,
                        f.values[t.index()].ty
                    ));
                }
            }
            _ => {}
        }
    }
    // Alias chains end (`Function::resolve` would loop forever on a cycle).
    let mut state = vec![0u8; nv]; // 0 new, 1 on the current chain, 2 ends
    for start in 0..nv {
        let mut v = start;
        while state[v] == 0 {
            state[v] = 1;
            match f.values[v].def {
                ValueDef::Alias(t) => v = t.index(),
                _ => break,
            }
        }
        if state[v] == 1 && matches!(f.values[v].def, ValueDef::Alias(_)) {
            return Err(format!("v{v}: alias cycle"));
        }
        let mut v = start;
        while state[v] == 1 {
            state[v] = 2;
            if let ValueDef::Alias(t) = f.values[v].def {
                v = t.index();
            }
        }
    }
    for (bi, b) in f.blocks.iter().enumerate() {
        b.params.iter().try_for_each(|&v| value(v))?;
        // `ValueDef::Param` numbers parameters with a u16 and
        // `append_block_param`/`retain_block_params` panic past it: a count
        // above the last representable index would wrap when compared below.
        if b.params.len() > u16::MAX as usize + 1 {
            return Err(format!("block{bi}: parameter count {} exceeds the u16 index range", b.params.len()));
        }
        if let Some(i) = b.insts.iter().find(|i| i.index() >= ni) {
            return Err(format!("{i} out of range"));
        }
    }
    f.layout.iter().chain(&f.emit_order).try_for_each(|&b| block(b))?;
    // Frame layout rounds and masks with the alignment (`#[repr(align)]`
    // stops at 2^29).
    if let Some(k) = f.slots.iter().position(|s| !s.align.is_power_of_two() || s.align > MAX_SLOT_ALIGN) {
        return Err(format!("ss{k}: alignment {} is not a power of two up to 2^29", f.slots[k].align));
    }
    f.pool.iter().try_for_each(|&v| value(v))?;
    let nparams = f.sig.params.len();
    if f.ro_args.iter().chain(&f.deref_args).map(|a| a.0).chain(f.noalias_args.iter().copied()).any(|p| p as usize >= nparams) {
        return Err("argument attribute out of range".into());
    }
    if !f.ro_slices.is_empty() {
        let ptr_ty = if f.ptr_32 { Type::I32 } else { Type::I64 };
        for (idx, &(ptr, len, elem)) in f.ro_slices.iter().enumerate() {
            if ptr == len || ptr as usize >= nparams || len as usize >= nparams {
                return Err("ro_slices parameter index out of range or aliased".into());
            }
            if f.sig.params[ptr as usize].ty != ptr_ty || f.sig.params[len as usize].ty != ptr_ty {
                return Err("ro_slices parameters must be pointer-sized".into());
            }
            if elem == 0 {
                return Err("ro_slices element size must be positive".into());
            }
            if f.ro_slices[..idx].iter().any(|&(p2, l2, e2)| p2 == ptr && (l2 != len || e2 != elem)) {
                return Err("contradictory ro_slices metadata for same pointer parameter".into());
            }
        }
    }
    if !f.ro_slice_loads.is_empty() {
        let ptr_ty = if f.ptr_32 { Type::I32 } else { Type::I64 };
        for &(ptr, len, elem) in &f.ro_slice_loads {
            value(ptr)?;
            value(len)?;
            if ptr == len {
                return Err("ro_slice_loads pointer and length must be distinct values".into());
            }
            if f.value_type(ptr) != ptr_ty || f.value_type(len) != ptr_ty {
                return Err("ro_slice_loads values must be pointer-sized".into());
            }
            if elem == 0 {
                return Err("ro_slice_loads element size must be positive".into());
            }
        }
    }
    // Symbols only on laid-out instructions: a dead one may still name a
    // data object a later pass removed (nothing reads it again). Their
    // results and the block parameters are defined where they claim to be
    // (or replaced by an alias).
    let defined_as = |v: Value, def: ValueDef| match f.values[v.index()].def {
        ValueDef::Alias(_) => true,
        d => d == def,
    };
    for &b in &f.layout {
        for (n, &p) in f.blocks[b.index()].params.iter().enumerate() {
            if !defined_as(p, ValueDef::Param(b, n as u16)) {
                return Err(format!("{p} is not parameter {n} of {b}"));
            }
        }
        for &i in &f.blocks[b.index()].insts {
            for (k, r) in f.inst_results(i).enumerate() {
                if !defined_as(r, ValueDef::Result(i, k as u16)) {
                    return Err(format!("{r} is not result {k} of {i}"));
                }
            }
            match f.insts[i.index()] {
                InstData::SymbolAddr { sym: Symbol::Func(id), .. } | InstData::Call { callee: id, .. } => func(id)?,
                InstData::SymbolAddr { sym: Symbol::Data(id), .. } | InstData::TlsAddr { data: id } => data(id)?,
                _ => {}
            }
        }
    }
    for d in &f.insts {
        match *d {
            InstData::StackAddr { slot, .. } | InstData::Lifetime { slot, .. } if slot.index() >= f.slots.len() => {
                return Err(format!("{slot} out of range"));
            }
            InstData::CallIndirect { sig, .. } if sig.index() >= f.sigs.len() => return Err(format!("{sig} out of range")),
            _ => {}
        }
        match d {
            InstData::Call { args, .. } | InstData::CallIndirect { args, .. } | InstData::Return { args } => list(*args)?,
            InstData::Jump { dest } => call(dest)?,
            InstData::Brif { then_dest, else_dest, .. } => {
                call(then_dest)?;
                call(else_dest)?;
            }
            InstData::Invoke { normal, unwind, .. } => {
                call(normal)?;
                call(unwind)?;
            }
            InstData::Switch { table, .. } => {
                let t = f.switches.get(table.index()).ok_or_else(|| format!("{table} out of range"))?;
                t.cases.iter().try_for_each(|(_, bc)| call(bc))?;
                call(&t.default)?;
            }
            _ => {}
        }
    }
    // Every table, not only those a Switch instruction still references.
    for t in &f.switches {
        t.cases.iter().try_for_each(|(_, bc)| call(bc))?;
        call(&t.default)?;
    }
    for i in 0..ni {
        let mut bad = None;
        f.for_each_arg(Inst::new(i), |v| {
            if v.index() >= nv {
                bad = Some(v);
            }
        });
        if let Some(v) = bad {
            return Err(format!("{v} out of range"));
        }
    }
    Ok(())
}

/// Pool ownership: no two operand lists of laid-out instructions (call and
/// return arguments, every branch edge's arguments, each switch case and
/// default) name the same pool slot, and no two laid-out `Switch`
/// terminators name the same table. Passes rewrite lists and tables in
/// place ([`Function::map_args`], [`Function::list_mut`],
/// [`Function::for_each_dest_mut`]); with a shared entry such an edit would
/// silently change a second instruction too (Lean:
/// `wave28_pools_no_sharing.lean`, `edit_shared_changes_sibling`). Readers
/// of outside bodies call [`Function::unshare_pool_entries`]; a pass that
/// copies an instruction gives the copy its own lists
/// ([`Function::copy_inst_data`]).
pub fn check_pool_ownership(f: &Function) -> Result<(), String> {
    f.first_shared_pool_entry().map_or(Ok(()), Err)
}

pub fn verify_function(f: &Function, decls: Option<&ModuleDecls>) -> Result<(), VerifyError> {
    let err = |msg: String| Err(VerifyError { func: f.name.clone(), msg });
    if let Err(msg) = check_indices(f, decls) {
        return err(msg);
    }
    let ptr_ty = f.ptr_ty();
    if let Some(d) = decls
        && d.ptr_32 != f.ptr_32
    {
        return err(format!("function pointer width ({}) != module pointer width ({})", ptr_ty, d.ptr_ty()));
    }
    let Some(entry) = f.entry_block() else { return err("no entry block".into()) };

    // Entry params match the signature.
    let ep = f.block_params(entry);
    if ep.len() != f.sig.params.len() {
        return err(format!("entry block has {} params, signature has {}", ep.len(), f.sig.params.len()));
    }
    for (i, (&v, p)) in ep.iter().zip(&f.sig.params).enumerate() {
        if let ArgPurpose::ByVal { size, align } = p.purpose
            && (p.ty != ptr_ty || size == 0 || !align.is_power_of_two())
        {
            return err(format!("invalid byval layout on entry parameter {i}"));
        }
        if f.value_type(v) != p.ty {
            return err(format!("entry param {i} type {} != signature {}", f.value_type(v), p.ty));
        }
    }

    // Structure: each inst in one block, terminators last.
    let mut inst_block = vec![Block::INVALID; f.insts.len()];
    let mut inst_pos = vec![0u32; f.insts.len()];
    let mut in_layout = BitSet::new(f.blocks.len());
    for &b in &f.layout {
        if !in_layout.insert(b.index()) {
            return err(format!("{b} appears twice in layout"));
        }
        let insts = f.block_insts(b);
        if insts.is_empty() {
            return err(format!("{b} is empty"));
        }
        for (pos, &i) in insts.iter().enumerate() {
            if inst_block[i.index()].is_valid() {
                return err(format!("{i} placed twice"));
            }
            inst_block[i.index()] = b;
            inst_pos[i.index()] = pos as u32;
            let is_last = pos + 1 == insts.len();
            if f.inst(i).is_terminator() != is_last {
                return err(format!("{b}: terminator placement wrong at {i} ({})", f.inst(i).opcode_name()));
            }
        }
    }
    for &b in &f.layout {
        for (pi, &p) in f.block_params(b).iter().enumerate() {
            let Ok(pi16) = u16::try_from(pi) else {
                return err(format!("{b}: param {pi} exceeds the u16 param index range"));
            };
            if f.values[p.index()].def != ValueDef::Param(b, pi16) {
                return err(format!("{p} is not param {pi} of {b}"));
            }
        }
    }

    if let Err(msg) = check_pool_ownership(f) {
        return err(msg);
    }

    // One block that ends the function dominates itself only.
    let single = f.layout.len() == 1 && matches!(f.terminator(entry).map(|t| f.inst(t)), Some(InstData::Return { .. } | InstData::Trap { .. }));
    let dt = if single {
        None
    } else {
        let cfg = Cfg::compute(f);
        if !cfg.preds(entry).is_empty() {
            return err("entry block has predecessors".into());
        }
        Some(DomTree::compute(f, &cfg))
    };
    let dominates = |a: Block, b: Block| dt.as_ref().map_or(a == b, |dt| dt.dominates(a, b));

    // Is `v` available at instruction `user` (in block `ub`)? The def must
    // name the actual parameter or result at that index: passes index by that number.
    let available = |v: Value, ub: Block, upos: u32| -> bool {
        match f.value_def(v) {
            ValueDef::Param(b, k) => {
                in_layout.contains(b.index())
                    && f.blocks[b.index()].params.get(usize::from(k)) == Some(&v)
                    && dominates(b, ub)
            }
            ValueDef::Result(di, k) => {
                let db = inst_block[di.index()];
                if !db.is_valid() || f.inst_results(di).nth(usize::from(k)) != Some(v) {
                    return false;
                }
                if db == ub { inst_pos[di.index()] < upos } else { dominates(db, ub) }
            }
            ValueDef::Alias(_) => false,
        }
    };

    let check_bc = |bc: &BlockCall| -> Result<(), String> {
        if !in_layout.contains(bc.block.index()) {
            return Err(format!("branch to {} which is not in the layout", bc.block));
        }
        if bc.block == entry {
            return Err("branch to entry block".into());
        }
        let params = f.block_params(bc.block);
        let args = f.list(bc.args);
        if params.len() != args.len() {
            return Err(format!("branch to {} passes {} args, expected {}", bc.block, args.len(), params.len()));
        }
        for (&a, &p) in args.iter().zip(params) {
            if f.value_type(f.resolve(a)) != f.value_type(p) {
                return Err(format!("branch arg {a} type mismatch for {p} of {}", bc.block));
            }
        }
        Ok(())
    };

    for &b in &f.layout {
        for (pos, &inst) in f.block_insts(b).iter().enumerate() {
            let mut bad = None;
            f.for_each_arg(inst, |v| {
                let v = f.resolve(v);
                if bad.is_none() && !available(v, b, pos as u32) {
                    bad = Some(v);
                }
            });
            if let Some(v) = bad {
                let why = match f.value_def(v) {
                    ValueDef::Param(pb, k) if f.block_params(pb).get(usize::from(k)) != Some(&v) => {
                        format!("{v} is not parameter {k} of {pb}")
                    }
                    ValueDef::Result(di, k) if f.inst_results(di).nth(usize::from(k)) != Some(v) => {
                        format!("{v} is not result {k} of {di}")
                    }
                    _ => format!("{v} which does not dominate it"),
                };
                return err(format!("{inst} in {b} uses {why}"));
            }
            if let Some(msg) = result_mismatch(f, inst, ptr_ty) {
                return err(format!("{inst}: {msg}"));
            }
            let t = |v: Value| f.value_type(f.resolve(v));
            let res = |n: usize| f.value_type(f.result(inst, n));
            let d = f.inst(inst);
            let msg: Option<String> = match *d {
                InstData::Iconst { ty, .. } if !ty.is_int() => Some("iconst of float type".into()),
                InstData::Fconst { ty, .. } if !ty.is_float() => Some("fconst of int type".into()),
                InstData::Unary { op, ty, arg } => check_unary(op, t(arg), ty),
                InstData::Binary { op, args } => {
                    let (a, bt) = (t(args[0]), t(args[1]));
                    if a.is_vector() {
                        Some(format!("{} on a vector", op.name()))
                    } else if op.is_vector_only() {
                        Some(format!("{} is a vector-only op", op.name()))
                    } else if a != bt {
                        Some(format!("{} operands {a} and {bt} differ", op.name()))
                    } else if op.is_float() != a.is_float() {
                        Some(format!("{} on {a}", op.name()))
                    } else if res(0) != a {
                        Some("binary result type mismatch".into())
                    } else {
                        None
                    }
                }
                InstData::Overflow { args, .. } => {
                    (t(args[0]) != t(args[1]) || !t(args[0]).is_int()).then(|| "overflow op operand types".into())
                }
                InstData::Icmp { args, .. } => {
                    (t(args[0]) != t(args[1]) || !t(args[0]).is_int()).then(|| "icmp operand types".into())
                }
                InstData::Fcmp { args, .. } => {
                    (t(args[0]) != t(args[1]) || !t(args[0]).is_float()).then(|| "fcmp operand types".into())
                }
                InstData::Select { cond, args } => {
                    (t(args[0]) != t(args[1]) || !t(cond).is_int() || t(args[0]).is_vector())
                        .then(|| "select operand types".into())
                }
                InstData::Load { addr, .. } => (t(addr) != ptr_ty).then(|| "address is not a pointer".into()),
                InstData::AtomicLoad { ty, addr, .. } => {
                    if t(addr) != ptr_ty {
                        Some("address is not a pointer".into())
                    } else if ty.is_vector() {
                        Some("atomic_load does not support vector types".into())
                    } else {
                        None
                    }
                }
                InstData::Store { addr, .. } => (t(addr) != ptr_ty).then(|| "address is not a pointer".into()),
                InstData::AtomicStore { value, addr, .. } => {
                    if t(addr) != ptr_ty {
                        Some("address is not a pointer".into())
                    } else if t(value).is_vector() {
                        Some("atomic_store does not support vector types".into())
                    } else {
                        None
                    }
                }
                InstData::AtomicRmw { ty, addr, value, .. } => {
                    (t(addr) != ptr_ty || t(value) != ty || !ty.is_int()).then(|| "atomic_rmw types".into())
                }
                InstData::AtomicCas { ty, addr, expected, replacement, .. } => {
                    if t(addr) != ptr_ty || t(expected) != ty || t(replacement) != ty {
                        Some("atomic_cas types".into())
                    } else if ty.is_vector() {
                        Some("atomic_cas does not support vector types".into())
                    } else {
                        None
                    }
                }
                InstData::VariadicStart => {
                    if f.sig.variadic_from.map(usize::from) != Some(f.sig.params.len()) {
                        Some("variadic_start requires a variadic function definition".into())
                    } else if res(0) != ptr_ty {
                        Some("variadic_start result must be a pointer".into())
                    } else {
                        None
                    }
                }
                InstData::StackAddr { slot, .. } => {
                    if slot.index() >= f.slots.len() {
                        Some("bad stack slot".into())
                    } else if res(0) != ptr_ty {
                        Some("stack_addr result must be a pointer".into())
                    } else {
                        None
                    }
                }
                InstData::SymbolAddr { .. } => (res(0) != ptr_ty).then(|| "symbol_addr result must be a pointer".into()),
                InstData::TlsAddr { .. } => (res(0) != ptr_ty).then(|| "tls_addr result must be a pointer".into()),
                InstData::MemOp { kind, args } => {
                    if t(args[0]) != ptr_ty || t(args[2]) != ptr_ty {
                        Some("memop dst/len must be pointer-sized".into())
                    } else if kind == MemOpKind::Set && t(args[1]) != Type::I8 {
                        Some("memset byte must be i8".into())
                    } else if kind != MemOpKind::Set && t(args[1]) != ptr_ty {
                        Some("memcpy src must be a pointer".into())
                    } else {
                        None
                    }
                }
                InstData::Call { callee, args } => decls.and_then(|d| {
                    let sig = &d.funcs.get(callee.index())?.sig;
                    check_call(f, sig, f.list(args), inst)
                }),
                InstData::CallIndirect { sig, callee, args } => {
                    if sig.index() >= f.sigs.len() {
                        Some("bad sig ref".into())
                    } else if t(callee) != ptr_ty {
                        Some("callee is not a pointer".into())
                    } else {
                        check_call(f, &f.sigs[sig.index()], f.list(args), inst)
                    }
                }
                InstData::Jump { ref dest } => check_bc(dest).err(),
                InstData::Invoke { ref normal, ref unwind, .. } => {
                    // The invoking call is the last instruction before the
                    // terminator; a block without calls is fine (the call
                    // was removed: the terminator is a jump).
                    let insts = f.block_insts(b);
                    let last_call = insts.iter().rposition(|&i| f.inst(i).is_call());
                    if last_call.is_some_and(|p| p + 2 != insts.len()) {
                        Some("instructions between the invoking call and its invoke".into())
                    } else if let Some(p) = last_call {
                        // The unwind edge leaves at the call: a value computed
                        // after it (the call's own results too) never runs
                        // when the call unwinds, so the pad cannot take it.
                        f.list(unwind.args)
                            .iter()
                            .map(|&a| f.resolve(a))
                            .find(|&a| !available(a, b, p as u32))
                            .map(|a| format!("unwind argument {a} is not available before the invoking call"))
                            .or_else(|| check_bc(normal).err().or_else(|| check_bc(unwind).err()))
                    } else {
                        check_bc(normal).err().or_else(|| check_bc(unwind).err())
                    }
                }
                InstData::LandingPad => (res(0) != ptr_ty).then(|| "landingpad result must be a pointer".into()),
                InstData::Brif { cond, ref then_dest, ref else_dest } => {
                    if !t(cond).is_int() {
                        Some("brif condition must be an integer".into())
                    } else {
                        check_bc(then_dest).err().or_else(|| check_bc(else_dest).err())
                    }
                }
                InstData::Switch { arg, table } => {
                    if table.index() >= f.switches.len() {
                        Some("bad switch table".into())
                    } else if !t(arg).is_int() || t(arg) == Type::I128 {
                        Some("switch selector must be an integer of at most 64 bits".into())
                    } else {
                        let tb = &f.switches[table.index()];
                        tb.cases.iter().find_map(|(_, bc)| check_bc(bc).err()).or_else(|| check_bc(&tb.default).err())
                    }
                }
                InstData::Vconst { .. } => (res(0) != Type::V128).then(|| "vconst result must be v128".into()),
                InstData::Splat { shape, arg } => (t(arg) != shape.lane_ty() || res(0) != shape.vec_type())
                    .then(|| format!("splat.{shape} operand must be {} and result {}", shape.lane_ty(), shape.vec_type())),
                InstData::ExtractLane { shape, lane, arg } => (t(arg) != shape.vec_type()
                    || res(0) != shape.lane_ty()
                    || lane as u32 >= shape.lanes())
                .then(|| "extractlane types or lane".into()),
                InstData::InsertLane { shape, lane, args } => (t(args[0]) != shape.vec_type()
                    || t(args[1]) != shape.lane_ty()
                    || res(0) != shape.vec_type()
                    || lane as u32 >= shape.lanes())
                .then(|| "insertlane types or lane".into()),
                InstData::VUnary { op, shape, arg } => {
                    let vty = shape.vec_type();
                    if t(arg) != vty || res(0) != vty {
                        Some(format!("vector unary operand/result must be {vty}"))
                    } else {
                        check_vunary(op, shape)
                    }
                }
                InstData::VBinary { op, shape, args } => {
                    let vty = shape.vec_type();
                    if t(args[0]) != vty || t(args[1]) != vty || res(0) != vty {
                        Some(format!("vector binary operands/result must be {vty}"))
                    } else {
                        check_vbinary(op, shape)
                    }
                }
                InstData::VIcmp { shape, args, .. } => {
                    let vty = shape.vec_type();
                    (t(args[0]) != vty || t(args[1]) != vty || res(0) != vty || shape.is_float())
                        .then(|| format!("vicmp.{shape} needs {vty} operands and an integer shape"))
                }
                InstData::VFcmp { shape, args, .. } => {
                    let vty = shape.vec_type();
                    (t(args[0]) != vty || t(args[1]) != vty || res(0) != vty || !shape.is_float())
                        .then(|| format!("vfcmp.{shape} needs {vty} operands and a float shape"))
                }
                InstData::VSelect { args } => {
                    let vty = t(args[0]);
                    (!vty.is_vector() || t(args[1]) != vty || t(args[2]) != vty || res(0) != vty)
                        .then(|| "vselect operands and result must have the same vector type".into())
                }
                InstData::Shuffle { args, idx } => {
                    if t(args[0]) != Type::V128 || t(args[1]) != Type::V128 || res(0) != Type::V128 {
                        Some("shuffle operands must be v128".into())
                    } else if idx.iter().any(|&i| i >= 32) {
                        Some("shuffle index out of range".into())
                    } else {
                        None
                    }
                }
                InstData::VBitmask { shape, arg } => (t(arg) != shape.vec_type() || res(0) != shape.bitmask_ty())
                    .then(|| {
                        format!("vbitmask.{shape} takes a {} and gives an {}", shape.vec_type(), shape.bitmask_ty())
                    }),
                InstData::VReduce { op, shape, arg } => {
                    use BinaryOp::*;
                    let ok = if shape.is_float() {
                        matches!(op, Fadd | Fmin | Fmax)
                    } else {
                        matches!(op, Iadd | Smin | Smax | Umin | Umax | Band | Bor | Bxor | Imul)
                    };
                    let vty = shape.vec_type();
                    if t(arg) != vty || res(0) != shape.lane_ty() {
                        Some(format!("vreduce operand must be {vty}, result the lane type"))
                    } else if !ok {
                        Some(format!("vreduce_{} on {shape}", op.name()))
                    } else {
                        None
                    }
                }
                InstData::VConcat { args } => {
                    let wide = t(args[0]).double_vector();
                    (wide.is_none() || t(args[1]) != t(args[0]) || Some(res(0)) != wide).then(|| {
                        "vconcat takes two v128 operands and produces v256, or two v256 and produces v512".into()
                    })
                }
                InstData::VHalf { arg, .. } => {
                    let half = t(arg).half_vector();
                    (half.is_none() || Some(res(0)) != half)
                        .then(|| "vhalf takes a v256 operand and produces v128, or a v512 and produces v256".into())
                }
                InstData::Return { args } => {
                    let a = f.list(args);
                    if a.len() != f.sig.returns.len() {
                        Some(format!("return of {} values, signature has {}", a.len(), f.sig.returns.len()))
                    } else {
                        a.iter()
                            .zip(&f.sig.returns)
                            .find(|(v, r)| t(**v) != r.ty)
                            .map(|(v, r)| format!("return value {v} is not {}", r.ty))
                    }
                }
                _ => None,
            };
            if let Some(m) = msg {
                let mut s = String::new();
                let _ = crate::print::write_inst(&mut s, f, decls, inst);
                return err(format!("{inst} ({s}): {m}"));
            }
        }
    }
    Ok(())
}

fn check_unary(op: UnaryOp, from: Type, to: Type) -> Option<String> {
    use UnaryOp::*;
    let ok = match op {
        Ineg | Bnot | Clz | Ctz | Popcnt | Bswap | Bitrev => from.is_int() && from == to,
        Sext | Uext => from.is_int() && to.is_int() && to.bits() > from.bits(),
        Trunc => from.is_int() && to.is_int() && to.bits() < from.bits(),
        Fneg | Fabs | Sqrt | Floor | Ceil | FTrunc | Nearest | Round => from.is_float() && from == to,
        SToF | UToF => from.is_int() && to.is_float(),
        FToSSat | FToUSat => from.is_float() && to.is_int(),
        FPromote => from.is_float() && to.is_float() && from.bits() < to.bits(),
        FDemote => from.is_float() && to.is_float() && from.bits() > to.bits(),
        Bitcast => {
            from.bits() == to.bits()
                && (from.is_float() != to.is_float()
                    || (from == Type::V128 && to == Type::I128)
                    || (to == Type::V128 && from == Type::I128))
        }
        NonNull => from.is_int() && from == to,
    };
    (!ok).then(|| format!("{} from {from} to {to} is invalid", op.name()))
}

fn check_vunary(op: UnaryOp, shape: VecShape) -> Option<String> {
    use UnaryOp::*;
    let ok = match op {
        Ineg | Bnot => !shape.is_float(),
        Popcnt => matches!(shape, VecShape::I8x16 | VecShape::I8x32),
        Clz => matches!(shape, VecShape::I8x16 | VecShape::I16x8 | VecShape::I32x4),
        // Bitrev reverses bits within each byte: only meaningful byte-wise.
        Bitrev => shape == VecShape::I8x16,
        Fneg | Fabs | Sqrt | Floor | Ceil | FTrunc | Nearest | Round => shape.is_float(),
        SToF | UToF => shape.is_float(),
        FToSSat | FToUSat => matches!(shape.half(), VecShape::I32x4 | VecShape::I64x2),
        _ => false,
    };
    (!ok).then(|| format!("v{}.{shape} is invalid", op.name()))
}

fn check_vbinary(op: BinaryOp, shape: VecShape) -> Option<String> {
    use BinaryOp::*;
    let ok = if shape.is_float() {
        matches!(op, Fadd | Fsub | Fmul | Fdiv | Fmin | Fmax | Fcopysign)
    } else {
        matches!(op, Iadd | Isub | Imul | Band | Bor | Bxor | Ishl | Ushr | Sshr | Smin | Smax | Umin | Umax)
            || (matches!(op, Sqdmulh | Sqrdmulh) && matches!(shape, VecShape::I16x8 | VecShape::I32x4))
            || (op == Swizzle && matches!(shape, VecShape::I8x16 | VecShape::I8x32))
    };
    (!ok).then(|| format!("v{}.{shape} is invalid", op.name()))
}

/// The results `inst` must have (as the builder makes them), unless it is
/// a call (checked against its signature). Passes rely on these: a decoded
/// `load.i8` whose result claims i64 would make them combine values of
/// different types.
fn result_mismatch(f: &Function, inst: Inst, ptr_ty: Type) -> Option<String> {
    let t = |v: Value| f.value_type(f.resolve(v));
    let expected: &[Type] = match *f.inst(inst) {
        InstData::Call { .. } | InstData::CallIndirect { .. } => return None,
        InstData::Iconst { ty, .. }
        | InstData::Fconst { ty, .. }
        | InstData::Unary { ty, .. }
        | InstData::Load { ty, .. }
        | InstData::AtomicLoad { ty, .. }
        | InstData::AtomicRmw { ty, .. }
        | InstData::AtomicCas { ty, .. } => &[ty],
        InstData::Binary { args, .. } | InstData::Select { args, .. } => &[t(args[0])],
        InstData::VSelect { args } => &[t(args[0])],
        InstData::Overflow { args, .. } => &[t(args[0]), Type::I8],
        InstData::Icmp { .. } | InstData::Fcmp { .. } => &[Type::I8],
        InstData::Vconst { .. } | InstData::Shuffle { .. } => &[Type::V128],
        // An operand of the wrong type is reported by the operand checks.
        InstData::VHalf { arg, .. } => match t(arg) {
            Type::V512 => &[Type::V256],
            _ => &[Type::V128],
        },
        InstData::VConcat { args } => match t(args[0]) {
            Type::V256 => &[Type::V512],
            _ => &[Type::V256],
        },
        InstData::Splat { shape, .. }
        | InstData::InsertLane { shape, .. }
        | InstData::VUnary { shape, .. }
        | InstData::VBinary { shape, .. }
        | InstData::VIcmp { shape, .. }
        | InstData::VFcmp { shape, .. } => match shape.vec_type() {
            Type::V128 => &[Type::V128],
            Type::V256 => &[Type::V256],
            _ => &[Type::V512],
        },
        InstData::ExtractLane { shape, .. } | InstData::VReduce { shape, .. } => &[shape.lane_ty()],
        InstData::VBitmask { shape, .. } => match shape.bitmask_ty() {
            Type::I64 => &[Type::I64],
            _ => &[Type::I32],
        },
        InstData::VariadicStart
        | InstData::StackAddr { .. }
        | InstData::SymbolAddr { .. }
        | InstData::TlsAddr { .. }
        | InstData::LandingPad => &[ptr_ty],
        InstData::Store { .. }
        | InstData::MemOp { .. }
        | InstData::AtomicStore { .. }
        | InstData::Fence { .. }
        | InstData::Lifetime { .. }
        | InstData::Jump { .. }
        | InstData::Brif { .. }
        | InstData::Switch { .. }
        | InstData::Return { .. }
        | InstData::Trap { .. }
        | InstData::Invoke { .. } => &[],
    };
    let n = f.num_results(inst);
    if n != expected.len() {
        return Some(format!("{} has {n} results, expected {}", f.inst(inst).opcode_name(), expected.len()));
    }
    let k = (0..n).find(|&k| f.value_type(f.result(inst, k)) != expected[k])?;
    Some(format!("{} result {k} is {}, expected {}", f.inst(inst).opcode_name(), f.value_type(f.result(inst, k)), expected[k]))
}

fn check_call(f: &Function, sig: &Signature, args: &[Value], inst: Inst) -> Option<String> {
    let fixed = sig.variadic_from.map_or(sig.params.len(), |v| v as usize);
    if args.len() < fixed || (sig.variadic_from.is_none() && args.len() != sig.params.len()) {
        return Some(format!("call passes {} args, signature has {}", args.len(), sig.params.len()));
    }
    for (i, (&a, p)) in args.iter().zip(&sig.params).enumerate().take(fixed) {
        if f.value_type(f.resolve(a)) != p.ty {
            return Some(format!("call arg {i} is {}, expected {}", f.value_type(f.resolve(a)), p.ty));
        }
    }
    if f.num_results(inst) != sig.returns.len() {
        return Some("call result count does not match signature".into());
    }
    for (i, r) in sig.returns.iter().enumerate() {
        if f.value_type(f.result(inst, i)) != r.ty {
            return Some(format!("call result {i} type mismatch"));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_parameters_past_the_u16_index_range_are_rejected() {
        // `ValueDef::Param` numbers a block's parameters with a u16, and
        // `append_block_param`/`retain_block_params` panic past that: a body
        // decoded from disk with more must be rejected before a pass
        // rebuilds the parameter list.
        let mut f = Function::default();
        let b = f.append_block();
        f.layout.push(b);
        fn add(f: &mut Function, b: Block, def_index: u16) {
            let v = f.make_value(Type::I32, ValueDef::Param(b, def_index));
            f.blocks[b.index()].params.push(v);
        }
        // 65536 parameters: the last representable index is u16::MAX.
        for i in 0..=u16::MAX {
            add(&mut f, b, i);
        }
        check_indices(&f, None).unwrap();
        // The 65537th wraps to parameter 0 and used to pass.
        add(&mut f, b, 0);
        assert!(check_indices(&f, None).is_err());
    }

    #[test]
    fn unwind_arguments_must_be_available_before_the_invoking_call() {
        let parse = |body: &str| {
            let src = format!("unwind\ndecl @g() -> i64 import\nfunc @f() export {{\nblock0:\n{body}}}\n");
            let m = crate::parse::parse_module(&src).unwrap_or_else(|e| panic!("{e}\n{src}"));
            m.bodies.into_iter().flatten().next().unwrap()
        };
        let message = |f: &Function| verify_function(f, None).unwrap_err().msg;
        // A value computed before the call is available on both edges.
        let good = parse(
            " v0 = iconst.i64 1\n v1 = call @g()\n invoke block1, unwind block2(v0)\nblock1:\n return\nblock2(v2: i64): cold\n v3 = landingpad\n return\n",
        );
        verify_function(&good, None).unwrap();
        // The call's own result is only there when it returns.
        let bad = parse(
            " v0 = call @g()\n invoke block1, unwind block2(v0)\nblock1:\n return\nblock2(v1: i64): cold\n v2 = landingpad\n return\n",
        );
        assert!(message(&bad).contains("unwind argument"), "{}", message(&bad));
    }

    #[test]
    fn operands_must_name_an_existing_param_or_result() {
        let message = |f: &Function| verify_function(f, None).unwrap_err().msg;
        let base = || {
            let mut f = Function::new("f", Signature::new(&[Type::I32], &[]));
            let entry = f.append_block();
            let p = f.append_block_param(entry, Type::I32);
            let add = f.make_inst(InstData::Binary { op: BinaryOp::Iadd, args: [p, p] }, &[Type::I32]);
            f.append_inst(entry, add);
            let ret = f.make_inst(InstData::Return { args: ValueList::EMPTY }, &[]);
            f.append_inst(entry, ret);
            (f, entry, add)
        };
        verify_function(&base().0, None).unwrap();

        // A value that claims to be a parameter the block does not have.
        let (mut f, entry, add) = base();
        let stray = f.make_value(Type::I32, ValueDef::Param(entry, 1));
        let InstData::Binary { args, .. } = &mut f.insts[add.index()] else { panic!() };
        args[1] = stray;
        assert!(message(&f).contains("is not parameter 1"), "{}", message(&f));

        // A stray value that claims an in-bounds parameter slot owned by another value.
        let (mut f, entry, add) = base();
        let stray = f.make_value(Type::I32, ValueDef::Param(entry, 0));
        let InstData::Binary { args, .. } = &mut f.insts[add.index()] else { panic!() };
        args[1] = stray;
        assert!(message(&f).contains("is not parameter 0"), "{}", message(&f));

        // A value that claims to be a result the instruction does not have.
        let (mut f, entry, add) = base();
        let c = f.make_inst(InstData::Iconst { ty: Type::I32, imm: 1 }, &[Type::I32]);
        f.blocks[entry.index()].insts.insert(0, c);
        let stray = f.make_value(Type::I32, ValueDef::Result(c, 1));
        let InstData::Binary { args, .. } = &mut f.insts[add.index()] else { panic!() };
        args[1] = stray;
        assert!(message(&f).contains("is not result 1"), "{}", message(&f));

        // A stray value that claims an in-bounds result slot owned by another value.
        let (mut f, entry, add) = base();
        let c = f.make_inst(InstData::Iconst { ty: Type::I32, imm: 1 }, &[Type::I32]);
        f.blocks[entry.index()].insts.insert(0, c);
        let stray = f.make_value(Type::I32, ValueDef::Result(c, 0));
        let InstData::Binary { args, .. } = &mut f.insts[add.index()] else { panic!() };
        args[1] = stray;
        assert!(message(&f).contains("is not result 0"), "{}", message(&f));

        // Unused values keep a stale position after a pass removes their
        // parameter: only operands are checked.
        let (mut f, entry, _) = base();
        f.make_value(Type::I32, ValueDef::Param(entry, 7));
        verify_function(&f, None).unwrap();
    }

    #[test]
    fn a_single_block_is_checked_by_position() {
        let parse = |body: &str| {
            let m = crate::parse::parse_module(&format!("func @f(i64) -> i64 export {{\nblock0(x: i64):\n{body}}}\n")).unwrap();
            m.bodies.into_iter().flatten().next().unwrap()
        };
        let body = " a = iadd x, x\n b = imul a, x\n return b\n";
        let good = parse(body);
        verify_function(&good, None).unwrap();
        verify_function(&parse(" trap 1\n"), None).unwrap();
        let entry = good.entry_block().unwrap();
        let insts = good.block_insts(entry).to_vec();
        let message = |f: &Function| verify_function(f, None).unwrap_err().msg;

        // Use before definition, and of its own result.
        let mut f = good.clone();
        f.blocks[entry.index()].insts.swap(0, 1);
        assert!(message(&f).contains("does not dominate"), "{}", message(&f));
        let mut f = good.clone();
        let own = f.first_result(insts[0]);
        let InstData::Binary { args, .. } = &mut f.insts[insts[0].index()] else { panic!() };
        args[1] = own;
        assert!(message(&f).contains("does not dominate"), "{}", message(&f));

        // A result whose instruction is in no block, and a parameter of a
        // block that is not in the layout.
        let mut f = good.clone();
        f.blocks[entry.index()].insts.remove(0);
        assert!(message(&f).contains("does not dominate"), "{}", message(&f));
        let mut f = good.clone();
        let detached = f.append_block();
        let p = f.append_block_param(detached, Type::I64);
        f.layout.retain(|&b| b != detached);
        let InstData::Binary { args, .. } = &mut f.insts[insts[1].index()] else { panic!() };
        args[1] = p;
        assert!(message(&f).contains("does not dominate"), "{}", message(&f));

        // Structure and types are still checked.
        let mut f = good.clone();
        f.blocks[entry.index()].insts.pop();
        assert!(message(&f).contains("terminator placement"), "{}", message(&f));
        let mut f = good.clone();
        let t = *insts.last().unwrap();
        f.insts[t.index()] = InstData::Jump { dest: BlockCall { block: entry, args: ValueList::EMPTY } };
        assert!(message(&f).contains("entry block has predecessors"), "{}", message(&f));
        let mut f = good;
        f.insts[t.index()] = InstData::Return { args: ValueList::EMPTY };
        assert!(verify_function(&f, None).is_err());
    }

    #[test]
    fn an_alias_must_keep_the_type_of_its_target() {
        // `replace_uses` is the only way a pass makes an alias, and it
        // asserts that the two types are equal: an alias renames a value.
        // Codegen reads an operand's own type without resolving it (the
        // width of a store is `value_type(value)`), so a body decoded from
        // disk that gives an alias another type would write the wrong
        // number of bytes.
        let mut f = Function::new("f", Signature::new(&[Type::I64], &[]));
        let b = f.append_block();
        let p = f.append_block_param(b, Type::I64);
        let c = f.make_inst(InstData::Iconst { ty: Type::I8, imm: 0 }, &[Type::I8]);
        f.append_inst(b, c);
        // The builder would have given this the type of the renamed value.
        let a = f.make_value(Type::I64, ValueDef::Alias(f.first_result(c)));
        let st = f.make_inst(InstData::Store { flags: MemFlags::trusted(), value: a, addr: p, offset: 0 }, &[]);
        f.append_inst(b, st);
        let ret = f.make_inst(InstData::Return { args: ValueList::EMPTY }, &[]);
        f.append_inst(b, ret);
        // Only the address of a store is type-checked.
        let err = verify_function(&f, None).unwrap_err();
        assert!(err.msg.contains("alias of"), "{}", err.msg);
    }
}
