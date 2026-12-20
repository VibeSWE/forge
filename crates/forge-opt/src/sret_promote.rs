//! Return small `sret` results in registers on `wasm32` (multi-value).
//!
//! rustc returns anything larger than a scalar pair (`Option<(usize,
//! usize)>`, `Result<(u32, u32), E>`, ...) through a hidden `sret` pointer
//! to a slot of the caller. On `wasm32` that slot lives on the shadow
//! stack: every caller pays a `$sp` prologue and epilogue for it, the
//! callee stores the fields and the caller loads them back.
//!
//! A local function the module does not take the address of has all its
//! calls here, so its convention is free. When its `sret` pointer is only
//! the address of stores and loads at constant offsets (overlapping
//! accesses grouped into at most [`MAX_FIELDS`] scalar fields,
//! [`MAX_BYTES`] in all), it is rewritten to return those fields as multiple results:
//!
//! * the callee writes and reads a private slot instead of the `sret`
//!   memory and returns the fields' contents at each `return` (SROA then
//!   turns the slot into SSA values);
//! * each call stores the results where the `sret` pointer pointed: a
//!   stack slot of the caller (which SROA then removes with its frame) or
//!   the caller's own `sret` pointer, passed through.
//!
//! Bytes of the result a path of the callee leaves unwritten (the payload
//! of the other variant) are not part of the value Rust returns there:
//! storing whatever the private slot held is as good as keeping them.
//! `forge-wasm` returns several results on the operand stack for local
//! functions (`abi::multivalue_returns`).
use forge_ir::analysis::{Cfg, DomTree};
use forge_ir::*;
use smallvec::SmallVec;

/// Most fields a promoted result may have.
pub const MAX_FIELDS: usize = 4;
/// Most bytes the fields may cover.
pub const MAX_BYTES: u32 = 16;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Field {
    off: i32,
    ty: Type,
    flags: MemFlags,
}

struct Plan {
    fields: SmallVec<[Field; MAX_FIELDS]>,
    /// Bytes from offset 0 to the end of the last field.
    extent: u32,
    align: u32,
}

fn scalar(ty: Type) -> bool {
    matches!(ty, Type::I8 | Type::I16 | Type::I32 | Type::I64 | Type::F32 | Type::F64)
}

/// An access through the `sret` pointer: offset, type, flags, is a store,
/// instruction.
type Access = (u32, Type, MemFlags, bool, Inst);
/// Overlapping accesses: first byte, end, the accesses.
type Group = (u32, u32, SmallVec<[Access; 4]>);

/// The fields the `sret` parameter `p` of `f` is accessed as, if every use
/// of it is the address of a plain load or store at a constant offset, and
/// every load reads only bytes a store wrote before it.
///
/// Accesses that overlap form one field (the variants of an enum: an `i8`
/// tag and an `i32` at offset 0, an `i64` and an `f64` payload): of their
/// type when they all agree, else an integer as wide as the bytes they
/// cover (1, 2, 4 or 8 of them; any other width is rejected rather than
/// rounded up), which SROA reads and writes with bitcasts, shifts and
/// masks.
fn plan_callee(f: &Function, p: Value) -> Result<Plan, &'static str> {
    let mut accesses: SmallVec<[Access; 16]> = SmallVec::new();
    let mut dom: Option<(DomTree, Vec<(Block, u32)>)> = None;
    for (_, i) in f.layout_insts() {
        let mut uses_p = false;
        f.for_each_arg(i, |v| uses_p |= f.resolve(v) == p);
        if !uses_p {
            continue;
        }
        let (offset, ty, flags, store) = match *f.inst(i) {
            InstData::Store { flags, value, addr, offset } => {
                if f.resolve(value) == p || f.resolve(addr) != p {
                    return Err("stored");
                }
                (offset, f.value_type(value), flags, true)
            }
            InstData::Load { ty, flags, addr, offset } => {
                debug_assert_eq!(f.resolve(addr), p);
                (offset, ty, flags, false)
            }
            InstData::Call { .. } => return Err("passed to a call"),
            InstData::MemOp { .. } => return Err("memory operation"),
            _ => return Err("other use"),
        };
        if flags.contains(MemFlags::VOLATILE) {
            return Err("volatile");
        }
        if !scalar(ty) || !(0..=64).contains(&offset) {
            return Err("vector or far field");
        }
        accesses.push((offset as u32, ty, flags, store, i));
    }
    accesses.sort_by_key(|a| (a.0, std::cmp::Reverse(a.1.bytes())));
    // Group overlapping accesses.
    let mut groups: SmallVec<[Group; MAX_FIELDS]> = SmallVec::new();
    for &a in &accesses {
        let end = a.0 + a.1.bytes();
        match groups.last_mut() {
            Some(g) if a.0 < g.1 => {
                g.1 = g.1.max(end);
                g.2.push(a);
            }
            _ => {
                if groups.len() == MAX_FIELDS {
                    return Err("too many fields");
                }
                groups.push((a.0, end, SmallVec::from_slice(&[a])));
            }
        }
    }
    let mut fields: SmallVec<[Field; MAX_FIELDS]> = SmallVec::new();
    for k in 0..groups.len() {
        let (start, end, ref acc) = groups[k];
        if !acc.iter().any(|a| a.3) {
            // Only loads: bytes the callee never writes.
            return Err("load of no field");
        }
        let first = acc[0].1;
        let uniform = acc.iter().all(|a| a.0 == start && a.1.bytes() == end - start);
        let ty = if uniform && acc.iter().all(|a| a.1 == first) {
            first
        } else {
            // Exactly the bytes the group covers: rounding up to a power
            // of two would have every call store bytes no path of the
            // callee writes (an interior hole), clobbering what the
            // caller keeps there (`ArgPurpose::StructReturn`).
            let size = end - start;
            if !size.is_power_of_two() {
                return Err("overlapping fields of no integer width");
            }
            let next = groups.get(k + 1).map_or(u32::MAX, |g| g.0);
            if size > 8 || start + size > next {
                return Err("overlapping fields");
            }
            Type::int(size * 8).ok_or("overlapping fields")?
        };
        // A load may only read bytes a store wrote before it: the private
        // slot starts empty while the caller's `sret` memory may not be.
        if acc.iter().any(|a| !a.3) {
            let (dt, at) = dom.get_or_insert_with(|| {
                let dt = DomTree::compute(f, &Cfg::compute(f));
                let mut at = vec![(Block::INVALID, 0u32); f.insts.len()];
                for &b in &f.layout {
                    for (k, &i) in f.blocks[b.index()].insts.iter().enumerate() {
                        at[i.index()] = (b, k as u32);
                    }
                }
                (dt, at)
            });
            for l in acc.iter().filter(|a| !a.3) {
                let (lb, lp) = at[l.4.index()];
                for byte in l.0..l.0 + l.1.bytes() {
                    let covered = acc.iter().filter(|s| s.3).any(|s| {
                        let (sb, sp) = at[s.4.index()];
                        s.0 <= byte
                            && byte < s.0 + s.1.bytes()
                            && if sb == lb { sp < lp } else { dt.dominates(sb, lb) }
                    });
                    if !covered {
                        return Err("load before store");
                    }
                }
            }
        }
        // What the caller's stores may assume: what every store promised
        // for an access of exactly this field.
        let mut flags = MemFlags(u8::MAX);
        for a in acc.iter().filter(|a| a.3) {
            flags = MemFlags(flags.0 & a.2.0);
            if a.0 != start || a.1.bytes() != ty.bytes() {
                flags = flags.without(MemFlags::ALIGNED).without(MemFlags::ALIGN16);
            }
        }
        let flags = flags.without(MemFlags::READONLY).without(MemFlags::SCOPED).without(MemFlags::BOOL);
        fields.push(Field { off: start as i32, ty, flags });
    }
    let extent = fields.last().map_or(0, |x| x.off as u32 + x.ty.bytes());
    // A field widened past the last byte the callee touches could reach
    // past the result, into whatever the caller keeps after it.
    if groups.last().is_some_and(|g| g.1 < extent) {
        return Err("widened past the end");
    }
    let align = fields.iter().map(|x| x.ty.bytes()).max().unwrap_or(1);
    let covered: u32 = fields.iter().map(|x| x.ty.bytes()).sum();
    if covered > MAX_BYTES {
        return Err("too many bytes");
    }
    Ok(Plan { fields, extent, align })
}

/// Where a call passes the `sret` pointer: a stack slot of the caller big
/// enough for the fields, or the caller's own `sret` parameter.
fn dest_ok(f: &Function, ptr: Value, extent: u32) -> bool {
    let ptr = f.resolve(ptr);
    match f.value_def(ptr) {
        ValueDef::Result(i, _) => match *f.inst(i) {
            InstData::StackAddr { slot, offset } => {
                offset >= 0 && (offset as u64 + extent as u64) <= f.slots[slot.index()].size as u64
            }
            _ => false,
        },
        ValueDef::Param(b, n) => {
            Some(b) == f.entry_block()
                && f.sig.params.get(n as usize).is_some_and(|a| a.purpose == ArgPurpose::StructReturn)
        }
        ValueDef::Alias(_) => false,
    }
}

fn is_stack_addr(f: &Function, ptr: Value) -> Option<(StackSlot, i32)> {
    match *f.value_inst_data(f.resolve(ptr))? {
        InstData::StackAddr { slot, offset } => Some((slot, offset)),
        _ => None,
    }
}

/// By slot of `f`: whether it is only ever the address of plain loads and
/// stores at constant offsets, or the destination of calls of promoted
/// callees, so that SROA can take it apart once those calls return their
/// fields.
fn scalarizable_slots(f: &Function, plans: &[Option<Plan>]) -> Vec<bool> {
    let mut ok = vec![true; f.slots.len()];
    let mut slot_of: rustc_hash::FxHashMap<Value, StackSlot> = rustc_hash::FxHashMap::default();
    for (_, i) in f.layout_insts() {
        if let InstData::StackAddr { slot, .. } = *f.inst(i) {
            slot_of.insert(f.first_result(i), slot);
        }
    }
    if slot_of.is_empty() {
        return ok;
    }
    let escape = |v: Value, ok: &mut Vec<bool>| {
        if let Some(&s) = slot_of.get(&f.resolve(v)) {
            ok[s.index()] = false;
        }
    };
    for (_, i) in f.layout_insts() {
        match *f.inst(i) {
            InstData::Load { flags, .. } if !flags.contains(MemFlags::VOLATILE) => {}
            InstData::Store { flags, value, .. } if !flags.contains(MemFlags::VOLATILE) => escape(value, &mut ok),
            InstData::Call { callee, args } if plans[callee.index()].is_some() => {
                for &v in &f.list(args)[1..] {
                    escape(v, &mut ok);
                }
            }
            _ => f.for_each_arg(i, |v| escape(v, &mut ok)),
        }
    }
    ok
}

/// Rewrites the functions of `m` whose `sret` result fits in registers.
/// Returns the functions changed (callees and their callers), for the
/// caller to clean up.
pub fn run(m: &mut Module) -> Vec<FuncId> {
    run_with(m, std::env::var("FORGE_SRET_RULE").is_ok_and(|r| r == "all"))
}

/// [`run`]; `strict`: promote only callees all of whose calls gain (see
/// the profit test below), else those most of whose calls do.
fn run_with(m: &mut Module, strict: bool) -> Vec<FuncId> {
    if !m.decls.ptr_32 || std::env::var_os("FORGE_NO_SRET_PROMOTE").is_some() {
        return Vec::new();
    }
    let nf = m.decls.funcs.len();
    let personality = m.decls.personality;
    // Candidates: local, defined, first parameter `sret`, nothing returned.
    let mut plans: Vec<Option<Plan>> = (0..nf).map(|_| None).collect();
    let mut any = false;
    for i in 0..nf {
        let d = &m.decls.funcs[i];
        let Some(f) = m.bodies.get(i).and_then(|b| b.as_ref()) else { continue };
        if d.linkage != Linkage::Local
            || d.wasm_import.is_some()
            || d.sig.variadic_from.is_some()
            || !d.sig.returns.is_empty()
            || d.noreturn
            || personality == Some(FuncId::new(i))
            || d.sig.params.first().is_none_or(|a| a.purpose != ArgPurpose::StructReturn)
            || f.sig != d.sig
        {
            continue;
        }
        let Some(entry) = f.entry_block() else { continue };
        let Some(&p) = f.block_params(entry).first() else { continue };
        // The parameter must not travel to another block.
        let mut passed = false;
        for (_, i) in f.layout_insts() {
            f.for_each_dest(i, |bc| passed |= f.list(bc.args).iter().any(|&v| f.resolve(v) == p));
        }
        if passed {
            continue;
        }
        match plan_callee(f, p) {
            Ok(plan) => {
                plans[i] = Some(plan);
                any = true;
            }
            Err(why) => {
                if std::env::var_os("FORGE_PRINT_SRET").is_some() {
                    eprintln!("sret_promote: keeps {} ({why})", f.name);
                }
            }
        }
    }
    if !any {
        return Vec::new();
    }
    // Every reference must be a direct, non-invoking call with a suitable
    // destination: no address taken, in code or in data.
    for d in &m.decls.datas {
        for r in &d.relocs {
            if let Symbol::Func(g) = r.target {
                plans[g.index()] = None;
            }
        }
    }
    for f in m.bodies.iter().flatten() {
        for &b in &f.layout {
            let insts = f.block_insts(b);
            let invoking = insts.last().is_some_and(|&t| matches!(f.inst(t), InstData::Invoke { .. }));
            for (k, &i) in insts.iter().enumerate() {
                match *f.inst(i) {
                    InstData::SymbolAddr { sym: Symbol::Func(g), .. } => plans[g.index()] = None,
                    InstData::Call { callee, args } => {
                        let Some(extent) = plans[callee.index()].as_ref().map(|p| p.extent) else { continue };
                        let args = f.list(args);
                        let bad = (invoking && k + 2 == insts.len())
                            || args.is_empty()
                            || !dest_ok(f, args[0], extent)
                            || args[1..].iter().any(|&v| f.resolve(v) == f.resolve(args[0]));
                        if bad {
                            if std::env::var_os("FORGE_PRINT_SRET").is_some() {
                                eprintln!("sret_promote: keeps {} (a call in {})", m.decls.funcs[callee.index()].name, f.name);
                            }
                            plans[callee.index()] = None;
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    // Profit: a call whose destination slot SROA removes afterwards loses
    // its stores and loads (and the slot); any other call only moves the
    // callee's stores to the caller, behind the results (a `local.set` and
    // `local.get` more per field on wasm32). Keep the callees most of whose
    // calls gain (`FORGE_SRET_RULE=all`: all of them), until no slot
    // changes its verdict. On the Shopify Function benchmark, "most" makes
    // every profile 0.3-0.7 KB smaller; "all" only 0-0.5 KB, but never
    // costs fuel or gzip bytes.
    loop {
        let mut good = vec![0u32; nf];
        let mut bad = vec![0u32; nf];
        for f in m.bodies.iter().flatten() {
            let scalar_slots = scalarizable_slots(f, &plans);
            for (_, i) in f.layout_insts() {
                let InstData::Call { callee, args } = *f.inst(i) else { continue };
                if plans[callee.index()].is_none() {
                    continue;
                }
                let dest = f.list(args)[0];
                if is_stack_addr(f, dest).is_some_and(|(slot, _)| scalar_slots[slot.index()]) {
                    good[callee.index()] += 1;
                } else {
                    bad[callee.index()] += 1;
                }
            }
        }
        let mut changed = false;
        for i in 0..nf {
            let keep = good[i] > 0 && if strict { bad[i] == 0 } else { bad[i] <= good[i] };
            if plans[i].is_some() && !keep {
                if std::env::var_os("FORGE_PRINT_SRET").is_some() {
                    eprintln!("sret_promote: keeps {} ({} calls gain, {} do not)", m.decls.funcs[i].name, good[i], bad[i]);
                }
                plans[i] = None;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let print = std::env::var_os("FORGE_PRINT_SRET").is_some();
    let mut touched = vec![false; nf];
    for (i, plan) in plans.iter().enumerate() {
        let Some(plan) = plan else { continue };
        let f = m.bodies[i].as_mut().unwrap();
        if print {
            eprintln!("sret_promote: {} -> {:?}", f.name, plan.fields.iter().map(|x| (x.off, x.ty)).collect::<Vec<_>>());
        }
        rewrite_callee(f, plan);
        m.decls.funcs[i].sig = f.sig.clone();
        touched[i] = true;
    }
    for (ci, body) in m.bodies.iter_mut().enumerate() {
        let Some(f) = body else { continue };
        if rewrite_calls(f, &plans) {
            touched[ci] = true;
        }
    }
    (0..nf).filter(|&i| touched[i]).map(FuncId::new).collect()
}

fn rewrite_callee(f: &mut Function, plan: &Plan) {
    if f.has_aliases() {
        f.resolve_all_aliases();
    }
    let entry = f.entry_block().unwrap();
    let p = f.block_params(entry)[0];
    let slot = f.create_stack_slot(plan.extent.max(1), plan.align);
    let addr = f.make_inst(InstData::StackAddr { slot, offset: 0 }, &[f.ptr_ty()]);
    f.blocks[entry.index()].insts.insert(0, addr);
    let a = f.first_result(addr);
    let layout = f.layout.clone();
    for &b in &layout {
        for k in 0..f.blocks[b.index()].insts.len() {
            let i = f.blocks[b.index()].insts[k];
            if i == addr {
                continue;
            }
            f.map_args(i, |v| if v == p { a } else { v });
            let ty = match *f.inst(i) {
                InstData::Store { value, .. } => Some(f.value_type(value)),
                InstData::Load { ty, .. } => Some(ty),
                _ => None,
            };
            if let (Some(ty), InstData::Store { flags, offset, .. } | InstData::Load { flags, offset, .. }) = (ty, f.inst_mut(i)) {
                // The slot is aligned for every field: an access at a
                // multiple of its size is aligned.
                let aligned = (*offset as u32).is_multiple_of(ty.bytes());
                let base = flags.without(MemFlags::READONLY).without(MemFlags::SCOPED).without(MemFlags::ALIGNED).without(MemFlags::ALIGN16);
                let base = base.with(MemFlags::NOTRAP).with(MemFlags::STACK);
                *flags = if aligned { base.with(MemFlags::ALIGNED) } else { base };
            }
        }
    }
    let mut keep = vec![true; f.block_params(entry).len()];
    keep[0] = false;
    f.retain_block_params(entry, &keep);
    // Per-parameter facts move down by one.
    f.ro_args.retain(|&(n, _)| n != 0);
    f.ro_args.iter_mut().for_each(|(n, _)| *n -= 1);
    f.noalias_args.retain(|&n| n != 0);
    f.noalias_args.iter_mut().for_each(|n| *n -= 1);
    f.deref_args.retain(|&(n, _)| n != 0);
    f.deref_args.iter_mut().for_each(|(n, _)| *n -= 1);
    f.ro_slices.retain(|&(p, l, _)| p != 0 && l != 0);
    f.ro_slices.iter_mut().for_each(|(p, l, _)| {
        *p -= 1;
        *l -= 1;
    });
    // Every return hands back what the fields hold.
    for &b in &layout {
        let Some(t) = f.terminator(b) else { continue };
        if !matches!(f.inst(t), InstData::Return { .. }) {
            continue;
        }
        let mut vals: SmallVec<[Value; MAX_FIELDS]> = SmallVec::new();
        let mut loads: SmallVec<[Inst; MAX_FIELDS]> = SmallVec::new();
        for x in &plan.fields {
            let mut flags = MemFlags::NOTRAP.with(MemFlags::STACK);
            if (x.off as u32).is_multiple_of(x.ty.bytes()) {
                flags = flags.with(MemFlags::ALIGNED);
            }
            let l = f.make_inst(InstData::Load { ty: x.ty, flags, addr: a, offset: x.off }, &[x.ty]);
            f.copy_loc(t, l);
            vals.push(f.first_result(l));
            loads.push(l);
        }
        let args = f.make_list(&vals);
        *f.inst_mut(t) = InstData::Return { args };
        let insts = &mut f.blocks[b.index()].insts;
        let at = insts.len() - 1;
        insts.splice(at..at, loads);
    }
    f.sig.params.remove(0);
    // Narrow fields come back zero-extended, as rustc's own `u8`/`bool`
    // results do: the return extends what is not already (a load, a
    // compare), and the callers' tests of a tag skip their masks.
    f.sig.returns = plan
        .fields
        .iter()
        .map(|x| match x.ty {
            Type::I8 | Type::I16 => AbiParam::ext(x.ty, ArgExt::Zext),
            ty => AbiParam::new(ty),
        })
        .collect();
}

fn rewrite_calls(f: &mut Function, plans: &[Option<Plan>]) -> bool {
    let mut changed = false;
    let layout = f.layout.clone();
    for &b in &layout {
        let mut k = 0;
        while k < f.blocks[b.index()].insts.len() {
            let i = f.blocks[b.index()].insts[k];
            let InstData::Call { callee, args } = *f.inst(i) else {
                k += 1;
                continue;
            };
            let Some(plan) = &plans[callee.index()] else {
                k += 1;
                continue;
            };
            let all: SmallVec<[Value; 8]> = f.list(args).iter().copied().collect();
            let dest = f.resolve(all[0]);
            let new_args = f.make_list(&all[1..]);
            let tys: SmallVec<[Type; MAX_FIELDS]> = plan.fields.iter().map(|x| x.ty).collect();
            let call = f.make_inst(InstData::Call { callee, args: new_args }, &tys);
            f.copy_loc(i, call);
            let on_stack = is_stack_addr(f, dest);
            let mut seq: SmallVec<[Inst; 8]> = SmallVec::new();
            seq.push(call);
            for (n, x) in plan.fields.iter().enumerate() {
                let v = f.result(call, n);
                let mut flags = x.flags.without(MemFlags::STACK);
                if let Some((slot, base)) = on_stack {
                    flags = flags.with(MemFlags::NOTRAP).with(MemFlags::STACK);
                    let align = f.slots[slot.index()].align;
                    let size = x.ty.bytes();
                    let at = (base as i64 + x.off as i64) as u64;
                    flags = flags.without(MemFlags::ALIGN16);
                    flags = if align >= size && at.is_multiple_of(size as u64) { flags.with(MemFlags::ALIGNED) } else { flags.without(MemFlags::ALIGNED) };
                }
                let st = f.make_inst(InstData::Store { flags, value: v, addr: dest, offset: x.off }, &[]);
                f.copy_loc(i, st);
                seq.push(st);
            }
            let n = seq.len();
            f.blocks[b.index()].insts.splice(k..k + 1, seq);
            k += n;
            changed = true;
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Val, check_refines, run_outcome};
    use forge_ir::parse::parse_module;
    use forge_ir::print::function_to_string;
    use forge_ir::verify::verify_module;

    /// `Result<(u32, u32), u8>`: tag at 0, error byte at 1, the pair at 4/8.
    const PARSE: &str = r#"
ptr32
func @parse(i32 sret, i32) local noinline {
block0(v0: i32, v1: i32):
  v2 = iconst.i32 10
  v3 = icmp ult v1, v2
  brif v3, block1, block2
block1:
  v4 = iconst.i8 1
  store notrap aligned v4, v0
  v5 = trunc.i8 v1
  store notrap v5, v0+1
  return
block2:
  v6 = iconst.i8 0
  store notrap aligned v6, v0
  v7 = iconst.i32 3
  v8 = imul v1, v7
  store notrap aligned v8, v0+4
  v9 = iadd v1, v7
  store notrap aligned v9, v0+8
  return
}
"#;

    const MAIN: &str = r#"
func @main(i32) -> i32 export {
  ss0 = slot 12 align 4
block0(v0: i32):
  v1 = stack_addr ss0
  call @parse(v1, v0)
  v2 = load.i8 notrap stack v1
  brif v2, block1, block2
block1:
  v3 = load.i8 notrap stack v1+1
  v4 = uext.i32 v3
  return v4
block2:
  v5 = load.i32 notrap stack v1+4
  v6 = load.i32 notrap stack v1+8
  v7 = iadd v5, v6
  return v7
}
"#;

    fn parse(src: &str) -> Module {
        let m = parse_module(src).unwrap_or_else(|e| panic!("parse: {e}\n{src}"));
        verify_module(&m).unwrap_or_else(|e| panic!("input does not verify: {e}"));
        m
    }

    fn text(m: &Module, name: &str) -> String {
        function_to_string(m.body(m.decls.func_by_name(name).unwrap()).unwrap(), Some(&m.decls))
    }

    /// Promotes, cleans up like the pipeline does, and checks `main`
    /// against the original on `inputs`.
    fn promote(src: &str, inputs: &[i32]) -> (Module, Vec<FuncId>) {
        promote_with(src, inputs, true)
    }

    fn promote_with(src: &str, inputs: &[i32], strict: bool) -> (Module, Vec<FuncId>) {
        let orig = parse(src);
        let mut m = orig.clone();
        let touched = run_with(&mut m, strict);
        for &id in &touched {
            let f = m.bodies[id.index()].as_mut().unwrap();
            crate::run_passes(crate::SRET_CLEANUP, f, &crate::PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None });
        }
        verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{m}"));
        let id = orig.decls.func_by_name("main").unwrap();
        for &x in inputs {
            let a = run_outcome(&orig, id, &[Val::i32(x)], 100_000);
            let b = run_outcome(&m, id, &[Val::i32(x)], 100_000);
            check_refines(&a, &b).unwrap_or_else(|e| panic!("main({x}): {e}\n{m}"));
        }
        (m, touched)
    }

    #[test]
    fn overlapping_fields_are_not_widened_over_a_hole() {
        // An `i16` at 0 and at 1 cover three bytes, an `i32` follows at 4:
        // an `i32` field at 0 would have every call store byte 3, an
        // interior hole no path of the callee writes.
        let plan = |b: u32| {
            let src = format!(
                "ptr32\nfunc @f(i32 sret, i32) local noinline {{\nblock0(v0: i32, v1: i32):\n  v2 = trunc.i16 v1\n  store notrap v1, v0+4\n  brif v1, block1, block2\nblock1:\n  store notrap v2, v0\n  return\nblock2:\n  store notrap v2, v0+{b}\n  return\n}}\n"
            );
            let m = parse(&src);
            let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
            plan_callee(f, f.block_params(f.entry_block().unwrap())[0]).map(|p| p.fields.iter().map(|x| (x.off, x.ty)).collect::<Vec<_>>())
        };
        assert!(plan(1).is_err());
        // Two bytes apart they do not overlap: two `i16` fields.
        assert_eq!(plan(2).unwrap(), vec![(0, Type::I16), (2, Type::I16), (4, Type::I32)]);
    }

    #[test]
    fn result_pair_is_returned_in_registers() {
        let (m, touched) = promote(&format!("{PARSE}{MAIN}"), &[0, 3, 9, 10, 11, 1000]);
        assert_eq!(touched.len(), 2);
        let callee = text(&m, "parse");
        assert!(callee.starts_with("func @parse(i32) -> i8 zext, i8 zext, i32, i32"), "{callee}");
        // The private slot became SSA values: no memory left in either.
        assert!(!callee.contains("slot") && !callee.contains("store") && !callee.contains("load"), "{callee}");
        let caller = text(&m, "main");
        assert!(caller.contains("call @parse(v0)"), "{caller}");
        assert!(!caller.contains("slot") && !caller.contains("store") && !caller.contains("load"), "{caller}");
        let decl = &m.decls.funcs[m.decls.func_by_name("parse").unwrap().index()];
        assert_eq!(decl.sig, m.body(m.decls.func_by_name("parse").unwrap()).unwrap().sig);
    }

    #[test]
    fn ptr32_sret_comparison_is_not_vacuous() {
        // `main` passes its 32-bit stack address as the callee's `i32 sret`
        // parameter. Before promotion it must run to completion: if the
        // original trapped as UB, `check_refines` would accept any optimized
        // outcome and the comparison in `promote` would prove nothing.
        let orig = parse(&format!("{PARSE}{MAIN}"));
        let id = orig.decls.func_by_name("main").unwrap();
        for x in [0, 3, 9, 10, 11, 1000] {
            let o = run_outcome(&orig, id, &[Val::i32(x)], 100_000);
            assert!(o.result.is_ok(), "main({x}) traps before promotion: {:?}", o.result);
        }
        promote(&format!("{PARSE}{MAIN}"), &[0, 3, 9, 10, 11, 1000]);
    }

    #[test]
    fn pass_through_sret_is_stored_through() {
        let src = format!(
            "{PARSE}{}",
            r#"
func @wrap(i32 sret, i32) export {
block0(v0: i32, v1: i32):
  v2 = iconst.i32 1
  v3 = iadd v1, v2
  call @parse(v0, v3)
  return
}
func @main(i32) -> i32 export {
  ss0 = slot 12 align 4
  ss1 = slot 12 align 4
block0(v0: i32):
  v1 = stack_addr ss0
  call @wrap(v1, v0)
  v2 = load.i8 notrap stack v1
  v10 = stack_addr ss1
  call @parse(v10, v0)
  v11 = load.i32 notrap stack v10+4
  brif v2, block1, block2
block1:
  v3 = load.i8 notrap stack v1+1
  v4 = uext.i32 v3
  v12 = iadd v4, v11
  return v12
block2:
  v5 = load.i32 notrap stack v1+4
  v6 = load.i32 notrap stack v1+8
  v7 = iadd v5, v6
  return v7
}
"#
        );
        // One call gains (`main`'s ss1), one passes `wrap`'s sret through:
        // only the majority rule promotes.
        let (_, touched) = promote(&src, &[0, 9, 10]);
        assert!(touched.is_empty());
        let (m, _) = promote_with(&src, &[0, 8, 9, 10, 77], false);
        let wrap = text(&m, "wrap");
        assert!(wrap.contains("call @parse(v"), "{wrap}");
        assert!(wrap.contains("store"), "{wrap}");
        // `wrap` is exported: it keeps its sret.
        assert!(wrap.starts_with("func @wrap(i32 sret, i32)"), "{wrap}");
    }

    #[test]
    fn callees_whose_calls_keep_their_slots_are_kept() {
        // The destination slot is also handed to another function: the
        // stores would only move to `main`.
        let src = format!(
            "{PARSE}{}",
            r#"
decl @look(i32) import
func @main(i32) -> i32 export {
  ss0 = slot 12 align 4
block0(v0: i32):
  v1 = stack_addr ss0
  call @parse(v1, v0)
  call @look(v1)
  v2 = load.i32 notrap stack v1+4
  return v2
}
"#
        );
        let mut m = parse(&src);
        assert!(run(&mut m).is_empty());
    }

    #[test]
    fn address_taken_or_escaping_callees_are_kept() {
        // The address of `parse` is taken.
        let taken = format!(
            "{PARSE}{}",
            r#"
func @main(i32) -> i32 export {
  ss0 = slot 12 align 4
block0(v0: i32):
  v1 = stack_addr ss0
  call @parse(v1, v0)
  v2 = symbol_addr @parse
  v3 = load.i32 notrap stack v1+4
  v4 = iadd v3, v2
  return v4
}
"#
        );
        let (_, touched) = promote(&taken, &[11]);
        assert!(touched.is_empty());
        // The sret pointer escapes into a call.
        let escapes = r#"
ptr32
decl @sink(i32) import
func @put(i32 sret, i32) local noinline {
block0(v0: i32, v1: i32):
  store notrap aligned v1, v0
  call @sink(v0)
  return
}
func @main(i32) -> i32 export {
  ss0 = slot 4 align 4
block0(v0: i32):
  v1 = stack_addr ss0
  call @put(v1, v0)
  v2 = load.i32 notrap stack v1
  return v2
}
"#;
        let mut m = parse(escapes);
        assert!(run(&mut m).is_empty());
        // The destination is not a stack slot of the caller.
        let heap = format!(
            "{PARSE}{}",
            r#"
func @main(i32) -> i32 export {
block0(v0: i32):
  call @parse(v0, v0)
  return v0
}
"#
        );
        let mut m = parse(&heap);
        assert!(run(&mut m).is_empty());
    }

    #[test]
    fn variants_share_a_field() {
        // `Result<f64, (u8, u8)>`-like: tag and error bytes overlap an
        // `i32` written on the other path; `i64` and `f64` share offset 8.
        let src = r#"
ptr32
func @pick(i32 sret, i32) local noinline {
block0(v0: i32, v1: i32):
  v2 = iconst.i32 100
  v3 = icmp ult v1, v2
  brif v3, block1, block2
block1:
  v4 = iconst.i8 1
  store notrap v4, v0
  v5 = trunc.i8 v1
  store notrap v5, v0+1
  v6 = uext.i64 v1
  store notrap aligned v6, v0+8
  return
block2:
  v7 = iconst.i32 512
  store notrap aligned v7, v0
  v8 = utof.f64 v1
  store notrap aligned v8, v0+8
  return
}
func @main(i32) -> i32 export {
  ss0 = slot 16 align 8
block0(v0: i32):
  v1 = stack_addr ss0
  call @pick(v1, v0)
  v2 = load.i8 notrap stack v1
  brif v2, block1, block2
block1:
  v3 = load.i8 notrap stack v1+1
  v4 = uext.i32 v3
  v5 = load.i64 notrap stack v1+8
  v6 = trunc.i32 v5
  v7 = iadd v4, v6
  return v7
block2:
  v8 = load.i16 notrap stack v1
  v9 = uext.i32 v8
  v10 = load.f64 notrap stack v1+8
  v11 = ftou_sat.i32 v10
  v12 = iadd v9, v11
  return v12
}
"#;
        let (m, touched) = promote(src, &[0, 7, 99, 100, 255, 256, 70000]);
        assert_eq!(touched.len(), 2);
        let callee = text(&m, "pick");
        assert!(callee.starts_with("func @pick(i32) -> i32, i64"), "{callee}");
        let caller = text(&m, "main");
        assert!(!caller.contains("slot"), "{caller}");
    }

    #[test]
    fn overlapping_or_large_fields_are_kept() {
        // Overlaps wider than 8 bytes are no integer field.
        let overlap = r#"
ptr32
func @put(i32 sret, i64) local noinline {
block0(v0: i32, v1: i64):
  store notrap aligned v1, v0
  store notrap v1, v0+4
  return
}
func @main(i32) -> i32 export {
  ss0 = slot 12 align 8
block0(v0: i32):
  v1 = stack_addr ss0
  v3 = uext.i64 v0
  call @put(v1, v3)
  v2 = load.i32 notrap stack v1
  return v2
}
"#;
        let mut m = parse(overlap);
        assert!(run(&mut m).is_empty());
        let big = r#"
ptr32
func @put(i32 sret, i64) local noinline {
block0(v0: i32, v1: i64):
  store notrap aligned v1, v0
  store notrap aligned v1, v0+8
  store notrap aligned v1, v0+16
  return
}
func @main(i32) -> i32 export {
  ss0 = slot 24 align 8
block0(v0: i32):
  v1 = stack_addr ss0
  v2 = uext.i64 v0
  call @put(v1, v2)
  v3 = load.i32 notrap stack v1
  return v3
}
"#;
        let mut m = parse(big);
        assert!(run(&mut m).is_empty());
    }

    #[test]
    fn only_on_wasm32() {
        let src = format!("{PARSE}{MAIN}").replacen("ptr32\n", "", 1).replace("i32 sret", "i64 sret");
        // A 64-bit module keeps its convention (the IR is otherwise the same).
        if let Ok(mut m) = parse_module(&src) {
            assert!(run(&mut m).is_empty());
        }
    }

    #[test]
    fn loads_of_unwritten_sret_bytes_keep_the_callee() {
        // The callee reads the caller's bytes before writing them: the private
        // slot starts empty, so promotion would change the loaded value.
        let read_first = r#"
ptr32
func @read_then_write(i32 sret, i32) local noinline {
block0(v0: i32, v1: i32):
  v2 = load.i32 notrap v0
  v3 = iadd v2, v1
  store notrap v3, v0
  return
}
func @main(i32) -> i32 export {
  ss0 = slot 4 align 4
block0(v0: i32):
  p = stack_addr ss0
  init = iconst.i32 100
  store notrap init, p
  call @read_then_write(p, v0)
  r = load.i32 notrap stack p
  return r
}
"#;
        let mut m = parse(read_first);
        assert!(run(&mut m).is_empty());
        // Writing the field first is the same access set in another order: the
        // load then reads only bytes the store wrote.
        let write_first = read_first.replace(
            "  v2 = load.i32 notrap v0\n  v3 = iadd v2, v1\n  store notrap v3, v0\n",
            "  store notrap v1, v0\n  v2 = load.i32 notrap v0\n  v3 = iadd v2, v1\n  store notrap v3, v0\n",
        );
        let mut m = parse(&write_first);
        let touched = run(&mut m);
        assert!(!touched.is_empty(), "a field written before it is read still promotes");
    }

    #[test]
    fn whole_pipeline_promotes_and_matches() {
        let src = format!("{PARSE}{MAIN}");
        let orig = parse(&src);
        let mut m = orig.clone();
        crate::optimize_module(&mut m, crate::OptLevel::O2);
        verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{m}"));
        let id = orig.decls.func_by_name("main").unwrap();
        for x in [0, 5, 9, 10, 12, 4000] {
            let a = run_outcome(&orig, id, &[Val::i32(x)], 100_000);
            let b = run_outcome(&m, id, &[Val::i32(x)], 100_000);
            check_refines(&a, &b).unwrap_or_else(|e| panic!("main({x}): {e}\n{m}"));
        }
        let t = text(&m, "parse");
        assert!(t.starts_with("func @parse(i32) -> i8 zext, i8 zext, i32, i32"), "{t}");
        let t = text(&m, "main");
        assert!(!t.contains("slot") && !t.contains("load"), "{t}");
    }
}
