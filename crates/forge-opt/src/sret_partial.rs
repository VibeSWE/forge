//! Calls that read a field of the returned struct and drop the rest.
//!
//! ```text
//! call route(s, graph)                  n = call route.ret0(graph)
//! n = load s+16                   =>
//! if load s+0 != 0 {
//!     dealloc(load s+8, ..)
//! }
//! ```
//! `route(&graph).len()` returns a `Vec` through a hidden pointer (`sret`),
//! reads its length and frees the buffer nobody looked at. Building it takes
//! the function some of its time, and all of its allocations. Such a call
//! gets a clone of the callee that returns the field and frees the buffer
//! itself; the buffer is then private to the clone, where
//! [`crate::dead_buffer`] can remove it with its growth, its stores and its
//! shuffles. A clone that keeps its buffer is thrown away and the call stays
//! as it was. The callee stays for the calls that read more.
//!
//! A call qualifies when its result goes to a stack slot that this function
//! only loads and stores at constant offsets and hands out as the result of
//! calls, and the loads from the slot are
//!
//! * the capacity and the pointer of buffers, used for nothing but
//!   `if capacity != 0 { __rust_dealloc(pointer, capacity * size, align) }`,
//!   with the same way on whether the branch is taken or not;
//! * at most [`MAX_FIELDS`] scalar fields, used for anything.
//!
//! The call is replaced together with the result it leaves in the slot: the
//! fields, and a capacity of zero, which is how an empty collection says
//! that it has nothing to free. `capacity()`, an element that is read or has
//! a destructor, a pointer that goes anywhere else: each is a use of the
//! slot that the above does not allow.

use forge_ir::*;
use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;

use crate::alias::{Base, decompose};
use crate::dead_buffer::{Allocates, Around, may_have, without_dead_buffers};
use crate::heapweb::{Uses, freed_by};
use crate::util::*;
use crate::{OptLevel, PassCtx};

/// Most scalar fields a clone returns.
const MAX_FIELDS: usize = 2;
/// Most buffers a clone frees.
const MAX_BUFFERS: usize = 4;
/// Largest callee cloned.
const MAX_CALLEE: usize = 2000;
/// Most clones tried per callee, and kept per module.
const MAX_PER_CALLEE: usize = 2;
const MAX_CLONES: usize = 64;

/// What runs on a caller whose calls were replaced.
const CLEANUP: &[&str] = &["sroa", "instcombine", "cse", "dse", "dce", "cfg_simplify", "jump_thread", "dce", "cfg_simplify", "compact"];

/// A buffer the caller frees: the offsets of its capacity and its pointer in
/// the result, the bytes per unit of capacity, the alignment, and the
/// function that frees it.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct Buffer {
    cap: u32,
    ptr: u32,
    unit: u64,
    align: u64,
    free: FuncId,
}

/// What a call needs of its result.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
struct Need {
    callee: FuncId,
    fields: SmallVec<[(u32, Type); MAX_FIELDS]>,
    buffers: SmallVec<[Buffer; 2]>,
}

/// Removes the buffers nobody reads, in the functions that fill them
/// and behind the calls that only read another field of the result. Returns
/// the functions that changed or are new.
pub(crate) fn run(m: &mut Module, level: OptLevel) -> Vec<FuncId> {
    let mut touched: Vec<FuncId> = Vec::new();
    let any_free = (0..m.decls.funcs.len()).any(|g| crate::heapfwd::callee_is(&m.decls, FuncId::new(g), "__rust_dealloc"));
    if !any_free {
        return touched;
    }
    m.bodies.resize_with(m.decls.funcs.len(), || None);
    let allocates = Allocates::new(m);
    let print = std::env::var_os("FORGE_PRINT_DEAD_BUFFERS").is_some();
    for (i, f) in clear_local(m, &allocates, level) {
        if print {
            eprintln!("dead_buffer: {} builds a buffer nobody reads", f.name);
        }
        m.bodies[i] = Some(Box::new(f));
        touched.push(FuncId::new(i));
    }
    // The calls to replace, by caller.
    let shared = &*m;
    let sites = forge_ir::threads::par_map(m.bodies.len(), 64, |i| {
        let f = shared.bodies[i].as_ref()?;
        let found = (eligible(f, level) && may_have(f, &shared.decls)).then(|| partial_calls(f, shared, &allocates, level))?;
        (!found.is_empty()).then_some((i, found))
    });
    let sites: Vec<(usize, Vec<(Inst, Need)>)> = sites.into_iter().flatten().collect();
    let mut clones: FxHashMap<Need, Option<FuncId>> = FxHashMap::default();
    let mut tried: FxHashMap<FuncId, usize> = FxHashMap::default();
    let mut kept = 0;
    for (_, found) in &sites {
        for (_, need) in found {
            if clones.contains_key(need) {
                continue;
            }
            let n = tried.entry(need.callee).or_default();
            *n += 1;
            let made = if *n <= MAX_PER_CALLEE && kept < MAX_CLONES { make_clone(m, need, &allocates, level) } else { None };
            if print {
                let (name, kept) = (&m.decls.func(need.callee).name, if made.is_some() { "gets" } else { "does not get" });
                eprintln!("sret_partial: {name} {kept} a clone for {:?} without {:?}", need.fields, need.buffers);
            }
            let id = made.map(|f| {
                kept += 1;
                let id = declare(m, need.callee, f);
                touched.push(id);
                id
            });
            clones.insert(need.clone(), id);
        }
    }
    if kept == 0 {
        return touched;
    }
    let decls = &m.decls;
    for (i, found) in sites {
        let f = m.bodies[i].as_mut().unwrap();
        let mut changed = false;
        for (call, need) in found {
            if let Some(Some(id)) = clones.get(&need) {
                replace_call(f, call, &need, *id);
                changed = true;
            }
        }
        if changed {
            forge_ir::unwind::split_invoke_tails(f);
            crate::run_passes(CLEANUP, f, &PassCtx { decls, level: crate::capped(level, f), attrs: None });
            let id = FuncId::new(i);
            if !touched.contains(&id) {
                touched.push(id);
            }
        }
    }
    crate::inline::remove_dead_functions(m);
    touched
}

fn eligible(f: &Function, level: OptLevel) -> bool {
    crate::capped(level, f) >= OptLevel::O2 && f.opt_size == OptSize::None
}

/// The functions with a buffer of their own that nobody reads, without it.
fn clear_local(m: &Module, allocates: &Allocates, level: OptLevel) -> Vec<(usize, Function)> {
    let around = Around { decls: &m.decls, bodies: &m.bodies, allocates, level };
    let work: Vec<(usize, &Function)> =
        (m.bodies.iter().enumerate()).filter_map(|(i, b)| Some((i, b.as_deref()?))).filter(|(_, f)| eligible(f, level) && may_have(f, &m.decls)).collect();
    let one = |&(i, f): &(usize, &Function)| Some((i, without_dead_buffers(f, FuncId::new(i), &around)?));
    let threads = forge_ir::threads::limit().min(work.len() / 16 + 1);
    if threads <= 1 {
        return work.iter().filter_map(one).collect();
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let out = std::sync::Mutex::new(Vec::new());
    forge_ir::threads::run(threads, || {
        loop {
            let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let Some(w) = work.get(k) else { break };
            if let Some(r) = one(w) {
                out.lock().unwrap().push(r);
            }
        }
    });
    let mut out = out.into_inner().unwrap();
    out.sort_by_key(|r| r.0);
    out
}

/// The bytes of the result `callee` returns through its first parameter, if
/// it is a function to clone.
fn returned_bytes(m: &Module, callee: FuncId, allocates: &Allocates, level: OptLevel) -> Option<u32> {
    let d = m.decls.func(callee);
    let f = m.bodies.get(callee.index())?.as_ref()?;
    let ok = !d.linkage.is_interposable()
        && !d.noreturn
        && d.sig.variadic_from.is_none()
        && d.sig.returns.is_empty()
        && f.sig == d.sig
        && d.sig.params.first()?.purpose == ArgPurpose::StructReturn
        && allocates.calls_one(f)
        && eligible(f, level)
        && f.num_live_insts() <= MAX_CALLEE
        && !f.reads_frame(m.decls.frame_address())
        && !f.layout_insts().any(|(_, i)| crate::util::is_musttail_call(f, &m.decls, i));
    if !ok {
        return None;
    }
    let &(_, bytes) = f.deref_args.iter().find(|a| a.0 == 0)?;
    (bytes <= 256).then_some(bytes)
}

/// What the function does with a stack slot that receives a result.
#[derive(Default)]
struct SlotUse {
    other: bool,
    /// Every load from it: offset, type, instruction.
    loads: Vec<(i64, Type, Inst)>,
    /// Every store to it: offset, byte width.
    stores: Vec<(i64, u32)>,
    /// The calls that return into it: offset, callee.
    calls: Vec<(i64, FuncId, Inst)>,
}

/// The calls of `f` whose result is needed for a few scalars only.
fn partial_calls(f: &Function, m: &Module, allocates: &Allocates, level: OptLevel) -> Vec<(Inst, Need)> {
    let decls = &m.decls;
    let mut out = Vec::new();
    let returns = |callee: FuncId| decls.func(callee).sig.params.first().is_some_and(|p| p.purpose == ArgPurpose::StructReturn);
    let mut slots: FxHashMap<StackSlot, SlotUse> = FxHashMap::default();
    for (_, i) in f.layout_insts() {
        if let InstData::Call { callee, args } = *f.inst(i)
            && returns(callee)
            && let (Base::Slot(s), off) = decompose(f, f.list(args)[0], 0)
        {
            slots.entry(s).or_default().calls.push((off, callee, i));
        }
    }
    slots.retain(|_, u| u.calls.iter().any(|&(_, g, _)| returned_bytes(m, g, allocates, level).is_some()));
    if slots.is_empty() {
        return out;
    }
    for (_, i) in f.layout_insts() {
        let mut escapes = |v: Value| {
            if let (Base::Slot(s), _) = decompose(f, v, 0)
                && let Some(u) = slots.get_mut(&s)
            {
                u.other = true;
            }
        };
        match *f.inst(i) {
            InstData::Unary { op: UnaryOp::NonNull, .. } => {}
            InstData::Binary { .. } if matches!(decompose(f, f.first_result(i), 0).0, Base::Slot(_)) => {}
            InstData::Load { ty, flags, addr, offset } => {
                if let (Base::Slot(s), off) = decompose(f, addr, offset as i64)
                    && let Some(u) = slots.get_mut(&s)
                {
                    u.loads.push((off, ty, i));
                    u.other |= flags.contains(MemFlags::VOLATILE);
                }
            }
            InstData::Store { flags, value, addr, offset } => {
                escapes(value);
                if let (Base::Slot(s), off) = decompose(f, addr, offset as i64)
                    && let Some(u) = slots.get_mut(&s)
                {
                    u.stores.push((off, f.value_type(value).bytes()));
                    u.other |= flags.contains(MemFlags::VOLATILE);
                }
            }
            InstData::Call { callee, args } if returns(callee) => f.list(args)[1..].iter().for_each(|&v| escapes(v)),
            _ => f.for_each_arg(i, escapes),
        }
    }
    let mut uses = None;
    let mut slots: Vec<(StackSlot, SlotUse)> = slots.into_iter().filter(|(_, u)| !u.other).collect();
    slots.sort_by_key(|(s, _)| s.index());
    for (slot, u) in &slots {
        // Require a single `sret` call into the slot: another `sret` call
        // could overwrite `cap`/`ptr` (or leave an unknown partial write)
        // after `replace_call` writes the empty header.
        if f.slots[slot.index()].align > 16 || u.calls.len() != 1 {
            continue;
        }
        let &(at, callee, call) = &u.calls[0];
        let Some(bytes) = returned_bytes(m, callee, allocates, level) else { continue };
        if at < 0 {
            continue;
        }
        let (uses, incoming) = uses.get_or_insert_with(|| (Uses::new(f), incoming_edges(f)));
        if let Some((fields, buffers)) = needed(f, decls, uses, incoming, u, at, bytes) {
            out.push((call, Need { callee, fields, buffers }));
        }
    }
    out
}

type Needed = (SmallVec<[(u32, Type); MAX_FIELDS]>, SmallVec<[Buffer; 2]>);

/// What the loads of a slot take from the result of `bytes` bytes at `at`.
fn needed(f: &Function, decls: &ModuleDecls, uses: &Uses, incoming: &IncomingEdges, u: &SlotUse, at: i64, bytes: u32) -> Option<Needed> {
    let ptr_ty = f.ptr_ty();
    let field_of = |v: Value| -> Option<i64> {
        let i = f.value_inst(f.resolve(v))?;
        u.loads.iter().find(|l| l.2 == i && l.1 == ptr_ty).map(|l| l.0)
    };
    let mut buffers: SmallVec<[Buffer; 2]> = SmallVec::new();
    let mut guards: FxHashSet<Inst> = FxHashSet::default();
    let mut frees: FxHashSet<Inst> = FxHashSet::default();
    for (b, i) in f.layout_insts() {
        let Some(p) = freed_by(f, decls, i) else { continue };
        let InstData::Call { callee: free, args } = *f.inst(i) else { continue };
        let Some(ptr) = field_of(through_nonnull(f, p)) else { continue };
        let (size, align) = (f.list(args)[1], f.list(args)[2]);
        let (_, align) = iconst_of(f, align)?;
        let (cap, unit) = times_field(f, size, &field_of, 0)?;
        let guard = guard_of(f, incoming, b, i, &|v| field_of(v) == Some(cap))?;
        guards.insert(guard);
        frees.insert(i);
        let inside = |o: i64| o >= at && o + ptr_ty.bytes() as i64 <= at + bytes as i64;
        if !inside(cap) || !inside(ptr) {
            // Another part of the slot: its loads are not of this result.
            if inside(cap) || inside(ptr) {
                return None;
            }
            continue;
        }
        let buf = Buffer { cap: (cap - at) as u32, ptr: (ptr - at) as u32, unit, align: u64::try_from(align).ok()?, free };
        if !buffers.contains(&buf) {
            buffers.push(buf);
        }
    }
    buffers.sort_by_key(|b| (b.cap, b.ptr));
    // Each field belongs to one buffer.
    let mut offs: SmallVec<[u32; 8]> = buffers.iter().flat_map(|b| [b.cap, b.ptr]).collect();
    offs.sort_unstable();
    if buffers.is_empty() || buffers.len() > MAX_BUFFERS || offs.windows(2).any(|w| w[1] - w[0] < ptr_ty.bytes()) {
        return None;
    }
    // A caller store overlapping any buffer's capacity or pointer could
    // overwrite the empty header written by `replace_call`.
    for &(off, width) in &u.stores {
        let end = off.checked_add(i64::from(width))?;
        if end <= at || off >= at + bytes as i64 {
            continue;
        }
        if offs.iter().any(|&o| {
            let start = at + i64::from(o);
            off < start + i64::from(ptr_ty.bytes()) && start < end
        }) {
            return None;
        }
    }
    let mut fields: SmallVec<[(u32, Type); MAX_FIELDS]> = SmallVec::new();
    let mut work: Vec<Value> = Vec::new();
    for &(off, ty, i) in &u.loads {
        let end = off + ty.bytes() as i64;
        if end <= at || off >= at + bytes as i64 {
            continue;
        }
        if off < at || end > at + bytes as i64 {
            return None;
        }
        let rel = (off - at) as u32;
        if ty == ptr_ty && offs.contains(&rel) {
            work.push(f.first_result(i));
            continue;
        }
        if fields.contains(&(rel, ty)) {
            continue;
        }
        let scalar = matches!(ty, Type::I8 | Type::I16 | Type::I32 | Type::I64 | Type::F32 | Type::F64);
        let meets = |o: u32, n: u32| rel < o + n && o < rel + ty.bytes();
        if !scalar || fields.len() == MAX_FIELDS || offs.iter().any(|&o| meets(o, ptr_ty.bytes())) || fields.iter().any(|x| meets(x.0, x.1.bytes())) {
            return None;
        }
        fields.push((rel, ty));
    }
    fields.sort_by_key(|x| x.0);
    // The capacities and the pointers are for freeing only.
    let mut seen: FxHashSet<Value> = work.iter().copied().collect();
    while let Some(v) = work.pop() {
        for &(_, i) in uses.of(v) {
            match *f.inst(i) {
                InstData::Call { .. } if frees.contains(&i) => {}
                InstData::Brif { cond, then_dest, else_dest } if guards.contains(&i) && f.resolve(cond) == v => {
                    if f.list(then_dest.args).iter().chain(f.list(else_dest.args)).any(|&a| f.resolve(a) == v) {
                        return None;
                    }
                }
                ref d if d.is_pure() => {
                    for r in f.inst_results(i) {
                        if seen.insert(r) {
                            work.push(r);
                        }
                    }
                }
                _ => return None,
            }
        }
    }
    Some((fields, buffers))
}

fn through_nonnull(f: &Function, v: Value) -> Value {
    let mut v = f.resolve(v);
    while let Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) = f.value_inst_data(v) {
        v = f.resolve(arg);
    }
    v
}

/// `v` as a field times a constant.
fn times_field(f: &Function, v: Value, field_of: &dyn Fn(Value) -> Option<i64>, depth: u32) -> Option<(i64, u64)> {
    let v = through_nonnull(f, v);
    if let Some(off) = field_of(v) {
        return Some((off, 1));
    }
    if depth == 4 {
        return None;
    }
    let InstData::Binary { op, args: [x, y] } = *f.value_inst_data(v)? else { return None };
    let (x, k) = match (iconst_of(f, x), iconst_of(f, y)) {
        (None, Some((_, k))) => (x, k),
        (Some((_, k)), None) if op == BinaryOp::Imul => (y, k),
        _ => return None,
    };
    let k = match op {
        BinaryOp::Imul => u64::try_from(k).ok()?,
        BinaryOp::Ishl if k < 32 => 1 << k,
        _ => return None,
    };
    let (off, unit) = times_field(f, x, field_of, depth + 1)?;
    Some((off, unit.checked_mul(k).filter(|&u| u != 0 && u <= u32::MAX as u64)?))
}

/// The branch that decides whether block `b` frees a buffer (its call
/// `free`), if it tests the capacity against zero and both ways lead to the
/// same place with the same values.
fn guard_of(f: &Function, incoming: &IncomingEdges, b: Block, free: Inst, is_cap: &dyn Fn(Value) -> bool) -> Option<Inst> {
    let &[(t, e)] = &incoming[b.index()] else { return None };
    let InstData::Brif { cond, .. } = *f.inst(t) else { return None };
    let cond = f.resolve(cond);
    let taken = if is_cap(cond) {
        0
    } else {
        let &InstData::Icmp { cc: cc @ (IntCC::Eq | IntCC::Ne), args: [x, y] } = f.value_inst_data(cond)? else { return None };
        if !is_cap(x) || iconst_of(f, y).is_none_or(|(_, k)| k != 0) {
            return None;
        }
        u32::from(cc == IntCC::Eq)
    };
    if e != taken {
        return None;
    }
    let (&term, body) = f.block_insts(b).split_last()?;
    let quiet = body.iter().all(|&i| {
        i == free
            || match *f.inst(i) {
                InstData::Load { flags, .. } => !flags.contains(MemFlags::VOLATILE),
                ref d => d.is_pure(),
            }
    });
    let after_free = match *f.inst(term) {
        InstData::Jump { dest } | InstData::Invoke { normal: dest, .. } => arrives(f, dest),
        InstData::Return { args } => (None, f.list(args).iter().map(|&v| f.resolve(v)).collect()),
        _ => return None,
    };
    (quiet && after_free == arrives(f, edge(f, t, 1 - e as usize))).then_some(t)
}

/// Where `to` leads past the blocks that only go on: the block and its
/// arguments, or the values returned (`None`).
fn arrives(f: &Function, to: BlockCall) -> (Option<Block>, SmallVec<[Value; 4]>) {
    let mut at = to.block;
    let mut vals: SmallVec<[Value; 4]> = f.list(to.args).iter().map(|&v| f.resolve(v)).collect();
    for _ in 0..4 {
        let &[only] = f.block_insts(at) else { break };
        let (next, args) = match *f.inst(only) {
            InstData::Jump { dest } => (Some(dest.block), dest.args),
            InstData::Return { args } => (None, args),
            _ => break,
        };
        let params = f.block_params(at);
        let seen = |v: Value| {
            let v = f.resolve(v);
            params.iter().position(|&p| p == v).map_or(v, |k| vals[k])
        };
        vals = f.list(args).iter().map(|&v| seen(v)).collect();
        match next {
            Some(b) => at = b,
            None => return (None, vals),
        }
    }
    (Some(at), vals)
}

/// Stands for the alignment in the calls a clone frees its buffers with.
const MARK: u64 = 0x2a5e_d001;

fn has_mark(f: &Function) -> bool {
    f.layout_insts().any(|(_, i)| matches!(*f.inst(i), InstData::Iconst { imm, .. } if imm as u64 == MARK))
}

/// The clone of `need.callee` that returns the fields and frees the buffers,
/// if no buffer is left to free. (What the caller does between the call and
/// the free may depend on a buffer that is still there, through a pointer
/// among the fields or in other memory.)
fn make_clone(m: &Module, need: &Need, allocates: &Allocates, level: OptLevel) -> Option<Function> {
    let around = Around { decls: &m.decls, bodies: &m.bodies, allocates, level };
    let mut f = m.bodies[need.callee.index()].as_deref()?.clone();
    let bytes = returned_bytes(m, need.callee, allocates, level)?;
    if has_mark(&f) {
        return None;
    }
    returns_fields(&mut f, need, bytes);
    let cx = PassCtx { decls: &m.decls, level: crate::capped(level, &f), attrs: None };
    let (early, _) = crate::pipeline_indices(cx.level);
    crate::run_pass_indices(early.iter().copied(), &mut f, &cx);
    let f = without_dead_buffers(&f, need.callee, &around).unwrap_or(f);
    (!has_mark(&f)).then_some(f)
}

fn slot_flags(at: u32, ty: Type) -> MemFlags {
    let flags = MemFlags::NOTRAP.with(MemFlags::STACK);
    if at.is_multiple_of(ty.bytes()) { flags.with(MemFlags::ALIGNED) } else { flags }
}

/// Rewrites `f` to keep its result in a slot of its own, and to return
/// `need.fields` of it after freeing `need.buffers` (with [`MARK`]).
fn returns_fields(f: &mut Function, need: &Need, bytes: u32) {
    if f.has_aliases() {
        f.resolve_all_aliases();
    }
    let ptr_ty = f.ptr_ty();
    let entry = f.entry_block().unwrap();
    let p = f.block_params(entry)[0];
    let slot = f.create_stack_slot(bytes.max(1), 16);
    let (addr, a) = make1(f, InstData::StackAddr { slot, offset: 0 }, ptr_ty);
    f.blocks[entry.index()].insts.insert(0, addr);
    let layout = f.layout.clone();
    for &b in &layout {
        for k in 0..f.blocks[b.index()].insts.len() {
            let i = f.blocks[b.index()].insts[k];
            f.map_args(i, |v| if v == p { a } else { v });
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
    f.entry_deref_args.retain(|&(n, _)| n != 0);
    f.entry_read_args.retain(|&(n, _)| n != 0);
    f.entry_deref_args.iter_mut().for_each(|(n, _)| *n -= 1);
    f.entry_read_args.iter_mut().for_each(|(n, _)| *n -= 1);
    f.sig.params.remove(0);
    f.sig.returns = (need.fields.iter())
        .map(|&(_, ty)| match ty {
            Type::I8 | Type::I16 => AbiParam::ext(ty, ArgExt::Zext),
            ty => AbiParam::new(ty),
        })
        .collect();
    let mut out: Vec<Block> = Vec::with_capacity(layout.len());
    for &b in &layout {
        out.push(b);
        let Some(t) = f.terminator(b).filter(|&t| matches!(f.inst(t), InstData::Return { .. })) else { continue };
        f.blocks[b.index()].insts.pop();
        let load = |f: &mut Function, b: Block, off: u32, ty: Type| {
            let (i, v) = make1(f, InstData::Load { ty, flags: slot_flags(off, ty), addr: a, offset: off as i32 }, ty);
            f.copy_loc(t, i);
            f.append_inst(b, i);
            v
        };
        let vals: SmallVec<[Value; MAX_FIELDS]> = need.fields.iter().map(|&(off, ty)| load(f, b, off, ty)).collect();
        let mut cur = b;
        for buf in &need.buffers {
            let cap = load(f, cur, buf.cap, ptr_ty);
            let (free, next) = (f.create_block(), f.create_block());
            for block in [free, next] {
                f.blocks[block.index()].cold = f.blocks[b.index()].cold;
                f.blocks[block.index()].pgo_trust = f.blocks[b.index()].pgo_trust;
            }
            let (then_dest, else_dest) = (f.block_call(free, &[]), f.block_call(next, &[]));
            let br = f.make_inst(InstData::Brif { cond: cap, then_dest, else_dest }, &[]);
            f.append_inst(cur, br);
            let ptr = load(f, free, buf.ptr, ptr_ty);
            let (ui, unit) = make_const(f, ptr_ty, buf.unit as u128).expect("a pointer-sized constant");
            let (si, size) = make1(f, InstData::Binary { op: BinaryOp::Imul, args: [cap, unit] }, ptr_ty);
            let (ai, align) = make_const(f, ptr_ty, MARK as u128).expect("a pointer-sized constant");
            let args = f.make_list(&[ptr, size, align]);
            let call = f.make_inst(InstData::Call { callee: buf.free, args }, &[]);
            f.copy_loc(t, call);
            let dest = f.block_call(next, &[]);
            let jump = f.make_inst(InstData::Jump { dest }, &[]);
            for i in [ui, si, ai, call, jump] {
                f.append_inst(free, i);
            }
            if !f.pgo_block_counts.is_empty() {
                let count = f.pgo_block_counts.get(b.index()).copied().unwrap_or(crate::pgo::PGO_COUNT_UNKNOWN);
                f.pgo_block_counts.resize(f.blocks.len(), crate::pgo::PGO_COUNT_UNKNOWN);
                f.pgo_block_counts[free.index()] = count;
                f.pgo_block_counts[next.index()] = count;
            }
            out.extend([free, next]);
            cur = next;
        }
        let args = f.make_list(&vals);
        *f.inst_mut(t) = InstData::Return { args };
        f.append_inst(cur, t);
    }
    f.layout = out;
    f.emit_order.clear();
}

/// Adds `f`, a clone of `of`, to the module.
fn declare(m: &mut Module, of: FuncId, mut f: Function) -> FuncId {
    let base = m.decls.func(of).name.clone();
    let name = (0..).map(|n| format!("{base}.ret{n}")).find(|n| m.decls.func_by_name(n).is_none()).unwrap();
    f.name.clone_from(&name);
    let id = m.declare_func(&name, f.sig.clone(), Linkage::Local);
    let from = m.decls.func(of).clone();
    let d = &mut m.decls.funcs[id.index()];
    d.inline = from.inline;
    d.cold = from.cold;
    d.nounwind = from.nounwind;
    d.target_features = from.target_features;
    d.explicit_target_features = from.explicit_target_features;
    d.align = from.align;
    if let Some(dbg) = m.decls.debug.as_deref_mut()
        && let Some(i) = dbg.funcs.iter().position(|d| d.func == of)
    {
        let entry = DebugFunc { func: id, linkage_name: name, ..dbg.funcs[i].clone() };
        dbg.funcs.push(entry);
    }
    m.bodies.resize_with(m.decls.funcs.len(), || None);
    m.bodies[id.index()] = Some(Box::new(f));
    id
}

/// Calls `clone` instead, and leaves its fields and empty buffers in the
/// slot the result went to.
fn replace_call(f: &mut Function, call: Inst, need: &Need, clone: FuncId) {
    let ptr_ty = f.ptr_ty();
    let Some((b, k)) = f.layout.iter().find_map(|&b| Some((b, f.block_insts(b).iter().position(|&i| i == call)?))) else { return };
    let InstData::Call { args, .. } = *f.inst(call) else { return };
    let all: SmallVec<[Value; 8]> = f.list(args).iter().map(|&v| f.resolve(v)).collect();
    let dest = all[0];
    let (Base::Slot(slot), base) = decompose(f, dest, 0) else { return };
    let slot_align = f.slots[slot.index()].align;
    let tys: SmallVec<[Type; MAX_FIELDS]> = need.fields.iter().map(|x| x.1).collect();
    let args = f.make_list(&all[1..]);
    let new = f.make_inst(InstData::Call { callee: clone, args }, &tys);
    f.copy_loc(call, new);
    let mut seq: SmallVec<[Inst; 12]> = SmallVec::from_slice(&[new]);
    let mut stores: SmallVec<[(u32, Type, Value); 8]> = (need.fields.iter().enumerate()).map(|(n, &(off, ty))| (off, ty, f.result(new, n))).collect();
    for buf in &need.buffers {
        for (off, k) in [(buf.cap, 0), (buf.ptr, buf.align)] {
            let (i, v) = make_const(f, ptr_ty, k as u128).expect("a pointer-sized constant");
            seq.push(i);
            stores.push((off, ptr_ty, v));
        }
    }
    for (off, ty, value) in stores {
        let at = base as u64 + off as u64;
        let mut flags = MemFlags::NOTRAP.with(MemFlags::STACK);
        if slot_align >= ty.bytes() && at.is_multiple_of(ty.bytes() as u64) {
            flags = flags.with(MemFlags::ALIGNED);
        }
        let st = f.make_inst(InstData::Store { flags, value, addr: dest, offset: off as i32 }, &[]);
        f.copy_loc(call, st);
        seq.push(st);
    }
    f.blocks[b.index()].insts.splice(k..k + 1, seq);
}

/// A stale index would certify another param as a readable slice.
#[test]
fn slice_facts_move_down_with_the_params() {
    let source = "func @fill(i64, i64, i64, i64) local {
  ro_slices 1 2 4
block0(p: i64, s: i64, n: i64, k: i64):
  return
}";
    let mut m = forge_ir::parse::parse_module(source).unwrap();
    let need = Need {
        callee: m.decls.func_by_name("fill").unwrap(),
        fields: smallvec::smallvec![(16, Type::I64)],
        buffers: SmallVec::new(),
    };
    let f = m.bodies[need.callee.index()].as_mut().unwrap();
    returns_fields(f, &need, 24);
    assert_eq!(f.sig.params.len(), 3);
    assert_eq!(f.ro_slices, [(0, 1, 4)]);
}

#[test]
fn return_blocks_keep_the_source_count_and_trust() {
    let source = "decl @free(i64, i64, i64) import
func @fill(i64) local {
block0(p: i64):
  return
}";
    for trust in [PgoTrust::Exact, PgoTrust::Rounded, PgoTrust::Guess] {
        let mut m = forge_ir::parse::parse_module(source).unwrap();
        let need = Need {
            callee: m.decls.func_by_name("fill").unwrap(),
            fields: smallvec::smallvec![(16, Type::I64)],
            buffers: smallvec::smallvec![Buffer { cap: 0, ptr: 8, unit: 1, align: 1, free: m.decls.func_by_name("free").unwrap() }],
        };
        let f = m.bodies[need.callee.index()].as_mut().unwrap();
        f.pgo_block_counts.push(23);
        f.blocks[0].pgo_trust = trust;
        returns_fields(f, &need, 24);
        assert_eq!(f.pgo_block_counts, [23; 3]);
        assert!(f.blocks.iter().all(|b| b.pgo_trust == trust));
    }
}
