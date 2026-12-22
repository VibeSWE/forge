//! Heap allocations that never leave the function: removed, or moved to
//! the stack.
//!
//! ```text
//! p = call __rust_alloc(40, 8)          s = stack_addr ss      (40 bytes)
//! brif p, ok, oom                       (folds: s is not null)
//! store x, p+8                     =>   store x, s+8
//! y = load p+8                          y = load s+8           (sroa: y = x)
//! call __rust_dealloc(p, 40, 8)         (removed)
//! ```
//! syn's speculative parsing builds an `Error` (a `Vec` of one message and
//! the message `String`) for every failed attempt and drops it at once;
//! `Rc`s and `Box`es of temporaries are the same. Rust lets a compiler
//! remove a matched allocation and deallocation, so when the pointer (through
//! `nonnull`, constant offsets and block parameters that only ever hold it)
//!
//! * is only loaded from, stored to, used by `memcpy`/`memmove`/`memset`,
//!   read by `memcmp`/`bcmp`, tested against null, handed to parameters a
//!   callee does not capture ([`crate::fnattr`]: it is then neither kept nor
//!   freed nor reallocated there), and passed to `__rust_dealloc`,
//!
//! the allocation is private to this activation of the function:
//!
//! * never read: the allocation, its writes and its deallocations are
//!   removed, whatever the size (a `String` built for an error message that
//!   is dropped unread). Here a block parameter may also hold a constant
//!   (the dangling pointer of the empty string): nothing is written or
//!   freed through that one in a program without undefined behavior;
//! * constant size of at most [`MAX_ONE`] bytes: it becomes a stack slot
//!   (at most [`MAX_TOTAL`] bytes per function, so frames of recursive
//!   parsers stay small). One slot is enough even in a loop: without a
//!   block parameter merging it with something else, a use always names the
//!   latest allocation, and the earlier ones are unreachable.
//!
//! Allocations that meet in a block parameter (the two `Error`s of a
//! constructor with two paths, dropped by one piece of code) are handled as
//! a group: removed together when none is read; given one slot when they
//! have the same size and no member is allocated while a pointer of the
//! group is still live.
//!
//! An allocation that is not freed on some path is promoted as well: the
//! pointer does not outlive the call, so the leak is not observable.
//! `__rust_realloc` is an unknown use: growable buffers stay on the heap.

use forge_ir::*;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::heapfwd::callee_is;
use crate::util::*;

/// Largest allocation moved to the stack.
pub const MAX_ONE: u32 = 512;
/// Bytes of allocations moved to the stack per function.
pub const MAX_TOTAL: u32 = 4096;

#[derive(Default)]
struct Users {
    head: Vec<usize>,
    entries: Vec<(Block, Inst, usize)>,
}

impl Users {
    fn get(&self, v: Value) -> impl Iterator<Item = (Block, Inst)> + '_ {
        let mut next = self.head[v.index()];
        std::iter::from_fn(move || {
            let &(b, i, tail) = self.entries.get(next)?;
            next = tail;
            Some((b, i))
        })
    }
}

#[derive(Default)]
struct Heap2StackScratch {
    users: Users,
    incoming: crate::util::IncomingEdges,
}

thread_local! {
    static H2S_SCRATCH: std::cell::RefCell<Heap2StackScratch> = std::cell::RefCell::new(Heap2StackScratch::default());
}

fn build_users(f: &Function, sc: &mut Heap2StackScratch) {
    sc.users.head.clear();
    sc.users.head.resize(f.values.len(), usize::MAX);
    sc.users.entries.clear();
    let ptr_ty = f.ptr_ty();
    macro_rules! record {
        ($b:expr, $i:expr, $v:expr) => {{
            let raw = $v;
            if f.values[raw.index()].ty == ptr_ty {
                let rv = f.resolve(raw);
                let head = &mut sc.users.head[rv.index()];
                if !matches!(sc.users.entries.get(*head), Some(&(ub, ui, _)) if (ub, ui) == ($b, $i)) {
                    sc.users.entries.push(($b, $i, *head));
                    *head = sc.users.entries.len() - 1;
                }
            }
        }};
    }
    // Prepend in reverse layout order so each chain retains forward use order.
    for &b in f.layout.iter().rev() {
        for &i in f.block_insts(b).iter().rev() {
            match *f.inst(i) {
                InstData::Iconst { .. }
                | InstData::Fconst { .. }
                | InstData::Vconst { .. }
                | InstData::StackAddr { .. }
                | InstData::SymbolAddr { .. }
                | InstData::TlsAddr { .. }
                | InstData::Trap { .. }
                | InstData::LandingPad
                | InstData::Fence { .. }
                | InstData::VariadicStart => {}
                InstData::Unary { arg, .. }
                | InstData::Load { addr: arg, .. }
                | InstData::AtomicLoad { addr: arg, .. }
                | InstData::Splat { arg, .. } => record!(b, i, arg),
                InstData::Binary { args: [a, b2], .. }
                | InstData::Icmp { args: [a, b2], .. }
                | InstData::Fcmp { args: [a, b2], .. }
                | InstData::Overflow { args: [a, b2], .. }
                | InstData::Store { value: a, addr: b2, .. }
                | InstData::AtomicStore { value: a, addr: b2, .. } => {
                    record!(b, i, a);
                    record!(b, i, b2);
                }
                InstData::Select { cond, args: [a, b2] } => {
                    record!(b, i, cond);
                    record!(b, i, a);
                    record!(b, i, b2);
                }
                InstData::Call { args, .. } | InstData::Return { args } => {
                    for &v in f.list(args) {
                        record!(b, i, v);
                    }
                }
                _ => f.for_each_arg(i, |v| record!(b, i, v)),
            }
        }
    }
}

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    let mut changed = false;
    // Wave 32 (`loopG_no_grow`): a `Vec` whose header lives in a stack slot
    // handed to `grow_one` keeps its buffer on the heap while any grow call
    // is reachable. Prove the grow branches dead first; the header is then
    // scalarized and the buffer below becomes a constant-size allocation.
    if fold_dead_grow(f, cx) {
        changed = true;
        crate::run_passes(&["instcombine", "cfg_simplify", "dce", "sroa", "instcombine", "cse", "dce", "cfg_simplify"], f, cx);
    }
    // A promoted buffer exposes what was stored in it (the message of the
    // error): clean up and look again.
    for _ in 0..3 {
        if !run_once(f, cx) {
            break;
        }
        changed = true;
        crate::run_passes(&["sroa", "instcombine", "cse", "dse", "dce", "cfg_simplify"], f, cx);
    }
    changed
}

// ------------------------------------------------------------------------
// Dead grow branches (Wave 32, Lean `loopG_no_grow`).
//
// ```text
// store 8, s            ; cap        Optimistic propagation of what the
// store p, s+8          ; ptr        slot holds (SCCP over the executable
// store 0, s+16         ; len        edges): `grow_one(s)` is the only
// c = load s                         code that may change `cap`, and it
// brif (icmp eq c, 2), grow, ok      only runs when `cap == len`, which
// grow: call grow_one(s)             the stored constants refute. Loads
// ok:  q = load s+8                  of the slot are then replaced by the
//      store x, q+8      ; q == p    values the slot provably holds: the
//                                    compares fold, `grow` dies.
// ```
//
// Soundness. The facts are "field `(off, ty)` of slot `ss` holds the
// current value of SSA value `v`" at a program point, computed as the
// greatest fixpoint over the edges found executable so far (an edge whose
// condition evaluates to a constant under the facts is not executable; the
// last round changes no block's facts, no edge and no load's value):
// the usual SCCP argument makes every runtime path follow executable
// edges, along which the facts hold. The slot address may only be used as
// a load/store address (with constant offsets) or as a call argument, so
// it is never stored, compared or merged; until it is handed to a call
// that may keep it (`escaped`) nothing but this function can name the
// slot. Afterwards every call that may write, every store through a
// pointer that is not a fresh allocation (`ret_fresh`: an object that is
// not the slot), every `memcpy`/`memset` and every synchronizing atomic
// clobbers all facts. A redefinition of `v` (loop) kills facts about `v`,
// and a load is only replaced by a `v` whose definition dominates it.

/// Largest function (blocks) the grow fold looks at.
const GROW_MAX_BLOCKS: usize = 1024;
/// Rounds of the grow fold fixpoint before giving up (no change).
const GROW_MAX_ROUNDS: usize = 64;
/// Slots per function the grow fold looks at.
const GROW_MAX_SLOTS: usize = 4;

#[derive(Clone, PartialEq, Eq, Default, Debug)]
struct SlotFacts {
    /// The slot address went to a call that may keep it.
    escaped: bool,
    /// `(offset, type, value)`: the field holds the current value of `value`.
    fields: SmallVec<[(i64, Type, Value); 8]>,
}

impl SlotFacts {
    fn meet(&mut self, o: &SlotFacts) {
        self.escaped |= o.escaped;
        self.fields.retain(|x| o.fields.contains(x));
    }
    fn kill_overlap(&mut self, off: i64, size: i64) {
        self.fields.retain(|&mut (o, t, _)| o + t.bytes() as i64 <= off || off + size <= o);
    }
    fn get(&self, off: i64, ty: Type) -> Option<Value> {
        self.fields.iter().find(|&&(o, t, _)| o == off && t == ty).map(|x| x.2)
    }
}

/// Folds the loads of escaping stack slots whose contents are provably
/// known (see above); returns whether anything changed.
fn fold_dead_grow(f: &mut Function, cx: &PassCtx) -> bool {
    if f.slots.is_empty() || f.layout.len() > GROW_MAX_BLOCKS || f.layout.len() < 2 {
        return false;
    }
    // Only functions that allocate: the payoff is the buffer.
    let has_alloc = f.layout_insts().any(|(_, i)| matches!(*f.inst(i), InstData::Call { callee, .. } if is_alloc_callee(cx.decls, callee).is_some()));
    if !has_alloc {
        return false;
    }
    // Candidate slots: their address is handed to a direct call.
    let mut cands: SmallVec<[StackSlot; GROW_MAX_SLOTS]> = SmallVec::new();
    {
        let mut slot_of: FxHashMap<Value, StackSlot> = Default::default();
        for (_, i) in f.layout_insts() {
            if let InstData::StackAddr { slot, .. } = *f.inst(i) {
                slot_of.insert(f.first_result(i), slot);
            }
        }
        if slot_of.is_empty() {
            return false;
        }
        for (_, i) in f.layout_insts() {
            if let InstData::Call { args, .. } = *f.inst(i) {
                for &a in f.list(args) {
                    let mut a = f.resolve(a);
                    for _ in 0..4 {
                        match f.value_inst_data(a) {
                            Some(&InstData::Binary { op: BinaryOp::Iadd, args: [x, y] }) if f.iconst_value(y).is_some() => a = f.resolve(x),
                            _ => break,
                        }
                    }
                    if let Some(&s) = slot_of.get(&a)
                        && !cands.contains(&s)
                        && cands.len() < GROW_MAX_SLOTS
                    {
                        cands.push(s);
                    }
                }
            }
        }
    }
    let mut changed = false;
    for ss in cands {
        changed |= fold_slot_loads(f, cx, ss);
    }
    if changed {
        resolve_aliases(f);
    }
    changed
}

/// Byte offset from the start of `ss` of every value derived from its
/// address by constant additions; `None` if the address is used otherwise
/// than as a load/store address or a call argument.
fn slot_offsets(f: &Function, ss: StackSlot) -> Option<FxHashMap<Value, i64>> {
    let mut off: FxHashMap<Value, i64> = Default::default();
    for (_, i) in f.layout_insts() {
        if let InstData::StackAddr { slot, offset } = *f.inst(i)
            && slot == ss
        {
            off.insert(f.first_result(i), offset as i64);
        }
    }
    // `iadd base, k` chains (any layout order).
    for _ in 0..8 {
        let mut grew = false;
        for (_, i) in f.layout_insts() {
            if let InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } = *f.inst(i) {
                let r = f.first_result(i);
                if off.contains_key(&r) {
                    continue;
                }
                let (x, y) = (f.resolve(x), f.resolve(y));
                let d = match (off.get(&x), off.get(&y)) {
                    (Some(&o), None) => f.iconst_value(y).and_then(|k| o.checked_add(k)),
                    (None, Some(&o)) => f.iconst_value(x).and_then(|k| o.checked_add(k)),
                    (None, None) => continue,
                    (Some(_), Some(_)) => return None,
                };
                off.insert(r, d?);
                grew = true;
            }
        }
        if !grew {
            break;
        }
    }
    let derived = |v: Value| off.contains_key(&f.resolve(v));
    for (_, i) in f.layout_insts() {
        let ok = match *f.inst(i) {
            InstData::StackAddr { .. } | InstData::Load { .. } => true,
            InstData::Store { value, .. } => !derived(value),
            InstData::MemOp { kind, args: [_, src, n] } => !derived(n) && !(kind == MemOpKind::Set && derived(src)),
            InstData::Call { .. } => true,
            InstData::Binary { op: BinaryOp::Iadd, .. } => true,
            _ => {
                let mut uses = false;
                f.for_each_arg(i, |v| uses |= derived(v));
                !uses
            }
        };
        if !ok {
            return None;
        }
        // An `iadd` of the address with a non-constant is a use too.
        if let InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } = *f.inst(i)
            && (derived(x) || derived(y))
            && !derived(f.first_result(i))
        {
            return None;
        }
    }
    Some(off)
}

/// The grow fold for one slot.
fn fold_slot_loads(f: &mut Function, cx: &PassCtx, ss: StackSlot) -> bool {
    let Some(off) = slot_offsets(f, ss) else { return false };
    let Some(entry) = f.entry_block() else { return false };
    let ana = crate::util::analyses_dom(f);
    let cfg = &ana.cfg;
    if !cfg.preds(entry).is_empty() {
        return false;
    }
    let dt = ana.dt();
    let rpo: Vec<Block> = dt.rpo.clone();
    let nb = f.blocks.len();
    let mut out: Vec<Option<SlotFacts>> = vec![None; nb];
    let mut exec_edges: rustc_hash::FxHashSet<(Block, Block)> = Default::default();
    // Per load: the value it provably reads (from its last visit).
    let mut loadval: FxHashMap<Inst, Option<Value>> = Default::default();
    let derived_off = |f: &Function, v: Value| off.get(&f.resolve(v)).copied();

    let mut converged = false;
    for _ in 0..GROW_MAX_ROUNDS {
        let mut round_changed = false;
        for &b in &rpo {
            let mut st = if b == entry {
                SlotFacts::default()
            } else {
                let mut acc: Option<SlotFacts> = None;
                for &p in cfg.preds(b) {
                    if !exec_edges.contains(&(p, b)) {
                        continue;
                    }
                    let Some(po) = out[p.index()].as_ref() else { continue };
                    match acc.as_mut() {
                        None => acc = Some(po.clone()),
                        Some(a) => a.meet(po),
                    }
                }
                match acc {
                    Some(a) => a,
                    None => continue, // not (yet) executable
                }
            };
            for &pv in f.block_params(b) {
                st.fields.retain(|x| x.2 != pv);
            }
            for &i in f.block_insts(b) {
                round_changed |= grow_transfer(f, cx, ss, &derived_off, &mut st, &mut loadval, i);
            }
            // Successors reached under the facts.
            if let Some(t) = f.terminator(b) {
                let taken: SmallVec<[Block; 4]> = match *f.inst(t) {
                    InstData::Brif { cond, then_dest, else_dest } => match grow_eval(f, &loadval, cond, 0) {
                        Some(k) if k != 0 => smallvec::smallvec![then_dest.block],
                        Some(_) => smallvec::smallvec![else_dest.block],
                        None => smallvec::smallvec![then_dest.block, else_dest.block],
                    },
                    _ => {
                        let mut v = SmallVec::new();
                        f.for_each_dest(t, |d| v.push(d.block));
                        v
                    }
                };
                for s in taken {
                    round_changed |= exec_edges.insert((b, s));
                }
            }
            if out[b.index()].as_ref() != Some(&st) {
                out[b.index()] = Some(st);
                round_changed = true;
            }
        }
        if !round_changed {
            converged = true;
            break;
        }
    }
    if !converged {
        return false;
    }

    // Rewrite the loads of executable blocks.
    let mut iblock: FxHashMap<Inst, (Block, usize)> = Default::default();
    for &b in &f.layout {
        for (k, &i) in f.block_insts(b).iter().enumerate() {
            iblock.insert(i, (b, k));
        }
    }
    let param_block = |f: &Function, v: Value| f.layout.iter().copied().find(|&b| f.block_params(b).contains(&v));
    let mut repl: SmallVec<[(Value, Value); 16]> = SmallVec::new();
    let mut consts: SmallVec<[(Value, Type, u128); 8]> = SmallVec::new();
    let mut ordered: Vec<(Inst, Value)> = loadval.iter().filter_map(|(&i, &v)| v.map(|v| (i, v))).collect();
    ordered.sort_unstable_by_key(|x| x.0.index());
    for (li, v) in ordered {
        let Some(&(lb, lk)) = iblock.get(&li) else { continue };
        if out[lb.index()].is_none() {
            continue;
        }
        let lr = f.first_result(li);
        let v = f.resolve(v);
        if v == lr || f.value_type(v) != f.value_type(lr) {
            continue;
        }
        if let Some((ty, bits)) = iconst_of(f, v) {
            consts.push((lr, ty, bits));
            continue;
        }
        let dominates = match f.value_inst(v) {
            Some(di) => match iblock.get(&di) {
                Some(&(db, dk)) => (db == lb && dk < lk) || (db != lb && dt.dominates(db, lb)),
                None => false,
            },
            None => param_block(f, v).is_some_and(|pb| pb == lb || dt.dominates(pb, lb)),
        };
        if dominates {
            repl.push((lr, v));
        }
    }
    drop(ana);
    if repl.is_empty() && consts.is_empty() {
        return false;
    }
    for (lr, v) in repl {
        f.replace_uses(lr, v);
    }
    for (lr, ty, bits) in consts {
        let Some((ci, cv)) = make_const(f, ty, bits) else { continue };
        f.blocks[entry.index()].insts.insert(0, ci);
        f.replace_uses(lr, cv);
    }
    true
}

/// Whether `v` (through `nonnull`, constant offsets and loads of known
/// values) is a fresh allocation: an object that is not any stack slot.
fn grow_fresh(f: &Function, cx: &PassCtx, loadval: &FxHashMap<Inst, Option<Value>>, mut v: Value) -> bool {
    for _ in 0..12 {
        v = f.resolve(v);
        let Some(i) = f.value_inst(v) else { return false };
        match *f.inst(i) {
            InstData::Unary { op: UnaryOp::NonNull, arg, .. } => v = arg,
            InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } => {
                if f.iconst_value(y).is_some() {
                    v = x;
                } else if f.iconst_value(x).is_some() {
                    v = y;
                } else {
                    return false;
                }
            }
            InstData::Load { .. } => match loadval.get(&i) {
                Some(&Some(k)) => v = k,
                _ => return false,
            },
            InstData::Call { callee, .. } => {
                return f.num_results(i) == 1
                    && (is_alloc_callee(cx.decls, callee).is_some()
                        || crate::fnattr::summary_of(cx, callee).is_some_and(|s| s.ret_fresh));
            }
            _ => return false,
        }
    }
    false
}

/// Integer value of `v` under the facts (constants, loads of known
/// values, compares of those).
fn grow_eval(f: &Function, loadval: &FxHashMap<Inst, Option<Value>>, v: Value, depth: u8) -> Option<u128> {
    if depth > 8 {
        return None;
    }
    let v = f.resolve(v);
    if let Some((_, k)) = iconst_of(f, v) {
        return Some(k);
    }
    let i = f.value_inst(v)?;
    match *f.inst(i) {
        InstData::Load { .. } => grow_eval(f, loadval, (*loadval.get(&i)?)?, depth + 1),
        InstData::Icmp { cc, args: [a, b] } => {
            let ty = f.value_type(a);
            if !ty.is_int() || ty.bits() > 64 {
                return None;
            }
            let x = grow_eval(f, loadval, a, depth + 1)?;
            let y = grow_eval(f, loadval, b, depth + 1)?;
            Some(crate::fold::icmp(cc, ty, x, y) as u128)
        }
        _ => None,
    }
}

/// Effect of instruction `i` on the facts about slot `ss`. Returns whether the
/// value `i` loads is another than at its last visit: branches and fresh
/// addresses in blocks visited before this one may have used that one.
fn grow_transfer(
    f: &Function,
    cx: &PassCtx,
    ss: StackSlot,
    derived_off: &dyn Fn(&Function, Value) -> Option<i64>,
    st: &mut SlotFacts,
    loadval: &mut FxHashMap<Inst, Option<Value>>,
    i: Inst,
) -> bool {
    let mut value_changed = false;
    match *f.inst(i) {
        InstData::Load { ty, flags, addr, offset } => {
            if let Some(o) = derived_off(f, addr) {
                let known = (!flags.contains(MemFlags::VOLATILE)).then(|| st.get(o + offset as i64, ty)).flatten();
                value_changed = loadval.insert(i, known) != Some(known);
            }
        }
        InstData::Store { flags, value, addr, offset } => {
            let vty = f.value_type(value);
            if let Some(o) = derived_off(f, addr) {
                let at = o + offset as i64;
                st.kill_overlap(at, vty.bytes() as i64);
                if !flags.contains(MemFlags::VOLATILE) {
                    st.fields.push((at, vty, f.resolve(value)));
                }
            } else if st.escaped && !grow_fresh(f, cx, loadval, addr) {
                st.fields.clear();
            }
        }
        InstData::MemOp { args: [dst, ..], .. } => {
            if derived_off(f, dst).is_some() || (st.escaped && !grow_fresh(f, cx, loadval, dst)) {
                st.fields.clear();
            }
        }
        InstData::Call { callee, args } => {
            let s = crate::fnattr::summary_of(cx, callee);
            let mut writes_slot = false;
            for (j, &a) in f.list(args).iter().enumerate() {
                if let Some(o) = derived_off(f, a) {
                    let keeps = !s.is_some_and(|s| s.arg_nocapture(j) && (!s.arg_null_tested(j) || o == 0));
                    st.escaped |= keeps;
                    writes_slot |= keeps || !s.is_some_and(|s| s.arg_readonly(j));
                }
            }
            if writes_slot || (st.escaped && !s.is_some_and(|s| s.no_write)) {
                st.fields.clear();
            }
        }
        InstData::Lifetime { slot, .. } if slot == ss => st.fields.clear(),
        ref d => {
            if st.escaped && (d.writes_memory() || d.is_sync_barrier()) {
                st.fields.clear();
            }
        }
    }
    for r in f.inst_results(i) {
        st.fields.retain(|x| x.2 != r);
    }
    value_changed
}

/// Whether `callee` is a promotable Rust allocator entry point; returns
/// `Some(true)` for `__rust_alloc_zeroed` and `Some(false)` for `__rust_alloc`.
fn is_alloc_callee(decls: &ModuleDecls, callee: FuncId) -> Option<bool> {
    if callee_is(decls, callee, "__rust_alloc") {
        Some(false)
    } else if callee_is(decls, callee, "__rust_alloc_zeroed") {
        Some(true)
    } else {
        None
    }
}

pub(crate) fn run_once(f: &mut Function, cx: &PassCtx) -> bool {
    let mut allocs = SmallVec::<[(Block, Inst); 4]>::new();
    let mut has_dealloc = false;
    for &b in &f.layout {
        for &i in f.block_insts(b) {
            let InstData::Call { callee, args } = *f.inst(i) else { continue };
            if args.len == 2 && f.num_results(i) == 1 && is_alloc_callee(cx.decls, callee).is_some() {
                allocs.push((b, i));
            } else if !has_dealloc && args.len == 3 && f.num_results(i) == 0 && callee_is(cx.decls, callee, "__rust_dealloc") {
                has_dealloc = true;
            }
        }
    }
    if allocs.is_empty() || !has_dealloc {
        return false;
    }
    let mut sc = H2S_SCRATCH.try_with(|s| std::mem::take(&mut *s.borrow_mut())).unwrap_or_default();
    let mut built = false;
    let mut has_incoming = false;
    let mut changed = false;
    for (ab, ai) in allocs {
        // A previous rewrite may have promoted this allocation in a group.
        if changed && !f.block_insts(ab).contains(&ai) {
            continue;
        }
        if !built {
            build_users(f, &mut sc);
            built = true;
            has_incoming = false;
        }
        if try_one(f, cx, &sc.users, &mut sc.incoming, &mut has_incoming, ab, ai) {
            changed = true;
            built = false;
        }
    }
    if sc.users.entries.capacity() > 1 << 16 {
        sc.users.entries = Vec::new();
    }
    if sc.users.head.capacity() <= 1 << 16 && sc.users.entries.capacity() <= 1 << 16 && sc.incoming.capacity() <= 1 << 16 {
        let _ = H2S_SCRATCH.try_with(|s| *s.borrow_mut() = sc);
    }
    changed
}

/// One promotable allocation site in a group: `(block, call, size, align, zeroed)`.
type AllocSite = (Block, Inst, Option<u128>, Option<u128>, bool);

/// Provenance of a pointer derived from the allocation group (Wave 27.1, Lean T9–T16).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Origin {
    /// Exact known signed constant byte offset from the allocation base.
    Exact(i64),
    /// Dynamic byte offset proven to lie in `[lo, hi]` with `0 <= lo <= hi <= size`
    /// for a single dominating allocation instance. When `guarded_body` is
    /// `Some((body_blk, body_hi))`, this value is a top-tested pointer IV that may
    /// reach `hi` (up to one-past-end `size`) at its header, and is proven `<= body_hi`
    /// only in blocks dominated by `body_blk`.
    Dynamic { lo: i64, hi: i64, guarded_body: Option<(Block, i64)> },
}

impl Origin {
    fn is_dynamic(self) -> bool {
        matches!(self, Origin::Dynamic { .. })
    }

    fn exact_offset(self) -> Option<i64> {
        match self {
            Origin::Exact(o) => Some(o),
            Origin::Dynamic { .. } => None,
        }
    }

    fn effective_bounds(self, use_blk: Block, dt: Option<&forge_ir::analysis::DomTree>) -> (i128, i128) {
        match self {
            Origin::Exact(o) => (o as i128, o as i128),
            Origin::Dynamic { lo, hi, guarded_body } => {
                if let Some((body_blk, body_hi)) = guarded_body
                    && dt.is_some_and(|d| d.dominates(body_blk, use_blk))
                {
                    (lo as i128, body_hi as i128)
                } else {
                    (lo as i128, hi as i128)
                }
            }
        }
    }

    fn header_bounds(self) -> (i128, i128) {
        match self {
            Origin::Exact(o) => (o as i128, o as i128),
            Origin::Dynamic { lo, hi, .. } => (lo as i128, hi as i128),
        }
    }
}

fn strip_nonnull_h2s(f: &Function, mut v: Value) -> Value {
    for _ in 0..8 {
        v = f.resolve(v);
        if let Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) = f.value_inst_data(v) {
            v = arg;
        } else {
            break;
        }
    }
    v
}

fn swap_cc_h2s(cc: IntCC) -> IntCC {
    match cc {
        IntCC::Eq => IntCC::Eq,
        IntCC::Ne => IntCC::Ne,
        IntCC::Ult => IntCC::Ugt,
        IntCC::Ule => IntCC::Uge,
        IntCC::Ugt => IntCC::Ult,
        IntCC::Uge => IntCC::Ule,
        IntCC::Slt => IntCC::Sgt,
        IntCC::Sle => IntCC::Sge,
        IntCC::Sgt => IntCC::Slt,
        IntCC::Sge => IntCC::Sle,
    }
}

/// Checks if `val` computes `base + stride` with `1 <= stride <= 64` (unwrapping `NonNull`).
fn match_pos_stride(f: &Function, val: Value, base: Value, ty: Type) -> Option<i64> {
    let val = strip_nonnull_h2s(f, val);
    let inst = f.value_inst(val)?;
    let InstData::Binary { op: BinaryOp::Iadd, args: [a, b] } = *f.inst(inst) else {
        return None;
    };
    let (a, b) = (strip_nonnull_h2s(f, a), strip_nonnull_h2s(f, b));
    if a == base
        && let Some((kt, k)) = iconst_of(f, b)
        && kt == ty
        && (1..=64).contains(&k)
    {
        return Some(k as i64);
    }
    if b == base
        && let Some((kt, k)) = iconst_of(f, a)
        && kt == ty
        && (1..=64).contains(&k)
    {
        return Some(k as i64);
    }
    None
}

/// Evaluates a proven unsigned integer byte-offset range `[lo, hi] ⊆ [0, max_sz]`
/// at `use_blk` (Lean Wave 27 T9–T12: `band`, `urem`, scaled index, guarded loop IV).
#[allow(clippy::too_many_arguments)]
fn eval_dyn_int_range(
    f: &Function,
    v: Value,
    use_blk: Block,
    max_sz: i64,
    cfg: &forge_ir::analysis::Cfg,
    dt: &forge_ir::analysis::DomTree,
    incoming: &crate::util::IncomingEdges,
    iblock: &[Block],
    depth: u8,
) -> Option<(i64, i64)> {
    if depth > 8 {
        return None;
    }
    let v = f.resolve(v);
    let v_ty = f.value_type(v);
    let ty_max: i128 = match v_ty {
        Type::I8 => u8::MAX as i128,
        Type::I16 => u16::MAX as i128,
        Type::I32 => u32::MAX as i128,
        Type::I64 => i64::MAX as i128,
        _ => return None,
    };
    let cap: i64 = (max_sz as i128).min(ty_max) as i64;
    if let Some((_, k)) = iconst_of(f, v) {
        let k = i64::try_from(k).ok()?;
        return (0..=cap).contains(&k).then_some((k, k));
    }
    let Some(inst) = f.value_inst(v) else {
        // Check if `v` is a guarded constant-stride loop index IV block parameter.
        return eval_guarded_index_iv(f, v, use_blk, cap, cfg, dt, incoming, iblock);
    };
    match *f.inst(inst) {
        InstData::Binary { op: BinaryOp::Band, args: [a, b] } => {
            // Lean T9: `(x & mask) <= mask`.
            for c in [a, b] {
                if let Some((_, k)) = iconst_of(f, c)
                    && let Ok(ki) = i64::try_from(k)
                    && (0..=cap).contains(&ki)
                {
                    return Some((0, ki));
                }
            }
            None
        }
        InstData::Binary { op: BinaryOp::Urem, args: [_, b] } => {
            // Lean T10: `0 < d => (x % d) <= d - 1`.
            let (_, d) = iconst_of(f, b)?;
            let di = i64::try_from(d).ok()?;
            (di > 0 && di - 1 <= cap).then_some((0, di - 1))
        }
        InstData::Unary { op: UnaryOp::Uext, arg, .. } => {
            let arg = f.resolve(arg);
            if let Some(r) = eval_dyn_int_range(f, arg, use_blk, cap, cfg, dt, incoming, iblock, depth + 1) {
                return Some(r);
            }
            let src_ty = f.value_type(arg);
            if src_ty == Type::I8 && 255 <= cap {
                return Some((0, 255));
            }
            None
        }
        InstData::Binary { op: BinaryOp::Ishl, args: [a, sh] } => {
            // Lean T11: checked scaling `lo << sh .. hi << sh` without intermediate width wrap.
            let (_, s) = iconst_of(f, sh)?;
            if s > 6 || s >= v_ty.bits() as u128 {
                return None;
            }
            let shift = s as u32;
            let (lo, hi) = eval_dyn_int_range(f, a, use_blk, cap, cfg, dt, incoming, iblock, depth + 1)?;
            let nlo = (lo as i128).checked_shl(shift)?;
            let nhi = (hi as i128).checked_shl(shift)?;
            (nlo >= 0 && nhi <= cap as i128).then_some((nlo as i64, nhi as i64))
        }
        InstData::Binary { op: BinaryOp::Imul, args: [a, b] } => {
            // Lean T11: checked scaling `lo * s .. hi * s` without intermediate width wrap.
            let (x, sc) = if let Some((_, k)) = iconst_of(f, b) {
                (a, k)
            } else {
                let (_, k) = iconst_of(f, a)?;
                (b, k)
            };
            if sc == 0 || sc > 64 {
                return None;
            }
            let (lo, hi) = eval_dyn_int_range(f, x, use_blk, cap, cfg, dt, incoming, iblock, depth + 1)?;
            let nlo = (lo as i128).checked_mul(sc as i128)?;
            let nhi = (hi as i128).checked_mul(sc as i128)?;
            (nlo >= 0 && nhi <= cap as i128).then_some((nlo as i64, nhi as i64))
        }
        InstData::Binary { op: BinaryOp::Iadd, args: [a, b] } => {
            let (x, c) = if let Some(k) = f.iconst_value(b) {
                (a, k)
            } else {
                let k = f.iconst_value(a)?;
                (b, k)
            };
            if (c as i128).unsigned_abs() > ty_max as u128 {
                return None;
            }
            let (lo, hi) = eval_dyn_int_range(f, x, use_blk, cap, cfg, dt, incoming, iblock, depth + 1)?;
            let nlo = (lo as i128).checked_add(c as i128)?;
            let nhi = (hi as i128).checked_add(c as i128)?;
            (nlo >= 0 && nhi <= cap as i128).then_some((nlo as i64, nhi as i64))
        }
        InstData::Select { args: [a, b], .. } => {
            let (lo1, hi1) = eval_dyn_int_range(f, a, use_blk, cap, cfg, dt, incoming, iblock, depth + 1)?;
            let (lo2, hi2) = eval_dyn_int_range(f, b, use_blk, cap, cfg, dt, incoming, iblock, depth + 1)?;
            Some((lo1.min(lo2), hi1.max(hi2)))
        }
        _ => None,
    }
}

/// Checks if `pv` is a guarded constant-stride loop index IV `c0, c0+stride, ... < end_c`
/// (top-tested or bottom-tested, Lean Wave 27 T11–T12) dominating `use_blk`.
#[allow(clippy::too_many_arguments)]
fn eval_guarded_index_iv(
    f: &Function,
    pv: Value,
    use_blk: Block,
    max_sz: i64,
    cfg: &forge_ir::analysis::Cfg,
    dt: &forge_ir::analysis::DomTree,
    incoming: &crate::util::IncomingEdges,
    iblock: &[Block],
) -> Option<(i64, i64)> {
    let ty = f.value_type(pv);
    if !matches!(ty, Type::I32 | Type::I64) {
        return None;
    }
    // Locate the block defining parameter `pv`.
    let (hdr, p_idx) = f.layout.iter().find_map(|&b| {
        f.block_params(b).iter().position(|&v| v == pv).map(|idx| (b, idx))
    })?;
    if !dt.dominates(hdr, use_blk) {
        return None;
    }
    let inc = &incoming[hdr.index()];
    if inc.len() != 2 {
        return None;
    }
    let mut entry_init: Option<i64> = None;
    let mut back_info: Option<(Block, Inst, Value, i64)> = None;
    for &(t, e) in inc {
        let src_b = iblock[t.index()];
        if src_b == Block::INVALID {
            return None;
        }
        let arg = f.resolve(f.list(edge(f, t, e as usize).args)[p_idx]);
        if dt.dominates(hdr, src_b) {
            let stride = match_pos_stride(f, arg, pv, ty)?;
            if back_info.is_some() {
                return None;
            }
            back_info = Some((src_b, t, arg, stride));
        } else {
            let (kt, k) = iconst_of(f, arg)?;
            if kt != ty {
                return None;
            }
            let ki = i64::try_from(k).ok()?;
            if ki < 0 || ki >= max_sz || entry_init.is_some() {
                return None;
            }
            entry_init = Some(ki);
        }
    }
    let (c0, (latch, back_term, next_v, stride)) = (entry_init?, back_info?);

    // Helper: parse `cmp_v <u end_c`, `cmp_v <=u end_c - 1`, or `cmp_v != end_c` (with divisibility).
    let match_end = |cond: Value, cmp_v: Value, cont_on_true: bool| -> Option<i64> {
        let ci = f.value_inst(f.resolve(cond))?;
        let InstData::Icmp { cc, args: [a, b] } = *f.inst(ci) else { return None };
        let (a, b) = (f.resolve(a), f.resolve(b));
        let (cc, end_raw) = if a == cmp_v {
            (cc, b)
        } else if b == cmp_v {
            (swap_cc_h2s(cc), a)
        } else {
            return None;
        };
        let (kt, k) = iconst_of(f, end_raw)?;
        if kt != ty {
            return None;
        }
        let end_val = i64::try_from(k).ok()?;
        let eff_cc = if cont_on_true {
            cc
        } else {
            match cc {
                IntCC::Eq => IntCC::Ne,
                IntCC::Ne => IntCC::Eq,
                IntCC::Ult => IntCC::Uge,
                IntCC::Ule => IntCC::Ugt,
                IntCC::Ugt => IntCC::Ule,
                IntCC::Uge => IntCC::Ult,
                _ => return None,
            }
        };
        let excl_end = match eff_cc {
            IntCC::Ult => end_val,
            IntCC::Ule => end_val.checked_add(1)?,
            IntCC::Ne => {
                if end_val <= c0 || (end_val - c0) % stride != 0 {
                    return None;
                }
                end_val
            }
            _ => return None,
        };
        if excl_end <= c0 || excl_end > max_sz {
            return None;
        }
        let body_hi = c0 + ((excl_end - 1 - c0) / stride) * stride;
        // Require nonwrapping next step `body_hi + stride <= max_sz` (also keeps inductive closure tight).
        let hdr_hi = body_hi.checked_add(stride)?;
        (hdr_hi <= max_sz).then_some(body_hi)
    };

    // Case 1: Top-tested at `hdr` (`hdr` branches to distinct `cont_blk` dominating
    // BOTH `use_blk` AND the backedge source `latch`, establishing inductive closure).
    if let Some(ht) = f.terminator(hdr)
        && let InstData::Brif { cond, then_dest, else_dest } = *f.inst(ht)
        && then_dest.block != else_dest.block
    {
        for (cont_blk, cont_on_true) in [(then_dest.block, true), (else_dest.block, false)] {
            if cfg.preds(cont_blk) == [hdr]
                && dt.dominates(cont_blk, latch)
                && dt.dominates(cont_blk, use_blk)
                && let Some(body_hi) = match_end(cond, pv, cont_on_true)
            {
                return Some((c0, body_hi));
            }
        }
    }

    // Case 2: Bottom-tested at `latch` (`latch` branches back to `hdr` on `next_v < end_c`).
    if let InstData::Brif { cond, then_dest, else_dest } = *f.inst(back_term) {
        let cont_on_true = if then_dest.block == hdr && else_dest.block != hdr {
            Some(true)
        } else if else_dest.block == hdr && then_dest.block != hdr {
            Some(false)
        } else {
            None
        };
        if let Some(cot) = cont_on_true
            && let Some(body_hi) = match_end(cond, next_v, cot)
        {
            return Some((c0, body_hi));
        }
    }
    None
}

/// Checks if a block parameter `(pv, hdr, p_idx)` is a bounded loop-carried pointer IV
/// for a single allocation (`0 <= c0 < end_off <= max_sz`, positive stride, nonwrapping,
/// Lean Wave 27 T12). Returns `Some(Origin::Dynamic { .. })` when proven.
#[allow(clippy::too_many_arguments)]
fn try_match_ptr_iv(
    f: &Function,
    pv: Value,
    hdr: Block,
    p_idx: usize,
    max_sz: i64,
    ty: Type,
    set: &FxHashMap<Value, Origin>,
    cfg: &forge_ir::analysis::Cfg,
    dt: &forge_ir::analysis::DomTree,
    incoming: &crate::util::IncomingEdges,
    iblock: &[Block],
) -> Option<Origin> {
    let inc = &incoming[hdr.index()];
    if inc.len() != 2 {
        return None;
    }
    let mut entry_off: Option<i64> = None;
    let mut back_info: Option<(Block, Inst, Value, i64)> = None;
    for &(t, e) in inc {
        let src_b = iblock[t.index()];
        if src_b == Block::INVALID {
            return None;
        }
        let arg = f.resolve(f.list(edge(f, t, e as usize).args)[p_idx]);
        if dt.dominates(hdr, src_b) {
            let stride = match_pos_stride(f, arg, pv, ty)?;
            if back_info.is_some() {
                return None;
            }
            back_info = Some((src_b, t, arg, stride));
        } else {
            let Some(Origin::Exact(c0)) = set.get(&arg).copied() else {
                return None;
            };
            if c0 < 0 || c0 >= max_sz || entry_off.is_some() {
                return None;
            }
            entry_off = Some(c0);
        }
    }
    let (c0, (latch, back_term, next_v, stride)) = (entry_off?, back_info?);

    // Match `cmp_v <u end_ptr` or `cmp_v != end_ptr` where `end_ptr` has `Origin::Exact(end_off)`.
    let match_ptr_end = |cond: Value, cmp_v: Value, cont_on_true: bool| -> Option<(i64, i64)> {
        let ci = f.value_inst(f.resolve(cond))?;
        let InstData::Icmp { cc, args: [a, b] } = *f.inst(ci) else { return None };
        let (a, b) = (strip_nonnull_h2s(f, a), strip_nonnull_h2s(f, b));
        let cmp_clean = strip_nonnull_h2s(f, cmp_v);
        let (cc, end_v) = if a == cmp_clean {
            (cc, b)
        } else if b == cmp_clean {
            (swap_cc_h2s(cc), a)
        } else {
            return None;
        };
        let Origin::Exact(end_off) = set.get(&end_v).copied()? else {
            return None;
        };
        let eff_cc = if cont_on_true {
            cc
        } else {
            match cc {
                IntCC::Eq => IntCC::Ne,
                IntCC::Ne => IntCC::Eq,
                IntCC::Ult => IntCC::Uge,
                IntCC::Ule => IntCC::Ugt,
                IntCC::Ugt => IntCC::Ule,
                IntCC::Uge => IntCC::Ult,
                _ => return None,
            }
        };
        let excl_end = match eff_cc {
            IntCC::Ult => end_off,
            IntCC::Ne => {
                if end_off <= c0 || (end_off - c0) % stride != 0 {
                    return None;
                }
                end_off
            }
            _ => return None,
        };
        if excl_end <= c0 || excl_end > max_sz {
            return None;
        }
        let body_hi = c0 + ((excl_end - 1 - c0) / stride) * stride;
        let hdr_hi = body_hi.checked_add(stride)?;
        (hdr_hi <= max_sz).then_some((body_hi, hdr_hi))
    };

    // Case 1: Top-tested at `hdr`: `cont_blk` must be distinct from the exit target
    // and dominate the backedge source `latch` (inductive closure, Astra 6 P0-1).
    if let Some(ht) = f.terminator(hdr)
        && let InstData::Brif { cond, then_dest, else_dest } = *f.inst(ht)
        && then_dest.block != else_dest.block
    {
        for (cont_blk, cont_on_true) in [(then_dest.block, true), (else_dest.block, false)] {
            if cfg.preds(cont_blk) == [hdr]
                && dt.dominates(cont_blk, latch)
                && let Some((body_hi, hdr_hi)) = match_ptr_end(cond, pv, cont_on_true)
            {
                return Some(Origin::Dynamic { lo: c0, hi: hdr_hi, guarded_body: Some((cont_blk, body_hi)) });
            }
        }
    }

    // Case 2: Bottom-tested at `latch`: backedge runs only when `next_v < end_ptr`,
    // so `pv` at `hdr` always satisfies `c0 <= pv <= body_hi` (while `next_v <= hdr_hi`).
    if let InstData::Brif { cond, then_dest, else_dest } = *f.inst(back_term) {
        let cont_on_true = if then_dest.block == hdr && else_dest.block != hdr {
            Some(true)
        } else if else_dest.block == hdr && then_dest.block != hdr {
            Some(false)
        } else {
            None
        };
        if let Some(cot) = cont_on_true
            && let Some((body_hi, _hdr_hi)) = match_ptr_end(cond, next_v, cot)
        {
            return Some(Origin::Dynamic { lo: c0, hi: body_hi, guarded_body: None });
        }
    }
    None
}

fn try_one(f: &mut Function, cx: &PassCtx, us: &Users, incoming: &mut crate::util::IncomingEdges, has_incoming: &mut bool, ab: Block, ai: Inst) -> bool {
    let decls = cx.decls;
    let InstData::Call { callee, args } = *f.inst(ai) else { return false };
    let Some(ai_zeroed) = is_alloc_callee(decls, callee) else { return false };
    let aargs: SmallVec<[Value; 2]> = f.list(args).iter().map(|&v| f.resolve(v)).collect();
    if aargs.len() != 2 || f.num_results(ai) != 1 {
        return false;
    }
    let p = f.first_result(ai);
    let ty = f.value_type(p);
    let ptr_ty = if f.ptr_32 { Type::I32 } else { Type::I64 };
    let ai_size = iconst_of(f, aargs[0]).map(|(_, s)| s);
    let ai_align = iconst_of(f, aargs[1]).map(|(_, a)| a);
    // Dynamic-offset promotion requires a single constant-layout allocation `<= MAX_ONE`.
    let dyn_size: Option<i64> = if ty == ptr_ty
        && let (Some(s), Some(a)) = (ai_size, ai_align)
        && s > 0
        && s <= MAX_ONE as u128
        && a <= 16
        && a.is_power_of_two()
    {
        Some(s as i64)
    } else {
        None
    };

    let mut group: Vec<AllocSite> = vec![(ab, ai, ai_size, ai_align, ai_zeroed)];
    // `all_params` tracks EVERY block param in `set` for exclusivity liveness;
    // `exact_params` tracks ONLY exact-offset params that can be replaced with `StackAddr`
    // and removed from block param lists.
    let mut all_params: Vec<(Value, Block)> = Vec::new();
    let mut exact_params: Vec<(Value, Block)> = Vec::new();
    // Some param also holds a constant (the dangling pointer of an empty
    // `String`): fine for an allocation that is removed, not for a slot.
    let mut const_merge = false;
    // Wave 32 (Lean T1.1, N1.1–N1.2): the const-merged params `(pv, block,
    // index)` and their constant, when every merged constant is one
    // dangling sentinel `1 <= D <= 16` (`None` once that fails).
    let mut cm_params: Vec<(Value, Block, usize)> = Vec::new();
    let mut cm_const: Option<Option<u128>> = None;
    let mut has_dynamic = false;
    // Lazily computed CFG/DomTree/iblock only when dynamic analysis is needed.
    let mut lazy_ana: Option<(std::rc::Rc<crate::util::Analyses>, Vec<Block>)> = None;
    let ensure_ana = |f: &Function,
                      lazy_ana: &mut Option<(std::rc::Rc<crate::util::Analyses>, Vec<Block>)>,
                      incoming: &mut crate::util::IncomingEdges,
                      has_incoming: &mut bool| {
        if !*has_incoming {
            incoming_edges_with_args_into(f, incoming);
            *has_incoming = true;
        }
        if lazy_ana.is_none() {
            let ana = crate::util::analyses_dom(f);
            let mut iblock = vec![Block::INVALID; f.insts.len()];
            for &b in &f.layout {
                for &i in f.block_insts(b) {
                    iblock[i.index()] = b;
                }
            }
            *lazy_ana = Some((ana, iblock));
        }
    };

    // The pointer set, with exact or bounded dynamic offset provenance from `p`.
    let mut set: FxHashMap<Value, Origin> = Default::default();
    set.insert(p, Origin::Exact(0));
    let mut work: Vec<Value> = vec![p];
    let mut cand: Vec<(Value, Block, usize)> = Vec::new();
    loop {
        while let Some(v) = work.pop() {
            let orig = set[&v];
            for (ib, i) in us.get(v) {
                match *f.inst(i) {
                    InstData::Unary { op: UnaryOp::NonNull, .. } => {
                        let r = f.first_result(i);
                        let derived = match orig {
                            Origin::Exact(o) => Origin::Exact(o),
                            Origin::Dynamic { lo, hi, guarded_body } => {
                                if let Some((body_blk, body_hi)) = guarded_body {
                                    ensure_ana(f, &mut lazy_ana, incoming, has_incoming);
                                    let dt = lazy_ana.as_ref().unwrap().0.dt();
                                    if dt.dominates(body_blk, ib) {
                                        Origin::Dynamic { lo, hi: body_hi, guarded_body: None }
                                    } else {
                                        Origin::Dynamic { lo, hi, guarded_body }
                                    }
                                } else {
                                    Origin::Dynamic { lo, hi, guarded_body: None }
                                }
                            }
                        };
                        if set.insert(r, derived).is_none() {
                            work.push(r);
                        }
                    }
                    InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } => {
                        let (x, y) = (f.resolve(x), f.resolve(y));
                        let other = if x == v { y } else { x };
                        let r = f.first_result(i);
                        if let Some(k) = f.iconst_value(other) {
                            let derived = match orig {
                                Origin::Exact(off) => {
                                    let Some(o) = off.checked_add(k) else { return false };
                                    Origin::Exact(o)
                                }
                                Origin::Dynamic { .. } => {
                                    let Some(max_sz) = dyn_size else { return false };
                                    ensure_ana(f, &mut lazy_ana, incoming, has_incoming);
                                    let dt = lazy_ana.as_ref().unwrap().0.dt();
                                    let (blo, bhi) = orig.effective_bounds(ib, Some(dt));
                                    let Some(nlo) = blo.checked_add(k as i128) else { return false };
                                    let Some(nhi) = bhi.checked_add(k as i128) else { return false };
                                    if nlo < 0 || nhi > max_sz as i128 {
                                        return false;
                                    }
                                    Origin::Dynamic { lo: nlo as i64, hi: nhi as i64, guarded_body: None }
                                }
                            };
                            if set.insert(r, derived).is_none() {
                                work.push(r);
                            }
                        } else {
                            // Dynamic offset addition: `p + dyn_off` (Wave 27.1, Lean T9–T11).
                            let Some(max_sz) = dyn_size else { return false };
                            if group.len() > 1 || const_merge {
                                return false;
                            }
                            ensure_ana(f, &mut lazy_ana, incoming, has_incoming);
                            let (ana, iblock) = lazy_ana.as_ref().unwrap();
                            let dt = ana.dt();
                            let Some((dlo, dhi)) =
                                eval_dyn_int_range(f, other, ib, max_sz, &ana.cfg, dt, incoming, iblock, 0)
                            else {
                                return false;
                            };
                            let (blo, bhi) = orig.effective_bounds(ib, Some(dt));
                            let Some(nlo) = blo.checked_add(dlo as i128) else { return false };
                            let Some(nhi) = bhi.checked_add(dhi as i128) else { return false };
                            if nlo < 0 || nhi > max_sz as i128 {
                                return false;
                            }
                            has_dynamic = true;
                            let derived = Origin::Dynamic { lo: nlo as i64, hi: nhi as i64, guarded_body: None };
                            if set.insert(r, derived).is_none() {
                                work.push(r);
                            }
                        }
                    }
                    ref d if d.is_terminator() => {
                        for e in 0..num_edges(f, i) {
                            let bc = edge(f, i, e);
                            for (k, &a) in f.list(bc.args).iter().enumerate() {
                                if f.resolve(a) == v {
                                    let pv = f.block_params(bc.block)[k];
                                    if !set.contains_key(&pv) && !cand.iter().any(|c| c.0 == pv) {
                                        cand.push((pv, bc.block, k));
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        let mut grew = false;
        if !cand.is_empty() && !*has_incoming {
            incoming_edges_with_args_into(f, incoming);
            *has_incoming = true;
        }
        cand.retain(|&(pv, b, k)| {
            // 1. Existing exact-offset merge (all incoming values have the same exact offset,
            //    or constant for unread `const_merge`).
            let mut off: Option<i64> = None;
            let mut with_const = false;
            let mut consts: SmallVec<[u128; 2]> = SmallVec::new();
            let exact_ok = incoming[b.index()].iter().all(|&(t, e)| {
                let a = f.resolve(f.list(edge(f, t, e as usize).args)[k]);
                if a == pv {
                    return true;
                }
                match set.get(&a).copied() {
                    Some(Origin::Exact(o)) if off.is_none_or(|x| x == o) => {
                        off = Some(o);
                        true
                    }
                    Some(_) => false,
                    None => {
                        let k = iconst_of(f, a);
                        if let Some((_, kv)) = k {
                            consts.push(kv);
                        }
                        with_const |= k.is_some();
                        k.is_some()
                    }
                }
            });
            if exact_ok && let Some(o) = off && i32::try_from(o).is_ok() && (!has_dynamic || !with_const) {
                const_merge |= with_const;
                if with_const {
                    cm_params.push((pv, b, k));
                    let d = consts[0];
                    let one = consts.iter().all(|&c| c == d) && (1..=16).contains(&d);
                    cm_const = match cm_const {
                        None if one => Some(Some(d)),
                        Some(Some(x)) if one && x == d => Some(Some(d)),
                        _ => Some(None),
                    };
                }
                set.insert(pv, Origin::Exact(o));
                all_params.push((pv, b));
                exact_params.push((pv, b));
                work.push(pv);
                grew = true;
                return false;
            }

            // 2. Wave 27.1: Dynamic pointer IV or acyclic dynamic interval merge
            //    (single dominating allocation, no constant merges, Lean T12).
            if let Some(max_sz) = dyn_size
                && group.len() == 1
                && !const_merge
            {
                ensure_ana(f, &mut lazy_ana, incoming, has_incoming);
                let (ana, iblock) = lazy_ana.as_ref().unwrap();
                let dt = ana.dt();
                if let Some(iv_orig) =
                    try_match_ptr_iv(f, pv, b, k, max_sz, ty, &set, &ana.cfg, dt, incoming, iblock)
                {
                    has_dynamic = true;
                    set.insert(pv, iv_orig);
                    all_params.push((pv, b));
                    work.push(pv);
                    grew = true;
                    return false;
                }
                // Acyclic dynamic merge: every incoming edge is already settled in `set`
                // with `0 <= lo <= hi <= max_sz` (no self-loop, no constants, no unresolved edges).
                let mut mlo = i128::MAX;
                let mut mhi = i128::MIN;
                let mut all_settled = !incoming[b.index()].is_empty();
                for &(t, e) in &incoming[b.index()] {
                    let src_b = iblock[t.index()];
                    let a = f.resolve(f.list(edge(f, t, e as usize).args)[k]);
                    if a == pv || src_b == Block::INVALID {
                        all_settled = false;
                        break;
                    }
                    let Some(ao) = set.get(&a).copied() else {
                        all_settled = false;
                        break;
                    };
                    let (alo, ahi) = ao.effective_bounds(src_b, Some(dt));
                    if alo < 0 || ahi > max_sz as i128 {
                        all_settled = false;
                        break;
                    }
                    mlo = mlo.min(alo);
                    mhi = mhi.max(ahi);
                }
                if all_settled && mlo <= mhi {
                    has_dynamic = true;
                    set.insert(pv, Origin::Dynamic { lo: mlo as i64, hi: mhi as i64, guarded_body: None });
                    all_params.push((pv, b));
                    work.push(pv);
                    grew = true;
                    return false;
                }
            }
            true
        });
        if !grew && !has_dynamic {
            // A param also fed by another allocation: that one joins (exact path only).
            for &(pv, b, k) in &cand {
                for &(t, e) in &incoming[b.index()] {
                    let mut a = f.resolve(f.list(edge(f, t, e as usize).args)[k]);
                    if a == pv || set.contains_key(&a) {
                        continue;
                    }
                    let root = loop {
                        match f.value_inst_data(a) {
                            Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) => a = f.resolve(arg),
                            Some(&InstData::Call { callee, args })
                                if is_alloc_callee(decls, callee).is_some() && f.list(args).len() == 2 =>
                            {
                                break Some(a);
                            }
                            _ => break None,
                        }
                    };
                    let Some(root) = root else { return false };
                    if set.contains_key(&root) {
                        // Reached through a view of it that is not in the set yet.
                        continue;
                    }
                    let ri = f.value_inst(root).unwrap();
                    let Some(rb) = f.layout.iter().copied().find(|&x| f.block_insts(x).contains(&ri)) else { return false };
                    let InstData::Call { callee: rcallee, args } = *f.inst(ri) else { unreachable!() };
                    let Some(r_zeroed) = is_alloc_callee(decls, rcallee) else { return false };
                    let (sz, al) = (f.list(args)[0], f.list(args)[1]);
                    if group.len() >= 4 || f.num_results(ri) != 1 {
                        return false;
                    }
                    group.push((rb, ri, iconst_of(f, sz).map(|(_, s)| s), iconst_of(f, al).map(|(_, a)| a), r_zeroed));
                    set.insert(root, Origin::Exact(0));
                    work.push(root);
                    grew = true;
                }
            }
        }
        if !grew {
            break;
        }
    }
    // The common size and alignment, if there is one.
    let size = group[0].2.filter(|_| group.iter().all(|g| g.2 == group[0].2));
    let align = group[0].3.filter(|_| group.iter().all(|g| g.3 == group[0].3));
    if !cand.is_empty() {
        // Merged with another pointer somewhere.
        return false;
    }
    if has_dynamic && (group.len() != 1 || const_merge || dyn_size.is_none()) {
        return false;
    }
    // Wave 32 (Lean T1.4): a single allocation of a dynamic size proven to
    // be at most `hi <= MAX_ONE` bytes gets a slot of `hi` bytes. Accesses are
    // checked against `hi`; its deallocations must name the same size value.
    let dyn_alloc: Option<(Value, i64)> = if size.is_none()
        && group.len() == 1
        && ai_size.is_none()
        && !has_dynamic
        && !const_merge
        && ty == ptr_ty
        && f.value_type(aargs[0]) == ptr_ty
        && ai_align.is_some_and(|a| a <= 16 && a.is_power_of_two())
    {
        ensure_ana(f, &mut lazy_ana, incoming, has_incoming);
        let (ana, iblock) = lazy_ana.as_ref().unwrap();
        eval_dyn_int_range(f, aargs[0], ab, MAX_ONE as i64, &ana.cfg, ana.dt(), incoming, iblock, 0)
            .filter(|&(_, hi)| hi > 0)
            .map(|(_, hi)| (aargs[0], hi))
    } else {
        None
    };
    let size = size.or(dyn_alloc.map(|(_, hi)| hi as u128));
    let mut dyn_dealloc_mismatch = false;

    // Classify every use.
    let in_set = |f: &Function, v: Value| set.contains_key(&f.resolve(v));
    let orig_of = |f: &Function, v: Value| set.get(&f.resolve(v)).copied();
    let exact_of = |f: &Function, v: Value| orig_of(f, v).and_then(Origin::exact_offset);
    let dt_opt = lazy_ana.as_ref().map(|(a, _)| a.dt());
    let interval_in_bounds = |orig: Origin, use_blk: Block, disp: i64, width: u64| -> bool {
        let (blo, bhi) = orig.effective_bounds(use_blk, dt_opt);
        let Some(lo_byte) = blo.checked_add(disp as i128) else { return false };
        let Some(hi_byte) = bhi.checked_add(disp as i128).and_then(|x| x.checked_add(width as i128)) else {
            return false;
        };
        if orig.is_dynamic() {
            let Some(s) = size else { return false };
            blo >= 0 && lo_byte >= 0 && hi_byte <= s as i128
        } else {
            size.is_none_or(|s| lo_byte >= 0 && hi_byte <= s as i128)
        }
    };

    let mut read = false;
    let mut nonnull_off_nonzero = false;
    let mut nonnull_oob = false;
    let mut has_same_inst_cmp = false;
    let mut has_ordered_cmp = false;
    let mut has_sentinel_cmp = false;
    let mut writes: Vec<(Block, Inst)> = Vec::new();
    let mut deallocs: Vec<(Block, Inst)> = Vec::new();
    let mut seen: Vec<(Block, Inst)> = Vec::new();
    for v in set.keys() {
        for u in us.get(*v) {
            if !seen.contains(&u) {
                seen.push(u);
            }
        }
    }
    // (Hash order above: sort for determinism of the removal order.)
    seen.sort_unstable_by_key(|&(b, i)| (b.index(), i.index()));

    // For dynamic-offset promotion, verify the single allocation `(ab, ai)` strictly
    // dominates EVERY use (including intra-block instruction order, Astra 6 guard).
    if has_dynamic {
        let dt = dt_opt.unwrap();
        let alloc_pos = f.block_insts(ab).iter().position(|&x| x == ai).unwrap();
        for &(ub, ui) in &seen {
            if ub == ab {
                let Some(upos) = f.block_insts(ub).iter().position(|&x| x == ui) else { return false };
                if upos <= alloc_pos {
                    return false;
                }
            } else if !dt.dominates(ab, ub) {
                return false;
            }
        }
    }

    for &(b, i) in &seen {
        if group.iter().any(|g| g.1 == i) {
            return false;
        }
        match *f.inst(i) {
            InstData::Unary { op: UnaryOp::NonNull, arg, .. } => {
                if exact_of(f, arg) != Some(0) {
                    nonnull_off_nonzero = true;
                }
                // On real-slot promotion, every in-bounds `[0, size]` offset on a
                // nonwrapping stack slot is guaranteed non-null (Lean T15b), whereas
                // negative or past-end offsets lack a non-null guarantee (P1-2).
                let Some(orig) = orig_of(f, arg) else { return false };
                if let Some(s) = size {
                    let (lo, hi) = orig.header_bounds();
                    if lo < 0 || hi > s as i128 {
                        nonnull_oob = true;
                    }
                }
            }
            InstData::Binary { op: BinaryOp::Iadd, .. } => {}
            InstData::Load { flags, ty, addr, offset, .. } => {
                // A volatile access is observable however private the
                // allocation is: promoting it would drop or reorder it.
                if flags.contains(MemFlags::VOLATILE) {
                    return false;
                }
                let Some(orig) = orig_of(f, addr) else { return false };
                if !interval_in_bounds(orig, b, offset as i64, ty.bytes() as u64) {
                    return false;
                }
                read = true;
            }
            InstData::Store { flags, value, addr, offset } => {
                // Same for a volatile store, even one that is never read:
                // the never-read case below removes the writes.
                if flags.contains(MemFlags::VOLATILE) || in_set(f, value) {
                    return false;
                }
                let Some(orig) = orig_of(f, addr) else { return false };
                if !interval_in_bounds(orig, b, offset as i64, f.value_type(value).bytes() as u64) {
                    return false;
                }
                writes.push((b, i));
            }
            InstData::MemOp { kind, args: [dst, src, n] } => {
                if in_set(f, n) || (kind == MemOpKind::Set && in_set(f, src)) {
                    return false;
                }
                let len = iconst_of(f, n).map(|(_, n)| n as u64);
                for a in [dst, src] {
                    if let Some(orig) = orig_of(f, a) {
                        // Dynamic pointers MUST have a statically proven constant length
                        // (never `unwrap_or(0)`, Astra 6 mandatory guard).
                        let eff_len = if orig.is_dynamic() {
                            let Some(l) = len else { return false };
                            l
                        } else {
                            len.unwrap_or(0)
                        };
                        if !interval_in_bounds(orig, b, 0, eff_len) {
                            return false;
                        }
                    }
                }
                if kind != MemOpKind::Set && in_set(f, src) {
                    read = true;
                }
                if in_set(f, dst) {
                    writes.push((b, i));
                }
            }
            InstData::Icmp { cc, args: [x, y] } => {
                let (ox, oy) = (orig_of(f, x), orig_of(f, y));
                match (ox, oy) {
                    (Some(oa), Some(ob)) => {
                        // Same-instance pointer comparison (Wave 27.1, Lean T14–T15):
                        // requires a single dominating allocation and no constant merges.
                        if group.len() != 1 || const_merge {
                            return false;
                        }
                        match cc {
                            IntCC::Eq | IntCC::Ne => {
                                has_same_inst_cmp = true;
                            }
                            IntCC::Ult | IntCC::Ule | IntCC::Ugt | IntCC::Uge => {
                                // Unsigned ordering requires BOTH operands in `[0, size]`
                                // (including one-past-end) AND a real stack slot (never unread
                                // constant substitution, Lean T15).
                                let Some(s) = size else { return false };
                                let (lo1, hi1) = oa.header_bounds();
                                let (lo2, hi2) = ob.header_bounds();
                                if lo1 < 0 || hi1 > s as i128 || lo2 < 0 || hi2 > s as i128 {
                                    return false;
                                }
                                has_same_inst_cmp = true;
                                has_ordered_cmp = true;
                            }
                            // Signed ordering is not translation-invariant; always reject.
                            _ => return false,
                        }
                    }
                    (Some(optr), None) | (None, Some(optr)) => {
                        let (mine, other) = if ox.is_some() { (x, y) } else { (y, x) };
                        // External comparison: ONLY Eq/Ne against null, ONLY at exact offset 0.
                        // Wave 32 (Lean T1.1): or a const-merged param (through `nonnull`)
                        // against its dangling sentinel `D`; that compare keeps the param.
                        let k = iconst_of(f, other).map(|(_, k)| k);
                        let is_sentinel_cmp = matches!(cm_const, Some(Some(d)) if k == Some(d))
                            && cm_params.iter().any(|c| c.0 == strip_nonnull_h2s(f, mine));
                        if !matches!(cc, IntCC::Eq | IntCC::Ne) || optr != Origin::Exact(0) || (k != Some(0) && !is_sentinel_cmp) {
                            return false;
                        }
                        has_sentinel_cmp |= is_sentinel_cmp;
                    }
                    (None, None) => return false,
                }
            }
            InstData::Call { callee, args } => {
                let a: SmallVec<[Value; 4]> = f.list(args).iter().copied().collect();
                if callee_is(decls, callee, "__rust_dealloc") {
                    if a.len() != 3 || exact_of(f, a[0]) != Some(0) || a[1..].iter().any(|&v| in_set(f, v)) {
                        return false;
                    }
                    if has_dynamic {
                        let (Some(sz), Some(al)) = (size, align) else { return false };
                        if iconst_of(f, a[1]).map(|(_, s)| s) != Some(sz)
                            || iconst_of(f, a[2]).map(|(_, al_v)| al_v) != Some(al)
                        {
                            return false;
                        }
                    }
                    if let Some((sv, _)) = dyn_alloc
                        && (f.resolve(a[1]) != sv || iconst_of(f, a[2]).map(|(_, x)| x) != align)
                    {
                        dyn_dealloc_mismatch = true;
                    }
                    deallocs.push((b, i));
                } else if is_mem_compare(decls, callee) {
                    if a.len() != 3 || in_set(f, a[2]) {
                        return false;
                    }
                    let len = iconst_of(f, a[2]).map(|(_, n)| n as u64);
                    for &ptr in &a[..2] {
                        if let Some(orig) = orig_of(f, ptr)
                            && orig.is_dynamic()
                        {
                            let Some(l) = len else { return false };
                            if !interval_in_bounds(orig, b, 0, l) {
                                return false;
                            }
                        }
                    }
                    read = true;
                } else {
                    let Some(s) = crate::fnattr::summary_of(cx, callee) else { return false };
                    for (k, &v) in a.iter().enumerate() {
                        if let Some(orig) = orig_of(f, v) {
                            // Wave 32 (Lean T1.2, N1.3): a dynamic (in-bounds) pointer may go
                            // to a `nocapture` parameter that is never null-tested: the callee
                            // only reaches the object it points into, which the slot replaces
                            // byte for byte. A null-tested one would compare an interior
                            // pointer with null (the Astra 6 guard stays for that case).
                            if !s.arg_nocapture(k)
                                || (orig.is_dynamic() && s.arg_null_tested(k))
                                || (s.arg_null_tested(k) && orig != Origin::Exact(0))
                            {
                                return false;
                            }
                        }
                    }
                    read = true;
                }
            }
            InstData::Brif { cond, .. } => {
                // A null test must test the exact base pointer (offset 0); the
                // edges may pass any set member on to params of the set.
                if in_set(f, cond) && exact_of(f, cond) != Some(0) {
                    return false;
                }
            }
            // (An `invoke` only passes the pointer on, like a jump: its
            // call is a use of its own.)
            InstData::Jump { .. } | InstData::Invoke { .. } => {}
            _ => return false,
        }
    }

    // Unsigned same-instance pointer comparisons require a real nonwrapping stack slot (Lean T15).
    if has_ordered_cmp {
        read = true;
    }

    // Invoking-call adjacency & unwind-edge guard (`verify.rs:543`, `unwind.rs:19`):
    // validate the COMPLETE set of removed calls (allocs, adjacent shims, and
    // deallocs) before mutating. If removing them erases the invoking call of an
    // `Invoke` block while another call in that block survives, that earlier call
    // would either violate adjacency or inherit the wrong unwind edge.
    let mut removed_calls: SmallVec<[(Block, Inst); 8]> = SmallVec::new();
    for &(gb, gi, _, _, _) in &group {
        removed_calls.push((gb, gi));
        let insts = f.block_insts(gb);
        if let Some(at) = insts.iter().position(|&x| x == gi)
            && at > 0
        {
            let prev = insts[at - 1];
            if matches!(*f.inst(prev), InstData::Call { callee, args } if f.list(args).is_empty() && callee_is(decls, callee, "__rust_no_alloc_shim_is_unstable_v2")) {
                removed_calls.push((gb, prev));
            }
        }
    }
    for &(db, di) in &deallocs {
        removed_calls.push((db, di));
    }
    let mut checked_inv_blks: SmallVec<[Block; 4]> = SmallVec::new();
    for &(cb, _) in &removed_calls {
        if checked_inv_blks.contains(&cb) {
            continue;
        }
        checked_inv_blks.push(cb);
        let insts = f.block_insts(cb);
        if !matches!(insts.last().map(|&t| f.inst(t)), Some(InstData::Invoke { .. })) {
            continue;
        }
        let Some(last_call_pos) = insts.iter().rposition(|&x| f.inst(x).is_call()) else {
            continue;
        };
        let last_call = insts[last_call_pos];
        let last_removed = removed_calls.iter().any(|&(b, i)| b == cb && i == last_call);
        if last_removed {
            let has_surviving_call = insts.iter().any(|&x| {
                f.inst(x).is_call() && !removed_calls.iter().any(|&(b, i)| b == cb && i == x)
            });
            if has_surviving_call {
                return false;
            }
        }
    }

    // Wave 32 guarded const merge (Lean T1.1, N1.1–N1.2): the uses of the
    // values that may hold the sentinel to point at the slot instead.
    let mut cm_plan: Option<CmPlan> = None;
    if read && const_merge {
        if let ([cm], Some(Some(d)), 1, false) = (&cm_params[..], cm_const, group.len(), has_dynamic) {
            ensure_ana(f, &mut lazy_ana, incoming, has_incoming);
            let (ana, _) = lazy_ana.as_ref().unwrap();
            cm_plan = guarded_cm_plan(f, decls, &set, *cm, d, &all_params, incoming, &ana.cfg, ana.dt(), &seen);
        }
        if cm_plan.is_none() {
            return false;
        }
    }

    let mut slot_size = 0u32;
    let slot = if !read {
        if nonnull_off_nonzero || has_sentinel_cmp {
            return false;
        }
        // When same-instance pointer comparisons exist on an unread allocation,
        // verify allocation-instance exclusivity so an older live epoch never
        // collides with a newer one on the same constant (Astra 6 guard).
        if has_same_inst_cmp && !group_is_exclusive(f, us, &set, &all_params, &group) {
            return false;
        }
        // Never read: drop the writes too; what is left of the pointers
        // are null tests at offset 0 (and same-instance Eq/Ne), and they are not null.
        for &(b, i) in &writes {
            f.blocks[b.index()].insts.retain(|&x| x != i);
        }
        None
    } else {
        if nonnull_oob || (const_merge && cm_plan.is_none()) || (dyn_alloc.is_some() && dyn_dealloc_mismatch) {
            return false;
        }
        let (Some(size), Some(align)) = (size, align) else { return false };
        if size == 0 || size > MAX_ONE as u128 || align > 16 || !align.is_power_of_two() {
            return false;
        }
        let size = size as u32;
        if f.heap_promoted + size > MAX_TOTAL {
            return false;
        }
        if (group.len() > 1 || !all_params.is_empty() || has_dynamic)
            && !group_is_exclusive(f, us, &set, &all_params, &group)
        {
            return false;
        }
        // Zeroed allocations need valid pointer-sized `MemOp::Set` operands,
        // and the `memset` is a call a `no_builtins` crate may not make.
        if group.iter().any(|g| g.4) && (ty != ptr_ty || decls.no_builtins) {
            return false;
        }
        slot_size = size;
        f.heap_promoted += size;
        Some(f.create_stack_slot(size, (align as u32).max(8)))
    };
    for &(gb, gi, _, galign, gzeroed) in &group {
        let at = f.block_insts(gb).iter().position(|&x| x == gi).unwrap();
        let shim = (at > 0)
            .then(|| f.block_insts(gb)[at - 1])
            .filter(|&x| matches!(*f.inst(x), InstData::Call { callee, args } if f.list(args).is_empty() && callee_is(decls, callee, "__rust_no_alloc_shim_is_unstable_v2")));
        let (ni, nv) = match slot {
            Some(slot) => make1(f, InstData::StackAddr { slot, offset: 0 }, ty),
            None => {
                let Some(c) = make_const(f, ty, galign.filter(|&a| a != 0).unwrap_or(1)) else { return false };
                c
            }
        };
        f.copy_loc(gi, ni);
        f.blocks[gb.index()].insts[at] = ni;
        // For each read zeroed allocation site, zero the entire promoted slot
        // right at the original allocation point (Lean Wave 26 T13–T16, Wave 27 T16):
        // handles loops (reallocation reset) and mixed plain+zeroed groups.
        if slot.is_some() && gzeroed {
            let (zbyte_i, zbyte_v) = make_const(f, Type::I8, 0).unwrap();
            // A bounded dynamic size zeroes exactly the requested bytes (Lean T1.4).
            let (zlen_i, zlen_v) = match dyn_alloc {
                Some((sv, _)) => {
                    let (ci, _) = make_const(f, ty, 0).unwrap();
                    (ci, sv)
                }
                None => make_const(f, ty, slot_size as u128).unwrap(),
            };
            let set_i = f.make_inst(InstData::MemOp { kind: MemOpKind::Set, args: [nv, zbyte_v, zlen_v] }, &[]);
            f.copy_loc(gi, zbyte_i);
            f.copy_loc(gi, zlen_i);
            f.copy_loc(gi, set_i);
            f.blocks[gb.index()].insts.splice(at + 1..at + 1, [zbyte_i, zlen_i, set_i]);
        }
        f.blocks[gb.index()].insts.retain(|&x| Some(x) != shim);
        let gp = f.first_result(gi);
        f.replace_uses(gp, nv);
    }
    if let (Some(slot), Some(plan)) = (slot, cm_plan.as_ref()) {
        // The const-merged param stays (it may hold the sentinel); its guarded
        // dereferencing uses, and those of values derived from it, address the
        // slot directly. Compares against the sentinel keep the param.
        exact_params.retain(|p| p.0 != plan.param);
        for &(ub, ui) in &plan.rewrite {
            let mut ops: SmallVec<[Value; 4]> = SmallVec::new();
            f.for_each_arg(ui, |v| {
                let v = f.resolve(v);
                if plan.maybe_d.contains(&v) && !ops.contains(&v) {
                    ops.push(v);
                }
            });
            let mut raw: SmallVec<[(Value, Value); 4]> = SmallVec::new();
            f.for_each_arg(ui, |v| raw.push((v, f.resolve(v))));
            let mut map: SmallVec<[(Value, Value); 4]> = SmallVec::new();
            for v in ops {
                let Some(off) = set[&v].exact_offset().and_then(|o| i32::try_from(o).ok()) else { continue };
                let (ni, nv) = make1(f, InstData::StackAddr { slot, offset: off }, ty);
                f.copy_loc(ui, ni);
                let at = f.block_insts(ub).iter().position(|&x| x == ui).unwrap();
                f.blocks[ub.index()].insts.insert(at, ni);
                for &(r, rv) in &raw {
                    if rv == v {
                        map.push((r, nv));
                    }
                }
            }
            f.map_args(ui, |v| map.iter().find(|m| m.0 == v).map_or(v, |m| m.1));
        }
    }
    if let Some(slot) = slot {
        // Replace ONLY exact-offset params with `StackAddr` and drop them from block
        // parameter lists; dynamic loop-carried pointer IV params remain intact!
        for &(pv, pb) in &exact_params {
            let off = set[&pv].exact_offset().unwrap() as i32;
            let (ni, nv) = make1(f, InstData::StackAddr { slot, offset: off }, ty);
            f.blocks[pb.index()].insts.insert(0, ni);
            f.replace_uses(pv, nv);
        }
        let mut done: SmallVec<[Block; 2]> = SmallVec::new();
        for &(_, pb) in &exact_params {
            if done.contains(&pb) {
                continue;
            }
            done.push(pb);
            let keep: SmallVec<[bool; 8]> =
                f.block_params(pb).iter().map(|v| !exact_params.iter().any(|p| p.0 == *v)).collect();
            let inc: SmallVec<[(Inst, u32); 4]> = incoming[pb.index()].iter().copied().collect();
            remove_block_params(f, pb, &keep, &inc);
        }
    }
    for (b, i) in deallocs {
        f.blocks[b.index()].insts.retain(|&x| x != i);
    }
    resolve_aliases(f);
    true
}

/// A guarded const merge (Wave 32, Lean T1.1, N1.1–N1.2).
struct CmPlan {
    /// The const-merged block parameter (allocation or sentinel `D`).
    param: Value,
    /// Values that may hold the sentinel: `param` and what is derived from it.
    maybe_d: Vec<Value>,
    /// Dereferencing uses of `maybe_d` values dominated by a guard.
    rewrite: Vec<(Block, Inst)>,
}

/// Whether block `g` is entered only when the const-merged param `pv` is
/// not its sentinel `d`: `g` is the only-pred successor of a `brif` on
/// `pv != d` (through `nonnull`), or on `c != 0` for a partner param `c`
/// of the same block that is 0 exactly on the edges passing the sentinel.
fn cm_guard(f: &Function, cfg: &forge_ir::analysis::Cfg, g: Block, pv: Value, d: u128, partners: &[Value]) -> bool {
    let [p] = cfg.preds(g) else { return false };
    let Some(t) = f.terminator(*p) else { return false };
    let InstData::Brif { cond, then_dest, else_dest } = *f.inst(t) else { return false };
    if then_dest.block == else_dest.block {
        return false;
    }
    let on_then = then_dest.block == g;
    let cond = f.resolve(cond);
    if partners.contains(&cond) {
        return on_then;
    }
    let Some(&InstData::Icmp { cc, args: [a, b] }) = f.value_inst_data(cond) else { return false };
    let (x, k) = match (iconst_of(f, f.resolve(a)), iconst_of(f, f.resolve(b))) {
        (None, Some((_, k))) => (strip_nonnull_h2s(f, a), k),
        (Some((_, k)), None) => (strip_nonnull_h2s(f, b), k),
        _ => return false,
    };
    let tests = (x == pv && k == d) || (partners.contains(&x) && k == 0);
    tests && match cc {
        IntCC::Ne => on_then,
        IntCC::Eq => !on_then,
        _ => false,
    }
}

/// The plan of a guarded const merge, or `None` when a value that may hold
/// the sentinel reaches a dereferencing use not dominated by a guard, or
/// flows anywhere but `nonnull`/constant offsets/null and sentinel tests.
#[allow(clippy::too_many_arguments)]
fn guarded_cm_plan(
    f: &Function,
    decls: &ModuleDecls,
    set: &FxHashMap<Value, Origin>,
    cm: (Value, Block, usize),
    d: u128,
    all_params: &[(Value, Block)],
    incoming: &crate::util::IncomingEdges,
    cfg: &forge_ir::analysis::Cfg,
    dt: &forge_ir::analysis::DomTree,
    seen: &[(Block, Inst)],
) -> Option<CmPlan> {
    let (pv, pb, k) = cm;
    // Values derived from `pv` by `nonnull` and constant offsets.
    let mut maybe_d: Vec<Value> = vec![pv];
    let mut keys: Vec<Value> = set.keys().copied().collect();
    keys.sort_unstable_by_key(|v| v.index());
    loop {
        let mut grew = false;
        for &v in &keys {
            if maybe_d.contains(&v) {
                continue;
            }
            let from = match f.value_inst_data(v) {
                Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) => maybe_d.contains(&f.resolve(arg)),
                Some(&InstData::Binary { op: BinaryOp::Iadd, args: [x, y] }) => {
                    maybe_d.contains(&f.resolve(x)) || maybe_d.contains(&f.resolve(y))
                }
                _ => false,
            };
            if from {
                maybe_d.push(v);
                grew = true;
            }
        }
        if !grew {
            break;
        }
    }
    // No other parameter may merge a value that can be the sentinel.
    for &(q, qb) in all_params {
        if q == pv {
            continue;
        }
        let qk = f.block_params(qb).iter().position(|&x| x == q)?;
        for &(t, e) in &incoming[qb.index()] {
            if maybe_d.contains(&f.resolve(f.list(edge(f, t, e as usize).args)[qk])) {
                return None;
            }
        }
    }
    // Partner params: 0 exactly where `pv` receives the sentinel.
    let mut partners: SmallVec<[Value; 2]> = SmallVec::new();
    for (j, &c) in f.block_params(pb).iter().enumerate() {
        if j == k {
            continue;
        }
        let ok = !incoming[pb.index()].is_empty()
            && incoming[pb.index()].iter().all(|&(t, e)| {
                let args = f.list(edge(f, t, e as usize).args);
                let (ap, ac) = (f.resolve(args[k]), f.resolve(args[j]));
                if ap == pv {
                    return ac == c;
                }
                let kc = iconst_of(f, ac).map(|(_, x)| x);
                if iconst_of(f, ap).is_some_and(|(_, x)| x == d) {
                    kc == Some(0)
                } else {
                    set.contains_key(&ap) && kc.is_some_and(|x| x != 0)
                }
            });
        if ok {
            partners.push(c);
        }
    }
    let guards: Vec<Block> = f.layout.iter().copied().filter(|&g| cm_guard(f, cfg, g, pv, d, &partners)).collect();
    let guarded = |b: Block| guards.iter().any(|&g| dt.dominates(g, b));
    let mut rewrite: Vec<(Block, Inst)> = Vec::new();
    for &(ub, ui) in seen {
        let mut touches = false;
        f.for_each_arg(ui, |v| touches |= maybe_d.contains(&f.resolve(v)));
        if !touches {
            continue;
        }
        let d_arg = |v: Value| maybe_d.contains(&f.resolve(v));
        match *f.inst(ui) {
            // Classified already: null tests and sentinel tests keep the param.
            InstData::Icmp { .. } => {}
            InstData::Unary { op: UnaryOp::NonNull, .. } | InstData::Binary { op: BinaryOp::Iadd, .. } => {}
            ref t if t.is_terminator() => {
                for e in 0..num_edges(f, ui) {
                    if f.list(edge(f, ui, e).args).iter().any(|&a| d_arg(a)) {
                        return None;
                    }
                }
                if !matches!(*t, InstData::Brif { .. } | InstData::Jump { .. } | InstData::Invoke { .. }) {
                    return None;
                }
            }
            InstData::Call { callee, .. } if callee_is(decls, callee, "__rust_dealloc") => {}
            InstData::Load { .. } | InstData::Store { .. } | InstData::MemOp { .. } | InstData::Call { .. } => {
                if !guarded(ub) {
                    return None;
                }
                rewrite.push((ub, ui));
            }
            _ => return None,
        }
    }
    Some(CmPlan { param: pv, maybe_d, rewrite })
}

/// No allocation of the group runs while a pointer of the group may still
/// be used: one slot can then hold whichever of them was made last.
fn group_is_exclusive(f: &Function, us: &Users, set: &FxHashMap<Value, Origin>, params: &[(Value, Block)], group: &[AllocSite]) -> bool {
    let ana = crate::util::analyses(f);
    let cfg = &ana.cfg;
    let mut pos: FxHashMap<Inst, (Block, usize)> = Default::default();
    for &b in &f.layout {
        for (k, &i) in f.block_insts(b).iter().enumerate() {
            pos.insert(i, (b, k));
        }
    }
    let allocs: SmallVec<[(Block, usize); 4]> = group.iter().map(|g| pos[&g.1]).collect();
    for &v in set.keys() {
        // Definition point: after instruction `dk` of `db` (params: before
        // everything, encoded as position 0 with `param` set).
        let (db, dk, param) = match f.value_inst(v) {
            Some(i) => match pos.get(&i) {
                Some(&(b, k)) => (b, k, false),
                None => return false,
            },
            None => match params.iter().find(|p| p.0 == v) {
                Some(&(_, b)) => (b, 0, true),
                None => return false,
            },
        };
        let after_def = |k: usize| param || k > dk;
        let mut live_in = vec![false; f.blocks.len()];
        let mut live_out_def = false;
        let mut last_use_in_def = None::<usize>;
        let mut work: Vec<Block> = Vec::new();
        for (ub, ui) in us.get(v) {
            let Some(&(_, uk)) = pos.get(&ui) else { return false };
            if ub == db && after_def(uk) {
                last_use_in_def = Some(last_use_in_def.map_or(uk, |x: usize| x.max(uk)));
            } else if !live_in[ub.index()] {
                live_in[ub.index()] = true;
                work.push(ub);
            }
        }
        while let Some(b) = work.pop() {
            for &p in cfg.preds(b) {
                if p == db {
                    live_out_def = true;
                } else if !live_in[p.index()] {
                    live_in[p.index()] = true;
                    work.push(p);
                }
            }
        }
        if live_in[db.index()] {
            // Live around a loop into its own definition: not strict SSA.
            return false;
        }
        for &(xb, xk) in &allocs {
            if xb != db {
                if live_in[xb.index()] {
                    return false;
                }
            } else if after_def(xk) && (live_out_def || last_use_in_def.is_some_and(|u| u > xk)) {
                return false;
            }
        }
    }
    true
}

/// libc `memcmp`/`bcmp`: read their two pointers, keep neither.
fn is_mem_compare(decls: &ModuleDecls, callee: FuncId) -> bool {
    callee_is(decls, callee, "memcmp") || callee_is(decls, callee, "bcmp")
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_ir::{parse, verify};

    fn run_h2s(src: &str, name: &str) -> (Module, bool) {
        let mut m = parse::parse_module(src).expect("parse");
        let id = m.decls.func_by_name(name).unwrap();
        let changed = {
            let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
            let f = m.bodies[id.index()].as_mut().unwrap();
            run_once(f, &cx)
        };
        verify::verify_module(&m).expect("verify");
        (m, changed)
    }

    fn body_of<'a>(m: &'a Module, name: &str) -> &'a Function {
        let id = m.decls.func_by_name(name).unwrap();
        m.bodies[id.index()].as_ref().unwrap()
    }

    fn with_fn<R>(src: &str, name: &str, g: impl FnOnce(&mut Function, &PassCtx) -> R) -> (Module, R) {
        let mut m = parse::parse_module(src).expect("parse");
        verify::verify_module(&m).expect("verify input");
        let id = m.decls.func_by_name(name).unwrap();
        let decls = m.decls.clone();
        let r = {
            let cx = PassCtx { decls: &decls, level: crate::OptLevel::O3, attrs: None };
            let f = m.bodies[id.index()].as_mut().unwrap();
            g(f, &cx)
        };
        verify::verify_module(&m).unwrap_or_else(|e| panic!("verify: {e}\n{}", body_of(&m, name)));
        (m, r)
    }

    fn calls_named(m: &Module, f: &Function, name: &str) -> usize {
        f.layout_insts()
            .filter(|&(_, i)| matches!(*f.inst(i), InstData::Call { callee, .. } if m.decls.func(callee).name == name))
            .count()
    }

    fn run_h2s_attrs(src: &str, name: &str) -> (Module, bool) {
        let mut m = parse::parse_module(src).expect("parse");
        verify::verify_module(&m).expect("verify input");
        let decls = m.decls.clone();
        let table = crate::fnattr::solve_module(&m.bodies, &decls).unwrap();
        let id = m.decls.func_by_name(name).unwrap();
        let changed = {
            let cx = PassCtx { decls: &decls, level: crate::OptLevel::O3, attrs: Some(crate::fnattr::AttrView { table: &table, hidden: None }) };
            run_once(m.bodies[id.index()].as_mut().unwrap(), &cx)
        };
        verify::verify_module(&m).unwrap_or_else(|e| panic!("verify: {e}\n{}", body_of(&m, name)));
        (m, changed)
    }

    const DYN_NOCAPTURE: &str = r#"
decl @__rust_alloc(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import

func @reader(i64) -> i64 local noinline {
block0(p: i64):
  v = load.i64 p
  return v
}

func @tester(i64) -> i64 local noinline {
block0(p: i64):
  brif p, block1, block2
block1:
  v = load.i64 p
  return v
block2:
  z = iconst.i64 0
  return z
}

func @f(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 64
  v2 = iconst.i64 8
  v3 = call @__rust_alloc(v1, v2)
  v4 = iconst.i64 7
  v5 = band v0, v4
  v6 = iconst.i64 3
  v7 = ishl v5, v6
  v8 = iadd v3, v7
  store v0, v8
  v9 = call @reader(v8)
  call @__rust_dealloc(v3, v1, v2)
  return v9
}
"#;

    #[test]
    fn wave32_dynamic_offset_to_nocapture_callee_promotes() {
        let (m, changed) = run_h2s_attrs(DYN_NOCAPTURE, "f");
        let f = body_of(&m, "f");
        assert!(changed, "dynamic in-bounds pointer to a nocapture, non-null-tested callee must promote:\n{f}");
        assert_eq!(f.slots.len(), 1);
        assert_eq!(f.slots[0].size, 64);
        assert_eq!(calls_named(&m, f, "__rust_alloc"), 0);
        assert_eq!(calls_named(&m, f, "reader"), 1);
    }

    #[test]
    fn wave32_dynamic_offset_to_null_tested_callee_stays_on_heap() {
        // `tester` compares its argument with null: an interior pointer must not go there.
        let src = DYN_NOCAPTURE.replace("  v9 = call @reader(v8)\n", "  v9 = call @tester(v8)\n");
        let (m, changed) = run_h2s_attrs(&src, "f");
        assert!(!changed, "null-tested parameter must reject a dynamic offset:\n{}", body_of(&m, "f"));
    }

    const DYN_SIZE: &str = r#"
decl @__rust_alloc(i64, i64) -> i64 import
decl @__rust_alloc_zeroed(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import

func @d(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 63
  v2 = band v0, v1
  v20 = iconst.i64 1
  v21 = iadd v2, v20
  v3 = iconst.i64 8
  v4 = call @__rust_alloc(v21, v3)
  store v0, v4
  v5 = load.i64 v4
  call @__rust_dealloc(v4, v21, v3)
  return v5
}
"#;

    #[test]
    fn wave32_bounded_dynamic_size_gets_slot_of_upper_bound() {
        let (m, changed) = run_h2s(DYN_SIZE, "d");
        let f = body_of(&m, "d");
        assert!(changed, "size `(x & 63) + 1` is at most 64 bytes:\n{f}");
        assert_eq!(f.slots.len(), 1);
        assert_eq!(f.slots[0].size, 64);
        assert_eq!(calls_named(&m, f, "__rust_alloc") + calls_named(&m, f, "__rust_dealloc"), 0);
        let out = forge_interp::run_outcome(&m, m.decls.func_by_name("d").unwrap(), &[forge_interp::Val::i64(41)], 1000);
        assert_eq!(out.result, Ok(vec![forge_interp::Val::i64(41)]));
    }

    #[test]
    fn wave32_bounded_dynamic_size_zeroed_memsets_requested_bytes() {
        let src = DYN_SIZE.replace("call @__rust_alloc(v21, v3)", "call @__rust_alloc_zeroed(v21, v3)");
        let (m, changed) = run_h2s(&src, "d");
        let f = body_of(&m, "d");
        assert!(changed, "{f}");
        let lens: Vec<Value> = f
            .layout_insts()
            .filter_map(|(_, i)| match *f.inst(i) {
                InstData::MemOp { kind: MemOpKind::Set, args: [_, _, n], .. } => Some(f.resolve(n)),
                _ => None,
            })
            .collect();
        assert_eq!(lens.len(), 1, "{f}");
        assert!(iconst_of(f, lens[0]).is_none(), "memset length must be the dynamic size:\n{f}");
    }

    #[test]
    fn wave32_bounded_dynamic_size_rejections() {
        // Unbounded size.
        let unbounded = DYN_SIZE.replace("call @__rust_alloc(v21, v3)", "call @__rust_alloc(v0, v3)").replace("call @__rust_dealloc(v4, v21, v3)", "call @__rust_dealloc(v4, v0, v3)");
        let (_, changed) = run_h2s(&unbounded, "d");
        assert!(!changed, "an unbounded size stays on the heap");
        // Deallocation with another size value.
        let mismatch = DYN_SIZE.replace("call @__rust_dealloc(v4, v21, v3)", "call @__rust_dealloc(v4, v2, v3)");
        let (_, changed) = run_h2s(&mismatch, "d");
        assert!(!changed, "dealloc must name the same size value");
        // An access past the bound.
        let oob = DYN_SIZE.replace("  store v0, v4\n", "  store v0, v4+64\n");
        let (_, changed) = run_h2s(&oob, "d");
        assert!(!changed, "an access past the upper bound is rejected");
    }

    const GUARDED_CM: &str = r#"
decl @__rust_alloc(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import

func @cm(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 32
  v2 = iconst.i64 8
  brif v0, block1, block2
block1:
  v3 = call @__rust_alloc(v1, v2)
  store v0, v3
  jump block3(v3, v1)
block2:
  v4 = iconst.i64 8
  v5 = iconst.i64 0
  jump block3(v4, v5)
block3(v6: i64, v7: i64):
  brif v7, block4, block5
block4:
  v8 = load.i64 v6
  call @__rust_dealloc(v6, v7, v2)
  jump block6(v8)
block5:
  v9 = iconst.i64 0
  jump block6(v9)
block6(v10: i64):
  return v10
}
"#;

    #[test]
    fn wave32_guarded_const_merge_promotes_with_cap_guard() {
        let (m, changed) = run_h2s(GUARDED_CM, "cm");
        let f = body_of(&m, "cm");
        assert!(changed, "a `cap != 0`-guarded load of a const-merged pointer must promote:\n{f}");
        assert_eq!(calls_named(&m, f, "__rust_alloc") + calls_named(&m, f, "__rust_dealloc"), 0, "{f}");
        let id = m.decls.func_by_name("cm").unwrap();
        for x in [0i64, 5, -3] {
            let out = forge_interp::run_outcome(&m, id, &[forge_interp::Val::i64(x)], 1000);
            assert_eq!(out.result, Ok(vec![forge_interp::Val::i64(x)]), "x={x}\n{f}");
        }
    }

    #[test]
    fn wave32_guarded_const_merge_sentinel_compare_keeps_param() {
        // Guard `pv == 8 ? skip : load`; the compare must still see the param.
        let src = GUARDED_CM.replace(
            "  brif v7, block4, block5\n",
            "  v11 = iconst.i64 8\n  v12 = icmp eq v6, v11\n  brif v12, block5, block4\n",
        );
        let (m, changed) = run_h2s(&src, "cm");
        let f = body_of(&m, "cm");
        assert!(changed, "{f}");
        let cmp_on_param = f.layout_insts().any(|(_, i)| {
            matches!(*f.inst(i), InstData::Icmp { args: [a, _], .. } if f.value_def(a) == ValueDef::Param(f.layout[3], 0))
        });
        assert!(cmp_on_param, "sentinel compare operand must stay the block param:\n{f}");
        let id = m.decls.func_by_name("cm").unwrap();
        for x in [0i64, 9] {
            let out = forge_interp::run_outcome(&m, id, &[forge_interp::Val::i64(x)], 1000);
            assert_eq!(out.result, Ok(vec![forge_interp::Val::i64(x)]), "x={x}\n{f}");
        }
    }

    #[test]
    fn wave32_guarded_const_merge_rejections() {
        // Unguarded dereference of the merged pointer.
        let unguarded = GUARDED_CM.replace(
            "block3(v6: i64, v7: i64):\n  brif v7, block4, block5\nblock4:\n  v8 = load.i64 v6\n",
            "block3(v6: i64, v7: i64):\n  v8 = load.i64 v6\n  brif v7, block4, block5\nblock4:\n",
        );
        let (_, changed) = run_h2s(&unguarded, "cm");
        assert!(!changed, "an unguarded load of a maybe-sentinel pointer must reject");
        // A sentinel above 16 is no dangling pointer.
        let big = GUARDED_CM.replace("  v4 = iconst.i64 8\n", "  v4 = iconst.i64 4096\n");
        let (_, changed) = run_h2s(&big, "cm");
        assert!(!changed, "sentinel > 16 must reject");
        // A partner that is not 0 on the sentinel edge is no guard.
        let bad_partner = GUARDED_CM.replace("  v5 = iconst.i64 0\n", "  v5 = iconst.i64 1\n");
        let (_, changed) = run_h2s(&bad_partner, "cm");
        assert!(!changed, "cap must be 0 exactly on the sentinel edge");
    }

    /// An unrolled `Vec::with_capacity(8)` + pushes: the header lives in a
    /// slot handed to `grow_one` on the (dead) grow paths.
    const GROW_UNROLLED: &str = r#"
decl @__rust_alloc(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import
decl @grow_one(i64) import
decl @keep(i64) import

func @g(i64) -> i32 export {
  ss0 = slot 24 align 8
block0(v0: i64):
  v1 = iconst.i64 32
  v2 = iconst.i64 4
  v3 = call @__rust_alloc(v1, v2)
  brif v3, block5, block6
block5:
  v4 = stack_addr ss0
  v5 = iconst.i64 8
  v6 = iconst.i64 0
  v20 = nonnull.i64 v3
  store v5, v4
  store v20, v4+8
  store v6, v4+16
  v7 = load.i64 v4
  v8 = icmp eq v7, v6
  brif v8, block1, block2
block1:
  call @grow_one(v4)
  jump block2
block2:
  v9 = load.i64 v4+8
  v10 = iconst.i32 7
  store v10, v9
  v11 = iconst.i64 1
  store v11, v4+16
  v12 = load.i64 v4
  v13 = icmp eq v12, v11
  brif v13, block3, block4
block3:
  call @grow_one(v4)
  jump block4
block4:
  v14 = load.i64 v4+8
  v21 = iconst.i32 9
  store v21, v14+4
  v15 = iconst.i64 2
  store v15, v4+16
  v16 = load.i32 v14
  v22 = load.i32 v14+4
  v23 = iadd v16, v22
  v17 = load.i64 v4
  v18 = iconst.i64 2
  v19 = ishl v17, v18
  call @__rust_dealloc(v14, v19, v2)
  return v23
block6:
  trap 1
}
"#;

    #[test]
    fn wave32_grow_fold_kills_dead_grow_branches_and_promotes_buffer() {
        let (m, changed) = with_fn(GROW_UNROLLED, "g", |f, cx| {
            let c = fold_dead_grow(f, cx);
            crate::run_passes(&["dce"], f, cx);
            c
        });
        assert!(changed, "cap/ptr loads of the header slot must fold");
        let f = body_of(&m, "g");
        // Every load of the header slot is replaced (cap -> 8, ptr -> the allocation).
        let header_loads = f
            .layout_insts()
            .filter(|&(_, i)| matches!(*f.inst(i), InstData::Load { ty: Type::I64, .. }))
            .count();
        assert_eq!(header_loads, 0, "header loads must be forwarded:\n{f}");
        let (m2, _) = with_fn(GROW_UNROLLED, "g", run);
        let f2 = body_of(&m2, "g");
        assert_eq!(calls_named(&m2, f2, "grow_one"), 0, "grow branches must die:\n{f2}");
        assert_eq!(calls_named(&m2, f2, "__rust_alloc"), 0, "buffer must leave the heap:\n{f2}");
        assert_eq!(calls_named(&m2, f2, "__rust_dealloc"), 0, "dealloc must go too:\n{f2}");
        // (The interpreter cannot allocate: run only the promoted body, 7 + 9.)
        let id = m2.decls.func_by_name("g").unwrap();
        let out = forge_interp::run_outcome(&m2, id, &[forge_interp::Val::i64(0)], 10_000);
        assert_eq!(out.result, Ok(vec![forge_interp::Val::i32(16)]), "{out:?}\n{f2}");
    }

    #[test]
    fn wave32_grow_fold_keeps_reachable_grow() {
        // Capacity 1 and two pushes: the second grow runs; its call clobbers the
        // header, so nothing after it may be forwarded.
        let src = GROW_UNROLLED.replace("  v5 = iconst.i64 8\n", "  v5 = iconst.i64 1\n");
        let (m, _) = with_fn(&src, "g", run);
        let f = body_of(&m, "g");
        assert_eq!(calls_named(&m, f, "grow_one"), 1, "the needed grow must stay:\n{f}");
        assert_eq!(calls_named(&m, f, "__rust_alloc"), 1, "a growable buffer stays on the heap:\n{f}");
        // The load of `ptr` after the reachable grow is not forwarded.
        let ptr_reload = f.layout_insts().any(|(_, i)| matches!(*f.inst(i), InstData::Load { ty: Type::I64, offset: 8, .. }));
        assert!(ptr_reload, "ptr must be reloaded after grow_one:\n{f}");
    }

    #[test]
    fn wave32_grow_fold_escaped_slot_clobbered_by_unknown_store_not_by_fresh_store() {
        // The slot escapes to `keep` first: an unknown store may then write it.
        let escaped = GROW_UNROLLED.replace(
            "  v20 = nonnull.i64 v3\n",
            "  v20 = nonnull.i64 v3\n  call @keep(v4)\n",
        );
        let unknown = escaped.replace("  v7 = load.i64 v4\n", "  store v6, v0\n  v7 = load.i64 v4\n");
        let (_, changed) = with_fn(&unknown, "g", fold_dead_grow);
        assert!(!changed, "a store through an unknown pointer after escape must clobber the header");
        // A store through the fresh allocation cannot be the slot.
        let fresh = escaped.replace("  v7 = load.i64 v4\n", "  store v6, v3+16\n  v7 = load.i64 v4\n");
        let (m, changed) = with_fn(&fresh, "g", fold_dead_grow);
        assert!(changed, "a store through the fresh buffer must not clobber the header:\n{}", body_of(&m, "g"));
    }

    #[test]
    fn wave32_grow_fold_rejects_compared_or_merged_slot_address() {
        // The slot address flows into a compare: not tracked at all.
        let cmp = GROW_UNROLLED.replace("  v7 = load.i64 v4\n", "  v30 = icmp eq v4, v0\n  v7 = load.i64 v4\n");
        let (_, changed) = with_fn(&cmp, "g", fold_dead_grow);
        assert!(!changed);
        // A loop-carried field (stored in the loop, loaded at the header) is never forwarded.
        let src = r#"
decl @__rust_alloc(i64, i64) -> i64 import
decl @grow_one(i64) import

func @l(i64) -> i64 export {
  ss0 = slot 8 align 8
block0(v0: i64):
  v1 = iconst.i64 8
  v2 = call @__rust_alloc(v1, v1)
  v3 = stack_addr ss0
  v4 = iconst.i64 0
  store v4, v3
  jump block1(v4)
block1(v5: i64):
  v6 = load.i64 v3
  v7 = iconst.i64 1
  v8 = iadd v5, v7
  store v8, v3
  v9 = icmp ult v8, v0
  brif v9, block1(v8), block2
block2:
  call @grow_one(v3)
  return v6
}
"#;
        let (_, changed) = with_fn(src, "l", fold_dead_grow);
        assert!(!changed, "a loop-carried field must not be forwarded");
    }

    /// In reverse postorder `block2` can come before `block1` (over the edge from
    /// `block0` that is never taken) and `block1` before `block5`. The store of
    /// `block5` then reaches the load of `block1` one round after `block2` used
    /// the 5 that was loaded there before, and no block's facts change with it.
    #[test]
    fn grow_fold_sees_a_load_whose_value_changed_in_the_last_round() {
        for order in 0..8 {
            let swap = |bit: u32, a: &str, b: &str| if order >> bit & 1 == 0 { format!("{a}, {b}") } else { format!("{b}, {a}") };
            let src = format!(
                r#"
decl @__rust_alloc(i64, i64) -> i64 import
decl @grow_one(i64) import

func @l(i64, i8, i8, i8) -> i64 export {{
  ss0 = slot 24 align 8
block0(v0: i64, v1: i8, v2: i8, v3: i8):
  v4 = iconst.i64 8
  v5 = call @__rust_alloc(v4, v4)
  v6 = stack_addr ss0
  v7 = iconst.i64 5
  store v7, v6
  store v7, v6+16
  v8 = iconst.i8 {c0}
  brif v8, {to1}
block1:
  v10 = load.i64 v6
  store v7, v6
  store v10, v6+8
  brif v1, block2, block4
block2:
  v11 = load.i64 v6+8
  v12 = icmp eq v11, v7
  brif v12, block3, block6
block3:
  brif v2, {from3}
block4:
  v9 = iconst.i8 {c4}
  brif v9, {to3}
block5:
  store v0, v6
  brif v3, block1, block7
block6:
  v13 = iconst.i64 7
  store v13, v6+16
  jump block7
block7:
  v14 = load.i64 v6+16
  call @grow_one(v6)
  return v14
}}
"#,
                c0 = 1 - (order & 1),
                to1 = swap(0, "block1", "block2"),
                from3 = swap(1, "block1", "block5"),
                c4 = 1 - (order >> 2 & 1),
                to3 = swap(2, "block3", "block5"),
            );
            let (m, _) = with_fn(&src, "l", fold_dead_grow);
            let f = body_of(&m, "l");
            let ret = f.layout_insts().map(|(_, i)| i).find(|&i| matches!(*f.inst(i), InstData::Return { .. })).unwrap();
            let mut loaded = false;
            f.for_each_arg(ret, |v| loaded = matches!(f.value_inst_data(v), Some(InstData::Load { offset: 16, .. })));
            assert!(loaded, "order {order}: block1 loads v0 on its second trip, so block6 can run:\n{f}");
        }
    }

    #[test]
    fn wave26_alloc_zeroed_single_promotes_and_zero_fills() {
        let src = r#"
decl @__rust_alloc_zeroed(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import

func @f(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 32
  v2 = iconst.i64 8
  v3 = call @__rust_alloc_zeroed(v1, v2)
  v4 = iconst.i64 8
  v5 = iadd v3, v4
  store v0, v5
  v6 = load.i64 v3
  v7 = load.i64 v5
  v8 = iadd v6, v7
  call @__rust_dealloc(v3, v1, v2)
  return v8
}
"#;
        let (m, changed) = run_h2s(src, "f");
        let f = body_of(&m, "f");
        assert!(changed, "expected __rust_alloc_zeroed to promote to stack");
        assert_eq!(f.slots.len(), 1);
        assert_eq!(f.slots[0].size, 32);
        let has_memset = f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::MemOp { kind: MemOpKind::Set, .. }));
        assert!(has_memset, "promoted __rust_alloc_zeroed must emit MemOp::Set");
        let has_call = f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Call { .. }));
        assert!(!has_call, "heap alloc/dealloc calls should be eliminated");
        // `no_builtins` (`ModuleDecls::no_builtins`): the zeroing would be a
        // `memset` call the crate may not make; the allocation stays.
        let (m, changed) = run_h2s(&format!("no_builtins\n{src}"), "f");
        let f = body_of(&m, "f");
        assert!(!changed && !f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::MemOp { .. })), "{f}");
    }

    #[test]
    fn wave26_alloc_zeroed_in_loop_rezeroes_every_iteration() {
        let src = r#"
decl @__rust_alloc_zeroed(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import

func @loop_zero(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 0
  v2 = iconst.i64 0
  jump block1(v1, v2)
block1(v3: i64, v4: i64):
  v5 = icmp ult v3, v0
  brif v5, block2, block3
block2:
  v6 = iconst.i64 16
  v7 = iconst.i64 8
  v8 = call @__rust_alloc_zeroed(v6, v7)
  v9 = load.i64 v8
  v10 = iadd v4, v9
  v11 = iconst.i64 42
  store v11, v8
  call @__rust_dealloc(v8, v6, v7)
  v12 = iconst.i64 1
  v13 = iadd v3, v12
  jump block1(v13, v10)
block3:
  return v4
}
"#;
        let (m, changed) = run_h2s(src, "loop_zero");
        let f = body_of(&m, "loop_zero");
        assert!(changed);
        // MemOp::Set must be placed inside the loop body (block2), not hoisted out.
        let bb2 = f.layout[2];
        let set_in_loop = f.block_insts(bb2).iter().any(|&i| matches!(f.inst(i), InstData::MemOp { kind: MemOpKind::Set, .. }));
        assert!(set_in_loop, "reallocated zeroed slot in loop must re-zero inside loop body");
    }

    #[test]
    fn wave26_mixed_plain_and_zeroed_group_zeroes_only_zeroed_site() {
        let src = r#"
decl @__rust_alloc(i64, i64) -> i64 import
decl @__rust_alloc_zeroed(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import

func @mixed(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 16
  v2 = iconst.i64 8
  v3 = iconst.i64 0
  v4 = icmp ne v0, v3
  brif v4, block1, block2
block1:
  v5 = call @__rust_alloc(v1, v2)
  v6 = iconst.i64 99
  store v6, v5
  jump block3(v5)
block2:
  v7 = call @__rust_alloc_zeroed(v1, v2)
  jump block3(v7)
block3(v8: i64):
  v9 = load.i64 v8
  call @__rust_dealloc(v8, v1, v2)
  return v9
}
"#;
        let (m, changed) = run_h2s(src, "mixed");
        let f = body_of(&m, "mixed");
        assert!(changed);
        let bb1 = f.layout[1];
        let bb2 = f.layout[2];
        assert!(
            !f.block_insts(bb1).iter().any(|&i| matches!(f.inst(i), InstData::MemOp { kind: MemOpKind::Set, .. })),
            "plain __rust_alloc branch must NOT receive spurious memset"
        );
        assert!(
            f.block_insts(bb2).iter().any(|&i| matches!(f.inst(i), InstData::MemOp { kind: MemOpKind::Set, .. })),
            "__rust_alloc_zeroed branch must receive MemOp::Set"
        );
    }

    #[test]
    fn wave26_unread_alloc_zeroed_eliminated_without_memset() {
        let src = r#"
decl @__rust_alloc_zeroed(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import

func @unread(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 64
  v2 = iconst.i64 8
  v3 = call @__rust_alloc_zeroed(v1, v2)
  store v0, v3
  call @__rust_dealloc(v3, v1, v2)
  v4 = iconst.i64 7
  return v4
}
"#;
        let (m, changed) = run_h2s(src, "unread");
        let f = body_of(&m, "unread");
        assert!(changed);
        assert!(f.slots.is_empty(), "unread zeroed allocation should need no stack slot");
        assert!(
            !f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::MemOp { .. })),
            "unread zeroed allocation should emit no memset"
        );
    }

    #[test]
    fn wave26_pipeline_prefilter_runs_heap2stack_for_zeroed_only() {
        let src = r#"
decl @__rust_alloc_zeroed(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import

func @only_zeroed() -> i64 export {
block0:
  v1 = iconst.i64 16
  v2 = iconst.i64 8
  v3 = call @__rust_alloc_zeroed(v1, v2)
  v4 = load.i64 v3
  call @__rust_dealloc(v3, v1, v2)
  return v4
}
"#;
        let mut m = parse::parse_module(src).expect("parse");
        let id = m.decls.func_by_name("only_zeroed").unwrap();
        {
            let f = m.bodies[id.index()].as_mut().unwrap();
            crate::optimize_function(f, &m.decls, crate::OptLevel::O3);
        }
        verify::verify_module(&m).expect("verify");
        let f = body_of(&m, "only_zeroed");
        assert!(
            !f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Call { .. })),
            "full O2/O3 pipeline must promote __rust_alloc_zeroed-only functions (prefilter fix)"
        );
    }

    #[test]
    fn wave26_alloc_zeroed_invoke_adjacency_guard() {
        let src = r#"
decl @other() import
decl @__rust_alloc_zeroed(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import

func @inv_guard() -> i64 export {
block0:
  call @other()
  v1 = iconst.i64 16
  v2 = iconst.i64 8
  v3 = call @__rust_alloc_zeroed(v1, v2)
  invoke block1, unwind block2
block1:
  v4 = load.i64 v3
  call @__rust_dealloc(v3, v1, v2)
  return v4
block2:
  v5 = iconst.i64 0
  return v5
}
"#;
        // Must not violate verifier's invoking-call adjacency when an earlier call precedes the alloc before `invoke`.
        let (_, changed) = run_h2s(src, "inv_guard");
        assert!(!changed, "must reject promoting the invoking call when an earlier call exists in the same block");
    }

    #[test]
    fn wave26_rejects_dealloc_invoke_adjacency_and_derived_offset_null_test() {
        // P0-3: removing `__rust_dealloc` before `invoke` would strand earlier `call @other()`.
        let dealloc_inv = r#"
decl @other() import
decl @__rust_alloc_zeroed(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import

func @dealloc_inv() -> i64 export {
block0:
  v1 = iconst.i64 16
  v2 = iconst.i64 8
  v3 = call @__rust_alloc_zeroed(v1, v2)
  v4 = load.i64 v3
  call @other()
  call @__rust_dealloc(v3, v1, v2)
  invoke block1, unwind block2
block1:
  return v4
block2:
  v5 = iconst.i64 0
  return v5
}
"#;
        assert!(!run_h2s(dealloc_inv, "dealloc_inv").1, "must reject removing invoking dealloc with earlier surviving call");

        // P0-2: unread elimination must reject derived-pointer null comparison `(p - 8) == 0`.
        let derived_null = r#"
decl @__rust_alloc_zeroed(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import

func @derived_null() -> i64 export {
block0:
  v1 = iconst.i64 16
  v2 = iconst.i64 8
  v3 = call @__rust_alloc_zeroed(v1, v2)
  v4 = iconst.i64 -8
  v5 = iadd v3, v4
  v6 = iconst.i64 0
  v7 = icmp eq v5, v6
  v8 = uext.i64 v7
  call @__rust_dealloc(v3, v1, v2)
  return v8
}
"#;
        assert!(!run_h2s(derived_null, "derived_null").1, "must reject derived-offset null comparison");

        // P0 (re-audit): unread elimination must reject derived `nonnull(p - 8)` (would become `nonnull(0)`).
        let derived_nonnull = r#"
decl @__rust_alloc_zeroed(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import

func @derived_nonnull() -> i64 export {
block0:
  v1 = iconst.i64 16
  v2 = iconst.i64 8
  v3 = call @__rust_alloc_zeroed(v1, v2)
  v4 = iconst.i64 -8
  v5 = iadd v3, v4
  v6 = nonnull.i64 v5
  call @__rust_dealloc(v3, v1, v2)
  v7 = iconst.i64 1
  return v7
}
"#;
        assert!(!run_h2s(derived_nonnull, "derived_nonnull").1, "must reject unread elimination with derived-offset NonNull");
    }

    #[test]
    fn wave27_dynamic_offset_index_iv_band_urem_and_ptr_iv_promote_to_stack() {
        // 1. Bounded `band` + `ishl` dynamic indexing into 64B `alloc_zeroed`.
        let band_src = r#"
decl @__rust_alloc_zeroed(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import

func @band_dyn(i64, i64) -> i64 export {
block0(idx: i64, val: i64):
  sz = iconst.i64 64
  al = iconst.i64 8
  p = call @__rust_alloc_zeroed(sz, al)
  m = iconst.i64 7
  k = band idx, m
  sh = iconst.i64 3
  off = ishl k, sh
  q = iadd p, off
  store val, q
  r = load.i64 q
  call @__rust_dealloc(p, sz, al)
  return r
}
"#;
        let (m, ch) = run_h2s(band_src, "band_dyn");
        assert!(ch, "bounded band+ishl dynamic offset should promote to stack");
        let txt = format!("{m}");
        assert!(!txt.contains("call @__rust_alloc_zeroed") && !txt.contains("call @__rust_dealloc"), "{txt}");
        assert!(txt.contains("stack_addr") && txt.contains("memset"), "{txt}");

        // 2. Bounded `urem` dynamic indexing into 16B `alloc`.
        let urem_src = r#"
decl @__rust_alloc(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import

func @urem_dyn(i64, i8) -> i8 export {
block0(idx: i64, val: i8):
  sz = iconst.i64 16
  al = iconst.i64 1
  p = call @__rust_alloc(sz, al)
  d = iconst.i64 16
  off = urem idx, d
  q = iadd p, off
  store val, q
  r = load.i8 q
  call @__rust_dealloc(p, sz, al)
  return r
}
"#;
        let (m, ch) = run_h2s(urem_src, "urem_dyn");
        assert!(ch, "bounded urem dynamic offset should promote to stack");
        assert!(!format!("{m}").contains("call @__rust_alloc"));

        // 3. Bottom-tested rotated index loop `for i in 0..32 { p[i] = i; }` on 256B `alloc_zeroed`.
        let idx_loop = r#"
decl @__rust_alloc_zeroed(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import

func @idx_loop() -> i64 export {
block0:
  sz = iconst.i64 256
  al = iconst.i64 8
  p = call @__rust_alloc_zeroed(sz, al)
  z = iconst.i64 0
  jump block1(z)
block1(i: i64):
  sh = iconst.i64 3
  off = ishl i, sh
  q = iadd p, off
  store i, q
  one = iconst.i64 1
  i2 = iadd i, one
  lim = iconst.i64 32
  c = icmp ult i2, lim
  brif c, block1(i2), block2
block2:
  r = load.i64 p
  call @__rust_dealloc(p, sz, al)
  return r
}
"#;
        let (m, ch) = run_h2s(idx_loop, "idx_loop");
        assert!(ch, "bottom-tested bounded index IV loop should promote to stack");
        let txt = format!("{m}");
        assert!(!txt.contains("call @__rust_alloc_zeroed") && !txt.contains("call @__rust_dealloc"), "{txt}");

        // 4. Top-tested pointer IV loop `p..p+256` stepping `+8` with `ptr != end` + `ptr <u end`:
        //    must promote to stack slot while preserving the loop-carried pointer IV block param!
        let ptr_iv = r#"
decl @__rust_alloc_zeroed(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import

func @ptr_iv() -> i64 export {
block0:
  sz = iconst.i64 256
  al = iconst.i64 8
  p = call @__rust_alloc_zeroed(sz, al)
  end = iadd p, sz
  z = iconst.i64 0
  jump block1(p, z)
block1(cur: i64, acc: i64):
  c = icmp ult cur, end
  brif c, block2, block3
block2:
  v = load.i64 cur
  acc2 = iadd acc, v
  st = iconst.i64 8
  nxt = iadd cur, st
  jump block1(nxt, acc2)
block3:
  call @__rust_dealloc(p, sz, al)
  return acc
}
"#;
        let (m, ch) = run_h2s(ptr_iv, "ptr_iv");
        assert!(ch, "guarded pointer IV loop should promote to stack");
        let txt = format!("{m}");
        assert!(!txt.contains("call @__rust_alloc_zeroed") && !txt.contains("call @__rust_dealloc"), "{txt}");
        assert!(txt.contains("stack_addr"), "{txt}");
    }

    #[test]
    fn wave27_dynamic_offset_soundness_rejections() {
        // 1. Astra 6 counterexample: `size = 10, stride = 4, ptr != end` skips endpoint -> REJECT.
        let skip_end = r#"
decl @__rust_alloc(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import

func @skip_end() -> i64 export {
block0:
  sz = iconst.i64 10
  al = iconst.i64 4
  p = call @__rust_alloc(sz, al)
  end = iadd p, sz
  jump block1(p)
block1(cur: i64):
  c = icmp ne cur, end
  brif c, block2, block3
block2:
  v = load.i8 cur
  st = iconst.i64 4
  nxt = iadd cur, st
  jump block1(nxt)
block3:
  call @__rust_dealloc(p, sz, al)
  r = iconst.i64 0
  return r
}
"#;
        assert!(!run_h2s(skip_end, "skip_end").1, "must reject unreachable != endpoint (size=10, stride=4)");

        // 2. Dereferencing pointer IV in header BEFORE guard (may be one-past-end `size`) -> REJECT.
        let hdr_deref = r#"
decl @__rust_alloc_zeroed(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import

func @hdr_deref() -> i64 export {
block0:
  sz = iconst.i64 64
  al = iconst.i64 8
  p = call @__rust_alloc_zeroed(sz, al)
  end = iadd p, sz
  jump block1(p)
block1(cur: i64):
  v = load.i64 cur
  c = icmp ult cur, end
  brif c, block2, block3
block2:
  st = iconst.i64 8
  nxt = iadd cur, st
  jump block1(nxt)
block3:
  call @__rust_dealloc(p, sz, al)
  return v
}
"#;
        assert!(!run_h2s(hdr_deref, "hdr_deref").1, "must reject header load before loop guard");

        // 3. Signed pointer comparison (`slt`) -> REJECT.
        let signed_cmp = r#"
decl @__rust_alloc_zeroed(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import

func @signed_cmp() -> i64 export {
block0:
  sz = iconst.i64 64
  al = iconst.i64 8
  p = call @__rust_alloc_zeroed(sz, al)
  end = iadd p, sz
  c = icmp slt p, end
  r = uext.i64 c
  call @__rust_dealloc(p, sz, al)
  return r
}
"#;
        assert!(!run_h2s(signed_cmp, "signed_cmp").1, "must reject signed pointer comparison");

        // 4. Dynamic `MemOp` with unknown runtime length -> REJECT (must NOT use unwrap_or(0)).
        let dyn_memop_unk = r#"
decl @__rust_alloc_zeroed(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import

func @dyn_memop_unk(i64, i64) -> i8 export {
block0(idx: i64, n: i64):
  sz = iconst.i64 64
  al = iconst.i64 8
  p = call @__rust_alloc_zeroed(sz, al)
  m = iconst.i64 7
  off = band idx, m
  q = iadd p, off
  z = iconst.i8 1
  memset q, z, n
  r = load.i8 p
  call @__rust_dealloc(p, sz, al)
  return r
}
"#;
        assert!(!run_h2s(dyn_memop_unk, "dyn_memop_unk").1, "must reject dynamic MemOp with unknown length");

        // 5. Dynamic pointer passed to general `nocapture` call -> REJECT.
        let dyn_nocap = r#"
decl @__rust_alloc_zeroed(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import
decl @inspect(i64) -> i64 import

func @dyn_nocap(i64) -> i64 export {
block0(idx: i64):
  sz = iconst.i64 64
  al = iconst.i64 8
  p = call @__rust_alloc_zeroed(sz, al)
  m = iconst.i64 7
  off = band idx, m
  q = iadd p, off
  r = call @inspect(q)
  call @__rust_dealloc(p, sz, al)
  return r
}
"#;
        assert!(!run_h2s(dyn_nocap, "dyn_nocap").1, "must reject dynamic pointer passed to nocapture call");

        // 6. Dynamic offset out of bounds (`idx & 63` + 8-byte load in 64B buffer -> max byte 71 > 64) -> REJECT.
        let dyn_oob = r#"
decl @__rust_alloc_zeroed(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import

func @dyn_oob(i64) -> i64 export {
block0(idx: i64):
  sz = iconst.i64 64
  al = iconst.i64 8
  p = call @__rust_alloc_zeroed(sz, al)
  m = iconst.i64 63
  off = band idx, m
  q = iadd p, off
  r = load.i64 q
  call @__rust_dealloc(p, sz, al)
  return r
}
"#;
        assert!(!run_h2s(dyn_oob, "dyn_oob").1, "must reject dynamic load whose max end byte exceeds size");

        // 7. Overlapping live allocation epochs on unread allocation with pointer equality -> REJECT.
        //    Carrying `prev` across the next iteration's `alloc` and comparing `cur == prev`
        //    must NOT collapse both epochs onto the same alignment constant!
        let overlap_eq = r#"
decl @__rust_alloc(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import

func @overlap_eq() -> i64 export {
block0:
  sz = iconst.i64 16
  al = iconst.i64 8
  p0 = call @__rust_alloc(sz, al)
  z = iconst.i64 0
  jump block1(p0, z)
block1(prev: i64, i: i64):
  p = call @__rust_alloc(sz, al)
  eq = icmp eq p, prev
  call @__rust_dealloc(prev, sz, al)
  one = iconst.i64 1
  i2 = iadd i, one
  lim = iconst.i64 2
  c = icmp ult i2, lim
  brif c, block1(p, i2), block2(p, eq)
block2(last: i64, res: i8):
  call @__rust_dealloc(last, sz, al)
  r = uext.i64 res
  return r
}
"#;
        assert!(!run_h2s(overlap_eq, "overlap_eq").1, "must reject unread pointer equality across overlapping epochs");

        // 8. Astra 6 P0-1a: top-tested index IV where bound-failure branch still advances the latch -> REJECT.
        let bad_idx_closure = r#"
decl @__rust_alloc_zeroed(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import

func @bad_idx_closure() -> i8 export {
block0:
  sz = iconst.i64 8
  al = iconst.i64 8
  p = call @__rust_alloc_zeroed(sz, al)
  z = iconst.i64 0
  jump block1(z)
block1(i: i64):
  one = iconst.i64 1
  c = icmp ne i, one
  brif c, block2, block3
block2:
  q = iadd p, i
  v = load.i8 q
  jump block3
block3:
  i2 = iadd i, one
  lim = iconst.i64 100
  done = icmp ult i2, lim
  brif done, block1(i2), block4
block4:
  call @__rust_dealloc(p, sz, al)
  r = iconst.i8 0
  return r
}
"#;
        assert!(!run_h2s(bad_idx_closure, "bad_idx_closure").1, "must reject top-tested index IV without latch dominance");

        // 9. Astra 6 P0-1b: top-tested pointer IV where bound-failure branch still advances the latch
        //    (using an independent iteration counter at the latch so bottom-tested matching cannot fire) -> REJECT.
        let bad_ptr_closure = r#"
decl @__rust_alloc_zeroed(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import

func @bad_ptr_closure() -> i8 export {
block0:
  sz = iconst.i64 8
  al = iconst.i64 8
  p = call @__rust_alloc_zeroed(sz, al)
  one = iconst.i64 1
  z = iconst.i64 0
  end1 = iadd p, one
  jump block1(p, z)
block1(cur: i64, cnt: i64):
  c = icmp ne cur, end1
  brif c, block2, block3
block2:
  v = load.i8 cur
  jump block3
block3:
  nxt = iadd cur, one
  cnt2 = iadd cnt, one
  lim = iconst.i64 100
  more = icmp ult cnt2, lim
  brif more, block1(nxt, cnt2), block4
block4:
  call @__rust_dealloc(p, sz, al)
  r = iconst.i8 0
  return r
}
"#;
        assert!(!run_h2s(bad_ptr_closure, "bad_ptr_closure").1, "must reject top-tested pointer IV without latch dominance");

        // 10. Astra 6 P0-2: intermediate `i8` width wrapping (`imul.i8` 129*2 wraps to 2, not 258!) -> REJECT.
        let i8_wrap = r#"
decl @__rust_alloc_zeroed(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import

func @i8_wrap(i8) -> i64 export {
block0(cond: i8):
  sz = iconst.i64 512
  al = iconst.i64 8
  p = call @__rust_alloc_zeroed(sz, al)
  a = iconst.i8 128
  b = iconst.i8 129
  x = select cond, a, b
  two = iconst.i8 2
  y = imul x, two
  z = uext.i64 y
  neg = iconst.i64 -256
  d = iadd z, neg
  c64 = iconst.i64 64
  off = imul d, c64
  q = iadd p, off
  lt = icmp ult q, p
  r = uext.i64 lt
  call @__rust_dealloc(p, sz, al)
  return r
}
"#;
        assert!(!run_h2s(i8_wrap, "i8_wrap").1, "must reject intermediate i8 overflow in dynamic range analysis");

        // 11. Astra 6 P1-2: real-slot promotion must reject out-of-bounds negative-offset `nonnull(p - 8)`.
        let oob_nonnull_read = r#"
decl @__rust_alloc_zeroed(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import

func @oob_nonnull_read() -> i64 export {
block0:
  sz = iconst.i64 16
  al = iconst.i64 8
  p = call @__rust_alloc_zeroed(sz, al)
  v = load.i64 p
  m8 = iconst.i64 -8
  q = iadd p, m8
  nn = nonnull.i64 q
  eq = icmp eq nn, p
  call @__rust_dealloc(p, sz, al)
  return v
}
"#;
        assert!(!run_h2s(oob_nonnull_read, "oob_nonnull_read").1, "must reject negative-offset NonNull on real-slot promotion");
    }
}
