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

fn try_one(f: &mut Function, cx: &PassCtx, us: &Users, incoming: &mut crate::util::IncomingEdges, has_incoming: &mut bool, ab: Block, ai: Inst) -> bool {
    let decls = cx.decls;
    let InstData::Call { callee, args } = *f.inst(ai) else { return false };
    let Some(ai_zeroed) = is_alloc_callee(decls, callee) else { return false };
    let aargs: SmallVec<[Value; 2]> = f.list(args).iter().map(|&v| f.resolve(v)).collect();
    if aargs.len() != 2 || f.num_results(ai) != 1 {
        return false;
    }
    let p = f.first_result(ai);
    let mut group: Vec<AllocSite> =
        vec![(ab, ai, iconst_of(f, aargs[0]).map(|(_, s)| s), iconst_of(f, aargs[1]).map(|(_, a)| a), ai_zeroed)];
    let mut params: Vec<(Value, Block)> = Vec::new();
    // Some param also holds a constant (the dangling pointer of an empty
    // `String`): fine for an allocation that is removed, not for a slot.
    let mut const_merge = false;
    // The pointer set, with the offset of each member from `p`: nonnull
    // views, constant offsets, and block params every incoming value of
    // which is one member (or the param itself).
    let mut set: FxHashMap<Value, i64> = Default::default();
    set.insert(p, 0);
    let mut work: Vec<Value> = vec![p];
    let mut cand: Vec<(Value, Block, usize)> = Vec::new();
    loop {
        while let Some(v) = work.pop() {
            let off = set[&v];
            for (_, i) in us.get(v) {
                match *f.inst(i) {
                    InstData::Unary { op: UnaryOp::NonNull, .. } => {
                        let r = f.first_result(i);
                        if set.insert(r, off).is_none() {
                            work.push(r);
                        }
                    }
                    InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } => {
                        let (x, y) = (f.resolve(x), f.resolve(y));
                        let k = if x == v { y } else { x };
                        let Some(k) = f.iconst_value(k) else { return false };
                        let Some(o) = off.checked_add(k) else { return false };
                        let r = f.first_result(i);
                        if set.insert(r, o).is_none() {
                            work.push(r);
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
            let mut off: Option<i64> = None;
            let mut with_const = false;
            let ok = incoming[b.index()].iter().all(|&(t, e)| {
                let a = f.resolve(f.list(edge(f, t, e as usize).args)[k]);
                if a == pv {
                    return true;
                }
                match set.get(&a) {
                    Some(&o) if off.is_none_or(|x| x == o) => {
                        off = Some(o);
                        true
                    }
                    Some(_) => false,
                    None => {
                        let k = iconst_of(f, a).is_some();
                        with_const |= k;
                        k
                    }
                }
            });
            match (ok, off) {
                (true, Some(o)) if i32::try_from(o).is_ok() => {
                    const_merge |= with_const;
                    set.insert(pv, o);
                    params.push((pv, b));
                    work.push(pv);
                    grew = true;
                    false
                }
                _ => true,
            }
        });
        if !grew {
            // A param also fed by another allocation: that one joins.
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
                    set.insert(root, 0);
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
    // Classify every use.
    let in_set = |f: &Function, v: Value| set.contains_key(&f.resolve(v));
    let off_of = |f: &Function, v: Value| set.get(&f.resolve(v)).copied();
    let in_bounds = |o: i64, n: u64| size.is_none_or(|s| o >= 0 && (o as u128) + (n as u128) <= s);
    let mut read = false;
    let mut nonnull_off_nonzero = false;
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
    for &(b, i) in &seen {
        if group.iter().any(|g| g.1 == i) {
            return false;
        }
        match *f.inst(i) {
            InstData::Unary { op: UnaryOp::NonNull, arg, .. } => {
                if off_of(f, arg) != Some(0) {
                    nonnull_off_nonzero = true;
                }
            }
            InstData::Binary { op: BinaryOp::Iadd, .. } => {}
            InstData::Load { flags, ty, addr, offset, .. } => {
                // A volatile access is observable however private the
                // allocation is: promoting it would drop or reorder it.
                if flags.contains(MemFlags::VOLATILE) {
                    return false;
                }
                // A derived offset can be near i64::MAX: a sum that does not
                // fit is outside every allocation, but must not wrap.
                let Some(o) = off_of(f, addr).and_then(|o| o.checked_add(offset as i64)) else {
                    return false;
                };
                if !in_bounds(o, ty.bytes() as u64) {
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
                let Some(o) = off_of(f, addr).and_then(|o| o.checked_add(offset as i64)) else {
                    return false;
                };
                if !in_bounds(o, f.value_type(value).bytes() as u64) {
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
                    if let Some(o) = off_of(f, a)
                        && !in_bounds(o, len.unwrap_or(0))
                    {
                        return false;
                    }
                }
                if kind != MemOpKind::Set && in_set(f, src) {
                    read = true;
                }
                if in_set(f, dst) {
                    writes.push((b, i));
                }
            }
            InstData::Icmp { cc: IntCC::Eq | IntCC::Ne, args: [x, y] } => {
                // Only against null, and ONLY at exact offset 0 (base pointer):
                // substituting a small alignment constant on unread elimination
                // would change `(p - align) == 0` from false to true.
                let (ptr, other) = if in_set(f, x) { (x, y) } else { (y, x) };
                if in_set(f, other) || off_of(f, ptr) != Some(0) || iconst_of(f, other).is_none_or(|(_, k)| k != 0) {
                    return false;
                }
            }
            InstData::Call { callee, args } => {
                let a: SmallVec<[Value; 4]> = f.list(args).iter().copied().collect();
                if callee_is(decls, callee, "__rust_dealloc") {
                    if a.len() != 3 || off_of(f, a[0]) != Some(0) || a[1..].iter().any(|&v| in_set(f, v)) {
                        return false;
                    }
                    deallocs.push((b, i));
                } else if is_mem_compare(decls, callee) {
                    if a.len() != 3 || in_set(f, a[2]) {
                        return false;
                    }
                    read = true;
                } else {
                    let Some(s) = crate::fnattr::summary_of(cx, callee) else { return false };
                    for (k, &v) in a.iter().enumerate() {
                        if in_set(f, v) && (!s.arg_nocapture(k) || (s.arg_null_tested(k) && off_of(f, v) != Some(0))) {
                            return false;
                        }
                    }
                    read = true;
                }
            }
            InstData::Brif { cond, .. } => {
                // A null test must test the exact base pointer (offset 0); the
                // edges may pass any set member on to params of the set.
                if in_set(f, cond) && off_of(f, cond) != Some(0) {
                    return false;
                }
            }
            // (An `invoke` only passes the pointer on, like a jump: its
            // call is a use of its own.)
            InstData::Jump { .. } | InstData::Invoke { .. } => {}
            _ => return false,
        }
    }
    let ty = f.value_type(p);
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
    let mut slot_size = 0u32;
    let slot = if !read {
        if nonnull_off_nonzero {
            return false;
        }
        // Never read: drop the writes too; what is left of the pointers
        // are null tests at offset 0, and they are not null (Lean Wave 26 T17).
        for &(b, i) in &writes {
            f.blocks[b.index()].insts.retain(|&x| x != i);
        }
        None
    } else {
        if const_merge {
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
        if (group.len() > 1 || !params.is_empty()) && !group_is_exclusive(f, us, &set, &params, &group) {
            return false;
        }
        // Zeroed allocations need valid pointer-sized `MemOp::Set` operands.
        let ptr_ty = if f.ptr_32 { Type::I32 } else { Type::I64 };
        if group.iter().any(|g| g.4) && ty != ptr_ty {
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
        // right at the original allocation point (Lean Wave 26 T13–T16):
        // handles loops (reallocation reset) and mixed plain+zeroed groups.
        if slot.is_some() && gzeroed {
            let (zbyte_i, zbyte_v) = make_const(f, Type::I8, 0).unwrap();
            let (zlen_i, zlen_v) = make_const(f, ty, slot_size as u128).unwrap();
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
    if let Some(slot) = slot {
        // The params are the slot too (at their offset).
        for &(pv, pb) in &params {
            let (ni, nv) = make1(f, InstData::StackAddr { slot, offset: set[&pv] as i32 }, ty);
            f.blocks[pb.index()].insts.insert(0, ni);
            f.replace_uses(pv, nv);
        }
        // ... and no longer params: an aliased value must not stay in the
        // param list of its block (invalid IR), and the edges would keep
        // passing the address on (an escape, for `sroa`).
        let mut done: SmallVec<[Block; 2]> = SmallVec::new();
        for &(_, pb) in &params {
            if done.contains(&pb) {
                continue;
            }
            done.push(pb);
            let keep: SmallVec<[bool; 8]> = f.block_params(pb).iter().map(|v| !params.iter().any(|p| p.0 == *v)).collect();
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

/// No allocation of the group runs while a pointer of the group may still
/// be used: one slot can then hold whichever of them was made last.
fn group_is_exclusive(f: &Function, us: &Users, set: &FxHashMap<Value, i64>, params: &[(Value, Block)], group: &[AllocSite]) -> bool {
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
}
