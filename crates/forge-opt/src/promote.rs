//! Loop scalar promotion: a memory location that a loop keeps loading and
//! storing becomes a register for the length of the loop.
//!
//! ```text
//! p: jump h(0)                         p: v0 = load a+8
//! h(i): x = load a+8                      jump h(0, v0)
//!       store x ^ i, a+8        =>     h(i, x): ...
//!       c = icmp ...                        c = icmp ...
//!       brif c, h(i + 1), e                 brif c, h(i + 1, x ^ i), e'
//!                                      e': store x ^ i, a+8
//!                                          jump e
//! ```
//! `acc ^= f(i)` through `&mut acc` (a closure's capture once its call is
//! inlined, a struct field behind `&mut self`) otherwise waits on the store
//! of the turn before at every turn.
//!
//! A location `(base, offset, type)` with an address made outside the loop
//! is promoted when:
//! * the loop has one preheader (ending in a jump to the header), no atomic
//!   or fence, and unwind pads are outside the loop;
//! * every access of the loop that may touch the location's bytes is a
//!   plain (not volatile) load or store of exactly that location and type,
//!   except that a rare side call that may access it or unwind can get a
//!   writeback before the call and, if it may write, a reload on normal
//!   return ([`AliasInfo`]);
//! * a store of the location runs on every path from the header to each
//!   exit (so the store added on the exit edge writes only where the loop
//!   would have written: never to memory the loop only reads, nor when the
//!   loop leaves before its first store), or the location is in a stack
//!   slot that nothing outside this function can point into before or
//!   during the loop, and the loop makes no non-cold call (or no call on
//!   targets without cold-call exemption): a store on an exit that
//!   no store reached writes back the value loaded in the preheader, which
//!   no one else can read or write in between. A branch that only stored
//!   (`if p { count += 1 }` on a `count` that `println!` borrows after the
//!   loop) then only computes the value, and if-conversion takes it;
//! * if a load may read the value the location had before the loop, that
//!   value is loaded in the preheader, which must not fault there: a stack
//!   slot or a dereferenceable argument in bounds, a location the code
//!   before the loop already loaded, or one the loop accesses before any
//!   call or trap on every turn of an innermost loop (a loop that runs at
//!   least once, since the stores run before every exit). Otherwise the
//!   value entering the loop is never read and is a zero.
//!
//! The value is threaded through block params of the loop's blocks, loads
//! become the value, stores update it, and each normal exit stores it (in
//! a block of its own unless the exit has no other predecessor). Unwind
//! edges leave memory as the invoking call left it.
//!
//! When the stores cannot move to the exits (a path leaves before any
//! store), the loads alone may still go: the stores stay where they are,
//! so memory holds the value at every point as before, and each load
//! becomes the value of the store before it, or of the load in the
//! preheader. That needs only that whatever else in the loop may write the
//! location (a store or copy through another pointer, a call) is followed
//! by a store of it before any load: `Vec::push` writes the element and
//! may call `grow_one` before it stores `len + 1`. Reads and exits are
//! fine. A loop with a call on every turn keeps its loads:
//! across the call, the value would take a callee-saved register or a
//! spill, whose reload is the load it saved (`str::split`'s cursor around
//! its `memchr`). A call off the path to the latches (the `grow_one` of a
//! `Vec::push`) runs only on the turns that take it, except on x86-64: with
//! six callee-saved registers (eight on Windows, ten on arm64), a value
//! live across any call of the loop tends to live in a stack slot, whose
//! reload is the load it saved (`miniz_oxide`'s `decompress_fast`). A loop
//! keeps at most [`MAX_KEPT`] such values.
//!
//! The value entering such a loop may also be loaded when the header only
//! tests whether to run the body (pure instructions and a `brif` that
//! leaves on one side), and every path into the body reaches an access of
//! the location before it can leave, call anything, trap or come back: the
//! test is copied to the end of the preheader, and the load goes on the
//! edge that enters, where the first turn would make it anyway.
//!
//! ```text
//! h(i): n = load a+8                 p: v0 = load a+8
//!       c = icmp ult n, 4               jump h(0, v0)
//!       brif c, x, s           =>    h(i, n): c = icmp ult n, 4
//! s:    store n - 4, a+8                      brif c, x, s
//!       jump h(i + 1)                s:       store n - 4, a+8
//!                                             jump h(i + 1, n - 4)
//! ```
//! A decoder's input cursor (`in_iter.len`, refilled in a branch of the
//! loop, tested at its top, left as is on the way out) then no longer
//! waits on its own store at every turn, nor does the `len` of a `Vec`
//! that `for &x in data { v.push(..) }` grows (`postcard` writing varints).
//!
//! ```text
//! p: jump h(a)                       p: c' = icmp eq a, end
//! h(i): c = icmp eq i, end              brif c', x, q
//!       brif c, x, s           =>    q: n0 = load v+16
//! s:    n = load v+16                   jump h(a, n0)
//!       ...                          h(i, n): c = icmp eq i, end
//! ```

use forge_ir::analysis::{Cfg, DomTree, Loop, LoopInfo};
use forge_ir::*;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::alias::{AliasInfo, Base, Loc, decompose, loc};
use crate::util::*;

/// Promotions per run (each recomputes the analyses).
const MAX_PROMOTIONS: usize = 32;
/// Memory instructions of a loop that are checked against a location.
const MAX_MEM: usize = 256;
/// Instructions of a header copied in front of its loop as a guard.
const MAX_GUARD: usize = 8;
/// Locations a loop keeps in registers with their stores kept: SHA-512's
/// eight state words, loaded at the top of each block and stored at its
/// end, took 53 more stack accesses on x86-64 that way (+1.2% on Zen 4).
const MAX_KEPT: usize = 4;
/// Vector locations (`v128`/`v256`) a loop may promote at once so promoted
/// SIMD accumulators stay within the 16-register XMM/YMM budget.
const MAX_VEC_PROMOTIONS: usize = 4;

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    promote_loops(f, cx, None)
}

pub(crate) fn run_after_vectorize(f: &mut Function, cx: &PassCtx) -> bool {
    let mut headers = Vec::new();
    if !promote_loops(f, cx, Some(&mut headers)) {
        return false;
    }
    for h in headers {
        crate::vectorize::retry_promoted(f, cx, h);
    }
    true
}

fn promote_loops(f: &mut Function, cx: &PassCtx, mut retry: Option<&mut Vec<Block>>) -> bool {
    if !may_have_loops(f) {
        return false;
    }
    let mut changed = false;
    let mut guarded = false;
    let mut unstored: Vec<Block> = Vec::new();
    let mut remaining = MAX_PROMOTIONS;
    while remaining > 0 {
        match promote_one(f, cx, remaining, retry.as_deref_mut()) {
            Some((applied, g, u)) => {
                remaining = remaining.saturating_sub(applied);
                guarded |= g;
                unstored.extend(u);
            }
            None => break,
        }
        changed = true;
    }
    // A loop entered behind a copy of its test now has the test decided on
    // entry: it rotates, with the test at the end of its latch only.
    if guarded {
        crate::run_pass("rotate", f, cx);
    }
    // A branch of a loop that only stored now only computes the value it
    // stored (`if p { count += 1 }`): if-conversion takes it, in those
    // loops only.
    if !unstored.is_empty() && !crate::options().disabled.iter().any(|d| d == "ifconv") {
        let mut blocks = BitSet::new(f.blocks.len());
        for b in unstored {
            blocks.insert(b.index());
        }
        crate::ifconv::run_in(f, &blocks);
    }
    changed
}

/// What a promotion does.
struct Plan {
    base: Base,
    off: i32,
    ty: Type,
    /// The loads and stores that go away.
    accesses: SmallVec<[Inst; 8]>,
    /// Whether the value entering the loop is read (and so loaded).
    load_init: bool,
    /// The init load cannot fault where it is placed (in bounds of a slot
    /// or a dereferenceable argument).
    init_notrap: bool,
    load_flags: MemFlags,
    store_flags: MemFlags,
    /// Only the loads go: the stores stay, and the exits store nothing.
    keep_stores: bool,
    /// The init load is safe only once the header's test enters the body:
    /// the test is copied in front of the loop ([`guard`]).
    guard: bool,
    /// Some exit is reached without a store: the loop keeps branches that
    /// only stored, and now only compute the value.
    unstored_exit: bool,
    /// Cold/rare non-dominating calls/invokes inside the loop where the
    /// promoted register value must be written back to memory before the call
    /// (`!keep_stores` only).
    writebacks: SmallVec<[Inst; 2]>,
    /// Cold/rare non-dominating clobber calls/invokes inside the loop where
    /// the promoted register value must be reloaded from memory after the call.
    reloads: SmallVec<[Inst; 2]>,
}

struct LoopScan {
    ph: Block,
    in_loop: BitSet,
    latches: SmallVec<[Block; 2]>,
    mem: Vec<Inst>,
    unwinds: bool,
}

/// Promotes non-aliasing locations across one or more independent loops in a
/// single analysis pass, returning `(applied_count, guarded, unstored_blocks)`.
fn promote_one(
    f: &mut Function,
    cx: &PassCtx,
    max_apply: usize,
    mut retry: Option<&mut Vec<Block>>,
) -> Option<(usize, bool, Vec<Block>)> {
    let ana = analyses_loops(f);
    let (cfg, dt, li) = (&ana.cfg, ana.dt(), ana.li());
    if li.loops.is_empty() {
        return None;
    }
    let mut alias: Option<AliasInfo> = None;
    let iblock = inst_blocks(f);
    // Scan each loop's preheader and memory instructions at most once across
    // both `keep_stores` passes.
    let mut scans: Vec<Option<Option<LoopScan>>> = (0..li.loops.len()).map(|_| None).collect();
    let mut total_applied = 0usize;
    let mut unstored_all: Vec<Block> = Vec::new();
    let mut touched_loops = BitSet::new(li.loops.len());
    let mut touched_blocks = BitSet::new(f.blocks.len());
    let mut touched_headers: SmallVec<[Block; 8]> = SmallVec::new();
    // Innermost loops first: what they store on exit is then in the loop
    // around them, which may promote it again. With the stores kept,
    // outermost first: the value threaded through the outer loop is that
    // of its inner loops too, where a promotion of its own would carry a
    // twin of it.
    for keep_stores in [false, true] {
        // After promoting any store-moving loop in the first pass, let the
        // next `promote_one` round refresh analyses before trying `keep_stores`.
        if keep_stores && total_applied > 0 {
            break;
        }
        for k in 0..li.loops.len() {
            if total_applied >= max_apply {
                break;
            }
            let li_idx = if keep_stores { k } else { li.loops.len() - 1 - k };
            if touched_loops.contains(li_idx) {
                continue;
            }
            let l = &li.loops[li_idx];
            // If an earlier promoted loop in this round dominates this loop,
            // values replaced in that loop could appear in this one; defer to
            // the next round with fresh analyses.
            if touched_headers.iter().any(|&dh| dt.dominates(dh, l.header)) {
                continue;
            }
            let scan = scans[li_idx].get_or_insert_with(|| {
                let mut in_loop = BitSet::new(f.blocks.len());
                for &b in &l.blocks {
                    in_loop.insert(b.index());
                }
                let ph = preheader(f, cfg, l, &in_loop)?;
                let (mem, unwinds) = memory_insts(f, cx, l, &in_loop)?;
                let latches: SmallVec<[Block; 2]> = cfg
                    .preds(l.header)
                    .iter()
                    .copied()
                    .filter(|p| in_loop.contains(p.index()))
                    .collect();
                Some(LoopScan { ph, in_loop, latches, mem, unwinds })
            });
            let Some(scan) = scan.as_ref() else { continue };
            let ph = scan.ph;
            if touched_blocks.contains(ph.index()) || l.blocks.iter().any(|&b| touched_blocks.contains(b.index())) {
                continue;
            }
            let in_loop = &scan.in_loop;
            let latches = &scan.latches;
            let mem = &scan.mem;
            let unwinds = scan.unwinds;
            // An unwind edge would leave without the store on exit unless
            // every unwinding call is a rare/cold non-dominating side call
            // where we write the register value back immediately before the
            // call. With the stores kept, a non-cold call on every turn (on
            // x86-64, any non-cold/non-rare call) would cost what the loads
            // save. Cold/rare calls stay out of the hot loop and split
            // registers only in the cold tail.
            let on_every_turn = |i: Inst| latches.iter().any(|&p| dt.dominates(iblock[i.index()], p));
            let is_cold_call = |i: Inst| is_rare_side_call(f, cx, cfg, l, in_loop, &iblock, i, on_every_turn(i), true);
            let has_non_rare_unwind = unwinds
                && mem.iter().any(|&i| {
                    let ib = iblock[i.index()];
                    let is_inv = invoke_normal_of(f, i, ib).is_some();
                    (is_inv || cx.call_may_unwind(f, i))
                        && (!is_cold_call(i)
                            || !matches!(f.inst(i), InstData::Call { .. })
                            || invoke_normal_of(f, i, ib).is_some_and(|nb| !in_loop.contains(nb.index())))
                });
            if (!keep_stores && has_non_rare_unwind)
                || (keep_stores
                    && mem.iter().any(|&i| {
                        matches!(f.inst(i), InstData::Call { .. } | InstData::CallIndirect { .. })
                            && !is_cold_call(i)
                            && (cx.decls.x86_64 || on_every_turn(i))
                    }))
            {
                continue;
            }
            let has_cold_call = keep_stores
                && mem.iter().any(|&i| {
                    let ib = iblock[i.index()];
                    ib != l.header && matches!(f.inst(i), InstData::Call { .. }) && is_cold_call(i)
                });
            // Vector registers (XMM/YMM, upper half of AArch64 Q) are caller-saved
            // across C ABI calls, so only promote vectors in loops free of non-cold calls.
            let has_non_cold_vec_call = !keep_stores
                && mem.iter().any(|&i| {
                    matches!(f.inst(i), InstData::Call { .. } | InstData::CallIndirect { .. })
                        && !is_rare_side_call(f, cx, cfg, l, in_loop, &iblock, i, on_every_turn(i), false)
                });
            // Candidates: locations stored with an address made outside, plus
            // (with `keep_stores` and a cold call like `RawVec::grow_one`) hot
            // stack-slot loads whose only loop writes come from that cold call.
            let mut cands: SmallVec<[(Base, i64, Type); 4]> = SmallVec::new();
            for &i in mem {
                let (flags, ty, addr, offset) = match *f.inst(i) {
                    InstData::Store { flags, value, addr, offset } => (flags, f.value_type(value), addr, offset),
                    InstData::Load { flags, ty, addr, offset } if has_cold_call && !f.blocks[iblock[i.index()].index()].cold => {
                        (flags, ty, addr, offset)
                    }
                    _ => continue,
                };
                let vec_ok = !keep_stores && !has_non_cold_vec_call && matches!(ty, Type::V128 | Type::V256);
                if flags.contains(MemFlags::VOLATILE) || !(ty.is_int() || ty.is_float() || vec_ok) {
                    continue;
                }
                let (base, off) = decompose(f, addr, i64::from(offset));
                let is_store = matches!(f.inst(i), InstData::Store { .. });
                let invariant = match base {
                    Base::Val(v) if is_store => defined_outside(f, &iblock, v, in_loop),
                    Base::Slot(_) => true,
                    Base::Sym(_) if is_store => true,
                    _ => false,
                };
                if invariant && i32::try_from(off).is_ok() && !cands.contains(&(base, off, ty)) {
                    cands.push((base, off, ty));
                }
            }
            // Nothing to check: the facts would not be asked for.
            if cands.is_empty() {
                continue;
            }
            let mut rpo_blocks: SmallVec<[Block; 16]> = l.blocks.iter().copied().filter(|b| dt.is_reachable(*b)).collect();
            rpo_blocks.sort_unstable_by_key(|b| dt.rpo_index[b.index()]);
            let mem_locs: SmallVec<[Option<(Loc, Type)>; 16]> = mem.iter().map(|&i| mem_loc(f, i)).collect();
            let a = alias.get_or_insert_with(|| AliasInfo::compute_with_lower_bounds_rpo(f, &dt.rpo, cx));
            let has_invoke_reload = |f: &Function, plan: &Plan| {
                plan.reloads.iter().any(|&c| invoke_normal_of(f, c, iblock[c.index()]).is_some())
            };
            let rem = max_apply - total_applied;
            let mut plans: SmallVec<[Plan; 4]> = SmallVec::new();
            let mut too_many = false;
            let mut vec_promoted = f.block_params(l.header).iter().filter(|&&p| f.value_type(p).is_vector()).count();
            for (base, off, ty) in cands {
                if ty.is_vector() && vec_promoted >= MAX_VEC_PROMOTIONS {
                    continue;
                }
                let Some(plan) = check(f, cx, cfg, dt, li, l, in_loop, &rpo_blocks, latches, ph, mem, &mem_locs, &iblock, a, base, off, ty, keep_stores) else {
                    continue;
                };
                if ty.is_vector() {
                    vec_promoted += 1;
                }
                plans.push(plan);
                if keep_stores {
                    // Each value kept is a register for the whole loop, next to
                    // the stores that still run: past a few, they only spill.
                    if plans.len() > MAX_KEPT {
                        too_many = true;
                        break;
                    }
                } else {
                    let last = plans.last().unwrap();
                    if plans.len() >= rem || last.guard || has_invoke_reload(f, last) {
                        break;
                    }
                }
            }
            if too_many || plans.is_empty() {
                continue;
            }
            let first = &plans[0];
            if first.guard || has_invoke_reload(f, first) {
                // Guarding or splitting an invoke edge mutates the loop's own
                // CFG; if we already applied promotions to earlier loops, defer
                // this loop to the next round, otherwise apply it and return.
                if total_applied > 0 {
                    continue;
                }
                let plan = plans.into_iter().next().unwrap();
                let ph = if plan.guard { guard(f, l, ph) } else { ph };
                let unstored = if plan.unstored_exit { l.blocks.clone() } else { Vec::new() };
                apply(f, cfg, &rpo_blocks, l, in_loop, ph, &plan);
                return Some((1, plan.guard, unstored));
            }
            let mut loop_applied = 0usize;
            let mut loop_unstored = false;
            for plan in plans {
                if total_applied + loop_applied >= max_apply || plan.guard || has_invoke_reload(f, &plan) {
                    break;
                }
                loop_unstored |= plan.unstored_exit;
                apply(f, cfg, &rpo_blocks, l, in_loop, ph, &plan);
                loop_applied += 1;
            }
            if loop_applied > 0 {
                // Only sinking stores can turn a memory recurrence into a
                // load-only reduction. A guarded load or invoke split above
                // cannot do that. Keep one candidate per promoted self-loop.
                if !keep_stores
                    && !unwinds
                    && l.blocks.len() == 1
                    && let Some(headers) = retry.as_deref_mut()
                    && !headers.contains(&l.header)
                    && let InstData::Jump { dest } = *f.inst(f.terminator(ph).unwrap())
                    && !crate::rangever::is_vector_tail(f, cfg, dt, li, ph, f.list(dest.args))
                {
                    headers.push(l.header);
                }
                total_applied += loop_applied;
                if loop_unstored {
                    unstored_all.extend_from_slice(&l.blocks);
                }
                touched_headers.push(l.header);
                touched_blocks.insert(ph.index());
                for &b in &l.blocks {
                    touched_blocks.insert(b.index());
                    if !keep_stores {
                        for &s in cfg.succs(b) {
                            if !in_loop.contains(s.index()) {
                                touched_blocks.insert(s.index());
                            }
                        }
                    }
                }
                // Mark this loop and its enclosing ancestors (and any child
                // loops when `keep_stores` runs outermost-first) so they wait
                // for a fresh analysis pass.
                touched_loops.insert(li_idx);
                let mut parent = l.parent;
                while let Some(pi) = parent {
                    touched_loops.insert(pi as usize);
                    parent = li.loops[pi as usize].parent;
                }
                if keep_stores {
                    for (ci, child) in li.loops.iter().enumerate() {
                        if in_loop.contains(child.header.index()) {
                            touched_loops.insert(ci);
                        }
                    }
                }
            }
        }
    }
    (total_applied > 0).then_some((total_applied, false, unstored_all))
}

/// The loop's only predecessor outside it, if it ends in a jump to the
/// header, and no other block of the loop is entered from outside.
fn preheader(f: &Function, cfg: &Cfg, l: &Loop, in_loop: &BitSet) -> Option<Block> {
    let mut outside = cfg.preds(l.header).iter().copied().filter(|p| !in_loop.contains(p.index()));
    let ph = outside.next()?;
    if outside.any(|p| p != ph) {
        return None;
    }
    let t = f.terminator(ph)?;
    if !matches!(*f.inst(t), InstData::Jump { dest } if dest.block == l.header) {
        return None;
    }
    let entered_elsewhere = l.blocks.iter().any(|&b| b != l.header && cfg.preds(b).iter().any(|p| !in_loop.contains(p.index())));
    (!entered_elsewhere).then_some(ph)
}

/// The loop's loads, stores, copies and calls, and whether one of its
/// calls may unwind, or `None` if something in it rules out promotion
/// altogether: an `invoke` whose unwind pad is inside the loop, an atomic or
/// a fence (other threads may read or write the location in between), or
/// another memory access. When stores move to the exits, each unwinding
/// call needs a writeback before it so its cleanup sees current memory.
fn memory_insts(f: &Function, cx: &PassCtx, l: &Loop, in_loop: &BitSet) -> Option<(Vec<Inst>, bool)> {
    let mut mem = Vec::new();
    let mut unwinds = false;
    for &b in &l.blocks {
        for &i in f.block_insts(b) {
            match *f.inst(i) {
                InstData::Load { .. } | InstData::Store { .. } | InstData::MemOp { .. } | InstData::Lifetime { .. } => mem.push(i),
                InstData::Call { callee, .. } => {
                    // Pure register-to-register backend intrinsics lower to a
                    // single target instruction with no memory, unwind, or
                    // call-clobber effects.
                    if is_pure_backend_intrinsic(cx.decls.func(callee)) {
                        continue;
                    }
                    unwinds |= cx.call_may_unwind(f, i);
                    mem.push(i);
                }
                InstData::CallIndirect { .. } => {
                    unwinds |= cx.call_may_unwind(f, i);
                    mem.push(i);
                }
                InstData::Invoke { unwind, .. } => {
                    if in_loop.contains(unwind.block.index()) {
                        return None;
                    }
                    unwinds = true;
                }
                ref d if d.reads_memory() || d.writes_memory() => return None,
                _ => {}
            }
        }
    }
    (mem.len() <= MAX_MEM).then_some((mem, unwinds))
}

fn invoke_normal_of(f: &Function, c: Inst, cb: Block) -> Option<Block> {
    let insts = f.block_insts(cb);
    if insts.len() >= 2
        && insts[insts.len() - 2] == c
        && let InstData::Invoke { normal, .. } = *f.inst(insts[insts.len() - 1])
    {
        return Some(normal.block);
    }
    None
}

/// Whether `i` is a cold or rare non-dominating side call inside loop `l`:
/// either in a cold block, calling a cold/noreturn callee, or in a small
/// single-predecessor equality-guarded call triangle (e.g. `if len == cap { grow(); }`)
/// that immediately rejoins the bypass arm of the `brif`.
#[allow(clippy::too_many_arguments)]
fn is_rare_side_call(
    f: &Function,
    cx: &PassCtx,
    cfg: &Cfg,
    l: &Loop,
    in_loop: &BitSet,
    iblock: &[Block],
    i: Inst,
    on_every_turn: bool,
    allow_eq_triangle: bool,
) -> bool {
    let cb = iblock[i.index()];
    if cb == l.header || on_every_turn {
        return false;
    }
    if f.blocks[cb.index()].cold {
        return true;
    }
    let InstData::Call { callee, .. } = *f.inst(i) else {
        return false;
    };
    let d = cx.decls.func(callee);
    if d.cold || d.noreturn {
        return true;
    }
    if !allow_eq_triangle {
        return false;
    }
    let preds = cfg.preds(cb);
    if preds.len() != 1 {
        return false;
    }
    let p = preds[0];
    if !in_loop.contains(p.index()) {
        return false;
    }
    let Some(pt) = f.terminator(p) else { return false };
    let InstData::Brif { cond, then_dest, else_dest } = *f.inst(pt) else { return false };
    let (join, taken_on_true) = if then_dest.block == cb && else_dest.block != cb {
        (else_dest.block, true)
    } else if else_dest.block == cb && then_dest.block != cb {
        (then_dest.block, false)
    } else {
        return false;
    };
    if !in_loop.contains(join.index()) {
        return false;
    }
    let rare_cond = match f.value_inst_data(f.resolve(cond)) {
        Some(&InstData::Icmp { cc: IntCC::Eq, args: [a, b] }) => {
            taken_on_true && iconst_of(f, a).is_none() && iconst_of(f, b).is_none()
        }
        Some(&InstData::Icmp { cc: IntCC::Ne, args: [a, b] }) => {
            !taken_on_true && iconst_of(f, a).is_none() && iconst_of(f, b).is_none()
        }
        _ => false,
    };
    if !rare_cond {
        return false;
    }
    let Some(ct) = f.terminator(cb) else { return false };
    let rejoins = match *f.inst(ct) {
        InstData::Jump { dest } => dest.block == join,
        InstData::Invoke { normal, .. } => normal.block == join,
        _ => false,
    };
    if !rejoins {
        return false;
    }
    let non_const = f.block_insts(cb).iter().filter(|&&x| {
        !matches!(f.inst(x), InstData::Iconst { .. } | InstData::Fconst { .. } | InstData::Jump { .. } | InstData::Invoke { .. })
    }).count();
    non_const <= 8
}

fn defined_outside(f: &Function, iblock: &[Block], v: Value, in_loop: &BitSet) -> bool {
    match f.value_def(v) {
        ValueDef::Param(b, _) => !in_loop.contains(b.index()),
        ValueDef::Result(i, _) => iblock.get(i.index()).is_none_or(|b| !b.is_valid() || !in_loop.contains(b.index())),
        ValueDef::Alias(_) => false,
    }
}

fn mem_loc(f: &Function, i: Inst) -> Option<(Loc, Type)> {
    match *f.inst(i) {
        InstData::Load { ty, addr, offset, .. } => Some((loc(f, addr, i64::from(offset), u64::from(ty.bytes())), ty)),
        InstData::Store { value, addr, offset, .. } => {
            let ty = f.value_type(value);
            Some((loc(f, addr, i64::from(offset), u64::from(ty.bytes())), ty))
        }
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn check(
    f: &Function,
    cx: &PassCtx,
    cfg: &Cfg,
    dt: &DomTree,
    li: &LoopInfo,
    l: &Loop,
    in_loop: &BitSet,
    blocks: &[Block],
    latches: &[Block],
    ph: Block,
    mem: &[Inst],
    mem_locs: &[Option<(Loc, Type)>],
    iblock: &[Block],
    a: &AliasInfo,
    base: Base,
    off: i64,
    ty: Type,
    keep_stores: bool,
) -> Option<Plan> {
    let size = u64::from(ty.bytes());
    let target = Loc { base, off, size };
    let mut accesses: SmallVec<[Inst; 8]> = SmallVec::new();
    let mut load_flags = MemFlags(!0);
    let mut store_flags = MemFlags(!0);
    let mut any_load = false;
    let mut any_store = false;
    // What else may write the location, with the stores kept.
    let mut clobbers: SmallVec<[Inst; 4]> = SmallVec::new();
    for (&i, &ml) in mem.iter().zip(mem_locs) {
        if let Some((l2, t2)) = ml {
            if l2 == target && t2 == ty {
                let (InstData::Load { flags, .. } | InstData::Store { flags, .. }) = *f.inst(i) else { unreachable!() };
                // A `readonly` load promises nothing writes the location.
                if flags.contains(MemFlags::VOLATILE) || flags.contains(MemFlags::READONLY) {
                    return None;
                }
                if matches!(f.inst(i), InstData::Load { .. }) {
                    any_load = true;
                    load_flags = MemFlags(load_flags.0 & flags.0);
                } else {
                    any_store = true;
                    store_flags = MemFlags(store_flags.0 & flags.0);
                }
                accesses.push(i);
            } else if (!keep_stores || matches!(f.inst(i), InstData::Store { .. })) && a.may_alias_at(iblock[i.index()], i, &l2, &target) {
                // With the stores kept, memory is up to date for what reads
                // it, and what writes it is checked below.
                if !keep_stores {
                    return None;
                }
                clobbers.push(i);
            }
            continue;
        }
        match *f.inst(i) {
            InstData::MemOp { kind, args: [d, s, n] } => {
                let len = iconst_of(f, n).map_or(u64::MAX, |(_, k)| k as u64);
                let ib = iblock[i.index()];
                let writes = a.may_alias_at(ib, i, &loc(f, d, 0, len), &target);
                if !keep_stores && (writes || (kind != MemOpKind::Set && a.may_alias_at(ib, i, &loc(f, s, 0, len), &target))) {
                    return None;
                }
                if writes {
                    clobbers.push(i);
                }
            }
            // The location must stay live for the whole loop: its exit
            // stores would write a dead slot.
            InstData::Lifetime { slot, .. } => {
                let whole = Loc { base: Base::Slot(slot), off: 0, size: u64::from(f.slots[slot.index()].size) };
                if a.may_alias_at(iblock[i.index()], i, &whole, &target) {
                    return None;
                }
            }
            _ => {
                if !keep_stores {
                    let ib = iblock[i.index()];
                    let may_read = a.call_may_read(f, cx, i, &target);
                    let may_write = a.call_may_write(f, cx, i, &target);
                    let may_unwind = cx.call_may_unwind(f, i) || invoke_normal_of(f, i, ib).is_some();
                    if may_read || may_write || may_unwind {
                        clobbers.push(i);
                    }
                } else if a.call_may_write(f, cx, i, &target) {
                    clobbers.push(i);
                }
            }
        }
    }
    // Keeping the stores gains only the loads.
    if keep_stores && !any_load {
        return None;
    }
    // Which loads may read the value from before the loop, and whether each
    // exit is behind a store: the value "since the header" is the entry
    // value until a store, iterated over the loop's edges.
    let is_access = |i: Inst| accesses.contains(&i);
    let mut out_init = BitSet::new(f.blocks.len());
    let mut load_init = false;
    loop {
        let mut grew = false;
        for &b in blocks {
            let mut init = b == l.header || cfg.preds(b).iter().any(|p| in_loop.contains(p.index()) && out_init.contains(p.index()));
            for &i in f.block_insts(b) {
                if !is_access(i) {
                    continue;
                }
                match f.inst(i) {
                    InstData::Load { .. } => load_init |= init,
                    _ => init = false,
                }
            }
            if init && out_init.insert(b.index()) {
                grew = true;
            }
        }
        if !grew {
            break;
        }
    }
    let can_reload_loc = match base {
        Base::Slot(s) => off >= 0 && off + size as i64 <= i64::from(f.slots[s.index()].size),
        Base::Val(v) => {
            let params = f.entry_block().map(|e| f.block_params(e)).unwrap_or(&[]);
            f.deref_args.iter().chain(&f.ro_args).any(|&(k, n)| params.get(k as usize) == Some(&v) && off >= 0 && off + size as i64 <= i64::from(n))
        }
        _ => false,
    };
    // Wave 32 (Lean T3.1–T3.2): the `if len == cap { grow(v) }` triangle of
    // a `&mut Vec` header is rare like that of a stack-slot header when the
    // header is a `noalias` parameter dereferenceable over the promoted
    // field: no other pointer of this function reaches it, and the field can
    // be reloaded after the grow call. (A grow call whose unwind edge leaves
    // the loop is still rejected below.)
    let noalias_val = match base {
        Base::Val(v) => {
            let params = f.entry_block().map(|e| f.block_params(e)).unwrap_or(&[]);
            params.iter().position(|&p| p == v).is_some_and(|k| f.noalias_args.contains(&(k as u32)))
        }
        _ => false,
    };
    let allow_eq_triangle = matches!(base, Base::Slot(_)) || (noalias_val && can_reload_loc);
    if keep_stores
        && cx.decls.x86_64
        && !allow_eq_triangle
        && mem.iter().any(|&i| {
            let ib = iblock[i.index()];
            let on_every = latches.iter().any(|&lat| dt.dominates(ib, lat));
            matches!(f.inst(i), InstData::Call { .. } | InstData::CallIndirect { .. })
                && !is_rare_side_call(f, cx, cfg, l, in_loop, iblock, i, on_every, false)
        })
    {
        return None;
    }
    let mut writebacks: SmallVec<[Inst; 2]> = SmallVec::new();
    let mut reloads: SmallVec<[Inst; 2]> = SmallVec::new();
    let mut unreloadable: SmallVec<[Inst; 4]> = SmallVec::new();
    if !keep_stores {
        if !any_store {
            return None;
        }
        if !clobbers.is_empty() {
            let init_before = |target_inst: Inst| -> bool {
                let tb = iblock[target_inst.index()];
                let mut init = tb == l.header || cfg.preds(tb).iter().any(|p| in_loop.contains(p.index()) && out_init.contains(p.index()));
                for &i in f.block_insts(tb) {
                    if i == target_inst {
                        return init;
                    }
                    if is_access(i) && matches!(f.inst(i), InstData::Store { .. }) {
                        init = false;
                    }
                }
                init
            };
            for &c in &clobbers {
                let cb = iblock[c.index()];
                let on_every = latches.iter().any(|&lat| dt.dominates(cb, lat));
                if !matches!(f.inst(c), InstData::Call { .. })
                    || !is_rare_side_call(f, cx, cfg, l, in_loop, iblock, c, on_every, allow_eq_triangle)
                    || invoke_normal_of(f, c, cb).is_some_and(|nb| !in_loop.contains(nb.index()))
                {
                    return None;
                }
                let unstored_at_call = init_before(c);
                if unstored_at_call {
                    let Base::Slot(s) = base else { return None };
                    if !(off >= 0 && off + size as i64 <= i64::from(f.slots[s.index()].size) && a.slot_unseen_in(s, &l.blocks)) {
                        return None;
                    }
                    load_init = true;
                }
                writebacks.push(c);
                if a.call_may_write(f, cx, c, &target) {
                    if !can_reload_loc {
                        return None;
                    }
                    reloads.push(c);
                }
            }
            let has_hot_store = accesses.iter().any(|&i| {
                let ib = iblock[i.index()];
                matches!(f.inst(i), InstData::Store { .. })
                    && !f.blocks[ib.index()].cold
                    && !writebacks.iter().any(|&c| iblock[c.index()] == ib)
            });
            if !has_hot_store {
                return None;
            }
            if !any_load && (load_init || !reloads.is_empty()) {
                load_flags = MemFlags(store_flags.0 & (MemFlags::NOTRAP.0 | MemFlags::ALIGNED.0 | MemFlags::STACK.0));
            }
        }
    } else if !clobbers.is_empty() && !stored_before_read(f, cfg, in_loop, blocks, &accesses, &clobbers) {
        for &c in &clobbers {
            let cb = iblock[c.index()];
            let on_every = latches.iter().any(|&lat| dt.dominates(cb, lat));
            let is_cold_reloadable = can_reload_loc
                && matches!(f.inst(c), InstData::Call { .. })
                && is_rare_side_call(f, cx, cfg, l, in_loop, iblock, c, on_every, allow_eq_triangle)
                && match invoke_normal_of(f, c, cb) {
                    Some(nb) => in_loop.contains(nb.index()),
                    None => true,
                };
            if is_cold_reloadable {
                reloads.push(c);
            } else {
                unreloadable.push(c);
            }
        }
        if !stored_before_read_with_reloads(f, cfg, in_loop, blocks, &accesses, &reloads, &unreloadable) {
            return None;
        }
        if !reloads.is_empty() {
            let is_reload_block = |b: Block| {
                reloads.iter().any(|&c| {
                    let cb = iblock[c.index()];
                    cb == b || (invoke_normal_of(f, c, cb) == Some(b) && cfg.preds(b).len() == 1)
                })
            };
            let has_hot_load = accesses.iter().any(|&i| {
                matches!(f.inst(i), InstData::Load { .. })
                    && !is_reload_block(iblock[i.index()])
                    && !f.blocks[iblock[i.index()].index()].cold
            });
            if !has_hot_load {
                return None;
            }
        }
    } else if !any_store {
        return None;
    }
    let has_non_writeback_exit = |b: Block| -> bool {
        let Some(t) = f.terminator(b) else { return false };
        let skip_unwind = f.invoking_call(b).is_some_and(|c| writebacks.contains(&c));
        for e in 0..num_edges(f, t) {
            if skip_unwind && e == 1 {
                continue;
            }
            if !in_loop.contains(edge(f, t, e).block.index()) {
                return true;
            }
        }
        false
    };
    let exiting: SmallVec<[Block; 4]> = blocks.iter().copied().filter(|&b| has_non_writeback_exit(b)).collect();
    if exiting.is_empty() && writebacks.is_empty() {
        return None;
    }
    // An exit that a path reaches without a store gets one all the same: it
    // writes back the value loaded in the preheader, which only this
    // function can tell from no store at all when nothing else may see the
    // slot during the loop ([`AliasInfo::slot_unseen_in`]). A call of the
    // loop would keep the value in a callee-saved register or a spill, as
    // with the stores kept below.
    let unstored_exit = !keep_stores && exiting.iter().any(|e| out_init.contains(e.index()));
    if unstored_exit {
        let Base::Slot(s) = base else { return None };
        let calls = mem.iter().any(|&i| {
            let ib = iblock[i.index()];
            let on_every = latches.iter().any(|&lat| dt.dominates(ib, lat));
            matches!(f.inst(i), InstData::Call { .. } | InstData::CallIndirect { .. })
                && !is_rare_side_call(f, cx, cfg, l, in_loop, iblock, i, on_every, allow_eq_triangle)
        });
        if calls || !a.slot_unseen_in(s, &l.blocks) {
            return None;
        }
        if !any_load {
            // The init load takes what the stores say of the location.
            load_flags = MemFlags(store_flags.0 & (MemFlags::NOTRAP.0 | MemFlags::ALIGNED.0 | MemFlags::STACK.0));
        }
        load_init = true;
    }
    let mut init_notrap = false;
    let mut guard = false;
    if load_init {
        debug_assert!(any_load || unstored_exit || !writebacks.is_empty());
        let in_bounds = |n: i64| off >= 0 && off + size as i64 <= n;
        init_notrap = match base {
            Base::Slot(s) => in_bounds(i64::from(f.slots[s.index()].size)),
            Base::Val(v) => {
                let params = f.entry_block().map(|e| f.block_params(e)).unwrap_or(&[]);
                f.deref_args.iter().chain(&f.ro_args).any(|&(k, n)| params.get(k as usize) == Some(&v) && in_bounds(i64::from(n)))
            }
            _ => false,
        };
        let safe = init_notrap
            || accesses.iter().any(|&i| matches!(f.inst(i), InstData::Load { .. }) && crate::ifconv::loaded_before_in(f, cfg, dt, i, ph))
            || accessed_every_turn(f, cx, cfg, dt, li, l, in_loop, &exiting, &accesses);
        // The stores kept, the exits need nothing from the loop's values.
        guard = !safe && keep_stores && guardable(f, cx, l, in_loop, &accesses);
        if !safe && !guard {
            return None;
        }
    }
    Some(Plan { base, off: off as i32, ty, accesses, load_init, init_notrap, load_flags, store_flags, keep_stores, guard, unstored_exit, writebacks, reloads })
}

/// Whether the loop, once entered, reaches one of `accesses` before it can
/// leave, call anything or trap: an access in a block that dominates every
/// exit and latch of an innermost loop (where nothing cycles without the
/// header), with nothing that may not continue on the way to it.
#[allow(clippy::too_many_arguments)]
fn accessed_every_turn(f: &Function, cx: &PassCtx, cfg: &Cfg, dt: &DomTree, li: &LoopInfo, l: &Loop, in_loop: &BitSet, exiting: &[Block], accesses: &[Inst]) -> bool {
    if li.loops.iter().any(|o| o.header != l.header && in_loop.contains(o.header.index())) {
        return false;
    }
    let latches: SmallVec<[Block; 2]> = cfg.preds(l.header).iter().copied().filter(|p| in_loop.contains(p.index())).collect();
    let stops = |i: Inst| stops(f, cx, i);
    for &b in &l.blocks {
        let insts = f.block_insts(b);
        let Some(k) = insts.iter().position(|i| accesses.contains(i)) else { continue };
        if !exiting.iter().chain(&latches).all(|&e| dt.dominates(b, e)) {
            continue;
        }
        // What runs before it on the first turn: its block up to it, and
        // the blocks it does not dominate.
        let before = insts[..k].iter().any(|&i| stops(i))
            || l.blocks.iter().any(|&o| o != b && !dt.dominates(b, o) && f.block_insts(o).iter().any(|&i| stops(i)));
        if !before {
            return true;
        }
    }
    false
}

/// Whether every load of `accesses` that one of `clobbers` (which may write
/// the location) can reach in the loop, around its back edges too,
/// is behind a store of the location: the value the loop carries is then
/// never stale where it is read. `blocks` are the loop's, in RPO.
fn stored_before_read_with_reloads(
    f: &Function,
    cfg: &Cfg,
    in_loop: &BitSet,
    blocks: &[Block],
    accesses: &[Inst],
    reloads: &[Inst],
    clobbers: &[Inst],
) -> bool {
    if clobbers.is_empty() {
        return true;
    }
    let mut out = BitSet::new(f.blocks.len());
    loop {
        let mut grew = false;
        for &b in blocks {
            let mut dirty = cfg.preds(b).iter().any(|p| in_loop.contains(p.index()) && out.contains(p.index()));
            for &i in f.block_insts(b) {
                if clobbers.contains(&i) {
                    dirty = true;
                } else if reloads.contains(&i) {
                    dirty = false;
                } else if accesses.contains(&i) {
                    match f.inst(i) {
                        InstData::Load { .. } if dirty => return false,
                        InstData::Store { .. } => dirty = false,
                        _ => {}
                    }
                }
            }
            if dirty && out.insert(b.index()) {
                grew = true;
            }
        }
        if !grew {
            return true;
        }
    }
}

fn stored_before_read(f: &Function, cfg: &Cfg, in_loop: &BitSet, blocks: &[Block], accesses: &[Inst], clobbers: &[Inst]) -> bool {
    if clobbers.is_empty() {
        return true;
    }
    // Whether a block may end with the location written by a clobber since
    // its last store.
    let mut out = BitSet::new(f.blocks.len());
    loop {
        let mut grew = false;
        for &b in blocks {
            let mut dirty = cfg.preds(b).iter().any(|p| in_loop.contains(p.index()) && out.contains(p.index()));
            for &i in f.block_insts(b) {
                if clobbers.contains(&i) {
                    dirty = true;
                } else if accesses.contains(&i) {
                    match f.inst(i) {
                        InstData::Load { .. } if dirty => return false,
                        InstData::Store { .. } => dirty = false,
                        _ => {}
                    }
                }
            }
            if dirty && out.insert(b.index()) {
                grew = true;
            }
        }
        if !grew {
            return true;
        }
    }
}

/// An instruction that may not go on to the next one: a call (which may not
/// return), a trap or an operation that may trap.
fn stops(f: &Function, cx: &PassCtx, i: Inst) -> bool {
    match *f.inst(i) {
        InstData::Call { callee, .. } => !is_pure_backend_intrinsic(cx.decls.func(callee)),
        InstData::CallIndirect { .. } | InstData::Trap { .. } => true,
        InstData::Binary { op, .. } => op.can_trap(),
        _ => false,
    }
}

/// Whether the header only tests whether to run the body (at most
/// [`MAX_GUARD`] pure instructions, then a `brif` with one side in the loop
/// and the other out, none of its values used outside the loop), and every
/// path from the side in the loop reaches one of `accesses` before it can
/// leave, call anything, trap or come back to the header. A path that never
/// reaches one (a cycle of the loop without an access) does not count.
fn guardable(f: &Function, cx: &PassCtx, l: &Loop, in_loop: &BitSet, accesses: &[Inst]) -> bool {
    let h = l.header;
    let Some((&t, test)) = f.block_insts(h).split_last() else { return false };
    if test.len() > MAX_GUARD || !test.iter().all(|&i| f.inst(i).is_pure()) {
        return false;
    }
    let InstData::Brif { then_dest, else_dest, .. } = *f.inst(t) else { return false };
    let body = match (in_loop.contains(then_dest.block.index()), in_loop.contains(else_dest.block.index())) {
        (true, false) => then_dest.block,
        (false, true) => else_dest.block,
        _ => return false,
    };
    if body == h {
        return false;
    }
    // The exit gains the preheader as a predecessor: nothing past the loop
    // may use a value of the header but through the exit's arguments.
    let of_header = |v: Value| match f.value_def(f.resolve(v)) {
        ValueDef::Param(b, _) => b == h,
        ValueDef::Result(i, _) => test.contains(&i),
        ValueDef::Alias(_) => false,
    };
    for &b in f.layout.iter().filter(|b| !in_loop.contains(b.index())) {
        for &i in f.block_insts(b) {
            let mut uses = false;
            f.for_each_arg(i, |v| uses |= of_header(v));
            if uses {
                return false;
            }
        }
    }
    // Least fixpoint: `first` holds the blocks from whose start every path
    // reaches an access before a stop, an exit or the header.
    let mut first = BitSet::new(f.blocks.len());
    loop {
        let mut grew = false;
        for &b in &l.blocks {
            if b == h || first.contains(b.index()) {
                continue;
            }
            let ok = f.block_insts(b).iter().find_map(|&i| {
                if accesses.contains(&i) {
                    Some(true)
                } else if stops(f, cx, i) {
                    Some(false)
                } else {
                    None
                }
            });
            let ok = ok.unwrap_or_else(|| {
                let succs = f.successors(b);
                !succs.is_empty() && succs.iter().all(|&s| s != h && in_loop.contains(s.index()) && first.contains(s.index()))
            });
            if ok {
                first.insert(b.index());
                grew = true;
            }
        }
        if !grew {
            break;
        }
    }
    first.contains(body.index())
}

/// Copies the header's test ([`guardable`]) to the end of `ph`, whose jump
/// to the header becomes a `brif` to the exit or to a new block that jumps
/// to the header, returned as the loop's preheader: what it holds runs only
/// when the loop's first turn enters the body.
pub(crate) fn guard(f: &mut Function, l: &Loop, ph: Block) -> Block {
    let h = l.header;
    let t = f.terminator(ph).unwrap();
    let InstData::Jump { dest } = *f.inst(t) else { unreachable!() };
    let entry: SmallVec<[Value; 8]> = f.list(dest.args).iter().copied().collect();
    let mut map: FxHashMap<Value, Value> = f.block_params(h).iter().copied().zip(entry.iter().copied()).collect();
    let insts: SmallVec<[Inst; 9]> = f.block_insts(h).iter().copied().collect();
    let (&ht, test) = insts.split_last().unwrap();
    let mut copies: SmallVec<[Inst; 9]> = SmallVec::new();
    for &i in test {
        let tys: SmallVec<[Type; 2]> = f.inst_results(i).map(|v| f.value_type(v)).collect();
        // The copy is rewritten in place below: it owns its operand lists.
        let d = f.copy_inst_data(*f.inst(i));
        let n = f.make_inst(d, &tys);
        let args = f.inst_args(n);
        let sub: SmallVec<[(Value, Value); 4]> = args.iter().filter_map(|&a| map.get(&f.resolve(a)).map(|&m| (a, m))).collect();
        f.map_args(n, |v| sub.iter().find(|&&(a, _)| a == v).map_or(v, |&(_, m)| m));
        let pairs: SmallVec<[(Value, Value); 2]> = f.inst_results(i).zip(f.inst_results(n)).collect();
        map.extend(pairs);
        copies.push(n);
    }
    let InstData::Brif { cond, then_dest, else_dest } = *f.inst(ht) else { unreachable!() };
    let q = f.create_block();
    let jump_dest = f.block_call(h, &entry);
    let j = f.make_inst(InstData::Jump { dest: jump_dest }, &[]);
    f.append_inst(q, j);
    let redirect = |f: &mut Function, bc: BlockCall| {
        if bc.block == h || l.blocks.contains(&bc.block) {
            return f.block_call(q, &[]);
        }
        let args: SmallVec<[Value; 4]> = f.list(bc.args).iter().map(|&a| map.get(&f.resolve(a)).copied().unwrap_or(a)).collect();
        f.block_call(bc.block, &args)
    };
    let then_dest = redirect(f, then_dest);
    let else_dest = redirect(f, else_dest);
    let cond = map.get(&f.resolve(cond)).copied().unwrap_or(cond);
    let br = f.make_inst(InstData::Brif { cond, then_dest, else_dest }, &[]);
    let insts = &mut f.blocks[ph.index()].insts;
    insts.pop();
    insts.extend(copies);
    insts.push(br);
    let at = f.layout.iter().position(|&o| o == ph).map_or(f.layout.len(), |p| p + 1);
    f.layout.insert(at, q);
    pipe_fast_mark_cfg_dirty();
    q
}

fn apply(f: &mut Function, cfg: &Cfg, blocks: &[Block], l: &Loop, in_loop: &BitSet, ph: Block, plan: &Plan) {
    let ty = plan.ty;
    let ptr = f.ptr_ty();
    // The address, in the preheader.
    let mut pre: SmallVec<[Inst; 3]> = SmallVec::new();
    let addr = match plan.base {
        Base::Val(v) => v,
        Base::Slot(slot) => {
            let (i, v) = make1(f, InstData::StackAddr { slot, offset: 0 }, ptr);
            pre.push(i);
            v
        }
        Base::Sym(sym) => {
            let (i, v) = make1(f, InstData::SymbolAddr { sym, offset: 0 }, ptr);
            pre.push(i);
            v
        }
        Base::Tls(_) | Base::Unknown => unreachable!(),
    };
    let init = if plan.load_init
        && let Some(v) = known_at_end(f, ph, plan.base, i64::from(plan.off), ty)
    {
        v
    } else if plan.load_init {
        let mut flags = plan.load_flags.without(MemFlags::BOOL);
        if plan.init_notrap {
            flags = MemFlags(flags.0 | MemFlags::NOTRAP.0);
        }
        let (i, v) = make1(f, InstData::Load { ty, flags, addr, offset: plan.off }, ty);
        pre.push(i);
        v
    } else if ty == Type::V128 {
        // Never read: the loop stores before every load and exit.
        let (i, v) = make1(f, InstData::Vconst { bits: [0, 0] }, Type::V128);
        pre.push(i);
        v
    } else if ty == Type::V256 {
        // Never read: the loop stores before every load and exit (`vconst` is `v128`).
        let (i0, z128) = make1(f, InstData::Vconst { bits: [0, 0] }, Type::V128);
        let (i1, z256) = make1(f, InstData::VConcat { args: [z128, z128] }, Type::V256);
        pre.push(i0);
        pre.push(i1);
        z256
    } else {
        // Never read: the loop stores before every load and exit.
        let d = if ty.is_float() { InstData::Fconst { ty, bits: 0 } } else { InstData::Iconst { ty, imm: 0 } };
        let (i, v) = make1(f, d, ty);
        pre.push(i);
        v
    };
    {
        let insts = &mut f.blocks[ph.index()].insts;
        let term = insts.pop().unwrap();
        insts.extend(pre);
        insts.push(term);
    }
    let h = l.header;
    let hp = f.append_block_param(h, ty);
    let t = f.terminator(ph).unwrap();
    append_edge_arg(f, t, 0, init);
    // The value at the start and end of each block.
    let mut out: FxHashMap<Block, Value> = FxHashMap::default();
    let mut joins: Vec<Block> = vec![h];
    let mut dead: Vec<Inst> = Vec::new();
    let reload_flags = {
        let mut fl = plan.load_flags.without(MemFlags::BOOL);
        if plan.init_notrap {
            fl = MemFlags(fl.0 | MemFlags::NOTRAP.0);
        }
        fl
    };
    // Record exits on the same CFG that was used to compute `in_loop`.
    // Splitting an invoke's normal edge below creates an in-loop block
    // absent from that set. An exit store there would overwrite the
    // callee's changes with the pre-call value just before the reload.
    let mut incoming: FxHashMap<Block, usize> = FxHashMap::default();
    let mut exits: Vec<(Block, Inst, usize, Block)> = Vec::new();
    for &b in f.layout.iter().filter(|_| !plan.keep_stores) {
        let Some(t) = f.terminator(b) else { continue };
        let skip_unwind = f.invoking_call(b).is_some_and(|c| plan.writebacks.contains(&c));
        for e in 0..num_edges(f, t) {
            let x = edge(f, t, e).block;
            *incoming.entry(x).or_default() += 1;
            if skip_unwind && e == 1 {
                continue;
            }
            if in_loop.contains(b.index()) && !in_loop.contains(x.index()) {
                exits.push((b, t, e, x));
            }
        }
    }
    let invoke_reload_calls: SmallVec<[Inst; 2]> = plan
        .reloads
        .iter()
        .copied()
        .filter(|&c| {
            blocks.iter().any(|&blk| {
                let insts = f.block_insts(blk);
                insts.len() >= 2 && insts[insts.len() - 2] == c && matches!(f.inst(insts[insts.len() - 1]), InstData::Invoke { .. })
            })
        })
        .collect();
    let mut invoke_reload_targets: SmallVec<[Block; 2]> = SmallVec::new();
    let mut split_invoke_reloads: SmallVec<[(Block, Block, Block, Value); 2]> = SmallVec::new();
    for &b in blocks {
        let insts = f.block_insts(b);
        if insts.len() >= 2 && invoke_reload_calls.contains(&insts[insts.len() - 2]) {
            let term = insts[insts.len() - 1];
            if let InstData::Invoke { normal, unwind, catch } = *f.inst(term) {
                let nb = normal.block;
                if nb != h && cfg.preds(nb) == [b] {
                    invoke_reload_targets.push(nb);
                } else {
                    let n_blk = f.create_block();
                    f.blocks[n_blk.index()].cold = true;
                    let (ri, rv) = make1(f, InstData::Load { ty, flags: reload_flags, addr, offset: plan.off }, ty);
                    let j = f.make_inst(InstData::Jump { dest: normal }, &[]);
                    f.append_inst(n_blk, ri);
                    f.append_inst(n_blk, j);
                    let new_normal = f.block_call(n_blk, &[]);
                    *f.inst_mut(term) = InstData::Invoke { normal: new_normal, unwind, catch };
                    let at = f.layout.iter().position(|&o| o == b).map_or(f.layout.len(), |p| p + 1);
                    f.layout.insert(at, n_blk);
                    split_invoke_reloads.push((b, nb, n_blk, rv));
                }
            }
        }
    }
    for &b in blocks {
        let mut cur = if b == h {
            hp
        } else {
            let mut preds: SmallVec<[Block; 4]> = cfg.preds(b).iter().copied().collect();
            preds.sort_unstable();
            preds.dedup();
            match (preds.len(), preds.first().and_then(|p| out.get(p))) {
                (1, Some(&v)) => v,
                _ => {
                    joins.push(b);
                    f.append_block_param(b, ty)
                }
            }
        };
        if invoke_reload_targets.contains(&b) {
            let (ri, rv) = make1(f, InstData::Load { ty, flags: reload_flags, addr, offset: plan.off }, ty);
            let at = usize::from(f.blocks[b.index()].insts.first().is_some_and(|&x| matches!(f.inst(x), InstData::LandingPad)));
            f.blocks[b.index()].insts.insert(at, ri);
            cur = rv;
        }
        let mut k = 0;
        while k < f.blocks[b.index()].insts.len() {
            let i = f.blocks[b.index()].insts[k];
            if plan.writebacks.contains(&i) {
                let si = f.make_inst(InstData::Store { flags: plan.store_flags, value: cur, addr, offset: plan.off }, &[]);
                f.blocks[b.index()].insts.insert(k, si);
                k += 1;
            }
            if plan.reloads.contains(&i) && !invoke_reload_calls.contains(&i) && matches!(f.inst(i), InstData::Call { .. }) {
                let (ri, rv) = make1(f, InstData::Load { ty, flags: reload_flags, addr, offset: plan.off }, ty);
                f.blocks[b.index()].insts.insert(k + 1, ri);
                cur = rv;
                k += 2;
                continue;
            }
            if !plan.accesses.contains(&i) {
                k += 1;
                continue;
            }
            match *f.inst(i) {
                InstData::Load { .. } => {
                    let r = f.first_result(i);
                    f.replace_uses(r, cur);
                }
                InstData::Store { value, .. } => {
                    cur = f.resolve(value);
                    if plan.keep_stores {
                        k += 1;
                        continue;
                    }
                }
                _ => unreachable!(),
            }
            dead.push(i);
            k += 1;
        }
        out.insert(b, cur);
    }
    // Edges into the joins (the header's from the preheader is done).
    for &b in &joins {
        let mut preds: SmallVec<[Block; 4]> = cfg.preds(b).iter().copied().filter(|p| in_loop.contains(p.index())).collect();
        preds.sort_unstable();
        preds.dedup();
        for p in preds {
            if let Some(&(_, _, n_blk, rv)) = split_invoke_reloads.iter().find(|&&(cb, nb, _, _)| cb == p && nb == b) {
                let nt = f.terminator(n_blk).unwrap();
                append_edge_arg(f, nt, 0, rv);
                continue;
            }
            let t = f.terminator(p).unwrap();
            let v = out[&p];
            for e in 0..num_edges(f, t) {
                if edge(f, t, e).block == b {
                    append_edge_arg(f, t, e, v);
                }
            }
        }
    }
    for &c in plan.writebacks.iter().chain(&plan.reloads) {
        if let Some(b) = f.layout.iter().copied().find(|&b| f.block_insts(b).contains(&c)) {
            f.blocks[b.index()].cold = true;
        }
    }
    // Commit the final value at a dedicated exit or split the edge into
    // a shared one. An unwinding call already got its writeback.
    let mut new_blocks = !split_invoke_reloads.is_empty();
    for (b, t, e, x) in exits {
        let si = f.make_inst(InstData::Store { flags: plan.store_flags, value: out[&b], addr, offset: plan.off }, &[]);
        if incoming[&x] == 1 {
            f.blocks[x.index()].insts.insert(0, si);
            continue;
        }
        let n = f.create_block();
        let tys: SmallVec<[Type; 4]> = f.block_params(x).iter().map(|&p| f.value_type(p)).collect();
        let params: SmallVec<[Value; 4]> = tys.iter().map(|&t| f.append_block_param(n, t)).collect();
        let old = edge(f, t, e);
        let args: SmallVec<[Value; 4]> = f.list(old.args).iter().copied().collect();
        let dest = f.block_call(x, &params);
        let j = f.make_inst(InstData::Jump { dest }, &[]);
        f.append_inst(n, si);
        f.append_inst(n, j);
        *edge_mut(f, t, e) = f.block_call(n, &args);
        let at = f.layout.iter().position(|&o| o == b).map_or(f.layout.len(), |p| p + 1);
        f.layout.insert(at, n);
        new_blocks = true;
    }
    for &b in blocks {
        f.blocks[b.index()].insts.retain(|i| !dead.contains(i));
    }
    // The loads' results are aliases of the promoted value now. Passes hand
    // over operands with no alias left: `compact` in the pipeline relies on
    // it and would map an aliased operand to no value.
    resolve_aliases(f);
    if new_blocks {
        pipe_fast_mark_cfg_dirty();
    }
}

/// What `base+off` holds as a `ty` at the end of `b`, when `b` itself last
/// loaded or stored it with nothing that may write memory after: the init
/// load would be a second copy of it, and the param it feeds a twin of the
/// one that already carries it (which `cfg_simplify` merges only when the
/// two are fed the same value). A slot's address is compared by slot and
/// offset: the preheader's `stack_addr` is a new one.
fn known_at_end(f: &Function, b: Block, base: Base, off: i64, ty: Type) -> Option<Value> {
    let at = |a: Value, offset: i32| decompose(f, a, i64::from(offset)) == (base, off);
    for &i in f.block_insts(b).iter().rev() {
        match *f.inst(i) {
            InstData::Load { ty: t, flags, addr: a, offset } if !flags.contains(MemFlags::VOLATILE) && at(a, offset) && t == ty => {
                return Some(f.first_result(i));
            }
            InstData::Store { flags, value, addr: a, offset } => {
                let same = !flags.contains(MemFlags::VOLATILE) && at(a, offset) && f.value_type(value) == ty;
                return same.then(|| f.resolve(value));
            }
            // What a marker leaves is undefined: the known value refines it.
            InstData::Lifetime { .. } => {}
            ref d if d.writes_memory() => return None,
            _ => {}
        }
    }
    None
}

/// Adds `v` at the end of the arguments of edge `e` of `term`.
fn append_edge_arg(f: &mut Function, term: Inst, e: usize, v: Value) {
    let bc = edge(f, term, e);
    let mut args: SmallVec<[Value; 8]> = f.list(bc.args).iter().copied().collect();
    args.push(v);
    *edge_mut(f, term, e) = f.block_call(bc.block, &args);
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Val, check_refines, run_outcome};

    /// Runs `promote` on `@f` of `src` and checks `@main` against the
    /// original for each argument. Returns `@f`'s text and whether it changed.
    fn promote(src: &str, mains: &[i64]) -> (String, bool) {
        promote_for(src, mains, false)
    }

    fn promote_for(src: &str, mains: &[i64], x86_64: bool) -> (String, bool) {
        let orig = forge_ir::parse::parse_module(src).unwrap_or_else(|e| panic!("{e:?}\n{src}"));
        forge_ir::verify::verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let mut decls = m.decls.clone();
        decls.x86_64 = x86_64;
        let cx = PassCtx { decls: &decls, level: crate::OptLevel::O3, attrs: None };
        let f = m.bodies[id.index()].as_mut().unwrap();
        let changed = run(f, &cx);
        let text = forge_ir::print::function_to_string(f, Some(&decls));
        assert_eq!(find_aliased_operand(f), None, "promote left an aliased operand\n{text}");
        forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{text}"));
        if let Some(main) = orig.decls.func_by_name("main") {
            for &n in mains {
                let a = run_outcome(&orig, main, &[Val::i64(n)], 100_000);
                let b = run_outcome(&m, main, &[Val::i64(n)], 100_000);
                check_refines(&a, &b).unwrap_or_else(|e| panic!("main({n}): {e}\n{text}"));
            }
        }
        (text, changed)
    }

    // The store runs only on the nonempty path. Its exit is shared with
    // the zero-trip path, so promotion has to split the edge.
    const BYTE_SUM: &str = r#"
func @f(i64, i64, i64) export {
  noalias_args 0 2
block0(src: i64, n: i64, dst: i64):
  zero = iconst.i64 0
  empty = icmp eq n, zero
  brif empty, block3, block1
block1:
  jump block2(zero)
block2(i: i64):
  old = load.i32 dst
  p = iadd src, i
  x = load.i8 p
  w = uext.i32 x
  sum = iadd old, w
  store sum, dst
  one = iconst.i64 1
  next = iadd i, one
  done = icmp eq next, n
  brif done, block3, block2(next)
block3:
  return
}
"#;

    fn run_sum(src: &str, passes: &[&str]) -> String {
        let mut m = forge_ir::parse::parse_module(src).unwrap_or_else(|e| panic!("{e}\n{src}"));
        m.decls.aarch64 = true;
        forge_ir::verify::verify_module(&m).unwrap();
        let f = m.bodies[0].as_mut().unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        crate::run_passes(passes, f, &cx);
        let text = forge_ir::print::function_to_string(f, Some(&m.decls));
        forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{text}"));
        text
    }

    #[test]
    fn only_a_promoted_reduction_gets_a_second_vectorization_attempt() {
        for src in [BYTE_SUM.to_string(), BYTE_SUM.replace("uext", "sext")] {
            for passes in [&["loop_vectorize"][..], &["promote"]] {
                let t = run_sum(&src, passes);
                assert!(!t.contains("load.v128"), "{t}");
            }
            let t = run_sum(&src, &["loop_vectorize", "promote"]);
            assert!(t.contains("load.v128"), "{t}");
            assert_eq!(t.matches("store ").count(), 1, "{t}");
            assert_eq!(t.matches("load.i8 ").count(), 1, "{t}");
        }
        let previous = crate::VECTORIZE_OVERRIDE.with(|o| o.replace(Some(false)));
        let t = run_sum(BYTE_SUM, &["loop_vectorize", "promote"]);
        crate::VECTORIZE_OVERRIDE.with(|o| o.set(previous));
        assert!(!t.contains("load.v128"), "{t}");
    }

    #[test]
    fn promotion_leaves_an_unrelated_vectorizable_loop_alone() {
        // A second reduction became eligible after the first SIMD visit.
        // Its store was already outside the loop.
        let src = BYTE_SUM.replace("block3:\n  return", r#"block3:
  init = iconst.i32 0
  brif empty, block5(init), block4(zero, init)
block4(j: i64, acc: i32):
  q = iadd src, j
  y = load.i8 q
  z = uext.i32 y
  add = iadd acc, z
  step = iconst.i64 1
  j2 = iadd j, step
  stop = icmp eq j2, n
  brif stop, block5(add), block4(j2, add)
block5(result: i32):
  store result, dst+4
  return"#);
        let mut m = forge_ir::parse::parse_module(&src).unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        let f = m.bodies[0].as_mut().unwrap();
        let other = f.layout[4];
        assert!(crate::vectorize::takes(f, &cx, other));
        let before = Cfg::compute(f);
        assert!(run_after_vectorize(f, &cx));
        forge_ir::verify::verify_function(f, Some(cx.decls)).unwrap();
        // The second reduction still has its original entry edge.
        assert_eq!(Cfg::compute(f).preds(other), before.preds(other));
        assert!(f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Load { ty: Type::V128, .. })));
    }

    #[test]
    fn a_rejected_retry_keeps_the_scalar_exit() {
        // The last update can also be used directly in a dedicated exit.
        // Neither the preceding sum nor the last input is available when
        // a whole number of vector iterations bypasses the scalar tail.
        let live = BYTE_SUM.replace("brif done, block3,", "brif done, block4,")
            .replace("block3:", "block4:\n  store sum, dst+4\n  jump block3\nblock3:");
        let t = run_sum(&live, &["loop_vectorize", "promote"]);
        assert!(t.contains("load.v128"), "{t}");
        for v in ["old", "w"] {
            let src = live.replace("store sum, dst+4", &format!("store {v}, dst+4"));
            let scalar = run_sum(&src, &["promote"]);
            assert_eq!(run_sum(&src, &["loop_vectorize", "promote"]), scalar);
        }
    }

    #[test]
    fn memory_and_control_dependencies_still_block_the_retry() {
        let alias = BYTE_SUM.replace("noalias_args 0 2", "");
        let t = run_sum(&alias, &["loop_vectorize", "promote"]);
        // Forwarding the load is fine, but the store must stay in the loop
        // since it can change what a later source load sees.
        let body = &t[t.find("load.i8").unwrap()..];
        assert!(body[..body.find("brif").unwrap()].contains("store "), "{t}");
        let early = BYTE_SUM.replace("  one =", "  brif x, block4, block5\nblock5:\n  one =")
            .replace("block3:", "block4:\n  return\nblock3:");
        for src in [
            alias,
            BYTE_SUM.replace("load.i32 dst", "load.i32 volatile dst"),
            BYTE_SUM.replace("store sum", "store volatile sum"),
            BYTE_SUM.replace("load.i32 dst", "atomic_load.i32 relaxed dst"),
            BYTE_SUM.replace("store sum", "atomic_store relaxed sum"),
            BYTE_SUM.replace("load.i8 p", "load.i8 volatile p"),
            early,
            BYTE_SUM.replace("load.i32 dst", "load.f32 dst").replace("uext.i32 x", "utof.f32 x").replace("iadd old", "fadd old"),
        ] {
            let t = run_sum(&src, &["loop_vectorize", "promote"]);
            assert!(!t.contains("load.v128"), "{src}\n{t}");
            assert_eq!(t, run_sum(&src, &["promote"]), "{src}");
        }
    }

    /// `@main(n)` gives `@f` a slot holding 5 and returns what it holds after.
    const MAIN: &str = r#"
func @main(i64) -> i64 export {
  ss0 = slot 16 align 8
block0(v0: i64):
  v1 = stack_addr ss0
  v2 = iconst.i64 5
  store v2, v1
  store v2, v1+8
  call @f(v1, v0)
  v3 = load.i64 v1
  v4 = load.i64 v1+8
  v5 = bxor v3, v4
  return v5
}
"#;

    /// A rotated loop (`do { *p = *p * 3 + i } while i < n`, entered only
    /// when it runs) behind a `&mut` argument: the value stays in a block
    /// param, and is stored once when the loop leaves.
    const ROTATED: &str = r#"
decl @sink(i64) import nounwind
func @f(i64, i64) local {
  deref_args 0 16
  noalias_args 0
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  v20 = icmp ult v2, v1
  brif v20, block4, block3
block4:
  jump block1(v2)
block1(v3: i64):
  v4 = load.i64 v0
  v5 = iconst.i64 3
  v6 = imul v4, v5
  v7 = iadd v6, v3
  store v7, v0
  v8 = iconst.i64 1
  v9 = iadd v3, v8
  v10 = icmp ult v9, v1
  brif v10, block1(v9), block3
block3:
  return
}
"#;

    #[test]
    fn a_rotated_accumulator_lives_in_a_register() {
        let src = format!("{ROTATED}{MAIN}");
        let (t, changed) = promote(&src, &[0, 1, 7]);
        assert!(changed, "{t}");
        let body = &t[t.find("imul").unwrap()..];
        let body = &body[..body.find("\nblock").unwrap()];
        assert!(!body.contains("load") && !body.contains("store"), "{t}");
        assert_eq!(t.matches("store").count(), 1, "{t}");
    }

    /// A load after a store of the same turn becomes the stored value, and
    /// every promoted load becomes an alias of the value it reads. Passes
    /// hand over operands with no alias left: inside the pipeline `compact`
    /// trusts that and maps an aliased operand to no value at all. O2
    /// crashed later (`fastpath`, value index u32::MAX) on a loop of
    /// `checked_*` calls on i128 constants (tests/rust_torture/int.rs).
    const STORE_LOAD_STORE: &str = r#"
func @f(i64, i64) local {
  deref_args 0 16
  noalias_args 0
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  v20 = icmp ult v2, v1
  brif v20, block4, block3
block4:
  jump block1(v2)
block1(v3: i64):
  v4 = load.i64 v0
  v5 = iconst.i64 3
  v6 = imul v4, v5
  v7 = iadd v6, v3
  store v7, v0
  v30 = load.i64 v0
  v31 = iconst.i64 1
  v32 = bxor v30, v31
  store v32, v0
  v9 = iadd v3, v31
  v10 = icmp ult v9, v1
  brif v10, block1(v9), block3
block3:
  return
}
"#;

    #[test]
    fn promoted_loads_leave_no_alias_for_compact() {
        let src = format!("{STORE_LOAD_STORE}{MAIN}");
        let (t, changed) = promote(&src, &[0, 1, 7]);
        assert!(changed, "{t}");
        let orig = forge_ir::parse::parse_module(&src).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let decls = m.decls.clone();
        let cx = PassCtx { decls: &decls, level: crate::OptLevel::O3, attrs: None };
        let f = m.bodies[id.index()].as_mut().unwrap();
        crate::run_passes(&["promote", "compact"], f, &cx);
        let text = forge_ir::print::function_to_string(f, Some(&decls));
        forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{text}"));
        let main = orig.decls.func_by_name("main").unwrap();
        for n in [0, 1, 7] {
            let a = run_outcome(&orig, main, &[Val::i64(n)], 100_000);
            let b = run_outcome(&m, main, &[Val::i64(n)], 100_000);
            check_refines(&a, &b).unwrap_or_else(|e| panic!("main({n}): {e}\n{text}"));
        }
    }

    /// `syn` 2's `PrivateIter::advance_back_by` after inlining (a
    /// `Punctuated` iterator walked from the back): the load of the pending
    /// last element is promoted and its result, an alias, is the condition
    /// of the loop's `brif`. Before the fix `compact` mapped that condition
    /// to no value, and the AArch64 lowering panicked at the `brif`
    /// (`c.uses[cond]`, index u32::MAX) on syn 2 compiled as a non-deferred
    /// library. Runs the whole function pipeline, where `compact` follows.
    const SYN_ADVANCE_BACK_BY: &str = r#"
func @advance_back_by(i64, i64) -> i64 export {
  deref_args 0 24
  noalias_args 0
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  brif v1, block1, block7
block1:
  v3 = nonnull.i64 v1
  jump block2(v3)
block2(v4: i64):
  v5 = load.i64 notrap v0+16
  store notrap v2, v0+16
  brif v5, block5, block3
block3:
  v6 = load.i64 notrap v0+8
  v7 = load.i64 notrap v0
  v8 = nonnull.i64 v7
  v9 = icmp eq v6, v8
  brif v9, block6, block4
block4:
  v10 = nonnull.i64 v6
  v11 = iconst.i64 -320
  v12 = iadd v10, v11
  store notrap v12, v0+8
  jump block5
block5:
  v13 = nonnull.i64 v4
  v14 = iconst.i64 -1
  v15 = iadd v13, v14
  brif v15, block2(v15), block7
block6:
  v16 = nonnull.i64 v4
  return v16
block7:
  return v2
}
"#;

    #[test]
    fn syn_advance_back_by_keeps_its_branch_condition() {
        for level in [crate::OptLevel::O1, crate::OptLevel::O2, crate::OptLevel::O3] {
            let mut m = forge_ir::parse::parse_module(SYN_ADVANCE_BACK_BY).unwrap();
            let id = m.decls.func_by_name("advance_back_by").unwrap();
            let decls = m.decls.clone();
            let f = m.bodies[id.index()].as_mut().unwrap();
            crate::optimize_function(f, &decls, level);
            let text = forge_ir::print::function_to_string(f, Some(&decls));
            assert_eq!(find_aliased_operand(f), None, "{level:?}: aliased operand left\n{text}");
            forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("{level:?}: {e}\n{text}"));
        }
    }

    /// Without the argument facts, the first access of the loop still runs
    /// on every turn before anything else that may stop it: the load moves
    /// to the preheader all the same.
    #[test]
    fn an_access_on_every_turn_makes_the_entry_load_safe() {
        let src = format!("{}{MAIN}", ROTATED.replace("  deref_args 0 16\n", ""));
        let (t, changed) = promote(&src, &[0, 1, 7]);
        assert!(changed, "{t}");
        // But not past a division that may trap first.
        let trapping = src.replace("  v4 = load.i64 v0\n", "  v30 = udiv v1, v3\n  v4 = load.i64 v0\n");
        let (t, changed) = promote(&trapping, &[]);
        assert!(!changed, "{t}");
        // Nor past a call, which may not return.
        let call = src.replace("  v4 = load.i64 v0\n", "  call @sink(v3)\n  v4 = load.i64 v0\n");
        let (t, changed) = promote(&call, &[0, 1, 7]);
        assert!(!changed, "{t}");
    }

    /// `for x in 0..n { v.push(x as u8) }` through a `&mut Vec` (`cap`,
    /// `ptr`, `len`) whose `grow` may write all of it: `len` is stored after
    /// the call and after the element (which may be `len` too, for all it is
    /// known) before it is loaded again, so it stays in a register. Its
    /// first value is loaded only once the header's test enters the body:
    /// `@main(0)` hands `@f` a null vector it never touches.
    const PUSH: &str = r#"
func @grow(i64) local {
block0(v0: i64):
  v1 = load.i64 v0
  v2 = iadd v1, v1
  store v2, v0
  v3 = iconst.i64 77
  store v3, v0+16
  return
}
func @f(i64, i64) -> i64 local {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  jump block1(v2)
block1(v3: i64):
  v4 = icmp eq v3, v1
  brif v4, block2(v3), block3
block2(v20: i64):
  return v20
block3:
  v5 = load.i64 v0+16
  v6 = load.i64 v0
  v7 = icmp eq v5, v6
  brif v7, block4, block5
block4:
  call @grow(v0)
  jump block5
block5:
  v8 = load.i64 v0+8
  v9 = iadd v8, v5
  v10 = trunc.i8 v3
  store v10, v9
  v11 = iconst.i64 1
  v12 = iadd v5, v11
  store v12, v0+16
  v13 = iadd v3, v11
  jump block1(v13)
}
func @main(i64) -> i64 export {
  ss0 = slot 24 align 8
  ss1 = slot 64 align 8
block0(v0: i64):
  v1 = stack_addr ss0
  v2 = stack_addr ss1
  v3 = iconst.i64 2
  store v3, v1
  store v2, v1+8
  v4 = iconst.i64 0
  store v4, v1+16
  v5 = icmp eq v0, v4
  v6 = select v5, v4, v1
  v7 = call @f(v6, v0)
  v8 = load.i64 v1+16
  v9 = load.i64 v1
  v10 = load.i64 v2
  v11 = load.i64 v2+8
  v12 = bxor v8, v9
  v13 = bxor v12, v10
  v14 = bxor v13, v11
  v15 = bxor v14, v7
  return v15
}
"#;

    #[test]
    fn a_vec_len_stays_in_a_register_across_its_push() {
        let (t, changed) = promote(PUSH, &[0, 1, 2, 3, 9, 40]);
        assert!(changed, "{t}");
        // One load of `len`, in front of the loop, behind a copy of its test.
        assert_eq!(t.matches("load.i64 v0+16").count(), 1, "{t}");
        let guard = &t[t.find("block0").unwrap()..t.find("block1(").unwrap()];
        assert!(guard.contains("icmp eq") && guard.contains("brif"), "{t}");
        assert_eq!(t.matches("store v").count(), 2, "{t}");
    }

    /// What keeps `len` in memory in [`PUSH`]: a write that a load may see
    /// (`grow` after the store of `len`, so on the next turn before its
    /// load), a call on every turn, a header that does more than test (a
    /// load, here of the bound), a value of the header used past the loop
    /// (which the guard's exit would not define), or, on x86-64, the call
    /// to `grow` itself.
    #[test]
    fn what_keeps_a_vec_len_in_memory() {
        let after = PUSH.replace("  store v12, v0+16\n", "  store v12, v0+16\n  call @grow(v0)\n");
        let every = PUSH.replace("  v8 = load.i64 v0+8\n", "  call @grow(v0)\n  v8 = load.i64 v0+8\n");
        let header = PUSH
            .replace("func @f(i64, i64) -> i64 local {\nblock0(v0: i64, v1: i64):", "func @f(i64, i64) -> i64 local {\n  ss0 = slot 8 align 8\nblock0(v0: i64, v31: i64):\n  v30 = stack_addr ss0\n  store v31, v30")
            .replace("  v4 = icmp eq v3, v1\n", "  v1 = load.i64 v30\n  v4 = icmp eq v3, v1\n");
        let used = PUSH.replace("  brif v4, block2(v3), block3\nblock2(v20: i64):\n  return v20\n", "  brif v4, block2, block3\nblock2:\n  return v3\n");
        for (what, src) in [("after", after), ("every", every), ("header", header), ("used", used)] {
            let (t, changed) = promote(&src, &[0, 1, 2, 3, 9]);
            assert!(!changed, "{what}\n{t}");
        }
        let (t, changed) = promote_for(PUSH, &[0, 1, 2, 3, 9], true);
        assert!(!changed, "x86-64\n{t}");
    }

    /// Wave 32 (Lean T3.1–T3.2): on x86-64 the `if len == cap { grow(v) }`
    /// triangle of a `&mut Vec` header is rare like a stack-slot header's
    /// once the header is `noalias` and dereferenceable over `len`; either
    /// marker alone keeps `len` in memory. (`@main(0)` passes null, which a
    /// `deref_args` header may not be: it is left out.)
    #[test]
    fn wave32_x86_64_noalias_vec_grow_triangle_promotes_len() {
        let mark = |deref: bool, noalias: bool| {
            let mut attrs = String::new();
            if deref {
                attrs.push_str("  deref_args 0 24\n");
            }
            if noalias {
                attrs.push_str("  noalias_args 0\n");
            }
            PUSH.replace("func @f(i64, i64) -> i64 local {\nblock0", &format!("func @f(i64, i64) -> i64 local {{\n{attrs}block0"))
        };
        let runs = [1, 2, 3, 9, 40];
        let (t, changed) = promote_for(&mark(true, true), &runs, true);
        assert!(changed, "noalias + deref `&mut Vec` grow triangle must promote on x86-64:\n{t}");
        // One load of `len`, in front of the loop (grow's write to `len` is
        // overwritten by the loop's store before `len` is read again).
        assert_eq!(t.matches("load.i64 notrap v0+16").count() + t.matches("load.i64 v0+16").count(), 1, "{t}");
        let pre = &t[..t.find("block1(").unwrap()];
        assert!(pre.contains("v0+16"), "the load of `len` must sit before the loop:\n{t}");
        for (deref, noalias) in [(false, true), (true, false)] {
            let (t, changed) = promote_for(&mark(deref, noalias), &runs, true);
            assert!(!changed, "deref={deref} noalias={noalias}\n{t}");
        }
        // A grow call that is not a rejoining equality triangle stays a blocker.
        let ne_join = mark(true, true).replace("  brif v7, block4, block5\n", "  brif v7, block5, block4\n");
        let (t, changed) = promote_for(&ne_join, &runs, true);
        assert!(!changed, "a grow on the `len != cap` arm is no rare triangle:\n{t}");
    }

    /// A `while` loop tests before its body: the store does not run on
    /// every path to the exit (not at all when the loop does not run), so
    /// nothing is stored on exit. The store stays where it is, and the load
    /// becomes the value it stored at the turn before.
    #[test]
    fn a_store_that_may_not_run_before_the_exit_stays() {
        let src = format!("{}{MAIN}", r#"
func @f(i64, i64) local {
  deref_args 0 16
  noalias_args 0
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  jump block1(v2)
block1(v3: i64):
  v10 = icmp ult v3, v1
  brif v10, block2, block3
block2:
  v4 = load.i64 v0
  v7 = iadd v4, v3
  store v7, v0
  v8 = iconst.i64 1
  v9 = iadd v3, v8
  jump block1(v9)
block3:
  return
}
"#);
        let (t, changed) = promote(&src, &[0, 3]);
        assert!(changed, "{t}");
        assert_eq!(stores_kept(&t), (1, 1), "{t}");
        // A store on one side of a branch only, likewise.
        let cond = ROTATED.replace(
            "  store v7, v0\n  v8 = iconst.i64 1\n",
            "  v21 = iconst.i64 1\n  v22 = band v3, v21\n  brif v22, block5, block6\nblock5:\n  store v7, v0\n  jump block6\nblock6:\n  v8 = iconst.i64 1\n",
        );
        let (t, changed) = promote(&format!("{cond}{MAIN}"), &[0, 1, 4]);
        assert!(changed, "{t}");
        assert_eq!(stores_kept(&t), (1, 1), "{t}");
    }

    /// `let mut sum = 0; for i in 0..n { if i & 3 == 0 { sum += i } }`
    /// with `&sum` taken after the loop (`println!("{sum}")`): a local slot
    /// that nothing else can see during the loop. The exits not behind a
    /// store store all the same (the value the slot had, when the loop
    /// stored nothing), and the branch that only stored becomes a `select`.
    const LOCAL_SUM: &str = r#"
func @look(i64) -> i64 local {
block0(v0: i64):
  v1 = load.i64 v0
  return v1
}
func @f(i64) -> i64 local {
  ss0 = slot 8 align 8
block0(v0: i64):
  v1 = stack_addr ss0
  v2 = iconst.i64 0
  store notrap aligned stack v2, v1
  jump block1(v2)
block1(v3: i64):
  v4 = icmp ult v3, v0
  brif v4, block2, block4
block2:
  v5 = iconst.i64 3
  v6 = band v3, v5
  v7 = iconst.i64 1
  v8 = iadd v3, v7
  brif v6, block1(v8), block3
block3:
  v9 = load.i64 notrap aligned stack v1
  v10 = iadd v9, v3
  store notrap aligned stack v10, v1
  jump block1(v8)
block4:
  v11 = call @look(v1)
  return v11
}
func @main(i64) -> i64 export {
block0(v0: i64):
  v1 = call @f(v0)
  return v1
}
"#;

    /// `@f`'s text from the entry block's jump to the call after the loop.
    fn loop_text(t: &str) -> &str {
        let t = &t[t.find("  jump block").unwrap()..];
        &t[..t.find("call @look(").unwrap()]
    }

    #[test]
    fn a_local_slot_stored_on_one_side_of_a_branch_lives_in_a_register() {
        let (t, changed) = promote(LOCAL_SUM, &[0, 1, 4, 9]);
        assert!(changed, "{t}");
        assert!(loop_text(&t).contains("select"), "{t}");
        // The value entering the loop is the 0 stored just before it: no
        // load is left. The store of 0 stays, and the exit stores.
        assert!(!t.contains("load"), "{t}");
        assert_eq!(t.matches("  store").count(), 2, "{t}");
        // Stored in another block than the preheader, the value entering
        // the loop is loaded; a slot the loop only stores to is loaded with
        // what its stores say of it.
        let apart = LOCAL_SUM.replace("  jump block1(v2)\n", "  jump block5\nblock5:\n  jump block1(v2)\n");
        let only = apart.replace("  v9 = load.i64 notrap aligned stack v1\n  v10 = iadd v9, v3\n", "  v10 = iadd v3, v3\n");
        for src in [apart, only] {
            let (t, changed) = promote(&src, &[0, 1, 4, 9]);
            assert!(changed, "{t}");
            assert_eq!(t.matches(" = load.i64 notrap aligned stack v").count(), 1, "{t}");
            assert!(loop_text(&t).contains("select"), "{t}");
        }
    }

    /// Where the slot may be seen in the meantime, the exits not behind a
    /// store keep it as it is: its address taken before the loop (another
    /// thread may read it), a call in the loop (the value would live across
    /// it). A location that is not a slot keeps it too
    /// ([`a_store_that_may_not_run_before_the_exit_stays`]).
    #[test]
    fn a_slot_seen_during_the_loop_keeps_its_conditional_store() {
        let before = LOCAL_SUM.replace("  jump block1(v2)\n", "  v20 = call @look(v1)\n  jump block1(v2)\n");
        let call = LOCAL_SUM.replace("  v10 = iadd v9, v3\n", "  v21 = call @look2(v3)\n  v10 = iadd v9, v21\n")
            + "func @look2(i64) -> i64 local {\nblock0(v0: i64):\n  return v0\n}\n";
        for src in [before, call] {
            let (t, _) = promote(&src, &[0, 1, 4, 9]);
            let body = loop_text(&t);
            assert!(body.contains("store") && !body.contains("select"), "{t}");
        }
    }

    /// (loads, stores) of `@f`'s text: with the stores kept in the loop, the
    /// only load left is the one in the preheader.
    fn stores_kept(t: &str) -> (usize, usize) {
        (t.matches(" = load").count(), t.matches("  store").count())
    }

    /// A loop that only stores needs no load before it; one that leaves
    /// through two exits stores on both.
    #[test]
    fn stores_only_and_two_exits() {
        let only = ROTATED.replace("  v4 = load.i64 v0\n", "  v4 = iadd v3, v3\n").replace("  deref_args 0 16\n  noalias_args 0\n", "");
        let (t, changed) = promote(&format!("{only}{MAIN}"), &[0, 1, 7]);
        assert!(changed, "{t}");
        assert!(!t.contains("load"), "{t}");
        let two = ROTATED.replace(
            "  v8 = iconst.i64 1\n",
            "  v23 = iconst.i64 100\n  v24 = icmp ugt v7, v23\n  brif v24, block7, block5\nblock7:\n  return\nblock5:\n  v8 = iconst.i64 1\n",
        );
        let (t, changed) = promote(&format!("{two}{MAIN}"), &[0, 1, 3, 9]);
        assert!(changed, "{t}");
        assert_eq!(t.matches("store").count(), 2, "{t}");
    }

    /// What keeps the location in memory: another access that may write it
    /// (through another pointer), a call that may write it, a volatile
    /// access, an atomic. What keeps the stores in the loop, with only the
    /// loads gone: a read of a part of it, a call that may read it or
    /// unwind. Each line goes after the store of the loop; with `noalias`,
    /// `@f` gets two slots, else the same one twice (so that a wrong
    /// promotion shows in the interpreter).
    #[test]
    fn what_else_may_touch_the_location_keeps_it_in_memory() {
        let with = |line: &str, unwind: bool, noalias: bool| {
            let mut f = ROTATED
                .replace("func @f(i64, i64) local {", "func @f(i64, i64, i64) local {")
                .replace("block0(v0: i64, v1: i64):", "block0(v0: i64, v1: i64, v11: i64):")
                .replace("  store v7, v0\n", &format!("  store v7, v0\n{line}\n"));
            if !noalias {
                f = f.replace("  noalias_args 0\n", "");
            }
            let other = if noalias { "v6" } else { "v1" };
            format!(r#"{}decl @opaque() import
decl @readit(i64) import nounwind
decl @sink_mem(i64, i64) import nounwind
{f}
func @main(i64) -> i64 export {{
  ss0 = slot 16 align 8
  ss1 = slot 16 align 8
block0(v0: i64):
  v1 = stack_addr ss0
  v6 = stack_addr ss1
  v2 = iconst.i64 5
  store v2, v1
  store v2, v1+8
  store v2, v6
  call @f(v1, v0, {other})
  v3 = load.i64 v1
  v4 = load.i64 v1+8
  v5 = bxor v3, v4
  v7 = load.i64 v6
  v8 = bxor v5, v7
  return v8
}}
"#, if unwind { "unwind\n" } else { "" })
        };
        for (line, unwind, noalias) in [
            // Another pointer, not `noalias`.
            ("  store v3, v11", false, false),
            ("  v25 = load.i64 v11\n  call @sink(v25)", false, false),
            // A call that is handed the pointer.
            ("  call @readit(v0)", false, true),
            ("  v25 = iconst.i64 8\n  call @sink_mem(v0, v25)", false, true),
            // A call that may read anything, when the pointer is not `noalias`.
            ("  call @sink(v3)", false, false),
            // A call that may unwind would leave without the store, and
            // would cost a kept value what its load saves.
            ("  call @opaque()", true, true),
            // Volatile, atomic.
            ("  v25 = load.i64 volatile v0\n  call @sink(v25)", false, true),
            ("  v25 = atomic_load.i64 relaxed v11", false, true),
            ("  fence seqcst", false, true),
        ] {
            let (t, changed) = promote(&with(line, unwind, noalias), &[0, 1, 4]);
            assert!(!changed, "{line}\n{t}");
        }
        // A part of the location is read: the stores stay.
        let line = "  v25 = load.i32 v0+4\n  v26 = uext.i64 v25\n  store v26, v11";
        let (t, changed) = promote(&with(line, false, true), &[0, 1, 4]);
        assert!(changed, "{line}\n{t}");
        let body = &t[t.find("imul").unwrap()..];
        assert!(body[..body.find("\nblock").unwrap()].contains("store v"), "{line}\n{t}");
        assert!(!body.contains("load.i64"), "{line}\n{t}");
        // With `noalias`: a call that cannot reach the location, another
        // field, another object, or a call that cannot unwind.
        for line in ["  call @sink(v3)", "  v25 = load.i64 v0+8\n  call @sink(v25)", "  store v3, v0+8", "  store v3, v11", "  call @opaque()"] {
            let (t, changed) = promote(&with(line, false, true), &[0, 1, 4]);
            assert!(changed, "{line}\n{t}");
        }
    }

    /// The exit is also entered from before the loop: the store goes in a
    /// block of its own on the loop's edge.
    #[test]
    fn an_exit_with_other_predecessors_gets_a_block_of_its_own() {
        let (t, changed) = promote(&format!("{ROTATED}{MAIN}"), &[0, 1, 7]);
        assert!(changed, "{t}");
        let at = t.find("  store").unwrap();
        assert!(t[at..].lines().nth(1).unwrap().starts_with("  jump block"), "{t}");
    }

    /// Two `while` loops, one in the other, each testing before its body:
    /// no store runs before either exit, so the stores stay. The outer loop
    /// goes first and its value runs through the inner one too: one load
    /// before the loops, none in them, one param per header.
    #[test]
    fn nested_loops_keep_their_stores_and_share_one_value() {
        let src = format!("{}{MAIN}", r#"
func @f(i64, i64) local {
  deref_args 0 16
  noalias_args 0
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  jump block1(v2)
block1(v3: i64):
  v4 = icmp ult v3, v1
  brif v4, block6, block5
block6:
  jump block2(v2)
block2(v5: i64):
  v6 = icmp ult v5, v3
  brif v6, block3, block4
block3:
  v7 = load.i64 v0
  v8 = iadd v7, v5
  store v8, v0
  v9 = iconst.i64 1
  v10 = iadd v5, v9
  jump block2(v10)
block4:
  v11 = load.i64 v0
  v12 = bxor v11, v3
  store v12, v0
  v13 = iconst.i64 1
  v14 = iadd v3, v13
  jump block1(v14)
block5:
  return
}
"#);
        let (t, changed) = promote(&src, &[0, 1, 2, 5]);
        assert!(changed, "{t}");
        assert_eq!(stores_kept(&t), (1, 2), "{t}");
        // The two headers (blocks with params besides the entry), with
        // the counter and the value each.
        let params: Vec<usize> = t.lines().filter(|l| l.starts_with("block") && l.contains('(')).skip(1).map(|l| l.matches(": i64").count()).collect();
        assert_eq!(params, [2, 2], "{t}");
    }

    /// A `while` loop updating `n` fields of a struct, each with a store
    /// that stays: up to [`MAX_KEPT`] fields are kept in registers, more
    /// stay in memory.
    #[test]
    fn a_loop_keeps_only_a_few_values() {
        let body = |n: usize| {
            let mut s = String::from("func @f(i64, i64) local {\n  deref_args 0 64\n  noalias_args 0\nblock0(v0: i64, v1: i64):\n  v2 = iconst.i64 0\n  jump block1(v2)\nblock1(v3: i64):\n  v4 = icmp ult v3, v1\n  brif v4, block2, block3\nblock2:\n");
            for k in 0..n {
                s += &format!("  v{} = load.i64 v0+{}\n  v{} = iadd v{}, v3\n  store v{}, v0+{}\n", 10 + 2 * k, 8 * k, 11 + 2 * k, 10 + 2 * k, 11 + 2 * k, 8 * k);
            }
            s += "  v8 = iconst.i64 1\n  v9 = iadd v3, v8\n  jump block1(v9)\nblock3:\n  return\n}\n";
            s
        };
        for (n, kept) in [(MAX_KEPT, true), (MAX_KEPT + 1, false)] {
            let (t, changed) = promote(&format!("{}{MAIN}", body(n)), &[0, 3]);
            assert_eq!(changed, kept, "{n} fields\n{t}");
        }
    }

    // The cold path passes the slot to a non-capturing mutator. Both arms
    // enter the same latch, so only the invoke's normal edge may reload.
    const COLLECT: &str = r#"
unwind
func @slow(i64) local cold {
block0(p: i64):
  old = load.i64 p
  one = iconst.i64 1
  new = iadd old, one
  store new, p
  return
}
func @f(i64) -> i64 local {
  ss0 = slot 8 align 8
block0(n: i64):
  p = stack_addr ss0
  z = iconst.i64 0
  one = iconst.i64 1
  two = iconst.i64 2
  store z, p
  jump block1(z)
block1(i: i64):
  more = icmp ult i, n
  brif more, block2, block6
block2:
  len = load.i64 p
  fast = icmp ult len, two
  brif fast, block3, block4
block3:
  inc = iadd len, one
  store inc, p
  jump block5(i)
block4: cold
  call @slow(p)
  invoke block5(i), unwind block7
block5(j: i64):
  next = iadd j, one
  jump block1(next)
block6:
  result = load.i64 p
  return result
block7: cold
  ex = landingpad
  dropped = load.i64 p
  return dropped
}
"#;

    fn promote_collect(src: &str, cases: &[(i64, i64)]) -> String {
        let orig = forge_ir::parse::parse_module(src).unwrap_or_else(|e| panic!("{e:?}\n{src}"));
        forge_ir::verify::verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let table = crate::fnattr::solve_module(&m.bodies, &m.decls).unwrap();
        let attrs = Some(crate::fnattr::AttrView { table: &table, hidden: None });
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs };
        let f = m.bodies[id.index()].as_mut().unwrap();
        assert!(run(f, &cx));
        let text = forge_ir::print::function_to_string(f, Some(&m.decls));
        assert_eq!(find_aliased_operand(f), None, "{text}");
        forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{text}"));
        for &(n, expected) in cases {
            let args = [Val::i64(n)];
            let a = run_outcome(&orig, id, &args, 100_000);
            assert_eq!(a.result, Ok(vec![Val::i64(expected)]));
            let b = run_outcome(&m, id, &args, 100_000);
            check_refines(&a, &b).unwrap_or_else(|e| panic!("f({n}): {e}\n{text}"));
        }
        text
    }

    #[test]
    fn invoke_reload_reaches_the_latch_and_unstored_exit() {
        let t = promote_collect(COLLECT, &[(0, 0), (2, 2), (3, 3), (5, 5)]);
        // Initial store, writeback and exit store. The hot store is gone.
        assert_eq!(stores_kept(&t), (3, 3), "{t}");
    }

    #[test]
    fn invoke_reload_with_kept_stores_preserves_the_bypass() {
        // Exposing the slot before the loop disallows a store on the
        // zero-trip exit. Keep the hot store and reload only on return.
        let src = COLLECT
            .replace("unwind\n", "unwind\ndecl @sink(i64) import nounwind\n")
            .replace("  jump block1(z)", "  call @sink(p)\n  jump block1(z)");
        let t = promote_collect(&src, &[(0, 0), (2, 2), (3, 3), (5, 5)]);
        assert_eq!(stores_kept(&t), (4, 2), "{t}");
    }

    #[test]
    fn invoke_reload_can_exit_immediately_or_rejoin_the_loop() {
        // The reload has a dedicated continuation. Its exit shares a
        // destination with the zero-trip exit, so both need edge stores.
        let src = COLLECT.replace("invoke block5(i), unwind block7", "invoke block8, unwind block7
block8:
  after = iadd i, one
  done = icmp eq after, n
  brif done, block6, block5(i)");
        let t = promote_collect(&src, &[(0, 0), (1, 1), (3, 3), (6, 6)]);
        assert_eq!(stores_kept(&t), (3, 4), "{t}");

        // When both successors leave, the call itself is outside the
        // natural loop. Its incoming edge must commit the hot updates.
        let src = COLLECT.replace("invoke block5(i),", "invoke block6,");
        promote_collect(&src, &[(0, 0), (2, 2), (3, 3), (6, 3)]);
    }

    #[test]
    fn multiple_invokes_reload_only_their_own_edges() {
        let src = COLLECT.replace("  call @slow(p)", "  odd = band i, one
  brif odd, block8, block9
block8: cold
  call @slow(p)
  call @slow(p)
  invoke block5(i), unwind block7
block9: cold
  call @slow(p)");
        let t = promote_collect(&src, &[(2, 2), (3, 3), (4, 5), (5, 6)]);
        assert_eq!(stores_kept(&t), (5, 5), "{t}");
    }

    #[test]
    fn landing_pad_sees_the_last_store_before_or_during_the_call() {
        let src = COLLECT.replace("unwind\n", "unwind\ndecl @__forge_test_throw(i64) import cold\n");
        for (at, expected) in [("store new, p", 2), ("return", 3)] {
            let throwing = src.replacen(at, &format!("call @__forge_test_throw(one)\n  {at}"), 1);
            let t = promote_collect(&throwing, &[(1, 1), (5, expected)]);
            assert_eq!(stores_kept(&t), (3, 3), "{t}");
        }
    }

    #[test]
    fn writeback_alone_can_need_the_initial_value() {
        // No loop load and all normal exits follow a store. Only the
        // cold call before that store needs the incoming value.
        let src = r#"
unwind
decl @__forge_test_throw(i64) import cold
func @f(i64) -> i64 local {
  ss0 = slot 8 align 8
block0(n: i64):
  p = stack_addr ss0
  z = iconst.i64 0
  one = iconst.i64 1
  store n, p
  jump block6
block6:
  jump block1(z)
block1(i: i64):
  brif n, block2, block3
block2: cold
  call @__forge_test_throw(one)
  invoke block3, unwind block4
block3:
  store i, p
  next = iadd i, one
  more = icmp ult next, n
  brif more, block1(next), block5
block4: cold
  ex = landingpad
  dropped = load.i64 p
  return dropped
block5:
  result = load.i64 p
  return result
}
"#;
        let t = promote_collect(src, &[(0, 0), (7, 7)]);
        assert_eq!(stores_kept(&t), (3, 3), "{t}");
    }

    #[test]
    fn cold_call_and_invoke_promote_with_keep_stores_on_x86_64() {
        let src = r#"
unwind
decl @grow(i64) import cold
decl @cleanup() import cold
func @f(i64, i64) local {
  deref_args 0 24
  noalias_args 0
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  jump block1(v2)
block1(v3: i64):
  v4 = icmp ult v3, v1
  brif v4, block2, block6
block2:
  v5 = load.i64 v0+16
  v6 = load.i64 v0
  v7 = icmp eq v5, v6
  brif v7, block3, block4
block3: cold
  call @grow(v0)
  invoke block4, unwind block5
block4:
  v8 = iconst.i64 1
  v9 = iadd v5, v8
  store v9, v0+16
  v10 = iadd v3, v8
  jump block1(v10)
block5: cold
  v11 = landingpad
  call @cleanup()
  trap 1
block6:
  return
}
"#;
        let mut m = forge_ir::parse::parse_module(src).unwrap();
        m.decls.x86_64 = true;
        forge_ir::verify::verify_module(&m).unwrap();
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        let changed = run(m.bodies[id.index()].as_mut().unwrap(), &cx);
        forge_ir::verify::verify_module(&m).unwrap();
        assert!(changed, "cold call + invoke should promote v0+16 with keep_stores on x86-64:\n{}", m.body(id).unwrap());
        let t = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
        assert_eq!(stores_kept(&t), (2, 1), "expected 1 preheader load of v0+16, 1 loop load of v0, and 1 kept store:\n{t}");
        assert!(!t.lines().any(|l| l.contains("load.i64") && l.contains("v0+16") && !l.contains("notrap")), "loop load of v0+16 must be eliminated:\n{t}");
    }

    #[test]
    fn promotes_hot_readonly_slot_load_with_cold_call_reload() {
        let src = r#"
decl @grow(i64) import cold
func @f(i64) -> i64 export {
  ss0 = slot 24 align 8
block0(n: i64):
  v = stack_addr ss0
  z = iconst.i64 0
  store z, v+0
  store z, v+8
  store z, v+16
  jump block1(z, z)
block1(i: i64, acc: i64):
  done = icmp uge i, n
  brif done, block5, block2
block2:
  cap = load.i64 notrap v+0
  eq = icmp eq i, cap
  brif eq, block3, block4
block3: cold
  call @grow(v)
  jump block4
block4:
  ptr = load.i64 notrap v+8
  acc2 = iadd acc, ptr
  k1 = iconst.i64 1
  i2 = iadd i, k1
  jump block1(i2, acc2)
block5:
  return acc
}
"#;
        let mut m = forge_ir::parse::parse_module(src).unwrap();
        m.decls.x86_64 = true;
        forge_ir::verify::verify_module(&m).unwrap();
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        assert!(run(m.bodies[id.index()].as_mut().unwrap(), &cx));
        forge_ir::verify::verify_module(&m).unwrap();
        let t = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
        // Both cap (v+0) and ptr (v+8) should reload in the cold grow block, not in hot block2/block4.
        let hot_loads = t.lines().filter(|l| l.contains("load.i64")).count();
        assert!(hot_loads <= 4, "expected only preheader + cold-reload loads:
{t}");
        let f = m.body(id).unwrap();
        let b2_loads = f.block_insts(f.layout[2]).iter().filter(|&&i| matches!(f.inst(i), InstData::Load { .. })).count();
        assert_eq!(b2_loads, 0, "hot block2 load of cap must be promoted:
{t}");
    }

    #[test]
    fn promotes_v256_nested_loop_accumulators_with_scalar_postloop_merge() {
        // Models `xxh3_64_long_default`: inner + outer loops update a `v256`
        // accumulator in a stack slot, then post-loop code reads scalar `i64`
        // lanes from the same slot.
        let src = r#"
func @f(i64, i64) -> i64 export {
  ss0 = slot 32 align 32
block0(outer_n: i64, inner_n: i64):
  p = stack_addr ss0
  z128 = vconst 0x1, 0x2
  z256 = vconcat z128, z128
  store z256, p
  c0 = iconst.i64 0
  jump block1(c0)
block1(ob: i64):
  odone = icmp uge ob, outer_n
  brif odone, block5, block2
block2:
  c0b = iconst.i64 0
  jump block3(c0b)
block3(ib: i64):
  idone = icmp uge ib, inner_n
  brif idone, block4, block6
block6:
  acc = load.v256 p
  inc128 = vconst 0x3, 0x5
  inc256 = vconcat inc128, inc128
  acc2 = viadd.i64x4 acc, inc256
  store acc2, p
  k1 = iconst.i64 1
  ib2 = iadd ib, k1
  jump block3(ib2)
block4:
  sacc = load.v256 p
  m128 = vconst 0xb, 0x7
  m256 = vconcat m128, m128
  sacc2 = vbxor.i64x4 sacc, m256
  store sacc2, p
  k1o = iconst.i64 1
  ob2 = iadd ob, k1o
  jump block1(ob2)
block5:
  l0 = load.i64 p+0
  l1 = load.i64 p+8
  l2 = load.i64 p+16
  l3 = load.i64 p+24
  s01 = iadd l0, l1
  s23 = iadd l2, l3
  res = iadd s01, s23
  return res
}
func @main(i64) -> i64 export {
block0(n: i64):
  r = call @f(n, n)
  return r
}
"#;
        let (text, changed) = promote(src, &[0, 1, 2, 5]);
        assert!(changed, "expected v256 inner and outer loops to be promoted:\n{text}");
        // Both loops' `load.v256` should be gone (known_at_end reuses `z256` from preheader).
        assert_eq!(text.matches("load.v256").count(), 0, "expected 0 v256 loads left:\n{text}");
        // Only the preheader init store and the outer exit store should remain.
        assert_eq!(text.matches("store ").count(), 2, "expected only preheader + exit store:\n{text}");
    }

    #[test]
    fn promotes_v128_and_v256_write_first_loops_with_zero_init() {
        let src = r#"
func @f(i64, i64) -> i64 export {
  ss0 = slot 48 align 32
block0(n: i64, seed: i64):
  p = stack_addr ss0
  c0 = iconst.i64 0
  jump block1(c0)
block1(i: i64):
  v128a = vconst 0x4, 0x9
  v256a = vconcat v128a, v128a
  store v256a, p+0
  store v128a, p+32
  k1 = iconst.i64 1
  i2 = iadd i, k1
  more = icmp ult i2, n
  brif more, block1(i2), block2
block2:
  a = load.i64 p+0
  b = load.i64 p+32
  r = iadd a, b
  r2 = iadd r, seed
  return r2
}
func @main(i64) -> i64 export {
block0(n: i64):
  r = call @f(n, n)
  return r
}
"#;
        let (text, changed) = promote(src, &[1, 2, 4]);
        assert!(changed, "write-first v128/v256 loop should promote:\n{text}");
        assert!(text.contains("vconst 0x0, 0x0"), "expected zero vconst init:\n{text}");
    }

    #[test]
    fn refuses_v256_promotion_on_aliasing_scalar_write_or_hot_call() {
        // Overlapping scalar write at p+8 inside the loop must block v256 promotion.
        let alias_src = r#"
func @f(i64) -> i64 export {
  ss0 = slot 32 align 32
block0(n: i64):
  p = stack_addr ss0
  z128 = vconst 0x1, 0x1
  z256 = vconcat z128, z128
  store z256, p
  c0 = iconst.i64 0
  jump block1(c0)
block1(i: i64):
  done = icmp uge i, n
  brif done, block3, block2
block2:
  acc = load.v256 p
  store acc, p
  k7 = iconst.i64 7
  store k7, p+8
  k1 = iconst.i64 1
  i2 = iadd i, k1
  jump block1(i2)
block3:
  r = load.i64 p+8
  return r
}
func @main(i64) -> i64 export {
block0(n: i64):
  r = call @f(n)
  return r
}
"#;
        let (text, _) = promote(alias_src, &[0, 1, 3]);
        assert!(text.contains("load.v256"), "aliasing scalar write must prevent v256 promotion:\n{text}");

        // Hot call inside loop must prevent v256 promotion (YMMs are caller-saved).
        let call_src = r#"
decl @touch() import
func @f(i64) -> i64 export {
  ss0 = slot 32 align 32
block0(n: i64):
  p = stack_addr ss0
  z128 = vconst 0x1, 0x1
  z256 = vconcat z128, z128
  store z256, p
  c0 = iconst.i64 0
  jump block1(c0)
block1(i: i64):
  done = icmp uge i, n
  brif done, block3, block2
block2:
  acc = load.v256 p
  call @touch()
  store acc, p
  k1 = iconst.i64 1
  i2 = iadd i, k1
  jump block1(i2)
block3:
  r = load.i64 p+0
  return r
}
"#;
        let (text, changed) = promote(call_src, &[]);
        assert!(!changed, "hot call must prevent v256 promotion:\n{text}");

        // Pure backend SIMD intrinsic (`__forge_x86_vpalignr_256_8`) is a single
        // target instruction with no memory/unwind/clobber effects, so it MUST
        // NOT block v256 loop promotion (as in `xxh3_64_long_default`).
        let intrinsic_src = r#"
decl @__forge_x86_vpalignr_256_8(v256, v256) -> v256 import
func @f(i64) -> i64 export {
  ss0 = slot 32 align 32
block0(n: i64):
  p = stack_addr ss0
  z128 = vconst 0x1, 0x2
  z256 = vconcat z128, z128
  store z256, p
  c0 = iconst.i64 0
  jump block1(c0)
block1(i: i64):
  done = icmp uge i, n
  brif done, block3, block2
block2:
  acc = load.v256 p
  rot = call @__forge_x86_vpalignr_256_8(acc, acc)
  acc2 = viadd.i64x4 acc, rot
  store acc2, p
  k1 = iconst.i64 1
  i2 = iadd i, k1
  jump block1(i2)
block3:
  r = load.i64 p+0
  return r
}
"#;
        let (text, changed) = promote(intrinsic_src, &[]);
        assert!(changed, "pure backend intrinsic must not block v256 promotion:\n{text}");
        assert_eq!(text.matches("load.v256").count(), 0, "loop v256 load must be promoted:\n{text}");
    }
}
