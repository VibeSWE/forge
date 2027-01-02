//! Module optimization driver: bottom-up inlining over the call graph plus
//! the per-function pipeline, scheduled in parallel.
//!
//! * Call graph from direct `call`s; SCCs (Tarjan). Edges inside an SCC
//!   (recursion) are never inlined.
//! * A function is processed once all its callees in other SCCs are final:
//!   cheap pre-cleanup, inline call sites by cost model, then the full
//!   per-function pipeline. Independent functions run on worker threads
//!   (dependency-counting scheduler), so the only serialization is along
//!   call chains.
//! * Cost model on the callee's *optimized* body: `InlineHint::Always`
//!   always (unless recursive), `Never` never; skip cold/noreturn callees and
//!   call sites in cold blocks (cleanup code takes small callees, see
//!   `CLEANUP_THRESHOLD`); threshold per level, doubled for `Hint`,
//!   raised for single-call-site local functions and calls inside loops;
//!   caller growth is capped, and so are the copies of one callee in one
//!   caller (`REPEAT_MAX`).
//! * Under `InlinePolicy::Size`/`MinSize` (`-Copt-level=s`/`z`, at O2),
//!   callees shared by more than `SIZE_FEW_SITES` call sites have a
//!   threshold about the size of their call (`SIZE_THRESHOLD`,
//!   `MIN_SIZE_THRESHOLD`), and on native targets a callee with one call site
//!   moves in up to `SIZE_SINGLE_SITE_THRESHOLD` only (wasm32 keeps the O2
//!   single-site budget).
//! * At O3, a call site estimated to run in at most one call of its
//!   function out of eight (`rare_blocks`) gets the O2 threshold.
//! * At O3, large callers have tighter limits outside loops (`BIG_CALLER`).
//!   A few sites can share an unhinted body that carries substantial work
//!   into each copy without known arguments to specialize it.
//! * At O3, callers of `LARGE_CALLER` and more copy fewer bodies that they
//!   share with other callers, and specialize nothing in them.
//! * Under `InlinePolicy::ShareCallees` (O3), that goes for callers of any
//!   size, with tighter limits.
//! * At O3, the shared copies a caller takes outside loops are charged
//!   against a footprint budget of its own size (`FOOTPRINT_MIN`); past it,
//!   only what the arguments cut down still goes in.
//! * Drop glue larger than `GLUE_THRESHOLD` stays a call outside loops;
//!   with several call sites, glue larger than `COLD_GLUE_THRESHOLD` does
//!   too unless it frees what the caller allocated, and shared non-leaf
//!   callees in rare blocks larger than `RARE_SHARED_THRESHOLD`.
//! * At O3, a large copy that stays shared on an error path, of drop glue
//!   or of a recursive type needs a benefit from the call's arguments
//!   (`BENEFIT_COST`).
//! * Afterwards, `Local` functions with no remaining references (calls,
//!   `symbol_addr`, data relocations) have their bodies removed.
//! * Before the late phase, every call that is left of a callee no larger
//!   than its call takes the body (`tiny_callees`), and the functions this
//!   leaves without a reference are removed too.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::Instant;

use forge_ir::*;
use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;

use crate::{OptLevel, PassCtx, run_passes};

/// The instructions of `f` that are code (not lifetime markers).
fn code_insts(f: &Function) -> usize {
    f.layout_insts().filter(|&(_, i)| !matches!(f.inst(i), InstData::Lifetime { .. })).count()
}

/// Inlining cost of a function body (roughly: machine instructions added).
pub fn inline_cost(f: &Function) -> usize {
    f.layout_insts().map(|(_, i)| inst_cost(f, i)).sum()
}

/// `FORGE_UNWIND_CALL_COST=<n>` (tuning, off by default): what a call that
/// may unwind adds to the cost of the body it is in when that body is
/// judged as a callee. Each copy of such a call is one more place the
/// caller's cleanups are reached from: its ranges in the call-site table,
/// its unwind edge, and whatever the copy keeps alive for the landing pad.
/// With 10, the drop glue that frees field after field stays a call
/// instead of being copied into every user. Not the calls of cold blocks
/// (a panic, the cleanup code): a small function with three bounds checks
/// is still the hot helper it was. Nothing without `panic=unwind`.
/// Measured in the README ("Whole program"): code size against
/// instructions, a trade that is not taken by default.
fn unwind_call_cost() -> usize {
    crate::options().unwind_call_cost.unwrap_or(0)
}

/// The calls of block `b` that [`unwind_call_cost`] is about.
fn unwind_calls(f: &Function, b: Block, decls: &ModuleDecls) -> usize {
    if !decls.unwind || is_cold_block(f, b, decls) {
        return 0;
    }
    f.block_insts(b)
        .iter()
        .filter(|&&i| match *f.inst(i) {
            InstData::Call { callee, .. } => decls.may_unwind(callee),
            InstData::CallIndirect { .. } => true,
            _ => false,
        })
        .count()
}

/// [`inline_cost`] of a body as a callee: with `per_call` for each of its
/// [`unwind_calls`].
pub(crate) fn callee_cost(f: &Function, decls: &ModuleDecls, per_call: usize, unrolled: &[(Block, usize)]) -> usize {
    let calls: usize = if per_call == 0 { 0 } else { f.layout.iter().map(|&b| unwind_calls(f, b, decls)).sum() };
    let body_cost: usize = f.layout_insts().map(|(_, i)| inst_cost_with_decls(f, decls, i)).sum();
    body_cost + calls * per_call + unrolled_cost(unrolled, |_| true)
}

/// The unroller's copies (see [`crate::unroll::copies_cost`]) of the loops whose header passes `inc`.
fn unrolled_cost(unrolled: &[(Block, usize)], inc: impl Fn(Block) -> bool) -> usize {
    unrolled.iter().filter(|&&(h, _)| inc(h)).map(|&(_, c)| c).sum()
}

#[inline]
pub(crate) fn inst_cost_with_decls(f: &Function, decls: &ModuleDecls, i: Inst) -> usize {
    if let InstData::Call { callee, .. } = *f.inst(i)
        && crate::util::is_backend_intrinsic(decls.func(callee))
    {
        return 1;
    }
    inst_cost(f, i)
}

#[inline]
fn inst_cost(f: &Function, i: Inst) -> usize {
    match f.inst(i) {
        // (An `invoke` falls through to its normal edge.)
        InstData::Iconst { .. } | InstData::Fconst { .. } | InstData::Jump { .. } | InstData::Return { .. } | InstData::Invoke { .. } => 0,
        // Lifetime markers emit no code.
        InstData::Lifetime { .. } => 0,
        // These annotations and narrowing operations share the input's
        // register. Integer loads and comparisons already clear their high
        // bits, so widening their result adds no instruction either.
        InstData::Unary { op: UnaryOp::NonNull | UnaryOp::Trunc, .. } => 0,
        InstData::Unary { op: UnaryOp::Uext, arg, .. }
            if matches!(f.value_inst_data(*arg), Some(InstData::Load { ty, .. }) if ty.is_int() && ty.bits() <= 32)
                || matches!(f.value_inst_data(*arg), Some(InstData::Icmp { .. })) => 0,
        InstData::Call { args, .. } => 2 + args.len() / 2,
        InstData::CallIndirect { args, .. } => 3 + args.len() / 2,
        InstData::Switch { table, .. } => 2 + f.switches[table.index()].cases.len() / 2,
        _ => 1,
    }
}

/// The stack slots of `f` that only its own loads and stores see: every use
/// of their address is the address operand of a `load` or a `store` that is
/// not volatile. Slots wider than the 64 bytes [`pruned_cost`] tracks are
/// left out.
fn private_slots(f: &Function) -> Vec<bool> {
    let mut private: Vec<bool> = f.slots.iter().map(|s| s.size <= 64).collect();
    let slot_of = |v: Value| match f.value_inst_data(f.resolve(v)) {
        Some(&InstData::StackAddr { slot, .. }) => Some(slot.index()),
        _ => None,
    };
    for (_, i) in f.layout_insts() {
        let (addr, volatile) = match *f.inst(i) {
            InstData::Load { flags, addr, .. } => (Some(addr), flags.contains(MemFlags::VOLATILE)),
            InstData::Store { flags, addr, .. } => (Some(addr), flags.contains(MemFlags::VOLATILE)),
            _ => (None, false),
        };
        let mut addr_uses = 0;
        f.for_each_arg(i, |v| {
            if let Some(s) = slot_of(v) {
                // (A store of the address to the slot itself names it twice.)
                if volatile || addr != Some(v) || addr_uses > 0 {
                    private[s] = false;
                }
                addr_uses += 1;
            }
        });
    }
    private
}

/// [`callee_cost`] of what is left of `f` when its params `consts`
/// (`(index, value)`) have these values, as the caller's pipeline leaves the
/// copy:
///
/// * The integers that the constants decide are computed (`i & 1`,
///   `i + 1 < 10`). A `brif` or `switch` on one has one successor and is a
///   jump itself, and only the blocks reached that way count. serde_json's
///   `skip_to_escape(validate)` holds a `memchr2` and a word-at-a-time scan,
///   and every caller picks one with a constant; curve25519-dalek's
///   `carry(&mut z, i)` picks the 25- or the 26-bit limb with `i % 2` and
///   checks `i + 1` against the length of `z`.
/// * A load from a private stack slot (see [`private_slots`]) is a constant
///   when its own block stored constants to every byte it reads, and
///   nothing else to them since. A slot whose loads all are, and that only
///   constants are stored to, is a constant itself: its stores, its loads
///   and its address are free. That is the `[u32; 8]` behind a
///   `_mm256_set_epi32`, written as four words and loaded as one `v256`.
///   A fill counts in its own block alone: after a join it is on some of
///   the paths to the load, and in a loop header the body may have stored
///   something else since. The cost then does not depend on the order the
///   blocks are walked in either.
fn pruned_cost(f: &Function, consts: &[(usize, u128)], decls: &ModuleDecls, unrolled: &[(Block, usize)]) -> usize {
    let Some(entry) = f.entry_block() else { return usize::MAX };
    let params = f.block_params(entry);
    // The integers the constants decide.
    let mut vals: FxHashMap<Value, u128> = FxHashMap::default();
    // The values that fold, these and the vectors and floats made of
    // constants: helpers that pack constant arguments into scalars or
    // vectors (e.g. `_mm_setr_epi8` lookup tables) are charged their
    // post-folding cost rather than their unfolded lane-assembly IR.
    let mut const_vals = vec![false; f.values.len()];
    for &(idx, c) in consts {
        if let Some(&p) = params.get(idx) {
            vals.insert(p, crate::util::mask(f.value_type(p), c));
            const_vals[p.index()] = true;
        }
    }
    let private = if f.slots.is_empty() { Vec::new() } else { private_slots(f) };
    // Per private slot: the bytes that hold constants stored in the block
    // being walked, whether an access was not one of a constant, and what
    // its accesses cost if so.
    let mut filled = vec![0u64; private.len()];
    let mut opaque = vec![false; private.len()];
    let mut pending = vec![0usize; private.len()];
    // The private slot and the bytes of it that an access of `size` bytes at
    // `addr + offset` covers; no bytes when it leaves the slot.
    let slot_bytes = |addr: Value, offset: i32, size: u32| -> Option<(usize, u64)> {
        let &InstData::StackAddr { slot, offset: base } = f.value_inst_data(f.resolve(addr))? else { return None };
        let s = slot.index();
        if !private[s] {
            return None;
        }
        let start = i64::from(base) + i64::from(offset);
        let fits = size > 0 && start >= 0 && start + i64::from(size) <= i64::from(f.slots[s].size);
        Some((s, if fits { (u64::MAX >> (64 - size)) << start } else { 0 }))
    };
    let mut seen = vec![false; f.blocks.len()];
    let mut stack = vec![entry];
    seen[entry.index()] = true;
    let mut cost = 0;
    let mut folded_v128 = false;
    let per_call = unwind_call_cost();
    // A block is walked after its dominators: every path to it that the
    // constants leave goes through them.
    while let Some(b) = stack.pop() {
        // What another block stored is not known here: that block is on
        // some of the paths to this one, or this one runs again after it.
        filled.fill(0);
        let mut only = None;
        for &i in f.block_insts(b) {
            let known = |v: Value| -> Option<u128> {
                let v = f.resolve(v);
                vals.get(&v).copied().or_else(|| Some(crate::util::mask(f.value_type(v), f.iconst_value(v)? as u128)))
            };
            let konst = |v: Value| const_vals[f.resolve(v).index()];
            let val = match *f.inst(i) {
                InstData::Binary { op, args: [x, y] } if !op.is_float() => {
                    known(x).zip(known(y)).and_then(|(x, y)| crate::fold::binary(op, f.value_type(f.first_result(i)), x, y))
                }
                InstData::Unary { op, ty, arg } if op != UnaryOp::NonNull && ty.is_int() && f.value_type(arg).is_int() => {
                    known(arg).and_then(|x| crate::fold::unary(op, f.value_type(arg), ty, x))
                }
                InstData::Icmp { cc, args: [x, y] } if f.value_type(x).is_int() => {
                    known(x).zip(known(y)).map(|(p, q)| crate::fold::icmp(cc, f.value_type(x), p, q) as u128)
                }
                InstData::Select { cond, args: [x, y] } => known(cond).and_then(|c| known(if c != 0 { x } else { y })),
                _ => None,
            };
            // Whether the instruction costs nothing, and whether its result is a constant.
            let (free, folds) = match *f.inst(i) {
                _ if val.is_some() => (true, true),
                InstData::Iconst { .. } | InstData::Fconst { .. } | InstData::Vconst { .. } => (true, true),
                InstData::Binary { op, args: [a, b] } if !op.can_trap() => {
                    let c = konst(a) && konst(b);
                    (c, c)
                }
                InstData::Unary { op, arg, .. } if op != UnaryOp::NonNull => {
                    let c = konst(arg);
                    (c, c)
                }
                InstData::Splat { arg, .. }
                | InstData::ExtractLane { arg, .. }
                | InstData::VUnary { arg, .. }
                | InstData::VBitmask { arg, .. }
                | InstData::VReduce { arg, .. }
                | InstData::VHalf { arg, .. } => {
                    let c = konst(arg);
                    (c, c)
                }
                InstData::Icmp { args: [a, b], .. }
                | InstData::Fcmp { args: [a, b], .. }
                | InstData::Overflow { args: [a, b], .. }
                | InstData::InsertLane { args: [a, b], .. }
                | InstData::VBinary { args: [a, b], .. }
                | InstData::VIcmp { args: [a, b], .. }
                | InstData::VFcmp { args: [a, b], .. }
                | InstData::Shuffle { args: [a, b], .. }
                | InstData::VConcat { args: [a, b] } => {
                    let c = konst(a) && konst(b);
                    (c, c)
                }
                // The arm a known condition picks, a constant or not.
                InstData::Select { cond, args: [a, b] } => match known(cond) {
                    Some(c) => (true, konst(if c != 0 { a } else { b })),
                    None => {
                        let c = konst(cond) && konst(a) && konst(b);
                        (c, c)
                    }
                },
                InstData::Fma { args: [m, a, b] }
                | InstData::VFma { args: [m, a, b], .. }
                | InstData::VSelect { args: [m, a, b] } => {
                    let c = konst(m) && konst(a) && konst(b);
                    (c, c)
                }
                InstData::StackAddr { slot, .. } if private[slot.index()] => {
                    pending[slot.index()] += inst_cost(f, i);
                    (true, false)
                }
                InstData::Store { value, addr, offset, .. } => match slot_bytes(addr, offset, f.value_type(value).bytes()) {
                    Some((s, bytes)) => {
                        if bytes != 0 && konst(value) {
                            filled[s] |= bytes;
                        } else {
                            // Its bytes are no constants any more (all of
                            // them when it leaves the slot).
                            filled[s] &= if bytes != 0 { !bytes } else { 0 };
                            opaque[s] = true;
                        }
                        pending[s] += inst_cost(f, i);
                        (true, false)
                    }
                    None => (false, false),
                },
                InstData::Load { ty, addr, offset, .. } => match slot_bytes(addr, offset, ty.bytes()) {
                    Some((s, bytes)) => {
                        let c = bytes != 0 && filled[s] & bytes == bytes;
                        opaque[s] |= !c;
                        pending[s] += inst_cost(f, i);
                        (true, c)
                    }
                    None => (false, false),
                },
                InstData::Brif { cond, then_dest, else_dest } => {
                    only = known(cond).map(|c| if c != 0 { then_dest.block } else { else_dest.block });
                    (only.is_some(), false)
                }
                InstData::Switch { arg, table } => {
                    only = known(arg).map(|c| {
                        let d = &f.switches[table.index()];
                        d.cases.iter().find(|x| x.0 as u128 == c).map_or(d.default.block, |x| x.1.block)
                    });
                    (only.is_some(), false)
                }
                _ => (false, false),
            };
            if let Some(x) = val {
                vals.insert(f.first_result(i), x);
            }
            if folds {
                for r in f.inst_results(i) {
                    const_vals[r.index()] = true;
                    folded_v128 |= f.value_type(r).is_vector();
                }
            }
            if !free {
                cost += inst_cost_with_decls(f, decls, i);
            }
        }
        if per_call != 0 {
            cost += per_call * unwind_calls(f, b, decls);
        }
        let mut reach = |s: Block| {
            if !seen[s.index()] {
                seen[s.index()] = true;
                stack.push(s);
            }
        };
        match (only, f.terminator(b)) {
            (Some(s), _) => reach(s),
            (None, Some(t)) => (0..crate::util::num_edges(f, t)).for_each(|k| reach(crate::util::edge(f, t, k).block)),
            (None, None) => {}
        }
    }
    // A slot that something else than constants went through stays.
    cost += pending.iter().zip(&opaque).filter(|&(_, &o)| o).map(|(&c, _)| c).sum::<usize>();
    if cost == 0 && folded_v128 {
        cost = 1;
    }
    cost + unrolled_cost(unrolled, |h| seen[h.index()])
}

/// The value of `v` when it is a constant or a comparison of two constants.
fn const_cond(f: &Function, v: Value) -> Option<u128> {
    let v = f.resolve(v);
    match *f.value_inst_data(v)? {
        InstData::Iconst { imm, .. } => Some(crate::util::mask(f.value_type(v), imm as u128)),
        InstData::Icmp { cc, args: [a, b] } => {
            let (a, b) = (f.resolve(a), f.resolve(b));
            Some(crate::fold::icmp(cc, f.value_type(a), f.iconst_value(a)? as u128, f.iconst_value(b)? as u128) as u128)
        }
        _ => None,
    }
}

/// The one successor of terminator `t` when it branches on a constant.
fn const_succ(f: &Function, t: Inst) -> Option<Block> {
    match *f.inst(t) {
        InstData::Brif { cond, then_dest, else_dest } => const_cond(f, cond).map(|c| if c != 0 { then_dest.block } else { else_dest.block }),
        InstData::Switch { arg, table } => {
            let c = const_cond(f, arg)?;
            let d = &f.switches[table.index()];
            // The selector is masked to its type, a case key is not: a key
            // wider than the selector can never match (see `SwitchData`).
            Some(d.cases.iter().find(|x| x.0 as u128 == c).map_or(d.default.block, |x| x.1.block))
        }
        _ => None,
    }
}

/// Marks in `live` what the successors of `starts` reach, taking one edge of a branch on a constant.
/// The blocks reached from another by jumps alone, each the only way into
/// its target, mapped to the block such a chain starts at.
fn jump_runs(f: &Function) -> FxHashMap<Block, Block> {
    let mut preds = vec![0u32; f.blocks.len()];
    for &b in &f.layout {
        for s in f.successors(b) {
            preds[s.index()] += 1;
        }
    }
    let entry = f.entry_block();
    let next = |b: Block| match f.terminator(b).map(|t| f.inst(t)) {
        Some(&InstData::Jump { dest }) if preds[dest.block.index()] == 1 && Some(dest.block) != entry => Some(dest.block),
        _ => None,
    };
    let mut inner = vec![false; f.blocks.len()];
    for &b in &f.layout {
        if let Some(s) = next(b) {
            inner[s.index()] = true;
        }
    }
    let mut runs = FxHashMap::default();
    for &head in &f.layout {
        // (A cycle of such jumps has no head, and nothing reaches it.)
        if inner[head.index()] {
            continue;
        }
        let mut b = head;
        while let Some(s) = next(b) {
            runs.insert(s, head);
            b = s;
        }
    }
    runs
}

fn mark_live(f: &Function, starts: &[Block], live: &mut [bool]) {
    let mut stack: SmallVec<[Block; 16]> = starts.iter().copied().collect();
    for &s in starts {
        live[s.index()] = true;
    }
    while let Some(b) = stack.pop() {
        let Some(t) = f.terminator(b) else { continue };
        let mut reach = |s: Block| {
            if !live[s.index()] {
                live[s.index()] = true;
                stack.push(s);
            }
        };
        match const_succ(f, t) {
            Some(s) => reach(s),
            None => (0..crate::util::num_edges(f, t)).for_each(|k| reach(crate::util::edge(f, t, k).block)),
        }
    }
}

/// Largest callee inlined at a call in cleanup code (a landing pad and
/// what only it reaches). Such a call is nearly always the drop glue of a
/// local: out of line, it takes the address of the local, so the value
/// lives in memory on the normal path too, and whatever the local owns
/// escapes there. A heap allocation that `heap2stack` or `heapfwd` would
/// remove (the `Ident` clone that `peek_keyword` compares and drops) then
/// stays, although no panic ever happens. Small glue costs about what its
/// call does; larger glue stays out of line, as in every cold block.
const CLEANUP_THRESHOLD: usize = 45;

/// Largest drop glue inlined at a call outside loops (in cleanup code:
/// `CLEANUP_THRESHOLD`). Glue is called wherever a value of its type
/// dies, once per early return of every function that owns one: the glue
/// of a struct with a few `String`s, `Vec`s and `Arc`s costs 50 to 110
/// and was copied to each of those places. Small glue (one buffer to
/// free) costs about what its call does, and is what lets an allocation
/// meet its release in the caller. carnet's perf bench: `__text`
/// 10 891 632 -> 10 449 264 (-4.1%) for as many instructions retired
/// (101.11 G -> 101.13 G); synbench 807 856 -> 801 392 and realworld
/// 961 840 -> 959 280, as many instructions. With 35 or 40 carnet loses
/// 0.5% more and realworld runs 0.7% more instructions; with 25 synbench
/// runs 3.5% more.
const GLUE_THRESHOLD: usize = 45;

/// Largest drop glue with several call sites inlined outside loops when
/// the copy frees nothing the caller allocated (see [`ends_meet`]), and
/// the limit in a caller past `BIG_CALLER`. Such glue only runs where a
/// value dies, once per call of its caller: the copy saves a call and
/// costs its body at every scope exit of every owner. Glue that frees
/// what the caller allocated keeps `GLUE_THRESHOLD`: that is the hot glue
/// of a parser (syn's `peek` builds an `Ident`, compares and drops it),
/// where `heap2stack` and `heapfwd` remove the allocation once both ends
/// meet. Inside loops glue keeps `GLUE_THRESHOLD` and the loop bonus.
///
/// `forge build --release`, with `RARE_SHARED_THRESHOLD`: realworld
/// `__text` 920,368 -> 904,560 bytes for as many instructions and cycles,
/// synbench 750,384 -> 739,376 bytes and 0.1 to 0.35% fewer instructions.
/// 20 for all glue outside loops, without the exemption, saved 14.4 KB of
/// realworld alone but ran synbench 3.4% more instructions; 12 instead of
/// 20 with the exemption, 3.5% more. 12 in callers past `BIG_CALLER` saves
/// 0.6 KB more, for the same instructions.
const COLD_GLUE_THRESHOLD: usize = 20;
const BIG_CALLER_GLUE_THRESHOLD: usize = 12;

/// Largest callee with several call sites inlined in a rare block (see
/// [`rare_blocks`]) outside loops, unless it is a leaf (see [`is_leaf`]).
/// A rare block runs in at most one call of its function out of eight;
/// what a copy there takes along (the regex translator's `push` at 27
/// places behind the arms of its `match`es) is code for a path that
/// seldom runs. Leaves keep the rare-block limit of `O2_THRESHOLD`: they
/// are the end of a hot path more often than not (serde_json's
/// `f64_from_parts` behind three `match`es of the number parser: kept out
/// of line, realworld runs 0.1% more instructions for 1.7 KB less code).
const RARE_SHARED_THRESHOLD: usize = 20;

/// Copies of one callee inlined into one caller, when the callee costs
/// more than `REPEAT_COST` inside loops or `REPEAT_NOLOOP_COST` outside loops.
/// A function that calls the same helper again and again (the parser's
/// `char()` at 84 places, the translator's `push` at 41, one boxed
/// constructor per match arm) gets its body that many times: the first
/// copies make the common path call-free, each further one adds as much code
/// for a path that is no more likely than the others. Smaller callees cost
/// about what their call does and are always taken; `Always` callees and
/// dropped results are not counted.
///
/// The sites of one block are not alternatives: they all run when the block
/// does. In a loop (or in a function called from one) a copy taken there
/// makes the iteration call-free only if the other sites of the block get
/// theirs, so the limit does not refuse a site that runs with a copy already
/// taken (the 32 `sha256_digest_round_x2` and 12 schedule steps of a SHA-256
/// block, each passing `[u32; 4]` through memory when it stays a call: with
/// 2 of them inlined the block function ran 2.4x LLVM's time, with all of
/// them 1.1x). Such sites still answer to the caller's size limits, and to
/// this one outside loops, where the calls of a run are paid once.
const REPEAT_MAX: u32 = 2;
/// At O3 on native targets, compact small-stack `#[inline]` helpers called in
/// non-rare loop blocks (`lvl_depth > 0 && lrtier == 0`) get the `VeryHot`
/// repeat-copy budget (`REPEAT_MAX + 2`), keeping hot multi-call search and
/// iterator loops (`str::find(char)`, `SplitInternal::next`, `CharIndices::next`)
/// free of out-of-line calls without bloating non-loop callers or rare switch arms.
const REPEAT_HINT_LOOP_COST: usize = O3_THRESHOLD;
const REPEAT_HINT_LOOP_MAX_SLOTS: u32 = 64;
const REPEAT_HINT_LOOP_MAX_CALLS: u8 = 2;

/// A short literal in a length-checking wrapper folds the length call
/// and can expose a fixed-size comparison. Only inspect the entry of a
/// wrapper that would otherwise hit the per-callee copy limit.
fn folds_literal_length(
    f: &Function,
    args: ValueList,
    body: &Function,
    decls: &ModuleDecls,
) -> bool {
    use crate::instcombine::{MAX_MEMCMP_INLINE, literal_strlen, strlen_argument};
    let Some(entry) = body.entry_block() else {
        return false;
    };
    body.block_insts(entry).iter().any(|&i| {
        if let Some(ptr) = strlen_argument(body, decls, i)
            && let ValueDef::Param(b, n) = body.value_def(ptr)
            && b == entry
            && let Some(&arg) = f.list(args).get(n as usize)
        {
            return literal_strlen(f, decls, arg)
                .is_some_and(|len| len <= MAX_MEMCMP_INLINE as usize);
        }
        false
    })
}

/// A callee up to this many times the threshold is walked for what its
/// constant arguments leave of it (see [`pruned_cost`]).
const PRUNED_MAX: usize = 4;
const REPEAT_COST: usize = 45;
const REPEAT_NOLOOP_COST: usize = 24;

struct ModInfo {
    /// SCC id per function in the full call graph (before cutting cycles):
    /// members of one recursive family are inlined into each other only
    /// inside loops.
    family: Vec<u32>,
    family_size: Vec<u32>,
    /// Members of a recursive family entered from outside it (called from
    /// another SCC, non-local, or address-taken).
    entry_member: BitSet,
    /// Scheduled bodies outside cycle heads and remaining multi-member SCCs.
    ordered_bodies: BitSet,
    call_sites: Vec<u32>,
    addr_taken: BitSet,
    /// Functions called by a recursive function: what they do runs as
    /// often as the recursion turns.
    rec_called: BitSet,
    /// Functions called from inside a loop (or through small forwarding
    /// wrappers called from a loop).
    loop_called: BitSet,
    /// A fixed base cost supplied by the caller or the tuning override.
    threshold: Option<usize>,
    /// The x86-64 final link chose its own speed budget. An explicit
    /// threshold keeps control of the rare-arm decision.
    auto_speed_link: bool,
    /// Apply the shared-frame and predicted-rare restrictions.
    limit_shared: bool,
    /// Shared callees have the limits of [`InlinePolicy::ShareCallees`].
    share_callees: bool,
    /// Shared callees have the limit of [`InlinePolicy::FewCopies`].
    few_copies: bool,
    /// Shared copies are charged against the caller's footprint budget
    /// (see [`FOOTPRINT_MIN`]).
    footprint: bool,
    /// Large shared copies need a benefit (see [`BENEFIT_COST`]).
    benefit: bool,
    /// The tighter few-site limits (see [`O3_FEW_SITES`]); with
    /// `FORGE_NO_FEW_SITES_LIMIT=1`, the older `O3_FEW_SITES_WIDE` ones.
    few_limit: bool,
    /// Mid-size few-site copies need a benefit (see [`FEW_BENEFIT_COST`]).
    few_gate: bool,
    /// [`InlinePolicy::size_level`] at O2 (0 otherwise).
    size: u8,
    /// Module-wide PGO hotness cutoffs (`u64::MAX` when no PGO profile is active).
    pgo_hot_cutoff: u64,
    pgo_very_hot_cutoff: u64,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum PgoSite {
    Unknown,
    /// Call site inside an untrained / PGO-cold function (`pgo_entry_count == Some(0)`).
    ColdFunc,
    /// Zero-count block inside a PGO-executed function (`pgo_entry_count > Some(0)`).
    ColdBlock,
    Warm,
    Hot,
    VeryHot,
}

impl PgoSite {
    #[inline]
    fn is_hot(self) -> bool {
        matches!(self, PgoSite::Hot | PgoSite::VeryHot)
    }

    #[inline]
    fn is_cold(self) -> bool {
        matches!(self, PgoSite::ColdFunc | PgoSite::ColdBlock)
    }
}

fn pgo_xcrate_hot() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("FORGE_PGO_XCRATE_HOT")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(60)
    })
}

fn pgo_xcrate_very_hot_env() -> Option<usize> {
    static V: OnceLock<Option<usize>> = OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("FORGE_PGO_XCRATE_VERY_HOT")
            .ok()
            .and_then(|s| s.parse().ok())
    })
}

/// Cross-crate inline cost limit for `PgoSite::VeryHot` sites.
/// Verified in `wave28_two_input_trunc_mask_pgo.lean` §3 (T23–T26):
/// non-loop, non-O3, size-mode, cold, pad, and explicitly overridden sites
/// keep the exact baseline limit (`100` or the env override); eligible
/// `VeryHot` O3 in-loop sites allow up to `160` so hot cross-crate helpers
/// (e.g. `HashMap::contains_key`, `DefaultHasher::write_str`, `Vec::push_mut`)
/// can inline into hot loops while preserving all downstream caller-size caps.
fn pgo_xcrate_very_hot(eligible_in_loop_o3: bool) -> usize {
    pgo_xcrate_very_hot_env().unwrap_or(if eligible_in_loop_o3 { 160 } else { 100 })
}

fn pgo_hot_cap() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("FORGE_PGO_HOT_CAP")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(180)
    })
}

/// Avoid treating one-off paths as hot once the profile has enough samples.
const PGO_MIN_HOT: u64 = 16;

/// Computes module-wide `(hot_cutoff, very_hot_cutoff)` from non-zero PGO block
/// counts across executed functions (cumulative 95% and 80% of dynamic counts).
fn compute_pgo_cutoffs(m: &Module) -> (u64, u64) {
    let mut counts: Vec<u64> = Vec::new();
    for f in m.bodies.iter().flatten() {
        if f.pgo_entry_count.is_some_and(|c| c > 0) && !f.pgo_block_counts.is_empty() {
            for &c in &f.pgo_block_counts {
                if c > 0 && c != crate::pgo::PGO_COUNT_UNKNOWN {
                    counts.push(c);
                }
            }
        }
    }
    if counts.is_empty() {
        return (u64::MAX, u64::MAX);
    }
    counts.sort_unstable_by(|a, b| b.cmp(a));
    let max_cnt = counts[0];
    let total: u128 = counts.iter().map(|&c| u128::from(c)).sum();
    let target_vh = (total * 80).div_ceil(100);
    let target_h = (total * 95).div_ceil(100);
    let mut cum = 0u128;
    let mut very_hot = max_cnt;
    let mut hot = max_cnt;
    let mut got_vh = false;
    for &c in &counts {
        cum += u128::from(c);
        if !got_vh && cum >= target_vh {
            very_hot = c;
            got_vh = true;
        }
        if cum >= target_h {
            hot = c;
            break;
        }
    }
    let min_hot = if max_cnt >= 100 { PGO_MIN_HOT } else { 1 };
    let hot = hot.max(min_hot);
    let very_hot = very_hot.max(hot);
    (hot, very_hot)
}

#[inline]
fn classify_pgo_site(f: &Function, b: Block, info: &ModInfo) -> PgoSite {
    if f.pgo_entry_count == Some(0) {
        return PgoSite::ColdFunc;
    }
    if f.pgo_entry_count.is_none() || f.pgo_block_counts.is_empty() {
        return PgoSite::Unknown;
    }
    let c = f.pgo_block_counts.get(b.index()).copied().unwrap_or(crate::pgo::PGO_COUNT_UNKNOWN);
    if c == crate::pgo::PGO_COUNT_UNKNOWN {
        PgoSite::Unknown
    } else if c == 0 {
        PgoSite::ColdBlock
    } else if c >= info.pgo_very_hot_cutoff {
        PgoSite::VeryHot
    } else if c >= info.pgo_hot_cutoff {
        PgoSite::Hot
    } else {
        PgoSite::Warm
    }
}

impl ModInfo {
    /// Effective call-site count of `fid`, accounting for external callers
    /// (`Linkage::Export`) and address-taken references whose out-of-line body
    /// must survive even if every local call site is inlined.
    #[inline]
    fn effective_sites(&self, fid: FuncId, d: &FuncDecl) -> u32 {
        let n = self.call_sites[fid.index()];
        if d.is_root() || self.addr_taken.contains(fid.index()) {
            n.saturating_add(1)
        } else {
            n
        }
    }
}

struct Done<'a> {
    body: &'a Function,
    cost: usize,
    /// Inlining cost of non-cold blocks only (excludes panic/cold blocks).
    hot_cost: usize,
    /// What the unroller adds to each copy, by loop header (in `cost` already).
    unrolled: SmallVec<[(Block, usize); 2]>,
    predicate_path: Option<usize>,
    /// An unhinted, mid-size body with several sites and work that is
    /// likely to survive copying into a caller (see [`costly_to_duplicate`]).
    costly_to_duplicate: bool,
    /// Every path from the entry to a `return` passes cold code (see
    /// [`returns_through_cold`]): an error constructor.
    error_path: bool,
    /// `true` when the function is `#[cold]` or every path from entry to
    /// `return` passes through cold code (including calls to other `cold_return`
    /// callees). On 64-bit targets, not when it loops outside that code (see
    /// [`loops_outside_cold`]).
    cold_return: bool,
    /// `true` when at least one statically non-cold block ends in `Return`.
    has_normal_return: bool,
    /// What a caller may remove of the body (see [`Specializes`]).
    specializes: Specializes,
    /// The body calls `__rust_alloc` itself.
    allocs: bool,
    /// The body calls `__rust_dealloc` itself.
    frees: bool,
    /// Non-cold direct call count (clamped at 255).
    non_cold_calls: u8,
    /// Whether the body contains a non-cold indirect call.
    has_indirect_call: bool,
    /// Whether the body contains a natural loop.
    has_loop: bool,
    /// Total bytes of stack slots declared in the body.
    slot_bytes: u32,
    /// Partial inlining plan (see [`partial_plan`]).
    partial: Option<Partial>,
    /// The same when the slow side is cold code (see [`cold_tail_plan`]).
    cold_tail: Option<Partial>,
    /// A split at a second, replayable guard inside a widely shared loop
    /// helper (see [`guard_split_plan`]). Boxed because it is rare; only the
    /// high fan-out rule in `inline_into` reads it.
    guard_split: Option<Box<Partial>>,
    /// Callees of direct calls the early pipeline made out of indirect
    /// ones, here or in a body inlined here (see [`inline_late_calls`]).
    late: SmallVec<[FuncId; 2]>,
    /// Callees whose calls the body kept because `REPEAT_MAX` copies were taken.
    repeat_capped: SmallVec<[FuncId; 2]>,
    /// Whether the body retains a direct call to an inline-eligible callee
    /// blocked solely by `target_features_compatible` (or transitively calls a
    /// callee with such a blocked call).
    has_feature_blocked_calls: bool,
    /// Whether early passes deferred wide-slot (`>= 32` bytes) SROA/CSE so a
    /// feature-unlocking caller can coalesce and promote `V256` slots intact.
    deferred_wide_slots: bool,
    /// Whether the body is an acyclic `#[target_feature]` leaf wrapper (calling
    /// at most in-place backend intrinsics, plus panics from cold blocks) that
    /// touches `V256`/`V512` types/ops, backend intrinsics, 32- or 64-byte
    /// `sret` constructors, or 32- or 64-byte copies, or computes a vector on
    /// lanes (see [`has_simd_or_intrinsic`]).
    is_simd_leaf: bool,
    /// Passes clean at the end of `pipeline_early` (bitmask over `PASSES`).
    early_clean: crate::PassMask,
}

/// Both stage 1 schedules may read only direct or transitive dependencies.
/// Calls copied by inlining inherit the callee's dependencies. Exclude
/// cycle heads and remaining SCCs, where edges can be missing. A call
/// exposed by devirtualization may have no edge at all, so an address-taken
/// target must also be a direct dependency of this caller.
struct Callees<'a, 'body> {
    caller: FuncId,
    direct: &'a [FuncId],
    info: &'a ModInfo,
    done: &'a [OnceLock<Box<Done<'body>>>],
}

impl<'a, 'body> Callees<'a, 'body> {
    #[inline]
    fn get(&self, g: FuncId) -> Option<&'a Done<'a>> {
        if g == self.caller
            || !self.info.ordered_bodies.contains(g.index())
            || (self.info.addr_taken.contains(g.index()) && self.direct.binary_search(&g).is_err())
        {
            return None;
        }
        Some(self.done[g.index()].get().map(Box::as_ref).expect("callee must finish before its caller"))
    }
}

impl Done<'_> {
    fn fits(&self, limit: usize) -> bool {
        self.cost <= limit || (self.cost <= limit.saturating_mul(4) && self.predicate_path.is_some_and(|c| c <= limit))
    }

    #[inline]
    fn is_leaf(&self) -> bool {
        self.non_cold_calls == 0 && !self.has_indirect_call
    }

    /// A shared helper can be hot in aggregate even if most sites are
    /// warm. Keep its common path within O2 and bound the whole copy,
    /// including any cold paths and stack slots.
    fn is_warm_helper(&self, cutoff: u64) -> bool {
        self.body.pgo_entry_count.is_some_and(|n| n >= cutoff && n != crate::pgo::PGO_COUNT_UNKNOWN)
            && self.hot_cost <= O2_THRESHOLD
            && self.cost <= PGO_WARM_MAX
            && self.slot_bytes <= PGO_SMALL_MAX_SLOTS
            && !self.has_loop
            && !self.has_indirect_call
            && self.non_cold_calls <= 1
    }

    #[inline]
    fn is_simd_feature_leaf(&self, d: &FuncDecl) -> bool {
        self.is_simd_feature_leaf_at(d, self.cost)
    }

    /// [`Done::is_simd_feature_leaf`] for a call site that keeps `cost` of
    /// the body. Constant arguments can leave one arm of a large one:
    /// `fearless_simd`'s `cross_block_alignr_256x1` kernel costs 126 for its
    /// 16 `alignr` arms and bounds checks, and 16 at a `slide_f32x8::<N>`
    /// call that knows the shift.
    #[inline]
    fn is_simd_feature_leaf_at(&self, d: &FuncDecl, cost: usize) -> bool {
        d.inline != InlineHint::Never && self.is_simd_leaf && !self.has_loop && cost <= FEATURE_LEAF_MAX
    }

    /// Whether a call site that takes `cost` of the body (`partial`: its
    /// fast side only) inlines a SIMD feature leaf. The site copies the whole
    /// body before its constants prune it, so the body may cost at most
    /// `PRUNED_MAX` leaves.
    #[inline]
    fn is_simd_feature_leaf_site(&self, d: &FuncDecl, cost: usize, partial: bool) -> bool {
        self.is_simd_feature_leaf(d)
            || (!partial && self.cost <= PRUNED_MAX * FEATURE_LEAF_MAX && self.is_simd_feature_leaf_at(d, cost))
    }
}

/// Largest cost for a SIMD `#[target_feature]` leaf wrapper (e.g.
/// `_mm256_broadcast_ps`, `_mm256_setr_ps`, `_mm256_setr_epi8`) that must
/// inline past caller-size / repeat caps to avoid `vzeroupper` + ABI calls.
const FEATURE_LEAF_MAX: usize = 64;

/// Whether `b` makes no real calls (only in-place backend instruction
/// intrinsics, including side-effecting ones such as `maskstore`/`prefetch`).
fn calls_only_backend_intrinsics(b: &Function, decls: &ModuleDecls) -> bool {
    b.layout_insts().all(|(_, i)| match *b.inst(i) {
        InstData::Call { callee, .. } => crate::util::is_backend_intrinsic(decls.func(callee)),
        InstData::CallIndirect { .. } => false,
        _ => true,
    })
}

/// [`calls_only_backend_intrinsics`], where a cold block may also call a
/// cold or `noreturn` function (the panic of a bounds check, such as
/// `a[..64]` in a `_mm512_loadu_si512` getter): that call is not on the path
/// that returns the vector.
fn calls_only_backend_intrinsics_or_panics(b: &Function, decls: &ModuleDecls) -> bool {
    b.layout.iter().all(|&blk| {
        let cold = b.blocks[blk.index()].cold;
        b.block_insts(blk).iter().all(|&i| match *b.inst(i) {
            InstData::Call { callee, .. } => {
                let d = decls.func(callee);
                crate::util::is_backend_intrinsic(d) || (cold && (d.noreturn || d.cold))
            }
            InstData::CallIndirect { .. } => false,
            _ => true,
        })
    })
}

/// Whether `b` touches `Type::V256` or `Type::V512` values/ops, calls in-place backend
/// intrinsics, is a 32- or 64-byte `sret` vector constructor (such as
/// `_mm256_setr_ps` / `_mm256_setr_epi8`, or a `_mm512_loadu_si512` getter,
/// whose `ptr::read_unaligned::<__m512i>` copies 8x `i64` into the `sret`),
/// is a 32- or 64-byte `byref` pure store/copy wrapper (such as
/// `_mm256_storeu_si256` lowered to 4x `load.i64`/`store.i64` under default
/// SysV ABI), performs a fixed 32- or 64-byte `MemOp::Copy`/`Move`, or
/// computes a vector on lanes of any width (see [`makes_lane_vector`]).
fn has_simd_or_intrinsic(b: &Function, decls: &ModuleDecls) -> bool {
    let wide = |ty: Type| matches!(ty, Type::V256 | Type::V512);
    let vector_bytes = |n: u32| matches!(n, 32 | 64);
    if b.sig.params.iter().any(|p| wide(p.ty)) || b.sig.returns.iter().any(|r| wide(r.ty)) {
        return true;
    }
    if b.sig.params.first().is_some_and(|p| p.purpose == ArgPurpose::StructReturn)
        && b.deref_args.iter().any(|&(idx, n)| idx == 0 && vector_bytes(n))
        && b.sig.params[1..].iter().all(|p| p.ty.is_int() || p.ty.is_float())
    {
        return true;
    }
    if b.sig.returns.is_empty()
        && b.sig
            .params
            .iter()
            .enumerate()
            .any(|(idx, p)| p.purpose == ArgPurpose::ByRef && b.deref_args.iter().any(|&(i, n)| i == idx as u32 && vector_bytes(n)))
        && b.layout_insts().all(|(_, i)| {
            matches!(
                *b.inst(i),
                InstData::Load { .. }
                    | InstData::Store { .. }
                    | InstData::MemOp { kind: MemOpKind::Copy | MemOpKind::Move, .. }
                    | InstData::Unary { op: UnaryOp::NonNull, .. }
                    | InstData::Iconst { .. }
                    | InstData::Jump { .. }
                    | InstData::Return { .. }
            )
        })
    {
        return true;
    }
    b.layout_insts().any(|(_, i)| {
        if b.inst_results(i).any(|v| wide(b.value_type(v))) {
            return true;
        }
        match *b.inst(i) {
            InstData::Load { ty, .. } => wide(ty),
            InstData::Store { value, .. } => wide(b.value_type(value)),
            InstData::MemOp { kind: MemOpKind::Copy | MemOpKind::Move, args: [_, _, len] } => {
                crate::util::iconst_of(b, len).is_some_and(|(_, k)| k == 32 || k == 64)
            }
            InstData::Call { callee, .. } => crate::util::is_backend_intrinsic(decls.func(callee)),
            _ => false,
        }
    }) || makes_lane_vector(b)
}

/// Whether lane arithmetic, compares or shuffles in `b` make a vector that
/// leaves them: returned, stored, or passed to a call or another block.
/// That is SIMD work on a `v128` as well (`fearless_simd`'s
/// `dyn_alignr_128` kernel is one shuffle per arm), where a 16-byte load
/// and store is a copy. Lanes only reduced to a scalar (`vbitmask`,
/// `vreduce`, `extractlane`) are not: the frontend compares 33 to 64 bytes
/// so (`raw_eq` of a `[u8; 32]`), in code of any kind. Nor are splats and
/// lane inserts, what a copy can fold to.
fn makes_lane_vector(b: &Function) -> bool {
    let lanes = |d: &InstData| {
        matches!(
            d,
            InstData::VUnary { .. }
                | InstData::VBinary { .. }
                | InstData::VFma { .. }
                | InstData::VIcmp { .. }
                | InstData::VFcmp { .. }
                | InstData::VSelect { .. }
                | InstData::Shuffle { .. }
        )
    };
    b.layout_insts().any(|(_, i)| {
        let d = b.inst(i);
        if lanes(d) || matches!(d, InstData::VBitmask { .. } | InstData::VReduce { .. } | InstData::ExtractLane { .. }) {
            return false;
        }
        let mut takes = false;
        b.for_each_arg(i, |v| takes |= b.value_inst_data(b.resolve(v)).is_some_and(lanes));
        takes
    })
}

/// Whether `body` retains any direct call to an inline-eligible callee in
/// `callees` that is blocked by `target_features_compatible` (or transitively
/// retains one).
fn body_has_feature_blocked_calls(
    body: &Function,
    fid: FuncId,
    decls: &ModuleDecls,
    callees: &Callees<'_, '_>,
) -> bool {
    let fid_decl = decls.func(fid);
    body.layout_insts().any(|(_, i)| {
        if let InstData::Call { callee, .. } = *body.inst(i)
            && let Some(cd) = callees.get(callee)
        {
            let gd = decls.func(callee);
            inline_body_eligible(gd, cd.body)
                && (!target_features_compatible(fid_decl, body, gd, cd.body, decls)
                    || cd.has_feature_blocked_calls)
        } else {
            false
        }
    })
}

/// A generic helper can only inline its SIMD calls after it moves into
/// a caller with the required features. A wider caller may still lack
/// features needed by a different nested call.
fn unlocks_simd_leaves(
    helper_decl: &FuncDecl,
    helper: &Done<'_>,
    caller: &Function,
    decls: &ModuleDecls,
    callees: &Callees<'_, '_>,
) -> bool {
    let mut unlocked = false;
    for g in direct_callees(helper.body) {
        let d = decls.func(g);
        if d.cold || d.noreturn || crate::util::is_backend_intrinsic(d) {
            continue;
        }
        let Some(leaf) = callees.get(g) else { return false };
        if !leaf.is_simd_feature_leaf(d) || !inline_body_eligible(d, leaf.body)
            || !target_features_compatible(decls.func(callees.caller), caller, d, leaf.body, decls)
        {
            return false;
        }
        unlocked |= !target_features_compatible(helper_decl, helper.body, d, leaf.body, decls);
    }
    unlocked
}

/// A wide, read-only predicate executes one match arm, not their sum.
/// Keep the ordinary size cost for growth limits; this is only a decision
/// cost for acyclic leaf predicates with a bounded total footprint.
fn predicate_path_cost(f: &Function) -> Option<usize> {
    if f.sig.params.len() != 2
        || !matches!(f.sig.returns.as_slice(), [r] if r.ty == Type::I8)
        || f.layout.len() > 512
        || !f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Switch { table, .. } if f.switches[table.index()].cases.len() >= 4)) {
        return None;
    }
    for (_, i) in f.layout_insts() {
        match f.inst(i) {
            InstData::Load { flags, .. } if !flags.contains(MemFlags::VOLATILE) => {},
            InstData::Jump { .. } | InstData::Brif { .. } | InstData::Switch { .. } | InstData::Return { .. } | InstData::Trap { .. } => {},
            d if d.is_pure() => {},
            _ => return None,
        }
    }
    fn visit(f: &Function, b: Block, state: &mut [u8], memo: &mut [usize]) -> Option<usize> {
        match state[b.index()] { 1 => return None, 2 => return Some(memo[b.index()]), _ => {} }
        state[b.index()] = 1;
        let own: usize = f.block_insts(b).iter().map(|&i| {
            if matches!(f.inst(i), InstData::Switch { .. }) { 6 } else { inst_cost(f, i) }
        }).sum();
        let mut longest = 0;
        for next in f.successors(b) { longest = longest.max(visit(f, next, state, memo)?); }
        let cost = own + longest;
        state[b.index()] = 2;
        memo[b.index()] = cost;
        Some(cost)
    }
    visit(f, f.entry_block()?, &mut vec![0; f.blocks.len()], &mut vec![0; f.blocks.len()])
}

/// Inline only the entry block and the cheap side of its branch; the other
/// side (`slow`, entered only from the entry, with its dominated blocks in
/// `region`) becomes a call of the function itself.
struct Partial {
    slow: Block,
    region: Vec<bool>,
    fast_cost: usize,
    /// The slow side never returns (every path through it ends in a trap):
    /// neither does the call that replaces it.
    diverges: bool,
}

/// A partial plan for `f`: its entry block has no side effects (it runs
/// again in the out-of-line call) and ends in a branch one side of which
/// dominates most of the function (`<char as Pattern>::is_contained_in`:
/// `if c < 128 { memchr } else { two-way search }`).
fn partial_plan(f: &Function, cost: usize, decls: &ModuleDecls, unrolled: &[(Block, usize)]) -> Option<Partial> {
    let entry = f.entry_block()?;
    let insts = f.block_insts(entry);
    let (&term, body) = insts.split_last()?;
    if !body.iter().all(|&i| f.inst(i).is_pure() || matches!(f.inst(i), InstData::Load { flags, .. } if !flags.contains(MemFlags::VOLATILE))) {
        return None;
    }
    let InstData::Brif { then_dest, else_dest, .. } = *f.inst(term) else { return None };
    if then_dest.block == else_dest.block {
        return None;
    }
    let ana = crate::util::analyses_dom(f);
    let (cfg, dt) = (&ana.cfg, ana.dt());
    let per_call = unwind_call_cost();
    let mut best: Option<Partial> = None;
    for s in [then_dest.block, else_dest.block] {
        if s == entry || cfg.preds(s) != [entry] {
            continue;
        }
        let mut region = vec![false; f.blocks.len()];
        let mut stack = vec![s];
        let mut rcost = 0usize;
        while let Some(x) = stack.pop() {
            region[x.index()] = true;
            for &i in f.block_insts(x) {
                rcost += match f.inst(i) {
                    InstData::Iconst { .. } | InstData::Fconst { .. } | InstData::Jump { .. } | InstData::Return { .. } => 0,
                    InstData::Call { args, .. } => 2 + f.list(*args).len() / 2,
                    _ => 1,
                };
            }
            if per_call != 0 {
                rcost += per_call * unwind_calls(f, x, decls);
            }
            stack.extend(dt.children[x.index()].iter().copied());
        }
        rcost += unrolled_cost(unrolled, |h| region[h.index()]);
        let fast = cost.saturating_sub(rcost) + 4 + f.block_params(entry).len() / 2;
        if rcost >= 3 * fast && best.as_ref().is_none_or(|b| fast < b.fast_cost) {
            best = Some(Partial { slow: s, region, fast_cost: fast, diverges: false });
        }
    }
    best
}

/// Largest body considered for cross-crate cold-tail inlining.
const COLD_TAIL_MAX: usize = 40;
/// Larger local bodies can share cold tails when several copies would
/// otherwise be made.
const SHARED_COLD_TAIL_COST: std::ops::RangeInclusive<usize> = 16..=160;

/// A partial plan for a small `f` whose entry block (no side effects)
/// branches either to its one live successor or to cold code that only it
/// reaches: a check and its panic (`fn unwrap_leaf(self) -> LeafIndex {
/// match self { Leaf(i) => i, _ => panic!(..) } }`). The message and its
/// formatting are most of the body; the caller takes the check and what
/// follows it, and calls the function itself on the cold sides (`slow` is
/// one of them, `region` all of them). [`partial_plan`] asks for a slow
/// side three times the fast one, which such a body is too small for.
/// `fast_cost` is what the caller grows by: the call it had moves to the
/// cold side.
fn cold_tail_plan(f: &Function, cost: usize, decls: &ModuleDecls, unrolled: &[(Block, usize)]) -> Option<Partial> {
    let entry = f.entry_block()?;
    let insts = f.block_insts(entry);
    let (&term, body) = insts.split_last()?;
    if !matches!(f.inst(term), InstData::Brif { .. } | InstData::Switch { .. }) {
        return None;
    }
    if !body.iter().all(|&i| f.inst(i).is_pure() || matches!(f.inst(i), InstData::Load { flags, .. } if !flags.contains(MemFlags::VOLATILE))) {
        return None;
    }
    let ana = crate::util::analyses_dom(f);
    let (cfg, dt) = (&ana.cfg, ana.dt());
    let mut targets = f.successors(entry);
    targets.sort_unstable();
    targets.dedup();
    let mut region = vec![false; f.blocks.len()];
    let mut slow = None;
    let mut rcost = 0usize;
    let mut live = 0usize;
    let mut diverges = true;
    for &s in targets.iter() {
        // A cold side: entered from the entry only, without arguments,
        // every path through it ends in a panic or a trap.
        let mut cold = s != entry && cfg.preds(s) == [entry] && f.block_params(s).is_empty();
        let mut blocks: SmallVec<[Block; 4]> = SmallVec::new();
        let mut stack: SmallVec<[Block; 4]> = SmallVec::new();
        let mut traps = true;
        stack.push(s);
        while let (true, Some(x)) = (cold, stack.pop()) {
            let succs = f.successors(x);
            cold = if succs.is_empty() { is_cold_block(f, x, decls) } else { succs.iter().all(|&t| dt.dominates(s, t)) };
            traps &= !succs.is_empty() || matches!(f.terminator(x).map(|t| f.inst(t)), Some(InstData::Trap { .. }));
            blocks.push(x);
            stack.extend(dt.children[x.index()].iter().copied());
        }
        if !cold {
            live += 1;
            continue;
        }
        diverges &= traps;
        for &x in &blocks {
            region[x.index()] = true;
            rcost += f.block_insts(x).iter().map(|&i| inst_cost_with_decls(f, decls, i)).sum::<usize>();
        }
        slow.get_or_insert(s);
    }
    rcost += unrolled_cost(unrolled, |h| region[h.index()]);
    let call = 2 + f.block_params(entry).len() / 2;
    match slow {
        Some(slow) if live == 1 && rcost > call => Some(Partial { slow, region, fast_cost: cost.saturating_sub(rcost), diverges }),
        _ => None,
    }
}

/// The instructions of a replayable guard: no write, atomic operation,
/// volatile access or call, and a two-way branch. The out-of-line call runs
/// them again, so only side-effect-free work may stay in the caller.
fn replayable_guard(f: &Function, b: Block) -> Option<(Block, Block)> {
    let (&term, body) = f.block_insts(b).split_last()?;
    if !body.iter().all(|&i| match f.inst(i) {
        InstData::Load { flags, .. } => !flags.contains(MemFlags::VOLATILE),
        InstData::StackAddr { .. } | InstData::VariadicStart => false,
        d => d.is_pure(),
    }) {
        return None;
    }
    let InstData::Brif { then_dest, else_dest, .. } = *f.inst(term) else { return None; };
    (then_dest.block != else_dest.block).then_some((then_dest.block, else_dest.block))
}

/// A partial plan for a widely shared loop helper whose entry and second
/// guard can be replayed: entry branches to a guard entered only from entry,
/// and one side of that guard (`slow`) dominates a large part of the body.
/// The caller keeps entry, the guard, the first guard's other arm and the
/// second guard's other arm; `slow` stays an out-of-line call of the
/// function itself. There is exactly one cut, from the guard to `slow`.
///
/// The removed region is exactly what `slow` dominates, so no value defined
/// there is used outside it (SSA dominance). Both guards are side-effect-free
/// and the guard is entered only from entry, so replaying them in the new
/// frame takes the same branch. Every block must be reachable, which keeps
/// the region and the clone's block-parameter mapping total. The loop that
/// makes the copy expensive must be inside the removed region, not on the
/// kept fast side.
fn guard_split_plan(f: &Function, cost: usize, decls: &ModuleDecls, unrolled: &[(Block, usize)]) -> Option<Partial> {
    let entry = f.entry_block()?;
    // A leading `sret` pointer is forwarded unchanged to the out-of-line
    // call (and no kept prefix writes through it: both guards are
    // replayable). By-value/by-ref and other hidden arguments are not.
    if f.sig.variadic_from.is_some()
        || f.sig.params.iter().enumerate().any(|(k, p)| match p.purpose {
            ArgPurpose::Normal => false,
            ArgPurpose::StructReturn => k != 0,
            _ => true,
        })
        // Indirect calls (cold ones too) and unwind edges are outside this
        // rule: the synthetic call must stay a plain, re-inlinable call.
        || f.has_invoke()
        || f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::CallIndirect { .. }))
    {
        return None;
    }
    let (ea, eb) = replayable_guard(f, entry)?;
    // Cheap shape check before building the CFG/dominator analyses.
    if ![ea, eb].into_iter().any(|g| g != entry && replayable_guard(f, g).is_some()) {
        return None;
    }
    let ana = crate::util::analyses_dom(f);
    let (cfg, dt) = (&ana.cfg, ana.dt());
    if !cfg.preds(entry).is_empty() || !f.layout.iter().all(|&b| dt.is_reachable(b)) {
        return None;
    }
    let per_call = unwind_call_cost();
    let mut best: Option<Partial> = None;
    for g in [ea, eb] {
        if g == entry || cfg.preds(g) != [entry] {
            continue;
        }
        let keep_entry = if g == ea { eb } else { ea };
        let Some((sa, sb)) = replayable_guard(f, g) else { continue };
        for slow in [sa, sb] {
            if slow == entry || slow == g || cfg.preds(slow) != [g] {
                continue;
            }
            let keep_guard = if slow == sa { sb } else { sa };
            let mut region = vec![false; f.blocks.len()];
            let mut rcost = 0usize;
            for &b in &f.layout {
                if !dt.dominates(slow, b) {
                    continue;
                }
                region[b.index()] = true;
                for &i in f.block_insts(b) {
                    rcost += inst_cost_with_decls(f, decls, i);
                }
                if per_call != 0 {
                    rcost += per_call * unwind_calls(f, b, decls);
                }
            }
            rcost += unrolled_cost(unrolled, |h| region[h.index()]);
            // Both arms of the first guard that are not the second guard
            // stay inline.
            if !region[slow.index()]
                || region[entry.index()]
                || region[g.index()]
                || region[keep_entry.index()]
                || region[keep_guard.index()]
            {
                continue;
            }
            // A natural backedge must be removed with the region; a loop on
            // the kept side would be the code this rule means to keep.
            let mut region_loop = false;
            let mut fast_loop = false;
            for &h in &f.layout {
                for &p in cfg.preds(h) {
                    if !dt.dominates(h, p) {
                        continue;
                    }
                    if region[h.index()] && region[p.index()] {
                        region_loop = true;
                    } else if !region[h.index()] && !region[p.index()] {
                        fast_loop = true;
                    }
                }
            }
            if !region_loop || fast_loop {
                continue;
            }
            // `slow` is the sole entry to the dominated region and the guard's
            // targets are distinct, so no kept block can reach it.
            debug_assert!(f.layout.iter().all(|&b| {
                region[b.index()] || f.successors(b).into_iter().all(|t| !region[t.index()] || (b == g && t == slow))
            }));
            // The fast side needs its own exit: the clone must be able to
            // reach `cont` without the removed region.
            if !f.layout.iter().any(|&b| {
                !region[b.index()] && matches!(f.terminator(b).map(|t| f.inst(t)), Some(InstData::Return { .. }))
            }) {
                continue;
            }
            let fast = cost.saturating_sub(rcost) + 4 + f.block_params(entry).len() / 2;
            if fast.saturating_mul(2) < cost && best.as_ref().is_none_or(|p| fast < p.fast_cost) {
                best = Some(Partial { slow, region, fast_cost: fast, diverges: false });
            }
        }
    }
    best
}

/// The out-of-line call replays the guard in a new frame.
fn replayable_cold_tail<'a>(callee: &'a Done<'_>) -> Option<&'a Partial> {
    let plan = callee.cold_tail.as_ref()?;
    let f = callee.body;
    let (_, guard) = f.block_insts(f.entry_block()?).split_last()?;
    if f.sig.params.iter().any(|p| p.purpose != ArgPurpose::Normal)
        || !guard.iter().all(|&i| f.inst(i).is_pure() && !matches!(f.inst(i), InstData::StackAddr { .. } | InstData::VariadicStart))
    {
        return None;
    }
    Some(plan)
}

/// Use the original function as a slow path when the fast path is already
/// worth inlining and there is enough cold work to pay for keeping a body.
fn shared_cold_tail_cost(callee: &Done<'_>, sites: u32) -> Option<usize> {
    let plan = replayable_cold_tail(callee).filter(|p| p.diverges)?;
    let copied = plan.fast_cost + 4 + callee.body.sig.params.len();
    (callee.cost >= 2 * copied
        && (callee.cost - copied) * sites as usize > callee.cost + 8).then_some(copied)
}

// A call through a non-prototype can have the exact promoted signature
// of a later local definition, plus a variadic calling convention marker.
// Only remove that marker by inlining the body. Devirtualizing an unselected
// call would lose the vector register count on SysV AMD64.
fn inline_target(f: &Function, i: Inst, decls: &ModuleDecls) -> Option<(FuncId, ValueList)> {
    match *f.inst(i) {
        InstData::Call { callee, args } => Some((callee, args)),
        InstData::CallIndirect { sig, callee, args } => {
            let site = &f.sigs[sig.index()];
            let fixed = site.variadic_from?;
            let sret = site
                .params
                .first()
                .is_some_and(|p| p.purpose == ArgPurpose::StructReturn);
            if fixed != u16::from(sret) {
                return None;
            }
            let &InstData::SymbolAddr {
                sym: Symbol::Func(g),
                offset: 0,
            } = f.value_inst_data(callee)?
            else {
                return None;
            };
            let d = decls.funcs.get(g.index())?;
            (d.linkage == Linkage::Local
                && d.sig.variadic_from.is_none()
                && d.sig.call_conv == site.call_conv
                && d.sig.params == site.params
                && d.sig.returns == site.returns)
                .then_some((g, args))
        }
        _ => None,
    }
}

fn direct_callees(f: &Function) -> impl Iterator<Item = FuncId> + '_ {
    f.layout_insts().filter_map(move |(_, i)| match f.inst(i) {
        InstData::Call { callee, .. } => Some(*callee),
        _ => None,
    })
}

/// Breaks recursive cycles so that small helpers inside them can still be
/// inlined (e.g. `check -> Option::map_or -> closure -> check`).
///
/// In every SCC with more than one function, the *heads* are the members
/// that can be entered from outside the cycle: called from another SCC,
/// non-`Local`, or address-taken. Calls to heads from inside their SCC are
/// recursion and are never inlined; dropping those edges and recomputing
/// SCCs lets the other members be inlined into each other and into the heads
/// (bottom-up, as for acyclic code). Returns `(scc ids, heads, call graph
/// without the dropped edges)`.
///
/// `single`: local functions with one call site, in another function,
/// and no other reference. Such a function is inlined at that site and
/// disappears, so up to `SINGLE` instructions it is not cut for its size:
/// every cycle through it goes through its caller, and is broken there.
/// (Larger ones are few, and their bodies would go through the early
/// phase a second time in the caller: on syn, 15 functions more for 1.2%
/// of the optimizer's time.)
fn break_cycles(
    nf: usize,
    succ: Vec<Vec<FuncId>>,
    sizes: &[usize],
    single: &[bool],
    always: &[bool],
) -> (Vec<u32>, BitSet, Vec<Vec<FuncId>>) {
    let mut head = BitSet::new(nf);
    let mut cur = succ;
    // Members of a cycle larger than SMALL are cut (calls to them from
    // inside the cycle are never inlined); cycles left among small members
    // are cut at their largest one, until the graph is acyclic. The small
    // members of a recursive family (`drop_glue<TokenTree>` inside
    // `TokenStream::drop`) stay inlinable; inlining the big ones into each
    // other costs compile time for little.
    const SMALL: usize = 40;
    const SINGLE: usize = 250;
    {
        let scc = sccs(nf, &cur);
        let mut count = vec![0u32; nf];
        for &c in &scc {
            count[c as usize] += 1;
        }
        // Never cut an `#[inline(always)]` member: its callers still need
        // its body. Cutting another member of its cycle keeps the remaining
        // graph acyclic without blocking the requested inlining.
        let big: Vec<bool> = (0..nf)
            .map(|f| count[scc[f] as usize] > 1 && sizes[f] > SMALL && !(single[f] && sizes[f] <= SINGLE) && !always[f])
            .collect();
        for (f, &is_big) in big.iter().enumerate() {
            if is_big {
                head.insert(f);
            }
        }
        for f in 0..nf {
            cur[f].retain(|g| !(big[g.index()] && scc[g.index()] == scc[f]));
        }
    }
    for _ in 0..64 {
        let scc = sccs(nf, &cur);
        let mut count = vec![0u32; nf];
        for &c in &scc {
            count[c as usize] += 1;
        }
        if !count.iter().any(|&n| n > 1) {
            return (scc, head, cur);
        }
        let mut pick: Vec<Option<usize>> = vec![None; nf];
        for f in 0..nf {
            let c = scc[f] as usize;
            if count[c] < 2 {
                continue;
            }
            // When a small cycle still needs a cut, prefer a member without
            // the always-inline hint so an always member can stay ordered.
            let better = match pick[c] {
                None => true,
                Some(g) if always[g] != always[f] => !always[f],
                Some(g) => sizes[f] > sizes[g] || (sizes[f] == sizes[g] && f < g),
            };
            if better {
                pick[c] = Some(f);
            }
        }
        for g in pick.into_iter().flatten() {
            head.insert(g);
            let c = scc[g];
            for f in 0..nf {
                if scc[f] == c {
                    cur[f].retain(|x| x.index() != g);
                }
            }
        }
    }
    let scc = sccs(nf, &cur);
    (scc, head, cur)
}

/// Tarjan's SCC algorithm (iterative). Returns the SCC id of each node.
pub(crate) fn sccs(n: usize, succ: &[Vec<FuncId>]) -> Vec<u32> {
    let mut index = vec![u32::MAX; n];
    let mut low = vec![0u32; n];
    let mut on_stack = vec![false; n];
    let mut stack: Vec<usize> = Vec::new();
    let mut comp = vec![u32::MAX; n];
    let mut next_index = 0u32;
    let mut next_comp = 0u32;
    let mut call: Vec<(usize, usize)> = Vec::new();
    for root in 0..n {
        if index[root] != u32::MAX {
            continue;
        }
        call.push((root, 0));
        while let Some(&mut (v, ref mut ei)) = call.last_mut() {
            if *ei == 0 && index[v] == u32::MAX {
                index[v] = next_index;
                low[v] = next_index;
                next_index += 1;
                stack.push(v);
                on_stack[v] = true;
            }
            if *ei < succ[v].len() {
                let w = succ[v][*ei].index();
                *ei += 1;
                if index[w] == u32::MAX {
                    call.push((w, 0));
                } else if on_stack[w] {
                    low[v] = low[v].min(index[w]);
                }
                continue;
            }
            // Done with v.
            call.pop();
            if let Some(&(p, _)) = call.last() {
                low[p] = low[p].min(low[v]);
            }
            if low[v] == index[v] {
                loop {
                    let w = stack.pop().unwrap();
                    on_stack[w] = false;
                    comp[w] = next_comp;
                    if w == v {
                        break;
                    }
                }
                next_comp += 1;
            }
        }
    }
    comp
}

/// How freely bodies that other callers share are copied.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum InlinePolicy {
    #[default]
    Default,
    /// At O3 outside loops, a copy of a body that stays in the module for
    /// other callers is limited by what survives of it once the caller has
    /// specialized it (`SHARED_THRESHOLD`); above that the call takes the
    /// body's fast side ([`partial_plan`]) or stays. For one of several
    /// modules of a crate: most of what it inlines is compiled again by the
    /// others. Nothing in a whole program, or with `FORGE_INLINE_THRESHOLD`.
    ShareCallees,
    /// Let the O3 inliner specialize shared helpers before writing library
    /// bodies and again when linking the whole program. Unwinding code uses
    /// a common budget so cleanup paths do not inflate both stages.
    /// The caller can still set an explicit cost with `FORGE_INLINE_THRESHOLD`.
    WholeProgramSpeed,
    /// `-Copt-level=s`: the O2 pipeline with a lower threshold for callees
    /// shared by more than [`SIZE_FEW_SITES`] call sites
    /// ([`SIZE_THRESHOLD`]), none of the larger copies taken for a result
    /// the caller drops at once, and no frameless fast paths (`fastpath`).
    Size,
    /// `-Copt-level=z`: as [`InlinePolicy::Size`] with
    /// [`MIN_SIZE_THRESHOLD`], and no bonus for calls in loops.
    MinSize,
    /// Keep the O3 speed pipeline while using the O2 base cost for
    /// inlining, including in whole programs with many shared callees.
    SmallCallees,
    /// As [`InlinePolicy::SmallCallees`], and outside loops a callee that
    /// makes calls itself is copied to more than [`FEW_COPIES_SITES`] call
    /// sites only when it costs about as much as the call
    /// ([`FEW_COPIES_THRESHOLD`]). For a frontend that has already inlined
    /// what pays: Swift's gives each type its own copy of the accessors and
    /// lookups that its generic code calls.
    FewCopies,
}

impl InlinePolicy {
    /// 0 for speed, 1 for `Size`, 2 for `MinSize`.
    pub fn size_level(self) -> u8 {
        match self {
            InlinePolicy::Default | InlinePolicy::ShareCallees | InlinePolicy::WholeProgramSpeed
            | InlinePolicy::SmallCallees | InlinePolicy::FewCopies => 0,
            InlinePolicy::Size => 1,
            InlinePolicy::MinSize => 2,
        }
    }
}

pub fn optimize_module_with_inlining(m: &mut Module, level: OptLevel) {
    optimize_module_hooked(m, level, None)
}

/// [`optimize_module_with_inlining`]; `after_inline` is given the module
/// between the two phases: every body inlined into, through the early
/// pipeline and marked [`Function::pre_opt`], the unreferenced local
/// functions removed. That is what a library writes for the whole-program
/// mode: the executable's optimizer does not redo that work.
pub fn optimize_module_hooked(m: &mut Module, level: OptLevel, after_inline: Option<&mut dyn FnMut(&Module)>) {
    optimize_module_staged(m, level, after_inline, false, InlinePolicy::Default)
}

/// Bound the two pipeline stages by both body count and instruction count.
/// The call graph scan and code generation share the same worker pool, so a
/// small module can use a few workers without starting a full pool for it.
fn pipeline_threads(bodies: usize, insts: usize) -> usize {
    forge_ir::threads::limit().min(bodies / 4 + 1).min(insts / 600 + 1)
}

struct CallContext {
    family: Vec<u32>,
    family_size: Vec<u32>,
    rec_called: BitSet,
    loop_called: BitSet,
}

fn call_context(m: &Module, level: OptLevel, succ: &[Vec<FuncId>], sizes: &[usize], unreferenced: &BitSet) -> CallContext {
    let decls = &m.decls;
    let nf = decls.funcs.len();
    let family = sccs(nf, succ);
    let mut family_size = vec![0u32; nf];
    for &c in &family {
        family_size[c as usize] += 1;
    }
    const WRAPPER_PROP_MAX: usize = 64;
    let propagate_wrappers = |set: &mut BitSet| {
        for _ in 0..16 {
            let mut added: SmallVec<[usize; 16]> = SmallVec::new();
            for f in set.iter() {
                if sizes[f] <= WRAPPER_PROP_MAX {
                    for &g in &succ[f] {
                        let gi = g.index();
                        let gd = &decls.funcs[gi];
                        if !set.contains(gi) && !gd.cold && !gd.noreturn && !gd.drop_glue {
                            added.push(gi);
                        }
                    }
                }
            }
            if added.is_empty() {
                break;
            }
            for g in added {
                set.insert(g);
            }
        }
    };
    // What a recursive function calls runs as often as the recursion turns.
    let mut rec_called = BitSet::new(nf);
    for f in 0..nf {
        if family_size[family[f] as usize] > 1 || succ[f].contains(&FuncId::new(f)) {
            for &g in &succ[f] {
                rec_called.insert(g.index());
            }
        }
    }
    if level >= OptLevel::O3 {
        propagate_wrappers(&mut rec_called);
    }
    // Functions called from inside a loop, propagated through small
    // forwarding wrappers (e.g. trait adapters called in a loop).
    let mut loop_called = BitSet::new(nf);
    if level >= OptLevel::O3 {
        // Only functions that call at least one defined callee and can contain
        // a loop can contribute to `loop_called` (queried only on defined funcs).
        let may_loop = forge_ir::threads::par_map(nf, 64, |f| {
            !unreferenced.contains(f)
                && !succ[f].is_empty()
                && m.bodies[f].as_deref().is_some_and(crate::util::may_have_loops)
        });
        let loop_cands: Vec<usize> = (0..nf).filter(|&f| may_loop[f]).collect();
        let lc_threads = forge_ir::threads::limit().min(loop_cands.len() / 16 + 1);
        if lc_threads <= 1 {
            for f in loop_cands {
                let body = m.bodies[f].as_ref().unwrap();
                let ana = crate::util::analyses_loops(body);
                let li = ana.li();
                if li.loops.is_empty() {
                    continue;
                }
                for &b in &body.layout {
                    if li.loop_depth(b) == 0 {
                        continue;
                    }
                    for &i in body.block_insts(b) {
                        if let InstData::Call { callee, .. } = *body.inst(i) {
                            loop_called.insert(callee.index());
                        }
                    }
                }
            }
        } else {
            let nc = loop_cands.len();
            let slots: Vec<Mutex<SmallVec<[usize; 8]>>> = (0..nc).map(|_| Mutex::new(SmallVec::new())).collect();
            let next = std::sync::atomic::AtomicUsize::new(0);
            let bodies_ref = &m.bodies;
            forge_ir::threads::run(lc_threads, || {
                loop {
                    let k = next.fetch_add(1, Ordering::Relaxed);
                    if k >= nc {
                        break;
                    }
                    let body = bodies_ref[loop_cands[k]].as_ref().unwrap();
                    let ana = crate::util::analyses_loops(body);
                    let li = ana.li();
                    if li.loops.is_empty() {
                        continue;
                    }
                    let mut hit: SmallVec<[usize; 8]> = SmallVec::new();
                    for &b in &body.layout {
                        if li.loop_depth(b) == 0 {
                            continue;
                        }
                        for &i in body.block_insts(b) {
                            if let InstData::Call { callee, .. } = *body.inst(i) {
                                hit.push(callee.index());
                            }
                        }
                    }
                    if !hit.is_empty() {
                        *slots[k].lock().unwrap() = hit;
                    }
                }
            });
            for s in slots {
                for g in s.into_inner().unwrap() {
                    loop_called.insert(g);
                }
            }
        }
        propagate_wrappers(&mut loop_called);
    }
    CallContext { family, family_size, rec_called, loop_called }
}

/// [`optimize_module_hooked`] under `policy`; with `stop_after_hook`, returns once
/// `after_inline` has seen the module: the late pipeline is left to
/// whoever compiles the module the hook wrote (its bodies stay marked
/// [`Function::pre_opt`]).
pub fn optimize_module_staged(m: &mut Module, level: OptLevel, after_inline: Option<&mut dyn FnMut(&Module)>, stop_after_hook: bool, policy: InlinePolicy) {
    let nf = m.decls.funcs.len();
    m.bodies.resize_with(nf, || None);
    // A public entry: bodies from outside get owned lists and tables before
    // any pipeline (which refuses shared ones in debug builds) sees them.
    crate::own_module_input(m);
    optimize_module_staged_owned(m, level, after_inline, stop_after_hook, policy, false);
}

pub(crate) fn optimize_module_staged_owned(
    m: &mut Module,
    level: OptLevel,
    mut after_inline: Option<&mut dyn FnMut(&Module)>,
    stop_after_hook: bool,
    policy: InlinePolicy,
    pgo_gen: bool,
) {
    let nf = m.decls.funcs.len();
    m.bodies.resize_with(nf, || None);
    if m.defined_funcs().any(|(_, f)| f.has_returns_twice) {
        // Keep calls in the frame that owns the saved environment. A
        // callee inlined into it could introduce a second lifetime for
        // the same local, and inlining it into a caller moves the frame.
        for late in [false, true] {
            for f in m.bodies.iter_mut().flatten() {
                if f.has_returns_twice || level == OptLevel::O0 || (!late && f.pre_opt) {
                    continue;
                }
                let level = crate::capped(level, f);
                let (early, last) = crate::pipeline_indices_sized(level, policy.size_level());
                let cx = crate::PassCtx { decls: &m.decls, level, attrs: None };
                crate::run_pass_indices(if late { last } else { early }.iter().copied(), f, &cx);
                f.pre_opt = true;
            }
            if !late {
                // As in the inlining pipeline, drop unreachable locals before
                // the hook. Their calls may reference undefined externs.
                if level != OptLevel::O0 {
                    remove_dead_functions(m);
                }
                if let Some(hook) = after_inline.as_deref_mut() {
                    hook(m);
                }
                if stop_after_hook {
                    return;
                }
            }
        }
        return;
    }
    // In a whole program, most of what the libraries define for other
    // programs is not reached. It goes before the call graph is built: a
    // function whose other callers are all unreached has one call site,
    // moves into its caller and disappears (realworld's merged module:
    // `__text` -0.2%), and what only unreached code calls from outside a
    // recursive family, or takes the address of, is not held back by it.
    // (The module is then the one its reader would have made by leaving
    // those bodies out.)
    let keep_dead = std::env::var_os("FORGE_OPT_DEAD_FUNCTIONS").is_some();
    if m.decls.whole_program && !keep_dead {
        remove_dead_functions(m);
    }
    // Merge identical local helpers before counting call sites. Otherwise a
    // large match can inline a separate single-use copy into every arm before
    // the pre-late merge gets a chance to share the body.
    let few_limit = level >= OptLevel::O3 && crate::options().few_sites_limit;
    if !pgo_gen && level >= OptLevel::O2 && std::env::var_os("FORGE_NO_ICF").is_none() {
        crate::merge_funcs::merge_dispatch_helpers(m, few_sites(few_limit) as usize);
    }
    // Indirect calls of known functions become direct calls before the
    // call graph is built, so that they are edges of it: the scheduler then
    // finishes the callee first. (Done per function at its turn, such a
    // call was inlined or not depending on which thread was faster.)
    // The call graph, built in the same walk over the bodies (one walk:
    // this part runs on one thread).
    let mut succ: Vec<Vec<FuncId>> = vec![Vec::new(); nf];
    let mut call_sites = vec![0u32; nf];
    let mut addr_taken = BitSet::new(nf);
    // The callees of each `#[inline(always)]` body, a call instruction each
    // (see `spread_always_inline_sites`).
    let mut always_calls: Vec<(usize, Vec<FuncId>)> = Vec::new();
    {
        let defined_count = m.bodies.iter().filter(|b| b.is_some()).count();
        let scan_threads = forge_ir::threads::limit().min(defined_count / 32 + 1);
        let decls = &m.decls;
        if scan_threads <= 1 {
            for id in 0..nf {
                match m.bodies[id].as_mut() {
                    Some(f) => devirtualize(f, decls),
                    None => continue,
                }
                let f = m.bodies[id].as_ref().unwrap();
                let always = decls.funcs[id].inline == InlineHint::Always;
                let mut f_calls: Vec<FuncId> = Vec::new();
                for (_, i) in f.layout_insts() {
                    if let Some((callee, _)) = inline_target(f, i, decls) {
                        call_sites[callee.index()] += 1;
                        if always {
                            f_calls.push(callee);
                        }
                        if m.bodies[callee.index()].is_some() && !succ[id].contains(&callee) {
                            succ[id].push(callee);
                        }
                    } else if let InstData::SymbolAddr {
                        sym: Symbol::Func(g),
                        ..
                    } = f.inst(i)
                    {
                        addr_taken.insert(g.index());
                    }
                }
                if !f_calls.is_empty() {
                    always_calls.push((id, f_calls));
                }
            }
        } else {
            let has_body: Vec<bool> = m.bodies.iter().map(Option::is_some).collect();
            let slots: Vec<Mutex<Option<(usize, &mut Function)>>> = m
                .bodies
                .iter_mut()
                .enumerate()
                .filter_map(|(id, b)| b.as_deref_mut().map(|f| Mutex::new(Some((id, f)))))
                .collect();
            let ns = slots.len();
            type ScanResult = (usize, Vec<FuncId>, Vec<FuncId>, Vec<usize>);
            let results: Vec<Mutex<Option<ScanResult>>> =
                (0..ns).map(|_| Mutex::new(None)).collect();
            let next = std::sync::atomic::AtomicUsize::new(0);
            forge_ir::threads::run(scan_threads, || {
                loop {
                    let k = next.fetch_add(1, Ordering::Relaxed);
                    let Some(slot) = slots.get(k) else { break };
                    let (id, f) = slot.lock().unwrap().take().unwrap();
                    devirtualize(f, decls);
                    let mut f_succ: Vec<FuncId> = Vec::new();
                    let mut f_calls: Vec<FuncId> = Vec::new();
                    let mut f_addr: Vec<usize> = Vec::new();
                    for (_, i) in f.layout_insts() {
                        if let Some((callee, _)) = inline_target(f, i, decls) {
                            f_calls.push(callee);
                            if has_body[callee.index()] && !f_succ.contains(&callee) {
                                f_succ.push(callee);
                            }
                        } else if let InstData::SymbolAddr {
                            sym: Symbol::Func(g),
                            ..
                        } = f.inst(i)
                        {
                            f_addr.push(g.index());
                        }
                    }
                    *results[k].lock().unwrap() = Some((id, f_succ, f_calls, f_addr));
                }
            });
            for r in results {
                let (id, f_succ, f_calls, f_addr) = r.into_inner().unwrap().unwrap();
                succ[id] = f_succ;
                for &c in &f_calls {
                    call_sites[c.index()] += 1;
                }
                if !f_calls.is_empty() && decls.funcs[id].inline == InlineHint::Always {
                    always_calls.push((id, f_calls));
                }
                for a in f_addr {
                    addr_taken.insert(a);
                }
            }
        }
    }
    for d in &m.decls.datas {
        for r in &d.relocs {
            if let Symbol::Func(g) = r.target {
                addr_taken.insert(g.index());
            }
        }
    }
    spread_always_inline_sites(&m.decls, &always_calls, &mut call_sites, &addr_taken);
    // The functions nothing reaches any more are not optimized:
    // `remove_dead_functions` drops them after the first phase whatever
    // they have become. `FORGE_OPT_DEAD_FUNCTIONS=1` optimizes them as
    // before; outside a whole program they still count in the call graph
    // (the number of call sites of a callee decides how it is inlined), so
    // the other functions come out the same either way.
    let unreferenced = if keep_dead || m.decls.whole_program {
        BitSet::new(nf)
    } else {
        // The data only they name goes now (the vtables of types the
        // program does not use, whose methods are unreached too); their
        // bodies once the call graph is settled, below.
        let (dead_f, dead_d) = unreached(m);
        // (Their EH tables go first: a catch type only they name is in
        // `dead_d`, and `remove_datas` takes no catch type away.)
        for f in dead_f.iter() {
            if let Some(b) = &mut m.bodies[f] {
                b.eh = None;
            }
        }
        forge_ir::remove_datas(m, &dead_d);
        dead_f
    };
    let decls = &m.decls;
    let sizes: Vec<usize> = forge_ir::threads::par_map(nf, 64, |f| m.bodies[f].as_deref().map_or(0, code_insts));
    let CallContext { family, family_size, rec_called, loop_called } = call_context(m, level, &succ, &sizes, &unreferenced);
    let mut entry_member = BitSet::new(nf);
    for f in 0..nf {
        let in_cycle = family_size[family[f] as usize] > 1;
        if in_cycle && (decls.funcs[f].is_root() || addr_taken.contains(f)) {
            entry_member.insert(f);
        }
        for &g in &succ[f] {
            if family[g.index()] != family[f] && family_size[family[g.index()] as usize] > 1 {
                entry_member.insert(g.index());
            }
        }
    }
    let single: Vec<bool> = (0..nf)
        .map(|g| decls.funcs[g].linkage == Linkage::Local && call_sites[g] == 1 && !addr_taken.contains(g) && !succ[g].contains(&FuncId::new(g)))
        .collect();
    let always: Vec<bool> = (0..nf).map(|i| decls.funcs[i].inline == InlineHint::Always).collect();
    let (scc, head, mut succ) = break_cycles(nf, succ, &sizes, &single, &always);
    // AttrView hides all address-taken functions. Callees can also check
    // the caller's exact dependencies, so it can still inline a known
    // direct call to a function whose address is taken elsewhere.
    let mut unordered = BitSet::new(nf);
    let mut ordered_bodies = BitSet::new(nf);
    {
        let mut count = vec![0u32; nf];
        for &c in &scc {
            count[c as usize] += 1;
        }
        for f in 0..nf {
            let cyclic = head.contains(f) || count[scc[f] as usize] > 1;
            if cyclic || addr_taken.contains(f) {
                unordered.insert(f);
            }
            if !cyclic && m.bodies[f].is_some() && !unreferenced.contains(f) {
                ordered_bodies.insert(f);
            }
        }
    }
    let summaries = crate::fnattr::Summaries::new(decls);
    let no_attrs = std::env::var_os("FORGE_NO_FNATTR").is_some();
    let print_attrs = std::env::var_os("FORGE_PRINT_FNATTR").is_some();
    let whole_speed = policy == InlinePolicy::WholeProgramSpeed && level == OptLevel::O3;
    let threshold = crate::options().inline_threshold.or(match policy {
        InlinePolicy::SmallCallees | InlinePolicy::FewCopies if level == OptLevel::O3 => Some(O2_THRESHOLD),
        // A library without cleanup edges can keep the usual site and
        // footprint budgets. At link time the remaining copies share
        // the O3 loop budget, regardless of the panic strategy.
        InlinePolicy::WholeProgramSpeed if whole_speed && (decls.unwind || decls.whole_program) => Some(O3_FEW_LOOP_THRESHOLD),
        _ => None,
    });
    let few_copies = policy == InlinePolicy::FewCopies && level >= OptLevel::O3 && crate::options().inline_threshold.is_none();
    let share_callees = policy == InlinePolicy::ShareCallees && level >= OptLevel::O3 && !decls.whole_program && threshold.is_none();
    let footprint = level >= OptLevel::O3 && crate::options().inline_footprint && threshold.is_none();
    let benefit = level >= OptLevel::O3 && crate::options().inline_benefit && threshold.is_none();
    let few_gate = few_limit && threshold.is_none();
    let size = if level == OptLevel::O2 { policy.size_level() } else { 0 };
    let (pgo_hot_cutoff, pgo_very_hot_cutoff) = compute_pgo_cutoffs(m);
    let info = ModInfo {
        threshold,
        auto_speed_link: whole_speed && decls.whole_program && decls.x86_64 && crate::options().inline_threshold.is_none(),
        limit_shared: !whole_speed && crate::options().inline_threshold.is_none(),
        family,
        family_size,
        entry_member,
        ordered_bodies,
        call_sites,
        addr_taken,
        rec_called,
        loop_called,
        share_callees,
        footprint,
        benefit,
        few_limit,
        few_gate,
        few_copies,
        size,
        pgo_hot_cutoff,
        pgo_very_hot_cutoff,
    };

    // Dependencies: callees in other SCCs.
    let mut deps = vec![0u32; nf];
    let mut rdeps: Vec<Vec<FuncId>> = vec![Vec::new(); nf];
    for f in 0..nf {
        if unreferenced.contains(f) {
            continue;
        }
        // Keep the exact dependency list for stage 1, including direct
        // calls resolved before the graph was built.
        succ[f].retain(|g| scc[g.index()] != scc[f]);
        succ[f].sort_unstable();
        deps[f] = succ[f].len() as u32;
        for &g in &succ[f] {
            rdeps[g.index()].push(FuncId::new(f));
        }
    }
    let todo: Vec<FuncId> = (0..nf).filter(|&i| m.bodies[i].is_some() && !unreferenced.contains(i)).map(FuncId::new).collect();
    let total_size: usize = m.bodies.iter().flatten().map(|b| b.insts.len()).sum();
    let own_work: Vec<u32> = (0..nf)
        .map(|i| match &m.bodies[i] {
            Some(b) if !unreferenced.contains(i) => {
                if b.pre_opt && deps[i] == 0 {
                    4
                } else {
                    (b.insts.len().max(1)).min(u32::MAX as usize / 2) as u32
                }
            }
            _ => 0,
        })
        .collect();

    free_later((0..nf).filter(|&i| unreferenced.contains(i)).filter_map(|i| m.bodies[i].take()).collect());
    let early_cache = forge_ir::body_cache::FunctionCache::open(m, "early", || ("early-v4", level as u8 | info.size << 4));
    // By default only bodies that are done: inside a recursive cycle a copy of
    // the caller in its helper would keep the late rounds from moving the
    // helper, by then small and final, into the caller.
    let automatic_early = hot_rounds_by_default(m, level, info.size) && std::env::var_os("FORGE_PGO_EARLY_HOT").is_none();
    let early_hot = if level < OptLevel::O2 {
        HotRound::OFF
    } else if automatic_early {
        HotRound { depth: 1, ..HotRound::DEFAULT }
    } else {
        pgo_early_hot()
    };
    let early_snapshot = if automatic_early { Vec::new() } else { hot_snapshot(m, early_hot.limit) };
    // Keep bodies in their module slots. One worker takes the exclusive
    // borrow and publishes a shared borrow to its callers once it is done.
    // Neither table needs space for a Function per declaration (including
    // imports), and there is no move back before the late passes.
    let inputs: Vec<_> = m.bodies.iter_mut().map(|b| Mutex::new(b.as_deref_mut())).collect();
    let done: Vec<OnceLock<Box<Done<'_>>>> = (0..nf).map(|_| OnceLock::new()).collect();

    let module_level = level;
    let refine_large_inlining = module_level == OptLevel::O3;
    // The cheapest body that `surviving_cost` is asked about.
    let specialize_above = if info.share_callees { SHARED_THRESHOLD } else { LARGE_CALLER_SPENT };
    let specialize_above = if info.benefit { specialize_above.min(BENEFIT_COST) } else { specialize_above };
    let process = |fid: FuncId| {
        let body = inputs[fid.index()].lock().unwrap().take().unwrap();
        let level = crate::capped(module_level, body);
        let func_size = crate::effective_size_level(module_level, info.size, level, body);
        let attrs = (!no_attrs).then_some(crate::fnattr::AttrView { table: &summaries, hidden: Some((&unordered, fid)) });
        let cx = PassCtx { decls, level, attrs };
        let t0 = Instant::now();
        let callees = Callees { caller: fid, direct: &succ[fid.index()], info: &info, done: &done };
        let mut out = InlineOut::default();
        let before_inline = inline_into(body, decls, &callees, level, func_size, &mut out);
        let InlineOut { mut late, repeat_capped } = out;
        // Hot sites take what is known when this caller starts, whatever
        // the thread timing: the bodies of its dependencies, done before
        // it, and otherwise those from before the round. A body that calls
        // a function that may or may not be done by then stays out.
        let hot_ran = (automatic_early || !early_snapshot.is_empty()) && crate::pgo::has_hot_pgo(body) && {
            let cone = dependency_cone(fid, &succ);
            let known = |b: &Function| direct_callees(b).all(|h| h == fid || !info.ordered_bodies.contains(h.index()) || cone.contains(h.index()));
            inline_calls_of(body, fid, decls, early_hot.depth, true, false, Some(early_hot.caller_max), Some(info.pgo_hot_cutoff), &|g, _| {
                let b = if g == fid {
                    None
                } else if info.ordered_bodies.contains(g.index()) && cone.contains(g.index()) {
                    done[g.index()].get().filter(|d| hot_body_ok(g, d.body, d.cost, early_hot.limit, decls)).map(|d| d.body)
                } else {
                    early_snapshot.get(g.index()).and_then(Option::as_deref)
                };
                b.filter(|b| known(b))
            })
        };
        let inlined = before_inline.is_some() || hot_ran;
        crate::INLINE_NANOS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        if inlined && crate::options().print_after.as_deref().is_some_and(|p| p == "inline" || p == "all") && crate::options().prints(&body.name) {
            eprintln!("; after inline\n{}", forge_ir::print::function_to_string(body, Some(decls)));
        }
        // If this body still retains feature-blocked SIMD calls (e.g. a
        // featureless `#[inline(always)]` helper calling `_mm256_*`), defer
        // wide-slot (`>= 32` bytes) SROA/CSE so 32-byte `__m256*` values are
        // not prematurely split into scalar `i64` loop phis before a
        // feature-unlocking caller inlines the helper.
        let pre_blocked = level >= OptLevel::O1 && body_has_feature_blocked_calls(body, fid, decls, &callees);
        // A `pre_opt` body may have come from an O1 producer, whose early
        // pipeline does not run compact.
        let early_clean = if inlined || !body.pre_opt {
            // An indirect call may become a direct one in there (the
            // closure behind a `&mut dyn FnMut` of a callee inlined above).
            let watch = level >= OptLevel::O1 && body.layout_insts().any(|(_, i)| matches!(body.inst(i), InstData::CallIndirect { .. }));
            let before: SmallVec<[FuncId; 8]> = if watch { direct_callees(body).collect() } else { SmallVec::new() };
            let _defer_guard = crate::util::DeferWideSlotsGuard::enter(pre_blocked);
            let cache_ref = if pre_blocked { None } else { early_cache.as_ref() };
            let clean = run_early(body, fid, &cx, func_size, cache_ref);
            drop(_defer_guard);
            if watch {
                for g in direct_callees(body) {
                    if g != fid && info.addr_taken.contains(g.index()) && !before.contains(&g) && !late.contains(&g) {
                        late.push(g);
                    }
                }
            }
            if pre_blocked { 0 } else { clean }
        } else if pre_blocked {
            0
        } else {
            crate::imported_clean_mask(level, decls.unwind && body.has_invoke())
        };
        // Consumers of an inlined comparator no longer have its reference
        // bounds. Flatten the two return arms while those facts still hold.
        let early_clean = if level == OptLevel::O3 && func_size == 0 && crate::ifconv::early_comparator(body, &cx) {
            0
        } else {
            early_clean
        };
        if !decls.func(fid).linkage.may_be_derefined() {
            let t0 = crate::options().time.then(Instant::now);
            let sum = attrs.and_then(|a| crate::fnattr::summarize(body, fid, decls, &|g| a.get(g)));
            if let Some(t0) = t0 {
                crate::FNATTR_NANOS[0].fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            if decls.unwind && attrs.is_some_and(|a| crate::fnattr::body_nounwind(body, fid, decls, &|g| a.nounwind(g))) {
                summaries.set_nounwind(fid);
            }
            if let Some(s) = sum {
                summaries.set(fid, s);
                if print_attrs {
                    eprintln!("fnattr {} no_write={} nocapture={:b} readonly={:b} null_tested={:b} hidden={}", body.name, s.no_write, s.nocapture, s.readonly, s.null_tested, unordered.contains(fid.index()));
                }
            }
        }
        // Each site of a shared callee pays its unrolled copies; few-site limits were tuned on rolled bodies.
        let eff_sites = info.effective_sites(fid, decls.func(fid));
        let shared = info.call_sites[fid.index()] > few_sites(info.few_limit);
        let unrolled = if shared && crate::pipeline_late(level).contains(&"unroll") {
            crate::unroll::copies_cost(body, decls, level, &crate::unroll::limits(level), inst_cost)
        } else {
            SmallVec::new()
        };
        let cost = callee_cost(body, decls, unwind_call_cost(), &unrolled);
        let partial = if level >= OptLevel::O2 { partial_plan(body, cost, decls, &unrolled) } else { None };
        let mut allocs = false;
        let mut frees = false;
        let mut non_cold_calls = 0u8;
        let mut has_indirect_call = false;
        let mut has_feature_blocked_calls = false;
        let mut has_normal_return = false;
        let mut hot_cost = 0usize;
        let mut used_slots = BitSet::new(body.slots.len());
        let fid_decl = decls.func(fid);
        for &b in &body.layout {
            let cold_b = is_cold_block(body, b, decls);
            if !cold_b
                && !has_normal_return
                && body.terminator(b).is_some_and(|t| matches!(body.inst(t), InstData::Return { .. }))
            {
                has_normal_return = true;
            }
            for &i in body.block_insts(b) {
                if !cold_b {
                    hot_cost += inst_cost_with_decls(body, decls, i);
                }
                match *body.inst(i) {
                    InstData::StackAddr { slot, .. } => {
                        used_slots.insert(slot.index());
                    }
                    InstData::Call { callee, .. } => {
                        if !allocs && crate::heapfwd::callee_is(decls, callee, "__rust_alloc") {
                            allocs = true;
                        }
                        if !frees && crate::heapfwd::callee_is(decls, callee, "__rust_dealloc") {
                            frees = true;
                        }
                        if !cold_b {
                            let d = decls.func(callee);
                            if !d.cold && !d.noreturn && !crate::util::is_backend_intrinsic(d) {
                                non_cold_calls = non_cold_calls.saturating_add(1);
                            }
                        }
                        if !has_feature_blocked_calls
                            && let Some(cd) = callees.get(callee)
                        {
                            let gd = decls.func(callee);
                            if inline_body_eligible(gd, cd.body)
                                && (!target_features_compatible(fid_decl, body, gd, cd.body, decls)
                                    || cd.has_feature_blocked_calls)
                            {
                                has_feature_blocked_calls = true;
                            }
                        }
                    }
                    InstData::CallIndirect { .. } if !cold_b => {
                        has_indirect_call = true;
                    }
                    _ => {}
                }
            }
        }
        let has_loop = crate::util::may_have_loops(body);
        let slot_bytes = used_slots
            .iter()
            .fold(0u32, |acc, idx| acc.saturating_add(body.slots[idx].size));
        let shared_cold = eff_sites >= 3
            && SHARED_COLD_TAIL_COST.contains(&cost)
            && !matches!(decls.func(fid).inline, InlineHint::Always | InlineHint::Never);
        let xcrate_cold = decls.whole_program && partial.is_none() && cost <= COLD_TAIL_MAX;
        let cold_tail = if level >= OptLevel::O2 && (shared_cold || xcrate_cold) && inline_body_eligible(decls.func(fid), body) {
            cold_tail_plan(body, cost, decls, &unrolled)
        } else {
            None
        };
        // A split behind a second guard only ever serves the high fan-out
        // rule below; keep it (and its dominator analysis) for that shape.
        // Only x86-64: the measured ARM64 dense regression means its cost
        // policy stays unchanged (#313 targets x86-64).
        let guard_split = if decls.x86_64
            && policy == InlinePolicy::Default
            && level == OptLevel::O3
            && !decls.whole_program
            && info.threshold.is_none()
            && info.call_sites[fid.index()] >= GUARD_SPLIT_SITES
            && has_loop
            && non_cold_calls == 0
            && !has_feature_blocked_calls
            && cost > O2_THRESHOLD
            && matches!(decls.func(fid).inline, InlineHint::None | InlineHint::Hint)
            && !decls.func(fid).linkage.is_interposable()
            && !decls.func(fid).drop_glue
        {
            guard_split_plan(body, cost, decls, &unrolled).map(Box::new)
        } else {
            None
        };
        let predicate_path = predicate_path_cost(body);
        let costly_to_duplicate = refine_large_inlining
            && decls.func(fid).inline == InlineHint::None
            && (2..=few_sites(info.few_limit)).contains(&eff_sites)
            && (O3_DUPLICATE_COST..=O3_FEW_THRESHOLD).contains(&cost)
            && predicate_path.is_none()
            && costly_to_duplicate(body, decls, before_inline.is_some_and(|before| before <= cost / 2));
        let specializes = if refine_large_inlining && (cost > specialize_above || (non_cold_calls > 0 && cost > O2_THRESHOLD)) {
            specializes(body)
        } else {
            Specializes::default()
        };
        let cold_return = if (!decls.ptr_32 && level >= OptLevel::O2) || (decls.ptr_32 && level >= OptLevel::O3) {
            let is_cold_callee = |g: FuncId| {
                let gd = decls.func(g);
                gd.cold || gd.noreturn || callees.get(g).is_some_and(|d| d.cold_return)
            };
            decls.func(fid).cold
                || returns_through_cold_with(body, decls, &is_cold_callee)
                    && (decls.ptr_32 || !has_loop || !loops_outside_cold(body, decls, &is_cold_callee))
        } else {
            false
        };
        let error_path = info.benefit
            && cost > BENEFIT_COST
            && if decls.ptr_32 && level >= OptLevel::O3 {
                cold_return
            } else {
                returns_through_cold(body, decls)
            };
        let is_simd_leaf = fid_decl.target_features.is_some()
            && !has_loop
            && calls_only_backend_intrinsics_or_panics(body, decls)
            && has_simd_or_intrinsic(body, decls);
        let deferred_wide_slots = pre_blocked || has_feature_blocked_calls;
        let _ = done[fid.index()].set(Box::new(Done {
            body,
            cost,
            hot_cost,
            unrolled,
            predicate_path,
            costly_to_duplicate,
            error_path,
            cold_return,
            has_normal_return,
            specializes,
            allocs,
            frees,
            non_cold_calls,
            has_indirect_call,
            has_loop,
            slot_bytes,
            partial,
            cold_tail,
            guard_split,
            late,
            repeat_capped,
            has_feature_blocked_calls,
            deferred_wide_slots,
            is_simd_leaf,
            early_clean,
        }));
    };

    let threads = pipeline_threads(todo.len(), total_size);
    if threads <= 1 {
        // Sequential: process in dependency order.
        let mut deps = deps;
        let mut q: VecDeque<FuncId> = todo.iter().copied().filter(|f| deps[f.index()] == 0).collect();
        while let Some(f) = q.pop_front() {
            process(f);
            for &c in &rdeps[f.index()] {
                deps[c.index()] -= 1;
                if deps[c.index()] == 0 {
                    q.push_back(c);
                }
            }
        }
    } else {
        // Compute bottom-up critical-path weights along the condensed SCC DAG
        // so leaves on the longest chain into large callers run first instead
        // of stalling behind unrelated leaves in arbitrary FuncId order.
        let mut cp = own_work.clone();
        let mut out_deg: Vec<u32> = rdeps.iter().map(|v| v.len() as u32).collect();
        let mut rev_q: VecDeque<FuncId> = todo
            .iter()
            .copied()
            .filter(|f| out_deg[f.index()] == 0)
            .collect();
        while let Some(c) = rev_q.pop_front() {
            let c_cp = cp[c.index()];
            for &g in &succ[c.index()] {
                let cand = c_cp.saturating_add(own_work[g.index()]);
                if cand > cp[g.index()] {
                    cp[g.index()] = cand;
                }
                let d = &mut out_deg[g.index()];
                *d = d.saturating_sub(1);
                if *d == 0 {
                    rev_q.push_back(g);
                }
            }
        }
        type ReadyItem = (u32, std::cmp::Reverse<usize>, FuncId);
        struct Sched {
            ready: std::collections::BinaryHeap<ReadyItem>,
            deps: Vec<u32>,
            remaining: usize,
            /// A worker panicked: the others stop instead of waiting for
            /// functions that will never become ready.
            aborted: bool,
        }
        /// Armed while a worker processes a function. If that panics (a
        /// pass bug, `FORGE_VERIFY_EACH_PASS`), the function's dependents
        /// would never be released and the other workers would wait on the
        /// condvar forever; this stops them, and the scope then re-raises
        /// the panic.
        struct AbortOnPanic<'a>(&'a Mutex<Sched>, &'a Condvar);
        impl Drop for AbortOnPanic<'_> {
            fn drop(&mut self) {
                if std::thread::panicking() {
                    let mut g = self.0.lock().unwrap_or_else(|e| e.into_inner());
                    g.aborted = true;
                    self.1.notify_all();
                }
            }
        }
        let ready: std::collections::BinaryHeap<ReadyItem> = todo
            .iter()
            .copied()
            .filter(|f| deps[f.index()] == 0)
            .map(|f| (cp[f.index()], std::cmp::Reverse(f.index()), f))
            .collect();
        let sched = Mutex::new(Sched { ready, deps, remaining: todo.len(), aborted: false });
        let cv = Condvar::new();
        /// Functions a worker takes from the queue at once, at most.
        const MAX_BATCH: usize = 8;
        /// Approximate instruction budget per batch: heavy or critical-path
        /// functions run alone so their callers unblock immediately.
        const BATCH_WORK_BUDGET: u32 = 192;
        forge_ir::threads::run(threads, || {
            let mut batch: Vec<FuncId> = Vec::with_capacity(MAX_BATCH);
            let mut g = sched.lock().unwrap();
            loop {
                let found = loop {
                    if g.aborted {
                        break false;
                    }
                    if let Some((_, _, first)) = g.ready.pop() {
                        let max_n = ((g.ready.len() + 1) / threads).clamp(1, MAX_BATCH);
                        batch.push(first);
                        let mut work = own_work[first.index()];
                        while batch.len() < max_n && work < BATCH_WORK_BUDGET {
                            let Some((_, _, next)) = g.ready.pop() else { break };
                            work = work.saturating_add(own_work[next.index()]);
                            batch.push(next);
                        }
                        break true;
                    }
                    if g.remaining == 0 {
                        break false;
                    }
                    g = cv.wait(g).unwrap();
                };
                drop(g);
                if !found {
                    break;
                }
                {
                    let _abort = AbortOnPanic(&sched, &cv);
                    for &f in &batch {
                        process(f);
                    }
                }
                g = sched.lock().unwrap();
                g.remaining -= batch.len();
                let mut released = 0usize;
                for f in batch.drain(..) {
                    for &c in &rdeps[f.index()] {
                        g.deps[c.index()] -= 1;
                        if g.deps[c.index()] == 0 {
                            g.ready.push((cp[c.index()], std::cmp::Reverse(c.index()), c));
                            released += 1;
                        }
                    }
                }
                // A worker waits only when the queue is empty, and
                // this one takes a function itself next: wake one
                // waiter per other function released, not all of
                // them for each function finished. Everyone at the
                // end.
                if g.remaining == 0 {
                    cv.notify_all();
                } else {
                    for _ in 1..released {
                        cv.notify_one();
                    }
                }
            }
        });
    }

    drop(inputs);
    drop(early_snapshot);
    if let Some(c) = early_cache { c.publish(); }
    let mut lates: Vec<(FuncId, SmallVec<[FuncId; 2]>)> = Vec::new();
    let mut early_clean: Vec<crate::PassMask> = vec![0; nf];
    let mut deferred_wide = BitSet::new(nf);
    // The first round skips most shared calls in pre-optimized library
    // bodies unless the site itself is hot. Keep a short list of
    // candidates to revisit once the hot decisions are final.
    let warm_link = policy == InlinePolicy::Default
        && level == OptLevel::O3
        && m.decls.whole_program
        && m.decls.x86_64
        && threshold.is_none()
        && pgo_hot_cutoff != u64::MAX;
    let mut warm_ids = Vec::new();
    for (i, d) in done.into_iter().enumerate() {
        if let Some(d) = d.into_inner() {
            let d = *d;
            if !m.decls.ptr_32 && d.cold_return {
                m.decls.funcs[i].cold = true;
            }
            early_clean[i] = d.early_clean;
            if warm_link && d.is_warm_helper(pgo_hot_cutoff) {
                warm_ids.push(FuncId::new(i));
            }
            if d.deferred_wide_slots {
                deferred_wide.insert(i);
            }
            if !d.late.is_empty() {
                lates.push((FuncId::new(i), d.late));
            }
        }
    }
    let mut late_few_state: Vec<LateFewState> = Vec::new();
    if !lates.is_empty() {
        let attrs = |fid: FuncId| (!no_attrs).then_some(crate::fnattr::AttrView { table: &summaries, hidden: Some((&unordered, fid)) });
        for &(fid, _) in &lates {
            early_clean[fid.index()] = 0;
        }
        inline_late_calls(m, &lates, level, policy.size_level(), &mut late_few_state, &attrs);
    }
    remove_dead_functions(m);
    // Debugging aid: the text a library writes for the whole-program mode
    // must be all there is to a body. Every body goes on as its own text
    // read back; the object must come out the same, byte for byte.
    if std::env::var_os("FORGE_IR_ROUNDTRIP_MID").is_some() {
        let decls = &m.decls;
        for (i, b) in m.bodies.iter_mut().enumerate() {
            let Some(f) = b else { continue };
            let mut text = String::new();
            forge_ir::print::write_function(&mut text, f, Some(decls), Some(FuncId::new(i))).unwrap();
            **f = forge_ir::parse::parse_function(&text, decls).unwrap_or_else(|e| panic!("{}: IR round trip: {e}", f.name));
        }
    }
    if let Some(hook) = after_inline {
        for b in m.bodies.iter_mut().flatten() {
            b.pre_opt = true;
        }
        hook(m);
        if stop_after_hook {
            return;
        }
        for b in m.bodies.iter_mut().flatten() {
            b.pre_opt = false;
        }
    }
    // Functions too large to inline get copies for the constants their
    // callers pass. Not in what a library writes for the whole program: the
    // program knows every caller.
    if size == 0 {
        let attrs = |fid: FuncId| (!no_attrs).then_some(crate::fnattr::AttrView { table: &summaries, hidden: Some((&unordered, fid)) });
        let done = crate::specialize::run(m, level, &deferred_wide, &attrs);
        early_clean.resize(m.decls.funcs.len(), 0);
        for f in done.changed {
            early_clean[f.index()] = 0;
        }
    }
    let nf = m.decls.funcs.len();
    let devirt = crate::options().devirt;
    // One walk of the module, then only the bodies it changed: worth it at
    // O1 too (a `&dyn` helper's calls, a function pointer argument).
    if level >= OptLevel::O1 && (m.decls.whole_program || devirt) && std::env::var_os("FORGE_NO_IPCP").is_none() {
        let mut ipcp_touched = BitSet::new(nf);
        // The calls a known function pointer made direct, by caller.
        let mut direct: Vec<(FuncId, FuncId)> = Vec::new();
        crate::ipcp::propagate_constant_args_marked(m, &mut ipcp_touched, m.decls.whole_program, devirt, &mut direct);
        // A body that names its vtable now calls the methods directly once
        // the loads are folded: here, while such a call can still take the
        // callee's body (as the calls the early pipeline devirtualized did).
        let decls = &m.decls;
        for i in ipcp_touched.iter() {
            early_clean[i] = 0;
            let (fid, Some(f)) = (FuncId::new(i), m.bodies[i].as_mut()) else { continue };
            if !f.layout_insts().any(|(_, x)| matches!(f.inst(x), InstData::CallIndirect { .. })) {
                continue;
            }
            let before: SmallVec<[FuncId; 8]> = direct_callees(f).collect();
            run_passes(&["instcombine"], f, &PassCtx { decls, level: crate::capped(level, f), attrs: None });
            for g in direct_callees(f) {
                if !before.contains(&g) && !direct.contains(&(fid, g)) {
                    direct.push((fid, g));
                }
            }
        }
        // Wave 17.1: 2-way exact closed-set guarded devirtualization in non-cold
        // O2/O3 loops so both target methods can inline before late loop passes.
        if level >= OptLevel::O2 && devirt {
            let mut small_callees = BitSet::new(nf);
            for (idx, body) in m.bodies.iter().enumerate() {
                if let Some(bf) = body
                    && bf.layout.iter().map(|&b| bf.block_insts(b).len()).sum::<usize>() <= O2_THRESHOLD
                {
                    small_callees.insert(idx);
                }
            }
            for i in 0..nf {
                let (fid, Some(f)) = (FuncId::new(i), m.bodies[i].as_mut()) else { continue };
                if !f.layout_insts().any(|(_, x)| matches!(f.inst(x), InstData::CallIndirect { .. })) {
                    continue;
                }
                if crate::devirt::speculate_two_way(f, fid, decls, &small_callees, &mut direct) {
                    early_clean[i] = 0;
                }
            }
        }
        let mut lates: Vec<(FuncId, SmallVec<[FuncId; 2]>)> = Vec::new();
        direct.sort_unstable_by_key(|&(f, g)| (f.index(), g.index()));
        direct.dedup();
        for (f, g) in direct {
            if f == g {
                continue;
            }
            match lates.last_mut() {
                Some((last, gs)) if *last == f => gs.push(g),
                _ => lates.push((f, SmallVec::from_slice(&[g]))),
            }
        }
        if !lates.is_empty() {
            let attrs = |fid: FuncId| (!no_attrs).then_some(crate::fnattr::AttrView { table: &summaries, hidden: Some((&unordered, fid)) });
            inline_late_calls(m, &lates, level, policy.size_level(), &mut late_few_state, &attrs);
        }
    }
    // In whole-program builds, collapse identical cross-crate monomorphizations
    // (including self- and mutually-recursive families) before argfacts, whole-
    // module fnattr solving, and the late per-function pipeline so duplicate
    // bodies are optimized and codegen'd once.
    if m.decls.whole_program && level >= OptLevel::O2 && std::env::var_os("FORGE_NO_ICF").is_none() {
        if crate::options().const_merge {
            crate::merge_funcs::dedup_anon_data(m);
        }
        crate::merge_funcs::merge_direct_duplicates_pre_late(m);
    }
    // The bodies are final: small buffers made in a loop start on the stack
    // where only the growth functions keep them in memory.
    if level >= OptLevel::O2 && size == 0 {
        let attrs = |fid: FuncId| {
            (!no_attrs).then_some(crate::fnattr::AttrView { table: &summaries, hidden: Some((&unordered, fid)) })
        };
        let grown = grow_on_stack(m, level, info, &attrs);
        for &fid in &grown {
            early_clean[fid.index()] = 0;
        }
        if !grown.is_empty() {
            remove_dead_functions(m);
        }
    }
    // The calls are final: a `bool` lane that only code of this module
    // hands over needs no mask on receipt.
    if level >= OptLevel::O1 {
        let mut masks_gone = BitSet::new(nf);
        crate::boolmask::run(m, &mut masks_gone);
        for i in masks_gone.iter() {
            early_clean[i] = 0;
        }
    }
    // The calls are final, and the bodies are not yet cut up for speed: the
    // buffers that are filled and freed unread go, also behind the calls
    // that only read another field of the result.
    if level >= OptLevel::O2 && size == 0 && std::env::var_os("FORGE_NO_DEAD_BUFFERS").is_none() {
        let t0 = Instant::now();
        let changed = crate::sret_partial::run(m, level);
        early_clean.resize(m.decls.funcs.len(), 0);
        for g in changed {
            early_clean[g.index()] = 0;
        }
        crate::DEAD_BUFFER_NANOS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        if crate::options().verify_each {
            forge_ir::verify::verify_module(m).unwrap_or_else(|e| panic!("dead buffers: {e}"));
        }
    }
    // (That may have added functions.)
    let nf = m.decls.funcs.len();
    // The calls are final: parameters that always receive a private slot
    // of their caller become `noalias` and dereferenceable. At O1 too: its
    // late pipeline has the `licm` and `promote` that use them.
    if !pgo_gen && level >= OptLevel::O1 && std::env::var_os("FORGE_NO_ARGFACTS").is_none() {
        let t0 = Instant::now();
        crate::argfacts::run(m);
        crate::ARGFACTS_NANOS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    // Calls of functions that only return do nothing, even when they are
    // `noinline`: drop them as LLVM does once function attributes are known.
    // Not at O0, which keeps every call it did not have to inline.
    if level >= OptLevel::O1 {
        for i in elide_empty_calls(m).iter() {
            early_clean[i] = 0;
        }
    }
    // Phase 2: the rest of the pipeline on the surviving functions. Their
    // bodies are all known now: the summaries are solved again as a whole,
    // which settles the recursive families.
    let (_, late) = crate::pipeline_indices_sized(level, size);
    let late_cold = crate::pipeline_late_cold_indices();
    let late_pgo_gen = crate::pipeline_late_pgo_gen_indices();
    let decls = &m.decls;
    let t0 = Instant::now();
    let solved = if no_attrs || pgo_gen { None } else { crate::fnattr::solve_module(&m.bodies, decls) };
    crate::FNATTR_NANOS[1].fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    let has_useful_summary = |s: &crate::fnattr::Summaries, id: FuncId| {
        s.get(id) != s.abi_only(id) || (decls.unwind && s.nounwind(id))
    };
    let mut attr_changed = BitSet::new(nf);
    if !no_attrs {
        for i in 0..nf {
            let id = FuncId::new(i);
            let changed = if unordered.contains(i) {
                solved.as_ref().is_some_and(|s2| has_useful_summary(s2, id))
            } else {
                solved.as_ref().is_some_and(|s2| {
                    summaries.get(id) != s2.get(id) || (decls.unwind && summaries.nounwind(id) != s2.nounwind(id))
                })
            };
            if changed {
                attr_changed.insert(i);
            }
        }
    }
    let summaries = solved.unwrap_or(summaries);
    if print_attrs {
        for (i, b) in m.bodies.iter().enumerate() {
            if let (Some(b), Some(s)) = (b, summaries.get(FuncId::new(i))) {
                eprintln!("fnattr2 {} no_write={} nocapture={:b} readonly={:b} null_tested={:b}", b.name, s.no_write, s.nocapture, s.readonly, s.null_tested);
            }
        }
    }
    // Callees no larger than their call (see `tiny_callees`): every call
    // of one that is left takes its body now, whatever kept the first
    // round from it.
    let tiny = if !pgo_gen && level >= OptLevel::O1 { tiny_callees(m) } else { Vec::new() };
    let any_tiny = tiny.iter().any(|t| t.is_some());
    // Skip one-off sites, but never demand more samples than a hot site
    // in the same profile.
    let warm_cutoff = pgo_hot_cutoff.min(PGO_MIN_HOT);
    // Bodies may have changed or disappeared in the module passes.
    let warm: FxHashMap<_, _> = warm_ids
        .into_iter()
        .filter_map(|g| {
            let b = m.body(g)?;
            hot_body_ok(g, b, callee_cost(b, decls, 0, &[]), PGO_WARM_MAX, decls).then(|| (g, b.clone()))
        })
        .collect();
    // Hot sites take the bodies the first round made (see `HotRound`), after
    // the recursive-family scheduling restrictions of that round no longer
    // apply. By default a larger body also moves into its caller when this
    // is its only site (see `single_hot_snapshot`).
    let automatic_hot = hot_rounds_by_default(m, level, size) && std::env::var_os("FORGE_PGO_LATE_HOT").is_none();
    let (late_hot, very) = if pgo_gen || level < OptLevel::O2 {
        (HotRound::OFF, true)
    } else if automatic_hot {
        (HotRound { depth: 2, ..HotRound::DEFAULT }, false)
    } else {
        pgo_late_hot()
    };
    let late_snapshot = hot_snapshot(m, late_hot.limit);
    let (hot, very_hot) = if automatic_hot || !late_snapshot.is_empty() { compute_pgo_cutoffs(m) } else { (u64::MAX, u64::MAX) };
    let late_cutoff = if very { very_hot } else { hot };
    let single_hot = HotRound { limit: 2000, depth: 0, caller_max: MAX_CALLER_SIZE };
    let (single_snapshot, single_owners) = if automatic_hot { single_hot_snapshot(m, single_hot.limit, hot) } else { (Vec::new(), Vec::new()) };
    // Each key covers the summaries of the functions its body reaches
    // (`facts` below), not the module's.
    let cache = forge_ir::body_cache::FunctionCache::open(m, "bodies", || ("bodies-v2", level as u8 | size << 4));
    let mut bodies: Vec<(FuncId, &mut Function)> = m.bodies.iter_mut().enumerate().filter_map(|(i, b)| b.as_deref_mut().map(|b| (FuncId::new(i), b))).collect();
    let total: usize = bodies.iter().map(|(_, b)| b.insts.len()).sum();
    let threads = pipeline_threads(bodies.len(), total);
    // Every summary is final now.
    let attrs = (!no_attrs).then_some(crate::fnattr::AttrView { table: &summaries, hidden: None });
    let cx = PassCtx { decls, level, attrs };
    let attrs_mask = crate::attrs_pass_mask();
    let finish = |fid: FuncId, f: &mut Function| {
        let mut clean = early_clean[fid.index()];
        let lv = crate::capped(level, f);
        let fsize = crate::effective_size_level(level, size, lv, f);
        let (ran_tiny, inlined_simd_leaf) = if any_tiny {
            inline_tiny(f, fid, decls, &tiny)
        } else {
            (false, false)
        };
        let needs_wide_sroa = lv >= OptLevel::O1 && deferred_wide.contains(fid.index()) && !f.slots.is_empty();
        if ran_tiny || needs_wide_sroa {
            let cleanup = if needs_wide_sroa || (inlined_simd_leaf && !f.slots.is_empty()) {
                LATE_CLEANUP
            } else {
                TINY_CLEANUP
            };
            run_passes(cleanup, f, &PassCtx { level: lv, ..cx });
            clean = 0;
        }
        let single = !single_snapshot.is_empty()
            && lv == OptLevel::O3
            && fsize == 0
            && crate::pgo::has_hot_pgo(f)
            && inline_hot_snapshot(f, fid, decls, single_hot, hot, &single_snapshot, &single_owners);
        let broad = !late_snapshot.is_empty()
            && crate::pgo::has_hot_pgo(f)
            && inline_hot_snapshot(f, fid, decls, late_hot, late_cutoff, &late_snapshot, &[]);
        if single || broad {
            run_passes(LATE_CLEANUP, f, &PassCtx { level: lv, ..cx });
            clean = 0;
        }
        // Taking these copies earlier can push their caller over the
        // limit for a profitable hot inline. Take them last, including
        // sites it exposed, without recursively expanding the copies.
        if !warm.is_empty() && lv == OptLevel::O3 && fsize == 0 && crate::pgo::has_hot_pgo(f)
            && inline_calls_of(f, fid, decls, 0, true, false, Some(MAX_CALLER_SIZE), Some(warm_cutoff), &|g, _| {
                if g == fid { None } else { warm.get(&g) }
            })
        {
            run_passes(LATE_CLEANUP, f, &PassCtx { level: lv, ..cx });
            clean = 0;
        }
        // Passes that read summaries are not known clean when one this body
        // calls (or its own) is better now than the early pipeline saw it.
        // The mask decides which passes run, so the key covers it: computed
        // first, it can never restore a body the passes of another mask made.
        if clean & attrs_mask != 0
            && direct_callees(f).any(|g| attr_changed.contains(g.index()) || (g == fid && has_useful_summary(&summaries, fid)))
        {
            clean &= !attrs_mask;
        }
        let use_cache = !pgo_gen && f.pgo_entry_count.is_none() && f.pgo_block_counts.is_empty();
        let facts = |g: FuncId| (summaries.get(g).map_or(0, |s| s.encode()), summaries.nounwind(g));
        let key = if use_cache { cache.as_ref().and_then(|c| c.key_with_state(fid, f, decls, clean, Some(&facts))) } else { None };
        let run = |f: &mut Function| {
            if pgo_gen {
                if lv >= OptLevel::O1 {
                    crate::run_pass_indices_with_clean(late_pgo_gen.iter().copied(), f, &PassCtx { level: lv, ..cx }, clean);
                }
            } else if f.pgo_entry_count == Some(0) {
                if lv >= OptLevel::O1 {
                    crate::run_pass_indices_with_clean(late_cold.iter().copied(), f, &PassCtx { level: lv, ..cx }, clean);
                }
            } else if lv != level || fsize != size {
                let (_, late) = crate::pipeline_indices_sized(lv, fsize);
                crate::run_pass_indices_with_clean(late.iter().copied(), f, &PassCtx { level: lv, ..cx }, clean);
            } else {
                crate::run_pass_indices_with_clean(late.iter().copied(), f, &cx, clean);
            }
        };
        if let (Some(c), Some(k)) = (&cache, &key)
            && let Some(saved) = c.restore_function(k) {
            c.check_hit(&f.name, &saved, || {
                let mut fresh = f.clone();
                run(&mut fresh);
                fresh
            });
            *f = saved;
            return;
        }
        match &key {
            Some(k) => {
                // A summary read outside the key's functions is one it does
                // not cover: the result is not recorded.
                let ((), queried) = k.track(|| crate::fnattr::track_queries(|| run(f)));
                if queried.into_iter().any(|g| !k.covers(Symbol::Func(g))) {
                    k.escape();
                }
            }
            None => run(f),
        }
        if let (Some(c), Some(k)) = (&cache, &key) {
            c.record_function(k, f);
        }
    };
    if threads <= 1 {
        for (fid, b) in bodies {
            finish(fid, b);
        }
    } else {
        // Largest first for load balance; workers pull from a shared index.
        bodies.sort_by_key(|(_, b)| std::cmp::Reverse(b.insts.len()));
        let slots: Vec<Mutex<Option<(FuncId, &mut Function)>>> = bodies.into_iter().map(|b| Mutex::new(Some(b))).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        forge_ir::threads::run(threads, || {
            loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(slot) = slots.get(i) else { break };
                let (fid, f) = slot.lock().unwrap().take().unwrap();
                finish(fid, f);
            }
        });
    }
    drop(tiny);
    if let Some(c) = cache {
        c.publish();
    }
    if !pgo_gen && level >= OptLevel::O2 && size == 0 && !m.decls.ptr_32 && std::env::var_os("FORGE_NO_BOUNDED_SLOTS").is_none() {
        let attrs = (!no_attrs).then_some(crate::fnattr::AttrView { table: &summaries, hidden: None });
        crate::heap2stack::run_bounded_module(m, level, attrs);
        if crate::options().verify_each {
            forge_ir::verify::verify_module(m).unwrap_or_else(|e| panic!("bounded slots: {e}"));
        }
    }
    if any_tiny || !late_snapshot.is_empty() || !single_snapshot.is_empty() || !warm.is_empty() {
        // Functions whose calls are all gone after the late rounds.
        remove_dead_functions(m);
    }
}

/// Largest body, over the cost of the call it replaces, that
/// [`inline_tiny`] takes at any number of call sites: the two instructions
/// a constant result or argument costs (`Token::display`: the address and
/// length of a string; `Token::peek`: `peek_keyword(cursor, "fn")`).
const TINY_SLACK: usize = 2;
/// Largest body it takes when the function disappears with its last
/// call (a local one here, an exported one in the linker, unless another
/// crate uses it), and what a function costs besides its body, in
/// instructions (a symbol with its name, an unwind entry, alignment: 106
/// bytes each in syn): the call sites together may grow by that much plus
/// the body.
const TINY_MAX: usize = 24;
const TINY_FUNCTION: usize = 24;
/// Tiny bodies inlined into each other at one call site, at most.
const TINY_DEPTH: u8 = 4;
/// What follows [`inline_tiny`] in a function it changed: the blocks it
/// split are merged again; the late phase does the rest (running
/// `instcombine cse dce` here as well costs 2% of the optimizer's time on
/// syn and changes nothing).
const TINY_CLEANUP: &[&str] = &["cfg_simplify"];

/// The bodies that cost about what a call of them does (a constant, a
/// field, a forwarded call), by function. The first round leaves calls of
/// such functions behind: in cold blocks, between members of a recursive
/// family, and wherever the callee became known only after it (a function
/// pointer argument of a callee inlined there: the `peek` and `display`
/// of every token type in `Lookahead1::peek`). Out of line, each one
/// costs its call sites what its body would, plus a function, a symbol
/// and an unwind entry.
fn tiny_callees(m: &Module) -> Vec<Option<Box<(Function, bool)>>> {
    let nf = m.decls.funcs.len();
    // Direct call sites; `u32::MAX` for a function whose address is taken
    // (it stays, whatever happens to its calls).
    let mut sites = vec![0u32; nf];
    for b in m.bodies.iter().flatten() {
        for (_, i) in b.layout_insts() {
            match b.inst(i) {
                InstData::Call { callee, .. } => sites[callee.index()] = sites[callee.index()].saturating_add(1),
                InstData::SymbolAddr { sym: Symbol::Func(g), .. } => sites[g.index()] = u32::MAX,
                _ => {}
            }
        }
    }
    for d in &m.decls.datas {
        for r in &d.relocs {
            if let Symbol::Func(g) = r.target {
                sites[g.index()] = u32::MAX;
            }
        }
    }
    m.bodies
        .iter()
        .enumerate()
        .map(|(i, b)| {
            if sites[i] == 0 {
                return None;
            }
            let b = b.as_ref()?;
            let d = &m.decls.funcs[i];
            let entry = b.entry_block()?;
            if d.inline == InlineHint::Never || d.linkage.is_interposable() || b.sig.variadic_from.is_some() || b.sig != d.sig {
                return None;
            }
            // A call of these marks its block as cold.
            if d.cold || d.noreturn {
                return None;
            }
            if b.layout.len() > 4 {
                return None;
            }
            let inst_count = code_insts(b);
            let max_insts = if d.target_features.is_some() { 2 * FEATURE_LEAF_MAX } else { 2 * TINY_MAX };
            if inst_count > max_insts {
                return None;
            }
            if direct_callees(b).any(|g| g.index() == i) {
                return None;
            }
            let call = 2 + b.block_params(entry).len() / 2;
            let cost = callee_cost(b, &m.decls, 0, &[]);
            let vanishes = sites[i] != u32::MAX;
            let feature_leaf = d.target_features.is_some()
                && cost <= FEATURE_LEAF_MAX
                && !crate::util::may_have_loops(b)
                && calls_only_backend_intrinsics(b, &m.decls)
                && has_simd_or_intrinsic(b, &m.decls);
            let fits = feature_leaf
                || (inst_count <= 2 * TINY_MAX
                    && (cost <= call + TINY_SLACK
                        || (vanishes && cost <= TINY_MAX && (cost - call) * sites[i] as usize <= cost + TINY_FUNCTION)));
            // Most declarations have no tiny body. Keep just a pointer per
            // declaration in the snapshot read by the late workers.
            fits.then(|| Box::new(((**b).clone(), feature_leaf)))
        })
        .collect()
}

/// Inlines every call of a [`tiny_callees`] body in `f`. Returns `(changed,
/// inlined_simd_feature_leaf)`.
fn inline_tiny(f: &mut Function, fid: FuncId, decls: &ModuleDecls, tiny: &[Option<Box<(Function, bool)>>]) -> (bool, bool) {
    let skip_cold = crate::pgo::has_hot_pgo(f);
    let caller_decl = decls.func(fid);
    let has_simd_leaf = direct_callees(f).any(|g| {
        g != fid
            && tiny
                .get(g.index())
                .and_then(Option::as_deref)
                .is_some_and(|(b, is_simd)| *is_simd && target_features_compatible(caller_decl, f, decls.func(g), b, decls))
    });
    let changed = inline_calls_of(f, fid, decls, TINY_DEPTH, skip_cold, false, None, None, &|g, _| {
        if g != fid { tiny.get(g.index()).and_then(Option::as_deref).map(|(b, _)| b) } else { None }
    });
    (changed, changed && has_simd_leaf)
}

/// Inlining at profile-hot call sites, past the first round's cost model
/// (LLVM takes up to ~3000 cost units at a hot call site, members of
/// recursive cycles included). On for a profiled whole program at O3 on
/// x86-64 ([`hot_rounds_by_default`]), and otherwise opt-in:
/// `FORGE_PGO_EARLY_HOT=<max cost>` in the first round, right after a
/// caller's own inlining; `FORGE_PGO_LATE_HOT=<max cost>` before the late
/// pipeline; 0 disables either. `*_DEPTH`: levels of calls inside the inlined
/// bodies (0); `*_CALLER_MAX`: caller size cap. A late round that is asked
/// for takes the very hot sites only, unless `FORGE_PGO_LATE_HOT_VERY=0`.
#[derive(Clone, Copy)]
struct HotRound {
    limit: usize,
    depth: u8,
    caller_max: usize,
}

impl HotRound {
    const OFF: HotRound = HotRound { limit: 0, depth: 0, caller_max: 0 };
    /// A call of a body this large costs little beside the body, but not the
    /// constants, checks and loads that the caller already has. Hot sites are
    /// few: Parseable's binary grows by 0.2% for 5% fewer instructions.
    const DEFAULT: HotRound = HotRound { limit: 1500, depth: 0, caller_max: 4 * MAX_CALLER_SIZE };
}

/// Whether the hot rounds run without being asked for. Only a whole program
/// has all sites in its profile.
fn hot_rounds_by_default(m: &Module, level: OptLevel, size: u8) -> bool {
    level == OptLevel::O3
        && size == 0
        && m.decls.whole_program
        && m.decls.target_arch() == Some(TargetArch::X86_64)
        && m.bodies.iter().flatten().any(|f| crate::pgo::has_hot_pgo(f))
}

fn hot_round(prefix: &str) -> HotRound {
    let var = |k: &str, default: usize| std::env::var(format!("{prefix}_{k}")).ok().and_then(|s| s.parse().ok()).unwrap_or(default);
    HotRound { limit: var("HOT", 0), depth: var("DEPTH", 0).min(u8::MAX as usize) as u8, caller_max: var("CALLER_MAX", 4 * MAX_CALLER_SIZE) }
}

fn pgo_early_hot() -> HotRound {
    static V: OnceLock<HotRound> = OnceLock::new();
    *V.get_or_init(|| hot_round("FORGE_PGO_EARLY"))
}

fn pgo_late_hot() -> (HotRound, bool) {
    static V: OnceLock<(HotRound, bool)> = OnceLock::new();
    *V.get_or_init(|| (hot_round("FORGE_PGO_LATE"), std::env::var("FORGE_PGO_LATE_HOT_VERY").as_deref() != Ok("0")))
}

/// Whether a hot round may take `body`, the body of `g` of inlining cost
/// `cost`: one the first round could take, profiled, neither cold nor
/// calling itself, within `limit`.
fn hot_body_ok(g: FuncId, body: &Function, cost: usize, limit: usize, decls: &ModuleDecls) -> bool {
    let d = decls.func(g);
    cost <= limit
        && inline_body_eligible(d, body)
        && !d.cold
        && !d.noreturn
        && !d.drop_glue
        && crate::pgo::has_hot_pgo(body)
        && !direct_callees(body).any(|c| c == g)
}

/// The bodies of `m`, as they are now, that a hot round with `limit` may
/// take (none without a profile).
fn hot_snapshot(m: &Module, limit: usize) -> Vec<Option<Box<Function>>> {
    if limit == 0 || !m.bodies.iter().flatten().any(|f| crate::pgo::has_hot_pgo(f)) {
        return Vec::new();
    }
    m.bodies
        .iter()
        .enumerate()
        .map(|(i, b)| {
            let b = b.as_deref().filter(|b| crate::pgo::has_hot_pgo(b))?;
            hot_body_ok(FuncId::new(i), b, callee_cost(b, &m.decls, 0, &[]), limit, &m.decls).then(|| Box::new(b.clone()))
        })
        .collect()
}

/// Limit automatic late inlining to one remaining direct site of a local
/// non-address-taken callee, where the profiled site runs at least four
/// times per caller invocation. This targets repeatedly paid helper call
/// and frame setup overhead without making multiple copies or growing a
/// caller that is hot only because it is invoked often from elsewhere.
fn single_hot_snapshot(m: &Module, limit: usize, cutoff: u64) -> (Vec<Option<Box<Function>>>, Vec<Option<FuncId>>) {
    let nf = m.decls.funcs.len();
    let mut sites = vec![0u32; nf];
    let mut owners = vec![None; nf];
    for (i, b) in m.bodies.iter().enumerate() {
        let Some(f) = b else { continue };
        let entry = f.pgo_entry_count.filter(|&c| c > 0 && c != crate::pgo::PGO_COUNT_UNKNOWN);
        for (block, inst) in f.layout_insts() {
            match *f.inst(inst) {
                InstData::Call { callee, .. } => {
                    let k = callee.index();
                    sites[k] = sites[k].saturating_add(1);
                    if k != i && f.opt_size == OptSize::None
                        && let Some(entry) = entry
                        && let Some(&count) = f.pgo_block_counts.get(block.index())
                        && count != crate::pgo::PGO_COUNT_UNKNOWN
                        && count >= cutoff
                        && count >= entry.saturating_mul(4)
                    {
                        owners[k] = Some(FuncId::new(i));
                    }
                }
                InstData::SymbolAddr { sym: Symbol::Func(g), .. } => sites[g.index()] = u32::MAX,
                _ => {}
            }
        }
    }
    for d in &m.decls.datas {
        for r in &d.relocs {
            if let Symbol::Func(g) = r.target {
                sites[g.index()] = u32::MAX;
            }
        }
    }
    let snapshot: Vec<_> = m.bodies.iter().enumerate().map(|(i, b)| {
        if sites[i] != 1 || owners[i].is_none() || m.decls.funcs[i].linkage != Linkage::Local {
            return None;
        }
        let b = b.as_deref()?;
        hot_body_ok(FuncId::new(i), b, callee_cost(b, &m.decls, 0, &[]), limit, &m.decls).then(|| Box::new(b.clone()))
    }).collect();
    if snapshot.iter().any(Option::is_some) { (snapshot, owners) } else { (Vec::new(), Vec::new()) }
}

/// The single-site round may only take a body in its original owner. Tiny
/// inlining (and the cleanup after it) can expose the same callee at new
/// sites, including multiple sites in one caller. Do not turn those into
/// extra copies. Explicit opt-in hot rounds have no ownership constraint.
fn inline_hot_snapshot(
    f: &mut Function, fid: FuncId, decls: &ModuleDecls, round: HotRound, cutoff: u64,
    snapshot: &[Option<Box<Function>>], owners: &[Option<FuncId>],
) -> bool {
    let mut seen = FxHashSet::default();
    let mut repeated = FxHashSet::default();
    if !owners.is_empty() {
        for g in direct_callees(f) {
            if owners.get(g.index()) == Some(&Some(fid)) && !seen.insert(g) {
                repeated.insert(g);
            }
        }
    }
    inline_calls_of(f, fid, decls, round.depth, true, false, Some(round.caller_max), Some(cutoff), &|g, _| {
        if g != fid && (owners.is_empty() || (owners.get(g.index()) == Some(&Some(fid)) && !repeated.contains(&g))) {
            snapshot.get(g.index()).and_then(Option::as_deref)
        } else { None }
    })
}

/// The functions the first round finishes before it starts `fid`: its
/// dependencies, direct or not.
fn dependency_cone(fid: FuncId, succ: &[Vec<FuncId>]) -> BitSet {
    let mut cone = BitSet::new(succ.len());
    let mut stack: Vec<FuncId> = succ[fid.index()].clone();
    while let Some(g) = stack.pop() {
        if cone.insert(g.index()) {
            stack.extend_from_slice(&succ[g.index()]);
        }
    }
    cone
}

/// Largest callee [`inline_late_calls`] takes. These calls are found after
/// the first round, when the growth of their caller is no longer weighed:
/// a key comparison or a hasher (carnet: 9 in 10 of the 428 callees cost
/// less), not a parser (at the O2 threshold of 45, syn's `__text` grows by
/// 0.6% for no cycle).
const LATE_THRESHOLD: usize = 30;
/// Largest callee it takes at a call inside a loop of the caller: the key
/// comparison of a hash table runs once per candidate bucket of the probe
/// loop, the hasher once per element of a table that grows. hashbrown's
/// `find::{closure}` costs 36 for an enum of two indices (loro's
/// `ArenaIndex`), 45 for an `Arc` compared by content, 54 for loro's
/// `ContainerID`; out of line, its environment (the key, the table) also
/// lives in the caller's frame.
const LATE_LOOP_THRESHOLD: usize = 60;
/// Wave 24.1: O3 non-size loop-only late threshold for few-site local acyclic
/// devirtualized closures (e.g. DataFusion `ArrowBytesViewMap` / `hashbrown`
/// `RawTable::find::{closure#0}` comparing inline vs out-of-line byte views).
/// Verified in `wave24_late_inline_and_pgo_cold.lean` §1–§3 (T1–T5).
const LATE_LOOP_FEW_THRESHOLD: usize = 160;
const LATE_LOOP_FEW_MAX_SITES: u8 = 2;
const LATE_LOOP_FEW_MAX_CALLS: u8 = 2;
const LATE_LOOP_FEW_MAX_SLOTS: u32 = 64;
const LATE_LOOP_FEW_MAX_COPIES: u8 = 2;
const LATE_LOOP_FEW_CALLER_BUDGET: usize = 480;
/// What follows in a function that took such a body: the closure's
/// environment, a stack slot of pointers, is promoted and the loads through
/// it fold. The late phase does the rest (the whole early pipeline again
/// here costs carnet's whole-program step a fifth of its time for the same
/// code).
const LATE_CLEANUP: &[&str] = &["cfg_simplify", "sroa", "instcombine", "cse", "dce", "cfg_simplify"];

/// The first round judges the direct calls a function has when its turn
/// comes. A call through a pointer that only the early pipeline resolves is
/// left behind as a direct call nothing looks at again: hashbrown's
/// `find_inner(hash, eq: &mut dyn FnMut(usize) -> bool)`, inlined into every
/// `find`, calls the key comparison of that lookup through the closure's
/// vtable, once per candidate bucket. `lates` holds, by function, the
/// callees of such calls: the ones its own early pipeline resolved, and the
/// ones of the bodies inlined into it (`find` itself is inlined, call
/// included, wherever it is used). A callee like that was not a call graph
/// edge of its caller, so its body was not known to be final at that point
/// (it would have been taken or not depending on which thread was faster).
/// Here every body is final: the small ones among these callees are inlined
/// outside cold blocks, from a copy taken before any body changes, and the
/// functions that took one are cleaned up (`LATE_CLEANUP`).
#[derive(Default, Clone)]
struct LateFewState {
    few_added: usize,
    few_copies: SmallVec<[(FuncId, u8); 4]>,
}

fn inline_late_calls<'a>(
    m: &mut Module,
    lates: &[(FuncId, SmallVec<[FuncId; 2]>)],
    level: OptLevel,
    module_size: u8,
    late_few_state: &mut Vec<LateFewState>,
    attrs: &(dyn Fn(FuncId) -> Option<crate::fnattr::AttrView<'a>> + Sync),
) {
    #[derive(Copy, Clone, PartialEq, Eq)]
    enum LateScope {
        Never,
        LoopOnly,
        Any,
    }
    struct LateBody {
        body: Function,
        cost: usize,
        o1: LateScope,
        o2: LateScope,
        o3: LateScope,
        o3_few: bool,
    }
    let allow_o3_few = level == OptLevel::O3 && module_size == 0 && !m.decls.ptr_32;
    // Count actual direct `InstData::Call` instructions across reachable
    // module bodies (saturated at `LATE_LOOP_FEW_MAX_SITES + 1`) so repeated
    // calls within a caller are accounted for with exact multiplicity while
    // already-inlined dead intermediate wrappers awaiting `remove_dead_functions`
    // cannot inflate the site count of a hot devirtualized closure.
    let live_f: Option<BitSet> = allow_o3_few.then(|| reachable(m).0);
    let direct_sites: Vec<u8> = if let Some(ref live) = live_f {
        let counts: Vec<AtomicU32> = (0..m.decls.funcs.len()).map(|_| AtomicU32::new(0)).collect();
        forge_ir::threads::par_map(m.bodies.len(), 64, |i| {
            let Some(body) = m.bodies[i].as_ref().filter(|_| live.contains(i)) else { return };
            for callee in direct_callees(body) {
                counts[callee.index()].fetch_add(1, Ordering::Relaxed);
            }
        });
        let most = u32::from(LATE_LOOP_FEW_MAX_SITES + 1);
        counts.into_iter().map(|c| c.into_inner().min(most) as u8).collect()
    } else {
        Vec::new()
    };
    // By callee: cached classification (`None` memoizes rejected candidates).
    let mut bodies: FxHashMap<FuncId, Option<LateBody>> = FxHashMap::default();
    for &g in lates.iter().flat_map(|(_, gs)| gs.iter()) {
        if bodies.contains_key(&g) {
            continue;
        }
        let d = m.decls.func(g);
        let Some(b) = m.bodies[g.index()].as_ref() else {
            bodies.insert(g, None);
            continue;
        };
        if !(matches!(d.linkage, Linkage::Local | Linkage::Hidden) || d.linkage.is_odr() || d.linkage.is_available_externally())
            || d.inline == InlineHint::Never
            || d.cold
            || d.noreturn
            || b.sig.variadic_from.is_some()
            || b.sig != d.sig
            || b.entry_block().is_none()
            || direct_callees(b).any(|c| c == g)
        {
            bodies.insert(g, None);
            continue;
        }
        let hint = if d.inline == InlineHint::Hint { 2 } else { 1 };
        let cost = inline_cost(b);
        // (The bodies that cost what their call does are left to
        // `inline_tiny`, which needs no cleanup after them.)
        let call = 2 + b.block_params(b.entry_block().unwrap()).len() / 2;
        let pred_path = if cost > call + TINY_SLACK { predicate_path_cost(b) } else { None };

        let o2 = if d.inline == InlineHint::Always || (cost > call + TINY_SLACK && cost <= hint * LATE_THRESHOLD) {
            LateScope::Any
        } else if cost > call + TINY_SLACK
            && (cost <= hint * LATE_LOOP_THRESHOLD
                || (cost <= 8 * LATE_LOOP_THRESHOLD && pred_path.is_some_and(|path| path <= hint * LATE_LOOP_THRESHOLD)))
        {
            LateScope::LoopOnly
        } else {
            LateScope::Never
        };

        let mut o3 = o2;
        let mut o3_few = false;
        if allow_o3_few
            && o2 == LateScope::Never
            && d.linkage == Linkage::Local
            && cost > call + TINY_SLACK
            && cost <= LATE_LOOP_FEW_THRESHOLD
            && (1..=LATE_LOOP_FEW_MAX_SITES).contains(&direct_sites[g.index()])
            && !crate::util::may_have_loops(b)
        {
            let slot_bytes = b.slots.iter().fold(0u32, |acc, s| acc.saturating_add(s.size));
            if slot_bytes <= LATE_LOOP_FEW_MAX_SLOTS {
                let mut non_cold_calls = 0u8;
                let mut has_indirect = false;
                for &bb in &b.layout {
                    if is_cold_block(b, bb, &m.decls) {
                        continue;
                    }
                    for &ins in b.block_insts(bb) {
                        match *b.inst(ins) {
                            InstData::Call { callee: cg, .. } => {
                                let cd = m.decls.func(cg);
                                if !cd.cold && !cd.noreturn && !crate::util::is_backend_intrinsic(cd) {
                                    non_cold_calls = non_cold_calls.saturating_add(1);
                                }
                            }
                            InstData::CallIndirect { .. } => {
                                has_indirect = true;
                                break;
                            }
                            _ => {}
                        }
                    }
                    if has_indirect || non_cold_calls > LATE_LOOP_FEW_MAX_CALLS {
                        break;
                    }
                }
                if !has_indirect && non_cold_calls <= LATE_LOOP_FEW_MAX_CALLS {
                    o3 = LateScope::LoopOnly;
                    o3_few = true;
                }
            }
        }

        // Match first-round O1 limits (without double-multiplying O1_HINT_THRESHOLD by `hint`).
        let o1_base = if d.inline == InlineHint::Hint {
            O1_HINT_THRESHOLD
        } else if direct_callees(b).next().is_none() && b.slots.is_empty() && !crate::util::may_have_loops(b) {
            O1_LEAF_THRESHOLD
        } else {
            O1_THRESHOLD
        };
        let o1_loop = o1_base + o1_base / 4;
        let o1 = if d.inline == InlineHint::Always || (cost > call + TINY_SLACK && cost <= o1_base) {
            LateScope::Any
        } else if cost > call + TINY_SLACK
            && (cost <= o1_loop || (cost <= 8 * o1_loop && pred_path.is_some_and(|path| path <= o1_loop)))
        {
            LateScope::LoopOnly
        } else {
            LateScope::Never
        };

        if o1 != LateScope::Never || o2 != LateScope::Never || o3 != LateScope::Never {
            bodies.insert(g, Some(LateBody { body: (**b).clone(), cost, o1, o2, o3, o3_few }));
        } else {
            bodies.insert(g, None);
        }
    }
    if !bodies.values().any(Option::is_some) {
        return;
    }
    let decls = &m.decls;
    let by_caller: FxHashMap<FuncId, &[FuncId]> = lates.iter().map(|(f, gs)| (*f, &gs[..])).collect();
    let scope_for = |lb: &LateBody, lv: OptLevel, caller_size: u8| {
        if lv == OptLevel::O1 {
            lb.o1
        } else if lv == OptLevel::O3 && caller_size == 0 {
            lb.o3
        } else {
            lb.o2
        }
    };
    if allow_o3_few && late_few_state.len() < m.decls.funcs.len() {
        late_few_state.resize_with(m.decls.funcs.len(), LateFewState::default);
    }
    let work: Vec<(FuncId, &[FuncId], &mut Function, LateFewState)> = m
        .bodies
        .iter_mut()
        .enumerate()
        .filter_map(|(i, b)| {
            if live_f.as_ref().is_some_and(|live| !live.contains(i)) {
                return None;
            }
            let (fid, f) = (FuncId::new(i), b.as_deref_mut()?);
            let gs = *by_caller.get(&fid)?;
            let lv = crate::capped(level, f);
            let caller_size = crate::effective_size_level(level, module_size, lv, f);
            let caller_decl = decls.func(fid);
            let any = direct_callees(f).any(|g| {
                g != fid
                    && gs.contains(&g)
                    && bodies.get(&g).and_then(Option::as_ref).is_some_and(|lb| {
                        let scope = scope_for(lb, lv, caller_size);
                        scope != LateScope::Never
                            && target_features_compatible(caller_decl, f, decls.func(g), &lb.body, decls)
                    })
            });
            let st = if allow_o3_few {
                std::mem::take(&mut late_few_state[i])
            } else {
                LateFewState::default()
            };
            any.then_some((fid, gs, f, st))
        })
        .collect();
    let updated: Mutex<Vec<(FuncId, LateFewState)>> = Mutex::new(Vec::new());
    let one = |(fid, gs, f, st): (FuncId, &[FuncId], &mut Function, LateFewState)| {
        let lv = crate::capped(level, f);
        let caller_size = crate::effective_size_level(level, module_size, lv, f);
        let has_o3_few = lv == OptLevel::O3
            && caller_size == 0
            && gs.iter().any(|g| bodies.get(g).and_then(Option::as_ref).is_some_and(|lb| lb.o3_few));
        let mut budget = LateInlineBudget {
            max_caller_size: if lv == OptLevel::O1 {
                Some(O1_MAX_CALLER_SIZE)
            } else if has_o3_few {
                Some(MAX_CALLER_SIZE)
            } else {
                None
            },
            few_budget: LATE_LOOP_FEW_CALLER_BUDGET,
            few_added: st.few_added,
            few_max_copies: LATE_LOOP_FEW_MAX_COPIES,
            few_copies: st.few_copies,
            in_pad: if has_o3_few && decls.unwind {
                forge_ir::unwind::cleanup_blocks(f)
            } else {
                Vec::new()
            },
        };
        let body_of = |g: FuncId, looped: bool| {
            if g != fid && gs.contains(&g) {
                bodies.get(&g).and_then(Option::as_ref).and_then(|lb| {
                    let scope = scope_for(lb, lv, caller_size);
                    match scope {
                        LateScope::Any => Some((&lb.body, lb.cost, false)),
                        LateScope::LoopOnly if looped => Some((&lb.body, lb.cost, lb.o3_few)),
                        _ => None,
                    }
                })
            } else {
                None
            }
        };
        if inline_calls_of_budgeted(f, fid, decls, 0, true, true, &mut budget, &body_of) {
            run_passes(LATE_CLEANUP, f, &PassCtx { decls, level: lv, attrs: attrs(fid) });
        }
        if allow_o3_few && (budget.few_added > 0 || !budget.few_copies.is_empty()) {
            updated.lock().unwrap().push((
                fid,
                LateFewState {
                    few_added: budget.few_added,
                    few_copies: budget.few_copies,
                },
            ));
        }
    };
    let threads = forge_ir::threads::limit().min(work.len() / 8 + 1);
    if threads <= 1 {
        work.into_iter().for_each(one);
    } else {
        let slots: Vec<_> = work.into_iter().map(|w| Mutex::new(Some(w))).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        forge_ir::threads::run(threads, || {
            loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(slot) = slots.get(i) else { break };
                one(slot.lock().unwrap().take().unwrap());
            }
        });
    }
    if allow_o3_few {
        for (fid, st) in updated.into_inner().unwrap() {
            late_few_state[fid.index()] = st;
        }
    }
}

/// Largest function whose body [`grow_on_stack`] copies: `finish_grow` with
/// what it inlines costs about 60, `RawVec::reserve` 30.
const GROW_MAX: usize = 120;
/// Largest function it copies them into, in instructions. A larger one does
/// more per buffer than the allocator, and each attempt runs a few passes
/// over all of it (without the limit, 5% of the compile time of this crate,
/// nearly all of it in functions of 2,000 to 14,000 instructions).
const GROW_CALLER: usize = 2000;
/// What it copies into one function, at most: six growth sites.
const GROW_TOTAL: usize = 800;
/// Growth functions within growth functions (`VecDeque::grow`, `grow_one`,
/// `grow_amortized`, `finish_grow`).
const GROW_DEPTH: u8 = 4;
/// What follows the copies: the header leaves the memory, and the result of
/// the growth functions (a tag with a pointer or an error) is taken apart.
const GROW_CLEANUP: &[&str] =
    &["cfg_simplify", "sroa", "instcombine", "cse", "jump_thread", "sroa", "instcombine", "cse", "dce", "cfg_simplify"];

/// Keeps the first bytes of small growable buffers on the stack (see
/// [`crate::growbuf`]) in the functions where that needs the bodies of the
/// growth functions: a buffer made in a loop, or by a function that is
/// called from one, dropped by the same function, and whose header only
/// growth functions and drops take the address of. The copies are made in a
/// copy of the function that replaces it only when every reallocation they
/// brought was promoted. A member of a recursive family keeps its frame
/// as it is. Returns the functions that changed.
fn grow_on_stack<'a>(
    m: &mut Module,
    level: OptLevel,
    info: ModInfo,
    attrs: &(dyn Fn(FuncId) -> Option<crate::fnattr::AttrView<'a>> + Sync),
) -> Vec<FuncId> {
    use crate::growbuf::Takes;
    use crate::heapfwd::callee_is;
    if crate::options().disabled.iter().any(|d| d == "growbuf") {
        return Vec::new();
    }
    let decls = &m.decls;
    let named = |name: &str| (0..decls.funcs.len()).map(FuncId::new).find(|&g| callee_is(decls, g, name));
    let (Some(realloc), Some(dealloc)) = (named("__rust_realloc"), named("__rust_dealloc")) else {
        return Vec::new();
    };
    // Bodies that can be copied, and the functions each of them calls.
    // `noinline` ones too: `RawVec::grow_one` and `VecDeque::grow` are, and
    // nothing else tells them from a user's. Never one with a guaranteed tail
    // call: in a copy, the rest of the caller follows it.
    let small = forge_ir::threads::par_map(m.bodies.len(), 64, |i| {
        let (g, b) = (FuncId::new(i), m.bodies[i].as_ref()?);
        let d = decls.func(g);
        if b.layout.len() > GROW_MAX || d.linkage == Linkage::Weak || d.noreturn {
            return None;
        }
        let calls: SmallVec<[FuncId; 4]> = direct_callees(b).collect();
        (!calls.is_empty()
            && b.sig.variadic_from.is_none()
            && b.sig == d.sig
            && b.entry_block().is_some()
            && inline_cost(b) <= GROW_MAX
            && !crate::util::may_have_loops(b)
            && !b.layout_insts().any(|(_, i)| crate::util::is_musttail_call(b, decls, i)))
        .then_some((g, calls))
    });
    let small: Vec<(FuncId, SmallVec<[FuncId; 4]>)> = small.into_iter().flatten().collect();
    let mut takes: FxHashMap<FuncId, Takes> = FxHashMap::default();
    for _ in 0..GROW_DEPTH {
        for (g, calls) in &small {
            if calls.iter().any(|c| *c == realloc || takes.get(c) == Some(&Takes::Grows)) {
                takes.insert(*g, Takes::Grows);
            }
        }
    }
    if takes.is_empty() {
        return Vec::new();
    }
    for (g, calls) in &small {
        if calls.contains(&dealloc) {
            takes.entry(*g).or_insert(Takes::Copies);
        }
    }
    // Specialization can append functions and redirect calls. Rebuild the
    // graph facts growbuf needs only when there are growth sites to inspect.
    let (family, family_size, loop_called) = if decls.funcs.len() == info.family.len() {
        (info.family, info.family_size, info.loop_called)
    } else {
        let mut succ = vec![Vec::new(); decls.funcs.len()];
        let mut sizes = vec![0; decls.funcs.len()];
        for (id, body) in m.defined_funcs() {
            sizes[id.index()] = code_insts(body);
            let edges = &mut succ[id.index()];
            edges.extend(body.layout_insts().filter_map(|(_, i)| {
                let (g, _) = inline_target(body, i, decls)?;
                m.bodies[g.index()].as_ref().map(|_| g)
            }));
            edges.sort_unstable();
            edges.dedup();
        }
        let ctx = call_context(m, level, &succ, &sizes, &BitSet::new(0));
        (ctx.family, ctx.family_size, ctx.loop_called)
    };
    let wanted: Vec<bool> = forge_ir::threads::par_map(m.bodies.len(), 64, |i| {
        m.bodies[i].as_ref().is_some_and(|f| {
            family_size[family[i] as usize] <= 1
                && f.opt_size == OptSize::None
                && !f.slots.is_empty()
                && f.pgo_entry_count != Some(0)
                && f.layout_insts().count() <= GROW_CALLER
                && crate::capped(level, f) >= OptLevel::O2
                && direct_callees(f).any(|g| takes.get(&g) == Some(&Takes::Grows))
                && !direct_callees(f).any(|g| g.index() == i)
        })
    });
    // The bodies as they are now, whatever becomes of them below.
    let bodies: FxHashMap<FuncId, Function> =
        takes.keys().map(|&g| (g, m.bodies[g.index()].as_deref().unwrap().clone())).collect();
    let work: Vec<(FuncId, &mut Function)> = m
        .bodies
        .iter_mut()
        .enumerate()
        .filter(|(i, _)| wanted[*i])
        .map(|(i, b)| (FuncId::new(i), b.as_deref_mut().unwrap()))
        .collect();
    let changed = Mutex::new(Vec::new());
    let one = |(fid, f): (FuncId, &mut Function)| {
        let cx = PassCtx { decls, level: crate::capped(level, f), attrs: attrs(fid) };
        let site = |g: FuncId| (g != fid).then(|| takes.get(&g).copied()).flatten();
        let ana = (!loop_called.contains(fid.index()) && crate::util::may_have_loops(f)).then(|| crate::util::analyses_loops(f));
        let hot = |b: Block| match &ana {
            Some(a) => a.li().loop_depth(b) > 0,
            None => loop_called.contains(fid.index()),
        };
        let headers = crate::growbuf::header_sites(f, decls, &site, &hot);
        drop(ana);
        if headers.is_empty() {
            return;
        }
        let body_of = |g: FuncId| (g != fid).then(|| Some((bodies.get(&g)?, takes[&g]))).flatten();
        let all: Vec<Inst> = headers.iter().flat_map(|h| h.1.iter().copied()).collect();
        let mut kept = false;
        if let Some(g) = grown_copy(f, fid, &cx, &all, &body_of) {
            *f = g;
            kept = true;
        } else if headers.len() > 1 {
            // One header at a time: one of them may leave after all.
            for (_, calls) in &headers {
                if let Some(g) = grown_copy(f, fid, &cx, calls, &body_of) {
                    *f = g;
                    kept = true;
                }
            }
        }
        if kept {
            if crate::options().print_after.as_deref().is_some_and(|p| p == "growbuf" || p == "all")
                && crate::options().prints(&f.name)
            {
                eprintln!("; after growbuf\n{}", forge_ir::print::function_to_string(f, Some(decls)));
            }
            changed.lock().unwrap().push(fid);
        }
    };
    let threads = forge_ir::threads::limit().min(work.len() / 8 + 1);
    if threads <= 1 {
        work.into_iter().for_each(one);
    } else {
        let slots: Vec<_> = work.into_iter().map(|w| Mutex::new(Some(w))).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        forge_ir::threads::run(threads, || {
            loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(slot) = slots.get(i) else { break };
                one(slot.lock().unwrap().take().unwrap());
            }
        });
    }
    changed.into_inner().unwrap()
}

/// `f` with the bodies of `calls` and of the growth functions within them,
/// if every reallocation this brings can start on the stack.
fn grown_copy<'a>(
    f: &Function,
    fid: FuncId,
    cx: &PassCtx,
    calls: &[Inst],
    body_of: &dyn Fn(FuncId) -> Option<(&'a Function, crate::growbuf::Takes)>,
) -> Option<Function> {
    let decls = cx.decls;
    let caller = decls.func(fid);
    let before = crate::growbuf::reallocations(f, decls).count();
    let mut f = f.clone();
    let mut terminate_pads = TerminatePadCache::for_function(&f, decls);
    let mut spent = 0;
    // Blocks to look at, and how deep they are in the copied functions.
    let mut work: Vec<(Block, u8)> = f.layout.iter().map(|&b| (b, 0)).collect();
    while let Some((b, depth)) = work.pop() {
        let pick = f.block_insts(b).iter().enumerate().find_map(|(pos, &i)| {
            let InstData::Call { callee, args } = *f.inst(i) else { return None };
            let (body, takes) = body_of(callee)?;
            let wanted = if depth == 0 { calls.contains(&i) } else { takes == crate::growbuf::Takes::Grows };
            wanted.then_some((pos, i, callee, args, body))
        });
        let Some((pos, call, callee, args, body)) = pick else { continue };
        spent += inline_cost(body);
        if spent > GROW_TOTAL
            || depth > GROW_DEPTH
            || terminate_pads.is_committed(b)
            || !target_features_compatible(caller, &f, decls.func(callee), body, decls)
            || !call_matches_signature(&f, call, args, &body.sig)
            || catches_in_pad(&f, b, body, decls)
        {
            return None;
        }
        let (blocks, cont) = inline_call_ex(&mut f, b, pos, call, body, None, Some(decls), Some(&mut terminate_pads));
        if decls.func(callee).cold {
            // The call no longer says it.
            blocks.iter().for_each(|x| f.blocks[x.index()].cold = true);
        }
        let at = f.layout.iter().position(|&x| x == b).unwrap() + 1;
        f.layout.splice(at..at, blocks.iter().copied().chain([cont]));
        work.push((cont, depth));
        work.extend(blocks.iter().map(|&nb| (nb, depth + 1)));
    }
    if decls.unwind {
        forge_ir::unwind::split_unwind_edges(&mut f);
    }
    run_passes(GROW_CLEANUP, &mut f, cx);
    let (promoted, left) = crate::growbuf::promote(&mut f, cx);
    if promoted == 0 || left > before {
        return None;
    }
    run_passes(GROW_CLEANUP, &mut f, cx);
    Some(f)
}

/// With MSVC C++ EH ([`ModuleDecls::msvc_eh`]), a body that catches is not
/// copied into code that only an unwind edge reaches: inside cleanup code,
/// its catch would need a catch funclet within a cleanup funclet, which
/// `forge_codegen::wineh` does not build. Its own frame catches there.
fn catches_in_pad(f: &Function, b: Block, body: &Function, decls: &ModuleDecls) -> bool {
    decls.msvc_eh && forge_ir::unwind::catches(body) && forge_ir::unwind::cleanup_blocks(f).get(b.index()).copied().unwrap_or(false)
}

/// Does code read the exception that the landing pad `pad` produces (as
/// `catch_unwind` does), directly or through the block parameters it is
/// passed to? An unknown pad (one without a `landingpad`) is treated as
/// reading it.
fn reads_exception(f: &Function, pad: Block) -> bool {
    let Some(e) = f.block_insts(pad).iter().find(|&&i| matches!(*f.inst(i), InstData::LandingPad)).map(|&i| f.first_result(i)) else {
        return true;
    };
    // Every use of `e` (or a block parameter it flows into) is dominated by its
    // definition, so it must be reachable from `pad`.
    let mut reach = Vec::new();
    let mut seen = FxHashSet::default();
    let mut stack = vec![pad];
    while let Some(b) = stack.pop() {
        if seen.insert(b) {
            reach.push(b);
            stack.extend(f.successors(b));
        }
    }
    let mut held = vec![e];
    let mut k = 0;
    while k < held.len() {
        let v = held[k];
        k += 1;
        for &b in &reach {
            for &i in f.block_insts(b) {
                let mut args: SmallVec<[Value; 4]> = SmallVec::new();
                f.for_each_arg(i, |a| args.push(f.resolve(a)));
                f.for_each_dest(i, |d| {
                    for (&p, &a) in f.block_params(d.block).iter().zip(f.list(d.args)) {
                        let a = f.resolve(a);
                        if let Some(j) = args.iter().position(|&x| x == a) {
                            args.swap_remove(j);
                        }
                        if a == v && !held.contains(&p) {
                            held.push(p);
                        }
                    }
                });
                if args.contains(&v) {
                    return true;
                }
            }
        }
    }
    false
}

fn is_resume(f: &Function, decls: &ModuleDecls, inst: Inst) -> bool {
    matches!(*f.inst(inst), InstData::Call { callee, .. } if forge_ir::unwind::is_resume_name(&decls.func(callee).name))
}

/// Can `body` be copied into `f` at the call that ends block `b`, as far
/// as unwinding is concerned? Its landing pads need the personality
/// routine of `f`'s ([`Function::eh_compatible`]). And under a call whose
/// pad catches and reads the selector, a cleanup of a personality other
/// than Rust's must resume by jumping to that pad with its selector
/// (`cfg_simplify::chain_resumes`; the unwinder would enter the same
/// cleanup again): `_Unwind_Resume` has no selector, the body needs
/// `__forge_eh_resume` for that.
fn eh_inlinable(f: &Function, b: Block, body: &Function, decls: &ModuleDecls) -> bool {
    if !f.eh_compatible(body) {
        return false;
    }
    if f.personality() == Personality::Rust || body.eh.is_none() {
        return true;
    }
    let Some(InstData::Invoke { unwind, action, .. }) = f.terminator(b).map(|t| *f.inst(t)) else { return true };
    let selector_pad = f
        .block_insts(unwind.block)
        .iter()
        .any(|&i| matches!(f.inst(i), InstData::LandingPad) && f.num_results(i) == 2);
    action == ACTION_CLEANUP
        || !selector_pad
        || !body.layout_insts().any(|(_, i)| {
            matches!(*body.inst(i), InstData::Call { callee, .. } if decls.func(callee).name == "_Unwind_Resume")
        })
}

fn normal_successors(f: &Function, b: Block) -> SmallVec<[Block; 2]> {
    match f.terminator(b).map(|t| *f.inst(t)) {
        Some(InstData::Invoke { normal, .. }) => smallvec::smallvec![normal.block],
        _ => f.successors(b),
    }
}

/// If the handler of catch pad `pad` cannot continue (it neither returns,
/// resumes, nor joins non-dead-end code reached from outside the handler),
/// returns the blocks normally reachable from `pad`. Mirrors
/// `forge_codegen::wineh::handler_continues` after `split_unwind_edges`:
/// sibling unwind edges into `pad` become joins into `pad` (minus its
/// `landingpad`) unless every block reachable from `pad` is a dead end.
fn handler_region_if_not_continuing(f: &Function, decls: &ModuleDecls, pad: Block) -> Option<FxHashSet<Block>> {
    let mut seen = FxHashSet::default();
    let mut stack = vec![pad];
    while let Some(b) = stack.pop() {
        if !seen.insert(b) {
            continue;
        }
        // Every block reachable from `pad` must be a dead end (no return,
        // invoke, resume, or nested landingpad, and must have a terminator):
        // once `split_unwind_edges` splits `pad`, sibling unwind edges jump to
        // `pad` minus its `landingpad`, which `wineh::handler_continues` counts
        // as a join unless `pad` itself is a dead end (and dead ends are closed
        // under successors).
        if f.terminator(b).is_none()
            || f.block_insts(b).iter().any(|&i| {
                matches!(*f.inst(i), InstData::Return { .. } | InstData::Invoke { .. })
                    || (b != pad && matches!(*f.inst(i), InstData::LandingPad))
                    || is_resume(f, decls, i)
            })
        {
            return None;
        }
        stack.extend(f.successors(b));
    }
    Some(seen)
}

/// Per-function cache for MSVC terminate-pad checks during inlining.
#[derive(Default)]
struct TerminatePadCache {
    pads: FxHashMap<Block, Option<Vec<Block>>>,
    /// Blocks in the normal-reachable region of any cached terminate pad;
    /// inlining into one of them invalidates the cache.
    watched: FxHashSet<Block>,
    /// Handler region blocks of any terminate pad already committed to keep an
    /// inlined cleanup unpromoted; inlining into these cold blocks is refused
    /// for the rest of the function so a later inline cannot retroactively
    /// break the committed IR.
    committed: FxHashSet<Block>,
}

impl TerminatePadCache {
    /// Seeds `committed` with the handler region of any terminate pad already
    /// targeted by a non-resume catching invoke in cleanup code (e.g. left by
    /// an earlier inlining pass before `inline_tiny`).
    fn for_function(f: &Function, decls: &ModuleDecls) -> Self {
        let mut cache = Self::default();
        if !decls.msvc_eh || !f.has_invoke() {
            return cache;
        }
        let mut cleanup = FxHashSet::default();
        let mut stack: Vec<Block> = f
            .layout
            .iter()
            .filter_map(|&b| match f.terminator(b).map(|t| *f.inst(t)) {
                Some(InstData::Invoke { unwind, action: ACTION_CLEANUP, .. }) => Some(unwind.block),
                _ => None,
            })
            .collect();
        while let Some(b) = stack.pop() {
            if cleanup.insert(b) {
                stack.extend(normal_successors(f, b));
            }
        }
        for &b in &cleanup {
            let Some(t) = f.terminator(b) else { continue };
            let InstData::Invoke { unwind, action, .. } = *f.inst(t) else { continue };
            if action == ACTION_CLEANUP {
                continue;
            }
            if f.invoking_call(b).is_some_and(|c| is_resume(f, decls, c)) {
                continue;
            }
            if let Some(region) = handler_region_if_not_continuing(f, decls, unwind.block) {
                cache.committed.extend(region);
            }
        }
        cache
    }

    fn is_committed(&self, b: Block) -> bool {
        self.committed.contains(&b)
    }

    fn on_inline(&mut self, b: Block) {
        if !self.watched.is_empty() && self.watched.contains(&b) {
            self.pads.clear();
            self.watched.clear();
        }
    }

    /// With MSVC C++ EH, is `pad` a terminate pad (`catch (...)` that neither
    /// reads the exception nor can continue)? Matches `forge_codegen::wineh`.
    fn is_terminate_pad(&mut self, f: &Function, decls: &ModuleDecls, pad: Block) -> bool {
        if let Some(entry) = self.pads.get(&pad) {
            return entry.is_some();
        }
        let region = handler_region_if_not_continuing(f, decls, pad)
            .filter(|_| !reads_exception(f, pad))
            .map(|seen| {
                self.watched.extend(seen.iter().copied());
                seen.into_iter().collect::<Vec<_>>()
            });
        let res = region.is_some();
        self.pads.insert(pad, region);
        res
    }

    fn commit(&mut self, pad: Block) {
        if let Some(Some(region)) = self.pads.get(&pad) {
            self.committed.extend(region.iter().copied());
        }
    }
}

struct LateInlineBudget {
    max_caller_size: Option<usize>,
    few_budget: usize,
    few_added: usize,
    few_max_copies: u8,
    few_copies: SmallVec<[(FuncId, u8); 4]>,
    in_pad: Vec<bool>,
}

impl LateInlineBudget {
    fn few_copies_of(&self, g: FuncId) -> u8 {
        self.few_copies.iter().find(|&&(id, _)| id == g).map_or(0, |&(_, n)| n)
    }

    fn record_few(&mut self, g: FuncId, cost: usize) {
        self.few_added = self.few_added.saturating_add(cost);
        if let Some((_, n)) = self.few_copies.iter_mut().find(|(id, _)| *id == g) {
            *n = n.saturating_add(1);
        } else {
            self.few_copies.push((g, 1));
        }
    }
}

/// Prospective budgeted variant of [`inline_calls_of`] used by [`inline_late_calls`]
/// so Wave 24.1 few-site closures enforce exact per-callee copy counts, cumulative
/// per-caller budget, cleanup-pad exclusion, and non-overshooting caller size.
#[allow(clippy::too_many_arguments)]
fn inline_calls_of_budgeted<'a>(
    f: &mut Function,
    fid: FuncId,
    decls: &ModuleDecls,
    max_depth: u8,
    skip_cold: bool,
    loops: bool,
    budget: &mut LateInlineBudget,
    body_of: &dyn Fn(FuncId, bool) -> Option<(&'a Function, usize, bool)>,
) -> bool {
    let caller_decl = decls.func(fid);
    if !direct_callees(f).any(|g| {
        body_of(g, loops).is_some_and(|(body, _, _)| target_features_compatible(caller_decl, f, decls.func(g), body, decls))
    }) {
        return false;
    }
    let mut caller_size = budget.max_caller_size.map(|_| inline_cost(f)).unwrap_or(0);
    let mut in_loop: Vec<bool> = if loops && crate::util::may_have_loops(f) {
        let ana = crate::util::analyses_loops(f);
        (0..f.blocks.len()).map(|b| ana.li().loop_depth(Block::new(b)) > 0).collect()
    } else {
        Vec::new()
    };
    let mut after: FxHashMap<Block, SmallVec<[Block; 4]>> = FxHashMap::default();
    let mut terminate_pads = TerminatePadCache::for_function(f, decls);
    let mut work: Vec<(Block, u8)> = f.layout.iter().rev().map(|&b| (b, 0)).collect();
    let mut count = 0usize;
    while let Some((b, depth)) = work.pop() {
        if budget.max_caller_size.is_some_and(|limit| caller_size >= limit) {
            break;
        }
        if terminate_pads.is_committed(b) {
            continue;
        }
        if skip_cold
            && (is_cold_block(f, b, decls)
                || f.pgo_entry_count == Some(0)
                || (crate::pgo::has_hot_pgo(f)
                    && f.pgo_block_counts
                        .get(b.index())
                        .copied()
                        .unwrap_or(crate::pgo::PGO_COUNT_UNKNOWN)
                        == 0))
        {
            continue;
        }
        let looped = in_loop.get(b.index()).copied().unwrap_or(false);
        let pad = budget.in_pad.get(b.index()).copied().unwrap_or(false);
        let pick = f.block_insts(b).iter().enumerate().find_map(|(pos, &i)| match *f.inst(i) {
            InstData::Call { callee, args } => {
                body_of(callee, looped)
                    .filter(|&(body, body_cost, is_few)| {
                        if budget.max_caller_size.is_some_and(|limit| caller_size.saturating_add(body_cost) > limit) {
                            return false;
                        }
                        if is_few
                            && (pad
                                || budget.few_copies_of(callee) >= budget.few_max_copies
                                || budget.few_added.saturating_add(body_cost) > budget.few_budget)
                        {
                            return false;
                        }
                        target_features_compatible(caller_decl, f, decls.func(callee), body, decls)
                            && call_matches_signature(f, i, args, &body.sig)
                            && !catches_in_pad(f, b, body, decls)
                    })
                    .map(|(body, body_cost, is_few)| (pos, i, callee, body, body_cost, is_few))
            }
            _ => None,
        });
        let Some((pos, call, callee, body, body_cost, is_few)) = pick else { continue };
        let (mut blocks, cont) = inline_call_ex(f, b, pos, call, body, None, Some(decls), Some(&mut terminate_pads));
        if budget.max_caller_size.is_some() {
            caller_size = caller_size.saturating_add(body_cost);
        }
        if is_few {
            budget.record_few(callee, body_cost);
        }
        if !in_loop.is_empty() {
            in_loop.resize(f.blocks.len(), looped);
        }
        if !budget.in_pad.is_empty() {
            budget.in_pad.resize(f.blocks.len(), pad);
        }
        work.push((cont, depth));
        if depth < max_depth {
            work.extend(blocks.iter().rev().map(|&nb| (nb, depth + 1)));
        }
        blocks.push(cont);
        after.entry(b).or_default().extend(blocks);
        count += 1;
        if count > 10_000 {
            break;
        }
    }
    if count == 0 {
        return false;
    }
    let mut layout = Vec::with_capacity(f.blocks.len());
    let mut stack: Vec<Block> = Vec::new();
    for &b in f.layout.iter() {
        stack.push(b);
        while let Some(x) = stack.pop() {
            layout.push(x);
            if let Some(list) = after.get(&x) {
                stack.extend(list.iter().rev().copied());
            }
        }
    }
    f.layout = layout;
    if decls.unwind {
        forge_ir::unwind::split_unwind_edges(f);
    }
    true
}

/// Inlines every call in `f` of a function `body_of` gives a body for (and,
/// up to `max_depth` levels, such calls in the inlined bodies), except in
/// cold blocks when `skip_cold` and in blocks whose profile count is below
/// `min_count`. A body the first round would refuse ([`inline_body_eligible`],
/// [`target_features_compatible`]) stays a call. Returns whether `f` changed.
#[allow(clippy::too_many_arguments)]
fn inline_calls_of<'a>(
    f: &mut Function,
    fid: FuncId,
    decls: &ModuleDecls,
    max_depth: u8,
    skip_cold: bool,
    loops: bool,
    max_caller_size: Option<usize>,
    min_count: Option<u64>,
    body_of: &dyn Fn(FuncId, bool) -> Option<&'a Function>,
) -> bool {
    inline_picked_calls(f, fid, decls, max_depth, skip_cold, loops, max_caller_size, min_count, &|_, g, looped| {
        body_of(g, looped).filter(|body| inline_body_eligible(decls.func(g), body))
    })
}

/// Like [`inline_calls_of`], but `body_of` selects individual calls and checks
/// body eligibility itself. Dead-buffer elimination can copy growth helpers
/// marked `noinline` when it removes the allocation.
#[allow(clippy::too_many_arguments)]
pub(crate) fn inline_picked_calls<'a>(
    f: &mut Function,
    fid: FuncId,
    decls: &ModuleDecls,
    max_depth: u8,
    skip_cold: bool,
    loops: bool,
    max_caller_size: Option<usize>,
    min_count: Option<u64>,
    body_of: &dyn Fn(Inst, FuncId, bool) -> Option<&'a Function>,
) -> bool {
    let caller_decl = decls.func(fid);
    if !f.layout_insts().any(|(_, i)| match *f.inst(i) {
        InstData::Call { callee: g, .. } => {
            body_of(i, g, loops).is_some_and(|body| target_features_compatible(caller_decl, f, decls.func(g), body, decls))
        }
        _ => false,
    }) {
        return false;
    }
    let mut expansion = 0;
    let mut caller_size = max_caller_size.map(|_| inline_cost(f)).unwrap_or(0);
    // Which blocks are in a loop of `f`, when the caller asks (`loops`).
    let mut in_loop: Vec<bool> = if loops && crate::util::may_have_loops(f) {
        let ana = crate::util::analyses_loops(f);
        (0..f.blocks.len()).map(|b| ana.li().loop_depth(Block::new(b)) > 0).collect()
    } else {
        Vec::new()
    };
    let mut after: FxHashMap<Block, SmallVec<[Block; 4]>> = FxHashMap::default();
    let mut terminate_pads = TerminatePadCache::for_function(f, decls);
    let mut work: Vec<(Block, u8)> = f.layout.iter().rev().map(|&b| (b, 0)).collect();
    let mut count = 0usize;
    while let Some((b, depth)) = work.pop() {
        if max_caller_size.is_some_and(|limit| caller_size >= limit) {
            break;
        }
        if terminate_pads.is_committed(b) {
            continue;
        }
        if skip_cold
            && (is_cold_block(f, b, decls)
                || f.pgo_entry_count == Some(0)
                || (crate::pgo::has_hot_pgo(f)
                    && f.pgo_block_counts
                        .get(b.index())
                        .copied()
                        .unwrap_or(crate::pgo::PGO_COUNT_UNKNOWN)
                        == 0))
        {
            continue;
        }
        if let Some(min) = min_count {
            let c = f.pgo_block_counts.get(b.index()).copied().unwrap_or(crate::pgo::PGO_COUNT_UNKNOWN);
            if c == crate::pgo::PGO_COUNT_UNKNOWN || c < min {
                continue;
            }
        }
        let looped = in_loop.get(b.index()).copied().unwrap_or(false);
        let pick = f.block_insts(b).iter().enumerate().find_map(|(pos, &i)| match *f.inst(i) {
            InstData::Call { callee, args } => {
                body_of(i, callee, looped)
                    .filter(|body| {
                        (decls.func(callee).inline != InlineHint::Always
                            || fits_expansion(expansion, body))
                            && target_features_compatible(
                                caller_decl,
                                f,
                                decls.func(callee),
                                body,
                                decls,
                            )
                            && call_matches_signature(f, i, args, &body.sig)
                            && !catches_in_pad(f, b, body, decls)
                            && eh_inlinable(f, b, body, decls)
                    })
                    .map(|body| (pos, i, body))
            }
            _ => None,
        });
        let Some((pos, call, body)) = pick else { continue };
        if let InstData::Call { callee, .. } = *f.inst(call)
            && decls.func(callee).inline == InlineHint::Always
        {
            expansion += expansion_nodes(body);
        }
        let body_cost = if max_caller_size.is_some() { inline_cost(body) } else { 0 };
        let (mut blocks, cont) = inline_call_ex(f, b, pos, call, body, None, Some(decls), Some(&mut terminate_pads));
        if max_caller_size.is_some() {
            caller_size = caller_size.saturating_add(body_cost);
        }
        if !in_loop.is_empty() {
            // The body runs as often as its call did.
            in_loop.resize(f.blocks.len(), looped);
        }
        work.push((cont, depth));
        if depth < max_depth {
            work.extend(blocks.iter().rev().map(|&nb| (nb, depth + 1)));
        }
        blocks.push(cont);
        after.entry(b).or_default().extend(blocks);
        count += 1;
        if count > 10_000 {
            break;
        }
    }
    if count == 0 {
        return false;
    }
    // Inlined blocks follow their call site.
    let mut layout = Vec::with_capacity(f.blocks.len());
    let mut stack: Vec<Block> = Vec::new();
    for &b in f.layout.iter() {
        stack.push(b);
        while let Some(x) = stack.pop() {
            layout.push(x);
            if let Some(list) = after.get(&x) {
                stack.extend(list.iter().rev().copied());
            }
        }
    }
    f.layout = layout;
    if decls.unwind {
        chain_inlined_resumes(f, decls);
        forge_ir::unwind::split_unwind_edges(f);
    }
    true
}

/// After inlining into a function whose personality is not Rust's: the
/// resumes of the copied cleanups that now unwind to a pad of this frame
/// that catches become jumps there (see [`eh_inlinable`]). Not optional:
/// `__gxx_personality_v0` would land in the same cleanup again, forever
/// (the verifier rejects what is left).
fn chain_inlined_resumes(f: &mut Function, decls: &ModuleDecls) {
    if f.personality() != Personality::Rust && f.has_invoke() {
        crate::cfg_simplify::chain_resumes_with(f, decls);
    }
}

/// All the inlining `OptLevel::O0` does, as LLVM's always-inliner at
/// `-O0`: every call of an [`InlineHint::Always`] function takes its
/// unoptimized body (callees first, so a body carries the ones it calls).
/// `wasm-bindgen` reads the descriptor of a `#[inline(always)]` helper
/// only in the function it is inlined into. A call within a recursive
/// cycle or beyond the expansion limits stays out of line.
///
/// A local function whose every call took its body goes, as LLVM's
/// always-inliner removes it (see [`remove_inlined_bodies`]): the module
/// does not carry both the copies and the original.
///
/// Returns whether any call took a body (when none did, the module is
/// left as it was).
pub fn inline_always(m: &mut Module) -> bool {
    let nf = m.decls.funcs.len();
    m.bodies.resize_with(nf, || None);
    let always: Vec<bool> = (0..nf)
        .map(|i| {
            let d = &m.decls.funcs[i];
            d.inline == InlineHint::Always && m.bodies[i].as_ref().is_some_and(|b| inline_body_eligible(d, b))
        })
        .collect();
    if !always.contains(&true) {
        return false;
    }
    let succ: Vec<Vec<FuncId>> = (0..nf)
        .map(|i| match &m.bodies[i] {
            Some(b) if always[i] => {
                let mut s: Vec<FuncId> = direct_callees(b).filter(|g| always[g.index()]).collect();
                s.sort_unstable();
                s.dedup();
                s
            }
            _ => Vec::new(),
        })
        .collect();
    let family = sccs(nf, &succ);
    let mut family_size = vec![0u32; nf];
    for &c in &family {
        family_size[c as usize] += 1;
    }
    let target: Vec<bool> = (0..nf)
        .map(|i| always[i] && family_size[family[i] as usize] == 1 && !succ[i].contains(&FuncId::new(i)))
        .collect();
    // Callees before their callers.
    let mut order: Vec<usize> = Vec::new();
    let mut seen = vec![false; nf];
    for root in (0..nf).filter(|&i| target[i]) {
        if seen[root] {
            continue;
        }
        seen[root] = true;
        let mut stack = vec![(root, 0usize)];
        while let Some((f, k)) = stack.pop() {
            if let Some(&g) = succ[f].get(k) {
                stack.push((f, k + 1));
                if target[g.index()] && !seen[g.index()] {
                    seen[g.index()] = true;
                    stack.push((g.index(), 0));
                }
            } else {
                order.push(f);
            }
        }
    }
    // A non-target body with no reference to a target cannot inline
    // anything or keep any target alive. Inspect it only once. Revisit
    // the others after inlining, when their references may have changed.
    let callers = order.len();
    order.extend((0..nf).filter(|&i| {
        !target[i] && m.bodies[i].as_ref().is_some_and(|f| referenced_funcs(f).any(|g| target[g.index()]))
    }));
    let mut inlined = false;
    let mut depths = vec![0u8; nf];
    'caller: for &i in &order {
        // Count every copy of the already expanded callees before cloning.
        // Machine cost misses cheap jumps and constants at O0. Depth also
        // bounds the number of intermediate copies kept along a long chain.
        let Some(f) = &m.bodies[i] else { continue };
        let mut growth = 0;
        let mut depth = 0;
        for g in direct_callees(f).filter(|g| target[g.index()]) {
            let body = m.bodies[g.index()].as_ref().unwrap();
            growth += expansion_nodes(body);
            depth = depth.max(depths[g.index()] + 1);
            if growth > O1_MAX_CALLER_SIZE || depth > 32 {
                continue 'caller;
            }
        }
        let mut f = m.bodies[i].take().unwrap();
        let bodies = &m.bodies;
        if inline_calls_of(&mut f, FuncId::new(i), &m.decls, 0, false, false, None, None, &|g, _| {
            if target[g.index()] { bodies[g.index()].as_deref() } else { None }
        }) {
            // Unoptimized code keeps every variable in a place of its own,
            // as without inlining (rustc gives `-O0` no lifetime markers).
            crate::util::drop_lifetimes_where(&mut f, |_| true);
            // With MSVC C++ EH, inlining a cleanup under a non-terminate catch
            // pad promotes the cleanup to a catch handler whose `_Unwind_Resume`
            // targets the outer pad; `wineh` rejects a catch handler that
            // resumes, so chain those resumes into jumps even at O0.
            if m.decls.msvc_eh && m.decls.unwind {
                let cx = PassCtx { decls: &m.decls, level: OptLevel::O0, attrs: None };
                crate::cfg_simplify::chain_resumes(&mut f, &cx);
            }
            depths[i] = depth;
            inlined = true;
        }
        m.bodies[i] = Some(f);
    }
    if inlined {
        remove_inlined_bodies(m, &target, &order[callers..]);
    }
    inlined
}

fn referenced_funcs(f: &Function) -> impl Iterator<Item = FuncId> + '_ {
    f.layout_insts().filter_map(move |(_, i)| match *f.inst(i) {
        InstData::Call { callee: g, .. } | InstData::SymbolAddr { sym: Symbol::Func(g), .. } => Some(g),
        _ => None,
    })
}

/// Removes the bodies of the `inlined` functions (the ones
/// [`inline_always`] copied into their callers) that nothing references
/// any more. Each of them would be compiled once more for no caller: in a
/// debug build of `aho-corasick` they were three quarters of the code.
///
/// Nothing else goes, reached or not (`O0` removes no function and no
/// data object of its own). So an inlined function stays when another
/// object can name it, when it is the personality routine, and when a
/// body that stays (any function that is not one of them, or one of them
/// that stays) or a data object still references it: a call that kept
/// its callee (other target features, another signature), or its address.
fn remove_inlined_bodies(m: &mut Module, inlined: &[bool], callers: &[usize]) {
    let nf = m.decls.funcs.len();
    let mut live = BitSet::new(nf);
    let mut work: Vec<usize> = Vec::new();
    let mut keep = |g: FuncId, work: &mut Vec<usize>| {
        if inlined[g.index()] && live.insert(g.index()) {
            work.push(g.index());
        }
    };
    for (i, d) in m.decls.funcs.iter().enumerate() {
        // (The members of a group with a key stay together.)
        if d.is_root() || d.comdat.is_some() {
            keep(FuncId::new(i), &mut work);
        }
    }
    if let Some(p) = m.decls.personality.or_else(|| m.decls.func_by_name("rust_eh_personality")) {
        keep(p, &mut work);
    }
    for d in &m.decls.datas {
        for r in &d.relocs {
            if let Symbol::Func(g) = r.target {
                keep(g, &mut work);
            }
        }
    }
    for &i in callers {
        for g in referenced_funcs(m.bodies[i].as_ref().unwrap()) {
            keep(g, &mut work);
        }
    }
    while let Some(i) = work.pop() {
        if let Some(f) = &m.bodies[i] {
            for g in referenced_funcs(f) {
                keep(g, &mut work);
            }
        }
    }
    let dead: Vec<Box<Function>> = (0..m.bodies.len()).filter(|&i| inlined[i] && !live.contains(i)).filter_map(|i| m.bodies[i].take()).collect();
    free_later(dead);
}

/// The bottom-up worker has finished inlining. Its early passes read the
/// resulting IR, declarations, and the summaries visible to this caller.
/// Recheck the summaries actually queried by the previous evaluation.
fn run_early(body: &mut Function, fid: FuncId, cx: &PassCtx, size: u8, cache: Option<&forge_ir::body_cache::FunctionCache>) -> crate::PassMask {
    let (early, _) = crate::pipeline_indices_sized(cx.level, size);
    let run = |f: &mut Function| crate::run_pass_indices_with_clean(early.iter().copied(), f, cx, 0);
    if body.pgo_entry_count.is_some() || !body.pgo_block_counts.is_empty() {
        return run(body);
    }
    let Some((cache, key)) = cache.and_then(|c| c.key(fid, body, cx.decls).map(|key| (c, key))) else {
        return run(body);
    };
    let facts = |id| {
        cx.attrs.map_or((0u128, false), |a| (a.get(id).map_or(0, |s| s.encode()), a.nounwind(id)))
    };
    // The summaries the passes read, by position in the key (the IDs of
    // the functions are not the key's), as they were then.
    type Queries = Vec<(u32, (u128, bool))>;
    // The late pipeline skips passes known clean when the early pipeline
    // finished. Reconstructing only a subset can rerun a pass and change
    // instruction order on an otherwise identical rebuild.
    if let Some(((queries, clean), saved)) = cache.restore_with_function::<(Queries, crate::PassMask)>(&key)
        && clean.leading_zeros() as usize >= crate::PassMask::BITS as usize - crate::PASSES.len()
        && queries.iter().all(|&(position, before)| matches!(key.symbol(position), Some(Symbol::Func(id)) if facts(id) == before)) {
        let saved = (clean, saved);
        cache.check_hit(&body.name, &saved, || {
            let mut fresh = body.clone();
            (run(&mut fresh), fresh)
        });
        *body = saved.1;
        return clean;
    }
    let (clean, ids) = key.track(|| crate::fnattr::track_queries(|| run(body)));
    let mut queries: Queries = Vec::with_capacity(ids.len());
    for id in ids {
        match key.position(Symbol::Func(id)) {
            Some(position) => queries.push((position, facts(id))),
            // A summary of a function the key does not cover.
            None => key.escape(),
        }
    }
    queries.sort_unstable_by_key(|&(position, _)| position);
    cache.record_with_function(&key, &(queries, clean), body);
    clean
}

/// `call_indirect` of `symbol_addr @f` with a matching signature becomes a
/// direct call (so it can be inlined).
pub fn devirtualize(f: &mut Function, decls: &ModuleDecls) {
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        for k in 0..f.blocks[b.index()].insts.len() {
            let i = f.blocks[b.index()].insts[k];
            if let InstData::CallIndirect { sig, callee, args } = *f.inst(i)
                && let Some(&InstData::SymbolAddr { sym: Symbol::Func(g), offset: 0 }) = f.value_inst_data(callee)
                && g.index() < decls.funcs.len()
                && decls.func(g).sig == f.sigs[sig.index()]
            {
                f.insts[i.index()] = InstData::Call { callee: g, args };
            }
        }
    }
}

/// A call site that runs in at most one call of its function out of
/// `1 << RARE_SHIFT` (as [`rare_blocks`] estimates it) takes callees up
/// to `O2_THRESHOLD` only, the O2 threshold: what an inlined body saves
/// there is that much less often, what it costs in size is the same.
const RARE_SHIFT: u32 = 3;
/// At O1, unhinted callees inline only when very small.
const O1_THRESHOLD: usize = 16;
/// At O1, unhinted acyclic zero-slot leaf helpers (comparators, small slice
/// steps) inline up to this budget without causing transitive inlining.
const O1_LEAF_THRESHOLD: usize = 28;
/// At O1, `#[inline]` callees with loops or several non-cold calls stay capped
/// outside loops and when their stack frame exceeds `O1_HINT_LEAF_MAX_SLOTS`.
const O1_HINT_THRESHOLD: usize = 55;
/// At O1, `#[inline]` callees with small stack frames (`<= O1_HINT_LEAF_MAX_SLOTS`)
/// called inside a loop use the same base budget as hinted leaves (receiving the
/// standard O1 +25% loop bonus on top) so hot loops stop paying a call per
/// element without bloating non-loop callers or caller stack frames.
const O1_HINT_LOOP_THRESHOLD: usize = 95;
/// At O1, acyclic `#[inline]` leaf and single-call helpers (e.g. `core`/`alloc`
/// iterator steps, UTF-8 encoders/decoders, `String::push`, `Vec::push`,
/// `char::is_whitespace`, `precondition_check`) inline up to this hot-cost
/// budget (with total cost capped by `O1_HINT_LEAF_MAX_TOTAL`) so `-O1`
/// eliminates abstraction overhead even with debug assertions enabled.
const O1_HINT_LEAF_THRESHOLD: usize = 95;
const O1_HINT_LEAF_MAX_TOTAL: usize = 160;
/// Maximum stack slot bytes for an O1 `#[inline]` leaf/single-call or loop helper.
const O1_HINT_LEAF_MAX_SLOTS: u32 = 64;
/// Caller growth cap at O1 (for non-`Always` inlines) to bound compile time.
const O1_MAX_CALLER_SIZE: usize = 8_000;

// Machine cost discounts branches and instructions expected to fold. The
// cloner still allocates the IR and per-block analysis state before that
// simplification. Charge those allocations at every always-inline site,
// including copies of already expanded callees and late inlining rounds.
fn expansion_nodes(body: &Function) -> usize {
    body.insts.len() + 8 * body.blocks.len() + 1
}

// A wide dispatcher can call a small branching helper in every arm.
// Blocks already pay for their analysis state in expansion_nodes.
const ALWAYS_INLINE_BUDGET: usize = 64_000;

fn fits_expansion(used: usize, body: &Function) -> bool {
    used + expansion_nodes(body) <= ALWAYS_INLINE_BUDGET
}

const O2_THRESHOLD: usize = 45;
/// Of a callee with more call sites than this, [`InlinePolicy::FewCopies`]
/// takes no more than [`FEW_COPIES_THRESHOLD`] outside loops, unless it is a
/// leaf. Over the 414 objects of swift-format, 4 sites take 97 KB off the
/// program and leave the instructions it runs as they were; 2 sites take 9 KB
/// more for 0.8% more instructions.
const FEW_COPIES_SITES: u32 = 4;
const FEW_COPIES_THRESHOLD: usize = 10;
const O2_NESTED_STACK_THRESHOLD: usize = O2_THRESHOLD * 5 / 2;
/// Outside loops in a very-rare arm (`rare_blocks` tier >= 3, static
/// frequency <= 1/16 - e.g. wide >=16-arm `match` dispatchers like
/// `prost::Message::merge_field` or `serde::Deserialize`), a `single_site`
/// callee is no longer unconditionally exempt once the caller is already
/// non-trivial (`size >= BIG_CALLER` or `caller_slot_bytes >= RARE_SINGLE_CALLER_SLOTS`).
/// Heavy callees (`cost > O3_THRESHOLD`, looping, `slot_bytes >= RARE_SINGLE_CALLEE_SLOTS`,
/// or non-leaf with `cost > O2_THRESHOLD`) are capped to `RARE_SINGLE_THRESHOLD`
/// (or `RARE_SINGLE_HEAVY_THRESHOLD` when looping or stack-heavy), keeping
/// arms out of line so frames stay compact and identical arm helpers remain
/// eligible for ICF (`merge_direct_duplicates`).
const RARE_SINGLE_CALLER_SLOTS: u32 = 256;
const RARE_SINGLE_CALLEE_SLOTS: u32 = 64;
const RARE_SINGLE_THRESHOLD: usize = 90;
const RARE_SINGLE_HEAVY_THRESHOLD: usize = O2_THRESHOLD;
/// The same arm in a dispatcher that a loop or a recursion runs (a
/// protobuf `merge_field`, called once per field of a message) keeps its
/// straight-line callees, which an interpreter's opcodes are, and takes
/// a callee with a loop of its own only up to this cost: the call is paid
/// once per run of that loop, and the arm runs in at most one call of the
/// dispatcher out of 16. whatsapp-rust's `SyncActionValue::merge_field`
/// (66 arms, each decoding a nested message in a loop) took 66,620 bytes
/// with every decoder moved in, against 5,660 for LLVM, which keeps them
/// out of line.
const RARE_SINGLE_HOT_LOOP: usize = RARE_SINGLE_THRESHOLD;
/// Inside a loop at O2/O3, a rare branch (`rare_blocks` tier >= 2, static
/// frequency <= 1/8) keeps heavy helpers out of line so their frames, loops,
/// and register pressure do not bloat the enclosing hot loop.
const RARE_LOOP_NONLEAF_THRESHOLD: usize = 45;
const RARE_LOOP_HINT_THRESHOLD: usize = 95;
const RARE_LOOP_LEAF_THRESHOLD: usize = 110;
const RARE_LOOP_SLOT_LIMIT: u32 = 32;
/// Inside a loop at O2/O3, a conditional branch (a block that does not dominate
/// every latch of its innermost loop) in an already non-trivial caller avoids
/// inlining huge unhinted multi-block non-leaf helpers (or large-frame helpers)
/// whose own loops, slots, and live ranges would bloat the outer loop.
const LOOP_COND_CALLER: usize = 160;
const LOOP_COND_HUGE_CALLER: usize = 600;
const LOOP_COND_HUGE_SLOTS: u32 = 512;
const LOOP_COND_LARGE_NONLEAF: usize = 220;
const LOOP_COND_SLOT_CALLEE: usize = 120;
const LOOP_COND_SLOT_BYTES: u32 = 128;
/// Under `-Copt-level=s` and `z`, a callee with at most this many call
/// sites keeps the O2 threshold: two copies of a body hardly cost more
/// than the function, and taking it is what lets the callers' constants
/// and unused results delete paths (a `cdylib` whose exports parse a few
/// numbers: 4,926 bytes of wasm32 with this, 27,185 without, the parsing
/// helpers out of line keeping `fmt` and the allocator alive).
const SIZE_FEW_SITES: u32 = 2;
/// The O2 threshold under [`InlinePolicy::Size`] (`-Copt-level=s`), for
/// callees with more than [`SIZE_FEW_SITES`] call sites.
const SIZE_THRESHOLD: usize = 20;
/// The O2 threshold under [`InlinePolicy::MinSize`] (`-Copt-level=z`), for
/// callees with more than [`SIZE_FEW_SITES`] call sites. Measured on
/// wasm32-wasip1 (code section), with `SIZE_FEW_SITES` at 2: the 17
/// programs of `tests/run_wasm.sh` total 1,170,964 bytes at the O2
/// threshold, 1,161,838 at 6, 1,163,265 at 10, 1,169,679 at 14; a
/// serde_json program linked whole (`lto = true`) has 148,604 at the O2
/// threshold, 134,226 at 6 and 135,782 at 10 (4 sites at 10: 1,164,282 and
/// 140,223).
const MIN_SIZE_THRESHOLD: usize = 6;
/// Under `-Copt-level=s` and `z` on native targets, a local callee with one
/// call site moves into its caller up to this cost, instead of the 1,000 of
/// O2 and O3.
/// The body moves and the call goes, but on fixed-register ISAs a large body
/// taken into an async state machine or a retry loop does not come out as
/// small as it was: whatsapp-rust's demo (fat LTO, 15 crates at `s` or `z`)
/// had 10,764,275 bytes of `.text` with moves up to 1,000, 10,739,763 up to
/// 400, 10,691,699 up to 250 and 10,567,987 up to 120, its `z` storage crate
/// and Diesel 671 kB, then 462 kB. 80 and 45 took 2 and 3 kB more `.text`
/// out but grew the stripped binary by 6 and 30 kB.
///
/// On wasm32 (`ptr_32`), locals are virtual (no register spills, callee-save
/// prologues, or stack-offset encoding cliffs), while leaving single-site
/// local bodies out of line keeps extra shadow-stack `sret` frames and blocks
/// cross-function dead-branch pruning (for example `JsonUnexpected::fmt`
/// inlining `Unexpected::fmt` and dropping ~24 kB of `core::num::flt2dec` and
/// float tables on `serde_json` Wasm LTO builds).
const SIZE_SINGLE_SITE_THRESHOLD: usize = 120;
/// Maximum IR cost for moving a single-site local callee into an untrained
/// (`pgo_entry_count == Some(0)`) caller. Eliminates the out-of-line function,
/// its prologue/epilogue, call setup, and `.eh_frame` FDE without inflating
/// stack frames or register pressure on fixed-register targets.
const PGO_COLD_SINGLE_SITE_THRESHOLD: usize = SIZE_SINGLE_SITE_THRESHOLD;
/// Maximum stack-slot bytes allowed on a single-site local callee moved into
/// an untrained (`pgo_entry_count == Some(0)`) caller.
const PGO_COLD_SINGLE_SITE_MAX_SLOTS: u32 = 256;
/// Extra IR cost above the call sequence overhead (`2 + params / 2`) allowed
/// for tiny acyclic helpers at an untrained (`pgo_entry_count == Some(0)`)
/// call site, matching LLVM's `inline-cold-callsite-threshold` spirit where
/// small wrappers, getters, casts, and arithmetic helpers break even or shrink
/// code size.
const PGO_COLD_FUNC_TINY_SLACK: usize = 8;
/// Extra IR cost above the call sequence overhead (`2 + params / 2`) allowed
/// for tiny acyclic helpers in a zero-count block of a PGO-executed caller
/// (`pgo_entry_count > Some(0)`). Kept tight so only strictly size-neutral or
/// size-reducing helpers enter a hot caller's cold block without bloating I-cache.
const PGO_COLD_BLOCK_TINY_SLACK: usize = TINY_SLACK;
/// Maximum stack-slot bytes for tiny cold-site or small warm-site helpers.
const PGO_SMALL_MAX_SLOTS: u32 = 32;
/// A warm helper's common path must fit O2. Allow as much again for
/// cold paths, still bounding the full body that the cloner copies.
const PGO_WARM_MAX: usize = 2 * O2_THRESHOLD;
/// Wave 24.2a: Extra total cost (above `tiny_limit`) permitted for a zero-slot,
/// acyclic leaf helper in a PGO `ColdFunc` whose non-cold fast path (`hot_cost`)
/// already fits `tiny_limit` (e.g. a 40-byte bounds-checked slice load with an
/// isolated panic block, such as Parquet `bit_pack::unpack32::unpack::<N>::{closure#0}`).
/// Verified in `wave24_late_inline_and_pgo_cold.lean` §4–§7 (T6–T12).
const PGO_COLD_FAST_TAIL_SLACK: usize = 12;
/// Per-caller cumulative raw-copy budget for Wave 24.2a fast-tail helpers in a
/// PGO `ColdFunc` (accommodates width-13's 44 reads at cost ≤ 23 without unbounded bloat).
const PGO_COLD_FAST_TAIL_BUDGET: usize = 1024;
/// Wave 24.2b: Maximum IR cost for a zero-slot, `#[inline]` leaf looping helper
/// (e.g. `hashbrown::raw::RawTableInner::find_insert_index`) inlined inside a
/// loop of a PGO `ColdFunc` at O3. Verified in `wave24_late_inline_and_pgo_cold.lean` §8.
const PGO_COLD_LOOP_LEAF_THRESHOLD: usize = 40;
/// Per-caller cumulative incremental cost budget for Wave 24.2b loop-leaf helpers
/// (at most 1 copy per callee per caller).
const PGO_COLD_LOOP_LEAF_BUDGET: usize = 120;

#[derive(Copy, Clone, PartialEq, Eq)]
enum ColdAdmit {
    None,
    FastTail,
    LoopLeaf,
}

/// Number of distinct caller stack slots passed directly (or via `nonnull`)
/// as arguments to a call site.
fn distinct_stack_slot_args(f: &Function, args: &[Value]) -> usize {
    let mut slots: SmallVec<[StackSlot; 4]> = SmallVec::new();
    for &a in args {
        let mut v = f.resolve(a);
        while let Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) = f.value_inst_data(v) {
            v = f.resolve(arg);
        }
        if let Some(&InstData::StackAddr { slot, .. }) = f.value_inst_data(v)
            && !slots.contains(&slot)
        {
            slots.push(slot);
        }
    }
    slots.len()
}

/// The blocks of `f` that run in at most one call of `f` out of
/// `1 << RARE_SHIFT`, by a static estimate: every `switch` (a `match` on
/// an enum, a `?`, an `if let`) divides the calls that reach it evenly
/// among its targets that are not cold; a block reached several ways
/// takes the most frequent one; a two-way `brif` (a comparison: bounds,
/// emptiness, a flag) does not divide. So the estimate only says "rare"
/// of code behind three enum tests, or behind an arm of a wide `match`:
/// the tail of a long parser (`parse_stmt` past its third `?`), the arms
/// of `Item::fmt`. Back edges are ignored (calls inside loops keep their
/// threshold anyway). Empty when no block is rare.
/// Classify blocks by static execution frequency from `switch` splits:
/// `3` = at most `1 / (1 << (RARE_SHIFT + 1))` (1/16) of calls via multi-way
///       switches (`live.len() >= 4`, e.g. wide >=16-arm `match` dispatchers
///       such as `prost::Message::merge_field`, excluding chains of 2-way `?`
///       `Result`/`Option` checks),
/// `2` = at most `1 / (1 << RARE_SHIFT)` (1/8) of calls,
/// `1` = at most `1 / (1 << (RARE_SHIFT - 1))` (1/4) of calls,
/// `0` = more frequent.
fn rare_blocks(f: &Function, decls: &ModuleDecls) -> Vec<u8> {
    const ONE: u32 = 1 << 16;
    let is_switch = |b: Block| matches!(f.terminator(b).map(|t| f.inst(t)), Some(InstData::Switch { .. }));
    let Some(entry) = f.entry_block() else { return Vec::new() };
    if !f.layout.iter().any(|&b| is_switch(b)) {
        return Vec::new();
    }
    // Reverse postorder.
    let n = f.blocks.len();
    let mut seen = vec![false; n];
    let mut post: Vec<Block> = Vec::with_capacity(f.layout.len());
    let mut stack: Vec<(Block, SmallVec<[Block; 2]>, usize)> = vec![(entry, f.successors(entry), 0)];
    seen[entry.index()] = true;
    while let Some((b, succs, k)) = stack.last_mut() {
        if let Some(&s) = succs.get(*k) {
            *k += 1;
            if !std::mem::replace(&mut seen[s.index()], true) {
                stack.push((s, f.successors(s), 0));
            }
        } else {
            post.push(*b);
            stack.pop();
        }
    }
    let mut order = vec![u32::MAX; n];
    for (k, &b) in post.iter().rev().enumerate() {
        order[b.index()] = k as u32;
    }
    let mut freq = vec![0u32; n];
    let mut wide_freq = vec![0u32; n];
    freq[entry.index()] = ONE;
    wide_freq[entry.index()] = ONE;
    for &b in post.iter().rev() {
        let unwind = match f.terminator(b).map(|t| f.inst(t)) {
            Some(InstData::Invoke { unwind, .. }) => Some(unwind.block),
            _ => None,
        };
        let succs = f.successors(b);
        let mut live: SmallVec<[Block; 4]> = succs.iter().copied().filter(|&s| Some(s) != unwind && !is_cold_block(f, s, decls)).collect();
        live.sort_unstable();
        live.dedup();
        let sw = is_switch(b);
        let share = if sw { freq[b.index()] / live.len().max(1) as u32 } else { freq[b.index()] };
        let wide_share = if sw && live.len() >= 4 {
            wide_freq[b.index()] / live.len() as u32
        } else {
            wide_freq[b.index()]
        };
        for &s in &live {
            if order[s.index()] > order[b.index()] {
                freq[s.index()] = freq[s.index()].max(share);
                wide_freq[s.index()] = (wide_freq[s.index()] + wide_share).min(ONE);
            }
        }
    }
    let rare: Vec<u8> = freq
        .iter()
        .zip(wide_freq.iter())
        .map(|(&x, &wx)| {
            if wx <= ONE >> (RARE_SHIFT + 1) {
                3
            } else if x <= ONE >> RARE_SHIFT {
                2
            } else if x <= ONE >> (RARE_SHIFT - 1) {
                1
            } else {
                0
            }
        })
        .collect();
    // (Blocks out of the layout have no frequency.)
    if f.layout.iter().any(|&b| rare[b.index()] != 0) { rare } else { Vec::new() }
}

/// Static rarity of blocks *within their enclosing loop*, ignoring loop-exit
/// edges (such as `Option::None` of a `for` iterator): each loop header starts
/// at frequency `ONE`, and each `switch` divides frequency only among its live
/// targets that remain in the same (or a deeper) loop.
/// `2` = at most `1 / (1 << RARE_SHIFT)` (1/8) of loop iterations,
/// `1` = at most `1 / (1 << (RARE_SHIFT - 1))` (1/4) of loop iterations,
/// `0` = more frequent or outside loops.
fn loop_rare_blocks(f: &Function, decls: &ModuleDecls, dt: &forge_ir::analysis::DomTree, li: &forge_ir::analysis::LoopInfo) -> Vec<u8> {
    const ONE: u32 = 1 << 16;
    if li.loops.is_empty()
        || !f.layout.iter().any(|&b| {
            li.loop_depth(b) > 0 && matches!(f.terminator(b).map(|t| f.inst(t)), Some(InstData::Switch { .. }))
        })
    {
        return Vec::new();
    }
    let n = f.blocks.len();
    let mut order = vec![u32::MAX; n];
    for (k, &b) in dt.rpo.iter().enumerate() {
        order[b.index()] = k as u32;
    }
    let mut is_header = vec![false; n];
    for lp in &li.loops {
        is_header[lp.header.index()] = true;
    }
    let mut freq = vec![0u32; n];
    let mut entry = vec![0u32; n];
    for &b in &dt.rpo {
        let d = li.loop_depth(b);
        if d == 0 {
            continue;
        }
        if is_header[b.index()] {
            entry[b.index()] = if d == 1 { ONE } else { freq[b.index()] };
            freq[b.index()] = ONE;
        }
        let fb = freq[b.index()];
        if fb == 0 {
            continue;
        }
        let term = f.terminator(b).map(|t| f.inst(t));
        let unwind = match term {
            Some(InstData::Invoke { unwind, .. }) => Some(unwind.block),
            _ => None,
        };
        let is_sw = matches!(term, Some(InstData::Switch { .. }));
        let succs = f.successors(b);
        let mut live: SmallVec<[Block; 4]> = succs
            .iter()
            .copied()
            .filter(|&s| Some(s) != unwind && li.loop_depth(s) >= d && !is_cold_block(f, s, decls))
            .collect();
        live.sort_unstable();
        live.dedup();
        let share = if is_sw { fb / live.len().max(1) as u32 } else { fb };
        for &s in &live {
            if order[s.index()] > order[b.index()] {
                freq[s.index()] = freq[s.index()].saturating_add(share).min(ONE);
            }
        }
        // Propagate inner-loop entry frequency across exits back into an enclosing loop body.
        for &s in succs.iter() {
            let ds = li.loop_depth(s);
            if ds == 0 || ds >= d || Some(s) == unwind || order[s.index()] <= order[b.index()] || is_cold_block(f, s, decls) {
                continue;
            }
            if let Some(mut l) = li.block_loop[b.index()] {
                while li.loops[l as usize].depth > ds + 1 {
                    let Some(p) = li.loops[l as usize].parent else { break };
                    l = p;
                }
                let h = li.loops[l as usize].header;
                freq[s.index()] = freq[s.index()].max(entry[h.index()]);
            }
        }
    }
    let mut out = vec![0u8; n];
    let mut any = false;
    for &b in &f.layout {
        if li.loop_depth(b) == 0 {
            continue;
        }
        let x = freq[b.index()];
        let r = if x <= ONE >> RARE_SHIFT {
            2
        } else if x <= ONE >> (RARE_SHIFT - 1) {
            1
        } else {
            0
        };
        out[b.index()] = r;
        any |= r != 0;
    }
    if any { out } else { Vec::new() }
}

/// A caller that has grown past `BIG_CALLER` (its own code and what it
/// has taken so far) has tighter limits at sites outside loops. The call
/// overhead is a small part of the work around the site. The tighter limit
/// for allocating callees also avoids copying a whole allocation-heavy
/// operation, such as an insertion, into each caller.
///
/// Not when the caller is what a loop runs:
/// * a member of a recursive family (a recursive-descent parser: the
///   recursion is its loop, `peek`/`parse::<Token>` its hot helpers);
/// * a function called by a recursive one (`ModInfo::rec_called`; syn's
///   `BinOp::parse`, 28 `peek`s in a row, once per operand of every
///   expression);
/// * a local function with one call site, up to `BIG_SINGLE_CALLER`: it
///   moves into its caller, and nothing here says how deep in loops.
///
/// And not when the callee holds one end of an allocation (see
/// [`ends_meet`]) and costs no more than `BIG_CALLER_MEET`, what a callee
/// without a hint may cost anywhere: a constructor or a `clone` is that
/// small, and what an `#[inline]` hint lets in above it is a whole
/// operation that allocates on the way (`BTreeMap::insert`, 174, copied
/// to 655 places of carnet's crates). carnet's perf bench: `__text`
/// -0.5% for as many instructions, as on synbench and realworld.
/// Callees with one call site and `Always` ones are taken
/// as before; a callee turned down is still taken for its fast side
/// (`partial_plan`) when that fits.
const BIG_CALLER: usize = 150;
/// In a whole program, a library's body looks again at the calls its own
/// crate could not judge: the callee is a plain function of another crate
/// (not generic, not `#[inline]`), a declaration until the modules were
/// merged ([`ModuleDecls::from_another_module`]). It takes the ones up to
/// this cost, and of a larger one the fast side when that fits: its
/// [`partial_plan`], or the check in front of a panic ([`cold_tail_plan`]).
/// generic_btree's `ArenaIndex::unwrap_leaf` (a tag test, 14 with its
/// panic) is called from 1 100 places of loro's B-trees, once or twice per
/// node visited. Fat LTO inlines such calls like any other; the limit is
/// low here because every copy of the call that the crate's inliner made
/// takes the body (at 20, syn's code grows by 4% with proc_macro2's
/// functions; at 8, by 64 bytes). `FORGE_XCRATE_INLINE` overrides it
/// (0: none).
const XCRATE_THRESHOLD: usize = 8;
/// The cross-crate limit of a site whose callback argument the copy
/// resolves (`resolves_callback`: a known `symbol_addr` the walker then
/// calls directly, and can inline in turn), plus 4 per constant argument:
/// the in-loop limit such sites already get (`loop_limit`). Only at speed
/// (never under `-Copt-level=s`/`z` or `opt_size`), outside cold paths and
/// landing pads, without `FORGE_XCRATE_INLINE`, and for a callee with a
/// small frame. Verified in `wave31_cache_and_callback_inline.lean` §3
/// (`xlimit_size_mode_unchanged`, `xlimit_mono`, `xlimit_bounded`,
/// `inline_devirt_eq_call`).
const XCRATE_CALLBACK_LIMIT: usize = 220;

const BIG_CALLER_THRESHOLD: usize = 45;
const BIG_PLAIN_CALLER_THRESHOLD: usize = 180;
const BIG_SINGLE_CALLER: usize = 500;
const BIG_CALLER_MEET: usize = 110;

/// What [`BIG_CALLER`] needs to know of the caller.
struct CallerInfo {
    /// The rule can apply: not recursive, not called by a recursive
    /// function (see [`BIG_CALLER`]).
    settled: bool,
    /// A local function with one call site.
    single: bool,
    /// Calls `__rust_alloc`, itself or in a callee's body.
    allocs: bool,
}

fn caller_info(f: &Function, decls: &ModuleDecls, callees: &Callees<'_, '_>) -> CallerInfo {
    let fid = callees.caller;
    let info = callees.info;
    let recursive = info.family_size[info.family[fid.index()] as usize] > 1 || direct_callees(f).any(|g| g == fid);
    let single = decls.func(fid).linkage == Linkage::Local && info.call_sites[fid.index()] == 1 && !info.addr_taken.contains(fid.index());
    // Include blocks inlined so far, which are not in the layout yet.
    // Count allocations in the caller's original direct dependencies only.
    let allocs = f.blocks.iter().flat_map(|b| b.insts.iter()).any(|&i| match *f.inst(i) {
        InstData::Call { callee: g, .. } => {
            crate::heapfwd::callee_is(decls, g, "__rust_alloc")
                || (callees.direct.binary_search(&g).is_ok() && callees.get(g).is_some_and(|d| d.allocs))
        }
        _ => false,
    });
    CallerInfo { settled: !recursive && !info.rec_called.contains(fid.index()), single, allocs }
}

/// Inlining `callee` may bring an allocation and its release into one
/// function, where `heap2stack` and `heapfwd` remove both: the callee
/// allocates (a constructor, a `clone`), or it frees and the caller
/// allocates (the drop glue of what the caller built). syn's `peek` makes
/// an `Ident` to compare and drop it: out of line, each one is a `malloc`
/// and a `free`.
fn ends_meet(callee: &Done<'_>, caller: &CallerInfo) -> bool {
    callee.allocs || (callee.frees && caller.allocs)
}

#[inline]
fn is_cold_block(f: &Function, b: Block, decls: &ModuleDecls) -> bool {
    is_cold_block_with(f, b, decls, &|g| {
        let d = decls.func(g);
        d.noreturn || d.cold
    })
}

/// Whether `f` has a loop with a cycle through its header outside cold code.
/// Such a function does its work there, whatever cold call each of its paths
/// makes once: the first `push` to a collection it has just made always grows
/// it. A loop whose body unconditionally calls cold code does not count.
fn loops_outside_cold(f: &Function, decls: &ModuleDecls, is_cold_callee: &impl Fn(FuncId) -> bool) -> bool {
    let ana = crate::util::analyses_loops(f);
    let mut in_loop = BitSet::new(f.blocks.len());
    let mut seen = BitSet::new(f.blocks.len());
    let mut stack = Vec::new();
    for l in &ana.li().loops {
        if is_cold_block_with(f, l.header, decls, is_cold_callee) {
            continue;
        }
        in_loop.clear();
        for &b in &l.blocks {
            in_loop.insert(b.index());
        }
        seen.clear();
        seen.insert(l.header.index());
        stack.clear();
        stack.push(l.header);
        while let Some(b) = stack.pop() {
            for s in f.successors(b) {
                if s == l.header {
                    return true;
                }
                if in_loop.contains(s.index())
                    && !seen.contains(s.index())
                    && !is_cold_block_with(f, s, decls, is_cold_callee)
                {
                    seen.insert(s.index());
                    stack.push(s);
                }
            }
        }
    }
    false
}

#[inline]
fn is_cold_block_with(f: &Function, b: Block, _decls: &ModuleDecls, is_cold_callee: &impl Fn(FuncId) -> bool) -> bool {
    if f.blocks[b.index()].cold {
        return true;
    }
    let insts = f.block_insts(b);
    if let Some(InstData::Trap { .. }) = insts.last().map(|&i| f.inst(i)) { return true }
    insts.iter().any(|&i| match f.inst(i) {
        InstData::Call { callee, .. } => is_cold_callee(*callee),
        _ => false,
    })
}

/// Counts each call in an `#[inline(always)]` body once per copy of that
/// body: the body is copied into every caller (and stays out of line too
/// when it is not local or its address is taken), and so is each call it
/// makes. LLVM sees the same counts, its always-inliner running before its
/// inliner. Without this, a callee whose only call is in such a body takes
/// the single-site limit there and is then copied along with it: the soft
/// backend of the RustCrypto `aes` crate calls `fixslice::aes256::encrypt`
/// once, from its `#[inline(always)]` `encrypt_block`, and those AES rounds
/// were copied into every cipher-mode dispatcher.
///
/// `always_calls` holds, for each `#[inline(always)]` body, the callee of
/// each of its call instructions. Bodies are visited callers first, so that
/// one copied into another counts the copies of that one; bodies in a cycle
/// keep their counts (they cannot all be inlined).
fn spread_always_inline_sites(decls: &ModuleDecls, always_calls: &[(usize, Vec<FuncId>)], call_sites: &mut [u32], addr_taken: &BitSet) {
    if always_calls.is_empty() {
        return;
    }
    let index: FxHashMap<usize, usize> = always_calls.iter().enumerate().map(|(k, &(f, _))| (f, k)).collect();
    let mut indegree = vec![0u32; always_calls.len()];
    for (_, calls) in always_calls {
        for g in calls {
            if let Some(&k) = index.get(&g.index()) {
                indegree[k] += 1;
            }
        }
    }
    let mut ready: Vec<usize> = (0..always_calls.len()).filter(|&k| indegree[k] == 0).collect();
    while let Some(k) = ready.pop() {
        let (f, ref calls) = always_calls[k];
        let kept = decls.funcs[f].is_root() || addr_taken.contains(f);
        let copies = call_sites[f].saturating_add(u32::from(kept)).max(1);
        for g in calls {
            call_sites[g.index()] = call_sites[g.index()].saturating_add(copies - 1);
            if let Some(&j) = index.get(&g.index()) {
                indegree[j] -= 1;
                if indegree[j] == 0 {
                    ready.push(j);
                }
            }
        }
    }
}

/// True when every target feature required by `callee` is also enabled on
/// `caller`, so inlining `callee` into `caller` cannot introduce instructions
/// unsupported by `caller`'s target-feature set (even under `#[inline(always)]`).
#[inline]
fn target_features_compatible(
    caller_decl: &FuncDecl,
    caller_body: &Function,
    callee_decl: &FuncDecl,
    callee_body: &Function,
    decls: &ModuleDecls,
) -> bool {
    if !callee_decl.target_features_compatible_with_arch(caller_decl, decls.target_arch()) {
        return false;
    }
    if callee_body.aarch64_fp16 == Some(true) && caller_body.aarch64_fp16 == Some(false) {
        return false;
    }
    true
}

fn inline_body_eligible(d: &FuncDecl, body: &Function) -> bool {
    !body.has_returns_twice
        && d.inline != InlineHint::Never
        && !d.linkage.is_interposable()
        && body.sig.variadic_from.is_none()
        && body.sig == d.sig
        && body.entry_block().is_some()
}

/// Whether the call `i` passes what `sig` takes and expects what it
/// returns. Not always so: a runtime helper declared with the IR's types
/// (`__udivti3(i128, i128) -> i128`) can meet a definition with the C
/// ABI's `sret` pointer instead (compiler_builtins on wasm32; the linker
/// matches the two, and a copy of the body would read parameters the call
/// does not pass). The frontend no longer emits that call on wasm32; this
/// stays for IR from elsewhere.
fn call_matches_signature(f: &Function, i: Inst, args: ValueList, sig: &Signature) -> bool {
    let args = f.list(args);
    args.len() == sig.params.len()
        && args.iter().zip(&sig.params).all(|(&a, p)| f.value_type(a) == p.ty)
        && f.inst_results(i).count() == sig.returns.len()
        && f.inst_results(i).zip(&sig.returns).all(|(r, p)| f.value_type(r) == p.ty)
}

/// Common eligibility for full inlining and every partial plan.
fn inline_candidate<'a>(
    caller_decl: &FuncDecl,
    caller_body: &Function,
    callee: FuncId,
    d: &FuncDecl,
    decls: &ModuleDecls,
    callees: &Callees<'a, '_>,
    loop_depth: u32,
) -> Option<&'a Done<'a>> {
    let info = callees.info;
    let caller = callees.caller;
    let fam = info.family[callee.index()];
    if fam == info.family[caller.index()] && info.family_size[fam as usize] > 1 && loop_depth == 0 && info.entry_member.contains(callee.index()) {
        return None;
    }
    let cd = callees.get(callee)?;
    (inline_body_eligible(d, cd.body) && target_features_compatible(caller_decl, caller_body, d, cd.body, decls))
        .then_some(cd)
}

#[allow(clippy::too_many_arguments)]
fn should_inline(
    caller: FuncId,
    callee: FuncId,
    decls: &ModuleDecls,
    info: &ModInfo,
    cd: &Done<'_>,
    level: OptLevel,
    caller_size: u8,
    caller_orig_size: usize,
    cold_site: bool,
    pad: bool,
    loop_depth: u32,
    nconst_args: usize,
    has_stack_arg: bool,
    consts: &[(usize, u128)],
    pruned_only: bool,
    dropped: bool,
    pgo_site: PgoSite,
    resolved_callback: bool,
    cold_fast_rem: usize,
    cold_loop_rem: usize,
    cold_loop_used: bool,
    cold_admit: &mut ColdAdmit,
    paired: bool,
) -> Option<(usize, bool)> {
    *cold_admit = ColdAdmit::None;
    let d = decls.func(callee);
    if d.inline == InlineHint::Always && !pruned_only {
        return Some((cd.cost, false));
    }
    let single_site = d.linkage == Linkage::Local
        && info.call_sites[callee.index()] == 1
        && !info.addr_taken.contains(callee.index());
    if pgo_site.is_cold() {
        if level == OptLevel::O0 || pruned_only || cold_site || d.cold || d.noreturn {
            return None;
        }
        // Inside an untrained / PGO-cold function (`pgo_entry_count == Some(0)`),
        // moving a single-site local callee removes the out-of-line function, its
        // prologue/epilogue, call setup, and `.eh_frame` FDE for a net size win.
        // Never apply this inside a cold block of a PGO-executed caller
        // (`PgoSite::ColdBlock`), where inlining a medium/large handler would
        // bloat the hot caller's I-cache.
        if pgo_site == PgoSite::ColdFunc
            && single_site
            && cd.cost <= PGO_COLD_SINGLE_SITE_THRESHOLD
            && cd.slot_bytes <= PGO_COLD_SINGLE_SITE_MAX_SLOTS
        {
            return Some((cd.cost, false));
        }
        // Allow tiny size-neutral / size-reducing acyclic helpers (wrappers,
        // getters, casts, simple arithmetic) even at PGO-cold call sites.
        if !cd.has_loop
            && cd.slot_bytes <= PGO_SMALL_MAX_SLOTS
            && !cd.cold_return
        {
            let call_overhead = 2 + d.sig.params.len() / 2;
            let mut tiny_limit = match pgo_site {
                PgoSite::ColdFunc if caller_size >= 2 => call_overhead + PGO_COLD_BLOCK_TINY_SLACK,
                PgoSite::ColdFunc => call_overhead + PGO_COLD_FUNC_TINY_SLACK,
                PgoSite::ColdBlock => call_overhead + PGO_COLD_BLOCK_TINY_SLACK,
                _ => unreachable!(),
            };
            if caller_size >= 2 {
                tiny_limit = tiny_limit.min(MIN_SIZE_THRESHOLD);
            }
            if cd.cost <= tiny_limit {
                return Some((cd.cost, false));
            }
            // Wave 24.2a: In an untrained `ColdFunc` (never `ColdBlock`, never
            // `-Os`/`-Oz`, never wasm32, never cleanup pads), allow a zero-slot
            // acyclic leaf helper whose non-cold fast path (`hot_cost`) fits
            // `tiny_limit` and whose cold panic tail stays small (`<= +12`).
            if pgo_site == PgoSite::ColdFunc
                && level >= OptLevel::O2
                && caller_size == 0
                && !decls.ptr_32
                && !pad
                && cd.slot_bytes == 0
                && cd.has_normal_return
                && cd.is_leaf()
                && cd.hot_cost > 0
                && cd.hot_cost <= tiny_limit
                && cd.cost <= tiny_limit + PGO_COLD_FAST_TAIL_SLACK
                && cd.cost <= cold_fast_rem
            {
                *cold_admit = ColdAdmit::FastTail;
                return Some((cd.cost, false));
            }
        }
        // Wave 24.2b: Inside an untrained loop (`loop_depth > 0`) of an O3
        // non-size PGO-cold site (`ColdFunc` or a PGO-cold loop block inside a
        // function whose non-loop entry path executed during training, e.g.
        // `RawTableInner::resize_inner`), allow a tiny zero-slot `#[inline]`
        // leaf looping helper (1 copy per callee per caller, bounded budget).
        // Never fires outside loops (`loop_depth == 0`) or in cleanup pads.
        if level == OptLevel::O3
            && caller_size == 0
            && !decls.ptr_32
            && !pad
            && loop_depth > 0
            && d.inline == InlineHint::Hint
            && cd.has_loop
            && cd.is_leaf()
            && cd.slot_bytes == 0
            && !cd.cold_return
            && !cd.allocs
            && !cd.frees
            && cd.cost <= PGO_COLD_LOOP_LEAF_THRESHOLD
            && !cold_loop_used
            && cd.cost <= cold_loop_rem
        {
            *cold_admit = ColdAdmit::LoopLeaf;
            return Some((cd.cost, false));
        }
        return None;
    }
    if cold_site || d.cold || d.noreturn || (decls.ptr_32 && level >= OptLevel::O3 && cd.cold_return && !single_site && (cd.has_loop || cd.cost > SIZE_THRESHOLD)) {
        return None;
    }
    let in_loop_caller = loop_depth > 0 || info.loop_called.contains(caller.index()) || pgo_site.is_hot();
    let rec_caller = info.family_size[info.family[caller.index()] as usize] > 1 || info.rec_called.contains(caller.index());
    let hot_caller = in_loop_caller || rec_caller;
    // Tighten few-site copying outside loops when the few-site and benefit
    // gates are enabled; spare tiny forwarding wrappers (`orig_size < NONHOT_WRAPPER`)
    // and widely shared callers (`call_sites > O3_FEW_SITES`) to avoid shrinking
    // a shared helper below `O3_THRESHOLD` and fanning it out to its callers.
    let nonwrapper = caller_size == 0 && info.few_limit && info.benefit && caller_orig_size >= NONHOT_WRAPPER;
    let nonhot_few_caller = nonwrapper && !hot_caller && info.call_sites[caller.index()] <= O3_FEW_SITES;
    let wasm32 = decls.ptr_32;
    let o1_hint_leaf = level == OptLevel::O1
        && d.inline == InlineHint::Hint
        && !cd.has_loop
        && !cd.has_indirect_call
        && cd.non_cold_calls <= 1
        && cd.slot_bytes <= O1_HINT_LEAF_MAX_SLOTS;
    let o1_hint_loop = level == OptLevel::O1
        && d.inline == InlineHint::Hint
        && !o1_hint_leaf
        && loop_depth > 0
        && cd.slot_bytes <= O1_HINT_LEAF_MAX_SLOTS;
    let eff_sites = info.effective_sites(callee, d);
    let base = match level {
        OptLevel::O0 => return None,
        OptLevel::O1 if d.inline == InlineHint::None && !cd.has_loop && cd.is_leaf() && cd.slot_bytes == 0 => O1_LEAF_THRESHOLD,
        OptLevel::O1 => O1_THRESHOLD,
        OptLevel::O2 if caller_size > 0 && eff_sites <= SIZE_FEW_SITES => O2_THRESHOLD,
        OptLevel::O2 if caller_size >= 2 => MIN_SIZE_THRESHOLD,
        OptLevel::O2 if caller_size == 1 => SIZE_THRESHOLD,
        OptLevel::O2 => O2_THRESHOLD,
        // Cold and large callers still use the separate limits below.
        OptLevel::O3 if info.call_sites[callee.index()] > few_sites(info.few_limit) => O3_THRESHOLD,
        OptLevel::O3 if loop_depth == 0 => {
            if wasm32 {
                // On wasm32, non-loop calls have no prologue/callee-save cost,
                // while duplicating large multi-site `#[inline]` bodies across
                // monomorphizations bloats module size past runtime caps.
                O3_THRESHOLD
            } else if nonwrapper && !in_loop_caller && d.inline == InlineHint::None {
                if nonhot_few_caller { O3_FEW_NONHOT_THRESHOLD } else { O3_FEW_NOLOOP_THRESHOLD }
            } else {
                O3_FEW_THRESHOLD
            }
        }
        OptLevel::O3 if info.few_limit => O3_FEW_LOOP_THRESHOLD,
        OptLevel::O3 => O3_FEW_LOOP_THRESHOLD_WIDE,
    };
    let base = info.threshold.map_or(base, |t| if level >= OptLevel::O2 { t } else { base });
    let mut threshold = base;
    let min_size = caller_size >= 2;
    if info.few_copies && loop_depth == 0 && !cd.is_leaf() && info.call_sites[callee.index()] > FEW_COPIES_SITES {
        threshold = threshold.min(FEW_COPIES_THRESHOLD);
    }
    if d.inline == InlineHint::Hint {
        if level == OptLevel::O1 {
            threshold = if o1_hint_leaf {
                O1_HINT_LEAF_THRESHOLD
            } else if o1_hint_loop {
                O1_HINT_LOOP_THRESHOLD
            } else {
                O1_HINT_THRESHOLD
            };
        } else if nonhot_few_caller && loop_depth == 0 && info.threshold.is_none() {
            threshold = (threshold * 2).min(O3_NONHOT_HINT_CAP);
        } else if level >= OptLevel::O3 && !single_site && loop_depth == 0 && info.threshold.is_none() {
            threshold = (threshold * 2).min(O3_FEW_THRESHOLD);
        } else if min_size && !wasm32 {
            // Under native `-Oz`, only double `MIN_SIZE_THRESHOLD` (6 -> 12) for
            // tiny leaf, acyclic, zero-slot `#[inline]` helpers that actually
            // eliminate a call without introducing nested calls or stack frames;
            // never double `O2_THRESHOLD` (45 -> 90) or non-leaf/slot helpers.
            if threshold <= MIN_SIZE_THRESHOLD && cd.is_leaf() && !cd.has_loop && cd.slot_bytes == 0 {
                threshold *= 2;
            }
        } else {
            threshold *= 2;
        }
    }
    if single_site {
        threshold = threshold.max(match level {
            OptLevel::O1 => 250,
            _ if caller_size > 0 && !wasm32 => SIZE_SINGLE_SITE_THRESHOLD,
            _ => 1000,
        });
    }
    if level == OptLevel::O3 && !wasm32 && !hot_caller && !resolved_callback && info.threshold.is_none() && !cd.is_leaf() {
        // A call outside a hot path costs little next to the loop it enters.
        // Don't copy the loop and its nested calls into several callers.
        // A constant argument can specialize the body (xxh3's default
        // secret), which is worth more than the copy costs.
        if !single_site && cd.has_loop && nconst_args == 0 {
            threshold = threshold.min(O3_THRESHOLD);
        }
        // Once a non-leaf helper is shared beyond the few-site budget,
        // copying its nested calls into non-hot callers rarely pays for
        // itself without a constant argument to specialize on.
        if nonwrapper && info.call_sites[callee.index()] > O3_FEW_SITES && nconst_args == 0 {
            threshold = threshold.min(O2_THRESHOLD);
        }
    }
    if loop_depth > 0 {
        if level == OptLevel::O1 {
            threshold += threshold / 4;
        } else if !min_size {
            threshold += threshold / 2;
        }
    } else if d.drop_glue && !single_site {
        threshold = threshold.min(GLUE_THRESHOLD);
    }
    if wasm32 && level >= OptLevel::O3 && !single_site && !pgo_site.is_hot() && !(resolved_callback && caller_size == 0) && info.threshold.is_none() {
        // On wasm32, direct calls have no prologue or callee-save overhead,
        // while duplicating multi-site non-leaf or outside-loop looping bodies
        // bloats module size (especially inside loops and for `#[inline]`
        // helpers, whose doubled + loop-boosted thresholds otherwise reach
        // 220..495). Outside loops, multi-site non-leaf looping helpers
        // amortize their call across loop iterations and still make calls of
        // their own, so keep them at `O2_THRESHOLD`. Acyclic leaf helpers and
        // in-loop looping leaf scanners stay uncapped so hot byte/getter/scan
        // loops continue to inline freely.
        if loop_depth == 0 && cd.has_loop && !cd.is_leaf() {
            threshold = threshold.min(O2_THRESHOLD);
        } else if !cd.is_leaf() || (cd.has_loop && loop_depth == 0) {
            threshold = threshold.min(O3_THRESHOLD);
        }
    }
    threshold += 4 * nconst_args;
    if level >= OptLevel::O2 && caller_size == 0 && info.threshold.is_none() {
        // A helper updating caller-local state through a pointer can force
        // a reload and a store every trip. Expose that state to promotion
        // in nested loops. Charge the full copy even for a short fast path.
        if level == OptLevel::O2 && decls.x86_64 && loop_depth >= 2 && has_stack_arg
            && d.linkage == Linkage::Local && !cd.has_loop && !cd.has_indirect_call
            && cd.non_cold_calls <= 4 && cd.slot_bytes <= 32 && cd.cost <= O2_NESTED_STACK_THRESHOLD
        {
            threshold = threshold.max(O2_NESTED_STACK_THRESHOLD);
        }
        let cap = pgo_hot_cap();
        match pgo_site {
            PgoSite::Hot => {
                let boosted = (threshold.saturating_mul(3) / 2).max(160);
                threshold = threshold.max(boosted.min(cap));
            }
            PgoSite::VeryHot => {
                let boosted = threshold.saturating_mul(2).max(220);
                threshold = threshold.max(boosted.min(cap));
            }
            _ => {}
        }
        // Inlining a higher-order walker whose callback/vtable parameter is a
        // known `SymbolAddr` devirtualizes its `call_indirect` into a direct
        // (and often inlineable) closure call and unlocks SROA/CSE.
        if resolved_callback {
            let cap = if loop_depth > 0 { 400 } else { 320 };
            let boosted = (threshold + (threshold / 2).max(60)).min(cap);
            threshold = threshold.max(boosted);
        }
    }
    if dropped && caller_size == 0 {
        threshold = threshold.max(DROPPED_RESULT_THRESHOLD);
    }
    if cd.is_simd_feature_leaf(d) {
        threshold = threshold.max(FEATURE_LEAF_MAX);
    }
    // A shared helper that needs a frame or still makes calls after
    // inlining can cost more to copy than to call.
    if decls.x86_64
        && level == OptLevel::O3
        && caller_size == 0
        && !single_site
        && !resolved_callback
        && !pgo_site.is_hot()
        && info.limit_shared
    {
        // A pair in a small wrapper can share a prologue. A hinted
        // constructor can expose a fill loop and its result buffer to
        // scalar replacement and stack promotion in the caller.
        let pair = paired && cd.body.layout.len() == 1 && cd.non_cold_calls == 1;
        let constructor = d.inline == InlineHint::Hint && cd.has_loop && cd.non_cold_calls <= 2
            && d.sig.params.first().is_some_and(|p| p.purpose == ArgPurpose::StructReturn);
        if (pair || constructor) && (1..=64).contains(&cd.slot_bytes) && !cd.has_indirect_call {
            threshold = threshold.min(O3_THRESHOLD);
        } else if cd.slot_bytes > 0 || (!cd.is_leaf() && nconst_args == 0) {
            let cap = if cd.slot_bytes > 0 && cd.non_cold_calls > 1 { SIZE_THRESHOLD } else { O2_THRESHOLD };
            threshold = threshold.min(cap);
        }
        // A large x86-64 function can accumulate many individually
        // cheap copies. Use the small O1 budget unless the arguments
        // specialize the body. In very large callers, apply it even to
        // what survives specialization. Preserve the SIMD leaf boost.
        if (caller_orig_size >= X86_VERY_LARGE_CALLER || (caller_orig_size >= BIG_CALLER && nconst_args == 0))
            && !cd.is_simd_feature_leaf(d)
        {
            threshold = threshold.min(O1_THRESHOLD);
        }
    }
    let o1_hot_fits = o1_hint_leaf && cd.hot_cost <= threshold && cd.cost <= O1_HINT_LEAF_MAX_TOTAL;
    let fits_direct = if o1_hint_leaf {
        (cd.fits(threshold) && cd.cost <= O1_HINT_LEAF_MAX_TOTAL) || o1_hot_fits
    } else {
        cd.fits(threshold)
    };
    if fits_direct && !pruned_only {
        let cost = if !consts.is_empty() && cd.cost > REPEAT_NOLOOP_COST {
            cd.cost.min(pruned_cost(cd.body, consts, decls, &cd.unrolled))
        } else {
            cd.cost
        };
        return Some((cost, false));
    }
    // What the constant arguments leave of the body.
    if !consts.is_empty() && cd.cost <= PRUNED_MAX * threshold {
        let pc = pruned_cost(cd.body, consts, decls, &cd.unrolled);
        if pc <= threshold && (!pruned_only || pc < cd.cost) {
            return Some((pc, false));
        }
    }
    if pruned_only {
        return None;
    }
    // Partial inlining: the fast side only (never for the function itself:
    // its out-of-line call is the slow side).
    if let Some(p) = &cd.partial && p.fast_cost <= threshold {
        return Some((p.fast_cost, true));
    }
    None
}

/// Inlining threshold for a callee whose product the caller destroys at
/// once (see [`dropped_at_once`]): a caller of at most
/// `DROPPED_RESULT_CALLER` (a `peek` wrapper) takes a callee up to
/// `DROPPED_RESULT_THRESHOLD`; inside that body, only the constructors
/// (functions that allocate themselves) follow, up to
/// `DROPPED_RESULT_NESTED`. Without the caller limit every `?` in a large
/// parser qualifies and the code grows by a tenth for nothing.
///
/// The callee taken first must allocate itself as well. What the caller
/// frees is otherwise not something this call built: `set.remove(k)` hands
/// back what was in the set and the caller drops it, and `BTreeMap::remove`
/// (995, no allocation in it) went into 25 small functions of carnet's
/// perf bench, a `MapAccess::next_value` of 457 into 32, where no
/// allocation met its release. A limit on the callee's call sites (32)
/// took `BTreeMap::insert` (170, 110 to 1 000 call sites) out of 500
/// `serialize_field` and `serialize_entry` instances as well, for 0.5% of
/// carnet's code. It was not kept: the local edit of a design node
/// serializes its patch through them, and over 16 runs at a machine load
/// of 50 to 200 its median was 1 to 2.5% above that of two builds without
/// the limit (which are 1.2% apart themselves): not shown to be free.
const DROPPED_RESULT_THRESHOLD: usize = 1500;
const DROPPED_RESULT_CALLER: usize = 80;
const DROPPED_RESULT_NESTED: usize = 400;
/// In a loop of a larger caller at O3, a callee with at most
/// `O3_FEW_SITES` call sites is taken up to `DROPPED_RESULT_LOOP`: a search
/// that returns its path in a `Vec`, of which the loop reads the length. Its
/// buffers are then made and dropped by one function, once per iteration,
/// and [`grow_on_stack`] keeps the small ones off the heap.
const DROPPED_RESULT_LOOP: usize = 400;

/// No caller grows past `MAX_CALLER_SIZE` by inlining (four times its own
/// size, or 3 000 more, below that), except by what `#[inline(always)]`
/// requires.
const MAX_CALLER_SIZE: usize = 60_000;

/// A local callee with one call site is taken until its caller is
/// `MOVED_BODY_ROOM` past its growth limit: the body moves, the program
/// does not grow. The limit fills in the order of the calls, so without
/// this room what stays out of line is whatever comes last. A derived
/// `visit_map` of a dozen fields calls one `next_value` instance per field
/// type, each with this one call site and a cost of 150 to 800: the one
/// for a skipped value took the last of the room, the one for `f64`, read
/// for every record, stayed a call. With the room, parsing and printing a
/// JSON document takes 2% fewer cycles and 0.35% fewer instructions; an
/// optimizing compiler built this way is the same size (88.61 MB of code
/// against 88.63 MB) and runs the same number of instructions.
const MOVED_BODY_ROOM: usize = 1500;

/// Extra IR budget an explicit `#[target_feature]` caller may spend past
/// `max_size` on small zero-slot acyclic leaf helpers (e.g. slice/iterator
/// helpers that would otherwise pay `vzeroupper` and YMM spills across an
/// out-of-line call).
const FEATURE_CALLER_LEAF_ROOM: usize = 1500;
/// Maximum copies of any single small zero-slot leaf helper admitted past
/// `max_size` via the explicit `#[target_feature]` caller exemption.
const FEATURE_CALLER_LEAF_MAX_COPIES: u32 = 8;

/// The O3 threshold for a callee with more than `O3_FEW_SITES` call sites.
const O3_THRESHOLD: usize = 110;
/// Very high fan-out at which a looping helper's slow side may stay out of
/// line behind a second replayable guard (see [`guard_split_plan`]).
const GUARD_SPLIT_SITES: u32 = 256;
/// O3 takes a callee with at most `O3_FEW_SITES` call sites up to
/// `O3_FEW_THRESHOLD` outside loops and `O3_FEW_LOOP_THRESHOLD` inside
/// (the loop bonus comes on top): a mid-size helper that few callers
/// share is copied a few times.
///
/// One threshold of 880 for every callee saved a compiler built at O3
/// 1.3% of its instructions over 110 and grew its code by a third (the
/// dynamic library of its 250 crates: 66.8 MB to 88.9 MB, 56.4 MB from
/// LLVM); the cycles did not follow the instructions. Measured on that
/// library type-checking four crates (instructions retired against the
/// LLVM build, geometric mean; size of the code):
///
/// * 110 for every callee: 1.0118, 66.8 MB; 880: 0.9992, 88.9 MB;
/// * 880 outside loops only: 0.9961, 83.3 MB. Loops gain nothing here
///   from the larger bodies: with 400 outside them, 110 inside gives
///   0.9987 and 76.6 MB, 250 inside 0.9997 and 78.8 MB;
/// * outside loops, 300 instead of 400: 1.0033, 74.6 MB;
/// * 400 only for a callee with at most 8 call sites: 0.9988, 73.5 MB
///   (at most 16: 0.9990, 74.8 MB; 4: 1.0023, 71.7 MB; 2: 1.0059,
///   69.4 MB);
/// * as chosen (250 inside loops, for such a callee only): 0.9983,
///   74.4 MB, and 1.023 of the LLVM build's cycles against 1.038.
///
/// The loop threshold is not 110: a JSON string scanner of 226 has to
/// fit in the loop of its three callers. Parsing and printing a document
/// runs 0.9% more instructions without it; with it, 0.15% fewer than
/// with 880 everywhere in 10.6% less code (1 178 160 to 1 052 720
/// bytes), the cycles within 0.4%. 300 outside loops costs that program
/// 1% of both.
///
/// The figures above are for `O3_FEW_SITES_WIDE` and
/// `O3_FEW_LOOP_THRESHOLD_WIDE`, which `FORGE_NO_FEW_SITES_LIMIT=1`
/// restores (with [`FEW_BENEFIT_COST`] off). On today's pipeline the
/// footprint budget and the benefit gate cover most of what the wider
/// limits bought: `forge build --release`, 4 instead of 8 sites and 165
/// instead of 250 in loops took realworld's `__text` from 936,944 to
/// 928,560 bytes for the same instructions and cycles (synbench +832).
const O3_FEW_THRESHOLD: usize = 400;
/// Outside loops, non-hot callers (`!loop_called && !rec_caller`) that are
/// neither tiny forwarding wrappers (`orig_size >= NONHOT_WRAPPER`) nor widely
/// shared themselves (`call_sites <= O3_FEW_SITES`) use
/// `O3_FEW_NONHOT_THRESHOLD` for unhinted few-site callees and cap `#[inline]`
/// doubling at `O3_NONHOT_HINT_CAP`. Keeping the caller-site guard prevents
/// shrinking a widely called helper below `O3_THRESHOLD` and triggering a
/// fan-out cascade into all of its callers.
const NONHOT_WRAPPER: usize = 6;
const O3_FEW_NOLOOP_THRESHOLD: usize = 200;
const O3_FEW_NONHOT_THRESHOLD: usize = O3_THRESHOLD;
const O3_NONHOT_HINT_CAP: usize = 250;
/// Outside loops at O3, duplicating a shared non-leaf callee (`non_cold_calls > 0`)
/// does not eliminate a stack frame or unlock loop opts, while multiplying glue code
/// and register pressure across callers. Charge a per-call penalty (capped) plus
/// stack-frame pressure against `O3_THRESHOLD` / `O3_NONLEAF_HINT_LIMIT`.
const O3_NONLEAF_CALL_PENALTY: usize = 25;
const O3_NONLEAF_HINT_LIMIT: usize = 180;
const O3_NONHOT_NONLEAF_HINT_LIMIT: usize = 140;
const O3_FEW_LOOP_THRESHOLD: usize = 165;
const O3_FEW_SITES: u32 = 4;
const O3_FEW_LOOP_THRESHOLD_WIDE: usize = 250;
const O3_FEW_SITES_WIDE: u32 = 8;

fn few_sites(tight: bool) -> u32 {
    if tight { O3_FEW_SITES } else { O3_FEW_SITES_WIDE }
}

/// The few-site gate (O3): a full copy above `FEW_BENEFIT_COST` (up to
/// `O3_FEW_THRESHOLD`) of an unhinted callee with 2 to `O3_FEW_SITES`
/// call sites, outside loops, is taken only when what survives of it
/// ([`surviving_cost`]: constants that prune it, stack slots that
/// scalarize, an allocation that meets its release, a resolved callback)
/// is no more than `FEW_BENEFIT_COST`, else its fast side if that fits,
/// or a call. Inside loops `O3_FEW_LOOP_THRESHOLD` (165, 247 with the
/// loop bonus) already keeps copies below what the gate would allow.
///
/// Left alone: leaf callees (no call outside cold code, see [`is_leaf`]:
/// `hash_one::<String>`, SipHash in 190 instructions, kept out of line ran
/// the hashmap bench program 1.1% more instructions and 2% more cycles),
/// read-only predicates (`predicate_path`), `#[inline]` and `Always`
/// callees, moved bodies (one site), forwarding wrappers (callers below
/// `FOOTPRINT_WRAPPER`, as for the footprint budget), recursive callers
/// and what they call (their bodies run once per turn of the recursion,
/// as for `BIG_CALLER`), and cold or cleanup sites.
///
/// `forge build --release`, with the narrower few-site limits against the
/// wider ones (interleaved, 61 runs of realworld, 41 of synbench,
/// medians): realworld 936,944 → 924,656 bytes (the gate: 928,560 →
/// 924,656), instructions +0.03%, cycles −0.4%; synbench 753,904 →
/// 750,768 bytes, instructions +0.1 to +0.5%, cycles the same. Gating leaf
/// callees too saved 4 KB more on realworld for +0.1% instructions and
/// +0.5% cycles; a limit of 250 instead of 180 saved less and cost
/// realworld 1.4% of its cycles. Off with `FORGE_NO_FEW_SITES_LIMIT=1` and
/// with `FORGE_INLINE_THRESHOLD`.
const FEW_BENEFIT_COST: usize = LARGE_CALLER_THRESHOLD;

/// Consider sharing an unhinted body of at least this cost between sites
/// outside loops in large callers.
const O3_DUPLICATE_COST: usize = 150;

fn costly_to_duplicate(f: &Function, decls: &ModuleDecls, grew: bool) -> bool {
    // Inlining can scalarize a by-value argument's private copy or resolve
    // an indirect call when the caller supplies the closure or its vtable.
    if f.sig.params.iter().any(|p| matches!(p.purpose, ArgPurpose::ByVal { .. })) {
        return false;
    }
    let mut costly = grew;
    for (b, i) in f.layout_insts() {
        match *f.inst(i) {
            InstData::CallIndirect { .. } => return false,
            InstData::Call { callee, .. } if !f.blocks[b.index()].cold => {
                let d = decls.func(callee);
                costly |= !d.cold && !d.noreturn;
            }
            InstData::Switch { table, .. } => costly |= f.switches[table.index()].cases.len() >= 8,
            InstData::StackAddr { slot, .. } => costly |= f.slots[slot.index()].size >= 256,
            _ => {}
        }
    }
    costly || (crate::util::may_have_loops(f) && !crate::util::analyses_loops(f).li().loops.is_empty())
}

/// A caller of this size (its own code and what it has taken so far, about
/// 1 KiB of machine code) copies a body that stays shared with other
/// callers only up to `LARGE_CALLER_THRESHOLD` outside loops
/// (`LARGE_CALLER_HINT` with an `#[inline]` hint), recursive or not: the
/// tighter limits of [`BIG_CALLER`] do not reach the members of a recursive
/// family or what they call, which in a large crate is most of the code.
/// What the arguments remove of the body is not counted (see
/// [`surviving_cost`]). Loops, callees that move and `Always` ones have no
/// part in this.
const LARGE_CALLER: usize = 256;
const LARGE_CALLER_THRESHOLD: usize = 180;
const LARGE_CALLER_HINT: usize = 250;
/// Once such copies have added as much as the caller's own code (and no
/// less than `LARGE_CALLER_COPIES`), the limits go down to these. Above the
/// 100 to 112 of the parsers' token functions, dozens of which one caller
/// takes (see `MANY_SITES`).
const LARGE_CALLER_SPENT: usize = 120;
const LARGE_CALLER_HINT_SPENT: usize = 180;
const LARGE_CALLER_COPIES: usize = 512;
/// An x86-64 caller with roughly 4 KiB of code before any copies.
const X86_VERY_LARGE_CALLER: usize = 1024;

/// [`InlinePolicy::ShareCallees`]: what may survive of a copy of a body that
/// stays shared with other callers, at a call outside loops and whatever
/// the size of the caller (`SHARED_HINT` with an `#[inline]` hint).
///
/// A compiler built at O3 with 16 CGUs per crate and no LTO (`__text` of
/// its dynamic library, 53.1 MB from LLVM; instructions it retires on four
/// type-checking runs):
///
/// * without: 66.2 MB;
/// * 180 and 300: 64.8 MB, 0.2 to 0.4% more instructions;
/// * as chosen: 63.9 MB, 0.4 to 1.0% more instructions, the cycles within
///   the noise between two builds of the same code;
/// * without the fast sides: the same size, 0.1% more instructions still;
/// * only at sites that run in half the calls or fewer: 65.5 MB.
const SHARED_THRESHOLD: usize = 110;
const SHARED_HINT: usize = 220;

/// The footprint budget of a caller: the shared copies it takes outside
/// loops may add as much as its own code, and no less than `FOOTPRINT_MIN`
/// (about 1 KiB of machine code). A copy that goes past it is taken only
/// if what survives of it ([`surviving_cost`]) is no more than an ordinary
/// O3 inline (`FOOTPRINT_LIMIT`), else its fast side or a call. That
/// includes the first copy of a large body into a small caller: it becomes
/// one more large function while the body stays for the other callers.
///
/// Charged are unhinted bodies and large `#[inline]` bodies (`cost > O3_THRESHOLD`)
/// of `FOOTPRINT_SITES` call sites or more (with fewer, copying into every one
/// removes the body) at calls that pass no stack slot or vector constant
/// (scalarization), in callers of at least `FOOTPRINT_WRAPPER` (below that, a
/// forwarding wrapper: syn's `ParseBuffer::parse::<Ident>` and quote's
/// `ToTokens` impls run once per token). Loops, moved bodies, `Always`,
/// `#[inline]` bodies up to `O3_THRESHOLD`, and small callees (`REPEAT_COST`)
/// are not charged; constants are, by what they
/// leave of the body. The budget keeps its own tally, apart from
/// `LARGE_CALLER`'s: only the charged copies actually taken add to it, by
/// what survives of them when that was asked. Past the budget, a body may
/// leave a replayable cold tail if its generic partial plan does not fit. The
/// check is one comparison per call site, and `surviving_cost` is asked
/// only past the budget. Off with
/// `FORGE_NO_INLINE_FOOTPRINT=1`.
///
/// `forge build --release`, `__text` / functions above 1 KiB, instructions
/// retired the same within noise: synbench 761,072 → 757,168 bytes, 201 →
/// 200; realworld 979,632 → 950,448 bytes, 213 → 209.
///
/// Tried: twice the caller's size (no change); a limit of 45 or charging
/// two-site callees (realworld +1.5% instructions: serde_json's number
/// parsing and sequence visitors); a limit of 80 or charging wrappers too
/// (synbench 752,624 and 754,928 bytes, median instructions +0.7%); only callers
/// already above `FOOTPRINT_MIN`, or that already took a copy (nearly no
/// change); `FOOTPRINT_MIN` at 128 (synbench +2%).
const FOOTPRINT_MIN: usize = 256;
const FOOTPRINT_SITES: u32 = 3;
const FOOTPRINT_WRAPPER: usize = 16;
const FOOTPRINT_LIMIT: usize = O3_THRESHOLD;

/// The benefit gate (O3): a full copy of a body above `BENEFIT_COST` that
/// stays shared with other call sites is taken only when the call
/// specializes it, i.e. when what survives of it ([`surviving_cost`]:
/// constant arguments that prune branches, stack slots that scalarize,
/// an allocation that meets its release, a resolved callback) is no more
/// than `BENEFIT_COST` (half more inside loops). Otherwise the call keeps
/// the callee's fast side (`partial_plan`, else a replayable cold tail as
/// in [`shared_cold_tail_cost`]) if that fits, or stays a call. It applies
/// to
///
/// * (a) error paths: a callee that returns only through cold code
///   (`Done::error_path`, an error constructor such as serde_json's
///   `read::error`, which carries `position_of_index`), or a site in a block
///   of the caller that reaches cold code and a return only through it
///   ([`error_blocks`]);
/// * (b) drop glue, and the members of a recursive function or family
///   called from outside it (the glue and `clone` of a recursive type:
///   `Hir`, `ClassSet`), in loops as well: the recursion stays a call, and
///   the copy only adds a second body. (No full copy on realworld or
///   synbench is this large today: their glue goes in as small wrappers.)
///
/// Plain large bodies with several sites are left to the footprint budget
/// (`FOOTPRINT_MIN`): gating them as well traded synbench cycles for size.
///
/// Never: `Always` callees, callees with one call site (a local one
/// moves), results dropped at once (an allocation meets its release, see
/// [`dropped_at_once`]), cold and cleanup sites (their own limits apply),
/// and read-only predicates outside error paths (`predicate_path`). The
/// check is O(1) per call site; `surviving_cost` is asked only of the
/// calls it covers. Off with `FORGE_NO_INLINE_BENEFIT=1`, with
/// `FORGE_INLINE_THRESHOLD`, and below O3.
const BENEFIT_COST: usize = O3_THRESHOLD;

/// Every path from the entry of `f` to a `return` passes a cold block (a
/// call of a `#[cold]` or diverging function, a trap), and some return is
/// reached that way: what `f` returns is built only on an error path. False
/// without such a path (a function that loops, or whose only `return` is
/// unreachable).
pub(crate) fn returns_through_cold(f: &Function, decls: &ModuleDecls) -> bool {
    returns_through_cold_with(f, decls, &|g| {
        let d = decls.func(g);
        d.noreturn || d.cold
    })
}

fn returns_through_cold_with(f: &Function, decls: &ModuleDecls, is_cold_callee: &impl Fn(FuncId) -> bool) -> bool {
    let Some(entry) = f.entry_block() else { return false };
    let is_return = |b: Block| f.terminator(b).is_some_and(|t| matches!(f.inst(t), InstData::Return { .. }));
    let mut seen = vec![false; f.blocks.len()];
    let mut stack = vec![entry];
    let mut cold = Vec::new();
    seen[entry.index()] = true;
    while let Some(b) = stack.pop() {
        if is_cold_block_with(f, b, decls, is_cold_callee) {
            cold.push(b);
            continue;
        }
        if is_return(b) {
            return false;
        }
        for s in f.successors(b) {
            if !seen[s.index()] {
                seen[s.index()] = true;
                stack.push(s);
            }
        }
    }
    // Positive evidence: a return behind one of the cold blocks reached.
    let mut seen = vec![false; f.blocks.len()];
    for &b in &cold {
        seen[b.index()] = true;
    }
    while let Some(b) = cold.pop() {
        if is_return(b) {
            return true;
        }
        for s in f.successors(b) {
            if !seen[s.index()] {
                seen[s.index()] = true;
                cold.push(s);
            }
        }
    }
    false
}

/// Per block of `f`: it is not cold itself, it reaches a cold block, and
/// every path from it to a `return` passes a cold block (the formatting in
/// front of a panic). A hot loop that reaches neither a return nor cold code
/// is not one. Empty when there is no such block, or when no `return` is
/// reached through hot code at all (a function that loops until it exits).
fn error_blocks(f: &Function, decls: &ModuleDecls) -> Vec<bool> {
    let n = f.blocks.len();
    let mut preds: Vec<SmallVec<[Block; 2]>> = vec![SmallVec::new(); n];
    let mut cold = vec![false; n];
    let mut hot = vec![false; n];
    let mut stack = Vec::new();
    let mut colds = Vec::new();
    for &b in &f.layout {
        cold[b.index()] = is_cold_block(f, b, decls);
        for s in f.successors(b) {
            preds[s.index()].push(b);
        }
        if cold[b.index()] {
            colds.push(b);
        } else if f.terminator(b).is_some_and(|t| matches!(f.inst(t), InstData::Return { .. })) {
            hot[b.index()] = true;
            stack.push(b);
        }
    }
    if stack.is_empty() || colds.is_empty() {
        return Vec::new();
    }
    while let Some(b) = stack.pop() {
        for &p in &preds[b.index()] {
            if !hot[p.index()] && !cold[p.index()] {
                hot[p.index()] = true;
                stack.push(p);
            }
        }
    }
    // The blocks that reach a cold block.
    let mut reach = vec![false; n];
    while let Some(b) = colds.pop() {
        for &p in &preds[b.index()] {
            if !reach[p.index()] && !cold[p.index()] {
                reach[p.index()] = true;
                colds.push(p);
            }
        }
    }
    let mut err = vec![false; n];
    let mut any = false;
    for &b in &f.layout {
        let e = reach[b.index()] && !hot[b.index()] && !cold[b.index()];
        err[b.index()] = e;
        any |= e;
    }
    if any { err } else { Vec::new() }
}

/// What the arguments of a call may remove of a body.
#[derive(Default)]
struct Specializes {
    /// Per param, the accesses through it and the address arithmetic for
    /// them (none if its address goes anywhere else): they disappear with a
    /// stack slot of the caller's.
    access: SmallVec<[u32; 4]>,
    /// Bitmask of entry params (`k < 64`) that are called directly or have a
    /// function pointer loaded through them (e.g. a `&dyn FnMut` vtable).
    callback_params: u64,
    /// Fallback when a callback param has index `>= 64`.
    callback_any: bool,
}

fn specializes(f: &Function) -> Specializes {
    let Some(entry) = f.entry_block() else { return Specializes::default() };
    let params = f.block_params(entry);
    let mut access: SmallVec<[Option<u32>; 4]> = SmallVec::from_elem(Some(0), params.len());
    // The param behind an address in one of its objects.
    let base = |mut v: Value| {
        for _ in 0..4 {
            v = f.resolve(v);
            match f.value_def(v) {
                ValueDef::Param(b, k) => return (b == entry).then_some(k as usize),
                _ => v = match *f.value_inst_data(v)? {
                    InstData::Unary { op: UnaryOp::NonNull, arg, .. } => arg,
                    InstData::Binary { op: BinaryOp::Iadd, args: [a, k] } if f.iconst_value(k).is_some() => a,
                    InstData::Binary { op: BinaryOp::Iadd, args: [k, a] } if f.iconst_value(k).is_some() => a,
                    _ => return None,
                },
            }
        }
        None
    };
    let mut callback_params = 0u64;
    let mut callback_any = false;
    for (_, i) in f.layout_insts() {
        let mut credit = |v: Value, n: u32| {
            if let Some(k) = base(v) {
                access[k] = access[k].map(|c| c + n);
            }
        };
        let addr = match *f.inst(i) {
            InstData::Load { addr, flags, .. } | InstData::Store { addr, flags, .. } if !flags.contains(MemFlags::VOLATILE) => {
                credit(addr, 1);
                Some(addr)
            }
            InstData::Unary { op: UnaryOp::NonNull, arg, .. } => Some(arg),
            InstData::Binary { op: BinaryOp::Iadd, args: [a, k] } if f.iconst_value(k).is_some() => {
                credit(a, 1);
                Some(a)
            }
            InstData::Icmp { .. } => continue,
            InstData::CallIndirect { callee, .. } => {
                let mut c = f.resolve(callee);
                if let Some(&InstData::Load { addr, .. }) = f.value_inst_data(c) {
                    c = addr;
                }
                if let Some(k) = base(c) {
                    if k < 64 {
                        callback_params |= 1u64 << k;
                    } else {
                        callback_any = true;
                    }
                }
                None
            }
            _ => None,
        };
        // A stored value, a call's argument: the address escapes there.
        let mut skip = addr.is_some();
        f.for_each_arg(i, |v| {
            if skip && Some(v) == addr {
                skip = false;
            } else if let Some(k) = base(v) {
                access[k] = None;
            }
        });
    }
    Specializes { access: access.iter().map(|c| c.unwrap_or(0)).collect(), callback_params, callback_any }
}

/// True when the caller passes a known `SymbolAddr` (function pointer or
/// vtable) to a parameter the callee uses for an indirect call.
fn resolves_callback(f: &Function, args: &[Value], sp: &Specializes) -> bool {
    if sp.callback_params == 0 && !sp.callback_any {
        return false;
    }
    args.iter().enumerate().any(|(k, &a)| {
        let matches_param = (k < 64 && (sp.callback_params & (1u64 << k)) != 0) || sp.callback_any;
        matches_param && matches!(f.value_inst_data(f.resolve(a)), Some(InstData::SymbolAddr { .. }))
    })
}

/// What of a copy of `callee` with `args` is left once the caller has
/// simplified it: the blocks that the constants leave, without the accesses
/// to the caller's stack slots. Zero if the copy resolves calls, or scalarizes
/// an argument passed by value.
fn surviving_cost(f: &Function, args: &[Value], callee: &Done<'_>, consts: &[(usize, u128)], cost: usize, meets: bool, decls: &ModuleDecls) -> usize {
    let arg = |a: Value| f.value_inst_data(f.resolve(a));
    let sp = &callee.specializes;
    if callee.body.sig.params.iter().any(|p| matches!(p.purpose, ArgPurpose::ByVal { .. }))
        || resolves_callback(f, args, sp)
    {
        return 0;
    }
    let mut left = if consts.is_empty() { cost } else { cost.min(pruned_cost(callee.body, consts, decls, &callee.unrolled)) };
    for (k, &a) in args.iter().enumerate() {
        left = left.saturating_sub(match arg(a) {
            Some(InstData::Iconst { .. } | InstData::Fconst { .. } | InstData::Vconst { .. } | InstData::SymbolAddr { .. } | InstData::TlsAddr { .. }) => 4,
            _ if slot_of(f, a).is_some() => 4 + sp.access.get(k).copied().unwrap_or(0) as usize,
            _ => 0,
        });
    }
    left.saturating_sub(if meets { O2_THRESHOLD } else { 0 })
}

/// A callee with at least `MANY_SITES` call sites is capped outside loops:
/// `MANY_SITES_THRESHOLD` (250) at O1/O2 or when `FORGE_INLINE_THRESHOLD` is
/// explicitly overridden, and `MANY_SITES_O3_THRESHOLD` (140) - or
/// `MANY_SITES_O3_NONLEAF_HINT_THRESHOLD` (120) for non-leaf `#[inline]`
/// helpers - at O3 (falling back to the fast side when partial inlining fits).
/// Above these limits, `#[inline]` doubling the threshold pulls 130–220 inst
/// bodies into dozens of callers where a call suffices (e.g. `pdf_writer`'s
/// `Dict::insert` / `Dict::pair`, large `#[inline]` crypto/codec helpers).
/// The O3 limits stay above hot default-threshold helpers (syn/quote token
/// helpers at 100–112 insts), while O1 keeps `250` so `O1_HINT_LEAF_MAX_TOTAL`
/// (160) still covers `Vec::push` / UTF-8 / iterator-step leaves.
const MANY_SITES: u32 = 16;
const MANY_SITES_THRESHOLD: usize = 250;
const MANY_SITES_O3_THRESHOLD: usize = 140;
const MANY_SITES_O3_NONLEAF_HINT_THRESHOLD: usize = 120;

/// What [`dropped_at_once`] needs of a function (rebuilt after every inlining).
struct DropInfo {
    /// `(from, to)`: a value loaded from slot `from` is stored into slot
    /// `to`, or `from` is copied to `to`.
    flows: Vec<(u32, u32)>,
    /// Deallocations of a pointer loaded from a slot.
    frees: Vec<(Inst, u32)>,
}

/// The stack slot `v` is an address in.
fn slot_of(f: &Function, v: Value) -> Option<u32> {
    let mut v = f.resolve(v);
    for _ in 0..4 {
        match *f.value_inst_data(v)? {
            InstData::StackAddr { slot, .. } => return Some(slot.0),
            InstData::Unary { op: UnaryOp::NonNull, arg, .. } => v = f.resolve(arg),
            InstData::Binary { op: BinaryOp::Iadd, args: [a, k] } if f.iconst_value(k).is_some() => v = f.resolve(a),
            _ => return None,
        }
    }
    None
}

/// At a loop call with a borrowed search key, use the regular O2 loop
/// budget. Inlining lets SROA see a key built on the stack and lets LICM
/// lift its loads out of the scan. Keep the smaller cross-crate limit for
/// calls that compare two elements fetched during the iteration.
fn loop_key_predicate(f: &Function, args: ValueList, body: &Function, depth: &[u32], call_depth: u32, home: &mut Option<Vec<Block>>) -> bool {
    let [a, b] = f.list(args) else { return false };
    if body.ro_args.len() != 2 || !matches!(body.sig.returns.as_slice(), [r] if r.ty == Type::I8) {
        return false;
    }
    [*a, *b].iter().any(|&v| {
        if slot_of(f, v).is_some() {
            return true;
        }
        let block = match f.value_def(f.resolve(v)) {
            ValueDef::Param(b, _) => b,
            ValueDef::Result(i, _) => {
                let blocks = home.get_or_insert_with(|| crate::util::inst_blocks(f));
                let Some(&b) = blocks.get(i.index()) else { return false };
                b
            }
            ValueDef::Alias(_) => unreachable!(),
        };
        depth.get(block.index()).is_some_and(|&d| d < call_depth)
    })
}

/// The stack slots `v` (or the pointer it is an offset of) was loaded
/// from, looking through block parameters (`srcs`: their incoming values).
fn loaded_slots(f: &Function, srcs: &FxHashMap<Value, SmallVec<[Value; 2]>>, v: Value, depth: u32, out: &mut SmallVec<[u32; 4]>) {
    let mut v = f.resolve(v);
    for _ in 0..4 {
        match f.value_inst_data(v) {
            Some(&InstData::Load { addr, .. }) => {
                if let Some(s) = slot_of(f, addr)
                    && !out.contains(&s)
                {
                    out.push(s);
                }
                return;
            }
            Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) => v = f.resolve(arg),
            Some(&InstData::Binary { op: BinaryOp::Iadd, args: [a, k] }) if f.iconst_value(k).is_some() => v = f.resolve(a),
            Some(_) => return,
            None => {
                if depth < 3 {
                    for &s in srcs.get(&v).map(|l| l.as_slice()).unwrap_or(&[]) {
                        loaded_slots(f, srcs, s, depth + 1, out);
                    }
                }
                return;
            }
        }
    }
}

fn drop_info(f: &Function, decls: &ModuleDecls) -> DropInfo {
    let mut info = DropInfo { flows: Vec::new(), frees: Vec::new() };
    // Every block: the ones inlined so far are not in the layout yet.
    let insts = || f.blocks.iter().flat_map(|b| b.insts.iter().copied());
    if !insts().any(|i| matches!(*f.inst(i), InstData::Call { callee, .. } if crate::heapfwd::callee_is(decls, callee, "__rust_dealloc"))) {
        return info;
    }
    let mut srcs: FxHashMap<Value, SmallVec<[Value; 2]>> = FxHashMap::default();
    for i in insts() {
        if f.inst(i).is_terminator() {
            f.for_each_dest(i, |bc| {
                // A block outside the layout can be dead code that still
                // passes arguments to a block whose parameters a pass
                // removed: those arguments flow nowhere.
                for (&a, &p) in f.list(bc.args).iter().zip(f.block_params(bc.block)) {
                    let a = f.resolve(a);
                    let e = srcs.entry(p).or_default();
                    if !e.contains(&a) {
                        e.push(a);
                    }
                }
            });
        }
    }
    let mut from: SmallVec<[u32; 4]> = SmallVec::new();
    for i in insts() {
        match *f.inst(i) {
            InstData::Store { value, addr, .. } => {
                let Some(y) = slot_of(f, addr) else { continue };
                from.clear();
                loaded_slots(f, &srcs, value, 0, &mut from);
                for &x in &from {
                    if x != y && !info.flows.contains(&(x, y)) {
                        info.flows.push((x, y));
                    }
                }
            }
            InstData::MemOp { kind: MemOpKind::Copy | MemOpKind::Move, args: [dst, src, _] } => {
                if let (Some(x), Some(y)) = (slot_of(f, src), slot_of(f, dst))
                    && x != y
                    && !info.flows.contains(&(x, y))
                {
                    info.flows.push((x, y));
                }
            }
            InstData::Call { callee, args } if crate::heapfwd::callee_is(decls, callee, "__rust_dealloc") => {
                from.clear();
                if let Some(&p) = f.list(args).first() {
                    loaded_slots(f, &srcs, p, 0, &mut from);
                }
                for &s in &from {
                    info.frees.push((i, s));
                }
            }
            _ => {}
        }
    }
    info
}

/// The call at `pos` of `b` fills a stack slot of `f` with something `f`
/// frees before it calls anything else: a pointer loaded from that slot
/// (or from a slot it is copied to) reaches `__rust_dealloc` on a path
/// without another call.
///
/// This is a value built to be thrown away (`input.parse::<T>().is_ok()`,
/// `if let Ok(op) = ahead.parse::<BinOp>()`: syn builds an `Error`, with
/// its message, for every failed attempt). With the callee inlined, the
/// allocation and the deallocation meet in one function and `heap2stack`
/// removes both; no size heuristic sees that.
fn dropped_at_once(f: &Function, decls: &ModuleDecls, info: &DropInfo, b: Block, pos: usize, call: Inst) -> bool {
    if info.frees.is_empty() {
        return false;
    }
    let InstData::Call { args, .. } = *f.inst(call) else { return false };
    let mut slots: SmallVec<[u32; 4]> = f.list(args).iter().filter_map(|&a| slot_of(f, a)).collect();
    if slots.is_empty() {
        return false;
    }
    let mut k = 0;
    while k < slots.len() {
        let s = slots[k];
        k += 1;
        for &(x, y) in &info.flows {
            if x == s && !slots.contains(&y) {
                slots.push(y);
            }
        }
    }
    let targets: SmallVec<[Inst; 4]> = info.frees.iter().filter(|(_, s)| slots.contains(s)).map(|&(i, _)| i).collect();
    if targets.is_empty() {
        return false;
    }
    let mut seen: SmallVec<[Block; 16]> = SmallVec::new();
    let mut work: SmallVec<[(Block, usize); 8]> = SmallVec::new();
    work.push((b, pos + 1));
    while let Some((x, start)) = work.pop() {
        if seen.len() > 48 {
            return false;
        }
        let insts = f.block_insts(x);
        let mut open = true;
        for &i in &insts[start.min(insts.len())..] {
            if targets.contains(&i) {
                return true;
            }
            match *f.inst(i) {
                InstData::Call { callee, .. } if !crate::heapfwd::callee_is(decls, callee, "__rust_dealloc") => {
                    open = false;
                    break;
                }
                InstData::CallIndirect { .. } => {
                    open = false;
                    break;
                }
                _ => {}
            }
        }
        if open {
            for s in f.successors(x) {
                if !f.blocks[s.index()].cold && !seen.contains(&s) {
                    seen.push(s);
                    work.push((s, 0));
                }
            }
        }
    }
    false
}

/// A stack-free loop with a single call can move into the caller at no
/// duplication cost, unless other arms could share its out-of-line body.
/// Estimate that opportunity by operations and the literals they use.
/// Hash at each use because CSE can place the same literal in different
/// blocks. A match only affects cost, never which function is called.
fn repeated_loop_leaves(callees: &Callees<'_, '_>) -> FxHashSet<FuncId> {
    use std::hash::{Hash, Hasher};

    let mut seen = FxHashMap::default();
    let mut repeated = FxHashSet::default();
    for &g in callees.direct {
        let Some(dn) = callees.get(g) else { continue };
        if !dn.has_loop || !dn.is_leaf() || dn.slot_bytes != 0 || dn.cost <= RARE_SINGLE_HOT_LOOP {
            continue;
        }
        let body = dn.body;
        let mut h = rustc_hash::FxHasher::default();
        body.sig.hash(&mut h);
        for (_, i) in body.layout_insts() {
            if matches!(body.inst(i), InstData::Iconst { .. }) {
                continue;
            }
            body.inst(i).opcode_name().hash(&mut h);
            body.for_each_arg(i, |v| {
                if let Some(c) = body.iconst_value(body.resolve(v)) {
                    c.hash(&mut h);
                }
            });
        }
        if let Some(first) = seen.insert(h.finish(), g) {
            repeated.insert(g);
            repeated.insert(first);
        }
    }
    repeated
}

/// What [`inline_into`] reports besides the size before inlining (see the fields of [`Done`]).
#[derive(Default)]
struct InlineOut {
    late: SmallVec<[FuncId; 2]>,
    repeat_capped: SmallVec<[FuncId; 2]>,
}

/// Inline profitable direct calls. If the body changes, return its
/// original cost for callers that may copy it.
fn inline_into(
    f: &mut Function,
    decls: &ModuleDecls,
    callees: &Callees<'_, '_>,
    level: OptLevel,
    caller_size: u8,
    out: &mut InlineOut,
) -> Option<usize> {
    let fid = callees.caller;
    let info = callees.info;
    let InlineOut { late, repeat_capped: capped_out } = out;
    // Quick exit: no call has an inlinable callee.
    // A body optimized in its own crate (`pre_opt`): its calls were judged
    // there, and the callees other crates define were judged against
    // their own callers. Looked at again, each copy of a call that the
    // crate's inliner made would take the callee (syn's code grew by a
    // quarter with proc_macro2's functions). What only the whole program
    // shows is a callee that became local with this one call site: it
    // moves here.
    let pre = f.pre_opt;
    let xoverride = crate::options().xcrate_inline;
    let xlimit = xoverride.unwrap_or(XCRATE_THRESHOLD);
    let xcrate = |g: FuncId| pre && xlimit > 0 && decls.from_another_module(fid, g);
    let judged = |g: FuncId| pre && !(decls.func(g).linkage == Linkage::Local && info.call_sites[g.index()] == 1 && !info.addr_taken.contains(g.index())) && !xcrate(g);
    let has_pgo_hot_site = crate::pgo::has_hot_pgo(f)
        && f.layout.iter().any(|&b| classify_pgo_site(f, b, info).is_hot());
    let any = callees.direct.iter().any(|&g| callees.get(g).is_some() && (!judged(g) || has_pgo_hot_site));
    if !any {
        return None;
    }
    let orig_size = crate::inline::inline_cost(f).max(1);
    // Check both sites before the first copy changes the caller.
    let pair = if decls.x86_64 && level == OptLevel::O3 && orig_size <= SIZE_THRESHOLD && f.layout.len() == 1 {
        let mut calls = f.layout_insts().filter_map(|(_, inst)| match *f.inst(inst) {
            InstData::Call { callee, .. } => Some(callee),
            _ => None,
        });
        match (calls.next(), calls.next(), calls.next()) {
            (Some(a), Some(b), None) if a == b && info.call_sites[a.index()] == 2
                && decls.func(a).linkage == Linkage::Local && !info.addr_taken.contains(a.index()) => Some(a),
            _ => None,
        }
    } else {
        None
    };
    let max_size = if level == OptLevel::O1 {
        (orig_size * 2).max(orig_size + 600).min(O1_MAX_CALLER_SIZE)
    } else {
        (orig_size * 4).max(orig_size + 3000).min(MAX_CALLER_SIZE)
    };
    // When an always-inline wrapper calls the same helper repeatedly,
    // copying only the first site can leave both the expanded wrapper and
    // its equally large callee live at every level of a doubling chain.
    // Check whether all its copies fit before committing the first one.
    let mut copies_needed = FxHashMap::default();
    if decls.func(fid).inline == InlineHint::Always {
        for g in direct_callees(f).filter(|&g| decls.func(g).inline == InlineHint::Always) {
            *copies_needed.entry(g).or_insert(0usize) += 1;
        }
    }
    let mut size = orig_size;
    let mut expansion = 0;
    let mut caller_slot_bytes: u32 = f.slots.iter().fold(0u32, |acc, s| acc.saturating_add(s.size));

    // Without a backward edge in the layout there is no loop.
    let (mut depth, mut loop_cond, mut loop_rare): (Vec<u32>, Vec<bool>, Vec<u8>) = if crate::util::may_have_loops(f) {
        let ana = crate::util::analyses_loops(f);
        let li = ana.li();
        let dt = ana.dt();
        let depth: Vec<u32> = (0..f.blocks.len()).map(|b| li.loop_depth(Block::new(b))).collect();
        let mut loop_cond = vec![false; f.blocks.len()];
        if !li.loops.is_empty() {
            let mut latches: Vec<SmallVec<[Block; 2]>> = Vec::with_capacity(li.loops.len());
            for lp in &li.loops {
                let mut ls = SmallVec::new();
                for &p in ana.cfg.preds(lp.header) {
                    if dt.is_reachable(p) && dt.dominates(lp.header, p) {
                        ls.push(p);
                    }
                }
                latches.push(ls);
            }
            for &b in &f.layout {
                if let Some(li_idx) = li.block_loop[b.index()] {
                    let ls = &latches[li_idx as usize];
                    if !ls.is_empty() && !ls.iter().all(|&p| dt.dominates(b, p)) {
                        loop_cond[b.index()] = true;
                    }
                }
            }
        }
        let loop_rare = if level >= OptLevel::O2 {
            loop_rare_blocks(f, decls, dt, li)
        } else {
            Vec::new()
        };
        (depth, loop_cond, loop_rare)
    } else {
        (vec![0; f.blocks.len()], vec![false; f.blocks.len()], Vec::new())
    };

    // Cleanup code (see `CLEANUP_THRESHOLD`); the blocks inlined there
    // are cleanup code as well.
    // Rarely executed blocks (see `rare_blocks`); the blocks inlined there
    // are as rare.
    let hot_fn = info.loop_called.contains(fid.index())
        || info.rec_called.contains(fid.index())
        || info.family_size[info.family[fid.index()] as usize] > 1;
    let nonhot_few = caller_size == 0 && info.few_limit && info.benefit && orig_size >= NONHOT_WRAPPER && !hot_fn && info.call_sites[fid.index()] <= O3_FEW_SITES;
    let mut rare: Vec<u8> = if level >= OptLevel::O3 {
        rare_blocks(f, decls)
    } else {
        Vec::new()
    };
    let mut in_pad: Vec<bool> = if decls.unwind { forge_ir::unwind::cleanup_blocks(f) } else { Vec::new() };
    let mut after: FxHashMap<Block, SmallVec<[Block; 4]>> = FxHashMap::default();
    let mut terminate_pads = TerminatePadCache::for_function(f, decls);
    // Visit hotter blocks before rare/conditional switch arms so caller growth
    // and `REPEAT_MAX` budgets go to hot sites first. Within each tier, keep
    // layout order.
    let mut work: Vec<Block> = if crate::pgo::has_hot_pgo(f) {
        // Visit hottest PGO blocks first (popped from back of `work`) so caller
        // growth and repeat budgets go to genuinely hot call sites first.
        let mut ordered: Vec<(u64, usize, Block)> = f
            .layout
            .iter()
            .enumerate()
            .map(|(idx, &b)| {
                let c = f.pgo_block_counts.get(b.index()).copied().unwrap_or(0);
                let sort_c = if c == crate::pgo::PGO_COUNT_UNKNOWN { 0 } else { c };
                (sort_c, idx, b)
            })
            .collect();
        ordered.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)));
        ordered.into_iter().map(|(_, _, b)| b).collect()
    } else if !rare.is_empty() || !loop_rare.is_empty() || loop_cond.iter().any(|&c| c) || (level == OptLevel::O1 && depth.iter().any(|&d| d > 0)) {
        // Explicit cases of a wide switch with a non-cold default are visited
        // after its default region (e.g. `match c { '*' => ..., _ => push(c) }`).
        let mut switch_case = vec![false; f.blocks.len()];
        let mut switch_default = vec![false; f.blocks.len()];
        let mut default_roots: SmallVec<[Block; 4]> = SmallVec::new();
        let mut case_roots: SmallVec<[Block; 8]> = SmallVec::new();
        for &b in &f.layout {
            if let Some(InstData::Switch { table, .. }) = f.terminator(b).map(|t| f.inst(t)) {
                let sw = &f.switches[table.index()];
                if sw.cases.len() >= 4 && !is_cold_block(f, sw.default.block, decls) {
                    if !switch_default[sw.default.block.index()] {
                        switch_default[sw.default.block.index()] = true;
                        default_roots.push(sw.default.block);
                    }
                    for &(_, bc) in &sw.cases {
                        if bc.block != sw.default.block && !switch_case[bc.block.index()] {
                            switch_case[bc.block.index()] = true;
                            case_roots.push(bc.block);
                        }
                    }
                }
            }
        }
        if !default_roots.is_empty() {
            let ana = crate::util::analyses_dom(f);
            let dt = ana.dt();
            let mark_dom = |roots: &[Block], dst: &mut [bool], blocked: &[bool]| {
                for &root in roots {
                    if !dt.is_reachable(root) {
                        continue;
                    }
                    let mut stack: SmallVec<[Block; 8]> = SmallVec::new();
                    stack.push(root);
                    while let Some(x) = stack.pop() {
                        dst[x.index()] = true;
                        for &child in &dt.children[x.index()] {
                            if !blocked[child.index()] && !dst[child.index()] && !is_cold_block(f, child, decls) {
                                stack.push(child);
                            }
                        }
                    }
                }
            };
            mark_dom(&default_roots, &mut switch_default, &switch_case);
            mark_dom(&case_roots, &mut switch_case, &switch_default);
        }
        let mut ordered: Vec<(u8, Block)> = f
            .layout
            .iter()
            .copied()
            .map(|b| {
                let r = if depth.get(b.index()).copied().unwrap_or(0) > 0 {
                    loop_rare.get(b.index()).copied().unwrap_or(0)
                } else {
                    rare.get(b.index()).copied().unwrap_or(0)
                };
                let lc = loop_cond.get(b.index()).copied().unwrap_or(false);
                let d = depth.get(b.index()).copied().unwrap_or(0);
                let is_def = switch_default[b.index()] && !switch_case[b.index()];
                let is_case = switch_case[b.index()];
                let prio = if d > 0 && !lc && r == 0 && !is_case {
                    0
                } else if r == 0 && !lc && !is_case {
                    1
                } else if r == 0 && is_def {
                    2
                } else if r == 0 && !is_case {
                    3
                } else if r == 1 && !is_case {
                    4
                } else if is_def {
                    5
                } else if r >= 3 {
                    7
                } else {
                    6
                };
                (prio, b)
            })
            .collect();
        ordered.sort_by_key(|&(prio, _)| prio);
        ordered.into_iter().rev().map(|(_, b)| b).collect()
    } else {
        f.layout.iter().rev().copied().collect()
    };
    // Blocks reached past constant branches; the others are never looked at (see `mark_live`).
    let mut live = vec![false; f.blocks.len()];
    if let Some(entry) = f.entry_block() {
        mark_live(f, &[entry], &mut live);
    }
    // Copies still allowed of callees a body inlined here kept as calls for `REPEAT_MAX`, as many as its cut-away part could hold.
    let mut reopened: SmallVec<[(FuncId, u32); 4]> = SmallVec::new();
    // Loop depth of the blocks of such a body (the others have the depth of their call site).
    let mut real_depth: FxHashMap<Block, u32> = FxHashMap::default();
    let mut changed = false;
    let mut count = 0usize;
    // Blocks of a body inlined for its dropped result: their calls were
    // judged in the callee and are looked at again only for the same reason
    // (the error constructor inside the parser that was just inlined).
    let mut dropped_only: rustc_hash::FxHashSet<Block> = Default::default();
    // Blocks of such a body (and what follows the calls inlined in them).
    let mut nested: rustc_hash::FxHashSet<Block> = Default::default();
    // Blocks of a body inlined at a call with constant arguments: a call
    // in them that the callee turned down is looked at again when it now
    // has constant arguments that cut its callee down (`pruned_cost`).
    let mut pruned_only: rustc_hash::FxHashSet<Block> = Default::default();
    // Blocks cloned from a callee whose body retained calls blocked by
    // `target_features_compatible` into a caller with strictly wider target
    // features: revisit for full inlining (even under `pre_opt`).
    let mut feature_reopened: rustc_hash::FxHashSet<Block> = Default::default();
    let mut dinfo: Option<DropInfo> = None;
    let mut key_home = None;
    let mut big: Option<CallerInfo> = None;
    // Copies taken per callee (see `REPEAT_MAX`).
    let mut repeats: FxHashMap<FuncId, u32> = FxHashMap::default();
    // The first block of the run each block belongs to (itself when absent):
    // blocks joined by a jump that is the only way in, and what follows an
    // inlined call. They all run when the first does.
    let mut runs = jump_runs(f);
    let run_of = |runs: &FxHashMap<Block, Block>, b: Block| runs.get(&b).copied().unwrap_or(b);
    // The runs a counted copy of each callee was taken in.
    let mut run_copies: SmallVec<[(FuncId, Block); 8]> = SmallVec::new();
    // Cost of the shared bodies copied outside loops (see `LARGE_CALLER`).
    let mut copies = 0usize;
    let mut repeated_leaves = None;
    // What the footprint budget has been charged (see `FOOTPRINT_MIN`).
    let mut footprint_copies = 0usize;
    // Extra cost and per-callee copy counts spent past `max_size` for small
    // acyclic leaves in explicit `#[target_feature]` callers.
    let mut feature_caller_leaf_cost = 0usize;
    let mut feature_caller_leaf_copies: FxHashMap<FuncId, u32> = FxHashMap::default();
    // Wave 24.2 per-caller incremental budgets for PGO `ColdFunc` helpers.
    let mut cold_fast_added = 0usize;
    let mut cold_loop_added = 0usize;
    let mut cold_loop_used: SmallVec<[FuncId; 4]> = SmallVec::new();
    let cold_wasm_o3 = decls.ptr_32 && level >= OptLevel::O3;
    let is_cold_callee = |g: FuncId| {
        let gd = decls.func(g);
        gd.cold || gd.noreturn || (cold_wasm_o3 && callees.get(g).is_some_and(|d| d.cold_return))
    };
    let cold_caller = cold_wasm_o3 && (decls.func(fid).cold || returns_through_cold_with(f, decls, &is_cold_callee));
    // Error blocks (see `error_blocks`); the blocks inlined there are
    // error blocks too.
    let mut errs: Vec<bool> = if caller_size == 0 && info.benefit { error_blocks(f, decls) } else { Vec::new() };
    // Only small callers can take a first dropped-result callee outside a
    // loop. A larger caller therefore has no nested dropped-result sites to
    // revisit either, unless it met one in a loop (see `DROPPED_RESULT_LOOP`).
    let mut swept = level < OptLevel::O2 || caller_size > 0 || orig_size > DROPPED_RESULT_CALLER;
    // Those calls: the last sweep decides about them.
    let mut waiting: SmallVec<[Inst; 4]> = SmallVec::new();
    loop {
        let Some(b) = work.pop() else {
            if swept {
                break;
            }
            // The destructor of a result is often a call itself (drop
            // glue), inlined after the call that produced the result was
            // looked at: one more sweep, for dropped results only.
            swept = true;
            // (A waiting call gave up its plan for this sweep.)
            if !changed && waiting.is_empty() {
                break;
            }
            let mut all: Vec<Block> = Vec::new();
            let mut stack: Vec<Block> = f.layout.iter().rev().copied().collect();
            while let Some(x) = stack.pop() {
                all.push(x);
                if let Some(list) = after.get(&x) {
                    stack.extend(list.iter().rev().copied());
                }
            }
            dropped_only.extend(all.iter().copied());
            work.extend(all.into_iter().rev());
            continue;
        };
        if !live[b.index()] || terminate_pads.is_committed(b) {
            continue;
        }
        let pgo_site = classify_pgo_site(f, b, info);
        let pgo_hot = pgo_site.is_hot();
        let cold_block = is_cold_block_with(f, b, decls, &is_cold_callee);
        let only = dropped_only.contains(&b);
        let block_ponly = pruned_only.contains(&b);
        let block_freopen = feature_reopened.contains(&b);
        let pad = in_pad.get(b.index()).copied().unwrap_or(false);
        let mut pick = None;
        let mut shared_copy = false;
        let mut footprint_charge = 0usize;
        let mut picked_feature_caller_leaf = false;
        let mut picked_cold_admit = ColdAdmit::None;
        let mut picked_simd_copy = false;
        for (pos, &i) in f.block_insts(b).iter().enumerate() {
            if let Some((callee, args)) = inline_target(f, i, decls) {
                if judged(callee) && !pgo_hot && !block_freopen {
                    continue;
                }
                let reopen = block_ponly && reopened.iter().any(|&(g, n)| g == callee && n > 0);
                let lvl_depth = if reopen { real_depth.get(&b).copied() } else { None }.unwrap_or_else(|| depth.get(b.index()).copied().unwrap_or(0));
                let d = decls.func(callee);
                let Some(dn) =
                    inline_candidate(decls.func(fid), f, callee, d, decls, callees, lvl_depth)
                else {
                    continue;
                };
                if d.inline == InlineHint::Always
                    && (!fits_expansion(expansion, dn.body)
                        || copies_needed.get(&callee).is_some_and(|&n| n.saturating_mul(expansion_nodes(dn.body)) > ALWAYS_INLINE_BUDGET))
                {
                    continue;
                }
                if !eh_inlinable(f, b, dn.body, decls) {
                    continue;
                }
                if !call_matches_signature(f, i, args, &dn.body.sig) {
                    continue;
                }
                let mut nconst = 0;
                let mut has_stack_arg = false;
                for &a in f.list(args) {
                    match f.value_inst_data(a) {
                        Some(InstData::StackAddr { .. }) => {
                            has_stack_arg = true;
                            nconst += 1;
                        }
                        Some(InstData::Iconst { .. } | InstData::Fconst { .. } | InstData::SymbolAddr { .. }) => nconst += 1,
                        _ => {}
                    }
                }
                let consts: SmallVec<[(usize, u128); 2]> =
                    f.list(args).iter().enumerate().filter_map(|(k, &a)| Some((k, f.iconst_value(f.resolve(a))? as u128))).collect();
                // A call its callee kept only for `REPEAT_MAX` is judged like any other.
                let ponly = block_ponly && !reopen;
                if ponly && consts.is_empty() {
                    continue;
                }
                // Inside a cold/error-only caller on wasm32, allow single-site
                // non-looping helpers (which eliminate the callee) and tiny
                // wrappers, but never duplicate multi-site or looping bodies.
                let cold = cold_block
                    || (cold_caller
                        && !(d.linkage == Linkage::Local
                            && info.call_sites[callee.index()] == 1
                            && !info.addr_taken.contains(callee.index())
                            && !dn.has_loop)
                        && (dn.has_loop || dn.cost > SIZE_THRESHOLD));
                let resolved_callback = resolves_callback(f, f.list(args), &dn.specializes);
                let mut cold_admit = ColdAdmit::None;
                let mut choice = if only && !waiting.contains(&i) {
                    None
                } else {
                    should_inline(
                        fid,
                        callee,
                        decls,
                        info,
                        dn,
                        level,
                        caller_size,
                        orig_size,
                        cold && !pad,
                        pad,
                        lvl_depth,
                        nconst,
                        has_stack_arg,
                        &consts,
                        ponly,
                        false,
                        pgo_site,
                        resolved_callback,
                        PGO_COLD_FAST_TAIL_BUDGET.saturating_sub(cold_fast_added),
                        PGO_COLD_LOOP_LEAF_BUDGET.saturating_sub(cold_loop_added),
                        cold_loop_used.contains(&callee),
                        &mut cold_admit,
                        pair == Some(callee),
                    )
                };
                // A constant index can prune a shared helper to a few SIMD
                // wrappers. Reopening them removes the ABI slots and calls
                // that triggered the shared-body and repeat limits.
                let mut simd_copy = false;
                if dn.has_feature_blocked_calls && decls.x86_64 && level == OptLevel::O3
                    && caller_size == 0 && info.threshold.is_none() && decls.func(fid).explicit_target_features
                    && !only && !cold && !pad && !pgo_site.is_cold() && !d.cold && !d.noreturn
                    && !consts.is_empty() && !dn.has_loop && !dn.has_indirect_call
                    && dn.cost <= PRUNED_MAX * FEATURE_LEAF_MAX
                    && unlocks_simd_leaves(d, dn, f, decls, callees)
                {
                    let cost = match choice {
                        Some((cost, false)) => cost,
                        _ => pruned_cost(dn.body, &consts, decls, &dn.unrolled),
                    };
                    if cost < dn.cost && cost <= FEATURE_LEAF_MAX {
                        choice = Some((cost, false));
                        simd_copy = true;
                    }
                }
                // Whether `choice` takes a SIMD feature leaf: judged by what
                // this site keeps of the body (see `Done::is_simd_feature_leaf_at`).
                let feature_leaf_site = |choice: Option<(usize, bool)>| choice.is_some_and(|(cost, partial)| dn.is_simd_feature_leaf_site(d, cost, partial));
                // The partial plan in `choice` is the callee's `cold_tail`.
                let mut cold_tail = false;
                if choice.is_none() && !pgo_site.is_cold() && !only && !ponly && lvl_depth == 0 && nonhot_few && !cold && !pad
                    && !d.cold && !d.noreturn
                    && dn.partial.is_none()
                    && (!xcrate(callee) || dn.cost <= COLD_TAIL_MAX)
                    && let Some(c) = shared_cold_tail_cost(dn, info.call_sites[callee.index()]).filter(|&c| c <= O3_FEW_NONHOT_THRESHOLD)
                {
                    choice = Some((c, true));
                    cold_tail = true;
                }
                let rtier = rare.get(b.index()).copied().unwrap_or(0);
                let is_rare = !pgo_hot && (rtier >= 2 || (rtier >= 1 && nonhot_few));
                // Expanding a shared helper on an unlikely arm can make the
                // enclosing fast path too big for its callers. Apply the
                // rare-site budget while the original caller still fits the
                // normal O3 threshold. Leave profiled and pre-optimized
                // bodies (which can carry vector loop versions) alone.
                let predicted_rare = f.blocks[b.index()].aside
                    && orig_size <= O3_THRESHOLD
                    && !pre
                    && !cold
                    && !pad
                    && f.pgo_entry_count.is_none()
                    && d.inline == InlineHint::None
                    && !dn.is_leaf()
                    && info.limit_shared;
                if level >= OptLevel::O3 && lvl_depth == 0 && (is_rare || predicted_rare) {
                    let d = decls.func(callee);
                    let single = d.linkage == Linkage::Local && info.call_sites[callee.index()] == 1 && !info.addr_taken.contains(callee.index());
                    if d.inline != InlineHint::Always {
                        if single {
                            if rtier >= 3
                                && (info.threshold.is_none() || (info.auto_speed_link && hot_fn && dn.has_loop))
                                && (size >= BIG_CALLER || caller_slot_bytes >= RARE_SINGLE_CALLER_SLOTS)
                                && let Some((cost, partial)) = choice
                            {
                                // A dispatcher that a loop or a recursion runs keeps
                                // its straight-line arms (see `RARE_SINGLE_HOT_LOOP`).
                                let heavy = if hot_fn {
                                    dn.has_loop && cost > RARE_SINGLE_HOT_LOOP
                                } else {
                                    cost > O3_THRESHOLD
                                        || dn.has_loop
                                        || dn.slot_bytes >= RARE_SINGLE_CALLEE_SLOTS
                                        || (!dn.is_leaf() && cost > O2_THRESHOLD)
                                };
                                if heavy {
                                    let base_limit = if hot_fn {
                                        RARE_SINGLE_HOT_LOOP
                                    } else if dn.slot_bytes >= RARE_SINGLE_CALLEE_SLOTS || dn.has_loop {
                                        RARE_SINGLE_HEAVY_THRESHOLD
                                    } else {
                                        RARE_SINGLE_THRESHOLD
                                    };
                                    let limit = base_limit + 4 * nconst;
                                    if cost > limit && (partial || !dn.fits(limit)) {
                                        // At the final link, moving a distinct leaf saves its
                                        // out-of-line copy. A hinted return through a stack slot
                                        // can also lose the slot and the stores to it. Spend at
                                        // most a quarter of the original caller on such copies.
                                        let can_move = info.auto_speed_link && !partial;
                                        let distinct_leaf = can_move && dn.is_leaf() && dn.slot_bytes == 0
                                            && !repeated_leaves.get_or_insert_with(|| repeated_loop_leaves(callees)).contains(&callee);
                                        let slot_result = can_move && d.inline == InlineHint::Hint
                                            && size + cost <= orig_size + orig_size / 4
                                            && d.sig.params.first().is_some_and(|p| p.purpose == ArgPurpose::StructReturn)
                                            && f.list(args).first().is_some_and(|&a| slot_of(f, a).is_some());
                                        if !distinct_leaf && !slot_result {
                                            choice = dn.partial.as_ref().filter(|p| p.fast_cost <= limit).map(|p| (p.fast_cost, true));
                                        }
                                    }
                                }
                            }
                        } else {
                            let limit = O2_THRESHOLD * if d.inline == InlineHint::Hint { 2 } else { 1 } + 4 * nconst;
                            choice = choice.filter(|&(cost, partial)| cost <= limit || (!partial && dn.fits(limit)));
                        }
                    }
                }
                // Inside loops at O2/O3, guard rare branches (e.g. arms of a
                // wide `match`/`switch`) and conditional branches in non-trivial
                // callers against inlining heavy multi-block, looping, or
                // stack-heavy helpers that blow up the hot loop's frame and
                // register pressure.
                let is_loop_cond = loop_cond.get(b.index()).copied().unwrap_or(false);
                let lrtier = loop_rare.get(b.index()).copied().unwrap_or(0);
                if level >= OptLevel::O2
                    && lvl_depth > 0
                    && !pgo_hot
                    && !cold
                    && !pad
                    && !ponly
                    && info.threshold.is_none()
                    && choice.is_some_and(|(_, partial)| !partial)
                    && decls.func(callee).inline != InlineHint::Always
                {
                    let d = decls.func(callee);
                    let (cost, _) = choice.unwrap();
                    let huge_caller = size >= LOOP_COND_HUGE_CALLER || caller_slot_bytes >= LOOP_COND_HUGE_SLOTS;
                    // Wave 22.1: A single-site local looping helper that receives >= 2 distinct
                    // caller stack-slot addresses (e.g. `&mut in_iter`, `&mut out_buf`,
                    // `&mut local_vars` in a decompressor state machine) moves into its sole
                    // caller with zero code duplication and unlocks SROA scalarization of those
                    // structs. Guarded against wide dispatchers (`single_loop_callees <= 2`).
                    // Verified in `wave22_eqprop_uge_and_sroa_inline.lean` §2 (T13–T18).
                    let single_local = d.linkage == Linkage::Local
                        && info.call_sites[callee.index()] == 1
                        && !info.addr_taken.contains(callee.index());
                    let sroa_single_loop_helper = level >= OptLevel::O3
                        && single_local
                        && dn.has_loop
                        && dn.slot_bytes < RARE_LOOP_SLOT_LIMIT
                        && distinct_stack_slot_args(f, f.list(args)) >= 2
                        && {
                            let mut seen: SmallVec<[FuncId; 4]> = SmallVec::new();
                            for &bb in &f.layout {
                                for &ins in f.block_insts(bb) {
                                    if let InstData::Call { callee: g, .. } = *f.inst(ins)
                                        && decls.func(g).linkage == Linkage::Local
                                        && decls.func(g).inline != InlineHint::Always
                                        && info.call_sites[g.index()] == 1
                                        && !info.addr_taken.contains(g.index())
                                        && callees.get(g).is_some_and(|gd| gd.has_loop && gd.cost > RARE_LOOP_NONLEAF_THRESHOLD)
                                        && !seen.contains(&g)
                                    {
                                        seen.push(g);
                                    }
                                }
                            }
                            seen.len() <= 2
                        };
                    let loop_limit = if sroa_single_loop_helper {
                        None
                    } else if resolved_callback && caller_size == 0 && dn.slot_bytes < RARE_LOOP_SLOT_LIMIT {
                        Some(220 + 4 * nconst)
                    } else if lrtier >= 2 || (lrtier >= 1 && huge_caller) {
                        let base_limit = if dn.has_loop {
                            RARE_LOOP_NONLEAF_THRESHOLD
                        } else if !dn.is_leaf() {
                            if d.inline == InlineHint::Hint && !dn.has_indirect_call && dn.non_cold_calls <= 1 && dn.slot_bytes < RARE_LOOP_SLOT_LIMIT {
                                RARE_LOOP_HINT_THRESHOLD
                            } else if d.drop_glue && ends_meet(dn, big.get_or_insert_with(|| caller_info(f, decls, callees))) {
                                GLUE_THRESHOLD
                            } else {
                                RARE_LOOP_NONLEAF_THRESHOLD
                            }
                        } else if dn.slot_bytes >= RARE_LOOP_SLOT_LIMIT {
                            RARE_LOOP_NONLEAF_THRESHOLD
                        } else {
                            RARE_LOOP_LEAF_THRESHOLD
                        };
                        Some(base_limit + 4 * nconst)
                    } else if is_loop_cond
                        && d.inline == InlineHint::None
                        && !dn.is_leaf()
                        && dn.predicate_path.is_none()
                        && (size >= LOOP_COND_CALLER || caller_slot_bytes >= LOOP_COND_HUGE_SLOTS)
                    {
                        if dn.slot_bytes >= LOOP_COND_SLOT_BYTES
                            || (caller_slot_bytes >= LOOP_COND_HUGE_SLOTS && dn.slot_bytes >= RARE_LOOP_SLOT_LIMIT)
                        {
                            Some(LOOP_COND_SLOT_CALLEE + 4 * nconst)
                        } else if dn.body.layout.len() >= 16 && (dn.has_loop || dn.allocs || huge_caller) {
                            Some(LOOP_COND_LARGE_NONLEAF + 4 * nconst)
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    if let Some(limit) = loop_limit
                        && cost > limit
                        && !dn.fits(limit)
                    {
                        choice = dn.partial.as_ref().filter(|p| p.fast_cost <= limit).map(|p| (p.fast_cost, true));
                    }
                }
                // A large caller, outside its loops (see `BIG_CALLER`).
                if level >= OptLevel::O3 && lvl_depth == 0 && !pgo_hot && size > BIG_CALLER && choice.is_some_and(|(cost, _)| cost > BIG_CALLER_THRESHOLD) {
                    let d = decls.func(callee);
                    let single = d.linkage == Linkage::Local && info.call_sites[callee.index()] == 1 && !info.addr_taken.contains(callee.index());
                    let ci = big.get_or_insert_with(|| caller_info(f, decls, callees));
                    if ci.settled && !(ci.single && size <= BIG_SINGLE_CALLER) && !single && d.inline != InlineHint::Always && !(ends_meet(dn, ci) && choice.is_some_and(|(cost, _)| cost <= BIG_CALLER_MEET)) {
                        let base = if dn.allocs || dn.frees { BIG_CALLER_THRESHOLD } else { BIG_PLAIN_CALLER_THRESHOLD };
                        let limit = base * if d.inline == InlineHint::Hint { 2 } else { 1 } + 4 * nconst;
                        let keep_shared = dn.costly_to_duplicate
                            && !ci.single
                            && decls.func(fid).inline != InlineHint::Always
                            && nconst == 0
                            && !f.list(args).iter().any(|&a| {
                                slot_of(f, a).is_some()
                                    || matches!(f.value_inst_data(a), Some(InstData::Vconst { .. } | InstData::TlsAddr { .. }))
                            });
                        choice = match choice {
                            Some((cost, false)) if keep_shared || (cost > limit && !dn.fits(limit)) => dn.partial.as_ref().filter(|p| p.fast_cost <= limit).map(|p| (p.fast_cost, true)),
                            c => c.filter(|&(cost, partial)| cost <= limit || (!partial && dn.fits(limit))),
                        };
                    }
                }
                // A body that stays shared, copied outside the loops of a
                // large caller (see `LARGE_CALLER`).
                shared_copy = false;
                footprint_charge = 0;
                let mut capped = false;
                // The full copy a footprint-charged site would take, and
                // what survives of it once asked (see `FOOTPRINT_MIN`).
                let mut charged: Option<(usize, Option<usize>)> = None;
                if level >= OptLevel::O3 && lvl_depth == 0 && !pgo_hot && choice.is_some_and(|(cost, partial)| !partial && cost > REPEAT_COST) {
                    let d = decls.func(callee);
                    let single = d.linkage == Linkage::Local && info.call_sites[callee.index()] == 1 && !info.addr_taken.contains(callee.index());
                    shared_copy = !single && d.inline != InlineHint::Always;
                    let shared_limit = if d.inline == InlineHint::Hint { SHARED_HINT } else { SHARED_THRESHOLD };
                    let large = size >= LARGE_CALLER && choice.is_some_and(|(cost, _)| cost > LARGE_CALLER_SPENT);
                    capped = shared_copy && info.share_callees && choice.is_some_and(|(cost, _)| cost > shared_limit);
                    let hint_exempt = d.inline == InlineHint::Hint && choice.is_some_and(|(cost, _)| cost <= O3_THRESHOLD);
                    let footprint_site = shared_copy
                        && info.footprint
                        && !hint_exempt
                        && orig_size >= FOOTPRINT_WRAPPER
                        && info.effective_sites(callee, d) >= FOOTPRINT_SITES
                        && !f.list(args).iter().any(|&a| {
                            matches!(f.value_inst_data(a), Some(InstData::Vconst { .. } | InstData::TlsAddr { .. }))
                        });
                    if footprint_site {
                        charged = choice.map(|(cost, _)| (cost, None));
                    }
                    let over = footprint_site && choice.is_some_and(|(cost, _)| footprint_copies + cost > orig_size.max(FOOTPRINT_MIN));
                    if capped || (shared_copy && large) || over {
                        let limit = match (d.inline == InlineHint::Hint, copies > orig_size.max(LARGE_CALLER_COPIES)) {
                            _ if !large => shared_limit,
                            (false, false) => LARGE_CALLER_THRESHOLD,
                            (true, false) => LARGE_CALLER_HINT,
                            (false, true) => LARGE_CALLER_SPENT,
                            (true, true) => LARGE_CALLER_HINT_SPENT,
                        };
                        let limit = if capped { limit.min(shared_limit) } else { limit };
                        let limit = if over { limit.min(FOOTPRINT_LIMIT) } else { limit };
                        let ci = big.get_or_insert_with(|| caller_info(f, decls, callees));
                        choice = choice
                            .filter(|&(cost, _)| {
                                dn.predicate_path.is_some() || {
                                    let left = surviving_cost(f, f.list(args), dn, &consts, cost, ends_meet(dn, ci), decls);
                                    if let Some(c) = charged.as_mut() {
                                        c.1 = Some(left);
                                    }
                                    left <= limit
                                }
                            })
                            .or_else(|| dn.partial.as_ref().filter(|p| p.fast_cost <= limit).map(|p| (p.fast_cost, true)));
                        // Past the footprint budget, try a replayable cold tail
                        // if the full copy and generic partial plan do not fit.
                        if over && choice.is_none() && (!xcrate(callee) || dn.cost <= COLD_TAIL_MAX) {
                            choice = replayable_cold_tail(dn).filter(|p| p.fast_cost <= limit).map(|p| (p.fast_cost, true));
                            cold_tail = choice.is_some();
                        }
                    }
                }
                if pad && decls.func(callee).inline != InlineHint::Always {
                    let pad_limit = if caller_size >= 2 && !decls.ptr_32 {
                        if dn.is_leaf() { COLD_GLUE_THRESHOLD } else { MIN_SIZE_THRESHOLD }
                    } else {
                        CLEANUP_THRESHOLD
                    };
                    choice = choice.filter(|&(cost, partial)| !partial && cost <= pad_limit);
                }
                if choice.is_some()
                    && xcrate(callee)
                    && decls.func(callee).inline != InlineHint::Always
                    && !feature_leaf_site(choice)
                {
                    let d = decls.func(callee);
                    let single = d.linkage == Linkage::Local && info.call_sites[callee.index()] == 1 && !info.addr_taken.contains(callee.index());
                    if !single {
                        let xlimit = if xoverride.is_none() && pgo_site == PgoSite::VeryHot {
                            let w28_eligible =
                                lvl_depth != 0 && level >= OptLevel::O3 && caller_size == 0 && !cold && !pad;
                            pgo_xcrate_very_hot(w28_eligible)
                        } else if xoverride.is_none() && pgo_site == PgoSite::Hot {
                            pgo_xcrate_hot()
                        } else if xoverride.is_none() && lvl_depth != 0 && loop_key_predicate(f, args, dn.body, &depth, lvl_depth, &mut key_home) {
                            O2_THRESHOLD + O2_THRESHOLD / 2
                        } else if xoverride.is_none() && level >= OptLevel::O3 && !decls.ptr_32 && !pgo_site.is_cold() {
                            if lvl_depth != 0 {
                                if dn.is_leaf() && !dn.has_loop {
                                    if d.inline == InlineHint::Hint { 72 } else { 48 }
                                } else if !dn.has_loop {
                                    if d.inline == InlineHint::Hint { 48 } else { 32 }
                                } else if dn.is_leaf() {
                                    40
                                } else {
                                    16
                                }
                            } else if !cold && !pad && !is_rare {
                                let hot_caller = info.loop_called.contains(fid.index());
                                if !dn.has_loop {
                                    if dn.is_leaf() {
                                        if d.inline == InlineHint::Hint {
                                            56
                                        } else if dn.slot_bytes == 0 && (hot_caller || (nconst > 0 && orig_size <= 48)) {
                                            48
                                        } else if nconst > 0 {
                                            24
                                        } else {
                                            20
                                        }
                                    } else if d.inline == InlineHint::Hint {
                                        24
                                    } else {
                                        xlimit
                                    }
                                } else if dn.is_leaf()
                                    && (info.call_sites[callee.index()] <= 16
                                        || (dn.slot_bytes == 0 && (nconst >= 1 || (hot_caller && orig_size <= 96))))
                                {
                                    36
                                } else {
                                    xlimit
                                }
                            } else {
                                xlimit
                            }
                        } else {
                            xlimit
                        };
                        let xlimit = if xoverride.is_none()
                            && caller_size == 0
                            && level >= OptLevel::O2
                            && !decls.ptr_32
                            && !pgo_site.is_cold()
                            && !cold
                            && !pad
                            && decls.func(fid).explicit_target_features
                            && dn.is_leaf()
                            && !dn.has_loop
                            && dn.slot_bytes == 0
                        {
                            let leaf_limit = if lvl_depth > 0 || info.loop_called.contains(fid.index()) {
                                REPEAT_COST
                            } else {
                                REPEAT_NOLOOP_COST
                            };
                            if dn.cost <= leaf_limit { xlimit.max(leaf_limit) } else { xlimit }
                        } else {
                            xlimit
                        };
                        let xlimit = if resolved_callback
                            && xoverride.is_none()
                            && caller_size == 0
                            && level >= OptLevel::O2
                            && !pgo_site.is_cold()
                            && !cold
                            && !pad
                            && dn.slot_bytes < RARE_LOOP_SLOT_LIMIT
                        {
                            xlimit.max(XCRATE_CALLBACK_LIMIT + 4 * nconst)
                        } else {
                            xlimit
                        };
                        let xfast = if xoverride.is_none() && level >= OptLevel::O3 && !decls.ptr_32 && !pgo_site.is_cold() && !cold && !pad && !is_rare && !dn.has_loop {
                            xlimit.max(16)
                        } else {
                            xlimit
                        };
                        choice = match choice {
                            Some((cost, false)) if cost > xlimit => {
                                let pruned = if xoverride.is_none()
                                    && level >= OptLevel::O3
                                    && !decls.ptr_32
                                    && !pgo_site.is_cold()
                                    && !cold
                                    && !pad
                                    && !is_rare
                                    && !consts.is_empty()
                                    && !dn.has_loop
                                    && dn.slot_bytes == 0
                                {
                                    let left = pruned_cost(dn.body, &consts, decls, &dn.unrolled);
                                    (left <= xlimit.max(24)).then_some((left, false))
                                } else {
                                    None
                                };
                                if pruned.is_some() {
                                    pruned
                                } else {
                                    let plan = dn.partial.as_ref().filter(|p| p.fast_cost <= xfast);
                                    cold_tail = plan.is_none();
                                    plan.or(dn.cold_tail.as_ref().filter(|p| dn.partial.is_none() && dn.cost <= COLD_TAIL_MAX && p.fast_cost <= xfast))
                                        .map(|p| (p.fast_cost, true))
                                }
                            }
                            c => c.filter(|&(cost, _)| cost <= xlimit),
                        };
                    }
                }
                // On wasm32, outside loops and in callers never invoked from a
                // loop, duplicating an unhinted looping helper across many call
                // sites bloats code size without loop payoff.
                if decls.ptr_32
                    && level >= OptLevel::O3
                    && lvl_depth == 0
                    && !info.loop_called.contains(fid.index())
                    && choice.is_some_and(|(cost, partial)| !partial && cost > 12)
                    && info.call_sites[callee.index()] >= MANY_SITES
                    && decls.func(callee).inline == InlineHint::None
                    && dn.has_loop
                {
                    choice = None;
                }
                // A callee with many call sites (see `MANY_SITES`).
                if lvl_depth == 0
                    && !pgo_hot
                    && info.call_sites[callee.index()] >= MANY_SITES
                    && decls.func(callee).inline != InlineHint::Always
                    && !feature_leaf_site(choice)
                {
                    let d = decls.func(callee);
                    let base = if level >= OptLevel::O3 && info.threshold.is_none() && !(resolved_callback && caller_size == 0) {
                        if !decls.ptr_32 && !hot_fn && orig_size >= BIG_CALLER && nconst == 0
                            && !dn.is_leaf()
                        {
                            REPEAT_NOLOOP_COST
                        } else if d.inline == InlineHint::Hint && !dn.is_leaf() {
                            MANY_SITES_O3_NONLEAF_HINT_THRESHOLD
                        } else {
                            MANY_SITES_O3_THRESHOLD
                        }
                    } else {
                        MANY_SITES_THRESHOLD
                    };
                    let limit = base + 4 * nconst;
                    if let Some((cost, partial)) = choice
                        && cost > limit
                        && (partial || !dn.fits(limit))
                    {
                        choice = dn.partial.as_ref()
                            .filter(|p| p.fast_cost <= limit)
                            .map(|p| (p.fast_cost, true));
                    }
                }
                // Outside loops: drop glue that frees nothing the caller
                // allocated, and shared callees in rare blocks (see
                // `COLD_GLUE_THRESHOLD` and `RARE_SHARED_THRESHOLD`).
                if level >= OptLevel::O2 && lvl_depth == 0 && !pgo_hot && choice.is_some() {
                    let d = decls.func(callee);
                    let single = d.linkage == Linkage::Local && info.call_sites[callee.index()] == 1 && !info.addr_taken.contains(callee.index());
                    if d.inline != InlineHint::Always && !single && info.effective_sites(callee, d) >= 2 {
                        let fits = |choice: Option<(usize, bool)>, limit: usize| {
                            choice.is_some_and(|(cost, partial)| cost <= limit + 4 * nconst || (!partial && dn.fits(limit + 4 * nconst)))
                        };
                        if d.drop_glue {
                            let limit = if orig_size >= BIG_CALLER { BIG_CALLER_GLUE_THRESHOLD } else { COLD_GLUE_THRESHOLD };
                            if !fits(choice, limit) && !ends_meet(dn, big.get_or_insert_with(|| caller_info(f, decls, callees))) {
                                choice = None;
                            }
                        }
                        // An allocation and its release brought together keep
                        // their limit in a rare block too.
                        if level >= OptLevel::O3
                            && is_rare
                            && !fits(choice, RARE_SHARED_THRESHOLD)
                            && choice.is_some()
                            && !dn.is_leaf()
                            && !(resolved_callback && caller_size == 0 && dn.cost <= 220)
                            && !(d.drop_glue && ends_meet(dn, big.get_or_insert_with(|| caller_info(f, decls, callees))))
                        {
                            choice = None;
                        }
                    }
                }
                // What survives of the full copy at this site, once asked
                // (by the footprint rule or a benefit gate), with its cost.
                let mut survived: Option<(usize, usize)> = charged.and_then(|(c, left)| left.map(|l| (c, l)));
                // A large shared copy needs a benefit (see `BENEFIT_COST`).
                let mut gated = false;
                if info.benefit
                    && !cold
                    && !pad
                    && !ponly
                    && choice.is_some_and(|(cost, partial)| !partial && cost > BENEFIT_COST)
                    && info.effective_sites(callee, decls.func(callee)) >= 2
                    && decls.func(callee).inline != InlineHint::Always
                {
                    let d = decls.func(callee);
                    let fam = info.family[callee.index()];
                    // A recursive family, or a directly recursive callee
                    // (looked at last: it walks the body).
                    let recursive_type = || {
                        (info.family_size[fam as usize] > 1 && fam != info.family[fid.index()])
                            || (callee != fid && direct_callees(dn.body).any(|g| g == callee))
                    };
                    let error = dn.error_path || errs.get(b.index()).copied().unwrap_or(false);
                    if error || d.drop_glue || recursive_type() {
                        let limit = if lvl_depth > 0 { BENEFIT_COST + BENEFIT_COST / 2 } else { BENEFIT_COST };
                        let (cost, _) = choice.unwrap();
                        let benefit = (dn.predicate_path.is_some() && !error) || {
                            let left = survived.filter(|s| s.0 == cost).map_or_else(
                                || {
                                    let ci = big.get_or_insert_with(|| caller_info(f, decls, callees));
                                    surviving_cost(f, f.list(args), dn, &consts, cost, ends_meet(dn, ci), decls)
                                },
                                |s| s.1,
                            );
                            survived = Some((cost, left));
                            if let Some(c) = charged.as_mut().filter(|c| c.0 == cost) {
                                c.1 = Some(left);
                            }
                            left <= limit
                        };
                        if !benefit {
                            gated = true;
                            choice = dn.partial.as_ref().filter(|p| p.fast_cost <= limit).map(|p| (p.fast_cost, true));
                            // Else the fast side of a replayable cold tail, as
                            // the footprint rule does.
                            if choice.is_none() && (!xcrate(callee) || dn.cost <= COLD_TAIL_MAX) {
                                choice = shared_cold_tail_cost(dn, info.call_sites[callee.index()]).filter(|&c| c <= limit).map(|c| (c, true));
                                cold_tail = choice.is_some();
                            }
                        }
                    }
                }
                // Outside loops at O3, penalize copying shared multi-call non-leaf
                // bodies into callers that are not themselves widely shared helpers
                // (avoiding the fan-out cascade where shrinking a hot helper pushes
                // it below `O3_THRESHOLD`).
                // - In non-hot callers (`!hot_fn`): gate multi-call bodies above
                //   `O2_THRESHOLD` (`non_cold_calls >= 2`).
                // - In hot callers (loop-called or recursive parsers like `syn` /
                //   `serde_json`): preserve compact `<= O3_THRESHOLD` helpers and
                //   only gate bloated multi-call bodies (`cost > O3_THRESHOLD` or
                //   large frames `slot_bytes >= 128`).
                if level >= OptLevel::O3
                    && info.few_limit
                    && lvl_depth == 0
                    && !pgo_hot
                    && !cold
                    && !pad
                    && !ponly
                    && info.call_sites[fid.index()] <= O3_FEW_SITES
                    && info.threshold.is_none()
                    && choice.is_some_and(|(cost, partial)| !partial && cost > O2_THRESHOLD)
                {
                    let d = decls.func(callee);
                    let single = d.linkage == Linkage::Local
                        && info.call_sites[callee.index()] == 1
                        && !info.addr_taken.contains(callee.index());
                    let (cost, _) = choice.unwrap();
                    let heavy_nonleaf = if hot_fn {
                        dn.non_cold_calls >= 2 && (cost > O3_THRESHOLD || dn.slot_bytes >= 128)
                    } else {
                        dn.non_cold_calls >= 3
                            || (dn.non_cold_calls >= 2 && (cost > O3_THRESHOLD || dn.slot_bytes >= 64))
                    };
                    let unlocks_features = dn.has_feature_blocked_calls
                        && !target_features_compatible(d, dn.body, decls.func(fid), f, decls);
                    if !single
                        && d.inline != InlineHint::Always
                        && !unlocks_features
                        && heavy_nonleaf
                        && !dn.has_indirect_call
                        && dn.predicate_path.is_none()
                    {
                        let ci = big.get_or_insert_with(|| caller_info(f, decls, callees));
                        let left = survived.filter(|s| s.0 == cost).map_or_else(
                            || surviving_cost(f, f.list(args), dn, &consts, cost, ends_meet(dn, ci), decls),
                            |s| s.1,
                        );
                        survived = Some((cost, left));
                        let calls = dn.non_cold_calls.min(5) as usize;
                        let call_pen = calls * O3_NONLEAF_CALL_PENALTY;
                        let slot_pen = (dn.slot_bytes as usize / 32).min(40);
                        let limit = if d.inline == InlineHint::Hint {
                            if hot_fn { O3_NONLEAF_HINT_LIMIT } else { O3_NONHOT_NONLEAF_HINT_LIMIT }
                        } else {
                            O3_THRESHOLD
                        };
                        if left + call_pen + slot_pen > limit {
                            gated = true;
                            choice = dn.partial.as_ref().filter(|p| p.fast_cost <= limit).map(|p| (p.fast_cost, true));
                            if choice.is_none() && (!xcrate(callee) || dn.cost <= COLD_TAIL_MAX) {
                                choice = shared_cold_tail_cost(dn, info.effective_sites(callee, d))
                                    .filter(|&c| c <= limit)
                                    .map(|c| (c, true));
                                cold_tail = choice.is_some();
                            }
                        }
                    }
                }
                // A mid-size few-site copy needs a benefit (see `FEW_BENEFIT_COST`).
                if info.few_gate
                    && !gated
                    && !pgo_hot
                    && !cold
                    && !pad
                    && !ponly
                    && lvl_depth == 0
                    && orig_size >= FOOTPRINT_WRAPPER
                    && choice.is_some_and(|(cost, partial)| !partial && cost > FEW_BENEFIT_COST)
                    && (2..=O3_FEW_SITES).contains(&info.effective_sites(callee, decls.func(callee)))
                    && matches!(decls.func(callee).inline, InlineHint::None)
                    && !dn.is_leaf()
                    && (big.get_or_insert_with(|| caller_info(f, decls, callees)).settled
                        || size >= LARGE_CALLER)
                {
                    let (cost, _) = choice.unwrap();
                    let limit = FEW_BENEFIT_COST;
                    let benefit = dn.predicate_path.is_some() || {
                        let left = survived.filter(|s| s.0 == cost).map_or_else(
                            || {
                                let ci = big.as_ref().unwrap();
                                surviving_cost(f, f.list(args), dn, &consts, cost, ends_meet(dn, ci), decls)
                            },
                            |s| s.1,
                        );
                        if let Some(c) = charged.as_mut().filter(|c| c.0 == cost) {
                            c.1 = Some(left);
                        }
                        left <= limit
                    };
                    if !benefit {
                        gated = true;
                        choice = dn.partial.as_ref().filter(|p| p.fast_cost <= limit).map(|p| (p.fast_cost, true));
                    }
                }
                // Keep the accepted fast path at a normal call. The whole
                // original body is only needed on its diverging cold side.
                // Leave loops, known arguments and stack scalarization to
                // full inlining.
                if level >= OptLevel::O2 && lvl_depth == 0 && !cold && !pad && !xcrate(callee) && nconst == 0 && f.slots.is_empty()
                    && info.call_sites[callee.index()] >= 3
                    && decls.func(callee).inline != InlineHint::Always
                    && choice.is_some_and(|(_, partial)| !partial)
                    && !f.list(args).iter().any(|&a| matches!(f.value_inst_data(a), Some(InstData::Vconst { .. } | InstData::TlsAddr { .. })))
                    && let Some(cost) = shared_cold_tail_cost(dn, info.call_sites[callee.index()])
                {
                    choice = Some((cost, true));
                    cold_tail = true;
                }
                let mut dropped = false;
                let inner = nested.contains(&b);
                let looped = dn.allocs
                    && lvl_depth > 0
                    && level == OptLevel::O3
                    && !decls.ptr_32
                    && dn.cost <= DROPPED_RESULT_LOOP
                    && info.effective_sites(callee, decls.func(callee)) <= O3_FEW_SITES;
                let fits = looped
                    || dn.allocs && if inner {
                    dn.cost <= DROPPED_RESULT_NESTED
                } else {
                    orig_size <= DROPPED_RESULT_CALLER
                };
                // (A call that `SHARED_THRESHOLD` or a benefit gate cut down to
                // its fast side still takes the whole body of a result that is
                // dropped at once.)
                if (choice.is_none() || capped || gated || looped) && choice.is_none_or(|(_, partial)| partial) && !pgo_site.is_cold() && !ponly && level >= OptLevel::O2 && caller_size == 0 && !cold && fits && f.list(args).iter().any(|&a| slot_of(f, a).is_some()) {
                    let di = dinfo.get_or_insert_with(|| drop_info(f, decls));
                    let hit = dropped_at_once(f, decls, di, b, pos, i);
                    if !hit && looped && !only {
                        // Its drop may still be a call.
                        choice = None;
                        waiting.push(i);
                        swept = false;
                    }
                    if hit {
                        let mut dummy_cold = ColdAdmit::None;
                        let whole = should_inline(
                            fid,
                            callee,
                            decls,
                            info,
                            dn,
                            level,
                            caller_size,
                            orig_size,
                            cold,
                            pad,
                            lvl_depth,
                            nconst,
                            has_stack_arg,
                            &consts,
                            false,
                            true,
                            pgo_site,
                            resolved_callback,
                            0,
                            0,
                            true,
                            &mut dummy_cold,
                            false,
                        )
                        .filter(|&(_, partial)| !partial);
                        dropped = whole.is_some();
                        if dropped {
                            choice = whole;
                        }
                    }
                }
                let feature_leaf = feature_leaf_site(choice);
                if let Some((cost, partial)) = choice {
                    let rep_cost = if (lvl_depth == 0 && !info.loop_called.contains(fid.index())) || (decls.ptr_32 && dn.has_loop) {
                        REPEAT_NOLOOP_COST
                    } else {
                        REPEAT_COST
                    };
                    let counted = cost > rep_cost && !dropped && !feature_leaf
                        && (!simd_copy || partial) && d.inline != InlineHint::Always;
                    let hinted_o3_loop = level == OptLevel::O3
                        && caller_size == 0
                        && !decls.ptr_32
                        && lvl_depth > 0
                        && lrtier == 0
                        && !cold
                        && !pad
                        && decls.func(callee).inline == InlineHint::Hint
                        && cost <= REPEAT_HINT_LOOP_COST
                        && dn.slot_bytes <= REPEAT_HINT_LOOP_MAX_SLOTS
                        && dn.non_cold_calls <= REPEAT_HINT_LOOP_MAX_CALLS;
                    let rep_limit = if pgo_site == PgoSite::VeryHot || hinted_o3_loop { REPEAT_MAX + 2 } else { REPEAT_MAX };
                    // (See `REPEAT_MAX` for the sites that run with a copy already taken.)
                    let same_run = rep_cost == REPEAT_COST && run_copies.contains(&(callee, run_of(&runs, b)));
                    if counted && !same_run
                        && let Some(&taken) = repeats.get(&callee)
                        && taken >= rep_limit
                    {
                        let literal = taken < REPEAT_MAX + 2
                            && level >= OptLevel::O2 && caller_size == 0 && !pgo_site.is_cold() && !cold && !pad
                            && nconst != 0 && !dn.has_loop && dn.slot_bytes == 0 && cost <= O3_THRESHOLD
                            && folds_literal_length(f, args, dn.body, decls);
                        if !literal {
                            choice = None;
                            if !capped_out.contains(&callee) {
                                capped_out.push(callee);
                            }
                        }
                    }
                }
                if choice.is_some() && catches_in_pad(f, b, dn.body, decls) {
                    choice = None;
                }
                if let Some((cost, partial)) = choice {
                    let always = decls.func(callee).inline == InlineHint::Always;
                    let d = decls.func(callee);
                    let moved = d.linkage == Linkage::Local && info.call_sites[callee.index()] == 1 && !info.addr_taken.contains(callee.index());
                    // Inside an explicit `#[target_feature]` function (e.g.
                    // `vectorize_avx2` after adopting a large `#[inline(always)]`
                    // body and SIMD feature leaves), leaving tiny register-only
                    // acyclic leaf helpers such as stdlib slice/iterator methods
                    // (`as_chunks_mut`, `chunks_exact_mut`, `ChunksMut::next`,
                    // `as_chunks`) out of line costs a `call`, `vzeroupper`,
                    // vector-register spills, and `sret` stack traffic.
                    // Require `dn.slot_bytes == 0` so stack-slot-bearing callees
                    // cannot introduce stack traffic or split wide vector stores
                    // in large SIMD callers (e.g. ChaCha20 `impl_avx2`), and
                    // bound this exemption to `MAX_CALLER_SIZE`, a fixed extra
                    // IR budget (`FEATURE_CALLER_LEAF_ROOM`), and a per-callee
                    // copy cap (`FEATURE_CALLER_LEAF_MAX_COPIES`).
                    let fits_normal = size + cost <= max_size
                        || ((always || feature_leaf) && size + cost <= 200_000)
                        || (dropped && size + cost <= max_size + DROPPED_RESULT_THRESHOLD)
                        || (moved && size + cost <= (max_size + MOVED_BODY_ROOM).min(MAX_CALLER_SIZE));
                    let leaf_limit = if lvl_depth > 0 || info.loop_called.contains(fid.index()) {
                        REPEAT_COST
                    } else {
                        REPEAT_NOLOOP_COST
                    };
                    let by_feature_caller_leaf = !fits_normal
                        && caller_size == 0
                        && level >= OptLevel::O2
                        && !decls.ptr_32
                        && !pgo_site.is_cold()
                        && !cold
                        && !pad
                        && !partial
                        && decls.func(fid).explicit_target_features
                        && dn.is_leaf()
                        && !dn.has_loop
                        && dn.slot_bytes == 0
                        && dn.cost <= leaf_limit
                        && size + cost <= MAX_CALLER_SIZE
                        && feature_caller_leaf_cost + cost <= FEATURE_CALLER_LEAF_ROOM
                        && feature_caller_leaf_copies.get(&callee).copied().unwrap_or(0)
                            < FEATURE_CALLER_LEAF_MAX_COPIES;
                    if fits_normal || by_feature_caller_leaf {
                        picked_feature_caller_leaf = by_feature_caller_leaf;
                        picked_cold_admit = cold_admit;
                        let admitted_partial = partial;
                        // A very widely shared looping helper that would
                        // otherwise be fully inlined here keeps only the fast
                        // side of a second replayable guard; the slow side
                        // stays an out-of-line call. Callee-only predicates
                        // were settled when the plan was made. Check the plan
                        // first: the site checks below are common and rare.
                        let selected = if !admitted_partial
                            && let Some(p) = dn.guard_split.as_deref()
                            && size + cost <= max_size
                            && level == OptLevel::O3
                            && orig_size >= LARGE_CALLER
                            && lvl_depth == 0
                            && !pgo_hot
                            && !cold
                            && !pad
                            && !only
                            && !ponly
                            && !dropped
                            && !resolved_callback
                            && !xcrate(callee)
                            && info.call_sites[fid.index()] <= O3_FEW_SITES
                            && consts.is_empty()
                        {
                            Some(p)
                        } else if admitted_partial {
                            if cold_tail { dn.cold_tail.as_ref() } else { dn.partial.as_ref() }
                        } else {
                            None
                        };
                        picked_simd_copy = simd_copy && selected.is_none();
                        // A split keeps the full copy's charge: it occupies
                        // the admission it was judged under.
                        footprint_charge = match charged {
                            Some((c, left)) if !dropped && !admitted_partial && c == cost => left.unwrap_or(cost),
                            _ => 0,
                        };
                        pick = Some((pos, i, callee, dn, cost, admitted_partial, dropped, !consts.is_empty(), selected, lvl_depth));
                        break;
                    }
                }
            }
        }
        let Some((pos, call, callee, dn, cost, admitted_partial, dropped, had_consts, plan, site_depth)) = pick else { continue };
        if picked_feature_caller_leaf {
            feature_caller_leaf_cost += cost;
            *feature_caller_leaf_copies.entry(callee).or_insert(0) += 1;
        }
        match picked_cold_admit {
            ColdAdmit::FastTail => {
                // Charge full callee raw cost (`dn.cost`), even if a downstream
                // partial plan replaced `cost`.
                cold_fast_added = cold_fast_added.saturating_add(dn.cost);
            }
            ColdAdmit::LoopLeaf => {
                cold_loop_added = cold_loop_added.saturating_add(dn.cost);
                if !cold_loop_used.contains(&callee) {
                    cold_loop_used.push(callee);
                }
            }
            ColdAdmit::None => {}
        }
        if block_ponly && let Some(r) = reopened.iter_mut().find(|r| r.0 == callee && r.1 > 0) {
            r.1 -= 1;
        }
        dinfo = None;
        let body = dn.body;
        let actual_partial = plan.is_some();
        let slow = plan.map(|p| (p, callee));
        let rep_cost = if (site_depth == 0 && !info.loop_called.contains(fid.index())) || (decls.ptr_32 && dn.has_loop) {
            REPEAT_NOLOOP_COST
        } else {
            REPEAT_COST
        };
        if cost > rep_cost
            && !picked_simd_copy
            && !dropped
            && !dn.is_simd_feature_leaf_site(decls.func(callee), cost, actual_partial)
            && decls.func(callee).inline != InlineHint::Always
        {
            *repeats.entry(callee).or_insert(0) += 1;
            let run = (callee, run_of(&runs, b));
            if !run_copies.contains(&run) {
                run_copies.push(run);
            }
        }
        let (mut blocks, cont) = inline_call_ex(f, b, pos, call, body, slow, Some(decls), Some(&mut terminate_pads));
        // What follows the call runs when the call returns.
        runs.insert(cont, run_of(&runs, b));
        // The calls of the body that are waiting for `inline_late_calls`
        // wait here now.
        for &g in &dn.late {
            if g != fid && !late.contains(&g) {
                late.push(g);
            }
        }
        if !actual_partial {
            for &g in &dn.repeat_capped {
                if g != fid && !capped_out.contains(&g) {
                    capped_out.push(g);
                }
            }
        }
        if decls.func(callee).inline == InlineHint::Always {
            expansion += expansion_nodes(body);
        }
        size += cost;
        if !admitted_partial {
            caller_slot_bytes = caller_slot_bytes.saturating_add(dn.slot_bytes);
        }
        if shared_copy && !admitted_partial {
            copies += cost;
        }
        footprint_copies += footprint_charge;
        count += 1;
        let d = depth.get(b.index()).copied().unwrap_or(0);
        depth.resize(f.blocks.len(), d);
        for &nb in blocks.iter() {
            depth[nb.index()] = d;
        }
        depth[cont.index()] = d;
        let lc = loop_cond.get(b.index()).copied().unwrap_or(false);
        loop_cond.resize(f.blocks.len(), lc);
        for &nb in blocks.iter() {
            loop_cond[nb.index()] = lc;
        }
        loop_cond[cont.index()] = lc;
        if !rare.is_empty() {
            let r = rare[b.index()];
            rare.resize(f.blocks.len(), r);
        }
        if !loop_rare.is_empty() {
            let lr = loop_rare[b.index()];
            loop_rare.resize(f.blocks.len(), lr);
        }
        if !in_pad.is_empty() {
            let p = in_pad[b.index()];
            in_pad.resize(f.blocks.len(), p);
        }
        // Preserve the callee's own cleanup-pad classification on cloned blocks
        // so reopened clones (`reopen_features` / `reopen_loop`) never lose
        // cleanup-pad protection (even when the caller itself had no `invoke`).
        if decls.unwind && body.has_invoke() {
            let callee_pads = forge_ir::unwind::cleanup_blocks(body);
            if callee_pads.iter().any(|&x| x) {
                if in_pad.len() < f.blocks.len() {
                    in_pad.resize(f.blocks.len(), false);
                }
                let mut cloned_idx = 0usize;
                for &cb in &body.layout {
                    if plan.is_some_and(|p| p.region[cb.index()]) {
                        continue;
                    }
                    if let Some(&nb) = blocks.get(cloned_idx)
                        && callee_pads.get(cb.index()).copied().unwrap_or(false)
                    {
                        in_pad[nb.index()] = true;
                    }
                    cloned_idx += 1;
                }
            }
        }
        if !errs.is_empty() {
            let e = errs[b.index()];
            errs.resize(f.blocks.len(), e);
        }
        if let Some(&rd) = real_depth.get(&b) {
            real_depth.insert(cont, rd);
        }
        live.resize(f.blocks.len(), false);
        mark_live(f, &[b], &mut live);
        if block_ponly {
            pruned_only.insert(cont);
        }
        if block_freopen {
            feature_reopened.insert(cont);
        }
        // Reopen cloned blocks for full inlining when `callee` retained calls
        // blocked by `target_features_compatible` and this caller enables
        // strictly more target features that can now unlock them.
        let reopen_features = !only
            && level >= OptLevel::O1
            && dn.has_feature_blocked_calls
            && !target_features_compatible(decls.func(callee), body, decls.func(fid), f, decls);
        if reopen_features {
            if !actual_partial && crate::util::may_have_loops(body) {
                let li = crate::util::analyses_loops(body);
                for (&cb, &nb) in body.layout.iter().zip(blocks.iter()) {
                    depth[nb.index()] = d + li.li().loop_depth(cb);
                }
            }
            for &nb in blocks.iter().rev() {
                feature_reopened.insert(nb);
                work.push(nb);
            }
        }
        if !dropped && !only && level >= OptLevel::O2 {
            let mut reopen_loop = false;
            if d > 0 && !actual_partial && !dn.repeat_capped.is_empty() {
                for &g in &dn.repeat_capped {
                    if let Some(gd) = callees.get(g)
                        && gd.cost <= REPEAT_COST
                        && !(decls.ptr_32 && gd.has_loop)
                    {
                        reopen_loop = true;
                        match reopened.iter_mut().find(|r| r.0 == g) {
                            Some(r) => r.1 = u32::MAX,
                            None => reopened.push((g, u32::MAX)),
                        }
                    }
                }
            }
            if !reopen_features && (had_consts || reopen_loop) {
                for &nb in blocks.iter().rev() {
                    pruned_only.insert(nb);
                    work.push(nb);
                }
            }
            if had_consts {
                let dead_cost: usize = blocks.iter().filter(|nb| !live[nb.index()]).map(|&nb| f.block_insts(nb).iter().map(|&i| inst_cost_with_decls(f, decls, i)).sum::<usize>()).sum();
                let mut granted = false;
                for &g in if actual_partial { &[][..] } else { &dn.repeat_capped[..] } {
                    let fits = dead_cost / callees.get(g).map_or(usize::MAX, |d| d.cost.max(1));
                    let n = fits.min(REPEAT_MAX as usize) as u32;
                    granted |= n > 0;
                    match reopened.iter_mut().find(|r| r.0 == g) {
                        Some(r) => r.1 = r.1.saturating_add(n).min(REPEAT_MAX).max(r.1),
                        None if n > 0 => reopened.push((g, n)),
                        None => {}
                    }
                }
                if granted && crate::util::may_have_loops(body) {
                    let li = crate::util::analyses_loops(body);
                    // A full copy clones the callee's layout in order.
                    for (&cb, &nb) in body.layout.iter().zip(blocks.iter()) {
                        real_depth.insert(nb, d + li.li().loop_depth(cb));
                    }
                }
            }
        }
        if dropped || only {
            if only {
                dropped_only.insert(cont);
            }
            if nested.contains(&b) {
                nested.insert(cont);
            }
            if dropped && !reopen_features {
                for &nb in blocks.iter().rev() {
                    dropped_only.insert(nb);
                    nested.insert(nb);
                    work.push(nb);
                }
            }
        }
        blocks.push(cont);
        after.entry(b).or_default().extend(blocks);
        work.push(cont);
        changed = true;
        if count > 10_000 {
            break;
        }
    }
    if changed {
        // Rebuild the layout: inlined blocks follow their call site.
        let mut layout = Vec::with_capacity(f.blocks.len());
        let mut stack: Vec<Block> = Vec::new();
        for &b in f.layout.iter() {
            stack.push(b);
            while let Some(x) = stack.pop() {
                layout.push(x);
                if let Some(list) = after.get(&x) {
                    for &y in list.iter().rev() {
                        stack.push(y);
                    }
                }
            }
        }
        f.layout = layout;
        // Calls inlined at an invoking call share its landing pad now:
        // one pad block per unwind edge again.
        if decls.unwind {
            chain_inlined_resumes(f, decls);
            forge_ir::unwind::split_unwind_edges(f);
        }
    }
    changed.then_some(orig_size)
}

/// The [`PgoTrust`] of the count that block `cb` of `callee` gets where a call
/// that ran `site` times (an exact count) is inlined.
fn inlined_pgo_trust(callee: &Function, cb: Block, site: u64) -> PgoTrust {
    match (callee.pgo_block_counts.get(cb.index()), callee.pgo_entry_count) {
        (Some(&count), Some(entry)) if entry > 0 => {
            let exact = (u128::from(count) * u128::from(site)).is_multiple_of(u128::from(entry));
            callee.blocks[cb.index()].pgo_trust.max(if exact { PgoTrust::Exact } else { PgoTrust::Rounded })
        }
        _ if cb == callee.layout[0] => PgoTrust::Exact,
        _ => PgoTrust::Guess,
    }
}

/// Inlines `callee` at `call` (the `pos`-th instruction of `b`). Returns the
/// cloned blocks (in callee layout order) and the continuation block.
pub fn inline_call(f: &mut Function, b: Block, pos: usize, call: Inst, callee: &Function) -> (SmallVec<[Block; 4]>, Block) {
    inline_call_ex(f, b, pos, call, callee, None, None, None)
}

#[derive(Default)]
struct InlineCloneScratch {
    bmap: Vec<Block>,
    vmap: Vec<Value>,
    smap: Vec<StackSlot>,
    sigmap: Vec<SigRef>,
}

thread_local! {
    static INLINE_CLONE_SCRATCH: std::cell::RefCell<InlineCloneScratch> = const {
        std::cell::RefCell::new(InlineCloneScratch {
            bmap: Vec::new(),
            vmap: Vec::new(),
            smap: Vec::new(),
            sigmap: Vec::new(),
        })
    };
}

#[allow(clippy::too_many_arguments)]
fn inline_call_ex(
    f: &mut Function,
    b: Block,
    pos: usize,
    call: Inst,
    callee: &Function,
    partial: Option<(&Partial, FuncId)>,
    decls: Option<&ModuleDecls>,
    mut terminate_pads: Option<&mut TerminatePadCache>,
) -> (SmallVec<[Block; 4]>, Block) {
    if let Some(cache) = terminate_pads.as_mut() {
        cache.on_inline(b);
    }
    let (InstData::Call { args, .. } | InstData::CallIndirect { args, .. }) = *f.inst(call) else {
        unreachable!()
    };
    // The callee's catch clauses join the caller's table.
    let eh_map = f.import_eh(callee);
    let skip = |cb: Block| partial.is_some_and(|(p, _)| p.region[cb.index()]);
    let args: SmallVec<[Value; 8]> = f.list(args).iter().map(|&v| f.resolve(v)).collect();
    let cold = f.blocks[b.index()].cold;
    // Debug info: the source location of the call (0: none, as without
    // debug info).
    let call_loc = f.locs.get(call.index()).copied().unwrap_or(0);

    // Split the block after the call.
    let tail = f.blocks[b.index()].insts.split_off(pos + 1);
    let popped = f.blocks[b.index()].insts.pop();
    debug_assert_eq!(popped, Some(call));
    let cont = f.create_block();
    f.blocks[cont.index()].insts = tail;
    f.blocks[cont.index()].cold = cold;
    // The call results become the continuation's params (no aliases needed;
    // the call instruction is dropped).
    let results: SmallVec<[Value; 2]> = f.inst_results(call).collect();
    for (k, r) in results.into_iter().enumerate() {
        f.values[r.index()].def = ValueDef::Param(cont, k as u16);
        f.blocks[cont.index()].params.push(r);
    }

    // Clone the callee (room for all of it at once).
    f.blocks.reserve(callee.layout.len() + 1);
    f.insts.reserve(callee.insts.len() + 2);
    f.results.reserve(callee.insts.len() + 2);
    f.values.reserve(callee.values.len());
    f.pool.reserve(callee.pool.len());
    let mut sc = INLINE_CLONE_SCRATCH.try_with(|s| std::mem::take(&mut *s.borrow_mut())).unwrap_or_default();
    sc.bmap.clear();
    sc.bmap.resize(callee.blocks.len(), Block::INVALID);
    sc.vmap.clear();
    sc.vmap.resize(callee.values.len(), Value::INVALID);
    sc.smap.clear();
    sc.sigmap.clear();
    let InlineCloneScratch { mut bmap, mut vmap, mut smap, mut sigmap } = sc;
    let mut blocks: SmallVec<[Block; 4]> = SmallVec::new();
    for &cb in &callee.layout {
        if skip(cb) {
            continue;
        }
        let nb = f.create_block();
        f.blocks[nb.index()].cold = cold || callee.blocks[cb.index()].cold;
        // A predicted side exit belongs to the branch in the callee.
        // Preserve the hint independently of cold calling conventions.
        f.blocks[nb.index()].aside = callee.blocks[cb.index()].aside;
        bmap[cb.index()] = nb;
        blocks.push(nb);
    }
    // Partial: the slow side calls the function itself.
    if let Some((p, fid)) = partial {
        let sb = f.create_block();
        f.blocks[sb.index()].cold = cold;
        // Same params as the slow side's first block (the entry's edge
        // still passes them; unused).
        for &q in callee.block_params(p.slow) {
            f.append_block_param(sb, callee.value_type(q));
        }
        let la = f.make_list(&args);
        let tys: SmallVec<[Type; 2]> = callee.sig.returns.iter().map(|a| a.ty).collect();
        let ci = f.make_inst(InstData::Call { callee: fid, args: la }, &tys);
        f.copy_loc(call, ci);
        f.append_inst(sb, ci);
        if p.diverges {
            // Nothing is live across a call that does not come back.
            f.blocks[sb.index()].cold = true;
            let t = f.make_inst(InstData::Trap { code: TrapCode(1) }, &[]);
            f.append_inst(sb, t);
        } else {
            let rs: SmallVec<[Value; 2]> = f.inst_results(ci).collect();
            let jc = f.block_call(cont, &rs);
            let j = f.make_inst(InstData::Jump { dest: jc }, &[]);
            f.append_inst(sb, j);
        }
        // (Every block of the region the rest can name: a cold-tail plan
        // has several sides, all without params.)
        for (x, _) in p.region.iter().enumerate().filter(|(_, r)| **r) {
            bmap[x] = sb;
        }
        blocks.push(sb);
    }
    // Propagate & scale caller/callee PGO block counts into `cont` and all cloned blocks.
    if !f.pgo_block_counts.is_empty() {
        let site_cnt = f
            .pgo_block_counts
            .get(b.index())
            .copied()
            .unwrap_or(crate::pgo::PGO_COUNT_UNKNOWN);
        if f.pgo_block_counts.len() < f.blocks.len() {
            f.pgo_block_counts.resize(f.blocks.len(), crate::pgo::PGO_COUNT_UNKNOWN);
        }
        f.pgo_block_counts[cont.index()] = site_cnt;
        let site_trust = f.blocks[b.index()].pgo_trust;
        f.blocks[cont.index()].pgo_trust = site_trust;
        let callee_has_pgo = !callee.pgo_block_counts.is_empty()
            && callee.pgo_entry_count.is_some_and(|e| e > 0);
        let ce = callee.pgo_entry_count.unwrap_or(0);
        for &cb in &callee.layout {
            if skip(cb) {
                continue;
            }
            let nb = bmap[cb.index()];
            let scaled = if site_cnt == crate::pgo::PGO_COUNT_UNKNOWN {
                crate::pgo::PGO_COUNT_UNKNOWN
            } else if site_cnt == 0 {
                0
            } else if callee_has_pgo {
                let cbc = callee
                    .pgo_block_counts
                    .get(cb.index())
                    .copied()
                    .unwrap_or(crate::pgo::PGO_COUNT_UNKNOWN);
                if cbc == crate::pgo::PGO_COUNT_UNKNOWN {
                    crate::pgo::PGO_COUNT_UNKNOWN
                } else if cbc == 0 {
                    0
                } else {
                    ((u128::from(cbc) * u128::from(site_cnt)) / u128::from(ce))
                        .clamp(1, u128::from(crate::pgo::PGO_COUNT_MAX)) as u64
                }
            } else if f.blocks[nb.index()].cold {
                0
            } else {
                site_cnt
            };
            f.pgo_block_counts[nb.index()] = scaled;
            f.blocks[nb.index()].pgo_trust = site_trust.max(inlined_pgo_trust(callee, cb, site_cnt));
        }
        if let Some((p, _)) = partial {
            let sb = bmap[p.slow.index()];
            let slow_cnt = if site_cnt == 0 || f.blocks[sb.index()].cold {
                0
            } else if site_cnt == crate::pgo::PGO_COUNT_UNKNOWN {
                crate::pgo::PGO_COUNT_UNKNOWN
            } else if callee_has_pgo {
                let cbc = callee
                    .pgo_block_counts
                    .get(p.slow.index())
                    .copied()
                    .unwrap_or(crate::pgo::PGO_COUNT_UNKNOWN);
                if cbc == crate::pgo::PGO_COUNT_UNKNOWN {
                    crate::pgo::PGO_COUNT_UNKNOWN
                } else if cbc == 0 {
                    0
                } else {
                    ((u128::from(cbc) * u128::from(site_cnt)) / u128::from(ce))
                        .clamp(1, u128::from(crate::pgo::PGO_COUNT_MAX)) as u64
                }
            } else {
                0
            };
            f.pgo_block_counts[sb.index()] = slow_cnt;
            f.blocks[sb.index()].pgo_trust = site_trust.max(inlined_pgo_trust(callee, p.slow, site_cnt));
        }
    }
    let centry = callee.layout[0];
    // The callee's frame lives while the inlined body runs: the slots it
    // brings without lifetime markers of their own (its byval copies too)
    // start before the body and end where it returns, so that the backend
    // can share their storage with the rest of the caller's slots.
    let scope = crate::options().lifetimes;
    let mut scoped_here: SmallVec<[StackSlot; 8]> = SmallVec::new();
    for ((&p, &a), param) in callee.block_params(centry).iter().zip(&args).zip(&callee.sig.params) {
        vmap[p.index()] = if let ArgPurpose::ByVal { size, align } = param.purpose {
            let slot = f.create_stack_slot(size, align);
            let mut state = forge_ir::builder::SsaState::default();
            let mut builder = forge_ir::builder::FunctionBuilder::new(f, &mut state);
            builder.switch_to_block(b);
            if scope {
                builder.lifetime(LifetimeKind::Start, slot);
                scoped_here.push(slot);
            }
            let copy = builder.stack_addr(slot, 0);
            let ptr_ty = builder.func.ptr_ty();
            let len = builder.iconst(ptr_ty, i64::from(size));
            builder.memop(MemOpKind::Copy, copy, a, len);
            copy
        } else {
            a
        };
    }
    for &cb in &callee.layout[1..] {
        if skip(cb) {
            continue;
        }
        for &p in callee.block_params(cb) {
            vmap[p.index()] = f.append_block_param(bmap[cb.index()], callee.value_type(p));
        }
    }
    smap.extend(callee.slots.iter().map(|s| f.create_stack_slot(s.size, s.align)));
    // The callee's buffers now live in the caller's frame: the caller is
    // protected at least as strongly as the callee asked to be.
    f.stack_protector = f.stack_protector.max(callee.stack_protector);
    sigmap.extend(callee.sigs.iter().map(|s| f.import_signature(s.clone())));
    // Number the instructions and their results in layout order first:
    // an operand can be defined in a block that follows its use in layout.
    let cloned_blocks = || callee.layout.iter().copied().filter(|&cb| !skip(cb));
    for cb in cloned_blocks() {
        let dest = &mut f.blocks[bmap[cb.index()].index()].insts;
        let insts = callee.block_insts(cb);
        let first = f.results.len();
        dest.extend((first..first + insts.len()).map(Inst::new));
        for &ci in insts {
            let ni = Inst::new(f.results.len());
            let results = callee.results[ci.index()];
            f.results.push(Results { first: f.values.len() as u32, len: results.len });
            if results.len == 1 {
                let r = Value(results.first);
                vmap[r.index()] = f.make_value(callee.value_type(r), ValueDef::Result(ni, 0));
            } else {
                for k in 0..results.len {
                    let r = Value(results.first + u32::from(k));
                    vmap[r.index()] = f.make_value(callee.value_type(r), ValueDef::Result(ni, k));
                }
            }
        }
    }
    // Pass 2: remap operands directly into `f.pool` (specializing on whether
    // `callee` has aliases so compacted callees skip `callee.resolve`).
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn remap_cloned_inst<const HAS_ALIASES: bool>(
        f: &mut Function,
        callee: &Function,
        ci: Inst,
        bmap: &[Block],
        vmap: &[Value],
        smap: &[StackSlot],
        sigmap: &[SigRef],
        cont: Block,
    ) -> InstData {
        let mv = |v: Value| -> Value {
            let src = if HAS_ALIASES { callee.resolve(v) } else { v };
            let r = vmap[src.index()];
            debug_assert!(r.is_valid(), "inline: unmapped value {v} in {}", callee.name);
            r
        };
        let list = |f: &mut Function, l: ValueList| -> ValueList {
            if l.is_empty() {
                return ValueList::EMPTY;
            }
            let start = f.pool.len() as u32;
            f.pool.extend(callee.list(l).iter().map(|&v| mv(v)));
            ValueList { start, len: l.len }
        };
        match *callee.inst(ci) {
            InstData::Call { callee: g, args } => InstData::Call { callee: g, args: list(f, args) },
            InstData::CallIndirect { sig, callee: c, args } => {
                InstData::CallIndirect { sig: sigmap[sig.index()], callee: mv(c), args: list(f, args) }
            }
            InstData::Jump { dest } => {
                InstData::Jump { dest: BlockCall { block: bmap[dest.block.index()], args: list(f, dest.args) } }
            }
            InstData::Brif { cond, then_dest, else_dest } => InstData::Brif {
                cond: mv(cond),
                then_dest: BlockCall { block: bmap[then_dest.block.index()], args: list(f, then_dest.args) },
                else_dest: BlockCall { block: bmap[else_dest.block.index()], args: list(f, else_dest.args) },
            },
            InstData::Switch { arg, table } => {
                let t = &callee.switches[table.index()];
                let mut cases = Vec::with_capacity(t.cases.len());
                for &(v, bc) in &t.cases {
                    cases.push((v, BlockCall { block: bmap[bc.block.index()], args: list(f, bc.args) }));
                }
                let default = BlockCall { block: bmap[t.default.block.index()], args: list(f, t.default.args) };
                let table = f.create_switch(SwitchData { cases, default });
                InstData::Switch { arg: mv(arg), table }
            }
            InstData::Return { args } => {
                InstData::Jump { dest: BlockCall { block: cont, args: list(f, args) } }
            }
            InstData::Invoke { normal, unwind, action } => InstData::Invoke {
                normal: BlockCall { block: bmap[normal.block.index()], args: list(f, normal.args) },
                unwind: BlockCall { block: bmap[unwind.block.index()], args: list(f, unwind.args) },
                action,
            },
            InstData::StackAddr { slot, offset } => InstData::StackAddr { slot: smap[slot.index()], offset },
            InstData::Lifetime { kind, slot } => InstData::Lifetime { kind, slot: smap[slot.index()] },
            InstData::Load { ty, flags, addr, offset } if flags.contains(MemFlags::SCOPED) => InstData::Load {
                ty,
                flags: flags.without(MemFlags::SCOPED).without(MemFlags::READONLY),
                addr: mv(addr),
                offset,
            },
            mut d => {
                remap_fixed(&mut d, mv);
                d
            }
        }
    }
    let first_clone = f.insts.len();
    if callee.has_aliases() {
        for &ci in cloned_blocks().flat_map(|cb| callee.block_insts(cb)) {
            let d = remap_cloned_inst::<true>(f, callee, ci, &bmap, &vmap, &smap, &sigmap, cont);
            f.insts.push(d);
        }
    } else {
        for &ci in cloned_blocks().flat_map(|cb| callee.block_insts(cb)) {
            let d = remap_cloned_inst::<false>(f, callee, ci, &bmap, &vmap, &smap, &sigmap, cont);
            f.insts.push(d);
        }
    }
    if let Some(map) = &eh_map {
        for d in &mut f.insts[first_clone..] {
            map.apply(d);
        }
    }
    // Keep the callee's locations, falling back to the call for missing rows.
    if call_loc != 0 || !callee.locs.is_empty() {
        f.locs.resize(first_clone, 0);
        f.locs.extend(
            cloned_blocks()
                .flat_map(|cb| callee.block_insts(cb))
                .map(|&ci| callee.locs.get(ci.index()).copied().filter(|&l| l != 0).unwrap_or(call_loc)),
        );
        let entry_end = first_clone + callee.block_insts(centry).len();
        if call_loc != 0
            && let Some(debug) = decls.and_then(|d| d.debug.as_ref())
            && debug.level == DebugLevel::Full
            && let Some(i) = f.inline_entry_store(first_clone..entry_end)
        {
            f.locs[i] = call_loc;
        }
    }
    if scope && !smap.is_empty() {
        scope_inlined_slots(f, first_clone, &smap, b, &mut scoped_here);
    }
    if !scoped_here.is_empty() {
        let ends: SmallVec<[Inst; 8]> = scoped_here
            .iter()
            .map(|&slot| f.make_inst(InstData::Lifetime { kind: LifetimeKind::End, slot }, &[]))
            .collect();
        f.blocks[cont.index()].insts.splice(0..0, ends);
    }
    // Enter the inlined body.
    let entry_call = f.block_call(bmap[centry.index()], &[]);
    let j = f.make_inst(InstData::Jump { dest: entry_call }, &[]);
    f.append_inst(b, j);
    // The call was an invoking call: what unwound out of the callee now
    // unwinds to the call's landing pad. Every call of the inlined body
    // that may unwind and has no unwind edge of its own (the callee's
    // `_Unwind_Resume` calls included) ends its block with an `invoke` to
    // that pad.
    if let Some(&t) = f.blocks[cont.index()].insts.last()
        && let InstData::Invoke { normal, unwind, action } = f.insts[t.index()]
        && f.invoking_call(cont).is_none()
    {
        let catch = action != ACTION_CLEANUP;
        f.insts[t.index()] = InstData::Jump { dest: normal };
        // With MSVC C++ EH a pad that neither reads the exception nor can
        // continue is `catch (...)` alone: a terminate pad (a function that
        // cannot unwind). Its try block covers the states of the body's
        // cleanups, so the CRT finds it without them catching, and a catch
        // handler that resumes is not something `forge_codegen::wineh` can
        // build. A catch-all pad that continues (swallows the exception) is
        // not a terminate pad, so cleanups inlined under it must still be
        // promoted.
        let is_term = catch
            && decls.is_some_and(|d| {
                d.msvc_eh
                    && match terminate_pads.as_mut() {
                        Some(cache) => cache.is_terminate_pad(f, d, unwind.block),
                        None => TerminatePadCache::default().is_terminate_pad(f, d, unwind.block),
                    }
            });
        // What the call's pad catches, for the body's own pads.
        let outer = f.eh_action(action).expect("invoke action in range");
        let mut kept_cleanup = false;
        let mut k = 0;
        while k < blocks.len() {
            let nb = blocks[k];
            k += 1;
            // The unwinder looks for a handler before it runs any cleanup:
            // under a catching call, the body's own cleanups (which end by
            // resuming, to that pad) must stop the search themselves, or it
            // walks past the frame that catches.
            // Each of them gets the clauses of the call's pad after its own
            // (`EhAction::nested_in`; for Rust's actions 0 and 1, the
            // larger): an exception that one of those catches lands in
            // the body's cleanup first, which then resumes into the
            // call's pad by a jump (`chain_inlined_resumes`).
            if let Some(&last) = f.blocks[nb.index()].insts.last()
                && let InstData::Invoke { action: inner, .. } = f.insts[last.index()]
            {
                if !is_term && inner != action {
                    // (Under a cleanup too: a pad that only catches would
                    // let the other exceptions skip the call's cleanup.)
                    let own = f.eh_action(inner).expect("invoke action in range");
                    let nested = own.nested_in(&outer);
                    if nested != own {
                        let n = match f.eh.as_mut() {
                            Some(t) => t.action_number(nested),
                            None => inner.max(action),
                        };
                        let InstData::Invoke { action: a, .. } = &mut f.insts[last.index()] else { unreachable!() };
                        *a = n;
                    }
                } else if is_term && inner == ACTION_CLEANUP {
                    kept_cleanup = true;
                }
            }
            let own = f.invoking_call(nb);
            let insts = &f.blocks[nb.index()].insts;
            // (A resume unwinds even if declared `nounwind`: under a pad
            // that catches it must reach `chain_inlined_resumes`.)
            let pos = insts.iter().position(|&i| {
                Some(i) != own
                    && match f.insts[i.index()] {
                        InstData::Call { callee, .. } => {
                            !decls.is_some_and(|d| d.func(callee).nounwind && !forge_ir::unwind::is_resume_name(&d.func(callee).name))
                        }
                        InstData::CallIndirect { .. } => true,
                        _ => false,
                    }
            });
            let Some(pos) = pos else { continue };
            let rest_insts = f.blocks[nb.index()].insts.split_off(pos + 1);
            let rest = f.create_block();
            f.blocks[rest.index()].insts = rest_insts;
            f.blocks[rest.index()].cold = f.blocks[nb.index()].cold;
            let ua: SmallVec<[Value; 8]> = f.list(unwind.args).iter().copied().collect();
            let ul = f.make_list(&ua);
            let inv = f.make_inst(
                InstData::Invoke {
                    normal: BlockCall { block: rest, args: ValueList::EMPTY },
                    unwind: BlockCall { block: unwind.block, args: ul },
                    action,
                },
                &[],
            );
            f.append_inst(nb, inv);
            blocks.insert(k, rest);
        }
        if kept_cleanup
            && let Some(cache) = terminate_pads.as_mut()
        {
            cache.commit(unwind.block);
        }
    }
    if !callee.ro_slice_loads.is_empty() {
        let mut cloned_iblock = vec![Block::INVALID; f.insts.len() - first_clone];
        for &nb in &blocks {
            for &i in f.block_insts(nb) {
                if let Some(off) = i.index().checked_sub(first_clone) {
                    cloned_iblock[off] = nb;
                }
            }
        }
        for &(p, l, elem) in &callee.ro_slice_loads {
            let p_unaliased = !matches!(callee.values[p.index()].def, ValueDef::Alias(_));
            let l_unaliased = !matches!(callee.values[l.index()].def, ValueDef::Alias(_));
            if !p_unaliased && !l_unaliased {
                continue;
            }
            let rp = callee.resolve(p);
            let rl = callee.resolve(l);
            if rp != rl
                && let ValueDef::Result(ip, 0) = callee.values[rp.index()].def
                && let ValueDef::Result(il, 0) = callee.values[rl.index()].def
                && matches!(callee.insts[ip.index()], InstData::Load { .. })
                && matches!(callee.insts[il.index()], InstData::Load { .. })
            {
                let np = vmap[rp.index()];
                let nl = vmap[rl.index()];
                if np.is_valid()
                    && nl.is_valid()
                    && np != nl
                    && let ValueDef::Result(nip, 0) = f.values[np.index()].def
                    && let ValueDef::Result(nil, 0) = f.values[nl.index()].def
                    && let Some(op) = nip.index().checked_sub(first_clone)
                    && let Some(ol) = nil.index().checked_sub(first_clone)
                    && cloned_iblock[op].is_valid()
                    && cloned_iblock[op] == cloned_iblock[ol]
                    && !f.ro_slice_loads.contains(&(np, nl, elem))
                {
                    f.ro_slice_loads.push((np, nl, elem));
                }
            }
        }
    }
    if [bmap.capacity(), vmap.capacity(), smap.capacity(), sigmap.capacity()].into_iter().all(|cap| cap <= 1 << 16) {
        let _ = INLINE_CLONE_SCRATCH.try_with(|s| *s.borrow_mut() = InlineCloneScratch { bmap, vmap, smap, sigmap });
    }
    (blocks, cont)
}

/// Starts, at the end of `b` (the call's block, before the jump into the
/// body), the lifetime of each slot of an inlined body that its cloned code
/// uses (`stack_addr`) without markers of its own and that is not small
/// ([`SCOPED_SLOT_MIN_BYTES`]), and pushes it on
/// `scoped` for the caller to end where the body returns. The slots of the
/// body are `smap` (in order), its instructions those from `first_clone`.
fn scope_inlined_slots(f: &mut Function, first_clone: usize, smap: &[StackSlot], b: Block, scoped: &mut SmallVec<[StackSlot; 8]>) {
    let base = smap[0].index();
    debug_assert!(smap.iter().enumerate().all(|(k, s)| s.index() == base + k), "inlined slots are numbered in order");
    // Per inlined slot: 1 = used, 2 = has markers.
    let mut state = vec![0u8; smap.len()];
    for d in &f.insts[first_clone..] {
        match *d {
            InstData::StackAddr { slot, .. } if slot.index() >= base => state[slot.index() - base] |= 1,
            InstData::Lifetime { slot, .. } if slot.index() >= base => state[slot.index() - base] |= 2,
            _ => {}
        }
    }
    for (k, &st) in state.iter().enumerate() {
        if st == 1 && f.slots[base + k].size >= SCOPED_SLOT_MIN_BYTES {
            let slot = StackSlot::new(base + k);
            let i = f.make_inst(InstData::Lifetime { kind: LifetimeKind::Start, slot }, &[]);
            f.append_inst(b, i);
            scoped.push(slot);
        }
    }
}

/// Remaps the inline (non-list) operands. Exhaustive on purpose: a new
/// instruction kind must decide here how its operands are remapped.
#[inline]
pub(crate) fn remap_fixed(d: &mut InstData, mv: impl Fn(Value) -> Value) {
    match d {
        InstData::Unary { arg, .. }
        | InstData::Splat { arg, .. }
        | InstData::ExtractLane { arg, .. }
        | InstData::VUnary { arg, .. }
        | InstData::VReduce { arg, .. }
        | InstData::VBitmask { arg, .. }
        | InstData::VHalf { arg, .. } => *arg = mv(*arg),
        InstData::Fma { args } | InstData::VFma { args, .. } | InstData::VSelect { args } => {
            for a in args.iter_mut() {
                *a = mv(*a);
            }
        }
        InstData::Binary { args, .. }
        | InstData::Overflow { args, .. }
        | InstData::Icmp { args, .. }
        | InstData::Fcmp { args, .. }
        | InstData::InsertLane { args, .. }
        | InstData::VBinary { args, .. }
        | InstData::VIcmp { args, .. }
        | InstData::VFcmp { args, .. }
        | InstData::Shuffle { args, .. }
        | InstData::VConcat { args } => {
            args[0] = mv(args[0]);
            args[1] = mv(args[1]);
        }
        InstData::Select { cond, args } => {
            *cond = mv(*cond);
            args[0] = mv(args[0]);
            args[1] = mv(args[1]);
        }
        InstData::Load { addr, .. } | InstData::AtomicLoad { addr, .. } => *addr = mv(*addr),
        InstData::Store { value, addr, .. } | InstData::AtomicStore { value, addr, .. } => {
            *value = mv(*value);
            *addr = mv(*addr);
        }
        InstData::AtomicRmw { addr, value, .. } => {
            *addr = mv(*addr);
            *value = mv(*value);
        }
        InstData::AtomicCas { addr, expected, replacement, .. } => {
            *addr = mv(*addr);
            *expected = mv(*expected);
            *replacement = mv(*replacement);
        }
        InstData::MemOp { args, .. } => {
            for a in args.iter_mut() {
                *a = mv(*a);
            }
        }
        InstData::Iconst { .. }
        | InstData::Fconst { .. }
        | InstData::Vconst { .. }
        | InstData::VariadicStart
        | InstData::ReturnAddress
        | InstData::StackAddr { .. }
        | InstData::Lifetime { .. }
        | InstData::SymbolAddr { .. }
        | InstData::TlsAddr { .. }
        | InstData::Fence { .. }
        | InstData::LandingPad
        | InstData::EhTypeId { .. }
        | InstData::Trap { .. } => {}
        // Operands in value lists / block calls / switch tables are remapped by the caller.
        InstData::Call { .. }
        | InstData::CallIndirect { .. }
        | InstData::Jump { .. }
        | InstData::Brif { .. }
        | InstData::Switch { .. }
        | InstData::Invoke { .. }
        | InstData::Return { .. } => {}
    }
}

/// What the module's roots reach: the functions and the data objects.
/// The roots are everything another object can count on (functions and data
/// that are neither local nor copies that each object makes for itself, such
/// as C++'s inline functions), loader initializers, and the personality
/// routine. A body reaches the functions it calls or takes the address of and
/// the data it names, the catch types of its landing pads included
/// ([`Function::for_each_symbol`]); a data object reaches the targets of its
/// relocations.
///
/// References are not counted: a local vtable that only unreached code
/// names keeps none of its methods, and neither do the members of an
/// unreached recursive family keep each other.
fn reachable(m: &Module) -> (BitSet, BitSet) {
    let nf = m.decls.funcs.len();
    let nd = m.decls.datas.len();
    let mut live_f = BitSet::new(nf);
    let mut live_d = BitSet::new(nd);
    let mut work_f: Vec<usize> = Vec::new();
    let mut work_d: Vec<usize> = Vec::new();
    for (i, d) in m.decls.funcs.iter().enumerate() {
        if d.is_root() {
            live_f.insert(i);
            work_f.push(i);
        }
    }
    if let Some(p) = m.decls.personality.or_else(|| m.decls.func_by_name("rust_eh_personality"))
        && live_f.insert(p.index())
    {
        work_f.push(p.index());
    }
    for (i, d) in m.decls.datas.iter().enumerate() {
        if d.is_root() {
            live_d.insert(i);
            work_d.push(i);
        }
    }
    for a in &m.decls.data_aliases {
        if a.linkage != Linkage::Local && live_d.insert(a.target.index()) {
            work_d.push(a.target.index());
        }
    }
    // Parallel pre-extraction of per-function symbol references when the module
    // is large enough; the BFS itself then only touches compact adjacency lists.
    let threads = forge_ir::threads::limit().min(nf / 64 + 1);
    type BodyRefs = (SmallVec<[u32; 8]>, SmallVec<[u32; 4]>);
    type BodyRefEntry = (usize, SmallVec<[u32; 8]>, SmallVec<[u32; 4]>);
    let body_refs: Option<Vec<BodyRefs>> = if threads > 1 && nf >= 128 {
        let mut live_ids: Vec<usize> = Vec::with_capacity(nf);
        for (i, b) in m.bodies.iter().enumerate() {
            if b.is_some() {
                live_ids.push(i);
            }
        }
        let nl = live_ids.len();
        if nl >= 128 {
            let eff_threads = threads.min(nl / 32 + 1);
            if eff_threads > 1 {
                let mut refs: Vec<BodyRefs> =
                    vec![(SmallVec::new(), SmallVec::new()); nf];
                let slots: Vec<Mutex<Vec<BodyRefEntry>>> =
                    (0..eff_threads).map(|_| Mutex::new(Vec::new())).collect();
                let next_chunk = std::sync::atomic::AtomicUsize::new(0);
                let chunk = nl.div_ceil(eff_threads);
                let bodies = &m.bodies;
                let live_ids_ref = &live_ids;
                forge_ir::threads::run(eff_threads, || {
                    loop {
                        let cid = next_chunk.fetch_add(1, Ordering::Relaxed);
                        if cid >= eff_threads {
                            break;
                        }
                        let start = (cid * chunk).min(nl);
                        let end = (start + chunk).min(nl);
                        let mut local = Vec::with_capacity(end - start);
                        for &fi in &live_ids_ref[start..end] {
                            let f = bodies[fi].as_ref().unwrap();
                            let mut frefs = SmallVec::<[u32; 8]>::new();
                            let mut drefs = SmallVec::<[u32; 4]>::new();
                            // (The catch types of its landing pads included.)
                            f.for_each_symbol(|s| match s {
                                Symbol::Func(g) => frefs.push(g.0),
                                Symbol::Data(d) => drefs.push(d.0),
                            });
                            if !frefs.is_empty() || !drefs.is_empty() {
                                local.push((fi, frefs, drefs));
                            }
                        }
                        *slots[cid].lock().unwrap() = local;
                    }
                });
                for s in slots {
                    for (fi, frefs, drefs) in s.into_inner().unwrap() {
                        refs[fi] = (frefs, drefs);
                    }
                }
                Some(refs)
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };
    let mut groups = keyed_groups(m);
    loop {
        if let Some(i) = work_f.pop() {
            if let Some(refs) = &body_refs {
                let (frefs, drefs) = &refs[i];
                for &g in frefs {
                    if live_f.insert(g as usize) {
                        work_f.push(g as usize);
                    }
                }
                for &d in drefs {
                    if live_d.insert(d as usize) {
                        work_d.push(d as usize);
                    }
                }
            } else {
                let Some(f) = m.bodies.get(i).and_then(|b| b.as_ref()) else { continue };
                f.for_each_symbol(|s| match s {
                    Symbol::Func(g) => {
                        if live_f.insert(g.index()) {
                            work_f.push(g.index());
                        }
                    }
                    Symbol::Data(d) => {
                        if live_d.insert(d.index()) {
                            work_d.push(d.index());
                        }
                    }
                });
            }
        } else if let Some(i) = work_d.pop() {
            for r in &m.decls.datas[i].relocs {
                match r.target {
                    Symbol::Func(g) => {
                        if live_f.insert(g.index()) {
                            work_f.push(g.index());
                        }
                    }
                    Symbol::Data(d) => {
                        if live_d.insert(d.index()) {
                            work_d.push(d.index());
                        }
                    }
                }
            }
        } else {
            // The members of a COMDAT group with a key stay together: an
            // object with a copy of the group that uses all of them may be the
            // one whose copy the linker drops.
            let live = |s: &Symbol| match s {
                Symbol::Func(f) => live_f.contains(f.index()),
                Symbol::Data(d) => live_d.contains(d.index()),
            };
            let Some(at) = groups.iter().position(|g| g.iter().any(live)) else { break };
            for s in groups.swap_remove(at) {
                match s {
                    Symbol::Func(f) if live_f.insert(f.index()) => work_f.push(f.index()),
                    Symbol::Data(d) if live_d.insert(d.index()) => work_d.push(d.index()),
                    _ => {}
                }
            }
        }
    }
    (live_f, live_d)
}

/// The members of each COMDAT group with a key.
fn keyed_groups(m: &Module) -> Vec<Vec<Symbol>> {
    let keys = m.decls.funcs.iter().map(|f| &f.comdat).chain(m.decls.datas.iter().map(|d| &d.comdat));
    let mut groups: FxHashMap<&str, Vec<Symbol>> = keys.flatten().map(|key| (&**key, Vec::new())).collect();
    if groups.is_empty() {
        return Vec::new();
    }
    for (i, f) in m.decls.funcs.iter().enumerate() {
        if let Some(group) = f.group().and_then(|key| groups.get_mut(key)) {
            group.push(Symbol::Func(FuncId::new(i)));
        }
    }
    for (i, d) in m.decls.datas.iter().enumerate() {
        if let Some(group) = d.group().and_then(|key| groups.get_mut(key)) {
            group.push(Symbol::Data(DataId::new(i)));
        }
    }
    groups.into_values().collect()
}

/// The functions with a body, and the data objects, that the
/// module's roots do not reach (see [`reachable`]).
///
/// Optimizing the module keeps them so: a body only gains references by
/// inlining a function it references, and those are that function's own;
/// a constant read out of a data object is one of its relocations. So
/// what a member is referenced by stays unreached:
/// [`remove_dead_functions`] removes the whole set later, whatever the
/// bodies have become.
fn unreached(m: &Module) -> (BitSet, BitSet) {
    let (live_f, live_d) = reachable(m);
    let mut dead_f = BitSet::new(m.decls.funcs.len());
    for i in 0..m.decls.funcs.len() {
        if !live_f.contains(i) && m.bodies.get(i).is_some_and(|b| b.is_some()) {
            dead_f.insert(i);
        }
    }
    let mut dead_d = BitSet::new(m.decls.datas.len());
    for i in 0..m.decls.datas.len() {
        if !live_d.contains(i) {
            dead_d.insert(i);
        }
    }
    (dead_f, dead_d)
}

/// Removes the bodies of the functions, and the data objects, that nothing
/// reaches any more.
pub fn remove_dead_functions(m: &mut Module) {
    let (dead_f, dead_d) = unreached(m);
    free_later((0..m.bodies.len()).filter(|&i| dead_f.contains(i)).filter_map(|i| m.bodies[i].take()).collect());
    forge_ir::remove_datas(m, &dead_d);
}

/// A function whose entry block is a single `return` of nothing: a call of
/// it does nothing, cannot trap, and cannot unwind. LLVM's inferred function
/// attributes make such a call trivially dead; do the same here so the
/// allocator shim marker and its peers go even when they are `noinline`.
fn returns_immediately(b: &Function) -> bool {
    let Some(entry) = b.entry_block() else { return false };
    matches!(b.block_insts(entry), [t] if matches!(b.inst(*t), InstData::Return { args } if b.list(*args).is_empty()))
}

/// Drops calls of [`returns_immediately`] functions that produce no result.
/// The arguments stay (they may have effects of their own); the passes after
/// this one remove the pure ones. Returns the functions it changed.
fn elide_empty_calls(m: &mut Module) -> BitSet {
    let empty: Vec<bool> = (0..m.bodies.len())
        .map(|i| {
            m.bodies[i].as_deref().is_some_and(returns_immediately)
                // A weak definition can be replaced at link time.
                && m.decls.funcs.get(i).is_none_or(|d| !d.linkage.is_interposable())
        })
        .collect();
    let mut changed = BitSet::new(empty.len());
    if !empty.contains(&true) {
        return changed;
    }
    let mut doomed: SmallVec<[Inst; 4]> = SmallVec::new();
    for (i, b) in m.bodies.iter_mut().enumerate() {
        let Some(f) = b else { continue };
        for bi in 0..f.layout.len() {
            let block = f.layout[bi];
            doomed.clear();
            {
                let insts = f.block_insts(block);
                for (k, &inst) in insts.iter().enumerate() {
                    let InstData::Call { callee, .. } = f.inst(inst) else { continue };
                    if !empty[callee.index()] || f.num_results(inst) != 0 {
                        continue;
                    }
                    // The call an `invoke` terminator belongs to must stay:
                    // it is what unwinds.
                    if insts.get(k + 1).is_some_and(|&next| matches!(f.inst(next), InstData::Invoke { .. })) {
                        continue;
                    }
                    doomed.push(inst);
                }
            }
            if !doomed.is_empty() {
                f.blocks[block.index()].insts.retain(|i| !doomed.contains(i));
                changed.insert(i);
            }
        }
    }
    changed
}

/// Drops `bodies`; many of them on another thread (freeing the thousands
/// of functions a whole program does not use takes milliseconds, and the
/// thread that removes them is the one everything else waits for).
#[allow(clippy::vec_box)] // Moved directly out of `Module::bodies` without unboxing.
fn free_later(bodies: Vec<Box<Function>>) {
    if bodies.len() < 256 {
        return;
    }
    // If the thread cannot be started, the closure is dropped here.
    let _ = std::thread::Builder::new().spawn(move || drop(bodies));
}

#[cfg(test)]
mod tests {
    use std::fmt::Write;

    use forge_interp::{Val, check_refines, run_outcome};
    use forge_ir::{parse::parse_module, verify::verify_module};

    use super::*;

    // The worker budget is process-wide. Run the same test in fresh
    // processes without inheriting Cargo's jobserver. Include declarations
    // and the full bodies (even entries omitted by the text printer).
    fn pipeline_budget(test: &str, parallel: &[usize]) -> Option<usize> {
        pipeline_budget_with(test, parallel, &[])
    }

    /// [`pipeline_budget`] with the variables `vars` set in every child.
    fn pipeline_budget_with(test: &str, parallel: &[usize], vars: &[(&str, &str)]) -> Option<usize> {
        const CHILD: &str = "FORGE_TEST_PIPELINE_THREADS";
        if let Ok(budget) = std::env::var(CHILD) {
            let budget = budget.parse().unwrap();
            assert_eq!(forge_ir::threads::limit(), budget);
            return Some(budget);
        }
        let digests = |threads: usize| {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                // In serial mode libtest otherwise prefixes the first digest with the test name.
                .args(["--exact", &format!("inline::tests::{test}"), "--nocapture", "--quiet"])
                .env_remove("CARGO_MAKEFLAGS")
                .env_remove("MAKEFLAGS")
                .env_remove("MFLAGS")
                .env("FORGE_CODEGEN_THREADS", threads.to_string())
                .env(CHILD, threads.to_string())
                .envs(vars.iter().copied())
                .output()
                .unwrap();
            assert!(out.status.success(), "{out:?}");
            let stdout = String::from_utf8(out.stdout).unwrap();
            let results: Vec<_> = stdout.lines().filter(|line| line.starts_with("digest ")).map(str::to_owned).collect();
            assert!(!results.is_empty(), "{stdout}");
            results
        };
        let serial = digests(1);
        for &threads in parallel {
            assert_eq!(serial, digests(threads), "{threads} threads");
        }
        None
    }

    #[test]
    fn small_module_matches_serial_pipeline() {
        let Some(budget) = pipeline_budget("small_module_matches_serial_pipeline", &[2, 3]) else { return };
        // Independent callees become ready together. Their callers must
        // see the same optimized bodies and summaries in either order.
        let mut src = String::new();
        for i in 0..256 {
            writeln!(src, "func @f{i}(i64) -> i64 local {{\nblock0(x: i64):\n  c = iconst.i64 {i}\n  y = iadd x, c\n  return y\n}}").unwrap();
            writeln!(src, "func @g{i}(i64) -> i64 export {{\nblock0(x: i64):\n  y = call @f{i}(x)\n  z = imul y, x\n  return z\n}}").unwrap();
        }
        let mut m = parse_module(&src).unwrap();
        let size = m.bodies.iter().flatten().map(|b| b.insts.len()).sum();
        assert_eq!(pipeline_threads(512, size), budget);
        optimize_module_with_inlining(&mut m, OptLevel::O3);
        verify_module(&m).unwrap();
        println!("digest {:?}", forge_ir::body_cache::module_digest(&m, ()).unwrap());
    }

    #[test]
    fn sparse_declarations_keep_their_body_ids_across_both_stages() {
        let mut src = String::new();
        for i in 0..256 {
            writeln!(src, "decl @external{i}(i64) -> i64 import").unwrap();
        }
        src.push_str(
            r#"
func @inc(i64) -> i64 local alwaysinline {
block0(x: i64):
  one = iconst.i64 1
  y = iadd x, one
  return y
}
decl @gap(i64) -> i64 import
func @caller(i64) -> i64 export {
block0(x: i64):
  y = call @inc(x)
  z = call @gap(y)
  return z
}
"#,
        );
        let mut m = parse_module(&src).unwrap();
        let id = |name| m.decls.func_by_name(name).unwrap();
        let (inc, gap, caller) = (id("inc"), id("gap"), id("caller"));
        let tiny = tiny_callees(&m);
        assert!(tiny[inc.index()].is_some());
        assert!(tiny[gap.index()].is_none());
        optimize_module_with_inlining(&mut m, OptLevel::O3);
        verify_module(&m).unwrap();
        assert!(m.body(inc).is_none());
        assert!(m.body(gap).is_none());
        assert_eq!(direct_callees(m.body(caller).unwrap()).collect::<Vec<_>>(), [gap]);
    }

    #[test]
    fn cyclic_modules_match_serial_pipeline() {
        let Some(budget) = pipeline_budget("cyclic_modules_match_serial_pipeline", &[2, 4, 8, 16]) else { return };
        // Both members are large enough to cut both edges. In serial order
        // a finishes first, but b must never inherit its cold return.
        // Equal work gives the two bodies the same priority in the heap.
        let work = chain("v", "x", "y", 157);
        for pairs in [2, 8, 12, 32] {
            let mut src = String::from("decl @slow() import cold\ndecl @fast() import\n");
            for k in 0..pairs {
                writeln!(src, "func @a{k}(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n{work}  call @slow()\n  r = call @b{k}(v157, y)\n  return r\n}}").unwrap();
                writeln!(src, "func @b{k}(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n{work}  call @fast()\n  r = call @a{k}(v157, y)\n  return r\n}}").unwrap();
            }
            let input = parse_module(&src).unwrap();
            let size: usize = input.bodies.iter().flatten().map(|b| b.insts.len()).sum();
            assert!(if pairs == 32 { size > 20_000 } else { (1_200..8_000).contains(&size) });
            assert_eq!(pipeline_threads(2 * pairs, size), budget.min(pairs / 2 + 1));
            let mut first = None;
            let runs = match budget {
                1 => 1,
                8 => 32,
                _ => 3,
            };
            for _ in 0..runs {
                let mut m = input.clone();
                optimize_module_with_inlining(&mut m, OptLevel::O3);
                verify_module(&m).unwrap();
                let digest = forge_ir::body_cache::module_digest(&m, ()).unwrap();
                assert_eq!(*first.get_or_insert(digest), digest, "{pairs} pairs, {budget} threads");
                for k in 0..pairs {
                    assert!(m.decls.func(m.decls.func_by_name(&format!("a{k}")).unwrap()).cold);
                    assert!(!m.decls.func(m.decls.func_by_name(&format!("b{k}")).unwrap()).cold);
                }
            }
            println!("digest {pairs} {:?}", first.unwrap());
        }
    }

    #[test]
    fn unscheduled_calls_match_serial_pipeline() {
        if pipeline_budget("unscheduled_calls_match_serial_pipeline", &[2, 4, 8, 16]).is_none() {
            return;
        }
        // The graph scan resolves direct's call. The same target becomes
        // visible in driver only after inlining apply.
        let mut src = String::from(r#"
decl @slow() import cold
func @callback() export noinline {
block0:
  call @slow()
  return
}
func @direct() export {
  sig0 = ()
block0:
  fp = symbol_addr @callback
  call_indirect sig0, fp()
  return
}
func @apply(ptr) local alwaysinline {
  sig0 = ()
block0(fp: ptr):
  call_indirect sig0, fp()
  return
}
func @driver() export {
block0:
  fp = symbol_addr @callback
  call @apply(fp)
  return
}
"#);
        // A bidirectional chain loses its first member on each of the
        // 64 rounds of break_cycles. The last two stay in the same SCC.
        for k in 0usize..66 {
            writeln!(src, "func @f{k}() export noinline {{\nblock0:").unwrap();
            if k == 0 {
                src.push_str("  call @slow()\n");
            } else {
                writeln!(src, "  call @f{}()", k - 1).unwrap();
            }
            if k < 65 {
                writeln!(src, "  call @f{}()", k + 1).unwrap();
            }
            if k < 64 {
                src.push_str(&"  call @slow()\n".repeat(20));
            } else if k == 64 {
                src.push_str("  call @slow()\n");
            }
            src.push_str("  return\n}\n");
        }
        let mut m = parse_module(&src).unwrap();
        optimize_module_with_inlining(&mut m, OptLevel::O3);
        verify_module(&m).unwrap();
        assert!(calls(&m, "direct", "callback"));
        assert!(m.decls.func(m.decls.func_by_name("direct").unwrap()).cold);
        assert!(calls(&m, "driver", "callback"));
        for (cold, caller) in [("callback", "driver"), ("f64", "f65")] {
            assert!(m.decls.func(m.decls.func_by_name(cold).unwrap()).cold);
            assert!(!m.decls.func(m.decls.func_by_name(caller).unwrap()).cold, "{caller}");
        }
        println!("digest {:?}", forge_ir::body_cache::module_digest(&m, ()).unwrap());
    }

    #[test]
    fn cycle_order_does_not_defer_wide_slot_promotion() {
        // Both bodies exceed break_cycles' small-function limit. Neither
        // may use the other's completion to decide whether to defer SROA.
        let work = "  call @opaque()\n".repeat(41);
        let gated = format!(r#"func @gated(i64) -> i64 export target_features "avx2" {{
block0(x: i64):
  z = call @probe(x)
{work}  return z
}}
"#);
        let probe = format!(r#"func @probe(i64) -> i64 export {{
  ss0 = slot 32 align 8
block0(x: i64):
  p = stack_addr ss0
  store notrap x, p
  y = call @gated(x)
  a = load.i64 notrap p
  z = iadd y, a
{work}  return z
}}
"#);
        for (first, second) in [(&gated, &probe), (&probe, &gated)] {
            let mut m = parse_module(&format!("decl @opaque() import\n{first}{second}")).unwrap();
            optimize_module_staged(&mut m, OptLevel::O2, Some(&mut |_| {}), true, InlinePolicy::Default);
            verify_module(&m).unwrap();
            let f = m.body(m.decls.func_by_name("probe").unwrap()).unwrap();
            assert!(!f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::StackAddr { .. })));
        }
    }

    #[test]
    fn early_cache_preserves_the_late_pipelines_clean_mask() {
        use forge_ir::body_cache::{FunctionCache, with_body_cache};

        // Reach both the module and function thresholds for caching.
        let mut text = String::from("func @f(i64) -> i64 export {\nblock0(v0: i64):\n");
        for i in 1..=32 {
            writeln!(text, "  v{i} = iadd v{}, v0", i - 1).unwrap();
        }
        text.push_str("  return v32\n}\n");
        let mut m = parse_module(&text).unwrap();
        let fid = m.decls.func_by_name("f").unwrap();
        m.decls.whole_program = true;
        for i in 1..512 {
            let name = format!("other{i}");
            let id = m.declare_func(&name, Signature::default(), Linkage::Local);
            m.define_func(id, Function::new(name, Signature::default()));
        }
        let dir = std::env::temp_dir().join(format!("forge-early-clean-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        with_body_cache(Some(dir.join("test.bodies")), || {
            let open = || FunctionCache::open(&m, "early", || 3u8).unwrap();
            let cx = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
            let cache = open();
            let mut first = m.body(fid).unwrap().clone();
            let clean = run_early(&mut first, fid, &cx, 0, Some(&cache));
            cache.publish();
            let cache = open();
            assert!(dir.join("test.early").is_file());
            let mut second = m.body(fid).unwrap().clone();
            assert_eq!(run_early(&mut second, fid, &cx, 0, Some(&cache)), clean);
        });
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// A function added elsewhere that takes the address of `@g` hides its
    /// summary from the bottom-up phase: `attr_changed` then holds for `@g`,
    /// and its caller `@f` reruns the passes that read summaries in the late
    /// pipeline (its `clean` mask loses them). `@f`, its body and what it
    /// reaches are otherwise the same as before, so only the mask can tell
    /// the late pipeline's entry of the first build from the second's: it is
    /// part of the key, and the rebuild is the module a clean build gives.
    #[test]
    fn late_cache_key_covers_the_clean_mask_attr_changed_flips() {
        use forge_ir::body_cache::{BodyCacheOptions, with_body_cache_opts};

        let source = |added: bool| {
            let mut ir = String::new();
            if added {
                ir.push_str("func @h() -> ptr export {\nblock0:\n  p = symbol_addr @g\n  return p\n}\n");
            }
            ir.push_str("func @g(i64) -> i64 export noinline {\nblock0(x: i64):\n  k = iconst.i64 3\n  y = imul x, k\n  return y\n}\n");
            ir.push_str("func @f(i64, i64) -> i64 export {\nblock0(x: i64, y: i64):\n  a0 = call @g(x)\n");
            for i in 1..=40 {
                let op = ["iadd", "imul", "bxor", "isub"][i % 4];
                writeln!(ir, "  k{i} = iconst.i64 {}\n  a{i} = {op} a{}, k{i}", i * 7 + 3, i - 1).unwrap();
            }
            ir.push_str("  r = iadd a40, y\n  return r\n}\n");
            for i in 0..512 {
                writeln!(ir, "func @filler{i}() export {{\nblock0:\n  return\n}}").unwrap();
            }
            let mut m = parse_module(&ir).unwrap();
            m.decls.whole_program = true;
            m
        };
        let dir = std::env::temp_dir().join(format!("forge-late-clean-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("test.bodies");
        let optimize = |added: bool, cache: Option<std::path::PathBuf>| {
            let mut m = source(added);
            let (_, stats) = with_body_cache_opts(cache, BodyCacheOptions::default(), || optimize_module_with_inlining(&mut m, OptLevel::O3));
            verify_module(&m).unwrap();
            (forge_ir::body_cache::module_digest(&m, ()).unwrap(), stats)
        };
        let (_, cold) = optimize(false, Some(path.clone()));
        assert_eq!(cold.bodies.hits, 0);
        assert!(cold.bodies.misses >= 1, "{cold:?}");
        // The same module again restores `@f`.
        let (same, warm) = optimize(false, Some(path.clone()));
        assert_eq!(warm.bodies.misses, 0, "{warm:?}");
        assert_eq!(same, optimize(false, None).0);
        // With `@h`, the late entry of `@f` is not the first build's.
        let (rebuilt, stats) = optimize(true, Some(path.clone()));
        let (fresh, _) = optimize(true, None);
        assert_eq!(rebuilt, fresh, "the cached rebuild differs from a clean build");
        assert_eq!(stats.bodies.hits, 0, "{stats:?}");
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// On wasm32, 128-bit division lowers to `__udivti3(i128, i128) -> i128`
    /// while compiler_builtins defines it with an `sret` pointer: the call
    /// stays (the linker matches the two), and the inliner does not read
    /// parameters it is not passed.
    #[test]
    fn a_call_that_does_not_match_the_body_signature_is_not_inlined() {
        let mut m = parse_module(r#"ptr32
func @div(i64, i64) -> i64 local {
block0(a: i64, b: i64):
  q = udiv a, b
  return q
}
func @caller(i64, i64) -> i64 export {
block0(a: i64, b: i64):
  r = call @div(a, b)
  return r
}
"#).unwrap();
        // A definition using the wasm32 ABI meets a call using the IR signature.
        let mut def = parse_module(r#"ptr32
func @div(i32 sret, i64, i64) local {
block0(p: i32, a: i64, b: i64):
  q = udiv a, b
  store q, p
  return
}
"#).unwrap();
        let div = m.decls.func_by_name("div").unwrap();
        let def_id = def.decls.func_by_name("div").unwrap();
        m.bodies[div.index()] = def.bodies[def_id.index()].take();
        // Keep the call valid against its original declaration. Exercise
        // the call-site guard against the replacement body directly too.
        verify_module(&m).unwrap();
        let caller = m.body(m.decls.func_by_name("caller").unwrap()).unwrap();
        let (_, call) = caller.layout_insts().next().unwrap();
        let InstData::Call { args, .. } = *caller.inst(call) else { panic!("{caller}") };
        assert!(!call_matches_signature(caller, call, args, &m.body(div).unwrap().sig));
        for level in [OptLevel::O2, OptLevel::O3] {
            let mut copy = m.clone();
            optimize_module_staged(&mut copy, level, None, false, InlinePolicy::Default);
            let caller = copy.decls.func_by_name("caller").unwrap();
            let text = forge_ir::print::function_to_string(copy.body(caller).unwrap(), Some(&copy.decls));
            assert!(text.contains("call @div"), "{text}");
        }
        optimize_module_staged(&mut m, OptLevel::O2, None, false, InlinePolicy::MinSize);
    }

    /// At O0, as LLVM's always-inliner, an `alwaysinline` callee (and the
    /// `alwaysinline` ones it calls) moves into its callers and nothing else
    /// changes: other calls stay, and so does an `alwaysinline` recursion.
    #[test]
    fn o0_inlines_only_alwaysinline_callees() {
        let src = r#"
decl @describe(i32) import
func @inform(i32) local alwaysinline {
block0(x: i32):
  call @describe(x)
  return
}
func @describe_pair(i32) local alwaysinline {
block0(x: i32):
  call @inform(x)
  one = iconst.i32 1
  y = iadd x, one
  call @inform(y)
  return
}
func @plain(i32) local {
block0(x: i32):
  call @describe(x)
  return
}
func @spin(i32) local alwaysinline {
block0(x: i32):
  call @spin(x)
  return
}
func @f(i32) export {
block0(x: i32):
  call @describe_pair(x)
  call @plain(x)
  call @spin(x)
  return
}
"#;
        let mut m = parse_module(src).unwrap();
        crate::optimize_module(&mut m, OptLevel::O0);
        verify_module(&m).unwrap();
        let f = m.decls.func_by_name("f").unwrap();
        let text = forge_ir::print::function_to_string(m.body(f).unwrap(), Some(&m.decls));
        assert_eq!(text.matches("call @describe(").count(), 2, "{text}");
        assert!(!text.contains("call @describe_pair") && !text.contains("call @inform"), "{text}");
        assert!(text.contains("call @plain") && text.contains("call @spin"), "{text}");
        assert!(text.contains("iadd"), "{text}");
        // The two that every call took are gone; the others stay.
        let has_body = |name: &str| m.body(m.decls.func_by_name(name).unwrap()).is_some();
        assert!(!has_body("describe_pair") && !has_body("inform"));
        assert!(has_body("plain") && has_body("spin") && has_body("f"));
    }

    /// The bodies `O0` removes are those of the `alwaysinline` functions it
    /// inlined that nothing references any more. One stays when another
    /// object can name it, when its address is taken (in a body, in a data
    /// object), when it is the personality routine, and when a call kept it
    /// (here: the callee needs a target feature its caller lacks). No other
    /// function goes, reached or not, and no data object.
    #[test]
    fn o0_removes_only_the_inlined_bodies_nothing_references() {
        let src = r#"
decl @describe(i32) import
func @exported(i32) export alwaysinline {
block0(x: i32):
  call @describe(x)
  return
}
func @in_body(i32) local alwaysinline {
block0(x: i32):
  call @describe(x)
  return
}
func @in_data(i32) local alwaysinline {
block0(x: i32):
  call @describe(x)
  return
}
func @from_kept(i32) local alwaysinline {
block0(x: i32):
  call @describe(x)
  return
}
func @keeps_another(i32) local alwaysinline {
block0(x: i32):
  p = symbol_addr @from_kept
  return
}
func @from_unreached(i32) local alwaysinline {
block0(x: i32):
  call @describe(x)
  return
}
func @unreached(i32) local {
block0(x: i32):
  p = symbol_addr @from_unreached
  call @leaf(x)
  return
}
func @wide(i32) local alwaysinline target_features "avx2" {
block0(x: i32):
  call @describe(x)
  return
}
func @pers(i32) local alwaysinline {
block0(x: i32):
  call @describe(x)
  return
}
func @leaf(i32) local alwaysinline {
block0(x: i32):
  call @describe(x)
  return
}
func @chain(i32) local alwaysinline {
block0(x: i32):
  call @leaf(x)
  return
}
data @table local rodata align 8 zero 8 reloc 0 @in_data
data @unused local rodata align 8 = "\01\00\00\00\00\00\00\00"
func @f(i32) export {
block0(x: i32):
  call @exported(x)
  call @in_body(x)
  p = symbol_addr @in_body
  call @in_data(x)
  q = symbol_addr @keeps_another
  call @wide(x)
  call @pers(x)
  call @chain(x)
  return
}
personality @pers
"#;
        let mut m = parse_module(src).unwrap();
        verify_module(&m).unwrap();
        let f = m.decls.func_by_name("f").unwrap();
        let before = m.clone();
        assert!(inline_always(&mut m.clone()), "calls took bodies");
        crate::optimize_module(&mut m, OptLevel::O0);
        verify_module(&m).unwrap();
        let text = forge_ir::print::function_to_string(m.body(f).unwrap(), Some(&m.decls));
        // Every call but the one that needs `avx2` took its body.
        assert_eq!(text.matches("call @describe(").count(), 5, "{text}");
        assert_eq!(text.matches("call @").count() - text.matches("call @describe(").count(), 1, "{text}");
        assert!(text.contains("call @wide("), "{text}");
        let has_body = |name: &str| m.body(m.decls.func_by_name(name).unwrap()).is_some();
        for kept in ["exported", "in_body", "in_data", "from_kept", "keeps_another", "from_unreached", "unreached", "wide", "pers", "f"] {
            assert!(has_body(kept), "@{kept} lost its body");
        }
        // `leaf` went into `chain` and into `unreached`, `chain` into `f`.
        assert!(!has_body("leaf") && !has_body("chain"));
        assert_eq!(m.decls.datas.len(), before.decls.datas.len());
        assert!(m.decls.data_by_name("unused").is_some());
        // Nothing but the bodies changed hands: same declarations.
        assert_eq!(m.decls.funcs.len(), before.decls.funcs.len());
        for (a, b) in m.decls.funcs.iter().zip(&before.decls.funcs) {
            assert_eq!((&a.name, a.linkage, a.inline), (&b.name, b.linkage, b.inline));
        }
    }

    #[test]
    fn always_inline_keeps_address_only_references_from_unchanged_bodies() {
        let mut m = parse_module(r#"
func @unused() local {
block0:
  return
}
func @address() local alwaysinline {
block0:
  return
}
func @take() -> i64 local {
block0:
  p = symbol_addr @address
  return p
}
func @copy() local alwaysinline {
block0:
  return
}
func @caller() export {
block0:
  call @copy()
  return
}
"#).unwrap();
        verify_module(&m).unwrap();
        assert!(inline_always(&mut m));
        verify_module(&m).unwrap();
        let kept = |name| m.body(m.decls.func_by_name(name).unwrap()).is_some();
        assert!(kept("address") && kept("take") && kept("unused"));
        assert!(!kept("copy"));
    }

    /// Without a call to inline, `O0` leaves the module as it is: an
    /// `alwaysinline` function nothing calls keeps its body.
    #[test]
    fn o0_without_an_inlined_call_removes_nothing() {
        let src = r#"
func @lonely(i32) -> i32 local alwaysinline {
block0(x: i32):
  return x
}
func @f(i32) -> i32 export {
block0(x: i32):
  return x
}
"#;
        let mut m = parse_module(src).unwrap();
        let before = forge_ir::print::module_to_string(&m);
        assert!(!inline_always(&mut m.clone()), "no call took a body");
        crate::optimize_module(&mut m, OptLevel::O0);
        assert_eq!(forge_ir::print::module_to_string(&m), before);
    }

    /// What `O0` computes does not change: the callers run their copies.
    #[test]
    fn o0_inlined_callers_compute_the_same_without_the_removed_bodies() {
        let src = r#"
func @twice(i64) -> i64 local alwaysinline {
block0(x: i64):
  y = iadd x, x
  return y
}
func @plus_twice(i64, i64) -> i64 local alwaysinline {
block0(a: i64, b: i64):
  t = call @twice(b)
  r = iadd a, t
  return r
}
func @f(i64, i64) -> i64 export {
block0(a: i64, b: i64):
  r = call @plus_twice(a, b)
  s = call @twice(r)
  return s
}
"#;
        let before = parse_module(src).unwrap();
        let mut after = before.clone();
        crate::optimize_module(&mut after, OptLevel::O0);
        verify_module(&after).unwrap();
        let f = after.decls.func_by_name("f").unwrap();
        assert!(after.body(after.decls.func_by_name("twice").unwrap()).is_none());
        assert!(after.body(after.decls.func_by_name("plus_twice").unwrap()).is_none());
        for (a, b) in [(1, 2), (-7, 40), (i64::MAX, 3)] {
            let args = [Val::i64(a), Val::i64(b)];
            assert_eq!(
                run_outcome(&after, f, &args, 100).result.unwrap(),
                run_outcome(&before, f, &args, 100).result.unwrap()
            );
        }
    }

    /// `-Copt-level=z` copies a body of a few instructions that `-O2` takes
    /// into each of its callers; one call site still moves the body.
    #[test]
    fn min_size_keeps_a_shared_mid_size_body_out_of_line() {
        let mut body = String::new();
        for i in 0..24 {
            let _ = writeln!(body, "  x{} = imul x{i}, x{i}", i + 1);
        }
        let src = format!(r#"
func @mid(i64) -> i64 local {{
block0(x0: i64):
{body}  return x24
}}
func @once(i64) -> i64 local {{
block0(x0: i64):
{body}  return x24
}}
func @a(i64) -> i64 export {{
block0(v: i64):
  r = call @mid(v)
  s = call @once(r)
  return s
}}
func @b(i64) -> i64 export {{
block0(v: i64):
  r = call @mid(v)
  return r
}}
func @c(i64) -> i64 export {{
block0(v: i64):
  r = call @mid(v)
  return r
}}
"#);
        let calls = |policy: InlinePolicy| {
            let mut m = parse_module(&src).unwrap();
            verify_module(&m).unwrap();
            optimize_module_staged(&mut m, OptLevel::O2, None, false, policy);
            let a = m.decls.func_by_name("a").unwrap();
            let text = forge_ir::print::function_to_string(m.body(a).unwrap(), Some(&m.decls));
            (text.contains("call @mid"), text.contains("call @once"))
        };
        assert_eq!(calls(InlinePolicy::Default), (false, false));
        assert_eq!(calls(InlinePolicy::MinSize), (true, false));
    }

    #[test]
    fn inline_call_uses_the_resolved_callee_return_value() {
        let mut m = parse_module(r#"
func @callee() -> i64 local {
block0:
  a = iconst.i64 1
  b = iconst.i64 2
  return b
}
func @caller() -> i64 export {
block0:
  r = call @callee()
  return r
}
"#).unwrap();
        let callee_id = m.decls.func_by_name("callee").unwrap();
        let caller_id = m.decls.func_by_name("caller").unwrap();
        let mut callee = m.bodies[callee_id.index()].take().unwrap();
        let insts = callee.block_insts(callee.layout[0]);
        let (a, b) = (callee.first_result(insts[0]), callee.first_result(insts[1]));
        callee.replace_uses(b, a);

        let caller = m.bodies[caller_id.index()].as_mut().unwrap();
        let entry = caller.layout[0];
        let call = caller.block_insts(entry)[0];
        let (cloned, cont) = inline_call(caller, entry, 0, call, &callee);
        caller.layout.extend(cloned);
        caller.layout.push(cont);

        verify_module(&m).unwrap();
        assert_eq!(run_outcome(&m, caller_id, &[], 20).result.unwrap(), vec![Val::i64(1)]);
    }

    #[test]
    fn inlining_a_protected_callee_protects_the_caller() {
        let m = parse_module(r#"
func @callee(i64) -> i64 local {
  stack_protector strong
  ss0 = slot 16 align 1
block0(v0: i64):
  v1 = stack_addr ss0
  store.i64 v0, v1
  v2 = load.i64 v1
  return v2
}
func @caller(i64) -> i64 export {
block0(v0: i64):
  v1 = call @callee(v0)
  return v1
}
"#).unwrap();
        let callee_id = m.decls.func_by_name("callee").unwrap();
        let caller_id = m.decls.func_by_name("caller").unwrap();
        let callee = m.bodies[callee_id.index()].clone().unwrap();
        let mut caller = m.bodies[caller_id.index()].clone().unwrap();
        assert_eq!(caller.stack_protector, forge_ir::StackProtector::None);
        let entry = caller.layout[0];
        let call = caller.block_insts(entry)[0];
        let (cloned, cont) = inline_call(&mut caller, entry, 0, call, &callee);
        caller.layout.extend(cloned);
        caller.layout.push(cont);
        assert_eq!(caller.stack_protector, forge_ir::StackProtector::Strong, "the callee's buffer moved into the caller's frame");
        // A stronger caller keeps its mode.
        let mut all = m.bodies[caller_id.index()].clone().unwrap();
        all.stack_protector = forge_ir::StackProtector::All;
        let entry = all.layout[0];
        let call = all.block_insts(entry)[0];
        let _ = inline_call(&mut all, entry, 0, call, &callee);
        assert_eq!(all.stack_protector, forge_ir::StackProtector::All);
    }

    /// About 160 instructions at the inliner's cost model.
    fn work(prefix: &str, a: &str, b: &str) -> String {
        let mut body = format!("  {prefix}0 = bxor {a}, {b}\n");
        for n in 0..80 {
            writeln!(body, "  {prefix}mul{n} = imul {prefix}{n}, {b}").unwrap();
            writeln!(body, "  {prefix}{} = iadd {prefix}mul{n}, {a}", n + 1).unwrap();
        }
        body
    }

    fn optimize_early(src: &str) -> (Module, Module) {
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let mut opt = orig.clone();
        optimize_module_staged(&mut opt, OptLevel::O3, Some(&mut |_: &Module| {}), true, InlinePolicy::Default);
        verify_module(&opt).unwrap();
        (orig, opt)
    }

    fn calls(m: &Module, caller: &str, callee: &str) -> bool {
        let f = m.body(m.decls.func_by_name(caller).unwrap()).unwrap();
        direct_callees(f).any(|g| m.decls.func(g).name == callee)
    }

    fn check_run(orig: &Module, opt: &Module, name: &str, args: &[u64]) {
        let id = orig.decls.func_by_name(name).unwrap();
        let args: Vec<_> = args.iter().copied().map(Val::u64).collect();
        let before = run_outcome(orig, id, &args, 10_000);
        assert!(before.result.is_ok(), "{before:?}");
        check_refines(&before, &run_outcome(opt, id, &args, 10_000)).unwrap();
    }

    #[test]
    fn big_o3_callers_share_mid_size_work_without_known_arguments() {
        let callee = work("v", "x", "y");
        let caller = work("q", "x", "y");
        for hint in ["", "inlinehint", "alwaysinline"] {
            let src = format!(r#"
decl @sink(i64) import nounwind
func @work(i64, i64) -> i64 local {hint} {{
block0(x: i64, y: i64):
{callee}  call @sink(v80)
  return v80
}}
func @large(i64, i64) -> i64 export {{
block0(x: i64, y: i64):
{caller}  r = call @work(q80, y)
  return r
}}
func @constant(i64, i64) -> i64 export {{
block0(x: i64, y: i64):
{caller}  k = iconst.i64 3
  r = call @work(q80, k)
  return r
}}
func @small(i64, i64) -> i64 export {{
block0(x: i64, y: i64):
  r = call @work(x, y)
  return r
}}
func @looped(i64, i64) -> i64 export {{
block0(x: i64, y: i64):
{caller}  one = iconst.i64 1
  jump block1(q80, y)
block1(acc: i64, n: i64):
  r = call @work(acc, y)
  c = call @constant(r, n)
  next = isub n, one
  brif next, block1(c, next), block2
block2:
  return c
}}
"#);
            let (orig, opt) = optimize_early(&src);
            assert_eq!(calls(&opt, "large", "work"), hint.is_empty(), "{hint}\n{opt}");
            for name in ["large", "constant", "small", "looped"] {
                if name != "large" {
                    assert!(!calls(&opt, name, "work"), "{name}\n{opt}");
                }
                check_run(&orig, &opt, name, &[11, 3]);
            }
        }
    }

    const DECODER_SLOW_OPS: usize = 40;

    /// The measured decoder shape: an `sret` pointer, pure loads in the entry
    /// and second guard, a success path, an entry-error path and a slow loop
    /// that meet at a shared join with a block argument. The loop and the
    /// slow arithmetic are inside the cut region.
    fn decoder_helper(hint: &str) -> String {
        let mut slow = String::new();
        let mut prev = String::from("acc4");
        for k in 0..DECODER_SLOW_OPS {
            let next = format!("x{k}");
            let (op, arg) = if k % 2 == 0 { ("imul", "n") } else { ("iadd", "a") };
            writeln!(slow, "  {next} = {op} {prev}, {arg}").unwrap();
            prev = next;
        }
        format!(r#"func @helper(i64 sret, i64, i64) local{hint} {{
  ss0 = slot 8 align 8
block0(p: i64, q: i64, bias: i64):
  n = load.i64 notrap q
  a = load.i64 notrap q+8
  zero = iconst.i64 0
  ok = icmp ult a, n
  brif ok, block10, block11
block10:
  b = load.i64 notrap q+8
  eight = iconst.i64 8
  small = icmp ult b, eight
  brif small, block1, block2
block1:
  r1 = iadd a, n
  jump block20(r1)
block11:
  r0 = isub n, a
  jump block20(r0)
block2:
  s0 = iadd a, a
  jump block3(s0, zero)
block3(acc3: i64, i3: i64):
  acc = iadd acc3, i3
  one = iconst.i64 1
  next = iadd i3, one
  more = icmp ult next, n
  brif more, block3(acc, next), block4(acc)
block4(acc4: i64):
{slow}  jump block20({prev})
block20(v: i64):
  w = iadd v, bias
  store w, p
  return
}}
"#)
    }

    fn decoder_large_work() -> String {
        format!("{}{}", work("u", "a", "n"), work("v", "u80", "n"))
    }

    /// `c0` is a large caller (the split rule's shared-copy budget); the
    /// remaining callers stay tiny.
    fn decoder_callers(src: &mut String, count: usize) {
        let large = decoder_large_work();
        write!(src, "func @c0(i64, i64) -> i64 export {{\n  ss0 = slot 8 align 8\n  ss1 = slot 16 align 8\nblock0(a: i64, n: i64):\n  p = stack_addr ss0\n  q = stack_addr ss1\n{large}  bias = iadd u80, v80\n  store notrap n, q\n  store notrap a, q+8\n  call @helper(p, q, bias)\n  r = load.i64 notrap p\n  return r\n}}\n").unwrap();
        for k in 1..count {
            write!(src, "func @c{k}(i64, i64) -> i64 export {{\n  ss0 = slot 8 align 8\n  ss1 = slot 16 align 8\nblock0(a: i64, n: i64):\n  p = stack_addr ss0\n  q = stack_addr ss1\n  bias = iadd a, n\n  store notrap n, q\n  store notrap a, q+8\n  call @helper(p, q, bias)\n  r = load.i64 notrap p\n  return r\n}}\n").unwrap();
        }
    }

    fn decoder_plan(src: &str) -> Option<Partial> {
        let m = parse_module(src).unwrap();
        verify_module(&m).unwrap();
        let f = m.body(m.decls.func_by_name("helper").unwrap()).unwrap();
        let cost = callee_cost(f, &m.decls, unwind_call_cost(), &[]);
        guard_split_plan(f, cost, &m.decls, &[])
    }

    #[test]
    fn second_guard_split_matches_the_decoder_shape_and_rejects_unsafe_guards() {
        let base = decoder_helper("");
        assert!(decoder_plan(&base).is_some(), "{base}");
        let last = format!("x{}", DECODER_SLOW_OPS - 1);
        for bad in [
            // A write, a stack dependency, a volatile load or an atomic load
            // in either guard.
            base.replace("  b = load.i64 notrap q+8", "  store notrap a, p\n  b = load.i64 notrap q+8"),
            base.replace("  b = load.i64 notrap q+8", "  sp = stack_addr ss0\n  b = load.i64 notrap q+8"),
            base.replace("  n = load.i64 notrap q", "  n = load.i64 volatile q"),
            base.replace("  b = load.i64 notrap q+8", "  b = load.i64 volatile q"),
            base.replace("  b = load.i64 notrap q+8", "  b = atomic_load.i64 acquire q"),
            // A second predecessor or a backedge into the second guard.
            base.replace("block11:\n  r0 = isub n, a\n  jump block20(r0)", "block11:\n  jump block10"),
            base.replace(&format!("  jump block20({last})"), "  jump block10"),
            // No loop in the cut region, or a loop left on the fast side.
            base.replace("  brif more, block3(acc, next), block4(acc)", "  jump block4(acc)"),
            base.replace("block1:\n  r1 = iadd a, n\n  jump block20(r1)", "block1:\n  jump block1"),
        ] {
            assert!(decoder_plan(&bad).is_none(), "{bad}");
        }
    }

    #[test]
    fn second_guard_split_keeps_the_decoder_fast_side_with_shared_joins() {
        if crate::options().inline_threshold.is_some() {
            return;
        }
        let mut src = decoder_helper("");
        decoder_callers(&mut src, 260);
        let orig = parse_module(&src).unwrap();
        let mut opt = orig.clone();
        opt.decls.x86_64 = true;
        optimize_module_staged(&mut opt, OptLevel::O3, Some(&mut |_: &Module| {}), true, InlinePolicy::Default);
        verify_module(&opt).unwrap();
        assert!(calls(&opt, "c0", "helper"), "a large caller takes the split:\n{opt}");
        assert!(!calls(&opt, "c1", "helper"), "a small caller keeps full inlining:\n{opt}");
        let c0 = opt.body(opt.decls.func_by_name("c0").unwrap()).unwrap();
        let text = forge_ir::print::function_to_string(c0, Some(&opt.decls));
        assert_eq!(text.matches("brif").count(), 2, "entry and second guard only:\n{text}");
        for args in [[3, 9], [20, 40], [9, 5], [0, 0], [100, 101]] {
            check_run(&orig, &opt, "c0", &args);
        }

        // A large caller with a known argument keeps the whole body.
        let mut known = decoder_helper("");
        decoder_callers(&mut known, 260);
        let large = decoder_large_work();
        known.push_str(&format!(r#"func @ck(i64, i64) -> i64 export {{
  ss0 = slot 8 align 8
  ss1 = slot 16 align 8
block0(a: i64, n: i64):
  p = stack_addr ss0
  q = stack_addr ss1
{large}  bias = iadd u80, v80
  three = iconst.i64 3
  store notrap n, q
  store notrap a, q+8
  call @helper(p, q, three)
  r = load.i64 notrap p
  t = iadd r, bias
  return t
}}
"#));
        let orig_k = parse_module(&known).unwrap();
        let ck = orig_k.body(orig_k.decls.func_by_name("ck").unwrap()).unwrap();
        assert!(inline_cost(ck) >= LARGE_CALLER, "the known-argument caller must be large");
        let mut opt_k = orig_k.clone();
        opt_k.decls.x86_64 = true;
        optimize_module_staged(&mut opt_k, OptLevel::O3, Some(&mut |_: &Module| {}), true, InlinePolicy::Default);
        verify_module(&opt_k).unwrap();
        assert!(!calls(&opt_k, "ck", "helper"), "a known argument keeps full inlining:\n{opt_k}");
        for args in [[3, 9], [20, 40], [9, 5], [0, 0]] {
            check_run(&orig_k, &opt_k, "ck", &args);
        }

        // Below the fan-out threshold two callers keep the whole body.
        let mut few = decoder_helper("");
        decoder_callers(&mut few, 2);
        let mut few_opt = parse_module(&few).unwrap();
        few_opt.decls.x86_64 = true;
        optimize_module_staged(&mut few_opt, OptLevel::O3, Some(&mut |_: &Module| {}), true, InlinePolicy::Default);
        verify_module(&few_opt).unwrap();
        assert!(!calls(&few_opt, "c0", "helper"), "two callers keep full inlining:\n{few_opt}");
    }

    /// The caller must itself be called at most `O3_FEW_SITES` times: a
    /// large wrapper shared by five callers would otherwise fan the split
    /// out into all of them.
    #[test]
    fn second_guard_split_skips_shared_callers() {
        if crate::options().inline_threshold.is_some() {
            return;
        }
        let mut src = decoder_helper("");
        decoder_callers(&mut src, 260);
        for k in 0..5 {
            write!(src, "func @w{k}(i64, i64) -> i64 export {{\nblock0(a: i64, n: i64):\n  r = call @c0(a, n)\n  return r\n}}\n").unwrap();
        }
        let mut m = parse_module(&src).unwrap();
        m.decls.x86_64 = true;
        optimize_module_staged(&mut m, OptLevel::O3, Some(&mut |_: &Module| {}), true, InlinePolicy::Default);
        verify_module(&m).unwrap();
        assert!(!calls(&m, "c0", "helper"), "a caller with five call sites must not split:\n{m}");
    }

    #[test]
    fn second_guard_split_stays_out_of_forced_and_other_policies() {
        if crate::options().inline_threshold.is_some() {
            return;
        }
        let mut forced = decoder_helper(" alwaysinline");
        decoder_callers(&mut forced, 260);
        let mut forced = parse_module(&forced).unwrap();
        forced.decls.x86_64 = true;
        optimize_module_staged(&mut forced, OptLevel::O3, Some(&mut |_: &Module| {}), true, InlinePolicy::Default);
        verify_module(&forced).unwrap();
        assert!(!calls(&forced, "c0", "helper"), "forced inlining must not split:\n{forced}");

        let mut whole = decoder_helper("");
        decoder_callers(&mut whole, 260);
        let mut m = parse_module(&whole).unwrap();
        m.decls.x86_64 = true;
        m.decls.whole_program = true;
        optimize_module_staged(&mut m, OptLevel::O3, Some(&mut |_: &Module| {}), true, InlinePolicy::Default);
        verify_module(&m).unwrap();
        assert!(!calls(&m, "c0", "helper"), "whole-program inlining must not split:\n{m}");

        let mut shared = decoder_helper("");
        decoder_callers(&mut shared, 260);
        let mut m = parse_module(&shared).unwrap();
        m.decls.x86_64 = true;
        optimize_module_staged(&mut m, OptLevel::O3, Some(&mut |_: &Module| {}), true, InlinePolicy::ShareCallees);
        verify_module(&m).unwrap();
        assert!(!calls(&m, "c0", "helper"), "ShareCallees must not split:\n{m}");
    }

    #[test]
    fn second_guard_split_stays_off_non_x86_64() {
        if crate::options().inline_threshold.is_some() {
            return;
        }
        let mut src = decoder_helper("");
        decoder_callers(&mut src, 260);
        let mut m = parse_module(&src).unwrap();
        m.decls.x86_64 = false;
        optimize_module_staged(&mut m, OptLevel::O3, Some(&mut |_: &Module| {}), true, InlinePolicy::Default);
        verify_module(&m).unwrap();
        assert!(!calls(&m, "c0", "helper"), "non-x86-64 must not split:\n{m}");
    }

    /// `sha1_digest_round_x4(abcd, work, 0)`: a `match` on the round's
    /// index, each arm a round function. The call is charged the arm its
    /// constant leaves, and a large caller judges it on that charge, not on
    /// the arms together.
    #[test]
    fn big_o3_callers_take_what_a_constant_leaves_of_a_callee() {
        if crate::options().inline_threshold.is_some() {
            return;
        }
        let caller = work("q", "x", "y");
        let arms: String = ["a", "b", "c", "d", "e"].iter().enumerate().map(|(k, p)| format!("block{}:\n{}  return {p}24\n", k + 1, chain(p, "x", "y", 24))).collect();
        let src = format!(
            r#"func @round(i64, i64, i64) -> i64 local {{
block0(x: i64, y: i64, i: i64):
  switch i, block5 [0: block1, 1: block2, 2: block3, 3: block4]
{arms}}}
func @large(i64, i64) -> i64 export {{
block0(x: i64, y: i64):
{caller}  zero = iconst.i64 0
  two = iconst.i64 2
  r = call @round(q80, y, zero)
  s = call @round(r, y, two)
  return s
}}
func @unknown(i64, i64) -> i64 export {{
block0(x: i64, y: i64):
{caller}  r = call @round(q80, x, y)
  s = call @round(r, x, y)
  return s
}}
"#
        );
        let (orig, opt) = optimize_early(&src);
        assert!(!calls(&opt, "large", "round"), "{opt}");
        // The five arms together are too much for the same caller.
        assert!(calls(&opt, "unknown", "round"), "{opt}");
        for args in [[11, 3], [0, 0], [5, 1], [7, 2]] {
            check_run(&orig, &opt, "large", &args);
            check_run(&orig, &opt, "unknown", &args);
        }
    }

    #[test]
    fn repeated_inlines_share_diverging_cold_tails_at_o2_and_o3() {
        let cold = work("v", "x", "y").lines().take(25).collect::<Vec<_>>().join("\n");
        let guard = |hint| format!(r#"
unwind
decl @__forge_test_throw(i64) import noreturn
func @guard(i64, i64, i64) -> i64 local {hint} {{
block0(tag: i64, x: i64, y: i64):
  brif tag, block1, block2
block1:
  a = iadd x, y
  return a
block2: cold
{cold}
  call @__forge_test_throw(v12)
  trap 1
}}
"#);
        let wrapper = |n| format!(r#"
func @site{n}(i64, i64, i64) -> i64 export {{
block0(tag: i64, x: i64, y: i64):
  r = call @guard(tag, x, y)
  invoke block1(r), catch block2
block1(res: i64):
  return res
block2:
  exc = landingpad
  return exc
}}
"#);
        for level in [OptLevel::O2, OptLevel::O3] {
            for (hint, sites, shares) in [("", 1, false), ("alwaysinline", 4, false), ("", 4, true)] {
                let mut src = guard(hint);
                for n in 0..sites {
                    src += &wrapper(n);
                }
                if shares {
                    src += r#"
func @constant(i64, i64) -> i64 export {
block0(x: i64, y: i64):
  one = iconst.i64 1
  r = call @guard(one, x, y)
  return r
}
func @looped(i64, i64, i64) -> i64 export {
block0(tag: i64, x: i64, y: i64):
  one = iconst.i64 1
  jump block1(x, y)
block1(acc: i64, n: i64):
  r = call @guard(tag, acc, y)
  n1 = isub n, one
  brif n1, block1(r, n1), block2
block2:
  return r
}
"#;
                }
                let orig = parse_module(&src).unwrap();
                let mut opt = orig.clone();
                optimize_module_staged(&mut opt, level, Some(&mut |_: &Module| {}), true, InlinePolicy::Default);
                verify_module(&opt).unwrap();
                let guard = opt.decls.func_by_name("guard").unwrap();
                let site = opt.decls.func_by_name("site0").unwrap();
                let f = opt.body(site).unwrap();
                assert_eq!(calls(&opt, "site0", "guard"), shares, "{level:?}\n{opt}");
                for (b, i) in f.layout_insts() {
                    if matches!(*f.inst(i), InstData::Call { callee, .. } if callee == guard) {
                        assert!(f.blocks[b.index()].cold, "{opt}");
                    }
                }
                check_run(&orig, &opt, "site0", &[1, 11, 3]);
                check_run(&orig, &opt, "site0", &[0, 11, 3]);
                if shares {
                    for name in ["constant", "looped"] {
                        assert!(!calls(&opt, name, "guard"), "{name}\n{opt}");
                    }
                    check_run(&orig, &opt, "constant", &[11, 3]);
                    check_run(&orig, &opt, "looped", &[1, 11, 3]);
                }
            }
        }
    }

    #[test]
    fn cold_tail_inlining_respects_noinline_and_variadic_callees() {
        for (hint, variadic, hot_prefix, extra_arg) in [
            ("", "", "", ""),
            ("noinline", "", "", ""),
            ("", ", ...", "  ap = variadic_start\n  va = load.i64 ap\n", ", y"),
        ] {
            let hot = chain("fast", "x", if variadic.is_empty() { "y" } else { "va" }, 2);
            let cold = chain("slow", "x", "y", 10);
            let mut src = format!(r#"
decl @sink(i64) import cold nounwind
func @guard(i64, i64, i64{variadic}) -> i64 local {hint} {{
block0(tag: i64, x: i64, y: i64):
  brif tag, block1, block2
block1:
{hot_prefix}{hot}  return fast2
block2: cold
{cold}  call @sink(slow10)
  trap 1
}}
"#);
            let wrapper = chain("work", "x", "y", 2);
            for n in 0..4 {
                src += &format!(r#"
func @site{n}(i64, i64, i64) -> i64 export {{
block0(tag: i64, x: i64, y: i64):
{wrapper}  r = call @guard(tag, work2, y{extra_arg})
  return r
}}
"#);
            }
            let mut m = parse_module(&src).unwrap();
            m.decls.whole_program = true;
            verify_module(&m).unwrap();
            optimize_module_staged(&mut m, OptLevel::O3, Some(&mut |_: &Module| {}), true, InlinePolicy::Default);
            verify_module(&m).unwrap();
            let guard = m.decls.func_by_name("guard").unwrap();
            let f = m.body(m.decls.func_by_name("site0").unwrap()).unwrap();
            let calls: Vec<_> = f.layout_insts().filter_map(|(b, i)| match *f.inst(i) {
                InstData::Call { callee, .. } if callee == guard => Some(b),
                _ => None,
            }).collect();
            assert_eq!(calls.len(), 1, "{m}");
            assert_eq!(f.blocks[calls[0].index()].cold, hint.is_empty() && variadic.is_empty(), "{m}");
        }
    }

    #[test]
    fn x86_shares_large_frames_but_still_moves_a_single_copy() {
        let body = chain("v", "x", "y", 30);
        for shared in [false, true] {
            let other = if shared { "  r = call @work(y, x)\n  return r" } else { "  return y" };
            let src = format!(r#"
decl @write(i64, i64) import nounwind
func @work(i64, i64) -> i64 local {{
  ss0 = slot 64 align 8
block0(x: i64, y: i64):
{body}  ptr = stack_addr ss0
  call @write(ptr, v30)
  result = load.i64 ptr
  return result
}}
func @first(i64, i64) -> i64 export {{
block0(x: i64, y: i64):
  r = call @work(x, y)
  return r
}}
func @second(i64, i64) -> i64 export {{
block0(x: i64, y: i64):
{other}
}}
"#);
            let mut m = parse_module(&src).unwrap();
            m.decls.x86_64 = true;
            verify_module(&m).unwrap();
            optimize_module_staged(&mut m, OptLevel::O3, Some(&mut |_: &Module| {}), true, InlinePolicy::Default);
            verify_module(&m).unwrap();
            assert_eq!(calls(&m, "first", "work"), shared, "{m}");
        }
    }

    #[test]
    fn x86_reuses_the_frame_of_a_small_pair_of_local_calls() {
        if crate::options().inline_threshold.is_some() {
            return;
        }
        let body = chain("v", "x", "y", 30);
        for (frame, third, keep) in [(64, false, false), (128, false, true), (64, true, true)] {
            let other = if third { "  r = call @work(y, x)\n  return r" } else { "  return y" };
            let src = format!(r#"
decl @write(i64, i64) import nounwind
func @work(i64, i64) -> i64 local {{
  ss0 = slot {frame} align 8
block0(x: i64, y: i64):
{body}  ptr = stack_addr ss0
  call @write(ptr, v30)
  result = load.i64 ptr
  return result
}}
func @pair(i64, i64) -> i64 export {{
block0(x: i64, y: i64):
  a = call @work(x, y)
  b = call @work(y, x)
  sum = iadd a, b
  return sum
}}
func @other(i64, i64) -> i64 export {{
block0(x: i64, y: i64):
{other}
}}
"#);
            let mut m = parse_module(&src).unwrap();
            m.decls.x86_64 = true;
            verify_module(&m).unwrap();
            optimize_module_staged(&mut m, OptLevel::O3, Some(&mut |_: &Module| {}), true, InlinePolicy::Default);
            verify_module(&m).unwrap();
            assert_eq!(calls(&m, "pair", "work"), keep, "{m}");
        }
    }

    #[test]
    fn x86_exposes_hinted_constructor_loops_with_small_frames() {
        if crate::options().inline_threshold.is_some() {
            return;
        }
        let body = chain("v", "i", "y", 20);
        for (frame, hint, keep) in [(64, " inlinehint", false), (128, " inlinehint", true), (64, "", true)] {
            let src = format!(r#"
decl @write(i64, i64) import nounwind
func @build(i64 sret, i64, i64) local{hint} {{
  ss0 = slot {frame} align 8
block0(out: i64, x: i64, y: i64):
  ptr = stack_addr ss0
  call @write(ptr, y)
  jump block1(x)
block1(i: i64):
{body}  call @write(ptr, v20)
  one = iconst.i64 1
  next = isub i, one
  brif next, block1(next), block2
block2:
  result = load.i64 ptr
  store result, out
  return
}}
func @first(i64 sret, i64, i64) export {{
block0(out: i64, x: i64, y: i64):
  call @build(out, x, y)
  return
}}
func @second(i64 sret, i64, i64) export {{
block0(out: i64, x: i64, y: i64):
  call @build(out, y, x)
  return
}}
"#);
            let mut m = parse_module(&src).unwrap();
            m.decls.x86_64 = true;
            verify_module(&m).unwrap();
            optimize_module_staged(&mut m, OptLevel::O3, Some(&mut |_: &Module| {}), true, InlinePolicy::Default);
            verify_module(&m).unwrap();
            assert_eq!(calls(&m, "first", "build"), keep, "frame={frame} hint={hint}: {m}");
        }
    }

    #[test]
    fn x86_limits_shared_copies_but_keeps_small_bodies_and_single_sites() {
        if crate::options().inline_threshold.is_some() {
            return;
        }
        // Each pair in a chain adds two instructions. Make the second
        // group shared beyond the few-site limit.
        for (size, work, sites, keep) in [
            (530, 11, 2, true),
            (530, 11, 1, false),
            (140, 16, 5, true),
            (140, 6, 5, false),
        ] {
            let body = chain("v", "x", "y", work);
            let preamble = chain("p", "x", "y", size);
            let mut src = format!(r#"
func @work(i64, i64) -> i64 local {{
block0(x: i64, y: i64):
{body}  return v{work}
}}
func @large(i64, i64) -> i64 export {{
block0(x: i64, y: i64):
{preamble}  r = call @work(p{size}, x)
  return r
}}
"#);
            for k in 1..sites {
                writeln!(src, "func @other{k}(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n  r = call @work(y, x)\n  return r\n}}").unwrap();
            }
            for x86 in [true, false] {
                let mut orig = parse_module(&src).unwrap();
                orig.decls.x86_64 = x86;
                verify_module(&orig).unwrap();
                let mut opt = orig.clone();
                optimize_module_staged(&mut opt, OptLevel::O3, Some(&mut |_: &Module| {}), true, InlinePolicy::Default);
                verify_module(&opt).unwrap();
                assert_eq!(calls(&opt, "large", "work"), x86 && keep, "x86={x86} size={size} work={work} sites={sites}");
                check_run(&orig, &opt, "large", &[3, 5]);
                if x86 && keep {
                    // A library cannot recover a missed copy once the
                    // caller has been marked pre-optimized for the linker.
                    let mut library = orig.clone();
                    optimize_module_staged(&mut library, OptLevel::O3, Some(&mut |_: &Module| {}), true, InlinePolicy::WholeProgramSpeed);
                    verify_module(&library).unwrap();
                    assert!(!calls(&library, "large", "work"), "size={size} work={work} sites={sites}");
                    check_run(&orig, &library, "large", &[3, 5]);
                }
            }
        }
    }

    #[test]
    fn stack_argument_and_single_site_still_inline_in_large_callers() {
        let callee = work("v", "x", "y");
        let caller = work("q", "x", "y");
        let src = format!(r#"
decl @sink(i64) import nounwind
func @work(i64, i64) -> i64 local {{
block0(x: i64, p: i64):
  y = load.i64 p
{callee}  call @sink(v80)
  return v80
}}
func @once(i64, i64) -> i64 local {{
block0(x: i64, y: i64):
{callee}  call @sink(v80)
  return v80
}}
func @stack(i64, i64) -> i64 export {{
  ss0 = slot 16 align 8
block0(x: i64, y: i64):
{caller}  base = stack_addr ss0
  offset = iconst.i64 8
  ptr = iadd base, offset
  store y, ptr
  r = call @work(q80, ptr)
  return r
}}
func @other(i64, i64) -> i64 export {{
block0(x: i64, p: i64):
  r = call @work(x, p)
  return r
}}
func @owner(i64, i64) -> i64 export {{
block0(x: i64, y: i64):
{caller}  r = call @once(q80, y)
  return r
}}
func @driver(i64, i64) -> i64 export {{
block0(x: i64, n: i64):
  one = iconst.i64 1
  jump block1(x, n)
block1(acc: i64, i: i64):
  r = call @stack(acc, i)
  next = isub i, one
  brif next, block1(r, next), block2
block2:
  return r
}}
"#);
        let (orig, opt) = optimize_early(&src);
        for (name, callee) in [("stack", "work"), ("owner", "once")] {
            assert!(!calls(&opt, name, callee), "{name}\n{opt}");
            check_run(&orig, &opt, name, &[11, 3]);
        }
    }

    #[test]
    fn big_o3_callers_share_bodies_grown_by_bottom_up_inlining() {
        let leaf = work("v", "x", "y");
        let caller = work("q", "x", "y");
        let src = format!(r#"
func @leaf(i64, i64) -> i64 local {{
block0(x: i64, y: i64):
{leaf}  return v80
}}
func @work(i64, i64) -> i64 local {{
block0(x: i64, y: i64):
  r = call @leaf(x, y)
  return r
}}
func @large(i64, i64) -> i64 export {{
block0(x: i64, y: i64):
{caller}  r = call @work(q80, y)
  return r
}}
func @small(i64, i64) -> i64 export {{
block0(x: i64, y: i64):
  r = call @work(x, y)
  return r
}}
"#);
        let (orig, opt) = optimize_early(&src);
        assert!(calls(&opt, "large", "work"), "{opt}");
        assert!(!calls(&opt, "small", "work"), "{opt}");
        assert!(!calls(&opt, "work", "leaf"), "{opt}");
        check_run(&orig, &opt, "large", &[11, 3]);
    }

    #[test]
    fn mid_size_body_with_an_indirect_call_keeps_its_inline_budget() {
        let callee = work("v", "x", "y");
        let caller = work("q", "x", "y");
        let src = format!(r#"
decl @sink(i64) import nounwind
func @work(i64, i64, i64) local {{
  sig0 = (i64)
block0(x: i64, y: i64, cb: i64):
{callee}  call @sink(v80)
  call_indirect sig0, cb(v80)
  return
}}
func @large(i64, i64, i64) export {{
block0(x: i64, y: i64, cb: i64):
{caller}  call @work(q80, y, cb)
  return
}}
func @small(i64, i64, i64) export {{
block0(x: i64, y: i64, cb: i64):
  call @work(x, y, cb)
  return
}}
func @run(i64, i64) export {{
block0(x: i64, y: i64):
  cb = symbol_addr @sink
  one = iconst.i64 1
  jump block1(y)
block1(i: i64):
  call @large(x, i, cb)
  next = isub i, one
  brif next, block1(next), block2
block2:
  return
}}
"#);
        let (orig, opt) = optimize_early(&src);
        assert!(!calls(&opt, "large", "work"), "{opt}");
        check_run(&orig, &opt, "run", &[11, 3]);
    }

    /// `n` pairs of instructions nothing folds, on values of block 0.
    fn chain(prefix: &str, a: &str, b: &str, n: usize) -> String {
        let mut body = format!("  {prefix}0 = bxor {a}, {b}\n");
        for k in 0..n {
            writeln!(body, "  {prefix}mul{k} = imul {prefix}{k}, {b}").unwrap();
            writeln!(body, "  {prefix}{} = iadd {prefix}mul{k}, {a}", k + 1).unwrap();
        }
        body
    }

    /// Drop glue outside loops (see `COLD_GLUE_THRESHOLD`): a copy that
    /// frees nothing the caller allocated stays a call; the same glue in a
    /// loop, or freeing what the caller allocated, is still inlined.
    #[test]
    fn cold_drop_glue_stays_a_call_outside_loops() {
        if crate::options().inline_threshold.is_some() {
            return;
        }
        let mut src = String::from(
            "decl @sink(i64) import nounwind\n\
             decl @__rust_alloc(i64, i64) -> i64 import nounwind\ndecl @__rust_dealloc(i64, i64, i64) import nounwind\n",
        );
        // 31 at the cost model: between `COLD_GLUE_THRESHOLD` and `GLUE_THRESHOLD`.
        src += &format!("func @glue(i64, i64) -> i64 local dropglue {{\nblock0(x: i64, y: i64):\n{}  return v15\n}}\n", chain("v", "x", "y", 15));
        src += &format!(
            "func @glue_free(i64, i64) -> i64 local dropglue {{\nblock0(p: i64, y: i64):\n  x = load.i64 p\n  eight = iconst.i64 8\n  call @__rust_dealloc(p, eight, eight)\n{}  return v13\n}}\n",
            chain("v", "x", "y", 13)
        );
        for k in 0..3 {
            src += &format!("func @once{k}(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n  r = call @glue(x, y)\n  return r\n}}\n");
            src += &format!(
                "func @looped{k}(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n  one = iconst.i64 1\n  jump block1(x, y)\nblock1(acc: i64, n: i64):\n  r = call @glue(acc, y)\n  next = isub n, one\n  brif next, block1(r, next), block2\nblock2:\n  return r\n}}\n"
            );
            src += &format!(
                "func @frees{k}(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n  sz = iconst.i64 8\n  p = call @__rust_alloc(sz, sz)\n  store x, p\n  r = call @glue_free(p, y)\n  return r\n}}\n"
            );
        }
        let (orig, opt) = optimize_early(&src);
        for k in 0..3 {
            assert!(calls(&opt, &format!("once{k}"), "glue"), "{opt}");
            assert!(!calls(&opt, &format!("looped{k}"), "glue"), "{opt}");
            assert!(!calls(&opt, &format!("frees{k}"), "glue_free"), "{opt}");
            check_run(&orig, &opt, &format!("once{k}"), &[11, 3]);
            check_run(&orig, &opt, &format!("looped{k}"), &[11, 3]);
        }
    }

    /// A caller past `BIG_CALLER` keeps glue above `BIG_CALLER_GLUE_THRESHOLD`
    /// out of line; a small caller still takes it. Three large callers keep
    /// the glue shared after the early inliner, so the full pipeline keeps
    /// the calls too.
    #[test]
    fn big_callers_keep_mid_size_glue_out_of_line() {
        if crate::options().inline_threshold.is_some() {
            return;
        }
        let caller = work("q", "x", "y");
        // 17: between `BIG_CALLER_GLUE_THRESHOLD` and `COLD_GLUE_THRESHOLD`.
        let mut src = format!("func @glue(i64, i64) -> i64 local dropglue {{\nblock0(x: i64, y: i64):\n{}  return v8\n}}\n", chain("v", "x", "y", 8));
        for k in 0..3 {
            src += &format!("func @large{k}(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n{caller}  r = call @glue(q80, y)\n  return r\n}}\n");
            src += &format!("func @small{k}(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n  r = call @glue(x, y)\n  return r\n}}\n");
        }
        let (orig, opt) = optimize_early(&src);
        for k in 0..3 {
            assert!(calls(&opt, &format!("large{k}"), "glue"), "{opt}");
            assert!(!calls(&opt, &format!("small{k}"), "glue"), "{opt}");
            check_run(&orig, &opt, &format!("large{k}"), &[11, 3]);
            check_run(&orig, &opt, &format!("small{k}"), &[11, 3]);
        }
        let mut full = orig.clone();
        crate::optimize_module(&mut full, OptLevel::O3);
        verify_module(&full).unwrap();
        for k in 0..3 {
            assert!(calls(&full, &format!("large{k}"), "glue"), "{full}");
            check_run(&orig, &full, &format!("large{k}"), &[11, 3]);
        }
    }

    /// An allocation and the drop glue that frees it in a rare arm of a wide
    /// `match`: `ends_meet` lets the glue past both the glue limit and the
    /// rare-block limit, so the pair meets and is inlined.
    #[test]
    fn rare_blocks_still_bring_allocation_and_release_together() {
        if crate::options().inline_threshold.is_some() {
            return;
        }
        let mut src = String::from(
            "decl @sink(i64) import nounwind\n\
             decl @__rust_alloc(i64, i64) -> i64 import nounwind\ndecl @__rust_dealloc(i64, i64, i64) import nounwind\n",
        );
        // 31 at the cost model: above `COLD_GLUE_THRESHOLD` and `RARE_SHARED_THRESHOLD`.
        src += &format!(
            "func @glue_free(i64, i64) -> i64 local dropglue {{\nblock0(p: i64, y: i64):\n  x = load.i64 p\n  eight = iconst.i64 8\n  call @__rust_dealloc(p, eight, eight)\n{}  return v13\n}}\n",
            chain("v", "x", "y", 13)
        );
        let mut arms = String::new();
        let mut cases = Vec::new();
        for k in 2..=9 {
            cases.push(format!("{}: block{k}", k - 1));
            writeln!(arms, "block{k}:\n  c{k} = iconst.i64 {k}\n  call @sink(c{k})\n  return x").unwrap();
        }
        for d in 0..2 {
            src += &format!(
                "func @dispatch{d}(i64, i64, i64) -> i64 export {{\nblock0(tag: i64, x: i64, y: i64):\n  switch tag, block10 [0: block1, {}]\n\
                 block1:\n  sz = iconst.i64 8\n  p = call @__rust_alloc(sz, sz)\n  store x, p\n  r = call @glue_free(p, y)\n  return r\n{arms}block10:\n  return y\n}}\n",
                cases.join(", ")
            );
        }
        let (orig, opt) = optimize_early(&src);
        for d in 0..2 {
            let name = format!("dispatch{d}");
            assert!(!calls(&opt, &name, "glue_free"), "{opt}");
            // Tag 0 calls the imported allocator, which the interpreter
            // does not model.
            for tag in [4, 20] {
                check_run(&orig, &opt, &name, &[tag, 11, 3]);
            }
        }
    }

    #[test]
    fn aside_limits_shared_non_leaf_expansion_without_making_the_arm_cold() {
        if crate::options().inline_threshold.is_some() {
            return;
        }
        let mut src = format!(
            r#"
func @sink(i64) -> i64 local noinline {{
block0(x: i64):
  return x
}}
func @helper(i64, i64) -> i64 local {{
block0(x: i64, y: i64):
{body}  result = call @sink(v30)
  return result
}}
func @leaf(i64, i64) -> i64 local {{
block0(x: i64, y: i64):
{body}  return v30
}}
"#,
            body = chain("v", "x", "y", 30)
        );
        for (name, marker) in [
            ("predicted", "aside"),
            ("ordinary", ""),
            ("large", "aside"),
            ("explicit", "cold"),
        ] {
            let other = if name == "large" {
                format!("{}  return w60", chain("w", "x", "y", 60))
            } else {
                "  return y".to_string()
            };
            writeln!(
                src,
                r#"
func @{name}(i64, i64) -> i64 export {{
block0(x: i64, y: i64):
  brif x, block1, block2
block1: {marker}
  a = call @helper(x, y)
  b = call @leaf(a, y)
  return b
block2:
{other}
}}"#
            )
            .unwrap();
        }
        let (orig, m) = optimize_early(&src);
        assert!(calls(&m, "predicted", "helper"), "{m}");
        assert!(!calls(&m, "predicted", "leaf"), "{m}");
        assert!(!calls(&m, "ordinary", "helper"), "{m}");
        assert!(!calls(&m, "large", "helper"), "{m}");
        assert!(calls(&m, "explicit", "helper"), "{m}");
        assert!(calls(&m, "explicit", "leaf"), "{m}");
        for x in [0, 7] {
            check_run(&orig, &m, "predicted", &[x, 3]);
        }
        // Reuse the same sites. Adding another caller would put the
        // helper over the few-site limit before hints are considered.
        let mut measured = orig;
        profile(&mut measured, "predicted", 10_000);
        optimize_module_staged(
            &mut measured,
            OptLevel::O3,
            Some(&mut |_: &Module| {}),
            true,
            InlinePolicy::Default,
        );
        verify_module(&measured).unwrap();
        assert!(!calls(&measured, "predicted", "helper"), "{measured}");
    }

    /// In a rare block (one arm of a wide `match`), a shared callee above
    /// `RARE_SHARED_THRESHOLD` that calls something stays a call; a leaf of
    /// the same size, and the same callee on a common path or in a loop,
    /// are inlined.
    #[test]
    fn rare_blocks_keep_shared_non_leaf_callees_out_of_line() {
        if crate::options().inline_threshold.is_some() {
            return;
        }
        let mut src = String::from("decl @sink(i64) import nounwind\n");
        // 28 and 25 at the cost model.
        src += &format!("func @helper(i64, i64) -> i64 local {{\nblock0(x: i64, y: i64):\n{}  call @sink(v12)\n  return v12\n}}\n", chain("v", "x", "y", 12));
        src += &format!("func @leaf(i64, i64) -> i64 local {{\nblock0(x: i64, y: i64):\n{}  return v12\n}}\n", chain("v", "x", "y", 12));
        let mut arms = String::new();
        let mut cases = Vec::new();
        for k in 3..=9 {
            cases.push(format!("{}: block{k}", k - 1));
            writeln!(arms, "block{k}:\n  c{k} = iconst.i64 {k}\n  call @sink(c{k})\n  return x").unwrap();
        }
        src += &format!(
            "func @dispatch(i64, i64, i64) -> i64 export {{\nblock0(tag: i64, x: i64, y: i64):\n  switch tag, block10 [0: block1, 1: block2, {}]\n\
             block1:\n  r = call @helper(x, y)\n  return r\nblock2:\n  s = call @leaf(x, y)\n  return s\n{arms}block10:\n  return y\n}}\n",
            cases.join(", ")
        );
        src += "func @common(i64, i64) -> i64 export {\nblock0(x: i64, y: i64):\n  r = call @helper(x, y)\n  s = call @leaf(r, y)\n  return s\n}\n";
        src += "func @looped(i64, i64) -> i64 export {\nblock0(x: i64, y: i64):\n  one = iconst.i64 1\n  jump block1(x, y)\nblock1(acc: i64, n: i64):\n  r = call @helper(acc, y)\n  next = isub n, one\n  brif next, block1(r, next), block2\nblock2:\n  return r\n}\n";
        let (orig, opt) = optimize_early(&src);
        assert!(calls(&opt, "dispatch", "helper"), "{opt}");
        assert!(!calls(&opt, "dispatch", "leaf"), "{opt}");
        assert!(!calls(&opt, "common", "helper"), "{opt}");
        assert!(!calls(&opt, "looped", "helper"), "{opt}");
        for tag in [0, 1, 4, 20] {
            check_run(&orig, &opt, "dispatch", &[tag, 11, 3]);
        }
        check_run(&orig, &opt, "common", &[11, 3]);
        check_run(&orig, &opt, "looped", &[11, 3]);
    }

    /// A recursive caller, which `BIG_CALLER` leaves alone, of `pairs`
    /// instruction pairs that calls `@work` in `site`.
    fn recursive(name: &str, pairs: usize, site: &str) -> String {
        format!(r#"
func @{name}(i64, i64) -> i64 export {{
  ss0 = slot 512 align 8
block0(x: i64, y: i64):
  brif y, block1, block2
block1:
  one = iconst.i64 1
  down = isub y, one
  deep = call @{name}(x, down)
{caller}{site}block2:
  return x
}}
"#, caller = chain("q", "deep", "x", pairs), site = site.replace("$q", &format!("q{pairs}")))
    }

    #[test]
    fn large_recursive_callers_share_bodies_nothing_specializes() {
        let body = chain("v", "x", "y", 130);
        // Above `LARGE_CALLER_THRESHOLD`, within `O3_FEW_NOLOOP_THRESHOLD` and
        // the footprint budget of a small caller (`FOOTPRINT_MIN`).
        let shared = chain("v", "x", "y", 90);
        let src = format!(r#"
decl @sink(i64) import nounwind
func @work(i64, i64) -> i64 local {{
block0(x: i64, y: i64):
{shared}  return v90
}}
func @required(i64, i64) -> i64 local alwaysinline {{
block0(x: i64, y: i64):
{body}  return v130
}}
func @once(i64, i64) -> i64 local {{
block0(x: i64, y: i64):
{body}  return v130
}}
func @select(i64, i64) -> i64 local {{
block0(x: i64, mode: i64):
  call @sink(x)
  brif mode, block1, block2
block1:
  r = iadd x, mode
  return r
block2:
{wide}  return w90
}}
func @fields(i64, ptr) -> i64 local {{
block0(x: i64, p: ptr):
{fields}  return s48
}}
func @apply(i64, i64, ptr) -> i64 local {{
  sig0 = (i64)
block0(x: i64, y: i64, cb: ptr):
{shared}  call_indirect sig0, cb(v90)
  return v90
}}
{large}{memory}{small}{always}{owner}{constant}{stack}{callback}{looped}
func @others(i64, i64, ptr) -> i64 export {{
block0(x: i64, y: i64, p: ptr):
  a = call @work(x, y)
  b = call @select(a, y)
  c = call @fields(b, p)
  d = call @apply(c, y, p)
  return d
}}
"#,
            wide = chain("w", "x", "mode", 90),
            fields = {
                let mut t = String::from("  s0 = bxor x, x\n");
                for k in 0..48 {
                    writeln!(t, "  l{k} = load.i64 p+{}\n  store x, p+{}\n  t{k} = imul s{k}, x\n  s{} = iadd t{k}, l{k}", k * 8, k * 8, k + 1).unwrap();
                }
                t
            },
            large = recursive("large", 130, "  r = call @work($q, x)\n  return r\n"),
            memory = recursive("memory", 130, "  r = call @fields($q, x)\n  return r\n"),
            small = recursive("small", 4, "  r = call @work($q, x)\n  return r\n"),
            always = recursive("always", 130, "  r = call @required($q, x)\n  return r\n"),
            owner = recursive("owner", 130, "  r = call @once($q, x)\n  return r\n"),
            constant = recursive("constant", 130, "  k = iconst.i64 3\n  r = call @select($q, k)\n  return r\n"),
            stack = recursive("stack", 130, &((0..48).map(|k| format!("  pp{k} = stack_addr ss0+{}\n  store x, pp{k}\n", k * 8)).collect::<String>() + "  r = call @fields($q, pp0)\n  return r\n")),
            callback = recursive("callback", 130, "  cb = symbol_addr @sink\n  r = call @apply($q, x, cb)\n  return r\n"),
            looped = recursive("looped", 130, "  jump block3($q, x)\nblock3(acc: i64, n: i64):\n  r = call @work(acc, y)\n  next = isub n, one\n  brif next, block3(r, next), block4\nblock4:\n  return r\n"));
        let (orig, opt) = optimize_early(&src);
        for (caller, callee) in [("large", "work"), ("memory", "fields")] {
            assert!(calls(&opt, caller, callee), "{caller}");
        }
        for (caller, callee) in [
            ("small", "work"), ("always", "required"), ("owner", "once"), ("constant", "select"),
            ("stack", "fields"), ("callback", "apply"), ("looped", "work"),
        ] {
            assert!(!calls(&opt, caller, callee), "{caller}");
        }
        for name in ["large", "small", "always", "owner", "constant", "stack", "callback", "looped"] {
            check_run(&orig, &opt, name, &[3, 2]);
        }
    }

    #[test]
    fn a_large_caller_stops_copying_shared_bodies_once_it_has_doubled() {
        // Bodies of about 150, each called from two places.
        let n = 8;
        let mut src = String::new();
        let (mut large, mut other) = (String::new(), String::new());
        for k in 0..n {
            src += &format!("func @work{k}(i64, i64) -> i64 local {{\nblock0(x: i64, y: i64):\n{}  return v75\n}}\n", chain("v", "x", "y", 75).replacen("bxor", ["bxor", "iadd", "isub", "imul", "band", "bor", "ishl", "ushr"][k], 1));
            let from = if k == 0 { "$q".into() } else { format!("r{}", k - 1) };
            writeln!(large, "  r{k} = call @work{k}({from}, x)").unwrap();
            let from = if k == 0 { "x".into() } else { format!("r{}", k - 1) };
            writeln!(other, "  r{k} = call @work{k}({from}, y)").unwrap();
        }
        src += &recursive("large", 130, &format!("{large}  return r{}\n", n - 1));
        src += &format!("func @others(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n{other}  return r{}\n}}\n", n - 1);
        let (orig, opt) = optimize_early(&src);
        let left = (0..n).filter(|k| calls(&opt, "large", &format!("work{k}"))).count();
        assert!((1..n).contains(&left), "{left}");
        check_run(&orig, &opt, "large", &[3, 2]);
    }

    fn optimize_sharing(src: &str) -> (Module, Module) {
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let mut opt = orig.clone();
        optimize_module_staged(&mut opt, OptLevel::O3, Some(&mut |_: &Module| {}), true, InlinePolicy::ShareCallees);
        verify_module(&opt).unwrap();
        (orig, opt)
    }

    /// `@work` (about 160) and small callers of it, with what specializes it.
    fn shared_module() -> String {
        let body = chain("v", "x", "y", 78);
        let mut fields = String::from("  s0 = bxor x, x\n");
        for k in 0..32 {
            writeln!(fields, "  l{k} = load.i64 p+{}\n  store x, p+{}\n  t{k} = imul s{k}, x\n  s{} = iadd t{k}, l{k}", k * 8, k * 8, k + 1).unwrap();
        }
        let hinted = chain("v", "x", "y", 100);
        format!(r#"
decl @sink(i64) import nounwind
func @work(i64, i64) -> i64 local {{
block0(x: i64, y: i64):
{body}  call @sink(v78)
  return v78
}}
func @hinted(i64, i64) -> i64 local inlinehint {{
block0(x: i64, y: i64):
{hinted}  call @sink(v100)
  return v100
}}
func @required(i64, i64) -> i64 local alwaysinline {{
block0(x: i64, y: i64):
{body}  call @sink(v78)
  return v78
}}
func @once(i64, i64) -> i64 local {{
block0(x: i64, y: i64):
{body}  call @sink(v78)
  return v78
}}
func @lazy(i64, i64) -> i64 local {{
block0(x: i64, y: i64):
  brif y, block1, block2
block1:
  r = iadd x, y
  return r
block2:
{body}  call @sink(v78)
  return v78
}}
func @select(i64, i64) -> i64 local {{
block0(x: i64, mode: i64):
  call @sink(x)
  brif mode, block1, block2
block1:
  r = iadd x, mode
  return r
block2:
{wide}  return w78
}}
func @fields(i64, ptr) -> i64 local {{
block0(x: i64, p: ptr):
{fields}  return s32
}}
func @shared(i64, i64) -> i64 export {{
block0(x: i64, y: i64):
  r = call @work(x, y)
  return r
}}
func @guarded(i64, i64) -> i64 export {{
block0(x: i64, y: i64):
  r = call @lazy(x, y)
  return r
}}
func @memory(i64, ptr) -> i64 export {{
block0(x: i64, p: ptr):
  r = call @fields(x, p)
  return r
}}
func @constant(i64) -> i64 export {{
block0(x: i64):
  k = iconst.i64 3
  r = call @select(x, k)
  return r
}}
func @stack(i64) -> i64 export {{
  ss0 = slot 256 align 8
block0(x: i64):
  p = stack_addr ss0
{stores}  r = call @fields(x, p)
  return r
}}
func @hint(i64, i64) -> i64 export {{
block0(x: i64, y: i64):
  r = call @hinted(x, y)
  return r
}}
func @always(i64, i64) -> i64 export {{
block0(x: i64, y: i64):
  r = call @required(x, y)
  return r
}}
func @owner(i64, i64) -> i64 export {{
block0(x: i64, y: i64):
  r = call @once(x, y)
  return r
}}
func @looped(i64, i64) -> i64 export {{
block0(x: i64, y: i64):
  one = iconst.i64 1
  jump block1(x, y)
block1(acc: i64, n: i64):
  r = call @work(acc, y)
  s = call @stack(r)
  next = isub n, one
  brif next, block1(s, next), block2
block2:
  return s
}}
func @others(i64, i64) -> i64 export {{
block0(x: i64, y: i64):
  a = call @select(x, y)
  b = call @lazy(a, y)
  c = call @hinted(b, y)
  d = call @required(c, y)
  return d
}}
"#, wide = chain("w", "x", "mode", 78),
            stores = (0..32).map(|k| format!("  pp{k} = stack_addr ss0+{}\n  store x, pp{k}\n", k * 8)).collect::<String>())
    }

    const SHARED_RUNS: [(&str, &str, &[u64]); 8] = [
        ("shared", "work", &[11, 3]), ("guarded", "lazy", &[11, 0]), ("guarded", "lazy", &[11, 3]), ("constant", "select", &[11]),
        ("stack", "fields", &[11]), ("hint", "hinted", &[11, 3]), ("owner", "once", &[11, 3]), ("looped", "work", &[11, 3]),
    ];

    #[test]
    fn sharing_keeps_unspecialized_bodies_out_of_small_callers() {
        let (orig, opt) = optimize_sharing(&shared_module());
        assert!(calls(&opt, "shared", "work"), "{opt}");
        assert!(calls(&opt, "memory", "fields"), "{opt}");
        for (name, _, args) in SHARED_RUNS {
            check_run(&orig, &opt, name, args);
        }
        let (orig, opt) = optimize_early(&shared_module());
        assert!(!calls(&opt, "shared", "work"), "{opt}");
        assert!(!calls(&opt, "memory", "fields"), "{opt}");
        check_run(&orig, &opt, "shared", &[11, 3]);
    }

    #[test]
    fn sharing_takes_the_fast_side_of_a_body_it_turns_down() {
        let (_, opt) = optimize_sharing(&shared_module());
        let f = opt.body(opt.decls.func_by_name("guarded").unwrap()).unwrap();
        // The fast side, and the call that is left of the slow one.
        assert!(calls(&opt, "guarded", "lazy"), "{opt}");
        assert!(f.layout.len() > 1 && inline_cost(f) < 20, "{opt}");
        let (_, opt) = optimize_early(&shared_module());
        assert!(!calls(&opt, "guarded", "lazy"), "{opt}");
    }

    #[test]
    fn sharing_takes_what_the_arguments_cut_down() {
        let (_, opt) = optimize_sharing(&shared_module());
        for (caller, callee) in [("constant", "select"), ("stack", "fields")] {
            assert!(!calls(&opt, caller, callee), "{caller}\n{opt}");
        }
    }

    #[test]
    fn sharing_leaves_loops_hints_required_and_moved_bodies_alone() {
        let (_, opt) = optimize_sharing(&shared_module());
        for (caller, callee) in [("looped", "work"), ("hint", "hinted"), ("always", "required"), ("owner", "once")] {
            assert!(!calls(&opt, caller, callee), "{caller}\n{opt}");
        }
    }

    #[test]
    fn sharing_does_nothing_in_a_whole_program_or_below_o3() {
        let mut whole = parse_module(&shared_module()).unwrap();
        whole.decls.whole_program = true;
        let mut o2 = parse_module(&shared_module()).unwrap();
        for (m, level) in [(&mut whole, OptLevel::O3), (&mut o2, OptLevel::O2)] {
            let mut usual = m.clone();
            optimize_module_staged(m, level, Some(&mut |_: &Module| {}), true, InlinePolicy::ShareCallees);
            optimize_module_staged(&mut usual, level, Some(&mut |_: &Module| {}), true, InlinePolicy::Default);
            assert_eq!(m.to_string(), usual.to_string());
        }
        assert!(!calls(&whole, "shared", "work"));
    }

    #[test]
    fn keep_the_speed_pipeline_but_limit_shared_copies() {
        if crate::options().inline_threshold.is_some() {
            return;
        }
        let source = shared_module();
        let (_, usual) = optimize_early(&source);
        let mut compact = parse_module(&source).unwrap();
        optimize_module_staged(&mut compact, OptLevel::O3, Some(&mut |_: &Module| {}), true, InlinePolicy::SmallCallees);
        verify_module(&compact).unwrap();
        assert!(!calls(&usual, "shared", "work"));
        assert!(calls(&compact, "shared", "work"));
        assert!(!calls(&compact, "shared", "required"));
        assert!(!calls(&compact, "shared", "once"));
    }

    #[test]
    fn a_callee_with_many_callers_is_not_copied_with_its_calls() {
        let explicit = crate::options().inline_threshold;
        if explicit.is_none() {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "inline::tests::a_callee_with_many_callers_is_not_copied_with_its_calls"])
                .env("FORGE_INLINE_THRESHOLD", "400")
                .output()
                .unwrap();
            assert!(out.status.success() && String::from_utf8_lossy(&out.stdout).contains("1 passed"), "{out:?}");
        } else if explicit != Some(400) {
            return;
        }
        // `sites` callers of a body with a call of its own, which the O2
        // threshold takes.
        let source = |sites: usize, in_loop: bool| {
            let mut src = String::from(
                "decl @ext(i64) -> i64 import
func @lookup(i64) -> i64 local {
block0(a: i64):
  b = call @ext(a)
  k = iconst.i64 0x9e3779b97f4a7c15
  c = imul b, k
  d = bxor c, a
  e = iadd d, b
  g = imul e, a
  h = bxor g, c
  i = iadd h, d
  j = bxor i, e
",
            );
            for n in 0..6 {
                let last = if n == 0 { "j".into() } else { format!("y{}", n - 1) };
                src += &format!("  x{n} = imul {last}, h\n  y{n} = bxor x{n}, c\n");
            }
            src += "  return y5\n}\n";
            for n in 0..sites {
                src += &if in_loop {
                    format!("func @f{n}(i64) -> i64 export {{\nblock0(a: i64):\n  jump block1(a)\nblock1(x: i64):\n  y = call @lookup(x)\n  z = icmp ugt y, a\n  brif z, block1(y), block2\nblock2:\n  return y\n}}\n")
                } else {
                    format!("func @f{n}(i64) -> i64 export {{\nblock0(a: i64):\n  b = call @lookup(a)\n  c = iadd b, a\n  return c\n}}\n")
                };
            }
            src
        };
        let copied = |sites, in_loop, policy| {
            let mut m = parse_module(&source(sites, in_loop)).unwrap();
            optimize_module_staged(&mut m, OptLevel::O3, Some(&mut |_: &Module| {}), true, policy);
            verify_module(&m).unwrap();
            !calls(&m, "f0", "lookup")
        };
        let few = FEW_COPIES_SITES as usize;
        assert!(copied(few, false, InlinePolicy::FewCopies));
        assert_eq!(copied(few + 1, false, InlinePolicy::FewCopies), explicit.is_some());
        // A loop runs the call more than once, and the other policy copies.
        assert!(copied(few + 1, true, InlinePolicy::FewCopies));
        assert!(copied(few + 1, false, InlinePolicy::SmallCallees));
    }

    #[test]
    fn sharing_does_nothing_with_an_explicit_threshold() {
        // The options are read once per process: again in a child with it set.
        const NAME: &str = "FORGE_INLINE_THRESHOLD";
        if std::env::var_os(NAME).is_none() {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "inline::tests::sharing_does_nothing_with_an_explicit_threshold"])
                .env(NAME, "400")
                .output()
                .unwrap();
            assert!(out.status.success() && String::from_utf8_lossy(&out.stdout).contains("1 passed"), "{out:?}");
            return;
        }
        let (_, sharing) = optimize_sharing(&shared_module());
        let (_, usual) = optimize_early(&shared_module());
        assert_eq!(sharing.to_string(), usual.to_string());
        assert!(!calls(&sharing, "shared", "work"));
    }

    /// A recursive caller (`BIG_CALLER` leaves it alone) that calls six
    /// shared bodies of about 160, three sites each (`LARGE_CALLER` alone
    /// takes four of them, until `LARGE_CALLER_COPIES`), then callees
    /// that the budget must not charge: a moved body, an `Always` one, a
    /// `<= O3_THRESHOLD` `#[inline]` one, one of two sites, one its constant
    /// cuts down and a small one.
    fn footprint_module() -> String {
        let n = 6;
        let mut src = String::from("decl @sink(i64) import nounwind\n");
        let (mut big, mut others) = (String::new(), String::new());
        for k in 0..n {
            let op = ["bxor", "iadd", "isub", "band", "bor", "ishl"][k];
            src += &format!("func @work{k}(i64, i64) -> i64 local {{\nblock0(x: i64, y: i64):\n{}  return v80\n}}\n", chain("v", "x", "y", 80).replacen("bxor", op, 1));
            let from = if k == 0 { "$q".into() } else { format!("r{}", k - 1) };
            writeln!(big, "  r{k} = call @work{k}({from}, x)").unwrap();
            writeln!(others, "  o{k} = call @work{k}(x, y)\n  p{k} = call @work{k}(y, x)").unwrap();
        }
        let body = chain("v", "x", "y", 80);
        let small_hint = chain("h", "x", "y", 50); // cost ~101 <= O3_THRESHOLD
        src += &format!(r#"
func @once(i64, i64) -> i64 local {{
block0(x: i64, y: i64):
{body}  return v80
}}
func @required(i64, i64) -> i64 local alwaysinline {{
block0(x: i64, y: i64):
{body}  return v80
}}
func @hinted(i64, i64) -> i64 local inlinehint {{
block0(x: i64, y: i64):
{small_hint}  return h50
}}
func @pair(i64, i64) -> i64 local {{
block0(x: i64, y: i64):
{body}  return v80
}}
func @select(i64, i64) -> i64 local {{
block0(x: i64, mode: i64):
  call @sink(x)
  brif mode, block1, block2
block1:
  r = iadd x, mode
  return r
block2:
{wide}  return w60
}}
func @tiny(i64, i64) -> i64 local {{
block0(x: i64, y: i64):
{tiny}  return t8
}}
func @others(i64, i64) -> i64 export {{
block0(x: i64, y: i64):
{others}  h0 = call @hinted(x, y)
  h1 = call @hinted(h0, x)
  a = call @pair(h1, y)
  b = call @select(a, y)
  c = call @select(b, x)
  d = call @tiny(c, y)
  e = call @tiny(d, x)
  return e
}}
"#, wide = chain("w", "x", "mode", 60), tiny = chain("t", "x", "y", 8));
        let tail = "  s0 = call @once(r5, x)\n  s1 = call @required(s0, x)\n  h = call @hinted(s1, x)\n  s2 = call @pair(h, x)\n  k = iconst.i64 3\n  s3 = call @select(s2, k)\n  s4 = call @tiny(s3, x)\n  return s4\n";
        src += &recursive("big", 10, &format!("{big}{tail}"));
        src
    }

    fn footprint_calls_left(opt: &Module) -> usize {
        (0..6).filter(|k| calls(opt, "big", &format!("work{k}"))).count()
    }

    const FOOTPRINT_EXEMPT: [&str; 6] = ["once", "required", "hinted", "pair", "select", "tiny"];

    #[test]
    fn footprint_budget_charges_shared_copies_of_a_large_caller() {
        let (orig, opt) = optimize_early(&footprint_module());
        // One copy fits in `FOOTPRINT_MIN`, the second goes past it.
        assert_eq!(footprint_calls_left(&opt), 5, "{opt}");
        assert!(!calls(&opt, "big", "work0"), "{opt}");
        check_run(&orig, &opt, "big", &[3, 2]);
    }

    #[test]
    fn footprint_budget_spares_moved_required_hinted_paired_specialized_and_small_callees() {
        let (orig, opt) = optimize_early(&footprint_module());
        for callee in FOOTPRINT_EXEMPT {
            assert!(!calls(&opt, "big", callee), "{callee}\n{opt}");
        }
        check_run(&orig, &opt, "big", &[3, 2]);
        check_run(&orig, &opt, "others", &[3, 2]);
    }

    #[test]
    fn footprint_budget_spares_forwarding_wrappers() {
        // A body above `FOOTPRINT_MIN` with three wrappers around it.
        let body = chain("v", "x", "y", 130);
        let mut src = format!("func @work(i64, i64) -> i64 local {{\nblock0(x: i64, y: i64):\n{body}  return v130\n}}\n");
        for k in 0..3 {
            src += &format!("func @w{k}(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n  r = call @work(x, y)\n  return r\n}}\n");
        }
        let (orig, opt) = optimize_early(&src);
        for k in 0..3 {
            assert!(!calls(&opt, &format!("w{k}"), "work"), "w{k}\n{opt}");
        }
        check_run(&orig, &opt, "w0", &[3, 2]);
    }

    /// Past the footprint budget, a callee with a small fast side and a
    /// trapping cold tail too small for a generic partial plan.
    fn footprint_cold_tail_module(slots: &str, guard: &str) -> String {
        let (fast, cold) = (chain("f", "x", "y", 20), chain("c", "x", "y", 40));
        let work = chain("v", "x", "y", 80);
        let tail = "  w = call @work($q, x)\n  g = call @guard(x, w, y)\n  return g\n";
        format!(r#"
decl @sink(i64) import nounwind
func @work(i64, i64) -> i64 local {{
block0(x: i64, y: i64):
{work}  return v80
}}
func @guard(i64, i64, i64) -> i64 local {{
{slots}block0(tag: i64, x: i64, y: i64):
{guard}block1:
{fast}  return f20
block2: cold
{cold}  call @sink(c40)
  trap 1
}}
func @others(i64, i64) -> i64 export {{
block0(x: i64, y: i64):
  a = call @work(x, y)
  b = call @work(a, x)
  c = call @guard(x, b, y)
  d = call @guard(y, c, x)
  return d
}}
{}"#, recursive("big", 10, tail))
    }

    #[test]
    fn footprint_budget_keeps_the_cold_tail_of_a_body_without_a_partial_plan() {
        let (orig, opt) = optimize_early(&footprint_cold_tail_module("", "  brif tag, block1, block2\n"));
        assert!(!calls(&opt, "big", "work"), "{opt}");
        // The fast side is copied, the call stays on the cold side only.
        let guard = opt.decls.func_by_name("guard").unwrap();
        let f = opt.body(opt.decls.func_by_name("big").unwrap()).unwrap();
        let mut seen = false;
        for (b, i) in f.layout_insts() {
            if matches!(*f.inst(i), InstData::Call { callee, .. } if callee == guard) {
                seen = true;
                assert!(f.blocks[b.index()].cold, "{opt}");
            }
        }
        assert!(seen, "{opt}");
        check_run(&orig, &opt, "big", &[3, 2]);
    }

    #[test]
    fn footprint_budget_leaves_a_guard_that_depends_on_its_stack_frame() {
        let src = footprint_cold_tail_module(
            "  ss0 = slot 8 align 8\n",
            "  addr = stack_addr ss0\n  cond = icmp ne addr, tag\n  brif cond, block1, block2\n",
        );
        let (orig, opt) = optimize_early(&src);
        assert!(!calls(&opt, "big", "work"), "{opt}");
        let guard = opt.decls.func_by_name("guard").unwrap();
        let f = opt.body(opt.decls.func_by_name("big").unwrap()).unwrap();
        assert!(f.layout_insts().any(|(b, i)| {
            !f.blocks[b.index()].cold && matches!(*f.inst(i), InstData::Call { callee, .. } if callee == guard)
        }), "{opt}");
        check_run(&orig, &opt, "big", &[3, 2]);
    }

    #[test]
    fn footprint_budget_does_not_charge_exempt_copies() {
        // A <= O3_THRESHOLD `#[inline]` body (~101), then an ordinary one (~161):
        // together they exceed `FOOTPRINT_MIN` (256), so the exempt `#[inline]`
        // copy must not charge the budget and must leave `work` its room.
        let small_hint = chain("h", "x", "y", 50);
        let body = chain("v", "x", "y", 80);
        let tail = "  h = call @hinted($q, x)\n  w = call @work(h, x)\n  return w\n";
        let src = format!(r#"
func @hinted(i64, i64) -> i64 local inlinehint {{
block0(x: i64, y: i64):
{small_hint}  return h50
}}
func @work(i64, i64) -> i64 local {{
block0(x: i64, y: i64):
{body}  return v80
}}
func @others(i64, i64) -> i64 export {{
block0(x: i64, y: i64):
  a = call @hinted(x, y)
  b = call @hinted(a, x)
  c = call @work(b, y)
  d = call @work(c, x)
  return d
}}
{}"#, recursive("big", 10, tail));
        let (orig, opt) = optimize_early(&src);
        assert!(!calls(&opt, "big", "hinted"), "{opt}");
        assert!(!calls(&opt, "big", "work"), "{opt}");
        check_run(&orig, &opt, "big", &[3, 2]);
    }

    #[test]
    fn footprint_budget_is_off_with_its_variable() {
        // The options are read once per process: each case in a child with
        // the variable set explicitly, whatever the runner inherited.
        const NAME: &str = "FORGE_NO_INLINE_FOOTPRINT";
        const CHILD: &str = "FORGE_TEST_FOOTPRINT_CHILD";
        let Some(expect) = std::env::var_os(CHILD) else {
            // On: one copy fits in `FOOTPRINT_MIN`. Off: `LARGE_CALLER`
            // alone, four copies, then `LARGE_CALLER_SPENT`.
            for (value, left) in [("0", "5"), ("1", "2")] {
                let out = std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", "inline::tests::footprint_budget_is_off_with_its_variable"])
                    .env_remove("FORGE_INLINE_THRESHOLD")
                    .env(NAME, value)
                    .env(CHILD, left)
                    .output()
                    .unwrap();
                assert!(out.status.success() && String::from_utf8_lossy(&out.stdout).contains("1 passed"), "{value}: {out:?}");
            }
            return;
        };
        let (orig, opt) = optimize_early(&footprint_module());
        assert_eq!(footprint_calls_left(&opt).to_string(), expect.to_string_lossy(), "{opt}");
        check_run(&orig, &opt, "big", &[3, 2]);
    }

    /// Callees around the few-site limits (see `O3_FEW_SITES`): `six` (a
    /// cost of about 140, six call sites), `three` (the same body, three
    /// sites), `looped` (about 260, two sites, both in loops), and for the
    /// gate (`FEW_BENEFIT_COST`) `plain` (about 220 with a call, three
    /// sites, nothing known at them), `select` (the same behind a branch on
    /// a constant) and `leaf` (`plain` without the call).
    fn few_sites_module() -> String {
        let mid = chain("v", "x", "y", 70);
        let large = chain("v", "x", "y", 130);
        let mut src = format!(
            "func @six(i64, i64) -> i64 local {{\nblock0(x: i64, y: i64):\n{mid}  return v70\n}}\n\
             func @three(i64, i64) -> i64 local {{\nblock0(x: i64, y: i64):\n{}  return v70\n}}\n\
             func @looped(i64, i64) -> i64 local {{\nblock0(x: i64, y: i64):\n{large}  return v130\n}}\n",
            mid.replacen("bxor", "isub", 1)
        );
        let wide = chain("w", "x", "y", 110);
        src += &format!(
            "decl @sink(i64) import nounwind\n\
             func @plain(i64, i64) -> i64 local {{\nblock0(x: i64, y: i64):\n{wide}  call @sink(w110)\n  return w110\n}}\n\
             func @leaf(i64, i64) -> i64 local {{\nblock0(x: i64, y: i64):\n{}  return w110\n}}\n\
             func @select(i64, i64) -> i64 local {{\nblock0(x: i64, mode: i64):\n  brif mode, block1, block2\nblock1:\n  r = iadd x, mode\n  return r\n\
             block2:\n{}  call @sink(w110)\n  return w110\n}}\n",
            wide.replacen("bxor", "isub", 1),
            wide.replace(", y", ", x").replacen("bxor", "iadd", 1)
        );
        for k in 0..3 {
            src += &format!(
                "func @g{k}(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n{0}  one = iconst.i64 1\n  a = call @plain(g10, y)\n  b = call @select(a, one)\n  return b\n}}\n\
                 func @h{k}(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n{0}  c = call @leaf(g10, y)\n  return c\n}}\n",
                // Above `FOOTPRINT_WRAPPER`: not forwarding wrappers. (One
                // body of about 220 each, within the footprint budget.)
                chain("g", "x", "y", 10)
            );
        }
        for k in 0..3 {
            src += &format!("func @c{k}(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n  a = call @six(x, y)\n  b = call @six(y, a)\n  c = call @three(b, x)\n  return c\n}}\n");
        }
        for k in 0..2 {
            src += &format!(
                "func @l{k}(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n  one = iconst.i64 1\n  jump block1(x, y)\n\
                 block1(acc: i64, n: i64):\n  r = call @looped(acc, y)\n  h = call @h{k}(r, y)\n  c = call @c{k}(h, y)\n  n1 = isub n, one\n  brif n1, block1(c, n1), block2\nblock2:\n  return c\n}}\n"
            );
        }
        src += "func @l2(i64, i64) -> i64 export {\nblock0(x: i64, y: i64):\n  one = iconst.i64 1\n  jump block1(x, y)\nblock1(acc: i64, n: i64):\n  h = call @h2(acc, y)\n  c = call @c2(h, y)\n  n1 = isub n, one\n  brif n1, block1(c, n1), block2\nblock2:\n  return c\n}\n";
        src
    }

    #[test]
    fn few_site_limit_follows_its_variable() {
        // The options are read once per process: each case in a child with
        // the variable set explicitly, whatever the runner inherited.
        const NAME: &str = "FORGE_NO_FEW_SITES_LIMIT";
        const CHILD: &str = "FORGE_TEST_FEW_SITES_CHILD";
        let Some(off) = std::env::var_os(CHILD) else {
            for value in ["0", "1"] {
                let out = std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", "inline::tests::few_site_limit_follows_its_variable"])
                    .env_remove("FORGE_INLINE_THRESHOLD")
                    .env_remove("FORGE_NO_ICF")
                    .env(NAME, value)
                    .env(CHILD, value)
                    .output()
                    .unwrap();
                assert!(out.status.success() && String::from_utf8_lossy(&out.stdout).contains("1 passed"), "{value}: {out:?}");
            }
            return;
        };
        let wide = off == "1";
        // Six identical arms cross the tight O3 limit only. Nine cross
        // both limits. Check the actual pre-inline wiring at both levels.
        for (level, count, merged) in [
            (OptLevel::O2, 6, false),
            (OptLevel::O2, 9, true),
            (OptLevel::O3, 6, !wide),
        ] {
            let mut m = parse_module(&dispatch_fixture(count, "")).unwrap();
            optimize_module_staged(&mut m, level, Some(&mut |_| {}), true, InlinePolicy::Default);
            verify_module(&m).unwrap();
            let route = m.body(m.decls.func_by_name("route").unwrap()).unwrap();
            let helper = m.decls.func_by_name("h0").unwrap();
            assert_eq!(direct_callees(route).filter(|&id| id == helper).count() == count, merged, "{level:?} {count}");
        }
        let (orig, opt) = optimize_early(&few_sites_module());
        for k in 0..3 {
            let c = format!("c{k}");
            // Three sites: a few-site callee either way.
            assert!(!calls(&opt, &c, "three"), "{opt}");
            // Six: past `O3_FEW_SITES`, within `O3_FEW_SITES_WIDE`.
            assert_eq!(calls(&opt, &c, "six"), !wide, "{opt}");
            check_run(&orig, &opt, &c, &[3, 2]);
        }
        for k in 0..2 {
            let l = format!("l{k}");
            // Past `O3_FEW_LOOP_THRESHOLD` with the loop bonus, within the wide one.
            assert_eq!(calls(&opt, &l, "looped"), !wide, "{opt}");
            check_run(&orig, &opt, &l, &[3, 2]);
        }
        for k in 0..3 {
            let g = format!("g{k}");
            // Nothing survives the gate but a call; with the wide limits
            // the gate is off.
            assert_eq!(calls(&opt, &g, "plain"), !wide, "{opt}");
            // The constant cuts the body down, and a leaf is left alone: a
            // copy either way.
            assert!(!calls(&opt, &g, "select"), "{opt}");
            assert!(!calls(&opt, &format!("h{k}"), "leaf"), "{opt}");
            check_run(&orig, &opt, &g, &[3, 2]);
            check_run(&orig, &opt, &format!("h{k}"), &[3, 2]);
        }
    }

    /// Callees the benefit gate (see `BENEFIT_COST`) judges, three call
    /// sites each unless said otherwise, and callers that copy them with
    /// and without a benefit.
    fn benefit_module() -> String {
        let mut src = String::from(
            "decl @sink(i64) import nounwind\ndecl @report(i64) import cold nounwind\ndecl @report2(i64) import cold nounwind\n\
             decl @__rust_alloc(i64, i64) -> i64 import nounwind\ndecl @__rust_dealloc(i64, i64, i64) import nounwind\n",
        );
        let chain70 = chain("v", "x", "y", 70);
        let chain90 = chain("v", "x", "y", 90);
        // (a) An error constructor: it returns only through a cold call.
        for (name, attr) in [("error_ctor", ""), ("error_once", ""), ("error_always", "alwaysinline")] {
            src += &format!("func @{name}(i64, i64) -> i64 local {attr} {{\nblock0(x: i64, y: i64):\n{chain70}  call @report(v70)\n  return v70\n}}\n");
        }
        // (a) A plain body, called on an error path once and on hot paths.
        src += &format!("func @mid(i64, i64) -> i64 local {{\nblock0(x: i64, y: i64):\n{chain70}  return v70\n}}\n");
        // (b) Drop glue called in loops: plain, cut down by a constant, and
        // freeing what the caller allocated.
        src += &format!("func @glue(i64, i64) -> i64 local dropglue {{\nblock0(x: i64, y: i64):\n{chain90}  return v90\n}}\n");
        src += &format!(
            "func @glue_mode(i64, i64) -> i64 local dropglue {{\nblock0(x: i64, mode: i64):\n  brif mode, block1, block2\nblock1:\n  one = iconst.i64 1\n  r = iadd x, one\n  return r\nblock2:\n{}  return w90\n}}\n",
            chain("w", "x", "mode", 90)
        );
        src += &format!(
            "func @glue_free(i64, i64) -> i64 local dropglue {{\nblock0(p: i64, y: i64):\n  x = load.i64 p\n  eight = iconst.i64 8\n  call @__rust_dealloc(p, eight, eight)\n{}  return v84\n}}\n",
            chain("v", "x", "y", 84)
        );
        let lp = |name: &str, callee: &str, pre: &str, arg: &str| {
            format!(
                "func @{name}(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n  one = iconst.i64 1\n  jump block1(x, y)\nblock1(acc: i64, n: i64):\n{pre}  r = call @{callee}({arg}, y)\n  next = isub n, one\n  brif next, block1(r, next), block2\nblock2:\n  return r\n}}\n"
            )
        };
        for k in 0..3 {
            src += &format!("func @e{k}(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n  r = call @error_ctor(x, y)\n  return r\n}}\n");
            src += &format!("func @a{k}(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n  r = call @error_always(x, y)\n  return r\n}}\n");
            src += &format!("func @hot{k}(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n  r = call @mid(x, y)\n  return r\n}}\n");
            src += &lp(&format!("gloop{k}"), "glue", "", "acc");
            src += &lp(&format!("gmode{k}"), "glue_mode", "  m = iconst.i64 1\n", "acc");
            src += &lp(&format!("gfree{k}"), "glue_free", "  sz = iconst.i64 8\n  p = call @__rust_alloc(sz, sz)\n  store acc, p\n", "p");
        }
        // `glue_mode`'s constant: `m` is passed instead of `y`.
        src = src.replace("r = call @glue_mode(acc, y)", "r = call @glue_mode(acc, m)");
        src += "func @once(i64, i64) -> i64 export {\nblock0(x: i64, y: i64):\n  r = call @error_once(x, y)\n  return r\n}\n";
        // A site of `@mid` in a block that returns only through cold calls.
        src += r#"func @doomed(i64, i64) -> i64 export {
block0(x: i64, y: i64):
  brif y, block1, block4
block1:
  r = call @mid(x, y)
  c = icmp ult r, x
  brif c, block2, block3
block2:
  call @report(r)
  return r
block3:
  call @report2(x)
  return x
block4:
  return x
}
"#;
        src
    }

    /// The calls the benefit gate keeps: three of `error_ctor`, one of
    /// `mid` and three of `glue`.
    fn benefit_calls_left(opt: &Module) -> usize {
        (0..3)
            .map(|k| {
                [("e", "error_ctor"), ("gloop", "glue")].iter().filter(|(c, g)| calls(opt, &format!("{c}{k}"), g)).count()
            })
            .sum::<usize>()
            + calls(opt, "doomed", "mid") as usize
    }

    #[test]
    fn benefit_gate_keeps_unspecialized_copies_out_of_line() {
        if !crate::options().inline_benefit || crate::options().inline_threshold.is_some() {
            return;
        }
        let (orig, opt) = optimize_early(&benefit_module());
        // (a) the error constructor and the error site, (b) drop glue in a
        // loop.
        assert_eq!(benefit_calls_left(&opt), 7, "{opt}");
        for k in 0..3 {
            check_run(&orig, &opt, &format!("gloop{k}"), &[11, 3]);
        }
    }

    #[test]
    fn benefit_gate_takes_specialized_and_required_copies() {
        if crate::options().inline_threshold.is_some() {
            return;
        }
        let (orig, opt) = optimize_early(&benefit_module());
        for k in 0..3 {
            // A constant that prunes the body, an allocation that meets its
            // release, `Always`, and hot sites.
            for (caller, callee) in [("gmode", "glue_mode"), ("gfree", "glue_free"), ("a", "error_always"), ("hot", "mid")] {
                assert!(!calls(&opt, &format!("{caller}{k}"), callee), "{caller}{k}: {opt}");
            }
            check_run(&orig, &opt, &format!("gmode{k}"), &[11, 3]);
        }
        // The body moves into its only caller.
        assert!(!calls(&opt, "once", "error_once"), "{opt}");
    }

    #[test]
    fn benefit_gate_is_off_with_its_variable() {
        // The options are read once per process: each case in a child with
        // the variable set explicitly, whatever the runner inherited.
        const NAME: &str = "FORGE_NO_INLINE_BENEFIT";
        const CHILD: &str = "FORGE_TEST_BENEFIT_CHILD";
        let Some(expect) = std::env::var_os(CHILD) else {
            for (value, left) in [("0", "7"), ("1", "0")] {
                let out = std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", "inline::tests::benefit_gate_is_off_with_its_variable"])
                    .env_remove("FORGE_INLINE_THRESHOLD")
                    .env(NAME, value)
                    .env(CHILD, left)
                    .output()
                    .unwrap();
                assert!(out.status.success() && String::from_utf8_lossy(&out.stdout).contains("1 passed"), "{value}: {out:?}");
            }
            return;
        };
        let (orig, opt) = optimize_early(&benefit_module());
        assert_eq!(benefit_calls_left(&opt).to_string(), expect.to_string_lossy(), "{opt}");
        for k in 0..3 {
            check_run(&orig, &opt, &format!("gloop{k}"), &[11, 3]);
        }
    }

    #[test]
    fn benefit_gate_leaves_hot_loops_that_never_return_alone() {
        if !crate::options().inline_benefit || crate::options().inline_threshold.is_some() {
            return;
        }
        // `serve` returns on one side, reaches a cold call on another, and
        // loops for good on the third: the loop is no error path.
        let body = chain("v", "x", "y", 100);
        let mut src = format!(
            "decl @sink(i64) import nounwind\ndecl @report(i64) import cold nounwind\n\
             func @work(i64, i64) -> i64 local {{\nblock0(x: i64, y: i64):\n{body}  return v100\n}}\n"
        );
        src += r#"func @serve(i64, i64) -> i64 export {
block0(x: i64, y: i64):
  brif y, block1(x), block2
block1(acc: i64):
  r = call @work(acc, y)
  call @sink(r)
  jump block1(r)
block2:
  brif x, block3, block4
block3:
  call @report(x)
  return x
block4:
  return x
}
"#;
        // A loop with a `return` that nothing reaches.
        src += r#"func @spin(i64, i64) -> i64 export {
block0(x: i64, y: i64):
  jump block1(x)
block1(acc: i64):
  call @sink(acc)
  jump block1(acc)
block2:
  call @report(y)
  return y
}
"#;
        for k in 0..2 {
            src += &format!("func @w{k}(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n  r = call @work(x, y)\n  return r\n}}\n");
        }
        let orig = parse_module(&src).unwrap();
        let body = |name: &str| orig.body(orig.decls.func_by_name(name).unwrap()).unwrap();
        let serve = body("serve");
        let errs = error_blocks(serve, &orig.decls);
        assert!(errs.iter().all(|&e| !e), "{errs:?}");
        assert!(!returns_through_cold(body("spin"), &orig.decls));
        let (orig, opt) = optimize_early(&src);
        assert!(!calls(&opt, "serve", "work"), "{opt}");
        check_run(&orig, &opt, "serve", &[11, 0]);
    }

    #[test]
    fn benefit_gate_keeps_the_cold_tail_of_a_body_without_a_partial_plan() {
        if !crate::options().inline_benefit || crate::options().inline_threshold.is_some() {
            return;
        }
        // A pure guard, a returning fast side and a trapping cold tail too
        // small for a generic partial plan, called on an error path.
        let (fast, cold) = (chain("f", "x", "y", 20), chain("c", "x", "y", 40));
        let mut src = format!(
            r#"decl @sink(i64) import nounwind
decl @report(i64) import cold nounwind
decl @report2(i64) import cold nounwind
func @guard(i64, i64, i64) -> i64 local {{
block0(tag: i64, x: i64, y: i64):
  brif tag, block1, block2
block1:
{fast}  return f20
block2: cold
{cold}  call @sink(c40)
  trap 1
}}
func @doomed(i64, i64) -> i64 export {{
block0(x: i64, y: i64):
  brif y, block1, block4
block1:
  r = call @guard(x, x, y)
  c = icmp ult r, x
  brif c, block2, block3
block2:
  call @report(r)
  return r
block3:
  call @report2(x)
  return x
block4:
  return x
}}
"#
        );
        for k in 0..2 {
            src += &format!("func @g{k}(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n  r = call @guard(x, x, y)\n  return r\n}}\n");
        }
        let (orig, opt) = optimize_early(&src);
        let guard = opt.decls.func_by_name("guard").unwrap();
        let f = opt.body(opt.decls.func_by_name("doomed").unwrap()).unwrap();
        let mut seen = false;
        for (b, i) in f.layout_insts() {
            if matches!(*f.inst(i), InstData::Call { callee, .. } if callee == guard) {
                seen = true;
                assert!(f.blocks[b.index()].cold, "{opt}");
            }
        }
        assert!(seen, "{opt}");
        check_run(&orig, &opt, "doomed", &[11, 0]);
    }

    #[test]
    fn benefit_gate_still_copies_a_result_dropped_at_once() {
        if !crate::options().inline_benefit || crate::options().inline_threshold.is_some() {
            return;
        }
        // An allocating constructor whose full copy has no benefit but whose
        // fast side fits, called on an error path that frees what it built
        // at once: the whole body goes in at the first look, not its fast
        // side first.
        let make = format!(
            "  brif x, block1, block2\nblock1:\n  eight = iconst.i64 8\n  a = call @__rust_alloc(eight, eight)\n  store a, p\n  return x\nblock2:\n{}  sz = iconst.i64 8\n  b = call @__rust_alloc(sz, sz)\n  store b, p\n  return v100\n",
            chain("v", "x", "x", 100)
        );
        let src = format!(
            r#"decl @report(i64) import cold nounwind
decl @report2(i64) import cold nounwind
decl @__rust_alloc(i64, i64) -> i64 import nounwind
decl @__rust_dealloc(i64, i64, i64) import nounwind
func @make(i64, i64) -> i64 local {{
block0(p: i64, x: i64):
{make}}}
func @peek(i64, i64) -> i64 export {{
  ss0 = slot 8 align 8
block0(x: i64, y: i64):
  p = stack_addr ss0
  brif y, block1, block4
block1:
  r = call @make(p, x)
  ptr = load.i64 p
  eight = iconst.i64 8
  call @__rust_dealloc(ptr, eight, eight)
  brif r, block2, block3
block2:
  call @report(x)
  return x
block3:
  call @report2(y)
  return y
block4:
  return x
}}
func @keep(i64, i64) -> i64 export {{
block0(p: i64, x: i64):
  r = call @make(p, x)
  return r
}}
"#
        );
        let (_, opt) = optimize_early(&src);
        assert!(!calls(&opt, "peek", "make"), "{opt}");
    }

    #[test]
    fn few_site_gate_still_copies_a_result_dropped_at_once() {
        let o = crate::options();
        if !o.few_sites_limit || o.inline_threshold.is_some() {
            return;
        }
        // An allocating constructor with two call sites, no error path and
        // a cheap fast side: the benefit gate leaves it alone, and the
        // few-site gate finds too much of its full copy (about 270) left.
        // Its result is freed at once, so the whole body still goes in.
        let make = format!(
            "  brif x, block1, block2\nblock1:\n  eight = iconst.i64 8\n  a = call @__rust_alloc(eight, eight)\n  store a, p\n  return x\nblock2:\n{}  sz = iconst.i64 8\n  b = call @__rust_alloc(sz, sz)\n  store b, p\n  return v130\n",
            chain("v", "x", "x", 130)
        );
        let pad = chain("g", "x", "y", 10);
        let src = format!(
            r#"decl @__rust_alloc(i64, i64) -> i64 import nounwind
decl @__rust_dealloc(i64, i64, i64) import nounwind
func @make(i64, i64) -> i64 local {{
block0(p: i64, x: i64):
{make}}}
func @peek(i64, i64) -> i64 export {{
  ss0 = slot 8 align 8
block0(x: i64, y: i64):
{pad}  p = stack_addr ss0
  r = call @make(p, g10)
  ptr = load.i64 p
  eight = iconst.i64 8
  call @__rust_dealloc(ptr, eight, eight)
  return r
}}
func @keep(i64, i64) -> i64 export {{
block0(p: i64, x: i64):
  r = call @make(p, x)
  return r
}}
"#
        );
        let (_, opt) = optimize_early(&src);
        assert!(!calls(&opt, "peek", "make"), "{opt}");
    }

    #[test]
    fn a_loop_takes_a_search_whose_result_it_drops() {
        let o = crate::options();
        if !o.few_sites_limit || o.inline_threshold.is_some() {
            return;
        }
        // `search` returns a buffer through `p`, has two call sites and a
        // loop. `main` is larger than `DROPPED_RESULT_CALLER`: only the loop
        // rule takes the call, once `drop`, still a call when the first
        // sweep meets `search`, has been copied.
        let pad = chain("g", "x", "y", 100);
        let src = |cost: usize, sites: usize, dropped: bool, looped: bool| {
            let work = chain("v", "k", "s", cost);
            let drop = if dropped { "  call @drop(p)\n" } else { "  call @sink(p)\n" };
            let back = if looped { "  brif more, block1(i1, s1), block2(s1)" } else { "  jump block2(s1)" };
            let others: String = (1..sites)
                .map(|k| {
                    format!("func @keep{k}(i64, i64) -> i64 export {{\nblock0(p: i64, x: i64):\n  r = call @search(p, x)\n  return r\n}}\n")
                })
                .collect();
            format!(
                r#"decl @__rust_alloc(i64, i64) -> i64 import nounwind
decl @__rust_dealloc(i64, i64, i64) import nounwind
decl @sink(i64) import nounwind
func @drop(i64) local {{
block0(p: i64):
  q = load.i64 p+8
  n = load.i64 p
  one = iconst.i64 1
  brif n, block1, block2
block1:
  call @__rust_dealloc(q, n, one)
  jump block2
block2:
  return
}}
func @search(i64, i64) -> i64 local {{
block0(p: i64, x: i64):
  size = iconst.i64 64
  one = iconst.i64 1
  zero = iconst.i64 0
  q = call @__rust_alloc(size, one)
  jump block1(zero, x)
block1(k: i64, s: i64):
{work}  k1 = iadd k, one
  more = icmp ult k1, x
  brif more, block1(k1, v{cost}), block2
block2:
  store v{cost}, q
  store size, p
  store q, p+8
  store k1, p+16
  return v{cost}
}}
func @main(i64, i64) -> i64 export {{
  ss0 = slot 24 align 8
block0(x: i64, y: i64):
{pad}  zero = iconst.i64 0
  one = iconst.i64 1
  p = stack_addr ss0
  jump block1(zero, g100)
block1(i: i64, s: i64):
  r = call @search(p, i)
  n = load.i64 p+16
{drop}  s0 = iadd s, r
  s1 = iadd s0, n
  i1 = iadd i, one
  more = icmp ult i1, y
{back}
block2(res: i64):
  return res
}}
{others}"#
            )
        };
        for (cost, sites, dropped, looped, inlined) in [
            (150, 2, true, true, true),
            (150, 4, true, true, true),
            (150, 5, true, true, false),
            (450, 2, true, true, false),
            (150, 2, false, true, false),
            (150, 2, true, false, false),
        ] {
            let (_, opt) = optimize_early(&src(cost, sites, dropped, looped));
            assert_eq!(!calls(&opt, "main", "search"), inlined, "{cost} {sites} {dropped} {looped}\n{opt}");
        }
    }

    #[test]
    fn a_search_whose_result_a_loop_keeps_still_gives_its_fast_side() {
        let o = crate::options();
        if !o.few_sites_limit || o.inline_threshold.is_some() {
            return;
        }
        // The loop hands the result to `sink`, so the last sweep has no drop
        // to find. Nothing else is inlined in `main`.
        let work = chain("v", "k", "s", 150);
        let src = format!(
            r#"decl @__rust_alloc(i64, i64) -> i64 import nounwind
decl @sink(i64) import nounwind
decl @quick(i64) import nounwind
func @search(i64, i64) -> i64 local {{
block0(p: i64, x: i64):
  zero = iconst.i64 0
  brif x, block1, block4
block1:
  size = iconst.i64 64
  one = iconst.i64 1
  q = call @__rust_alloc(size, one)
  jump block2(zero, x)
block2(k: i64, s: i64):
{work}  k1 = iadd k, one
  more = icmp ult k1, x
  brif more, block2(k1, v150), block3
block3:
  store v150, q
  store size, p
  store q, p+8
  return v150
block4:
  store zero, p
  call @quick(zero)
  return zero
}}
func @main(i64, i64) -> i64 export {{
  ss0 = slot 24 align 8
block0(x: i64, y: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  p = stack_addr ss0
  jump block1(zero, x)
block1(i: i64, s: i64):
  r = call @search(p, i)
  call @sink(p)
  s1 = iadd s, r
  i1 = iadd i, one
  more = icmp ult i1, y
  brif more, block1(i1, s1), block2
block2:
  return s1
}}
func @keep(i64, i64) -> i64 export {{
block0(p: i64, x: i64):
  r = call @search(p, x)
  return r
}}
"#
        );
        let (_, opt) = optimize_early(&src);
        assert!(calls(&opt, "main", "search") && calls(&opt, "main", "quick"), "{opt}");
    }

    #[test]
    fn whole_program_loop_wrapper_chain_stays_hot_while_nonhot_stays_compact() {
        let o = crate::options();
        if !o.few_sites_limit || o.inline_threshold.is_some() {
            return;
        }
        // `work` costs ~160 (above `O3_FEW_NONHOT_THRESHOLD = 110`, below
        // `O3_FEW_THRESHOLD = 400`). A 6-hop chain of small wrappers called
        // from a loop must propagate `loop_called` all the way to `w5`,
        // inlining `work`, whereas a non-hot few-site caller keeps it a call.
        let body = chain("v", "x", "y", 78);
        let src = format!(
            r#"func @work(i64, i64) -> i64 local {{
block0(x: i64, y: i64):
{body}  return v78
}}
func @w5(i64, i64) -> i64 local {{
block0(x: i64, y: i64):
  r = call @work(x, y)
  return r
}}
func @w4(i64, i64) -> i64 local {{
block0(x: i64, y: i64):
  r = call @w5(x, y)
  return r
}}
func @w3(i64, i64) -> i64 local {{
block0(x: i64, y: i64):
  r = call @w4(x, y)
  return r
}}
func @w2(i64, i64) -> i64 local {{
block0(x: i64, y: i64):
  r = call @w3(x, y)
  return r
}}
func @w1(i64, i64) -> i64 local {{
block0(x: i64, y: i64):
  r = call @w2(x, y)
  return r
}}
func @driver(i64, i64) -> i64 export {{
block0(x: i64, n: i64):
  one = iconst.i64 1
  jump block1(x, n)
block1(acc: i64, i: i64):
  r = call @w1(acc, i)
  next = isub i, one
  brif next, block1(r, next), block2
block2:
  return r
}}
func @cold_caller(i64, i64) -> i64 export {{
block0(x: i64, y: i64):
  a = iadd x, y
  b = imul a, x
  c = bxor b, y
  d = iadd c, a
  e = isub d, b
  r = call @work(e, y)
  return r
}}
"#
        );
        let orig = parse_module(&src).unwrap();
        let mut opt = orig.clone();
        opt.decls.whole_program = true;
        optimize_module_staged(&mut opt, OptLevel::O3, Some(&mut |_: &Module| {}), true, InlinePolicy::Default);
        verify_module(&opt).unwrap();
        assert!(!calls(&opt, "driver", "work"), "{opt}");
        assert!(calls(&opt, "cold_caller", "work"), "{opt}");
        check_run(&orig, &opt, "driver", &[5, 3]);
        check_run(&orig, &opt, "cold_caller", &[5, 3]);
    }

    /// A VarInt-style reader: a four-trip loop whose error path calls `@fail` and merges back.
    fn varint_helper() -> String {
        let mut slow = String::new();
        let mut prev = "b".to_string();
        for k in 0..8 {
            writeln!(slow, "  s{k} = imul {prev}, i\n  t{k} = iadd s{k}, b").unwrap();
            prev = format!("t{k}");
        }
        let entry = chain("w", "p", "p", 26);
        format!(r#"
decl @fail(i64, i64, i64, i64) -> i64 import
func @varint(i64) -> i64 local {{
block0(p: i64):
{entry}  z = iconst.i64 0
  jump block1(z, w26)
block1(i: i64, acc: i64):
  n = iconst.i64 4
  c = icmp ult i, n
  brif c, block2, block5
block2:
  k3 = iconst.i64 3
  off = ishl i, k3
  a = iadd p, off
  b = load.i64 a
  bz = icmp eq b, z
  brif bz, block3, block4(b)
block3:
{slow}  e = call @fail(i, b, {prev}, acc)
  jump block4(e)
block4(x: i64):
  k7 = iconst.i64 7
  sh = imul i, k7
  y = ishl x, sh
  acc2 = bor acc, y
  hi = iconst.i64 128
  t = band x, hi
  one = iconst.i64 1
  i2 = iadd i, one
  brif t, block1(i2, acc2), block6(acc2)
block5:
  jump block6(acc)
block6(r: i64):
  return r
}}
"#)
    }

    /// The helper's rolled body fits `O3_THRESHOLD`; charged with its unrolled copies it does not (forge#195).
    #[test]
    fn copies_cost_charges_the_unrolled_loop_of_a_shared_helper() {
        let m = parse_module(&varint_helper()).unwrap();
        verify_module(&m).unwrap();
        let f = m.body(m.decls.func_by_name("varint").unwrap()).unwrap();
        let lim = crate::unroll::limits(OptLevel::O3);
        let unrolled = crate::unroll::copies_cost(f, &m.decls, OptLevel::O3, &lim, inst_cost);
        let rolled = inline_cost(f);
        let charged = callee_cost(f, &m.decls, 0, &unrolled);
        assert_eq!(unrolled.len(), 1, "{unrolled:?}");
        assert!(rolled <= O3_THRESHOLD && charged > O3_THRESHOLD, "rolled {rolled}, charged {charged}");
        // `FORGE_UNROLL=budget=0` and `max_trips` below the trip count unroll nothing, so nothing is charged.
        for lim in [crate::unroll::Limits { budget: 0, ..lim }, crate::unroll::Limits { max_trips: 3, ..lim }] {
            assert!(crate::unroll::copies_cost(f, &m.decls, OptLevel::O3, &lim, inst_cost).is_empty());
        }
    }

    /// 12 single-site readers of two VarInts each move into a dispatcher; the helper stays one unrolled body.
    #[test]
    fn a_dispatcher_does_not_take_an_unrolled_copy_of_a_shared_loop_per_site() {
        if crate::options().inline_threshold.is_some() {
            return;
        }
        let arms = 12;
        let mut src = varint_helper();
        let mut cases = String::new();
        let mut blocks = String::new();
        for k in 0..arms {
            src += &format!(
                "func @read{k}(i64) -> i64 local {{\nblock0(p0: i64):\n  o = iconst.i64 {}\n  p = iadd p0, o\n  a = call @varint(p)\n  k8 = iconst.i64 8\n  q = iadd p, k8\n  b = call @varint(q)\n  r = bxor a, b\n  m = iconst.i64 {}\n  rm = imul r, m\n  return rm\n}}\n",
                8 * (k % 3),
                2 * k + 1
            );
            write!(cases, "{}{k}: block{}", if k == 0 { "" } else { ", " }, k + 2).unwrap();
            writeln!(blocks, "block{}:\n  r{k} = call @read{k}(sa)\n  jump block1(r{k})", k + 2).unwrap();
        }
        let stores: String = (0..8).map(|k| format!("  store v, sa+{}\n", 8 * k)).collect();
        src += &format!(
            "func @decode(i64, i64) -> i64 export {{\n  ss0 = slot 64 align 8\nblock0(id: i64, seed: i64):\n  sa = stack_addr ss0\n  m = iconst.i64 1\n  v = bor seed, m\n{stores}  z = iconst.i64 0\n  switch id, block1(z) [{cases}]\nblock1(r: i64):\n  return r\n{blocks}}}\n"
        );
        let orig = parse_module(&src).unwrap();
        verify_module(&orig).unwrap();
        let mut full = orig.clone();
        crate::optimize_module(&mut full, OptLevel::O3);
        verify_module(&full).unwrap();
        let t = forge_ir::print::function_to_string(full.body(full.decls.func_by_name("decode").unwrap()).unwrap(), Some(&full.decls));
        assert!(t.contains("call @varint") && !t.contains("call @fail"), "{t}");
        let v = forge_ir::print::function_to_string(full.body(full.decls.func_by_name("varint").unwrap()).unwrap(), Some(&full.decls));
        assert_eq!(v.matches("call @fail").count(), 4, "{v}");
        for id in [0, 5, 11, 12] {
            for seed in [0x80, 0x8181, 0x7e] {
                check_run(&orig, &full, "decode", &[id, seed]);
            }
        }
    }

    /// A 3x3 nest of constant-trip loops: the first unroll round copies the
    /// inner loop, the folds then make the outer one countable.
    fn nested_loop_helper() -> String {
        String::from(
            r#"
func @nest(i64) -> i64 local {
block0(p: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  jump block1(z, p)
block1(i: i64, acc: i64):
  n = iconst.i64 3
  c = icmp ult i, n
  brif c, block2, block7
block2:
  jump block3(z, i, acc)
block3(j: i64, i0: i64, acc0: i64):
  n2 = iconst.i64 3
  c2 = icmp ult j, n2
  brif c2, block4, block5
block4:
  t = imul acc0, j
  u = iadd t, i0
  v = bxor u, j
  w = iadd v, acc0
  j2 = iadd j, one
  jump block3(j2, i0, w)
block5:
  i2 = iadd i0, one
  jump block1(i2, acc0)
block7:
  return acc
}
"#,
        )
    }

    /// The charge covers the copies of every unroll round, not only the first:
    /// `run` replays up to four, and a nest is copied level by level.
    #[test]
    fn copies_cost_charges_every_unroll_round_of_a_nest() {
        let m = parse_module(&nested_loop_helper()).unwrap();
        verify_module(&m).unwrap();
        let f = m.body(m.decls.func_by_name("nest").unwrap()).unwrap();
        let lim = crate::unroll::limits(OptLevel::O3);
        let unrolled = crate::unroll::copies_cost(f, &m.decls, OptLevel::O3, &lim, inst_cost);
        // One entry per copied loop: the inner one and, a round later, the outer one.
        assert_eq!(unrolled.len(), 2, "{unrolled:?}");
        let charged = unrolled_cost(&unrolled, |_| true);
        let mut work = f.clone();
        let before = work.num_live_insts();
        crate::unroll::run(&mut work, &PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None });
        let actual = work.num_live_insts() - before;
        assert!(charged >= actual, "charged {charged}, unroll added {actual}");
    }

    /// Outer bound 16; each inner loop starts at the outer induction value
    /// and shares its bound, so only the outer loop is countable initially.
    fn outer_first_nested_loop_helper() -> String {
        String::from(
            r#"
decl @side(i64) import nounwind
func @outer_first(i64) -> i64 local {
block0(p: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  sixteen = iconst.i64 16
  jump block1(z, p)
block1(i: i64, acc: i64):
  c = icmp ult i, sixteen
  brif c, block2, block7
block2:
  jump block3(i, acc)
block3(j: i64, acc0: i64):
  c2 = icmp ult j, sixteen
  brif c2, block4, block5
block4:
  call @side(j)
  t = imul acc0, j
  u = iadd t, i
  v = bxor u, j
  w = iadd v, acc0
  x = imul w, j
  j2 = iadd j, one
  jump block3(j2, x)
block5:
  i2 = iadd i, one
  jump block1(i2, acc0)
block7:
  return acc
}
"#,
        )
    }

    /// The charge keeps the provenance of cloned loop headers: the outer
    /// loop unrolls first, then every copy's inner loop becomes countable.
    #[test]
    fn copies_cost_charges_inner_loops_exposed_by_an_outer_unroll() {
        let m = parse_module(&outer_first_nested_loop_helper()).unwrap();
        verify_module(&m).unwrap();
        let fid = m.decls.func_by_name("outer_first").unwrap();
        let f = m.body(fid).unwrap();
        let lim = crate::unroll::limits(OptLevel::O3);
        let ana = crate::util::analyses_loops(f);
        let outer = ana.li().loops.iter().max_by_key(|l| l.blocks.len()).unwrap().header;
        let inner = ana.li().loops.iter().min_by_key(|l| l.blocks.len()).unwrap().header;
        let unrolled = crate::unroll::copies_cost(f, &m.decls, OptLevel::O3, &lim, inst_cost);
        // Later-round inner copies charge the original inner header, not a
        // fresh block discarded by an original-block-count filter.
        assert_eq!(unrolled.len(), 2, "{unrolled:?}");
        for header in [outer, inner] {
            assert!(unrolled.iter().any(|&(h, c)| h == header && c > 0), "missing {header}: {unrolled:?}");
        }
        let charged = unrolled_cost(&unrolled, |_| true);
        let mut work = f.clone();
        let before = work.num_live_insts();
        crate::unroll::run(&mut work, &PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None });
        let actual = work.num_live_insts() - before;
        assert!(charged >= actual, "charged {charged} ({unrolled:?}), unroll added {actual}");
        forge_ir::verify::verify_function(&work, Some(&m.decls)).unwrap();
        let mut optimized = m.clone();
        optimized.bodies[fid.index()] = Some(Box::new(work));
        verify_module(&optimized).unwrap();
        for seed in [0, 1, 7, 19] {
            check_run(&m, &optimized, "outer_first", &[seed]);
        }
    }

    /// A shared helper with a short call-free loop (`dot4`) is still inlined at every site and unrolled there.
    #[test]
    fn a_shared_numeric_loop_is_still_inlined_and_unrolled() {
        if crate::options().inline_threshold.is_some() {
            return;
        }
        let mut src = String::from(
            "func @dot4(i64, i64) -> i64 local {\nblock0(a: i64, b: i64):\n  z = iconst.i64 0\n  jump block1(z, z)\nblock1(i: i64, acc: i64):\n  n = iconst.i64 4\n  c = icmp ult i, n\n  brif c, block2, block3\nblock2:\n  k3 = iconst.i64 3\n  off = ishl i, k3\n  pa = iadd a, off\n  pb = iadd b, off\n  x = load.i64 pa\n  y = load.i64 pb\n  xy = imul x, y\n  acc2 = iadd acc, xy\n  one = iconst.i64 1\n  i2 = iadd i, one\n  jump block1(i2, acc2)\nblock3:\n  return acc\n}\n",
        );
        let sites = 6;
        let mut body = String::new();
        let mut prev = "seed".to_string();
        for k in 0..sites {
            writeln!(body, "  d{k} = call @dot4(sa, sb)\n  e{k} = iadd {prev}, d{k}\n  store e{k}, sa+{}", 8 * (k % 4)).unwrap();
            prev = format!("e{k}");
        }
        src += &format!(
            "func @user(i64) -> i64 export {{\n  ss0 = slot 32 align 8\n  ss1 = slot 32 align 8\nblock0(seed: i64):\n  sa = stack_addr ss0\n  sb = stack_addr ss1\n  store seed, sa\n  store seed, sa+8\n  store seed, sa+16\n  store seed, sa+24\n  store seed, sb\n  store seed, sb+8\n  store seed, sb+16\n  store seed, sb+24\n{body}  return {prev}\n}}\n"
        );
        let orig = parse_module(&src).unwrap();
        verify_module(&orig).unwrap();
        let mut full = orig.clone();
        crate::optimize_module(&mut full, OptLevel::O3);
        verify_module(&full).unwrap();
        assert!(!calls(&full, "user", "dot4"), "{full}");
        let t = forge_ir::print::function_to_string(full.body(full.decls.func_by_name("user").unwrap()).unwrap(), Some(&full.decls));
        assert!(!t.contains("brif"), "{t}");
        for seed in [0, 3, 0x1234] {
            check_run(&orig, &full, "user", &[seed]);
        }
    }

    #[test]
    fn o1_inlines_always_and_acyclic_hint_leaves_while_keeping_heavy_helpers_out_of_line() {
        let leaf_hint_body = chain("v", "x", "y", 32); // hot_cost ~65, total ~95 with cold panic blocks
        let cold_body = chain("c", "x", "y", 16);
        let single_call_hint = chain("s", "x", "y", 28);
        let small_leaf = chain("q", "x", "y", 10); // cost ~21 <= O1_LEAF_THRESHOLD
        let loop_leaf = chain("q", "acc", "i", 30); // cost ~64 > O1_HINT_THRESHOLD (55), <= O1_HINT_LEAF_THRESHOLD (95)
        let heavy_plain = chain("h", "x", "y", 40); // cost ~81 > O1_THRESHOLD
        let slow_branch = chain("w", "x", "mode", 60);
        let src = format!(
            r#"decl @sink(i64) import nounwind
decl @panic_cold(i64) import cold noreturn
func @always_fn(i64, i64) -> i64 local alwaysinline {{
block0(x: i64, y: i64):
{heavy_plain}  return h40
}}
func @hint_leaf_cold(i64, i64) -> i64 local inlinehint {{
block0(x: i64, y: i64):
  z = iconst.i64 0
  ok = icmp ne y, z
  brif ok, block1, block2
block1:
{leaf_hint_body}  return v32
block2: cold
{cold_body}  call @panic_cold(c16)
  trap 1
}}
func @hint_one_call(i64, i64) -> i64 local inlinehint {{
block0(x: i64, y: i64):
{single_call_hint}  call @sink(s28)
  return s28
}}
func @small_plain_leaf(i64, i64) -> i64 local {{
block0(x: i64, y: i64):
{small_leaf}  return q10
}}
func @pruned_hint(i64, i64) -> i64 local inlinehint {{
block0(x: i64, mode: i64):
  brif mode, block1, block2
block1:
  r = iadd x, mode
  return r
block2:
{slow_branch}  call @sink(w60)
  return w60
}}
func @heavy_plain(i64, i64) -> i64 local {{
block0(x: i64, y: i64):
{heavy_plain}  call @sink(h40)
  return h40
}}
func @hint_loop(i64, i64) -> i64 local inlinehint {{
block0(x: i64, n: i64):
  one = iconst.i64 1
  jump block1(x, n)
block1(acc: i64, i: i64):
{loop_leaf}  a2 = iadd acc, q30
  i2 = isub i, one
  brif i2, block1(a2, i2), block2
block2:
  return a2
}}
func @caller(i64, i64) -> i64 export {{
block0(x: i64, y: i64):
  a = call @always_fn(x, y)
  b = call @hint_leaf_cold(a, y)
  c = call @hint_one_call(b, y)
  d = call @small_plain_leaf(c, y)
  one = iconst.i64 1
  e = call @pruned_hint(d, one)
  f = call @heavy_plain(e, y)
  g = call @hint_loop(f, y)
  return g
}}
func @other(i64, i64) -> i64 export {{
block0(x: i64, y: i64):
  a = call @hint_leaf_cold(x, y)
  b = call @hint_one_call(a, y)
  c = call @small_plain_leaf(b, y)
  d = call @pruned_hint(c, y)
  e = call @heavy_plain(d, y)
  f = call @hint_loop(e, y)
  return f
}}
"#
        );
        let orig = parse_module(&src).unwrap();
        verify_module(&orig).unwrap();
        let mut opt = orig.clone();
        crate::optimize_module(&mut opt, OptLevel::O1);
        verify_module(&opt).unwrap();
        for inlined in ["always_fn", "hint_leaf_cold", "hint_one_call", "small_plain_leaf", "pruned_hint"] {
            assert!(!calls(&opt, "caller", inlined), "expected @{inlined} inlined at O1:\n{opt}");
        }
        for kept in ["heavy_plain", "hint_loop"] {
            assert!(calls(&opt, "caller", kept), "expected @{kept} kept out of line at O1:\n{opt}");
        }
        check_run(&orig, &opt, "caller", &[11, 3]);
    }

    #[test]
    fn nested_local_updates_require_a_stack_argument_and_a_small_acyclic_copy() {
        for n in [42, 64] {
            let body = chain("v", "old", "x", n);
            let inner = r#"
func @nested(i64, i64) -> i64 export {
  ss0 = slot 8 align 8
block0(x: i64, n: i64):
  p = stack_addr ss0
  store notrap x, p
  one = iconst.i64 1
  jump block1(n)
block1(i: i64):
  jump block2(n)
block2(j: i64):
  r = call @update(p, j)
  next = isub j, one
  brif next, block2(next), block3
block3:
  more = isub i, one
  brif more, block1(more), block4
block4:
  return r
}
"#;
            let external = inner.replace("@nested", "@external")
                .replace("  ss0 = slot 8 align 8\n", "").replace("block0(x:", "block0(p:")
                .replace("  p = stack_addr ss0\n  store notrap x, p\n", "");
            let single = inner.replace("@nested", "@single").replace("brif more, block1(more), block4", "jump block4");
            let src = format!(r#"
func @update(i64, i64) -> i64 local {{
block0(p: i64, x: i64):
  old = load.i64 p
{body}  store v{n}, p
  return v{n}
}}
{inner}{external}{single}"#);
            let mut orig = parse_module(&src).unwrap();
            orig.decls.x86_64 = true;
            verify_module(&orig).unwrap();
            let mut opt = orig.clone();
            optimize_module_staged(&mut opt, OptLevel::O2, None, true, InlinePolicy::Default);
            verify_module(&opt).unwrap();
            assert_eq!(calls(&opt, "nested", "update"), n == 64, "{opt}");
            for name in ["single", "external"] {
                assert!(calls(&opt, name, "update"), "{name}: {opt}");
            }
            for name in ["nested", "single"] {
                for args in [[0, 1], [1, 3], [u64::MAX, 4]] {
                    check_run(&orig, &opt, name, &args);
                }
            }
        }
    }

    #[test]
    fn o1_inlines_small_stack_hint_helper_only_inside_loops() {
        // Cost ~80: above O1_HINT_THRESHOLD (55) and its loop bonus (68),
        // within O1_HINT_LOOP_THRESHOLD (95), with a live 64-byte stack slot.
        let loop_body = chain("q", "acc", "i", 32);
        let src = format!(
            r#"func @hint_loop_helper(i64, i64) -> i64 local inlinehint {{
  ss0 = slot 64 align 8
block0(x: i64, n: i64):
  p0 = stack_addr ss0
  k56 = iconst.i64 56
  one = iconst.i64 1
  off0 = band x, k56
  ptr0 = iadd p0, off0
  store notrap x, ptr0
  jump block1(x, n)
block1(acc: i64, i: i64):
{loop_body}  off = band i, k56
  qp = iadd p0, off
  store notrap q32, qp
  ld = load.i64 notrap qp
  a2 = iadd acc, ld
  i2 = isub i, one
  brif i2, block1(a2, i2), block2
block2:
  return a2
}}
func @loop_caller(i64, i64) -> i64 export {{
block0(x: i64, n: i64):
  one = iconst.i64 1
  jump block1(x, n)
block1(acc: i64, i: i64):
  r = call @hint_loop_helper(acc, i)
  i2 = isub i, one
  brif i2, block1(r, i2), block2
block2:
  return r
}}
func @nonloop_caller(i64, i64) -> i64 export {{
block0(x: i64, n: i64):
  r = call @hint_loop_helper(x, n)
  return r
}}
func @nonloop_other(i64, i64) -> i64 export {{
block0(x: i64, n: i64):
  r = call @hint_loop_helper(x, n)
  return r
}}
"#
        );
        let orig = parse_module(&src).unwrap();
        verify_module(&orig).unwrap();
        let mut opt = orig.clone();
        crate::optimize_module(&mut opt, OptLevel::O1);
        verify_module(&opt).unwrap();
        let helper_id = opt.decls.func_by_name("hint_loop_helper").unwrap();
        let helper_body = opt.body(helper_id).unwrap();
        let helper_cost = callee_cost(helper_body, &opt.decls, 0, &[]);
        assert!(
            helper_cost > O1_HINT_THRESHOLD + O1_HINT_THRESHOLD / 4 && helper_cost <= O1_HINT_LOOP_THRESHOLD,
            "expected helper cost in (68, 95], got {helper_cost}"
        );
        assert!(
            !calls(&opt, "loop_caller", "hint_loop_helper"),
            "expected small-stack #[inline] helper inlined inside loop at O1:\n{opt}"
        );
        assert!(
            calls(&opt, "nonloop_caller", "hint_loop_helper"),
            "expected same #[inline] helper kept out of line outside loops at O1:\n{opt}"
        );
        assert!(
            calls(&opt, "nonloop_other", "hint_loop_helper"),
            "expected same #[inline] helper kept out of line outside loops at O1:\n{opt}"
        );
        check_run(&orig, &opt, "loop_caller", &[11, 3]);
        check_run(&orig, &opt, "nonloop_caller", &[11, 3]);
    }

    #[test]
    fn o1_keeps_large_stack_hint_helper_out_of_line_in_loops() {
        // Same ~80-op hinted loop helper, but with a live 64 KiB stack slot
        // (> O1_HINT_LEAF_MAX_SLOTS): must not get the raised loop budget.
        let loop_body = chain("q", "acc", "i", 32);
        let src = format!(
            r#"func @big_stack_hint(i64, i64) -> i64 local inlinehint {{
  ss0 = slot 65536 align 16
block0(x: i64, n: i64):
  p0 = stack_addr ss0
  mask = iconst.i64 65528
  one = iconst.i64 1
  off0 = band x, mask
  ptr0 = iadd p0, off0
  store notrap x, ptr0
  jump block1(x, n)
block1(acc: i64, i: i64):
{loop_body}  off = band i, mask
  qp = iadd p0, off
  store notrap q32, qp
  ld = load.i64 notrap qp
  a2 = iadd acc, ld
  i2 = isub i, one
  brif i2, block1(a2, i2), block2
block2:
  return a2
}}
func @loop_caller(i64, i64) -> i64 export {{
block0(x: i64, n: i64):
  one = iconst.i64 1
  jump block1(x, n)
block1(acc: i64, i: i64):
  r = call @big_stack_hint(acc, i)
  i2 = isub i, one
  brif i2, block1(r, i2), block2
block2:
  return r
}}
func @other_loop_caller(i64, i64) -> i64 export {{
block0(x: i64, n: i64):
  one = iconst.i64 1
  jump block1(x, n)
block1(acc: i64, i: i64):
  r = call @big_stack_hint(acc, i)
  i2 = isub i, one
  brif i2, block1(r, i2), block2
block2:
  return r
}}
"#
        );
        let orig = parse_module(&src).unwrap();
        verify_module(&orig).unwrap();
        let mut opt = orig.clone();
        crate::optimize_module(&mut opt, OptLevel::O1);
        verify_module(&opt).unwrap();
        let helper_id = opt.decls.func_by_name("big_stack_hint").unwrap();
        let helper_body = opt.body(helper_id).unwrap();
        assert!(
            helper_body.slots.iter().any(|s| s.size == 65536)
                && helper_body.layout_insts().any(|(_, i)| matches!(helper_body.inst(i), InstData::StackAddr { .. })),
            "big_stack_hint must retain its 64 KiB stack slot so slot_bytes > O1_HINT_LEAF_MAX_SLOTS is exercised"
        );
        let helper_cost = callee_cost(helper_body, &opt.decls, 0, &[]);
        assert!(
            helper_cost > O1_HINT_THRESHOLD + O1_HINT_THRESHOLD / 4 && helper_cost <= O1_HINT_LOOP_THRESHOLD,
            "expected big_stack_hint cost in (68, 95], got {helper_cost}"
        );
        assert!(
            calls(&opt, "loop_caller", "big_stack_hint"),
            "expected large-stack #[inline] helper kept out of line in loop at O1:\n{opt}"
        );
        assert!(
            calls(&opt, "other_loop_caller", "big_stack_hint"),
            "expected large-stack #[inline] helper kept out of line in loop at O1:\n{opt}"
        );
        let caller_body = opt.body(opt.decls.func_by_name("loop_caller").unwrap()).unwrap();
        let caller_slot_bytes: u32 = caller_body.slots.iter().fold(0u32, |acc, s| acc.saturating_add(s.size));
        assert_eq!(caller_slot_bytes, 0, "loop_caller stack frame must not inherit 64 KiB slot");
        check_run(&orig, &opt, "loop_caller", &[11, 3]);
    }

    #[test]
    fn rare_switch_arm_in_loop_keeps_heavy_helpers_out_of_line_while_inlining_hot_leaves() {
        if crate::options().inline_threshold.is_some() {
            return;
        }
        let loop_body = chain("v", "acc", "y", 28);
        let leaf_body = chain("l", "x", "y", 30); // cost ~61 <= RARE_LOOP_LEAF_THRESHOLD
        let hint_body = chain("h", "x", "y", 28); // cost ~60 <= RARE_LOOP_HINT_THRESHOLD
        let mut cases = Vec::new();
        let mut arms = String::new();
        for k in 5..=9 {
            cases.push(format!("{k}: block{}", k + 2));
            writeln!(arms, "block{}:\n  c{k} = iconst.i64 {k}\n  r{k} = iadd acc, c{k}\n  jump block12(r{k})", k + 2).unwrap();
        }
        let src = format!(
            r#"decl @sink(i64) import nounwind
func @single_loop_helper(i64, i64) -> i64 local {{
  ss0 = slot 64 align 8
block0(x: i64, y: i64):
  p = stack_addr ss0
  store x, p
  one = iconst.i64 1
  jump block1(x, y)
block1(acc: i64, i: i64):
{loop_body}  call @sink(v28)
  ld = load.i64 p
  a2 = iadd v28, ld
  i2 = isub i, one
  brif i2, block1(a2, i2), block2
block2:
  return a2
}}
func @shared_loop_hint(i64, i64) -> i64 local inlinehint {{
block0(x: i64, y: i64):
  one = iconst.i64 1
  jump block1(x, y)
block1(acc: i64, i: i64):
{loop_body}  call @sink(v28)
  i2 = isub i, one
  brif i2, block1(v28, i2), block2
block2:
  return v28
}}
func @hot_leaf(i64, i64) -> i64 local inlinehint {{
block0(x: i64, y: i64):
{leaf_body}  return l30
}}
func @hot_push(i64, i64) -> i64 local inlinehint {{
block0(x: i64, y: i64):
{hint_body}  call @sink(h28)
  return h28
}}
func @always_arm(i64, i64) -> i64 local alwaysinline {{
block0(x: i64, y: i64):
  one = iconst.i64 1
  jump block1(x, y)
block1(acc: i64, i: i64):
{loop_body}  i2 = isub i, one
  brif i2, block1(v28, i2), block2
block2:
  return v28
}}
func @dispatch_loop(i64, i64) -> i64 export {{
block0(x: i64, n: i64):
  one = iconst.i64 1
  jump block1(x, n)
block1(acc: i64, i: i64):
  switch i, block13 [0: block2, 1: block3, 2: block4, 3: block5, 4: block6, {}]
block2:
  r0 = call @single_loop_helper(acc, one)
  jump block12(r0)
block3:
  r1 = call @shared_loop_hint(acc, one)
  jump block12(r1)
block4:
  r2 = call @hot_leaf(acc, i)
  jump block12(r2)
block5:
  r3 = call @hot_push(acc, i)
  jump block12(r3)
block6:
  r4 = call @always_arm(acc, one)
  jump block12(r4)
{arms}block13:
  rdef = iadd acc, one
  jump block12(rdef)
block12(next_acc: i64):
  i2 = isub i, one
  brif i2, block1(next_acc, i2), block14
block14:
  return next_acc
}}
func @other_caller(i64, i64) -> i64 export {{
block0(x: i64, y: i64):
  a = call @shared_loop_hint(x, y)
  b = call @hot_leaf(a, y)
  c = call @hot_push(b, y)
  return c
}}
"#,
            cases.join(", ")
        );
        let (orig, opt) = optimize_early(&src);
        assert!(calls(&opt, "dispatch_loop", "single_loop_helper"), "single-site looping helper in rare loop switch arm must stay out of line:\n{opt}");
        assert!(calls(&opt, "dispatch_loop", "shared_loop_hint"), "looping #[inline] helper in rare loop switch arm must stay out of line:\n{opt}");
        assert!(!calls(&opt, "dispatch_loop", "hot_leaf"), "acyclic leaf in rare loop switch arm should inline:\n{opt}");
        assert!(!calls(&opt, "dispatch_loop", "hot_push"), "acyclic zero-slot 1-call #[inline] helper should inline:\n{opt}");
        assert!(!calls(&opt, "dispatch_loop", "always_arm"), "alwaysinline helper must always inline:\n{opt}");
        check_run(&orig, &opt, "dispatch_loop", &[7, 6]);
    }

    #[test]
    fn nested_iterator_loops_are_not_misclassified_as_rare_switch_arms() {
        if crate::options().inline_threshold.is_some() {
            return;
        }
        let body = chain("v", "acc", "y", 28);
        // Three nested loops whose exit tests are 2-way switches (`0: exit, 1: stay`),
        // mirroring Rust `for` loops over `Option`. Static frequency ignoring exits
        // stays 100%, so the inner `#[inline]` looping helper must still inline.
        let src = format!(
            r#"decl @sink(i64) import nounwind
func @iter_step(i64, i64) -> i64 local inlinehint {{
block0(x: i64, y: i64):
  one = iconst.i64 1
  jump block1(x, y)
block1(acc: i64, i: i64):
{body}  call @sink(v28)
  i2 = isub i, one
  brif i2, block1(v28, i2), block2
block2:
  return v28
}}
func @nested(i64, i64) -> i64 export {{
block0(x: i64, n: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  jump block1(x, n)
block1(a1: i64, i1: i64):
  c1 = icmp ne i1, z
  t1 = uext.i64 c1
  switch t1, block8 [0: block7(a1), 1: block2]
block2:
  jump block3(a1, n)
block3(a2: i64, i2: i64):
  c2 = icmp ne i2, z
  t2 = uext.i64 c2
  switch t2, block8 [0: block6(a2), 1: block4]
block4:
  jump block5(a2, n)
block5(a3: i64, i3: i64):
  c3 = icmp ne i3, z
  t3 = uext.i64 c3
  switch t3, block8 [0: block9(a3), 1: block10]
block10:
  r = call @iter_step(a3, one)
  j3 = isub i3, one
  jump block5(r, j3)
block9(out3: i64):
  j2 = isub i2, one
  jump block3(out3, j2)
block6(out2: i64):
  j1 = isub i1, one
  jump block1(out2, j1)
block7(out1: i64):
  return out1
block8: cold
  trap 1
}}
func @other(i64, i64) -> i64 export {{
block0(x: i64, y: i64):
  r = call @iter_step(x, y)
  return r
}}
"#
        );
        let (orig, opt) = optimize_early(&src);
        assert!(!calls(&opt, "nested", "iter_step"), "nested for-loop body must not be treated as rare:\n{opt}");
        check_run(&orig, &opt, "nested", &[5, 2]);
    }

    #[test]
    fn switch_default_gets_repeat_budget_before_explicit_rare_cases() {
        if crate::options().inline_threshold.is_some() {
            return;
        }
        let body = chain("v", "x", "y", 28); // cost ~60 > REPEAT_COST (45)
        let mut cases = Vec::new();
        let mut arms = String::new();
        for k in 0..8 {
            cases.push(format!("{k}: block{}", k + 2));
            if k < 3 {
                writeln!(arms, "block{}:\n  r{k} = call @push_item(acc, i)\n  jump block11(r{k})", k + 2).unwrap();
            } else {
                writeln!(arms, "block{}:\n  c{k} = iconst.i64 {k}\n  r{k} = iadd acc, c{k}\n  jump block11(r{k})", k + 2).unwrap();
            }
        }
        let src = format!(
            r#"decl @sink(i64) import nounwind
func @push_item(i64, i64) -> i64 local inlinehint {{
block0(x: i64, y: i64):
{body}  call @sink(v28)
  return v28
}}
func @scan(i64, i64) -> i64 export {{
block0(x: i64, n: i64):
  one = iconst.i64 1
  jump block1(x, n)
block1(acc: i64, i: i64):
  switch i, block10 [{}]
{arms}block10:
  rdef = call @push_item(acc, i)
  jump block11(rdef)
block11(next_acc: i64):
  i2 = isub i, one
  brif i2, block1(next_acc, i2), block12
block12:
  return next_acc
}}
func @other(i64, i64) -> i64 export {{
block0(x: i64, y: i64):
  r = call @push_item(x, y)
  return r
}}
"#,
            cases.join(", ")
        );
        let (orig, opt) = optimize_early(&src);
        let f = opt.body(opt.decls.func_by_name("scan").unwrap()).unwrap();
        let push_id = opt.decls.func_by_name("push_item").unwrap();
        // `REPEAT_MAX = 2` caps total copies out of 4 sites -> 2 calls remain,
        // and the switch's default target must NOT be one of the remaining calls.
        let remaining = f.layout_insts().filter(|&(_, i)| matches!(*f.inst(i), InstData::Call { callee, .. } if callee == push_id)).count();
        assert_eq!(remaining, 2, "{opt}");
        let sw_def = f.layout_insts().find_map(|(_, i)| match *f.inst(i) {
            InstData::Switch { table, .. } => Some(f.switches[table.index()].default.block),
            _ => None,
        }).unwrap();
        let def_calls_push = f.block_insts(sw_def).iter().any(|&i| matches!(*f.inst(i), InstData::Call { callee, .. } if callee == push_id));
        assert!(!def_calls_push, "switch default arm should get inline copy before explicit rare cases:\n{opt}");
        check_run(&orig, &opt, "scan", &[9, 5]);
    }

    /// A `switch` case key wider than the selector can never match: the
    /// selector is masked to its type and compared against the raw key (see
    /// [`SwitchData::cases`]). A constant selector must not follow such a
    /// case, nor make the blocks it guards look live.
    #[test]
    fn a_switch_case_wider_than_the_selector_is_not_a_constant_successor() {
        let m = parse_module(
            r#"
func @f() -> i32 local {
block0:
  x = iconst.i8 1
  switch x, block1 [257: block2, 1: block3]
block1:
  v0 = iconst.i32 10
  return v0
block2:
  v1 = iconst.i32 20
  return v1
block3:
  v2 = iconst.i32 30
  return v2
}
"#,
        )
        .unwrap();
        verify_module(&m).unwrap();
        let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
        let entry = f.entry_block().unwrap();
        let t = f.terminator(entry).unwrap();
        let InstData::Switch { table, .. } = *f.inst(t) else {
            panic!("expected a switch")
        };
        let sw = &f.switches[table.index()];
        let case = |k: u64| sw.cases.iter().find(|x| x.0 == k).unwrap().1.block;
        // `mask(i8, 257) == 1`, but 257 never matches an i8 selector.
        assert_eq!(const_succ(f, t), Some(case(1)));
        let mut live = vec![false; f.blocks.len()];
        mark_live(f, &[entry], &mut live);
        assert!(live[case(1).index()]);
        assert!(!live[case(257).index()]);
        assert!(!live[sw.default.block.index()]);
    }

    #[test]
    fn conditional_loop_branch_in_large_caller_keeps_huge_unhinted_helper_out_of_line() {
        if crate::options().inline_threshold.is_some() {
            return;
        }
        // Build a 16-block unhinted looping non-leaf helper (> LOOP_COND_LARGE_NONLEAF = 220).
        let mut huge = String::from("block0(x: i64, y: i64):\n  one = iconst.i64 1\n  jump block1(x, y)\n");
        for k in 1..16 {
            let arg = format!("a{k}");
            let step = chain(&format!("s{k}_"), &arg, "y", 7);
            let next = if k < 15 { format!("block{}", k + 1) } else { "block16".to_string() };
            let params = if k == 1 { "(a1: i64, i: i64)".to_string() } else { format!("({arg}: i64)") };
            if k == 1 {
                writeln!(huge, "block1{params}:\n{step}  call @sink(s1_7)\n  brif i, block2(s1_7), block17(s1_7)").unwrap();
            } else {
                writeln!(huge, "block{k}{params}:\n{step}  brif {arg}, {next}(s{k}_7), block17(s{k}_7)").unwrap();
            }
        }
        huge += "block16(a16: i64):\n  i2 = isub i, one\n  brif i2, block1(a16, i2), block17(a16)\nblock17(res: i64):\n  return res\n";
        let leaf_loop = chain("p", "acc", "y", 25);
        let caller_work = chain("w", "acc", "i", 85); // orig_size > LOOP_COND_CALLER (160)
        let src = format!(
            r#"decl @sink(i64) import nounwind
func @huge_parser(i64, i64) -> i64 local {{
{huge}}}
func @leaf_partition(i64, i64) -> i64 local {{
block0(x: i64, y: i64):
  one = iconst.i64 1
  jump block1(x, y)
block1(acc: i64, i: i64):
{leaf_loop}  i2 = isub i, one
  brif i2, block1(p25, i2), block2
block2:
  return p25
}}
func @driver(i64, i64) -> i64 export {{
block0(x: i64, n: i64):
  one = iconst.i64 1
  jump block1(x, n)
block1(acc: i64, i: i64):
{caller_work}  bit = band i, one
  brif bit, block2, block3
block2:
  r1 = call @huge_parser(w85, one)
  jump block4(r1)
block3:
  r2 = call @leaf_partition(w85, one)
  jump block4(r2)
block4(res: i64):
  i2 = isub i, one
  brif i2, block1(res, i2), block5
block5:
  return res
}}
"#
        );
        let (orig, opt) = optimize_early(&src);
        assert!(calls(&opt, "driver", "huge_parser"), "huge multi-block looping non-leaf helper in conditional loop branch should stay out of line:\n{opt}");
        assert!(!calls(&opt, "driver", "leaf_partition"), "leaf loop helper in 2-way loop branch should still inline:\n{opt}");
        check_run(&orig, &opt, "driver", &[13, 4]);
    }

    #[test]
    fn wide_match_join_and_post_inner_loop_blocks_stay_hot() {
        if crate::options().inline_threshold.is_some() {
            return;
        }
        // Helper with 2 non-cold calls and cost > 45 (would be rejected if the
        // calling block were misclassified as rare tier 2).
        let body = chain("v", "x", "y", 28);
        let mut cases = Vec::new();
        let mut arms = String::new();
        for k in 0..8 {
            cases.push(format!("{k}: block{}", k + 2));
            writeln!(arms, "block{}:\n  c{k} = iconst.i64 {k}\n  r{k} = iadd acc, c{k}\n  jump block11(r{k})", k + 2).unwrap();
        }
        let join_src = format!(
            r#"decl @sink(i64) import nounwind
func @join_helper(i64, i64) -> i64 local inlinehint {{
block0(x: i64, y: i64):
{body}  call @sink(v28)
  call @sink(y)
  return v28
}}
func @after_match(i64, i64) -> i64 export {{
block0(x: i64, n: i64):
  one = iconst.i64 1
  jump block1(x, n)
block1(acc: i64, i: i64):
  switch i, block10 [{}]
{arms}block10:
  rdef = iadd acc, i
  jump block11(rdef)
block11(joined: i64):
  r = call @join_helper(joined, i)
  i2 = isub i, one
  brif i2, block1(r, i2), block12
block12:
  return r
}}
"#,
            cases.join(", ")
        );
        let (orig_j, opt_j) = optimize_early(&join_src);
        assert!(
            !calls(&opt_j, "after_match", "join_helper"),
            "join block after wide switch in loop must accumulate incoming frequencies and stay hot:\n{opt_j}"
        );
        check_run(&orig_j, &opt_j, "after_match", &[7, 4]);

        // Code inside an outer loop after exiting an inner loop must inherit
        // the inner loop's entry frequency rather than dropping to frequency 0.
        let post_inner_src = format!(
            r#"decl @sink(i64) import nounwind
func @post_helper(i64, i64) -> i64 local inlinehint {{
block0(x: i64, y: i64):
{body}  call @sink(v28)
  call @sink(y)
  return v28
}}
func @outer_after_inner(i64, i64) -> i64 export {{
block0(x: i64, n: i64):
  one = iconst.i64 1
  jump block1(x, n)
block1(acc: i64, i: i64):
  switch i, block2 [0: block3]
block2:
  jump block4(acc, i)
block3:
  jump block4(acc, i)
block4(inner_acc: i64, j: i64):
  j2 = isub j, one
  ia = iadd inner_acc, j
  brif j2, block4(ia, j2), block5(ia)
block5(after: i64):
  r = call @post_helper(after, i)
  i2 = isub i, one
  brif i2, block1(r, i2), block6
block6:
  return r
}}
"#
        );
        let (orig_p, opt_p) = optimize_early(&post_inner_src);
        assert!(
            !calls(&opt_p, "outer_after_inner", "post_helper"),
            "outer-loop block after inner-loop exit must stay hot:\n{opt_p}"
        );
        check_run(&orig_p, &opt_p, "outer_after_inner", &[3, 3]);
    }

    #[test]
    fn wide_match_dispatcher_keeps_heavy_single_site_arms_out_of_line() {
        if crate::options().inline_threshold.is_some() {
            return;
        }
        // A 16-arm dispatcher (`rare_blocks` tier 3, <= 1/16) with non-trivial
        // size (`>= BIG_CALLER`): heavy `single_site` arm helpers (cost > O3_THRESHOLD,
        // looping, stack-heavy >= 64B, or non-leaf > O2_THRESHOLD) must stay out of
        // line so the dispatcher does not bloat and identical arm helpers remain
        // eligible for ICF (`merge_direct_duplicates`), while tiny/small leaf arms
        // still inline.
        let heavy_body = chain("v", "x", "y", 65); // cost ~131 > O3_THRESHOLD (110)
        let small_leaf = chain("s", "x", "y", 20); // cost ~41 <= O2_THRESHOLD
        let stack_body = chain("k", "x", "y", 28); // cost ~57 > RARE_SINGLE_HEAVY_THRESHOLD (45), 64B slot
        let mut src = String::from("decl @sink(i64) import nounwind\n");
        for k in 0..16 {
            if k == 15 {
                src += &format!(
                    "func @arm_{k}(i64, i64) -> i64 local {{\nblock0(x: i64, y: i64):\n{small_leaf}  return s20\n}}\n"
                );
            } else if k == 14 {
                src += &format!(
                    "func @arm_{k}(i64, i64) -> i64 local {{\n  ss0 = slot 64 align 8\nblock0(x: i64, y: i64):\n  p = stack_addr ss0\n  store x, p\n  call @sink(p)\n{stack_body}  ld = load.i64 p\n  r = iadd k28, ld\n  return r\n}}\n"
                );
            } else {
                // Pairs of arms share identical bodies to mirror prost field mergers
                // eligible for ICF once kept out of line.
                let salt = (k % 8) + 1;
                src += &format!(
                    "func @arm_{k}(i64, i64) -> i64 local {{\nblock0(x: i64, y: i64):\n  c = iconst.i64 {salt}\n  x0 = bxor x, c\n{}  call @sink(v65)\n  return v65\n}}\n",
                    heavy_body.replacen("x, y", "x0, y", 1)
                );
            }
        }
        let mut cases = Vec::new();
        let mut arms = String::new();
        let preamble = chain("p", "x", "y", 55); // pushes orig_size >= BIG_CALLER (150)
        for k in 0..16 {
            cases.push(format!("{k}: block{}", k + 1));
            writeln!(
                arms,
                "block{}:\n  r{k} = call @arm_{k}(p55, y)\n  return r{k}",
                k + 1
            )
            .unwrap();
        }
        src += &format!(
            "func @dispatch(i64, i64, i64) -> i64 export {{\nblock0(tag: i64, x: i64, y: i64):\n{preamble}  switch tag, block17 [{}]\n{arms}block17:\n  return p55\n}}\n",
            cases.join(", ")
        );
        let (orig, opt) = optimize_early(&src);
        for k in 0..15 {
            assert!(
                calls(&opt, "dispatch", &format!("arm_{k}")),
                "heavy single-site arm_{k} in >=16-arm dispatcher must stay out of line:\n{opt}"
            );
        }
        assert!(
            !calls(&opt, "dispatch", "arm_15"),
            "small leaf arm_15 in >=16-arm dispatcher should still inline:\n{opt}"
        );
        // Full O3 pipeline should fold identical out-of-line arm pairs via ICF.
        let mut full = orig.clone();
        crate::optimize_module(&mut full, OptLevel::O3);
        verify_module(&full).unwrap();
        let defined_arms = (0..14)
            .filter(|k| {
                full.decls
                    .func_by_name(&format!("arm_{k}"))
                    .and_then(|id| full.body(id))
                    .is_some()
            })
            .count();
        assert!(
            defined_arms <= 8,
            "expected ICF to merge identical out-of-line arm helpers, got {defined_arms} remaining:\n{full}"
        );
        for tag in [0, 7, 14, 15, 99] {
            check_run(&orig, &opt, "dispatch", &[tag, 11, 3]);
            check_run(&orig, &full, "dispatch", &[tag, 11, 3]);
        }
    }

    #[test]
    fn hot_non_rare_and_loop_single_site_callees_still_inline() {
        if crate::options().inline_threshold.is_some() {
            return;
        }
        let heavy_body = chain("v", "x", "y", 65); // cost ~131 > O3_THRESHOLD (110)
        let preamble = chain("p", "x", "y", 80); // caller size > BIG_CALLER (150)
        let preamble_loop = chain("p", "x", "n", 80);
        let mut cases8 = Vec::new();
        let mut arms8 = String::new();
        for k in 1..8 {
            cases8.push(format!("{k}: block{}", k + 1));
            writeln!(arms8, "block{}:\n  c{k} = iconst.i64 {k}\n  r{k} = iadd p80, c{k}\n  return r{k}", k + 1).unwrap();
        }
        let src = format!(
            r#"decl @sink(i64) import nounwind
func @hot_single(i64, i64) -> i64 local {{
block0(x: i64, y: i64):
{heavy_body}  call @sink(v65)
  return v65
}}
func @loop_single(i64, i64) -> i64 local {{
block0(x: i64, y: i64):
{heavy_body}  call @sink(v65)
  return v65
}}
func @arm8_single(i64, i64) -> i64 local {{
block0(x: i64, y: i64):
{heavy_body}  call @sink(v65)
  return v65
}}
func @hot_caller(i64, i64) -> i64 export {{
block0(x: i64, y: i64):
{preamble}  r = call @hot_single(p80, y)
  return r
}}
func @loop_caller(i64, i64) -> i64 export {{
block0(x: i64, n: i64):
{preamble_loop}  one = iconst.i64 1
  jump block1(p80, n)
block1(acc: i64, i: i64):
  r = call @loop_single(acc, one)
  i2 = isub i, one
  brif i2, block1(r, i2), block2
block2:
  return r
}}
func @match8_caller(i64, i64, i64) -> i64 export {{
block0(tag: i64, x: i64, y: i64):
{preamble}  switch tag, block9 [0: block1, {}]
block1:
  r0 = call @arm8_single(p80, y)
  return r0
{arms8}block9:
  return p80
}}
"#,
            cases8.join(", ")
        );
        let (orig, opt) = optimize_early(&src);
        assert!(!calls(&opt, "hot_caller", "hot_single"), "hot non-rare single_site callee must still inline:\n{opt}");
        assert!(!calls(&opt, "loop_caller", "loop_single"), "loop-body single_site callee must still inline:\n{opt}");
        assert!(!calls(&opt, "match8_caller", "arm8_single"), "8-arm match single_site callee (tier 2) must still inline:\n{opt}");
        check_run(&orig, &opt, "hot_caller", &[7, 3]);
        check_run(&orig, &opt, "loop_caller", &[7, 2]);
        check_run(&orig, &opt, "match8_caller", &[0, 7, 3]);
    }

    /// A callee whose only call is in an `#[inline(always)]` body is called
    /// once per copy of that body (see `spread_always_inline_sites`): one
    /// copied into three callers, directly or through another such body,
    /// does not give its callee the single-site limit, so the callee stays
    /// one out-of-line copy instead of three inlined ones (the soft AES
    /// rounds of the RustCrypto `aes` crate). Copied once, it still does.
    #[test]
    fn single_call_in_copied_always_inline_body_is_not_single_site() {
        if crate::options().inline_threshold.is_some() {
            return;
        }
        let heavy_body = chain("v", "x", "y", 250); // cost ~501: over O3_FEW_THRESHOLD (400), under the single-site 1000
        let mut src = String::from("decl @sink(i64) import nounwind\n");
        for name in ["heavy_a", "heavy_b", "heavy_c"] {
            writeln!(src, "func @{name}(i64, i64) -> i64 local {{\nblock0(x: i64, y: i64):\n{heavy_body}  call @sink(v250)\n  return v250\n}}").unwrap();
        }
        // `wrap_a`: copied into three callers. `wrap_b`: copied into
        // `outer_b`, itself copied into three callers. `wrap_c`: copied
        // into its one caller.
        for (wrap, callee) in [("wrap_a", "heavy_a"), ("wrap_b", "heavy_b"), ("wrap_c", "heavy_c")] {
            writeln!(src, "func @{wrap}(i64, i64) -> i64 local alwaysinline {{\nblock0(x: i64, y: i64):\n  r = call @{callee}(x, y)\n  return r\n}}").unwrap();
        }
        src.push_str("func @outer_b(i64, i64) -> i64 local alwaysinline {\nblock0(x: i64, y: i64):\n  r = call @wrap_b(x, y)\n  return r\n}\n");
        for (caller, wrap) in [("a1", "wrap_a"), ("a2", "wrap_a"), ("a3", "wrap_a"), ("b1", "outer_b"), ("b2", "outer_b"), ("b3", "outer_b"), ("c1", "wrap_c")] {
            writeln!(src, "func @{caller}(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n  r = call @{wrap}(x, y)\n  return r\n}}").unwrap();
        }
        let (orig, opt) = optimize_early(&src);
        for (caller, callee) in [("a1", "heavy_a"), ("a2", "heavy_a"), ("a3", "heavy_a"), ("b1", "heavy_b"), ("b2", "heavy_b"), ("b3", "heavy_b")] {
            assert!(calls(&opt, caller, callee), "{caller} must call the shared {callee}, not a copy of it:\n{opt}");
        }
        assert!(!calls(&opt, "c1", "heavy_c"), "a single-site callee of a wrapper copied once must still inline:\n{opt}");
        for name in ["a1", "a2", "a3", "b1", "b2", "b3", "c1"] {
            check_run(&orig, &opt, name, &[7, 3]);
        }
    }

    #[test]
    fn large_inline_hint_obeys_footprint_and_many_sites_while_small_hint_inlines() {
        if crate::options().inline_threshold.is_some() {
            return;
        }
        // Part 1: Footprint budget charges `#[inline]` helpers with `cost > O3_THRESHOLD`
        // (110) and `call_sites >= FOOTPRINT_SITES` (3) outside loops, while `<= 110`-inst
        // `#[inline]` helpers remain exempt.
        let large_hint = chain("v", "x", "y", 80); // cost ~161 > O3_THRESHOLD (110)
        let small_hint = chain("s", "x", "y", 50); // cost ~101 <= O3_THRESHOLD (110)
        let mut src = String::from("decl @sink(i64) import nounwind\n");
        let (mut big_calls, mut others_calls) = (String::new(), String::new());
        for k in 0..4 {
            let op = ["bxor", "iadd", "isub", "band"][k];
            src += &format!(
                "func @big_hint{k}(i64, i64) -> i64 local inlinehint {{\nblock0(x: i64, y: i64):\n{}  return v80\n}}\n",
                large_hint.replacen("bxor", op, 1)
            );
            let from = if k == 0 { "$q".into() } else { format!("r{}", k - 1) };
            writeln!(big_calls, "  r{k} = call @big_hint{k}({from}, x)").unwrap();
            writeln!(
                others_calls,
                "  o{k} = call @big_hint{k}(x, y)\n  p{k} = call @big_hint{k}(y, x)"
            )
            .unwrap();
        }
        src += &format!(
            "func @small_hint(i64, i64) -> i64 local inlinehint {{\nblock0(x: i64, y: i64):\n{small_hint}  return s50\n}}\n\
             func @others(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n{others_calls}  a = call @small_hint(x, y)\n  b = call @small_hint(a, x)\n  return b\n}}\n"
        );
        let tail = format!("{big_calls}  h = call @small_hint(r3, x)\n  return h\n");
        src += &recursive("big", 10, &tail);
        let (orig, opt) = optimize_early(&src);
        // Only the first large #[inline] helper fits in FOOTPRINT_MIN (256); the rest stay calls.
        let left = (0..4).filter(|k| calls(&opt, "big", &format!("big_hint{k}"))).count();
        assert_eq!(left, 3, "large #[inline] helpers must obey footprint budget:\n{opt}");
        assert!(!calls(&opt, "big", "big_hint0"), "{opt}");
        assert!(!calls(&opt, "big", "small_hint"), "<=110-inst #[inline] helper must stay exempt from footprint cap:\n{opt}");
        check_run(&orig, &opt, "big", &[3, 2]);

        // Part 2: `MANY_SITES` (>= 16 sites) outside loops caps non-leaf `#[inline]`
        // helpers at `MANY_SITES_NONLEAF_HINT_THRESHOLD` (120) and leaf helpers at
        // `MANY_SITES_THRESHOLD` (140), while keeping `<= 110`-inst helpers and loop sites inlined.
        let nonleaf_130 = chain("v", "x", "y", 63); // cost ~129 (> 120)
        let leaf_105 = chain("w", "x", "y", 51); // cost ~103 (<= 110)
        let mut many_src = format!(
            "decl @sink(i64) import nounwind\n\
             func @many_nonleaf_hint(i64, i64) -> i64 local inlinehint {{\nblock0(x: i64, y: i64):\n{nonleaf_130}  call @sink(v63)\n  return v63\n}}\n\
             func @many_small_hint(i64, i64) -> i64 local inlinehint {{\nblock0(x: i64, y: i64):\n{leaf_105}  return w51\n}}\n"
        );
        for k in 0..16 {
            many_src += &format!(
                "func @c{k}(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n  a = call @many_nonleaf_hint(x, y)\n  b = call @many_small_hint(a, y)\n  return b\n}}\n"
            );
        }
        many_src += "func @in_loop(i64, i64) -> i64 export {\nblock0(x: i64, n: i64):\n  one = iconst.i64 1\n  jump block1(x, n)\nblock1(acc: i64, i: i64):\n  a = call @many_nonleaf_hint(acc, one)\n  i2 = isub i, one\n  brif i2, block1(a, i2), block2\nblock2:\n  return a\n}\n";
        let (orig_m, opt_m) = optimize_early(&many_src);
        assert!(calls(&opt_m, "c0", "many_nonleaf_hint"), "non-leaf #[inline] helper above MANY_SITES_O3_NONLEAF_HINT_THRESHOLD at 16+ non-loop sites must stay a call:\n{opt_m}");
        assert!(!calls(&opt_m, "c0", "many_small_hint"), "<=110-inst #[inline] helper at 16+ sites must still inline:\n{opt_m}");
        assert!(!calls(&opt_m, "in_loop", "many_nonleaf_hint"), "loop site of many-site #[inline] helper must still inline:\n{opt_m}");
        check_run(&orig_m, &opt_m, "c0", &[5, 2]);
        check_run(&orig_m, &opt_m, "in_loop", &[5, 2]);
    }

    #[test]
    fn wide_match_rejoin_tail_and_sequential_matches_stay_hot() {
        let heavy = chain("v", "x", "y", 65); // cost ~133
        let pre16 = chain("p", "x", "y", 55);
        let mut cases = Vec::new();
        let mut arms = String::new();
        for k in 0..16 {
            cases.push(format!("{k}: block{}", k + 1));
            writeln!(arms, "block{}:\n  c{k} = iconst.i64 {}\n  a{k} = iadd p55, c{k}\n  call @sink(a{k})\n  jump block17(a{k})", k + 1, k * 7 + 3).unwrap();
        }
        let src16 = format!(
            "decl @sink(i64) import nounwind\n\
             func @finish(i64, i64) -> i64 local {{\nblock0(x: i64, y: i64):\n{heavy}  call @sink(v65)\n  return v65\n}}\n\
             func @dispatch(i64, i64, i64) -> i64 export {{\nblock0(tag: i64, x: i64, y: i64):\n{pre16}  switch tag, block17(p55) [{}]\n{arms}block17(j: i64):\n  r = call @finish(j, y)\n  return r\n}}\n",
            cases.join(", ")
        );
        let (orig16, opt16) = optimize_early(&src16);
        assert!(!calls(&opt16, "dispatch", "finish"), "rejoin tail after 16-arm match runs on every call and must still inline:\n{opt16}");
        for tag in [0, 5, 99] {
            check_run(&orig16, &opt16, "dispatch", &[tag, 11, 3]);
        }

        // Two sequential 4-arm matches that rejoin before a single-site tail call.
        let pre4 = chain("p", "x", "y", 75);
        let src4 = format!(
            "decl @sink(i64) import nounwind\n\
             func @finish(i64, i64) -> i64 local {{\nblock0(x: i64, y: i64):\n{heavy}  call @sink(v65)\n  return v65\n}}\n\
             func @seq(i64, i64, i64) -> i64 export {{\nblock0(t: i64, x: i64, y: i64):\n{pre4}  switch t, block4(p75) [0: block1, 1: block2, 2: block3]\n\
             block1:\n  c1 = iconst.i64 1\n  a1 = iadd p75, c1\n  call @sink(a1)\n  jump block4(a1)\n\
             block2:\n  c2 = iconst.i64 2\n  a2 = imul p75, c2\n  call @sink(a2)\n  jump block4(a2)\n\
             block3:\n  c3 = iconst.i64 3\n  a3 = isub p75, c3\n  call @sink(a3)\n  jump block4(a3)\n\
             block4(m: i64):\n  switch y, block8(m) [0: block5, 1: block6, 2: block7]\n\
             block5:\n  d1 = iconst.i64 5\n  b1 = iadd m, d1\n  call @sink(b1)\n  jump block8(b1)\n\
             block6:\n  d2 = iconst.i64 6\n  b2 = imul m, d2\n  call @sink(b2)\n  jump block8(b2)\n\
             block7:\n  d3 = iconst.i64 7\n  b3 = isub m, d3\n  call @sink(b3)\n  jump block8(b3)\n\
             block8(n: i64):\n  r = call @finish(n, x)\n  return r\n}}\n"
        );
        let (orig4, opt4) = optimize_early(&src4);
        assert!(!calls(&opt4, "seq", "finish"), "straight-line tail after sequential 4-arm matches must stay hot:\n{opt4}");
        for tg in [0, 2, 9] {
            check_run(&orig4, &opt4, "seq", &[tg, 4, 1]);
        }
    }

    fn dispatch_fixture(count: usize, suffix: &str) -> String {
        let mut src = String::new();
        let body = chain("v", "x", "y", 75);
        let mut cases = Vec::new();
        let mut arms = String::new();
        for k in 0..count {
            writeln!(src, "func @h{suffix}{k}(i64, i64) -> i64 local {{\nblock0(x: i64, y: i64):\n{body}  return v75\n}}").unwrap();
            cases.push(format!("{}: block{}", k * 3, k + 1));
            writeln!(arms, "block{}:\n  c{k} = iconst.i64 {k}\n  r{k} = call @h{suffix}{k}(x, y)\n  t{k} = iadd r{k}, c{k}\n  return t{k}", k + 1).unwrap();
        }
        for k in count..16 {
            cases.push(format!("{}: block{}", k * 3, k + 1));
            writeln!(arms, "block{}:\n  return x", k + 1).unwrap();
        }
        cases.push("99: block1".to_owned());
        writeln!(src, "func @route{suffix}(i64, i64, i64) -> i64 export noinline {{\nblock0(tag: i64, x: i64, y: i64):\n  switch tag, block17 [{}]\n{arms}block17:\n  return x\n}}", cases.join(", ")).unwrap();
        src
    }

    #[test]
    fn dispatch_groups_respect_site_budget_and_scope() {
        let five = dispatch_fixture(5, "");
        let four_arms = five.replace("  r0 = call", "  extra = call @h1(x, y)\n  r0 = call")
            .replace("  r1 = call @h1(x, y)", "  r1 = iadd x, y");
        for (src, tight, expected) in [
            (dispatch_fixture(4, ""), true, 4),
            (five.clone(), true, 1),
            (four_arms, true, 5),
            (five.replace("  r0 = call", "  ptr = symbol_addr @h0\n  r0 = call"), true, 5),
            (five.replace("local {", "local alwaysinline {"), true, 5),
            (five.replace("local {", "local noinline {"), true, 5),
            (five.replacen("bxor x, y", "iadd x, y", 1), true, 5),
            (dispatch_fixture(8, ""), false, 8),
            (dispatch_fixture(9, ""), false, 1),
            (dispatch_fixture(4, "") + &dispatch_fixture(4, "b"), true, 8),
            (five + "func @other(i64, i64) -> i64 export {\nblock0(x: i64, y: i64):\n  r = call @h0(x, y)\n  return r\n}\n", true, 5),
        ] {
            let mut m = parse_module(&src).unwrap();
            verify_module(&m).unwrap();
            crate::merge_funcs::merge_dispatch_helpers(&mut m, few_sites(tight) as usize);
            verify_module(&m).unwrap();
            assert_eq!(m.defined_funcs().filter(|(id, _)| m.decls.func(*id).name.starts_with('h')).count(), expected);
        }
    }

    #[test]
    fn hot_dispatcher_shares_identical_helpers_before_inlining() {
        if crate::options().inline_threshold.is_some() || std::env::var_os("FORGE_NO_ICF").is_some() {
            return;
        }
        let mut src = dispatch_fixture(16, "");
        src += "func @serve(i64, i64) -> i64 export {
block0(tag: i64, n: i64):
  one = iconst.i64 1
  jump block1(n, n)
block1(acc: i64, i: i64):
  r = call @route(tag, acc, i)
  next = isub i, one
  brif next, block1(r, next), block2
block2:
  return r
}\n";
        let (orig, opt) = optimize_early(&src);
        let route = opt.body(opt.decls.func_by_name("route").unwrap()).unwrap();
        let helper = opt.decls.func_by_name("h0").unwrap();
        assert_eq!(direct_callees(route).filter(|&id| id == helper).count(), 16, "{opt}");
        for tag in (0..16).map(|k| k * 3).chain([99, 1, u64::MAX]) {
            check_run(&orig, &opt, "serve", &[tag, 3]);
        }
    }

    #[test]
    fn hot_fn_wide_dispatcher_keeps_inlining_single_site_arms() {
        let pre = chain("p", "x", "y", 90);
        let mut src = String::from("decl @sink(i64) import nounwind\n");
        for k in 0..16 {
            let last = 50 + k % 3 * 7;
            let body = chain("v", "x", "y", last);
            src += &format!(
                "func @h_{k}(i64, i64) -> i64 local {{\nblock0(x: i64, y: i64):\n  c = iconst.i64 {}\n  x0 = bxor x, c\n{}  call @sink(v{last})\n  return v{last}\n}}\n",
                k + 1,
                body.replacen("x, y", "x0, y", 1)
            );
        }
        let mut cases = Vec::new();
        let mut arms = String::new();
        for k in 0..16 {
            cases.push(format!("{k}: block{}", k + 1));
            writeln!(arms, "block{}:\n  r{k} = call @h_{k}(p90, y)\n  return r{k}", k + 1).unwrap();
        }
        src += &format!(
            "func @route(i64, i64, i64) -> i64 export {{\nblock0(tag: i64, x: i64, y: i64):\n{pre}  switch tag, block17 [{}]\n{arms}block17:\n  return p90\n}}\n",
            cases.join(", ")
        );
        src += "func @serve(i64, i64) -> i64 export {\nblock0(x: i64, n: i64):\n  one = iconst.i64 1\n  sixteen = iconst.i64 15\n  jump block1(x, n)\nblock1(acc: i64, i: i64):\n  tag = band i, sixteen\n  r = call @route(tag, acc, i)\n  i2 = isub i, one\n  brif i2, block1(r, i2), block2\nblock2:\n  return r\n}\n";
        for k in 0..6 {
            src += &format!("func @other{k}(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n  r = call @route(x, y, x)\n  return r\n}}\n");
        }
        let orig = parse_module(&src).unwrap();
        verify_module(&orig).unwrap();
        let mut full = orig.clone();
        crate::optimize_module(&mut full, OptLevel::O3);
        verify_module(&full).unwrap();
        let kept = (0..16).filter(|k| calls(&full, "route", &format!("h_{k}"))).count();
        assert_eq!(kept, 0, "hot_fn 16-arm router called from outer loop must still inline single-site arms:\n{full}");
        check_run(&orig, &full, "serve", &[7, 8]);
    }

    #[derive(Clone, Copy, Debug)]
    enum LoopArms {
        NonLeaf,
        Distinct,
        Repeated,
        SlotResult,
    }

    fn looping_dispatcher(kind: LoopArms) -> Module {
        let repeated = matches!(kind, LoopArms::Repeated);
        let slot = matches!(kind, LoopArms::SlotResult);
        let steps = if slot { 320 } else { 90 };
        let pre = chain("p", "x", "y", steps);
        let mut src = String::from("decl @sink(i64) import nounwind\n");
        let (sig, params, result) = if slot {
            ("(i64 sret, i64, i64) local inlinehint", "dst: i64, ", "store acc, dst\n  return")
        } else {
            ("(i64, i64) -> i64 local", "", "return acc")
        };
        let sink = if matches!(kind, LoopArms::NonLeaf | LoopArms::SlotResult) { "  call @sink(acc)\n" } else { "" };
        let mut cases = Vec::new();
        let mut arms = String::new();
        for k in 0..16 {
            // Arm 15 is a small scanner below the hot loop limit.
            let links = if k == 15 { 8 } else { 50 + k % 3 * 7 };
            let body = chain("v", "acc", "i", links);
            let salt = if repeated { k % 2 + 1 } else { k + 1 };
            writeln!(src, r#"func @dec_{k}{sig} {{
block0({params}x: i64, n: i64):
  c = iconst.i64 {salt}
  x0 = bxor x, c
  jump block1(x0, n)
block1(acc: i64, i: i64):
{body}  one = iconst.i64 1
  i2 = isub i, one
  brif i2, block1(v{links}, i2), block2
block2:
{sink}  {result}
}}"#).unwrap();
            let mut arm = k + 1;
            cases.push(format!("{k}: block{arm}"));
            if repeated {
                // Reach the calls through guards, beyond the direct
                // switch destinations that the pre-inline merge examines.
                writeln!(arms, "block{arm}:\n  c{k} = iconst.i64 {k}\n  eq{k} = icmp eq x, c{k}\n  brif eq{k}, block17, block{}", k + 18).unwrap();
                arm = k + 18;
            }
            if slot {
                writeln!(arms, "block{arm}:\n  dst{k} = stack_addr ss0\n  call @dec_{k}(dst{k}, p{steps}, y)\n  r{k} = load.i64 dst{k}\n  return r{k}").unwrap();
            } else {
                writeln!(arms, "block{arm}:\n  r{k} = call @dec_{k}(p{steps}, y)\n  return r{k}").unwrap();
            }
        }
        let slots = if slot { "  ss0 = slot 8 align 8\n" } else { "" };
        writeln!(
            src,
            "func @route(i64, i64, i64) -> i64 export {{\n{slots}block0(tag: i64, x: i64, y: i64):\n{pre}  switch tag, block17 [{}]\n{arms}block17:\n  return p{steps}\n}}",
            cases.join(", ")
        ).unwrap();
        src += "func @serve(i64, i64) -> i64 export {\nblock0(x: i64, n: i64):\n  one = iconst.i64 1\n  sixteen = iconst.i64 15\n  jump block1(x, n)\nblock1(acc: i64, i: i64):\n  tag = band i, sixteen\n  r = call @route(tag, acc, i)\n  i2 = isub i, one\n  brif i2, block1(r, i2), block2\nblock2:\n  return r\n}\n";
        for k in 0..6 {
            src += &format!("func @other{k}(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n  r = call @route(x, y, x)\n  return r\n}}\n");
        }
        let m = parse_module(&src).unwrap();
        verify_module(&m).unwrap();
        m
    }

    /// A loop calls the router. Its arms keep the large looping decoders
    /// out of line while a small scanner can still move in.
    #[test]
    fn hot_fn_wide_dispatcher_keeps_looping_single_site_arms_out_of_line() {
        if crate::options().inline_threshold.is_some() {
            return;
        }
        let orig = looping_dispatcher(LoopArms::NonLeaf);
        for (policy, triple) in [(InlinePolicy::Default, ""), (InlinePolicy::WholeProgramSpeed, "x86_64-unknown-linux-gnu")] {
            let mut full = orig.clone();
            full.decls.whole_program = policy == InlinePolicy::WholeProgramSpeed;
            crate::optimize_module_hooked_for_target(&mut full, OptLevel::O3, None, triple, policy);
            verify_module(&full).unwrap();
            let route = full.body(full.decls.func_by_name("route").unwrap()).unwrap();
            let out_of_line = direct_callees(route).filter(|&g| full.decls.func(g).name != "sink").count();
            assert!(out_of_line >= 15, "{policy:?}: only {out_of_line} looping decoders stayed out of line");
            assert!(!calls(&full, "route", "dec_15"), "a small looping decoder should still move in:\n{full}");
            for tag in [0, 7, 15, 99] {
                check_run(&orig, &full, "route", &[tag, 11, 3]);
            }
        }
    }

    #[test]
    fn whole_program_speed_limits_rare_loop_copies() {
        let explicit = match crate::options().inline_threshold {
            None => false,
            Some(O3_FEW_LOOP_THRESHOLD) => true,
            Some(_) => return,
        };
        // A distinct leaf can move without making a copy. Repeated
        // leaves stay foldable. Only a few slot returns should move.
        for (kind, expected) in [(LoopArms::Distinct, 0..=0), (LoopArms::Repeated, 15..=15), (LoopArms::SlotResult, 12..=14)] {
            let orig = looping_dispatcher(kind);
            let mut m = orig.clone();
            m.decls.whole_program = true;
            m.decls.x86_64 = true;
            optimize_module_staged(&mut m, OptLevel::O3, Some(&mut |_| {}), true, InlinePolicy::WholeProgramSpeed);
            verify_module(&m).unwrap();
            let route = m.body(m.decls.func_by_name("route").unwrap()).unwrap();
            let left = direct_callees(route).filter(|&g| m.decls.func(g).name != "sink").count();
            let expected = if explicit { 0..=0 } else { expected };
            assert!(expected.contains(&left), "{kind:?} left {left} decoder calls, expected {expected:?}");
            for tag in [0, 7, 15, 99] {
                check_run(&orig, &m, "route", &[tag, 11, 3]);
            }
        }
    }

    #[test]
    fn o1_many_sites_keeps_hint_leaf_budget() {
        let hb = chain("v", "x", "y", 44);
        let cb = chain("c", "x", "y", 30);
        let mut src = format!(
            "decl @panic_cold(i64) import cold noreturn\n\
             func @hl(i64, i64) -> i64 local inlinehint {{\nblock0(x: i64, y: i64):\n  z = iconst.i64 0\n  ok = icmp ne y, z\n  brif ok, block1, block2\nblock1:\n{hb}  return v44\nblock2: cold\n{cb}  call @panic_cold(c30)\n  trap 1\n}}\n"
        );
        for k in 0..16 {
            src += &format!("func @u{k}(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n  a = call @hl(x, y)\n  return a\n}}\n");
        }
        let orig = parse_module(&src).unwrap();
        verify_module(&orig).unwrap();
        let mut opt = orig.clone();
        optimize_module_staged(&mut opt, OptLevel::O1, Some(&mut |_: &Module| {}), true, InlinePolicy::Default);
        verify_module(&opt).unwrap();
        let kept = (0..16).filter(|k| calls(&opt, &format!("u{k}"), "hl")).count();
        assert_eq!(kept, 0, "O1 16-site #[inline] leaf within O1_HINT_LEAF_MAX_TOTAL (160) must still inline:\n{opt}");
        check_run(&orig, &opt, "u0", &[5, 2]);
    }

    #[test]
    fn o3_shares_expensive_loops_without_constants() {
        if crate::options().inline_threshold.is_some() {
            return;
        }
        let body = chain("v", "acc", "i", 74);
        let pre = chain("p", "x", "y", 90);
        let src = format!(r#"
decl @sink(i64) import nounwind
func @decode(i64, i64) -> i64 local inlinehint {{
block0(x: i64, n: i64):
  jump block1(x, n)
block1(acc: i64, i: i64):
{body}
  call @sink(v74)
  one = iconst.i64 1
  next = isub i, one
  brif next, block1(v74, next), block2
block2:
  return v74
}}
func @big(i64, i64) -> i64 export {{
block0(x: i64, y: i64):
{pre}
  r = call @decode(p90, y)
  return r
}}
func @other(i64, i64) -> i64 export {{
block0(x: i64, y: i64):
  r = call @decode(y, x)
  return r
}}
func @constant(i64, i64) -> i64 export {{
block0(x: i64, y: i64):
  k = iconst.i64 7
  r = call @decode(k, y)
  return r
}}"#);
        let orig = parse_module(&src).unwrap();
        let mut m = orig.clone();
        verify_module(&m).unwrap();
        optimize_module_staged(&mut m, OptLevel::O3, Some(&mut |_: &Module| {}), true, InlinePolicy::Default);
        verify_module(&m).unwrap();
        assert!(calls(&m, "big", "decode") && calls(&m, "other", "decode"));
        assert!(!calls(&m, "constant", "decode"), "a constant argument should preserve loop specialization:\n{m}");
        check_run(&orig, &m, "constant", &[5, 2]);
    }

    #[test]
    fn o3_hot_big_caller_keeps_many_site_nonleaf_inline() {
        if crate::options().inline_threshold.is_some() {
            return;
        }
        let helper_body = chain("v", "x", "y", 32);
        let big_body = chain("p", "x", "y", 160);
        let mut wrappers = String::new();
        for i in 0..14 {
            wrappers.push_str(&format!(
                "func @w{i}(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n  r = call @helper(x, y)\n  return r\n}}\n"
            ));
        }
        let src = format!(
            "decl @sink(i64) -> i64 import nounwind\n\
             func @helper(i64, i64) -> i64 local inlinehint {{\nblock0(x: i64, y: i64):\n\
             {helper_body}\
               r = call @sink(v32)\n  return r\n}}\n\
             func @big_cold(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n\
             {big_body}\
               r = call @helper(p160, y)\n  return r\n}}\n\
             func @big_hot(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n\
             {big_body}\
               r = call @helper(p160, y)\n  return r\n}}\n\
             func @driver(i64, i64) -> i64 export {{\nblock0(x: i64, n: i64):\n  jump block1(x, n)\n\
             block1(acc: i64, i: i64):\n  a = call @big_hot(acc, i)\n  one = iconst.i64 1\n  next = isub i, one\n  brif next, block1(a, next), block2\n\
             block2:\n  return a\n}}\n\
             {wrappers}"
        );
        let orig = parse_module(&src).unwrap();
        let mut m = orig.clone();
        verify_module(&m).unwrap();
        optimize_module_staged(&mut m, OptLevel::O3, Some(&mut |_: &Module| {}), true, InlinePolicy::Default);
        verify_module(&m).unwrap();
        assert!(calls(&m, "big_cold", "helper"), "non-hot big caller should keep many-site non-leaf helper out of line:\n{m}");
        assert!(!calls(&m, "big_hot", "helper"), "hot big caller (called in loop) must not be capped at REPEAT_NOLOOP_COST:\n{m}");
    }

    #[test]
    fn o3_nonloop_multi_call_nonleaf_is_gated_while_loop_and_leaf_inline() {
        let body_nl = chain("v", "x", "y", 95);
        let body_leaf = chain("v", "x", "y", 105);
        let src = format!(
            "decl @ext(i64) -> i64 import nounwind\n\
             func @nonleaf(i64, i64) -> i64 export inlinehint {{\nblock0(x: i64, y: i64):\n\
               a = call @ext(x)\n  b = call @ext(y)\n  c = call @ext(a)\n  x0 = iadd c, b\n\
             {}  return v95\n}}\n\
             func @leaf(i64, i64) -> i64 export inlinehint {{\nblock0(x: i64, y: i64):\n\
             {body_leaf}  return v105\n}}\n\
             func @noloop_caller(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n\
               a = call @nonleaf(x, y)\n  b = call @leaf(a, y)\n  return b\n}}\n\
             func @loop_caller(i64, i64) -> i64 export {{\nblock0(x: i64, n: i64):\n\
               one = iconst.i64 1\n  jump block1(x, n)\nblock1(acc: i64, i: i64):\n\
               r = call @nonleaf(acc, i)\n  i2 = isub i, one\n  brif i2, block1(r, i2), block2\nblock2:\n\
               return r\n}}\n",
            body_nl.replacen("x, y", "x0, y", 1)
        );
        let orig = parse_module(&src).unwrap();
        verify_module(&orig).unwrap();
        let mut opt = orig.clone();
        optimize_module_staged(&mut opt, OptLevel::O3, Some(&mut |_: &Module| {}), true, InlinePolicy::Default);
        verify_module(&opt).unwrap();
        assert!(calls(&opt, "noloop_caller", "nonleaf"), "shared multi-call non-leaf should stay a call outside loops:\n{opt}");
        assert!(!calls(&opt, "noloop_caller", "leaf"), "same-size #[inline] leaf should still inline outside loops:\n{opt}");
        assert!(!calls(&opt, "loop_caller", "nonleaf"), "loop call site should still inline multi-call non-leaf:\n{opt}");
    }

    #[test]
    fn o3_large_recursive_caller_gates_unspecialized_few_site_nonleaf() {
        let helper_body = chain("v", "x", "y", 95);
        let big_body = chain("p", "x", "y", 140);
        let src = format!(
            "decl @ext(i64) -> i64 import nounwind\n\
             func @shared_helper(i64, i64) -> i64 local {{\nblock0(x: i64, y: i64):\n\
               a = call @ext(x)\n  x0 = iadd a, y\n\
             {}  return v95\n}}\n\
             func @big_rec(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n\
               z = iconst.i64 0\n  ok = icmp ne x, z\n  brif ok, block1, block2\nblock1:\n\
               one = iconst.i64 1\n  x1 = isub x, one\n  r = call @big_rec(x1, y)\n  return r\nblock2:\n\
             {big_body}  h = call @shared_helper(p140, y)\n  return h\n}}\n\
             func @small_rec(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n\
               z = iconst.i64 0\n  ok = icmp ne x, z\n  brif ok, block1, block2\nblock1:\n\
               one = iconst.i64 1\n  x1 = isub x, one\n  r = call @small_rec(x1, y)\n  return r\nblock2:\n\
               h = call @shared_helper(x, y)\n  return h\n}}\n",
            helper_body.replacen("x, y", "x0, y", 1)
        );
        let orig = parse_module(&src).unwrap();
        verify_module(&orig).unwrap();
        let mut opt = orig.clone();
        optimize_module_staged(&mut opt, OptLevel::O3, Some(&mut |_: &Module| {}), true, InlinePolicy::Default);
        verify_module(&opt).unwrap();
        assert!(calls(&opt, "big_rec", "shared_helper"), "large recursive caller should gate unspecialized >FEW_BENEFIT_COST non-leaf:\n{opt}");
        assert!(!calls(&opt, "small_rec", "shared_helper"), "small recursive caller should still inline few-site helper:\n{opt}");
    }

    #[test]
    fn ptr32_o3_cold_return_and_nonloop_many_sites_looping_discipline() {
        if crate::options().inline_threshold.is_some() {
            return;
        }
        // Part 1: On ptr32 at O3, a cold error constructor (`err_ctor`) that
        // calls a `#[cold]` function does not inline a multi-site looping helper
        // (`scan_pos`), and hot callers do not duplicate multi-site `err_ctor`.
        let src_cold = r#"
ptr32
decl @make_err(i32) -> i32 import cold nounwind
func @scan_pos(i32) -> i32 local {
block0(n: i32):
  zero = iconst.i32 0
  one = iconst.i32 1
  jump block1(n, zero)
block1(i: i32, acc: i32):
  done = icmp eq i, zero
  brif done, block3, block2
block2:
  i2 = isub i, one
  acc2 = iadd acc, i
  jump block1(i2, acc2)
block3:
  return acc
}
func @err_ctor(i32) -> i32 local {
block0(n: i32):
  pos = call @scan_pos(n)
  e = call @make_err(pos)
  return e
}
func @err_ctor2(i32) -> i32 local {
block0(n: i32):
  pos = call @scan_pos(n)
  e = call @make_err(pos)
  return e
}
func @hot1(i32) -> i32 export {
block0(n: i32):
  z = iconst.i32 0
  c = icmp eq n, z
  brif c, block1, block2
block1:
  e = call @err_ctor(n)
  return e
block2:
  return n
}
func @hot2(i32) -> i32 export {
block0(n: i32):
  z = iconst.i32 0
  c = icmp eq n, z
  brif c, block1, block2
block1:
  e = call @err_ctor(n)
  return e
block2:
  e2 = call @err_ctor2(n)
  return e2
}
"#;
        let orig_c = parse_module(src_cold).unwrap();
        verify_module(&orig_c).unwrap();
        let mut opt_c = orig_c.clone();
        optimize_module_staged(&mut opt_c, OptLevel::O3, Some(&mut |_: &Module| {}), true, InlinePolicy::Default);
        verify_module(&opt_c).unwrap();
        assert!(calls(&opt_c, "err_ctor", "scan_pos"), "ptr32 O3 cold_return caller must not inline looping multi-site helper:\n{opt_c}");

        // Part 2: On ptr32 at O3, an unhinted looping helper called at >= 16 sites
        // is not inlined into non-loop callers never called from loops, while
        // loop callers and loop-called wrappers still inline it.
        let mut src_loop = String::from(
            "ptr32\n\
             decl @step(i32) -> i32 import nounwind\n\
             func @skip_ws(i32) -> i32 local {\n\
             block0(n: i32):\n\
               zero = iconst.i32 0\n\
               one = iconst.i32 1\n\
               two = iconst.i32 2\n\
               three = iconst.i32 3\n\
               jump block1(n, zero)\n\
             block1(i: i32, acc: i32):\n\
               done = icmp eq i, zero\n\
               brif done, block3, block2\n\
             block2:\n\
               i2 = isub i, one\n\
               s0 = call @step(i)\n\
               t0 = iadd s0, acc\n\
               t1 = imul t0, three\n\
               t2 = bxor t1, i\n\
               t3 = iadd t2, two\n\
               s1 = call @step(t3)\n\
               t4 = bxor s1, t2\n\
               t5 = iadd t4, one\n\
               t6 = imul t5, three\n\
               acc2 = bxor t6, acc\n\
               jump block1(i2, acc2)\n\
             block3:\n\
               return acc\n\
             }\n",
        );
        for k in 0..16 {
            src_loop += &format!(
                "func @nonloop_{k}(i32) -> i32 export {{\nblock0(x: i32):\n  r = call @skip_ws(x)\n  return r\n}}\n"
            );
        }
        src_loop += r#"
func @loop_called_wrap(i32) -> i32 local {
block0(x: i32):
  r = call @skip_ws(x)
  one = iconst.i32 1
  out = iadd r, one
  return out
}
func @hot_loop(i32) -> i32 export {
block0(n: i32):
  zero = iconst.i32 0
  one = iconst.i32 1
  jump block1(n, zero)
block1(i: i32, acc: i32):
  done = icmp eq i, zero
  brif done, block3, block2
block2:
  a = call @skip_ws(i)
  b = call @loop_called_wrap(a)
  acc2 = iadd acc, b
  i2 = isub i, one
  jump block1(i2, acc2)
block3:
  return acc
}
"#;
        let orig_l = parse_module(&src_loop).unwrap();
        verify_module(&orig_l).unwrap();
        let mut opt_l = orig_l.clone();
        optimize_module_staged(&mut opt_l, OptLevel::O3, Some(&mut |_: &Module| {}), true, InlinePolicy::Default);
        verify_module(&opt_l).unwrap();
        assert!(calls(&opt_l, "nonloop_0", "skip_ws"), "ptr32 O3 non-loop caller not called from loops must not inline 16-site looping helper:\n{opt_l}");
        assert!(!calls(&opt_l, "hot_loop", "skip_ws"), "ptr32 O3 loop caller must still inline looping helper:\n{opt_l}");
    }

    #[test]
    fn native_o3_does_not_inherit_ptr32_transitive_cold_return() {
        let body = chain("v", "x", "y", 65);
        let src = format!(
            "decl @cold_imp(i64) -> i64 import cold nounwind\n\
             func @g(i64) -> i64 local noinline {{\n\
             block0(x: i64):\n\
               r = call @cold_imp(x)\n\
               return r\n\
             }}\n\
             func @f(i64, i64) -> i64 local inlinehint {{\n\
             block0(x: i64, y: i64):\n\
             {body}  r = call @g(v65)\n\
               return r\n\
             }}\n\
             func @h1(i64, i64) -> i64 export {{\n\
             block0(x: i64, y: i64):\n\
               r = call @f(x, y)\n\
               return r\n\
             }}\n\
             func @h2(i64, i64) -> i64 export {{\n\
             block0(x: i64, y: i64):\n\
               r = call @f(y, x)\n\
               return r\n\
             }}\n"
        );
        let orig = parse_module(&src).unwrap();
        verify_module(&orig).unwrap();
        let mut opt = orig.clone();
        optimize_module_staged(&mut opt, OptLevel::O3, Some(&mut |_: &Module| {}), true, InlinePolicy::Default);
        verify_module(&opt).unwrap();
        assert!(!calls(&opt, "h1", "f"), "64-bit O3 must not inherit ptr32 transitive cold_return:\n{opt}");
        assert!(!calls(&opt, "h2", "f"), "64-bit O3 must not inherit ptr32 transitive cold_return:\n{opt}");
    }

    #[test]
    fn closure_walker_callback_bonus_inlines_known_symbol_and_skips_dynamic() {
        // Models `Function::map_args::lst`: a shared loop walker (~130 insts,
        // above O3_THRESHOLD=110) that calls an indirect callback param.
        // Calling it with a known `SymbolAddr` gets the callback devirtualization
        // bonus and inlines; calling it with an unknown dynamic pointer does not.
        let body = chain("v", "a", "b", 65);
        let mut callers = String::new();
        for k in 0..10 {
            callers.push_str(&format!(
                "func @c{k}(i64, i64, i64) -> i64 export {{\n\
                 block0(a: i64, b: i64, dyn_cb: i64):\n\
                   r = call @walk(a, b, dyn_cb)\n\
                   return r\n\
                 }}\n"
            ));
        }
        let src = format!(
            "func @cb(i64) -> i64 local {{\n\
             block0(x: i64):\n\
               k1 = iconst.i64 1\n\
               r = iadd x, k1\n\
               return r\n\
             }}\n\
             func @walk(i64, i64, i64) -> i64 local {{\n\
               sig0 = (i64) -> i64\n\
             block0(a: i64, b: i64, fn_ptr: i64):\n\
             {body}  r = call_indirect sig0, fn_ptr(v65)\n\
               return r\n\
             }}\n\
             {callers}\
             func @known_caller(i64, i64) -> i64 export {{\n\
             block0(a: i64, b: i64):\n\
               fp = symbol_addr @cb\n\
               r = call @walk(a, b, fp)\n\
               return r\n\
             }}\n"
        );
        let orig = parse_module(&src).unwrap();
        verify_module(&orig).unwrap();
        let mut opt = orig.clone();
        optimize_module_staged(&mut opt, OptLevel::O3, Some(&mut |_: &Module| {}), true, InlinePolicy::Default);
        verify_module(&opt).unwrap();
        assert!(
            !calls(&opt, "known_caller", "walk"),
            "walker called with known SymbolAddr callback must inline & devirtualize:\n{opt}"
        );
        assert!(
            calls(&opt, "c0", "walk"),
            "walker called with dynamic pointer (>110 insts, >O3_FEW_SITES) must stay out of line:\n{opt}"
        );
    }

    #[test]
    fn ptr32_o3_caps_multisite_nonleaf_and_looping_callees_without_affecting_native() {
        if crate::options().inline_threshold.is_some() {
            return;
        }
        // Build identical modules with and without `ptr32` to verify that
        // wasm32 O3 caps multi-site non-leaf and looping helpers while leaving
        // acyclic leaf helpers, single-site callees, and 64-bit targets intact.
        let body_130 = chain("v", "x", "y", 63); // cost ~127 (> O3_THRESHOLD=110)
        let body_60 = chain("u", "acc", "i", 26); // cost ~53 (> O2_THRESHOLD=45, <= O3_THRESHOLD=110)
        let leaf_120 = chain("w", "x", "y", 58); // acyclic leaf, cost ~117 (> O3_THRESHOLD=110, <= 2*O3_THRESHOLD)

        let make_src = |ptr32: bool| -> String {
            let hdr = if ptr32 { "ptr32\n" } else { "" };
            format!(
                "{hdr}\
                 decl @ext(i64) -> i64 import nounwind\n\
                 func @nonleaf_hint(i64, i64) -> i64 local inlinehint {{\n\
                 block0(x: i64, y: i64):\n\
                 {body_130}  r = call @ext(v63)\n\
                   return r\n\
                 }}\n\
                 func @loop_hint(i64, i64) -> i64 local inlinehint {{\n\
                 block0(x: i64, y: i64):\n\
                 {body_130}  zero = iconst.i64 0\n\
                   one = iconst.i64 1\n\
                   jump block1(x, v63)\n\
                 block1(i: i64, acc: i64):\n\
                   done = icmp eq i, zero\n\
                   brif done, block3, block2\n\
                 block2:\n\
                   acc2 = iadd acc, i\n\
                   i2 = isub i, one\n\
                   jump block1(i2, acc2)\n\
                 block3:\n\
                   return acc\n\
                 }}\n\
                 func @nonleaf_loop(i64, i64) -> i64 local {{\n\
                 block0(n: i64, seed: i64):\n\
                   zero = iconst.i64 0\n\
                   one = iconst.i64 1\n\
                   jump block1(n, seed)\n\
                 block1(i: i64, acc: i64):\n\
                   done = icmp eq i, zero\n\
                   brif done, block3, block2\n\
                 block2:\n\
                 {body_60}  s = call @ext(u26)\n\
                   i2 = isub i, one\n\
                   jump block1(i2, s)\n\
                 block3:\n\
                   return acc\n\
                 }}\n\
                 func @acyclic_leaf_hint(i64, i64) -> i64 local inlinehint {{\n\
                 block0(x: i64, y: i64):\n\
                 {leaf_120}  return w58\n\
                 }}\n\
                 func @loop_leaf(i64, i64) -> i64 local {{\n\
                 block0(x: i64, y: i64):\n\
                 {body_130}  zero = iconst.i64 0\n\
                   one = iconst.i64 1\n\
                   jump block1(x, v63)\n\
                 block1(i: i64, acc: i64):\n\
                   done = icmp eq i, zero\n\
                   brif done, block3, block2\n\
                 block2:\n\
                   acc2 = iadd acc, i\n\
                   i2 = isub i, one\n\
                   jump block1(i2, acc2)\n\
                 block3:\n\
                   return acc\n\
                 }}\n\
                 func @single_nonleaf_loop(i64, i64) -> i64 local {{\n\
                 block0(n: i64, seed: i64):\n\
                   zero = iconst.i64 0\n\
                   one = iconst.i64 1\n\
                   jump block1(n, seed)\n\
                 block1(i: i64, acc: i64):\n\
                   done = icmp eq i, zero\n\
                   brif done, block3, block2\n\
                 block2:\n\
                 {body_60}  s = call @ext(u26)\n\
                   i2 = isub i, one\n\
                   jump block1(i2, s)\n\
                 block3:\n\
                   return acc\n\
                 }}\n\
                 func @loop_caller_a(i64, i64) -> i64 export {{\n\
                 block0(x: i64, n: i64):\n\
                   zero = iconst.i64 0\n\
                   one = iconst.i64 1\n\
                   jump block1(x, n)\n\
                 block1(acc: i64, i: i64):\n\
                   done = icmp eq i, zero\n\
                   brif done, block3, block2\n\
                 block2:\n\
                   a = call @nonleaf_hint(acc, i)\n\
                   b = call @acyclic_leaf_hint(a, i)\n\
                   c = call @loop_leaf(b, i)\n\
                   i2 = isub i, one\n\
                   jump block1(c, i2)\n\
                 block3:\n\
                   return acc\n\
                 }}\n\
                 func @loop_caller_b(i64, i64) -> i64 export {{\n\
                 block0(x: i64, n: i64):\n\
                   zero = iconst.i64 0\n\
                   one = iconst.i64 1\n\
                   jump block1(x, n)\n\
                 block1(acc: i64, i: i64):\n\
                   done = icmp eq i, zero\n\
                   brif done, block3, block2\n\
                 block2:\n\
                   a = call @nonleaf_hint(acc, i)\n\
                   b = call @acyclic_leaf_hint(a, i)\n\
                   c = call @loop_leaf(b, i)\n\
                   i2 = isub i, one\n\
                   jump block1(c, i2)\n\
                 block3:\n\
                   return acc\n\
                 }}\n\
                 func @noloop_a(i64, i64) -> i64 export {{\n\
                 block0(x: i64, y: i64):\n\
                   a = call @loop_hint(x, y)\n\
                   b = call @nonleaf_loop(a, y)\n\
                   c = call @single_nonleaf_loop(b, x)\n\
                   return c\n\
                 }}\n\
                 func @noloop_b(i64, i64) -> i64 export {{\n\
                 block0(x: i64, y: i64):\n\
                   a = call @loop_hint(x, y)\n\
                   b = call @nonleaf_loop(a, y)\n\
                   return b\n\
                 }}\n"
            )
        };

        let mut opt_w = parse_module(&make_src(true)).unwrap();
        verify_module(&opt_w).unwrap();
        optimize_module_staged(&mut opt_w, OptLevel::O3, Some(&mut |_: &Module| {}), true, InlinePolicy::Default);
        verify_module(&opt_w).unwrap();
        assert!(
            calls(&opt_w, "loop_caller_a", "nonleaf_hint"),
            "ptr32 O3 must cap multi-site non-leaf #[inline] helper in loops at O3_THRESHOLD:\n{opt_w}"
        );
        assert!(
            calls(&opt_w, "noloop_a", "loop_hint"),
            "ptr32 O3 must cap multi-site looping #[inline] helper outside loops at O3_THRESHOLD:\n{opt_w}"
        );
        assert!(
            calls(&opt_w, "noloop_a", "nonleaf_loop"),
            "ptr32 O3 must cap multi-site non-leaf looping helper outside loops at O2_THRESHOLD:\n{opt_w}"
        );
        assert!(
            !calls(&opt_w, "loop_caller_a", "acyclic_leaf_hint"),
            "ptr32 O3 must keep inlining acyclic leaf #[inline] helpers in loops:\n{opt_w}"
        );
        assert!(
            !calls(&opt_w, "loop_caller_a", "loop_leaf"),
            "ptr32 O3 must keep inlining looping leaf scanners inside loops:\n{opt_w}"
        );
        assert!(
            !calls(&opt_w, "noloop_a", "single_nonleaf_loop"),
            "ptr32 O3 must still move single-site local non-leaf looping helpers:\n{opt_w}"
        );

        let mut opt_n = parse_module(&make_src(false)).unwrap();
        verify_module(&opt_n).unwrap();
        optimize_module_staged(&mut opt_n, OptLevel::O3, Some(&mut |_: &Module| {}), true, InlinePolicy::Default);
        verify_module(&opt_n).unwrap();
        assert!(
            !calls(&opt_n, "loop_caller_a", "nonleaf_hint"),
            "64-bit native O3 must remain unaffected for multi-site non-leaf #[inline] helper in loops:\n{opt_n}"
        );
        assert!(
            !calls(&opt_n, "noloop_a", "loop_hint"),
            "64-bit native O3 must remain unaffected for multi-site looping #[inline] helper outside loops:\n{opt_n}"
        );
        assert!(
            !calls(&opt_n, "noloop_a", "nonleaf_loop"),
            "64-bit native O3 must remain unaffected for multi-site non-leaf looping helper outside loops:\n{opt_n}"
        );
    }

    #[test]
    fn ptr32_o3_preserves_resolved_callback_devirtualization_for_looping_walker() {
        if crate::options().inline_threshold.is_some() {
            return;
        }
        // Under `ptr32` at O3, multi-site looping walkers with `call_indirect`
        // must stay capped for dynamic fn pointers (O2_THRESHOLD outside loops,
        // O3_THRESHOLD inside loops), while callers passing a known `symbol_addr`
        // retain the callback devirtualization bonus both outside and inside loops.
        let body_noloop = chain("v", "a", "b", 60); // walker total cost ~130 (in 106..=170)
        let body_inloop = chain("w", "a", "b", 88); // walker total cost ~186 (in 171..=220)
        let mut dyn_callers = String::new();
        for k in 0..5 {
            dyn_callers.push_str(&format!(
                "func @dyn_noloop_{k}(i64, i64, i32) -> i64 export {{\n\
                 block0(a: i64, b: i64, dyn_cb: i32):\n\
                   r = call @walk_noloop(a, b, dyn_cb)\n\
                   return r\n\
                 }}\n\
                 func @dyn_inloop_{k}(i64, i64, i32) -> i64 export {{\n\
                 block0(a: i64, n: i64, dyn_cb: i32):\n\
                   zero = iconst.i64 0\n\
                   one = iconst.i64 1\n\
                   jump block1(a, n)\n\
                 block1(acc: i64, i: i64):\n\
                   done = icmp eq i, zero\n\
                   brif done, block3, block2\n\
                 block2:\n\
                   next = call @walk_inloop(acc, i, dyn_cb)\n\
                   i2 = isub i, one\n\
                   jump block1(next, i2)\n\
                 block3:\n\
                   return acc\n\
                 }}\n"
            ));
        }
        let src = format!(
            "ptr32\n\
             func @cb(i64) -> i64 local {{\n\
             block0(x: i64):\n\
               k1 = iconst.i64 1\n\
               r = iadd x, k1\n\
               return r\n\
             }}\n\
             func @walk_noloop(i64, i64, i32) -> i64 local {{\n\
               sig0 = (i64) -> i64\n\
             block0(a: i64, b: i64, fn_ptr: i32):\n\
             {body_noloop}  zero = iconst.i64 0\n\
               one = iconst.i64 1\n\
               jump block1(a, v60)\n\
             block1(i: i64, acc: i64):\n\
               done = icmp eq i, zero\n\
               brif done, block3, block2\n\
             block2:\n\
               acc2 = call_indirect sig0, fn_ptr(acc)\n\
               i2 = isub i, one\n\
               jump block1(i2, acc2)\n\
             block3:\n\
               return acc\n\
             }}\n\
             func @walk_inloop(i64, i64, i32) -> i64 local {{\n\
               sig0 = (i64) -> i64\n\
             block0(a: i64, b: i64, fn_ptr: i32):\n\
             {body_inloop}  zero = iconst.i64 0\n\
               one = iconst.i64 1\n\
               jump block1(a, w88)\n\
             block1(i: i64, acc: i64):\n\
               done = icmp eq i, zero\n\
               brif done, block3, block2\n\
             block2:\n\
               acc2 = call_indirect sig0, fn_ptr(acc)\n\
               i2 = isub i, one\n\
               jump block1(i2, acc2)\n\
             block3:\n\
               return acc\n\
             }}\n\
             {dyn_callers}\
             func @known_noloop(i64, i64) -> i64 export {{\n\
             block0(a: i64, b: i64):\n\
               fp = symbol_addr @cb\n\
               r = call @walk_noloop(a, b, fp)\n\
               return r\n\
             }}\n\
             func @known_inloop(i64, i64) -> i64 export {{\n\
             block0(a: i64, n: i64):\n\
               fp = symbol_addr @cb\n\
               zero = iconst.i64 0\n\
               one = iconst.i64 1\n\
               jump block1(a, n)\n\
             block1(acc: i64, i: i64):\n\
               done = icmp eq i, zero\n\
               brif done, block3, block2\n\
             block2:\n\
               next = call @walk_inloop(acc, i, fp)\n\
               i2 = isub i, one\n\
               jump block1(next, i2)\n\
             block3:\n\
               return acc\n\
             }}\n"
        );
        let mut opt = parse_module(&src).unwrap();
        verify_module(&opt).unwrap();
        optimize_module_staged(&mut opt, OptLevel::O3, Some(&mut |_: &Module| {}), true, InlinePolicy::Default);
        verify_module(&opt).unwrap();
        assert!(
            !calls(&opt, "known_noloop", "walk_noloop"),
            "ptr32 O3 outside loop must inline looping walker called with known symbol_addr:\n{opt}"
        );
        assert!(
            calls(&opt, "dyn_noloop_0", "walk_noloop"),
            "ptr32 O3 outside loop must cap looping walker called with dynamic fn pointer:\n{opt}"
        );
        assert!(
            !calls(&opt, "known_inloop", "walk_inloop"),
            "ptr32 O3 inside loop must inline looping walker called with known symbol_addr:\n{opt}"
        );
        assert!(
            calls(&opt, "dyn_inloop_0", "walk_inloop"),
            "ptr32 O3 inside loop must cap looping walker called with dynamic fn pointer:\n{opt}"
        );
    }

    #[test]
    fn lto_mixed_o3_and_size_opt_preserves_size_inlining_and_skips_unroll() {
        // `mid` (~30 insts): > SIZE_THRESHOLD (20) and > TINY_MAX (24), < O3_THRESHOLD (110).
        let mut mid_body = String::new();
        for i in 0..30 {
            let _ = writeln!(mid_body, "  x{} = imul x{i}, x{i}", i + 1);
        }
        // `small` (~14 insts): > MIN_SIZE_THRESHOLD (6), <= SIZE_THRESHOLD (20).
        let mut small_body = String::new();
        for i in 0..14 {
            let _ = writeln!(small_body, "  y{} = imul y{i}, y{i}", i + 1);
        }
        let src = format!(
            r#"
decl @sink(i64) import
func @mid(i64) -> i64 local {{
block0(x0: i64):
{mid_body}  return x30
}}
func @small(i64) -> i64 local {{
block0(y0: i64):
{small_body}  return y14
}}
func @caller_o3(i64) -> i64 export {{
block0(v: i64):
  a = call @mid(v)
  b = call @small(a)
  return b
}}
func @caller_size(i64) -> i64 export {{
  opt_cap 2
  opt_size s
block0(v: i64):
  a = call @mid(v)
  b = call @small(a)
  return b
}}
func @caller_minsize(i64) -> i64 export {{
  opt_cap 2
  opt_size z
block0(v: i64):
  a = call @mid(v)
  b = call @small(a)
  return b
}}
func @caller_minsize2(i64) -> i64 export {{
  opt_cap 2
  opt_size z
block0(v: i64):
  a = call @mid(v)
  b = call @small(a)
  return b
}}
func @caller_minsize3(i64) -> i64 export {{
  opt_cap 2
  opt_size z
block0(v: i64):
  a = call @mid(v)
  b = call @small(a)
  return b
}}
func @caller_minsize4(i64) -> i64 export {{
  opt_cap 2
  opt_size z
block0(v: i64):
  a = call @mid(v)
  b = call @small(a)
  return b
}}
func @loop_o3(i64) -> i64 export {{
block0(x: i64):
  z = iconst.i64 0
  jump block1(z, x)
block1(i: i64, acc: i64):
  lim = iconst.i64 4
  c = icmp ult i, lim
  brif c, block2, block3
block2:
  call @sink(acc)
  one = iconst.i64 1
  acc2 = iadd acc, i
  i2 = iadd i, one
  jump block1(i2, acc2)
block3:
  return acc
}}
func @loop_size(i64) -> i64 export {{
  opt_cap 2
  opt_size s
block0(x: i64):
  z = iconst.i64 0
  jump block1(z, x)
block1(i: i64, acc: i64):
  lim = iconst.i64 4
  c = icmp ult i, lim
  brif c, block2, block3
block2:
  call @sink(acc)
  one = iconst.i64 1
  acc2 = iadd acc, i
  i2 = iadd i, one
  jump block1(i2, acc2)
block3:
  return acc
}}
"#
        );
        let mut m = parse_module(&src).unwrap();
        m.decls.whole_program = true;
        verify_module(&m).unwrap();
        crate::optimize_module_hooked_for_target(&mut m, OptLevel::O3, None, "aarch64-apple-darwin", InlinePolicy::Default);
        verify_module(&m).unwrap();

        let calls_callee = |caller: &str, callee: &str| {
            let id = m.decls.func_by_name(caller).unwrap();
            let text = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
            text.contains(&format!("call @{callee}"))
        };

        // O3 caller inlines both `mid` (cost ~24) and `small` (cost ~12).
        assert!(!calls_callee("caller_o3", "mid"), "O3 caller must inline mid:\n{m}");
        assert!(!calls_callee("caller_o3", "small"), "O3 caller must inline small:\n{m}");

        // `-Os` caller keeps `mid` (> SIZE_THRESHOLD=20) out of line, but inlines `small` (<= 20).
        assert!(calls_callee("caller_size", "mid"), "opt_size=s caller must keep mid out of line:\n{m}");
        assert!(!calls_callee("caller_size", "small"), "opt_size=s caller should inline small:\n{m}");

        // `-Oz` caller keeps both `mid` and `small` (> MIN_SIZE_THRESHOLD=6) out of line.
        assert!(calls_callee("caller_minsize", "mid"), "opt_size=z caller must keep mid out of line:\n{m}");
        assert!(calls_callee("caller_minsize", "small"), "opt_size=z caller must keep small out of line:\n{m}");

        // O3 loop unrolls (acyclic), while `-Os` loop stays rolled (retains a loop).
        let loop_o3 = m.body(m.decls.func_by_name("loop_o3").unwrap()).unwrap();
        let loop_size = m.body(m.decls.func_by_name("loop_size").unwrap()).unwrap();
        assert!(!crate::util::may_have_loops(loop_o3), "O3 loop should unroll:\n{m}");
        assert!(crate::util::may_have_loops(loop_size), "opt_size=s loop must stay rolled:\n{m}");
    }

    #[test]
    fn early_with_policy_respects_size_inlining() {
        let mut body = String::new();
        for i in 0..24 {
            let _ = writeln!(body, "  x{} = imul x{i}, x{i}", i + 1);
        }
        let src = format!(
            r#"
func @mid(i64) -> i64 local {{
block0(x0: i64):
{body}  return x24
}}
func @a(i64) -> i64 export {{
block0(v: i64):
  r = call @mid(v)
  return r
}}
func @b(i64) -> i64 export {{
block0(v: i64):
  r = call @mid(v)
  return r
}}
func @c(i64) -> i64 export {{
block0(v: i64):
  r = call @mid(v)
  return r
}}
"#
        );
        let run = |policy: InlinePolicy, speed: bool| {
            let mut m = parse_module(&src).unwrap();
            let id = m.decls.func_by_name("a").unwrap();
            m.bodies[id.index()].as_mut().unwrap().opt_speed = speed;
            let mut captured = String::new();
            crate::optimize_module_early_with_policy(&mut m, OptLevel::O2, policy, &mut |mod_mid| {
                let a = mod_mid.decls.func_by_name("a").unwrap();
                captured = forge_ir::print::function_to_string(mod_mid.body(a).unwrap(), Some(&mod_mid.decls));
            });
            captured.contains("call @mid")
        };
        assert!(!run(InlinePolicy::Default, false), "default early O2 should inline mid");
        assert!(run(InlinePolicy::Size, false), "Size early O2 must keep mid out of line");
        assert!(run(InlinePolicy::MinSize, false), "MinSize early O2 must keep mid out of line");
        assert!(!run(InlinePolicy::MinSize, true), "explicit speed must override the module's size threshold");
    }

    /// A local callee with one call site moves into its caller up to 1,000
    /// at O2, and up to `SIZE_SINGLE_SITE_THRESHOLD` under `-Copt-level=s`
    /// and `z`, still well above their shared-callee thresholds.
    #[test]
    fn size_levels_cap_single_site_moves() {
        let body = |n: usize| {
            let mut body = String::new();
            for i in 0..n {
                let _ = writeln!(body, "  x{} = imul x{i}, x{i}", i + 1);
            }
            body
        };
        let big = SIZE_SINGLE_SITE_THRESHOLD + 40;
        let small = SIZE_SINGLE_SITE_THRESHOLD / 2;
        let src = format!(
            "func @big(i64) -> i64 local {{\nblock0(x0: i64):\n{}  return x{big}\n}}\nfunc @small(i64) -> i64 local {{\nblock0(x0: i64):\n{}  return x{small}\n}}\nfunc @a(i64) -> i64 export {{\nblock0(v: i64):\n  r = call @big(v)\n  s = call @small(r)\n  return s\n}}\n",
            body(big),
            body(small)
        );
        let run = |policy: InlinePolicy| {
            let mut m = parse_module(&src).unwrap();
            let mut captured = String::new();
            crate::optimize_module_early_with_policy(&mut m, OptLevel::O2, policy, &mut |mid| {
                let a = mid.decls.func_by_name("a").unwrap();
                captured = forge_ir::print::function_to_string(mid.body(a).unwrap(), Some(&mid.decls));
            });
            (captured.contains("call @big"), captured.contains("call @small"))
        };
        assert_eq!(run(InlinePolicy::Default), (false, false), "O2 moves both single-site callees");
        for policy in [InlinePolicy::Size, InlinePolicy::MinSize] {
            assert_eq!(run(policy), (true, false), "{policy:?} keeps only the callee above the single-site cap");
        }
    }

    /// On wasm32 (`ptr32`), `-Copt-level=s` and `z` keep the O2 single-site
    /// budget instead of `SIZE_SINGLE_SITE_THRESHOLD`: moving a single-site
    /// local body into its caller has no register-spill cost on wasm and lets
    /// outer tag checks prune dead branches (such as `JsonUnexpected::fmt`
    /// inlining `Unexpected::fmt` and dropping `core::num::flt2dec`).
    #[test]
    fn wasm_size_levels_inline_single_site_for_dead_branch_pruning() {
        let mut work = String::new();
        let n = SIZE_SINGLE_SITE_THRESHOLD + 40;
        for i in 0..n {
            let _ = writeln!(work, "  x{} = imul x{i}, x{i}", i + 1);
        }
        let src = format!(
            r#"ptr32
decl @float_fmt(i32) -> i32 import
decl @fast_float_fmt(i32) -> i32 import
func @format_unexpected(i32, i32) -> i32 local {{
block0(tag: i32, x0: i32):
  zero = iconst.i32 0
  is_float = icmp eq tag, zero
  brif is_float, block1, block2
block1:
  f = call @float_fmt(x0)
  return f
block2:
{work}  r = iadd x{n}, tag
  return r
}}
func @format_json_unexpected(i32, i32) -> i32 export {{
block0(tag: i32, x: i32):
  zero = iconst.i32 0
  is_float = icmp eq tag, zero
  brif is_float, block1, block2
block1:
  f = call @fast_float_fmt(x)
  return f
block2:
  r = call @format_unexpected(tag, x)
  return r
}}
"#
        );
        for policy in [InlinePolicy::Size, InlinePolicy::MinSize] {
            let mut m = parse_module(&src).unwrap();
            m.decls.whole_program = true;
            verify_module(&m).unwrap();
            crate::optimize_module_hooked_for_target(&mut m, OptLevel::O2, None, "wasm32-wasip1", policy);
            verify_module(&m).unwrap();
            let caller = m.decls.func_by_name("format_json_unexpected").unwrap();
            let text = forge_ir::print::function_to_string(m.body(caller).unwrap(), Some(&m.decls));
            assert!(
                !text.contains("call @format_unexpected"),
                "wasm32 {policy:?} must inline single-site @format_unexpected:\n{text}"
            );
            assert!(
                !text.contains("call @float_fmt"),
                "wasm32 {policy:?} must prune unreachable @float_fmt after inlining:\n{text}"
            );
            let callee = m.decls.func_by_name("format_unexpected").unwrap();
            assert!(
                m.body(callee).is_none(),
                "wasm32 {policy:?} must remove dead single-site @format_unexpected"
            );
        }
    }

    #[test]
    fn inliner_blocks_incompatible_target_features_and_allows_subsets() {
        // Covers:
        // - Single-site local callee with `alwaysinline` + `target_features "aes"`
        //   called from a baseline caller -> MUST NOT inline (even in tiny/always/single-site).
        // - Callee with `target_features "aes"` called from caller with `"aes"` -> MUST inline.
        // - Callee with `target_features "aes"` called from caller with `"aes,avx2,vaes"` -> MUST inline.
        // - Callee with `target_features "aes,avx2"` called from caller with `"aes"` -> MUST NOT inline.
        // - Baseline callee called from caller with `"aes"` -> MUST inline.
        // - Devirtualized indirect call (`inline_late_calls`) to a `"aes"` callee from a
        //   baseline caller -> MUST NOT inline.
        let src = r#"
func @aes_always(i64) -> i64 local alwaysinline target_features "aes" {
block0(x: i64):
  k = iconst.i64 11
  y = bxor x, k
  return y
}
func @aes_tiny(i64) -> i64 local target_features "aes" {
block0(x: i64):
  return x
}
func @aes_for_same(i64) -> i64 local target_features "aes" {
block0(x: i64):
  k = iconst.i64 3
  y = iadd x, k
  return y
}
func @aes_for_superset(i64) -> i64 local target_features "aes" {
block0(x: i64):
  k = iconst.i64 5
  y = iadd x, k
  return y
}
func @aes_avx2_always(i64) -> i64 local alwaysinline target_features "aes,avx2" {
block0(x: i64):
  k = iconst.i64 7
  y = iadd x, k
  return y
}
func @baseline_helper(i64) -> i64 local {
block0(x: i64):
  k = iconst.i64 13
  y = iadd x, k
  return y
}
func @aes_late_cb(i64) -> i64 local alwaysinline target_features "aes" {
block0(x: i64):
  k1 = iconst.i64 17
  a = iadd x, k1
  b = imul a, x
  c = bxor b, k1
  d = iadd c, a
  e = imul d, k1
  return e
}
func @apply_cb(ptr, i64) -> i64 local {
  sig0 = (i64) -> i64
block0(fp: ptr, x: i64):
  r = call_indirect sig0, fp(x)
  return r
}
func @baseline_caller(i64) -> i64 export {
block0(x: i64):
  a = call @aes_always(x)
  b = call @aes_tiny(a)
  fp = symbol_addr @aes_late_cb
  c = call @apply_cb(fp, b)
  return c
}
func @aes_caller(i64) -> i64 export target_features "aes" {
block0(x: i64):
  a = call @aes_for_same(x)
  b = call @baseline_helper(a)
  c = call @aes_avx2_always(b)
  return c
}
func @vaes_caller(i64) -> i64 export target_features "aes,avx2,vaes" {
block0(x: i64):
  a = call @aes_for_superset(x)
  return a
}
"#;
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        for level in [OptLevel::O1, OptLevel::O2, OptLevel::O3] {
            let mut opt = orig.clone();
            crate::optimize_module(&mut opt, level);
            verify_module(&opt).unwrap();

            assert!(
                calls(&opt, "baseline_caller", "aes_always"),
                "{level:?}: baseline caller must NOT inline alwaysinline +aes callee:\n{opt}"
            );
            assert!(
                calls(&opt, "baseline_caller", "aes_tiny"),
                "{level:?}: baseline caller must NOT inline tiny +aes callee:\n{opt}"
            );
            assert!(
                calls(&opt, "baseline_caller", "aes_late_cb"),
                "{level:?}: baseline caller must NOT inline devirtualized +aes callee:\n{opt}"
            );
            assert!(
                calls(&opt, "aes_caller", "aes_avx2_always"),
                "{level:?}: +aes caller must NOT inline +aes,+avx2 callee:\n{opt}"
            );
            assert!(
                !calls(&opt, "aes_caller", "aes_for_same"),
                "{level:?}: +aes caller MUST inline +aes callee:\n{opt}"
            );
            assert!(
                !calls(&opt, "aes_caller", "baseline_helper"),
                "{level:?}: +aes caller MUST inline baseline callee:\n{opt}"
            );
            assert!(
                !calls(&opt, "vaes_caller", "aes_for_superset"),
                "{level:?}: +aes,+avx2,+vaes caller MUST inline +aes callee:\n{opt}"
            );
            check_run(&orig, &opt, "baseline_caller", &[42]);
            check_run(&orig, &opt, "aes_caller", &[42]);
            check_run(&orig, &opt, "vaes_caller", &[42]);
        }
    }

    #[test]
    fn inliner_blocks_aarch64_fp16_callee_into_non_fp16_caller() {
        let src = r#"
func @fp16_callee(i64) -> i64 local alwaysinline {
  aarch64_fp16 1
block0(x: i64):
  k = iconst.i64 1
  y = iadd x, k
  return y
}
func @base_callee(i64) -> i64 local {
  aarch64_fp16 0
block0(x: i64):
  k = iconst.i64 2
  y = iadd x, k
  return y
}
func @no_fp16_caller(i64) -> i64 export {
  aarch64_fp16 0
block0(x: i64):
  y = call @fp16_callee(x)
  return y
}
func @fp16_caller(i64) -> i64 export {
  aarch64_fp16 1
block0(x: i64):
  y = call @fp16_callee(x)
  z = call @base_callee(y)
  return z
}
"#;
        let orig = parse_module(src).unwrap();
        let mut opt = orig.clone();
        crate::optimize_module(&mut opt, OptLevel::O3);
        verify_module(&opt).unwrap();
        assert!(calls(&opt, "no_fp16_caller", "fp16_callee"), "non-fp16 caller must not inline fp16 callee:\n{opt}");
        assert!(!calls(&opt, "fp16_caller", "fp16_callee"), "fp16 caller must inline fp16 callee:\n{opt}");
        assert!(!calls(&opt, "fp16_caller", "base_callee"), "fp16 caller must inline non-fp16 callee:\n{opt}");
        check_run(&orig, &opt, "no_fp16_caller", &[9]);
        check_run(&orig, &opt, "fp16_caller", &[9]);
    }

    #[test]
    fn pruned_cost_folds_constant_vector_builder_past_repeat_limit() {
        // A pure helper assembling a v128 from 16 byte parameters has ~50 unfolded
        // IR instructions (> REPEAT_NOLOOP_COST = 24), so without constant-folding
        // cost estimation only 2 of 3 calls would inline under REPEAT_MAX = 2.
        // When all 16 args are constant, the entire body folds to one vconst.
        let mut build = String::new();
        build.push_str("  zero = iconst.i64 0\n  v0 = splat.i64x2 zero\n");
        for lane in 0..16 {
            writeln!(build, "  v{} = insertlane.i8x16 v{lane}, p{lane}, {lane}", lane + 1).unwrap();
        }
        // Pad with pure arithmetic on constant params so raw cost > REPEAT_COST (45).
        writeln!(build, "  k0 = iconst.i8 1").unwrap();
        writeln!(build, "  k1 = splat.i8x16 k0").unwrap();
        let mut last = "v16".to_string();
        for s in 0..35 {
            let next = format!("t{s}");
            writeln!(build, "  {next} = vbxor.i8x16 {last}, k1").unwrap();
            last = next;
        }
        let params_ty = vec!["i8"; 16].join(", ");
        let params_sig: String = (0..16).map(|i| format!("p{i}: i8")).collect::<Vec<_>>().join(", ");
        let mut call_consts = String::new();
        let mut call_args = Vec::new();
        for c in 0..3 {
            let mut args = Vec::new();
            for k in 0..16 {
                writeln!(call_consts, "  c{c}_{k} = iconst.i8 {}", (c * 17 + k) & 0xff).unwrap();
                args.push(format!("c{c}_{k}"));
            }
            call_args.push(args.join(", "));
        }
        let src = format!(
            r#"func @pack16({params_ty}) -> v128 local inlinehint {{
block0({params_sig}):
{build}  return {last}
}}
func @use3(v128) -> v128 export {{
block0(x: v128):
{call_consts}  r0 = call @pack16({})
  r1 = call @pack16({})
  r2 = call @pack16({})
  a0 = vband.i8x16 x, r0
  a1 = vbor.i8x16 a0, r1
  a2 = vbxor.i8x16 a1, r2
  return a2
}}
"#,
            call_args[0], call_args[1], call_args[2]
        );
        let orig = parse_module(&src).unwrap();
        let mut opt = orig.clone();
        crate::optimize_module(&mut opt, OptLevel::O3);
        verify_module(&opt).unwrap();
        assert!(
            !calls(&opt, "use3", "pack16"),
            "all 3 constant-arg vector builder calls must inline and fold:\n{opt}"
        );
        let use3 = opt.body(opt.decls.func_by_name("use3").unwrap()).unwrap();
        let ir = forge_ir::print::function_to_string(use3, Some(&opt.decls));
        assert!(
            !ir.contains("insertlane"),
            "folded vector builder calls should collapse to vconst:\n{ir}"
        );
    }

    #[test]
    fn pure_backend_intrinsic_loop_helper_inlines_all_unrolled_steps() {
        // A ~32-inst SIMD step using pure `__forge_x86_pshufb` intrinsics is
        // called 4 times in a helper `step4` which is called from a loop.
        // Because `__forge_x86_pshufb` costs 1 (not 3), is a leaf, and `step4`
        // is loop-called, all 4 calls to `step` must inline into `scan` with
        // no remaining calls and `fnattr` must recognize `pshufb` as `no_write`.
        let mut body = String::from("  acc0 = load.v128 notrap state\n  t = vconst 0x0706050403020100, 0x0f0e0d0c0b0a0908\n");
        let mut prev = "acc0".to_string();
        for k in 0..3 {
            let s = format!("sh{k}");
            let m = format!("mx{k}");
            writeln!(body, "  {s} = call @__forge_x86_pshufb(t, {prev})").unwrap();
            writeln!(body, "  {m} = vbxor.i8x16 {s}, x").unwrap();
            prev = m;
        }
        // Pad to ~30 insts (> REPEAT_NOLOOP_COST = 24, <= REPEAT_COST = 45).
        for k in 0..22 {
            let n = format!("p{k}");
            writeln!(body, "  {n} = vbor.i8x16 {prev}, x").unwrap();
            prev = n;
        }
        writeln!(body, "  store notrap {prev}, state").unwrap();
        let src = format!(
            r#"decl @__forge_x86_pshufb(v128, v128) -> v128 import nounwind
func @step(i64, v128) local inlinehint {{
block0(state: i64, x: v128):
{body}  return
}}
func @step4(i64, v128, v128, v128, v128) local inlinehint {{
block0(state: i64, a: v128, b: v128, c: v128, d: v128):
  call @step(state, a)
  call @step(state, b)
  call @step(state, c)
  call @step(state, d)
  return
}}
func @scan(i64, v128) -> v128 export {{
  ss0 = slot 16 align 16
block0(n: i64, x: v128):
  p = stack_addr ss0
  store notrap stack x, p
  one = iconst.i64 1
  zero = iconst.i64 0
  jump block1(n)
block1(i: i64):
  done = icmp eq i, zero
  brif done, block3, block2
block2:
  call @step4(p, x, x, x, x)
  i2 = isub i, one
  jump block1(i2)
block3:
  out = load.v128 notrap stack p
  return out
}}
"#
        );
        let orig = parse_module(&src).unwrap();
        let mut opt = orig.clone();
        crate::optimize_module(&mut opt, OptLevel::O3);
        verify_module(&opt).unwrap();
        assert!(!calls(&opt, "scan", "step4"), "step4 must inline into scan:\n{opt}");
        assert!(!calls(&opt, "scan", "step"), "all 4 unrolled step calls must inline into scan:\n{opt}");
        let summaries = crate::fnattr::Summaries::new(&opt.decls);
        let pshufb = opt.decls.func_by_name("__forge_x86_pshufb").unwrap();
        assert!(
            summaries.get(pshufb).is_some_and(|s| s.no_write),
            "pure x86 backend intrinsic must be summarized as no_write"
        );
    }

    /// A guarded loop keeps its exit test in every copy; a prior audit found
    /// the copies charged as if the test folded away.
    #[test]
    fn copies_cost_charges_a_guarded_loops_kept_exit_test() {
        let m = parse_module(
            r#"
func @fill(i64, i64, i64) -> i64 local {
block0(ptr: i64, raw_n: i64, v: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  eight = iconst.i64 8
  n = umin raw_n, eight
  jump block1(z)
block1(i: i64):
  c = icmp ult i, n
  brif c, block2, block3
block2:
  store v, ptr
  i2 = iadd i, one
  jump block1(i2)
block3:
  return z
}
"#,
        )
        .unwrap();
        verify_module(&m).unwrap();
        let f = m.body(m.decls.func_by_name("fill").unwrap()).unwrap();
        let lim = crate::unroll::limits(OptLevel::O3);
        let unrolled = crate::unroll::copies_cost(f, &m.decls, OptLevel::O3, &lim, inst_cost);
        assert_eq!(unrolled.len(), 1, "{unrolled:?}");
        let charged = unrolled_cost(&unrolled, |_| true);
        let mut work = f.clone();
        let before = inline_cost(&work);
        crate::unroll::run(&mut work, &PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None });
        forge_ir::verify::verify_function(&work, Some(&m.decls)).unwrap();
        let actual = inline_cost(&work) - before;
        assert!(charged >= actual, "charged {charged} ({unrolled:?}), unroll added {actual}");
    }

    /// The last copy is the header alone; its kept instructions are charged
    /// too (a prior audit found them omitted).
    #[test]
    fn copies_cost_charges_the_last_header_copy() {
        let m = parse_module(
            r#"
decl @sink(i64) import nounwind
func @hdr(i64) -> i64 local {
block0(p: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  two = iconst.i64 2
  jump block1(z)
block1(i: i64):
  call @sink(i)
  c = icmp ult i, two
  brif c, block2, block3
block2:
  i2 = iadd i, one
  jump block1(i2)
block3:
  return z
}
"#,
        )
        .unwrap();
        verify_module(&m).unwrap();
        let f = m.body(m.decls.func_by_name("hdr").unwrap()).unwrap();
        let lim = crate::unroll::limits(OptLevel::O3);
        let unrolled = crate::unroll::copies_cost(f, &m.decls, OptLevel::O3, &lim, inst_cost);
        let charged = unrolled_cost(&unrolled, |_| true);
        let mut work = f.clone();
        let before = inline_cost(&work);
        crate::unroll::run(&mut work, &PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None });
        forge_ir::verify::verify_function(&work, Some(&m.decls)).unwrap();
        let actual = inline_cost(&work) - before;
        assert!(charged >= actual, "charged {charged} ({unrolled:?}), unroll added {actual}");
    }

    #[test]
    fn weak_functions_are_not_inlined_and_data_alias_targets_stay_alive() {
        let src = r#"
data @impl_val local rodata align 8 = "\05\00\00\00\00\00\00\00"
data_alias @eii_static weak @impl_val
func @eii_default() -> i64 weak {
block0:
  v0 = iconst.i64 42
  return v0
}
func @caller() -> i64 export {
block0:
  v0 = call @eii_default()
  return v0
}
"#;
        let mut m = parse_module(src).unwrap();
        crate::optimize_module(&mut m, OptLevel::O2);
        verify_module(&m).unwrap();
        // Weak function must remain called out-of-line so a strong definition
        // from another object can override it at link time.
        assert!(calls(&m, "caller", "eii_default"), "weak callee must not be inlined:\n{m}");
        // Local target of an exported/weak data alias must not be stripped.
        assert!(m.decls.data_by_name("impl_val").is_some(), "data alias target was stripped:\n{m}");
        assert_eq!(m.decls.data_aliases.len(), 1);
    }

    #[test]
    fn reopens_feature_blocked_calls_across_nested_helpers() {
        // Multi-level `caller_avx2 [avx2] -> helper1 [none] -> helper2 [none] ->
        // intrinsic_eq [avx2]` with 32-byte sret/byref stack slots and multiple
        // call sites. `intrinsic_eq` is blocked when optimizing `helper2`/`helper1`,
        // must reopen and inline completely into `caller_avx2` (with 0 calls and
        // 0 intermediate stack loads/stores), while `caller_plain` (without `avx2`)
        // must still refuse to inline `intrinsic_eq`.
        let src = r#"
func @intrinsic_eq(i64, i64, i64) local inlinehint target_features "avx2" {
  ss0 = slot 32 align 32
  ss1 = slot 32 align 32
block0(sret: i64, a: i64, b: i64):
  pa = stack_addr ss0
  pb = stack_addr ss1
  a0 = load.i64 notrap a
  store notrap a0, pa
  a1 = load.i64 notrap a+8
  store notrap a1, pa+8
  a2 = load.i64 notrap a+16
  store notrap a2, pa+16
  a3 = load.i64 notrap a+24
  store notrap a3, pa+24
  b0 = load.i64 notrap b
  store notrap b0, pb
  b1 = load.i64 notrap b+8
  store notrap b1, pb+8
  b2 = load.i64 notrap b+16
  store notrap b2, pb+16
  b3 = load.i64 notrap b+24
  store notrap b3, pb+24
  va = load.v256 notrap pa
  vb = load.v256 notrap pb
  eq = vicmp.i8x32 eq va, vb
  store notrap eq, sret
  return
}
func @helper2(i64, i64, i64) local alwaysinline {
  ss0 = slot 32 align 32
  ss1 = slot 32 align 32
block0(sret: i64, a: i64, b: i64):
  t0 = stack_addr ss0
  t1 = stack_addr ss1
  call @intrinsic_eq(t0, a, b)
  call @intrinsic_eq(t1, t0, b)
  call @intrinsic_eq(sret, t1, a)
  return
}
func @helper1(i64, i64, i64) local alwaysinline {
  ss0 = slot 32 align 32
block0(sret: i64, a: i64, b: i64):
  tmp = stack_addr ss0
  call @helper2(tmp, a, b)
  call @helper2(sret, tmp, b)
  return
}
func @caller_avx2(v256, v256) -> v256 export target_features "avx2" {
  ss0 = slot 32 align 32
  ss1 = slot 32 align 32
  ss2 = slot 32 align 32
block0(x: v256, y: v256):
  px = stack_addr ss0
  py = stack_addr ss1
  pr = stack_addr ss2
  store notrap x, px
  store notrap y, py
  call @helper1(pr, px, py)
  res = load.v256 notrap pr
  return res
}
func @caller_plain(v256, v256) -> v256 export {
  ss0 = slot 32 align 32
  ss1 = slot 32 align 32
  ss2 = slot 32 align 32
block0(x: v256, y: v256):
  px = stack_addr ss0
  py = stack_addr ss1
  pr = stack_addr ss2
  store notrap x, px
  store notrap y, py
  call @helper1(pr, px, py)
  res = load.v256 notrap pr
  return res
}
"#;
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let va = forge_interp::Val::v256(0x0102_0304_0506_0708_090a_0b0c_0d0e_0f10, 0x1112_1314_1516_1718_191a_1b1c_1d1e_1f20);
        let vb = forge_interp::Val::v256(0x0102_0004_0506_0008_090a_000c_0d0e_0010, 0x1112_0014_1516_0018_191a_001c_1d1e_0020);
        let avx2_id = orig.decls.func_by_name("caller_avx2").unwrap();
        let plain_id = orig.decls.func_by_name("caller_plain").unwrap();
        let expected_avx2 = forge_interp::run_outcome(&orig, avx2_id, &[va, vb], 10_000);
        let expected_plain = forge_interp::run_outcome(&orig, plain_id, &[va, vb], 10_000);
        for level in [OptLevel::O1, OptLevel::O2, OptLevel::O3] {
            let mut opt = orig.clone();
            crate::optimize_module(&mut opt, level);
            verify_module(&opt).unwrap();
            let f_avx2 = opt.body(opt.decls.func_by_name("caller_avx2").unwrap()).unwrap();
            let avx2_calls: usize = f_avx2.layout_insts().filter(|&(_, i)| matches!(f_avx2.inst(i), InstData::Call { .. })).count();
            assert_eq!(avx2_calls, 0, "caller_avx2 must inline all nested feature-blocked calls at {level:?}:\n{f_avx2}");
            let avx2_mem: usize = f_avx2.layout_insts().filter(|&(_, i)| matches!(f_avx2.inst(i), InstData::Load { .. } | InstData::Store { .. })).count();
            assert_eq!(avx2_mem, 0, "caller_avx2 must promote all sret/byref V256 slots at {level:?}:\n{f_avx2}");
            assert!(
                calls(&opt, "caller_plain", "intrinsic_eq"),
                "caller_plain without avx2 must NOT inline avx2 intrinsic at {level:?}:\n{opt}"
            );
            forge_interp::check_refines(&expected_avx2, &forge_interp::run_outcome(&opt, avx2_id, &[va, vb], 10_000)).unwrap();
            forge_interp::check_refines(&expected_plain, &forge_interp::run_outcome(&opt, plain_id, &[va, vb], 10_000)).unwrap();
        }
    }

    #[test]
    fn reopens_feature_blocked_calls_multi_tier_feature_ladder() {
        // Multi-tier ladder: caller [avx,fma] -> h1 [none] -> h2 [avx] -> fma_op [avx,fma].
        // A caller with only [avx] must inline h1 and h2 but keep fma_op out-of-line.
        let src = r#"
func @fma_op(v256, v256) -> v256 local inlinehint target_features "avx,fma" {
block0(a: v256, b: v256):
  c = vfadd.f64x4 a, b
  d = vfmul.f64x4 c, a
  return d
}
func @h2(v256, v256) -> v256 local alwaysinline target_features "avx" {
block0(a: v256, b: v256):
  x = call @fma_op(a, b)
  y = call @fma_op(x, b)
  return y
}
func @h1(v256, v256) -> v256 local alwaysinline {
block0(a: v256, b: v256):
  r = call @h2(a, b)
  return r
}
func @caller_fma(v256, v256) -> v256 export target_features "avx,fma" {
block0(a: v256, b: v256):
  r = call @h1(a, b)
  return r
}
func @caller_avx_only(v256, v256) -> v256 export target_features "avx" {
block0(a: v256, b: v256):
  r = call @h1(a, b)
  return r
}
"#;
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let mut opt = orig.clone();
        crate::optimize_module(&mut opt, OptLevel::O2);
        verify_module(&opt).unwrap();
        let f_fma = opt.body(opt.decls.func_by_name("caller_fma").unwrap()).unwrap();
        assert_eq!(
            f_fma.layout_insts().filter(|&(_, i)| matches!(f_fma.inst(i), InstData::Call { .. })).count(),
            0,
            "caller_fma must inline h1 -> h2 -> fma_op:\n{f_fma}"
        );
        assert!(!calls(&opt, "caller_avx_only", "h1"), "caller_avx_only must inline h1:\n{opt}");
        assert!(!calls(&opt, "caller_avx_only", "h2"), "caller_avx_only must inline h2:\n{opt}");
        assert!(calls(&opt, "caller_avx_only", "fma_op"), "caller_avx_only must NOT inline fma_op:\n{opt}");
    }

    #[test]
    fn defers_wide_slot_sroa_in_feature_blocked_helper_for_v256_loop() {
        // Generic `#[inline(always)]` helper without target_features carrying a
        // 32-byte accumulator across a loop via 4x i64 copies into a feature-
        // gated `avx2` callee (mirrors `matrixmultiply::kernel_x86_avx` and
        // `memchr::One::find_raw`). Standalone early passes must NOT split the
        // 32-byte slot into 4x i64 loop phis so that `caller_avx2` promotes it
        // cleanly into a single `v256` loop-carried block parameter.
        let src = r#"
func @avx_add(i64, i64, i64) local inlinehint target_features "avx2" {
  ss0 = slot 32 align 32
  ss1 = slot 32 align 32
block0(sret: i64, a: i64, b: i64):
  pa = stack_addr ss0
  pb = stack_addr ss1
  a0 = load.i64 notrap a
  store notrap a0, pa
  a1 = load.i64 notrap a+8
  store notrap a1, pa+8
  a2 = load.i64 notrap a+16
  store notrap a2, pa+16
  a3 = load.i64 notrap a+24
  store notrap a3, pa+24
  b0 = load.i64 notrap b
  store notrap b0, pb
  b1 = load.i64 notrap b+8
  store notrap b1, pb+8
  b2 = load.i64 notrap b+16
  store notrap b2, pb+16
  b3 = load.i64 notrap b+24
  store notrap b3, pb+24
  va = load.v256 notrap pa
  vb = load.v256 notrap pb
  s = viadd.i64x4 va, vb
  store notrap s, sret
  return
}
func @loop_helper(i64, i64, i64, i64) local alwaysinline {
  ss0 = slot 32 align 32
  ss1 = slot 32 align 32
  ss2 = slot 32 align 32
  ss3 = slot 32 align 32
block0(sret: i64, init: i64, step: i64, n: i64):
  acc = stack_addr ss0
  needle = stack_addr ss1
  arg_a = stack_addr ss2
  tmp = stack_addr ss3
  i0 = load.i64 notrap init
  store notrap i0, acc
  i1 = load.i64 notrap init+8
  store notrap i1, acc+8
  i2 = load.i64 notrap init+16
  store notrap i2, acc+16
  i3 = load.i64 notrap init+24
  store notrap i3, acc+24
  s0 = load.i64 notrap step
  store notrap s0, needle
  s1 = load.i64 notrap step+8
  store notrap s1, needle+8
  s2 = load.i64 notrap step+16
  store notrap s2, needle+16
  s3 = load.i64 notrap step+24
  store notrap s3, needle+24
  z = iconst.i64 0
  jump block1(z)
block1(k: i64):
  c = icmp slt k, n
  brif c, block2, block3
block2:
  x0 = load.i64 notrap acc
  store notrap x0, arg_a
  x1 = load.i64 notrap acc+8
  store notrap x1, arg_a+8
  x2 = load.i64 notrap acc+16
  store notrap x2, arg_a+16
  x3 = load.i64 notrap acc+24
  store notrap x3, arg_a+24
  call @avx_add(tmp, arg_a, needle)
  r0 = load.i64 notrap tmp
  store notrap r0, acc
  r1 = load.i64 notrap tmp+8
  store notrap r1, acc+8
  r2 = load.i64 notrap tmp+16
  store notrap r2, acc+16
  r3 = load.i64 notrap tmp+24
  store notrap r3, acc+24
  one = iconst.i64 1
  kn = iadd k, one
  jump block1(kn)
block3:
  o0 = load.i64 notrap acc
  store notrap o0, sret
  o1 = load.i64 notrap acc+8
  store notrap o1, sret+8
  o2 = load.i64 notrap acc+16
  store notrap o2, sret+16
  o3 = load.i64 notrap acc+24
  store notrap o3, sret+24
  return
}
func @caller_avx2(v256, v256, i64) -> v256 export target_features "avx2" {
  ss0 = slot 32 align 32
  ss1 = slot 32 align 32
  ss2 = slot 32 align 32
block0(x: v256, y: v256, n: i64):
  px = stack_addr ss0
  py = stack_addr ss1
  pr = stack_addr ss2
  store notrap x, px
  store notrap y, py
  call @loop_helper(pr, px, py, n)
  res = load.v256 notrap pr
  return res
}
func @caller_plain(v256, v256, i64) -> v256 export {
  ss0 = slot 32 align 32
  ss1 = slot 32 align 32
  ss2 = slot 32 align 32
block0(x: v256, y: v256, n: i64):
  px = stack_addr ss0
  py = stack_addr ss1
  pr = stack_addr ss2
  store notrap x, px
  store notrap y, py
  call @loop_helper(pr, px, py, n)
  res = load.v256 notrap pr
  return res
}
"#;
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let vx = forge_interp::Val::v256(0x0000_0001_0000_0002, 0x0000_0003_0000_0004);
        let vy = forge_interp::Val::v256(0x0000_0010_0000_0020, 0x0000_0030_0000_0040);
        let n = forge_interp::Val::i64(5);
        let avx2_id = orig.decls.func_by_name("caller_avx2").unwrap();
        let plain_id = orig.decls.func_by_name("caller_plain").unwrap();
        let expected_avx2 = forge_interp::run_outcome(&orig, avx2_id, &[vx, vy, n], 10_000);
        let expected_plain = forge_interp::run_outcome(&orig, plain_id, &[vx, vy, n], 10_000);
        for level in [OptLevel::O1, OptLevel::O2, OptLevel::O3] {
            let mut opt = orig.clone();
            crate::optimize_module(&mut opt, level);
            verify_module(&opt).unwrap();
            let f_avx2 = opt.body(opt.decls.func_by_name("caller_avx2").unwrap()).unwrap();
            let avx2_calls: usize = f_avx2
                .layout_insts()
                .filter(|&(_, i)| matches!(f_avx2.inst(i), InstData::Call { .. }))
                .count();
            assert_eq!(avx2_calls, 0, "caller_avx2 must inline loop_helper and avx_add at {level:?}:\n{f_avx2}");
            let avx2_mem: usize = f_avx2
                .layout_insts()
                .filter(|&(_, i)| matches!(f_avx2.inst(i), InstData::Load { .. } | InstData::Store { .. }))
                .count();
            assert_eq!(
                avx2_mem, 0,
                "caller_avx2 must promote loop accumulator and needle slots to V256 registers with 0 memory ops at {level:?}:\n{f_avx2}"
            );
            let has_v256_phi = f_avx2
                .layout
                .iter()
                .skip(1)
                .any(|&b| f_avx2.block_params(b).iter().any(|&p| f_avx2.value_type(p) == Type::V256));
            assert!(
                has_v256_phi,
                "caller_avx2 must carry accumulator in a V256 loop block param at {level:?}:\n{f_avx2}"
            );
            assert!(
                calls(&opt, "caller_plain", "avx_add"),
                "caller_plain must NOT inline avx_add at {level:?}:\n{opt}"
            );
            forge_interp::check_refines(&expected_avx2, &forge_interp::run_outcome(&opt, avx2_id, &[vx, vy, n], 10_000)).unwrap();
            forge_interp::check_refines(&expected_plain, &forge_interp::run_outcome(&opt, plain_id, &[vx, vy, n], 10_000)).unwrap();
        }
    }

    #[test]
    fn feature_leaf_inlines_pure_intrinsic_and_setr_over_max_size() {
        // 1) A `_mm256_broadcast_ps`-style wrapper calling the memory-reading
        //    backend intrinsic `__forge_x86_broadcastf128_256` must count as a
        //    SIMD feature_leaf and inline into a huge `avx` caller.
        // 2) A ~30-inst `inlinehint` `_mm256_setr_ps`-style wrapper (cost >
        //    TINY_MAX = 24 and > REPEAT_NOLOOP_COST = 24) must inline all
        //    repeated call sites in a huge `avx` caller.
        // 3) A non-SIMD scalar leaf with `target_features "avx"` and cost ~30
        //    must NOT get `feature_leaf` exemption past `REPEAT_MAX`.
        let mut src = String::from(
            r#"
decl @__forge_x86_broadcastf128_256(i64) -> v256 import nounwind
func @broadcast_wrap(i64) -> v256 local inlinehint target_features "avx" {
block0(p: i64):
  v = call @__forge_x86_broadcastf128_256(p)
  return v
}
func @setr_wrap(i64 sret, f32, f32, f32, f32, f32, f32, f32, f32) local inlinehint target_features "avx" {
  deref_args 0 32
  noalias_args 0
block0(sret: i64, f0: f32, f1: f32, f2: f32, f3: f32, f4: f32, f5: f32, f6: f32, f7: f32):
  s32 = iconst.i64 32
  b0 = bitcast.i32 f0
  u0 = uext.i64 b0
  b1 = bitcast.i32 f1
  u1 = uext.i64 b1
  h1 = ishl u1, s32
  w0 = bor u0, h1
  b2 = bitcast.i32 f2
  u2 = uext.i64 b2
  b3 = bitcast.i32 f3
  u3 = uext.i64 b3
  h3 = ishl u3, s32
  w1 = bor u2, h3
  b4 = bitcast.i32 f4
  u4 = uext.i64 b4
  b5 = bitcast.i32 f5
  u5 = uext.i64 b5
  h5 = ishl u5, s32
  w2 = bor u4, h5
  b6 = bitcast.i32 f6
  u6 = uext.i64 b6
  b7 = bitcast.i32 f7
  u7 = uext.i64 b7
  h7 = ishl u7, s32
  w3 = bor u6, h7
  store notrap w0, sret
  store notrap w1, sret+8
  store notrap w2, sret+16
  store notrap w3, sret+24
  return
}
"#,
        );
        src.push_str(
            r#"
func @scalar_leaf(i64, i64) -> i64 local inlinehint target_features "avx" {
block0(a: i64, b: i64):
"#,
        );
        let mut sprev = String::from("a");
        for k in 0..28 {
            let next = format!("s{k}");
            src.push_str(&format!("  {next} = iadd {sprev}, b\n"));
            sprev = next;
        }
        src.push_str(&format!("  return {sprev}\n}}\n"));

        // Make the caller exceed `max_size` with a large padding chain.
        src.push_str(
            r#"
func @big_avx_caller(i64, f32, i64) -> v256 export target_features "avx" {
  ss0 = slot 32 align 32
  ss1 = slot 32 align 32
  ss2 = slot 32 align 32
  ss3 = slot 32 align 32
block0(p: i64, f: f32, k: i64):
  p0 = stack_addr ss0
  p1 = stack_addr ss1
  p2 = stack_addr ss2
  p3 = stack_addr ss3
  b0 = call @broadcast_wrap(p)
  b1 = call @broadcast_wrap(p)
  b2 = call @broadcast_wrap(p)
  b3 = call @broadcast_wrap(p)
  call @setr_wrap(p0, f, f, f, f, f, f, f, f)
  call @setr_wrap(p1, f, f, f, f, f, f, f, f)
  call @setr_wrap(p2, f, f, f, f, f, f, f, f)
  call @setr_wrap(p3, f, f, f, f, f, f, f, f)
  v0 = load.v256 notrap p0
  v1 = load.v256 notrap p1
  v2 = load.v256 notrap p2
  v3 = load.v256 notrap p3
  r0 = vfadd.f32x8 b0, v0
  r1 = vfadd.f32x8 b1, v1
  r2 = vfadd.f32x8 b2, v2
  r3 = vfadd.f32x8 b3, v3
  rr0 = vfadd.f32x8 r0, r1
  rr1 = vfadd.f32x8 r2, r3
  t0 = call @scalar_leaf(k, k)
  t1 = call @scalar_leaf(t0, k)
  t2 = call @scalar_leaf(t1, k)
  t3 = call @scalar_leaf(t2, k)
"#,
        );
        let mut pad = String::from("t3");
        for k in 0..1800 {
            let next = format!("pad{k}");
            src.push_str(&format!("  {next} = iadd {pad}, k\n"));
            pad = next;
        }
        src.push_str(&format!(
            "  z = iconst.i64 0\n  c = icmp eq {pad}, z\n  brif c, block1, block2\nblock1:\n  return rr0\nblock2:\n  return rr1\n}}\n"
        ));

        let orig = parse_module(&src).unwrap();
        verify_module(&orig).unwrap();
        for level in [OptLevel::O2, OptLevel::O3] {
            let mut opt = orig.clone();
            crate::optimize_module(&mut opt, level);
            verify_module(&opt).unwrap();
            assert!(
                !calls(&opt, "big_avx_caller", "broadcast_wrap"),
                "broadcast_wrap must inline into big_avx_caller at {level:?}"
            );
            assert!(
                !calls(&opt, "big_avx_caller", "setr_wrap"),
                "setr_wrap (all 4 sites, cost > TINY_MAX) must inline into big_avx_caller at {level:?}"
            );
            assert!(
                calls(&opt, "big_avx_caller", "scalar_leaf"),
                "non-SIMD scalar_leaf must NOT bypass REPEAT_MAX/max_size as feature_leaf at {level:?}"
            );
        }
    }

    #[test]
    fn feature_leaf_inlines_32byte_memop_storeu_wrapper() {
        // Under default SysV ABI, `_mm256_storeu_si256(dst, src)` lowers either
        // to `memcpy dst, src, 32` OR to 4x `load.i64` + 4x `store.i64` from a
        // 32-byte `byref` param (no `V256` type, `StructReturn`, or backend
        // intrinsic). Both forms must inline past caller size and repeat caps
        // into a huge `avx` caller.
        let mut src = String::from(
            r#"
func @storeu_memop_wrap(i64, i64) local inlinehint target_features "avx" {
block0(dst: i64, src: i64):
  n = iconst.i64 32
  memcpy dst, src, n
  return
}
func @storeu_byref_wrap(i64, i64 byref) local inlinehint target_features "avx" {
  deref_args 1 32
  noalias_args 1
block0(dst: i64, src: i64):
  w0 = load.i64 notrap aligned src
  w1 = load.i64 notrap aligned src+8
  w2 = load.i64 notrap aligned src+16
  w3 = load.i64 notrap aligned src+24
  store notrap w0, dst
  store notrap w1, dst+8
  store notrap w2, dst+16
  store notrap w3, dst+24
  return
}
func @big_avx_store_caller(i64, v256, i64) -> i64 export target_features "avx" {
  ss0 = slot 32 align 32
block0(out: i64, v: v256, k: i64):
  p0 = stack_addr ss0
  store notrap v, p0
  call @storeu_memop_wrap(out, p0)
  o1 = iconst.i64 32
  p1 = iadd out, o1
  call @storeu_memop_wrap(p1, p0)
  o2 = iconst.i64 64
  p2 = iadd out, o2
  call @storeu_memop_wrap(p2, p0)
  o3 = iconst.i64 96
  p3 = iadd out, o3
  call @storeu_memop_wrap(p3, p0)
  o4 = iconst.i64 128
  p4 = iadd out, o4
  call @storeu_byref_wrap(p4, p0)
  o5 = iconst.i64 160
  p5 = iadd out, o5
  call @storeu_byref_wrap(p5, p0)
  o6 = iconst.i64 192
  p6 = iadd out, o6
  call @storeu_byref_wrap(p6, p0)
  o7 = iconst.i64 224
  p7 = iadd out, o7
  call @storeu_byref_wrap(p7, p0)
"#,
        );
        let mut pad = String::from("k");
        for i in 0..1800 {
            let next = format!("pad{i}");
            src.push_str(&format!("  {next} = iadd {pad}, k\n"));
            pad = next;
        }
        src.push_str(&format!("  return {pad}\n}}\n"));

        let orig = parse_module(&src).unwrap();
        verify_module(&orig).unwrap();
        for level in [OptLevel::O2, OptLevel::O3] {
            let mut opt = orig.clone();
            crate::optimize_module(&mut opt, level);
            verify_module(&opt).unwrap();
            assert!(
                !calls(&opt, "big_avx_store_caller", "storeu_memop_wrap"),
                "32-byte MemOp::Copy storeu_memop_wrap must inline into big_avx_store_caller at {level:?}"
            );
            assert!(
                !calls(&opt, "big_avx_store_caller", "storeu_byref_wrap"),
                "32-byte byref storeu_byref_wrap must inline into big_avx_store_caller at {level:?}"
            );
        }
    }

    #[test]
    fn v128_only_leaf_under_all_avx2_does_not_bypass_inline_caps() {
        // Under `-Ctarget-cpu=x86-64-v3`, every function carries `avx2,fma`
        // `target_features`. A plain scalar leaf that happens to include an
        // incidental 16-byte `load.v128`/`store.v128` copy must NOT bypass
        // `REPEAT_MAX`/`max_size` as a SIMD `feature_leaf`.
        // Likewise, a looping `target_features` leaf (<= 4 blocks) must not
        // inline via `tiny_callees`'s `feature_leaf` path.
        let mut src = String::from(
            r#"
func @v128_scalar_leaf(i64, i64, i64) -> i64 local inlinehint target_features "avx2,fma" {
block0(dst: i64, src: i64, a: i64):
  tmp = load.v128 notrap src
  store notrap tmp, dst
"#,
        );
        let mut prev = String::from("a");
        for k in 0..28 {
            let next = format!("s{k}");
            src.push_str(&format!("  {next} = iadd {prev}, a\n"));
            prev = next;
        }
        src.push_str(&format!("  return {prev}\n}}\n"));

        src.push_str(
            r#"
func @looping_v256_leaf(v256, v256, i64) -> v256 local inlinehint target_features "avx2,fma" {
block0(v: v256, w: v256, n: i64):
  jump block1(v, n)
block1(acc: v256, i: i64):
  z = iconst.i64 0
  done = icmp eq i, z
  brif done, block3, block2
block2:
  one = iconst.i64 1
  ni = isub i, one
"#,
        );
        let mut lprev = String::from("acc");
        for k in 0..32 {
            let next = format!("lv{k}");
            let (op, rhs) = if k % 2 == 0 { ("viadd.i32x8", "v") } else { ("vbxor.i64x4", "w") };
            src.push_str(&format!("  {next} = {op} {lprev}, {rhs}\n"));
            lprev = next;
        }
        src.push_str(&format!(
            "  jump block1({lprev}, ni)\nblock3:\n  return acc\n}}\n"
        ));

        src.push_str(
            r#"
func @big_v3_caller(i64, i64, i64, v256, v256) -> v256 export target_features "avx2,fma" {
block0(dst: i64, src: i64, k: i64, v: v256, w: v256):
  t0 = call @v128_scalar_leaf(dst, src, k)
  t1 = call @v128_scalar_leaf(dst, src, t0)
  t2 = call @v128_scalar_leaf(dst, src, t1)
  t3 = call @v128_scalar_leaf(dst, src, t2)
  r0 = call @looping_v256_leaf(v, w, t3)
  r1 = call @looping_v256_leaf(r0, w, k)
  r2 = call @looping_v256_leaf(r1, w, t0)
  r3 = call @looping_v256_leaf(r2, w, t1)
"#,
        );
        let mut pad = String::from("t3");
        for i in 0..1800 {
            let next = format!("pad{i}");
            src.push_str(&format!("  {next} = iadd {pad}, k\n"));
            pad = next;
        }
        src.push_str(&format!(
            "  z = iconst.i64 0\n  c = icmp eq {pad}, z\n  brif c, block1, block2\nblock1:\n  return r2\nblock2:\n  return r3\n}}\n"
        ));

        let orig = parse_module(&src).unwrap();
        verify_module(&orig).unwrap();
        for level in [OptLevel::O2, OptLevel::O3] {
            let mut opt = orig.clone();
            crate::optimize_module(&mut opt, level);
            verify_module(&opt).unwrap();
            assert!(
                calls(&opt, "big_v3_caller", "v128_scalar_leaf"),
                "incidental V128-only leaf must NOT bypass REPEAT_MAX/max_size as feature_leaf at {level:?}"
            );
            assert!(
                calls(&opt, "big_v3_caller", "looping_v256_leaf"),
                "looping target_features leaf must NOT inline as feature_leaf at {level:?}"
            );
        }
    }

    /// A leaf of scalar work under `-Ctarget-cpu=x86-64-v3` that compares the
    /// 32 bytes at `p` and `q` as the frontend's `raw_eq` does (`vector_eq`):
    /// two `v128` compares, a `vband`, and `reduce` to a scalar
    /// (`vbitmask.i8x16` on x86-64, `vreduce_umin.i32x4` on AArch64).
    fn eq32_leaf(name: &str, reduce: &str) -> String {
        let mut s = format!(
            "func @{name}(i64, i64, i64) -> i64 local inlinehint target_features \"avx2,fma\" {{\nblock0(p: i64, q: i64, a: i64):\n  a0 = load.v128 notrap p\n  b0 = load.v128 notrap q\n  a1 = load.v128 notrap p+16\n  b1 = load.v128 notrap q+16\n  e0 = vicmp.i8x16 eq a0, b0\n  e1 = vicmp.i8x16 eq a1, b1\n  e = vband.i8x16 e0, e1\n  m = {reduce} e\n  mm = uext.i64 m\n"
        );
        let mut prev = String::from("mm");
        for k in 0..24 {
            writeln!(s, "  s{k} = iadd {prev}, a").unwrap();
            prev = format!("s{k}");
        }
        writeln!(s, "  return {prev}\n}}").unwrap();
        s
    }

    #[test]
    fn v128_compare_to_mask_leaf_under_all_avx2_does_not_bypass_inline_caps() {
        // Under `-Ctarget-cpu=x86-64-v3`, every function carries
        // `target_features`, and `[u8; 32] == [u8; 32]` compares on `v128`
        // lanes. Lanes only reduced to a scalar are not SIMD work: such a
        // leaf answers to `REPEAT_MAX` and `max_size` like any other, where
        // a kernel that makes a vector of its lanes is a SIMD leaf (see
        // `v128_lane_kernel_is_a_simd_leaf`).
        let mut src = eq32_leaf("eq32_x86", "vbitmask.i8x16");
        src.push_str(&eq32_leaf("eq32_arm64", "vreduce_umin.i32x4"));
        src.push_str(&alignr128_kernel("alignr128", AVX2_FEATURES));
        src.push_str(
            "func @big_v3_caller(i64, i64, i64) -> i64 export target_features \"avx2,fma\" {\nblock0(p: i64, q: i64, k: i64):\n",
        );
        let mut prev = String::from("k");
        for (i, leaf) in ["eq32_x86", "eq32_arm64"].iter().flat_map(|l| [l; 6]).enumerate() {
            writeln!(src, "  t{i} = call @{leaf}(p, q, {prev})").unwrap();
            prev = format!("t{i}");
        }
        // Past the caller's size limit.
        for i in 0..1800 {
            writeln!(src, "  pad{i} = iadd {prev}, k").unwrap();
            prev = format!("pad{i}");
        }
        writeln!(src, "  return {prev}\n}}").unwrap();
        let orig = parse_module(&src).unwrap();
        verify_module(&orig).unwrap();
        for (name, simd) in [("eq32_x86", false), ("eq32_arm64", false), ("alignr128", true)] {
            let b = orig.body(orig.decls.func_by_name(name).unwrap()).unwrap();
            assert_eq!(has_simd_or_intrinsic(b, &orig.decls), simd, "{name} must {}count as SIMD work", if simd { "" } else { "not " });
        }
        for leaf in ["eq32_x86", "eq32_arm64"] {
            let b = orig.body(orig.decls.func_by_name(leaf).unwrap()).unwrap();
            assert!(inline_cost(b) <= FEATURE_LEAF_MAX, "{leaf} must be small enough for a feature leaf");
        }
        for level in [OptLevel::O1, OptLevel::O2, OptLevel::O3] {
            let mut opt = orig.clone();
            crate::optimize_module(&mut opt, level);
            verify_module(&opt).unwrap();
            for leaf in ["eq32_x86", "eq32_arm64"] {
                assert!(calls(&opt, "big_v3_caller", leaf), "{leaf} must NOT bypass REPEAT_MAX/max_size as a feature leaf at {level:?}");
            }
        }
    }

    /// The target features of `#[target_feature(enable = "avx2")]`,
    /// `"avx"` and `"sse4.2"` past the x86-64 baseline, as the frontend
    /// records them: rustc's `asm_target_features`, which closes each set
    /// under the features it implies.
    const AVX2_FEATURES: &str = "avx,avx2,sse3,sse4.1,sse4.2,ssse3";
    const AVX_FEATURES: &str = "avx,sse3,sse4.1,sse4.2,ssse3";
    const FMA_FEATURES: &str = "avx,fma,sse3,sse4.1,sse4.2,ssse3";
    const SSE42_FEATURES: &str = "sse3,sse4.1,sse4.2,ssse3";

    /// A `fearless_simd`-style `alignr` kernel: an `#[inline]`
    /// `#[target_feature]` function that matches on a shift its callers
    /// know, with a different vector operation chain in each of 16 arms.
    fn alignr_kernel(name: &str, features: &str) -> String {
        alignr_kernel_of(name, features, 16)
    }

    /// [`alignr_kernel`] with `arms` arms, each 16 past the first one more
    /// operation long.
    fn alignr_kernel_of(name: &str, features: &str, arms: usize) -> String {
        const OPS: [&str; 4] = ["viadd.i32x8", "vbxor.i64x4", "vimul.i32x8", "viadd.i8x32"];
        let cases: Vec<String> = (0..arms).map(|k| format!("{k}: block{}", k + 1)).collect();
        let mut s = format!(
            "func @{name}(v256, v256, i64) -> v256 local inlinehint target_features \"{features}\" {{\nblock0(a: v256, b: v256, shift: i64):\n  switch shift, block{} [{}]\n",
            arms + 1,
            cases.join(", ")
        );
        for k in 0..arms {
            let (x, y) = if k / 4 % 2 == 0 { ("a", "b") } else { ("b", "a") };
            let z = if k / 8 % 2 == 0 { "b" } else { "a" };
            writeln!(s, "block{}:", k + 1).unwrap();
            writeln!(s, "  t{k}a = {} {x}, {y}", OPS[k % 4]).unwrap();
            writeln!(s, "  t{k}b = {} t{k}a, {y}", OPS[(k + 1) % 4]).unwrap();
            writeln!(s, "  t{k}c = {} t{k}b, {z}", OPS[(k + 2) % 4]).unwrap();
            let mut last = format!("t{k}d");
            writeln!(s, "  {last} = {} t{k}c, t{k}a", OPS[(k + 3) % 4]).unwrap();
            for j in 0..k / 16 {
                writeln!(s, "  t{k}e{j} = {} {last}, {x}", OPS[(k + j) % 4]).unwrap();
                last = format!("t{k}e{j}");
            }
            writeln!(s, "  return {last}").unwrap();
        }
        writeln!(s, "block{}:\n  return a\n}}", arms + 1).unwrap();
        s
    }

    /// A `fearless_simd`-style `alignr` kernel on `v128`s: one shuffle per
    /// arm, as `dyn_alignr_128` is once `_mm_alignr_epi8` is inlined.
    fn alignr128_kernel(name: &str, features: &str) -> String {
        let cases: Vec<String> = (0..16).map(|k| format!("{k}: block{}", k + 1)).collect();
        let mut s = format!(
            "func @{name}(v128, v128, i64) -> v128 local inlinehint target_features \"{features}\" {{\nblock0(a: v128, b: v128, shift: i64):\n  switch shift, block17 [{}]\n",
            cases.join(", ")
        );
        for k in 0..16 {
            let idx: Vec<String> = (k..k + 16).map(|i| i.to_string()).collect();
            writeln!(s, "block{}:\n  t{k} = shuffle b, a, [{}]\n  return t{k}", k + 1, idx.join(", ")).unwrap();
        }
        s.push_str("block17:\n  return a\n}\n");
        s
    }

    /// `kernel` (of `ty` vectors and a shift) behind `fearless_simd`'s
    /// layers: `#[inline(always)]` `slide` methods that know the shift, a
    /// large `#[inline(always)]` `run_strips` that calls them, and its
    /// `vectorize_*` dispatch for `avx2`, `sse4.2` and the baseline.
    fn simd_dispatch(kernel: &str, ty: &str) -> String {
        let mut src = String::new();
        for (name, shift) in [("slide1", 4), ("slide7", 12)] {
            writeln!(
                src,
                "func @{name}({ty}, {ty}) -> {ty} local alwaysinline {{\nblock0(a: {ty}, b: {ty}):\n  s = iconst.i64 {shift}\n  r = call @{kernel}(a, b, s)\n  return r\n}}"
            )
            .unwrap();
        }
        writeln!(
            src,
            "func @run_strips(i64, {ty}, {ty}) -> {ty} local alwaysinline {{\nblock0(n: i64, a: {ty}, b: {ty}):\n  r0 = call @slide1(a, b)\n  r1 = call @slide7(r0, b)\n  r2 = call @slide1(r1, a)\n  r3 = call @slide7(r2, a)"
        )
        .unwrap();
        // Past the size limit of the `vectorize_*` that takes it.
        let mut pad = String::from("n");
        for k in 0..3200 {
            let next = format!("pad{k}");
            writeln!(src, "  {next} = iadd {pad}, n").unwrap();
            pad = next;
        }
        writeln!(src, "  z = iconst.i64 0\n  c = icmp eq {pad}, z\n  brif c, block1, block2\nblock1:\n  return r3\nblock2:\n  return r2\n}}").unwrap();
        for (name, features) in [("vectorize_avx2", Some(AVX2_FEATURES)), ("vectorize_sse4_2", Some(SSE42_FEATURES)), ("vectorize_fallback", None)] {
            let tf = features.map(|f| format!(" target_features \"{f}\"")).unwrap_or_default();
            writeln!(
                src,
                "func @{name}(i64, {ty}, {ty}) -> {ty} export{tf} {{\nblock0(n: i64, a: {ty}, b: {ty}):\n  r = call @run_strips(n, a, b)\n  return r\n}}"
            )
            .unwrap();
        }
        src
    }

    /// Optimizes [`simd_dispatch`] at O2 and O3: `vectorize_avx2` must take
    /// every call of `kernel`, the callers without `avx2` none, and each
    /// must compute what it did.
    fn check_simd_dispatch(src: &str, kernel: &str, args: &[forge_interp::Val]) {
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        for level in [OptLevel::O2, OptLevel::O3] {
            let mut opt = orig.clone();
            crate::optimize_module(&mut opt, level);
            verify_module(&opt).unwrap();
            assert!(!calls(&opt, "vectorize_avx2", kernel), "vectorize_avx2 must inline every {kernel} call at {level:?}:\n{opt}");
            assert!(calls(&opt, "vectorize_sse4_2", kernel), "an sse4.2 caller must not inline the avx2 {kernel} at {level:?}");
            assert!(calls(&opt, "vectorize_fallback", kernel), "a baseline caller must not inline the avx2 {kernel} at {level:?}");
            for name in ["vectorize_avx2", "vectorize_sse4_2", "vectorize_fallback"] {
                let expected = forge_interp::run_outcome(&orig, orig.decls.func_by_name(name).unwrap(), args, 100_000);
                let got = forge_interp::run_outcome(&opt, opt.decls.func_by_name(name).unwrap(), args, 100_000);
                forge_interp::check_refines(&expected, &got).unwrap();
            }
        }
    }

    #[test]
    fn feature_leaf_is_judged_by_what_constant_arguments_leave_of_it() {
        // `fearless_simd`'s `slide_f32x8::<N>` calls the `#[inline]`
        // `#[target_feature]` `cross_block_alignr_256x1` kernel with a
        // constant shift. Its 16 `alignr` arms cost more than
        // `FEATURE_LEAF_MAX`; the shift leaves one. `run_strips` grows its
        // `vectorize_avx2` past its size limit before the kernel calls it
        // carries are looked at again there: they must inline all the same.
        let mut src = alignr_kernel("alignr", AVX2_FEATURES);
        src.push_str(&simd_dispatch("alignr", "v256"));
        let m = parse_module(&src).unwrap();
        let cost = inline_cost(m.body(m.decls.func_by_name("alignr").unwrap()).unwrap());
        assert!(cost > FEATURE_LEAF_MAX, "the kernel must be too large for a feature leaf by itself");
        assert!(cost <= PRUNED_MAX * FEATURE_LEAF_MAX, "a call site may copy the whole kernel");
        for shift in [4, 12] {
            assert!(pruned(&src, "alignr", &[(2, shift)]) <= FEATURE_LEAF_MAX, "a known shift must leave a feature leaf");
        }
        let a = forge_interp::Val::v256(0x0102_0304_0506_0708_090a_0b0c_0d0e_0f10, 0x1112_1314_1516_1718_191a_1b1c_1d1e_1f20);
        let b = forge_interp::Val::v256(0x2122_2324_2526_2728_292a_2b2c_2d2e_2f30, 0x3132_3334_3536_3738_393a_3b3c_3d3e_3f40);
        check_simd_dispatch(&src, "alignr", &[forge_interp::Val::new(Type::I64, 3), a, b]);
    }

    #[test]
    fn feature_leaf_site_copies_at_most_pruned_max_leaves() {
        // A call site that knows the shift copies the whole kernel before
        // the shift prunes it: past `PRUNED_MAX` leaves of body, the arm it
        // leaves does not make the kernel a feature leaf there, and a caller
        // past its size limit keeps the call.
        let mut src = alignr_kernel_of("alignr", AVX2_FEATURES, 64);
        src.push_str(&simd_dispatch("alignr", "v256"));
        let m = parse_module(&src).unwrap();
        verify_module(&m).unwrap();
        assert!(inline_cost(m.body(m.decls.func_by_name("alignr").unwrap()).unwrap()) > PRUNED_MAX * FEATURE_LEAF_MAX, "the kernel must be too large to copy whole");
        for shift in [4, 12] {
            assert!(pruned(&src, "alignr", &[(2, shift)]) <= FEATURE_LEAF_MAX, "a known shift must leave a feature leaf");
        }
        for level in [OptLevel::O2, OptLevel::O3] {
            let mut opt = m.clone();
            crate::optimize_module(&mut opt, level);
            verify_module(&opt).unwrap();
            assert!(calls(&opt, "vectorize_avx2", "alignr"), "vectorize_avx2 must keep its calls of a kernel too large to copy at {level:?}");
        }
    }

    #[test]
    fn v128_lane_kernel_is_a_simd_leaf() {
        // `dyn_alignr_128`: a kernel that only shuffles `v128`s is SIMD
        // work, unlike a 16-byte copy (see
        // `v128_only_leaf_under_all_avx2_does_not_bypass_inline_caps`).
        let mut src = alignr128_kernel("alignr128", AVX2_FEATURES);
        src.push_str(&simd_dispatch("alignr128", "v128"));
        let a = forge_interp::Val::new(Type::V128, 0x0102_0304_0506_0708_090a_0b0c_0d0e_0f10);
        let b = forge_interp::Val::new(Type::V128, 0x2122_2324_2526_2728_292a_2b2c_2d2e_2f30);
        check_simd_dispatch(&src, "alignr128", &[forge_interp::Val::new(Type::I64, 3), a, b]);
    }

    #[test]
    fn nested_inline_always_simd_helpers_inline_only_into_callers_with_their_features() {
        // A caller with `avx2` takes callees that need what `avx2` implies
        // (`avx`, `sse4.2`) or `avx2` itself, through two levels of
        // `#[inline(always)]` wrappers without target features and a
        // kernel calling kernels. A caller without the features a callee
        // needs keeps the call: its instructions could fault there.
        let src = format!(
            r#"
func @sse42_op(v128, v128) -> v128 local inlinehint target_features "{SSE42_FEATURES}" {{
block0(a: v128, b: v128):
  c = viadd.i64x2 a, b
  return c
}}
func @avx_op(v256, v256) -> v256 local inlinehint target_features "{AVX_FEATURES}" {{
block0(a: v256, b: v256):
  c = vfadd.f64x4 a, b
  return c
}}
func @avx2_op(v256, v256) -> v256 local inlinehint target_features "{AVX2_FEATURES}" {{
block0(a: v256, b: v256):
  c = viadd.i32x8 a, b
  return c
}}
func @avx2_nested(v256, v256) -> v256 local inlinehint target_features "{AVX2_FEATURES}" {{
block0(a: v256, b: v256):
  x = call @avx_op(a, b)
  y = call @avx2_op(x, b)
  return y
}}
func @kernel_wrap(v256, v256) -> v256 local alwaysinline {{
block0(a: v256, b: v256):
  r = call @avx2_nested(a, b)
  return r
}}
func @slide_wrap(v256, v256) -> v256 local alwaysinline {{
block0(a: v256, b: v256):
  r = call @kernel_wrap(a, b)
  s = call @kernel_wrap(r, a)
  return s
}}
func @all(i64, v128, v128, v256, v256) -> v256 local alwaysinline {{
block0(p: i64, x: v128, y: v128, a: v256, b: v256):
  w = call @sse42_op(x, y)
  store notrap w, p
  c = call @avx_op(a, b)
  d = call @avx2_op(c, b)
  e = call @slide_wrap(d, a)
  return e
}}
"#
        );
        let mut src = src;
        for (name, features) in [
            ("caller_avx2", Some(AVX2_FEATURES)),
            ("caller_fma", Some(FMA_FEATURES)),
            ("caller_sse42", Some(SSE42_FEATURES)),
            ("caller_baseline", None),
        ] {
            let tf = features.map(|f| format!(" target_features \"{f}\"")).unwrap_or_default();
            writeln!(
                src,
                "func @{name}(i64, v128, v128, v256, v256) -> v256 export{tf} {{\nblock0(p: i64, x: v128, y: v128, a: v256, b: v256):\n  r = call @all(p, x, y, a, b)\n  return r\n}}"
            )
            .unwrap();
        }
        let orig = parse_module(&src).unwrap();
        verify_module(&orig).unwrap();
        let kernels = ["sse42_op", "avx_op", "avx2_op", "avx2_nested"];
        // What each caller may take: its features cover the callee's.
        let takes: [(&str, &[&str]); 4] = [
            ("caller_avx2", &kernels),
            ("caller_fma", &["sse42_op", "avx_op"]),
            ("caller_sse42", &["sse42_op"]),
            ("caller_baseline", &[]),
        ];
        for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2, OptLevel::O3] {
            let mut opt = orig.clone();
            crate::optimize_module(&mut opt, level);
            verify_module(&opt).unwrap();
            for (caller, inlined) in takes {
                for callee in kernels {
                    let kept = calls(&opt, caller, callee);
                    if !inlined.contains(&callee) {
                        assert!(kept, "{caller} must keep its call of {callee} at {level:?}:\n{opt}");
                    } else if level > OptLevel::O0 {
                        assert!(!kept, "{caller} must inline {callee} at {level:?}:\n{opt}");
                    }
                }
            }
        }
    }

    /// `pruned_cost` of `name` in `src` when its params `consts` are known.
    fn pruned(src: &str, name: &str, consts: &[(usize, u128)]) -> usize {
        let m = parse_module(src).unwrap();
        verify_module(&m).unwrap();
        pruned_cost(m.body(m.decls.func_by_name(name).unwrap()).unwrap(), consts, &m.decls, &[])
    }

    /// A carry of limb `i` of `z` into limb `i + 1`: 26 bits stay in an even
    /// limb and 25 in an odd one, which mixes its carry in another way.
    /// `i + 1` is checked against the ten limbs.
    const CARRY: &str = r#"func @carry(i64, i64) local {
block0(z: i64, i: i64):
  one = iconst.i64 1
  three = iconst.i64 3
  ten = iconst.i64 10
  n = iadd i, one
  ok = icmp ult n, ten
  brif ok, block1, block5
block1:
  ioff = ishl i, three
  ip = iadd z, ioff
  noff = ishl n, three
  np = iadd z, noff
  x = load.i64 notrap ip
  y = load.i64 notrap np
  par = band i, one
  brif par, block3, block2
block2:
  k26 = iconst.i64 26
  m26 = iconst.i64 67108863
  c26 = ushr x, k26
  s26 = iadd y, c26
  e1 = rotl s26, one
  e2 = bxor e1, x
  e3 = isub e2, y
  e4 = bor e3, c26
  store notrap e4, np
  l26 = band x, m26
  store notrap l26, ip
  return
block3:
  k25 = iconst.i64 25
  m25 = iconst.i64 33554431
  k19 = iconst.i64 19
  c25 = ushr x, k25
  w25 = imul c25, k19
  t25 = bxor y, w25
  s25 = iadd t25, c25
  o1 = rotr s25, three
  o2 = isub o1, x
  o3 = band o2, y
  o4 = iadd o3, w25
  store notrap o4, np
  l25 = band x, m25
  r25 = rotl l25, one
  store notrap r25, ip
  return
block5: cold
  trap 1
}
"#;

    #[test]
    fn pruned_cost_computes_the_integers_that_constants_decide() {
        let whole = {
            let m = parse_module(CARRY).unwrap();
            inline_cost(m.body(m.decls.func_by_name("carry").unwrap()).unwrap())
        };
        // Nothing known: every block, and both branches.
        assert_eq!(pruned(CARRY, "carry", &[]), whole);
        assert!(whole > REPEAT_NOLOOP_COST, "{whole}");
        // The limb pointer is not an index: nothing is decided.
        assert_eq!(pruned(CARRY, "carry", &[(0, 4096)]), whole);
        // An even limb: `i + 1 < 10` and `i & 1` are computed, both branches
        // are jumps, the offsets are constants. Two address additions, two
        // loads, the shift, the sum, its four mixing steps, the mask and
        // two stores are left.
        assert_eq!(pruned(CARRY, "carry", &[(1, 4)]), 13);
        // An odd limb: the multiplication, the xor and the rotation as well.
        assert_eq!(pruned(CARRY, "carry", &[(1, 7)]), 16);
        const { assert!(REPEAT_NOLOOP_COST >= 16) };
        // The last limb has no successor: the trap alone.
        assert_eq!(pruned(CARRY, "carry", &[(1, 9)]), 1);
        // `u64::MAX + 1` wraps to limb 0, which is in bounds, and
        // `u64::MAX & 1` is odd.
        assert_eq!(pruned(CARRY, "carry", &[(1, u64::MAX as u128)]), 16);
        // Bits above the parameter's type are not part of its value.
        assert_eq!(pruned(CARRY, "carry", &[(1, (1u128 << 64) | 4)]), 13);
    }

    #[test]
    fn pruned_cost_leaves_undefined_integer_operations_alone() {
        // A division by a known zero is not computed: its trap stays, and
        // the branch on its result keeps both sides. A known divisor that
        // is not zero decides it.
        let src = r#"func @f(i64, i64) -> i64 local {
block0(x: i64, d: i64):
  hundred = iconst.i64 100
  q = udiv hundred, d
  five = iconst.i64 5
  small = icmp ult q, five
  brif small, block1, block2
block1:
  a = imul x, x
  b = iadd a, x
  return b
block2:
  c = bxor x, hundred
  return c
}
"#;
        // udiv, icmp, brif, two blocks of 2 and 1.
        assert_eq!(pruned(src, "f", &[(1, 0)]), 6);
        // 100 / 50 = 2 < 5: block1 alone.
        assert_eq!(pruned(src, "f", &[(1, 50)]), 2);
        // 100 / 3 = 33: block2 alone.
        assert_eq!(pruned(src, "f", &[(1, 3)]), 1);
        // A signed comparison sees the sign of a narrow constant.
        let signed = r#"func @g(i32, i64) -> i64 local {
block0(k: i32, x: i64):
  zero = iconst.i32 0
  neg = icmp slt k, zero
  w = sext.i64 k
  brif neg, block1, block2
block1:
  a = isub x, w
  return a
block2:
  b = imul x, w
  c = iadd b, x
  return c
}
"#;
        assert_eq!(pruned(signed, "g", &[(0, 0xffff_ffff)]), 1);
        assert_eq!(pruned(signed, "g", &[(0, 0x7fff_ffff)]), 2);
        assert_eq!(pruned(signed, "g", &[(0, 0)]), 2);
    }

    #[test]
    fn pruned_cost_charges_nothing_for_a_decided_switch_or_select() {
        let src = r#"func @pick(i64, i64, i8) -> i64 local {
block0(x: i64, y: i64, c: i8):
  switch c, block9 [0: block1, 1: block2, 2: block3, 3: block4, 4: block5, 5: block6]
block1:
  a = iadd x, y
  return a
block2:
  b = isub x, y
  return b
block3:
  d = imul x, y
  return d
block4:
  e = bxor x, y
  return e
block5:
  g = band x, y
  return g
block6:
  one = iconst.i8 1
  odd = band c, one
  s = select odd, x, y
  h = iadd s, x
  return h
block9: cold
  trap 1
}
"#;
        // The switch (2 + 6 / 2), six arms and the trap.
        assert_eq!(pruned(src, "pick", &[]), 5 + 5 + 3 + 1);
        // One arm: the switch is a jump.
        assert_eq!(pruned(src, "pick", &[(2, 3)]), 1);
        // The select of a known condition is its operand.
        assert_eq!(pruned(src, "pick", &[(2, 5)]), 1);
        // No case: the default.
        assert_eq!(pruned(src, "pick", &[(2, 200)]), 1);
    }

    #[test]
    fn pruned_cost_frees_private_slots_filled_with_constants() {
        // A `[u32; 8]` written as four words and read back as one vector,
        // per `control`: what a caller that knows `control` keeps is the
        // load of `x`, the permutation and the store.
        let body = |fill: &str, extra: &str, after: &str| {
            format!(
                r#"decl @__forge_x86_vpermd_256(v256, v256) -> v256 import nounwind
decl @sink(i64) import
func @shuffle(i64, i64, i8, i64) local {{
  ss0 = slot 32 align 32
  ss1 = slot 32 align 32
block0(out: i64, x: i64, control: i8, w: i64):
  v = load.v256 notrap x
  switch control, block9 [0: block1, 1: block2]
block1:
  p0 = stack_addr ss0
  a0 = iconst.i64 4294967296
  a1 = iconst.i64 12884901890
  store notrap a0, p0
  store notrap a1, p0+8
  store notrap a0, p0+16
{fill}{extra}  i0 = load.v256 notrap stack p0
{after}  jump block3(i0)
block2:
  p1 = stack_addr ss1
  b0 = iconst.i64 1
  store notrap b0, p1
  store notrap b0, p1+8
  store notrap b0, p1+16
  store notrap b0, p1+24
  i1 = load.v256 notrap stack p1
  jump block3(i1)
block3(idx: v256):
  r = call @__forge_x86_vpermd_256(v, idx)
  store notrap r, out
  return
block9: cold
  trap 1
}}
"#
            )
        };
        let whole = "  store notrap a1, p0+24\n";
        assert_eq!(pruned(&body(whole, "", ""), "shuffle", &[(2, 0)]), 3);
        assert_eq!(pruned(&body(whole, "", ""), "shuffle", &[(2, 1)]), 3);
        // The address, four stores and the load stay when:
        // one of the words is not a constant,
        assert_eq!(pruned(&body("  store notrap w, p0+24\n", "", ""), "shuffle", &[(2, 0)]), 3 + 6);
        // the last word is never written (three stores),
        assert_eq!(pruned(&body("", "", ""), "shuffle", &[(2, 0)]), 3 + 5);
        // it is written after the load,
        assert_eq!(pruned(&body("", "", whole), "shuffle", &[(2, 0)]), 3 + 6);
        // a store leaves the slot,
        assert_eq!(pruned(&body("  store notrap a1, p0+28\n", "", ""), "shuffle", &[(2, 0)]), 3 + 6);
        // a store is volatile,
        assert_eq!(pruned(&body("  store notrap volatile a1, p0+24\n", "", ""), "shuffle", &[(2, 0)]), 3 + 6);
        // or something else than a load or a store sees the address: a call
        // (2 for it),
        assert_eq!(pruned(&body(whole, "  call @sink(p0)\n", ""), "shuffle", &[(2, 0)]), 3 + 6 + 2);
        // an addition, or a store of the address itself.
        assert_eq!(pruned(&body(whole, "  q = iadd p0, w\n", ""), "shuffle", &[(2, 0)]), 3 + 6 + 1);
        assert_eq!(pruned(&body(whole, "  store notrap p0, out\n", ""), "shuffle", &[(2, 0)]), 3 + 6 + 1);
        // The other slot is judged alone.
        assert_eq!(pruned(&body("  store notrap w, p0+24\n", "", ""), "shuffle", &[(2, 1)]), 3);
    }

    /// Four words on the stack that the entry fills with `seed` and a loop
    /// stirs `steps` times per turn: read as one vector at the top of the
    /// loop, the low word written back at its end and read once more after
    /// it.
    fn stir(steps: usize) -> String {
        let mut work = String::new();
        let mut last = String::from("s");
        for n in 0..steps {
            writeln!(work, "  t{n} = {} {last}, k", ["imul", "rotl", "bxor"][n % 3]).unwrap();
            last = format!("t{n}");
        }
        format!(
            r#"func @stir(i64, i64, i64) -> i64 local {{
  ss0 = slot 32 align 32
block0(x: i64, n: i64, seed: i64):
  p = stack_addr ss0
  store notrap seed, p
  store notrap seed, p+8
  store notrap seed, p+16
  store notrap seed, p+24
  jump block1(n)
block1(left: i64):
  v = load.v256 notrap stack p
  s = extractlane.i64x4 v, 0
  k = iconst.i64 31
{work}  store notrap {last}, p
  one = iconst.i64 1
  next = isub left, one
  zero = iconst.i64 0
  more = icmp ne next, zero
  brif more, block1(next), block2
block2:
  r = load.i64 notrap stack p
  q = bxor r, x
  return q
}}
"#
        )
    }

    #[test]
    fn pruned_cost_keeps_a_slot_that_a_loop_reads_before_it_writes() {
        let src = stir(20);
        let whole = {
            let m = parse_module(&src).unwrap();
            inline_cost(m.body(m.decls.func_by_name("stir").unwrap()).unwrap())
        };
        // The address and the four words; per turn the load, its low lane,
        // twenty steps, the store, the count, its test and the branch; the
        // last load and the xor.
        assert_eq!(whole, 5 + 26 + 2);
        // A known `seed` is what the first turn reads. The next ones read
        // what the turn before stored: the load at the top of the loop is no
        // constant, and neither are the steps, the store or the load after
        // the loop.
        assert_eq!(pruned(&src, "stir", &[(2, 5)]), whole);
        assert_eq!(pruned(&src, "stir", &[(1, 3), (2, 5)]), whole);
        // Nor when the turn fills the slot after it has read it.
        let late = src.replace("  store notrap t19, p\n", "  store notrap seed, p\n");
        assert_ne!(late, src);
        assert_eq!(pruned(&late, "stir", &[(2, 5)]), whole);
        // A turn that fills the slot itself before it reads it does read a
        // constant: the count, its test, the branch and the xor are left.
        let fill = "  store notrap seed, p\n  store notrap seed, p+8\n  store notrap seed, p+16\n  store notrap seed, p+24\n";
        let refilled = src
            .replace("  v = load.v256", &format!("{fill}  v = load.v256"))
            .replace("  r = load.i64 notrap stack p\n  q = bxor r, x\n", "  q = bxor next, x\n");
        assert_ne!(refilled, src);
        assert_eq!(pruned(&refilled, "stir", &[(2, 5)]), 4);
        // With the load after the loop, which the fill of the last turn does
        // not reach, the slot stays: its address, nine stores and two loads.
        let read_after = src.replace("  v = load.v256", &format!("{fill}  v = load.v256"));
        assert_eq!(pruned(&read_after, "stir", &[(2, 5)]), 4 + 12);
    }

    #[test]
    fn pruned_cost_of_a_slot_does_not_depend_on_the_order_of_the_arms() {
        let steps = |from: &str| {
            let mut s = format!("  k = iconst.i64 31\n  t0 = imul {from}, k\n");
            for n in 1..10 {
                writeln!(s, "  t{n} = {} t{}, k", ["imul", "rotl", "bxor"][n % 3], n - 1).unwrap();
            }
            s
        };
        let pick = |arms: &str, then: &str, other: &str, join: &str| {
            format!(
                "func @pick(i64, i64, i64) -> i64 local {{\n  ss0 = slot 8 align 8\nblock0(x: i64, c: i64, seed: i64):\n  p = stack_addr ss0\n  brif c, {arms}\nblock1:\n{then}block2:\n{other}{join}}}\n"
            )
        };
        // The cost of `pick` with `seed` known, for both orders of the arms
        // of its `brif` (the order the blocks are walked in).
        let both = |then: &str, other: &str, join: &str| {
            let cost = |arms| pruned(&pick(arms, then, other, join), "pick", &[(2, 5)]);
            let (a, b) = (cost("block1, block2"), cost("block2, block1"));
            assert_eq!(a, b, "{}", pick("block1, block2", then, other, join));
            a
        };
        // The join reads the slot and works on it.
        let read = format!("block3:\n  s = load.i64 notrap stack p\n{}  return t9\n", steps("s"));
        let fill = "  store notrap seed, p\n  jump block3\n";
        // One arm stores `seed` and the other `x`: the load after the join
        // is no constant. The address, the branch, two stores, the load and
        // ten steps.
        assert_eq!(both(fill, "  store notrap x, p\n  jump block3\n", &read), 15);
        // Nor when the other arm stores nothing: the fill is on one of the
        // two paths to the load.
        assert_eq!(both(fill, "  jump block3\n", &read), 14);
        // An arm that fills the slot and reads it back itself reads a
        // constant, whatever the other one stores: its ten steps fold. The
        // address, the branch, two stores and the load are left.
        let own = format!("  store notrap seed, p\n  s = load.i64 notrap stack p\n{}  jump block3(t9)\n", steps("s"));
        assert_eq!(both(&own, "  store notrap x, p\n  jump block3(x)\n", "block3(v: i64):\n  return v\n"), 5);
        // A store of something else between the fill and the load takes its
        // bytes back, and those alone: the low word is still `seed` after a
        // store to the high one.
        let over = |at: &str| {
            let then = format!(
                "  lo = trunc.i32 x\n  store notrap seed, p\n  store notrap lo, p{at}\n  s = load.i32 notrap stack p\n  w = uext.i64 s\n{}  jump block3(t9)\n",
                steps("w")
            );
            both(&then, "  jump block3(x)\n", "block3(v: i64):\n  return v\n")
        };
        assert_eq!(over("+4"), 5);
        assert_eq!(over(""), 15);
    }

    #[test]
    fn a_slot_carried_round_a_loop_does_not_hide_copies_from_the_caller_limit() {
        if crate::options().inline_threshold.is_some() {
            return;
        }
        // 4 000 calls of a helper of 53 instructions, each with a constant
        // `seed`. Charged the 4 that a constant slot would leave, a copy is
        // below `REPEAT_NOLOOP_COST` and every one of them went in: 204 000
        // instructions.
        const SITES: usize = 4000;
        let mut body = String::new();
        for k in 0..SITES {
            writeln!(body, "  c{k} = iconst.i64 {}\n  a{} = call @stir(a{k}, n, c{k})", k + 1, k + 1).unwrap();
        }
        let src = format!("{}func @user(i64, i64) -> i64 export {{\nblock0(a0: i64, n: i64):\n{body}  return a{SITES}\n}}\n", stir(40));
        let (_, opt) = optimize_early(&src);
        let user = opt.body(opt.decls.func_by_name("user").unwrap()).unwrap();
        let stir = opt.decls.func_by_name("stir").unwrap();
        let left = user.layout_insts().filter(|&(_, i)| matches!(*user.inst(i), InstData::Call { callee, .. } if callee == stir)).count();
        let size = inline_cost(user);
        assert!(size <= MAX_CALLER_SIZE, "{size} instructions, {left} calls left");
        // A body above `REPEAT_NOLOOP_COST` goes in `REPEAT_MAX` times.
        assert_eq!(left, SITES - REPEAT_MAX as usize, "{size} instructions");
    }

    #[test]
    fn constant_indices_unlock_shared_simd_helpers_only_in_compatible_callers() {
        if crate::options().inline_threshold.is_some() {
            return;
        }
        // The SIMD calls exceed both the shared-frame and repeat budgets
        // even after a constant selects a single arm.
        let adds = "  call @add(p, p, p)\n".repeat(8);
        let mut src = format!(r#"
func @add(i64, i64, i64) local inlinehint target_features "avx2" {{
block0(out: i64, a: i64, b: i64):
  x = load.v256 notrap a
  y = load.v256 notrap b
  sum = viadd.i64x4 x, y
  store notrap sum, out
  return
}}
func @step(i64, i64) local {{
  ss0 = slot 32 align 32
block0(p: i64, index: i64):
  tmp = stack_addr ss0
  one = iconst.i64 1
  odd = band index, one
  brif odd, block1, block2
block1:
  offset = iconst.i64 64
  q = iadd p, offset
{adds}  call @add(tmp, p, q)
  call @add(q, tmp, p)
  return
block2:
  n = iconst.i64 32
  next = iadd p, n
{adds}  call @add(tmp, next, p)
  call @add(p, tmp, p)
  return
}}
"#);
        for (name, features, index) in [("wide", "avx2", "zero"), ("narrow", "avx", "zero"), ("dynamic", "avx2", "i")] {
            writeln!(src, r#"
func @{name}(i64, i64) export target_features "{features}" explicit_target_features {{
block0(p: i64, i: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  call @step(p, {index})
  call @step(p, one)
  call @step(p, {index})
  return
}}"#).unwrap();
        }
        let mut m = parse_module(&src).unwrap();
        verify_module(&m).unwrap();
        crate::optimize_module_hooked_for_target(&mut m, OptLevel::O3, None, "x86_64-unknown-linux-gnu", InlinePolicy::Default);
        verify_module(&m).unwrap();
        assert!(!calls(&m, "wide", "step") && !calls(&m, "wide", "add"), "{m}");
        assert!(calls(&m, "narrow", "step"), "{m}");
        assert!(calls(&m, "dynamic", "step"), "{m}");
    }

    #[test]
    fn constant_limb_carries_inline_at_every_site() {
        if crate::options().inline_threshold.is_some() {
            return;
        }
        // Ten limbs on the stack, a carry chain over them: each `carry` is
        // a handful of instructions once its limb index is known, however
        // many sites there are (`REPEAT_MAX` counts larger copies only).
        let chain = |index: &dyn Fn(usize) -> String| {
            let mut s = String::new();
            for (k, i) in [0, 4, 1, 5, 2, 6, 3, 7, 8].into_iter().enumerate() {
                writeln!(s, "  i{k} = {}\n  call @carry(z, i{k})", index(i)).unwrap();
            }
            s
        };
        let caller = |name: &str, calls: &str| {
            let mut fill = String::new();
            let mut sum = String::from("  s0 = iconst.i64 0\n");
            for k in 0..10 {
                writeln!(fill, "  m{k} = iconst.i64 {}\n  f{k} = imul x, m{k}\n  store notrap f{k}, z+{}", 0x9E37_79B9u64 + 2 * k, 8 * k).unwrap();
                writeln!(sum, "  l{k} = load.i64 notrap z+{}\n  r{k} = rotl s{k}, seven\n  s{} = bxor r{k}, l{k}", 8 * k, k + 1).unwrap();
            }
            format!(
                "func @{name}(i64, i64) -> i64 export {{\n  ss0 = slot 80 align 8\nblock0(x: i64, d: i64):\n  z = stack_addr ss0\n  seven = iconst.i64 7\n{fill}{calls}{sum}  return s10\n}}\n"
            )
        };
        let known = caller("known", &chain(&|i| format!("iconst.i64 {i}")));
        // The same chain with indices that only run time knows.
        let unknown = caller("unknown", &chain(&|i| format!("iadd d, m{i}")));
        let src = format!("{CARRY}{known}{unknown}");
        let orig = parse_module(&src).unwrap();
        verify_module(&orig).unwrap();
        let mut opt = orig.clone();
        crate::optimize_module(&mut opt, OptLevel::O3);
        verify_module(&opt).unwrap();
        assert!(!calls(&opt, "known", "carry"), "every constant limb must be inlined:\n{opt}");
        let left = |m: &Module, name: &str| {
            let f = m.body(m.decls.func_by_name(name).unwrap()).unwrap();
            let carry = m.decls.func_by_name("carry").unwrap();
            f.layout_insts().filter(|&(_, i)| matches!(*f.inst(i), InstData::Call { callee, .. } if callee == carry)).count()
        };
        assert_eq!(left(&opt, "unknown"), 9 - REPEAT_MAX as usize, "unknown limbs keep the copy limit:\n{opt}");
        for x in [0, 1, 0x1234_5678_9abc_def0, u64::MAX, 1 << 63, (1 << 51) - 1] {
            check_run(&orig, &opt, "known", &[x, 0]);
        }
    }

    #[test]
    fn native_o3_propagates_cold_return_to_decl_after_inlining() {
        let src = r#"
decl @finish_grow(i64) -> i64 import cold nounwind
func @grow_one(i64) -> i64 local noinline {
block0(x: i64):
  r = call @finish_grow(x)
  return r
}
func @caller(i64) -> i64 export {
block0(x: i64):
  z = iconst.i64 0
  c = icmp eq x, z
  brif c, block1, block2
block1:
  r = call @grow_one(x)
  return r
block2:
  return x
}
"#;
        let mut opt = parse_module(src).unwrap();
        verify_module(&opt).unwrap();
        optimize_module_with_inlining(&mut opt, OptLevel::O3);
        verify_module(&opt).unwrap();
        let gid = opt.decls.func_by_name("grow_one").unwrap();
        assert!(opt.decls.func(gid).cold, "grow_one returning strictly through @finish_grow must be marked cold:\n{opt}");
    }

    #[test]
    fn first_push_does_not_make_a_looping_function_cold() {
        // Each path grows the empty collection once, then works in a loop.
        let src = r#"
decl @grow(i64) import cold
decl @step(i64) -> i64 import
func @work(i64) -> i64 local noinline {
block0(n: i64):
  call @grow(n)
  z = iconst.i64 0
  one = iconst.i64 1
  jump block1(z, z)
block1(i: i64, acc: i64):
  c = icmp ult i, n
  brif c, block2, block3
block2:
  x = call @step(i)
  acc2 = iadd acc, x
  i2 = iadd i, one
  jump block1(i2, acc2)
block3:
  return acc
}
func @fail(i64) -> i64 local noinline {
block0(n: i64):
  call @grow(n)
  x = call @step(n)
  return x
}
func @main(i64) -> i64 export {
block0(n: i64):
  z = iconst.i64 0
  c = icmp eq n, z
  brif c, block1, block2
block1:
  a = call @fail(n)
  return a
block2:
  b = call @work(n)
  return b
}
"#;
        let mut m = parse_module(src).unwrap();
        optimize_module_with_inlining(&mut m, OptLevel::O3);
        verify_module(&m).unwrap();
        let cold = |n: &str| m.decls.func(m.decls.func_by_name(n).unwrap()).cold;
        assert_eq!((cold("work"), cold("fail")), (false, true), "{m}");
        // It is cold when the loop body unconditionally calls cold code,
        // even when the loop header itself has no cold call.
        let mut m = parse_module(&src.replace("decl @step(i64) -> i64 import", "decl @step(i64) -> i64 import cold")).unwrap();
        optimize_module_with_inlining(&mut m, OptLevel::O3);
        assert!(m.decls.func(m.decls.func_by_name("work").unwrap()).cold, "{m}");
        // It is also cold when the header itself calls cold code.
        let mut m = parse_module(&src.replace("decl @step(i64) -> i64 import", "decl @step(i64) -> i64 import cold")
            .replace("  c = icmp ult i, n\n", "  call @grow(i)\n  c = icmp ult i, n\n")).unwrap();
        optimize_module_with_inlining(&mut m, OptLevel::O3);
        assert!(m.decls.func(m.decls.func_by_name("work").unwrap()).cold, "{m}");
    }

    #[test]
    fn o3_xcrate_inlines_small_leaf_and_loop_leaf_but_keeps_heavy_nonleaf() {
        let leaf_15 = chain("v", "x", "y", 7);
        let leaf_33 = chain("v", "x", "y", 16);
        let nonleaf_35 = chain("v", "x", "y", 16);
        let src = format!(
            "decl @ext(i64) -> i64 import\n\
             func @tiny_leaf(i64, i64) -> i64 local {{\nblock0(x: i64, y: i64):\n{leaf_15}  return v7\n}}\n\
             func @med_leaf(i64, i64) -> i64 local {{\nblock0(x: i64, y: i64):\n{leaf_33}  return v16\n}}\n\
             func @heavy_nonleaf(i64, i64) -> i64 local {{\nblock0(x: i64, y: i64):\n{nonleaf_35}  r = call @ext(v16)\n  return r\n}}\n\
             func @c1(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n  a = call @tiny_leaf(x, y)\n  b = call @heavy_nonleaf(a, y)\n  jump block1(b, x)\nblock1(acc: i64, i: i64):\n  z = iconst.i64 0\n  done = icmp eq i, z\n  brif done, block3, block2\nblock2:\n  nacc = call @med_leaf(acc, y)\n  k1 = iconst.i64 1\n  ni = isub i, k1\n  jump block1(nacc, ni)\nblock3:\n  return acc\n}}\n\
             func @c2(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n  a = call @tiny_leaf(x, y)\n  b = call @med_leaf(a, y)\n  c = call @heavy_nonleaf(b, y)\n  return c\n}}\n"
        );
        let mut m = parse_module(&src).unwrap();
        verify_module(&m).unwrap();
        let tl = m.decls.func_by_name("tiny_leaf").unwrap();
        let ml = m.decls.func_by_name("med_leaf").unwrap();
        let hn = m.decls.func_by_name("heavy_nonleaf").unwrap();
        let c1 = m.decls.func_by_name("c1").unwrap();
        let c2 = m.decls.func_by_name("c2").unwrap();
        m.decls.home = vec![0; m.decls.funcs.len()];
        m.decls.home[tl.index()] = 1;
        m.decls.home[ml.index()] = 1;
        m.decls.home[hn.index()] = 1;
        m.decls.home[c1.index()] = 2;
        m.decls.home[c2.index()] = 2;
        for id in [tl, ml, hn, c1, c2] {
            m.bodies[id.index()].as_mut().unwrap().pre_opt = true;
        }
        optimize_module_with_inlining(&mut m, OptLevel::O3);
        verify_module(&m).unwrap();
        assert!(!calls(&m, "c1", "tiny_leaf"), "small xcrate leaf (cost <= 20) should inline:\n{m}");
        assert!(!calls(&m, "c1", "med_leaf"), "medium xcrate leaf (cost <= 48) in loop should inline:\n{m}");
        assert!(calls(&m, "c2", "med_leaf"), "medium xcrate leaf (> 20) outside loop must stay a call:\n{m}");
        assert!(calls(&m, "c1", "heavy_nonleaf"), "heavy xcrate non-leaf must stay a call:\n{m}");
    }

    #[test]
    fn o3_xcrate_inlines_hinted_leaf_and_small_leaf_loop() {
        let hint_body = chain("v", "x", "y", 20);
        let src = format!(
            "func @hint_leaf(i64, i64) -> i64 local {{
block0(x: i64, y: i64):
{hint_body}  return v20
}}
             func @tiny_loop(i64, i64) -> i64 local {{
block0(p: i64, n: i64):
  z = iconst.i64 0
  jump block1(z, p)
block1(i: i64, acc: i64):
  c = icmp uge i, n
  brif c, block3, block2
block2:
  k1 = iconst.i64 1
  acc2 = iadd acc, i
  i2 = iadd i, k1
  jump block1(i2, acc2)
block3:
  return acc
}}
             func @caller_a(i64, i64) -> i64 export {{
block0(x: i64, y: i64):
  a = call @hint_leaf(x, y)
  jump block1(a, x)
block1(acc: i64, i: i64):
  z = iconst.i64 0
  done = icmp eq i, z
  brif done, block3, block2
block2:
  nacc = call @tiny_loop(acc, y)
  k1 = iconst.i64 1
  ni = isub i, k1
  jump block1(nacc, ni)
block3:
  return acc
}}
             func @caller_b(i64, i64) -> i64 export {{
block0(x: i64, y: i64):
  a = call @hint_leaf(x, y)
  b = call @tiny_loop(a, y)
  return b
}}
"
        );
        let mut m = parse_module(&src).unwrap();
        verify_module(&m).unwrap();
        let hl = m.decls.func_by_name("hint_leaf").unwrap();
        m.decls.funcs[hl.index()].inline = InlineHint::Hint;
        let tl = m.decls.func_by_name("tiny_loop").unwrap();
        let ca = m.decls.func_by_name("caller_a").unwrap();
        let cb = m.decls.func_by_name("caller_b").unwrap();
        m.decls.home = vec![0; m.decls.funcs.len()];
        m.decls.home[hl.index()] = 1;
        m.decls.home[tl.index()] = 1;
        m.decls.home[ca.index()] = 2;
        m.decls.home[cb.index()] = 2;
        for id in [hl, tl, ca, cb] {
            m.bodies[id.index()].as_mut().unwrap().pre_opt = true;
        }
        optimize_module_with_inlining(&mut m, OptLevel::O3);
        verify_module(&m).unwrap();
        assert!(!calls(&m, "caller_a", "hint_leaf"), "hinted xcrate leaf should inline outside loop:
{m}");
        assert!(!calls(&m, "caller_b", "hint_leaf"), "hinted xcrate leaf should inline in caller_b:
{m}");
        assert!(!calls(&m, "caller_a", "tiny_loop"), "small xcrate leaf loop should inline inside loop:
{m}");
    }

    /// Whole-program snapshots are keyed by symbol: a warm rebuild, and one
    /// of a module with an unrelated function inserted before the others
    /// (every `FuncId` moves), hit in the early and late phases and give
    /// what a fresh compile gives.
    #[test]
    fn body_cache_hits_after_an_unrelated_insert_and_matches_fresh() {
        use forge_ir::body_cache::{BodyCacheOptions, with_body_cache_opts};
        let mut base = String::from("decl @ext(i64) -> i64 import\n");
        for k in 0..6 {
            let body = chain("v", "x", "y", 12);
            writeln!(
                base,
                "func @leaf{k}(i64, i64) -> i64 local noinline {{
block0(x: i64, y: i64):
{body}  z = iconst.i64 0
  jump block1(z, v12)
block1(i: i64, acc: i64):
  c = icmp uge i, y
  brif c, block3, block2
block2:
  k1 = iconst.i64 1
  acc2 = iadd acc, i
  i2 = iadd i, k1
  jump block1(i2, acc2)
block3:
  r = call @ext(acc)
  return r
}}
func @user{k}(i64, i64) -> i64 export {{
block0(x: i64, y: i64):
  a = call @leaf{k}(x, y)
  fp = symbol_addr @leaf{k}
  b = call @ext(fp)
  s = iadd a, b
  return s
}}"
            )
            .unwrap();
        }
        let build = |unrelated: bool| {
            let mut text = String::new();
            if unrelated {
                text.push_str("func @first(i64) -> i64 export {\nblock0(x: i64):\n  r = call @ext(x)\n  return r\n}\n");
            }
            text.push_str(&base);
            let mut m = parse_module(&text).unwrap();
            verify_module(&m).unwrap();
            m.decls.whole_program = true;
            m
        };
        let opts = BodyCacheOptions { allow_non_whole_program: true, allow_debug: false, min_funcs: 1, min_insts: 1, verify: true };
        let dir = std::env::temp_dir().join(format!("forge-opt-body-cache-renumber-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("m.bodies");
        let optimize = |m: &mut Module| optimize_module_with_inlining(m, OptLevel::O3);
        let cached = |unrelated: bool| {
            let mut m = build(unrelated);
            let ((), stats) = with_body_cache_opts(Some(path.clone()), opts, || optimize(&mut m));
            verify_module(&m).unwrap();
            (m.to_string(), stats)
        };
        let fresh = |unrelated: bool| {
            let mut m = build(unrelated);
            optimize(&mut m);
            m.to_string()
        };
        let (cold, stats) = cached(false);
        assert_eq!(stats.early.hits + stats.bodies.hits, 0);
        assert!(stats.early.misses > 0 && stats.bodies.misses > 0, "{stats:?}");
        assert_eq!(cold, fresh(false));
        let (warm, stats) = cached(false);
        assert!(stats.early.hits > 0 && stats.bodies.hits > 0, "warm rebuild must hit: {stats:?}");
        assert_eq!(warm, fresh(false));
        let (moved, stats) = cached(true);
        assert!(stats.early.hits >= 6 && stats.bodies.hits >= 6, "an unrelated insert must keep the other keys: {stats:?}");
        assert_eq!(moved, fresh(true), "renumbered hits must give the fresh output");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Whether a call of `logf` may write `ERRNO` depends on the module
    /// defining an `errno` accessor, which `f` does not name: a cached `f`
    /// must not outlive a definition added or removed elsewhere.
    #[test]
    fn body_cache_misses_when_the_module_starts_or_stops_defining_errno() {
        use forge_ir::body_cache::{BodyCacheOptions, with_body_cache_opts};
        let user = "data @ERRNO export data align 4 zero 4
decl @logf(f32) -> f32 import nounwind
decl @sink(f32) -> i32 import nounwind
func @f(f32) -> i32 export {
block0(x: f32):
  ep = symbol_addr @ERRNO
  z = iconst.i32 0
  store.i32 z, ep
  y = call @logf(x)
  r = load.i32 ep
  t = call @sink(y)
  s = iadd r, t
  return s
}
";
        #[derive(Clone, Copy, PartialEq, Debug)]
        enum Accessor { No, Import, Define }
        use Accessor::*;
        let opts = BodyCacheOptions { allow_non_whole_program: true, allow_debug: false, min_funcs: 1, min_insts: 1, verify: true };
        let dir = std::env::temp_dir().join(format!("forge-opt-body-cache-errno-{}", std::process::id()));
        for name in forge_ir::ERRNO_ACCESSORS {
            let build = |accessor| {
                let text = match accessor {
                    No => user.to_string(),
                    Import => format!("{user}decl @{name}() -> i64 import\n"),
                    Define => format!("{user}func @{name}() -> i64 export {{\nblock0:\n  g = symbol_addr @ERRNO\n  return g\n}}\n"),
                };
                let mut m = parse_module(&text).unwrap();
                verify_module(&m).unwrap();
                m.decls.whole_program = true;
                m
            };
            let fresh = |accessor| {
                let mut m = build(accessor);
                optimize_module_with_inlining(&mut m, OptLevel::O3);
                m.to_string()
            };
            for (first, then, want_hit) in [(No, Define, false), (Define, No, false), (No, Import, false), (Import, Import, true)] {
                let _ = std::fs::remove_dir_all(&dir);
                let cached = |accessor| {
                    let mut m = build(accessor);
                    let path = Some(dir.join("m.bodies"));
                    let ((), stats) = with_body_cache_opts(path, opts, || optimize_module_with_inlining(&mut m, OptLevel::O3));
                    (m.to_string(), stats)
                };
                cached(first);
                let (warm, stats) = cached(then);
                assert_eq!(warm, fresh(then), "{name}: {first:?} then {then:?}");
                assert_eq!(stats.bodies.hits > 0, want_hit, "{name}: {first:?} then {then:?}: {stats:?}");
            }
            // The fact is one the optimizer uses: only without a definition
            // is the load of `ERRNO` the stored zero.
            assert!(fresh(Define).contains("load.i32") && !fresh(No).contains("load.i32"), "{}", fresh(No));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A cross-crate walker (~100 instructions, a loop calling its callback
    /// argument) is copied into a caller that passes a known function at
    /// speed (`XCRATE_CALLBACK_LIMIT`): the callback then becomes a direct
    /// call. Not under `-Copt-level=s`/`z` or `opt_size`, and not for a
    /// dynamic callback.
    #[test]
    fn xcrate_resolved_callback_walker_inlines_only_at_speed() {
        if crate::options().inline_threshold.is_some() || crate::options().xcrate_inline.is_some() {
            return;
        }
        let body = chain("v", "a", "b", 44);
        let src = format!(
            "decl @finish(i64) -> i64 import
func @cb(i64) -> i64 local {{
block0(x: i64):
  k1 = iconst.i64 1
  r = iadd x, k1
  return r
}}
func @walk(i64, i64, i64) -> i64 local {{
  sig0 = (i64) -> i64
block0(a: i64, b: i64, fn_ptr: i64):
{body}  zero = iconst.i64 0
  one = iconst.i64 1
  jump block1(a, v44)
block1(i: i64, acc: i64):
  done = icmp eq i, zero
  brif done, block3, block2
block2:
  acc2 = call_indirect sig0, fn_ptr(acc)
  i2 = isub i, one
  jump block1(i2, acc2)
block3:
  r = call @finish(acc)
  return r
}}
func @known_a(i64, i64) -> i64 export {{
block0(a: i64, b: i64):
  fp = symbol_addr @cb
  r = call @walk(a, b, fp)
  return r
}}
func @known_b(i64, i64) -> i64 export {{
block0(a: i64, b: i64):
  fp = symbol_addr @cb
  r = call @walk(b, a, fp)
  return r
}}
func @dynamic(i64, i64, i64) -> i64 export {{
block0(a: i64, b: i64, fp: i64):
  r = call @walk(a, b, fp)
  return r
}}
"
        );
        let build = |opt_size: bool| {
            let mut m = parse_module(&src).unwrap();
            verify_module(&m).unwrap();
            m.decls.home = vec![2; m.decls.funcs.len()];
            for name in ["cb", "walk"] {
                let id = m.decls.func_by_name(name).unwrap();
                m.decls.home[id.index()] = 1;
            }
            for f in m.bodies.iter_mut().flatten() {
                f.pre_opt = true;
                if opt_size && f.name.starts_with("known") {
                    f.opt_size = OptSize::Size;
                }
            }
            m
        };
        let walk_cost = {
            let m = build(false);
            m.body(m.decls.func_by_name("walk").unwrap()).unwrap().num_live_insts()
        };
        assert!((90..=130).contains(&walk_cost), "walker of ~100 instructions: {walk_cost}");
        let orig = build(false);
        let mut speed = build(false);
        optimize_module_staged(&mut speed, OptLevel::O3, None, false, InlinePolicy::Default);
        verify_module(&speed).unwrap();
        for caller in ["known_a", "known_b"] {
            assert!(!calls(&speed, caller, "walk"), "O3: the walker with a resolved callback must be inlined into {caller}:\n{speed}");
            for x in [0, 1, 5] {
                check_run(&orig, &speed, caller, &[x, 3]);
            }
        }
        assert!(calls(&speed, "dynamic", "walk"), "O3: a dynamic callback keeps the cross-crate limit:\n{speed}");
        for policy in [InlinePolicy::Size, InlinePolicy::MinSize] {
            let mut small = build(false);
            optimize_module_staged(&mut small, OptLevel::O2, None, false, policy);
            verify_module(&small).unwrap();
            assert!(calls(&small, "known_a", "walk"), "{policy:?}: no cross-crate callback widening:\n{small}");
        }
        let mut sized = build(true);
        optimize_module_staged(&mut sized, OptLevel::O3, None, false, InlinePolicy::Default);
        verify_module(&sized).unwrap();
        assert!(calls(&sized, "known_a", "walk"), "opt_size: no cross-crate callback widening:\n{sized}");
    }

    #[test]
    fn drop_info_ignores_arguments_to_a_block_that_lost_its_parameters() {
        // Dead code outside the layout can still jump with an argument to a
        // block whose parameter a pass removed.
        let src = "decl @__rust_dealloc(i64, i64, i64) import
func @f(i64) export {
block0(v0: i64):
  v1 = iconst.i64 8
  call @__rust_dealloc(v0, v1, v1)
  jump block1
block1:
  return
}
";
        let mut m = parse_module(src).unwrap();
        let id = m.bodies.iter().position(Option::is_some).unwrap();
        let f = m.bodies[id].as_mut().unwrap();
        let target = f.layout[1];
        let v0 = f.block_params(f.layout[0])[0];
        let dead = f.create_block();
        let dest = f.block_call(target, &[v0]);
        let jump = f.make_inst(InstData::Jump { dest }, &[]);
        f.append_inst(dead, jump);
        let info = drop_info(f, &m.decls);
        assert!(info.flows.is_empty());
    }

    #[test]
    fn target_feature_subset_implications_inline_and_soundness() {
        // Verify x86-64 transitive target-feature subset inlining and soundness:
        // - baseline, sse4.1, and avx callees inline into an avx2 caller
        // - avx callee inlines into an fma caller
        // - sse2 callee inlines into an aes caller on x86-64
        // - avx2 callee inlines into an sm4 caller on x86-64
        // - avx2 callee MUST NOT inline into baseline or avx-only callers
        // - fma callee MUST NOT inline into avx2-without-fma or sm4-only callers
        // - avx512f callee MUST NOT inline into avx2 caller
        // - unknown-feature callee MUST NOT inline into avx2 caller
        let src = r#"
func @base_fn(i64) -> i64 local alwaysinline {
block0(x: i64):
  k = iconst.i64 1
  r = iadd x, k
  return r
}
func @sse2_fn(i64) -> i64 local alwaysinline target_features "sse2" {
block0(x: i64):
  k = iconst.i64 8
  r = iadd x, k
  return r
}
func @sse41_fn(i64) -> i64 local alwaysinline target_features "sse4.1" {
block0(x: i64):
  k = iconst.i64 2
  r = iadd x, k
  return r
}
func @avx_fn(i64) -> i64 local alwaysinline target_features "avx" {
block0(x: i64):
  k = iconst.i64 3
  r = iadd x, k
  return r
}
func @avx2_fn(i64) -> i64 local alwaysinline target_features "avx2" {
block0(x: i64):
  k = iconst.i64 4
  r = iadd x, k
  return r
}
func @fma_fn(i64) -> i64 local alwaysinline target_features "fma" {
block0(x: i64):
  k = iconst.i64 5
  r = iadd x, k
  return r
}
func @avx512f_fn(i64) -> i64 local alwaysinline target_features "avx512f" {
block0(x: i64):
  k = iconst.i64 6
  r = iadd x, k
  return r
}
func @unknown_fn(i64) -> i64 local alwaysinline target_features "custom_isa_v9" {
block0(x: i64):
  k = iconst.i64 7
  r = iadd x, k
  return r
}
func @caller_baseline(i64) -> i64 export {
block0(x: i64):
  a = call @base_fn(x)
  b = call @avx2_fn(a)
  return b
}
func @caller_avx(i64) -> i64 export target_features "avx" {
block0(x: i64):
  a = call @sse41_fn(x)
  b = call @avx2_fn(a)
  return b
}
func @caller_avx2(i64) -> i64 export target_features "avx2" {
block0(x: i64):
  a = call @base_fn(x)
  b = call @sse41_fn(a)
  c = call @avx_fn(b)
  d = call @avx2_fn(c)
  e = call @fma_fn(d)
  f = call @avx512f_fn(e)
  g = call @unknown_fn(f)
  return g
}
func @caller_fma(i64) -> i64 export target_features "fma" {
block0(x: i64):
  a = call @avx_fn(x)
  b = call @avx2_fn(a)
  return b
}
func @caller_aes(i64) -> i64 export target_features "aes" {
block0(x: i64):
  a = call @sse2_fn(x)
  b = call @avx_fn(a)
  return b
}
func @caller_sm4(i64) -> i64 export target_features "sm4" {
block0(x: i64):
  a = call @avx2_fn(x)
  b = call @fma_fn(a)
  return b
}
"#;
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let arg = [forge_interp::Val::new(Type::I64, 10)];
        for level in [OptLevel::O1, OptLevel::O2, OptLevel::O3] {
            let mut opt = orig.clone();
            crate::optimize_module_hooked_for_target(
                &mut opt,
                level,
                None,
                "x86_64-unknown-linux-gnu",
                InlinePolicy::Default,
            );
            verify_module(&opt).unwrap();

            assert!(!calls(&opt, "caller_baseline", "base_fn"));
            assert!(calls(&opt, "caller_baseline", "avx2_fn"), "avx2 must NOT inline into baseline at {level:?}");

            assert!(!calls(&opt, "caller_avx", "sse41_fn"), "sse4.1 must inline into avx at {level:?}");
            assert!(calls(&opt, "caller_avx", "avx2_fn"), "avx2 must NOT inline into avx-only at {level:?}");

            assert!(!calls(&opt, "caller_avx2", "base_fn"), "baseline must inline into avx2 at {level:?}");
            assert!(!calls(&opt, "caller_avx2", "sse41_fn"), "sse4.1 must inline into avx2 at {level:?}");
            assert!(!calls(&opt, "caller_avx2", "avx_fn"), "avx must inline into avx2 at {level:?}");
            assert!(!calls(&opt, "caller_avx2", "avx2_fn"), "avx2 must inline into avx2 at {level:?}");
            assert!(calls(&opt, "caller_avx2", "fma_fn"), "fma must NOT inline into avx2-without-fma at {level:?}");
            assert!(calls(&opt, "caller_avx2", "avx512f_fn"), "avx512f must NOT inline into avx2 at {level:?}");
            assert!(calls(&opt, "caller_avx2", "unknown_fn"), "unknown feature must NOT inline into avx2 at {level:?}");

            assert!(!calls(&opt, "caller_fma", "avx_fn"), "avx must inline into fma at {level:?}");
            assert!(calls(&opt, "caller_fma", "avx2_fn"), "avx2 must NOT inline into fma-only at {level:?}");

            assert!(!calls(&opt, "caller_aes", "sse2_fn"), "sse2 must inline into aes on x86-64 at {level:?}");
            assert!(calls(&opt, "caller_aes", "avx_fn"), "avx must NOT inline into aes at {level:?}");

            assert!(!calls(&opt, "caller_sm4", "avx2_fn"), "avx2 must inline into sm4 on x86-64 at {level:?}");
            assert!(calls(&opt, "caller_sm4", "fma_fn"), "fma must NOT inline into sm4 at {level:?}");

            for name in ["caller_baseline", "caller_avx", "caller_avx2", "caller_fma", "caller_aes", "caller_sm4"] {
                let want = forge_interp::run_outcome(&orig, orig.decls.func_by_name(name).unwrap(), &arg, 10_000);
                let got = forge_interp::run_outcome(&opt, opt.decls.func_by_name(name).unwrap(), &arg, 10_000);
                forge_interp::check_refines(&want, &got).unwrap();
            }
        }
    }

    #[test]
    fn aarch64_target_feature_subset_inlining_and_soundness() {
        // Positive on aarch64: baseline callee inlines into aes/sm4/dotprod/sha2/sha3 callers;
        // neon inlines into aes/sm4/dotprod/sha2/sha3; sha2 inlines into sha3.
        // Negative (SOUNDNESS): aes/dotprod/sha2/sha3 MUST NOT inline into
        // baseline or neon-only callers; sha3 MUST NOT inline into sha2-only;
        // neon MUST NOT inline into bf16-only or i8mm-only callers; on wasm32
        // (unknown target_arch) aes/sm4 MUST NOT imply neon.
        let src = r#"
func @base_fn(i64) -> i64 local alwaysinline {
block0(x: i64):
  k = iconst.i64 1
  r = iadd x, k
  return r
}
func @neon_fn(i64) -> i64 local alwaysinline target_features "neon" {
block0(x: i64):
  k = iconst.i64 2
  r = iadd x, k
  return r
}
func @aes_fn(i64) -> i64 local alwaysinline target_features "aes" {
block0(x: i64):
  k = iconst.i64 3
  r = iadd x, k
  return r
}
func @dotprod_fn(i64) -> i64 local alwaysinline target_features "dotprod" {
block0(x: i64):
  k = iconst.i64 4
  r = iadd x, k
  return r
}
func @sha2_fn(i64) -> i64 local alwaysinline target_features "sha2" {
block0(x: i64):
  k = iconst.i64 5
  r = iadd x, k
  return r
}
func @sha3_fn(i64) -> i64 local alwaysinline target_features "sha3" {
block0(x: i64):
  k = iconst.i64 6
  r = iadd x, k
  return r
}
func @caller_base(i64) -> i64 export {
block0(x: i64):
  a = call @aes_fn(x)
  b = call @dotprod_fn(a)
  c = call @sha2_fn(b)
  return c
}
func @caller_neon(i64) -> i64 export target_features "neon" {
block0(x: i64):
  a = call @base_fn(x)
  b = call @dotprod_fn(a)
  c = call @sha2_fn(b)
  return c
}
func @caller_aes(i64) -> i64 export target_features "aes" {
block0(x: i64):
  a = call @base_fn(x)
  b = call @neon_fn(a)
  c = call @dotprod_fn(b)
  return c
}
func @caller_sm4(i64) -> i64 export target_features "sm4" {
block0(x: i64):
  a = call @base_fn(x)
  b = call @neon_fn(a)
  c = call @dotprod_fn(b)
  return c
}
func @caller_bf16(i64) -> i64 export target_features "bf16" {
block0(x: i64):
  a = call @neon_fn(x)
  return a
}
func @caller_i8mm(i64) -> i64 export target_features "i8mm" {
block0(x: i64):
  a = call @neon_fn(x)
  return a
}
func @caller_dotprod(i64) -> i64 export target_features "dotprod" {
block0(x: i64):
  a = call @base_fn(x)
  b = call @neon_fn(a)
  c = call @sha2_fn(b)
  return c
}
func @caller_sha2(i64) -> i64 export target_features "sha2" {
block0(x: i64):
  a = call @base_fn(x)
  b = call @neon_fn(a)
  c = call @sha3_fn(b)
  return c
}
func @caller_sha3(i64) -> i64 export target_features "sha3" {
block0(x: i64):
  a = call @base_fn(x)
  b = call @neon_fn(a)
  c = call @sha2_fn(b)
  return c
}
"#;
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        for level in [OptLevel::O1, OptLevel::O2, OptLevel::O3] {
            let mut opt = orig.clone();
            crate::optimize_module_hooked_for_target(
                &mut opt,
                level,
                None,
                "aarch64-unknown-linux-gnu",
                InlinePolicy::Default,
            );
            verify_module(&opt).unwrap();

            assert!(calls(&opt, "caller_base", "aes_fn"));
            assert!(calls(&opt, "caller_base", "dotprod_fn"));
            assert!(calls(&opt, "caller_base", "sha2_fn"));

            assert!(!calls(&opt, "caller_neon", "base_fn"));
            assert!(calls(&opt, "caller_neon", "dotprod_fn"));
            assert!(calls(&opt, "caller_neon", "sha2_fn"));

            assert!(!calls(&opt, "caller_aes", "base_fn"));
            assert!(!calls(&opt, "caller_aes", "neon_fn"), "neon must inline into aes on aarch64 at {level:?}");
            assert!(calls(&opt, "caller_aes", "dotprod_fn"));

            assert!(!calls(&opt, "caller_sm4", "base_fn"));
            assert!(!calls(&opt, "caller_sm4", "neon_fn"), "neon must inline into sm4 on aarch64 at {level:?}");
            assert!(calls(&opt, "caller_sm4", "dotprod_fn"));

            assert!(calls(&opt, "caller_bf16", "neon_fn"), "bf16 must NOT imply neon at {level:?}");
            assert!(calls(&opt, "caller_i8mm", "neon_fn"), "i8mm must NOT imply neon at {level:?}");

            assert!(!calls(&opt, "caller_dotprod", "base_fn"));
            assert!(!calls(&opt, "caller_dotprod", "neon_fn"));
            assert!(calls(&opt, "caller_dotprod", "sha2_fn"));

            assert!(!calls(&opt, "caller_sha2", "base_fn"));
            assert!(!calls(&opt, "caller_sha2", "neon_fn"));
            assert!(calls(&opt, "caller_sha2", "sha3_fn"));

            assert!(!calls(&opt, "caller_sha3", "base_fn"));
            assert!(!calls(&opt, "caller_sha3", "neon_fn"));
            assert!(!calls(&opt, "caller_sha3", "sha2_fn"));
        }

        // On wasm32 (target_arch == None), shared names `aes`/`sm4` do not imply `neon`.
        let mut wasm = orig.clone();
        crate::optimize_module_hooked_for_target(
            &mut wasm,
            OptLevel::O2,
            None,
            "wasm32-unknown-unknown",
            InlinePolicy::Default,
        );
        verify_module(&wasm).unwrap();
        assert!(calls(&wasm, "caller_aes", "neon_fn"), "aes must NOT imply neon on wasm32");
        assert!(calls(&wasm, "caller_sm4", "neon_fn"), "sm4 must NOT imply neon on wasm32");
    }

    #[test]
    fn vectorize_avx2_inlines_small_baseline_slice_helpers_past_max_size() {
        // Regression test for #1336: an explicit `#[target_feature(enable = "avx2")]`
        // caller (`vectorize_avx2`, small `orig_size`, `max_size ~ 3020`) first
        // adopts a large `#[inline(always)]` body (`big_alwaysinline`, pushing
        // `size > max_size`) and then directly calls small baseline acyclic leaf
        // slice helpers (`as_chunks_mut_2`, `chunks_exact_mut`, `chunks_mut_next`,
        // `as_chunks_4`). Because `vectorize_avx2` has `explicit_target_features`,
        // those helpers must still inline past `max_size`, while `noinline_leaf`
        // stays out of line.
        let mut src = String::from(
            r#"
decl @panic_cold() import cold noreturn
; Keep these helpers out of `tiny_callees` (`vanishes = false`, modeling multi-caller
; stdlib slice helpers in a real crate) so only `inline_into` judges them past `max_size`.
data @keep_helpers export rodata align 8 zero 24 reloc 0 @as_chunks_mut_2 reloc 8 @chunks_exact_mut reloc 16 @as_chunks_4

func @avx2_step(v256, v256) -> v256 local inlinehint target_features "avx2" {
block0(a: v256, b: v256):
  c = viadd.i32x8 a, b
  return c
}

; ~10-inst baseline leaf modeled on `<[u32]>::as_chunks_mut::<2>` (exported so `tiny_callees` cannot mask a miss).
func @as_chunks_mut_2(i64, i64) -> i64, i64 export inlinehint {
block0(ptr: i64, len: i64):
  k1 = iconst.i64 1
  k3 = iconst.i64 3
  n = ushr len, k1
  used = ishl n, k1
  off = ishl n, k3
  rem_ptr = iadd ptr, off
  rem_len = isub len, used
  x = iadd rem_ptr, rem_len
  y = iadd x, n
  z = iadd y, used
  return z, n
}

; ~15-inst baseline leaf with cold panic modeled on `<[u16]>::chunks_exact_mut`.
func @chunks_exact_mut(i64, i64, i64) -> i64, i64 export inlinehint {
block0(ptr: i64, len: i64, chunk: i64):
  brif chunk, block2, block1
block1: cold
  call @panic_cold()
  trap 1
block2:
  rem = urem len, chunk
  exact = isub len, rem
  k1 = iconst.i64 1
  bytes = ishl exact, k1
  end = iadd ptr, bytes
  a = iadd end, rem
  b = iadd a, exact
  return b, exact
}

; ~20-inst 5-block baseline leaf modeled on `<ChunksMut<f32> as Iterator>::next`
; (5 blocks > 4, so `tiny_callees` never handles it).
func @chunks_mut_next(i64, i64, i64) -> i64, i64 export inlinehint {
block0(ptr: i64, len: i64, chunk: i64):
  z = iconst.i64 0
  brif len, block2, block1
block1:
  return z, z
block2:
  take = umin len, chunk
  ok = icmp uge len, take
  brif ok, block3, block4
block3:
  k2 = iconst.i64 2
  bytes = ishl take, k2
  next_ptr = iadd ptr, bytes
  next_len = isub len, take
  out = iadd next_ptr, next_len
  return out, take
block4: cold
  call @panic_cold()
  trap 1
}

; ~10-inst baseline leaf modeled on `<[u16]>::as_chunks::<4>`.
func @as_chunks_4(i64, i64) -> i64, i64 export inlinehint {
block0(ptr: i64, len: i64):
  k2 = iconst.i64 2
  k3 = iconst.i64 3
  n = ushr len, k2
  used = ishl n, k2
  off = ishl n, k3
  rem_ptr = iadd ptr, off
  rem_len = isub len, used
  x = iadd rem_ptr, rem_len
  y = iadd x, n
  z = iadd y, used
  return z, n
}

func @noinline_leaf(i64) -> i64 export noinline {
block0(x: i64):
  k1 = iconst.i64 1
  r = iadd x, k1
  return r
}

func @big_alwaysinline(i64, i64) -> i64 local alwaysinline {
block0(len: i64, chunk: i64):
"#,
        );
        // Push `vectorize_avx2` past `max_size` (~3020) when it inlines `big_alwaysinline`.
        let mut pad = String::from("len");
        for k in 0..3400 {
            let next = format!("pad{k}");
            writeln!(src, "  {next} = iadd {pad}, chunk").unwrap();
            pad = next;
        }
        writeln!(
            src,
            r#"  return {pad}
}}

func @vectorize_avx2(i64, i64, i64, v256, v256) -> i64 export target_features "{AVX2_FEATURES}" explicit_target_features {{
block0(ptr: i64, len: i64, chunk: i64, a: v256, b: v256):
  pad = call @big_alwaysinline(len, chunk)
  v = call @avx2_step(a, b)
  p0, n0 = call @as_chunks_mut_2(ptr, len)
  p1, n1 = call @chunks_exact_mut(p0, len, chunk)
  k0 = iconst.i64 0
  jump block1(p1, n0, k0)
block1(acc: i64, i: i64, y: i64):
  done = icmp eq i, k0
  brif done, block5, block2
block2:
  np, take = call @chunks_mut_next(acc, len, chunk)
  is_first = icmp eq y, k0
  brif is_first, block3, block4
block3:
  s0 = iadd np, take
  jump block4b(s0)
block4:
  ap, an = call @as_chunks_4(np, take)
  s1 = iadd ap, an
  jump block4b(s1)
block4b(row_acc: i64):
  k1 = iconst.i64 1
  ni = isub i, k1
  ny = iadd y, k1
  nacc = iadd row_acc, pad
  jump block1(nacc, ni, ny)
block5:
  w = call @avx2_step(v, b)
  lane = extractlane.i64x4 w, 0
  r0 = iadd acc, lane
  r1 = iadd r0, n1
  r2 = call @noinline_leaf(r1)
  return r2
}}
"#
        )
        .unwrap();

        let orig = parse_module(&src).unwrap();
        verify_module(&orig).unwrap();
        let a = forge_interp::Val::v256(1, 2);
        let b = forge_interp::Val::v256(3, 4);
        let args = [
            forge_interp::Val::new(Type::I64, 64),
            forge_interp::Val::new(Type::I64, 8),
            forge_interp::Val::new(Type::I64, 4),
            a,
            b,
        ];
        for level in [OptLevel::O2, OptLevel::O3] {
            let mut opt = orig.clone();
            crate::optimize_module_hooked_for_target(
                &mut opt,
                level,
                None,
                "x86_64-unknown-linux-gnu",
                InlinePolicy::Default,
            );
            verify_module(&opt).unwrap();
            for helper in ["as_chunks_mut_2", "chunks_exact_mut", "chunks_mut_next", "as_chunks_4", "avx2_step"] {
                assert!(
                    !calls(&opt, "vectorize_avx2", helper),
                    "vectorize_avx2 must inline {helper} past max_size at {level:?}"
                );
            }
            assert!(
                calls(&opt, "vectorize_avx2", "noinline_leaf"),
                "noinline_leaf must stay out of line at {level:?}"
            );
            let want = forge_interp::run_outcome(&orig, orig.decls.func_by_name("vectorize_avx2").unwrap(), &args, 100_000);
            let got = forge_interp::run_outcome(&opt, opt.decls.func_by_name("vectorize_avx2").unwrap(), &args, 100_000);
            forge_interp::check_refines(&want, &got).unwrap();
        }
    }

    #[test]
    fn session_target_features_do_not_bypass_max_size_and_explicit_copy_cap() {
        // 1) Guard against `-C target-cpu=x86-64-v3` / `native` blast radius:
        //    an ordinary caller carrying session-level `target_features` (without
        //    `explicit_target_features`) past `max_size` MUST NOT trigger the
        //    `feature_caller_leaf` exemption.
        // 2) Even inside an explicit `#[target_feature]` caller past `max_size`,
        //    repeated calls to the same small leaf are bounded by
        //    `FEATURE_CALLER_LEAF_MAX_COPIES` so inlining cannot run away.
        let mut src = String::from(
            r#"
data @keep_leaf export rodata align 8 zero 8 reloc 0 @small_leaf

func @small_leaf(i64, i64) -> i64 export inlinehint {
block0(ptr: i64, len: i64):
  k1 = iconst.i64 1
  k3 = iconst.i64 3
  n = ushr len, k1
  used = ishl n, k1
  off = ishl n, k3
  rem_ptr = iadd ptr, off
  rem_len = isub len, used
  x = iadd rem_ptr, rem_len
  y = iadd x, n
  z = iadd y, used
  return z
}

func @big_alwaysinline(i64, i64) -> i64 local alwaysinline {
block0(a: i64, b: i64):
"#,
        );
        let mut pad = String::from("a");
        for k in 0..3400 {
            let next = format!("pad{k}");
            writeln!(src, "  {next} = iadd {pad}, b").unwrap();
            pad = next;
        }
        writeln!(
            src,
            r#"  return {pad}
}}

func @session_v3_caller(i64, i64) -> i64 export target_features "{AVX2_FEATURES}" {{
block0(a: i64, b: i64):
  p = call @big_alwaysinline(a, b)
  r = call @small_leaf(p, b)
  return r
}}

func @explicit_many_calls(i64, i64) -> i64 export target_features "{AVX2_FEATURES}" explicit_target_features {{
block0(a: i64, b: i64):
  v0 = call @big_alwaysinline(a, b)
"#
        )
        .unwrap();
        // Concrete literal count (> 8) so mutating `FEATURE_CALLER_LEAF_MAX_COPIES`
        // (currently 8) turns this test red.
        let total_calls = 12usize;
        for k in 0..total_calls {
            writeln!(src, "  v{} = call @small_leaf(v{k}, b)", k + 1).unwrap();
        }
        writeln!(src, "  return v{total_calls}\n}}").unwrap();

        let orig = parse_module(&src).unwrap();
        verify_module(&orig).unwrap();
        for level in [OptLevel::O2, OptLevel::O3] {
            let mut opt = orig.clone();
            crate::optimize_module_hooked_for_target(
                &mut opt,
                level,
                None,
                "x86_64-unknown-linux-gnu",
                InlinePolicy::Default,
            );
            verify_module(&opt).unwrap();
            assert!(
                calls(&opt, "session_v3_caller", "small_leaf"),
                "session-only target_features caller must NOT bypass max_size at {level:?}"
            );
            let many_id = opt.decls.func_by_name("explicit_many_calls").unwrap();
            let leaf_id = opt.decls.func_by_name("small_leaf").unwrap();
            let remaining = opt
                .body(many_id)
                .unwrap()
                .layout_insts()
                .filter(|&(_, i)| matches!(opt.body(many_id).unwrap().inst(i), InstData::Call { callee, .. } if *callee == leaf_id))
                .count();
            assert_eq!(
                remaining, 4,
                "explicit_many_calls must inline exactly 8 of 12 copies past max_size at {level:?}: {remaining} left"
            );
        }
    }

    #[test]
    fn feature_caller_leaf_rejects_stack_slot_callees_past_max_size() {
        // Past `max_size` in an explicit `#[target_feature]` caller,
        // `by_feature_caller_leaf` must admit zero-slot leaf helpers while
        // rejecting callees that retain a live stack slot (`dn.slot_bytes > 0`,
        // such as a 16-byte buffer), preventing stack traffic and 16-byte store
        // splitting inside large SIMD kernels.
        let mut src = String::from(
            r#"
data @keep_leaves export rodata align 8 zero 16 reloc 0 @zero_slot_leaf reloc 8 @slot16_leaf

func @zero_slot_leaf(i64, i64) -> i64 export inlinehint {
block0(ptr: i64, len: i64):
  k1 = iconst.i64 1
  k3 = iconst.i64 3
  n = ushr len, k1
  used = ishl n, k1
  off = ishl n, k3
  rem_ptr = iadd ptr, off
  rem_len = isub len, used
  x = iadd rem_ptr, rem_len
  y = iadd x, n
  z = iadd y, used
  return z
}

; Small acyclic leaf retaining a live 16-byte stack slot (dynamic offset keeps
; SROA from scalarizing `ss0`, so `dn.slot_bytes == 16` while `dn.cost <= 24`).
func @slot16_leaf(i64, i64, i64) -> i64 export inlinehint {
  ss0 = slot 16 align 16
block0(a: i64, b: i64, idx: i64):
  p0 = stack_addr ss0
  p8 = stack_addr ss0+8
  store notrap a, p0
  store notrap b, p8
  k8 = iconst.i64 8
  off = band idx, k8
  q = iadd p0, off
  v = load.i64 notrap q
  w = bxor v, a
  r = iadd w, b
  return r
}

func @big_alwaysinline(i64, i64) -> i64 local alwaysinline {
block0(a: i64, b: i64):
"#,
        );
        let mut pad = String::from("a");
        for k in 0..3400 {
            let next = format!("pad{k}");
            writeln!(src, "  {next} = iadd {pad}, b").unwrap();
            pad = next;
        }
        writeln!(
            src,
            r#"  return {pad}
}}

func @explicit_past_max_size(i64, i64, i64) -> i64 export target_features "{AVX2_FEATURES}" explicit_target_features {{
block0(a: i64, b: i64, idx: i64):
  p = call @big_alwaysinline(a, b)
  r0 = call @zero_slot_leaf(p, b)
  r1 = call @slot16_leaf(r0, b, idx)
  return r1
}}
"#
        )
        .unwrap();

        let orig = parse_module(&src).unwrap();
        verify_module(&orig).unwrap();
        let args = [
            forge_interp::Val::new(Type::I64, 17),
            forge_interp::Val::new(Type::I64, 5),
            forge_interp::Val::new(Type::I64, 8),
        ];
        for level in [OptLevel::O2, OptLevel::O3] {
            let mut opt = orig.clone();
            crate::optimize_module_hooked_for_target(
                &mut opt,
                level,
                None,
                "x86_64-unknown-linux-gnu",
                InlinePolicy::Default,
            );
            verify_module(&opt).unwrap();
            let slot16_id = opt.decls.func_by_name("slot16_leaf").unwrap();
            let slot16_body = opt.body(slot16_id).unwrap();
            assert!(
                slot16_body.slots.iter().any(|s| s.size == 16)
                    && slot16_body.layout_insts().any(|(_, i)| matches!(slot16_body.inst(i), InstData::StackAddr { .. })),
                "slot16_leaf must retain its 16-byte stack slot so dn.slot_bytes > 0 is exercised at {level:?}"
            );
            assert!(
                callee_cost(slot16_body, &opt.decls, 0, &[]) <= REPEAT_NOLOOP_COST,
                "slot16_leaf must stay within REPEAT_NOLOOP_COST so only dn.slot_bytes == 0 rejects it"
            );
            assert!(
                !calls(&opt, "explicit_past_max_size", "zero_slot_leaf"),
                "zero-slot leaf helper must inline past max_size into explicit target_feature caller at {level:?}"
            );
            assert!(
                calls(&opt, "explicit_past_max_size", "slot16_leaf"),
                "16-byte stack-slot leaf must NOT inline past max_size into explicit target_feature caller at {level:?}"
            );
            let want = forge_interp::run_outcome(&orig, orig.decls.func_by_name("explicit_past_max_size").unwrap(), &args, 100_000);
            let got = forge_interp::run_outcome(&opt, opt.decls.func_by_name("explicit_past_max_size").unwrap(), &args, 100_000);
            forge_interp::check_refines(&want, &got).unwrap();
        }
    }

    #[test]
    fn feature_caller_leaf_enforces_room_budget_and_max_caller_size() {
        // Exercise both remaining bounds on `by_feature_caller_leaf` with
        // concrete literals so mutating `FEATURE_CALLER_LEAF_ROOM` (1500) or
        // `MAX_CALLER_SIZE` (60_000) turns the test red:
        // 1) `room_budget_caller` sits past `max_size` (~3400 insts, well below
        //    60_000) and calls 12 distinct zero-slot leaves 8 times each (96
        //    calls total, each callee within the 8-copy cap). Each leaf costs
        //    20 (`<= REPEAT_NOLOOP_COST`), so 96 * 20 = 1920 > 1500: only
        //    floor(1500 / 20) = 75 calls may inline, leaving 21 out of line.
        // 2) `huge_caller` adopts 4 copies of a 15_100-inst `alwaysinline`
        //    chunk (> 60_000 insts), so even a single call to `@leaf_0` (zero
        //    prior leaf budget used) must stay out of line.
        const NUM_LEAVES: usize = 12;
        const CALLS_PER_LEAF: usize = 8;
        let mut src = String::new();
        write!(
            src,
            "data @keep_leaves export rodata align 8 zero {}",
            NUM_LEAVES * 8
        )
        .unwrap();
        for i in 0..NUM_LEAVES {
            write!(src, " reloc {} @leaf_{i}", i * 8).unwrap();
        }
        src.push('\n');
        for i in 0..NUM_LEAVES {
            let body = chain("v", "x0", "y", 9);
            write!(
                src,
                "func @leaf_{i}(i64, i64) -> i64 export inlinehint {{\nblock0(x: i64, y: i64):\n  c = iconst.i64 {}\n  x0 = bxor x, c\n{body}  return v9\n}}\n",
                i + 1
            )
            .unwrap();
        }
        src.push_str("func @big_alwaysinline(i64, i64) -> i64 local alwaysinline {\nblock0(a: i64, b: i64):\n");
        let mut pad = String::from("a");
        for k in 0..3400 {
            let next = format!("pad{k}");
            writeln!(src, "  {next} = iadd {pad}, b").unwrap();
            pad = next;
        }
        writeln!(src, "  return {pad}\n}}").unwrap();

        src.push_str("func @chunk_alwaysinline(i64, i64) -> i64 local alwaysinline {\nblock0(a: i64, b: i64):\n");
        let mut cpad = String::from("a");
        for k in 0..15_100 {
            let next = format!("cpad{k}");
            writeln!(src, "  {next} = iadd {cpad}, b").unwrap();
            cpad = next;
        }
        writeln!(src, "  return {cpad}\n}}").unwrap();

        writeln!(
            src,
            "func @room_budget_caller(i64, i64) -> i64 export target_features \"{AVX2_FEATURES}\" explicit_target_features {{\nblock0(a: i64, b: i64):\n  v0 = call @big_alwaysinline(a, b)"
        )
        .unwrap();
        let mut step = 0usize;
        for i in 0..NUM_LEAVES {
            for _ in 0..CALLS_PER_LEAF {
                writeln!(src, "  v{} = call @leaf_{i}(v{step}, b)", step + 1).unwrap();
                step += 1;
            }
        }
        writeln!(src, "  return v{step}\n}}").unwrap();

        writeln!(
            src,
            "func @huge_caller(i64, i64) -> i64 export target_features \"{AVX2_FEATURES}\" explicit_target_features {{\nblock0(a: i64, b: i64):\n  h0 = call @chunk_alwaysinline(a, b)\n  h1 = call @chunk_alwaysinline(h0, b)\n  h2 = call @chunk_alwaysinline(h1, b)\n  h3 = call @chunk_alwaysinline(h2, b)\n  r = call @leaf_0(h3, b)\n  return r\n}}"
        )
        .unwrap();

        let orig = parse_module(&src).unwrap();
        verify_module(&orig).unwrap();
        let mut opt = orig.clone();
        crate::optimize_module_hooked_for_target(
            &mut opt,
            OptLevel::O2,
            None,
            "x86_64-unknown-linux-gnu",
            InlinePolicy::Default,
        );
        verify_module(&opt).unwrap();

        let leaf_ids: Vec<_> = (0..NUM_LEAVES)
            .map(|i| opt.decls.func_by_name(&format!("leaf_{i}")).unwrap())
            .collect();
        let room_id = opt.decls.func_by_name("room_budget_caller").unwrap();
        let room_body = opt.body(room_id).unwrap();
        let remaining = room_body
            .layout_insts()
            .filter(|&(_, i)| matches!(room_body.inst(i), InstData::Call { callee, .. } if leaf_ids.contains(callee)))
            .count();
        let total_calls = NUM_LEAVES * CALLS_PER_LEAF;
        let inlined = total_calls - remaining;
        assert!(
            inlined > 0 && remaining > 0,
            "room_budget_caller must inline some leaves and stop at FEATURE_CALLER_LEAF_ROOM: {inlined} inlined, {remaining} left"
        );
        // Each leaf has cost 20 (`c = iconst` + `x0 = bxor` + 9*2 `chain` = 20):
        // floor(1500 / 20) = 75 inlined, 21 left.
        assert_eq!(
            inlined, 75,
            "room_budget_caller must stop at FEATURE_CALLER_LEAF_ROOM (1500): {inlined} inlined, {remaining} left"
        );
        let huge_id = opt.decls.func_by_name("huge_caller").unwrap();
        let huge_size = inline_cost(opt.body(huge_id).unwrap());
        assert!(
            huge_size > 60_000,
            "huge_caller must exceed MAX_CALLER_SIZE (60_000), got {huge_size}"
        );
        assert!(
            calls(&opt, "huge_caller", "leaf_0"),
            "huge_caller (> 60_000 insts) must respect MAX_CALLER_SIZE and keep leaf_0 out of line"
        );
    }

    #[test]
    fn xcrate_small_leaf_inlines_into_target_feature_caller() {
        // Under whole-program (`pre_opt = true`), a cross-module small acyclic
        // leaf (cost ~17, above `XCRATE_THRESHOLD = 8`, `<= REPEAT_NOLOOP_COST = 24`)
        // called directly from an explicit `#[target_feature]` function (at O2 or
        // in a rare switch arm at O3) must still inline to avoid `vzeroupper` /
        // spill calls, whereas an identical caller with only session-level
        // `target_features` (no `explicit_target_features`) must keep it out of line.
        let body17 = chain("v", "x", "y", 8);
        let src = format!(
            r#"
data @keep_slice export rodata align 8 zero 16 reloc 0 @slice_helper reloc 8 @slot16_helper
func @slice_helper(i64, i64) -> i64 export inlinehint {{
block0(x: i64, y: i64):
{body17}  return v8
}}
func @slot16_helper(i64, i64, i64) -> i64 export inlinehint {{
  ss0 = slot 16 align 16
block0(a: i64, b: i64, idx: i64):
  p0 = stack_addr ss0
  p8 = stack_addr ss0+8
  store notrap a, p0
  store notrap b, p8
  k8 = iconst.i64 8
  off = band idx, k8
  q = iadd p0, off
  v = load.i64 notrap q
  w = bxor v, a
  r = iadd w, b
  return r
}}
func @avx2_caller(i64, i64, i64) -> i64 export target_features "{AVX2_FEATURES}" explicit_target_features {{
block0(tag: i64, x: i64, y: i64):
  switch tag, block8 [0: block1, 1: block2, 2: block3, 3: block4, 4: block5, 5: block6, 6: block7]
block1:
  r1 = call @slice_helper(x, y)
  r2 = call @slot16_helper(r1, y, tag)
  return r2
block2:
  return x
block3:
  return y
block4:
  a4 = iadd x, y
  return a4
block5:
  a5 = isub x, y
  return a5
block6:
  a6 = bxor x, y
  return a6
block7:
  a7 = bor x, y
  return a7
block8:
  a8 = band x, y
  return a8
}}
func @session_v3_caller(i64, i64, i64) -> i64 export target_features "{AVX2_FEATURES}" {{
block0(tag: i64, x: i64, y: i64):
  switch tag, block8 [0: block1, 1: block2, 2: block3, 3: block4, 4: block5, 5: block6, 6: block7]
block1:
  r1 = call @slice_helper(x, y)
  return r1
block2:
  return x
block3:
  return y
block4:
  a4 = iadd x, y
  return a4
block5:
  a5 = isub x, y
  return a5
block6:
  a6 = bxor x, y
  return a6
block7:
  a7 = bor x, y
  return a7
block8:
  a8 = band x, y
  return a8
}}
"#
        );
        let orig = parse_module(&src).unwrap();
        verify_module(&orig).unwrap();
        for level in [OptLevel::O2, OptLevel::O3] {
            let mut m = orig.clone();
            m.decls.x86_64 = true;
            let sh = m.decls.func_by_name("slice_helper").unwrap();
            let s16 = m.decls.func_by_name("slot16_helper").unwrap();
            let ac = m.decls.func_by_name("avx2_caller").unwrap();
            let sv = m.decls.func_by_name("session_v3_caller").unwrap();
            m.decls.home = vec![0; m.decls.funcs.len()];
            m.decls.home[sh.index()] = 1;
            m.decls.home[s16.index()] = 1;
            m.decls.home[ac.index()] = 2;
            m.decls.home[sv.index()] = 2;
            m.bodies[sh.index()].as_mut().unwrap().pre_opt = true;
            m.bodies[s16.index()].as_mut().unwrap().pre_opt = true;
            m.bodies[ac.index()].as_mut().unwrap().pre_opt = true;
            m.bodies[sv.index()].as_mut().unwrap().pre_opt = true;
            optimize_module_with_inlining(&mut m, level);
            verify_module(&m).unwrap();
            assert!(
                !calls(&m, "avx2_caller", "slice_helper"),
                "xcrate small zero-slot leaf must inline into explicit target_feature caller at {level:?}:\n{m}"
            );
            assert!(
                calls(&m, "avx2_caller", "slot16_helper"),
                "xcrate 16-byte stack-slot leaf must NOT trigger xlimit floor in explicit target_feature caller at {level:?}:\n{m}"
            );
            assert!(
                calls(&m, "session_v3_caller", "slice_helper"),
                "xcrate small leaf must NOT trigger xlimit floor in session-only target_features caller at {level:?}:\n{m}"
            );
        }
    }

    /// A call of a function whose body only returns does nothing, even
    /// when the function is `noinline`: LLVM marks such a call trivially
    /// dead once function attributes are inferred, and Forge should too.
    #[test]
    fn calls_to_empty_functions_are_removed() {
        let mut m = parse_module(r#"
func @marker() local noinline {
block0:
  return
}
func @work(i64) -> i64 local noinline {
block0(v0: i64):
  return v0
}
func @caller(i64) -> i64 export {
block0(v0: i64):
  call @marker()
  r = call @work(v0)
  return r
}
"#).unwrap();
        optimize_module_with_inlining(&mut m, OptLevel::O2);
        let caller = m.decls.func_by_name("caller").unwrap();
        let text = forge_ir::print::function_to_string(m.body(caller).unwrap(), Some(&m.decls));
        assert!(!text.contains("call @marker"), "{text}");
        assert!(text.contains("call @work"), "{text}");
    }

    #[test]
    fn aarch64_session_target_features_preserve_intra_crate_inlining() {
        let src = r#"
func @dep_baseline(i64) -> i64 local inlinehint {
block0(x: i64):
  k = iconst.i64 3
  r = iadd x, k
  return r
}

func @sess_helper(i64) -> i64 local inlinehint target_features "crc,dotprod,fp16,lse" {
block0(x: i64):
  k = iconst.i64 5
  r = imul x, k
  return r
}

func @sha3_helper(i64) -> i64 local alwaysinline target_features "crc,dotprod,fp16,lse,sha3" explicit_target_features {
block0(x: i64):
  k = iconst.i64 7
  r = bxor x, k
  return r
}

func @sess_caller(i64) -> i64 export target_features "crc,dotprod,fp16,lse" {
block0(x: i64):
  a = call @dep_baseline(x)
  b = call @sess_helper(a)
  c = call @sha3_helper(b)
  return c
}

func @sha3_caller(i64) -> i64 export target_features "crc,dotprod,fp16,lse,sha3" explicit_target_features {
block0(x: i64):
  a = call @sess_helper(x)
  b = call @sha3_helper(a)
  return b
}
"#;
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        for level in [OptLevel::O2, OptLevel::O3] {
            let mut opt = orig.clone();
            crate::optimize_module_hooked_for_target(
                &mut opt,
                level,
                None,
                "aarch64-unknown-linux-gnu",
                InlinePolicy::Default,
            );
            verify_module(&opt).unwrap();
            assert!(!calls(&opt, "sess_caller", "dep_baseline"), "baseline dep should inline into session caller at {level:?}:\n{opt}");
            assert!(!calls(&opt, "sess_caller", "sess_helper"), "intra-crate session helper should inline at {level:?}:\n{opt}");
            assert!(calls(&opt, "sess_caller", "sha3_helper"), "sha3 helper must NOT inline into session-only caller at {level:?}:\n{opt}");
            assert!(!calls(&opt, "sha3_caller", "sess_helper"), "session helper should inline into sha3 caller at {level:?}:\n{opt}");
            assert!(!calls(&opt, "sha3_caller", "sha3_helper"), "sha3 helper should inline into sha3 caller at {level:?}:\n{opt}");
        }
    }

    /// At O3 on native targets, a compact small-stack `#[inline]` helper
    /// called in separate non-rare blocks of a loop gets `REPEAT_MAX + 2`
    /// copies (covering repeated `str::find(char)` / `SplitInternal::next`
    /// loops in #1408), while non-loop callers, O2, and wasm32 keep
    /// `REPEAT_MAX`.
    #[test]
    fn o3_hinted_loop_helper_gets_extra_repeat_budget_only_in_hot_loops() {
        if crate::options().inline_threshold.is_some() {
            return;
        }
        let body = chain("v", "x", "y", 28); // cost ~57: in (REPEAT_COST, REPEAT_HINT_LOOP_COST]
        let src = format!(
            r#"decl @sink(i64) import nounwind
func @hint_helper(i64, i64) -> i64 local inlinehint {{
block0(x: i64, y: i64):
{body}  return v28
}}
func @loop_caller(i64, i64) -> i64 export {{
block0(x: i64, n: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  jump block1(x, n)
block1(acc: i64, i: i64):
  r0 = call @hint_helper(acc, i)
  c0 = icmp ne r0, z
  brif c0, block2(r0), block3(acc)
block2(a1: i64):
  call @sink(a1)
  a1b = iadd a1, one
  jump block3(a1b)
block3(a2: i64):
  r1 = call @hint_helper(a2, i)
  c1 = icmp ne r1, z
  brif c1, block4(r1), block5(a2)
block4(a3: i64):
  call @sink(a3)
  a3b = iadd a3, one
  jump block5(a3b)
block5(a4: i64):
  r2 = call @hint_helper(a4, i)
  c2 = icmp ne r2, z
  brif c2, block6(r2), block7(a4)
block6(a5: i64):
  call @sink(a5)
  a5b = iadd a5, one
  jump block7(a5b)
block7(a6: i64):
  r3 = call @hint_helper(a6, i)
  c3 = icmp ne r3, z
  brif c3, block8(r3), block9(a6)
block8(a7: i64):
  call @sink(a7)
  a7b = iadd a7, one
  jump block9(a7b)
block9(a8: i64):
  r4 = call @hint_helper(a8, i)
  i2 = isub i, one
  brif i2, block1(r4, i2), block10(r4)
block10(out: i64):
  return out
}}
func @nonloop_caller(i64, i64) -> i64 export {{
block0(x: i64, y: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  r0 = call @hint_helper(x, y)
  c0 = icmp ne r0, z
  brif c0, block1(r0), block2(x)
block1(a1: i64):
  call @sink(a1)
  a1b = iadd a1, one
  jump block2(a1b)
block2(a2: i64):
  r1 = call @hint_helper(a2, y)
  c1 = icmp ne r1, z
  brif c1, block3(r1), block4(a2)
block3(a3: i64):
  call @sink(a3)
  a3b = iadd a3, one
  jump block4(a3b)
block4(a4: i64):
  r2 = call @hint_helper(a4, y)
  c2 = icmp ne r2, z
  brif c2, block5(r2), block6(a4)
block5(a5: i64):
  call @sink(a5)
  a5b = iadd a5, one
  jump block6(a5b)
block6(a6: i64):
  r3 = call @hint_helper(a6, y)
  call @sink(r3)
  out = iadd r3, a6
  return out
}}
"#
        );
        let orig = parse_module(&src).unwrap();
        verify_module(&orig).unwrap();
        let count_calls = |m: &Module, caller: &str, callee: &str| {
            let f = m.body(m.decls.func_by_name(caller).unwrap()).unwrap();
            let cid = m.decls.func_by_name(callee).unwrap();
            f.layout_insts()
                .filter(|&(_, i)| matches!(*f.inst(i), InstData::Call { callee, .. } if callee == cid))
                .count()
        };

        // Native O3: loop caller takes REPEAT_MAX + 2 = 4 of 5 sites (1 left);
        // non-loop caller stays capped at REPEAT_MAX = 2 of 4 sites (2 left).
        let mut o3 = orig.clone();
        optimize_module_with_inlining(&mut o3, OptLevel::O3);
        verify_module(&o3).unwrap();
        assert_eq!(
            count_calls(&o3, "loop_caller", "hint_helper"),
            5 - (REPEAT_MAX + 2) as usize,
            "loop caller must take REPEAT_MAX + 2 copies at O3:\n{o3}"
        );
        assert_eq!(
            count_calls(&o3, "nonloop_caller", "hint_helper"),
            4 - REPEAT_MAX as usize,
            "non-loop caller must keep REPEAT_MAX at O3:\n{o3}"
        );

        // Native O2: loop caller stays capped at REPEAT_MAX = 2 of 5 sites (3 left).
        let mut o2 = orig.clone();
        optimize_module_with_inlining(&mut o2, OptLevel::O2);
        verify_module(&o2).unwrap();
        assert_eq!(
            count_calls(&o2, "loop_caller", "hint_helper"),
            5 - REPEAT_MAX as usize,
            "loop caller must keep REPEAT_MAX at O2:\n{o2}"
        );

        // wasm32 O3: loop caller stays capped at REPEAT_MAX = 2 of 5 sites (3 left).
        let mut wasm = orig.clone();
        wasm.decls.ptr_32 = true;
        for f in wasm.bodies.iter_mut().flatten() {
            f.ptr_32 = true;
        }
        optimize_module_with_inlining(&mut wasm, OptLevel::O3);
        verify_module(&wasm).unwrap();
        assert_eq!(
            count_calls(&wasm, "loop_caller", "hint_helper"),
            5 - REPEAT_MAX as usize,
            "wasm32 loop caller must keep REPEAT_MAX at O3:\n{wasm}"
        );
    }

    /// The O3 hinted loop repeat budget (`REPEAT_MAX + 2`) must not admit
    /// helpers that exceed `REPEAT_HINT_LOOP_COST`, `REPEAT_HINT_LOOP_MAX_SLOTS`,
    /// or `REPEAT_HINT_LOOP_MAX_CALLS`.
    #[test]
    fn o3_hinted_loop_repeat_budget_respects_cost_slot_and_call_guards() {
        if crate::options().inline_threshold.is_some() {
            return;
        }
        let big_body = chain("v", "x", "y", 62); // cost ~127 > REPEAT_HINT_LOOP_COST (110)
        let med_body = chain("v", "x", "y", 28); // cost ~60 <= REPEAT_HINT_LOOP_COST (110)
        let loop_caller = |name: &str, callee: &str| {
            format!(
                r#"func @{name}(i64, i64) -> i64 export {{
block0(x: i64, n: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  jump block1(x, n)
block1(acc: i64, i: i64):
  r0 = call @{callee}(acc, i)
  c0 = icmp ne r0, z
  brif c0, block2(r0), block3(acc)
block2(a1: i64):
  call @sink(a1)
  a1b = iadd a1, one
  jump block3(a1b)
block3(a2: i64):
  r1 = call @{callee}(a2, i)
  c1 = icmp ne r1, z
  brif c1, block4(r1), block5(a2)
block4(a3: i64):
  call @sink(a3)
  a3b = iadd a3, one
  jump block5(a3b)
block5(a4: i64):
  r2 = call @{callee}(a4, i)
  c2 = icmp ne r2, z
  brif c2, block6(r2), block7(a4)
block6(a5: i64):
  call @sink(a5)
  a5b = iadd a5, one
  jump block7(a5b)
block7(a6: i64):
  r3 = call @{callee}(a6, i)
  i2 = isub i, one
  brif i2, block1(r3, i2), block8(r3)
block8(out: i64):
  return out
}}
"#
            )
        };
        let src = format!(
            r#"decl @sink(i64) import nounwind
func @big_cost_hint(i64, i64) -> i64 local inlinehint {{
block0(x: i64, y: i64):
{big_body}  call @sink(v62)
  return v62
}}
func @big_slot_hint(i64, i64) -> i64 local inlinehint {{
  ss0 = slot 128 align 8
block0(x: i64, y: i64):
  p0 = stack_addr ss0
  mask = iconst.i64 120
  off = band x, mask
  ptr = iadd p0, off
  store notrap x, ptr
{med_body}  ld = load.i64 notrap ptr
  out = iadd v28, ld
  return out
}}
func @multi_call_hint(i64, i64) -> i64 local inlinehint {{
block0(x: i64, y: i64):
{med_body}  call @sink(v28)
  call @sink(x)
  call @sink(y)
  return v28
}}
{}{}{}"#,
            loop_caller("caller_big_cost", "big_cost_hint"),
            loop_caller("caller_big_slot", "big_slot_hint"),
            loop_caller("caller_multi_call", "multi_call_hint"),
        );
        let mut m = parse_module(&src).unwrap();
        verify_module(&m).unwrap();
        optimize_module_with_inlining(&mut m, OptLevel::O3);
        verify_module(&m).unwrap();

        let big_cost_body = m.body(m.decls.func_by_name("big_cost_hint").unwrap()).unwrap();
        let big_cost = callee_cost(big_cost_body, &m.decls, 0, &[]);
        assert!(big_cost > REPEAT_HINT_LOOP_COST, "big_cost_hint cost must exceed REPEAT_HINT_LOOP_COST, got {big_cost}");

        let big_slot_body = m.body(m.decls.func_by_name("big_slot_hint").unwrap()).unwrap();
        let big_slot_cost = callee_cost(big_slot_body, &m.decls, 0, &[]);
        let big_slot_bytes: u32 = big_slot_body.slots.iter().fold(0u32, |acc, s| acc.saturating_add(s.size));
        assert!(big_slot_cost > REPEAT_COST && big_slot_cost <= REPEAT_HINT_LOOP_COST, "got {big_slot_cost}");
        assert!(big_slot_bytes > REPEAT_HINT_LOOP_MAX_SLOTS, "big_slot_hint must keep its 128-byte slot");

        let multi_call_body = m.body(m.decls.func_by_name("multi_call_hint").unwrap()).unwrap();
        let multi_call_cost = callee_cost(multi_call_body, &m.decls, 0, &[]);
        assert!(multi_call_cost > REPEAT_COST && multi_call_cost <= REPEAT_HINT_LOOP_COST, "got {multi_call_cost}");

        for (caller, callee) in [
            ("caller_big_cost", "big_cost_hint"),
            ("caller_big_slot", "big_slot_hint"),
            ("caller_multi_call", "multi_call_hint"),
        ] {
            let f = m.body(m.decls.func_by_name(caller).unwrap()).unwrap();
            let cid = m.decls.func_by_name(callee).unwrap();
            let remaining = f
                .layout_insts()
                .filter(|&(_, i)| matches!(*f.inst(i), InstData::Call { callee, .. } if callee == cid))
                .count();
            assert_eq!(
                remaining,
                4 - REPEAT_MAX as usize,
                "{caller} must stay capped at REPEAT_MAX for {callee}:\n{m}"
            );
        }
    }

    #[test]
    fn pgo_cold_untrained_caller_inlines_single_site_local_and_tiny_helpers() {
        // Build a non-trivial chain that cannot fold away in instcombine.
        let chain = |n: usize| {
            let mut body = String::new();
            let _ = writeln!(body, "  k = iconst.i64 3");
            let _ = writeln!(body, "  v0 = imul x, k");
            for i in 1..n {
                if i % 2 == 1 {
                    let _ = writeln!(body, "  v{i} = bxor v{}, x", i - 1);
                } else {
                    let _ = writeln!(body, "  v{i} = imul v{}, k", i - 1);
                }
            }
            body
        };

        // `single_local`: ~40 insts (> TINY_MAX=24, <= PGO_COLD_SINGLE_SITE_THRESHOLD=120),
        // local with 1 call site in untrained `cold_caller`. Must inline and vanish.
        // `huge_single_local`: ~150 insts (> PGO_COLD_SINGLE_SITE_THRESHOLD=120),
        // local with 1 call site in untrained `cold_caller`. Must stay out of line.
        // `tiny_small`: 3 insts, exported (multi-caller). Must inline.
        // `tiny_wrap`: 7 insts (> TINY_SLACK+2, <= PGO_COLD_FUNC_TINY_SLACK+2),
        // exported (so `tiny_callees` cannot inline it). Must inline via `should_inline`.
        // `large_shared`: ~36 insts, exported (multi-site). Must stay out of line.
        // `never_local`: 3 insts, local single-site, `noinline`. Must stay out of line.
        let src = format!(
            r#"func @single_local(i64) -> i64 local {{
block0(x: i64):
{}  return v39
}}
func @huge_single_local(i64) -> i64 local {{
block0(x: i64):
{}  return v149
}}
func @tiny_small(i64) -> i64 export {{
block0(x: i64):
  k = iconst.i64 7
  a = imul x, k
  b = bxor a, x
  c = iadd b, k
  return c
}}
func @tiny_wrap(i64) -> i64 export {{
block0(x: i64):
{}  return v6
}}
func @large_shared(i64) -> i64 export {{
block0(x: i64):
{}  return v35
}}
func @never_local(i64) -> i64 local noinline {{
block0(x: i64):
  k = iconst.i64 5
  a = iadd x, k
  b = bxor a, x
  return b
}}
func @cold_caller(i64) -> i64 export {{
block0(x: i64):
  r1 = call @single_local(x)
  r2 = call @huge_single_local(r1)
  r3 = call @tiny_small(r2)
  r4 = call @tiny_wrap(r3)
  r5 = call @large_shared(r4)
  r6 = call @never_local(r5)
  return r6
}}
func @other_cold_caller(i64) -> i64 export {{
block0(x: i64):
  r1 = call @large_shared(x)
  return r1
}}
"#,
            chain(40),
            chain(150),
            chain(7),
            chain(36),
        );

        let mut m = parse_module(&src).unwrap();
        verify_module(&m).unwrap();
        for body in m.bodies.iter_mut().flatten() {
            body.pgo_entry_count = Some(0);
            body.pgo_block_counts = vec![0; body.blocks.len()];
        }
        let before = m.clone();

        optimize_module_with_inlining(&mut m, OptLevel::O3);
        verify_module(&m).unwrap();

        let caller_id = m.decls.func_by_name("cold_caller").unwrap();
        let caller = m.body(caller_id).unwrap();
        let calls_fn = |name: &str| {
            let cid = m.decls.func_by_name(name).unwrap();
            caller
                .layout_insts()
                .any(|(_, i)| matches!(*caller.inst(i), InstData::Call { callee, .. } if callee == cid))
        };

        assert!(!calls_fn("single_local"), "untrained caller must inline single-site local callee:\n{m}");
        assert!(
            m.body(m.decls.func_by_name("single_local").unwrap()).is_none(),
            "inlined single-site local callee must be removed as dead"
        );
        assert!(calls_fn("huge_single_local"), "untrained caller must not inline huge single-site callee:\n{m}");
        assert!(!calls_fn("tiny_small"), "untrained caller must inline 3-inst tiny helper:\n{m}");
        assert!(!calls_fn("tiny_wrap"), "untrained caller must inline 7-inst tiny helper:\n{m}");
        assert!(calls_fn("large_shared"), "untrained caller must not inline large multi-site callee:\n{m}");
        assert!(calls_fn("never_local"), "untrained caller must never inline noinline callee:\n{m}");

        // Check semantic equivalence via interpreter.
        let mut i1 = forge_interp::Interpreter::new(&before);
        let mut i2 = forge_interp::Interpreter::new(&m);
        for x in [0i64, 1, 7, -42, 12345] {
            let a = i1.call("cold_caller", &[forge_interp::Val::i64(x)]).unwrap();
            let b = i2.call("cold_caller", &[forge_interp::Val::i64(x)]).unwrap();
            assert_eq!(a, b, "semantic mismatch for x={x}");
        }
    }

    #[test]
    fn pgo_hot_caller_cold_block_keeps_single_site_handler_out_of_line_but_inlines_tiny() {
        let mut handler_body = String::new();
        let _ = writeln!(handler_body, "  k = iconst.i64 3");
        let _ = writeln!(handler_body, "  v0 = imul x, k");
        for i in 1..40 {
            if i % 2 == 1 {
                let _ = writeln!(handler_body, "  v{i} = bxor v{}, x", i - 1);
            } else {
                let _ = writeln!(handler_body, "  v{i} = imul v{}, k", i - 1);
            }
        }

        // `hot_caller` has `pgo_entry_count == Some(10_000)`:
        // - `block1` is hot (10_000).
        // - `block2` is PGO-cold (`count == 0`, `PgoSite::ColdBlock`, NOT statically `cold`), calling:
        //   * `single_err_handler`: 40-inst single-site local function (NOT marked `cold`).
        //     Must NOT inline into hot caller's cold block (preserves hot I-cache density).
        //   * `tiny_cold_helper`: 2-inst exported helper (`<= call_overhead + PGO_COLD_BLOCK_TINY_SLACK`).
        //     Must inline (smaller than the call sequence itself).
        //   * `never_tiny`: 1-inst `noinline` helper. Must NOT inline.
        // - `block3` is PGO-cold (`count == 0`) calling `single_cold_handler` (explicitly `cold`).
        //   Must NOT inline.
        let src = format!(
            r#"func @single_err_handler(i64) -> i64 local {{
block0(x: i64):
{handler_body}  return v39
}}
func @single_cold_handler(i64) -> i64 local cold {{
block0(x: i64):
{handler_body}  return v39
}}
func @tiny_cold_helper(i64) -> i64 export {{
block0(x: i64):
  k = iconst.i64 11
  a = iadd x, k
  b = bxor a, x
  return b
}}
func @never_tiny(i64) -> i64 local noinline {{
block0(x: i64):
  k = iconst.i64 1
  a = iadd x, k
  return a
}}
func @hot_caller(i64, i8) -> i64 export {{
block0(x: i64, mode: i8):
  switch mode, block1 [1: block2, 2: block3]
block1:
  k = iconst.i64 2
  r = imul x, k
  return r
block2:
  e1 = call @single_err_handler(x)
  e2 = call @tiny_cold_helper(e1)
  e3 = call @never_tiny(e2)
  return e3
block3:
  c1 = call @single_cold_handler(x)
  return c1
}}
"#
        );

        let mut m = parse_module(&src).unwrap();
        verify_module(&m).unwrap();
        for name in ["single_err_handler", "single_cold_handler", "tiny_cold_helper", "never_tiny"] {
            let id = m.decls.func_by_name(name).unwrap();
            let f = m.bodies[id.index()].as_mut().unwrap();
            f.pgo_entry_count = Some(0);
            f.pgo_block_counts = vec![0; f.blocks.len()];
        }
        let caller_id = m.decls.func_by_name("hot_caller").unwrap();
        {
            let c = m.bodies[caller_id.index()].as_mut().unwrap();
            c.pgo_entry_count = Some(10_000);
            c.pgo_block_counts = vec![10_000, 10_000, 0, 0];
        }
        let before = m.clone();

        optimize_module_with_inlining(&mut m, OptLevel::O3);
        verify_module(&m).unwrap();

        let caller = m.body(caller_id).unwrap();
        let calls_fn = |name: &str| {
            let cid = m.decls.func_by_name(name).unwrap();
            caller
                .layout_insts()
                .any(|(_, i)| matches!(*caller.inst(i), InstData::Call { callee, .. } if callee == cid))
        };

        assert!(
            calls_fn("single_err_handler"),
            "hot caller's cold block must NOT inline medium/large single-site error handler:\n{m}"
        );
        assert!(
            calls_fn("single_cold_handler"),
            "hot caller's cold block must NOT inline explicitly cold single-site handler:\n{m}"
        );
        assert!(
            !calls_fn("tiny_cold_helper"),
            "hot caller's cold block should inline tiny size-reducing helper:\n{m}"
        );
        assert!(
            calls_fn("never_tiny"),
            "hot caller's cold block must never inline noinline helper:\n{m}"
        );

        let mut i1 = forge_interp::Interpreter::new(&before);
        let mut i2 = forge_interp::Interpreter::new(&m);
        for (x, mode) in [(7, 0), (7, 1), (7, 2), (0, 1), (-5, 2), (99, 0)] {
            let a = i1.call("hot_caller", &[forge_interp::Val::i64(x), forge_interp::Val::i8(mode)]).unwrap();
            let b = i2.call("hot_caller", &[forge_interp::Val::i64(x), forge_interp::Val::i8(mode)]).unwrap();
            assert_eq!(a, b, "semantic mismatch for x={x}, mode={mode}");
        }
    }

    #[test]
    fn pgo_cold_respects_o0_and_stack_slot_cap() {
        let mut work = String::new();
        let _ = writeln!(work, "  k = iconst.i64 3");
        let _ = writeln!(work, "  v0 = imul v, k");
        for i in 1..30 {
            if i % 2 == 1 {
                let _ = writeln!(work, "  v{i} = bxor v{}, x", i - 1);
            } else {
                let _ = writeln!(work, "  v{i} = imul v{}, k", i - 1);
            }
        }
        let src = format!(
            r#"decl @sink_ptr(i64) import nounwind
func @big_frame_single(i64) -> i64 local {{
  ss0 = slot 512 align 8
block0(x: i64):
  p0 = stack_addr ss0
  store notrap x, p0
  call @sink_ptr(p0)
  v = load.i64 notrap p0
{work}  return v29
}}
func @tiny_helper(i64) -> i64 local {{
block0(x: i64):
  k = iconst.i64 9
  r = iadd x, k
  return r
}}
func @cold_caller(i64) -> i64 export {{
block0(x: i64):
  a = call @big_frame_single(x)
  b = call @tiny_helper(a)
  return b
}}
"#
        );
        let run = |level: OptLevel| {
            let mut m = parse_module(&src).unwrap();
            verify_module(&m).unwrap();
            for body in m.bodies.iter_mut().flatten() {
                body.pgo_entry_count = Some(0);
                body.pgo_block_counts = vec![0; body.blocks.len()];
            }
            optimize_module_with_inlining(&mut m, level);
            verify_module(&m).unwrap();
            let caller = m.body(m.decls.func_by_name("cold_caller").unwrap()).unwrap();
            let calls_fn = |name: &str| {
                let cid = m.decls.func_by_name(name).unwrap();
                caller
                    .layout_insts()
                    .any(|(_, i)| matches!(*caller.inst(i), InstData::Call { callee, .. } if callee == cid))
            };
            (calls_fn("big_frame_single"), calls_fn("tiny_helper"))
        };

        assert_eq!(run(OptLevel::O0), (true, true), "O0 must not inline at PGO-cold sites");
        assert_eq!(
            run(OptLevel::O3),
            (true, false),
            "O3 must keep large-frame single-site callee out of line while inlining tiny helper"
        );
    }

    #[test]
    fn wave22_single_site_multi_slot_loop_helper_inlines_for_sroa() {
        // A single-site local looping helper receiving 2 distinct caller stack slots
        // inside a rare branch of an outer state-machine loop inlines at O3 so SROA
        // can scalarize the caller's slots without code duplication.
        let mut body = String::new();
        for i in 0..24 {
            body.push_str(&format!("  a{i} = load.i64 p1\n  b{i} = load.i64 p2\n  s{i} = iadd a{i}, b{i}\n  store s{i}, p1\n"));
        }
        let src = format!(
            r#"
func @fast_loop(i64, i64, i64) -> i64 local {{
block0(p1: i64, p2: i64, n: i64):
  c0 = iconst.i64 0
  jump block1(c0)
block1(i: i64):
  done = icmp uge i, n
  brif done, block3, block2
block2:
{body}
  c1 = iconst.i64 1
  i2 = iadd i, c1
  jump block1(i2)
block3:
  r = load.i64 p1
  return r
}}
func @state_machine(i64, i64) -> i64 export {{
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0(st: i64, n: i64):
  p1 = stack_addr ss0
  p2 = stack_addr ss1
  c1 = iconst.i64 1
  c2 = iconst.i64 2
  store c1, p1
  store c2, p2
  jump block1(st)
block1(s: i64):
  switch s, block9 [0: block2, 1: block3, 2: block4, 3: block5, 4: block6, 5: block7, 6: block8]
block2:
  r0 = call @fast_loop(p1, p2, n)
  jump block9
block3:
  jump block1(c1)
block4:
  jump block1(c2)
block5:
  jump block1(c1)
block6:
  jump block1(c2)
block7:
  jump block1(c1)
block8:
  jump block1(c2)
block9:
  out = load.i64 p1
  return out
}}
"#
        );
        let mut m = parse_module(&src).unwrap();
        verify_module(&m).unwrap();
        optimize_module_with_inlining(&mut m, OptLevel::O3);
        verify_module(&m).unwrap();
        let caller = m.body(m.decls.func_by_name("state_machine").unwrap()).unwrap();
        let fast_id = m.decls.func_by_name("fast_loop").unwrap();
        let still_calls = caller
            .layout_insts()
            .any(|(_, i)| matches!(*caller.inst(i), InstData::Call { callee, .. } if callee == fast_id));
        assert!(!still_calls, "single-site multi-slot loop helper must inline at O3:\n{caller}");
    }

    #[test]
    fn wave24_late_few_site_loop_closure_inlines_at_o3_only() {
        // Local acyclic devirtualized closure (~80 IR cost, > LATE_LOOP_THRESHOLD=60,
        // <= LATE_LOOP_FEW_THRESHOLD=160) with a non-cold call (like `memcmp`, so
        // `predicate_path_cost` is None) called inside a loop walker via `call_indirect`.
        let mut work = String::new();
        let _ = writeln!(work, "  k = iconst.i64 7");
        let _ = writeln!(work, "  v0 = bxor x, y");
        for i in 1..70 {
            if i % 2 == 1 {
                let _ = writeln!(work, "  v{i} = iadd v{}, k", i - 1);
            } else {
                let _ = writeln!(work, "  v{i} = bxor v{}, x", i - 1);
            }
        }
        let make_src = |extra_sites: usize, wrap_chain: usize, ptr32: bool| {
            let mut extras = String::new();
            for j in 0..extra_sites {
                let _ = writeln!(
                    extras,
                    "func @extra_{j}(i64, i64) -> i64 export {{\nblock0(n: i64, init: i64):\n  fp = symbol_addr @eq_closure\n  r = call @walker(fp, n, init)\n  return r\n}}"
                );
            }
            // Initially reachable local wrapper chain (`hot_caller -> wrap_0 -> ... -> walker`)
            // that becomes unreachable ONLY via first-round inlining (so early pruning cannot
            // delete it, mirroring `ArrowBytesViewSet::insert -> insert_if_new -> insert_if_new_inner -> RawTable::find`).
            for j in 0..wrap_chain {
                if j + 1 < wrap_chain {
                    let next = j + 1;
                    let _ = writeln!(
                        extras,
                        "func @wrap_{j}(i64, i64) -> i64 local inlinehint {{\nblock0(n: i64, init: i64):\n  r = call @wrap_{next}(n, init)\n  return r\n}}"
                    );
                } else {
                    let _ = writeln!(
                        extras,
                        "func @wrap_{j}(i64, i64) -> i64 local inlinehint {{\nblock0(n: i64, init: i64):\n  fp = symbol_addr @eq_closure\n  r = call @walker(fp, n, init)\n  return r\n}}"
                    );
                }
            }
            let hot_body = if wrap_chain > 0 {
                "  r = call @wrap_0(n, init)\n  return r".to_string()
            } else {
                "  fp = symbol_addr @eq_closure\n  r = call @walker(fp, n, init)\n  return r".to_string()
            };
            let hdr = if ptr32 { "ptr32\n" } else { "" };
            let ptr_ty = if ptr32 { "i32" } else { "ptr" };
            format!(
                r#"{hdr}decl @ext_cmp(i64, i64) -> i64 import nounwind
func @eq_closure(i64, i64) -> i64 local {{
block0(x: i64, y: i64):
{work}  c = call @ext_cmp(v69, y)
  r = iadd v69, c
  return r
}}
func @walker({ptr_ty}, i64, i64) -> i64 local inlinehint {{
  sig0 = (i64, i64) -> i64
block0(fp: {ptr_ty}, n: i64, acc0: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  jump block1(z, acc0)
block1(i: i64, acc: i64):
  done = icmp uge i, n
  brif done, block3, block2
block2:
  res = call_indirect sig0, fp(acc, i)
  i2 = iadd i, one
  jump block1(i2, res)
block3:
  return acc
}}
func @hot_caller(i64, i64) -> i64 export {{
block0(n: i64, init: i64):
{hot_body}
}}
{extras}"#
            )
        };

        let calls_eq = |level: OptLevel, policy: InlinePolicy, ptr32: bool, extra_sites: usize, wrap_chain: usize| {
            let src = make_src(extra_sites, wrap_chain, ptr32);
            let mut m = parse_module(&src).unwrap();
            verify_module(&m).unwrap();
            crate::optimize_module_hooked_for_target(&mut m, level, None, if ptr32 { "wasm32-unknown-unknown" } else { "x86_64-unknown-linux-gnu" }, policy);
            verify_module(&m).unwrap();
            let caller = m.body(m.decls.func_by_name("hot_caller").unwrap()).unwrap();
            let Some(cid) = m.decls.func_by_name("eq_closure") else { return false };
            caller
                .layout_insts()
                .any(|(_, i)| matches!(*caller.inst(i), InstData::Call { callee, .. } if callee == cid))
        };

        assert!(!calls_eq(OptLevel::O3, InlinePolicy::Default, false, 0, 0), "O3 non-size must inline 1-live-site late loop closure");
        assert!(!calls_eq(OptLevel::O3, InlinePolicy::Default, false, 1, 0), "O3 non-size must inline 2-live-site late loop closure");
        assert!(!calls_eq(OptLevel::O3, InlinePolicy::Default, false, 0, 4), "first-round-inlined dead wrapper chain must NOT inflate live direct_sites");
        assert!(calls_eq(OptLevel::O2, InlinePolicy::Default, false, 0, 0), "O2 must NOT use Wave 24.1 O3 few-site late threshold");
        assert!(calls_eq(OptLevel::O3, InlinePolicy::Size, false, 0, 0), "-Os policy must NOT use Wave 24.1 O3 few-site late threshold");
        assert!(calls_eq(OptLevel::O3, InlinePolicy::Default, true, 0, 0), "wasm32 must NOT use Wave 24.1 O3 few-site late threshold");
        assert!(calls_eq(OptLevel::O3, InlinePolicy::Default, false, 2, 0), "callee with > 2 live module direct sites must stay out of line");
    }

    #[test]
    fn wave24_pgo_coldfunc_fast_tail_and_loop_leaf_bounds() {
        // 1) Multi-site zero-slot acyclic leaf bounds-checked helper:
        //    hot_cost <= 11, cold panic tail pushes total cost to ~17 (<= 11 + 12 = 23).
        // 2) Multi-site zero-slot `inlinehint` leaf looping helper (~20 IR cost <= 40).
        let src = r#"decl @panic_oob(i64, i64) import cold noreturn
func @checked_word(i64, i64) -> i64 local {
block0(len: i64, idx: i64):
  c4 = iconst.i64 4
  off = imul idx, c4
  end = iadd off, c4
  ok = icmp ule end, len
  brif ok, block1, block2
block1:
  k = iconst.i64 13
  v = bxor off, k
  return v
block2:
  c3 = iconst.i64 3
  c5 = iconst.i64 5
  c7 = iconst.i64 7
  c11 = iconst.i64 11
  p0 = iadd off, idx
  p1 = imul p0, c3
  p2 = bxor p1, len
  p3 = imul p2, c5
  p4 = iadd p3, off
  p5 = imul p4, c7
  p6 = bxor p5, idx
  p7 = imul p6, c11
  p8 = iadd p7, len
  p9 = bxor p8, p1
  call @panic_oob(p9, len)
  trap 1
}
func @probe_leaf(i64, i64) -> i64 local inlinehint {
block0(mask: i64, h: i64):
  c0 = iconst.i64 0
  c1 = iconst.i64 1
  c16 = iconst.i64 16
  c7 = iconst.i64 7
  c3 = iconst.i64 3
  jump block1(c0, h)
block1(step: i64, pos: i64):
  idx = band pos, mask
  k = bxor idx, step
  done = icmp eq idx, c0
  brif done, block3, block2
block2:
  step2 = iadd step, c16
  a0 = iadd pos, step2
  a1 = bxor a0, k
  a2 = imul a1, c3
  a3 = iadd a2, c7
  a4 = bxor a3, step2
  a5 = iadd a4, c1
  a6 = bxor a5, mask
  a7 = imul a6, c3
  a8 = iadd a7, k
  a9 = bxor a8, c7
  a10 = iadd a9, step2
  a11 = bxor a10, c1
  a12 = imul a11, c3
  a13 = iadd a12, a0
  a14 = bxor a13, a4
  a15 = iadd a14, c7
  a16 = bxor a15, step
  a17 = iadd a16, c1
  a18 = bxor a17, k
  a19 = iadd a18, c3
  jump block1(step2, a19)
block3:
  out = iadd step, k
  return out
}
func @cold_unpacker(i64, i64) -> i64 export {
block0(len: i64, n: i64):
  c0 = iconst.i64 0
  c1 = iconst.i64 1
  c2 = iconst.i64 2
  a0 = call @checked_word(len, c0)
  a1 = call @checked_word(len, c1)
  a2 = call @checked_word(len, c2)
  sum0 = iadd a0, a1
  sum1 = iadd sum0, a2
  jump block1(c0, sum1)
block1(i: i64, acc: i64):
  done = icmp uge i, n
  brif done, block3, block2
block2:
  p1 = call @probe_leaf(len, acc)
  p2 = call @probe_leaf(len, p1)
  acc2 = iadd acc, p2
  i2 = iadd i, c1
  jump block1(i2, acc2)
block3:
  return acc
}
func @hot_with_cold_block(i64, i64, i8) -> i64 export {
block0(len: i64, n: i64, mode: i8):
  z8 = iconst.i8 0
  c0 = iconst.i64 0
  c1 = iconst.i64 1
  is_hot = icmp eq mode, z8
  brif is_hot, block1, block2
block1:
  r0 = iadd len, n
  return r0
block2:
  w = call @checked_word(len, c0)
  p0 = call @probe_leaf(len, w)
  jump block3(c0, p0)
block3(i: i64, acc: i64):
  done = icmp uge i, n
  brif done, block5, block4
block4:
  p1 = call @probe_leaf(len, acc)
  p2 = call @probe_leaf(len, p1)
  acc2 = iadd acc, p2
  i2 = iadd i, c1
  jump block3(i2, acc2)
block5:
  return acc
}
"#;
        let before = parse_module(src).unwrap();
        verify_module(&before).unwrap();

        let mut m = parse_module(src).unwrap();
        for (idx, body) in m.bodies.iter_mut().enumerate() {
            let Some(b) = body.as_mut() else { continue };
            let name = &m.decls.func(FuncId::new(idx)).name;
            if name == "hot_with_cold_block" {
                b.pgo_entry_count = Some(10_000);
                // block0 & block1 hot (10_000), block2..block5 ColdBlock (0)
                b.pgo_block_counts = vec![10_000, 10_000, 0, 0, 0, 0];
            } else {
                b.pgo_entry_count = Some(0);
                b.pgo_block_counts = vec![0; b.blocks.len()];
            }
        }
        optimize_module_with_inlining(&mut m, OptLevel::O3);
        verify_module(&m).unwrap();

        let count_calls = |caller_name: &str, callee_name: &str| -> usize {
            let Some(cid) = m.decls.func_by_name(callee_name) else { return 0 };
            let caller = m.body(m.decls.func_by_name(caller_name).unwrap()).unwrap();
            caller
                .layout_insts()
                .filter(|&(_, i)| matches!(*caller.inst(i), InstData::Call { callee, .. } if callee == cid))
                .count()
        };

        assert_eq!(
            count_calls("cold_unpacker", "checked_word"),
            0,
            "Wave 24.2a must inline zero-slot fast-tail leaf helper into ColdFunc"
        );
        // Two loop calls to `probe_leaf`: Wave 24.2b admits at most 1 copy per callee per caller!
        assert_eq!(
            count_calls("cold_unpacker", "probe_leaf"),
            1,
            "Wave 24.2b must inline at most 1 copy of hinted leaf loop helper into ColdFunc:\n{}",
            m.body(m.decls.func_by_name("cold_unpacker").unwrap()).unwrap()
        );
        // Non-interference: hot caller's ColdBlock must NOT take 24.2a FastTail,
        // and its non-loop ColdBlock (`block2`) must NOT take 24.2b LoopLeaf;
        // inside its untrained ColdBlock loop (`block4`), 24.2b admits at most 1
        // copy of `probe_leaf` (leaving the non-loop call + 2nd loop call = 2 calls).
        assert_eq!(
            count_calls("hot_with_cold_block", "checked_word"),
            1,
            "ColdBlock of hot caller must NOT take Wave 24.2a fast-tail helper"
        );
        assert_eq!(
            count_calls("hot_with_cold_block", "probe_leaf"),
            2,
            "ColdBlock must reject non-loop probe_leaf and admit at most 1 copy inside its untrained loop:\n{}",
            m.body(m.decls.func_by_name("hot_with_cold_block").unwrap()).unwrap()
        );

        let mut i1 = forge_interp::Interpreter::new(&before);
        let mut i2 = forge_interp::Interpreter::new(&m);
        for (len, n) in [(32, 0), (32, 3), (33, 1), (64, 5)] {
            let a = i1.call("cold_unpacker", &[forge_interp::Val::i64(len), forge_interp::Val::i64(n)]).unwrap();
            let b = i2.call("cold_unpacker", &[forge_interp::Val::i64(len), forge_interp::Val::i64(n)]).unwrap();
            assert_eq!(a, b, "cold_unpacker semantic mismatch for len={len}, n={n}");
            for mode in [0i8, 1i8] {
                let a = i1
                    .call("hot_with_cold_block", &[forge_interp::Val::i64(len), forge_interp::Val::i64(n), forge_interp::Val::i8(mode)])
                    .unwrap();
                let b = i2
                    .call("hot_with_cold_block", &[forge_interp::Val::i64(len), forge_interp::Val::i64(n), forge_interp::Val::i8(mode)])
                    .unwrap();
                assert_eq!(a, b, "hot_with_cold_block mismatch for len={len}, n={n}, mode={mode}");
            }
        }

        // O2 must still admit 24.2a (`checked_word`) into `ColdFunc`, while
        // rejecting 24.2b (`probe_leaf`, O3-only).
        let mut m_o2 = parse_module(src).unwrap();
        for body in m_o2.bodies.iter_mut().flatten() {
            body.pgo_entry_count = Some(0);
            body.pgo_block_counts = vec![0; body.blocks.len()];
        }
        optimize_module_with_inlining(&mut m_o2, OptLevel::O2);
        verify_module(&m_o2).unwrap();
        let o2_caller = m_o2.body(m_o2.decls.func_by_name("cold_unpacker").unwrap()).unwrap();
        let o2_probe_calls = m_o2
            .decls
            .func_by_name("probe_leaf")
            .map_or(0, |cid| {
                o2_caller
                    .layout_insts()
                    .filter(|&(_, i)| matches!(*o2_caller.inst(i), InstData::Call { callee, .. } if callee == cid))
                    .count()
            });
        assert_eq!(o2_probe_calls, 2, "O2 must NOT apply Wave 24.2b O3-only loop-leaf admission");

        // Regression test (Astra 6 P1): reopened cloned cleanup pad inside a
        // target-feature caller without its own `invoke` must still inherit
        // `in_pad = true` and reject both 24.2a (`FastTail`) and 24.2b (`LoopLeaf`).
        let pad_src = r#"unwind
decl @panic_oob(i64, i64) import cold noreturn
decl @may_throw(i64) -> i64 import
decl @_Unwind_Resume(ptr) import noreturn
func @checked_word(i64, i64) -> i64 export target_features "avx2" {
block0(len: i64, idx: i64):
  c4 = iconst.i64 4
  off = imul idx, c4
  end = iadd off, c4
  ok = icmp ule end, len
  brif ok, block1, block2
block1:
  k = iconst.i64 13
  v = bxor off, k
  return v
block2:
  c3 = iconst.i64 3
  c5 = iconst.i64 5
  c7 = iconst.i64 7
  p0 = iadd off, idx
  p1 = imul p0, c3
  p2 = bxor p1, len
  z = iconst.i64 0
  neg = icmp slt p2, z
  brif neg, block3, block4
block3:
  p3 = imul p2, c5
  call @panic_oob(p3, len)
  trap 1
block4:
  p4 = imul p2, c7
  call @panic_oob(p4, len)
  trap 1
}
func @probe_leaf(i64, i64) -> i64 export inlinehint target_features "avx2" {
block0(mask: i64, h: i64):
  c0 = iconst.i64 0
  c1 = iconst.i64 1
  c16 = iconst.i64 16
  c7 = iconst.i64 7
  c3 = iconst.i64 3
  jump block1(c0, h)
block1(step: i64, pos: i64):
  idx = band pos, mask
  k = bxor idx, step
  done = icmp eq idx, c0
  brif done, block3, block2
block2:
  step2 = iadd step, c16
  a0 = iadd pos, step2
  a1 = bxor a0, k
  a2 = imul a1, c3
  a3 = iadd a2, c7
  a4 = bxor a3, step2
  a5 = iadd a4, c1
  a6 = bxor a5, mask
  a7 = imul a6, c3
  a8 = iadd a7, k
  a9 = bxor a8, c7
  a10 = iadd a9, step2
  a11 = bxor a10, c1
  a12 = imul a11, c3
  a13 = iadd a12, a0
  a14 = bxor a13, a4
  a15 = iadd a14, c7
  a16 = bxor a15, step2
  a17 = iadd a16, c1
  a18 = bxor a17, k
  a19 = iadd a18, c3
  jump block1(step2, a19)
block3:
  out = iadd step, k
  return out
}
func @mid_with_pad(i64, i64) -> i64 local alwaysinline {
block0(len: i64, n: i64):
  r = call @may_throw(len)
  invoke block1(r), unwind block2
block1(v: i64):
  return v
block2:
  ex = landingpad
  c0 = iconst.i64 0
  c1 = iconst.i64 1
  w = call @checked_word(len, n)
  jump block3(c0, w)
block3(i: i64, acc: i64):
  done = icmp uge i, n
  brif done, block5, block4
block4:
  p = call @probe_leaf(len, acc)
  acc2 = iadd acc, p
  i2 = iadd i, c1
  jump block3(i2, acc2)
block5:
  call @_Unwind_Resume(ex)
  trap 1
}
func @avx_cold_caller(i64, i64) -> i64 export target_features "avx2" {
block0(len: i64, n: i64):
  r = call @mid_with_pad(len, n)
  return r
}
func @keep_refs(i64, i64) -> i64 export target_features "avx2" {
block0(len: i64, n: i64):
  a = call @checked_word(len, n)
  b = call @probe_leaf(len, a)
  return b
}
"#;
        let mut mp = parse_module(pad_src).unwrap();
        verify_module(&mp).unwrap();
        for body in mp.bodies.iter_mut().flatten() {
            body.pgo_entry_count = Some(0);
            body.pgo_block_counts = vec![0; body.blocks.len()];
        }
        optimize_module_with_inlining(&mut mp, OptLevel::O3);
        verify_module(&mp).unwrap();
        let avx_caller = mp.body(mp.decls.func_by_name("avx_cold_caller").unwrap()).unwrap();
        let cw_id = mp.decls.func_by_name("checked_word").unwrap();
        let pl_id = mp.decls.func_by_name("probe_leaf").unwrap();
        let cw_calls = avx_caller.layout_insts().filter(|&(_, i)| matches!(*avx_caller.inst(i), InstData::Call { callee, .. } if callee == cw_id)).count();
        let pl_calls = avx_caller.layout_insts().filter(|&(_, i)| matches!(*avx_caller.inst(i), InstData::Call { callee, .. } if callee == pl_id)).count();
        assert_eq!(cw_calls, 1, "reopened cleanup pad must NOT admit 24.2a FastTail:\n{avx_caller}");
        assert_eq!(pl_calls, 1, "reopened cleanup pad must NOT admit 24.2b LoopLeaf:\n{avx_caller}");
    }

    #[test]
    fn wave28_pgo_very_hot_in_loop_xcrate_policy_and_noninterference() {
        // Policy helper check (when env override is unset): 160 for eligible VeryHot O3 in-loop, 100 otherwise.
        if pgo_xcrate_very_hot_env().is_none() {
            assert_eq!(pgo_xcrate_very_hot(true), 160);
            assert_eq!(pgo_xcrate_very_hot(false), 100);
        }

        // Build a ~125-cost cross-crate callee (`crate_id = 1`) and callers (`crate_id = 0`)
        // with VeryHot in-loop vs VeryHot non-loop vs O2 sites: only VeryHot O3 in-loop
        // admits the cross-crate callee under Wave 28.3 (Lean W28 T23–T26).
        let mut callee_body = String::from("func @xc_helper(i64, i64) -> i64 export {\nblock0(x: i64, y: i64):\n  c1 = iconst.i64 1\n  c3 = iconst.i64 3\n  c7 = iconst.i64 7\n  v0 = iadd x, y\n");
        for k in 1..=122 {
            let prev = k - 1;
            let op = match k % 3 {
                0 => format!("  v{k} = bxor v{prev}, c7\n"),
                1 => format!("  v{k} = iadd v{prev}, c1\n"),
                _ => format!("  v{k} = imul v{prev}, c3\n"),
            };
            callee_body.push_str(&op);
        }
        callee_body.push_str("  return v122\n}\n");
        let src = format!(
            "{callee_body}
func @hot_loop_caller(i64, i64) -> i64 export {{
block0(n: i64, x: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  jump block1(z, x)
block1(i: i64, acc: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  r = call @xc_helper(acc, i)
  i2 = iadd i, one
  jump block1(i2, r)
block3:
  return acc
}}
func @hot_nonloop_caller(i64, i64) -> i64 export {{
block0(a: i64, b: i64):
  r = call @xc_helper(a, b)
  return r
}}
"
        );
        let setup = |src: &str| {
            let mut m = parse_module(src).unwrap();
            let hid = m.decls.func_by_name("xc_helper").unwrap();
            let lid = m.decls.func_by_name("hot_loop_caller").unwrap();
            let nid = m.decls.func_by_name("hot_nonloop_caller").unwrap();
            m.decls.home = vec![0; m.decls.funcs.len()];
            m.decls.home[hid.index()] = 1;
            if let Some(b) = m.bodies[lid.index()].as_mut() {
                b.pre_opt = true;
                b.pgo_entry_count = Some(100);
                b.pgo_block_counts = vec![100, 100_000, 100_000, 100];
            }
            if let Some(b) = m.bodies[nid.index()].as_mut() {
                b.pre_opt = true;
                b.pgo_entry_count = Some(100_000);
                b.pgo_block_counts = vec![100_000];
            }
            if let Some(b) = m.bodies[hid.index()].as_mut() {
                b.pre_opt = true;
                b.pgo_entry_count = Some(200_000);
                b.pgo_block_counts = vec![200_000];
            }
            (m, hid, lid, nid)
        };

        let (mut m_o3, hid, lid, nid) = setup(&src);
        optimize_module_with_inlining(&mut m_o3, OptLevel::O3);
        verify_module(&m_o3).unwrap();
        let count_in = |m: &Module, fid: FuncId| {
            let f = m.body(fid).unwrap();
            f.layout_insts()
                .filter(|&(_, i)| matches!(*f.inst(i), InstData::Call { callee, .. } if callee == hid))
                .count()
        };
        if pgo_xcrate_very_hot_env().is_none() {
            assert_eq!(count_in(&m_o3, lid), 0, "VeryHot O3 in-loop must inline 125-cost xcrate callee");
            assert_eq!(count_in(&m_o3, nid), 1, "VeryHot O3 non-loop must keep 100-cost xcrate limit");
        }

        let (mut m_o2, _, lid2, nid2) = setup(&src);
        optimize_module_with_inlining(&mut m_o2, OptLevel::O2);
        verify_module(&m_o2).unwrap();
        if pgo_xcrate_very_hot_env().is_none() {
            assert_eq!(count_in(&m_o2, lid2), 1, "O2 must NOT use Wave 28.3 O3-only VeryHot in-loop bump");
            assert_eq!(count_in(&m_o2, nid2), 1, "O2 non-loop must keep baseline xcrate limit");
        }
    }

    fn profile(m: &mut Module, name: &str, count: u64) {
        let f = m.bodies[m.decls.func_by_name(name).unwrap().index()].as_mut().unwrap();
        f.pgo_entry_count = Some(count);
        f.pgo_block_counts = vec![count; f.blocks.len()];
    }

    #[test]
    fn pgo_revisits_small_helpers_in_preoptimized_callers() {
        if crate::options().inline_threshold.is_some() {
            return;
        }
        // The small non-leaf is shared by hot and warm callers. The
        // larger leaf costs about 220, above the fixed speed budget.
        let mut src = format!(
            "decl @sink(i64) import nounwind\n\
             func @small(i64, i64) -> i64 local {{\nblock0(x: i64, y: i64):\n{}  call @sink(a14)\n  return a14\n}}\n\
             func @large(i64, i64) -> i64 local {{\nblock0(x: i64, y: i64):\n{}  return b110\n}}\n",
            chain("a", "x", "y", 14), chain("b", "x", "y", 110),
        );
        let pre = chain("p", "x", "y", 80);
        let sites = [
            ("hot", Some(100_000)), ("warm", Some(100)), ("once", Some(1)),
            ("cold", Some(0)), ("unknown", Some(100)), ("untrained", None),
        ];
        for (name, _) in sites {
            writeln!(
                src,
                "func @{name}(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n{pre}  r = call @small(p80, y)\n  return r\n}}"
            ).unwrap();
        }
        for name in ["large_a", "large_b"] {
            writeln!(
                src,
                "func @{name}(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n  r = call @large(x, y)\n  return r\n}}"
            ).unwrap();
        }
        src += r#"
func @mixed(i64, i64) -> i64 export {
block0(x: i64, y: i64):
  brif x, block1, block2
block1:
  w = call @small(x, y)
  return w
block2:
  c = call @small(y, x)
  r = isub c, y
  return r
}
"#;
        let mut m = parse_module(&src).unwrap();
        m.decls.whole_program = true;
        m.decls.x86_64 = true;
        profile(&mut m, "small", 100_201);
        profile(&mut m, "large", 200_000);
        profile(&mut m, "large_a", 100_000);
        profile(&mut m, "large_b", 100_000);
        for (name, count) in sites.into_iter().chain([("mixed", Some(100))]) {
            if let Some(count) = count {
                profile(&mut m, name, count);
            }
            let f = m.bodies[m.decls.func_by_name(name).unwrap().index()].as_mut().unwrap();
            f.pre_opt = true;
            if name == "unknown" {
                f.pgo_block_counts.fill(crate::pgo::PGO_COUNT_UNKNOWN);
            } else if name == "mixed" {
                f.pgo_block_counts[2] = 0;
            }
        }
        let orig = m.clone();
        optimize_module_hooked(&mut m, OptLevel::O3, Some(&mut |early| {
            assert!(calls(early, "warm", "small"), "warm copies must wait until the large inline decisions are settled");
            assert!(!calls(early, "large_a", "large"));
        }));
        verify_module(&m).unwrap();
        for (name, _) in sites {
            assert_eq!(calls(&m, name, "small"), !matches!(name, "hot" | "warm"), "{name}");
            check_run(&orig, &m, name, &[13, 7]);
        }
        // Only the executed arm of the same caller may take the helper.
        let mixed = m.body(m.decls.func_by_name("mixed").unwrap()).unwrap();
        let remaining: Vec<_> = mixed.layout_insts().filter_map(|(b, i)| match *mixed.inst(i) {
            InstData::Call { callee, .. } if m.decls.func(callee).name == "small" => Some(mixed.pgo_block_counts[b.index()]),
            _ => None,
        }).collect();
        assert_eq!(remaining, [0]);
        assert!(calls(&m, "mixed", "sink"));
        for x in [0, 13] {
            check_run(&orig, &m, "mixed", &[x, 7]);
        }
        for name in ["large_a", "large_b"] {
            assert!(!calls(&m, name, "large"), "{name} must keep the larger O3 few-site budget");
            check_run(&orig, &m, name, &[13, 7]);
        }
    }

    #[test]
    fn automatic_hot_snapshot_requires_one_repeated_known_local_site() {
        let src = r#"
func @repeat(i64) -> i64 local {
block0(x: i64):
  return x
}
func @once(i64) -> i64 local {
block0(x: i64):
  return x
}
func @shared(i64) -> i64 local {
block0(x: i64):
  return x
}
func @taken(i64) -> i64 local {
block0(x: i64):
  return x
}
func @never(i64) -> i64 local noinline {
block0(x: i64):
  return x
}
func @caller(i64) -> i64 export {
block0(x: i64):
  a = call @once(x)
  fp = symbol_addr @taken
  jump block1(a)
block1(v: i64):
  b = call @repeat(v)
  c = call @shared(b)
  d = call @taken(c)
  e = call @never(d)
  jump block2(e)
block2(v2: i64):
  f = call @shared(v2)
  return f
}
"#;
        let mut m = parse_module(src).unwrap();
        for name in ["repeat", "once", "shared", "taken", "never", "caller"] {
            profile(&mut m, name, 100);
        }
        let caller = m.decls.func_by_name("caller").unwrap();
        let f = m.bodies[caller.index()].as_mut().unwrap();
        f.pgo_block_counts[1] = 1000;
        let (snap, owners) = single_hot_snapshot(&m, 2000, 100);
        assert_eq!(owners[m.decls.func_by_name("repeat").unwrap().index()], Some(caller));
        let selected = |name| snap[m.decls.func_by_name(name).unwrap().index()].is_some();
        assert!(selected("repeat"));
        for n in ["once", "shared", "taken", "never"] {
            assert!(!selected(n), "{n}");
        }
    }

    /// The snapshot is taken before tiny inlining. A forwarded call can
    /// therefore become visible in dozens of hot callers without any of
    /// them owning the original single site.
    #[test]
    fn automatic_hot_snapshot_does_not_duplicate_through_tiny_wrappers() {
        let mut src = format!(
            "func @helper(i64, i64) -> i64 local {{\nblock0(x: i64, y: i64):\n{}  return v800\n}}\n",
            chain("v", "x", "y", 800),
        );
        src.push_str("func @wrapper(i64, i64) -> i64 local {\nblock0(x: i64, y: i64):\n  r = call @helper(x, y)\n  return r\n}\n");
        for k in 0..32 {
            writeln!(src, "func @caller{k}(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n  r = call @wrapper(x, y)\n  return r\n}}").unwrap();
        }
        let mut m = parse_module(&src).unwrap();
        let helper = m.decls.func_by_name("helper").unwrap();
        let wrapper = m.decls.func_by_name("wrapper").unwrap();
        profile(&mut m, "helper", 1000);
        profile(&mut m, "wrapper", 100);
        m.bodies[wrapper.index()].as_mut().unwrap().pgo_block_counts[0] = 1000;
        for k in 0..32 {
            profile(&mut m, &format!("caller{k}"), 1000);
        }
        let orig = m.clone();
        let tiny = tiny_callees(&m);
        assert!(tiny[wrapper.index()].is_some());
        let (snapshot, owners) = single_hot_snapshot(&m, 2000, 100);
        assert!(snapshot[helper.index()].is_some());
        assert_eq!(owners[helper.index()], Some(wrapper));
        let round = HotRound { limit: 2000, depth: 0, caller_max: MAX_CALLER_SIZE };
        for k in 0..32 {
            let fid = m.decls.func_by_name(&format!("caller{k}")).unwrap();
            let f = m.bodies[fid.index()].as_mut().unwrap();
            assert!(inline_tiny(f, fid, &m.decls, &tiny).0);
            assert!(direct_callees(f).any(|g| g == helper));
            assert!(!inline_hot_snapshot(f, fid, &m.decls, round, 100, &snapshot, &owners));
            assert!(direct_callees(f).any(|g| g == helper));
        }
        verify_module(&m).unwrap();
        check_run(&orig, &m, "caller0", &[3, 5]);
        check_run(&orig, &m, "caller31", &[7, 11]);
        // The original owner remains eligible; non-owners do not grow.
        let f = m.bodies[wrapper.index()].as_mut().unwrap();
        assert!(inline_hot_snapshot(f, wrapper, &m.decls, round, 100, &snapshot, &owners));
        assert!(!direct_callees(f).any(|g| g == helper));
        verify_module(&m).unwrap();
    }

    #[test]
    fn automatic_hot_round_removes_dead_helper_without_tiny_callees() {
        // A recursive call family keeps the first round from copying this
        // large helper. The later round can move it into its hot owner.
        let src = format!(r#"
func @helper(i64, i64) -> i64 local {{
block0(x: i64, y: i64):
  zero = iconst.i64 0
  cc = icmp eq x, zero
  brif cc, block1, block2
block1:
  r = call @owner(y, x)
  return r
block2:
{}  return v800
}}
func @owner(i64, i64) -> i64 export {{
block0(x: i64, y: i64):
  jump block1(x, y)
block1(v: i64, z: i64):
  r = call @helper(v, z)
{}  zero = iconst.i64 0
  c = icmp eq z, zero
  brif c, block2, block1(w40, zero)
block2:
  return w40
}}
"#, chain("v", "x", "y", 800), chain("w", "r", "z", 40));
        let mut m = parse_module(&src).unwrap();
        m.decls.whole_program = true;
        m.decls.x86_64 = true;
        profile(&mut m, "helper", 1000);
        profile(&mut m, "owner", 100);
        let owner = m.decls.func_by_name("owner").unwrap();
        let helper = m.decls.func_by_name("helper").unwrap();
        m.bodies[owner.index()].as_mut().unwrap().pgo_block_counts[1] = 1000;
        assert!(tiny_callees(&m).iter().all(Option::is_none));
        let orig = m.clone();
        optimize_module_hooked(&mut m, OptLevel::O3, Some(&mut |early| {
            assert!(calls(early, "owner", "helper"), "helper must survive the first round");
            assert!(tiny_callees(early).iter().all(Option::is_none));
        }));
        verify_module(&m).unwrap();
        assert!(m.bodies[helper.index()].is_none(), "late-inlined dead helper survived");
        check_run(&orig, &m, "owner", &[3, 5]);
    }

    const HOT_ROUNDS: [(&str, &str); 4] = [
        ("FORGE_PGO_EARLY_HOT", "1500"),
        ("FORGE_PGO_EARLY_DEPTH", "1"),
        ("FORGE_PGO_LATE_HOT", "1500"),
        ("FORGE_PGO_LATE_DEPTH", "1"),
    ];

    /// The hot rounds take a large body at a hot site, and refuse what the
    /// first round refuses: `noinline` and weak bodies.
    #[test]
    fn hot_rounds_skip_noinline_and_weak_callees() {
        const CHILD: &str = "FORGE_TEST_HOT_ROUNDS_CHILD";
        let Ok(mode) = std::env::var(CHILD) else {
            for mode in ["off", "early", "late"] {
                let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
                cmd.args(["--exact", "inline::tests::hot_rounds_skip_noinline_and_weak_callees"]).env(CHILD, mode);
                for (k, _) in HOT_ROUNDS {
                    cmd.env_remove(k);
                }
                match mode {
                    "early" => cmd.env("FORGE_PGO_EARLY_HOT", "1500").env("FORGE_PGO_EARLY_DEPTH", "1"),
                    "late" => cmd.env("FORGE_PGO_LATE_HOT", "1500").env("FORGE_PGO_LATE_DEPTH", "1"),
                    _ => &mut cmd,
                };
                let out = cmd.output().unwrap();
                assert!(out.status.success() && String::from_utf8_lossy(&out.stdout).contains("1 passed"), "{mode}: {out:?}");
            }
            return;
        };
        let mut src = String::new();
        for name in ["big", "never_big", "weak_big"] {
            let attr = if name == "never_big" { " noinline" } else { "" };
            let linkage = if name == "big" { "local" } else { "export" };
            writeln!(src, "func @{name}(i64, i64) -> i64 {linkage}{attr} {{\nblock0(x: i64, y: i64):\n{}  return v200\n}}", chain("v", "x", "y", 200)).unwrap();
        }
        src.push_str(
            "func @hot(i64, i64) -> i64 export {\nblock0(x: i64, y: i64):\n  a = call @big(x, y)\n  b = call @never_big(a, y)\n  c = call @weak_big(b, y)\n  return c\n}\n",
        );
        for k in 0..3 {
            writeln!(src, "func @lukewarm{k}(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n  a = call @big(x, y)\n  b = call @never_big(a, y)\n  c = call @weak_big(b, y)\n  return c\n}}").unwrap();
        }
        let mut orig = parse_module(&src).unwrap();
        let weak = orig.decls.func_by_name("weak_big").unwrap();
        orig.decls.funcs[weak.index()].linkage = Linkage::Weak;
        for name in ["big", "never_big", "weak_big", "hot"] {
            profile(&mut orig, name, 100_000);
        }
        for k in 0..3 {
            profile(&mut orig, &format!("lukewarm{k}"), 1);
        }
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        optimize_module_with_inlining(&mut m, OptLevel::O3);
        verify_module(&m).unwrap();
        assert_eq!(calls(&m, "hot", "big"), mode == "off", "{mode}: {m}");
        assert!(calls(&m, "hot", "never_big"), "{mode}: {m}");
        assert!(calls(&m, "hot", "weak_big"), "{mode}: {m}");
        assert!(calls(&m, "lukewarm0", "big"), "{mode}: {m}");
        check_run(&orig, &m, "hot", &[3, 5]);
    }

    /// A profiled whole program for x86-64 gets the hot rounds unasked: each
    /// hot site takes the body, a cold one and an unprofiled program do not.
    #[test]
    fn hot_rounds_are_on_for_a_profiled_whole_program() {
        let mut src = format!("func @big(i64, i64) -> i64 local {{\nblock0(x: i64, y: i64):\n{}  return v200\n}}\n", chain("v", "x", "y", 200));
        for name in ["hot_a", "hot_b", "cool"] {
            writeln!(src, "func @{name}(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n  a = call @big(x, y)\n  return a\n}}").unwrap();
        }
        for (profiled, whole, x86_64) in [(true, true, true), (false, true, true), (true, false, true), (true, true, false)] {
            let mut orig = parse_module(&src).unwrap();
            orig.decls.whole_program = whole;
            orig.decls.x86_64 = x86_64;
            orig.decls.aarch64 = !x86_64;
            if profiled {
                for (name, count) in [("big", 200_000), ("hot_a", 100_000), ("hot_b", 100_000), ("cool", 1)] {
                    profile(&mut orig, name, count);
                }
            }
            verify_module(&orig).unwrap();
            let mut m = orig.clone();
            optimize_module_with_inlining(&mut m, OptLevel::O3);
            verify_module(&m).unwrap();
            let on = profiled && whole && x86_64;
            assert_eq!(calls(&m, "hot_a", "big"), !on, "{m}");
            assert_eq!(calls(&m, "hot_b", "big"), !on, "{m}");
            assert!(calls(&m, "cool", "big"), "{m}");
            check_run(&orig, &m, "hot_a", &[3, 5]);
        }
    }

    /// With the hot rounds on, the threads' timing changes nothing. Each
    /// `hot{k}` takes `driver{k}`, whose own early pipeline turned the
    /// call through `apply{k}` into a call of `cb{k}`: not a dependency of
    /// `hot{k}`, so its body may or may not be done when `hot{k}` starts.
    #[test]
    fn hot_rounds_match_serial_pipeline() {
        if pipeline_budget_with("hot_rounds_match_serial_pipeline", &[2, 4, 8], &HOT_ROUNDS).is_none() {
            return;
        }
        let mut src = String::new();
        for k in 0..32 {
            writeln!(src, "func @cb{k}(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n{}  return v300\n}}", chain("v", "x", "y", 300)).unwrap();
            writeln!(src, "func @apply{k}(ptr, i64, i64) -> i64 local alwaysinline {{\n  sig0 = (i64, i64) -> i64\nblock0(fp: ptr, x: i64, y: i64):\n  r = call_indirect sig0, fp(x, y)\n  return r\n}}").unwrap();
            writeln!(src, "func @driver{k}(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n  fp = symbol_addr @cb{k}\n  r = call @apply{k}(fp, x, y)\n  return r\n}}").unwrap();
            writeln!(src, "func @hot{k}(i64, i64) -> i64 export {{\nblock0(x: i64, y: i64):\n  r = call @driver{k}(x, y)\n{}  return w600\n}}", chain("w", "r", "y", 600)).unwrap();
        }
        let mut input = parse_module(&src).unwrap();
        for k in 0..32 {
            for name in ["cb", "apply", "driver", "hot"] {
                profile(&mut input, &format!("{name}{k}"), 100_000);
            }
        }
        verify_module(&input).unwrap();
        let mut first = None;
        for _ in 0..8 {
            let mut m = input.clone();
            optimize_module_with_inlining(&mut m, OptLevel::O3);
            verify_module(&m).unwrap();
            for k in 0..32 {
                assert!(!calls(&m, &format!("hot{k}"), &format!("cb{k}")), "{m}");
            }
            let digest = forge_ir::body_cache::module_digest(&m, ()).unwrap();
            assert_eq!(*first.get_or_insert(digest), digest);
        }
        println!("digest {:?}", first.unwrap());
    }
}
