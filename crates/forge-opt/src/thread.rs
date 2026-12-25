//! Jump threading on block parameters.
//!
//! ```text
//! p1: jump b(1, x)            p1: jump some(x)
//! p2: jump b(0, 0)     =>     p2: jump none
//! b(tag, v): switch tag [0: none, 1: some]     (b removed if all edges thread)
//! some: use(v)                some(v'): use(v')
//! ```
//! This is the shape of an inlined `Iterator::next()` returning an `Option`
//! that the caller immediately matches on.
//!
//! A block `b` qualifies when its non-terminator instructions are pure and
//! used only inside `b`, its branch condition is known on an incoming
//! edge after substituting that edge's arguments, it is not
//! a loop header, and every use of its params outside `b` lies in the
//! dominator subtree of a successor whose only predecessor is `b`, or of a
//! threaded successor whose other predecessors lie under such a successor
//! that takes no threaded edge (they pass `b`'s params as well). Such a
//! successor receives new params carrying `b`'s params, so dominance is
//! preserved. One block is threaded per round (analyses are recomputed);
//! rounds are bounded.

use forge_ir::*;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::fold;
use crate::util::*;

#[derive(Default)]
struct ThreadScratch {
    use_block: Vec<u32>,
    incoming: IncomingEdges,
    uses: Vec<u32>,
    lpos: Vec<u32>,
}

thread_local! {
    static THREAD_SCRATCH: std::cell::RefCell<ThreadScratch> = std::cell::RefCell::new(ThreadScratch::default());
}

fn recycle_scratch(scratch: ThreadScratch) {
    if scratch.use_block.capacity() <= 1 << 16
        && scratch.incoming.capacity() <= 1 << 16
        && scratch.uses.capacity() <= 1 << 16
        && scratch.lpos.capacity() <= 1 << 16
    {
        let _ = THREAD_SCRATCH.try_with(|s| *s.borrow_mut() = scratch);
    }
}

pub fn run(f: &mut Function, _cx: &PassCtx) -> bool {
    // Every rewrite needs a distinct source and destination block.
    if f.layout.len() < 2 {
        return false;
    }
    let entry = f.entry_block();
    let has_params = f.layout.iter().any(|&b| Some(b) != entry && !f.blocks[b.index()].params.is_empty());
    let a = if has_params { branch_tail_dup(f) } else { false };
    // Sink single-use constants before range-check merging so a constant defined
    // in an upper-bound block (used only in the success arm) does not prevent
    // `merge_range_checks` from folding on the first pass.
    let mut use_block = THREAD_SCRATCH.try_with(|s| std::mem::take(&mut s.borrow_mut().use_block)).unwrap_or_default();
    let sunk = sink_constants(f, &mut use_block);
    // Keep total `merge_range_checks_once` rounds across `thread::run` capped at
    // 8 (matching the pre-existing 4 + 4 bound).
    let mut merge_budget = 8usize;
    // Merge two-sided range checks (`x >= lo && x <= hi` -> `(x - lo) <=u hi - lo`)
    // before `eq_thread` so range threading cannot split the shared failure edge
    // of an unmerged range test (e.g. `b < 'A'` threading past `'a'..='z'` while
    // `b > 'Z'` stays on `'a'..='z'`).
    let m0 = merge_range_checks_budget(f, &mut merge_budget);
    // Reuse `use_block` directly when `m0` made no edits (zero redundant scan).
    let (b, sunk2) = eq_thread_inner(f, if m0 { None } else { Some(&use_block) });
    if use_block.capacity() <= 1 << 16 {
        let _ = THREAD_SCRATCH.try_with(|s| s.borrow_mut().use_block = use_block);
    }
    let c = (if b || sunk2 { merge_range_checks_budget(f, &mut merge_budget) } else { false }) | bit_tests(f);
    let (d, e) = if has_params || a || m0 || b || c {
        let has_p = f.layout.iter().any(|&blk| Some(blk) != f.entry_block() && !f.blocks[blk.index()].params.is_empty());
        if has_p {
            let d = fold_param_compares(f) | sink_ord_compares(f) | sink_param_truncs(f);
            let e = jump_thread(f);
            (d, e)
        } else {
            (false, false)
        }
    } else {
        (false, false)
    };
    let f_dup = dup_correlated_join(f);
    // Threading a `None` edge past a niche test leaves tests of one value in
    // a row (`x != '\''` then `x == '='`).
    let m_end = if e || f_dup {
        if crate::cfg_simplify::remove_trivial_params(f) {
            f.resolve_all_aliases();
        }
        merge_range_checks_budget(f, &mut merge_budget)
    } else {
        false
    };
    if a | m0 | b | c | d | e | f_dup | m_end {
        fold_constants(f);
    }
    let g = ord_switch_dup(f);
    let h = redundant_join_bounds(f);
    a | sunk | sunk2 | m0 | b | c | d | e | f_dup | m_end | g | h
}

/// A readonly bound in a join often repeats checks already performed on each
/// incoming index (e.g. linear and hash-table paths both checked their index).
/// Match only loads from the same immutable entry argument, offset and width.
/// A zero extension preserves unsigned ordering, so narrow guards can prove
/// the widened join comparison too.
fn readonly_bound(f: &Function, v: Value) -> Option<(Type, Value, i32)> {
    let v = uext_source(f, f.resolve(v));
    let InstData::Load { ty, flags, addr, offset } = *f.value_inst_data(v)? else { return None };
    let addr = f.resolve(addr);
    if !ty.is_int() || !flags.contains(MemFlags::READONLY) || !flags.contains(MemFlags::NOTRAP)
        || flags.contains(MemFlags::VOLATILE)
        || !matches!(f.value_def(addr), ValueDef::Param(b, _) if Some(b) == f.entry_block())
    {
        return None;
    }
    Some((ty, addr, offset))
}

/// The strict unsigned less-than fact represented by a taken branch.
fn unsigned_bound_guard(f: &Function, term: Inst, truth: bool) -> Option<(Value, (Type, Value, i32))> {
    let InstData::Brif { cond, .. } = *f.inst(term) else { return None };
    let InstData::Icmp { cc, args: [x, y] } = *f.value_inst_data(f.resolve(cond))? else { return None };
    let (idx, bound) = match if truth { cc } else { cc.inverse() } {
        IntCC::Ult => (x, y),
        IntCC::Ugt => (y, x),
        _ => return None,
    };
    Some((uext_source(f, f.resolve(idx)), readonly_bound(f, bound)?))
}

pub(crate) fn redundant_join_bounds(f: &mut Function) -> bool {
    // Fast reject without computing dominators on functions without a
    // parameter-specific bound check.
    let candidates: Vec<_> = f.layout.iter().filter_map(|&b| {
        if Some(b) == f.entry_block() || f.block_params(b).is_empty() {
            return None;
        }
        let term = f.terminator(b)?;
        let InstData::Brif { then_dest, else_dest, .. } = *f.inst(term) else { return None };
        if then_dest.block == else_dest.block { return None; }
        let (idx, bound) = unsigned_bound_guard(f, term, true)?;
        let ValueDef::Param(pb, k) = f.value_def(idx) else { return None };
        if pb != b { return None; }
        Some((b, term, k as usize, bound, then_dest))
    }).collect();
    if candidates.is_empty() { return false; }
    let ana = crate::util::analyses_dom(f);
    let (cfg, dt) = (&ana.cfg, ana.dt());
    let mut edits = Vec::new();
    for (b, term, k, bound, dest) in candidates {
        if !dt.is_reachable(b) || cfg.preds(b).len() < 2 { continue; }
        let mut checked = 0;
        let mut seen = SmallVec::<[Block; 4]>::new();
        let mut all = true;
        'preds: for &p in cfg.preds(b) {
            if seen.contains(&p) || !dt.is_reachable(p) { continue; }
            seen.push(p);
            // No proof from a backedge: the check may itself be the fact
            // relied on to prove a later iteration.
            if dt.dominates(b, p) { all = false; break; }
            let Some(pt) = f.terminator(p) else { all = false; break; };
            for e in 0..num_edges(f, pt) {
                let bc = edge(f, pt, e);
                if bc.block != b { continue; }
                let idx = uext_source(f, f.resolve(f.list(bc.args)[k]));
                let expected = Some((idx, bound));
                // Compare on this exact edge, or a branch whose uniquely
                // entered successor dominates the predecessor.
                let mut proven = unsigned_bound_guard(f, pt, e == 0) == expected;
                let mut cur = p;
                for _ in 0..32 {
                    if proven { break; }
                    if let [gp] = cfg.preds(cur)
                        && let Some(gt) = f.terminator(*gp)
                        && let InstData::Brif { then_dest, else_dest, .. } = *f.inst(gt)
                        && then_dest.block != else_dest.block
                    {
                        proven = unsigned_bound_guard(f, gt, then_dest.block == cur) == expected;
                    }
                    let Some(d) = dt.idom(cur) else { break };
                    cur = d;
                }
                if !proven { all = false; break 'preds; }
                checked += 1;
            }
        }
        if all && checked >= 2 { edits.push((term, dest)); }
    }
    for &(term, dest) in &edits {
        f.insts[term.index()] = InstData::Jump { dest };
    }
    if edits.is_empty() { return false; }
    remove_unreachable_blocks(f);
    true
}

/// A block that holds nothing but a `switch` on its only param is taken
/// apart for the predecessors that pass it a three-way comparison (an
/// `Ordering`, see `instcombine::ord3`): they compare and branch.
///
/// ```text
/// a:    o1 = (x > y) - (x < y)              a:    brif (x != y), a2, b
///       brif (x != y), j(o1), b             a2:   brif (x < y), less, greater
/// b:    o2 = (z > w) - (z < w)        =>    b:    brif (z == w), equal, b2
///       jump j(o2)                          b2:   brif (z < w), less, greater
/// j(o): switch o [-1: less, 0: equal, 1: greater]
/// ```
/// `(a, b).cmp(&(c, d))` followed by a `match` on the result, the search
/// of a B-tree node with a two-field key: the `Ordering` was made from the
/// flags on each way in (`cset`, `csinv`), then extended and tested twice.
/// A predecessor that got there because the two values differ skips the
/// test for equality. A block that branches on the param being Equal and
/// leads to such a switch (`a.cmp(b).then_with(|| c.cmp(d))`: the next
/// field's compare, or the `match`) counts as one switch with it. The param has no other use, and the targets
/// receive what the switch passed them: values that dominate its block,
/// hence the predecessors too.
pub fn ord_switch_dup(f: &mut Function) -> bool {
    let entry = f.entry_block();
    if !f.layout.iter().any(|&j| Some(j) != entry && f.block_params(j).len() == 1 && f.block_insts(j).len() == 1) {
        return false;
    }
    let mut sc = THREAD_SCRATCH.try_with(|s| std::mem::take(&mut *s.borrow_mut())).unwrap_or_default();
    let mut has_incoming = false;
    let mut home: Option<Vec<Block>> = None;
    // Of the function as it was on entry: a param's own uses do not change.
    let mut has_uses = false;
    let mut changed = false;
    for j in f.layout.clone() {
        if Some(j) == entry || f.block_params(j).len() != 1 || f.block_insts(j).len() != 1 {
            continue;
        }
        let p = f.block_params(j)[0];
        // The cases of the switch, its default, and the uses of the param
        // that it accounts for.
        let (cases, default, own_uses): (SmallVec<[(u64, BlockCall); 4]>, BlockCall, u32) = match *f.inst(f.block_insts(j)[0]) {
            InstData::Switch { arg, table } if f.resolve(arg) == p => {
                let t = &f.switches[table.index()];
                (t.cases.iter().copied().collect(), t.default, 1)
            }
            // `brif p, k, equal` with `k: switch p [..]`, entered only from
            // here (`a.cmp(b).then_with(..)` matched on: Equal goes on to
            // the next field, the rest to the `match`): one switch, whose
            // case 0 is the branch's other side.
            InstData::Brif { cond, then_dest, else_dest } if f.resolve(cond) == p && then_dest.args.is_empty() => {
                let k = then_dest.block;
                if k == j || Some(k) == entry || !f.block_params(k).is_empty() || f.block_insts(k).len() != 1 {
                    continue;
                }
                let InstData::Switch { arg, table } = *f.inst(f.block_insts(k)[0]) else { continue };
                if f.resolve(arg) != p {
                    continue;
                }
                if !has_incoming {
                    incoming_edges_into(f, &mut sc.incoming);
                    has_incoming = true;
                }
                if sc.incoming[k.index()].len() != 1 {
                    continue;
                }
                let t = &f.switches[table.index()];
                let mut cases: SmallVec<[(u64, BlockCall); 4]> = t.cases.iter().copied().filter(|c| c.0 != 0).collect();
                cases.push((0, else_dest));
                (cases, t.default, 2)
            }
            _ => continue,
        };
        // The param is only switched on (a target that read it, or was
        // passed it, would be left without it by a predecessor that goes
        // straight there), and a few predecessors share the switch (each
        // gets up to two compares of its own).
        if cases.len() > 3 {
            continue;
        }
        if !has_uses {
            use_counts_into(f, &mut sc.uses);
            has_uses = true;
        }
        if sc.uses[p.index()] != own_uses {
            continue;
        }
        if !has_incoming {
            incoming_edges_into(f, &mut sc.incoming);
            has_incoming = true;
        }
        let edges: SmallVec<[(Inst, u32); 4]> = SmallVec::from_slice(&sc.incoming[j.index()]);
        if edges.is_empty() || edges.len() > 4 {
            continue;
        }
        for &(pt, e) in &edges {
            let here = edge(f, pt, e as usize);
            if here.block != j {
                continue;
            }
            let a = f.resolve(f.list(here.args)[0]);
            let Some((x, y, signed, vals)) = crate::instcombine::ord3(f, a, 0) else { continue };
            if f.value_type(a) != f.value_type(p) {
                continue;
            }
            let target = |bits: u128| cases.iter().find(|c| c.0 as u128 == bits).map_or(default, |c| c.1);
            let (less, equal, greater) = (target(vals[0]), target(vals[1]), target(vals[2]));
            // Did this edge already ask whether the two are equal?
            let known_ne = match *f.inst(pt) {
                InstData::Brif { cond, .. } => match f.value_inst_data(cond) {
                    Some(&InstData::Icmp { cc, args: [c, d] }) => {
                        let (c, d) = (f.resolve(c), f.resolve(d));
                        ((c, d) == (x, y) || (c, d) == (y, x)) && ((cc == IntCC::Ne && e == 0) || (cc == IntCC::Eq && e == 1))
                    }
                    _ => false,
                },
                _ => false,
            };
            let call = |f: &mut Function, bc: BlockCall| {
                let vals: SmallVec<[Value; 4]> = f.list(bc.args).iter().copied().collect();
                f.block_call(bc.block, &vals)
            };
            let cold = f.blocks[j.index()].cold;
            let mut new: SmallVec<[Block; 2]> = SmallVec::new();
            // Where the two differ: one target for both ways (`a == b`
            // was all the `match` asked), or a second compare.
            let differ = if less.block == greater.block && f.list(less.args) == f.list(greater.args) {
                call(f, less)
            } else {
                let b2 = f.create_block();
                f.blocks[b2.index()].cold = cold;
                let (ci, cv) = make1(f, InstData::Icmp { cc: if signed { IntCC::Slt } else { IntCC::Ult }, args: [x, y] }, Type::I8);
                f.append_inst(b2, ci);
                let (l, g) = (call(f, less), call(f, greater));
                let br = f.make_inst(InstData::Brif { cond: cv, then_dest: l, else_dest: g }, &[]);
                f.append_inst(b2, br);
                new.push(b2);
                f.block_call(b2, &[])
            };
            let first = if known_ne {
                differ
            } else {
                let b1 = f.create_block();
                f.blocks[b1.index()].cold = cold;
                let (ci, cv) = make1(f, InstData::Icmp { cc: IntCC::Eq, args: [x, y] }, Type::I8);
                f.append_inst(b1, ci);
                let q = call(f, equal);
                let br = f.make_inst(InstData::Brif { cond: cv, then_dest: q, else_dest: differ }, &[]);
                f.append_inst(b1, br);
                new.insert(0, b1);
                f.block_call(b1, &[])
            };
            *edge_mut(f, pt, e as usize) = first;
            let pb = home.get_or_insert_with(|| crate::util::inst_blocks(f)).get(pt.index()).copied().unwrap_or(j);
            let at = f.layout.iter().position(|&b| b == pb).map_or(f.layout.len(), |k| k + 1);
            f.layout.splice(at..at, new);
            changed = true;
        }
        if changed {
            // The edges of the targets changed.
            has_incoming = false;
        }
    }
    recycle_scratch(sc);
    if changed {
        remove_unreachable_blocks(f);
    }
    changed
}

/// Folds the operations whose operands are all constants. A block that
/// threading duplicates for one way in, or leaves with one, has the
/// constants of that edge for params (the counter of each copy of an
/// unrolled loop body), and no
/// `instcombine` runs after the last `jump_thread`: `i == 9` with `i = 3`
/// would otherwise be computed at run time, from constants kept in
/// registers.
fn fold_constants(f: &mut Function) -> bool {
    let mut changed = false;
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        for k in 0..f.blocks[b.index()].insts.len() {
            let i = f.blocks[b.index()].insts[k];
            let get = |f: &Function, v: Value| const_of(f, f.resolve(v));
            let folded = match *f.inst(i) {
                InstData::Unary { op, ty, arg } => get(f, arg).and_then(|(at, x)| Some((ty, fold::unary(op, at, ty, x)?))),
                InstData::Binary { op, args: [x, y] } => match (get(f, x), get(f, y)) {
                    (Some((ty, a)), Some((_, c))) => {
                        let rty = f.value_type(f.first_result(i));
                        if rty == ty { fold::binary(op, ty, a, c).map(|r| (ty, r)) } else { None }
                    }
                    _ => None,
                },
                InstData::Icmp { cc, args: [x, y] } => match (get(f, x), get(f, y)) {
                    (Some((ty, a)), Some((_, c))) if ty.is_int() => Some((Type::I8, fold::icmp(cc, ty, a, c) as u128)),
                    (None, Some((ty, c))) if ty.is_int() => {
                        if let Some(rw) = fold_sub_cmp_zero_one(f, cc, x, c) {
                            f.insts[i.index()] = rw;
                            changed = true;
                        }
                        None
                    }
                    (Some((ty, c)), None) if ty.is_int() => {
                        if let Some(rw) = fold_sub_cmp_zero_one(f, cc.swap(), y, c) {
                            f.insts[i.index()] = rw;
                            changed = true;
                        }
                        None
                    }
                    _ => None,
                },
                _ => None,
            };
            if let Some((ty, bits)) = folded
                && f.value_type(f.first_result(i)) == ty
                && let Some(d) = const_data(ty, bits)
            {
                f.insts[i.index()] = d;
                changed = true;
            }
        }
    }
    changed
}

/// Rewrites `(a - b) <_u 1`, `(a - b) <=_u 0`, `(a - b) == 0` to `a == b`
/// (and their duals `>=_u 1`, `>_u 0`, `!= 0` to `a != b`). Unconditionally
/// sound in modular arithmetic because `a.wrapping_sub(b) == 0 <=> a == b`.
fn fold_sub_cmp_zero_one(f: &Function, cc: IntCC, lhs: Value, k: u128) -> Option<InstData> {
    let eq_cc = match (cc, k) {
        (IntCC::Ult, 1) | (IntCC::Ule, 0) | (IntCC::Eq, 0) => IntCC::Eq,
        (IntCC::Uge, 1) | (IntCC::Ugt, 0) | (IntCC::Ne, 0) => IntCC::Ne,
        _ => return None,
    };
    let lhs = f.resolve(lhs);
    let &InstData::Binary { op: BinaryOp::Isub | BinaryOp::Bxor, args } = f.value_inst_data(lhs)? else {
        return None;
    };
    Some(InstData::Icmp { cc: eq_cc, args })
}

/// Threading on dominating branches.
///
/// ```text
/// a: brif c, t, e             (t and e entered only from a)
/// ..                          p is below t: c is true there
/// p: jump j            =>     p: jump x
/// j: brif c, x, y             j: brif c, x, y      (for the other preds)
/// ```
/// `j` holds nothing but a `brif` on a condition computed above it. A
/// predecessor that lies below one side of an earlier `brif` on the same
/// condition knows the outcome and goes to that successor directly, and on
/// through further such blocks. Chains of inlined calls that each start by
/// testing the same thing (syn's `peek`s of one cursor) skip the tests of
/// the next call this way.
pub fn fact_thread(f: &mut Function) -> bool {
    let Some(entry) = f.entry_block() else { return false };
    let nb = f.blocks.len();
    let mut test: Vec<Option<(Value, BlockCall, BlockCall)>> = vec![None; nb];
    let mut any = false;
    for &b in &f.layout {
        if b == entry || !f.block_params(b).is_empty() || f.block_insts(b).len() != 1 {
            continue;
        }
        if let InstData::Brif { cond, then_dest, else_dest } = *f.inst(f.block_insts(b)[0])
            && then_dest.block != else_dest.block
        {
            test[b.index()] = Some((f.resolve(cond), then_dest, else_dest));
            any = true;
        }
    }
    if !any {
        return false;
    }
    let ana = crate::util::analyses_dom(f);
    let (cfg, dt) = (&ana.cfg, ana.dt());
    // The condition known on entry to a block: it has one incoming edge, a
    // side of a `brif`.
    let mut fact: Vec<Option<(Value, bool)>> = vec![None; nb];
    for &p in &f.layout {
        let Some(t) = f.terminator(p) else { continue };
        let InstData::Brif { cond, then_dest, else_dest } = *f.inst(t) else { continue };
        if then_dest.block == else_dest.block {
            continue;
        }
        for (d, truth) in [(then_dest, true), (else_dest, false)] {
            if cfg.preds(d.block) == [p] {
                fact[d.block.index()] = Some((f.resolve(cond), truth));
            }
        }
    }
    let known = |p: Block, c: Value| -> Option<bool> {
        let mut d = p;
        for _ in 0..64 {
            if let Some((c2, t)) = fact[d.index()]
                && c2 == c
            {
                return Some(t);
            }
            d = dt.idom(d)?;
        }
        None
    };
    let mut edits: Vec<(Inst, usize, BlockCall)> = Vec::new();
    for &j in &f.layout {
        if test[j.index()].is_none() || !dt.is_reachable(j) {
            continue;
        }
        let mut done: SmallVec<[Block; 4]> = SmallVec::new();
        for &p in cfg.preds(j) {
            if p == j || done.contains(&p) || !dt.is_reachable(p) {
                continue;
            }
            done.push(p);
            let mut target: Option<BlockCall> = None;
            let mut cur = j;
            for _ in 0..64 {
                let Some((c, t, e)) = test[cur.index()] else { break };
                let Some(k) = known(p, c) else { break };
                let d = if k { t } else { e };
                target = Some(d);
                if !d.args.is_empty() || d.block == cur || d.block == j {
                    break;
                }
                cur = d.block;
            }
            let Some(d) = target else { continue };
            let Some(pt) = f.terminator(p) else { continue };
            for e in 0..num_edges(f, pt) {
                if edge(f, pt, e).block == j {
                    edits.push((pt, e, d));
                }
            }
        }
    }
    if edits.is_empty() {
        return false;
    }
    for (pt, e, d) in edits {
        let vals: SmallVec<[Value; 4]> = f.list(d.args).iter().copied().collect();
        let bc = f.block_call(d.block, &vals);
        *edge_mut(f, pt, e) = bc;
    }
    remove_unreachable_blocks(f);
    true
}

/// `trunc p` where `p` is a block param used only there and some incoming
/// argument is a constant or assembled from pieces (`lo | hi << 32`, an
/// `Option<(Punct, Cursor)>` whose `None` writes only the niche half): the
/// param takes the narrow type and the trunc moves to the incoming edges,
/// where instcombine folds it to the low piece. The param then carries a
/// constant on the `None` edge, which jump threading needs.
pub fn sink_param_truncs(f: &mut Function) -> bool {
    let entry = f.entry_block();
    let mut changed = false;
    let mut sc: Option<ThreadScratch> = None;
    let mut has_incoming = false;
    let mut has_uses = false;
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        if Some(b) == entry || f.blocks[b.index()].params.is_empty() {
            continue;
        }
        for pos in 0..f.block_insts(b).len() {
            let i = f.block_insts(b)[pos];
            let InstData::Unary { op: UnaryOp::Trunc, ty, arg } = *f.inst(i) else { continue };
            let p = f.resolve(arg);
            let ValueDef::Param(pb, pi) = f.values[p.index()].def else { continue };
            if pb != b || !ty.is_int() {
                continue;
            }
            let s = sc.get_or_insert_with(|| THREAD_SCRATCH.try_with(|x| std::mem::take(&mut *x.borrow_mut())).unwrap_or_default());
            if !has_uses {
                use_counts_into(f, &mut s.uses);
                has_uses = true;
            }
            if s.uses[p.index()] != 1 {
                continue;
            }
            // These rewrites change edge arguments but preserve terminators and targets.
            if !has_incoming {
                incoming_edges_with_args_into(f, &mut s.incoming);
                has_incoming = true;
            }
            let edges: SmallVec<[(Inst, u32); 4]> = SmallVec::from_slice(&s.incoming[b.index()]);
            let folds = |f: &Function, a: Value| {
                iconst_of(f, a).is_some()
                    || matches!(
                        f.value_inst_data(a),
                        Some(
                            InstData::Binary { op: BinaryOp::Bor | BinaryOp::Band, .. }
                                | InstData::Unary { op: UnaryOp::Uext | UnaryOp::Sext, .. }
                        )
                    )
            };
            let arg_of = |f: &Function, t: Inst, e: u32| f.resolve(f.list(edge(f, t, e as usize).args)[pi as usize]);
            if edges.is_empty() || !edges.iter().all(|&(t, e)| folds(f, arg_of(f, t, e))) {
                continue;
            }
            let np = f.append_block_param(b, ty);
            let home = inst_blocks(f);
            for &(t, e) in &edges {
                let a = arg_of(f, t, e);
                let pblk = home[t.index()];
                let (ti, tv) = make1(f, InstData::Unary { op: UnaryOp::Trunc, ty, arg: a }, ty);
                // An unwind edge needs its argument before the invoking
                // call; a normal edge may compute it after the call.
                let pos = if e == 1 && matches!(f.inst(t), InstData::Invoke { .. }) {
                    f.end_insert_pos(pblk)
                } else {
                    f.blocks[pblk.index()].insts.len() - 1
                };
                f.blocks[pblk.index()].insts.insert(pos, ti);
                append_edge_args(f, t, e as usize, &[tv]);
            }
            replace_param_use(f, b, pi, i, np, &edges);
            changed = true;
            has_uses = false;
            break;
        }
    }
    if let Some(s) = sc {
        recycle_scratch(s);
    }
    if changed {
        f.resolve_all_aliases();
    }
    changed
}

/// `icmp cc p, k` where `p` is a block param used only there and every
/// incoming argument is a three-way comparison (an `Ordering`, see
/// `instcombine::ord3`) or a constant: the compare moves to the incoming
/// edges (an i8 param instead), where instcombine folds it to a compare of
/// the operands. Lexicographic `cmp` chains (tuples, derived `Ord`) merge
/// their `Ordering`s before testing them.
pub fn sink_ord_compares(f: &mut Function) -> bool {
    let entry = f.entry_block();
    let mut changed = false;
    let mut sc: Option<ThreadScratch> = None;
    let mut has_incoming = false;
    // Of the function as it was on entry: the first compare of a param
    // with a constant asks, and nothing is rewritten before one passed.
    let mut has_uses = false;
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        if Some(b) == entry || f.blocks[b.index()].params.is_empty() {
            continue;
        }
        for pos in 0..f.block_insts(b).len() {
            let i = f.block_insts(b)[pos];
            let InstData::Icmp { cc, args: [x, y] } = *f.inst(i) else { continue };
            let (x, y) = (f.resolve(x), f.resolve(y));
            let (p, cc, k) = match (iconst_of(f, x), iconst_of(f, y)) {
                (None, Some((_, k))) => (x, cc, k),
                (Some((_, k)), None) => (y, cc.swap(), k),
                _ => continue,
            };
            let ValueDef::Param(pb, pi) = f.values[p.index()].def else { continue };
            if pb != b {
                continue;
            }
            let s = sc.get_or_insert_with(|| THREAD_SCRATCH.try_with(|x| std::mem::take(&mut *x.borrow_mut())).unwrap_or_default());
            if !has_uses {
                use_counts_into(f, &mut s.uses);
                has_uses = true;
            }
            if s.uses[p.index()] != 1 {
                continue;
            }
            // These rewrites change edge arguments but preserve terminators and targets.
            if !has_incoming {
                incoming_edges_with_args_into(f, &mut s.incoming);
                has_incoming = true;
            }
            let edges: SmallVec<[(Inst, u32); 4]> = SmallVec::from_slice(&s.incoming[b.index()]);
            if edges.is_empty() {
                continue;
            }
            let ok = edges.iter().all(|&(t, e)| {
                let a = f.resolve(f.list(edge(f, t, e as usize).args)[pi as usize]);
                iconst_of(f, a).is_some() || crate::instcombine::ord3(f, a, 0).is_some()
            });
            if !ok {
                continue;
            }
            let np = f.append_block_param(b, Type::I8);
            let kty = f.value_type(p);
            for &(t, e) in &edges {
                let a = f.resolve(f.list(edge(f, t, e as usize).args)[pi as usize]);
                // On an unwind edge the compare must precede the call,
                // not just the predecessor's terminator.
                let pblk = f.layout.iter().copied().find(|&bb| f.terminator(bb) == Some(t)).unwrap();
                let (ki, kv) = make_const(f, kty, k).unwrap();
                let (ci, cv) = make1(f, InstData::Icmp { cc, args: [a, kv] }, Type::I8);
                let pos = if e == 1 && matches!(f.inst(t), InstData::Invoke { .. }) {
                    f.end_insert_pos(pblk)
                } else {
                    f.blocks[pblk.index()].insts.len() - 1
                };
                f.blocks[pblk.index()].insts.insert(pos, ki);
                f.blocks[pblk.index()].insts.insert(pos + 1, ci);
                append_edge_args(f, t, e as usize, &[cv]);
            }
            replace_param_use(f, b, pi, i, np, &edges);
            changed = true;
            break;
        }
    }
    if let Some(s) = sc {
        recycle_scratch(s);
    }
    if changed {
        f.resolve_all_aliases();
    }
    changed
}

/// The result of the sunk instruction now arrives as the new parameter.
fn replace_param_use(f: &mut Function, b: Block, pi: u16, i: Inst, np: Value, edges: &[(Inst, u32)]) {
    f.replace_uses(f.first_result(i), np);
    f.blocks[b.index()].insts.retain(|&x| x != i);
    let mut keep = vec![true; f.block_params(b).len()];
    keep[pi as usize] = false;
    remove_block_params(f, b, &keep, edges);
}

/// `icmp cc p, k` on a block param `p` whose every incoming argument decides
/// the compare the same way (by its constant value or its range) becomes
/// that constant: `p` is a decoded `char` or the `None` niche, and every edge
/// passes a decoded value.
pub fn fold_param_compares(f: &mut Function) -> bool {
    let entry = f.entry_block();
    let mut sc: Option<ThreadScratch> = None;
    let mut has_incoming = false;
    let mut changed = false;
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        let mut idx = 0;
        while idx < f.blocks[b.index()].insts.len() {
            let ins = f.blocks[b.index()].insts[idx];
            idx += 1;
            let InstData::Icmp { cc, args: [x, y] } = *f.inst(ins) else { continue };
            let (x, y) = (f.resolve(x), f.resolve(y));
            let (p, cc, k) = match (iconst_of(f, x), iconst_of(f, y)) {
                (None, Some((_, k))) => (x, cc, k),
                (Some((_, k)), None) => (y, cc.swap(), k),
                _ => continue,
            };
            let ValueDef::Param(pb, pi) = f.values[p.index()].def else { continue };
            if Some(pb) == entry {
                continue;
            }
            let ty = f.value_type(p);
            let s = sc.get_or_insert_with(|| THREAD_SCRATCH.try_with(|x| std::mem::take(&mut *x.borrow_mut())).unwrap_or_default());
            if !has_incoming {
                incoming_edges_with_args_into(f, &mut s.incoming);
                has_incoming = true;
            }
            let inc = &s.incoming;
            let mut res: Option<bool> = None;
            let mut ok = !inc[pb.index()].is_empty();
            for &(t, e) in &inc[pb.index()] {
                let a = f.resolve(f.list(edge(f, t, e as usize).args)[pi as usize]);
                let r = match iconst_of(f, a) {
                    Some((_, c)) => Some(fold::icmp(cc, ty, c, k)),
                    None => icmp_by_bits(f, pb, &[], &[], a, cc, (ty, k)),
                };
                match (r, res) {
                    (Some(r), None) => res = Some(r),
                    (Some(r), Some(q)) if r == q => {}
                    _ => {
                        ok = false;
                        break;
                    }
                }
            }
            let (true, Some(r)) = (ok, res) else { continue };
            let Some((ci, cv)) = make_const(f, Type::I8, r as u128) else { continue };
            let old = f.first_result(ins);
            f.blocks[b.index()].insts[idx - 1] = ci;
            f.replace_uses(old, cv);
            changed = true;
        }
    }
    if let Some(s) = sc {
        recycle_scratch(s);
    }
    if changed {
        f.resolve_all_aliases();
    }
    changed
}

/// The values of `x` for which `icmp cc x, k` is `want`, as an interval
/// `[lo, hi]` in the signed or unsigned order (`signed`), if it is one.
fn cc_range(cc: IntCC, k: u128, ty: Type, want: bool) -> Option<(bool, u128, u128)> {
    let cc = if want { cc } else { cc.inverse() };
    let umax = mask(ty, u128::MAX);
    let (smin, smax) = (fold::signed_min_bits(ty), fold::signed_max_bits(ty));
    Some(match cc {
        IntCC::Uge => (false, k, umax),
        IntCC::Ugt if k < umax => (false, k + 1, umax),
        IntCC::Ule => (false, 0, k),
        IntCC::Ult if k > 0 => (false, 0, k - 1),
        IntCC::Sge => (true, k, smax),
        IntCC::Sgt if k != smax => (true, mask(ty, k.wrapping_add(1)), smax),
        IntCC::Sle => (true, smin, k),
        IntCC::Slt if k != smin => (true, smin, mask(ty, k.wrapping_sub(1))),
        IntCC::Eq => (false, k, k),
        // All but an end of the range (a niche: `Option<char>`'s `None`).
        IntCC::Ne if k == umax => (false, 0, umax - 1),
        IntCC::Ne if k == 0 => (false, 1, umax),
        _ => return None,
    })
}

/// `x >= a` then `x <= b` (any order, either polarity, signed or not) with
/// a shared failure target becomes one test `(x - lo) ule (hi - lo)`:
/// ```text
/// a: brif (x uge 48), b, fail        a: d = isub x, 48
/// b: brif (x ule 55), ok, fail   =>     brif (d ule 7), ok, fail
/// ```
pub fn merge_range_checks(f: &mut Function) -> bool {
    let mut budget = 4;
    merge_range_checks_budget(f, &mut budget)
}

fn merge_range_checks_budget(f: &mut Function, budget: &mut usize) -> bool {
    // A merged test can merge with the one above it: up to 4 rounds per call,
    // bounded by the caller's remaining round budget.
    let rounds = (*budget).min(4);
    let mut changed = false;
    for _ in 0..rounds {
        *budget -= 1;
        if !merge_range_checks_once(f) {
            break;
        }
        changed = true;
    }
    changed
}

/// True if `n` is known to satisfy `0 <=u n <=u signed_max_bits(bound_ty)` on
/// entry to block `at`, either statically (`umax_of`) or from a dominating
/// branch edge in the pre-edit snapshot `(cfg, dt, brifs)`.
fn nonneg_at(
    f: &Function,
    cfg: &forge_ir::analysis::Cfg,
    dt: &forge_ir::analysis::DomTree,
    brifs: &[Option<(Value, Block, Block)>],
    at: Block,
    n: Value,
    bound_ty: Type,
) -> bool {
    let n = f.resolve(n);
    let ty = f.value_type(n);
    if !ty.is_int() {
        return false;
    }
    let lim = fold::signed_max_bits(bound_ty);
    if crate::instcombine::umax_of(f, n, 0) <= lim {
        return true;
    }
    let same_ty = ty == bound_ty;
    let neg1 = mask(ty, u128::MAX);
    let mut cur = at;
    for _ in 0..64 {
        let Some(p) = dt.idom(cur) else { break };
        if cfg.preds(cur) == [p]
            && let Some((cond, th, el)) = brifs[p.index()]
            && let Some(&InstData::Icmp { cc, args: [x, y] }) = f.value_inst_data(cond)
        {
            let cc = if th == cur {
                cc
            } else if el == cur {
                cc.inverse()
            } else {
                cur = p;
                continue;
            };
            let (x, y) = (f.resolve(x), f.resolve(y));
            let proves = |lhs: Value, c: IntCC, rhs: Value| -> bool {
                if lhs != n {
                    return false;
                }
                match c {
                    IntCC::Sge if same_ty => iconst_of(f, rhs).is_some_and(|(_, k)| sext(ty, k) >= 0)
                        || crate::instcombine::is_nonnegative(f, rhs),
                    IntCC::Sgt if same_ty => iconst_of(f, rhs).is_some_and(|(_, k)| k == neg1 || sext(ty, k) >= 0)
                        || crate::instcombine::is_nonnegative(f, rhs),
                    IntCC::Eq => iconst_of(f, rhs).is_some_and(|(_, k)| k <= lim)
                        || crate::instcombine::umax_of(f, rhs, 0) <= lim,
                    IntCC::Ule => iconst_of(f, rhs).is_some_and(|(_, k)| k <= lim)
                        || crate::instcombine::umax_of(f, rhs, 0) <= lim,
                    IntCC::Ult => iconst_of(f, rhs).is_some_and(|(_, k)| k <= lim.saturating_add(1))
                        || crate::instcombine::umax_of(f, rhs, 0) <= lim.saturating_add(1),
                    _ => false,
                }
            };
            if proves(x, cc, y) || proves(y, cc.swap(), x) {
                return true;
            }
        }
        cur = p;
    }
    false
}

fn merge_range_checks_once(f: &mut Function) -> bool {
    let test = |f: &Function, c: Value| -> Option<(Value, IntCC, u128)> {
        let &InstData::Icmp { cc, args: [a, b] } = f.value_inst_data(c)? else { return None };
        match (iconst_of(f, a), iconst_of(f, b)) {
            (None, Some((_, k))) => Some((f.resolve(a), cc, k)),
            (Some((_, k)), None) => Some((f.resolve(b), cc.swap(), k)),
            _ => None,
        }
    };
    let mut changed = false;
    // Snapshot analyses and original `Brif` edges of the pre-edit graph at the
    // first qualifying pair so in-place terminator rewrites later in the round
    // never desynchronize `nonneg_at` from `cfg`/`dt`.
    struct MergeAna {
        ana: std::rc::Rc<crate::util::Analyses>,
        brifs: Vec<Option<(Value, Block, Block)>>,
    }
    let mut ana: Option<MergeAna> = None;
    let mut dead: Vec<Block> = Vec::new();
    // Replaced conditions, with the block that tested them.
    let mut stale: Vec<(Block, Value)> = Vec::new();
    // Values used outside the block that defines them.
    let mut outside = None;
    for bi in 0..f.layout.len() {
        let a = f.layout[bi];
        if dead.contains(&a) {
            continue;
        }
        let Some(ta) = f.terminator(a) else { continue };
        let InstData::Brif { cond: ca, then_dest: at, else_dest: ae } = *f.inst(ta) else { continue };
        let Some(&InstData::Icmp { cc: raw_cca, args: raw_args_a }) = f.value_inst_data(f.resolve(ca)) else { continue };
        let ty_a = f.value_type(raw_args_a[0]);
        if !ty_a.is_int() || ty_a.bits() > 64 {
            continue;
        }
        let const_a = test(f, ca);
        for (to_b, fail_a, b_on_true) in [(at, ae, true), (ae, at, false)] {
            let b = to_b.block;
            if b == a || !to_b.args.is_empty() || dead.contains(&b) || !f.block_params(b).is_empty() {
                continue;
            }
            let ins = f.block_insts(b);
            let Some(&tb) = ins.last() else { continue };
            let InstData::Brif { cond: cb, then_dest: bt, else_dest: be } = *f.inst(tb) else { continue };
            let Some(&InstData::Icmp { cc: raw_ccb, args: raw_args_b }) = f.value_inst_data(f.resolve(cb)) else { continue };
            let ty_b = f.value_type(raw_args_b[0]);
            if !ty_b.is_int() || ty_b.bits() > 64 {
                continue;
            }
            let const_b = test(f, cb);
            let same_const_var = ty_b == ty_a
                && match (const_a, const_b) {
                    (Some((xa, _, _)), Some((xb, _, _))) => xa == xb,
                    _ => false,
                };
            // Quick syntactic filter before computing CFG/DomTree.
            if !same_const_var {
                let cca_eff = if b_on_true { raw_cca } else { raw_cca.inverse() };
                let has_dyn_pair = [true, false].into_iter().any(|ok_on_true| {
                    let ccb_eff = if ok_on_true { raw_ccb } else { raw_ccb.inverse() };
                    crate::instcombine::match_nonneg_upper_check(f, cca_eff, raw_args_a, ccb_eff, raw_args_b, false).is_some()
                });
                if !has_dyn_pair {
                    continue;
                }
                // For dynamic non-negative range checks, allow a few pure cheap
                // helper ops in `b` (e.g. `sext`/`uext` casting `nr: i32` to `usize`,
                // or cheap address/offset arithmetic) that hoist cleanly into `a`.
                let mut pure_ops = 0usize;
                let ok_body = ins.iter().all(|&i| {
                    i == tb
                        || match *f.inst(i) {
                            InstData::Iconst { .. } | InstData::Icmp { .. } => true,
                            InstData::Unary { op: UnaryOp::Uext | UnaryOp::Sext | UnaryOp::Trunc | UnaryOp::NonNull, .. }
                            | InstData::Binary {
                                op: BinaryOp::Iadd | BinaryOp::Isub | BinaryOp::Band | BinaryOp::Bor | BinaryOp::Bxor | BinaryOp::Ishl | BinaryOp::Ushr | BinaryOp::Sshr,
                                ..
                            } => {
                                pure_ops += 1;
                                pure_ops <= 4
                            }
                            _ => false,
                        }
                });
                if !ok_body {
                    continue;
                }
            } else if !ins.iter().all(|&i| i == tb || matches!(f.inst(i), InstData::Iconst { .. } | InstData::Icmp { .. })) {
                continue;
            }
            let ana_ref = ana.get_or_insert_with(|| {
                let ana = crate::util::analyses_dom(f);
                let mut brifs = vec![None; f.blocks.len()];
                for &blk in &f.layout {
                    if let Some(t) = f.terminator(blk)
                        && let InstData::Brif { cond, then_dest, else_dest } = *f.inst(t)
                        && then_dest.block != else_dest.block
                    {
                        brifs[blk.index()] = Some((f.resolve(cond), then_dest.block, else_dest.block));
                    }
                }
                MergeAna { ana, brifs }
            });
            if ana_ref.ana.cfg.preds(b) != [a] {
                continue;
            }
            let local: SmallVec<[Value; 4]> = ins.iter().flat_map(|&i| f.inst_results(i)).collect();
            for (ok, fail_b, ok_on_true) in [(bt, be, true), (be, bt, false)] {
                let same_fail = fail_b.block == fail_a.block && f.list(fail_b.args) == f.list(fail_a.args);
                if !same_fail {
                    continue;
                }
                // Non-constant signed two-sided range check:
                // `(x >=s 0) && (x <s/<=s/<u/<=u N)` (incl. widened `sext`/`uext`)
                // with `N <= signed_max(bound_ty)` -> `x ult N` (or `ule`).
                if !same_const_var {
                    let cca_eff = if b_on_true { raw_cca } else { raw_cca.inverse() };
                    let ccb_eff = if ok_on_true { raw_ccb } else { raw_ccb.inverse() };
                    let Some(m) =
                        crate::instcombine::match_nonneg_upper_check(f, cca_eff, raw_args_a, ccb_eff, raw_args_b, false)
                    else {
                        continue;
                    };
                    let cb_r = f.resolve(cb);
                    let cb_inst = f.value_inst(cb_r).filter(|ci| ins.contains(ci));
                    // Only `cb_inst` is dropped; every other instruction in `b`
                    // (pure casts/consts/arithmetic) is hoisted verbatim to `a`,
                    // preserving SSA dominance for all uses in `ok` and beyond.
                    if let Some(ci) = cb_inst {
                        if m.x == cb_r
                            || m.n == cb_r
                            || f.list(ok.args).iter().any(|v| f.resolve(*v) == cb_r)
                            || f.list(fail_b.args).iter().any(|v| f.resolve(*v) == cb_r)
                        {
                            continue;
                        }
                        let mut used_in_b = false;
                        for &i in ins {
                            if i != tb && i != ci {
                                f.for_each_arg(i, |v| used_in_b |= f.resolve(v) == cb_r);
                            }
                        }
                        if used_in_b {
                            continue;
                        }
                        let used = outside.get_or_insert_with(|| used_outside(f).set);
                        if used.contains(cb_r.index()) {
                            continue;
                        }
                    }
                    if !nonneg_at(f, &ana_ref.ana.cfg, ana_ref.ana.dt(), &ana_ref.brifs, a, m.n, m.bound_ty) {
                        continue;
                    }
                    let hoist: SmallVec<[Inst; 6]> = ins
                        .iter()
                        .copied()
                        .filter(|&i| i != tb && Some(i) != cb_inst)
                        .collect();
                    let pos = f.blocks[a.index()].insts.len() - 1;
                    let (qi, qv) = make1(f, InstData::Icmp { cc: m.combined, args: [m.x, m.n] }, Type::I8);
                    for (k, hi) in hoist.iter().copied().enumerate() {
                        f.blocks[a.index()].insts.insert(pos + k, hi);
                    }
                    f.blocks[a.index()].insts.insert(pos + hoist.len(), qi);
                    if !hoist.is_empty() {
                        f.blocks[b.index()].insts.retain(|i| !hoist.contains(i));
                    }
                    let okv: SmallVec<[Value; 4]> = f.list(ok.args).iter().copied().collect();
                    let failv: SmallVec<[Value; 4]> = f.list(fail_a.args).iter().copied().collect();
                    let okc = f.block_call(ok.block, &okv);
                    let failc = f.block_call(fail_a.block, &failv);
                    f.insts[ta.index()] = InstData::Brif { cond: qv, then_dest: okc, else_dest: failc };
                    stale.push((a, f.resolve(ca)));
                    dead.push(b);
                    changed = true;
                    break;
                }
                if f.list(ok.args).iter().any(|v| local.contains(&f.resolve(*v))) {
                    continue;
                }
                let (Some((x, cca, ka)), Some((_, ccb, kb))) = (const_a, const_b) else { continue };
                let ty = ty_a;
                // Any value of b other than the branch must be unused elsewhere.
                let Some((sb, lb, hb)) = cc_range(ccb, kb, ty, ok_on_true) else { continue };
                let (sa, la, ha) = match cc_range(cca, ka, ty, b_on_true) {
                    Some(r) => r,
                    // b accepts one value and a lets it through (`x != '\''`
                    // then `x == '='`): a adds nothing.
                    None if lb == hb && fold::icmp(cca, ty, lb, ka) == b_on_true => (sb, lb, hb),
                    None => continue,
                };
                if sa != sb {
                    continue;
                }
                let key = |v: u128| if sa { v ^ fold::signed_min_bits(ty) } else { v };
                let (lo, hi) = if key(la) >= key(lb) { (la, None) } else { (lb, None::<()>) };
                let hi_v = if key(ha) <= key(hb) { ha } else { hb };
                let _ = hi;
                if key(lo) > key(hi_v) {
                    continue;
                }
                let used = outside.get_or_insert_with(|| used_outside(f).set);
                if local.iter().any(|v| used.contains(v.index())) {
                    continue;
                }
                let span = mask(ty, hi_v.wrapping_sub(lo));
                // Rewrite a's branch: d = x - lo; brif (d ule span), ok, fail
                // (x == lo for a single value, or x ule span directly when lo == 0).
                let pos = f.blocks[a.index()].insts.len() - 1;
                let qv = if span == 0 {
                    let (ki, kv) = make_const(f, ty, lo).unwrap();
                    let (qi, qv) = make1(f, InstData::Icmp { cc: IntCC::Eq, args: [x, kv] }, Type::I8);
                    for (k, i) in [ki, qi].into_iter().enumerate() {
                        f.blocks[a.index()].insts.insert(pos + k, i);
                    }
                    qv
                } else if lo == 0 {
                    let (si, sv) = make_const(f, ty, span).unwrap();
                    let (qi, qv) = make1(f, InstData::Icmp { cc: IntCC::Ule, args: [x, sv] }, Type::I8);
                    for (k, i) in [si, qi].into_iter().enumerate() {
                        f.blocks[a.index()].insts.insert(pos + k, i);
                    }
                    qv
                } else {
                    let (ki, kv) = make_const(f, ty, lo).unwrap();
                    let (di, dv) = make1(f, InstData::Binary { op: BinaryOp::Isub, args: [x, kv] }, ty);
                    let (si, sv) = make_const(f, ty, span).unwrap();
                    let (qi, qv) = make1(f, InstData::Icmp { cc: IntCC::Ule, args: [dv, sv] }, Type::I8);
                    for (k, i) in [ki, di, si, qi].into_iter().enumerate() {
                        f.blocks[a.index()].insts.insert(pos + k, i);
                    }
                    qv
                };
                let okv: SmallVec<[Value; 4]> = f.list(ok.args).iter().copied().collect();
                let failv: SmallVec<[Value; 4]> = f.list(fail_a.args).iter().copied().collect();
                let okc = f.block_call(ok.block, &okv);
                let failc = f.block_call(fail_a.block, &failv);
                f.insts[ta.index()] = InstData::Brif { cond: qv, then_dest: okc, else_dest: failc };
                stale.push((a, f.resolve(ca)));
                dead.push(b);
                changed = true;
                break;
            }
            if changed && dead.last() == Some(&b) {
                break;
            }
        }
    }
    if changed {
        remove_unreachable_blocks(f);
        // The old compares are usually dead now.
        let uses = use_counts(f);
        for (a, c) in stale {
            if uses[c.index()] == 0
                && let Some(i) = f.value_inst(c)
            {
                f.blocks[a.index()].insts.retain(|&x| x != i);
            }
        }
    }
    changed
}

/// The values `[lo, hi]` (unsigned, `hi < 64`) of `x` for which `cond` is
/// true: `x == k`, `x ule k`, `x ult k`, `(x - lo) ule span`.
fn small_set(f: &Function, cond: Value) -> Option<(Value, u128, u128)> {
    let &InstData::Icmp { cc, args: [a, b] } = f.value_inst_data(cond)? else { return None };
    let (_, k) = iconst_of(f, b)?;
    let a = f.resolve(a);
    let ty = f.value_type(a);
    if !ty.is_int() || ty.bits() > 64 {
        return None;
    }
    let (x, lo, hi) = match cc {
        IntCC::Eq => (a, k, k),
        IntCC::Ule | IntCC::Ult => {
            let hi = if cc == IntCC::Ule { k } else { k.checked_sub(1)? };
            match f.value_inst_data(a) {
                Some(&InstData::Binary { op: BinaryOp::Iadd, args: [x, d] }) if iconst_of(f, d).is_some() => {
                    let lo = mask(ty, iconst_of(f, d)?.1.wrapping_neg());
                    (f.resolve(x), lo, lo.checked_add(hi)?)
                }
                Some(&InstData::Binary { op: BinaryOp::Isub, args: [x, d] }) if iconst_of(f, d).is_some() => {
                    let lo = iconst_of(f, d)?.1;
                    (f.resolve(x), lo, lo.checked_add(hi)?)
                }
                _ => (a, 0, hi),
            }
        }
        _ => return None,
    };
    (hi < 64 && lo <= hi && iconst_of(f, x).is_none()).then_some((x, lo, hi))
}

/// A chain of tests of one value against small constants, all sending
/// their hits to the same place, becomes a range check and a bit test:
/// ```text
/// a: brif (x == 32), ws, b               a: brif (x ule 32), t, rest
/// b: brif ((x - 9) ule 4), ws, rest  =>  t: brif ((0x100003e00 >> x) & 1), ws, rest
/// ```
/// (`char::is_whitespace`'s ASCII part). Values above the largest member
/// leave after one compare.
pub fn bit_tests(f: &mut Function) -> bool {
    let mut ana = None;
    // Of the function as it was on entry: the first chain link asks, and
    // nothing is rewritten before a chain has a link.
    let mut uo: Option<UsedOutside> = None;
    let mut dead = BitSet::new(f.blocks.len());
    let mut changed = false;
    for a in f.layout.clone() {
        if dead.contains(a.index()) {
            continue;
        }
        let Some(ta) = f.terminator(a) else { continue };
        let InstData::Brif { cond, then_dest: hit, else_dest: mut miss } = *f.inst(ta) else { continue };
        let Some((x, lo, hi)) = small_set(f, cond) else { continue };
        let mut set: u64 = (u64::MAX >> (63 - (hi - lo) as u32)) << lo;
        let mut chain: SmallVec<[Block; 4]> = SmallVec::new();
        let mut cur = a;
        loop {
            let b = miss.block;
            if b == a || chain.contains(&b) || !miss.args.is_empty() || !f.block_params(b).is_empty() {
                break;
            }
            let ins = f.block_insts(b);
            let Some(&tb) = ins.last() else { break };
            let InstData::Brif { cond: cb, then_dest: bh, else_dest: bm } = *f.inst(tb) else { break };
            let Some((xb, lb, hb)) = small_set(f, cb) else { break };
            if xb != x || bh.block != hit.block || f.list(bh.args) != f.list(hit.args) {
                break;
            }
            if ana.get_or_insert_with(|| crate::util::analyses(f)).cfg.preds(b) != [cur] {
                break;
            }
            let used_outside = &uo.get_or_insert_with(|| used_outside(f)).set;
            let pure = ins.iter().all(|&i| {
                i == tb
                    || (f.inst(i).is_pure()
                        && matches!(f.inst(i), InstData::Iconst { .. } | InstData::Icmp { .. } | InstData::Binary { .. })
                        && f.inst_results(i).all(|v| !used_outside.contains(v.index())))
            });
            if !pure {
                break;
            }
            set |= (u64::MAX >> (63 - (hb - lb) as u32)) << lb;
            chain.push(b);
            cur = b;
            miss = bm;
        }
        if chain.is_empty() || set.count_ones() < 3 {
            continue;
        }
        // The final miss edge must not use values of the dropped blocks.
        let missv: SmallVec<[Value; 4]> = f.list(miss.args).iter().map(|&v| f.resolve(v)).collect();
        let home = &uo.as_ref().expect("a chain link asked").home;
        if missv.iter().any(|&v| f.value_inst(v).is_some_and(|d| chain.contains(&home[d.index()]))) {
            continue;
        }
        let ty = f.value_type(x);
        let top = 63 - set.leading_zeros() as u128;
        let hitv: SmallVec<[Value; 4]> = f.list(hit.args).iter().copied().collect();
        // a: brif (x ule top), t, miss
        let (ki, kv) = make_const(f, ty, top).unwrap();
        let (qi, qv) = make1(f, InstData::Icmp { cc: IntCC::Ule, args: [x, kv] }, Type::I8);
        let pos = f.blocks[a.index()].insts.len() - 1;
        f.blocks[a.index()].insts.insert(pos, ki);
        f.blocks[a.index()].insts.insert(pos + 1, qi);
        let t = f.create_block();
        let tc = f.block_call(t, &[]);
        let mc = f.block_call(miss.block, &missv);
        f.insts[ta.index()] = InstData::Brif { cond: qv, then_dest: tc, else_dest: mc };
        // t: brif ((set >> x) & 1), hit, miss
        let x64 = if ty == Type::I64 {
            x
        } else {
            let (i, v) = make1(f, InstData::Unary { op: UnaryOp::Uext, ty: Type::I64, arg: x }, Type::I64);
            f.append_inst(t, i);
            v
        };
        let (si, sv) = make_const(f, Type::I64, set as u128).unwrap();
        let (hi_, hv) = make1(f, InstData::Binary { op: BinaryOp::Ushr, args: [sv, x64] }, Type::I64);
        let (oi, ov) = make_const(f, Type::I64, 1).unwrap();
        let (bi, bv) = make1(f, InstData::Binary { op: BinaryOp::Band, args: [hv, ov] }, Type::I64);
        for i in [si, hi_, oi, bi] {
            f.append_inst(t, i);
        }
        let hc = f.block_call(hit.block, &hitv);
        let mc2 = f.block_call(miss.block, &missv);
        let br = f.make_inst(InstData::Brif { cond: bv, then_dest: hc, else_dest: mc2 }, &[]);
        f.append_inst(t, br);
        let at = f.layout.iter().position(|&b| b == a).unwrap();
        f.layout.insert(at + 1, t);
        for &c in &chain {
            dead.insert(c.index());
        }
        changed = true;
    }
    if changed {
        remove_unreachable_blocks(f);
    }
    changed
}

/// [`inst_blocks`], and the values used outside the block that defines
/// them. Walks every operand: computed when a candidate first asks.
struct UsedOutside {
    home: Vec<Block>,
    set: BitSet,
}

fn used_outside(f: &Function) -> UsedOutside {
    let mut set = BitSet::new(f.values.len());
    let home = inst_blocks(f);
    for &b in &f.layout {
        for &i in f.block_insts(b) {
            f.for_each_arg(i, |v| {
                let v = f.resolve(v);
                if f.value_inst(v).is_some_and(|d| home[d.index()] != b) {
                    set.insert(v.index());
                }
            });
        }
    }
    UsedOutside { home, set }
}

const UNUSED_BLOCK: u32 = u32::MAX;

/// Moves constants (`iconst`, `symbol_addr`) used in exactly one other
/// block to the start of that block. Returns `true` if any constant moved.
fn sink_constants(f: &mut Function, use_block: &mut Vec<u32>) -> bool {
    // Per value: the one block using it, `MANY` for several, `UNUSED_BLOCK`.
    const MANY: u32 = u32::MAX - 1;
    let resolved = crate::util::pipe_operands_resolved(f);
    use_block.clear();
    use_block.resize(f.values.len(), UNUSED_BLOCK);
    let mut consts: SmallVec<[(Block, Inst); 16]> = SmallVec::new();
    macro_rules! mark_val {
        ($v:expr, $b:expr) => {{
            let v = if resolved { $v } else { f.resolve($v) };
            let u = &mut use_block[v.index()];
            if *u == UNUSED_BLOCK {
                *u = $b.0;
            } else if *u != $b.0 {
                *u = MANY;
            }
        }};
    }
    for &b in &f.layout {
        for &i in f.block_insts(b) {
            match *f.inst(i) {
                InstData::Iconst { .. } | InstData::SymbolAddr { .. } => {
                    consts.push((b, i));
                }
                InstData::Fconst { .. }
                | InstData::Vconst { .. }
                | InstData::StackAddr { .. }
                | InstData::TlsAddr { .. }
                | InstData::Trap { .. }
                | InstData::LandingPad
                | InstData::VariadicStart
                | InstData::Fence { .. } => {}
                InstData::Unary { arg, .. }
                | InstData::Load { addr: arg, .. }
                | InstData::AtomicLoad { addr: arg, .. }
                | InstData::Splat { arg, .. } => mark_val!(arg, b),
                InstData::Binary { args: [a, b2], .. }
                | InstData::Icmp { args: [a, b2], .. }
                | InstData::Fcmp { args: [a, b2], .. }
                | InstData::Overflow { args: [a, b2], .. }
                | InstData::Store { value: a, addr: b2, .. }
                | InstData::AtomicStore { value: a, addr: b2, .. } => {
                    mark_val!(a, b);
                    mark_val!(b2, b);
                }
                InstData::Select { cond, args: [a, b2] } => {
                    mark_val!(cond, b);
                    mark_val!(a, b);
                    mark_val!(b2, b);
                }
                InstData::Call { args, .. } | InstData::Return { args } => {
                    for &v in f.list(args) {
                        mark_val!(v, b);
                    }
                }
                InstData::Jump { dest } => {
                    for &v in f.list(dest.args) {
                        mark_val!(v, b);
                    }
                }
                InstData::Brif { cond, then_dest, else_dest } => {
                    mark_val!(cond, b);
                    for &v in f.list(then_dest.args) {
                        mark_val!(v, b);
                    }
                    for &v in f.list(else_dest.args) {
                        mark_val!(v, b);
                    }
                }
                _ => {
                    f.for_each_arg(i, |v| {
                        mark_val!(v, b);
                    });
                }
            }
        }
    }
    let mut moves: SmallVec<[(Block, Inst, Block); 8]> = SmallVec::new();
    for (b, i) in consts {
        let r = f.first_result(i);
        let u = use_block[r.index()];
        if u != UNUSED_BLOCK && u != MANY && u != b.0 {
            moves.push((b, i, Block(u)));
        }
    }
    let moved = !moves.is_empty();
    for (b, i, u) in moves {
        f.blocks[b.index()].insts.retain(|&x| x != i);
        f.blocks[u.index()].insts.insert(0, i);
    }
    moved
}

/// An exact subset of `0..=max` represented as a circular inclusive interval
/// modulo `max + 1` (a power of two `<= 2^64`).
///
/// Verified in `wave28_json_range_threading.lean` (`RangeSet`, `range_mem`,
/// `range_of_icmp_iff`, `range_of_shifted_ule_iff`, `range_decide_sound`,
/// `range_intersect_sound`, `range_lift_uext_sound`, `range_restrict_uext_sound`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum RangeSet {
    Empty,
    Full,
    /// Proper non-empty circular arc `[lo, hi]` mod `(max + 1)`:
    /// `lo <= max`, `hi <= max`, and `((hi.wrapping_sub(lo)) & max) < max`.
    Arc { lo: u128, hi: u128 },
}

impl RangeSet {
    fn from_icmp(cc: IntCC, k: u128, max: u128) -> Self {
        let k = k & max;
        let sign = if cc.is_signed() { (max >> 1) + 1 } else { 0 };
        let ks = k ^ sign;
        match cc {
            IntCC::Eq => {
                if max == 0 {
                    Self::Full
                } else {
                    Self::Arc { lo: k, hi: k }
                }
            }
            IntCC::Ne => {
                if max == 0 {
                    Self::Empty
                } else {
                    Self::Arc {
                        lo: k.wrapping_add(1) & max,
                        hi: k.wrapping_sub(1) & max,
                    }
                }
            }
            IntCC::Ult | IntCC::Slt => {
                if ks == 0 {
                    Self::Empty
                } else {
                    Self::Arc { lo: sign, hi: (ks - 1) ^ sign }
                }
            }
            IntCC::Ule | IntCC::Sle => {
                if ks == max {
                    Self::Full
                } else {
                    Self::Arc { lo: sign, hi: k }
                }
            }
            IntCC::Ugt | IntCC::Sgt => {
                if ks == max {
                    Self::Empty
                } else {
                    Self::Arc { lo: (ks + 1) ^ sign, hi: max ^ sign }
                }
            }
            IntCC::Uge | IntCC::Sge => {
                if ks == 0 {
                    Self::Full
                } else {
                    Self::Arc { lo: k, hi: max ^ sign }
                }
            }
        }
    }

    fn from_shifted_ule(lo: u128, span: u128, max: u128) -> Self {
        let lo = lo & max;
        let span = span & max;
        if span == max {
            Self::Full
        } else {
            Self::Arc { lo, hi: lo.wrapping_add(span) & max }
        }
    }

    fn from_shifted_unsigned(cc: IntCC, lo: u128, k: u128, max: u128) -> Option<Self> {
        let k = k & max;
        match cc {
            IntCC::Ule => Some(Self::from_shifted_ule(lo, k, max)),
            IntCC::Ult => Some(if k == 0 {
                Self::Empty
            } else {
                Self::from_shifted_ule(lo, k - 1, max)
            }),
            IntCC::Ugt => Some(Self::from_shifted_ule(lo, k, max).complement(max)),
            IntCC::Uge => Some(if k == 0 {
                Self::Full
            } else {
                Self::from_shifted_ule(lo, k - 1, max).complement(max)
            }),
            _ => None,
        }
    }

    fn complement(self, max: u128) -> Self {
        match self {
            Self::Empty => Self::Full,
            Self::Full => Self::Empty,
            Self::Arc { lo, hi } => Self::Arc {
                lo: hi.wrapping_add(1) & max,
                hi: lo.wrapping_sub(1) & max,
            },
        }
    }

    fn overlaps(self, other: Self, max: u128) -> bool {
        match (self, other) {
            (Self::Empty, _) | (_, Self::Empty) => false,
            (Self::Full, _) | (_, Self::Full) => true,
            (Self::Arc { lo: a, hi: b }, Self::Arc { lo: c, hi: d }) => {
                (c.wrapping_sub(a) & max) <= (b.wrapping_sub(a) & max)
                    || (a.wrapping_sub(c) & max) <= (d.wrapping_sub(c) & max)
            }
        }
    }

    fn decide(known: Self, query: Self, max: u128) -> Option<bool> {
        if known == Self::Empty {
            return None;
        }
        if !known.overlaps(query, max) {
            Some(false)
        } else if !known.overlaps(query.complement(max), max) {
            Some(true)
        } else {
            None
        }
    }

    /// Sound over-approximation of `self ∩ other` (exact whenever the
    /// intersection is empty or a single circular arc).
    fn intersect(self, other: Self, max: u128) -> Self {
        match (self, other) {
            (Self::Empty, _) | (_, Self::Empty) => Self::Empty,
            (Self::Full, r) | (r, Self::Full) => r,
            (Self::Arc { lo: a, hi: b }, Self::Arc { lo: c, hi: d }) => {
                let len1 = b.wrapping_sub(a) & max;
                let len2 = d.wrapping_sub(c) & max;
                let c_in_1 = (c.wrapping_sub(a) & max) <= len1;
                let d_in_1 = (d.wrapping_sub(a) & max) <= len1;
                let a_in_2 = (a.wrapping_sub(c) & max) <= len2;
                let b_in_2 = (b.wrapping_sub(c) & max) <= len2;
                if !c_in_1 && !a_in_2 {
                    Self::Empty
                } else if c_in_1 && d_in_1 && a_in_2 && b_in_2 {
                    // Two-component intersection: keep the tighter arc.
                    if len1 <= len2 { self } else { other }
                } else if c_in_1 && d_in_1 {
                    other
                } else if a_in_2 && b_in_2 {
                    self
                } else if c_in_1 && b_in_2 {
                    Self::Arc { lo: c, hi: b }
                } else if a_in_2 && d_in_1 {
                    Self::Arc { lo: a, hi: d }
                } else if len1 <= len2 {
                    self
                } else {
                    other
                }
            }
        }
    }

    /// Lifts a range on a narrow unsigned value (`0..=max_n`) across `uext`
    /// into a wider type (`0..=max_w`, `max_n < max_w`).
    fn lift_uext(self, max_n: u128, max_w: u128) -> Self {
        debug_assert!(max_n < max_w);
        match self {
            Self::Empty => Self::Empty,
            Self::Full => Self::Arc { lo: 0, hi: max_n },
            Self::Arc { lo, hi } => {
                if lo <= hi {
                    Self::Arc { lo, hi }
                } else {
                    Self::Arc { lo: 0, hi: max_n }
                }
            }
        }
    }

    /// Restricts a range known on `uext(x)` (`0..=max_w`) back down to the
    /// narrow source `x` (`0..=max_n`, `max_n < max_w`).
    fn restrict_uext(self, max_n: u128, max_w: u128) -> Self {
        debug_assert!(max_n < max_w);
        let narrow_dom = Self::Arc { lo: 0, hi: max_n };
        match self.intersect(narrow_dom, max_w) {
            Self::Empty => Self::Empty,
            Self::Arc { lo, hi } if lo <= hi && hi <= max_n => {
                if lo == 0 && hi == max_n {
                    Self::Full
                } else {
                    Self::Arc { lo, hi }
                }
            }
            _ => Self::Full,
        }
    }
}

/// If `v` is `x - lo` or `x + (-lo)` with constant `lo` of integer type `<= 64`,
/// returns `(x, lo_masked, inst)`.
fn shifted_base(f: &Function, v: Value) -> Option<(Value, u128, Inst)> {
    let i = f.value_inst(v)?;
    let ty = f.value_type(v);
    if !ty.is_int() || ty.bits() > 64 {
        return None;
    }
    let m = mask(ty, u128::MAX);
    match *f.inst(i) {
        InstData::Binary { op: BinaryOp::Isub, args: [x, c] } => {
            let (_, k) = iconst_of(f, c)?;
            Some((f.resolve(x), k & m, i))
        }
        InstData::Binary { op: BinaryOp::Iadd, args: [a, b] } => {
            if let Some((_, k)) = iconst_of(f, b) {
                Some((f.resolve(a), 0u128.wrapping_sub(k) & m, i))
            } else if let Some((_, k)) = iconst_of(f, a) {
                Some((f.resolve(b), 0u128.wrapping_sub(k) & m, i))
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Whether `wide` is obtained from `narrow` by 1..=4 `uext` instructions.
fn is_uext_of(f: &Function, mut wide: Value, narrow: Value) -> bool {
    for _ in 0..4 {
        let Some(&InstData::Unary { op: UnaryOp::Uext, arg, .. }) = f.value_inst_data(wide) else {
            return false;
        };
        wide = f.resolve(arg);
        if wide == narrow {
            return true;
        }
    }
    false
}

/// Adapts a range `kr` known on `(kv, kty)` to `(qv, qty)` if they are equal
/// or (for unsigned/equality facts) related by `uext` in either direction.
fn adapt_range_for(
    f: &Function,
    kv: Value,
    kty: Type,
    kr: RangeSet,
    uext_ok: bool,
    qv: Value,
    qty: Type,
) -> Option<RangeSet> {
    if !kty.is_int() || kty.bits() > 64 || !qty.is_int() || qty.bits() > 64 {
        return None;
    }
    if kv == qv {
        return (kty == qty).then_some(kr);
    }
    if !uext_ok {
        return None;
    }
    if kty.bits() < qty.bits() && is_uext_of(f, qv, kv) {
        return Some(kr.lift_uext(mask(kty, u128::MAX), mask(qty, u128::MAX)));
    }
    if qty.bits() < kty.bits() && is_uext_of(f, kv, qv) {
        return Some(kr.restrict_uext(mask(qty, u128::MAX), mask(kty, u128::MAX)));
    }
    None
}

/// Extracts up to two `(val, ty, RangeSet, uext_ok)` facts implied by
/// `guard == truth`: the direct operand range, plus the unshifted base range
/// when `guard` is an unsigned order compare of `(x - lo)` against a constant.
fn range_facts_from_brif(f: &Function, guard: Value, truth: bool) -> SmallVec<[(Value, Type, RangeSet, bool); 2]> {
    let mut out: SmallVec<[(Value, Type, RangeSet, bool); 2]> = SmallVec::new();
    let guard = f.resolve(guard);
    if let Some(&InstData::Icmp { cc, args: [a, b] }) = f.value_inst_data(guard) {
        let (a, b) = (f.resolve(a), f.resolve(b));
        let eff_cc = if truth { cc } else { cc.inverse() };
        let pair = if let Some((ty, k)) = iconst_of(f, b) {
            Some((a, ty, eff_cc, k))
        } else if let Some((ty, k)) = iconst_of(f, a) {
            Some((b, ty, eff_cc.swap(), k))
        } else {
            None
        };
        if let Some((v, ty, norm_cc, k)) = pair
            && ty.is_int()
            && ty.bits() <= 64
        {
            let m = mask(ty, u128::MAX);
            let uext_ok = !norm_cc.is_signed();
            out.push((v, ty, RangeSet::from_icmp(norm_cc, k, m), uext_ok));
            if let Some((base, lo, _)) = shifted_base(f, v)
                && let Some(sr) = RangeSet::from_shifted_unsigned(norm_cc, lo, k, m)
            {
                out.push((base, ty, sr, true));
            }
        }
    } else {
        let ty = f.value_type(guard);
        if ty.is_int() && ty.bits() <= 64 {
            let m = mask(ty, u128::MAX);
            let cc = if truth { IntCC::Ne } else { IntCC::Eq };
            out.push((guard, ty, RangeSet::from_icmp(cc, 0, m), true));
        }
    }
    out
}

/// Threading on dominating branch and switch facts (equalities, inequalities,
/// range bounds, shifted unsigned ranges, and repeated condition tests).
///
/// Verified in `wave28_json_range_threading.lean` (`range_thread_batch_refines`).
///
/// ```text
/// t1: (len == 2 known)  ... jump b      t1: ... jump t        (2 == 2)
/// t3: (len == 5 known)  ... jump b  =>  t3: ... jump e        (5 != 2)
/// b:  c = icmp eq len, 2 ; brif c, t, e
/// ```
/// `match s.as_str() { "as" | "fn" | "abstract" | .. }` tests the length
/// before each arm; after an arm's content compare fails, the length is
/// known, so the next length test is decided on that edge. Consecutive
/// `if c == '<' && ...` checks also thread the `c != '<'` edge directly
/// past the second test. Range-split byte classifiers (`b > 0x22` then
/// `b <= 0x1f` or `(b - lo) ule span`) thread directly past redundant checks.
/// A block `b` qualifies when it holds only an optional `icmp` (with optional
/// local shifted-range `isub`/`iadd` and constants) feeding its `brif`, has no
/// params, and its local results are not used outside `b` nor forwarded as
/// target args.
pub fn eq_thread(f: &mut Function) -> bool {
    // Report constant sinking too: it can unlock a later merge.
    let (threaded, sunk) = eq_thread_inner(f, None);
    threaded || sunk
}

fn eq_thread_inner(f: &mut Function, precomputed_use_block: Option<&[u32]>) -> (bool, bool) {
    // Moving operand-free constants leaves the use blocks of every value unchanged.
    let mut owned_use_block: Option<Vec<u32>> = None;
    let (use_block, sunk): (&[u32], bool) = if let Some(ub) = precomputed_use_block {
        (ub, false)
    } else {
        let mut ub = THREAD_SCRATCH.try_with(|s| std::mem::take(&mut s.borrow_mut().use_block)).unwrap_or_default();
        let sunk = sink_constants(f, &mut ub);
        let ub = owned_use_block.insert(ub);
        (ub.as_slice(), sunk)
    };
    let nb = f.blocks.len();
    let entry = f.entry_block();
    // Qualifying blocks: no params; only an optional `icmp` (plus optional
    // local `isub`/`iadd` for shifted unsigned range checks and constants)
    // feeding `brif cond`, nothing defined here used elsewhere.
    // Check before building DomTree: most functions have no qualifying block.
    let mut q: Vec<Option<(Value, EdgeTest, BlockCall, BlockCall)>> = Vec::new();
    for &b in &f.layout {
        if Some(b) == entry || !f.block_params(b).is_empty() {
            continue;
        }
        let ins = f.block_insts(b);
        let Some(&t) = ins.last() else { continue };
        let InstData::Brif { cond, then_dest, else_dest } = *f.inst(t) else { continue };
        if then_dest.block == else_dest.block {
            continue;
        }
        let cond = f.resolve(cond);
        let defined_here = |v: Value| f.value_inst(f.resolve(v)).is_some_and(|i| ins.contains(&i));
        let ci = f.value_inst(cond).filter(|i| ins.contains(i));
        let mut sub_i: Option<Inst> = None;
        let test = if let Some(i) = f.value_inst(cond)
            && let InstData::Icmp { cc, args: [a, c] } = *f.inst(i)
        {
            let (a, c) = (f.resolve(a), f.resolve(c));
            let cmp_ty = f.value_type(a);
            if !cmp_ty.is_int() || cmp_ty.bits() > 64 {
                continue;
            }
            let base_test = EdgeTest::compare(f, cc, a, c);
            match base_test {
                EdgeTest::Constant(norm_cc, x, k) if defined_here(x) => {
                    // Allow a local shifted unsigned range check `(base - lo) ule/ult/ugt/uge k`.
                    let Some((base, lo, si)) = shifted_base(f, x) else { continue };
                    if !ins.contains(&si) || defined_here(base) {
                        continue;
                    }
                    let Some(r) = RangeSet::from_shifted_unsigned(norm_cc, lo, k, mask(cmp_ty, u128::MAX)) else {
                        continue;
                    };
                    sub_i = Some(si);
                    EdgeTest::Range(base, cmp_ty, r)
                }
                EdgeTest::Constant(norm_cc, x, k) => {
                    if let Some((base, lo, _)) = shifted_base(f, x)
                        && !defined_here(base)
                        && let Some(r) = RangeSet::from_shifted_unsigned(norm_cc, lo, k, mask(cmp_ty, u128::MAX))
                    {
                        EdgeTest::Range(base, cmp_ty, r)
                    } else {
                        EdgeTest::Constant(norm_cc, x, k)
                    }
                }
                EdgeTest::Pair(_, x, y) if defined_here(x) || defined_here(y) => continue,
                other => other,
            }
        } else if ci.is_some() {
            continue;
        } else {
            EdgeTest::Constant(IntCC::Ne, cond, 0)
        };
        if !ins
            .iter()
            .all(|&i| i == t || Some(i) == ci || Some(i) == sub_i || matches!(f.inst(i), InstData::Iconst { .. }))
        {
            continue;
        }
        // Definitions in this block must be local to the test. In particular,
        // bypassing the block cannot forward its own results as edge arguments.
        if f.list(then_dest.args).iter().chain(f.list(else_dest.args)).any(|&v| defined_here(v)) {
            continue;
        }
        if ins.iter().any(|&i| f.inst_results(i).any(|v| {
            let u = use_block[v.index()];
            u != UNUSED_BLOCK && u != b.0
        })) {
            continue;
        }
        if q.is_empty() {
            q.resize(nb, None);
        }
        q[b.index()] = Some((cond, test, then_dest, else_dest));
    }
    if let Some(ub) = owned_use_block
        && ub.capacity() <= 1 << 16
    {
        let _ = THREAD_SCRATCH.try_with(|s| s.borrow_mut().use_block = ub);
    }
    if q.is_empty() {
        return (false, sunk);
    }
    let ana = crate::util::analyses_dom(f);
    let (cfg, dt) = (&ana.cfg, ana.dt());
    #[derive(Clone, Copy)]
    enum DomFact {
        Brif(Value, bool),
        EqConst(Value, Type, u128),
    }
    // Branch or switch fact established on entry to each single-pred block.
    let mut fact: Vec<Option<DomFact>> = vec![None; nb];
    for &b in &f.layout {
        let [p] = cfg.preds(b) else { continue };
        if *p == b {
            continue;
        }
        let Some(t) = f.terminator(*p) else { continue };
        match *f.inst(t) {
            InstData::Brif { cond, then_dest, else_dest } if then_dest.block != else_dest.block => {
                fact[b.index()] = Some(DomFact::Brif(f.resolve(cond), then_dest.block == b));
            }
            InstData::Switch { arg, table } => {
                let sw = &f.switches[table.index()];
                let arg = f.resolve(arg);
                let ty = f.value_type(arg);
                if ty.is_int() && ty.bits() <= 64 && sw.default.block != b {
                    let mut hits = sw.cases.iter().filter(|(_, bc)| bc.block == b);
                    if let Some(&(k, _)) = hits.next()
                        && hits.next().is_none()
                        && k <= ty.mask()
                    {
                        fact[b.index()] = Some(DomFact::EqConst(arg, ty, k as u128));
                    }
                }
            }
            _ => {}
        }
    }
    let eval_edge_fact = |pt: Inst, e: usize, cond: Value, test: EdgeTest| -> Option<bool> {
        match *f.inst(pt) {
            InstData::Brif { cond: guard, .. } => {
                let truth = e == 0;
                let guard = f.resolve(guard);
                if guard == cond {
                    return Some(truth);
                }
                test.under(f, guard, truth)
            }
            InstData::Switch { arg, table } => {
                let sw = &f.switches[table.index()];
                let &(k, _) = sw.cases.get(e)?;
                let arg = f.resolve(arg);
                let ty = f.value_type(arg);
                if !ty.is_int() || ty.bits() > 64 || k > ty.mask() {
                    return None;
                }
                test.under_eq_const(f, arg, k as u128)
            }
            _ => None,
        }
    };
    let eval_combined = |p: Block, pt: Inst, e: usize, cond: Value, test: EdgeTest| -> Option<bool> {
        if let Some(r) = eval_edge_fact(pt, e, cond, test) {
            return Some(r);
        }
        let qrange = test.as_range(f);
        let mut acc = RangeSet::Full;
        if let Some((qv, qty, qr)) = qrange {
            let qmax = mask(qty, u128::MAX);
            match *f.inst(pt) {
                InstData::Brif { cond: guard, .. } => {
                    for (kv, kty, kr, uok) in range_facts_from_brif(f, guard, e == 0) {
                        if let Some(ar) = adapt_range_for(f, kv, kty, kr, uok, qv, qty) {
                            acc = acc.intersect(ar, qmax);
                        }
                    }
                }
                InstData::Switch { arg, table } => {
                    let sw = &f.switches[table.index()];
                    let arg = f.resolve(arg);
                    let ty = f.value_type(arg);
                    if let Some(&(k, _)) = sw.cases.get(e)
                        && ty.is_int()
                        && ty.bits() <= 64
                        && k <= ty.mask()
                        && let Some(ar) = adapt_range_for(
                            f,
                            arg,
                            ty,
                            RangeSet::from_icmp(IntCC::Eq, k as u128, mask(ty, u128::MAX)),
                            true,
                            qv,
                            qty,
                        )
                    {
                        acc = acc.intersect(ar, qmax);
                    }
                }
                _ => {}
            }
            if let Some(res) = RangeSet::decide(acc, qr, qmax) {
                return Some(res);
            }
        }
        let mut d = Some(p);
        let mut n = 0;
        while let Some(cur) = d {
            if let Some(df) = fact[cur.index()] {
                let r = match df {
                    DomFact::Brif(guard, truth) => {
                        if guard == cond { Some(truth) } else { test.under(f, guard, truth) }
                    }
                    DomFact::EqConst(v, _, k) => test.under_eq_const(f, v, k),
                };
                if r.is_some() {
                    return r;
                }
                if let Some((qv, qty, qr)) = qrange {
                    let qmax = mask(qty, u128::MAX);
                    match df {
                        DomFact::Brif(guard, truth) => {
                            for (kv, kty, kr, uok) in range_facts_from_brif(f, guard, truth) {
                                if let Some(ar) = adapt_range_for(f, kv, kty, kr, uok, qv, qty) {
                                    acc = acc.intersect(ar, qmax);
                                }
                            }
                        }
                        DomFact::EqConst(v, ty, k) => {
                            if let Some(ar) = adapt_range_for(
                                f,
                                v,
                                ty,
                                RangeSet::from_icmp(IntCC::Eq, k, mask(ty, u128::MAX)),
                                true,
                                qv,
                                qty,
                            ) {
                                acc = acc.intersect(ar, qmax);
                            }
                        }
                    }
                    if acc == RangeSet::Empty {
                        return None;
                    }
                    if let Some(res) = RangeSet::decide(acc, qr, qmax) {
                        return Some(res);
                    }
                }
            }
            n += 1;
            if n > 64 {
                return None;
            }
            d = dt.idom(cur);
        }
        None
    };
    let mut edits: Vec<(Inst, usize, BlockCall)> = Vec::new();
    for &b in &f.layout {
        if q[b.index()].is_none() || !dt.is_reachable(b) {
            continue;
        }
        let mut seen_preds: SmallVec<[Block; 4]> = SmallVec::new();
        for &p in cfg.preds(b) {
            if p == b || !dt.is_reachable(p) || seen_preds.contains(&p) {
                continue;
            }
            seen_preds.push(p);
            let Some(pt) = f.terminator(p) else { continue };
            for e in 0..num_edges(f, pt) {
                if e == 1 && matches!(f.inst(pt), InstData::Invoke { .. }) {
                    continue;
                }
                let bc = edge(f, pt, e);
                if bc.block != b || !bc.args.is_empty() {
                    continue;
                }
                let (cond0, test0, t0, e0) = q[b.index()].unwrap();
                let Some(mut outcome) = eval_combined(p, pt, e, cond0, test0) else {
                    continue;
                };
                let mut dest = if outcome { t0 } else { e0 };
                let mut visited: SmallVec<[Block; 8]> = SmallVec::new();
                visited.push(b);
                let mut steps = 1;
                while dest.args.is_empty() && !visited.contains(&dest.block) && steps < 64 {
                    let Some((cond_n, test_n, tn, en)) = q[dest.block.index()] else { break };
                    let Some(next_out) = eval_combined(p, pt, e, cond_n, test_n) else {
                        break;
                    };
                    visited.push(dest.block);
                    outcome = next_out;
                    dest = if outcome { tn } else { en };
                    steps += 1;
                }
                edits.push((pt, e, dest));
            }
        }
    }
    if edits.is_empty() {
        return (false, sunk);
    }
    for (pt, e, dest) in edits {
        let vals: SmallVec<[Value; 4]> = f.list(dest.args).iter().copied().collect();
        let bc = f.block_call(dest.block, &vals);
        *edge_mut(f, pt, e) = bc;
    }
    remove_unreachable_blocks(f);
    (true, sunk)
}

/// A block that holds nothing but `brif p` on one of its own params is
/// merged into predecessors that jump to it: they branch on their incoming
/// value directly (`cset` + jump + `tst` + `b.ne` becomes compare + branch).
/// Values the targets receive are B's params (mapped to the incoming args)
/// or values that dominate B, hence also each predecessor.
pub fn branch_tail_dup(f: &mut Function) -> bool {
    let entry = f.entry_block();
    let mut changed = false;
    let mut cands: SmallVec<[Block; 8]> = SmallVec::new();
    for &b in &f.layout {
        if Some(b) == entry {
            continue;
        }
        let insts = f.block_insts(b);
        if let [t] = insts
            && let InstData::Brif { cond, then_dest, else_dest } = *f.inst(*t)
            && f.block_params(b).contains(&cond)
            && then_dest.block != b
            && else_dest.block != b
        {
            cands.push(b);
        }
    }
    if cands.is_empty() {
        return false;
    }
    // B's params must not be used outside B's own branch.
    let mut owner: rustc_hash::FxHashMap<Value, Block> = rustc_hash::FxHashMap::default();
    for &b in &cands {
        for &p in f.block_params(b) {
            owner.insert(p, b);
        }
    }
    let mut bad = BitSet::new(f.blocks.len());
    for &blk in &f.layout {
        for &i in f.block_insts(blk) {
            f.for_each_arg(i, |v| {
                if let Some(&o) = owner.get(&f.resolve(v))
                    && o != blk
                {
                    bad.insert(o.index());
                }
            });
        }
    }
    let mut is_cand = BitSet::new(f.blocks.len());
    for &b in &cands {
        if !bad.contains(b.index()) {
            is_cand.insert(b.index());
        }
    }
    let layout = f.layout.clone();
    for p in layout {
        let Some(term) = f.terminator(p) else { continue };
        let InstData::Jump { dest } = *f.inst(term) else { continue };
        let b = dest.block;
        if b == p || !is_cand.contains(b.index()) {
            continue;
        }
        let InstData::Brif { cond, then_dest, else_dest } = *f.inst(f.terminator(b).unwrap()) else { continue };
        let params: SmallVec<[Value; 4]> = f.block_params(b).iter().copied().collect();
        let incoming: SmallVec<[Value; 4]> = f.list(dest.args).iter().copied().collect();
        let map = |v: Value| params.iter().position(|&q| q == v).map_or(v, |k| incoming[k]);
        let c = map(cond);
        let ta: SmallVec<[Value; 4]> = f.list(then_dest.args).iter().map(|&v| map(v)).collect();
        let ea: SmallVec<[Value; 4]> = f.list(else_dest.args).iter().map(|&v| map(v)).collect();
        let t = f.block_call(then_dest.block, &ta);
        let e = f.block_call(else_dest.block, &ea);
        *f.inst_mut(term) = InstData::Brif { cond: c, then_dest: t, else_dest: e };
        changed = true;
    }
    if changed {
        remove_unreachable_blocks(f);
    }
    changed
}

const MAX_ROUNDS: usize = 32;
const MAX_BODY: usize = 4;

pub fn jump_thread(f: &mut Function) -> bool {
    // Candidates need params and a conditional terminator.
    let entry = f.entry_block();
    let any = f.layout.iter().any(|&b| {
        Some(b) != entry
            && !f.blocks[b.index()].params.is_empty()
            && f.block_insts(b).len() <= MAX_BODY + 1
            && f.terminator(b).is_some_and(|t| matches!(f.inst(t), InstData::Brif { .. } | InstData::Switch { .. }))
    });
    if !any {
        return false;
    }
    let mut changed = false;
    let mut skip = BitSet::new(f.blocks.len());
    let mut analyses: Option<std::rc::Rc<crate::util::Analyses>> = None;
    let mut incoming = THREAD_SCRATCH.try_with(|s| std::mem::take(&mut s.borrow_mut().incoming)).unwrap_or_default();
    let mut incoming_valid = false;
    for _ in 0..MAX_ROUNDS {
        match thread_one(f, &mut skip, &mut analyses, &mut incoming, &mut incoming_valid) {
            Some(true) => changed = true,
            Some(false) => continue,
            None => break,
        }
    }
    if incoming.capacity() <= 1 << 16 {
        let _ = THREAD_SCRATCH.try_with(|s| s.borrow_mut().incoming = incoming);
    }
    if changed {
        remove_unreachable_blocks(f);
    }
    changed
}

/// Evaluates `v` at the end of `b` given the incoming `args` for its params.
fn eval(f: &Function, b: Block, body: &[Inst], v: Value, args: &[Value], depth: u32) -> Option<(Type, u128)> {
    let v = f.resolve(v);
    if depth > 8 {
        return None;
    }
    match f.values[v.index()].def {
        ValueDef::Param(pb, i) if pb == b => const_of(f, f.resolve(*args.get(i as usize)?)),
        ValueDef::Result(inst, 0) if body.contains(&inst) => {
            let ty = f.value_type(v);
            match *f.inst(inst) {
                InstData::Iconst { .. } | InstData::Fconst { .. } => const_of(f, v),
                InstData::Unary { op, ty, arg } => {
                    let (at, x) = eval(f, b, body, arg, args, depth + 1)?;
                    Some((ty, fold::unary(op, at, ty, x)?))
                }
                InstData::Binary { op, args: [x, y] } => {
                    let (_, a) = eval(f, b, body, x, args, depth + 1)?;
                    let (_, c) = eval(f, b, body, y, args, depth + 1)?;
                    Some((ty, fold::binary(op, ty, a, c)?))
                }
                InstData::Icmp { cc, args: [x, y] } => {
                    match (eval(f, b, body, x, args, depth + 1), eval(f, b, body, y, args, depth + 1)) {
                        (Some((t, a)), Some((_, c))) => Some((Type::I8, fold::icmp(cc, t, a, c) as u128)),
                        (None, Some((t, c))) => Some((Type::I8, icmp_by_bits(f, b, body, args, x, cc, (t, c))? as u128)),
                        (Some((t, c)), None) => Some((Type::I8, icmp_by_bits(f, b, body, args, y, cc.swap(), (t, c))? as u128)),
                        _ => None,
                    }
                }
                InstData::Select { cond, args: [x, y] } => {
                    let (_, c) = eval(f, b, body, cond, args, depth + 1)?;
                    eval(f, b, body, if c != 0 { x } else { y }, args, depth + 1)
                }
                _ => None,
            }
        }
        ValueDef::Result(..) => const_of(f, v),
        _ => None,
    }
}

/// Bits of `v` with a known value, as `(known mask, value)`: constants and
/// `band`/`bor`/shifts/extensions of them. With `sub = (b, body, args)`,
/// `v` is evaluated at the end of `b` entered with `args` for its params
/// (which are substituted in `body` instructions only: an incoming
/// argument may be computed from the params of an earlier iteration).
fn known_bits(f: &Function, v: Value, sub: Option<(Block, &[Inst], &[Value])>, depth: u32) -> (u128, u128) {
    let v = f.resolve(v);
    let ty = f.value_type(v);
    if !ty.is_int() || depth > 6 {
        return (0, 0);
    }
    let all = mask(ty, u128::MAX);
    let (inst, sub) = match f.values[v.index()].def {
        ValueDef::Param(pb, i) => {
            return match sub {
                Some((b, _, args)) if pb == b => args.get(i as usize).map_or((0, 0), |&a| known_bits(f, a, None, depth + 1)),
                _ => (0, 0),
            };
        }
        ValueDef::Result(inst, 0) => (inst, sub.filter(|(_, body, _)| body.contains(&inst))),
        _ => return (0, 0),
    };
    let shift_of = |y: Value| iconst_of(f, y).map(|(_, k)| k).filter(|&k| k < ty.bits() as u128).map(|k| k as u32);
    match *f.inst(inst) {
        InstData::Iconst { .. } => const_of(f, v).map_or((0, 0), |(_, c)| (all, c & all)),
        InstData::Unary { op: UnaryOp::Trunc, arg, .. } => {
            let (k, x) = known_bits(f, arg, sub, depth + 1);
            (k & all, x & all)
        }
        InstData::Unary { op: UnaryOp::Uext, arg, .. } => {
            let (k, x) = known_bits(f, arg, sub, depth + 1);
            let am = mask(f.value_type(f.resolve(arg)), u128::MAX);
            ((k & am) | (all & !am), x & am)
        }
        InstData::Binary { op: op @ (BinaryOp::Band | BinaryOp::Bor), args: [x, y] } => {
            let (ka, va) = known_bits(f, x, sub, depth + 1);
            let (kb, vb) = known_bits(f, y, sub, depth + 1);
            let (ones_a, zeros_a, ones_b, zeros_b) = (ka & va, ka & !va, kb & vb, kb & !vb);
            let (ones, zeros) =
                if op == BinaryOp::Bor { (ones_a | ones_b, zeros_a & zeros_b) } else { (ones_a & ones_b, zeros_a | zeros_b) };
            ((ones | zeros) & all, ones & all)
        }
        InstData::Binary { op: BinaryOp::Ishl, args: [x, y] } => match shift_of(y) {
            Some(c) => {
                let (k, x) = known_bits(f, x, sub, depth + 1);
                (((k << c) | ((1u128 << c) - 1)) & all, (x << c) & all)
            }
            None => (0, 0),
        },
        InstData::Binary { op: BinaryOp::Ushr, args: [x, y] } => match shift_of(y) {
            Some(c) => {
                let (k, x) = known_bits(f, x, sub, depth + 1);
                (((k & all) >> c) | (all & !(all >> c)), (x & all) >> c)
            }
            None => (0, 0),
        },
        InstData::Icmp { .. } | InstData::Fcmp { .. } => (all & !1, 0),
        _ => (0, 0),
    }
}

/// `icmp cc x, k` decided by the known bits of `x` at the end of `b`
/// entered with `args` (`None` tags written into the low half of a word
/// that keeps its other bits), else by its unsigned range.
fn icmp_by_bits(f: &Function, b: Block, body: &[Inst], args: &[Value], x: Value, cc: IntCC, (ty, k): (Type, u128)) -> Option<bool> {
    if ty.is_int() {
        let (known, val) = known_bits(f, x, Some((b, body, args)), 0);
        let all = mask(ty, u128::MAX);
        if known == all {
            return Some(fold::icmp(cc, ty, val, k));
        }
        if (val ^ k) & known != 0 && matches!(cc, IntCC::Eq | IntCC::Ne) {
            return Some(cc == IntCC::Ne);
        }
    }
    icmp_by_range(f, b, args, x, cc, k, ty)
}

/// `icmp cc x, k` when the unsigned range of `x` (a param of `b`, taken from
/// its incoming argument, or any other value) decides it.
fn icmp_by_range(f: &Function, b: Block, args: &[Value], x: Value, cc: IntCC, k: u128, ty: Type) -> Option<bool> {
    let x = f.resolve(x);
    let src = match f.values[x.index()].def {
        ValueDef::Param(pb, i) if pb == b => f.resolve(*args.get(i as usize)?),
        ValueDef::Param(..) => return None,
        _ => x,
    };
    if !ty.is_int() || f.value_type(src) != ty {
        return None;
    }
    let m = crate::instcombine::umax_upto(f, src, 0, 8);
    match cc {
        IntCC::Eq if k > m => Some(false),
        IntCC::Ne if k > m => Some(true),
        IntCC::Ult if m < k => Some(true),
        IntCC::Ule if m <= k => Some(true),
        IntCC::Ugt if m <= k => Some(false),
        IntCC::Uge if m < k => Some(false),
        _ => None,
    }
}

/// Moves the `iconst`s of `b` that other blocks use to the end of the
/// entry block, before its invoking call so cleanup code can use them too.
/// Threading a block gives its successor a copy of the
/// constants used below it (the `1` of every later `iadd`); the successor,
/// a `switch` on a param that is a constant on every edge (serde's field
/// index, then the match on it), could then not be threaded itself.
fn lift_constants(f: &mut Function, b: Block, entry: Block) -> bool {
    let consts: SmallVec<[Inst; 4]> =
        f.block_insts(b).iter().copied().filter(|&i| matches!(f.inst(i), InstData::Iconst { .. })).collect();
    if consts.is_empty() {
        return false;
    }
    let mut used: SmallVec<[Inst; 4]> = SmallVec::new();
    for &ub in &f.layout {
        if ub == b {
            continue;
        }
        for &i in f.block_insts(ub) {
            f.for_each_arg(i, |v| {
                if let ValueDef::Result(d, _) = f.values[f.resolve(v).index()].def
                    && consts.contains(&d)
                    && !used.contains(&d)
                {
                    used.push(d);
                }
            });
        }
    }
    if used.is_empty() {
        return false;
    }
    f.blocks[b.index()].insts.retain(|i| !used.contains(i));
    // Before the invoking call of an entry that ends in an `invoke`: what
    // follows that call only runs on the normal edge, and the constants
    // may be used on the unwind path.
    let at = f.end_insert_pos(entry);
    for (k, i) in used.into_iter().enumerate() {
        f.blocks[entry.index()].insts.insert(at + k, i);
    }
    true
}

fn uext_source(f: &Function, mut v: Value) -> Value {
    for _ in 0..4 {
        let Some(&InstData::Unary { op: UnaryOp::Uext, arg, .. }) = f.value_inst_data(v) else { break };
        v = f.resolve(arg);
    }
    v
}

#[derive(Clone, Copy)]
enum EdgeTest {
    Pair(IntCC, Value, Value),
    Constant(IntCC, Value, u128),
    Range(Value, Type, RangeSet),
}

impl EdgeTest {
    fn compare(f: &Function, cc: IntCC, a: Value, b: Value) -> Self {
        if let Some((_, k)) = iconst_of(f, b) {
            Self::Constant(cc, a, k)
        } else if let Some((_, k)) = iconst_of(f, a) {
            Self::Constant(cc.swap(), b, k)
        } else {
            Self::Pair(cc, a, b)
        }
    }

    fn as_range(self, f: &Function) -> Option<(Value, Type, RangeSet)> {
        match self {
            Self::Range(v, ty, r) => Some((v, ty, r)),
            Self::Constant(cc, v, k) => {
                let ty = f.value_type(v);
                (ty.is_int() && ty.bits() <= 64)
                    .then(|| (v, ty, RangeSet::from_icmp(cc, k, mask(ty, u128::MAX))))
            }
            Self::Pair(..) => None,
        }
    }

    fn under_eq_const(self, f: &Function, x: Value, k: u128) -> Option<bool> {
        if let Some((qv, qty, qr)) = self.as_range(f) {
            let xty = f.value_type(x);
            if xty.is_int() && xty.bits() <= 64 {
                let kr = RangeSet::from_icmp(IntCC::Eq, k, mask(xty, u128::MAX));
                if let Some(ar) = adapt_range_for(f, x, xty, kr, true, qv, qty)
                    && let Some(res) = RangeSet::decide(ar, qr, mask(qty, u128::MAX))
                {
                    return Some(res);
                }
            }
        }
        let EdgeTest::Constant(q, v, bound) = self else { return None };
        if v == x {
            return crate::cse::compare_under_constant(f.value_type(v), (IntCC::Eq, k), (q, bound));
        }
        let vs = uext_source(f, v);
        if vs != v && vs == x {
            return crate::cse::compare_under_constant(f.value_type(v), (IntCC::Eq, k), (q, bound));
        }
        None
    }

    fn under(self, f: &Function, guard: Value, truth: bool) -> Option<bool> {
        use EdgeTest::{Constant, Pair, Range};
        use crate::cse::{compare_under_constant, compare_under_relation};
        if let Some((qv, qty, qr)) = self.as_range(f) {
            let qmax = mask(qty, u128::MAX);
            for (kv, kty, kr, uok) in range_facts_from_brif(f, guard, truth) {
                if let Some(ar) = adapt_range_for(f, kv, kty, kr, uok, qv, qty)
                    && let Some(res) = RangeSet::decide(ar, qr, qmax)
                {
                    return Some(res);
                }
            }
        }
        if let Constant(q, v, bound) = self
            && v == guard
        {
            let known = if matches!(f.value_inst_data(guard), Some(InstData::Icmp { .. } | InstData::Fcmp { .. })) {
                (IntCC::Eq, u128::from(truth))
            } else {
                (if truth { IntCC::Ne } else { IntCC::Eq }, 0)
            };
            return compare_under_constant(f.value_type(v), known, (q, bound));
        }
        let Some(&InstData::Icmp { cc, args: [x, y] }) = f.value_inst_data(guard) else {
            return None;
        };
        let (x, y) = (f.resolve(x), f.resolve(y));
        let cc = if truth { cc } else { cc.inverse() };
        match self {
            Pair(q, a, b) if (a, b) == (x, y) => compare_under_relation(cc, q),
            Pair(q, a, b) if (a, b) == (y, x) => compare_under_relation(cc.swap(), q),
            Constant(q, v, bound) => {
                if v == x || v == y {
                    let (op, other) = if v == x { (cc, y) } else { (cc.swap(), x) };
                    let known = if let Some((_, k)) = iconst_of(f, other) {
                        (op, k)
                    } else if op == IntCC::Ugt {
                        // The strict upper endpoint is nonzero in unsigned order.
                        (IntCC::Ne, 0)
                    } else {
                        return None;
                    };
                    return compare_under_constant(f.value_type(v), known, (q, bound));
                }
                // Unsigned/equality facts on a narrow value carry across zero-extension.
                let vs = uext_source(f, v);
                if vs != v && (vs == x || vs == y) {
                    let (op, other) = if vs == x { (cc, y) } else { (cc.swap(), x) };
                    if !op.is_signed()
                        && let Some((_, k)) = iconst_of(f, other)
                    {
                        return compare_under_constant(f.value_type(v), (op, k), (q, bound));
                    }
                }
                None
            }
            Pair(..) | Range(..) => None,
        }
    }
}

/// Decode a branch testing a masked word for zero/nonzero. The boolean records
/// whether the branch's true outcome means at least one selected bit is set.
fn mask_test(f: &Function, cond: Value) -> Option<(Value, u128, bool)> {
    let mut cond = f.resolve(cond);
    let mut nonzero = true;
    if let Some(&InstData::Icmp { cc: cc @ (IntCC::Eq | IntCC::Ne), args: [a, b] }) = f.value_inst_data(cond) {
        cond = if iconst_of(f, a).is_some_and(|(_, k)| k == 0) {
            f.resolve(b)
        } else if iconst_of(f, b).is_some_and(|(_, k)| k == 0) {
            f.resolve(a)
        } else {
            return None;
        };
        nonzero = cc == IntCC::Ne;
    }
    let &InstData::Binary { op: BinaryOp::Band, args: [a, b] } = f.value_inst_data(cond)? else { return None };
    let (x, k) = if let Some((_, k)) = iconst_of(f, b) { (f.resolve(a), k) }
        else { (f.resolve(b), iconst_of(f, a)?.1) };
    f.value_type(x).is_int().then_some((x, k, nonzero))
}

/// Combine two adjacent, mixed-polarity masked tests of the same word
/// when the profile shows both tests have genuinely uncertain outcomes.
pub fn hot_mask_pairs(f: &mut Function, cx: &PassCtx) -> bool {
    if cx.level != crate::OptLevel::O3 || !cx.decls.x86_64
        || f.opt_size.level() != 0 || !crate::pgo::has_hot_pgo(f)
        || f.layout.len() < 4
    {
        return false;
    }
    let Some(head) = f.entry_block() else { return false };
    if f.blocks[head.index()].cold {
        return false;
    }
    let Some(term) = f.terminator(head) else { return false };
    let InstData::Brif { cond, then_dest, else_dest } = *f.inst(term) else { return false };
    let Some((x, m1, nz1)) = mask_test(f, cond) else { return false };
    // A load feeding AND then CMP adds a dependent instruction to the
    // branch's critical path. With a strongly biased input this can lose
    // to the two original tests, even if training predicted both branches
    // poorly. Limit fusion to register-fed predicates in the entry block:
    // the first four ordinary integer args are register-passed on both
    // SysV and Win64. Check the cheap shape before building CFG/use data.
    let ValueDef::Param(source, index) = f.value_def(x) else { return false };
    let index = usize::from(index);
    if source != head || index >= 4
        || !f.sig.params.get(..=index).is_some_and(|params| params.iter().all(|p| {
            p.purpose == ArgPurpose::Normal && matches!(p.ty, Type::I8 | Type::I16 | Type::I32 | Type::I64)
        }))
        || f.block_insts(head).iter().any(|&i| i != term && !matches!(f.inst(i),
            InstData::Iconst { .. } | InstData::Binary { op: BinaryOp::Band, .. } | InstData::Icmp { .. }))
    {
        return false;
    }
    let count = |b: Block| {
        f.pgo_block_counts.get(b.index()).copied().filter(|&n| n != crate::pgo::PGO_COUNT_UNKNOWN)
    };
    let Some(n) = count(head).filter(|&n| n > 0) else { return false };
    // The word must die at its two tests, avoiding a destructive mask's
    // extra register copy when the original value stays live.
    if use_counts(f)[x.index()] != 2 {
        return false;
    }
    let ana = analyses(f);
    let cfg = &ana.cfg;
    let mut plan = None;
    for (mid, miss, truth1) in [(then_dest, else_dest, true), (else_dest, then_dest, false)] {
        let b = mid.block;
        if b == head || miss.block == head || b == miss.block
            || !mid.args.is_empty() || !f.block_params(b).is_empty()
            || cfg.preds(b) != [head] || f.blocks[b.index()].cold
        {
            continue;
        }
        let Some(k) = count(b) else { continue };
        // Two predictable TEST/Jcc pairs can macro-fuse. The
        // longer AND/CMP dependency only pays for itself when
        // eliminating an uncertain branch. Require balanced outcomes
        // on both tests, based on single-predecessor destinations.
        let uncertain = |taken: u64, total: u64| total > 0
            && u128::from(taken) * 4 >= u128::from(total)
            && u128::from(taken) * 4 <= u128::from(total) * 3;
        if !uncertain(k, n) {
            continue;
        }
        let Some(t2) = f.terminator(b) else { continue };
        let InstData::Brif { cond: c2, then_dest: a2, else_dest: b2 } = *f.inst(t2) else { continue };
        let Some((y, m2, nz2)) = mask_test(f, c2) else { continue };
        if x != y || m1 == 0 || m2 == 0 || m1 & m2 != 0
            || (m1 | m2) > i32::MAX as u128
        {
            continue;
        }
        let same_miss = |edge: BlockCall| edge.block == miss.block
            && f.list(edge.args) == f.list(miss.args);
        let (hit, truth2) = if same_miss(b2) { (a2, true) }
            else if same_miss(a2) { (b2, false) }
            else { continue };
        if hit.block == head || hit.block == b || hit.block == miss.block {
            continue;
        }
        if cfg.preds(hit.block) != [b] || !count(hit.block).is_some_and(|h| uncertain(h, k)) {
            continue;
        }
        let want1 = nz1 == truth1;
        let want2 = nz2 == truth2;
        if want1 == want2 || (want1 && !m1.is_power_of_two()) || (want2 && !m2.is_power_of_two()) {
            continue;
        }
        // Nothing except the comparisons (and their constants) may
        // execute in the skipped block. Reject all local live-outs.
        let local = f.block_insts(b);
        if local.iter().any(|&i| i != t2 && !matches!(f.inst(i),
            InstData::Iconst { .. } | InstData::Binary { op: BinaryOp::Band, .. } | InstData::Icmp { .. }))
        {
            continue;
        }
        let is_local = |v: Value| f.value_inst(f.resolve(v)).is_some_and(|i| local.contains(&i));
        if f.list(hit.args).iter().chain(f.list(miss.args)).any(|&v| is_local(v)) {
            continue;
        }
        let mut external_nonconst = false;
        for &other in &f.layout {
            if other == b { continue; }
            for &i in f.block_insts(other) {
                f.for_each_arg(i, |v| {
                    if let Some(def) = f.value_inst(f.resolve(v))
                        && local.contains(&def) && !matches!(f.inst(def), InstData::Iconst { .. })
                    {
                        external_nonconst = true;
                    }
                });
            }
        }
        if external_nonconst { continue; }
        let expected = if want1 { m1 } else { m2 };
        plan = Some((b, m1 | m2, expected, hit, miss));
        break;
    }
    let Some((mid, mask, expected, hit, miss)) = plan else { return false };
    lift_constants(f, mid, head);
    let ty = f.value_type(x);
    let (ki, kv) = make_const(f, ty, mask).unwrap();
    let (ai, av) = make1(f, InstData::Binary { op: BinaryOp::Band, args: [x, kv] }, ty);
    let (ei, ev) = make_const(f, ty, expected).unwrap();
    let (ci, cv) = make1(f, InstData::Icmp { cc: IntCC::Eq, args: [av, ev] }, Type::I8);
    let pos = f.blocks[head.index()].insts.len() - 1;
    f.blocks[head.index()].insts.splice(pos..pos, [ki, ai, ei, ci]);
    f.insts[term.index()] = InstData::Brif { cond: cv, then_dest: hit, else_dest: miss };
    pipe_fast_mark_cfg_dirty();
    remove_unreachable_blocks(f);
    if !f.emit_order.is_empty() {
        let mut live = BitSet::new(f.blocks.len());
        for &block in &f.layout {
            live.insert(block.index());
        }
        // Placement already decided the relative order of the original
        // hot and cold paths. Removing the intermediate test must not
        // flip the original fallthrough or invalidate the block order.
        f.emit_order.retain(|b| live.contains(b.index()));
    }
    crate::dce::dce(f);
    true
}

/// The values through which another terminator can decide a test of `cond`:
/// all that [`EdgeTest::under`], [`EdgeTest::under_eq_const`] and
/// [`mask_test`] compare with the values of that terminator.
fn tested_values(f: &Function, cond: Value) -> SmallVec<[Value; 4]> {
    let cond = f.resolve(cond);
    let mut out = SmallVec::new();
    out.push(cond);
    let test = match f.value_inst_data(cond) {
        Some(&InstData::Icmp { cc, args: [x, y] }) => EdgeTest::compare(f, cc, f.resolve(x), f.resolve(y)),
        _ => EdgeTest::Constant(IntCC::Ne, cond, 0),
    };
    match test {
        // Both operands have to match, in either order.
        EdgeTest::Pair(_, a, _) => out.push(a),
        EdgeTest::Constant(_, v, _) => for_each_range_value(f, v, &mut |x| out.push(x)),
        EdgeTest::Range(v, ..) => for_each_range_value(f, v, &mut |x| out.push(x)),
    }
    out.extend(mask_test(f, cond).map(|(x, ..)| x));
    out
}

/// `v` and the values it zero-extends: a range of one of them is a range of
/// the others ([`adapt_range_for`]).
fn for_each_range_value(f: &Function, mut v: Value, visit: &mut impl FnMut(Value)) {
    visit(v);
    for _ in 0..4 {
        let Some(&InstData::Unary { op: UnaryOp::Uext, arg, .. }) = f.value_inst_data(v) else { break };
        v = f.resolve(arg);
        visit(v);
    }
}

/// Drops the queries no other block's terminator can decide: none of them
/// reads a value the test depends on. Most functions keep no query, and
/// need no dominator tree.
fn keep_guarded<T>(f: &Function, queries: &mut Vec<T>, test: impl Fn(&T) -> (Block, Value)) {
    const MANY: u32 = u32::MAX;
    // The one block (plus one) whose terminator reads each value.
    let mut guards = vec![0u32; f.values.len()];
    for &b in &f.layout {
        let Some(t) = f.terminator(b) else { continue };
        let mut guard = |v: Value| {
            let g = &mut guards[f.resolve(v).index()];
            let id = b.index() as u32 + 1;
            *g = if *g == 0 || *g == id { id } else { MANY };
        };
        match *f.inst(t) {
            InstData::Brif { cond, .. } => {
                guard(cond);
                if let Some(&InstData::Icmp { args, .. }) = f.value_inst_data(f.resolve(cond)) {
                    for v in args.map(|v| f.resolve(v)) {
                        for_each_range_value(f, v, &mut guard);
                        // A range of `x - k` is one of `x` (`range_facts_from_brif`).
                        if let Some((base, ..)) = shifted_base(f, v) {
                            for_each_range_value(f, base, &mut guard);
                        }
                    }
                }
                if let Some((x, ..)) = mask_test(f, cond) {
                    guard(x);
                }
            }
            InstData::Switch { arg, .. } => guard(arg),
            _ => {}
        }
    }
    // An edge into a dominator of a block never leaves that block.
    queries.retain(|q| {
        let (b, cond) = test(q);
        tested_values(f, cond).iter().any(|v| ![0, b.index() as u32 + 1].contains(&guards[v.index()]))
    });
}

/// Fold an in-place branch or select after late transforms have exposed a redundant
/// path test. Unlike jump threading, the block may have side effects and
/// local definitions: only the predicate user is replaced, so side effects still execute.
/// Use facts established by a single-predecessor edge; SSA values are
/// unchanged, and all original edge arguments are preserved.
pub fn late_path_tests(f: &mut Function, cx: &PassCtx) -> bool {
    if cx.level != crate::OptLevel::O3 || !cx.decls.x86_64
        || f.opt_size.level() != 0 || !f.pgo_block_counts.is_empty()
        || f.layout.len() < 2
    {
        return false;
    }
    #[derive(Clone, Copy)]
    enum Site { Branch(BlockCall, BlockCall), Select([Value; 2]) }
    let mut queries = Vec::new();
    let mut has_guard = false;
    for &b in &f.layout {
        for &i in f.block_insts(b) {
            match *f.inst(i) {
                InstData::Brif { cond, then_dest, else_dest } => {
                    has_guard = true;
                    queries.push((b, i, cond, Site::Branch(then_dest, else_dest)));
                }
                InstData::Switch { .. } => has_guard = true,
                InstData::Select { cond, args } => queries.push((b, i, cond, Site::Select(args))),
                _ => {}
            }
        }
    }
    if !has_guard || queries.is_empty() { return false; }
    keep_guarded(f, &mut queries, |&(b, _, cond, _)| (b, cond));
    if queries.is_empty() { return false; }
    let ana = crate::util::analyses_dom(f);
    let (cfg, dt) = (&ana.cfg, ana.dt());
    let mut edits = Vec::new();
    for (b, t, cond, site) in queries {
        if !dt.is_reachable(b) { continue; }
        let cond = f.resolve(cond);
        if iconst_of(f, cond).is_some() || !f.value_type(cond).is_int() { continue; }
        let query = match f.value_inst_data(cond) {
            Some(&InstData::Icmp { cc, args: [x, y] }) => EdgeTest::compare(f, cc, f.resolve(x), f.resolve(y)),
            _ => EdgeTest::Constant(IntCC::Ne, cond, 0),
        };
        let masked = mask_test(f, cond);
        let mut cur = Some(b);
        for _ in 0..48 {
            let Some(d) = cur else { break };
            cur = dt.idom(d);
            let [p] = cfg.preds(d) else { continue };
            if !dt.is_reachable(*p) { continue; }
            let Some(pt) = f.terminator(*p) else { continue };
            let answer = match *f.inst(pt) {
                InstData::Brif { cond: guard, then_dest: a, else_dest: z } if a.block != z.block => {
                    let guard = f.resolve(guard);
                    let truth = a.block == d;
                    if guard == cond { Some(truth) }
                    else if let Some(r) = query.under(f, guard, truth) { Some(r) }
                    else if let (Some((x, q, qnz)), Some((y, k, knz))) = (masked, mask_test(f, guard)) {
                        if x != y { None }
                        // Every bit in the smaller mask is zero; or at least
                        // one bit in the smaller mask is set.
                        else if truth != knz && q & !k == 0 { Some(!qnz) }
                        else if truth == knz && k & !q == 0 { Some(qnz) }
                        else { None }
                    } else { None }
                }
                InstData::Switch { arg, table } => {
                    let sw = &f.switches[table.index()];
                    let arg = f.resolve(arg);
                    let ty = f.value_type(arg);
                    if sw.cases.len() > 64 { continue; }
                    if sw.default.block == d {
                        // If every matching case for k avoids d, the default
                        // edge proves arg != k. Out-of-width keys cannot match.
                        if let EdgeTest::Constant(cc @ (IntCC::Eq | IntCC::Ne), x, k) = query
                            && x == arg && k <= ty.mask() as u128
                            && sw.cases.iter().any(|&(v, _)| v as u128 == k)
                            && sw.cases.iter().all(|&(v, bc)| v as u128 != k || bc.block != d)
                        { Some(cc == IntCC::Ne) } else { None }
                    } else {
                        // All reachable labels targeting d must imply the
                        // same answer; ignore impossible out-of-width labels.
                        let mut result = None;
                        let mut ok = true;
                        for &(k, bc) in &sw.cases {
                            if bc.block != d || k > ty.mask() { continue; }
                            let r = query.under_eq_const(f, arg, k as u128);
                            if r.is_none() || result.is_some_and(|v| Some(v) != r) {
                                ok = false;
                                break;
                            }
                            result = r;
                        }
                        if ok { result } else { None }
                    }
                }
                _ => None,
            };
            if let Some(truth) = answer {
                edits.push((b, t, site, truth));
                break;
            }
        }
    }
    if edits.is_empty() { return false; }
    let mut cfg_changed = false;
    for (b, t, site, truth) in edits {
        match site {
            Site::Branch(then_dest, else_dest) => {
                f.insts[t.index()] = InstData::Jump { dest: if truth { then_dest } else { else_dest } };
                cfg_changed = true;
            }
            Site::Select(args) => {
                let value = f.first_result(t);
                f.replace_uses(value, if truth { args[0] } else { args[1] });
                f.blocks[b.index()].insts.retain(|&i| i != t);
            }
        }
    }
    f.resolve_all_aliases();
    if cfg_changed {
        crate::util::pipe_fast_mark_cfg_dirty();
        remove_unreachable_blocks(f);
    }
    crate::dce::dce(f);
    true
}

/// Substitute block parameters just once. A comparison passed in as an
/// argument was already evaluated before entry, so its operands stay as is.
fn incoming_test(f: &Function, b: Block, body: &[Inst], cond: Value, args: &[Value]) -> Option<(Value, EdgeTest)> {
    let subst = |v| match f.value_def(v) {
        ValueDef::Param(pb, i) if pb == b => f.resolve(args[i as usize]),
        _ => f.resolve(v),
    };
    let arg = subst(cond);
    let test = if let Some(i) = f.value_inst(arg)
        && let InstData::Icmp { cc, args: [a, c] } = *f.inst(i)
    {
        let (a, c) = (f.resolve(a), f.resolve(c));
        let (a, c) = if body.contains(&i) { (subst(a), subst(c)) } else { (a, c) };
        EdgeTest::compare(f, cc, a, c)
    } else {
        EdgeTest::Constant(IntCC::Ne, arg, 0)
    };
    Some((arg, test))
}

/// Try the actual incoming edge first, then nearby dominating edges.
/// The latter need a unique incoming edge to establish the branch outcome.
fn thread_from_guard(
    f: &Function,
    incoming: &IncomingEdges,
    dt: &forge_ir::analysis::DomTree,
    mut from: Block,
    (pt, e): (Inst, u32),
    (cond, query): (Value, EdgeTest),
) -> Option<usize> {
    let on_edge = |term, e| match *f.inst(term) {
        InstData::Brif { cond: guard, .. } => {
            let truth = e == 0;
            let guard = f.resolve(guard);
            if guard == cond {
                return Some(usize::from(!truth));
            }
            query.under(f, guard, truth).map(|t| usize::from(!t))
        }
        InstData::Switch { arg, table } => {
            let sw = &f.switches[table.index()];
            let &(k, _) = sw.cases.get(e as usize)?;
            let arg = f.resolve(arg);
            let ty = f.value_type(arg);
            if !ty.is_int() || ty.bits() > 64 || k > ty.mask() {
                return None;
            }
            query.under_eq_const(f, arg, k as u128).map(|t| usize::from(!t))
        }
        _ => None,
    };
    if let Some(t) = on_edge(pt, e) {
        return Some(t);
    }
    for _ in 0..16 {
        let parent = dt.idom(from)?;
        if let &[(t, e)] = &incoming[from.index()]
            && let Some(t) = on_edge(t, e)
        {
            return Some(t);
        }
        from = parent;
    }
    None
}

/// The branch edge taken for these incoming parameters. A nonzero bit
/// decides a brif even if the payload bits vary. A switch takes its
/// default if every case conflicts with at least one known tag bit.
fn thread_target(f: &Function, b: Block, term: Inst, body: &[Inst], cond: Value, args: &[Value]) -> Option<usize> {
    let all = mask(f.value_type(cond), u128::MAX);
    let (known, val) = match eval(f, b, body, cond, args, 0) {
        Some((_, c)) => (all, c),
        None => known_bits(f, cond, Some((b, body, args)), 0),
    };
    match *f.inst(term) {
        InstData::Brif { .. } if val & known != 0 => Some(0),
        InstData::Brif { .. } if known == all => Some(1),
        InstData::Switch { table, .. } => {
            let cases = &f.switches[table.index()].cases;
            if known == all {
                return Some(cases.iter().position(|&(k, _)| k as u128 == val).unwrap_or(cases.len()));
            }
            // Bound the extra work per incoming edge of large dispatches.
            (known != 0 && cases.len() <= 8 && cases.iter().all(|&(k, _)| ((k as u128 ^ val) & known) != 0))
                .then_some(cases.len())
        }
        _ => None,
    }
}

/// Returns `Some(true)` if a block was threaded, `Some(false)` if a
/// candidate was rejected (marked in `skip`), `None` if nothing is left.
fn thread_one(
    f: &mut Function,
    skip: &mut BitSet,
    analyses: &mut Option<std::rc::Rc<crate::util::Analyses>>,
    incoming: &mut IncomingEdges,
    incoming_valid: &mut bool,
) -> Option<bool> {
    let entry = f.entry_block()?;
    if analyses.is_none() {
        let mut cands: SmallVec<[Block; 8]> = SmallVec::new();
        for &b in &f.layout {
            if b == entry || skip.contains(b.index()) || f.blocks[b.index()].params.is_empty() {
                continue;
            }
            let insts = f.block_insts(b);
            if insts.len() > MAX_BODY + 1 {
                continue;
            }
            let Some((&term, body)) = insts.split_last() else { continue };
            if matches!(*f.inst(term), InstData::Brif { .. } | InstData::Switch { .. })
                && body.iter().all(|&i| f.inst(i).is_pure())
            {
                cands.push(b);
            }
        }
        if cands.is_empty() {
            return None;
        }
        if !*incoming_valid {
            incoming_edges_into(f, incoming);
            *incoming_valid = true;
        }
        // Pre-screen candidates using only `incoming` before paying for DomTree:
        // blocks whose incoming edges never evaluate the branch or expose a
        // guard test can be skipped immediately.
        let mut any_viable = false;
        for &b in &cands {
            let insts = f.block_insts(b);
            let (&term, body) = insts.split_last().unwrap();
            let (is_brif, cond) = match *f.inst(term) {
                InstData::Brif { cond, .. } => (true, cond),
                InstData::Switch { arg, .. } => (false, arg),
                _ => continue,
            };
            let mut viable = false;
            for &(pt, e) in &incoming[b.index()] {
                if e == 1 && matches!(f.inst(pt), InstData::Invoke { .. }) {
                    continue;
                }
                let args = f.list(edge(f, pt, e as usize).args);
                if thread_target(f, b, term, body, cond, args).is_some()
                    || (is_brif && incoming_test(f, b, body, cond, args).is_some())
                {
                    viable = true;
                    break;
                }
            }
            if viable {
                any_viable = true;
            } else {
                skip.insert(b.index());
            }
        }
        if !any_viable {
            return None;
        }
    }
    if !*incoming_valid {
        incoming_edges_into(f, incoming);
        *incoming_valid = true;
    }
    let ana = analyses.take().unwrap_or_else(|| crate::util::analyses_dom(f));
    let (cfg, dt) = (&ana.cfg, ana.dt());
    // Find a candidate.
    type TaggedLoads = SmallVec<[(Inst, u32, usize); 4]>;
    let mut cand: Option<(Block, TaggedLoads)> = None;
    for &b in &dt.rpo {
        if b == entry || skip.contains(b.index()) || f.blocks[b.index()].params.is_empty() {
            continue;
        }
        let insts = f.block_insts(b);
        if insts.len() > MAX_BODY + 1 {
            continue;
        }
        let (&term, body) = insts.split_last()?;
        if !body.iter().all(|&i| f.inst(i).is_pure()) {
            continue;
        }
        let cond = match *f.inst(term) {
            InstData::Brif { cond, .. } => cond,
            InstData::Switch { arg, .. } => arg,
            _ => continue,
        };
        // Not a loop header, no self-successor. (A predecessor that an
        // earlier round left unreachable is no back edge: `dominates` says
        // yes for every unreachable block.)
        if cfg.preds(b).iter().any(|&p| dt.is_reachable(p) && dt.dominates(b, p)) || cfg.succs(b).contains(&b) {
            continue;
        }
        let mut threads: SmallVec<[(Inst, u32, usize); 4]> = SmallVec::new();
        // Both lists are in source layout order. IncomingEdges also keeps
        // duplicates when two arms from one predecessor enter this block.
        let mut preds = cfg.preds(b).iter().copied();
        let mut from = preds.next();
        for &(pt, e) in &incoming[b.index()] {
            if from.and_then(|source| f.terminator(source)) != Some(pt) {
                from = preds.by_ref().find(|&source| f.terminator(source) == Some(pt));
            }
            if e == 1 && matches!(f.inst(pt), InstData::Invoke { .. }) {
                continue;
            }
            let args = f.list(edge(f, pt, e as usize).args);
            let target = thread_target(f, b, term, body, cond, args).or_else(|| {
                if !matches!(f.inst(term), InstData::Brif { .. }) {
                    return None;
                }
                let query = incoming_test(f, b, body, cond, args)?;
                thread_from_guard(f, incoming, dt, from?, (pt, e), query)
            });
            let Some(target) = target else { continue };
            // Args of the target edge must be computable on the threaded edge.
            let tbc = edge(f, term, target);
            let ok = f.list(tbc.args).iter().all(|&a| {
                let a = f.resolve(a);
                match f.values[a.index()].def {
                    ValueDef::Result(i, _) if body.contains(&i) => {
                        eval(f, b, body, a, args, 0).is_some_and(|(t, c)| const_data(t, c).is_some())
                    }
                    _ => true,
                }
            });
            if ok {
                threads.push((pt, e, target));
            }
        }
        if threads.is_empty() {
            skip.insert(b.index());
            continue;
        }
        cand = Some((b, threads));
        break;
    }
    let (b, mut threads) = cand?;
    let insts: SmallVec<[Inst; 8]> = SmallVec::from_slice(f.block_insts(b));
    let (&term, body) = insts.split_last().unwrap();
    let params: SmallVec<[Value; 4]> = SmallVec::from_slice(f.block_params(b));

    // For each successor edge index: the B-only successor block owning uses.
    let nsucc = num_edges(f, term);
    let succ_blocks: SmallVec<[Block; 4]> = (0..nsucc).map(|k| edge(f, term, k).block).collect();
    // A target that other successors of `b` also reach (see `shared_ok`)
    // and whose region uses `b`'s values goes first: the edges into those
    // other successors wait for the next round.
    if threads.len() > 1 {
        let mut wait: SmallVec<[Block; 4]> = SmallVec::new();
        for &(_, _, k) in &threads {
            let s = succ_blocks[k];
            if cfg.preds(s) == [b] || !dt.is_reachable(s) || !dt.dominates(b, s) {
                continue;
            }
            let mut ys: SmallVec<[Block; 4]> = SmallVec::new();
            let covered = cfg.preds(s).iter().all(|&q| {
                q == b
                    || (dt.is_reachable(q)
                        && succ_blocks.iter().find(|&&y| y != s && cfg.preds(y) == [b] && dt.dominates(y, q)).is_some_and(|&y| {
                            ys.push(y);
                            true
                        }))
            });
            if covered && region_uses(f, dt, s, b, body) {
                wait.extend(ys);
            }
        }
        if !wait.is_empty() {
            threads.retain(|t| !wait.contains(&succ_blocks[t.2]));
        }
    }
    let mut threaded_targets = BitSet::new(f.blocks.len());
    for &(_, _, k) in &threads {
        threaded_targets.insert(succ_blocks[k].index());
    }
    let b_only = |s: Block| cfg.preds(s) == [b];
    // A threaded target entered from elsewhere too qualifies when each
    // other predecessor lies under a `b`-only successor that takes no
    // threaded edge: those stay dominated by `b` and pass its params
    // (the `None` arm of a peeked `Option` that the arms of a test of
    // the `Some` value also reach).
    let shared_ok = |s: Block| {
        threaded_targets.contains(s.index())
            && cfg.preds(s).iter().all(|&q| {
                q == b
                    || (dt.is_reachable(q)
                        && succ_blocks.iter().any(|&y| {
                            y != s && b_only(y) && !threaded_targets.contains(y.index()) && dt.dominates(y, q)
                        }))
            })
    };
    // Collect all blocks that could possibly use `b`'s values: strictly
    // dominated blocks (via `dt.children[b]`), plus any unreachable blocks
    // still in `f.layout` from an earlier round. Each strictly dominated
    // block already knows its direct child of `b` in O(1).
    let mut outside: SmallVec<[(Inst, Block); 4]> = SmallVec::new();
    let mut owners: SmallVec<[(Block, Block); 8]> = SmallVec::new();
    let mut owned_set: BitSet = BitSet::new(0);
    let can_clone = body.iter().all(|&i| f.num_results(i) == 1);
    let mut bad = false;
    let has_unreachable = dt.rpo.len() != f.layout.len();
    let has_children = !dt.children[b.index()].is_empty();
    if has_children || has_unreachable {
        let mut candidates: SmallVec<[(Block, Option<Block>); 8]> = SmallVec::new();
        if has_children {
            let mut stack: SmallVec<[(Block, Option<Block>); 8]> = SmallVec::new();
            for &x in &dt.children[b.index()] {
                let ow = (succ_blocks.contains(&x) && (b_only(x) || shared_ok(x))).then_some(x);
                stack.push((x, ow));
            }
            while let Some((u, ow)) = stack.pop() {
                candidates.push((u, ow));
                for &c in &dt.children[u.index()] {
                    stack.push((c, ow));
                }
            }
        }
        if has_unreachable {
            for &ub in &f.layout {
                if ub != b && !dt.is_reachable(ub) {
                    candidates.push((ub, None));
                }
            }
        }
        if candidates.len() > 1 {
            let mut lpos = THREAD_SCRATCH.try_with(|s| std::mem::take(&mut s.borrow_mut().lpos)).unwrap_or_default();
            lpos.clear();
            lpos.resize(f.blocks.len(), u32::MAX);
            for (idx, &lb) in f.layout.iter().enumerate() {
                lpos[lb.index()] = idx as u32;
            }
            candidates.sort_unstable_by_key(|&(ub, _)| lpos[ub.index()]);
            if lpos.capacity() <= 1 << 16 {
                let _ = THREAD_SCRATCH.try_with(|s| s.borrow_mut().lpos = lpos);
            }
        }
        'uses: for &(ub, ow) in &candidates {
            let mut ub_owned = false;
            for &i in f.block_insts(ub) {
                let (mut hit, mut param) = (false, false);
                f.for_each_arg(i, |v| match f.values[f.resolve(v).index()].def {
                    ValueDef::Result(d, _) if body.contains(&d) => hit = true,
                    ValueDef::Param(pb, _) if pb == b => param = true,
                    _ => {}
                });
                if hit || param {
                    let Some(x) = ow else {
                        bad = true;
                        break 'uses;
                    };
                    if !ub_owned {
                        ub_owned = true;
                        if owned_set.is_empty() {
                            owned_set = BitSet::new(f.blocks.len());
                        }
                        if owned_set.insert(ub.index()) {
                            owners.push((ub, x));
                        }
                    }
                    if hit && threaded_targets.contains(x.index()) {
                        if !can_clone {
                            bad = true;
                            break 'uses;
                        }
                        if owned_set.insert(x.index()) {
                            owners.push((x, x));
                        }
                        outside.push((i, x));
                    }
                }
            }
        }
    }
    if bad {
        // Constants are no obstacle: they go to the entry block, and `b`
        // is looked at again (the CFG is as it was).
        let lifted = lift_constants(f, b, entry);
        if !lifted {
            skip.insert(b.index());
        }
        *analyses = Some(ana);
        return Some(lifted);
    }
    let untouched = outside.is_empty();
    if !outside.is_empty() {
        let mut clones: SmallVec<[(Block, Value, Value); 4]> = SmallVec::new();
        for &(i, x) in &outside {
            let mut vals: SmallVec<[Value; 2]> = SmallVec::new();
            f.for_each_arg(i, |v| {
                let v = f.resolve(v);
                if matches!(f.values[v.index()].def, ValueDef::Result(d, _) if body.contains(&d)) && !vals.contains(&v) {
                    vals.push(v);
                }
            });
            for &v in &vals {
                clone_body_value(f, body, x, v, &mut clones);
            }
            if f.inst(i).is_terminator() || f.inst(i).is_call() {
                clone_lists(f, i);
            }
            resolve_args(f, i);
            f.map_args(i, |v| clones.iter().find(|&&(cx, o, _)| cx == x && o == v).map_or(v, |&(_, _, n)| n));
        }
    }
    // needs[s_block] = params of b used in s's region
    let mut needs: Vec<(Block, SmallVec<[usize; 4]>)> = Vec::new();
    if owners.len() > 1 {
        let mut lpos = THREAD_SCRATCH.try_with(|s| std::mem::take(&mut s.borrow_mut().lpos)).unwrap_or_default();
        lpos.clear();
        lpos.resize(f.blocks.len(), u32::MAX);
        for (idx, &lb) in f.layout.iter().enumerate() {
            lpos[lb.index()] = idx as u32;
        }
        owners.sort_unstable_by_key(|&(ub, _)| lpos[ub.index()]);
        if lpos.capacity() <= 1 << 16 {
            let _ = THREAD_SCRATCH.try_with(|s| s.borrow_mut().lpos = lpos);
        }
    }
    for &(ub, x) in &owners {
        if !threaded_targets.contains(x.index()) {
            continue;
        }
        for &i in f.block_insts(ub) {
            f.for_each_arg(i, |v| {
                match f.value_def(v) {
                    ValueDef::Result(d, _) if body.contains(&d) => bad = true,
                    ValueDef::Param(pb, pi) if pb == b => {
                        let pi = pi as usize;
                        match needs.iter_mut().find(|(s, _)| *s == x) {
                            Some((_, l)) => {
                                if !l.contains(&pi) {
                                    l.push(pi)
                                }
                            }
                            None => needs.push((x, SmallVec::from_slice(&[pi]))),
                        }
                    }
                    _ => {}
                }
            });
        }
    }
    if bad {
        if untouched {
            *analyses = Some(ana);
        } else {
            *incoming_valid = false;
            skip.clear();
        }
        skip.insert(b.index());
        return Some(false);
    }
    // Successors receiving threaded edges get params for the b values they use.
    let mut new_params = Vec::new();
    for &(_, _, k) in &threads {
        let s = succ_blocks[k];
        if new_params.iter().any(|(x, _)| *x == s) {
            continue;
        }
        let used: SmallVec<[usize; 4]> = needs.iter().find(|(x, _)| *x == s).map(|(_, l)| l.clone()).unwrap_or_default();
        let mut np: SmallVec<[(usize, Value); 4]> = SmallVec::new();
        for &pi in &used {
            let p = f.append_block_param(s, f.value_type(params[pi]));
            np.push((pi, p));
        }
        new_params.push((s, np));
    }
    // b's own edges to those successors pass its params, and so do the
    // other predecessors of a shared target (dominated by `b`).
    for k in 0..nsucc {
        let s = succ_blocks[k];
        if let Some((_, np)) = new_params.iter().find(|(x, _)| *x == s) {
            let vals: SmallVec<[Value; 4]> = np.iter().map(|&(pi, _)| params[pi]).collect();
            append_edge_args(f, term, k, &vals);
        }
    }
    for (s, np) in &new_params {
        if np.is_empty() {
            continue;
        }
        let vals: SmallVec<[Value; 4]> = np.iter().map(|&(pi, _)| params[pi]).collect();
        let mut qs: SmallVec<[Block; 4]> = cfg.preds(*s).iter().copied().filter(|&q| q != b).collect();
        qs.sort_unstable();
        qs.dedup();
        for q in qs {
            let Some(qt) = f.terminator(q) else { continue };
            for k in 0..num_edges(f, qt) {
                if edge(f, qt, k).block == *s {
                    append_edge_args(f, qt, k, &vals);
                }
            }
        }
    }
    // Rewrite uses inside the successors' regions (only blocks in `owners`
    // actually reference `b`'s params inside `*s`'s dominator subtree).
    for (s, np) in &new_params {
        if np.is_empty() {
            continue;
        }
        for &(ub, x) in &owners {
            if x != *s || ub == b {
                continue;
            }
            for k in 0..f.blocks[ub.index()].insts.len() {
                let i = f.blocks[ub.index()].insts[k];
                let mut hit = false;
                f.for_each_arg(i, |v| hit |= np.iter().any(|&(pi, _)| f.resolve(v) == params[pi]));
                if hit {
                    // Fresh lists for branch args so other users are unaffected.
                    if f.inst(i).is_terminator() || f.inst(i).is_call() || matches!(f.inst(i), InstData::Return { .. }) {
                        clone_lists(f, i);
                    }
                    f.map_args(i, |v| match np.iter().find(|&&(pi, _)| v == params[pi]) {
                        Some(&(_, p)) => p,
                        None => v,
                    });
                }
            }
        }
    }
    // Retarget the threaded edges.
    for &(pt, e, k) in &threads {
        let args: SmallVec<[Value; 4]> = f.list(edge(f, pt, e as usize).args).iter().map(|&v| f.resolve(v)).collect();
        let tbc = edge(f, term, k);
        let mut vals: SmallVec<[Value; 8]> = SmallVec::new();
        let mut consts: SmallVec<[Inst; 2]> = SmallVec::new();
        let n_orig = f.list(tbc.args).len()
            - new_params.iter().find(|(x, _)| *x == tbc.block).map_or(0, |(_, np)| np.len());
        for idx in 0..n_orig {
            let a = f.resolve(f.list(tbc.args)[idx]);
            let v = match f.values[a.index()].def {
                ValueDef::Param(pb, i) if pb == b => args[i as usize],
                ValueDef::Result(i, _) if body.contains(&i) => {
                    let (ty, c) = eval(f, b, body, a, &args, 0).unwrap();
                    let (ci, cv) = make_const(f, ty, c)?;
                    consts.push(ci);
                    cv
                }
                _ => a,
            };
            vals.push(v);
        }
        if let Some((_, np)) = new_params.iter().find(|(x, _)| *x == tbc.block) {
            for &(pi, _) in np {
                vals.push(args[pi]);
            }
        }
        let l = f.make_list(&vals);
        *edge_mut(f, pt, e as usize) = BlockCall { block: tbc.block, args: l };
        if !consts.is_empty() {
            let pb = f.layout.iter().copied().find(|&x| f.terminator(x) == Some(pt)).unwrap();
            // Constants have no operands and can precede an invoking call.
            let pos = f.end_insert_pos(pb);
            f.blocks[pb.index()].insts.splice(pos..pos, consts);
        }
    }
    *incoming_valid = false;
    skip.clear();
    Some(true)
}

/// Does an instruction in the dominator subtree of `s` use a param of `b`
/// or a value defined by `body`?
fn region_uses(f: &Function, dt: &forge_ir::analysis::DomTree, s: Block, b: Block, body: &[Inst]) -> bool {
    let mut stack: SmallVec<[Block; 8]> = SmallVec::from_slice(&[s]);
    while let Some(u) = stack.pop() {
        for &i in f.block_insts(u) {
            let mut hit = false;
            f.for_each_arg(i, |v| match f.values[f.resolve(v).index()].def {
                ValueDef::Result(d, _) if body.contains(&d) => hit = true,
                ValueDef::Param(pb, _) if pb == b => hit = true,
                _ => {}
            });
            if hit {
                return true;
            }
        }
        stack.extend(dt.children[u.index()].iter().copied());
    }
    false
}

/// Gives instruction `i` private copies of its value lists.
/// Recomputes the body value `v` of a threaded block at the top of its
/// successor `x` (operands defined in the body first); returns the copy.
fn clone_body_value(f: &mut Function, body: &[Inst], x: Block, v: Value, clones: &mut SmallVec<[(Block, Value, Value); 4]>) -> Value {
    if let Some(&(_, _, n)) = clones.iter().find(|&&(cx, o, _)| cx == x && o == v) {
        return n;
    }
    let ValueDef::Result(d, _) = f.values[v.index()].def else { return v };
    let mut ops: SmallVec<[Value; 2]> = SmallVec::new();
    f.for_each_arg(d, |a| ops.push(f.resolve(a)));
    let mut map: SmallVec<[(Value, Value); 2]> = SmallVec::new();
    for a in ops {
        if matches!(f.values[a.index()].def, ValueDef::Result(ad, _) if body.contains(&ad)) {
            let n = clone_body_value(f, body, x, a, clones);
            map.push((a, n));
        }
    }
    let data = *f.inst(d);
    let ty = f.value_type(v);
    let (ni, nv) = make1(f, data, ty);
    f.copy_loc(d, ni);
    resolve_args(f, ni);
    f.map_args(ni, |a| map.iter().find(|&&(o, _)| o == a).map_or(a, |&(_, n)| n));
    // After the copies it depends on (inserted at the top before it).
    let at = clones.iter().filter(|&&(cx, _, _)| cx == x).count();
    f.blocks[x.index()].insts.insert(at, ni);
    clones.push((x, v, nv));
    nv
}

pub(crate) use crate::util::clone_lists;

const MAX_DUP_ROUNDS: usize = 8;
const MAX_DUP_REGION_INSTS: usize = 16;

/// Duplicates a tiny single-entry join region between a dominating `brif c`
/// and a downstream `brif c2` that is decided on both sides of `c` (such as
/// `String::push(char)`'s `is_ascii` check -> shared reserve check -> second
/// `is_ascii` check). Eliminates the second branch and live range of `c` on
/// all paths and exposes constant incoming params (e.g. `utf8_len = 1`).
pub fn dup_correlated_join(f: &mut Function) -> bool {
    if f.layout.len() < 4 {
        return false;
    }
    let mut brifs = 0usize;
    for &b in &f.layout {
        if let Some(t) = f.terminator(b)
            && let InstData::Brif { then_dest, else_dest, .. } = *f.inst(t)
            && then_dest.block != else_dest.block
        {
            brifs += 1;
            if brifs >= 2 {
                break;
            }
        }
    }
    if brifs < 2 {
        return false;
    }
    let mut changed = false;
    for _ in 0..MAX_DUP_ROUNDS {
        if !dup_correlated_join_one(f) {
            break;
        }
        changed = true;
    }
    if changed {
        remove_unreachable_blocks(f);
    }
    changed
}

fn clone_inst_with_fresh_lists(f: &mut Function, old_i: Inst, remap_blk: impl Fn(Block) -> Block) -> InstData {
    let remap_bc = |f: &mut Function, bc: BlockCall| {
        let args: SmallVec<[Value; 8]> = SmallVec::from_slice(f.list(bc.args));
        f.block_call(remap_blk(bc.block), &args)
    };
    match *f.inst(old_i) {
        InstData::Call { callee, args } => {
            let v: SmallVec<[Value; 8]> = SmallVec::from_slice(f.list(args));
            InstData::Call { callee, args: f.make_list(&v) }
        }
        InstData::CallIndirect { sig, callee, args } => {
            let v: SmallVec<[Value; 8]> = SmallVec::from_slice(f.list(args));
            InstData::CallIndirect { sig, callee, args: f.make_list(&v) }
        }
        InstData::Return { args } => {
            let v: SmallVec<[Value; 8]> = SmallVec::from_slice(f.list(args));
            InstData::Return { args: f.make_list(&v) }
        }
        InstData::Jump { dest } => InstData::Jump { dest: remap_bc(f, dest) },
        InstData::Brif { cond, then_dest, else_dest } => {
            let t = remap_bc(f, then_dest);
            let e = remap_bc(f, else_dest);
            InstData::Brif { cond, then_dest: t, else_dest: e }
        }
        InstData::Invoke { normal, unwind, catch } => {
            let n = remap_bc(f, normal);
            let u = remap_bc(f, unwind);
            InstData::Invoke { normal: n, unwind: u, catch }
        }
        InstData::Switch { arg, table } => {
            let cases: SmallVec<[(u64, BlockCall); 8]> = f.switches[table.index()].cases.iter().copied().collect();
            let default = f.switches[table.index()].default;
            let new_cases: Vec<(u64, BlockCall)> = cases.into_iter().map(|(k, bc)| (k, remap_bc(f, bc))).collect();
            let new_default = remap_bc(f, default);
            let new_table = f.create_switch(SwitchData { cases: new_cases, default: new_default });
            InstData::Switch { arg, table: new_table }
        }
        other => other,
    }
}

fn dup_correlated_join_one(f: &mut Function) -> bool {
    let Some(entry) = f.entry_block() else { return false };
    let ana = crate::util::analyses_dom(f);
    let (cfg, dt) = (&ana.cfg, ana.dt());
    let mut incoming = THREAD_SCRATCH.try_with(|s| std::mem::take(&mut s.borrow_mut().incoming)).unwrap_or_default();
    let mut has_incoming = false;
    let mut home: Option<Vec<Block>> = None;

    struct Plan {
        join: Block,
        detour: Option<Block>,
        retest: Block,
        win_t: BlockCall,
        win_f: BlockCall,
        true_edges: SmallVec<[(Inst, u32); 4]>,
        def_in_r: SmallVec<[Value; 16]>,
        region_t_blocks: SmallVec<[Block; 8]>,
        merge_needs: SmallVec<[(Block, SmallVec<[Value; 4]>); 2]>,
        merge_users: SmallVec<[(Block, Block); 8]>,
    }

    let mut plan: Option<Plan> = None;

    'retest: for &retest in &dt.rpo {
        if retest == entry {
            continue;
        }
        let Some(rterm) = f.terminator(retest) else { continue };
        let InstData::Brif { cond: rcond, then_dest: rt, else_dest: re } = *f.inst(rterm) else { continue };
        if rt.block == re.block {
            continue;
        }
        let rcond = f.resolve(rcond);
        let rtest = if let Some(i) = f.value_inst(rcond)
            && let InstData::Icmp { cc, args: [a, c] } = *f.inst(i)
        {
            EdgeTest::compare(f, cc, f.resolve(a), f.resolve(c))
        } else {
            EdgeTest::Constant(IntCC::Ne, rcond, 0)
        };

        // Walk up the dominator tree for a `brif` that decides `retest` on both sides.
        let mut cur = dt.idom(retest);
        for _ in 0..16 {
            let Some(head) = cur else { break };
            cur = dt.idom(head);
            let Some(hterm) = f.terminator(head) else { continue };
            let InstData::Brif { cond: hcond, then_dest: ht, else_dest: he } = *f.inst(hterm) else { continue };
            if ht.block == he.block {
                continue;
            }
            let hcond = f.resolve(hcond);
            let (out_t, out_f) = if hcond == rcond {
                (Some(true), Some(false))
            } else {
                (rtest.under(f, hcond, true), rtest.under(f, hcond, false))
            };
            let (Some(out_t), Some(out_f)) = (out_t, out_f) else { continue };
            if out_t == out_f {
                continue;
            }
            // If `retest` is already dominated by one arm of `head`, no join occurred here.
            if (cfg.preds(ht.block) == [head] && dt.dominates(ht.block, retest))
                || (cfg.preds(he.block) == [head] && dt.dominates(he.block, retest))
            {
                continue;
            }

            // Identify the single-entry region `R` = {join, optional detour, retest}.
            let (join, detour) = if retest != head && cfg.preds(retest).len() >= 2 && {
                let preds = cfg.preds(retest);
                // Prefer the 3-block diamond `{join, detour, retest}` over treating `retest` alone as `join`.
                let mut diamond = None;
                if preds.len() == 2 && f.block_params(retest).is_empty() {
                    for (j, d) in [(preds[0], preds[1]), (preds[1], preds[0])] {
                        if j != head
                            && j != retest
                            && d != retest
                            && dt.is_reachable(j)
                            && dt.is_reachable(d)
                            && dt.dominates(head, j)
                            && dt.dominates(j, d)
                            && cfg.preds(d) == [j]
                            && f.block_params(d).is_empty()
                            && let Some(jt) = f.terminator(j)
                            && let InstData::Brif { then_dest: jt1, else_dest: jt2, .. } = *f.inst(jt)
                            && ((jt1.block == d && jt2.block == retest) || (jt1.block == retest && jt2.block == d))
                            && jt1.args.is_empty()
                            && jt2.args.is_empty()
                            && let Some(dt_term) = f.terminator(d)
                            && match *f.inst(dt_term) {
                                InstData::Jump { dest } => dest.block == retest && dest.args.is_empty(),
                                InstData::Invoke { normal, .. } => normal.block == retest && normal.args.is_empty(),
                                _ => false,
                            }
                        {
                            diamond = Some((j, d));
                            break;
                        }
                    }
                }
                diamond.is_none()
            } {
                (retest, None)
            } else if cfg.preds(retest).len() == 1 && f.block_params(retest).is_empty() {
                let j = cfg.preds(retest)[0];
                if j == head || j == retest || !dt.is_reachable(j) || !dt.dominates(head, j) {
                    continue;
                }
                let Some(jt) = f.terminator(j) else { continue };
                let ok_edge = match *f.inst(jt) {
                    InstData::Jump { dest } => dest.block == retest && dest.args.is_empty(),
                    InstData::Brif { then_dest, else_dest, .. } => {
                        (then_dest.block == retest && then_dest.args.is_empty() && else_dest.block != retest)
                            || (else_dest.block == retest && else_dest.args.is_empty() && then_dest.block != retest)
                    }
                    _ => false,
                };
                if !ok_edge {
                    continue;
                }
                (j, None)
            } else if cfg.preds(retest).len() == 2 && f.block_params(retest).is_empty() {
                let preds = cfg.preds(retest);
                let mut found = None;
                for (j, d) in [(preds[0], preds[1]), (preds[1], preds[0])] {
                    if j != head
                        && j != retest
                        && d != retest
                        && dt.is_reachable(j)
                        && dt.is_reachable(d)
                        && dt.dominates(head, j)
                        && dt.dominates(j, d)
                        && cfg.preds(d) == [j]
                        && f.block_params(d).is_empty()
                        && let Some(jt) = f.terminator(j)
                        && let InstData::Brif { then_dest: jt1, else_dest: jt2, .. } = *f.inst(jt)
                        && ((jt1.block == d && jt2.block == retest) || (jt1.block == retest && jt2.block == d))
                        && jt1.args.is_empty()
                        && jt2.args.is_empty()
                        && let Some(dt_term) = f.terminator(d)
                        && match *f.inst(dt_term) {
                            InstData::Jump { dest } => dest.block == retest && dest.args.is_empty(),
                            InstData::Invoke { normal, .. } => normal.block == retest && normal.args.is_empty(),
                            _ => false,
                        }
                    {
                        found = Some((j, d));
                        break;
                    }
                }
                let Some((j, d)) = found else { continue };
                (j, Some(d))
            } else {
                continue;
            };

            let in_r = |blk: Block| blk == join || blk == retest || detour == Some(blk);
            if in_r(rt.block) || in_r(re.block) {
                continue;
            }
            // Never duplicate a loop header or self-looping join.
            if cfg.preds(join).iter().any(|&p| dt.is_reachable(p) && dt.dominates(join, p))
                || cfg.succs(join).contains(&join)
            {
                continue;
            }
            // Check region size and side-effect restrictions.
            let mut r_blocks: SmallVec<[Block; 3]> = SmallVec::new();
            r_blocks.push(join);
            if let Some(d) = detour {
                r_blocks.push(d);
            }
            if retest != join {
                r_blocks.push(retest);
            }
            let mut cost = 0usize;
            let mut r_ok = true;
            for &rb in &r_blocks {
                let is_detour = detour == Some(rb);
                for &i in f.block_insts(rb) {
                    let d = f.inst(i);
                    if matches!(d, InstData::LandingPad) {
                        r_ok = false;
                        break;
                    }
                    if !is_detour
                        && matches!(
                            d,
                            InstData::Call { .. }
                                | InstData::CallIndirect { .. }
                                | InstData::Invoke { .. }
                                | InstData::MemOp { .. }
                        )
                    {
                        r_ok = false;
                        break;
                    }
                    if !matches!(d, InstData::Iconst { .. }) {
                        cost += 1;
                    }
                }
                if is_detour
                    && !f.blocks[rb.index()].cold
                    && f.block_insts(rb).len() > 4
                    && f.block_insts(rb).iter().any(|&i| {
                        matches!(
                            f.inst(i),
                            InstData::Call { .. } | InstData::CallIndirect { .. } | InstData::Invoke { .. }
                        )
                    })
                {
                    r_ok = false;
                }
                if !r_ok || cost > MAX_DUP_REGION_INSTS {
                    r_ok = false;
                    break;
                }
            }
            if !r_ok {
                continue;
            }

            if !has_incoming {
                incoming_edges_into(f, &mut incoming);
                has_incoming = true;
            }
            let home_vec = home.get_or_insert_with(|| inst_blocks(f));

            // `rcond` must not be defined inside `R`.
            if f.value_inst(rcond).is_some_and(|i| in_r(home_vec[i.index()]))
                || matches!(f.value_def(rcond), ValueDef::Param(pb, _) if in_r(pb))
            {
                continue;
            }

            // Classify every incoming edge of `join` as `true` or `false` w.r.t. `head`.
            let ht_only = cfg.preds(ht.block) == [head];
            let he_only = cfg.preds(he.block) == [head];
            let mut true_edges: SmallVec<[(Inst, u32); 4]> = SmallVec::new();
            let mut has_false = false;
            let mut edges_ok = !incoming[join.index()].is_empty();
            for &(pt, e) in &incoming[join.index()] {
                if e == 1 && matches!(f.inst(pt), InstData::Invoke { .. }) {
                    edges_ok = false;
                    break;
                }
                let p = home_vec[pt.index()];
                if !dt.is_reachable(p) || in_r(p) {
                    edges_ok = false;
                    break;
                }
                let side = if p == head {
                    Some(e == 0)
                } else if ht_only && dt.dominates(ht.block, p) {
                    Some(true)
                } else if he_only && dt.dominates(he.block, p) {
                    Some(false)
                } else {
                    None
                };
                match side {
                    Some(true) => true_edges.push((pt, e)),
                    Some(false) => has_false = true,
                    None => {
                        edges_ok = false;
                        break;
                    }
                }
            }
            if !edges_ok || true_edges.is_empty() || !has_false {
                continue;
            }

            // Collect all values defined inside `R`.
            let mut def_in_r: SmallVec<[Value; 16]> = SmallVec::new();
            for &p in f.block_params(join) {
                def_in_r.push(p);
            }
            for &rb in &r_blocks {
                for &i in f.block_insts(rb) {
                    for r in f.inst_results(i) {
                        def_in_r.push(r);
                    }
                }
            }

            let (win_t, win_f) = if out_t { (rt, re) } else { (re, rt) };
            let (s_t, s_f) = (win_t.block, win_f.block);
            let s_t_only = cfg.preds(s_t) == [retest];
            let s_f_only = cfg.preds(s_f) == [retest];

            // Verify every external use of values defined in `R` can be repaired cleanly.
            let mut region_t_blocks: SmallVec<[Block; 8]> = SmallVec::new();
            let mut merge_needs: SmallVec<[(Block, SmallVec<[Value; 4]>); 2]> = SmallVec::new();
            let mut merge_users: SmallVec<[(Block, Block); 8]> = SmallVec::new();
            let mut ssa_ok = true;

            'blocks: for &u in &f.layout {
                if in_r(u) {
                    continue;
                }
                let mut used_vals: SmallVec<[Value; 4]> = SmallVec::new();
                for &i in f.block_insts(u) {
                    f.for_each_arg(i, |v| {
                        let v = f.resolve(v);
                        if def_in_r.contains(&v) && !used_vals.contains(&v) {
                            used_vals.push(v);
                        }
                    });
                }
                if used_vals.is_empty() {
                    continue;
                }
                if !dt.is_reachable(u) {
                    ssa_ok = false;
                    break 'blocks;
                }
                if s_t_only && dt.dominates(s_t, u) {
                    region_t_blocks.push(u);
                } else if s_f_only && dt.dominates(s_f, u) {
                    // Uses on the false side keep original definitions in `R`.
                } else if s_t_only && s_f_only && dt.dominates(join, u) {
                    // Find the post-reconvergence merge block `m` directly under `R`.
                    let mut m = u;
                    while let Some(id) = dt.idom(m) {
                        if in_r(id) {
                            break;
                        }
                        m = id;
                    }
                    if in_r(m) || m == s_t || m == s_f || incoming[m.index()].is_empty() {
                        ssa_ok = false;
                        break 'blocks;
                    }
                    // Every incoming edge to `m` must come strictly from `s_t` or `s_f`.
                    let valid_m = incoming[m.index()].iter().all(|&(qt, qe)| {
                        if qe == 1 && matches!(f.inst(qt), InstData::Invoke { .. }) {
                            return false;
                        }
                        let q = home_vec[qt.index()];
                        dt.is_reachable(q) && (dt.dominates(s_t, q) || dt.dominates(s_f, q))
                    });
                    if !valid_m {
                        ssa_ok = false;
                        break 'blocks;
                    }
                    merge_users.push((u, m));
                    match merge_needs.iter_mut().find(|(mb, _)| *mb == m) {
                        Some((_, vals)) => {
                            for v in used_vals {
                                if !vals.contains(&v) {
                                    vals.push(v);
                                }
                            }
                        }
                        None => merge_needs.push((m, used_vals)),
                    }
                } else {
                    ssa_ok = false;
                    break 'blocks;
                }
            }
            if !ssa_ok {
                continue;
            }

            plan = Some(Plan {
                join,
                detour,
                retest,
                win_t,
                win_f,
                true_edges,
                def_in_r,
                region_t_blocks,
                merge_needs,
                merge_users,
            });
            break 'retest;
        }
    }

    let Some(p) = plan else {
        if incoming.capacity() <= 1 << 16 {
            let _ = THREAD_SCRATCH.try_with(|s| s.borrow_mut().incoming = incoming);
        }
        return false;
    };

    let home_vec = home.unwrap();
    let s_t = p.win_t.block;

    // 1. Create cloned blocks for the `true` path.
    let join_t = f.create_block();
    f.blocks[join_t.index()].cold = f.blocks[p.join.index()].cold;
    let detour_t = p.detour.map(|d| {
        let nb = f.create_block();
        f.blocks[nb.index()].cold = f.blocks[d.index()].cold;
        nb
    });
    let retest_t = if p.retest == p.join {
        join_t
    } else {
        let nb = f.create_block();
        f.blocks[nb.index()].cold = f.blocks[p.retest.index()].cold;
        nb
    };

    let remap_blk = |blk: Block| -> Block {
        if blk == p.join {
            join_t
        } else if Some(blk) == p.detour {
            detour_t.unwrap()
        } else if blk == p.retest {
            retest_t
        } else {
            blk
        }
    };

    let mut val_map: SmallVec<[(Value, Value); 16]> = SmallVec::new();
    let orig_params: SmallVec<[Value; 4]> = SmallVec::from_slice(f.block_params(p.join));
    for &op in &orig_params {
        let np = f.append_block_param(join_t, f.value_type(op));
        val_map.push((op, np));
    }

    let map_val = |val_map: &[(Value, Value)], v: Value| -> Value {
        val_map.iter().find(|&&(o, _)| o == v).map_or(v, |&(_, n)| n)
    };

    // 2. Clone instructions in `join`, optional `detour`, and `retest`.
    let mut pairs: SmallVec<[(Block, Block); 3]> = SmallVec::new();
    pairs.push((p.join, join_t));
    if let (Some(d), Some(dt_blk)) = (p.detour, detour_t) {
        pairs.push((d, dt_blk));
    }
    if p.retest != p.join {
        pairs.push((p.retest, retest_t));
    }
    let rterm = f.terminator(p.retest).unwrap();
    for &(orig_b, clone_b) in &pairs {
        let insts: SmallVec<[Inst; 16]> = SmallVec::from_slice(f.block_insts(orig_b));
        for old_i in insts {
            if old_i == rterm {
                let win_t_args: SmallVec<[Value; 4]> =
                    f.list(p.win_t.args).iter().map(|&v| map_val(&val_map, f.resolve(v))).collect();
                let dest = f.block_call(p.win_t.block, &win_t_args);
                let j = f.make_inst(InstData::Jump { dest }, &[]);
                f.copy_loc(old_i, j);
                f.append_inst(clone_b, j);
                continue;
            }
            let data = clone_inst_with_fresh_lists(f, old_i, remap_blk);
            let res_tys: SmallVec<[Type; 2]> = f.inst_results(old_i).map(|v| f.value_type(v)).collect();
            let new_i = f.make_inst(data, &res_tys);
            f.copy_loc(old_i, new_i);
            resolve_args(f, new_i);
            f.map_args(new_i, |v| map_val(&val_map, v));
            f.append_inst(clone_b, new_i);
            let old_res: SmallVec<[Value; 2]> = f.inst_results(old_i).collect();
            let new_res: SmallVec<[Value; 2]> = f.inst_results(new_i).collect();
            for (ov, nv) in old_res.into_iter().zip(new_res) {
                val_map.push((ov, nv));
            }
        }
    }

    // 3. Fold the original `retest`'s terminator to jump unconditionally to `win_f`.
    let win_f_args: SmallVec<[Value; 4]> = f.list(p.win_f.args).iter().map(|&v| f.resolve(v)).collect();
    let win_f_dest = f.block_call(p.win_f.block, &win_f_args);
    f.insts[rterm.index()] = InstData::Jump { dest: win_f_dest };

    // 4. Redirect `true_edges` to `join_t`.
    for &(pt, e) in &p.true_edges {
        edge_mut(f, pt, e as usize).block = join_t;
    }

    // 5. Insert cloned blocks into `f.layout` right after `retest`.
    let mut new_blocks: SmallVec<[Block; 3]> = SmallVec::new();
    new_blocks.push(join_t);
    if let Some(dt_blk) = detour_t {
        new_blocks.push(dt_blk);
    }
    if retest_t != join_t {
        new_blocks.push(retest_t);
    }
    let at = f.layout.iter().position(|&b| b == p.retest).map_or(f.layout.len(), |k| k + 1);
    f.layout.splice(at..at, new_blocks);

    // 6. Rewrite uses in `s_t`'s dominator subtree to the cloned values.
    for &u in &p.region_t_blocks {
        let insts: SmallVec<[Inst; 16]> = SmallVec::from_slice(f.block_insts(u));
        for i in insts {
            let mut hit = false;
            f.for_each_arg(i, |v| hit |= p.def_in_r.contains(&f.resolve(v)));
            if hit {
                if f.inst(i).is_terminator()
                    || f.inst(i).is_call()
                    || matches!(f.inst(i), InstData::Return { .. })
                {
                    clone_lists(f, i);
                }
                resolve_args(f, i);
                f.map_args(i, |v| map_val(&val_map, v));
            }
        }
    }

    // 7. Repair post-reconvergence merge blocks with new block parameters.
    for (m, vals) in &p.merge_needs {
        let mut m_map: SmallVec<[(Value, Value); 4]> = SmallVec::new();
        for &v in vals {
            let np = f.append_block_param(*m, f.value_type(v));
            m_map.push((v, np));
        }
        for &(u, um) in &p.merge_users {
            if um != *m {
                continue;
            }
            let insts: SmallVec<[Inst; 16]> = SmallVec::from_slice(f.block_insts(u));
            for i in insts {
                let mut hit = false;
                f.for_each_arg(i, |v| hit |= vals.contains(&f.resolve(v)));
                if hit {
                    if f.inst(i).is_terminator()
                        || f.inst(i).is_call()
                        || matches!(f.inst(i), InstData::Return { .. })
                    {
                        clone_lists(f, i);
                    }
                    resolve_args(f, i);
                    f.map_args(i, |v| map_val(&m_map, v));
                }
            }
        }
        let t_args: SmallVec<[Value; 4]> = vals.iter().map(|&v| map_val(&val_map, v)).collect();
        for &(qt, qe) in &incoming[m.index()] {
            let q = home_vec[qt.index()];
            let extra = if dt.dominates(s_t, q) { t_args.as_slice() } else { vals.as_slice() };
            append_edge_args(f, qt, qe as usize, extra);
        }
    }

    if incoming.capacity() <= 1 << 16 {
        let _ = THREAD_SCRATCH.try_with(|s| s.borrow_mut().incoming = incoming);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Val, check_refines, run_outcome};
    use forge_ir::{parse::parse_module, verify::verify_module};

    #[test]
    fn hot_mask_pairs_refines_all_bytes_and_respects_profile() {
        for (m1, m2, want_first, want_second, reach, hit, folds) in [
            (64, 1, true, false, 500, 250, true),
            (64, 3, true, false, 250, 63, true),
            (3, 64, false, true, 750, 562, true),
            (3, 64, true, false, 500, 250, false), // nonzero multi-bit
            (64, 65, true, false, 500, 250, false), // overlapping
            (64, 1, true, false, 249, 125, false),
            (64, 1, true, false, 751, 376, false),
            (64, 1, true, false, 500, 124, false),
            (64, 1, true, false, 500, 376, false),
            (64, 1, true, false, 950, 475, false),
            (64, 1, true, false, crate::pgo::PGO_COUNT_UNKNOWN, 250, false),
            (64, 1, true, false, 500, crate::pgo::PGO_COUNT_UNKNOWN, false),
            (64, 1, false, false, 500, 250, false),
        ] {
            let (a, b) = if want_first { ("block1", "block3") } else { ("block3", "block1") };
            let (c, d) = if want_second { ("block2", "block3") } else { ("block3", "block2") };
            let src = format!(r#"
func @f(i8) -> i8 export {{
block0(x: i8):
  m0 = iconst.i8 {m1}
  flag0 = band x, m0
  brif flag0, {a}, {b}
block1:
  m1 = iconst.i8 {m2}
  flag1 = band x, m1
  brif flag1, {c}, {d}
block2:
  yes = iconst.i8 7
  return yes
block3:
  no = iconst.i8 3
  return no
}}
"#);
            let before = parse_module(&src).unwrap();
            let mut m = before.clone();
            m.decls.x86_64 = true;
            let id = m.decls.func_by_name("f").unwrap();
            let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
            let f = m.bodies[id.index()].as_mut().unwrap();
            f.pgo_entry_count = Some(1000);
            f.pgo_block_counts = vec![0; f.blocks.len()];
            // Textual block order can differ from IDs assigned on forward
            // references; counts are indexed by the actual Block::index().
            for (&block, count) in f.layout.iter().zip([1000, reach, hit, 1000u64.saturating_sub(hit)]) {
                f.pgo_block_counts[block.index()] = count;
            }
            // Preserve the original branch-chain order chosen by layout.
            // Unknown-count negative cases retain their sentinels.
            if reach != crate::pgo::PGO_COUNT_UNKNOWN && hit != crate::pgo::PGO_COUNT_UNKNOWN {
                crate::layout::layout(f, Some(cx.decls));
            }
            let old_order = f.emit_order.clone();
            assert_eq!(hot_mask_pairs(f, &cx), folds, "{f}");
            if folds {
                assert_eq!(f.emit_order, old_order.into_iter().filter(|b| f.layout.contains(b)).collect::<Vec<_>>());
            }
            verify_module(&m).unwrap();
            for x in 0..=255u8 {
                let args = [Val::i8(x as i8)];
                check_refines(&run_outcome(&before, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
            }
        }
    }

    #[test]
    fn hot_mask_pairs_rejects_memory_fed_or_live_flags_and_stack_arguments() {
        let body = r#"
  k0 = iconst.i8 64
  q0 = band x, k0
  brif q0, block1, block3
block1:
  k1 = iconst.i8 1
  q1 = band x, k1
  brif q1, block3, block2
block2:
  HIT
block3:
  no = iconst.i8 3
  return no
}
"#;
        for (sig, entry, hit) in [
            ("i64", "block0(p: i64):\n  x = load.i8 notrap p", "yes = iconst.i8 7\n  return yes"),
            ("i8", "block0(x: i8):", "return x"),
            ("i64, i64, i64, i64, i8", "block0(a: i64, b: i64, c: i64, d: i64, x: i8):", "yes = iconst.i8 7\n  return yes"),
        ] {
            let src = format!("func @f({sig}) -> i8 export {{\n{entry}{}", body.replace("HIT", hit));
            let mut m = parse_module(&src).unwrap();
            m.decls.x86_64 = true;
            let id = m.decls.func_by_name("f").unwrap();
            let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
            let f = m.bodies[id.index()].as_mut().unwrap();
            f.pgo_entry_count = Some(1000);
            f.pgo_block_counts = vec![0; f.blocks.len()];
            for (&block, count) in f.layout.iter().zip([1000, 500, 250, 750]) {
                f.pgo_block_counts[block.index()] = count;
            }
            crate::layout::layout(f, Some(cx.decls));
            assert!(!hot_mask_pairs(f, &cx), "{f}");
            verify_module(&m).unwrap();
        }
    }

    fn check_hot_mask_pairs_skipped_block(edit: impl FnOnce(&str) -> String, folds: bool) {
        // The control case satisfies the ABI, use-count, profile, mask,
        // dominance, and edge-argument requirements. Each variant changes
        // only one of the skipped-block safety requirements.
        let src = r#"
func @f(i8, i8, i8, i64) -> i8 export {
block0(x: i8, yes: i8, no: i8, p: i64):
  k0 = iconst.i8 64
  q0 = band x, k0
  brif q0, block1, block3(no)
block1:
  k1 = iconst.i8 1
  q1 = band x, k1
  brif q1, block3(no), block2(yes)
block2(result: i8):
  return result
block3(miss: i8):
  return miss
}
"#;
        let mut m = parse_module(&edit(src)).unwrap();
        verify_module(&m).unwrap();
        m.decls.x86_64 = true;
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        let f = m.bodies[id.index()].as_mut().unwrap();
        f.pgo_entry_count = Some(1000);
        f.pgo_block_counts = vec![0; f.blocks.len()];
        for (&block, count) in f.layout.iter().zip([1000, 500, 250, 750]) {
            f.pgo_block_counts[block.index()] = count;
        }
        let old_layout = f.layout.clone();
        assert_eq!(hot_mask_pairs(f, &cx), folds, "{f}");
        if !folds {
            assert_eq!(f.layout, old_layout, "{f}");
        }
        verify_module(&m).unwrap();
    }

    #[test]
    fn hot_mask_pairs_fuses_safe_skipped_block_with_args() {
        check_hot_mask_pairs_skipped_block(str::to_string, true);
    }

    #[test]
    fn hot_mask_pairs_rejects_side_effect_in_skipped_block() {
        check_hot_mask_pairs_skipped_block(|src| src.replace("  brif q1,", "  store volatile q1, p\n  brif q1,"), false);
    }

    #[test]
    fn hot_mask_pairs_rejects_different_miss_args() {
        check_hot_mask_pairs_skipped_block(|src| src.replace("block3(no), block2(yes)", "block3(yes), block2(yes)"), false);
    }

    #[test]
    fn hot_mask_pairs_rejects_nonconstant_live_out() {
        check_hot_mask_pairs_skipped_block(|src| src.replace("return result", "return q1"), false);
    }

    #[test]
    fn hot_mask_pairs_rejects_local_hit_arg() {
        // A local constant would otherwise be movable, but the hit
        // edge must not directly reference a value in the skipped block.
        check_hot_mask_pairs_skipped_block(|src| src.replace("block2(yes)", "block2(k1)"), false);
    }

    #[test]
    fn late_path_folds_mask_implications_without_dropping_computations() {
        for (guard_mask, query_mask, invert, folds) in [
            (7, 3, false, true), (3, 7, true, true),
            (3, 4, false, false), (3, 7, false, false),
        ] {
            // False guard means all bits zero; true guard means one set.
            let (yes, no) = if invert { ("block1", "block4") } else { ("block4", "block1") };
            let src = format!(r#"
func @f(i8, i8, i8) -> i8 export {{
block0(x: i8, y: i8, z: i8):
  gk = iconst.i8 {guard_mask}
  g = band x, gk
  brif g, {yes}, {no}
block1:
  sum = iadd y, z
  qk = iconst.i8 {query_mask}
  q = band x, qk
  brif q, block2(sum), block3(sum)
block2(n: i8):
  k = iconst.i8 5
  r = iadd n, k
  return r
block3(n3: i8):
  return n3
block4:
  return x
}}
"#);
            let before = parse_module(&src).unwrap();
            let mut m = before.clone();
            m.decls.x86_64 = true;
            let id = m.decls.func_by_name("f").unwrap();
            let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
            let f = m.bodies[id.index()].as_mut().unwrap();
            assert_eq!(late_path_tests(f, &cx), folds, "{f}");
            verify_module(&m).unwrap();
            for x in 0..=255u8 {
                let args = [Val::i8(x as i8), Val::i8(49), Val::i8(-19)];
                check_refines(&run_outcome(&before, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
            }
        }
    }

    #[test]
    fn late_path_folds_if_converted_mask_test() {
        let src = r#"
func @f(i8, i8, i8) -> i8 export {
block0(x: i8, y: i8, z: i8):
  m = iconst.i8 3
  g = band x, m
  brif g, block1, block2
block1:
  m2 = iconst.i8 7
  q = band x, m2
  a = iadd y, z
  b = isub y, z
  r = select q, a, b
  return r
block2:
  return x
}
"#;
        let before = parse_module(src).unwrap();
        let mut m = before.clone();
        m.decls.x86_64 = true;
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        let f = m.bodies[id.index()].as_mut().unwrap();
        assert!(late_path_tests(f, &cx), "{f}");
        verify_module(&m).unwrap();
        for x in 0..=255u8 {
            let args = [Val::i8(x as i8), Val::i8(49), Val::i8(-19)];
            check_refines(&run_outcome(&before, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
        }
    }

    #[test]
    fn late_path_switch_set_folds_only_uniform_outcomes() {
        for (cc, k, folded) in [("ult", 10, true), ("eq", 3, false), ("eq", 11, true)] {
            let src = format!(r#"
func @f(i8, i8, i8) -> i8 export {{
block0(x: i8, y: i8, z: i8):
  switch x, block4 [3: block1, 7: block1, 260: block1]
block1:
  sum = iadd y, z
  k = iconst.i8 {k}
  q = icmp {cc} x, k
  brif q, block2(sum), block3(sum)
block2(n: i8):
  return n
block3(n3: i8):
  k3 = iconst.i8 5
  r = iadd n3, k3
  return r
block4:
  return x
}}
"#);
            let before = parse_module(&src).unwrap();
            let mut m = before.clone();
            m.decls.x86_64 = true;
            let id = m.decls.func_by_name("f").unwrap();
            let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
            let f = m.bodies[id.index()].as_mut().unwrap();
            assert_eq!(late_path_tests(f, &cx), folded, "{f}");
            verify_module(&m).unwrap();
            for x in 0..=255u8 {
                let args = [Val::i8(x as i8), Val::i8(49), Val::i8(-19)];
                check_refines(&run_outcome(&before, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
            }
        }
    }

    /// Every way a terminator above can decide a test, with the test in a
    /// block of its own branch: the queries with no such terminator are
    /// dropped before the dominator tree is built.
    #[test]
    fn late_path_tests_follow_every_value_a_test_depends_on() {
        let branch = |test: &str| format!("{test}\n  brif g, block1, block4");
        for (guard, query, folds) in [
            // The condition itself, and the operands in both orders.
            (branch("g = icmp ult x, y"), "q = icmp ult x, y", true),
            (branch("g = icmp ult x, y"), "q = icmp ugt y, x", true),
            (branch("g = icmp ult x, y"), "q = icmp uge x, y", true),
            (branch("g = icmp ult x, y"), "", true),
            // A constant on either side, and the value as its own test.
            (branch("k = iconst.i32 5\n  g = icmp ult x, k"), "k1 = iconst.i32 9\n  q = icmp ugt k1, x", true),
            (branch("k = iconst.i32 5\n  g = icmp ugt k, x"), "k1 = iconst.i32 9\n  q = icmp ult x, k1", true),
            (branch("g = bor x, y"), "k1 = iconst.i32 0\n  q = icmp eq g, k1", true),
            // A narrow value known, its zero extension tested.
            (branch("k = iconst.i32 5\n  g = icmp ult x, k"), "w = uext.i64 x\n  k1 = iconst.i64 9\n  q = icmp ult w, k1", true),
            ("switch x, block4 [3: block1, 4: block1]".to_string(), "w = uext.i64 x\n  k1 = iconst.i64 9\n  q = icmp ult w, k1", true),
            ("switch x, block4 [3: block1, 4: block1]".to_string(), "k1 = iconst.i32 9\n  q = icmp ult x, k1", true),
            // Masks of the same word.
            (branch("k = iconst.i32 7\n  g = band k, x"), "k1 = iconst.i32 15\n  q = band x, k1", true),
            (branch("k = iconst.i32 7\n  m = band x, k\n  z = iconst.i32 0\n  g = icmp ne m, z"), "k1 = iconst.i32 15\n  q = band x, k1", true),
            // Another value, or a test that says nothing.
            (branch("g = icmp ult x, y"), "k1 = iconst.i32 9\n  q = icmp ult z0, k1", false),
            (branch("k = iconst.i32 9\n  g = icmp ult x, k"), "k1 = iconst.i32 5\n  q = icmp ult x, k1", false),
            (branch("k = iconst.i32 7\n  g = band x, k"), "k1 = iconst.i32 7\n  q = band y, k1", false),
        ] {
            let q = if query.is_empty() { "g" } else { "q" };
            // The block that tests again may test the same value in its own
            // branch, as another block does: neither is above the query.
            for own in ["jump block2".to_string(), format!("brif {q}, block2, block4")] {
                for other in ["jump block4", "brif q3, block3, block4"] {
                    let src = format!(
                        "func @f(i32, i32, i32) -> i32 export {{
block0(x: i32, y: i32, z0: i32):
  {guard}
block1:
  {query}
  a = iadd y, z0
  b = isub y, z0
  r = select {q}, a, b
  {own}
block2:
  return r
block3:
  return z0
block4:
  k3 = iconst.i32 77
  q3 = icmp eq x, k3
  jump block5
block5:
  c3 = iadd x, y
  {}
block6:
  return c3
}}
",
                        other.replace("block4", "block6")
                    );
                    let before = parse_module(&src).unwrap();
                    verify_module(&before).unwrap();
                    let mut m = before.clone();
                    m.decls.x86_64 = true;
                    let id = m.decls.func_by_name("f").unwrap();
                    let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
                    let f = m.bodies[id.index()].as_mut().unwrap();
                    late_path_tests(f, &cx);
                    let left = f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Select { .. })).count();
                    assert_eq!(left, usize::from(!folds), "{src}\n{f}");
                    verify_module(&m).unwrap();
                    for x in [0u32, 1, 3, 4, 5, 8, 9, 16, 77, u32::MAX] {
                        for y in [0u32, 4, 5, u32::MAX] {
                            let args = [Val::i32(x as i32), Val::i32(y as i32), Val::i32(6)];
                            check_refines(&run_outcome(&before, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn queries_that_only_their_own_block_could_decide_are_dropped() {
        let m = parse_module(
            "func @f(i32, i32) -> i32 export {
block0(x: i32, y: i32):
  k = iconst.i32 5
  g = icmp ult x, k
  brif g, block1, block2
block1:
  q = icmp eq y, k
  brif q, block2, block3
block2:
  r = icmp ugt x, k
  brif r, block3, block4
block3:
  return x
block4:
  return y
}
",
        )
        .unwrap();
        let f = m.bodies.iter().flatten().next().unwrap();
        let cond = |b: usize| match *f.inst(f.terminator(f.layout[b]).unwrap()) {
            InstData::Brif { cond, .. } => (f.layout[b], cond),
            _ => unreachable!(),
        };
        // `y` is only tested in block1; `x` in block0 and block2.
        let mut queries = vec![cond(0), cond(1), cond(2)];
        keep_guarded(f, &mut queries, |&q| q);
        assert_eq!(queries, [cond(0), cond(2)]);
    }

    /// The range that a test of `x - k`, or of a zero-extended `x`, leaves
    /// for `x` decides later tests of `x`: those queries stay.
    #[test]
    fn queries_that_a_shifted_or_widened_range_decides_stay() {
        for (guard, query) in [
            ("k = iconst.i32 10\n  s = isub x, k\n  c = iconst.i32 5\n  g = icmp ult s, c", "c2 = iconst.i32 20\n  q = icmp ult x, c2"),
            ("w = uext.i64 x\n  c = iconst.i64 15\n  g = icmp ult w, c", "c2 = iconst.i32 20\n  q = icmp ult x, c2"),
            ("c = iconst.i32 15\n  g = icmp ult x, c", "w = uext.i64 x\n  c2 = iconst.i64 20\n  q = icmp ult w, c2"),
        ] {
            let src = format!(
                "func @f(i32) -> i32 export {{\nblock0(x: i32):\n  {guard}\n  brif g, block1, block3\nblock1:\n  {query}\n  brif q, block2, block3\nblock2:\n  one = iconst.i32 1\n  return one\nblock3:\n  return x\n}}\n"
            );
            let m = parse_module(&src).unwrap_or_else(|e| panic!("{e:?}\n{src}"));
            let f = m.bodies.iter().flatten().next().unwrap();
            let InstData::Brif { cond, .. } = *f.inst(f.terminator(f.layout[1]).unwrap()) else { unreachable!() };
            let mut queries = vec![(f.layout[1], cond)];
            keep_guarded(f, &mut queries, |&q| q);
            assert_eq!(queries.len(), 1, "{src}");
            let InstData::Brif { cond: g, .. } = *f.inst(f.terminator(f.layout[0]).unwrap()) else { unreachable!() };
            let InstData::Icmp { cc, args: [a, b] } = *f.inst(f.value_inst(cond).unwrap()) else { unreachable!() };
            assert_eq!(EdgeTest::compare(f, cc, a, b).under(f, g, true), Some(true), "{src}");
        }
    }

    #[test]
    fn readonly_bounds_on_all_join_edges_eliminate_widened_recheck() {
        let src = r#"
data @bounds local rodata align 4 = "\08\00\00\00\0d\00\00\00"
func @f(i64, i8, i32, i64) -> i64 export {
block0(ptr: i64, route: i8, a: i32, b: i64):
  brif route, block1, block2
block1:
  len1 = load.i32 readonly notrap ptr
  g1 = icmp ult a, len1
  aw = uext.i64 a
  brif g1, block3(aw), block5
block2:
  len2 = load.i32 readonly notrap ptr
  lw2 = uext.i64 len2
  g2 = icmp ule lw2, b
  brif g2, block5, block3(b)
block3(idx: i64):
  len3 = load.i32 readonly notrap ptr
  lw3 = uext.i64 len3
  g3 = icmp ult idx, lw3
  brif g3, block4, block5
block4:
  return idx
block5:
  fail = iconst.i64 100
  return fail
}
"#;
        for (first, replacement, expected) in [
            ("len3 = load.i32 readonly notrap ptr", "len3 = load.i32 readonly notrap ptr", true),
            ("len3 = load.i32 readonly notrap ptr", "len3 = load.i32 readonly notrap ptr+4", false),
            ("len3 = load.i32 readonly notrap ptr", "len3 = load.i32 notrap ptr", false),
            ("len3 = load.i32 readonly notrap ptr", "len3 = load.i32 readonly ptr", false),
            ("len3 = load.i32 readonly notrap ptr", "len3 = load.i32 readonly notrap volatile ptr", false),
            ("g2 = icmp ule lw2, b", "g2 = icmp ult lw2, b", false),
            ("g1 = icmp ult a, len1", "g1 = icmp slt a, len1", false),
            ("brif g1, block3(aw), block5", "brif g1, block3(aw), block3(aw)", false),
            ("brif g1, block3(aw), block5", "brif g1, block6, block5\nblock6:\n  jump block3(aw)", true),
            ("brif g2, block5, block3(b)", "brif g2, block5, block7\nblock7:\n  jump block3(b)", true),
        ] {
            let before = parse_module(&src.replace(first, replacement)).unwrap();
            verify_module(&before).unwrap();
            let mut m = before.clone();
            let id = m.decls.func_by_name("f").unwrap();
            assert_eq!(redundant_join_bounds(m.bodies[id.index()].as_mut().unwrap()), expected, "{replacement}");
            verify_module(&m).unwrap();
            let data = before.decls.data_by_name("bounds").unwrap();
            for route in [0, 1] {
                for idx in [0, 7, 8, 12, 13, u32::MAX] {
                    let mut a = forge_interp::Interpreter::new(&before);
                    let mut b = forge_interp::Interpreter::new(&m);
                    let input = [Val::u64(a.symbol_addr(Symbol::Data(data))), Val::i8(route), Val::i32(idx as i32), Val::u64(idx.into())];
                    let other = [Val::u64(b.symbol_addr(Symbol::Data(data))), Val::i8(route), Val::i32(idx as i32), Val::u64(idx.into())];
                    assert_eq!(a.call(id, &input).unwrap(), b.call(id, &other).unwrap());
                }
            }
        }
    }

    #[test]
    fn threads_only_the_edge_whose_comparison_proves_the_parameter_guard() {
        for (guard, target) in [("ugt len, i", Some(0)), ("ule len, i", Some(1)), ("sgt len, i", None)] {
            let src = format!(r#"
func @f(i8, i8, i8) -> i8 export {{
block0(i: i8, len: i8, other: i8):
  guard = icmp {guard}
  brif guard, block1(i, len), block1(other, len)
block1(index: i8, length: i8):
  in_bounds = icmp ult index, length
  brif in_bounds, block2(index), block3
block2(value: i8):
  return value
block3:
  result = iconst.i8 42
  return result
}}
"#);
            let before = parse_module(&src).unwrap();
            let mut m = before.clone();
            let id = m.decls.func_by_name("f").unwrap();
            let f = m.bodies[id.index()].as_mut().unwrap();
            let &[entry, merge, ok, fail] = f.layout.as_slice() else { panic!("{f}") };
            assert_eq!(jump_thread(f), target.is_some(), "{f}");
            let term = f.terminator(entry).unwrap();
            assert_eq!(edge(f, term, 0).block, target.map_or(merge, |t| [ok, fail][t]));
            assert_eq!(edge(f, term, 1).block, merge);
            verify_guards(&before, &m, id);
        }
    }

    #[test]
    fn threads_parameter_bounds_with_a_dominating_length_guard() {
        for (guard, index, thread) in [
            ("brif len, block1, block2", 0, true),
            ("brif len, block1, block2", 1, false),
            ("brif sufficient, block1, block2", 3, true),
            ("brif sufficient, block1, block2", 4, false),
        ] {
            let src = format!(r#"
func @f(i8, i8, i8) -> i8 export {{
block0(i: i8, len: i8, other: i8):
  fixed = iconst.i8 {index}
  four = iconst.i8 4
  sufficient = icmp uge len, four
  {guard}
block1:
  jump block3(fixed, len)
block2:
  jump block3(i, other)
block3(index: i8, length: i8):
  in_bounds = icmp ult index, length
  brif in_bounds, block4(index), block5
block4(value: i8):
  return value
block5:
  result = iconst.i8 42
  return result
}}
"#);
            let before = parse_module(&src).unwrap();
            let mut m = before.clone();
            let id = m.decls.func_by_name("f").unwrap();
            let f = m.bodies[id.index()].as_mut().unwrap();
            let (nonempty, merge, ok) = (f.layout[1], f.layout[3], f.layout[4]);
            assert_eq!(jump_thread(f), thread, "{f}");
            let term = f.terminator(nonempty).unwrap();
            assert_eq!(edge(f, term, 0).block, if thread { ok } else { merge });
            verify_guards(&before, &m, id);
        }
    }

    #[test]
    fn guard_from_one_side_of_a_join_cannot_thread_the_join() {
        let before = parse_module(r#"
func @f(i8, i8, i8) -> i8 export {
block0(i: i8, len: i8, other: i8):
  brif other, block1, block2
block1:
  guard = icmp ult i, len
  brif guard, block3, block4
block2:
  jump block3
block3:
  jump block5(i, len)
block4:
  jump block5(other, len)
block5(index: i8, length: i8):
  in_bounds = icmp ult index, length
  brif in_bounds, block6(index), block7
block6(value: i8):
  return value
block7:
  result = iconst.i8 42
  return result
}
"#).unwrap();
        let mut m = before.clone();
        let id = m.decls.func_by_name("f").unwrap();
        assert!(!jump_thread(m.bodies[id.index()].as_mut().unwrap()));
        verify_guards(&before, &m, id);
    }

    fn verify_guards(before: &Module, after: &Module, id: FuncId) {
        verify_module(after).unwrap();
        for i in [0, 1, 3, 4, 127, -128, -1] {
            for len in [0, 1, 3, 4, 127, -128, -1] {
                for other in [0, 1, -1] {
                    let args = [Val::i8(i), Val::i8(len), Val::i8(other)];
                    let org = run_outcome(before, id, &args, 100);
                    let opt = run_outcome(after, id, &args, 100);
                    check_refines(&org, &opt).unwrap();
                }
            }
        }
    }

    #[test]
    fn known_tag_bits_bypass_only_decided_edges() {
        for (op, mask, test, target) in [
            ("bor", 1, "brif tag, block2(tag), block3", Some(2)),
            ("band", 254, "brif tag, block2(tag), block3", None),
            ("bor", 1, "switch tag, block2(tag) [0: block3, 2: block3]", Some(2)),
            ("bor", 1, "switch tag, block2(tag) [0: block3, 3: block3]", None),
        ] {
            let src = format!(r#"
func @f(i8, i8) -> i8 export {{
block0(path: i8, raw: i8):
  mask = iconst.i8 {mask}
  bits = {op} raw, mask
  brif path, block1(bits), block1(raw)
block1(tag: i8):
  doubled = iadd tag, tag
  {test}
block2(result: i8):
  return result
block3: cold
  return doubled
}}
"#);
            let orig = parse_module(&src).unwrap();
            let mut m = orig.clone();
            let id = m.decls.func_by_name("f").unwrap();
            let f = m.bodies[id.index()].as_mut().unwrap();
            assert_eq!(jump_thread(f), target.is_some(), "{src}");
            let head = f.terminator(f.layout[0]).unwrap();
            assert_eq!(edge(f, head, 0).block, Block::new(target.unwrap_or(1)));
            assert_eq!(edge(f, head, 1).block, Block::new(1));
            // The cold successor still needs the original sum. It receives
            // no new edge, so no copy or additional parameters are needed.
            assert_eq!(f.block_insts(Block::new(3)).len(), 1);
            assert!(f.block_params(Block::new(3)).is_empty());
            verify_module(&m).unwrap();
            for raw in 0..=255 {
                for path in [0, 1] {
                    let args = [Val::i8(path), Val::new(Type::I8, raw)];
                    check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
                }
            }
        }
    }

    #[test]
    fn threaded_constants_precede_an_invoke_and_the_pad_still_catches() {
        let orig = parse_module(r#"
unwind
decl @__forge_test_throw(i64) import
func @maybe(i64) local {
block0(ex: i64):
  brif ex, block1, block2
block1:
  call @__forge_test_throw(ex)
  trap 1
block2:
  return
}
func @f(i64, i64) -> i64 export {
block0(ex: i64, raw: i64):
  one = iconst.i64 1
  tagged = bor raw, one
  call @maybe(ex)
  invoke block1(tagged), unwind block4
block1(tag: i64):
  k = iconst.i64 93
  brif tag, block2(k), block3
block2(v: i64):
  return v
block3:
  return raw
block4: cold
  exception = landingpad
  return exception
}
"#).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let f = m.bodies[id.index()].as_mut().unwrap();
        let invoke = f.terminator(f.layout[0]).unwrap();
        let pad = edge(f, invoke, 1);
        let dispatch = edge(f, invoke, 0).block;
        let taken = edge(f, f.terminator(dispatch).unwrap(), 0).block;
        assert!(jump_thread(f));
        assert_eq!(edge(f, invoke, 0).block, taken);
        assert_eq!(edge(f, invoke, 1), pad);
        assert!(!forge_ir::unwind::has_invoke_tail(f));
        verify_module(&m).unwrap();
        for ex in [0, 71] {
            let args = [Val::i64(ex), Val::i64(2)];
            check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
        }
    }

    #[test]
    fn cloned_body_introduces_first_param_use_in_successor() {
        // Only block3 uses the sum. Its copy in block2 needs block1's second
        // parameter even though block2 originally used neither value.
        let src = r#"
func @f(i8, i64) -> i64 export {
block0(v0: i8, v1: i64):
  v2 = iconst.i8 1
  brif v0, block1(v2, v1), block1(v0, v1)
block1(v3: i8, v4: i64):
  v5 = iadd v4, v4
  brif v3, block2, block4
block2:
  jump block3
block3:
  return v5
block4:
  return v1
}
"#;
        let orig = parse_module(src).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let f = m.bodies[id.index()].as_mut().unwrap();
        assert!(jump_thread(f));
        assert_eq!(f.block_params(Block::new(2)).len(), 1);
        verify_module(&m).unwrap();
        for cond in [0, 1] {
            let args = [Val::new(Type::I8, cond), Val::i64(13)];
            check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
        }
    }

    #[test]
    fn dup_correlated_join_specializes_string_push_ascii_fast_path() {
        let src = r#"
decl @do_reserve(i64, i64, i64) import
func @f(i32, i64, i64) -> i64 export {
block0(ch: i32, len: i64, cap: i64):
  k128 = iconst.i32 128
  is_ascii = icmp ult ch, k128
  k1 = iconst.i64 1
  brif is_ascii, block2(k1), block1
block1:
  k2 = iconst.i64 2
  jump block2(k2)
block2(utf8_len: i64):
  avail = isub cap, len
  need = icmp ugt utf8_len, avail
  brif need, block3, block4
block3: cold
  call @do_reserve(len, cap, utf8_len)
  jump block4
block4:
  brif is_ascii, block5, block6
block5:
  k10 = iconst.i64 10
  jump block7(k10)
block6:
  k20 = iconst.i64 20
  jump block7(k20)
block7(tag: i64):
  new_len = iadd len, utf8_len
  res = iadd new_len, tag
  return res
}
"#;
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        assert!(crate::run_pass("jump_thread", m.bodies[id.index()].as_mut().unwrap(), &cx));
        crate::run_passes(&["cfg_simplify", "dce"], m.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&m).unwrap();
        let ir = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
        // Second `brif is_ascii` is eliminated, and ASCII `(cap - len) < 1` folded to `icmp eq`.
        assert_eq!(ir.matches("brif ").count(), 3, "expected only is_ascii + 2 reserve brifs:\n{ir}");
        assert!(ir.contains("icmp eq"), "expected (cap - len) < 1 -> cap == len:\n{ir}");
        for ch in [0i32, 65, 127, 128, 200] {
            for len in [0i64, 5, 10] {
                // Keep cap >= len + 2 so the imported @do_reserve is not invoked in interpreter;
                // also test len > cap (wrapping!) where avail = cap - len wraps to huge unsigned.
                for cap in [len + 2, len + 5, 0] {
                    if cap >= len && cap - len < if ch < 128 { 1 } else { 2 } {
                        continue;
                    }
                    let args = [Val::i32(ch), Val::i64(len), Val::i64(cap)];
                    check_refines(&run_outcome(&orig, id, &args, 200), &run_outcome(&m, id, &args, 200)).unwrap();
                }
            }
        }
    }

    #[test]
    fn dup_correlated_join_rejects_loop_header_and_hot_side_effecting_call() {
        // Negative 1: join is a loop header -> must not duplicate.
        let loop_join = parse_module(r#"
func @f(i8, i64) -> i64 export {
block0(c: i8, n: i64):
  k1 = iconst.i64 1
  brif c, block1(n), block2
block2:
  n2 = iadd n, k1
  jump block1(n2)
block1(i: i64):
  j = isub i, k1
  brif j, block1(j), block3
block3:
  brif c, block4, block5
block4:
  return i
block5:
  return j
}
"#).unwrap();
        let mut m = loop_join.clone();
        let id = m.decls.func_by_name("f").unwrap();
        assert!(!dup_correlated_join(m.bodies[id.index()].as_mut().unwrap()));
        verify_module(&m).unwrap();

        // Negative 2: non-cold call directly inside `join` -> must not duplicate.
        let hot_call = parse_module(r#"
decl @effect(i64) import
func @f(i8, i64) -> i64 export {
block0(c: i8, x: i64):
  k1 = iconst.i64 1
  k2 = iconst.i64 2
  brif c, block1(k1), block1(k2)
block1(v: i64):
  call @effect(v)
  brif c, block2, block3
block2:
  r1 = iadd x, v
  return r1
block3:
  r2 = isub x, v
  return r2
}
"#).unwrap();
        let mut m2 = hot_call.clone();
        let id2 = m2.decls.func_by_name("f").unwrap();
        assert!(!dup_correlated_join(m2.bodies[id2.index()].as_mut().unwrap()));
        verify_module(&m2).unwrap();
    }

    #[test]
    fn correlated_eq_and_uext_guards_thread_across_joins_soundly() {
        // Consecutive `if c == '<' && d < max` followed by `if c == '<'` (with param `d`):
        // false edge of first `c == '<'` must thread past the second `c == '<'`.
        let src = r#"
func @f(i32, i64, i64) -> i64 export {
block0(c: i32, d: i64, max: i64):
  lt = iconst.i32 60
  is_lt = icmp eq c, lt
  brif is_lt, block1, block3(d)
block1:
  ok = icmp ult d, max
  brif ok, block2, block3(d)
block2:
  one = iconst.i64 1
  d1 = iadd d, one
  jump block3(d1)
block3(d_cur: i64):
  brif is_lt, block4, block5
block4:
  ten = iconst.i64 10
  r1 = iadd d_cur, ten
  return r1
block5:
  return d_cur
}
"#;
        let orig = parse_module(src).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let f = m.bodies[id.index()].as_mut().unwrap();
        assert!(jump_thread(f));
        // block3 must be completely eliminated because all 3 incoming edges know `is_lt`.
        assert_eq!(f.layout.len(), 5, "{}", forge_ir::print::function_to_string(f, Some(&m.decls)));
        verify_module(&m).unwrap();
        for c in [59i32, 60, 62] {
            for d in [0i64, 1, 5] {
                for max in [0i64, 2, 5] {
                    let args = [Val::i32(c), Val::i64(d), Val::i64(max)];
                    check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
                }
            }
        }

        // Uext guard: `b: i8 < 128` proves `uext.i32(b) < 128` (positive),
        // while signed `b: i8 slt 0` must NOT prove `uext.i32(b) slt 0` (negative!).
        for (guard_cc, query_cc, bound, should_thread) in [
            ("ult", "ult", 128u32, true),
            ("ult", "ne", u32::MAX, true),
            ("slt", "slt", 0u32, false),
        ] {
            let usrc = format!(r#"
func @f(i8, i32) -> i32 export {{
block0(b: i8, other: i32):
  k = iconst.i8 {gk}
  g = icmp {guard_cc} b, k
  brif g, block1, block2
block1:
  ext = uext.i32 b
  jump block3(ext)
block2:
  jump block3(other)
block3(v: i32):
  lim = iconst.i32 {bound}
  q = icmp {query_cc} v, lim
  brif q, block4, block5
block4:
  return v
block5:
  z = iconst.i32 0
  return z
}}
"#, gk = if guard_cc == "slt" { 0 } else { 128 });
            let uorig = parse_module(&usrc).unwrap();
            let mut um = uorig.clone();
            let uid = um.decls.func_by_name("f").unwrap();
            assert_eq!(jump_thread(um.bodies[uid.index()].as_mut().unwrap()), should_thread, "{usrc}");
            verify_module(&um).unwrap();
            for b in [0u128, 1, 127, 128, 255] {
                for other in [0u128, 127, 128, u32::MAX as u128] {
                    let args = [Val::new(Type::I8, b), Val::new(Type::I32, other)];
                    check_refines(&run_outcome(&uorig, uid, &args, 100), &run_outcome(&um, uid, &args, 100)).unwrap();
                }
            }
        }
    }

    #[test]
    fn fold_param_compares_folds_dominated_option_char_none_check_and_respects_none_edge() {
        // Positive: zip(a.chars(), b.chars()) — param `ch` of block3 is always <= 255,
        // tested against 0xffffffff in downstream block4.
        let pos = parse_module(r#"
func @f(i8, i8, i8) -> i32 export {
block0(sel: i8, a: i8, b: i8):
  brif sel, block1, block2
block1:
  ea = uext.i32 a
  jump block3(ea)
block2:
  eb = uext.i32 b
  jump block3(eb)
block3(ch: i32):
  jump block4(sel)
block4(s2: i8):
  none = iconst.i32 4294967295
  is_some = icmp ne ch, none
  brif is_some, block5, block6
block5:
  return ch
block6:
  z = iconst.i32 0
  return z
}
"#).unwrap();
        let mut m = pos.clone();
        let id = m.decls.func_by_name("f").unwrap();
        assert!(fold_param_compares(m.bodies[id.index()].as_mut().unwrap()));
        verify_module(&m).unwrap();
        for sel in [0i8, 1] {
            for a in [0u128, 65, 255] {
                for b in [0u128, 128, 255] {
                    let args = [Val::i8(sel), Val::new(Type::I8, a), Val::new(Type::I8, b)];
                    check_refines(&run_outcome(&pos, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
                }
            }
        }

        // Negative: one incoming edge actually passes 0xffffffff -> must NOT fold!
        let neg = parse_module(r#"
func @f(i8, i8) -> i32 export {
block0(sel: i8, a: i8):
  brif sel, block1, block2
block1:
  ea = uext.i32 a
  jump block3(ea)
block2:
  n = iconst.i32 4294967295
  jump block3(n)
block3(ch: i32):
  jump block4(sel)
block4(s2: i8):
  none = iconst.i32 4294967295
  is_some = icmp ne ch, none
  brif is_some, block5, block6
block5:
  return ch
block6:
  z = iconst.i32 0
  return z
}
"#).unwrap();
        let mut m2 = neg.clone();
        let id2 = m2.decls.func_by_name("f").unwrap();
        assert!(!fold_param_compares(m2.bodies[id2.index()].as_mut().unwrap()));
        verify_module(&m2).unwrap();
    }

    #[test]
    fn merge_range_checks_folds_signed_branch_chain_with_nonneg_bound() {
        use forge_interp::{check_refines, run_outcome};
        // Positive 1: `n = uext.i64 w32` statically non-negative, branch chain `x >= 0` then `x < n`.
        let pos1 = parse_module(r#"
func @f(i64, i32) -> i64 export {
block0(x: i64, w32: i32):
  n = uext.i64 w32
  z = iconst.i64 0
  c1 = icmp sge x, z
  brif c1, block1, block3
block1:
  c2 = icmp slt x, n
  brif c2, block2, block3
block2:
  k1 = iconst.i64 1
  return k1
block3:
  k0 = iconst.i64 0
  return k0
}
"#).unwrap();
        verify_module(&pos1).unwrap();
        let mut m1 = pos1.clone();
        let id1 = m1.decls.func_by_name("f").unwrap();
        assert!(merge_range_checks(m1.bodies[id1.index()].as_mut().unwrap()));
        verify_module(&m1).unwrap();
        let ir1 = forge_ir::print::function_to_string(m1.body(id1).unwrap(), Some(&m1.decls));
        assert_eq!(ir1.matches("brif ").count(), 1, "{ir1}");
        assert!(ir1.contains("icmp ult"), "{ir1}");
        for x in [i64::MIN, -1, 0, 1, 4, 5, i64::MAX] {
            for w in [0u32, 1, 5] {
                let args = [Val::i64(x), Val::new(Type::I32, w as u128)];
                check_refines(&run_outcome(&pos1, id1, &args, 100), &run_outcome(&m1, id1, &args, 100)).unwrap();
            }
        }

        // Positive 2: `n: i64` proven non-negative by dominating `n >= 0` check.
        let pos2 = parse_module(r#"
func @f(i64, i64) -> i64 export {
block0(x: i64, n: i64):
  z = iconst.i64 0
  cn = icmp sge n, z
  brif cn, block1, block4
block1:
  c1 = icmp slt x, z
  brif c1, block4, block2
block2:
  c2 = icmp sge x, n
  brif c2, block4, block3
block3:
  k1 = iconst.i64 1
  return k1
block4:
  k0 = iconst.i64 0
  return k0
}
"#).unwrap();
        verify_module(&pos2).unwrap();
        let mut m2 = pos2.clone();
        let id2 = m2.decls.func_by_name("f").unwrap();
        assert!(merge_range_checks(m2.bodies[id2.index()].as_mut().unwrap()));
        verify_module(&m2).unwrap();
        let ir2 = forge_ir::print::function_to_string(m2.body(id2).unwrap(), Some(&m2.decls));
        assert_eq!(ir2.matches("brif ").count(), 2, "{ir2}");
        assert!(ir2.contains("icmp ult"), "{ir2}");
        for x in [-2i64, -1, 0, 1, 5] {
            for n in [-2i64, -1, 0, 1, 5] {
                let args = [Val::i64(x), Val::i64(n)];
                check_refines(&run_outcome(&pos2, id2, &args, 100), &run_outcome(&m2, id2, &args, 100)).unwrap();
            }
        }

        // Negative: arbitrary signed `n: i64` without non-negativity proof -> must NOT merge!
        let neg = parse_module(r#"
func @f(i64, i64) -> i64 export {
block0(x: i64, n: i64):
  z = iconst.i64 0
  c1 = icmp sge x, z
  brif c1, block1, block3
block1:
  c2 = icmp slt x, n
  brif c2, block2, block3
block2:
  k1 = iconst.i64 1
  return k1
block3:
  k0 = iconst.i64 0
  return k0
}
"#).unwrap();
        let mut m3 = neg.clone();
        let id3 = m3.decls.func_by_name("f").unwrap();
        assert!(!merge_range_checks(m3.bodies[id3.index()].as_mut().unwrap()));

        // Widened cast in second branch block (`nr >= 0` -> `nr64 = sext nr; nr64 <u width`)
        // where `nr64` is ALSO used in the `ok` block: hoists `sext` into `block0` and
        // collapses both branches into a single `ult`.
        let pos_sext = parse_module(r#"
func @f(i32, i32) -> i64 export {
block0(nr: i32, w32: i32):
  w64 = uext.i64 w32
  z = iconst.i32 0
  c1 = icmp sge nr, z
  brif c1, block1, block3
block1:
  nr64 = sext.i64 nr
  c2 = icmp ult nr64, w64
  brif c2, block2, block3
block2:
  k1 = iconst.i64 1
  r = iadd nr64, k1
  return r
block3:
  k0 = iconst.i64 0
  return k0
}
"#).unwrap();
        let mut m4 = pos_sext.clone();
        let id4 = m4.decls.func_by_name("f").unwrap();
        assert!(merge_range_checks(m4.bodies[id4.index()].as_mut().unwrap()));
        verify_module(&m4).unwrap();
        let ir4 = forge_ir::print::function_to_string(m4.body(id4).unwrap(), Some(&m4.decls));
        assert_eq!(ir4.matches("brif ").count(), 1, "{ir4}");
        assert!(ir4.contains("icmp ult"), "{ir4}");
        for nr in [i32::MIN, -1, 0, 1, 5, i32::MAX] {
            for w in [0u32, 1, 5, i32::MAX as u32, u32::MAX] {
                let args = [Val::new(Type::I32, nr as u32 as u128), Val::new(Type::I32, w as u128)];
                check_refines(&run_outcome(&pos_sext, id4, &args, 100), &run_outcome(&m4, id4, &args, 100)).unwrap();
            }
        }
    }

    #[test]
    fn eq_thread_range_threads_json_escape_loop_past_ctrl_check() {
        use forge_interp::{check_refines, run_outcome};
        // Models the lowered `json_escaped_str_bytes` loop:
        // `b >u 34` goes to `hi_blk` (`b != 92 -> block_def | hit`), where
        // `block_def` tests `b <=u 31 -> add 5 | latch`. Range threading must
        // route `hi_blk`'s `b != 92` edge directly to `latch`!
        let src = r#"
func @scan(i64, i64) -> i64 export {
block0(n: i64, seed: i64):
  z = iconst.i64 0
  jump block1(z, z)
block1(i: i64, acc: i64):
  done = icmp uge i, n
  brif done, block9, block2
block2:
  raw = iadd i, seed
  b = trunc.i8 raw
  k34 = iconst.i8 34
  gt34 = icmp ugt b, k34
  brif gt34, block3, block4
block3:
  k92 = iconst.i8 92
  ne92 = icmp ne b, k92
  brif ne92, block6, block5
block4:
  k10 = iconst.i8 10
  eq10 = icmp eq b, k10
  brif eq10, block5, block6
block5:
  one = iconst.i64 1
  acc1 = iadd acc, one
  jump block8(acc1)
block6:
  k31 = iconst.i8 31
  le31 = icmp ule b, k31
  brif le31, block7, block8(acc)
block7:
  five = iconst.i64 5
  acc5 = iadd acc, five
  jump block8(acc5)
block8(next_acc: i64):
  step = iconst.i64 1
  ni = iadd i, step
  jump block1(ni, next_acc)
block9:
  return acc
}
"#;
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let mut opt = orig.clone();
        let id = opt.decls.func_by_name("scan").unwrap();
        assert!(eq_thread(opt.bodies[id.index()].as_mut().unwrap()));
        verify_module(&opt).unwrap();
        let ir = forge_ir::print::function_to_string(opt.body(id).unwrap(), Some(&opt.decls));
        // `block3` (hi_blk) must thread `ne92` straight to `block8` (latch) instead of `block6` (default)!
        let hi_sec = ir.split("block3:").nth(1).unwrap().split("block4:").next().unwrap();
        assert!(!hi_sec.contains("block6"), "block3 should bypass block6:\n{ir}");
        for seed in [0i64, 8, 28, 34, 90, 125, 240] {
            let args = [Val::i64(20), Val::i64(seed)];
            check_refines(&run_outcome(&orig, id, &args, 5000), &run_outcome(&opt, id, &args, 5000)).unwrap();
        }
    }

    #[test]
    fn eq_thread_shifted_range_dom_intersection_and_uext() {
        use forge_interp::{check_refines, run_outcome};
        // 1. Shifted unsigned range `(x - 32) <=u 94` decides `x <=u 31` (false).
        let shifted = r#"
func @shifted(i8) -> i64 export {
block0(x: i8):
  k32 = iconst.i8 32
  d = isub x, k32
  k94 = iconst.i8 94
  in_print = icmp ule d, k94
  brif in_print, block1, block5
block1:
  jump block2
block2:
  k31 = iconst.i8 31
  is_ctrl = icmp ule x, k31
  brif is_ctrl, block3, block4
block3:
  v5 = iconst.i64 5
  return v5
block4:
  v1 = iconst.i64 1
  return v1
block5:
  v0 = iconst.i64 0
  return v0
}
"#;
        let orig1 = parse_module(shifted).unwrap();
        let mut opt1 = orig1.clone();
        let id1 = opt1.decls.func_by_name("shifted").unwrap();
        assert!(eq_thread(opt1.bodies[id1.index()].as_mut().unwrap()));
        verify_module(&opt1).unwrap();
        for b in 0..=255u64 {
            let args = [Val::new(Type::I8, b.into())];
            check_refines(&run_outcome(&orig1, id1, &args, 100), &run_outcome(&opt1, id1, &args, 100)).unwrap();
        }

        // 2. Dominator-chain intersection: `x >=u 32` then `x <=u 126` decides `(x - 32) <=u 94` (true).
        let inter = r#"
func @inter(i8) -> i64 export {
block0(x: i8):
  k32 = iconst.i8 32
  c1 = icmp uge x, k32
  brif c1, block1, block6
block1:
  k126 = iconst.i8 126
  c2 = icmp ule x, k126
  brif c2, block2, block6
block2:
  jump block3
block3:
  k32b = iconst.i8 32
  d = isub x, k32b
  k94 = iconst.i8 94
  c3 = icmp ule d, k94
  brif c3, block5, block4
block4:
  v5 = iconst.i64 5
  return v5
block5:
  v1 = iconst.i64 1
  return v1
block6:
  v0 = iconst.i64 0
  return v0
}
"#;
        let orig2 = parse_module(inter).unwrap();
        let mut opt2 = orig2.clone();
        let id2 = opt2.decls.func_by_name("inter").unwrap();
        assert!(eq_thread(opt2.bodies[id2.index()].as_mut().unwrap()));
        verify_module(&opt2).unwrap();
        for b in 0..=255u64 {
            let args = [Val::new(Type::I8, b.into())];
            check_refines(&run_outcome(&orig2, id2, &args, 100), &run_outcome(&opt2, id2, &args, 100)).unwrap();
        }

        // 3a. Narrow-to-wide unsigned `uext`: `b: i8 >u 34` decides `uext.i32(b) <=u 31` (false).
        let uext_nw = r#"
func @uext_nw(i8) -> i64 export {
block0(b: i8):
  w = uext.i32 b
  k34 = iconst.i8 34
  c1 = icmp ugt b, k34
  brif c1, block1, block5
block1:
  jump block2
block2:
  k31 = iconst.i32 31
  c2 = icmp ule w, k31
  brif c2, block3, block4
block3:
  v5 = iconst.i64 5
  return v5
block4:
  v1 = iconst.i64 1
  return v1
block5:
  v0 = iconst.i64 0
  return v0
}
"#;
        let orig3 = parse_module(uext_nw).unwrap();
        let mut opt3 = orig3.clone();
        let id3 = opt3.decls.func_by_name("uext_nw").unwrap();
        assert!(eq_thread(opt3.bodies[id3.index()].as_mut().unwrap()));
        verify_module(&opt3).unwrap();
        for b in 0..=255u64 {
            let args = [Val::new(Type::I8, b.into())];
            check_refines(&run_outcome(&orig3, id3, &args, 100), &run_outcome(&opt3, id3, &args, 100)).unwrap();
        }

        // 3b. Wide-to-narrow unsigned `uext`: `uext.i32(b) >u 34` decides `b <=u 31` (false)
        //     via `RangeSet::restrict_uext`.
        let uext_wn = r#"
func @uext_wn(i8) -> i64 export {
block0(b: i8):
  w = uext.i32 b
  k34 = iconst.i32 34
  c1 = icmp ugt w, k34
  brif c1, block1, block5
block1:
  jump block2
block2:
  k31 = iconst.i8 31
  c2 = icmp ule b, k31
  brif c2, block3, block4
block3:
  v5 = iconst.i64 5
  return v5
block4:
  v1 = iconst.i64 1
  return v1
block5:
  v0 = iconst.i64 0
  return v0
}
"#;
        let orig4 = parse_module(uext_wn).unwrap();
        let mut opt4 = orig4.clone();
        let id4 = opt4.decls.func_by_name("uext_wn").unwrap();
        assert!(eq_thread(opt4.bodies[id4.index()].as_mut().unwrap()));
        verify_module(&opt4).unwrap();
        for b in 0..=255u64 {
            let args = [Val::new(Type::I8, b.into())];
            check_refines(&run_outcome(&orig4, id4, &args, 100), &run_outcome(&opt4, id4, &args, 100)).unwrap();
        }
    }

    #[test]
    fn eq_thread_shared_switch_table_does_not_corrupt_sibling_switch() {
        use forge_interp::{check_refines, run_outcome};
        // Two switches (on `x` and `y`) share a single `SwitchRef` with case `50: block3`.
        // `block3` tests `x ule 31` and returns 1 or 0. Threading the `x` switch edge
        // must copy-on-write its SwitchData so the `y` switch still visits `block3`
        // and returns 1 when `y = 50, x = 5`.
        let src = r#"
func @f(i8, i8, i8) -> i64 export {
block0(flag: i8, x: i8, y: i8):
  brif flag, block1, block2
block1:
  switch x, block5 [50: block3]
block2:
  switch y, block5 [50: block3]
block3:
  k31 = iconst.i8 31
  c = icmp ule x, k31
  brif c, block4, block5
block4:
  v1 = iconst.i64 1
  return v1
block5:
  v0 = iconst.i64 0
  return v0
}
"#;
        let mut orig = parse_module(src).unwrap();
        let id = orig.decls.func_by_name("f").unwrap();
        {
            let f = orig.bodies[id.index()].as_mut().unwrap();
            let sws: Vec<Inst> =
                f.layout_insts().map(|(_, i)| i).filter(|&i| matches!(*f.inst(i), InstData::Switch { .. })).collect();
            assert_eq!(sws.len(), 2);
            let InstData::Switch { table, .. } = *f.inst(sws[0]) else { unreachable!() };
            let InstData::Switch { arg, .. } = *f.inst(sws[1]) else { unreachable!() };
            f.insts[sws[1].index()] = InstData::Switch { arg, table };
        }
        // Pool ownership rejects the hand-made sharing (no pass makes it).
        assert!(verify_module(&orig).is_err_and(|e| e.msg.contains("shares")), "pool ownership");
        let mut opt = orig.clone();
        assert!(eq_thread(opt.bodies[id.index()].as_mut().unwrap()));
        verify_module(&opt).unwrap();
        // Specific counterexample input: flag=0 (y path), x=5, y=50 -> MUST return 1!
        let cex_args = [Val::new(Type::I8, 0), Val::new(Type::I8, 5), Val::new(Type::I8, 50)];
        let got_orig = run_outcome(&orig, id, &cex_args, 100);
        let got_opt = run_outcome(&opt, id, &cex_args, 100);
        check_refines(&got_orig, &got_opt).unwrap();
        for flag in [0u128, 1] {
            for x in [0u128, 5, 31, 32, 50, 200] {
                for y in [0u128, 5, 50, 200] {
                    let args = [Val::new(Type::I8, flag), Val::new(Type::I8, x), Val::new(Type::I8, y)];
                    check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&opt, id, &args, 100)).unwrap();
                }
            }
        }
    }

    #[test]
    fn eq_thread_range_negative_guards() {
        // Positive baseline with the exact `block0 -> block1 -> block2` shape so
        // every negative case below isolates a single guard (non-vacuous control).
        let baseline = r#"
func @f(i8) -> i64 export {
block0(b: i8):
  k34 = iconst.i8 34
  c1 = icmp ugt b, k34
  brif c1, block1, block4
block1:
  jump block2
block2:
  k31 = iconst.i8 31
  c2 = icmp ule b, k31
  brif c2, block3, block4
block3:
  v5 = iconst.i64 5
  return v5
block4:
  v0 = iconst.i64 0
  return v0
}"#;
        let mut mb = parse_module(baseline).unwrap();
        verify_module(&mb).unwrap();
        let bid = mb.decls.func_by_name("f").unwrap();
        assert!(eq_thread(mb.bodies[bid.index()].as_mut().unwrap()), "baseline must thread");

        // Every negative case corresponds 1-to-1 to a guard proved necessary in
        // `wave28_json_range_threading.lean` (§4 counterexamples).
        let cases: &[(&str, &str)] = &[
            (
                "non_dominating_compare",
                r#"
func @f(i8, i8) -> i64 export {
block0(b: i8, flag: i8):
  brif flag, block1, block2
block1:
  k34 = iconst.i8 34
  c1 = icmp ugt b, k34
  brif c1, block3, block6
block2:
  jump block3
block3:
  jump block4
block4:
  k31 = iconst.i8 31
  c2 = icmp ule b, k31
  brif c2, block5, block6
block5:
  v5 = iconst.i64 5
  return v5
block6:
  v0 = iconst.i64 0
  return v0
}"#,
            ),
            (
                "multi_pred_loop_header_fact",
                r#"
func @f(i8, i64) -> i64 export {
block0(b0: i8, n: i64):
  k34 = iconst.i8 34
  c0 = icmp ugt b0, k34
  brif c0, block1(b0, n), block6
block1(b: i8, k: i64):
  z = iconst.i64 0
  done = icmp eq k, z
  brif done, block3, block2
block2:
  five = iconst.i8 5
  one = iconst.i64 1
  nk = isub k, one
  jump block1(five, nk)
block3:
  jump block4
block4:
  k31 = iconst.i8 31
  c2 = icmp ule b, k31
  brif c2, block5, block6
block5:
  v5 = iconst.i64 5
  return v5
block6:
  v0 = iconst.i64 0
  return v0
}"#,
            ),
            (
                "signed_vs_unsigned_compare",
                r#"
func @f(i8) -> i64 export {
block0(b: i8):
  k34 = iconst.i8 34
  c1 = icmp ugt b, k34
  brif c1, block1, block4
block1:
  jump block2
block2:
  k31 = iconst.i8 31
  c2 = icmp sle b, k31
  brif c2, block3, block4
block3:
  v5 = iconst.i64 5
  return v5
block4:
  v0 = iconst.i64 0
  return v0
}"#,
            ),
            (
                "signed_fact_across_uext",
                r#"
func @f(i8) -> i64 export {
block0(b: i8):
  w = uext.i32 b
  z8 = iconst.i8 0
  c1 = icmp slt b, z8
  brif c1, block1, block4
block1:
  jump block2
block2:
  z32 = iconst.i32 0
  c2 = icmp slt w, z32
  brif c2, block3, block4
block3:
  v5 = iconst.i64 5
  return v5
block4:
  v0 = iconst.i64 0
  return v0
}"#,
            ),
            (
                "trunc_drops_unsigned_bound",
                r#"
func @f(i32) -> i64 export {
block0(x: i32):
  t = trunc.i8 x
  k34 = iconst.i32 34
  c1 = icmp ugt x, k34
  brif c1, block1, block4
block1:
  jump block2
block2:
  k31 = iconst.i8 31
  c2 = icmp ule t, k31
  brif c2, block3, block4
block3:
  v5 = iconst.i64 5
  return v5
block4:
  v0 = iconst.i64 0
  return v0
}"#,
            ),
            (
                "side_effect_in_bypassed_block",
                r#"
func @f(i8, ptr) -> i64 export {
block0(b: i8, p: ptr):
  k34 = iconst.i8 34
  c1 = icmp ugt b, k34
  brif c1, block1, block4
block1:
  jump block2
block2:
  k99 = iconst.i8 99
  store.i8 k99, p
  k31 = iconst.i8 31
  c2 = icmp ule b, k31
  brif c2, block3, block4
block3:
  v5 = iconst.i64 5
  return v5
block4:
  v0 = iconst.i64 0
  return v0
}"#,
            ),
            (
                "escaping_def_in_bypassed_block",
                r#"
func @f(i8) -> i64 export {
block0(b: i8):
  k34 = iconst.i8 34
  c1 = icmp ugt b, k34
  brif c1, block1, block5
block1:
  jump block2
block2:
  k31 = iconst.i8 31
  c2 = icmp ule b, k31
  brif c2, block3, block4
block3:
  v5 = iconst.i64 5
  return v5
block4:
  w = uext.i64 c2
  return w
block5:
  v0 = iconst.i64 0
  return v0
}"#,
            ),
            (
                "invoke_unwind_edge",
                r#"unwind
func @may_throw() local {
block0:
  return
}
func @f(i8) -> i64 export {
block0(b: i8):
  k34 = iconst.i8 34
  c1 = icmp ugt b, k34
  brif c1, block1, block4
block1:
  call @may_throw()
  invoke block4, unwind block2
block2:
  k31 = iconst.i8 31
  c2 = icmp ule b, k31
  brif c2, block3, block4
block3:
  v5 = iconst.i64 5
  return v5
block4:
  v0 = iconst.i64 0
  return v0
}"#,
            ),
        ];

        for &(name, ir) in cases {
            let mut m = parse_module(ir).unwrap_or_else(|e| panic!("{name}: parse error: {e}"));
            verify_module(&m).unwrap_or_else(|e| panic!("{name}: verify error: {e}"));
            let id = m.decls.func_by_name("f").unwrap();
            assert!(
                !eq_thread(m.bodies[id.index()].as_mut().unwrap()),
                "negative guard `{name}` must prevent eq_thread from firing"
            );
        }
    }

    #[test]
    fn param_thread_shared_switch_table_preserves_sibling_switch() {
        let src = r#"
func @f(i8, i8, i32) -> i64 export {
block0(flag: i8, x: i8, y: i32):
  w = uext.i32 x
  brif flag, block1, block2
block1:
  switch w, block5 [50: block3(x)]
block2:
  switch y, block5 [50: block3(x)]
block3(v: i8):
  k31 = iconst.i8 31
  c = icmp ule v, k31
  brif c, block4, block5
block4:
  one = iconst.i64 1
  return one
block5:
  zero = iconst.i64 0
  return zero
}
"#;
        let mut orig = parse_module(src).unwrap();
        let id = orig.decls.func_by_name("f").unwrap();
        {
            let f = orig.bodies[id.index()].as_mut().unwrap();
            let sw1 = f.terminator(Block(1)).unwrap();
            let sw2 = f.terminator(Block(2)).unwrap();
            let InstData::Switch { table, .. } = *f.inst(sw1) else { unreachable!() };
            let InstData::Switch { arg, .. } = *f.inst(sw2) else { unreachable!() };
            f.insts[sw2.index()] = InstData::Switch { arg, table };
        }
        // Pool ownership rejects the hand-made sharing (no pass makes it).
        assert!(verify_module(&orig).is_err_and(|e| e.msg.contains("shares")), "pool ownership");
        let mut opt = orig.clone();
        let cx = PassCtx { decls: &opt.decls, level: crate::OptLevel::O3, attrs: None };
        assert!(run(opt.bodies[id.index()].as_mut().unwrap(), &cx));
        verify_module(&opt).unwrap();
        // Exact counterexample input: flag=0, x=5, y=50 must return 1 (not 0).
        for (flag, x, y) in [(0i8, 5i8, 50i32), (1, 50, 0), (1, 5, 50), (0, 50, 50), (0, 5, 1)] {
            let args = [Val::i8(flag), Val::i8(x), Val::i32(y)];
            check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&opt, id, &args, 100))
                .unwrap_or_else(|e| panic!("flag={flag} x={x} y={y}: {e}"));
        }
    }

    #[test]
    fn dup_correlated_join_shared_switch_table_preserves_false_arm() {
        let src = r#"
func @f(i8, i32, i32, i64) -> i64 export {
block0(x: i8, s1: i32, s2: i32, ptr: i64):
  w = uext.i32 x
  k34w = iconst.i32 34
  h = icmp ugt w, k34w
  k34 = iconst.i8 34
  q = icmp ugt x, k34
  brif h, block1, block2
block1:
  switch s1, block5 [50: block3]
block2:
  switch s2, block5 [50: block3]
block3:
  seven = iconst.i64 7
  store seven, ptr
  brif q, block4, block5
block4:
  one = iconst.i64 1
  return one
block5:
  zero = iconst.i64 0
  return zero
}
func @drive(i8, i32, i32) -> i64 export {
  ss0 = slot 8 align 8
block0(x: i8, s1: i32, s2: i32):
  p = stack_addr ss0
  r = call @f(x, s1, s2, p)
  return r
}
"#;
        let mut orig = parse_module(src).unwrap();
        let fid = orig.decls.func_by_name("f").unwrap();
        let did = orig.decls.func_by_name("drive").unwrap();
        {
            let f = orig.bodies[fid.index()].as_mut().unwrap();
            let sw1 = f.terminator(Block(1)).unwrap();
            let sw2 = f.terminator(Block(2)).unwrap();
            let InstData::Switch { table, .. } = *f.inst(sw1) else { unreachable!() };
            let InstData::Switch { arg, .. } = *f.inst(sw2) else { unreachable!() };
            f.insts[sw2.index()] = InstData::Switch { arg, table };
        }
        // Pool ownership rejects the hand-made sharing (no pass makes it).
        assert!(verify_module(&orig).is_err_and(|e| e.msg.contains("shares")), "pool ownership");
        let mut opt = orig.clone();
        assert!(dup_correlated_join(opt.bodies[fid.index()].as_mut().unwrap()));
        verify_module(&opt).unwrap();
        // Exact counterexample input: x=5, s2=50 must return 0 (not 1).
        for (x, s1, s2) in [(5i8, 0i32, 50i32), (50, 50, 0), (50, 1, 50), (5, 50, 1)] {
            let args = [Val::i8(x), Val::i32(s1), Val::i32(s2)];
            check_refines(&run_outcome(&orig, did, &args, 100), &run_outcome(&opt, did, &args, 100))
                .unwrap_or_else(|e| panic!("x={x} s1={s1} s2={s2}: {e}"));
        }
    }

    #[test]
    fn branch_thread_shared_switch_table_preserves_opposite_outcomes() {
        let src = r#"
func @f(i8, i32, i32) -> i64 export {
block0(cond: i8, s1: i32, s2: i32):
  brif cond, block1, block2
block1:
  switch s1, block5 [50: block3]
block2:
  switch s2, block5 [50: block3]
block3:
  brif cond, block4, block5
block4:
  one = iconst.i64 1
  return one
block5:
  zero = iconst.i64 0
  return zero
}
"#;
        let mut orig = parse_module(src).unwrap();
        let id = orig.decls.func_by_name("f").unwrap();
        {
            let f = orig.bodies[id.index()].as_mut().unwrap();
            let sw1 = f.terminator(Block(1)).unwrap();
            let sw2 = f.terminator(Block(2)).unwrap();
            let InstData::Switch { table, .. } = *f.inst(sw1) else { unreachable!() };
            let InstData::Switch { arg, .. } = *f.inst(sw2) else { unreachable!() };
            f.insts[sw2.index()] = InstData::Switch { arg, table };
        }
        // Pool ownership rejects the hand-made sharing (no pass makes it).
        assert!(verify_module(&orig).is_err_and(|e| e.msg.contains("shares")), "pool ownership");
        let mut opt = orig.clone();
        assert!(fact_thread(opt.bodies[id.index()].as_mut().unwrap()));
        verify_module(&opt).unwrap();
        for (cond, s1, s2) in [(1i8, 50i32, 0i32), (0, 0, 50), (1, 1, 50), (0, 50, 1)] {
            let args = [Val::i8(cond), Val::i32(s1), Val::i32(s2)];
            check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&opt, id, &args, 100))
                .unwrap_or_else(|e| panic!("cond={cond} s1={s1} s2={s2}: {e}"));
        }
    }

    #[test]
    fn byte_range_classifier_keeps_single_shifted_range_test_per_arm() {
        // Exact `b64_val` shape from `rk-cel::value::decode_base64_into`:
        // three two-sided byte range arms (`A..=Z`, `a..=z`, `0..=9`) followed
        // by a switch on `+`/`/`. `jump_thread` (`thread::run`) must merge all
        // three range arms into single shifted-unsigned `(b - lo) <=u span`
        // tests rather than letting `eq_thread` split `b < 'A'` past `'a'..='z'`
        // and leave two-sided `cmp 'A'` / `cmp 'Z'` compares behind.
        let src = r#"
func @b64_val(i8) -> i8 export {
block0(v0: i8):
  c65 = iconst.i8 65
  ge_a = icmp uge v0, c65
  brif ge_a, block10, block3
block1:
  z = iconst.i8 255
  return z
block2:
  k191 = iconst.i8 191
  r2 = iadd v0, k191
  return r2
block3:
  c97 = iconst.i8 97
  ge_la = icmp uge v0, c97
  brif ge_la, block9, block5
block4:
  k185 = iconst.i8 185
  r4 = iadd v0, k185
  return r4
block5:
  c48 = iconst.i8 48
  ge_0 = icmp uge v0, c48
  brif ge_0, block8, block7
block6:
  k4 = iconst.i8 4
  r6 = iadd v0, k4
  return r6
block7:
  switch v0, block1 [43: block12, 47: block11]
block8:
  c57 = iconst.i8 57
  le_9 = icmp ule v0, c57
  brif le_9, block6, block7
block9:
  c122 = iconst.i8 122
  le_lz = icmp ule v0, c122
  brif le_lz, block4, block5
block10:
  c90 = iconst.i8 90
  le_z = icmp ule v0, c90
  brif le_z, block2, block3
block11:
  k63 = iconst.i8 63
  return k63
block12:
  k62 = iconst.i8 62
  return k62
}
"#;
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let id = orig.decls.func_by_name("b64_val").unwrap();
        let mut opt = orig.clone();
        let cx = PassCtx { decls: &opt.decls, level: crate::OptLevel::O3, attrs: None };
        assert!(run(opt.bodies[id.index()].as_mut().unwrap(), &cx));
        verify_module(&opt).unwrap();

        let f = opt.bodies[id.index()].as_ref().unwrap();
        let mut live_icmps = 0usize;
        let mut live_uge = 0usize;
        let mut shifted_ules = 0usize;
        for (_, i) in f.layout_insts() {
            if let InstData::Icmp { cc, args: [a, b] } = *f.inst(i) {
                live_icmps += 1;
                if cc == IntCC::Uge {
                    live_uge += 1;
                }
                if cc == IntCC::Ule
                    && iconst_of(f, b).is_some()
                    && matches!(f.value_inst_data(f.resolve(a)), Some(InstData::Binary { op: BinaryOp::Isub, .. }))
                {
                    shifted_ules += 1;
                }
            }
        }
        let ir = forge_ir::print::function_to_string(f, Some(&opt.decls));
        assert_eq!(live_uge, 0, "two-sided `icmp uge` must not survive:\n{ir}");
        assert_eq!(live_icmps, 3, "expected one icmp per range arm:\n{ir}");
        assert_eq!(shifted_ules, 3, "expected 3 shifted-unsigned `(b - lo) <=u span` range tests:\n{ir}");

        for byte in 0u8..=255 {
            let args = [Val::i8(byte as i8)];
            check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&opt, id, &args, 100))
                .unwrap_or_else(|e| panic!("byte={byte}: {e}"));
        }

        // Also verify `thread::run` still threads the JSON-escape high-byte fastpath
        // (`b > 34 && b != 92` skips `b <= 31` directly to latch).
        let json_src = r#"
func @json_esc(i8) -> i64 export {
block0(b: i8):
  k34 = iconst.i8 34
  hi = icmp ugt b, k34
  brif hi, block1, block2
block1:
  k92 = iconst.i8 92
  is_bs = icmp eq b, k92
  brif is_bs, block4, block3
block2:
  k10 = iconst.i8 10
  is_nl = icmp eq b, k10
  brif is_nl, block4, block3
block3:
  k31 = iconst.i8 31
  is_ctrl = icmp ule b, k31
  brif is_ctrl, block5, block6
block4:
  r1 = iconst.i64 1
  return r1
block5:
  r5 = iconst.i64 5
  return r5
block6:
  r0 = iconst.i64 0
  return r0
}
"#;
        let jorig = parse_module(json_src).unwrap();
        let jid = jorig.decls.func_by_name("json_esc").unwrap();
        let mut jopt = jorig.clone();
        let jcx = PassCtx { decls: &jopt.decls, level: crate::OptLevel::O3, attrs: None };
        assert!(run(jopt.bodies[jid.index()].as_mut().unwrap(), &jcx));
        verify_module(&jopt).unwrap();
        let jf = jopt.bodies[jid.index()].as_ref().unwrap();
        let InstData::Brif { else_dest, .. } = *jf.inst(jf.terminator(Block(1)).unwrap()) else {
            panic!("expected brif in block1");
        };
        assert_eq!(else_dest.block, Block(6), "hi-path `b > 34 && b != 92` must thread past `b <= 31` to block6");
        for byte in 0u8..=255 {
            let args = [Val::i8(byte as i8)];
            check_refines(&run_outcome(&jorig, jid, &args, 100), &run_outcome(&jopt, jid, &args, 100))
                .unwrap_or_else(|e| panic!("json byte={byte}: {e}"));
        }
    }

    #[test]
    fn merge_range_checks_nonneg_at_does_not_read_stale_rewritten_brif() {
        // Repro for stale-CFG bug in `merge_range_checks_once` / `nonneg_at`:
        // merging `x >=s 0 && x <s n` rewrites block1's terminator from
        // `brif (x >=s 0), block2, block6` to `brif (x ult n), block3, block6`.
        // When `nonneg_at` then walks the original DomTree for block3 (`y >=s 0 && uext.i32(y) <u n`),
        // reading block1's rewritten terminator saw `then_dest (block3) != cur (block2)` and
        // falsely inverted `x ult n` into `x uge n`, proving `n <= umax(x) = 127`!
        let src = r#"
func @f(i32, i8, i8) -> i64 export {
block0(seed: i32, w: i8, y: i8):
  k127 = iconst.i32 127
  x = band seed, k127
  n = uext.i32 w
  k1 = iconst.i32 1
  c_eq = icmp eq x, k1
  brif c_eq, block1, block6
block1:
  k0 = iconst.i32 0
  c_x0 = icmp sge x, k0
  brif c_x0, block2, block6
block2:
  c_xn = icmp slt x, n
  brif c_xn, block3, block6
block3:
  k0_8 = iconst.i8 0
  c_y0 = icmp sge y, k0_8
  brif c_y0, block4, block6
block4:
  yu = uext.i32 y
  c_yn = icmp ult yu, n
  brif c_yn, block5, block6
block5:
  one = iconst.i64 1
  return one
block6:
  zero = iconst.i64 0
  return zero
}
"#;
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let id = orig.decls.func_by_name("f").unwrap();
        let mut opt = orig.clone();
        let cx = PassCtx { decls: &opt.decls, level: crate::OptLevel::O3, attrs: None };
        run(opt.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&opt).unwrap();
        // Exact reviewer counterexample: (seed=1, w=200, y=150) must return 0 (y=-106i8 < 0).
        let cases = [
            (1i32, 200u8, 150u8),
            (1, 200, 127),
            (1, 200, 0),
            (1, 100, 50),
            (1, 100, 150),
            (1, 1, 0),
            (0, 200, 150),
        ];
        for (seed, w, y) in cases {
            let args = [Val::i32(seed), Val::i8(w as i8), Val::i8(y as i8)];
            check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&opt, id, &args, 100))
                .unwrap_or_else(|e| panic!("seed={seed} w={w} y={y}: {e}"));
        }
    }

    #[test]
    fn thread_run_merges_range_unlocked_by_sink_constants_in_single_pass() {
        // Upper-bound block defines a constant only used by the success arm.
        // `sink_constants` moves that constant out of `block1` into `block2`,
        // unlocking `merge_range_checks` in the *same* `thread::run` call (no
        // missed merge and no false `false` fixpoint return).
        let src = r#"
func @f(i8) -> i64 export {
block0(x: i8):
  k48 = iconst.i8 48
  c1 = icmp uge x, k48
  brif c1, block1, block3
block1:
  k_ok = iconst.i64 7
  k57 = iconst.i8 57
  c2 = icmp ule x, k57
  brif c2, block2, block3
block2:
  return k_ok
block3:
  z = iconst.i64 0
  return z
}
"#;
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let id = orig.decls.func_by_name("f").unwrap();
        // The public `eq_thread` must report the sinking edit as a change.
        let mut sunk_only = orig.clone();
        assert!(
            eq_thread(sunk_only.bodies[id.index()].as_mut().unwrap()),
            "eq_thread must report a change when it only sinks constants"
        );
        verify_module(&sunk_only).unwrap();
        let mut opt = orig.clone();
        let cx = PassCtx { decls: &opt.decls, level: crate::OptLevel::O3, attrs: None };
        assert!(
            run(opt.bodies[id.index()].as_mut().unwrap(), &cx),
            "thread::run must report a change and fold on the first pass"
        );
        verify_module(&opt).unwrap();
        let f = opt.bodies[id.index()].as_ref().unwrap();
        let live_icmps = f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Icmp { .. })).count();
        assert_eq!(live_icmps, 1, "expected merged single range test:\n{}", forge_ir::print::function_to_string(f, Some(&opt.decls)));
        for byte in 0u8..=255 {
            let args = [Val::i8(byte as i8)];
            check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&opt, id, &args, 100))
                .unwrap_or_else(|e| panic!("byte={byte}: {e}"));
        }
    }
}
