//! Loop unswitching.
//!
//! A loop that branches on a value computed outside it runs the same test on
//! every iteration (`match` on a captured enum, `if slice.is_empty()`, a
//! configuration flag):
//!
//! ```text
//! H(..):  ...; brif c, T, E        c defined before the loop
//! T:      ...; jump J
//! E:      ...; jump J
//! J:      ...; jump H
//! ```
//!
//! The test splits the loop into a diamond. Later loop passes want a single
//! chain from the header to the latch ([`crate::vectorize`]), and
//! if-conversion only flattens small pure diamonds, so the loop stays scalar.
//!
//! The usual case is a binary branch inside a small innermost loop.
//! At O3 a switch may also partition a larger loop into up to four
//! mutually exclusive subgraphs. Only clone what a given arm can reach,
//! including its exit edges. In particular, never replicate a nested loop.
//! A preheader dispatches once with the original selector and case labels.
//! An equality test on loop state also qualifies if every update in each
//! arm preserves its truth value, even if the state itself changes.
//! Effects, early exits and traps still occur in the selected loop, even
//! when the switch itself was conditional.
//!
//! For small, call-free x86-64 speed loops an invariant interior branch
//! may also choose between continuing and exiting the loop. The exiting
//! copy still executes everything before the original branch, including
//! the loop's zero-trip guard, loads, stores and bounds checks; only the
//! invariant test itself moves to the preheader. The other copy retains
//! the loop without the repeated test.
//!
//! At most [`MAX_UNSWITCHES`] distinct invariant conditions per function are
//! unswitched, creating at most [`MAX_CLONES`] clones in total (the third
//! condition applies only to loops of at most [`MAX_THIRD_BODY`]
//! instructions). Each condition is unswitched in every loop family that still
//! tests it, so independent selectors do not leave the original family scalar
//! after a clone was specialized. A family is cloned at most once per
//! condition. Early-exit branches have an independent budget and run only
//! after the diamond phase.

use forge_ir::*;
use forge_ir::analysis::{Cfg, DomTree};
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::util::*;

/// Largest loop (all instructions of its blocks) that is unswitched.
const MAX_BODY: usize = 96;
/// Cap each specialized body and the combined growth. A repeated dispatch
/// can make even the original CFG look twice as large as its feasible paths.
const MAX_MULTI_BODY: usize = 200;
const MAX_MULTI_GROWTH: usize = 48;
/// Largest loop allowed for a third invariant condition (keeps 8-way copies small).
const MAX_THIRD_BODY: usize = 48;
/// Early-exit copies may not grow large loops merely to move one branch.
const MAX_EARLY_EXIT_BODY: usize = 48;
const MAX_EARLY_EXIT_BLOCKS: usize = 8;
/// Most distinct invariant conditions unswitched per function.
const MAX_UNSWITCHES: usize = 3;
/// Most loop clones created in one function.
const MAX_CLONES: usize = 7;
/// Most block parameters added to carry loop values past the loop's exits.
const MAX_EXPORTED_PARAMS: usize = 32;
/// Most parameters a block can have: they are indexed by `u16`.
const MAX_BLOCK_PARAMS: usize = u16::MAX as usize + 1;

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    if !may_have_loops(f) {
        return false;
    }
    let allow_early_exit = cx.decls.x86_64
        && cx.level >= crate::OptLevel::O3
        && f.opt_size == OptSize::None
        && f.pgo_entry_count.is_none();
    // Preserve the original diamond budget: specializing early exits must
    // not displace a diamond that unlocks vectorization.
    let mut changed = run_phase(f, cx, false);
    if allow_early_exit {
        changed |= run_phase(f, cx, true);
    }
    changed
}

fn run_phase(f: &mut Function, cx: &PassCtx, early_exit: bool) -> bool {
    let multi = !early_exit && cx.level == crate::OptLevel::O3 && f.opt_size == OptSize::None;
    let mut changed = false;
    let mut tried: Vec<Value> = Vec::new();
    let mut clones = 0usize;
    for round in 0..MAX_UNSWITCHES {
        if clones >= MAX_CLONES {
            break;
        }
        let max_body = if round < 2 { MAX_BODY } else { MAX_THIRD_BODY };
        let Some(first) = pick(f, None, &tried, &[], max_body, multi, early_exit) else { break };
        let arg = first.arg;
        tried.push(arg);
        // Cover every existing family testing this condition, including the
        // original family when an earlier condition was unswitched in its
        // clone first. `done` bounds the round to one clone per family.
        let mut done: Vec<Block> = Vec::new();
        let mut next = Some(first);
        while let Some(cand) = next {
            if clones + cand.edges.len() - 1 > MAX_CLONES {
                break;
            }
            own_switch_tables(f);
            let headers = unswitch(f, &cand);
            clones += headers.len() - 1;
            changed = true;
            done.extend_from_slice(&headers);
            // The destination a copy cannot take is unreachable now: remove
            // it so the copy is a chain, and fold and drop specialization.
            for _ in 0..3 {
                let mut ch = crate::run_pass("cfg_simplify", f, cx);
                ch |= crate::run_pass("instcombine", f, cx);
                crate::run_pass("dce", f, cx);
                if !ch {
                    break;
                }
            }
            if !cand.arms.is_empty() {
                for &h in &headers {
                    if thread_final_item(f, h).is_some() {
                        crate::run_pass("cfg_simplify", f, cx);
                        crate::run_pass("dce", f, cx);
                        // Expose the next header after the flag disappears.
                        crate::run_pass("cfg_simplify", f, cx);
                    }
                }
            }
            next = pick(f, Some(arg), &[], &done, max_body, multi, early_exit);
        }
    }
    changed
}

/// In a split iterator, the final item and normal items share the update
/// of the accumulator. The final item sets a flag which the next header
/// immediately tests. Duplicate only that tiny update on the exit path so
/// the non-final path can discard the flag. Wave29.final_edge_eq.
fn thread_final_item(f: &mut Function, h: Block) -> Option<()> {
    let [ht] = *f.block_insts(h) else { return None };
    let InstData::Brif { cond, then_dest, .. } = *f.inst(ht) else { return None };
    let ValueDef::Param(header, index) = f.value_def(cond) else { return None };
    if header != h {
        return None;
    }
    let ana = analyses_loops(f);
    let l = ana.li().loops.iter().find(|l| l.header == h)?;
    let mut inside = BitSet::new(f.blocks.len());
    for &b in &l.blocks {
        inside.insert(b.index());
    }
    if inside.contains(then_dest.block.index()) {
        return None;
    }
    let mut back = ana.cfg.preds(h).iter().copied().filter(|p| inside.contains(p.index()));
    let latch = back.next()?;
    // Only bindings from the cloned update and bypassed header can
    // change on this exit. Other live-outs (e.g. an index used on a
    // bounds-check failure in an inner loop) stay on their original edges.
    if back.next().is_some() || f.block_insts(latch).len() > 3
        || !crate::peel::outside_uses(f, &[h, latch], &inside).is_empty()
    {
        return None;
    }
    let InstData::Jump { dest } = *f.inst(f.terminator(latch)?) else { return None };
    let ValueDef::Param(owner, flag) = f.value_def(f.list(dest.args)[index as usize]) else { return None };
    if owner != latch {
        return None;
    }
    let incoming = incoming_edges(f);
    let mut final_edges = Vec::new();
    for &(t, e) in &incoming[latch.index()] {
        let arg = f.resolve(f.list(edge(f, t, e as usize).args)[flag as usize]);
        if iconst_of(f, arg).is_some_and(|(_, v)| v == 1) {
            final_edges.push((t, e));
        } else if arg != f.resolve(cond) {
            return None;
        }
    }
    if final_edges.is_empty() || final_edges.len() == incoming[latch.index()].len() {
        return None;
    }
    // The copy still reads the *current* header's parameters. Substitute
    // the next header's bindings only in its outgoing edge arguments.
    let copy = crate::tagsplit::clone_blocks(f, &[latch])[&latch];
    let jump = f.terminator(copy).unwrap();
    let InstData::Jump { dest } = *f.inst(jump) else { unreachable!() };
    let args: SmallVec<[Value; 4]> = f.list(then_dest.args).iter().map(|&v| match f.value_def(v) {
        ValueDef::Param(b, j) if b == h => f.list(dest.args)[j as usize],
        _ => v,
    }).collect();
    f.insts[jump.index()] = InstData::Jump { dest: f.block_call(then_dest.block, &args) };
    for (t, e) in final_edges {
        edge_mut(f, t, e as usize).block = copy;
    }
    pipe_fast_mark_cfg_dirty();
    Some(())
}

struct Candidate {
    header: Block,
    blocks: Vec<Block>,
    /// The block of the invariant branch, the branch, and the value it tests
    /// (a `brif`'s condition or a `switch`'s argument).
    branch_block: Block,
    branch: Inst,
    /// The invariant value tested by the branch.
    arg: Value,
    /// Recreate a stable predicate from this entry argument and sentinel.
    entry_cmp: Option<(usize, Value)>,
    /// One edge of the branch per copy; every edge belongs to the copy of
    /// the first edge to the same destination.
    edges: SmallVec<[usize; 4]>,
    /// Other switches with exactly the same selector and case partition.
    repeats: Vec<Block>,
    /// Reachable blocks of each arm (empty for ordinary binary unswitch).
    arms: Vec<Vec<Block>>,
    /// The loop's single entry edge.
    entry: (Inst, usize),
    /// Values the loop defines that blocks after it use, and the blocks that
    /// carry them from the loop to those uses.
    outs: SmallVec<[OutsideUse; 2]>,
}

/// A value the loop defines that a block after it uses, and the blocks that
/// must pass it from the loop to that use.
struct OutsideUse {
    value: Value,
    /// Blocks outside the loop, each gaining a parameter for `value`.
    cone: SmallVec<[Block; 8]>,
}

fn value_block(f: &Function, blocks_of: &[Block], v: Value) -> Option<Block> {
    match f.value_def(v) {
        ValueDef::Param(b, _) => Some(b),
        ValueDef::Result(i, _) => {
            let b = blocks_of[i.index()];
            b.is_valid().then_some(b)
        }
        ValueDef::Alias(_) => None,
    }
}

/// Same destination: same block, and arguments equal after alias resolution.
fn same_dest(f: &Function, a: BlockCall, b: BlockCall) -> bool {
    a.block == b.block && {
        let (x, y) = (f.list(a.args), f.list(b.args));
        x.len() == y.len() && x.iter().zip(y).all(|(&p, &q)| f.resolve(p) == f.resolve(q))
    }
}

/// Wave29.repeat_eq: only switches testing the same SSA value with the same labels
/// in the same order. If cases share a destination at the first switch,
/// they may still diverge at a later one, so leave later switches intact.
fn matching_switches(f: &Function, blocks: &[Block], branch: Inst, edges: &[usize]) -> Vec<Block> {
    let InstData::Switch { arg, table } = *f.inst(branch) else { return Vec::new() };
    let labels = &f.switches[table.index()].cases;
    if edges.len() != labels.len() + 1 {
        return Vec::new();
    }
    blocks.iter().copied().filter(|&b| {
        let Some(t) = f.terminator(b) else { return false };
        let InstData::Switch { arg: a, table: other } = *f.inst(t) else { return false };
        t != branch && f.resolve(a) == f.resolve(arg)
            && f.switches[other.index()].cases.iter().map(|c| c.0).eq(labels.iter().map(|c| c.0))
    }).collect()
}

// Wave29.partition_eq: start at the header and close over all successors
// except the untaken edges of the specialized switches.
fn reachable_arm(f: &Function, h: Block, in_loop: &BitSet, branch: Inst, repeats: &[Block], arm: usize) -> Vec<Block> {
    let mut seen = BitSet::new(f.blocks.len());
    let mut blocks = Vec::new();
    let mut work = vec![h];
    while let Some(b) = work.pop() {
        if !in_loop.contains(b.index()) || !seen.insert(b.index()) {
            continue;
        }
        blocks.push(b);
        let Some(t) = f.terminator(b) else { continue };
        if t == branch || repeats.contains(&b) {
            work.push(edge(f, t, arm).block);
        } else {
            work.extend(f.successors(b));
        }
    }
    blocks
}

// Wave29.stable_comparison_eq. A two-way search stores a sentinel in
// one mode and a changing index in the other. Specialize on the mode
// only if *each* reachable edge to the latch preserves it. This checks
// the value actually returned to the header, not a selected predecessor.
fn stable_comparison(
    f: &Function, h: Block, arg: Value, arms: &[Vec<Block>], entry: Block, dom: &DomTree, blocks_of: &[Block],
) -> Option<(usize, Value)> {
    let &InstData::Icmp { cc: IntCC::Eq, args: [x, y] } = f.value_inst_data(arg)? else { return None };
    let (param, constant) = if iconst_of(f, x).is_some() { (y, x) } else { (x, y) };
    let k = iconst_of(f, constant)?;
    let ValueDef::Param(owner, pi) = f.value_def(param) else { return None };
    if owner != h || !dom.dominates(value_block(f, blocks_of, constant)?, entry) {
        return None;
    }
    // Header brif edges 0 and 1 are true and false, respectively.
    for (arm, blocks) in arms.iter().enumerate() {
        for &b in blocks {
            let t = f.terminator(b)?;
            if !(0..num_edges(f, t)).any(|i| edge(f, t, i).block == h) {
                continue;
            }
            let InstData::Jump { dest } = *f.inst(t) else { return None };
            let v = f.list(dest.args)[pi as usize];
            let ValueDef::Param(latch, j) = f.value_def(v) else { return None };
            if latch != b || b == h {
                return None;
            }
            for &p in blocks {
                let pt = f.terminator(p)?;
                for i in 0..num_edges(f, pt) {
                    let e = edge(f, pt, i);
                    if e.block == latch && (iconst_of(f, f.list(e.args)[j as usize])? == k) != (arm == 0) {
                        return None;
                    }
                }
            }
        }
    }
    Some((pi as usize, constant))
}

fn pick(
    f: &Function,
    wanted: Option<Value>,
    tried: &[Value],
    done: &[Block],
    max_body: usize,
    multi: bool,
    early_exit: bool,
) -> Option<Candidate> {
    let ana = analyses_loops(f);
    let (cfg, dt, li) = (&ana.cfg, ana.dt(), ana.li());
    let blocks_of = inst_blocks(f);
    'loops: for (idx, l) in li.loops.iter().enumerate().rev() {
        let h = l.header;
        if done.contains(&h) || f.blocks[h.index()].cold {
            continue;
        }
        let nested = li.loops.iter().any(|other| other.parent == Some(idx as u32));
        let size: usize = l.blocks.iter().map(|&b| f.block_insts(b).len()).sum();
        let extended = multi && max_body == MAX_BODY && size <= 2 * MAX_MULTI_BODY;
        if (nested || size > max_body) && !extended {
            continue;
        }
        let mut in_loop = BitSet::new(f.blocks.len());
        for &b in &l.blocks {
            in_loop.insert(b.index());
        }
        // A cloned invoke or landing pad would no longer be entered through
        // the edge it belongs to.
        for &b in &l.blocks {
            if f.block_insts(b).iter().any(|&i| matches!(*f.inst(i), InstData::LandingPad))
                || f.terminator(b).is_some_and(|t| matches!(*f.inst(t), InstData::Invoke { .. }))
            {
                continue 'loops;
            }
        }
        // One entry edge.
        let mut entry: Option<(Inst, usize)> = None;
        for &p in cfg.preds(h) {
            if in_loop.contains(p.index()) {
                continue;
            }
            let Some(t) = f.terminator(p) else { continue };
            for e in 0..num_edges(f, t) {
                if edge(f, t, e).block == h && entry.replace((t, e)).is_some() {
                    continue 'loops;
                }
            }
        }
        let Some((et, ee)) = entry else { continue };
        let entry_block = blocks_of[et.index()];
        for &b in &l.blocks {
            if b == h && (!extended || !nested) {
                continue;
            }
            let Some(bt) = f.terminator(b) else { continue };
            let (arg, edges) = match *f.inst(bt) {
                InstData::Brif { cond, .. } => (f.resolve(cond), SmallVec::from_slice(&[0, 1])),
                InstData::Switch { arg, table } => {
                    let sw = &f.switches[table.index()];
                    let mut reps: SmallVec<[usize; 4]> = SmallVec::new();
                    for e in 0..sw.cases.len() + 1 {
                        let bc = edge(f, bt, e);
                        if !reps.iter().any(|&r| same_dest(f, bc, edge(f, bt, r))) {
                            reps.push(e);
                            if reps.len() > 4 {
                                break;
                            }
                        }
                    }
                    if !(2..=4).contains(&reps.len()) {
                        continue;
                    }
                    (f.resolve(arg), reps)
                }
                _ => continue,
            };
            let partition = nested || size > max_body || edges.len() > 2;
            if partition && (early_exit || !extended || (b != h && !matches!(f.inst(bt), InstData::Switch { .. }))) {
                continue;
            }
            // Keep the original rule for invariant diamonds. The small
            // early-exit case may have exactly one outside edge, but only
            // for a brif (not an arbitrary switch) and never a header edge.
            // The full loop is cloned first, rather than shortcutting the
            // exiting copy: earlier effects and zero-trip guards stay in
            // both copies, even for an exit on the first iteration.
            // A cold trap default (an invalid enum discriminant) counts as an
            // inside edge of a partition: it must stay behind the original
            // switch site, even on a zero-trip path
            // (Wave29.premature_default_trap).
            let mut outside = 0;
            let mut header_edge = false;
            for e in 0..num_edges(f, bt) {
                let dest = edge(f, bt, e).block;
                header_edge |= dest == h;
                let cold_trap = partition
                    && f.blocks[dest.index()].cold
                    && f.terminator(dest).is_some_and(|t| matches!(f.inst(t), InstData::Trap { .. }));
                outside += usize::from(!in_loop.contains(dest.index()) && !cold_trap);
            }
            if header_edge {
                continue;
            }
            if (outside != 0) != early_exit {
                continue;
            }
            if early_exit
                && !(outside == 1
                    && matches!(*f.inst(bt), InstData::Brif { .. })
                    && size <= MAX_EARLY_EXIT_BODY
                    && l.blocks.len() <= MAX_EARLY_EXIT_BLOCKS
                    && !l.blocks.iter().any(|&bb| {
                        f.block_insts(bb).iter().any(|&i| f.inst(i).is_call())
                    }))
            {
                continue;
            }
            if const_of(f, arg).is_some() || tried.contains(&arg) || wanted.is_some_and(|v| v != arg) {
                continue;
            }
            let Some(ab) = value_block(f, &blocks_of, arg) else { continue };
            if b != h && (in_loop.contains(ab.index()) || !dt.dominates(ab, entry_block)) {
                continue;
            }
            let mut repeats = Vec::new();
            let mut arms = Vec::new();
            if partition {
                repeats = matching_switches(f, &l.blocks, bt, &edges);
                if size > MAX_MULTI_BODY && repeats.is_empty() {
                    continue;
                }
                let mut total = 0;
                let mut seen = BitSet::new(f.blocks.len());
                for &e in &edges {
                    let arm = reachable_arm(f, h, &in_loop, bt, &repeats, e);
                    let cost: usize = arm.iter().map(|&b| f.block_insts(b).len()).sum();
                    total += cost;
                    if cost > MAX_MULTI_BODY || cost * 5 > size * 3 || total > size + MAX_MULTI_GROWTH
                        || arm.iter().any(|&b| li.loop_depth(b) > l.depth && !seen.insert(b.index()))
                    {
                        break;
                    }
                    arms.push(arm);
                }
                if arms.len() != edges.len() {
                    continue;
                }
            }
            let entry_cmp = if b == h {
                if !matches!(f.inst(bt), InstData::Brif { .. }) {
                    continue;
                }
                let Some(eq) = stable_comparison(f, h, arg, &arms, entry_block, dt, &blocks_of) else { continue };
                Some(eq)
            } else {
                None
            };
            // A value of the loop used after it would be defined by the
            // copy too: carry it to those uses in block parameters, unless
            // a block is not dominated by its definition, a block has no
            // room for another parameter, or there would be too many.
            let mut outs: SmallVec<[OutsideUse; 2]> = SmallVec::new();
            let mut exported = 0;
            for v in crate::peel::outside_uses(f, &l.blocks, &in_loop) {
                let Some(cone) = export_cone(f, &blocks_of, cfg, dt, &in_loop, v) else { continue 'loops };
                exported += cone.len();
                if exported > MAX_EXPORTED_PARAMS {
                    continue 'loops;
                }
                if cone.iter().any(|&c| {
                    let earlier = outs.iter().filter(|o| o.cone.contains(&c)).count();
                    f.block_params(c).len() + earlier + 1 > MAX_BLOCK_PARAMS
                }) {
                    continue 'loops;
                }
                outs.push(OutsideUse { value: v, cone });
            }
            return Some(Candidate {
                header: h,
                blocks: l.blocks.clone(),
                branch_block: b,
                branch: bt,
                arg,
                entry_cmp,
                edges,
                repeats,
                arms,
                entry: (et, ee),
                outs,
            });
        }
    }
    None
}

/// Blocks outside the loop that must pass `v` on their edges for a use after
/// the loop, from each use back to the loop. `None` when a block is not
/// dominated by the definition, or there are too many.
fn export_cone(
    f: &Function,
    blocks_of: &[Block],
    cfg: &Cfg,
    dt: &DomTree,
    in_loop: &BitSet,
    v: Value,
) -> Option<SmallVec<[Block; 8]>> {
    let v = f.resolve(v);
    let def = match f.value_def(v) {
        ValueDef::Param(b, _) => b,
        ValueDef::Result(i, _) => blocks_of[i.index()],
        ValueDef::Alias(_) => return None,
    };
    // The terminator is the last of a block's instructions.
    let uses = |b: Block| {
        let mut used = false;
        for &i in f.block_insts(b) {
            f.for_each_arg(i, |a| used |= f.resolve(a) == v);
        }
        used
    };
    let mut cone: SmallVec<[Block; 8]> = SmallVec::new();
    let mut seen: FxHashMap<Block, ()> = FxHashMap::default();
    let mut work: SmallVec<[Block; 8]> =
        f.layout.iter().copied().filter(|&b| !in_loop.contains(b.index()) && uses(b)).collect();
    while let Some(b) = work.pop() {
        if seen.insert(b, ()).is_some() {
            continue;
        }
        if !dt.dominates(def, b) {
            return None;
        }
        if in_loop.contains(b.index()) {
            continue;
        }
        cone.push(b);
        if cone.len() > MAX_EXPORTED_PARAMS {
            return None;
        }
        for &p in cfg.preds(b) {
            work.push(p);
        }
    }
    Some(cone)
}

/// Gives every block of each cone a parameter for the value, passes it on
/// every incoming edge (the loop's own value from the loop, the
/// predecessor's parameter from outside it) and uses it in the block.
fn export_outside_uses(f: &mut Function, uses: &[OutsideUse], in_loop: &BitSet) {
    let mut by_block: FxHashMap<Block, SmallVec<[(Value, Value); 2]>> = FxHashMap::default();
    for u in uses {
        for &b in &u.cone {
            let p = f.append_block_param(b, f.value_type(u.value));
            by_block.entry(b).or_default().push((u.value, p));
        }
    }
    for (&b, params) in &by_block {
        for &(v, p) in params {
            let mut m: FxHashMap<Value, Value> = FxHashMap::default();
            m.insert(f.resolve(v), p);
            // The terminator is among them.
            let insts: SmallVec<[Inst; 8]> = SmallVec::from_slice(f.block_insts(b));
            for i in insts {
                crate::unroll::remap_inst(f, i, &m);
            }
        }
    }
    let layout = f.layout.clone();
    for (&b, params) in &by_block {
        let old = f.block_params(b).len() - params.len();
        for &p in &layout {
            let Some(t) = f.terminator(p) else { continue };
            if !(0..num_edges(f, t)).any(|e| edge(f, t, e).block == b) {
                continue;
            }
            for e in 0..num_edges(f, t) {
                if edge(f, t, e).block != b {
                    continue;
                }
                let mut args: SmallVec<[Value; 8]> =
                    f.list(edge(f, t, e).args).iter().copied().collect();
                debug_assert_eq!(args.len(), old);
                for &(v, _) in params {
                    let pass = if in_loop.contains(p.index()) {
                        f.resolve(v)
                    } else {
                        by_block[&p].iter().find(|&&(w, _)| w == v).map(|&(_, q)| q).expect("cone is predecessor-closed")
                    };
                    args.push(pass);
                }
                let args = f.make_list(&args);
                *edge_mut(f, t, e) = BlockCall { block: b, args };
            }
        }
    }
}

/// Gives every switch of the layout, reachable or not, a table of its own.
/// Unswitching changes the edges of switches in place, and so does the
/// cleanup after it (`cfg_simplify` makes a covered case the default,
/// `instcombine` drops the cases a zero-extended selector cannot reach):
/// a switch sharing the table would change too. The copies and the
/// preheader that unswitching adds get tables of their own.
fn own_switch_tables(f: &mut Function) {
    let mut seen = BitSet::new(f.switches.len());
    for bi in 0..f.layout.len() {
        let Some(t) = f.terminator(f.layout[bi]) else { continue };
        let InstData::Switch { arg, table } = *f.inst(t) else { continue };
        if !seen.insert(table.index()) {
            // A deep copy: the edges' argument lists are private too.
            let table = f.copy_switch(table);
            f.insts[t.index()] = InstData::Switch { arg, table };
        }
    }
}

// Wave29.unswitch_eq: dispatch once on the invariant, then follow the
// selected edge (including its arguments) at each matching switch.
fn unswitch(f: &mut Function, c: &Candidate) -> SmallVec<[Block; 4]> {
    let h = c.header;
    if !c.outs.is_empty() {
        let mut in_loop = BitSet::new(f.blocks.len());
        for &b in &c.blocks {
            in_loop.insert(b.index());
        }
        export_outside_uses(f, &c.outs, &in_loop);
    }
    let orig = *f.inst(c.branch);
    let targets: SmallVec<[_; 4]> = c.edges.iter().map(|&e| edge(f, c.branch, e)).collect();
    let mut headers = SmallVec::<[Block; 4]>::new();
    headers.push(h);
    for (i, &arm) in c.edges.iter().enumerate().skip(1) {
        let blocks = c.arms.get(i).unwrap_or(&c.blocks);
        let bmap = crate::tagsplit::clone_blocks(f, blocks);
        headers.push(bmap[&h]);
        for b in std::iter::once(&c.branch_block).chain(&c.repeats) {
            if let Some(&bc) = bmap.get(b) {
                let t = f.terminator(bc).expect("cloned branch");
                f.insts[t.index()] = InstData::Jump { dest: edge(f, t, arm) };
            }
        }
    }
    for b in std::iter::once(&c.branch_block).chain(&c.repeats) {
        let t = f.terminator(*b).expect("original branch");
        f.insts[t.index()] = InstData::Jump { dest: edge(f, t, c.edges[0]) };
    }
    // A new preheader picks the copy with the same branch.
    let ph = f.create_block();
    let tys: SmallVec<[Type; 4]> = f.block_params(h).iter().map(|&p| f.value_type(p)).collect();
    let params: SmallVec<[Value; 4]> = tys.iter().map(|&t| f.append_block_param(ph, t)).collect();
    let copy = |f: &Function, bc: BlockCall| {
        headers[targets.iter().position(|&t| same_dest(f, bc, t)).expect("representative edge")]
    };
    // Every edge of the preheader gets its own argument list (pool
    // ownership, `forge_ir::verify::check_pool_ownership`).
    let term = match orig {
        InstData::Brif { cond, then_dest, else_dest } => InstData::Brif {
            cond: if let Some((j, k)) = c.entry_cmp {
                let cmp = InstData::Icmp { cc: IntCC::Eq, args: [params[j], k] };
                let i = f.make_inst(cmp, &[f.value_type(cond)]);
                f.append_inst(ph, i);
                f.first_result(i)
            } else {
                cond
            },
            then_dest: f.block_call(copy(f, then_dest), &params),
            else_dest: f.block_call(copy(f, else_dest), &params),
        },
        InstData::Switch { arg, table } => {
            let t = f.switches[table.index()].clone();
            let cases = t.cases.iter().map(|&(v, bc)| (v, f.block_call(copy(f, bc), &params))).collect();
            let default = f.block_call(copy(f, t.default), &params);
            InstData::Switch { arg, table: f.create_switch(SwitchData { cases, default }) }
        }
        _ => unreachable!(),
    };
    let j = f.make_inst(term, &[]);
    f.append_inst(ph, j);
    edge_mut(f, c.entry.0, c.entry.1).block = ph;
    let pos = f.layout.iter().position(|&x| x == h).unwrap();
    f.layout.insert(pos, ph);
    pipe_fast_mark_cfg_dirty();
    headers
}

const MAX_GUARD_ROUNDS: usize = 16;
const MAX_EXIT_HOISTS: usize = 16;

/// Zero-clone hoisting of pure must-exec loop-invariant exit guards, plus
/// targeted preheader guarding of top-tested loops that unlock post-rotate
/// LICM of guaranteed non-slot loads or invariant exit-guard hoisting
/// (`wave16_upstream_licm_guard_polyiv_runroll.lean` T1–T11).
pub fn hoist_guards(f: &mut Function, cx: &PassCtx) -> bool {
    if !may_have_loops(f) {
        return false;
    }
    let mut guarded = false;
    if cx.level >= crate::OptLevel::O2 && f.opt_size == OptSize::None {
        for _ in 0..MAX_GUARD_ROUNDS {
            if !guard_one_loop_for_hoist(f, cx) {
                break;
            }
            guarded = true;
        }
    }
    let mut hoisted_exit = false;
    for _ in 0..MAX_EXIT_HOISTS {
        if !hoist_one_invariant_exit(f) {
            break;
        }
        hoisted_exit = true;
    }
    if guarded || hoisted_exit {
        crate::run_pass("rotate", f, cx);
        crate::run_pass("cfg_simplify", f, cx);
        crate::run_pass("dce", f, cx);
        true
    } else {
        false
    }
}

struct InvariantExit {
    br_block: Block,
    cond: Value,
    exit_is_then: bool,
    exit_dest: BlockCall,
    stay_dest: BlockCall,
}

struct GuardPlan {
    loop_idx: usize,
    ph: Block,
    exit: Block,
    exit_edge_idx: usize,
    ht: Inst,
    outside_h_vals: SmallVec<[Value; 4]>,
}

struct LoopCtx<'a> {
    cfg: &'a Cfg,
    dt: &'a DomTree,
    blocks_of: &'a [Block],
    in_loop: &'a BitSet,
}

/// Walks a pure single-entry linear chain from `start` (at most 4 blocks inside
/// `in_loop`) looking for a `Brif(inv_cond, exit_dest, stay_dest)` whose exit
/// target and reachable outside region use zero values defined inside `in_loop`.
fn find_pure_invariant_exit(
    f: &Function,
    lctx: &LoopCtx<'_>,
    header: Block,
    ph: Block,
    start: Block,
) -> Option<InvariantExit> {
    let LoopCtx { cfg, dt, blocks_of, in_loop } = *lctx;
    let mut cur = start;
    let mut prev: Option<Block> = None;
    let mut seen: SmallVec<[Block; 4]> = SmallVec::new();
    for _ in 0..4 {
        if !in_loop.contains(cur.index()) || seen.contains(&cur) {
            return None;
        }
        if let Some(p) = prev
            && (cur == header || cfg.preds(cur) != [p])
        {
            return None;
        }
        seen.push(cur);
        let insts = f.block_insts(cur);
        let (&term, body) = insts.split_last()?;
        if !body.iter().all(|&i| f.inst(i).is_pure()) {
            return None;
        }
        match *f.inst(term) {
            InstData::Jump { dest } => {
                if in_loop.contains(dest.block.index()) && dest.block != header {
                    prev = Some(cur);
                    cur = dest.block;
                    continue;
                }
                return None;
            }
            InstData::Brif { cond, then_dest, else_dest } => {
                let (tin, ein) = (
                    in_loop.contains(then_dest.block.index()),
                    in_loop.contains(else_dest.block.index()),
                );
                if tin == ein {
                    return None;
                }
                let (exit_is_then, exit_dest, stay_dest) = if !tin {
                    (true, then_dest, else_dest)
                } else {
                    (false, else_dest, then_dest)
                };
                if stay_dest.block == header {
                    return None;
                }
                let cond = f.resolve(cond);
                if const_of(f, cond).is_some() {
                    return None;
                }
                let cb = value_block(f, blocks_of, cond)?;
                if in_loop.contains(cb.index()) || !dt.dominates(cb, ph) {
                    return None;
                }
                for &a in f.list(exit_dest.args) {
                    let a = f.resolve(a);
                    let ab = value_block(f, blocks_of, a)?;
                    if in_loop.contains(ab.index()) || !dt.dominates(ab, ph) {
                        return None;
                    }
                }
                if f.block_insts(exit_dest.block).iter().any(|&i| matches!(*f.inst(i), InstData::LandingPad)) {
                    return None;
                }
                // Airtight SSA dominance check: no block reachable from `exit_dest`
                // may use any value defined inside the loop or re-enter the loop.
                let mut vis = BitSet::new(f.blocks.len());
                let mut work: SmallVec<[Block; 16]> = SmallVec::new();
                vis.insert(exit_dest.block.index());
                work.push(exit_dest.block);
                while let Some(xb) = work.pop() {
                    if in_loop.contains(xb.index()) {
                        return None;
                    }
                    for &i in f.block_insts(xb) {
                        let mut uses_loop_val = false;
                        f.for_each_arg(i, |a| {
                            if let Some(db) = value_block(f, blocks_of, f.resolve(a))
                                && in_loop.contains(db.index())
                            {
                                uses_loop_val = true;
                            }
                        });
                        if uses_loop_val {
                            return None;
                        }
                    }
                    for s in f.successors(xb) {
                        if !vis.contains(s.index()) {
                            vis.insert(s.index());
                            work.push(s);
                        }
                    }
                }
                return Some(InvariantExit { br_block: cur, cond, exit_is_then, exit_dest, stay_dest });
            }
            _ => return None,
        }
    }
    None
}

/// Checks whether rotating a top-tested loop (making `body` the guaranteed
/// entry block) would unlock LICM hoisting of at least one non-slot scalar load.
fn has_hoistable_guaranteed_load(
    f: &Function,
    cx: &PassCtx,
    lctx: &LoopCtx<'_>,
    l: &forge_ir::analysis::Loop,
    body: Block,
) -> bool {
    let LoopCtx { dt, blocks_of, in_loop, .. } = *lctx;
    let h = l.header;
    // Only guard for LICM when `rotate_one` will actually rotate the loop
    // (the loop is left only from `h`).
    if l.blocks.iter().any(|&x| x != h && f.successors(x).iter().any(|s| !in_loop.contains(s.index()))) {
        return false;
    }
    let mut writes: SmallVec<[(crate::alias::Loc, Block, Inst); 8]> = SmallVec::new();
    let mut calls: SmallVec<[Inst; 8]> = SmallVec::new();
    for &b in &l.blocks {
        for &i in f.block_insts(b) {
            match *f.inst(i) {
                InstData::Store { addr, offset, value, .. } => {
                    if writes.len() >= 64 {
                        return false;
                    }
                    writes.push((crate::alias::loc(f, addr, offset as i64, f.value_type(value).bytes() as u64), b, i));
                }
                InstData::MemOp { args: [d, _, n], .. } => {
                    if writes.len() >= 64 {
                        return false;
                    }
                    let len = iconst_of(f, n).map_or(u64::MAX, |(_, k)| k as u64);
                    writes.push((crate::alias::loc(f, d, 0, len), b, i));
                }
                InstData::Lifetime { slot, .. } => {
                    if writes.len() >= 64 {
                        return false;
                    }
                    let size = u64::from(f.slots[slot.index()].size);
                    writes.push((crate::alias::Loc { base: crate::alias::Base::Slot(slot), off: 0, size }, b, i));
                }
                ref d @ (InstData::Call { .. } | InstData::CallIndirect { .. }) => {
                    if crate::fnattr::inst_clobbers(cx, d) {
                        if calls.len() >= 16 {
                            return false;
                        }
                        calls.push(i);
                    }
                }
                ref d if d.is_sync_barrier() || d.writes_memory() => return false,
                _ => {}
            }
        }
    }
    let mut body_blocks: SmallVec<[Block; 16]> = l
        .blocks
        .iter()
        .copied()
        .filter(|&b| b != h && dt.is_reachable(b))
        .collect();
    body_blocks.sort_unstable_by_key(|b| dt.rpo_index[b.index()]);
    if body_blocks.first() != Some(&body) {
        return false;
    }
    let mut block_pos = vec![usize::MAX; f.blocks.len()];
    let mut must_exec = BitSet::new(f.blocks.len());
    let mut must_exec_no_write = BitSet::new(f.blocks.len());
    crate::licm::compute_must_exec(f, cx, &body_blocks, &mut block_pos, &mut must_exec, &mut must_exec_no_write);
    let mut alias: Option<crate::alias::AliasInfo> = None;
    for &b in &body_blocks {
        let n = f.blocks[b.index()].insts.len();
        let mut prefix_safe = must_exec.contains(b.index());
        let mut prefix_no_write = must_exec_no_write.contains(b.index());
        for k in 0..n.saturating_sub(1) {
            let i = f.blocks[b.index()].insts[k];
            let d = *f.inst(i);
            let guaranteed = prefix_safe;
            let no_prior_write = prefix_no_write;
            prefix_safe &= crate::licm::transfer_safe_inst(f, cx, &d);
            prefix_no_write &= crate::licm::transfer_no_write_inst(f, cx, &d);
            if !guaranteed {
                break;
            }
            let InstData::Load { ty, flags, addr, offset } = d else { continue };
            if flags.contains(MemFlags::VOLATILE) || ty.is_vector() {
                continue;
            }
            if !(flags.contains(MemFlags::NOTRAP) || no_prior_write) {
                continue;
            }
            let addr_inv = const_of(f, addr).is_some()
                || value_block(f, blocks_of, f.resolve(addr)).is_some_and(|ab| !in_loop.contains(ab.index()));
            if !addr_inv {
                continue;
            }
            let loc = crate::alias::loc(f, addr, offset as i64, ty.bytes() as u64);
            if matches!(loc.base, crate::alias::Base::Slot(_)) {
                continue;
            }
            if writes.iter().any(|&(w, _, _)| w.base == loc.base && w.base != crate::alias::Base::Unknown && w.overlaps(&loc, f.ptr_32)) {
                continue;
            }
            if !writes.is_empty() || !calls.is_empty() {
                let a = alias.get_or_insert_with(|| crate::alias::AliasInfo::compute_with_lower_bounds_rpo(f, &dt.rpo, cx));
                if writes.iter().any(|&(w, wb, wi)| a.may_alias_at(wb, wi, &w, &loc))
                    || calls.iter().any(|&c| a.call_may_write(f, cx, c, &loc))
                {
                    continue;
                }
            }
            return true;
        }
    }
    false
}

/// Guards one top-tested innermost loop whose body contains a hoistable
/// invariant exit guard or guaranteed non-slot load, so `hoist_one_invariant_exit`,
/// `rotate`, and post-rotate `licm` can eliminate the per-iteration work.
fn guard_one_loop_for_hoist(f: &mut Function, cx: &PassCtx) -> bool {
    let Some(entry) = f.entry_block() else { return false };
    let ana = analyses_loops(f);
    let (cfg, dt, li) = (&ana.cfg, ana.dt(), ana.li());
    let blocks_of = inst_blocks(f);
    let mut plan: Option<GuardPlan> = None;
    'loops: for (idx, l) in li.loops.iter().enumerate().rev() {
        let h = l.header;
        if h == entry || f.blocks[h.index()].cold {
            continue;
        }
        if li.loops.iter().any(|other| other.parent == Some(idx as u32)) {
            continue;
        }
        let mut in_loop = BitSet::new(f.blocks.len());
        for &b in &l.blocks {
            in_loop.insert(b.index());
        }
        // Single preheader ending in Jump(h), single latch != h ending in Jump(h).
        let mut outside = cfg.preds(h).iter().copied().filter(|p| !in_loop.contains(p.index()));
        let (Some(ph), None) = (outside.next(), outside.next()) else { continue };
        if !dt.is_reachable(ph) {
            continue;
        }
        if !matches!(f.terminator(ph).map(|t| *f.inst(t)), Some(InstData::Jump { dest }) if dest.block == h) {
            continue;
        }
        // Skip loops already guarded on entry (`rotate` handles them directly).
        if crate::rotate::guarded_stay_body(f, cfg, &in_loop, h, ph).is_some() {
            continue;
        }
        let mut latches = cfg.preds(h).iter().copied().filter(|p| in_loop.contains(p.index()));
        let (Some(latch), None) = (latches.next(), latches.next()) else { continue };
        if latch == h || !matches!(f.terminator(latch).map(|t| *f.inst(t)), Some(InstData::Jump { dest }) if dest.block == h) {
            continue;
        }
        for &b in &l.blocks {
            if f.block_insts(b).iter().any(|&i| matches!(*f.inst(i), InstData::LandingPad))
                || f.terminator(b).is_some_and(|t| matches!(*f.inst(t), InstData::Invoke { .. }))
            {
                continue 'loops;
            }
        }
        let Some((&ht, test)) = f.block_insts(h).split_last() else { continue };
        if test.is_empty() || test.len() > 4 || !test.iter().all(|&i| f.inst(i).is_pure() && f.num_results(i) == 1) {
            continue;
        }
        let InstData::Brif { cond, then_dest, else_dest } = *f.inst(ht) else { continue };
        // `rotate::guarded` requires the header condition to be an Icmp in `h`.
        let cond_r = f.resolve(cond);
        let ValueDef::Result(ci, 0) = f.value_def(cond_r) else { continue };
        if !test.contains(&ci) || !matches!(*f.inst(ci), InstData::Icmp { .. }) {
            continue;
        }
        let (body_dest, exit_dest, exit_edge_idx) = match (
            in_loop.contains(then_dest.block.index()),
            in_loop.contains(else_dest.block.index()),
        ) {
            (true, false) => (then_dest, else_dest, 1usize),
            (false, true) => (else_dest, then_dest, 0usize),
            _ => continue,
        };
        let body = body_dest.block;
        let exit = exit_dest.block;
        if body == h || !body_dest.args.is_empty() || cfg.preds(body) != [h] {
            continue;
        }
        // No header test instruction used in the loop body.
        for &b in &l.blocks {
            if b == h {
                continue;
            }
            for &i in f.block_insts(b) {
                let mut uses_test = false;
                f.for_each_arg(i, |a| {
                    if let ValueDef::Result(di, _) = f.value_def(f.resolve(a)) {
                        uses_test |= test.contains(&di);
                    }
                });
                if uses_test {
                    continue 'loops;
                }
            }
        }
        // Check outside uses of `h`'s params/test results.
        let of_header = |v: Value| match f.value_def(f.resolve(v)) {
            ValueDef::Param(b, _) => b == h,
            ValueDef::Result(i, _) => test.contains(&i),
            ValueDef::Alias(_) => false,
        };
        let mut outside_h_vals: SmallVec<[Value; 4]> = SmallVec::new();
        let mut outside_ok = true;
        for &b in f.layout.iter().filter(|b| !in_loop.contains(b.index()) && dt.is_reachable(**b)) {
            let mut b_uses = false;
            for &i in f.block_insts(b) {
                f.for_each_arg(i, |a| {
                    let a = f.resolve(a);
                    if of_header(a) {
                        b_uses = true;
                        if !outside_h_vals.contains(&a) {
                            outside_h_vals.push(a);
                        }
                    }
                });
            }
            if b_uses && !dt.dominates(exit, b) {
                outside_ok = false;
                break;
            }
        }
        if !outside_ok {
            continue;
        }
        if !outside_h_vals.is_empty()
            && (cfg.preds(exit) != [h]
                || then_dest.block == else_dest.block
                || f.block_params(exit).len() + outside_h_vals.len() > MAX_BLOCK_PARAMS)
        {
            continue;
        }
        let lctx = LoopCtx { cfg, dt, blocks_of: &blocks_of, in_loop: &in_loop };
        let win_exit = find_pure_invariant_exit(f, &lctx, h, ph, body).is_some();
        let win_load = !win_exit && has_hoistable_guaranteed_load(f, cx, &lctx, l, body);
        if win_exit || win_load {
            plan = Some(GuardPlan { loop_idx: idx, ph, exit, exit_edge_idx, ht, outside_h_vals });
            break;
        }
    }
    let Some(GuardPlan { loop_idx: idx, ph, exit, exit_edge_idx, ht, outside_h_vals }) = plan else {
        return false;
    };
    let l = li.loops[idx].clone();
    let mut in_loop = BitSet::new(f.blocks.len());
    for &b in &l.blocks {
        in_loop.insert(b.index());
    }
    drop(ana);
    if !outside_h_vals.is_empty() {
        let mut repl: SmallVec<[(Value, Value); 4]> = SmallVec::new();
        for &hv in &outside_h_vals {
            let ep = f.append_block_param(exit, f.value_type(hv));
            repl.push((hv, ep));
        }
        append_edge_args(f, ht, exit_edge_idx, &outside_h_vals);
        let outside_blocks: Vec<Block> = f
            .layout
            .iter()
            .copied()
            .filter(|b| !in_loop.contains(b.index()))
            .collect();
        for b in outside_blocks {
            let insts: SmallVec<[Inst; 16]> = SmallVec::from_slice(f.block_insts(b));
            for i in insts {
                resolve_args(f, i);
                f.map_args(i, |v| {
                    repl.iter().find(|&&(old, _)| old == v).map_or(v, |&(_, ep)| ep)
                });
            }
        }
    }
    let _q = crate::promote::guard(f, &l, ph);
    true
}

/// Zero-clone hoisting of one pure must-exec loop-invariant exit `Brif` to the
/// loop's preheader (`wave16_upstream_licm_guard_polyiv_runroll.lean` T7–T11).
fn hoist_one_invariant_exit(f: &mut Function) -> bool {
    let ana = analyses_loops(f);
    let (cfg, dt, li) = (&ana.cfg, ana.dt(), ana.li());
    let blocks_of = inst_blocks(f);
    let mut found: Option<(Block, BlockCall, InvariantExit)> = None;
    for l in li.loops.iter().rev() {
        let h = l.header;
        if f.blocks[h.index()].cold {
            continue;
        }
        let mut in_loop = BitSet::new(f.blocks.len());
        for &b in &l.blocks {
            in_loop.insert(b.index());
        }
        let mut outside = cfg.preds(h).iter().copied().filter(|p| !in_loop.contains(p.index()));
        let (Some(ph), None) = (outside.next(), outside.next()) else { continue };
        if !dt.is_reachable(ph) {
            continue;
        }
        let Some(pterm) = f.terminator(ph) else { continue };
        let InstData::Jump { dest: ph_dest } = *f.inst(pterm) else { continue };
        if ph_dest.block != h {
            continue;
        }
        let lctx = LoopCtx { cfg, dt, blocks_of: &blocks_of, in_loop: &in_loop };
        if let Some(inv) = find_pure_invariant_exit(f, &lctx, h, ph, h) {
            found = Some((ph, ph_dest, inv));
            break;
        }
        if let Some(body) = crate::rotate::guarded_stay_body(f, cfg, &in_loop, h, ph)
            && let Some(inv) = find_pure_invariant_exit(f, &lctx, h, ph, body)
        {
            found = Some((ph, ph_dest, inv));
            break;
        }
    }
    drop(ana);
    let Some((ph, ph_dest, inv)) = found else { return false };
    let eargs: SmallVec<[Value; 4]> = SmallVec::from_slice(f.list(inv.exit_dest.args));
    let new_exit = f.block_call(inv.exit_dest.block, &eargs);
    let q = f.create_block();
    f.blocks[q.index()].cold = f.blocks[ph.index()].cold;
    let qj = f.make_inst(InstData::Jump { dest: ph_dest }, &[]);
    f.append_inst(q, qj);
    let q_call = f.block_call(q, &[]);
    let (then_dest, else_dest) = if inv.exit_is_then {
        (new_exit, q_call)
    } else {
        (q_call, new_exit)
    };
    let br = f.make_inst(InstData::Brif { cond: inv.cond, then_dest, else_dest }, &[]);
    let ph_insts = &mut f.blocks[ph.index()].insts;
    ph_insts.pop();
    ph_insts.push(br);
    let pos = f.layout.iter().position(|&b| b == ph).map_or(f.layout.len(), |p| p + 1);
    f.layout.insert(pos, q);
    let sargs: SmallVec<[Value; 4]> = SmallVec::from_slice(f.list(inv.stay_dest.args));
    let stay_call = f.block_call(inv.stay_dest.block, &sargs);
    let sj = f.make_inst(InstData::Jump { dest: stay_call }, &[]);
    let br_insts = &mut f.blocks[inv.br_block.index()].insts;
    br_insts.pop();
    br_insts.push(sj);
    pipe_fast_mark_cfg_dirty();
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{OptLevel, PassCtx, run_pass, run_passes};
    use forge_interp::{Val, check_refines, run_outcome};
    use forge_ir::{parse::parse_module, verify::verify_module};

    /// A counted loop `for i in 0..n` that
    /// * branches on the loop-invariant `sel` between two loading arms,
    /// * then on the varying `p == 0.0` between two float arms,
    /// * and stores the result at `buf[i]`.
    ///
    /// `drive` points `a` and `b` at other parts of `@mem`.
    fn source() -> String {
        let mut bytes = Vec::new();
        for j in 0..96 {
            let x = match j / 32 {
                0 => j as f64 * 0.25 - 2.0,
                1 => 1.5 - (j % 32) as f64 * 0.125,
                _ => (j % 5) as f64 - 1.0,
            };
            bytes.extend(x.to_le_bytes());
        }
        let data: String = bytes.iter().map(|b| format!("\\{b:02x}")).collect();
        format!(
            r#"
data @mem local data align 16 = "{data}"
func @kernel(i64, i64, i64, i64, i8) local {{
block0(buf: i64, n: i64, a: i64, b: i64, sel: i8):
  zero = iconst.i64 0
  jump block1(zero)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block8
block2:
  sh = iconst.i64 3
  off = ishl i, sh
  brif sel, block3, block4
block3:
  pa = iadd a, off
  xa = load.f64 notrap pa
  jump block5(xa)
block4:
  pb = iadd b, off
  xb = load.f64 notrap pb
  jump block5(xb)
block5(p: f64):
  z = fconst.f64 0x0
  iszero = fcmp eq p, z
  brif iszero, block6, block7
block6:
  d = fconst.f64 0x3fd8000000000000
  jump block9(d)
block7:
  sq = fmul p, p
  jump block9(sq)
block8:
  return
block9(v: f64):
  pd = iadd buf, off
  store notrap v, pd
  one = iconst.i64 1
  next = iadd i, one
  jump block1(next)
}}
func @drive(i64, i8) export {{
block0(n: i64, sel: i8):
  buf = symbol_addr @mem
  c256 = iconst.i64 256
  a = iadd buf, c256
  c512 = iconst.i64 512
  b = iadd buf, c512
  call @kernel(buf, n, a, b, sel)
  return
}}
"#
        )
    }

    /// The module before and after `passes` ran on `kernel`.
    fn optimize(source: &str, passes: &[&str]) -> (Module, Module) {
        let original = parse_module(source).unwrap();
        verify_module(&original).unwrap();
        let mut optimized = original.clone();
        let cx = PassCtx { decls: &optimized.decls, level: OptLevel::O2, attrs: None };
        let kernel = optimized.decls.func_by_name("kernel").unwrap();
        run_passes(passes, optimized.bodies[kernel.index()].as_mut().unwrap(), &cx);
        verify_module(&optimized).unwrap();
        (original, optimized)
    }

    fn kernel(m: &Module) -> &Function {
        m.body(m.decls.func_by_name("kernel").unwrap()).unwrap()
    }

    fn vector_ops(m: &Module) -> Vec<InstData> {
        let f = kernel(m);
        f.layout_insts().map(|(_, i)| *f.inst(i)).filter(|d| matches!(d, InstData::VBinary { .. } | InstData::VSelect { .. })).collect()
    }

    fn has_vector_mul(m: &Module) -> bool {
        vector_ops(m).iter().any(|d| matches!(*d, InstData::VBinary { op: BinaryOp::Fmul, shape: VecShape::F64x2, .. }))
    }

    /// Same results, stores and traps in the optimized module.
    fn check_over_grid(source: &str, passes: &[&str]) {
        let (original, optimized) = optimize(source, passes);
        let driver = original.decls.func_by_name("drive").unwrap();
        for sel in [0i8, 1, 2] {
            for n in [0i64, 1, 2, 3, 4, 7, 8, 9, 16, 17, 31, 32] {
                let args = [Val::i64(n), Val::i8(sel)];
                let before = run_outcome(&original, driver, &args, 100_000);
                let after = run_outcome(&optimized, driver, &args, 100_000);
                check_refines(&before, &after).unwrap_or_else(|e| panic!("n={n} sel={sel}: {e}"));
            }
        }
    }

    const TO_VECTORIZE: &[&str] = &["loop_unswitch", "cfg_simplify", "instcombine", "dce", "ifconv", "loop_vectorize"];

    #[test]
    fn an_invariant_diamond_is_unswitched_so_the_loop_vectorizes() {
        let source = source();
        // The loading arms are not pure, so if-conversion leaves the
        // invariant diamond alone: the loop is not one chain and stays scalar.
        let (_, plain) = optimize(&source, &["cfg_simplify", "instcombine", "dce", "ifconv", "loop_vectorize"]);
        assert!(vector_ops(&plain).is_empty(), "{}", kernel(&plain));

        // Unswitched, each copy is a chain: if-conversion flattens the
        // varying float diamond and the loop vectorizes.
        let (_, optimized) = optimize(&source, TO_VECTORIZE);
        assert!(has_vector_mul(&optimized), "{}", kernel(&optimized));
        // Both copies keep the scalar loop as the fallback.
        check_over_grid(&source, TO_VECTORIZE);
    }

    #[test]
    fn final_item_uses_the_updated_accumulator_and_the_actual_flag() {
        let src = r#"
func @kernel(i64, i64) -> i64 export {
block0(n: i64, seed: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  jump block1(zero, seed, zero)
block1(i: i64, acc: i64, done: i64):
  brif done, block6(acc), block2
block2:
  last = icmp eq i, n
  brif last, block3, block4
block3:
  jump block5(one, seed)
block4:
  jump block5(done, i)
block5(flag: i64, value: i64):
  next = iadd acc, value
  j = iadd i, one
  jump block1(j, next, flag)
block6(out: i64):
  return out
}
"#;
        for (source, expected) in [
            (src.to_owned(), true),
            (src.replace("block5(one, seed)", "block5(seed, seed)"), false),
            (src.replace("return out", "return acc"), false),
        ] {
            let orig = parse_module(&source).unwrap();
            verify_module(&orig).unwrap();
            let mut m = orig.clone();
            let id = m.decls.func_by_name("kernel").unwrap();
            let f = m.bodies[id.index()].as_mut().unwrap();
            assert_eq!(thread_final_item(f, f.layout[1]).is_some(), expected);
            verify_module(&m).unwrap();
            for n in [0, 1, 2, 9, 17] {
                for seed in [1, -1, 0, 13, i64::MIN, i64::MAX] {
                    if !expected && seed == 0 {
                        continue;
                    }
                    let args = [Val::i64(n), Val::i64(seed)];
                    check_refines(&run_outcome(&orig, id, &args, 5000), &run_outcome(&m, id, &args, 5000)).unwrap();
                }
            }
        }
    }

    #[test]
    fn a_changing_index_must_stay_on_its_side_of_the_sentinel() {
        let src = r#"
func @kernel(i64, i64, i64) -> i64 export {
block0(n: i64, init: i64, seed: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  two = iconst.i64 2
  sentinel = iconst.i64 -1
  jump block1(zero, init, seed)
block1(i: i64, state: i64, acc: i64):
  mode = icmp eq state, sentinel
  brif mode, block2, block5
block2:
  done = icmp eq i, n
  brif done, block9, block3
block3:
  start = bxor acc, seed
  x = iadd start, i
  jump block4(zero, x)
block4(j: i64, a: i64):
  nj = iadd j, one
  na = iadd a, nj
  stop = icmp eq nj, two
  brif stop, block8(na, sentinel), block4(nj, na)
block5:
  finished = icmp eq i, n
  brif finished, block9, block6
block6:
  b = iadd state, acc
  c = bxor b, i
  d = imul c, two
  bit = band i, one
  odd = icmp ne bit, zero
  brif odd, block8(d, zero), block7
block7:
  jump block8(c, one)
block8(r: i64, next: i64):
  ni = iadd i, one
  jump block1(ni, next, r)
block9:
  return acc
}
"#;
        for (source, expected) in [
            (src.to_owned(), true),
            (src.replace("c, one)", "c, sentinel)"), false),
            (src.replace("d, zero)", "d, seed)"), false),
            (src.replace("na, sentinel)", "na, one)"), false),
        ] {
            let orig = parse_module(&source).unwrap();
            verify_module(&orig).unwrap();
            let mut m = orig.clone();
            let id = m.decls.func_by_name("kernel").unwrap();
            let cx = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
            assert_eq!(run(m.bodies[id.index()].as_mut().unwrap(), &cx), expected, "{}", kernel(&m));
            verify_module(&m).unwrap();
            for n in [0, 1, 2, 7, 19] {
                for init in [-1, 0, 1, 9, i64::MIN, i64::MAX] {
                    for seed in [-1, 0, 31, i64::MIN, i64::MAX] {
                        let args = [Val::i64(n), Val::i64(init), Val::i64(seed)];
                        check_refines(&run_outcome(&orig, id, &args, 5000), &run_outcome(&m, id, &args, 5000)).unwrap();
                    }
                }
            }
        }
    }

    #[test]
    fn invariant_switch_partitions_a_nest_and_keeps_the_trap_conditional() {
        let src = r#"
func @kernel(i64, i64, i64) -> i64 export {
block0(n: i64, tag: i64, seed: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  two = iconst.i64 2
  jump block1(zero, seed)
block1(i: i64, acc: i64):
  done = icmp eq i, n
  brif done, block9, block2
block2:
  switch tag, block8 [0: block3, 1: block4, 2: block5]
block3:
  a = iadd acc, one
  b = bxor a, seed
  c = iadd b, i
  d = imul c, two
  jump block7(d)
block4:
  x = iadd i, two
  y = imul x, acc
  z = bxor y, i
  w = iadd z, one
  jump block7(w)
block5:
  switch tag, block8 [0: block3, 1: block4, 2: block6(zero, acc)]
block6(j: i64, a2: i64):
  j2 = iadd j, one
  a3 = iadd a2, j2
  stop = icmp eq j2, two
  brif stop, block7(a3), block6(j2, a3)
block7(r: i64):
  ni = iadd i, one
  jump block1(ni, r)
block8: cold
  trap 1
block9:
  return acc
}
"#;
        for (source, expected) in [
            (src.to_owned(), true),
            (src.replace("switch tag", "switch i"), false),
            // Different case labels: specialization by edge number is invalid.
            (src.replace("2: block6", "3: block6"), false),
        ] {
            let orig = parse_module(&source).unwrap();
            verify_module(&orig).unwrap();
            let mut m = orig.clone();
            let id = m.decls.func_by_name("kernel").unwrap();
            let cx = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
            let changed = run(m.bodies[id.index()].as_mut().unwrap(), &cx);
            assert_eq!(changed, expected, "{}", kernel(&m));
            verify_module(&m).unwrap();
            if expected {
                let f = kernel(&m);
                for l in &analyses_loops(f).li().loops {
                    assert!(l.blocks.iter().all(|&b| !matches!(f.inst(f.terminator(b).unwrap()), InstData::Switch { .. })));
                }
            }
            for n in [0, 1, 2, 7, 19] {
                for tag in [0, 1, 2, 3, -1, i64::MIN, i64::MAX] {
                    for seed in [0, -1, 7, i64::MIN, i64::MAX] {
                        let args = [Val::i64(n), Val::i64(tag), Val::i64(seed)];
                        check_refines(&run_outcome(&orig, id, &args, 5000), &run_outcome(&m, id, &args, 5000)).unwrap();
                    }
                }
            }
        }
    }

    #[test]
    fn an_invariant_switch_is_unswitched_too() {
        let source = source().replace("  brif sel, block3, block4\n", "  switch sel, block4 [0: block3]\n");
        let (_, optimized) = optimize(&source, TO_VECTORIZE);
        assert!(has_vector_mul(&optimized), "{}", kernel(&optimized));
        // Values other than 0 take the default, in the preheader too.
        check_over_grid(&source, TO_VECTORIZE);
    }

    #[test]
    fn the_invariant_branch_is_specialized_in_both_copies() {
        let source = source();
        let mut m = parse_module(&source).unwrap();
        verify_module(&m).unwrap();
        let cx = PassCtx { decls: &m.decls, level: OptLevel::O2, attrs: None };
        let k = m.decls.func_by_name("kernel").unwrap();
        let body = m.bodies[k.index()].as_mut().unwrap();
        let blocks = body.layout.len();
        assert!(run_pass("loop_unswitch", body, &cx));
        assert!(body.layout.len() > blocks);
        forge_ir::verify::verify_function(body, Some(cx.decls)).unwrap();

        // Only the new preheader tests `sel`: both copies took one arm.
        let entry = body.entry_block().unwrap();
        let sel = body.block_params(entry)[4];
        let tests: Vec<Inst> = body
            .layout_insts()
            .filter(|&(_, i)| matches!(*body.inst(i), InstData::Brif { cond, .. } if body.resolve(cond) == sel))
            .map(|(_, i)| i)
            .collect();
        assert_eq!(tests.len(), 1);
        let InstData::Brif { then_dest, else_dest, .. } = *body.inst(tests[0]) else { unreachable!() };
        assert_ne!(then_dest.block, else_dest.block);
        let pb = body.layout.iter().copied().find(|&b| body.block_insts(b).contains(&tests[0])).unwrap();
        let cfg = forge_ir::analysis::Cfg::compute(body);
        // The preheader may have been merged into the entry block.
        assert!(pb == entry || (cfg.preds(pb).len() == 1 && cfg.preds(pb)[0] == entry));
        let dt = forge_ir::analysis::DomTree::compute(body, &cfg);
        let li = forge_ir::analysis::LoopInfo::compute(body, &cfg, &dt);
        for s in [then_dest.block, else_dest.block] {
            assert!(li.loops.iter().any(|l| l.header == s), "{s} is not a loop header");
        }
    }

    #[test]
    fn a_varying_branch_is_not_unswitched() {
        let source = source().replace("  brif sel, block3, block4\n", "  odd = icmp eq i, zero\n  brif odd, block3, block4\n");
        let mut m = parse_module(&source).unwrap();
        verify_module(&m).unwrap();
        let cx = PassCtx { decls: &m.decls, level: OptLevel::O2, attrs: None };
        let k = m.decls.func_by_name("kernel").unwrap();
        assert!(!run_pass("loop_unswitch", m.bodies[k.index()].as_mut().unwrap(), &cx));
    }
    /// The issue's two independent `get()` selectors: `first.get(i)` and
    /// `second.get(i)` each choose between a buffer and a constant-like arm.
    fn two_selector_source() -> String {
        let mut bytes = Vec::new();
        for j in 0..128 {
            let x = match j / 32 {
                0 => j as f64 * 0.25 - 2.0,
                1 => 1.5 - (j % 32) as f64 * 0.125,
                2 => (j % 5) as f64 - 1.0,
                _ => 0.375 * (j % 7) as f64 + 0.5,
            };
            bytes.extend(x.to_le_bytes());
        }
        let data: String = bytes.iter().map(|b| format!("\\{b:02x}")).collect();
        format!(
            r#"
data @mem local data align 16 = "{data}"
func @kernel(i64, i64, i64, i64, i64, i64, i8, i8) local {{
block0(buf: i64, n: i64, a: i64, b: i64, c: i64, d: i64, sel_first: i8, sel_second: i8):
  zero = iconst.i64 0
  jump block1(zero)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block12
block2:
  sh = iconst.i64 3
  off = ishl i, sh
  brif sel_first, block3, block4
block3:
  pa = iadd a, off
  xa = load.f64 notrap pa
  jump block5(xa)
block4:
  pb = iadd b, off
  xb = load.f64 notrap pb
  jump block5(xb)
block5(p: f64):
  brif sel_second, block6, block7
block6:
  pc = iadd c, off
  ya = load.f64 notrap pc
  jump block8(ya)
block7:
  pd = iadd d, off
  yb = load.f64 notrap pd
  jump block8(yb)
block8(q: f64):
  z = fconst.f64 0x0
  iszero = fcmp eq p, z
  brif iszero, block9, block10
block9:
  k = fconst.f64 0x3fd8000000000000
  jump block11(k)
block10:
  diff = fsub q, p
  m = fmul p, diff
  r = fadd p, m
  jump block11(r)
block11(v: f64):
  pbuf = iadd buf, off
  store notrap v, pbuf
  one = iconst.i64 1
  next = iadd i, one
  jump block1(next)
block12:
  return
}}
func @drive(i64, i8, i8) export {{
block0(n: i64, sel_first: i8, sel_second: i8):
  buf = symbol_addr @mem
  c256 = iconst.i64 256
  a = iadd buf, c256
  c512 = iconst.i64 512
  b = iadd buf, c512
  c768 = iconst.i64 768
  c = iadd buf, c768
  c1024 = iconst.i64 1024
  d = iadd buf, c1024
  call @kernel(buf, n, a, b, c, d, sel_first, sel_second)
  return
}}
"#
        )
    }

    #[test]
    fn two_independent_selectors_cover_all_four_families() {
        let source = two_selector_source();
        let (original, optimized) = optimize(&source, crate::pipeline_late(OptLevel::O2));
        let f = kernel(&optimized);
        let vector_loops = f
            .layout
            .iter()
            .filter(|&&b| {
                f.successors(b).contains(&b)
                    && f.block_insts(b)
                        .iter()
                        .any(|&i| matches!(*f.inst(i), InstData::VBinary { op: BinaryOp::Fmul, shape: VecShape::F64x2, .. }))
            })
            .count();
        assert_eq!(vector_loops, 4, "each selector family must vectorize:\n{f}");

        let driver = original.decls.func_by_name("drive").unwrap();
        for sel_first in [0i8, 1] {
            for sel_second in [0i8, 1] {
                for n in [0i64, 1, 2, 3, 4, 7, 8, 9, 16, 17, 31, 32] {
                    let args = [Val::i64(n), Val::i8(sel_first), Val::i8(sel_second)];
                    let before = run_outcome(&original, driver, &args, 100_000);
                    let after = run_outcome(&optimized, driver, &args, 100_000);
                    check_refines(&before, &after)
                        .unwrap_or_else(|e| panic!("n={n} sel_first={sel_first} sel_second={sel_second}: {e}"));
                }
            }
        }
    }

    /// One branch exits a loop and one continues, with a varying loop
    /// guard and bounds check preceding the invariant branch. The exiting
    /// copy must still take a preceding trap or update memory, and the
    /// zero-trip case must execute neither. The post-loop use of `i`
    /// requires the existing export-cone machinery.
    #[test]
    fn invariant_early_exit_preserves_zero_trips_traps_and_stores() {
        let source = r#"
data @mem local data align 8 = "\00\00\00\00\00\00\00\00"
func @kernel(i64, i64, i8) -> i64 export {
block0(n: i64, limit: i64, sel: i8):
  p = symbol_addr @mem
  zero = iconst.i64 0
  store notrap zero, p
  jump block1(zero)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block5
block2:
  ok = icmp ult i, limit
  brif ok, block3, block6
block3:
  old = load.i64 notrap p
  one = iconst.i64 1
  updated = iadd old, one
  store notrap updated, p
  brif sel, block4, block5
block4:
  four = iconst.i64 4
  after = iadd updated, four
  store notrap after, p
  next = iadd i, one
  jump block1(next)
block5:
  return i
block6: cold
  trap 0
}
"#;
        for inverted in [false, true] {
            let source = if inverted {
                source.replace("brif sel, block4, block5", "brif sel, block5, block4")
            } else {
                source.to_owned()
            };
            let mut original = parse_module(&source).unwrap();
            original.decls.x86_64 = true;
            verify_module(&original).unwrap();
            let mut optimized = original.clone();
            let id = optimized.decls.func_by_name("kernel").unwrap();
            let cx = PassCtx { decls: &optimized.decls, level: OptLevel::O3, attrs: None };
            assert!(run(optimized.bodies[id.index()].as_mut().unwrap(), &cx));
            verify_module(&optimized).unwrap();

            let f = kernel(&optimized);
            let cfg = Cfg::compute(f);
            let dt = DomTree::compute(f, &cfg);
            let li = forge_ir::analysis::LoopInfo::compute(f, &cfg, &dt);
            assert_eq!(li.loops.len(), 1, "{f}");
            let sel = f.block_params(f.entry_block().unwrap())[2];
            for &b in &li.loops[0].blocks {
                assert!(!f.terminator(b).is_some_and(|t| {
                    matches!(*f.inst(t), InstData::Brif { cond, .. } if f.resolve(cond) == sel)
                }), "{f}");
            }
            let mut traps = 0;
            for n in [0i64, 1, 2, 7, 16] {
                for limit in [0i64, 1, 2, 7, 16] {
                    for sel in [0i8, 1, 2] {
                        let args = [Val::i64(n), Val::i64(limit), Val::i8(sel)];
                        let before = run_outcome(&original, id, &args, 100_000);
                        let after = run_outcome(&optimized, id, &args, 100_000);
                        traps += usize::from(before.result.is_err());
                        check_refines(&before, &after)
                            .unwrap_or_else(|e| panic!("args={args:?}, inverted={inverted}: {e}"));
                        // A trap in the original is defined, not UB: also
                        // compare the stores which preceded it.
                        assert_eq!(before.result, after.result);
                        assert_eq!(before.data, after.data);
                    }
                }
            }
            assert!(traps > 0);
        }
    }

    #[test]
    fn early_exits_do_not_displace_vectorizable_diamonds() {
        // The switch visits three independent early-exit loops before the
        // diamond in DFS order (the picker walks reverse RPO). Each has
        // only one entry, even after the other loops have been cloned.
        let mut src = source()
            .replace("func @kernel(i64, i64, i64, i64, i8)", "func @kernel(i64, i64, i64, i64, i8, i8, i8, i8, i8)")
            .replace("b: i64, sel: i8):", "b: i64, sel: i8, e0: i8, e1: i8, e2: i8, mode: i8):")
            .replace("  jump block1(zero)", "  switch mode, block1(zero) [0: block_early0(zero), 1: block_early1(zero), 2: block_early2(zero)]")
            .replace("func @drive(i64, i8)", "func @drive(i64, i8, i8)")
            .replace("block0(n: i64, sel: i8):", "block0(n: i64, sel: i8, mode: i8):")
            .replace("call @kernel(buf, n, a, b, sel)", "call @kernel(buf, n, a, b, sel, sel, sel, sel, mode)");
        let mut tail = String::new();
        for k in 0..3 {
            tail += &format!(r#"
block_early{k}(j{k}: i64):
  go{k} = icmp ult j{k}, n
  brif go{k}, block_test{k}, block8
block_test{k}:
  brif e{k}, block_step{k}, block8
block_step{k}:
  v{k} = load.i64 notrap buf
  one{k} = iconst.i64 1
  sum{k} = iadd v{k}, one{k}
  store notrap sum{k}, buf
  next{k} = iadd j{k}, one{k}
  jump block_early{k}(next{k})
"#);
        }
        src = src.replace("}\nfunc @drive", &format!("{tail}}}\nfunc @drive"));
        let mut original = parse_module(&src).unwrap();
        original.decls.x86_64 = true;
        verify_module(&original).unwrap();
        let mut optimized = original.clone();
        let id = optimized.decls.func_by_name("kernel").unwrap();
        let cx = PassCtx { decls: &optimized.decls, level: OptLevel::O3, attrs: None };
        run_passes(TO_VECTORIZE, optimized.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&optimized).unwrap();
        assert!(has_vector_mul(&optimized), "{}", kernel(&optimized));
        let f = kernel(&optimized);
        let cfg = Cfg::compute(f);
        let dt = DomTree::compute(f, &cfg);
        let li = forge_ir::analysis::LoopInfo::compute(f, &cfg, &dt);
        let selectors = &f.block_params(f.entry_block().unwrap())[5..8];
        for lp in &li.loops {
            for &b in &lp.blocks {
                assert!(!f.terminator(b).is_some_and(|t| {
                    matches!(*f.inst(t), InstData::Brif { cond, .. } if selectors.contains(&f.resolve(cond)))
                }), "{f}");
            }
        }
        let driver = original.decls.func_by_name("drive").unwrap();
        for n in [0, 1, 2, 7, 16, 32] {
            for sel in [0, 1, 2] {
                for mode in [0, 1, 2, 3] {
                    let args = [Val::i64(n), Val::i8(sel), Val::i8(mode)];
                    let before = run_outcome(&original, driver, &args, 100_000);
                    let after = run_outcome(&optimized, driver, &args, 100_000);
                    check_refines(&before, &after).unwrap();
                    assert_eq!(before.data, after.data);
                }
            }
        }
    }

    /// 0xtlt/forge#191: both `Values::get` selectors and the bounds checks of
    /// the buffer arms, `buffer[i] = interpolate(buffer[i], first.get(i), second.get(i))`.
    /// The panic exits use the induction, which used to keep the loop from
    /// being unswitched, and so from being vectorized.
    fn two_selector_bounds_source() -> String {
        let mut bytes = Vec::new();
        for j in 0..96 {
            let x = match j / 32 {
                0 => j as f64 * 0.25 - 2.0,
                1 => 1.5 - (j % 32) as f64 * 0.125,
                _ => (j % 5) as f64 - 1.0,
            };
            bytes.extend(x.to_le_bytes());
        }
        let data: String = bytes.iter().map(|b| format!("\\{b:02x}")).collect();
        format!(
            r#"
decl @panic_bounds(i64, i64) import
data @mem local data align 16 = "{data}"
func @kernel(i64, i64, i64, i64, i64, i64, i8, i8) local {{
block0(buf: i64, n: i64, a: i64, na: i64, b: i64, nb: i64, sel_first: i8, sel_second: i8):
  zero = iconst.i64 0
  jump block1(zero)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block20
block2:
  sh = iconst.i64 3
  off = ishl i, sh
  brif sel_first, block3, block4
block3:
  oka = icmp ult i, na
  brif oka, block5, block6
block5:
  pa = iadd a, off
  xa = load.f64 notrap pa
  jump block7(xa)
block4:
  ka = fconst.f64 0x3ff0000000000000
  jump block7(ka)
block6: cold
  call @panic_bounds(i, na)
  trap 1
block7(x: f64):
  brif sel_second, block8, block9
block8:
  okb = icmp ult i, nb
  brif okb, block10, block11
block10:
  pb = iadd b, off
  yb = load.f64 notrap pb
  jump block12(yb)
block9:
  kb = fconst.f64 0x4000000000000000
  jump block12(kb)
block11: cold
  call @panic_bounds(i, nb)
  trap 1
block12(y: f64):
  pbuf = iadd buf, off
  al = load.f64 notrap pbuf
  z = fconst.f64 0x0
  a0 = fcmp eq al, z
  brif a0, block13, block14
block13:
  jump block17(x)
block14:
  one = fconst.f64 0x3ff0000000000000
  a1 = fcmp eq al, one
  brif a1, block15, block16
block15:
  jump block17(y)
block16:
  diff = fsub y, x
  m = fmul al, diff
  r = fadd x, m
  jump block17(r)
block17(v: f64):
  store notrap v, pbuf
  o = iconst.i64 1
  next = iadd i, o
  jump block1(next)
block20:
  return
}}
func @drive(i64, i64, i64, i8, i8) export {{
block0(n: i64, na: i64, nb: i64, sel_first: i8, sel_second: i8):
  buf = symbol_addr @mem
  c256 = iconst.i64 256
  a = iadd buf, c256
  c512 = iconst.i64 512
  b = iadd buf, c512
  call @kernel(buf, n, a, na, b, nb, sel_first, sel_second)
  return
}}
"#
        )
    }

    #[test]
    fn two_selectors_with_bounds_checks_vectorize() {
        let source = two_selector_bounds_source();
        let (original, optimized) = optimize(&source, crate::pipeline_late(OptLevel::O2));
        assert!(
            vector_ops(&optimized).iter().any(|d| matches!(*d, InstData::VBinary { op: BinaryOp::Fmul, .. })),
            "{}",
            kernel(&optimized)
        );
        let driver = original.decls.func_by_name("drive").unwrap();
        let mut panics = 0;
        for sel_first in [0i8, 1] {
            for sel_second in [0i8, 1] {
                for n in [0i64, 1, 2, 3, 4, 7, 8, 9, 16, 17, 31, 32] {
                    for short in [0, 1, n / 2, n.saturating_sub(1), n, 32] {
                        let args =
                            [Val::i64(n), Val::i64(short), Val::i64(short), Val::i8(sel_first), Val::i8(sel_second)];
                        let before = run_outcome(&original, driver, &args, 100_000);
                        panics += before.result.is_err() as usize;
                        let after = run_outcome(&optimized, driver, &args, 100_000);
                        check_refines(&before, &after).unwrap_or_else(|e| panic!("{args:?}: {e}"));
                    }
                }
            }
        }
        assert!(panics > 0, "the grid must take the panic exits");
    }

    /// A loop whose exit block uses `exported` (1 or 2) values of the loop,
    /// with `extra` more parameters on that exit block, all passed `n` from
    /// the loop.
    fn exit_with_params(exported: usize, extra: usize) -> (Module, Block) {
        let exit = if exported == 1 { "  return i\n" } else { "  u = iadd i, t\n  return u\n" };
        let source = format!(
            r#"
func @kernel(i64, i8) -> i64 local {{
block0(n: i64, sel: i8):
  zero = iconst.i64 0
  jump block1(zero)
block1(i: i64):
  t = iadd i, n
  go = icmp ult i, n
  brif go, block2, block5
block2:
  brif sel, block3, block4
block3:
  jump block4
block4:
  one = iconst.i64 1
  next = iadd i, one
  jump block1(next)
block5:
{exit}}}
"#
        );
        let mut m = parse_module(&source).unwrap();
        let k = m.decls.func_by_name("kernel").unwrap();
        let f = m.bodies[k.index()].as_mut().unwrap();
        let n = f.block_params(f.entry_block().unwrap())[0];
        let exit = f
            .layout
            .iter()
            .copied()
            .find(|&b| f.terminator(b).is_some_and(|t| matches!(*f.inst(t), InstData::Return { .. })))
            .unwrap();
        for _ in 0..extra {
            f.append_block_param(exit, f.value_type(n));
        }
        let args = f.make_list(&vec![n; extra]);
        for b in f.layout.clone() {
            let Some(t) = f.terminator(b) else { continue };
            for e in 0..num_edges(f, t) {
                if edge(f, t, e).block == exit {
                    edge_mut(f, t, e).args = args;
                }
            }
        }
        (m, exit)
    }

    /// Block parameters are indexed by `u16`. An exit block without room for
    /// the values of the loop it uses keeps the loop as it is rather than
    /// panicking; with just enough room the loop is unswitched.
    #[test]
    fn an_exit_block_at_the_parameter_limit_keeps_its_loop() {
        const LIMIT: usize = u16::MAX as usize + 1;
        for (exported, extra, unswitched) in
            [(1, LIMIT, false), (1, LIMIT - 1, true), (2, LIMIT - 1, false), (2, LIMIT - 2, true)]
        {
            let (mut m, exit) = exit_with_params(exported, extra);
            verify_module(&m).unwrap();
            let cx = PassCtx { decls: &m.decls, level: OptLevel::O2, attrs: None };
            let k = m.decls.func_by_name("kernel").unwrap();
            let body = m.bodies[k.index()].as_mut().unwrap();
            let what = format!("{exported} exported, {extra} parameters");
            assert_eq!(run_pass("loop_unswitch", body, &cx), unswitched, "{what}");
            forge_ir::verify::verify_function(body, Some(cx.decls)).unwrap();
            // Once unswitched, the cleanup drops the parameters that only pass `n`.
            if !unswitched {
                assert_eq!(body.block_params(exit).len(), extra, "{what}");
            }
            let cfg = forge_ir::analysis::Cfg::compute(body);
            let dt = forge_ir::analysis::DomTree::compute(body, &cfg);
            let li = forge_ir::analysis::LoopInfo::compute(body, &cfg, &dt);
            assert_eq!(li.loops.len(), if unswitched { 2 } else { 1 }, "{what}");
        }
    }

    /// `source` with its two switches sharing the table of the first, before
    /// and after unswitching `kernel`. No pass may leave such a body any
    /// more (the verifier rejects it: pool ownership); unswitching still
    /// gives every switch of its output a table of its own.
    fn unswitch_with_shared_table(source: &str) -> (Module, Module) {
        let mut original = parse_module(source).unwrap();
        let k = original.decls.func_by_name("kernel").unwrap();
        let f = original.bodies[k.index()].as_mut().unwrap();
        let switches: Vec<Inst> =
            f.layout_insts().map(|(_, i)| i).filter(|&i| matches!(*f.inst(i), InstData::Switch { .. })).collect();
        assert_eq!(switches.len(), 2);
        let InstData::Switch { table, .. } = *f.inst(switches[0]) else { unreachable!() };
        let InstData::Switch { arg, .. } = *f.inst(switches[1]) else { unreachable!() };
        f.insts[switches[1].index()] = InstData::Switch { arg, table };
        let e = verify_module(&original).expect_err("a shared table breaks pool ownership");
        assert!(e.msg.contains("shares switch table"), "{e}");
        let mut optimized = original.clone();
        let cx = PassCtx { decls: &optimized.decls, level: OptLevel::O2, attrs: None };
        // The pass body itself (`run_pass` refuses a shared input in debug
        // builds): `own_switch_tables` gives every switch a table first.
        assert!(super::run(optimized.bodies[k.index()].as_mut().unwrap(), &cx), "{}", kernel(&optimized));
        verify_module(&optimized).unwrap_or_else(|e| panic!("{e}\n{}", kernel(&optimized)));
        let f = kernel(&optimized);
        let mut tables: Vec<usize> = f
            .layout
            .iter()
            .filter_map(|&b| f.terminator(b))
            .filter_map(|t| match *f.inst(t) {
                InstData::Switch { table, .. } => Some(table.index()),
                _ => None,
            })
            .collect();
        let switches = tables.len();
        tables.sort_unstable();
        tables.dedup();
        assert_eq!(tables.len(), switches, "every switch owns its table\n{f}");
        (original, optimized)
    }

    /// Same results and stores from `kernel(n, sel)`.
    fn check_kernel_over_grid(original: &Module, optimized: &Module) {
        let k = original.decls.func_by_name("kernel").unwrap();
        for sel in [0i8, 1, 2] {
            for n in [0i64, 1, 2, 3, 4, 5, 8, 200, 300] {
                let args = [Val::i64(n), Val::i8(sel)];
                let before = run_outcome(original, k, &args, 100_000);
                let after = run_outcome(optimized, k, &args, 100_000);
                check_refines(&before, &after).unwrap_or_else(|e| panic!("n={n} sel={sel}: {e}"));
            }
        }
    }

    /// Two switches of the loop share one table with an edge to the exit,
    /// which uses the induction. Each switch passes the exported value to the
    /// exit once, rather than the shared table gaining it twice.
    #[test]
    fn two_loop_switches_sharing_a_table_pass_the_exported_value_once() {
        let source = r#"
func @kernel(i64, i8) -> i64 export {
block0(n: i64, sel: i8):
  zero = iconst.i64 0
  jump block1(zero)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block6
block2:
  brif sel, block3, block4
block3:
  switch i, block5 [3: block6]
block4:
  one4 = iconst.i64 1
  j = iadd i, one4
  switch j, block5 [3: block6]
block5:
  one = iconst.i64 1
  next = iadd i, one
  jump block1(next)
block6:
  return i
}
"#;
        let (original, optimized) = unswitch_with_shared_table(source);
        check_kernel_over_grid(&original, &optimized);
    }

    /// The entry switch shares its table with the latch of the loop. Moving
    /// the entry edge to the new preheader leaves the latch jumping to the
    /// header, so the preheader stays outside both loops.
    #[test]
    fn a_latch_sharing_the_entry_switch_table_keeps_its_targets() {
        let source = r#"
data @mem local data align 8 = "\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00\00"
func @kernel(i64, i8) -> i64 export {
block0(n: i64, sel: i8):
  p = symbol_addr @mem
  zero = iconst.i64 0
  store notrap zero, p
  eight = iconst.i64 8
  q = iadd p, eight
  store notrap zero, q
  limit = iconst.i64 100
  big = icmp ugt n, limit
  switch big, block5 [0: block1]
block1:
  i = load.i64 notrap p
  go = icmp ult i, n
  brif go, block2, block5
block2:
  brif sel, block3, block4
block3:
  a = load.i64 notrap q
  three = iconst.i64 3
  b = iadd a, three
  store notrap b, q
  jump block4
block4:
  one = iconst.i64 1
  next = iadd i, one
  store notrap next, p
  c = load.i64 notrap q
  d = iadd c, one
  store notrap d, q
  done = icmp uge next, n
  switch done, block5 [0: block1]
block5:
  r = load.i64 notrap q
  return r
}
"#;
        let (original, optimized) = unswitch_with_shared_table(source);
        check_kernel_over_grid(&original, &optimized);
        let f = kernel(&optimized);
        let sel = f.block_params(f.entry_block().unwrap())[1];
        let tests_sel = |b: Block| {
            f.terminator(b).is_some_and(|t| matches!(*f.inst(t), InstData::Brif { cond, .. } if f.resolve(cond) == sel))
        };
        let preheaders: Vec<Block> = f.layout.iter().copied().filter(|&b| tests_sel(b)).collect();
        assert_eq!(preheaders.len(), 1, "{f}");
        let into_preheader = f
            .layout
            .iter()
            .filter_map(|&b| f.terminator(b))
            .filter(|&t| (0..num_edges(f, t)).any(|e| edge(f, t, e).block == preheaders[0]))
            .count();
        assert_eq!(into_preheader, 1, "only the entry switch jumps to the preheader\n{f}");
        let cfg = forge_ir::analysis::Cfg::compute(f);
        let dt = forge_ir::analysis::DomTree::compute(f, &cfg);
        let li = forge_ir::analysis::LoopInfo::compute(f, &cfg, &dt);
        assert_eq!(li.loops.len(), 2, "{f}");
        assert!(li.loops.iter().all(|l| !l.blocks.contains(&preheaders[0])), "{f}");
    }

    /// A loop that tests the invariant `sel`, then switches with `cases` on
    /// `s`, defined by `select`, in its first two iterations and on `n` in
    /// the others. It returns the sum of what the destinations add, so its
    /// `acc` is used after it.
    fn early_and_late_switches(select: &str, cases: &str) -> String {
        format!(
            r#"
func @kernel(i64, i8) -> i64 export {{
block0(n: i64, sel: i8):
  zero = iconst.i64 0
  jump block1(zero, zero)
block1(i: i64, acc: i64):
  go = icmp ult i, n
  brif go, block2, block11
block2:
  brif sel, block3, block4
block3:
  jump block4
block4:
  two = iconst.i64 2
  early = icmp ult i, two
  brif early, block5, block6
block5:
{select}
  switch s, block9 [{cases}]
block6:
  switch n, block9 [{cases}]
block7:
  k7 = iconst.i64 1
  jump block10(k7)
block8:
  k8 = iconst.i64 10
  jump block10(k8)
block9:
  k9 = iconst.i64 100
  jump block10(k9)
block10(add: i64):
  acc2 = iadd acc, add
  one = iconst.i64 1
  next = iadd i, one
  jump block1(next, acc2)
block11:
  return acc
}}
"#
        )
    }

    /// The early switch is on `i & 1`, which its cases cover, so the cleanup
    /// after unswitching makes one of them its default. The late switch on
    /// `n`, sharing its table, still takes the old default for `n >= 2`.
    /// Also when `sel` picks the switch instead, so that unswitching leaves
    /// the early switch unreachable in the copy that keeps the late one.
    #[test]
    fn a_covered_default_leaves_the_switch_sharing_its_table_alone() {
        let source = early_and_late_switches("  mask = iconst.i64 1\n  s = band i, mask", "0: block7, 1: block8");
        let by_sel = source.replace("  brif sel, block3, block4\n", "  brif sel, block6, block5\n");
        for source in [source, by_sel] {
            let (original, optimized) = unswitch_with_shared_table(&source);
            check_kernel_over_grid(&original, &optimized);
        }
    }

    /// The early switch is on a zero-extended `i8`, so the cleanup after
    /// unswitching drops its cases above 255. The late switch on `n`, sharing
    /// its table, still takes case 300.
    #[test]
    fn a_narrowed_switch_leaves_the_switch_sharing_its_table_alone() {
        let source = early_and_late_switches("  s = uext.i64 sel", "0: block7, 300: block8");
        let (original, optimized) = unswitch_with_shared_table(&source);
        check_kernel_over_grid(&original, &optimized);
    }

    /// Issue #191 `LerpSampler::sample_lerp` (`f32` `iter_mut().enumerate()`,
    /// two `Values::{Constant,Buffer}::get` selectors, bounds checks, and the
    /// 3-way `interpolate(a, x, y)` float diamond): all 4 families vectorize
    /// under O2 and O3, and MedicV2's `catch_unwind` partial-write case
    /// (`buffer=[0.0, 0.5, 1.0]`, `first=[2.0, 2.0, 2.0]`, `second=[4.0, 4.0]`)
    /// preserves the exact writes before panicking at index 2.
    #[test]
    fn sample_lerp_f32_vectorizes_all_four_families_and_preserves_partial_writes() {
        let mut bytes = Vec::new();
        for j in 0..96 {
            let x: f32 = match j / 32 {
                0 => match j % 4 {
                    0 => 0.0,
                    1 => 0.5,
                    2 => 1.0,
                    _ => 0.25,
                },
                1 => 2.0,
                _ => 4.0,
            };
            bytes.extend(x.to_le_bytes());
        }
        let data: String = bytes.iter().map(|b| format!("\\{b:02x}")).collect();
        let src = format!(
            r#"
decl @panic_bounds(i64, i64) import cold noreturn
data @mem local data align 16 = "{data}"
func @kernel(i64, i64, i64, i64, i64, i64, i8, i8) local {{
block0(buf: i64, n: i64, a: i64, na: i64, b: i64, nb: i64, sel_first: i8, sel_second: i8):
  sh = iconst.i64 2
  bytes = ishl n, sh
  end = iadd buf, bytes
  zero = iconst.i64 0
  jump block1(buf, zero)
block1(p: i64, i: i64):
  pnn = nonnull.i64 p
  done = icmp eq end, pnn
  brif done, block20, block2
block2:
  four = iconst.i64 4
  pnext = iadd pnn, four
  one = iconst.i64 1
  inext = iadd i, one
  al = load.f32 notrap p
  off = ishl i, sh
  brif sel_first, block3, block4
block3:
  oka = icmp ult i, na
  brif oka, block5, block6
block5:
  pa = iadd a, off
  xa = load.f32 notrap pa
  jump block7(xa)
block4:
  ka = fconst.f32 0x40000000
  jump block7(ka)
block6: cold
  call @panic_bounds(i, na)
  trap 1
block7(x: f32):
  brif sel_second, block8, block9
block8:
  okb = icmp ult i, nb
  brif okb, block10, block11
block10:
  pb = iadd b, off
  yb = load.f32 notrap pb
  jump block12(yb)
block9:
  kb = fconst.f32 0x40800000
  jump block12(kb)
block11: cold
  call @panic_bounds(i, nb)
  trap 1
block12(y: f32):
  z = fconst.f32 0x0
  a0 = fcmp eq al, z
  brif a0, block17(x), block14
block14:
  f1 = fconst.f32 0x3f800000
  a1 = fcmp eq al, f1
  brif a1, block17(y), block16
block16:
  diff = fsub y, x
  m = fmul al, diff
  r = fadd x, m
  jump block17(r)
block17(v: f32):
  store notrap v, p
  jump block1(pnext, inext)
block20:
  return
}}
func @drive(i64, i64, i64, i8, i8) export {{
block0(n: i64, na: i64, nb: i64, sel_first: i8, sel_second: i8):
  buf = symbol_addr @mem
  c128 = iconst.i64 128
  a = iadd buf, c128
  c256 = iconst.i64 256
  b = iadd buf, c256
  call @kernel(buf, n, a, na, b, nb, sel_first, sel_second)
  return
}}
"#
        );
        for level in [OptLevel::O2, OptLevel::O3] {
            let original = parse_module(&src).unwrap();
            verify_module(&original).unwrap();
            let mut optimized = original.clone();
            let cx = PassCtx { decls: &optimized.decls, level, attrs: None };
            let kid = optimized.decls.func_by_name("kernel").unwrap();
            run_passes(crate::pipeline_late(level), optimized.bodies[kid.index()].as_mut().unwrap(), &cx);
            verify_module(&optimized).unwrap();
            let f = kernel(&optimized);
            let vec_loops = f
                .layout
                .iter()
                .filter(|&&b| {
                    f.successors(b).contains(&b)
                        && f.block_insts(b).iter().any(|&i| {
                            matches!(*f.inst(i), InstData::Store { value, .. } if f.value_type(value) == Type::V128)
                        })
                })
                .count();
            assert_eq!(vec_loops, 4, "{level:?}: all 4 selector families must vectorize:\n{f}");

            let driver = original.decls.func_by_name("drive").unwrap();
            for sel_first in [0i8, 1] {
                for sel_second in [0i8, 1] {
                    // Includes MedicV2's exact case: (n=3, na=3, nb=2) and larger panic boundaries.
                    for (n, na, nb) in [(0, 0, 0), (3, 3, 2), (3, 2, 3), (8, 8, 8), (11, 11, 9), (16, 16, 16)] {
                        let args = [Val::i64(n), Val::i64(na), Val::i64(nb), Val::i8(sel_first), Val::i8(sel_second)];
                        let before = run_outcome(&original, driver, &args, 100_000);
                        let after = run_outcome(&optimized, driver, &args, 100_000);
                        check_refines(&before, &after)
                            .unwrap_or_else(|e| panic!("{level:?} n={n} na={na} nb={nb} sf={sel_first} ss={sel_second}: {e}"));
                    }
                }
            }
        }
    }

    /// Three independent invariant selectors in a small loop unswitch into 8
    /// clean loop families and vectorize.
    #[test]
    fn three_independent_selectors_unswitch_and_vectorize() {
        let mut bytes = Vec::new();
        for j in 0..128 {
            let x: f32 = (j % 11) as f32 * 0.25 - 1.0;
            bytes.extend(x.to_le_bytes());
        }
        let data: String = bytes.iter().map(|b| format!("\\{b:02x}")).collect();
        let src = format!(
            r#"
data @mem local data align 16 = "{data}"
func @kernel(i64, i64, i64, i64, i64, i8, i8, i8) local {{
block0(buf: i64, n: i64, a: i64, b: i64, c: i64, s1: i8, s2: i8, s3: i8):
  zero = iconst.i64 0
  jump block1(zero)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block12
block2:
  sh = iconst.i64 2
  off = ishl i, sh
  brif s1, block3, block4
block3:
  pa = iadd a, off
  va = load.f32 notrap pa
  jump block5(va)
block4:
  ka = fconst.f32 0x3f800000
  jump block5(ka)
block5(x: f32):
  brif s2, block6, block7
block6:
  pb = iadd b, off
  vb = load.f32 notrap pb
  jump block8(vb)
block7:
  kb = fconst.f32 0x40000000
  jump block8(kb)
block8(y: f32):
  brif s3, block9, block10
block9:
  pc = iadd c, off
  vc = load.f32 notrap pc
  jump block11(vc)
block10:
  kc = fconst.f32 0x40400000
  jump block11(kc)
block11(z: f32):
  m = fmul x, y
  r = fadd m, z
  pd = iadd buf, off
  store notrap r, pd
  one = iconst.i64 1
  ni = iadd i, one
  jump block1(ni)
block12:
  return
}}
func @drive(i64, i8, i8, i8) export {{
block0(n: i64, s1: i8, s2: i8, s3: i8):
  buf = symbol_addr @mem
  c128 = iconst.i64 128
  a = iadd buf, c128
  c256 = iconst.i64 256
  b = iadd buf, c256
  c384 = iconst.i64 384
  c = iadd buf, c384
  call @kernel(buf, n, a, b, c, s1, s2, s3)
  return
}}
"#
        );
        let (original, optimized) = optimize(&src, crate::pipeline_late(OptLevel::O2));
        let f = kernel(&optimized);
        let vec_loops = f
            .layout
            .iter()
            .filter(|&&b| {
                f.successors(b).contains(&b)
                    && f.block_insts(b).iter().any(|&i| {
                        matches!(*f.inst(i), InstData::Store { value, .. } if f.value_type(value) == Type::V128)
                    })
            })
            .count();
        assert_eq!(vec_loops, 8, "all 8 unswitched selector families must vectorize, got {vec_loops}:\n{f}");

        let driver = original.decls.func_by_name("drive").unwrap();
        for s1 in [0i8, 1] {
            for s2 in [0i8, 1] {
                for s3 in [0i8, 1] {
                    for n in [0i64, 1, 4, 7, 16] {
                        let args = [Val::i64(n), Val::i8(s1), Val::i8(s2), Val::i8(s3)];
                        check_refines(&run_outcome(&original, driver, &args, 100_000), &run_outcome(&optimized, driver, &args, 100_000))
                            .unwrap_or_else(|e| panic!("n={n} s=({s1},{s2},{s3}): {e}"));
                    }
                }
            }
        }
    }

    /// An outer loop whose only invariant branch guards an inner loop (such as
    /// a nested slice iterator checking `v.is_empty()`, as in `spectral_norm`)
    /// must not be unswitched: cloning the outer loop leaves the inner loop
    /// unchanged while adding a dead outer copy and inflating register pressure.
    #[test]
    fn outer_loop_guarding_inner_loop_is_not_unswitched() {
        let mut bytes = Vec::new();
        for j in 0..64 {
            let x: f64 = (j + 1) as f64 * 0.25;
            bytes.extend(x.to_le_bytes());
        }
        let data: String = bytes.iter().map(|b| format!("\\{b:02x}")).collect();
        let src = format!(
            r#"
data @mem local data align 16 = "{data}"
func @kernel(i64, i64, i64, i64) -> i64 local {{
block0(out: i64, n: i64, v: i64, m: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  sh = iconst.i64 3
  empty = icmp eq m, zero
  jump block1(zero)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block6
block2:
  z = fconst.f64 0x0000000000000000
  brif empty, block5(z), block3
block3:
  jump block4(zero, z)
block4(j: i64, acc: f64):
  off = ishl j, sh
  pv = iadd v, off
  x = load.f64 notrap pv
  s = fadd acc, x
  nj = iadd j, one
  done = icmp eq nj, m
  brif done, block5(s), block4(nj, s)
block5(sum: f64):
  ooff = ishl i, sh
  po = iadd out, ooff
  store notrap sum, po
  ni = iadd i, one
  jump block1(ni)
block6:
  return i
}}
func @drive(i64, i64) -> i64 export {{
block0(n: i64, m: i64):
  out = symbol_addr @mem
  c256 = iconst.i64 256
  v = iadd out, c256
  r = call @kernel(out, n, v, m)
  return r
}}
"#
        );
        let original = parse_module(&src).unwrap();
        let mut optimized = original.clone();
        let cx = PassCtx { decls: &optimized.decls, level: OptLevel::O3, attrs: None };
        let kid = optimized.decls.func_by_name("kernel").unwrap();
        let changed = run_pass("loop_unswitch", optimized.bodies[kid.index()].as_mut().unwrap(), &cx);
        assert!(!changed, "outer loop containing an inner loop must not be unswitched:\n{}", kernel(&optimized));
        verify_module(&optimized).unwrap();
        let f = kernel(&optimized);
        let ana = analyses_loops(f);
        assert_eq!(ana.li().loops.len(), 2, "expected 1 outer and 1 inner loop:\n{f}");

        let driver = original.decls.func_by_name("drive").unwrap();
        for n in [0i64, 1, 4] {
            for m in [0i64, 1, 4] {
                let args = [Val::i64(n), Val::i64(m)];
                check_refines(&run_outcome(&original, driver, &args, 100_000), &run_outcome(&optimized, driver, &args, 100_000))
                    .unwrap_or_else(|e| panic!("n={n} m={m}: {e}"));
            }
        }
    }

    /// An innermost loop nested inside an outer loop still unswitches on an
    /// invariant selector and vectorizes without cloning the outer loop.
    #[test]
    fn inner_loop_inside_outer_loop_still_unswitches_and_vectorizes() {
        let mut bytes = Vec::new();
        for j in 0..128 {
            let x: f32 = (j % 7) as f32 * 0.5 + 0.25;
            bytes.extend(x.to_le_bytes());
        }
        let data: String = bytes.iter().map(|b| format!("\\{b:02x}")).collect();
        let src = format!(
            r#"
data @mem local data align 16 = "{data}"
func @kernel(i64, i64, i64, i64, i8) local {{
block0(buf: i64, rows: i64, cols: i64, a: i64, sel: i8):
  zero = iconst.i64 0
  one = iconst.i64 1
  sh = iconst.i64 2
  jump block1(zero)
block1(r: i64):
  rgo = icmp ult r, rows
  brif rgo, block2, block8
block2:
  row_elems = imul r, cols
  row_bytes = ishl row_elems, sh
  row_ptr = iadd buf, row_bytes
  jump block3(zero)
block3(c: i64):
  cgo = icmp ult c, cols
  brif cgo, block4, block7
block4:
  off = ishl c, sh
  brif sel, block5, block6
block5:
  pa = iadd a, off
  va = load.f32 notrap pa
  jump block9(va)
block6:
  ka = fconst.f32 0x3f800000
  jump block9(ka)
block9(x: f32):
  pd = iadd row_ptr, off
  prev = load.f32 notrap pd
  sum = fadd prev, x
  store notrap sum, pd
  nc = iadd c, one
  jump block3(nc)
block7:
  nr = iadd r, one
  jump block1(nr)
block8:
  return
}}
func @drive(i64, i64, i8) export {{
block0(rows: i64, cols: i64, sel: i8):
  buf = symbol_addr @mem
  c256 = iconst.i64 256
  a = iadd buf, c256
  call @kernel(buf, rows, cols, a, sel)
  return
}}
"#
        );
        // After loop_unswitch alone: 1 outer loop + 2 unswitched inner copies.
        let (_, unswitched) = optimize(&src, &["loop_unswitch"]);
        let uf = kernel(&unswitched);
        let ana = analyses_loops(uf);
        assert_eq!(ana.li().loops.len(), 3, "expected 1 outer and 2 inner loops:\n{uf}");

        // Full O2 late pipeline vectorizes both inner families.
        let (original, optimized) = optimize(&src, crate::pipeline_late(OptLevel::O2));
        let f = kernel(&optimized);
        let vec_loops = f
            .layout
            .iter()
            .filter(|&&b| {
                f.successors(b).contains(&b)
                    && f.block_insts(b).iter().any(|&i| {
                        matches!(*f.inst(i), InstData::Store { value, .. } if f.value_type(value) == Type::V128)
                    })
            })
            .count();
        assert_eq!(vec_loops, 2, "both inner selector families must vectorize, got {vec_loops}:\n{f}");

        let driver = original.decls.func_by_name("drive").unwrap();
        for sel in [0i8, 1] {
            for rows in [0i64, 1, 3] {
                for cols in [0i64, 1, 4, 8] {
                    let args = [Val::i64(rows), Val::i64(cols), Val::i8(sel)];
                    check_refines(&run_outcome(&original, driver, &args, 100_000), &run_outcome(&optimized, driver, &args, 100_000))
                        .unwrap_or_else(|e| panic!("rows={rows} cols={cols} sel={sel}: {e}"));
                }
            }
        }
    }

    #[test]
    fn hoist_guards_lifts_invariant_exit_and_preserves_zero_trip_no_trap() {
        let src = r#"
func @kernel(i64, i64) -> i64 export {
block0(len: i64, n: i64):
  z = iconst.i64 0
  jump block1(z, z)
block1(i: i64, acc: i64):
  go = icmp ugt n, i
  brif go, block3, block4
block3:
  one = iconst.i64 1
  i2 = iadd i, one
  brif len, block2, block5
block2:
  acc2 = iadd acc, i2
  jump block1(i2, acc2)
block4:
  return acc
block5: cold
  trap 1
}
"#;
        let (orig, opt) = optimize(src, &["hoist_guards"]);
        let id = orig.decls.func_by_name("kernel").unwrap();
        let f = opt.bodies[id.index()].as_ref().unwrap();
        let ana = analyses_loops(f);
        assert_eq!(ana.li().loops.len(), 1, "zero-clone hoist must keep 1 loop:\n{f}");
        // In-loop trap exit is gone: the single rotated loop block only branches on the loop counter.
        assert_eq!(ana.li().loops[0].blocks.len(), 1, "loop should rotate to 1 block without in-loop guard:\n{f}");
        // (n=0, len=0) MUST NOT trap! (n>0, len=0) MUST trap!
        for n in [0i64, 1, 2, 5] {
            for len in [0i64, 1, 7] {
                let args = [Val::i64(len), Val::i64(n)];
                check_refines(&run_outcome(&orig, id, &args, 10_000), &run_outcome(&opt, id, &args, 10_000))
                    .unwrap_or_else(|e| panic!("len={len} n={n}: {e}\n{f}"));
            }
        }

        // Negative guard (Lean T8): a store before the invariant exit must NOT be bypassed.
        let src_store = r#"
func @with_store(i64, i64, i64) -> i64 export {
block0(p: i64, len: i64, n: i64):
  z = iconst.i64 0
  jump block1(z, z)
block1(i: i64, acc: i64):
  store i, p
  brif len, block2, block3
block2:
  one = iconst.i64 1
  i2 = iadd i, one
  acc2 = iadd acc, i2
  go = icmp ult i2, n
  brif go, block1(i2, acc2), block4(acc2)
block3: cold
  trap 1
block4(res: i64):
  return res
}
"#;
        let mut m_store = parse_module(src_store).unwrap();
        let sid = m_store.decls.func_by_name("with_store").unwrap();
        let cx = PassCtx { decls: &m_store.decls, level: OptLevel::O3, attrs: None };
        assert!(!hoist_guards(m_store.bodies[sid.index()].as_mut().unwrap(), &cx));
        verify_module(&m_store).unwrap();
    }

    #[test]
    fn hoist_guards_plus_licm_hoists_load_and_imul_from_top_tested_loop() {
        let src = r#"
data @sq local rodata align 8 = "0900000000000000"
func @kernel(i64, i64) -> i64 export {
block0(p: i64, n: i64):
  z = iconst.i64 0
  jump block1(z, z)
block1(i: i64, acc: i64):
  go = icmp ugt n, i
  brif go, block2, block3
block2:
  one = iconst.i64 1
  i2 = iadd i, one
  x = load.i64 notrap aligned p
  sq = imul x, x
  t = bxor i, sq
  acc2 = iadd acc, t
  jump block1(i2, acc2)
block3:
  return acc
}
func @drive(i64) -> i64 export {
block0(n: i64):
  p = symbol_addr @sq
  r = call @kernel(p, n)
  return r
}
"#;
        let (orig, opt) = optimize(src, &["hoist_guards", "licm"]);
        let tid = orig.decls.func_by_name("kernel").unwrap();
        let tf = opt.bodies[tid.index()].as_ref().unwrap();
        let ana = analyses_loops(tf);
        assert_eq!(ana.li().loops.len(), 1, "{tf}");
        for &b in &ana.li().loops[0].blocks {
            assert!(
                !tf.block_insts(b).iter().any(|&i| matches!(*tf.inst(i), InstData::Load { .. } | InstData::Binary { op: BinaryOp::Imul, .. })),
                "load and imul must be hoisted out of rotated loop:\n{tf}"
            );
        }
        // Zero trips with null pointer MUST NOT fault!
        let args0 = [Val::i64(0), Val::i64(0)];
        check_refines(&run_outcome(&orig, tid, &args0, 10_000), &run_outcome(&opt, tid, &args0, 10_000)).unwrap();
        let did = orig.decls.func_by_name("drive").unwrap();
        for n in [0i64, 1, 2, 5, 11] {
            check_refines(&run_outcome(&orig, did, &[Val::i64(n)], 10_000), &run_outcome(&opt, did, &[Val::i64(n)], 10_000))
                .unwrap_or_else(|e| panic!("n={n}: {e}"));
        }
    }

    #[test]
    fn kway_switch_partitions_3_and_4_arms_and_rejects_more() {
        let make_kway = |k: usize| -> String {
            // `k` distinct arms: cases 0..(k-1) plus default arm (arm k-1).
            let mut cases = Vec::new();
            for c in 0..(k - 1) {
                cases.push(format!("{c}: block{}", 10 + c));
            }
            let def_blk = format!("block{}", 10 + (k - 1));
            let mut arms = String::new();
            for c in 0..k {
                let k_mul = c + 1;
                arms.push_str(&format!(
                    "block{}:\n  kc{c} = iconst.i64 {k_mul}\n  v{c} = imul i, kc{c}\n  jump block3(v{c})\n",
                    10 + c
                ));
            }
            format!(
                r#"
func @kernel(i64, i64) -> i64 export {{
block0(n: i64, mode: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  jump block1(z, z)
block1(i: i64, acc: i64):
  go = icmp ult i, n
  brif go, block2, block4
block2:
  switch mode, {def_blk} [{}]
{arms}block3(delta: i64):
  acc2 = iadd acc, delta
  i2 = iadd i, one
  jump block1(i2, acc2)
block4:
  return acc
}}
"#,
                cases.join(", ")
            )
        };

        // 3-way and 4-way invariant switches unswitch into k switch-free specialized loops.
        for k in [3usize, 4] {
            // The partition is an O3 transform.
            let orig = parse_module(&make_kway(k)).unwrap();
            verify_module(&orig).unwrap();
            let mut opt = orig.clone();
            let kid = opt.decls.func_by_name("kernel").unwrap();
            for (level, expected) in [(OptLevel::O2, false), (OptLevel::O3, true)] {
                let cx = PassCtx { decls: &opt.decls, level, attrs: None };
                assert_eq!(run(opt.bodies[kid.index()].as_mut().unwrap(), &cx), expected, "k={k} {level:?}");
            }
            verify_module(&opt).unwrap();
            let f = kernel(&opt);
            let ana = analyses_loops(f);
            assert_eq!(ana.li().loops.len(), k, "k={k}: expected {k} specialized loops:\n{f}");
            // No loop block retains a Switch!
            for l in &ana.li().loops {
                for &b in &l.blocks {
                    assert!(
                        !f.terminator(b).is_some_and(|t| matches!(*f.inst(t), InstData::Switch { .. })),
                        "k={k}: switch must be hoisted out of loop:\n{f}"
                    );
                }
            }
            for mode in -1..=(k as i64 + 1) {
                for n in [0i64, 1, 5, 13] {
                    let args = [Val::i64(n), Val::i64(mode)];
                    check_refines(&run_outcome(&orig, kid, &args, 50_000), &run_outcome(&opt, kid, &args, 50_000))
                        .unwrap_or_else(|e| panic!("k={k} mode={mode} n={n}: {e}"));
                }
            }
        }

        // More than four destinations stay behind the original switch.
        for k in 5..=7usize {
            let mut m = parse_module(&make_kway(k)).unwrap();
            let kid = m.decls.func_by_name("kernel").unwrap();
            let cx = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
            assert!(!run(m.bodies[kid.index()].as_mut().unwrap(), &cx), "{k}-way switch must not unswitch");
        }
    }
}
