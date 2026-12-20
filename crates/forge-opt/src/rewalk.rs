//! Repeated walks: a pure loop that runs again from the same start.
//!
//! ```text
//! if input.peek(Token![+=]) { .. } else if input.peek(Token![-=]) { .. } ..
//! ```
//! Every inlined `peek` starts with the same walk from the same cursor
//! (`Cursor::ignore_none`: skip `None`-delimited groups, a loop), then tests
//! the entry it stops at. The walks are separate loops, so nothing else can
//! share their loads and tests.
//!
//! Loop B repeats loop A when both are side-effect free, have the same
//! instructions and the same values on their entry edges, A's header
//! dominates B's entry, and no path from A to B writes memory. A has then
//! finished before B starts, and B would go through the same states. So B
//! is entered with A's *final* header params instead: it runs the iteration
//! in which A left, which leaves too. B's back edges are never taken; they
//! are removed and B is straight-line code on A's values. `cse` then merges
//! its loads and compares with A's, and [`crate::thread::fact_thread`] sends
//! each failed `peek` straight to the first test of the next one whose
//! outcome is not known yet. The rounds repeat: the threading creates the
//! dominance the next level of sharing needs.

use forge_ir::analysis::Cfg;
use forge_ir::*;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::util::*;

const MAX_LOOP: usize = 48;
const MAX_REGION: usize = 4096;

fn walk_inst(d: &InstData) -> bool {
    match d {
        InstData::Load { flags, .. } => !flags.contains(MemFlags::VOLATILE),
        InstData::Jump { .. } | InstData::Brif { .. } | InstData::Switch { .. } => true,
        d => d.is_pure(),
    }
}

/// Each of the two disjoint loops needs a non-forward edge in any block
/// order. Both endpoints must fit in the loop and contain only walk
/// instructions. Block IDs give us an order without building a layout map.
fn may_have_two_walks(f: &Function) -> bool {
    let mut found = false;
    for &b in &f.layout {
        let insts = f.block_insts(b);
        let Some(&t) = insts.last() else { continue };
        if insts.len() > MAX_LOOP {
            continue;
        }
        let mut back = false;
        f.for_each_dest(t, |d| {
            if d.block == b {
                back = true;
            } else if !back && d.block < b {
                let dest = f.block_insts(d.block);
                back = insts.len() + dest.len() <= MAX_LOOP && dest.iter().all(|&i| walk_inst(f.inst(i)));
            }
        });
        if back && insts.iter().all(|&i| walk_inst(f.inst(i))) {
            if found {
                return true;
            }
            found = true;
        }
    }
    false
}

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    if !may_have_two_walks(f) {
        return false;
    }
    let mut changed = false;
    for _ in 0..8 {
        if !replay_loops(f, cx) {
            break;
        }
        crate::util::pipe_fast_mark_cfg_dirty();
        changed = true;
        clean_up(f, cx);
    }
    changed
}

fn clean_up(f: &mut Function, cx: &PassCtx) {
    // CSE may normalize operands even when it reports no change.
    // Reuse no-op results only until the next CSE or reported mutation.
    #[derive(Clone, Copy)]
    enum Step {
        Dce,
        Cfg,
        Cse,
        Fact,
        Jump,
    }
    use Step::*;
    let mut epoch = 0u32;
    let mut non_dce_epoch = 0u32;
    let mut cse_clean_non_dce = u32::MAX;
    let mut clean_at = [None; 5];
    for _ in 0..24 {
        let start = epoch;
        for step in [Dce, Cfg, Cse, Dce, Fact, Jump] {
            if clean_at[step as usize] == Some(epoch) {
                continue;
            }
            if matches!(step, Cse) && cse_clean_non_dce == non_dce_epoch {
                continue;
            }
            let changed = match step {
                Dce => crate::run_pass("dce", f, cx),
                Cfg => crate::run_pass("cfg_simplify", f, cx),
                Cse => crate::run_pass("cse", f, cx),
                Fact => {
                    let c = crate::thread::fact_thread(f);
                    if c {
                        crate::util::pipe_fast_mark_cfg_dirty();
                    }
                    c
                }
                Jump => {
                    let c = crate::thread::jump_thread(f);
                    if c {
                        crate::util::pipe_fast_mark_cfg_dirty();
                    }
                    c
                }
            };
            if changed {
                epoch += 1;
                if !matches!(step, Dce) {
                    non_dce_epoch += 1;
                }
            }
            if matches!(step, Cse) {
                if !changed && !crate::cse::last_normalized() {
                    clean_at[step as usize] = Some(epoch);
                    cse_clean_non_dce = non_dce_epoch;
                } else if changed {
                    clean_at.fill(None);
                    cse_clean_non_dce = non_dce_epoch;
                } else {
                    // Only commutative operand normalization occurred: it cannot
                    // enable Dce, Cfg, Fact, or Jump, only a future Cse check.
                    clean_at[Cse as usize] = None;
                }
            } else if !changed {
                clean_at[step as usize] = Some(epoch);
            }
        }
        if epoch == start {
            break;
        }
    }
    if clean_at[Cfg as usize] != Some(epoch) {
        crate::run_pass("cfg_simplify", f, cx);
    }
}

struct Cand {
    header: Block,
    blocks: Vec<Block>,
    in_loop: BitSet,
    /// The blocks that enter the loop from outside, with their terminators.
    /// All their edges to the header carry the same values.
    entries: SmallVec<[(Inst, Block); 4]>,
    /// Blocks from which every backward path reaches the header without a
    /// memory write (grown by [`clean_from`]).
    clean: BitSet,
    /// Values defined in the loop, constants aside.
    defs: Vec<Value>,
}

/// A side-effect free loop of at most [`MAX_LOOP`] instructions whose entry
/// edges all carry the same values.
fn candidate(f: &Function, cfg: &Cfg, l: &forge_ir::analysis::Loop) -> Option<Cand> {
    let h = l.header;
    let mut size = 0;
    for &b in &l.blocks {
        size += f.block_insts(b).len();
        if size > MAX_LOOP {
            return None;
        }
        if !f.block_insts(b).iter().all(|&i| walk_inst(f.inst(i))) {
            return None;
        }
    }
    let mut in_loop = BitSet::new(f.blocks.len());
    for &b in &l.blocks {
        in_loop.insert(b.index());
    }
    let mut entries: SmallVec<[(Inst, Block); 4]> = SmallVec::new();
    for &p in cfg.preds(h) {
        if in_loop.contains(p.index()) || entries.iter().any(|&(_, q)| q == p) {
            continue;
        }
        entries.push((f.terminator(p)?, p));
    }
    let mut clean = BitSet::new(f.blocks.len());
    clean.insert(h.index());
    let mut defs: Vec<Value> = Vec::new();
    for &b in &l.blocks {
        defs.extend_from_slice(f.block_params(b));
        for &i in f.block_insts(b) {
            if !is_const(f.inst(i)) {
                defs.extend(f.inst_results(i));
            }
        }
    }
    defs.sort_unstable();
    let c = Cand { header: h, blocks: l.blocks.clone(), in_loop, entries, clean, defs };
    let first = entry_args(f, &c).next()?;
    let same = entry_args(f, &c).all(|l| {
        let (x, y) = (f.list(first), f.list(l));
        x.len() == y.len() && x.iter().zip(y).all(|(&x, &y)| same_outside(f, x, y, 0))
    });
    same.then_some(c)
}

/// The argument lists of the edges that enter `c` from outside. The edges
/// are looked up each time: replaying a loop turns `brif`s of its blocks
/// into jumps, and such a block may be one that enters `c`.
fn entry_args<'a>(f: &'a Function, c: &'a Cand) -> impl Iterator<Item = ValueList> + 'a {
    c.entries.iter().flat_map(move |&(t, _)| {
        (0..num_edges(f, t)).filter_map(move |e| {
            let d = edge(f, t, e);
            (d.block == c.header).then_some(d.args)
        })
    })
}

/// Whether `a` and `b`, both defined outside the loops, are the same value:
/// one SSA value, equal constants, or the same pure operation on such.
fn same_outside(f: &Function, a: Value, b: Value, depth: u32) -> bool {
    let (a, b) = (f.resolve(a), f.resolve(b));
    if a == b {
        return true;
    }
    if f.value_type(a) != f.value_type(b) || depth > 2 {
        return false;
    }
    match (f.value_inst_data(a), f.value_inst_data(b)) {
        (Some(InstData::Iconst { .. }), Some(InstData::Iconst { .. })) => const_of(f, a) == const_of(f, b),
        (Some(&InstData::SymbolAddr { sym: s1, offset: o1 }), Some(&InstData::SymbolAddr { sym: s2, offset: o2 })) => s1 == s2 && o1 == o2,
        (Some(&InstData::Unary { op: p1, arg: x1, .. }), Some(&InstData::Unary { op: p2, arg: x2, .. })) => {
            p1 == p2 && same_outside(f, x1, x2, depth + 1)
        }
        (Some(&InstData::Binary { op: p1, args: [x1, y1] }), Some(&InstData::Binary { op: p2, args: [x2, y2] })) => {
            p1 == p2 && !p1.can_trap() && same_outside(f, x1, x2, depth + 1) && same_outside(f, y1, y2, depth + 1)
        }
        _ => false,
    }
}

fn is_const(d: &InstData) -> bool {
    matches!(d, InstData::Iconst { .. } | InstData::SymbolAddr { .. })
}

/// The instruction with its operands in a fixed order, so that the copies
/// of a loop compare equal after `cse` commuted some of them: a constant
/// operand goes second, else a value from outside the loop goes second.
fn canon(f: &Function, c: &Cand, d: InstData) -> InstData {
    let second = |x: Value, y: Value| {
        let (x, y) = (f.resolve(x), f.resolve(y));
        let konst = |v: Value| f.value_inst_data(v).is_some_and(is_const);
        let outside = |v: Value| c.defs.binary_search(&v).is_err();
        (konst(x) && !konst(y)) || (!konst(x) && !konst(y) && outside(x) && !outside(y))
    };
    match d {
        InstData::Binary { op, args: [x, y] } if op.is_commutative() && second(x, y) => InstData::Binary { op, args: [y, x] },
        InstData::Icmp { cc, args: [x, y] } if second(x, y) => InstData::Icmp { cc: cc.swap(), args: [y, x] },
        d => d,
    }
}

/// Whether loop `b` has the instructions of loop `a`, block for block, with
/// the same operands: values of the loops correspond, constants are equal
/// (wherever they are defined), values from outside are the same.
fn isomorphic(f: &Function, a: &Cand, b: &Cand) -> bool {
    if a.blocks.len() != b.blocks.len() || a.defs.len() != b.defs.len() {
        return false;
    }
    let mut bmap: FxHashMap<Block, Block> = FxHashMap::default();
    let mut vmap: FxHashMap<Value, Value> = FxHashMap::default();
    // Operand pairs, checked once every value of the loops is mapped.
    let mut pairs: Vec<(Value, Value)> = Vec::new();
    let mut work: Vec<(Block, Block)> = vec![(a.header, b.header)];
    bmap.insert(a.header, b.header);
    while let Some((ba, bb)) = work.pop() {
        let (pa, pb) = (f.block_params(ba), f.block_params(bb));
        if pa.len() != pb.len() {
            return false;
        }
        for (&x, &y) in pa.iter().zip(pb) {
            if f.value_type(x) != f.value_type(y) {
                return false;
            }
            vmap.insert(x, y);
        }
        let mut ia = f.block_insts(ba).iter().copied().filter(|&i| !is_const(f.inst(i)));
        let mut ib = f.block_insts(bb).iter().copied().filter(|&i| !is_const(f.inst(i)));
        loop {
            let (x, y) = match (ia.next(), ib.next()) {
                (Some(x), Some(y)) => (x, y),
                (None, None) => break,
                _ => return false,
            };
            let mut dests: SmallVec<[(BlockCall, BlockCall); 4]> = SmallVec::new();
            match (canon(f, a, *f.inst(x)), canon(f, b, *f.inst(y))) {
                (InstData::Unary { op: p1, ty: t1, arg: x1 }, InstData::Unary { op: p2, ty: t2, arg: x2 }) => {
                    if p1 != p2 || t1 != t2 {
                        return false;
                    }
                    pairs.push((x1, x2));
                }
                (InstData::Binary { op: p1, args: [x1, y1] }, InstData::Binary { op: p2, args: [x2, y2] }) => {
                    if p1 != p2 {
                        return false;
                    }
                    pairs.extend([(x1, x2), (y1, y2)]);
                }
                (InstData::Icmp { cc: c1, args: [x1, y1] }, InstData::Icmp { cc: c2, args: [x2, y2] }) => {
                    if c1 != c2 {
                        return false;
                    }
                    pairs.extend([(x1, x2), (y1, y2)]);
                }
                (InstData::Select { cond: c1, args: [x1, y1] }, InstData::Select { cond: c2, args: [x2, y2] }) => {
                    pairs.extend([(c1, c2), (x1, x2), (y1, y2)]);
                }
                (
                    InstData::Load { ty: t1, flags: f1, addr: a1, offset: o1 },
                    InstData::Load { ty: t2, flags: f2, addr: a2, offset: o2 },
                ) => {
                    if t1 != t2 || f1 != f2 || o1 != o2 {
                        return false;
                    }
                    pairs.push((a1, a2));
                }
                (InstData::Jump { dest: d1 }, InstData::Jump { dest: d2 }) => dests.push((d1, d2)),
                (
                    InstData::Brif { cond: c1, then_dest: t1, else_dest: e1 },
                    InstData::Brif { cond: c2, then_dest: t2, else_dest: e2 },
                ) => {
                    pairs.push((c1, c2));
                    dests.extend([(t1, t2), (e1, e2)]);
                }
                (InstData::Switch { arg: x1, table: s1 }, InstData::Switch { arg: x2, table: s2 }) => {
                    let (s1, s2) = (&f.switches[s1.index()], &f.switches[s2.index()]);
                    if s1.cases.len() != s2.cases.len() {
                        return false;
                    }
                    pairs.push((x1, x2));
                    dests.push((s1.default, s2.default));
                    for (&(k1, d1), &(k2, d2)) in s1.cases.iter().zip(&s2.cases) {
                        if k1 != k2 {
                            return false;
                        }
                        dests.push((d1, d2));
                    }
                }
                _ => return false,
            }
            for (rx, ry) in f.inst_results(x).zip(f.inst_results(y)) {
                if f.value_type(rx) != f.value_type(ry) {
                    return false;
                }
                vmap.insert(rx, ry);
            }
            for (d1, d2) in dests {
                let (in1, in2) = (a.in_loop.contains(d1.block.index()), b.in_loop.contains(d2.block.index()));
                if in1 != in2 {
                    return false;
                }
                if !in1 {
                    // Where the loops leave to does not matter.
                    continue;
                }
                match bmap.get(&d1.block) {
                    Some(&m) if m != d2.block => return false,
                    Some(_) => {}
                    None => {
                        bmap.insert(d1.block, d2.block);
                        work.push((d1.block, d2.block));
                    }
                }
                let (l1, l2) = (f.list(d1.args), f.list(d2.args));
                if l1.len() != l2.len() {
                    return false;
                }
                pairs.extend(l1.iter().copied().zip(l2.iter().copied()));
            }
        }
    }
    if bmap.len() != a.blocks.len() {
        return false;
    }
    // The block map must be one to one.
    let mut seen = BitSet::new(f.blocks.len());
    if !bmap.values().all(|m| seen.insert(m.index())) {
        return false;
    }
    pairs.iter().all(|&(x, y)| {
        let (x, y) = (f.resolve(x), f.resolve(y));
        match vmap.get(&x) {
            Some(&m) => m == y,
            None => b.defs.binary_search(&y).is_err() && same_outside(f, x, y, 0),
        }
    })
}

/// Whether every path from `a`'s header to `p` is free of memory writes
/// (backward search from `p`; `a.clean` remembers what was proven).
fn clean_from(f: &Function, cx: &PassCtx, cfg: &Cfg, a: &mut Cand, p: Block) -> bool {
    let mut seen = BitSet::new(f.blocks.len());
    let mut stack = vec![p];
    let mut visited: Vec<Block> = Vec::new();
    seen.insert(p.index());
    while let Some(x) = stack.pop() {
        if a.clean.contains(x.index()) {
            continue;
        }
        if visited.len() >= MAX_REGION || crate::fnattr::block_clobbers(f, cx, x) || cfg.preds(x).is_empty() {
            return false;
        }
        visited.push(x);
        for &q in cfg.preds(x) {
            if seen.insert(q.index()) {
                stack.push(q);
            }
        }
    }
    for x in visited {
        a.clean.insert(x.index());
    }
    true
}

/// Enters `b` with the final header params of `a` and removes the edges an
/// iteration that leaves the loop cannot take. Returns false (nothing
/// changed) if a `switch` would lose its default.
fn replay(f: &mut Function, a: &Cand, b: &Cand) -> bool {
    // Blocks that reach an exit edge without going through the header again.
    let mut alive = BitSet::new(f.blocks.len());
    loop {
        let mut grew = false;
        for &x in &b.blocks {
            if alive.contains(x.index()) {
                continue;
            }
            let Some(t) = f.terminator(x) else { return false };
            let mut ok = false;
            f.for_each_dest(t, |d| {
                ok |= !b.in_loop.contains(d.block.index()) || (d.block != b.header && alive.contains(d.block.index()));
            });
            if ok {
                alive.insert(x.index());
                grew = true;
            }
        }
        if !grew {
            break;
        }
    }
    if !alive.contains(b.header.index()) {
        return false;
    }
    let taken = |d: &BlockCall| !b.in_loop.contains(d.block.index()) || (d.block != b.header && alive.contains(d.block.index()));
    let live: Vec<Block> = b.blocks.iter().copied().filter(|x| alive.contains(x.index())).collect();
    for &x in &live {
        let Some(t) = f.terminator(x) else { return false };
        if let InstData::Switch { table, .. } = *f.inst(t)
            && !taken(&f.switches[table.index()].default)
        {
            return false;
        }
    }
    for &x in &live {
        let t = f.terminator(x).unwrap();
        match *f.inst(t) {
            InstData::Brif { then_dest, else_dest, .. } => match (taken(&then_dest), taken(&else_dest)) {
                (true, false) => f.insts[t.index()] = InstData::Jump { dest: then_dest },
                (false, true) => f.insts[t.index()] = InstData::Jump { dest: else_dest },
                _ => {}
            },
            InstData::Switch { table, .. }
                if f.switches[table.index()].cases.iter().any(|(_, d)| !taken(d)) =>
            {
                crate::util::switch_mut(f, t).cases.retain(|(_, d)| taken(d));
            }
            _ => {}
        }
    }
    let params: SmallVec<[Value; 8]> = SmallVec::from_slice(f.block_params(a.header));
    for &(t, _) in &b.entries {
        for e in 0..num_edges(f, t) {
            if edge(f, t, e).block == b.header {
                let l = f.make_list(&params);
                edge_mut(f, t, e).args = l;
            }
        }
    }
    true
}

fn replay_loops(f: &mut Function, cx: &PassCtx) -> bool {
    let ana = crate::util::analyses_loops(f);
    let (cfg, dt, li) = (&ana.cfg, ana.dt(), ana.li());
    if li.loops.len() < 2 {
        return false;
    }
    // Candidates in reverse postorder of their headers: a loop comes after
    // the loops whose header dominates it.
    let mut cands: Vec<Cand> = li.loops.iter().filter_map(|l| candidate(f, cfg, l)).collect();
    if cands.len() < 2 {
        return false;
    }
    cands.sort_by_key(|c| dt.rpo_index[c.header.index()]);
    // Loops that were replayed, or contain or lie in one that was.
    let mut gone: Vec<bool> = vec![false; cands.len()];
    let mut changed = false;
    for bi in 1..cands.len() {
        if gone[bi] {
            continue;
        }
        for ai in 0..bi {
            if gone[ai] {
                continue;
            }
            let (head, tail) = cands.split_at_mut(bi);
            let (a, b) = (&mut head[ai], &tail[0]);
            if a.in_loop.contains(b.header.index())
                || b.in_loop.contains(a.header.index())
                || !b.entries.iter().all(|&(_, p)| dt.dominates(a.header, p))
            {
                continue;
            }
            let same_entry = match (entry_args(f, a).next(), entry_args(f, b).next()) {
                (Some(la), Some(lb)) => {
                    let (la, lb) = (f.list(la), f.list(lb));
                    la.len() == lb.len() && la.iter().zip(lb).all(|(&x, &y)| same_outside(f, x, y, 0))
                }
                _ => false,
            };
            if !same_entry || !isomorphic(f, a, b) || !b.entries.iter().all(|&(_, p)| clean_from(f, cx, cfg, a, p)) {
                continue;
            }
            if replay(f, a, b) {
                changed = true;
                for (k, c) in cands.iter().enumerate() {
                    if c.in_loop.contains(cands[bi].header.index()) || cands[bi].in_loop.contains(c.header.index()) {
                        gone[k] = true;
                    }
                }
                break;
            }
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::OptLevel;

    #[test]
    fn cleanup_revisits_cse_after_operand_normalization() {
        let mut m = forge_ir::parse::parse_module(r#"
func @f(i8) -> i8 export {
block0(v0: i8):
  v1 = iconst.i8 100
  v2 = icmp ult v0, v1
  brif v2, block1, block2
block1:
  v3 = iconst.i8 1
  v4 = iadd v0, v3
  v5, v6 = uadd_overflow v3, v0
  return v6
block2:
  v7 = iconst.i8 0
  return v7
}
"#).unwrap();
        let f = m.bodies.iter_mut().flatten().next().unwrap();
        let cx = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
        clean_up(f, &cx);
        assert!(!f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Overflow { .. })), "{f}");
    }
}
