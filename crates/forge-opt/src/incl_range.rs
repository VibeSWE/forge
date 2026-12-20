//! Inclusive-range loops whose test keeps the counter off its wrap point
//! become plain counted loops, before the loop passes.
//!
//! ```text
//! p: jump h(s, 0)                          p: e1 = iadd end, 1  (n for end = n - 1)
//! h(x, exh): brif exh, ea, c                  jump h(s)
//! c: t = icmp ugt x, end            =>     h(x): t = icmp ult x, e1
//!    brif t, eb, b                               brif t, b, eb
//! b: ...body...                            b: ...body...
//!    nx, ov = uadd_overflow x, 1              nx = iadd x, 1
//!    jump h(nx, ov)                           jump h(nx)
//! ```
//! The inlined `RangeInclusive::next` carries an `exhausted` flag, set when
//! `x + 1` wraps. The body runs only under `x <= end`, so when `end` is
//! below the type's maximum, `x + 1` does not wrap there: the flag is zero
//! on every arrival at `h`, its test never leaves, the overflow add is a
//! plain add, and `x > end` is `!(x < end + 1)` (`end + 1` does not wrap).
//! The loop is then `for x in s..end + 1`, the shape the vectorizer,
//! `range_version` and the bounds-check folds of `cse` take: they run
//! after this pass, while `rotate` (which handles the flag for any `end`)
//! runs after them. `end` is below the maximum when it is a constant below
//! it, `n - 1` with `n != 0` known where the loop is entered (`0..=n - 1`,
//! `0..=len.checked_sub(1)?`), or `end < y` holds there.
//!
//! A countdown (`(s..=e).rev()`: `x < s` leaves, `usub_overflow x, 1`)
//! loses its flag the same way when `s` is above the minimum; its test
//! stays. Signed counters (`sadd_overflow` / `ssub_overflow` with signed
//! compares) take the signed bounds.
//!
//! The rewrite and each guard are proved in Lean 4
//! (`wave28_incl_inclusive_range.lean`): `half_open_refines` (forward),
//! `countdown_refines` (reverse), with a counterexample per guard
//! (`need_*`). The guards here are named after them in comments.

use forge_ir::analysis::{Cfg, DomTree};
use forge_ir::*;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::util::*;

const MAX_ROUNDS: usize = 8;

// Guards a negative-control test may switch off (each test that a guard
// rejects a counterexample also shows the rewrite going wrong without it).
const G_ZERO_ENTRY: u8 = 1;
const G_UNIT_STEP: u8 = 2;
const G_BOUND: u8 = 4;
const G_FLAG_USES: u8 = 8;

#[cfg(test)]
thread_local! {
    static SKIP: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}

#[inline(always)]
fn checks(g: u8) -> bool {
    #[cfg(test)]
    {
        SKIP.with(|s| s.get() & g == 0)
    }
    #[cfg(not(test))]
    {
        let _ = g;
        true
    }
}

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    if !may_have_loops(f) {
        return false;
    }
    let mut changed = false;
    for _ in 0..MAX_ROUNDS {
        let Some(m) = find(f, cx) else { break };
        apply(f, &m);
        changed = true;
    }
    changed
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Dir {
    /// `x > end` leaves, `x + 1` steps.
    Up,
    /// `x < start` leaves, `x - 1` steps.
    Down,
}

/// Where the forward loop's `end + 1` comes from.
#[derive(Clone, Copy)]
enum Next {
    /// `end` is `n - 1`: `end + 1` is `n`.
    Value(Value),
    /// `end` is a constant.
    Const(u128),
    /// `iadd end, 1` placed right after the definition of `end`
    /// (`after`), or first in `block` for a block parameter.
    AddOne { block: Block, after: Option<Inst> },
}

struct Match {
    h: Block,
    cmp_b: Block,
    exh_idx: usize,
    cur_idx: usize,
    entries: SmallVec<[Block; 2]>,
    latch: Block,
    ov_inst: Inst,
    ov_block: Block,
    dir: Dir,
    signed: bool,
    ty: Type,
    bound: Value,
    next: Option<Next>,
    stay: BlockCall,
    exit: BlockCall,
}

/// Every edge from `ep` into `h` passes `iconst.i8 0` for parameter `k`,
/// directly or through a parameter of a block outside the loop all of
/// whose incoming edges pass it. (Lean: `need_zero_entry`.)
fn entry_passes_zero(f: &Function, cfg: &Cfg, in_loop: &BitSet, ep: Block, h: Block, k: usize) -> bool {
    let zero = |v: Value| iconst_of(f, f.resolve(v)) == Some((Type::I8, 0));
    let zero_or_zero_param = |v: Value| {
        let v = f.resolve(v);
        if zero(v) {
            return true;
        }
        let ValueDef::Param(pb, pk) = f.values[v.index()].def else { return false };
        if in_loop.contains(pb.index()) || cfg.preds(pb).is_empty() {
            return false;
        }
        cfg.preds(pb).iter().all(|&pp| {
            let Some(pt) = f.terminator(pp) else { return false };
            let mut any = false;
            for e in 0..num_edges(f, pt) {
                let bc = edge(f, pt, e);
                if bc.block == pb {
                    any = true;
                    if !f.list(bc.args).get(pk as usize).is_some_and(|&a| zero(a)) {
                        return false;
                    }
                }
            }
            any
        })
    };
    let Some(et) = f.terminator(ep) else { return false };
    let mut saw = false;
    for e in 0..num_edges(f, et) {
        let bc = edge(f, et, e);
        if bc.block == h {
            saw = true;
            if !f.list(bc.args).get(k).is_some_and(|&a| zero_or_zero_param(a)) {
                return false;
            }
        }
    }
    saw
}

/// The conditions known in `b` from the two-way branches into the blocks
/// that dominate it: the condition, and whether that side is where it holds.
fn facts(f: &Function, cfg: &Cfg, dt: &DomTree, mut b: Block, mut each: impl FnMut(Value, bool) -> bool) -> bool {
    for _ in 0..64 {
        if let &[p] = cfg.preds(b)
            && let Some(t) = f.terminator(p)
            && let InstData::Brif { cond, then_dest, else_dest } = *f.inst(t)
            && then_dest.block != else_dest.block
            && each(f.resolve(cond), then_dest.block == b)
        {
            return true;
        }
        let Some(d) = dt.idom(b) else { return false };
        if d == b {
            return false;
        }
        b = d;
    }
    false
}

/// The comparison `c` as the strict order it asserts when it is `side`:
/// `(lhs, rhs, signed)` for `lhs < rhs`.
fn strict_less(f: &Function, c: Value, side: bool) -> Option<(Value, Value, bool)> {
    let &InstData::Icmp { cc, args: [p, q] } = f.value_inst_data(c)? else { return None };
    let (p, q) = (f.resolve(p), f.resolve(q));
    match if side { cc } else { cc.inverse() } {
        IntCC::Ult => Some((p, q, false)),
        IntCC::Ugt => Some((q, p, false)),
        IntCC::Slt => Some((p, q, true)),
        IntCC::Sgt => Some((q, p, true)),
        _ => None,
    }
}

/// What is known where the loop is entered: the conditions of the branches
/// into `at` (the header's immediate dominator) and the blocks above it.
struct Entry<'a> {
    f: &'a Function,
    cx: &'a PassCtx<'a>,
    cfg: &'a Cfg,
    dt: &'a DomTree,
    at: Block,
}

/// `n != 0` where the loop is entered (unsigned).
fn nonzero_at(e: &Entry, n: Value) -> bool {
    let Entry { f, cx, cfg, dt, at } = *e;
    if iconst_of(f, n).is_some_and(|(_, c)| c != 0) || known_nonzero(f, cx.decls, n) {
        return true;
    }
    let zero = |v: Value| iconst_of(f, v).is_some_and(|(_, c)| c == 0);
    facts(f, cfg, dt, at, |c, side| {
        if c == n {
            return side;
        }
        if let Some(&InstData::Icmp { cc, args: [p, q] }) = f.value_inst_data(c) {
            let (p, q) = (f.resolve(p), f.resolve(q));
            let holds = if side { cc } else { cc.inverse() };
            if holds == IntCC::Ne && ((p == n && zero(q)) || (q == n && zero(p))) {
                return true;
            }
        }
        // `y < n` (unsigned): `n > y >= 0`.
        strict_less(f, c, side).is_some_and(|(_, r, s)| !s && r == n)
    })
}

/// `v` is `n - 1` (wrapping): `iadd n, -1` or `isub n, 1`.
fn minus_one_of(f: &Function, ty: Type, v: Value) -> Option<Value> {
    let all = mask(ty, u128::MAX);
    match *f.value_inst_data(v)? {
        InstData::Binary { op: BinaryOp::Iadd, args: [a, b] } => {
            let (a, b) = (f.resolve(a), f.resolve(b));
            if iconst_of(f, b) == Some((ty, all)) {
                Some(a)
            } else if iconst_of(f, a) == Some((ty, all)) {
                Some(b)
            } else {
                None
            }
        }
        InstData::Binary { op: BinaryOp::Isub, args: [a, b] } => {
            (iconst_of(f, f.resolve(b)) == Some((ty, 1))).then(|| f.resolve(a))
        }
        _ => None,
    }
}

/// `end` is below the maximum of `ty` (signed or not) where `at` is
/// reached, so `end + 1` does not wrap. (Lean: `need_end_below_max`;
/// the sources: `pred_below_max`, `lt_below_max`.)
fn below_max(e: &Entry, end: Value, ty: Type, signed: bool) -> bool {
    let Entry { f, cfg, dt, at, .. } = *e;
    let full = mask(ty, u128::MAX);
    if let Some((_, c)) = iconst_of(f, end) {
        return if signed { sext(ty, c) < (full >> 1) as i128 } else { c < full };
    }
    if !signed && let Some(n) = minus_one_of(f, ty, end) && nonzero_at(e, n) {
        return true;
    }
    // `end < y` for some `y`.
    facts(f, cfg, dt, at, |c, side| strict_less(f, c, side).is_some_and(|(l, _, s)| s == signed && l == end))
}

/// `start` is above the minimum of `ty` (signed or not) where `at` is
/// reached, so `x - 1` does not wrap for `x >= start`. (Lean:
/// `need_start_above_min`; the sources: `gt_above_min`.)
fn above_min(e: &Entry, start: Value, ty: Type, signed: bool) -> bool {
    let Entry { f, cfg, dt, at, .. } = *e;
    if let Some((_, c)) = iconst_of(f, start) {
        let full = mask(ty, u128::MAX);
        return if signed { sext(ty, c) > -((full >> 1) as i128) - 1 } else { c != 0 };
    }
    if !signed {
        return nonzero_at(e, start);
    }
    // `y < start` (signed) for some `y`.
    facts(f, cfg, dt, at, |c, side| strict_less(f, c, side).is_some_and(|(_, r, s)| s && r == start))
}

fn find(f: &Function, cx: &PassCtx) -> Option<Match> {
    let entry = f.entry_block()?;
    let ana = analyses_loops(f);
    let (cfg, dt, li) = (&ana.cfg, ana.dt(), ana.li());
    let mut ib: Option<Vec<Block>> = None;
    for l in &li.loops {
        let h = l.header;
        if h == entry || !dt.is_reachable(h) {
            continue;
        }
        // `h: brif exh, ea, c` with `exh` a parameter of `h`.
        let &[h_term] = f.block_insts(h) else { continue };
        let InstData::Brif { cond, then_dest, else_dest } = *f.inst(h_term) else { continue };
        let params = f.block_params(h);
        let Some(exh_idx) = params.iter().position(|&p| p == f.resolve(cond)) else { continue };
        let v_exh = params[exh_idx];
        if f.value_type(v_exh) != Type::I8 {
            continue;
        }
        let mut in_loop = BitSet::new(f.blocks.len());
        for &b in &l.blocks {
            in_loop.insert(b.index());
        }
        if in_loop.contains(then_dest.block.index()) || !in_loop.contains(else_dest.block.index()) {
            continue;
        }
        // Only `h` is entered from outside the loop; one latch.
        if l.blocks.iter().any(|&b| b != h && cfg.preds(b).iter().any(|p| !in_loop.contains(p.index()))) {
            continue;
        }
        let mut entries: SmallVec<[Block; 2]> = SmallVec::new();
        let mut latches: SmallVec<[Block; 2]> = SmallVec::new();
        for &p in cfg.preds(h) {
            if in_loop.contains(p.index()) {
                latches.push(p);
            } else {
                entries.push(p);
            }
        }
        let (&[latch], false) = (&latches[..], entries.is_empty()) else { continue };
        let cmp_b = else_dest.block;
        if latch == h
            || latch == cmp_b
            || cmp_b == h
            || !f.list(else_dest.args).is_empty()
            || !f.block_params(cmp_b).is_empty()
            || cfg.preds(cmp_b) != [h]
        {
            continue;
        }
        // Lean: `need_zero_entry`.
        if checks(G_ZERO_ENTRY) && !entries.iter().all(|&ep| entry_passes_zero(f, cfg, &in_loop, ep, h, exh_idx)) {
            continue;
        }
        // `c`: one compare (and constants), one side staying in a block of
        // its own, the other leaving.
        let Some((&c_term, c_body)) = f.block_insts(cmp_b).split_last() else { continue };
        let InstData::Brif { cond: c_cond, then_dest: c_then, else_dest: c_else } = *f.inst(c_term) else { continue };
        if c_then.block == c_else.block {
            continue;
        }
        let (t_in, e_in) = (in_loop.contains(c_then.block.index()), in_loop.contains(c_else.block.index()));
        if t_in == e_in {
            continue;
        }
        let (stay, exit, exit_then) = if t_in { (c_then, c_else, false) } else { (c_else, c_then, true) };
        let s = stay.block;
        if s == h || s == cmp_b || !f.list(stay.args).is_empty() || !f.block_params(s).is_empty() || cfg.preds(s) != [cmp_b] {
            continue;
        }
        let ValueDef::Result(ci, 0) = f.values[f.resolve(c_cond).index()].def else { continue };
        if !c_body.contains(&ci) || c_body.iter().any(|&i| i != ci && !matches!(f.inst(i), InstData::Iconst { .. })) {
            continue;
        }
        let Some((lo, hi, signed)) = strict_less(f, f.first_result(ci), exit_then) else { continue };
        let ty = f.value_type(lo);
        if !matches!(ty, Type::I8 | Type::I16 | Type::I32 | Type::I64) {
            continue;
        }
        // The latch jumps back with `(nx, ov) = overflow(x, 1)` for `(x, exh)`.
        let Some(latch_term) = f.terminator(latch) else { continue };
        let InstData::Jump { dest } = *f.inst(latch_term) else { continue };
        if dest.block != h {
            continue;
        }
        let back: SmallVec<[Value; 8]> = f.list(dest.args).iter().map(|&v| f.resolve(v)).collect();
        if back.len() != params.len() {
            continue;
        }
        let v_ov = back[exh_idx];
        // Leaves when `lo < hi`: `end < x` steps up, `x < start` steps down.
        for (dir, x, bound) in [(Dir::Up, hi, lo), (Dir::Down, lo, hi)] {
            let Some(cur_idx) = params.iter().position(|&p| p == x) else { continue };
            if cur_idx == exh_idx {
                continue;
            }
            let ValueDef::Result(ov_inst, 0) = f.values[back[cur_idx].index()].def else { continue };
            if !matches!(f.values[v_ov.index()].def, ValueDef::Result(i, 1) if i == ov_inst) {
                continue;
            }
            // Lean: `need_unit_step` (and the direction / signedness match).
            let InstData::Overflow { op, args: [o0, o1] } = *f.inst(ov_inst) else { continue };
            let (o0, o1) = (f.resolve(o0), f.resolve(o1));
            let one = |v: Value| iconst_of(f, v) == Some((ty, 1));
            let step_ok = match (dir, signed, op) {
                (Dir::Up, false, OverflowOp::Uadd) | (Dir::Up, true, OverflowOp::Sadd) => (o0 == x && one(o1)) || (o1 == x && one(o0)),
                (Dir::Down, false, OverflowOp::Usub) | (Dir::Down, true, OverflowOp::Ssub) => o0 == x && one(o1),
                _ => false,
            };
            if !step_ok && checks(G_UNIT_STEP) {
                continue;
            }
            let ib = ib.get_or_insert_with(|| inst_blocks(f));
            let ov_block = ib[ov_inst.index()];
            if !ov_block.is_valid() || !in_loop.contains(ov_block.index()) || !dt.dominates(ov_block, latch) {
                continue;
            }
            // The bound is computed before the loop. Lean: `need_invariant`.
            let bound_at = match f.values[bound.index()].def {
                ValueDef::Param(pb, _) if !in_loop.contains(pb.index()) => Some((pb, None)),
                ValueDef::Result(di, _) => {
                    let db = ib[di.index()];
                    let outside = db.is_valid() && !in_loop.contains(db.index()) && !f.inst(di).is_terminator();
                    (matches!(f.inst(di), InstData::Iconst { .. }) || outside).then_some((db, Some(di)))
                }
                _ => None,
            };
            let Some((bound_block, bound_after)) = bound_at else { continue };
            // The flag is used only by the test in `h`, the overflow bit
            // only on the back edge.
            let mut ok = true;
            let mut ov_uses = 0;
            for &b in &f.layout {
                for &i in f.block_insts(b) {
                    f.for_each_arg(i, |a| {
                        let a = f.resolve(a);
                        if a == v_exh && i != h_term {
                            ok = false;
                        }
                        if a == v_ov {
                            ov_uses += 1;
                            ok &= i == latch_term;
                        }
                    });
                }
                if !ok {
                    break;
                }
            }
            if (!ok || ov_uses != 1) && checks(G_FLAG_USES) {
                continue;
            }
            // The wrap point is out of reach. Lean: `need_end_below_max`,
            // `need_start_above_min`.
            let Some(at) = dt.idom(h) else { continue };
            let entry_facts = Entry { f, cx, cfg, dt, at };
            let guard = match dir {
                Dir::Up => below_max(&entry_facts, bound, ty, signed),
                Dir::Down => above_min(&entry_facts, bound, ty, signed),
            };
            if !guard && checks(G_BOUND) {
                continue;
            }
            let next = match dir {
                Dir::Down => None,
                Dir::Up => Some(if let Some(n) = minus_one_of(f, ty, bound) {
                    Next::Value(n)
                } else if let Some((_, c)) = iconst_of(f, bound) {
                    Next::Const(mask(ty, c.wrapping_add(1)))
                } else if bound_block.is_valid() {
                    Next::AddOne { block: bound_block, after: bound_after }
                } else {
                    continue;
                }),
            };
            return Some(Match { h, cmp_b, exh_idx, cur_idx, entries, latch, ov_inst, ov_block, dir, signed, ty, bound, next, stay, exit });
        }
    }
    None
}

fn apply(f: &mut Function, m: &Match) {
    let h = m.h;
    let x = f.block_params(h)[m.cur_idx];
    let mut pre_h: SmallVec<[Inst; 2]> = SmallVec::new();
    // `end + 1`.
    let e1 = match m.next {
        None => None,
        Some(Next::Value(n)) => Some(n),
        Some(Next::Const(c)) => {
            let (ki, kv) = make_const(f, m.ty, c).unwrap();
            pre_h.push(ki);
            Some(kv)
        }
        Some(Next::AddOne { block, after }) => {
            let (ki, kv) = make_const(f, m.ty, 1).unwrap();
            let (ai, av) = make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [m.bound, kv] }, m.ty);
            let pos = match after {
                Some(di) => f.blocks[block.index()].insts.iter().position(|&i| i == di).unwrap() + 1,
                None => 0,
            };
            f.blocks[block.index()].insts.splice(pos..pos, [ki, ai]);
            Some(av)
        }
    };
    // The overflow op becomes a plain step.
    let v_next = f.first_result(m.ov_inst);
    let step = match m.dir {
        Dir::Up => 1,
        Dir::Down => mask(m.ty, u128::MAX),
    };
    let (ki, kv) = make_const(f, m.ty, step).unwrap();
    let (ai, av) = make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [x, kv] }, m.ty);
    let insts = &mut f.blocks[m.ov_block.index()].insts;
    let pos = insts.iter().position(|&i| i == m.ov_inst).unwrap();
    insts.splice(pos..=pos, [ki, ai]);
    f.values[v_next.index()].def = ValueDef::Alias(av);
    // Drop the flag from every edge into `h` and from `h`.
    let drop_flag = |f: &mut Function, t: Inst| {
        crate::thread::clone_lists(f, t);
        for e in 0..num_edges(f, t) {
            let bc = edge(f, t, e);
            if bc.block == h {
                let args: SmallVec<[Value; 8]> = f
                    .list(bc.args)
                    .iter()
                    .enumerate()
                    .filter(|&(k, _)| k != m.exh_idx)
                    .map(|(_, &v)| f.resolve(v))
                    .collect();
                let nb = f.block_call(h, &args);
                *edge_mut(f, t, e) = nb;
            }
        }
    };
    for &ep in m.entries.iter().chain([&m.latch]) {
        let t = f.terminator(ep).unwrap();
        drop_flag(f, t);
    }
    f.blocks[h.index()].params.remove(m.exh_idx);
    for (k, &pv) in f.blocks[h.index()].params.iter().enumerate().skip(m.exh_idx) {
        f.values[pv.index()].def = ValueDef::Param(h, k as u16);
    }
    // `h` takes the test of `c` (forward: `x < end + 1`).
    let c_insts = std::mem::take(&mut f.blocks[m.cmp_b.index()].insts);
    let (&c_term, c_body) = c_insts.split_last().unwrap();
    let mut new_h: Vec<Inst> = c_body.to_vec();
    new_h.extend(pre_h);
    match e1 {
        Some(e1) => {
            let cc = if m.signed { IntCC::Slt } else { IntCC::Ult };
            let (ti, tv) = make1(f, InstData::Icmp { cc, args: [x, e1] }, Type::I8);
            new_h.push(ti);
            new_h.push(f.make_inst(InstData::Brif { cond: tv, then_dest: m.stay, else_dest: m.exit }, &[]));
        }
        None => new_h.push(c_term),
    }
    f.blocks[h.index()].insts = new_h;
    remove_unreachable_blocks(f);
    resolve_aliases(f);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::OptLevel;
    use forge_interp::{Val, check_refines, run_outcome};
    use forge_ir::{parse::parse_module, verify::verify_module};

    const EDGE: [u8; 14] = [0, 1, 2, 3, 9, 100, 126, 127, 128, 129, 200, 253, 254, 255];
    const LENS: [u8; 4] = [0, 3, 128, 255];

    /// A `for x in s..=e` (or `(s..=e).rev()`) loop on `i8` as the inlined
    /// `RangeInclusive::next` leaves it: the body reports each `x` to
    /// `@sink` (the call log is the trace) and checks it against `len`.
    /// The flag's exit returns `acc + 7777`, the compare's exit `acc`.
    struct Shape {
        signed: bool,
        down: bool,
        /// Defines `e` in the entry block.
        end: &'static str,
        /// The entry block's terminator (to `block1`, or `block9` to return 0).
        pre: &'static str,
        exh0: i8,
        step: i8,
        extra: &'static str,
    }

    impl Shape {
        fn up(end: &'static str, pre: &'static str) -> Self {
            Shape { signed: false, down: false, end, pre, exh0: 0, step: 1, extra: "" }
        }

        fn src(&self) -> String {
            let (lt, ov, ext) = match (self.signed, self.down) {
                (false, false) => ("ult", "uadd_overflow k, x", "uext"),
                (true, false) => ("slt", "sadd_overflow k, x", "sext"),
                (false, true) => ("ult", "usub_overflow x, k", "uext"),
                (true, true) => ("slt", "ssub_overflow x, k", "sext"),
            };
            // Up leaves on `e < x` from `s`; down leaves on `x < s` from `e`.
            let (test, start) = if self.down { ("x, s", "e") } else { ("e, x", "s") };
            format!(
                r#"
decl @sink(i64) import
decl @panic_bounds(i64, i64) import cold noreturn
func @f(i8, i8, i8, i8) -> i64 export {{
block0(s: i8, n: i8, y: i8, len: i8):
  z64 = iconst.i64 0
  {end}
  {pre}
block1:
  z8 = iconst.i8 {exh0}
  jump block2(z64, {start}, z8)
block2(acc: i64, x: i8, exh: i8):
  brif exh, block7, block3
block3:
  out = icmp {lt} {test}
  brif out, block8, block4
block4:
  k = iconst.i8 {step}
  nx, ov = {ov}
  ok = icmp ugt len, x
  brif ok, block5, block6
block5:
  x64 = {ext}.i64 x
  call @sink(x64)
  {extra}
  acc1 = iadd acc, x64
  jump block2(acc1, nx, ov)
block6: cold
  x64p = uext.i64 x
  len64 = uext.i64 len
  call @panic_bounds(x64p, len64)
  trap 1
block7:
  big = iconst.i64 7777
  r7 = iadd acc, big
  return r7
block8:
  return acc
block9:
  return z64
}}
"#,
                end = self.end,
                pre = self.pre,
                exh0 = self.exh0,
                step = self.step,
                extra = self.extra,
            )
        }

        /// The module before and after the pass (with the guards in `skip`
        /// off), and whether it fired.
        fn rewrite(&self, skip: u8) -> (Module, Module, bool) {
            let orig = parse_module(&self.src()).unwrap();
            verify_module(&orig).unwrap();
            let mut m = orig.clone();
            let id = m.decls.func_by_name("f").unwrap();
            let cx = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
            SKIP.with(|s| s.set(skip));
            let fired = run(m.bodies[id.index()].as_mut().unwrap(), &cx);
            SKIP.with(|s| s.set(0));
            (orig, m, fired)
        }
    }

    /// Every `(s, n, y, len)` from the edge values: the first mismatch.
    fn mismatch(orig: &Module, m: &Module) -> Option<String> {
        let id = orig.decls.func_by_name("f").unwrap();
        for s in EDGE {
            for n in EDGE {
                for y in [0u8, 101, 255] {
                    for len in LENS {
                        let args = [Val::i8(s as i8), Val::i8(n as i8), Val::i8(y as i8), Val::i8(len as i8)];
                        if let Err(e) = check_refines(&run_outcome(orig, id, &args, 200_000), &run_outcome(m, id, &args, 200_000)) {
                            return Some(format!("s={s} n={n} y={y} len={len}: {e}"));
                        }
                    }
                }
            }
        }
        None
    }

    /// Some `icmp cc _, p` in `f` whose second operand is entry parameter `k`.
    fn tests_against_param(m: &Module, cc: IntCC, k: usize) -> bool {
        let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
        let p = f.block_params(f.entry_block().unwrap())[k];
        f.layout_insts().any(|(_, i)| matches!(*f.inst(i), InstData::Icmp { cc: c, args: [_, b] } if c == cc && f.resolve(b) == p))
    }

    /// The entry block computes `iadd e, _` for the `bor` that defines `e`.
    fn adds_one_to_end_in_entry(m: &Module) -> bool {
        let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
        let entry = f.entry_block().unwrap();
        let insts = f.block_insts(entry);
        let Some(&e) = insts.iter().find(|&&i| matches!(f.inst(i), InstData::Binary { op: BinaryOp::Bor, .. })) else { return false };
        let ev = f.first_result(e);
        insts.iter().any(|&i| matches!(*f.inst(i), InstData::Binary { op: BinaryOp::Iadd, args: [a, _] } if f.resolve(a) == ev))
    }

    fn ir(m: &Module) -> String {
        let id = m.decls.func_by_name("f").unwrap();
        forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls))
    }

    /// The rewrite fires, leaves no flag, and refines on every edge input.
    fn assert_fires(sh: &Shape) -> String {
        let (orig, m, fired) = sh.rewrite(0);
        assert!(fired, "expected the rewrite:\n{}", sh.src());
        verify_module(&m).unwrap();
        let text = ir(&m);
        assert!(!text.contains("_overflow") && !text.contains("7777"), "flag left:\n{text}");
        if let Some((b, i, v)) = crate::util::find_aliased_operand(m.body(m.decls.func_by_name("f").unwrap()).unwrap()) {
            panic!("aliased operand {v} in {i} ({b}):\n{text}");
        }
        if let Some(e) = mismatch(&orig, &m) {
            panic!("{e}\n{text}");
        }
        text
    }

    /// The guard `g` rejects `sh`; without it the rewrite fires and is wrong
    /// (invalid IR or a different outcome): the negative control.
    fn assert_guarded_by(sh: &Shape, g: u8) {
        let (_, _, fired) = sh.rewrite(0);
        assert!(!fired, "guard {g} must reject:\n{}", sh.src());
        let (orig, m, fired) = sh.rewrite(g);
        assert!(fired, "without guard {g} the rewrite should fire:\n{}", sh.src());
        let broken = verify_module(&m).is_err() || mismatch(&orig, &m).is_some();
        assert!(broken, "guard {g} is not needed for this shape:\n{}", ir(&m));
    }

    #[test]
    fn upto_becomes_half_open_on_n() {
        // `if n == 0 { return } for x in s..=n - 1`.
        let sh = Shape::up("m1 = iconst.i8 -1\n  e = iadd n, m1", "brif n, block1, block9");
        let text = assert_fires(&sh);
        // `end + 1` is `n` itself: `x < n`.
        assert!(tests_against_param(&sh.rewrite(0).1, IntCC::Ult, 1), "{text}");
        // The harness runs the loop: `0..=199` reports 200 values in both.
        let (orig, m, _) = sh.rewrite(0);
        let id = orig.decls.func_by_name("f").unwrap();
        let args = [Val::i8(0), Val::i8(200u8 as i8), Val::i8(0), Val::i8(-1)];
        assert_eq!(run_outcome(&orig, id, &args, 200_000).log.len(), 200);
        assert_eq!(run_outcome(&m, id, &args, 200_000).log.len(), 200);
    }

    #[test]
    fn constant_end_below_max_becomes_half_open() {
        assert_fires(&Shape::up("e = iconst.i8 100", "jump block1"));
        assert_fires(&Shape::up("e = iconst.i8 254", "jump block1"));
    }

    #[test]
    fn end_below_some_value_adds_one_before_the_loop() {
        let sh = Shape::up("e = bor n, n", "lt = icmp ult e, y\n  brif lt, block1, block9");
        let text = assert_fires(&sh);
        assert!(adds_one_to_end_in_entry(&sh.rewrite(0).1), "{text}");
        // The same fact as `y > e`, and as the false side of `e >= y`.
        assert_fires(&Shape::up("e = bor n, n", "gt = icmp ugt y, e\n  brif gt, block1, block9"));
        assert_fires(&Shape::up("e = bor n, n", "ge = icmp uge e, y\n  brif ge, block9, block1"));
    }

    #[test]
    fn nonzero_facts_on_n() {
        for pre in [
            "nz = icmp ne n, z8b\n  brif nz, block1, block9",
            "ez = icmp eq n, z8b\n  brif ez, block9, block1",
            "gt = icmp ugt n, y\n  brif gt, block1, block9",
            "lt = icmp ult y, n\n  brif lt, block1, block9",
        ] {
            assert_fires(&Shape::up("z8b = iconst.i8 0\n  m1 = iconst.i8 -1\n  e = iadd n, m1", pre));
        }
    }

    // Lean: `need_end_below_max` (`e = 255` runs 256 - s times, `e + 1`
    // wraps to 0).
    #[test]
    fn end_may_be_max_keeps_the_flag() {
        assert_guarded_by(&Shape::up("e = bor n, n", "jump block1"), G_BOUND);
        assert_guarded_by(&Shape::up("e = iconst.i8 -1", "jump block1"), G_BOUND);
        // `n - 1` without `n != 0`.
        assert_guarded_by(&Shape::up("m1 = iconst.i8 -1\n  e = iadd n, m1", "jump block1"), G_BOUND);
        // `n - 1` under `n != y`, not `n != 0`.
        assert_guarded_by(&Shape::up("m1 = iconst.i8 -1\n  e = iadd n, m1", "ne = icmp ne n, y\n  brif ne, block1, block9"), G_BOUND);
        // `e <= y` does not bound `e` below the maximum.
        assert_guarded_by(&Shape::up("e = bor n, n", "le = icmp ule e, y\n  brif le, block1, block9"), G_BOUND);
    }

    // Lean: `need_zero_entry`.
    #[test]
    fn exhausted_on_entry_keeps_the_flag() {
        let sh = Shape { exh0: 1, ..Shape::up("e = iconst.i8 100", "jump block1") };
        assert_guarded_by(&sh, G_ZERO_ENTRY);
    }

    // Lean: `need_unit_step`.
    #[test]
    fn step_of_two_keeps_the_flag() {
        let sh = Shape { step: 2, ..Shape::up("e = iconst.i8 100", "jump block1") };
        assert_guarded_by(&sh, G_UNIT_STEP);
    }

    // The flag and the overflow bit have no use but the test and the back
    // edge (the rewrite deletes both).
    #[test]
    fn flag_used_in_the_body_keeps_it() {
        let sh = Shape { extra: "f64v = uext.i64 exh\n  call @sink(f64v)", ..Shape::up("e = iconst.i8 100", "jump block1") };
        assert_guarded_by(&sh, G_FLAG_USES);
        let sh = Shape { extra: "o64 = uext.i64 ov\n  call @sink(o64)", ..Shape::up("e = iconst.i8 100", "jump block1") };
        assert_guarded_by(&sh, G_FLAG_USES);
    }

    #[test]
    fn countdown_drops_the_flag_above_zero() {
        let down = |end, pre| Shape { down: true, ..Shape::up(end, pre) };
        // `(s..=e).rev()` with `s != 0`.
        let sh = down("e = bor n, n", "brif s, block1, block9");
        let text = assert_fires(&sh);
        assert!(tests_against_param(&sh.rewrite(0).1, IntCC::Ult, 0), "{text}");
        // Lean: `need_start_above_min` (`s = 0` steps from 0 to 255).
        assert_guarded_by(&down("e = bor n, n", "jump block1"), G_BOUND);
    }

    #[test]
    fn signed_bounds() {
        let sgn = |end, pre| Shape { signed: true, ..Shape::up(end, pre) };
        assert_fires(&sgn("e = iconst.i8 126", "jump block1"));
        assert_fires(&sgn("e = iconst.i8 -100", "jump block1"));
        assert_fires(&sgn("e = bor n, n", "lt = icmp slt e, y\n  brif lt, block1, block9"));
        // 127 is the signed maximum; `e < y` unsigned says nothing signed.
        assert_guarded_by(&sgn("e = iconst.i8 127", "jump block1"), G_BOUND);
        assert_guarded_by(&sgn("e = bor n, n", "lt = icmp ult e, y\n  brif lt, block1, block9"), G_BOUND);
        let sdown = |end, pre| Shape { signed: true, down: true, ..Shape::up(end, pre) };
        assert_fires(&sdown("e = bor n, n", "gt = icmp sgt s, y\n  brif gt, block1, block9"));
        // -128 is the signed minimum.
        assert_guarded_by(&sdown("e = bor n, n", "jump block1"), G_BOUND);
    }
}
