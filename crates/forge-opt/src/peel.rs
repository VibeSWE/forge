//! Repeated peeling of loops that walk constant data.
//!
//! ```text
//! for (i, ch) in "&&".chars().enumerate() { .. }   (syn's peek_punct, inlined
//!                                                  with a constant token)
//! ```
//! The iterator is a pointer into read-only data and its step depends on the
//! bytes it reads (UTF-8 width), so the unroller cannot count iterations.
//! Peeling one iteration in front of the loop, with the constant entry
//! values, lets constant folding read the bytes: the peeled copy decodes
//! `'&'` and enters the loop with another constant pointer. Peeling repeats
//! while that holds; when the loop's entry edge folds away the loop is gone
//! (fully unrolled by partial evaluation). If it is still there after a few
//! peels, the function is restored.
//!
//! The byte loads may go through block params of the loop: the iterator's
//! `next()` returns an `Option<&u8>`, a param that is the pointer or 0.
//! Folding one copy takes several cleanup rounds then (each round resolves
//! one level of params), so the cleanup repeats until the loop's new entry
//! is constant again. After the last peel the copies are folded to the end
//! and `deadloop` runs: work of the last iteration that only fed the next
//! one (syn's cursor walk computing `rest`) is dead.

use forge_ir::analysis::{Cfg, LoopInfo};
use forge_ir::*;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::alias::{Base, decompose};
use crate::tagsplit::clone_blocks;
use crate::util::*;

const MAX_PEELS: usize = 8;
const MAX_LOOP: usize = 200;
const MAX_FIRST_ITER_LOOP: usize = 48;
const MAX_ROUNDS: usize = 6;
const MAX_LATE_PEEL: usize = 140;

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    if !may_have_loops(f) {
        return false;
    }
    // Constant-data peeling requires a read-only data pointer on an entry edge.
    let ptr_ty = f.ptr_ty();
    let has_rodata_arg = f.layout.iter().any(|&b| {
        f.terminator(b).is_some_and(|t| {
            (0..num_edges(f, t)).any(|e| {
                f.list(edge(f, t, e).args)
                    .iter()
                    .any(|&a| f.value_type(a) == ptr_ty && rodata(f, cx, a))
            })
        })
    });
    let mut changed = false;
    if has_rodata_arg {
        let mut tried: Vec<Block> = Vec::new();
        for _ in 0..8 {
            match peel_some_loop(f, cx, &mut tried) {
                Some(true) => changed = true,
                Some(false) => {}
                None => break,
            }
        }
    }
    let mut tried_first: Vec<Block> = Vec::new();
    for _ in 0..4 {
        match peel_first_iter_loop(f, cx, &mut tried_first, false) {
            Some(true) => changed = true,
            Some(false) => {}
            None => break,
        }
    }
    if changed {
        // The last copy may be half folded. Once it is, the cursor walk that
        // computed the unused `rest` of the last iteration is a dead loop.
        for _ in 0..MAX_ROUNDS {
            let mut ch = crate::run_pass("cfg_simplify", f, cx);
            ch |= crate::run_pass("instcombine", f, cx);
            ch |= crate::run_pass("dce", f, cx);
            if !ch {
                break;
            }
        }
        if crate::run_pass("deadloop", f, cx) {
            crate::run_pass("cfg_simplify", f, cx);
        }
    }
    changed
}

fn rodata(f: &Function, cx: &PassCtx, v: Value) -> bool {
    let (base, _) = decompose(f, v, 0);
    let Base::Sym(Symbol::Data(d)) = base else { return false };
    cx.decls.datas.get(d.index()).is_some_and(|dd| dd.kind == DataKind::ReadOnly && !matches!(dd.linkage, Linkage::Import | Linkage::Weak))
}

fn strip(f: &Function, v: Value) -> Value {
    let mut v = f.resolve(v);
    loop {
        match f.value_inst_data(v) {
            Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) => v = f.resolve(arg),
            Some(&InstData::Binary { op: BinaryOp::Iadd, args: [a, b] }) if iconst_of(f, b).is_some() => v = f.resolve(a),
            _ => return v,
        }
    }
}

/// The loop with header `h`, its blocks, the single entry edge, and the index
/// of a header param that walks read-only data (constant on entry, used as a
/// load address in the loop).
fn analyze(f: &Function, cx: &PassCtx, h: Block) -> Option<(Vec<Block>, Inst, usize, usize)> {
    let ana = crate::util::analyses_loops(f);
    let (cfg, _dt, li) = (&ana.cfg, ana.dt(), ana.li());
    analyze_in(f, cx, h, cfg, li)
}

/// [`analyze`] with the CFG and loops of `f` at hand.
fn analyze_in(f: &Function, cx: &PassCtx, h: Block, cfg: &Cfg, li: &LoopInfo) -> Option<(Vec<Block>, Inst, usize, usize)> {
    let l = li.loops.iter().find(|l| l.header == h)?;
    let size: usize = l.blocks.iter().map(|&b| f.block_insts(b).len()).sum();
    if size > MAX_LOOP {
        return None;
    }
    let mut in_loop = BitSet::new(f.blocks.len());
    for &b in &l.blocks {
        in_loop.insert(b.index());
    }
    let mut entry: Option<(Inst, usize)> = None;
    for &p in cfg.preds(h) {
        if in_loop.contains(p.index()) {
            continue;
        }
        let t = f.terminator(p)?;
        for e in 0..num_edges(f, t) {
            if edge(f, t, e).block == h {
                if entry.is_some() {
                    return None;
                }
                entry = Some((t, e));
            }
        }
    }
    let (t, e) = entry?;
    let args: SmallVec<[Value; 8]> = f.list(edge(f, t, e).args).iter().copied().collect();
    let params: SmallVec<[Value; 8]> = SmallVec::from_slice(f.block_params(h));
    // The walking param first: few loops have one, and the uses outside
    // the loop are a walk over the whole function.
    let pi = args.iter().zip(&params).position(|(&a, &p)| rodata(f, cx, a) && loads_through(f, &l.blocks, &in_loop, h, p))?;
    if !outside_uses(f, &l.blocks, &in_loop).iter().all(|&v| is_const(f, v)) {
        return None;
    }
    let mut blocks = l.blocks.clone();
    // Header first.
    blocks.retain(|&b| b != h);
    blocks.insert(0, h);
    Some((blocks, t, e, pi))
}

/// Whether the loop loads from an address derived from the header param
/// `p`: `p` plus constants, possibly through block params inside the loop
/// (the `Option<&u8>` of the iterator's `next()`: a phi of the pointer and 0).
fn loads_through(f: &Function, blocks: &[Block], in_loop: &BitSet, h: Block, p: Value) -> bool {
    let mut derived: SmallVec<[Value; 8]> = SmallVec::new();
    derived.push(p);
    loop {
        let n = derived.len();
        for &b in blocks {
            let Some(t) = f.terminator(b) else { continue };
            for k in 0..num_edges(f, t) {
                let e = edge(f, t, k);
                if e.block == h || !in_loop.contains(e.block.index()) {
                    continue;
                }
                for (&a, &q) in f.list(e.args).iter().zip(f.block_params(e.block)) {
                    if derived.contains(&strip(f, a)) && !derived.contains(&q) {
                        derived.push(q);
                    }
                }
            }
        }
        if derived.len() == n {
            break;
        }
    }
    blocks.iter().any(|&b| {
        f.block_insts(b).iter().any(|&i| matches!(*f.inst(i), InstData::Load { addr, .. } if derived.contains(&strip(f, addr))))
    })
}

fn is_const(f: &Function, v: Value) -> bool {
    matches!(f.value_inst_data(v), Some(InstData::Iconst { .. } | InstData::SymbolAddr { .. }))
}

/// Values defined in the loop and used outside it.
pub(crate) fn outside_uses(f: &Function, blocks: &[Block], in_loop: &BitSet) -> Vec<Value> {
    let mut def = BitSet::new(f.values.len());
    for &b in blocks {
        for &p in f.block_params(b) {
            def.insert(p.index());
        }
        for &i in f.block_insts(b) {
            for r in f.inst_results(i) {
                def.insert(r.index());
            }
        }
    }
    let mut out = Vec::new();
    for &b in &f.layout {
        if in_loop.contains(b.index()) {
            continue;
        }
        for &i in f.block_insts(b) {
            f.for_each_arg(i, |v| {
                let v = f.resolve(v);
                if def.contains(v.index()) && !out.contains(&v) {
                    out.push(v);
                }
            });
        }
    }
    out
}

fn peel_some_loop(f: &mut Function, cx: &PassCtx, tried: &mut Vec<Block>) -> Option<bool> {
    let ana = crate::util::analyses_loops(f);
    let (cfg, _dt, li) = (&ana.cfg, ana.dt(), ana.li());
    let h = li.loops.iter().rev().map(|l| l.header).find(|&h| !tried.contains(&h) && analyze_in(f, cx, h, cfg, li).is_some())?;
    tried.push(h);
    let backup = f.clone();
    // Constants of the loop used after it move to the entry block, so they
    // dominate those uses whichever copy runs.
    {
        let (blocks, ..) = analyze_in(f, cx, h, cfg, li)?;
        let mut in_loop = BitSet::new(f.blocks.len());
        for &b in &blocks {
            in_loop.insert(b.index());
        }
        let outs = outside_uses(f, &blocks, &in_loop);
        let entry = f.entry_block()?;
        for v in outs {
            let Some(i) = f.value_inst(v) else { continue };
            for &b in &blocks {
                f.blocks[b.index()].insts.retain(|&x| x != i);
            }
            f.blocks[entry.index()].insts.insert(0, i);
        }
    }
    for _ in 0..MAX_PEELS {
        let Some((blocks, t, e, _)) = analyze(f, cx, h) else { break };
        let bmap = clone_blocks(f, &blocks);
        let hc = bmap[&h];
        // The copy's back edges continue into the original loop.
        for &b in &blocks {
            let c = bmap[&b];
            let Some(ct) = f.terminator(c) else { continue };
            for k in 0..num_edges(f, ct) {
                if edge(f, ct, k).block == hc {
                    edge_mut(f, ct, k).block = h;
                }
            }
        }
        // Enter the copy instead of the loop.
        edge_mut(f, t, e).block = hc;
        // Fold the copy. One round resolves one level of block params (a
        // folded branch makes its target's params constants for the next
        // round), so repeat until the loop is gone, its new entry is
        // constant again, or nothing changes.
        for _ in 0..MAX_ROUNDS {
            let mut ch = crate::run_pass("cfg_simplify", f, cx);
            ch |= crate::run_pass("instcombine", f, cx);
            crate::run_pass("dce", f, cx);
            ch |= crate::run_pass("cfg_simplify", f, cx);
            let ana = crate::util::analyses_dom(f);
            let (cfg, dt) = (&ana.cfg, ana.dt());
            if !dt.is_reachable(h) {
                return Some(true);
            }
            if !ch || analyze_in(f, cx, h, cfg, &LoopInfo::compute(f, cfg, dt)).is_some() {
                break;
            }
        }
    }
    *f = backup;
    Some(false)
}

/// SROA can leave distinct definitions of the same integer on incoming
/// edges (e.g. the length of both paths through a chunks_exact iterator).
/// CFG simplification recognizes identical SSA values only. Materialize
/// the common constant at the join, where it dominates all uses.
/// Wave29.join_eq requires *every* incoming edge, including back edges.
fn fold_equal_args(f: &mut Function, blocks: &[Block]) -> bool {
    let incoming = incoming_edges(f);
    let mut changed = false;
    for &b in blocks {
        let inc = &incoming[b.index()];
        if inc.len() < 2 || f.block_params(b).is_empty() || f.entry_block() == Some(b) {
            continue;
        }
        let mut keep = SmallVec::<[bool; 8]>::from_elem(true, f.block_params(b).len());
        for (j, retain) in keep.iter_mut().enumerate() {
            let arg = |&(t, e): &(Inst, u32)| f.resolve(f.list(edge(f, t, e as usize).args)[j]);
            let v = arg(&inc[0]);
            let Some(k) = iconst_of(f, v) else { continue };
            if !inc.iter().all(|e| iconst_of(f, arg(e)) == Some(k)) {
                continue;
            }
            let inst = f.make_inst(*f.value_inst_data(v).unwrap(), &[k.0]);
            f.blocks[b.index()].insts.insert(0, inst);
            f.replace_uses(f.block_params(b)[j], f.first_result(inst));
            *retain = false;
            changed = true;
        }
        remove_block_params(f, b, &keep, inc);
    }
    changed
}

/// After inlining, peel at most one first-iteration dispatch. Only the
/// header is duplicated: its successors get their live-ins as arguments,
/// and both copies share the large part of the iteration after dispatch.
pub fn late(f: &mut Function, cx: &PassCtx) -> bool {
    if f.opt_size != OptSize::None || !may_have_loops(f) {
        return false;
    }
    peel_first_iter_loop(f, cx, &mut Vec::new(), true).unwrap_or(false)
}

/// Checks if loop `h` has a header parameter with a constant initial value
/// (`c_init`) on its single entry edge, a different steady-state constant
/// (`c_back`) on back edges (every back edge passes `c_back` or the param
/// itself, with at least one passing `c_back`), and a branch/select/compare
/// inside the loop testing that parameter (`.skip(1)`, `if first { first = false; .. }`).
fn analyze_first_iter(
    f: &Function,
    h: Block,
    cfg: &Cfg,
    li: &LoopInfo,
    late: bool,
) -> Option<(Vec<Block>, Inst, usize)> {
    let l = li.loops.iter().find(|l| l.header == h)?;
    if f.blocks[h.index()].cold {
        return None;
    }
    if late {
        if f.block_insts(h).len() > MAX_LATE_PEEL
            || !matches!(f.inst(f.terminator(h)?), InstData::Brif { .. } | InstData::Switch { .. })
            || l.blocks.iter().any(|&b| {
                f.block_insts(b).iter().any(|&i| matches!(f.inst(i), InstData::LandingPad | InstData::Invoke { .. }))
            })
        {
            return None;
        }
        // The shared tail may need a parameter for each header live-out.
        let live = f.block_params(h).len() + f.block_insts(h).iter().map(|&i| f.num_results(i)).sum::<usize>();
        if f.successors(h).iter().any(|&b| f.block_params(b).len() + live > u16::MAX as usize + 1) {
            return None;
        }
    } else if l.blocks.iter().map(|&b| f.block_insts(b).len()).sum::<usize>() > MAX_FIRST_ITER_LOOP {
        return None;
    }
    let mut in_loop = BitSet::new(f.blocks.len());
    for &b in &l.blocks {
        in_loop.insert(b.index());
    }
    // Innermost loops only.
    if li.loops.iter().any(|o| o.header != h && in_loop.contains(o.header.index())) {
        return None;
    }
    // Single entering edge.
    let mut entry: Option<(Inst, usize)> = None;
    for &p in cfg.preds(h) {
        if in_loop.contains(p.index()) {
            continue;
        }
        let t = f.terminator(p)?;
        for e in 0..num_edges(f, t) {
            if edge(f, t, e).block == h {
                if entry.is_some() {
                    return None;
                }
                entry = Some((t, e));
            }
        }
    }
    let (t, e) = entry?;
    let params: SmallVec<[Value; 8]> = SmallVec::from_slice(f.block_params(h));
    let entry_args: SmallVec<[Value; 8]> = f.list(edge(f, t, e).args).iter().copied().collect();
    // Collect back-edge argument lists to `h`.
    let mut back_args: SmallVec<[ValueList; 4]> = SmallVec::new();
    for &b in &l.blocks {
        let Some(bt) = f.terminator(b) else { continue };
        for ke in 0..num_edges(f, bt) {
            let bc = edge(f, bt, ke);
            if bc.block == h {
                back_args.push(bc.args);
            }
        }
    }
    if back_args.is_empty() {
        return None;
    }
    let tested_in_loop = |p: Value| -> bool {
        if late {
            return f.terminator(h).is_some_and(|t| matches!(*f.inst(t),
                InstData::Brif { cond, .. } | InstData::Switch { arg: cond, .. } if f.resolve(cond) == p));
        }
        for &b in &l.blocks {
            for &i in f.block_insts(b) {
                match *f.inst(i) {
                    InstData::Brif { cond, .. } | InstData::Select { cond, .. } if f.resolve(cond) == p => return true,
                    InstData::Icmp { args: [a, b_arg], .. } if f.resolve(a) == p || f.resolve(b_arg) == p => return true,
                    _ => {}
                }
            }
        }
        false
    };
    let mut found = false;
    for (pi, (&p, &ea)) in params.iter().zip(&entry_args).enumerate() {
        let Some((ty, c_init)) = iconst_of(f, f.resolve(ea)) else { continue };
        if !ty.is_int() {
            continue;
        }
        let mut c_back: Option<u128> = None;
        let mut ok = true;
        for &ba_list in &back_args {
            let ba = f.resolve(f.list(ba_list)[pi]);
            if !late && ba == p {
                continue;
            }
            if let Some((_, k)) = iconst_of(f, ba) {
                if k == c_init || c_back.is_some_and(|prev| prev != k) {
                    ok = false;
                    break;
                }
                c_back = Some(k);
            } else {
                ok = false;
                break;
            }
        }
        if ok && c_back.is_some() && tested_in_loop(p) {
            found = true;
            break;
        }
    }
    if !found {
        return None;
    }
    let mut blocks = l.blocks.clone();
    blocks.retain(|&b| b != h);
    blocks.insert(0, h);
    Some((blocks, t, e))
}

fn count_loop_branches(f: &Function, blocks: &[Block]) -> usize {
    let mut n = 0;
    for &b in blocks {
        for &i in f.block_insts(b) {
            if matches!(*f.inst(i), InstData::Brif { .. } | InstData::Select { .. } | InstData::Switch { .. }) {
                n += 1;
            }
        }
    }
    n
}

fn peel_first_iter_loop(f: &mut Function, cx: &PassCtx, tried: &mut Vec<Block>, late: bool) -> Option<bool> {
    let ana = crate::util::analyses_loops(f);
    let (cfg, dt, li) = (&ana.cfg, ana.dt(), ana.li());
    let (h, blocks, t, e) = li.loops.iter().rev().find_map(|l| {
        if tried.contains(&l.header) {
            return None;
        }
        let (blocks, t, e) = analyze_first_iter(f, l.header, cfg, li, late)?;
        Some((l.header, blocks, t, e))
    })?;
    tried.push(h);
    let backup = f.clone();
    let branches_before = count_loop_branches(f, &blocks);
    let params_before = f.block_params(h).len();
    // Wave29.peel_eq: a zero-trip exit is still taken in the copy. A
    // continuation executes the same tail and returns to the old header.
    let region = if late { &blocks[..1] } else { &blocks[..] };
    let mut in_loop = BitSet::new(f.blocks.len());
    for &b in region {
        in_loop.insert(b.index());
    }
    if !crate::unroll::carry_loop_exit_values(f, cfg, dt, region, &in_loop) {
        *f = backup;
        return Some(false);
    }
    let bmap = clone_blocks(f, region);
    let hc = bmap[&h];
    // The peeled copy's back edges enter the steady-state loop `h`.
    for &b in region {
        let c = bmap[&b];
        let Some(ct) = f.terminator(c) else { continue };
        for k in 0..num_edges(f, ct) {
            if edge(f, ct, k).block == hc {
                edge_mut(f, ct, k).block = h;
            }
        }
    }
    // Route the single loop entry edge through the peeled copy `hc`.
    edge_mut(f, t, e).block = hc;
    pipe_fast_mark_cfg_dirty();
    if late && fold_equal_args(f, &blocks) {
        resolve_aliases(f);
    }
    for _ in 0..3 {
        let mut ch = crate::run_pass("cfg_simplify", f, cx);
        ch |= crate::run_pass("instcombine", f, cx);
        crate::run_pass("dce", f, cx);
        ch |= crate::run_pass("cfg_simplify", f, cx);
        if !ch {
            break;
        }
    }
    if late {
        // Specialization alone drops the tag parameter. Charge the copy
        // and every surviving successor, even if cleanup merged away h.
        // Require fewer conditional dispatches with no net IR growth.
        let cost = |g: &Function| {
            let mut size = 0;
            let mut branches = 0;
            for &b in &g.layout {
                size += g.block_insts(b).len();
                if g.terminator(b).is_some_and(|t| matches!(g.inst(t), InstData::Brif { .. } | InstData::Switch { .. })) {
                    branches += 1;
                }
            }
            (size, branches)
        };
        let (old_size, old_branches) = cost(&backup);
        let (size, branches) = cost(f);
        if size <= old_size && branches < old_branches {
            return Some(true);
        }
        *f = backup;
        pipe_fast_mark_cfg_dirty();
        return Some(false);
    }
    let ana2 = crate::util::analyses_dom(f);
    let (cfg2, dt2) = (&ana2.cfg, ana2.dt());
    if !dt2.is_reachable(h) {
        return Some(true);
    }
    let li2 = LoopInfo::compute(f, cfg2, dt2);
    let improved = match li2.loops.iter().find(|l| l.header == h) {
        None => true,
        Some(l2) => {
            count_loop_branches(f, &l2.blocks) < branches_before
                || f.block_params(h).len() < params_before
        }
    };
    if improved {
        Some(true)
    } else {
        *f = backup;
        pipe_fast_mark_cfg_dirty();
        Some(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Val, check_refines, run_outcome};

    #[test]
    fn late_peel_shares_tail_and_folds_only_unanimous_inputs() {
        let src = r#"
func @f(i64, i64) -> i64 export {
block0(n: i64, seed: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  jump block1(z, z, seed)
block1(i: i64, tag: i64, value: i64):
  done = icmp eq i, n
  switch tag, block7 [0: block2, 1: block3]
block2:
  first = iadd value, one
  a = iconst.i64 4
  brif done, block6(value), block4(i, first, a)
block3:
  next = bxor value, seed
  b = iconst.i64 4
  brif done, block6(value), block4(i, next, b)
block4(j: i64, x: i64, step: i64):
  flag = iconst.i64 1
  y = iadd x, step
  j2 = iadd j, one
  jump block1(j2, flag, y)
block6(out: i64):
  return out
block7: cold
  trap 1
}
"#;
        // An expensive header still loses its tag, but copying the live
        // arithmetic costs more than the eliminated dispatch saves.
        let mut work = String::new();
        let mut last = "value".to_string();
        for i in 0..10 {
            work.push_str(&format!("  m{i} = imul {last}, seed\n  x{i} = bxor m{i}, n\n"));
            last = format!("x{i}");
        }
        let expensive = src.replace("  done =", &(work + "  done ="))
            .replace("iadd value, one", "iadd x9, one").replace("bxor value, seed", "bxor x9, seed");
        for (source, expected) in [
            (src.to_owned(), true),
            (expensive, false),
            (src.replace("b = iconst.i64 4", "b = iconst.i64 5"), true),
            (src.replace("j2, flag, y", "j2, j2, y"), false),
            (src.replace("jump block1(j2, flag, y)", "brif seed, block1(j2, flag, y), block1(j2, z, y)"), false),
        ] {
            let orig = forge_ir::parse::parse_module(&source).unwrap();
            forge_ir::verify::verify_module(&orig).unwrap();
            let mut m = orig.clone();
            let id = m.decls.func_by_name("f").unwrap();
            let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
            assert_eq!(late(m.bodies[id.index()].as_mut().unwrap(), &cx), expected);
            forge_ir::verify::verify_module(&m).unwrap();
            let f = m.body(id).unwrap();
            if expected {
                assert!(!f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Switch { .. })), "{f}");
            }
            for n in [0, 1, 2, 3, 7, 13, 31] {
                for seed in [0, 1, -1, 11, i64::MIN, i64::MAX] {
                    let args = [Val::i64(n), Val::i64(seed)];
                    check_refines(&run_outcome(&orig, id, &args, 5000), &run_outcome(&m, id, &args, 5000)).unwrap();
                }
            }
        }
    }

    #[test]
    fn peels_first_iteration_skip_guard_out_of_hot_loop() {
        // `.skip(1)` / `if first { first = false; ... }` pattern:
        // `skip` starts at 1, first iteration takes skip arm and sets `skip = 0`;
        // steady-state loop has zero `skip` branch!
        let src = r#"
func @f(i64) -> i64 export {
block0(n: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  jump block1(z, one, z)
block1(i: i64, skip: i64, acc: i64):
  done = icmp uge i, n
  brif done, block5, block2
block2:
  ni = iadd i, one
  brif skip, block3, block4
block3:
  jump block1(ni, z, acc)
block4:
  nacc = iadd acc, i
  jump block1(ni, skip, nacc)
block5:
  return acc
}
"#;
        let orig = forge_ir::parse::parse_module(src).unwrap();
        forge_ir::verify::verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        assert!(run(m.bodies[id.index()].as_mut().unwrap(), &cx));
        forge_ir::verify::verify_module(&m).unwrap();
        let f_opt = m.body(id).unwrap();
        let ana = crate::util::analyses_loops(f_opt);
        assert_eq!(ana.li().loops.len(), 1);
        let l = &ana.li().loops[0];
        let loop_brifs = count_loop_branches(f_opt, &l.blocks);
        assert_eq!(loop_brifs, 1, "hot loop should only keep exit brif:\n{}", forge_ir::print::function_to_string(f_opt, Some(&m.decls)));
        for n in [0u64, 1, 2, 3, 5, 10] {
            let args = [Val::u64(n)];
            check_refines(&run_outcome(&orig, id, &args, 500), &run_outcome(&m, id, &args, 500)).unwrap();
        }

        // Negative: toggling flag (`1 - flag`) on back-edge is NOT constant steady-state -> must NOT peel!
        let neg = r#"
func @f(i64) -> i64 export {
block0(n: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  jump block1(z, one, z)
block1(i: i64, flag: i64, acc: i64):
  done = icmp uge i, n
  brif done, block5, block2
block2:
  ni = iadd i, one
  nflag = isub one, flag
  brif flag, block3, block4
block3:
  jump block1(ni, nflag, acc)
block4:
  nacc = iadd acc, i
  jump block1(ni, nflag, nacc)
block5:
  return acc
}
"#;
        let mut m2 = forge_ir::parse::parse_module(neg).unwrap();
        let id2 = m2.decls.func_by_name("f").unwrap();
        let cx2 = PassCtx { decls: &m2.decls, level: crate::OptLevel::O2, attrs: None };
        assert!(!run(m2.bodies[id2.index()].as_mut().unwrap(), &cx2));
    }
}
