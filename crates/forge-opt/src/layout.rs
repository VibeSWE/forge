//! Block layout.
//!
//! Keep a loop-aware reverse post-order for lowering and register allocation.
//! The separate emission order chains clearly hotter edges inside each loop,
//! rotates small loop tests behind their latches, and groups loop bodies.
//! Then repair missed fallthroughs by rotating nearby ranges. A repair must
//! reduce the static branch count without increasing estimated taken branches
//! or disturbing the hot/cold split and loop structure.

use std::ops::Range;

use forge_ir::analysis::{Cfg, DomTree, LoopInfo};
use forge_ir::*;
use smallvec::SmallVec;

use crate::PassCtx;

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    let sunk = crate::sink::sink_probe_bounds(f, cx);
    let placed = layout(f, Some(cx.decls));
    let cloned = crate::sink::clone_cold_cmp_constants(f, cx);
    sunk || placed || cloned
}

pub fn layout(f: &mut Function, decls: Option<&ModuleDecls>) -> bool {
    place_blocks(f, decls, true, latch_weight())
}

/// Set the order for lowering and register allocation.
pub fn layout_rpo(f: &mut Function, decls: Option<&ModuleDecls>) -> bool {
    place_blocks(f, decls, false, false)
}

fn place_blocks(f: &mut Function, decls: Option<&ModuleDecls>, place_for_emission: bool, latch_weight: bool) -> bool {
    let Some(entry) = f.entry_block() else {
        return false;
    };
    let has_pgo = crate::pgo::has_hot_pgo(f);
    if has_pgo {
        crate::pgo::repair_block_counts(f);
    }
    // The lowering and emission orders use the same CFG and loop analysis.
    // Compute both before changing the layout, which invalidates the cache.
    let ana = crate::util::analyses_loops(f);
    let (cfg, dt, li) = (&ana.cfg, ana.dt(), ana.li());
    let subtrees = loop_subtrees(li);
    let stays = |b: Block, s: Block| match li.block_loop[b.index()] {
        None => true,
        Some(l) => li.block_loop[s.index()].is_some_and(|s| subtrees[l as usize].contains(&subtrees[s as usize].start)),
    };
    let mut base = postorder(entry, f.blocks.len(), cfg, &stays);
    let cold = compute_cold_with_cfg(f, decls, cfg, &base);
    base.reverse();
    // Entry remains first, even when the whole function is cold.
    let mut order = Vec::with_capacity(base.len());
    order.push(entry);
    order.extend(base[1..].iter().copied().filter(|b| !cold.contains(b.index())));
    order.extend(base[1..].iter().copied().filter(|b| cold.contains(b.index())));

    let mut changed = order != f.layout;
    if place_for_emission {
        let emit = if order.len() <= 2 {
            Vec::new()
        } else if has_pgo {
            ext_tsp_emission_order(f, &order, cfg, dt, li, &cold, latch_weight)
        } else {
            let mut emit = emission_order(f, &order, cfg, dt, li, &cold, &stays, latch_weight);
            move_aside(f, cfg, &cold, &mut emit);
            emit
        };
        changed |= emit != f.emit_order;
        f.emit_order = emit;
    }
    for b in cold.iter().filter(|&b| b != entry.index()) {
        changed |= !f.blocks[b].cold;
        f.blocks[b].cold = true;
    }
    f.layout = order;
    changed
}

/// Moves the [`BlockData::aside`] blocks after the other warm ones, which then
/// fall through as if the extra loop were not there. Not when all paths go
/// through them (the test that chose between the versions was folded).
fn move_aside(f: &Function, cfg: &Cfg, cold: &BitSet, order: &mut [Block]) {
    let entry = order[0];
    let aside = |b: Block| f.blocks[b.index()].aside && b != entry && !cold.contains(b.index());
    if !order.iter().any(|&b| aside(b)) {
        return;
    }
    let chosen = |b: Block| cfg.preds(b).iter().all(|&p| aside(p) || cfg.succs(p).iter().any(|&s| !aside(s)));
    if order.iter().all(|&b| !aside(b) || chosen(b)) {
        order.sort_by_key(|&b| (b != entry && cold.contains(b.index()), aside(b)));
    }
}

pub fn compute_cold(f: &Function, decls: Option<&ModuleDecls>, post: &[Block]) -> BitSet {
    compute_cold_with_cfg(f, decls, &crate::util::analyses(f).cfg, post)
}

fn compute_cold_with_cfg(f: &Function, decls: Option<&ModuleDecls>, cfg: &Cfg, post: &[Block]) -> BitSet {
    let mut cold = BitSet::new(f.blocks.len());
    let has_pgo = crate::pgo::has_hot_pgo(f);
    let entry = f.entry_block();
    for &b in post {
        let insts = f.block_insts(b);
        let is_trap_or_pad = matches!(insts.last().map(|&i| f.inst(i)), Some(InstData::Trap { .. }))
            || insts.iter().any(|&i| matches!(f.inst(i), InstData::LandingPad));
        let pgo_zero = has_pgo
            && Some(b) != entry
            && f.pgo_block_counts.get(b.index()).copied().unwrap_or(0) == 0;
        let is_cold = if has_pgo {
            pgo_zero || is_trap_or_pad
        } else {
            f.blocks[b.index()].cold
                || is_trap_or_pad
                || insts.iter().any(|&i| match f.inst(i) {
                    InstData::Call { callee, .. } => {
                        decls.is_some_and(|d| d.funcs.get(callee.index()).is_some_and(|d| d.cold || d.noreturn))
                    }
                    _ => false,
                })
        };
        if is_cold {
            cold.insert(b.index());
        }
    }
    // A block with successors becomes cold when its last hot successor
    // disappears. Visit each cold edge once, even around back edges.
    if !cold.is_empty() {
        let mut remaining = vec![0; f.blocks.len()];
        for &b in post {
            remaining[b.index()] = cfg.succs(b).len();
        }
        let mut work: Vec<_> = cold.iter().map(Block::new).collect();
        while let Some(b) = work.pop() {
            for &p in cfg.preds(b) {
                let count = &mut remaining[p.index()];
                if *count == 0 || cold.contains(p.index()) {
                    continue;
                }
                *count -= 1;
                if *count == 0 {
                    cold.insert(p.index());
                    work.push(p);
                }
            }
        }
    }
    cold
}

/// Number the loop forest in preorder for constant-time loop containment.
fn loop_subtrees(li: &LoopInfo) -> Vec<Range<usize>> {
    if li.loops.is_empty() {
        return Vec::new();
    }
    let root = li.loops.len();
    let mut children = vec![SmallVec::<[usize; 2]>::new(); root + 1];
    for (l, lp) in li.loops.iter().enumerate() {
        children[lp.parent.map_or(root, |p| p as usize)].push(l);
    }
    let mut subtrees = vec![0..0; root + 1];
    let mut stack = vec![root];
    let mut position = 0;
    while let Some(&l) = stack.last() {
        if let Some(child) = children[l].pop() {
            subtrees[child].start = position;
            position += 1;
            stack.push(child);
        } else {
            subtrees[l].end = position;
            stack.pop();
        }
    }
    subtrees
}

/// Visit the then-edge last, or the edge staying inside the loop if only one does.
fn postorder(entry: Block, n: usize, cfg: &Cfg, stays: &impl Fn(Block, Block) -> bool) -> Vec<Block> {
    let mut post = Vec::new();
    let mut seen = BitSet::new(n);
    let mut stack = vec![(entry, cfg.succs(entry).len())];
    seen.insert(entry.index());
    while let Some((b, remaining)) = stack.last_mut() {
        if *remaining == 0 {
            post.push(*b);
            stack.pop();
            continue;
        }
        *remaining -= 1;
        let succs = cfg.succs(*b);
        let k =
            if succs.len() == 2 && !stays(*b, succs[0]) && stays(*b, succs[1]) { 1 - *remaining } else { *remaining };
        let s = succs[k];
        if seen.insert(s.index()) {
            stack.push((s, cfg.succs(s).len()));
        }
    }
    post
}

type Fallthroughs = [(Block, f64); 2];

/// The blocks the last branch of a lowered switch goes to: either can be
/// next. None after a jump table.
fn switch_fallthrough(f: &Function, sw: &SwitchData) -> (Block, Block) {
    let same = |a: BlockCall, b: BlockCall| a.block == b.block && f.list(a.args) == f.list(b.args);
    let mut cases: SmallVec<[(u64, BlockCall); 16]> = sw.cases.iter().copied().collect();
    // (Stable: the first of two equal keys wins.)
    cases.sort_by_key(|c| c.0);
    cases.dedup_by_key(|c| c.0);
    cases.retain(|c| !same(c.1, sw.default));
    let (Some(&(lo, first)), Some(&(hi, last))) = (cases.first(), cases.last()) else {
        return (sw.default.block, Block::INVALID);
    };
    let n = cases.len() as u64;
    let span = hi - lo;
    // Runs of adjacent keys with one target are one range test.
    let ranges = 1 + cases.windows(2).filter(|w| w[0].0 + 1 != w[1].0 || !same(w[0].1, w[1].1)).count();
    if n >= 3 && ranges > 1 && span < 64 {
        // One bit test selects between two targets. Holes reach the
        // default, so a second target must leave none.
        let second = cases.iter().map(|c| c.1).find(|&d| !same(d, first));
        match second {
            None => return (first.block, sw.default.block),
            Some(second) if ranges > 2 && span + 1 == n && cases.iter().all(|c| same(c.1, first) || same(c.1, second)) => {
                return (first.block, second.block);
            }
            Some(_) => {}
        }
    }
    if ranges >= 4 && span < 3 * n && span < 1 << 16 {
        (Block::INVALID, Block::INVALID)
    } else {
        // A tree of compares in ascending key order.
        (last.block, sw.default.block)
    }
}

#[allow(clippy::too_many_arguments)]
fn emission_order(
    f: &Function,
    base: &[Block],
    cfg: &Cfg,
    dt: &DomTree,
    li: &LoopInfo,
    cold: &BitSet,
    stays: &impl Fn(Block, Block) -> bool,
    latch_weight: bool,
) -> Vec<Block> {
    let n = f.blocks.len();
    let entry = base[0];
    let mut rank = vec![0; n];
    for (k, &b) in dt.rpo.iter().enumerate() {
        rank[b.index()] = k;
    }
    let mut headers = BitSet::new(n);
    for lp in &li.loops {
        headers.insert(lp.header.index());
    }
    // Call-free direct latches of a natural loop: when a loop block splits
    // between a call-free latch back to its header and a side branch that
    // dominates a call (e.g. a rare match/escape handler that calls out), keep
    // the fast latch as the fallthrough so the hot scan pays one taken branch
    // per iteration, not two.
    let mut fast_latch = BitSet::new(n);
    let mut has_call_blk = BitSet::new(n);
    for (li_idx, lp) in li.loops.iter().enumerate() {
        let h = lp.header;
        for &b in &lp.blocks {
            if !cold.contains(b.index())
                && f.block_insts(b).iter().any(|&i| {
                    matches!(*f.inst(i), InstData::Call { .. } | InstData::CallIndirect { .. } | InstData::Invoke { .. })
                })
            {
                has_call_blk.insert(b.index());
            }
        }
        for &p in cfg.preds(h) {
            if li.block_loop[p.index()] == Some(li_idx as u32)
                && !cold.contains(p.index())
                && !has_call_blk.contains(p.index())
            {
                fast_latch.insert(p.index());
            }
        }
    }
    let mut freq = vec![0.0f64; n];
    freq[entry.index()] = 1.0;
    let mut fallthroughs = vec![[(Block::INVALID, 0.0); 2]; n];
    let mut best_in = if li.loops.is_empty() { Vec::new() } else { vec![(0.0f64, 0.0f64); n] };
    let mut loop_edges = Vec::new();
    for &b in &dt.rpo {
        // Spread each block's frequency over its successors once. Ignore
        // back edges and model an average of 16 trips per loop entry.
        let succs = cfg.succs(b);
        let inside = succs.iter().any(|&s| stays(b, s));
        let is_cold = cold.contains(b.index());
        let b_loop = li.block_loop[b.index()];
        let prefer_fast_latch = if let Some(bl) = b_loop
            && !has_call_blk.is_empty()
            && !has_call_blk.contains(b.index())
            && succs.len() == 2
            && succs.iter().all(|&s| li.block_loop[s.index()] == b_loop && !cold.contains(s.index()))
            && (fast_latch.contains(succs[0].index()) ^ fast_latch.contains(succs[1].index()))
        {
            let (fast, side) = if fast_latch.contains(succs[0].index()) {
                (succs[0], succs[1])
            } else {
                (succs[1], succs[0])
            };
            // `side` must be a forward side arm, not a back-edge to the loop
            // header (which trivially dominates every call in the loop).
            side != li.loops[bl as usize].header
                && cfg.preds(fast).len() == 1
                && li.loops[bl as usize].blocks.iter().any(|&x| has_call_blk.contains(x.index()) && dt.dominates(side, x))
        } else {
            false
        };
        let term = f.terminator(b).map(|t| *f.inst(t));
        let probability = |s: Block| {
            if (!is_cold && cold.contains(s.index()))
                || matches!(term, Some(InstData::Invoke { unwind, .. }) if unwind.block == s)
            {
                1e-4
            } else if inside && !stays(b, s) {
                1.0 / 15.0
            } else if prefer_fast_latch && !fast_latch.contains(s.index()) {
                0.25
            } else {
                1.0
            }
        };
        let total: f64 = succs.iter().map(|&s| probability(s)).sum();
        let incoming = freq[b.index()] * if headers.contains(b.index()) { 16.0 } else { 1.0 };
        let (first, second) = match term {
            Some(InstData::Jump { dest } | InstData::Invoke { normal: dest, .. }) => (dest.block, Block::INVALID),
            Some(InstData::Brif { then_dest, else_dest, .. }) => (then_dest.block, else_dest.block),
            Some(InstData::Switch { table, .. }) => switch_fallthrough(f, &f.switches[table.index()]),
            _ => (Block::INVALID, Block::INVALID),
        };
        for (k, &s) in succs.iter().enumerate() {
            let weight = incoming * (probability(s) / total);
            if rank[s.index()] > rank[b.index()] {
                freq[s.index()] += weight;
            }

            // A conditional back edge that carries values gets an edge
            // block of moves. With the latch right before the header, the
            // moves fall into it; elsewhere they cost a branch to them and
            // one back: a repair keeping that fallthrough saves twice.
            let ft = if latch_weight && headers.contains(s.index()) && carries(f, term, s) && dt.dominates(s, b) {
                2.0 * weight
            } else {
                weight
            };
            if s == first {
                fallthroughs[b.index()][0] = (s, ft);
            } else if s == second {
                fallthroughs[b.index()][1] = (s, ft);
            }

            let Some(l) = li.block_loop[s.index()] else {
                continue;
            };
            // Nothing falls through a jump table: its edges neither form a
            // chain nor outrank an edge that could.
            if s == entry || s == b || (s != first && s != second) {
                continue;
            }
            let (first, second) = &mut best_in[s.index()];
            if weight > *first {
                *second = *first;
                *first = weight;
            } else if weight > *second {
                *second = weight;
            }
            if li.block_loop[b.index()] == Some(l) && is_cold == cold.contains(s.index()) {
                loop_edges.push((weight, rank[b.index()], k, b, s));
            }
        }
    }

    let (mut order, rotated) = if li.loops.is_empty() {
        (base.to_vec(), BitSet::new(n))
    } else {
        // Keep the established loop heuristic. Only edges eligible for
        // chaining enter the sort, while all incoming edges compete.
        loop_edges.retain(|&(w, _, _, _, s)| {
            let (first, second) = best_in[s.index()];
            w >= 2.0 * if w >= first { second } else { first }
        });
        loop_edges.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        let mut chains = Chains::new(n);
        for &(_, _, _, a, b) in &loop_edges {
            chains.join(a, b);
        }
        chains.emit(f, base, li, cold)
    };
    repair_fallthroughs(base, &mut order, li, cold, &rotated, &fallthroughs);
    order
}

// ------------------------------------------------------------------ Ext-TSP PGO Block Layout

const EXT_TSP_FWD_DIST: f64 = 1024.0;
const EXT_TSP_BWD_DIST: f64 = 640.0;
const EXT_TSP_FWD_WEIGHT: f64 = 0.1;
const EXT_TSP_BWD_WEIGHT: f64 = 0.1;
const EXT_TSP_MAX_SPLIT_LEN: usize = 64;
const EXT_TSP_MAX_SPLIT_BLOCKS: usize = 512;

#[derive(Clone, Copy)]
struct ExtEdge {
    src: u32,
    dst: u32,
    weight: f64,
    ft_mult: f64, // 0.0 if not fallthrough-capable, 1.0 normal, 1.25 carrying latch
}

#[inline]
fn ext_edge_score(e: ExtEdge, src_end: u32, dst_start: u32) -> f64 {
    if src_end == dst_start && e.ft_mult > 0.0 {
        e.weight * e.ft_mult
    } else if dst_start >= src_end {
        let d = (dst_start - src_end) as f64;
        if d < EXT_TSP_FWD_DIST {
            EXT_TSP_FWD_WEIGHT * e.weight * (1.0 - d / EXT_TSP_FWD_DIST)
        } else {
            0.0
        }
    } else {
        let d = (src_end - dst_start) as f64;
        if d < EXT_TSP_BWD_DIST {
            EXT_TSP_BWD_WEIGHT * e.weight * (1.0 - d / EXT_TSP_BWD_DIST)
        } else {
            0.0
        }
    }
}

/// Newell & Pupyrev Ext-TSP basic-block layout over hot blocks using `pgo_block_counts`.
/// Keeps entry block first, maximizes hot fallthroughs & short jumps via chain merging
/// (with chain splitting for medium chains), sorts final hot chains by execution density,
/// and places all zero-count cold blocks strictly at the tail.
#[allow(clippy::too_many_arguments)]
fn ext_tsp_emission_order(
    f: &Function,
    base: &[Block],
    cfg: &Cfg,
    dt: &DomTree,
    li: &LoopInfo,
    cold: &BitSet,
    latch_weight: bool,
) -> Vec<Block> {
    let split = 1 + base[1..].partition_point(|b| !cold.contains(b.index()));
    let (hot, cold_tail) = base.split_at(split);
    let nh = hot.len();
    if nh <= 2 {
        return base.to_vec();
    }

    let mut local_of = vec![u32::MAX; f.blocks.len()];
    let mut block_size = Vec::with_capacity(nh);
    let mut block_cnt = Vec::with_capacity(nh);
    for (idx, &b) in hot.iter().enumerate() {
        local_of[b.index()] = idx as u32;
        block_size.push((f.block_insts(b).len().max(1) as u32).saturating_mul(4));
        block_cnt.push(f.pgo_block_counts.get(b.index()).copied().unwrap_or(0) as f64);
    }

    let mut headers = BitSet::new(f.blocks.len());
    for lp in &li.loops {
        headers.insert(lp.header.index());
    }

    // Derive directed hot edge weights from `pgo_block_counts` + CFG.
    let mut edges: Vec<ExtEdge> = Vec::with_capacity(nh * 2);
    let mut out_edges: Vec<SmallVec<[u32; 4]>> = vec![SmallVec::new(); nh];
    let mut in_edges: Vec<SmallVec<[u32; 4]>> = vec![SmallVec::new(); nh];

    for (u, &b) in hot.iter().enumerate() {
        let cb = block_cnt[u];
        if cb <= 0.0 {
            continue;
        }
        let succs = cfg.succs(b);
        if succs.is_empty() {
            continue;
        }
        let term = f.terminator(b).map(|t| *f.inst(t));
        let (first, second) = match term {
            Some(InstData::Jump { dest } | InstData::Invoke { normal: dest, .. }) => (dest.block, Block::INVALID),
            Some(InstData::Brif { then_dest, else_dest, .. }) => (then_dest.block, else_dest.block),
            Some(InstData::Switch { table, .. }) => switch_fallthrough(f, &f.switches[table.index()]),
            _ => (Block::INVALID, Block::INVALID),
        };

        // First assign exact weights to single-predecessor successors, then
        // split remaining flow proportionally across multi-predecessor successors.
        let mut edge_w: SmallVec<[(Block, f64); 8]> = SmallVec::new();
        if succs.len() == 1 {
            let s = succs[0];
            if local_of[s.index()] != u32::MAX {
                let cs = block_cnt[local_of[s.index()] as usize];
                edge_w.push((s, cb.min(cs)));
            }
        } else {
            let mut rem = cb;
            let mut multi: SmallVec<[(Block, f64); 8]> = SmallVec::new();
            let mut multi_sum = 0.0f64;
            for &s in succs {
                let v = local_of[s.index()];
                if v == u32::MAX {
                    continue;
                }
                let cs = block_cnt[v as usize];
                if cs <= 0.0 {
                    continue;
                }
                if cfg.preds(s).len() == 1 {
                    let w = cb.min(cs);
                    edge_w.push((s, w));
                    rem = (rem - w).max(0.0);
                } else {
                    multi.push((s, cs));
                    multi_sum += cs;
                }
            }
            if !multi.is_empty() && rem > 0.0 && multi_sum > 0.0 {
                for (s, cs) in multi {
                    let w = (rem * (cs / multi_sum)).min(cs);
                    if w > 0.0 {
                        edge_w.push((s, w));
                    }
                }
            }
        }

        for (s, w) in edge_w {
            let v = local_of[s.index()];
            if v == u32::MAX || v == u as u32 || w <= 0.0 {
                continue;
            }
            let can_ft = s == first || s == second;
            let is_backedge = headers.contains(s.index()) && dt.dominates(s, b);
            let ft_mult = if !can_ft {
                0.0
            } else if is_backedge {
                if latch_weight && carries(f, term, s) { 1.25 } else { 0.85 }
            } else {
                1.0
            };
            let ei = edges.len() as u32;
            edges.push(ExtEdge { src: u as u32, dst: v, weight: w, ft_mult });
            out_edges[u].push(ei);
            in_edges[v as usize].push(ei);
        }
    }

    struct Chain {
        blocks: Vec<u32>,
        size: u32,
        count: f64,
        score: f64,
    }

    let mut chains: Vec<Option<Chain>> = (0..nh)
        .map(|u| {
            Some(Chain {
                blocks: vec![u as u32],
                size: block_size[u],
                count: block_cnt[u],
                score: 0.0,
            })
        })
        .collect();
    let mut chain_of: Vec<usize> = (0..nh).collect();

    // Scratch arrays for fast O(|X| + |Y|) Ext-TSP evaluation of candidate merged chains.
    let mut start_off = vec![u32::MAX; nh];
    let mut end_off = vec![0u32; nh];
    let mut cand_buf: Vec<u32> = Vec::with_capacity(64);
    let mut best_buf: Vec<u32> = Vec::with_capacity(64);

    let eval_seq = |seq: &[u32], start_off: &mut [u32], end_off: &mut [u32]| -> f64 {
        let mut off = 0u32;
        for &u in seq {
            start_off[u as usize] = off;
            off = off.saturating_add(block_size[u as usize]);
            end_off[u as usize] = off;
        }
        let mut total = 0.0f64;
        for &u in seq {
            let ue = end_off[u as usize];
            for &ei in &out_edges[u as usize] {
                let e = edges[ei as usize];
                let vs = start_off[e.dst as usize];
                if vs != u32::MAX {
                    total += ext_edge_score(e, ue, vs);
                }
            }
        }
        for &u in seq {
            start_off[u as usize] = u32::MAX;
        }
        total
    };

    // Fast path for huge functions: greedy fallthrough chaining by descending edge weight,
    // avoiding O(N^2) candidate scans while preserving hot fallthroughs and density sort.
    if nh > EXT_TSP_MAX_SPLIT_BLOCKS {
        let mut edge_order: Vec<usize> = (0..edges.len()).collect();
        edge_order.sort_unstable_by(|&a, &b| {
            let ea = edges[a];
            let eb = edges[b];
            let sa = ea.weight * ea.ft_mult.max(0.1);
            let sb = eb.weight * eb.ft_mult.max(0.1);
            sb.total_cmp(&sa)
                .then(ea.src.cmp(&eb.src))
                .then(ea.dst.cmp(&eb.dst))
        });
        for ei in edge_order {
            let e = edges[ei];
            let cx = chain_of[e.src as usize];
            let cy = chain_of[e.dst as usize];
            if cx == cy || cy == chain_of[0] {
                continue;
            }
            let x_ref = chains[cx].as_ref().unwrap();
            let y_ref = chains[cy].as_ref().unwrap();
            if *x_ref.blocks.last().unwrap() != e.src || y_ref.blocks[0] != e.dst {
                continue;
            }
            let y = chains[cy].take().unwrap();
            let x = chains[cx].as_mut().unwrap();
            for &u in &y.blocks {
                chain_of[u as usize] = cx;
            }
            x.blocks.extend_from_slice(&y.blocks);
            x.size = x.size.saturating_add(y.size);
            x.count += y.count;
        }
    } else {
        // Full Ext-TSP iterative chain merging with chain splitting.
        let mut seen_pair: Vec<u32> = vec![0; nh];
        let mut stamp = 0u32;
        let mut split_pts: SmallVec<[usize; 16]> = SmallVec::new();

        loop {
            let mut best_gain = 1e-9f64;
            let mut best_pair: Option<(usize, usize, f64)> = None;
            best_buf.clear();

            for cx in 0..nh {
                let Some(x) = chains[cx].as_ref() else { continue };
                stamp = stamp.wrapping_add(1);
                if stamp == 0 {
                    seen_pair.fill(0);
                    stamp = 1;
                }
                seen_pair[cx] = stamp;

                // Visit neighbor chains connected to `x` by an outgoing edge.
                let mut neighbors: SmallVec<[usize; 16]> = SmallVec::new();
                for &u in &x.blocks {
                    for &ei in &out_edges[u as usize] {
                        let cy = chain_of[edges[ei as usize].dst as usize];
                        if seen_pair[cy] != stamp {
                            seen_pair[cy] = stamp;
                            neighbors.push(cy);
                        }
                    }
                }
                if neighbors.is_empty() {
                    continue;
                }
                let x_has_entry = x.blocks[0] == 0;

                for cy in neighbors {
                    let Some(y) = chains[cy].as_ref() else { continue };
                    let y_has_entry = y.blocks[0] == 0;
                    let base_score = x.score + y.score;

                    // Helper to evaluate a candidate order in `cand_buf`.
                    let mut try_cand = |buf: &[u32], best_gain: &mut f64, best_pair: &mut Option<(usize, usize, f64)>, best_buf: &mut Vec<u32>| {
                        let sc = eval_seq(buf, &mut start_off, &mut end_off);
                        let gain = sc - base_score;
                        if gain > *best_gain {
                            *best_gain = gain;
                            *best_pair = Some((cx, cy, sc));
                            best_buf.clear();
                            best_buf.extend_from_slice(buf);
                        }
                    };

                    // 1. Direct concatenation `X + Y` (requires `Y` not to contain entry).
                    if !y_has_entry {
                        cand_buf.clear();
                        cand_buf.extend_from_slice(&x.blocks);
                        cand_buf.extend_from_slice(&y.blocks);
                        try_cand(&cand_buf, &mut best_gain, &mut best_pair, &mut best_buf);
                    }
                    // 2. Reverse concatenation `Y + X` (requires `X` not to contain entry).
                    if !x_has_entry {
                        cand_buf.clear();
                        cand_buf.extend_from_slice(&y.blocks);
                        cand_buf.extend_from_slice(&x.blocks);
                        try_cand(&cand_buf, &mut best_gain, &mut best_pair, &mut best_buf);
                    }
                    // 3. Ext-TSP chain splits of `X` around edges incident to `Y`.
                    if x.blocks.len() >= 2 && x.blocks.len() + y.blocks.len() <= EXT_TSP_MAX_SPLIT_LEN {
                        split_pts.clear();
                        for k in 1..x.blocks.len() {
                            let prev_u = x.blocks[k - 1];
                            let cur_u = x.blocks[k];
                            let connects = out_edges[prev_u as usize]
                                .iter()
                                .any(|&ei| chain_of[edges[ei as usize].dst as usize] == cy)
                                || in_edges[cur_u as usize]
                                    .iter()
                                    .any(|&ei| chain_of[edges[ei as usize].src as usize] == cy);
                            if connects {
                                split_pts.push(k);
                                if split_pts.len() >= 8 {
                                    break;
                                }
                            }
                        }
                        for &k in &split_pts {
                            // `X[..k] + Y + X[k..]` keeps entry at 0 when `X` has entry.
                            if !y_has_entry {
                                cand_buf.clear();
                                cand_buf.extend_from_slice(&x.blocks[..k]);
                                cand_buf.extend_from_slice(&y.blocks);
                                cand_buf.extend_from_slice(&x.blocks[k..]);
                                try_cand(&cand_buf, &mut best_gain, &mut best_pair, &mut best_buf);
                            }
                            if !x_has_entry && !y_has_entry {
                                // `X[k..] + X[..k] + Y`
                                cand_buf.clear();
                                cand_buf.extend_from_slice(&x.blocks[k..]);
                                cand_buf.extend_from_slice(&x.blocks[..k]);
                                cand_buf.extend_from_slice(&y.blocks);
                                try_cand(&cand_buf, &mut best_gain, &mut best_pair, &mut best_buf);
                            }
                            if !x_has_entry {
                                // `Y + X[k..] + X[..k]`
                                cand_buf.clear();
                                cand_buf.extend_from_slice(&y.blocks);
                                cand_buf.extend_from_slice(&x.blocks[k..]);
                                cand_buf.extend_from_slice(&x.blocks[..k]);
                                try_cand(&cand_buf, &mut best_gain, &mut best_pair, &mut best_buf);
                            }
                        }
                    }
                }
            }

            let Some((cx, cy, new_score)) = best_pair else {
                break;
            };
            let y = chains[cy].take().unwrap();
            let x = chains[cx].as_mut().unwrap();
            x.blocks.clear();
            x.blocks.extend_from_slice(&best_buf);
            x.size = x.size.saturating_add(y.size);
            x.count += y.count;
            x.score = new_score;
            for &u in &x.blocks {
                chain_of[u as usize] = cx;
            }
        }
    }

    // Place the entry chain first, then greedily follow the hottest outgoing edge
    // from the last placed block to an unplaced chain (preserving `entry -> loop`
    // fallthroughs), falling back to descending damped execution weight, followed
    // strictly by all cold blocks.
    let entry_chain = chain_of[0];
    let mut result = Vec::with_capacity(base.len());
    let mut placed = vec![false; nh];
    let emit_chain = |cid: usize, chains: &mut [Option<Chain>], placed: &mut [bool], result: &mut Vec<Block>| -> Option<u32> {
        placed[cid] = true;
        let c = chains[cid].take()?;
        let mut last_u = None;
        for u in c.blocks {
            result.push(hot[u as usize]);
            last_u = Some(u);
        }
        last_u
    };
    let mut last_u = emit_chain(entry_chain, &mut chains, &mut placed, &mut result);
    let mut remaining: Vec<usize> = (0..nh).filter(|&cid| !placed[cid] && chains[cid].is_some()).collect();
    remaining.sort_by(|&a, &b| {
        let ca = chains[a].as_ref().unwrap();
        let cb = chains[b].as_ref().unwrap();
        let da = ca.count / (ca.size.max(4) as f64).powf(0.25);
        let db = cb.count / (cb.size.max(4) as f64).powf(0.25);
        db.total_cmp(&da)
            .then_with(|| cb.count.total_cmp(&ca.count))
            .then_with(|| ca.blocks[0].cmp(&cb.blocks[0]))
    });
    let mut rem_idx = 0usize;
    while rem_idx < remaining.len() {
        let mut next_cid = None;
        if let Some(u) = last_u {
            let mut best_w = 0.0f64;
            for &ei in &out_edges[u as usize] {
                let e = edges[ei as usize];
                let cid = chain_of[e.dst as usize];
                if !placed[cid]
                    && let Some(c) = chains[cid].as_ref()
                    && c.blocks[0] == e.dst
                    && e.weight > best_w
                {
                    best_w = e.weight;
                    next_cid = Some(cid);
                }
            }
        }
        let cid = match next_cid {
            Some(c) => c,
            None => {
                while rem_idx < remaining.len() && placed[remaining[rem_idx]] {
                    rem_idx += 1;
                }
                if rem_idx >= remaining.len() {
                    break;
                }
                let c = remaining[rem_idx];
                rem_idx += 1;
                c
            }
        };
        last_u = emit_chain(cid, &mut chains, &mut placed, &mut result);
    }
    result.extend_from_slice(cold_tail);
    debug_assert_eq!(result.len(), base.len());
    debug_assert_eq!(result[0], base[0]);
    result
}

/// `FORGE_NO_LATCH_WEIGHT=1`: a conditional back edge that carries values
/// weighs no more than any other edge when repairs compare fallthroughs
/// (unset, empty or `0` keeps the weight).
fn latch_weight() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("FORGE_NO_LATCH_WEIGHT").is_none_or(|v| matches!(v.to_str().map(str::trim), Some("" | "0")))
    })
}

/// The conditional branch `term` passes values to `s`: on that edge the
/// backend needs an edge block for the moves.
fn carries(f: &Function, term: Option<InstData>, s: Block) -> bool {
    match term {
        Some(InstData::Brif { then_dest, else_dest, .. }) if then_dest.block != else_dest.block => {
            let dest = if then_dest.block == s { then_dest } else { else_dest };
            dest.block == s && !f.list(dest.args).is_empty()
        }
        _ => false,
    }
}

struct Chains {
    next: Vec<Block>,
    prev: Vec<Block>,
    // During merges, only the head's tail and the tail's head are needed.
    head: Vec<Block>,
    tail: Vec<Block>,
}

impl Chains {
    fn new(n: usize) -> Self {
        Self {
            next: vec![Block::INVALID; n],
            prev: vec![Block::INVALID; n],
            head: (0..n).map(Block::new).collect(),
            tail: (0..n).map(Block::new).collect(),
        }
    }

    fn join(&mut self, a: Block, b: Block) {
        if self.next[a.index()].is_valid() || self.prev[b.index()].is_valid() {
            return;
        }
        let head = self.head[a.index()];
        if head == b {
            return;
        }
        let tail = self.tail[b.index()];
        self.next[a.index()] = b;
        self.prev[b.index()] = a;
        self.head[tail.index()] = head;
        self.tail[head.index()] = tail;
    }

    fn emit(mut self, f: &Function, base: &[Block], li: &LoopInfo, cold: &BitSet) -> (Vec<Block>, BitSet) {
        for &head in base.iter().filter(|b| !self.prev[b.index()].is_valid()) {
            let mut b = head;
            while b.is_valid() {
                self.head[b.index()] = head;
                b = self.next[b.index()];
            }
        }

        // A chain can contain the header of its own innermost loop. When
        // it ends at a latch jumping back to a small header test, emit the
        // test last so the latch falls into it.
        let mut rotate = vec![Block::INVALID; f.blocks.len()];
        let mut rotated = BitSet::new(f.blocks.len());
        for lp in &li.loops {
            let h = lp.header;
            if !self.next[h.index()].is_valid() || f.block_insts(h).len() > 8 || cold.contains(h.index()) {
                continue;
            }
            let Some(InstData::Brif { then_dest: h_then, else_dest: h_else, .. }) = f.terminator(h).map(|t| *f.inst(t)) else {
                continue;
            };
            let head = self.head[h.index()];
            let tail = self.tail[head.index()];
            let tail_jumps_to_h = match f.terminator(tail).map(|t| f.inst(t)) {
                Some(InstData::Jump { dest }) => dest.block == h,
                // For a `brif` latch, only rotate a compact 2-block call-free
                // loop whose header is a pure top-tested guard (one arm stays
                // in `lp`, one arm exits `lp`, no memory accesses or calls in
                // `h` or calls in `tail`). Rotating multi-block, call-bearing,
                // or body-bearing headers behind a `brif` latch saves no
                // branches per iteration while inverting entry fallthroughs
                // and adding taken branches on short loops.
                Some(InstData::Brif { then_dest, else_dest, .. })
                    if lp.blocks.len() == 2
                        && then_dest.block != else_dest.block
                        && lp.blocks.contains(&h_then.block) != lp.blocks.contains(&h_else.block)
                        && !f.block_insts(h).iter().any(|&i| {
                            let d = f.inst(i);
                            d.reads_memory() || d.writes_memory() || d.is_call()
                        })
                        && !f.block_insts(tail).iter().any(|&i| {
                            matches!(*f.inst(i), InstData::Call { .. } | InstData::CallIndirect { .. } | InstData::Invoke { .. })
                        }) =>
                {
                    let other = if then_dest.block == h {
                        Some(else_dest.block)
                    } else if else_dest.block == h {
                        Some(then_dest.block)
                    } else {
                        None
                    };
                    other.is_some_and(|o| !lp.blocks.contains(&o) || cold.contains(o.index()))
                }
                _ => false,
            };
            if tail_jumps_to_h {
                rotate[head.index()] = h;
                rotated.insert(h.index());
            }
        }

        let mut placed = BitSet::new(f.blocks.len());
        let mut order = Vec::with_capacity(base.len());
        for &b in base {
            let head = self.head[b.index()];
            if !placed.insert(head.index()) {
                continue;
            }
            let header = rotate[head.index()];
            let mut b = head;
            while b.is_valid() {
                if b != header {
                    order.push(b);
                }
                b = self.next[b.index()];
            }
            if header.is_valid() {
                order.push(header);
            }
        }
        (group_loops(order, li, cold), rotated)
    }
}

/// Queue each loop at the position of its first hot block. Queuing child
/// loops as a unit also moves any interleaved exit stubs out of their spans.
fn group_loops(order: Vec<Block>, li: &LoopInfo, cold: &BitSet) -> Vec<Block> {
    enum Item {
        Block(Block),
        Loop(usize),
    }
    let root = li.loops.len();
    let mut groups = (0..=root).map(|_| Vec::new()).collect::<Vec<_>>();
    let mut queued = BitSet::new(root);
    // The entry has no predecessors and belongs to the root group.
    let (hot, cold) = order.split_at(1 + order[1..].partition_point(|b| !cold.contains(b.index())));
    for &b in hot {
        let mut l = li.block_loop[b.index()].map_or(root, |l| l as usize);
        groups[l].push(Item::Block(b));
        while l != root && queued.insert(l) {
            let parent = li.loops[l].parent.map_or(root, |p| p as usize);
            groups[parent].push(Item::Loop(l));
            l = parent;
        }
    }
    let mut result = Vec::with_capacity(order.len());
    let mut stack = vec![std::mem::take(&mut groups[root]).into_iter()];
    while let Some(group) = stack.last_mut() {
        match group.next() {
            Some(Item::Block(b)) => result.push(b),
            Some(Item::Loop(l)) => stack.push(std::mem::take(&mut groups[l]).into_iter()),
            None => {
                stack.pop();
            }
        }
    }
    result.extend_from_slice(cold);
    result
}

/// Repair a branch by rotating adjacent ranges. The ranges retain their
/// internal order, so only three boundaries can gain or lose a fallthrough.
fn repair_fallthroughs(
    base: &[Block],
    order: &mut [Block],
    li: &LoopInfo,
    cold: &BitSet,
    rotated: &BitSet,
    edges: &[Fallthroughs],
) {
    // Bound both the work per candidate and the disruption to code locality.
    const WINDOW: usize = 128;
    let mut pos = vec![0; edges.len()];
    for (k, &b) in order.iter().enumerate() {
        pos[b.index()] = k;
    }
    let weight = |a: Block, b: Block| edges[a.index()].iter().find_map(|&(s, w)| (s == b).then_some(w));
    let boundary = |order: &[Block], a: usize, b: usize| order.get(b).and_then(|&b| weight(order[a], b));
    let region = |b: Block| (li.block_loop[b.index()], cold.contains(b.index()));
    for &a in base {
        let i = pos[a.index()];
        let targets = edges[a.index()];
        if !targets[0].0.is_valid() || boundary(order, i, i + 1).is_some() {
            continue;
        }
        let mut best = None;
        let mut best_score = (0.0, 0, 0.0);
        for (b, w) in targets {
            if !b.is_valid() || b == a || cold.contains(a.index()) != cold.contains(b.index()) {
                continue;
            }
            let j = pos[b.index()];
            if j == 0 || i.abs_diff(j) >= WINDOW {
                continue;
            }
            // Either put the target's fallthrough chain after the source, or
            // put the source and its fallthrough predecessors before the target.
            // Try pulling the later chain forward first to preserve RPO on ties.
            for moved in if i < j { [b, a] } else { [a, b] } {
                let (pivot, gap) = if moved == b { (j, i + 1) } else { (i, j) };
                let group = region(moved);
                if pivot == 0 || (rotated.contains(a.index()) && (moved == a || group == region(a))) {
                    continue;
                }
                // Insert next to a block in the same loop and hot/cold region.
                // Any nested loops between the two positions stay contiguous.
                if region(order[gap - 1]) != group && order.get(gap).is_none_or(|&x| region(x) != group) {
                    continue;
                }
                let (mut start, mut end) = (pivot, pivot + 1);
                if moved == b {
                    let limit = if j < i { i } else { order.len().min(i + WINDOW) };
                    while end < limit && region(order[end]) == group && boundary(order, end - 1, end).is_some() {
                        end += 1;
                    }
                } else {
                    let limit = if i > j { j + 1 } else { j.saturating_sub(WINDOW).max(1) };
                    while start > limit
                        && region(order[start - 1]) == group
                        && boundary(order, start - 1, start).is_some()
                    {
                        start -= 1;
                    }
                }
                let (first, mid, end) = if gap < start { (gap, start, end) } else { (start, end, gap) };
                // Keep the latch and rotated test together, and keep the
                // moved blocks on their original side of their loop's test.
                if rotated.contains(order[first].index())
                    || rotated.contains(order[mid].index())
                    || order.get(end).is_some_and(|&x| rotated.contains(x.index()))
                    || (group.0.is_some()
                        && order[first..end].iter().any(|&x| rotated.contains(x.index()) && region(x) == group))
                {
                    continue;
                }
                let before =
                    [boundary(order, first - 1, first), boundary(order, mid - 1, mid), boundary(order, end - 1, end)];
                let after =
                    [boundary(order, first - 1, mid), boundary(order, end - 1, first), boundary(order, mid - 1, end)];
                let saved = after.iter().flatten().count() as i32 - before.iter().flatten().count() as i32;
                let gain = after.iter().flatten().sum::<f64>() - before.iter().flatten().sum::<f64>();
                let score = (gain, saved, w);
                if saved > 0 && gain >= 0.0 && score > best_score {
                    best = Some((first, mid, end));
                    best_score = score;
                }
            }
        }
        if let Some((first, mid, end)) = best {
            order[first..end].rotate_left(mid - first);
            for (k, &b) in order[first..end].iter().enumerate() {
                pos[b.index()] = first + k;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_ir::analysis::reverse_postorder;
    use forge_ir::{parse::parse_module, verify::verify_function};

    fn check_order(f: &Function, entry: Block, reachable: &[Block]) {
        for order in [&f.layout, &f.emit_order] {
            assert_eq!(order.first(), Some(&entry));
            assert_eq!(order.len(), reachable.len());
            let mut seen = BitSet::new(f.blocks.len());
            for &b in order {
                assert!(seen.insert(b.index()), "repeated {b}");
            }
            assert!(reachable.iter().all(|b| seen.contains(b.index())));
        }
    }

    fn lay_out(src: &str) -> (Function, Vec<Block>) {
        let mut module = parse_module(src).unwrap();
        let f = module.bodies.iter_mut().flatten().next().unwrap();
        verify_function(f, Some(&module.decls)).unwrap();
        let blocks = f.layout.clone();
        let reachable = reverse_postorder(f, &Cfg::compute(f));
        assert!(layout(f, Some(&module.decls)));
        check_order(f, blocks[0], &reachable);
        verify_function(f, Some(&module.decls)).unwrap();
        assert!(!layout(f, Some(&module.decls)), "layout changed on its second run");
        (std::mem::take(f), blocks)
    }

    fn next(f: &Function, b: Block) -> Option<Block> {
        let k = f.emit_order.iter().position(|&x| x == b).unwrap();
        f.emit_order.get(k + 1).copied()
    }

    /// Two versions of a loop meet before the scalar one: the first falls
    /// through to it, and the one set aside comes after the return.
    #[test]
    fn aside_loop_leaves_the_main_path_contiguous() {
        let src = |test: &str| format!(r#"
func @test(i64) -> i64 export {{
block0(v0: i64):
  v1 = iconst.i64 128
  v2 = icmp ult v0, v1
  {test}
block1:
  v3 = iconst.i64 0
  jump block2(v3)
block2(v4: i64):
  v5 = iconst.i64 2
  v6 = iadd v4, v5
  v7 = icmp ult v6, v0
  brif v7, block2(v6), block3
block3:
  jump block7(v6)
block4: aside
  v8 = iconst.i64 0
  jump block5(v8)
block5(v9: i64): aside
  v10 = iconst.i64 8
  v11 = iadd v9, v10
  v12 = icmp ult v11, v0
  brif v12, block5(v11), block6
block6: aside
  jump block7(v11)
block7(v13: i64):
  return v13
}}
"#);
        let (f, b) = lay_out(&src("brif v2, block1, block4"));
        assert_eq!(f.emit_order, [b[0], b[1], b[2], b[3], b[7], b[4], b[5], b[6]]);
        // The hint survives printing.
        let text = f.to_string();
        assert_eq!(text.matches(" aside").count(), 3, "{text}");
        // The only path left keeps its place.
        let (f, b) = lay_out(&src("jump block4"));
        assert_eq!(f.emit_order, [b[0], b[4], b[5], b[6], b[7]]);
    }

    /// A copy of a decoder loop's shape (`str::split_whitespace` inside
    /// `str::split`): the outer test `block1` enters the inner loop at
    /// `block2`, whose latch `block7` carries the position and offset back.
    const LATCH_LOOP: &str = r#"
func @test(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  v3 = iconst.i64 1
  v4 = iconst.i64 128
  jump block1(v2, v2)
block1(v5: i64, v6: i64):
  v7 = icmp ult v5, v1
  brif v7, block2(v5, v6), block12(v6)
block2(v8: i64, v9: i64):
  v10 = icmp eq v8, v1
  brif v10, block11(v8, v9), block3
block3:
  v11 = load.i8 notrap v8
  v12 = uext.i64 v11
  v13 = icmp ult v12, v4
  brif v13, block4, block5
block4:
  jump block6(v12, v8)
block5:
  v14 = iadd v8, v3
  v15 = load.i8 notrap v14
  v16 = uext.i64 v15
  v17 = bor v16, v12
  v34 = iconst.i64 224
  v35 = icmp uge v12, v34
  brif v35, block13, block6(v17, v14)
block6(v18: i64, v19: i64):
  v20 = iadd v19, v3
  v21 = isub v20, v8
  v22 = iadd v9, v21
  v23 = iconst.i64 32
  v24 = icmp ule v18, v23
  brif v24, block8, block7
block7:
  v25 = iconst.i64 132
  v26 = icmp ule v18, v25
  brif v26, block2(v20, v22), block9
block8:
  v27 = band v18, v3
  brif v27, block11(v20, v22), block7
block9:
  v28 = iconst.i64 8
  v29 = ushr v18, v28
  switch v29, block2(v20, v22) [0: block10, 22: block14, 32: block15]
block10:
  v40 = band v18, v3
  brif v40, block11(v20, v22), block2(v20, v22)
block11(v30: i64, v31: i64):
  v32 = iadd v6, v31
  jump block1(v30, v32)
block12(v33: i64):
  return v33
block13:
  v36 = iadd v14, v3
  v37 = load.i8 notrap v36
  v38 = uext.i64 v37
  v39 = bor v38, v17
  jump block6(v39, v36)
block14:
  v41 = iconst.i64 5760
  v42 = icmp eq v18, v41
  brif v42, block11(v20, v22), block2(v20, v22)
block15:
  v43 = iconst.i64 2
  v44 = band v18, v43
  brif v44, block11(v20, v22), block2(v20, v22)
}
"#;

    #[test]
    fn a_latch_carrying_values_keeps_falling_into_its_header() {
        let order = |latch_weight: bool| {
            let mut module = parse_module(LATCH_LOOP).unwrap();
            let f = module.bodies.iter_mut().flatten().next().unwrap();
            verify_function(f, Some(&module.decls)).unwrap();
            let blocks = f.layout.clone();
            place_blocks(f, Some(&module.decls), true, latch_weight);
            verify_function(f, Some(&module.decls)).unwrap();
            let pos = |b: usize| f.emit_order.iter().position(|&x| x == blocks[b]).unwrap();
            let next = |b: usize| f.emit_order.get(pos(b) + 1).copied();
            (next(7) == Some(blocks[2]), next(1) == Some(blocks[2]), next(4) == Some(blocks[6]), f.emit_order.clone())
        };
        // The moves of the back edge fall into the header, and the short
        // side of the decoder into the merge.
        let (latch, entry, short, emit) = order(true);
        assert!(latch && !entry && short, "{emit:?}");
        // Weighed as a plain edge, the repairs give the latch's place to
        // the loop entry, then the short side's to the long one.
        let (latch, entry, short, emit) = order(false);
        assert!(!latch && entry && !short, "{emit:?}");
    }

    #[test]
    fn only_conditional_edges_passing_values_count_as_carrying() {
        let module = parse_module(
            r#"
func @test(i64) -> i64 export {
block0(v0: i64):
  jump block1(v0)
block1(v1: i64):
  brif v1, block1(v1), block2
block2:
  brif v0, block3, block1(v0)
block3:
  brif v0, block4(v0), block4(v1)
block4(v2: i64):
  brif v2, block5, block1(v2)
block5:
  return v0
}
"#,
        )
        .unwrap();
        let f = module.bodies.iter().flatten().next().unwrap();
        let b = f.layout.clone();
        let term = |k: usize| f.terminator(b[k]).map(|t| *f.inst(t));
        // A jump's moves stay in its block: no edge block.
        assert!(!carries(f, term(0), b[1]));
        assert!(carries(f, term(1), b[1]));
        assert!(!carries(f, term(1), b[2]));
        assert!(!carries(f, term(2), b[3]));
        assert!(carries(f, term(2), b[1]));
        // Both sides to one block: not an edge the layout can pick.
        assert!(!carries(f, term(3), b[4]));
        assert!(carries(f, term(4), b[1]));
        assert!(!carries(f, term(4), b[5]));
        assert!(!carries(f, term(5), b[1]));
    }

    #[test]
    fn repair_two_way_branches_with_shared_targets() {
        let (f, b) = lay_out(
            r#"
func @test(i32) export {
block0(v0: i32):
  brif v0, block1, block2
block1:
  brif v0, block3, block4
block2:
  brif v0, block3, block4
block3:
  return
block4:
  return
block5:
  return
}
"#,
        );
        assert_eq!(f.layout, b[..5]);
        assert_eq!(next(&f, b[1]), Some(b[3]));
        assert_eq!(next(&f, b[2]), Some(b[4]));
    }

    #[test]
    fn short_switch_falls_through_from_its_last_comparison() {
        // The first branch and the switch would both like to fall through
        // to block3. The switch can use block4 on either side of its final
        // comparison, even when the labels are listed out of order.
        for (default, cases) in [
            ("block4", "1: block3"),
            ("block4", "2: block3, 0: block5"),
            ("block3", "2: block4, 0: block5"),
        ] {
            let (f, b) = lay_out(&format!(
                r#"
func @test(i32) export {{
block0(v0: i32):
  brif v0, block1, block2
block1:
  jump block3
block2:
  switch v0, {default} [{cases}]
block3:
  return
block4:
  return
block5:
  trap 1
}}
"#
            ));
            assert_eq!(next(&f, b[1]), Some(b[3]), "{cases}: {:?}", f.emit_order);
            assert_eq!(next(&f, b[2]), Some(b[4]), "{cases}: {:?}", f.emit_order);
        }
    }

    #[test]
    fn switch_fallthrough_follows_the_lowered_dispatch() {
        for (cases, expected) in [
            // Compares, a range and a tree end in the last key's test.
            ("0: block1, 9: block2", Some((2, 5))),
            ("0: block1, 1: block1, 2: block1, 3: block1, 4: block2, 5: block2", Some((2, 5))),
            ("0: block1, 100: block2, 200: block3, 300: block4", Some((4, 5))),
            // Keys that go to the default anyway, and a repeated key.
            ("0: block1, 1: block2, 2: block3, 3: block5, 2: block4", Some((3, 5))),
            // Bit tests.
            ("1: block1, 3: block1, 7: block1, 9: block1", Some((1, 5))),
            ("1: block1, 2: block2, 3: block1, 4: block2", Some((1, 2))),
            // Jump tables.
            ("0: block1, 1: block2, 2: block3, 3: block4", None),
            ("1: block1, 2: block2, 3: block1, 5: block2", None),
        ] {
            let m = parse_module(&format!(
                "func @test(i32) export {{\nblock0(x: i32):\n  switch x, block5 [{cases}]\n\
                 block1:\n  return\nblock2:\n  return\nblock3:\n  return\nblock4:\n  return\nblock5:\n  return\n}}\n"
            ))
            .unwrap();
            let f = m.bodies.iter().flatten().next().unwrap();
            let expected = expected.map_or((Block::INVALID, Block::INVALID), |(a, b)| (f.layout[a], f.layout[b]));
            assert_eq!(switch_fallthrough(f, &f.switches[0]), expected, "{cases}");
        }
    }

    #[test]
    fn a_jump_table_edge_does_not_take_a_chain_position() {
        // The table's edge into block5 is hotter than block2's jump, but
        // cannot fall through.
        let (f, b) = lay_out(
            r#"
func @test(i32) export {
block0(x: i32):
  jump block1
block1:
  switch x, block6 [0: block2, 1: block3, 2: block4, 3: block5]
block2:
  jump block5
block3:
  jump block1
block4:
  jump block1
block5:
  jump block1
block6:
  return
}
"#,
        );
        assert_eq!(next(&f, b[2]), Some(b[5]), "{:?}", f.emit_order);
    }

    #[test]
    fn call_and_invoke_fall_through_to_their_continuations() {
        for term in ["jump block3", "invoke block3, unwind block5"] {
            let (f, b) = lay_out(&format!(
                r#"
unwind
decl @work() import
func @test(i32) export {{
block0(v0: i32):
  brif v0, block1, block2
block1:
  call @work()
  {term}
block2:
  brif v0, block3, block4
block3:
  return
block4:
  return
block5:
  v1 = landingpad
  return
}}
"#
            ));
            assert_eq!(next(&f, b[1]), Some(b[3]));
            assert_eq!(next(&f, b[2]), Some(b[4]));
            if term.starts_with("invoke") {
                assert!(f.blocks[b[5].index()].cold);
                assert_eq!(f.emit_order.last(), Some(&b[5]));
            }
        }
    }

    #[test]
    fn diamond_keeps_the_entry_and_a_join_arm_falling_through() {
        let (f, b) = lay_out(
            r#"
decl @work(i32) import
func @test(i32) export {
block0(v0: i32):
  brif v0, block1, block2
block1:
  call @work(v0)
  jump block3
block2:
  call @work(v0)
  jump block3
block3:
  jump block4
block4:
  return
}
"#,
        );
        assert!(b[1..=2].contains(&next(&f, b[0]).unwrap()));
        assert!((next(&f, b[1]) == Some(b[3])) ^ (next(&f, b[2]) == Some(b[3])));
        assert_eq!(next(&f, b[3]), Some(b[4]));
    }

    #[test]
    fn move_predecessor_in_front_of_an_earlier_target() {
        let (f, b) = lay_out(
            r#"
func @test(i32) export {
block0(v0: i32):
  brif v0, block3, block1
block1:
  brif v0, block2, block3
block2:
  return
block3:
  jump block1
}
"#,
        );
        assert_eq!(f.layout, b);
        assert_eq!(f.emit_order, [b[0], b[3], b[1], b[2]]);
    }

    // Start from a specified emission order and isolate the repair at one
    // source. Equal edge weights make the change in static branches explicit.
    fn repair_one(f: &Function, order: &mut [Block], source: Block, rotated_header: Option<Block>) {
        let cfg = Cfg::compute(f);
        let li = LoopInfo::compute(f, &cfg, &DomTree::compute(f, &cfg));
        let mut edges = vec![[(Block::INVALID, 0.0); 2]; f.blocks.len()];
        for &b in &f.layout {
            if matches!(f.inst(f.terminator(b).unwrap()), InstData::Jump { .. } | InstData::Brif { .. }) {
                for (out, &s) in edges[b.index()].iter_mut().zip(cfg.succs(b)) {
                    *out = (s, 1.0);
                }
            }
        }
        let mut rotated = BitSet::new(f.blocks.len());
        if let Some(h) = rotated_header {
            rotated.insert(h.index());
        }
        repair_fallthroughs(&[source], order, &li, &BitSet::new(f.blocks.len()), &rotated, &edges);
    }

    #[test]
    fn move_the_source_later_to_repair_three_boundaries() {
        let (f, b) = lay_out(
            r#"
func @test(i32) export {
block0(x: i32):
  brif x, block2, block3
block1:
  jump block4
block2:
  jump block3
block3:
  brif x, block4, block1
block4:
  return
}
"#,
        );
        // Pulling block4 up loses block3's fallthrough to it. Moving
        // block1 down also lets block0 and block3 fall through instead.
        let mut order = b.clone();
        repair_one(&f, &mut order, b[1], None);
        assert_eq!(order, [b[0], b[2], b[3], b[1], b[4]]);
    }

    #[test]
    fn move_an_earlier_target_after_its_source() {
        let (f, b) = lay_out(
            r#"
func @test(i32) export {
block0(x: i32):
  brif x, block1, block2
block1:
  jump block6
block2:
  switch x, block3 [0: block6, 1: block3, 2: block6, 3: block3]
block3:
  jump block4
block4:
  jump block5
block5:
  jump block1
block6:
  return
}
"#,
        );
        let mut order = b.clone();
        repair_one(&f, &mut order, b[5], None);
        assert_eq!(order, [b[0], b[2], b[3], b[4], b[5], b[1], b[6]]);
    }

    #[test]
    fn repair_across_a_whole_rotated_loop_and_after_its_test() {
        let mut src = String::from(
            "func @test(i32) export {\nblock0(x: i32):\n  brif x, block1, block2\n\
             block1:\n  jump block6\nblock2:\n  jump block3\n\
             block3:\n  brif x, block4, block5\nblock4:\n  jump block3\n\
             block5:\n  switch x, block6 [",
        );
        for k in 7..32 {
            if k > 7 {
                src.push_str(", ");
            }
            src.push_str(&format!("{k}: block{k}"));
        }
        src.push_str("]\n");
        for k in 6..32 {
            src.push_str(&format!("block{k}:\n  return\n"));
        }
        src.push_str("}\n");
        let (f, b) = lay_out(&src);

        // The outer jump can fall through over a whole nested loop and
        // more than sixteen intervening blocks.
        let mut order = [b[0], b[1], b[2], b[4], b[3], b[5]].to_vec();
        order.extend_from_slice(&b[7..]);
        order.push(b[6]);
        repair_one(&f, &mut order, b[1], Some(b[3]));
        assert_eq!(&order[..7], &[b[0], b[1], b[6], b[2], b[4], b[3], b[5]]);

        // Pull the exit up after the test while keeping the latch just
        // before it. No part of the body moves to the far side of the test.
        let mut order = [b[0], b[1], b[6], b[2], b[4], b[3]].to_vec();
        order.extend_from_slice(&b[7..]);
        order.push(b[5]);
        repair_one(&f, &mut order, b[3], Some(b[3]));
        assert_eq!(&order[4..7], &[b[4], b[3], b[5]]);
    }

    #[test]
    fn nested_loops_stay_contiguous_and_cold_exits_sink() {
        let (f, b) = lay_out(
            r#"
unwind
decl @work() import
decl @panic() import cold noreturn
func @test(i32) export {
block0(v0: i32):
  jump block1
block1:
  brif v0, block2, block7
block2:
  jump block3
block3:
  brif v0, block4, block6
block4:
  brif v0, block8, block5
block5:
  jump block3
block6:
  jump block1
block7:
  call @work()
  invoke block9, unwind block12
block8:
  return
block9:
  brif v0, block10, block11
block10:
  return
block11:
  brif v0, block13, block14
block12:
  v1 = landingpad
  return
block13:
  call @panic()
  return
block14:
  trap 1
}
"#,
        );
        assert!(b[1..=6].iter().all(|b| f.emit_order[1..=6].contains(b)));
        assert!(f.emit_order[1..=6].windows(3).any(|w| b[3..=5].iter().all(|b| w.contains(b))));
        assert_eq!(next(&f, b[5]), Some(b[3]));
        assert_eq!(next(&f, b[7]), Some(b[9]));
        for order in [&f.layout, &f.emit_order] {
            assert!(order[..11].iter().all(|b| !f.blocks[b.index()].cold));
            assert!(order[11..].iter().all(|b| f.blocks[b.index()].cold));
        }
        assert!(f.blocks[b[11].index()].cold, "all successors of block11 are cold");
    }

    #[test]
    fn large_cfg_with_many_repair_candidates() {
        const DIAMONDS: usize = 4096;
        let mut f = Function::default();
        f.sig.params.push(AbiParam::new(Type::I32));
        let blocks: Vec<_> = (0..=5 * DIAMONDS).map(|_| f.append_block()).collect();
        let cond = f.append_block_param(blocks[0], Type::I32);
        let dest = |block| BlockCall { block, args: ValueList::EMPTY };
        let mut term = |b, t| {
            let t = f.make_inst(t, &[]);
            f.append_inst(b, t);
        };
        for i in (0..5 * DIAMONDS).step_by(5) {
            let [entry, a, b, c, d, join] = blocks[i..i + 6] else { unreachable!() };
            term(entry, InstData::Brif { cond, then_dest: dest(a), else_dest: dest(b) });
            term(a, InstData::Jump { dest: dest(c) });
            term(b, InstData::Brif { cond, then_dest: dest(c), else_dest: dest(d) });
            term(c, InstData::Jump { dest: dest(join) });
            term(d, InstData::Jump { dest: dest(join) });
        }
        term(blocks[5 * DIAMONDS], InstData::Return { args: ValueList::EMPTY });
        assert!(layout(&mut f, None));
        check_order(&f, blocks[0], &blocks);
        verify_function(&f, None).unwrap();
        for (i, chunk) in f.emit_order.as_chunks::<5>().0.iter().enumerate() {
            let j = i * 5;
            assert_eq!(*chunk, [blocks[j], blocks[j + 1], blocks[j + 3], blocks[j + 2], blocks[j + 4]]);
        }
    }

    #[test]
    fn ext_tsp_orders_hot_fallthrough_chain_and_pushes_zero_count_cold_tail() {
        let mut module = parse_module(
            r#"
func @pgo_layout(i32, i32) -> i32 export {
block0(c1: i32, c2: i32):
  brif c1, block1, block2
block1:
  v1 = iconst.i32 10
  v2 = iadd c2, v1
  jump block5(v2)
block2:
  brif c2, block3, block4
block3:
  v3 = iconst.i32 20
  jump block5(v3)
block4:
  v4 = iconst.i32 30
  v5 = imul c2, v4
  jump block5(v5)
block5(r: i32):
  return r
}
"#,
        )
        .unwrap();
        let f = module.bodies.iter_mut().flatten().next().unwrap();
        let b = f.layout.clone();
        // Profile: block0 -> block2 -> block4 -> block5 is hot (1000x);
        // block1 and block3 never executed (0x). Map by actual Block::index()!
        f.pgo_entry_count = Some(1000);
        let mut counts = vec![0u64; f.blocks.len()];
        for &idx in &[0usize, 2, 4, 5] {
            counts[b[idx].index()] = 1000;
        }
        f.pgo_block_counts = counts;

        assert!(layout(f, Some(&module.decls)));
        verify_function(f, Some(&module.decls)).unwrap();
        check_order(f, b[0], &b);

        // Hot chain must be contiguous at the start: block0 -> block2 -> block4 -> block5.
        assert_eq!(&f.emit_order[..4], &[b[0], b[2], b[4], b[5]]);
        // Zero-count blocks must be strictly at the tail and marked cold.
        let tail = &f.emit_order[4..];
        assert!(tail.contains(&b[1]) && tail.contains(&b[3]), "expected cold tail: {:?}", f.emit_order);
        assert!(f.blocks[b[1].index()].cold);
        assert!(f.blocks[b[3].index()].cold);
        assert!(!f.blocks[b[2].index()].cold);
        assert!(!f.blocks[b[4].index()].cold);
        // Second run must be idempotent.
        assert!(!layout(f, Some(&module.decls)), "ext-tsp layout must be idempotent");
    }

    #[test]
    fn rotates_small_header_behind_brif_latch() {
        let (f, b) = lay_out(
            r#"
func @brif_latch(i64, i64) -> i64 export {
block0(n: i64, k: i64):
  z = iconst.i64 0
  jump block1(z)
block1(i: i64):
  c = icmp ult i, n
  brif c, block2, block4(n)
block2:
  hit = icmp eq i, k
  one = iconst.i64 1
  i1 = iadd i, one
  brif hit, block3, block1(i1)
block3:
  return i
block4(r: i64):
  return r
}
"#,
        );
        // Header block1 is rotated after its `brif` latch block2 so the hot
        // continuation falls straight into the loop test.
        assert_eq!(next(&f, b[2]), Some(b[1]), "emit_order: {:?}", f.emit_order);
    }

    #[test]
    fn prefers_call_free_latch_fallthrough_over_call_side_branch() {
        let (f, b) = lay_out(
            r#"
decl @on_hit(i64) import
func @scan(i64, i64) -> i64 export {
block0(n: i64, k: i64):
  z = iconst.i64 0
  c0 = icmp ult z, n
  brif c0, block1(z), block4
block1(i: i64):
  one = iconst.i64 1
  i1 = iadd i, one
  hit = icmp eq i, k
  brif hit, block2, block3
block2:
  call @on_hit(i)
  more2 = icmp ult i1, n
  brif more2, block1(i1), block4
block3:
  more3 = icmp ult i1, n
  brif more3, block1(i1), block4
block4:
  return n
}
"#,
        );
        // Fast call-free latch block3 is placed right after block1 so the
        // non-matching path falls through with a single taken branch per turn.
        assert_eq!(next(&f, b[1]), Some(b[3]), "emit_order: {:?}", f.emit_order);
    }

    #[test]
    fn jump_latch_still_rotates_header_with_internal_brif() {
        let (f, b) = lay_out(
            r#"
func @internal_brif_jump_latch(i64, i64) -> i64 export {
block0(n: i64, k: i64):
  z = iconst.i64 0
  jump block1(z)
block1(i: i64):
  c = icmp eq i, k
  brif c, block2, block3
block2:
  one = iconst.i64 1
  i1 = iadd i, one
  more = icmp ult i1, n
  brif more, block4(i1), block5(i1)
block3:
  two = iconst.i64 2
  i2 = iadd i, two
  jump block4(i2)
block4(next_i: i64):
  jump block1(next_i)
block5(r: i64):
  return r
}
"#,
        );
        // Existing jump-latch rotation still places the small header after its
        // unconditional jump latch even when the header `brif` branches
        // internally within the loop.
        assert_eq!(next(&f, b[4]), Some(b[1]), "emit_order: {:?}", f.emit_order);
    }

    #[test]
    fn brif_latch_does_not_rotate_memory_loading_header() {
        let (f, b) = lay_out(
            r#"
func @parse_digits(i64, i64) -> i64 export {
block0(ptr: i64, len: i64):
  z = iconst.i64 0
  has = icmp ne len, z
  brif has, block1(ptr, len, z), block4(z)
block1(p: i64, rem: i64, acc: i64):
  ch = load.i8 notrap p
  c0 = iconst.i8 48
  d = isub ch, c0
  ten8 = iconst.i8 10
  ok = icmp ult d, ten8
  brif ok, block2, block3
block2:
  one = iconst.i64 1
  ten = iconst.i64 10
  p1 = iadd p, one
  rem1 = isub rem, one
  d64 = uext.i64 d
  m = imul acc, ten
  acc1 = iadd m, d64
  z2 = iconst.i64 0
  more = icmp ne rem1, z2
  brif more, block1(p1, rem1, acc1), block4(acc1)
block3:
  err = iconst.i64 -1
  return err
block4(r: i64):
  return r
}
"#,
        );
        // Header block1 loads the next byte and block2 is already the bottom-tested
        // counter latch; keep block1 ahead of block2 so entry falls through cleanly.
        assert_eq!(next(&f, b[1]), Some(b[2]), "emit_order: {:?}", f.emit_order);
    }

    #[test]
    fn prefer_fast_latch_ignores_backedge_to_call_loop_header() {
        let (f, b) = lay_out(
            r#"
decl @scan_chunk(i64) -> i64 import
func @search_loop(i64, i64) -> i64 export {
block0(p: i64, n: i64):
  jump block1(p)
block1(cur: i64):
  pos = call @scan_chunk(cur)
  ok = icmp ult pos, n
  brif ok, block2(pos), block5
block2(x: i64):
  one = iconst.i64 1
  x1 = iadd x, one
  z = iconst.i64 0
  nz = icmp ne x1, z
  brif nz, block3(x1), block1(x1)
block3(y: i64):
  done = icmp eq y, n
  brif done, block4(y), block1(y)
block4(r: i64):
  return r
block5:
  z2 = iconst.i64 0
  return z2
}
"#,
        );
        // block2's back-edge to header block1 is not a call-side branch; block1
        // must stay before block2 rather than rotating block2 ahead of the header.
        let pos1 = f.emit_order.iter().position(|&x| x == b[1]).unwrap();
        let pos2 = f.emit_order.iter().position(|&x| x == b[2]).unwrap();
        assert!(pos1 < pos2, "header block1 should precede block2: {:?}", f.emit_order);
    }
}
