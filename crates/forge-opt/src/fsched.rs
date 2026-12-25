//! Block scheduling for floating-point division/square-root chains
//! (`fsched`).
//!
//! On Apple cores a ready floating-point operation that is not on the
//! critical path can delay one that is, even with ports idle (uops bind to
//! a port when dispatched). In a block with several divisions or square
//! roots (an unrolled n-body step), the code leading to them is the
//! critical path, and the IR order (one body pair after another) leaves
//! each chain waiting behind the previous pair's updates.
//!
//! Greedy list scheduling of such blocks:
//! * dependences: operands defined in the block, plus the original order
//!   among instructions with side effects or memory accesses; the
//!   terminator stays last;
//! * an instruction is a *head* if it is a division / square root or one
//!   of them uses it (transitively, in the block); ready heads go first,
//!   ties keep the original order;
//! * register pressure: while `CAP` or more values defined in the block are
//!   still waiting for in-block users and no head is ready, only ready
//!   instructions using one of them are picked (when there is one). A ready
//!   head always goes first: the divisions and square roots share one
//!   unit that is not fully pipelined, so every chain that reaches it
//!   late leaves it idle, which costs more than the spills.
//!
//! Lowering follows IR order, so this is the machine order. Measured on
//! nbody (M4): 514M -> ~450M cycles for the same instructions; a cap of
//! 5-6 is best for the instructions that feed no division (larger spills,
//! smaller serializes the chains). Letting heads past the cap: Zen 4
//! 161 -> 137 ms (the fifth square root no longer waits for the first
//! four pairs' updates), M4 unchanged (428M cycles).

use forge_ir::*;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::{OptLevel, PassCtx};

#[derive(Default)]
struct FschedScratch {
    home_block: Vec<Block>,
    home_count: Vec<u32>,
    nuses: Vec<u32>,
    const_def: Vec<Block>,
    const_ncd: Vec<Block>,
    const_list: Vec<(Inst, Block)>,
    fp_heavy: Vec<bool>,
    insts_buf: Vec<Inst>,
}

thread_local! {
    static FSCHED_SCRATCH: std::cell::RefCell<FschedScratch> = std::cell::RefCell::new(FschedScratch::default());
}

fn recycle_scratch(sc: FschedScratch) {
    if sc.home_block.capacity() <= 1 << 16
        && sc.home_count.capacity() <= 1 << 16
        && sc.nuses.capacity() <= 1 << 16
        && sc.const_def.capacity() <= 1 << 16
        && sc.const_ncd.capacity() <= 1 << 16
        && sc.const_list.capacity() <= 1 << 15
        && sc.fp_heavy.capacity() <= 1 << 14
        && sc.insts_buf.capacity() <= 1 << 14
    {
        let _ = FSCHED_SCRATCH.try_with(|s| *s.borrow_mut() = sc);
    }
}

const CAP: usize = 6;
const MAX_INSTS: usize = 2000;

pub(crate) fn expensive(d: &InstData) -> bool {
    matches!(
        d,
        InstData::Binary { op: BinaryOp::Fdiv, .. }
            | InstData::Unary { op: UnaryOp::Sqrt, .. }
            | InstData::VBinary { op: BinaryOp::Fdiv, .. }
            | InstData::VUnary { op: UnaryOp::Sqrt, .. }
    )
}

/// Wave 21.1: widening 64x64 -> 128 multiply (`imul.i128(uext/sext x, uext/sext y)`),
/// which lowers to `mulx`/`mul` (port-1 bound on x86-64) or `mul`+`umulh`/`smulh`.
/// Verified in `wave21_fsched_promote_uext_spill.lean` §1 (T1–T5).
fn widening_mul128(f: &Function, i: Inst) -> bool {
    let InstData::Binary { op: BinaryOp::Imul, args: [a, b] } = *f.inst(i) else {
        return false;
    };
    if f.value_type(f.first_result(i)) != Type::I128 {
        return false;
    }
    let is_ext64 = |v: Value| {
        matches!(
            f.value_inst_data(f.resolve(v)),
            Some(InstData::Unary { op: UnaryOp::Uext | UnaryOp::Sext, arg, .. })
                if f.value_type(f.resolve(*arg)).bits() <= 64
        )
    };
    is_ext64(a) && is_ext64(b)
}

/// Maximum block size for widening `i128` multiply head scheduling (keeps GPR
/// pressure small and avoids spills in huge unrolled crypto blocks).
const MAX_WIDENING_MUL_BLOCK_INSTS: usize = 48;

/// True when `b` is a compact block containing 2..=4 widening `i128` multiplies
/// of which at least two have no in-block dataflow dependency between them.
fn has_independent_widening_muls(f: &Function, b: Block) -> bool {
    let n = f.end_insert_pos(b);
    if !(8..=MAX_WIDENING_MUL_BLOCK_INSTS).contains(&n) {
        return false;
    }
    let insts = &f.block_insts(b)[..n];
    let mut muls: SmallVec<[usize; 4]> = SmallVec::new();
    for (k, &i) in insts.iter().enumerate() {
        if widening_mul128(f, i) {
            if muls.len() == 4 {
                return false;
            }
            muls.push(k);
        }
    }
    if muls.len() < 2 {
        return false;
    }
    let mut pos: FxHashMap<Inst, usize> = FxHashMap::with_capacity_and_hasher(n, Default::default());
    for (k, &i) in insts.iter().enumerate() {
        pos.insert(i, k);
    }
    // Bitmask `anc[k]` holds all in-block ancestors of instruction `k` (`n <= 48 < 64`).
    let mut anc = [0u64; MAX_WIDENING_MUL_BLOCK_INSTS];
    for (k, &i) in insts.iter().enumerate() {
        let mut m = 0u64;
        f.for_each_arg(i, |v| {
            if let Some(d) = f.value_inst(f.resolve(v))
                && let Some(&p) = pos.get(&d)
                && p < k
            {
                m |= (1u64 << p) | anc[p];
            }
        });
        anc[k] = m;
    }
    for (a_idx, &ma) in muls.iter().enumerate() {
        for &mb in &muls[a_idx + 1..] {
            if (anc[mb] & (1u64 << ma)) == 0 && (anc[ma] & (1u64 << mb)) == 0 {
                return true;
            }
        }
    }
    false
}

/// Scalar floating-point arithmetic that [`schedule_recurrence`] reorders.
fn fp_arith(d: &InstData) -> bool {
    matches!(d, InstData::Binary { op: BinaryOp::Fadd | BinaryOp::Fsub | BinaryOp::Fmul, .. })
}

/// Cycles from an instruction's start to its result, roughly (additions and
/// multiplications take three or four cycles on current cores, divisions
/// and square roots over ten). Only the ratios matter.
fn latency(d: &InstData) -> i64 {
    if fp_arith(d) || matches!(d, InstData::VBinary { op: BinaryOp::Fadd | BinaryOp::Fsub | BinaryOp::Fmul, .. }) {
        3
    } else if expensive(d) {
        13
    } else if matches!(d, InstData::Load { .. }) {
        4
    } else {
        1
    }
}

/// Largest loop header [`schedule_recurrence`] looks at.
const MAX_LOOP_INSTS: usize = 64;

/// Shortest recurrence (cycles per iteration) [`schedule_recurrence`]
/// reorders for: two dependent floating-point operations or more.
const MIN_RECURRENCE: i64 = 6;

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    // At O1, only the reordering of the blocks that qualify: the sinking
    // walks every value of every function, for less.
    if cx.level < OptLevel::O2 {
        return schedule_blocks(f);
    }
    let mut sc = FSCHED_SCRATCH.try_with(|s| std::mem::take(&mut *s.borrow_mut())).unwrap_or_default();
    let mut changed = sink_constants(f, &mut sc);
    changed |= sink_increments(f, &mut sc);
    changed |= sink_slack(f);
    changed |= crate::regpress::run(f, cx);
    changed |= schedule_blocks(f);
    recycle_scratch(sc);
    changed
}

/// Minimum critical-path depth (cycles) for [`sink_slack`] to consider a block.
const SINK_SLACK_MIN_MAKESPAN: i64 = 32;
/// Minimum slack (cycles) an instruction must have to be sunk toward its first use.
const SINK_SLACK_MIN_SLACK: i64 = 6;
/// Minimum instruction count in a block for [`sink_slack`].
const SINK_SLACK_MIN_INSTS: usize = 48;

fn sink_slack_candidate(f: &Function, i: Inst) -> bool {
    if f.num_results(i) != 1 {
        return false;
    }
    let ty = f.value_type(f.first_result(i));
    if !ty.is_int() || ty.bits() > 64 {
        return false;
    }
    let d = f.inst(i);
    if !d.is_pure() {
        return false;
    }
    match *d {
        // Keep multi-cycle multiplies in place so their latency remains hidden.
        InstData::Binary { op: BinaryOp::Imul | BinaryOp::Smulhi | BinaryOp::Umulhi, .. } => false,
        InstData::Binary { .. } | InstData::Icmp { .. } | InstData::Select { .. } => true,
        InstData::Unary { op, .. } => op != UnaryOp::NonNull,
        _ => false,
    }
}

fn is_remat_const(f: &Function, v: Value) -> bool {
    matches!(
        f.value_inst_data(v),
        Some(InstData::Iconst { .. } | InstData::Fconst { .. } | InstData::Vconst { .. })
    )
}

/// Sinks high-slack single-cycle integer computations closer to their first
/// in-block use when doing so does not increase live register pressure
/// (`dies_at_k <= 1`).
///
/// In deep serial integer loops (e.g. message-schedule / feeder chains ahead of
/// a long sequential dependency chain), premature clumps of off-critical-path
/// work sit ahead of zero-slack instructions in program order and compete on
/// oldest-first out-of-order schedulers. Sinking only high-slack definitions
/// leaves symmetric parallel chains (zero slack) untouched while interleaving
/// off-critical-path work right where each result is consumed.
fn sink_slack(f: &mut Function) -> bool {
    let any_big = f.layout.iter().any(|&b| {
        let len = f.block_insts(b).len();
        (SINK_SLACK_MIN_INSTS..=MAX_INSTS).contains(&len)
    });
    if !any_big {
        return false;
    }
    let total_uses = f.use_counts();
    let mut changed = false;

    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        let n = f.end_insert_pos(b);
        if !(SINK_SLACK_MIN_INSTS..=MAX_INSTS).contains(&n) {
            continue;
        }
        let orig = f.block_insts(b);
        if orig[..n].iter().any(|&i| matches!(f.inst(i), InstData::LandingPad)) {
            continue;
        }
        // Build index map for instructions in `0..n` and local use counts.
        let mut pos_in_orig: FxHashMap<Inst, usize> = FxHashMap::with_capacity_and_hasher(n, Default::default());
        let mut local_uses: FxHashMap<Value, u32> = FxHashMap::with_capacity_and_hasher(n, Default::default());
        for (k, &i) in orig[..n].iter().enumerate() {
            pos_in_orig.insert(i, k);
        }
        let mut preds: Vec<SmallVec<[usize; 4]>> = vec![SmallVec::new(); n];
        let mut users: Vec<SmallVec<[usize; 4]>> = vec![SmallVec::new(); n];
        for (k, &i) in orig[..n].iter().enumerate() {
            f.for_each_arg(i, |v| {
                let v = f.resolve(v);
                *local_uses.entry(v).or_insert(0) += 1;
                if let Some(d) = f.value_inst(v)
                    && let Some(&p) = pos_in_orig.get(&d)
                    && !preds[k].contains(&p)
                {
                    preds[k].push(p);
                    users[p].push(k);
                }
            });
        }
        // Compute ASAP, height, and slack on the dataflow DAG.
        let mut lat = vec![1i64; n];
        for (k, &i) in orig[..n].iter().enumerate() {
            lat[k] = match *f.inst(i) {
                InstData::Iconst { .. } | InstData::Fconst { .. } | InstData::Vconst { .. } => 0,
                InstData::Binary { op: BinaryOp::Imul | BinaryOp::Smulhi | BinaryOp::Umulhi, .. } => 3,
                InstData::Binary { op: BinaryOp::Sdiv | BinaryOp::Udiv | BinaryOp::Srem | BinaryOp::Urem, .. } => 12,
                InstData::Call { .. } | InstData::CallIndirect { .. } => 12,
                ref d => latency(d),
            };
        }
        let mut asap = vec![0i64; n];
        let mut makespan = 0i64;
        for k in 0..n {
            let mut t = 0i64;
            for &p in &preds[k] {
                t = t.max(asap[p] + lat[p]);
            }
            asap[k] = t;
            makespan = makespan.max(t + lat[k]);
        }
        if makespan < SINK_SLACK_MIN_MAKESPAN {
            continue;
        }
        let mut height = vec![0i64; n];
        for k in (0..n).rev() {
            let mut h = 0i64;
            for &u in &users[k] {
                h = h.max(height[u]);
            }
            height[k] = lat[k] + h;
        }
        let mut is_slack = vec![false; n];
        let mut slack_of: FxHashMap<Inst, i64> = FxHashMap::with_capacity_and_hasher(n, Default::default());
        let mut any_cand = false;
        for (k, &i) in orig[..n].iter().enumerate() {
            let sl = makespan - (asap[k] + height[k]);
            slack_of.insert(i, sl);
            if sink_slack_candidate(f, i) {
                any_cand = true;
                if sl >= SINK_SLACK_MIN_SLACK {
                    is_slack[k] = true;
                }
            }
        }
        if !any_cand {
            continue;
        }

        // Maintain mutable ordering of `0..n`, plus per-Value use lists (insts using v in 0..n).
        let mut order: Vec<Inst> = orig[..n].to_vec();
        let mut cur_pos: FxHashMap<Inst, usize> = order.iter().enumerate().map(|(k, &i)| (i, k)).collect();
        let mut val_users: FxHashMap<Value, SmallVec<[Inst; 4]>> = FxHashMap::with_capacity_and_hasher(n, Default::default());
        for &i in &order {
            f.for_each_arg(i, |v| {
                let v = f.resolve(v);
                let list = val_users.entry(v).or_default();
                if !list.contains(&i) {
                    list.push(i);
                }
            });
        }

        // Find the start index of a contiguous low-slack local operand chain ending at
        // `end_idx` (inclusive) that feeds `consumer`, stopping before any instruction
        // not feeding that chain, any high-slack op, or `stop_at`.
        let low_slack_chain_start = |f: &Function,
                                     order: &[Inst],
                                     cur_pos: &FxHashMap<Inst, usize>,
                                     slack_of: &FxHashMap<Inst, i64>,
                                     consumer: Inst,
                                     end_idx: usize,
                                     exclude: Inst|
         -> usize {
            let mut need: SmallVec<[Inst; 8]> = SmallVec::new();
            f.for_each_arg(consumer, |v| {
                let v = f.resolve(v);
                if let Some(d) = f.value_inst(v)
                    && d != exclude
                    && let Some(&p) = cur_pos.get(&d)
                    && p <= end_idx
                    && slack_of.get(&d).copied().unwrap_or(0) < SINK_SLACK_MIN_SLACK
                    && !need.contains(&d)
                {
                    need.push(d);
                }
            });
            if need.is_empty() {
                return end_idx + 1;
            }
            let mut start = end_idx + 1;
            let min_scan = end_idx.saturating_sub(7);
            for p in (min_scan..=end_idx).rev() {
                let it = order[p];
                if it == exclude
                    || !need.contains(&it)
                    || slack_of.get(&it).copied().unwrap_or(0) >= SINK_SLACK_MIN_SLACK
                {
                    break;
                }
                start = p;
                f.for_each_arg(it, |v| {
                    let v = f.resolve(v);
                    if let Some(d) = f.value_inst(v)
                        && d != exclude
                        && let Some(&dp) = cur_pos.get(&d)
                        && dp < p
                        && slack_of.get(&d).copied().unwrap_or(0) < SINK_SLACK_MIN_SLACK
                        && !need.contains(&d)
                    {
                        need.push(d);
                    }
                });
            }
            start
        };

        let mut block_changed = false;

        // Phase 1: If a high-slack pure op sits immediately between a contiguous
        // low-slack operand chain and their shared binary consumer `u` (e.g. from
        // reassociation emitting early partial sums at the root after a critical
        // leaf), lift it right before that low-slack chain when all of its own
        // operands are already defined earlier. This keeps the critical-path chain
        // contiguous with `u` and lets Phase 2 sink its feeders before the chain.
        let orig_copy: Vec<Inst> = orig[..n].to_vec();
        for (orig_k, &inst) in orig_copy.iter().enumerate() {
            if !is_slack[orig_k] {
                continue;
            }
            let r = f.first_result(inst);
            let k = cur_pos[&inst];
            if k == 0 || k + 1 >= order.len() {
                continue;
            }
            let Some(r_users) = val_users.get(&r) else { continue };
            if r_users.len() != 1 || total_uses[r.index()] != 1 {
                continue;
            }
            let u = r_users[0];
            let pos_u = cur_pos[&u];
            if pos_u != k + 1 || slack_of.get(&u).copied().unwrap_or(0) >= SINK_SLACK_MIN_SLACK {
                continue;
            }
            let chain_start = low_slack_chain_start(f, &order, &cur_pos, &slack_of, u, k - 1, inst);
            if chain_start >= k {
                continue;
            }
            // Verify all in-block operands of `inst` are defined strictly before `chain_start`.
            let mut max_pred = None;
            f.for_each_arg(inst, |v| {
                let v = f.resolve(v);
                if let Some(d) = f.value_inst(v)
                    && let Some(&dp) = cur_pos.get(&d)
                {
                    max_pred = Some(max_pred.map_or(dp, |m: usize| m.max(dp)));
                }
            });
            if max_pred.is_some_and(|mp| mp >= chain_start) {
                continue;
            }
            let moved = order.remove(k);
            debug_assert_eq!(moved, inst);
            order.insert(chain_start, inst);
            for (idx, &it) in order.iter().enumerate().take(k + 1).skip(chain_start) {
                cur_pos.insert(it, idx);
            }
            block_changed = true;
        }

        // Phase 2: Walk backwards over the original instruction list so high-slack
        // feeder chains sink together toward their first in-block use without
        // increasing register pressure (`dies_at_k <= 1`), and single-use pure
        // integer ops whose operands stay live (`dies_at_k == 0`) sink right before
        // their sole consumer (strictly reducing live register pressure by 1).
        for (orig_k, &inst) in orig_copy.iter().enumerate().rev() {
            let high_slack = is_slack[orig_k];
            if !high_slack && !sink_slack_candidate(f, inst) {
                continue;
            }
            let r = f.first_result(inst);
            if !high_slack && total_uses[r.index()] != 1 {
                continue;
            }
            let k = cur_pos[&inst];
            let Some(r_users) = val_users.get(&r) else { continue };
            let Some((first_u_inst, first_u)) = r_users.iter().map(|&u| (u, cur_pos[&u])).min_by_key(|&(_, p)| p) else {
                continue;
            };
            // Do not sink a loop counter / induction step straight into a branch comparison.
            if matches!(f.inst(first_u_inst), InstData::Icmp { .. }) {
                continue;
            }
            if first_u <= k + 2 {
                continue;
            }
            // Check register pressure: count distinct non-constant operands of `inst`
            // whose last use in the function is `inst` (no use after `k` in block, and
            // no use outside `0..n`).
            let mut ops: SmallVec<[Value; 4]> = SmallVec::new();
            f.for_each_arg(inst, |v| {
                let v = f.resolve(v);
                if !is_remat_const(f, v) && !ops.contains(&v) {
                    ops.push(v);
                }
            });
            let mut dies_at_k = 0usize;
            for &op in &ops {
                let ext = total_uses[op.index()] > local_uses.get(&op).copied().unwrap_or(0);
                if ext {
                    continue;
                }
                let has_later = val_users
                    .get(&op)
                    .is_some_and(|us| us.iter().any(|&u| cur_pos[&u] > k));
                if !has_later {
                    dies_at_k += 1;
                }
            }
            let max_dies = if high_slack { 1 } else { 0 };
            if dies_at_k > max_dies {
                continue;
            }
            // Move `inst` from `k` to right before `first_u` (or right before `first_u`'s
            // contiguous low-slack operand chain when sinking a high-slack feeder).
            let mut target = first_u - 1;
            if high_slack && first_u > 0 && slack_of.get(&first_u_inst).copied().unwrap_or(0) < SINK_SLACK_MIN_SLACK {
                let chain_start = low_slack_chain_start(f, &order, &cur_pos, &slack_of, first_u_inst, first_u - 1, inst);
                if chain_start < first_u {
                    if chain_start <= k + 1 {
                        continue;
                    }
                    target = chain_start - 1;
                }
            }
            if target <= k {
                continue;
            }
            let moved = order.remove(k);
            debug_assert_eq!(moved, inst);
            order.insert(target, inst);
            for (idx, &it) in order.iter().enumerate().take(target + 1).skip(k) {
                cur_pos.insert(it, idx);
            }
            block_changed = true;
        }

        if block_changed {
            order.extend_from_slice(&f.blocks[b.index()].insts[n..]);
            f.blocks[b.index()].insts = order;
            changed = true;
        }
    }
    changed
}

/// [`schedule`] on the blocks with divisions or square roots to start
/// early, [`schedule_recurrence`] on the loop headers bound by a
/// floating-point recurrence.
fn schedule_blocks(f: &mut Function) -> bool {
    let mut changed = false;
    let mut incoming: Option<(crate::util::IncomingEdges, FxHashMap<Inst, Block>)> = None;
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        let insts = f.block_insts(b);
        if insts.len() > MAX_INSTS {
            continue;
        }
        if insts.len() >= 8 && insts.iter().filter(|&&i| expensive(f.inst(i))).count() >= 2 {
            changed |= schedule(f, b);
        } else if insts.len() >= 8 && has_independent_widening_muls(f, b) {
            changed |= schedule_with_heads(f, b, widening_mul128, true);
        } else if insts.len() <= MAX_LOOP_INSTS
            && !f.block_params(b).is_empty()
            && insts.iter().filter(|&&i| fp_arith(f.inst(i))).count() >= 3
        {
            let (inc, tb) = incoming.get_or_insert_with(|| {
                let tb: FxHashMap<Inst, Block> = f.layout.iter().filter_map(|&x| Some((f.terminator(x)?, x))).collect();
                (crate::util::incoming_edges(f), tb)
            });
            changed |= schedule_recurrence(f, b, inc, tb);
        }
    }
    changed
}

/// Orders the floating-point arithmetic of a loop header whose iterations
/// are bound by a recurrence through its parameters (Mandelbrot's
/// `zi = 2 * zr * zi + ci; zr = tr - ti + cr; tr = zr * zr; ti = zi * zi`):
/// each operation goes where it starts in the steady state, so the chains
/// that carry a value to the next iteration are not queued behind ones that
/// only end in this one.
///
/// The steady state: with `II` the length of the longest recurrence per
/// iteration (the latencies around a cycle through the back edge, divided
/// by the iterations it spans), an operation starts at the longest path to
/// it, where an edge from an instruction to a user costs the instruction's
/// latency, and an edge through the back edge `II` less. Each maximal run
/// of floating-point arithmetic in the block is reordered by those start
/// times (among equals, an operation using the one just placed first, so a
/// chain stays together, then the original order); everything else stays
/// where it is. Only the order changes, never an operation.
fn schedule_recurrence(f: &mut Function, b: Block, inc: &crate::util::IncomingEdges, tb: &FxHashMap<Inst, Block>) -> bool {
    let Some(term) = f.terminator(b) else { return false };
    // The back edge: from the block itself, or from a block entered only
    // from it.
    let mut back: Option<ValueList> = None;
    for &(t, k) in &inc[b.index()] {
        let is_back = t == term
            || tb.get(&t).is_some_and(|&l| {
                let into = &inc[l.index()];
                !into.is_empty() && into.iter().all(|&(u, _)| u == term)
            });
        if is_back {
            if back.is_some() {
                return false;
            }
            back = Some(crate::util::edge(f, t, k as usize).args);
        }
    }
    let Some(args) = back else { return false };
    let insts: Vec<Inst> = f.block_insts(b).to_vec();
    let n = f.end_insert_pos(b);
    if n == 0 || insts[..n].iter().any(|&i| matches!(f.inst(i), InstData::LandingPad)) {
        return false;
    }
    let pos: FxHashMap<Inst, usize> = insts[..n].iter().enumerate().map(|(k, &i)| (i, k)).collect();
    let params: SmallVec<[Value; 8]> = f.block_params(b).iter().copied().collect();
    let next: SmallVec<[Value; 8]> = f.list(args).iter().map(|&v| f.resolve(v)).collect();
    if next.len() != params.len() {
        return false;
    }
    let lat: Vec<i64> = insts[..n].iter().map(|&i| latency(f.inst(i))).collect();
    let in_block = |v: Value| f.value_inst(v).and_then(|d| pos.get(&d).copied());
    // (from, to, iterations crossed)
    let mut deps: Vec<(usize, usize, i64)> = Vec::new();
    let mut last_effect: Option<usize> = None;
    for (k, &i) in insts[..n].iter().enumerate() {
        f.for_each_arg(i, |v| {
            let v = f.resolve(v);
            if let Some(p) = in_block(v) {
                deps.push((p, k, 0));
            } else if let Some(q) = params.iter().position(|&p| p == v)
                && let Some(p) = in_block(next[q])
            {
                deps.push((p, k, 1));
            }
        });
        if !f.inst(i).is_pure() {
            if let Some(e) = last_effect {
                deps.push((e, k, 0));
            }
            last_effect = Some(k);
        }
    }
    // Earliest starts at `ii` cycles per iteration; `None` when a
    // recurrence needs more.
    let starts = |ii: i64| -> Option<Vec<i64>> {
        let mut t = vec![0i64; n];
        for _ in 0..=n {
            let mut moved = false;
            for &(p, k, d) in &deps {
                let at = t[p] + lat[p] - ii * d;
                if at > t[k] {
                    t[k] = at;
                    moved = true;
                }
            }
            if !moved {
                return Some(t);
            }
        }
        None
    };
    // The longest recurrence: the fewest cycles per iteration that fit.
    let (mut lo, mut hi) = (0i64, lat.iter().sum::<i64>());
    if starts(lo).is_some() {
        return false;
    }
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        if starts(mid).is_some() {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    if hi < MIN_RECURRENCE {
        return false;
    }
    let Some(t) = starts(hi) else { return false };
    let mut order: Vec<usize> = (0..n).collect();
    let mut k = 0;
    while k < n {
        if !fp_arith(f.inst(insts[k])) {
            k += 1;
            continue;
        }
        let s = k;
        while k < n && fp_arith(f.inst(insts[k])) {
            k += 1;
        }
        if k - s < 3 {
            continue;
        }
        let run = s..k;
        let mut placed = vec![false; k - s];
        let mut last: Option<usize> = None;
        for slot in run.clone() {
            let ready = |r: usize| deps.iter().all(|&(p, u, d)| u != r || d != 0 || !run.contains(&p) || placed[p - s]);
            let uses_last = |r: usize| last.is_some_and(|l| deps.iter().any(|&(p, u, d)| p == l && u == r && d == 0));
            let Some(pick) = run.clone().filter(|&r| !placed[r - s] && ready(r)).min_by_key(|&r| (t[r], !uses_last(r), r)) else {
                return false;
            };
            placed[pick - s] = true;
            order[slot] = pick;
            last = Some(pick);
        }
    }
    if order.iter().enumerate().all(|(a, &k)| a == k) {
        return false;
    }
    let mut out: Vec<Inst> = order.iter().map(|&k| insts[k]).collect();
    out.extend_from_slice(&insts[n..]);
    f.blocks[b.index()].insts = out;
    true
}

fn schedule(f: &mut Function, b: Block) -> bool {
    schedule_with_heads(f, b, |f, i| expensive(f.inst(i)), false)
}

fn schedule_with_heads(
    f: &mut Function,
    b: Block,
    is_head: impl Fn(&Function, Inst) -> bool,
    prioritize_param_killers: bool,
) -> bool {
    let insts: Vec<Inst> = f.block_insts(b).to_vec();
    // Keep the invoking call at the end: values defined before it can
    // be needed by cleanup code, even when the call does not use them.
    let n = f.end_insert_pos(b);
    // A landingpad reads the exception pointer from the register the
    // unwinder enters the block with (rax on x86-64, x0 on AArch64): it is
    // the first instruction of its block, and nothing may run before it or
    // it could clobber that register. Cleanup blocks are cold; leave them.
    if insts[..n].iter().any(|&i| matches!(f.inst(i), InstData::LandingPad)) {
        return false;
    }
    let pos: FxHashMap<Inst, usize> = insts.iter().enumerate().map(|(k, &i)| (i, k)).collect();
    // preds / users within the block.
    let mut preds: Vec<SmallVec<[usize; 4]>> = vec![SmallVec::new(); n];
    let mut users: Vec<SmallVec<[usize; 4]>> = vec![SmallVec::new(); n];
    // Values used by the terminator only do not count as pressure.
    let mut used_in_block = vec![0u32; n];
    let mut last_effect: Option<usize> = None;
    for k in 0..n {
        let i = insts[k];
        let mut ops: SmallVec<[Value; 4]> = SmallVec::new();
        f.for_each_arg(i, |v| ops.push(f.resolve(v)));
        for v in ops {
            if let Some(d) = f.value_inst(v)
                && let Some(&p) = pos.get(&d)
                && p < n
                && !preds[k].contains(&p)
            {
                preds[k].push(p);
                users[p].push(k);
                used_in_block[p] += 1;
            }
        }
        if !f.inst(i).is_pure() {
            if let Some(e) = last_effect
                && !preds[k].contains(&e)
            {
                preds[k].push(e);
            }
            last_effect = Some(k);
        }
    }
    // Effects chain: successors of each effect for readiness counting.
    let mut succs: Vec<SmallVec<[usize; 4]>> = vec![SmallVec::new(); n];
    for (k, predecessors) in preds.iter().enumerate() {
        for &p in predecessors {
            succs[p].push(k);
        }
    }
    let mut head = vec![false; n];
    for k in (0..n).rev() {
        head[k] = is_head(f, insts[k]) || users[k].iter().any(|&u| head[u]);
    }
    // Wave 21.1: For widening-multiply loops, a pure non-head instruction with
    // no in-block producers that is the sole in-block user of a block parameter
    // (and does not feed the terminator directly, e.g. `rotl acc, 25` in ahash)
    // is scheduled FIRST (`prio = 2`) so the old loop-carried parameter dies
    // before the widening multiplies allocate their outputs, enabling in-place
    // coalescing with zero back-edge copies.
    let mut prio = vec![0u8; n];
    for k in 0..n {
        if head[k] {
            prio[k] = 1;
        }
    }
    if prioritize_param_killers {
        let params = f.block_params(b);
        if !params.is_empty() {
            let mut param_uses = vec![0u32; params.len()];
            for &i in &insts[..n] {
                f.for_each_arg(i, |v| {
                    let rv = f.resolve(v);
                    if let Some(pi) = params.iter().position(|&p| p == rv) {
                        param_uses[pi] += 1;
                    }
                });
            }
            if let Some(term) = f.terminator(b) {
                f.for_each_arg(term, |v| {
                    let rv = f.resolve(v);
                    if let Some(pi) = params.iter().position(|&p| p == rv) {
                        param_uses[pi] += 1;
                    }
                });
            }
            // Collect instructions feeding the terminator directly (branch cond / cmp).
            let mut term_feeders = vec![false; n];
            if let Some(term) = f.terminator(b) {
                f.for_each_arg(term, |v| {
                    if let Some(d) = f.value_inst(f.resolve(v))
                        && let Some(&idx) = pos.get(&d)
                        && idx < n
                    {
                        term_feeders[idx] = true;
                        for &p in &preds[idx] {
                            term_feeders[p] = true;
                        }
                    }
                });
            }
            for k in 0..n {
                let only_const_preds = preds[k].iter().all(|&p| {
                    f.num_results(insts[p]) == 1 && is_remat_const(f, f.first_result(insts[p]))
                });
                if !head[k] && only_const_preds && !term_feeders[k] && f.inst(insts[k]).is_pure() {
                    let mut kills_unique_param = false;
                    f.for_each_arg(insts[k], |v| {
                        let rv = f.resolve(v);
                        if let Some(pi) = params.iter().position(|&p| p == rv)
                            && param_uses[pi] == 1
                        {
                            kills_unique_param = true;
                        }
                    });
                    if kills_unique_param {
                        prio[k] = 2;
                        for &p in &preds[k] {
                            prio[p] = prio[p].max(2);
                        }
                    }
                }
            }
        }
    }
    let mut npred: Vec<usize> = preds.iter().map(|p| p.len()).collect();
    let mut remaining_users: Vec<u32> = used_in_block.clone();
    let mut ready: Vec<usize> = (0..n).filter(|&k| npred[k] == 0).collect();
    let mut live: usize = 0;
    let mut order: Vec<usize> = Vec::with_capacity(n);
    while !ready.is_empty() {
        let consumes = |k: usize| preds[k].iter().any(|&p| users[p].contains(&k) && remaining_users[p] > 0);
        let restrict = live >= CAP && !ready.iter().any(|&k| prio[k] > 0) && ready.iter().any(|&k| consumes(k));
        let mut best: Option<usize> = None;
        for (ri, &k) in ready.iter().enumerate() {
            if restrict && !consumes(k) {
                continue;
            }
            let better = match best {
                None => true,
                Some(bi) => {
                    let j = ready[bi];
                    (prio[k], std::cmp::Reverse(k)) > (prio[j], std::cmp::Reverse(j))
                }
            };
            if better {
                best = Some(ri);
            }
        }
        let k = ready.swap_remove(best.unwrap());
        order.push(k);
        // Pressure bookkeeping.
        let mut seen: SmallVec<[usize; 4]> = SmallVec::new();
        for &p in &preds[k] {
            if users[p].contains(&k) && !seen.contains(&p) {
                seen.push(p);
                let c = users[p].iter().filter(|&&u| u == k).count() as u32;
                remaining_users[p] -= c.min(remaining_users[p]);
                if remaining_users[p] == 0 {
                    live -= 1;
                }
            }
        }
        if used_in_block[k] > 0 {
            live += 1;
        }
        for &s in &succs[k] {
            npred[s] -= 1;
            if npred[s] == 0 {
                ready.push(s);
            }
        }
    }
    debug_assert_eq!(order.len(), n);
    if order.len() != n || order.iter().enumerate().all(|(a, &k)| a == k) {
        return false;
    }
    let mut out: Vec<Inst> = order.iter().map(|&k| insts[k]).collect();
    out.extend_from_slice(&insts[n..]);
    f.blocks[b.index()].insts = out;
    true
}

/// `q = p + k` moves right after the last use of `p` when every use of `p`
/// is in this block (not its terminator): `p` then dies where `q` is born,
/// so both can share a register (no copy on the back edge) and the backend
/// can fold the add into the access as a post-index (`ldrb w, [x], #1`).
fn sink_increments(f: &mut Function, sc: &mut FschedScratch) -> bool {
    let nv = f.values.len();
    if nv == 0 {
        return false;
    }
    let resolved = crate::util::pipe_operands_resolved(f);
    // Flat value-indexed tables instead of two FxHashMaps.
    sc.home_block.clear();
    sc.home_block.resize(nv, Block::INVALID);
    sc.home_count.clear();
    sc.home_count.resize(nv, 0);
    sc.nuses.clear();
    sc.nuses.resize(nv, 0);
    let mut has_inc_cand = false;
    {
        let home_block = &mut sc.home_block;
        let home_count = &mut sc.home_count;
        let nuses = &mut sc.nuses;
        for &b in &f.layout {
            macro_rules! rec {
                ($v:expr) => {{
                    let idx = if resolved { $v.index() } else { f.resolve($v).index() };
                    nuses[idx] += 1;
                    if home_block[idx] == Block::INVALID {
                        home_block[idx] = b;
                        home_count[idx] = 1;
                    } else if home_block[idx] != b {
                        home_count[idx] = u32::MAX;
                    } else {
                        home_count[idx] = home_count[idx].saturating_add(1);
                    }
                }};
            }
            for &i in f.block_insts(b) {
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
                    | InstData::Splat { arg, .. } => rec!(arg),
                    InstData::Binary { op, args: [x, y] } => {
                        if !has_inc_cand && matches!(op, BinaryOp::Iadd | BinaryOp::Isub) && f.value_type(x) == f.ptr_ty() {
                            has_inc_cand = true;
                        }
                        rec!(x);
                        rec!(y);
                    }
                    InstData::Icmp { args: [a, b2], .. }
                    | InstData::Fcmp { args: [a, b2], .. }
                    | InstData::Overflow { args: [a, b2], .. }
                    | InstData::Store { value: a, addr: b2, .. }
                    | InstData::AtomicStore { value: a, addr: b2, .. } => {
                        rec!(a);
                        rec!(b2);
                    }
                    InstData::Select { cond, args: [a, b2] } => {
                        rec!(cond);
                        rec!(a);
                        rec!(b2);
                    }
                    InstData::Jump { dest } => {
                        for &v in f.list(dest.args) {
                            rec!(v);
                        }
                    }
                    InstData::Brif { cond, then_dest, else_dest } => {
                        rec!(cond);
                        for &v in f.list(then_dest.args) {
                            rec!(v);
                        }
                        for &v in f.list(else_dest.args) {
                            rec!(v);
                        }
                    }
                    InstData::Call { args, .. } | InstData::Return { args } => {
                        for &v in f.list(args) {
                            rec!(v);
                        }
                    }
                    _ => f.for_each_arg(i, |v| rec!(v)),
                }
            }
        }
    }
    if !has_inc_cand {
        return false;
    }
    let home_block = &sc.home_block;
    let home_count = &sc.home_count;
    let nuses = &sc.nuses;
    let insts_buf = &mut sc.insts_buf;
    let mut changed = false;
    let mut moved: rustc_hash::FxHashSet<Inst> = rustc_hash::FxHashSet::default();
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        let mut k = 0;
        while k < f.blocks[b.index()].insts.len() {
            let i = f.blocks[b.index()].insts[k];
            k += 1;
            if !moved.is_empty() && moved.contains(&i) {
                continue;
            }
            let InstData::Binary { op, args: [x, y] } = *f.inst(i) else { continue };
            let (x, y) = (f.resolve(x), f.resolve(y));
            let p = match op {
                BinaryOp::Iadd if crate::util::iconst_of(f, y).is_some() => x,
                BinaryOp::Iadd if crate::util::iconst_of(f, x).is_some() => y,
                BinaryOp::Isub if crate::util::iconst_of(f, y).is_some() => x,
                _ => continue,
            };
            if f.value_type(p) != f.ptr_ty() {
                continue;
            }
            // The pointer and its `nonnull` view.
            let root = match f.value_inst_data(p) {
                Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) => f.resolve(arg),
                _ => p,
            };
            let local = |v: Value| {
                let idx = v.index();
                home_block[idx] == b && home_count[idx] != u32::MAX
            };
            if !local(p) || !local(root) {
                continue;
            }
            let insts = f.block_insts(b);
            let n = insts.len();
            let uses_p = |j: usize| {
                let mut u = false;
                f.for_each_arg(insts[j], |v| {
                    let v = f.resolve(v);
                    u |= v == p || v == root;
                });
                u
            };
            if uses_p(n - 1) {
                continue;
            }
            let pos = k - 1;
            let Some(mut last) = (pos + 1..n - 1).rev().find(|&j| uses_p(j) && !(f.num_results(insts[j]) == 1 && f.first_result(insts[j]) == p)) else { continue };
            // A load whose only use is an extension is emitted there (fused).
            if matches!(f.inst(insts[last]), InstData::Load { .. }) && f.num_results(insts[last]) == 1 {
                let r = f.first_result(insts[last]);
                if nuses[r.index()] == 1
                    && let Some(j) = (last + 1..n - 1).find(|&j| {
                        let mut u = false;
                        f.for_each_arg(insts[j], |v| u |= f.resolve(v) == r);
                        u
                    })
                    && matches!(f.inst(insts[j]), InstData::Unary { op: UnaryOp::Uext | UnaryOp::Sext, .. })
                {
                    last = j;
                }
            }
            // Moving after an invoking call would make the result
            // unavailable on its unwind edge.
            if last >= f.end_insert_pos(b) {
                continue;
            }
            let q = f.first_result(i);
            // `nonnull(q)` views move along; any other use of q before the
            // new place forbids the move.
            let mut group: SmallVec<[usize; 4]> = SmallVec::from_elem(pos, 1);
            let mut vals: SmallVec<[Value; 4]> = SmallVec::from_elem(q, 1);
            let mut blocked = false;
            for (j, &inst) in insts.iter().enumerate().take(last + 1).skip(pos + 1) {
                let mut u = false;
                f.for_each_arg(inst, |v| u |= vals.contains(&f.resolve(v)));
                if !u {
                    continue;
                }
                match *f.inst(inst) {
                    InstData::Unary { op: UnaryOp::NonNull, .. } if j != last => {
                        group.push(j);
                        vals.push(f.first_result(inst));
                    }
                    _ => {
                        blocked = true;
                        break;
                    }
                }
            }
            if blocked {
                continue;
            }
            let target_inst = insts[last];
            insts_buf.clear();
            insts_buf.extend(group.iter().map(|&j| insts[j]));
            let v = &mut f.blocks[b.index()].insts;
            v.retain(|x| !insts_buf.contains(x));
            let at = v.iter().position(|&x| x == target_inst).unwrap() + 1;
            for (o, &m) in insts_buf.iter().enumerate() {
                v.insert(at + o, m);
                moved.insert(m);
            }
            moved.insert(i);
            changed = true;
            k -= 1;
        }
    }
    changed
}

/// Constants move to the nearest common dominator of their uses when that
/// block is not inside a deeper loop: a constant deduplicated into a loop
/// header but used on a rare path (the lexer's `//` and `/*` tests) no
/// longer occupies a register through the loop or gets rematerialized at
/// the header on every iteration.
fn sink_constants(f: &mut Function, sc: &mut FschedScratch) -> bool {
    if f.layout.len() <= 1 || f.values.is_empty() {
        return false;
    }
    let resolved = crate::util::pipe_operands_resolved(f);
    let nv = f.values.len();
    let nb = f.blocks.len();
    sc.const_def.clear();
    sc.const_def.resize(nv, Block::INVALID);
    sc.const_ncd.clear();
    sc.const_ncd.resize(nv, Block::INVALID);
    sc.const_list.clear();
    sc.fp_heavy.clear();
    sc.fp_heavy.resize(nb, false);
    for &b in &f.layout {
        let mut exp_count = 0u32;
        for &i in f.block_insts(b) {
            let d = f.inst(i);
            if matches!(d, InstData::Iconst { .. } | InstData::Fconst { .. }) {
                let r = f.first_result(i);
                sc.const_def[r.index()] = b;
                sc.const_list.push((i, b));
            } else if exp_count < 2 && expensive(d) {
                exp_count += 1;
            }
        }
        if exp_count >= 2 {
            sc.fp_heavy[b.index()] = true;
        }
    }
    if sc.const_list.is_empty() {
        return false;
    }
    let mut dom: Option<std::rc::Rc<crate::util::Analyses>> = None;
    let mut any_candidate = false;
    {
        let const_def = &sc.const_def;
        let const_ncd = &mut sc.const_ncd;
        for &b in &f.layout {
            macro_rules! visit_use {
                ($v:expr) => {{
                    let idx = if resolved { $v.index() } else { f.resolve($v).index() };
                    let def_b = const_def[idx];
                    if def_b.is_valid() {
                        let cur = const_ncd[idx];
                        if cur != def_b {
                            if b == def_b {
                                const_ncd[idx] = def_b;
                            } else if !cur.is_valid() {
                                const_ncd[idx] = b;
                                any_candidate = true;
                            } else if cur != b {
                                let dt = dom.get_or_insert_with(|| crate::util::analyses_dom(f)).dt();
                                if !dt.is_reachable(b) || !dt.is_reachable(cur) {
                                    const_ncd[idx] = def_b;
                                } else {
                                    let mut ncd = cur;
                                    while !dt.dominates(ncd, b) {
                                        match dt.idom(ncd) {
                                            Some(p) => ncd = p,
                                            None => break,
                                        }
                                    }
                                    const_ncd[idx] = ncd;
                                }
                            }
                        }
                    }
                }};
            }
            for &i in f.block_insts(b) {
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
                    | InstData::Splat { arg, .. } => visit_use!(arg),
                    InstData::Binary { args: [a, b2], .. }
                    | InstData::Icmp { args: [a, b2], .. }
                    | InstData::Fcmp { args: [a, b2], .. }
                    | InstData::Overflow { args: [a, b2], .. }
                    | InstData::Store { value: a, addr: b2, .. }
                    | InstData::AtomicStore { value: a, addr: b2, .. } => {
                        visit_use!(a);
                        visit_use!(b2);
                    }
                    InstData::Select { cond, args: [a, b2] } => {
                        visit_use!(cond);
                        visit_use!(a);
                        visit_use!(b2);
                    }
                    InstData::Jump { dest } => {
                        for &v in f.list(dest.args) {
                            visit_use!(v);
                        }
                    }
                    InstData::Brif { cond, then_dest, else_dest } => {
                        visit_use!(cond);
                        for &v in f.list(then_dest.args) {
                            visit_use!(v);
                        }
                        for &v in f.list(else_dest.args) {
                            visit_use!(v);
                        }
                    }
                    InstData::Call { args, .. } | InstData::Return { args } => {
                        for &v in f.list(args) {
                            visit_use!(v);
                        }
                    }
                    _ => f.for_each_arg(i, |v| visit_use!(v)),
                }
            }
        }
    }
    if !any_candidate {
        return false;
    }
    let mut moves: Vec<(Inst, Block, Block)> = Vec::new();
    let mut loops_ana: Option<std::rc::Rc<crate::util::Analyses>> = None;
    let may_loop = crate::util::may_have_loops(f);
    for &(i, b) in &sc.const_list {
        let r = f.first_result(i);
        let ncd = sc.const_ncd[r.index()];
        if !ncd.is_valid() || ncd == b || sc.fp_heavy[b.index()] || sc.fp_heavy[ncd.index()] {
            continue;
        }
        let dt = dom.get_or_insert_with(|| crate::util::analyses_dom(f)).dt();
        if !dt.is_reachable(b) || !dt.is_reachable(ncd) || !dt.dominates(b, ncd) {
            continue;
        }
        if may_loop {
            let li = loops_ana.get_or_insert_with(|| crate::util::analyses_loops(f)).li();
            let inner_ok = match li.block_loop[ncd.index()] {
                None => true,
                Some(l) => {
                    let mut x = Some(l);
                    let mut ok = true;
                    while let Some(y) = x {
                        if !li.loops[y as usize].blocks.contains(&b) {
                            ok = false;
                            break;
                        }
                        x = li.loops[y as usize].parent;
                    }
                    ok
                }
            };
            if !inner_ok {
                continue;
            }
        }
        moves.push((i, b, ncd));
    }
    if moves.is_empty() {
        return false;
    }
    let mut removed = BitSet::new(f.insts.len());
    let mut touched_from = BitSet::new(nb);
    for &(i, from, _) in &moves {
        removed.insert(i.index());
        touched_from.insert(from.index());
    }
    for from_idx in touched_from.iter() {
        f.blocks[from_idx].insts.retain(|x| !removed.contains(x.index()));
    }
    for (i, _, to) in moves {
        // Right before its first use in `to` (or at its end, before the
        // terminator, when only dominated blocks use it).
        let r = f.first_result(i);
        let insts = f.block_insts(to);
        let at = insts
            .iter()
            .position(|&j| {
                let mut u = false;
                f.for_each_arg(j, |v| u |= (if resolved { v } else { f.resolve(v) }) == r);
                u
            })
            .unwrap_or(insts.len() - 1)
            // (Not after an invoking call: the unwind path may use it.)
            .min(f.end_insert_pos(to));
        f.blocks[to.index()].insts.insert(at, i);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_ir::parse::parse_module;

    /// `fsched` at `level` on `@f` of `src`.
    fn sched(src: &str, level: OptLevel) -> Module {
        let mut m = parse_module(src).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        let id = m.decls.func_by_name("f").unwrap();
        let decls = m.decls.clone();
        let cx = PassCtx { decls: &decls, level, attrs: None };
        crate::run_pass("fsched", m.bodies[id.index()].as_mut().unwrap(), &cx);
        forge_ir::verify::verify_module(&m).unwrap();
        m
    }

    /// At O1 the pass only reorders blocks: the loop header bound by
    /// Mandelbrot's recurrence takes the order it takes at O2, and the
    /// constant only the exit uses stays where it is (O2 sinks it there).
    #[test]
    fn o1_orders_a_recurrence_and_sinks_nothing() {
        use forge_interp::{Val, check_refines, run_outcome};
        let src = r#"
func @f(f64, f64, i64) -> f64 export {
block0(cr: f64, ci: f64, k: i64):
  z = fconst.f64 0x0
  n0 = iconst.i32 0
  big = iconst.i64 99
  jump block1(n0, z, z, z, z)
block1(i: i32, tr: f64, ti: f64, zr: f64, zi: f64):
  a = fadd zr, zr
  b = fmul a, zi
  zi2 = fadd b, ci
  c = fsub tr, ti
  zr2 = fadd c, cr
  tr2 = fmul zr2, zr2
  ti2 = fmul zi2, zi2
  one = iconst.i32 1
  i2 = iadd i, one
  lim = iconst.i32 50
  more = icmp slt i2, lim
  brif more, block2, block3
block2:
  s = fadd tr2, ti2
  four = fconst.f64 0x4010000000000000
  inside = fcmp le s, four
  brif inside, block1(i2, tr2, ti2, zr2, zi2), block3
block3:
  r = fadd tr2, ti2
  wide = icmp ugt k, big
  out = select wide, r, cr
  return out
}
"#;
        let orig = parse_module(src).unwrap();
        let (o1, o2) = (sched(src, OptLevel::O1), sched(src, OptLevel::O2));
        let id = orig.decls.func_by_name("f").unwrap();
        let fp_order = |m: &Module| -> Vec<Inst> {
            let f = m.body(id).unwrap();
            f.block_insts(f.layout[1]).iter().copied().filter(|&i| fp_arith(f.inst(i))).collect()
        };
        let o1_text = forge_ir::print::function_to_string(o1.body(id).unwrap(), Some(&o1.decls));
        assert_ne!(fp_order(&o1), fp_order(&orig), "O1 should order the recurrence:\n{o1_text}");
        assert_eq!(fp_order(&o1), fp_order(&o2), "O1 should order the recurrence as O2 does:\n{o1_text}");
        let entry = |m: &Module| m.body(id).unwrap().block_insts(m.body(id).unwrap().layout[0]).to_vec();
        assert_eq!(entry(&o1), entry(&orig), "O1 should sink no constant:\n{o1_text}");
        assert_ne!(entry(&o2), entry(&orig), "O2 sinks the constant the exit uses");
        for args in [[Val::f64(-0.5), Val::f64(0.25), Val::u64(7)], [Val::f64(0.3), Val::f64(0.6), Val::u64(100)], [Val::f64(-2.0), Val::f64(1.0), Val::u64(0)]] {
            check_refines(&run_outcome(&orig, id, &args, 100_000), &run_outcome(&o1, id, &args, 100_000)).unwrap();
        }
    }

    /// The unwinder enters a pad with the exception pointer in a fixed
    /// register that only `landingpad` reads: scheduling may not move an
    /// instruction before it.
    #[test]
    fn keeps_the_landingpad_first_in_a_cleanup_block() {
        let src = r#"
unwind
func @f(f64, f64) -> f64 export {
block0(a: f64, b: f64):
  invoke block1, catch block2
block1:
  return a
block2: cold
  v0 = landingpad
  k = fconst.f64 0x3ff8000000000000
  d1 = fdiv a, b
  d2 = fdiv d1, k
  x = fadd d1, d2
  y = fsub x, k
  z = fadd y, d2
  return z
}
"#;
        let mut m = parse_module(src).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        let id = m.decls.func_by_name("f").unwrap();
        let decls = m.decls.clone();
        let cx = PassCtx { decls: &decls, level: crate::OptLevel::O3, attrs: None };
        let f = m.bodies[id.index()].as_mut().unwrap();
        crate::run_pass("fsched", f, &cx);
        let f = m.body(id).unwrap();
        let pad = f
            .layout
            .iter()
            .copied()
            .find(|&b| f.block_insts(b).iter().any(|&i| matches!(f.inst(i), InstData::LandingPad)))
            .unwrap();
        assert!(
            matches!(f.inst(f.block_insts(pad)[0]), InstData::LandingPad),
            "scheduling moved code before the landingpad:\n{}",
            forge_ir::print::function_to_string(f, Some(&decls))
        );
        forge_ir::verify::verify_function(f, Some(&decls)).unwrap();
    }

    /// On a deep serial integer block (`makespan >= 32`, `len >= 48`),
    /// `sink_slack`:
    /// 1. Lifts a high-slack partial sum past a tight low-slack chain feeding
    ///    the same binary consumer and sinks its high-slack feeder chain right
    ///    before that low-slack chain.
    /// 2. Sinks a single-use pure integer op whose operand remains live
    ///    (`dies_at_k == 0`) right before its sole consumer.
    /// 3. Leaves multi-cycle multiplies (`imul`) in place.
    #[test]
    fn sink_slack_interleaves_feeders_and_sinks_zero_die_single_use() {
        use forge_interp::{Val, check_refines, run_outcome};

        let mut body = String::from(
            "func @f(i32, i32, i32, i32) -> i32 export {\n\
             block0(a: i32, b: i32, c: i32, d: i32):\n\
               k1 = iconst.i32 5\n\
               k2 = iconst.i32 7\n\
               m = imul c, d\n\
               ctr = iadd a, k1\n\
               f0 = bxor c, d\n\
               f1 = iadd f0, k1\n\
               f2 = bxor f1, k2\n",
        );
        // Build a 36-op critical serial chain on `x`, then consume `f2` and `m`
        // after a tight 3-op low-slack chain (`lo0..lo2`) with a zero-die
        // single-use shift (`late_sh`) placed early ahead of its sole use.
        let mut prev = String::from("a");
        for step in 0..36 {
            let next = format!("s{step}");
            if step % 2 == 0 {
                body.push_str(&format!("  {next} = iadd {prev}, b\n"));
            } else {
                body.push_str(&format!("  {next} = bxor {prev}, k1\n"));
            }
            prev = next;
        }
        body.push_str(&format!(
            "  late_sh = ishl {prev}, k1\n\
               lo0 = bxor {prev}, b\n\
               lo1 = band lo0, c\n\
               lo2 = bxor lo1, d\n\
               part = iadd f2, k2\n\
               u1 = iadd part, lo2\n\
               u2 = iadd u1, late_sh\n\
               u3 = iadd u2, m\n\
               u4 = iadd u3, {prev}\n\
               cmp_done = icmp ult ctr, k2\n\
               out = select cmp_done, u4, a\n\
               return out\n\
             }}\n"
        ));

        let orig = parse_module(&body).unwrap();
        let after = sched(&body, OptLevel::O2);
        let id = orig.decls.func_by_name("f").unwrap();
        let f = after.body(id).unwrap();
        let b0 = f.layout[0];
        let insts = f.block_insts(b0);
        let pos = |pred: &dyn Fn(&InstData) -> bool| -> usize {
            insts.iter().position(|&i| pred(f.inst(i))).unwrap()
        };
        let pos_imul = pos(&|d| matches!(d, InstData::Binary { op: BinaryOp::Imul, .. }));
        let pos_ishl = pos(&|d| matches!(d, InstData::Binary { op: BinaryOp::Ishl, .. }));
        let pos_band = pos(&|d| matches!(d, InstData::Binary { op: BinaryOp::Band, .. }));
        // `imul` stays near the top (never sunk).
        assert!(pos_imul < 10, "imul should not be sunk (pos={pos_imul}):\n{f}");
        // `ctr = iadd a, k1` whose first use is `icmp` stays near the top (never sunk into `icmp`).
        let pos_ctr = insts.iter().position(|&i| {
            matches!(f.inst(i), InstData::Binary { op: BinaryOp::Iadd, args } if args[0] == f.block_params(b0)[0] && matches!(crate::util::iconst_of(f, args[1]), Some((_, 5))))
        }).unwrap();
        assert!(pos_ctr < 10, "counter feeding icmp should not be sunk (pos={pos_ctr}):\n{f}");
        // `late_sh` (single-use, dies_at_k == 0 because `s35` is still used by `u4`)
        // sinks past `lo0..lo2` and `u1`, right before `u2`.
        assert!(pos_ishl > pos_band, "zero-die single-use ishl should sink past band:\n{f}");
        // High-slack feeder `f2` and `part` sit right before `lo0..lo2`, NOT at top of block.
        let pos_u1 = insts.len() - 5; // u1, late_sh, u2, u3, u4, return -> check part before band
        let r_band = f.first_result(insts[pos_band]);
        let band_idx = pos_band;
        // `f1 = iadd f0, k1` should have sunk down near `lo0` (well past index 20).
        let pos_f0 = insts.iter().position(|&i| {
            matches!(f.inst(i), InstData::Binary { op: BinaryOp::Bxor, args } if *args == [f.block_params(b0)[2], f.block_params(b0)[3]])
        }).unwrap();
        assert!(pos_f0 > 20 && pos_f0 < band_idx, "high-slack feeder f0 should sink near lo0..lo2 (f0={pos_f0}, band={band_idx}, u1={pos_u1}, r_band={r_band:?}):\n{f}");

        for args in [
            [
                Val::new(Type::I32, 1),
                Val::new(Type::I32, 2),
                Val::new(Type::I32, 3),
                Val::new(Type::I32, 4),
            ],
            [
                Val::new(Type::I32, 0x1234_5678),
                Val::new(Type::I32, 0x9abc_def0),
                Val::new(Type::I32, 0xdead_beef),
                Val::new(Type::I32, 42),
            ],
        ] {
            check_refines(&run_outcome(&orig, id, &args, 10_000), &run_outcome(&after, id, &args, 10_000)).unwrap();
        }
    }

    #[test]
    fn wave21_widening_mul128_heads_scheduled_first() {
        use forge_interp::{Val, check_refines, run_outcome};
        let src = r#"
func @f(i64, i64, i64, i64, i64, i64) -> i64 export {
block0(a1: i64, b1: i64, a2: i64, b2: i64, acc1: i64, acc2: i64):
  c64 = iconst.i128 64
  c25 = iconst.i64 25
  u1 = uext.i128 a1
  v1 = uext.i128 b1
  p1 = imul u1, v1
  lo1 = trunc.i64 p1
  sh1 = ushr p1, c64
  hi1 = trunc.i64 sh1
  t2 = iadd acc2, hi1
  r1 = rotl acc1, c25
  t1 = bxor lo1, r1
  u2 = uext.i128 a2
  v2 = uext.i128 b2
  p2 = imul u2, v2
  lo2 = trunc.i64 p2
  sh2 = ushr p2, c64
  hi2 = trunc.i64 sh2
  out1 = iadd t1, hi2
  r2 = rotl t2, c25
  out2 = bxor lo2, r2
  res = bxor out1, out2
  return res
}
"#;
        let orig = parse_module(src).unwrap();
        let after = sched(src, OptLevel::O2);
        let id = orig.decls.func_by_name("f").unwrap();
        let f = after.body(id).unwrap();
        let insts = f.block_insts(f.layout[0]);
        let mul_positions: Vec<usize> = insts
            .iter()
            .enumerate()
            .filter_map(|(k, &i)| widening_mul128(f, i).then_some(k))
            .collect();
        let rot_positions: Vec<usize> = insts
            .iter()
            .enumerate()
            .filter_map(|(k, &i)| matches!(f.inst(i), InstData::Binary { op: BinaryOp::Rotl, .. }).then_some(k))
            .collect();
        assert_eq!(mul_positions.len(), 2, "expected 2 widening muls:\n{f}");
        assert_eq!(rot_positions.len(), 2, "expected 2 rotls:\n{f}");
        // First rotl kills unique block param `acc1` BEFORE mul1 (enabling in-place coalescing);
        // second independent widening i128 imul runs BEFORE second post-work rotl!
        assert!(
            rot_positions[0] < mul_positions[0],
            "unique param-killing rotl should run before mul1 (rots={rot_positions:?}, muls={mul_positions:?}):\n{f}"
        );
        assert!(
            mul_positions[1] < rot_positions[1],
            "second independent widening i128 imul must be scheduled before post-work rotl2 (muls={mul_positions:?}, rots={rot_positions:?}):\n{f}"
        );
        let args = [
            Val::new(Type::I64, 0x1234_5678_9abc_def1),
            Val::new(Type::I64, 0xfedc_ba98_7654_3213),
            Val::new(Type::I64, 0x0fed_cba9_8765_4321),
            Val::new(Type::I64, 0x1357_9bdf_2468_ace0),
            Val::new(Type::I64, 0xaaaa_bbbb_cccc_dddd),
            Val::new(Type::I64, 0x1111_2222_3333_4444),
        ];
        check_refines(&run_outcome(&orig, id, &args, 10_000), &run_outcome(&after, id, &args, 10_000)).unwrap();

        // Negative: dependent widening multiplies must NOT trigger independent-mul scheduling.
        let dep_src = r#"
func @g(i64, i64, i64) -> i64 export {
block0(a: i64, b: i64, c: i64):
  c64 = iconst.i128 64
  u1 = uext.i128 a
  v1 = uext.i128 b
  p1 = imul u1, v1
  sh1 = ushr p1, c64
  hi1 = trunc.i64 sh1
  u2 = uext.i128 hi1
  v2 = uext.i128 c
  p2 = imul u2, v2
  lo2 = trunc.i64 p2
  return lo2
}
"#;
        let dep_m = parse_module(dep_src).unwrap();
        let dep_id = dep_m.decls.func_by_name("g").unwrap();
        let dep_f = dep_m.body(dep_id).unwrap();
        assert!(!has_independent_widening_muls(dep_f, dep_f.layout[0]));
    }
}
