//! Loop versioning on range checks (`range_version`).
//!
//! ```text
//! p:  jump h(0, s)                       p:  g = n <= len_a - 1 && 1 <= len_a && n <= len_b
//! h(i, q):                                   brif g, h'(0, s), h(0, s)
//!     brif q == s + n, exit, b0          h'(i, q):                (the copy)
//! b0: brif i + 1 < len_a, b1, panic          brif q == s + n, exit, b0'
//! b1: brif i < len_b, b2, panic          b0': jump b1'
//! b2: ...                                b1': jump b2'
//!     jump h(i + 1, q + 1)               b2': ...
//!                                            jump h'(i + 1, q + 1)
//!                                        h(i, q): (the loop as it was)
//! ```
//! A loop that indexes slices with its induction variable, against lengths
//! its own test does not bound (`for (i, c) in s.iter().enumerate() {
//! row[i + 1] = .. row[i] .. }`: the test is on the iterator, the checks on
//! `row`), runs a compare and a branch per index every trip. Each such check is the
//! index `x0 + t` against a bound `len` fixed in the loop, where `t` counts
//! the trips: before the loop, `x0 <= len && n <= len - x0`, with `n` the
//! trips the loop's own test allows, says every check of every trip passes.
//! When it holds, a copy of the loop without the checks runs; otherwise
//! the loop as it was, which fails the same check at the same trip with the
//! same values. Every trip of either copy does what the loop did, so this
//! is the same program; only the branches the guard decided go.
//!
//! The loop qualifies when:
//! * it is an innermost non-cold loop of at most [`MAX_BODY`] instructions
//!   and [`MAX_BLOCKS`] blocks, with no invokes, landing pads, switches, or
//!   indirect calls inside the loop body, and only pure backend intrinsic
//!   calls (`is_pure_backend_intrinsic`, such as SSE4.2 `crc32`);
//! * it has one outside entry edge (not an `invoke`; a `brif` or `switch`
//!   edge is split into a fresh guard block) and one latch;
//! * its header ends with its exit test, with one side out of the loop and
//!   the other in it:
//!   - `NePow2`: `q == e` (or `!=`) for an affine expression `q` moving by
//!     `+/- 2^k` (`k <= MAX_EXIT_SHIFT`, `k < W`) each trip, running trips
//!     `0 .. n` with `n = dist >> k` (guarded on alignment unless statically
//!     aligned via `shift_base` or `always_aligned`); or
//!   - `Ordered`: any of the 8 ordered comparisons (`<`, `<=`, `>`, `>=`,
//!     unsigned or signed, ascending or descending) with constant step
//!     `1 <= s <= MAX_EXIT_STEP`, guarded by the exact no-wrap condition
//!     (`nowrap_spec`) and either weak start (`v0 <= bound` / `v0 >= bound`,
//!     for strict unit-step headers) or trip-0 `Enter`;
//! * at most two exit edges from loop blocks other than the header go
//!   anywhere but to a trap/panic exit (`Trap` or `noreturn` call). Such an
//!   early exit (the match of a search loop or DFA) is cloned with the loop
//!   and never dropped: only checks whose failing side traps are;
//! * each check is a `brif` of an unsigned `x < len` (any of its four
//!   spellings) in a block of the loop other than the header, whose failing
//!   side leaves the loop, with `len` defined before it and `x` an affine
//!   expression of the header's parameters and invariants (of the test's
//!   width `8 <= W <= 64`) moving by constant forward stride `1 <= a < 2^(W-1)`
//!   (`CheckStep::Forward(a)`) or `-1` (`CheckStep::BackwardUnit`) each trip
//!   (with non-pow2 ordered headers additionally requiring `s | a`); checks
//!   statically implied by an unsigned ordered header (`check_implied_by_header`)
//!   and smaller constant-`x0` checks subsumed by a larger constant-`x0` check
//!   with the same `(a, len)` emit no separate runtime guard;
//! * every value of the loop used after it is either behind the failing side
//!   of one of those checks (the panic that reports the index, which the copy
//!   never reaches), or defined in the header and used only in blocks dominated
//!   by the normal exit (forwarded as block parameters across the exit merge;
//!   dynamic and guard-free live-out loops always qualify, while guarded
//!   constant-trip live-out loops below [`MIN_CONST_LIVE_OUT_TRIPS`] are skipped);
//! * the loop is not the scalar tail of a SIMD loop or fully-unrolled vector
//!   body emitted by `loop_vectorize`.
//!
//! Proof: `wave28_affine_range_bce.lean` (`range_version_refines`).
//!
//! The sums are those of [`crate::carry`] (wrapping, at most 64 bits wide,
//! with the parameters' steps from what the latch passes them). Only at
//! `O3`, for loops of at most [`MAX_BODY`] instructions.

use forge_ir::*;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::carry::{Lin, MAX_WALK, lin};
use crate::util::*;

/// Largest loop (instructions of all its blocks) that is copied.
const MAX_BODY: usize = 96;
/// Most blocks in a versioned loop (matches `loop_vectorize`'s chain cap).
const MAX_BLOCKS: usize = 16;
/// Loops versioned per function.
const MAX_LOOPS: usize = 8;
/// Blocks from a use after the loop up to the check that fails into it.
const MAX_CHAIN: usize = 8;
/// Checks versioned per loop.
const MAX_CHECKS: usize = 8;
/// Maximum power-of-two shift for equality exit steps (up to 64-byte element stride).
const MAX_EXIT_SHIFT: u32 = 6;
/// Maximum step magnitude for ordered exit headers (`<`, `<=`, `>`, `>=`).
/// Strictly less than `2^(W-1)` for all integer widths `W >= 8`, so `+s` and `-s`
/// are disjoint modulo `2^W` and `MAX - s` / `MIN + s` never overflow `W` bits.
const MAX_EXIT_STEP: u64 = 64;
/// Minimum statically known trip count required to version a loop whose
/// header values are live-out when a runtime guard is emitted (dynamic-trip
/// loops and loops whose guard is statically true always qualify).
const MIN_CONST_LIVE_OUT_TRIPS: u64 = 4;

/// Whether `b` contains vector memory or arithmetic ops emitted by
/// `loop_vectorize`.
fn has_simd_ops(f: &Function, b: Block) -> bool {
    f.block_insts(b).iter().any(|&i| match *f.inst(i) {
        InstData::Load { ty, .. } => ty.is_vector(),
        InstData::Store { value, .. } => f.value_type(value).is_vector(),
        InstData::VBinary { .. }
        | InstData::VUnary { .. }
        | InstData::VSelect { .. }
        | InstData::Shuffle { .. } => true,
        _ => false,
    })
}

/// Whether `b` belongs to a loop whose own blocks contain SIMD ops and that
/// does not contain `outside`.
fn is_simd_loop_exit_pred(
    f: &Function,
    li: &forge_ir::analysis::LoopInfo,
    b: Block,
    outside: Block,
) -> bool {
    let Some(lp) = li.block_loop[b.index()] else {
        return false;
    };
    !li.loops[lp as usize].blocks.contains(&outside)
        && li.loops[lp as usize]
            .blocks
            .iter()
            .any(|&lb| li.block_loop[lb.index()] == Some(lp) && has_simd_ops(f, lb))
}

/// Whether `b` is an exit block of a SIMD loop (a SIMD self-loop emitted by
/// `loop_vectorize`, a `runroll`-cloned SIMD loop, or a merge of their exits,
/// possibly through one jump bridge).
fn is_simd_exit(
    f: &Function,
    cfg: &forge_ir::analysis::Cfg,
    li: &forge_ir::analysis::LoopInfo,
    b: Block,
    depth: usize,
) -> bool {
    let preds = cfg.preds(b);
    if preds.is_empty() {
        return false;
    }
    preds.iter().all(|&p| {
        if p == b {
            return false;
        }
        if is_simd_loop_exit_pred(f, li, p, b) {
            return true;
        }
        depth > 0
            && matches!(f.terminator(p).map(|t| f.inst(t)), Some(InstData::Jump { dest }) if dest.block == b)
            && is_simd_exit(f, cfg, li, p, depth - 1)
    })
}

/// Whether `b` is a straight-line SIMD body (such as a fully-unrolled vector
/// loop) or a single-predecessor jump bridge from one.
fn is_simd_straight_body(f: &Function, cfg: &forge_ir::analysis::Cfg, mut b: Block) -> bool {
    for _ in 0..2 {
        if has_simd_ops(f, b) {
            return true;
        }
        let &[p] = cfg.preds(b) else { return false };
        if p == b
            || !matches!(f.terminator(p).map(|t| f.inst(t)), Some(InstData::Jump { dest }) if dest.block == b)
        {
            return false;
        }
        b = p;
    }
    false
}

/// Whether `ph` is the preheader of a vectorized loop's scalar tail/epilogue
/// emitted by `loop_vectorize` (directly after a SIMD loop, behind a `licm`
/// merge preheader, after a `runroll`-cloned SIMD loop, or after a
/// fully-unrolled straight-line SIMD body).
pub(crate) fn is_vector_tail(
    f: &Function,
    cfg: &forge_ir::analysis::Cfg,
    dt: &forge_ir::analysis::DomTree,
    li: &forge_ir::analysis::LoopInfo,
    ph: Block,
    entry_args: &[Value],
) -> bool {
    if is_simd_exit(f, cfg, li, ph, 1) {
        return true;
    }
    let preds = cfg.preds(ph);
    if preds.len() < 2 {
        return false;
    }
    let ph_is_jump = matches!(f.terminator(ph).map(|t| f.inst(t)), Some(InstData::Jump { .. }));
    let forwards_ph_param =
        entry_args.iter().any(|&a| matches!(f.value_def(f.resolve(a)), ValueDef::Param(b, _) if b == ph));
    preds.iter().any(|&p| {
        if (ph_is_jump || forwards_ph_param) && is_simd_exit(f, cfg, li, p, 1) {
            return true;
        }
        if !forwards_ph_param {
            return false;
        }
        if is_simd_loop_exit_pred(f, li, p, ph) && preds.iter().any(|&q| q != p && dt.dominates(q, p)) {
            return true;
        }
        ph_is_jump
            && matches!(f.terminator(p).map(|t| f.inst(t)), Some(InstData::Jump { dest }) if dest.block == ph)
            && is_simd_straight_body(f, cfg, p)
    })
}

/// Statically known trip count of the loop when all header bounds fold to
/// constants and any no-wrap / alignment guard holds statically.
fn constant_trips(f: &Function, ty: Type, exit: &ExitKind) -> Option<u64> {
    let eval_const = |l: &Lin| -> Option<u128> {
        let mut raw = u128::from(l.k);
        for &(v, c) in &l.terms {
            let (_, bits) = iconst_of(f, v)?;
            raw = raw.wrapping_add(bits.wrapping_mul(u128::from(c)));
        }
        Some(mask(ty, raw))
    };
    match exit {
        ExitKind::NePow2 { dist, step_shift } => {
            let d = eval_const(dist)? as u64;
            let step_mask = (1u64 << *step_shift) - 1;
            if (d & step_mask) != 0 {
                return None;
            }
            Some(d >> *step_shift)
        }
        ExitKind::Ordered { dir, signed, inclusive, v0, bound, step } => {
            if nowrap_truth(f, ty, *dir, *signed, *inclusive, *bound, *step) != Some(true) {
                return None;
            }
            let v0_bits = eval_const(v0)?;
            let (_, b_bits) = iconst_of(f, *bound)?;
            let cc = enter_cc(*dir, *signed, *inclusive);
            if !crate::fold::icmp(cc, ty, v0_bits, b_bits) {
                return Some(0);
            }
            let diff = match dir {
                OrderedDir::Asc => mask(ty, b_bits.wrapping_sub(v0_bits)),
                OrderedDir::Desc => mask(ty, v0_bits.wrapping_sub(b_bits)),
            };
            let d = if *inclusive { diff } else { diff - 1 };
            Some((d / u128::from(*step) + 1) as u64)
        }
    }
}

/// If `dd` (mod `ty`'s width) is `+2^sh` or `-2^sh` with `sh <= max_shift`
/// and `sh < ty.bits()`, returns `(sh, is_positive)`.
fn pow2_step(ty: Type, dd: u64, max_shift: u32) -> Option<(u32, bool)> {
    let bits = ty.bits();
    let m = mask(ty, u128::from(dd)) as u64;
    if m != 0 && m.is_power_of_two() {
        let sh = m.trailing_zeros();
        if sh <= max_shift && sh < bits {
            return Some((sh, true));
        }
    }
    let neg = mask(ty, u128::from(dd.wrapping_neg())) as u64;
    if neg != 0 && neg.is_power_of_two() {
        let sh = neg.trailing_zeros();
        if sh <= max_shift && sh < bits {
            return Some((sh, false));
        }
    }
    None
}

/// Extracts a constant step magnitude `1 <= s <= MAX_EXIT_STEP` from `dx`
/// (`expect_pos == true` for `+s`, `false` for `-s`) on widths `8 <= W <= 64`.
fn ordered_step(ty: Type, dx: u64, expect_pos: bool) -> Option<u64> {
    let bits = ty.bits();
    if !(8..=64).contains(&bits) {
        return None;
    }
    let raw = if expect_pos { dx } else { dx.wrapping_neg() };
    let m = mask(ty, u128::from(raw)) as u64;
    (1..=MAX_EXIT_STEP).contains(&m).then_some(m)
}

/// Classifies a check index step `dx` (mod `ty`'s width `8 <= W <= 64`):
/// * `1 <= m < 2^(W-1)` -> `CheckStep::Forward(m)` (affine positive constant stride);
/// * `m == 2^W - 1` (`-1 mod 2^W`) -> `CheckStep::BackwardUnit`;
/// * `0` or any other negative/high-bit stride -> `None`.
///
/// Matches `wave28_affine_range_bce.lean`: `fitsCheckStep`.
fn classify_check_step(ty: Type, dx: u64) -> Option<CheckStep> {
    let bits = ty.bits();
    if !(8..=64).contains(&bits) {
        return None;
    }
    let m = mask(ty, u128::from(dx)) as u64;
    let half = 1u64 << (bits - 1);
    if m >= 1 && m < half {
        Some(CheckStep::Forward(m))
    } else if mask(ty, u128::from(dx.wrapping_neg())) == 1 {
        Some(CheckStep::BackwardUnit)
    } else {
        None
    }
}

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    if !may_have_loops(f) {
        return false;
    }
    if cx.level == crate::OptLevel::O2 && f.opt_size != OptSize::None {
        return false;
    }
    let (max_body, max_loops) = if cx.level <= crate::OptLevel::O2 {
        (48, 4)
    } else {
        (MAX_BODY, MAX_LOOPS)
    };
    let mut done: SmallVec<[Block; 8]> = SmallVec::new();
    let mut changed = false;
    for _ in 0..max_loops {
        let Some(c) = pick(f, cx.decls, &done, max_body) else { break };
        done.push(c.header);
        let copy = version(f, &c);
        done.push(copy);
        changed = true;
    }
    changed
}

/// Whether `b` (or a short unconditional-jump / `invoke` normal-edge chain
/// from `b`) unconditionally traps or calls a `noreturn` function (e.g. a
/// slice bounds-check panic under either `panic=abort` or `panic=unwind`).
fn is_trap_exit(f: &Function, decls: &ModuleDecls, mut b: Block) -> bool {
    for _ in 0..4 {
        let insts = f.block_insts(b);
        for &i in insts {
            match *f.inst(i) {
                InstData::Trap { .. } => return true,
                InstData::Call { callee, .. } if decls.func(callee).noreturn => return true,
                _ => {}
            }
        }
        let Some(&last) = insts.last() else { return false };
        let next = match *f.inst(last) {
            InstData::Jump { dest } => dest.block,
            InstData::Invoke { normal, .. } => normal.block,
            _ => return false,
        };
        if next == b {
            return false;
        }
        b = next;
    }
    false
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum CheckStep {
    /// Forward by constant `a` per trip (`1 <= a < 2^(W-1)`).
    Forward(u64),
    /// Backward by `1` per trip (`x0 - t`).
    BackwardUnit,
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum OrderedDir {
    /// `v(t) < bound` or `v(t) <= bound` with `v(t) = (v0 + t * step) mod 2^W`.
    Asc,
    /// `v(t) > bound` or `v(t) >= bound` with `v(t) = (v0 - t * step) mod 2^W`.
    Desc,
}

enum ExitKind {
    /// `d(t) != 0` with `d(t) = (d0 + t * (+/- 2^step_shift)) mod 2^W`.
    NePow2 { dist: Lin, step_shift: u32 },
    /// Ordered header test (`<`, `<=`, `>`, `>=`, unsigned or signed) with
    /// invariant `bound` and constant step magnitude `1 <= step <= MAX_EXIT_STEP`.
    /// Matches `wave28_affine_range_bce.lean`: `HeaderKind`.
    Ordered {
        dir: OrderedDir,
        signed: bool,
        inclusive: bool,
        v0: Lin,
        bound: Value,
        step: u64,
    },
}

struct Check {
    /// The block the check ends.
    block: Block,
    /// The edge taken when the index is in range.
    keep: usize,
    /// Type of the checked index and length (`ty`, or `Type::I64` when peeling
    /// `UnaryOp::Uext(I32 -> I64)` on an unsigned ascending no-wrap `I32` header).
    check_ty: Type,
    /// Non-zero when `check_ty == Type::I64`, `ty == Type::I32`, and `v0` is
    /// dynamic: `version()` adds `uext_coef * uext.i64(v0)` to `x0` in `guard_blk`.
    uext_coef: u64,
    /// The index on the first trip (excluding dynamic `uext_coef * uext.i64(v0)`).
    x0: Lin,
    /// How the index advances per trip.
    step: CheckStep,
    len: Value,
}

struct Candidate {
    header: Block,
    blocks: Vec<Block>,
    /// The single outside entry edge into the loop: `(terminator, edge_idx)`.
    entry: (Inst, usize),
    /// Normal exit block and which edge of `header`'s terminator leaves to it.
    out: Block,
    exit_edge: usize,
    /// Whether `out` has `header` as its sole predecessor (so live-out params attach directly to `out`).
    out_sole_pred: bool,
    /// Values defined in `header` used directly after the normal exit (not behind a failing check),
    /// paired with their outside user blocks dominated by `out`.
    live_outs: SmallVec<[(Value, SmallVec<[Block; 2]>); 4]>,
    ty: Type,
    exit: ExitKind,
    checks: SmallVec<[Check; 4]>,
}

/// `x` on trip `t` of the loop with header `h`, as `x0 + t * dx`: the
/// header's parameters, by their values on the way in (`entry`) and their
/// steps; every other term must be defined before the loop.
fn at_trip(
    f: &Function,
    x: &Lin,
    h: Block,
    entry: &[Value],
    steps: &[Option<u64>],
    invariant: &impl Fn(Value) -> bool,
) -> Option<(Lin, u64)> {
    let mut x0 = Lin { terms: SmallVec::new(), k: x.k };
    let mut dx = 0u64;
    for &(v, c) in &x.terms {
        match f.value_def(v) {
            ValueDef::Param(b, k) if b == h => {
                let step = (*steps.get(k as usize)?)?;
                let mut budget = MAX_WALK;
                x0.add_scaled(&lin(f, *entry.get(k as usize)?, &mut budget)?, c)?;
                dx = dx.wrapping_add(step.wrapping_mul(c));
            }
            _ if invariant(v) => x0.add_scaled(&Lin::atom(v), c)?,
            _ => return None,
        }
    }
    Some((x0.sorted(), dx))
}

fn value_lin(f: &Function, v: Value) -> Option<Lin> {
    let mut budget = MAX_WALK;
    Some(lin(f, v, &mut budget)?.sorted())
}

fn pick(f: &Function, decls: &ModuleDecls, done: &[Block], max_body: usize) -> Option<Candidate> {
    let ana = analyses_loops(f);
    let (cfg, dt, li) = (&ana.cfg, ana.dt(), ana.li());
    let mut iblock: Option<Vec<Block>> = None;
    let mut users: Option<Vec<SmallVec<[Block; 2]>>> = None;
    let mut in_loop = BitSet::new(f.blocks.len());
    'loops: for (idx, l) in li.loops.iter().enumerate().rev() {
        let h = l.header;
        if done.contains(&h) || l.blocks.len() > MAX_BLOCKS {
            continue;
        }
        // Only version innermost loops: outer loops containing inner loops
        // (such as DFA / search drivers) bloat code with no vectorization payoff.
        if li.loops.iter().any(|other| other.parent == Some(idx as u32)) {
            continue;
        }
        let size: usize = l.blocks.iter().map(|&b| f.block_insts(b).len()).sum();
        if size > max_body {
            continue;
        }
        in_loop.clear();
        for &b in &l.blocks {
            if f.blocks[b.index()].cold || li.block_loop[b.index()] != Some(idx as u32) {
                continue 'loops;
            }
            in_loop.insert(b.index());
            // Refuse invokes/landing pads (cannot be cloned safely) and
            // calls/switches (state-machine / search loops that will not
            // vectorize and regress I-cache when cloned). Pure register-to-register
            // backend intrinsics (such as SSE4.2 `crc32_*`) have no memory or
            // control effects and are allowed.
            if f.block_insts(b).iter().any(|&i| match *f.inst(i) {
                InstData::LandingPad
                | InstData::Invoke { .. }
                | InstData::Switch { .. }
                | InstData::CallIndirect { .. } => true,
                InstData::Call { callee, .. } => !is_pure_backend_intrinsic(decls.func(callee)),
                _ => false,
            }) {
                continue 'loops;
            }
        }
        // One outside entry edge (not an invoke) and one latch.
        let (mut ph, mut latch) = (None, None);
        for &p in cfg.preds(h) {
            if !dt.is_reachable(p) {
                continue 'loops;
            }
            let slot = if in_loop.contains(p.index()) { &mut latch } else { &mut ph };
            if slot.replace(p).is_some_and(|q| q != p) {
                continue 'loops;
            }
        }
        let (Some(ph), Some(latch)) = (ph, latch) else { continue };
        let Some(et) = f.terminator(ph) else { continue };
        if matches!(*f.inst(et), InstData::Invoke { .. }) {
            continue;
        }
        let entry_edges: SmallVec<[usize; 2]> = (0..num_edges(f, et)).filter(|&e| edge(f, et, e).block == h).collect();
        let [ee] = entry_edges[..] else { continue };
        let dest = edge(f, et, ee);
        let entry_args: SmallVec<[Value; 8]> = f.list(dest.args).iter().copied().collect();
        if is_vector_tail(f, cfg, dt, li, ph, &entry_args) {
            continue;
        }
        let Some(lt) = f.terminator(latch) else { continue };
        let back: SmallVec<[usize; 2]> = (0..num_edges(f, lt)).filter(|&e| edge(f, lt, e).block == h).collect();
        let [be] = back[..] else { continue };
        // The exit test: the trips the body runs (checked before building
        // `inst_blocks` and computing linear steps).
        let Some(ht) = f.terminator(h) else { continue };
        let InstData::Brif { cond, then_dest, else_dest } = *f.inst(ht) else { continue };
        let (body_on_true, out) = match (in_loop.contains(then_dest.block.index()), in_loop.contains(else_dest.block.index())) {
            (true, false) => (true, else_dest.block),
            (false, true) => (false, then_dest.block),
            _ => continue,
        };
        if out == h {
            continue;
        }
        let Some(&InstData::Icmp { cc, args: [a, b] }) = f.value_inst_data(cond) else { continue };
        let ty = f.value_type(a);
        if !ty.is_int() || ty.bits() < 8 || ty.bits() > 64 || f.value_type(b) != ty {
            continue;
        }
        // Range checks must live in a loop block other than the header.
        // Allow up to 2 non-trapping early exits (`<= 2`); outside SSA safety
        // is verified below and guard failure always falls back to the original
        // unversioned loop (never traps eagerly; Wave 32 `partial_range_version_exact`).
        let mut body_trap_brifs = 0usize;
        let mut body_early_exits = 0usize;
        for &bb in &l.blocks {
            if bb == h {
                continue;
            }
            let Some(t) = f.terminator(bb) else { continue 'loops };
            let mut trap_exits = 0usize;
            for e in 0..num_edges(f, t) {
                let target = edge(f, t, e).block;
                if !in_loop.contains(target.index()) {
                    if is_trap_exit(f, decls, target) {
                        trap_exits += 1;
                    } else {
                        body_early_exits += 1;
                        if body_early_exits > 2 {
                            continue 'loops;
                        }
                    }
                }
            }
            if matches!(*f.inst(t), InstData::Brif { .. }) && trap_exits > 0 {
                body_trap_brifs += 1;
            }
        }
        if body_trap_brifs == 0 {
            continue;
        }
        let latch_args: SmallVec<[Value; 8]> = f.list(edge(f, lt, be).args).iter().copied().collect();
        let iblock = iblock.get_or_insert_with(|| inst_blocks(f));
        let invariant = |v: Value| match f.value_def(v) {
            ValueDef::Param(b, _) => !in_loop.contains(b.index()) && dt.dominates(b, ph),
            ValueDef::Result(i, _) => iblock
                .get(i.index())
                .is_some_and(|&b| b.is_valid() && !in_loop.contains(b.index()) && dt.dominates(b, ph)),
            ValueDef::Alias(_) => false,
        };
        // Each parameter's step: what the latch passes it, less itself.
        let steps: SmallVec<[Option<u64>; 8]> = f
            .block_params(h)
            .iter()
            .zip(&latch_args)
            .map(|(&q, &a)| {
                let mut d = value_lin(f, a)?;
                d.add_scaled(&Lin::atom(q), u64::MAX)?;
                d.terms.is_empty().then_some(d.k)
            })
            .collect();
        // The condition that keeps the body running.
        let cc = if body_on_true { cc } else { cc.inverse() };
        let trip = |v: &Lin| at_trip(f, v, h, &entry_args, &steps, &invariant);
        let mut hdr_uext_iv: Option<Value> = None;
        let exit = match cc {
            IntCC::Ne => {
                let Some(mut d) = value_lin(f, a) else { continue };
                let Some(lb) = value_lin(f, b) else { continue };
                if d.add_scaled(&lb, u64::MAX).is_none() {
                    continue;
                }
                let Some((d0, dd)) = trip(&d.sorted()) else { continue };
                let Some((sh, pos)) = pow2_step(ty, dd, MAX_EXIT_SHIFT) else { continue };
                // `d0 + t * dd == 0 (mod 2^W)` first at `t = dist >> sh`
                // provided `dist & ((1 << sh) - 1) == 0`.
                let dist = if pos { d0.scaled(u64::MAX).sorted() } else { d0 };
                ExitKind::NePow2 { dist, step_shift: sh }
            }
            IntCC::Ult | IntCC::Ule | IntCC::Ugt | IntCC::Uge | IntCC::Slt | IntCC::Sle | IntCC::Sgt | IntCC::Sge => {
                let signed = matches!(cc, IntCC::Slt | IntCC::Sle | IntCC::Sgt | IntCC::Sge);
                let inclusive = matches!(cc, IntCC::Ule | IntCC::Uge | IntCC::Sle | IntCC::Sge);
                let (lo_v, hi_v) = if matches!(cc, IntCC::Ult | IntCC::Ule | IntCC::Slt | IntCC::Sle) {
                    (f.resolve(a), f.resolve(b))
                } else {
                    (f.resolve(b), f.resolve(a))
                };
                // Try ascending (`lo(t) = v0 + t*step <(=) hi_inv`) first, then
                // descending (`hi(t) = v0 - t*step >(=) lo_inv`).
                let asc = (invariant(hi_v) || iconst_of(f, hi_v).is_some())
                    .then(|| value_lin(f, lo_v).and_then(|x| trip(&x)))
                    .flatten()
                    .and_then(|(v0, dx)| ordered_step(ty, dx, true).map(|step| (OrderedDir::Asc, v0, hi_v, step)));
                let desc = || {
                    (invariant(lo_v) || iconst_of(f, lo_v).is_some())
                        .then(|| value_lin(f, hi_v).and_then(|x| trip(&x)))
                        .flatten()
                        .and_then(|(v0, dx)| ordered_step(ty, dx, false).map(|step| (OrderedDir::Desc, v0, lo_v, step)))
                };
                let Some((dir, v0, bound, step)) = asc.or_else(desc) else { continue };
                if ty == Type::I32 && !signed && dir == OrderedDir::Asc {
                    hdr_uext_iv = Some(lo_v);
                }
                // Reject headers whose no-wrap guard or start condition is statically false.
                if nowrap_truth(f, ty, dir, signed, inclusive, bound, step) == Some(false) {
                    continue;
                }
                if !inclusive && step == 1 {
                    if weak_start_truth(f, ty, dir, signed, &v0, bound) == Some(false) {
                        continue;
                    }
                } else if enter_truth(f, ty, dir, signed, inclusive, &v0, bound) == Some(false) {
                    continue;
                }
                // Ensure `|bound - v0|` fits within `Lin::MAX_TERMS` before committing.
                let b_lin = if let Some((_, bits)) = iconst_of(f, bound) {
                    Lin { terms: SmallVec::new(), k: bits as u64 }
                } else {
                    Lin::atom(bound)
                };
                let mut diff_check = match dir {
                    OrderedDir::Asc => {
                        let mut d = b_lin;
                        if d.add_scaled(&v0, u64::MAX).is_none() {
                            continue;
                        }
                        d
                    }
                    OrderedDir::Desc => {
                        let mut d = v0.clone();
                        if d.add_scaled(&b_lin, u64::MAX).is_none() {
                            continue;
                        }
                        d
                    }
                };
                let _ = &mut diff_check;
                ExitKind::Ordered { dir, signed, inclusive, v0, bound, step }
            }
            _ => continue,
        };
        // The checks.
        let mut checks: SmallVec<[Check; 4]> = SmallVec::new();
        for &bb in &l.blocks {
            if bb == h {
                continue;
            }
            let Some(t) = f.terminator(bb) else { continue };
            let InstData::Brif { cond, then_dest, else_dest } = *f.inst(t) else { continue };
            let Some(&InstData::Icmp { cc, args: [p, q] }) = f.value_inst_data(cond) else { continue };
            let (x, len, keep) = match cc {
                IntCC::Ult => (p, q, 0),
                IntCC::Ugt => (q, p, 0),
                IntCC::Uge => (p, q, 1),
                IntCC::Ule => (q, p, 1),
                _ => continue,
            };
            let (kept, failed) = if keep == 0 { (then_dest.block, else_dest.block) } else { (else_dest.block, then_dest.block) };
            if !in_loop.contains(kept.index()) || in_loop.contains(failed.index()) || kept == failed {
                continue;
            }
            // Only treat genuine trap/panic exits as hoistable bounds checks
            // (never eliminate a non-trapping early-exit branch!).
            if !is_trap_exit(f, decls, failed) {
                continue;
            }
            let len = f.resolve(len);
            let check_ty = f.value_type(x);
            if f.value_type(len) != check_ty || !invariant(len) {
                continue;
            }
            let (x0, step, uext_coef) = if check_ty == ty {
                let Some((x0, dx)) = value_lin(f, x).and_then(|x| trip(&x)) else { continue };
                let Some(step) = classify_check_step(ty, dx) else { continue };
                (x0, step, 0u64)
            } else if ty == Type::I32
                && check_ty == Type::I64
                && let Some(lo_v) = hdr_uext_iv
                && let ExitKind::Ordered { dir: OrderedDir::Asc, signed: false, v0, step: hdr_step, .. } = &exit
            {
                // Widened `u32 -> usize` loop counter: peel `UnaryOp::Uext(I32 -> I64)`
                // on the unsigned ascending no-wrap header counter (`uext32_affine_guard_sound`).
                let Some(xl) = value_lin(f, x) else { continue };
                let mut x0_base = Lin { terms: SmallVec::new(), k: xl.k };
                let mut uext_c = 0u64;
                let mut valid = true;
                for &(v, c) in &xl.terms {
                    if let Some(&InstData::Unary { op: UnaryOp::Uext, arg, ty: Type::I64 }) = f.value_inst_data(v)
                        && f.resolve(arg) == lo_v
                        && f.value_type(lo_v) == Type::I32
                    {
                        uext_c = uext_c.wrapping_add(c);
                    } else if invariant(v) && f.value_type(v) == Type::I64 {
                        if x0_base.add_scaled(&Lin::atom(v), c).is_none() {
                            valid = false;
                            break;
                        }
                    } else {
                        valid = false;
                        break;
                    }
                }
                if !valid || uext_c == 0 {
                    continue;
                }
                let v0_const = v0.terms.is_empty().then(|| mask(Type::I32, u128::from(v0.k)) as u64);
                let v0_is_zero = v0_const == Some(0);
                let (step, dyn_uext_c) = if uext_c < (1u64 << 31) {
                    let Some(dx64) = uext_c.checked_mul(*hdr_step) else { continue };
                    let Some(st) = classify_check_step(Type::I64, dx64) else { continue };
                    if let Some(k0) = v0_const {
                        if !v0_is_zero {
                            if !x0_base.terms.is_empty() || x0_base.k >= (1u64 << 63) {
                                continue;
                            }
                            let Some(added) = uext_c.checked_mul(k0).and_then(|off| x0_base.k.checked_add(off)) else {
                                continue;
                            };
                            x0_base.k = added;
                        }
                        (st, 0u64)
                    } else {
                        // Dynamic `v0`: require constant `x0_base < 2^63` so `x0_base + uext_c * uext64(v0) < 2^64`.
                        if !x0_base.terms.is_empty() || x0_base.k >= (1u64 << 63) {
                            continue;
                        }
                        (st, uext_c)
                    }
                } else if v0_is_zero && uext_c == u64::MAX && *hdr_step == 1 {
                    (CheckStep::BackwardUnit, 0u64)
                } else {
                    continue;
                };
                (x0_base.sorted(), step, dyn_uext_c)
            } else {
                continue;
            };
            if checks.len() == MAX_CHECKS {
                break;
            }
            checks.push(Check { block: bb, keep, check_ty, uext_coef, x0, step, len });
        }
        if checks.is_empty() {
            continue;
        }
        // For non-power-of-two ordered header steps, every check not statically
        // implied by the header must have a forward stride divisible by `step`
        // so the guard stays division-free (`a * (D / step) <= (a / step) * D`).
        if let ExitKind::Ordered { step, .. } = &exit
            && !step.is_power_of_two()
            && checks.iter().any(|ch| {
                !check_implied_by_header(f, ty, &exit, ch)
                    && !matches!(ch.step, CheckStep::Forward(a) if a % *step == 0)
            })
        {
            continue;
        }
        // What the guard computes is made of values of the matching type.
        let typed_as = |l: &Lin, t: Type| l.terms.iter().all(|&(v, _)| f.value_type(v) == t);
        let exit_typed = match &exit {
            ExitKind::NePow2 { dist, .. } => typed_as(dist, ty),
            ExitKind::Ordered { v0, .. } => typed_as(v0, ty),
        };
        if !exit_typed || !checks.iter().all(|c| typed_as(&c.x0, c.check_ty)) {
            continue;
        }
        // Values of the loop used after it: either behind the failing side of
        // a check (which the copy drops), or defined in the header and used
        // only in blocks dominated by the normal exit (forwarded via block
        // params on the exit merge).
        let users = users.get_or_insert_with(|| outside_users(f));
        let in_header = |v: Value| match f.value_def(v) {
            ValueDef::Param(b, _) => b == h,
            ValueDef::Result(i, _) => iblock.get(i.index()).copied() == Some(h),
            ValueDef::Alias(_) => false,
        };
        let out_preds = cfg.preds(out);
        let out_sole_pred = out_preds == [h];
        let out_dominated_by_h =
            out_sole_pred || out_preds.iter().all(|&p| p == h || (dt.is_reachable(p) && dt.dominates(out, p)));
        let behind_check = |u: Block| -> bool {
            let mut cur = u;
            for _ in 0..MAX_CHAIN {
                let [p] = cfg.preds(cur) else { return false };
                if in_loop.contains(p.index()) {
                    return checks.iter().any(|c| {
                        c.block == *p
                            && f.terminator(*p)
                                .is_some_and(|t| edge(f, t, 1 - c.keep).block == cur && edge(f, t, c.keep).block != cur)
                    });
                }
                cur = *p;
            }
            false
        };
        let mut live_outs: SmallVec<[(Value, SmallVec<[Block; 2]>); 4]> = SmallVec::new();
        for &bb in &l.blocks {
            let params = f.block_params(bb).iter().copied();
            let results = f.block_insts(bb).iter().flat_map(|&i| f.inst_results(i));
            for v in params.chain(results) {
                let mut out_users: SmallVec<[Block; 2]> = SmallVec::new();
                for &u in users.get(v.index()).map_or(&[][..], |u| &u[..]) {
                    if in_loop.contains(u.index()) || behind_check(u) {
                        continue;
                    }
                    if in_header(v) && out_dominated_by_h && dt.dominates(out, u) {
                        out_users.push(u);
                        continue;
                    }
                    continue 'loops;
                }
                if !out_users.is_empty() {
                    live_outs.push((v, out_users));
                }
            }
        }
        // Live-out header forwarding versions loops that `loop_vectorize`
        // declined (such as affine/stepped slice reductions and `crc32c`).
        // Unconditionally proven loops (zero guard overhead, original loop dies)
        // and dynamic-trip loops always qualify; only tiny constant-trip loops
        // that require a runtime guard are skipped.
        let trivial_guard = matches!(
            &exit,
            ExitKind::Ordered { dir, signed, inclusive, bound, step, .. }
                if nowrap_truth(f, ty, *dir, *signed, *inclusive, *bound, *step) == Some(true)
        ) && checks.iter().all(|ch| check_implied_by_header(f, ty, &exit, ch));
        // Partial affine bounds-check hoisting (`partial_range_version_exact`):
        // allow leaving non-affine checks intact in the cloned loop when either
        // all trap checks are hoisted, the guard is trivial, at least 2 affine
        // checks are eliminated, or the loop is compact with no live-outs.
        let partial_ok = checks.len() == body_trap_brifs
            || trivial_guard
            || checks.len() >= 2
            || (size <= 48 && live_outs.is_empty());
        if !partial_ok {
            continue;
        }
        if !live_outs.is_empty()
            && !trivial_guard
            && constant_trips(f, ty, &exit).is_some_and(|n| n < MIN_CONST_LIVE_OUT_TRIPS)
        {
            continue;
        }
        let exit_edge = if body_on_true { 1 } else { 0 };
        return Some(Candidate {
            header: h,
            blocks: l.blocks.clone(),
            entry: (et, ee),
            out,
            exit_edge,
            out_sole_pred,
            live_outs,
            ty,
            exit,
            checks,
        });
    }
    None
}

/// The blocks that use each value (by the value's index, aliases
/// resolved), each once: one walk of the function for every loop
/// [`pick`] looks at.
fn outside_users(f: &Function) -> Vec<SmallVec<[Block; 2]>> {
    let mut users: Vec<SmallVec<[Block; 2]>> = vec![SmallVec::new(); f.values.len()];
    for &u in &f.layout {
        for &i in f.block_insts(u) {
            f.for_each_arg(i, |v| {
                let us = &mut users[f.resolve(v).index()];
                if us.last() != Some(&u) {
                    us.push(u);
                }
            });
        }
    }
    users
}

/// Header comparison condition (`v0 <cc> bound`) that enters the body on trip 0.
fn enter_cc(dir: OrderedDir, signed: bool, inclusive: bool) -> IntCC {
    match (dir, signed, inclusive) {
        (OrderedDir::Asc, false, false) => IntCC::Ult,
        (OrderedDir::Asc, false, true) => IntCC::Ule,
        (OrderedDir::Asc, true, false) => IntCC::Slt,
        (OrderedDir::Asc, true, true) => IntCC::Sle,
        (OrderedDir::Desc, false, false) => IntCC::Ugt,
        (OrderedDir::Desc, false, true) => IntCC::Uge,
        (OrderedDir::Desc, true, false) => IntCC::Sgt,
        (OrderedDir::Desc, true, true) => IntCC::Sge,
    }
}

/// No-wrap guard `(cc, limit_bits)` on `bound` for an ordered header so that
/// stepping past the final trip cannot wrap around `2^W` (unsigned) or
/// `SMIN`/`SMAX` (signed). `None` when `step == 1 && !inclusive` (tautological).
/// Matches `wave28_affine_range_bce.lean`: `orderedNowrapGuard`.
fn nowrap_spec(ty: Type, dir: OrderedDir, signed: bool, inclusive: bool, step: u64) -> Option<(IntCC, u128)> {
    let adj = if inclusive { u128::from(step) } else { u128::from(step - 1) };
    if adj == 0 {
        return None;
    }
    let bits = ty.bits();
    match (dir, signed) {
        (OrderedDir::Asc, false) => {
            let umax = mask(ty, u128::MAX);
            Some((IntCC::Ule, mask(ty, umax - adj)))
        }
        (OrderedDir::Asc, true) => {
            let smax = (1i128 << (bits - 1)) - 1;
            Some((IntCC::Sle, mask(ty, (smax - adj as i128) as u128)))
        }
        (OrderedDir::Desc, false) => Some((IntCC::Uge, mask(ty, adj))),
        (OrderedDir::Desc, true) => {
            let smin = -(1i128 << (bits - 1));
            Some((IntCC::Sge, mask(ty, (smin + adj as i128) as u128)))
        }
    }
}

/// Constant-folded truth value of the ordered no-wrap guard on `bound`.
fn nowrap_truth(
    f: &Function,
    ty: Type,
    dir: OrderedDir,
    signed: bool,
    inclusive: bool,
    bound: Value,
    step: u64,
) -> Option<bool> {
    let Some((cc, lim)) = nowrap_spec(ty, dir, signed, inclusive, step) else {
        return Some(true);
    };
    let (_, b_bits) = iconst_of(f, bound)?;
    Some(crate::fold::icmp(cc, ty, b_bits, lim))
}

/// Constant-folded truth value of the weak start guard (`v0 <= bound` for `Asc`,
/// `v0 >= bound` for `Desc`) used by unit-step strict ordered headers.
fn weak_start_truth(
    f: &Function,
    ty: Type,
    dir: OrderedDir,
    signed: bool,
    v0: &Lin,
    bound: Value,
) -> Option<bool> {
    let cc = enter_cc(dir, signed, true);
    let v0_c = v0.terms.is_empty().then(|| mask(ty, u128::from(v0.k)));
    let b_c = iconst_of(f, bound).map(|(_, bits)| bits);
    if let (Some(a), Some(b)) = (v0_c, b_c) {
        return Some(crate::fold::icmp(cc, ty, a, b));
    }
    let full = mask(ty, u128::MAX);
    let smin = -(1i128 << (ty.bits() - 1));
    let smax = (1i128 << (ty.bits() - 1)) - 1;
    let taut = match (dir, signed) {
        (OrderedDir::Asc, false) => v0_c == Some(0) || b_c == Some(full),
        (OrderedDir::Asc, true) => {
            v0_c.is_some_and(|a| sext(ty, a) == smin) || b_c.is_some_and(|b| sext(ty, b) == smax)
        }
        (OrderedDir::Desc, false) => b_c == Some(0) || v0_c == Some(full),
        (OrderedDir::Desc, true) => {
            b_c.is_some_and(|b| sext(ty, b) == smin) || v0_c.is_some_and(|a| sext(ty, a) == smax)
        }
    };
    taut.then_some(true)
}

/// Constant-folded truth value of the trip-0 entry condition `enter_cc(v0, bound)`.
fn enter_truth(
    f: &Function,
    ty: Type,
    dir: OrderedDir,
    signed: bool,
    inclusive: bool,
    v0: &Lin,
    bound: Value,
) -> Option<bool> {
    if inclusive {
        return weak_start_truth(f, ty, dir, signed, v0, bound);
    }
    let cc = enter_cc(dir, signed, false);
    let v0_c = v0.terms.is_empty().then(|| mask(ty, u128::from(v0.k)));
    let b_c = iconst_of(f, bound).map(|(_, bits)| bits);
    if let (Some(a), Some(b)) = (v0_c, b_c) {
        return Some(crate::fold::icmp(cc, ty, a, b));
    }
    let full = mask(ty, u128::MAX);
    let smin = -(1i128 << (ty.bits() - 1));
    let smax = (1i128 << (ty.bits() - 1)) - 1;
    let impossible = match (dir, signed) {
        (OrderedDir::Asc, false) => v0_c == Some(full) || b_c == Some(0),
        (OrderedDir::Asc, true) => {
            v0_c.is_some_and(|a| sext(ty, a) == smax) || b_c.is_some_and(|b| sext(ty, b) == smin)
        }
        (OrderedDir::Desc, false) => v0_c == Some(0) || b_c == Some(full),
        (OrderedDir::Desc, true) => {
            v0_c.is_some_and(|a| sext(ty, a) == smin) || b_c.is_some_and(|b| sext(ty, b) == smax)
        }
    };
    impossible.then_some(false)
}

/// Whether `ch` (`x0 + a * t <u len`) is statically implied on every executed
/// trip whenever the header's `NoWrap` guard holds (on 0-trip inputs no check
/// runs, and on `>= 1`-trip inputs `Enter && NoWrap` proves `x0 + a * t < len`).
/// Matches `wave28_affine_range_bce.lean`: `ordered_header_implies_check`.
fn check_implied_by_header(f: &Function, ty: Type, exit: &ExitKind, ch: &Check) -> bool {
    if ch.check_ty != ty {
        return false;
    }
    let ExitKind::Ordered { dir, signed: false, inclusive, v0, bound, step } = exit else {
        return false;
    };
    let CheckStep::Forward(a) = ch.step else {
        return false;
    };
    if a != *step || !ch.x0.terms.is_empty() {
        return false;
    }
    let c = mask(ty, u128::from(ch.x0.k));
    match dir {
        OrderedDir::Asc => {
            if *bound != ch.len || !v0.terms.is_empty() {
                return false;
            }
            let k0 = mask(ty, u128::from(v0.k));
            if *inclusive { c < k0 } else { c <= k0 }
        }
        OrderedDir::Desc => {
            if *v0 != Lin::atom(ch.len) {
                return false;
            }
            let Some((_, k_lo)) = iconst_of(f, *bound) else {
                return false;
            };
            if *inclusive { c < k_lo } else { c <= k_lo }
        }
    }
}

/// If `dist` is exactly `base << shift` and that shift cannot lose any
/// bits of `base` (so `(base << shift) >>u shift == base`), returns
/// `base`: the step count is then `base` itself.
fn shift_base(f: &Function, ty: Type, dist: &Lin, shift: u32) -> Option<Value> {
    if shift == 0 || shift >= ty.bits() || mask(ty, u128::from(dist.k)) != 0 || dist.terms.len() != 1 {
        return None;
    }
    let (base, coef) = dist.terms[0];
    if mask(ty, u128::from(coef)) != (1u128 << shift) {
        return None;
    }
    let full = mask(ty, u128::MAX);
    (crate::instcombine::umax_of(f, base, 0) <= full >> shift).then_some(base)
}

/// Emits `l` (of type `ty`) at the end of `b`.
fn emit_lin(f: &mut Function, b: Block, l: &Lin, ty: Type) -> Value {
    let emit = |f: &mut Function, d: InstData| {
        let (i, v) = make1(f, d, ty);
        f.append_inst(b, i);
        v
    };
    let neg1 = mask(ty, u128::from(u64::MAX));
    let mut acc: Option<Value> = None;
    let mut subs: SmallVec<[Value; 4]> = SmallVec::new();
    for &(v, c) in &l.terms {
        let cm = mask(ty, u128::from(c));
        if cm == 0 {
            continue;
        }
        if cm == neg1 {
            subs.push(v);
            continue;
        }
        let term = if cm == 1 {
            v
        } else if cm.is_power_of_two() && cm.trailing_zeros() < ty.bits() {
            let sh = emit(f, const_data(ty, u128::from(cm.trailing_zeros())).expect("integer constant"));
            emit(f, InstData::Binary { op: BinaryOp::Ishl, args: [v, sh] })
        } else {
            let k = emit(f, const_data(ty, cm).expect("integer constant"));
            emit(f, InstData::Binary { op: BinaryOp::Imul, args: [v, k] })
        };
        acc = Some(match acc {
            None => term,
            Some(a) => emit(f, InstData::Binary { op: BinaryOp::Iadd, args: [a, term] }),
        });
    }
    let k = mask(ty, u128::from(l.k));
    if k != 0 {
        let kv = emit(f, const_data(ty, k).expect("integer constant"));
        acc = Some(match acc {
            None => kv,
            Some(a) => emit(f, InstData::Binary { op: BinaryOp::Iadd, args: [a, kv] }),
        });
    }
    for v in subs {
        acc = Some(match acc {
            None => emit(f, InstData::Unary { op: UnaryOp::Ineg, ty, arg: v }),
            Some(a) => emit(f, InstData::Binary { op: BinaryOp::Isub, args: [a, v] }),
        });
    }
    acc.unwrap_or_else(|| emit(f, const_data(ty, 0).expect("integer constant")))
}

fn version(f: &mut Function, c: &Candidate) -> Block {
    let (bmap, vmap) = crate::tagsplit::clone_blocks_mapped(f, &c.blocks);
    let copy = bmap[&c.header];
    // Forward header values used directly after the normal exit through
    // block parameters on the exit merge (preserving dominance now that
    // both `c.header` and `copy` exit to `c.out`).
    if !c.live_outs.is_empty() {
        let ht = f.terminator(c.header).expect("header has exit terminator");
        let ct = f.terminator(copy).expect("cloned header has exit terminator");
        let mut orig_args: SmallVec<[Value; 8]> = f.list(edge(f, ht, c.exit_edge).args).iter().copied().collect();
        let mut copy_args: SmallVec<[Value; 8]> = f.list(edge(f, ct, c.exit_edge).args).iter().copied().collect();
        let mut merged_params: SmallVec<[Value; 4]> = SmallVec::with_capacity(c.live_outs.len());
        if c.out_sole_pred {
            for &(v, _) in &c.live_outs {
                merged_params.push(f.append_block_param(c.out, f.value_type(v)));
                orig_args.push(v);
                copy_args.push(vmap[&v]);
            }
            let orig_list = f.make_list(&orig_args);
            let copy_list = f.make_list(&copy_args);
            edge_mut(f, ht, c.exit_edge).args = orig_list;
            edge_mut(f, ct, c.exit_edge).args = copy_list;
        } else {
            let join = f.create_block();
            let mut forward_params: SmallVec<[Value; 4]> = SmallVec::with_capacity(orig_args.len());
            for &a in &orig_args {
                forward_params.push(f.append_block_param(join, f.value_type(a)));
            }
            for &(v, _) in &c.live_outs {
                merged_params.push(f.append_block_param(join, f.value_type(v)));
                orig_args.push(v);
                copy_args.push(vmap[&v]);
            }
            let to_out = f.block_call(c.out, &forward_params);
            let j = f.make_inst(InstData::Jump { dest: to_out }, &[]);
            f.append_inst(join, j);
            let pos = f.layout.iter().position(|&b| b == c.out).unwrap();
            f.layout.insert(pos, join);
            *edge_mut(f, ht, c.exit_edge) = f.block_call(join, &orig_args);
            *edge_mut(f, ct, c.exit_edge) = f.block_call(join, &copy_args);
        }
        if f.has_aliases() {
            resolve_aliases(f);
        }
        for ((v, out_users), p_v) in c.live_outs.iter().zip(merged_params) {
            for &u in out_users {
                let n = f.block_insts(u).len();
                for idx in 0..n {
                    let inst = f.block_insts(u)[idx];
                    f.map_args(inst, |a| if a == *v { p_v } else { a });
                }
            }
        }
    }
    // In the copy, every check passes.
    for ch in &c.checks {
        let t = f.terminator(bmap[&ch.block]).expect("a check ends its block");
        let dest = edge(f, t, ch.keep);
        *f.inst_mut(t) = InstData::Jump { dest };
    }
    // Collapse check-eliminated unconditional jump chains inside the cloned
    // body right away so downstream passes (`carry_store`, `slp`, `bump`)
    // see one body block instead of artificial split boundaries.
    let mut cloned: SmallVec<[Block; 16]> = c.blocks.iter().map(|b| bmap[b]).collect();
    loop {
        let mut merged_any = false;
        let mut idx = 0;
        while idx < cloned.len() {
            let b = cloned[idx];
            let next_b = match f.terminator(b).map(|t| *f.inst(t)) {
                Some(InstData::Jump { dest })
                    if dest.block != b
                        && dest.block != copy
                        && f.list(dest.args).is_empty()
                        && f.block_params(dest.block).is_empty()
                        && cloned.contains(&dest.block) =>
                {
                    let dst = dest.block;
                    let mut preds = 0usize;
                    for &cb in &cloned {
                        if let Some(ct) = f.terminator(cb) {
                            for e in 0..num_edges(f, ct) {
                                if edge(f, ct, e).block == dst {
                                    preds += 1;
                                }
                            }
                        }
                    }
                    (preds == 1).then_some(dst)
                }
                _ => None,
            };
            if let Some(dst) = next_b {
                f.blocks[b.index()].insts.pop();
                let moved = std::mem::take(&mut f.blocks[dst.index()].insts);
                f.blocks[b.index()].insts.extend(moved);
                if let Some(pos) = f.layout.iter().position(|&x| x == dst) {
                    f.layout.remove(pos);
                }
                if let Some(pos) = cloned.iter().position(|&x| x == dst) {
                    cloned.remove(pos);
                    if pos < idx {
                        idx -= 1;
                    }
                }
                merged_any = true;
            } else {
                idx += 1;
            }
        }
        if !merged_any {
            break;
        }
    }
    // Emit the guard in the preheader when it is a plain jump, or split the
    // single entry edge from a branch/switch into a fresh guard block.
    let (et, ee) = c.entry;
    let dest = edge(f, et, ee);
    let guard_blk = if matches!(*f.inst(et), InstData::Jump { .. }) {
        let ph = {
            let blocks = inst_blocks(f);
            blocks[et.index()]
        };
        f.blocks[ph.index()].insts.pop();
        ph
    } else {
        let gb = f.create_block();
        let empty = f.make_list(&[]);
        *edge_mut(f, et, ee) = BlockCall { block: gb, args: empty };
        let pos = f.layout.iter().position(|&b| b == c.header).unwrap();
        f.layout.insert(pos, gb);
        gb
    };
    let ty = c.ty;
    let emit = |f: &mut Function, d: InstData, t: Type| {
        let (i, v) = make1(f, d, t);
        f.append_inst(guard_blk, i);
        v
    };
    let mut ok: Option<Value> = None;
    let mut and = |f: &mut Function, x: Value| match iconst_of(f, x).map(|(_, bits)| bits) {
        Some(0) => ok = Some(x),
        Some(_) => {}
        None => {
            if ok.is_some_and(|o| iconst_of(f, o).is_some_and(|(_, bits)| bits == 0)) {
                return;
            }
            ok = Some(match ok {
                None => x,
                Some(o) => emit(f, InstData::Binary { op: BinaryOp::Band, args: [o, x] }, Type::I8),
            });
        }
    };
    // Filter out checks statically implied by an unsigned ordered header, and
    // subsume smaller constant-offset forward checks sharing `(check_ty, uext_coef, a, len)`.
    let mut active_indices: SmallVec<[usize; 8]> = (0..c.checks.len())
        .filter(|&i| !check_implied_by_header(f, ty, &c.exit, &c.checks[i]))
        .collect();
    active_indices.retain(|&mut i| {
        let ci = &c.checks[i];
        let CheckStep::Forward(ai) = ci.step else {
            return true;
        };
        if !ci.x0.terms.is_empty() {
            return true;
        }
        let ki = mask(ci.check_ty, u128::from(ci.x0.k));
        !c.checks.iter().enumerate().any(|(j, cj)| {
            j != i
                && !check_implied_by_header(f, ty, &c.exit, cj)
                && cj.check_ty == ci.check_ty
                && cj.uext_coef == ci.uext_coef
                && cj.step == CheckStep::Forward(ai)
                && cj.len == ci.len
                && cj.x0.terms.is_empty()
                && {
                    let kj = mask(cj.check_ty, u128::from(cj.x0.k));
                    kj > ki || (kj == ki && j > i)
                }
        })
    });

    // Helper: emit a check guard given `bound_trips` (already widened to `check_ty`
    // when `check_ty == Type::I64 && ty == Type::I32`) for `x0 + eff_step * t <u len`
    // across `0 <= t <= bound_trips`.
    // Matches `wave28_affine_range_bce.lean` and Wave 32 `uext32_affine_guard_sound`.
    let mut one_vals: SmallVec<[(Type, Value); 2]> = SmallVec::new();
    let get_one = |f: &mut Function, one_vals: &mut SmallVec<[(Type, Value); 2]>, t: Type| -> Value {
        if let Some(&(_, v)) = one_vals.iter().find(|&&(ot, _)| ot == t) {
            v
        } else {
            let v = emit(f, const_data(t, 1).expect("integer constant"), t);
            one_vals.push((t, v));
            v
        }
    };
    let mut mul_cache: SmallVec<[(Value, u64, Value); 4]> = SmallVec::new();
    let emit_tlast_check = |f: &mut Function,
                            check_ty: Type,
                            bound_trips: Value,
                            x0_lin: &Lin,
                            eff_step: CheckStep,
                            len: Value,
                            one_vals: &mut SmallVec<[(Type, Value); 2]>,
                            mul_cache: &mut SmallVec<[(Value, u64, Value); 4]>,
                            and: &mut dyn FnMut(&mut Function, Value)| {
        let umax = mask(check_ty, u128::MAX);
        let x0_const = x0_lin.terms.is_empty().then(|| mask(check_ty, u128::from(x0_lin.k)));
        match eff_step {
            CheckStep::Forward(1) => {
                if x0_const == Some(0) {
                    let fits = emit(f, InstData::Icmp { cc: IntCC::Ult, args: [bound_trips, len] }, Type::I8);
                    and(f, fits);
                } else {
                    let x0 = emit_lin(f, guard_blk, x0_lin, check_ty);
                    let in0 = emit(f, InstData::Icmp { cc: IntCC::Ult, args: [x0, len] }, Type::I8);
                    and(f, in0);
                    let one = get_one(f, one_vals, check_ty);
                    let len_m1 = emit(f, InstData::Binary { op: BinaryOp::Isub, args: [len, one] }, check_ty);
                    let room = emit(f, InstData::Binary { op: BinaryOp::Isub, args: [len_m1, x0] }, check_ty);
                    let fits = emit(f, InstData::Icmp { cc: IntCC::Ule, args: [bound_trips, room] }, Type::I8);
                    and(f, fits);
                }
            }
            CheckStep::Forward(a) if a.is_power_of_two() => {
                let k = a.trailing_zeros();
                let x0 = emit_lin(f, guard_blk, x0_lin, check_ty);
                let in0 = emit(f, InstData::Icmp { cc: IntCC::Ult, args: [x0, len] }, Type::I8);
                and(f, in0);
                let one = get_one(f, one_vals, check_ty);
                let len_m1 = emit(f, InstData::Binary { op: BinaryOp::Isub, args: [len, one] }, check_ty);
                let room = if x0_const == Some(0) {
                    len_m1
                } else {
                    emit(f, InstData::Binary { op: BinaryOp::Isub, args: [len_m1, x0] }, check_ty)
                };
                let sh = emit(f, const_data(check_ty, u128::from(k)).expect("integer constant"), check_ty);
                let max_steps = emit(f, InstData::Binary { op: BinaryOp::Ushr, args: [room, sh] }, check_ty);
                let fits = emit(f, InstData::Icmp { cc: IntCC::Ule, args: [bound_trips, max_steps] }, Type::I8);
                and(f, fits);
            }
            CheckStep::Forward(a) => {
                // Constant non-power-of-two affine stride `a > 1` (e.g. `3*i + c`):
                // * constant `x0 = c`: `t_last <= (UMAX - c) / a && (a * t_last + c) < len`;
                // * general `x0`: `t_last <= UMAX / a && x0 < len && a * t_last <= (len - 1) - x0`.
                let prod = if let Some(&(_, _, p)) = mul_cache.iter().find(|&&(bt, k, _)| bt == bound_trips && k == a) {
                    p
                } else {
                    let av = emit(f, const_data(check_ty, u128::from(a)).expect("integer constant"), check_ty);
                    let p = emit(f, InstData::Binary { op: BinaryOp::Imul, args: [bound_trips, av] }, check_ty);
                    mul_cache.push((bound_trips, a, p));
                    p
                };
                if let Some(c_bits) = x0_const {
                    let lim = (umax - c_bits) / u128::from(a);
                    let lim_v = emit(f, const_data(check_ty, lim).expect("integer constant"), check_ty);
                    let no_ov = emit(f, InstData::Icmp { cc: IntCC::Ule, args: [bound_trips, lim_v] }, Type::I8);
                    and(f, no_ov);
                    let last = if c_bits == 0 {
                        prod
                    } else {
                        let cv = emit(f, const_data(check_ty, c_bits).expect("integer constant"), check_ty);
                        emit(f, InstData::Binary { op: BinaryOp::Iadd, args: [prod, cv] }, check_ty)
                    };
                    let in_b = emit(f, InstData::Icmp { cc: IntCC::Ult, args: [last, len] }, Type::I8);
                    and(f, in_b);
                } else {
                    let lim = umax / u128::from(a);
                    let lim_v = emit(f, const_data(check_ty, lim).expect("integer constant"), check_ty);
                    let no_ov = emit(f, InstData::Icmp { cc: IntCC::Ule, args: [bound_trips, lim_v] }, Type::I8);
                    and(f, no_ov);
                    let x0 = emit_lin(f, guard_blk, x0_lin, check_ty);
                    let in0 = emit(f, InstData::Icmp { cc: IntCC::Ult, args: [x0, len] }, Type::I8);
                    and(f, in0);
                    let one = get_one(f, one_vals, check_ty);
                    let len_m1 = emit(f, InstData::Binary { op: BinaryOp::Isub, args: [len, one] }, check_ty);
                    let room = emit(f, InstData::Binary { op: BinaryOp::Isub, args: [len_m1, x0] }, check_ty);
                    let fits = emit(f, InstData::Icmp { cc: IntCC::Ule, args: [prod, room] }, Type::I8);
                    and(f, fits);
                }
            }
            CheckStep::BackwardUnit => {
                let x0 = emit_lin(f, guard_blk, x0_lin, check_ty);
                let in0 = emit(f, InstData::Icmp { cc: IntCC::Ult, args: [x0, len] }, Type::I8);
                and(f, in0);
                let no_underflow = emit(f, InstData::Icmp { cc: IntCC::Ule, args: [bound_trips, x0] }, Type::I8);
                and(f, no_underflow);
            }
        }
    };

    let bound_value = |f: &mut Function, bound: Value| -> Value {
        if let Some((_, bits)) = iconst_of(f, bound) {
            emit(f, const_data(ty, bits).expect("integer constant"), ty)
        } else {
            bound
        }
    };

    match &c.exit {
        ExitKind::NePow2 { dist, step_shift } => {
            let folded_n = shift_base(f, ty, dist, *step_shift);
            let emitted_dist = folded_n.is_none().then(|| emit_lin(f, guard_blk, dist, ty));
            let n = if let Some(base) = folded_n {
                base
            } else {
                let dist_v = emitted_dist.expect("distance emitted when not folded");
                if *step_shift == 0 {
                    dist_v
                } else {
                    let step_mask = (1u64 << *step_shift) - 1;
                    let always_aligned =
                        (dist.k & step_mask) == 0 && dist.terms.iter().all(|&(_, coef)| (coef & step_mask) == 0);
                    if !always_aligned {
                        let m = emit(f, const_data(ty, u128::from(step_mask)).expect("integer constant"), ty);
                        let rem = emit(f, InstData::Binary { op: BinaryOp::Band, args: [dist_v, m] }, ty);
                        let zero = emit(f, const_data(ty, 0).expect("integer constant"), ty);
                        let aligned = emit(f, InstData::Icmp { cc: IntCC::Eq, args: [rem, zero] }, Type::I8);
                        and(f, aligned);
                    }
                    let sh = emit(f, const_data(ty, u128::from(*step_shift)).expect("integer constant"), ty);
                    emit(f, InstData::Binary { op: BinaryOp::Ushr, args: [dist_v, sh] }, ty)
                }
            };
            let needs_tlast = active_indices.iter().any(|&i| !matches!(c.checks[i].step, CheckStep::Forward(1)));
            let t_last = needs_tlast.then(|| {
                let z = emit(f, const_data(ty, 0).expect("integer constant"), ty);
                let nonempty = emit(f, InstData::Icmp { cc: IntCC::Ne, args: [n, z] }, Type::I8);
                and(f, nonempty);
                let one = get_one(f, &mut one_vals, ty);
                emit(f, InstData::Binary { op: BinaryOp::Isub, args: [n, one] }, ty)
            });
            for &i in &active_indices {
                let ch = &c.checks[i];
                if matches!(ch.step, CheckStep::Forward(1)) {
                    let x0_zero = ch.x0.terms.is_empty() && mask(ty, u128::from(ch.x0.k)) == 0;
                    if x0_zero {
                        let all = emit(f, InstData::Icmp { cc: IntCC::Ule, args: [n, ch.len] }, Type::I8);
                        and(f, all);
                    } else {
                        let x0 = emit_lin(f, guard_blk, &ch.x0, ty);
                        let fits = emit(f, InstData::Icmp { cc: IntCC::Ule, args: [x0, ch.len] }, Type::I8);
                        and(f, fits);
                        let room = emit(f, InstData::Binary { op: BinaryOp::Isub, args: [ch.len, x0] }, ty);
                        let all = emit(f, InstData::Icmp { cc: IntCC::Ule, args: [n, room] }, Type::I8);
                        and(f, all);
                    }
                } else {
                    emit_tlast_check(
                        f,
                        ty,
                        t_last.unwrap(),
                        &ch.x0,
                        ch.step,
                        ch.len,
                        &mut one_vals,
                        &mut mul_cache,
                        &mut and,
                    );
                }
            }
        }
        ExitKind::Ordered { dir, signed, inclusive, v0, bound, step } => {
            // 1. No-wrap guard (always required unless statically true).
            if nowrap_truth(f, ty, *dir, *signed, *inclusive, *bound, *step) != Some(true)
                && let Some((nw_cc, lim)) = nowrap_spec(ty, *dir, *signed, *inclusive, *step)
            {
                let bv = bound_value(f, *bound);
                let lv = emit(f, const_data(ty, lim).expect("integer constant"), ty);
                let nw = emit(f, InstData::Icmp { cc: nw_cc, args: [bv, lv] }, Type::I8);
                and(f, nw);
            }
            // 2. If all checks were statically implied by `Enter && NoWrap`,
            // no further guard is needed (0-trip inputs exit at the header).
            if !active_indices.is_empty() {
                let mut v0_uext64: Option<Value> = None;
                let mut uext_cache: SmallVec<[(Value, Value); 2]> = SmallVec::new();
                let widen_for = |f: &mut Function,
                                 uext_cache: &mut SmallVec<[(Value, Value); 2]>,
                                 val: Value,
                                 check_ty: Type|
                 -> Value {
                    if check_ty == ty {
                        return val;
                    }
                    if let Some(&(_, w)) = uext_cache.iter().find(|&&(src, _)| src == val) {
                        return w;
                    }
                    let w = emit(f, InstData::Unary { op: UnaryOp::Uext, arg: val, ty: check_ty }, check_ty);
                    uext_cache.push((val, w));
                    w
                };
                let check_x0 = |f: &mut Function, v0_uext64: &mut Option<Value>, ch: &Check| -> Lin {
                    if ch.uext_coef == 0 {
                        return ch.x0.clone();
                    }
                    let v0_64 = *v0_uext64.get_or_insert_with(|| {
                        let v0_32 = emit_lin(f, guard_blk, v0, ty);
                        emit(f, InstData::Unary { op: UnaryOp::Uext, arg: v0_32, ty: Type::I64 }, Type::I64)
                    });
                    let mut out = ch.x0.clone();
                    out.add_scaled(&Lin::atom(v0_64), ch.uext_coef)
                        .expect("uext check x0 fits Lin");
                    out.sorted()
                };
                if !*inclusive && *step == 1 {
                    // Unit-step strict ordered header: exact trip count `n = |bound - v0|`
                    // under the weak start guard (`v0 <= bound` or `v0 >= bound`).
                    if weak_start_truth(f, ty, *dir, *signed, v0, *bound) != Some(true) {
                        let v0_v = emit_lin(f, guard_blk, v0, ty);
                        let bv = bound_value(f, *bound);
                        let cc = enter_cc(*dir, *signed, true);
                        let ge = emit(f, InstData::Icmp { cc, args: [v0_v, bv] }, Type::I8);
                        and(f, ge);
                    }
                    let mut dist_lin = if let Some((_, bits)) = iconst_of(f, *bound) {
                        Lin { terms: SmallVec::new(), k: bits as u64 }
                    } else {
                        Lin::atom(*bound)
                    };
                    match dir {
                        OrderedDir::Asc => {
                            dist_lin.add_scaled(v0, u64::MAX).expect("distance fits Lin");
                        }
                        OrderedDir::Desc => {
                            let mut d = v0.clone();
                            d.add_scaled(&dist_lin, u64::MAX).expect("distance fits Lin");
                            dist_lin = d;
                        }
                    }
                    let n = emit_lin(f, guard_blk, &dist_lin.sorted(), ty);
                    let needs_tlast =
                        active_indices.iter().any(|&i| !matches!(c.checks[i].step, CheckStep::Forward(1)));
                    let t_last = needs_tlast.then(|| {
                        if let Some((_, bits)) = iconst_of(f, n) {
                            if bits == 0 {
                                let z = emit(f, const_data(Type::I8, 0).expect("integer constant"), Type::I8);
                                and(f, z);
                            }
                        } else {
                            let z = emit(f, const_data(ty, 0).expect("integer constant"), ty);
                            let nonempty = emit(f, InstData::Icmp { cc: IntCC::Ne, args: [n, z] }, Type::I8);
                            and(f, nonempty);
                        }
                        let one = get_one(f, &mut one_vals, ty);
                        emit(f, InstData::Binary { op: BinaryOp::Isub, args: [n, one] }, ty)
                    });
                    for &i in &active_indices {
                        let ch = &c.checks[i];
                        let x0_eff = check_x0(f, &mut v0_uext64, ch);
                        if matches!(ch.step, CheckStep::Forward(1)) {
                            let n_chk = widen_for(f, &mut uext_cache, n, ch.check_ty);
                            let x0_zero = x0_eff.terms.is_empty() && mask(ch.check_ty, u128::from(x0_eff.k)) == 0;
                            if x0_zero {
                                let all = emit(f, InstData::Icmp { cc: IntCC::Ule, args: [n_chk, ch.len] }, Type::I8);
                                and(f, all);
                            } else {
                                let x0 = emit_lin(f, guard_blk, &x0_eff, ch.check_ty);
                                let fits = emit(f, InstData::Icmp { cc: IntCC::Ule, args: [x0, ch.len] }, Type::I8);
                                and(f, fits);
                                let room = emit(f, InstData::Binary { op: BinaryOp::Isub, args: [ch.len, x0] }, ch.check_ty);
                                let all = emit(f, InstData::Icmp { cc: IntCC::Ule, args: [n_chk, room] }, Type::I8);
                                and(f, all);
                            }
                        } else {
                            let bt = widen_for(f, &mut uext_cache, t_last.unwrap(), ch.check_ty);
                            emit_tlast_check(
                                f,
                                ch.check_ty,
                                bt,
                                &x0_eff,
                                ch.step,
                                ch.len,
                                &mut one_vals,
                                &mut mul_cache,
                                &mut and,
                            );
                        }
                    }
                } else {
                    // Stepped or inclusive ordered header: require `Enter` (`n >= 1`),
                    // so `D = |bound - v0| - (!inclusive)` does not underflow.
                    if enter_truth(f, ty, *dir, *signed, *inclusive, v0, *bound) != Some(true) {
                        let v0_v = emit_lin(f, guard_blk, v0, ty);
                        let bv = bound_value(f, *bound);
                        let cc = enter_cc(*dir, *signed, *inclusive);
                        let ent = emit(f, InstData::Icmp { cc, args: [v0_v, bv] }, Type::I8);
                        and(f, ent);
                    }
                    let mut d_lin = if let Some((_, bits)) = iconst_of(f, *bound) {
                        Lin { terms: SmallVec::new(), k: bits as u64 }
                    } else {
                        Lin::atom(*bound)
                    };
                    match dir {
                        OrderedDir::Asc => {
                            d_lin.add_scaled(v0, u64::MAX).expect("distance fits Lin");
                        }
                        OrderedDir::Desc => {
                            let mut d = v0.clone();
                            d.add_scaled(&d_lin, u64::MAX).expect("distance fits Lin");
                            d_lin = d;
                        }
                    }
                    if !*inclusive {
                        d_lin.k = d_lin.k.wrapping_sub(1);
                    }
                    let d_val = emit_lin(f, guard_blk, &d_lin.sorted(), ty);
                    if step.is_power_of_two() {
                        let t_last = if *step == 1 {
                            d_val
                        } else {
                            let sh = emit(
                                f,
                                const_data(ty, u128::from(step.trailing_zeros())).expect("integer constant"),
                                ty,
                            );
                            emit(f, InstData::Binary { op: BinaryOp::Ushr, args: [d_val, sh] }, ty)
                        };
                        for &i in &active_indices {
                            let ch = &c.checks[i];
                            let x0_eff = check_x0(f, &mut v0_uext64, ch);
                            let bt = widen_for(f, &mut uext_cache, t_last, ch.check_ty);
                            emit_tlast_check(
                                f,
                                ch.check_ty,
                                bt,
                                &x0_eff,
                                ch.step,
                                ch.len,
                                &mut one_vals,
                                &mut mul_cache,
                                &mut and,
                            );
                        }
                    } else {
                        for &i in &active_indices {
                            let ch = &c.checks[i];
                            let CheckStep::Forward(a) = ch.step else {
                                unreachable!("non-pow2 ordered header only accepts divisible forward checks");
                            };
                            let q = a / *step;
                            let x0_eff = check_x0(f, &mut v0_uext64, ch);
                            let bt = widen_for(f, &mut uext_cache, d_val, ch.check_ty);
                            emit_tlast_check(
                                f,
                                ch.check_ty,
                                bt,
                                &x0_eff,
                                CheckStep::Forward(q),
                                ch.len,
                                &mut one_vals,
                                &mut mul_cache,
                                &mut and,
                            );
                        }
                    }
                }
            }
        }
    }
    let args: SmallVec<[Value; 8]> = f.list(dest.args).iter().copied().collect();
    let then_dest = f.block_call(copy, &args);
    let guard = match ok {
        Some(cond) => {
            // The original unversioned loop is now only entered when the preheader
            // bounds guard fails (the cold slow/panic path): mark it cold so
            // downstream `loop_vectorize`, `runroll`, and `layout` focus on the
            // check-free hot clone.
            for &b in &c.blocks {
                f.blocks[b.index()].cold = true;
            }
            f.make_inst(InstData::Brif { cond, then_dest, else_dest: dest }, &[])
        }
        // Every guard was trivially true: the check-free copy always runs.
        None => f.make_inst(InstData::Jump { dest: then_dest }, &[]),
    };
    f.append_inst(guard_blk, guard);
    f.emit_order.clear();
    pipe_fast_mark_cfg_dirty();
    copy
}

#[cfg(test)]
mod tests {
    use crate::{OptLevel, PassCtx, run_pass};
    use forge_interp::{Val, check_refines, run_outcome};
    use forge_ir::parse::parse_module;
    use forge_ir::verify::verify_module;

    /// Pointer-stepped `iter_mut().enumerate()` over `f32` slices (step = 4 bytes)
    /// versions cleanly and preserves MedicV2's partial writes before a panic on
    /// short slices.
    #[test]
    fn pointer_stepped_enumerate_versions_and_preserves_partial_writes() {
        let src = r#"
decl @panic_bounds(i64, i64) import cold noreturn
func @kernel(i64, i64, i64, i64, i64, i64) local {
block0(buf: i64, n: i64, a: i64, na: i64, b: i64, nb: i64):
  sh = iconst.i64 2
  bytes = ishl n, sh
  end = iadd buf, bytes
  z = iconst.i64 0
  jump block1(buf, z)
block1(p: i64, i: i64):
  pnn = nonnull.i64 p
  done = icmp eq end, pnn
  brif done, block5, block2
block2:
  four = iconst.i64 4
  pnext = iadd pnn, four
  one = iconst.i64 1
  inext = iadd i, one
  al = load.f32 notrap p
  oka = icmp ult i, na
  brif oka, block3, block6
block3:
  off = ishl i, sh
  pa = iadd a, off
  x = load.f32 notrap pa
  okb = icmp ult i, nb
  brif okb, block4, block7
block4:
  pb = iadd b, off
  y = load.f32 notrap pb
  diff = fsub y, x
  prod = fmul al, diff
  res = fadd x, prod
  store notrap res, p
  jump block1(pnext, inext)
block5:
  return
block6: cold
  call @panic_bounds(i, na)
  trap 1
block7: cold
  call @panic_bounds(i, nb)
  trap 1
}
func @drive(i64, i64, i64) -> i64 export {
  ss0 = slot 16 align 4
  ss1 = slot 16 align 4
  ss2 = slot 16 align 4
block0(n: i64, na: i64, nb: i64):
  buf = stack_addr ss0
  a = stack_addr ss1
  b = stack_addr ss2
  f0 = fconst.f32 0x0
  fhalf = fconst.f32 0x3f000000
  f1 = fconst.f32 0x3f800000
  f2 = fconst.f32 0x40000000
  f4 = fconst.f32 0x40800000
  store f0, buf
  store fhalf, buf+4
  store f1, buf+8
  store f2, a
  store f2, a+4
  store f2, a+8
  store f4, b
  store f4, b+4
  store f4, b+8
  call @kernel(buf, n, a, na, b, nb)
  r0 = load.i32 buf
  r1 = load.i32 buf+4
  r2 = load.i32 buf+8
  x0 = uext.i64 r0
  x1 = uext.i64 r1
  x2 = uext.i64 r2
  s1 = iadd x0, x1
  s2 = iadd s1, x2
  return s2
}
"#;
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("kernel").unwrap();
        let cx = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
        assert!(run_pass("range_version", m.bodies[id.index()].as_mut().unwrap(), &cx));
        verify_module(&m).unwrap();
        let text = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
        // Original keeps the 2 panic calls; cloned copy removes both checks.
        assert_eq!(text.matches("call @panic_bounds").count(), 2, "{text}");
        assert_eq!(text.matches("store notrap ").count(), 2, "{text}");

        let drive = orig.decls.func_by_name("drive").unwrap();
        // Includes MedicV2's partial-write panic case (n=3, na=3, nb=2).
        for (n, na, nb) in [(0, 0, 0), (1, 1, 1), (3, 3, 3), (3, 3, 2), (3, 1, 3), (2, 0, 2)] {
            let args = [Val::i64(n), Val::i64(na), Val::i64(nb)];
            check_refines(&run_outcome(&orig, drive, &args, 50_000), &run_outcome(&m, drive, &args, 50_000))
                .unwrap_or_else(|e| panic!("n={n} na={na} nb={nb}: {e}"));
        }
    }

    /// Signed `<` exit test, reverse check `n - 1 - i`, and a `brif` preheader
    /// (as left by `loop_unswitch`) all version soundly.
    #[test]
    fn signed_exit_reverse_check_and_brif_preheader_version_soundly() {
        let src = r#"
decl @panic_bounds(i64, i64) import cold noreturn
func @rev_copy(i8, i64, i64, i64, i64) -> i64 export {
block0(flag: i8, n: i64, src: i64, len: i64, init: i64):
  z = iconst.i64 0
  brif flag, block1(z, init), block6(init)
block1(i: i64, acc: i64):
  go = icmp slt i, n
  brif go, block2, block6(acc)
block2:
  one = iconst.i64 1
  nm1 = isub n, one
  rev = isub nm1, i
  ok = icmp ult rev, len
  brif ok, block3, block5
block3:
  sh = iconst.i64 3
  off = ishl rev, sh
  p = iadd src, off
  v = load.i64 notrap p
  acc2 = iadd acc, v
  inext = iadd i, one
  jump block1(inext, acc2)
block5: cold
  call @panic_bounds(rev, len)
  trap 1
block6(res: i64):
  return res
}
func @drive(i8, i64, i64) -> i64 export {
  ss0 = slot 64 align 8
block0(flag: i8, n: i64, len: i64):
  p = stack_addr ss0
  c1 = iconst.i64 11
  c2 = iconst.i64 22
  c3 = iconst.i64 33
  c4 = iconst.i64 44
  store c1, p
  store c2, p+8
  store c3, p+16
  store c4, p+24
  z = iconst.i64 0
  r = call @rev_copy(flag, n, p, len, z)
  return r
}
"#;
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("rev_copy").unwrap();
        let cx = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
        assert!(run_pass("range_version", m.bodies[id.index()].as_mut().unwrap(), &cx));
        verify_module(&m).unwrap();

        let drive = orig.decls.func_by_name("drive").unwrap();
        for flag in [0i8, 1] {
            for n in [-2i64, 0, 1, 3, 4, 5] {
                for len in [0i64, 2, 4, 8] {
                    let args = [Val::i8(flag), Val::i64(n), Val::i64(len)];
                    check_refines(&run_outcome(&orig, drive, &args, 50_000), &run_outcome(&m, drive, &args, 50_000))
                        .unwrap_or_else(|e| panic!("flag={flag} n={n} len={len}: {e}"));
                }
            }
        }
    }

    /// DFA / state-machine search loops with data-dependent early exits,
    /// calls, switches, or inner loops must not be versioned: cloning them
    /// bloats I-cache with no vectorization payoff.
    #[test]
    fn dfa_search_loops_with_early_exits_calls_switches_or_inner_loops_are_skipped() {
        let multi_exit_dfa = r#"
decl @panic_bounds(i64, i64) import cold noreturn
func @dfa_find_fwd(i64, i64, i64, i64) -> i64 export {
block0(hay: i64, len: i64, end: i64, special: i64):
  z = iconst.i64 0
  nonempty = icmp ult z, end
  brif nonempty, block1(z, z), block7(z)
block1(at: i64, sid: i64):
  go = icmp ult at, end
  brif go, block2, block7(sid)
block2:
  ok = icmp ult at, len
  brif ok, block3, block6
block3:
  p = iadd hay, at
  byte = load.i8 notrap p
  b64 = uext.i64 byte
  nsid = iadd sid, b64
  is_spec = icmp uge nsid, special
  brif is_spec, block7(nsid), block4
block4:
  one = iconst.i64 1
  next = iadd at, one
  jump block1(next, nsid)
block6: cold
  call @panic_bounds(at, len)
  trap 1
block7(res: i64):
  return res
}
"#;
        let call_in_loop = r#"
decl @panic_bounds(i64, i64) import cold noreturn
decl @step_state(i64, i8) -> i64 import
func @dfa_call(i64, i64, i64) -> i64 export {
block0(hay: i64, len: i64, end: i64):
  z = iconst.i64 0
  jump block1(z, z)
block1(at: i64, sid: i64):
  go = icmp ult at, end
  brif go, block2, block5(sid)
block2:
  ok = icmp ult at, len
  brif ok, block3, block4
block3:
  p = iadd hay, at
  byte = load.i8 notrap p
  nsid = call @step_state(sid, byte)
  one = iconst.i64 1
  next = iadd at, one
  jump block1(next, nsid)
block4: cold
  call @panic_bounds(at, len)
  trap 1
block5(res: i64):
  return res
}
"#;
        let switch_in_loop = r#"
decl @panic_bounds(i64, i64) import cold noreturn
func @dfa_switch(i64, i64, i64) -> i64 export {
block0(hay: i64, len: i64, end: i64):
  z = iconst.i64 0
  jump block1(z, z)
block1(at: i64, sid: i64):
  go = icmp ult at, end
  brif go, block2, block7(sid)
block2:
  ok = icmp ult at, len
  brif ok, block3, block6
block3:
  p = iadd hay, at
  byte = load.i8 notrap p
  switch byte, block4(sid) [0: block4(sid), 1: block5(sid)]
block4(s1: i64):
  one = iconst.i64 1
  ns1 = iadd s1, one
  jump block8(ns1)
block5(s2: i64):
  two = iconst.i64 2
  ns2 = iadd s2, two
  jump block8(ns2)
block8(ns: i64):
  step = iconst.i64 1
  next = iadd at, step
  jump block1(next, ns)
block6: cold
  call @panic_bounds(at, len)
  trap 1
block7(res: i64):
  return res
}
"#;
        let outer_with_inner_loop = r#"
decl @panic_bounds(i64, i64) import cold noreturn
func @dfa_nested(i64, i64, i64) -> i64 export {
block0(hay: i64, len: i64, end: i64):
  z = iconst.i64 0
  jump block1(z, z)
block1(at: i64, acc: i64):
  go = icmp ult at, end
  brif go, block2, block6(acc)
block2:
  ok = icmp ult at, len
  brif ok, block3, block5
block3:
  p = iadd hay, at
  byte = load.i8 notrap p
  b64 = uext.i64 byte
  jump block4(b64, acc)
block4(k: i64, s: i64):
  one = iconst.i64 1
  zero = iconst.i64 0
  more = icmp ugt k, zero
  brif more, block4_step(k, s), block4_done(s)
block4_step(k2: i64, s2: i64):
  knext = isub k2, one
  snext = iadd s2, one
  jump block4(knext, snext)
block4_done(s3: i64):
  next = iadd at, one
  jump block1(next, s3)
block5: cold
  call @panic_bounds(at, len)
  trap 1
block6(res: i64):
  return res
}
"#;
        // Wave 32C: `dfa_find_fwd` has a single early exit with safe block-arg
        // forwarding (`block7(nsid)`), so it versions soundly while keeping OOB
        // fallback semantics (`partial_range_version_exact`, `eager_hoist_past_early_exit_unsound`).
        {
            let orig = parse_module(multi_exit_dfa).unwrap();
            verify_module(&orig).unwrap();
            let mut m = orig.clone();
            let id = m.decls.func_by_name("dfa_find_fwd").unwrap();
            let cx = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
            assert!(
                run_pass("range_version", m.bodies[id.index()].as_mut().unwrap(), &cx),
                "dfa_find_fwd with 1 safe early exit must version"
            );
            verify_module(&m).unwrap();
            // Negative OOB-past-early-exit soundness check: when `end > len` but
            // the early exit fires BEFORE reaching `len`, the versioned function
            // MUST return the early-exit value and MUST NOT trap eagerly!
            let hay_data = r#"
data @hay local rodata align 1 = "\01\02\0a\03\04"
func @drive(i64, i64, i64) -> i64 export {
block0(len: i64, end: i64, special: i64):
  p = symbol_addr @hay
  r = call @dfa_find_fwd(p, len, end, special)
  return r
}
"#;
            let full_src = format!("{multi_exit_dfa}\n{hay_data}");
            let orig2 = parse_module(&full_src).unwrap();
            let mut opt2 = orig2.clone();
            let fid = opt2.decls.func_by_name("dfa_find_fwd").unwrap();
            let cx2 = PassCtx { decls: &opt2.decls, level: OptLevel::O3, attrs: None };
            assert!(run_pass("range_version", opt2.bodies[fid.index()].as_mut().unwrap(), &cx2));
            verify_module(&opt2).unwrap();
            let did = orig2.decls.func_by_name("drive").unwrap();
            // `hay = [1, 2, 10, 3, 4]`: at i=2, sid becomes 1+2+10 = 13 >= 10 -> early exit!
            // With `len = 5, end = 10` (guard `10 <= 5` FAILS), MUST fall back and return 13, NOT trap!
            // With `len = 2, end = 10, special = 100` (no early exit before i=2), MUST trap identically!
            for (len, end, special) in [(5, 5, 10), (5, 5, 100), (5, 10, 10), (2, 10, 100), (5, 0, 10)] {
                let args = [Val::i64(len), Val::i64(end), Val::i64(special)];
                let before = run_outcome(&orig2, did, &args, 50_000);
                let after = run_outcome(&opt2, did, &args, 50_000);
                check_refines(&before, &after).unwrap_or_else(|e| panic!("len={len} end={end} sp={special}: {e}"));
                if len == 5 && end == 10 && special == 10 {
                    assert_eq!(
                        after.result,
                        Ok(vec![Val::i64(13)]),
                        "expected early exit 13, got {after:?}"
                    );
                }
            }
        }
        // Reject loops with > 2 non-trapping early exits or direct body-defined outside uses.
        let three_early_exits = r#"
decl @panic_bounds(i64, i64) import cold noreturn
func @dfa_3exits(i64, i64, i64) -> i64 export {
block0(hay: i64, len: i64, end: i64):
  z = iconst.i64 0
  jump block1(z)
block1(at: i64):
  go = icmp ult at, end
  brif go, block2, block9(at)
block2:
  ok = icmp ult at, len
  brif ok, block3, block8
block3:
  p = iadd hay, at
  byte = load.i8 notrap p
  c1 = iconst.i8 1
  e1 = icmp eq byte, c1
  brif e1, block9(at), block4
block4:
  c2 = iconst.i8 2
  e2 = icmp eq byte, c2
  brif e2, block9(at), block5
block5:
  c3 = iconst.i8 3
  e3 = icmp eq byte, c3
  brif e3, block9(at), block6
block6:
  one = iconst.i64 1
  next = iadd at, one
  jump block1(next)
block8: cold
  call @panic_bounds(at, len)
  trap 1
block9(res: i64):
  return res
}
"#;
        let direct_body_use_early_exit = r#"
decl @panic_bounds(i64, i64) import cold noreturn
func @dfa_direct_use(i64, i64, i64) -> i64 export {
block0(hay: i64, len: i64, end: i64):
  z = iconst.i64 0
  jump block1(z)
block1(at: i64):
  go = icmp ult at, end
  brif go, block2, block7
block2:
  ok = icmp ult at, len
  brif ok, block3, block6
block3:
  p = iadd hay, at
  byte = load.i8 notrap p
  b64 = uext.i64 byte
  c1 = iconst.i8 1
  e1 = icmp eq byte, c1
  brif e1, block5, block4
block4:
  one = iconst.i64 1
  next = iadd at, one
  jump block1(next)
block5:
  return b64
block6: cold
  call @panic_bounds(at, len)
  trap 1
block7:
  z2 = iconst.i64 0
  return z2
}
"#;
        for (name, src) in [
            ("dfa_call", call_in_loop),
            ("dfa_switch", switch_in_loop),
            ("dfa_nested", outer_with_inner_loop),
            ("dfa_3exits", three_early_exits),
            ("dfa_direct_use", direct_body_use_early_exit),
        ] {
            let mut m = parse_module(src).unwrap();
            verify_module(&m).unwrap();
            let id = m.decls.func_by_name(name).unwrap();
            let cx = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
            assert!(
                !run_pass("range_version", m.bodies[id.index()].as_mut().unwrap(), &cx),
                "{name} must not be versioned"
            );
            verify_module(&m).unwrap();
        }
    }

    /// Unsigned `0 <=u hi` is always true and omitted from the guard;
    /// signed `0 <=s hi` is not, since `hi < 0` means no trips.
    #[test]
    fn unsigned_zero_start_guard_omitted_signed_kept() {
        let make = |cc: &str| {
            format!(
                r#"
decl @panic_bounds(i64, i64) import cold noreturn
func @loop(i64, i64) -> i64 export {{
block0(n: i64, len: i64):
  z = iconst.i64 0
  jump block1(z)
block1(i: i64):
  go = icmp {cc} i, n
  brif go, block2, block5
block2:
  ok = icmp ult i, len
  brif ok, block3, block4
block3:
  one = iconst.i64 1
  inext = iadd i, one
  jump block1(inext)
block4: cold
  call @panic_bounds(i, len)
  trap 1
block5:
  return z
}}
"#
            )
        };
        let run = |src: &str, cases: &[(i64, i64)]| {
            let orig = parse_module(src).unwrap();
            verify_module(&orig).unwrap();
            let mut m = orig.clone();
            let id = m.decls.func_by_name("loop").unwrap();
            let cx = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
            assert!(run_pass("range_version", m.bodies[id.index()].as_mut().unwrap(), &cx));
            verify_module(&m).unwrap();
            let text = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
            for &(n, len) in cases {
                let args = [Val::i64(n), Val::i64(len)];
                check_refines(&run_outcome(&orig, id, &args, 50_000), &run_outcome(&m, id, &args, 50_000))
                    .unwrap_or_else(|e| panic!("{src}\nn={n} len={len}: {e}"));
            }
            text
        };

        // Only the check's `n <=u len`; `0 <=u n` is gone.
        let unsigned = run(&make("ult"), &[(0, 0), (1, 0), (3, 4), (4, 3), (3, 3)]);
        assert_eq!(unsigned.matches("icmp ule").count(), 1, "{unsigned}");
        assert_eq!(unsigned.matches("icmp sle").count(), 0, "{unsigned}");

        // `0 <=s n` stays alongside the check's `n <=u len`.
        let signed = run(&make("slt"), &[(-2, 0), (-1, 4), (0, 0), (1, 0), (3, 4), (4, 3)]);
        assert_eq!(signed.matches("icmp sle").count(), 1, "{signed}");
        assert_eq!(signed.matches("icmp ule").count(), 1, "{signed}");
    }

    /// `(base << 2) >>u 2` folds to `base` only when `base` is known to
    /// fit the shift; an unbounded base keeps the shift, which masks off
    /// the top bits (the actual trip count of the wrapping loop).
    #[test]
    fn shift_round_trip_folds_only_without_overflow() {
        let make = |setup: &str, base: &str| {
            format!(
                r#"
decl @panic_bounds(i64, i64) import cold noreturn
func @loop(i64, i64, i64) -> i64 export {{
block0(buf: i64, n: i64, len: i64):
  z = iconst.i64 0
{setup}  sh = iconst.i64 2
  bytes = ishl {base}, sh
  end = iadd buf, bytes
  jump block1(buf, z)
block1(p: i64, i: i64):
  pnn = nonnull.i64 p
  done = icmp eq end, pnn
  brif done, block5, block2
block2:
  ok = icmp ult i, len
  brif ok, block3, block6
block3:
  one = iconst.i64 1
  inext = iadd i, one
  four = iconst.i64 4
  pnext = iadd pnn, four
  jump block1(pnext, inext)
block5:
  r = iconst.i64 0
  return r
block6: cold
  call @panic_bounds(i, len)
  trap 1
}}
"#
            )
        };
        let text = |src: &str| {
            let mut m = parse_module(src).unwrap();
            verify_module(&m).unwrap();
            let id = m.decls.func_by_name("loop").unwrap();
            let cx = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
            assert!(run_pass("range_version", m.bodies[id.index()].as_mut().unwrap(), &cx));
            verify_module(&m).unwrap();
            forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls))
        };

        // `band n, 255` fits `<< 2`: the guard uses `bounded` directly.
        let folded = text(&make("  m = iconst.i64 255\n  bounded = band n, m\n", "bounded"));
        assert!(!folded.contains("ushr"), "{folded}");
        assert_eq!(folded.matches("ishl").count(), 1, "{folded}");

        // An unbounded `n` can overflow `<< 2`, so the mask stays.
        let kept = text(&make("", "n"));
        assert_eq!(kept.matches("ushr").count(), 1, "{kept}");
    }

    /// Loops that would still keep an uneliminated trap-exit check in the
    /// cloned copy (such as a short step-4 match-copy loop with an extra
    /// wrap-around check) must not be partially versioned; loops whose
    /// non-trap body branch stays internal while all trap checks are proven
    /// still version, and `hi - lo0` emits `isub` rather than `imul -1`.
    #[test]
    fn skips_partial_trap_versioning_and_emits_isub_for_distance() {
        let partial = r#"
decl @panic_bounds(i64, i64) import cold noreturn
func @copy4(i64, i64, i64, i64, i64) export {
block0(buf: i64, out0: i64, end: i64, src0: i64, len: i64):
  jump block1(out0, src0)
block1(out_p: i64, src_p: i64):
  go = icmp ult out_p, end
  brif go, block2, block6
block2:
  three = iconst.i64 3
  s3 = iadd src_p, three
  ok1 = icmp ult s3, len
  brif ok1, block3, block5
block3:
  four = iconst.i64 4
  s4 = iadd src_p, four
  ok2 = icmp ule src_p, s4
  brif ok2, block4, block5
block4:
  p_src = iadd buf, src_p
  v = load.i32 notrap p_src
  p_out = iadd buf, out_p
  store notrap v, p_out
  onext = iadd out_p, four
  jump block1(onext, s4)
block5: cold
  z = iconst.i64 0
  call @panic_bounds(z, len)
  trap 1
block6:
  return
}
"#;
        // Wave 32C partial affine bounds-check hoisting (`partial_range_version_exact`):
        // `copy4` is compact (`size <= 48`, no live-outs), so `ok1` (`src_p + 3 < len`)
        // is hoisted while the non-affine wrap check `ok2` (`src_p <= src_p + 4`) stays
        // intact in the cloned loop.
        let orig = parse_module(partial).unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("copy4").unwrap();
        let cx = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
        assert!(
            run_pass("range_version", m.bodies[id.index()].as_mut().unwrap(), &cx),
            "compact partial affine trap-exit loop must version"
        );
        verify_module(&m).unwrap();
        let ir_p = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
        // Guard adds 2 `icmp ule`; orig loop + cloned loop each keep the non-affine `icmp ule` (4 total),
        // while the affine `ok1` trap brif was eliminated in the clone (6 brifs total instead of 7).
        assert_eq!(ir_p.matches("icmp ule").count(), 4, "non-affine check must remain intact in clone:\n{ir_p}");
        assert_eq!(ir_p.matches("brif ").count(), 6, "affine check brif must be eliminated in clone:\n{ir_p}");

        // A loop with a non-trap internal branch plus one provable trap check
        // versions cleanly and computes `end - start` via `isub` (no `imul`).
        let full = r#"
decl @panic_bounds(i64, i64) import cold noreturn
func @fill_nonzero(i64, i64, i64, i64, i8) export {
block0(buf: i64, start: i64, end: i64, len: i64, flag: i8):
  jump block1(start)
block1(i: i64):
  go = icmp ult i, end
  brif go, block2, block7
block2:
  ok = icmp ult i, len
  brif ok, block3, block6
block3:
  brif flag, block4, block5
block4:
  p = iadd buf, i
  one8 = iconst.i8 1
  store notrap one8, p
  jump block5
block5:
  one = iconst.i64 1
  inext = iadd i, one
  jump block1(inext)
block6: cold
  call @panic_bounds(i, len)
  trap 1
block7:
  return
}
"#;
        let mut m2 = parse_module(full).unwrap();
        verify_module(&m2).unwrap();
        let id2 = m2.decls.func_by_name("fill_nonzero").unwrap();
        let cx2 = PassCtx { decls: &m2.decls, level: OptLevel::O3, attrs: None };
        assert!(run_pass("range_version", m2.bodies[id2.index()].as_mut().unwrap(), &cx2));
        verify_module(&m2).unwrap();
        let ir = forge_ir::print::function_to_string(m2.body(id2).unwrap(), Some(&m2.decls));
        assert!(ir.contains("isub"), "expected isub in guard:\n{ir}");
        assert!(!ir.contains("imul"), "unexpected imul in guard:\n{ir}");
    }

    #[test]
    fn skips_vectorized_loop_epilogue_after_licm_preheader() {
        let src = r#"
decl @panic_bounds(i64, i64) import cold noreturn
func @scale_checked(i64, i64, i64, i64, f32) export {
  noalias_args 0 2
block0(src: i64, n: i64, dst: i64, dlen: i64, k: f32):
  z = iconst.i64 0
  jump block1(z)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block4
block2:
  ok = icmp ult i, dlen
  brif ok, block3, block5
block3:
  two = iconst.i64 2
  off = ishl i, two
  ps = iadd src, off
  pd = iadd dst, off
  x = load.f32 notrap ps
  y = fmul x, k
  store notrap y, pd
  one = iconst.i64 1
  ni = iadd i, one
  jump block1(ni)
block4:
  return
block5: cold
  call @panic_bounds(i, dlen)
  trap 1
}
"#;
        let mut m = parse_module(src).unwrap();
        verify_module(&m).unwrap();
        let id = m.decls.func_by_name("scale_checked").unwrap();
        let cx = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
        let f = m.bodies[id.index()].as_mut().unwrap();
        assert!(run_pass("loop_vectorize", f, &cx), "expected loop_vectorize to vectorize");
        run_pass("licm", f, &cx);
        assert!(
            !run_pass("range_version", f, &cx),
            "range_version must not clone the scalar epilogue of a vectorized loop:\n{}",
            forge_ir::print::function_to_string(f, Some(&m.decls))
        );
        verify_module(&m).unwrap();
    }

    /// Fixed-trip (>= 32) indexed dot product where the accumulator and loop
    /// counter are live-out from the loop header into the normal exit block
    /// (and `i` is also used in the bounds-check panic block). Eliminated check
    /// blocks inside the cloned body collapse into one block.
    #[test]
    fn live_out_header_values_version_and_preserve_panic_index() {
        let src = r#"
decl @panic_bounds(i64, i64) import cold noreturn
func @dot32(i64, i64, i64) -> f32 local {
block0(a: i64, b: i64, nb: i64):
  z = iconst.i64 0
  s0 = fconst.f32 0x0
  jump block1(z, s0)
block1(i: i64, acc: f32):
  na = iconst.i64 32
  go = icmp ugt na, i
  brif go, block2, block4
block2:
  one = iconst.i64 1
  inext = iadd i, one
  two = iconst.i64 2
  off = ishl i, two
  pa = iadd a, off
  x = load.f32 notrap pa
  ok = icmp ugt nb, i
  brif ok, block3, block5
block3:
  pb = iadd b, off
  y = load.f32 notrap pb
  prod = fmul x, y
  acc2 = fadd acc, prod
  jump block1(inext, acc2)
block4:
  return acc
block5: cold
  call @panic_bounds(i, nb)
  trap 1
}
func @drive(i64) -> i32 export {
  ss0 = slot 128 align 4
  ss1 = slot 128 align 4
block0(nb: i64):
  a = stack_addr ss0
  b = stack_addr ss1
  z = iconst.i64 0
  n = iconst.i64 32
  f1 = fconst.f32 0x3f800000
  f2 = fconst.f32 0x40000000
  jump block1(z)
block1(k: i64):
  go = icmp ult k, n
  brif go, block2, block3
block2:
  sh = iconst.i64 2
  off = ishl k, sh
  pa = iadd a, off
  pb = iadd b, off
  store f1, pa
  store f2, pb
  one = iconst.i64 1
  kn = iadd k, one
  jump block1(kn)
block3:
  r = call @dot32(a, b, nb)
  bits = bitcast.i32 r
  return bits
}
"#;
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("dot32").unwrap();
        let cx = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
        assert!(run_pass("range_version", m.bodies[id.index()].as_mut().unwrap(), &cx));
        verify_module(&m).unwrap();
        let ir = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
        assert_eq!(ir.matches("call @panic_bounds").count(), 1, "{ir}");
        assert_eq!(ir.matches("fmul ").count(), 2, "{ir}");
        // Cloned loop has only its header + 1 collapsed body block (2 blocks total,
        // not 3 with an intermediate unconditional jump).
        assert_eq!(m.body(id).unwrap().layout.len(), 8, "{ir}");

        let drive = orig.decls.func_by_name("drive").unwrap();
        for nb in [0, 1, 15, 31, 32, 40] {
            let args = [Val::i64(nb)];
            check_refines(&run_outcome(&orig, drive, &args, 100_000), &run_outcome(&m, drive, &args, 100_000))
                .unwrap_or_else(|e| panic!("nb={nb}: {e}"));
        }
    }

    /// Header value used both in a panic block and in a subsequent loop header
    /// (so `out` has a backedge and requires a fresh join block).
    #[test]
    fn live_out_into_post_loop_header_inserts_join_and_refines() {
        let src = r#"
decl @panic_bounds(i64, i64) import cold noreturn
func @two_loops(i64, i64) -> i64 export {
block0(len: i64, extra: i64):
  n = iconst.i64 32
  z = iconst.i64 0
  jump block1(z, z)
block1(i: i64, acc: i64):
  go = icmp ult i, n
  brif go, block2, block4(z)
block2:
  ok = icmp ult i, len
  brif ok, block3, block6
block3:
  one = iconst.i64 1
  inext = iadd i, one
  acc2 = iadd acc, inext
  jump block1(inext, acc2)
block4(j: i64):
  more = icmp ult j, extra
  brif more, block5, block7
block5:
  one2 = iconst.i64 1
  jnext = iadd j, one2
  jump block4(jnext)
block6: cold
  call @panic_bounds(i, len)
  trap 1
block7:
  res = iadd acc, i
  return res
}
"#;
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("two_loops").unwrap();
        let cx = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
        assert!(run_pass("range_version", m.bodies[id.index()].as_mut().unwrap(), &cx));
        verify_module(&m).unwrap();

        for (len, extra) in [(0, 0), (1, 1), (16, 2), (31, 3), (32, 0), (40, 2)] {
            let args = [Val::i64(len), Val::i64(extra)];
            check_refines(&run_outcome(&orig, id, &args, 100_000), &run_outcome(&m, id, &args, 100_000))
                .unwrap_or_else(|e| panic!("len={len} extra={extra}: {e}"));
        }
    }

    /// Dynamic-trip live-out reductions (`poly`) and medium constant-trip loops
    /// (`poly16`) now version cleanly and refine; tiny constant-trip loops
    /// (`poly3` < `MIN_CONST_LIVE_OUT_TRIPS`) and scalar tails of SIMD loops
    /// stay unversioned.
    #[test]
    fn live_out_threshold_and_vector_tail_loops() {
        let unknown_live_out = r#"
decl @panic_bounds(i64, i64) import cold noreturn
func @poly(i64, i64, i64, i64) -> i64 export {
block0(a: i64, n: i64, b: i64, len: i64):
  z = iconst.i64 0
  init = iconst.i64 7
  jump block1(z, init)
block1(i: i64, h: i64):
  go = icmp ult i, n
  brif go, block2, block4
block2:
  ok = icmp ult i, len
  brif ok, block3, block5
block3:
  sh = iconst.i64 3
  off = ishl i, sh
  pa = iadd a, off
  pb = iadd b, off
  va = load.i64 notrap pa
  vb = load.i64 notrap pb
  x = bxor va, vb
  c31 = iconst.i64 31
  hm = imul h, c31
  h2 = iadd hm, x
  one = iconst.i64 1
  inext = iadd i, one
  jump block1(inext, h2)
block4:
  return h
block5: cold
  call @panic_bounds(i, len)
  trap 1
}
"#;
        let tiny_const_live_out = unknown_live_out
            .replace("func @poly(i64, i64, i64, i64)", "func @poly3(i64, i64, i64)")
            .replace("block0(a: i64, n: i64, b: i64, len: i64):", "block0(a: i64, b: i64, len: i64):\n  n = iconst.i64 3");
        let vector_tail = r#"
decl @panic_bounds(i64, i64) import cold noreturn
func @tail(i64, i64, i64, i64) export {
block0(a: i64, n: i64, b: i64, len: i64):
  z = iconst.i64 0
  mask = iconst.i64 -4
  vn = band n, mask
  has_vec = icmp ne vn, z
  brif has_vec, block1(z), block3(z)
block1(vi: i64):
  sh = iconst.i64 2
  voff = ishl vi, sh
  pa = iadd a, voff
  pb = iadd b, voff
  vx = load.v128 notrap pa
  store notrap vx, pb
  four = iconst.i64 4
  vnext = iadd vi, four
  more = icmp ne vnext, vn
  brif more, block1(vnext), block2
block2:
  jump block3(vnext)
block3(start: i64):
  jump block4(start)
block4(i: i64):
  go = icmp ult i, n
  brif go, block5, block7
block5:
  ok = icmp ult i, len
  brif ok, block6, block8
block6:
  sh2 = iconst.i64 2
  off = ishl i, sh2
  pa2 = iadd a, off
  pb2 = iadd b, off
  x = load.i32 notrap pa2
  store notrap x, pb2
  one = iconst.i64 1
  inext = iadd i, one
  jump block4(inext)
block7:
  return
block8: cold
  call @panic_bounds(i, len)
  trap 1
}
"#;
        // Dynamic-trip live-out loop versions cleanly.
        {
            let mut m = parse_module(unknown_live_out).unwrap();
            verify_module(&m).unwrap();
            let id = m.decls.func_by_name("poly").unwrap();
            let cx = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
            assert!(run_pass("range_version", m.bodies[id.index()].as_mut().unwrap(), &cx));
            verify_module(&m).unwrap();
        }
        // Tiny constant-trip live-out loop and vector tail stay unversioned.
        for (name, src) in [("poly3", tiny_const_live_out.as_str()), ("tail", vector_tail)] {
            let mut m = parse_module(src).unwrap();
            verify_module(&m).unwrap();
            let id = m.decls.func_by_name(name).unwrap();
            let cx = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
            assert!(
                !run_pass("range_version", m.bodies[id.index()].as_mut().unwrap(), &cx),
                "{name} must not be versioned"
            );
            verify_module(&m).unwrap();
        }
    }

    /// Affine headers (`i + 4 <= len`, `len - i >= 4`, `i + 1 < len`) and
    /// non-power-of-two affine checks (`3*i + c < len`) version soundly across
    /// the entire `i8` domain `0..=255` (including wrap at `u8::MAX`).
    #[test]
    fn affine_headers_and_non_pow2_stride_refine_across_wrap_boundaries() {
        // 1. `while i + 4 <= len { sum += a[i]+a[i+1]+a[i+2]+a[i+3]; i += 4 }` on `i8`:
        //    wraps at `len >= 252` (`u8::MAX - 3`); guard `len <= 251` catches it.
        let chunks4_i8 = r#"
decl @panic_bounds(i8, i8) import cold noreturn
func @chunks4_i8(i8) -> i8 export {
block0(len: i8):
  z = iconst.i8 0
  jump block1(z, z)
block1(i: i8, acc: i8):
  four = iconst.i8 4
  i4 = iadd i, four
  go = icmp ule i4, len
  brif go, block2, block7
block2:
  ok0 = icmp ult i, len
  brif ok0, block3, block8
block3:
  one = iconst.i8 1
  i1 = iadd i, one
  ok1 = icmp ult i1, len
  brif ok1, block4, block9
block4:
  two = iconst.i8 2
  i2 = iadd i, two
  ok2 = icmp ult i2, len
  brif ok2, block5, block10
block5:
  three = iconst.i8 3
  i3 = iadd i, three
  ok3 = icmp ult i3, len
  brif ok3, block6, block11
block6:
  s1 = iadd acc, i
  s2 = iadd s1, i3
  jump block1(i4, s2)
block7:
  return acc
block8: cold
  call @panic_bounds(i, len)
  trap 1
block9: cold
  call @panic_bounds(i1, len)
  trap 1
block10: cold
  call @panic_bounds(i2, len)
  trap 1
block11: cold
  call @panic_bounds(i3, len)
  trap 1
}
"#;
        // 2. `while len - i >= 4 { ... i += 4 }` on `i8`:
        //    never wraps even at `len = 255` (`4 >= 4`), guard is trivially true!
        let unrolled_i8 = r#"
decl @panic_bounds(i8, i8) import cold noreturn
func @unrolled_i8(i8) -> i8 export {
block0(len: i8):
  z = iconst.i8 0
  jump block1(z, z)
block1(i: i8, acc: i8):
  rem = isub len, i
  four = iconst.i8 4
  go = icmp uge rem, four
  brif go, block2, block7
block2:
  ok0 = icmp ult i, len
  brif ok0, block3, block8
block3:
  one = iconst.i8 1
  i1 = iadd i, one
  ok1 = icmp ult i1, len
  brif ok1, block4, block9
block4:
  two = iconst.i8 2
  i2 = iadd i, two
  ok2 = icmp ult i2, len
  brif ok2, block5, block10
block5:
  three = iconst.i8 3
  i3 = iadd i, three
  ok3 = icmp ult i3, len
  brif ok3, block6, block11
block6:
  s1 = iadd acc, i
  s2 = iadd s1, i3
  inext = iadd i, four
  jump block1(inext, s2)
block7:
  return acc
block8: cold
  call @panic_bounds(i, len)
  trap 1
block9: cold
  call @panic_bounds(i1, len)
  trap 1
block10: cold
  call @panic_bounds(i2, len)
  trap 1
block11: cold
  call @panic_bounds(i3, len)
  trap 1
}
"#;
        // 3. `while i + 1 < len { ... i += 1 }` on `i8`:
        //    never wraps even at `len = 255`, guard is trivially true!
        let pairs_i8 = r#"
decl @panic_bounds(i8, i8) import cold noreturn
func @pairs_i8(i8) -> i8 export {
block0(len: i8):
  z = iconst.i8 0
  jump block1(z, z)
block1(i: i8, acc: i8):
  one = iconst.i8 1
  i1 = iadd i, one
  go = icmp ult i1, len
  brif go, block2, block5
block2:
  ok0 = icmp ult i, len
  brif ok0, block3, block6
block3:
  ok1 = icmp ult i1, len
  brif ok1, block4, block7
block4:
  s = iadd acc, i1
  jump block1(i1, s)
block5:
  return acc
block6: cold
  call @panic_bounds(i, len)
  trap 1
block7: cold
  call @panic_bounds(i1, len)
  trap 1
}
"#;
        // 4. `for i in 0..n { a[3*i], a[3*i+1], a[3*i+2] }` on `i8`:
        //    tests wrap overflow when `3*(n-1)+2 >= 256` (e.g. `n = 86, len = 255`).
        let three_i8 = r#"
decl @panic_bounds(i8, i8) import cold noreturn
func @three_i8(i8, i8) -> i8 export {
block0(n: i8, len: i8):
  z = iconst.i8 0
  jump block1(z, z)
block1(i: i8, acc: i8):
  go = icmp ult i, n
  brif go, block2, block6
block2:
  three = iconst.i8 3
  i3 = imul i, three
  ok0 = icmp ult i3, len
  brif ok0, block3, block7
block3:
  one = iconst.i8 1
  i3_1 = iadd i3, one
  ok1 = icmp ult i3_1, len
  brif ok1, block4, block8
block4:
  two = iconst.i8 2
  i3_2 = iadd i3, two
  ok2 = icmp ult i3_2, len
  brif ok2, block5, block9
block5:
  s = iadd acc, i3_2
  inext = iadd i, one
  jump block1(inext, s)
block6:
  return acc
block7: cold
  call @panic_bounds(i3, len)
  trap 1
block8: cold
  call @panic_bounds(i3_1, len)
  trap 1
block9: cold
  call @panic_bounds(i3_2, len)
  trap 1
}
"#;
        // 5. Non-pow2 header step `while i + 3 <= m { a[i], a[i+1], a[i+2] < len; i += 3 }` on `i8`.
        let step3_i8 = r#"
decl @panic_bounds(i8, i8) import cold noreturn
func @step3_i8(i8, i8) -> i8 export {
block0(m: i8, len: i8):
  z = iconst.i8 0
  jump block1(z, z)
block1(i: i8, acc: i8):
  three = iconst.i8 3
  i3 = iadd i, three
  go = icmp ule i3, m
  brif go, block2, block6
block2:
  ok0 = icmp ult i, len
  brif ok0, block3, block7
block3:
  one = iconst.i8 1
  i1 = iadd i, one
  ok1 = icmp ult i1, len
  brif ok1, block4, block8
block4:
  two = iconst.i8 2
  i2 = iadd i, two
  ok2 = icmp ult i2, len
  brif ok2, block5, block9
block5:
  s = iadd acc, i2
  jump block1(i3, s)
block6:
  return acc
block7: cold
  call @panic_bounds(i, len)
  trap 1
block8: cold
  call @panic_bounds(i1, len)
  trap 1
block9: cold
  call @panic_bounds(i2, len)
  trap 1
}
"#;
        for (name, src, trivial_jump) in [
            ("chunks4_i8", chunks4_i8, false),
            ("unrolled_i8", unrolled_i8, true),
            ("pairs_i8", pairs_i8, true),
        ] {
            let orig = parse_module(src).unwrap();
            verify_module(&orig).unwrap();
            let mut m = orig.clone();
            let id = m.decls.func_by_name(name).unwrap();
            let cx = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
            assert!(run_pass("range_version", m.bodies[id.index()].as_mut().unwrap(), &cx), "{name} must version");
            verify_module(&m).unwrap();
            let ir = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
            let entry = &ir[..ir.find("\nblock1(").unwrap()];
            if trivial_jump {
                assert!(!entry.contains("brif "), "{name}: expected unconditional jump to check-free copy:\n{ir}");
            } else {
                // `chunks4_i8`: single `len <=u 251` guard!
                assert_eq!(entry.matches("icmp ule").count(), 1, "{name}:\n{ir}");
            }
            // Exhaustive over all 256 u8 lengths (including wrap boundaries 251..=255).
            for len in 0u8..=255 {
                let args = [Val::i8(len as i8)];
                check_refines(&run_outcome(&orig, id, &args, 50_000), &run_outcome(&m, id, &args, 50_000))
                    .unwrap_or_else(|e| panic!("{name} len={len}: {e}"));
            }
        }
        // `three_i8`: test full range around `255 / 3 = 85` (overflow at `n = 86`!).
        {
            let orig = parse_module(three_i8).unwrap();
            verify_module(&orig).unwrap();
            let mut m = orig.clone();
            let id = m.decls.func_by_name("three_i8").unwrap();
            let cx = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
            assert!(run_pass("range_version", m.bodies[id.index()].as_mut().unwrap(), &cx));
            verify_module(&m).unwrap();
            let ir = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
            // Constant x0 subsumption: 3 checks share (a=3, len), so only 1 `imul` in guard!
            let entry = &ir[..ir.find("\nblock1(").unwrap()];
            assert_eq!(entry.matches("imul ").count(), 1, "expected 1 imul in guard:\n{ir}");
            for n in [0u8, 1, 2, 10, 84, 85, 86, 87, 127, 255] {
                for len in [0u8, 1, 2, 3, 4, 29, 30, 252, 253, 254, 255] {
                    let args = [Val::i8(n as i8), Val::i8(len as i8)];
                    check_refines(&run_outcome(&orig, id, &args, 50_000), &run_outcome(&m, id, &args, 50_000))
                        .unwrap_or_else(|e| panic!("three_i8 n={n} len={len}: {e}"));
                }
            }
        }
        // `step3_i8`: non-pow2 header step `3` with distinct bound `m` and slice `len`.
        {
            let orig = parse_module(step3_i8).unwrap();
            verify_module(&orig).unwrap();
            let mut m = orig.clone();
            let id = m.decls.func_by_name("step3_i8").unwrap();
            let cx = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
            assert!(run_pass("range_version", m.bodies[id.index()].as_mut().unwrap(), &cx));
            verify_module(&m).unwrap();
            for m_val in [0u8, 2, 3, 4, 6, 7, 251, 252, 253, 255] {
                for len in [0u8, 2, 3, 5, 6, 7, 251, 252, 255] {
                    let args = [Val::i8(m_val as i8), Val::i8(len as i8)];
                    check_refines(&run_outcome(&orig, id, &args, 50_000), &run_outcome(&m, id, &args, 50_000))
                        .unwrap_or_else(|e| panic!("step3_i8 m={m_val} len={len}: {e}"));
                }
            }
        }
    }

    /// Pure register-to-register backend intrinsics (like SSE4.2 `crc32_64`) do
    /// not block versioning, enabling 3-way parallel CRC loops to eliminate all
    /// in-loop bounds checks.
    #[test]
    fn pure_backend_intrinsic_crc32_loop_versions_cleanly() {
        let src = r#"
decl @panic_bounds(i64, i64) import cold noreturn
decl @__forge_x86_crc32_64(i64, i64) -> i64 import
func @crc_par3(i64, i64, i64, i64, i64, i64, i64) -> i64 export {
block0(p0: i64, l0: i64, p1: i64, l1: i64, p2: i64, l2: i64, c0: i64):
  z = iconst.i64 0
  jump block1(z, c0, z, z)
block1(i: i64, a0: i64, a1: i64, a2: i64):
  n = iconst.i64 1024
  go = icmp ult i, n
  brif go, block2, block6
block2:
  ok0 = icmp ult i, l0
  brif ok0, block3, block7
block3:
  sh = iconst.i64 3
  off = ishl i, sh
  q0 = iadd p0, off
  w0 = load.i64 notrap q0
  na0 = call @__forge_x86_crc32_64(a0, w0)
  ok1 = icmp ult i, l1
  brif ok1, block4, block8
block4:
  q1 = iadd p1, off
  w1 = load.i64 notrap q1
  na1 = call @__forge_x86_crc32_64(a1, w1)
  ok2 = icmp ult i, l2
  brif ok2, block5, block9
block5:
  q2 = iadd p2, off
  w2 = load.i64 notrap q2
  na2 = call @__forge_x86_crc32_64(a2, w2)
  one = iconst.i64 1
  inext = iadd i, one
  jump block1(inext, na0, na1, na2)
block6:
  t = bxor a0, a1
  r = bxor t, a2
  return r
block7: cold
  call @panic_bounds(i, l0)
  trap 1
block8: cold
  call @panic_bounds(i, l1)
  trap 1
block9: cold
  call @panic_bounds(i, l2)
  trap 1
}
"#;
        let mut m = parse_module(src).unwrap();
        verify_module(&m).unwrap();
        let id = m.decls.func_by_name("crc_par3").unwrap();
        let cx = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
        assert!(run_pass("range_version", m.bodies[id.index()].as_mut().unwrap(), &cx));
        verify_module(&m).unwrap();
        let ir = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
        // Original keeps 3 panic calls; fast copy has 0 panic calls and 3 crc32_64 calls.
        assert_eq!(ir.matches("call @panic_bounds").count(), 3, "{ir}");
        assert_eq!(ir.matches("call @__forge_x86_crc32_64").count(), 6, "{ir}");
    }

    /// Negative guard controls: non-constant scale, negative non-unit stride,
    /// zero stride, and statically wrap-unsafe headers must be rejected.
    #[test]
    fn negative_guards_reject_unsafe_affine_and_wrap_shapes() {
        let non_const_scale = r#"
decl @panic_bounds(i64, i64) import cold noreturn
func @neg_scale(i64, i64, i64) -> i64 export {
block0(n: i64, k: i64, len: i64):
  z = iconst.i64 0
  jump block1(z, z)
block1(i: i64, acc: i64):
  go = icmp ult i, n
  brif go, block2, block4
block2:
  idx = imul i, k
  ok = icmp ult idx, len
  brif ok, block3, block5
block3:
  one = iconst.i64 1
  inext = iadd i, one
  acc2 = iadd acc, idx
  jump block1(inext, acc2)
block4:
  return acc
block5: cold
  call @panic_bounds(idx, len)
  trap 1
}
"#;
        let neg_stride_2 = r#"
decl @panic_bounds(i64, i64) import cold noreturn
func @neg_stride(i64, i64, i64) -> i64 export {
block0(n: i64, base: i64, len: i64):
  z = iconst.i64 0
  jump block1(z, z)
block1(i: i64, acc: i64):
  go = icmp ult i, n
  brif go, block2, block4
block2:
  two = iconst.i64 2
  off = imul i, two
  idx = isub base, off
  ok = icmp ult idx, len
  brif ok, block3, block5
block3:
  one = iconst.i64 1
  inext = iadd i, one
  acc2 = iadd acc, idx
  jump block1(inext, acc2)
block4:
  return acc
block5: cold
  call @panic_bounds(idx, len)
  trap 1
}
"#;
        let wrap_unsafe_desc = r#"
decl @panic_bounds(i8, i8) import cold noreturn
func @bad_desc(i8) -> i8 export {
block0(len: i8):
  z = iconst.i8 0
  jump block1(z, z)
block1(i: i8, acc: i8):
  rem = isub len, i
  three = iconst.i8 3
  go = icmp uge rem, three
  brif go, block2, block4
block2:
  ok = icmp ult i, len
  brif ok, block3, block5
block3:
  four = iconst.i8 4
  inext = iadd i, four
  acc2 = iadd acc, i
  jump block1(inext, acc2)
block4:
  return acc
block5: cold
  call @panic_bounds(i, len)
  trap 1
}
"#;
        let wrap_unsafe_incl_umax = r#"
decl @panic_bounds(i8, i8) import cold noreturn
func @bad_incl(i8) -> i8 export {
block0(len: i8):
  z = iconst.i8 0
  jump block1(z, z)
block1(i: i8, acc: i8):
  umax = iconst.i8 -1
  go = icmp ule i, umax
  brif go, block2, block4
block2:
  ok = icmp ult i, len
  brif ok, block3, block5
block3:
  one = iconst.i8 1
  inext = iadd i, one
  acc2 = iadd acc, i
  jump block1(inext, acc2)
block4:
  return acc
block5: cold
  call @panic_bounds(i, len)
  trap 1
}
"#;
        let impure_call = r#"
decl @panic_bounds(i64, i64) import cold noreturn
decl @side_effect(i64) -> i64 import
func @impure_call(i64, i64) -> i64 export {
block0(n: i64, len: i64):
  z = iconst.i64 0
  jump block1(z, z)
block1(i: i64, acc: i64):
  go = icmp ult i, n
  brif go, block2, block4
block2:
  ok = icmp ult i, len
  brif ok, block3, block5
block3:
  v = call @side_effect(i)
  one = iconst.i64 1
  inext = iadd i, one
  acc2 = iadd acc, v
  jump block1(inext, acc2)
block4:
  return acc
block5: cold
  call @panic_bounds(i, len)
  trap 1
}
"#;
        for (name, src) in [
            ("neg_scale", non_const_scale),
            ("neg_stride", neg_stride_2),
            ("bad_desc", wrap_unsafe_desc),
            ("bad_incl", wrap_unsafe_incl_umax),
            ("impure_call", impure_call),
        ] {
            let mut m = parse_module(src).unwrap();
            verify_module(&m).unwrap();
            let id = m.decls.func_by_name(name).unwrap();
            let cx = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
            assert!(
                !run_pass("range_version", m.bodies[id.index()].as_mut().unwrap(), &cx),
                "{name} must not be versioned"
            );
            verify_module(&m).unwrap();
        }
    }

    /// Scalar tails after a fully-unrolled straight-line SIMD body or a
    /// `runroll`-cloned SIMD loop merging into a shared exit must not be
    /// versioned (even when the scalar tail bound is an in-header constant).
    #[test]
    fn skips_unrolled_and_runrolled_vector_tail_loops() {
        let unrolled_tail = r#"
decl @panic_bounds(i64, i64) import cold noreturn
func @unrolled_tail(i64, i64, i64, i64) export {
block0(dst: i64, dlen: i64, src: i64, slen: i64):
  z = iconst.i64 0
  c31 = iconst.i64 31
  ok_s = icmp ugt slen, c31
  ok_d = icmp ugt dlen, c31
  ok = band ok_s, ok_d
  brif ok, block1, block2(z)
block1:
  v1 = vconst 0x101010101010101, 0x101010101010101
  x0 = load.v128 notrap src
  x1 = load.v128 notrap src+16
  y0 = viadd.i8x16 x0, v1
  y1 = viadd.i8x16 x1, v1
  store notrap y0, dst
  store notrap y1, dst+16
  c32 = iconst.i64 32
  jump block2(c32)
block2(start: i64):
  jump block3(start)
block3(i: i64):
  n = iconst.i64 32
  go = icmp ult i, n
  brif go, block4, block6
block4:
  in_s = icmp ult i, slen
  brif in_s, block5, block7
block5:
  in_d = icmp ult i, dlen
  brif in_d, block8, block9
block8:
  ps = iadd src, i
  pd = iadd dst, i
  v = load.i8 notrap ps
  one8 = iconst.i8 1
  w = iadd v, one8
  store notrap w, pd
  one = iconst.i64 1
  inext = iadd i, one
  jump block3(inext)
block6:
  return
block7: cold
  call @panic_bounds(i, slen)
  trap 1
block9: cold
  call @panic_bounds(i, dlen)
  trap 1
}
"#;
        let runrolled_tail = r#"
decl @panic_bounds(i64, i64) import cold noreturn
func @runrolled_tail(i64, i64, i64, i64) export {
block0(dst: i64, dlen: i64, src: i64, slen: i64):
  z = iconst.i64 0
  c31 = iconst.i64 31
  c32 = iconst.i64 32
  ok_s = icmp ugt slen, c31
  ok_d = icmp ugt dlen, c31
  ok = band ok_s, ok_d
  brif ok, block1(z), block6(z)
block1(vi: i64):
  more4 = icmp ne vi, c32
  brif more4, block2, block3(vi)
block2:
  sh = iconst.i64 2
  off = ishl vi, sh
  ps = iadd src, off
  pd = iadd dst, off
  vx = load.v128 notrap ps
  store notrap vx, pd
  step = iconst.i64 32
  vnext = iadd vi, step
  cont = icmp ne vnext, c32
  brif cont, block1(vnext), block5
block3(ri: i64):
  jump block4(ri)
block4(vj: i64):
  sh2 = iconst.i64 2
  off2 = ishl vj, sh2
  ps2 = iadd src, off2
  pd2 = iadd dst, off2
  vx2 = load.v128 notrap ps2
  store notrap vx2, pd2
  four = iconst.i64 4
  vjnext = iadd vj, four
  cont2 = icmp ne vjnext, c32
  brif cont2, block4(vjnext), block5
block5:
  jump block6(c32)
block6(start: i64):
  jump block7(start)
block7(i: i64):
  n = iconst.i64 32
  go = icmp ult i, n
  brif go, block8, block11
block8:
  in_s = icmp ult i, slen
  brif in_s, block9, block12
block9:
  in_d = icmp ult i, dlen
  brif in_d, block10, block13
block10:
  sh3 = iconst.i64 2
  off3 = ishl i, sh3
  ps3 = iadd src, off3
  pd3 = iadd dst, off3
  x = load.i32 notrap ps3
  store notrap x, pd3
  one = iconst.i64 1
  inext = iadd i, one
  jump block7(inext)
block11:
  return
block12: cold
  call @panic_bounds(i, slen)
  trap 1
block13: cold
  call @panic_bounds(i, dlen)
  trap 1
}
"#;
        for (name, src) in [("unrolled_tail", unrolled_tail), ("runrolled_tail", runrolled_tail)] {
            let mut m = parse_module(src).unwrap();
            verify_module(&m).unwrap();
            let id = m.decls.func_by_name(name).unwrap();
            let cx = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
            assert!(
                !run_pass("range_version", m.bodies[id.index()].as_mut().unwrap(), &cx),
                "{name} must not be versioned"
            );
            verify_module(&m).unwrap();
        }
    }

    #[test]
    fn wave32_u32_to_usize_widened_iv_and_o2_opt_size_bounds() {
        let src = r#"
decl @panic_bounds(i64, i64) import cold noreturn
data @vals local rodata align 4 = "\01\00\00\00\02\00\00\00\03\00\00\00\04\00\00\00\05\00\00\00\06\00\00\00\07\00\00\00\08\00\00\00"
func @sum_u32_iv(i64, i64, i32, i32) -> i32 export {
block0(base: i64, len: i64, start: i32, end: i32):
  z = iconst.i32 0
  jump block1(start, z)
block1(i: i32, acc: i32):
  go = icmp ult i, end
  brif go, block2, block5
block2:
  i64v = uext.i64 i
  ok = icmp ult i64v, len
  brif ok, block3, block4
block3:
  sh = iconst.i64 2
  off = ishl i64v, sh
  p = iadd base, off
  v = load.i32 notrap p
  acc2 = iadd acc, v
  one = iconst.i32 1
  i2 = iadd i, one
  jump block1(i2, acc2)
block4: cold
  call @panic_bounds(i64v, len)
  trap 1
block5:
  return acc
}
func @drive(i64, i32, i32) -> i32 export {
block0(len: i64, start: i32, end: i32):
  p = symbol_addr @vals
  r = call @sum_u32_iv(p, len, start, end)
  return r
}
"#;
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        // O2 with OptSize::Size must skip range_version.
        {
            let mut ms = orig.clone();
            let id = ms.decls.func_by_name("sum_u32_iv").unwrap();
            ms.bodies[id.index()].as_mut().unwrap().opt_size = forge_ir::OptSize::Size;
            let cx = PassCtx { decls: &ms.decls, level: OptLevel::O2, attrs: None };
            assert!(!run_pass("range_version", ms.bodies[id.index()].as_mut().unwrap(), &cx));
        }
        // O2 (OptSize::None) and O3 version cleanly with `uext.i64` in the guard.
        for level in [OptLevel::O2, OptLevel::O3] {
            let mut opt = orig.clone();
            let id = opt.decls.func_by_name("sum_u32_iv").unwrap();
            let cx = PassCtx { decls: &opt.decls, level, attrs: None };
            assert!(run_pass("range_version", opt.bodies[id.index()].as_mut().unwrap(), &cx));
            verify_module(&opt).unwrap();
            let ir = forge_ir::print::function_to_string(opt.body(id).unwrap(), Some(&opt.decls));
            assert!(ir.contains("uext.i64"), "{level:?}: expected uext.i64 in guard:\n{ir}");
            let did = orig.decls.func_by_name("drive").unwrap();
            for (len, start, end) in [(8, 0, 0), (8, 0, 8), (8, 2, 7), (8, 5, 2), (4, 0, 6), (4, 3, 5)] {
                let args = [Val::i64(len), Val::i32(start), Val::i32(end)];
                check_refines(&run_outcome(&orig, did, &args, 50_000), &run_outcome(&opt, did, &args, 50_000))
                    .unwrap_or_else(|e| panic!("{level:?} len={len} start={start} end={end}: {e}"));
            }
        }
    }
}
