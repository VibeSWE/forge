//! Full unrolling of small loops with a constant trip count (O3).
//!
//! Handles loops whose only exit is the header's `brif` on
//! `icmp cc i, N` (either operand order; with constant bounds also
//! `icmp cc i + k, N`, the test of `while i + 1 < N`, which reads two
//! elements a trip), where `i` is a header param that
//! starts at a constant and every back edge advances it by the same constant
//! `iadd`/`isub`, `imul`, `ishl`, `ushr`, or `sshr` step (including the value
//! result of checked add/sub), and `N` is a constant. The trip count is found
//! by simulating the induction variable (bounded). The loop body is cloned once per
//! iteration (back edges go to the next copy's header) followed by a final
//! header copy that jumps to the exit; constant folding and CFG
//! simplification then clean up the copies.
//! Short AArch64 loops can also unroll via a private stack cursor.
//!
//! A loop of two or more trips must also be worth its copies (see
//! [`worth_copying`]); one trip never grows the code:
//! * a loop that calls a function on its hot path gets the small
//!   [`CALL_BUDGET`]: the call costs far more than the loop test the copies
//!   save, and every copy repeats the argument setup;
//! * an outer loop is unrolled only when that gives each inner loop a trip
//!   count the next round can count (`for j in i + 1..5`); otherwise the
//!   copies only repeat inner loops that stay loops;
//! * a cold loop is not copied at all.
//!
//! `FORGE_UNROLL=k=v,...` changes the limits without a rebuild (A/B runs):
//! `legacy` (none of the three rules above), `calls=N` (the call budget),
//! `nest=0` (outer loops whatever their inner loops), `budget=N` (the O3
//! budget), `log` (print the verdict on each loop of two or more trips to
//! stderr: function, header, trips, size, `copied` or the rule that
//! refused it).

use std::sync::OnceLock;

use forge_ir::analysis::{Cfg, DomTree, Loop, LoopInfo};
use forge_ir::*;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::util::*;
use crate::{OptLevel, PassCtx, fold};

/// Instructions of the copies, `(trips + 1) * size`, allowed for a loop that
/// calls a function outside its cold paths (see [`hot_call`]).
/// Default is uncapped (`usize::MAX`): capping at 64 saved only ~1.1 KB on
/// `forge-opt` while adding +0.89% retired instructions on `realworld`,
/// whereas the `nest` and `cold` rules alone save ~38 KB at zero instruction
/// cost. Override with `FORGE_UNROLL=calls=N` for A/B experiments.
const CALL_BUDGET: usize = usize::MAX;

/// What a full unrolling may cost.
#[derive(Copy, Clone, Debug)]
pub struct Limits {
    /// Trips at most.
    pub max_trips: u32,
    /// Instructions of the copies, `(trips + 1) * size`, at most.
    pub budget: usize,
    /// The same, for a loop with a call on its hot path.
    pub call_budget: usize,
    /// Outer loops only when unrolling them makes their inner loops
    /// countable (see [`inner_loop_folds`]).
    pub nest: bool,
    /// Cold loops only when they run once at most.
    pub cold: bool,
    /// Allow a proven stack cursor to drive a short array loop.
    pub stack_cursor: bool,
}

/// `FORGE_UNROLL` (see the module documentation).
struct Knobs {
    legacy: bool,
    calls: Option<usize>,
    nest: bool,
    budget: Option<usize>,
    log: bool,
}

fn knobs() -> &'static Knobs {
    static K: OnceLock<Knobs> = OnceLock::new();
    K.get_or_init(|| {
        let mut k = Knobs { legacy: false, calls: None, nest: true, budget: None, log: false };
        let s = std::env::var("FORGE_UNROLL").unwrap_or_default();
        for kv in s.split(',') {
            let (key, val) = kv.split_once('=').unwrap_or((kv, "1"));
            let val = val.trim();
            match key.trim() {
                "legacy" => k.legacy = val != "0",
                "calls" => k.calls = val.parse().ok(),
                "nest" => k.nest = val != "0",
                "budget" => k.budget = val.parse().ok(),
                "log" => k.log = val != "0",
                _ => {}
            }
        }
        k
    })
}

/// The limits at `level`.
pub fn limits(level: OptLevel) -> Limits {
    let k = knobs();
    let (max_trips, budget) = match level {
        OptLevel::O3 => (16, k.budget.unwrap_or(400)),
        _ => (8, 48),
    };
    if k.legacy {
        return Limits { max_trips, budget, call_budget: usize::MAX, nest: false, cold: false, stack_cursor: false };
    }
    Limits { max_trips, budget, call_budget: k.calls.unwrap_or(CALL_BUDGET), nest: k.nest, cold: true, stack_cursor: level == OptLevel::O3 }
}

/// Unroll rounds [`run`] replays: unrolling an outer loop gives its inner
/// loops constant bounds, and their copies another trip count to count.
const ROUNDS: usize = 4;

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    let lim = limits(cx.level);
    // Unrolling an outer loop gives its inner loops constant bounds (e.g.
    // `for i in 0..5 { for j in i+1..5 {..} }` or 3-level Hadamard nests);
    // fold constants and retry.
    let mut changed = false;
    for _ in 0..ROUNDS {
        if !unroll(f, cx.decls, &lim) {
            break;
        }
        changed = true;
        // Copies' header params have one constant incoming value; CFG
        // simplification turns them into constants, then fold.
        crate::run_pass("cfg_simplify", f, cx);
        crate::run_pass("instcombine", f, cx);
        crate::run_pass("dce", f, cx);
    }
    changed
}

struct Plan {
    header: Block,
    blocks: Vec<Block>,
    trips: u32,
    /// When true, `trips` is an upper bound on the runtime trip count: copies
    /// `0..trips` keep the header's exit branch, and copy `trips` exits
    /// unconditionally.
    guarded: bool,
    /// Edge of the header's brif that exits the loop (0 = then, 1 = else).
    exit_edge: usize,
    iv: Value,
    /// A zero-based stack cursor whose value is the copy number.
    cursor_load: Option<Inst>,
    /// Loop values used outside the loop, with the exit target that
    /// dominates those uses (see [`exit_values`]).
    carried: Vec<(Block, Value)>,
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
enum IvStep {
    Add(u128),
    Shl(u32),
    Mul(u128),
    Ushr(u32),
    Sshr(u32),
    /// `iv - (iv >> amt)` (halving loops such as `slice::binary_search`).
    SubUshr(u32),
}

/// Extracts a constant induction step advancing `iv` to `arg`.
fn iv_const_step(f: &Function, iv: Value, ty: Type, arg: Value) -> Option<IvStep> {
    let arg = f.resolve(arg);
    let ValueDef::Result(inst, res_idx) = f.value_def(arg) else { return None };
    match *f.inst(inst) {
        InstData::Binary { op: BinaryOp::Iadd, args: [x, y] }
        | InstData::Overflow { op: OverflowOp::Uadd | OverflowOp::Sadd, args: [x, y] }
            if res_idx == 0 =>
        {
            if strip_nonnull(f, x) == iv && strip_nonnull(f, y) == iv {
                return Some(IvStep::Shl(1));
            }
            let k = if strip_nonnull(f, x) == iv {
                y
            } else if strip_nonnull(f, y) == iv {
                x
            } else {
                return None;
            };
            Some(IvStep::Add(const_expr(f, k, 0)?))
        }
        InstData::Binary { op: BinaryOp::Isub, args: [x, y] }
        | InstData::Overflow { op: OverflowOp::Usub | OverflowOp::Ssub, args: [x, y] }
            if res_idx == 0 && strip_nonnull(f, x) == iv =>
        {
            if let Some(s) = const_expr(f, y, 0) {
                Some(IvStep::Add(mask(ty, s.wrapping_neg())))
            } else if let Some(&InstData::Binary { op: BinaryOp::Ushr, args: [ux, uy] }) = f.value_inst_data(f.resolve(y))
                && strip_nonnull(f, ux) == iv
                && let Some(s) = const_expr(f, uy, 0)
            {
                let amt = (s as u32) & (ty.bits() - 1);
                (amt > 0).then_some(IvStep::SubUshr(amt))
            } else {
                None
            }
        }
        InstData::Binary { op: BinaryOp::Ishl, args: [x, y] } if res_idx == 0 && strip_nonnull(f, x) == iv => {
            let s = const_expr(f, y, 0)?;
            let amt = (s as u32) & (ty.bits() - 1);
            (amt > 0).then_some(IvStep::Shl(amt))
        }
        InstData::Binary { op: BinaryOp::Imul, args: [x, y] } if res_idx == 0 => {
            let k = if strip_nonnull(f, x) == iv {
                y
            } else if strip_nonnull(f, y) == iv {
                x
            } else {
                return None;
            };
            let s = const_expr(f, k, 0)?;
            (s > 1).then_some(IvStep::Mul(s))
        }
        InstData::Binary { op: BinaryOp::Ushr, args: [x, y] } if res_idx == 0 && strip_nonnull(f, x) == iv => {
            let s = const_expr(f, y, 0)?;
            let amt = (s as u32) & (ty.bits() - 1);
            (amt > 0).then_some(IvStep::Ushr(amt))
        }
        InstData::Binary { op: BinaryOp::Sshr, args: [x, y] } if res_idx == 0 && strip_nonnull(f, x) == iv => {
            let s = const_expr(f, y, 0)?;
            let amt = (s as u32) & (ty.bits() - 1);
            (amt > 0).then_some(IvStep::Sshr(amt))
        }
        _ => None,
    }
}

/// Whether `v` derives from a local `StackSlot` address (through `stack_addr`,
/// `nonnull`, constant/dynamic `iadd`/`isub`, or a loop header parameter whose
/// entry value derives from a `StackSlot`).
fn addr_is_stack_slot(f: &Function, header: Block, init_args: ValueList, v: Value, depth: u32) -> bool {
    if depth >= 8 {
        return false;
    }
    let v = strip_nonnull(f, v);
    match f.value_def(v) {
        ValueDef::Param(b, idx) if b == header => {
            let init = f.resolve(f.list(init_args)[idx as usize]);
            addr_is_stack_slot(f, header, init_args, init, depth + 1)
        }
        ValueDef::Result(i, _) => match *f.inst(i) {
            InstData::StackAddr { .. } => true,
            InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } => {
                addr_is_stack_slot(f, header, init_args, x, depth + 1)
                    || addr_is_stack_slot(f, header, init_args, y, depth + 1)
            }
            InstData::Binary { op: BinaryOp::Isub, args: [x, _] } => {
                addr_is_stack_slot(f, header, init_args, x, depth + 1)
            }
            _ => false,
        },
        _ => false,
    }
}

/// True if the loop accesses a local `StackSlot` at an IV-derived address
/// (e.g. `weights[j]` or `&mut weights[..n]`), so full unrolling turns dynamic
/// stack accesses into constant-offset accesses that SROA can promote to SSA.
fn indexes_stack_slot_by_iv(f: &Function, header: Block, init_args: ValueList, blocks: &[Block], fc: &FoldCx) -> bool {
    for &b in blocks {
        for &i in f.block_insts(b) {
            let addr = match *f.inst(i) {
                InstData::Load { addr, .. } | InstData::Store { addr, .. } => addr,
                _ => continue,
            };
            if fc.class(f, addr, false, 0) == Fold::Iv && addr_is_stack_slot(f, header, init_args, addr, 0) {
                return true;
            }
        }
    }
    false
}

/// Computes a tight upper bound on `n` at loop header `h` from `umax` and
/// dominating branch guards (`n < K`, `n <= K`, etc.).
fn tighten_loop_bound(
    f: &Function,
    cfg: &Cfg,
    dt: &DomTree,
    h: Block,
    n: Value,
    signed_stay: bool,
    umax_cache: &mut Option<Vec<u128>>,
) -> u128 {
    let ty = f.value_type(n);
    let full = mask(ty, u128::MAX);
    let smax = fold::signed_max_bits(ty);
    let umax = umax_cache.get_or_insert_with(|| {
        let mut v = Vec::new();
        crate::cse::compute_acyclic_umax(f, Some(cfg), &dt.rpo, &mut v);
        v
    });
    let mut bound = umax.get(n.index()).copied().unwrap_or(full).min(full);
    // A guard on a length also bounds a chunk count such as (len + 3) >> 2.
    // Keep the bias unsigned. A possible wrap must give the full range before
    // shifting, since shifting the wrapped endpoint could underestimate it.
    let shifted = match f.value_inst_data(n) {
        Some(&InstData::Binary { op: BinaryOp::Ushr, args: [x, shift] }) => {
            match (affine(f, x), iconst_of(f, shift)) {
                ((AffBase::Val(base), bias), Some((_, k))) if k < u128::from(ty.bits()) => {
                    Some((base, mask(ty, bias as u128), k))
                }
                _ => None,
            }
        }
        _ => None,
    };
    let mut cur = h;
    for _ in 0..64 {
        let Some(p) = dt.idom(cur) else { break };
        if cfg.preds(cur) == [p]
            && let Some(t) = f.terminator(p)
            && let InstData::Brif { cond, then_dest, else_dest } = *f.inst(t)
            && then_dest.block != else_dest.block
            && let Some(&InstData::Icmp { cc: gcc, args: [gx, gy] }) = f.value_inst_data(f.resolve(cond))
        {
            let eff = if then_dest.block == cur { gcc } else { gcc.inverse() };
            let (gx, gy) = (f.resolve(gx), f.resolve(gy));
            let mut tighten = |lhs: Value, c: IntCC, rhs: Value| {
                let direct = lhs == n;
                if !direct && !shifted.is_some_and(|(base, _, _)| lhs == base) {
                    return;
                }
                let Some((_, kval)) = iconst_of(f, rhs) else { return };
                // A signed upper bound on the input does not bound its logical shift.
                let signed_ok = direct && (signed_stay || bound <= smax);
                let max = match c {
                    IntCC::Ult if kval > 0 => kval - 1,
                    IntCC::Ule | IntCC::Eq => kval,
                    IntCC::Slt if signed_ok && sext(ty, kval) > 0 => kval - 1,
                    IntCC::Sle if signed_ok && sext(ty, kval) >= 0 => kval,
                    _ => return,
                };
                if direct {
                    bound = bound.min(max);
                } else if let Some((_, bias, shift)) = shifted {
                    bound = bound.min((max + bias).min(full) >> shift);
                }
            };
            tighten(gx, eff, gy);
            tighten(gy, eff.swap(), gx);
        }
        cur = p;
    }
    bound
}

/// Computes a statically-bounded maximum trip count for a small innermost loop
/// `for iv in init..n` (step > 0) when `n` is loop-invariant and bounded by
/// `umax` or dominating guards (`n <= 8`, `umin(n, 8)`, conditional-increment
/// chain, etc.).
#[allow(clippy::too_many_arguments)]
fn bounded_guarded_trips(
    f: &Function,
    decls: &ModuleDecls,
    cfg: &Cfg,
    dt: &DomTree,
    li: &LoopInfo,
    l: &Loop,
    in_loop: &BitSet,
    init_args: ValueList,
    iv: Value,
    init: u128,
    step: u128,
    n: Value,
    cc: IntCC,
    iv_left: bool,
    exit_edge: usize,
    size: usize,
    lim: &Limits,
    umax_cache: &mut Option<Vec<u128>>,
) -> Option<u32> {
    const MAX_GUARDED_TRIPS: u32 = 8;
    const MAX_GUARDED_BODY: usize = 32;
    const MAX_GUARDED_BUDGET: usize = 224;
    const MAX_GUARDED_SROA_BODY: usize = 64;
    const MAX_GUARDED_SROA_BUDGET: usize = 540;
    let h = l.header;
    let ty = f.value_type(iv);
    if !ty.is_int() || ty.bits() > 64 || f.value_type(n) != ty {
        return None;
    }
    if step == 0 || step > 8 || size > MAX_GUARDED_SROA_BODY || f.blocks[h.index()].cold {
        return None;
    }
    // Innermost loops only.
    if li.loops.iter().any(|o| o.header != h && in_loop.contains(o.header.index())) {
        return None;
    }
    // `n` must be defined outside the loop.
    match f.value_def(n) {
        ValueDef::Param(b, _) if in_loop.contains(b.index()) => return None,
        ValueDef::Result(ni, _) if l.blocks.iter().any(|&b| f.block_insts(b).contains(&ni)) => return None,
        ValueDef::Alias(_) => return None,
        _ => {}
    }
    let stay_cc = {
        let c = if iv_left { cc } else { cc.swap() };
        if exit_edge == 1 { c } else { c.inverse() }
    };
    if !matches!(stay_cc, IntCC::Ult | IntCC::Ule | IntCC::Slt | IntCC::Sle | IntCC::Ne) {
        return None;
    }
    let signed_stay = matches!(stay_cc, IntCC::Slt | IntCC::Sle);
    let full = mask(ty, u128::MAX);
    let smax = fold::signed_max_bits(ty);
    let bound = tighten_loop_bound(f, cfg, dt, h, n, signed_stay, umax_cache);
    let max_trips = lim.max_trips.min(MAX_GUARDED_TRIPS) as u128;
    let max_k: u128 = match stay_cc {
        IntCC::Ult => {
            if init >= bound {
                0
            } else {
                let k = (bound - init).div_ceil(step);
                if k > max_trips || init.checked_add(k * step).is_none_or(|end| end > full) {
                    return None;
                }
                k
            }
        }
        IntCC::Ule => {
            let strict = bound.checked_add(1).filter(|&s| s <= full)?;
            if init >= strict {
                0
            } else {
                let k = (strict - init).div_ceil(step);
                if k > max_trips || init.checked_add(k * step).is_none_or(|end| end > full) {
                    return None;
                }
                k
            }
        }
        IntCC::Slt => {
            if sext(ty, init) < 0 || bound > smax {
                return None;
            }
            if init >= bound {
                0
            } else {
                let k = (bound - init).div_ceil(step);
                if k > max_trips || init.checked_add(k * step).is_none_or(|end| end > smax) {
                    return None;
                }
                k
            }
        }
        IntCC::Sle => {
            if sext(ty, init) < 0 || bound >= smax {
                return None;
            }
            let strict = bound + 1;
            if init >= strict {
                0
            } else {
                let k = (strict - init).div_ceil(step);
                if k > max_trips || init.checked_add(k * step).is_none_or(|end| end > smax) {
                    return None;
                }
                k
            }
        }
        IntCC::Ne => {
            if step != 1 || init != 0 || bound > max_trips {
                return None;
            }
            bound
        }
        _ => return None,
    };
    let trips = max_k as u32;
    let fc = FoldCx::new(f, h, &l.blocks, in_loop, iv);
    let unlocks_sroa = indexes_stack_slot_by_iv(f, h, init_args, &l.blocks, &fc);
    let max_body = if unlocks_sroa { MAX_GUARDED_SROA_BODY } else { MAX_GUARDED_BODY };
    if size > max_body {
        return None;
    }
    let budget = if unlocks_sroa && lim.budget >= 400 && knobs().budget.is_none() {
        MAX_GUARDED_SROA_BUDGET
    } else if unlocks_sroa {
        lim.budget.min(MAX_GUARDED_SROA_BUDGET)
    } else {
        lim.budget.min(MAX_GUARDED_BUDGET)
    };
    if (trips as usize + 1) * size > budget {
        return None;
    }
    if trips >= 2 && hot_call(f, decls, &l.blocks, &fc) {
        return None;
    }
    Some(trips)
}

/// Computes a statically-bounded maximum trip count for a small innermost
/// pointer-iterator loop (`for p in base..base + count * step`) where `count`
/// is loop-invariant and bounded (`<= 8`).
#[allow(clippy::too_many_arguments)]
fn bounded_guarded_ptr_trips(
    f: &Function,
    decls: &ModuleDecls,
    cfg: &Cfg,
    dt: &DomTree,
    li: &LoopInfo,
    l: &Loop,
    in_loop: &BitSet,
    init_args: ValueList,
    iv: Value,
    init_v: Value,
    step: u128,
    n: Value,
    cc: IntCC,
    iv_left: bool,
    exit_edge: usize,
    size: usize,
    lim: &Limits,
    umax_cache: &mut Option<Vec<u128>>,
) -> Option<u32> {
    const MAX_GUARDED_TRIPS: u32 = 8;
    const MAX_GUARDED_BODY: usize = 32;
    const MAX_GUARDED_BUDGET: usize = 224;
    const MAX_GUARDED_SROA_BODY: usize = 64;
    const MAX_GUARDED_SROA_BUDGET: usize = 540;
    let h = l.header;
    let ty = f.value_type(iv);
    if ty != f.ptr_ty() || f.value_type(n) != ty || step == 0 || step > 16 || size > MAX_GUARDED_SROA_BODY || f.blocks[h.index()].cold {
        return None;
    }
    if li.loops.iter().any(|o| o.header != h && in_loop.contains(o.header.index())) {
        return None;
    }
    let stay_cc = {
        let c = if iv_left { cc } else { cc.swap() };
        if exit_edge == 1 { c } else { c.inverse() }
    };
    if !matches!(stay_cc, IntCC::Ne | IntCC::Ult) {
        return None;
    }
    let outside = |v: Value| match f.value_def(v) {
        ValueDef::Param(b, _) => !in_loop.contains(b.index()),
        ValueDef::Result(ni, _) => !l.blocks.iter().any(|&b| f.block_insts(b).contains(&ni)),
        ValueDef::Alias(_) => false,
    };
    if !outside(n) {
        return None;
    }
    let (bi, init_off) = affine(f, init_v);
    if bi == AffBase::Const {
        return None;
    }
    let &InstData::Binary { op: BinaryOp::Iadd, args: [nx, ny] } = f.value_inst_data(strip_nonnull(f, n))? else {
        return None;
    };
    let delta = if affine(f, nx) == (bi, init_off) {
        f.resolve(ny)
    } else if affine(f, ny) == (bi, init_off) {
        f.resolve(nx)
    } else {
        return None;
    };
    // Extract element `count` such that `delta == count * step`.
    let count = if step == 1 {
        delta
    } else {
        match *f.value_inst_data(delta)? {
            InstData::Binary { op: BinaryOp::Ishl, args: [cnt, sh] }
                if step.is_power_of_two() && iconst_of(f, sh).is_some_and(|(_, k)| k == step.trailing_zeros() as u128) =>
            {
                f.resolve(cnt)
            }
            InstData::Binary { op: BinaryOp::Imul, args: [a, b] } if iconst_of(f, b).is_some_and(|(_, k)| k == step) => {
                f.resolve(a)
            }
            InstData::Binary { op: BinaryOp::Imul, args: [a, b] } if iconst_of(f, a).is_some_and(|(_, k)| k == step) => {
                f.resolve(b)
            }
            _ => return None,
        }
    };
    if !outside(count) || !f.value_type(count).is_int() || f.value_type(count).bits() > 64 {
        return None;
    }
    let bound = tighten_loop_bound(f, cfg, dt, h, count, false, umax_cache);
    let max_trips = lim.max_trips.min(MAX_GUARDED_TRIPS) as u128;
    let full = mask(ty, u128::MAX);
    if bound > max_trips || bound.checked_mul(step).is_none_or(|bytes| bytes >= full) {
        return None;
    }
    let trips = bound as u32;
    let fc = FoldCx::new(f, h, &l.blocks, in_loop, iv);
    let unlocks_sroa = indexes_stack_slot_by_iv(f, h, init_args, &l.blocks, &fc);
    let max_body = if unlocks_sroa { MAX_GUARDED_SROA_BODY } else { MAX_GUARDED_BODY };
    if size > max_body {
        return None;
    }
    let budget = if unlocks_sroa && lim.budget >= 400 && knobs().budget.is_none() {
        MAX_GUARDED_SROA_BUDGET
    } else if unlocks_sroa {
        lim.budget.min(MAX_GUARDED_SROA_BUDGET)
    } else {
        lim.budget.min(MAX_GUARDED_BUDGET)
    };
    if (trips as usize + 1) * size > budget {
        return None;
    }
    if trips >= 2 && hot_call(f, decls, &l.blocks, &fc) {
        return None;
    }
    Some(trips)
}

/// `array.into_iter().enumerate()` may keep its cursor in the same
/// stack slot as the array it indexes. That dynamic access prevents
/// SROA until we have unrolled the loop.
#[allow(clippy::too_many_arguments)]
fn stack_cursor(
    f: &Function, cfg: &Cfg, dt: &DomTree, l: &Loop, in_loop: &BitSet, pre: Block, init_args: ValueList,
    exit_edge: usize, size: usize, lim: &Limits, aliases: &mut Option<crate::alias::AliasInfo>,
) -> Option<(Inst, u32)> {
    use crate::alias::{AliasInfo, Base, loc};
    let h = l.header;
    let &[load, cmp, br] = f.block_insts(h) else { return None };
    let InstData::Load { ty: Type::I64, flags, addr, offset } = *f.inst(load) else { return None };
    let InstData::Icmp { cc, args: [a, b] } = *f.inst(cmp) else { return None };
    let InstData::Brif { cond, .. } = *f.inst(br) else { return None };
    let iv = f.first_result(load);
    if flags.contains(MemFlags::VOLATILE) || f.resolve(iv) != iv || f.resolve(cond) != f.first_result(cmp)
        || !matches!((cc, exit_edge), (IntCC::Eq, 0) | (IntCC::Ne, 1)) {
        return None;
    }
    let bound = if f.resolve(a) == iv { b } else if f.resolve(b) == iv { a } else { return None };
    let trips = u32::try_from(iconst_sext(f, bound)?).ok()?;
    let cursor = loc(f, addr, offset.into(), 8);
    let Base::Slot(slot) = cursor.base else { return None };
    if !(2..=4).contains(&trips) || trips > lim.max_trips || (trips as usize + 1) * size > lim.budget
        || cursor.off < 0 || cursor.off > i64::from(f.slots[slot.index()].size) - 8 || cfg.preds(h).len() != 2 {
        return None;
    }
    let latch = *cfg.preds(h).iter().find(|&&b| b != pre)?;
    let fc = FoldCx::new(f, h, &l.blocks, in_loop, iv);
    if !indexes_stack_slot_by_iv(f, h, init_args, &l.blocks, &fc) {
        return None;
    }
    // The last write on entry must initialize the entire cursor. The
    // only overlapping write in the loop must run on every backedge.
    let alias = aliases.get_or_insert_with(|| AliasInfo::compute_with_order(f, &dt.rpo));
    if !alias.is_private(cursor.base) {
        return None;
    }
    // None rejects the loop; Some(None) leaves the cursor unchanged.
    let write = |i| match *f.inst(i) {
        InstData::Store { flags, value, addr, offset } => {
            let w = loc(f, addr, offset.into(), f.value_type(value).bytes().into());
            if !alias.may_alias(&cursor, &w) {
                Some(None)
            } else if w == cursor && !flags.contains(MemFlags::VOLATILE) && f.value_type(value) == Type::I64 {
                Some(Some(f.resolve(value)))
            } else {
                None
            }
        }
        InstData::Load { .. } | InstData::Jump { .. } | InstData::Brif { .. } => Some(None),
        d if d.is_pure() => Some(None),
        _ => None,
    };
    let mut before = f.block_insts(pre).iter().rev();
    let init = loop {
        if let Some(v) = write(*before.next()?)? {
            break v;
        }
    };
    if iconst_sext(f, init) != Some(0) {
        return None;
    }
    let mut updated = false;
    for &b in &l.blocks {
        for &i in f.block_insts(b) {
            if let Some(v) = write(i)? {
                if updated || !dt.dominates(b, latch) || !matches!(iv_const_step(f, iv, Type::I64, v), Some(IvStep::Add(1))) {
                    return None;
                }
                updated = true;
            }
        }
    }
    updated.then_some((load, trips))
}

#[allow(clippy::too_many_arguments)]
fn analyze(
    f: &Function,
    decls: &ModuleDecls,
    cfg: &Cfg,
    dt: &DomTree,
    li: &LoopInfo,
    l: &Loop,
    lim: &Limits,
    log: bool,
    umax_cache: &mut Option<Vec<u128>>,
    aliases: &mut Option<crate::alias::AliasInfo>,
) -> Option<Plan> {
    let (max_trips, budget) = (lim.max_trips, lim.budget);
    let h = l.header;
    let mut in_loop = BitSet::new(f.blocks.len());
    for &b in &l.blocks {
        in_loop.insert(b.index());
    }
    // Nested loops are cloned along with the outer body (their own trip
    // counts are handled by a later round); `size` counts all their blocks.
    let size: usize = l.blocks.iter().map(|&b| f.block_insts(b).len()).sum();
    // The header's exit, plus possibly early exits from the body (e.g.
    // `iter().any(..)` over a constant array). With early exits, no value
    // defined in the loop may be used outside it except through branch
    // arguments: each copy passes its own values on its own exit edges.
    let mut early_exit = false;
    for &b in &l.blocks {
        for s in f.successors(b) {
            if !in_loop.contains(s.index()) && b != h {
                early_exit = true;
            }
        }
    }
    let t = f.terminator(h)?;
    let InstData::Brif { cond, then_dest, else_dest } = *f.inst(t) else { return None };
    let (tin, ein) = (in_loop.contains(then_dest.block.index()), in_loop.contains(else_dest.block.index()));
    if tin == ein {
        return None;
    }
    let exit_edge = if tin { 1 } else { 0 };
    // One entering edge.
    let outside: SmallVec<[Block; 2]> = cfg.preds(h).iter().copied().filter(|p| !in_loop.contains(p.index())).collect();
    if outside.len() != 1 {
        return None;
    }
    let pt = f.terminator(outside[0])?;
    let mut entry_edges = 0;
    let mut init_args: Option<ValueList> = None;
    for e in 0..num_edges(f, pt) {
        let bc = edge(f, pt, e);
        if bc.block == h {
            entry_edges += 1;
            init_args = Some(bc.args);
        }
    }
    if entry_edges != 1 {
        return None;
    }
    let init_args = init_args?;
    let finish = |iv, trips, guarded: bool, cursor_load| {
        if !guarded && trips >= 2 && !worth_copying(f, decls, cfg, li, l, &in_loop, iv, trips, size, lim, log) {
            return None;
        }
        // Last: this walks the whole function, and most loops were turned down above.
        let carried = if (early_exit || guarded) && loop_values_used_outside(f, &l.blocks, &in_loop) {
            exit_values(f, cfg, dt, &l.blocks, &in_loop)?
        } else {
            Vec::new()
        };
        Some(Plan { header: h, blocks: l.blocks.clone(), trips, guarded, exit_edge, iv, cursor_load, carried })
    };
    let params = f.block_params(h);
    if params.is_empty() {
        if !lim.stack_cursor || !decls.aarch64 || decls.x86_64 || f.ptr_32 || f.blocks[h.index()].cold {
            return None;
        }
        let (load, trips) = stack_cursor(f, cfg, dt, l, &in_loop, outside[0], init_args, exit_edge, size, lim, aliases)?;
        return finish(f.first_result(load), trips, false, Some(load));
    }
    // Condition: `icmp cc i, N` with i a header param, or `brif i` itself
    // (= `i != 0`, e.g. a one-chunk `swap_nonoverlapping` loop). N is a
    // constant, or (for `eq`/`ne`, e.g. slice iterators `ptr == end`) any
    // loop-invariant value with the same symbolic base as i's start.
    let cond_r = f.resolve(cond);
    // `bias` is the constant the test adds to i first (`i + 1 < N`).
    let (cc, iv, nval, iv_left, bias) = if params.contains(&cond_r) {
        (IntCC::Ne, cond_r, None, true, 0)
    } else {
        let &InstData::Icmp { cc, args: [a, b] } = f.value_inst_data(cond)? else { return None };
        let (a, b) = (strip_nonnull(f, a), strip_nonnull(f, b));
        let biased = |v: Value| match f.value_inst_data(v) {
            Some(&InstData::Binary { op: BinaryOp::Iadd, args: [x, k] }) => {
                let (x, k) = if iconst_of(f, k).is_some() { (x, k) } else { (k, x) };
                Some((f.resolve(x), iconst_of(f, k)?.1)).filter(|&(x, _)| params.contains(&x))
            }
            _ => None,
        };
        if params.contains(&a) && !params.contains(&b) {
            (cc, a, Some(b), true, 0)
        } else if params.contains(&b) && !params.contains(&a) {
            (cc, b, Some(a), false, 0)
        } else if params.contains(&a) || params.contains(&b) {
            return None;
        } else if let Some((i, k)) = biased(a) {
            (cc, i, Some(b), true, k)
        } else if let Some((i, k)) = biased(b) {
            (cc, i, Some(a), false, k)
        } else {
            return None;
        }
    };
    let ty = f.value_type(iv);
    let pidx = params.iter().position(|&p| p == iv)?;
    // A preheader may hand the start value on as its own param.
    let mut init_v = f.resolve(f.list(init_args)[pidx]);
    for _ in 0..4 {
        let ValueDef::Param(pb, i) = f.values[init_v.index()].def else { break };
        let &[pp] = cfg.preds(pb) else { break };
        let Some(pt) = f.terminator(pp) else { break };
        let mut src: SmallVec<[Value; 2]> = SmallVec::new();
        for e in 0..num_edges(f, pt) {
            let bc = edge(f, pt, e);
            if bc.block == pb {
                src.push(f.resolve(f.list(bc.args)[i as usize]));
            }
        }
        let &[v] = &src[..] else { break };
        init_v = v;
    }
    // Every back edge advances iv by the same constant step.
    let mut step: Option<IvStep> = None;
    for &b in &l.blocks {
        let bt = f.terminator(b)?;
        for e in 0..num_edges(f, bt) {
            let bc = edge(f, bt, e);
            if bc.block != h {
                continue;
            }
            let arg = f.resolve(f.list(bc.args)[pidx]);
            let s = iv_const_step(f, iv, ty, arg)?;
            if step.is_some_and(|p| p != s) {
                return None;
            }
            step = Some(s);
        }
    }
    let step = step?;
    let const_n = match nval {
        None => Some(0),
        Some(n) => const_expr(f, n, 0),
    };
    let mut trips = 0u32;
    let mut guarded = false;
    if let (Some(n), Some(init)) = (const_n, const_expr(f, init_v, 0)) {
        // Constant bounds: simulate exactly in the IV's type.
        let mut x = init;
        loop {
            let y = mask(ty, x.wrapping_add(bias));
            let c = if iv_left { fold::icmp(cc, ty, y, n) } else { fold::icmp(cc, ty, n, y) };
            let stay = if exit_edge == 1 { c } else { !c };
            if !stay {
                break;
            }
            trips += 1;
            if trips > max_trips || (trips as usize + 1) * size > budget {
                return None;
            }
            x = match step {
                IvStep::Add(s) => mask(ty, x.wrapping_add(s)),
                IvStep::Shl(amt) => mask(ty, x.wrapping_shl(amt)),
                IvStep::Mul(s) => mask(ty, x.wrapping_mul(s)),
                IvStep::Ushr(amt) => mask(ty, x) >> amt,
                IvStep::Sshr(amt) => mask(ty, (sext(ty, x) >> amt) as u128),
                IvStep::SubUshr(amt) => {
                    let m = mask(ty, x);
                    mask(ty, m.wrapping_sub(m >> amt))
                }
            };
        }
    } else if bias != 0 {
        return None;
    } else if let (None, Some(init), Some(n), IvStep::Add(step)) = (const_n, const_expr(f, init_v, 0), nval, step)
        && let Some(k) = bounded_guarded_trips(f, decls, cfg, dt, li, l, &in_loop, init_args, iv, init, step, n, cc, iv_left, exit_edge, size, lim, umax_cache)
    {
        trips = k;
        guarded = k > 0;
    } else if let (None, None, Some(n), IvStep::Add(step)) = (const_n, const_expr(f, init_v, 0), nval, step)
        && let Some(k) = bounded_guarded_ptr_trips(f, decls, cfg, dt, li, l, &in_loop, init_args, iv, init_v, step, n, cc, iv_left, exit_edge, size, lim, umax_cache)
    {
        trips = k;
        guarded = k > 0;
    } else {
        // Symbolic bounds: same base, constant additive offset, equality exit.
        let IvStep::Add(step) = step else { return None };
        let n = nval?;
        if !matches!(cc, IntCC::Eq | IntCC::Ne) || ty != f.ptr_ty() {
            return None;
        }
        // N must be defined outside the loop.
        if let Some(ni) = f.value_inst(n)
            && l.blocks.iter().any(|&b| f.block_insts(b).contains(&ni))
        {
            return None;
        }
        let (bi, mut x) = affine(f, init_v);
        let (bn, nk) = affine(f, n);
        if bi != bn || bi == AffBase::Const {
            return None;
        }
        let step = step as u64 as i64;
        if step == 0 {
            return None;
        }
        // The short byte scan of an already bounded 32-byte chunk is a
        // particularly cheap unroll: all 32 copies retain the early-exit
        // branch, but eliminate the pointer/count updates and bound tests.
        // Keep the ordinary code-growth budget and do not extend arbitrary
        // nested, writing, calling or non-byte loops beyond the normal cap.
        // No read is moved ahead of a potentially failing earlier test.
        let max_trips = if decls.x86_64 && max_trips == 16 && step == 1
            && nk.wrapping_sub(x) == 32 && early_exit
            && byte_scan_chunk(f, l, size)
        {
            32
        } else {
            max_trips
        };
        // (Offsets add up modulo 2^64; a narrower IV compares modulo its
        // own width, which divides it.)
        let width = ty.mask() as i64;
        loop {
            let eq = (x ^ nk) & width == 0;
            let c = if cc == IntCC::Eq { eq } else { !eq };
            let stay = if exit_edge == 1 { c } else { !c };
            if !stay {
                break;
            }
            trips += 1;
            if trips > max_trips || (trips as usize + 1) * size > budget {
                return None;
            }
            x = x.wrapping_add(step);
        }
    }
    finish(iv, trips, guarded, None)
}

/// Tiny, two-block read-only byte classifiers. Exactly two byte loads,
/// one of which is a boolean table lookup; no calls, writes, extra
/// branches, or potentially trapping arithmetic are admitted.
fn byte_scan_chunk(f: &Function, l: &Loop, size: usize) -> bool {
    if l.blocks.len() != 2 || size > 12 {
        return false;
    }
    let mut loads = 0;
    let mut bool_loads = 0;
    for &b in &l.blocks {
        for &i in f.block_insts(b) {
            match *f.inst(i) {
                InstData::Load { ty: Type::I8, flags, .. }
                    if !flags.contains(MemFlags::VOLATILE) =>
                {
                    loads += 1;
                    bool_loads += usize::from(flags.contains(MemFlags::BOOL));
                }
                InstData::Brif { .. } | InstData::Jump { .. }
                | InstData::Iconst { .. } | InstData::SymbolAddr { .. }
                | InstData::Icmp { .. }
                | InstData::Unary { op: UnaryOp::Uext | UnaryOp::NonNull, .. }
                | InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub, .. } => {}
                _ => return false,
            }
        }
    }
    loads == 2 && bool_loads == 1
}

/// The value of `v` if it is an integer constant, or arithmetic on constants
/// that is not folded yet. The early pipeline ends with CFG simplification,
/// which turns block parameters with one incoming value into that value, and
/// nothing folds before this pass: the bound `len - (len & 7)` of an inlined
/// `Hasher::write` of 8 bytes is still spelled out.
fn const_expr(f: &Function, v: Value, depth: u32) -> Option<u128> {
    let v = f.resolve(v);
    if let Some((_, k)) = iconst_of(f, v) {
        return Some(k);
    }
    if depth >= 6 {
        return None;
    }
    let ty = f.value_type(v);
    if !ty.is_int() || ty.bits() > 64 {
        return None;
    }
    match *f.value_inst_data(v)? {
        InstData::Binary { op, args: [a, b] } => {
            if f.value_type(a) != ty || f.value_type(b) != ty {
                return None;
            }
            let (x, y) = (const_expr(f, a, depth + 1)?, const_expr(f, b, depth + 1)?);
            fold::binary(op, ty, x, y)
        }
        _ => None,
    }
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
enum AffBase {
    Const,
    Slot(StackSlot),
    Sym(Symbol),
    Val(Value),
}

/// `v` as `base + offset` (looking through constant adds, `stack_addr`
/// offsets and `nonnull` markers).
fn affine(f: &Function, v: Value) -> (AffBase, i64) {
    let mut v = f.resolve(v);
    let mut off = 0i64;
    for _ in 0..32 {
        match f.value_inst_data(v) {
            Some(&InstData::Iconst { imm, .. }) => return (AffBase::Const, off.wrapping_add(imm)),
            Some(&InstData::StackAddr { slot, offset }) => return (AffBase::Slot(slot), off.wrapping_add(offset as i64)),
            Some(&InstData::SymbolAddr { sym, offset }) => return (AffBase::Sym(sym), off.wrapping_add(offset as i64)),
            Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) => v = f.resolve(arg),
            Some(&InstData::Binary { op: BinaryOp::Iadd, args: [x, y] }) => {
                if let Some((_, k)) = iconst_of(f, y) {
                    off = off.wrapping_add(k as u64 as i64);
                    v = f.resolve(x);
                } else if let Some((_, k)) = iconst_of(f, x) {
                    off = off.wrapping_add(k as u64 as i64);
                    v = f.resolve(y);
                } else {
                    break;
                }
            }
            _ => break,
        }
    }
    (AffBase::Val(v), off)
}

/// `v` without `nonnull` markers (pointer induction variables).
pub(crate) fn strip_nonnull(f: &Function, v: Value) -> Value {
    let mut v = f.resolve(v);
    while let Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) = f.value_inst_data(v) {
        v = f.resolve(arg);
    }
    v
}

/// Whether `trips` (two or more) copies of loop `l` pay for the code they
/// add (see the module documentation). `FORGE_UNROLL=log` prints each
/// verdict.
#[allow(clippy::too_many_arguments)]
fn worth_copying(f: &Function, decls: &ModuleDecls, cfg: &Cfg, li: &LoopInfo, l: &Loop, in_loop: &BitSet, iv: Value, trips: u32, size: usize, lim: &Limits, log: bool) -> bool {
    let refused = refusal(f, decls, cfg, li, l, in_loop, iv, trips, size, lim);
    if log && knobs().log {
        eprintln!("unroll {}: {} x{} ({} insts): {}", f.name, l.header, trips, size, refused.unwrap_or("copied"));
    }
    refused.is_none()
}

/// Why [`worth_copying`] turns the loop down, if it does.
#[allow(clippy::too_many_arguments)]
fn refusal(f: &Function, decls: &ModuleDecls, cfg: &Cfg, li: &LoopInfo, l: &Loop, in_loop: &BitSet, iv: Value, trips: u32, size: usize, lim: &Limits) -> Option<&'static str> {
    if lim.cold && f.blocks[l.header.index()].cold {
        return Some("cold");
    }
    let inner = |o: &&Loop| o.header != l.header && in_loop.contains(o.header.index());
    let calls = (trips as usize + 1) * size > lim.call_budget;
    let nested = lim.nest && li.loops.iter().any(|o| inner(&o));
    if !calls && !nested {
        return None;
    }
    let mut fc = FoldCx::new(f, l.header, &l.blocks, in_loop, iv);
    if calls && hot_call(f, decls, &l.blocks, &fc) {
        return Some("calls");
    }
    if nested {
        let mut inners: SmallVec<[&Loop; 4]> = li.loops.iter().filter(inner).collect();
        // Check enclosing inner loops before their children so a folding
        // middle loop exposes its induction variables to a grandchild loop.
        inners.sort_by_key(|o| std::cmp::Reverse(o.blocks.len()));
        for o in inners {
            if !inner_loop_folds(f, cfg, o, &fc) {
                return Some("nest");
            }
            fc.add_folding_inner(f, cfg, o);
        }
    }
    None
}

/// What a loop value is in each copy of the body.
#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum Fold {
    /// The same in every copy: a constant, or a value from outside the loop.
    Fixed,
    /// Arithmetic on the loop's induction values (and fixed values): a
    /// constant, or a constant offset from a fixed base, in each copy.
    Iv,
    /// Anything else (loads, calls, values carried around the loop).
    Varies,
}

/// A loop's instructions and induction values, for [`FoldCx::class`].
struct FoldCx<'a> {
    in_loop: &'a BitSet,
    insts: BitSet,
    /// Header params that the back edges advance by a constant.
    ivs: SmallVec<[Value; 4]>,
    /// Header params that the back edges pass on unchanged.
    fixed: SmallVec<[Value; 4]>,
}

impl<'a> FoldCx<'a> {
    fn new(f: &Function, header: Block, blocks: &[Block], in_loop: &'a BitSet, iv: Value) -> Self {
        let mut insts = BitSet::new(f.insts.len());
        for &b in blocks {
            for &i in f.block_insts(b) {
                insts.insert(i.index());
            }
        }
        let mut ivs: SmallVec<[Value; 4]> = SmallVec::new();
        let mut fixed: SmallVec<[Value; 4]> = SmallVec::new();
        for (q, &p) in f.block_params(header).iter().enumerate() {
            match param_step(f, header, blocks, q) {
                Some(true) => ivs.push(p),
                Some(false) => fixed.push(p),
                None => {}
            }
        }
        if !ivs.contains(&iv) {
            ivs.push(iv);
        }
        FoldCx { in_loop, insts, ivs, fixed }
    }

    /// The class of `v`. With `loads`, a load from an address of class
    /// [`Fold::Iv`] is one too (an entry of a constant table, by copy).
    fn class(&self, f: &Function, v: Value, loads: bool, depth: u32) -> Fold {
        let v = strip_nonnull(f, v);
        if self.ivs.contains(&v) {
            return Fold::Iv;
        }
        if self.fixed.contains(&v) {
            return Fold::Fixed;
        }
        let i = match f.value_def(v) {
            ValueDef::Result(i, _) => i,
            ValueDef::Param(b, _) => return if self.in_loop.contains(b.index()) { Fold::Varies } else { Fold::Fixed },
            ValueDef::Alias(_) => return Fold::Varies,
        };
        if !self.insts.contains(i.index()) {
            return Fold::Fixed;
        }
        if depth >= 8 {
            return Fold::Varies;
        }
        let c = |a: Value| self.class(f, a, loads, depth + 1);
        match *f.inst(i) {
            InstData::Iconst { .. } | InstData::Fconst { .. } | InstData::StackAddr { .. } | InstData::SymbolAddr { .. } => Fold::Fixed,
            InstData::Unary { arg, .. } => c(arg),
            InstData::Binary { args: [a, b], .. } | InstData::Overflow { args: [a, b], .. } | InstData::Icmp { args: [a, b], .. } => c(a).max(c(b)),
            InstData::Select { cond, args: [a, b] } => c(cond).max(c(a)).max(c(b)),
            InstData::Load { addr, .. } if loads && c(addr) == Fold::Iv => Fold::Iv,
            _ => Fold::Varies,
        }
    }

    /// Promotes induction params of an already-proven-folding inner loop `o`
    /// into `self.ivs` so grandchild loops whose bounds depend on `o`'s IVs
    /// can also be proved to fold.
    fn add_folding_inner(&mut self, f: &Function, cfg: &Cfg, o: &Loop) {
        let ih = o.header;
        for (q, &p) in f.block_params(ih).iter().enumerate() {
            if inner_param_step(f, ih, &o.blocks, q, self).is_none() {
                continue;
            }
            let mut start: Option<Fold> = None;
            for &pred in cfg.preds(ih) {
                if o.blocks.contains(&pred) {
                    continue;
                }
                let Some(pt) = f.terminator(pred) else { start = Some(Fold::Varies); break };
                for e in 0..num_edges(f, pt) {
                    let bc = edge(f, pt, e);
                    if bc.block == ih {
                        let k = self.class(f, f.list(bc.args)[q], false, 0);
                        start = Some(start.map_or(k, |c| c.max(k)));
                    }
                }
            }
            if matches!(start, Some(Fold::Fixed | Fold::Iv)) && !self.ivs.contains(&p) {
                self.ivs.push(p);
            }
        }
    }
}

/// How the back edges to `h` from `blocks` pass param `q` of `h`:
/// `Some(true)` if each passes it advanced by a constant or unchanged and one
/// advances it, `Some(false)` if each passes it unchanged, `None` otherwise.
fn param_step(f: &Function, h: Block, blocks: &[Block], q: usize) -> Option<bool> {
    let p = f.block_params(h)[q];
    let ty = f.value_type(p);
    let mut stepped = false;
    for &b in blocks {
        let t = f.terminator(b)?;
        for e in 0..num_edges(f, t) {
            let bc = edge(f, t, e);
            if bc.block != h {
                continue;
            }
            let a = strip_nonnull(f, f.list(bc.args)[q]);
            if a == p {
                continue;
            }
            iv_const_step(f, p, ty, a)?;
            stepped = true;
        }
    }
    Some(stepped)
}

/// Like [`param_step`], for an inner loop whose step may depend on the outer
/// loop's induction variables (`fc`). Returns the highest [`Fold`] class of
/// the step (`Fixed` or `Iv`), or `None` if not a foldable induction.
fn inner_param_step(f: &Function, h: Block, blocks: &[Block], q: usize, fc: &FoldCx) -> Option<Fold> {
    let p = f.block_params(h)[q];
    let mut step_class = Fold::Fixed;
    for &b in blocks {
        let t = f.terminator(b)?;
        for e in 0..num_edges(f, t) {
            let bc = edge(f, t, e);
            if bc.block != h {
                continue;
            }
            let a = strip_nonnull(f, f.list(bc.args)[q]);
            if a == p {
                continue;
            }
            let ValueDef::Result(inst, 0) = f.value_def(a) else { return None };
            let k = match *f.inst(inst) {
                InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Imul, args: [x, y] }
                | InstData::Overflow { op: OverflowOp::Uadd | OverflowOp::Sadd, args: [x, y] } => {
                    if strip_nonnull(f, x) == p {
                        y
                    } else if strip_nonnull(f, y) == p {
                        x
                    } else {
                        return None;
                    }
                }
                InstData::Binary { op: BinaryOp::Isub | BinaryOp::Ishl | BinaryOp::Ushr | BinaryOp::Sshr, args: [x, y] }
                | InstData::Overflow { op: OverflowOp::Usub | OverflowOp::Ssub, args: [x, y] }
                    if strip_nonnull(f, x) == p =>
                {
                    y
                }
                _ => return None,
            };
            let kc = fc.class(f, k, false, 0);
            if kc == Fold::Varies {
                return None;
            }
            step_class = step_class.max(kc);
        }
    }
    Some(step_class)
}

/// Whether a loop block outside the cold paths calls a function, other than
/// a `noreturn` or cold one (a panic) and a `memcmp`/`bcmp` of a length that
/// is a constant in each copy (instcombine expands those into loads, as in
/// `["ab", "xyz"].iter().any(|p| s.starts_with(p))`).
fn hot_call(f: &Function, decls: &ModuleDecls, blocks: &[Block], fc: &FoldCx) -> bool {
    for &b in blocks {
        if f.blocks[b.index()].cold {
            continue;
        }
        for &i in f.block_insts(b) {
            match *f.inst(i) {
                InstData::Call { callee, args } => {
                    let d = decls.func(callee);
                    if d.noreturn || d.cold {
                        continue;
                    }
                    let cmp = d.linkage == Linkage::Import && matches!(d.name.as_str(), "memcmp" | "bcmp");
                    let folds = |&n: &Value| const_expr(f, n, 0).is_some() || fc.class(f, n, true, 0) == Fold::Iv;
                    if cmp && f.list(args).get(2).is_some_and(folds) {
                        continue;
                    }
                    return true;
                }
                InstData::CallIndirect { .. } => return true,
                _ => {}
            }
        }
    }
    false
}

/// Whether unrolling the outer loop gives inner loop `o` a trip count that
/// the next round can count: the exit test in `o`'s header compares values
/// of class [`Fold::Iv`] or [`Fold::Fixed`] (an induction param of `o`, by
/// its start value), and at least one of them goes through the outer
/// loop's induction values (`for j in i + 1..5`, `for x in &a[i + 1..]`).
fn inner_loop_folds(f: &Function, cfg: &Cfg, o: &Loop, fc: &FoldCx) -> bool {
    let ih = o.header;
    let Some(t) = f.terminator(ih) else { return false };
    let InstData::Brif { cond, then_dest, else_dest } = *f.inst(t) else { return false };
    if o.blocks.contains(&then_dest.block) == o.blocks.contains(&else_dest.block) {
        return false;
    }
    let params = f.block_params(ih);
    let cond = f.resolve(cond);
    let tested: SmallVec<[Value; 2]> = if params.contains(&cond) {
        SmallVec::from_slice(&[cond])
    } else if let Some(&InstData::Icmp { args: [a, b], .. }) = f.value_inst_data(cond) {
        SmallVec::from_slice(&[strip_nonnull(f, a), strip_nonnull(f, b)])
    } else {
        return false;
    };
    let mut through_iv = false;
    for v in tested {
        let class = match params.iter().position(|&p| p == v) {
            Some(q) => {
                let Some(step_c) = inner_param_step(f, ih, &o.blocks, q, fc) else {
                    return false;
                };
                // Its start value, on the edges entering `o`.
                let mut c: Option<Fold> = None;
                for &p in cfg.preds(ih) {
                    if o.blocks.contains(&p) {
                        continue;
                    }
                    let Some(pt) = f.terminator(p) else { return false };
                    for e in 0..num_edges(f, pt) {
                        let bc = edge(f, pt, e);
                        if bc.block == ih {
                            let k = fc.class(f, f.list(bc.args)[q], false, 0);
                            c = Some(c.map_or(k, |c| c.max(k)));
                        }
                    }
                }
                c.unwrap_or(Fold::Varies).max(step_c)
            }
            None => fc.class(f, v, false, 0),
        };
        match class {
            Fold::Varies => return false,
            Fold::Iv => through_iv = true,
            Fold::Fixed => {}
        }
    }
    through_iv
}

/// The loop values used outside the loop, each with the exit target (a
/// block outside the loop that one edge enters, from the loop) dominating
/// its uses there; `None` if a use has no such block. The value can then
/// reach its uses as an argument of that edge:
/// ```text
/// b (in loop): brif c, s, next        b: brif c, s(max), next
/// s: use(max)                    =>   s(m): use(m)
/// ```
/// (`for i in 1..4 { let max = max_scalar_value(i); if .. { push(start,
/// max); .. } }` in regex-syntax's `Utf8Sequences`), and every copy of the
/// body passes its own.
pub(crate) fn exit_values(f: &Function, cfg: &Cfg, dt: &DomTree, blocks: &[Block], in_loop: &BitSet) -> Option<Vec<(Block, Value)>> {
    let mut def = BitSet::new(f.values.len());
    let mut def_block: FxHashMap<Value, Block> = FxHashMap::default();
    let mut targets: SmallVec<[Block; 4]> = SmallVec::new();
    for &b in blocks {
        for &p in f.block_params(b) {
            def.insert(p.index());
            def_block.insert(p, b);
        }
        for &i in f.block_insts(b) {
            for r in f.inst_results(i) {
                def.insert(r.index());
                def_block.insert(r, b);
            }
        }
        let succs = f.successors(b);
        for &s in &succs {
            if !in_loop.contains(s.index())
                && !cfg.preds(s).is_empty()
                && cfg.preds(s).iter().all(|p| in_loop.contains(p.index()))
                && !targets.contains(&s)
            {
                targets.push(s);
            }
        }
    }
    let mut out: Vec<(Block, Value)> = Vec::new();
    for &u in &f.layout {
        if in_loop.contains(u.index()) {
            continue;
        }
        let mut ok = true;
        for &i in f.block_insts(u) {
            f.for_each_arg(i, |v| {
                let v = f.resolve(v);
                if def.contains(v.index()) {
                    let db = def_block[&v];
                    match targets.iter().find(|&&s| dt.dominates(s, u) && dt.dominates(db, s)) {
                        Some(&s) if dt.is_reachable(u) => {
                            if !out.contains(&(s, v)) {
                                out.push((s, v));
                            }
                        }
                        _ => ok = false,
                    }
                }
            });
        }
        if !ok {
            return None;
        }
    }
    Some(out)
}

/// Passes loop values used outside `blocks` through their dominating exit targets
/// so cloning a loop iteration (for peeling) preserves SSA dominance.
pub(crate) fn carry_loop_exit_values(f: &mut Function, cfg: &Cfg, dt: &DomTree, blocks: &[Block], in_loop: &BitSet) -> bool {
    if !loop_values_used_outside(f, blocks, in_loop) {
        return true;
    }
    let Some(carried) = exit_values(f, cfg, dt, blocks, in_loop) else {
        return false;
    };
    carry_exit_values(f, blocks, &carried, dt);
    true
}

/// Passes the values found by [`exit_values`] to their exit targets as arguments.
pub(crate) fn carry_exit_values(f: &mut Function, blocks: &[Block], carried: &[(Block, Value)], dt: &DomTree) {
    for &(s, v) in carried {
        let np = f.append_block_param(s, f.value_type(v));
        for &b in blocks {
            let Some(t) = f.terminator(b) else { continue };
            for e in 0..num_edges(f, t) {
                if edge(f, t, e).block == s {
                    append_edge_args(f, t, e, &[v]);
                }
            }
        }
        for bi in 0..f.layout.len() {
            let u = f.layout[bi];
            if !dt.dominates(s, u) || !dt.is_reachable(u) || blocks.contains(&u) {
                continue;
            }
            for k in 0..f.blocks[u.index()].insts.len() {
                let i = f.blocks[u.index()].insts[k];
                let mut hit = false;
                f.for_each_arg(i, |a| hit |= f.resolve(a) == v);
                if hit {
                    crate::thread::clone_lists(f, i);
                    resolve_args(f, i);
                    f.map_args(i, |a| if a == v { np } else { a });
                }
            }
        }
    }
}

/// Whether a value defined in the loop is used outside it other than as a
/// branch argument of a loop block's exit edge.
pub(crate) fn loop_values_used_outside(f: &Function, blocks: &[Block], in_loop: &BitSet) -> bool {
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
    let mut used = false;
    for &b in &f.layout {
        if in_loop.contains(b.index()) {
            continue;
        }
        for &i in f.block_insts(b) {
            f.for_each_arg(i, |v| used |= def.contains(f.resolve(v).index()));
        }
    }
    used
}

pub fn unroll(f: &mut Function, decls: &ModuleDecls, lim: &Limits) -> bool {
    if !may_have_loops(f) {
        return false;
    }
    let removed = remove_unreachable_blocks(f);
    let ana = crate::util::analyses_loops(f);
    let (dt, li) = (ana.dt(), ana.li());
    if li.loops.is_empty() {
        return removed;
    }
    let plans = plans(f, decls, &ana.cfg, dt, li, lim, true);
    if plans.is_empty() {
        return removed;
    }
    // (Before any copy is made: the dominator tree is of this function.)
    for p in &plans {
        carry_exit_values(f, &p.blocks, &p.carried, dt);
    }
    for p in &plans {
        apply(f, p, dt);
    }
    crate::util::resolve_aliases(f);
    remove_unreachable_blocks(f);
    true
}

/// The loops one round of [`unroll`] copies: non-overlapping, innermost first.
fn plans(f: &Function, decls: &ModuleDecls, cfg: &Cfg, dt: &DomTree, li: &LoopInfo, lim: &Limits, log: bool) -> Vec<Plan> {
    let mut plans = Vec::new();
    let mut taken = BitSet::new(f.blocks.len());
    let mut umax_cache: Option<Vec<u128>> = None;
    let mut aliases = None;
    for l in li.loops.iter().rev() {
        if l.blocks.iter().any(|b| taken.contains(b.index())) {
            continue;
        }
        if let Some(p) = analyze(f, decls, cfg, dt, li, l, lim, log, &mut umax_cache, &mut aliases) {
            for &b in &p.blocks {
                taken.insert(b.index());
            }
            plans.push(p);
        }
    }
    plans
}

/// Cost every [`unroll`] round under `lim` adds to `f`, per loop header:
/// copies keep what does not fold (a guarded copy also keeps its exit test),
/// plus the last copy, which is the header alone.
///
/// [`run`] unrolls in up to [`ROUNDS`] rounds: a round copies every loop it
/// can, the folds after it (`cfg_simplify`, `instcombine`, `dce`) make the
/// copies' induction values constant, and the next round then copies the
/// loops around them (a 2-level nest of 3-trip loops ends with nine copies
/// of its body, not three). Each round is replayed on a copy of `f` exactly
/// as [`run`] does, and what it adds is charged to the original header whose
/// descendant the round copies. In particular, an outer unroll exposes an
/// inner loop in each copy: all those loops charge the original inner header.
/// Blocks created by other passes have no such provenance and are not charged.
pub fn copies_cost(f: &Function, decls: &ModuleDecls, level: OptLevel, lim: &Limits, cost: impl Fn(&Function, Inst) -> usize) -> SmallVec<[(Block, usize); 2]> {
    let mut out: SmallVec<[(Block, usize); 2]> = SmallVec::new();
    if !may_have_loops(f) {
        return out;
    }
    let ana = crate::util::analyses_loops(f);
    let (dt, li) = (ana.dt(), ana.li());
    if li.loops.is_empty() {
        return out;
    }
    let first = plans(f, decls, &ana.cfg, dt, li, lim, false);
    if first.is_empty() {
        return out;
    }
    // What one round of `work` adds, per planned loop.
    let round = |work: &Function, plans: &[Plan]| -> SmallVec<[(Block, usize); 2]> {
        let mut round = SmallVec::new();
        for p in plans {
            let mut in_loop = BitSet::new(work.blocks.len());
            for &b in &p.blocks {
                in_loop.insert(b.index());
            }
            let fc = FoldCx::new(work, p.header, &p.blocks, &in_loop, p.iv);
            let test = work.terminator(p.header);
            // A guarded copy keeps the header's exit branch (copies `0..k`),
            // so the branch and its compare do not fold there.
            let guarded_cond = if p.guarded {
                test.and_then(|t| match *work.inst(t) {
                    InstData::Brif { cond, .. } => work.value_inst(work.resolve(cond)),
                    _ => None,
                })
            } else {
                None
            };
            let (mut whole, mut kept, mut last) = (0usize, 0usize, 0usize);
            for &b in &p.blocks {
                for &i in work.block_insts(b) {
                    let c = cost(work, i);
                    whole += c;
                    let kept_test = p.guarded && (Some(i) == test || Some(i) == guarded_cond);
                    let folds = !kept_test
                        && ((Some(i) == test && !p.guarded)
                            || match *work.inst(i) {
                                InstData::Brif { cond, .. } => fc.class(work, cond, false, 0) != Fold::Varies,
                                _ => work.inst_results(i).next().is_some_and(|r| fc.class(work, r, false, 0) != Fold::Varies),
                            });
                    if !folds {
                        kept += c;
                        // Copy `trips` is the header alone and its branch is a
                        // jump there: do not count its test again.
                        if b == p.header && Some(i) != test && Some(i) != guarded_cond {
                            last += c;
                        }
                    }
                }
            }
            let extra = (p.trips as usize * kept + last).saturating_sub(whole);
            if extra > 0 {
                round.push((p.header, extra));
            }
        }
        round
    };
    let add = |out: &mut SmallVec<[(Block, usize); 2]>, round: &[(Block, usize)], origins: &[Option<Block>]| {
        for &(h, c) in round {
            // A cloned block charges the original block it came from. Blocks
            // without provenance are conservatively left uncharged.
            let Some(h) = origins.get(h.index()).copied().flatten() else { continue };
            match out.iter_mut().find(|e| e.0 == h) {
                Some(e) => e.1 += c,
                None => out.push((h, c)),
            }
        }
    };
    let mut origins: Vec<Option<Block>> = (0..f.blocks.len()).map(|b| Some(Block::new(b))).collect();
    add(&mut out, &round(f, &first), &origins);
    // Flat loops (nothing left around the copies) pay one round only.
    if first.len() == li.loops.len() && !first.iter().any(|p| p.guarded) {
        return out;
    }
    let cx = PassCtx { decls, level, attrs: None };
    let mut work = f.clone();
    for r in 0..ROUNDS {
        // Each round starts as `unroll` does, on the folded result of the last.
        remove_unreachable_blocks(&mut work);
        // Only `apply` below records the origin of the blocks it clones. Any
        // other new block has no original-block provenance and stays uncharged.
        origins.resize(work.blocks.len(), None);
        let ana = crate::util::analyses_loops(&work);
        let (dt, li) = (ana.dt(), ana.li());
        if li.loops.is_empty() {
            break;
        }
        let plans = plans(&work, decls, &ana.cfg, dt, li, lim, false);
        if plans.is_empty() {
            break;
        }
        if r > 0 {
            // Round 0 is `first`, already charged on the original body.
            add(&mut out, &round(&work, &plans), &origins);
        }
        for p in &plans {
            carry_exit_values(&mut work, &p.blocks, &p.carried, dt);
        }
        for p in &plans {
            apply_with_origins(&mut work, p, dt, Some(&mut origins));
        }
        crate::util::resolve_aliases(&mut work);
        remove_unreachable_blocks(&mut work);
        crate::run_pass("cfg_simplify", &mut work, &cx);
        crate::run_pass("instcombine", &mut work, &cx);
        crate::run_pass("dce", &mut work, &cx);
    }
    out
}

fn apply(f: &mut Function, p: &Plan, dt: &DomTree) {
    apply_with_origins(f, p, dt, None);
}

/// [`apply`], optionally recording each cloned block's original block in
/// `origins` (indexed like `f.blocks`). `None` entries stay without provenance.
fn apply_with_origins(f: &mut Function, p: &Plan, dt: &DomTree, mut origins: Option<&mut Vec<Option<Block>>>) {
    let h = p.header;
    let mut in_loop = BitSet::new(f.blocks.len());
    for &b in &p.blocks {
        in_loop.insert(b.index());
    }
    // Loop blocks in RPO (defs before uses).
    let order: Vec<Block> = dt.rpo.iter().copied().filter(|b| in_loop.contains(b.index())).collect();
    let k = p.trips as usize;
    // Block copies: copies[j][b] for j in 0..=k (copy k: header only).
    let mut copies: Vec<FxHashMap<Block, Block>> = Vec::with_capacity(k + 1);
    for j in 0..=k {
        let mut m = FxHashMap::default();
        for &b in &order {
            if j == k && b != h {
                continue;
            }
            let nb = f.create_block();
            if let Some(origins) = origins.as_deref_mut() {
                origins.push(origins[b.index()]);
            }
            f.blocks[nb.index()].cold = f.blocks[b.index()].cold;
            m.insert(b, nb);
        }
        copies.push(m);
    }
    let mut vmaps: Vec<FxHashMap<Value, Value>> = vec![FxHashMap::default(); k + 1];
    for j in 0..=k {
        for &b in &order {
            let Some(&nb) = copies[j].get(&b) else { continue };
            let params: SmallVec<[Value; 4]> = SmallVec::from_slice(f.block_params(b));
            for pv in params {
                let np = f.append_block_param(nb, f.value_type(pv));
                vmaps[j].insert(pv, np);
            }
        }
    }
    let ht = f.terminator(h).unwrap();
    let exit_bc = edge(f, ht, p.exit_edge);
    let stay_bc = edge(f, ht, 1 - p.exit_edge);
    for j in 0..=k {
        for &b in &order {
            let Some(&nb) = copies[j].get(&b) else { continue };
            let insts: Vec<Inst> = f.block_insts(b).to_vec();
            for i in insts {
                if p.cursor_load == Some(i) {
                    let (ci, value) = make_const(f, Type::I64, j as u128).unwrap();
                    vmaps[j].insert(p.iv, value);
                    f.append_inst(nb, ci);
                    continue;
                }
                let d = *f.inst(i);
                if d.is_terminator() && b == h {
                    if p.guarded && j < k {
                        // Guarded unroll: copies `0..k` keep the header's exit branch
                        // so iterations stop as soon as `iv` reaches the runtime bound.
                        let stay_target = if stay_bc.block == h {
                            copies[j + 1][&h]
                        } else {
                            copies[j][&stay_bc.block]
                        };
                        let ni = f.make_inst(d, &[]);
                        f.copy_loc(i, ni);
                        remap_inst(f, ni, &vmaps[j]);
                        edge_mut(f, ni, 1 - p.exit_edge).block = stay_target;
                        edge_mut(f, ni, p.exit_edge).block = exit_bc.block;
                        f.append_inst(nb, ni);
                        continue;
                    }
                    // The header's branch outcome is known in every copy:
                    // stay in the loop for copies 0..k, exit in copy k.
                    let (bc, target) = if j == k {
                        (exit_bc, exit_bc.block)
                    } else if stay_bc.block == h {
                        (stay_bc, copies[j + 1][&h])
                    } else {
                        (stay_bc, copies[j][&stay_bc.block])
                    };
                    let vals: SmallVec<[Value; 4]> = f.list(bc.args).iter().map(|&v| map_v(f, &vmaps[j], v)).collect();
                    let dest = f.block_call(target, &vals);
                    let ni = f.make_inst(InstData::Jump { dest }, &[]);
                    f.append_inst(nb, ni);
                    continue;
                }
                let tys: SmallVec<[Type; 2]> = f.inst_results(i).map(|v| f.value_type(v)).collect();
                let ni = f.make_inst(d, &tys);
                f.copy_loc(i, ni);
                let olds: SmallVec<[Value; 2]> = f.inst_results(i).collect();
                for (r, o) in olds.iter().enumerate() {
                    let nr = f.result(ni, r);
                    vmaps[j].insert(*o, nr);
                }
                // Remap operands and successors.
                remap_inst(f, ni, &vmaps[j]);
                if d.is_terminator() {
                    let n = num_edges(f, ni);
                    for e in 0..n {
                        let bc = edge(f, ni, e);
                        let target = if bc.block == h {
                            copies[j + 1][&h]
                        } else if let Some(&c) = copies[j].get(&bc.block) {
                            c
                        } else {
                            bc.block
                        };
                        edge_mut(f, ni, e).block = target;
                    }
                }
                f.append_inst(nb, ni);
            }
        }
    }
    // Enter copy 0 instead of the loop.
    let c0 = copies[0][&h];
    for &pb in f.layout.clone().iter() {
        if in_loop.contains(pb.index()) {
            continue;
        }
        if let Some(t) = f.terminator(pb) {
            for e in 0..num_edges(f, t) {
                if edge(f, t, e).block == h {
                    edge_mut(f, t, e).block = c0;
                }
            }
        }
    }
    // Outside uses of header values now refer to the last header copy.
    let hvals: Vec<Value> = f
        .block_params(h)
        .iter()
        .copied()
        .chain(f.block_insts(h).iter().flat_map(|&i| f.inst_results(i).collect::<SmallVec<[Value; 2]>>()))
        .collect();
    for v in hvals {
        if let Some(&nv) = vmaps[k].get(&v) {
            f.replace_uses(v, nv);
        }
    }
    // Layout: copies replace the loop at the header's position.
    let mut layout = Vec::with_capacity(f.layout.len() + (k + 1) * order.len());
    for &b in &f.layout {
        if b == h {
            for copy in &copies[..=k] {
                for &ob in &order {
                    if let Some(&c) = copy.get(&ob) {
                        layout.push(c);
                    }
                }
            }
        } else if !in_loop.contains(b.index()) {
            layout.push(b);
        }
    }
    f.layout = layout;
}

pub(crate) fn map_v(f: &Function, m: &FxHashMap<Value, Value>, v: Value) -> Value {
    let v = f.resolve(v);
    m.get(&v).copied().unwrap_or(v)
}

/// Remaps operands (incl. branch args, which get fresh lists) of a cloned
/// instruction.
pub(crate) fn remap_inst(f: &mut Function, i: Inst, m: &FxHashMap<Value, Value>) {
    // Fresh value lists so the original instruction is untouched.
    match *f.inst(i) {
        InstData::Call { callee, args } => {
            let vals: SmallVec<[Value; 8]> = f.list(args).iter().map(|&v| map_v(f, m, v)).collect();
            let args = f.make_list(&vals);
            f.insts[i.index()] = InstData::Call { callee, args };
            return;
        }
        InstData::CallIndirect { sig, callee, args } => {
            let vals: SmallVec<[Value; 8]> = f.list(args).iter().map(|&v| map_v(f, m, v)).collect();
            let args = f.make_list(&vals);
            f.insts[i.index()] = InstData::CallIndirect { sig, callee: map_v(f, m, callee), args };
            return;
        }
        InstData::Return { args } => {
            let vals: SmallVec<[Value; 8]> = f.list(args).iter().map(|&v| map_v(f, m, v)).collect();
            let args = f.make_list(&vals);
            f.insts[i.index()] = InstData::Return { args };
            return;
        }
        InstData::Switch { arg, table } => {
            let t = f.switches[table.index()].clone();
            let mut nt = t.clone();
            for (k, (_, bc)) in t.cases.iter().enumerate() {
                let vals: SmallVec<[Value; 8]> = f.list(bc.args).iter().map(|&v| map_v(f, m, v)).collect();
                nt.cases[k].1.args = f.make_list(&vals);
            }
            let vals: SmallVec<[Value; 8]> = f.list(t.default.args).iter().map(|&v| map_v(f, m, v)).collect();
            nt.default.args = f.make_list(&vals);
            let table = f.create_switch(nt);
            f.insts[i.index()] = InstData::Switch { arg: map_v(f, m, arg), table };
            return;
        }
        _ => {}
    }
    if f.inst(i).is_terminator() {
        let n = num_edges(f, i);
        for e in 0..n {
            let bc = edge(f, i, e);
            let vals: SmallVec<[Value; 8]> = f.list(bc.args).iter().map(|&v| map_v(f, m, v)).collect();
            edge_mut(f, i, e).args = f.make_list(&vals);
        }
        if let InstData::Brif { cond, .. } = *f.inst(i) {
            let c = map_v(f, m, cond);
            if let InstData::Brif { cond, .. } = f.inst_mut(i) {
                *cond = c;
            }
        }
        return;
    }
    let args = f.inst_args(i);
    let mapped: SmallVec<[Value; 4]> = args.iter().map(|&v| map_v(f, m, v)).collect();
    let mut k = 0;
    f.map_args(i, |_| {
        let r = mapped[k];
        k += 1;
        r
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Val, check_refines, run_outcome};
    use forge_ir::{parse::parse_module, verify::verify_module};

    #[test]
    fn x86_bounded_byte_classifier_unrolls_thirty_two_preserving_early_exit() {
        let table: String = (0..256).map(|x| if x == 97 { "\\01" } else { "\\00" }).collect();
        let inputs: String = (0..=32).flat_map(|stop| (0..32).map(move |i| if i == stop { "\\00" } else { "a" })).collect();
        let src = format!(r#"
data @table local rodata align 1 = "{table}"
data @inputs local rodata align 1 = "{inputs}"
func @scan(i64) -> i64 local noinline {{
block0(p: i64):
  n = iconst.i64 32
  z = iconst.i64 0
  end = iadd p, n
  tab = symbol_addr @table
  jump block1(p, z)
block1(q: i64, count: i64):
  done = icmp eq q, end
  brif done, block3(count), block2
block2:
  b = load.i8 notrap q
  ix = uext.i64 b
  addr = iadd tab, ix
  ok = load.i8 notrap bool addr
  one = iconst.i64 1
  next = iadd q, one
  c = iadd count, one
  brif ok, block1(next, c), block3(count)
block3(r: i64):
  return r
}}
func @driver(i64) -> i64 export {{
block0(i: i64):
  base = symbol_addr @inputs
  k = iconst.i64 32
  off = imul i, k
  p = iadd base, off
  r = call @scan(p)
  return r
}}
"#);
        for (x86, level, bound, volatile, expected) in [
            (true, OptLevel::O3, 32, false, true),
            (true, OptLevel::O2, 32, false, false),
            (false, OptLevel::O3, 32, false, false),
            (true, OptLevel::O3, 33, false, false),
            (true, OptLevel::O3, 32, true, false),
        ] {
            let mut src = src.replace("n = iconst.i64 32", &format!("n = iconst.i64 {bound}"));
            if volatile {
                src = src.replace("load.i8 notrap q", "load.i8 notrap volatile q");
            }
            let mut m = parse_module(&src).unwrap();
            m.decls.x86_64 = x86;
            verify_module(&m).unwrap();
            let orig = m.clone();
            let id = m.decls.func_by_name("scan").unwrap();
            let driver = m.decls.func_by_name("driver").unwrap();
            let cx = PassCtx { decls: &m.decls, level, attrs: None };
            let f = m.bodies[id.index()].as_mut().unwrap();
            crate::run_passes(&["unroll", "cfg_simplify", "instcombine", "dce"], f, &cx);
            assert_eq!(!may_have_loops(f), expected);
            verify_module(&m).unwrap();
            if expected {
                for stop in 0..=32 {
                    let args = [Val::i64(stop)];
                    let before = run_outcome(&orig, driver, &args, 2048);
                    assert!(before.result.is_ok());
                    check_refines(&before, &run_outcome(&m, driver, &args, 2048)).unwrap();
                }
            }
        }
    }

    const STACK_ITER: &str = r#"
func @walk(i64) -> i64 export {
  ss0 = slot 48 align 8
block0(seed: i64):
  base = stack_addr ss0
  data = stack_addr ss0+8
  zero = iconst.i64 0
  one = iconst.i64 1
  three = iconst.i64 3
  store zero, base
  store seed, base+8
  store one, base+16
  store three, base+24
  store seed, base+32
  store zero, base+40
  jump block1
block1:
  i = load.i64 base
  more = icmp ne i, three
  brif more, block2, block3
block2:
  next = iadd i, one
  store next, base
  off = ishl i, three
  p = iadd data, off
  x = load.i64 p
  sum = load.i64 base+40
  result = iadd x, sum
  store result, base+40
  jump block1
block3:
  total = load.i64 base+40
  final = iadd total, i
  return final
}
"#;

    #[test]
    fn stack_cursor_unrolls_indexed_array() {
        for bound in [2, 3, 4] {
            let src = STACK_ITER.replace("more = icmp ne i, three", "more = icmp ne i, bound")
                .replace("  store zero, base\n", &format!("  bound = iconst.i64 {bound}\n  store zero, base\n"));
            let mut m = parse_module(&src).unwrap();
            m.decls.aarch64 = true;
            m.decls.x86_64 = false;
            verify_module(&m).unwrap();
            let orig = m.clone();
            let id = m.decls.func_by_name("walk").unwrap();
            let cx = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
            let f = m.bodies[id.index()].as_mut().unwrap();
            crate::run_passes(&["unroll", "cfg_simplify", "sroa", "instcombine", "cse", "dce"], f, &cx);
            assert!(!may_have_loops(f));
            assert!(!f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Load { .. } | InstData::Store { .. })));
            verify_module(&m).unwrap();
            for seed in [0, 1, -7, i64::MAX] {
                let args = [Val::i64(seed)];
                let before = run_outcome(&orig, id, &args, 500);
                assert!(before.result.is_ok());
                check_refines(&before, &run_outcome(&m, id, &args, 500)).unwrap();
            }
        }
    }

    #[test]
    fn stack_cursor_keeps_early_exit_and_final_value() {
        let src = STACK_ITER.replace("icmp ne i, three", "icmp eq three, i")
            .replace("brif more, block2, block3", "brif more, block3, block2")
            .replace("  jump block1\nblock3:", "  stop = icmp eq seed, i\n  brif stop, block3, block1\nblock3:");
        let mut m = parse_module(&src).unwrap();
        m.decls.aarch64 = true;
        m.decls.x86_64 = false;
        verify_module(&m).unwrap();
        let orig = m.clone();
        let id = m.decls.func_by_name("walk").unwrap();
        assert!(unroll(m.bodies[id.index()].as_mut().unwrap(), &m.decls, &limits(OptLevel::O3)));
        verify_module(&m).unwrap();
        for seed in [0, 1, 2, 3, 4] {
            let args = [Val::i64(seed)];
            let before = run_outcome(&orig, id, &args, 500);
            assert!(before.result.is_ok());
            check_refines(&before, &run_outcome(&m, id, &args, 500)).unwrap();
        }
    }

    #[test]
    fn stack_cursor_preserves_fallbacks() {
        let check = |src: &str, arm, lim| {
            let mut m = parse_module(src).unwrap();
            m.decls.aarch64 = arm;
            m.decls.x86_64 = !arm;
            verify_module(&m).unwrap();
            assert!(!unroll(m.bodies[0].as_mut().unwrap(), &m.decls, &lim), "{src}");
        };
        let lim = limits(OptLevel::O3);
        // An aliased load can still be present in the raw layout even
        // though the comparison now tests a different value.
        let mut m = parse_module(STACK_ITER).unwrap();
        m.decls.aarch64 = true;
        m.decls.x86_64 = false;
        let f = m.bodies[0].as_mut().unwrap();
        let seed = f.block_params(f.entry_block().unwrap())[0];
        let load = f.block_insts(f.layout[1])[0];
        f.replace_uses(f.first_result(load), seed);
        assert!(!unroll(f, &m.decls, &lim));
        check(STACK_ITER, false, lim);
        check(STACK_ITER, true, limits(OptLevel::O2));
        check(STACK_ITER, true, Limits { budget: 1, ..lim });
        for (from, to) in [
            ("store zero, base\n", "store one, base\n"),
            ("load.i64 base\n", "load.i64 volatile base\n"),
            ("store next, base", "store volatile next, base"),
            ("store next, base", "store next, base\n  store seed, base+4"),
            ("store next, base", "store next, base\n  store seed, base"),
            ("store next, base", "store next, base\n  q = iadd base, seed\n  store seed, q"),
            ("store next, base", "brif seed, block4, block5\nblock4:\n  store next, base\n  jump block5\nblock5:"),
            ("store next, base", "store next, base\n  store base, data"),
            ("next = iadd i, one", "next = iadd i, three"),
            ("p = iadd data, off", "p = iadd data, zero"),
            ("icmp ne i, three", "icmp ne i, seed"),
            ("icmp ne i, three", "icmp eq i, three"),
            ("icmp ne i, three", "icmp ne i, zero"),
            ("three = iconst.i64 3", "three = iconst.i64 5"),
            ("block1:", "block1: cold"),
        ] {
            check(&STACK_ITER.replace(from, to), true, lim);
        }
    }

    #[test]
    fn guarded_chunk_count_preserves_partial_and_wrapping_trips() {
        let src = r#"
func @chunks(i8) -> i8 export {
block0(len: i8):
  zero = iconst.i8 0
  limit = iconst.i8 22
  ok = icmp ult len, limit
  brif ok, block1, block4
block1:
  bias = iconst.i8 3
  shift = iconst.i8 2
  rounded = iadd len, bias
  count = ushr rounded, shift
  jump block2(zero)
block2(i: i8):
  more = icmp ult i, count
  brif more, block3, block5
block3:
  one = iconst.i8 1
  next = iadd i, one
  jump block2(next)
block4:
  return zero
block5:
  return i
}
"#;
        // A signed guard admits negative inputs. With the larger unsigned
        // limit, adding the bias can wrap even though most counts are large.
        for (source, unrolled) in [
            (src.to_owned(), true),
            (src.replace("ult len", "slt len"), false),
            (src.replace("iconst.i8 22", "iconst.i8 -1"), false),
        ] {
            let orig = parse_module(&source).unwrap();
            verify_module(&orig).unwrap();
            let mut m = orig.clone();
            let id = m.decls.func_by_name("chunks").unwrap();
            let cx = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
            let f = m.bodies[id.index()].as_mut().unwrap();
            assert_eq!(run(f, &cx), unrolled, "{source}");
            assert_eq!(may_have_loops(f), !unrolled, "{f}");
            verify_module(&m).unwrap();
            for len in 0..=255 {
                let args = [Val::new(Type::I8, len)];
                check_refines(&run_outcome(&orig, id, &args, 1000), &run_outcome(&m, id, &args, 1000)).unwrap();
            }
        }
    }

    #[test]
    fn bounded_trip_count_unrolls_and_promotes_small_stack_array() {
        // `weights: [u16; 8]` filled at constant indices, then summed over `for j in 0..n`
        // where `n = umin(raw_n, 8)`. Guarded full unrolling eliminates the loop and lets
        // SROA promote the entire `[u16; 8]` stack slot into SSA registers!
        let src = r#"
func @f(i64, i16) -> i64 export {
  ss0 = slot 16 align 2
block0(raw_n: i64, base: i16):
  arr = stack_addr ss0
  k1 = iconst.i16 1
  w0 = iadd base, k1
  w1 = iadd w0, k1
  w2 = iadd w1, k1
  w3 = iadd w2, k1
  w4 = iadd w3, k1
  w5 = iadd w4, k1
  w6 = iadd w5, k1
  w7 = iadd w6, k1
  store w0, arr+0
  store w1, arr+2
  store w2, arr+4
  store w3, arr+6
  store w4, arr+8
  store w5, arr+10
  store w6, arr+12
  store w7, arr+14
  k8 = iconst.i64 8
  n = umin raw_n, k8
  z = iconst.i64 0
  jump block1(z, z)
block1(j: i64, sum: i64):
  c = icmp ult j, n
  brif c, block2, block3
block2:
  sh = iconst.i64 1
  off = ishl j, sh
  p = iadd arr, off
  v = load.i16 p
  ve = uext.i64 v
  nsum = iadd sum, ve
  nj = iadd j, sh
  jump block1(nj, nsum)
block3:
  return sum
}
"#;
        let orig = forge_ir::parse::parse_module(src).unwrap();
        forge_ir::verify::verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
        crate::run_passes(&["unroll", "cfg_simplify", "sroa", "instcombine", "cse", "dce"], m.bodies[id.index()].as_mut().unwrap(), &cx);
        forge_ir::verify::verify_module(&m).unwrap();
        let f_opt = m.body(id).unwrap();
        let text = forge_ir::print::function_to_string(f_opt, Some(&m.decls));
        assert!(!may_have_loops(f_opt), "loop should be fully unrolled:\n{text}");
        assert!(!text.contains("load.i16") && !text.contains("store "), "stack array should promote to SSA:\n{text}");
        for raw_n in [0u64, 1, 2, 3, 4, 5, 7, 8, 9, 100] {
            let args = [Val::u64(raw_n), Val::new(Type::I16, 10)];
            check_refines(&run_outcome(&orig, id, &args, 500), &run_outcome(&m, id, &args, 500)).unwrap();
        }

        // Negative: unbounded `raw_n` (without `umin(..., 8)`) must NOT unroll!
        let neg = src.replace("  n = umin raw_n, k8\n", "").replace("icmp ult j, n", "icmp ult j, raw_n");
        let mut m2 = forge_ir::parse::parse_module(&neg).unwrap();
        let id2 = m2.decls.func_by_name("f").unwrap();
        let cx2 = PassCtx { decls: &m2.decls, level: OptLevel::O3, attrs: None };
        assert!(!run(m2.bodies[id2.index()].as_mut().unwrap(), &cx2));
    }

    #[test]
    fn bounded_write_and_read_weights_u16_8_with_v128_zero_init_unrolls_and_sroas() {
        // Models `move_ants`: `let mut weights = [0u16; 8]` (v128 zero-init),
        // bounded write loop `for j in 0..valid_count` (body > 24 insts with
        // bounds check + slice lookup + stack-array store), followed by bounded
        // read loop with early break. Both loops unroll and `weights` completely
        // SROAs into SSA registers with zero stack loads/stores.
        let src = r#"
decl @panic_bounds(i64, i64) import noreturn cold
func @f(i64, i64, i64, i64) -> i64 export {
  ss0 = slot 16 align 16
block0(slice_ptr: i64, slice_len: i64, raw_n: i64, pick: i64):
  arr = stack_addr ss0
  vz = vconst.v128 0, 0
  store vz, arr
  k8 = iconst.i64 8
  n = umin raw_n, k8
  z = iconst.i64 0
  jump block1(z)
block1(j: i64):
  c = icmp ult j, n
  brif c, block2, block4(z, z)
block2:
  k1 = iconst.i64 1
  k3 = iconst.i64 3
  k7 = iconst.i64 7
  k15 = iconst.i64 15
  idx0 = ishl j, k1
  idx1 = iadd idx0, k1
  idx2 = bxor idx1, k3
  idx3 = band idx2, k7
  idx4 = iadd idx3, k1
  idx5 = band idx4, k7
  in_b = icmp ult idx5, slice_len
  brif in_b, block3, block8
block3:
  soff = ishl idx5, k1
  saddr = iadd slice_ptr, soff
  raw = load.i16 notrap saddr
  w0 = uext.i64 raw
  w1 = iadd w0, k1
  w2 = bxor w1, k15
  w3 = iadd w2, j
  w16 = trunc.i16 w3
  woff = ishl j, k1
  waddr = iadd arr, woff
  store w16, waddr
  nj = iadd j, k1
  jump block1(nj)
block8: cold
  call @panic_bounds(idx5, slice_len)
  trap
block4(r: i64, acc: i64):
  cr = icmp ult r, n
  brif cr, block5, block7(acc)
block5:
  sh = iconst.i64 1
  roff = ishl r, sh
  raddr = iadd arr, roff
  wv = load.i16 raddr
  we = uext.i64 wv
  nacc = iadd acc, we
  hit = icmp ugt nacc, pick
  brif hit, block7(nacc), block6
block6:
  nr = iadd r, sh
  jump block4(nr, nacc)
block7(res: i64):
  return res
}
"#;
        let orig = forge_ir::parse::parse_module(src).unwrap();
        forge_ir::verify::verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
        crate::run_passes(&["unroll", "cfg_simplify", "sroa", "instcombine", "cse", "dce"], m.bodies[id.index()].as_mut().unwrap(), &cx);
        forge_ir::verify::verify_module(&m).unwrap();
        let f_opt = m.body(id).unwrap();
        let text = forge_ir::print::function_to_string(f_opt, Some(&m.decls));
        assert!(!may_have_loops(f_opt), "both bounded loops should fully unroll:\n{text}");
        assert!(!text.contains("stack_addr") && !text.contains("store "), "weights [u16; 8] must completely SROA:\n{text}");
    }

    #[test]
    fn bounded_pointer_iterator_loop_unrolls_and_sroas() {
        // `for p in base..base + (n << 1)` where `n = umin(raw_n, 8)`.
        let src = r#"
func @f(i64, i16) -> i64 export {
  ss0 = slot 16 align 2
block0(raw_n: i64, base_v: i16):
  arr = stack_addr ss0
  k0 = iconst.i64 0
  store k0, arr+0
  store k0, arr+8
  k8 = iconst.i64 8
  n = umin raw_n, k8
  sh = iconst.i64 1
  bytes = ishl n, sh
  end = iadd arr, bytes
  jump block1(arr, base_v)
block1(p: i64, v: i16):
  c = icmp ne p, end
  brif c, block2, block3(arr, k0)
block2:
  store v, p
  k1_16 = iconst.i16 1
  nv = iadd v, k1_16
  k2 = iconst.i64 2
  np = iadd p, k2
  jump block1(np, nv)
block3(q: i64, acc: i64):
  c2 = icmp ne q, end
  brif c2, block4, block5(acc)
block4:
  x = load.i16 q
  xe = uext.i64 x
  nacc = iadd acc, xe
  k2b = iconst.i64 2
  nq = iadd q, k2b
  jump block3(nq, nacc)
block5(res: i64):
  return res
}
"#;
        let orig = forge_ir::parse::parse_module(src).unwrap();
        forge_ir::verify::verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
        crate::run_passes(&["unroll", "cfg_simplify", "sroa", "instcombine", "cse", "dce"], m.bodies[id.index()].as_mut().unwrap(), &cx);
        forge_ir::verify::verify_module(&m).unwrap();
        let f_opt = m.body(id).unwrap();
        let text = forge_ir::print::function_to_string(f_opt, Some(&m.decls));
        assert!(!may_have_loops(f_opt), "bounded ptr loops should fully unroll:\n{text}");
        assert!(!text.contains("load.i16") && !text.contains("store "), "stack array should SROA:\n{text}");
        for raw_n in [0u64, 1, 2, 3, 5, 8, 9, 100] {
            let args = [Val::u64(raw_n), Val::new(Type::I16, 7)];
            check_refines(&run_outcome(&orig, id, &args, 500), &run_outcome(&m, id, &args, 500)).unwrap();
        }
    }

    #[test]
    fn unrolls_doubling_iv_loop_both_shl_and_self_add() {
        for step_ir in ["c1 = iconst.i64 1\n  hn = ishl h, c1", "hn = iadd h, h"] {
            let src = format!(
                r#"
func @f(i64) -> i64 export {{
block0(x: i64):
  h0 = iconst.i64 1
  lim = iconst.i64 8
  jump block1(h0, x)
block1(h: i64, acc: i64):
  go = icmp ult h, lim
  brif go, block2, block3
block2:
  acc1 = iadd acc, h
  {step_ir}
  jump block1(hn, acc1)
block3:
  return acc
}}
"#
            );
            let orig = parse_module(&src).unwrap();
            verify_module(&orig).unwrap();
            let mut m = orig.clone();
            let id = m.decls.func_by_name("f").unwrap();
            let cx = crate::PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
            crate::run_passes(&["unroll", "instcombine", "cfg_simplify", "dce"], m.bodies[id.index()].as_mut().unwrap(), &cx);
            verify_module(&m).unwrap();
            let f = m.body(id).unwrap();
            assert_eq!(f.layout.len(), 1, "doubling loop should fully unroll:\n{f}");
            for x in [0i64, 1, 42, -7] {
                let args = [Val::i64(x)];
                check_refines(&run_outcome(&orig, id, &args, 200), &run_outcome(&m, id, &args, 200)).unwrap();
            }
        }
    }

    #[test]
    fn unrolls_a_loop_tested_on_the_index_plus_a_constant() {
        // `while i + 1 < N { ..i, i + 1..; i += 2 }` reads two elements a
        // trip; in `i8` the test also wraps (`255 + 1 < N`).
        for (ty, init, lim) in [("i64", 0u64, 4), ("i64", 0, 5), ("i64", 0, 1), ("i64", 0, 9), ("i64", 3, 4), ("i8", 255, 4), ("i8", 253, 4), ("i8", 250, 255)] {
            for test in ["go = icmp ult j, lim", "go = icmp ugt lim, j"] {
                for bias in ["j = iadd i, one", "j = iadd one, i"] {
                    let src = format!(
                        r#"
func @f(i64) -> i64 export {{
block0(x: i64):
  start = iconst.{ty} {init}
  lim = iconst.{ty} {lim}
  jump block1(start, x)
block1(i: {ty}, acc: i64):
  one = iconst.{ty} 1
  {bias}
  {test}
  brif go, block2, block3
block2:
  wi = uext.i64 i
  wj = uext.i64 j
  a = imul acc, wj
  acc1 = iadd a, wi
  two = iconst.{ty} 2
  i2 = iadd i, two
  jump block1(i2, acc1)
block3:
  return acc
}}
"#
                    )
                    .replace("uext.i64 i\n", if ty == "i64" { "iadd i, i\n" } else { "uext.i64 i\n" })
                    .replace("wj = uext.i64 j", if ty == "i64" { "wj = iadd j, j" } else { "wj = uext.i64 j" });
                    let orig = parse_module(&src).unwrap_or_else(|e| panic!("{e}\n{src}"));
                    verify_module(&orig).unwrap();
                    let mut m = orig.clone();
                    let id = m.decls.func_by_name("f").unwrap();
                    let cx = crate::PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
                    crate::run_passes(&["unroll", "instcombine", "cfg_simplify", "dce"], m.bodies[id.index()].as_mut().unwrap(), &cx);
                    verify_module(&m).unwrap();
                    let f = m.body(id).unwrap();
                    assert_eq!(f.layout.len(), 1, "{ty} from {init} below {lim} should fully unroll:\n{f}");
                    for x in [0i64, 1, 42, -7] {
                        let args = [Val::i64(x)];
                        check_refines(&run_outcome(&orig, id, &args, 200), &run_outcome(&m, id, &args, 200)).unwrap();
                    }
                }
            }
        }
        // A bound that is not a constant keeps the loop: the trips are not known.
        let src = r#"
func @f(i64, i64) -> i64 export {
block0(x: i64, lim: i64):
  start = iconst.i64 0
  jump block1(start, x)
block1(i: i64, acc: i64):
  one = iconst.i64 1
  j = iadd i, one
  go = icmp ult j, lim
  brif go, block2, block3
block2:
  a = imul acc, j
  two = iconst.i64 2
  i2 = iadd i, two
  jump block1(i2, a)
block3:
  return acc
}
"#;
        let mut m = parse_module(src).unwrap();
        let id = m.decls.func_by_name("f").unwrap();
        let cx = crate::PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        assert!(!run(m.bodies[id.index()].as_mut().unwrap(), &cx));
    }

    /// Halving loops of the form `while size > 1 { half = size >> 1; ...; size -= half; }`
    /// (such as `core::slice::binary_search_by` over a static table) have a
    /// constant trip count and fully unroll at O3.
    #[test]
    fn unrolls_constant_halving_sub_ushr_loop() {
        let src = r#"
func @bsearch_steps(i64) -> i64 export {
block0(target: i64):
  n0 = iconst.i64 25
  base0 = iconst.i64 0
  jump block1(n0, base0)
block1(size: i64, base: i64):
  one = iconst.i64 1
  go = icmp ugt size, one
  brif go, block2, block3
block2:
  half = ushr size, one
  mid = iadd base, half
  le = icmp ule mid, target
  next_base = select le, mid, base
  next_size = isub size, half
  jump block1(next_size, next_base)
block3:
  return base
}
"#;
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("bsearch_steps").unwrap();
        let cx = crate::PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        assert!(run(m.bodies[id.index()].as_mut().unwrap(), &cx));
        verify_module(&m).unwrap();
        let ir = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
        assert!(!ir.contains("ushr"), "expected halving loop to fully unroll and fold:\n{ir}");
        for target in [0u64, 1, 7, 12, 24, 25, 100] {
            let args = [Val::u64(target)];
            check_refines(&run_outcome(&orig, id, &args, 500), &run_outcome(&m, id, &args, 500)).unwrap();
        }
    }
}
