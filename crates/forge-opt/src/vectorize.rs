//! Loop vectorizer (`loop_vectorize`).
//!
//! Handles innermost counted loops of the shape left by rustc lowering plus
//! the scalar pipeline (top-tested, the body a chain of blocks):
//!
//! ```text
//! H(p, r, ..):  c = icmp ult p, n ; brif c, B1, E(..)
//! B1:           ... ; brif p <u len, B2, Panic(..)
//! B2:           ... ; jump H(p + 1, r + x, ..)
//! ```
//!
//! * Side exits (bounds checks, invariant tests) join the guard: if the vector iterations could take one, the original loop runs.
//! * `p` is an induction (`p + step`, step a power of two) compared with a
//!   loop-invariant bound (`ult`, `slt` or `ne`). Other header params must be
//!   inductions too, integer reductions (`iadd isub smin smax umin umax` of
//!   the param and a value, the param used nowhere else), boolean
//!   all-zero/any-nonzero reductions (a lane value tested for zero, combined
//!   with `and`/`or` or a select), ordered floating-point reductions
//!   (`fadd`/`fsub` of the param and a vectorized value, accumulated in strict
//!   left-to-right IEEE-754 order with no reassociation), accumulator-first
//!   floating-point min/max reductions (`fmin`/`fmax` of the param and a
//!   vectorized value, packed into lanes before one horizontal reduction), or
//!   unchanged.
//! * Only what the stores and reductions need is vectorized: unit-stride
//!   loads and stores (address = loop-invariant base + induction * element
//!   size), grouped contiguous tuples of `G` elements when every store
//!   advances by `G * element size` (each tuple becomes one v128 memory op),
//!   lane-wise arithmetic expressible with the vector instructions,
//!   compares feeding selects. Address arithmetic stays scalar (computed for
//!   lane 0, lanes are lane 0 + k * stride). Loop-invariant scalars are
//!   splatted before the vector loop. All vector values have lanes of one
//!   width `W`; `VF = 128 / W`, interleaved by 2 (`UF`) when the body is small.
//!   At O3 on x86-64, small two-input floating point transforms can take
//!   eight parts, completing each store before starting the next part.
//!   On x86-64 and wasm32 with SIMD128, load-only loops can widen pairs of
//!   unsigned 32-bit samples for 64-bit reductions, including widening products.
//! * A sum may be wider than what it adds (`r + uext(x)`, `r + sext(x)`,
//!   `x` of `W` bits): each vector of `x` is added to an accumulator of
//!   the sum's lanes by pairwise widening additions (lanes `2k` and `2k + 1`
//!   extended and added, the lane width doubling until it is the sum's).
//!   Which lane of the accumulator an element lands in does not matter to
//!   the sum of them all. Not on wasm32.
//! * A loop that only reduces (no store) is as fast as the dependency chain
//!   through its accumulators allows: at O3 on AArch64 and x86-64 it is
//!   interleaved by 4 when the vector registers allow, and a second vector
//!   loop of one vector per iteration takes what is left before the scalar
//!   loop does.
//!
//! A bottom-tested single-block loop is handled too (`slice::Iter::fold`, so
//! `sum`, `max`, `min`, `for_each` over a slice):
//!
//! ```text
//! B(p, r, ..):  ... ; p' = p + 1 ; c = icmp ne p', n ; brif c, B(p', r + x, ..), E(r + x, ..)
//! ```
//!
//! Its test is on the induction's next value, and its values reach the
//! outside only as arguments of the exit edge, each loop invariant or the
//! next value of a param. It runs at least once, so the block after the
//! vector loop makes the last vector iteration's test itself and leaves
//! without the scalar loop when that was the last one.
//!
//! The loop itself becomes the scalar epilogue. Every entry edge goes to a
//! new guard block that computes the trip count `T` and `K = T & -(VF*UF)`,
//! and checks overlap for ranges whose disjointness is unknown. Accesses
//! with the same address touch the same lane in the same iteration.
//! If `K == 0` or a check fails the original loop runs alone;
//! otherwise the vector loop runs `K` iterations, then a middle block
//! reduces the accumulators and enters the scalar loop with the advanced
//! inductions, which runs the remaining `T - K` iterations (and the exit
//! test).

use forge_ir::analysis::Cfg;
use forge_ir::*;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::alias::{AliasInfo, Base, loc};
use crate::unroll::strip_nonnull;
use crate::util::*;

mod slice_reduce;
mod predicated;

/// Largest loop body (header + body instructions) considered.
const MAX_BODY: usize = 96;
/// Most runtime overlap checks per loop.
const MAX_CHECKS: usize = 16;
/// Interleave by 2 when at most this many vector instructions per part.
const MAX_VEC_FOR_UF2: usize = 24;
/// Most parts a vector iteration is interleaved by.
const MAX_UF: usize = 8;
/// Parts of a loop that only reduces, where the vector registers allow.
const WIDE_UF: usize = 4;
/// Vector registers a loop interleaved by [`WIDE_UF`] may keep live at once:
/// what x86-64 has without AVX-512.
const WIDE_UF_REGS: usize = 16;
/// Vector registers a loop interleaved by [`MAX_UF`] may keep live at once
/// on AArch64, which has 32.
const MAX_UF_REGS: usize = 32;
/// Most blocks in a loop chain (header, body blocks and latch).
const MAX_CHAIN: usize = 16;

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    // wasm32 without `simd128`: no v128 at all.
    if f.ptr_32 && !cx.decls.wasm_simd() {
        return false;
    }
    let mut changed = false;
    // Canonical reductions (`c ? a + x : a` -> `a + (c ? x : 0)`) first. The
    // O2 pipeline leaves them alone, and so does its vectorizer. Include
    // bottom-tested loops whose exit and backedge share the new sum
    // (Wave29Sort.filter_loop).
    let is_select = |i: Inst| matches!(f.inst(i), InstData::Select { .. });
    if cx.level == crate::OptLevel::O3
        && f.layout_insts().any(|(_, i)| is_select(i))
        && chain_loops(f, &Cfg::compute(f)).into_iter().chain(self_loops(f))
            .any(|chain| chain.iter().any(|&x| f.block_insts(x).iter().any(|&i| is_select(i))))
    {
        changed |= crate::run_pass("instcombine", f, cx);
        changed |= crate::run_pass("dce", f, cx);
    }
    let o3 = cx.level == crate::OptLevel::O3;
    let avx2 = has_avx2(f, cx);
    let x86_64 = cx.decls.x86_64 || avx2;
    let target = Target {
        x86_64,
        avx2,
        widen_loads: (x86_64 || cx.decls.wasm_simd()) && o3,
        wide_uf: !f.ptr_32 && o3,
        quick_uf2: x86_64,
        stream_stores: x86_64 && o3,
        max_uf: !f.ptr_32 && !x86_64 && o3,
        psadbw_widen: x86_64,
    };
    let count_skipped = crate::search_vec::run_count(f, cx, avx2);
    let (vectorized, counted) = vectorize_loops(f, target, &count_skipped);
    if o3 && avx2 && !vectorized && count_skipped.is_empty() {
        changed |= predicated::try_vectorize(f, cx, target);
    }
    let search_vectorized = crate::search_vec::run(f, cx, avx2);
    // A vector loop with a known trip count (`for i in 0..64` over a block)
    // runs a few trips and never its scalar rest: fold its guard and unroll
    // it whole, so the copies into and out of the block's temporaries become
    // straight-line code that SROA and `memcpyopt` take apart.
    if counted && o3 {
        crate::run_pass("instcombine", f, cx);
        crate::run_pass("unroll", f, cx);
    }
    changed | !count_skipped.is_empty() | vectorized | search_vectorized
}

/// Match the AVX2 implications in `forge_x86_64::X86Features::from_names`.
/// A bare `avx512cd`, for example, doesn't even enable YMM registers there.
/// See Wave28Vec.feature_agreement and Wave28Vec.needs_avx2.
fn has_avx2(f: &Function, cx: &PassCtx) -> bool {
    !f.ptr_32
        && cx.decls.func_by_name(&f.name).is_some_and(|id| {
            cx.decls.func(id).target_features().iter().any(|t| {
                matches!(t.as_str(), "avx2" | "vaes" | "avx512f" | "avx512vl" | "avx512bw" | "avx512dq" | "avx512ifma" | "avx512vbmi")
            })
        })
}

/// What the target makes worthwhile.
#[derive(Copy, Clone, Default)]
struct Target {
    /// Targeting x86-64 (SSE2..SSE4.2 baseline, optionally AVX2).
    x86_64: bool,
    /// Function enables AVX2 (native 256-bit `v256` integer/FP ops and per-lane variable shifts).
    avx2: bool,
    /// Pairs of unsigned 32-bit loads widen to 64-bit lanes (see the module docs).
    widen_loads: bool,
    /// Loops that only reduce are interleaved by [`WIDE_UF`].
    wide_uf: bool,
    /// ... except those whose reductions all take one cycle a step
    /// ([`quick_reduction`]), which keep two parts a trip.
    quick_uf2: bool,
    /// Schedule small floating point transforms one vector at a time.
    stream_stores: bool,
    /// Loops that only reduce are interleaved by [`MAX_UF`] when the 32
    /// vector registers of AArch64 hold every part.
    max_uf: bool,
    /// Unsigned byte widening sums into 32/64-bit lanes widen to 64-bit lanes
    /// so x86-64 lowers the 3-step byte sum to a single SSE2 `psadbw`.
    psadbw_widen: bool,
}

/// x86-64 adds (or ands, ors, xors) vectors in a cycle: two accumulators
/// keep up with the loads, and on Zen 4 a loop reading 64 bytes a trip
/// streams from L2 13% slower than one reading 32 (`av_for_sum_u32` over
/// 256 KiB), whatever the accumulators. A minimum or maximum without
/// SSE4.1, a product or a float sum waits several cycles for each
/// accumulator and keeps four.
fn quick_reduction(pk: &ParamKind) -> bool {
    match *pk {
        ParamKind::Red { op, .. } => matches!(op, BinaryOp::Iadd | BinaryOp::Isub | BinaryOp::Band | BinaryOp::Bor | BinaryOp::Bxor),
        ParamKind::ZeroRed { .. } | ParamKind::Ind { .. } | ParamKind::Same => true,
        ParamKind::OrderedFpRed { .. } => false,
    }
}

/// `h` runs what is left of a vector loop: an entry edge comes from the block
/// after a SIMD loop, which hands over the value its induction reached as the
/// header's param `iv`. (The fallback of a failed overlap check is the same
/// loop.) After a bottom-tested loop that block ends in the exit test.
pub(crate) fn is_vector_tail(f: &Function, cfg: &Cfg, h: Block, iv: usize) -> bool {
    cfg.preds(h).iter().any(|&mid| {
        let &[v] = cfg.preds(mid) else { return false };
        if v == mid || !cfg.preds(v).contains(&v) {
            return false;
        }
        let dest = match f.terminator(mid).map(|t| *f.inst(t)) {
            Some(InstData::Jump { dest }) => dest,
            Some(InstData::Brif { then_dest, else_dest, .. }) if (then_dest.block == h) != (else_dest.block == h) => {
                if then_dest.block == h { then_dest } else { else_dest }
            }
            _ => return false,
        };
        let from_v = |x: Value| match f.value_def(x) {
            ValueDef::Param(b, _) => b == v,
            ValueDef::Result(i, _) => f.block_insts(v).contains(&i),
            ValueDef::Alias(_) => false,
        };
        let from_guard = |x: Value| {
            let mut vph = None;
            for &p in cfg.preds(v) {
                if p != v {
                    if vph.is_some() {
                        return false;
                    }
                    vph = Some(p);
                }
            }
            let Some(vph) = vph else { return false };
            let &[g] = cfg.preds(vph) else { return false };
            matches!(f.value_def(x), ValueDef::Result(i, _) if f.block_insts(g).contains(&i))
                && cfg.preds(h).contains(&g)
        };
        f.list(dest.args).get(iv).is_some_and(|&x| {
            let x = f.resolve(x);
            from_v(x) || from_guard(x)
        })
            && f.block_insts(v).iter().any(|&i| match *f.inst(i) {
                InstData::Load { ty, .. } => ty.is_vector(),
                InstData::Store { value, .. } => f.value_type(value).is_vector(),
                InstData::VBinary { .. } => true,
                _ => false,
            })
    })
}

pub fn loop_vectorize(f: &mut Function) -> bool {
    vectorize_loops(f, Target::default(), &[]).0
}

/// Vectorizes what it can; returns whether it did, and whether one of the
/// loops it vectorized has a constant trip count ([`constant_trips`]).
fn vectorize_loops(f: &mut Function, target: Target, skip_headers: &[Block]) -> (bool, bool) {
    let mut cfg = Cfg::compute(f);
    let mut cands = chain_loops(f, &cfg);
    cands.extend(self_loops(f));
    if cands.is_empty() {
        return (false, false);
    }
    let mut changed = false;
    let mut counted = false;
    for chain in cands {
        // Skip loops already vectorized by `search_vec::run_count` (both vector
        // header and `< VL` scalar tail) as well as cold loops.
        if chain.first().is_some_and(|h| skip_headers.contains(h))
            || chain.iter().any(|b| f.blocks[b.index()].cold)
        {
            continue;
        }
        let target = Target { widen_loads: target.widen_loads && chain.len() == 2, ..target };
        if let Some(plan) = analyze(f, &cfg, &chain, target) {
            counted |= constant_trips(f, &plan);
            transform(f, &plan);
            changed = true;
            cfg = Cfg::compute(f);
        } else if target.avx2 && target.wide_uf && slice_reduce::try_vectorize(f, &cfg, &chain) {
            changed = true;
            cfg = Cfg::compute(f);
        }
    }
    (changed, counted)
}

/// Whether the plan's loop is entered once, with its induction starting at
/// a constant and compared with a constant bound: its guard then folds to a
/// constant number of vector trips.
fn constant_trips(f: &Function, plan: &Plan) -> bool {
    let [(t, e)] = plan.entries[..] else { return false };
    let start = f.list(edge(f, t, e as usize).args).get(plan.iv).copied();
    start.is_some_and(|v| iconst_of(f, f.resolve(v)).is_some()) && iconst_of(f, f.resolve(plan.bound)).is_some()
}

/// Loops made of a header `H` ending in a `brif` with one edge to `B` and
/// the other leaving the loop, and a body `B` whose only predecessor is `H`
/// and which jumps back to `H`. Found by pattern in one pass (no dominator
/// tree): with `B` reachable only from `H`, `H` dominates `B`, so {H, B} is
/// a natural loop with header `H`, and it contains no other loop.
pub(crate) fn two_block_loops(f: &Function) -> Vec<(Block, Block)> {
    let mut npreds = vec![0u32; f.blocks.len()];
    let mut cands = Vec::new();
    for &b in &f.layout {
        if let Some(t) = f.terminator(b) {
            f.for_each_dest(t, |bc| npreds[bc.block.index()] += 1);
            if let InstData::Jump { dest } = *f.inst(t)
                && dest.block != b
            {
                cands.push((dest.block, b));
            }
        }
    }
    cands.retain(|&(h, b)| {
        npreds[b.index()] == 1
            && match f.terminator(h).map(|t| *f.inst(t)) {
                Some(InstData::Brif { then_dest, else_dest, .. }) => {
                    (then_dest.block == b) != (else_dest.block == b) && then_dest.block != h && else_dest.block != h
                }
                _ => false,
            }
    });
    cands
}

/// The edges of terminator `t` that go to `to`.
fn edges_to(f: &Function, t: Inst, to: Block) -> usize {
    (0..num_edges(f, t)).filter(|&e| edge(f, t, e).block == to).count()
}

/// Innermost loops `[H, B1, .., Bk]`: `Bk` jumps to `H`, each `Bi` has one predecessor, the rest branch once to the next block.
pub(crate) fn chain_loops(f: &Function, cfg: &Cfg) -> Vec<Vec<Block>> {
    let mut npreds = vec![0u32; f.blocks.len()];
    for &b in &f.layout {
        if let Some(t) = f.terminator(b) {
            f.for_each_dest(t, |bc| npreds[bc.block.index()] += 1);
        }
    }
    let mut out = Vec::new();
    'latches: for &latch in &f.layout {
        let Some(t) = f.terminator(latch) else { continue };
        let InstData::Jump { dest } = *f.inst(t) else { continue };
        let h = dest.block;
        if h == latch {
            continue;
        }
        let mut chain = vec![latch];
        loop {
            let cur = *chain.last().unwrap();
            if chain.len() >= MAX_CHAIN || npreds[cur.index()] != 1 {
                continue 'latches;
            }
            let &[p] = cfg.preds(cur) else { continue 'latches };
            if p == h {
                break;
            }
            if chain.contains(&p) {
                continue 'latches;
            }
            chain.push(p);
        }
        chain.push(h);
        chain.reverse();
        let ok = chain[..chain.len() - 1].iter().enumerate().all(|(k, &b)| {
            let Some(t) = f.terminator(b) else { return false };
            let shape = match f.inst(t) {
                InstData::Brif { .. } => true,
                InstData::Switch { .. } | InstData::Jump { .. } => k > 0,
                _ => false,
            };
            let mut leaves = true;
            f.for_each_dest(t, |bc| leaves &= bc.block == chain[k + 1] || !chain.contains(&bc.block));
            shape && leaves && edges_to(f, t, chain[k + 1]) == 1
        });
        if ok {
            out.push(chain);
        }
    }
    out
}

/// Bottom-tested loops of one block `B`, which ends in a `brif` with one
/// edge back to `B`: each a chain of that block alone.
pub(crate) fn self_loops(f: &Function) -> impl Iterator<Item = Vec<Block>> + '_ {
    f.layout.iter().filter_map(move |&b| {
        let t = f.terminator(b)?;
        (matches!(f.inst(t), InstData::Brif { .. }) && edges_to(f, t, b) == 1).then(|| vec![b])
    })
}

/// What must hold on the hot path at a side exit, for every vector iteration.
#[derive(Clone, PartialEq, Eq, Debug)]
enum SideGuard {
    /// The loop-invariant `v` is nonzero (`want`) or zero.
    Truth { v: Value, want: bool },
    /// The loop-invariant selector `v` is one of `cases`, or none of them when `default`.
    Cases { v: Value, cases: SmallVec<[u64; 4]>, default: bool },
    /// `x cc l` (`l` loop invariant, or 0 when `None`), with `x` growing by `stride` (a power of two) per iteration.
    Range { x: Value, stride: i64, l: Option<Value>, cc: IntCC },
    /// `lo <=u hi` checked only at re-entry guard blocks (`entered_twice`, e.g.
    /// the tail vector loop after a `WIDE_UF` loop) to preserve dominance of a
    /// pruned [`SideGuard::Range`] across wrapping steps.
    TailUle { lo: Value, hi: Value },
}

/// `v` is computed only by pure instructions of `cond` (the loop blocks after the header), so the guard may compute it early.
fn speculatable(f: &Function, cond: &FxHashMap<Inst, ()>, v: Value, seen: &mut FxHashMap<Value, ()>) -> bool {
    let v = f.resolve(v);
    if seen.insert(v, ()).is_some() {
        return true;
    }
    let ValueDef::Result(i, _) = f.value_def(v) else { return true };
    if !cond.contains_key(&i) {
        return true;
    }
    if !f.inst(i).is_pure() {
        return false;
    }
    let mut ok = true;
    f.for_each_arg(i, |a| ok &= speculatable(f, cond, a, seen));
    ok
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
enum ZeroRedKind {
    /// `p' = band(p, icmp eq val, 0)`: `fin = band(p0, all_zero)`
    AllZeroAnd,
    /// `p' = select(icmp eq val, 0, p, 0)` (or `select(icmp ne val, 0, 0, p)`): `fin = select(all_zero, p0, 0)`
    AllZeroSelect,
    /// `p' = bor(p, icmp ne val, 0)`: `fin = bor(p0, any_nz)`
    AnyNonZeroOr,
    /// `p' = select(icmp ne val, 0, 1, p)` (or `select(icmp eq val, 0, p, 1)`): `fin = select(any_nz, 1, p0)`
    AnyNonZeroSelect,
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
enum ParamKind {
    /// `p' = p + step`.
    Ind { step: i64 },
    /// `r' = op(r, x)` (`isub`: r on the left); `upd` is `r'`. Float
    /// `fmin`/`fmax` are allowed only with the accumulator on the left: on the
    /// min/max total order any grouping of non-NaN lanes agrees, and a NaN
    /// accumulator (all such lanes hold the same quieted init) wins every tie.
    Red { op: BinaryOp, upd: Value, x: Value },
    /// Boolean all-zero / any-nonzero reduction over a vector lane value `val`.
    ZeroRed { kind: ZeroRedKind, upd: Value, val: Value },
    /// Ordered floating-point reduction `r' = fadd(r, x)` / `fadd(x, r)` / `fsub(r, x)`.
    /// `x` is computed in SIMD lanes and accumulated into scalar `r` in strict
    /// left-to-right IEEE-754 order without reassociation.
    OrderedFpRed { op: BinaryOp, upd: Value, x: Value, acc_lhs: bool },
    /// Not changed by the loop.
    Same,
}

/// Matches unsigned saturating subtraction `lhs.saturating_sub(rhs)` in its
/// lowered IR forms:
/// * `(val, of) = overflow.usub lhs, rhs; select of, 0, val`
/// * `select (lhs >=u rhs / lhs >u rhs), (lhs - rhs), 0`
/// * `select (lhs <u rhs / lhs <=u rhs), 0, (lhs - rhs)`
/// * `select (lhs != 0), (lhs - 1), 0|lhs` (and inverted `lhs == 0`)
fn match_usub_sat(f: &Function, cond: Value, a: Value, b: Value) -> Option<(Value, Value)> {
    let cond = f.resolve(cond);
    let (a, b) = (f.resolve(a), f.resolve(b));
    let ty = f.value_type(a);
    if !ty.is_int() || VecShape::from_lane(ty).is_none() || f.value_type(b) != ty {
        return None;
    }
    // Form 1: `(val, of) = overflow.usub lhs, rhs; select of, 0, val`
    if let ValueDef::Result(ov, 1) = f.value_def(cond)
        && let InstData::Overflow { op: OverflowOp::Usub, args: [lhs, rhs] } = *f.inst(ov)
        && iconst_of(f, a).is_some_and(|(_, k)| k == 0)
        && b == f.resolve(f.result(ov, 0))
    {
        return Some((f.resolve(lhs), f.resolve(rhs)));
    }
    // Form 2: `icmp` selecting between `lhs - rhs` and `0` (or `lhs` when `rhs == 1`).
    let InstData::Icmp { cc, args: [cx, cy] } = *f.value_inst_data(cond)? else { return None };
    let (cx, cy) = (f.resolve(cx), f.resolve(cy));
    if f.value_type(cx) != ty {
        return None;
    }
    for (sub_arm, zero_arm, eff_cc) in [(a, b, cc), (b, a, cc.inverse())] {
        let Some(&InstData::Binary { op: BinaryOp::Isub, args: [lhs, rhs] }) = f.value_inst_data(sub_arm) else {
            continue;
        };
        let (lhs, rhs) = (f.resolve(lhs), f.resolve(rhs));
        let zero_is_const0 = iconst_of(f, zero_arm).is_some_and(|(_, k)| k == 0);
        if zero_is_const0
            && ((cx == lhs && cy == rhs && matches!(eff_cc, IntCC::Uge | IntCC::Ugt))
                || (cx == rhs && cy == lhs && matches!(eff_cc, IntCC::Ule | IntCC::Ult)))
        {
            return Some((lhs, rhs));
        }
        if (zero_is_const0 || zero_arm == lhs)
            && iconst_of(f, rhs).is_some_and(|(_, k)| k == 1)
            && ((cx == lhs && iconst_of(f, cy).is_some_and(|(_, k)| k == 0) && matches!(eff_cc, IntCC::Ne | IntCC::Ugt))
                || (cy == lhs && iconst_of(f, cx).is_some_and(|(_, k)| k == 0) && matches!(eff_cc, IntCC::Ne | IntCC::Ult)))
        {
            return Some((lhs, rhs));
        }
    }
    None
}

/// Matches unsigned saturating addition `lhs.saturating_add(rhs)` in its
/// lowered IR forms (`MAX` = all ones of the lane type):
/// * `(val, of) = overflow.uadd lhs, rhs; select of, MAX, val`
/// * `s = iadd lhs, rhs; select (s <u lhs / s <u rhs / lhs >u s / rhs >u s), MAX, s`
/// * `s = iadd lhs, rhs; select (s >=u lhs / ...), s, MAX` (the inverted test)
///
/// The sum wraps exactly when it is below either operand, so only the strict
/// compares match (`s <=u lhs` also holds for `rhs == 0`). The vector form is
/// `lhs + umin(rhs, !lhs)` (Lean Wave 31 `uadd_sat_via_umin_not`: `!lhs`
/// is the headroom `MAX - lhs`), which x86-64 fuses to `paddus*`.
fn match_uadd_sat(f: &Function, cond: Value, a: Value, b: Value) -> Option<(Value, Value)> {
    let cond = f.resolve(cond);
    let (a, b) = (f.resolve(a), f.resolve(b));
    let ty = f.value_type(a);
    if !ty.is_int() || VecShape::from_lane(ty).is_none() || f.value_type(b) != ty {
        return None;
    }
    let max = mask(ty, u128::MAX);
    let is_max = |v: Value| iconst_of(f, v).is_some_and(|(_, k)| k == max);
    // Form 1: `(val, of) = overflow.uadd lhs, rhs; select of, MAX, val`
    if let ValueDef::Result(ov, 1) = f.value_def(cond)
        && let InstData::Overflow { op: OverflowOp::Uadd, args: [lhs, rhs] } = *f.inst(ov)
        && is_max(a)
        && b == f.resolve(f.result(ov, 0))
    {
        return Some((f.resolve(lhs), f.resolve(rhs)));
    }
    // Form 2: an unsigned compare of the wrapped sum against an operand.
    let InstData::Icmp { cc, args: [cx, cy] } = *f.value_inst_data(cond)? else { return None };
    let (cx, cy) = (f.resolve(cx), f.resolve(cy));
    if f.value_type(cx) != ty {
        return None;
    }
    // `eff_cc` is the overflow test: it picks `MAX` when it holds.
    for (sum_arm, max_arm, eff_cc) in [(b, a, cc), (a, b, cc.inverse())] {
        let Some(&InstData::Binary { op: BinaryOp::Iadd, args: [lhs, rhs] }) = f.value_inst_data(sum_arm) else {
            continue;
        };
        let (lhs, rhs) = (f.resolve(lhs), f.resolve(rhs));
        if !is_max(max_arm) {
            continue;
        }
        let operand = |v: Value| v == lhs || v == rhs;
        if (cx == sum_arm && operand(cy) && eff_cc == IntCC::Ult) || (cy == sum_arm && operand(cx) && eff_cc == IntCC::Ugt) {
            return Some((lhs, rhs));
        }
    }
    None
}

/// Matches the unsigned byte distance `x.abs_diff(y)` (`x`, `y`: `i8`) in
/// the forms rustc lowers it to, and returns `(x, y)`:
/// * `trunc.i8(abs(uext x - uext y))` (core's `u8::abs_diff`), with `abs(s)`
///   a select between `s` and `ineg s` (or `uext y - uext x`) on the sign of `s`,
/// * `select (x >=u y / x >u y / y <=u x / y <u x), x - y, y - x` on `i8`.
///
/// Both are `umax(x, y) - umin(x, y)` lane-wise, which x86-64 folds into
/// `psadbw(x, y)` under a byte widening sum (Lean Wave 31 `psadbw_exact`).
fn match_absdiff_u8(f: &Function, v: Value) -> Option<(Value, Value)> {
    let v = f.resolve(v);
    if f.value_type(v) != Type::I8 {
        return None;
    }
    match_absdiff_u8_data(f, f.value_inst_data(v)?)
}

/// [`match_absdiff_u8`] of an instruction whose result is an `i8`.
fn match_absdiff_u8_data(f: &Function, d: &InstData) -> Option<(Value, Value)> {
    let sub_of = |v: Value| match *f.value_inst_data(f.resolve(v))? {
        InstData::Binary { op: BinaryOp::Isub, args: [p, q] } => Some((f.resolve(p), f.resolve(q))),
        _ => None,
    };
    match *d {
        InstData::Unary { op: UnaryOp::Trunc, arg, .. } => {
            let &InstData::Select { cond, args: [t_arm, e_arm] } = f.value_inst_data(f.resolve(arg))? else { return None };
            let (t_arm, e_arm) = (f.resolve(t_arm), f.resolve(e_arm));
            let &InstData::Icmp { cc, args: [cx, cy] } = f.value_inst_data(f.resolve(cond))? else { return None };
            let (cx, cy) = (f.resolve(cx), f.resolve(cy));
            let zero = |v: Value| iconst_of(f, v).is_some_and(|(_, k)| k == 0);
            // `s cc 0`, with `s` the difference.
            let (s, cc) = if zero(cy) {
                (cx, cc)
            } else if zero(cx) {
                (cy, cc.swap())
            } else {
                return None;
            };
            let wt = f.value_type(s);
            if !matches!(wt, Type::I16 | Type::I32 | Type::I64) {
                return None;
            }
            let (neg_arm, pos_arm) = match cc {
                IntCC::Slt | IntCC::Sle => (t_arm, e_arm),
                IntCC::Sgt | IntCC::Sge => (e_arm, t_arm),
                _ => return None,
            };
            let (ux, uy) = sub_of(s)?;
            let narrow = |w: Value| match *f.value_inst_data(w)? {
                InstData::Unary { op: UnaryOp::Uext, arg, .. } if f.value_type(arg) == Type::I8 => Some(f.resolve(arg)),
                _ => None,
            };
            let (x, y) = (narrow(ux)?, narrow(uy)?);
            let negated = match *f.value_inst_data(neg_arm)? {
                InstData::Unary { op: UnaryOp::Ineg, arg, .. } => f.resolve(arg) == s,
                InstData::Binary { op: BinaryOp::Isub, args: [p, q] } => f.resolve(p) == uy && f.resolve(q) == ux,
                _ => false,
            };
            (pos_arm == s && negated).then_some((x, y))
        }
        InstData::Select { cond, args: [t_arm, e_arm] } => {
            let &InstData::Icmp { cc, args: [cx, cy] } = f.value_inst_data(f.resolve(cond))? else { return None };
            let (cx, cy) = (f.resolve(cx), f.resolve(cy));
            let (p, q) = sub_of(t_arm)?;
            if sub_of(e_arm)? != (q, p) {
                return None;
            }
            // `p - q` is picked exactly when it does not wrap.
            let ok = (cx == p && cy == q && matches!(cc, IntCC::Uge | IntCC::Ugt))
                || (cx == q && cy == p && matches!(cc, IntCC::Ule | IntCC::Ult));
            ok.then_some((p, q))
        }
        _ => None,
    }
}

/// Matches a boolean all-zero / any-nonzero reduction update on header param `p`:
/// * `band(p, icmp eq val, 0)` -> `AllZeroAnd`
/// * `select(icmp eq val, 0, p, 0)` / `select(icmp ne val, 0, 0, p)` / `select(val, 0, p)` -> `AllZeroSelect`
/// * `bor(p, icmp ne val, 0)` -> `AnyNonZeroOr`
/// * `select(icmp ne val, 0, 1, p)` / `select(icmp eq val, 0, p, 1)` / `select(val, 1, p)` -> `AnyNonZeroSelect`
fn match_zero_red(f: &Function, p: Value, upd: Value) -> Option<(ZeroRedKind, Value)> {
    let is_zero_cmp = |v: Value| -> Option<(Value, bool)> {
        let &InstData::Icmp { cc, args: [x, y] } = f.value_inst_data(f.resolve(v))? else { return None };
        if !matches!(cc, IntCC::Eq | IntCC::Ne) {
            return None;
        }
        let (x, y) = (f.resolve(x), f.resolve(y));
        let val = if iconst_of(f, y).is_some_and(|(_, k)| k == 0) {
            x
        } else if iconst_of(f, x).is_some_and(|(_, k)| k == 0) {
            y
        } else {
            return None;
        };
        let vt = f.value_type(val);
        (vt.is_int() && VecShape::from_lane(vt).is_some()).then_some((val, cc == IntCC::Eq))
    };
    let pt = f.value_type(p);
    match *f.value_inst_data(upd)? {
        InstData::Binary { op: BinaryOp::Band, args: [x, y] } if pt == Type::I8 => {
            let (x, y) = (f.resolve(x), f.resolve(y));
            let cmp = if x == p { y } else if y == p { x } else { return None };
            let (val, is_eq) = is_zero_cmp(cmp)?;
            is_eq.then_some((ZeroRedKind::AllZeroAnd, val))
        }
        InstData::Binary { op: BinaryOp::Bor, args: [x, y] } if pt == Type::I8 => {
            let (x, y) = (f.resolve(x), f.resolve(y));
            let cmp = if x == p { y } else if y == p { x } else { return None };
            let (val, is_eq) = is_zero_cmp(cmp)?;
            (!is_eq).then_some((ZeroRedKind::AnyNonZeroOr, val))
        }
        InstData::Select { cond, args: [t_arm, f_arm] } => {
            let (cond, t_arm, f_arm) = (f.resolve(cond), f.resolve(t_arm), f.resolve(f_arm));
            if let Some((val, is_eq)) = is_zero_cmp(cond) {
                let (on_zero, on_nz) = if is_eq { (t_arm, f_arm) } else { (f_arm, t_arm) };
                if on_zero == p {
                    if iconst_of(f, on_nz).is_some_and(|(_, k)| k == 0) {
                        return Some((ZeroRedKind::AllZeroSelect, val));
                    }
                    if iconst_of(f, on_nz).is_some_and(|(_, k)| k == 1) {
                        return Some((ZeroRedKind::AnyNonZeroSelect, val));
                    }
                }
            } else if f_arm == p {
                let vt = f.value_type(cond);
                if vt.is_int() && VecShape::from_lane(vt).is_some() {
                    if iconst_of(f, t_arm).is_some_and(|(_, k)| k == 0) {
                        return Some((ZeroRedKind::AllZeroSelect, cond));
                    }
                    if iconst_of(f, t_arm).is_some_and(|(_, k)| k == 1) {
                        return Some((ZeroRedKind::AnyNonZeroSelect, cond));
                    }
                }
            }
            None
        }
        _ => None,
    }
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
enum Kind {
    /// Scalar computed for lane 0; lane `k` = lane 0 + k * stride. `hoist`:
    /// depends only on loop-invariant values (computable before the loop).
    /// `from_trunc`: derived from a narrowing `UnaryOp::Trunc` on a wider
    /// `Kind::Uni` (modular arithmetic in `rt`; rejected as a physical memory
    /// address so Wasm32 `trunc32(i64_iv)` can never wrap across 4 GiB, Lean W28 T17).
    Uni { stride: i64, hoist: bool, from_trunc: bool },
    /// Lane-wise vector value.
    Vec,
    /// Two contiguous i32 loads packed into the low half of a vector.
    PackedDwords,
    /// Lane mask (all-0s / all-1s per lane of the given bit width: 8, 16, 32, or 64).
    /// Scalar IR type is `i8` with value 0 or 1.
    Mask(u32),
}

type TupleVals = SmallVec<[Value; 4]>;

#[derive(Clone, Debug)]
enum GroupExpr {
    /// Loop-invariant scalar tuple `[v_0, ..., v_{G-1}]`, packed once in `vph`.
    Inv(TupleVals),
    /// Contiguous `G`-element load starting at `inst0`, with `MemFlags`
    /// intersected across all lanes of the group.
    Load { inst0: Inst, flags: MemFlags },
    /// Lane-wise binary op on two grouped expressions.
    Binary { op: BinaryOp, shape: VecShape, lhs: usize, rhs: usize },
    /// Lane-wise unary op (or bitcast/nonnull passthrough).
    Unary { op: UnaryOp, shape: VecShape, arg: usize },
    /// Lane-wise integer compare feeding a select.
    Icmp { cc: IntCC, shape: VecShape, lhs: usize, rhs: usize },
    /// Lane-wise float compare feeding a select.
    Fcmp { cc: FloatCC, shape: VecShape, lhs: usize, rhs: usize },
    /// Lane-wise select on a grouped compare mask.
    Select { cond: usize, a: usize, b: usize },
}

struct GroupStore {
    inst0: Inst,
    flags: MemFlags,
    val: usize,
}

struct GroupPlan {
    exprs: Vec<GroupExpr>,
    stores: Vec<GroupStore>,
}

/// A paired adjacent stride-2 load group (`base[2 * i]` and `base[2 * i + 1]`).
/// Both elements are loaded in every scalar iteration, so a contiguous `2 * VF`
/// vector load + deinterleave performs zero out-of-bounds reads.
#[derive(Clone, Debug)]
struct Stride2Pair {
    /// Canonical even-element load (`base[2 * i]`).
    even: Inst,
    /// Intersected `MemFlags` across all loads in the pair.
    flags: MemFlags,
}

/// A paired adjacent stride-2 store group (`base[2 * i]` and `base[2 * i + 1]`).
/// Both elements are written in every scalar iteration, so interleaving the
/// even and odd lane vectors into contiguous `2 * VF` stores writes the exact
/// same bytes with zero out-of-bounds writes.
#[derive(Clone, Debug)]
struct Stride2StorePair {
    /// Even-element store (`base[2 * i]`).
    even: Inst,
    /// Odd-element store (`base[2 * i + 1]`).
    odd: Inst,
    /// Later of `even` and `odd` in `body`, where the interleaved store emits.
    emit_at: Inst,
    /// Intersected `MemFlags` across both stores in the pair.
    flags: MemFlags,
}

struct Plan {
    h: Block,
    /// Outside edges entering the header.
    entries: Vec<(Inst, u32)>,
    params: Vec<ParamKind>,
    /// Index of the exit induction param, the bound, and the stay condition
    /// `p cc n` (`Ult`, `Slt` or `Ne`).
    iv: usize,
    bound: Value,
    cc: IntCC,
    kinds: FxHashMap<Value, Kind>,
    /// Loop instructions in emission order, terminators excluded.
    body: Vec<Inst>,
    in_loop: FxHashMap<Inst, ()>,
    /// Pairs of accesses `(store, other)` needing a runtime disjointness check.
    checks: Vec<(Inst, Inst)>,
    /// Target vector register width in bits (`128` for `Type::V128`, `256` for AVX2 `Type::V256`).
    vec_bits: u32,
    /// Maximum lane width in bits among vectorized values (`8`, `16`, `32`, or `64`).
    w: u32,
    /// Elements per scalar iteration (1 = unit stride; power of two > 1 = grouped contiguous stride `group * w/8`).
    group: u32,
    uf: u32,
    /// Emit the whole body for each part, with loads first.
    part_major: bool,
    /// Reversed loads (see `Analyzer::rev`).
    rev: Vec<Inst>,
    /// Paired adjacent stride-2 loads (`2 * i` and `2 * i + 1`).
    stride2_pairs: Vec<Stride2Pair>,
    /// Maps each stride-2 load instruction to `(pair_idx, is_odd)`.
    stride2_map: FxHashMap<Inst, (usize, bool)>,
    /// Paired adjacent stride-2 stores (`2 * i` and `2 * i + 1`).
    stride2_store_pairs: Vec<Stride2StorePair>,
    /// Maps each stride-2 store instruction to `(pair_idx, is_odd)`.
    stride2_store_map: FxHashMap<Inst, (usize, bool)>,
    /// Side exits the vector iterations must not take.
    guards: Vec<SideGuard>,
    /// Present iff `group > 1`.
    grouped: Option<GroupPlan>,
    /// The exit of a bottom-tested loop and its edge's arguments.
    exit: Option<(Block, SmallVec<[ExitArg; 4]>)>,
    /// Values of a bottom-tested loop read after it but not through its
    /// exit edge: [`transform`] makes them exit params first (their
    /// [`ExitArg::Next`] ends `exit`'s arguments). See [`bottom_liveouts`].
    liveouts: SmallVec<[Value; 2]>,
    /// By header param: the sum is wider than what it adds (see [`Widen`]).
    widen: Vec<Option<Widen>>,
    /// Emit 3-step `u8 -> u64` unsigned widening sums for SSE2/AVX2 `psadbw`.
    psadbw_widen: bool,
    /// Targeting x86-64 (SSE2..AVX2; no native 64-bit arithmetic right shift).
    x86_64: bool,
}

/// A reduction with input lanes narrower than its accumulator.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
enum Widen {
    Extend { src: Value, signed: bool },
    /// Conditional count of a narrow `Kind::Mask(mask_w)` into a wider accumulator.
    ExtendMask { mask: Value, mask_w: u32, invert: bool },
    /// Conditional sum `select(mask, ext(src), 0)` (or inverted) with `mask_w == src.bits() < sum.bits()`.
    ExtendMasked { mask: Value, src: Value, signed: bool, invert: bool },
    /// Sum of an affine sequence at positions selected by byte flags.
    Masked { flags: Value, base: Value, stride: i64 },
}

/// If `x` converts an `i8` boolean to a `0`/`1` count (`uext`/`sext` of `i8`,
/// or `select(cond, 1, 0)` / `select(cond, 0, 1)`), returns `(cond, invert)`.
fn mask_count_arg(f: &Function, x: Value) -> Option<(Value, bool)> {
    match *f.value_inst_data(f.resolve(x))? {
        InstData::Unary { op: UnaryOp::Uext | UnaryOp::Sext, arg, .. } if f.value_type(arg) == Type::I8 => {
            Some((f.resolve(arg), false))
        }
        InstData::Select { cond, args: [a, b] } => {
            let (a, b) = (f.resolve(a), f.resolve(b));
            if iconst_of(f, a).is_some_and(|(_, k)| k == 1) && iconst_of(f, b).is_some_and(|(_, k)| k == 0) {
                Some((f.resolve(cond), false))
            } else if iconst_of(f, a).is_some_and(|(_, k)| k == 0) && iconst_of(f, b).is_some_and(|(_, k)| k == 1) {
                Some((f.resolve(cond), true))
            } else {
                None
            }
        }
        _ => None,
    }
}

/// If `x` is `select(cond, ext(src), 0)` (or inverted) where `ext` widens `src`
/// to `sum`, returns `(cond, src, signed, invert)`.
fn widening_masked_src(f: &Function, x: Value, sum: Type) -> Option<(Value, Value, bool, bool)> {
    let &InstData::Select { cond, args: [a, b] } = f.value_inst_data(f.resolve(x))? else { return None };
    let cond = f.resolve(cond);
    for (arm, zero_arm, invert) in [(a, b, false), (b, a, true)] {
        if !iconst_of(f, f.resolve(zero_arm)).is_some_and(|(_, k)| k == 0) {
            continue;
        }
        let Some(&InstData::Unary { op: ext @ (UnaryOp::Uext | UnaryOp::Sext), arg, .. }) =
            f.value_inst_data(f.resolve(arm))
        else {
            continue;
        };
        let src = f.resolve(arg);
        let from = f.value_type(src);
        let narrower = matches!(from, Type::I8 | Type::I16 | Type::I32)
            && matches!(sum, Type::I16 | Type::I32 | Type::I64)
            && from.bits() < sum.bits();
        if narrower {
            return Some((cond, src, ext == UnaryOp::Sext, invert));
        }
    }
    None
}

/// The value a sum extends, if the reduction `r op x` is a sum that is wider
/// than what it adds.
fn widening(f: &Function, op: BinaryOp, x: Value, sum: Type) -> Option<(Value, bool)> {
    if !matches!(op, BinaryOp::Iadd | BinaryOp::Isub) {
        return None;
    }
    let &InstData::Unary { op: ext @ (UnaryOp::Uext | UnaryOp::Sext), arg, .. } = f.value_inst_data(f.resolve(x))? else { return None };
    let src = f.resolve(arg);
    let from = f.value_type(src);
    // Compares are handled as `Kind::Mask` (via `Widen::ExtendMask` or same-width `raw_mask_sub`).
    let narrower = matches!(from, Type::I8 | Type::I16 | Type::I32) && matches!(sum, Type::I16 | Type::I32 | Type::I64) && from.bits() < sum.bits();
    let mask = matches!(f.value_inst_data(src), Some(InstData::Icmp { .. } | InstData::Fcmp { .. }));
    (narrower && !mask).then_some((src, ext == UnaryOp::Sext))
}

/// An argument of the exit edge of a bottom-tested loop.
#[derive(Copy, Clone, Debug)]
enum ExitArg {
    /// A value from outside the loop.
    Inv(Value),
    /// What the header param of this index is in the next iteration.
    Next(usize),
}

impl Plan {
    /// Scalar iterations per single vector part.
    fn vf(&self) -> u32 {
        (self.vec_bits / self.w) / self.group
    }

    /// Bytes per full vector (`16` for `v128`, `32` for `v256`).
    fn vec_bytes(&self) -> u32 {
        self.vec_bits / 8
    }

    /// Vector type holding `self.vf()` lanes of scalar type `ty`.
    fn vec_ty_for(&self, ty: Type) -> Type {
        if self.vf() * ty.bits() == 256 { Type::V256 } else { Type::V128 }
    }

    /// Vector shape holding `self.vf()` lanes of scalar type `ty` (at least 128 bits).
    fn shape_for(&self, ty: Type) -> VecShape {
        let bits = (self.vf() * ty.bits()).max(128);
        VecShape::with_lane(ty, bits).expect("valid vector shape")
    }

    /// Bytes advanced per scalar iteration for memory access `i`.
    fn access_bytes_per_iter(&self, f: &Function, i: Inst) -> u32 {
        let ty = match *f.inst(i) {
            InstData::Load { ty, .. } => ty,
            InstData::Store { value, .. } => f.value_type(value),
            _ => unreachable!(),
        };
        if self.stride2_map.contains_key(&i) || self.stride2_store_map.contains_key(&i) {
            ty.bytes() * 2
        } else {
            ty.bytes() * self.group
        }
    }

    /// Canonical widened memory accesses whose addresses are evaluated in the
    /// entry guard on `ptr_32` (Wasm32) for non-wrapping footprint checks.
    /// Shared between analysis (`speculatable` verification so zero-trip loops
    /// cannot hoist trapping address ops like `udiv`) and guard emission.
    fn wasm_footprint_accesses(&self, f: &Function) -> SmallVec<[Inst; 8]> {
        let mut out: SmallVec<[Inst; 8]> = SmallVec::new();
        if let Some(gp) = &self.grouped {
            for gs in &gp.stores {
                if !out.contains(&gs.inst0) {
                    out.push(gs.inst0);
                }
            }
            for e in &gp.exprs {
                if let &GroupExpr::Load { inst0, .. } = e
                    && !out.contains(&inst0)
                {
                    out.push(inst0);
                }
            }
        } else {
            for &i in &self.body {
                match *f.inst(i) {
                    InstData::Store { .. } => {
                        if let Some(&(pidx, _)) = self.stride2_store_map.get(&i)
                            && self.stride2_store_pairs[pidx].even != i
                        {
                            continue;
                        }
                        out.push(i);
                    }
                    InstData::Load { .. } => {
                        if let Some(&(pidx, _)) = self.stride2_map.get(&i) {
                            if self.stride2_pairs[pidx].even != i {
                                continue;
                            }
                            out.push(i);
                        } else if self.kinds.contains_key(&f.first_result(i)) {
                            out.push(i);
                        }
                    }
                    _ => {}
                }
            }
        }
        out
    }
}

/// Heuristic lower-bound constant trip count of a single-entry loop with constant start
/// and bound, if known (used only to pick vector width and unroll factor; may undercount
/// wrapping countdowns, e.g. `Uge` with `p0 = 5, n = 0, s = 2` returns `3`).
fn constant_trip_count(f: &Function, entries: &[(Inst, u32)], iv: usize, step: i64, bound: Value, cc: IntCC) -> Option<u64> {
    let [(t, e)] = entries[..] else { return None };
    let start = f.list(edge(f, t, e as usize).args).get(iv).copied()?;
    let (ty, p0) = iconst_of(f, f.resolve(start))?;
    let (_, n) = iconst_of(f, f.resolve(bound))?;
    if step < 0 {
        return countdown_constant_trips(ty, p0, n, step, cc).and_then(|v| u64::try_from(v).ok());
    }
    let diff = match cc {
        IntCC::Ult => n.saturating_sub(p0),
        IntCC::Slt => {
            let (sp, sn) = (sext(ty, p0), sext(ty, n));
            if sn > sp { (sn - sp) as u128 } else { 0 }
        }
        IntCC::Ne => mask(ty, n.wrapping_sub(p0)),
        _ => return None,
    };
    let step = step as u128;
    let trips = if cc == IntCC::Ne { diff / step } else { diff.div_ceil(step) };
    u64::try_from(trips).ok()
}

/// Heuristic lower-bound constant trip count for a countdown induction (`step < 0`,
/// power-of-two `|step| <= 64`, used only for vector width and unroll sizing).
/// Matches `emit_countdown_trips` (Lean `Wave29Stride.countdown_trips_sound`).
fn countdown_constant_trips(ty: Type, p0: u128, n: u128, step: i64, cc: IntCC) -> Option<u128> {
    let s = step.unsigned_abs() as u128;
    match cc {
        IntCC::Uge => {
            if p0 < n {
                return Some(0);
            }
            let d = p0 - n;
            if s == 1 && d == mask(ty, u128::MAX) {
                return None;
            }
            Some(d / s + 1)
        }
        IntCC::Ugt => Some(if p0 > n { (p0 - n).div_ceil(s) } else { 0 }),
        IntCC::Sge => {
            let (sp, sn) = (sext(ty, p0), sext(ty, n));
            if sp < sn {
                return Some(0);
            }
            let d = (sp - sn) as u128;
            if s == 1 && d == mask(ty, u128::MAX) {
                return None;
            }
            Some(d / s + 1)
        }
        IntCC::Sgt => {
            let (sp, sn) = (sext(ty, p0), sext(ty, n));
            Some(if sp > sn { ((sp - sn) as u128).div_ceil(s) } else { 0 })
        }
        IntCC::Ne => Some(mask(ty, p0.wrapping_sub(n)) / s),
        _ => None,
    }
}

/// Recognizes an affine induction update `a = nonnull?(nonnull?(p) + step)` or
/// `nonnull?(nonnull?(p) - c)` with constant step (Lean `Wave29Stride.countdown_top_refine`).
fn ind_step(f: &Function, a: Value, p: Value, ty: Type) -> Option<i64> {
    let base = strip_nonnull(f, a);
    let &InstData::Binary { op, args: [x, y] } = f.value_inst_data(base)? else { return None };
    let (x, y) = (f.resolve(x), f.resolve(y));
    match op {
        BinaryOp::Iadd => {
            let other = if strip_nonnull(f, x) == p {
                Some(y)
            } else if strip_nonnull(f, y) == p {
                Some(x)
            } else {
                None
            };
            let (_, s) = iconst_of(f, other?)?;
            Some(sext(ty, s) as i64)
        }
        BinaryOp::Isub if strip_nonnull(f, x) == p => {
            let (_, s) = iconst_of(f, y)?;
            Some(sext(ty, mask(ty, s.wrapping_neg())) as i64)
        }
        _ => None,
    }
}

/// Whether `(cc, step)` is a supported counted-loop induction exit (forward or countdown).
/// Matches Lean `Wave29Stride.validCountdownStep` / `Wave29Stride.countdown_top_refine` / `countdown_bottom_refine`.
fn iv_step_cc_ok(cc: IntCC, step: i64) -> bool {
    if step > 0 {
        matches!(cc, IntCC::Ult | IntCC::Slt | IntCC::Ne) && (step as u64).is_power_of_two() && step <= 64
    } else if step < 0 {
        let s = step.unsigned_abs();
        matches!(cc, IntCC::Uge | IntCC::Ugt | IntCC::Sge | IntCC::Sgt | IntCC::Ne) && s.is_power_of_two() && s <= 64
    } else {
        false
    }
}

/// Emits the safe vectorizable trip count for a countdown induction (`step < 0`,
/// `|step|` a power of two `<= 64`, `cc` in `{Uge, Ugt, Sge, Sgt, Ne}`).
/// Proved in Lean `Wave29Stride.countdown_trips_sound`, `countdown_top_refine`,
/// `countdown_bottom_refine`, and `windows_k_exact`.
fn emit_countdown_trips(f: &mut Function, gi: &mut Vec<Inst>, ivt: Type, p0: Value, n: Value, step: i64, cc: IntCC) -> Value {
    let s = step.unsigned_abs();
    let lg = s.trailing_zeros() as u128;
    match cc {
        IntCC::Uge | IntCC::Sge => {
            let ok = push(f, gi, InstData::Icmp { cc, args: [p0, n] }, Type::I8);
            let d = push(f, gi, InstData::Binary { op: BinaryOp::Isub, args: [p0, n] }, ivt);
            let q = if s == 1 {
                d
            } else {
                let sh = konst(f, gi, ivt, lg);
                push(f, gi, InstData::Binary { op: BinaryOp::Ushr, args: [d, sh] }, ivt)
            };
            let one = konst(f, gi, ivt, 1);
            let raw = push(f, gi, InstData::Binary { op: BinaryOp::Iadd, args: [q, one] }, ivt);
            let z = konst(f, gi, ivt, 0);
            push(f, gi, InstData::Select { cond: ok, args: [raw, z] }, ivt)
        }
        IntCC::Ugt | IntCC::Sgt => {
            let op = if cc == IntCC::Ugt { BinaryOp::Umax } else { BinaryOp::Smax };
            let m = push(f, gi, InstData::Binary { op, args: [p0, n] }, ivt);
            let d = push(f, gi, InstData::Binary { op: BinaryOp::Isub, args: [m, n] }, ivt);
            if s == 1 {
                d
            } else {
                let sh = konst(f, gi, ivt, lg);
                let q = push(f, gi, InstData::Binary { op: BinaryOp::Ushr, args: [d, sh] }, ivt);
                let mk = konst(f, gi, ivt, s as u128 - 1);
                let rem = push(f, gi, InstData::Binary { op: BinaryOp::Band, args: [d, mk] }, ivt);
                let z = konst(f, gi, ivt, 0);
                let nz = push(f, gi, InstData::Icmp { cc: IntCC::Ne, args: [rem, z] }, Type::I8);
                let nz = if ivt == Type::I8 { nz } else { push(f, gi, InstData::Unary { op: UnaryOp::Uext, ty: ivt, arg: nz }, ivt) };
                push(f, gi, InstData::Binary { op: BinaryOp::Iadd, args: [q, nz] }, ivt)
            }
        }
        IntCC::Ne => {
            let d = push(f, gi, InstData::Binary { op: BinaryOp::Isub, args: [p0, n] }, ivt);
            if s == 1 {
                d
            } else {
                let sh = konst(f, gi, ivt, lg);
                push(f, gi, InstData::Binary { op: BinaryOp::Ushr, args: [d, sh] }, ivt)
            }
        }
        _ => unreachable!(),
    }
}

struct Analyzer<'a> {
    f: &'a Function,
    h: Block,
    in_loop: FxHashMap<Inst, ()>,
    params: &'a [ParamKind],
    kinds: FxHashMap<Value, Kind>,
    /// Maximum lane width in bits seen among vectorized values.
    max_w: Option<u32>,
    nvec: usize,
    target: Target,
    /// `i32` loads whose only in-loop uses are `uext.i64` (eligible for `PackedDwords`).
    uext_only_i32: FxHashMap<Value, ()>,
    /// Loads walking down (stride `-W/8`): vector-loaded below lane 0's
    /// address and lane-reversed.
    rev: Vec<Inst>,
    /// Stride-2 forward loads (`stride == 2 * lt.bytes()`), paired up in `analyze`.
    stride2_loads: Vec<Inst>,
    /// Scalars used as vector operands: each is a splat (or a constant) in a register.
    splats: SmallVec<[Value; 4]>,
}

impl Analyzer<'_> {
    fn record_width(&mut self, ty: Type) -> Option<()> {
        if !(ty.is_int() || ty.is_float()) || ty.bits() < 8 || ty.bits() > 64 {
            return None;
        }
        self.max_w = Some(self.max_w.map_or(ty.bits(), |w| w.max(ty.bits())));
        Some(())
    }

    fn shape(ty: Type) -> Option<VecShape> {
        VecShape::from_lane(ty)
    }

    /// Classifies `v` (memoized). `None` = cannot vectorize.
    fn cls(&mut self, v: Value, depth: u32) -> Option<Kind> {
        let f = self.f;
        let v = f.resolve(v);
        if let Some(&k) = self.kinds.get(&v) {
            return Some(k);
        }
        if depth > 64 {
            return None;
        }
        let k = match f.values[v.index()].def {
            ValueDef::Param(b, i) if b == self.h => match self.params[i as usize] {
                ParamKind::Ind { step } => Kind::Uni { stride: step, hoist: false, from_trunc: false },
                ParamKind::Same => Kind::Uni { stride: 0, hoist: true, from_trunc: false },
                ParamKind::Red { .. } | ParamKind::ZeroRed { .. } | ParamKind::OrderedFpRed { .. } => return None,
            },
            ValueDef::Param(..) => Kind::Uni { stride: 0, hoist: true, from_trunc: false },
            ValueDef::Result(i, _) if !self.in_loop.contains_key(&i) => Kind::Uni { stride: 0, hoist: true, from_trunc: false },
            ValueDef::Result(i, r) => {
                if r != 0 {
                    return None;
                }
                self.cls_inst(i, v, depth)?
            }
            ValueDef::Alias(_) => unreachable!(),
        };
        if matches!(k, Kind::Vec | Kind::PackedDwords) {
            self.nvec += 1;
        }
        self.kinds.insert(v, k);
        Some(k)
    }

    /// The vector form of operand `v` can be produced (vector value, compare
    /// mask converted to `i8` 0/1, or a scalar to splat).
    fn vec_operand(&mut self, v: Value, depth: u32) -> Option<()> {
        match self.cls(v, depth + 1)? {
            Kind::Vec | Kind::Mask(_) => Some(()),
            Kind::PackedDwords => None,
            Kind::Uni { stride, .. } => {
                let ty = self.f.value_type(v);
                self.record_width(ty)?;
                if stride != 0 && !ty.is_int() {
                    return None;
                }
                let v = self.f.resolve(v);
                if !self.splats.contains(&v) {
                    self.splats.push(v);
                }
                Some(())
            }
        }
    }

    /// Classifies a byte distance `x.abs_diff(y)` ([`match_absdiff_u8`]) by
    /// its `i8` operands alone: its vector form is `umax - umin` on bytes,
    /// and the wider intermediate values never become vectors.
    fn cls_absdiff(&mut self, x: Value, y: Value, depth: u32) -> Option<Kind> {
        let kx = self.cls(x, depth + 1)?;
        let ky = self.cls(y, depth + 1)?;
        if let (Kind::Uni { stride: 0, hoist: hx, .. }, Kind::Uni { stride: 0, hoist: hy, .. }) = (kx, ky) {
            return Some(Kind::Uni { stride: 0, hoist: hx && hy, from_trunc: false });
        }
        self.record_width(Type::I8)?;
        self.vec_operand(x, depth)?;
        self.vec_operand(y, depth)?;
        Some(Kind::Vec)
    }

    fn cls_inst(&mut self, i: Inst, v: Value, depth: u32) -> Option<Kind> {
        let f = self.f;
        let ty = f.value_type(v);
        let uni = |s: Option<i64>, h: bool, ft: bool| s.map(|stride| Kind::Uni { stride, hoist: h, from_trunc: ft });
        match *f.inst(i) {
            InstData::Iconst { .. } | InstData::Fconst { .. } => Some(Kind::Uni { stride: 0, hoist: true, from_trunc: false }),
            InstData::Binary { op, args: [a, b] } => {
                let ka = self.cls(a, depth + 1)?;
                let kb = self.cls(b, depth + 1)?;
                if let (
                    Kind::Uni { stride: sa, hoist: ha, from_trunc: fa },
                    Kind::Uni { stride: sb, hoist: hb, from_trunc: fb },
                ) = (ka, kb)
                {
                    let both0 = sa == 0 && sb == 0;
                    let ft = fa || fb;
                    let s = if both0 {
                        Some(0)
                    } else if !ty.is_int() {
                        None
                    } else {
                        let c = |x: Value| iconst_of(f, x).map(|(_, k)| sext(f.value_type(x), k) as i64);
                        let raw = match op {
                            BinaryOp::Iadd => sa.checked_add(sb),
                            BinaryOp::Isub => sa.checked_sub(sb),
                            BinaryOp::Imul => match (c(a), c(b)) {
                                (_, Some(k)) => sa.checked_mul(k),
                                (Some(k), _) => sb.checked_mul(k),
                                _ => None,
                            },
                            BinaryOp::Ishl if sb == 0 => match c(b) {
                                Some(k) if (0..32).contains(&(k % ty.bits() as i64)) => {
                                    sa.checked_mul(1i64 << (k % ty.bits() as i64))
                                }
                                _ => None,
                            },
                            _ => None,
                        };
                        // Normalize modular strides on narrow `Trunc`-derived values (Lean W28 T14–T15).
                        if ft && ty.bits() < 64 {
                            raw.map(|v| sext(ty, v as u128) as i64)
                        } else {
                            raw
                        }
                    };
                    if let Some(k) = uni(s, ha && hb, ft) {
                        return Some(k);
                    }
                }
                // Boolean combinators on same-width `Kind::Mask` stay masks without 0/1 conversion.
                if ty == Type::I8 && matches!(op, BinaryOp::Band | BinaryOp::Bor | BinaryOp::Bxor) {
                    if let (Kind::Mask(wa), Kind::Mask(wb)) = (ka, kb)
                        && wa == wb
                    {
                        self.record_width(Type::int(wa)?)?;
                        return Some(Kind::Mask(wa));
                    }
                    if op == BinaryOp::Bxor {
                        let m = match (ka, kb) {
                            (Kind::Mask(w), _) if iconst_of(f, b).is_some_and(|(_, k)| k == 1) => Some(w),
                            (_, Kind::Mask(w)) if iconst_of(f, a).is_some_and(|(_, k)| k == 1) => Some(w),
                            _ => None,
                        };
                        if let Some(w) = m {
                            self.record_width(Type::int(w)?)?;
                            return Some(Kind::Mask(w));
                        }
                    }
                }
                // Canonical `Mask(w) << k` or `Mask(w) * c` folds directly to `VBinary::Band(mask, c)`
                // across x86-64, AArch64, and Wasm32 (Lean W28 T20–T22).
                if match_mask_const_fold(f, &self.kinds, op, ty, a, b).is_some() {
                    Self::shape(ty)?;
                    self.record_width(ty)?;
                    return Some(Kind::Vec);
                }
                // Lane-wise vector op.
                let shape = Self::shape(ty)?;
                // A rotation by a constant is two constant shifts and an or
                // (see `emit_vec_inst`); the amount is never a vector operand.
                if matches!(op, BinaryOp::Rotl | BinaryOp::Rotr) {
                    if !ty.is_int() || iconst_of(f, f.resolve(b)).is_none() {
                        return None;
                    }
                    self.record_width(ty)?;
                    self.vec_operand(a, depth)?;
                    return Some(Kind::Vec);
                }
                if !(self.target.widen_loads && op == BinaryOp::Imul && ty == Type::I64 && unsigned_dword(f, a) && unsigned_dword(f, b))
                    && !(op == BinaryOp::Imul && ty == Type::I64 && x86_mul64_ok(f, self.target, a, b))
                {
                    vbinary_ok(op, shape, self.target)?;
                }
                // On x86-64, avoid emitting slow scalarized shift loops:
                // - constant shifts are native on i16/i32/i64 (and i8 ishl/ushr);
                // - uniform runtime shifts are native via psll*/psrl*/psra* on i16/i32 and i64 ishl/ushr;
                // - per-lane variable shifts are native ONLY on AVX2 i32 (ishl/ushr/sshr) and i64 (ishl/ushr).
                // On AArch64 NEON, all integer variable shifts lower natively to ushl/sshl.
                if self.target.x86_64
                    && matches!(op, BinaryOp::Ishl | BinaryOp::Ushr | BinaryOp::Sshr)
                    && iconst_of(f, b).is_none()
                {
                    let uniform = matches!(kb, Kind::Uni { stride: 0, .. });
                    let ok = if self.target.avx2 {
                        matches!(
                            (ty, op),
                            (Type::I32, BinaryOp::Ishl | BinaryOp::Ushr | BinaryOp::Sshr)
                                | (Type::I64, BinaryOp::Ishl | BinaryOp::Ushr)
                        ) || (uniform && ty == Type::I16)
                    } else {
                        uniform
                            && matches!(
                                (ty, op),
                                (Type::I16 | Type::I32, BinaryOp::Ishl | BinaryOp::Ushr | BinaryOp::Sshr)
                                    | (Type::I64, BinaryOp::Ishl | BinaryOp::Ushr)
                            )
                    };
                    if !ok {
                        return None;
                    }
                }
                self.record_width(ty)?;
                self.vec_operand(a, depth)?;
                self.vec_operand(b, depth)?;
                Some(Kind::Vec)
            }
            InstData::Unary { op: UnaryOp::Trunc, .. } if let Some((x, y)) = match_absdiff_u8(f, v) => self.cls_absdiff(x, y, depth),
            InstData::Unary { op, ty: rt, arg } => {
                let ka = self.cls(arg, depth + 1)?;
                if op == UnaryOp::Uext && rt == Type::I64 && self.target.widen_loads && self.max_w == Some(64)
                    && matches!(ka, Kind::PackedDwords | Kind::Mask(_))
                {
                    return Some(Kind::Vec);
                }
                let from = f.value_type(arg);
                if let Kind::Uni { stride, hoist, from_trunc } = ka {
                    let s = match op {
                        // Narrowing `Trunc` on a strided integer IV is a modular ring homomorphism
                        // (`trunc_w(x + k*s) = trunc_w(x) + k*sext_w(s) mod 2^w`, Lean W28 T14–T15),
                        // keeping `max_w` at the true narrow lane width instead of 64 bits.
                        UnaryOp::Trunc if from.is_int() && rt.is_int() && rt.bits() < from.bits() && from.bits() <= 64 => {
                            Some(sext(rt, stride as u128) as i64)
                        }
                        _ if stride == 0 => Some(0),
                        UnaryOp::Ineg | UnaryOp::Bnot => stride.checked_neg(),
                        UnaryOp::NonNull => Some(stride),
                        _ => None,
                    };
                    let ft = from_trunc || op == UnaryOp::Trunc;
                    if let Some(k) = uni(s, hoist, ft) {
                        return Some(k);
                    }
                }
                match op {
                    UnaryOp::NonNull => {}
                    UnaryOp::Bitcast if from.bits() == rt.bits() && (from.is_int() || from.is_float()) && (rt.is_int() || rt.is_float()) && rt.bits() <= 64 => {}
                    UnaryOp::Uext | UnaryOp::Sext if from.is_int() && rt.is_int() && from.bits() < rt.bits() && rt.bits() <= 64 => {
                        self.record_width(from)?;
                    }
                    UnaryOp::Trunc if from.is_int() && rt.is_int() && rt.bits() < from.bits() && from.bits() <= 64 => {
                        self.record_width(from)?;
                    }
                    UnaryOp::SToF | UnaryOp::UToF if from.is_int() && rt.is_float() && from.bits() <= rt.bits() && rt.bits() <= 64 => {
                        self.record_width(from)?;
                    }
                    UnaryOp::FToSSat | UnaryOp::FToUSat if from.is_float() && rt.is_int() && rt.bits() <= from.bits() && from.bits() <= 64 => {
                        self.record_width(from)?;
                    }
                    // A byte shuffle within each lane (not a `VUnary`: see `emit_vec_inst`).
                    UnaryOp::Bswap if from == rt && matches!(rt, Type::I16 | Type::I32 | Type::I64) => {}
                    _ => {
                        vunary_shape(op, from, rt)?;
                    }
                }
                self.record_width(rt)?;
                self.vec_operand(arg, depth)?;
                Some(Kind::Vec)
            }
            InstData::Icmp { args: [a, b], .. } | InstData::Fcmp { args: [a, b], .. } => {
                let ka = self.cls(a, depth + 1)?;
                let kb = self.cls(b, depth + 1)?;
                if let (Kind::Uni { stride: 0, hoist: ha, .. }, Kind::Uni { stride: 0, hoist: hb, .. }) = (ka, kb) {
                    return Some(Kind::Uni { stride: 0, hoist: ha && hb, from_trunc: false });
                }
                let ot = f.value_type(a);
                Self::shape(ot)?;
                self.record_width(ot)?;
                self.vec_operand(a, depth)?;
                self.vec_operand(b, depth)?;
                Some(Kind::Mask(ot.bits()))
            }
            InstData::Select { cond, args: [a, b] } => {
                if let Some((lhs, rhs)) = match_usub_sat(f, cond, a, b) {
                    let kl = self.cls(lhs, depth + 1)?;
                    let kr = self.cls(rhs, depth + 1)?;
                    if let (Kind::Uni { stride: 0, hoist: hl, .. }, Kind::Uni { stride: 0, hoist: hr, .. }) = (kl, kr) {
                        return Some(Kind::Uni { stride: 0, hoist: hl && hr, from_trunc: false });
                    }
                    let shape = Self::shape(ty)?;
                    vbinary_ok(BinaryOp::Umax, shape, self.target)?;
                    self.record_width(ty)?;
                    self.vec_operand(lhs, depth)?;
                    self.vec_operand(rhs, depth)?;
                    return Some(Kind::Vec);
                }
                if let Some((lhs, rhs)) = match_uadd_sat(f, cond, a, b) {
                    let kl = self.cls(lhs, depth + 1)?;
                    let kr = self.cls(rhs, depth + 1)?;
                    if let (Kind::Uni { stride: 0, hoist: hl, .. }, Kind::Uni { stride: 0, hoist: hr, .. }) = (kl, kr) {
                        return Some(Kind::Uni { stride: 0, hoist: hl && hr, from_trunc: false });
                    }
                    let shape = Self::shape(ty)?;
                    vbinary_ok(BinaryOp::Umin, shape, self.target)?;
                    self.record_width(ty)?;
                    self.vec_operand(lhs, depth)?;
                    self.vec_operand(rhs, depth)?;
                    return Some(Kind::Vec);
                }
                if let Some((x, y)) = match_absdiff_u8(f, v) {
                    return self.cls_absdiff(x, y, depth);
                }
                let kc = self.cls(cond, depth + 1)?;
                let ka = self.cls(a, depth + 1)?;
                let kb = self.cls(b, depth + 1)?;
                match (kc, ka, kb) {
                    (
                        Kind::Uni { stride: 0, hoist: h0, .. },
                        Kind::Uni { stride: 0, hoist: h1, .. },
                        Kind::Uni { stride: 0, hoist: h2, .. },
                    ) => {
                        Some(Kind::Uni { stride: 0, hoist: h0 && h1 && h2, from_trunc: false })
                    }
                    (Kind::Mask(w), ..) => {
                        // Boolean `&&` / `||` / `!` selects on same-width masks stay `Kind::Mask(w)`.
                        if ty == Type::I8 {
                            let ca = iconst_of(f, a).map(|(_, k)| k);
                            let cb = iconst_of(f, b).map(|(_, k)| k);
                            let keep_mask = (ka == Kind::Mask(w) && matches!(cb, Some(0 | 1)))
                                || (kb == Kind::Mask(w) && matches!(ca, Some(0 | 1)))
                                || matches!((ca, cb), (Some(1), Some(0)) | (Some(0), Some(1)));
                            if keep_mask {
                                self.record_width(Type::int(w)?)?;
                                return Some(Kind::Mask(w));
                            }
                        }
                        Self::shape(ty)?;
                        self.record_width(ty)?;
                        self.vec_operand(a, depth)?;
                        self.vec_operand(b, depth)?;
                        Some(Kind::Vec)
                    }
                    (Kind::Vec, ..) if f.value_type(cond).is_int() && Self::shape(f.value_type(cond)).is_some() => {
                        Self::shape(ty)?;
                        self.record_width(ty)?;
                        self.record_width(f.value_type(cond))?;
                        self.vec_operand(a, depth)?;
                        self.vec_operand(b, depth)?;
                        Some(Kind::Vec)
                    }
                    _ => None,
                }
            }
            InstData::Load { ty: lt, flags, addr, offset } => {
                if flags.contains(MemFlags::VOLATILE) {
                    return None;
                }
                Self::shape(lt)?;
                let addr = self.cls(addr, depth + 1)?;
                if self.target.widen_loads
                    && self.max_w == Some(64)
                    && lt == Type::I32
                    && self.uext_only_i32.contains_key(&v)
                {
                    return (matches!(addr, Kind::Uni { stride: 4, from_trunc: false, .. })
                        && offset.checked_add(8).is_some())
                        .then_some(Kind::PackedDwords);
                }
                match addr {
                    Kind::Uni { stride, from_trunc: false, .. } if stride == lt.bytes() as i64 => {}
                    Kind::Uni { stride, from_trunc: false, .. } if stride == -(lt.bytes() as i64) && lt.bits() >= 32 => {
                        self.rev.push(i)
                    }
                    Kind::Uni { stride, from_trunc: false, .. } if stride == 2 * lt.bytes() as i64 => {
                        self.stride2_loads.push(i)
                    }
                    _ => return None,
                }
                self.record_width(lt)?;
                Some(Kind::Vec)
            }
            _ => None,
        }
    }
}

fn unsigned_dword(f: &Function, v: Value) -> bool {
    iconst_of(f, v).is_some_and(|(_, value)| value <= u128::from(u32::MAX))
        || matches!(f.value_inst_data(f.resolve(v)), Some(InstData::Unary { op: UnaryOp::Uext, arg, .. }) if f.value_type(*arg) == Type::I32)
}

fn vector_intcc(f: &Function, cc: IntCC, args: [Value; 2]) -> IntCC {
    // Both dwords have a clear sign bit after widening to i64.
    if f.ptr_32 && f.value_type(args[0]) == Type::I64 && args.iter().all(|&v| unsigned_dword(f, v)) {
        match cc {
            IntCC::Ult => IntCC::Slt,
            IntCC::Ule => IntCC::Sle,
            IntCC::Ugt => IntCC::Sgt,
            IntCC::Uge => IntCC::Sge,
            _ => cc,
        }
    } else {
        cc
    }
}

/// Matches `(mask_val << k)` or `(mask_val * c)` / `(c * mask_val)` where
/// `mask_val` is a canonical `Kind::Mask(mw)` with `mw == ty.bits()` (scalar
/// IR type `I8`) and the other operand is an integer constant. Returns
/// `(resolved_mask, band_const)` such that `VBinary::Band(raw_mask, splat(band_const))`
/// equals the scalar op across x86-64, AArch64, and Wasm32 (Lean W28 T20–T22).
fn match_mask_const_fold(
    f: &Function,
    kinds: &FxHashMap<Value, Kind>,
    op: BinaryOp,
    ty: Type,
    a: Value,
    b: Value,
) -> Option<(Value, u128)> {
    if ty != Type::I8 {
        return None;
    }
    let (ra, rb) = (f.resolve(a), f.resolve(b));
    match op {
        BinaryOp::Ishl => {
            if let (Some(&Kind::Mask(mw)), Some((_, k))) = (kinds.get(&ra), iconst_of(f, rb))
                && mw == ty.bits()
            {
                let sh = (k as u32) % ty.bits();
                return Some((ra, 1u128 << sh));
            }
            None
        }
        BinaryOp::Imul => {
            if let (Some(&Kind::Mask(mw)), Some((_, c))) = (kinds.get(&ra), iconst_of(f, rb))
                && mw == ty.bits()
            {
                return Some((ra, mask(ty, c)));
            }
            if let (Some((_, c)), Some(&Kind::Mask(mw))) = (iconst_of(f, ra), kinds.get(&rb))
                && mw == ty.bits()
            {
                return Some((rb, mask(ty, c)));
            }
            None
        }
        _ => None,
    }
}

/// How `forge-x86_64`'s `lower_mul64` multiplies 64-bit lanes by `c` (the
/// constant splat operand, if any). x86 has no 64-bit lane multiply below
/// AVX-512DQ; `pmuludq` multiplies the low 32 bits of each lane into 64.
/// Keep in step with `forge_x86_64`'s copy; Lean: `wave29_collect_mul64.lean`
/// (`Wave29Mul64.plan`, `Wave29Mul64.plan_valid`, `Wave29Mul64.lower_correct`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mul64 {
    /// `c = 2^k`: one shift.
    Shl(u8),
    /// `c = 2^k + 1`, `1 <= k <= 63`: a shift and an add.
    ShlAdd(u8),
    /// `c = 2^k - 1`, `2 <= k <= 63`: a shift and a subtract.
    ShlSub(u8),
    /// `c = 2^64 - 1`: `0 - x`.
    Neg,
    /// `c < 2^32`: two `pmuludq`, two shifts, an add.
    Lo32,
    /// Three `pmuludq`, three shifts, two adds.
    General,
}

pub(crate) fn mul64_plan(c: Option<u64>) -> Mul64 {
    let Some(c) = c else { return Mul64::General };
    if c.is_power_of_two() {
        Mul64::Shl(c.trailing_zeros() as u8)
    } else if c > 2 && (c - 1).is_power_of_two() {
        Mul64::ShlAdd((c - 1).trailing_zeros() as u8)
    } else if c == u64::MAX {
        Mul64::Neg
    } else if c > 2 && (c + 1).is_power_of_two() {
        Mul64::ShlSub((c + 1).trailing_zeros() as u8)
    } else if c <= u64::from(u32::MAX) {
        Mul64::Lo32
    } else {
        Mul64::General
    }
}

/// Whether to vectorize the 64-bit lane product `a * b` on x86-64, which
/// lowers it with `pmuludq` ([`Mul64`]): any product with AVX2 (four lanes
/// for at most eight instructions), and with 128-bit vectors only a
/// constant that takes a shift and an add or a subtract.
fn x86_mul64_ok(f: &Function, target: Target, a: Value, b: Value) -> bool {
    if !target.x86_64 || f.ptr_32 || sub_dword_product(f, a, b) {
        return false;
    }
    let c = iconst_of(f, f.resolve(b)).or_else(|| iconst_of(f, f.resolve(a))).map(|(_, c)| c as u64);
    target.avx2 || matches!(mul64_plan(c), Mul64::Shl(_) | Mul64::ShlAdd(_) | Mul64::ShlSub(_) | Mul64::Neg)
}

/// A product of two zero extensions or small constants, one of them a
/// byte or a halfword: such products keep their earlier route, widened
/// loads or `slice_reduce`, which reads the narrow elements whole.
fn sub_dword_product(f: &Function, a: Value, b: Value) -> bool {
    let narrow = |v: Value| {
        iconst_of(f, v).is_some_and(|(_, value)| value <= u128::from(u32::MAX))
            || matches!(f.value_inst_data(f.resolve(v)), Some(InstData::Unary { op: UnaryOp::Uext, arg, .. }) if f.value_type(*arg).bits() <= 32)
    };
    narrow(a) && narrow(b) && !(unsigned_dword(f, a) && unsigned_dword(f, b))
}

/// Whether the vector plan multiplies 64-bit lanes by anything but a
/// constant that a shift and an add or a subtract replace, or two unsigned
/// dwords (`pmuludq` alone).
fn costly_mul64(f: &Function, kinds: &FxHashMap<Value, Kind>) -> bool {
    kinds.iter().any(|(&v, k)| {
        *k == Kind::Vec
            && f.value_type(v) == Type::I64
            && matches!(f.value_inst_data(v), Some(&InstData::Binary { op: BinaryOp::Imul, args: [a, b] })
                if !(unsigned_dword(f, a) && unsigned_dword(f, b))
                    && !matches!(
                        mul64_plan(iconst_of(f, f.resolve(b)).or_else(|| iconst_of(f, f.resolve(a))).map(|(_, c)| c as u64)),
                        Mul64::Shl(_) | Mul64::ShlAdd(_) | Mul64::ShlSub(_) | Mul64::Neg
                    ))
    })
}

fn vbinary_ok(op: BinaryOp, shape: VecShape, _target: Target) -> Option<()> {
    use BinaryOp::*;
    let ok = if shape.is_float() {
        matches!(op, Fadd | Fsub | Fmul | Fdiv | Fmin | Fmax | Fcopysign)
    } else {
        match op {
            // No 64-bit lane multiply on NEON.
            Imul => shape != VecShape::I64x2,
            // 64-bit lanes: x86-64 `pcmpgtq` (sign-flipped for the unsigned
            // ops) and a blend (Lean Wave 31 `smax_via_sgt`, `umax_via_flip`),
            // AArch64 NEON cmgt/cmhi + bsl. wasm32 is gated by `wasm_simd_ok`.
            Smin | Smax | Umin | Umax => true,
            Iadd | Isub | Band | Bor | Bxor | Ishl | Ushr | Sshr => true,
            _ => false,
        }
    };
    ok.then_some(())
}

/// Whether `forge-wasm` lowers this SIMD op to SIMD128. The vectorizers
/// emit only these on wasm32 (`ptr_32`): the backend rejects the rest
/// (lane shifts, `i8x16` multiply, `i64x2` min/max and unsigned compares,
/// `copysign`, `round`, 64-bit int/float conversions, unordered compares,
/// and horizontal reductions other than 128-bit sums and unsigned min/max).
/// Non-SIMD-op data is `true`.
pub fn wasm_simd_ok(d: &InstData) -> bool {
    use VecShape::*;
    match *d {
        InstData::VBinary { op, shape, .. } => {
            use BinaryOp::*;
            match op {
                Band | Bor | Bxor => true,
                Swizzle => shape == I8x16,
                Iadd | Isub => !shape.is_float(),
                Imul => matches!(shape, I16x8 | I32x4 | I64x2),
                Smin | Smax | Umin | Umax => matches!(shape, I8x16 | I16x8 | I32x4),
                Sqrdmulh => shape == I16x8,
                Fadd | Fsub | Fmul | Fdiv | Fmin | Fmax => shape.is_float(),
                _ => false,
            }
        }
        InstData::VUnary { op, shape, .. } => {
            use UnaryOp::*;
            match op {
                Bnot => true,
                Ineg => !shape.is_float(),
                Popcnt => shape == I8x16,
                Fabs | Fneg | Sqrt | Ceil | Floor | FTrunc | Nearest => shape.is_float(),
                SToF | UToF => shape == F32x4,
                FToSSat | FToUSat => shape == I32x4,
                _ => false,
            }
        }
        InstData::VIcmp { cc, shape, .. } => {
            !shape.is_float() && (shape != I64x2 || matches!(cc, IntCC::Eq | IntCC::Ne | IntCC::Slt | IntCC::Sgt | IntCC::Sle | IntCC::Sge))
        }
        InstData::VFcmp { cc, shape, .. } => {
            shape.is_float() && matches!(cc, FloatCC::Eq | FloatCC::Ne | FloatCC::Lt | FloatCC::Gt | FloatCC::Le | FloatCC::Ge)
        }
        InstData::VReduce { op, shape, .. } => shape.bits() == 128
            && match op {
                BinaryOp::Iadd | BinaryOp::Umin | BinaryOp::Umax => !shape.is_float(),
                BinaryOp::Fadd => shape.is_float(),
                _ => false,
            },
        _ => true,
    }
}

/// The vector op `emit_vec_inst` makes of the scalar body instruction `d`
/// (operands left invalid): for [`wasm_simd_ok`].
fn vector_form(f: &Function, d: &InstData, ty: Type) -> Option<InstData> {
    let z = Value::INVALID;
    let shape_of = |t: Type| VecShape::from_lane(t);
    Some(match *d {
        // A rotation is `bor(ishl, ushr)`: lane shifts, which wasm32 refuses.
        InstData::Binary { op: BinaryOp::Rotl | BinaryOp::Rotr, .. } => InstData::VBinary { op: BinaryOp::Ishl, shape: shape_of(ty)?, args: [z, z] },
        InstData::Binary { op, .. } => InstData::VBinary { op, shape: shape_of(ty)?, args: [z, z] },
        // A byte distance is `umax - umin` on bytes (see `match_absdiff_u8`).
        InstData::Unary { op: UnaryOp::Trunc, .. } | InstData::Select { .. } if ty == Type::I8 && match_absdiff_u8_data(f, d).is_some() => {
            InstData::VBinary { op: BinaryOp::Umax, shape: VecShape::I8x16, args: [z, z] }
        }
        InstData::Unary { op: UnaryOp::NonNull | UnaryOp::Bitcast | UnaryOp::Uext | UnaryOp::Sext | UnaryOp::Trunc, .. } => return None,
        // A byte shuffle (`Shuffle`), which every backend lowers.
        InstData::Unary { op: UnaryOp::Bswap, .. } => return None,
        InstData::Unary { op: op @ (UnaryOp::FToSSat | UnaryOp::FToUSat), arg, .. } => {
            let from_int = Type::int(f.value_type(arg).bits())?;
            InstData::VUnary { op, shape: shape_of(from_int)?, arg: z }
        }
        InstData::Unary { op, ty: rt, .. } => InstData::VUnary { op, shape: shape_of(rt)?, arg: z },
        InstData::Icmp { cc, args } => InstData::VIcmp { cc: vector_intcc(f, cc, args), shape: shape_of(f.value_type(args[0]))?, args: [z, z] },
        InstData::Fcmp { cc, args: [a, _] } => InstData::VFcmp { cc, shape: shape_of(f.value_type(a))?, args: [z, z] },
        InstData::Select { cond, args: [a, b] } if match_usub_sat(f, cond, a, b).is_some() => {
            InstData::VBinary { op: BinaryOp::Umax, shape: shape_of(ty)?, args: [z, z] }
        }
        InstData::Select { cond, args: [a, b] } if match_uadd_sat(f, cond, a, b).is_some() => {
            InstData::VBinary { op: BinaryOp::Umin, shape: shape_of(ty)?, args: [z, z] }
        }
        _ => return None,
    })
}

/// On wasm32, every vector op the plan would emit lowers to SIMD128.
fn wasm_plan_ok(f: &Function, plan: &Plan) -> bool {
    if let Some(gp) = &plan.grouped {
        let z = Value::INVALID;
        return gp.exprs.iter().all(|e| match *e {
            GroupExpr::Inv(_) | GroupExpr::Load { .. } | GroupExpr::Select { .. } => true,
            GroupExpr::Binary { op, shape, .. } => wasm_simd_ok(&InstData::VBinary { op, shape, args: [z, z] }),
            GroupExpr::Unary { op: UnaryOp::NonNull | UnaryOp::Bitcast, .. } => true,
            GroupExpr::Unary { op, shape, .. } => wasm_simd_ok(&InstData::VUnary { op, shape, arg: z }),
            GroupExpr::Icmp { cc, shape, .. } => wasm_simd_ok(&InstData::VIcmp { cc, shape, args: [z, z] }),
            GroupExpr::Fcmp { cc, shape, .. } => wasm_simd_ok(&InstData::VFcmp { cc, shape, args: [z, z] }),
        });
    }
    let body_ok = plan.kinds.iter().all(|(&v, k)| {
        if !matches!(k, Kind::Vec | Kind::Mask(_)) {
            return true;
        }
        let ValueDef::Result(i, _) = f.value_def(v) else { return true };
        if let InstData::Binary { op, args: [a, b] } = *f.inst(i)
            && match_mask_const_fold(f, &plan.kinds, op, f.value_type(v), a, b).is_some()
        {
            return true;
        }
        if let InstData::Unary { op: UnaryOp::Uext | UnaryOp::Sext, arg, .. } = *f.inst(i)
            && matches!(plan.kinds.get(&f.resolve(arg)), Some(Kind::Mask(_) | Kind::PackedDwords))
        {
            return true;
        }
        if let InstData::Select { cond, args: [a, b] } = *f.inst(i)
            && match_usub_sat(f, cond, a, b).is_none()
            && match_uadd_sat(f, cond, a, b).is_none()
            && plan.kinds.get(&f.resolve(cond)) == Some(&Kind::Vec)
        {
            let Some(shape) = VecShape::from_lane(f.value_type(cond)) else { return false };
            if !wasm_simd_ok(&InstData::VIcmp { cc: IntCC::Ne, shape, args: [Value::INVALID; 2] }) {
                return false;
            }
        }
        vector_form(f, f.inst(i), f.value_type(v)).is_none_or(|d| wasm_simd_ok(&d))
    });
    body_ok
        && plan.params.iter().all(|pk| match *pk {
            ParamKind::Red { op, upd, .. } => {
                let Some(shape) = VecShape::from_lane(f.value_type(upd)) else { return false };
                let comb = if op == BinaryOp::Isub { BinaryOp::Iadd } else { op };
                let z = Value::INVALID;
                wasm_simd_ok(&InstData::VBinary { op, shape, args: [z, z] })
                    && wasm_simd_ok(&InstData::VBinary { op: comb, shape, args: [z, z] })
                    && wasm_simd_ok(&InstData::VReduce { op: comb, shape, arg: z })
            }
            ParamKind::ZeroRed { val, .. } => {
                let Some(shape) = VecShape::from_lane(f.value_type(val)) else { return false };
                let z = Value::INVALID;
                wasm_simd_ok(&InstData::VBinary { op: BinaryOp::Bor, shape, args: [z, z] })
                    && wasm_simd_ok(&InstData::VReduce { op: BinaryOp::Umax, shape, arg: z })
            }
            ParamKind::OrderedFpRed { .. } => true,
            _ => true,
        })
}

/// Whether every 256-bit vector op in a candidate plan lowers natively on AVX2
/// without splitting into scalarized lane-by-lane loops.
fn avx2_v256_ok(
    f: &Function,
    kinds: &FxHashMap<Value, Kind>,
    params: &[ParamKind],
    widen: &[Option<Widen>],
    max_w: u32,
) -> bool {
    // Keep PackedDwords (u32 -> u64) and Masked byte-sum reductions at v128
    // (Masked assumes 16 lanes so the lane-index sum 0..15 = 120 fits in u8).
    if kinds.values().any(|&k| k == Kind::PackedDwords) {
        return false;
    }
    if widen.iter().any(|w| matches!(w, Some(Widen::Masked { .. }))) {
        return false;
    }
    let body_ok = kinds.iter().all(|(&v, k)| {
        if !matches!(k, Kind::Vec | Kind::Mask(_)) {
            return true;
        }
        let ValueDef::Result(i, _) = f.value_def(v) else { return true };
        let ty = f.value_type(v);
        match *f.inst(i) {
            InstData::Binary { op, args: [a, b] } => {
                if match_mask_const_fold(f, kinds, op, ty, a, b).is_some() {
                    return true;
                }
                // Only ops executing at 256-bit (`ty.bits() == max_w`) need 256-bit AVX2 support;
                // narrower lanes execute in v128 where baseline x86-64/AVX2 handles them.
                if ty.bits() < max_w {
                    return true;
                }
                if ty.is_float() {
                    matches!(op, BinaryOp::Fadd | BinaryOp::Fsub | BinaryOp::Fmul | BinaryOp::Fdiv | BinaryOp::Fmin | BinaryOp::Fmax | BinaryOp::Fcopysign)
                } else {
                    match op {
                        BinaryOp::Iadd | BinaryOp::Isub | BinaryOp::Band | BinaryOp::Bor | BinaryOp::Bxor => true,
                        // `forge-x86_64` multiplies 64-bit lanes with `vpmuludq` (`lower_mul64`);
                        // products of bytes or halfwords keep their earlier route (`x86_mul64_ok`).
                        BinaryOp::Imul => ty.bits() <= 32 || (ty == Type::I64 && !sub_dword_product(f, a, b)),
                        // 64-bit lanes: `vpcmpgtq` and `vpblendvb` (`minmax64`).
                        BinaryOp::Smin | BinaryOp::Smax | BinaryOp::Umin | BinaryOp::Umax => true,
                        // `vpsll*` / `vpsrl*` by constants and `vpor`.
                        BinaryOp::Rotl | BinaryOp::Rotr => iconst_of(f, b).is_some(),
                        BinaryOp::Ishl | BinaryOp::Ushr | BinaryOp::Sshr => {
                            if iconst_of(f, b).is_some() {
                                match ty {
                                    Type::I8 => matches!(op, BinaryOp::Ishl | BinaryOp::Ushr),
                                    Type::I16 | Type::I32 => true,
                                    Type::I64 => op != BinaryOp::Sshr,
                                    _ => false,
                                }
                            } else {
                                matches!(
                                    (ty, op),
                                    (Type::I32, BinaryOp::Ishl | BinaryOp::Ushr | BinaryOp::Sshr)
                                        | (Type::I64, BinaryOp::Ishl | BinaryOp::Ushr)
                                )
                            }
                        }
                        _ => false,
                    }
                }
            }
            InstData::Unary { op, ty: rt, arg } => {
                let from = f.value_type(arg);
                match op {
                    UnaryOp::NonNull | UnaryOp::Bitcast | UnaryOp::Uext | UnaryOp::Sext | UnaryOp::Trunc => true,
                    UnaryOp::Bnot | UnaryOp::Ineg => true,
                    UnaryOp::Fneg | UnaryOp::Fabs | UnaryOp::Sqrt | UnaryOp::Floor | UnaryOp::Ceil | UnaryOp::FTrunc | UnaryOp::Nearest => true,
                    UnaryOp::SToF | UnaryOp::UToF => rt == Type::F32,
                    UnaryOp::FToSSat | UnaryOp::FToUSat | UnaryOp::Round => from.bits() < max_w && rt.bits() < max_w,
                    // `vpshufb` nibble lookups (`i8x32`).
                    UnaryOp::Popcnt => rt == Type::I8,
                    // `vpshufb` within each 128-bit half.
                    UnaryOp::Bswap => true,
                    _ => false,
                }
            }
            InstData::Select { cond, args: [a, b] } if match_usub_sat(f, cond, a, b).is_some() => {
                ty.bits() < max_w || ty.bits() <= 32
            }
            // `a + umin(b, !a)`: `vpminu*` exists for every width (`minmax64` for 64-bit lanes).
            InstData::Select { cond, args: [a, b] } if match_uadd_sat(f, cond, a, b).is_some() => true,
            InstData::Icmp { .. } | InstData::Fcmp { .. } | InstData::Select { .. } | InstData::Load { .. } => true,
            _ => true,
        }
    });
    if !body_ok {
        return false;
    }
    params.iter().all(|pk| match *pk {
        ParamKind::Red { op, upd, .. } => {
            let t = f.value_type(upd);
            match op {
                BinaryOp::Iadd | BinaryOp::Isub => true,
                BinaryOp::Smin | BinaryOp::Smax | BinaryOp::Umin | BinaryOp::Umax => true,
                BinaryOp::Band | BinaryOp::Bor | BinaryOp::Bxor => true,
                BinaryOp::Imul => t.bits() <= 32,
                BinaryOp::Fmin | BinaryOp::Fmax => matches!(t, Type::F32 | Type::F64),
                _ => false,
            }
        }
        ParamKind::ZeroRed { val, .. } => f.value_type(val).bits() <= 32,
        ParamKind::OrderedFpRed { .. } => true,
        _ => true,
    })
}

/// Whether a grouped plan's ops all lower natively on AVX2 `v256`.
fn avx2_v256_grouped_ok(exprs: &[GroupExpr], w: u32) -> bool {
    exprs.iter().all(|e| match *e {
        GroupExpr::Inv(_) | GroupExpr::Load { .. } | GroupExpr::Select { .. } | GroupExpr::Icmp { .. } | GroupExpr::Fcmp { .. } => true,
        GroupExpr::Binary { op, shape, .. } => {
            if shape.is_float() {
                matches!(op, BinaryOp::Fadd | BinaryOp::Fsub | BinaryOp::Fmul | BinaryOp::Fdiv | BinaryOp::Fmin | BinaryOp::Fmax | BinaryOp::Fcopysign)
            } else {
                match op {
                    BinaryOp::Iadd | BinaryOp::Isub | BinaryOp::Band | BinaryOp::Bor | BinaryOp::Bxor => true,
                    BinaryOp::Imul => w <= 32,
                    BinaryOp::Smin | BinaryOp::Smax | BinaryOp::Umin | BinaryOp::Umax => true,
                    _ => false,
                }
            }
        }
        GroupExpr::Unary { op, .. } => match op {
            UnaryOp::NonNull | UnaryOp::Bitcast | UnaryOp::Bnot | UnaryOp::Ineg => true,
            UnaryOp::Fneg | UnaryOp::Fabs | UnaryOp::Sqrt | UnaryOp::Floor | UnaryOp::Ceil | UnaryOp::FTrunc | UnaryOp::Nearest => true,
            UnaryOp::SToF | UnaryOp::UToF => w == 32,
            _ => false,
        },
    })
}

/// Result shape of a lane-wise unary op from `from` to `to` lanes.
pub(crate) fn vunary_shape(op: UnaryOp, from: Type, to: Type) -> Option<VecShape> {
    use UnaryOp::*;
    let shape = VecShape::from_lane(to)?;
    let ok = match op {
        Ineg | Bnot => from == to && to.is_int(),
        Popcnt => from == to && to == Type::I8,
        Fneg | Fabs | Sqrt | Floor | Ceil | FTrunc | Nearest | Round => from == to && to.is_float(),
        SToF | UToF => from.is_int() && to.is_float() && from.bits() == to.bits(),
        FToSSat | FToUSat => from.is_float() && to.is_int() && from.bits() == to.bits(),
        _ => false,
    };
    ok.then_some(shape)
}

/// Where an address comes from, for the elision of an overlap check.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub(crate) enum Root {
    /// Not reached yet (optimistic).
    Top,
    /// Nothing it is computed from is a `noalias` param.
    Plain,
    /// This `noalias` param on every path, plus plain offsets.
    Param(u32),
    Mixed,
}

impl Root {
    pub(crate) fn proven(self) -> bool {
        matches!(self, Root::Plain | Root::Param(_))
    }

    fn join(self, o: Root) -> Root {
        match (self, o) {
            (Root::Top, r) | (r, Root::Top) => r,
            (a, b) if a == b => a,
            _ => Root::Mixed,
        }
    }
}

/// The [`Root`] of every value, at the fixpoint over all edges.
///
/// `AliasInfo` bounds its rounds and does not carry what its last one finds
/// to dependent values: a pointer handed along by loop params may keep the
/// root of its first source. Wherever this analysis says `Plain` or
/// `Param(i)`, the root in `AliasInfo` is none, `i` or mixed, never another
/// param, so its answer can be trusted. `None`: no fixpoint within the
/// budget.
pub(crate) fn noalias_roots(f: &Function, cfg: &Cfg) -> Option<Vec<Root>> {
    const MAX_ROUNDS: usize = 64;
    let entry = f.entry_block()?;
    let rpo = forge_ir::analysis::reverse_postorder(f, cfg);
    let mut root = vec![Root::Top; f.values.len()];
    for (k, &p) in f.block_params(entry).iter().enumerate() {
        root[p.index()] = if f.noalias_args.contains(&(k as u32)) { Root::Param(k as u32) } else { Root::Plain };
    }
    for _ in 0..MAX_ROUNDS {
        let mut changed = false;
        for &b in &rpo {
            for &i in f.block_insts(b) {
                if f.num_results(i) == 0 {
                    continue;
                }
                let get = |v: Value| root[f.resolve(v).index()];
                let r = match *f.inst(i) {
                    // What memory holds is covered by the capture of params.
                    InstData::Load { .. } | InstData::AtomicLoad { .. } | InstData::Icmp { .. } | InstData::Fcmp { .. } => Root::Plain,
                    InstData::Unary { op: UnaryOp::NonNull, arg, .. } => get(arg),
                    InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } => match (get(x), get(y)) {
                        (Root::Top, _) | (_, Root::Top) => Root::Top,
                        (Root::Plain, r) | (r, Root::Plain) => r,
                        _ => Root::Mixed,
                    },
                    InstData::Binary { op: BinaryOp::Isub, args: [x, y] } => match (get(x), get(y)) {
                        (Root::Top, _) | (_, Root::Top) => Root::Top,
                        (r, Root::Plain) => r,
                        // Two addresses in one param's object are a plain
                        // distance apart.
                        (Root::Param(a), Root::Param(b)) if a == b => Root::Plain,
                        // Any other pointer difference: added to one
                        // pointer it may give one into the other object.
                        _ => Root::Mixed,
                    },
                    InstData::Select { args: [x, y], .. } => get(x).join(get(y)),
                    _ => {
                        let mut r = Root::Plain;
                        f.for_each_arg(i, |v| {
                            r = match (r, get(v)) {
                                (Root::Mixed, _) | (_, Root::Mixed | Root::Param(_)) => Root::Mixed,
                                (Root::Top, _) | (_, Root::Top) => Root::Top,
                                _ => Root::Plain,
                            }
                        });
                        r
                    }
                };
                for v in f.inst_results(i) {
                    changed |= root[v.index()] != r;
                    root[v.index()] = r;
                }
            }
            let Some(t) = f.terminator(b) else { continue };
            for e in 0..num_edges(f, t) {
                let bc = edge(f, t, e);
                let args = f.list(bc.args);
                for (k, &p) in f.block_params(bc.block).iter().enumerate() {
                    let a = args.get(k).map_or(Root::Mixed, |&a| root[f.resolve(a).index()]);
                    let r = root[p.index()].join(a);
                    changed |= root[p.index()] != r;
                    root[p.index()] = r;
                }
            }
        }
        if !changed {
            return Some(root);
        }
    }
    None
}

/// Evaluates `v` at loop entry if it reduces to a compile-time integer constant
/// when header parameters are substituted with `entry_args`.
fn const_at_entry(f: &Function, v: Value, h: Block, entry_args: &[Value], depth: u32) -> Option<u128> {
    if depth > 16 {
        return None;
    }
    let v = f.resolve(v);
    let ty = f.value_type(v);
    if !ty.is_int() || ty.bits() > 64 {
        return None;
    }
    if let Some((_, k)) = iconst_of(f, v) {
        return Some(mask(ty, k));
    }
    match f.value_def(v) {
        ValueDef::Param(b, k) if b == h => const_at_entry(f, *entry_args.get(k as usize)?, h, entry_args, depth + 1),
        ValueDef::Result(i, 0) => match *f.inst(i) {
            InstData::Binary { op: BinaryOp::Iadd, args: [a, b] } => {
                let a = const_at_entry(f, a, h, entry_args, depth + 1)?;
                let b = const_at_entry(f, b, h, entry_args, depth + 1)?;
                Some(mask(ty, a.wrapping_add(b)))
            }
            InstData::Binary { op: BinaryOp::Isub, args: [a, b] } => {
                let a = const_at_entry(f, a, h, entry_args, depth + 1)?;
                let b = const_at_entry(f, b, h, entry_args, depth + 1)?;
                Some(mask(ty, a.wrapping_sub(b)))
            }
            InstData::Binary { op: BinaryOp::Imul, args: [a, b] } => {
                let a = const_at_entry(f, a, h, entry_args, depth + 1)?;
                let b = const_at_entry(f, b, h, entry_args, depth + 1)?;
                Some(mask(ty, a.wrapping_mul(b)))
            }
            InstData::Binary { op: BinaryOp::Ishl, args: [a, b] } => {
                let a = const_at_entry(f, a, h, entry_args, depth + 1)?;
                let b = const_at_entry(f, b, h, entry_args, depth + 1)?;
                Some(mask(ty, a.wrapping_shl((b as u32) & (ty.bits() - 1))))
            }
            InstData::Unary { op: UnaryOp::NonNull, arg, .. } => const_at_entry(f, arg, h, entry_args, depth + 1),
            _ => None,
        },
        _ => None,
    }
}

/// Drops redundant `SideGuard::Range` entries that are strictly implied by
/// another guard in `guards` (e.g. `2*i < len` when `2*i + 1 < len` is already
/// checked against the same bound and stride with constant entry values `0 <= 1`).
fn prune_dominated_guards(f: &Function, guards: &mut Vec<SideGuard>, h: Block, entry_args: Option<&[Value]>) {
    let mut keep = vec![true; guards.len()];
    let mut tail_checks: SmallVec<[(Value, Value); 4]> = SmallVec::new();
    for i in 0..guards.len() {
        let SideGuard::Range { x: xi, stride: si, l: li, cc: cci } = guards[i] else {
            continue;
        };
        let ti = f.value_type(xi);
        let lg = si.trailing_zeros();
        for j in 0..guards.len() {
            if i == j || !keep[j] {
                continue;
            }
            let SideGuard::Range { x: xj, stride: sj, l: lj, cc: ccj } = guards[j] else {
                continue;
            };
            if si != sj || li != lj || cci != ccj || f.value_type(xj) != ti {
                continue;
            }
            if xi == xj {
                keep[i] = false;
                break;
            }
            if matches!(cci, IntCC::Ult | IntCC::Ule)
                && let Some(eargs) = entry_args
                && let (Some(ci), Some(cj)) = (const_at_entry(f, xi, h, eargs, 0), const_at_entry(f, xj, h, eargs, 0))
                && ci <= cj
            {
                // Both `xi` and `xj` advance by the same power-of-two stride
                // dividing `2^W`. If `ci` and `cj` share the same stride bucket
                // (`ci >> lg == cj >> lg`), then `xi(k) <=u xj(k)` holds at
                // every iteration `k` even after modular wrap. Otherwise, a
                // wide vector loop can wrap `xj` past 0 while `xi` is near max,
                // so require `xi0 <=u xj0` at any re-entry (tail) guard site.
                if (ci >> lg) != (cj >> lg) {
                    tail_checks.push((xi, xj));
                }
                keep[i] = false;
                break;
            }
        }
    }
    let mut idx = 0;
    guards.retain(|_| {
        let k = keep[idx];
        idx += 1;
        k
    });
    for (lo, hi) in tail_checks {
        guards.push(SideGuard::TailUle { lo, hi });
    }
}

/// A [`SideGuard::Range`] if the guard can bound `x` over the vector iterations.
fn range(f: &Function, x: Value, stride: i64, l: Option<Value>, cc: IntCC) -> Option<SideGuard> {
    let bits = f.value_type(x).bits();
    let ok = stride > 0 && (stride as u64).is_power_of_two() && (stride as u64) < 1u64 << (bits - 1).min(62);
    (ok && cc != IntCC::Eq).then(|| SideGuard::Range { x: f.resolve(x), stride, l: l.map(|l| f.resolve(l)), cc })
}

/// The guard keeping the side exit `t` (whose hot edge goes to `next`) off the vector iterations, if one can be computed before the loop.
fn side_guard(f: &Function, an: &mut Analyzer, t: Inst, next: Block) -> Option<SideGuard> {
    let invariant = |k: Kind| matches!(k, Kind::Uni { stride: 0, .. });
    match *f.inst(t) {
        InstData::Switch { arg, table } => {
            if !invariant(an.cls(arg, 0)?) {
                return None;
            }
            let sw = &f.switches[table.index()];
            let all: SmallVec<[u64; 4]> = sw.cases.iter().map(|&(k, _)| k).collect();
            if sw.default.block == next {
                return Some(SideGuard::Cases { v: f.resolve(arg), cases: all, default: true });
            }
            let at = sw.cases.iter().position(|(_, bc)| bc.block == next)?;
            // Of equal case values the first wins.
            if all[..at].contains(&all[at]) {
                return None;
            }
            Some(SideGuard::Cases { v: f.resolve(arg), cases: SmallVec::from_slice(&[all[at]]), default: false })
        }
        InstData::Brif { cond, then_dest, .. } => {
            let want = then_dest.block == next;
            let cond = f.resolve(cond);
            if let Some(&InstData::Icmp { cc, args: [a, b] }) = f.value_inst_data(cond) {
                let cc = if want { cc } else { cc.inverse() };
                let (ka, kb) = (an.cls(a, 0)?, an.cls(b, 0)?);
                return match (ka, kb) {
                    _ if invariant(ka) && invariant(kb) => Some(SideGuard::Truth { v: cond, want }),
                    (Kind::Uni { stride, .. }, _) if invariant(kb) => range(f, a, stride, Some(b), cc),
                    (_, Kind::Uni { stride, .. }) if invariant(ka) => range(f, b, stride, Some(a), cc.swap()),
                    _ => None,
                };
            }
            // A branch on the value itself: on a strided one (a pointer iterator's `Option`), `x != 0`.
            match an.cls(cond, 0)? {
                k if invariant(k) => Some(SideGuard::Truth { v: cond, want }),
                Kind::Uni { stride, .. } => range(f, cond, stride, None, if want { IntCC::Ne } else { IntCC::Eq }),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Symbolic atom for [`const_addr_diff`].
#[derive(Copy, Clone, PartialEq, Eq)]
enum AddrAtom {
    Slot(StackSlot),
    Sym(Symbol),
    Tls(DataId),
    Val(Value),
}

/// Constant byte difference `(addr_a + off_a) - (addr_s + off_s)` modulo
/// pointer width (signed), if both addresses reduce to the same linear
/// combination of base/index terms.
///
/// When `header_entry` is provided, remaining loop-header parameters are
/// substituted with their entry values, so the returned difference holds at
/// iteration 0. Callers may treat that as invariant across all iterations only
/// when both accesses advance by the exact same per-iteration byte stride
/// (guaranteed in `analyze`, where every classified access has unit element
/// stride `±w/8` and `rev.contains(&s) == rev.contains(&a)`).
pub(crate) fn const_addr_diff(
    f: &Function,
    addr_s: Value,
    off_s: i32,
    addr_a: Value,
    off_a: i32,
    header_entry: Option<(Block, &[Value])>,
) -> Option<i64> {
    let pt = f.ptr_ty();
    let ptr_32 = f.ptr_32;
    let norm = |x: i64| if ptr_32 { i64::from(x as i32) } else { x };

    let mut terms: SmallVec<[(AddrAtom, i64); 8]> = SmallVec::new();
    let mut diff = norm(i64::from(off_a).wrapping_sub(i64::from(off_s)));

    let add_atom = |terms: &mut SmallVec<[(AddrAtom, i64); 8]>, atom: AddrAtom, coeff: i64| {
        let coeff = norm(coeff);
        if coeff == 0 {
            return;
        }
        if let Some(pos) = terms.iter().position(|&(a, _)| a == atom) {
            let next = norm(terms[pos].1.wrapping_add(coeff));
            if next == 0 {
                terms.swap_remove(pos);
            } else {
                terms[pos].1 = next;
            }
        } else {
            terms.push((atom, coeff));
        }
    };

    // Peel `nonnull`, constant `iadd`/`isub`, and stack/symbol/tls roots so
    // shared subexpressions cancel before deeper linear expansion.
    let add_peeled = |terms: &mut SmallVec<[(AddrAtom, i64); 8]>, diff: &mut i64, v: Value, coeff: i64| {
        let coeff = norm(coeff);
        if coeff == 0 {
            return;
        }
        let mut cur = f.resolve(v);
        let mut off = 0i64;
        for _ in 0..32 {
            if f.value_type(cur) != pt {
                break;
            }
            match f.value_inst_data(cur) {
                Some(&InstData::Iconst { .. }) => {
                    if let Some(k) = iconst_sext(f, cur) {
                        off = off.wrapping_add(k);
                        *diff = norm(diff.wrapping_add(off.wrapping_mul(coeff)));
                        return;
                    }
                    break;
                }
                Some(&InstData::StackAddr { slot, offset }) => {
                    off = off.wrapping_add(i64::from(offset));
                    *diff = norm(diff.wrapping_add(off.wrapping_mul(coeff)));
                    add_atom(terms, AddrAtom::Slot(slot), coeff);
                    return;
                }
                Some(&InstData::SymbolAddr { sym, offset }) => {
                    off = off.wrapping_add(i64::from(offset));
                    *diff = norm(diff.wrapping_add(off.wrapping_mul(coeff)));
                    add_atom(terms, AddrAtom::Sym(sym), coeff);
                    return;
                }
                Some(&InstData::TlsAddr { data }) => {
                    *diff = norm(diff.wrapping_add(off.wrapping_mul(coeff)));
                    add_atom(terms, AddrAtom::Tls(data), coeff);
                    return;
                }
                Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) => cur = f.resolve(arg),
                Some(&InstData::Binary { op: BinaryOp::Iadd, args: [x, y] }) => {
                    let (x, y) = (f.resolve(x), f.resolve(y));
                    if let Some(k) = iconst_sext(f, y) {
                        off = off.wrapping_add(k);
                        cur = x;
                    } else if let Some(k) = iconst_sext(f, x) {
                        off = off.wrapping_add(k);
                        cur = y;
                    } else {
                        break;
                    }
                }
                Some(&InstData::Binary { op: BinaryOp::Isub, args: [x, y] }) => {
                    let (x, y) = (f.resolve(x), f.resolve(y));
                    if let Some(k) = iconst_sext(f, y) {
                        off = off.wrapping_sub(k);
                        cur = x;
                    } else {
                        break;
                    }
                }
                _ => break,
            }
        }
        *diff = norm(diff.wrapping_add(off.wrapping_mul(coeff)));
        add_atom(terms, AddrAtom::Val(cur), coeff);
    };

    add_peeled(&mut terms, &mut diff, addr_a, 1);
    add_peeled(&mut terms, &mut diff, addr_s, -1);

    // Expand linear arithmetic level-by-level so identical subtrees cancel
    // immediately without being expanded.
    const MAX_ROUNDS: usize = 8;
    const MAX_TERMS: usize = 16;
    let mut expanded_header = false;
    for _ in 0..MAX_ROUNDS {
        if terms.is_empty() {
            return Some(diff);
        }
        if terms.len() > MAX_TERMS {
            return None;
        }
        let mut next: SmallVec<[(AddrAtom, i64); 8]> = SmallVec::new();
        let mut progress = false;
        for &(atom, coeff) in &terms {
            let AddrAtom::Val(v) = atom else {
                add_atom(&mut next, atom, coeff);
                continue;
            };
            if f.value_type(v) == pt {
                match f.value_inst_data(v) {
                    Some(&InstData::Binary { op: BinaryOp::Iadd, args: [x, y] }) => {
                        add_peeled(&mut next, &mut diff, x, coeff);
                        add_peeled(&mut next, &mut diff, y, coeff);
                        progress = true;
                        continue;
                    }
                    Some(&InstData::Binary { op: BinaryOp::Isub, args: [x, y] }) => {
                        add_peeled(&mut next, &mut diff, x, coeff);
                        add_peeled(&mut next, &mut diff, y, coeff.wrapping_neg());
                        progress = true;
                        continue;
                    }
                    Some(&InstData::Binary { op: BinaryOp::Imul, args: [x, y] }) => {
                        let (x, y) = (f.resolve(x), f.resolve(y));
                        if let Some(k) = iconst_sext(f, y) {
                            add_peeled(&mut next, &mut diff, x, coeff.wrapping_mul(k));
                            progress = true;
                            continue;
                        }
                        if let Some(k) = iconst_sext(f, x) {
                            add_peeled(&mut next, &mut diff, y, coeff.wrapping_mul(k));
                            progress = true;
                            continue;
                        }
                    }
                    Some(&InstData::Binary { op: BinaryOp::Ishl, args: [x, y] }) => {
                        let (x, y) = (f.resolve(x), f.resolve(y));
                        if let Some((_, k)) = iconst_of(f, y) {
                            let amt = (k as u32) & (pt.bits() - 1);
                            add_peeled(&mut next, &mut diff, x, coeff.wrapping_mul(1i64.wrapping_shl(amt)));
                            progress = true;
                            continue;
                        }
                    }
                    Some(&InstData::Unary { op: UnaryOp::Ineg, arg, .. }) => {
                        add_peeled(&mut next, &mut diff, arg, coeff.wrapping_neg());
                        progress = true;
                        continue;
                    }
                    _ => {}
                }
            }
            add_atom(&mut next, atom, coeff);
        }
        if !progress {
            if !expanded_header
                && let Some((h, entry_args)) = header_entry
            {
                // Fall back to iteration-0 values of header params (handles
                // separate pointer inductions derived from the same base).
                expanded_header = true;
                let mut subst: SmallVec<[(AddrAtom, i64); 8]> = SmallVec::new();
                for &(atom, coeff) in &next {
                    if let AddrAtom::Val(v) = atom
                        && let ValueDef::Param(pb, idx) = f.value_def(v)
                        && pb == h
                        && let Some(&init) = entry_args.get(idx as usize)
                    {
                        add_peeled(&mut subst, &mut diff, init, coeff);
                        progress = true;
                    } else {
                        add_atom(&mut subst, atom, coeff);
                    }
                }
                next = subst;
            }
            if !progress {
                break;
            }
        }
        terms = next;
    }

    terms.is_empty().then_some(diff)
}

fn analyze(f: &Function, cfg: &Cfg, chain: &[Block], target: Target) -> Option<Plan> {
    let Target { x86_64, avx2, widen_loads, wide_uf, quick_uf2, stream_stores, max_uf, psadbw_widen } = target;
    let (&h, &b) = (chain.first()?, chain.last()?);
    if chain.len() > MAX_CHAIN {
        return None;
    }
    // One block: bottom-tested, its `brif` is the latch and the exit.
    let bottom = chain.len() == 1;
    for (k, &x) in chain.iter().enumerate().skip(1) {
        if x == h || !f.blocks[x.index()].params.is_empty() || cfg.preds(x) != [chain[k - 1]] {
            return None;
        }
    }
    let nb: usize = chain.iter().map(|&x| f.block_insts(x).len()).sum();
    if nb > MAX_BODY {
        return None;
    }
    // Exit: H's brif, one edge to the next block (to H itself when bottom-tested).
    let ht = f.terminator(h)?;
    let InstData::Brif { cond, then_dest, else_dest } = *f.inst(ht) else { return None };
    let next = if bottom { h } else { chain[1] };
    let stay_then = match (then_dest.block == next, else_dest.block == next) {
        (true, false) => true,
        (false, true) => false,
        _ => return None,
    };
    let (stay, leave) = if stay_then { (then_dest, else_dest) } else { (else_dest, then_dest) };
    let exit = leave.block;
    if chain.contains(&exit) {
        return None;
    }
    // Latch: the last block jumps to H.
    let latch = if bottom {
        stay
    } else {
        let InstData::Jump { dest } = *f.inst(f.terminator(b)?) else { return None };
        if dest.block != h || !stay.args.is_empty() {
            return None;
        }
        dest
    };
    // Side exits: one edge to the next block, the others leave the chain.
    let mut sides: SmallVec<[(Inst, Block); 8]> = SmallVec::new();
    for k in 1..chain.len() - 1 {
        let t = f.terminator(chain[k])?;
        let branch = matches!(f.inst(t), InstData::Brif { .. } | InstData::Switch { .. } | InstData::Jump { .. });
        if !branch || edges_to(f, t, chain[k + 1]) != 1 {
            return None;
        }
        let mut leaves = true;
        f.for_each_dest(t, |bc| leaves &= bc.block == chain[k + 1] || !chain.contains(&bc.block));
        if !leaves {
            return None;
        }
        if !matches!(f.inst(t), InstData::Jump { .. }) {
            sides.push((t, chain[k + 1]));
        }
    }
    // Entry edges.
    let mut entries: Vec<(Inst, u32)> = Vec::new();
    for &p in cfg.preds(h) {
        if p == b {
            continue;
        }
        let t = f.terminator(p)?;
        for e in 0..num_edges(f, t) {
            if edge(f, t, e).block == h {
                entries.push((t, e as u32));
            }
        }
    }
    if entries.is_empty() {
        return None;
    }
    let mut in_loop: FxHashMap<Inst, ()> = FxHashMap::default();
    // Instructions after the header: they run only once its test passes.
    let mut after_h: FxHashMap<Inst, ()> = FxHashMap::default();
    let mut body: Vec<Inst> = Vec::with_capacity(nb);
    for &blk in chain {
        let insts = f.block_insts(blk);
        for &i in &insts[..insts.len() - 1] {
            in_loop.insert(i, ());
            if blk != h || bottom {
                after_h.insert(i, ());
            }
            body.push(i);
        }
    }
    let defined_in_loop = |v: Value| match f.value_def(v) {
        ValueDef::Param(pb, _) => chain.contains(&pb),
        ValueDef::Result(i, _) => in_loop.contains_key(&i),
        ValueDef::Alias(_) => unreachable!(),
    };

    // Use counts inside the loop (exit edge args excluded).
    let mut uses: FxHashMap<Value, u32> = FxHashMap::default();
    for &i in &body {
        f.for_each_arg(i, |v| *uses.entry(f.resolve(v)).or_default() += 1);
    }
    for &v in f.list(latch.args) {
        *uses.entry(f.resolve(v)).or_default() += 1;
    }
    for t in std::iter::once(ht).chain(sides.iter().map(|&(t, _)| t)) {
        // Branch conditions count; exit args don't.
        if let InstData::Brif { cond: c, .. } | InstData::Switch { arg: c, .. } = *f.inst(t) {
            *uses.entry(f.resolve(c)).or_default() += 1;
        }
    }

    // Header params.
    let hparams = f.block_params(h);
    // `nonnull p` is `p`: rustc's slice iterators test and step it.
    let widen_loads = widen_loads && !body.iter().any(|&i| f.inst(i).writes_memory());
    let largs: SmallVec<[Value; 8]> = f.list(latch.args).iter().map(|&v| f.resolve(v)).collect();
    let mut params: Vec<ParamKind> = Vec::with_capacity(hparams.len());
    for (k, &p) in hparams.iter().enumerate() {
        let a = largs[k];
        let ty = f.value_type(p);
        if a == p {
            params.push(ParamKind::Same);
            continue;
        }
        if matches!(ty, Type::F32 | Type::F64) {
            let &InstData::Binary { op, args: [x, y] } = f.value_inst_data(a)? else { return None };
            let (x, y) = (f.resolve(x), f.resolve(y));
            if matches!(op, BinaryOp::Fmin | BinaryOp::Fmax) {
                // Only accumulator-first min/max: `fmin/fmax` quiet the first
                // of two NaNs, so lane packing and the horizontal fold must
                // keep the same operand order as the scalar recurrence.
                if x == p && y != p {
                    let upd = a;
                    if !defined_in_loop(upd) || uses.get(&p).copied().unwrap_or(0) != 1 || uses.get(&upd).copied().unwrap_or(0) != 1 {
                        return None;
                    }
                    params.push(ParamKind::Red { op, upd, x: y });
                    continue;
                }
                return None;
            }
            let (other, acc_lhs) = match op {
                BinaryOp::Fadd if x == p && y != p => (y, true),
                BinaryOp::Fadd if y == p && x != p => (x, false),
                BinaryOp::Fsub if x == p && y != p => (y, true),
                _ => return None,
            };
            let upd = a;
            if !defined_in_loop(upd) || uses.get(&p).copied().unwrap_or(0) != 1 || uses.get(&upd).copied().unwrap_or(0) != 1 {
                return None;
            }
            params.push(ParamKind::OrderedFpRed { op, upd, x: other, acc_lhs });
            continue;
        }
        if !ty.is_int() || ty.bits() > 64 {
            return None;
        }
        if let Some((kind, val)) = match_zero_red(f, p, a) {
            let upd = a;
            if !defined_in_loop(upd) || uses.get(&p).copied().unwrap_or(0) != 1 || uses.get(&upd).copied().unwrap_or(0) != 1 {
                return None;
            }
            params.push(ParamKind::ZeroRed { kind, upd, val });
            continue;
        }
        if let Some(step) = ind_step(f, a, p, ty) {
            params.push(ParamKind::Ind { step });
            continue;
        }
        let &InstData::Binary { op, args: [x, y] } = f.value_inst_data(a)? else { return None };
        let (x, y) = (f.resolve(x), f.resolve(y));
        // `hit |= cond` / `ok &= cond` on a 0/1 value that starts as 0 or 1:
        // equivalent to unsigned maximum / minimum of 0/1 lanes.
        // On AArch64, 64-bit compares process only 2 lanes per vector and pay
        // narrowing overhead into 8-bit lanes, so skip 64-bit Icmp there.
        let op = match op {
            BinaryOp::Bor | BinaryOp::Band
                if ty == Type::I8
                    && (x == p) != (y == p)
                    && matches!(
                        f.value_inst_data(if x == p { y } else { x }),
                        Some(&InstData::Icmp { args: [cmp_a, _], .. })
                            if target.x86_64 || f.value_type(cmp_a) != Type::I64
                    )
                    && entries.iter().all(|&(t, e)| {
                        f.list(edge(f, t, e as usize).args).get(k).is_some_and(|&v| iconst_of(f, f.resolve(v)).is_some_and(|(_, c)| c <= 1))
                    }) =>
            {
                if op == BinaryOp::Bor { BinaryOp::Umax } else { BinaryOp::Umin }
            }
            _ => op,
        };
        // Bitwise and product reductions: x86-64 folds their `vreduce` in
        // halves (Lean Wave 31 `band_reduce_*` .. `imul_reduce_*`); there is
        // no 64-bit lane multiply before AVX-512DQ. AArch64 and wasm32 have
        // no such `vreduce`.
        let bit_or_mul = match op {
            BinaryOp::Band | BinaryOp::Bor | BinaryOp::Bxor => target.x86_64,
            BinaryOp::Imul => target.x86_64 && ty.bits() <= 32,
            _ => false,
        };
        let other = match op {
            BinaryOp::Iadd | BinaryOp::Smin | BinaryOp::Smax | BinaryOp::Umin | BinaryOp::Umax if x == p => y,
            BinaryOp::Iadd | BinaryOp::Smin | BinaryOp::Smax | BinaryOp::Umin | BinaryOp::Umax if y == p => x,
            BinaryOp::Band | BinaryOp::Bor | BinaryOp::Bxor | BinaryOp::Imul if bit_or_mul && x == p && y != p => y,
            BinaryOp::Band | BinaryOp::Bor | BinaryOp::Bxor | BinaryOp::Imul if bit_or_mul && y == p && x != p => x,
            BinaryOp::Isub if x == p && y != p => y,
            _ => return None,
        };
        // `r` feeds only its update, the update only the latch.
        let upd = a;
        if !defined_in_loop(upd) || uses.get(&p).copied().unwrap_or(0) != 1 || uses.get(&upd).copied().unwrap_or(0) != 1 {
            return None;
        }
        params.push(ParamKind::Red { op, upd, x: other });
    }

    // Exit condition: `p cc n` with p an induction param (its next value when bottom-tested).
    let cond = f.resolve(cond);
    let &InstData::Icmp { cc, args: [ca, cb] } = f.value_inst_data(cond)? else { return None };
    let (ca, cb) = (f.resolve(ca), f.resolve(cb));
    let tested: &[Value] = if bottom { &largs } else { hparams };
    let pidx = |v: Value| tested.iter().position(|&p| strip_nonnull(f, p) == v);
    let (iv, bound, mut cc) = match (pidx(strip_nonnull(f, ca)), pidx(strip_nonnull(f, cb))) {
        (Some(i), _) if matches!(params[i], ParamKind::Ind { .. }) => (i, cb, cc),
        (_, Some(i)) if matches!(params[i], ParamKind::Ind { .. }) => (i, ca, cc.swap()),
        _ => return None,
    };
    if !stay_then {
        cc = cc.inverse();
    }
    let ParamKind::Ind { step } = params[iv] else { unreachable!() };
    if !iv_step_cc_ok(cc, step) {
        return None;
    }
    // The exit edge of a bottom-tested loop gets the values of the last iteration.
    let mut exit = if bottom {
        let arg = |&v: &Value| {
            let v = f.resolve(v);
            if defined_in_loop(v) { largs.iter().position(|&a| a == v).map(ExitArg::Next) } else { Some(ExitArg::Inv(v)) }
        };
        Some((exit, f.list(leave.args).iter().map(arg).collect::<Option<SmallVec<[ExitArg; 4]>>>()?))
    } else {
        None
    };

    let target = Target { widen_loads, ..target };
    // Precompute which `i32` loads in the loop are only used by `uext.i64` (for `PackedDwords`).
    let mut uext_only_i32: FxHashMap<Value, ()> = FxHashMap::default();
    if widen_loads {
        for &i in &body {
            if let InstData::Load { ty: Type::I32, .. } = *f.inst(i) {
                uext_only_i32.insert(f.first_result(i), ());
            }
        }
        if !uext_only_i32.is_empty() {
            for &i in &body {
                let is_uext64 = matches!(*f.inst(i), InstData::Unary { op: UnaryOp::Uext, ty: Type::I64, .. });
                if !is_uext64 {
                    f.for_each_arg(i, |a| {
                        uext_only_i32.remove(&f.resolve(a));
                    });
                }
            }
            for &v in &largs {
                uext_only_i32.remove(&v);
            }
        }
    }
    let mut an = Analyzer {
        f,
        h,
        in_loop,
        params: &params,
        kinds: FxHashMap::default(),
        max_w: None,
        nvec: 0,
        target,
        uext_only_i32,
        rev: Vec::new(),
        stride2_loads: Vec::new(),
        splats: SmallVec::new(),
    };
    // The bound must be loop invariant.
    match an.cls(bound, 0)? {
        Kind::Uni { stride: 0, hoist: true, .. } => {}
        _ => return None,
    }
    // Roots: stores, then reductions. If stores advance by a contiguous
    // power-of-two multiple `G * B` of the element size (e.g. `[f32; 2]` stereo
    // or `[f32; 4]` SIMD-struct loops), try grouped vectorization first (zero
    // shuffles for isomorphic lane trees); if that declines and every non-unit
    // store has stride `2 * B`, continue on the general path with paired
    // stride-2 interleaved stores.
    let mut accesses: Vec<(Inst, bool)> = Vec::new();
    let mut stride2_stores: Vec<Inst> = Vec::new();
    let mut nstores = 0;
    let mut non_unit_store = false;
    let mut grouped_only_store = false;
    let max_group_bits = if avx2 { 256 } else { 128 };
    for &i in &body {
        match *f.inst(i) {
            InstData::Store { flags, value, addr, .. } => {
                if flags.contains(MemFlags::VOLATILE) {
                    return None;
                }
                let ty = f.value_type(value);
                Analyzer::shape(ty)?;
                let b = ty.bytes() as i64;
                match an.cls(addr, 0)? {
                    Kind::Uni { stride, from_trunc: false, .. } if stride == b => {}
                    Kind::Uni { stride, from_trunc: false, .. } if stride == 2 * b => {
                        non_unit_store = true;
                        stride2_stores.push(i);
                    }
                    Kind::Uni { stride, from_trunc: false, .. }
                        if stride > 2 * b
                            && stride % b == 0
                            && ((stride / b) as u64).is_power_of_two()
                            && (stride / b) <= (max_group_bits / ty.bits()) as i64 =>
                    {
                        non_unit_store = true;
                        grouped_only_store = true;
                    }
                    _ => return None,
                }
                accesses.push((i, true));
                nstores += 1;
            }
            InstData::Load { flags, .. } => {
                if flags.contains(MemFlags::VOLATILE) {
                    return None;
                }
                accesses.push((i, false));
            }
            ref d if d.reads_memory() || d.writes_memory() => return None,
            _ => {}
        }
    }
    if non_unit_store {
        if !bottom
            && let Some(plan) = analyze_grouped(
                f,
                cfg,
                h,
                entries.clone(),
                params.clone(),
                iv,
                bound,
                cc,
                body.clone(),
                an.in_loop.clone(),
                after_h.clone(),
                sides.clone(),
                target,
            )
        {
            return Some(plan);
        }
        if grouped_only_store {
            return None;
        }
    }
    for &i in &body {
        if let InstData::Store { value, .. } = *f.inst(i) {
            an.record_width(f.value_type(value))?;
            an.vec_operand(value, 0)?;
        }
    }
    let mut nred = 0;
    let mut n_ordered_fp_red = 0;
    let mut widen: Vec<Option<Widen>> = vec![None; params.len()];
    for (k, pk) in params.iter().enumerate() {
        match *pk {
            ParamKind::Red { op, x, upd } => {
                let sum = f.value_type(upd);
                // 32-bit loads feeding 64-bit lanes are `PackedDwords` where those are made.
                let packs = an.target.widen_loads;
                let packed = |src, signed: bool| packs && sum == Type::I64 && f.value_type(src) == Type::I32 && !signed;
                let mut handled = false;
                if matches!(op, BinaryOp::Iadd | BinaryOp::Isub)
                    && let Some((cand, invert)) = mask_count_arg(f, x)
                    && let Some(Kind::Mask(mw)) = an.cls(cand, 0)
                {
                    if !f.ptr_32
                        && mw < sum.bits()
                        && matches!(sum, Type::I16 | Type::I32 | Type::I64)
                        && an.max_w.is_none_or(|w| w == mw)
                        && an.stride2_loads.is_empty()
                        && stride2_stores.is_empty()
                    {
                        widen[k] = Some(Widen::ExtendMask { mask: cand, mask_w: mw, invert });
                        handled = true;
                    } else if mw == sum.bits() && uses.get(&f.resolve(x)).copied().unwrap_or(0) == 1 {
                        // Same-width mask count (`raw_mask_sub`) consumes the raw mask directly.
                        an.record_width(sum)?;
                        handled = true;
                    }
                }
                if !handled
                    && matches!(op, BinaryOp::Iadd | BinaryOp::Isub)
                    && !f.ptr_32
                    && an.stride2_loads.is_empty()
                    && stride2_stores.is_empty()
                    && let Some((cond, src, signed, invert)) = widening_masked_src(f, x, sum)
                    && let Some(Kind::Mask(mw)) = an.cls(cond, 0)
                    && mw == f.value_type(src).bits()
                    && an.max_w.is_none_or(|w| w == mw)
                    && an.cls(src, 0).is_some_and(|k| matches!(k, Kind::Vec | Kind::Uni { .. }))
                {
                    an.record_width(f.value_type(src))?;
                    an.vec_operand(src, 0)?;
                    widen[k] = Some(Widen::ExtendMasked { mask: cond, src, signed, invert });
                    handled = true;
                }
                if !handled {
                    if let Some((src, signed)) = widening(f, op, x, sum).filter(|&(v, s)| {
                        !f.ptr_32
                            && !packed(v, s)
                            && !matches!(an.kinds.get(&v), Some(Kind::Mask(_)))
                            && an.max_w.is_none_or(|mw| mw == f.value_type(v).bits())
                            && an.stride2_loads.is_empty()
                            && stride2_stores.is_empty()
                    }) {
                        an.record_width(f.value_type(src))?;
                        an.vec_operand(src, 0)?;
                        widen[k] = Some(Widen::Extend { src, signed });
                    } else if wide_uf && nstores == 0
                        && an.max_w.is_none_or(|mw| mw == 8)
                        && an.stride2_loads.is_empty()
                        && matches!(op, BinaryOp::Iadd | BinaryOp::Isub)
                        && matches!(sum, Type::I32 | Type::I64)
                        && let Some(&InstData::Select { cond: flags, args: [base, zero] }) = f.value_inst_data(x)
                        && matches!(iconst_of(f, f.resolve(zero)), Some((_, 0)))
                        && matches!(f.value_inst_data(f.resolve(flags)), Some(InstData::Load { ty: Type::I8, flags, .. }) if flags.contains(MemFlags::BOOL))
                        && let Kind::Uni { stride, .. } = an.cls(base, 0)?
                    {
                        an.record_width(Type::I8)?;
                        an.vec_operand(flags, 0)?;
                        widen[k] = Some(Widen::Masked { flags, base, stride });
                    } else {
                        an.record_width(sum)?;
                        an.vec_operand(x, 0)?;
                    }
                }
                nred += 1;
            }
            ParamKind::ZeroRed { val, .. } => {
                an.record_width(f.value_type(val))?;
                an.vec_operand(val, 0)?;
                nred += 1;
            }
            ParamKind::OrderedFpRed { x, upd, .. } => {
                an.record_width(f.value_type(upd))?;
                an.vec_operand(x, 0)?;
                n_ordered_fp_red += 1;
            }
            _ => {}
        }
    }
    if nstores == 0 && nred == 0 && n_ordered_fp_red == 0 {
        return None;
    }
    // An ordered-FP-only loop with no vector computation (e.g. a bare `sum += a[i]`)
    // gains nothing over scalar unrolling once lane extraction is paid.
    if nstores == 0 && nred == 0 && n_ordered_fp_red > 0 {
        let has_vec_compute = an.kinds.iter().any(|(&v, k)| {
            matches!(k, Kind::Vec | Kind::Mask(_))
                && match f.value_inst_data(v) {
                    Some(
                        InstData::Binary { .. }
                            | InstData::Select { .. }
                            | InstData::Icmp { .. }
                            | InstData::Fcmp { .. },
                    ) => true,
                    Some(InstData::Unary { op, .. }) => !matches!(op, UnaryOp::NonNull | UnaryOp::Bitcast),
                    _ => false,
                }
        });
        if !has_vec_compute {
            return None;
        }
    }
    // Pairwise widening sums (`Widen::Extend` / `Widen::Masked`) require the narrow
    // source to fill the full vector (`max_w == src_w`). Demote mismatches to a
    // fixpoint because demoting one reduction can raise `max_w` (to its accumulator
    // width) or introduce stride-2 loads, invalidating earlier widening reductions.
    loop {
        let cur_max_w = an.max_w?;
        let mut changed = false;
        for (k, pk) in params.iter().enumerate() {
            let mismatch = match widen[k] {
                Some(Widen::Extend { src, .. } | Widen::ExtendMasked { src, .. }) => {
                    f.value_type(src).bits() != cur_max_w || !an.stride2_loads.is_empty() || !stride2_stores.is_empty()
                }
                Some(Widen::ExtendMask { mask_w, .. }) => {
                    mask_w != cur_max_w || !an.stride2_loads.is_empty() || !stride2_stores.is_empty()
                }
                Some(Widen::Masked { .. }) => cur_max_w != 8 || !an.stride2_loads.is_empty() || !stride2_stores.is_empty(),
                None => false,
            };
            if mismatch {
                widen[k] = None;
                changed = true;
                if let ParamKind::Red { x, upd, .. } = *pk {
                    an.record_width(f.value_type(upd))?;
                    an.vec_operand(x, 0)?;
                }
            }
        }
        if !changed {
            break;
        }
    }
    // Vector registers a widening sum needs on the way to its lanes: two
    // values, and a mask for each doubling of the lane width.
    let mut nwiden = 0;
    for (k, pk) in params.iter().enumerate() {
        let ParamKind::Red { upd, .. } = *pk else { continue };
        let sum = f.value_type(upd);
        match widen[k] {
            Some(Widen::Extend { src, signed } | Widen::ExtendMasked { src, signed, .. }) => {
                let steps = if psadbw_widen && !signed && f.value_type(src) == Type::I8 && matches!(sum, Type::I32 | Type::I64) {
                    0
                } else {
                    let base = (sum.bits() / f.value_type(src).bits()).trailing_zeros() as usize;
                    if x86_64 && signed && sum == Type::I64 { base.max(3) } else { base }
                };
                nwiden = nwiden.max(2 + steps);
            }
            Some(Widen::ExtendMask { mask_w, .. }) => {
                let steps = if psadbw_widen && mask_w == 8 && matches!(sum, Type::I32 | Type::I64) {
                    0
                } else {
                    (sum.bits() / mask_w).trailing_zeros() as usize
                };
                nwiden = nwiden.max(2 + steps);
            }
            _ => {}
        }
    }
    let w = an.max_w?;
    if w < 8 {
        return None;
    }
    let mut guards: Vec<SideGuard> = Vec::with_capacity(sides.len());
    for &(t, next) in &sides {
        guards.push(side_guard(f, &mut an, t, next)?);
    }
    let mut seen = FxHashMap::default();
    let guard_values = guards.iter().flat_map(|g| match *g {
        SideGuard::Truth { v, .. } | SideGuard::Cases { v, .. } => [v, v],
        SideGuard::Range { x, l, .. } => [x, l.unwrap_or(x)],
        SideGuard::TailUle { lo, hi } => [lo, hi],
    });
    if !guard_values.into_iter().all(|v| speculatable(f, &after_h, v, &mut seen)) {
        return None;
    }
    let entry_args: Option<SmallVec<[Value; 8]>> = match entries[..] {
        [(t, e)] => Some(f.list(edge(f, t, e as usize).args).iter().map(|&v| f.resolve(v)).collect()),
        _ => None,
    };
    prune_dominated_guards(f, &mut guards, h, entry_args.as_deref());
    // Pair up adjacent stride-2 loads (`2*i` and `2*i + 1`). Every classified
    // stride-2 load MUST have an adjacent partner so a contiguous `2 * VF` load
    // never reads past the last element accessed by the scalar loop.
    let mut stride2_pairs: Vec<Stride2Pair> = Vec::new();
    let mut stride2_map: FxHashMap<Inst, (usize, bool)> = FxHashMap::default();
    let s2_active: SmallVec<[Inst; 8]> = an
        .stride2_loads
        .iter()
        .copied()
        .filter(|&i| an.kinds.contains_key(&f.first_result(i)))
        .collect();
    if !s2_active.is_empty() {
        let mut s2_used = vec![false; s2_active.len()];
        for idx0 in 0..s2_active.len() {
            if s2_used[idx0] {
                continue;
            }
            let i0 = s2_active[idx0];
            let InstData::Load { ty: lt0, flags: f0, addr: a0, offset: o0 } = *f.inst(i0) else { unreachable!() };
            let a0 = f.resolve(a0);
            let b = lt0.bytes() as i64;
            let mut group: SmallVec<[(i64, usize); 4]> = SmallVec::new();
            group.push((0, idx0));
            for idx1 in idx0 + 1..s2_active.len() {
                if s2_used[idx1] {
                    continue;
                }
                let i1 = s2_active[idx1];
                let InstData::Load { ty: lt1, addr: a1, offset: o1, .. } = *f.inst(i1) else { unreachable!() };
                if lt1 != lt0 {
                    continue;
                }
                if let Some(d) = const_addr_diff(f, a0, o0, f.resolve(a1), o1, entry_args.as_deref().map(|e| (h, e)))
                    && (d == 0 || d == b || d == -b)
                {
                    group.push((d, idx1));
                }
            }
            let min_d = group.iter().map(|&(d, _)| d).min().unwrap();
            let max_d = group.iter().map(|&(d, _)| d).max().unwrap();
            if max_d - min_d != b {
                return None;
            }
            let pair_idx = stride2_pairs.len();
            let mut even_inst = None;
            let mut common_flags = f0;
            for &(d, gidx) in &group {
                let li = s2_active[gidx];
                let InstData::Load { flags: fl, .. } = *f.inst(li) else { unreachable!() };
                common_flags = common_flags.common(fl);
                s2_used[gidx] = true;
                let is_odd = d != min_d;
                if !is_odd && even_inst.is_none() {
                    even_inst = Some(li);
                }
                stride2_map.insert(li, (pair_idx, is_odd));
            }
            stride2_pairs.push(Stride2Pair { even: even_inst?, flags: common_flags });
        }
    }
    // Pair up adjacent stride-2 stores (`2*i` and `2*i + 1`). Every stride-2
    // store MUST have a unique adjacent partner of the same type so a
    // contiguous `2 * VF` interleaved store writes the exact same elements as
    // the scalar loop without overwriting gaps or reordering duplicate writes.
    let mut pos_of: FxHashMap<Inst, usize> = FxHashMap::default();
    if !stride2_stores.is_empty() {
        for (pos, &i) in body.iter().enumerate() {
            pos_of.insert(i, pos);
        }
    }
    let mut stride2_store_pairs: Vec<Stride2StorePair> = Vec::new();
    let mut stride2_store_map: FxHashMap<Inst, (usize, bool)> = FxHashMap::default();
    if !stride2_stores.is_empty() {
        let mut s2s_used = vec![false; stride2_stores.len()];
        for idx0 in 0..stride2_stores.len() {
            if s2s_used[idx0] {
                continue;
            }
            let i0 = stride2_stores[idx0];
            let InstData::Store { value: v0, addr: a0, offset: o0, .. } = *f.inst(i0) else { unreachable!() };
            let st0 = f.value_type(v0);
            let a0 = f.resolve(a0);
            let b = st0.bytes() as i64;
            let mut group: SmallVec<[(i64, usize); 4]> = SmallVec::new();
            group.push((0, idx0));
            for idx1 in idx0 + 1..stride2_stores.len() {
                if s2s_used[idx1] {
                    continue;
                }
                let i1 = stride2_stores[idx1];
                let InstData::Store { value: v1, addr: a1, offset: o1, .. } = *f.inst(i1) else { unreachable!() };
                if f.value_type(v1) != st0 {
                    continue;
                }
                if let Some(d) = const_addr_diff(f, a0, o0, f.resolve(a1), o1, entry_args.as_deref().map(|e| (h, e)))
                    && (d == 0 || d == b || d == -b)
                {
                    group.push((d, idx1));
                }
            }
            if group.len() != 2 {
                return None;
            }
            let min_d = group[0].0.min(group[1].0);
            let max_d = group[0].0.max(group[1].0);
            if max_d - min_d != b {
                return None;
            }
            let (even_idx, odd_idx) = if group[0].0 == min_d { (group[0].1, group[1].1) } else { (group[1].1, group[0].1) };
            s2s_used[even_idx] = true;
            s2s_used[odd_idx] = true;
            let even = stride2_stores[even_idx];
            let odd = stride2_stores[odd_idx];
            let InstData::Store { flags: fe, .. } = *f.inst(even) else { unreachable!() };
            let InstData::Store { flags: fo, .. } = *f.inst(odd) else { unreachable!() };
            let emit_at = if pos_of[&even] > pos_of[&odd] { even } else { odd };
            let pair_idx = stride2_store_pairs.len();
            stride2_store_map.insert(even, (pair_idx, false));
            stride2_store_map.insert(odd, (pair_idx, true));
            stride2_store_pairs.push(Stride2StorePair { even, odd, emit_at, flags: fe.common(fo) });
        }
    }
    // Loads that are not part of the vector computation still execute in
    // the scalar loop only; they need no check but must not be dropped:
    // they are removable, so ignoring them is fine. Keep only classified
    // loads among the accesses (and one canonical entry per stride-2 pair).
    let kinds = an.kinds;
    let in_loop = an.in_loop;
    let rev = an.rev;
    accesses.retain(|&(i, st)| {
        if st {
            if let Some(&(pidx, _)) = stride2_store_map.get(&i) {
                stride2_store_pairs[pidx].even == i
            } else {
                true
            }
        } else if let Some(&(pidx, _)) = stride2_map.get(&i) {
            stride2_pairs[pidx].even == i
        } else {
            kinds.contains_key(&f.first_result(i))
        }
    });
    // Choose 256-bit AVX2 vectors when the function enables AVX2, every op in the
    // plan lowers natively to 256-bit AVX2, and any known constant trip count is
    // large enough to execute at least one 256-bit vector iteration.
    let const_t = constant_trip_count(f, &entries, iv, step, bound, cc);
    let vec_bits = if avx2
        && const_t.is_none_or(|t| t >= (256 / w) as u64)
        && avx2_v256_ok(f, &kinds, &params, &widen, w)
    {
        256
    } else {
        128
    };
    // A 64-bit lane product by a variable costs eight 128-bit instructions
    // for two lanes, more than two scalar `imul`s.
    if x86_64 && vec_bits == 128 && costly_mul64(f, &kinds) {
        return None;
    }
    let vf = vec_bits / w;
    let vec_bytes = vec_bits / 8;
    // Keep the smaller body when Wasm has several widened accumulators.
    let many_wasm_accumulators = f.ptr_32 && nred >= 3 && kinds.values().any(|&kind| kind == Kind::PackedDwords);
    // More accumulators shorten what an iteration waits for when nothing
    // else bounds it, as long as every part's values stay in registers:
    // the accumulators and the body's vectors of each part, the temporaries
    // of a widening sum, and one register per splat or constant.
    let live = |parts: usize| parts * (nred + an.nvec) + n_ordered_fp_red + nwiden + an.splats.len();
    let quick = quick_uf2 && params.iter().all(quick_reduction);
    let wide = wide_uf
        && !quick
        && nstores == 0
        && (nred > 0 || n_ordered_fp_red > 0)
        && rev.is_empty()
        && stride2_pairs.is_empty()
        && !kinds.values().any(|&kind| kind == Kind::PackedDwords);
    let uniform_access_width = accesses.iter().all(|&(i, st)| {
        let ty = if st {
            let InstData::Store { value, .. } = *f.inst(i) else { unreachable!() };
            f.value_type(value)
        } else {
            let InstData::Load { ty, .. } = *f.inst(i) else { unreachable!() };
            ty
        };
        ty.bits() == w && !stride2_map.contains_key(&i) && !stride2_store_map.contains_key(&i)
    });
    // For a small two-input transform, group the two loads with their
    // arithmetic and store. This spaces out loads and stores on Zen 4 and
    // keeps just one part live. Eight 128-bit (or four 256-bit) parts amortize
    // the backedge while keeping displacements inside i8 range.
    let pm_uf = if vec_bits == 256 { MAX_UF / 2 } else { MAX_UF };
    let mut part_major = stream_stores
        && nred == 0
        && n_ordered_fp_red == 0
        && rev.is_empty()
        && stride2_pairs.is_empty()
        && stride2_store_pairs.is_empty()
        && uniform_access_width
        && matches!(accesses.as_slice(), [(_, false), (_, false), (_, true)])
        && an.nvec <= 4
        && iconst_of(f, bound).is_none()
        && accesses.iter().all(|&(i, _)| match *f.inst(i) {
            InstData::Load { offset, .. } | InstData::Store { offset, .. } => {
                offset >= i8::MIN as i32 && offset <= i8::MAX as i32 - vec_bytes as i32 * (pm_uf as i32 - 1)
            }
            _ => false,
        })
        && kinds.iter().all(|(&v, k)| match k {
            Kind::Uni { .. } => true,
            Kind::Vec => matches!(
                f.value_inst_data(v),
                Some(InstData::Load { ty: Type::F32 | Type::F64, .. }
                    | InstData::Binary { op: BinaryOp::Fadd | BinaryOp::Fsub | BinaryOp::Fmul, .. })
            ),
            _ => false,
        });
    let mut uf = if part_major {
        pm_uf as u32
    } else if wide && max_uf && n_ordered_fp_red == 0 && live(MAX_UF) <= MAX_UF_REGS {
        MAX_UF as u32
    } else if wide && live(WIDE_UF) <= WIDE_UF_REGS {
        if n_ordered_fp_red > 0 && vec_bits == 256 { 2 } else { WIDE_UF as u32 }
    } else if vec_bits == 256 {
        // Keep YMM register pressure below 16 registers and avoid skipping
        // short/medium loops when a single 256-bit vector already carries >= 16 lanes.
        if nstores == 1
            && accesses.len() <= 2
            && nred == 0
            && n_ordered_fp_red == 0
            && vf <= 8
            && an.nvec <= 10
            && an.splats.len() <= 4
            && stride2_pairs.is_empty()
            && stride2_store_pairs.is_empty()
            && rev.is_empty()
        {
            4
        } else if wide_uf && vf == 4 && nstores == 0 && nred == 1 && n_ordered_fp_red == 0
            && accesses.len() == 1 && rev.is_empty() && stride2_pairs.is_empty()
            && params.iter().any(|p| matches!(*p, ParamKind::Red { op: BinaryOp::Iadd, x, .. }
                if matches!(f.value_inst_data(x), Some(InstData::Select { args: [_, z], .. })
                    if iconst_of(f, *z).is_some_and(|(_, n)| n == 0))))
            && an.nvec <= 5 && an.splats.len() <= 3
        {
            // A single filtered sum has short-lived compare masks. Use
            // four independent accumulators and the usual vector epilogue
            // (Wave29Sort.interleaved_sum). Check offsets with this uf below.
            WIDE_UF as u32
        } else if nstores == 0
            && nred > 0
            && n_ordered_fp_red == 0
            && vf >= 16
            && an.nvec <= 12
            && live(WIDE_UF) <= 14
            && rev.is_empty()
            && stride2_pairs.is_empty()
            && stride2_store_pairs.is_empty()
            && !kinds.values().any(|&kind| kind == Kind::PackedDwords)
        {
            // Narrow-lane (`u8`/`u16`, `vf >= 16`) AVX2 pure reductions get
            // 4 accumulators (`WIDE_UF`) plus an automatic 1-vector epilogue,
            // breaking latency chains and cutting loop overhead without
            // sending 32..127-byte inputs to the scalar tail.
            WIDE_UF as u32
        } else if vf <= 8 && an.nvec <= 12 && live(2) <= 14 && stride2_pairs.is_empty() && stride2_store_pairs.is_empty() {
            2
        } else {
            1
        }
    } else if an.nvec <= MAX_VEC_FOR_UF2 && !many_wasm_accumulators {
        2
    } else {
        1
    };
    if let Some(t) = const_t {
        while uf > 1 && (vf as u64) * (uf as u64) > t {
            uf /= 2;
        }
    }
    // Check that per-part byte offsets cannot wrap i32 for any access.
    let access_info = |i: Inst, st: bool| -> (Type, Value, i32, i64, u32) {
        let (ty, addr, offset) = match *f.inst(i) {
            InstData::Load { ty, addr, offset, .. } => (ty, f.resolve(addr), offset),
            InstData::Store { value, addr, offset, .. } => (f.value_type(value), f.resolve(addr), offset),
            _ => unreachable!(),
        };
        let b = ty.bytes();
        let (signed_stride, bpi) =
            if (!st && stride2_map.contains_key(&i)) || (st && stride2_store_map.contains_key(&i)) {
                (2 * b as i64, 2 * b)
            } else if !st && rev.contains(&i) {
                (-(b as i64), b)
            } else {
                (b as i64, b)
            };
        (ty, addr, offset, signed_stride, bpi)
    };
    for &(i, st) in &accesses {
        let (ty, _, offset, _, bpi) = access_info(i, st);
        let step_bytes = (vf * bpi) as i32;
        let last = step_bytes.checked_mul(uf as i32 - 1)?;
        let fits = if !st && rev.contains(&i) {
            offset.checked_sub(last.checked_add(step_bytes - ty.bytes() as i32)?)
        } else if (!st && stride2_map.contains_key(&i)) || (st && stride2_store_map.contains_key(&i)) {
            // Pair accesses span up to `step_bytes` bytes (sub-ops at +16 or +32 inside each part).
            offset.checked_add(last.checked_add(step_bytes)?)
        } else {
            offset.checked_add(last)
        };
        fits?;
    }
    // Runtime checks: each store against every other access.
    let mut checks: Vec<(Inst, Inst)> = Vec::new();
    let accesses: SmallVec<[_; 8]> = accesses
        .into_iter()
        .map(|(i, store)| {
            let (ty, addr, offset, signed_stride, bpi) = access_info(i, store);
            (i, store, ty.bytes(), signed_stride, bpi, (addr, offset), loc(f, addr, offset as i64, u64::MAX))
        })
        .collect();
    // For a stride-2 store pair and another access at the exact same base
    // address (`diff == 0`), verify that no lane is read after its store (since
    // paired loads emit at their earliest load and paired stores at their latest
    // store) and no two store pairs write the same base address.
    let same_addr_ok = |s: Inst, a: Inst, ast: bool| -> bool {
        let Some(&(spidx, _)) = stride2_store_map.get(&s) else {
            return true;
        };
        if ast {
            return false;
        }
        let sp = &stride2_store_pairs[spidx];
        let Some(&(apidx, _)) = stride2_map.get(&a) else {
            return false;
        };
        for (&li, &(lpidx, l_is_odd)) in &stride2_map {
            if lpidx == apidx {
                let s_lane = if l_is_odd { sp.odd } else { sp.even };
                if pos_of[&li] >= pos_of[&s_lane] {
                    return false;
                }
            }
        }
        true
    };
    let mut alias: Option<(AliasInfo, Option<Vec<Root>>)> = None;
    for (si, &(s, st, sb, s_stride, s_bpi, sa, sl)) in accesses.iter().enumerate() {
        if !st {
            continue;
        }
        for (ai, &(a, ast, ab, a_stride, _, aa, al)) in accesses.iter().enumerate() {
            if ai == si || (ast && ai < si) {
                continue;
            }
            if sa == aa && s_stride == a_stride && sb == ab {
                if !same_addr_ok(s, a, ast) {
                    return None;
                }
                continue;
            }
            let distinct = match (sl.base, al.base) {
                (Base::Slot(x), Base::Slot(y)) => x != y,
                (Base::Sym(x), Base::Sym(y)) => x != y,
                (Base::Slot(_), Base::Sym(_)) | (Base::Sym(_), Base::Slot(_)) => true,
                _ => false,
            };
            let mut apart = || {
                let (alias, roots) = alias.get_or_insert_with(|| (AliasInfo::compute(f), noalias_roots(f, cfg)));
                // The ranges cover all iterations. Only object-level
                // disjointness suffices, even if single lanes are apart.
                [sl.base, al.base].iter().all(|b| match *b {
                    Base::Val(v) => roots.as_ref().is_some_and(|r| r[v.index()].proven()),
                    _ => true,
                }) && !alias.may_alias(&sl, &al)
            };
            if distinct || (!f.noalias_args.is_empty() && apart()) {
                continue;
            }
            if let Some(diff) = const_addr_diff(f, sa.0, sa.1, aa.0, aa.1, entry_args.as_deref().map(|a| (h, a))) {
                if s_stride == a_stride && sb == ab {
                    // Soundness invariant: both accesses have identical signed
                    // per-iteration byte stride and identical element width, so
                    // `diff` stays constant across every iteration.
                    if diff == 0 {
                        // Same address in every iteration: no cross-lane overlap.
                        if !same_addr_ok(s, a, ast) {
                            return None;
                        }
                        continue;
                    }
                    let min_step = (vf as u64) * (s_bpi as u64);
                    if part_major && diff.unsigned_abs() < min_step * uf as u64 {
                        // A shorter vector loop may still fit between the ranges.
                        part_major = false;
                        uf = 2.min(uf);
                    }
                    if diff.unsigned_abs() < min_step * uf as u64 {
                        // `[s0, s0 + len)` and `[s0 + diff, s0 + diff + len)` with
                        // `len >= min_step * uf` always overlap: a runtime check
                        // would fail on every entry and leave a dead vector loop.
                        return None;
                    }
                } else if s_stride > 0 && a_stride > 0 && diff == 0 {
                    // Different strides starting at the exact same address always overlap for K > 0.
                    return None;
                }
            }
            checks.push((s, a));
            if checks.len() > MAX_CHECKS {
                return None;
            }
        }
    }
    // The guard computes the checked ranges' addresses.
    for &(s, a) in &checks {
        for i in [s, a] {
            let (InstData::Load { addr, .. } | InstData::Store { addr, .. }) = *f.inst(i) else { unreachable!() };
            if !speculatable(f, &after_h, addr, &mut seen) {
                return None;
            }
        }
    }
    // The block after the vector loop is a second way out of a bottom-tested
    // loop: what is used outside but through the exit edge becomes an exit
    // param that both ways pass (`bottom_liveouts`).
    let mut liveouts = SmallVec::new();
    if bottom {
        liveouts = bottom_liveouts(f, cfg, h, &largs, &entries)?;
        if let Some((_, args)) = exit.as_mut() {
            args.extend(liveouts.iter().map(|&(_, k)| ExitArg::Next(k)));
        }
    }
    let liveouts: SmallVec<[Value; 2]> = liveouts.iter().map(|&(v, _)| v).collect();
    if part_major {
        // Both loads precede the only store. Their addresses are uniform
        // expressions emitted on demand by uni, independent of vector ops.
        body.retain(|&i| matches!(f.inst(i), InstData::Store { .. })
            || (f.num_results(i) == 1 && kinds.get(&f.first_result(i)) == Some(&Kind::Vec)));
        body.sort_by_key(|&i| !matches!(f.inst(i), InstData::Load { .. }));
    }
    let plan = Plan {
        h,
        entries,
        params,
        iv,
        bound,
        cc,
        kinds,
        body,
        in_loop,
        checks,
        vec_bits,
        w,
        group: 1,
        uf,
        part_major,
        rev,
        stride2_pairs,
        stride2_map,
        stride2_store_pairs,
        stride2_store_map,
        guards,
        grouped: None,
        exit,
        liveouts,
        widen,
        psadbw_widen,
        x86_64,
    };
    // wasm32: only what the SIMD128 lowering supports, and every canonical
    // widened footprint address must be speculatable (evaluated before K != 0).
    if f.ptr_32 {
        for i in plan.wasm_footprint_accesses(f) {
            let (InstData::Load { addr, .. } | InstData::Store { addr, .. }) = *f.inst(i) else { unreachable!() };
            if !speculatable(f, &after_h, addr, &mut seen) {
                return None;
            }
        }
        if !wasm_plan_ok(f, &plan) {
            return None;
        }
    }
    Some(plan)
}

/// The values of the bottom-tested loop `h` read after it other than
/// through its exit edge (`Vec::extend`'s new length, stored after the
/// loop), each with the index `k` of the latch argument it is: the vector
/// loop's exit passes it as [`ExitArg::Next`]`(k)`, the value the scalar
/// loop would have handed to iteration `k + 1`, and [`transform`] first
/// makes it an exit param ([`crate::lcssa::promote`]). `None` (decline)
/// when one is not a latch argument (a header param or a temporary has no
/// value after the vector loop), when the exit has another way in, or when
/// an entry edge reads one.
/// Lean: `wave29_collect_lcssa.lean` (`Wave29Lcssa.promote_refines`,
/// `Wave29Lcssa.liveout_must_be_latch_arg`).
fn bottom_liveouts(
    f: &Function,
    cfg: &Cfg,
    h: Block,
    largs: &[Value],
    entries: &[(Inst, u32)],
) -> Option<SmallVec<[(Value, usize); 2]>> {
    let vals = crate::lcssa::outside_uses(f, h);
    if vals.is_empty() {
        return Some(SmallVec::new());
    }
    crate::lcssa::single_exit(f, cfg, h)?;
    for &(t, _) in entries {
        let mut reads = false;
        f.for_each_arg(t, |v| reads |= vals.contains(&f.resolve(v)));
        if reads {
            return None;
        }
    }
    vals.iter().map(|&v| largs.iter().position(|&a| a == v).map(|k| (v, k))).collect()
}

/// Analyzes a loop whose stores write contiguous `G`-element tuples with
/// per-iteration stride `G * B` (e.g. `[f32; 2]` stereo accumulation
/// `a[0] += c[0] * l; a[1] += c[1] * r;`). Contiguous `G`-tuples of loads and
/// stores collapse to single `v128` memory ops, and distinct loop-invariant
/// scalars `(l, r)` pack once in the preheader into `[l, r, l, r]`.
#[allow(clippy::too_many_arguments)]
fn analyze_grouped(
    f: &Function,
    cfg: &Cfg,
    h: Block,
    entries: Vec<(Inst, u32)>,
    params: Vec<ParamKind>,
    iv: usize,
    bound: Value,
    cc: IntCC,
    body: Vec<Inst>,
    in_loop: FxHashMap<Inst, ()>,
    after_h: FxHashMap<Inst, ()>,
    sides: SmallVec<[(Inst, Block); 8]>,
    target: Target,
) -> Option<Plan> {
    if params.iter().any(|p| matches!(p, ParamKind::Red { .. } | ParamKind::ZeroRed { .. } | ParamKind::OrderedFpRed { .. })) {
        return None;
    }
    let store_count = body
        .iter()
        .filter(|&&i| matches!(*f.inst(i), InstData::Store { .. }))
        .count();
    if store_count < 2 {
        return None;
    }
    let mut an = Analyzer {
        f,
        h,
        in_loop,
        params: &params,
        kinds: FxHashMap::default(),
        max_w: None,
        nvec: 0,
        target: Target { widen_loads: false, ..target },
        uext_only_i32: FxHashMap::default(),
        rev: Vec::new(),
        stride2_loads: Vec::new(),
        splats: SmallVec::new(),
    };
    // Re-classify bound (guaranteed invariant by caller).
    match an.cls(bound, 0)? {
        Kind::Uni { stride: 0, hoist: true, .. } => {}
        _ => return None,
    }
    type RawStore = (Inst, Type, Value, i32, Value);
    let mut pos_of: FxHashMap<Inst, usize> = FxHashMap::default();
    let mut raw_stores: SmallVec<[RawStore; 8]> = SmallVec::new();
    let mut group_g: Option<u32> = None;
    let mut elem_w: Option<u32> = None;
    let max_vec_bits = if target.avx2 { 256 } else { 128 };
    for (pos, &i) in body.iter().enumerate() {
        pos_of.insert(i, pos);
        if let InstData::Store { value, addr, offset, .. } = *f.inst(i) {
            let ty = f.value_type(value);
            Analyzer::shape(ty)?;
            let b = ty.bytes() as i64;
            let Kind::Uni { stride, from_trunc: false, .. } = an.cls(addr, 0)? else { return None };
            if stride <= b || stride % b != 0 {
                return None;
            }
            let g = (stride / b) as u32;
            if !g.is_power_of_two() || g < 2 || g > max_vec_bits / ty.bits() {
                return None;
            }
            match elem_w {
                None => elem_w = Some(ty.bits()),
                Some(w) if w == ty.bits() => {}
                _ => return None,
            }
            match group_g {
                None => group_g = Some(g),
                Some(prev) if prev == g => {}
                _ => return None,
            }
            raw_stores.push((i, ty, f.resolve(addr), offset, f.resolve(value)));
        }
    }
    let w = elem_w?;
    let g = group_g?;
    let b = (w / 8) as i64;
    let stride = (g as i64) * b;
    let g_usize = g as usize;
    if raw_stores.is_empty() || !raw_stores.len().is_multiple_of(g_usize) {
        return None;
    }

    // Partition stores into contiguous groups of `g` elements at offsets `0, B, ..., (g-1)*B`.
    let mut used = vec![false; raw_stores.len()];
    let mut store_groups: Vec<(SmallVec<[Inst; 4]>, Type, TupleVals)> = Vec::new();
    for s0 in 0..raw_stores.len() {
        if used[s0] {
            continue;
        }
        let (_, ty0, a0, o0, _) = raw_stores[s0];
        let mut members: SmallVec<[(i64, usize); 4]> = SmallVec::new();
        members.push((0, s0));
        for s1 in s0 + 1..raw_stores.len() {
            if used[s1] || raw_stores[s1].1 != ty0 {
                continue;
            }
            if let Some(d) = const_addr_diff(f, a0, o0, raw_stores[s1].2, raw_stores[s1].3, None)
                && d % b == 0
                && d.abs() < stride
            {
                members.push((d, s1));
            }
        }
        if members.len() != g_usize {
            return None;
        }
        members.sort_by_key(|&(d, _)| d);
        let base_d = members[0].0;
        for (lane, &(d, _)) in members.iter().enumerate() {
            if d - base_d != (lane as i64) * b {
                return None;
            }
        }
        let mut insts: SmallVec<[Inst; 4]> = SmallVec::new();
        let mut vals: TupleVals = SmallVec::new();
        for &(_, idx) in &members {
            used[idx] = true;
            insts.push(raw_stores[idx].0);
            vals.push(raw_stores[idx].4);
        }
        store_groups.push((insts, ty0, vals));
    }

    // Lockstep isomorphic expression matching across each store group.
    struct Matcher<'a, 'b> {
        f: &'a Function,
        an: &'b mut Analyzer<'a>,
        w: u32,
        g: usize,
        b: i64,
        stride: i64,
        exprs: Vec<GroupExpr>,
        memo: FxHashMap<TupleVals, usize>,
        /// Compare tuples matched as `select` masks are kept separate from
        /// `memo` so a lane mask (`0xFF`) is never reused as a stored value
        /// (or a loaded `0x01` value reused as a `VSelect` mask).
        cond_memo: FxHashMap<TupleVals, usize>,
        load_groups: Vec<SmallVec<[Inst; 4]>>,
    }

    impl<'a, 'b> Matcher<'a, 'b> {
        fn match_val(&mut self, raw: &TupleVals, depth: u32) -> Option<usize> {
            if depth > 32 || raw.len() != self.g {
                return None;
            }
            let vals: TupleVals = raw.iter().map(|&v| self.f.resolve(v)).collect();
            if let Some(&id) = self.memo.get(&vals) {
                return Some(id);
            }
            let ty = self.f.value_type(vals[0]);
            if ty.bits() != self.w || !vals.iter().all(|&v| self.f.value_type(v) == ty) {
                return None;
            }
            let shape = Analyzer::shape(ty)?;
            // Case 1: every lane is a loop-invariant scalar (hoisted & packed in vph).
            let mut all_inv = true;
            for &v in &vals {
                match self.an.cls(v, 0) {
                    Some(Kind::Uni { stride: 0, hoist: true, .. }) => {}
                    _ => {
                        all_inv = false;
                        break;
                    }
                }
            }
            if all_inv {
                let id = self.exprs.len();
                self.exprs.push(GroupExpr::Inv(vals.clone()));
                self.memo.insert(vals, id);
                return Some(id);
            }
            // Case 2: all lanes are single-result instructions defined in the loop.
            let mut insts: SmallVec<[Inst; 4]> = SmallVec::new();
            for &v in &vals {
                let ValueDef::Result(i, 0) = self.f.value_def(v) else { return None };
                if !self.an.in_loop.contains_key(&i) {
                    return None;
                }
                insts.push(i);
            }
            let expr = match *self.f.inst(insts[0]) {
                InstData::Load { ty: lt, flags, addr: a0, offset: o0 } => {
                    if lt != ty || flags.contains(MemFlags::VOLATILE) {
                        return None;
                    }
                    let Kind::Uni { stride: s0, from_trunc: false, .. } = self.an.cls(a0, 0)? else { return None };
                    if s0 != self.stride {
                        return None;
                    }
                    let a0 = self.f.resolve(a0);
                    let mut common_flags = flags;
                    for (lane, &li) in insts.iter().enumerate().skip(1) {
                        let InstData::Load { ty: lt1, flags: f1, addr: a1, offset: o1 } = *self.f.inst(li) else {
                            return None;
                        };
                        if lt1 != ty || f1.contains(MemFlags::VOLATILE) {
                            return None;
                        }
                        let Kind::Uni { stride: s1, from_trunc: false, .. } = self.an.cls(a1, 0)? else { return None };
                        if s1 != self.stride {
                            return None;
                        }
                        if const_addr_diff(self.f, a0, o0, self.f.resolve(a1), o1, None) != Some((lane as i64) * self.b) {
                            return None;
                        }
                        common_flags = common_flags.common(f1);
                    }
                    if !self.load_groups.iter().any(|lg| lg[0] == insts[0]) {
                        self.load_groups.push(insts.clone());
                    }
                    GroupExpr::Load { inst0: insts[0], flags: common_flags }
                }
                InstData::Binary { op, .. } => {
                    vbinary_ok(op, shape, self.an.target)?;
                    let mut lhs_v = TupleVals::new();
                    let mut rhs_v = TupleVals::new();
                    for &bi in &insts {
                        let InstData::Binary { op: op1, args: [x, y] } = *self.f.inst(bi) else { return None };
                        if op1 != op {
                            return None;
                        }
                        lhs_v.push(x);
                        rhs_v.push(y);
                    }
                    let lhs = self.match_val(&lhs_v, depth + 1)?;
                    let rhs = self.match_val(&rhs_v, depth + 1)?;
                    GroupExpr::Binary { op, shape, lhs, rhs }
                }
                InstData::Unary { op, ty: rt, arg: a0 } => {
                    let from = self.f.value_type(a0);
                    if from.bits() != self.w {
                        return None;
                    }
                    match op {
                        UnaryOp::NonNull => {}
                        UnaryOp::Bitcast if from.bits() == rt.bits() => {}
                        _ => {
                            vunary_shape(op, from, rt)?;
                        }
                    }
                    let mut args = TupleVals::new();
                    for &ui in &insts {
                        let InstData::Unary { op: op1, ty: rt1, arg: a1 } = *self.f.inst(ui) else { return None };
                        if op1 != op || rt1 != rt || self.f.value_type(a1) != from {
                            return None;
                        }
                        args.push(a1);
                    }
                    let arg = self.match_val(&args, depth + 1)?;
                    GroupExpr::Unary { op, shape, arg }
                }
                InstData::Select { .. } => {
                    let mut c_v = TupleVals::new();
                    let mut a_v = TupleVals::new();
                    let mut b_v = TupleVals::new();
                    for &si in &insts {
                        let InstData::Select { cond, args: [x, y] } = *self.f.inst(si) else { return None };
                        c_v.push(cond);
                        a_v.push(x);
                        b_v.push(y);
                    }
                    let cond = self.match_cond(&c_v, depth + 1)?;
                    let a = self.match_val(&a_v, depth + 1)?;
                    let b = self.match_val(&b_v, depth + 1)?;
                    GroupExpr::Select { cond, a, b }
                }
                _ => return None,
            };
            let id = self.exprs.len();
            self.exprs.push(expr);
            self.memo.insert(vals, id);
            Some(id)
        }

        fn match_cond(&mut self, raw: &TupleVals, depth: u32) -> Option<usize> {
            if depth > 32 || raw.len() != self.g {
                return None;
            }
            let vals: TupleVals = raw.iter().map(|&v| self.f.resolve(v)).collect();
            if let Some(&id) = self.cond_memo.get(&vals) {
                return Some(id);
            }
            let mut insts: SmallVec<[Inst; 4]> = SmallVec::new();
            for &v in &vals {
                let ValueDef::Result(i, 0) = self.f.value_def(v) else { return None };
                if !self.an.in_loop.contains_key(&i) {
                    return None;
                }
                insts.push(i);
            }
            let expr = match *self.f.inst(insts[0]) {
                InstData::Icmp { cc, args: [x0, _] } => {
                    let ot = self.f.value_type(x0);
                    if ot.bits() != self.w {
                        return None;
                    }
                    let shape = Analyzer::shape(ot)?;
                    let mut lhs_v = TupleVals::new();
                    let mut rhs_v = TupleVals::new();
                    for &ci in &insts {
                        let InstData::Icmp { cc: cc1, args: [x, y] } = *self.f.inst(ci) else { return None };
                        if cc1 != cc || self.f.value_type(x) != ot {
                            return None;
                        }
                        lhs_v.push(x);
                        rhs_v.push(y);
                    }
                    let lhs = self.match_val(&lhs_v, depth + 1)?;
                    let rhs = self.match_val(&rhs_v, depth + 1)?;
                    GroupExpr::Icmp { cc, shape, lhs, rhs }
                }
                InstData::Fcmp { cc, args: [x0, _] } => {
                    let ot = self.f.value_type(x0);
                    if ot.bits() != self.w {
                        return None;
                    }
                    let shape = Analyzer::shape(ot)?;
                    let mut lhs_v = TupleVals::new();
                    let mut rhs_v = TupleVals::new();
                    for &ci in &insts {
                        let InstData::Fcmp { cc: cc1, args: [x, y] } = *self.f.inst(ci) else { return None };
                        if cc1 != cc || self.f.value_type(x) != ot {
                            return None;
                        }
                        lhs_v.push(x);
                        rhs_v.push(y);
                    }
                    let lhs = self.match_val(&lhs_v, depth + 1)?;
                    let rhs = self.match_val(&rhs_v, depth + 1)?;
                    GroupExpr::Fcmp { cc, shape, lhs, rhs }
                }
                _ => return None,
            };
            let id = self.exprs.len();
            self.exprs.push(expr);
            self.cond_memo.insert(vals, id);
            Some(id)
        }
    }

    let mut matcher = Matcher {
        f,
        an: &mut an,
        w,
        g: g_usize,
        b,
        stride,
        exprs: Vec::new(),
        memo: FxHashMap::default(),
        cond_memo: FxHashMap::default(),
        load_groups: Vec::new(),
    };
    let mut gstores: Vec<GroupStore> = Vec::with_capacity(store_groups.len());
    for (sinsts, _, vals) in &store_groups {
        let val = matcher.match_val(vals, 0)?;
        let &InstData::Store { flags, .. } = f.inst(sinsts[0]) else { unreachable!() };
        let flags = sinsts[1..].iter().fold(flags, |common, &i| {
            let &InstData::Store { flags, .. } = f.inst(i) else { unreachable!() };
            common.common(flags)
        });
        gstores.push(GroupStore { inst0: sinsts[0], flags, val });
    }
    let exprs = matcher.exprs;
    let load_groups = matcher.load_groups;

    // Side guards (same as unit-stride).
    let mut guards: Vec<SideGuard> = Vec::with_capacity(sides.len());
    for &(t, next) in &sides {
        guards.push(side_guard(f, &mut an, t, next)?);
    }
    let mut seen = FxHashMap::default();
    let guard_values = guards.iter().flat_map(|g| match *g {
        SideGuard::Truth { v, .. } | SideGuard::Cases { v, .. } => [v, v],
        SideGuard::Range { x, l, .. } => [x, l.unwrap_or(x)],
        SideGuard::TailUle { lo, hi } => [lo, hi],
    });
    if !guard_values.into_iter().all(|v| speculatable(f, &after_h, v, &mut seen)) {
        return None;
    }

    let ParamKind::Ind { step } = params[iv] else { unreachable!() };
    let const_t = constant_trip_count(f, &entries, iv, step, bound, cc);
    let vec_bits = if target.avx2
        && avx2_v256_grouped_ok(&exprs, w)
        && const_t.is_none_or(|t| t >= ((256 / w) / g) as u64)
    {
        256
    } else if g <= 128 / w {
        128
    } else {
        return None;
    };
    let exprs: Vec<GroupExpr> = if vec_bits == 256 {
        exprs
            .into_iter()
            .map(|e| match e {
                GroupExpr::Binary { op, shape, lhs, rhs } => GroupExpr::Binary { op, shape: shape.wider().unwrap(), lhs, rhs },
                GroupExpr::Unary { op, shape, arg } => GroupExpr::Unary { op, shape: shape.wider().unwrap(), arg },
                GroupExpr::Icmp { cc, shape, lhs, rhs } => GroupExpr::Icmp { cc, shape: shape.wider().unwrap(), lhs, rhs },
                GroupExpr::Fcmp { cc, shape, lhs, rhs } => GroupExpr::Fcmp { cc, shape: shape.wider().unwrap(), lhs, rhs },
                other => other,
            })
            .collect()
    } else {
        exprs
    };
    let vec_bytes = vec_bits / 8;
    let mut uf = if vec_bits == 256 {
        if exprs.len() <= 12 { 2 } else { 1 }
    } else if exprs.len() <= MAX_VEC_FOR_UF2 {
        2
    } else {
        1
    };
    if let Some(t) = const_t {
        let vf = (vec_bits / w) / g;
        while uf > 1 && (vf as u64) * (uf as u64) > t {
            uf /= 2;
        }
    }
    // The second vector part of a grouped access is at `offset + vec_bytes`.
    let last = vec_bytes as i32 * (uf as i32 - 1);
    let group_insts = store_groups.iter().map(|(s, _, _)| s[0]).chain(load_groups.iter().map(|l| l[0]));
    for i in group_insts {
        let offset = match *f.inst(i) {
            InstData::Load { offset, .. } | InstData::Store { offset, .. } => offset,
            _ => unreachable!(),
        };
        offset.checked_add(last)?;
    }
    let min_len = vec_bytes as u64 * uf as u64;
    let entry_args: Option<SmallVec<[Value; 8]>> = match entries[..] {
        [(t, e)] => Some(f.list(edge(f, t, e as usize).args).iter().map(|&v| f.resolve(v)).collect()),
        _ => None,
    };
    prune_dominated_guards(f, &mut guards, h, entry_args.as_deref());

    // Runtime & static overlap checks across grouped accesses.
    type GroupAccess = (Inst, bool, SmallVec<[Inst; 4]>, (Value, i32), crate::alias::Loc);
    let mut group_accesses: SmallVec<[GroupAccess; 8]> = SmallVec::new();
    for (sinsts, _, _) in &store_groups {
        let InstData::Store { addr, offset, .. } = *f.inst(sinsts[0]) else { unreachable!() };
        let addr = f.resolve(addr);
        group_accesses.push((sinsts[0], true, sinsts.clone(), (addr, offset), loc(f, addr, offset as i64, u64::MAX)));
    }
    for linsts in &load_groups {
        let InstData::Load { addr, offset, .. } = *f.inst(linsts[0]) else { unreachable!() };
        let addr = f.resolve(addr);
        group_accesses.push((linsts[0], false, linsts.clone(), (addr, offset), loc(f, addr, offset as i64, u64::MAX)));
    }

    let mut checks: Vec<(Inst, Inst)> = Vec::new();
    let mut alias: Option<(AliasInfo, Option<Vec<Root>>)> = None;
    for (si, (s, st, sinsts, sa, sl)) in group_accesses.iter().enumerate() {
        if !*st {
            continue;
        }
        for (ai, (a, ast, ainsts, aa, al)) in group_accesses.iter().enumerate() {
            if ai == si || (*ast && ai < si) {
                continue;
            }
            if let Some(diff) = const_addr_diff(f, sa.0, sa.1, aa.0, aa.1, entry_args.as_deref().map(|e| (h, e))) {
                if diff == 0 {
                    // Two store groups writing the same address, or a load reading
                    // a lane AFTER the store wrote it: reject.
                    if *ast {
                        return None;
                    }
                    for lane in 0..g_usize {
                        if pos_of[&ainsts[lane]] >= pos_of[&sinsts[lane]] {
                            return None;
                        }
                    }
                    continue;
                }
                if diff.unsigned_abs() < min_len {
                    return None;
                }
            }
            let distinct = match (sl.base, al.base) {
                (Base::Slot(x), Base::Slot(y)) => x != y,
                (Base::Sym(x), Base::Sym(y)) => x != y,
                (Base::Slot(_), Base::Sym(_)) | (Base::Sym(_), Base::Slot(_)) => true,
                _ => false,
            };
            let mut apart = || {
                let (alias, roots) = alias.get_or_insert_with(|| (AliasInfo::compute(f), noalias_roots(f, cfg)));
                [sl.base, al.base].iter().all(|b| match *b {
                    Base::Val(v) => roots.as_ref().is_some_and(|r| r[v.index()].proven()),
                    _ => true,
                }) && !alias.may_alias(sl, al)
            };
            if distinct || (!f.noalias_args.is_empty() && apart()) {
                continue;
            }
            checks.push((*s, *a));
            if checks.len() > MAX_CHECKS {
                return None;
            }
        }
    }
    for &(s, a) in &checks {
        for i in [s, a] {
            let (InstData::Load { addr, .. } | InstData::Store { addr, .. }) = *f.inst(i) else { unreachable!() };
            if !speculatable(f, &after_h, addr, &mut seen) {
                return None;
            }
        }
    }

    let kinds = an.kinds;
    let in_loop = an.in_loop;
    let widen = vec![None; params.len()];
    let plan = Plan {
        h,
        entries,
        params,
        iv,
        bound,
        cc,
        kinds,
        body,
        in_loop,
        checks,
        vec_bits,
        w,
        group: g,
        uf,
        part_major: false,
        rev: Vec::new(),
        stride2_pairs: Vec::new(),
        stride2_map: FxHashMap::default(),
        stride2_store_pairs: Vec::new(),
        stride2_store_map: FxHashMap::default(),
        guards,
        grouped: Some(GroupPlan { exprs, stores: gstores }),
        exit: None,
        liveouts: SmallVec::new(),
        widen,
        psadbw_widen: false,
        x86_64: false,
    };
    if f.ptr_32 {
        for i in plan.wasm_footprint_accesses(f) {
            let (InstData::Load { addr, .. } | InstData::Store { addr, .. }) = *f.inst(i) else { unreachable!() };
            if !speculatable(f, &after_h, addr, &mut seen) {
                return None;
            }
        }
        if !wasm_plan_ok(f, &plan) {
            return None;
        }
    }
    Some(plan)
}

// ---------------------------------------------------------------- transform

struct VecRamp {
    param: Value,
    init: Value,
    shape: VecShape,
    ty: Type,
    stride: i64,
    parts: [Option<Value>; MAX_UF],
}

/// Cap on carried vector induction ramps per vector loop (register-pressure guard).
const MAX_VEC_RAMPS: usize = 4;

struct Emitter<'p> {
    plan: &'p Plan,
    /// Parts of this vector loop (the plan's, or 1 in the loop after a wide one).
    uf: u32,
    /// Vector loop header block (for appending carried vector-ramp parameters).
    vb: Block,
    /// Header params' values in the guard block.
    gparams: Vec<Value>,
    /// Vector loop params for inductions (by header param index).
    vparams: Vec<Value>,
    g_insts: Vec<Inst>,
    vph_insts: Vec<Inst>,
    vb_insts: Vec<Inst>,
    /// Scalar clones: in the guard block, in the vector loop.
    uni_g: FxHashMap<Value, Value>,
    uni_v: FxHashMap<Value, Value>,
    /// Hoisted scalars and splats (vector preheader).
    uni_h: FxHashMap<Value, Value>,
    /// Scalar clones evaluated at vector-preheader entry using `gparams` for `Ind`/`Same`.
    uni_vph: FxHashMap<Value, Value>,
    splat_h: FxHashMap<Value, Value>,
    /// Per-part vector values.
    vecs: FxHashMap<Value, [Value; MAX_UF]>,
    /// Cached `(even, odd)` per-part vectors for each [`Stride2Pair`].
    stride2_vecs: FxHashMap<usize, ([Value; MAX_UF], [Value; MAX_UF])>,
    /// Cached `Kind::Mask` -> `i8` 0/1 vector conversions, by `(mask_val, part)`.
    mask_as_bool: FxHashMap<(Value, u32), Value>,
    /// 128-bit constants of the vector preheader, by their bits.
    vconsts: FxHashMap<u128, Value>,
    /// 256-bit constants of the vector preheader, by `(lo, hi)`.
    vconsts256: FxHashMap<(u128, u128), Value>,
    /// Lane-step constants `[0, s, 2s, ..] + part offset`, by (stride bits, ty, part).
    steps: FxHashMap<(i64, Type, u32), Value>,
    /// Carried vector linear induction ramps in deterministic insertion order (Wave 29.4).
    ramps: Vec<VecRamp>,
    ramp_idx: FxHashMap<Value, usize>,
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum Ctx {
    Guard,
    Hoist,
    Body,
}

fn push(f: &mut Function, out: &mut Vec<Inst>, d: InstData, ty: Type) -> Value {
    let (i, v) = make1(f, d, ty);
    out.push(i);
    v
}

fn konst(f: &mut Function, out: &mut Vec<Inst>, ty: Type, bits: u128) -> Value {
    let (i, v) = make_const(f, ty, bits).expect("scalar constant");
    out.push(i);
    v
}

impl Emitter<'_> {
    fn out(&mut self, cx: Ctx) -> &mut Vec<Inst> {
        match cx {
            Ctx::Guard => &mut self.g_insts,
            Ctx::Hoist => &mut self.vph_insts,
            Ctx::Body => &mut self.vb_insts,
        }
    }

    /// Scalar value of `v` (lane 0 in the vector loop) in context `cx`.
    fn uni(&mut self, f: &mut Function, v: Value, cx: Ctx) -> Value {
        let v = f.resolve(v);
        let kind = self.plan.kinds.get(&v).copied();
        let h = self.plan.h;
        match f.values[v.index()].def {
            ValueDef::Param(b, i) if b == h => {
                let i = i as usize;
                return match (cx, self.plan.params[i]) {
                    (Ctx::Guard, _) | (_, ParamKind::Same) => self.gparams[i],
                    (Ctx::Body, ParamKind::Ind { .. }) => self.vparams[i],
                    _ => unreachable!("induction param needed outside the vector loop"),
                };
            }
            ValueDef::Result(i, _) if self.plan.in_loop.contains_key(&i) => {
                // In-loop instruction: clone below.
            }
            _ => return v,
        }
        // Hoistable values go to the vector preheader when needed in the body.
        let hoist = matches!(kind, Some(Kind::Uni { hoist: true, .. }));
        let cx = if cx == Ctx::Body && hoist { Ctx::Hoist } else { cx };
        let memo = match cx {
            Ctx::Guard => &self.uni_g,
            Ctx::Hoist => &self.uni_h,
            Ctx::Body => &self.uni_v,
        };
        if let Some(&r) = memo.get(&v) {
            return r;
        }
        let ValueDef::Result(i, r) = f.value_def(v) else { unreachable!() };
        let args = f.inst_args(i);
        let mapped: SmallVec<[Value; 4]> = args.iter().map(|&a| self.uni(f, a, cx)).collect();
        // The copy is rewritten in place below: it owns its operand lists.
        let d = f.copy_inst_data(*f.inst(i));
        // All results: the flag of an overflow check is its second result.
        let olds: SmallVec<[Value; 2]> = f.inst_results(i).collect();
        let tys: SmallVec<[Type; 2]> = olds.iter().map(|&o| f.value_type(o)).collect();
        let ni = f.make_inst(d, &tys);
        let mut k = 0;
        f.map_args(ni, |_| {
            k += 1;
            mapped[k - 1]
        });
        self.out(cx).push(ni);
        for (n, &o) in olds.iter().enumerate() {
            let nv = f.result(ni, n);
            match cx {
                Ctx::Guard => self.uni_g.insert(o, nv),
                Ctx::Hoist => self.uni_h.insert(o, nv),
                Ctx::Body => self.uni_v.insert(o, nv),
            };
        }
        f.result(ni, r as usize)
    }

    /// Clones a pure in-loop affine value `v` into `vph_insts` evaluated at
    /// iteration 0 of this vector loop (substituting header `Ind`/`Same` params
    /// with `self.gparams`, which hold the exact incoming entry values for both
    /// wide and cleanup loops; Lean Wave 29 T22, T26, T28).
    fn uni_vph_entry(&mut self, f: &mut Function, v: Value) -> Value {
        let v = f.resolve(v);
        let h = self.plan.h;
        match f.values[v.index()].def {
            ValueDef::Param(b, i) if b == h => {
                debug_assert!(matches!(self.plan.params[i as usize], ParamKind::Ind { .. } | ParamKind::Same));
                return self.gparams[i as usize];
            }
            ValueDef::Result(i, _) if self.plan.in_loop.contains_key(&i) => {}
            _ => return v,
        }
        if let Some(&r) = self.uni_vph.get(&v) {
            return r;
        }
        let ValueDef::Result(i, r) = f.value_def(v) else { unreachable!() };
        let args = f.inst_args(i);
        let mapped: SmallVec<[Value; 4]> = args.iter().map(|&a| self.uni_vph_entry(f, a)).collect();
        // The copy is rewritten in place below: it owns its operand lists.
        let d = f.copy_inst_data(*f.inst(i));
        let olds: SmallVec<[Value; 2]> = f.inst_results(i).collect();
        let tys: SmallVec<[Type; 2]> = olds.iter().map(|&o| f.value_type(o)).collect();
        let ni = f.make_inst(d, &tys);
        let mut k = 0;
        f.map_args(ni, |_| {
            k += 1;
            mapped[k - 1]
        });
        self.vph_insts.push(ni);
        for (n, &o) in olds.iter().enumerate() {
            self.uni_vph.insert(o, f.result(ni, n));
        }
        f.result(ni, r as usize)
    }

    /// Returns the lane-step constant `[0, s, 2s, ..] + u * VF * s` in `vph_insts`.
    fn step_const(&mut self, f: &mut Function, shape: VecShape, ty: Type, stride: i64, u: u32) -> Value {
        let vf = self.plan.vf();
        let vty = shape.vec_type();
        let key = (stride, ty, u);
        if let Some(&c) = self.steps.get(&key) {
            return c;
        }
        let half = shape.half();
        let half_lanes = half.lanes();
        let mut lo = 0u128;
        let mut hi = 0u128;
        for k in 0..vf {
            let lane = (stride as i128).wrapping_mul((u * vf + k) as i128) as u128;
            if k < half_lanes {
                lo = crate::fold::set_lane(half, lo, k, lane);
            } else {
                hi = crate::fold::set_lane(half, hi, k - half_lanes, lane);
            }
        }
        let c = self.vconst_of(f, vty, lo, hi);
        self.steps.insert(key, c);
        c
    }

    /// Vector value of `v` for part `u` (in the vector loop).
    fn vec(&mut self, f: &mut Function, v: Value, u: u32) -> Value {
        let v = f.resolve(v);
        if let Some(p) = self.vecs.get(&v) {
            let raw = p[u as usize];
            if let Some(&Kind::Mask(mw)) = self.plan.kinds.get(&v) {
                if let Some(&b) = self.mask_as_bool.get(&(v, u)) {
                    return b;
                }
                let cmp_ty = Type::int(mw).unwrap();
                let b = self.emit_mask_as_bool(f, raw, cmp_ty, Type::I8);
                self.mask_as_bool.insert((v, u), b);
                return b;
            }
            return raw;
        }
        let ty = f.value_type(v);
        let shape = self.plan.shape_for(ty);
        let vty = shape.vec_type();
        let (stride, hoist) = match self.plan.kinds.get(&v) {
            Some(&Kind::Uni { stride, hoist, .. }) => (stride, hoist),
            None => (0, true),
            Some(k) => unreachable!("vector value {v} not emitted ({k:?})"),
        };
        if stride == 0 && hoist {
            if let Some(&s) = self.splat_h.get(&v) {
                return s;
            }
            let s = if let Some((_, bits)) = const_of(f, v) {
                self.vsplat_const(f, shape, bits)
            } else {
                let x = self.uni(f, v, Ctx::Hoist);
                push(f, &mut self.vph_insts, InstData::Splat { shape, arg: x }, vty)
            };
            self.splat_h.insert(v, s);
            return s;
        }
        // Wave 29.4 (Lean T20–T29): lift full-width pure integer affine `Kind::Uni { stride != 0 }`
        // into a carried vector linear induction ramp (`vph` init + single vector add per iter),
        // eliminating per-iteration scalar `imul` + GPR->SIMD `splat` crossings across all 3 ISAs.
        let vf = self.plan.vf();
        if stride != 0 && ty.is_int() && shape.lanes() == vf {
            let ridx = if let Some(&idx) = self.ramp_idx.get(&v) {
                Some(idx)
            } else if self.ramps.len() < MAX_VEC_RAMPS
                && speculatable(f, &self.plan.in_loop, v, &mut FxHashMap::default())
            {
                let x0 = self.uni_vph_entry(f, v);
                let s0 = push(f, &mut self.vph_insts, InstData::Splat { shape, arg: x0 }, vty);
                let st0 = self.step_const(f, shape, ty, stride, 0);
                let init = push(f, &mut self.vph_insts, InstData::VBinary { op: BinaryOp::Iadd, shape, args: [s0, st0] }, vty);
                let param = f.append_block_param(self.vb, vty);
                let mut parts = [None; MAX_UF];
                parts[0] = Some(param);
                let idx = self.ramps.len();
                self.ramps.push(VecRamp { param, init, shape, ty, stride, parts });
                self.ramp_idx.insert(v, idx);
                Some(idx)
            } else {
                None
            };
            if let Some(idx) = ridx {
                if let Some(cached) = self.ramps[idx].parts[u as usize] {
                    return cached;
                }
                let param = self.ramps[idx].param;
                let off_bits = mask(ty, (stride as i128).wrapping_mul((u * vf) as i128) as u128);
                let val = if off_bits == 0 {
                    param
                } else {
                    let sv = self.vsplat_const(f, shape, off_bits);
                    push(f, &mut self.vb_insts, InstData::VBinary { op: BinaryOp::Iadd, shape, args: [param, sv] }, vty)
                };
                self.ramps[idx].parts[u as usize] = Some(val);
                return val;
            }
        }
        // Fallback: lane k of part u = lane0 + (u * VF + k) * stride.
        let x = self.uni(f, v, Ctx::Body);
        let s = push(f, &mut self.vb_insts, InstData::Splat { shape, arg: x }, vty);
        if stride == 0 {
            return s;
        }
        let st = self.step_const(f, shape, ty, stride, u);
        push(f, &mut self.vb_insts, InstData::VBinary { op: BinaryOp::Iadd, shape, args: [s, st] }, vty)
    }

    /// A 128-bit constant of the vector preheader.
    fn vconst(&mut self, f: &mut Function, bits: u128) -> Value {
        if let Some(&c) = self.vconsts.get(&bits) {
            return c;
        }
        let (i, c) = make_vconst(f, bits);
        self.vph_insts.push(i);
        self.vconsts.insert(bits, c);
        c
    }

    /// A 128-bit or 256-bit constant of the vector preheader.
    fn vconst_of(&mut self, f: &mut Function, vty: Type, lo: u128, hi: u128) -> Value {
        if vty == Type::V128 {
            return self.vconst(f, lo);
        }
        if let Some(&c) = self.vconsts256.get(&(lo, hi)) {
            return c;
        }
        let vlo = self.vconst(f, lo);
        let vhi = self.vconst(f, hi);
        let c = push(f, &mut self.vph_insts, InstData::VConcat { args: [vlo, vhi] }, Type::V256);
        self.vconsts256.insert((lo, hi), c);
        c
    }

    /// Constant vector of `shape` with every lane set to `lane_bits`.
    fn vsplat_const(&mut self, f: &mut Function, shape: VecShape, lane_bits: u128) -> Value {
        let lo = crate::fold::vsplat(shape.half(), lane_bits);
        self.vconst_of(f, shape.vec_type(), lo, lo)
    }

    /// Loads `count` contiguous elements of type `ty` (`count * ty.bits()` in
    /// `{16, 32, 64, 128, 256}`) without reading past the accessed range.
    fn emit_load_lanes(&mut self, f: &mut Function, ty: Type, flags: MemFlags, addr: Value, offset: i32, count: u32) -> Value {
        match count * ty.bits() {
            256 => push(f, &mut self.vb_insts, InstData::Load { ty: Type::V256, flags, addr, offset }, Type::V256),
            128 => push(f, &mut self.vb_insts, InstData::Load { ty: Type::V128, flags, addr, offset }, Type::V128),
            64 => {
                let x = push(f, &mut self.vb_insts, InstData::Load { ty: Type::I64, flags, addr, offset }, Type::I64);
                let z = self.vconst(f, 0);
                push(f, &mut self.vb_insts, InstData::InsertLane { shape: VecShape::I64x2, lane: 0, args: [z, x] }, Type::V128)
            }
            32 => {
                let x = push(f, &mut self.vb_insts, InstData::Load { ty: Type::I32, flags, addr, offset }, Type::I32);
                let z = self.vconst(f, 0);
                push(f, &mut self.vb_insts, InstData::InsertLane { shape: VecShape::I32x4, lane: 0, args: [z, x] }, Type::V128)
            }
            16 => {
                let x = push(f, &mut self.vb_insts, InstData::Load { ty: Type::I16, flags, addr, offset }, Type::I16);
                let z = self.vconst(f, 0);
                push(f, &mut self.vb_insts, InstData::InsertLane { shape: VecShape::I16x8, lane: 0, args: [z, x] }, Type::V128)
            }
            bits => unreachable!("unexpected load lane width {bits}"),
        }
    }

    /// Stores `bits` bits (`{16, 32, 64, 128, 256}`) of `v` without writing
    /// past the accessed range.
    fn emit_store_lanes(&mut self, f: &mut Function, flags: MemFlags, v: Value, addr: Value, offset: i32, bits: u32) {
        let val = match bits {
            256 | 128 => v,
            64 => push(f, &mut self.vb_insts, InstData::ExtractLane { shape: VecShape::I64x2, lane: 0, arg: v }, Type::I64),
            32 => push(f, &mut self.vb_insts, InstData::ExtractLane { shape: VecShape::I32x4, lane: 0, arg: v }, Type::I32),
            16 => push(f, &mut self.vb_insts, InstData::ExtractLane { shape: VecShape::I16x8, lane: 0, arg: v }, Type::I16),
            bits => unreachable!("unexpected store lane width {bits}"),
        };
        let si = f.make_inst(InstData::Store { flags, value: val, addr, offset }, &[]);
        self.vb_insts.push(si);
    }

    /// Widens `lanes` of width `from_b` bytes inside `v128` into a `V128` of
    /// lanes of type `to` (`lanes.len() * to.bytes() <= 16`).
    fn emit_widen_128_chunk(
        &mut self,
        f: &mut Function,
        v128: Value,
        lanes: std::ops::Range<u32>,
        from_b: u32,
        to: Type,
        signed: bool,
    ) -> Value {
        let to_b = to.bytes();
        let zero = self.vconst(f, 0);
        if !signed {
            let mut idx = [16u8; 16];
            for (k, lane) in lanes.enumerate() {
                for b in 0..from_b {
                    idx[(k as u32 * to_b + b) as usize] = (lane * from_b + b) as u8;
                }
            }
            return push(f, &mut self.vb_insts, InstData::Shuffle { args: [v128, zero], idx }, Type::V128);
        }
        let to_shape = VecShape::from_lane(to).unwrap();
        if to.bits() <= 32 && !f.ptr_32 {
            // Place each narrow lane at the MSB bytes of its destination lane, then arithmetic shift right.
            let mut idx = [16u8; 16];
            let hi_off = to_b - from_b;
            for (k, lane) in lanes.enumerate() {
                for b in 0..from_b {
                    idx[(k as u32 * to_b + hi_off + b) as usize] = (lane * from_b + b) as u8;
                }
            }
            let shifted = push(f, &mut self.vb_insts, InstData::Shuffle { args: [v128, zero], idx }, Type::V128);
            let amt = self.vconst(f, crate::fold::vsplat(to_shape, (to.bits() - from_b * 8) as u128));
            push(f, &mut self.vb_insts, InstData::VBinary { op: BinaryOp::Sshr, shape: to_shape, args: [shifted, amt] }, Type::V128)
        } else {
            // Sign-extend without 64-bit arithmetic right shift or wasm32 shifts:
            // `(zext(x) ^ sign_bit) - sign_bit`.
            let uext = self.emit_widen_128_chunk(f, v128, lanes, from_b, to, false);
            let sign_bit = self.vconst(f, crate::fold::vsplat(to_shape, 1u128 << (from_b * 8 - 1)));
            let flipped = push(f, &mut self.vb_insts, InstData::VBinary { op: BinaryOp::Bxor, shape: to_shape, args: [uext, sign_bit] }, Type::V128);
            push(f, &mut self.vb_insts, InstData::VBinary { op: BinaryOp::Isub, shape: to_shape, args: [flipped, sign_bit] }, Type::V128)
        }
    }

    /// Widens `self.plan.vf()` integer lanes from `from` to `to` (`from.bits() < to.bits()`).
    fn emit_widen_int(&mut self, f: &mut Function, v: Value, from: Type, to: Type, signed: bool) -> Value {
        let vf = self.plan.vf();
        let from_b = from.bytes();
        if vf * to.bits() <= 128 {
            self.emit_widen_128_chunk(f, v, 0..vf, from_b, to, signed)
        } else {
            let half = vf / 2;
            let lo = self.emit_widen_128_chunk(f, v, 0..half, from_b, to, signed);
            let hi = self.emit_widen_128_chunk(f, v, half..vf, from_b, to, signed);
            push(f, &mut self.vb_insts, InstData::VConcat { args: [lo, hi] }, Type::V256)
        }
    }

    /// Narrows `self.plan.vf()` integer lanes from `from` to `to` (`to.bits() < from.bits()`).
    fn emit_trunc_int(&mut self, f: &mut Function, v: Value, from: Type, to: Type) -> Value {
        let vf = self.plan.vf();
        let from_b = from.bytes();
        let to_b = to.bytes();
        if vf * from.bits() <= 128 {
            let zero = self.vconst(f, 0);
            let mut idx = [16u8; 16];
            for k in 0..vf {
                for b in 0..to_b {
                    idx[(k * to_b + b) as usize] = (k * from_b + b) as u8;
                }
            }
            push(f, &mut self.vb_insts, InstData::Shuffle { args: [v, zero], idx }, Type::V128)
        } else {
            let lo = push(f, &mut self.vb_insts, InstData::VHalf { hi: false, arg: v }, Type::V128);
            let hi = push(f, &mut self.vb_insts, InstData::VHalf { hi: true, arg: v }, Type::V128);
            let half = vf / 2;
            let mut idx = [0u8; 16];
            for k in 0..half {
                for b in 0..to_b {
                    idx[(k * to_b + b) as usize] = (k * from_b + b) as u8;
                    idx[((half + k) * to_b + b) as usize] = (16 + k * from_b + b) as u8;
                }
            }
            push(f, &mut self.vb_insts, InstData::Shuffle { args: [lo, hi], idx }, Type::V128)
        }
    }

    /// Resizes `self.plan.vf()` integer lanes from `from` to `to`.
    fn emit_resize_int(&mut self, f: &mut Function, v: Value, from: Type, to: Type, signed: bool) -> Value {
        match from.bits().cmp(&to.bits()) {
            std::cmp::Ordering::Equal => v,
            std::cmp::Ordering::Less => self.emit_widen_int(f, v, from, to, signed),
            std::cmp::Ordering::Greater => self.emit_trunc_int(f, v, from, to),
        }
    }

    /// Converts a `Kind::Mask` (0 or -1 lanes at width `cmp_ty.bits()`) to 0/1 lanes of `dst_ty`.
    fn emit_mask_as_bool(&mut self, f: &mut Function, m: Value, cmp_ty: Type, dst_ty: Type) -> Value {
        let cmp_int = Type::int(cmp_ty.bits()).unwrap();
        let cmp_shape = self.plan.shape_for(cmp_int);
        let ones = self.vsplat_const(f, cmp_shape, 1);
        let b01 = push(
            f,
            &mut self.vb_insts,
            InstData::VBinary { op: BinaryOp::Band, shape: cmp_shape, args: [m, ones] },
            cmp_shape.vec_type(),
        );
        self.emit_resize_int(f, b01, cmp_int, dst_ty, false)
    }

    /// Produces an all-0s/all-1s lane mask matching `dst_ty`'s lane width for `Select { cond, .. }`.
    fn emit_mask_for_select(&mut self, f: &mut Function, cond: Value, dst_ty: Type, u: u32) -> Value {
        let cond = f.resolve(cond);
        let dst_int = Type::int(dst_ty.bits()).unwrap();
        if let Some(&Kind::Mask(mw)) = self.plan.kinds.get(&cond) {
            let m = self.vecs[&cond][u as usize];
            let cmp_int = Type::int(mw).unwrap();
            self.emit_resize_int(f, m, cmp_int, dst_int, true)
        } else {
            let vc = self.vec(f, cond, u);
            let ct = f.value_type(cond);
            let cshape = self.plan.shape_for(ct);
            let zero = self.vsplat_const(f, cshape, 0);
            let m = push(
                f,
                &mut self.vb_insts,
                InstData::VIcmp { cc: IntCC::Ne, shape: cshape, args: [vc, zero] },
                cshape.vec_type(),
            );
            self.emit_resize_int(f, m, ct, dst_int, true)
        }
    }

    /// Emits and caches the shared deinterleaved `(even, odd)` vectors for `Stride2Pair` `pair_idx`.
    fn emit_stride2_pair(&mut self, f: &mut Function, pair_idx: usize, range: std::ops::Range<u32>) -> ([Value; MAX_UF], [Value; MAX_UF]) {
        if let Some(&cached) = self.stride2_vecs.get(&pair_idx) {
            return cached;
        }
        let pair = &self.plan.stride2_pairs[pair_idx];
        let InstData::Load { ty: lt, addr, offset, .. } = *f.inst(pair.even) else { unreachable!() };
        let flags = pair.flags.widened();
        let a = self.uni(f, addr, Ctx::Body);
        let vf = self.plan.vf();
        let lb = lt.bytes();
        let load_bits = 2 * vf * lt.bits();
        let load_bytes = (load_bits / 8) as i32;
        let mut evens = [Value::INVALID; MAX_UF];
        let mut odds = [Value::INVALID; MAX_UF];
        for u in range {
            let base_off = offset + load_bytes * u as i32;
            let (ev, od) = if load_bits <= 128 {
                let raw = self.emit_load_lanes(f, lt, flags, a, base_off, 2 * vf);
                let zero = self.vconst(f, 0);
                let mut idx_e = [16u8; 16];
                let mut idx_o = [16u8; 16];
                for k in 0..vf {
                    for b in 0..lb {
                        idx_e[(k * lb + b) as usize] = (2 * k * lb + b) as u8;
                        idx_o[(k * lb + b) as usize] = ((2 * k + 1) * lb + b) as u8;
                    }
                }
                let ev = push(f, &mut self.vb_insts, InstData::Shuffle { args: [raw, zero], idx: idx_e }, Type::V128);
                let od = push(f, &mut self.vb_insts, InstData::Shuffle { args: [raw, zero], idx: idx_o }, Type::V128);
                (ev, od)
            } else if load_bits == 256 {
                let raw0 = push(f, &mut self.vb_insts, InstData::Load { ty: Type::V128, flags, addr: a, offset: base_off }, Type::V128);
                let raw1 = push(f, &mut self.vb_insts, InstData::Load { ty: Type::V128, flags, addr: a, offset: base_off + 16 }, Type::V128);
                let half = vf / 2;
                let mut idx_e = [0u8; 16];
                let mut idx_o = [0u8; 16];
                for k in 0..half {
                    for b in 0..lb {
                        idx_e[(k * lb + b) as usize] = (2 * k * lb + b) as u8;
                        idx_e[((half + k) * lb + b) as usize] = (16 + 2 * k * lb + b) as u8;
                        idx_o[(k * lb + b) as usize] = ((2 * k + 1) * lb + b) as u8;
                        idx_o[((half + k) * lb + b) as usize] = (16 + (2 * k + 1) * lb + b) as u8;
                    }
                }
                let ev = push(f, &mut self.vb_insts, InstData::Shuffle { args: [raw0, raw1], idx: idx_e }, Type::V128);
                let od = push(f, &mut self.vb_insts, InstData::Shuffle { args: [raw0, raw1], idx: idx_o }, Type::V128);
                (ev, od)
            } else {
                // 512 bits loaded as two v256 loads (4 x 128-bit chunks -> two v256 deinterleaved results).
                let v0 = push(f, &mut self.vb_insts, InstData::Load { ty: Type::V256, flags, addr: a, offset: base_off }, Type::V256);
                let v1 = push(f, &mut self.vb_insts, InstData::Load { ty: Type::V256, flags, addr: a, offset: base_off + 32 }, Type::V256);
                let q0 = push(f, &mut self.vb_insts, InstData::VHalf { hi: false, arg: v0 }, Type::V128);
                let q1 = push(f, &mut self.vb_insts, InstData::VHalf { hi: true, arg: v0 }, Type::V128);
                let q2 = push(f, &mut self.vb_insts, InstData::VHalf { hi: false, arg: v1 }, Type::V128);
                let q3 = push(f, &mut self.vb_insts, InstData::VHalf { hi: true, arg: v1 }, Type::V128);
                let quarter = vf / 4;
                let mut idx_e = [0u8; 16];
                let mut idx_o = [0u8; 16];
                for k in 0..quarter {
                    for b in 0..lb {
                        idx_e[(k * lb + b) as usize] = (2 * k * lb + b) as u8;
                        idx_e[((quarter + k) * lb + b) as usize] = (16 + 2 * k * lb + b) as u8;
                        idx_o[(k * lb + b) as usize] = ((2 * k + 1) * lb + b) as u8;
                        idx_o[((quarter + k) * lb + b) as usize] = (16 + (2 * k + 1) * lb + b) as u8;
                    }
                }
                let ev_lo = push(f, &mut self.vb_insts, InstData::Shuffle { args: [q0, q1], idx: idx_e }, Type::V128);
                let ev_hi = push(f, &mut self.vb_insts, InstData::Shuffle { args: [q2, q3], idx: idx_e }, Type::V128);
                let ev = push(f, &mut self.vb_insts, InstData::VConcat { args: [ev_lo, ev_hi] }, Type::V256);
                let od_lo = push(f, &mut self.vb_insts, InstData::Shuffle { args: [q0, q1], idx: idx_o }, Type::V128);
                let od_hi = push(f, &mut self.vb_insts, InstData::Shuffle { args: [q2, q3], idx: idx_o }, Type::V128);
                let od = push(f, &mut self.vb_insts, InstData::VConcat { args: [od_lo, od_hi] }, Type::V256);
                (ev, od)
            };
            evens[u as usize] = ev;
            odds[u as usize] = od;
        }
        self.stride2_vecs.insert(pair_idx, (evens, odds));
        (evens, odds)
    }

    /// Interleaves the even and odd lane vectors of `Stride2StorePair` `pair_idx`
    /// and emits contiguous `2 * VF`-element stores for each part in `range`.
    fn emit_stride2_store_pair(&mut self, f: &mut Function, pair_idx: usize, range: std::ops::Range<u32>) {
        let pair = &self.plan.stride2_store_pairs[pair_idx];
        let InstData::Store { value: val_e, addr, offset, .. } = *f.inst(pair.even) else { unreachable!() };
        let InstData::Store { value: val_o, .. } = *f.inst(pair.odd) else { unreachable!() };
        let ty = f.value_type(val_e);
        let flags = pair.flags.widened();
        let a = self.uni(f, addr, Ctx::Body);
        let vf = self.plan.vf();
        let lb = ty.bytes();
        let store_bits = 2 * vf * ty.bits();
        let store_bytes = (store_bits / 8) as i32;
        for u in range {
            let base_off = offset + store_bytes * u as i32;
            let ve = self.vec(f, val_e, u);
            let vo = self.vec(f, val_o, u);
            if store_bits <= 128 {
                // Fill the full 16-byte zip1 pattern so backends lower to a single
                // zip1/punpckl* even when `emit_store_lanes` writes only 32 or 64 bits.
                let pairs = 8 / lb;
                let mut idx = [0u8; 16];
                for k in 0..pairs {
                    for b in 0..lb {
                        idx[(2 * k * lb + b) as usize] = (k * lb + b) as u8;
                        idx[((2 * k + 1) * lb + b) as usize] = (16 + k * lb + b) as u8;
                    }
                }
                let interleaved = push(f, &mut self.vb_insts, InstData::Shuffle { args: [ve, vo], idx }, Type::V128);
                self.emit_store_lanes(f, flags, interleaved, a, base_off, store_bits);
            } else if store_bits == 256 {
                let half = vf / 2;
                let mut idx_lo = [0u8; 16];
                let mut idx_hi = [0u8; 16];
                for k in 0..half {
                    for b in 0..lb {
                        idx_lo[(2 * k * lb + b) as usize] = (k * lb + b) as u8;
                        idx_lo[((2 * k + 1) * lb + b) as usize] = (16 + k * lb + b) as u8;
                        idx_hi[(2 * k * lb + b) as usize] = ((half + k) * lb + b) as u8;
                        idx_hi[((2 * k + 1) * lb + b) as usize] = (16 + (half + k) * lb + b) as u8;
                    }
                }
                let lo = push(f, &mut self.vb_insts, InstData::Shuffle { args: [ve, vo], idx: idx_lo }, Type::V128);
                let hi = push(f, &mut self.vb_insts, InstData::Shuffle { args: [ve, vo], idx: idx_hi }, Type::V128);
                let s0 = f.make_inst(InstData::Store { flags, value: lo, addr: a, offset: base_off }, &[]);
                let s1 = f.make_inst(InstData::Store { flags, value: hi, addr: a, offset: base_off + 16 }, &[]);
                self.vb_insts.push(s0);
                self.vb_insts.push(s1);
            } else {
                // 512 bits stored as two v256 stores (two v256 inputs -> 4 x 128-bit zip halves).
                let ev_lo = push(f, &mut self.vb_insts, InstData::VHalf { hi: false, arg: ve }, Type::V128);
                let ev_hi = push(f, &mut self.vb_insts, InstData::VHalf { hi: true, arg: ve }, Type::V128);
                let od_lo = push(f, &mut self.vb_insts, InstData::VHalf { hi: false, arg: vo }, Type::V128);
                let od_hi = push(f, &mut self.vb_insts, InstData::VHalf { hi: true, arg: vo }, Type::V128);
                let quarter = vf / 4;
                let mut idx_lo = [0u8; 16];
                let mut idx_hi = [0u8; 16];
                for k in 0..quarter {
                    for b in 0..lb {
                        idx_lo[(2 * k * lb + b) as usize] = (k * lb + b) as u8;
                        idx_lo[((2 * k + 1) * lb + b) as usize] = (16 + k * lb + b) as u8;
                        idx_hi[(2 * k * lb + b) as usize] = ((quarter + k) * lb + b) as u8;
                        idx_hi[((2 * k + 1) * lb + b) as usize] = (16 + (quarter + k) * lb + b) as u8;
                    }
                }
                let q0 = push(f, &mut self.vb_insts, InstData::Shuffle { args: [ev_lo, od_lo], idx: idx_lo }, Type::V128);
                let q1 = push(f, &mut self.vb_insts, InstData::Shuffle { args: [ev_lo, od_lo], idx: idx_hi }, Type::V128);
                let q2 = push(f, &mut self.vb_insts, InstData::Shuffle { args: [ev_hi, od_hi], idx: idx_lo }, Type::V128);
                let q3 = push(f, &mut self.vb_insts, InstData::Shuffle { args: [ev_hi, od_hi], idx: idx_hi }, Type::V128);
                let w0 = push(f, &mut self.vb_insts, InstData::VConcat { args: [q0, q1] }, Type::V256);
                let w1 = push(f, &mut self.vb_insts, InstData::VConcat { args: [q2, q3] }, Type::V256);
                let s0 = f.make_inst(InstData::Store { flags, value: w0, addr: a, offset: base_off }, &[]);
                let s1 = f.make_inst(InstData::Store { flags, value: w1, addr: a, offset: base_off + 32 }, &[]);
                self.vb_insts.push(s0);
                self.vb_insts.push(s1);
            }
        }
    }

    /// The lanes of `v` (of type `from`) added in pairs, lanes `2k` and
    /// `2k + 1` extended to one lane of twice the width, until the lanes
    /// are `to`'s. No sum wraps: two `w`-bit values fit `2w` bits.
    fn widen_pairs(&mut self, f: &mut Function, mut v: Value, from: Type, to: Type, signed: bool) -> Value {
        let mut w = from.bits();
        let vbits = self.plan.vec_bits;
        while w < to.bits() {
            let shape = VecShape::with_lane(Type::int(2 * w).expect("lane type"), vbits).expect("lane type");
            let vty = shape.vec_type();
            let by = self.vsplat_const(f, shape, w as u128);
            if signed && w == 32 && self.plan.x86_64 {
                // x86-64 SSE2/AVX2 has no 64-bit arithmetic right shift (`psraq`),
                // so flip bit 31 of both 32-bit lanes, widen unsigned, add, and
                // subtract the combined 2 * 2^31 bias:
                //   sext(lo) + sext(hi) == ((lo ^ 0x8000_0000) + (hi ^ 0x8000_0000)) - 0x1_0000_0000.
                let sign = self.vsplat_const(f, shape, 0x8000_0000_8000_0000);
                let low = self.vsplat_const(f, shape, 0xffff_ffff);
                let bias = self.vsplat_const(f, shape, 0x1_0000_0000);
                let out = &mut self.vb_insts;
                let mut op = |f: &mut Function, op, a, b| push(f, out, InstData::VBinary { op, shape, args: [a, b] }, vty);
                let flipped = op(f, BinaryOp::Bxor, v, sign);
                let even = op(f, BinaryOp::Band, flipped, low);
                let odd = op(f, BinaryOp::Ushr, flipped, by);
                let sum = op(f, BinaryOp::Iadd, even, odd);
                v = op(f, BinaryOp::Isub, sum, bias);
            } else {
                let low = (!signed).then(|| self.vsplat_const(f, shape, (1u128 << w) - 1));
                let out = &mut self.vb_insts;
                let mut op = |f: &mut Function, op, a, b| push(f, out, InstData::VBinary { op, shape, args: [a, b] }, vty);
                let (even, odd) = match low {
                    Some(low) => (op(f, BinaryOp::Band, v, low), op(f, BinaryOp::Ushr, v, by)),
                    None => {
                        let up = op(f, BinaryOp::Ishl, v, by);
                        (op(f, BinaryOp::Sshr, up, by), op(f, BinaryOp::Sshr, v, by))
                    }
                };
                v = op(f, BinaryOp::Iadd, even, odd);
            }
            w *= 2;
        }
        v
    }

    /// For flags b[k] in {0, 1}, sum b[k] * (base + k * stride) as
    /// base * sum b[k] + stride * sum (b[k] ? k : 0). Both sums fit
    /// in a byte for 16 lanes (the largest is 0 + ... + 15 = 120).
    /// Only the two totals need widening, not each individual index.
    fn masked_sum(&mut self, f: &mut Function, flags: Value, base: Value, stride: i64, part: u32) -> Value {
        let shape = VecShape::I8x16;
        let ty = f.value_type(base);
        let flags = self.vec(f, flags, part);
        let base = self.uni(f, base, Ctx::Body);
        let zero = self.vconst(f, 0);
        let lanes = (0..shape.lanes()).fold(0, |v, k| crate::fold::set_lane(shape, v, k, k.into()));
        let lanes = self.vconst(f, lanes);
        let out = &mut self.vb_insts;
        let mask = push(f, out, InstData::VBinary { op: BinaryOp::Isub, shape, args: [zero, flags] }, Type::V128);
        let offsets = push(f, out, InstData::VBinary { op: BinaryOp::Band, shape, args: [mask, lanes] }, Type::V128);
        let mut total = |f: &mut Function, arg| {
            let arg = push(f, out, InstData::VReduce { op: BinaryOp::Iadd, shape, arg }, Type::I8);
            push(f, out, InstData::Unary { op: UnaryOp::Uext, ty, arg }, ty)
        };
        let count = total(f, flags);
        let sum = total(f, offsets);
        let bias = konst(f, out, ty, u128::from(part * shape.lanes()).wrapping_mul(stride as u128));
        let step = konst(f, out, ty, stride as u128);
        let mut bin = |f: &mut Function, op, a, b| push(f, out, InstData::Binary { op, args: [a, b] }, ty);
        let start = bin(f, BinaryOp::Iadd, base, bias);
        let product = bin(f, BinaryOp::Imul, start, count);
        let delta = bin(f, BinaryOp::Imul, sum, step);
        let value = bin(f, BinaryOp::Iadd, product, delta);
        let shape = VecShape::from_lane(ty).unwrap();
        push(f, out, InstData::InsertLane { shape, lane: 0, args: [zero, value] }, Type::V128)
    }

    fn emit_body(&mut self, f: &mut Function, range: std::ops::Range<u32>) {
        for &i in &self.plan.body {
            match *f.inst(i) {
                InstData::Store { flags, value, addr, offset } => {
                    if let Some(&(pair_idx, _)) = self.plan.stride2_store_map.get(&i) {
                        if self.plan.stride2_store_pairs[pair_idx].emit_at == i {
                            self.emit_stride2_store_pair(f, pair_idx, range.clone());
                        }
                    } else {
                        let a = self.uni(f, addr, Ctx::Body);
                        let flags = flags.widened();
                        let ty = f.value_type(value);
                        let vf = self.plan.vf();
                        let step_bytes = (vf * ty.bytes()) as i32;
                        for u in range.clone() {
                            let v = self.vec(f, value, u);
                            self.emit_store_lanes(f, flags, v, a, offset + step_bytes * u as i32, vf * ty.bits());
                        }
                    }
                }
                _ => {
                    if f.num_results(i) == 1 {
                        let r = f.first_result(i);
                        if matches!(self.plan.kinds.get(&r), Some(Kind::Vec | Kind::Mask(_) | Kind::PackedDwords)) {
                            self.emit_vec_inst(f, i, range.clone());
                        }
                    }
                }
            }
        }
    }

    /// Emits the vector form of a body instruction classified `Vec`/`Mask`.
    fn emit_vec_inst(&mut self, f: &mut Function, i: Inst, range: std::ops::Range<u32>) {
        let r = f.first_result(i);
        let ty = f.value_type(r);
        let uf = self.uf;
        if let Some(&(pair_idx, is_odd)) = self.plan.stride2_map.get(&i) {
            let (evens, odds) = self.emit_stride2_pair(f, pair_idx, range);
            self.vecs.insert(r, if is_odd { odds } else { evens });
            return;
        }
        let mut parts = if range.start == 0 { [Value::INVALID; MAX_UF] } else { self.vecs[&r] };
        let d = *f.inst(i);
        let vf = self.plan.vf();
        let absdiff = match_absdiff_u8(f, r);
        for u in range {
            let nv = match d {
                // `x.abs_diff(y)` on bytes: `umax(x, y) - umin(x, y)`, which
                // x86-64 folds into `psadbw(x, y)` under a widening sum.
                InstData::Unary { .. } | InstData::Select { .. } if let Some((x, y)) = absdiff => {
                    let shape = self.plan.shape_for(Type::I8);
                    let vty = shape.vec_type();
                    let (vx, vy) = (self.vec(f, x, u), self.vec(f, y, u));
                    let mx = push(f, &mut self.vb_insts, InstData::VBinary { op: BinaryOp::Umax, shape, args: [vx, vy] }, vty);
                    let mn = push(f, &mut self.vb_insts, InstData::VBinary { op: BinaryOp::Umin, shape, args: [vx, vy] }, vty);
                    push(f, &mut self.vb_insts, InstData::VBinary { op: BinaryOp::Isub, shape, args: [mx, mn] }, vty)
                }
                InstData::Load { ty: lt, flags, addr, offset } => {
                    let a = self.uni(f, addr, Ctx::Body);
                    let flags = flags.widened();
                    if self.plan.kinds[&r] == Kind::PackedDwords {
                        if f.ptr_32 && uf == 2 {
                            if u == 0 {
                                push(f, &mut self.vb_insts, InstData::Load { ty: Type::V128, flags, addr: a, offset }, Type::V128)
                            } else {
                                parts[0]
                            }
                        } else {
                            let offset = offset + 8 * u as i32;
                            let chunk = push(f, &mut self.vb_insts, InstData::Load { ty: Type::I64, flags, addr: a, offset }, Type::I64);
                            push(f, &mut self.vb_insts, InstData::Splat { shape: VecShape::I64x2, arg: chunk }, Type::V128)
                        }
                    } else if self.plan.rev.contains(&i) {
                        // Lanes u*VF .. u*VF+VF-1 sit below lane 0, highest first.
                        let wb = lt.bytes() as i32;
                        let step_bytes = vf as i32 * wb;
                        let offset = offset - step_bytes * u as i32 - (step_bytes - wb);
                        if step_bytes == 32 {
                            let v = push(f, &mut self.vb_insts, InstData::Load { ty: Type::V256, flags, addr: a, offset }, Type::V256);
                            let lo = push(f, &mut self.vb_insts, InstData::VHalf { hi: false, arg: v }, Type::V128);
                            let hi = push(f, &mut self.vb_insts, InstData::VHalf { hi: true, arg: v }, Type::V128);
                            let mut idx = [0u8; 16];
                            let n = 16 / wb as usize;
                            for (k, b) in idx.iter_mut().enumerate() {
                                let (lane, byte) = (k / wb as usize, k % wb as usize);
                                *b = ((n - 1 - lane) * wb as usize + byte) as u8;
                            }
                            let rev_lo = push(f, &mut self.vb_insts, InstData::Shuffle { args: [hi, hi], idx }, Type::V128);
                            let rev_hi = push(f, &mut self.vb_insts, InstData::Shuffle { args: [lo, lo], idx }, Type::V128);
                            push(f, &mut self.vb_insts, InstData::VConcat { args: [rev_lo, rev_hi] }, Type::V256)
                        } else {
                            let v = self.emit_load_lanes(f, lt, flags, a, offset, vf);
                            let zero = self.vconst(f, 0);
                            let mut idx = [16u8; 16];
                            let n = vf as usize;
                            for lane in 0..n {
                                for byte in 0..wb as usize {
                                    idx[lane * wb as usize + byte] = ((n - 1 - lane) * wb as usize + byte) as u8;
                                }
                            }
                            push(f, &mut self.vb_insts, InstData::Shuffle { args: [v, zero], idx }, Type::V128)
                        }
                    } else {
                        let step_bytes = (vf * lt.bytes()) as i32;
                        self.emit_load_lanes(f, lt, flags, a, offset + step_bytes * u as i32, vf)
                    }
                }
                InstData::Binary { op, args: [a, b] } => {
                    if let Some(&Kind::Mask(mw)) = self.plan.kinds.get(&r) {
                        let shape = self.plan.shape_for(Type::int(mw).unwrap());
                        let vty = shape.vec_type();
                        let (ra, rb) = (f.resolve(a), f.resolve(b));
                        match (self.plan.kinds.get(&ra), self.plan.kinds.get(&rb)) {
                            (Some(&Kind::Mask(_)), Some(&Kind::Mask(_))) => {
                                let (va, vb) = (self.vecs[&ra][u as usize], self.vecs[&rb][u as usize]);
                                push(f, &mut self.vb_insts, InstData::VBinary { op, shape, args: [va, vb] }, vty)
                            }
                            (Some(&Kind::Mask(_)), _) => {
                                let va = self.vecs[&ra][u as usize];
                                push(f, &mut self.vb_insts, InstData::VUnary { op: UnaryOp::Bnot, shape, arg: va }, vty)
                            }
                            (_, Some(&Kind::Mask(_))) => {
                                let vb = self.vecs[&rb][u as usize];
                                push(f, &mut self.vb_insts, InstData::VUnary { op: UnaryOp::Bnot, shape, arg: vb }, vty)
                            }
                            _ => unreachable!("mask binary without mask operand"),
                        }
                    } else if let Some((rmask, band_c)) = match_mask_const_fold(f, &self.plan.kinds, op, ty, a, b) {
                        let shape = self.plan.shape_for(ty);
                        let raw = self.vecs[&rmask][u as usize];
                        let cvec = self.vsplat_const(f, shape, band_c);
                        push(f, &mut self.vb_insts, InstData::VBinary { op: BinaryOp::Band, shape, args: [raw, cvec] }, shape.vec_type())
                    } else if matches!(op, BinaryOp::Rotl | BinaryOp::Rotr) {
                        // `rotl(x, k) = (x << k) | (x >> (w - k))` for `0 < k < w`;
                        // `k == 0` is `x` itself (the shift by `w` is not a no-op:
                        // Lean Wave 31 `rotl_k_zero_counterexample`).
                        let shape = self.plan.shape_for(ty);
                        let vty = shape.vec_type();
                        let w = u128::from(ty.bits());
                        let (_, k) = iconst_of(f, f.resolve(b)).expect("rotation by a constant");
                        let k = if op == BinaryOp::Rotl { k % w } else { (w - k % w) % w };
                        let va = self.vec(f, a, u);
                        if k == 0 {
                            va
                        } else {
                            let (kl, kr) = (self.vsplat_const(f, shape, k), self.vsplat_const(f, shape, w - k));
                            let hi = push(f, &mut self.vb_insts, InstData::VBinary { op: BinaryOp::Ishl, shape, args: [va, kl] }, vty);
                            let lo = push(f, &mut self.vb_insts, InstData::VBinary { op: BinaryOp::Ushr, shape, args: [va, kr] }, vty);
                            push(f, &mut self.vb_insts, InstData::VBinary { op: BinaryOp::Bor, shape, args: [hi, lo] }, vty)
                        }
                    } else {
                        let shape = self.plan.shape_for(ty);
                        let (va, vb) = (self.vec(f, a, u), self.vec(f, b, u));
                        push(f, &mut self.vb_insts, InstData::VBinary { op, shape, args: [va, vb] }, shape.vec_type())
                    }
                }
                InstData::Unary { op, ty: rt, arg } => {
                    let rarg = f.resolve(arg);
                    let from = f.value_type(rarg);
                    match op {
                        UnaryOp::NonNull | UnaryOp::Bitcast => self.vec(f, arg, u),
                        UnaryOp::Uext if self.plan.kinds.get(&rarg) == Some(&Kind::PackedDwords) => {
                            let va = self.vecs[&rarg][u as usize];
                            let z = self.vconst(f, 0);
                            let idx = if f.ptr_32 && u == 1 { VecShape::WIDEN_HIGH_U32 } else { VecShape::WIDEN_LOW_U32 };
                            push(f, &mut self.vb_insts, InstData::Shuffle { args: [va, z], idx }, Type::V128)
                        }
                        UnaryOp::Uext | UnaryOp::Sext if let Some(&Kind::Mask(mw)) = self.plan.kinds.get(&rarg) => {
                            let raw = self.vecs[&rarg][u as usize];
                            self.emit_mask_as_bool(f, raw, Type::int(mw).unwrap(), rt)
                        }
                        UnaryOp::Uext => {
                            let va = self.vec(f, arg, u);
                            self.emit_widen_int(f, va, from, rt, false)
                        }
                        UnaryOp::Sext => {
                            let va = self.vec(f, arg, u);
                            self.emit_widen_int(f, va, from, rt, true)
                        }
                        UnaryOp::Trunc => {
                            let va = self.vec(f, arg, u);
                            self.emit_trunc_int(f, va, from, rt)
                        }
                        UnaryOp::Bswap => {
                            // Reverse the bytes of each `w`-byte lane: byte `i` takes
                            // byte `i / w * w + (w - 1 - i % w)`. A `v256` swaps its
                            // halves separately (lanes never cross 128 bits).
                            let va = self.vec(f, arg, u);
                            let w = rt.bytes() as usize;
                            let mut idx = [0u8; 16];
                            for (i, b) in idx.iter_mut().enumerate() {
                                *b = (i / w * w + (w - 1 - i % w)) as u8;
                            }
                            if self.plan.vec_ty_for(rt) == Type::V256 {
                                let lo = push(f, &mut self.vb_insts, InstData::VHalf { hi: false, arg: va }, Type::V128);
                                let hi = push(f, &mut self.vb_insts, InstData::VHalf { hi: true, arg: va }, Type::V128);
                                let slo = push(f, &mut self.vb_insts, InstData::Shuffle { args: [lo, lo], idx }, Type::V128);
                                let shi = push(f, &mut self.vb_insts, InstData::Shuffle { args: [hi, hi], idx }, Type::V128);
                                push(f, &mut self.vb_insts, InstData::VConcat { args: [slo, shi] }, Type::V256)
                            } else {
                                push(f, &mut self.vb_insts, InstData::Shuffle { args: [va, va], idx }, Type::V128)
                            }
                        }
                        UnaryOp::SToF | UnaryOp::UToF => {
                            let mut va = self.vec(f, arg, u);
                            let mut conv_op = op;
                            if from.bits() < rt.bits() {
                                let wide_int = Type::int(rt.bits()).unwrap();
                                va = self.emit_widen_int(f, va, from, wide_int, op == UnaryOp::SToF);
                                // Zero-extended i8/i16 fits in 0..=65535 <= i32::MAX, so signed cvtdq2ps is exact.
                                if op == UnaryOp::UToF && rt == Type::F32 {
                                    conv_op = UnaryOp::SToF;
                                }
                            }
                            let shape = self.plan.shape_for(rt);
                            push(f, &mut self.vb_insts, InstData::VUnary { op: conv_op, shape, arg: va }, shape.vec_type())
                        }
                        UnaryOp::FToSSat | UnaryOp::FToUSat => {
                            let va = self.vec(f, arg, u);
                            let wide_int = Type::int(from.bits()).unwrap();
                            let wshape = self.plan.shape_for(wide_int);
                            let wvty = wshape.vec_type();
                            let mut wide = push(f, &mut self.vb_insts, InstData::VUnary { op, shape: wshape, arg: va }, wvty);
                            if rt.bits() < from.bits() {
                                if op == UnaryOp::FToSSat {
                                    let lo_val = -(1i128 << (rt.bits() - 1)) as u128;
                                    let hi_val = ((1i128 << (rt.bits() - 1)) - 1) as u128;
                                    let lo = self.vsplat_const(f, wshape, mask(wide_int, lo_val));
                                    let hi = self.vsplat_const(f, wshape, hi_val);
                                    wide = push(f, &mut self.vb_insts, InstData::VBinary { op: BinaryOp::Smax, shape: wshape, args: [wide, lo] }, wvty);
                                    wide = push(f, &mut self.vb_insts, InstData::VBinary { op: BinaryOp::Smin, shape: wshape, args: [wide, hi] }, wvty);
                                } else {
                                    let hi_val = (1u128 << rt.bits()) - 1;
                                    let hi = self.vsplat_const(f, wshape, hi_val);
                                    wide = push(f, &mut self.vb_insts, InstData::VBinary { op: BinaryOp::Umin, shape: wshape, args: [wide, hi] }, wvty);
                                }
                                self.emit_trunc_int(f, wide, wide_int, rt)
                            } else {
                                wide
                            }
                        }
                        _ => {
                            let va = self.vec(f, arg, u);
                            let shape = self.plan.shape_for(rt);
                            push(f, &mut self.vb_insts, InstData::VUnary { op, shape, arg: va }, shape.vec_type())
                        }
                    }
                }
                InstData::Icmp { cc, args: [a, b] } => {
                    let shape = self.plan.shape_for(f.value_type(a));
                    let cc = vector_intcc(f, cc, [a, b]);
                    let (va, vb) = (self.vec(f, a, u), self.vec(f, b, u));
                    push(f, &mut self.vb_insts, InstData::VIcmp { cc, shape, args: [va, vb] }, shape.vec_type())
                }
                InstData::Fcmp { cc, args: [a, b] } => {
                    let shape = self.plan.shape_for(f.value_type(a));
                    let (va, vb) = (self.vec(f, a, u), self.vec(f, b, u));
                    push(f, &mut self.vb_insts, InstData::VFcmp { cc, shape, args: [va, vb] }, shape.vec_type())
                }
                InstData::Select { cond, args: [a, b] } => {
                    if let Some(&Kind::Mask(mw)) = self.plan.kinds.get(&r) {
                        let shape = self.plan.shape_for(Type::int(mw).unwrap());
                        let vty = shape.vec_type();
                        let (rc, ra, rb) = (f.resolve(cond), f.resolve(a), f.resolve(b));
                        let mc = self.vecs[&rc][u as usize];
                        let ca = iconst_of(f, ra).map(|(_, k)| k);
                        let cb = iconst_of(f, rb).map(|(_, k)| k);
                        match (ca, cb) {
                            (Some(1), Some(0)) => mc,
                            (Some(0), Some(1)) => {
                                push(f, &mut self.vb_insts, InstData::VUnary { op: UnaryOp::Bnot, shape, arg: mc }, vty)
                            }
                            (_, Some(0)) => {
                                let ma = self.vecs[&ra][u as usize];
                                push(f, &mut self.vb_insts, InstData::VBinary { op: BinaryOp::Band, shape, args: [mc, ma] }, vty)
                            }
                            (Some(1), _) => {
                                let mb = self.vecs[&rb][u as usize];
                                push(f, &mut self.vb_insts, InstData::VBinary { op: BinaryOp::Bor, shape, args: [mc, mb] }, vty)
                            }
                            (Some(0), _) => {
                                let mb = self.vecs[&rb][u as usize];
                                let nc = push(f, &mut self.vb_insts, InstData::VUnary { op: UnaryOp::Bnot, shape, arg: mc }, vty);
                                push(f, &mut self.vb_insts, InstData::VBinary { op: BinaryOp::Band, shape, args: [nc, mb] }, vty)
                            }
                            (_, Some(1)) => {
                                let ma = self.vecs[&ra][u as usize];
                                let nc = push(f, &mut self.vb_insts, InstData::VUnary { op: UnaryOp::Bnot, shape, arg: mc }, vty);
                                push(f, &mut self.vb_insts, InstData::VBinary { op: BinaryOp::Bor, shape, args: [nc, ma] }, vty)
                            }
                            _ => unreachable!("unexpected mask select"),
                        }
                    } else if let Some((lhs, rhs)) = match_usub_sat(f, cond, a, b) {
                        let shape = self.plan.shape_for(ty);
                        let vty = shape.vec_type();
                        let (vl, vr) = (self.vec(f, lhs, u), self.vec(f, rhs, u));
                        let mx = push(f, &mut self.vb_insts, InstData::VBinary { op: BinaryOp::Umax, shape, args: [vl, vr] }, vty);
                        push(f, &mut self.vb_insts, InstData::VBinary { op: BinaryOp::Isub, shape, args: [mx, vr] }, vty)
                    } else if let Some((lhs, rhs)) = match_uadd_sat(f, cond, a, b) {
                        // `lhs + umin(rhs, !lhs)`: `!lhs = MAX - lhs` is the headroom
                        // (Lean Wave 31 `uadd_sat_via_umin_not`); `paddus*` on x86-64.
                        let shape = self.plan.shape_for(ty);
                        let vty = shape.vec_type();
                        let (vl, vr) = (self.vec(f, lhs, u), self.vec(f, rhs, u));
                        let n = push(f, &mut self.vb_insts, InstData::VUnary { op: UnaryOp::Bnot, shape, arg: vl }, vty);
                        let m = push(f, &mut self.vb_insts, InstData::VBinary { op: BinaryOp::Umin, shape, args: [vr, n] }, vty);
                        push(f, &mut self.vb_insts, InstData::VBinary { op: BinaryOp::Iadd, shape, args: [vl, m] }, vty)
                    } else if let Some(masked) = self.masked_integer(f, cond, a, b, u) {
                        masked
                    } else {
                        let m = self.emit_mask_for_select(f, cond, ty, u);
                        let (va, vb) = (self.vec(f, a, u), self.vec(f, b, u));
                        let vty = self.plan.vec_ty_for(ty);
                        push(f, &mut self.vb_insts, InstData::VSelect { args: [m, va, vb] }, vty)
                    }
                }
                _ => unreachable!("not vectorizable: {d:?}"),
            };
            parts[u as usize] = nv;
        }
        self.vecs.insert(r, parts);
    }
}

/// An `i8` that is nonzero only if the side guard `g` holds for the `kv` (> 0) vector iterations; garbage when `kv == 0`.
/// Returns `None` when `g` is statically known to hold at this guard site.
fn side_guard_value(f: &mut Function, em: &mut Emitter, g: &SideGuard, kv: Value, ivt: Type, entered_twice: bool) -> Option<Value> {
    let icmp = |f: &mut Function, em: &mut Emitter, cc: IntCC, a: Value, b: Value| {
        push(f, &mut em.g_insts, InstData::Icmp { cc, args: [a, b] }, Type::I8)
    };
    let band = |f: &mut Function, em: &mut Emitter, a: Value, b: Value| {
        push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Band, args: [a, b] }, Type::I8)
    };
    match *g {
        SideGuard::Truth { v, want } => {
            let c = em.uni(f, v, Ctx::Guard);
            let t = f.value_type(c);
            let z = konst(f, &mut em.g_insts, t, 0);
            Some(icmp(f, em, if want { IntCC::Ne } else { IntCC::Eq }, c, z))
        }
        SideGuard::Cases { v, ref cases, default } => {
            let c = em.uni(f, v, Ctx::Guard);
            let t = f.value_type(c);
            let mut acc: Option<Value> = None;
            for &k in cases {
                // The selector, zero-extended, never equals a wider case value.
                if t.bits() < 64 && k >> t.bits() != 0 {
                    continue;
                }
                let kc = konst(f, &mut em.g_insts, t, k as u128);
                let e = icmp(f, em, if default { IntCC::Ne } else { IntCC::Eq }, c, kc);
                let op = if default { BinaryOp::Band } else { BinaryOp::Bor };
                acc = Some(match acc {
                    None => e,
                    Some(a) => push(f, &mut em.g_insts, InstData::Binary { op, args: [a, e] }, Type::I8),
                });
            }
            Some(acc.unwrap_or_else(|| konst(f, &mut em.g_insts, Type::I8, default as u128)))
        }
        SideGuard::TailUle { lo, hi } => {
            if !entered_twice {
                return None;
            }
            let a = em.uni(f, lo, Ctx::Guard);
            let b = em.uni(f, hi, Ctx::Guard);
            Some(icmp(f, em, IntCC::Ule, a, b))
        }
        SideGuard::Range { x, stride, l, cc } => {
            // x takes x0 + k * stride for k < K: x0 must pass, and (K - 1) * stride must fit in the room x0 has.
            let x0 = em.uni(f, x, Ctx::Guard);
            let t = f.value_type(x0);
            let l0 = match l {
                Some(l) => em.uni(f, l, Ctx::Guard),
                None => konst(f, &mut em.g_insts, t, 0),
            };
            let lg = stride.trailing_zeros();
            let one = konst(f, &mut em.g_insts, ivt, 1);
            let km1 = push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Isub, args: [kv, one] }, ivt);
            let lim = mask(t, u128::MAX) >> lg;
            let mut fits = None;
            if lim < mask(ivt, u128::MAX) {
                let lc = konst(f, &mut em.g_insts, ivt, lim);
                fits = Some(icmp(f, em, IntCC::Ule, km1, lc));
            }
            let kt = if t == ivt {
                km1
            } else if t.bits() > ivt.bits() {
                push(f, &mut em.g_insts, InstData::Unary { op: UnaryOp::Uext, ty: t, arg: km1 }, t)
            } else {
                push(f, &mut em.g_insts, InstData::Unary { op: UnaryOp::Trunc, ty: t, arg: km1 }, t)
            };
            let span = if lg == 0 {
                kt
            } else {
                let sh = konst(f, &mut em.g_insts, t, lg as u128);
                push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Ishl, args: [kt, sh] }, t)
            };
            // Below `l` all the way up (`first` holds at x0, the span fits under l), or above it without wrapping.
            let part = |f: &mut Function, em: &mut Emitter, first: IntCC| {
                let (room, within) = match first {
                    IntCC::Ult | IntCC::Slt | IntCC::Ule | IntCC::Sle => {
                        let within = if matches!(first, IntCC::Ule | IntCC::Sle) { IntCC::Ule } else { IntCC::Ult };
                        (push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Isub, args: [l0, x0] }, t), within)
                    }
                    _ => {
                        let top = if first.is_signed() { mask(t, u128::MAX) >> 1 } else { mask(t, u128::MAX) };
                        let top = konst(f, &mut em.g_insts, t, top);
                        (push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Isub, args: [top, x0] }, t), IntCC::Ule)
                    }
                };
                let c1 = icmp(f, em, first, x0, l0);
                let c2 = icmp(f, em, within, span, room);
                band(f, em, c1, c2)
            };
            let ok = if cc == IntCC::Ne {
                let below = part(f, em, IntCC::Ult);
                let above = part(f, em, IntCC::Ugt);
                push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Bor, args: [below, above] }, Type::I8)
            } else {
                part(f, em, cc)
            };
            Some(match fits {
                Some(fits) => band(f, em, ok, fits),
                None => ok,
            })
        }
    }
}

fn transform(f: &mut Function, plan: &Plan) {
    if !plan.liveouts.is_empty() {
        let cfg = Cfg::compute(f);
        let ex = crate::lcssa::single_exit(f, &cfg, plan.h).expect("checked by bottom_liveouts");
        crate::lcssa::promote(f, plan.h, ex, &plan.liveouts);
    }
    if plan.uf as usize >= WIDE_UF {
        // A wide iteration takes `uf` vectors: the loop after it takes one
        // at a time, so that fewer than `uf` do not run as scalars.
        let tail = vector_loop(f, plan, 1, None);
        vector_loop(f, plan, plan.uf, Some(tail));
    } else {
        vector_loop(f, plan, plan.uf, None);
    }
}

/// Puts a vector loop of `uf` parts, with its guard, on the entry edges of
/// the plan's loop. What it leaves goes to `rest`: the guard of the vector
/// loop made before this one, which takes the header's params, or the
/// scalar loop when `None`. Returns the guard block.
fn vector_loop(f: &mut Function, plan: &Plan, uf: u32, rest: Option<Block>) -> Block {
    let h = plan.h;
    let hparams: Vec<Value> = f.block_params(h).to_vec();
    let ptys: Vec<Type> = hparams.iter().map(|&p| f.value_type(p)).collect();
    let vf = plan.vf();
    let vw = vf * uf;
    let lane_ty_of = |f: &Function, v: Value| f.value_type(v);
    // Followed by a wider loop: that one's guard and middle block enter this guard.
    let entered_twice = rest.is_none() && uf != plan.uf;
    let rest = rest.unwrap_or(h);

    // Guard block on the entry edges. With one entry edge it uses the
    // edge's arguments directly (constant starts fold); otherwise it gets
    // the header's params.
    let g = f.create_block();
    let gparams: Vec<Value> = if let ([(t, e)], false) = (&plan.entries[..], entered_twice) {
        let (t, e) = (*t, *e);
        let args: Vec<Value> = f.list(edge(f, t, e as usize).args).iter().map(|&v| f.resolve(v)).collect();
        let bc = edge_mut(f, t, e as usize);
        bc.block = g;
        bc.args = ValueList::EMPTY;
        args
    } else {
        let gp: Vec<Value> = ptys.iter().map(|&t| f.append_block_param(g, t)).collect();
        for &(t, e) in &plan.entries {
            edge_mut(f, t, e as usize).block = g;
        }
        gp
    };
    let vph = f.create_block();
    let vb = f.create_block();
    let mid = f.create_block();
    // Vector loop params: inductions (scalar), reductions (`nacc` vectors each).
    let mut vparams = vec![Value::INVALID; hparams.len()];
    let mut vacc: Vec<[Value; MAX_UF]> = vec![[Value::INVALID; MAX_UF]; hparams.len()];
    // An iteration of `MAX_UF` parts adds its parts in pairs, `u` and
    // `u + MAX_UF / 2`, before they reach half as many accumulators: the
    // chain through each accumulator takes one step a trip, as it does
    // with `MAX_UF` of them, and the loop keeps half the registers live.
    // (A widening sum keeps one accumulator a part: its step is one
    // accumulating instruction.)
    let nacc = |k: usize| -> u32 {
        match plan.params[k] {
            ParamKind::OrderedFpRed { .. } => 1,
            ParamKind::Red { .. } if plan.widen[k].is_none() && uf as usize == MAX_UF => uf / 2,
            ParamKind::ZeroRed { .. } if uf as usize == MAX_UF => uf / 2,
            _ => uf,
        }
    };
    let red_shape = |f: &Function, k: usize| -> VecShape {
        match plan.params[k] {
            ParamKind::Red { upd, .. } => {
                let t = lane_ty_of(f, upd);
                if plan.widen[k].is_some() {
                    VecShape::with_lane(t, plan.vec_bits).unwrap()
                } else {
                    plan.shape_for(t)
                }
            }
            ParamKind::ZeroRed { val, .. } => plan.shape_for(f.value_type(val)),
            _ => unreachable!(),
        }
    };
    for (k, pk) in plan.params.iter().enumerate() {
        match pk {
            ParamKind::Ind { .. } => vparams[k] = f.append_block_param(vb, ptys[k]),
            ParamKind::Red { .. } | ParamKind::ZeroRed { .. } => {
                let vty = red_shape(f, k).vec_type();
                for u in 0..nacc(k) {
                    vacc[k][u as usize] = f.append_block_param(vb, vty);
                }
            }
            ParamKind::OrderedFpRed { .. } => {
                vacc[k][0] = f.append_block_param(vb, ptys[k]);
            }
            ParamKind::Same => {}
        }
    }
    let mut em = Emitter {
        plan,
        uf,
        vb,
        gparams,
        vparams,
        g_insts: Vec::new(),
        vph_insts: Vec::new(),
        vb_insts: Vec::new(),
        uni_g: FxHashMap::default(),
        uni_v: FxHashMap::default(),
        uni_h: FxHashMap::default(),
        uni_vph: FxHashMap::default(),
        splat_h: FxHashMap::default(),
        vecs: FxHashMap::default(),
        stride2_vecs: FxHashMap::default(),
        mask_as_bool: FxHashMap::default(),
        vconsts: FxHashMap::default(),
        vconsts256: FxHashMap::default(),
        steps: FxHashMap::default(),
        ramps: Vec::new(),
        ramp_idx: FxHashMap::default(),
    };

    // ---- guard: trip count, vector iterations, overlap checks.
    let ivt = ptys[plan.iv];
    let ParamKind::Ind { step } = plan.params[plan.iv] else { unreachable!() };
    let p0 = em.gparams[plan.iv];
    let n = em.uni(f, plan.bound, Ctx::Guard);
    let gi = &mut em.g_insts;
    let trips = if step < 0 {
        emit_countdown_trips(f, gi, ivt, p0, n, step, plan.cc)
    } else {
        let d = match plan.cc {
            IntCC::Ult | IntCC::Slt => {
                let op = if plan.cc == IntCC::Ult { BinaryOp::Umax } else { BinaryOp::Smax };
                let m = push(f, gi, InstData::Binary { op, args: [n, p0] }, ivt);
                push(f, gi, InstData::Binary { op: BinaryOp::Isub, args: [m, p0] }, ivt)
            }
            _ => push(f, gi, InstData::Binary { op: BinaryOp::Isub, args: [n, p0] }, ivt),
        };
        let lg = step.trailing_zeros() as u128;
        if step == 1 {
            d
        } else {
            let sh = konst(f, gi, ivt, lg);
            let q = push(f, gi, InstData::Binary { op: BinaryOp::Ushr, args: [d, sh] }, ivt);
            if plan.cc == IntCC::Ne {
                q
            } else {
                let mk = konst(f, gi, ivt, step as u128 - 1);
                let rem = push(f, gi, InstData::Binary { op: BinaryOp::Band, args: [d, mk] }, ivt);
                let z = konst(f, gi, ivt, 0);
                let nz = push(f, gi, InstData::Icmp { cc: IntCC::Ne, args: [rem, z] }, Type::I8);
                let nz = if ivt == Type::I8 { nz } else { push(f, gi, InstData::Unary { op: UnaryOp::Uext, ty: ivt, arg: nz }, ivt) };
                push(f, gi, InstData::Binary { op: BinaryOp::Iadd, args: [q, nz] }, ivt)
            }
        }
    };
    let negvw = konst(f, gi, ivt, mask(ivt, (vw as u128).wrapping_neg()));
    let kv = push(f, gi, InstData::Binary { op: BinaryOp::Band, args: [trips, negvw] }, ivt);
    let z = konst(f, gi, ivt, 0);
    let mut guard = push(f, gi, InstData::Icmp { cc: IntCC::Ne, args: [kv, z] }, Type::I8);
    // End value of every induction after K iterations: p0 + K*step.
    let mut ind_end = vec![Value::INVALID; hparams.len()];
    for (k, pk) in plan.params.iter().enumerate() {
        if let ParamKind::Ind { step } = *pk {
            let t = ptys[k];
            let kk = if t == ivt {
                kv
            } else if t.bits() > ivt.bits() {
                push(f, &mut em.g_insts, InstData::Unary { op: UnaryOp::Uext, ty: t, arg: kv }, t)
            } else {
                push(f, &mut em.g_insts, InstData::Unary { op: UnaryOp::Trunc, ty: t, arg: kv }, t)
            };
            let sc = konst(f, &mut em.g_insts, t, mask(t, step as i128 as u128));
            let adv = push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Imul, args: [kk, sc] }, t);
            ind_end[k] = push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Iadd, args: [em.gparams[k], adv] }, t);
        }
    }
    for g in &plan.guards {
        if let Some(ok) = side_guard_value(f, &mut em, g, kv, ivt, entered_twice) {
            guard = push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Band, args: [guard, ok] }, Type::I8);
        }
    }
    // Collect all canonical widened memory accesses for Wasm32 non-wrapping footprint
    // guards (Astra 6 P0-1, Lean W28 T17b). On `ptr_32`, wrapping scalar `i32`
    // addresses stay in 4 GiB linear memory while a widened `v128.load`/`v128.store`
    // across `0xffff_ffff -> 0x0000_0000` traps, so EVERY widened Wasm32 access
    // requires a non-wrapping range even when `plan.checks` is empty (`noalias_args`).
    // Every returned access was already verified `speculatable` during analysis.
    let wasm_accesses = if f.ptr_32 { plan.wasm_footprint_accesses(f) } else { SmallVec::new() };

    if !plan.checks.is_empty() || !wasm_accesses.is_empty() {
        // Byte length of each accessed range: K * access_bytes_per_iter (as a
        // pointer-sized integer: i64, or i32 on wasm32).
        let pt = f.ptr_ty();
        let ptr_max: u128 = if f.ptr_32 { u32::MAX as u128 } else { u64::MAX as u128 };
        let max_bpi = plan
            .checks
            .iter()
            .flat_map(|&(s, a)| [plan.access_bytes_per_iter(f, s), plan.access_bytes_per_iter(f, a)])
            .chain(wasm_accesses.iter().map(|&i| plan.access_bytes_per_iter(f, i)))
            .max()
            .unwrap_or(1);
        let k64 = if ivt == pt {
            if f.ptr_32 && max_bpi > 1 {
                // `K << esz` must not wrap the 32-bit Wasm32 pointer type.
                let lim = konst(f, &mut em.g_insts, ivt, ptr_max >> max_bpi.trailing_zeros());
                let fits = push(f, &mut em.g_insts, InstData::Icmp { cc: IntCC::Ule, args: [kv, lim] }, Type::I8);
                guard = push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Band, args: [guard, fits] }, Type::I8);
            }
            kv
        } else if ivt.bits() < pt.bits() {
            push(f, &mut em.g_insts, InstData::Unary { op: UnaryOp::Uext, ty: pt, arg: kv }, pt)
        } else {
            // A 64-bit count on a 32-bit target: the byte length must fit
            // the pointer type, or the footprint/overlap tests below would wrap.
            let lim = konst(f, &mut em.g_insts, ivt, ptr_max >> max_bpi.trailing_zeros());
            let fits = push(f, &mut em.g_insts, InstData::Icmp { cc: IntCC::Ule, args: [kv, lim] }, Type::I8);
            guard = push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Band, args: [guard, fits] }, Type::I8);
            push(f, &mut em.g_insts, InstData::Unary { op: UnaryOp::Trunc, ty: pt, arg: kv }, pt)
        };
        let mut lens: FxHashMap<u32, Value> = FxHashMap::default();
        let mut len_for = |f: &mut Function, em: &mut Emitter, bpi: u32| -> Value {
            if let Some(&v) = lens.get(&bpi) {
                return v;
            }
            let v = if bpi == 1 {
                k64
            } else {
                let esz = konst(f, &mut em.g_insts, pt, bpi.trailing_zeros() as u128);
                push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Ishl, args: [k64, esz] }, pt)
            };
            lens.insert(bpi, v);
            v
        };
        let max_v = f.ptr_32.then(|| konst(f, &mut em.g_insts, pt, ptr_max));
        // `(lo, hi, no_wrap)` for each memory access:
        // On Wasm32 (`ptr_32`), 4 GiB linear memory permits wrapping `i32` scalar addresses:
        // - Forward: `no_wrap = (MAX - lo) >=u len` guarantees `lo + len <= MAX < 2^32`
        //   (zero address-space wrap AND exact non-wrapping `[lo, hi)` for overlap checks,
        //   fixing both Astra 6 P0-1 and P0-2, Lean W28 T17b).
        // - Reverse: `no_wrap = ((MAX - lo) >=u elem_bytes) && (top >=u len)` guarantees
        //   `0 <= bot <= top <= MAX < 2^32` without wrap or underflow.
        let mut starts: FxHashMap<Inst, (Value, Value, Option<Value>)> = FxHashMap::default();
        let mut range = |f: &mut Function, em: &mut Emitter, i: Inst| -> (Value, Value, Option<Value>) {
            if let Some(&r) = starts.get(&i) {
                return r;
            }
            let (ty, addr, offset) = match *f.inst(i) {
                InstData::Load { ty, addr, offset, .. } => (ty, addr, offset),
                InstData::Store { value, addr, offset, .. } => (f.value_type(value), addr, offset),
                _ => unreachable!(),
            };
            let bpi = plan.access_bytes_per_iter(f, i);
            let len = len_for(f, em, bpi);
            let a = em.uni(f, addr, Ctx::Guard);
            let lo = if offset != 0 {
                let o = konst(f, &mut em.g_insts, pt, offset as i64 as u64 as u128);
                push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Iadd, args: [a, o] }, pt)
            } else {
                a
            };
            let (lo, hi, no_wrap) = if plan.rev.contains(&i) {
                // Lane 0 is the top element: [lo + elem_bytes - len, lo + elem_bytes).
                let wb = konst(f, &mut em.g_insts, pt, ty.bytes() as u128);
                let top = push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Iadd, args: [lo, wb] }, pt);
                let bot = push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Isub, args: [top, len] }, pt);
                let nw = max_v.map(|mv| {
                    let avail = push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Isub, args: [mv, lo] }, pt);
                    let top_ok = push(f, &mut em.g_insts, InstData::Icmp { cc: IntCC::Uge, args: [avail, wb] }, Type::I8);
                    let bot_ok = push(f, &mut em.g_insts, InstData::Icmp { cc: IntCC::Uge, args: [top, len] }, Type::I8);
                    push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Band, args: [top_ok, bot_ok] }, Type::I8)
                });
                (bot, top, nw)
            } else {
                let nw = max_v.map(|mv| {
                    let avail = push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Isub, args: [mv, lo] }, pt);
                    push(f, &mut em.g_insts, InstData::Icmp { cc: IntCC::Uge, args: [avail, len] }, Type::I8)
                });
                let hi = push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Iadd, args: [lo, len] }, pt);
                (lo, hi, nw)
            };
            starts.insert(i, (lo, hi, no_wrap));
            (lo, hi, no_wrap)
        };
        let mut guarded_nw: SmallVec<[Inst; 8]> = SmallVec::new();
        for &i in &wasm_accesses {
            let (_, _, nw) = range(f, &mut em, i);
            if let Some(nw) = nw {
                guard = push(f, &mut em.g_insts, InstData::Binary { op: BinaryOp::Band, args: [guard, nw] }, Type::I8);
                guarded_nw.push(i);
            }
        }
        for &(s, a) in &plan.checks {
            let (s0, s1, snw) = range(f, &mut em, s);
            let (a0, a1, anw) = range(f, &mut em, a);
            let gi = &mut em.g_insts;
            if let Some(snw) = snw
                && !guarded_nw.contains(&s)
            {
                guard = push(f, gi, InstData::Binary { op: BinaryOp::Band, args: [guard, snw] }, Type::I8);
                guarded_nw.push(s);
            }
            if let Some(anw) = anw
                && !guarded_nw.contains(&a)
            {
                guard = push(f, gi, InstData::Binary { op: BinaryOp::Band, args: [guard, anw] }, Type::I8);
                guarded_nw.push(a);
            }
            let c1 = push(f, gi, InstData::Icmp { cc: IntCC::Ule, args: [s1, a0] }, Type::I8);
            let c2 = push(f, gi, InstData::Icmp { cc: IntCC::Ule, args: [a1, s0] }, Type::I8);
            let ok = push(f, gi, InstData::Binary { op: BinaryOp::Bor, args: [c1, c2] }, Type::I8);
            guard = push(f, gi, InstData::Binary { op: BinaryOp::Band, args: [guard, ok] }, Type::I8);
        }
    }

    // ---- vector loop body, in program order.
    if let Some(gp) = &plan.grouped {
        let mut gvecs: Vec<[Value; MAX_UF]> = Vec::with_capacity(gp.exprs.len());
        let g = plan.group as usize;
        let wb = (plan.w / 8) as usize;
        let vec_bits = plan.vec_bits;
        let vec_bytes = plan.vec_bytes() as i32;
        let vty = if vec_bits == 256 { Type::V256 } else { Type::V128 };
        let lanes128 = (128 / plan.w) as usize;
        for expr in &gp.exprs {
            let parts = match expr {
                GroupExpr::Inv(vals) => {
                    let ty = f.value_type(vals[0]);
                    let shape128 = VecShape::from_lane(ty).unwrap();
                    let shape = VecShape::with_lane(ty, vec_bits).unwrap();
                    let v = if vals.iter().all(|&x| x == vals[0]) {
                        if let Some((_, bits)) = const_of(f, vals[0]) {
                            em.vsplat_const(f, shape, bits)
                        } else {
                            let x = em.uni(f, vals[0], Ctx::Hoist);
                            push(f, &mut em.vph_insts, InstData::Splat { shape, arg: x }, vty)
                        }
                    } else if vals.iter().all(|&x| const_of(f, x).is_some()) {
                        let mut lo = 0u128;
                        let mut hi = 0u128;
                        for l in 0..lanes128 {
                            let (_, c) = const_of(f, vals[l % g]).unwrap();
                            lo = crate::fold::set_lane(shape128, lo, l as u32, c);
                        }
                        if vec_bits == 256 {
                            for l in 0..lanes128 {
                                let (_, c) = const_of(f, vals[(lanes128 + l) % g]).unwrap();
                                hi = crate::fold::set_lane(shape128, hi, l as u32, c);
                            }
                        }
                        em.vconst_of(f, vty, lo, hi)
                    } else {
                        let pack128 = |f: &mut Function, em: &mut Emitter, slice: &[Value]| -> Value {
                            let x0 = em.uni(f, slice[0], Ctx::Hoist);
                            let mut v = push(f, &mut em.vph_insts, InstData::Splat { shape: shape128, arg: x0 }, Type::V128);
                            for (lane, &val) in slice.iter().enumerate().skip(1) {
                                let xg = em.uni(f, val, Ctx::Hoist);
                                v = push(
                                    f,
                                    &mut em.vph_insts,
                                    InstData::InsertLane { shape: shape128, lane: lane as u8, args: [v, xg] },
                                    Type::V128,
                                );
                            }
                            if slice.len() < lanes128 {
                                let mut idx = [0u8; 16];
                                for (byte_i, slot) in idx.iter_mut().enumerate() {
                                    let lane = byte_i / wb;
                                    let byte = byte_i % wb;
                                    *slot = ((lane % slice.len()) * wb + byte) as u8;
                                }
                                v = push(f, &mut em.vph_insts, InstData::Shuffle { args: [v, v], idx }, Type::V128);
                            }
                            v
                        };
                        if vec_bits == 128 {
                            pack128(f, &mut em, vals)
                        } else if g <= lanes128 {
                            let half = pack128(f, &mut em, vals);
                            push(f, &mut em.vph_insts, InstData::VConcat { args: [half, half] }, Type::V256)
                        } else {
                            let lo = pack128(f, &mut em, &vals[..lanes128]);
                            let hi = pack128(f, &mut em, &vals[lanes128..]);
                            push(f, &mut em.vph_insts, InstData::VConcat { args: [lo, hi] }, Type::V256)
                        }
                    };
                    [v; MAX_UF]
                }
                GroupExpr::Load { inst0, flags } => {
                    let InstData::Load { addr, offset, .. } = *f.inst(*inst0) else { unreachable!() };
                    let a = em.uni(f, addr, Ctx::Body);
                    let flags = flags.widened();
                    let mut p = [Value::INVALID; MAX_UF];
                    for u in 0..uf {
                        p[u as usize] = push(
                            f,
                            &mut em.vb_insts,
                            InstData::Load { ty: vty, flags, addr: a, offset: offset + vec_bytes * u as i32 },
                            vty,
                        );
                    }
                    p
                }
                GroupExpr::Binary { op, shape, lhs, rhs } => {
                    let mut p = [Value::INVALID; MAX_UF];
                    for u in 0..uf {
                        let (va, vb) = (gvecs[*lhs][u as usize], gvecs[*rhs][u as usize]);
                        p[u as usize] = push(
                            f,
                            &mut em.vb_insts,
                            InstData::VBinary { op: *op, shape: *shape, args: [va, vb] },
                            vty,
                        );
                    }
                    p
                }
                GroupExpr::Unary { op, shape, arg } => {
                    let mut p = [Value::INVALID; MAX_UF];
                    for u in 0..uf {
                        let va = gvecs[*arg][u as usize];
                        p[u as usize] = match op {
                            UnaryOp::NonNull | UnaryOp::Bitcast => va,
                            _ => push(f, &mut em.vb_insts, InstData::VUnary { op: *op, shape: *shape, arg: va }, vty),
                        };
                    }
                    p
                }
                GroupExpr::Icmp { cc, shape, lhs, rhs } => {
                    let mut p = [Value::INVALID; MAX_UF];
                    for u in 0..uf {
                        let (va, vb) = (gvecs[*lhs][u as usize], gvecs[*rhs][u as usize]);
                        p[u as usize] = push(
                            f,
                            &mut em.vb_insts,
                            InstData::VIcmp { cc: *cc, shape: *shape, args: [va, vb] },
                            vty,
                        );
                    }
                    p
                }
                GroupExpr::Fcmp { cc, shape, lhs, rhs } => {
                    let mut p = [Value::INVALID; MAX_UF];
                    for u in 0..uf {
                        let (va, vb) = (gvecs[*lhs][u as usize], gvecs[*rhs][u as usize]);
                        p[u as usize] = push(
                            f,
                            &mut em.vb_insts,
                            InstData::VFcmp { cc: *cc, shape: *shape, args: [va, vb] },
                            vty,
                        );
                    }
                    p
                }
                GroupExpr::Select { cond, a, b } => {
                    let mut p = [Value::INVALID; MAX_UF];
                    for u in 0..uf {
                        let (m, va, vb) = (gvecs[*cond][u as usize], gvecs[*a][u as usize], gvecs[*b][u as usize]);
                        p[u as usize] = push(f, &mut em.vb_insts, InstData::VSelect { args: [m, va, vb] }, vty);
                    }
                    p
                }
            };
            gvecs.push(parts);
        }
        for gs in &gp.stores {
            let InstData::Store { addr, offset, .. } = *f.inst(gs.inst0) else { unreachable!() };
            let a = em.uni(f, addr, Ctx::Body);
            let flags = gs.flags.widened();
            for u in 0..uf {
                let v = gvecs[gs.val][u as usize];
                let si = f.make_inst(InstData::Store { flags, value: v, addr: a, offset: offset + vec_bytes * u as i32 }, &[]);
                em.vb_insts.push(si);
            }
        }
    } else if plan.part_major {
        for u in 0..uf {
            em.emit_body(f, u..u + 1);
        }
    } else {
        em.emit_body(f, 0..uf);
    }
    // Reductions.
    let mut vacc_next: Vec<[Value; MAX_UF]> = vec![[Value::INVALID; MAX_UF]; hparams.len()];
    let mut acc_init: Vec<[Value; MAX_UF]> = vec![[Value::INVALID; MAX_UF]; hparams.len()];
    for (k, pk) in plan.params.iter().enumerate() {
        match *pk {
            ParamKind::Red { op, x, upd } => {
                let t = lane_ty_of(f, upd);
                let shape = red_shape(f, k);
                let vty = shape.vec_type();
                // On non-x86-64 (AArch64 NEON), `ExtendMask` accumulates the signed
                // 0/-1 mask directly with `viadd` (`sadalp` / `sdot`) and subtracts
                // the negated total in `mid` when `op == Iadd` (adds when `op == Isub`).
                // On x86-64 (SSE2/AVX2), it normalizes to 0/1 and widens unsigned so
                // `u8 -> u32/u64` fuses to `psadbw`/`vpsadbw` and `i64` stays native v256.
                let neg_acc = matches!(plan.widen[k], Some(Widen::ExtendMask { .. }))
                    && !plan.psadbw_widen
                    && plan.vec_bits == 128;
                let (update_op, input, raw_mask_sub, raw_mask_inv) = if neg_acc {
                    (BinaryOp::Iadd, x, false, false)
                } else if plan.widen[k].is_none()
                    && matches!(op, BinaryOp::Iadd | BinaryOp::Isub)
                    && let Some((arg, inv)) = mask_count_arg(f, x)
                    && let Some(&Kind::Mask(mw)) = plan.kinds.get(&arg)
                    && mw == t.bits()
                {
                    // A true vector comparison lane is -1, not 1.
                    (if op == BinaryOp::Iadd { BinaryOp::Isub } else { BinaryOp::Iadd }, arg, true, inv)
                } else {
                    (op, x, false, false)
                };
                // Initial accumulators: the identity for sums, xors and
                // products (r0 folded in once at the end: `r0` in every lane
                // would count it once per lane), splat(r0) for the idempotent
                // min/max/and/or.
                let init = match op {
                    BinaryOp::Iadd | BinaryOp::Isub | BinaryOp::Bxor => em.vconst_of(f, vty, 0, 0),
                    BinaryOp::Imul => em.vsplat_const(f, shape, 1),
                    _ => push(f, &mut em.vph_insts, InstData::Splat { shape, arg: em.gparams[k] }, vty),
                };
                let active_bits = vf * t.bits();
                let partial_mask = (plan.widen[k].is_none() && active_bits < 128).then(|| {
                    let mask_bits = (1u128 << active_bits) - 1;
                    em.vconst(f, mask_bits)
                });
                let mut vxs = [Value::INVALID; MAX_UF];
                for u in 0..uf {
                    let mut vx = match plan.widen[k] {
                        Some(Widen::Masked { flags, base, stride }) => em.masked_sum(f, flags, base, stride, u),
                        Some(Widen::Extend { src, signed }) => {
                            let mut narrow = em.vec(f, src, u);
                            let from = f.value_type(src);
                            let narrow_bits = vf * from.bits();
                            if narrow_bits < plan.vec_bits {
                                if narrow_bits < 128 {
                                    let pm = em.vconst(f, (1u128 << narrow_bits) - 1);
                                    let nshape = em.plan.shape_for(from);
                                    narrow = push(
                                        f,
                                        &mut em.vb_insts,
                                        InstData::VBinary { op: BinaryOp::Band, shape: nshape, args: [narrow, pm] },
                                        Type::V128,
                                    );
                                }
                                if plan.vec_bits == 256 {
                                    let z = em.vconst(f, 0);
                                    narrow = push(f, &mut em.vb_insts, InstData::VConcat { args: [narrow, z] }, Type::V256);
                                }
                            }
                            let to = if em.plan.psadbw_widen && !signed && from == Type::I8 && t == Type::I32 {
                                Type::I64
                            } else {
                                t
                            };
                            em.widen_pairs(f, narrow, from, to, signed)
                        }
                        Some(Widen::ExtendMask { mask, mask_w, invert }) => {
                            let from = Type::int(mask_w).unwrap();
                            let mshape = em.plan.shape_for(from);
                            let mvty = mshape.vec_type();
                            let mut m = em.vecs[&f.resolve(mask)][u as usize];
                            if invert {
                                m = push(f, &mut em.vb_insts, InstData::VUnary { op: UnaryOp::Bnot, shape: mshape, arg: m }, mvty);
                            }
                            if neg_acc {
                                em.widen_pairs(f, m, from, t, true)
                            } else {
                                let ones = em.vsplat_const(f, mshape, 1);
                                let b01 = push(
                                    f,
                                    &mut em.vb_insts,
                                    InstData::VBinary { op: BinaryOp::Band, shape: mshape, args: [m, ones] },
                                    mvty,
                                );
                                let to = if em.plan.psadbw_widen && from == Type::I8 && t == Type::I32 {
                                    Type::I64
                                } else {
                                    t
                                };
                                em.widen_pairs(f, b01, from, to, false)
                            }
                        }
                        Some(Widen::ExtendMasked { mask, src, signed, invert }) => {
                            let from = f.value_type(src);
                            let mshape = em.plan.shape_for(from);
                            let mvty = mshape.vec_type();
                            let mut m = em.vecs[&f.resolve(mask)][u as usize];
                            if invert {
                                m = push(f, &mut em.vb_insts, InstData::VUnary { op: UnaryOp::Bnot, shape: mshape, arg: m }, mvty);
                            }
                            let vs = em.vec(f, src, u);
                            let masked = push(
                                f,
                                &mut em.vb_insts,
                                InstData::VBinary { op: BinaryOp::Band, shape: mshape, args: [vs, m] },
                                mvty,
                            );
                            let to = if em.plan.psadbw_widen && !signed && from == Type::I8 && t == Type::I32 {
                                Type::I64
                            } else {
                                t
                            };
                            em.widen_pairs(f, masked, from, to, signed)
                        }
                        None => {
                            if raw_mask_sub {
                                let mut m = em.vecs[&f.resolve(input)][u as usize];
                                if raw_mask_inv {
                                    m = push(f, &mut em.vb_insts, InstData::VUnary { op: UnaryOp::Bnot, shape, arg: m }, vty);
                                }
                                m
                            } else {
                                em.vec(f, input, u)
                            }
                        }
                    };
                    if let Some(pm) = partial_mask {
                        vx = match op {
                            BinaryOp::Iadd | BinaryOp::Isub => {
                                push(f, &mut em.vb_insts, InstData::VBinary { op: BinaryOp::Band, shape, args: [vx, pm] }, Type::V128)
                            }
                            _ => push(f, &mut em.vb_insts, InstData::VSelect { args: [pm, vx, init] }, Type::V128),
                        };
                    }
                    vxs[u as usize] = vx;
                }
                // `r - a - b` is `r - (a + b)`; the other operations pair with themselves.
                let pair_op = if update_op == BinaryOp::Isub { BinaryOp::Iadd } else { update_op };
                let na = nacc(k);
                for u in 0..na {
                    let mut vx = vxs[u as usize];
                    if na < uf {
                        let hi = vxs[(u + na) as usize];
                        vx = push(f, &mut em.vb_insts, InstData::VBinary { op: pair_op, shape, args: [vx, hi] }, vty);
                    }
                    vacc_next[k][u as usize] =
                        push(f, &mut em.vb_insts, InstData::VBinary { op: update_op, shape, args: [vacc[k][u as usize], vx] }, vty);
                }
                acc_init[k] = [init; MAX_UF];
            }
            ParamKind::ZeroRed { val, .. } => {
                let vt = f.value_type(val);
                let shape = red_shape(f, k);
                let vty = shape.vec_type();
                let active_bits = vf * vt.bits();
                let partial_mask = (active_bits < 128).then(|| em.vconst(f, (1u128 << active_bits) - 1));
                let vvs: SmallVec<[Value; MAX_UF]> = (0..uf)
                    .map(|u| {
                        let vv = em.vec(f, val, u);
                        match partial_mask {
                            Some(pm) => push(f, &mut em.vb_insts, InstData::VBinary { op: BinaryOp::Band, shape, args: [vv, pm] }, Type::V128),
                            None => vv,
                        }
                    })
                    .collect();
                let na = nacc(k);
                for u in 0..na {
                    let mut vv = vvs[u as usize];
                    if na < uf {
                        let hi = vvs[(u + na) as usize];
                        vv = push(f, &mut em.vb_insts, InstData::VBinary { op: BinaryOp::Bor, shape, args: [vv, hi] }, vty);
                    }
                    vacc_next[k][u as usize] =
                        push(f, &mut em.vb_insts, InstData::VBinary { op: BinaryOp::Bor, shape, args: [vacc[k][u as usize], vv] }, vty);
                }
                let z = em.vconst_of(f, vty, 0, 0);
                acc_init[k] = [z; MAX_UF];
            }
            ParamKind::OrderedFpRed { op, x, upd, acc_lhs } => {
                let t = lane_ty_of(f, upd);
                let shape = plan.shape_for(t);
                let mut acc = vacc[k][0];
                for u in 0..uf {
                    let vx = em.vec(f, x, u);
                    for lane in 0..vf {
                        let elem = push(
                            f,
                            &mut em.vb_insts,
                            InstData::ExtractLane { shape, lane: lane as u8, arg: vx },
                            t,
                        );
                        let args = if acc_lhs { [acc, elem] } else { [elem, acc] };
                        acc = push(f, &mut em.vb_insts, InstData::Binary { op, args }, t);
                    }
                }
                vacc_next[k][0] = acc;
                acc_init[k][0] = em.gparams[k];
            }
            _ => {}
        }
    }
    // Vector loop latch.
    let mut next_iv = vec![Value::INVALID; hparams.len()];
    for (k, pk) in plan.params.iter().enumerate() {
        if let ParamKind::Ind { step } = *pk {
            let t = ptys[k];
            let inc = konst(f, &mut em.vb_insts, t, mask(t, (step as i128 * vw as i128) as u128));
            next_iv[k] = push(f, &mut em.vb_insts, InstData::Binary { op: BinaryOp::Iadd, args: [em.vparams[k], inc] }, t);
        }
    }
    let cont = push(f, &mut em.vb_insts, InstData::Icmp { cc: IntCC::Ne, args: [next_iv[plan.iv], ind_end[plan.iv]] }, Type::I8);
    let mut loop_args: Vec<Value> = Vec::new();
    let mut init_args: Vec<Value> = Vec::new();
    let mut iv_loop_pos: Option<usize> = None;
    for (k, pk) in plan.params.iter().enumerate() {
        match pk {
            ParamKind::Ind { .. } => {
                if k == plan.iv {
                    iv_loop_pos = Some(init_args.len());
                }
                loop_args.push(next_iv[k]);
                init_args.push(em.gparams[k]);
            }
            ParamKind::Red { .. } | ParamKind::ZeroRed { .. } | ParamKind::OrderedFpRed { .. } => {
                for u in 0..nacc(k) as usize {
                    loop_args.push(vacc_next[k][u]);
                    init_args.push(acc_init[k][u]);
                }
            }
            ParamKind::Same => {}
        }
    }
    // Wave 29.4 (Lean T23, T25–T27): append carried vector-ramp init/backedge args
    // in exact deterministic insertion order matching `f.append_block_param(vb, vty)`.
    // Ramps are loop-private (never placed in `final_args` or scalar exits).
    for ri in 0..em.ramps.len() {
        let (param, init, shape, ty, stride) = {
            let r = &em.ramps[ri];
            (r.param, r.init, r.shape, r.ty, r.stride)
        };
        let step_bits = mask(ty, (stride as i128).wrapping_mul(vw as i128) as u128);
        let v_next = if step_bits == 0 {
            param
        } else {
            let sv = em.vsplat_const(f, shape, step_bits);
            push(f, &mut em.vb_insts, InstData::VBinary { op: BinaryOp::Iadd, shape, args: [param, sv] }, shape.vec_type())
        };
        init_args.push(init);
        loop_args.push(v_next);
    }
    let then_dest = f.block_call(vb, &loop_args);
    let else_dest = f.block_call(mid, &[]);
    let bi = f.make_inst(InstData::Brif { cond: cont, then_dest, else_dest }, &[]);
    em.vb_insts.push(bi);

    // Promote a single-base indexed vector loop (`[base + iv * esz]`) to a
    // direct pointer IV (`ptr += vw * esz; ptr != ptr_end`) when `K * esz`
    // provably cannot wrap the pointer width, avoiding scaled SIB addressing
    // in the hot vector loop.
    if plan.params.iter().filter(|pk| matches!(pk, ParamKind::Ind { .. })).count() == 1
        && step == 1
        && ivt == f.ptr_ty()
        && let Some(iv_pos) = iv_loop_pos
        && let Some(iv_next_inst) = f.value_inst(next_iv[plan.iv])
        && let Some(cont_inst) = f.value_inst(cont)
    {
        let iv_param = em.vparams[plan.iv];
        let iv_next = next_iv[plan.iv];
        let in_vb = |v: Value| -> bool {
            let v = f.resolve(v);
            match f.value_def(v) {
                ValueDef::Param(b, _) => b == vb,
                ValueDef::Result(di, _) => em.vb_insts.contains(&di),
                ValueDef::Alias(_) => false,
            }
        };
        let mut scale_shifts: SmallVec<[(Inst, Value, u32); 4]> = SmallVec::new();
        let mut addr_insts: SmallVec<[(Inst, Value, Value, u32); 4]> = SmallVec::new();
        let mut ok = true;
        for &inst in &em.vb_insts {
            if inst == iv_next_inst || inst == cont_inst || inst == bi {
                continue;
            }
            let mut uses_iv = false;
            let mut uses_next = false;
            f.for_each_arg(inst, |a| {
                let a = f.resolve(a);
                if a == iv_param { uses_iv = true; }
                if a == iv_next { uses_next = true; }
            });
            if uses_next {
                ok = false;
                break;
            }
            if !uses_iv {
                continue;
            }
            match *f.inst(inst) {
                InstData::Binary { op: BinaryOp::Iadd, args: [a, b] } if f.value_type(f.first_result(inst)) == ivt => {
                    let (ra, rb) = (f.resolve(a), f.resolve(b));
                    let other = if ra == iv_param && rb != iv_param {
                        rb
                    } else if rb == iv_param && ra != iv_param {
                        ra
                    } else {
                        ok = false;
                        break;
                    };
                    if in_vb(other) {
                        ok = false;
                        break;
                    }
                    addr_insts.push((inst, f.first_result(inst), other, 0));
                }
                InstData::Binary { op: BinaryOp::Ishl, args: [a, b] }
                    if f.resolve(a) == iv_param
                        && f.value_type(f.first_result(inst)) == ivt
                        && let Some((_, s)) = iconst_of(f, b)
                        && (1..=3).contains(&s) =>
                {
                    scale_shifts.push((inst, f.first_result(inst), s as u32));
                }
                InstData::Binary { op: BinaryOp::Imul, args: [a, b] }
                    if f.value_type(f.first_result(inst)) == ivt =>
                {
                    let (ra, rb) = (f.resolve(a), f.resolve(b));
                    let k = if ra == iv_param { iconst_of(f, rb) } else if rb == iv_param { iconst_of(f, ra) } else { None };
                    if let Some((_, c)) = k && c.is_power_of_two() && (1..=3).contains(&c.trailing_zeros()) {
                        scale_shifts.push((inst, f.first_result(inst), c.trailing_zeros()));
                    } else {
                        ok = false;
                        break;
                    }
                }
                _ => {
                    ok = false;
                    break;
                }
            }
        }
        if ok && !scale_shifts.is_empty() {
            for &inst in &em.vb_insts {
                if inst == iv_next_inst || inst == cont_inst || inst == bi {
                    continue;
                }
                let mut matched_scale: Option<(Value, u32)> = None;
                let mut multi = false;
                f.for_each_arg(inst, |a| {
                    let a = f.resolve(a);
                    if let Some(&(_, sv, sh)) = scale_shifts.iter().find(|&&(_, sv, _)| sv == a) {
                        if matched_scale.is_some() { multi = true; }
                        matched_scale = Some((sv, sh));
                    }
                });
                if multi {
                    ok = false;
                    break;
                }
                let Some((sv, sh)) = matched_scale else { continue };
                match *f.inst(inst) {
                    InstData::Binary { op: BinaryOp::Iadd, args: [a, b] } if f.value_type(f.first_result(inst)) == ivt => {
                        let (ra, rb) = (f.resolve(a), f.resolve(b));
                        let other = if ra == sv { rb } else { ra };
                        if in_vb(other) {
                            ok = false;
                            break;
                        }
                        addr_insts.push((inst, f.first_result(inst), other, sh));
                    }
                    _ => {
                        ok = false;
                        break;
                    }
                }
            }
        }
        if ok
            && let Some(&(_, _, base, shift)) = addr_insts.first()
            && addr_insts.iter().all(|&(_, _, b, sh)| b == base && sh == shift)
        {
            let esz = 1u128 << shift;
            let ptr_max = mask(ivt, u128::MAX);
            let no_wrap = if shift == 0 {
                true
            } else {
                let bound_ok = match plan.cc {
                    IntCC::Ult => true,
                    IntCC::Ne => iconst_of(f, p0).is_some_and(|(_, c)| c == 0),
                    _ => false,
                };
                bound_ok && crate::instcombine::umax_upto(f, n, 0, 4) <= ptr_max / esz
            };
            if no_wrap {
                let p0_zero = iconst_of(f, p0).is_some_and(|(_, c)| c == 0);
                let (ptr_init, ptr_end) = if shift == 0 {
                    let init = if p0_zero {
                        base
                    } else {
                        push(f, &mut em.vph_insts, InstData::Binary { op: BinaryOp::Iadd, args: [base, p0] }, ivt)
                    };
                    let end = push(f, &mut em.vph_insts, InstData::Binary { op: BinaryOp::Iadd, args: [base, ind_end[plan.iv]] }, ivt);
                    (init, end)
                } else {
                    let sh = konst(f, &mut em.vph_insts, ivt, shift as u128);
                    let init = if p0_zero {
                        base
                    } else {
                        let off0 = push(f, &mut em.vph_insts, InstData::Binary { op: BinaryOp::Ishl, args: [p0, sh] }, ivt);
                        push(f, &mut em.vph_insts, InstData::Binary { op: BinaryOp::Iadd, args: [base, off0] }, ivt)
                    };
                    let off_end = push(f, &mut em.vph_insts, InstData::Binary { op: BinaryOp::Ishl, args: [ind_end[plan.iv], sh] }, ivt);
                    let end = push(f, &mut em.vph_insts, InstData::Binary { op: BinaryOp::Iadd, args: [base, off_end] }, ivt);
                    (init, end)
                };
                init_args[iv_pos] = ptr_init;
                let addr_vals: SmallVec<[Value; 4]> = addr_insts.iter().map(|&(_, av, _, _)| av).collect();
                let dead_insts: SmallVec<[Inst; 8]> = addr_insts
                    .iter()
                    .map(|&(ai, _, _, _)| ai)
                    .chain(scale_shifts.iter().map(|&(si, _, _)| si))
                    .collect();
                for &inst in &em.vb_insts {
                    if dead_insts.contains(&inst) {
                        continue;
                    }
                    f.map_args(inst, |v| if addr_vals.contains(&v) { iv_param } else { v });
                }
                em.vb_insts.retain(|i| !dead_insts.contains(i));
                let pos_next = em.vb_insts.iter().position(|&i| i == iv_next_inst).unwrap();
                let (inc_i, new_inc) = make_const(f, ivt, mask(ivt, (vw as u128) << shift)).expect("scalar constant");
                em.vb_insts.insert(pos_next, inc_i);
                *f.inst_mut(iv_next_inst) = InstData::Binary { op: BinaryOp::Iadd, args: [iv_param, new_inc] };
                *f.inst_mut(cont_inst) = InstData::Icmp { cc: IntCC::Ne, args: [iv_next, ptr_end] };
                next_iv[plan.iv] = ind_end[plan.iv];
            }
        }
    }

    // ---- middle block: reduce, re-enter the scalar loop.
    let mut mid_insts: Vec<Inst> = Vec::new();
    // The parts' accumulators as one: `(a0 op a1) op (a2 op a3)`.
    let join = |f: &mut Function, out: &mut Vec<Inst>, op: BinaryOp, shape: VecShape, parts: &[Value; MAX_UF], n: u32| {
        let vty = shape.vec_type();
        let mut vs: SmallVec<[Value; MAX_UF]> = parts[..n as usize].iter().copied().collect();
        while vs.len() > 1 {
            vs = vs.chunks(2).map(|c| match *c {
                [a, b] => push(f, out, InstData::VBinary { op, shape, args: [a, b] }, vty),
                _ => c[0],
            }).collect();
        }
        vs[0]
    };
    let mut final_args: Vec<Value> = Vec::new();
    for (k, pk) in plan.params.iter().enumerate() {
        match *pk {
            ParamKind::Ind { .. } => final_args.push(next_iv[k]),
            ParamKind::Same => final_args.push(em.gparams[k]),
            ParamKind::Red { op, upd, .. } => {
                let t = lane_ty_of(f, upd);
                let shape = red_shape(f, k);
                let comb = if op == BinaryOp::Isub { BinaryOp::Iadd } else { op };
                let v = join(f, &mut mid_insts, comb, shape, &vacc_next[k], nacc(k));
                let r = push(f, &mut mid_insts, InstData::VReduce { op: comb, shape, arg: v }, t);
                let neg_acc = matches!(plan.widen[k], Some(Widen::ExtendMask { .. }))
                    && !plan.psadbw_widen
                    && plan.vec_bits == 128;
                let fin = match op {
                    BinaryOp::Iadd if neg_acc => {
                        push(f, &mut mid_insts, InstData::Binary { op: BinaryOp::Isub, args: [em.gparams[k], r] }, t)
                    }
                    BinaryOp::Iadd | BinaryOp::Isub => {
                        push(f, &mut mid_insts, InstData::Binary { op: BinaryOp::Iadd, args: [em.gparams[k], r] }, t)
                    }
                    BinaryOp::Bxor | BinaryOp::Imul => push(f, &mut mid_insts, InstData::Binary { op, args: [em.gparams[k], r] }, t),
                    _ => r,
                };
                final_args.push(fin);
            }
            ParamKind::ZeroRed { kind, val, .. } => {
                let vt = f.value_type(val);
                let shape = red_shape(f, k);
                let pt = ptys[k];
                let v = join(f, &mut mid_insts, BinaryOp::Bor, shape, &vacc_next[k], nacc(k));
                let rmax = push(f, &mut mid_insts, InstData::VReduce { op: BinaryOp::Umax, shape, arg: v }, vt);
                let z = konst(f, &mut mid_insts, vt, 0);
                let fin = match kind {
                    ZeroRedKind::AllZeroAnd => {
                        let az = push(f, &mut mid_insts, InstData::Icmp { cc: IntCC::Eq, args: [rmax, z] }, Type::I8);
                        push(f, &mut mid_insts, InstData::Binary { op: BinaryOp::Band, args: [em.gparams[k], az] }, pt)
                    }
                    ZeroRedKind::AllZeroSelect => {
                        let az = push(f, &mut mid_insts, InstData::Icmp { cc: IntCC::Eq, args: [rmax, z] }, Type::I8);
                        let pz = konst(f, &mut mid_insts, pt, 0);
                        push(f, &mut mid_insts, InstData::Select { cond: az, args: [em.gparams[k], pz] }, pt)
                    }
                    ZeroRedKind::AnyNonZeroOr => {
                        let nz = push(f, &mut mid_insts, InstData::Icmp { cc: IntCC::Ne, args: [rmax, z] }, Type::I8);
                        push(f, &mut mid_insts, InstData::Binary { op: BinaryOp::Bor, args: [em.gparams[k], nz] }, pt)
                    }
                    ZeroRedKind::AnyNonZeroSelect => {
                        let nz = push(f, &mut mid_insts, InstData::Icmp { cc: IntCC::Ne, args: [rmax, z] }, Type::I8);
                        let p1 = konst(f, &mut mid_insts, pt, 1);
                        push(f, &mut mid_insts, InstData::Select { cond: nz, args: [p1, em.gparams[k]] }, pt)
                    }
                };
                final_args.push(fin);
            }
            ParamKind::OrderedFpRed { .. } => final_args.push(vacc_next[k][0]),
        }
    }
    let dest = f.block_call(rest, &final_args);
    let j = match &plan.exit {
        None => f.make_inst(InstData::Jump { dest }, &[]),
        // The test of the last vector iteration, on the value its induction reached.
        Some((exit, args)) => {
            let stay = push(f, &mut mid_insts, InstData::Icmp { cc: plan.cc, args: [next_iv[plan.iv], n] }, Type::I8);
            let args: SmallVec<[Value; 4]> = args.iter().map(|a| match *a {
                ExitArg::Inv(v) => v,
                ExitArg::Next(k) => final_args[k],
            }).collect();
            let leave = f.block_call(*exit, &args);
            f.make_inst(InstData::Brif { cond: stay, then_dest: dest, else_dest: leave }, &[])
        }
    };
    mid_insts.push(j);
    // Vector preheader.
    let dest = f.block_call(vb, &init_args);
    let j = f.make_inst(InstData::Jump { dest }, &[]);
    em.vph_insts.push(j);
    // Guard terminator.
    let then_dest = f.block_call(vph, &[]);
    let else_dest = f.block_call(rest, &em.gparams.clone());
    let t = f.make_inst(InstData::Brif { cond: guard, then_dest, else_dest }, &[]);
    em.g_insts.push(t);

    f.blocks[g.index()].insts = std::mem::take(&mut em.g_insts);
    f.blocks[vph.index()].insts = std::mem::take(&mut em.vph_insts);
    f.blocks[vb.index()].insts = std::mem::take(&mut em.vb_insts);
    f.blocks[mid.index()].insts = mid_insts;
    let pos = f.layout.iter().position(|&x| x == rest).unwrap();
    f.layout.splice(pos..pos, [g, vph, vb, mid]);
    g
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Val, check_refines, run_outcome};
    use forge_ir::{parse::parse_module, verify::verify_module};

    const LOOP: &str = r#"
data @bytes local data align 16 zero 192
func @kernel(i64, i64, i64) local {
block0(dst: i64, src: i64, n: i64):
  zero = iconst.i64 0
  jump block1(zero)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  shift = iconst.i64 2
  offset = ishl i, shift
  from = iadd src, offset
  to = iadd dst, offset
  x = load.i32 aligned from
  seven = iconst.i32 7
  y = iadd x, seven
  store aligned y, to
  one = iconst.i64 1
  next = iadd i, one
  jump block1(next)
block3:
  return
}
func @drive(i64, i64) export {
block0(displacement: i64, n: i64):
  src = symbol_addr @bytes
  dst = iadd src, displacement
  call @kernel(dst, src, n)
  return
}
"#;

    fn optimize(source: &str) -> (Module, Module, bool) {
        let original = parse_module(source).unwrap();
        verify_module(&original).unwrap();
        let mut optimized = original.clone();
        let cx = PassCtx { decls: &optimized.decls, level: crate::OptLevel::O2, attrs: None };
        let kernel = optimized.decls.func_by_name("kernel").unwrap();
        let changed = crate::run_pass("loop_vectorize", optimized.bodies[kernel.index()].as_mut().unwrap(), &cx);
        verify_module(&optimized).unwrap();
        (original, optimized, changed)
    }

    fn check(source: &str, overlap_checks: usize, displacements: &[i64]) {
        let (original, optimized, changed) = optimize(source);
        assert!(changed);
        let f = optimized.body(optimized.decls.func_by_name("kernel").unwrap()).unwrap();
        let checks = f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Icmp { cc: IntCC::Ule, .. }));
        assert_eq!(checks.count(), overlap_checks, "{f}");
        assert!(f.layout_insts().any(|(_, i)| matches!(*f.inst(i), InstData::Load { ty: Type::V128, flags, .. }
            if !flags.contains(MemFlags::ALIGNED) && !flags.contains(MemFlags::BOOL))));
        let driver = original.decls.func_by_name("drive").unwrap();
        for &displacement in displacements {
            for n in [0, 1, 7, 8, 9, 16] {
                let args = [Val::i64(displacement), Val::i64(n)];
                let before = run_outcome(&original, driver, &args, 1000);
                assert!(before.result.is_ok());
                check_refines(&before, &run_outcome(&optimized, driver, &args, 1000)).unwrap();
            }
        }
    }

    #[test]
    fn distinct_noalias_arguments_need_no_range_checks() {
        let restricted = LOOP.replace("block0(dst:", "  noalias_args 0 1\nblock0(dst:");
        check(&restricted, 0, &[64]);
        let boolean_load = restricted.replace("load.i32 aligned", "load.i32 bool aligned");
        check(&boolean_load, 0, &[64]);
    }

    #[test]
    fn overlapping_loop_ranges_still_need_a_guard() {
        check(LOOP, 2, &[0, 4, 64]);
        let same_root = LOOP.replace("block0(dst:", "  noalias_args 0\nblock0(dst:")
            .replace("from = iadd src, offset", "from = iadd dst, offset")
            .replace("store aligned y, to", "store aligned y, to+32");
        check(&same_root, 2, &[0, 64]);
        // At +4 (< 16 * uf = 32), the ranges overlap whenever K != 0: keep scalar.
        let always_overlapping = same_root.replace("store aligned y, to+32", "store aligned y, to+4");
        assert!(!optimize(&always_overlapping).2);
    }

    #[test]
    fn volatile_reads_block_vectorization_even_when_unused() {
        let source = LOOP.replace("  x = load", "  observed = load.i32 volatile from\n  x = load");
        assert!(!optimize(&source).2);
    }

    #[test]
    fn simd_widens_packed_unsigned_loads_in_reductions() {
        let source = r#"
data @samples local rodata align 1 = "\00\00\00\00\ff\ff\ff\ff\00\00\00\80\ff\ff\ff\7f\42\00\00\00\00\00\00\80\01\00\00\00\ff\ff\ff\ff\02\00\00\00"
func @kernel(PTR, PTR) -> i64 export {
block0(p: PTR, end: PTR):
  zero = iconst.i64 0
  jump block1(p, zero, zero, zero)
block1(cur: PTR, sum: i64, squares: i64, count: i64):
  ptr = nonnull.PTR cur
  more = icmp ne ptr, end
  brif more, block2, block3
block2:
  x = load.i32 cur
  wide = uext.i64 x
  sq = imul wide, wide
  cut = iconst.i64 2147483648
  large = icmp uge wide, cut
  bit = uext.i64 large
  s1 = iadd sum, wide
  s2 = iadd squares, sq
  s3 = iadd count, bit
  four = iconst.PTR 4
  next = iadd ptr, four
  jump block1(next, s1, s2, s3)
block3:
  t = bxor sum, squares
  r = bxor t, count
  return r
}
func @drive(PTR) -> i64 export {
block0(n: PTR):
  base = symbol_addr @samples
  shift = iconst.PTR 2
  len = ishl n, shift
  end = iadd base, len
  r = call @kernel(base, end)
  return r
}
"#;
        for (target, prefix, pty, vectorized) in [
            ("x86_64-unknown-linux-gnu", "", "i64", true),
            ("wasm32-unknown-unknown", "ptr32\n", "i32", false),
            ("wasm32-unknown-unknown", "ptr32\nwasm_simd\n", "i32", true),
        ] {
            let original = parse_module(&format!("{prefix}{}", source.replace("PTR", pty))).unwrap();
            verify_module(&original).unwrap();
            let mut optimized = original.clone();
            crate::optimize_module_hooked_for_target(&mut optimized, crate::OptLevel::O3, None, target, crate::InlinePolicy::Default);
            verify_module(&optimized).unwrap();
            let kernel = optimized.body(optimized.decls.func_by_name("kernel").unwrap()).unwrap();
            assert_eq!(kernel.layout_insts().any(|(_, i)| matches!(*kernel.inst(i), InstData::VBinary { op: BinaryOp::Imul, shape: VecShape::I64x2, .. })), vectorized, "{kernel}");
            // The interpreter's data addresses are above the wasm32 range.
            if pty == "i32" {
                continue;
            }
            let drive = original.decls.func_by_name("drive").unwrap();
            for n in 0..=9 {
                let args = [Val::i64(n)];
                let before = run_outcome(&original, drive, &args, 1000);
                assert!(before.result.is_ok());
                check_refines(&before, &run_outcome(&optimized, drive, &args, 1000)).unwrap();
            }
        }
    }

    /// `kernel(dst, src, n)` with both pointers `noalias`: an outer loop hands
    /// `p` (at first `dst`) along, the inner one stores `src[i] + 7` through
    /// `p[i + 1]`.
    fn carried(params: &str, entry: &str, latch: &str, setup: &str) -> String {
        format!(r#"
data @bytes local data align 16 zero 512
data @cell local data align 8 zero 8
func @kernel(i64, i64, i64) local {{
  noalias_args 0 1
block0(dst: i64, src: i64, n: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
{setup}  jump block1(zero, {entry})
block1(round: i64, {params}):
  outer = iconst.i64 16
  again = icmp ult round, outer
  brif again, block2(zero), block5
block2(i: i64):
  go = icmp ult i, n
  brif go, block3, block4
block3:
  shift = iconst.i64 2
  offset = ishl i, shift
  from = iadd src, offset
  to = iadd p0, offset
  x = load.i32 from
  seven = iconst.i32 7
  y = iadd x, seven
  store y, to+4
  next = iadd i, one
  jump block2(next)
block4:
  following = iadd round, one
  {latch}
block5:
  return
}}
func @drive(i64, i64) export {{
block0(displacement: i64, n: i64):
  src = symbol_addr @bytes
  dst = iadd src, displacement
  call @kernel(dst, src, n)
  return
}}
"#)
    }

    fn check_carried(source: &str, checks: usize) {
        let (original, optimized, changed) = optimize(source);
        assert!(changed);
        let f = optimized.body(optimized.decls.func_by_name("kernel").unwrap()).unwrap();
        let found = f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Icmp { cc: IntCC::Ule, .. })).count();
        assert_eq!(found, checks, "{f}");
        let driver = original.decls.func_by_name("drive").unwrap();
        for n in [0, 7, 8, 17, 32] {
            let args = [Val::i64(256), Val::i64(n)];
            let before = run_outcome(&original, driver, &args, 100_000);
            assert!(before.result.is_ok());
            check_refines(&before, &run_outcome(&optimized, driver, &args, 100_000)).unwrap();
        }
    }

    #[test]
    fn a_long_chain_of_loop_params_reaching_the_source_keeps_the_guard() {
        // `p0` is `dst` for eleven rounds, then `src`: the facts need one
        // round of propagation per link.
        let params: Vec<_> = (0..12).map(|k| format!("p{k}: i64")).collect();
        let shifted: Vec<_> = (1..12).chain([11]).map(|k| format!("p{k}")).collect();
        let latch = format!("jump block1(following, {})", shifted.join(", "));
        let entry = format!("{}src", "dst, ".repeat(11));
        check_carried(&carried(&params.join(", "), &entry, &latch, ""), 2);
        // The same chain without the second source needs none.
        check_carried(&carried(&params.join(", "), &format!("{}dst", "dst, ".repeat(11)), &latch, ""), 0);
    }

    #[test]
    fn a_reloaded_pointer_merged_with_a_param_keeps_the_guard() {
        // The entry edge carries `src` through memory: no root of its own.
        let setup = "  slot = symbol_addr @cell\n  store src, slot\n  reloaded = load.i64 slot\n";
        check_carried(&carried("p0: i64", "reloaded", "jump block1(following, dst)", setup), 2);
        let direct = "jump block1(following, src)";
        check_carried(&carried("p0: i64", "dst", direct, ""), 2);
    }

    #[test]
    fn a_pointer_difference_keeps_the_guard() {
        // `dst + (src - dst)` is `src`.
        let latch = "gap = isub src, dst\n  across = iadd dst, gap\n  jump block1(following, across)";
        check_carried(&carried("p0: i64", "dst", latch, ""), 2);
    }

    /// A wasm32 loop `dst[i] = src[i] OP k` (`u32` lanes) and a reduction
    /// `acc = RED(acc, src[i])`, through `loop_vectorize`.
    fn wasm32_kernel(op: &str, red: &str) -> String {
        format!(
            r#"
ptr32
wasm_simd
func @kernel(i32, i32, i32) -> i32 export {{
block0(src: i32, dst: i32, n: i32):
  zero = iconst.i32 0
  jump block1(zero, zero)
block1(i: i32, acc: i32):
  more = icmp ult i, n
  brif more, block2, block3
block2:
  two = iconst.i32 2
  offset = ishl i, two
  from = iadd src, offset
  to = iadd dst, offset
  x = load.i32 aligned notrap from
  k = iconst.i32 3
  y = {op} x, k
  store aligned notrap y, to
  acc2 = {red} acc, x
  one = iconst.i32 1
  next = iadd i, one
  jump block1(next, acc2)
block3:
  return acc
}}
"#
        )
    }

    fn wasm32_vectorized(op: &str, red: &str) -> bool {
        let mut m = parse_module(&wasm32_kernel(op, red)).unwrap();
        verify_module(&m).unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        let k = m.decls.func_by_name("kernel").unwrap();
        let f = m.bodies[k.index()].as_mut().unwrap();
        let changed = crate::run_pass("loop_vectorize", f, &cx);
        verify_module(&m).unwrap();
        let f = m.body(m.decls.func_by_name("kernel").unwrap()).unwrap();
        for (_, i) in f.layout_insts() {
            assert!(wasm_simd_ok(f.inst(i)), "{:?} does not lower on wasm32:\n{f}", f.inst(i));
        }
        changed
    }

    #[test]
    fn wasm32_vectorizes_only_what_simd128_lowers() {
        assert!(wasm32_vectorized("iadd", "iadd"));
        assert!(wasm32_vectorized("bxor", "isub"));
        // No SIMD128 lane shifts in the backend; no signed min/max reductions.
        assert!(!wasm32_vectorized("ushr", "iadd"));
        assert!(!wasm32_vectorized("ishl", "iadd"));
        assert!(!wasm32_vectorized("sshr", "iadd"));
        assert!(!wasm32_vectorized("iadd", "smin"));
        assert!(!wasm32_vectorized("iadd", "smax"));
        // Wave 29.2: unsigned min/max reductions now lower natively on wasm32 SIMD128.
        assert!(wasm32_vectorized("iadd", "umin"));
        assert!(wasm32_vectorized("iadd", "umax"));
    }

    #[test]
    fn wasm32_vectorizes_only_with_simd128() {
        let v128_ops = |source: &str| {
            let mut m = parse_module(source).unwrap();
            crate::optimize_module(&mut m, crate::OptLevel::O3);
            verify_module(&m).unwrap();
            let f = m.body(m.decls.func_by_name("kernel").unwrap()).unwrap();
            f.layout_insts().filter(|&(_, i)| f.num_results(i) == 1 && f.value_type(f.first_result(i)) == Type::V128).count()
        };
        let with = wasm32_kernel("iadd", "iadd");
        assert!(v128_ops(&with) > 0);
        assert_eq!(v128_ops(&with.replace("wasm_simd\n", "")), 0);
    }

    /// The exported functions of `source` after the whole O3 pipeline.
    fn o3(source: &str) -> (Module, Module) {
        let original = parse_module(source).unwrap();
        let mut optimized = original.clone();
        crate::optimize_module(&mut optimized, crate::OptLevel::O3);
        verify_module(&optimized).unwrap();
        (original, optimized)
    }

    const ZIP: &str = r#"
data @bytes local data align 16 zero 2048
func @zip(i64, i64, i64) -> i64 export {
block0(src: i64, dst: i64, n: i64):
  three = iconst.i64 3
  len = ishl n, three
  end = iadd src, len
  zero = iconst.i64 0
  jump block1(src, dst, zero)
block1(p: i64, q: i64, i: i64):
  done = icmp eq p, end
  brif done, block3, block2
block2:
  x = load.i64 notrap p
  y = imul i, three
  z = iadd x, y
  store notrap z, q
  step = iconst.i64 8
  p2 = iadd p, step
  q2 = iadd q, step
  one = iconst.i64 1
  i2 = iadd i, one
  jump block1(p2, q2, i2)
block3:
  return i
}
func @drive(i64, i64) -> i64 export {
block0(displacement: i64, n: i64):
  src = symbol_addr @bytes
  dst = iadd src, displacement
  r = call @zip(src, dst, n)
  return r
}
"#;

    #[test]
    fn o3_vectorizes_a_pointer_zip_and_leaves_its_tail_alone() {
        let (original, optimized) = o3(ZIP);
        let f = optimized.body(optimized.decls.func_by_name("zip").unwrap()).unwrap();
        let loads = |ty: Type| f.layout_insts().filter(|&(_, i)| matches!(*f.inst(i), InstData::Load { ty: t, .. } if t == ty)).count();
        assert!(loads(Type::V128) >= 1, "{f}");
        // One scalar load: the rest is not unrolled.
        assert_eq!(loads(Type::I64), 1, "{f}");
        let driver = original.decls.func_by_name("drive").unwrap();
        for displacement in [0, 8, 24, 1024] {
            for n in (0..20).chain([63, 64, 65]) {
                let args = [Val::i64(displacement), Val::i64(n)];
                let before = run_outcome(&original, driver, &args, 10_000);
                assert!(before.result.is_ok());
                check_refines(&before, &run_outcome(&optimized, driver, &args, 10_000)).unwrap();
            }
        }
    }

    #[test]
    fn o3_still_unrolls_what_the_vectorizer_declines() {
        // Float reductions keep their order.
        let source = r#"
func @sum(i64, i64) -> f64 export {
block0(p0: i64, end: i64):
  zero = fconst.f64 0x0
  jump block1(p0, zero)
block1(p: i64, acc: f64):
  more = icmp ne p, end
  brif more, block2, block3
block2:
  x = load.f64 p
  sum = fadd acc, x
  step = iconst.i64 8
  next = iadd p, step
  jump block1(next, sum)
block3:
  return acc
}"#;
        let (_, optimized) = o3(source);
        let f = optimized.bodies[0].as_ref().unwrap();
        let loads = f.layout_insts().filter(|&(_, i)| matches!(*f.inst(i), InstData::Load { ty: Type::F64, .. })).count();
        assert_eq!(loads, 5, "{f}");
    }

    #[test]
    fn cold_loops_are_not_vectorized() {
        assert!(!optimize(&LOOP.replace("block2:", "block2: cold")).2);
    }

    /// Element type, its shift, and the IR bytes of a value, for the bounds-checked kernels.
    #[derive(Copy, Clone)]
    enum Elem {
        F64,
        F32,
        I32,
    }

    impl Elem {
        fn ty(self) -> &'static str {
            match self {
                Elem::F64 => "f64",
                Elem::F32 => "f32",
                Elem::I32 => "i32",
            }
        }
        fn shift(self) -> u32 {
            match self {
                Elem::F64 => 3,
                Elem::F32 | Elem::I32 => 2,
            }
        }
        fn bytes(self, x: f64) -> Vec<u8> {
            match self {
                Elem::F64 => x.to_le_bytes().to_vec(),
                Elem::F32 => (x as f32).to_le_bytes().to_vec(),
                Elem::I32 => (x as i32).to_le_bytes().to_vec(),
            }
        }
        /// `r` from `x = first[i]`, `y = second[i]` and `al = buffer[i]` (`d` = 0.375 for floats).
        fn compute(self, alpha: bool) -> String {
            let d = match self {
                Elem::F64 => "  d = fconst.f64 0x3fd8000000000000\n",
                Elem::F32 => "  d = fconst.f32 0x3ec00000\n",
                Elem::I32 => return "  r = iadd x, y\n".into(),
            };
            let scale = if alpha {
                format!("  al = load.{} notrap pd\n  m = fmul al, diff\n", self.ty())
            } else {
                format!("{d}  m = fmul d, diff\n")
            };
            format!("  diff = fsub y, x\n{scale}  r = fadd x, m\n")
        }
    }

    /// rustc's bounds-checked `buf[i] = f(first[i], second[i])` (`side`: one more block on the path), run by `drive` on `@mem`.
    fn guarded(e: Elem, alpha: bool, noalias: bool, side: &str, mem: &[Vec<f64>; 3]) -> String {
        let (ty, sh, compute) = (e.ty(), e.shift(), e.compute(alpha));
        let restrict = if noalias { "  noalias_args 0 2 4\n" } else { "" };
        let (side_jump, side_block) = if side.is_empty() {
            ("block2".to_string(), String::new())
        } else {
            ("block8".to_string(), format!("block8:\n{side}"))
        };
        let data = mem_data(e, mem);
        format!(
            r#"
decl @panic_bounds(i64, i64) import
decl @panic_none() import
data @mem local data align 16 = "{data}"
func @kernel(i64, i64, i64, i64, i64, i64, i64) local {{
{restrict}block0(buf: i64, nbuf: i64, a: i64, na: i64, b: i64, nb: i64, sel: i64):
  zero = iconst.i64 0
  jump block1(zero)
block1(i: i64):
  go = icmp ugt nbuf, i
  brif go, block4, block5
block2:
  sh = iconst.i64 {sh}
  off = ishl i, sh
  pa = iadd a, off
  x = load.{ty} notrap pa
  okb = icmp ugt nb, i
  brif okb, block3, block6
block3:
  pb = iadd b, off
  y = load.{ty} notrap pb
  pd = iadd buf, off
{compute}  store notrap r, pd
  jump block1(next)
block4:
  one = iconst.i64 1
  next = iadd i, one
  oka = icmp ugt na, i
  brif oka, {side_jump}, block7
block5:
  return
block6: cold
  call @panic_bounds(i, nb)
  trap 1
block7: cold
  call @panic_bounds(i, na)
  trap 1
block9: cold
  call @panic_none()
  trap 2
{side_block}}}
func @drive(i64, i64, i64, i64, i64) export {{
block0(nbuf: i64, na: i64, nb: i64, sel: i64, disp: i64):
  buf = symbol_addr @mem
  c256 = iconst.i64 256
  a = iadd buf, c256
  b = iadd buf, disp
  call @kernel(buf, nbuf, a, na, b, nb, sel)
  return
}}
"#
        )
    }

    /// `@mem`'s bytes: each of `mem` in 256 bytes of `e`.
    fn mem_data(e: Elem, mem: &[Vec<f64>; 3]) -> String {
        let mut bytes = Vec::new();
        for part in mem {
            let mut b: Vec<u8> = part.iter().flat_map(|&x| e.bytes(x)).collect();
            b.resize(256, 0);
            bytes.extend(b);
        }
        bytes.iter().map(|b| format!("\\{b:02x}")).collect()
    }

    fn default_mem() -> [Vec<f64>; 3] {
        [
            (0..32).map(|j| 0.5 * (j % 3) as f64).collect(),
            (0..32).map(|j| j as f64 * 0.25 + 1.0).collect(),
            (0..32).map(|j| 3.0 - 1.5 * j as f64).collect(),
        ]
    }

    /// The module before and after `loop_vectorize` runs on `kernel`, and whether it changed.
    fn vectorize_kernel(source: &str) -> (Module, Module, bool) {
        let original = parse_module(source).unwrap_or_else(|e| panic!("{e}\n{source}"));
        verify_module(&original).unwrap();
        let mut optimized = original.clone();
        let cx = PassCtx { decls: &optimized.decls, level: crate::OptLevel::O2, attrs: None };
        let kernel = optimized.decls.func_by_name("kernel").unwrap();
        let changed = crate::run_pass("loop_vectorize", optimized.bodies[kernel.index()].as_mut().unwrap(), &cx);
        verify_module(&optimized).unwrap();
        (original, optimized, changed)
    }

    fn vector_ops(m: &Module) -> Vec<InstData> {
        let f = m.body(m.decls.func_by_name("kernel").unwrap()).unwrap();
        f.layout_insts().map(|(_, i)| *f.inst(i)).filter(|d| matches!(d, InstData::VBinary { .. } | InstData::VSelect { .. })).collect()
    }

    fn steps(m: &Module, args: &[Val]) -> u64 {
        let mut it = forge_interp::Interpreter::new(m);
        it.step_limit = 100_000;
        let _ = it.call(m.decls.func_by_name("drive").unwrap(), args);
        it.steps
    }

    /// Every `(nbuf, na, nb, sel)` from short to long, the checked slices shorter, equal and longer; some take the vector loop.
    fn grid(source: &str, sels: &[i64], disps: &[i64]) {
        let (original, optimized, _) = vectorize_kernel(source);
        let driver = original.decls.func_by_name("drive").unwrap();
        let (mut panics, mut faster) = (0, 0);
        for &disp in disps {
            for nbuf in [0i64, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 23, 31, 32] {
                for na in [0, 1, nbuf - 1, nbuf, nbuf + 3, nbuf / 2, 8, 32] {
                    for nb in [nbuf, 0, nbuf - 1, nbuf - 5, 2, 17, 32] {
                        let (na, nb) = (na.clamp(0, 32), nb.clamp(0, 32));
                        for &sel in sels {
                            let args = [Val::i64(nbuf), Val::i64(na), Val::i64(nb), Val::i64(sel), Val::i64(disp)];
                            let before = run_outcome(&original, driver, &args, 100_000);
                            assert!(!matches!(before.result, Err(ref t) if t.is_ub()), "{args:?}: {:?}", before.result);
                            panics += before.result.is_err() as usize;
                            let after = run_outcome(&optimized, driver, &args, 100_000);
                            check_refines(&before, &after).unwrap_or_else(|e| panic!("{args:?}: {e}"));
                            faster += (steps(&optimized, &args) * 2 < steps(&original, &args)) as usize;
                        }
                    }
                }
            }
        }
        assert!(panics > 0 && faster > 0, "{panics} panics, {faster} faster");
    }

    #[test]
    fn bounds_checked_f64_lerp_is_versioned_and_vectorized() {
        let source = guarded(Elem::F64, false, true, "", &default_mem());
        let (_, optimized, changed) = vectorize_kernel(&source);
        assert!(changed);
        let ops = vector_ops(&optimized);
        for op in [BinaryOp::Fsub, BinaryOp::Fmul, BinaryOp::Fadd] {
            assert!(ops.iter().any(|d| matches!(*d, InstData::VBinary { op: o, shape: VecShape::F64x2, .. } if o == op)), "{op:?}");
        }
        grid(&source, &[0], &[512]);
        grid(&guarded(Elem::F64, true, true, "", &default_mem()), &[0], &[512]);
    }

    #[test]
    fn bounds_checked_f32_and_i32_loops_are_vectorized() {
        for (e, shape) in [(Elem::F32, VecShape::F32x4), (Elem::I32, VecShape::I32x4)] {
            let source = guarded(e, false, true, "", &default_mem());
            let (_, optimized, changed) = vectorize_kernel(&source);
            assert!(changed);
            assert!(vector_ops(&optimized).iter().any(|d| matches!(*d, InstData::VBinary { shape: s, .. } if s == shape)));
            grid(&source, &[0], &[512]);
        }
    }

    /// 0xtlt/forge#191: `buffer = [0.0, 0.5, 1.0]`, `first = [2.0; 3]`, `second = [4.0; 2]` panics at 2 leaving `[2.0, 3.0, 1.0]`.
    #[test]
    fn a_failing_bounds_check_runs_the_scalar_loop_up_to_the_panic() {
        let mem = [vec![0.0, 0.5, 1.0], vec![2.0; 3], vec![4.0; 2]];
        let source = guarded(Elem::F64, true, true, "", &mem);
        let (original, optimized, changed) = vectorize_kernel(&source);
        assert!(changed);
        let driver = optimized.decls.func_by_name("drive").unwrap();
        let args = [Val::i64(3), Val::i64(3), Val::i64(2), Val::i64(0), Val::i64(512)];
        let after = run_outcome(&optimized, driver, &args, 10_000);
        assert_eq!(after.result, Err(forge_interp::Trap::User(1)));
        assert_eq!(after.log.len(), 1, "{:?}", after.log);
        let mem = &after.data.iter().find(|(n, _)| n == "mem").unwrap().1;
        let buf: Vec<f64> = (0..3).map(|k| f64::from_le_bytes(mem[k * 8..k * 8 + 8].try_into().unwrap())).collect();
        assert_eq!(buf, [2.0, 3.0, 1.0]);
        check_refines(&run_outcome(&original, driver, &args, 10_000), &after).unwrap();
        // The same panic inside the vector range, and in the scalar epilogue after it.
        let long = [(0..32).map(|j| (j % 3) as f64 * 0.5).collect(), vec![2.0; 32], vec![4.0; 32]];
        let (original, optimized, _) = vectorize_kernel(&guarded(Elem::F64, true, true, "", &long));
        for (n, short) in [(33, 20), (32, 31), (17, 16), (9, 8)] {
            let args = [Val::i64(n.min(32)), Val::i64(32), Val::i64(short), Val::i64(0), Val::i64(512)];
            let before = run_outcome(&original, driver, &args, 10_000);
            assert!(before.result.is_err() || n <= short);
            check_refines(&before, &run_outcome(&optimized, driver, &args, 10_000)).unwrap();
        }
    }

    #[test]
    fn loop_invariant_tests_on_the_path_are_versioned() {
        // `let Some(k) = sel else { panic!() }` lowered to a switch, then a brif on an invariant compare.
        let switch = "  switch sel, block9 [1: block2, 0: block9]\n";
        let source = guarded(Elem::F64, false, true, switch, &default_mem());
        let (_, optimized, changed) = vectorize_kernel(&source);
        assert!(changed);
        assert!(!vector_ops(&optimized).is_empty());
        grid(&source, &[0, 1, 2], &[512]);
        let default = "  switch sel, block2 [3: block9, 7: block9]\n";
        grid(&guarded(Elem::F64, false, true, default, &default_mem()), &[0, 3, 7], &[512]);
        let brif = "  small = iconst.i64 5\n  lt = icmp ult sel, small\n  brif lt, block9, block2\n";
        let source = guarded(Elem::F64, false, true, brif, &default_mem());
        assert!(vectorize_kernel(&source).2);
        grid(&source, &[0, 5, 6], &[512]);
        // `i + 1 < nbuf + 1` is a range check on a shifted induction.
        let shifted = "  k1 = iadd i, one\n  n1 = iadd nbuf, one\n  in = icmp ult k1, n1\n  brif in, block2, block9\n";
        let source = guarded(Elem::F64, false, true, shifted, &default_mem());
        assert!(vectorize_kernel(&source).2);
        grid(&source, &[0], &[512]);
    }

    /// `for (i, al) in buf.iter_mut().enumerate() { *al = first[i] + *al * (second[i] - first[i]) }` once jump threading
    /// has run: the pointer induction exits, `Option`'s pointer is tested in a later block, the index is bounds-checked.
    #[test]
    fn an_enumerated_pointer_iterator_is_versioned() {
        let data = mem_data(Elem::F32, &default_mem());
        let source = format!(
            r#"
decl @panic_bounds(i64, i64) import
data @mem local data align 16 = "{data}"
func @kernel(i64, i64, i64, i64, i64, i64) local {{
  noalias_args 0 2 4
block0(buf: i64, nbuf: i64, a: i64, na: i64, b: i64, nb: i64):
  p0 = nonnull.i64 buf
  two = iconst.i64 2
  len = ishl nbuf, two
  end = iadd p0, len
  zero = iconst.i64 0
  jump block1(p0, zero)
block1(p: i64, i: i64):
  q = nonnull.i64 p
  done = icmp eq end, q
  brif done, block5, block2
block2:
  four = iconst.i64 4
  p2 = iadd four, q
  one = iconst.i64 1
  i2 = iadd one, i
  jump block3
block3:
  brif q, block4, block5
block4:
  oka = icmp ugt na, i
  brif oka, block6, block8
block5:
  return
block6:
  off = ishl i, two
  pa = iadd a, off
  x = load.f32 notrap pa
  al = load.f32 notrap q
  okb = icmp ugt nb, i
  brif okb, block7, block9
block7:
  pb = iadd b, off
  y = load.f32 notrap pb
  diff = fsub y, x
  m = fmul al, diff
  r = fadd x, m
  store notrap r, q
  jump block1(p2, i2)
block8: cold
  call @panic_bounds(i, na)
  trap 1
block9: cold
  call @panic_bounds(i, nb)
  trap 1
}}
func @drive(i64, i64, i64, i64, i64) export {{
block0(nbuf: i64, na: i64, nb: i64, sel: i64, disp: i64):
  buf = symbol_addr @mem
  c256 = iconst.i64 256
  a = iadd buf, c256
  b = iadd buf, disp
  call @kernel(buf, nbuf, a, na, b, nb)
  return
}}
"#
        );
        let (_, optimized, changed) = vectorize_kernel(&source);
        assert!(changed);
        assert!(vector_ops(&optimized).iter().any(|d| matches!(*d, InstData::VBinary { op: BinaryOp::Fmul, shape: VecShape::F32x4, .. })));
        grid(&source, &[0], &[512]);

        // Inlining can expose the Option merge after the early threading
        // pipeline has already run. The late pipeline must thread it before
        // asking the vectorizer to recognize the loop.
        let merged = source
            .replace("brif done, block5, block2", "brif done, block10, block2")
            .replace(
                "  jump block3\nblock3:\n  brif q, block4, block5\n",
                "  some = iconst.i8 1\n  jump block3(some, p2, i2)\nblock10:\n  none = iconst.i8 0\n  jump block3(none, p, i)\nblock3(option: i8, next_p: i64, next_i: i64):\n  switch option, block11 [0: block5, 1: block4]\nblock11:\n  trap 0\n",
            )
            .replace("jump block1(p2, i2)", "jump block1(next_p, next_i)");
        assert_ne!(merged, source);
        for level in [crate::OptLevel::O2, crate::OptLevel::O3] {
            let mut optimized = parse_module(&merged).unwrap();
            verify_module(&optimized).unwrap();
            let cx = PassCtx { decls: &optimized.decls, level, attrs: None };
            let kernel = optimized.decls.func_by_name("kernel").unwrap();
            crate::run_passes(crate::pipeline_late(level), optimized.bodies[kernel.index()].as_mut().unwrap(), &cx);
            verify_module(&optimized).unwrap();
            assert!(vector_ops(&optimized).iter().any(|d| matches!(*d, InstData::VBinary { op: BinaryOp::Fmul, shape: VecShape::F32x4, .. })), "{level:?}:\n{}", optimized.body(kernel).unwrap());
        }
    }

    #[test]
    fn signed_and_lower_bound_checks_are_versioned() {
        let signed = "  s = icmp slt i, sel\n  brif s, block2, block9\n";
        grid(&guarded(Elem::F64, false, true, signed, &default_mem()), &[0, 5, 40, -1, i64::MIN], &[512]);
        let lower = "  hundred = iconst.i64 100\n  kk = iadd i, hundred\n  lo = icmp uge kk, sel\n  brif lo, block2, block9\n";
        grid(&guarded(Elem::F64, false, true, lower, &default_mem()), &[0, 100, 105, 200], &[512]);
        // `i + sel` wraps past zero after a few iterations when `sel` is near the top.
        let wraps = "  five = iconst.i64 5\n  kk = iadd i, sel\n  hi = icmp ugt kk, five\n  brif hi, block2, block9\n";
        grid(&guarded(Elem::F64, false, true, wraps, &default_mem()), &[6, -4, -9, -30], &[512]);
        let signed_wraps = "  five = iconst.i64 5\n  kk = iadd i, sel\n  hi = icmp sgt kk, five\n  brif hi, block2, block9\n";
        grid(&guarded(Elem::F64, false, true, signed_wraps, &default_mem()), &[6, i64::MAX - 3, i64::MAX - 9, i64::MAX - 30], &[512]);
    }

    #[test]
    fn overlapping_slices_fall_back_to_the_scalar_loop() {
        // No `noalias`: `second` at 256 + 8 overlaps `first`; at 0 or 8 it overlaps the stores.
        let source = guarded(Elem::F64, false, false, "", &default_mem());
        let (_, optimized, changed) = vectorize_kernel(&source);
        assert!(changed);
        let f = optimized.body(optimized.decls.func_by_name("kernel").unwrap()).unwrap();
        assert!(f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Icmp { cc: IntCC::Ule, .. })), "{f}");
        grid(&source, &[0], &[0, 8, 16, 248, 264, 512]);
    }

    #[test]
    fn side_exits_the_guard_cannot_decide_keep_the_loop_scalar() {
        // A data-dependent exit.
        let data = "  neg = fconst.f64 0x0\n  bad = fcmp lt x, neg\n  brif bad, block9, block3\n";
        let source = guarded(Elem::F64, false, true, "", &default_mem())
            .replace("  brif okb, block3, block6\n", &format!("  brif okb, block10, block6\nblock10:\n{data}"));
        assert!(!vectorize_kernel(&source).2);
        // A bound computed by a division after the header test: the guard may not divide early.
        let div = "  q = udiv nbuf, sel\n  in = icmp ult i, q\n  brif in, block2, block9\n";
        assert!(!vectorize_kernel(&guarded(Elem::F64, false, true, div, &default_mem())).2);
        // An induction that must keep equal to a bound holds for one iteration only.
        let eq = "  same = icmp eq i, sel\n  brif same, block2, block9\n";
        assert!(!vectorize_kernel(&guarded(Elem::F64, false, true, eq, &default_mem())).2);
    }

    #[test]
    fn static_self_overlap_forward_shift_stays_scalar() {
        // `for i in 0..r { a[i] = a[i + 1]; }` in the exact bounds-checked `base + (i + 1) * 8` form
        // produced for `bench/programs/fannkuch.rs:23`.
        let shifted_idx = r#"
decl @panic_bounds(i64, i64) import
func @kernel(i64, i64, i64) local {
block0(base: i64, r: i64, len: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  three = iconst.i64 3
  p = nonnull.i64 base
  jump block1(zero)
block1(i: i64):
  go = icmp ugt r, i
  brif go, block2, block4
block2:
  ip1 = iadd one, i
  ok = icmp ugt len, ip1
  brif ok, block3, block5
block3:
  off1 = ishl ip1, three
  pa = iadd p, off1
  x = load.i64 notrap pa
  off0 = ishl i, three
  ps = iadd p, off0
  store notrap x, ps
  jump block1(ip1)
block4:
  return
block5: cold
  call @panic_bounds(ip1, len)
  trap 1
}
"#;
        let (_, opt, changed) = vectorize_kernel(shifted_idx);
        assert!(!changed, "{}", opt.body(opt.decls.func_by_name("kernel").unwrap()).unwrap());

        // Same loop with immediate offset `load.i64 notrap ps+8`.
        let imm_offset = r#"
func @kernel(i64, i64) local {
block0(base: i64, r: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  three = iconst.i64 3
  jump block1(zero)
block1(i: i64):
  go = icmp ult i, r
  brif go, block2, block3
block2:
  off = ishl i, three
  ps = iadd base, off
  x = load.i64 notrap ps+8
  store notrap x, ps
  next = iadd i, one
  jump block1(next)
block3:
  return
}
"#;
        let (_, opt, changed) = vectorize_kernel(imm_offset);
        assert!(!changed, "{}", opt.body(opt.decls.func_by_name("kernel").unwrap()).unwrap());

        // Same loop with `iadd(ps, 8)`.
        let add_offset = r#"
func @kernel(i64, i64) local {
block0(base: i64, r: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  three = iconst.i64 3
  eight = iconst.i64 8
  jump block1(zero)
block1(i: i64):
  go = icmp ult i, r
  brif go, block2, block3
block2:
  off = ishl i, three
  ps = iadd base, off
  pa = iadd ps, eight
  x = load.i64 notrap pa
  store notrap x, ps
  next = iadd i, one
  jump block1(next)
block3:
  return
}
"#;
        let (_, opt, changed) = vectorize_kernel(add_offset);
        assert!(!changed, "{}", opt.body(opt.decls.func_by_name("kernel").unwrap()).unwrap());
    }

    #[test]
    fn static_self_overlap_backward_shift_stays_scalar() {
        // `for i in 0..r { a[i + 1] = a[i]; }`: negative offset difference (`-8`).
        let source = r#"
func @kernel(i64, i64) local {
block0(base: i64, r: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  three = iconst.i64 3
  jump block1(zero)
block1(i: i64):
  go = icmp ult i, r
  brif go, block2, block3
block2:
  off0 = ishl i, three
  pa = iadd base, off0
  x = load.i64 notrap pa
  ip1 = iadd i, one
  off1 = ishl ip1, three
  ps = iadd base, off1
  store notrap x, ps
  jump block1(ip1)
block3:
  return
}
"#;
        let (_, opt, changed) = vectorize_kernel(source);
        assert!(!changed, "{}", opt.body(opt.decls.func_by_name("kernel").unwrap()).unwrap());
    }

    #[test]
    fn distinct_slices_shifted_copy_still_vectorizes() {
        // `for i in 0..r { a[i] = b[i + 1]; }`: different bases still vectorize.
        let source = r#"
func @kernel(i64, i64, i64) local {
block0(a: i64, b: i64, r: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  three = iconst.i64 3
  jump block1(zero)
block1(i: i64):
  go = icmp ult i, r
  brif go, block2, block3
block2:
  ip1 = iadd i, one
  off1 = ishl ip1, three
  pb = iadd b, off1
  x = load.i64 notrap pb
  off0 = ishl i, three
  pa = iadd a, off0
  store notrap x, pa
  jump block1(ip1)
block3:
  return
}
"#;
        let (_, opt, changed) = vectorize_kernel(source);
        assert!(changed);
        let f = opt.body(opt.decls.func_by_name("kernel").unwrap()).unwrap();
        assert!(f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Load { ty: Type::V128, .. })), "{f}");
    }

    #[test]
    fn same_element_update_still_vectorizes_without_overlap_check() {
        // `for i in 0..r { a[i] = a[i] + 1; }` with two distinct address SSA values computing
        // the exact same address (`diff == 0`): vectorizes without emitting an overlap check.
        let source = r#"
func @kernel(i64, i64) local {
block0(base: i64, r: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  three = iconst.i64 3
  eight = iconst.i64 8
  base_p = iadd base, eight
  jump block1(zero)
block1(i: i64):
  go = icmp ult i, r
  brif go, block2, block3
block2:
  off0 = ishl i, three
  pa = iadd base, off0
  x = load.i64 notrap pa
  y = iadd x, one
  im1 = isub i, one
  off1 = ishl im1, three
  ps = iadd base_p, off1
  store notrap y, ps
  next = iadd i, one
  jump block1(next)
block3:
  return
}
"#;
        let (_, opt, changed) = vectorize_kernel(source);
        assert!(changed);
        assert!(vector_ops(&opt).iter().any(|d| matches!(*d, InstData::VBinary { op: BinaryOp::Iadd, shape: VecShape::I64x2, .. })));
        let f = opt.body(opt.decls.func_by_name("kernel").unwrap()).unwrap();
        assert!(!f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Icmp { cc: IntCC::Ule, .. })), "{f}");
    }

    #[test]
    fn shift_at_or_above_min_vector_width_keeps_runtime_check() {
        // `for i in 0..r { a[i] = a[i + 4]; }` on i64 (`diff == 32 == 16 * uf`):
        // does not overlap when `K == 4`, so it still vectorizes with a runtime check.
        let source = r#"
func @kernel(i64, i64) local {
block0(base: i64, r: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  four = iconst.i64 4
  three = iconst.i64 3
  jump block1(zero)
block1(i: i64):
  go = icmp ult i, r
  brif go, block2, block3
block2:
  ip4 = iadd i, four
  off4 = ishl ip4, three
  pa = iadd base, off4
  x = load.i64 notrap pa
  off0 = ishl i, three
  ps = iadd base, off0
  store notrap x, ps
  next = iadd i, one
  jump block1(next)
block3:
  return
}
"#;
        let (_, opt, changed) = vectorize_kernel(source);
        assert!(changed);
        let f = opt.body(opt.decls.func_by_name("kernel").unwrap()).unwrap();
        assert!(f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Icmp { cc: IntCC::Ule, .. })), "{f}");
    }

    #[test]
    fn header_entry_pointer_ivs_diff0_overlap_and_gap_refine_scalar() {
        let drive = r#"
func @drive(i64, i64) export {
block0(disp: i64, n: i64):
  m = symbol_addr @mem
  b = iadd m, disp
  call @kernel(b, n)
  return
}
"#;
        let make = |q_init: &str, q_step: i64, load_addr: &str, preamble: &str| {
            format!(
                r#"
data @mem local data align 16 zero 1024
func @kernel(i64, i64) local {{
block0(base: i64, n: i64):
  zero = iconst.i64 0
  {preamble}
  jump block1(zero, base, {q_init})
block1(i: i64, p: i64, q: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  three = iconst.i64 3
  off = ishl i, three
  {load_addr}
  x = load.i64 pa
  one = iconst.i64 1
  y = iadd x, one
  store y, p
  next = iadd i, one
  eight = iconst.i64 8
  qs = iconst.i64 {q_step}
  pn = iadd p, eight
  qn = iadd q, qs
  jump block1(next, pn, qn)
block3:
  return
}}
{drive}"#
            )
        };
        let check = |src: &str, disps: &[i64], ns: &[i64]| -> (bool, usize) {
            let (orig, opt, changed) = vectorize_kernel(src);
            let f = opt.body(opt.decls.func_by_name("kernel").unwrap()).unwrap();
            let ule = f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Icmp { cc: IntCC::Ule, .. })).count();
            let driver = orig.decls.func_by_name("drive").unwrap();
            for &d in disps {
                for &n in ns {
                    let args = [Val::i64(d), Val::i64(n)];
                    let before = run_outcome(&orig, driver, &args, 100_000);
                    assert!(before.result.is_ok(), "{args:?}: {:?}", before.result);
                    let after = run_outcome(&opt, driver, &args, 100_000);
                    check_refines(&before, &after).unwrap_or_else(|e| panic!("{args:?}: {e}\n{f}"));
                }
            }
            (changed, ule)
        };

        // Two pointer IVs with identical entry address (`pa = q - 8*i` with q step 16 -> stride +8):
        // exercises header-entry substitution, skips overlap check, and refines scalar execution.
        let (changed, ule) = check(&make("base", 16, "pa = isub q, off", ""), &[0, 8, 64], &[0, 1, 3, 4, 5, 8, 9, 16, 33]);
        assert!(changed && ule == 0, "expected vectorized without overlap guard, got changed={changed} ule={ule}");

        // Entry difference +8 or -8: statically overlapping (< 16*uf) -> kept scalar.
        let (changed, _) = check(
            &make("b8", 16, "pa = isub q, off", "eightc = iconst.i64 8\n  b8 = iadd base, eightc"),
            &[0, 64],
            &[0, 1, 4, 8, 16, 33],
        );
        assert!(!changed, "entry diff +8 must stay scalar");
        let (changed, _) = check(
            &make("bm8", 16, "pa = isub q, off", "eightc = iconst.i64 8\n  bm8 = isub base, eightc"),
            &[64],
            &[0, 1, 4, 8, 16, 33],
        );
        assert!(!changed, "entry diff -8 must stay scalar");

        // Entry difference +32 (>= 16*uf): keeps runtime overlap check and refines scalar.
        let (changed, ule) = check(
            &make("b32", 16, "pa = isub q, off", "c32 = iconst.i64 32\n  b32 = iadd base, c32"),
            &[0, 64],
            &[0, 1, 4, 8, 16, 33],
        );
        assert!(changed && ule >= 2, "entry diff +32 must keep runtime overlap guard");

        // Reversed load (`q` steps -8) with same start as forward store: must keep runtime check.
        let (changed, ule) = check(&make("base", -8, "pa = iadd q, zero", ""), &[256], &[0, 1, 4, 8, 16, 31]);
        assert!(!changed || ule >= 2, "reversed load vs forward store must never skip overlap guard");
    }

    #[test]
    fn vectorizes_saturating_sub_and_bool_all_zero_reduction_u8_and_u16() {
        // 1. u8 evaporate kernel: `*s = s.saturating_sub(1); all_zero &= (*s == 0)`
        //    using `overflow.usub` + `select` and `band(all_zero, icmp eq v, 0)`.
        let u8_src = r#"
data @buf local data align 16 zero 128
func @kernel(i64, i64, i8) -> i8 local {
block0(ptr: i64, n: i64, init_az: i8):
  z = iconst.i64 0
  jump block1(z, init_az)
block1(i: i64, az: i8):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  p = iadd ptr, i
  s = load.i8 p
  one8 = iconst.i8 1
  z8 = iconst.i8 0
  val, of = usub_overflow s, one8
  v = select of, z8, val
  store v, p
  isz = icmp eq v, z8
  naz = band az, isz
  one64 = iconst.i64 1
  ni = iadd i, one64
  jump block1(ni, naz)
block3:
  return az
}
func @drive(i64, i8, i64, i8, i8) -> i8, i64 export {
block0(n: i64, fill: i8, pos: i64, special: i8, init_az: i8):
  base = symbol_addr @buf
  z = iconst.i64 0
  one = iconst.i64 1
  jump block1(z)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  p = iadd base, i
  at = icmp eq i, pos
  val = select at, special, fill
  store val, p
  ni = iadd i, one
  jump block1(ni)
block3:
  az = call @kernel(base, n, init_az)
  jump block4(z, z)
block4(j: i64, sum: i64):
  go2 = icmp ult j, n
  brif go2, block5, block6
block5:
  p2 = iadd base, j
  b = load.i8 p2
  be = uext.i64 b
  ns = iadd sum, be
  nj = iadd j, one
  jump block4(nj, ns)
block6:
  return az, sum
}
"#;
        let (orig, opt, changed) = vectorize_kernel(u8_src);
        assert!(changed, "u8 saturating_sub + all_zero loop should vectorize");
        let f_opt = opt.body(opt.decls.func_by_name("kernel").unwrap()).unwrap();
        let text = forge_ir::print::function_to_string(f_opt, Some(&opt.decls));
        assert!(text.contains("vumax.i8x16") && text.contains("visub.i8x16"), "expected umax+isub:\n{text}");
        assert!(text.contains("vbor.i8x16") && text.contains("vreduce_umax.i8x16"), "expected bor+umax reduce:\n{text}");
        let drv = orig.decls.func_by_name("drive").unwrap();
        for n in [0i64, 1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65] {
            for (fill, pos, special, init_az) in [
                (0u8, 0i64, 0u8, 1i8),
                (1, 0, 1, 1),
                (1, n.saturating_sub(1), 2, 1),
                (1, n / 2, 255, 1),
                (255, 0, 0, 1),
                (1, 0, 1, 0),
            ] {
                let args = [Val::i64(n), Val::i8(fill as i8), Val::i64(pos), Val::i8(special as i8), Val::i8(init_az)];
                let before = run_outcome(&orig, drv, &args, 100_000);
                let after = run_outcome(&opt, drv, &args, 100_000);
                check_refines(&before, &after).unwrap_or_else(|e| panic!("u8 n={n} fill={fill} pos={pos} sp={special}: {e}\n{text}"));
            }
        }

        // 2. u16 slice `select(s >= c, s - c, 0)` + `select(v == 0, az, 0)` (mixed i16 lane + i8 bool).
        let u16_src = r#"
data @buf local data align 16 zero 256
func @kernel(i64, i64, i16) -> i8 local {
block0(ptr: i64, n: i64, sub: i16):
  z = iconst.i64 0
  one8 = iconst.i8 1
  jump block1(z, one8)
block1(i: i64, az: i8):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  sh = iconst.i64 1
  off = ishl i, sh
  p = iadd ptr, off
  s = load.i16 p
  z16 = iconst.i16 0
  ge = icmp uge s, sub
  diff = isub s, sub
  v = select ge, diff, z16
  store v, p
  isz = icmp eq v, z16
  z8 = iconst.i8 0
  naz = select isz, az, z8
  ni = iadd i, sh
  jump block1(ni, naz)
block3:
  return az
}
func @drive(i64, i16, i16) -> i8, i64 export {
block0(n: i64, fill: i16, sub: i16):
  base = symbol_addr @buf
  z = iconst.i64 0
  one = iconst.i64 1
  jump block1(z)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  off = ishl i, one
  p = iadd base, off
  store fill, p
  ni = iadd i, one
  jump block1(ni)
block3:
  az = call @kernel(base, n, sub)
  jump block4(z, z)
block4(j: i64, sum: i64):
  go2 = icmp ult j, n
  brif go2, block5, block6
block5:
  off2 = ishl j, one
  p2 = iadd base, off2
  w = load.i16 p2
  we = uext.i64 w
  ns = iadd sum, we
  nj = iadd j, one
  jump block4(nj, ns)
block6:
  return az, sum
}
"#;
        let (orig16, opt16, changed16) = vectorize_kernel(u16_src);
        assert!(changed16, "u16 saturating_sub + all_zero loop should vectorize");
        let f16 = opt16.body(opt16.decls.func_by_name("kernel").unwrap()).unwrap();
        let text16 = forge_ir::print::function_to_string(f16, Some(&opt16.decls));
        assert!(text16.contains("vumax.i16x8") && text16.contains("visub.i16x8"), "{text16}");
        assert!(text16.contains("vbor.i16x8") && text16.contains("vreduce_umax.i16x8"), "{text16}");
        let drv16 = orig16.decls.func_by_name("drive").unwrap();
        for n in [0i64, 1, 7, 8, 9, 15, 16, 17, 33] {
            for (fill, sub) in [(0u16, 1u16), (1, 1), (5, 5), (6, 5), (65535, 1), (65535, 65535)] {
                let args = [Val::i64(n), Val::new(Type::I16, fill as u128), Val::new(Type::I16, sub as u128)];
                let before = run_outcome(&orig16, drv16, &args, 100_000);
                let after = run_outcome(&opt16, drv16, &args, 100_000);
                check_refines(&before, &after).unwrap_or_else(|e| panic!("u16 n={n} fill={fill} sub={sub}: {e}\n{text16}"));
            }
        }

        // Negative: `az` is also stored into the buffer (used outside its reduction update) -> must stay scalar!
        let neg_src = u8_src.replace("  store v, p\n", "  store az, p\n");
        let (_, _, neg_changed) = vectorize_kernel(&neg_src);
        assert!(!neg_changed, "reduction param used inside body must not vectorize");
    }

    #[test]
    fn grouped_stereo_f32x2_loop_vectorizes_and_refines() {
        let src = r#"
data @mem local data align 16 zero 1024
func @kernel(i64, i64, i64, f32, f32) local {
block0(dst: i64, src: i64, n: i64, gain_l: f32, gain_r: f32):
  zero = iconst.i64 0
  jump block1(zero)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  three = iconst.i64 3
  off = ishl i, three
  pd = iadd dst, off
  ps = iadd src, off
  d0 = load.f32 pd
  s0 = load.f32 ps
  m0 = fmul s0, gain_l
  r0 = fadd d0, m0
  store r0, pd
  d1 = load.f32 pd+4
  s1 = load.f32 ps+4
  m1 = fmul s1, gain_r
  r1 = fadd d1, m1
  store r1, pd+4
  one = iconst.i64 1
  next = iadd i, one
  jump block1(next)
block3:
  return
}
func @drive(i64, i64, i64) -> f32 export {
block0(d_off: i64, s_off: i64, n: i64):
  base = symbol_addr @mem
  dst = iadd base, d_off
  src = iadd base, s_off
  zero = iconst.i64 0
  lim = iconst.i64 128
  jump block1(zero)
block1(k: i64):
  ok = icmp ult k, lim
  brif ok, block2, block3
block2:
  two = iconst.i64 2
  off = ishl k, two
  p = iadd base, off
  fk = stof.f32 k
  store fk, p
  one = iconst.i64 1
  kn = iadd k, one
  jump block1(kn)
block3:
  gl = fconst.f32 0x3e800000
  gr = fconst.f32 0x3f400000
  call @kernel(dst, src, n, gl, gr)
  z = fconst.f32 0x0
  jump block4(zero, z)
block4(j: i64, acc: f32):
  ok2 = icmp ult j, lim
  brif ok2, block5, block6
block5:
  two2 = iconst.i64 2
  off2 = ishl j, two2
  p2 = iadd base, off2
  v = load.f32 p2
  acc2 = fadd acc, v
  one2 = iconst.i64 1
  jn = iadd j, one2
  jump block4(jn, acc2)
block6:
  return acc
}
"#;
        let (orig, opt, changed) = vectorize_kernel(src);
        let f = opt.body(opt.decls.func_by_name("kernel").unwrap()).unwrap();
        assert!(changed, "expected stereo f32x2 loop to vectorize:\n{f}");
        assert!(
            f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Load { ty: Type::V128, .. })),
            "expected v128 load:\n{f}"
        );
        let driver = orig.decls.func_by_name("drive").unwrap();
        // Test disjoint, in-place, and partially overlapping buffers across odd/even lengths.
        for &(doff, soff) in &[(0i64, 256i64), (0, 0), (0, 8), (8, 0)] {
            for &n in &[0i64, 1, 2, 3, 4, 5, 8, 9, 16, 17] {
                let args = [Val::i64(doff), Val::i64(soff), Val::i64(n)];
                let before = run_outcome(&orig, driver, &args, 100_000);
                assert!(before.result.is_ok(), "{args:?}: {:?}", before.result);
                let after = run_outcome(&opt, driver, &args, 100_000);
                check_refines(&before, &after).unwrap_or_else(|e| panic!("{args:?}: {e}\n{f}"));
            }
        }
    }

    /// Regression test for B1(a): a compare tuple matched as a `select` mask
    /// produces lane masks (`0xFF`/`0x00`), which must never be reused from
    /// `memo` as the `0x01`/`0x00` byte value stored to memory.
    #[test]
    fn grouped_select_cond_not_reused_as_stored_value() {
        let src = r#"
data @mem local data align 16 zero 512
func @kernel(i64, i64, i64, i64, i8) local {
block0(dst: i64, cmp_out: i64, src: i64, n: i64, k: i8):
  zero = iconst.i64 0
  jump block1(zero)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  one = iconst.i64 1
  off = ishl i, one
  pa = iadd src, off
  pd = iadd dst, off
  pc = iadd cmp_out, off
  a0 = load.i8 pa
  c0 = icmp ult a0, k
  r0 = select c0, a0, k
  store r0, pd
  store c0, pc
  a1 = load.i8 pa+1
  c1 = icmp ult a1, k
  r1 = select c1, a1, k
  store r1, pd+1
  store c1, pc+1
  next = iadd i, one
  jump block1(next)
block3:
  return
}
func @drive(i64) -> i64, i64 export {
block0(n: i64):
  base = symbol_addr @mem
  c128 = iconst.i64 128
  c256 = iconst.i64 256
  dst = iadd base, c128
  cmp_out = iadd base, c256
  zero = iconst.i64 0
  one = iconst.i64 1
  lim = iconst.i64 64
  jump block1(zero)
block1(j: i64):
  ok = icmp ult j, lim
  brif ok, block2, block3
block2:
  p = iadd base, j
  jb = trunc.i8 j
  store jb, p
  jn = iadd j, one
  jump block1(jn)
block3:
  k = iconst.i8 20
  call @kernel(dst, cmp_out, base, n, k)
  total = ishl n, one
  jump block4(zero, zero, zero)
block4(m: i64, sum_d: i64, sum_c: i64):
  ok2 = icmp ult m, total
  brif ok2, block5, block6
block5:
  pd = iadd dst, m
  pc = iadd cmp_out, m
  vd = load.i8 pd
  vc = load.i8 pc
  vde = uext.i64 vd
  vce = uext.i64 vc
  sd2 = iadd sum_d, vde
  sc2 = iadd sum_c, vce
  mn = iadd m, one
  jump block4(mn, sd2, sc2)
block6:
  return sum_d, sum_c
}
"#;
        let (orig, opt, changed) = vectorize_kernel(src);
        let f = opt.body(opt.decls.func_by_name("kernel").unwrap()).unwrap();
        let driver = orig.decls.func_by_name("drive").unwrap();
        for &n in &[0i64, 1, 8, 16, 17, 32] {
            let args = [Val::i64(n)];
            let before = run_outcome(&orig, driver, &args, 100_000);
            assert!(before.result.is_ok(), "n={n}: {:?}", before.result);
            let after = run_outcome(&opt, driver, &args, 100_000);
            check_refines(&before, &after).unwrap_or_else(|e| panic!("n={n}: {e}\n{f}"));
        }
        assert!(changed, "stride-2 store path should vectorize with explicit 0/1 mask normalization:\n{f}");
        let has_mask_norm = f.layout_insts().any(|(_, i)| matches!(*f.inst(i), InstData::VBinary { op: BinaryOp::Band, .. }));
        assert!(has_mask_norm, "compare stored as i8 must normalize 0xFF lane mask via vband:\n{f}");
        // For G=4 (grouped-only), `analyze_grouped` must still reject reusing a select mask as stored i8.
        let g4 = r#"
func @kernel(i64, i64, i64, i64, i8) local {
block0(dst: i64, cmp_out: i64, src: i64, n: i64, k: i8):
  zero = iconst.i64 0
  jump block1(zero)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  two = iconst.i64 2
  off = ishl i, two
  pa = iadd src, off
  pd = iadd dst, off
  pc = iadd cmp_out, off
  a0 = load.i8 pa
  c0 = icmp ult a0, k
  r0 = select c0, a0, k
  store r0, pd
  store c0, pc
  a1 = load.i8 pa+1
  c1 = icmp ult a1, k
  r1 = select c1, a1, k
  store r1, pd+1
  store c1, pc+1
  a2 = load.i8 pa+2
  c2 = icmp ult a2, k
  r2 = select c2, a2, k
  store r2, pd+2
  store c2, pc+2
  a3 = load.i8 pa+3
  c3 = icmp ult a3, k
  r3 = select c3, a3, k
  store r3, pd+3
  store c3, pc+3
  one = iconst.i64 1
  next = iadd i, one
  jump block1(next)
block3:
  return
}
"#;
        assert!(!vectorize_kernel(g4).2, "grouped G=4 compare used as both select mask and stored i8 must stay scalar");
    }

    /// Regression test for B1(b): a loaded `0x01`/`0x00` byte tuple cached in
    /// `memo` must never be reused by `match_cond` as a `VSelect` lane mask.
    #[test]
    fn grouped_loaded_bool_not_reused_as_select_mask() {
        let src = r#"
data @mem local data align 16 zero 512
func @kernel(i64, i64, i64, i64, i64, i8) local {
block0(cond_in: i64, echo_out: i64, src: i64, dst: i64, n: i64, k: i8):
  zero = iconst.i64 0
  jump block1(zero)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  one = iconst.i64 1
  off = ishl i, one
  pc = iadd cond_in, off
  pe = iadd echo_out, off
  pa = iadd src, off
  pd = iadd dst, off
  c0 = load.i8 pc
  store c0, pe
  a0 = load.i8 pa
  r0 = select c0, a0, k
  store r0, pd
  c1 = load.i8 pc+1
  store c1, pe+1
  a1 = load.i8 pa+1
  r1 = select c1, a1, k
  store r1, pd+1
  next = iadd i, one
  jump block1(next)
block3:
  return
}
func @drive(i64) -> i64, i64 export {
block0(n: i64):
  base = symbol_addr @mem
  c64 = iconst.i64 64
  c128 = iconst.i64 128
  c192 = iconst.i64 192
  echo_out = iadd base, c64
  src = iadd base, c128
  dst = iadd base, c192
  zero = iconst.i64 0
  one = iconst.i64 1
  lim = iconst.i64 64
  jump block1(zero)
block1(j: i64):
  ok = icmp ult j, lim
  brif ok, block2, block3
block2:
  pc = iadd base, j
  pa = iadd src, j
  b1 = band j, one
  cb = trunc.i8 b1
  store cb, pc
  aa = iconst.i8 -86
  store aa, pa
  jn = iadd j, one
  jump block1(jn)
block3:
  k = iconst.i8 85
  call @kernel(base, echo_out, src, dst, n, k)
  total = ishl n, one
  jump block4(zero, zero, zero)
block4(m: i64, sum_e: i64, sum_d: i64):
  ok2 = icmp ult m, total
  brif ok2, block5, block6
block5:
  pe = iadd echo_out, m
  pd = iadd dst, m
  ve = load.i8 pe
  vd = load.i8 pd
  vee = uext.i64 ve
  vde = uext.i64 vd
  se2 = iadd sum_e, vee
  sd2 = iadd sum_d, vde
  mn = iadd m, one
  jump block4(mn, se2, sd2)
block6:
  return sum_e, sum_d
}
"#;
        let (orig, opt, changed) = vectorize_kernel(src);
        let f = opt.body(opt.decls.func_by_name("kernel").unwrap()).unwrap();
        let driver = orig.decls.func_by_name("drive").unwrap();
        for &n in &[0i64, 1, 8, 16, 17, 32] {
            let args = [Val::i64(n)];
            let before = run_outcome(&orig, driver, &args, 100_000);
            assert!(before.result.is_ok(), "n={n}: {:?}", before.result);
            let after = run_outcome(&opt, driver, &args, 100_000);
            check_refines(&before, &after).unwrap_or_else(|e| panic!("n={n}: {e}\n{f}"));
        }
        assert!(changed, "stride-2 store path should vectorize with explicit bool-to-mask compare:\n{f}");
        let has_mask_cmp = f.layout_insts().any(|(_, i)| matches!(*f.inst(i), InstData::VIcmp { cc: IntCC::Ne, .. }));
        assert!(has_mask_cmp, "loaded i8 bool used by vselect must compare != 0:\n{f}");
    }

    /// Regression test for B2: a grouped stride-`G*B` loop that also carries a
    /// `ZeroRed` header parameter must be rejected cleanly by `analyze_grouped`
    /// instead of panicking during vector emission.
    #[test]
    fn grouped_loop_with_zero_red_param_does_not_panic() {
        let src = r#"
data @mem local data align 16 zero 512
func @kernel(i64, i64, i64, i32, i32) -> i8 local {
block0(dst: i64, src: i64, n: i64, k0: i32, k1: i32):
  zero = iconst.i64 0
  z8 = iconst.i8 0
  jump block1(zero, z8)
block1(i: i64, any: i8):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  three = iconst.i64 3
  off = ishl i, three
  pd = iadd dst, off
  ps = iadd src, off
  s0 = load.i32 ps
  s1 = load.i32 ps+4
  r0 = iadd s0, k0
  r1 = iadd s1, k1
  store r0, pd
  store r1, pd+4
  z32 = iconst.i32 0
  nz = icmp ne s0, z32
  any1 = bor any, nz
  one = iconst.i64 1
  next = iadd i, one
  jump block1(next, any1)
block3:
  return any
}
func @drive(i64, i32) -> i8, i64 export {
block0(n: i64, fill: i32):
  base = symbol_addr @mem
  c256 = iconst.i64 256
  dst = iadd base, c256
  zero = iconst.i64 0
  one = iconst.i64 1
  two = iconst.i64 2
  lim = iconst.i64 64
  jump block1(zero)
block1(j: i64):
  ok = icmp ult j, lim
  brif ok, block2, block3
block2:
  off = ishl j, two
  p = iadd base, off
  store fill, p
  jn = iadd j, one
  jump block1(jn)
block3:
  k0 = iconst.i32 3
  k1 = iconst.i32 7
  any = call @kernel(dst, base, n, k0, k1)
  total = ishl n, one
  jump block4(zero, zero)
block4(m: i64, sum: i64):
  ok2 = icmp ult m, total
  brif ok2, block5, block6
block5:
  off2 = ishl m, two
  p2 = iadd dst, off2
  v = load.i32 p2
  ve = sext.i64 v
  sum2 = iadd sum, ve
  mn = iadd m, one
  jump block4(mn, sum2)
block6:
  return any, sum
}
"#;
        let (orig, opt, changed) = vectorize_kernel(src);
        let f = opt.body(opt.decls.func_by_name("kernel").unwrap()).unwrap();
        assert!(changed, "stride-2 store path should vectorize with ZeroRed without panicking:\n{f}");
        let driver = orig.decls.func_by_name("drive").unwrap();
        for &n in &[0i64, 1, 4, 8, 9, 16] {
            for &fill in &[0i32, 5] {
                let args = [Val::i64(n), Val::i32(fill)];
                let before = run_outcome(&orig, driver, &args, 100_000);
                assert!(before.result.is_ok(), "n={n} fill={fill}: {:?}", before.result);
                let after = run_outcome(&opt, driver, &args, 100_000);
                check_refines(&before, &after).unwrap_or_else(|e| panic!("n={n} fill={fill}: {e}\n{f}"));
            }
        }
        // For G=4 (grouped-only), `analyze_grouped` must still reject ZeroRed cleanly without panicking.
        let g4 = r#"
func @kernel(i64, i64, i64, i32) -> i8 local {
block0(dst: i64, src: i64, n: i64, k: i32):
  zero = iconst.i64 0
  z8 = iconst.i8 0
  jump block1(zero, z8)
block1(i: i64, any: i8):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  four = iconst.i64 4
  off = ishl i, four
  pd = iadd dst, off
  ps = iadd src, off
  s0 = load.i32 ps
  s1 = load.i32 ps+4
  s2 = load.i32 ps+8
  s3 = load.i32 ps+12
  r0 = iadd s0, k
  r1 = iadd s1, k
  r2 = iadd s2, k
  r3 = iadd s3, k
  store r0, pd
  store r1, pd+4
  store r2, pd+8
  store r3, pd+12
  z32 = iconst.i32 0
  nz = icmp ne s0, z32
  any1 = bor any, nz
  one = iconst.i64 1
  next = iadd i, one
  jump block1(next, any1)
block3:
  return any
}
"#;
        assert!(!vectorize_kernel(g4).2, "grouped G=4 loop with ZeroRed header param must stay scalar");
    }

    /// Differential coverage of grouped vectorization across multiple element
    /// types and group sizes (`i8`×4, `i16`×2, `i32`×2 with select, `f64`×2),
    /// plus verification that `MemFlags` are intersected across all lanes.
    #[test]
    fn grouped_vectorize_element_types_and_group_sizes_refine() {
        // 1. i8 x 4 (RGBA stride-4) with per-channel invariant offsets and add.
        let i8x4_src = r#"
data @mem local data align 16 zero 512
func @kernel(i64, i64, i64, i8, i8, i8, i8) local {
block0(dst: i64, src: i64, n: i64, c0: i8, c1: i8, c2: i8, c3: i8):
  zero = iconst.i64 0
  jump block1(zero)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  two = iconst.i64 2
  off = ishl i, two
  pd = iadd dst, off
  ps = iadd src, off
  s0 = load.i8 ps
  s1 = load.i8 ps+1
  s2 = load.i8 ps+2
  s3 = load.i8 ps+3
  r0 = iadd s0, c0
  r1 = iadd s1, c1
  r2 = iadd s2, c2
  r3 = iadd s3, c3
  store r0, pd
  store r1, pd+1
  store r2, pd+2
  store r3, pd+3
  one = iconst.i64 1
  next = iadd i, one
  jump block1(next)
block3:
  return
}
func @drive(i64, i64, i64) -> i64 export {
block0(doff: i64, soff: i64, n: i64):
  base = symbol_addr @mem
  dst = iadd base, doff
  src = iadd base, soff
  zero = iconst.i64 0
  one = iconst.i64 1
  lim = iconst.i64 256
  jump block1(zero)
block1(k: i64):
  ok = icmp ult k, lim
  brif ok, block2, block3
block2:
  p = iadd base, k
  kb = trunc.i8 k
  store kb, p
  kn = iadd k, one
  jump block1(kn)
block3:
  c0 = iconst.i8 1
  c1 = iconst.i8 3
  c2 = iconst.i8 7
  c3 = iconst.i8 15
  call @kernel(dst, src, n, c0, c1, c2, c3)
  jump block4(zero, zero)
block4(j: i64, acc: i64):
  ok2 = icmp ult j, lim
  brif ok2, block5, block6
block5:
  p2 = iadd base, j
  v = load.i8 p2
  ve = uext.i64 v
  acc2 = iadd acc, ve
  jn = iadd j, one
  jump block4(jn, acc2)
block6:
  return acc
}
"#;
        // 2. i16 x 2 (stride-4) with mixed lane MemFlags (`notrap` on lane 0 only).
        let i16x2_src = r#"
data @mem local data align 16 zero 512
func @kernel(i64, i64, i64, i16, i16) local {
block0(dst: i64, src: i64, n: i64, k0: i16, k1: i16):
  zero = iconst.i64 0
  jump block1(zero)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  two = iconst.i64 2
  off = ishl i, two
  pd = iadd dst, off
  ps = iadd src, off
  s0 = load.i16 notrap ps
  s1 = load.i16 ps+2
  r0 = imul s0, k0
  r1 = imul s1, k1
  store notrap r0, pd
  store r1, pd+2
  one = iconst.i64 1
  next = iadd i, one
  jump block1(next)
block3:
  return
}
func @drive(i64, i64, i64) -> i64 export {
block0(doff: i64, soff: i64, n: i64):
  base = symbol_addr @mem
  dst = iadd base, doff
  src = iadd base, soff
  zero = iconst.i64 0
  one = iconst.i64 1
  lim = iconst.i64 128
  jump block1(zero)
block1(k: i64):
  ok = icmp ult k, lim
  brif ok, block2, block3
block2:
  off = ishl k, one
  p = iadd base, off
  kw = trunc.i16 k
  store kw, p
  kn = iadd k, one
  jump block1(kn)
block3:
  k0 = iconst.i16 3
  k1 = iconst.i16 5
  call @kernel(dst, src, n, k0, k1)
  jump block4(zero, zero)
block4(j: i64, acc: i64):
  ok2 = icmp ult j, lim
  brif ok2, block5, block6
block5:
  off2 = ishl j, one
  p2 = iadd base, off2
  v = load.i16 p2
  ve = uext.i64 v
  acc2 = iadd acc, ve
  jn = iadd j, one
  jump block4(jn, acc2)
block6:
  return acc
}
"#;
        // 3. i32 x 2 (stride-8) with grouped icmp + select.
        let i32x2_src = r#"
data @mem local data align 16 zero 1024
func @kernel(i64, i64, i64, i32, i32) local {
block0(dst: i64, src: i64, n: i64, lo: i32, hi: i32):
  zero = iconst.i64 0
  jump block1(zero)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  three = iconst.i64 3
  off = ishl i, three
  pd = iadd dst, off
  ps = iadd src, off
  s0 = load.i32 ps
  s1 = load.i32 ps+4
  c0 = icmp slt s0, lo
  c1 = icmp slt s1, hi
  r0 = select c0, lo, s0
  r1 = select c1, hi, s1
  store r0, pd
  store r1, pd+4
  one = iconst.i64 1
  next = iadd i, one
  jump block1(next)
block3:
  return
}
func @drive(i64, i64, i64) -> i64 export {
block0(doff: i64, soff: i64, n: i64):
  base = symbol_addr @mem
  dst = iadd base, doff
  src = iadd base, soff
  zero = iconst.i64 0
  one = iconst.i64 1
  two = iconst.i64 2
  lim = iconst.i64 128
  jump block1(zero)
block1(k: i64):
  ok = icmp ult k, lim
  brif ok, block2, block3
block2:
  off = ishl k, two
  p = iadd base, off
  kw = trunc.i32 k
  store kw, p
  kn = iadd k, one
  jump block1(kn)
block3:
  lo = iconst.i32 10
  hi = iconst.i32 25
  call @kernel(dst, src, n, lo, hi)
  jump block4(zero, zero)
block4(j: i64, acc: i64):
  ok2 = icmp ult j, lim
  brif ok2, block5, block6
block5:
  off2 = ishl j, two
  p2 = iadd base, off2
  v = load.i32 p2
  ve = sext.i64 v
  acc2 = iadd acc, ve
  jn = iadd j, one
  jump block4(jn, acc2)
block6:
  return acc
}
"#;
        // 4. f64 x 2 (stride-16, G == lanes) complex/2D scale-add.
        let f64x2_src = r#"
data @mem local data align 16 zero 1024
func @kernel(i64, i64, i64, f64, f64) local {
block0(dst: i64, src: i64, n: i64, a: f64, b: f64):
  zero = iconst.i64 0
  jump block1(zero)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  four = iconst.i64 4
  off = ishl i, four
  pd = iadd dst, off
  ps = iadd src, off
  d0 = load.f64 pd
  s0 = load.f64 ps
  m0 = fmul s0, a
  r0 = fadd d0, m0
  store r0, pd
  d1 = load.f64 pd+8
  s1 = load.f64 ps+8
  m1 = fmul s1, b
  r1 = fadd d1, m1
  store r1, pd+8
  one = iconst.i64 1
  next = iadd i, one
  jump block1(next)
block3:
  return
}
func @drive(i64, i64, i64) -> f64 export {
block0(doff: i64, soff: i64, n: i64):
  base = symbol_addr @mem
  dst = iadd base, doff
  src = iadd base, soff
  zero = iconst.i64 0
  one = iconst.i64 1
  three = iconst.i64 3
  lim = iconst.i64 64
  jump block1(zero)
block1(k: i64):
  ok = icmp ult k, lim
  brif ok, block2, block3
block2:
  off = ishl k, three
  p = iadd base, off
  fk = stof.f64 k
  store fk, p
  kn = iadd k, one
  jump block1(kn)
block3:
  a = fconst.f64 0x3fd0000000000000
  b = fconst.f64 0x3fe8000000000000
  call @kernel(dst, src, n, a, b)
  z = fconst.f64 0x0
  jump block4(zero, z)
block4(j: i64, acc: f64):
  ok2 = icmp ult j, lim
  brif ok2, block5, block6
block5:
  off2 = ishl j, three
  p2 = iadd base, off2
  v = load.f64 p2
  acc2 = fadd acc, v
  jn = iadd j, one
  jump block4(jn, acc2)
block6:
  return acc
}
"#;
        for (name, src, offsets, lens) in [
            ("i8x4", i8x4_src, &[(0i64, 128i64), (0, 0), (0, 4), (4, 0)][..], &[0i64, 1, 3, 4, 8, 9, 16, 17][..]),
            ("i16x2", i16x2_src, &[(0, 128), (0, 0), (0, 4), (4, 0)], &[0, 1, 3, 4, 8, 9, 16, 17]),
            ("i32x2", i32x2_src, &[(0, 256), (0, 0), (0, 8), (8, 0)], &[0, 1, 2, 4, 5, 8, 9, 16]),
            ("f64x2", f64x2_src, &[(0, 256), (0, 0), (0, 16), (16, 0)], &[0, 1, 2, 3, 4, 5, 8, 9]),
        ] {
            let (orig, opt, changed) = vectorize_kernel(src);
            let f = opt.body(opt.decls.func_by_name("kernel").unwrap()).unwrap();
            assert!(changed, "{name}: expected grouped loop to vectorize:\n{f}");
            assert!(
                f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Load { ty: Type::V128, .. })),
                "{name}: expected v128 load:\n{f}"
            );
            if name == "i16x2" {
                for (_, i) in f.layout_insts() {
                    match *f.inst(i) {
                        InstData::Load { ty: Type::V128, flags, .. } => {
                            assert!(!flags.contains(MemFlags::NOTRAP), "v128 load must intersect lane flags:\n{f}");
                        }
                        InstData::Store { flags, value, .. } if f.value_type(value) == Type::V128 => {
                            assert!(!flags.contains(MemFlags::NOTRAP), "v128 store must intersect lane flags:\n{f}");
                        }
                        _ => {}
                    }
                }
            }
            let driver = orig.decls.func_by_name("drive").unwrap();
            for &(doff, soff) in offsets {
                for &n in lens {
                    let args = [Val::i64(doff), Val::i64(soff), Val::i64(n)];
                    let before = run_outcome(&orig, driver, &args, 100_000);
                    assert!(before.result.is_ok(), "{name} {args:?}: {:?}", before.result);
                    let after = run_outcome(&opt, driver, &args, 100_000);
                    check_refines(&before, &after).unwrap_or_else(|e| panic!("{name} {args:?}: {e}\n{f}"));
                }
            }
        }
    }

    #[test]
    fn a_forward_access_offset_near_i32_max_stays_scalar() {
        // The second v128 part is at `offset + 16`: an i32 offset that close
        // to its maximum cannot name it without wrapping.
        let source = r#"
func @kernel(i64, i64, i64) local {
block0(dst: i64, src: i64, n: i64):
  zero = iconst.i64 0
  jump block1(zero)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  shift = iconst.i64 2
  offset = ishl i, shift
  from = iadd src, offset
  to = iadd dst, offset
  x = load.i32 notrap from
  store notrap x, to+2147483647
  one = iconst.i64 1
  next = iadd i, one
  jump block1(next)
block3:
  return
}
"#;
        assert!(!vectorize_kernel(source).2);
        // The same loop with a plain offset still vectorizes.
        assert!(vectorize_kernel(&source.replace("to+2147483647", "to")).2);
    }

    #[test]
    fn a_reversed_load_offset_near_i32_min_stays_scalar() {
        // A reversed load's first part is already at `offset - (16 - 4)`.
        let source = r#"
func @kernel(i64, i64, i64) local {
block0(dst: i64, src: i64, n: i64):
  zero = iconst.i64 0
  jump block1(zero)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  shift = iconst.i64 2
  offset = ishl i, shift
  from = isub src, offset
  to = iadd dst, offset
  x = load.i32 notrap from-2147483643
  store notrap x, to
  one = iconst.i64 1
  next = iadd i, one
  jump block1(next)
block3:
  return
}
"#;
        assert!(!vectorize_kernel(source).2);
        assert!(vectorize_kernel(&source.replace("from-2147483643", "from")).2);
    }

    #[test]
    fn a_grouped_store_offset_near_i32_max_stays_scalar() {
        // Grouped stores emit their second v128 at `offset + 16` too.
        let source = r#"
data @mem local data align 16 zero 1024
func @kernel(i64, i64, i64, i32, i32) local {
block0(dst: i64, src: i64, n: i64, a: i32, b: i32):
  zero = iconst.i64 0
  jump block1(zero)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  three = iconst.i64 3
  off = ishl i, three
  pd = iadd dst, off
  ps = iadd src, off
  s0 = load.i32 ps
  s1 = load.i32 ps+4
  r0 = iadd s0, a
  r1 = iadd s1, b
  four = iconst.i64 4
  pd2 = iadd pd, four
  store r0, pd+2147483647
  store r1, pd2+2147483647
  one = iconst.i64 1
  next = iadd i, one
  jump block1(next)
block3:
  return
}
"#;
        assert!(!vectorize_kernel(source).2);
        assert!(vectorize_kernel(&source.replace("+2147483647", "")).2);
    }

    /// Element values for the bottom-tested kernels: pseudo-random, with the extremes of every lane width among them.
    fn fold_values(n: usize) -> Vec<u64> {
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        (0..n)
            .map(|i| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                match i % 13 {
                    3 => u64::MAX,
                    5 => 0x8000_0000_8000_8080,
                    8 => 0,
                    11 => 0x7fff_ffff_7fff_7f7f,
                    _ => x,
                }
            })
            .collect()
    }

    fn fold_data(ty: Type, values: &[u64]) -> String {
        values.iter().flat_map(|v| v.to_le_bytes().into_iter().take(ty.bytes() as usize)).map(|b| format!("\\{b:02x}")).collect()
    }

    /// `acc op x` on lanes of `ty`.
    fn fold_step(ty: Type, op: &str, acc: u64, x: u64) -> u64 {
        let (m, s) = (mask(ty, u128::MAX) as u64, |v: u64| sext(ty, v as u128) as i64);
        let (acc, x) = (acc & m, x & m);
        match op {
            "iadd" => acc.wrapping_add(x) & m,
            "umax" => acc.max(x),
            "umin" => acc.min(x),
            "smax" => if s(acc) >= s(x) { acc } else { x },
            "smin" => if s(acc) <= s(x) { acc } else { x },
            _ => unreachable!(),
        }
    }

    const FOLD_LENS: [i64; 20] = [0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 47, 63, 64, 65, 70];

    /// rustc's `slice.iter().fold(init, op)`: an emptiness test, then a loop of one block tested at its end.
    fn fold_kernel(ty: Type, op: &str, init: u64) -> String {
        let (sh, data) = (ty.bytes().trailing_zeros(), fold_data(ty, &fold_values(80)));
        format!(
            r#"
data @mem local rodata align 16 = "{data}"
func @kernel(i64, i64) -> {ty} export {{
block0(p: i64, n: i64):
  sh = iconst.i64 {sh}
  len = ishl n, sh
  end = iadd p, len
  init = iconst.{ty} {init}
  empty = icmp eq p, end
  brif empty, block3(init), block1
block1:
  zero = iconst.i64 0
  jump block2(zero, init)
block2(i: i64, acc: {ty}):
  off = ishl i, sh
  at = iadd p, off
  x = load.{ty} notrap at
  next = {op} acc, x
  one = iconst.i64 1
  i2 = iadd i, one
  done = icmp eq n, i2
  brif done, block3(next), block2(i2, next)
block3(r: {ty}):
  return r
}}
func @drive(i64, i64) -> {ty} export {{
block0(skip: i64, n: i64):
  base = symbol_addr @mem
  p = iadd base, skip
  r = call @kernel(p, n)
  return r
}}
"#
        )
    }

    /// Runs `drive(skip, n)` before and after: the same results, those of `expect`, in fewer steps once a vector iteration fits.
    fn check_fold(source: &str, ty: Type, vector_trips: i64, expect: impl Fn(&[u64], i64) -> Vec<u64>) {
        let (original, optimized, changed) = vectorize_kernel(source);
        assert!(changed, "{source}");
        let driver = original.decls.func_by_name("drive").unwrap();
        let values = fold_values(80);
        for skip in [0, 1, 3] {
            for n in FOLD_LENS {
                let args = [Val::i64(skip * ty.bytes() as i64), Val::i64(n)];
                let before = run_outcome(&original, driver, &args, 100_000);
                let want: Vec<u64> = expect(&values[skip as usize..], n);
                let got: Vec<u64> = before.result.as_ref().unwrap_or_else(|e| panic!("{args:?}: {e:?}")).iter().map(|v| v.as_u64()).collect();
                assert_eq!(got, want, "{args:?}");
                check_refines(&before, &run_outcome(&optimized, driver, &args, 100_000)).unwrap_or_else(|e| panic!("{args:?}: {e}"));
                assert_eq!(steps(&optimized, &args) < steps(&original, &args), n >= vector_trips, "{args:?}");
            }
        }
    }

    #[test]
    fn bottom_tested_folds_vectorize_and_refine() {
        for ty in [Type::I8, Type::I16, Type::I32, Type::I64] {
            let shape = VecShape::from_lane(ty).unwrap();
            // Two vectors per iteration.
            let trips = 2 * 128 / ty.bits() as i64;
            for (op, bop, init) in [
                ("iadd", BinaryOp::Iadd, 0u64),
                ("iadd", BinaryOp::Iadd, 0x1234_5678_9abc_def1),
                ("umax", BinaryOp::Umax, 0),
                ("umin", BinaryOp::Umin, u64::MAX),
                ("smax", BinaryOp::Smax, 1 << (ty.bits() - 1)),
                ("smin", BinaryOp::Smin, (1 << (ty.bits() - 1)) - 1),
            ] {
                let init = init & mask(ty, u128::MAX) as u64;
                let source = fold_kernel(ty, op, init);
                let (_, optimized, changed) = vectorize_kernel(&source);
                assert!(changed, "{source}");
                let ops = vector_ops(&optimized);
                assert!(ops.iter().any(|d| matches!(*d, InstData::VBinary { op: o, shape: s, .. } if o == bop && s == shape)), "{ops:?}");
                check_fold(&source, ty, trips, |v, n| vec![v[..n as usize].iter().fold(init, |acc, &x| fold_step(ty, op, acc, x))]);
            }
        }
    }

    #[test]
    fn bottom_tested_fold_variants_vectorize_and_refine() {
        let (ty, sum) = (Type::I32, |v: &[u64], n: i64| vec![v[..n as usize].iter().fold(7, |acc, &x| fold_step(Type::I32, "iadd", acc, x))]);
        let base = fold_kernel(ty, "iadd", 7);
        // The loop on the false edge.
        let swapped = base.replace("done = icmp eq n, i2", "done = icmp ne n, i2").replace("brif done, block3(next), block2(i2, next)", "brif done, block2(i2, next), block3(next)");
        assert_ne!(swapped, base);
        check_fold(&swapped, ty, 8, sum);
        // An unsigned and a signed bound.
        for cc in ["ult", "slt"] {
            let bounded = swapped.replace("done = icmp ne n, i2", &format!("done = icmp {cc} i2, n"));
            assert_ne!(bounded, swapped);
            check_fold(&bounded, ty, 8, sum);
            // Entered whatever the length is, the body runs once.
            let unguarded = bounded.replace("brif empty, block3(init), block1", "jump block1");
            assert_ne!(unguarded, bounded);
            check_fold(&unguarded, ty, 8, |v, n| sum(v, n.max(1)));
        }
        // A pointer for induction, tested against the end.
        let pointer = base
            .replace("  jump block2(zero, init)", "  jump block2(p, init)")
            .replace("  off = ishl i, sh\n  at = iadd p, off\n", "")
            .replace("block2(i: i64, acc: i32):", "block2(at: i64, acc: i32):")
            .replace("  one = iconst.i64 1\n  i2 = iadd i, one\n  done = icmp eq n, i2", "  four = iconst.i64 4\n  i2 = iadd at, four\n  done = icmp eq i2, end");
        assert!(pointer.contains("done = icmp eq i2, end") && !pointer.contains("off"), "{pointer}");
        check_fold(&pointer, ty, 8, sum);
    }

    /// rustc's `slice.iter().copied().max()` and `min()`: the first element apart, then the fold of the rest.
    #[test]
    fn bottom_tested_option_reductions_vectorize_and_refine() {
        for ty in [Type::I8, Type::I16, Type::I32, Type::I64] {
            for op in ["umax", "umin", "smax", "smin"] {
                let (sh, size, data) = (ty.bytes().trailing_zeros(), ty.bytes(), fold_data(ty, &fold_values(80)));
                let source = format!(
                    r#"
data @mem local rodata align 16 = "{data}"
func @kernel(i64, i64) -> i8, {ty} export {{
block0(p: i64, n: i64):
  sh = iconst.i64 {sh}
  len = ishl n, sh
  end = iadd p, len
  none = iconst.i8 0
  nothing = iconst.{ty} 0
  empty = icmp eq p, end
  brif empty, block4(none, nothing), block1
block1:
  first = load.{ty} notrap p
  some = iconst.i8 1
  size = iconst.i64 {size}
  second = iadd p, size
  q = nonnull.i64 second
  single = icmp eq end, q
  brif single, block4(some, first), block2
block2:
  zero = iconst.i64 0
  bytes = isub end, q
  rest = ushr bytes, sh
  jump block3(zero, first)
block3(i: i64, acc: {ty}):
  off = ishl i, sh
  at = iadd q, off
  x = load.{ty} notrap at
  next = {op} acc, x
  one = iconst.i64 1
  i2 = iadd i, one
  done = icmp eq rest, i2
  brif done, block4(some, next), block3(i2, next)
block4(tag: i8, r: {ty}):
  return tag, r
}}
func @drive(i64, i64) -> i8, {ty} export {{
block0(skip: i64, n: i64):
  base = symbol_addr @mem
  p = iadd base, skip
  tag, r = call @kernel(p, n)
  return tag, r
}}
"#
                );
                // The loop starts at the second element.
                check_fold(&source, ty, 2 * 128 / ty.bits() as i64 + 1, |v, n| match n {
                    0 => vec![0, 0],
                    _ => vec![1, v[1..n as usize].iter().fold(v[0] & mask(ty, u128::MAX) as u64, |acc, &x| fold_step(ty, op, acc, x))],
                });
            }
        }
    }

    #[test]
    fn bottom_tested_exit_arguments_get_the_last_values() {
        // The sum, the induction's last value, an unchanged param and an outside value all leave by the exit edge.
        let source = fold_kernel(Type::I64, "iadd", 5)
            .replace("jump block2(zero, init)", "jump block2(zero, init, end)")
            .replace("block2(i: i64, acc: i64):", "block2(i: i64, acc: i64, keep: i64):")
            .replace("brif done, block3(next), block2(i2, next)", "brif done, block3(next, i2, keep, len), block2(i2, next, keep)")
            .replace("brif empty, block3(init), block1", "brif empty, block3(init, n, p, len), block1")
            .replace("block3(r: i64):\n  return r", "block3(r: i64, count: i64, e: i64, l: i64):\n  d = isub e, p\n  t = bxor r, count\n  u = bxor t, d\n  w = iadd u, l\n  return w");
        assert!(source.contains("return w") && source.contains("keep: i64") && source.contains("block3(next, i2, keep, len)"), "{source}");
        check_fold(&source, Type::I64, 4, |v, n| {
            let sum = v[..n as usize].iter().fold(5u64, |acc, &x| acc.wrapping_add(x));
            let n = n as u64;
            vec![(sum ^ n ^ (8 * n)).wrapping_add(8 * n)]
        });
    }

    #[test]
    fn bottom_tested_loops_the_exit_cannot_follow_stay_scalar() {
        let base = fold_kernel(Type::I32, "iadd", 0);
        assert!(vectorize_kernel(&base).2);
        for (from, to) in [
            // The sum before the last element.
            ("brif done, block3(next), block2(i2, next)", "brif done, block3(acc), block2(i2, next)"),
            // The last element.
            ("brif done, block3(next), block2(i2, next)", "brif done, block3(x), block2(i2, next)"),
            // A loop value the exit block reads with no argument that is not a latch argument.
            ("brif done, block3(next), block2(i2, next)", "brif done, block4, block2(i2, next)\nblock4:\n  jump block3(acc)"),
            ("brif done, block3(next), block2(i2, next)", "brif done, block4, block2(i2, next)\nblock4:\n  jump block3(x)"),
            // The test on the induction itself: one more iteration.
            ("done = icmp eq n, i2", "done = icmp eq n, i"),
            // A bound that changes.
            ("done = icmp eq n, i2", "done = icmp eq at, i2"),
            // A step that is no power of two.
            ("one = iconst.i64 1", "one = iconst.i64 3"),
            // The loop on both edges.
            ("brif done, block3(next), block2(i2, next)", "brif done, block2(i2, next), block2(i2, next)"),
            ("block2(i: i64, acc: i32):", "block2(i: i64, acc: i32): cold"),
        ] {
            let source = base.replace(from, to);
            assert_ne!(source, base);
            assert!(!vectorize_kernel(&source).2, "{source}");
        }
        // Float sums keep their order.
        let float = base.replace("i32", "f32").replace("iconst.f32 0", "fconst.f32 0x0").replace("iadd acc, x", "fadd acc, x");
        assert!(float.contains("fadd acc, x") && !vectorize_kernel(&float).2, "{float}");
    }

    /// The exit block reads latch values straight, with no exit argument
    /// (`Wave29Lcssa.promote_refines`): they become exit params first.
    #[test]
    fn bottom_tested_liveouts_without_exit_arguments_vectorize_and_refine() {
        let sum32 = |v: &[u64], n: i64| vec![v[..n as usize].iter().fold(0, |acc, &x| fold_step(Type::I32, "iadd", acc, x))];
        let base = fold_kernel(Type::I32, "iadd", 0);
        let direct = base.replace("brif done, block3(next), block2(i2, next)", "brif done, block4, block2(i2, next)\nblock4:\n  jump block3(next)");
        assert_ne!(direct, base);
        check_fold(&direct, Type::I32, 8, sum32);
        // Two of them, one the induction, read by an instruction.
        let base = fold_kernel(Type::I64, "iadd", 5);
        let two = base.replace(
            "brif done, block3(next), block2(i2, next)",
            "brif done, block4, block2(i2, next)\nblock4:\n  w = bxor next, i2\n  jump block3(w)",
        );
        assert_ne!(two, base);
        check_fold(&two, Type::I64, 4, |v, n| vec![v[..n as usize].iter().fold(5u64, |acc, &x| acc.wrapping_add(x)) ^ n as u64]);
    }

    /// `Wave29Lcssa.liveout_must_be_latch_arg`: the last index (the header
    /// param) read after the loop, or a temporary of the last trip, is no
    /// latch argument, and the vector loop has no value for it. The sum and
    /// the count in the same place are.
    #[test]
    fn bottom_tested_liveouts_that_are_no_latch_argument_stay_scalar() {
        let base = fold_kernel(Type::I64, "iadd", 5);
        let reading = |v: &str| {
            let to = format!("brif done, block4, block2(i2, next)\nblock4:\n  w = bxor next, {v}\n  jump block3(w)");
            let source = base.replace("brif done, block3(next), block2(i2, next)", &to);
            assert_ne!(source, base);
            vectorize_kernel(&source).2
        };
        assert!(reading("i2") && reading("next"));
        for v in ["i", "off", "at"] {
            assert!(!reading(v), "{v}");
        }
    }

    /// rustc's `slice.iter_mut().for_each(|x| *x += k)`.
    #[test]
    fn bottom_tested_store_loops_vectorize_and_refine() {
        let source = format!(
            r#"
data @mem local data align 16 = "{}"
func @kernel(i64, i64, i32) export {{
block0(p: i64, n: i64, k: i32):
  zero = iconst.i64 0
  empty = icmp eq n, zero
  brif empty, block2, block1(zero)
block1(i: i64):
  two = iconst.i64 2
  off = ishl i, two
  at = iadd p, off
  x = load.i32 notrap at
  y = iadd x, k
  store notrap y, at
  one = iconst.i64 1
  i2 = iadd i, one
  done = icmp eq n, i2
  brif done, block2, block1(i2)
block2:
  return
}}
func @drive(i64, i64) export {{
block0(skip: i64, n: i64):
  base = symbol_addr @mem
  p = iadd base, skip
  k = iconst.i32 0x01020304
  call @kernel(p, n, k)
  return
}}
"#,
            fold_data(Type::I32, &fold_values(80))
        );
        let (original, optimized, changed) = vectorize_kernel(&source);
        assert!(changed);
        let driver = original.decls.func_by_name("drive").unwrap();
        for skip in [0, 4, 12] {
            for n in FOLD_LENS {
                let args = [Val::i64(skip), Val::i64(n)];
                let before = run_outcome(&original, driver, &args, 100_000);
                assert!(before.result.is_ok());
                check_refines(&before, &run_outcome(&optimized, driver, &args, 100_000)).unwrap_or_else(|e| panic!("{args:?}: {e}"));
                assert_eq!(steps(&optimized, &args) < steps(&original, &args), n >= 8, "{args:?}");
            }
        }
    }

    #[test]
    fn o3_leaves_the_tail_of_a_bottom_tested_fold_alone() {
        for (ty, op) in [(Type::I32, "iadd"), (Type::I32, "umax"), (Type::I64, "smin")] {
            let (original, optimized) = o3(&fold_kernel(ty, op, 3));
            let f = optimized.body(optimized.decls.func_by_name("kernel").unwrap()).unwrap();
            let loads = |t: Type| f.layout_insts().filter(|&(_, i)| matches!(*f.inst(i), InstData::Load { ty: lt, .. } if lt == t)).count();
            // Eight vectors per iteration, one in the second vector loop, and one scalar load: the rest is not unrolled.
            assert_eq!((loads(Type::V128), loads(ty)), (9, 1), "{f}");
            let driver = original.decls.func_by_name("drive").unwrap();
            for skip in [0, 8] {
                for n in FOLD_LENS {
                    let args = [Val::i64(skip), Val::i64(n)];
                    let before = run_outcome(&original, driver, &args, 100_000);
                    assert!(before.result.is_ok());
                    check_refines(&before, &run_outcome(&optimized, driver, &args, 100_000)).unwrap_or_else(|e| panic!("{args:?}: {e}"));
                }
            }
        }
    }

    /// `acc op ext(x)` over `from` elements, `acc` of the wider `to`: rustc's
    /// `iter().map(|&x| x as T).sum()` (a loop tested at its end) or, with
    /// `counted`, a `for` over the indices (tested at its head).
    fn widen_kernel(from: Type, to: Type, ext: &str, op: &str, init: u64, counted: bool) -> String {
        let (sh, data) = (from.bytes().trailing_zeros(), fold_data(from, &fold_values(140)));
        let body = format!("  off = ishl i, sh\n  at = iadd p, off\n  x = load.{from} notrap at\n  w = {ext}.{to} x\n  next = {op} acc, w\n  one = iconst.i64 1\n  i2 = iadd i, one");
        let kernel = if counted {
            format!(
                r#"
block0(p: i64, n: i64):
  sh = iconst.i64 {sh}
  zero = iconst.i64 0
  init = iconst.{to} {init}
  jump block1(zero, init)
block1(i: i64, acc: {to}):
  go = icmp ult i, n
  brif go, block2, block3
block2:
{body}
  jump block1(i2, next)
block3:
  return acc
}}"#
            )
        } else {
            format!(
                r#"
block0(p: i64, n: i64):
  sh = iconst.i64 {sh}
  zero = iconst.i64 0
  init = iconst.{to} {init}
  empty = icmp eq n, zero
  brif empty, block3(init), block2(zero, init)
block2(i: i64, acc: {to}):
{body}
  done = icmp eq n, i2
  brif done, block3(next), block2(i2, next)
block3(r: {to}):
  return r
}}"#
            )
        };
        format!(
            r#"
data @mem local rodata align 16 = "{data}"
func @kernel(i64, i64) -> {to} export {{{kernel}
func @drive(i64, i64) -> {to} export {{
block0(skip: i64, n: i64):
  base = symbol_addr @mem
  p = iadd base, skip
  r = call @kernel(p, n)
  return r
}}
"#
        )
    }

    /// What [`widen_kernel`] returns for the first `n` of `values`.
    fn widen_sum(from: Type, to: Type, ext: &str, op: &str, init: u64, values: &[u64], n: usize) -> u64 {
        let m = mask(to, u128::MAX) as u64;
        values[..n].iter().fold(init, |acc, &x| {
            let x = if ext == "sext" { sext(from, x as u128) as u64 } else { x & mask(from, u128::MAX) as u64 };
            (if op == "isub" { acc.wrapping_sub(x) } else { acc.wrapping_add(x) }) & m
        })
    }

    /// Every pair of a lane type and a wider sum, signed and unsigned.
    fn widen_pairs() -> impl Iterator<Item = (Type, Type, &'static str)> {
        let tys = [Type::I8, Type::I16, Type::I32, Type::I64];
        tys.into_iter().flat_map(move |from| tys.into_iter().filter(move |to| to.bits() > from.bits()).flat_map(move |to| ["uext", "sext"].map(|ext| (from, to, ext))))
    }

    /// `drive(skip, n)` for every length up to 130 gives `widen_sum` before and after.
    fn check_widen(original: &Module, optimized: &Module, (from, to, ext): (Type, Type, &str), op: &str, init: u64) {
        let driver = original.decls.func_by_name("drive").unwrap();
        let values = fold_values(140);
        for skip in [0usize, 1, 5] {
            for n in 0..=130usize {
                let args = [Val::i64((skip * from.bytes() as usize) as i64), Val::i64(n as i64)];
                let before = run_outcome(original, driver, &args, 100_000);
                let got = before.result.as_ref().unwrap_or_else(|e| panic!("{args:?}: {e:?}"))[0].as_u64();
                assert_eq!(got, widen_sum(from, to, ext, op, init, &values[skip..], n), "{from} {ext} {to} {op} {args:?}");
                check_refines(&before, &run_outcome(optimized, driver, &args, 100_000)).unwrap_or_else(|e| panic!("{from} {ext} {to} {op} {args:?}: {e}"));
            }
        }
    }

    #[test]
    fn widening_sums_vectorize_and_refine() {
        for pair @ (from, to, ext) in widen_pairs() {
            // A start the sum wraps from, too.
            for (op, init) in [("iadd", 0u64), ("iadd", u64::MAX - 300), ("isub", 77)] {
                let init = init & mask(to, u128::MAX) as u64;
                for counted in [false, true] {
                    let source = widen_kernel(from, to, ext, op, init, counted);
                    let (original, optimized, changed) = vectorize_kernel(&source);
                    assert!(changed, "{source}");
                    // Lanes of the element type are loaded, pairs of them added in lanes twice as wide up to the sum's.
                    let ops = vector_ops(&optimized);
                    let mut lanes = from;
                    while lanes != to {
                        lanes = Type::int(2 * lanes.bits()).unwrap();
                        let (shape, shift) = (VecShape::from_lane(lanes).unwrap(), if ext == "sext" { BinaryOp::Sshr } else { BinaryOp::Ushr });
                        assert!(ops.iter().any(|d| matches!(*d, InstData::VBinary { op, shape: s, .. } if op == shift && s == shape)), "{source}\n{ops:?}");
                    }
                    let acc = if op == "isub" { BinaryOp::Isub } else { BinaryOp::Iadd };
                    assert!(ops.iter().any(|d| matches!(*d, InstData::VBinary { op, shape, .. } if op == acc && shape == VecShape::from_lane(to).unwrap())), "{ops:?}");
                    check_widen(&original, &optimized, pair, op, init);
                    // Two vectors of the element type a trip.
                    let trips = 2 * 128 / from.bits() as i64;
                    for n in [trips - 1, trips, 130] {
                        let args = [Val::i64(0), Val::i64(n)];
                        assert_eq!(steps(&optimized, &args) < steps(&original, &args), n >= trips, "{from} {ext} {to} {args:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn masked_affine_sums_widen_only_the_totals() {
        let values: Vec<u64> = (0..100).map(|i| u64::from(i < 32 || i % 3 == 1)).collect();
        let data = fold_data(Type::I8, &values);
        for (ty, op, stride) in [("i64", "iadd", 1), ("i32", "isub", -3), ("i64", "iadd", i64::MAX)] {
            let src = format!(r#"
data @flags local rodata align 1 = "{data}"
func @kernel(i64) -> {ty} export {{
block0(n: i64):
  p = symbol_addr @flags
  zero = iconst.i64 0
  z = iconst.{ty} 0
  start = iconst.{ty} -9
  step = iconst.{ty} {stride}
  jump block1(zero, start, z, z)
block1(i: i64, pos: {ty}, count: {ty}, sum: {ty}):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  address = iadd p, i
  bit = load.i8 bool address
  inc = uext.{ty} bit
  c = iadd count, inc
  term = select bit, pos, z
  s = {op} sum, term
  next = iadd pos, step
  one = iconst.i64 1
  j = iadd i, one
  jump block1(j, next, c, s)
block3:
  result = bxor sum, count
  return result
}}
"#);
            for x86_64 in [true, false] {
                let vectorize = |src: &str| {
                    let mut m = parse_module(src).unwrap();
                    m.decls.x86_64 = x86_64;
                    verify_module(&m).unwrap();
                    let id = m.decls.func_by_name("kernel").unwrap();
                    let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
                    let changed = run(m.bodies[id.index()].as_mut().unwrap(), &cx);
                    verify_module(&m).unwrap();
                    (m, id, changed)
                };
                let original = parse_module(&src).unwrap();
                let (m, id, changed) = vectorize(&src);
                assert!(changed, "x86_64={x86_64}\n{src}");
                let f = m.body(id).unwrap();
                assert!(f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::VReduce { shape: VecShape::I8x16, .. })));
                for n in 0..=100 {
                    let args = [Val::i64(n)];
                    let before = run_outcome(&original, id, &args, 10000);
                    assert!(before.result.is_ok());
                    check_refines(&before, &run_outcome(&m, id, &args, 10000)).unwrap_or_else(|e| panic!("x86_64={x86_64} n={n}: {e}\n{m}"));
                }
                // Without `bool`, `Widen::Masked` (which assumes 0/1 flags and reduces in i8x16)
                // must not fire; if mixed-width vectorization handles it, it must stay sound for any byte value.
                let plain_src = src.replace("load.i8 bool", "load.i8");
                let plain_orig = parse_module(&plain_src).unwrap();
                let (m_plain, id_plain, _) = vectorize(&plain_src);
                let f_plain = m_plain.body(id_plain).unwrap();
                assert!(!f_plain.layout_insts().any(|(_, i)| matches!(f_plain.inst(i), InstData::VReduce { shape: VecShape::I8x16, .. })));
                for n in [0, 1, 7, 16, 33, 100] {
                    let args = [Val::i64(n)];
                    let before = run_outcome(&plain_orig, id_plain, &args, 10000);
                    check_refines(&before, &run_outcome(&m_plain, id_plain, &args, 10000)).unwrap();
                }
                assert!(!vectorize(&src.replace("load.i8 bool", "load.i8 bool volatile")).2);
            }
        }
    }

    #[test]
    fn x86_64_u8_to_u32_widening_sum_widens_to_i64_lanes_and_refines() {
        for (op, init) in [("iadd", 0u64), ("iadd", u32::MAX as u64 - 100), ("isub", 77)] {
            let source = widen_kernel(Type::I8, Type::I32, "uext", op, init, false);
            let original = parse_module(&source).unwrap();
            verify_module(&original).unwrap();
            let mut optimized = original.clone();
            optimized.decls.x86_64 = true;
            let k = optimized.decls.func_by_name("kernel").unwrap();
            let cx = PassCtx { decls: &optimized.decls, level: crate::OptLevel::O3, attrs: None };
            let changed = run(optimized.bodies[k.index()].as_mut().unwrap(), &cx);
            assert!(changed, "{source}");
            verify_module(&optimized).unwrap();
            let ops = vector_ops(&optimized);
            assert!(
                ops.iter().any(|d| matches!(*d, InstData::VBinary { op: BinaryOp::Ushr, shape: VecShape::I64x2, .. })),
                "expected 3-step u8->u64 widening for psadbw:\n{ops:?}"
            );
            check_widen(&original, &optimized, (Type::I8, Type::I32, "uext"), op, init);
        }
    }

    #[test]
    fn a_sum_of_compares_or_of_wider_values_is_not_a_widening_sum() {
        // `count += (x as u32) as u64` of `i8` elements is widened from `i8`, not from the `i32` in between.
        let twice = widen_kernel(Type::I8, Type::I64, "uext", "iadd", 3, true).replace("  w = uext.i64 x\n", "  m = sext.i32 x\n  w = uext.i64 m\n");
        assert!(twice.contains("m = sext.i32 x"));
        let (original, optimized, _) = vectorize_kernel(&twice);
        let driver = original.decls.func_by_name("drive").unwrap();
        for n in 0..=130 {
            let args = [Val::i64(1), Val::i64(n)];
            check_refines(&run_outcome(&original, driver, &args, 100_000), &run_outcome(&optimized, driver, &args, 100_000)).unwrap_or_else(|e| panic!("{args:?}: {e}"));
        }
        // A count of i32 matches widens directly from i32 (not from i8).
        let count = widen_kernel(Type::I32, Type::I64, "uext", "iadd", 0, true).replace("  w = uext.i64 x\n", "  k = iconst.i32 100\n  c = icmp slt x, k\n  w = uext.i64 c\n");
        assert!(count.contains("c = icmp slt x, k"));
        let (original, optimized, changed) = vectorize_kernel(&count);
        assert!(changed);
        let ops = vector_ops(&optimized);
        assert!(ops.iter().any(|d| matches!(d, InstData::VBinary { op: BinaryOp::Ushr | BinaryOp::Sshr, shape: VecShape::I64x2, .. })));
        assert!(!ops.iter().any(|d| matches!(d, InstData::VBinary { op: BinaryOp::Ushr | BinaryOp::Sshr, shape: VecShape::I16x8 | VecShape::I32x4, .. })));
        let driver = original.decls.func_by_name("drive").unwrap();
        for n in 0..=40 {
            let args = [Val::i64(4), Val::i64(n)];
            check_refines(&run_outcome(&original, driver, &args, 100_000), &run_outcome(&optimized, driver, &args, 100_000)).unwrap_or_else(|e| panic!("{args:?}: {e}"));
        }
    }

    /// `(vector loads, element loads)` of `kernel`.
    fn kernel_loads(m: &Module, elem: Type) -> (usize, usize) {
        let f = m.body(m.decls.func_by_name("kernel").unwrap()).unwrap();
        let loads = |t: Type| f.layout_insts().filter(|&(_, i)| matches!(*f.inst(i), InstData::Load { ty, .. } if ty == t)).count();
        (loads(Type::V128), loads(elem))
    }

    #[test]
    fn o3_sums_in_eight_parts_then_one_vector_at_a_time() {
        for pair @ (from, to, ext) in widen_pairs() {
            for counted in [false, true] {
                let init = 0xffff_ffff_ffff_ff00 & mask(to, u128::MAX) as u64;
                let (original, optimized) = o3(&widen_kernel(from, to, ext, "iadd", init, counted));
                // Eight vectors a trip, then one a trip, then one element.
                assert_eq!(kernel_loads(&optimized, from), (9, 1), "{from} {ext} {to}");
                check_widen(&original, &optimized, pair, "iadd", init);
            }
        }
        // Lengths around every loop's trip: 32 elements a trip, 4 a trip, 1.
        let (original, optimized) = o3(&fold_kernel(Type::I32, "iadd", 9));
        let driver = original.decls.func_by_name("drive").unwrap();
        for n in 0..=70 {
            let args = [Val::i64(4), Val::i64(n)];
            let before = run_outcome(&original, driver, &args, 100_000);
            check_refines(&before, &run_outcome(&optimized, driver, &args, 100_000)).unwrap_or_else(|e| panic!("{args:?}: {e}"));
            // The second loop already pays with one vector.
            assert!(n < 4 || steps(&optimized, &args) < steps(&original, &args), "{args:?}");
        }
    }

    /// `acc = acc op (x cmp 0)` over `n` elements of `ty` from `p`, `acc`
    /// an `i8` flag: whether any element is nonzero (`bor`, `ne`) or all
    /// are zero (`band`, `eq`).
    fn zero_kernel(ty: Type, op: &str, cmp: &str, init: u8, values: &[u64]) -> String {
        let (sh, data) = (ty.bytes().trailing_zeros(), fold_data(ty, values));
        format!(
            r#"
data @mem local rodata align 16 = "{data}"
func @kernel(i64, i64) -> i8 export {{
block0(p: i64, n: i64):
  sh = iconst.i64 {sh}
  zero = iconst.i64 0
  init = iconst.i8 {init}
  jump block1(zero, init)
block1(i: i64, acc: i8):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  off = ishl i, sh
  at = iadd p, off
  x = load.{ty} notrap at
  z = iconst.{ty} 0
  c = icmp {cmp} x, z
  next = {op} acc, c
  one = iconst.i64 1
  i2 = iadd i, one
  jump block1(i2, next)
block3:
  return acc
}}
func @drive(i64, i64) -> i8 export {{
block0(skip: i64, n: i64):
  base = symbol_addr @mem
  p = iadd base, skip
  r = call @kernel(p, n)
  return r
}}
"#
        )
    }

    #[test]
    fn o3_reductions_in_eight_parts_refine() {
        // Every reduction the paired accumulators take, of every lane width,
        // over lengths around each loop's trip (128 bytes, 16, one element)
        // and from unaligned starts.
        const LENS: [i64; 18] = [0, 1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 256, 300, 390];
        let check = |original: &Module, optimized: &Module| {
            let driver = original.decls.func_by_name("drive").unwrap();
            for skip in [0, 1, 8] {
                for n in LENS {
                    let args = [Val::i64(skip), Val::i64(n)];
                    let before = run_outcome(original, driver, &args, 1_000_000);
                    assert!(before.result.is_ok());
                    check_refines(&before, &run_outcome(optimized, driver, &args, 1_000_000)).unwrap_or_else(|e| panic!("{args:?}: {e}"));
                }
            }
        };
        let values = fold_values(400);
        for ty in [Type::I8, Type::I16, Type::I32, Type::I64] {
            for op in ["iadd", "isub", "umin", "umax", "smin", "smax"] {
                let source = fold_kernel(ty, op, 0x5a).replace(&fold_data(ty, &fold_values(80)), &fold_data(ty, &values));
                let (original, optimized) = o3(&source);
                if ty != Type::I64 && op != "isub" {
                    assert_eq!(kernel_loads(&optimized, ty), (9, 1), "{ty} {op}");
                }
                check(&original, &optimized);
            }
        }
        // Mostly zeros: a nonzero element in some parts of some trips only.
        let mut sparse = vec![0u64; 400];
        (sparse[130], sparse[200], sparse[351]) = (0x80, 0x8000_0000_0000_0000, 1);
        for ty in [Type::I8, Type::I16, Type::I32, Type::I64] {
            for (op, cmp, init) in [("bor", "ne", 0), ("band", "eq", 1)] {
                let (original, optimized) = o3(&zero_kernel(ty, op, cmp, init, &sparse));
                assert_eq!(kernel_loads(&optimized, ty), (9, 1), "{ty} {op}");
                check(&original, &optimized);
            }
        }
    }

    #[test]
    fn eight_parts_only_while_they_fit_the_registers() {
        // `k` sums of the one load: `8 * (k + 1)` vectors live in a trip of
        // eight, `4 * (k + 1)` in one of four.
        let sums = |k: usize| {
            let params: String = (0..k).map(|j| format!(", a{j}: i32")).collect();
            let adds: String = (0..k).map(|j| format!("  s{j} = iadd a{j}, x\n")).collect();
            let (zeros, next): (String, String) = ((0..k).map(|_| ", zero").collect(), (0..k).map(|j| format!(", s{j}")).collect());
            let fold: String = (1..k).map(|j| format!("  r{j} = bxor r{}, a{j}\n", j - 1)).collect();
            format!(
                r#"
data @mem local rodata align 16 = "{data}"
func @kernel(i64, i64) -> i32 export {{
block0(p: i64, n: i64):
  zero = iconst.i32 0
  start = iconst.i64 0
  jump block1(start{zeros})
block1(i: i64{params}):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  two = iconst.i64 2
  off = ishl i, two
  at = iadd p, off
  x = load.i32 notrap at
{adds}  one = iconst.i64 1
  i2 = iadd i, one
  jump block1(i2{next})
block3:
  r0 = bxor a0, zero
{fold}  return r{last}
}}
func @drive(i64, i64) -> i32 export {{
block0(skip: i64, n: i64):
  base = symbol_addr @mem
  p = iadd base, skip
  r = call @kernel(p, n)
  return r
}}
"#,
                data = fold_data(Type::I32, &fold_values(80)),
                last = k - 1
            )
        };
        for (k, vectors) in [(1, 9), (3, 9), (4, 2)] {
            let (original, optimized) = o3(&sums(k));
            assert_eq!(kernel_loads(&optimized, Type::I32), (vectors, 1), "{k} sums");
            let driver = original.decls.func_by_name("drive").unwrap();
            for n in FOLD_LENS {
                let args = [Val::i64(8), Val::i64(n)];
                check_refines(&run_outcome(&original, driver, &args, 100_000), &run_outcome(&optimized, driver, &args, 100_000)).unwrap_or_else(|e| panic!("{args:?}: {e}"));
            }
        }
        // A loop that stores keeps two vectors a trip, and O2 never takes four.
        let (_, stores) = o3(&LOOP.replace("local {", "export {"));
        let f = stores.body(stores.decls.func_by_name("kernel").unwrap()).unwrap();
        assert_eq!(f.layout_insts().filter(|&(_, i)| matches!(*f.inst(i), InstData::Load { ty: Type::V128, .. })).count(), 2, "{f}");
        let (_, o2, changed) = vectorize_kernel(&fold_kernel(Type::I32, "iadd", 0));
        assert!(changed);
        assert_eq!(kernel_loads(&o2, Type::I32), (2, 1));
    }

    /// `source` after the whole O3 pipeline for x86-64.
    fn o3_x86(source: &str) -> (Module, Module) {
        let original = parse_module(source).unwrap();
        let mut optimized = original.clone();
        crate::optimize_module_hooked_for_target(&mut optimized, crate::OptLevel::O3, None, "x86_64-unknown-linux-gnu", crate::InlinePolicy::Default);
        verify_module(&optimized).unwrap();
        (original, optimized)
    }

    /// `v.iter().map(|&x| x * k + 7).collect()` on `u64`: the 64-bit lane
    /// product (`x86_mul64_ok`, `Wave29Mul64.lower_correct`). A constant that
    /// a shift and a subtract replace vectorizes with or without AVX2; any
    /// other only with AVX2 (eight 128-bit instructions for two lanes cost
    /// more than two `imul`s).
    fn mul64_kernel(features: &str, k: &str) -> String {
        let attrs = if features.is_empty() { String::new() } else { format!(" target_features \"{features}\"") };
        format!(
            r#"
data @mem local data align 16 = "{}"
func @kernel(i64, i64, i64) export{attrs} {{
block0(p: i64, n: i64, k: i64):
  zero = iconst.i64 0
  empty = icmp eq n, zero
  brif empty, block2, block1(zero)
block1(i: i64):
  three = iconst.i64 3
  off = ishl i, three
  at = iadd p, off
  x = load.i64 notrap at
  {k}
  y = imul x, m
  seven = iconst.i64 7
  z = iadd y, seven
  store notrap z, at
  one = iconst.i64 1
  i2 = iadd i, one
  done = icmp eq n, i2
  brif done, block2, block1(i2)
block2:
  return
}}
func @drive(i64, i64) export {{
block0(skip: i64, n: i64):
  base = symbol_addr @mem
  p = iadd base, skip
  k = iconst.i64 -7046029254386353131
  call @kernel(p, n, k)
  return
}}
"#,
            fold_data(Type::I64, &fold_values(80))
        )
    }

    #[test]
    fn i64_products_vectorize_on_x86_64_where_they_pay() {
        let imuls = |m: &Module| {
            let f = m.body(m.decls.func_by_name("kernel").unwrap()).unwrap();
            f.layout_insts().filter(|&(_, i)| matches!(*f.inst(i), InstData::VBinary { op: BinaryOp::Imul, shape, .. } if matches!(shape, VecShape::I64x2 | VecShape::I64x4))).count()
        };
        for (features, k, vector) in [
            ("avx2", "m = iconst.i64 31", true),
            ("", "m = iconst.i64 31", true),
            ("avx2", "m = iconst.i64 -7046029254386353131", true),
            ("avx2", "m = iadd k, zero", true),
            ("", "m = iadd k, zero", false),
            ("", "m = iconst.i64 -7046029254386353131", false),
        ] {
            let source = mul64_kernel(features, k);
            let (original, optimized) = o3_x86(&source);
            assert_eq!(imuls(&optimized) != 0, vector, "{features:?} {k}: {}", optimized.body(optimized.decls.func_by_name("kernel").unwrap()).unwrap());
            check_drive(&original, &optimized);
        }
    }

    fn check_drive(original: &Module, optimized: &Module) {
        let driver = original.decls.func_by_name("drive").unwrap();
        for skip in [0, 4, 8] {
            for n in FOLD_LENS {
                let args = [Val::i64(skip), Val::i64(n)];
                check_refines(&run_outcome(original, driver, &args, 100_000), &run_outcome(optimized, driver, &args, 100_000)).unwrap_or_else(|e| panic!("{args:?}: {e}"));
            }
        }
    }

    #[test]
    fn x86_streams_small_float_updates_one_vector_at_a_time() {
        for (elem, ty) in [(Elem::F32, Type::F32), (Elem::F64, Type::F64)] {
            let lane = elem.ty();
            let source = LOOP
                .replace("zero 192", &format!("= \"{}\"", mem_data(elem, &default_mem())))
                .replace("local {", "export {")
                .replace("shift = iconst.i64 2", &format!("shift = iconst.i64 {}", elem.shift()))
                .replace(
                    "x = load.i32 aligned from\n  seven = iconst.i32 7\n  y = iadd x, seven",
                    &format!("x = load.{lane} from\n  p = fmul x, x\n  old = load.{lane} to\n  y = fadd old, p"),
                );
            let (original, optimized) = o3_x86(&source);
            let f = optimized.body(optimized.decls.func_by_name("kernel").unwrap()).unwrap();
            // The wide body starts both loads before the multiply and
            // finishes each store before the next pair of loads.
            let schedule = |&b: &Block| -> String {
                f.block_insts(b).iter().filter_map(|&i| match *f.inst(i) {
                    InstData::Load { ty: Type::V128, .. } => Some('L'),
                    InstData::VBinary { op: BinaryOp::Fmul, .. } => Some('M'),
                    InstData::VBinary { op: BinaryOp::Fadd, .. } => Some('A'),
                    InstData::Store { value, .. } if f.value_type(value) == Type::V128 => Some('S'),
                    _ => None,
                }).collect()
            };
            assert!(f.layout.iter().any(|b| schedule(b) == "LLMAS".repeat(MAX_UF)), "{f}");
            assert_eq!(kernel_loads(&optimized, ty), (2 * (MAX_UF + 1), 2));
            // A fixed 64-byte separation rules out a 128-byte iteration
            // but still allows the original two-vector loop.
            let shifted = source.replace("to = iadd dst, offset", "gap = iconst.i64 64\n  to = iadd from, gap");
            let mut narrow = parse_module(&shifted).unwrap();
            narrow.decls.x86_64 = true;
            let k = narrow.decls.func_by_name("kernel").unwrap();
            let cx = PassCtx { decls: &narrow.decls, level: crate::OptLevel::O3, attrs: None };
            assert!(crate::run_pass("loop_vectorize", narrow.bodies[k.index()].as_mut().unwrap(), &cx));
            verify_module(&narrow).unwrap();
            assert_eq!(kernel_loads(&narrow, ty), (4, 2));

            let driver = original.decls.func_by_name("drive").unwrap();
            for disp in [0, ty.bytes() as i64, 64, 384] {
                for n in 0..=41 {
                    let args = [Val::i64(disp), Val::i64(n)];
                    let before = run_outcome(&original, driver, &args, 100_000);
                    assert!(before.result.is_ok());
                    check_refines(&before, &run_outcome(&optimized, driver, &args, 100_000))
                        .unwrap_or_else(|e| panic!("{lane} {args:?}: {e}"));
                }
            }
        }
    }

    #[test]
    fn x86_sums_in_two_vectors_a_trip_but_min_and_max_in_four() {
        // A sum: one cycle a step, two vectors a trip are what x86's
        // loads from L2 keep up with. A `umax` without SSE4.1 is a chain of
        // several: four, then one vector a trip.
        for (op, vectors) in [("iadd", 2), ("umax", 5)] {
            let (original, optimized) = o3_x86(&fold_kernel(Type::I32, op, 0));
            assert_eq!(kernel_loads(&optimized, Type::I32), (vectors, 1), "{op}");
            check_drive(&original, &optimized);
            // Elsewhere, eight.
            let (_, other) = o3(&fold_kernel(Type::I32, op, 0));
            assert_eq!(kernel_loads(&other, Type::I32), (9, 1), "{op}");
        }
    }

    #[test]
    fn a_vector_loop_with_a_known_trip_count_unrolls_whole() {
        // `for i in 0..32 { dst[i] = src[i] ^ 7 }`: four trips of eight,
        // nothing left for the scalar loop, whose guard folds; the four trips
        // unroll into straight code.
        let source = format!(
            r#"
data @mem local rodata align 16 = "{data}"
data @out local data align 16 zero 128
func @kernel(i64, i64) export {{
  noalias_args 0 1
block0(dst: i64, src: i64):
  n = iconst.i64 32
  zero = iconst.i64 0
  jump block1(zero)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  two = iconst.i64 2
  off = ishl i, two
  from = iadd src, off
  to = iadd dst, off
  x = load.i32 notrap from
  seven = iconst.i32 7
  y = bxor x, seven
  store notrap y, to
  one = iconst.i64 1
  next = iadd i, one
  jump block1(next)
block3:
  return
}}
func @drive(i64) -> i64 export {{
block0(skip: i64):
  base = symbol_addr @mem
  src = iadd base, skip
  dst = symbol_addr @out
  call @kernel(dst, src)
  a = load.i64 dst
  b = load.i64 dst+64
  c = load.i64 dst+120
  ab = bxor a, b
  r = bxor ab, c
  return r
}}
"#,
            data = fold_data(Type::I32, &fold_values(80))
        );
        let (original, optimized) = o3(&source);
        let f = optimized.body(optimized.decls.func_by_name("kernel").unwrap()).unwrap();
        let ana = crate::util::analyses_loops(f);
        assert!(ana.li().loops.is_empty(), "{f}");
        drop(ana);
        assert!(f.layout_insts().any(|(_, i)| matches!(*f.inst(i), InstData::Load { ty: Type::V128, .. })), "{f}");
        let driver = original.decls.func_by_name("drive").unwrap();
        for skip in [0, 4, 8] {
            let args = [Val::i64(skip)];
            check_refines(&run_outcome(&original, driver, &args, 100_000), &run_outcome(&optimized, driver, &args, 100_000)).unwrap_or_else(|e| panic!("{args:?}: {e}"));
        }
    }

    #[test]
    fn wasm32_does_not_widen_sums() {
        let source = wasm32_kernel("iadd", "iadd").replace("-> i32 export", "-> i64 export").replace("acc: i32", "acc: i64").replace("  acc2 = iadd acc, x\n", "  w = uext.i64 x\n  acc2 = iadd acc, w\n").replace("  jump block1(zero, zero)", "  z = iconst.i64 0\n  jump block1(zero, z)");
        assert!(source.contains("w = uext.i64 x") && source.contains("jump block1(zero, z)"));
        let mut m = parse_module(&source).unwrap();
        verify_module(&m).unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        let k = m.decls.func_by_name("kernel").unwrap();
        crate::run_pass("loop_vectorize", m.bodies[k.index()].as_mut().unwrap(), &cx);
        verify_module(&m).unwrap();
        let f = m.body(k).unwrap();
        for (_, i) in f.layout_insts() {
            assert!(wasm_simd_ok(f.inst(i)), "{:?} does not lower on wasm32:\n{f}", f.inst(i));
        }
    }

    #[test]
    fn single_base_indexed_loop_promotes_to_pointer_iv_when_safe() {
        let bounded = format!(
            r#"
data @mem local rodata align 16 = "{data}"
func @sum_bounded(i64, i64) -> i32 export {{
block0(base: i64, n_raw: i64):
  mask = iconst.i64 255
  n = band n_raw, mask
  zero = iconst.i64 0
  z32 = iconst.i32 0
  jump block1(zero, z32)
block1(i: i64, acc: i32):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  two = iconst.i64 2
  off = ishl i, two
  p = iadd base, off
  x = load.i32 notrap p
  acc2 = iadd acc, x
  one = iconst.i64 1
  next = iadd i, one
  jump block1(next, acc2)
block3:
  return acc
}}
func @sum_unbounded(i64, i64) -> i32 export {{
block0(base: i64, n: i64):
  zero = iconst.i64 0
  z32 = iconst.i32 0
  jump block1(zero, z32)
block1(i: i64, acc: i32):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  two = iconst.i64 2
  off = ishl i, two
  p = iadd base, off
  x = load.i32 notrap p
  acc2 = iadd acc, x
  one = iconst.i64 1
  next = iadd i, one
  jump block1(next, acc2)
block3:
  return acc
}}
func @drive(i64) -> i64 export {{
block0(n: i64):
  base = symbol_addr @mem
  a = call @sum_bounded(base, n)
  b = call @sum_unbounded(base, n)
  wa = uext.i64 a
  wb = uext.i64 b
  c = iconst.i64 32
  hi = ishl wa, c
  r = bor hi, wb
  return r
}}
"#,
            data = fold_data(Type::I32, &fold_values(80))
        );
        let (original, optimized) = o3(&bounded);
        let fb = optimized.body(optimized.decls.func_by_name("sum_bounded").unwrap()).unwrap();
        let fu = optimized.body(optimized.decls.func_by_name("sum_unbounded").unwrap()).unwrap();
        let vec_block_shifts = |f: &Function| -> usize {
            f.layout
                .iter()
                .filter(|&&b| f.block_insts(b).iter().any(|&i| matches!(*f.inst(i), InstData::Load { ty: Type::V128, .. })))
                .map(|&b| f.block_insts(b).iter().filter(|&&i| matches!(*f.inst(i), InstData::Binary { op: BinaryOp::Ishl, .. })).count())
                .sum()
        };
        assert_eq!(vec_block_shifts(fb), 0, "bounded single-base loop should use pointer IV:\n{fb}");
        assert!(vec_block_shifts(fu) > 0, "unbounded n*4 may wrap so indexed IV must stay:\n{fu}");
        let driver = original.decls.func_by_name("drive").unwrap();
        for n in [0, 1, 3, 4, 7, 8, 15, 16, 33, 64] {
            let args = [Val::i64(n)];
            check_refines(&run_outcome(&original, driver, &args, 100_000), &run_outcome(&optimized, driver, &args, 100_000))
                .unwrap_or_else(|e| panic!("n={n}: {e}"));
        }
    }

    fn f32_bytes_data(xs: &[f32]) -> String {
        xs.iter().flat_map(|x| x.to_le_bytes()).map(|b| format!("\\{b:02x}")).collect()
    }

    fn f64_bytes_data(xs: &[f64]) -> String {
        xs.iter().flat_map(|x| x.to_le_bytes()).map(|b| format!("\\{b:02x}")).collect()
    }

    /// Ordered `f32` dot product with an in-loop `b[i]` bounds check: vectorizes
    /// contiguous loads and `fmul.4s`, hoists the bounds check into the vector
    /// guard, preserves strict left-to-right IEEE-754 `fadd` order (non-associative
    /// magnitudes, signed zeros, subnormals, NaN payloads), and preserves exact
    /// out-of-bounds panic index semantics.
    #[test]
    fn ordered_f32_dot_product_vectorizes_with_strict_ieee754_order_and_bce() {
        let a_vals: Vec<f32> = (0..36)
            .map(|i| match i % 7 {
                0 => 1e10_f32,
                1 => 1.0_f32,
                2 => -1e10_f32,
                3 => -0.0_f32,
                4 => f32::from_bits(1),
                5 => -f32::from_bits(3),
                _ => (i as f32) * 0.137 - 2.5,
            })
            .collect();
        let b_vals: Vec<f32> = (0..36)
            .map(|i| match i % 5 {
                0 => 1.0_f32,
                1 => -0.0_f32,
                2 => 0.5_f32,
                3 => 1e-6_f32,
                _ => -(i as f32) * 0.271 + 1.25,
            })
            .collect();
        let src = format!(
            r#"
decl @panic_bounds(i64, i64) import cold noreturn
data @a local rodata align 16 = "{da}"
data @b local rodata align 16 = "{db}"
func @dot(i64, i64, i64, i64, f32) -> f32 export {{
  noalias_args 0 2
block0(pa: i64, na: i64, pb: i64, nb: i64, init: f32):
  z = iconst.i64 0
  jump block1(z, init)
block1(i: i64, acc: f32):
  go = icmp ugt na, i
  brif go, block2, block4
block2:
  one = iconst.i64 1
  inext = iadd i, one
  two = iconst.i64 2
  off = ishl i, two
  xa = iadd pa, off
  x = load.f32 notrap xa
  ok = icmp ugt nb, i
  brif ok, block3, block5
block3:
  xb = iadd pb, off
  y = load.f32 notrap xb
  prod = fmul x, y
  acc2 = fadd acc, prod
  jump block1(inext, acc2)
block4:
  return acc
block5: cold
  call @panic_bounds(i, nb)
  trap 1
}}
func @drive(i64, i64, i32) -> i32 export {{
block0(na: i64, nb: i64, init_bits: i32):
  pa = symbol_addr @a
  pb = symbol_addr @b
  init = bitcast.f32 init_bits
  r = call @dot(pa, na, pb, nb, init)
  bits = bitcast.i32 r
  return bits
}}
"#,
            da = f32_bytes_data(&a_vals),
            db = f32_bytes_data(&b_vals),
        );
        let (orig, opt) = o3(&src);
        let f = opt.body(opt.decls.func_by_name("dot").unwrap()).unwrap();
        assert!(
            f.layout_insts().any(|(_, i)| matches!(
                *f.inst(i),
                InstData::VBinary { op: BinaryOp::Fmul, shape: VecShape::F32x4, .. }
            )),
            "expected vectorized fmul.f32x4:\n{f}"
        );
        assert!(
            f.layout_insts().any(|(_, i)| matches!(
                *f.inst(i),
                InstData::ExtractLane { shape: VecShape::F32x4, .. }
            )),
            "expected ordered lane extraction:\n{f}"
        );
        assert!(
            !f.layout_insts().any(|(_, i)| matches!(*f.inst(i), InstData::VReduce { .. })),
            "ordered FP reduction must not emit unordered VReduce:\n{f}"
        );

        let drive = orig.decls.func_by_name("drive").unwrap();
        for &init_bits in &[0u32, 0x8000_0000u32, 0x7fc0_1234u32, (1e10_f32).to_bits()] {
            for na in [0i64, 1, 3, 4, 5, 15, 16, 17, 20, 31, 32, 33, 36] {
                for nb in [na, 0, na - 1, na / 2, 36] {
                    if nb < 0 {
                        continue;
                    }
                    let args = [Val::i64(na), Val::i64(nb), Val::i32(init_bits as i32)];
                    let before = run_outcome(&orig, drive, &args, 100_000);
                    let after = run_outcome(&opt, drive, &args, 100_000);
                    check_refines(&before, &after)
                        .unwrap_or_else(|e| panic!("init={init_bits:#x} na={na} nb={nb}: {e}"));
                }
            }
        }
    }

    /// Ordered `f64` reductions (`fadd` with accumulator on RHS and `fsub` with
    /// accumulator on LHS), bottom-tested loop shape, mixed-width `f64` store +
    /// `f32` ordered reduction, and target coverage (x86-64 AVX2 and wasm32 SIMD128).
    #[test]
    fn ordered_fp_reductions_cover_f64_sub_rhs_mixed_width_and_targets() {
        let a64: Vec<f64> = (0..20)
            .map(|i| match i % 4 {
                0 => 1e16,
                1 => 1.0,
                2 => -1e16,
                _ => -0.0,
            })
            .collect();
        let b64: Vec<f64> = (0..20).map(|i| if i % 3 == 0 { -0.0 } else { 0.5 + i as f64 }).collect();
        let src64 = format!(
            r#"
data @a local rodata align 16 = "{da}"
data @b local rodata align 16 = "{db}"
func @dot_rhs_and_sub(i64, i64, i64, f64, f64) -> f64 export {{
block0(pa: i64, pb: i64, n: i64, s0: f64, d0: f64):
  z = iconst.i64 0
  jump block1(z, s0, d0)
block1(i: i64, s: f64, d: f64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  three = iconst.i64 3
  off = ishl i, three
  xa = iadd pa, off
  xb = iadd pb, off
  x = load.f64 notrap xa
  y = load.f64 notrap xb
  p = fmul x, y
  s2 = fadd p, s
  d2 = fsub d, p
  one = iconst.i64 1
  inext = iadd i, one
  jump block1(inext, s2, d2)
block3:
  r = fadd s, d
  return r
}}
func @drive(i64, i64, i64) -> i64 export {{
block0(n: i64, s0_bits: i64, d0_bits: i64):
  pa = symbol_addr @a
  pb = symbol_addr @b
  s0 = bitcast.f64 s0_bits
  d0 = bitcast.f64 d0_bits
  r = call @dot_rhs_and_sub(pa, pb, n, s0, d0)
  bits = bitcast.i64 r
  return bits
}}
"#,
            da = f64_bytes_data(&a64),
            db = f64_bytes_data(&b64),
        );
        let (orig, opt) = o3(&src64);
        let f = opt.body(opt.decls.func_by_name("dot_rhs_and_sub").unwrap()).unwrap();
        assert!(
            f.layout_insts().any(|(_, i)| matches!(
                *f.inst(i),
                InstData::VBinary { op: BinaryOp::Fmul, shape: VecShape::F64x2, .. }
            )),
            "expected f64x2 fmul:\n{f}"
        );
        let drive = orig.decls.func_by_name("drive").unwrap();
        for &(s0, d0) in &[(0u64, 0u64), (1u64 << 63, 1u64 << 63), (0x7ff8_0000_0000_1234u64, 0u64)] {
            for n in [0i64, 1, 2, 3, 7, 8, 9, 16, 19, 20] {
                let args = [Val::i64(n), Val::i64(s0 as i64), Val::i64(d0 as i64)];
                check_refines(&run_outcome(&orig, drive, &args, 100_000), &run_outcome(&opt, drive, &args, 100_000))
                    .unwrap_or_else(|e| panic!("n={n}: {e}"));
            }
        }

        // Mixed width (`f64` store + `f32` ordered reduction -> `vf = 2` active lanes in `f32x4`).
        let a32: Vec<f32> = (0..16).map(|i| (i as f32) * 0.25 - 1.5).collect();
        let b64_src: Vec<f64> = (0..16).map(|i| (i as f64) * 0.5 + 1.0).collect();
        let mixed = format!(
            r#"
data @a32 local rodata align 16 = "{da32}"
data @b64 local rodata align 16 = "{db64}"
data @dst64 local data align 16 zero 128
func @mixed(i64, i64, i64, i64) -> f32 export {{
  noalias_args 0 1 2
block0(pa: i64, pb: i64, pd: i64, n: i64):
  z = iconst.i64 0
  s0 = fconst.f32 0x0
  jump block1(z, s0)
block1(i: i64, s: f32):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  two = iconst.i64 2
  three = iconst.i64 3
  o32 = ishl i, two
  o64 = ishl i, three
  xa = iadd pa, o32
  xb = iadd pb, o64
  xd = iadd pd, o64
  x = load.f32 notrap xa
  sq = fmul x, x
  y = load.f64 notrap xb
  w = fadd y, y
  store notrap w, xd
  s2 = fadd s, sq
  one = iconst.i64 1
  inext = iadd i, one
  jump block1(inext, s2)
block3:
  return s
}}
func @drive(i64) -> i32 export {{
block0(n: i64):
  pa = symbol_addr @a32
  pb = symbol_addr @b64
  pd = symbol_addr @dst64
  r = call @mixed(pa, pb, pd, n)
  bits = bitcast.i32 r
  return bits
}}
"#,
            da32 = f32_bytes_data(&a32),
            db64 = f64_bytes_data(&b64_src),
        );
        let (orig_m, opt_m) = o3(&mixed);
        let fm = opt_m.body(opt_m.decls.func_by_name("mixed").unwrap()).unwrap();
        assert!(
            fm.layout_insts().any(|(_, i)| matches!(
                *fm.inst(i),
                InstData::ExtractLane { shape: VecShape::F32x4, lane: 1, .. }
            )),
            "expected f32x4 lane extraction:\n{fm}"
        );
        assert!(
            !fm.layout_insts().any(|(_, i)| matches!(
                *fm.inst(i),
                InstData::ExtractLane { shape: VecShape::F32x4, lane: 2 | 3, .. }
            )),
            "mixed-width vf=2 must never extract inactive lanes 2 or 3:\n{fm}"
        );
        let dm = orig_m.decls.func_by_name("drive").unwrap();
        for n in [0i64, 1, 2, 3, 4, 5, 8, 9, 15, 16] {
            let args = [Val::i64(n)];
            check_refines(&run_outcome(&orig_m, dm, &args, 100_000), &run_outcome(&opt_m, dm, &args, 100_000))
                .unwrap_or_else(|e| panic!("mixed n={n}: {e}"));
        }

        // wasm32 SIMD128 and x86-64 AVX2 both verify cleanly.
        let wasm_dot = r#"
ptr32
wasm_simd
func @dot(i32, i32, i32) -> f32 export {
block0(pa: i32, pb: i32, n: i32):
  z = iconst.i32 0
  s0 = fconst.f32 0x0
  jump block1(z, s0)
block1(i: i32, s: f32):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  two = iconst.i32 2
  off = ishl i, two
  xa = iadd pa, off
  xb = iadd pb, off
  x = load.f32 notrap xa
  y = load.f32 notrap xb
  p = fmul x, y
  s2 = fadd s, p
  one = iconst.i32 1
  inext = iadd i, one
  jump block1(inext, s2)
block3:
  return s
}
"#;
        let mut wm = parse_module(wasm_dot).unwrap();
        crate::optimize_module(&mut wm, crate::OptLevel::O3);
        verify_module(&wm).unwrap();
        let wf = wm.body(wm.decls.func_by_name("dot").unwrap()).unwrap();
        assert!(wf.layout_insts().any(|(_, i)| matches!(*wf.inst(i), InstData::VBinary { op: BinaryOp::Fmul, shape: VecShape::F32x4, .. })));
        for (_, i) in wf.layout_insts() {
            assert!(wasm_simd_ok(wf.inst(i)), "{:?} unsupported on wasm32:\n{wf}", wf.inst(i));
        }

        let avx2_dot = r#"
func @dot(i64, i64, i64) -> f32 export target_features "avx2" {
block0(pa: i64, pb: i64, n: i64):
  z = iconst.i64 0
  s0 = fconst.f32 0x0
  jump block1(z, s0)
block1(i: i64, s: f32):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  two = iconst.i64 2
  off = ishl i, two
  xa = iadd pa, off
  xb = iadd pb, off
  x = load.f32 notrap xa
  y = load.f32 notrap xb
  p = fmul x, y
  s2 = fadd s, p
  one = iconst.i64 1
  inext = iadd i, one
  jump block1(inext, s2)
block3:
  return s
}
"#;
        let mut am = parse_module(avx2_dot).unwrap();
        crate::optimize_module_hooked_for_target(
            &mut am,
            crate::OptLevel::O3,
            None,
            "x86_64-unknown-linux-gnu",
            crate::InlinePolicy::Default,
        );
        verify_module(&am).unwrap();
        let af = am.body(am.decls.func_by_name("dot").unwrap()).unwrap();
        assert!(af.layout_insts().any(|(_, i)| matches!(*af.inst(i), InstData::VBinary { op: BinaryOp::Fmul, shape: VecShape::F32x8, .. })), "{af}");
    }

    #[test]
    fn boolean_or_and_reductions_vectorize_and_refine() {
        for (op, cc, rhs, expected_red, init) in [
            ("bor", "eq", 0u8, BinaryOp::Umax, 0u8),
            ("bor", "eq", 0u8, BinaryOp::Umax, 1u8),
            ("band", "ult", 128u8, BinaryOp::Umin, 1u8),
            ("band", "ult", 128u8, BinaryOp::Umin, 0u8),
        ] {
            let src = format!(
                r#"
func @scan_u8(ptr, i64) -> i8 export {{
block0(p: ptr, n: i64):
  z = iconst.i64 0
  init = iconst.i8 {init}
  jump block1(z, init)
block1(i: i64, acc: i8):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  at = iadd p, i
  x = load.i8 notrap at
  k = iconst.i8 {rhs}
  cond = icmp {cc} x, k
  next_acc = {op} acc, cond
  one = iconst.i64 1
  inext = iadd i, one
  jump block1(inext, next_acc)
block3:
  return acc
}}
"#
            );
            let orig = parse_module(&src).unwrap();
            let mut opt = orig.clone();
            crate::optimize_module_hooked_for_target(
                &mut opt,
                crate::OptLevel::O3,
                None,
                "x86_64-unknown-linux-gnu",
                crate::InlinePolicy::Default,
            );
            verify_module(&opt).unwrap();
            let f = opt.body(opt.decls.func_by_name("scan_u8").unwrap()).unwrap();
            assert!(
                f.layout_insts().any(|(_, i)| matches!(*f.inst(i), InstData::VReduce { op: r, shape: VecShape::I8x16, .. } if r == expected_red)),
                "expected {expected_red:?} VReduce for {op} init={init}:\n{f}"
            );

            // Verify AArch64 also vectorizes 8-bit bool reductions.
            let mut arm = orig.clone();
            crate::optimize_module_hooked_for_target(
                &mut arm,
                crate::OptLevel::O3,
                None,
                "aarch64-unknown-linux-gnu",
                crate::InlinePolicy::Default,
            );
            verify_module(&arm).unwrap();
            let af = arm.body(arm.decls.func_by_name("scan_u8").unwrap()).unwrap();
            assert!(
                af.layout_insts().any(|(_, i)| matches!(*af.inst(i), InstData::VReduce { op: r, shape: VecShape::I8x16, .. } if r == expected_red)),
                "expected AArch64 {expected_red:?} VReduce for {op} init={init}:\n{af}"
            );

            // Verify wasm32 with simd128 does not emit unsupported VReduce on i8x16.
            let wasm_src = format!(
                r#"ptr32
func @scan_u8_w(i32, i32) -> i8 export {{
block0(p: i32, n: i32):
  z = iconst.i32 0
  init = iconst.i8 {init}
  jump block1(z, init)
block1(i: i32, acc: i8):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  at = iadd p, i
  x = load.i8 notrap at
  k = iconst.i8 {rhs}
  cond = icmp {cc} x, k
  next_acc = {op} acc, cond
  one = iconst.i32 1
  inext = iadd i, one
  jump block1(inext, next_acc)
block3:
  return acc
}}
"#
            );
            let mut wm = parse_module(&wasm_src).unwrap();
            wm.decls.wasm_features.insert(forge_ir::WasmFeatures::SIMD128);
            let wcx = PassCtx { decls: &wm.decls, level: crate::OptLevel::O3, attrs: None };
            let _ = run(wm.bodies[0].as_mut().unwrap(), &wcx);
            verify_module(&wm).unwrap();
            let wf = wm.bodies[0].as_ref().unwrap();
            for (_, i) in wf.layout_insts() {
                assert!(
                    wasm_simd_ok(wf.inst(i)),
                    "wasm32 emitted unsupported SIMD op {:?}:\n{wf}",
                    wf.inst(i)
                );
            }

            // Check semantics for 0-trip, short, exact-vector, and scalar-tail lengths.
            for n in [0usize, 1, 7, 15, 16, 17, 32, 35, 64, 67] {
                for pattern in [0u8, 1, 2, 3] {
                    let mut buf = vec![1u8; n.max(1)];
                    match pattern {
                        0 => buf.fill(0),
                        1 => buf.fill(200),
                        2 if n > 0 => buf[n - 1] = 200,
                        3 if n > 0 => buf[0] = 0,
                        _ => {}
                    }
                    let mut vm_o = forge_interp::Interpreter::new(&orig);
                    let mut vm_p = forge_interp::Interpreter::new(&opt);
                    let po = vm_o.mem.malloc(buf.len() as u64).unwrap();
                    let pp = vm_p.mem.malloc(buf.len() as u64).unwrap();
                    vm_o.mem.slice_mut(po, buf.len() as u64).unwrap().copy_from_slice(&buf);
                    vm_p.mem.slice_mut(pp, buf.len() as u64).unwrap().copy_from_slice(&buf);
                    let ro = vm_o.call("scan_u8", &[forge_interp::Val::ptr(po), forge_interp::Val::u64(n as u64)]).unwrap();
                    let rp = vm_p.call("scan_u8", &[forge_interp::Val::ptr(pp), forge_interp::Val::u64(n as u64)]).unwrap();
                    assert_eq!(ro, rp, "op={op} init={init} n={n} pattern={pattern}");
                }
            }
        }

        // Non-boolean initial accumulator (2) must NOT be rewritten to umax.
        let non_bool = r#"
func @scan_bad_init(ptr, i64) -> i8 export {
block0(p: ptr, n: i64):
  z = iconst.i64 0
  init = iconst.i8 2
  jump block1(z, init)
block1(i: i64, acc: i8):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  at = iadd p, i
  x = load.i8 notrap at
  zero = iconst.i8 0
  cond = icmp eq x, zero
  next_acc = bor acc, cond
  one = iconst.i64 1
  inext = iadd i, one
  jump block1(inext, next_acc)
block3:
  return acc
}
"#;
        let mut m = parse_module(non_bool).unwrap();
        let f = m.bodies[0].as_mut().unwrap();
        assert!(!loop_vectorize(f), "non-0/1 init must not vectorize as umax:\n{f}");

        // Multi-entry loop with narrowing i32 compare feeding an i8 `|=` reduction.
        let multi_i32 = r#"
func @scan_i32_multi(ptr, i64, i8) -> i8 export {
block0(p: ptr, n: i64, flag: i8):
  z = iconst.i64 0
  init0 = iconst.i8 0
  init1 = iconst.i8 1
  brif flag, block1(z, init1), block1(z, init0)
block1(i: i64, acc: i8):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  two = iconst.i64 2
  off = ishl i, two
  at = iadd p, off
  x = load.i32 notrap at
  k = iconst.i32 42
  cond = icmp eq x, k
  next_acc = bor acc, cond
  one = iconst.i64 1
  inext = iadd i, one
  jump block1(inext, next_acc)
block3:
  return acc
}
"#;
        let orig_mi = parse_module(multi_i32).unwrap();
        for x86_64 in [true, false] {
            let mut opt_mi = orig_mi.clone();
            opt_mi.decls.x86_64 = x86_64;
            let cx_mi = PassCtx { decls: &opt_mi.decls, level: crate::OptLevel::O3, attrs: None };
            assert!(run(opt_mi.bodies[0].as_mut().unwrap(), &cx_mi), "i32 multi-entry bool reduction should vectorize (x86_64={x86_64})");
            verify_module(&opt_mi).unwrap();
            for flag in [0i8, 1i8] {
                for n in [0usize, 1, 3, 4, 5, 16, 19] {
                    for hit in [false, true] {
                        let mut vals = vec![7u32; n.max(1)];
                        if hit && n > 0 {
                            vals[n - 1] = 42;
                        }
                        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
                        let mut vm_o = forge_interp::Interpreter::new(&orig_mi);
                        let mut vm_p = forge_interp::Interpreter::new(&opt_mi);
                        let po = vm_o.mem.malloc(bytes.len() as u64).unwrap();
                        let pp = vm_p.mem.malloc(bytes.len() as u64).unwrap();
                        vm_o.mem.slice_mut(po, bytes.len() as u64).unwrap().copy_from_slice(&bytes);
                        vm_p.mem.slice_mut(pp, bytes.len() as u64).unwrap().copy_from_slice(&bytes);
                        let ro = vm_o
                            .call("scan_i32_multi", &[forge_interp::Val::ptr(po), forge_interp::Val::u64(n as u64), forge_interp::Val::i8(flag)])
                            .unwrap();
                        let rp = vm_p
                            .call("scan_i32_multi", &[forge_interp::Val::ptr(pp), forge_interp::Val::u64(n as u64), forge_interp::Val::i8(flag)])
                            .unwrap();
                        assert_eq!(ro, rp, "x86_64={x86_64} flag={flag} n={n} hit={hit}");
                    }
                }
            }
        }
    }

    #[test]
    fn bool_reduction_i64_icmp_skipped_on_aarch64_but_enabled_on_x86_64() {
        for (ty, shift) in [(Type::I8, 0), (Type::I16, 1), (Type::I32, 2), (Type::I64, 3)] {
            for (op, init) in [("bor", 0), ("band", 1)] {
                let addr_step = if shift == 0 {
                    "  at = iadd p, i".to_string()
                } else {
                    format!("  sh = iconst.i64 {shift}\n  off = ishl i, sh\n  at = iadd p, off")
                };
                let src = format!(
                    r#"
func @scan_{ty}_{op}(ptr, i64) -> i8 export {{
block0(p: ptr, n: i64):
  z = iconst.i64 0
  init = iconst.i8 {init}
  jump block1(z, init)
block1(i: i64, acc: i8):
  go = icmp ult i, n
  brif go, block2, block3
block2:
{addr_step}
  x = load.{ty} notrap at
  k = iconst.{ty} 7
  cond = icmp ult x, k
  next_acc = {op} acc, cond
  one = iconst.i64 1
  inext = iadd i, one
  jump block1(inext, next_acc)
block3:
  return acc
}}
"#
                );
                let mut mx = parse_module(&src).unwrap();
                mx.decls.x86_64 = true;
                let cx_x = PassCtx { decls: &mx.decls, level: crate::OptLevel::O3, attrs: None };
                assert!(run(mx.bodies[0].as_mut().unwrap(), &cx_x), "x86-64 should vectorize {ty} {op} bool reduction");
                verify_module(&mx).unwrap();

                let mut ma = parse_module(&src).unwrap();
                ma.decls.x86_64 = false;
                let cx_a = PassCtx { decls: &ma.decls, level: crate::OptLevel::O3, attrs: None };
                let changed_a = run(ma.bodies[0].as_mut().unwrap(), &cx_a);
                verify_module(&ma).unwrap();
                assert_eq!(changed_a, ty != Type::I64, "AArch64 bool reduction expectation mismatch for {ty} {op}");
            }
        }
    }

    #[test]
    fn u64_usub_sat_vectorized_on_x86_64_and_aarch64() {
        let src = r#"
func @usub_sat_u64(ptr, ptr, ptr, i64) export {
  noalias_args 0 1 2
block0(pa: ptr, pb: ptr, pc: ptr, n: i64):
  z = iconst.i64 0
  jump block1(z)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  sh = iconst.i64 3
  off = ishl i, sh
  aa = iadd pa, off
  ab = iadd pb, off
  ac = iadd pc, off
  x = load.i64 notrap aa
  y = load.i64 notrap ab
  d, of = usub_overflow x, y
  zero = iconst.i64 0
  r = select of, zero, d
  store notrap r, ac
  one = iconst.i64 1
  inext = iadd i, one
  jump block1(inext)
block3:
  return
}
"#;
        // x86-64: 64-bit `umax` is `pcmpgtq` on sign-flipped lanes and a blend.
        let mut mx = parse_module(src).unwrap();
        mx.decls.x86_64 = true;
        let cx_x = PassCtx { decls: &mx.decls, level: crate::OptLevel::O3, attrs: None };
        assert!(run(mx.bodies[0].as_mut().unwrap(), &cx_x), "x86-64 should vectorize u64 saturating_sub");
        verify_module(&mx).unwrap();

        let mut ma = parse_module(src).unwrap();
        ma.decls.x86_64 = false;
        let cx_a = PassCtx { decls: &ma.decls, level: crate::OptLevel::O3, attrs: None };
        assert!(run(ma.bodies[0].as_mut().unwrap(), &cx_a), "AArch64 should vectorize u64 saturating_sub");
        verify_module(&ma).unwrap();
    }

    #[test]
    fn i64_minmax_vectorized_on_x86_64_and_aarch64() {
        for op in ["umax", "umin", "smax", "smin"] {
            let red_src = fold_kernel(Type::I64, op, 0);
            // x86-64: `pcmpgtq` (sign-flipped for the unsigned ops) and a blend,
            // and the reduction folds its halves the same way.
            let mut mx = parse_module(&red_src).unwrap();
            mx.decls.x86_64 = true;
            let cx_x = PassCtx { decls: &mx.decls, level: crate::OptLevel::O3, attrs: None };
            assert!(run(mx.bodies[0].as_mut().unwrap(), &cx_x), "x86-64 should vectorize i64 {op} reduction");
            verify_module(&mx).unwrap();
            let original = parse_module(&red_src).unwrap();
            let driver = original.decls.func_by_name("drive").unwrap();
            let values = fold_values(80);
            for init in [0u64, u64::MAX, 1 << 63, (1 << 63) - 1, 0x1234_5678_9abc_def1] {
                let src = fold_kernel(Type::I64, op, init);
                let (original, mut optimized) = (parse_module(&src).unwrap(), parse_module(&src).unwrap());
                optimized.decls.x86_64 = true;
                let cx = PassCtx { decls: &optimized.decls, level: crate::OptLevel::O3, attrs: None };
                assert!(run(optimized.bodies[0].as_mut().unwrap(), &cx));
                for skip in [0i64, 1, 3] {
                    for n in FOLD_LENS {
                        let args = [Val::i64(skip * 8), Val::i64(n)];
                        let before = run_outcome(&original, driver, &args, 100_000);
                        let want = values[skip as usize..][..n as usize].iter().fold(init, |acc, &x| fold_step(Type::I64, op, acc, x));
                        assert_eq!(before.result.as_ref().unwrap()[0].as_u64(), want, "{op} init={init:#x} {args:?}");
                        check_refines(&before, &run_outcome(&optimized, driver, &args, 100_000))
                            .unwrap_or_else(|e| panic!("{op} init={init:#x} {args:?}: {e}"));
                    }
                }
            }

            let mut ma = parse_module(&red_src).unwrap();
            ma.decls.x86_64 = false;
            let cx_a = PassCtx { decls: &ma.decls, level: crate::OptLevel::O3, attrs: None };
            assert!(run(ma.bodies[0].as_mut().unwrap(), &cx_a), "AArch64 should vectorize i64 {op} reduction");
            verify_module(&ma).unwrap();

            // Elementwise 64-bit min/max store loop.
            let map_src = format!(
                r#"
func @map_{op}(ptr, ptr, ptr, i64) export {{
  noalias_args 0 1 2
block0(pa: ptr, pb: ptr, pc: ptr, n: i64):
  z = iconst.i64 0
  jump block1(z)
block1(i: i64):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  sh = iconst.i64 3
  off = ishl i, sh
  aa = iadd pa, off
  ab = iadd pb, off
  ac = iadd pc, off
  x = load.i64 notrap aa
  y = load.i64 notrap ab
  r = {op} x, y
  store notrap r, ac
  one = iconst.i64 1
  inext = iadd i, one
  jump block1(inext)
block3:
  return
}}
"#
            );
            let mut mxe = parse_module(&map_src).unwrap();
            mxe.decls.x86_64 = true;
            let cx_xe = PassCtx { decls: &mxe.decls, level: crate::OptLevel::O3, attrs: None };
            assert!(run(mxe.bodies[0].as_mut().unwrap(), &cx_xe), "x86-64 should vectorize elementwise i64 {op}");
            verify_module(&mxe).unwrap();

            let mut mae = parse_module(&map_src).unwrap();
            mae.decls.x86_64 = false;
            let cx_ae = PassCtx { decls: &mae.decls, level: crate::OptLevel::O3, attrs: None };
            assert!(run(mae.bodies[0].as_mut().unwrap(), &cx_ae), "AArch64 should vectorize elementwise i64 {op}");
            verify_module(&mae).unwrap();
        }
    }

    // ---- accumulator-first float min/max reductions ----

    fn float_minmax_edge_bits(ty: Type) -> Vec<u128> {
        let mut v: Vec<u128> = match ty {
            Type::F32 => [
                0x0000_0000u32, 0x8000_0000, 0x7f80_0000, 0xff80_0000, 0x0000_0001, 0x8000_0001,
                0x007f_ffff, 0x807f_ffff, 0x0080_0000, 0x3f80_0000, 0xbf80_0000, 0x7f7f_ffff,
                0xff7f_ffff, 0x7fc0_0000, 0xffc0_0000, 0x7fc0_1234, 0x7fc0_dead, 0x7f80_0001,
                0x7fbf_abcd, 0xffbf_1234,
            ].into_iter().map(u128::from).collect(),
            Type::F64 => [
                0x0000_0000_0000_0000u64, 0x8000_0000_0000_0000, 0x7ff0_0000_0000_0000,
                0xfff0_0000_0000_0000, 0x0000_0000_0000_0001, 0x8000_0000_0000_0001,
                0x000f_ffff_ffff_ffff, 0x800f_ffff_ffff_ffff, 0x0010_0000_0000_0000,
                0x3ff0_0000_0000_0000, 0xbff0_0000_0000_0000, 0x7fef_ffff_ffff_ffff,
                0xffef_ffff_ffff_ffff, 0x7ff8_0000_0000_0000, 0xfff8_0000_0000_0000,
                0x7ff8_0000_1234_5678, 0x7ff8_0000_dead_beef, 0x7ff0_0000_0000_0001,
                0x7ff7_abcd_1234_5678, 0xfff7_1234_5678_9abc,
            ].into_iter().map(u128::from).collect(),
            _ => unreachable!(),
        };
        while v.len() < 160 {
            let i = v.len();
            let bits = match ty {
                Type::F32 => ((i as f32) * 0.37 - 30.0).to_bits() as u128,
                Type::F64 => (((i as f64) * 0.37 - 30.0).to_bits()) as u128,
                _ => unreachable!(),
            };
            v.push(bits);
        }
        v
    }

    fn float_minmax_inits(ty: Type) -> Vec<u128> {
        match ty {
            Type::F32 => vec![
                f32::NEG_INFINITY.to_bits() as u128,
                f32::INFINITY.to_bits() as u128,
                0x0000_0000,
                0x8000_0000,
                100.0f32.to_bits() as u128,
                (-100.0f32).to_bits() as u128,
                0x7fc0_1234,
                0xffc0_5678,
                0x7f80_0001,
                0xff80_0002,
            ],
            Type::F64 => vec![
                f64::NEG_INFINITY.to_bits() as u128,
                f64::INFINITY.to_bits() as u128,
                0x0000_0000_0000_0000,
                0x8000_0000_0000_0000,
                100.0f64.to_bits() as u128,
                (-100.0f64).to_bits() as u128,
                0x7ff8_0000_1234_5678,
                0xfff8_0000_dead_beef,
                0x7ff0_0000_0000_0001,
                0xfff0_0000_0000_0002,
            ],
            _ => unreachable!(),
        }
    }

    // A pointer-walk loop acc = op(acc, x) (or op(x, acc) when acc_first is false).
    fn float_minmax_source(ty: Type, op: BinaryOp, acc_first: bool, avx2: bool) -> String {
        let (t, bt, sh, step) = match ty {
            Type::F32 => ("f32", "i32", 2, 4),
            Type::F64 => ("f64", "i64", 3, 8),
            _ => unreachable!(),
        };
        let bits = float_minmax_edge_bits(ty);
        let data = match ty {
            Type::F32 => f32_bytes_data(&bits.iter().map(|&b| f32::from_bits(b as u32)).collect::<Vec<_>>()),
            Type::F64 => f64_bytes_data(&bits.iter().map(|&b| f64::from_bits(b as u64)).collect::<Vec<_>>()),
            _ => unreachable!(),
        };
        let update = match (op, acc_first) {
            (BinaryOp::Fmax, true) => "fmax acc, x",
            (BinaryOp::Fmax, false) => "fmax x, acc",
            (BinaryOp::Fmin, true) => "fmin acc, x",
            (BinaryOp::Fmin, false) => "fmin x, acc",
            _ => unreachable!(),
        };
        let features = if avx2 { " target_features \"avx2\"" } else { "" };
        format!(
            r#"
data @mem local rodata align 32 = "{data}"
func @kernel(i64, i64, {bt}) -> {bt} export{features} {{
block0(pa: i64, n: i64, init_bits: {bt}):
  p0 = nonnull.i64 pa
  init = bitcast.{t} init_bits
  sh = iconst.i64 {sh}
  len = ishl n, sh
  end = iadd p0, len
  jump block1(p0, init)
block1(p: i64, acc: {t}):
  go = icmp ne p, end
  brif go, block2, block3
block2:
  x = load.{t} notrap p
  acc2 = {update}
  step = iconst.i64 {step}
  p2 = iadd p, step
  jump block1(p2, acc2)
block3:
  bits = bitcast.{bt} acc
  return bits
}}
func @drive(i64, i64, {bt}) -> {bt} export {{
block0(skip: i64, n: i64, init_bits: {bt}):
  base = symbol_addr @mem
  p = iadd base, skip
  r = call @kernel(p, n, init_bits)
  return r
}}
"#
        )
    }

    fn float_minmax_fold_source(ty: Type, op: BinaryOp, avx2: bool) -> String {
        let (t, bt, sh) = match ty {
            Type::F32 => ("f32", "i32", 2),
            Type::F64 => ("f64", "i64", 3),
            _ => unreachable!(),
        };
        let bits = float_minmax_edge_bits(ty);
        let data = match ty {
            Type::F32 => f32_bytes_data(&bits.iter().map(|&b| f32::from_bits(b as u32)).collect::<Vec<_>>()),
            Type::F64 => f64_bytes_data(&bits.iter().map(|&b| f64::from_bits(b as u64)).collect::<Vec<_>>()),
            _ => unreachable!(),
        };
        let update = if op == BinaryOp::Fmax { "fmax acc, x" } else { "fmin acc, x" };
        let features = if avx2 { " target_features \"avx2\"" } else { "" };
        format!(
            r#"
data @mem local rodata align 32 = "{data}"
func @kernel(i64, i64, {bt}) -> {bt} export{features} {{
block0(pa: i64, n: i64, init_bits: {bt}):
  p0 = nonnull.i64 pa
  init = bitcast.{t} init_bits
  zero = iconst.i64 0
  empty = icmp eq n, zero
  brif empty, block3(init), block1
block1:
  jump block2(zero, init)
block2(i: i64, acc: {t}):
  sh = iconst.i64 {sh}
  off = ishl i, sh
  at = iadd p0, off
  x = load.{t} notrap at
  next = {update}
  one = iconst.i64 1
  i2 = iadd i, one
  done = icmp eq n, i2
  brif done, block3(next), block2(i2, next)
block3(r: {t}):
  bits = bitcast.{bt} r
  return bits
}}
func @drive(i64, i64, {bt}) -> {bt} export {{
block0(skip: i64, n: i64, init_bits: {bt}):
  base = symbol_addr @mem
  p = iadd base, skip
  r = call @kernel(p, n, init_bits)
  return r
}}
"#
        )
    }

    fn optimize_with_target(source: &str, target: &str) -> (Module, Module) {
        let original = parse_module(source).unwrap_or_else(|e| panic!("{e}\n{source}"));
        verify_module(&original).unwrap();
        let mut optimized = original.clone();
        crate::optimize_module_hooked_for_target(
            &mut optimized,
            crate::OptLevel::O3,
            None,
            target,
            crate::InlinePolicy::Default,
        );
        verify_module(&optimized).unwrap();
        (original, optimized)
    }

    fn assert_float_minmax_vector(m: &Module, ty: Type, op: BinaryOp, shape: VecShape) {
        let f = m.body(m.decls.func_by_name("kernel").unwrap()).unwrap();
        let mut vbinary = false;
        let mut vreduce = false;
        let mut extracts = 0usize;
        for (_, i) in f.layout_insts() {
            match *f.inst(i) {
                InstData::VBinary { op: o, shape: s, .. } if o == op && s == shape => vbinary = true,
                InstData::VReduce { op: o, shape: s, .. } if o == op && s == shape => vreduce = true,
                InstData::ExtractLane { .. } => extracts += 1,
                _ => {}
            }
        }
        assert!(vbinary, "missing {op:?}.{shape:?} vector update:\n{f}");
        assert!(vreduce, "missing {op:?}.{shape:?} horizontal reduction:\n{f}");
        assert_eq!(extracts, 0, "float min/max reduction must pack lanes, not extract them one by one:\n{f}");
        let _ = ty;
    }

    fn float_minmax_expected(ty: Type, op: BinaryOp, init: u128, bits: &[u128], acc_first: bool) -> u128 {
        bits.iter().fold(init, |acc, &x| {
            if acc_first {
                float_minmax_bits(ty, acc, x, op == BinaryOp::Fmax)
            } else {
                float_minmax_bits(ty, x, acc, op == BinaryOp::Fmax)
            }
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn check_float_minmax(
        original: &Module,
        optimized: &Module,
        ty: Type,
        op: BinaryOp,
        bits: &[u128],
        init: u128,
        skips: &[usize],
        lens: &[i64],
        acc_first: bool,
    ) {
        let driver = original.decls.func_by_name("drive").unwrap();
        let elem = ty.bytes() as i64;
        let mask = if ty == Type::F32 { u32::MAX as u64 } else { u64::MAX };
        for &skip in skips {
            for &n in lens {
                let init_arg = match ty {
                    Type::F32 => Val::i32(init as u32 as i32),
                    Type::F64 => Val::i64(init as u64 as i64),
                    _ => unreachable!(),
                };
                let args = [Val::i64((skip as i64) * elem), Val::i64(n), init_arg];
                let before = run_outcome(original, driver, &args, 100_000);
                let after = run_outcome(optimized, driver, &args, 100_000);
                assert!(before.result.is_ok(), "{ty:?} {op:?} init={init:#x} skip={skip} n={n}: original {:?}", before.result);
                assert!(after.result.is_ok(), "{ty:?} {op:?} init={init:#x} skip={skip} n={n}: optimized {:?}", after.result);
                let got_before = before.result.as_ref().unwrap()[0].as_u64();
                let got_after = after.result.as_ref().unwrap()[0].as_u64();
                let expected = float_minmax_expected(ty, op, init, &bits[skip..skip + n as usize], acc_first) as u64;
                assert_eq!(got_before & mask, expected & mask, "reference {ty:?} {op:?} init={init:#x} skip={skip} n={n}");
                assert_eq!(got_after & mask, expected & mask, "optimized {ty:?} {op:?} init={init:#x} skip={skip} n={n}");
                check_refines(&before, &after).unwrap_or_else(|e| panic!("{ty:?} {op:?} init={init:#x} skip={skip} n={n}: {e}"));
            }
        }
    }

    #[test]
    fn float_minmax_reductions_vectorize_and_refine() {
        let lens = [0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 35, 36, 63, 64, 65, 127, 128, 129];
        for ty in [Type::F32, Type::F64] {
            let bits = float_minmax_edge_bits(ty);
            for op in [BinaryOp::Fmax, BinaryOp::Fmin] {
                for (target, avx2, shape) in [
                    ("x86_64-unknown-linux-gnu", false, if ty == Type::F32 { VecShape::F32x4 } else { VecShape::F64x2 }),
                    ("x86_64-unknown-linux-gnu", true, if ty == Type::F32 { VecShape::F32x8 } else { VecShape::F64x4 }),
                    ("aarch64-unknown-linux-gnu", false, if ty == Type::F32 { VecShape::F32x4 } else { VecShape::F64x2 }),
                ] {
                    let source = float_minmax_source(ty, op, true, avx2);
                    let (original, optimized) = optimize_with_target(&source, target);
                    assert_float_minmax_vector(&optimized, ty, op, shape);
                    for &init in &float_minmax_inits(ty) {
                        check_float_minmax(&original, &optimized, ty, op, &bits, init, &[0, 1, 3], &lens, true);
                    }
                }
            }
        }
    }

    #[test]
    fn float_minmax_bottom_tested_fold_vectorizes_and_refines() {
        let lens = [0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 47, 63, 64, 65];
        for ty in [Type::F32, Type::F64] {
            let bits = float_minmax_edge_bits(ty);
            for op in [BinaryOp::Fmax, BinaryOp::Fmin] {
                for (avx2, shape) in [
                    (false, if ty == Type::F32 { VecShape::F32x4 } else { VecShape::F64x2 }),
                    (true, if ty == Type::F32 { VecShape::F32x8 } else { VecShape::F64x4 }),
                ] {
                    let source = float_minmax_fold_source(ty, op, avx2);
                    let (original, optimized) = optimize_with_target(&source, "x86_64-unknown-linux-gnu");
                    assert_float_minmax_vector(&optimized, ty, op, shape);
                    for &init in &float_minmax_inits(ty) {
                        check_float_minmax(&original, &optimized, ty, op, &bits, init, &[0, 1], &lens, true);
                    }
                }
                let source = float_minmax_fold_source(ty, op, false);
                let (original, optimized) = optimize_with_target(&source, "aarch64-unknown-linux-gnu");
                let shape = if ty == Type::F32 { VecShape::F32x4 } else { VecShape::F64x2 };
                assert_float_minmax_vector(&optimized, ty, op, shape);
                for &init in &float_minmax_inits(ty) {
                    check_float_minmax(&original, &optimized, ty, op, &bits, init, &[0, 1], &lens, true);
                }
            }
        }
    }

    #[test]
    fn float_minmax_rhs_order_stays_scalar_and_refines() {
        for ty in [Type::F32, Type::F64] {
            let bits = float_minmax_edge_bits(ty);
            for op in [BinaryOp::Fmax, BinaryOp::Fmin] {
                let source = float_minmax_source(ty, op, false, false);
                let (_, optimized, changed) = vectorize_kernel(&source);
                assert!(!changed, "RHS-order float min/max must stay scalar:\n{optimized:#?}");
                let f = optimized.body(optimized.decls.func_by_name("kernel").unwrap()).unwrap();
                assert!(!f.layout_insts().any(|(_, i)| matches!(*f.inst(i), InstData::VBinary { op: o, .. } | InstData::VReduce { op: o, .. } if o == op)));
                let (original_o3, optimized_o3) = optimize_with_target(&source, "x86_64-unknown-linux-gnu");
                let f3 = optimized_o3.body(optimized_o3.decls.func_by_name("kernel").unwrap()).unwrap();
                assert!(!f3.layout_insts().any(|(_, i)| matches!(*f3.inst(i), InstData::VBinary { op: o, .. } | InstData::VReduce { op: o, .. } if o == op)));
                for &init in &float_minmax_inits(ty) {
                    check_float_minmax(&original_o3, &optimized_o3, ty, op, &bits, init, &[0, 1], &[0, 1, 2, 3, 4, 7, 8, 9, 16, 17, 33], false);
                }
            }
        }
    }

    #[test]
    fn float_minmax_wasm_stays_scalar() {
        let source = r#"
ptr32
wasm_simd
data @mem local rodata align 16 zero 256
func @kernel(i32, i32) -> f32 export {
block0(pa: i32, n: i32):
  zero = iconst.i32 0
  init = fconst.f32 0xff800000
  jump block1(pa, zero, init)
block1(p: i32, i: i32, acc: f32):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  x = load.f32 notrap p
  acc2 = fmax acc, x
  four = iconst.i32 4
  p2 = iadd p, four
  one = iconst.i32 1
  i2 = iadd i, one
  jump block1(p2, i2, acc2)
block3:
  return acc
}
"#;
        let (_, optimized, changed) = vectorize_kernel(source);
        assert!(!changed, "float min/max reductions must stay scalar on wasm32 for now:\n{optimized:#?}");
    }

    #[test]
    fn float_minmax_mixed_width_store_and_reduction_refines() {
        let a_bits = float_minmax_edge_bits(Type::F32);
        let b_bits = float_minmax_edge_bits(Type::F64);
        let a32 = f32_bytes_data(&a_bits.iter().map(|&b| f32::from_bits(b as u32)).collect::<Vec<_>>());
        let b64 = f64_bytes_data(&b_bits.iter().map(|&b| f64::from_bits(b as u64)).collect::<Vec<_>>());
        let source = format!(
            r#"
data @a32 local rodata align 32 = "{a32}"
data @b64 local rodata align 32 = "{b64}"
data @dst64 local data align 32 zero 1280
func @kernel(i64, i64, i64, i64, i32) -> i32 export {{
  noalias_args 0 1 2
block0(pa: i64, pb: i64, pd: i64, n: i64, init_bits: i32):
  init = bitcast.f32 init_bits
  zero = iconst.i64 0
  jump block1(zero, init)
block1(i: i64, acc: f32):
  go = icmp ult i, n
  brif go, block2, block3
block2:
  two = iconst.i64 2
  three = iconst.i64 3
  o32 = ishl i, two
  o64 = ishl i, three
  xa = iadd pa, o32
  xb = iadd pb, o64
  xd = iadd pd, o64
  x = load.f32 notrap xa
  y = load.f64 notrap xb
  w = fadd y, y
  store notrap w, xd
  acc2 = fmax acc, x
  one = iconst.i64 1
  inext = iadd i, one
  jump block1(inext, acc2)
block3:
  bits = bitcast.i32 acc
  return bits
}}
func @drive(i64, i64, i32) -> i32 export {{
block0(skip: i64, n: i64, init_bits: i32):
  base = symbol_addr @a32
  pa = iadd base, skip
  pb = symbol_addr @b64
  pd = symbol_addr @dst64
  r = call @kernel(pa, pb, pd, n, init_bits)
  return r
}}
"#
        );
        let (original, optimized) = optimize_with_target(&source, "x86_64-unknown-linux-gnu");
        assert_float_minmax_vector(&optimized, Type::F32, BinaryOp::Fmax, VecShape::F32x4);
        let lens = [0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33];
        for &init in &float_minmax_inits(Type::F32) {
            check_float_minmax(&original, &optimized, Type::F32, BinaryOp::Fmax, &a_bits, init, &[0, 1, 3], &lens, true);
        }
    }

    #[test]
    fn float_minmax_two_reductions_in_one_loop_refine() {
        let bits = float_minmax_edge_bits(Type::F32);
        let data = f32_bytes_data(&bits.iter().map(|&b| f32::from_bits(b as u32)).collect::<Vec<_>>());
        let source = format!(
            r#"
data @mem local rodata align 32 = "{data}"
func @kernel(i64, i64, i32, i32) -> i64 export {{
block0(pa: i64, n: i64, init_max: i32, init_min: i32):
  p0 = nonnull.i64 pa
  imax = bitcast.f32 init_max
  imin = bitcast.f32 init_min
  sh = iconst.i64 2
  len = ishl n, sh
  end = iadd p0, len
  jump block1(p0, imax, imin)
block1(p: i64, amax: f32, amin: f32):
  go = icmp ne p, end
  brif go, block2, block3
block2:
  x = load.f32 notrap p
  mx = fmax amax, x
  mn = fmin amin, x
  four = iconst.i64 4
  p2 = iadd p, four
  jump block1(p2, mx, mn)
block3:
  bm = bitcast.i32 amax
  bn = bitcast.i32 amin
  wm = uext.i64 bm
  wn = uext.i64 bn
  both = bxor wm, wn
  return both
}}
func @drive(i64, i64, i32, i32) -> i64 export {{
block0(skip: i64, n: i64, init_max: i32, init_min: i32):
  base = symbol_addr @mem
  p = iadd base, skip
  r = call @kernel(p, n, init_max, init_min)
  return r
}}
"#
        );
        for (target, shape) in [
            ("x86_64-unknown-linux-gnu", VecShape::F32x4),
            ("x86_64-unknown-linux-gnu", VecShape::F32x8),
            ("aarch64-unknown-linux-gnu", VecShape::F32x4),
        ] {
            let src = if shape == VecShape::F32x8 { source.replacen(" export {", " export target_features \"avx2\" {", 1) } else { source.clone() };
            let (original, optimized) = optimize_with_target(&src, target);
            assert_float_minmax_vector(&optimized, Type::F32, BinaryOp::Fmax, shape);
            assert_float_minmax_vector(&optimized, Type::F32, BinaryOp::Fmin, shape);
            let driver = original.decls.func_by_name("drive").unwrap();
            for &init_max in &float_minmax_inits(Type::F32)[..4] {
                for &init_min in &float_minmax_inits(Type::F32)[..4] {
                    for &n in &[0i64, 1, 2, 3, 4, 7, 8, 9, 16, 17, 32, 33, 64, 65] {
                        let args = [Val::i64(0), Val::i64(n), Val::i32(init_max as u32 as i32), Val::i32(init_min as u32 as i32)];
                        let before = run_outcome(&original, driver, &args, 100_000);
                        assert!(before.result.is_ok());
                        let exp = (float_minmax_expected(Type::F32, BinaryOp::Fmax, init_max, &bits[..n as usize], true) ^ float_minmax_expected(Type::F32, BinaryOp::Fmin, init_min, &bits[..n as usize], true)) as u64;
                        let want = exp & 0xffff_ffff;
                        assert_eq!(before.result.as_ref().unwrap()[0].as_u64() & 0xffff_ffff, want);
                        check_refines(&before, &run_outcome(&optimized, driver, &args, 100_000)).unwrap_or_else(|e| panic!("n={n}: {e}"));
                    }
                }
            }
        }
    }

    #[test]
    fn vectorize_avx2_simple_transform_unrolls_4x() {
        let src = r#"func @clamp_f32(i64, i64) export target_features "avx2" {
block0(p: i64, n: i64):
  zero = iconst.i64 0
  lo = fconst.f32 0xbf800000
  hi = fconst.f32 0x3f800000
  jump block1(zero)
block1(i: i64):
  cond = icmp ult i, n
  brif cond, block2, block3
block2:
  sh = iconst.i64 2
  off = ishl i, sh
  addr = iadd p, off
  x = load.f32 notrap addr
  a = fmax x, lo
  b = fmin a, hi
  store notrap b, addr
  one = iconst.i64 1
  inext = iadd i, one
  jump block1(inext)
block3:
  return
}
"#;
        let mut m = parse_module(src).unwrap();
        m.decls.x86_64 = true;
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        assert!(run(m.bodies[0].as_mut().unwrap(), &cx));
        verify_module(&m).unwrap();
        let f = m.bodies[0].as_ref().unwrap();
        let max_vstores = f.layout.iter().map(|&b| {
            f.block_insts(b).iter().filter(|&&i| {
                matches!(*f.inst(i), InstData::Store { value, .. } if f.value_type(value) == Type::V256)
            }).count()
        }).max().unwrap_or(0);
        assert_eq!(max_vstores, 4, "simple 1-store AVX2 transform should unroll 4x:\n{f}");
    }

    #[test]
    fn vectorize_avx2_u8_sum_and_widening_sum_unroll_4x_with_epilogue() {
        let mut data = String::new();
        for i in 0..260u32 {
            let b = ((i * 73 + 19) & 0xff) as u8;
            data.push_str(&format!("\\{b:02x}"));
        }
        let sum_u8_src = format!(
            r#"
data @buf local rodata align 32 = "{data}"
func @sum_u8(i64, i64) -> i8 export target_features "avx2" {{
block0(p: i64, n: i64):
  z = iconst.i64 0
  a0 = iconst.i8 0
  jump block1(z, a0)
block1(i: i64, acc: i8):
  cond = icmp ult i, n
  brif cond, block2, block3
block2:
  addr = iadd p, i
  x = load.i8 notrap addr
  acc2 = iadd acc, x
  k1 = iconst.i64 1
  i2 = iadd i, k1
  jump block1(i2, acc2)
block3:
  return acc
}}
func @drive(i64) -> i64 export {{
block0(n: i64):
  p = symbol_addr @buf
  r = call @sum_u8(p, n)
  w = uext.i64 r
  return w
}}
"#
        );
        let widen_u8_src = format!(
            r#"
data @buf local rodata align 32 = "{data}"
func @sum_u8_widen(i64, i64) -> i32 export target_features "avx2" {{
block0(p: i64, n: i64):
  z = iconst.i64 0
  a0 = iconst.i32 0
  jump block1(z, a0)
block1(i: i64, acc: i32):
  cond = icmp ult i, n
  brif cond, block2, block3
block2:
  addr = iadd p, i
  x = load.i8 notrap addr
  xw = uext.i32 x
  acc2 = iadd acc, xw
  k1 = iconst.i64 1
  i2 = iadd i, k1
  jump block1(i2, acc2)
block3:
  return acc
}}
func @drive(i64) -> i64 export {{
block0(n: i64):
  p = symbol_addr @buf
  r = call @sum_u8_widen(p, n)
  w = uext.i64 r
  return w
}}
"#
        );
        for (name, src) in [("sum_u8", sum_u8_src), ("sum_u8_widen", widen_u8_src)] {
            let orig = parse_module(&src).unwrap();
            verify_module(&orig).unwrap();
            let mut opt = orig.clone();
            opt.decls.x86_64 = true;
            let cx = PassCtx { decls: &opt.decls, level: crate::OptLevel::O3, attrs: None };
            assert!(run(opt.bodies[0].as_mut().unwrap(), &cx), "{name} should vectorize");
            verify_module(&opt).unwrap();
            let f = opt.bodies[0].as_ref().unwrap();
            let vload_counts: Vec<usize> = f
                .layout
                .iter()
                .map(|&b| {
                    f.block_insts(b)
                        .iter()
                        .filter(|&&i| matches!(*f.inst(i), InstData::Load { ty: Type::V256, .. }))
                        .count()
                })
                .filter(|&c| c > 0)
                .collect();
            assert!(
                vload_counts.contains(&4) && vload_counts.contains(&1),
                "{name}: expected 4-vec main loop + 1-vec epilogue loop, got {vload_counts:?}:\n{f}"
            );
            let drv = orig.decls.func_by_name("drive").unwrap();
            for &n in &[0i64, 1, 15, 16, 31, 32, 33, 63, 64, 95, 96, 127, 128, 129, 255, 256, 260] {
                let a = run_outcome(&orig, drv, &[Val::i64(n)], 100_000);
                let b = run_outcome(&opt, drv, &[Val::i64(n)], 100_000);
                check_refines(&a, &b).unwrap_or_else(|e| panic!("{name}(n={n}): {e}"));
            }
        }
    }

    #[test]
    fn countdown_windows_k_vectorizes_and_refines() {
        let mut data = String::new();
        for i in 0..160u32 {
            let b = ((i * 73 + 19) & 0xff) as u8;
            data.push_str(&format!("\\{b:02x}"));
        }
        // Exact rustc `a.windows(3)` IR shape: nonnull-wrapped pointer IV + countdown length IV.
        let win3_src = format!(
            r#"
data @buf local rodata align 32 = "{data}"
func @windows_3(i64, i64, i64) -> i64 export target_features "avx2" {{
block0(v0: i64, v1: i64, seed: i64):
  v2 = nonnull.i64 v0
  jump block1(seed, v2, v1)
block1(acc: i64, ptr: i64, rem: i64):
  three = iconst.i64 3
  done = icmp ugt three, rem
  brif done, block3, block2
block2:
  p_nn = nonnull.i64 ptr
  one = iconst.i64 1
  m1 = iconst.i64 -1
  rem2 = iadd m1, rem
  ptr_inc = iadd p_nn, one
  ptr2 = nonnull.i64 ptr_inc
  a0 = load.i8 notrap ptr
  a1 = load.i8 notrap ptr+1
  t0 = bxor a0, a1
  a2 = load.i8 notrap ptr+2
  t1 = bxor t0, a2
  w = uext.i64 t1
  acc2 = iadd acc, w
  jump block1(acc2, ptr2, rem2)
block3:
  return acc
}}
func @drive(i64, i64) -> i64 export {{
block0(n: i64, seed: i64):
  base = symbol_addr @buf
  r = call @windows_3(base, n, seed)
  return r
}}
"#
        );
        let orig = parse_module(&win3_src).unwrap();
        verify_module(&orig).unwrap();
        let mut opt = orig.clone();
        opt.decls.x86_64 = true;
        let cx = PassCtx { decls: &opt.decls, level: crate::OptLevel::O3, attrs: None };
        assert!(run(opt.bodies[0].as_mut().unwrap(), &cx), "windows_3 should vectorize");
        verify_module(&opt).unwrap();
        let f = opt.bodies[0].as_ref().unwrap();
        assert!(
            f.layout_insts().any(|(_, i)| matches!(*f.inst(i), InstData::Load { ty: Type::V256, .. })),
            "windows_3 should emit v256 loads:\n{f}"
        );
        let drv = orig.decls.func_by_name("drive").unwrap();
        for seed in [0i64, -100, i64::MAX - 50] {
            for n in 0..=140i64 {
                let a = run_outcome(&orig, drv, &[Val::i64(n), Val::i64(seed)], 100_000);
                let b = run_outcome(&opt, drv, &[Val::i64(n), Val::i64(seed)], 100_000);
                assert!(a.result.is_ok(), "n={n}: {:?}", a.result);
                check_refines(&a, &b).unwrap_or_else(|e| panic!("windows_3(n={n}, seed={seed}): {e}"));
            }
        }
        // Runtime window size `k`: tests len < k, len == k, len == k + 31, k + 32, remainders.
        let wink_src = win3_src
            .replace("func @windows_3(i64, i64, i64)", "func @windows_k(i64, i64, i64, i64)")
            .replace("block0(v0: i64, v1: i64, seed: i64):", "block0(v0: i64, v1: i64, k: i64, seed: i64):")
            .replace("  three = iconst.i64 3\n  done = icmp ugt three, rem", "  done = icmp ugt k, rem")
            .replace("func @drive(i64, i64)", "func @drive(i64, i64, i64)")
            .replace("block0(n: i64, seed: i64):", "block0(n: i64, k: i64, seed: i64):")
            .replace("call @windows_3(base, n, seed)", "call @windows_k(base, n, k, seed)");
        let orig_k = parse_module(&wink_src).unwrap();
        let mut opt_k = orig_k.clone();
        opt_k.decls.x86_64 = true;
        let cx_k = PassCtx { decls: &opt_k.decls, level: crate::OptLevel::O3, attrs: None };
        assert!(run(opt_k.bodies[0].as_mut().unwrap(), &cx_k), "windows_k should vectorize");
        verify_module(&opt_k).unwrap();
        let drv_k = orig_k.decls.func_by_name("drive").unwrap();
        for k in [3i64, 4, 7, 17] {
            for &n in &[0i64, 1, 2, 3, 4, 6, 7, 8, 16, 17, 18, 33, 34, 35, 38, 39, 48, 49, 65, 66, 67, 100, 140] {
                let a = run_outcome(&orig_k, drv_k, &[Val::i64(n), Val::i64(k), Val::i64(-7)], 100_000);
                let b = run_outcome(&opt_k, drv_k, &[Val::i64(n), Val::i64(k), Val::i64(-7)], 100_000);
                check_refines(&a, &b).unwrap_or_else(|e| panic!("windows_k(n={n}, k={k}): {e}"));
            }
        }
    }

    #[test]
    fn countdown_all_ccs_steps_and_bottom_tested_refine() {
        let mut data = String::new();
        for i in 0..200u32 {
            let b = ((i * 131 + 7) & 0xff) as u8;
            data.push_str(&format!("\\{b:02x}"));
        }
        // Top-tested countdown across all 5 CCs and power-of-two negative steps -1, -2, -4.
        for cc in ["uge", "ugt", "sge", "sgt", "ne"] {
            for step in [-1i64, -2, -4] {
                let src = format!(
                    r#"
data @buf local rodata align 32 = "{data}"
func @kernel(i64, i64, i64) -> i64 export target_features "avx2" {{
block0(p0: i64, n0: i64, bnd: i64):
  acc0 = iconst.i64 13
  jump block1(acc0, p0, n0)
block1(acc: i64, p: i64, rem: i64):
  go = icmp {cc} rem, bnd
  brif go, block2, block3
block2:
  x = load.i8 notrap p
  w = uext.i64 x
  acc2 = iadd acc, w
  one = iconst.i64 1
  p2 = iadd p, one
  st = iconst.i64 {step}
  rem2 = iadd rem, st
  jump block1(acc2, p2, rem2)
block3:
  return acc
}}
func @drive(i64, i64) -> i64 export {{
block0(n0: i64, bnd: i64):
  base = symbol_addr @buf
  r = call @kernel(base, n0, bnd)
  return r
}}
"#
                );
                let orig = parse_module(&src).unwrap();
                let mut opt = orig.clone();
                opt.decls.x86_64 = true;
                let cx = PassCtx { decls: &opt.decls, level: crate::OptLevel::O3, attrs: None };
                assert!(run(opt.bodies[0].as_mut().unwrap(), &cx), "top cc={cc} step={step} should vectorize");
                verify_module(&opt).unwrap();
                let drv = orig.decls.func_by_name("drive").unwrap();
                let cases: Vec<(i64, i64)> = match cc {
                    "ne" => (0..=45i64).map(|t| (t * (-step) + 5, 5)).collect(),
                    "sge" | "sgt" => (-10..=150i64).step_by(3).map(|n0| (n0, -4)).chain([(-5, -4), (-4, -4), (-3, -4), (0, 0)]).collect(),
                    _ => (0..=150i64).map(|n0| (n0, 4)).chain([(0, 0), (1, 0), (3, 4), (4, 4), (5, 4)]).collect(),
                };
                for (n0, bnd) in cases {
                    // For unsigned countdowns with `bnd < |step|` (`uge`) or `bnd < |step| - 1` (`ugt`),
                    // the scalar loop wraps past 0; verify refinement without requiring non-trap.
                    let a = run_outcome(&orig, drv, &[Val::i64(n0), Val::i64(bnd)], 100_000);
                    let b = run_outcome(&opt, drv, &[Val::i64(n0), Val::i64(bnd)], 100_000);
                    let wraps = (cc == "uge" && bnd < -step) || (cc == "ugt" && bnd < -step - 1);
                    if !wraps {
                        assert!(a.result.is_ok(), "top cc={cc} step={step} n0={n0} bnd={bnd}: {:?}", a.result);
                    }
                    check_refines(&a, &b).unwrap_or_else(|e| panic!("top cc={cc} step={step} n0={n0} bnd={bnd}: {e}"));
                }
            }
        }
        // Bottom-tested countdown loop (`rem' cc bnd`) across uge/ugt/sge/sgt/ne.
        for cc in ["uge", "ugt", "sge", "sgt", "ne"] {
            for step in [-1i64, -2] {
                let src = format!(
                    r#"
data @buf local rodata align 32 = "{data}"
func @kernel(i64, i64, i64) -> i64 export target_features "avx2" {{
block0(p0: i64, n0: i64, bnd: i64):
  acc0 = iconst.i64 7
  jump block1(acc0, p0, n0)
block1(acc: i64, p: i64, rem: i64):
  x = load.i8 notrap p
  w = uext.i64 x
  acc2 = iadd acc, w
  one = iconst.i64 1
  p2 = iadd p, one
  st = iconst.i64 {step}
  rem2 = iadd rem, st
  go = icmp {cc} rem2, bnd
  brif go, block1(acc2, p2, rem2), block2(acc2)
block2(res: i64):
  return res
}}
func @drive(i64, i64) -> i64 export {{
block0(n0: i64, bnd: i64):
  base = symbol_addr @buf
  r = call @kernel(base, n0, bnd)
  return r
}}
"#
                );
                let orig = parse_module(&src).unwrap();
                let mut opt = orig.clone();
                opt.decls.x86_64 = true;
                let cx = PassCtx { decls: &opt.decls, level: crate::OptLevel::O3, attrs: None };
                assert!(run(opt.bodies[0].as_mut().unwrap(), &cx), "bottom cc={cc} step={step} should vectorize");
                verify_module(&opt).unwrap();
                let drv = orig.decls.func_by_name("drive").unwrap();
                let cases: Vec<(i64, i64)> = match cc {
                    "ne" => (1..=45i64).map(|t| (t * (-step) + 5, 5)).collect(),
                    "sge" | "sgt" => (-6..=100i64).step_by(3).map(|n0| (n0, -3)).chain([(-3, -3), (-2, -3)]).collect(),
                    _ => (2..=120i64).map(|n0| (n0, 3)).collect(),
                };
                for (n0, bnd) in cases {
                    let a = run_outcome(&orig, drv, &[Val::i64(n0), Val::i64(bnd)], 100_000);
                    let b = run_outcome(&opt, drv, &[Val::i64(n0), Val::i64(bnd)], 100_000);
                    assert!(a.result.is_ok(), "bottom cc={cc} step={step} n0={n0} bnd={bnd}: {:?}", a.result);
                    check_refines(&a, &b).unwrap_or_else(|e| panic!("bottom cc={cc} step={step} n0={n0} bnd={bnd}: {e}"));
                }
            }
        }
    }

    #[test]
    fn countdown_wrap_and_ne_nondividing_execute_cleanly_and_refine() {
        let mut data = String::new();
        for i in 0..256u32 {
            let b = ((i * 197 + 13) & 0xff) as u8;
            data.push_str(&format!("\\{b:02x}"));
        }
        // 1. 8-bit `Ne` countdown with `step = -2` that wraps past 0 (`p0 <u bnd`, e.g. 10 -> 0 -> 254 -> ... -> 12)
        //    and also reads the countdown IV `rem` as data in the loop body (zero UB, exits cleanly with `Ok`).
        let ne_wrap_src = format!(
            r#"
data @buf local rodata align 32 = "{data}"
func @kernel(i64, i8, i8) -> i64 export target_features "avx2" {{
block0(p0: i64, n0: i8, bnd: i8):
  acc0 = iconst.i64 19
  jump block1(acc0, p0, n0)
block1(acc: i64, p: i64, rem: i8):
  go = icmp ne rem, bnd
  brif go, block2, block3
block2:
  x = load.i8 notrap p
  xw = bxor x, rem
  w = uext.i64 xw
  acc2 = iadd acc, w
  one = iconst.i64 1
  p2 = iadd p, one
  st = iconst.i8 -2
  rem2 = iadd rem, st
  jump block1(acc2, p2, rem2)
block3:
  return acc
}}
func @drive(i8, i8) -> i64 export {{
block0(n0: i8, bnd: i8):
  base = symbol_addr @buf
  r = call @kernel(base, n0, bnd)
  return r
}}
"#
        );
        let orig_nw = parse_module(&ne_wrap_src).unwrap();
        let mut opt_nw = orig_nw.clone();
        opt_nw.decls.x86_64 = true;
        let cx_nw = PassCtx { decls: &opt_nw.decls, level: crate::OptLevel::O3, attrs: None };
        assert!(run(opt_nw.bodies[0].as_mut().unwrap(), &cx_nw), "i8 ne wrap countdown should vectorize");
        verify_module(&opt_nw).unwrap();
        let drv_nw = orig_nw.decls.func_by_name("drive").unwrap();
        for (n0, bnd) in [(10u8, 12u8), (0, 2), (2, 4), (64, 66), (5, 7), (100, 100), (100, 20)] {
            let a = run_outcome(&orig_nw, drv_nw, &[Val::i8(n0 as i8), Val::i8(bnd as i8)], 50_000);
            let b = run_outcome(&opt_nw, drv_nw, &[Val::i8(n0 as i8), Val::i8(bnd as i8)], 50_000);
            assert!(a.result.is_ok(), "ne wrap n0={n0} bnd={bnd}: {:?}", a.result);
            check_refines(&a, &b).unwrap_or_else(|e| panic!("ne wrap n0={n0} bnd={bnd}: {e}"));
        }

        // 2. Cleanly terminating wraparound + `Ne` non-dividing step (`|step| ∤ (p0 - bnd)`),
        //    bounded by a versioned `SideGuard::Range` exit (`i <u limit`) so every case runs
        //    without UB and without hitting the interpreter step limit, while reading `rem` as data.
        for (cc, step, cases) in [
            (
                "ne",
                -2i8,
                vec![
                    // `|step| = 2` does NOT divide `p0 - bnd` (`101 - 0 = 101`, `100 - 1 = 99`, `1 - 0 = 1`):
                    // vector runs `K >= 32` iters when `limit >= K`, then scalar wraps past 0 until `i == limit`.
                    (101u8, 0u8, 80i64),
                    (101, 0, 40),
                    (101, 0, 20),
                    (100, 1, 90),
                    (1, 0, 70),
                    (7, 2, 120),
                ],
            ),
            (
                "ne",
                -4i8,
                vec![(131u8, 0u8, 80i64), (130, 0, 80), (129, 0, 80), (5, 2, 100)],
            ),
            (
                "uge",
                -4i8,
                vec![
                    // `bnd = 3 < |step| = 4`: hits `rem = 3 >=u 3`, wraps `3 -> 255 -> 251 -> ...` cleanly to `i == limit`.
                    (131u8, 3u8, 80i64),
                    (131, 3, 40),
                    (3, 3, 50),
                    (5, 0, 60),
                ],
            ),
            (
                "uge",
                -1i8,
                vec![
                    // `d = 255 - 0 = 255`, `d + 1` wraps to `0` (`K = 0` safe scalar fallback) -> runs to `i == limit`.
                    (255u8, 0u8, 80i64),
                    (100, 0, 120),
                ],
            ),
            (
                "ugt",
                -2i8,
                vec![
                    // `bnd = 0 < |step| - 1 = 1`: `rem = 1 > 0` wraps `1 -> 255 -> 253 -> ...` cleanly to `i == limit`.
                    (65u8, 0u8, 80i64),
                    (65, 0, 40),
                    (1, 0, 50),
                ],
            ),
            (
                "sge",
                -2i8,
                vec![
                    // Signed wrap across `i8::MIN = -128` (`0x80`): `-60 -> ... -> -128 -> +126 -> ...` to `i == limit`.
                    ((-60i8) as u8, (-128i8) as u8, 80i64),
                    ((-128i8) as u8, (-128i8) as u8, 50),
                ],
            ),
            (
                "sgt",
                -2i8,
                vec![
                    // Signed wrap across `i8::MIN = -128`: `-61 -> ... -> -127 > -128 -> +127 > -128 -> ...` to `i == limit`.
                    ((-61i8) as u8, (-128i8) as u8, 80i64),
                    ((-127i8) as u8, (-128i8) as u8, 50),
                ],
            ),
        ] {
            let src = format!(
                r#"
data @buf local rodata align 32 = "{data}"
func @kernel(i64, i8, i8, i64) -> i64 export target_features "avx2" {{
block0(p0: i64, n0: i8, bnd: i8, limit: i64):
  acc0 = iconst.i64 31
  z = iconst.i64 0
  jump block1(acc0, p0, n0, z)
block1(acc: i64, p: i64, rem: i8, i: i64):
  go = icmp {cc} rem, bnd
  brif go, block2, block4
block2:
  inb = icmp ult i, limit
  brif inb, block3, block4
block3:
  x = load.i8 notrap p
  xw = bxor x, rem
  w = uext.i64 xw
  acc2 = iadd acc, w
  one = iconst.i64 1
  p2 = iadd p, one
  i2 = iadd i, one
  st = iconst.i8 {step}
  rem2 = iadd rem, st
  jump block1(acc2, p2, rem2, i2)
block4:
  return acc
}}
func @drive(i8, i8, i64) -> i64 export {{
block0(n0: i8, bnd: i8, limit: i64):
  base = symbol_addr @buf
  r = call @kernel(base, n0, bnd, limit)
  return r
}}
"#
            );
            let orig = parse_module(&src).unwrap();
            let mut opt = orig.clone();
            opt.decls.x86_64 = true;
            let cx = PassCtx { decls: &opt.decls, level: crate::OptLevel::O3, attrs: None };
            assert!(run(opt.bodies[0].as_mut().unwrap(), &cx), "wrap/ne cc={cc} step={step} should vectorize");
            verify_module(&opt).unwrap();
            let drv = orig.decls.func_by_name("drive").unwrap();
            for (n0, bnd, limit) in cases {
                let a = run_outcome(&orig, drv, &[Val::i8(n0 as i8), Val::i8(bnd as i8), Val::i64(limit)], 50_000);
                let b = run_outcome(&opt, drv, &[Val::i8(n0 as i8), Val::i8(bnd as i8), Val::i64(limit)], 50_000);
                assert!(a.result.is_ok(), "wrap/ne cc={cc} step={step} n0={n0} bnd={bnd} lim={limit}: {:?}", a.result);
                check_refines(&a, &b).unwrap_or_else(|e| panic!("wrap/ne cc={cc} step={step} n0={n0} bnd={bnd} lim={limit}: {e}"));
            }
        }
    }

    #[test]
    fn countdown_rejects_invalid_step_cc_and_preserves_fp_order() {
        let base = r#"
func @kernel(i64, i64, i64) -> i64 export target_features "avx2" {
block0(p0: i64, n0: i64, bnd: i64):
  acc0 = iconst.i64 0
  jump block1(acc0, p0, n0)
block1(acc: i64, p: i64, rem: i64):
  go = icmp uge rem, bnd
  brif go, block2, block3
block2:
  x = load.i8 notrap p
  w = uext.i64 x
  acc2 = iadd acc, w
  one = iconst.i64 1
  p2 = iadd p, one
  st = iconst.i64 -1
  rem2 = iadd rem, st
  jump block1(acc2, p2, rem2)
block3:
  return acc
}
"#;
        // Negative controls for `iv_step_cc_ok`: non-power-of-two negative step,
        // |step| > 64, and ascending CCs paired with negative step.
        for bad in [
            base.replace("iconst.i64 -1", "iconst.i64 -3"),
            base.replace("iconst.i64 -1", "iconst.i64 -128"),
            base.replace("icmp uge rem, bnd", "icmp ult rem, bnd"),
            base.replace("icmp uge rem, bnd", "icmp slt rem, bnd"),
            base.replace("icmp uge rem, bnd", "icmp ule rem, bnd"),
            base.replace("icmp uge rem, bnd", "icmp sle rem, bnd"),
            base.replace("icmp uge rem, bnd", "icmp eq rem, bnd"),
        ] {
            let mut m = parse_module(&bad).unwrap();
            m.decls.x86_64 = true;
            let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
            assert!(!run(m.bodies[0].as_mut().unwrap(), &cx), "should reject invalid countdown:\n{bad}");
        }
        // Floating-point sum with countdown IV MUST NOT reassociate (`VReduce Fadd` forbidden).
        let fp_src = r#"
func @fp_win(i64, i64) -> f32 export target_features "avx2" {
block0(p0: i64, n0: i64):
  acc0 = fconst.f32 0x0
  jump block1(acc0, p0, n0)
block1(acc: f32, p: i64, rem: i64):
  three = iconst.i64 3
  go = icmp uge rem, three
  brif go, block2, block3
block2:
  x = load.f32 notrap p
  acc2 = fadd acc, x
  four = iconst.i64 4
  p2 = iadd p, four
  m1 = iconst.i64 -1
  rem2 = iadd rem, m1
  jump block1(acc2, p2, rem2)
block3:
  return acc
}
"#;
        let mut fm = parse_module(fp_src).unwrap();
        fm.decls.x86_64 = true;
        let cx = PassCtx { decls: &fm.decls, level: crate::OptLevel::O3, attrs: None };
        let _ = run(fm.bodies[0].as_mut().unwrap(), &cx);
        verify_module(&fm).unwrap();
        let f = fm.bodies[0].as_ref().unwrap();
        assert!(
            !f.layout_insts().any(|(_, i)| matches!(*f.inst(i), InstData::VReduce { op: BinaryOp::Fadd, .. })),
            "countdown FP sum must never reassociate:\n{f}"
        );
    }

}
