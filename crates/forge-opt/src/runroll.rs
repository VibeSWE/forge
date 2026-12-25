//! Unrolling of loops with a runtime trip count.
//!
//! ```text
//!                                    D(p, s): r = end - p
//!                                             brif r uge 4*k, U, H(p, s)
//! H(p, s): brif p != end, B, E   =>   U:      (H + B) x 4, chained, no tests
//! B:       ...; jump H(p + k, s')             jump D(p + 4k, s'''')
//!                                    H(p, s): brif p != end, B, E   (rest)
//!                                    B:       ...; jump H(p + k, s')
//! ```
//! For two-block loops (a header `H` that only exits, and one body block
//! `B` jumping back) whose exit test is `p != end` / `p == end` on a header
//! param `p` advanced by a constant `k` on the back edge, with `end` defined
//! outside the loop (slice iterators, `for i in 0..n`). If `end - p >= 4k`
//! (unsigned), none of the next four iterations can exit: each `p + j*k`
//! with `j < 4` differs from `end`. The unrolled copies then skip three
//! tests and branches out of four, and constant folding merges the pointer
//! increments into load/store offsets. The original loop runs the rest.
//!
//! On x86-64, positive unsigned range loops (`p < end`) with a pure x86-64
//! backend intrinsic in the body are also unrolled. Their guard checks
//! `p < end` as well as the aligned limit/distance, so `start >= end` and
//! wrapped ranges fall through to the original loop. Pure x86-64 backend
//! intrinsics are allowed in `!=` loops too; they lower in place without
//! side effects or call-clobber overhead.
//!
//! A step with the sign bit set counts down (`k = -m`, reversed slice
//! iterators): the distance left is then `p - end`, tested against `4m`.
//! Steps whose fourfold does not fit the type are left alone, since the
//! guard constant would wrap. So are the scalar loops that finish a
//! vectorized one ([`crate::vectorize::is_vector_tail`]): they run fewer
//! iterations than one vector step.
//!
//! An integer sum the loop carries (`s' = s + x`) would make the copies
//! wait for each other, one addition after another. Each copy adds to its
//! own partial sum instead, and the partials are added up on the way out,
//! as long as they and the loop's other integers fit the registers
//! ([`partials_fit`]). Otherwise each copy's addend starts from zero, the
//! trip's four addends are added up among themselves, in pairs as soon as
//! the copies produce them, and their sum joins the one accumulator last
//! (where [`crate::reassoc`] keeps it): as short a wait from trip to trip,
//! as many additions, one register per sum. The two sums of `sieve`'s
//! count loop (count and total of the primes) took eight partials, and on
//! x86-64 four of them lived on the stack.

use forge_ir::*;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::unroll::remap_inst;
use crate::util::*;

const FACTOR: usize = 4;
const MAX_BODY: usize = 24;

/// Integer registers the allocator hands out: x86-64 has 16 but for the
/// stack and frame pointers and the emitter's scratch (r11); AArch64 has
/// x0-x15 and x19-x28. A Wasm engine's are unknown: partials are kept.
fn int_regs(cx: &PassCtx) -> usize {
    if cx.decls.x86_64 {
        13
    } else if cx.decls.ptr_32 {
        usize::MAX
    } else {
        26
    }
}

/// Whether `FACTOR` partial sums per reduction fit the registers with the
/// loop's other integers: the values it carries, those it uses from before
/// the loop (constants aside: they fold into immediates or are rebuilt),
/// and one value in flight per copy.
fn partials_fit(f: &Function, p: &Plan, body: &[Inst], nred: usize, regs: usize) -> bool {
    let in_loop = |v: Value| match f.value_def(f.resolve(v)) {
        ValueDef::Param(blk, _) => blk == p.h || blk == p.b,
        ValueDef::Result(i, _) => body.contains(&i),
        ValueDef::Alias(_) => unreachable!(),
    };
    let carried = f.block_params(p.h).iter().filter(|&&v| f.value_type(v).is_int()).count() - nred;
    let mut outside: SmallVec<[Value; 8]> = SmallVec::new();
    for &i in body {
        f.for_each_arg(i, |a| {
            let a = f.resolve(a);
            if f.value_type(a).is_int() && !in_loop(a) && f.iconst_value(a).is_none() && !outside.contains(&a) {
                outside.push(a);
            }
        });
    }
    carried + outside.len() + FACTOR * (nred + 1) <= regs
}

/// Direction and guard distance of a step: (counts down, `FACTOR * |step|`),
/// or `None` if that distance does not fit `ty` or its IR immediate.
fn guard_distance(ty: Type, step: u128) -> Option<(bool, u128)> {
    let step = mask(ty, step);
    let down = sext(ty, step) < 0;
    let mag = if down { mask(ty, step.wrapping_neg()) } else { step };
    let dist = mag.checked_mul(FACTOR as u128)?;
    (mag != 0 && mask(ty, dist) == dist && const_data(ty, dist).is_some()).then_some((down, dist))
}

/// True if `f` has a 1- or 2-block loop small enough for runtime unrolling
/// that contains a `select` (so canonicalizing reductions via `instcombine`
/// before `find` could actually help).
fn has_small_loop_with_select(f: &Function) -> bool {
    if !f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Select { .. })) {
        return false;
    }
    let ana = crate::util::analyses_loops(f);
    ana.li().loops.iter().any(|l| {
        (l.blocks.len() == 1 || l.blocks.len() == 2)
            && l.blocks.iter().map(|&b| f.block_insts(b).len()).sum::<usize>() <= MAX_BODY + 8
            && l.blocks.iter().any(|&b| {
                f.block_insts(b).iter().any(|&i| matches!(f.inst(i), InstData::Select { .. }))
            })
    })
}

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    if !may_have_loops(f) {
        return false;
    }
    if cx.decls.func_by_name(&f.name).is_some_and(|id| {
        let d = cx.decls.func(id);
        d.cold || d.drop_glue
    }) {
        return false;
    }
    let mut changed = false;
    let mut done: Vec<Block> = Vec::new();
    let mut ran_canon = false;
    for _ in 0..8 {
        let Some(plan) = find(f, &done, cx.decls) else {
            // Canonical reductions (`c ? a + x : a` -> `a + (c ? x : 0)`) only
            // matter when a small candidate loop actually has a `select`.
            if !ran_canon && has_small_loop_with_select(f) {
                ran_canon = true;
                let c = crate::run_pass("instcombine", f, cx);
                let d = crate::run_pass("dce", f, cx);
                if c || d {
                    continue;
                }
            }
            break;
        };
        if !ran_canon && has_small_loop_with_select(f) {
            ran_canon = true;
            crate::run_pass("instcombine", f, cx);
            crate::run_pass("dce", f, cx);
            let Some(plan) = find(f, &done, cx.decls) else { break };
            done.push(plan.h);
            apply(f, &plan, int_regs(cx));
            changed = true;
            continue;
        }
        done.push(plan.h);
        apply(f, &plan, int_regs(cx));
        changed = true;
    }
    if changed {
        crate::run_pass("instcombine", f, cx);
        crate::run_pass("dce", f, cx);
    }
    changed
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum Exit {
    /// Stay while `iv != end`.
    NotEqual,
    /// Stay while `iv < end` (unsigned, positive step only).
    Less,
}

struct Plan {
    h: Block,
    /// The body block, or `h` itself for a bottom-tested single-block loop
    /// (`H: ...; brif p' != end, H(..), E`).
    b: Block,
    /// Index of the induction param in H.
    iv: usize,
    step: u128,
    end: Value,
    exit: Exit,
}

fn is_pure_x86_intrinsic_call(decls: &ModuleDecls, d: &InstData) -> bool {
    matches!(*d, InstData::Call { callee, .. }
        if decls
            .funcs
            .get(callee.index())
            .is_some_and(|decl| decl.linkage == Linkage::Import && forge_ir::x86_intrinsic::is_pure_x86_intrinsic(&decl.name)))
}

/// A vector loop carrying more than one constant-step pointer induction: an
/// AArch64 vectorizer may have promoted several stream bases into pointer IVs.
/// Runtime-unrolling those copies whole vector bodies (and often several
/// pointer increments) and measured poorly on compile time; leave them to the
/// vectorizer's own unroll factor and the emitter's writeback fusion.
fn multi_pointer_vector_loop(f: &Function, decls: &ModuleDecls, h: Block, b: Block, back: &[Value]) -> bool {
    if !decls.aarch64 {
        return false;
    }
    let has_vector = [h, b].iter().any(|&blk| {
        f.block_insts(blk).iter().any(|&i| {
            f.inst_args(i).iter().any(|&v| f.value_type(v).is_vector())
                || f.inst_results(i).any(|v| f.value_type(v).is_vector())
        })
    });
    if !has_vector {
        return false;
    }
    let mut pointers = 0usize;
    for (k, &p) in f.block_params(h).iter().enumerate() {
        if !f.value_type(p).is_int() {
            continue;
        }
        let Some(&next) = back.get(k) else { continue };
        let Some(&InstData::Binary { op: BinaryOp::Iadd, args: [x, y] }) = f.value_inst_data(next) else { continue };
        let (x, y) = (f.resolve(x), f.resolve(y));
        if (x == p && iconst_of(f, y).is_some()) || (y == p && iconst_of(f, x).is_some()) {
            pointers += 1;
        }
    }
    pointers > 1
}

fn find(f: &Function, done: &[Block], decls: &ModuleDecls) -> Option<Plan> {
    let ana = crate::util::analyses_loops(f);
    let (cfg, dt, li) = (&ana.cfg, ana.dt(), ana.li());
    'l: for l in li.loops.iter().rev() {
        if !(l.blocks.len() == 2 || l.blocks.len() == 1) || done.contains(&l.header) {
            continue;
        }
        let h = l.header;
        if l.blocks.len() == 1 {
            if let Some(p) = find_self_loop(f, cfg, decls, h) {
                return Some(p);
            }
            continue;
        }
        let b = *l.blocks.iter().find(|&&x| x != h)?;
        if f.blocks[h.index()].cold || f.blocks[b.index()].cold {
            continue;
        }
        // H: ...; brif c, B, E (either order). B: ...; jump H(args).
        let ht = f.terminator(h)?;
        let InstData::Brif { cond, then_dest, else_dest } = *f.inst(ht) else { continue };
        let stay_then = then_dest.block == b;
        if !(stay_then ^ (else_dest.block == b)) || !(if stay_then { else_dest.block != h } else { then_dest.block != h }) {
            continue;
        }
        if !(if stay_then { then_dest.args.is_empty() } else { else_dest.args.is_empty() }) {
            continue;
        }
        let bt = f.terminator(b)?;
        let InstData::Jump { dest } = *f.inst(bt) else { continue };
        if dest.block != h || cfg.preds(b).len() != 1 {
            continue;
        }
        let size = f.block_insts(h).len() + f.block_insts(b).len();
        if size > MAX_BODY {
            continue;
        }
        // Nothing volatile, no fdiv or sqrt (throughput-bound loops:
        // unrolling them measured slower). Calls are rejected except pure
        // x86-64 backend intrinsics, which lower in place without side effects
        // or call-clobber overhead.
        let mut has_intrinsic = false;
        let mut loads = 0usize;
        let mut stores = 0usize;
        let mut pure_scalar_ok = true;
        let mut has_heavy_op = false;
        for &x in [h, b].iter() {
            for &i in f.block_insts(x) {
                let d = f.inst(i);
                if decls.x86_64 && is_pure_x86_intrinsic_call(decls, d) {
                    has_intrinsic = true;
                } else if d.is_call()
                    || matches!(d, InstData::Load { flags, .. } | InstData::Store { flags, .. } if flags.contains(MemFlags::VOLATILE))
                    || matches!(d, InstData::Binary { op: BinaryOp::Fdiv, .. } | InstData::Unary { op: UnaryOp::Sqrt, .. })
                {
                    continue 'l;
                } else if matches!(d, InstData::Store { .. }) {
                    pure_scalar_ok = false;
                    stores += 1;
                } else if matches!(
                    d,
                    InstData::MemOp { .. }
                        | InstData::AtomicRmw { .. }
                        | InstData::AtomicCas { .. }
                        | InstData::Fence { .. }
                        | InstData::Binary { op: BinaryOp::Udiv | BinaryOp::Sdiv | BinaryOp::Urem | BinaryOp::Srem, .. }
                ) {
                    pure_scalar_ok = false;
                    has_heavy_op = true;
                } else if matches!(d, InstData::Load { .. }) {
                    loads += 1;
                }
            }
        }
        // Exit test: normalize to a stay condition on the IV.
        let Some(&InstData::Icmp { cc, args: [x, y] }) = f.value_inst_data(cond) else { continue };
        let stay_cc = if stay_then { cc } else { cc.inverse() };
        let params = f.block_params(h);
        let strip = |v: Value| {
            let mut v = f.resolve(v);
            while let Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) = f.value_inst_data(v) {
                v = f.resolve(arg);
            }
            v
        };
        let (xs, ys) = (strip(x), strip(y));
        let (iv, end, cc) = if let Some(k) = params.iter().position(|&p| p == xs) {
            (k, f.resolve(y), stay_cc)
        } else if let Some(k) = params.iter().position(|&p| p == ys) {
            (k, f.resolve(x), stay_cc.swap())
        } else {
            continue;
        };
        // `end` from outside the loop.
        if let Some(ei) = f.value_inst(end)
            && [h, b].iter().any(|&blk| f.block_insts(blk).contains(&ei))
        {
            continue;
        }
        if [h, b].iter().any(|&blk| f.block_params(blk).contains(&end)) {
            continue;
        }
        // Back edge: iv + step.
        let a = strip(f.list(dest.args)[iv]);
        let Some(&InstData::Binary { op: BinaryOp::Iadd, args: [p, q] }) = f.value_inst_data(a) else { continue };
        let pv = params[iv];
        let step = if strip(p) == pv {
            iconst_of(f, q)
        } else if strip(q) == pv {
            iconst_of(f, p)
        } else {
            None
        };
        let Some((ty, step)) = step else { continue };
        if step == 0 || ty != f.value_type(pv) || !f.value_type(pv).is_int() {
            continue;
        }
        let Some((down, _)) = guard_distance(ty, step) else { continue };
        let exit = match cc {
            IntCC::Ne => Exit::NotEqual,
            IntCC::Ult if !down => {
                // Range loops (`iv <u end`, ascending): enabled on 64-bit native
                // targets (x86-64 and AArch64, `!decls.ptr_32`) for pure x86
                // intrinsics, tiny zero-start compute loops, loops with a
                // multi-accumulator integer reduction, or compact simple loops
                // (`size <= 20`, no div/rem/atomics, `<= 2` mem ops).
                let tiny_zero_start = step == 1
                    && pure_scalar_ok
                    && size <= 12
                    && loads <= 1
                    && {
                        let mut has_entry = false;
                        let mut all_zero = true;
                        for &p in cfg.preds(h) {
                            if p == b {
                                continue;
                            }
                            let Some(pt) = f.terminator(p) else {
                                all_zero = false;
                                break;
                            };
                            for e in 0..num_edges(f, pt) {
                                let bc = edge(f, pt, e);
                                if bc.block != h {
                                    continue;
                                }
                                has_entry = true;
                                let arg = f.list(bc.args)[iv];
                                if !iconst_of(f, arg).is_some_and(|(_, k)| k == 0) {
                                    all_zero = false;
                                }
                            }
                        }
                        has_entry && all_zero
                    };
                let simple_loop = !has_heavy_op && loads + stores <= 2;
                let has_candidate_reduction = !has_intrinsic
                    && !tiny_zero_start
                    && !(size <= 20 && simple_loop)
                    && {
                        let probe_plan = Plan { h, b, iv, step, end, exit: Exit::Less };
                        let body_insts: SmallVec<[Inst; 24]> = f
                            .block_insts(h)
                            .iter()
                            .chain(f.block_insts(b))
                            .copied()
                            .filter(|&i| !f.inst(i).is_terminator())
                            .collect();
                        let back_vals: SmallVec<[Value; 8]> = f.list(dest.args).iter().copied().collect();
                        !reductions(f, &probe_plan, &body_insts, &back_vals, &[]).is_empty()
                    };
                if decls.ptr_32
                    || (!has_intrinsic && !tiny_zero_start && !has_candidate_reduction && !(size <= 20 && simple_loop))
                {
                    continue;
                }
                Exit::Less
            }
            _ => continue,
        };
        // Header values must not be used after the loop except through the
        // exit edge's arguments (the copies never exit).
        let _ = &dt;
        if crate::vectorize::is_vector_tail(f, cfg, h, iv) {
            continue;
        }
        if multi_pointer_vector_loop(f, decls, h, b, f.list(dest.args)) {
            continue;
        }
        return Some(Plan { h, b, iv, step, end, exit });
    }
    None
}

/// `H(..): ...; brif c, H(back..), E(..)` with `c` = `p' != end` (or the
/// `==` form exiting), `p'` = `p + k` the back-edge value of param `p`.
fn find_self_loop(f: &Function, cfg: &forge_ir::analysis::Cfg, decls: &ModuleDecls, h: Block) -> Option<Plan> {
    if f.blocks[h.index()].cold || f.block_insts(h).len() > MAX_BODY {
        return None;
    }
    for &i in f.block_insts(h) {
        let d = f.inst(i);
        if decls.x86_64 && is_pure_x86_intrinsic_call(decls, d) {
            continue;
        }
        if d.is_call() || matches!(d, InstData::Load { flags, .. } | InstData::Store { flags, .. } if flags.contains(MemFlags::VOLATILE)) || matches!(d, InstData::Binary { op: BinaryOp::Fdiv, .. } | InstData::Unary { op: UnaryOp::Sqrt, .. }) {
            return None;
        }
    }
    let ht = f.terminator(h)?;
    let InstData::Brif { cond, then_dest, else_dest } = *f.inst(ht) else { return None };
    let (back, stay_then) = if then_dest.block == h && else_dest.block != h {
        (then_dest, true)
    } else if else_dest.block == h && then_dest.block != h {
        (else_dest, false)
    } else {
        return None;
    };
    let &InstData::Icmp { cc, args: [x, y] } = f.value_inst_data(cond)? else { return None };
    let stay_cc = if stay_then { cc } else { cc.inverse() };
    if stay_cc != IntCC::Ne {
        return None;
    }
    let strip = |v: Value| {
        let mut v = f.resolve(v);
        while let Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) = f.value_inst_data(v) {
            v = f.resolve(arg);
        }
        v
    };
    let params = f.block_params(h);
    let args: SmallVec<[Value; 8]> = f.list(back.args).iter().map(|&v| strip(v)).collect();
    // The tested value is the back-edge value of some param: p' = p + k.
    let (xs, ys) = (strip(x), strip(y));
    let (iv, end) = if let Some(k) = args.iter().position(|&a| a == xs) {
        (k, f.resolve(y))
    } else {
        let k = args.iter().position(|&a| a == ys)?;
        (k, f.resolve(x))
    };
    if f.value_inst(end).is_some_and(|ei| f.block_insts(h).contains(&ei)) || params.contains(&end) {
        return None;
    }
    let pv = params[iv];
    let &InstData::Binary { op: BinaryOp::Iadd, args: [a, c] } = f.value_inst_data(args[iv])? else { return None };
    let step = if strip(a) == pv { iconst_of(f, c) } else if strip(c) == pv { iconst_of(f, a) } else { None };
    let (ty, step) = step?;
    if step == 0 || ty != f.value_type(pv) || guard_distance(ty, step).is_none() || crate::vectorize::is_vector_tail(f, cfg, h, iv) {
        return None;
    }
    if multi_pointer_vector_loop(f, decls, h, h, &args) {
        return None;
    }
    // H's values reach the outside only through the exit edge's arguments.
    let mut in_loop = BitSet::new(f.blocks.len());
    in_loop.insert(h.index());
    if crate::unroll::loop_values_used_outside(f, &[h], &in_loop) {
        return None;
    }
    Some(Plan { h, b: h, iv, step, end, exit: Exit::NotEqual })
}

/// Associative + commutative integer reduction op certified for 4-way
/// multi-accumulator splitting (`runroll_all9_int_ops_exact`).
/// Floating-point ops (`Fadd`, `Fmul`, ...) are NEVER included because IEEE-754
/// arithmetic is non-associative (`fadd_multi_acc_unsound_counterexample`).
fn is_int_reduction_op(op: BinaryOp) -> bool {
    matches!(
        op,
        BinaryOp::Iadd
            | BinaryOp::Imul
            | BinaryOp::Band
            | BinaryOp::Bor
            | BinaryOp::Bxor
            | BinaryOp::Umin
            | BinaryOp::Umax
            | BinaryOp::Smin
            | BinaryOp::Smax
    )
}

/// Exact two-sided monoid identity constant for each of the 9 integer reduction ops.
fn red_identity(op: BinaryOp, ty: Type) -> u128 {
    let bits = ty.bits();
    debug_assert!((8..=64).contains(&bits));
    match op {
        BinaryOp::Iadd | BinaryOp::Bor | BinaryOp::Bxor | BinaryOp::Umax => 0,
        BinaryOp::Imul => 1,
        BinaryOp::Band | BinaryOp::Umin => mask(ty, u128::MAX),
        BinaryOp::Smin => (1u128 << (bits - 1)) - 1,
        BinaryOp::Smax => 1u128 << (bits - 1),
        _ => unreachable!("non-reduction op {op:?}"),
    }
}

#[derive(Copy, Clone)]
struct Reduction {
    param: usize,
    next: Value,
    op: BinaryOp,
}

/// Params that are associative+commutative integer reductions
/// (`acc' = op(acc, x)` for any of the 9 certified integer ops, `acc` used
/// only by that op, `acc'` only on the back edge and, for a bottom-tested
/// loop, as an exit argument): they get one partial accumulator per copy.
fn reductions(f: &Function, p: &Plan, body: &[Inst], back: &[Value], exit_args: &[Value]) -> Vec<Reduction> {
    let hparams = f.block_params(p.h);
    let mut uses: FxHashMap<Value, usize> = FxHashMap::default();
    let count = |v: Value, uses: &mut FxHashMap<Value, usize>| *uses.entry(f.resolve(v)).or_default() += 1;
    for &i in body {
        f.for_each_arg(i, |v| count(v, &mut uses));
    }
    for &blk in [p.h, p.b].iter() {
        if let Some(t) = f.terminator(blk)
            && let InstData::Brif { cond, .. } = *f.inst(t)
        {
            count(cond, &mut uses);
        }
    }
    let mut out = Vec::new();
    for (r, &pr) in hparams.iter().enumerate() {
        if r == p.iv || !f.value_type(pr).is_int() || f.value_type(pr) == Type::I128 {
            continue;
        }
        let nv = f.resolve(back[r]);
        let Some(&InstData::Binary { op, args: [a, b] }) = f.value_inst_data(nv) else { continue };
        if !is_int_reduction_op(op) {
            continue;
        }
        let (a, b) = (f.resolve(a), f.resolve(b));
        if !(a == pr) ^ (b == pr) {
            continue;
        }
        // acc used once (the reduction op); acc' not used in the loop body.
        if uses.get(&pr).copied().unwrap_or(0) != 1 || uses.get(&nv).copied().unwrap_or(0) != 0 {
            continue;
        }
        // Another IV carrying either value needs the full value for that
        // iteration. A single lane's partial would be observable there.
        if back.iter().enumerate().any(|(k, &v)| k != r && [pr, nv].contains(&f.resolve(v))) {
            continue;
        }
        if exit_args.iter().any(|&v| f.resolve(v) == pr) {
            continue;
        }
        out.push(Reduction { param: r, next: nv, op });
    }
    out
}

/// For any power-of-two group `span`, `(end - iv) mod 2^w < span` is
/// equivalent to `iv == limit` where `limit = start + ((end - start) & !(span - 1))`
/// (reducing to `end & !(span - 1)` when `start` is a constant multiple of
/// `span`). Computing `limit` once before the loop replaces the per-trip
/// subtraction and `>= span` compare with a single `!= limit`.
fn aligned_limit(f: &mut Function, p: &Plan, ty: Type, span: u128, range: bool) -> Option<Value> {
    if !span.is_power_of_two() || ty.bits() > 64 {
        return None;
    }
    let ana = analyses(f);
    let mut entries = ana.cfg.preds(p.h).iter().copied().filter(|&pred| pred != p.b);
    let pre = entries.next()?;
    if entries.next().is_some() {
        return None;
    }
    let InstData::Jump { dest } = *f.inst(f.terminator(pre)?) else { return None };
    let start_val = f.resolve(f.list(dest.args)[p.iv]);
    if let Some((_, start)) = iconst_of(f, start_val)
        && start & (span - 1) == 0
    {
        let at = f.end_insert_pos(pre);
        let (ki, kv) = make_const(f, ty, mask(ty, !(span - 1)))?;
        let (ai, av) = make1(f, InstData::Binary { op: BinaryOp::Band, args: [p.end, kv] }, ty);
        f.blocks[pre.index()].insts.splice(at..at, [ki, ai]);
        return Some(av);
    }
    // For `iv < end`, the wrapping `start + ((end - start) & !(span - 1))`
    // formula is unsafe without also checking `iv < end`: a `start >= end`
    // range can wrap the limit above `start`. Keep the fast path above where
    // its constant aligned start makes `limit <= end`; otherwise use the
    // conservative `iv < end && end - iv >= dist` guard in `apply`.
    if range {
        return None;
    }
    let at = f.end_insert_pos(pre);
    let (di, dv) = make1(f, InstData::Binary { op: BinaryOp::Isub, args: [p.end, start_val] }, ty);
    let (ki, kv) = make_const(f, ty, mask(ty, !(span - 1)))?;
    let (ai, av) = make1(f, InstData::Binary { op: BinaryOp::Band, args: [dv, kv] }, ty);
    let (li, lv) = make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [start_val, av] }, ty);
    f.blocks[pre.index()].insts.splice(at..at, [di, ki, ai, li]);
    Some(lv)
}

fn apply(f: &mut Function, p: &Plan, regs: usize) {
    let (h, b) = (p.h, p.b);
    let ty = f.value_type(f.block_params(h)[p.iv]);
    let (down, dist) = guard_distance(ty, p.step).expect("checked by find");
    let range = p.exit == Exit::Less;
    let limit = if down { None } else { aligned_limit(f, p, ty, dist, range) };
    let hparams: SmallVec<[Value; 8]> = SmallVec::from_slice(f.block_params(h));
    let single = h == b;
    let body: Vec<Inst> = if single {
        f.block_insts(h).iter().copied().filter(|&i| !f.inst(i).is_terminator()).collect()
    } else {
        f.block_insts(h).iter().chain(f.block_insts(b)).copied().filter(|&i| !f.inst(i).is_terminator()).collect()
    };
    let bt = f.terminator(b).unwrap();
    let (back, exit_args): (SmallVec<[Value; 8]>, SmallVec<[Value; 8]>) = match *f.inst(bt) {
        InstData::Jump { dest } => (f.list(dest.args).iter().copied().collect(), SmallVec::new()),
        InstData::Brif { then_dest, else_dest, .. } => {
            let (bc, ec) = if then_dest.block == h { (then_dest, else_dest) } else { (else_dest, then_dest) };
            (f.list(bc.args).iter().copied().collect(), f.list(ec.args).iter().copied().collect())
        }
        _ => unreachable!(),
    };
    let red = reductions(f, p, &body, &back, &exit_args);
    let nr = red.len();
    // Partial sums, or each trip's sum joining one accumulator (see the
    // module documentation).
    let split = nr > 0 && partials_fit(f, p, &body, nr, regs);
    // D: the new loop entry; params = H's params + (FACTOR-1) partials per
    // reduction when they are split.
    let d = f.create_block();
    let dparams: SmallVec<[Value; 8]> = hparams.iter().map(|&v| f.append_block_param(d, f.value_type(v))).collect();
    let mut extra: Vec<SmallVec<[Value; 4]>> = Vec::new(); // per reduction: partials 1..FACTOR
    if split {
        for r in &red {
            let t = f.value_type(hparams[r.param]);
            extra.push((1..FACTOR).map(|_| f.append_block_param(d, t)).collect());
        }
    }
    let u = f.create_block();
    let div = dparams[p.iv];
    // Distance left to `end`, in the direction the induction value moves.
    let cv = if range && limit.is_none() {
        // `iv < end` makes `end - iv` wrap-free and rejects `start >= end` or
        // wrapped ranges before entering the unrolled body.
        let (ci1, cv1) = make1(f, InstData::Icmp { cc: IntCC::Ult, args: [div, p.end] }, Type::I8);
        f.append_inst(d, ci1);
        let (ri, rv) = make1(f, InstData::Binary { op: BinaryOp::Isub, args: [p.end, div] }, ty);
        let (ki, kv) = make_const(f, ty, dist).unwrap();
        f.append_inst(d, ri);
        f.append_inst(d, ki);
        let (ci2, cv2) = make1(f, InstData::Icmp { cc: IntCC::Uge, args: [rv, kv] }, Type::I8);
        f.append_inst(d, ci2);
        let (bi, bv) = make1(f, InstData::Binary { op: BinaryOp::Band, args: [cv1, cv2] }, Type::I8);
        f.append_inst(d, bi);
        bv
    } else {
        let cmp = if let Some(end) = limit {
            InstData::Icmp {
                cc: if range { IntCC::Ult } else { IntCC::Ne },
                args: [div, end],
            }
        } else {
            let left = if down { [div, p.end] } else { [p.end, div] };
            let (ri, rv) = make1(f, InstData::Binary { op: BinaryOp::Isub, args: left }, ty);
            let (ki, kv) = make_const(f, ty, dist).unwrap();
            f.append_inst(d, ri);
            f.append_inst(d, ki);
            InstData::Icmp { cc: IntCC::Uge, args: [rv, kv] }
        };
        let (ci, cv) = make1(f, cmp, Type::I8);
        f.append_inst(d, ci);
        cv
    };
    // Combines partial accumulators `parts[k]` of reduction k via a balanced
    // 2-cycle tree `op(op(p0, p1), op(p2, p3))` (`unroll4Tree_eq_scalarFold`).
    let combine = |f: &mut Function, blk: Block, red: &[Reduction], parts: &[SmallVec<[Value; 4]>]| -> Vec<Value> {
        let mut out = Vec::with_capacity(parts.len());
        for (r, ps) in red.iter().zip(parts) {
            let t = f.value_type(ps[0]);
            let mut cur: SmallVec<[Value; 4]> = ps.clone();
            while cur.len() > 1 {
                let mut next: SmallVec<[Value; 4]> = SmallVec::with_capacity(cur.len().div_ceil(2));
                let mut idx = 0;
                while idx + 1 < cur.len() {
                    let (ai, av) = make1(f, InstData::Binary { op: r.op, args: [cur[idx], cur[idx + 1]] }, t);
                    f.append_inst(blk, ai);
                    next.push(av);
                    idx += 2;
                }
                if idx < cur.len() {
                    next.push(cur[idx]);
                }
                cur = next;
            }
            out.push(cur[0]);
        }
        out
    };
    // D -> H (the rest): combine the partials first.
    let mut d2_block: Option<Block> = None;
    let to_h = if !split {
        f.block_call(h, &dparams)
    } else {
        let d2 = f.create_block();
        let parts: Vec<SmallVec<[Value; 4]>> = red
            .iter()
            .zip(&extra)
            .map(|(r, ex)| std::iter::once(dparams[r.param]).chain(ex.iter().copied()).collect())
            .collect();
        let sums = combine(f, d2, &red, &parts);
        let mut args: SmallVec<[Value; 8]> = dparams.clone();
        for (k, r) in red.iter().enumerate() {
            args[r.param] = sums[k];
        }
        let jc = f.block_call(h, &args);
        let j = f.make_inst(InstData::Jump { dest: jc }, &[]);
        f.append_inst(d2, j);
        let pos = f.layout.iter().position(|&x| x == h).unwrap();
        f.layout.insert(pos, d2);
        d2_block = Some(d2);
        f.block_call(d2, &[])
    };
    let to_u = f.block_call(u, &[]);
    let br = f.make_inst(InstData::Brif { cond: cv, then_dest: to_u, else_dest: to_h }, &[]);
    f.append_inst(d, br);
    // U: FACTOR copies; reduction k of copy j accumulates into partial j, or
    // starts from its monoid identity when joining one accumulator after the copies.
    let mut cur: SmallVec<[Value; 8]> = dparams.clone();
    let mut partial: Vec<SmallVec<[Value; 4]>> = if split {
        red.iter().zip(&extra).map(|(r, ex)| std::iter::once(dparams[r.param]).chain(ex.iter().copied()).collect()).collect()
    } else {
        red.iter()
            .map(|r| {
                let t = f.value_type(hparams[r.param]);
                let (zi, zv) = make_const(f, t, red_identity(r.op, t)).unwrap();
                f.append_inst(u, zi);
                SmallVec::from_elem(zv, FACTOR)
            })
            .collect()
    };
    let mut last_map: FxHashMap<Value, Value> = FxHashMap::default();
    // Unsplit: per reduction, the combined values so far (a binary
    // counter: value and how many levels of pairs it combines).
    let mut pending: Vec<SmallVec<[(Value, u32); 4]>> = vec![SmallVec::new(); nr];
    for j in 0..FACTOR {
        let mut vmap: FxHashMap<Value, Value> = FxHashMap::default();
        for (&hp, &c) in hparams.iter().zip(&cur) {
            vmap.insert(hp, c);
        }
        for (k, r) in red.iter().enumerate() {
            vmap.insert(hparams[r.param], partial[k][j]);
        }
        for &i in &body {
            let dd = *f.inst(i);
            let tys: SmallVec<[Type; 2]> = f.inst_results(i).map(|v| f.value_type(v)).collect();
            let ni = f.make_inst(dd, &tys);
            f.copy_loc(i, ni);
            let olds: SmallVec<[Value; 2]> = f.inst_results(i).collect();
            for (k, o) in olds.iter().enumerate() {
                let nr_ = f.result(ni, k);
                vmap.insert(*o, nr_);
            }
            remap_inst(f, ni, &vmap);
            f.append_inst(u, ni);
        }
        cur = back.iter().map(|&v| crate::unroll::map_v(f, &vmap, v)).collect();
        for (k, r) in red.iter().enumerate() {
            partial[k][j] = crate::unroll::map_v(f, &vmap, r.next);
            if !split {
                // Each pair of operands (and pair of pairs) is combined as soon
                // as both exist: no copy's operand waits for the end of the
                // trip in a register.
                pending[k].push((partial[k][j], 0));
                while let [.., (x, lx), (y, ly)] = pending[k][..]
                    && lx == ly
                {
                    let (ai, av) = make1(f, InstData::Binary { op: r.op, args: [x, y] }, f.value_type(x));
                    f.append_inst(u, ai);
                    let ps = &mut pending[k];
                    ps.truncate(ps.len() - 2);
                    ps.push((av, lx + 1));
                }
            }
        }
        last_map = vmap;
    }
    // Back-edge args to D: H's params (reductions: partial 0) + partials,
    // or each accumulator combined with its trip's reduced value.
    let mut dargs: SmallVec<[Value; 8]> = cur.clone();
    let mut totals: Vec<Value> = Vec::new();
    for (k, r) in red.iter().enumerate() {
        if split {
            dargs[r.param] = partial[k][0];
            continue;
        }
        let mut sum = pending[k].pop().unwrap().0;
        while let Some((x, _)) = pending[k].pop() {
            let (ai, av) = make1(f, InstData::Binary { op: r.op, args: [x, sum] }, f.value_type(x));
            f.append_inst(u, ai);
            sum = av;
        }
        let (ai, av) = make1(f, InstData::Binary { op: r.op, args: [dparams[r.param], sum] }, f.value_type(sum));
        f.append_inst(u, ai);
        dargs[r.param] = av;
        totals.push(av);
    }
    if split {
        for ps in &partial {
            dargs.extend(ps[1..].iter().copied());
        }
    }
    if single {
        // The last copy keeps the exit test; its back edge goes to D, its
        // exit goes through a block that combines the partials.
        let InstData::Brif { cond, then_dest, else_dest } = *f.inst(bt) else { unreachable!() };
        let c2 = crate::unroll::map_v(f, &last_map, cond);
        let back_call = f.block_call(d, &dargs);
        let (exit_bc, back_then) = if then_dest.block == h { (else_dest, true) } else { (then_dest, false) };
        let mut eargs: SmallVec<[Value; 8]> = f.list(exit_bc.args).iter().map(|&v| crate::unroll::map_v(f, &last_map, v)).collect();
        let exit_call = if !split {
            for a in eargs.iter_mut() {
                for (k, r) in red.iter().enumerate() {
                    if *a == crate::unroll::map_v(f, &last_map, r.next) {
                        *a = totals[k];
                    }
                }
            }
            f.block_call(exit_bc.block, &eargs)
        } else {
            let x = f.create_block();
            let sums = combine(f, x, &red, &partial);
            for a in eargs.iter_mut() {
                for (k, r) in red.iter().enumerate() {
                    if *a == crate::unroll::map_v(f, &last_map, r.next) || *a == partial[k][FACTOR - 1] {
                        *a = sums[k];
                    }
                }
            }
            let jc = f.block_call(exit_bc.block, &eargs);
            let j = f.make_inst(InstData::Jump { dest: jc }, &[]);
            f.append_inst(x, j);
            f.layout.push(x);
            f.block_call(x, &[])
        };
        let (td, ed) = if back_then { (back_call, exit_call) } else { (exit_call, back_call) };
        let nt = f.make_inst(InstData::Brif { cond: c2, then_dest: td, else_dest: ed }, &[]);
        f.append_inst(u, nt);
    } else {
        let to_d = f.block_call(d, &dargs);
        let j = f.make_inst(InstData::Jump { dest: to_d }, &[]);
        f.append_inst(u, j);
    }
    // Entry edges of H (from outside the loop) now enter D (partials = identity).
    let id_consts: Vec<Value> = if !split {
        Vec::new()
    } else {
        let entry = f.entry_block().unwrap();
        red.iter()
            .map(|r| {
                let t = f.value_type(hparams[r.param]);
                let (zi, zv) = make_const(f, t, red_identity(r.op, t)).unwrap();
                f.blocks[entry.index()].insts.insert(0, zi);
                zv
            })
            .collect()
    };
    for &blk in &f.layout.clone() {
        if blk == b || blk == h || blk == u || blk == d || Some(blk) == d2_block {
            continue;
        }
        let Some(t) = f.terminator(blk) else { continue };
        for e in 0..num_edges(f, t) {
            let bc = edge(f, t, e);
            if bc.block == h {
                let mut args: SmallVec<[Value; 8]> = f.list(bc.args).iter().copied().collect();
                for &z in &id_consts {
                    for _ in 1..FACTOR {
                        args.push(z);
                    }
                }
                let nb = f.block_call(d, &args);
                *edge_mut(f, t, e) = nb;
            }
        }
    }
    // Layout: D and U right before H.
    let pos = f.layout.iter().position(|&x| x == h).unwrap();
    f.layout.insert(pos, u);
    f.layout.insert(pos, d);
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Interpreter, Val};

    fn unroll(original: &Module) -> (Module, bool) {
        forge_ir::verify::verify_module(original).unwrap();
        let mut m = original.clone();
        let id = m.decls.func_by_name("sum").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        let changed = crate::run_pass("runroll", m.bodies[id.index()].as_mut().unwrap(), &cx);
        forge_ir::verify::verify_module(&m).unwrap();
        (m, changed)
    }

    fn unroll_named(original: &Module, name: &str, x86_64: bool) -> (Module, bool) {
        forge_ir::verify::verify_module(original).unwrap();
        let mut m = original.clone();
        m.decls.x86_64 = x86_64;
        let id = m.decls.func_by_name(name).unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        let changed = crate::run_pass("runroll", m.bodies[id.index()].as_mut().unwrap(), &cx);
        forge_ir::verify::verify_module(&m).unwrap();
        (m, changed)
    }

    #[test]
    fn multi_pointer_vector_loops_stay_for_the_vectorizer_on_aarch64() {
        let src = r#"
func @vloop(i64, i64, i64) export {
block0(pa0: i64, pb0: i64, end: i64):
  jump block1(pa0, pb0)
block1(pa: i64, pb: i64):
  more = icmp ne pa, end
  brif more, block2, block3
block2:
  x = load.v128 notrap pa
  y = load.v128 notrap pb
  z = viadd.i32x4 x, y
  store notrap z, pa
  one = iconst.i64 1
  npa = iadd pa, one
  npb = iadd pb, one
  jump block1(npa, npb)
block3:
  return
}
"#;
        let m = forge_ir::parse::parse_module(src).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        let mut arm = m.clone();
        arm.decls.aarch64 = true;
        let cx = PassCtx { decls: &arm.decls, level: crate::OptLevel::O3, attrs: None };
        let id = arm.decls.func_by_name("vloop").unwrap();
        assert!(!crate::run_pass("runroll", arm.bodies[id.index()].as_mut().unwrap(), &cx));
        let mut x86 = m;
        x86.decls.x86_64 = true;
        let cx = PassCtx { decls: &x86.decls, level: crate::OptLevel::O3, attrs: None };
        let id = x86.decls.func_by_name("vloop").unwrap();
        assert!(crate::run_pass("runroll", x86.bodies[id.index()].as_mut().unwrap(), &cx));

        // Self-loop form (the loop body and latch share one block) and the
        // guard's boundaries: a single pointer or a non-vector multi-IV loop
        // still unrolls on AArch64.
        let self_src = r#"
func @self_vloop(i64, i64, i64) export {
block0(pa0: i64, pb0: i64, end: i64):
  jump block1(pa0, pb0)
block1(pa: i64, pb: i64):
  x = load.v128 notrap pa
  y = load.v128 notrap pb
  z = viadd.i32x4 x, y
  store notrap z, pa
  one = iconst.i64 1
  npa = iadd pa, one
  npb = iadd pb, one
  more = icmp ne npa, end
  brif more, block1(npa, npb), block2
block2:
  return
}
func @one_ptr(i64, i64) export {
block0(pa0: i64, end: i64):
  jump block1(pa0)
block1(pa: i64):
  x = load.v128 notrap pa
  one = iconst.i64 1
  npa = iadd pa, one
  more = icmp ne npa, end
  brif more, block1(npa), block2
block2:
  return
}
func @scalar_two_iv(i64, i64) -> i64 export {
block0(end: i64, jend: i64):
  zero = iconst.i64 0
  jump block1(zero, zero)
block1(i: i64, j: i64):
  more = icmp ne i, end
  brif more, block2, block3
block2:
  one = iconst.i64 1
  ni = iadd i, one
  nj = iadd j, one
  jump block1(ni, nj)
block3:
  return j
}
"#;
        let sm = forge_ir::parse::parse_module(self_src).unwrap();
        forge_ir::verify::verify_module(&sm).unwrap();
        for (name, arm_changed, x86_changed) in
            [("self_vloop", false, true), ("one_ptr", true, true), ("scalar_two_iv", true, true)]
        {
            let mut arm = sm.clone();
            arm.decls.aarch64 = true;
            let cx = PassCtx { decls: &arm.decls, level: crate::OptLevel::O3, attrs: None };
            let id = arm.decls.func_by_name(name).unwrap();
            assert_eq!(
                crate::run_pass("runroll", arm.bodies[id.index()].as_mut().unwrap(), &cx),
                arm_changed,
                "aarch64 {name}"
            );
            let mut x86 = sm.clone();
            x86.decls.x86_64 = true;
            let cx = PassCtx { decls: &x86.decls, level: crate::OptLevel::O3, attrs: None };
            let id = x86.decls.func_by_name(name).unwrap();
            assert_eq!(
                crate::run_pass("runroll", x86.bodies[id.index()].as_mut().unwrap(), &cx),
                x86_changed,
                "x86_64 {name}"
            );
        }
    }

    #[test]
    fn aligned_ascending_loops_test_a_limit_computed_on_entry() {
        let prefix = r#"
func @sum(i8) -> i64 export {
block0(end: i8):
  start = iconst.i8 248
  step = iconst.i8 2
  zero = iconst.i64 0
  jump block1(start, zero)
block1(i: i8, acc: i64):
"#;
        let body = "  word = uext.i64 i\n  sum = iadd acc, word\n  next = iadd i, step\n";
        let exit = "block3(out: i64):\n  return out\n}";
        let top = format!("{prefix}  more = icmp ne i, end\n  brif more, block2, block3(acc)\nblock2:\n{body}  jump block1(next, sum)\n{exit}");
        let bottom = format!("{prefix}{body}  more = icmp ne next, end\n  brif more, block1(next, sum), block3(sum)\n{exit}");
        for src in [top, bottom] {
            for (start, step, align) in [(248, 2, true), (250, 2, true), (240, 3, false)] {
                let src = src.replace("iconst.i8 248", &format!("iconst.i8 {start}"))
                    .replace("step = iconst.i8 2", &format!("step = iconst.i8 {step}"));
                let orig = forge_ir::parse::parse_module(&src).unwrap();
                let (m, changed) = unroll(&orig);
                assert!(changed);
                let f = m.body(m.decls.func_by_name("sum").unwrap()).unwrap();
                let entry = f.entry_block().unwrap();
                assert_eq!(f.block_insts(entry).iter().any(|&i| matches!(f.inst(i), InstData::Binary { op: BinaryOp::Band, .. })), align);
                assert_eq!(f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Icmp { cc: IntCC::Uge, .. })), !align);
                for trips in 0..=32 {
                    let end = Val::i8((start + trips * step) as i8);
                    let eval = |m: &Module| Interpreter::new(m).call("sum", &[end]).unwrap();
                    assert_eq!(eval(&orig), eval(&m), "start={start} step={step} trips={trips}");
                }
            }
            let cold = src.replace("block1(i: i8, acc: i64):", "block1(i: i8, acc: i64): cold");
            assert!(!unroll(&forge_ir::parse::parse_module(&cold).unwrap()).1);
        }
    }

    #[test]
    fn sums_beyond_the_registers_join_one_accumulator_each() {
        let prefix = r#"
func @sum(i64) -> i64 export {
block0(end: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  jump block1(zero, zero, zero)
block1(i: i64, c: i64, t: i64):
"#;
        let body = "  odd = band i, one\n  c2 = iadd c, odd\n  bit = icmp ne odd, zero\n  sel = select bit, i, zero\n  t2 = iadd t, sel\n  next = iadd i, one\n";
        let exit = "block3(a: i64, b: i64):\n  k = iconst.i64 32\n  hi = ishl a, k\n  out = bxor hi, b\n  return out\n}";
        let top = format!("{prefix}  more = icmp ne i, end\n  brif more, block2, block3(c, t)\nblock2:\n{body}  jump block1(next, c2, t2)\n{exit}");
        let bottom = format!("{prefix}{body}  more = icmp ne next, end\n  brif more, block1(next, c2, t2), block3(c2, t2)\n{exit}");
        for (src, first) in [(top, 0), (bottom, 1)] {
            let orig = forge_ir::parse::parse_module(&src).unwrap();
            // Two sums take eight partials: with the loop's other values
            // that is more than x86-64's 13 integer registers, not AArch64's.
            for x86_64 in [true, false] {
                let mut m = orig.clone();
                m.decls.x86_64 = x86_64;
                let (m, changed) = unroll(&m);
                assert!(changed);
                let f = m.body(m.decls.func_by_name("sum").unwrap()).unwrap();
                let most = f.layout.iter().map(|&b| f.block_params(b).len()).max().unwrap();
                assert_eq!(most, if x86_64 { 3 } else { 3 + 2 * (FACTOR - 1) }, "{f}");
                for trips in first..=20 {
                    let eval = |m: &Module| Interpreter::new(m).call("sum", &[Val::i64(trips)]).unwrap();
                    assert_eq!(eval(&orig), eval(&m), "x86_64={x86_64} trips={trips}");
                }
            }
        }
    }

    #[test]
    fn a_lagging_sum_needs_the_full_previous_iteration() {
        let orig = forge_ir::parse::parse_module(r#"
func @sum(i64) -> i64 export {
block0(end: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  jump block1(zero, zero, zero)
block1(i: i64, sum: i64, previous: i64):
  more = icmp ne i, end
  brif more, block2, block3
block2:
  next = iadd i, one
  total = iadd sum, i
  jump block1(next, total, sum)
block3:
  return previous
}"#).unwrap();
        let (m, changed) = unroll(&orig);
        assert!(changed);
        for n in 0..20 {
            let eval = |m: &Module| Interpreter::new(m).call("sum", &[Val::i64(n)]).unwrap();
            assert_eq!(eval(&orig), eval(&m), "n={n}");
        }
    }

    #[test]
    fn a_guard_must_fit_the_counter_and_the_constant_encoding() {
        assert_eq!(guard_distance(Type::I64, i64::MIN as u128), None);
        assert_eq!(guard_distance(Type::I128, 1 << 61), None);
        assert_eq!(guard_distance(Type::I128, (-(1i128 << 61)) as u128), None);
        assert_eq!(guard_distance(Type::I128, 1 << 60), Some((false, 1 << 62)));
    }

    #[test]
    fn runtime_start_pointer_uses_aligned_limit() {
        let orig = forge_ir::parse::parse_module(r#"
func @sum(i64, i64) -> i64 export {
block0(start: i64, end: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  jump block1(start, zero)
block1(p: i64, acc: i64):
  more = icmp ne p, end
  brif more, block2, block3
block2:
  next = iadd p, one
  acc2 = iadd acc, p
  jump block1(next, acc2)
block3:
  return acc
}"#).unwrap();
        let (m, changed) = unroll(&orig);
        assert!(changed);
        let f = m.body(m.decls.func_by_name("sum").unwrap()).unwrap();
        let ir = forge_ir::print::function_to_string(f, Some(&m.decls));
        // Aligned limit computes `start + ((end - start) & !3)` once before the loop
        // and exits the unrolled loop with a direct `icmp ne`, no per-trip `isub`.
        assert!(ir.contains("band") && !ir.contains("icmp uge"), "{ir}");
        for start in [0u64, 1, 7, 1003, u64::MAX - 9] {
            for len in 0u64..=18 {
                let end = start.wrapping_add(len);
                let args = [Val::u64(start), Val::u64(end)];
                let a = Interpreter::new(&orig).call("sum", &args).unwrap();
                let b = Interpreter::new(&m).call("sum", &args).unwrap();
                assert_eq!(a, b, "start={start:#x} len={len}");
            }
        }
    }
    const RANGE_INTRINSIC: &str = r#"
decl @__forge_x86_vpmovzxbd_256(v128) -> v256 import
func @range(i64, i64) -> i64 export target_features "avx2" {
block0(start: i64, end: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  x = fconst.f64 0x3ff0000000000000
  vx = splat.f64x2 x
  jump block1(start, zero)
block1(i: i64, acc: i64):
  more = icmp ult i, end
  brif more, block2, block3
block2:
  r = call @__forge_x86_vpmovzxbd_256(vx)
  i1 = iadd i, one
  acc2 = iadd acc, i
  jump block1(i1, acc2)
block3:
  return acc
}
"#;

    #[test]
    fn ult_range_loop_with_pure_x86_intrinsic_unrolls_and_refines() {
        use forge_interp::{check_refines, run_outcome};
        let orig = forge_ir::parse::parse_module(RANGE_INTRINSIC).unwrap();
        let (m, changed) = unroll_named(&orig, "range", true);
        assert!(changed, "range loop with pure intrinsic should unroll");
        let id = m.decls.func_by_name("range").unwrap();
        let f = m.body(id).unwrap();
        let calls = f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Call { .. })).count();
        assert!(calls >= 4, "expected cloned intrinsics, got {calls}:\n{f}");
        // The fallback guard must reject empty/wrapped ranges explicitly.
        let ir = forge_ir::print::function_to_string(f, Some(&m.decls));
        assert!(ir.contains("icmp ult"), "missing ult guard:\n{ir}");
        for start in 0u64..7 {
            for end in 0u64..13 {
                let args = [Val::u64(start), Val::u64(end)];
                let before = run_outcome(&orig, orig.decls.func_by_name("range").unwrap(), &args, 20000);
                assert!(before.result.is_ok(), "original trapped start={start} end={end}: {before:?}");
                let after = run_outcome(&m, id, &args, 20000);
                check_refines(&before, &after).unwrap_or_else(|e| panic!("{e} start={start} end={end}\n{f}"));
            }
        }
        for start in [u64::MAX - 10, u64::MAX - 3, u64::MAX - 1] {
            for len in 0u64..8 {
                let end = start.wrapping_add(len);
                let args = [Val::u64(start), Val::u64(end)];
                let before = run_outcome(&orig, orig.decls.func_by_name("range").unwrap(), &args, 20000);
                let after = run_outcome(&m, id, &args, 20000);
                if before.result.is_ok() {
                    check_refines(&before, &after).unwrap_or_else(|e| panic!("{e} start={start:#x} end={end:#x}\n{f}"));
                }
            }
        }
    }

    #[test]
    fn ult_range_loop_normalizes_operand_order_and_branch_polarity() {
        use forge_interp::{check_refines, run_outcome};
        let variants = [
            RANGE_INTRINSIC.replace("more = icmp ult i, end", "more = icmp ugt end, i"),
            RANGE_INTRINSIC.replace(
                "more = icmp ult i, end\n  brif more, block2, block3",
                "exit = icmp uge i, end\n  brif exit, block3, block2",
            ),
        ];
        for src in variants {
            let orig = forge_ir::parse::parse_module(&src).unwrap();
            let (m, changed) = unroll_named(&orig, "range", true);
            assert!(changed, "equivalent range test shape should unroll:\n{src}");
            let id = m.decls.func_by_name("range").unwrap();
            let f = m.body(id).unwrap();
            let calls = f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Call { .. })).count();
            assert!(calls >= 4, "{calls} calls:\n{f}");
            for start in 0u64..5 {
                for end in 0u64..9 {
                    let args = [Val::u64(start), Val::u64(end)];
                    let before = run_outcome(&orig, orig.decls.func_by_name("range").unwrap(), &args, 20000);
                    assert!(before.result.is_ok());
                    let after = run_outcome(&m, id, &args, 20000);
                    check_refines(&before, &after).unwrap_or_else(|e| panic!("{e} start={start} end={end}\n{f}"));
                }
            }
        }
    }

    #[test]
    fn ult_range_loop_remaps_varying_intrinsic_args_and_results() {
        use forge_interp::{check_refines, run_outcome};
        let src = r#"
decl @__forge_x86_bextr_64(i64, i64) -> i64 import
func @range(i64, i64) -> i64 export target_features "avx2" {
block0(start: i64, end: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  jump block1(start, zero)
block1(i: i64, acc: i64):
  more = icmp ult i, end
  brif more, block2, block3
block2:
  r = call @__forge_x86_bextr_64(i, one)
  i1 = iadd i, one
  acc2 = iadd acc, r
  jump block1(i1, acc2)
block3:
  return acc
}
"#;
        let orig = forge_ir::parse::parse_module(src).unwrap();
        let (m, changed) = unroll_named(&orig, "range", true);
        assert!(changed);
        let id = m.decls.func_by_name("range").unwrap();
        let f = m.body(id).unwrap();
        let calls = f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Call { .. })).count();
        assert!(calls >= 4, "{calls} calls:\n{f}");
        for start in 0u64..4 {
            for end in 0u64..8 {
                let args = [Val::u64(start), Val::u64(end)];
                let before = run_outcome(&orig, orig.decls.func_by_name("range").unwrap(), &args, 20000);
                assert!(before.result.is_ok(), "start={start} end={end}: {before:?}");
                let after = run_outcome(&m, id, &args, 20000);
                check_refines(&before, &after).unwrap_or_else(|e| panic!("{e} start={start} end={end}\n{f}"));
            }
        }
    }

    #[test]
    fn ult_range_loop_constant_aligned_start_uses_ult_limit_guard() {
        use forge_interp::{check_refines, run_outcome};
        let src = RANGE_INTRINSIC
            .replace("@range(i64, i64) -> i64", "@range(i64) -> i64")
            .replace("block0(start: i64, end: i64):", "block0(end: i64):")
            .replace("jump block1(start, zero)", "jump block1(zero, zero)");
        // The start is zero; keep an explicit `start` name out of the signature.
        let orig = forge_ir::parse::parse_module(&src).unwrap();
        let (m, changed) = unroll_named(&orig, "range", true);
        assert!(changed);
        let id = m.decls.func_by_name("range").unwrap();
        let f = m.body(id).unwrap();
        let ir = forge_ir::print::function_to_string(f, Some(&m.decls));
        assert!(
            ir.contains("band") && !ir.contains("isub") && !ir.contains("icmp uge"),
            "expected aligned-limit guard without fallback subtract:\n{ir}"
        );
        for end in [0u64, 1, 2, 3, 4, 5, 7, 8, 9, 31, 32] {
            let args = [Val::u64(end)];
            let before = run_outcome(&orig, orig.decls.func_by_name("range").unwrap(), &args, 20000);
            assert!(before.result.is_ok());
            let after = run_outcome(&m, id, &args, 20000);
            check_refines(&before, &after).unwrap_or_else(|e| panic!("{e} end={end}\n{f}"));
        }
    }

    #[test]
    fn ult_range_loop_gates_and_rejects_invalid_shapes() {
        let orig = forge_ir::parse::parse_module(RANGE_INTRINSIC).unwrap();
        assert!(!unroll_named(&orig, "range", false).1, "non-x86 must not accept x86 intrinsic call");
        // Wave 32C: plain scalar `Ult` loop with a candidate reduction / compact simple body
        // now unrolls on x86-64 and AArch64 (`!ptr_32`), but stays gated off on wasm32 (`ptr_32`).
        let plain = RANGE_INTRINSIC.replace("  r = call @__forge_x86_vpmovzxbd_256(vx)\n", "");
        let plain = forge_ir::parse::parse_module(&plain).unwrap();
        assert!(unroll_named(&plain, "range", true).1, "scalar range reduction loop unrolls on x86-64");
        assert!(unroll_named(&plain, "range", false).1, "scalar range reduction loop unrolls on AArch64");
        {
            let mut wasm_plain = plain.clone();
            wasm_plain.decls.x86_64 = false;
            wasm_plain.decls.ptr_32 = true;
            let id = wasm_plain.decls.func_by_name("range").unwrap();
            let cx = PassCtx { decls: &wasm_plain.decls, level: crate::OptLevel::O3, attrs: None };
            assert!(!run(wasm_plain.bodies[id.index()].as_mut().unwrap(), &cx), "ptr_32 must not take Ult range path");
        }
        // Reverse inequality is not the `iv < end` stay test.
        let reverse = RANGE_INTRINSIC.replace("icmp ult i, end", "icmp ugt i, end");
        let reverse = forge_ir::parse::parse_module(&reverse).unwrap();
        assert!(!unroll_named(&reverse, "range", true).1, "reverse inequality must not unroll as range");
        // Descending step is rejected for range loops.
        let down = RANGE_INTRINSIC
            .replace("  one = iconst.i64 1\n", "  one = iconst.i64 1\n  minus_one = iconst.i64 -1\n")
            .replace("i1 = iadd i, one", "i1 = iadd i, minus_one");
        let down = forge_ir::parse::parse_module(&down).unwrap();
        assert!(!unroll_named(&down, "range", true).1, "descending step must not take `iv < end` path");
        // Non-pure calls remain rejected.
        let bad_call = RANGE_INTRINSIC.replace(
            "decl @__forge_x86_vpmovzxbd_256(v128) -> v256 import",
            "decl @__forge_x86_vpmovzxbd_256(v128) -> v256 import\ndecl @foo(v128) -> v256 import",
        ).replace("r = call @__forge_x86_vpmovzxbd_256(vx)", "r = call @foo(vx)");
        let bad_call = forge_ir::parse::parse_module(&bad_call).unwrap();
        assert!(!unroll_named(&bad_call, "range", true).1, "non-pure call must not unroll");
        // Zero step is rejected.
        let zero_step = RANGE_INTRINSIC.replace("one = iconst.i64 1", "one = iconst.i64 0");
        let zero_step = forge_ir::parse::parse_module(&zero_step).unwrap();
        assert!(!unroll_named(&zero_step, "range", true).1, "zero step must not unroll");
        // Cold loops, volatile accesses and other side effects stay rejected.
        let cold = RANGE_INTRINSIC.replace("block1(i: i64, acc: i64):", "block1(i: i64, acc: i64): cold");
        let cold = forge_ir::parse::parse_module(&cold).unwrap();
        assert!(!unroll_named(&cold, "range", true).1, "cold loop must not unroll");
        let volatile = RANGE_INTRINSIC.replace(
            "  r = call @__forge_x86_vpmovzxbd_256(vx)\n",
            "  r = call @__forge_x86_vpmovzxbd_256(vx)\n  vol = load.i64 volatile acc\n",
        );
        let volatile = forge_ir::parse::parse_module(&volatile).unwrap();
        assert!(!unroll_named(&volatile, "range", true).1, "volatile loop must not unroll");
        // A local function named like an intrinsic is not an imported pure op.
        let mut local_named = orig.clone();
        let id0 = local_named.decls.func_by_name("range").unwrap();
        let callee = local_named.bodies[id0.index()]
            .as_ref()
            .unwrap()
            .layout_insts()
            .find_map(|(_, i)| match *local_named.bodies[id0.index()].as_ref().unwrap().inst(i) {
                InstData::Call { callee, .. } => Some(callee),
                _ => None,
            })
            .unwrap();
        local_named.decls.funcs[callee.index()].linkage = Linkage::Local;
        assert!(!unroll_named(&local_named, "range", true).1, "local same-name callee must not count as intrinsic");
    }

    #[test]
    fn ult_range_unroll_refines_across_widths_and_steps() {
        use forge_interp::{check_refines, run_outcome};
        let range_ir = |ty: &str, step: u64| {
            let ret = if ty == "i64" { "return acc".to_string() } else { "out = uext.i64 acc\n  return out".to_string() };
            format!(
                r#"
decl @__forge_x86_vpmovzxbd_256(v128) -> v256 import
func @range({ty}, {ty}) -> i64 export target_features "avx2" {{
block0(start: {ty}, end: {ty}):
  zero = iconst.{ty} 0
  step = iconst.{ty} {step}
  x = fconst.f64 0x3ff0000000000000
  vx = splat.f64x2 x
  jump block1(start, zero)
block1(i: {ty}, acc: {ty}):
  more = icmp ult i, end
  brif more, block2, block3
block2:
  r = call @__forge_x86_vpmovzxbd_256(vx)
  i1 = iadd i, step
  acc2 = iadd acc, i
  jump block1(i1, acc2)
block3:
  {ret}
}}
"#
            )
        };
        for ty in ["i8", "i32", "i64"] {
            for step in [1u64, 2, 3, 4] {
                let orig = forge_ir::parse::parse_module(&range_ir(ty, step)).unwrap();
                let (m, changed) = unroll_named(&orig, "range", true);
                assert!(changed, "{ty} step={step}");
                let id = m.decls.func_by_name("range").unwrap();
                let oid = orig.decls.func_by_name("range").unwrap();
                for &start in &[0u64, 1, 2, 5, 11] {
                    for &end in &[0u64, 1, 2, 3, 4, 5, 7, 8, 12, 17] {
                        let val = |x: u64| Val::new(Type::from_name(ty).unwrap(), x as u128);
                        let args = [val(start), val(end)];
                        let before = run_outcome(&orig, oid, &args, 50000);
                        assert!(before.result.is_ok(), "{ty} step={step} start={start} end={end}: {before:?}");
                        let after = run_outcome(&m, id, &args, 50000);
                        check_refines(&before, &after).unwrap_or_else(|e| panic!("{ty} step={step} start={start} end={end}: {e}"));
                    }
                }
            }
        }
    }

    #[test]
    fn ult_self_loops_remain_rejected() {
        let src = r#"
decl @__forge_x86_vpmovzxbd_256(v128) -> v256 import
func @range(i64, i64) -> i64 export target_features "avx2" {
block0(end: i64, value: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  x = fconst.f64 0x3ff0000000000000
  vx = splat.f64x2 x
  jump block1(zero, zero)
block1(i: i64, acc: i64):
  r = call @__forge_x86_vpmovzxbd_256(vx)
  i1 = iadd i, one
  acc2 = iadd acc, i1
  more = icmp ult i1, end
  brif more, block1(i1, acc2), block2
block2:
  return acc2
}
"#;
        let orig = forge_ir::parse::parse_module(src).unwrap();
        assert!(!unroll_named(&orig, "range", true).1, "bottom-tested ult self-loop is deferred");
    }

    #[test]
    fn ult_tiny_zero_start_scalar_loop_unrolls_and_refines() {
        use forge_interp::{check_refines, run_outcome};
        let src = r#"
func @tiny(i64, i64) -> i64 export {
block0(k: i64, end: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  jump block1(zero, zero)
block1(i: i64, acc: i64):
  more = icmp ult i, end
  brif more, block2, block3
block2:
  x = bxor i, k
  acc2 = iadd acc, x
  i2 = iadd i, one
  jump block1(i2, acc2)
block3:
  return acc
}
"#;
        let orig = forge_ir::parse::parse_module(src).unwrap();
        let (m, changed) = unroll_named(&orig, "tiny", true);
        assert!(changed, "tiny zero-start unit-step scalar ult loop should unroll on x86-64");
        assert!(unroll_named(&orig, "tiny", false).1, "Wave 32C: AArch64 also takes Ult range path");
        let oid = orig.decls.func_by_name("tiny").unwrap();
        let id = m.decls.func_by_name("tiny").unwrap();
        for end in [0u64, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17] {
            let args = [Val::u64(0x1234_5678), Val::u64(end)];
            check_refines(&run_outcome(&orig, oid, &args, 20_000), &run_outcome(&m, id, &args, 20_000))
                .unwrap_or_else(|e| panic!("end={end}: {e}"));
        }
        // Negative gate: a division without reduction disables the simple scalar ult path.
        let with_div = r#"
func @divloop(i64, i64, i64) -> i64 export {
block0(k: i64, end: i64, p: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  jump block1(zero)
block1(i: i64):
  more = icmp ult i, end
  brif more, block2, block3
block2:
  q = udiv i, k
  store q, p
  i2 = iadd i, one
  jump block1(i2)
block3:
  return end
}
"#;
        let m_div = forge_ir::parse::parse_module(with_div).unwrap();
        assert!(!unroll_named(&m_div, "divloop", true).1, "loop with udiv and no reduction must not take Ult path");
    }

    #[test]
    fn wave32_all9_int_reductions_and_fadd_rejection() {
        use forge_interp::{check_refines, run_outcome};
        let ops = [
            ("iadd", "0"),
            ("imul", "1"),
            ("bxor", "0"),
            ("band", "-1"),
            ("bor", "0"),
            ("umin", "-1"),
            ("umax", "0"),
            ("smin", "9223372036854775807"),
            ("smax", "-9223372036854775808"),
        ];
        for (op_name, init_val) in ops {
            let src = format!(
                r#"
func @red_{op_name}(i64, i64, i64) -> i64 export {{
block0(start: i64, end: i64, seed: i64):
  init = iconst.i64 {init_val}
  one = iconst.i64 1
  c3 = iconst.i64 3
  c7 = iconst.i64 7
  jump block1(start, init)
block1(i: i64, acc: i64):
  more = icmp ult i, end
  brif more, block2, block3
block2:
  t = imul i, c3
  v = bxor t, seed
  v2 = iadd v, c7
  acc2 = {op_name} acc, v2
  i2 = iadd i, one
  jump block1(i2, acc2)
block3:
  return acc
}}
"#
            );
            let orig = forge_ir::parse::parse_module(&src).unwrap();
            let fname = format!("red_{op_name}");
            let (opt, changed) = unroll_named(&orig, &fname, true);
            assert!(changed, "{op_name} Ult reduction must unroll");
            let f_opt = opt.body(opt.decls.func_by_name(&fname).unwrap()).unwrap();
            // Split multi-accumulator header `D` has 2 (i, acc0) + 3 (acc1, acc2, acc3) = 5 params!
            assert!(
                f_opt.layout.iter().any(|&b| f_opt.block_params(b).len() == 5),
                "{op_name} must split into 4 partial accumulators:\n{}",
                forge_ir::print::function_to_string(f_opt, Some(&opt.decls))
            );
            let oid = orig.decls.func_by_name(&fname).unwrap();
            let id = opt.decls.func_by_name(&fname).unwrap();
            for &(start, end, seed) in &[
                (0u64, 0u64, 0x55aa_1234_5678_9abcu64),
                (0, 1, 0xdead_beef_cafe_babe),
                (0, 2, 0x8000_0000_0000_0001),
                (0, 3, 0x7fff_ffff_ffff_ffff),
                (0, 4, 0x1234_5678_9abc_def0),
                (0, 5, 0xffff_ffff_ffff_fff0),
                (0, 7, 0x0123_4567_89ab_cdef),
                (0, 8, 0x8000_0000_0000_0000),
                (0, 9, 0xfeed_face_dead_beef),
                (3, 16, 0x00ff_00ff_00ff_00ff),
                (5, 2, 0x1111_2222_3333_4444),
            ] {
                let args = [Val::u64(start), Val::u64(end), Val::u64(seed)];
                check_refines(&run_outcome(&orig, oid, &args, 50_000), &run_outcome(&opt, id, &args, 50_000))
                    .unwrap_or_else(|e| panic!("{op_name} start={start} end={end}: {e}"));
            }
        }

        // Negative test (`fadd_multi_acc_unsound_counterexample`):
        // `fadd` MUST NOT be split into 4 partial accumulators, preserving exact
        // IEEE-754 left-fold order at the 2^24 ULP boundary!
        let fadd_src = r#"
data @fvals local rodata align 4 = "\00\00\80\4b\00\00\80\cb\00\00\80\3f\00\00\00\00"
func @fadd_sum(i64, i64) -> f32 export {
block0(p: i64, n: i64):
  z = iconst.i64 0
  one = iconst.i64 1
  sh = iconst.i64 2
  fz = fconst.f32 0x0
  jump block1(z, fz)
block1(i: i64, acc: f32):
  more = icmp ne i, n
  brif more, block2, block3
block2:
  off = ishl i, sh
  addr = iadd p, off
  x = load.f32 notrap addr
  acc2 = fadd acc, x
  i2 = iadd i, one
  jump block1(i2, acc2)
block3:
  return acc
}
func @drive() -> f32 export {
block0:
  p = symbol_addr @fvals
  n = iconst.i64 4
  r = call @fadd_sum(p, n)
  return r
}
"#;
        let orig = forge_ir::parse::parse_module(fadd_src).unwrap();
        let (opt, changed) = unroll_named(&orig, "fadd_sum", true);
        assert!(changed, "fadd ne loop still unrolls sequentially");
        let f_opt = opt.body(opt.decls.func_by_name("fadd_sum").unwrap()).unwrap();
        // `fadd` MUST NOT get 4 partial accumulators (header D keeps 2 params: i, acc).
        assert!(
            f_opt.layout.iter().all(|&b| f_opt.block_params(b).len() <= 2),
            "fadd must NEVER be split into multi-accumulators:\n{}",
            forge_ir::print::function_to_string(f_opt, Some(&opt.decls))
        );
        let did = orig.decls.func_by_name("drive").unwrap();
        let before = run_outcome(&orig, did, &[], 50_000);
        let after = run_outcome(&opt, did, &[], 50_000);
        check_refines(&before, &after).unwrap();
        assert_eq!(after.result, Ok(vec![Val::f32(1.0)]));
    }

}
