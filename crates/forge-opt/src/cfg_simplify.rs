//! CFG simplification.
//!
//! * folds `brif`/`switch` on constants, `brif` with identical targets,
//!   and small switches testing a range or two labels differing in one bit;
//! * drops impossible and default-equivalent switch cases;
//! * removes unreachable blocks;
//! * threads edges through empty forwarding blocks (`block: jump other(args)`);
//! * duplicates tiny `return`/`trap`-only blocks into their jump predecessors;
//! * merges a block into its single predecessor when that predecessor ends
//!   in an unconditional jump;
//! * removes trivial block parameters (all incoming args are the same value or
//!   the parameter itself).
//!
//! Every step is linear in the function size; the outer loop is bounded.

use forge_ir::*;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::util::*;

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    simplify_inner(f, Some(cx))
}

/// The blocks that cleanup pads (the pads of `invoke .., unwind`) reach
/// without unwinding.
fn cleanup_code(f: &Function) -> Vec<bool> {
    let mut seen = vec![false; f.blocks.len()];
    let mut stack: Vec<Block> = Vec::new();
    for &b in &f.layout {
        if let Some(&t) = f.blocks[b.index()].insts.last()
            && let InstData::Invoke { unwind, catch: false, .. } = f.insts[t.index()]
        {
            stack.push(unwind.block);
        }
    }
    while let Some(b) = stack.pop() {
        if std::mem::replace(&mut seen[b.index()], true) {
            continue;
        }
        let Some(&t) = f.blocks[b.index()].insts.last() else { continue };
        match f.insts[t.index()] {
            InstData::Invoke { normal, .. } => stack.push(normal.block),
            _ => f.for_each_dest(t, |bc| stack.push(bc.block)),
        }
    }
    seen
}

/// A cleanup that ends by resuming into a landing pad of its own function
/// (what inlining leaves of a callee's `_Unwind_Resume` under an invoking
/// call: `call @_Unwind_Resume(e)`, `invoke .., unwind pad`) jumps to what
/// that pad does, with its exception: the pad is `landingpad`, `jump
/// body(..)` (split that way when it is not), and the cleanup ends in
/// `jump body(..)` with `e` in place of the pad's exception. One call, its
/// entry in the call-site table and a trip through the unwinder less per
/// level of inlined cleanups. This also forwards into catch handlers:
/// resuming a caught exception through the unwinder would enter the same
/// cleanup again instead of reaching the handler in this frame.
///
/// With MSVC C++ EH ([`ModuleDecls::msvc_eh`]), a cleanup does not jump
/// into a catch handler: the cleanup runs as a funclet of its own, which
/// ends by resuming, and the CRT then enters the handler's funclet. (The
/// cleanups that inlining puts under a catching call are catch handlers
/// themselves, and still jump, unless that call's pad is a terminate pad.)
///
/// With WebAssembly exception handling
/// ([`WasmFeatures::EXCEPTION_HANDLING`]) no resume under a catching call
/// jumps to its pad. A pad is entered there by the catch clause its code
/// asks for, and a handler may read the address of its exception: that
/// is `catch $__cpp_exception`, which the exceptions of the embedder (a
/// JavaScript `Error`, another tag) go past. A cleanup that continued in
/// such a handler would be entered as it is, and they would skip what the
/// cleanup drops. It keeps its resume instead: `catch_all_ref`, the
/// cleanup, `throw_ref`. A cleanup still jumps into the cleanup it
/// resumes to under a call that does not catch: neither reads the
/// exception, both throw it again.
///
/// A pass of the late pipeline only (`chain_resumes`): a body is judged
/// for inlining with its `_Unwind_Resume` calls. Without them the bodies
/// that hold inlined cleanups look smaller and more of them are copied
/// (carnet's server: +3% of `__text`, where the bench loses 0.4%).
pub fn chain_resumes(f: &mut Function, cx: &PassCtx) -> bool {
    if !cx.decls.unwind {
        return false;
    }
    // (block, the exception it resumes with, the pad)
    let mut sites: SmallVec<[(Block, Value, BlockCall); 8]> = SmallVec::new();
    let mut cleanup: Option<Vec<bool>> = None;
    for &b in &f.layout {
        let insts = f.block_insts(b);
        let n = insts.len();
        if n < 2 {
            continue;
        }
        let InstData::Invoke { unwind, catch, .. } = f.insts[insts[n - 1].index()] else { continue };
        let InstData::Call { callee, args } = f.insts[insts[n - 2].index()] else { continue };
        if cx.decls.func(callee).name != "_Unwind_Resume" {
            continue;
        }
        if catch && cx.decls.msvc_eh && cleanup.get_or_insert_with(|| cleanup_code(f))[b.index()] {
            continue;
        }
        if catch && cx.decls.wasm_features.contains(WasmFeatures::EXCEPTION_HANDLING) {
            continue;
        }
        let &[e] = f.list(args) else { continue };
        let pad = unwind.block;
        if pad == b {
            continue;
        }
        if !f.block_insts(pad).iter().any(|&i| matches!(f.insts[i.index()], InstData::LandingPad)) {
            continue;
        }
        sites.push((b, e, unwind));
    }
    if sites.is_empty() {
        return false;
    }
    let mut split = false;
    for k in 0..sites.len() {
        let (b, e, unwind) = sites[k];
        let pad = unwind.block;
        let lp = *f.block_insts(pad).iter().find(|&&i| matches!(f.inst(i), InstData::LandingPad)).unwrap();
        // Already `landingpad`, `jump body(..)`, the exception used by
        // that jump only (not by what the pad dominates).
        let shaped = match *f.block_insts(pad) {
            [first, j] => {
                let mut vals = f.block_params(pad).to_vec();
                vals.push(f.first_result(lp));
                first == lp && matches!(f.insts[j.index()], InstData::Jump { .. })
                    && !f.layout_insts().any(|(_, i)| {
                        let mut used = false;
                        if i != j {
                            f.for_each_arg(i, |a| used |= vals.contains(&f.resolve(a)));
                        }
                        used
                    })
            }
            _ => false,
        };
        if !shaped {
            // pad: v = landingpad; rest   =>   pad: v2 = landingpad; jump body(v2)
            //                                  body(p): rest, with p for v
            let v = f.first_result(lp);
            // Scheduling can put instructions before the landingpad.
            // They belong to the shared body too, and its old parameters
            // must remain available when a resume bypasses the pad.
            let rest: Vec<Inst> = f.block_insts(pad).iter().copied().filter(|&i| i != lp).collect();
            let body = f.create_block();
            f.blocks[body.index()].cold = true;
            let params = std::mem::take(&mut f.blocks[pad.index()].params);
            let mut args = SmallVec::<[Value; 8]>::new();
            for (k, &pv) in params.iter().enumerate() {
                f.values[pv.index()].def = ValueDef::Param(body, k as u16);
                args.push(f.append_block_param(pad, f.value_type(pv)));
            }
            f.blocks[body.index()].params = params;
            let ptr_ty = f.ptr_ty();
            let p = f.append_block_param(body, ptr_ty);
            f.blocks[body.index()].insts = rest.into_iter().collect();
            f.replace_uses(v, p);
            let nlp = f.make_inst(InstData::LandingPad, &[ptr_ty]);
            let nv = f.first_result(nlp);
            args.push(nv);
            let dest = f.block_call(body, &args);
            let j = f.make_inst(InstData::Jump { dest }, &[]);
            f.blocks[pad.index()].insts = [nlp, j].into_iter().collect();
            let at = f.layout.iter().position(|&x| x == pad).unwrap();
            f.layout.insert(at + 1, body);
            split = true;
            // A pad that resumes into another one: its resume moved.
            for s in sites[k + 1..].iter_mut().filter(|s| s.0 == pad) {
                s.0 = body;
            }
        }
        let &[lp, j] = f.block_insts(pad) else { unreachable!() };
        let InstData::Jump { dest } = f.insts[j.index()] else { unreachable!() };
        let v = f.first_result(lp);
        let e = f.resolve(e);
        let args: SmallVec<[Value; 8]> = f.list(dest.args).iter().map(|&a| {
            let a = f.resolve(a);
            if a == v {
                e
            } else if let Some(k) = f.block_params(pad).iter().position(|&p| p == a) {
                f.resolve(f.list(unwind.args)[k])
            } else {
                a
            }
        }).collect();
        let dest = f.block_call(dest.block, &args);
        let jump = f.make_inst(InstData::Jump { dest }, &[]);
        let insts = &mut f.blocks[b.index()].insts;
        insts.truncate(insts.len() - 2);
        insts.push(jump);
        // Still cleanup code, as the call of `_Unwind_Resume` (cold) said.
        f.blocks[b.index()].cold = true;
    }
    if split {
        crate::util::resolve_aliases(f);
    }
    true
}

/// An `invoke` whose call cannot unwind is a jump to its normal edge, and
/// so is one whose landing pad only resumes (the cleanup it led to is
/// gone: what it dropped was moved out, forwarded or never built). The
/// unwinder then goes through the frame as it does for a plain call.
pub fn simplify_invokes(f: &mut Function, cx: &PassCtx) -> bool {
    let mut changed = false;
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        let Some(t) = f.terminator(b) else { continue };
        let InstData::Invoke { normal, unwind, catch } = f.insts[t.index()] else { continue };
        if f.invoking_call(b).is_some_and(|c| !cx.call_may_unwind(f, c)) || (!catch && only_resumes(f, cx.decls, unwind.block)) {
            f.insts[t.index()] = InstData::Jump { dest: normal };
            changed = true;
        }
    }
    changed
}

/// Is `pad` a landing pad that does nothing but resume the unwinding with
/// the exception it got: `landingpad`, `call @_Unwind_Resume(it)`, `trap`,
/// the last two possibly in a block of their own that it jumps to?
fn only_resumes(f: &Function, decls: &ModuleDecls, pad: Block) -> bool {
    let resume_of = |i: Inst| match *f.inst(i) {
        InstData::Call { callee, args } if decls.func(callee).name == "_Unwind_Resume" => match f.list(args) {
            &[e] => Some(f.resolve(e)),
            _ => None,
        },
        _ => None,
    };
    let is_trap = |i: Inst| matches!(f.inst(i), InstData::Trap { .. });
    let insts = f.block_insts(pad);
    let Some(&first) = insts.first() else { return false };
    if !matches!(f.inst(first), InstData::LandingPad) {
        return false;
    }
    let exc = f.resolve(f.first_result(first));
    match *insts {
        [_, call, trap] => resume_of(call) == Some(exc) && is_trap(trap),
        [_, jump] => {
            let InstData::Jump { dest } = *f.inst(jump) else { return false };
            let &[call, trap] = f.block_insts(dest.block) else { return false };
            let Some(e) = resume_of(call) else { return false };
            if !is_trap(trap) {
                return false;
            }
            // The exception of this pad, directly or as the argument of
            // the block's parameter.
            e == exc
                || f.block_params(dest.block).iter().position(|&p| p == e).is_some_and(|k| f.list(dest.args).get(k).is_some_and(|&a| f.resolve(a) == exc))
        }
        _ => false,
    }
}

pub fn simplify(f: &mut Function) -> bool {
    simplify_inner(f, None)
}

fn simplify_inner(f: &mut Function, cx: Option<&PassCtx>) -> bool {
    let mut changed = false;
    let mut alias_bloom = 0u64;
    let mut round_changed = false;
    for round in 0..6 {
        let fb = fold_branches_inner(f, if round == 0 { cx } else { None });
        round_changed = fb | thread_and_merge(f, &mut alias_bloom);
        if !round_changed {
            break;
        }
        changed = true;
    }
    if remove_trivial_params_bloom(f, &mut alias_bloom) {
        changed = true;
    }
    if let Some(cx) = cx
        && canonicalize_zero_only_params(f, cx)
    {
        changed = true;
        if remove_trivial_params_bloom(f, &mut alias_bloom) {
            changed = true;
        }
    }
    if split_packed_i64_params(f) {
        changed = true;
        remove_trivial_params_bloom(f, &mut alias_bloom);
    }
    // At the iteration limit the last round may have stranded blocks.
    if round_changed {
        remove_unreachable_blocks(f);
    }
    if alias_bloom != 0 {
        crate::util::resolve_aliases_bloom(f, alias_bloom);
    }
    changed
}

fn same_args(f: &Function, a: &BlockCall, b: &BlockCall) -> bool {
    a.block == b.block && {
        let (x, y) = (f.list(a.args), f.list(b.args));
        x.len() == y.len() && x.iter().zip(y).all(|(&p, &q)| f.resolve(p) == f.resolve(q))
    }
}

/// The outcome of a constant or comparison of two constants (one possibly
/// truncated): combines `iconst_of` and `const_icmp` in one value lookup.
#[inline]
fn const_brif_cond(f: &Function, cond: Value) -> Option<bool> {
    let v = f.resolve(cond);
    let d = f.value_inst_data(v)?;
    match *d {
        InstData::Iconst { ty, imm } => Some(mask(ty, imm as u64 as u128) != 0),
        InstData::Icmp { cc, args } => {
            let int = |v: Value| match *f.value_inst_data(v)? {
                InstData::Unary { op: UnaryOp::Trunc, ty, arg } => iconst_of(f, arg).map(|(_, c)| (ty, mask(ty, c))),
                _ => iconst_of(f, v),
            };
            let (ty, a) = int(args[0])?;
            let (_, b) = int(args[1])?;
            Some(crate::fold::icmp(cc, ty, a, b))
        }
        _ => None,
    }
}

/// Rust's unsigned `div_ceil`: if x % d != 0 { x / d + 1 } else { x / d }.
/// Fold the triangle before strength reduction hides the matching division
/// and remainder. The biased dividend must fit even for the largest input.
fn fold_div_ceil(f: &mut Function, b: Block, cond: Value, inc: BlockCall, join: BlockCall) -> Option<BlockCall> {
    let &[q] = f.list(join.args) else { return None };
    let &InstData::Binary { op: BinaryOp::Udiv, args: [x, divisor] } = f.value_inst_data(q)? else { return None };
    let &InstData::Icmp { cc: IntCC::Ugt | IntCC::Ne, args: [r, zero] } = f.value_inst_data(cond)? else { return None };
    let &InstData::Binary { op: BinaryOp::Urem, args: [y, modulus] } = f.value_inst_data(r)? else { return None };
    let (ty, d) = iconst_of(f, divisor)?;
    if x != y || d <= 1 || ty.bits() > 64 || iconst_of(f, modulus)? != (ty, d) || iconst_of(f, zero)? != (ty, 0) {
        return None;
    }
    // Bypass only a pure increment, never an intervening side effect.
    let &[one, add, jump] = f.block_insts(inc.block) else { return None };
    let InstData::Jump { dest } = *f.inst(jump) else { return None };
    let InstData::Binary { op: BinaryOp::Iadd, args } = *f.inst(add) else { return None };
    if dest.block != join.block || f.list(dest.args) != [f.first_result(add)]
        || !matches!(f.inst(one), InstData::Iconst { imm: 1, .. }) || args != [q, f.first_result(one)]
        || crate::instcombine::umax_of(f, x, 0) > mask(ty, u128::MAX) - (d - 1)
    {
        return None;
    }
    let (imm, bias) = make_const(f, ty, d - 1)?;
    let (plus, biased) = make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [x, bias] }, ty);
    let (div, result) = make1(f, InstData::Binary { op: BinaryOp::Udiv, args: [biased, divisor] }, ty);
    let insts = &mut f.blocks[b.index()].insts;
    let term = insts.pop().unwrap();
    insts.extend([imm, plus, div, term]);
    Some(f.block_call(join.block, &[result]))
}

/// Test a set of case labels that all share one target with a single
/// comparison: a single key, an arbitrary contiguous range `[lo..=hi]`,
/// a `2^k`-element affine bitmask subspace `(x & !diff) == and_all`, or
/// a 1-bit-flipped dual contiguous range `[lo..=hi] ∪ [lo|bit ..= hi|bit]`
/// (`((x & !bit) - lo) <=u (hi - lo)`, e.g. ASCII `b'A'..=b'Z' | b'a'..=b'z'`).
fn small_switch(f: &mut Function, b: Block, t: Inst, arg: Value, table: SwitchRef) -> bool {
    let sw = &f.switches[table.index()];
    if sw.cases.is_empty() {
        return false;
    }
    let hit = sw.cases[0].1;
    if !sw.cases[1..].iter().all(|(_, bc)| same_args(f, bc, &hit)) {
        return false;
    }
    let default = sw.default;
    let ty = f.value_type(arg);
    let ty_mask = ty.mask();
    let mut keys: SmallVec<[u64; 8]> = sw.cases.iter().map(|&(v, _)| v).collect();
    keys.sort_unstable();
    keys.dedup();
    let lo = keys[0];
    let hi = *keys.last().unwrap();

    // Up to two pre-comparison ops: optional bit-clear mask, optional base subtraction.
    let (mask_imm, sub_imm, cc, limit) = if keys.len() == 1 {
        (None, None, IntCC::Eq, lo)
    } else if (hi - lo) == (keys.len() as u64 - 1) {
        // (a) Arbitrary contiguous range `[lo..=hi]`.
        if lo == 0 {
            (None, None, IntCC::Ule, hi)
        } else if hi == ty_mask {
            (None, None, IntCC::Uge, lo)
        } else {
            (None, Some(lo), IntCC::Ule, hi - lo)
        }
    } else {
        let or_all = keys.iter().fold(0u64, |acc, &k| acc | k);
        let and_all = keys.iter().fold(u64::MAX, |acc, &k| acc & k);
        let diff = or_all ^ and_all;
        if diff.count_ones() < 64 && (keys.len() as u64) == (1u64 << diff.count_ones()) {
            // (b) `2^k`-element affine bitmask subspace: `(x & !diff) == and_all`.
            (Some((!diff) & ty_mask), None, IntCC::Eq, and_all)
        } else if keys.len() >= 4 && keys.len().is_multiple_of(2) {
            // (c) 1-bit-flipped dual contiguous range `[lo..=hi] ∪ [lo|bit ..= hi|bit]`.
            let m = keys.len() / 2;
            let (lo1, hi1) = (keys[0], keys[m - 1]);
            let (lo2, hi2) = (keys[m], keys[2 * m - 1]);
            let bit = lo1 ^ lo2;
            if (hi1 - lo1) == (m as u64 - 1)
                && (hi2 - lo2) == (m as u64 - 1)
                && bit.is_power_of_two()
                && (lo1 & bit) == 0
                && (hi1 & bit) == 0
                && lo2 == (lo1 | bit)
                && hi2 == (hi1 | bit)
                && (hi1 - lo1) < bit
            {
                (Some((!bit) & ty_mask), (lo1 != 0).then_some(lo1), IntCC::Ule, hi1 - lo1)
            } else {
                return false;
            }
        } else {
            return false;
        }
    };
    // Switch selectors are at most 64 bits, so every immediate fits.
    let mut x = arg;
    let mut new_insts: SmallVec<[Inst; 6]> = SmallVec::new();
    if let Some(m) = mask_imm {
        let (ki, k) = make_const(f, ty, m as u128).unwrap();
        let (i, nx) = make1(f, InstData::Binary { op: BinaryOp::Band, args: [x, k] }, ty);
        new_insts.extend([ki, i]);
        x = nx;
    }
    if let Some(s) = sub_imm {
        let (ki, k) = make_const(f, ty, s as u128).unwrap();
        let (i, nx) = make1(f, InstData::Binary { op: BinaryOp::Isub, args: [x, k] }, ty);
        new_insts.extend([ki, i]);
        x = nx;
    }
    let (ki, k) = make_const(f, ty, limit as u128).unwrap();
    let (cmp, cond) = make1(f, InstData::Icmp { cc, args: [x, k] }, Type::I8);
    new_insts.extend([ki, cmp]);
    let at = f.block_insts(b).len() - 1;
    f.blocks[b.index()].insts.splice(at..at, new_insts);
    f.insts[t.index()] = InstData::Brif { cond, then_dest: hit, else_dest: default };
    true
}

/// Replaces switch `t` (ending `b`) with `brif (arg op imm) cc limit, hit, miss`.
#[allow(clippy::too_many_arguments)]
fn range_brif(
    f: &mut Function,
    b: Block,
    t: Inst,
    arg: Value,
    adjust: Option<(BinaryOp, u64)>,
    cc: IntCC,
    limit: u64,
    hit: BlockCall,
    default: BlockCall,
) {
    let ty = f.value_type(arg);
    // Switch selectors are at most 64 bits, so every immediate fits.
    let at = f.block_insts(b).len() - 1;
    let x = if let Some((op, imm)) = adjust {
        let (ki, k) = make_const(f, ty, imm as u128).unwrap();
        let (i, x) = make1(f, InstData::Binary { op, args: [arg, k] }, ty);
        f.blocks[b.index()].insts.splice(at..at, [ki, i]);
        x
    } else {
        arg
    };
    let (ki, k) = make_const(f, ty, limit as u128).unwrap();
    let (cmp, cond) = make1(f, InstData::Icmp { cc, args: [x, k] }, Type::I8);
    let at = f.block_insts(b).len() - 1;
    f.blocks[b.index()].insts.splice(at..at, [ki, cmp]);
    f.insts[t.index()] = InstData::Brif { cond, then_dest: hit, else_dest: default };
}

fn arm_merge_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FORGE_NO_ARM_MERGE").is_none())
}

/// Instructions an arm may have for [`equal_arms`] to compare it.
const MAX_ARM_INSTS: usize = 8;

/// Edges to `a` and to `b` do the same thing: the two blocks have no
/// parameters and the same instructions on the same outside operands, and
/// leave the same way (with the same values). Rust lowers a `match` arm
/// per variant, so `TypeData::A(d) | TypeData::B(d) | TypeData::C(d) => d`
/// (each variant's payload as one shared base type) is one block per
/// variant, each computing the same reference.
///
/// Sending an edge to `a` instead of `b` is sound when neither block's
/// values are used outside it ([`ArmFacts::redirect_ok`]): the outside
/// operands of `b` are defined above `b`, so they are available where the
/// edge leaves, and run at the same point both blocks read the same memory.
/// A value used outside its block would keep the result of an earlier
/// visit through the edge to `b`, and run `a` again through the one to `a`.
#[inline]
fn equal_arms(f: &Function, a: BlockCall, b: BlockCall) -> bool {
    if a.block == b.block {
        return same_args(f, &a, &b);
    }
    // Every branch of the function comes here: most fail these tests.
    if !a.args.is_empty() || !b.args.is_empty() {
        return false;
    }
    let (ba, bb) = (&f.blocks[a.block.index()], &f.blocks[b.block.index()]);
    ba.insts.len() == bb.insts.len()
        && ba.insts.len() <= MAX_ARM_INSTS
        && ba.params.is_empty()
        && bb.params.is_empty()
        && equal_insts(f, a.block, b.block)
}

/// [`equal_arms`] for two blocks of as many instructions.
fn equal_insts(f: &Function, a: Block, b: Block) -> bool {
    let (ia, ib) = (f.block_insts(a), f.block_insts(b));
    if ia.is_empty() {
        return false;
    }
    // Most blocks already differ in how they leave.
    match (f.inst(ia[ia.len() - 1]), f.inst(ib[ib.len() - 1])) {
        (InstData::Jump { dest: p }, InstData::Jump { dest: q }) if p.block == q.block => {}
        (InstData::Return { .. }, InstData::Return { .. }) | (InstData::Trap { .. }, InstData::Trap { .. }) => {}
        _ => return false,
    }
    // `b`'s results -> `a`'s.
    let mut map: SmallVec<[(Value, Value); 8]> = SmallVec::new();
    let same = |map: &SmallVec<[(Value, Value); 8]>, x: Value, y: Value| {
        let (x, y) = (f.resolve(x), f.resolve(y));
        x == map.iter().find(|p| p.0 == y).map_or(y, |p| p.1)
    };
    let same_list = |map: &SmallVec<[(Value, Value); 8]>, x: &[Value], y: &[Value]| {
        x.len() == y.len() && x.iter().zip(y).all(|(&u, &w)| same(map, u, w))
    };
    let n = ia.len();
    for (k, (&x, &y)) in ia.iter().zip(ib).enumerate() {
        let (dx, dy) = (*f.inst(x), *f.inst(y));
        if k + 1 == n {
            return match (dx, dy) {
                (InstData::Jump { dest: p }, InstData::Jump { dest: q }) => {
                    p.block == q.block
                        && p.block != a
                        && p.block != b
                        && same_list(&map, f.list(p.args), f.list(q.args))
                }
                (InstData::Return { args: p }, InstData::Return { args: q }) => same_list(&map, f.list(p), f.list(q)),
                (InstData::Trap { code: p }, InstData::Trap { code: q }) => p == q,
                _ => false,
            };
        }
        if matches!(
            dx,
            InstData::Call { .. }
                | InstData::CallIndirect { .. }
                | InstData::Invoke { .. }
                | InstData::Switch { .. }
                | InstData::Brif { .. }
                | InstData::Jump { .. }
                | InstData::Return { .. }
                | InstData::Trap { .. }
                | InstData::LandingPad
                | InstData::TlsAddr { .. }
                | InstData::VariadicStart
        ) {
            return false;
        }
        let z = Value::new(0);
        let (mut sx, mut sy) = (dx, dy);
        crate::inline::remap_fixed(&mut sx, |_| z);
        crate::inline::remap_fixed(&mut sy, |_| z);
        if sx != sy || f.num_results(x) != f.num_results(y) || !same_list(&map, &f.inst_args(x), &f.inst_args(y)) {
            return false;
        }
        for (rx, ry) in f.inst_results(x).zip(f.inst_results(y)) {
            if f.value_type(rx) != f.value_type(ry) {
                return false;
            }
            map.push((ry, rx));
        }
    }
    false
}

/// What arm merging needs to know about each block, from one walk over
/// the function: whether it defines a value used in another block, and how
/// many edges enter it.
struct ArmFacts {
    shared: Vec<bool>,
    preds: Vec<u32>,
}

impl ArmFacts {
    fn compute(f: &Function) -> Self {
        let mut home = vec![u32::MAX; f.insts.len()];
        for &b in &f.layout {
            for &i in f.block_insts(b) {
                home[i.index()] = b.index() as u32;
            }
        }
        let mut shared = vec![false; f.blocks.len()];
        let mut preds = vec![0u32; f.blocks.len()];
        for &b in &f.layout {
            for &i in f.block_insts(b) {
                f.for_each_arg(i, |v| {
                    if let ValueDef::Result(d, _) = f.value_def(v) {
                        let h = home[d.index()];
                        if h != u32::MAX && h != b.index() as u32 {
                            shared[h as usize] = true;
                        }
                    }
                });
            }
            if let Some(t) = f.terminator(b) {
                f.for_each_dest(t, |bc| preds[bc.block.index()] += 1);
            }
        }
        ArmFacts { shared, preds }
    }

    /// The `k` edges of one terminator to `b` may go to `a` ([`equal_arms`])
    /// instead: no value of either block is used outside it, both are as
    /// cold, and with a profile the edges are all of `b`'s, so its count
    /// moves to `a` whole.
    fn redirect_ok(&self, f: &Function, a: Block, b: Block, k: u32) -> bool {
        let n = self.preds.len();
        a != b
            && a.index() < n
            && b.index() < n
            && !self.shared[a.index()]
            && !self.shared[b.index()]
            && f.blocks[a.index()].cold == f.blocks[b.index()].cold
            && (f.pgo_block_counts.is_empty() || self.preds[b.index()] == k)
    }

    fn redirect(&mut self, f: &mut Function, a: Block, b: Block, k: u32) {
        self.preds[a.index()] += k;
        self.preds[b.index()] -= k;
        // What `a`'s loads promise about their slices holds on its own path only.
        if !f.ro_slice_loads.is_empty() {
            let insts = f.block_insts(a).to_vec();
            crate::util::drop_ro_slice_loads(f, &insts);
        }
        let counts = &mut f.pgo_block_counts;
        if counts.is_empty() {
            return;
        }
        use crate::pgo::{PGO_COUNT_MAX, PGO_COUNT_UNKNOWN};
        let get = |c: &Vec<u64>, x: Block| c.get(x.index()).copied().unwrap_or(PGO_COUNT_UNKNOWN);
        let (ca, cb) = (get(counts, a), get(counts, b));
        let sum = if ca == PGO_COUNT_UNKNOWN || cb == PGO_COUNT_UNKNOWN { PGO_COUNT_UNKNOWN } else { ca.saturating_add(cb).min(PGO_COUNT_MAX) };
        if counts.len() <= a.index().max(b.index()) {
            counts.resize(a.index().max(b.index()) + 1, PGO_COUNT_UNKNOWN);
        }
        counts[a.index()] = sum;
        counts[b.index()] = 0;
        f.blocks[a.index()].pgo_trust = f.blocks[a.index()].pgo_trust.max(f.blocks[b.index()].pgo_trust);
    }
}

/// [`ArmFacts`] of one [`fold_branches_inner`] walk: computed when first
/// needed. Arm merges keep them up to date, and folds that only drop edges
/// or uses leave them conservative; a fold that adds an edge or a use makes
/// them stale. Stale facts are not recomputed in the same walk, to keep it
/// linear; the next round merges what is left.
enum Facts {
    Unknown,
    Known(ArmFacts),
    Stale,
}

impl Facts {
    fn invalidate(&mut self) {
        if matches!(self, Facts::Known(_)) {
            *self = Facts::Stale;
        }
    }

    fn get(&mut self, f: &Function) -> Option<&mut ArmFacts> {
        if matches!(self, Facts::Unknown) {
            *self = Facts::Known(ArmFacts::compute(f));
        }
        match self {
            Facts::Known(fa) => Some(fa),
            _ => None,
        }
    }
}

/// Cases of a switch whose arms do the same ([`equal_arms`]) go to one of
/// them: to the default when it is one of them (such cases are then
/// dropped), otherwise to the first.
fn merge_equal_arms(f: &mut Function, table: SwitchRef, facts: &mut Facts) -> bool {
    let sw = &f.switches[table.index()];
    let n = sw.cases.len();
    if n > 256 {
        return false;
    }
    let mut reps: SmallVec<[BlockCall; 8]> = smallvec::smallvec![sw.default];
    // Arms sent to a representative.
    let mut moved: SmallVec<[(Block, BlockCall); 8]> = SmallVec::new();
    for ci in 0..n {
        let c = f.switches[table.index()].cases[ci].1;
        if let Some(&(_, r)) = moved.iter().find(|m| m.0 == c.block) {
            f.switches[table.index()].cases[ci].1 = r;
            continue;
        }
        if reps.iter().any(|r| same_args(f, r, &c)) {
            continue;
        }
        if let Some(r) = reps.iter().copied().find(|r| reps.len() <= 32 && equal_arms(f, *r, c))
            && let Some(fa) = facts.get(f)
            && let k = f.switches[table.index()].cases.iter().filter(|x| x.1.block == c.block).count() as u32
            && fa.redirect_ok(f, r.block, c.block, k)
        {
            fa.redirect(f, r.block, c.block, k);
            moved.push((c.block, r));
            f.switches[table.index()].cases[ci].1 = r;
        } else {
            reps.push(c);
        }
    }
    !moved.is_empty()
}

/// A switch whose default is a point the program never reaches (Rust's
/// `match` on an enum discriminant) and whose cases go two places, one of
/// them for a run of consecutive labels, is that range test:
/// `match tag { 4 | 5 | 6 => a, _ => b }` is `tag - 4 <= 2`. A jump table
/// costs a load and an indirect jump; arm merging ([`merge_equal_arms`])
/// leaves many such switches.
///
/// Only after inlining: the edges of a switch say which values the tag has
/// (`3: yes` says it is 3, the trap that it is no other label), and a range
/// test does not. Threading needs that to drop the tests of the same tag
/// that inlining brings together, and a range test also counts less than
/// its switch when the inliner measures the function.
pub fn two_way_switches(f: &mut Function, cx: &PassCtx) -> bool {
    if !cx.decls.unreachable_traps || !arm_merge_enabled() {
        return false;
    }
    let mut changed = false;
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        let Some(t) = f.terminator(b) else { continue };
        if let InstData::Switch { arg, table } = f.insts[t.index()] {
            changed |= two_way_switch(f, b, t, arg, table);
        }
    }
    changed
}

/// [`two_way_switches`] for the switch `t` that ends `b`.
fn two_way_switch(f: &mut Function, b: Block, t: Inst, arg: Value, table: SwitchRef) -> bool {
    let sw = &f.switches[table.index()];
    let d = sw.default;
    if !(d.args.is_empty()
        && matches!(*f.block_insts(d.block), [i] if matches!(*f.inst(i), InstData::Trap { code } if code.0 == 1)))
    {
        return false;
    }
    let Some(&(_, first)) = sw.cases.first() else { return false };
    let ty_mask = f.value_type(arg).mask();
    let mut other: Option<BlockCall> = None;
    let mut ka: SmallVec<[u64; 16]> = SmallVec::new();
    let mut kb: SmallVec<[u64; 16]> = SmallVec::new();
    for &(k, bc) in &sw.cases {
        // The first case of a key wins; out-of-width keys never match.
        if k > ty_mask || ka.contains(&k) || kb.contains(&k) {
            continue;
        }
        if same_args(f, &bc, &first) {
            ka.push(k);
        } else if other.is_none_or(|o| same_args(f, &bc, &o)) {
            other = Some(bc);
            kb.push(k);
        } else {
            return false;
        }
    }
    // One real destination: keep the edge to the trap. `jump_thread` needs
    // it once the callee that builds the tag is inlined; `switch_branches`
    // drops what is left of the test.
    let Some(other) = other else { return false };
    let run = |keys: &mut SmallVec<[u64; 16]>| {
        keys.sort_unstable();
        keys.windows(2).all(|w| w[0] + 1 == w[1]).then(|| (keys[0], *keys.last().unwrap()))
    };
    let (lo, hi, hit, miss) = if let Some((lo, hi)) = run(&mut ka) {
        (lo, hi, first, other)
    } else if let Some((lo, hi)) = run(&mut kb) {
        (lo, hi, other, first)
    } else {
        return false;
    };
    let (adjust, cc, limit) = if lo == 0 {
        (None, IntCC::Ule, hi)
    } else if hi == ty_mask {
        (None, IntCC::Uge, lo)
    } else {
        (Some((BinaryOp::Isub, lo)), IntCC::Ule, hi - lo)
    };
    range_brif(f, b, t, arg, adjust, cc, limit, hit, miss);
    true
}

/// The largest value `v` may hold, from its definition: a mask by a
/// constant, or a zero extension of a narrower value.
fn max_value(f: &Function, v: Value) -> u64 {
    let ty_mask = f.value_type(v).mask();
    match f.value_inst_data(v) {
        Some(&InstData::Binary { op: BinaryOp::Band, args }) => {
            args.iter().filter_map(|&a| iconst_of(f, a)).map(|(_, c)| c as u64 & ty_mask).min().unwrap_or(ty_mask)
        }
        Some(&InstData::Unary { op: UnaryOp::Uext, arg, .. }) => f.value_type(arg).mask() & ty_mask,
        _ => ty_mask,
    }
}

/// Values a switch covers before its default is known to be dead.
const MAX_COVERED: u64 = 1024;

/// A switch whose cases cover every value its selector may hold never
/// takes its default (`match len & 3 { 0 => .., 1 => .., 2 => .., 3 => .. }`
/// keeps a panic there): the edge most cases share becomes the default,
/// and those cases go. One compare less on the way to each arm, and the
/// panic is unreachable.
fn covered_default(f: &mut Function, t: Inst, arg: Value, table: SwitchRef) -> bool {
    let max = max_value(f, arg);
    let sw = &f.switches[table.index()];
    if max >= MAX_COVERED || (sw.cases.len() as u64) <= max {
        return false;
    }
    let mut seen = vec![false; max as usize + 1];
    for &(k, _) in &sw.cases {
        if let Some(s) = seen.get_mut(k as usize) {
            *s = true;
        }
    }
    if !seen.iter().all(|&s| s) {
        return false;
    }
    // The first case of each key decides; the most shared edge wins.
    let mut firsts: SmallVec<[(u64, BlockCall); 8]> = SmallVec::new();
    for &(k, bc) in &sw.cases {
        if k <= max && !firsts.iter().any(|&(o, _)| o == k) {
            firsts.push((k, bc));
        }
    }
    let count = |bc: &BlockCall| firsts.iter().filter(|(_, o)| same_args(f, o, bc)).count();
    let Some(&(_, new_default)) = firsts.iter().max_by_key(|(k, bc)| (count(bc), *k)) else { return false };
    firsts.retain(|(_, bc)| !same_args(f, bc, &new_default));
    let sw = crate::util::switch_mut(f, t);
    sw.cases = firsts.into_iter().collect();
    sw.default = new_default;
    true
}

/// Folds terminators whose outcome is known.
pub fn fold_branches(f: &mut Function) -> bool {
    fold_branches_inner(f, None)
}

fn fold_branches_inner(f: &mut Function, cx: Option<&PassCtx>) -> bool {
    let arms = arm_merge_enabled();
    let mut facts = Facts::Unknown;
    let mut changed = false;
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        let Some(t) = f.terminator(b) else { continue };
        match f.insts[t.index()] {
            InstData::Invoke { normal, unwind, catch } => {
                let fold = match f.invoking_call(b) {
                    None => true,
                    Some(c) => cx.is_some_and(|cx| !cx.call_may_unwind(f, c) || (!catch && only_resumes(f, cx.decls, unwind.block))),
                };
                if fold {
                    f.insts[t.index()] = InstData::Jump { dest: normal };
                    changed = true;
                }
            }
            InstData::Brif { cond, then_dest, else_dest } => {
                if let Some(taken) = const_brif_cond(f, cond) {
                    let dest = if taken { then_dest } else { else_dest };
                    f.insts[t.index()] = InstData::Jump { dest };
                    changed = true;
                } else if same_args(f, &then_dest, &else_dest) {
                    f.insts[t.index()] = InstData::Jump { dest: then_dest };
                    changed = true;
                } else if arms
                    && equal_arms(f, then_dest, else_dest)
                    && let Some(fa) = facts.get(f)
                    && fa.redirect_ok(f, then_dest.block, else_dest.block, 1)
                {
                    fa.redirect(f, then_dest.block, else_dest.block, 1);
                    // Both edges are one jump now.
                    fa.preds[then_dest.block.index()] -= 1;
                    f.insts[t.index()] = InstData::Jump { dest: then_dest };
                    changed = true;
                } else if let Some(dest) = fold_div_ceil(f, b, cond, then_dest, else_dest) {
                    f.insts[t.index()] = InstData::Jump { dest };
                    facts.invalidate();
                    changed = true;
                } else if let Some(cx) = cx
                    && let Some((nz, zero)) = implied_zero_test(f, cx.decls, b, cond, then_dest, else_dest)
                    // Last: the first call walks the whole function.
                    && let Some(fa) = facts.get(f)
                    && fa.preds.get(nz.block.index()) == Some(&1)
                {
                    // The zero edge is one of the comparison's now.
                    fa.preds[zero.index()] -= 1;
                    f.insts[t.index()] = InstData::Jump { dest: nz };
                    if let Some(&c) = f.pgo_block_counts.get(b.index())
                        && let Some(n) = f.pgo_block_counts.get_mut(nz.block.index())
                        && c != crate::pgo::PGO_COUNT_UNKNOWN
                    {
                        *n = c;
                    }
                    changed = true;
                }
            }
            InstData::Switch { arg, mut table } => {
                let ty = f.value_type(arg);
                if let Some((_, c)) = iconst_of(f, arg) {
                    let tb = &f.switches[table.index()];
                    let dest = tb.cases.iter().find(|(v, _)| *v as u128 == c).map_or(tb.default, |(_, bc)| *bc);
                    f.insts[t.index()] = InstData::Jump { dest };
                    changed = true;
                    continue;
                }
                if arms {
                    changed |= merge_equal_arms(f, table, &mut facts);
                }
                // Drop cases that can never match or that behave like the default.
                // Never mutate a shared switch table in place; clone via `switch_mut`
                // only when at least one case is dropped.
                let default = f.switches[table.index()].default;
                let ty_mask = ty.mask();
                // A switch takes its first matching label. Removing a
                // default-equivalent case also shadows later copies of it.
                let mut to_default: Option<rustc_hash::FxHashSet<u64>> = None;
                let mut new_cases: Option<Vec<(u64, BlockCall)>> = None;
                let n0 = f.switches[table.index()].cases.len();
                for idx in 0..n0 {
                    let (v, bc) = f.switches[table.index()].cases[idx];
                    let keep = if v > ty_mask {
                        false
                    } else if same_args(f, &bc, &default) {
                        to_default.get_or_insert_with(Default::default).insert(v);
                        false
                    } else {
                        !to_default.as_ref().is_some_and(|s| s.contains(&v))
                    };
                    if !keep && new_cases.is_none() {
                        new_cases = Some(f.switches[table.index()].cases[..idx].to_vec());
                    } else if keep && let Some(ref mut nc) = new_cases {
                        nc.push((v, bc));
                    }
                }
                if let Some(nc) = new_cases {
                    crate::util::switch_mut(f, t).cases = nc;
                    let InstData::Switch { table: nt, .. } = f.insts[t.index()] else { unreachable!() };
                    table = nt;
                    changed = true;
                }
                if covered_default(f, t, arg, table) {
                    let InstData::Switch { table: nt, .. } = f.insts[t.index()] else { unreachable!() };
                    table = nt;
                    changed = true;
                }
                if f.switches[table.index()].cases.is_empty() {
                    // The default may be a case's edge now.
                    let dest = f.switches[table.index()].default;
                    f.insts[t.index()] = InstData::Jump { dest };
                    changed = true;
                } else {
                    if absorb_u8_switch_default(f, b, t, arg, table) {
                        let InstData::Switch { table: nt, .. } = f.insts[t.index()] else { unreachable!() };
                        table = nt;
                        facts.invalidate();
                        changed = true;
                    }
                    changed |= small_switch(f, b, t, arg, table);
                }
            }
            _ => {}
        }
    }
    changed
}

/// `brif x, nz, zero` where `nz`, entered only from here, compares `x`
/// with a value that is never zero and sends the unequal case to `zero`
/// as well: `x == 0` fails that comparison anyway, so the zero test is
/// redundant and `nz` can be entered directly. This is how
/// `opt == Some(p)` comes out for an `Option` of a non-null handle or
/// reference (the niche is 0): `opt != 0 && opt == p`.
///
/// `nz` must hold only the comparison (and constants), so that running it
/// when `x` is zero does nothing more than pick the same destination. The
/// comparison then also runs when `x` is zero, so `y` must be nonzero
/// there too ([`nonzero_anywhere`]): a `nonnull` proves nothing, wherever
/// it is now, because it may have been emitted below this test.
/// Returns the edge to take and the zero block; the caller checks that
/// `nz` has no other predecessor.
fn implied_zero_test(f: &Function, decls: &ModuleDecls, b: Block, cond: Value, then_dest: BlockCall, else_dest: BlockCall) -> Option<(BlockCall, Block)> {
    let is_zero = |k: Value| iconst_of(f, f.resolve(k)).is_some_and(|(_, c)| c == 0);
    let (x, nz, zero) = match f.value_inst_data(f.resolve(cond)) {
        Some(&InstData::Icmp { cc: IntCC::Eq, args: [a, k] }) if is_zero(k) => (a, else_dest, then_dest),
        Some(&InstData::Icmp { cc: IntCC::Ne, args: [a, k] }) if is_zero(k) => (a, then_dest, else_dest),
        _ => (cond, then_dest, else_dest),
    };
    let x = f.resolve(x);
    if nz.block == zero.block
        || nz.block == b
        || !f.list(nz.args).is_empty()
        || !f.value_type(x).is_int()
        || (f.blocks[nz.block.index()].cold && !f.blocks[b.index()].cold)
    {
        return None;
    }
    let insts = f.block_insts(nz.block);
    let (&t, body) = insts.split_last()?;
    let InstData::Brif { cond: c2, then_dest: t2, else_dest: e2 } = f.insts[t.index()] else { return None };
    let c2 = f.resolve(c2);
    let &InstData::Icmp { cc, args: [p, q] } = f.value_inst_data(c2)? else { return None };
    let unequal = match cc {
        IntCC::Eq => e2,
        IntCC::Ne => t2,
        _ => return None,
    };
    let (p, q) = (f.resolve(p), f.resolve(q));
    let y = if p == x { q } else if q == x { p } else { return None };
    let ok = body.iter().all(|&i| f.inst_results(i).next().is_some_and(|r| f.resolve(r) == c2) || matches!(f.insts[i.index()], InstData::Iconst { .. }))
        && same_args(f, &unequal, &zero)
        && nonzero_anywhere(f, decls, y);
    ok.then_some((nz, zero.block))
}

/// When a dense `i8` switch (`cases.len() >= 8`, non-size opt) sends its
/// default to a pure single-predecessor `brif` chain testing the same `i8`
/// selector (e.g. `match byte { 0..=31 => ops, 32..=246 => small, 247..=250 => ... }`),
/// fold those range branches into the switch so codegen emits a single
/// 256-entry exhaustive jump table with zero range branches.
fn absorb_u8_switch_default(f: &mut Function, b: Block, t: Inst, arg: Value, table: SwitchRef) -> bool {
    if f.opt_size != OptSize::None {
        return false;
    }
    let arg = f.resolve(arg);
    if f.value_type(arg) != Type::I8 {
        return false;
    }
    if f.switches[table.index()].cases.len() < 8 {
        return false;
    }
    let mut preds = vec![0u32; f.blocks.len()];
    for &blk in &f.layout {
        let Some(t) = f.terminator(blk) else { continue };
        f.for_each_dest(t, |bc| {
            preds[bc.block.index()] += 1;
        });
    }
    let default_bc = f.switches[table.index()].default;
    if default_bc.block == b || !f.list(default_bc.args).is_empty() || preds[default_bc.block.index()] != 1 {
        return false;
    }
    let is_pure_brif_block = |f: &Function, db: Block, uses: &[u32]| -> Option<(Value, BlockCall, BlockCall)> {
        if db == b || !f.block_params(db).is_empty() || preds[db.index()] != 1 {
            return None;
        }
        let insts = f.block_insts(db);
        if insts.is_empty() || insts.len() > 8 {
            return None;
        }
        let InstData::Brif { cond, then_dest, else_dest } = *f.inst(*insts.last().unwrap()) else {
            return None;
        };
        let mut local_uses: SmallVec<[(Value, u32); 8]> = SmallVec::new();
        for &inst in &insts[..insts.len() - 1] {
            let ok = matches!(
                *f.inst(inst),
                InstData::Iconst { .. }
                    | InstData::Unary { op: UnaryOp::Uext | UnaryOp::Sext | UnaryOp::Trunc | UnaryOp::Ineg | UnaryOp::Bnot, .. }
                    | InstData::Binary {
                        op: BinaryOp::Iadd | BinaryOp::Isub | BinaryOp::Band | BinaryOp::Bor | BinaryOp::Bxor | BinaryOp::Ishl | BinaryOp::Ushr | BinaryOp::Sshr,
                        ..
                    }
                    | InstData::Icmp { .. }
                    | InstData::Select { .. }
            );
            if !ok {
                return None;
            }
        }
        for &inst in insts {
            f.for_each_arg(inst, |v| {
                let v = f.resolve(v);
                if let Some(e) = local_uses.iter_mut().find(|e| e.0 == v) {
                    e.1 += 1;
                } else {
                    local_uses.push((v, 1));
                }
            });
        }
        for &inst in &insts[..insts.len() - 1] {
            for r in f.inst_results(inst) {
                let total = uses.get(r.index()).copied().unwrap_or(0);
                let in_db = local_uses.iter().find(|e| e.0 == r).map_or(0, |e| e.1);
                if total != in_db {
                    return None;
                }
                if f.list(then_dest.args).iter().chain(f.list(else_dest.args)).any(|&a| f.resolve(a) == r) {
                    return None;
                }
            }
        }
        Some((f.resolve(cond), then_dest, else_dest))
    };

    let eval_brif = |f: &Function, db: Block, cond: Value, x: u8| -> Option<bool> {
        let insts = f.block_insts(db);
        let mut vals: SmallVec<[(Value, (Type, u128)); 8]> = SmallVec::new();
        let lookup = |v: Value, vals: &[(Value, (Type, u128))]| -> Option<(Type, u128)> {
            let v = f.resolve(v);
            if v == arg {
                return Some((Type::I8, u128::from(x)));
            }
            if let Some(&(_, pair)) = vals.iter().find(|&&(k, _)| k == v) {
                return Some(pair);
            }
            iconst_of(f, v)
        };
        for &inst in &insts[..insts.len() - 1] {
            let res = f.first_result(inst);
            let rty = f.value_type(res);
            let val = match *f.inst(inst) {
                InstData::Iconst { ty, imm } => (ty, (imm as i128 as u128) & ty.mask() as u128),
                InstData::Unary { op, ty, arg: a } => {
                    let (aty, av) = lookup(a, &vals)?;
                    (ty, crate::fold::unary(op, aty, ty, av)?)
                }
                InstData::Binary { op, args: [a, b2] } => {
                    let (ty, av) = lookup(a, &vals)?;
                    let (_, bv) = lookup(b2, &vals)?;
                    (ty, crate::fold::binary(op, ty, av, bv)?)
                }
                InstData::Icmp { cc, args: [a, b2] } => {
                    let (ty, av) = lookup(a, &vals)?;
                    let (_, bv) = lookup(b2, &vals)?;
                    (Type::I8, u128::from(crate::fold::icmp(cc, ty, av, bv)))
                }
                InstData::Select { cond: sc, args: [a, b2] } => {
                    let (_, cv) = lookup(sc, &vals)?;
                    let (ty, av) = lookup(a, &vals)?;
                    let (_, bv) = lookup(b2, &vals)?;
                    (ty, if cv != 0 { av } else { bv })
                }
                _ => return None,
            };
            vals.push((res, (rty, val.1)));
        }
        let (_, cv) = lookup(cond, &vals)?;
        Some(cv != 0)
    };

    let uses = f.use_counts();
    if is_pure_brif_block(f, default_bc.block, &uses).is_none() {
        return false;
    }

    let mut map: [BlockCall; 256] = [default_bc; 256];
    for &(v, bc) in &f.switches[table.index()].cases {
        if v < 256 && same_args(f, &map[v as usize], &default_bc) {
            map[v as usize] = bc;
        }
    }

    let mut absorbed = 0usize;
    let mut visited: SmallVec<[Block; 8]> = SmallVec::new();
    while absorbed < 8 {
        let next_db = (0..256).find_map(|x| {
            let bc = map[x];
            if !f.list(bc.args).is_empty() || visited.contains(&bc.block) {
                return None;
            }
            if absorbed == 0 && bc.block != default_bc.block {
                return None;
            }
            is_pure_brif_block(f, bc.block, &uses).map(|info| (bc.block, info))
        });
        let Some((db, (cond, then_dest, else_dest))) = next_db else {
            break;
        };
        visited.push(db);
        let mut updates: SmallVec<[(usize, BlockCall); 64]> = SmallVec::new();
        let mut ok = true;
        for (x, bc) in map.iter().enumerate() {
            if bc.block == db && f.list(bc.args).is_empty() {
                match eval_brif(f, db, cond, x as u8) {
                    Some(true) => updates.push((x, then_dest)),
                    Some(false) => updates.push((x, else_dest)),
                    None => {
                        ok = false;
                        break;
                    }
                }
            }
        }
        if !ok || updates.is_empty() {
            continue;
        }
        for (x, dest) in updates {
            map[x] = dest;
        }
        absorbed += 1;
    }
    if absorbed == 0 {
        return false;
    }

    let mut counts: SmallVec<[(BlockCall, usize); 32]> = SmallVec::new();
    for &bc in &map {
        if let Some(entry) = counts.iter_mut().find(|(k, _)| same_args(f, k, &bc)) {
            entry.1 += 1;
        } else {
            counts.push((bc, 1));
        }
    }
    let new_default = counts.iter().max_by_key(|(_, c)| *c).unwrap().0;
    // Many values take one edge of the absorbed `brif`s (or of the old
    // table), and those `brif`s stay laid out until they are found dead:
    // every new edge gets a list of its own (pool ownership).
    let mut new_cases: Vec<(u64, BlockCall)> = Vec::new();
    for (x, &bc) in map.iter().enumerate() {
        if !same_args(f, &bc, &new_default) {
            new_cases.push((x as u64, f.copy_block_call(bc)));
        }
    }
    let new_default = f.copy_block_call(new_default);
    let sw = crate::util::switch_mut(f, t);
    sw.default = new_default;
    sw.cases = new_cases;
    true
}

/// Is `b` a forwarding block: only `jump c(args)` with `c != b`, and its
/// params are used nowhere else?
fn forward_target(f: &Function, b: Block, uses: &mut Vec<u32>, has_uses: &mut bool) -> Option<BlockCall> {
    let insts = f.block_insts(b);
    if insts.len() != 1 {
        return None;
    }
    match f.insts[insts[0].index()] {
        InstData::Jump { dest } if dest.block != b => {
            let args = f.list(dest.args);
            if f.block_params(b).is_empty() {
                return Some(dest);
            }
            if !*has_uses {
                use_counts_into(f, uses);
                *has_uses = true;
            }
            for &p in f.block_params(b) {
                let local = args.iter().filter(|&&a| f.resolve(a) == p).count() as u32;
                if uses[p.index()] != local {
                    return None;
                }
            }
            Some(dest)
        }
        _ => None,
    }
}

/// Substitutes `b`'s params by `args` in `vals`.
fn subst_params(f: &Function, b: Block, args: &[Value], vals: &[Value], out: &mut SmallVec<[Value; 8]>) {
    out.clear();
    let params = f.block_params(b);
    for &v in vals {
        let v = f.resolve(v);
        match f.values[v.index()].def {
            ValueDef::Param(pb, i) if pb == b && params.get(i as usize) == Some(&v) => out.push(args[i as usize]),
            _ => out.push(v),
        }
    }
}

#[derive(Default)]
struct CfgScratch {
    npreds: Vec<u32>,
    incoming: IncomingEdges,
    uses: Vec<u32>,
}

thread_local! {
    static CFG_SCRATCH: std::cell::RefCell<CfgScratch> = std::cell::RefCell::new(CfgScratch::default());
}

/// Count incoming edges while dropping blocks unreachable from the entry.
/// Returns `(has_forwarder, has_jump, has_single_exit)`.
fn reachable_predecessor_counts(f: &mut Function, entry: Block, npreds: &mut Vec<u32>) -> (bool, bool, bool) {
    npreds.clear();
    npreds.resize(f.blocks.len(), 0);
    let mut stack = SmallVec::<[Block; 32]>::new();
    stack.push(entry);
    // An extra predecessor marks the entry as visited, including on backedges.
    npreds[entry.index()] = 1;
    let mut reachable = 0;
    let mut has_forwarder = false;
    let mut has_jump = false;
    let mut has_single_exit = false;
    macro_rules! edge_to {
        ($blk:expr) => {{
            let n = &mut npreds[$blk.index()];
            if *n == 0 {
                stack.push($blk);
            }
            *n += 1;
        }};
    }
    while let Some(b) = stack.pop() {
        reachable += 1;
        let insts = f.block_insts(b);
        if let Some(&t) = insts.last() {
            match *f.inst(t) {
                InstData::Jump { dest } => {
                    has_jump = true;
                    has_forwarder |= insts.len() == 1;
                    edge_to!(dest.block);
                }
                InstData::Brif { then_dest, else_dest, .. } => {
                    edge_to!(then_dest.block);
                    edge_to!(else_dest.block);
                }
                InstData::Invoke { normal, unwind, .. } => {
                    edge_to!(normal.block);
                    edge_to!(unwind.block);
                }
                InstData::Switch { table, .. } => {
                    let sw = &f.switches[table.index()];
                    for &(_, bc) in &sw.cases {
                        edge_to!(bc.block);
                    }
                    edge_to!(sw.default.block);
                }
                InstData::Return { .. } | InstData::Trap { .. } => {
                    has_single_exit |= insts.len() == 1;
                }
                _ => {}
            }
        }
    }
    if reachable != f.layout.len() {
        f.layout.retain(|b| npreds[b.index()] != 0);
    }
    npreds[entry.index()] -= 1;
    (has_forwarder, has_jump, has_single_exit)
}

/// A jumping predecessor whose terminator is replaced by an exit no longer
/// executes that shared exit. Keep the remaining block's profile consistent.
/// A preceding forwarding rewrite makes a positive source count unknown
/// if it bypasses any of its incoming edges.
fn subtract_duplicated_exit_count(f: &mut Function, source: Block, dest: Block) {
    use crate::pgo::PGO_COUNT_UNKNOWN;
    let counts = &mut f.pgo_block_counts;
    if counts.is_empty() {
        return;
    }
    let from = counts.get(source.index()).copied().unwrap_or(PGO_COUNT_UNKNOWN);
    let to = counts.get(dest.index()).copied().unwrap_or(PGO_COUNT_UNKNOWN);
    if dest.index() >= counts.len() {
        counts.resize(dest.index() + 1, PGO_COUNT_UNKNOWN);
    }
    counts[dest.index()] = if from == PGO_COUNT_UNKNOWN || to == PGO_COUNT_UNKNOWN {
        PGO_COUNT_UNKNOWN
    } else {
        to.checked_sub(from).unwrap_or(PGO_COUNT_UNKNOWN)
    };
    f.blocks[dest.index()].pgo_trust = f.blocks[dest.index()].pgo_trust.max(f.blocks[source.index()].pgo_trust);
}

fn thread_and_merge(f: &mut Function, alias_bloom: &mut u64) -> bool {
    let before = f.layout.len();
    if before <= 1 {
        return false;
    }
    let entry = f.layout[0];
    let mut sc = CFG_SCRATCH.try_with(|s| std::mem::take(&mut *s.borrow_mut())).unwrap_or_default();
    let (has_forwarder, has_jump, has_single_exit) = reachable_predecessor_counts(f, entry, &mut sc.npreds);
    let mut changed = f.layout.len() != before;
    if !has_forwarder && !has_jump {
        if sc.npreds.capacity() <= 1 << 16 && sc.incoming.capacity() <= 1 << 16 && sc.uses.capacity() <= 1 << 16 {
            let _ = CFG_SCRATCH.try_with(|s| *s.borrow_mut() = sc);
        }
        return changed;
    }
    let mut buf: SmallVec<[Value; 8]> = SmallVec::new();
    let mut args_buf: SmallVec<[Value; 8]> = SmallVec::new();
    let mut has_uses = false;

    // 1. Thread edges through forwarding blocks and duplicate return/trap blocks.
    if has_forwarder || (has_jump && has_single_exit) {
        for bi in 0..f.layout.len() {
            let p = f.layout[bi];
            let Some(t) = f.terminator(p) else { continue };
            // Rewriting an edge or duplicating a return/trap cannot create a forwarding block.
            if has_forwarder {
                let n = num_edges(f, t);
                for e in 0..n {
                    let mut hops = 0;
                    loop {
                        let bc = edge(f, t, e);
                        if bc.block == entry || bc.block == p || hops > 8 || f.blocks[bc.block.index()].insts.len() != 1 {
                            break;
                        }
                        let Some(fwd) = forward_target(f, bc.block, &mut sc.uses, &mut has_uses) else { break };
                        if fwd.block == bc.block || fwd.block == entry {
                            break;
                        }
                        hops += 1;
                        args_buf.clear();
                        args_buf.extend(f.list(bc.args).iter().copied());
                        subst_params(f, bc.block, &args_buf, f.list(fwd.args), &mut buf);
                        let l = f.make_list(&buf);
                        // The forwarded block no longer receives this edge.
                        // Its old positive count cannot be used for subsequent
                        // exit duplication, including in a later cleanup round.
                        // A known zero stays zero: removing an incoming edge
                        // cannot make a never-executed block hot.
                        if let Some(count) = f.pgo_block_counts.get_mut(bc.block.index())
                            && *count != 0
                        {
                            *count = crate::pgo::PGO_COUNT_UNKNOWN;
                        }
                        sc.npreds[bc.block.index()] -= 1;
                        sc.npreds[fwd.block.index()] += 1;
                        *edge_mut(f, t, e) = BlockCall { block: fwd.block, args: l };
                        changed = true;
                    }
                }
            }
            // Jump to a block that only returns / traps: duplicate it.
            if has_single_exit
                && let InstData::Jump { dest } = f.insts[t.index()]
            {
                let d = dest.block;
                if d != p && sc.npreds[d.index()] > 1 && f.block_insts(d).len() == 1 {
                    let di = f.block_insts(d)[0];
                    match f.insts[di.index()] {
                        InstData::Return { args } => {
                            // With stack slots a return can expand to several frame
                            // restores. Keep a shared epilogue for multiway exits,
                            // but expose call + return so tail calls still lower.
                            if !f.slots.is_empty() && sc.npreds[d.index()] >= 3 {
                                let ins = f.block_insts(p);
                                let mut k = ins.len() - 1;
                                while k > 0 && matches!(*f.inst(ins[k - 1]), InstData::Unary { op: UnaryOp::NonNull, .. }) {
                                    k -= 1;
                                }
                                if k == 0 || !f.inst(ins[k - 1]).is_call() {
                                    continue;
                                }
                            }
                            args_buf.clear();
                            args_buf.extend(f.list(dest.args).iter().copied());
                            subst_params(f, d, &args_buf, f.list(args), &mut buf);
                            let l = f.make_list(&buf);
                            f.insts[t.index()] = InstData::Return { args: l };
                            if p == entry || sc.npreds[p.index()] > 0 {
                                subtract_duplicated_exit_count(f, p, d);
                            }
                            sc.npreds[d.index()] -= 1;
                            changed = true;
                        }
                        InstData::Trap { code } => {
                            f.insts[t.index()] = InstData::Trap { code };
                            if p == entry || sc.npreds[p.index()] > 0 {
                                subtract_duplicated_exit_count(f, p, d);
                            }
                            sc.npreds[d.index()] -= 1;
                            changed = true;
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    // 2. Merge blocks into their single predecessor.
    if has_jump {
        let mut removed: Option<BitSet> = None;
        for bi in 0..f.layout.len() {
            let p = f.layout[bi];
            if removed.as_ref().is_some_and(|r| r.contains(p.index())) {
                continue;
            }
            while let Some(t) = f.terminator(p) {
                let InstData::Jump { dest } = f.insts[t.index()] else { break };
                let b = dest.block;
                if b == p || b == entry || sc.npreds[b.index()] != 1 || removed.as_ref().is_some_and(|r| r.contains(b.index())) {
                    break;
                }
                // An `invoke` applies to the last call of its block: `b` must
                // bring its own (else a call of `p` would get the unwind edge).
                if matches!(f.terminator(b).map(|t| &f.insts[t.index()]), Some(InstData::Invoke { .. })) && f.invoking_call(b).is_none() {
                    break;
                }
                // Replace b's params by the jump args.
                let params: SmallVec<[Value; 4]> = SmallVec::from_slice(f.block_params(b));
                let args: SmallVec<[Value; 4]> = SmallVec::from_slice(f.list(dest.args));
                for (&pv, &a) in params.iter().zip(&args) {
                    f.replace_uses(pv, a);
                    *alias_bloom |= 1u64 << (pv.0 & 63);
                }
                f.blocks[b.index()].params.clear();
                let moved = std::mem::take(&mut f.blocks[b.index()].insts);
                let pinsts = &mut f.blocks[p.index()].insts;
                pinsts.pop();
                pinsts.extend(moved);
                removed.get_or_insert_with(|| BitSet::new(f.blocks.len())).insert(b.index());
                changed = true;
            }
        }
        if let Some(removed) = removed {
            f.layout.retain(|b| !removed.contains(b.index()));
        }
    }
    if sc.npreds.capacity() <= 1 << 16 && sc.incoming.capacity() <= 1 << 16 && sc.uses.capacity() <= 1 << 16 {
        let _ = CFG_SCRATCH.try_with(|s| *s.borrow_mut() = sc);
    }
    changed
}

/// Removes block params whose incoming values are all identical (ignoring
/// the param itself), and params that duplicate another param of their
/// block. Iterates to a fixpoint (bounded).
pub fn remove_trivial_params(f: &mut Function) -> bool {
    let mut bloom = 0u64;
    remove_trivial_params_bloom(f, &mut bloom)
}

fn remove_trivial_params_bloom(f: &mut Function, alias_bloom: &mut u64) -> bool {
    let Some(entry) = f.entry_block() else { return false };
    // Nothing to look at without a block param outside the entry.
    if !f.layout.iter().any(|&b| b != entry && !f.blocks[b.index()].params.is_empty()) {
        return false;
    }
    let mut incoming = CFG_SCRATCH.try_with(|s| std::mem::take(&mut s.borrow_mut().incoming)).unwrap_or_default();
    incoming_edges_with_args_into(f, &mut incoming);
    let mut changed = false;
    for _ in 0..8 {
        let mut any = false;
        for bi in 0..f.layout.len() {
            let b = f.layout[bi];
            if b == entry || f.blocks[b.index()].params.is_empty() {
                continue;
            }
            let inc = &incoming[b.index()];
            if inc.is_empty() {
                continue;
            }
            let params: SmallVec<[Value; 4]> = SmallVec::from_slice(f.block_params(b));
            let mut keep: SmallVec<[bool; 8]> = SmallVec::from_elem(true, params.len());
            for (pi, &p) in params.iter().enumerate() {
                let mut same: Option<Value> = None;
                let mut trivial = true;
                for &(t, e) in inc.iter() {
                    let bc = edge(f, t, e as usize);
                    let a = f.resolve(f.list(bc.args)[pi]);
                    if a == p || Some(a) == same {
                        continue;
                    }
                    if same.is_some() {
                        trivial = false;
                        break;
                    }
                    same = Some(a);
                }
                // Cloning a loop can send distinct copies of one TLS address
                // to its exit. Inline asm needs the literal symbol for @tpoff.
                if !trivial && let Some(&addr @ InstData::TlsAddr { .. }) = same.and_then(|v| f.value_inst_data(v))
                    && inc.iter().all(|&(t, e)| {
                        let a = f.resolve(f.list(edge(f, t, e as usize).args)[pi]);
                        a == p || f.value_inst_data(a) == Some(&addr)
                    })
                {
                    let (i, v) = make1(f, addr, f.value_type(p));
                    let at = usize::from(matches!(f.block_insts(b).first().map(|&i| f.inst(i)), Some(InstData::LandingPad)));
                    f.blocks[b.index()].insts.insert(at, i);
                    same = Some(v);
                    trivial = true;
                }
                if trivial && let Some(s) = same {
                    f.replace_uses(p, s);
                    *alias_bloom |= 1u64 << (p.0 & 63);
                    keep[pi] = false;
                }
            }
            // Two params fed the same value on every edge are one (a slot
            // promoted next to the param that already carried its contents).
            if params.len() >= 2 && params.len() <= 32 {
                for j in 1..params.len() {
                    if !keep[j] {
                        continue;
                    }
                    let tj = f.value_type(params[j]);
                    for i in 0..j {
                        if !keep[i] || f.value_type(params[i]) != tj {
                            continue;
                        }
                        let same = inc.iter().all(|&(t, e)| {
                            let l = f.list(edge(f, t, e as usize).args);
                            let (x, y) = (f.resolve(l[i]), f.resolve(l[j]));
                            x == y || (x == params[i] && y == params[j])
                        });
                        if same {
                            f.replace_uses(params[j], params[i]);
                            *alias_bloom |= 1u64 << (params[j].0 & 63);
                            keep[j] = false;
                            break;
                        }
                    }
                }
            }
            if keep.iter().any(|k| !k) {
                remove_block_params(f, b, &keep, inc);
                any = true;
            }
        }
        changed |= any;
        if !any {
            break;
        }
    }
    if incoming.capacity() <= 1 << 16 {
        let _ = CFG_SCRATCH.try_with(|s| s.borrow_mut().incoming = incoming);
    }
    changed
}

/// The longest block [`merge_ends`] compares.
const MERGE_ENDS_MAX: usize = 12;

/// Blocks that end a path the same way are one block.
///
/// ```text
/// block7:  v9 = iconst 1; call @handle_error(v9, v4); trap 1
/// block12: v31 = iconst 1; call @handle_error(v31, v4); trap 1    => block7
/// ```
/// A callee inlined at several places brings its failure paths with it
/// each time: the same `handle_error`, `panic_bounds_check` or
/// `unwrap_failed` call with the same operands, once per copy (a quarter
/// of the calls of noreturn functions in regex-automata). A block without
/// parameters that only holds constants and direct calls and ends in a
/// `trap` defines nothing that is used elsewhere; when another one has
/// the same instructions with the same operands (the same value, or the
/// same constant), every branch to it goes to the first instead.
///
/// So do the blocks whose last call may unwind, when they leave it the
/// same way: an `invoke` into a block that only traps, without arguments,
/// whose landing pads are one block or go on the same way (each only
/// jumps to the same cleanup with the same values, its own exception
/// aside). Where locals are live, the panics of an inlined callee all
/// run one cleanup of the caller. Such a block has successors: it only
/// goes when nothing it defines is used elsewhere.
pub fn merge_ends(f: &mut Function, _cx: &PassCtx) -> bool {
    let Some(entry) = f.entry_block() else { return false };
    // `b` only traps.
    fn only_traps(f: &Function, b: Block) -> Option<&InstData> {
        match f.block_insts(b) {
            &[t] if f.block_params(b).is_empty() && matches!(f.inst(t), InstData::Trap { .. }) => Some(f.inst(t)),
            _ => None,
        }
    }
    // The landing pad of an end that unwinds.
    fn end_pad(f: &Function, t: Inst) -> Option<Block> {
        match *f.inst(t) {
            InstData::Invoke { normal, unwind, .. }
                if normal.args.len == 0 && unwind.args.len == 0 && normal.block != unwind.block && only_traps(f, normal.block).is_some() =>
            {
                Some(unwind.block)
            }
            _ => None,
        }
    }
    // Where a pad that only jumps goes, and with what (`None`: the
    // exception it landed with).
    fn pad_jump(f: &Function, pad: Block) -> Option<(Block, SmallVec<[Option<Value>; 4]>)> {
        let &[lp, j] = f.block_insts(pad) else { return None };
        let (InstData::LandingPad, InstData::Jump { dest }) = (f.inst(lp), f.inst(j)) else { return None };
        if !f.block_params(pad).is_empty() || dest.block == pad {
            return None;
        }
        let args = f.list(dest.args).iter().map(|&v| f.resolve(v)).map(|v| (!f.inst_results(lp).any(|r| r == v)).then_some(v)).collect();
        Some((dest.block, args))
    }
    fn same_end(f: &Function, a: Inst, b: Inst) -> bool {
        match (*f.inst(a), *f.inst(b)) {
            (InstData::Invoke { normal: n1, unwind: u1, catch: c1 }, InstData::Invoke { normal: n2, unwind: u2, catch: c2 }) => {
                c1 == c2
                    && end_pad(f, a).is_some()
                    && end_pad(f, b).is_some()
                    && only_traps(f, n1.block) == only_traps(f, n2.block)
                    && (u1.block == u2.block || pad_jump(f, u1.block).is_some_and(|x| pad_jump(f, u2.block) == Some(x)))
            }
            (x, y) => x == y,
        }
    }
    // The constant behind an operand, if it is one.
    fn konst(f: &Function, v: Value) -> Option<InstData> {
        match f.value_inst_data(v) {
            Some(d @ (InstData::Iconst { .. } | InstData::Fconst { .. } | InstData::SymbolAddr { .. })) => Some(*d),
            _ => None,
        }
    }
    fn same_value(f: &Function, a: Value, b: Value) -> bool {
        let (a, b) = (f.resolve(a), f.resolve(b));
        a == b || konst(f, a).is_some_and(|x| konst(f, b) == Some(x))
    }
    // The calls (the constants in between are only their operands).
    fn calls(f: &Function, b: Block) -> impl Iterator<Item = (FuncId, ValueList)> + '_ {
        f.block_insts(b).iter().filter_map(move |&i| match *f.inst(i) {
            InstData::Call { callee, args } => Some((callee, args)),
            _ => None,
        })
    }
    fn same_block(f: &Function, a: Block, b: Block) -> bool {
        let same_call = |(c, p): (FuncId, ValueList), (d, q): (FuncId, ValueList)| {
            let (p, q) = (f.list(p), f.list(q));
            c == d && p.len() == q.len() && p.iter().zip(q).all(|(&u, &v)| same_value(f, u, v))
        };
        f.terminator(a).zip(f.terminator(b)).is_some_and(|(s, t)| same_end(f, s, t)) && calls(f, a).zip(calls(f, b)).all(|(x, y)| same_call(x, y))
    }
    let mut seen: rustc_hash::FxHashMap<(u32, u32), SmallVec<[Block; 2]>> = Default::default();
    let mut to: Vec<(Block, Block)> = Vec::new();
    // Some candidate unwinds.
    let mut unwinds = false;
    for &b in &f.layout {
        let insts = f.block_insts(b);
        if b == entry || insts.len() < 2 || insts.len() > MERGE_ENDS_MAX || !f.block_params(b).is_empty() {
            continue;
        }
        let Some((&t, body)) = insts.split_last() else { continue };
        let mut key = match end_pad(f, t) {
            Some(pad) => {
                unwinds = true;
                // (Pads that go on the same way meet in one list.)
                1 + pad_jump(f, pad).map_or(pad.0, |(to, _)| to.0)
            }
            None if matches!(f.inst(t), InstData::Trap { .. }) => 0,
            None => continue,
        };
        let mut calls = 0u32;
        let ok = body.iter().all(|&i| match f.inst(i) {
            InstData::Call { callee, .. } => {
                key = key.wrapping_mul(31).wrapping_add(callee.index() as u32);
                calls += 1;
                true
            }
            InstData::Iconst { .. } | InstData::Fconst { .. } | InstData::SymbolAddr { .. } => true,
            _ => false,
        });
        if !ok || calls == 0 {
            continue;
        }
        let list = seen.entry((key, calls)).or_default();
        match list.iter().find(|&&a| same_block(f, a, b)) {
            Some(&a) => to.push((b, a)),
            None => list.push(b),
        }
    }
    // A block that unwinds has successors, which may use what it defines
    // (they do not when they are also reached from the block it would
    // merge into, but that is not looked at): it stays if anything does.
    if unwinds && to.iter().any(|&(b, _)| f.terminator(b).is_some_and(|t| end_pad(f, t).is_some())) {
        let mut going = vec![false; f.blocks.len()];
        let mut def_in = vec![u32::MAX; f.values.len()];
        for &(b, _) in &to {
            if f.terminator(b).is_some_and(|t| end_pad(f, t).is_some()) {
                going[b.index()] = true;
                for &i in f.block_insts(b) {
                    for v in f.inst_results(i) {
                        def_in[v.index()] = b.0;
                    }
                }
            }
        }
        let mut stays = vec![false; f.blocks.len()];
        for &b in &f.layout {
            for &i in f.block_insts(b) {
                for v in f.inst_args(i) {
                    let d = def_in[f.resolve(v).index()];
                    if d != u32::MAX && d != b.0 {
                        stays[d as usize] = true;
                    }
                }
            }
        }
        to.retain(|&(b, _)| !(going[b.index()] && stays[b.index()]));
    }
    if to.is_empty() {
        return false;
    }
    let mut map: Vec<Block> = (0..f.blocks.len()).map(Block::new).collect();
    let mut kept: SmallVec<[Block; 8]> = SmallVec::new();
    for &(b, a) in &to {
        map[b.index()] = a;
        if !kept.contains(&a) {
            kept.push(a);
        }
    }
    // The constants of a kept block come with it: the one it used may not
    // be available on the paths that now lead to it.
    for &a in &kept {
        let mut own: SmallVec<[(Value, Value); 4]> = SmallVec::new();
        for k in 0..f.block_insts(a).len() {
            let i = f.block_insts(a)[k];
            if let Some(&InstData::Iconst { .. } | &InstData::Fconst { .. } | &InstData::SymbolAddr { .. }) = f.insts.get(i.index()) {
                let v = f.first_result(i);
                own.push((v, v));
            }
        }
        let mut k = 0;
        while k < f.block_insts(a).len() {
            let i = f.block_insts(a)[k];
            k += 1;
            let InstData::Call { callee, args } = *f.inst(i) else { continue };
            let mut list: SmallVec<[Value; 8]> = f.list(args).iter().map(|&v| f.resolve(v)).collect();
            let mut changed = false;
            for v in list.iter_mut() {
                let Some(d) = konst(f, *v) else { continue };
                let new = match own.iter().find(|&&(o, _)| o == *v) {
                    Some(&(_, n)) => n,
                    None => {
                        let ty = f.value_type(*v);
                        let ni = f.make_inst(d, &[ty]);
                        let n = f.first_result(ni);
                        f.blocks[a.index()].insts.insert(0, ni);
                        k += 1;
                        own.push((*v, n));
                        own.push((n, n));
                        n
                    }
                };
                if new != *v {
                    *v = new;
                    changed = true;
                }
            }
            if changed {
                let args = f.make_list(&list);
                f.insts[i.index()] = InstData::Call { callee, args };
            }
        }
    }
    for bi in 0..f.layout.len() {
        let p = f.layout[bi];
        if let Some(t) = f.terminator(p) {
            f.for_each_dest_mut(t, |bc| bc.block = map[bc.block.index()]);
        }
    }
    f.layout.retain(|b| map[b.index()] == *b);
    if unwinds {
        // The blocks that only trap after the calls that went, and their
        // pads.
        crate::util::remove_unreachable_blocks(f);
    }
    true
}

#[derive(Copy, Clone)]
enum PackedHalf {
    Val(Value),
    Const(u32),
    Trunc(Value),
    HiOf(Value),
}

/// Matches a 64-bit integer built from two 32-bit halves (`(lo & 0xFFFF_FFFF) | (hi << 32)`),
/// including partial half updates like `(x & 0xFFFF_FFFF_0000_0000) | uext(lo)`.
fn unpack_i64_pair(f: &Function, v: Value) -> Option<(PackedHalf, PackedHalf)> {
    let v = f.resolve(v);
    let &InstData::Binary { op: BinaryOp::Bor | BinaryOp::Bxor | BinaryOp::Iadd, args: [a, b] } =
        f.value_inst_data(v)?
    else {
        return None;
    };
    let lo_half = |x: Value| -> Option<PackedHalf> {
        let x = f.resolve(x);
        match *f.value_inst_data(x)? {
            InstData::Iconst { imm, .. } if (0..=i64::from(u32::MAX)).contains(&imm) => {
                Some(PackedHalf::Const(imm as u32))
            }
            InstData::Unary { op: UnaryOp::Uext, ty: Type::I64, arg }
                if matches!(f.value_type(f.resolve(arg)), Type::I8 | Type::I16 | Type::I32) =>
            {
                Some(PackedHalf::Val(f.resolve(arg)))
            }
            InstData::Binary { op: BinaryOp::Band, args: [y, z] } => {
                if iconst_of(f, z).is_some_and(|(_, k)| k == 0xFFFF_FFFF) {
                    Some(PackedHalf::Trunc(f.resolve(y)))
                } else if iconst_of(f, y).is_some_and(|(_, k)| k == 0xFFFF_FFFF) {
                    Some(PackedHalf::Trunc(f.resolve(z)))
                } else {
                    None
                }
            }
            _ => None,
        }
    };
    let hi_half = |x: Value| -> Option<PackedHalf> {
        let x = f.resolve(x);
        match *f.value_inst_data(x)? {
            InstData::Iconst { imm, .. } if (imm as u64) & 0xFFFF_FFFF == 0 => {
                Some(PackedHalf::Const(((imm as u64) >> 32) as u32))
            }
            InstData::Binary { op: BinaryOp::Ishl, args: [y, sh] }
                if iconst_of(f, sh).is_some_and(|(_, k)| k == 32) =>
            {
                Some(lo_half(y).unwrap_or_else(|| PackedHalf::Trunc(f.resolve(y))))
            }
            InstData::Binary { op: BinaryOp::Band, args: [y, z] } => {
                if iconst_of(f, z).is_some_and(|(_, k)| k == 0xFFFF_FFFF_0000_0000) {
                    Some(PackedHalf::HiOf(f.resolve(y)))
                } else if iconst_of(f, y).is_some_and(|(_, k)| k == 0xFFFF_FFFF_0000_0000) {
                    Some(PackedHalf::HiOf(f.resolve(z)))
                } else {
                    None
                }
            }
            _ => None,
        }
    };
    match (lo_half(a), hi_half(b)) {
        (Some(lo), Some(hi)) => Some((lo, hi)),
        _ => lo_half(b).zip(hi_half(a)),
    }
}

/// 2x32-bit structs (e.g. `[f32; 2]`, `(u32, u32)`, and slices on `wasm32`) are
/// often carried across loop/join block parameters packed into a single `i64`
/// (`bor (uext lo), (ishl (uext hi), 32)` or partial-half mask updates). When
/// every user of such an `i64` block parameter only reads its 32-bit halves,
/// split it into two `i32` block parameters so loops and joins avoid packing,
/// masking, and unpacking and expose invariant/dead halves to downstream passes.
const NO_LIST: u32 = u32::MAX;

fn split_packed_i64_params(f: &mut Function) -> bool {
    if f.layout.len() < 2 {
        return false;
    }
    let has_i64_param = f.layout.iter().skip(1).any(|&b| {
        let ps = f.block_params(b);
        !ps.is_empty() && ps.len() < 32 && ps.iter().any(|&p| f.value_type(p) == Type::I64)
    });
    if !has_i64_param {
        return false;
    }
    let entry = f.layout[0];
    let mut any_changed = false;
    let mut list_of: Vec<u32> = Vec::new();
    let mut inc_of: Vec<u32> = Vec::new();
    for _ in 0..8 {
        // A param is split only when an edge passes it a packed pair: the
        // users of those params (and of their shifts) and the edges into
        // their blocks are all that is looked at, and nothing is allocated
        // when there are none (`i64` pointers and sizes passed around).
        let mut cands: SmallVec<[(Block, Value); 8]> = SmallVec::new();
        for &b in &f.layout {
            let Some(t) = f.terminator(b) else { continue };
            if !matches!(f.inst(t), InstData::Jump { .. } | InstData::Brif { .. } | InstData::Switch { .. }) {
                continue;
            }
            for e in 0..num_edges(f, t) {
                let bc = edge(f, t, e);
                let ps = f.block_params(bc.block);
                if bc.block == entry || ps.len() >= 32 {
                    continue;
                }
                for (&p, &arg) in ps.iter().zip(f.list(bc.args)) {
                    if f.value_type(arg) == Type::I64
                        && unpack_i64_pair(f, arg).is_some()
                        && !cands.iter().any(|&(_, q)| q == p)
                    {
                        cands.push((bc.block, p));
                    }
                }
            }
        }
        if cands.is_empty() {
            break;
        }
        list_of.clear();
        list_of.resize(f.values.len(), NO_LIST);
        inc_of.clear();
        inc_of.resize(f.blocks.len(), NO_LIST);
        let mut lists: Vec<SmallVec<[Inst; 4]>> = Vec::with_capacity(cands.len());
        let mut incs: Vec<SmallVec<[(Block, Inst, usize); 4]>> = Vec::new();
        for &(b, p) in &cands {
            list_of[p.index()] = lists.len() as u32;
            lists.push(SmallVec::new());
            if inc_of[b.index()] == NO_LIST {
                inc_of[b.index()] = incs.len() as u32;
                incs.push(SmallVec::new());
            }
        }
        for &b in &f.layout {
            for &i in f.block_insts(b) {
                if let InstData::Binary { op: BinaryOp::Ushr | BinaryOp::Sshr, args: [x, _] } = *f.inst(i)
                    && list_of[f.resolve(x).index()] != NO_LIST
                {
                    list_of[f.first_result(i).index()] = lists.len() as u32;
                    lists.push(SmallVec::new());
                }
            }
        }
        for &b in &f.layout {
            for &i in f.block_insts(b) {
                f.for_each_arg(i, |v| {
                    let k = list_of[f.resolve(v).index()];
                    if k != NO_LIST && !lists[k as usize].contains(&i) {
                        lists[k as usize].push(i);
                    }
                });
            }
            if let Some(t) = f.terminator(b) {
                for e in 0..num_edges(f, t) {
                    let k = inc_of[edge(f, t, e).block.index()];
                    if k != NO_LIST {
                        incs[k as usize].push((b, t, e));
                    }
                }
            }
        }
        let users_of = |v: Value| -> &[Inst] {
            match list_of[v.index()] {
                NO_LIST => &[],
                k => &lists[k as usize],
            }
        };
        let inc_into = |b: Block| -> &[(Block, Inst, usize)] {
            match inc_of[b.index()] {
                NO_LIST => &[],
                k => &incs[k as usize],
            }
        };
        let mut split_one = None;
        'find: for &b in f.layout.iter().skip(1) {
            let nparams = f.block_params(b).len();
            if nparams == 0 || nparams >= 32 || inc_into(b).is_empty() {
                continue;
            }
            if !inc_into(b).iter().all(|&(_, t, _)| {
                matches!(f.inst(t), InstData::Jump { .. } | InstData::Brif { .. } | InstData::Switch { .. })
            }) {
                continue;
            }
            for k in 0..nparams {
                let p = f.block_params(b)[k];
                if f.value_type(p) != Type::I64 || users_of(p).is_empty() {
                    continue;
                }
                let has_packed = inc_into(b).iter().any(|&(_, t, e)| {
                    let arg = f.list(edge(f, t, e).args)[k];
                    unpack_i64_pair(f, arg).is_some()
                });
                if !has_packed {
                    continue;
                }
                let mut lo_users: SmallVec<[Inst; 4]> = SmallVec::new();
                let mut hi_shifts: SmallVec<[Inst; 4]> = SmallVec::new();
                let mut hi_users: SmallVec<[Inst; 4]> = SmallVec::new();
                let mut lo_masks: SmallVec<[Inst; 4]> = SmallVec::new();
                let mut hi_masks: SmallVec<[Inst; 4]> = SmallVec::new();
                let mut ok = true;
                for &u in users_of(p) {
                    match *f.inst(u) {
                        InstData::Unary { op: UnaryOp::Trunc, ty: Type::I8 | Type::I16 | Type::I32, arg }
                            if f.resolve(arg) == p =>
                        {
                            lo_users.push(u);
                        }
                        InstData::Binary { op: BinaryOp::Band, args: [x, y] }
                            if (f.resolve(x) == p && f.resolve(y) != p && iconst_of(f, y).is_some_and(|(_, c)| c == 0xFFFF_FFFF))
                                || (f.resolve(y) == p && f.resolve(x) != p && iconst_of(f, x).is_some_and(|(_, c)| c == 0xFFFF_FFFF)) =>
                        {
                            lo_masks.push(u);
                        }
                        InstData::Binary { op: BinaryOp::Band, args: [x, y] }
                            if (f.resolve(x) == p && f.resolve(y) != p && iconst_of(f, y).is_some_and(|(_, c)| c == 0xFFFF_FFFF_0000_0000))
                                || (f.resolve(y) == p && f.resolve(x) != p && iconst_of(f, x).is_some_and(|(_, c)| c == 0xFFFF_FFFF_0000_0000)) =>
                        {
                            hi_masks.push(u);
                        }
                        InstData::Binary { op: BinaryOp::Ushr | BinaryOp::Sshr, args: [x, sh] }
                            if f.resolve(x) == p
                                && f.resolve(sh) != p
                                && iconst_of(f, sh).is_some_and(|(_, c)| c == 32) =>
                        {
                            let sr = f.first_result(u);
                            if users_of(sr).is_empty() {
                                ok = false;
                                break;
                            }
                            hi_shifts.push(u);
                            for &tu in users_of(sr) {
                                if matches!(
                                    *f.inst(tu),
                                    InstData::Unary { op: UnaryOp::Trunc, ty: Type::I8 | Type::I16 | Type::I32, arg }
                                        if f.resolve(arg) == sr
                                ) {
                                    hi_users.push(tu);
                                } else {
                                    ok = false;
                                    break;
                                }
                            }
                            if !ok {
                                break;
                            }
                        }
                        InstData::Jump { .. } | InstData::Brif { .. } | InstData::Switch { .. } => {
                            let cond_uses_p = match *f.inst(u) {
                                InstData::Brif { cond, .. } => f.resolve(cond) == p,
                                InstData::Switch { arg, .. } => f.resolve(arg) == p,
                                _ => false,
                            };
                            if cond_uses_p {
                                ok = false;
                                break;
                            }
                            for e in 0..num_edges(f, u) {
                                let bc = edge(f, u, e);
                                for (ai, &av) in f.list(bc.args).iter().enumerate() {
                                    if f.resolve(av) == p && !(bc.block == b && ai == k) {
                                        ok = false;
                                        break;
                                    }
                                }
                                if !ok {
                                    break;
                                }
                            }
                            if !ok {
                                break;
                            }
                        }
                        _ => {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok && (!lo_users.is_empty() || !hi_users.is_empty() || !lo_masks.is_empty() || !hi_masks.is_empty()) {
                    split_one = Some((b, k, p, lo_users, hi_shifts, hi_users, lo_masks, hi_masks, SmallVec::<[(Block, Inst, usize); 4]>::from_slice(inc_into(b))));
                    break 'find;
                }
            }
        }
        let Some((b, k, p, lo_users, hi_shifts, hi_users, lo_masks, hi_masks, edges)) = split_one else {
            break;
        };
        let hi_idx = f.blocks[b.index()].params.len();
        let p_lo = f.make_value(Type::I32, ValueDef::Param(b, k as u16));
        let p_hi = f.make_value(Type::I32, ValueDef::Param(b, hi_idx as u16));
        f.blocks[b.index()].params[k] = p_lo;
        f.blocks[b.index()].params.push(p_hi);

        let materialize_half = |f: &mut Function, pb: Block, h: PackedHalf| -> Value {
            let pos = f.blocks[pb.index()].insts.len() - 1;
            match h {
                PackedHalf::Const(c) => {
                    let (ci, cv) = make_const(f, Type::I32, c as u128).unwrap();
                    f.blocks[pb.index()].insts.insert(pos, ci);
                    cv
                }
                PackedHalf::Val(v) => {
                    if f.value_type(v) == Type::I32 {
                        v
                    } else {
                        let (ei, ev) = make1(f, InstData::Unary { op: UnaryOp::Uext, ty: Type::I32, arg: v }, Type::I32);
                        f.blocks[pb.index()].insts.insert(pos, ei);
                        ev
                    }
                }
                PackedHalf::Trunc(v) => {
                    if v == p {
                        p_lo
                    } else {
                        let (ti, tv) = make1(f, InstData::Unary { op: UnaryOp::Trunc, ty: Type::I32, arg: v }, Type::I32);
                        f.blocks[pb.index()].insts.insert(pos, ti);
                        tv
                    }
                }
                PackedHalf::HiOf(v) => {
                    if v == p {
                        p_hi
                    } else {
                        let (c32i, c32v) = make_const(f, Type::I64, 32).unwrap();
                        let (shi, shv) = make1(f, InstData::Binary { op: BinaryOp::Ushr, args: [v, c32v] }, Type::I64);
                        let (ti, tv) = make1(f, InstData::Unary { op: UnaryOp::Trunc, ty: Type::I32, arg: shv }, Type::I32);
                        f.blocks[pb.index()].insts.splice(pos..pos, [c32i, shi, ti]);
                        tv
                    }
                }
            }
        };

        for (pb, t, e) in edges {
            let old_args: SmallVec<[Value; 8]> = SmallVec::from_slice(f.list(edge(f, t, e).args));
            let arg = f.resolve(old_args[k]);
            let (lo_v, hi_v) = if arg == p {
                (p_lo, p_hi)
            } else if let Some((lo_h, hi_h)) = unpack_i64_pair(f, arg) {
                (materialize_half(f, pb, lo_h), materialize_half(f, pb, hi_h))
            } else if let Some((_, c)) = iconst_of(f, arg) {
                (
                    materialize_half(f, pb, PackedHalf::Const(c as u32)),
                    materialize_half(f, pb, PackedHalf::Const((c >> 32) as u32)),
                )
            } else {
                let pos = f.blocks[pb.index()].insts.len() - 1;
                let (li, lv) = make1(f, InstData::Unary { op: UnaryOp::Trunc, ty: Type::I32, arg }, Type::I32);
                let (c32i, c32v) = make_const(f, Type::I64, 32).unwrap();
                let (shi, shv) = make1(f, InstData::Binary { op: BinaryOp::Ushr, args: [arg, c32v] }, Type::I64);
                let (hi, hv) = make1(f, InstData::Unary { op: UnaryOp::Trunc, ty: Type::I32, arg: shv }, Type::I32);
                f.blocks[pb.index()].insts.splice(pos..pos, [li, c32i, shi, hi]);
                (lv, hv)
            };
            let mut new_args = old_args;
            new_args[k] = lo_v;
            new_args.push(hi_v);
            let bc = f.block_call(b, &new_args);
            *edge_mut(f, t, e) = bc;
        }

        let mut dead_insts: SmallVec<[Inst; 4]> = hi_shifts;
        for u in lo_users {
            if let InstData::Unary { op: UnaryOp::Trunc, ty, arg } = &mut f.insts[u.index()] {
                if *ty == Type::I32 {
                    f.replace_uses(f.first_result(u), p_lo);
                    dead_insts.push(u);
                } else {
                    *arg = p_lo;
                }
            }
        }
        for u in hi_users {
            if let InstData::Unary { op: UnaryOp::Trunc, ty, arg } = &mut f.insts[u.index()] {
                if *ty == Type::I32 {
                    f.replace_uses(f.first_result(u), p_hi);
                    dead_insts.push(u);
                } else {
                    *arg = p_hi;
                }
            }
        }
        for u in lo_masks {
            f.insts[u.index()] = InstData::Unary { op: UnaryOp::Uext, ty: Type::I64, arg: p_lo };
        }
        for u in hi_masks {
            let (ei, ev) = make1(f, InstData::Unary { op: UnaryOp::Uext, ty: Type::I64, arg: p_hi }, Type::I64);
            let (ci, cv) = make_const(f, Type::I64, 32).unwrap();
            let (si, sv) = make1(f, InstData::Binary { op: BinaryOp::Ishl, args: [ev, cv] }, Type::I64);
            'find_u: for &blk in &f.layout {
                if let Some(pos) = f.blocks[blk.index()].insts.iter().position(|&x| x == u) {
                    f.blocks[blk.index()].insts.splice(pos..pos, [ei, ci, si]);
                    break 'find_u;
                }
            }
            f.replace_uses(f.first_result(u), sv);
            dead_insts.push(u);
        }
        if !dead_insts.is_empty() {
            for &blk in &f.layout {
                let insts = &mut f.blocks[blk.index()].insts;
                if insts.iter().any(|i| dead_insts.contains(i)) {
                    insts.retain(|i| !dead_insts.contains(i));
                }
            }
        }
        resolve_aliases(f);
        any_changed = true;
    }
    any_changed
}

/// Strict nonzero evidence for Wave 30.3 (Lean T20):
/// accepts `NonNull`, nonzero constants, positive `deref_args`/`ro_args`,
/// zero-offset `StackAddr`, non-weak `TlsAddr`, non-weak zero-offset `SymbolAddr`,
/// and recursive `Uext`/`Sext`/`Bor`/`Select` combinations (excluding
/// arbitrary-offset address arithmetic and weak imports that may resolve to 0).
fn strict_known_nonzero(f: &Function, decls: &ModuleDecls, v: Value, depth: u32) -> bool {
    let v = f.resolve(v);
    if let ValueDef::Param(b, idx) = f.values[v.index()].def {
        return f.entry_block() == Some(b)
            && f.deref_args.iter().chain(&f.ro_args).any(|&(i, n)| i == u32::from(idx) && n > 0);
    }
    match f.value_inst_data(v) {
        Some(&InstData::Iconst { ty, imm }) => ty.is_int() && mask(ty, imm as i128 as u128) != 0,
        Some(InstData::Unary { op: UnaryOp::NonNull, .. }) => true,
        Some(&InstData::TlsAddr { data }) => decls.data(data).linkage != Linkage::WeakImport,
        Some(&InstData::StackAddr { offset: 0, .. }) => true,
        Some(&InstData::SymbolAddr { sym, offset: 0 }) => {
            let linkage = match sym {
                Symbol::Func(id) => decls.func(id).linkage,
                Symbol::Data(id) => decls.data(id).linkage,
            };
            linkage != Linkage::WeakImport
        }
        Some(&InstData::Unary { op: UnaryOp::Uext | UnaryOp::Sext, arg, .. }) if depth < 4 => {
            strict_known_nonzero(f, decls, arg, depth + 1)
        }
        Some(&InstData::Select { args: [a, b], .. }) if depth < 4 => {
            strict_known_nonzero(f, decls, a, depth + 1) && strict_known_nonzero(f, decls, b, depth + 1)
        }
        Some(&InstData::Binary { op: BinaryOp::Bor, args: [a, b] }) if depth < 4 => {
            strict_known_nonzero(f, decls, a, depth + 1) || strict_known_nonzero(f, decls, b, depth + 1)
        }
        _ => false,
    }
}

/// Wave 30.3 (Lean T19–T24): Canonicalizes incoming `NonNull`/nonzero arguments of
/// zero-test-only integer block parameters (`Option<NonNull<T>>::is_some()`,
/// `HashMap::contains_key`, etc.) to constant `1`, allocating fresh `ValueList`s
/// (never mutating shared pooled lists in place) and inserting constants at
/// `f.end_insert_pos(pred)` to preserve `Invoke` adjacency.
fn canonicalize_zero_only_params(f: &mut Function, cx: &PassCtx) -> bool {
    let Some(entry) = f.entry_block() else { return false };
    let nvals = f.values.len();
    let mut is_cand = vec![false; nvals];
    let mut has_any_cand = false;
    for &b in &f.layout {
        if b == entry {
            continue;
        }
        for &p in f.block_params(b) {
            if f.value_type(p).is_int() {
                is_cand[p.index()] = true;
                has_any_cand = true;
            }
        }
    }
    if !has_any_cand {
        return false;
    }

    // Exhaustive live-function use classification: reject any param used outside
    // direct `Brif` cond, `Icmp(Eq|Ne, p, 0)`, or `Select` cond (excluding `p` in
    // any destination arg, self-cmp `icmp p, p`, or select data arm).
    let mut seen_use = vec![false; nvals];
    let mut bad_use = vec![false; nvals];
    let mut switch_ref_uses: rustc_hash::FxHashMap<SwitchRef, u32> = rustc_hash::FxHashMap::default();
    for &b in &f.layout {
        for &i in f.block_insts(b) {
            if let InstData::Switch { table, .. } = *f.inst(i) {
                *switch_ref_uses.entry(table).or_insert(0) += 1;
            }
            // Any appearance in a successor edge argument disqualifies the param
            // (covers self-loops, forwarding edges, and `brif p, b1(p), b2`).
            f.for_each_dest(i, |bc| {
                for &a in f.list(bc.args) {
                    let a = f.resolve(a);
                    if is_cand[a.index()] {
                        bad_use[a.index()] = true;
                    }
                }
            });
            match *f.inst(i) {
                InstData::Brif { cond, .. } => {
                    let c = f.resolve(cond);
                    if is_cand[c.index()] {
                        seen_use[c.index()] = true;
                    }
                }
                InstData::Icmp { cc: IntCC::Eq | IntCC::Ne, args: [x, y] } => {
                    let (x, y) = (f.resolve(x), f.resolve(y));
                    if x == y {
                        if is_cand[x.index()] {
                            bad_use[x.index()] = true;
                        }
                    } else if iconst_of(f, y).is_some_and(|(_, k)| k == 0) {
                        if is_cand[x.index()] {
                            seen_use[x.index()] = true;
                        }
                    } else if iconst_of(f, x).is_some_and(|(_, k)| k == 0) {
                        if is_cand[y.index()] {
                            seen_use[y.index()] = true;
                        }
                    } else {
                        if is_cand[x.index()] {
                            bad_use[x.index()] = true;
                        }
                        if is_cand[y.index()] {
                            bad_use[y.index()] = true;
                        }
                    }
                }
                InstData::Select { cond, args: [t, e] } => {
                    let (c, t, e) = (f.resolve(cond), f.resolve(t), f.resolve(e));
                    if is_cand[t.index()] {
                        bad_use[t.index()] = true;
                    }
                    if is_cand[e.index()] {
                        bad_use[e.index()] = true;
                    }
                    if is_cand[c.index()] {
                        seen_use[c.index()] = true;
                    }
                }
                _ => {
                    f.for_each_arg(i, |a| {
                        let a = f.resolve(a);
                        if is_cand[a.index()] {
                            bad_use[a.index()] = true;
                        }
                    });
                }
            }
        }
    }

    let mut eligible = vec![false; nvals];
    let mut any_eligible = false;
    for idx in 0..nvals {
        if is_cand[idx] && seen_use[idx] && !bad_use[idx] {
            eligible[idx] = true;
            any_eligible = true;
        }
    }
    if !any_eligible {
        return false;
    }

    // Rewrite eligible incoming arguments on every live predecessor terminator,
    // allocating a fresh `ValueList` per modified `BlockCall` (Lean T22) and
    // inserting `iconst 1` at `f.end_insert_pos(pred)` (Lean T23).
    let mut changed = false;
    let layout_snapshot: Vec<Block> = f.layout.clone();
    for pred in layout_snapshot {
        let Some(term) = f.terminator(pred) else { continue };
        let mut pred_ones: SmallVec<[(Type, Value); 4]> = SmallVec::new();
        let mut get_one = |f: &mut Function, ty: Type| -> Option<Value> {
            if let Some(&(_, v)) = pred_ones.iter().find(|&&(t, _)| t == ty) {
                return Some(v);
            }
            let (ci, cv) = make_const(f, ty, 1)?;
            let at = f.end_insert_pos(pred);
            f.blocks[pred.index()].insts.insert(at, ci);
            pred_ones.push((ty, cv));
            Some(cv)
        };
        let mut rewrite_bc = |f: &mut Function, bc: BlockCall| -> Option<BlockCall> {
            let params = f.block_params(bc.block);
            if params.is_empty() {
                return None;
            }
            let old_args = f.list(bc.args);
            if old_args.len() != params.len() {
                return None;
            }
            let mut updates: SmallVec<[(usize, Type); 4]> = SmallVec::new();
            for (pi, (&pv, &av)) in params.iter().zip(old_args).enumerate() {
                if !eligible[pv.index()] {
                    continue;
                }
                let a = f.resolve(av);
                if iconst_of(f, a).is_some_and(|(_, k)| k == 0 || k == 1) {
                    continue;
                }
                if strict_known_nonzero(f, cx.decls, a, 0) {
                    updates.push((pi, f.value_type(pv)));
                }
            }
            if updates.is_empty() {
                return None;
            }
            let mut new_args: SmallVec<[Value; 8]> = f.list(bc.args).iter().copied().collect();
            let mut did_any = false;
            for (pi, ty) in updates {
                if let Some(one_v) = get_one(f, ty) {
                    new_args[pi] = one_v;
                    did_any = true;
                }
            }
            if !did_any {
                return None;
            }
            let fresh = f.make_list(&new_args);
            Some(BlockCall { block: bc.block, args: fresh })
        };

        match *f.inst(term) {
            InstData::Jump { dest } => {
                if let Some(nd) = rewrite_bc(f, dest) {
                    *f.inst_mut(term) = InstData::Jump { dest: nd };
                    changed = true;
                }
            }
            InstData::Brif { cond, then_dest, else_dest } => {
                let nt = rewrite_bc(f, then_dest);
                let ne = rewrite_bc(f, else_dest);
                if nt.is_some() || ne.is_some() {
                    *f.inst_mut(term) = InstData::Brif {
                        cond,
                        then_dest: nt.unwrap_or(then_dest),
                        else_dest: ne.unwrap_or(else_dest),
                    };
                    changed = true;
                }
            }
            InstData::Invoke { normal, unwind, catch } => {
                let nn = rewrite_bc(f, normal);
                let nu = rewrite_bc(f, unwind);
                if nn.is_some() || nu.is_some() {
                    *f.inst_mut(term) = InstData::Invoke {
                        normal: nn.unwrap_or(normal),
                        unwind: nu.unwrap_or(unwind),
                        catch,
                    };
                    changed = true;
                }
            }
            InstData::Switch { table, .. } if switch_ref_uses.get(&table).copied() == Some(1) => {
                let def = f.switches[table.index()].default;
                let nd = rewrite_bc(f, def);
                let ncases = f.switches[table.index()].cases.len();
                let mut case_updates: SmallVec<[(usize, BlockCall); 4]> = SmallVec::new();
                for ci in 0..ncases {
                    let bc = f.switches[table.index()].cases[ci].1;
                    if let Some(nbc) = rewrite_bc(f, bc) {
                        case_updates.push((ci, nbc));
                    }
                }
                if let Some(nd) = nd {
                    f.switches[table.index()].default = nd;
                    changed = true;
                }
                for (ci, nbc) in case_updates {
                    f.switches[table.index()].cases[ci].1 = nbc;
                    changed = true;
                }
            }
            _ => {}
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Val, check_refines, run_outcome};
    use crate::OptLevel;
    use forge_ir::{parse::parse_module, verify::verify_module};

    #[test]
    fn div_ceil_needs_a_nonwrapping_bias_and_matching_remainder() {
        for (bound, modulus, folded) in [(249, 7, true), (250, 7, false), (249, 5, false)] {
            let orig = parse_module(&format!(r#"
func @f(i8) -> i8 export {{
block0(a: i8):
  limit = iconst.i8 {bound}
  x = umin a, limit
  d = iconst.i8 7
  q = udiv x, d
  m = iconst.i8 {modulus}
  r = urem x, m
  zero = iconst.i8 0
  c = icmp ugt r, zero
  brif c, block1, block2(q)
block1:
  one = iconst.i8 1
  rounded = iadd q, one
  jump block2(rounded)
block2(result: i8):
  return result
}}
"#)).unwrap();
            let mut m = orig.clone();
            let id = m.decls.func_by_name("f").unwrap();
            let f = m.bodies[id.index()].as_mut().unwrap();
            assert_eq!(fold_branches(f), folded);
            simplify(f);
            verify_module(&m).unwrap();
            for x in 0..=255 {
                let args = [Val::new(Type::I8, x)];
                check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
            }
        }
    }

    /// Runs [`fold_branches_inner`] (after `licm` when asked) on `@f(x, h)`
    /// and checks it refines the original; returns whether the block at
    /// layout position `b` now jumps. `h == 0` is undefined when `h` is
    /// declared nonzero (`deref_args 1 0`), and without `licm` when a
    /// `nonnull` of it runs on every path.
    fn fold_zero_test(src: &str, licm: bool, b: usize) -> bool {
        let orig = parse_module(src).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &orig.decls, level: crate::OptLevel::O3, attrs: None };
        let f = m.bodies[id.index()].as_mut().unwrap();
        if licm {
            assert!(crate::licm::licm(f, &cx), "{f}");
        }
        fold_branches_inner(f, Some(&cx));
        let jumps = matches!(f.insts[f.terminator(f.layout[b]).unwrap().index()], InstData::Jump { .. });
        verify_module(&m).unwrap();
        let ub_h0 = src.contains("deref_args 1 0") || (!licm && src.contains("nonnull.i32 h"));
        for (x, h) in [(0u128, 0u128), (0, 3), (5, 0), (5, 5), (9, 3)] {
            if ub_h0 && h == 0 {
                continue;
            }
            let args = [Val::new(Type::I32, x), Val::new(Type::I32, h)];
            check_refines(&run_outcome(&orig, id, &args, 1000), &run_outcome(&m, id, &args, 1000)).unwrap();
        }
        jumps
    }

    #[test]
    fn a_zero_test_before_an_equality_with_a_nonzero_value_goes() {
        // `opt == Some(p)` with a 0 niche: `opt != 0 && opt == p`.
        let src = |facts: &str, pre: &str, at_test: &str, test: &str, cmp: &str| format!(r#"
func @f(i32, i32) -> i32 export {{
{facts}
block0(x: i32, h: i32):
  z = iconst.i32 0
  {pre}
  jump block1
block1:
  {at_test}
  {test}
block2:
  {cmp}
block3:
  k = iconst.i32 7
  return k
block4:
  return x
}}
"#);
        let ne = "brif x, block2, block3";
        let eqz = "t = icmp eq x, z\n  brif t, block3, block2";
        let eq = "c = icmp eq x, y\n  brif c, block4, block3";
        for (pre, at_test, test, cmp, folded) in [
            ("y = nonnull.i32 h", "", ne, eq, true),
            ("y = iconst.i32 5", "", ne, eq, true),
            ("y = iconst.i32 5", "", eqz, eq, true),
            ("y = iconst.i32 5", "", ne, "c = icmp ne y, x\n  brif c, block3, block4", true),
            ("n = nonnull.i32 h\n  y = bor n, h", "", ne, eq, true),
            ("y = iadd h, h", "", ne, eq, false),
            ("y = nonnull.i32 x", "", ne, eq, false),
            // A `NonZero` argument compared in the entry block.
            ("", "y = nonnull.i32 h", ne, eq, true),
            ("", "n = nonnull.i32 h\n  y = bor n, h", eqz, eq, true),
            // The comparison's unequal edge differs from the zero edge.
            ("y = iconst.i32 5", "", ne, "c = icmp eq x, y\n  brif c, block4, block4", false),
            ("y = iconst.i32 5", "", ne, "c = icmp eq x, y\n  brif c, block3, block4", false),
        ] {
            // `h` nonzero for the whole call is a proof; a `nonnull` of it is
            // not, wherever it stands (see `nonzero_anywhere`).
            for (facts, sure) in [("  deref_args 1 0", true), ("", false)] {
                let folded = folded && (sure || !(pre.contains("nonnull") || at_test.contains("nonnull")));
                assert_eq!(fold_zero_test(&src(facts, pre, at_test, test, cmp), false, 1), folded, "{facts} | {pre} | {at_test} | {test} | {cmp}");
            }
        }
    }

    #[test]
    fn a_zero_test_stays_when_the_comparison_block_does_more_or_is_colder() {
        let src = |zero_args: &str, extra: &str, cold: &str| format!(r#"
func @f(i32, i32) -> i32 export {{
  ss0 = slot 4 align 4
block0(x: i32, h: i32):
  y = iconst.i32 5
  s = stack_addr ss0
  store h, s
  jump block1
block1:
  brif x, block2, block3({zero_args})
block2:{cold}
  {extra}
  c = icmp eq x, y
  brif c, block4, block3(h)
block3(r: i32):
  v = load.i32 s
  w = iadd r, v
  return w
block4:
  return x
}}
"#);
        for (zero_args, extra, cold, folded) in [
            ("h", "", "", true),
            ("x", "", "", false),
            ("h", "store y, s", "", false),
            ("h", "", " cold", false),
        ] {
            assert_eq!(fold_zero_test(&src(zero_args, extra, cold), false, 1), folded, "{zero_args} | {extra} | {cold}");
        }
    }

    #[test]
    fn a_zero_test_stays_for_a_nonnull_licm_hoisted_out_of_its_guard() {
        // `y` is only sure when `x != 0`; `licm` moves it (and the
        // comparison) to the preheader, where the fold must not trust it.
        let src = |facts: &str, header: &str, at_test: &str, guarded: &str| format!(r#"
func @f(i32, i32) -> i32 export {{
{facts}
block0(x: i32, h: i32):
  zero = iconst.i32 0
  jump block1(zero)
block1(i: i32):
  {header}
  jump block6
block6:
  {at_test}
  brif x, block2, block3
block2:
  {guarded}
  c = icmp eq x, y
  brif c, block4, block3
block3:
  one = iconst.i32 1
  i2 = iadd i, one
  n = iconst.i32 3
  c2 = icmp ult i2, n
  brif c2, block1(i2), block5
block4:
  return x
block5:
  k = iconst.i32 7
  return k
}}
"#);
        let y = "y = nonnull.i32 h";
        for (header, at_test, guarded, licm) in [("", "", y, true), (y, "", "", false), ("", y, "", false)] {
            assert!(!fold_zero_test(&src("", header, at_test, guarded), licm, 2));
            // Sure on every trip, and wherever `licm` puts the marker.
            assert!(fold_zero_test(&src("  deref_args 1 0", header, at_test, guarded), licm, 2));
        }
    }

    #[test]
    fn a_dropped_zero_test_gives_the_comparison_block_its_count() {
        let mut m = parse_module(r#"
func @f(i32) -> i32 export {
block0(x: i32):
  y = iconst.i32 5
  brif x, block1, block2
block1:
  c = icmp eq x, y
  brif c, block3, block2
block2:
  k = iconst.i32 7
  return k
block3:
  return x
}
"#).unwrap();
        let orig = m.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &orig.decls, level: crate::OptLevel::O3, attrs: None };
        let f = m.bodies[id.index()].as_mut().unwrap();
        f.pgo_block_counts = vec![100, 30, 75, 25];
        assert!(fold_branches_inner(f, Some(&cx)));
        assert_eq!(f.pgo_block_counts, vec![100, 100, 75, 25], "{f}");
    }

    /// A `nonnull` proves nothing where it stands: it is pure, and passes
    /// move it above the check that guards it. Runs `passes`, then the O3
    /// pipeline, on a call of `@f` that is defined because that check fails
    /// (`None`: it ends in `trap 7`).
    fn defined_with_a_zero_handle(src: &str, passes: &[&str], args: &[u128], want: Option<u128>) {
        let orig = parse_module(src).unwrap();
        let id = orig.decls.func_by_name("f").unwrap();
        let args: Vec<Val> = args.iter().map(|&a| Val::new(Type::I32, a)).collect();
        let before = run_outcome(&orig, id, &args, 1000);
        assert_eq!(before.result, want.map(|k| vec![Val::new(Type::I32, k)]).ok_or(forge_interp::Trap::User(7)));
        let mut m = orig.clone();
        m.decls.x86_64 = true;
        let decls = m.decls.clone();
        let cx = PassCtx { decls: &decls, level: crate::OptLevel::O3, attrs: None };
        for p in passes {
            crate::run_pass(p, m.bodies[id.index()].as_mut().unwrap(), &cx);
            verify_module(&m).unwrap();
        }
        check_refines(&before, &run_outcome(&m, id, &args, 1000)).unwrap_or_else(|e| panic!("{passes:?}: {e}\n{m}"));
        let mut m = orig.clone();
        crate::optimize_module(&mut m, crate::OptLevel::O3);
        check_refines(&before, &run_outcome(&m, id, &args, 1000)).unwrap_or_else(|e| panic!("O3: {e}\n{m}"));
    }

    /// `y` is only built on trips where `x != 0`.
    const GUARDED_LOOP: &str = r#"
func @f(i32, i32, i32, i32) -> i32 export {
block0(x: i32, h: i32, w: i32, t: i32):
  zero = iconst.i32 0
  jump block1(zero, zero)
block1(i: i32, n: i32):
  k = TRIPS
  c = icmp ult i, k
  brif c, block2, block7
block2:
  brif x, block3, block5
block3:
  y = nonnull.i32 h
  e = icmp eq x, y
  brif e, block4, block5
block4:
  one = iconst.i32 1
  a = iadd n, one
  jump block6(a)
block5:
  ten = iconst.i32 10
  b = iadd n, ten
  jump block6(b)
block6(m: i32):
  s = iconst.i32 1
  i2 = iadd i, s
  jump block1(i2, m)
block7:
  EXIT
}
"#;

    #[test]
    fn a_zero_test_stays_for_a_hoisted_nonnull_once_its_loop_is_unrolled() {
        // One trip: the preheader even merges into the block of the test.
        for trips in [1u128, 3] {
            let src = GUARDED_LOOP.replace("TRIPS", &format!("iconst.i32 {trips}")).replace("EXIT", "return n");
            defined_with_a_zero_handle(&src, &["licm", "unroll"], &[0, 0, 0, 0], Some(10 * trips));
        }
    }

    #[test]
    fn a_zero_test_stays_for_a_hoisted_nonnull_reused_after_the_loop() {
        let exit = "brif w, block8, block10\nblock8:\n  y2 = nonnull.i32 h\n  e2 = icmp eq w, y2\n  brif e2, block9, block10\nblock9:\n  k9 = iconst.i32 1000\n  return k9\nblock10:\n  return n";
        let src = GUARDED_LOOP.replace("TRIPS", "bor t, zero").replace("EXIT", exit);
        defined_with_a_zero_handle(&src, &["licm", "cse", "cfg_simplify"], &[0, 0, 0, 2], Some(20));
    }

    #[test]
    fn a_zero_test_stays_for_a_nonnull_hoisted_over_a_call_that_may_not_return() {
        let src = r#"
func @chk(i32) local noinline {
block0(v: i32):
  brif v, block1, block2
block1:
  return
block2:
  trap 7
}
func @f(i32, i32) -> i32 export {
block0(x: i32, h: i32):
  brif x, block1, block3
block1:
  y = nonnull.i32 h
  e = icmp eq x, y
  brif e, block2, block3
block2:
  k = iconst.i32 1000
  return k
block3:
  call @chk(h)
  y2 = nonnull.i32 h
  k3 = iconst.i32 3
  r = imul y2, k3
  return r
}
"#;
        defined_with_a_zero_handle(src, &["hoist", "cfg_simplify"], &[0, 5], Some(15));
        defined_with_a_zero_handle(src, &["hoist", "cfg_simplify"], &[0, 0], None);
    }

    #[test]
    fn a_zero_test_stays_for_a_nonnull_moved_by_a_range_check_merge() {
        let src = r#"
decl @tick(i32) import
func @f(i32, i32, i32) -> i32 export {
block0(x: i32, h: i32, w: i32):
  z = iconst.i32 0
  a = icmp sge w, z
  brif a, block1, block3
block1:
  y = nonnull.i32 h
  m = iconst.i32 255
  b = band y, m
  c = icmp slt w, b
  brif c, block2, block3
block2:
  k = iconst.i32 500
  return k
block3:
  call @tick(x)
  brif x, block4, block6
block4:
  y2 = nonnull.i32 h
  e = icmp eq x, y2
  brif e, block5, block6
block5:
  k5 = iconst.i32 1000
  return k5
block6:
  k6 = iconst.i32 6
  return k6
}
"#;
        defined_with_a_zero_handle(src, &["jump_thread", "cse", "cfg_simplify"], &[0, 0, 0xffff_ffff], Some(6));
    }

    #[test]
    fn shared_return_keeps_frame_teardown_and_exposes_a_tail_call() {
        let make_module = |frame, cases| {
            let (slot, setup, value) = if frame {
                ("ss0 = slot 8 align 8", "slot = stack_addr ss0\n  store x, slot", "load.i64 slot")
            } else {
                ("", "", "imul x, tag")
            };
            parse_module(&format!(r#"
func @callee(i64) -> i64 local {{
block0(x: i64):
  return x
}}
func @f(i64, i64) -> i64 export {{
  {slot}
block0(tag: i64, x: i64):
  {setup}
  switch tag, block1 [{cases}]
block1:
  a = {value}
  jump block5(a)
block2:
  b = iadd x, tag
  jump block5(b)
block3:
  c = isub x, tag
  jump block5(c)
block4:
  d = call @callee(x)
  jump block5(d)
block5(v: i64):
  return v
}}
"#)).unwrap()
        };
        let cases = "1: block2, 2: block3, 3: block4";
        let orig = make_module(true, cases);
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let f = m.bodies[id.index()].as_mut().unwrap();
        let blocks = f.layout.clone();
        assert!(simplify(f));
        for &b in &blocks[1..4] {
            assert!(matches!(*f.inst(f.terminator(b).unwrap()), InstData::Jump { dest } if dest.block == blocks[5]));
        }
        let &[call, ret] = f.block_insts(blocks[4]) else { panic!("the call should return directly") };
        assert!(f.inst(call).is_call());
        assert!(matches!(f.inst(ret), InstData::Return { args } if f.list(*args) == [f.first_result(call)]));
        verify_module(&m).unwrap();
        for tag in 0..=4 {
            let args = [Val::i64(tag), Val::i64(9)];
            check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
        }

        // A function without stack slots or a two-way exit still gets local returns.
        for (frame, cases) in [(false, cases), (true, "1: block2")] {
            let mut m = make_module(frame, cases);
            let f = m.bodies[id.index()].as_mut().unwrap();
            let arm = f.layout[2];
            simplify(f);
            assert!(matches!(f.inst(f.terminator(arm).unwrap()), InstData::Return { .. }));
            verify_module(&m).unwrap();
        }
    }

    #[test]
    fn shared_return_exposes_indirect_tail_call_through_nonnull() {
        let mut m = parse_module(r#"
func @f(i64, i64, i64) -> i8 export {
  ss0 = slot 8 align 8
  sig0 = (i64) -> i8
block0(tag: i64, fp: i64, x: i64):
  slot = stack_addr ss0
  store x, slot
  switch tag, block1 [1: block2, 2: block3, 3: block4]
block1:
  a = iconst.i8 1
  jump block5(a)
block2:
  b = iconst.i8 2
  jump block5(b)
block3:
  c = iconst.i8 3
  jump block5(c)
block4:
  d = call_indirect sig0, fp(x)
  e = nonnull.i8 d
  jump block5(e)
block5(v: i8):
  return v
}
"#).unwrap();
        let id = m.decls.func_by_name("f").unwrap();
        let f = m.bodies[id.index()].as_mut().unwrap();
        let blocks = f.layout.clone();
        assert!(simplify(f));
        let &[call, nn, ret] = f.block_insts(blocks[4]) else {
            panic!("the indirect call + nonnull should return directly");
        };
        assert!(matches!(f.inst(call), InstData::CallIndirect { .. }));
        assert!(matches!(f.inst(nn), InstData::Unary { op: UnaryOp::NonNull, .. }));
        assert!(matches!(f.inst(ret), InstData::Return { args } if f.list(*args) == [f.first_result(nn)]));
        verify_module(&m).unwrap();
    }

    fn check_switch(ty: Type, cases: &str, expected: &str, inputs: impl IntoIterator<Item = u64>) {
        let src = format!(r#"
func @f({ty}, i64, i64) -> i64 export {{
block0(tag: {ty}, yes: i64, no: i64):
  switch tag, block1(no) [{cases}]
block1(result: i64):
  return result
}}
"#);
        let orig = parse_module(&src).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let f = m.bodies[id.index()].as_mut().unwrap();
        fold_branches(f);
        let text = forge_ir::print::function_to_string(f, None);
        assert!(text.contains(expected), "{cases}\n{text}");
        assert_eq!(text.contains("switch "), expected == "switch ", "{text}");
        assert!(!fold_branches(f), "{text}");
        verify_module(&m).unwrap();
        for n in inputs {
            let args = [Val::new(ty, n as u128), Val::i64(37), Val::i64(-5)];
            check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
        }
    }

    /// One arm per variant that all compute the same reference
    /// (`A(d) | B(d) | C(d) => Some(d)`), the rest `None`.
    const UPCAST_MATCH: &str = r#"
func @f(i8, i64) -> i64 export {
block0(tag: i8, idx: i64):
  switch tag, DEFAULT [0: block4, 1: block4, 2: block1, 3: block2, 4: block3, 5: block4, 6: block4]
block1:
  k1 = iconst.i64 70373039144984
  a1 = iadd idx, k1
  jump block5(a1)
block2:
  k2 = iconst.i64 70373039144984
  a2 = iadd idx, k2
  jump block5(a2)
block3:
  k3 = iconst.i64 70373039144984
  a3 = iadd idx, k3
  jump block5(a3)
block4:
  z = iconst.i64 0
  jump block5(z)
block5(r: i64):
  return r
block9: cold
  trap 1
}
"#;

    fn check_upcast(default: &str, traps: bool, expected: &str, inputs: impl IntoIterator<Item = u64>) {
        let mut orig = parse_module(&UPCAST_MATCH.replace("DEFAULT", default)).unwrap();
        orig.decls.unreachable_traps = traps;
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let f = m.bodies[id.index()].as_mut().unwrap();
        let mut rounds = 0;
        while fold_branches_inner(f, None) {
            rounds += 1;
            assert!(rounds < 4);
        }
        if traps {
            // Two places left and the trap: a switch until inlining is done.
            assert!(forge_ir::print::function_to_string(f, None).contains("switch "));
            let cx = PassCtx { decls: &m.decls, level: OptLevel::O2, attrs: None };
            assert!(two_way_switches(f, &cx));
            assert!(!two_way_switches(f, &cx));
        }
        let text = forge_ir::print::function_to_string(f, None);
        assert!(text.contains(expected), "{text}");
        assert!(!text.contains("switch "), "{text}");
        verify_module(&m).unwrap();
        for n in inputs {
            let args = [Val::new(Type::I8, n as u128), Val::i64(37)];
            check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
        }
    }

    #[test]
    fn equal_arms_of_a_switch_become_one_range_test() {
        // The default is a real arm: the equal arms 2..=4 are one range.
        check_upcast("block4", false, "icmp ule", 0..=255);
        // The default never runs (Rust's `unreachable`): two places left.
        check_upcast("block9", true, "icmp ule", 0..=6);
    }

    /// `opt.unwrap_unchecked()` as Rust lowers it: `None` and the default are
    /// both `trap 1`, so `Some` is the only place left.
    #[test]
    fn a_switch_with_one_live_arm_keeps_its_trap_edge() {
        let src = r#"
unreachable_traps
func @f(i64, i64) -> i64 export {
block0(tag: i64, x: i64):
  switch tag, block1 [0: block2, 1: block3]
block1: cold
  trap 1
block2: cold
  trap 1
block3:
  return x
}
"#;
        let mut m = parse_module(src).unwrap();
        let id = m.decls.func_by_name("f").unwrap();
        let f = m.bodies[id.index()].as_mut().unwrap();
        for _ in 0..4 {
            fold_branches_inner(f, None);
        }
        let text = forge_ir::print::function_to_string(f, None);
        // It says that `tag` is not 0 (see the next test).
        assert!(!matches!(f.inst(f.terminator(f.layout[0]).unwrap()), InstData::Jump { .. }), "{text}");
        verify_module(&m).unwrap();
        let out = run_outcome(&m, id, &[Val::i64(1), Val::i64(37)], 100);
        check_refines(&run_outcome(&parse_module(src).unwrap(), id, &[Val::i64(1), Val::i64(37)], 100), &out).unwrap();
    }

    /// A helper that matches on a tag, then a test of the same tag in its
    /// caller (syn's `peek`, then the next `peek`). The edge the helper
    /// left by says that the tag is 3; a range test in the helper would
    /// only say that it is above 2, and the caller would test it again.
    #[test]
    fn a_tag_a_helper_matched_is_not_tested_again() {
        let src = r#"
unreachable_traps
func @is_group(i64) -> i8 local {
block0(p: i64):
  kind = load.i8 p
  switch kind, block1 [0: block2, 1: block2, 2: block2, 3: block3]
block1: cold
  trap 1
block2:
  no = iconst.i8 0
  return no
block3:
  n = load.i32 p+4
  z = iconst.i32 0
  yes = icmp ne n, z
  return yes
}
func @f(i64, i64) -> i64 export {
block0(p: i64, x: i64):
  a = call @is_group(p)
  brif a, block1, block4
block1:
  kind = load.i8 p
  three = iconst.i8 3
  group = icmp eq kind, three
  brif group, block2, block3
block2:
  r = imul x, x
  return r
block3:
  s = iadd x, x
  return s
block4:
  return x
}
"#;
        for level in [OptLevel::O1, OptLevel::O2, OptLevel::O3] {
            let orig = parse_module(src).unwrap();
            let mut m = orig.clone();
            crate::optimize_module(&mut m, level);
            verify_module(&m).unwrap();
            let id = m.decls.func_by_name("f").unwrap();
            let text = forge_ir::print::function_to_string(m.bodies[id.index()].as_ref().unwrap(), None);
            assert!(!text.contains("call ") && !text.contains("switch "), "{level:?}\n{text}");
            // The tag is tested once, as a range, and `block3` is dead.
            assert_eq!(text.matches("icmp ").count(), 1, "{level:?}\n{text}");
            assert!(!text.contains("iadd "), "{level:?}\n{text}");
        }
    }

    /// `iter.next().unwrap_unchecked()`, the continuation bytes of
    /// `str::chars()`: once `next` is inlined, its end test leads to
    /// `trap 1` on one side and goes away. The other test, whose `None` is a
    /// real exit, stays.
    #[test]
    fn unwrap_unchecked_of_an_inlined_next_drops_the_end_test() {
        let src = |none: &str| {
            format!(
                r#"
unreachable_traps
func @next(i64) -> i64 local {{
block0(it: i64):
  p = load.i64 it
  q = nonnull.i64 p
  end = load.i64 it+8
  done = icmp eq q, end
  brif done, block1, block2
block1:
  z = iconst.i64 0
  return z
block2:
  o = iconst.i64 1
  n = iadd q, o
  store n, it
  return q
}}
func @f(i64, i64) -> i64 export {{
  ss0 = slot 16 align 8
block0(p: i64, end: i64):
  it = stack_addr ss0
  store p, it
  store end, it+8
  item = call @next(it)
  z = iconst.i64 0
  some = icmp ne item, z
  tag = uext.i64 some
  switch tag, block1 [0: block2, 1: block3]
block1: cold
  trap 1
block2:{none}
block3:
  rest = load.i64 it
  r = imul item, rest
  return r
}}
"#
            )
        };
        for level in [OptLevel::O2, OptLevel::O3] {
            for (none, kept) in [(" cold\n  trap 1", false), ("\n  return z", true)] {
                let orig = parse_module(&src(none)).unwrap();
                let mut m = orig.clone();
                crate::optimize_module(&mut m, level);
                verify_module(&m).unwrap();
                let id = m.decls.func_by_name("f").unwrap();
                let text = forge_ir::print::function_to_string(m.bodies[id.index()].as_ref().unwrap(), None);
                assert!(!text.contains("call "), "{text}");
                assert_eq!(text.contains("brif ") || text.contains("select"), kept, "{level:?} {none}\n{text}");
                for (p, end) in [(8, 16), (8, 9), (8, 8), (1, 2)] {
                    if p != end || kept {
                        let args = [Val::i64(p), Val::i64(end)];
                        check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
                    }
                }
            }
        }
    }

    /// `first` is loaded again on a restart only; `block1` and `block2`
    /// look the same, but `block1`'s load is used past it, so the edge to
    /// `block2` must not run it (nor the edge to `block1` skip it).
    const RESTART_LOOP: &str = r#"
func @f(i64, i64) -> i64 export {
  ss0 = slot 8 align 8
block0(restart: i64, stop: i64):
  p = stack_addr ss0
  one = iconst.i64 1
  store one, p
  jump block1
block1:
  first = load.i64 p
  jump block3
block2:
  again = load.i64 p
  jump block3
block3:
  old = load.i64 p
  three = iconst.i64 3
  t = imul old, three
  store t, p
  done = icmp uge old, stop
  brif done, block5, block4
block4:
  r = icmp eq old, restart
  brif r, THEN, ELSE
block5:
  return first
}
"#;

    #[test]
    fn equal_arms_whose_values_are_used_outside_stay_apart() {
        for (then, other) in [("block1", "block2"), ("block2", "block1")] {
            let orig = parse_module(&RESTART_LOOP.replace("THEN", then).replace("ELSE", other)).unwrap();
            let mut m = orig.clone();
            let id = m.decls.func_by_name("f").unwrap();
            let f = m.bodies[id.index()].as_mut().unwrap();
            while fold_branches_inner(f, None) {}
            let restart_test = f.terminator(f.layout[4]).unwrap();
            assert!(matches!(f.inst(restart_test), InstData::Brif { .. }), "{}", forge_ir::print::function_to_string(f, None));
            for (restart, stop) in [(3, 27), (1, 9), (9, 81), (0, 5)] {
                let args = [Val::i64(restart), Val::i64(stop)];
                check_refines(&run_outcome(&orig, id, &args, 1000), &run_outcome(&m, id, &args, 1000)).unwrap();
            }
        }
    }

    /// Two arms, each the target of two cases, that compute the same and
    /// leave in one of the ways an arm can.
    #[test]
    fn equal_arms_merge_however_they_leave() {
        for (first, second, merged) in [
            ("jump block4(a)", "jump block4(b)", true),
            ("jump block4(a)", "jump block4(x)", false),
            ("jump block4(a)", "jump block5(b)", false),
            ("return a", "return b", true),
            ("return a", "return x", false),
            ("trap 1", "trap 1", true),
            ("trap 1", "trap 2", false),
            ("return a", "jump block4(b)", false),
            ("jump block4(a)", "trap 1", false),
            ("trap 1", "return b", false),
        ] {
            let orig = parse_module(&format!(
                "func @f(i8, i64) -> i64 export {{
block0(tag: i8, x: i64):
  switch tag, block1 [1: block2, 2: block3, 3: block2, 4: block3]
block1:
  return x
block2:
  a = imul x, x
  {first}
block3:
  b = imul x, x
  {second}
block4(v: i64):
  w = bxor v, x
  return w
block5(u: i64):
  return u
}}
"
            ))
            .unwrap();
            for counts in [vec![], vec![100, 10, 40, 30, 0, 0]] {
                let mut m = orig.clone();
                let id = m.decls.func_by_name("f").unwrap();
                let f = m.bodies[id.index()].as_mut().unwrap();
                let (b2, b3) = (f.layout[2], f.layout[3]);
                f.pgo_block_counts = vec![0; if counts.is_empty() { 0 } else { f.blocks.len() }];
                for (&b, &c) in f.layout.iter().zip(&counts) {
                    f.pgo_block_counts[b.index()] = c;
                }
                let InstData::Switch { table, .. } = *f.inst(f.terminator(f.layout[0]).unwrap()) else { unreachable!() };
                assert_eq!(merge_equal_arms(f, table, &mut Facts::Unknown), merged, "{first} | {second}");
                let targets: Vec<Block> = f.switches[table.index()].cases.iter().map(|c| c.1.block).collect();
                assert_eq!(targets, if merged { [b2; 4] } else { [b2, b3, b2, b3] }, "{first} | {second}");
                if !counts.is_empty() {
                    let moved = (f.pgo_block_counts[b2.index()], f.pgo_block_counts[b3.index()]);
                    assert_eq!(moved, if merged { (70, 0) } else { (40, 30) }, "{first} | {second}");
                }
                remove_unreachable_blocks(f);
                verify_module(&m).unwrap();
                for tag in 0..=5 {
                    let args = [Val::new(Type::I8, tag), Val::i64(37)];
                    check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
                }
            }
        }
    }

    /// Folds [`UPCAST_MATCH`] (default `block4`), edited by `edit` and with
    /// the blocks at `cold` in the layout cold, with counts `block0..=block5`
    /// `[100, 30, 20, 10, 40, 100]`; returns those of `block0..=block4`.
    fn upcast_with_counts(edit: impl Fn(&str) -> String, cold: &[usize]) -> (String, Vec<u64>) {
        let mut m = parse_module(&edit(&UPCAST_MATCH.replace("DEFAULT", "block4"))).unwrap();
        let id = m.decls.func_by_name("f").unwrap();
        let f = m.bodies[id.index()].as_mut().unwrap();
        f.pgo_entry_count = Some(100);
        f.pgo_block_counts = vec![0; f.blocks.len()];
        for (&b, c) in f.layout.iter().zip([100, 30, 20, 10, 40, 100]) {
            f.pgo_block_counts[b.index()] = c;
        }
        for &c in cold {
            f.blocks[f.layout[c].index()].cold = true;
        }
        while fold_branches_inner(f, None) {}
        verify_module(&m).unwrap();
        let f = m.bodies[id.index()].as_ref().unwrap();
        let counts = f.layout[..5].iter().map(|b| f.pgo_block_counts[b.index()]).collect();
        (forge_ir::print::function_to_string(f, None), counts)
    }

    #[test]
    fn merged_arms_keep_block_counts_and_cold_marks() {
        // Arms 3 and 4 run `block1`: it takes their counts.
        let (text, counts) = upcast_with_counts(|s| s.to_string(), &[]);
        assert_eq!(counts, [100, 60, 0, 0, 40], "{text}");
        // A cold arm is not merged with a hot one.
        let (text, counts) = upcast_with_counts(|s| s.to_string(), &[2]);
        assert!(text.contains("block2"), "{text}");
        assert_eq!(counts, [100, 40, 20, 0, 40], "{text}");
        // `block2` has another predecessor: its count would not all move.
        let (text, counts) = upcast_with_counts(|s| s.replace("block9: cold", "block6:\n  jump block2\nblock9: cold"), &[]);
        assert!(text.contains("block2"), "{text}");
        assert_eq!(counts, [100, 40, 20, 0, 40], "{text}");
        // A sum with a guess is a guess.
        let mut m = parse_module(&UPCAST_MATCH.replace("DEFAULT", "block4")).unwrap();
        let id = m.decls.func_by_name("f").unwrap();
        let f = m.bodies[id.index()].as_mut().unwrap();
        (f.pgo_entry_count, f.pgo_block_counts) = (Some(100), vec![100; f.blocks.len()]);
        let (to, from) = (f.layout[1].index(), f.layout[2].index());
        f.blocks[from].pgo_trust = PgoTrust::Guess;
        while fold_branches_inner(f, None) {}
        assert_eq!((f.pgo_block_counts[from], f.blocks[to].pgo_trust), (0, PgoTrust::Guess));
    }

    #[test]
    fn duplicated_shared_exits_preserve_remaining_profile_counts() {
        let src = r#"
func @f(i32, i32, i64) export {
block0(c1: i32, c2: i32, p: i64):
  brif c1, block1, block3
block1:
  brif c2, block2, block4
block2:
  v1 = iconst.i32 7
  store volatile v1, p
  jump block3
block4:
  v2 = iconst.i32 8
  store volatile v2, p
  jump block3
block3:
  EXIT
}
"#;
        for exit in ["return", "trap 1"] {
            for (initial, expected) in [
                ([100, 95, 90, 5, 100], Some(5)),
                ([100, 95, 90, 5, 95], Some(0)),
                ([100, 95, 90, 5, 89], Some(crate::pgo::PGO_COUNT_UNKNOWN)),
                ([100, 95, crate::pgo::PGO_COUNT_UNKNOWN, 5, 100], Some(crate::pgo::PGO_COUNT_UNKNOWN)),
                ([100, 95, 90, 5, crate::pgo::PGO_COUNT_UNKNOWN], Some(crate::pgo::PGO_COUNT_UNKNOWN)),
                ([0; 5], None),
            ] {
                let mut m = parse_module(&src.replace("EXIT", exit)).unwrap();
                let f = m.bodies.iter_mut().flatten().next().unwrap();
                let blocks = f.layout.clone();
                if expected.is_some() {
                    f.pgo_entry_count = Some(initial[0]);
                    f.pgo_block_counts = vec![0; f.blocks.len()];
                    for (&b, c) in blocks.iter().zip(initial) {
                        f.pgo_block_counts[b.index()] = c;
                    }
                    f.blocks[blocks[2].index()].pgo_trust = PgoTrust::Guess;
                }
                let mut alias_bloom = 0;
                assert!(thread_and_merge(f, &mut alias_bloom));
                assert!(matches!(f.inst(f.terminator(blocks[2]).unwrap()), InstData::Return { .. } | InstData::Trap { .. }));
                assert!(matches!(f.inst(f.terminator(blocks[3]).unwrap()), InstData::Return { .. } | InstData::Trap { .. }));
                assert_eq!(f.pgo_block_counts.get(blocks[4].index()).copied(), expected);
                // What a guess leaves is a guess.
                assert_eq!(f.blocks[blocks[4].index()].pgo_trust == PgoTrust::Guess, expected.is_some());
                verify_module(&m).unwrap();
            }
        }
    }

    #[test]
    fn bypassed_dead_forwarder_does_not_subtract_profile_flow_twice() {
        let mut m = parse_module(r#"
func @f(i32, i32, i64) export {
block0(c1: i32, c2: i32, p: i64):
  brif c1, block1, block2
block1:
  jump block3
block2:
  brif c2, block3, block4
block4:
  v1 = iconst.i32 7
  store volatile v1, p
  jump block3
block3:
  return
}
"#).unwrap();
        let f = m.bodies.iter_mut().flatten().next().unwrap();
        let blocks = f.layout.clone();
        f.pgo_entry_count = Some(100);
        f.pgo_block_counts = vec![0; f.blocks.len()];
        for (&b, c) in blocks.iter().zip([100, 60, 40, 5, 100]) {
            f.pgo_block_counts[b.index()] = c;
        }
        let mut alias_bloom = 0;
        assert!(thread_and_merge(f, &mut alias_bloom));
        assert_eq!(f.pgo_block_counts[blocks[4].index()], 95);
        verify_module(&m).unwrap();
    }

    #[test]
    fn bypassed_forwarder_preserves_known_zero_count() {
        let mut src = String::from(r#"
func @f(i32, i32) export {
block0(c1: i32, c2: i32):
  brif c1, block1, block12
"#);
        // More forwarding blocks than the per-edge hop budget. The
        // entry edge therefore still reaches block10, while the other
        // incoming edge from block12 is forwarded past it.
        for i in 1..=10 {
            src.push_str(&format!("block{i}:\n  jump block{}\n", i + 1));
        }
        src.push_str(r#"
block12:
  brif c2, block10, block11
block11:
  return
}
"#);
        for (forwarder_count, expected) in [
            (0, 0),
            (60, crate::pgo::PGO_COUNT_UNKNOWN),
            (crate::pgo::PGO_COUNT_UNKNOWN, crate::pgo::PGO_COUNT_UNKNOWN),
        ] {
            let mut m = parse_module(&src).unwrap();
            let f = m.bodies.iter_mut().flatten().next().unwrap();
            let blocks = f.layout.clone();
            f.pgo_entry_count = Some(100);
            f.pgo_block_counts = vec![forwarder_count; f.blocks.len()];
            f.pgo_block_counts[blocks[0].index()] = 100;
            f.pgo_block_counts[blocks[11].index()] = if forwarder_count == 60 { 40 } else { 100 };
            f.pgo_block_counts[blocks[12].index()] = 100;
            let remaining = blocks[10];
            let mut alias_bloom = 0;
            assert!(thread_and_merge(f, &mut alias_bloom));
            assert!(f.layout.contains(&remaining));
            let cfg = forge_ir::analysis::Cfg::compute(f);
            assert!(cfg.preds(remaining).contains(&blocks[0]));
            assert_eq!(f.pgo_block_counts[remaining.index()], expected);
            if forwarder_count == 0 {
                assert_eq!(f.pgo_block_counts[blocks[12].index()], 100);
                crate::pgo::repair_block_counts(f);
                assert_eq!(f.pgo_block_counts[remaining.index()], 0);
                assert_eq!(f.pgo_block_counts[blocks[12].index()], 100);
            }
            verify_module(&m).unwrap();
        }
    }

    #[test]
    fn duplicated_hot_return_is_laid_out_as_fallthrough() {
        let mut m = parse_module(r#"
func @f(i32, i64) export {
block0(c: i32, p: i64):
  brif c, block2, block1
block1:
  v1 = iconst.i32 7
  store volatile v1, p
  jump block2
block2:
  return
}
"#).unwrap();
        let f = m.bodies.iter_mut().flatten().next().unwrap();
        let blocks = f.layout.clone();
        f.pgo_entry_count = Some(1000);
        f.pgo_block_counts = vec![0; f.blocks.len()];
        for (&b, c) in blocks.iter().zip([1000, 999, 1000]) {
            f.pgo_block_counts[b.index()] = c;
        }
        let mut alias_bloom = 0;
        assert!(thread_and_merge(f, &mut alias_bloom));
        assert_eq!(f.pgo_block_counts[blocks[2].index()], 1);
        crate::layout::layout(f, Some(&m.decls));
        assert_eq!(f.emit_order, blocks);
        verify_module(&m).unwrap();
    }

    #[test]
    fn small_switch_membership_matches_every_byte() {
        for (cases, expected) in [
            ("1: block1(yes), 0: block1(yes)", "icmp ule"),
            ("42: block1(yes), 40: block1(yes), 41: block1(yes)", "isub "),
            ("254: block1(yes), 255: block1(yes)", "icmp uge"),
            ("97: block1(yes), 65: block1(yes)", "band "),
            ("0: block1(yes), 9: block1(yes)", "switch "),
            ("1: block1(yes), 3: block1(yes), 3: block1(yes)", "band "),
            ("1: block1(yes), 4: block1(yes), 4: block1(yes)", "switch "),
            ("1: block1(no), 1: block1(yes), 2: block1(yes), 3: block1(yes)", "icmp ule"),
        ] {
            check_switch(Type::I8, cases, expected, 0..=255);
        }
    }

    #[test]
    fn small_switch_respects_distinct_payloads_and_the_top_word_bit() {
        check_switch(Type::I64, "0: block1(tag), 1: block1(yes)", "switch ", [0, 1, 2]);
        check_switch(Type::I64, "9223372036854775809: block1(yes), 1: block1(yes)", "band ",
            [0, 1, 2, 1 << 63, (1 << 63) + 1, u64::MAX]);
        check_switch(Type::I64, "18446744073709551615: block1(yes), 18446744073709551614: block1(yes)", "icmp uge",
            [0, u64::MAX - 2, u64::MAX - 1, u64::MAX]);
    }

    #[test]
    fn splits_packed_i64_loop_param_on_ptr32() {
        let orig = parse_module(r#"
func @f(i32, i32) -> i32 export {
block0(p0: i32, n0: i32):
  c32 = iconst.i64 32
  c8 = iconst.i32 8
  lo0 = uext.i64 p0
  hi0 = uext.i64 n0
  sh0 = ishl hi0, c32
  pk0 = bor lo0, sh0
  jump block1(pk0)
block1(pk: i64):
  sh = ushr pk, c32
  rem = trunc.i32 sh
  ok = icmp uge rem, c8
  brif ok, block2, block3
block2:
  ptr = trunc.i32 pk
  ptr1 = iadd ptr, c8
  rem1 = isub rem, c8
  lo1 = uext.i64 ptr1
  hi1 = uext.i64 rem1
  sh1 = ishl hi1, c32
  pk1 = bor lo1, sh1
  jump block1(pk1)
block3:
  res = trunc.i32 pk
  return res
}
"#).unwrap();
        let mut m = orig.clone();
        m.decls.ptr_32 = true;
        let id = m.decls.func_by_name("f").unwrap();
        let f = m.bodies[id.index()].as_mut().unwrap();
        f.ptr_32 = true;
        assert!(simplify(f));
        assert!(crate::dce::dce(f));
        let text = forge_ir::print::function_to_string(f, None);
        verify_module(&m).unwrap();
        assert!(!text.contains("ishl"), "packed i64 shifts should disappear:\n{text}");
        assert!(!text.contains("ushr"), "packed i64 unpacks should disappear:\n{text}");
        for (p0, n0) in [(100i32, 0i32), (100, 7), (100, 8), (100, 25)] {
            let args = [Val::i32(p0), Val::i32(n0)];
            check_refines(&run_outcome(&orig, id, &args, 500), &run_outcome(&m, id, &args, 500)).unwrap();
        }
    }

    #[test]
    fn splits_packed_i64_param_with_half_mask_on_64bit() {
        let orig = parse_module(r#"
func @f(i32, i32) -> i32 export {
block0(lo0: i32, hi0: i32):
  c32 = iconst.i64 32
  c1 = iconst.i32 1
  himask = iconst.i64 18446744069414584320
  a0 = uext.i64 lo0
  b0 = uext.i64 hi0
  sh0 = ishl b0, c32
  pk0 = bor a0, sh0
  jump block1(pk0)
block1(pk: i64):
  lo = trunc.i32 pk
  sh = ushr pk, c32
  hi = trunc.i32 sh
  go = icmp ult lo, hi
  brif go, block2, block3
block2:
  lo1 = iadd lo, c1
  lo1w = uext.i64 lo1
  keephi = band pk, himask
  pk1 = bor keephi, lo1w
  jump block1(pk1)
block3:
  res = iadd lo, hi
  return res
}
"#).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let f = m.bodies[id.index()].as_mut().unwrap();
        assert!(!f.ptr_32);
        assert!(simplify(f));
        assert!(crate::dce::dce(f));
        let text = forge_ir::print::function_to_string(f, None);
        verify_module(&m).unwrap();
        assert!(!text.contains("ishl") && !text.contains("ushr") && !text.contains("band"), "{text}");
        for (lo0, hi0) in [(0i32, 0), (0, 5), (3, 7), (10, 4)] {
            let args = [Val::i32(lo0), Val::i32(hi0)];
            check_refines(&run_outcome(&orig, id, &args, 500), &run_outcome(&m, id, &args, 500)).unwrap();
        }
    }

    /// `match len & 3` with all four arms: the default (a panic) can never
    /// run, so the edge most cases share takes its place and the panic
    /// goes. A mask that leaves a value uncovered keeps the default.
    #[test]
    fn a_switch_that_covers_its_selector_drops_its_default() {
        let src = |mask: u64, cases: &str| format!(r#"
decl @panic() import noreturn
func @f(i64) -> i64 export {{
block0(x: i64):
  k = iconst.i64 {mask}
  m = band x, k
  switch m, block9 [{cases}]
block1:
  a = iconst.i64 10
  return a
block2:
  b = iconst.i64 20
  return b
block3:
  c = iconst.i64 30
  return c
block9:
  call @panic()
  trap 1
}}
"#);
        let four = "0: block1, 1: block2, 2: block3, 3: block2";
        let eight = format!("{four}, 4: block1, 5: block1, 6: block3, 7: block1");
        // Mask 1 with both values to block2: the switch becomes a jump there.
        for (mask, cases, dropped) in [(3, four, true), (7, four, false), (7, &eight, true), (1, "0: block2, 1: block2", true)] {
            let orig = parse_module(&src(mask, cases)).unwrap();
            let mut m = orig.clone();
            let id = m.decls.func_by_name("f").unwrap();
            let f = m.bodies[id.index()].as_mut().unwrap();
            simplify(f);
            let text = forge_ir::print::function_to_string(f, Some(&m.decls));
            verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{text}"));
            assert_eq!(!text.contains("@panic"), dropped, "mask {mask} [{cases}]\n{text}");
            for x in 0..16 {
                check_refines(&run_outcome(&orig, id, &[Val::i64(x)], 100), &run_outcome(&m, id, &[Val::i64(x)], 100)).unwrap();
            }
        }
    }

    #[test]
    fn absorbs_pure_i8_range_brif_chain_into_dense_switch() {
        let src = r#"
func @dispatch(i8) -> i64 export {
block0(x: i8):
  switch x, block_def [0: block1, 1: block2, 2: block1, 3: block2, 4: block1, 5: block2, 6: block1, 7: block2, 8: block1]
block_def:
  lo = iconst.i8 32
  d = isub x, lo
  hi = iconst.i8 10
  in_r = icmp ule d, hi
  brif in_r, block3, block4
block1:
  r1 = iconst.i64 1
  return r1
block2:
  r2 = iconst.i64 2
  return r2
block3:
  r3 = iconst.i64 3
  return r3
block4:
  r4 = iconst.i64 4
  return r4
}
"#;
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("dispatch").unwrap();
        simplify(m.bodies[id.index()].as_mut().unwrap());
        verify_module(&m).unwrap();
        let sw = m.body(id).unwrap().switches.first().expect("switch must remain");
        assert!(sw.cases.len() >= 20, "range 32..=42 should be absorbed into switch cases, got {}", sw.cases.len());
        for x in 0u8..=255 {
            check_refines(&run_outcome(&orig, id, &[Val::i8(x as i8)], 100), &run_outcome(&m, id, &[Val::i8(x as i8)], 100)).unwrap();
        }
    }

    #[test]
    fn small_switch_collapses_ranges_subspaces_and_dual_ranges() {
        let make_fn = |name: &str, keys: &[u8]| -> String {
            let mut cases = String::new();
            for (idx, &k) in keys.iter().enumerate() {
                if idx > 0 {
                    cases.push_str(", ");
                }
                cases.push_str(&format!("{k}: block1"));
            }
            format!(
                "func @{name}(i8) -> i8 export {{\nblock0(x: i8):\n  switch x, block2 [{cases}]\nblock1:\n  t = iconst.i8 1\n  return t\nblock2:\n  f = iconst.i8 0\n  return f\n}}\n"
            )
        };

        // (a) Arbitrary contiguous range `[10..=25]` (16 keys > 3).
        let range_keys: Vec<u8> = (10u8..=25).collect();
        // (b) 2^3 = 8-element affine bitmask subspace `{0x40 | b0 | b2 | b4}`.
        let sub_keys: Vec<u8> = vec![0x40, 0x41, 0x44, 0x45, 0x50, 0x51, 0x54, 0x55];
        // (c) 1-bit-flipped dual contiguous range: ASCII `b'A'..=b'Z' | b'a'..=b'z'` (52 keys -> 1 branch!).
        let alpha_keys: Vec<u8> = (b'A'..=b'Z').chain(b'a'..=b'z').collect();
        // (c') Dual contiguous range starting at 0: `0..=5 | 32..=37`.
        let zero_dual_keys: Vec<u8> = (0u8..=5).chain(32u8..=37).collect();

        for (name, keys, expect_collapse) in [
            ("range16", range_keys.as_slice(), true),
            ("subspace8", sub_keys.as_slice(), true),
            ("ascii_alpha", alpha_keys.as_slice(), true),
            ("zero_dual", zero_dual_keys.as_slice(), true),
            // Negative test: span crosses `bit` (`0x1F..=0x21` and `0x3F..=0x41` with bit 0x20 fails `hi1 & bit == 0`).
            ("bad_dual", &[0x1fu8, 0x20, 0x3f, 0x40], false),
        ] {
            let src = make_fn(name, keys);
            let orig = parse_module(&src).unwrap();
            let mut m = orig.clone();
            let id = m.decls.func_by_name(name).unwrap();
            let f = m.bodies[id.index()].as_mut().unwrap();
            simplify(f);
            let text = forge_ir::print::function_to_string(f, None);
            verify_module(&m).unwrap();
            assert_eq!(!text.contains("switch"), expect_collapse, "{name}:\n{text}");
            for x in 0u8..=255 {
                let a = run_outcome(&orig, id, &[Val::i8(x as i8)], 100);
                let b = run_outcome(&m, id, &[Val::i8(x as i8)], 100);
                check_refines(&a, &b).unwrap_or_else(|e| panic!("{name} x={x}: {e}\n{text}"));
            }
        }
    }

    #[test]
    fn fold_branches_shared_switch_table_preserves_wide_switch_cases() {
        let src = r#"
func @f(i8, i8, i32) -> i64 export {
block0(flag: i8, x: i8, y: i32):
  brif flag, block1, block2
block1:
  switch x, block4 [256: block3, 1: block3]
block2:
  switch y, block4 [256: block3, 1: block3]
block3:
  one = iconst.i64 1
  return one
block4:
  zero = iconst.i64 0
  return zero
}
"#;
        let mut orig = parse_module(src).unwrap();
        let id = orig.decls.func_by_name("f").unwrap();
        {
            let f = orig.bodies[id.index()].as_mut().unwrap();
            let sw1 = f.terminator(Block(1)).unwrap();
            let sw2 = f.terminator(Block(2)).unwrap();
            let InstData::Switch { table, .. } = *f.inst(sw1) else { unreachable!() };
            let InstData::Switch { arg, .. } = *f.inst(sw2) else { unreachable!() };
            f.insts[sw2.index()] = InstData::Switch { arg, table };
        }
        // Pool ownership rejects the hand-made sharing (no pass makes it).
        assert!(verify_module(&orig).is_err_and(|e| e.msg.contains("shares")), "pool ownership");
        let mut opt = orig.clone();
        assert!(fold_branches(opt.bodies[id.index()].as_mut().unwrap()));
        verify_module(&opt).unwrap();
        // Exact counterexample input: flag=0, y=256 must reach hit (1), not default (0).
        for (flag, x, y) in [(0i8, 0i8, 256i32), (0, 0, 1), (0, 0, 2), (1, 1, 0), (1, 0, 256)] {
            let args = [Val::i8(flag), Val::i8(x), Val::i32(y)];
            check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&opt, id, &args, 100))
                .unwrap_or_else(|e| panic!("flag={flag} x={x} y={y}: {e}"));
        }
    }

    #[test]
    fn wave30_zero_only_param_canonicalization_and_negative_guards() {
        use forge_interp::{Val, check_refines, run_outcome};
        use forge_ir::parse::parse_module;
        use forge_ir::verify::verify_module;

        // 1. Positive (`Option<NonNull<T>>::is_some` / `HashMap::contains_key` shape):
        //    `p` receives `nonnull(base - 16)` on one edge and `0` on the other; only zero-tested.
        let pos_src = r#"
func @contains(i64, i64) -> i8 export {
block0(cond: i64, base: i64):
  brif cond, block1, block2
block1:
  c16 = iconst.i64 16
  sub = isub base, c16
  nn = nonnull.i64 sub
  jump block3(nn)
block2:
  z = iconst.i64 0
  jump block3(z)
block3(p: i64):
  z0 = iconst.i64 0
  res = icmp ne p, z0
  return res
}
"#;
        let orig = parse_module(pos_src).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("contains").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        assert!(canonicalize_zero_only_params(m.bodies[id.index()].as_mut().unwrap(), &cx));
        verify_module(&m).unwrap();
        let f_pos = m.body(id).unwrap();
        // Structural check: `block1`'s Jump argument must now be `Iconst { imm: 1 }` (not `NonNull`).
        let b1_term = f_pos.terminator(Block::new(1)).unwrap();
        let InstData::Jump { dest } = *f_pos.inst(b1_term) else { panic!("expected jump in block1") };
        let arg0 = f_pos.list(dest.args)[0];
        assert!(
            matches!(f_pos.value_inst_data(arg0), Some(InstData::Iconst { ty: Type::I64, imm: 1 })),
            "NonNull edge arg must be replaced by iconst.i64 1, got {:?}",
            f_pos.value_inst_data(arg0)
        );
        for &(c, b) in &[(0, 32), (1, 32), (1, 1024)] {
            check_refines(
                &run_outcome(&orig, id, &[Val::i64(c), Val::i64(b)], 100),
                &run_outcome(&m, id, &[Val::i64(c), Val::i64(b)], 100),
            ).unwrap();
        }

        // 2. Positive (`Invoke` predecessor inserts `iconst 1` at `end_insert_pos`, rewriting
        //    the normal edge while preserving Call-Invoke adjacency).
        let invoke_src = r#"
decl @may_throw(i64) -> i64 import
func @inv(i64) -> i8 export {
block0(base: i64):
  nn = nonnull.i64 base
  r = call @may_throw(base)
  invoke block2(nn), unwind block1
block1:
  _lp = landingpad
  z = iconst.i64 0
  jump block2(z)
block2(p: i64):
  z0 = iconst.i64 0
  res = icmp ne p, z0
  return res
}
"#;
        let mut mi = parse_module(invoke_src).unwrap();
        let idi = mi.decls.func_by_name("inv").unwrap();
        let cxi = PassCtx { decls: &mi.decls, level: crate::OptLevel::O3, attrs: None };
        assert!(canonicalize_zero_only_params(mi.bodies[idi.index()].as_mut().unwrap(), &cxi));
        verify_module(&mi).unwrap();
        let fi = mi.body(idi).unwrap();
        let b0_term = fi.terminator(Block::new(0)).unwrap();
        let InstData::Invoke { normal, .. } = *fi.inst(b0_term) else { panic!("expected invoke in block0") };
        let inv_arg0 = fi.list(normal.args)[0];
        assert!(
            matches!(fi.value_inst_data(inv_arg0), Some(InstData::Iconst { ty: Type::I64, imm: 1 })),
            "Invoke normal-edge arg must be canonicalized to iconst 1"
        );

        // 3. P0-2 regression: `WeakImport` `TlsAddr` MUST NOT be treated as nonzero, while
        //    non-weak `TlsAddr` MAY be canonicalized.
        let tls_src = r#"
data @weak_tls local tls align 8 zero 8
data @strong_tls local tls align 8 zero 8
func @weak_tls_neg(i64) -> i8 export {
block0(c: i64):
  brif c, block1, block2
block1:
  tp = tls_addr @weak_tls
  jump block3(tp)
block2:
  z = iconst.i64 0
  jump block3(z)
block3(p: i64):
  z0 = iconst.i64 0
  r = icmp ne p, z0
  return r
}
func @strong_tls_pos(i64) -> i8 export {
block0(c: i64):
  brif c, block1, block2
block1:
  tp = tls_addr @strong_tls
  jump block3(tp)
block2:
  z = iconst.i64 0
  jump block3(z)
block3(p: i64):
  z0 = iconst.i64 0
  r = icmp ne p, z0
  return r
}
"#;
        let mut mtls = parse_module(tls_src).unwrap();
        let weak_did = mtls.decls.data_by_name("weak_tls").unwrap();
        mtls.decls.datas[weak_did.index()].linkage = Linkage::WeakImport;
        let cxtls = PassCtx { decls: &mtls.decls, level: crate::OptLevel::O3, attrs: None };
        let id_wt = mtls.decls.func_by_name("weak_tls_neg").unwrap();
        assert!(!canonicalize_zero_only_params(mtls.bodies[id_wt.index()].as_mut().unwrap(), &cxtls), "weak_import TLS addr may be 0 and must not canonicalize");
        let id_st = mtls.decls.func_by_name("strong_tls_pos").unwrap();
        assert!(canonicalize_zero_only_params(mtls.bodies[id_st.index()].as_mut().unwrap(), &cxtls), "non-weak TLS addr should canonicalize");
        verify_module(&mtls).unwrap();

        // 4. Negative guards:
        //    (a) `icmp eq p, p` (non-zero comparison against self),
        //    (b) `select cond, p, z` WITH a valid `icmp ne p, 0` use (so `seen_use == true` and
        //        the select data-arm rejection is what blocks canonicalization),
        //    (c) nonzero-offset `stack_addr ss0 + 4` (not strict nonzero).
        let neg_src = r#"
func @neg_self(i64, i64) -> i8 export {
block0(c: i64, base: i64):
  brif c, block1, block2
block1:
  nn = nonnull.i64 base
  jump block3(nn)
block2:
  z = iconst.i64 0
  jump block3(z)
block3(p: i64):
  r = icmp eq p, p
  return r
}
func @neg_select(i64, i64) -> i64 export {
block0(c: i64, base: i64):
  brif c, block1, block2
block1:
  nn = nonnull.i64 base
  jump block3(nn)
block2:
  z = iconst.i64 0
  jump block3(z)
block3(p: i64):
  z0 = iconst.i64 0
  nz = icmp ne p, z0
  r = select nz, p, z0
  return r
}
func @neg_stack_off(i64) -> i8 export {
  ss0 = slot 8 align 8
block0(c: i64):
  brif c, block1, block2
block1:
  sa = stack_addr ss0 + 4
  jump block3(sa)
block2:
  z = iconst.i64 0
  jump block3(z)
block3(p: i64):
  z0 = iconst.i64 0
  r = icmp ne p, z0
  return r
}
"#;
        let mut mn = parse_module(neg_src).unwrap();
        let cxn = PassCtx { decls: &mn.decls, level: crate::OptLevel::O3, attrs: None };
        for name in ["neg_self", "neg_select", "neg_stack_off"] {
            let idn = mn.decls.func_by_name(name).unwrap();
            assert!(!canonicalize_zero_only_params(mn.bodies[idn.index()].as_mut().unwrap(), &cxn), "{name} must not canonicalize");
        }
        verify_module(&mn).unwrap();
    }
}
