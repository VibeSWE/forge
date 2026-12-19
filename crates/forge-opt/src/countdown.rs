//! Counted upward loops become countdown loops.
//!
//! ```text
//! p: jump h(0, ..)                  p: jump h(end, ..)
//! h(i, ..): c = icmp ugt end, i     h(i, ..): c = icmp ne i, 0
//!           brif c, b, exit  =>               brif c, b, exit
//! b:        ...; i2 = iadd i, 1     b:        ...; i2 = isub i, 1
//!           jump h(i2, ..)                    jump h(i2, ..)
//! ```
//!
//! A `for i in start..end` (unsigned, signed, or `!=`) loop with a runtime
//! bound compares the counter against the bound every trip. Keeping the same
//! header parameter as the trip countdown (initialized with the exact trip
//! count in the preheader, decremented on the back edge, and tested against
//! zero) makes the branch a single zero test on AArch64/x86 and lets the bound
//! leave the loop header. Only two-block innermost loops with a single entry
//! and back edge, a plain `Jump` latch, a header consisting of the compare and
//! `brif`, a step of `+1`, and a header counter used only by the compare and
//! increment are rewritten. Inclusive predicates (`Ule`/`Sle`), shared
//! intermediates, multiple entries/latches, additional header instructions,
//! nested inner loops, aliases, and 64-bit loops on 32-bit pointers (where
//! `x != 0` is two wasm ops) are left alone.
//!
//! Preheader trip counts (zero-`cmov`, proved exact via lockstep bisimulation):
//! * Unsigned `i <u end` (`end >u i`): `end` when `start == 0`, or `end - start`
//!   when `start <=u end` is proved at the preheader.
//! * Signed `i <s end` (`end >s i`): `end` when `start == 0` and `0 <=s end` is
//!   proved, or `end - start` when `start <=s end` is proved at the preheader.
//! * Equality `i != end`: `end` when `start == 0`, or `end - start`.
//! * Unguarded ranges that would require `umax`/`smax` (`cmov`) in the preheader
//!   are skipped to avoid preheader bloat on short/tail loops.

use forge_ir::*;
use crate::PassCtx;
use crate::util::*;

use smallvec::SmallVec;

#[derive(Clone, Copy, PartialEq, Eq)]
enum LoopKind {
    Unsigned,
    Signed,
    Equality,
}

#[derive(Clone, Copy)]
struct Plan {
    preheader: Block,
    preheader_jump: Inst,
    compare: Inst,
    increment: Inst,
    body: Block,
    counter_index: usize,
    counter: Value,
    ty: Type,
    start: Value,
    start_is_zero: bool,
    one: Value,
    end: Value,
    stay_true: bool,
}

fn is_const(f: &Function, v: Value, ty: Type, bits: u128) -> bool {
    iconst_of(f, v).is_some_and(|(t, x)| t == ty && x == bits)
}

/// Walks dominating blocks starting at `start_block`; for each block with a
/// single incoming `brif` edge from a reachable predecessor, invokes `pred`
/// with the effective `(cc, lhs, rhs)` proven to hold on that edge.
fn walk_dom_branches(
    f: &Function,
    dt: &forge_ir::analysis::DomTree,
    iblock: &[Block],
    edge_list: &IncomingEdges,
    start_block: Block,
    mut pred: impl FnMut(IntCC, Value, Value) -> bool,
) -> bool {
    let mut cur = start_block;
    for _ in 0..16 {
        let edges = &edge_list[cur.index()];
        if edges.len() == 1 {
            let (term, edge_idx) = edges[0];
            let src = iblock[term.index()];
            if src.is_valid()
                && dt.is_reachable(src)
                && let InstData::Brif { cond, then_dest, else_dest } = *f.inst(term)
                && then_dest.block != else_dest.block
            {
                let mut c = f.resolve(cond);
                let mut taken = edge_idx == 0;
                // Unwrap boolean negation / identity wrappers around an `icmp`.
                for _ in 0..2 {
                    match f.value_inst_data(c) {
                        Some(&InstData::Icmp { cc: cc2 @ (IntCC::Eq | IntCC::Ne), args: [a, b] }) => {
                            let (a, b) = (f.resolve(a), f.resolve(b));
                            let other = if iconst_of(f, a).is_some_and(|(_, v)| v == 0) {
                                Some(b)
                            } else if iconst_of(f, b).is_some_and(|(_, v)| v == 0) {
                                Some(a)
                            } else {
                                None
                            };
                            if let Some(o) = other
                                && matches!(f.value_inst_data(o), Some(InstData::Icmp { .. }))
                            {
                                if cc2 == IntCC::Eq {
                                    taken = !taken;
                                }
                                c = o;
                                continue;
                            }
                            break;
                        }
                        Some(&InstData::Binary { op: BinaryOp::Bxor, args: [a, b] }) => {
                            let (a, b) = (f.resolve(a), f.resolve(b));
                            let other = if iconst_of(f, a).is_some_and(|(_, v)| v == 1) {
                                Some(b)
                            } else if iconst_of(f, b).is_some_and(|(_, v)| v == 1) {
                                Some(a)
                            } else {
                                None
                            };
                            if let Some(o) = other
                                && matches!(f.value_inst_data(o), Some(InstData::Icmp { .. }))
                            {
                                taken = !taken;
                                c = o;
                                continue;
                            }
                            break;
                        }
                        _ => break,
                    }
                }
                if let Some(&InstData::Icmp { cc, args: [a, b] }) = f.value_inst_data(c) {
                    let eff_cc = if taken { cc } else { cc.inverse() };
                    if pred(eff_cc, f.resolve(a), f.resolve(b)) {
                        return true;
                    }
                }
            }
        }
        let Some(idom) = dt.idom(cur) else { break };
        if idom == cur {
            break;
        }
        cur = idom;
    }
    false
}

/// Proves `start <=u end` at `at` (zero-`cmov` unsigned trip count `end - start`).
#[allow(clippy::too_many_arguments)]
fn proves_ule(
    f: &Function,
    dt: &forge_ir::analysis::DomTree,
    iblock: &[Block],
    edge_list: &IncomingEdges,
    at: Block,
    ty: Type,
    start: Value,
    end: Value,
    depth: u8,
) -> bool {
    let (start, end) = (f.resolve(start), f.resolve(end));
    if start == end || is_const(f, start, ty, 0) {
        return true;
    }
    // (a) Both constants with start_u <= end_u.
    if let (Some((ts, sv)), Some((te, ev))) = (iconst_of(f, start), iconst_of(f, end))
        && ts == ty
        && te == ty
        && sv <= ev
    {
        return true;
    }
    // `start <=u umax(start, _)`.
    if let Some(&InstData::Binary { op: BinaryOp::Umax, args: [x, y] }) = f.value_inst_data(end)
        && (f.resolve(x) == start || f.resolve(y) == start)
    {
        return true;
    }
    match f.value_inst_data(start) {
        // (b) `Band(end, _)` or `Band(_, end)`.
        Some(&InstData::Binary { op: BinaryOp::Band, args: [x, y] })
            if f.resolve(x) == end || f.resolve(y) == end =>
        {
            return true;
        }
        // (c) `Umin(end, _)` or `Umin(_, end)`.
        Some(&InstData::Binary { op: BinaryOp::Umin, args: [x, y] })
            if f.resolve(x) == end || f.resolve(y) == end =>
        {
            return true;
        }
        // (d) `Ushr(end, _)`.
        Some(&InstData::Binary { op: BinaryOp::Ushr, args: [x, _] }) if f.resolve(x) == end => {
            return true;
        }
        // (e) `Iadd(base, Band(Isub(end, base), _))` or `Iadd(base, Band(Isub(Umax(end, base), base), _))`
        //     where `base <=u end` is provable.
        Some(&InstData::Binary { op: BinaryOp::Iadd, args: [x, y] }) if depth < 2 => {
            let (x, y) = (f.resolve(x), f.resolve(y));
            for (base, masked) in [(x, y), (y, x)] {
                if let Some(&InstData::Binary { op: BinaryOp::Band, args: [m0, m1] }) = f.value_inst_data(masked) {
                    for diff in [f.resolve(m0), f.resolve(m1)] {
                        if let Some(&InstData::Binary { op: BinaryOp::Isub, args: [hi, lo] }) = f.value_inst_data(diff)
                            && f.resolve(lo) == base
                        {
                            let hi = f.resolve(hi);
                            let hi_matches = hi == end
                                || matches!(
                                    f.value_inst_data(hi),
                                    Some(&InstData::Binary { op: BinaryOp::Umax, args: [u0, u1] })
                                        if (f.resolve(u0) == end && f.resolve(u1) == base)
                                            || (f.resolve(u0) == base && f.resolve(u1) == end)
                                );
                            if hi_matches && proves_ule(f, dt, iblock, edge_list, at, ty, base, end, depth + 1) {
                                return true;
                            }
                        }
                    }
                }
            }
        }
        _ => {}
    }
    // (f) Dominating branch edge into `at`.
    let start_c = iconst_of(f, start).and_then(|(t, v)| (t == ty).then_some(v));
    let end_c = iconst_of(f, end).and_then(|(t, v)| (t == ty).then_some(v));
    walk_dom_branches(f, dt, iblock, edge_list, at, |cc, a, b| {
        if f.value_type(a) != ty {
            return false;
        }
        if a == start && b == end {
            return matches!(cc, IntCC::Ult | IntCC::Ule | IntCC::Eq);
        }
        if a == end && b == start {
            return matches!(cc, IntCC::Ugt | IntCC::Uge | IntCC::Eq);
        }
        if let Some(cs) = start_c {
            if b == end && let Some((tk, k)) = iconst_of(f, a) && tk == ty {
                match cc {
                    IntCC::Ule | IntCC::Eq if cs <= k => return true,
                    IntCC::Ult if cs <= k + 1 => return true,
                    IntCC::Ne if k == 0 && cs == 1 => return true,
                    _ => {}
                }
            }
            if a == end && let Some((tk, k)) = iconst_of(f, b) && tk == ty {
                match cc {
                    IntCC::Uge | IntCC::Eq if cs <= k => return true,
                    IntCC::Ugt if cs <= k + 1 => return true,
                    IntCC::Ne if k == 0 && cs == 1 => return true,
                    _ => {}
                }
            }
        }
        if let Some(ce) = end_c {
            if a == start && let Some((tk, k)) = iconst_of(f, b) && tk == ty {
                match cc {
                    IntCC::Ule | IntCC::Eq if k <= ce => return true,
                    IntCC::Ult if k <= ce + 1 => return true,
                    _ => {}
                }
            }
            if b == start && let Some((tk, k)) = iconst_of(f, a) && tk == ty {
                match cc {
                    IntCC::Uge | IntCC::Eq if k <= ce => return true,
                    IntCC::Ugt if k <= ce + 1 => return true,
                    _ => {}
                }
            }
        }
        false
    })
}

/// Proves `0 <=s v` at `at` (zero-`cmov` signed zero-start trip count `end`).
#[allow(clippy::too_many_arguments)]
fn proves_nonneg_signed(
    f: &Function,
    dt: &forge_ir::analysis::DomTree,
    iblock: &[Block],
    edge_list: &IncomingEdges,
    at: Block,
    ty: Type,
    v: Value,
    depth: u8,
) -> bool {
    let v = f.resolve(v);
    // (a) Constant with MSB == 0.
    if let Some((tv, bits)) = iconst_of(f, v) && tv == ty {
        return sext(ty, bits) >= 0;
    }
    match f.value_inst_data(v) {
        // (b) `Uext` (zero-extend) from a strictly narrower integer type.
        Some(&InstData::Unary { op: UnaryOp::Uext, ty: dst_ty, arg })
            if dst_ty == ty && f.value_type(arg).is_int() && f.value_type(arg).bits() < ty.bits() =>
        {
            return true;
        }
        // (c) `Band(x, mask)` where either operand has MSB == 0 in `ty`.
        Some(&InstData::Binary { op: BinaryOp::Band, args: [x, y] }) if depth < 2 => {
            if proves_nonneg_signed(f, dt, iblock, edge_list, at, ty, x, depth + 1)
                || proves_nonneg_signed(f, dt, iblock, edge_list, at, ty, y, depth + 1)
            {
                return true;
            }
        }
        // (d) `Ushr(_, shift)` where `shift` is a non-zero constant `< bits`.
        Some(&InstData::Binary { op: BinaryOp::Ushr, args: [_, sh] })
            if iconst_of(f, f.resolve(sh)).is_some_and(|(_, k)| k != 0 && k < ty.bits() as u128) =>
        {
            return true;
        }
        _ => {}
    }
    // (e) Dominating branch edge into `at` proves `0 <=s v`.
    walk_dom_branches(f, dt, iblock, edge_list, at, |cc, a, b| {
        if f.value_type(a) != ty {
            return false;
        }
        if a == v && let Some((tk, k)) = iconst_of(f, b) && tk == ty {
            let ks = sext(ty, k);
            match cc {
                IntCC::Sge | IntCC::Eq if ks >= 0 => return true,
                IntCC::Sgt if ks >= -1 => return true,
                _ => {}
            }
        }
        if b == v && let Some((tk, k)) = iconst_of(f, a) && tk == ty {
            let ks = sext(ty, k);
            match cc {
                IntCC::Sle | IntCC::Eq if ks >= 0 => return true,
                IntCC::Slt if ks >= -1 => return true,
                _ => {}
            }
        }
        false
    })
}

/// Proves `start <=s end` at `at` (zero-`cmov` signed trip count `end - start`).
#[allow(clippy::too_many_arguments)]
fn proves_sle(
    f: &Function,
    dt: &forge_ir::analysis::DomTree,
    iblock: &[Block],
    edge_list: &IncomingEdges,
    at: Block,
    ty: Type,
    start: Value,
    end: Value,
) -> bool {
    let (start, end) = (f.resolve(start), f.resolve(end));
    if start == end {
        return true;
    }
    if let (Some((ts, sv)), Some((te, ev))) = (iconst_of(f, start), iconst_of(f, end))
        && ts == ty
        && te == ty
        && sext(ty, sv) <= sext(ty, ev)
    {
        return true;
    }
    let start_c = iconst_of(f, start).and_then(|(t, v)| (t == ty).then_some(sext(ty, v)));
    let end_c = iconst_of(f, end).and_then(|(t, v)| (t == ty).then_some(sext(ty, v)));
    walk_dom_branches(f, dt, iblock, edge_list, at, |cc, a, b| {
        if f.value_type(a) != ty {
            return false;
        }
        if a == start && b == end {
            return matches!(cc, IntCC::Slt | IntCC::Sle | IntCC::Eq);
        }
        if a == end && b == start {
            return matches!(cc, IntCC::Sgt | IntCC::Sge | IntCC::Eq);
        }
        if let Some(cs) = start_c {
            if b == end && let Some((tk, k)) = iconst_of(f, a) && tk == ty {
                let ks = sext(ty, k);
                match cc {
                    IntCC::Sle | IntCC::Eq if cs <= ks => return true,
                    IntCC::Slt if cs <= ks + 1 => return true,
                    _ => {}
                }
            }
            if a == end && let Some((tk, k)) = iconst_of(f, b) && tk == ty {
                let ks = sext(ty, k);
                match cc {
                    IntCC::Sge | IntCC::Eq if cs <= ks => return true,
                    IntCC::Sgt if cs <= ks + 1 => return true,
                    _ => {}
                }
            }
        }
        if let Some(ce) = end_c {
            if a == start && let Some((tk, k)) = iconst_of(f, b) && tk == ty {
                let ks = sext(ty, k);
                match cc {
                    IntCC::Sle | IntCC::Eq if ks <= ce => return true,
                    IntCC::Slt if ks <= ce + 1 => return true,
                    _ => {}
                }
            }
            if b == start && let Some((tk, k)) = iconst_of(f, a) && tk == ty {
                let ks = sext(ty, k);
                match cc {
                    IntCC::Sge | IntCC::Eq if ks <= ce => return true,
                    IntCC::Sgt if ks <= ce + 1 => return true,
                    _ => {}
                }
            }
        }
        false
    })
}

fn match_end(f: &Function, cc: IntCC, args: [Value; 2], stay_true: bool, iv: Value) -> Option<(Value, LoopKind)> {
    let [a, b] = [f.resolve(args[0]), f.resolve(args[1])];
    if a != args[0] || b != args[1] {
        return None;
    }
    let stay_cc = if stay_true { cc } else { cc.inverse() };
    let (end, kind) = match (stay_cc, a == iv, b == iv) {
        (IntCC::Ugt, false, true) => (a, LoopKind::Unsigned),
        (IntCC::Ult, true, false) => (b, LoopKind::Unsigned),
        (IntCC::Sgt, false, true) => (a, LoopKind::Signed),
        (IntCC::Slt, true, false) => (b, LoopKind::Signed),
        (IntCC::Ne, false, true) => (a, LoopKind::Equality),
        (IntCC::Ne, true, false) => (b, LoopKind::Equality),
        _ => return None,
    };
    (end != iv).then_some((end, kind))
}

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    if !may_have_loops(f) {
        return false;
    }
    if !f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Icmp { .. })) {
        return false;
    }
    let ana = analyses_loops(f);
    let (dt, li) = (ana.dt(), ana.li());
    let iblock = inst_blocks(f);
    let uses = f.use_counts();
    let edge_list = incoming_edges(f);
    let mut plans: Vec<Plan> = Vec::new();
    let mut in_loop = BitSet::new(f.blocks.len());
    for (li_idx, l) in li.loops.iter().enumerate() {
        // Keep the transform to an innermost loop; an outer loop's latch
        // and params must not be obscured by an inner rewrite.
        if li.loops.iter().enumerate().any(|(j, o)| j != li_idx && l.blocks.contains(&o.header)) {
            continue;
        }
        if l.blocks.len() != 2 {
            continue;
        }
        let h = l.header;
        let Some(&b) = l.blocks.iter().find(|&&x| x != h) else { continue };
        if !dt.is_reachable(h) || !dt.is_reachable(b) {
            continue;
        }
        in_loop.clear();
        for &x in &l.blocks {
            in_loop.insert(x.index());
        }
        let insts = f.block_insts(h);
        let [cmp_i, term_i] = insts else { continue };
        let InstData::Icmp { cc, args: cmp_args } = *f.inst(*cmp_i) else { continue };
        let InstData::Brif { cond, then_dest, else_dest } = *f.inst(*term_i) else { continue };
        if then_dest.block == else_dest.block {
            continue;
        }
        let stay_true = then_dest.block == b;
        let exit = if stay_true { else_dest.block } else { then_dest.block };
        if in_loop.contains(exit.index()) {
            continue;
        }
        if (if stay_true { then_dest.block } else { else_dest.block }) != b {
            continue;
        }
        // The header is entered by exactly two edges: the preheader and the
        // latch. Use incoming edges rather than block predecessor lists so
        // duplicate/unreachable edges cannot slip through.
        let h_edges = &edge_list[h.index()];
        if h_edges.len() != 2 || edge_list[b.index()].len() != 1 {
            continue;
        }
        let Some((counter_index, &iv)) = f.block_params(h).iter().enumerate().find(|&(_, &p)| {
            f.resolve(p) == p && (f.resolve(cmp_args[0]) == p || f.resolve(cmp_args[1]) == p)
        }) else {
            continue;
        };
        let ty = f.value_type(iv);
        if !matches!(ty, Type::I32 | Type::I64) || (cx.decls.ptr_32 && ty == Type::I64) {
            continue;
        }
        let cmp_val = f.first_result(*cmp_i);
        if f.resolve(cmp_val) != cmp_val || cond != cmp_val || uses.get(cmp_val.index()).copied() != Some(1) {
            continue;
        }
        let Some((end, kind)) = match_end(f, cc, cmp_args, stay_true, iv) else { continue };
        if f.value_type(end) != ty || f.resolve(end) != end {
            continue;
        }
        let def_block = |v: Value| match f.value_def(v) {
            ValueDef::Param(b, _) => Some(b),
            ValueDef::Result(i, _) => Some(iblock[i.index()]),
            ValueDef::Alias(_) => None,
        };
        let Some(end_block) = def_block(end) else {
            continue;
        };
        if !end_block.is_valid() || in_loop.contains(end_block.index()) {
            continue;
        }
        // Header branch edges carry no arguments; the body is entered from
        // the header alone, so the loop has a single entry and one latch.
        if !f.list(then_dest.args).is_empty() || !f.list(else_dest.args).is_empty() {
            continue;
        }
        let (b_edge_t, _) = edge_list[b.index()][0];
        if iblock.get(b_edge_t.index()).copied() != Some(h) {
            continue;
        }
        let mut pre = None;
        let mut latch = None;
        for &(t, _) in h_edges.iter() {
            let src = iblock[t.index()];
            if in_loop.contains(src.index()) {
                if latch.replace(src).is_some() {
                    latch = None;
                    break;
                }
            } else if pre.replace(src).is_some() {
                pre = None;
                break;
            }
        }
        let (Some(p), Some(latch)) = (pre, latch) else { continue };
        if latch != b || !dt.is_reachable(p) || !dt.dominates(p, h) || !dt.dominates(end_block, p) {
            continue;
        }
        let Some(pre_jump) = f.terminator(p) else { continue };
        let InstData::Jump { dest: pre_dest } = *f.inst(pre_jump) else { continue };
        if pre_dest.block != h || f.list(pre_dest.args).len() != f.block_params(h).len() {
            continue;
        }
        let init_raw = f.list(pre_dest.args)[counter_index];
        let start = f.resolve(init_raw);
        if start != init_raw || f.value_type(start) != ty {
            continue;
        }
        let Some(start_block) = def_block(start) else {
            continue;
        };
        if !start_block.is_valid() || in_loop.contains(start_block.index()) || !dt.dominates(start_block, p) {
            continue;
        }
        let start_is_zero = is_const(f, start, ty, 0);
        let Some(back_jump) = f.terminator(b) else { continue };
        let InstData::Jump { dest: back_dest } = *f.inst(back_jump) else { continue };
        if back_dest.block != h || f.list(back_dest.args).len() != f.block_params(h).len() {
            continue;
        }
        let next_raw = f.list(back_dest.args)[counter_index];
        let next = f.resolve(next_raw);
        if next != next_raw {
            continue;
        }
        let ValueDef::Result(inc_i, 0) = f.value_def(next) else { continue };
        if iblock[inc_i.index()] != b || uses.get(next.index()).copied() != Some(1) {
            continue;
        }
        let InstData::Binary { op: BinaryOp::Iadd, args: [ia, ib] } = *f.inst(inc_i) else { continue };
        let (a, b_val) = (f.resolve(ia), f.resolve(ib));
        let one = if a == iv {
            b_val
        } else if b_val == iv {
            a
        } else {
            continue;
        };
        if !is_const(f, one, ty, 1) {
            continue;
        }
        if uses.get(iv.index()).copied() != Some(2) {
            continue;
        }
        let provable = match (kind, start_is_zero) {
            (LoopKind::Unsigned, true) | (LoopKind::Equality, _) => true,
            (LoopKind::Unsigned, false) => proves_ule(f, dt, &iblock, &edge_list, p, ty, start, end, 0),
            (LoopKind::Signed, true) => proves_nonneg_signed(f, dt, &iblock, &edge_list, p, ty, end, 0),
            (LoopKind::Signed, false) => proves_sle(f, dt, &iblock, &edge_list, p, ty, start, end),
        };
        if !provable {
            continue;
        }
        plans.push(Plan {
            preheader: p,
            preheader_jump: pre_jump,
            compare: *cmp_i,
            increment: inc_i,
            body: b,
            counter_index,
            counter: iv,
            ty,
            start,
            start_is_zero,
            one,
            end,
            stay_true,
        });
    }
    drop(ana);
    if plans.is_empty() {
        return false;
    }
    for p in plans {
        let mut pre_insts: SmallVec<[Inst; 2]> = SmallVec::new();
        let zero = if p.start_is_zero {
            p.start
        } else {
            let (zi, zv) = make_const(f, p.ty, 0).unwrap();
            pre_insts.push(zi);
            zv
        };
        let trips = if p.start_is_zero {
            p.end
        } else {
            let (si, sv) = make1(f, InstData::Binary { op: BinaryOp::Isub, args: [p.end, p.start] }, p.ty);
            pre_insts.push(si);
            sv
        };
        if !pre_insts.is_empty() {
            for &ni in &pre_insts {
                f.copy_loc(p.preheader_jump, ni);
            }
            let at = f.block_insts(p.preheader).len() - 1;
            f.blocks[p.preheader.index()].insts.splice(at..at, pre_insts);
        }
        let InstData::Jump { dest } = *f.inst(p.preheader_jump) else { unreachable!() };
        let mut args: Vec<Value> = f.list(dest.args).to_vec();
        args[p.counter_index] = trips;
        let dest = f.block_call(dest.block, &args);
        *f.inst_mut(p.preheader_jump) = InstData::Jump { dest };
        let cc = if p.stay_true { IntCC::Ne } else { IntCC::Eq };
        *f.inst_mut(p.compare) = InstData::Icmp { cc, args: [p.counter, zero] };
        *f.inst_mut(p.increment) = InstData::Binary { op: BinaryOp::Isub, args: [p.counter, p.one] };
        // Keep the decrement last in the latch: it is not read by the body,
        // and placing it beside the backedge lets the target schedule the
        // loop's other carried updates first (and pair the decrement with
        // its branch).
        let insts = &mut f.blocks[p.body.index()].insts;
        if let Some(pos) = insts.iter().position(|&i| i == p.increment) {
            let inc = insts.remove(pos);
            let before_term = insts.len().saturating_sub(1);
            insts.insert(before_term, inc);
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Val, check_refines, run_outcome};
    use forge_ir::parse::parse_module;
    use forge_ir::print::function_to_string;
    use forge_ir::verify::{verify_function, verify_module};

    const LOOP: &str = r#"
func @count(i64, i64) -> i64 export {
block0(n: i64, start: i64):
  z = iconst.i64 0
  jump block1(z, start)
block1(i: i64, acc: i64):
  c = icmp ugt n, i
  brif c, block2, block3
block2:
  one = iconst.i64 1
  ni = iadd i, one
  na = iadd acc, one
  jump block1(ni, na)
block3:
  return acc
}
"#;

    fn parse(src: &str) -> Module {
        let m = parse_module(src).unwrap_or_else(|e| panic!("parse: {e}\n{src}"));
        verify_module(&m).unwrap_or_else(|e| panic!("verify: {e}\n{src}"));
        m
    }

    fn apply(m: &mut Module) -> bool {
        let decls = m.decls.clone();
        let cx = PassCtx { decls: &decls, level: crate::OptLevel::O2, attrs: None };
        let mut changed = false;
        for b in m.bodies.iter_mut().flatten() {
            let did = run(b, &cx);
            if did {
                crate::dce::run(b, &cx);
            }
            changed |= did;
            assert!(find_aliased_operand(b).is_none());
            verify_function(b, Some(&decls)).unwrap_or_else(|e| panic!("verify after countdown: {e}\n{b}"));
        }
        changed
    }

    fn text(m: &Module, name: &str) -> String {
        let id = m.decls.func_by_name(name).unwrap();
        function_to_string(m.body(id).unwrap(), Some(&m.decls))
    }

    #[test]
    fn canonical_loop_becomes_countdown_and_refines() {
        let orig = parse(LOOP);
        let mut opt = orig.clone();
        assert!(apply(&mut opt));
        let t = text(&opt, "count");
        assert!(t.contains("icmp ne") && t.contains("isub"), "{t}");
        assert!(!t.contains("icmp ugt"), "{t}");
        let lines: Vec<&str> = t.lines().collect();
        let isub = lines.iter().rposition(|l| l.contains("isub")).expect("isub line");
        let next = lines[isub + 1..].iter().find(|l| !l.trim().is_empty()).expect("line after isub");
        assert!(next.trim_start().starts_with("jump block1"), "decrement is not last before the latch jump:\n{t}");
        let orig_id = orig.decls.func_by_name("count").unwrap();
        let opt_id = opt.decls.func_by_name("count").unwrap();
        for n in [0u64, 1, 2, 3, 100, 1000] {
            let args = [Val::i64(n as i64), Val::i64(7)];
            let before = run_outcome(&orig, orig_id, &args, 1_000_000);
            assert!(before.result.is_ok(), "n={n}: {:?}", before.result);
            let after = run_outcome(&opt, opt_id, &args, 1_000_000);
            check_refines(&before, &after).unwrap_or_else(|e| panic!("n={n}: {e}\n{opt}"));
            let want = Val::i64(7u64.wrapping_add(n) as i64);
            assert_eq!(after.result, Ok(vec![want]), "n={n}\n{opt}");
        }
        let mut again = opt.clone();
        assert!(!apply(&mut again), "countdown must be idempotent");
    }

    #[test]
    fn variants_swap_operands_branch_and_counter_position() {
        let src = LOOP.replace("icmp ugt n, i", "icmp ult i, n");
        let orig = parse(&src);
        let mut opt = orig.clone();
        assert!(apply(&mut opt), "{}", text(&opt, "count"));
        let orig_id = orig.decls.func_by_name("count").unwrap();
        let opt_id = opt.decls.func_by_name("count").unwrap();
        for n in [0u64, 1, 3, 10] {
            let args = [Val::i64(n as i64), Val::i64(5)];
            let a = run_outcome(&orig, orig_id, &args, 1_000_000);
            let b = run_outcome(&opt, opt_id, &args, 1_000_000);
            check_refines(&a, &b).unwrap();
            assert_eq!(b.result, Ok(vec![Val::i64((5 + n) as i64)]));
        }
        // Counter not first, and the loop body on the false branch.
        let src2 = r#"
func @count(i64, i64) -> i64 export {
block0(limit: i64, start: i64):
  z = iconst.i64 0
  jump block1(start, z)
block1(acc: i64, i: i64):
  c = icmp ule limit, i
  brif c, block3, block2
block2:
  one = iconst.i64 1
  ni = iadd one, i
  na = iadd acc, one
  jump block1(na, ni)
block3:
  return acc
}
"#;
        let orig = parse(src2);
        let mut opt = orig.clone();
        assert!(apply(&mut opt), "{}", text(&opt, "count"));
        let orig_id = orig.decls.func_by_name("count").unwrap();
        let opt_id = opt.decls.func_by_name("count").unwrap();
        for n in [0u64, 1, 4] {
            let args = [Val::i64(n as i64), Val::i64(6)];
            let a = run_outcome(&orig, orig_id, &args, 1_000_000);
            let b = run_outcome(&opt, opt_id, &args, 1_000_000);
            check_refines(&a, &b).unwrap();
            assert_eq!(b.result, Ok(vec![Val::i64((6 + n) as i64)]));
        }
    }

    #[test]
    fn i32_and_constant_bound_shapes() {
        let src = r#"
func @count(i32, i32) -> i32 export {
block0(n: i32, start: i32):
  z = iconst.i32 0
  jump block1(z, start)
block1(i: i32, acc: i32):
  c = icmp ugt n, i
  brif c, block2, block3
block2:
  one = iconst.i32 1
  ni = iadd i, one
  na = iadd acc, one
  jump block1(ni, na)
block3:
  return acc
}
"#;
        let orig = parse(src);
        let mut opt = orig.clone();
        assert!(apply(&mut opt));
        let orig_id = orig.decls.func_by_name("count").unwrap();
        let opt_id = opt.decls.func_by_name("count").unwrap();
        for n in [0u32, 1, 3, 100] {
            let args = [Val::i32(n as i32), Val::i32(5)];
            let a = run_outcome(&orig, orig_id, &args, 1_000_000);
            let b = run_outcome(&opt, opt_id, &args, 1_000_000);
            check_refines(&a, &b).unwrap_or_else(|e| panic!("n={n}: {e}"));
            assert_eq!(b.result, Ok(vec![Val::i32((5 + n) as i32)]));
        }
        // A constant bound defined in the preheader is still available at
        // the jump and can be passed to the header.
        let cst = r#"
func @count(i64) -> i64 export {
block0(start: i64):
  z = iconst.i64 0
  n = iconst.i64 4
  jump block1(z, start)
block1(i: i64, acc: i64):
  c = icmp ugt n, i
  brif c, block2, block3
block2:
  one = iconst.i64 1
  ni = iadd i, one
  na = iadd acc, one
  jump block1(ni, na)
block3:
  return acc
}
"#;
        let orig = parse(cst);
        let mut opt = orig.clone();
        assert!(apply(&mut opt), "{}", text(&opt, "count"));
        let orig_id = orig.decls.func_by_name("count").unwrap();
        let opt_id = opt.decls.func_by_name("count").unwrap();
        let args = [Val::i64(10)];
        let a = run_outcome(&orig, orig_id, &args, 1_000_000);
        let b = run_outcome(&opt, opt_id, &args, 1_000_000);
        check_refines(&a, &b).unwrap();
        assert_eq!(b.result, Ok(vec![Val::i64(14)]));
    }

    #[test]
    fn preserves_body_side_effects_and_zero_trip_skip() {
        let src = r#"
decl @log(i64) import
func @side(i64, i64) -> i64 export {
block0(n: i64, x: i64):
  z = iconst.i64 0
  jump block1(z, x)
block1(i: i64, acc: i64):
  c = icmp ugt n, i
  brif c, block2, block3
block2:
  call @log(acc)
  one = iconst.i64 1
  ni = iadd i, one
  na = iadd acc, one
  jump block1(ni, na)
block3:
  return acc
}
"#;
        let orig = parse(src);
        let mut opt = orig.clone();
        assert!(apply(&mut opt));
        let orig_id = orig.decls.func_by_name("side").unwrap();
        let opt_id = opt.decls.func_by_name("side").unwrap();
        for n in [0u64, 1, 3] {
            let args = [Val::i64(n as i64), Val::i64(11)];
            let a = run_outcome(&orig, orig_id, &args, 1_000_000);
            let b = run_outcome(&opt, opt_id, &args, 1_000_000);
            check_refines(&a, &b).unwrap_or_else(|e| panic!("n={n}: {e}"));
            assert_eq!(b.result, Ok(vec![Val::i64((11 + n) as i64)]));
        }
    }

    #[test]
    fn skips_non_matching_shapes() {
        let mut cases = vec![
            ("inclusive unsigned", LOOP.replace("icmp ugt n, i", "icmp uge n, i")),
            ("inclusive signed", LOOP.replace("icmp ugt n, i", "icmp sge n, i")),
            ("reversed", LOOP.replace("icmp ugt n, i", "icmp ugt i, n")),
            ("reversed signed", LOOP.replace("icmp ugt n, i", "icmp sgt i, n")),
            ("step 2", LOOP.replace("iadd i, one", "iadd i, two").replace("  one = iconst.i64 1", "  one = iconst.i64 1\n  two = iconst.i64 2")),
            ("uses next", LOOP.replace("na = iadd acc, one", "na = iadd acc, ni")),
            ("extra header inst", LOOP.replace("  c = icmp ugt n, i\n", "  c = icmp ugt n, i\n  x = iadd n, n\n")),
            ("shared compare", LOOP.replace("  na = iadd acc, one\n", "  x = select c, n, i\n  na = iadd acc, x\n")),
            ("step -1", LOOP.replace("iadd i, one", "isub i, one")),
        ];
        // Conditional preheader.
        let brif_pre = r#"
func @f(i64, i8) -> i64 export {
block0(n: i64, cond: i8):
  z = iconst.i64 0
  brif cond, block1(z), block4
block1(i: i64):
  c = icmp ugt n, i
  brif c, block2, block3
block2:
  one = iconst.i64 1
  ni = iadd i, one
  jump block1(ni)
block3:
  return i
block4:
  r = iconst.i64 0
  return r
}
"#;
        cases.push(("conditional preheader", brif_pre.to_string()));
        // Bound as a header parameter passed unchanged.
        let bound_param = r#"
func @f(i64) -> i64 export {
block0(n: i64):
  z = iconst.i64 0
  jump block1(z, z, n)
block1(acc: i64, i: i64, bound: i64):
  c = icmp ugt bound, i
  brif c, block2, block3
block2:
  one = iconst.i64 1
  ni = iadd i, one
  na = iadd acc, one
  jump block1(na, ni, bound)
block3:
  return acc
}
"#;
        cases.push(("bound header param", bound_param.to_string()));
        // More than two loop blocks (a latch and an extra body block).
        let three_block = r#"
func @f(i64) -> i64 export {
block0(n: i64):
  z = iconst.i64 0
  jump block1(z)
block1(i: i64):
  c = icmp ugt n, i
  brif c, block2, block4
block2:
  one = iconst.i64 1
  ni = iadd i, one
  jump block3
block3:
  jump block1(ni)
block4:
  return i
}
"#;
        cases.push(("three blocks", three_block.to_string()));
        for (label, src) in cases {
            let orig = parse(&src);
            let mut opt = orig.clone();
            assert!(!apply(&mut opt), "{label} unexpectedly changed:\n{}", text(&opt, "count"));
        }
    }

    #[test]
    fn pipelines_place_countdown_after_rotate() {
        for level in [crate::OptLevel::O1, crate::OptLevel::O2, crate::OptLevel::O3] {
            let early = crate::pipeline_early(level);
            let late = crate::pipeline_late(level);
            assert!(!early.contains(&"countdown"), "{level:?} early: {early:?}");
            let r = late.iter().position(|&n| n == "rotate").expect("rotate in late");
            assert_eq!(late[r + 1], "countdown", "{level:?} late: {late:?}");
            assert!(crate::pipeline_sized(late, 2).contains(&"countdown"));
        }
        assert!(!crate::pipeline_late(crate::OptLevel::O0).contains(&"countdown"));
    }

    #[test]
    fn full_o2_pipeline_refines() {
        let orig = parse(LOOP);
        let mut m = orig.clone();
        crate::optimize_module_hooked_for_target(
            &mut m,
            crate::OptLevel::O2,
            None,
            "aarch64-apple-darwin",
            crate::InlinePolicy::Default,
        );
        verify_module(&m).unwrap();
        let orig_id = orig.decls.func_by_name("count").unwrap();
        let opt_id = m.decls.func_by_name("count").unwrap();
        for n in [0u64, 1, 4, 100] {
            let args = [Val::i64(n as i64), Val::i64(9)];
            let a = run_outcome(&orig, orig_id, &args, 1_000_000);
            let b = run_outcome(&m, opt_id, &args, 1_000_000);
            check_refines(&a, &b).unwrap_or_else(|e| panic!("n={n}: {e}\n{m}"));
        }
    }

    fn check_rewritten_no_cmov(src: &str, name: &str, cases: &[Vec<Val>]) -> String {
        let orig = parse(src);
        let mut opt = orig.clone();
        assert!(apply(&mut opt), "{name} should have been rewritten:\n{}", text(&opt, name));
        let t = text(&opt, name);
        assert!(!t.contains("umax") && !t.contains("smax"), "{name} must not emit cmov/max:\n{t}");
        assert!(t.contains("icmp ne") || t.contains("icmp eq"), "{t}");
        assert!(!apply(&mut opt.clone()), "{name} must be idempotent");
        let oid = orig.decls.func_by_name(name).unwrap();
        let nid = opt.decls.func_by_name(name).unwrap();
        for args in cases {
            let a = run_outcome(&orig, oid, args, 1_000_000);
            let b = run_outcome(&opt, nid, args, 1_000_000);
            check_refines(&a, &b).unwrap_or_else(|e| panic!("{name} args={args:?}: {e}\n{t}"));
        }
        t
    }

    #[test]
    fn skips_unguarded_nonzero_unsigned_and_signed_loops() {
        // Unguarded runtime `start..end` unsigned must NOT emit `umax`.
        let unguarded_u = LOOP.replace("jump block1(z, start)", "jump block1(start, start)");
        // Unguarded signed `0..n` must NOT emit `smax`.
        let unguarded_s0 = LOOP.replace("icmp ugt n, i", "icmp sgt n, i");
        // Unguarded signed `start..end` must NOT emit `smax`.
        let unguarded_s = r#"
func @count(i32, i32) -> i32 export {
block0(start: i32, end: i32):
  acc0 = iconst.i32 0
  jump block1(start, acc0)
block1(i: i32, acc: i32):
  c = icmp sge i, end
  brif c, block3, block2
block2:
  one = iconst.i32 1
  ni = iadd i, one
  na = iadd acc, one
  jump block1(ni, na)
block3:
  return acc
}
"#;
        // Constant unsigned `start > end` cannot use zero-cmov `end - start`.
        let bad_const_u = r#"
func @count() -> i64 export {
block0:
  s = iconst.i64 10
  e = iconst.i64 3
  acc0 = iconst.i64 0
  jump block1(s, acc0)
block1(i: i64, acc: i64):
  c = icmp ult i, e
  brif c, block2, block3
block2:
  one = iconst.i64 1
  ni = iadd i, one
  na = iadd acc, one
  jump block1(ni, na)
block3:
  return acc
}
"#;
        // Negative constant signed `0..(-5)` cannot use `trips = end`.
        let bad_const_s0 = r#"
func @count() -> i64 export {
block0:
  z = iconst.i64 0
  e = iconst.i64 -5
  jump block1(z, z)
block1(i: i64, acc: i64):
  c = icmp slt i, e
  brif c, block2, block3
block2:
  one = iconst.i64 1
  ni = iadd i, one
  na = iadd acc, one
  jump block1(ni, na)
block3:
  return acc
}
"#;
        // Signed `ushr` by 0 or >= bitwidth does NOT clear the sign bit.
        let bad_ushr0_s0 = r#"
func @count(i64) -> i64 export {
block0(x: i64):
  z = iconst.i64 0
  e = ushr x, z
  jump block1(z, z)
block1(i: i64, acc: i64):
  c = icmp slt i, e
  brif c, block2, block3
block2:
  one = iconst.i64 1
  ni = iadd i, one
  na = iadd acc, one
  jump block1(ni, na)
block3:
  return acc
}
"#;
        // Vectorized tail with `umax(end, base)` WITHOUT proving `base <=u end`:
        // when `base >u end`, `start = base >u end` so `end - start` would wrap!
        let unguarded_vec_umax = r#"
func @count(i64, i64) -> i64 export {
block0(base: i64, end: i64):
  m = umax end, base
  d = isub m, base
  mask = iconst.i64 -4
  v = band d, mask
  start = iadd base, v
  acc0 = iconst.i64 0
  jump block1(start, acc0)
block1(i: i64, acc: i64):
  c = icmp ult i, end
  brif c, block2, block3
block2:
  one = iconst.i64 1
  ni = iadd i, one
  na = iadd acc, one
  jump block1(ni, na)
block3:
  return acc
}
"#;
        // Wrong-polarity guard (`start >u end` enters loop).
        let wrong_guard_u = r#"
func @count(i64, i64) -> i64 export {
block0(start: i64, end: i64):
  g = icmp ugt start, end
  brif g, block1, block4
block1:
  acc0 = iconst.i64 0
  jump block2(start, acc0)
block2(i: i64, acc: i64):
  c = icmp ult i, end
  brif c, block3, block4
block3:
  one = iconst.i64 1
  ni = iadd i, one
  na = iadd acc, one
  jump block2(ni, na)
block4:
  r = iconst.i64 0
  return r
}
"#;
        for (label, src) in [
            ("unguarded unsigned start..end", unguarded_u.as_str()),
            ("unguarded signed 0..n", unguarded_s0.as_str()),
            ("unguarded signed start..end", unguarded_s),
            ("const unsigned start > end", bad_const_u),
            ("const signed 0 > end", bad_const_s0),
            ("signed ushr by 0", bad_ushr0_s0),
            ("unguarded vec umax tail", unguarded_vec_umax),
            ("wrong-polarity guard", wrong_guard_u),
        ] {
            let orig = parse(src);
            let mut opt = orig.clone();
            assert!(!apply(&mut opt), "{label} unexpectedly rewritten:\n{}", text(&opt, "count"));
        }
    }

    #[test]
    fn unsigned_nonzero_start_zero_cmov_fast_paths() {
        // (a) Both constants with start_u <= end_u.
        let const_u = r#"
func @const_u() -> i64 export {
block0:
  s = iconst.i64 3
  e = iconst.i64 11
  acc0 = iconst.i64 0
  jump block1(s, acc0)
block1(i: i64, acc: i64):
  c = icmp ult i, e
  brif c, block2, block3
block2:
  one = iconst.i64 1
  ni = iadd i, one
  na = iadd acc, one
  jump block1(ni, na)
block3:
  return acc
}
"#;
        check_rewritten_no_cmov(const_u, "const_u", &[vec![]]);

        // (b) Band(end, mask) (vectorized tail loop starting from 0).
        let band_u = r#"
func @band_u(i64) -> i64 export {
block0(end: i64):
  mask = iconst.i64 -8
  start = band mask, end
  acc0 = iconst.i64 0
  jump block1(start, acc0)
block1(i: i64, acc: i64):
  c = icmp ult i, end
  brif c, block2, block3
block2:
  one = iconst.i64 1
  ni = iadd i, one
  na = iadd acc, one
  jump block1(ni, na)
block3:
  return acc
}
"#;
        check_rewritten_no_cmov(
            band_u,
            "band_u",
            &[vec![Val::i64(0)], vec![Val::i64(1)], vec![Val::i64(7)], vec![Val::i64(8)], vec![Val::i64(19)]],
        );

        // (c) Umin(x, end).
        let umin_u = r#"
func @umin_u(i64, i64) -> i64 export {
block0(x: i64, end: i64):
  start = umin x, end
  acc0 = iconst.i64 0
  jump block1(start, acc0)
block1(i: i64, acc: i64):
  c = icmp ugt end, i
  brif c, block2, block3
block2:
  one = iconst.i64 1
  ni = iadd i, one
  na = iadd acc, one
  jump block1(ni, na)
block3:
  return acc
}
"#;
        check_rewritten_no_cmov(
            umin_u,
            "umin_u",
            &[
                vec![Val::i64(0), Val::i64(0)],
                vec![Val::i64(3), Val::i64(9)],
                vec![Val::i64(20), Val::i64(9)],
            ],
        );

        // (d) Ushr(end, k).
        let ushr_u = r#"
func @ushr_u(i64) -> i64 export {
block0(end: i64):
  k = iconst.i64 2
  start = ushr end, k
  acc0 = iconst.i64 0
  jump block1(start, acc0)
block1(i: i64, acc: i64):
  c = icmp ult i, end
  brif c, block2, block3
block2:
  one = iconst.i64 1
  ni = iadd i, one
  na = iadd acc, one
  jump block1(ni, na)
block3:
  return acc
}
"#;
        check_rewritten_no_cmov(
            ushr_u,
            "ushr_u",
            &[vec![Val::i64(0)], vec![Val::i64(1)], vec![Val::i64(15)], vec![Val::i64(32)]],
        );

        // (e1) Vectorized tail: Iadd(base, Band(Isub(end, base), mask)) with guarded base <=u end.
        let vec_tail_u = r#"
func @vec_tail(i64, i64) -> i64 export {
block0(base: i64, end: i64):
  g = icmp ule base, end
  brif g, block1, block4
block1:
  d = isub end, base
  mask = iconst.i64 -4
  v = band d, mask
  start = iadd v, base
  acc0 = iconst.i64 0
  jump block2(start, acc0)
block2(i: i64, acc: i64):
  c = icmp ult i, end
  brif c, block3, block5
block3:
  one = iconst.i64 1
  ni = iadd i, one
  na = iadd acc, one
  jump block2(ni, na)
block4:
  z = iconst.i64 0
  return z
block5:
  return acc
}
"#;
        check_rewritten_no_cmov(
            vec_tail_u,
            "vec_tail",
            &[
                vec![Val::i64(0), Val::i64(0)],
                vec![Val::i64(2), Val::i64(9)],
                vec![Val::i64(5), Val::i64(5)],
                vec![Val::i64(9), Val::i64(2)],
            ],
        );

        // (e2) Vectorized tail with Umax(end, base) AND guarded base <=u end.
        let vec_tail_umax = r#"
func @vec_tail_umax(i64, i64) -> i64 export {
block0(base: i64, end: i64):
  g = icmp ugt base, end
  brif g, block4, block1
block1:
  m = umax end, base
  d = isub m, base
  mask = iconst.i64 -4
  v = band d, mask
  start = iadd base, v
  acc0 = iconst.i64 0
  jump block2(start, acc0)
block2(i: i64, acc: i64):
  c = icmp ult i, end
  brif c, block3, block5
block3:
  one = iconst.i64 1
  ni = iadd i, one
  na = iadd acc, one
  jump block2(ni, na)
block4:
  z = iconst.i64 0
  return z
block5:
  return acc
}
"#;
        // Note: `m = umax` already existed in the input, so check the pass didn't add a second `umax`.
        {
            let orig = parse(vec_tail_umax);
            let mut opt = orig.clone();
            assert!(apply(&mut opt));
            let t = text(&opt, "vec_tail_umax");
            assert_eq!(t.matches(" = umax ").count(), 1, "must not emit a new umax:\n{t}");
            let oid = orig.decls.func_by_name("vec_tail_umax").unwrap();
            let nid = opt.decls.func_by_name("vec_tail_umax").unwrap();
            for (base, end) in [(0i64, 0), (2, 9), (5, 5), (9, 2)] {
                let args = [Val::i64(base), Val::i64(end)];
                check_refines(&run_outcome(&orig, oid, &args, 1_000_000), &run_outcome(&opt, nid, &args, 1_000_000)).unwrap();
            }
        }

        // (f) Dominating branch edge into preheader (false edge of `ugt start, end` proves `start <=u end`).
        let dom_guard_u = r#"
func @dom_u(i64, i64) -> i64 export {
block0(start: i64, end: i64):
  g = icmp ugt start, end
  brif g, block4, block1
block1:
  acc0 = iconst.i64 0
  jump block2(start, acc0)
block2(i: i64, acc: i64):
  c = icmp ult i, end
  brif c, block3, block5
block3:
  one = iconst.i64 1
  ni = iadd i, one
  na = iadd acc, one
  jump block2(ni, na)
block4:
  z = iconst.i64 0
  return z
block5:
  return acc
}
"#;
        check_rewritten_no_cmov(
            dom_guard_u,
            "dom_u",
            &[
                vec![Val::i64(0), Val::i64(0)],
                vec![Val::i64(2), Val::i64(8)],
                vec![Val::i64(8), Val::i64(2)],
                vec![Val::i64(u64::MAX as i64 - 3), Val::i64(u64::MAX as i64)],
            ],
        );
    }

    #[test]
    fn signed_and_equality_zero_cmov_fast_paths() {
        // Signed `start == 0`: (a) non-negative constant end.
        let s0_const = r#"
func @s0_const() -> i64 export {
block0:
  z = iconst.i64 0
  n = iconst.i64 7
  jump block1(z, z)
block1(i: i64, acc: i64):
  c = icmp sgt n, i
  brif c, block2, block3
block2:
  one = iconst.i64 1
  ni = iadd i, one
  na = iadd acc, one
  jump block1(ni, na)
block3:
  return acc
}
"#;
        check_rewritten_no_cmov(s0_const, "s0_const", &[vec![]]);

        // Signed `start == 0`: (b) `uext` from narrower integer (`i32 -> i64`).
        let s0_uext = r#"
func @s0_uext(i32) -> i64 export {
block0(n32: i32):
  z = iconst.i64 0
  n = uext.i64 n32
  jump block1(z, z)
block1(i: i64, acc: i64):
  c = icmp slt i, n
  brif c, block2, block3
block2:
  one = iconst.i64 1
  ni = iadd i, one
  na = iadd acc, one
  jump block1(ni, na)
block3:
  return acc
}
"#;
        check_rewritten_no_cmov(s0_uext, "s0_uext", &[vec![Val::i32(0)], vec![Val::i32(5)], vec![Val::i32(100)]]);

        // Signed `start == 0`: (c) `band(x, mask)` with non-negative mask.
        let s0_band = r#"
func @s0_band(i32) -> i32 export {
block0(x: i32):
  z = iconst.i32 0
  mask = iconst.i32 63
  n = band x, mask
  jump block1(z, z)
block1(i: i32, acc: i32):
  c = icmp sgt n, i
  brif c, block2, block3
block2:
  one = iconst.i32 1
  ni = iadd i, one
  na = iadd acc, one
  jump block1(ni, na)
block3:
  return acc
}
"#;
        check_rewritten_no_cmov(s0_band, "s0_band", &[vec![Val::i32(-1)], vec![Val::i32(0)], vec![Val::i32(25)]]);

        // Signed `start == 0`: (d) `ushr(x, k)` with 0 < k < bits.
        let s0_ushr = r#"
func @s0_ushr(i32) -> i32 export {
block0(x: i32):
  z = iconst.i32 0
  k = iconst.i32 28
  n = ushr x, k
  jump block1(z, z)
block1(i: i32, acc: i32):
  c = icmp slt i, n
  brif c, block2, block3
block2:
  one = iconst.i32 1
  ni = iadd i, one
  na = iadd acc, one
  jump block1(ni, na)
block3:
  return acc
}
"#;
        check_rewritten_no_cmov(
            s0_ushr,
            "s0_ushr",
            &[vec![Val::i32(0)], vec![Val::i32(-1)], vec![Val::i32(i32::MIN)], vec![Val::i32(0x3000_0000)]],
        );

        // Signed `start == 0`: (e) dominating branch proving `0 <=s end`.
        let s0_dom = r#"
func @s0_dom(i64) -> i64 export {
block0(n: i64):
  z = iconst.i64 0
  g = icmp sge n, z
  brif g, block1, block4
block1:
  jump block2(z, z)
block2(i: i64, acc: i64):
  c = icmp sgt n, i
  brif c, block3, block5
block3:
  one = iconst.i64 1
  ni = iadd i, one
  na = iadd acc, one
  jump block2(ni, na)
block4:
  return z
block5:
  return acc
}
"#;
        check_rewritten_no_cmov(
            s0_dom,
            "s0_dom",
            &[vec![Val::i64(i64::MIN)], vec![Val::i64(-5)], vec![Val::i64(0)], vec![Val::i64(1)], vec![Val::i64(25)]],
        );

        // Signed `start != 0`: guarded `i32` with negated `sge i, end` polarity.
        let signed_nonzero_i32 = r#"
func @count_s(i32, i32) -> i32 export {
block0(start: i32, end: i32):
  g = icmp sle start, end
  brif g, block1, block4
block1:
  acc0 = iconst.i32 0
  jump block2(start, acc0)
block2(i: i32, acc: i32):
  c = icmp sge i, end
  brif c, block5, block3
block3:
  one = iconst.i32 1
  ni = iadd i, one
  na = iadd acc, one
  jump block2(ni, na)
block4:
  z = iconst.i32 0
  return z
block5:
  return acc
}
"#;
        check_rewritten_no_cmov(
            signed_nonzero_i32,
            "count_s",
            &[
                vec![Val::i32(0), Val::i32(0)],
                vec![Val::i32(-5), Val::i32(5)],
                vec![Val::i32(-10), Val::i32(-3)],
                vec![Val::i32(5), Val::i32(-5)],
                vec![Val::i32(i32::MIN), Val::i32(i32::MIN + 4)],
                vec![Val::i32(i32::MAX - 3), Val::i32(i32::MAX)],
                vec![Val::i32(i32::MAX), Val::i32(i32::MIN)],
            ],
        );

        // Signed `start != 0`: both negative constants `-6..-1`.
        let signed_const = r#"
func @signed_const() -> i32 export {
block0:
  s = iconst.i32 -6
  e = iconst.i32 -1
  acc0 = iconst.i32 0
  jump block1(s, acc0)
block1(i: i32, acc: i32):
  c = icmp slt i, e
  brif c, block2, block3
block2:
  one = iconst.i32 1
  ni = iadd i, one
  na = iadd acc, one
  jump block1(ni, na)
block3:
  return acc
}
"#;
        check_rewritten_no_cmov(signed_const, "signed_const", &[vec![]]);

        // Equality (`ne` with `start == 0` and non-zero `start` including wrap-around).
        let eq_zero = LOOP.replace("icmp ugt n, i", "icmp ne n, i");
        check_rewritten_no_cmov(
            &eq_zero,
            "count",
            &[
                vec![Val::i64(0), Val::i64(3)],
                vec![Val::i64(1), Val::i64(3)],
                vec![Val::i64(7), Val::i64(3)],
                vec![Val::i64(42), Val::i64(3)],
            ],
        );

        let eq_wrap_i32 = r#"
func @count_ne(i32, i32) -> i32 export {
block0(start: i32, end: i32):
  acc0 = iconst.i32 0
  jump block1(start, acc0)
block1(i: i32, acc: i32):
  c = icmp eq i, end
  brif c, block3, block2
block2:
  one = iconst.i32 1
  ni = iadd i, one
  na = iadd acc, one
  jump block1(ni, na)
block3:
  return acc
}
"#;
        check_rewritten_no_cmov(
            eq_wrap_i32,
            "count_ne",
            &[
                vec![Val::i32(0), Val::i32(0)],
                vec![Val::i32(3), Val::i32(10)],
                vec![Val::i32((u32::MAX - 2) as i32), Val::i32(3)],
                vec![Val::i32(i32::MAX - 1), Val::i32((i32::MAX as u32 + 3) as i32)],
            ],
        );
    }
}
