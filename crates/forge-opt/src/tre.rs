//! Tail recursion elimination: a call of the function itself whose result
//! is returned as it is, or combined with a value computed before the call
//! by an associative and commutative integer operation, becomes a jump back
//! to the start of the function.
//!
//! ```text
//! fib(n):  brif (n < 2), base, rec         fib(n):     jump head(n, 0)
//! rec:     a = call fib(n - 1)             head(n, acc): brif (n < 2), base, rec
//!          b = call fib(n - 2)        =>   rec:  a = call fib(n - 1)
//!          s = iadd a, b                         acc2 = iadd acc, a
//!          return s                              jump head(n - 2, acc2)
//! base:    return n                        base: r = iadd acc, n
//!                                                return r
//! ```
//! `fib(n - 1) + fib(n - 2)` then makes half the calls (LLVM's
//! `TailCallElim` does the same from O1 up). The new entry block passes the
//! function's parameters and the identity of the operation (0, 1 or all
//! ones) to the old one, which the verifier keeps free of predecessors.
//!
//! The call must be a direct call of the function, not the invoking call of
//! an `invoke` (a handler of this function would run once per level), and
//! only pure instructions that do not use its result may follow it before
//! the combining operation and the return. Every iteration of the loop reuses
//! the frame, so the function must have no stack slots (a pointer to one
//! could reach the callee), no variadic arguments and only plain parameters,
//! and its definition must be the one its calls reach (not `weak`).
//! Loads that are `readonly` while the function runs (through a `&T`
//! argument) lose that mark, as in inlining: one iteration of the loop is a
//! call nested in the previous ones.

use forge_ir::*;
use smallvec::SmallVec;

use crate::PassCtx;

/// A `return` that a self-call feeds.
struct Site {
    block: Block,
    call: Inst,
    /// The combining operation (`None`: the call's result is returned as is).
    op: Option<Inst>,
    /// The value the call's result is combined with.
    other: Option<Value>,
    ret: Inst,
}

fn identity(op: BinaryOp) -> Option<i64> {
    match op {
        BinaryOp::Iadd | BinaryOp::Bor | BinaryOp::Bxor => Some(0),
        BinaryOp::Imul => Some(1),
        BinaryOp::Band => Some(-1),
        _ => None,
    }
}

/// The site `block` ends with, if any.
fn site(f: &Function, block: Block, me: FuncId, uses: &[u32]) -> Option<Site> {
    let insts = f.block_insts(block);
    let (&ret, body) = insts.split_last()?;
    let InstData::Return { args } = *f.inst(ret) else { return None };
    // The last call of the block, with only pure instructions after it.
    let at = body.iter().rposition(|&i| !f.inst(i).is_pure())?;
    let call = body[at];
    let InstData::Call { callee, .. } = *f.inst(call) else { return None };
    if callee != me {
        return None;
    }
    let returned: SmallVec<[Value; 1]> = f.list(args).iter().map(|&v| f.resolve(v)).collect();
    match (f.num_results(call), returned.as_slice()) {
        (0, []) => Some(Site { block, call, op: None, other: None, ret }),
        (1, &[r]) => {
            let c = f.first_result(call);
            if uses[c.index()] != 1 {
                return None;
            }
            if r == c {
                return Some(Site { block, call, op: None, other: None, ret });
            }
            // `r = op c, x` (or `op x, c`) after the call, used only by the return.
            let op = f.value_inst(r)?;
            let InstData::Binary { op: bop, args: [a, b] } = *f.inst(op) else { return None };
            if identity(bop).is_none() || !f.value_type(r).is_int() || uses[r.index()] != 1 || !body[at + 1..].contains(&op) {
                return None;
            }
            let (a, b) = (f.resolve(a), f.resolve(b));
            let other = if a == c && b != c {
                b
            } else if b == c && a != c {
                a
            } else {
                return None;
            };
            Some(Site { block, call, op: Some(op), other: Some(other), ret })
        }
        _ => None,
    }
}

/// For a branching recursion, the other operand of the accumulator update
/// may itself be a recursive call. Inline just its entry test when one arm
/// immediately returns an argument. This skips the call and its frame at
/// the leaves, without cloning the recursive body or reordering the calls.
fn bypass_leaf(f: &mut Function, head: Block, me: FuncId, site: &mut Site, uses: &[u32]) {
    let Some(other) = site.other else { return };
    let Some(call) = f.value_inst(other) else { return };
    let InstData::Call { callee, args } = *f.inst(call) else { return };
    if callee != me || uses[other.index()] != 1 {
        return;
    }
    let Some(pos) = f.block_insts(site.block).iter().position(|&i| i == call) else { return };
    let &[limit, test, branch] = f.block_insts(head) else { return };
    let InstData::Iconst { ty: limit_ty, imm: bound_imm } = *f.inst(limit) else { return };
    let InstData::Icmp { cc, args: [x, bound] } = *f.inst(test) else { return };
    let InstData::Brif { cond, then_dest, else_dest } = *f.inst(branch) else { return };
    if f.resolve(cond) != f.first_result(test) || f.resolve(bound) != f.first_result(limit) {
        return;
    }
    let argument = |v| {
        let ValueDef::Param(b, i) = f.value_def(f.resolve(v)) else { return None };
        (b == head).then(|| f.resolve(f.list(args)[i as usize]))
    };
    let Some(input) = argument(x) else { return };
    let leaf = |b| {
        let &[ret] = f.block_insts(b) else { return None };
        let InstData::Return { args } = *f.inst(ret) else { return None };
        let rv = f.resolve(f.list(args)[0]);
        argument(rv).map(|v| (v, rv))
    };
    let (cc, value, leaf_ret_param, non_leaf_block) = match (leaf(then_dest.block), leaf(else_dest.block)) {
        (Some((v, rv)), None) => (cc, v, rv, else_dest.block),
        (None, Some((v, rv))) => (cc.inverse(), v, rv, then_dest.block),
        _ => return,
    };

    // Direct-exit leaf bypass (`gap_closure_proofs.lean` §1):
    // When `head` tests unsigned `x < bound` (`bound >= 2`), the base arm returns `x`,
    // `site.block` is entered solely from the non-leaf arm (`x >= bound`), and
    // `input = x - j`, `tail_x = x - k` with `0 < j <= k <= bound`, then `input < bound`
    // guarantees `tail_x <= input < bound` with zero wraparound. Exit directly with
    // `comb = op(input, tail_x)` (which TRE combines with `acc`) instead of bouncing
    // through a 2-predecessor `join` block, eliminating `mov rax, rdi` + `jmp` on
    // every recursive call and the redundant header check at every leaf.
    let b = site.block;
    let direct_exit_info = (|| -> Option<(BinaryOp, u64, u64, u64)> {
        if cc != IntCC::Ult || !matches!(limit_ty, Type::I32 | Type::I64) || leaf_ret_param != f.resolve(x) || b != non_leaf_block {
            return None;
        }
        let mask: u64 = if limit_ty == Type::I32 { u32::MAX as u64 } else { u64::MAX };
        let bound_u = (bound_imm as u64) & mask;
        if bound_u < 2 {
            return None;
        }
        let op_inst = site.op?;
        let InstData::Binary { op: bop, .. } = *f.inst(op_inst) else { return None };
        let InstData::Call { args: tail_args, .. } = *f.inst(site.call) else { return None };
        let ValueDef::Param(_, x_idx) = f.value_def(f.resolve(x)) else { return None };
        let tail_x = f.resolve(f.list(tail_args)[x_idx as usize]);
        // `b` must only be entered from `head` so `x >= bound` holds unconditionally.
        let mut pred_edges = 0u32;
        for &blk in &f.layout {
            for t in f.successors(blk) {
                if t == b {
                    pred_edges += 1;
                }
            }
        }
        if pred_edges != 1 {
            return None;
        }
        // Every instruction after `call` in `b` other than `site.call` must be pure.
        let insts_b = f.block_insts(b);
        for &inst in &insts_b[pos + 1..] {
            if inst != site.call && !f.inst(inst).is_pure() && !matches!(f.inst(inst), InstData::Return { .. }) {
                return None;
            }
        }
        // Match `v = isub x, c` or `v = iadd x, -c` with positive `c <= bound_u`.
        let sub_const = |v: Value| -> Option<u64> {
            let vi = f.value_inst(f.resolve(v))?;
            let InstData::Binary { op, args: [a, rhs] } = *f.inst(vi) else { return None };
            let (a, rhs) = (f.resolve(a), f.resolve(rhs));
            let const_u = |val: Value| -> Option<u64> {
                let ci = f.value_inst(val)?;
                let InstData::Iconst { imm, .. } = *f.inst(ci) else { return None };
                Some((imm as u64) & mask)
            };
            match op {
                BinaryOp::Isub if a == f.resolve(x) => const_u(rhs),
                BinaryOp::Iadd if a == f.resolve(x) => const_u(rhs).map(|c| c.wrapping_neg() & mask),
                BinaryOp::Iadd if rhs == f.resolve(x) => const_u(a).map(|c| c.wrapping_neg() & mask),
                _ => None,
            }
        };
        let j = sub_const(input)?;
        let k = sub_const(tail_x)?;
        if j > 0 && j <= k && k <= bound_u {
            Some((bop, bound_u, j, k))
        } else {
            None
        }
    })();

    if let Some((bop, bound_u, j, k)) = direct_exit_info {
        let leaf_exit = f.append_block();
        let slow = f.append_block();
        let rest = f.blocks[b.index()].insts.split_off(pos + 1);
        f.blocks[b.index()].insts.pop();
        let (cmp, cond) = crate::util::make1(f, InstData::Icmp { cc, args: [input, bound] }, Type::I8);
        f.append_inst(b, cmp);
        let then_dest = f.block_call(leaf_exit, &[]);
        let else_dest = f.block_call(slow, &[]);
        let br = f.make_inst(InstData::Brif { cond, then_dest, else_dest }, &[]);
        f.append_inst(b, br);
        // Leaf exit: return `bop(input, x - k)` (TRE appends `acc` combine).
        // For the unique `bound == 2, j == 1, k == 2` case (`x == 2`, `input == 1`, `next_x == 0`),
        // `bop(1, 0)` folds to a single constant (`gap_closure_proofs.lean` `tre_fib_leaf_uniquely_two`).
        let ret_val = if bound_u == 2 && j == 1 && k == 2 {
            let imm = match bop {
                BinaryOp::Iadd | BinaryOp::Bor | BinaryOp::Bxor => 1i64,
                BinaryOp::Imul | BinaryOp::Band => 0i64,
                _ => unreachable!(),
            };
            let (ci, cv) = crate::util::make1(f, InstData::Iconst { ty: limit_ty, imm }, limit_ty);
            f.append_inst(leaf_exit, ci);
            cv
        } else {
            let (ki, kv) = crate::util::make1(f, InstData::Iconst { ty: limit_ty, imm: k as i64 }, limit_ty);
            f.append_inst(leaf_exit, ki);
            let (subi, next_x) = crate::util::make1(f, InstData::Binary { op: BinaryOp::Isub, args: [f.resolve(x), kv] }, limit_ty);
            f.append_inst(leaf_exit, subi);
            let (combi, combv) = crate::util::make1(f, InstData::Binary { op: bop, args: [input, next_x] }, limit_ty);
            f.append_inst(leaf_exit, combi);
            combv
        };
        let rargs = f.make_list(&[ret_val]);
        let rinst = f.make_inst(InstData::Return { args: rargs }, &[]);
        f.append_inst(leaf_exit, rinst);
        f.append_inst(slow, call);
        f.blocks[slow.index()].insts.extend(rest);
        site.block = slow;
        return;
    }

    // The call's only use is the combine that TRE will replace. Thread the
    // selected result through the continuation to that new combine instead.
    let slow = f.append_block();
    let join = f.append_block();
    let rest = f.blocks[b.index()].insts.split_off(pos + 1);
    f.blocks[b.index()].insts.pop();
    f.blocks[join.index()].insts = rest;
    let (cmp, cond) = crate::util::make1(f, InstData::Icmp { cc, args: [input, bound] }, Type::I8);
    f.append_inst(b, cmp);
    let then_dest = f.block_call(join, &[value]);
    let else_dest = f.block_call(slow, &[]);
    let br = f.make_inst(InstData::Brif { cond, then_dest, else_dest }, &[]);
    f.append_inst(b, br);
    f.append_inst(slow, call);
    let dest = f.block_call(join, &[other]);
    let j = f.make_inst(InstData::Jump { dest }, &[]);
    f.append_inst(slow, j);
    site.block = join;
    site.other = Some(f.append_block_param(join, f.value_type(other)));
}

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    let Some(head) = f.entry_block() else { return false };
    if !f.slots.is_empty() || f.sig.variadic_from.is_some() || f.sig.returns.len() > 1 {
        return false;
    }
    if f.sig.params.iter().chain(&f.sig.returns).any(|p| p.purpose != ArgPurpose::Normal) {
        return false;
    }
    // The function's own id, from a call of it.
    let mut me = None;
    for (_, i) in f.layout_insts() {
        match *f.inst(i) {
            InstData::Call { callee, .. } if me.is_none() && cx.decls.func(callee).name == f.name => me = Some(callee),
            InstData::VariadicStart => return false,
            _ => {}
        }
    }
    let Some(me) = me else { return false };
    // A weak definition may not be the one its own calls reach.
    let d = cx.decls.func(me);
    if !d.linkage.is_definition() || d.linkage == Linkage::Weak || d.sig != f.sig {
        return false;
    }
    let uses = f.use_counts();
    let mut sites: Vec<Site> = f.layout.iter().filter_map(|&b| site(f, b, me, &uses)).collect();
    // One accumulator: the operation of the first combining site.
    let acc_op = sites.iter().find_map(|s| s.op).map(|op| match *f.inst(op) {
        InstData::Binary { op, .. } => op,
        _ => unreachable!(),
    });
    if let Some(acc_op) = acc_op {
        sites.retain(|s| s.op.is_none_or(|op| matches!(*f.inst(op), InstData::Binary { op, .. } if op == acc_op)));
    }
    if sites.is_empty() {
        return false;
    }

    if cx.level == crate::OptLevel::O3 && d.inline != InlineHint::Never && f.pgo_block_counts.is_empty()
        && let [site] = sites.as_mut_slice()
    {
        bypass_leaf(f, head, me, site, &uses);
    }

    // A new entry block, which jumps to the old one with the parameters.
    let entry = f.create_block();
    f.layout.insert(0, entry);
    let params: SmallVec<[Value; 6]> = f.block_params(head).to_vec().into();
    let mut forwarded: SmallVec<[Value; 7]> = params.iter().map(|&p| f.append_block_param(entry, f.value_type(p))).collect();
    let acc = acc_op.map(|op| {
        let ty = f.sig.returns[0].ty;
        let init = f.make_inst(InstData::Iconst { ty, imm: identity(op).unwrap() }, &[ty]);
        f.append_inst(entry, init);
        forwarded.push(f.first_result(init));
        (op, f.append_block_param(head, ty))
    });
    let dest = f.block_call(head, &forwarded);
    let jump = f.make_inst(InstData::Jump { dest }, &[]);
    f.append_inst(entry, jump);
    if !f.pgo_block_counts.is_empty() {
        let count = f.pgo_block_counts.get(head.index()).copied().unwrap_or(crate::pgo::PGO_COUNT_UNKNOWN);
        f.pgo_block_counts.resize(f.blocks.len(), crate::pgo::PGO_COUNT_UNKNOWN);
        f.pgo_block_counts[entry.index()] = count;
    }

    // Each site jumps back with the call's arguments (and the new accumulator).
    let mut is_site = vec![false; f.blocks.len()];
    for s in &sites {
        is_site[s.block.index()] = true;
        let mut args: SmallVec<[Value; 7]> = f.inst_args(s.call).into_iter().collect();
        let keep: Vec<Inst> = f.block_insts(s.block).iter().copied().filter(|&i| i != s.call && Some(i) != s.op && i != s.ret).collect();
        f.blocks[s.block.index()].insts = keep;
        if let Some((op, acc)) = acc {
            let next = match s.other {
                Some(x) => {
                    let ty = f.value_type(acc);
                    let combine = f.make_inst(InstData::Binary { op, args: [acc, x] }, &[ty]);
                    f.copy_loc(s.op.unwrap(), combine);
                    f.append_inst(s.block, combine);
                    f.first_result(combine)
                }
                None => acc,
            };
            args.push(next);
        }
        let dest = f.block_call(head, &args);
        let back = f.make_inst(InstData::Jump { dest }, &[]);
        f.copy_loc(s.call, back);
        f.append_inst(s.block, back);
    }

    // The other returns combine what they return with the accumulator.
    if let Some((op, acc)) = acc {
        let ty = f.value_type(acc);
        for bi in 1..f.layout.len() {
            let b = f.layout[bi];
            if is_site[b.index()] {
                continue;
            }
            let Some(ret) = f.terminator(b) else { continue };
            let InstData::Return { args } = *f.inst(ret) else { continue };
            let v = f.resolve(f.list(args)[0]);
            let combine = f.make_inst(InstData::Binary { op, args: [acc, v] }, &[ty]);
            f.copy_loc(ret, combine);
            let r = f.first_result(combine);
            let insts = &mut f.blocks[b.index()].insts;
            insts.insert(insts.len() - 1, combine);
            let args = f.make_list(&[r]);
            *f.inst_mut(ret) = InstData::Return { args };
        }
    }

    // `readonly` while the function runs: no longer from one iteration to the next.
    for (_, i) in f.layout_insts().collect::<Vec<_>>() {
        if let InstData::Load { flags, .. } = &mut f.insts[i.index()]
            && flags.contains(MemFlags::SCOPED)
        {
            *flags = flags.without(MemFlags::SCOPED).without(MemFlags::READONLY);
        }
    }
    f.emit_order.clear();
    true
}
