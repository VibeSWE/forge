//! Sinks a computation into the only branch target that uses it.
//!
//! ```text
//! loop: rest_len = isub n, i              loop: b = load.i8 p+i
//!       b = load.i8 p+i                         brif b, esc, loop
//!       brif b, esc, loop            =>   esc:  rest_len = isub n, i
//! esc:  ... rest_len ...                        ... rest_len ...
//! ```
//! `bytes.split_at(i)` / `split_first()` in a scanning loop compute the
//! remainder of the slice on every iteration, for the exit that handles a
//! special byte. A pure instruction all of whose uses are dominated by one
//! successor of its block, a successor that has no other predecessor, is
//! computed there instead: the other paths out of the block no longer pay
//! for it (nor keep its result in a register or a stack slot).
//!
//! A cycle through the target must pass through its sole predecessor too,
//! so sinking cannot move the computation into a deeper loop. Nonvolatile
//! `readonly notrap` loads can also sink through an ordinary branch when
//! the rest of the source block has no memory or control effects.

use forge_ir::*;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::util::{iconst_of, make1, resolve_args};

/// Maximum number of distinct branch/switch arms into which an `iconst` may be
/// cloned when it is unused in the defining block and on at least one other arm.
const MAX_CONST_CLONE_ARMS: usize = 3;

fn sinkable(d: &InstData, loads_ok: bool) -> bool {
    if let InstData::Load { flags, .. } = *d {
        return loads_ok && flags.contains(MemFlags::READONLY);
    }
    // Floating/vector constants and addresses are placed by `fsched` and the
    // backend; integer constants sink into dominated cold/switch arms so hot
    // loops with calls do not materialize dead immediates every iteration.
    d.is_pure()
        && !matches!(
            d,
            InstData::Fconst { .. }
                | InstData::Vconst { .. }
                | InstData::StackAddr { .. }
                | InstData::SymbolAddr { .. }
        )
}

pub fn run(f: &mut Function, _cx: &PassCtx) -> bool {
    let ana = crate::util::analyses(f);
    let cfg = &ana.cfg;
    let target_of = |b: Block, t: Block| t != b && cfg.preds(t).len() == 1;
    let has_target = |b: Block| {
        let s = cfg.succs(b);
        s.len() >= 2 && s.iter().any(|&t| target_of(b, t))
    };
    if !f.layout.iter().any(|&b| has_target(b)) {
        return false;
    }
    let ana = crate::util::analyses_dom(f);
    let dt = ana.dt();
    let may_loop = f.opt_size == OptSize::None && crate::util::may_have_loops(f);
    let mut loops_ana: Option<std::rc::Rc<crate::util::Analyses>> = None;
    let mut inst_block = vec![Block::INVALID; f.insts.len()];
    let mut users: Vec<SmallVec<[Inst; 2]>> = vec![SmallVec::new(); f.values.len()];
    for &b in &f.layout {
        for &i in f.block_insts(b) {
            inst_block[i.index()] = b;
            f.for_each_arg(i, |v| users[f.resolve(v).index()].push(i));
        }
    }
    let mut changed = false;
    let mut moved: Vec<(Inst, Block)> = Vec::new();
    // Reverse post-order: a computation keeps sinking through a chain of
    // branches. Within a block, users sink before their operands.
    for bi in 0..dt.rpo.len() {
        let b = dt.rpo[bi];
        if !has_target(b) {
            continue;
        }
        let succ_count = cfg.succs(b).len();
        let targets: SmallVec<[Block; 2]> = cfg.succs(b).iter().copied().filter(|&t| target_of(b, t)).collect();
        let b_term = f.terminator(b);
        let is_two_way_brif = targets.len() == 2
            && b_term.is_some_and(|t| matches!(*f.inst(t), InstData::Brif { then_dest, else_dest, .. } if then_dest.block != else_dest.block));
        moved.clear();
        let n = f.block_insts(b).len();
        // A call (including the call of an invoke), store, atomic access,
        // fence or volatile load can change what a later read observes.
        let mut loads_ok = b_term.is_some_and(|t| matches!(f.inst(t), InstData::Brif { .. } | InstData::Switch { .. }));
        for k in (0..n.saturating_sub(1)).rev() {
            let i = f.block_insts(b)[k];
            let d = *f.inst(i);
            loads_ok &= d.is_pure()
                || matches!(d, InstData::Load { flags, .. } if flags.contains(MemFlags::NOTRAP) && !flags.contains(MemFlags::VOLATILE));
            if !sinkable(&d, loads_ok) {
                continue;
            }
            let is_iconst = matches!(d, InstData::Iconst { .. });
            // Cheap integer step `iv +/- const` across a 2-way `brif` whose
            // two targets both have `b` as their sole predecessor.
            let iv_step_base: Option<Value> = if f.opt_size == OptSize::None
                && is_two_way_brif
                && f.num_results(i) == 1
                && let InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub, args: [x, y] } = d
            {
                let (rx, ry) = (f.resolve(x), f.resolve(y));
                let base = match (d, iconst_of(f, rx).is_some(), iconst_of(f, ry).is_some()) {
                    (InstData::Binary { op: BinaryOp::Iadd, .. }, true, false) => Some(ry),
                    (InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub, .. }, false, true) => Some(rx),
                    _ => None,
                };
                base.filter(|&v| f.value_type(v).is_int() && f.value_type(v).bits() <= 64)
            } else {
                None
            };
            let mut used_targets: SmallVec<[Block; 4]> = SmallVec::new();
            let mut ok = true;
            let mut has_in_b_use = false;
            let mut in_b_addr_only = true;
            'uses: for r in f.inst_results(i) {
                for &u in &users[r.index()] {
                    let ub = inst_block[u.index()];
                    if !ub.is_valid() || !dt.is_reachable(ub) {
                        ok = false;
                        in_b_addr_only = false;
                        break 'uses;
                    }
                    if ub == b {
                        has_in_b_use = true;
                        let is_mem_addr = match *f.inst(u) {
                            InstData::Load { addr, .. } => f.resolve(addr) == r,
                            InstData::Store { addr, value, .. } => f.resolve(addr) == r && f.resolve(value) != r,
                            _ => false,
                        };
                        in_b_addr_only &= is_mem_addr;
                        ok = false;
                        continue;
                    }
                    let Some(&t) = targets.iter().find(|&&t| dt.dominates(t, ub)) else {
                        ok = false;
                        in_b_addr_only = false;
                        break 'uses;
                    };
                    if !used_targets.contains(&t) {
                        if !is_iconst && iv_step_base.is_none() && !used_targets.is_empty() {
                            ok = false;
                            in_b_addr_only = false;
                            break 'uses;
                        }
                        used_targets.push(t);
                        if used_targets.len() > MAX_CONST_CLONE_ARMS {
                            ok = false;
                            in_b_addr_only = false;
                            break 'uses;
                        }
                    }
                }
            }
            // Case C2: `base +/- idx` used only as Load/Store address(es) in a
            // loop block `b`, plus uses dominated by one exit/cold/call single-
            // pred target `t`. Cloning the add into `t` leaves `other_uses == 0`
            // in `b` so the backend folds `[base + idx]` directly into the load.
            if !ok
                && may_loop
                && has_in_b_use
                && in_b_addr_only
                && used_targets.len() == 1
                && f.num_results(i) == 1
                && let InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub, args: [x, y] } = d
                && f.value_type(f.first_result(i)) == Type::I64
            {
                let t = used_targets[0];
                let (rx, ry) = (f.resolve(x), f.resolve(y));
                let live_past_b = |v: Value| {
                    iconst_of(f, v).is_some()
                        || users[v.index()].iter().any(|&u| {
                            let ub = inst_block[u.index()];
                            ub.is_valid() && (ub != b || Some(u) == b_term)
                        })
                };
                // If an operand `v` died in `b` only because `bump` rewrote its
                // later uses through `step = iadd(v, c)` (which IS live past
                // `b`), we can recover `v` in `t` as `step + (-c)` without
                // extending `v`'s live range across `step` in `b`.
                let find_live_or_step = |v: Value| -> Option<(Value, Option<(Value, i64)>)> {
                    if live_past_b(v) {
                        return Some((v, None));
                    }
                    if f.value_type(v) != Type::I64 {
                        return None;
                    }
                    for &u in &users[v.index()] {
                        if u == i || inst_block[u.index()] != b || f.num_results(u) != 1 {
                            continue;
                        }
                        if let InstData::Binary { op: BinaryOp::Iadd, args: [a, b2] } = *f.inst(u) {
                            let (ra, rb) = (f.resolve(a), f.resolve(b2));
                            let delta = if ra == v {
                                iconst_of(f, rb).map(|(_, c)| c as i64)
                            } else if rb == v {
                                iconst_of(f, ra).map(|(_, c)| c as i64)
                            } else {
                                None
                            };
                            if let Some(c) = delta {
                                let step = f.first_result(u);
                                if live_past_b(step) {
                                    return Some((v, Some((step, c))));
                                }
                            }
                        }
                    }
                    None
                };
                if let (Some((_, x_step)), Some((_, y_step))) = (find_live_or_step(rx), find_live_or_step(ry)) {
                    let li = loops_ana.get_or_insert_with(|| crate::util::analyses_loops(f)).li();
                    if let Some(bl) = li.block_loop[b.index()] {
                        let in_loop_bl = |blk: Block| -> bool {
                            let mut cur = li.block_loop[blk.index()];
                            while let Some(l) = cur {
                                if l == bl {
                                    return true;
                                }
                                cur = li.loops[l as usize].parent;
                            }
                            false
                        };
                        let t_exits = !in_loop_bl(t);
                        let t_cold = f.blocks[t.index()].cold;
                        let blk_has_call = |blk: Block| {
                            f.block_insts(blk).iter().any(|&bi| {
                                matches!(*f.inst(bi), InstData::Call { .. } | InstData::CallIndirect { .. })
                            })
                        };
                        let t_call_side = !t_exits
                            && !t_cold
                            && li.loops[bl as usize]
                                .blocks
                                .iter()
                                .any(|&blk| dt.dominates(t, blk) && blk_has_call(blk))
                            && cfg.succs(b).iter().any(|&s| {
                                s != t && in_loop_bl(s) && !f.blocks[s.index()].cold && !blk_has_call(s)
                            });
                        if t_exits || t_cold || t_call_side {
                            let r = f.first_result(i);
                            let mut emitted_for_t: SmallVec<[Inst; 5]> = SmallVec::new();
                            let mut resolve_op = |f: &mut Function,
                                                  orig: Value,
                                                  step: Option<(Value, i64)>,
                                                  inst_block: &mut Vec<Block>,
                                                  users: &mut Vec<SmallVec<[Inst; 2]>>|
                             -> Value {
                                if let Some((sv, c)) = step {
                                    let (ki, kv) = make1(
                                        f,
                                        InstData::Iconst { ty: Type::I64, imm: c.wrapping_neg() },
                                        Type::I64,
                                    );
                                    f.copy_loc(i, ki);
                                    let (si, rv) = make1(
                                        f,
                                        InstData::Binary { op: BinaryOp::Iadd, args: [sv, kv] },
                                        Type::I64,
                                    );
                                    f.copy_loc(i, si);
                                    let max_i = ki.index().max(si.index());
                                    if inst_block.len() <= max_i {
                                        inst_block.resize(max_i + 1, Block::INVALID);
                                    }
                                    let max_v = kv.index().max(rv.index());
                                    if users.len() <= max_v {
                                        users.resize_with(max_v + 1, SmallVec::new);
                                    }
                                    inst_block[ki.index()] = t;
                                    inst_block[si.index()] = t;
                                    users[sv.index()].push(si);
                                    users[kv.index()].push(si);
                                    emitted_for_t.push(ki);
                                    emitted_for_t.push(si);
                                    rv
                                } else {
                                    orig
                                }
                            };
                            let tx = resolve_op(f, rx, x_step, &mut inst_block, &mut users);
                            let ty_v = resolve_op(f, ry, y_step, &mut inst_block, &mut users);
                            let InstData::Binary { op, .. } = d else { unreachable!() };
                            let (ci, cv) = make1(f, InstData::Binary { op, args: [tx, ty_v] }, Type::I64);
                            f.copy_loc(i, ci);
                            if inst_block.len() <= ci.index() {
                                inst_block.resize(ci.index() + 1, Block::INVALID);
                            }
                            if users.len() <= cv.index() {
                                users.resize_with(cv.index() + 1, SmallVec::new);
                            }
                            inst_block[ci.index()] = t;
                            users[tx.index()].push(ci);
                            if ty_v != tx {
                                users[ty_v.index()].push(ci);
                            }
                            emitted_for_t.push(ci);
                            // Push in reverse execution order so `moved.iter().rev()`
                            // emits `[ki, si, ..., ci]` in valid SSA order at top of `t`.
                            for &ei in emitted_for_t.iter().rev() {
                                moved.push((ei, t));
                            }
                            let orig_users = users[r.index()].clone();
                            let mut kept_users: SmallVec<[Inst; 2]> = SmallVec::new();
                            let mut rewritten: SmallVec<[Inst; 4]> = SmallVec::new();
                            for u in orig_users {
                                let ub = inst_block[u.index()];
                                if ub == b {
                                    kept_users.push(u);
                                    continue;
                                }
                                if rewritten.contains(&u) {
                                    continue;
                                }
                                rewritten.push(u);
                                if f.inst(u).is_terminator()
                                    || f.inst(u).is_call()
                                    || matches!(f.inst(u), InstData::Return { .. })
                                {
                                    crate::thread::clone_lists(f, u);
                                }
                                resolve_args(f, u);
                                f.map_args(u, |v| if v == r { cv } else { v });
                                users[cv.index()].push(u);
                            }
                            users[r.index()] = kept_users;
                        }
                    }
                }
                continue;
            }
            // An unused instruction is left to dce.
            if !ok || used_targets.is_empty() {
                continue;
            }
            if used_targets.len() == 1 {
                let t = used_targets[0];
                inst_block[i.index()] = t;
                moved.push((i, t));
            } else if is_iconst && used_targets.len() < succ_count {
                // Clone the integer constant into the strict subset of single-
                // predecessor arms that use it; the remaining arm(s) no longer
                // materialize it.
                let r = f.first_result(i);
                let ty = f.value_type(r);
                let orig_users = users[r.index()].clone();
                let mut clones: SmallVec<[(Block, Value); 4]> = SmallVec::new();
                for &t in &used_targets {
                    let (ci, cv) = make1(f, d, ty);
                    f.copy_loc(i, ci);
                    if inst_block.len() <= ci.index() {
                        inst_block.resize(ci.index() + 1, Block::INVALID);
                    }
                    if users.len() <= cv.index() {
                        users.resize_with(cv.index() + 1, SmallVec::new);
                    }
                    inst_block[ci.index()] = t;
                    moved.push((ci, t));
                    clones.push((t, cv));
                }
                let mut rewritten: SmallVec<[Inst; 4]> = SmallVec::new();
                for u in orig_users {
                    if rewritten.contains(&u) {
                        continue;
                    }
                    rewritten.push(u);
                    let ub = inst_block[u.index()];
                    let &(_, cv) = clones.iter().find(|&&(t, _)| dt.dominates(t, ub)).unwrap();
                    if f.inst(u).is_terminator()
                        || f.inst(u).is_call()
                        || matches!(f.inst(u), InstData::Return { .. })
                    {
                        crate::thread::clone_lists(f, u);
                    }
                    resolve_args(f, u);
                    f.map_args(u, |v| if v == r { cv } else { v });
                    users[cv.index()].push(u);
                }
                inst_block[i.index()] = Block::INVALID;
            } else if let Some(iv) = iv_step_base
                && used_targets.len() == 2
            {
                // Case C1: `iv +/- const` is used in both arms of a 2-way `brif`,
                // while `iv` itself is live in one arm and dead in the other.
                // Cloning the step into both arms lets the arm where `iv` dies
                // update `iv` in place instead of holding both live and copying
                // on the back edge.
                let mut iv_in_0 = false;
                let mut iv_in_1 = false;
                let mut iv_in_merge = false;
                for &u in &users[iv.index()] {
                    if u == i {
                        continue;
                    }
                    let ub = inst_block[u.index()];
                    if ub.is_valid() && dt.is_reachable(ub) {
                        if dt.dominates(targets[0], ub) {
                            iv_in_0 = true;
                        } else if dt.dominates(targets[1], ub) {
                            iv_in_1 = true;
                        } else if ub != b && dt.dominates(b, ub) {
                            // `iv` is still used at or after a post-diamond
                            // merge dominated by `b`, so neither arm can update
                            // `iv` in place.
                            iv_in_merge = true;
                            break;
                        }
                    }
                }
                if !iv_in_merge && iv_in_0 != iv_in_1 {
                    let r = f.first_result(i);
                    let ty = f.value_type(r);
                    let InstData::Binary { args: [x, y], .. } = d else { unreachable!() };
                    let (rx, ry) = (f.resolve(x), f.resolve(y));
                    let orig_users = users[r.index()].clone();
                    let mut clones: SmallVec<[(Block, Value); 2]> = SmallVec::new();
                    users[rx.index()].retain(|u| *u != i);
                    if ry != rx {
                        users[ry.index()].retain(|u| *u != i);
                    }
                    for &t in &used_targets {
                        let (ci, cv) = make1(f, d, ty);
                        f.copy_loc(i, ci);
                        if inst_block.len() <= ci.index() {
                            inst_block.resize(ci.index() + 1, Block::INVALID);
                        }
                        if users.len() <= cv.index() {
                            users.resize_with(cv.index() + 1, SmallVec::new);
                        }
                        inst_block[ci.index()] = t;
                        moved.push((ci, t));
                        users[rx.index()].push(ci);
                        if ry != rx {
                            users[ry.index()].push(ci);
                        }
                        clones.push((t, cv));
                    }
                    let mut rewritten: SmallVec<[Inst; 4]> = SmallVec::new();
                    for u in orig_users {
                        if rewritten.contains(&u) {
                            continue;
                        }
                        rewritten.push(u);
                        let ub = inst_block[u.index()];
                        let &(_, cv) = clones.iter().find(|&&(t, _)| dt.dominates(t, ub)).unwrap();
                        if f.inst(u).is_terminator()
                            || f.inst(u).is_call()
                            || matches!(f.inst(u), InstData::Return { .. })
                        {
                            crate::thread::clone_lists(f, u);
                        }
                        resolve_args(f, u);
                        f.map_args(u, |v| if v == r { cv } else { v });
                        users[cv.index()].push(u);
                    }
                    inst_block[i.index()] = Block::INVALID;
                }
            }
        }
        if moved.is_empty() {
            continue;
        }
        changed = true;
        f.blocks[b.index()].insts.retain(|i| inst_block[i.index()] == b);
        for &t in &targets {
            // `moved` is in reverse block order.
            let new: SmallVec<[Inst; 8]> = moved.iter().rev().filter(|m| m.1 == t).map(|m| m.0).collect();
            if !new.is_empty() {
                // Capture the exception register before any sunk code.
                let at = usize::from(f.block_insts(t).first().is_some_and(|&i| matches!(f.inst(i), InstData::LandingPad)));
                f.blocks[t.index()].insts.splice(at..at, new);
            }
        }
    }
    changed
}

/// Sink a single-use readonly scalar bound to a nested probe's comparison,
/// where x86 can consume it as a memory operand instead of keeping a GPR
/// live throughout the outer loop. This deliberately runs after LICM.
pub(crate) fn sink_probe_bounds(f: &mut Function, cx: &PassCtx) -> bool {
    if !cx.decls.x86_64 || cx.level != crate::OptLevel::O3 || f.opt_size != OptSize::None {
        return false;
    }
    let Some(entry) = f.entry_block() else { return false };
    let ana = crate::util::analyses_loops(f);
    let li = ana.li();
    if !li.loops.iter().any(|l| l.parent.is_some()) {
        return false;
    }
    let is_bound = |f: &Function, b: Block, i: Inst| {
        matches!(*f.inst(i), InstData::Load { ty: Type::I32, flags, addr, .. }
            if flags.contains(MemFlags::READONLY) && flags.contains(MemFlags::NOTRAP)
                && !flags.contains(MemFlags::VOLATILE) && li.block_loop[b.index()].is_none()
                && f.block_params(entry).contains(&f.resolve(addr)))
    };
    if !f.layout_insts().any(|(b, i)| is_bound(f, b, i)) {
        return false;
    }
    let mut users = vec![SmallVec::<[(Block, Inst); 2]>::new(); f.values.len()];
    for (b, i) in f.layout_insts() {
        f.for_each_arg(i, |v| users[f.resolve(v).index()].push((b, i)));
    }
    let mut moves = Vec::new();
    for (b, i) in f.layout_insts() {
        if !is_bound(f, b, i) {
            continue;
        }
        let bound_users = &users[f.first_result(i).index()];
        let Some(&(t, u)) = bound_users.iter().find(|&&(_, u)| matches!(f.inst(u), InstData::Icmp { .. })) else { continue };
        let mut cold = None;
        if bound_users.len() != 1 {
            // Bounds diagnostics may widen the length for panic_bounds_check.
            // Reload only on the cold edge so the hot compare can still fold.
            let [(_, a), (_, b2)] = bound_users.as_slice() else { continue };
            let ext = if *a == u { *b2 } else { *a };
            if !matches!(f.inst(ext), InstData::Unary { op: UnaryOp::Uext, .. }) { continue; }
            let [(cb, cu)] = users[f.first_result(ext).index()].as_slice() else { continue };
            if !f.blocks[cb.index()].cold || !ana.dt().dominates(t, *cb)
                || *cb == t || !matches!(f.inst(*cu), InstData::Jump { .. } | InstData::Call { .. })
                || !f.block_insts(b).contains(&ext)
            {
                continue;
            }
            cold = Some((ext, *cb, *cu));
        }
        let Some(inner) = li.block_loop[t.index()] else { continue };
        let Some(outer) = li.loops[inner as usize].parent else { continue };
        let InstData::Icmp { args, .. } = *f.inst(u) else { continue };
        let other = if f.resolve(args[0]) == f.first_result(i) { args[1] } else { args[0] };
        let Some(other_def) = f.value_inst(f.resolve(other)) else { continue };
        if !f.block_insts(t).contains(&other_def) || !matches!(f.inst(other_def), InstData::Load { .. }) {
            continue;
        }
        let [(cb, branch)] = users[f.first_result(u).index()].as_slice() else { continue };
        if *cb != t || !matches!(f.inst(*branch), InstData::Brif { .. }) {
            continue;
        }
        if !li.loops[outer as usize].blocks.iter().any(|&lb| f.block_insts(lb).iter().any(|&inst| {
            matches!(f.inst(inst), InstData::Load { ty, .. } if ty.is_vector())
        })) {
            continue;
        }
        moves.push((b, i, t, u, cold));
    }
    for &(b, i, t, u, cold) in &moves {
        if let Some((ext, cb, cu)) = cold {
            let (reload, v) = make1(f, *f.inst(i), Type::I32);
            f.copy_loc(i, reload);
            f.map_args(ext, |_| v);
            f.blocks[b.index()].insts.retain(|&j| j != ext);
            let at = f.block_insts(cb).iter().position(|&j| j == cu).unwrap();
            f.blocks[cb.index()].insts.splice(at..at, [reload, ext]);
        }
        f.blocks[b.index()].insts.retain(|&j| j != i);
        let at = f.block_insts(t).iter().position(|&j| j == u).unwrap();
        f.blocks[t.index()].insts.insert(at, i);
    }
    !moves.is_empty()
}

/// The constants an immediate holds that a warm block makes and compares with,
/// and that a cold block also reads, in layout order.
fn constants_compared_and_read_cold(f: &Function) -> Vec<(Block, Inst, Value)> {
    let mut found = Vec::new();
    let mut cold_reads: Option<BitSet> = None;
    for &b in f.layout.iter().filter(|b| f.blocks[b.index()].cold) {
        for &i in f.block_insts(b) {
            f.for_each_arg(i, |v| {
                let v = f.resolve(v);
                if matches!(f.value_inst_data(v), Some(InstData::Iconst { .. })) {
                    cold_reads.get_or_insert_with(|| BitSet::new(f.values.len())).insert(v.index());
                }
            });
        }
    }
    let Some(cold_reads) = cold_reads else { return found };
    let mut compared = BitSet::new(f.values.len());
    let mut here: SmallVec<[(Inst, Value); 8]> = SmallVec::new();
    for &b in f.layout.iter().filter(|b| !f.blocks[b.index()].cold) {
        here.clear();
        for &i in f.block_insts(b) {
            match *f.inst(i) {
                InstData::Iconst { ty, imm }
                    if matches!(ty, Type::I8 | Type::I16 | Type::I32 | Type::I64)
                        && (ty != Type::I64 || imm == imm as i32 as i64)
                        && cold_reads.contains(f.first_result(i).index()) =>
                {
                    here.push((i, f.first_result(i)));
                }
                InstData::Icmp { args, .. } if !here.is_empty() => {
                    for a in args {
                        compared.insert(f.resolve(a).index());
                    }
                }
                _ => {}
            }
        }
        found.extend(here.iter().filter(|c| compared.contains(c.1.index())).map(|&(i, v)| (b, i, v)));
    }
    found
}

/// A tag constant can feed an immediate-only comparison on the hot path
/// and a cold panic diagnostic. Keeping that SSA value live for the panic
/// otherwise makes x86 materialize it in a GPR on every successful iteration.
/// Rematerialize it in the cold block instead, leaving the hot immediate
/// use undisturbed. Run after block placement has marked the cold region.
pub(crate) fn clone_cold_cmp_constants(f: &mut Function, cx: &PassCtx) -> bool {
    if cx.level != crate::OptLevel::O3 || !cx.decls.x86_64 || f.opt_size.level() != 0
    {
        return false;
    }
    let candidates = constants_compared_and_read_cold(f);
    if candidates.is_empty() { return false; }
    let mut nth = vec![usize::MAX; f.values.len()];
    for (k,c) in candidates.iter().enumerate() { nth[c.2.index()]=k; }
    let mut uses = vec![SmallVec::<[(Block,Inst);2]>::new(); candidates.len()];
    for (b,i) in f.layout_insts() {
        f.for_each_arg(i, |v| if let Some(u)=uses.get_mut(nth[f.resolve(v).index()]) {u.push((b,i))});
    }
    let mut plans = Vec::new();
    for ((b,i,v),uses) in candidates.into_iter().zip(&uses) {
        let mut has_cmp=false;
        let mut cold=SmallVec::<[Block;4]>::new();
        let mut ok=true;
        for &(ub,u) in uses {
            if f.blocks[ub.index()].cold {
                if !cold.contains(&ub) {
                    if cold.len()==4 {ok=false;break;}
                    cold.push(ub);
                }
            } else if ub==b && matches!(f.inst(u), InstData::Icmp { .. }) {
                has_cmp=true;
            } else {ok=false;break;}
        }
        if ok && has_cmp && !cold.is_empty() {plans.push((i,v,cold,uses));}
    }
    for (i,v,cold,uses) in &plans {
        for &b in cold {
            let (ci,cv)=make1(f,*f.inst(*i),f.value_type(*v));
            f.copy_loc(*i,ci);
            let mut changed=SmallVec::<[Inst;4]>::new();
            for &(ub,u) in *uses {
                if ub!=b || changed.contains(&u) {continue;}
                changed.push(u);
                if f.inst(u).is_terminator() || f.inst(u).is_call() {
                    crate::thread::clone_lists(f,u);
                }
                resolve_args(f,u);
                f.map_args(u, |old| if old==*v {cv} else {old});
            }
            let at=f.block_insts(b).iter().position(|i|changed.contains(i)).unwrap();
            let at = at.min(f.end_insert_pos(b));
            f.blocks[b.index()].insts.insert(at,ci);
        }
    }
    !plans.is_empty()
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Interpreter, Val};
    use forge_ir::{parse::parse_module, verify::verify_module};

    fn apply(src: &str) -> (Module, Module, bool) {
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O2, attrs: None };
        let changed = crate::run_pass("sink", m.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&m).unwrap();
        (orig, m, changed)
    }

    #[test]
    fn nested_probe_bound_sinks_to_compare_and_cold_diagnostic() {
        let ir = r#"
func @f(i64, i64, i64) -> i64 export {
block0(v0: i64, v1: i64, v2: i64):
  v3 = load.i32 readonly notrap scoped v0+8
  v4 = uext.i64 v3
  v5 = iconst.i16 1
  jump block1
block1:
  v6 = load.v128 notrap v1
  v7 = vbitmask.i8x16 v6
  v8 = trunc.i16 v7
  brif v8, block2(v8), block6
block2(v9: i16):
  v10 = load.i32 notrap v2
  v11 = icmp ult v10, v3
  brif v11, block3, block5
block3:
  v12 = isub v9, v5
  brif v12, block2(v12), block4
block4:
  jump block1
block5: cold
  jump block7(v4)
block7(v13: i64): cold
  return v13
block6:
  return v0
}
"#;
        for (flags, expected) in [("readonly notrap scoped", true), ("readonly scoped", false), ("notrap", false),
            ("readonly notrap volatile", false)] {
            let mut m = parse_module(&ir.replace("readonly notrap scoped", flags)).unwrap();
            verify_module(&m).unwrap();
            m.decls.x86_64 = true;
            let id = m.decls.func_by_name("f").unwrap();
            let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
            let f = m.bodies[id.index()].as_mut().unwrap();
            let changed = sink_probe_bounds(f, &cx);
            assert_eq!(changed, expected, "{flags}");
            if expected {
                let loads: Vec<_> = f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Load { offset: 8, .. })).collect();
                assert_eq!(loads.len(), 2);
                assert!(loads.iter().all(|&(b, _)| Some(b) != f.entry_block()));
                assert!(loads.iter().any(|&(b, _)| f.blocks[b.index()].cold));
            }
            verify_module(&m).unwrap();
        }
    }

    #[test]
    fn cold_diagnostic_constant_is_not_live_on_the_hot_compare() {
        let src=r#"
func @f(i64, i8) -> i64 export {
block0(x: i64, rare: i8):
  k = iconst.i64 278
  eq = icmp eq x, k
  brif eq, block1, block2
block1:
  brif rare, block3, block2
block2:
  return x
block3: cold
  jump block4(k)
block4(c: i64): cold
  return c
}
"#;
        for (from,to,expected) in [
            ("k = iconst.i64 278","k = iconst.i64 278",true),
            ("k = iconst.i64 278","k = iconst.i64 4294967296",false),
            ("block3: cold","block3:",false),
            ("return x","return k",false),
            ("icmp eq x, k","icmp eq k, x",true),
            ("jump block4(k)","s = bxor x, k\n  jump block4(s)",true),
            // Nothing cold reads it, or the compare is in another block.
            ("jump block4(k)","jump block4(x)",false),
            ("eq = icmp eq x, k\n  brif eq, block1, block2\nblock1:\n  brif rare,",
                "brif rare, block1, block2\nblock1:\n  eq = icmp eq x, k\n  brif eq,",false),
        ] {
            let before=parse_module(&src.replace(from,to)).unwrap();
            verify_module(&before).unwrap();
            let mut m=before.clone();
            m.decls.x86_64=true;
            let id=m.decls.func_by_name("f").unwrap();
            let cx=PassCtx{decls:&m.decls,level:crate::OptLevel::O3,attrs:None};
            let f=m.bodies[id.index()].as_mut().unwrap();
            assert_eq!(clone_cold_cmp_constants(f,&cx),expected,"{to}");
            verify_module(&m).unwrap();
            let f=m.body(id).unwrap();
            let n=f.layout_insts().filter(|&(_,i)|matches!(f.inst(i),InstData::Iconst{..})).count();
            assert_eq!(n,if expected {2}else{1});
            for x in [0,277,278,279,4294967296] {
                for rare in [0,1] {
                    let inputs=[Val::u64(x),Val::i8(rare)];
                    let mut a=Interpreter::new(&before);let mut b=Interpreter::new(&m);
                    assert_eq!(a.call(id,&inputs).unwrap(),b.call(id,&inputs).unwrap());
                }
            }
        }
    }

    #[test]
    fn cold_compare_constant_is_available_on_the_invoke_unwind_edge() {
        // Two calls share the pad so its argument survives simplification at -O3.
        let mut m = parse_module(r#"
unwind
decl @thrower(i64) -> i64 import
func @f(i64, i64) -> i64 export {
block0(x: i64, rare: i64):
  k = iconst.i64 278
  eq = icmp eq x, k
  brif eq, block3, block1
block1:
  brif rare, block6, block2
block2:
  return x
block3: cold
  t = call @thrower(rare)
  invoke block4, catch block5(k)
block4:
  return t
block5(c: i64): cold
  p = landingpad
  r = iadd p, c
  return r
block6: cold
  u = call @thrower(x)
  invoke block7, catch block5(rare)
block7:
  return u
}
"#).unwrap();
        m.decls.x86_64 = true;
        verify_module(&m).unwrap();
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        let f = m.bodies[id.index()].as_mut().unwrap();
        assert!(crate::run_pass("layout", f, &cx));

        // The unwind edge leaves at the call. Check that the argument was
        // cloned into the calling block and let the verifier check its order.
        assert!(f.layout_insts().any(|(b, i)| {
            let InstData::Invoke { unwind, .. } = *f.inst(i) else { return false };
            let [arg] = f.list(unwind.args) else { return false };
            f.value_inst(*arg).is_some_and(|def| f.block_insts(b).contains(&def))
        }), "{f}");
        verify_module(&m).unwrap();
    }

    #[test]
    fn sinks_a_readonly_load_and_its_user_to_the_cold_arm() {
        let (orig, m, changed) = apply(r#"
data @byte local rodata align 1 = "\0d"
func @f(i8, i64) -> i64 export {
block0(v0: i8, v1: i64):
  v2 = load.i8 readonly notrap v1
  v3 = uext.i64 v2
  brif v0, block1, block2
block1: cold
  return v3
block2:
  v4 = iconst.i64 0
  return v4
}
"#);
        assert!(changed);
        let id = m.decls.func_by_name("f").unwrap();
        let f = m.body(id).unwrap();
        assert_eq!(f.block_insts(f.entry_block().unwrap()).len(), 1);
        let cold = f.block_insts(f.layout[1]);
        assert!(matches!(f.inst(cold[0]), InstData::Load { .. }));
        assert!(matches!(f.inst(cold[1]), InstData::Unary { op: UnaryOp::Uext, .. }));
        let byte = orig.decls.data_by_name("byte").unwrap();
        for (selector, expected, saved) in [(0, 0, 2), (1, 13, 0)] {
            let mut before = Interpreter::new(&orig);
            let mut after = Interpreter::new(&m);
            let args = [Val::i8(selector), Val::u64(before.symbol_addr(Symbol::Data(byte)))];
            let result = before.call(id, &args).unwrap();
            assert_eq!(result, [Val::u64(expected)]);
            assert_eq!(after.call(id, &args).unwrap(), result);
            assert_eq!(before.steps - after.steps, saved);
        }
    }

    #[test]
    fn keeps_loads_that_can_trap_or_would_cross_memory_effects() {
        for (flags, effect) in [
            ("readonly", ""),
            ("notrap", ""),
            ("readonly notrap volatile", ""),
            ("readonly notrap", "call @opaque(v2)"),
            ("readonly notrap", "store v0, v2"),
            ("readonly notrap", "v4 = atomic_load.i64 acquire v2"),
            ("readonly notrap", "v4 = load.i64 notrap volatile v2"),
        ] {
            let src = format!(r#"
decl @opaque(i64) import
func @f(i8, i64, i64) -> i8 export {{
block0(v0: i8, v1: i64, v2: i64):
  v3 = load.i8 {flags} v1
  {effect}
  brif v0, block1, block2
block1: cold
  return v3
block2:
  return v0
}}
"#);
            assert!(!apply(&src).2, "{flags} across {effect}");
        }
    }

    #[test]
    fn keeps_a_load_outside_a_loop_and_across_an_invoke() {
        assert!(!apply(r#"
func @f(i64, i64) -> i8 export {
block0(v0: i64, v1: i64):
  v2 = load.i8 readonly notrap v1
  brif v0, block1(v0), block2
block1(v3: i64):
  v4 = iconst.i64 1
  v5 = isub v3, v4
  brif v5, block1(v5), block3
block2:
  v6 = iconst.i8 0
  return v6
block3:
  return v2
}
"#).2);
        let (_, m, changed) = apply(r#"
unwind
decl @opaque(i64) import
func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = load.i64 readonly notrap v1
  v3 = imul v0, v0
  call @opaque(v0)
  invoke block1, catch block2
block1:
  return v2
block2: cold
  v4 = landingpad
  v5 = iadd v3, v4
  return v5
}
"#);
        assert!(changed);
        let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
        assert!(matches!(f.inst(f.block_insts(f.layout[0])[0]), InstData::Load { .. }));
        let pad = f.block_insts(f.layout[2]);
        assert!(matches!(f.inst(pad[0]), InstData::LandingPad));
        assert!(matches!(f.inst(pad[1]), InstData::Binary { op: BinaryOp::Imul, .. }));
    }

    #[test]
    fn sinks_cold_switch_arm_iconsts_out_of_hot_loop_dominator() {
        use forge_interp::{check_refines, run_outcome};
        let (orig, m, changed) = apply(r#"
func @f(i32, i32) -> i32 export {
block0(c: i32, next: i32):
  k0 = iconst.i32 0
  jump block1(k0, c)
block1(acc: i32, cur: i32):
  c_slash = iconst.i32 47
  c_at = iconst.i32 64
  c_tick = iconst.i32 96
  c_tilde = iconst.i32 126
  c_dollar = iconst.i32 36
  switch cur, block3 [92: block2]
block2: cold
  q1 = icmp eq next, c_slash
  q2 = icmp eq next, c_at
  q3 = icmp eq next, c_tick
  q4 = icmp eq next, c_tilde
  q5 = icmp eq next, c_dollar
  o1 = bor q1, q2
  o2 = bor q3, q4
  o3 = bor o1, o2
  o4 = bor o3, q5
  ext = uext.i32 o4
  jump block4(ext)
block3:
  one = iconst.i32 1
  acc1 = iadd acc, one
  next_cur = isub cur, one
  brif next_cur, block1(acc1, next_cur), block4(acc1)
block4(res: i32):
  return res
}
"#);
        assert!(changed);
        let id = m.decls.func_by_name("f").unwrap();
        let f = m.body(id).unwrap();
        // Hot loop header block1 must no longer materialize any of the 5 cold punctuation constants.
        let b1 = f.layout[1];
        assert!(
            !f.block_insts(b1).iter().any(|&i| matches!(f.inst(i), InstData::Iconst { .. })),
            "expected all 5 cold iconsts sunk out of loop header:\n{}",
            forge_ir::print::function_to_string(f, Some(&m.decls))
        );
        let b2 = f.layout[2];
        let sunk_consts = f.block_insts(b2).iter().filter(|&&i| matches!(f.inst(i), InstData::Iconst { .. })).count();
        assert_eq!(sunk_consts, 5);
        for c in [1i32, 3, 92] {
            for next in [47i32, 64, 96, 126, 36, 65] {
                let args = [Val::i32(c), Val::i32(next)];
                check_refines(&run_outcome(&orig, id, &args, 500), &run_outcome(&m, id, &args, 500)).unwrap();
            }
        }
    }

    #[test]
    fn clones_iconst_into_strict_subset_of_switch_arms_but_not_into_all_arms_or_deeper_loop() {
        use forge_interp::{check_refines, run_outcome};
        // Strict subset (2 of 3 switch arms): constant sinks out of switch block.
        let (orig, m, changed) = apply(r#"
func @f(i32, i32) -> i32 export {
block0(tag: i32, x: i32):
  k = iconst.i32 42
  switch tag, block3 [1: block1, 2: block2]
block1:
  r1 = iadd x, k
  return r1
block2:
  r2 = isub x, k
  return r2
block3:
  return x
}
"#);
        assert!(changed);
        let id = m.decls.func_by_name("f").unwrap();
        let f = m.body(id).unwrap();
        assert_eq!(f.block_insts(f.layout[0]).len(), 1);
        for tag in [0i32, 1, 2, 99] {
            for x in [-10i32, 0, 50] {
                let args = [Val::i32(tag), Val::i32(x)];
                check_refines(&run_outcome(&orig, id, &args, 100), &run_outcome(&m, id, &args, 100)).unwrap();
            }
        }

        // Negative: used in ALL arms of a 2-way brif -> must NOT clone.
        assert!(!apply(r#"
func @f(i8, i32) -> i32 export {
block0(cond: i8, x: i32):
  k = iconst.i32 42
  brif cond, block1, block2
block1:
  r1 = iadd x, k
  return r1
block2:
  r2 = isub x, k
  return r2
}
"#).2);

        // Negative (loop-depth safety): constant in preheader used inside a loop
        // header (2 preds) must NEVER sink into the deeper loop.
        assert!(!apply(r#"
func @f(i32) -> i32 export {
block0(n: i32):
  step = iconst.i32 1
  brif n, block1(n), block2
block1(i: i32):
  j = isub i, step
  brif j, block1(j), block2
block2:
  return n
}
"#).2);
    }

    #[test]
    fn clones_iv_step_across_two_way_brif_when_base_dies_on_one_arm() {
        use forge_interp::{check_refines, run_outcome};
        let (orig, m, changed) = apply(r#"
func @f(i64, i64, i64) -> i64 export {
block0(n: i64, k: i64, acc0: i64):
  z = iconst.i64 0
  c0 = icmp ult z, n
  brif c0, block1(z, acc0), block4(acc0)
block1(i: i64, acc: i64):
  one = iconst.i64 1
  i1 = iadd i, one
  hit = icmp eq i, k
  brif hit, block2, block3
block2:
  s = iadd i, i1
  res = iadd acc, s
  jump block4(res)
block3:
  more = icmp ult i1, n
  brif more, block1(i1, acc), block4(acc)
block4(out: i64):
  return out
}
"#);
        assert!(changed);
        let id = m.decls.func_by_name("f").unwrap();
        let f = m.body(id).unwrap();
        let ir = forge_ir::print::function_to_string(f, Some(&m.decls));
        // `i1 = iadd i, one` is cloned out of block1 into block2 and block3 so
        // `i` dies at `i + 1` in block3 (in-place increment, no back-edge copy).
        assert!(
            !f.block_insts(f.layout[1]).iter().any(|&inst| matches!(f.inst(inst), InstData::Binary { op: BinaryOp::Iadd, .. })),
            "expected i+1 cloned out of block1:\n{ir}"
        );
        for (n, k) in [(0i64, 0), (1, 0), (5, 2), (5, 9)] {
            let args = [Val::i64(n), Val::i64(k), Val::i64(7)];
            check_refines(&run_outcome(&orig, id, &args, 500), &run_outcome(&m, id, &args, 500)).unwrap();
        }

        // Negative: when `i` is live in BOTH arms, do not clone `i + 1`.
        assert!(!apply(r#"
func @f(i64, i64) -> i64 export {
block0(i: i64, cond: i64):
  one = iconst.i64 1
  i1 = iadd i, one
  brif cond, block1, block2
block1:
  a = iadd i, i1
  return a
block2:
  b = isub i1, i
  return b
}
"#).2);
    }

    #[test]
    fn rematerializes_load_addr_add_into_loop_exit_arm() {
        use forge_interp::{check_refines, run_outcome};
        let (orig, m, changed) = apply(r#"
data @buf local rodata align 1 = "\00\00\07\00"
func @f(i64, i64) -> i64 export {
block0(base: i64, len: i64):
  z = iconst.i64 0
  c0 = icmp ult z, len
  brif c0, block1(z), block4(z)
block1(i: i64):
  addr = iadd base, i
  b = load.i8 notrap addr
  one = iconst.i64 1
  i1 = iadd i, one
  brif b, block2, block3
block2:
  res = isub addr, base
  jump block4(res)
block3:
  more = icmp ult i1, len
  brif more, block1(i1), block4(len)
block4(out: i64):
  return out
}
"#);
        assert!(changed);
        let id = m.decls.func_by_name("f").unwrap();
        let f = m.body(id).unwrap();
        let ir = forge_ir::print::function_to_string(f, Some(&m.decls));
        // `block2` gets its own `iadd` (via `i1 + (-1)` since `i` died in block1),
        // leaving `addr` in `block1` with only its `load` use.
        let b2 = f.layout[2];
        assert!(
            f.block_insts(b2).iter().any(|&inst| matches!(f.inst(inst), InstData::Binary { op: BinaryOp::Iadd, .. })),
            "expected rematerialized address add in exit block:\n{ir}"
        );
        let buf = orig.decls.data_by_name("buf").unwrap();
        let base = Interpreter::new(&orig).symbol_addr(Symbol::Data(buf));
        for len in [0u64, 1, 2, 3, 4] {
            let args = [Val::u64(base), Val::u64(len)];
            check_refines(&run_outcome(&orig, id, &args, 500), &run_outcome(&m, id, &args, 500)).unwrap();
        }
    }

    #[test]
    fn case_c2_does_not_pick_self_as_step() {
        use forge_interp::{check_refines, run_outcome};
        let src = r#"
data @buf local rodata align 1 = "\00\00\07\00\00\00\00\00\00\00\00\00\00\00\00\00"
func @f(i64, i64) -> i64 export {
block0(base: i64, len: i64):
  z = iconst.i64 0
  c0 = icmp ult z, len
  brif c0, block1(z), block4(z)
block1(i: i64):
  p = iadd base, i
  eight = iconst.i64 8
  q = iadd p, eight
  b = load.i8 notrap q
  one = iconst.i64 1
  i1 = iadd i, one
  brif b, block2, block3
block2:
  res = isub q, base
  jump block4(res)
block3:
  more = icmp ult i1, len
  brif more, block1(i1), block4(len)
block4(out: i64):
  return out
}
"#;
        let (orig, m, _) = apply(src);
        let id = m.decls.func_by_name("f").unwrap();
        let buf = orig.decls.data_by_name("buf").unwrap();
        let base = Interpreter::new(&orig).symbol_addr(Symbol::Data(buf));
        for len in [0u64, 1, 2, 3, 4] {
            let args = [Val::u64(base), Val::u64(len)];
            check_refines(&run_outcome(&orig, id, &args, 500), &run_outcome(&m, id, &args, 500)).unwrap();
        }

        // Also exercise the full O2/O3 pipeline with large 64-bit offsets that
        // do not fold into load displacements.
        let pipeline_srcs = [
            r#"
func @f(i64, i64) -> i64 export {
block0(base: i64, len: i64):
  z = iconst.i64 0
  c0 = icmp ult z, len
  brif c0, block1(z), block4(z)
block1(i: i64):
  p = iadd base, i
  off = iconst.i64 4294967296
  q = iadd p, off
  b = load.i8 notrap q
  one = iconst.i64 1
  i1 = iadd i, one
  brif b, block2, block3
block2:
  res = isub q, base
  jump block4(res)
block3:
  more = icmp ult i1, len
  brif more, block1(i1), block4(len)
block4(out: i64):
  return out
}
"#,
            r#"
func @f(i64, i64) -> i64 export {
block0(base: i64, end: i64):
  jump block1(base)
block1(p: i64):
  off = iconst.i64 4294967296
  q = iadd p, off
  b = load.i8 notrap q
  one = iconst.i64 1
  p1 = iadd p, one
  brif b, block2, block3
block2:
  res = isub q, base
  return res
block3:
  more = icmp ult p1, end
  brif more, block1(p1), block4
block4:
  z = iconst.i64 0
  return z
}
"#,
        ];
        for psrc in pipeline_srcs {
            for level in [crate::OptLevel::O2, crate::OptLevel::O3] {
                let mut pm = parse_module(psrc).unwrap();
                verify_module(&pm).unwrap();
                crate::optimize_module(&mut pm, level);
                verify_module(&pm).unwrap();
            }
        }
    }

    #[test]
    fn case_c2_aborts_on_unreachable_user() {
        let src = r#"
func @f(i64, i64) -> i64 export {
block0(base: i64, len: i64):
  z = iconst.i64 0
  jump block1(z)
block1(i: i64):
  addr = iadd base, i
  b = load.i8 notrap addr
  one = iconst.i64 1
  i1 = iadd i, one
  brif b, block2, block3
block2:
  r = isub addr, base
  return r
block5:
  q = iadd addr, addr
  return q
block3:
  more = icmp ult i1, len
  brif more, block1(i1), block4
block4:
  x = iadd addr, base
  return x
}
"#;
        let (_orig, m, _) = apply(src);
        let id = m.decls.func_by_name("f").unwrap();
        let f = m.body(id).unwrap();
        let ir = forge_ir::print::function_to_string(f, Some(&m.decls));
        // `addr` must not be rematerialized into `block2` when its user list
        // contains an unreachable block (`block5`) and a non-dominated use in `block4`.
        let b2 = f.layout[2];
        assert!(
            !f.block_insts(b2).iter().any(|&inst| matches!(f.inst(inst), InstData::Binary { op: BinaryOp::Iadd, .. })),
            "must not clone addr into block2 when user list hits an unreachable block:\n{ir}"
        );
        verify_module(&m).unwrap();
    }

    #[test]
    fn case_c1_skips_when_base_is_live_at_post_diamond_merge() {
        let src = r#"
func @f(i64) -> i64 export {
block0(p: i64):
  b = load.i8 notrap p
  one = iconst.i64 1
  p1 = iadd p, one
  lim = iconst.i8 128
  non_ascii = icmp uge b, lim
  brif non_ascii, block1, block2
block1:
  b2 = load.i8 notrap p1
  two = iconst.i64 2
  p2 = iadd p, two
  u2 = uext.i64 b2
  jump block3(p2, u2)
block2:
  u1 = uext.i64 b
  jump block3(p1, u1)
block3(next_p: i64, ch: i64):
  diff = isub next_p, p
  res = iadd diff, ch
  return res
}
"#;
        let (_orig, m, _) = apply(src);
        let id = m.decls.func_by_name("f").unwrap();
        let f = m.body(id).unwrap();
        let ir = forge_ir::print::function_to_string(f, Some(&m.decls));
        // `p` is still used at merge `block3` (`isub next_p, p`), so cloning
        // `p1 = iadd p, 1` into `block2` cannot update `p` in place.
        let b2 = f.layout[2];
        assert!(
            !f.block_insts(b2).iter().any(|&inst| matches!(f.inst(inst), InstData::Binary { op: BinaryOp::Iadd, .. })),
            "must not clone iv step into block2 when base is live at merge:\n{ir}"
        );
        verify_module(&m).unwrap();
    }
}
