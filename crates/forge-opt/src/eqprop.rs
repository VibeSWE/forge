//! Equality propagation: below a branch that proves `x == C`, uses of `x`
//! become the constant `C`. Below a branch that proves two non-constant
//! values equal, selected comparisons and switches can use either value.
//!
//! ```text
//! b:  c = icmp ne len, 8              b:  c = icmp ne len, 8
//!     brif c, no, yes                     brif c, no, yes
//! yes: r = call memcmp(p, q, len)    yes: k = iconst 8
//!                                         r = call memcmp(p, q, k)
//! ```
//! This is the shape of slice/str equality (`len` check, then a compare of
//! `size_of_val(self)` bytes): with a constant length, instcombine expands
//! the `memcmp`. Equality facts come from `brif` on `icmp eq/ne x, C`, from
//! `brif` on equality of two non-constant values, and from
//! `switch` cases; the proven edge's target must have that branch as its
//! only predecessor, and only blocks it dominates are rewritten.

use forge_ir::*;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::util::*;

/// Gives `i` private `ValueList`s (and a private `SwitchRef` for `Switch`)
/// before `resolve_args` / `map_args` rewrites operands in place, so pool
/// slices or switch tables shared with instructions outside the dominated
/// region are never mutated.
fn cow_lists(f: &mut Function, i: Inst) {
    let clone_bc = |f: &mut Function, bc: BlockCall| {
        let v: SmallVec<[Value; 8]> = SmallVec::from_slice(f.list(bc.args));
        f.block_call(bc.block, &v)
    };
    match *f.inst(i) {
        InstData::Call { callee, args } => {
            let v: SmallVec<[Value; 8]> = SmallVec::from_slice(f.list(args));
            let args = f.make_list(&v);
            f.insts[i.index()] = InstData::Call { callee, args };
        }
        InstData::CallIndirect { sig, callee, args } => {
            let v: SmallVec<[Value; 8]> = SmallVec::from_slice(f.list(args));
            let args = f.make_list(&v);
            f.insts[i.index()] = InstData::CallIndirect { sig, callee, args };
        }
        InstData::Return { args } => {
            let v: SmallVec<[Value; 8]> = SmallVec::from_slice(f.list(args));
            let args = f.make_list(&v);
            f.insts[i.index()] = InstData::Return { args };
        }
        InstData::Jump { dest } => {
            let dest = clone_bc(f, dest);
            f.insts[i.index()] = InstData::Jump { dest };
        }
        InstData::Brif { cond, then_dest, else_dest } => {
            let then_dest = clone_bc(f, then_dest);
            let else_dest = clone_bc(f, else_dest);
            f.insts[i.index()] = InstData::Brif { cond, then_dest, else_dest };
        }
        InstData::Invoke { normal, unwind, catch } => {
            let normal = clone_bc(f, normal);
            let unwind = clone_bc(f, unwind);
            f.insts[i.index()] = InstData::Invoke { normal, unwind, catch };
        }
        InstData::Switch { arg, table } => {
            let old = f.switches[table.index()].clone();
            let cases = old.cases.into_iter().map(|(k, bc)| (k, clone_bc(f, bc))).collect();
            let default = clone_bc(f, old.default);
            let new_table = f.create_switch(SwitchData { cases, default });
            f.insts[i.index()] = InstData::Switch { arg, table: new_table };
        }
        _ => {}
    }
}

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    let a = niche_eq_run(f) | niche_switch_run(f) | value_eq_run(f) | eq_run(f, cx);
    let b = neq_switch_run(f);
    let c = uge_bound_run(f);
    ult_run(f) | a | b | c
}

/// Unsigned lower-bound fact `(v, lb)` extracted from a `brif` on `icmp` against
/// a constant, proving `v >= lb` on `target` (`lb > 0`).
/// Verified in `wave22_eqprop_uge_and_sroa_inline.lean` §1 (T1, T11, T21).
fn extract_uge_edge_fact(f: &Function, pred: Block, target: Block) -> Option<(Value, u128)> {
    let term = f.terminator(pred)?;
    let InstData::Brif { cond, then_dest, else_dest } = *f.inst(term) else { return None };
    if then_dest.block == else_dest.block {
        return None;
    }
    let taken = if then_dest.block == target {
        true
    } else if else_dest.block == target {
        false
    } else {
        return None;
    };
    let &InstData::Icmp { cc, args: [x, y] } = f.value_inst_data(f.resolve(cond))? else {
        return None;
    };
    let (x, y) = (f.resolve(x), f.resolve(y));
    let (v, ty, c, norm_cc) = if let Some((ty, c)) = iconst_of(f, y) {
        (x, ty, c, if taken { cc } else { cc.inverse() })
    } else if let Some((ty, c)) = iconst_of(f, x) {
        let eff = if taken { cc } else { cc.inverse() };
        (y, ty, c, eff.swap())
    } else {
        return None;
    };
    if !ty.is_int() || ty.bits() > 64 {
        return None;
    }
    let m = mask(ty, u128::MAX);
    let c = c & m;
    let lb = match norm_cc {
        IntCC::Uge if c > 0 => c,
        IntCC::Ugt if c < m => c + 1,
        _ => return None,
    };
    Some((v, lb))
}

/// Wave 22.2: Acyclic unsigned lower-bound propagation (`uge_bound_run`).
///
/// Propagates proven unsigned lower bounds `v >= L` (`L > 0`) in RPO order:
/// * branch guards (`icmp uge/ult/ugt/ule v, C`),
/// * non-underflowing constant subtraction (`v - c` and `v + (-c)` with `c <= L`),
/// * zero-extension (`uext v`), and
/// * acyclic block-parameter joins (`min` across all incoming edges).
///
/// Folds dominated unsigned comparisons against constants (`uge`/`ult` when
/// `L >= C`; `ugt`/`ule`/`ne`/`eq` when `L > C`), eliminating cascading slice
/// bounds checks in decoders like `miniz_oxide::inflate::core::decompress`.
/// Verified in `wave22_eqprop_uge_and_sroa_inline.lean` §1 & §3 (T1–T12, T19–T24).
fn uge_bound_run(f: &mut Function) -> bool {
    const MAX_BOUNDS_PER_BLOCK: usize = 16;

    // Fast path: skip functions with no unsigned branch compare against a constant.
    let mut any_guard = false;
    for &b in &f.layout {
        let Some(term) = f.terminator(b) else { continue };
        let InstData::Brif { then_dest, else_dest, .. } = *f.inst(term) else { continue };
        if then_dest.block == else_dest.block {
            continue;
        }
        if extract_uge_edge_fact(f, b, then_dest.block).is_some()
            || extract_uge_edge_fact(f, b, else_dest.block).is_some()
        {
            any_guard = true;
            break;
        }
    }
    if !any_guard {
        return false;
    }

    let ana = crate::util::analyses_dom(f);
    let (cfg, dt) = (&ana.cfg, ana.dt());
    let nb = f.blocks.len();
    let mut bounds: Vec<SmallVec<[(Value, u128); 8]>> = vec![SmallVec::new(); nb];

    let lookup = |list: &[(Value, u128)], v: Value| -> Option<u128> {
        list.iter().find_map(|&(k, lb)| (k == v).then_some(lb))
    };
    let set_max = |list: &mut SmallVec<[(Value, u128); 8]>, v: Value, lb: u128| {
        if lb == 0 {
            return;
        }
        if let Some(entry) = list.iter_mut().find(|(k, _)| *k == v) {
            if lb > entry.1 {
                entry.1 = lb;
            }
        } else if list.len() < MAX_BOUNDS_PER_BLOCK {
            list.push((v, lb));
        }
    };

    let mut changed = false;
    let rpo: Vec<Block> = dt.rpo.clone();
    for b in rpo {
        let bi = b.index();
        let mut cur: SmallVec<[(Value, u128); 8]> = SmallVec::new();
        if let Some(idom) = dt.idom(b) {
            cur.extend_from_slice(&bounds[idom.index()]);
        }
        let preds = cfg.preds(b);
        if preds.len() == 1 {
            if let Some((v, lb)) = extract_uge_edge_fact(f, preds[0], b) {
                set_max(&mut cur, v, lb);
            }
        } else if preds.len() >= 2 && !f.block_params(b).is_empty() {
            // Acyclic join: every predecessor precedes `b` in RPO.
            let b_rpo = dt.rpo_index[bi];
            if preds.iter().all(|&p| dt.is_reachable(p) && dt.rpo_index[p.index()] < b_rpo) {
                let nparams = f.block_params(b).len();
                let mut joined: SmallVec<[Option<u128>; 8]> = smallvec::smallvec![None; nparams];
                let mut valid = true;
                for &p in preds {
                    let Some(term) = f.terminator(p) else {
                        valid = false;
                        break;
                    };
                    let mut edge_seen = false;
                    let ne = num_edges(f, term);
                    for ei in 0..ne {
                        let bc = edge(f, term, ei);
                        if bc.block != b {
                            continue;
                        }
                        edge_seen = true;
                        let args = f.list(bc.args);
                        if args.len() != nparams {
                            valid = false;
                            break;
                        }
                        // Edge-specific branch bound (if `p` branches directly to `b`).
                        let edge_fact = if ne == 2 { extract_uge_edge_fact(f, p, b) } else { None };
                        for pi in 0..nparams {
                            let param = f.block_params(b)[pi];
                            let pty = f.value_type(param);
                            if !pty.is_int() || pty.bits() > 64 {
                                joined[pi] = Some(0);
                                continue;
                            }
                            let arg = f.resolve(args[pi]);
                            let mut lb = lookup(&bounds[p.index()], arg).unwrap_or(0);
                            if let Some((ty, c)) = iconst_of(f, arg) {
                                lb = lb.max(c & mask(ty, u128::MAX));
                            }
                            if let Some((fv, flb)) = edge_fact
                                && fv == arg
                            {
                                lb = lb.max(flb);
                            }
                            joined[pi] = Some(match joined[pi] {
                                None => lb,
                                Some(prev) => prev.min(lb),
                            });
                        }
                    }
                    if !valid || !edge_seen {
                        valid = false;
                        break;
                    }
                }
                if valid {
                    for (pi, lb_opt) in joined.into_iter().enumerate() {
                        if let Some(lb) = lb_opt
                            && lb > 0
                        {
                            let param = f.block_params(b)[pi];
                            set_max(&mut cur, param, lb);
                        }
                    }
                }
            }
        }

        if cur.is_empty() {
            continue;
        }

        let mut idx = 0;
        while idx < f.blocks[bi].insts.len() {
            let ins = f.blocks[bi].insts[idx];
            idx += 1;
            match *f.inst(ins) {
                InstData::Binary { op: BinaryOp::Isub, args: [x, y] } => {
                    let rx = f.resolve(x);
                    if let Some(lb) = lookup(&cur, rx)
                        && let Some((ty, c)) = iconst_of(f, y)
                        && ty.is_int()
                        && ty.bits() <= 64
                    {
                        let c = c & mask(ty, u128::MAX);
                        if c <= lb && lb - c > 0 {
                            set_max(&mut cur, f.first_result(ins), lb - c);
                        }
                    }
                }
                InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } => {
                    // Two's-complement negative-constant add: `x + (-c) == x - c` (Lean T3).
                    // Never propagate positive `L + c` (can wrap unsigned, Lean T22).
                    let pair = if let Some((ty, c)) = iconst_of(f, y) {
                        Some((f.resolve(x), ty, c))
                    } else if let Some((ty, c)) = iconst_of(f, x) {
                        Some((f.resolve(y), ty, c))
                    } else {
                        None
                    };
                    if let Some((rv, ty, c)) = pair
                        && ty.is_int()
                        && ty.bits() <= 64
                        && let Some(lb) = lookup(&cur, rv)
                    {
                        let m = mask(ty, u128::MAX);
                        let neg_c = (0u128.wrapping_sub(c)) & m;
                        if neg_c > 0 && neg_c <= lb && lb - neg_c > 0 {
                            set_max(&mut cur, f.first_result(ins), lb - neg_c);
                        }
                    }
                }
                InstData::Unary { op: UnaryOp::Uext, arg, .. } => {
                    let ra = f.resolve(arg);
                    let r = f.first_result(ins);
                    let rty = f.value_type(r);
                    if rty.is_int()
                        && rty.bits() <= 64
                        && let Some(lb) = lookup(&cur, ra)
                    {
                        set_max(&mut cur, r, lb);
                    }
                }
                InstData::Icmp { cc, args: [x, y] } => {
                    let (x, y) = (f.resolve(x), f.resolve(y));
                    let pair = if let Some((ty, c)) = iconst_of(f, y) {
                        Some((x, ty, c, cc))
                    } else if let Some((ty, c)) = iconst_of(f, x) {
                        Some((y, ty, c, cc.swap()))
                    } else {
                        None
                    };
                    if let Some((rv, ty, c, norm_cc)) = pair
                        && ty.is_int()
                        && ty.bits() <= 64
                        && let Some(lb) = lookup(&cur, rv)
                    {
                        let c = c & mask(ty, u128::MAX);
                        let folded = match norm_cc {
                            IntCC::Uge if lb >= c => Some(true),
                            IntCC::Ult if lb >= c => Some(false),
                            IntCC::Ugt if lb > c => Some(true),
                            IntCC::Ule if lb > c => Some(false),
                            IntCC::Ne if lb > c => Some(true),
                            IntCC::Eq if lb > c => Some(false),
                            _ => None,
                        };
                        if let Some(want) = folded {
                            let r = f.first_result(ins);
                            if let Some((ci, cv)) = make_const(f, Type::I8, want as u128) {
                                f.blocks[bi].insts[idx - 1] = ci;
                                f.replace_uses(r, cv);
                                changed = true;
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        bounds[bi] = cur;
    }

    if changed {
        f.resolve_all_aliases();
    }
    changed
}

/// `x` as `(n - 1) - i` or `n - (i + 1)`: returns `(n, i)`.
fn rev_index(f: &Function, x: Value) -> Option<(Value, Value)> {
    let &InstData::Binary { op: BinaryOp::Isub, args: [a, b] } = f.value_inst_data(x)? else { return None };
    let (a, b) = (f.resolve(a), f.resolve(b));
    // (n - 1) - i
    let minus_one = |v: Value| -> Option<Value> {
        match *f.value_inst_data(v)? {
            InstData::Binary { op: BinaryOp::Iadd, args: [n, k] } if iconst_of(f, k).is_some_and(|(ty, c)| c == mask(ty, u128::MAX)) => Some(f.resolve(n)),
            InstData::Binary { op: BinaryOp::Isub, args: [n, k] } if iconst_of(f, k).is_some_and(|(_, c)| c == 1) => Some(f.resolve(n)),
            _ => None,
        }
    };
    if let Some(n) = minus_one(a) {
        return Some((n, b));
    }
    // n - (i + 1)
    if let Some(&InstData::Binary { op: BinaryOp::Iadd, args: [i, k] }) = f.value_inst_data(b)
        && iconst_of(f, k).is_some_and(|(_, c)| c == 1)
    {
        return Some((a, f.resolve(i)));
    }
    None
}

/// Order facts: below a branch that proves `i ult n` (single-predecessor
/// target, dominated blocks), a bounds check of the reversed index
/// `(n - 1) - i` against `n` is true (`slice::reverse`, `iter().rev()`
/// indexing): `i < n` means `n >= 1` and `n - 1 - i` in `[0, n - 1]`.
fn ult_run(f: &mut Function) -> bool {
    // Check branch terminators first (10x fewer than instructions): only a
    // `brif` on an unsigned comparison can produce an `i < n` fact.
    let mut facts: Vec<(Block, Value, Value)> = Vec::new();
    for &b in &f.layout {
        let Some(term) = f.terminator(b) else { continue };
        let InstData::Brif { cond, then_dest, else_dest } = *f.inst(term) else { continue };
        if then_dest.block == else_dest.block {
            continue;
        }
        let Some(&InstData::Icmp { cc, args: [x, y] }) = f.value_inst_data(cond) else { continue };
        let (x, y) = (f.resolve(x), f.resolve(y));
        let fact = match cc {
            IntCC::Ult => Some((then_dest.block, x, y)),
            IntCC::Ugt => Some((then_dest.block, y, x)),
            IntCC::Uge => Some((else_dest.block, x, y)),
            IntCC::Ule => Some((else_dest.block, y, x)),
            _ => None,
        };
        if let Some(fa) = fact {
            facts.push(fa);
        }
    }
    if facts.is_empty() {
        return false;
    }
    // Only a compare of `(n - 1) - i` or `n - (i + 1)` against `n` can fold.
    // Most functions have none; avoid allocating/walking the dominator tree.
    let has_rev_cmp = f.layout_insts().any(|(_, ins)| {
        let InstData::Icmp { cc, args: [x, y] } = *f.inst(ins) else { return false };
        let (x, y) = (f.resolve(x), f.resolve(y));
        let (lhs, rhs) = match cc {
            IntCC::Ult | IntCC::Uge => (x, y),
            IntCC::Ugt | IntCC::Ule => (y, x),
            _ => return false,
        };
        rev_index(f, lhs).is_some_and(|(n, _)| n == rhs)
    });
    if !has_rev_cmp {
        return false;
    }
    let ana = crate::util::analyses_dom(f);
    let (cfg, dt) = (&ana.cfg, ana.dt());
    // Blocks where each fact holds.
    let mut holds: Vec<SmallVec<[(Value, Value); 2]>> = vec![SmallVec::new(); f.blocks.len()];
    let mut budget: usize = 100_000;
    for (t, i, n) in facts {
        if cfg.preds(t).len() != 1 || dt.idom(t).is_none() {
            continue;
        }
        let mut stack = vec![t];
        while let Some(b) = stack.pop() {
            budget = budget.saturating_sub(1);
            if budget == 0 {
                break;
            }
            if holds[b.index()].len() < 8 {
                holds[b.index()].push((i, n));
            }
            stack.extend(dt.children[b.index()].iter().copied());
        }
    }
    let mut changed = false;
    for b in f.layout.clone() {
        if holds[b.index()].is_empty() {
            continue;
        }
        let mut idx = 0;
        while idx < f.blocks[b.index()].insts.len() {
            let ins = f.blocks[b.index()].insts[idx];
            idx += 1;
            let InstData::Icmp { cc, args: [x, y] } = *f.inst(ins) else { continue };
            let (x, y) = (f.resolve(x), f.resolve(y));
            // Normalize to `lhs ult rhs` being the in-bounds outcome.
            let (lhs, rhs, want) = match cc {
                IntCC::Ult => (x, y, true),
                IntCC::Ugt => (y, x, true),
                IntCC::Uge => (x, y, false),
                IntCC::Ule => (y, x, false),
                _ => continue,
            };
            let Some((n, i)) = rev_index(f, lhs) else { continue };
            if n != rhs || !holds[b.index()].iter().any(|&(fi, fn_)| fi == i && fn_ == n) {
                continue;
            }
            let r = f.first_result(ins);
            let Some((ci, cv)) = make_const(f, Type::I8, want as u128) else { continue };
            // Replace the compare in place by the constant.
            f.blocks[b.index()].insts[idx - 1] = ci;
            f.replace_uses(r, cv);
            changed = true;
        }
    }
    if changed {
        // The uses of the folded compares (the `brif`s below them).
        f.resolve_all_aliases();
    }
    changed
}

#[derive(Default)]
struct EqScratch {
    uses: Vec<u32>,
    stack: Vec<Block>,
    memo: rustc_hash::FxHashMap<Value, Option<u128>>,
    replacements: rustc_hash::FxHashMap<Value, Value>,
}

thread_local! {
    static EQ_SCRATCH: std::cell::RefCell<EqScratch> = std::cell::RefCell::new(EqScratch::default());
}

fn recycle_scratch(sc: EqScratch) {
    if sc.uses.capacity() <= 1 << 16 && sc.stack.capacity() <= 1 << 16 {
        let _ = EQ_SCRATCH.try_with(|s| *s.borrow_mut() = sc);
    }
}

fn eq_run(f: &mut Function, _cx: &PassCtx) -> bool {
    // (target block, value, optional brif cond, type, constant bits)
    let mut facts: Vec<(Block, Value, Option<Value>, Type, u128)> = Vec::new();
    for &b in &f.layout {
        let Some(term) = f.terminator(b) else { continue };
        match *f.inst(term) {
            InstData::Brif { cond, then_dest, else_dest } => {
                let Some(InstData::Icmp { cc: cc @ (IntCC::Eq | IntCC::Ne), args: [x, y] }) = f.value_inst_data(cond).copied() else {
                    continue;
                };
                let (x, k) = match (iconst_of(f, x), iconst_of(f, y)) {
                    (None, Some((_, k))) => (x, k),
                    (Some((_, k)), None) => (y, k),
                    _ => continue,
                };
                let dest = if cc == IntCC::Eq { then_dest } else { else_dest };
                if then_dest.block != else_dest.block {
                    facts.push((dest.block, x, Some(f.resolve(cond)), f.value_type(x), k));
                }
            }
            InstData::Switch { arg, table } => {
                if iconst_of(f, arg).is_some() {
                    continue;
                }
                let sw = &f.switches[table.index()];
                let ty = f.value_type(arg);
                for (i, &(k, bc)) in sw.cases.iter().enumerate() {
                    let unique = bc.block != sw.default.block
                        && sw.cases.iter().enumerate().all(|(j, &(_, o))| j == i || o.block != bc.block);
                    if unique {
                        facts.push((bc.block, arg, None, ty, mask(ty, k as u128)));
                    }
                }
            }
            _ => {}
        }
    }
    if facts.is_empty() {
        return false;
    }
    let mut sc = EQ_SCRATCH.try_with(|s| std::mem::take(&mut *s.borrow_mut())).unwrap_or_default();
    use_counts_into(f, &mut sc.uses);
    facts.retain(|&(_, x, cond, ..)| {
        let xr = f.resolve(x);
        sc.uses[xr.index()] > 1 || cond.is_some_and(|c| sc.uses[c.index()] > 1)
    });
    if facts.is_empty() {
        recycle_scratch(sc);
        return false;
    }
    let ana = crate::util::analyses_dom(f);
    let (cfg, dt) = (&ana.cfg, ana.dt());
    let mut changed = false;
    let mut budget: usize = 200_000;
    for (target, x, _cond, ty, k) in facts {
        if cfg.preds(target).len() != 1 || dt.idom(target).is_none() {
            continue;
        }
        let x = f.resolve(x);
        if const_data(ty, k).is_none() {
            continue;
        }
        sc.memo.clear();
        sc.memo.insert(x, Some(k));
        let mut base_const: Option<(Inst, Value)> = None;
        let mut constants: SmallVec<[Inst; 4]> = SmallVec::new();
        sc.replacements.clear();
        let mut eval_budget = 4096;
        let mut used = false;
        sc.stack.clear();
        sc.stack.push(target);
        while let Some(b) = sc.stack.pop() {
            for idx in 0..f.blocks[b.index()].insts.len() {
                let i = f.blocks[b.index()].insts[idx];
                budget = budget.saturating_sub(1);
                if matches!(
                    f.inst(i),
                    InstData::Iconst { .. }
                        | InstData::Fconst { .. }
                        | InstData::Vconst { .. }
                        | InstData::StackAddr { .. }
                        | InstData::SymbolAddr { .. }
                        | InstData::TlsAddr { .. }
                        | InstData::Trap { .. }
                        | InstData::LandingPad
                        | InstData::Fence { .. }
                        | InstData::VariadicStart
                ) {
                    continue;
                }
                let mut args: SmallVec<[Value; 4]> = SmallVec::new();
                f.for_each_arg(i, |v| args.push(f.resolve(v)));
                let mut any_match = false;
                for v in args {
                    if v == x {
                        if base_const.is_none() {
                            let (ci, cv) = make_const(f, ty, k).unwrap();
                            constants.push(ci);
                            sc.replacements.insert(x, cv);
                            base_const = Some((ci, cv));
                        }
                        any_match = true;
                        continue;
                    }
                    if !sc.replacements.is_empty() && sc.replacements.contains_key(&v) {
                        any_match = true;
                        continue;
                    }
                    if !f.value_type(v).is_int()
                        || !matches!(
                            f.value_inst_data(v),
                            Some(InstData::Unary { .. } | InstData::Binary { .. } | InstData::Icmp { .. } | InstData::Select { .. })
                        )
                    {
                        continue;
                    }
                    if let Some(bits) = constant_under(f, v, &mut sc.memo, 16, &mut eval_budget)
                        && let Some((inst, value)) = make_const(f, f.value_type(v), bits)
                    {
                        constants.push(inst);
                        sc.replacements.insert(v, value);
                        any_match = true;
                    }
                }
                if any_match {
                    cow_lists(f, i);
                    resolve_args(f, i);
                    f.map_args(i, |v| match sc.replacements.get(&v) {
                        Some(&value) => {
                            used = true;
                            value
                        }
                        None => v,
                    });
                }
            }
            sc.stack.extend(dt.children[b.index()].iter().copied());
        }
        if used {
            f.blocks[target.index()].insts.splice(0..0, constants);
            changed = true;
        }
        if budget == 0 {
            break;
        }
    }
    if sc.memo.capacity() > 1024 {
        sc.memo = Default::default();
    }
    if sc.replacements.capacity() > 1024 {
        sc.replacements = Default::default();
    }
    recycle_scratch(sc);
    changed
}

fn value_eq_run(f: &mut Function) -> bool {
    let mut facts = Vec::new();
    for &b in &f.layout {
        let Some(term) = f.terminator(b) else { continue };
        let InstData::Brif { cond, then_dest, else_dest } = *f.inst(term) else { continue };
        if then_dest.block == else_dest.block { continue; }
        let Some(&InstData::Icmp { cc: cc @ (IntCC::Eq | IntCC::Ne), args: [x, y] }) = f.value_inst_data(cond) else { continue };
        let (x, y) = (f.resolve(x), f.resolve(y));
        if x == y || iconst_of(f, x).is_some() || iconst_of(f, y).is_some() { continue; }
        let target = if cc == IntCC::Eq { then_dest.block } else { else_dest.block };
        let (mut x, mut y) = (x, y);
        loop {
            let (from, to) = if x.index() > y.index() { (x, y) } else { (y, x) };
            if from != to { facts.push((target, from, to)); }
            // Equal injective extensions also prove the narrow operands
            // equal. Match lowering commonly compares extended enum tags
            // but switches on their original byte values.
            match (f.value_inst_data(x), f.value_inst_data(y)) {
                (Some(&InstData::Unary { op: op1 @ (UnaryOp::Uext | UnaryOp::Sext), arg: a, .. }),
                 Some(&InstData::Unary { op: op2, arg: b, .. }))
                    if op1 == op2 && f.value_type(a) == f.value_type(b) => {
                        x = f.resolve(a);
                        y = f.resolve(b);
                    }
                _ => break,
            }
        }
    }
    if facts.is_empty() { return false; }
    let mut sc = EQ_SCRATCH.try_with(|s| std::mem::take(&mut *s.borrow_mut())).unwrap_or_default();
    use_counts_into(f, &mut sc.uses);
    facts.retain(|&(_, from, _)| sc.uses[from.index()] > 1);
    if facts.is_empty() {
        recycle_scratch(sc);
        return false;
    }
    let ana = analyses_dom(f);
    let (cfg, dt) = (&ana.cfg, ana.dt());
    let mut changed = false;
    let mut budget = 200_000usize;
    'facts: for (target, from, to) in facts {
        if cfg.preds(target).len() != 1 || dt.idom(target).is_none() { continue; }
        sc.stack.clear();
        sc.stack.push(target);
        while let Some(b) = sc.stack.pop() {
            for idx in 0..f.blocks[b.index()].insts.len() {
                if budget == 0 { break 'facts; }
                budget -= 1;
                let i = f.blocks[b.index()].insts[idx];
                let has_from = match *f.inst(i) {
                    InstData::Binary { op: BinaryOp::Bxor | BinaryOp::Isub, args: [a, b] } => {
                        let (ra, rb) = (f.resolve(a), f.resolve(b));
                        (ra == from && rb == to) || (ra == to && rb == from)
                    }
                    InstData::Icmp { args: [a, b], .. } => f.resolve(a) == from || f.resolve(b) == from,
                    InstData::Switch { arg, .. } => f.resolve(arg) == from,
                    _ => false,
                };
                if has_from {
                    cow_lists(f, i);
                    resolve_args(f, i);
                    f.map_args(i, |v| if v == from { changed = true; to } else { v });
                }
            }
            sc.stack.extend(dt.children[b.index()].iter().copied());
        }
    }
    recycle_scratch(sc);
    changed
}

fn constant_under(f: &Function, v: Value, memo: &mut rustc_hash::FxHashMap<Value, Option<u128>>, depth: u32, budget: &mut usize) -> Option<u128> {
    let v = f.resolve(v);
    if let Some(&value) = memo.get(&v) { return value; }
    if let Some((_, k)) = iconst_of(f, v) { return Some(k); }
    if depth == 0 || *budget == 0 || !f.value_type(v).is_int() { return None; }
    *budget -= 1;
    let value = (|| {
        let data = *f.value_inst_data(v)?;
        if !data.is_pure() { return None; }
        let mut get = |a| constant_under(f, a, memo, depth - 1, budget);
        match data {
            InstData::Unary { op, ty, arg } => crate::fold::unary(op, f.value_type(arg), ty, get(arg)?),
            InstData::Binary { op, args: [a, b] } => crate::fold::binary(op, f.value_type(v), get(a)?, get(b)?),
            InstData::Icmp { cc, args: [a, b] } => Some(crate::fold::icmp(cc, f.value_type(a), get(a)?, get(b)?) as u128),
            InstData::Select { cond, args: [a, b] } => { let c = get(cond)?; get(if c != 0 { a } else { b }) },
            _ => None,
        }
    })();
    memo.insert(v, value);
    value
}

/// A niche decoder maps one interval injectively and everything else to
/// one tag. If equality of that tag is followed by equality of the raw
/// values on the collapsed arm, comparing the raw values first is enough.
#[derive(Clone, Copy)]
struct NicheTag {
    raw: Value,
    relative: Value,
    guard: Value,
    offset: u128,
    max: u128,
    delta: u128,
    fallback: u128,
}

fn niche_tag(f: &Function, value: Value, distinct: bool) -> Option<NicheTag> {
    let InstData::Select { cond, args: [tagged, other] } = *f.value_inst_data(f.resolve(value))? else { return None };
    let fallback = iconst_of(f, other)?.1;
    let (relative, limit) = match *f.value_inst_data(cond)? {
        InstData::Icmp { cc: IntCC::Ule, args: [v, k] } | InstData::Icmp { cc: IntCC::Uge, args: [k, v] } => (v, k),
        _ => return None,
    };
    let add_const = |a, b| iconst_of(f, b).map(|(_, k)| (a, k)).or_else(|| iconst_of(f, a).map(|(_, k)| (b, k)));
    let max = iconst_of(f, limit)?.1;
    let (tagged, delta) = match *f.value_inst_data(tagged)? {
        InstData::Binary { op: BinaryOp::Iadd, args: [a, b] } => add_const(a, b)?,
        _ => (tagged, 0),
    };
    let tagged = match f.value_inst_data(tagged) {
        Some(&InstData::Unary { op: UnaryOp::Uext, arg, .. }) => arg,
        _ => tagged,
    };
    if f.resolve(tagged) != f.resolve(relative) { return None; }
    let top = max.checked_add(delta)?;
    if top > f.value_type(value).mask() as u128 || (distinct && (delta..=top).contains(&fallback)) { return None; }
    let (raw, offset) = match f.value_inst_data(relative) {
        Some(&InstData::Binary { op: BinaryOp::Iadd, args: [a, b] }) => add_const(a, b)?,
        _ => (relative, 0),
    };
    Some(NicheTag { raw: f.resolve(raw), relative: f.resolve(relative), guard: f.resolve(cond), offset, max, delta, fallback })
}

fn niche_eq_run(f: &mut Function) -> bool {
    fn eval(f: &Function, v: Value, known: &[(Value, u128)], raw: [Value; 2], depth: u32) -> Option<u128> {
        if depth == 0 { return None; }
        let v = f.resolve(v);
        if let Some(&(_, k)) = known.iter().find(|&&(x, _)| x == v) { return Some(k); }
        if let Some((_, k)) = iconst_of(f, v) { return Some(k); }
        let get = |x| eval(f, x, known, raw, depth - 1);
        match *f.value_inst_data(v)? {
            InstData::Unary { op, ty, arg } => crate::fold::unary(op, f.value_type(arg), ty, get(arg)?),
            InstData::Binary { op, args: [a, b] } => crate::fold::binary(op, f.value_type(v), get(a)?, get(b)?),
            InstData::Icmp { cc, args: [a, b] } => {
                let strip = |mut x| {
                    while let Some(&InstData::Unary { op: UnaryOp::Uext | UnaryOp::Sext, arg, .. }) = f.value_inst_data(f.resolve(x)) { x = arg; }
                    f.resolve(x)
                };
                if matches!(cc, IntCC::Eq | IntCC::Ne) && ((strip(a) == raw[0] && strip(b) == raw[1]) || (strip(a) == raw[1] && strip(b) == raw[0])) {
                    // The two casts must have the same extension semantics.
                    if f.value_type(a) == f.value_type(raw[0]) && f.value_type(b) == f.value_type(raw[1]) {
                        return Some(u128::from(cc == IntCC::Ne));
                    }
                    if let (Some(&InstData::Unary { op: ao, .. }), Some(&InstData::Unary { op: bo, .. })) = (f.value_inst_data(a), f.value_inst_data(b))
                        && ao == bo
                    {
                        return Some(u128::from(cc == IntCC::Ne));
                    }
                }
                Some(crate::fold::icmp(cc, f.value_type(a), get(a)?, get(b)?) as u128)
            }
            InstData::Select { cond, args: [a, b] } => get(if get(cond)? != 0 { a } else { b }),
            _ => None,
        }
    }
    let mut changed = false;
    for bi in 0..f.layout.len() {
        let block = f.layout[bi];
        let Some(term) = f.terminator(block) else { continue };
        let InstData::Brif { cond, then_dest, else_dest } = *f.inst(term) else { continue };
        let Some(&InstData::Icmp { cc: cc @ (IntCC::Eq | IntCC::Ne), args: [a, b] }) = f.value_inst_data(cond) else { continue };
        let (Some(x), Some(y)) = (niche_tag(f, a, true), niche_tag(f, b, true)) else { continue };
        if x.raw == y.raw || f.value_type(x.raw) != f.value_type(y.raw) || f.value_type(a) != f.value_type(b)
            || (x.offset, x.max, x.delta, x.fallback) != (y.offset, y.max, y.delta, y.fallback)
            || f.value_type(x.relative) != f.value_type(y.relative) { continue; }
        let (equal, unequal) = if cc == IntCC::Eq { (then_dest, else_dest) } else { (else_dest, then_dest) };
        if !equal.args.is_empty() || !unequal.args.is_empty() { continue; }
        let known = [(f.resolve(a), x.fallback), (f.resolve(b), y.fallback), (x.guard, 0), (y.guard, 0)];
        let mut at = equal;
        let mut proven = false;
        for _ in 0..8 {
            if at.block == unequal.block && at.args.is_empty() { proven = true; break; }
            if !at.args.is_empty() { break; }
            let Some((&last, body)) = f.block_insts(at.block).split_last() else { break };
            if !body.iter().all(|&i| f.inst(i).is_pure()) { break; }
            at = match *f.inst(last) {
                InstData::Jump { dest } => dest,
                InstData::Brif { cond, then_dest, else_dest } => {
                    let Some(k) = eval(f, cond, &known, [x.raw, y.raw], 12) else { break };
                    if k != 0 { then_dest } else { else_dest }
                }
                InstData::Switch { arg, table } => {
                    let Some(k) = eval(f, arg, &known, [x.raw, y.raw], 12) else { break };
                    let data = &f.switches[table.index()];
                    data.cases.iter().find(|c| c.0 as u128 == k).map_or(data.default, |c| c.1)
                }
                _ => break,
            };
        }
        if proven {
            let (cmp, value) = make1(f, InstData::Icmp { cc, args: [x.raw, y.raw] }, Type::I8);
            let insts = &mut f.blocks[block.index()].insts;
            insts.insert(insts.len() - 1, cmp);
            f.insts[term.index()] = InstData::Brif { cond: value, then_dest, else_dest };
            crate::util::pipe_fast_mark_cfg_dirty();
            changed = true;
        }
    }
    changed
}

fn niche_switch_run(f: &mut Function) -> bool {
    let mut changed = false;
    for bi in 0..f.layout.len() {
        let block = f.layout[bi];
        let Some(term) = f.terminator(block) else { continue };
        let InstData::Switch { arg, table } = *f.inst(term) else { continue };
        let Some(tag) = niche_tag(f, arg, false) else { continue };
        if tag.max > 32 || f.value_type(tag.raw).bits() > 64 { continue; }
        let old = &f.switches[table.index()];
        let dest = |value: u128| old.cases.iter().find(|c| c.0 as u128 == value).map_or(old.default, |c| c.1);
        let default = dest(tag.fallback);
        let mask = f.value_type(tag.raw).mask() as u128;
        let mut cases = Vec::new();
        for relative in 0..=tag.max {
            let target = dest(relative + tag.delta);
            if target != default {
                cases.push(((relative.wrapping_sub(tag.offset) & mask) as u64, target));
            }
        }
        cases.sort_unstable_by_key(|c| c.0);
        let table = f.create_switch(SwitchData { cases, default });
        f.insts[term.index()] = InstData::Switch { arg: tag.raw, table };
        crate::util::pipe_fast_mark_cfg_dirty();
        changed = true;
    }
    changed
}

/// Negative facts from a `switch` default edge with non-empty cases that
/// all target blocks other than the default (`x != c_i` for every case
/// `c_i`) or a `brif` on `icmp eq/ne x, C` prune impossible cases from any
/// dominated `switch` on `x` (e.g. `serde_json::JsonUnexpected::fmt` handling
/// `Unexpected::Float` before delegating to `Unexpected::fmt`).
fn neq_switch_run(f: &mut Function) -> bool {
    if !f.layout.iter().any(|&b| f.terminator(b).is_some_and(|t| matches!(f.inst(t), InstData::Switch { .. }))) {
        return false;
    }
    let mut facts: Vec<(Block, Value, SmallVec<[u64; 8]>)> = Vec::new();
    for &b in &f.layout {
        let Some(term) = f.terminator(b) else { continue };
        match *f.inst(term) {
            InstData::Switch { arg, table } => {
                let x = f.resolve(arg);
                if iconst_of(f, x).is_some() {
                    continue;
                }
                let sw = &f.switches[table.index()];
                let def_blk = sw.default.block;
                if sw.cases.is_empty() || sw.cases.iter().any(|&(_, bc)| bc.block == def_blk) {
                    continue;
                }
                let ty = f.value_type(x);
                // A case key wider than the selector type can never match:
                // masking it would claim the selector cannot be its low bits.
                let vals: SmallVec<[u64; 8]> = sw.cases.iter().map(|&(k, _)| k).filter(|&k| k <= ty.mask()).collect();
                if !vals.is_empty() {
                    facts.push((def_blk, x, vals));
                }
            }
            InstData::Brif { cond, then_dest, else_dest } => {
                if then_dest.block == else_dest.block {
                    continue;
                }
                let Some(&InstData::Icmp { cc: cc @ (IntCC::Eq | IntCC::Ne), args: [a, b_arg] }) = f.value_inst_data(f.resolve(cond)) else {
                    continue;
                };
                let (x, k) = match (iconst_of(f, a), iconst_of(f, b_arg)) {
                    (None, Some((ty, k))) => (f.resolve(a), mask(ty, k) as u64),
                    (Some((ty, k)), None) => (f.resolve(b_arg), mask(ty, k) as u64),
                    _ => continue,
                };
                let ne_dest = if cc == IntCC::Eq { else_dest.block } else { then_dest.block };
                facts.push((ne_dest, x, smallvec::smallvec![k]));
            }
            _ => {}
        }
    }
    if facts.is_empty() {
        return false;
    }
    let mut sc = EQ_SCRATCH.try_with(|s| std::mem::take(&mut *s.borrow_mut())).unwrap_or_default();
    use_counts_into(f, &mut sc.uses);
    facts.retain(|&(_, x, _)| sc.uses[x.index()] > 1);
    if facts.is_empty() {
        recycle_scratch(sc);
        return false;
    }
    let ana = analyses_dom(f);
    let (cfg, dt) = (&ana.cfg, ana.dt());
    let mut changed = false;
    let mut budget = 100_000usize;
    for (target, x, excluded) in facts {
        if cfg.preds(target).len() != 1 || dt.idom(target).is_none() {
            continue;
        }
        let ty = f.value_type(x);
        sc.stack.clear();
        sc.stack.push(target);
        while let Some(b) = sc.stack.pop() {
            if budget == 0 {
                break;
            }
            budget -= 1;
            if let Some(term) = f.terminator(b)
                && let InstData::Switch { arg, table } = *f.inst(term)
                && f.resolve(arg) == x
            {
                let sw = &f.switches[table.index()];
                if sw.cases.iter().any(|&(k, _)| excluded.contains(&(mask(ty, k as u128) as u64))) {
                    let cases: Vec<_> = sw
                        .cases
                        .iter()
                        .copied()
                        .filter(|&(k, _)| !excluded.contains(&(mask(ty, k as u128) as u64)))
                        .collect();
                    let default = sw.default;
                    if cases.is_empty() {
                        f.insts[term.index()] = InstData::Jump { dest: default };
                    } else {
                        let new_table = f.create_switch(SwitchData { cases, default });
                        f.insts[term.index()] = InstData::Switch { arg, table: new_table };
                    }
                    crate::util::pipe_fast_mark_cfg_dirty();
                    changed = true;
                }
            }
            sc.stack.extend(dt.children[b.index()].iter().copied());
        }
        if budget == 0 {
            break;
        }
    }
    recycle_scratch(sc);
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::OptLevel;
    use forge_ir::{parse::parse_module, verify::verify_module};

    #[test]
    fn cse_and_eqprop_prune_impossible_switch_cases_through_wide_load_trunc() {
        let mut m = parse_module(r#"
func @f(i64) -> i32 export {
block0(p: i64):
  tag = load.i8 p
  switch tag, block1 [3: block2, 7: block3]
block1:
  word = load.i64 p
  tag2 = trunc.i8 word
  switch tag2, block4 [0: block5, 3: block6, 7: block7]
block2:
  r2 = iconst.i32 20
  return r2
block3:
  r3 = iconst.i32 30
  return r3
block4:
  r4 = iconst.i32 40
  return r4
block5:
  r5 = iconst.i32 50
  return r5
block6:
  r6 = iconst.i32 60
  return r6
block7:
  r7 = iconst.i32 70
  return r7
}
"#).unwrap();
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &m.decls, level: OptLevel::O2, attrs: None };
        let f = m.bodies[id.index()].as_mut().unwrap();
        assert!(crate::cse::run(f, &cx));
        assert!(run(f, &cx));
        assert!(crate::cfg_simplify::run(f, &cx));
        let text = forge_ir::print::function_to_string(f, None);
        verify_module(&m).unwrap();
        assert!(!text.contains("iconst.i32 60"), "dead case 3 arm survived:\n{text}");
        assert!(!text.contains("iconst.i32 70"), "dead case 7 arm survived:\n{text}");
        assert!(text.contains("iconst.i32 50"), "live case 0 arm missing:\n{text}");
    }

    #[test]
    fn switch_default_fact_skips_case_keys_wider_than_the_selector() {
        // A case key of 257 can never match an i8 selector, so the default
        // edge of the first switch proves nothing about `x`: the dominated
        // switch keeps its case 1.
        let mut m = parse_module(r#"
func @f(i8) -> i32 export {
block0(x: i8):
  switch x, block1 [257: block2]
block1:
  switch x, block3 [1: block4, 2: block5]
block2:
  v0 = iconst.i32 20
  return v0
block3:
  v1 = iconst.i32 30
  return v1
block4:
  v2 = iconst.i32 40
  return v2
block5:
  v3 = iconst.i32 50
  return v3
}
"#).unwrap();
        let orig = m.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &m.decls, level: OptLevel::O2, attrs: None };
        run(m.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&m).unwrap();
        let text = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
        assert!(text.contains("[1: block4"), "case 1 was pruned:\n{text}");
        for x in 0..=255u8 {
            let a = forge_interp::run_outcome(&orig, id, &[forge_interp::Val::i8(x as i8)], 1000);
            let b = forge_interp::run_outcome(&m, id, &[forge_interp::Val::i8(x as i8)], 1000);
            forge_interp::check_refines(&a, &b).unwrap_or_else(|e| panic!("x={x}: {e}\n{text}"));
        }
    }

    #[test]
    fn wave22_uge_bound_propagates_across_diamond_joins_and_neg_adds() {
        // Mirrors `miniz_oxide::inflate::core::decompress` 3-refill pattern:
        // entry checks `n >= 14`; optional refill1 subtracts 4 via `iadd -4` -> join >= 10 >= 4;
        // optional refill2 subtracts 4 -> join >= 6 >= 4. Both `>= 4` checks fold to `1`!
        let src = r#"
func @f(i64, i8, i8) -> i64 export {
block0(n: i64, take1: i8, take2: i8):
  c14 = iconst.i64 14
  too_small = icmp ult n, c14
  brif too_small, block_exit, block1
block1:
  brif take1, block2, block3(n)
block2:
  cm4 = iconst.i64 -4
  n1 = iadd n, cm4
  jump block3(n1)
block3(j1: i64):
  c4 = iconst.i64 4
  ok1 = icmp uge j1, c4
  brif ok1, block4, block_fail
block4:
  brif take2, block5, block6(j1)
block5:
  cm4b = iconst.i64 -4
  n2 = iadd j1, cm4b
  jump block6(n2)
block6(j2: i64):
  ok2 = icmp uge j2, c4
  brif ok2, block_ok, block_fail
block_ok:
  return j2
block_fail:
  c99 = iconst.i64 99
  return c99
block_exit:
  c0 = iconst.i64 0
  return c0
}
"#;
        let orig = parse_module(src).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let cx = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
        assert!(run(m.bodies[id.index()].as_mut().unwrap(), &cx));
        assert!(crate::cfg_simplify::run(m.bodies[id.index()].as_mut().unwrap(), &cx));
        verify_module(&m).unwrap();
        let text = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
        assert!(!text.contains("99"), "both refill >= 4 checks must fold away:\n{text}");
        for n in [0u64, 3, 13, 14, 15, 100, u64::MAX] {
            for t1 in [0i8, 1] {
                for t2 in [0i8, 1] {
                    let args = [
                        forge_interp::Val::i64(n as i64),
                        forge_interp::Val::i8(t1),
                        forge_interp::Val::i8(t2),
                    ];
                    let a = forge_interp::run_outcome(&orig, id, &args, 1000);
                    let b = forge_interp::run_outcome(&m, id, &args, 1000);
                    forge_interp::check_refines(&a, &b).unwrap();
                }
            }
        }

        // Negative: subtracting MORE than proven lower bound (`n >= 2`, `n - 3`) can wrap
        // unsigned, and `n >= 4` must NOT fold `n > 4` (`ugt`) or `n + 1 >= 5`!
        let neg_src = r#"
func @g(i64) -> i8 export {
block0(n: i64):
  c4 = iconst.i64 4
  ok = icmp uge n, c4
  brif ok, block1, block2
block1:
  c5 = iconst.i64 5
  u = isub n, c5
  c1 = iconst.i64 1
  p = iadd n, c1
  gt4 = icmp ugt n, c4
  ok_u = icmp uge u, c1
  ok_p = icmp uge p, c5
  r1 = bor gt4, ok_u
  r2 = bor r1, ok_p
  return r2
block2:
  z = iconst.i8 0
  return z
}
"#;
        let orig_neg = parse_module(neg_src).unwrap();
        let mut m_neg = orig_neg.clone();
        let id_neg = m_neg.decls.func_by_name("g").unwrap();
        let cx_neg = PassCtx { decls: &m_neg.decls, level: OptLevel::O3, attrs: None };
        let changed_neg = run(m_neg.bodies[id_neg.index()].as_mut().unwrap(), &cx_neg);
        assert!(!changed_neg, "underflowing sub, wrapping add, and non-strict ugt must NOT fold:\n{}", m_neg.body(id_neg).unwrap());
    }

    #[test]
    fn value_eq_and_const_prop_preserve_shared_value_list() {
        // Shape: `brif x == y, block1, block2` with `x` higher-numbered than `y`.
        // `block1` switches on `x` and passes `[x]` via the SAME `ValueList` pool
        // slice that `block2`'s `return x` uses. For `(y=0, x=5)` the result MUST
        // stay `5` (copy-on-write must not mutate `block2`'s shared `ValueList`).
        let src = r#"
func @f(i64, i64) -> i64 export {
block0(y: i64, x: i64):
  eq = icmp eq x, y
  brif eq, block1, block2
block1:
  switch x, block3(x) [1: block3(x)]
block2:
  return x
block3(v: i64):
  return v
}
"#;
        let mut orig = parse_module(src).unwrap();
        let id = orig.decls.func_by_name("f").unwrap();
        {
            let f = orig.bodies[id.index()].as_mut().unwrap();
            let ret_i = f.terminator(Block(2)).unwrap();
            let InstData::Return { args: shared_list } = *f.inst(ret_i) else { unreachable!() };
            let sw_i = f.terminator(Block(1)).unwrap();
            let InstData::Switch { table, .. } = *f.inst(sw_i) else { unreachable!() };
            f.switches[table.index()].default.args = shared_list;
            f.switches[table.index()].cases[0].1.args = shared_list;
        }
        verify_module(&orig).unwrap();
        let mut opt = orig.clone();
        let cx = PassCtx { decls: &opt.decls, level: OptLevel::O3, attrs: None };
        assert!(run(opt.bodies[id.index()].as_mut().unwrap(), &cx));
        verify_module(&opt).unwrap();
        // Exact counterexample input: y=0, x=5 -> MUST return 5 (not 0!).
        for (y, x) in [(0i64, 5i64), (5, 5), (1, 1), (0, 1), (7, 2)] {
            let args = [forge_interp::Val::i64(y), forge_interp::Val::i64(x)];
            let a = forge_interp::run_outcome(&orig, id, &args, 100);
            let b = forge_interp::run_outcome(&opt, id, &args, 100);
            forge_interp::check_refines(&a, &b).unwrap();
        }
    }
}
