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
//!
//! A bound does a little of the same: below a branch that proves `x` small
//! enough for `x * C` not to wrap around, the product is zero exactly when
//! `x` is, and its tests against zero become tests of `x`. An allocation of
//! `n` elements is checked that way: with one value tested both for the
//! bytes and for the count, `jump_thread` tells the empty case apart once.

use std::rc::Rc;

use forge_ir::*;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::util::*;

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    let a = niche_eq_run(f) | niche_switch_run(f) | value_eq_run(f) | eq_run(f, cx);
    let b = neq_switch_run(f);
    let not_size_or_cold = f.opt_size == OptSize::None && f.pgo_entry_count != Some(0);
    let hot_o3 = cx.level == crate::OptLevel::O3 && not_size_or_cold;
    let c = if hot_o3 { uge_bound_run(f) } else { false };
    let d = if not_size_or_cold { nowrap_add_bound_run(f) } else { false };
    let e = if hot_o3 && may_have_loops(f) { ule_rel_run(f) } else { false };
    ult_run(f) | product_run(f) | a | b | c | d | e
}

fn is_pure_nontrap_inst(d: &InstData) -> bool {
    match *d {
        InstData::Iconst { .. }
        | InstData::Fconst { .. }
        | InstData::Vconst { .. }
        | InstData::Icmp { .. }
        | InstData::Fcmp { .. }
        | InstData::Select { .. } => true,
        InstData::Unary { op, .. } => matches!(
            op,
            UnaryOp::Uext
                | UnaryOp::Sext
                | UnaryOp::Trunc
                | UnaryOp::Bnot
                | UnaryOp::Ineg
                | UnaryOp::Ctz
                | UnaryOp::Clz
                | UnaryOp::Popcnt
                | UnaryOp::Bswap
                | UnaryOp::Bitrev
        ),
        InstData::Binary { op, .. } => matches!(
            op,
            BinaryOp::Iadd
                | BinaryOp::Isub
                | BinaryOp::Imul
                | BinaryOp::Band
                | BinaryOp::Bor
                | BinaryOp::Bxor
                | BinaryOp::Ishl
                | BinaryOp::Ushr
                | BinaryOp::Sshr
                | BinaryOp::Rotl
                | BinaryOp::Rotr
                | BinaryOp::Umin
                | BinaryOp::Umax
                | BinaryOp::Smin
                | BinaryOp::Smax
        ),
        _ => false,
    }
}

fn val_dominates_block(
    f: &Function,
    dt: &forge_ir::analysis::DomTree,
    iblock: &[Block],
    v: Value,
    target: Block,
) -> bool {
    let v = f.resolve(v);
    match f.values[v.index()].def {
        ValueDef::Param(b, _) => dt.dominates(b, target),
        ValueDef::Result(i, _) => dt.dominates(iblock[i.index()], target),
        ValueDef::Alias(_) => false,
    }
}

/// Strictly dominates `target` (`def_blk != target && dt.dominates(def_blk, target)`).
/// Required for loop-header and join-block upper bounds so `v` cannot be a block
/// parameter of `target` or an instruction defined inside `target` whose value
/// changes on each iteration (Lean `UleRelProp.ssa_gfp_strict_dom_sound`,
/// `reflexive_dom_param_counterexample`, `reflexive_dom_header_inst_counterexample`).
fn val_strictly_dominates_block(
    f: &Function,
    dt: &forge_ir::analysis::DomTree,
    iblock: &[Block],
    v: Value,
    target: Block,
) -> bool {
    let v = f.resolve(v);
    let def_blk = match f.values[v.index()].def {
        ValueDef::Param(b, _) => b,
        ValueDef::Result(i, _) => iblock[i.index()],
        ValueDef::Alias(_) => return false,
    };
    def_blk != Block::INVALID && def_blk != target && dt.dominates(def_blk, target)
}

/// Wave 29: Non-wrapping add-bound hoisting (`nowrap_add_bound_run`).
///
/// Transforms a loop header testing `r = i + k <=u limit` followed by a pure
/// single-predecessor overflow check `i <=u r` (both exiting to the same
/// `exit(args)`) into a single preheader check `k <=u limit` + `lim_mk = limit - k`
/// and a single header compare `i <=u lim_mk` (with no inner wrap check).
/// Verified in `wave29_lcp_scan_vec.lean` §3 (`NowrapAddBound.iff_exact`,
/// `NowrapAddBound.loop_refinement`).
fn nowrap_add_bound_run(f: &mut Function) -> bool {
    let mut changed = false;
    for _ in 0..16 {
        if !nowrap_add_bound_once(f) {
            break;
        }
        changed = true;
    }
    changed
}

fn nowrap_add_bound_once(f: &mut Function) -> bool {
    let Some(entry) = f.entry_block() else { return false };
    // Zero-alloc pre-scan: require a potential loop and a non-entry block with
    // block params whose Brif tests an unsigned ordered compare against an `iadd`.
    if !may_have_loops(f) {
        return false;
    }
    let mut any_cand = false;
    for &b in &f.layout {
        if b == entry || f.block_params(b).is_empty() {
            continue;
        }
        let Some(t) = f.terminator(b) else { continue };
        let InstData::Brif { cond, then_dest, else_dest } = *f.inst(t) else { continue };
        if then_dest.block == else_dest.block {
            continue;
        }
        if let Some(&InstData::Icmp { cc: IntCC::Ult | IntCC::Ule | IntCC::Ugt | IntCC::Uge, args: [x, y] }) =
            f.value_inst_data(f.resolve(cond))
            && (matches!(f.value_inst_data(f.resolve(x)), Some(InstData::Binary { op: BinaryOp::Iadd, .. }))
                || matches!(f.value_inst_data(f.resolve(y)), Some(InstData::Binary { op: BinaryOp::Iadd, .. })))
        {
            any_cand = true;
            break;
        }
    }
    if !any_cand {
        return false;
    }

    let ana = crate::util::analyses_dom(f);
    let (cfg, dt) = (&ana.cfg, ana.dt());
    let iblock = crate::util::inst_blocks(f);
    let uses = use_counts(f);

    let layout = f.layout.clone();
    for h in layout {
        if h == entry || !dt.is_reachable(h) {
            continue;
        }
        let h_params: SmallVec<[Value; 8]> = f.block_params(h).iter().map(|&p| f.resolve(p)).collect();
        if h_params.is_empty() {
            continue;
        }
        let Some(h_term) = f.terminator(h) else { continue };
        let InstData::Brif { cond: c1, then_dest: ht, else_dest: he } = *f.inst(h_term) else {
            continue;
        };
        if ht.block == he.block {
            continue;
        }
        let c1 = f.resolve(c1);
        if uses[c1.index()] != 1 {
            continue;
        }
        let Some(c1_inst) = f.value_inst(c1) else { continue };
        if iblock[c1_inst.index()] != h {
            continue;
        }
        let InstData::Icmp { cc: cc1, args: [a1, b1] } = *f.inst(c1_inst) else { continue };
        let (a1, b1) = (f.resolve(a1), f.resolve(b1));
        let (r, limit, chk_dest, exit_dest, c1_is_le_pol) = match cc1 {
            IntCC::Uge => (b1, a1, ht, he, true),
            IntCC::Ule => (a1, b1, ht, he, true),
            IntCC::Ult => (b1, a1, he, ht, false),
            IntCC::Ugt => (a1, b1, he, ht, false),
            _ => continue,
        };
        let Some(r_inst) = f.value_inst(r) else { continue };
        if iblock[r_inst.index()] != h {
            continue;
        }
        let InstData::Binary { op: BinaryOp::Iadd, args: [rx, ry] } = *f.inst(r_inst) else {
            continue;
        };
        let (i_val, ty, k_raw) = if let Some((ty, k)) = iconst_of(f, ry) {
            (f.resolve(rx), ty, k)
        } else if let Some((ty, k)) = iconst_of(f, rx) {
            (f.resolve(ry), ty, k)
        } else {
            continue;
        };
        if !ty.is_int() || ty.bits() > 64 || f.value_type(limit) != ty {
            continue;
        }
        let k = k_raw & mask(ty, u128::MAX);
        if k == 0 || !h_params.contains(&i_val) {
            continue;
        }

        // Match single-predecessor `chk` block verifying `i <=u r` (no wrap).
        let chk = chk_dest.block;
        if !chk_dest.args.is_empty()
            || chk == h
            || chk == exit_dest.block
            || !dt.is_reachable(chk)
            || cfg.preds(chk) != [h]
            || !f.block_params(chk).is_empty()
        {
            continue;
        }
        let Some(chk_term) = f.terminator(chk) else { continue };
        let InstData::Brif { cond: c2, then_dest: ct, else_dest: ce } = *f.inst(chk_term) else {
            continue;
        };
        if ct.block == ce.block {
            continue;
        }
        let c2 = f.resolve(c2);
        if uses[c2.index()] != 1 {
            continue;
        }
        let Some(c2_inst) = f.value_inst(c2) else { continue };
        let InstData::Icmp { cc: cc2, args: [a2, b2] } = *f.inst(c2_inst) else { continue };
        let (a2, b2) = (f.resolve(a2), f.resolve(b2));
        let (body_dest, chk_exit_dest) = match cc2 {
            IntCC::Ugt if a2 == i_val && b2 == r => (ce, ct),
            IntCC::Ult if a2 == r && b2 == i_val => (ce, ct),
            IntCC::Ule if a2 == i_val && b2 == r => (ct, ce),
            IntCC::Uge if a2 == r && b2 == i_val => (ct, ce),
            _ => continue,
        };
        if chk_exit_dest.block != exit_dest.block {
            continue;
        }
        let exit_args: SmallVec<[Value; 8]> = f.list(exit_dest.args).iter().map(|&v| f.resolve(v)).collect();
        let chk_exit_args: SmallVec<[Value; 8]> =
            f.list(chk_exit_dest.args).iter().map(|&v| f.resolve(v)).collect();
        if exit_args != chk_exit_args {
            continue;
        }

        // Require a unique external `Jump` preheader `pre`, with all other
        // reachable predecessors of `h` dominated by `chk` (loop backedges).
        let mut ext_preds: SmallVec<[Block; 4]> = SmallVec::new();
        let mut has_back = false;
        for &p in cfg.preds(h) {
            if !dt.is_reachable(p) {
                continue;
            }
            if dt.dominates(chk, p) {
                has_back = true;
            } else {
                ext_preds.push(p);
            }
        }
        if !has_back || ext_preds.len() != 1 {
            continue;
        }
        let pre = ext_preds[0];
        if pre == h || pre == chk || !dt.dominates(pre, h) {
            continue;
        }
        let Some(pre_term) = f.terminator(pre) else { continue };
        let InstData::Jump { dest: pre_dest } = *f.inst(pre_term) else { continue };
        if pre_dest.block != h || pre_dest.args.len as usize != h_params.len() {
            continue;
        }
        if !val_dominates_block(f, dt, &iblock, limit, pre) {
            continue;
        }

        // Both `h` and `chk` must contain only pure, non-trapping instructions
        // so bypassing `h`/`chk` on `k >u limit` cannot drop any side effect.
        let h_insts = f.block_insts(h);
        let chk_insts = f.block_insts(chk);
        if !h_insts[..h_insts.len() - 1].iter().all(|&i| is_pure_nontrap_inst(f.inst(i)))
            || !chk_insts[..chk_insts.len() - 1].iter().all(|&i| is_pure_nontrap_inst(f.inst(i)))
        {
            continue;
        }

        // Verify SSA dominance: every `exit_args` entry must be either a param
        // of `h` (substituted with `pre_dest.args`) or dominate `pre`, and NO
        // def of `h` or `chk` may be used outside `{h} ∪ dom(chk)`.
        if !exit_args
            .iter()
            .all(|&v| h_params.contains(&v) || val_dominates_block(f, dt, &iblock, v, pre))
        {
            continue;
        }
        let mut hc_defs: SmallVec<[Value; 16]> = SmallVec::from_slice(&h_params);
        for &inst in h_insts.iter().chain(chk_insts.iter()) {
            for rv in f.inst_results(inst) {
                hc_defs.push(f.resolve(rv));
            }
        }
        let mut dom_ok = true;
        'dom_chk: for &b in &f.layout {
            if b == h || dt.dominates(chk, b) {
                continue;
            }
            for &inst in f.block_insts(b) {
                f.for_each_arg(inst, |v| {
                    if hc_defs.contains(&f.resolve(v)) {
                        dom_ok = false;
                    }
                });
                if !dom_ok {
                    break 'dom_chk;
                }
            }
        }
        if !dom_ok {
            continue;
        }

        // All Lean guards hold (`NowrapAddBound.iff_exact` + `loop_refinement`).
        let init_args: SmallVec<[Value; 8]> = f.list(pre_dest.args).iter().map(|&v| f.resolve(v)).collect();
        let subst_exit: SmallVec<[Value; 8]> = exit_args
            .iter()
            .map(|&v| {
                if let Some(pos) = h_params.iter().position(|&p| p == v) {
                    init_args[pos]
                } else {
                    v
                }
            })
            .collect();

        let (k_ci, k_cv) = make_const(f, ty, k).unwrap();
        let (has_i, has_v) = make1(f, InstData::Icmp { cc: IntCC::Uge, args: [limit, k_cv] }, Type::I8);
        let (sub_i, lim_mk) = make1(f, InstData::Binary { op: BinaryOp::Isub, args: [limit, k_cv] }, ty);
        f.copy_loc(pre_term, k_ci);
        f.copy_loc(pre_term, has_i);
        f.copy_loc(pre_term, sub_i);
        let ins_pos = f.block_insts(pre).len() - 1;
        f.blocks[pre.index()].insts.splice(ins_pos..ins_pos, [k_ci, has_i, sub_i]);

        let init_list = f.copy_list(pre_dest.args);
        let exit_list = f.make_list(&subst_exit);
        *f.inst_mut(pre_term) = InstData::Brif {
            cond: has_v,
            then_dest: BlockCall { block: h, args: init_list },
            else_dest: BlockCall { block: exit_dest.block, args: exit_list },
        };

        *f.inst_mut(c1_inst) = InstData::Icmp {
            cc: if c1_is_le_pol { IntCC::Ule } else { IntCC::Ugt },
            args: [i_val, lim_mk],
        };

        let body_list = f.copy_list(body_dest.args);
        *f.inst_mut(chk_term) = InstData::Jump { dest: BlockCall { block: body_dest.block, args: body_list } };
        if iblock[c2_inst.index()] == chk {
            f.blocks[chk.index()].insts.retain(|&i| i != c2_inst);
        }
        crate::util::pipe_fast_mark_cfg_dirty();
        return true;
    }
    false
}

#[derive(Clone, Default, PartialEq)]
struct RelSet {
    /// `(a, b, strict)`: `a <u b` if `strict`, else `a <=u b`.
    rels: SmallVec<[(Value, Value, bool); 24]>,
    /// Values proven `!= 0`.
    nz: SmallVec<[Value; 8]>,
}

/// The facts that hold in a block. Most blocks add none to those of their
/// dominator, so a copy shares the set until one of the two adds a fact
/// (`None`: no fact).
#[derive(Clone, Default)]
struct RelFacts(Option<Rc<RelSet>>);

impl RelFacts {
    fn rels(&self) -> &[(Value, Value, bool)] {
        self.0.as_ref().map_or(&[], |s| &s.rels)
    }

    fn nz(&self) -> &[Value] {
        self.0.as_ref().map_or(&[], |s| &s.nz)
    }

    fn own(&mut self) -> &mut RelSet {
        Rc::make_mut(self.0.get_or_insert_default())
    }

    fn same(&self, other: &RelFacts) -> bool {
        match (&self.0, &other.0) {
            (Some(a), Some(b)) => Rc::ptr_eq(a, b) || a == b,
            (a, b) => a.is_none() && b.is_none(),
        }
    }

    fn add_rel(&mut self, a: Value, b: Value, strict: bool) {
        if a == b && !strict {
            return;
        }
        let rels = self.rels();
        if let Some(i) = rels.iter().position(|e| e.0 == a && e.1 == b) {
            if strict && !rels[i].2 {
                self.own().rels[i].2 = true;
            }
        } else if rels.len() < 64 {
            self.own().rels.push((a, b, strict));
        }
    }

    fn add_nz(&mut self, v: Value) {
        if !self.nz().contains(&v) && self.nz().len() < 16 {
            self.own().nz.push(v);
        }
    }
}

/// Matches `isub(lim, k)` or its canonicalized two's-complement form `iadd(lim, -k)`
/// with nonzero `k` (mod `2^W`), returning `(lim, ty, k)`.
fn match_sub_const(f: &Function, v: Value) -> Option<(Value, Type, u128)> {
    let v = f.resolve(v);
    match *f.value_inst_data(v)? {
        InstData::Binary { op: BinaryOp::Isub, args: [lim, kv] } => {
            let (ty, c) = iconst_of(f, kv)?;
            if !ty.is_int() || ty.bits() > 64 {
                return None;
            }
            let k = c & mask(ty, u128::MAX);
            (k > 0).then_some((f.resolve(lim), ty, k))
        }
        InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } => {
            let (lim, ty, c) = if let Some((t, c)) = iconst_of(f, y) {
                (f.resolve(x), t, c)
            } else if let Some((t, c)) = iconst_of(f, x) {
                (f.resolve(y), t, c)
            } else {
                return None;
            };
            if !ty.is_int() || ty.bits() > 64 {
                return None;
            }
            let m = mask(ty, u128::MAX);
            let k = 0u128.wrapping_sub(c) & m;
            (k > 0).then_some((lim, ty, k))
        }
        _ => None,
    }
}

/// Proves `k <=u target` (mod `2^W`) from `rels`, where `k` is a constant of type `ty`.
fn proves_const_ule(f: &Function, rels: &[(Value, Value, bool)], ty: Type, k: u128, target: Value) -> bool {
    let target = f.resolve(target);
    let m = mask(ty, u128::MAX);
    let k = k & m;
    if k == 0 {
        return true;
    }
    if let Some((tt, kt)) = iconst_of(f, target)
        && tt == ty
    {
        return k <= (kt & m);
    }
    for &(x, _, _) in rels {
        if let Some((tx, kx)) = iconst_of(f, x)
            && tx == ty
        {
            let kx = kx & m;
            if kx >= k && proves_rel(f, rels, x, target, false) {
                return true;
            }
            if kx < m && kx + 1 >= k && proves_rel(f, rels, x, target, true) {
                return true;
            }
        }
    }
    false
}

fn proves_rel(f: &Function, rels: &[(Value, Value, bool)], a: Value, b: Value, need_strict: bool) -> bool {
    let (a, b) = (f.resolve(a), f.resolve(b));
    if !need_strict && a == b {
        return true;
    }
    let ca = iconst_of(f, a);
    let cb = iconst_of(f, b);
    if !need_strict && ca.is_some_and(|(_, k)| k == 0) {
        return true;
    }
    if let (Some((ta, ka)), Some((tb, kb))) = (ca, cb)
        && ta == tb
        && ta.is_int()
        && ta.bits() <= 64
    {
        let m = mask(ta, u128::MAX);
        let (ka, kb) = (ka & m, kb & m);
        return if need_strict { ka < kb } else { ka <= kb };
    }
    let val_eq = |x: Value, y: Value, cy: Option<(Type, u128)>| -> bool {
        x == y || (cy.is_some() && iconst_of(f, x) == cy)
    };
    let mut visited: SmallVec<[(Value, bool); 24]> = SmallVec::new();
    let mut queue: SmallVec<[(Value, bool); 24]> = SmallVec::new();
    visited.push((a, false));
    queue.push((a, false));
    let mut head = 0usize;
    let mut steps = 0usize;
    while head < queue.len() && steps < 128 {
        let (cur, has_strict) = queue[head];
        head += 1;
        let ccur = iconst_of(f, cur);
        for &(x, y, s) in rels {
            steps += 1;
            if !val_eq(x, cur, ccur) {
                continue;
            }
            let ns = has_strict || s;
            if val_eq(y, b, cb) && (!need_strict || ns) {
                return true;
            }
            if let Some(prev) = visited.iter_mut().find(|(v, _)| *v == y) {
                if ns && !prev.1 {
                    prev.1 = true;
                    if queue.len() < 32 {
                        queue.push((y, true));
                    }
                }
            } else if visited.len() < 24 {
                visited.push((y, ns));
                if queue.len() < 32 {
                    queue.push((y, ns));
                }
            }
        }
    }
    false
}

/// Extracts `(Option<(lhs, rhs, strict)>, Option<nonzero_val>)` proven on edge `pred -> target`.
fn extract_ule_edge_fact(
    f: &Function,
    pred: Block,
    target: Block,
) -> (Option<(Value, Value, bool)>, Option<Value>) {
    let Some(term) = f.terminator(pred) else { return (None, None) };
    let InstData::Brif { cond, then_dest, else_dest } = *f.inst(term) else { return (None, None) };
    if then_dest.block == else_dest.block {
        return (None, None);
    }
    let taken = if then_dest.block == target {
        true
    } else if else_dest.block == target {
        false
    } else {
        return (None, None);
    };
    let cond = f.resolve(cond);
    let mut nz = if taken { Some(cond) } else { None };
    let mut rel = None;
    if let Some(&InstData::Icmp { cc, args: [x, y] }) = f.value_inst_data(cond) {
        let (x, y) = (f.resolve(x), f.resolve(y));
        let ty = f.value_type(x);
        if ty.is_int() && ty.bits() <= 64 {
            let eff = if taken { cc } else { cc.inverse() };
            match eff {
                IntCC::Ult => rel = Some((x, y, true)),
                IntCC::Ule => rel = Some((x, y, false)),
                IntCC::Ugt => rel = Some((y, x, true)),
                IntCC::Uge => rel = Some((y, x, false)),
                IntCC::Ne => {
                    if iconst_of(f, y).is_some_and(|(_, k)| k == 0) {
                        nz = Some(x);
                    } else if iconst_of(f, x).is_some_and(|(_, k)| k == 0) {
                        nz = Some(y);
                    }
                }
                _ => {}
            }
        }
    }
    (rel, nz)
}

/// When an edge guard establishes `x <=u lim - k` (either `isub(lim, k)` or
/// `iadd(lim, -k)`, with `k <=u lim` already known), any `r = iadd(x, k)`
/// defined in `pred` satisfies `r <=u lim` and `x <=u r`
/// (`NowrapAddBound.iff_exact` / `UleRelProp.nowrap_add_le`).
fn expand_sub_edge_fact(f: &Function, pred: Block, x: Value, sub_v: Value, facts: &mut RelFacts) {
    let Some((lim, ty, k)) = match_sub_const(f, sub_v) else {
        return;
    };
    if !proves_const_ule(f, facts.rels(), ty, k, lim) {
        return;
    }
    let m = mask(ty, u128::MAX);
    for &inst in f.block_insts(pred) {
        let InstData::Binary { op: BinaryOp::Iadd, args: [ax, ay] } = *f.inst(inst) else { continue };
        let (ax, ay) = (f.resolve(ax), f.resolve(ay));
        let matches = (ax == x && iconst_of(f, ay).is_some_and(|(t, c)| t == ty && (c & m) == k))
            || (ay == x && iconst_of(f, ax).is_some_and(|(t, c)| t == ty && (c & m) == k));
        if matches {
            let r = f.first_result(inst);
            facts.add_rel(r, lim, false);
            facts.add_rel(x, r, false);
        }
    }
}

fn apply_ule_block_insts(f: &Function, b: Block, cur: &mut RelFacts) {
    for &inst in f.block_insts(b) {
        match *f.inst(inst) {
            InstData::Binary { op: BinaryOp::Umin, args: [x, y] } => {
                let d = f.first_result(inst);
                let (x, y) = (f.resolve(x), f.resolve(y));
                // Lean `UleRelProp.umin_le_left`, `UleRelProp.umin_le_right`.
                cur.add_rel(d, x, false);
                cur.add_rel(d, y, false);
            }
            InstData::Binary { op: BinaryOp::Band, args: [x, y] } => {
                let d = f.first_result(inst);
                let ty = f.value_type(d);
                if ty.is_int() && ty.bits() <= 64 {
                    let (x, y) = (f.resolve(x), f.resolve(y));
                    // Lean `UleRelProp.band_le_left`, `UleRelProp.band_le_right`
                    // (folds `slice::align_to` / `split_at` checks `(rem & !7) <=u rem`).
                    if iconst_of(f, x).is_none() {
                        cur.add_rel(d, x, false);
                    }
                    if iconst_of(f, y).is_none() {
                        cur.add_rel(d, y, false);
                    }
                }
            }
            InstData::Select { cond, args: [tv, fv] } => {
                let (tv, fv) = (f.resolve(tv), f.resolve(fv));
                if let Some(&InstData::Icmp { cc, args: [ca, cb] }) = f.value_inst_data(f.resolve(cond)) {
                    let (ca, cb) = (f.resolve(ca), f.resolve(cb));
                    let is_umin = (matches!(cc, IntCC::Ult | IntCC::Ule) && tv == ca && fv == cb)
                        || (matches!(cc, IntCC::Ugt | IntCC::Uge) && tv == cb && fv == ca);
                    if is_umin {
                        let d = f.first_result(inst);
                        cur.add_rel(d, tv, false);
                        cur.add_rel(d, fv, false);
                    }
                }
            }
            InstData::Binary { op: BinaryOp::Iadd, args: [ax, ay] } => {
                let d = f.first_result(inst);
                let ty = f.value_type(d);
                if !ty.is_int() || ty.bits() > 64 {
                    continue;
                }
                let (ax, ay) = (f.resolve(ax), f.resolve(ay));
                let m = mask(ty, u128::MAX);
                // Check constant-offset add: `x + 1` (`ult_succ_ule`) or `x + k` (`nowrap_add_le`).
                let const_pair = if let Some((t, c)) = iconst_of(f, ay) {
                    (t == ty).then_some((ax, c & m))
                } else if let Some((t, c)) = iconst_of(f, ax) {
                    (t == ty).then_some((ay, c & m))
                } else {
                    None
                };
                if let Some((base, k)) = const_pair {
                    if k == 1 {
                        let mut to_add: SmallVec<[Value; 8]> = SmallVec::new();
                        for &(lhs, rhs, strict) in cur.rels() {
                            if strict && lhs == base {
                                to_add.push(rhs);
                            }
                        }
                        for rhs in to_add {
                            // Lean `UleRelProp.ult_succ_ule`.
                            cur.add_rel(d, rhs, false);
                        }
                    }
                    if k > 0 {
                        let mut found_lim: SmallVec<[Value; 4]> = SmallVec::new();
                        for &(lhs, rhs, _) in cur.rels() {
                            if lhs != base {
                                continue;
                            }
                            if let Some((lim, sty, sk)) = match_sub_const(f, rhs)
                                && sty == ty
                                && sk == k
                                && proves_const_ule(f, cur.rels(), ty, k, lim)
                            {
                                found_lim.push(lim);
                            }
                        }
                        for lim in found_lim {
                            // Lean `UleRelProp.nowrap_add_le`.
                            cur.add_rel(d, lim, false);
                            cur.add_rel(base, d, false);
                        }
                    }
                }
                // Check bounded `ushr(ctz(nz), sh)` offset (`add_bounded_lt` + `ctz64_shr3_lt_8`).
                for (base, off) in [(ax, ay), (ay, ax)] {
                    let Some(&InstData::Binary { op: BinaryOp::Ushr, args: [ctz_v, sh_v] }) =
                        f.value_inst_data(off)
                    else {
                        continue;
                    };
                    let Some(&InstData::Unary { op: UnaryOp::Ctz, arg: nz_v, ty: ctz_ty }) =
                        f.value_inst_data(f.resolve(ctz_v))
                    else {
                        continue;
                    };
                    if !ctz_ty.is_int() || ctz_ty.bits() > 64 {
                        continue;
                    }
                    let nz_v = f.resolve(nz_v);
                    if !cur.nz().contains(&nz_v) {
                        continue;
                    }
                    let Some((_, sh_raw)) = iconst_of(f, sh_v) else { continue };
                    let sh = sh_raw % (ctz_ty.bits() as u128);
                    let max_off = ((ctz_ty.bits() as u128) - 1) >> sh;
                    let mut lt_targets: SmallVec<[Value; 4]> = SmallVec::new();
                    for &(lhs, rhs, _) in cur.rels() {
                        if lhs != base {
                            continue;
                        }
                        if let Some(&InstData::Binary { op: BinaryOp::Iadd, args: [bx, by] }) =
                            f.value_inst_data(rhs)
                        {
                            let (bx, by) = (f.resolve(bx), f.resolve(by));
                            let k_opt = if bx == base {
                                iconst_of(f, by).map(|(_, c)| c & m)
                            } else if by == base {
                                iconst_of(f, bx).map(|(_, c)| c & m)
                            } else {
                                None
                            };
                            if k_opt.is_some_and(|k| max_off < k) {
                                lt_targets.push(rhs);
                            }
                        }
                    }
                    for r in lt_targets {
                        // Lean `UleRelProp.add_bounded_lt` + `ctz64_shr3_lt_8`.
                        cur.add_rel(d, r, true);
                    }
                }
            }
            _ => {}
        }
    }
}

/// Wave 29: Relational unsigned upper-bound propagation (`ule_rel_run`) with
/// greatest-fixed-point inductive header pruning.
///
/// Propagates `x <=u y` / `x <u y` from `umin`, unsigned-min `select`, branch
/// guards, `x <u U => x + 1 <=u U`, `k <=u lim ∧ x <=u lim - k => x + k <=u lim`,
/// nonzero `ctz(nz) >> sh`, acyclic joins, and GFP-verified loop-header bounds.
/// Verified in `wave29_lcp_scan_vec.lean` §3 (`UleRelProp`, Theorems 3.5–3.10).
fn ule_rel_run(f: &mut Function) -> bool {
    let mut has_ucmp = false;
    let mut has_source = false;
    for (_, inst) in f.layout_insts() {
        match *f.inst(inst) {
            InstData::Icmp { cc: IntCC::Ult | IntCC::Ule | IntCC::Ugt | IntCC::Uge, .. } => {
                has_ucmp = true;
            }
            InstData::Binary { op: BinaryOp::Umin | BinaryOp::Isub, .. } | InstData::Select { .. } => {
                has_source = true;
            }
            _ => {}
        }
        if has_ucmp && has_source {
            break;
        }
    }
    if !has_ucmp || !has_source {
        return false;
    }

    let ana = crate::util::analyses_dom(f);
    let (cfg, dt) = (&ana.cfg, ana.dt());
    let iblock = crate::util::inst_blocks(f);
    let nb = f.blocks.len();

    // Collect GFP candidate inductive bounds `(block, param_idx, param_val, upper_bound)`
    // for loop headers (blocks with at least one RPO backedge).
    let mut cands: Vec<(Block, usize, Value, Value)> = Vec::new();
    for &b in &dt.rpo {
        let preds = cfg.preds(b);
        let params = f.block_params(b);
        if preds.len() < 2 || params.is_empty() {
            continue;
        }
        let b_rpo = dt.rpo_index[b.index()];
        let has_back = preds.iter().any(|&p| dt.is_reachable(p) && dt.rpo_index[p.index()] >= b_rpo);
        if !has_back {
            continue;
        }
        for (pi, &pv_raw) in params.iter().enumerate() {
            let pv = f.resolve(pv_raw);
            let ty = f.value_type(pv);
            if !ty.is_int() || ty.bits() > 64 {
                continue;
            }
            let mut u_list: SmallVec<[Value; 6]> = SmallVec::new();
            let mut push_u = |u: Value| {
                let u = f.resolve(u);
                if u != pv
                    && f.value_type(u) == ty
                    && iconst_of(f, u).is_none_or(|(_, k)| k != 0)
                    && val_strictly_dominates_block(f, dt, &iblock, u, b)
                    && !u_list.contains(&u)
                    && u_list.len() < 6
                {
                    u_list.push(u);
                }
            };
            // Seed from non-backedge incoming args to `pv`.
            for &p in preds {
                if !dt.is_reachable(p) || dt.rpo_index[p.index()] >= b_rpo {
                    continue;
                }
                let Some(t) = f.terminator(p) else { continue };
                for e in 0..num_edges(f, t) {
                    let bc = edge(f, t, e);
                    if bc.block == b && (pi < bc.args.len as usize) {
                        push_u(f.list(bc.args)[pi]);
                    }
                }
            }
            // Seed from unsigned compares in `b` testing `pv` or `pv + k` against `bound` (or `lim - k`).
            let is_pv_or_add = |v: Value| -> bool {
                let v = f.resolve(v);
                if v == pv {
                    return true;
                }
                if let Some(&InstData::Binary { op: BinaryOp::Iadd, args: [x, y] }) = f.value_inst_data(v) {
                    let (x, y) = (f.resolve(x), f.resolve(y));
                    return (x == pv && iconst_of(f, y).is_some()) || (y == pv && iconst_of(f, x).is_some());
                }
                false
            };
            for &inst in f.block_insts(b) {
                let InstData::Icmp { cc: IntCC::Ult | IntCC::Ule | IntCC::Ugt | IntCC::Uge, args: [x, y] } =
                    *f.inst(inst)
                else {
                    continue;
                };
                for (lhs, rhs) in [(x, y), (y, x)] {
                    if is_pv_or_add(lhs) {
                        let rhs = f.resolve(rhs);
                        push_u(rhs);
                        if let Some((lim, _, _)) = match_sub_const(f, rhs) {
                            push_u(lim);
                        }
                    }
                }
            }
            for u in u_list {
                if cands.len() < 64 {
                    cands.push((b, pi, pv, u));
                }
            }
        }
    }

    // The facts of every block given the candidates `active`. `out` holds the
    // ones of an earlier call, whose candidates were `active` and some of the
    // blocks marked in `dropped`: only a block that lost one, or that reads
    // the facts of a block whose facts changed, is looked at again. Without
    // `dropped`, every block is.
    let propagate = |active: &[(Block, usize, Value, Value)], dropped: Option<&BitSet>, out: &mut Vec<RelFacts>| {
        let mut changed = BitSet::new(nb);
        for &b in &dt.rpo {
            if let Some(dropped) = dropped
                && !dropped.contains(b.index())
                && !dt.idom(b).is_some_and(|d| changed.contains(d.index()))
                && !cfg.preds(b).iter().any(|p| changed.contains(p.index()))
            {
                continue;
            }
            let mut cur = RelFacts::default();
            // Case 1: inherit facts from immediate dominator (`UleRelProp.dom_fact_preserved`).
            if let Some(idom) = dt.idom(b) {
                cur = out[idom.index()].clone();
            }
            let preds = cfg.preds(b);
            if preds.len() == 1 {
                let (rel, nz) = extract_ule_edge_fact(f, preds[0], b);
                if let Some(v) = nz {
                    cur.add_nz(v);
                }
                if let Some((x, y, s)) = rel {
                    cur.add_rel(x, y, s);
                    expand_sub_edge_fact(f, preds[0], x, y, &mut cur);
                }
            } else if preds.len() >= 2 {
                // Case 2: loop header with a unique non-dominated entry predecessor `ep`:
                // every execution reaching `b` must traverse `ep -> b` on its last visit
                // to `ep`, so loop-invariant branch guards on `ep -> b` hold throughout `b`
                // (`UleRelProp.single_ext_entry_edge_fact_preserved`,
                // `UleRelProp.ssa_gfp_sound_prefix`).
                let mut ext_preds: SmallVec<[Block; 2]> = SmallVec::new();
                for &p in preds {
                    if dt.is_reachable(p) && !dt.dominates(b, p) {
                        ext_preds.push(p);
                    }
                }
                if ext_preds.len() == 1 {
                    let ep = ext_preds[0];
                    let (rel, nz) = extract_ule_edge_fact(f, ep, b);
                    if let Some(v) = nz {
                        cur.add_nz(v);
                    }
                    if let Some((x, y, s)) = rel {
                        cur.add_rel(x, y, s);
                        expand_sub_edge_fact(f, ep, x, y, &mut cur);
                    }
                }
                // (Only such a param gets a bound below.)
                let bounded = |&p: &Value| {
                    let ty = f.value_type(f.resolve(p));
                    ty.is_int() && ty.bits() <= 64
                };
                if f.block_params(b).iter().any(bounded) {
                    let b_rpo = dt.rpo_index[b.index()];
                    let acyclic = preds.iter().all(|&p| dt.is_reachable(p) && dt.rpo_index[p.index()] < b_rpo);
                    if acyclic {
                    // Intersect proven upper bounds across all incoming edges for each param.
                    type JoinEdge = (Block, SmallVec<[Value; 8]>, RelFacts);
                    let mut edge_list: SmallVec<[JoinEdge; 4]> = SmallVec::new();
                    let mut ok = true;
                    for &p in preds {
                        let Some(t) = f.terminator(p) else {
                            ok = false;
                            break;
                        };
                        let mut ef = out[p.index()].clone();
                        let (rel, nz) = extract_ule_edge_fact(f, p, b);
                        if let Some(v) = nz {
                            ef.add_nz(v);
                        }
                        if let Some((x, y, s)) = rel {
                            ef.add_rel(x, y, s);
                            expand_sub_edge_fact(f, p, x, y, &mut ef);
                        }
                        for e in 0..num_edges(f, t) {
                            let bc = edge(f, t, e);
                            if bc.block == b {
                                let args: SmallVec<[Value; 8]> =
                                    f.list(bc.args).iter().map(|&v| f.resolve(v)).collect();
                                edge_list.push((p, args, ef.clone()));
                            }
                        }
                    }
                    if ok && !edge_list.is_empty() {
                        let params = f.block_params(b);
                        for (pi, &pv) in params.iter().enumerate() {
                            let pv = f.resolve(pv);
                            let ty = f.value_type(pv);
                            if !ty.is_int() || ty.bits() > 64 {
                                continue;
                            }
                            let mut cand_us: SmallVec<[Value; 8]> = SmallVec::new();
                            let a0 = edge_list[0].1[pi];
                            // Note: because `acyclic` guarantees every pred `p` has
                            // `rpo[p] < rpo[b]`, any SSA value live at `p0` already has
                            // `rpo[def] <= rpo[p0] < rpo[b]` (so `def != b` is implied);
                            // `val_strictly_dominates_block` keeps the invariant explicit
                            // while `dt.dominates(def, b)` rejects pred-local values that
                            // do not dominate `b`.
                            if val_strictly_dominates_block(f, dt, &iblock, a0, b) {
                                cand_us.push(a0);
                            }
                            for &(_, y, _) in edge_list[0].2.rels() {
                                if f.value_type(y) == ty
                                    && val_strictly_dominates_block(f, dt, &iblock, y, b)
                                    && !cand_us.contains(&y)
                                    && cand_us.len() < 8
                                {
                                    cand_us.push(y);
                                }
                            }
                            for u in cand_us {
                                if edge_list.iter().all(|(_, args, ef)| proves_rel(f, ef.rels(), args[pi], u, false)) {
                                    let all_strict = edge_list
                                        .iter()
                                        .all(|(_, args, ef)| proves_rel(f, ef.rels(), args[pi], u, true));
                                    cur.add_rel(pv, u, all_strict);
                                }
                            }
                        }
                    }
                    }
                }
            }
            for &(cb, _, pv, u) in active {
                if cb == b {
                    cur.add_rel(pv, u, false);
                }
            }
            apply_ule_block_insts(f, b, &mut cur);
            if !cur.same(&out[b.index()]) {
                changed.insert(b.index());
                out[b.index()] = cur;
            }
        }
    };

    // Greatest-fixed-point pruning for inductive header bounds (Lean `UleRelProp.inductive_upper_bound`).
    const MAX_GFP_ROUNDS: usize = 8;
    let mut gfp_rounds = 0usize;
    let mut facts: Vec<RelFacts> = vec![RelFacts::default(); nb];
    let mut dropped: Option<BitSet> = None;
    loop {
        propagate(&cands, dropped.as_ref(), &mut facts);
        if dropped.is_some() && (cfg!(test) || crate::options().verify_each) {
            let mut fresh = vec![RelFacts::default(); nb];
            propagate(&cands, None, &mut fresh);
            assert!(facts.iter().zip(&fresh).all(|(a, b)| a.same(b)), "forge-opt: stale bounds kept in {}", f.name);
        }
        if cands.is_empty() {
            break;
        }
        gfp_rounds += 1;
        let holds = |&(b, pi, _, u): &(Block, usize, Value, Value)| {
            for &p in cfg.preds(b) {
                if !dt.is_reachable(p) {
                    continue;
                }
                let Some(t) = f.terminator(p) else { return false };
                let mut ef = facts[p.index()].clone();
                let (rel, nz) = extract_ule_edge_fact(f, p, b);
                if let Some(v) = nz {
                    ef.add_nz(v);
                }
                if let Some((x, y, s)) = rel {
                    ef.add_rel(x, y, s);
                    expand_sub_edge_fact(f, p, x, y, &mut ef);
                }
                for e in 0..num_edges(f, t) {
                    let bc = edge(f, t, e);
                    if bc.block != b {
                        continue;
                    }
                    let Some(&arg) = f.list(bc.args).get(pi) else { return false };
                    if !proves_rel(f, ef.rels(), arg, u, false) {
                        return false;
                    }
                }
            }
            true
        };
        let mut lost = BitSet::new(nb);
        let before = cands.len();
        cands.retain(|c| {
            let keep = holds(c);
            if !keep {
                lost.insert(c.0.index());
            }
            keep
        });
        if cands.len() == before {
            break;
        }
        if gfp_rounds >= MAX_GFP_ROUNDS {
            // Sound fallback: drop unverified inductive candidates and compute
            // acyclic / dominating facts in one final pass.
            for c in cands.drain(..) {
                lost.insert(c.0.index());
            }
        }
        dropped = Some(lost);
    }

    // Fold dominated unsigned ordered comparisons using the verified facts.
    let mut changed = false;
    let rpo = dt.rpo.clone();
    for b in rpo {
        let cur_facts = std::mem::take(&mut facts[b.index()]);
        let cur_rels = cur_facts.rels();
        if cur_rels.is_empty() {
            continue;
        }
        let mut idx = 0usize;
        while idx < f.blocks[b.index()].insts.len() {
            let ins = f.blocks[b.index()].insts[idx];
            idx += 1;
            let InstData::Icmp { cc, args: [x, y] } = *f.inst(ins) else { continue };
            let (x, y) = (f.resolve(x), f.resolve(y));
            if iconst_of(f, x).is_some() && iconst_of(f, y).is_some() {
                continue;
            }
            let ty = f.value_type(x);
            if !ty.is_int() || ty.bits() > 64 {
                continue;
            }
            let want = match cc {
                IntCC::Ult => {
                    if proves_rel(f, cur_rels, x, y, true) {
                        Some(true)
                    } else if proves_rel(f, cur_rels, y, x, false) {
                        Some(false)
                    } else {
                        None
                    }
                }
                IntCC::Ule => {
                    if proves_rel(f, cur_rels, x, y, false) {
                        Some(true)
                    } else if proves_rel(f, cur_rels, y, x, true) {
                        Some(false)
                    } else {
                        None
                    }
                }
                IntCC::Ugt => {
                    if proves_rel(f, cur_rels, y, x, true) {
                        Some(true)
                    } else if proves_rel(f, cur_rels, x, y, false) {
                        Some(false)
                    } else {
                        None
                    }
                }
                IntCC::Uge => {
                    if proves_rel(f, cur_rels, y, x, false) {
                        Some(true)
                    } else if proves_rel(f, cur_rels, x, y, true) {
                        Some(false)
                    } else {
                        None
                    }
                }
                _ => None,
            };
            if let Some(val) = want {
                let r = f.first_result(ins);
                let Some((ci, cv)) = make_const(f, Type::I8, val as u128) else { continue };
                f.copy_loc(ins, ci);
                f.blocks[b.index()].insts[idx - 1] = ci;
                f.replace_uses(r, cv);
                changed = true;
            }
        }
    }
    if changed {
        f.resolve_all_aliases();
    }
    changed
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

    // Fast path: skip functions with no unsigned branch compare against a constant,
    // or with fewer than 2 constant-RHS unsigned/equality compares (1 guard + 1 to fold).
    let mut any_guard = false;
    let mut cmp_const = 0u32;
    for &b in &f.layout {
        for &i in f.block_insts(b) {
            if let InstData::Icmp {
                cc: IntCC::Ult | IntCC::Ule | IntCC::Ugt | IntCC::Uge | IntCC::Eq | IntCC::Ne,
                args: [a, rhs],
            } = *f.inst(i)
                && (iconst_of(f, a).is_some() || iconst_of(f, rhs).is_some())
            {
                cmp_const += 1;
            }
        }
        if !any_guard
            && let Some(term) = f.terminator(b)
            && let InstData::Brif { then_dest, else_dest, .. } = *f.inst(term)
            && then_dest.block != else_dest.block
            && (extract_uge_edge_fact(f, b, then_dest.block).is_some()
                || extract_uge_edge_fact(f, b, else_dest.block).is_some())
        {
            any_guard = true;
        }
        if any_guard && cmp_const >= 2 {
            break;
        }
    }
    if !any_guard || cmp_const < 2 {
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

/// `v` as a product `x * C` or `x << C` with `C` not zero: `x`, and the
/// largest `x` it does not wrap around for.
fn product(f: &Function, v: Value) -> Option<(Value, u128)> {
    let v = f.resolve(v);
    let ValueDef::Result(i, 0) = f.value_def(v) else { return None };
    let all = f.value_type(v).is_int().then(|| mask(f.value_type(v), u128::MAX))?;
    let (x, most) = match *f.inst(i) {
        InstData::Binary { op: BinaryOp::Ishl, args: [x, k] } => {
            let (_, k) = iconst_of(f, k).filter(|&(_, k)| k < f.value_type(v).bits() as u128)?;
            (x, all >> k)
        }
        InstData::Binary { op: BinaryOp::Imul, args: [x, c] } | InstData::Overflow { op: OverflowOp::Umul, args: [x, c] } => {
            let (x, c) = if iconst_of(f, c).is_some() { (x, c) } else { (c, x) };
            (x, all.checked_div(iconst_of(f, c)?.1)?)
        }
        _ => return None,
    };
    iconst_of(f, x).is_none().then(|| (f.resolve(x), most))
}

/// What the edges of a branch on `cond` prove about the largest value of an
/// operand: the edge (0 for true), the operand and the bound.
fn upper_bound(f: &Function, cond: Value) -> Option<(usize, Value, u128)> {
    let cond = f.resolve(cond);
    let ValueDef::Result(i, r) = f.value_def(cond) else { return None };
    // `x >> s == 0`
    let shifted = |v: Value| match *f.value_inst_data(v)? {
        InstData::Binary { op: BinaryOp::Ushr, args: [x, s] } => {
            let (_, s) = iconst_of(f, s).filter(|&(_, s)| s < f.value_type(v).bits() as u128)?;
            Some((f.resolve(x), (1u128 << s) - 1))
        }
        _ => None,
    };
    match *f.inst(i) {
        InstData::Overflow { op: OverflowOp::Umul, .. } if r == 1 => {
            let (x, most) = product(f, f.first_result(i))?;
            Some((1, x, most))
        }
        InstData::Icmp { cc, args: [x, y] } => {
            let (cc, x, k) = match (iconst_of(f, x), iconst_of(f, y)) {
                (None, Some((_, k))) => (cc, f.resolve(x), k),
                (Some((_, k)), None) => (cc.swap(), f.resolve(y), k),
                _ => return None,
            };
            match cc {
                IntCC::Ult => Some((0, x, k.checked_sub(1)?)),
                IntCC::Uge => Some((1, x, k.checked_sub(1)?)),
                IntCC::Ule => Some((0, x, k)),
                IntCC::Ugt => Some((1, x, k)),
                IntCC::Eq | IntCC::Ne if k == 0 => shifted(x).map(|(x, most)| (usize::from(cc == IntCC::Ne), x, most)),
                _ => None,
            }
        }
        _ => shifted(cond).map(|(x, most)| (1, x, most)),
    }
}

/// Tests of `x * C` against zero, where `x` is known to be small enough,
/// become tests of `x` (see the module's comment).
fn product_run(f: &mut Function) -> bool {
    /// A test: where, of which product, the operand and its largest value.
    type Test = (Block, Inst, Value, Value, u128);
    // The product an instruction tests against zero.
    let tested = |f: &Function, i: Inst| match *f.inst(i) {
        InstData::Brif { cond, .. } => Some(f.resolve(cond)),
        InstData::Icmp { cc: IntCC::Eq | IntCC::Ne, args: [x, y] } if iconst_of(f, y).is_some_and(|(_, k)| k == 0) => Some(f.resolve(x)),
        _ => None,
    };
    let mut tests: SmallVec<[Test; 4]> = SmallVec::new();
    for (b, i) in f.layout_insts() {
        if let Some(v) = tested(f, i)
            && let Some((x, most)) = product(f, v)
        {
            tests.push((b, i, v, x, most));
        }
    }
    if tests.is_empty() {
        return false;
    }
    let mut facts: SmallVec<[(Block, Value, u128); 4]> = SmallVec::new();
    for &b in &f.layout {
        let Some(term) = f.terminator(b) else { continue };
        let InstData::Brif { cond, then_dest, else_dest } = *f.inst(term) else { continue };
        if then_dest.block != else_dest.block
            && let Some((e, x, most)) = upper_bound(f, cond)
            && tests.iter().any(|t| t.3 == x)
        {
            facts.push(([then_dest.block, else_dest.block][e], x, most));
        }
    }
    if facts.is_empty() {
        return false;
    }
    let ana = analyses_dom(f);
    facts.retain(|&mut (b, ..)| ana.cfg.preds(b).len() == 1 && ana.dt().is_reachable(b));
    let mut changed = false;
    for (b, i, v, x, most) in tests {
        if facts.iter().any(|&(t, y, bound)| y == x && bound <= most && ana.dt().dominates(t, b)) {
            resolve_args(f, i);
            match &mut f.insts[i.index()] {
                // (The product may be passed on as well.)
                InstData::Brif { cond, .. } => *cond = x,
                InstData::Icmp { args, .. } => args[0] = x,
                _ => unreachable!("a test of {v:?}"),
            }
            changed = true;
        }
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

mod masks;

fn ult_run(f: &mut Function) -> bool {
    masks::run(f) | reversed_indices(f)
}

/// Order facts: below a branch that proves `i ult n` (single-predecessor
/// target, dominated blocks), a bounds check of the reversed index
/// `(n - 1) - i` against `n` is true (`slice::reverse`, `iter().rev()`
/// indexing): `i < n` means `n >= 1` and `n - 1 - i` in `[0, n - 1]`.
fn reversed_indices(f: &mut Function) -> bool {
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
    let mut counts = Vec::<u8>::new();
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
                // Count edges, not predecessor blocks. Many keys may
                // select the same block, even with different arguments.
                // Clear only the entries touched by this switch.
                counts.resize(f.blocks.len(), 0);
                for &(_, bc) in &sw.cases {
                    let count = &mut counts[bc.block.index()];
                    *count = count.saturating_add(1);
                }
                for &(k, bc) in &sw.cases {
                    let count = std::mem::take(&mut counts[bc.block.index()]);
                    if count == 1 && bc.block != sw.default.block {
                        facts.push((bc.block, arg, None, ty, mask(ty, k as u128)));
                    }
                }
            }
            _ => {}
        }
    }
    let mut changed = guarded_params(f);
    if facts.is_empty() {
        return changed;
    }
    let mut sc = EQ_SCRATCH.try_with(|s| std::mem::take(&mut *s.borrow_mut())).unwrap_or_default();
    use_counts_into(f, &mut sc.uses);
    facts.retain(|&(_, x, cond, ..)| {
        let xr = f.resolve(x);
        sc.uses[xr.index()] > 1 || cond.is_some_and(|c| sc.uses[c.index()] > 1)
    });
    if facts.is_empty() {
        recycle_scratch(sc);
        return changed;
    }
    let ana = crate::util::analyses_dom(f);
    let (cfg, dt) = (&ana.cfg, ana.dt());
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
                        | InstData::ReturnAddress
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
                    crate::util::clone_lists(f, i);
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

/// A test of a block parameter is redundant if every incoming edge
/// already established that its argument was nonzero. A search loop
/// typically has a guard at entry and one on each child pointer.
fn guarded_params(f: &mut Function) -> bool {
    let mut tests: SmallVec<[_; 4]> = SmallVec::new();
    for &b in &f.layout {
        let Some(i) = f.terminator(b) else { continue };
        if let InstData::Brif { cond, .. } = *f.inst(i)
            && let ValueDef::Param(block, n) = f.value_def(f.resolve(cond))
            && Some(block) != f.entry_block()
        {
            tests.push((i, block, n));
        }
    }
    if tests.is_empty() {
        return false;
    }
    let ana = analyses_dom(f);
    let cfg = &ana.cfg;
    let mut folds: SmallVec<[_; 4]> = SmallVec::new();
    for (i, block, index) in tests {
        let preds = cfg.preds(block);
        if preds.is_empty() || preds.len() > 16 || !ana.dt().is_reachable(block) {
            continue;
        }
        let proven = preds.iter().all(|&p| {
            let Some(t) = f.terminator(p) else {
                return false;
            };
            let argument = |d: BlockCall| f.resolve(f.list(d.args)[usize::from(index)]);
            let constant = |v| iconst_of(f, v).is_some_and(|(_, k)| k != 0);
            match *f.inst(t) {
                InstData::Brif {
                    cond,
                    then_dest,
                    else_dest,
                } => {
                    // Both arms can enter this block with different arguments.
                    [(true, then_dest), (false, else_dest)]
                        .iter()
                        .all(|&(yes, dest)| {
                            if dest.block != block {
                                return true;
                            }
                            let v = argument(dest);
                            constant(v) || guards_nonzero(f, cond, yes, v)
                        })
                }
                InstData::Jump { dest } => {
                    let v = argument(dest);
                    if constant(v) {
                        return true;
                    }
                    // LICM can split the true edge with a preheader.
                    let &[before] = cfg.preds(p) else {
                        return false;
                    };
                    let Some(InstData::Brif {
                        cond,
                        then_dest,
                        else_dest,
                    }) = f.terminator(before).map(|t| f.inst(t))
                    else {
                        return false;
                    };
                    then_dest.block != else_dest.block
                        && ana.dt().idom(p) == Some(before)
                        && guards_nonzero(f, *cond, then_dest.block == p, v)
                }
                _ => false,
            }
        });
        if proven && let InstData::Brif { then_dest, .. } = *f.inst(i) {
            folds.push((i, then_dest));
        }
    }
    if folds.is_empty() {
        return false;
    }
    for (i, dest) in folds {
        f.insts[i.index()] = InstData::Jump { dest };
    }
    pipe_fast_mark_cfg_dirty();
    true
}

fn guards_nonzero(f: &Function, cond: Value, yes: bool, v: Value) -> bool {
    if yes && f.resolve(cond) == v {
        return true;
    }
    let Some(&InstData::Icmp { cc, args: [x, y] }) = f.value_inst_data(f.resolve(cond)) else {
        return false;
    };
    matches!((cc, yes), (IntCC::Ne, true) | (IntCC::Eq, false))
        && ((f.resolve(x) == v && iconst_of(f, y).is_some_and(|(_, k)| k == 0))
            || (f.resolve(y) == v && iconst_of(f, x).is_some_and(|(_, k)| k == 0)))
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
                    crate::util::clone_lists(f, i);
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
pub(crate) fn run_ule_and_nowrap(f: &mut Function) -> bool {
    let a = nowrap_add_bound_run(f);
    ule_rel_run(f) | a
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
        // Pool ownership rejects the hand-made sharing (no pass makes it).
        assert!(verify_module(&orig).is_err_and(|e| e.msg.contains("shares")), "pool ownership");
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

    #[test]
    fn wordwise_lcp_nowrap_and_ule_rel_eliminate_wrap_and_redundant_len_checks() {
        // Mirrors `rk-store-api::longest_common_prefix` + `common_prefix_len`
        // (outer loop maintaining `prefix_len <= first_len`, inner 8B loop with
        // `i + 8 <= limit` + wrap check `i > i + 8` + redundant `first_len >= i + 8`,
        // `ctz(xor) >> 3` mismatch return, and byte tail loop).
        let src = r#"
func @wordwise_lcp(i64, i64, i64, i64, i64) -> i64 export {
block0(p0: i64, first_len: i64, p1: i64, p1_len: i64, iters: i64):
  c0 = iconst.i64 0
  c1 = iconst.i64 1
  c3 = iconst.i64 3
  c8 = iconst.i64 8
  jump block1(c0, first_len)
block1(k: i64, cur_len: i64):
  done = icmp eq k, iters
  brif done, block2(cur_len), block3
block2(out_len: i64):
  ok_final = icmp ule out_len, first_len
  brif ok_final, block_ret_ok(out_len), block_ret_bad
block_ret_ok(r: i64):
  return r
block_ret_bad:
  c777 = iconst.i64 777
  return c777
block3:
  k1 = iadd k, c1
  limit = umin cur_len, p1_len
  jump block4(c0)
block4(i: i64):
  i8 = iadd i, c8
  le_lim = icmp uge limit, i8
  brif le_lim, block5, block8(i)
block5:
  wrapped = icmp ugt i, i8
  brif wrapped, block8(i), block6
block6:
  chk_first_w = icmp uge first_len, i8
  brif chk_first_w, block7, block8(i)
block7:
  a_addr = iadd p0, i
  b_addr = iadd p1, i
  wa = load.i64 notrap a_addr
  wb = load.i64 notrap b_addr
  diff = bxor wa, wb
  brif diff, block_ctz, block4(i8)
block_ctz:
  tz = ctz.i64 diff
  bytes = ushr tz, c3
  hit = iadd i, bytes
  brif hit, block1(k1, hit), block2(hit)
block8(j: i64):
  lt_lim = icmp ult j, limit
  brif lt_lim, block9, block12
block9:
  chk_first_b = icmp ult j, first_len
  brif chk_first_b, block10, block12
block10:
  ba_addr = iadd p0, j
  bb_addr = iadd p1, j
  ba = load.i8 notrap aligned ba_addr
  bb = load.i8 notrap aligned bb_addr
  ne = icmp ne ba, bb
  brif ne, block12, block11
block11:
  j1 = iadd j, c1
  jump block8(j1)
block12:
  brif j, block1(k1, j), block2(j)
}
"#;
        let orig = parse_module(src).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("wordwise_lcp").unwrap();
        let cx = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
        assert!(run(m.bodies[id.index()].as_mut().unwrap(), &cx));
        assert!(crate::cfg_simplify::run(m.bodies[id.index()].as_mut().unwrap(), &cx));
        verify_module(&m).unwrap();
        let text = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
        assert!(!text.contains("777"), "final out_len <= first_len check must fold:\n{text}");
        assert!(!text.contains("icmp ugt"), "wrap check i > i + 8 must vanish:\n{text}");
        // Only the preheader `limit >= 8` uge should remain, not `first_len >= i + 8`!
        assert_eq!(text.matches("icmp uge").count(), 1, "redundant first_len >= i + 8 must fold:\n{text}");
        // Only `j < limit` ult should remain, not `j < first_len`!
        assert_eq!(text.matches("icmp ult").count(), 1, "redundant j < first_len must fold:\n{text}");

        // Also test the post-instcombine canonicalized `iadd limit, -8` + `icmp uge lim_m8, i` form!
        let mut m2 = orig.clone();
        {
            let f2 = m2.bodies[id.index()].as_mut().unwrap();
            assert!(nowrap_add_bound_run(f2));
            crate::instcombine::run(f2, &cx);
            assert!(ule_rel_run(f2));
            crate::cfg_simplify::run(f2, &cx);
        }
        verify_module(&m2).unwrap();
        let text2 = forge_ir::print::function_to_string(m2.body(id).unwrap(), Some(&m2.decls));
        assert!(!text2.contains("777"), "canonicalized iadd(-8) form must fold final check:\n{text2}");
        assert!(
            !text2.contains("chk_first_w") && text2.matches("icmp uge").count() <= 2,
            "canonicalized iadd(-8) form must eliminate redundant first_len checks:\n{text2}"
        );

        // Also test `slice::align_to` double-check elimination: `prefix = umin(len, align)`
        // and `mid = (len - prefix) & !7` must fold both `prefix <=u len` and `mid <=u rem`.
        let align_src = r#"
func @align_checks(i64, i64) -> i64 export {
block0(len: i64, align_off: i64):
  mask8 = iconst.i64 -8
  prefix = umin len, align_off
  ok1 = icmp uge len, prefix
  brif ok1, block1, block_trap
block1:
  rem = isub len, prefix
  mid = band rem, mask8
  ok2 = icmp uge rem, mid
  brif ok2, block2, block_trap
block2:
  return mid
block_trap: cold
  trap 1
}
"#;
        let orig_a = parse_module(align_src).unwrap();
        let mut ma = orig_a.clone();
        let ida = ma.decls.func_by_name("align_checks").unwrap();
        {
            let fa = ma.bodies[ida.index()].as_mut().unwrap();
            assert!(ule_rel_run(fa));
            crate::cfg_simplify::run(fa, &cx);
        }
        verify_module(&ma).unwrap();
        let ta = forge_ir::print::function_to_string(ma.body(ida).unwrap(), Some(&ma.decls));
        assert!(!ta.contains("trap"), "both align_to bounds checks must fold away:\n{ta}");
        for &(len, ao) in &[(0u64, 0u64), (7, 3), (48, 5), (4096, 7), (u64::MAX, 4)] {
            let r0 = forge_interp::Interpreter::new(&orig_a)
                .call(ida, &[forge_interp::Val::u64(len), forge_interp::Val::u64(ao)])
                .unwrap();
            let r1 = forge_interp::Interpreter::new(&ma)
                .call(ida, &[forge_interp::Val::u64(len), forge_interp::Val::u64(ao)])
                .unwrap();
            assert_eq!(r0, r1);
        }

        // Interpreter-checked differential test across lengths and mismatch positions.
        for &(la, lb, mm) in &[
            (0usize, 0usize, 0usize),
            (0, 16, 0),
            (7, 7, 3),
            (7, 7, 7),
            (8, 8, 0),
            (8, 8, 7),
            (8, 8, 8),
            (9, 15, 8),
            (16, 16, 12),
            (32, 32, 31),
            (64, 64, 60),
            (64, 40, 40),
        ] {
            let a_buf = vec![b'x'; la.max(1)];
            let mut b_buf = vec![b'x'; lb.max(1)];
            if mm < lb {
                b_buf[mm] = b'y';
            }
            for iters in [0i64, 1, 2] {
                let mut i_orig = forge_interp::Interpreter::new(&orig);
                let pa = i_orig.mem.malloc(a_buf.len() as u64).unwrap();
                let pb = i_orig.mem.malloc(b_buf.len() as u64).unwrap();
                i_orig.mem.slice_mut(pa, a_buf.len() as u64).unwrap().copy_from_slice(&a_buf);
                i_orig.mem.slice_mut(pb, b_buf.len() as u64).unwrap().copy_from_slice(&b_buf);
                let r_orig = i_orig
                    .call(
                        id,
                        &[
                            forge_interp::Val::u64(pa),
                            forge_interp::Val::u64(la as u64),
                            forge_interp::Val::u64(pb),
                            forge_interp::Val::u64(lb as u64),
                            forge_interp::Val::u64(iters as u64),
                        ],
                    )
                    .unwrap();

                let mut i_opt = forge_interp::Interpreter::new(&m);
                let pa2 = i_opt.mem.malloc(a_buf.len() as u64).unwrap();
                let pb2 = i_opt.mem.malloc(b_buf.len() as u64).unwrap();
                i_opt.mem.slice_mut(pa2, a_buf.len() as u64).unwrap().copy_from_slice(&a_buf);
                i_opt.mem.slice_mut(pb2, b_buf.len() as u64).unwrap().copy_from_slice(&b_buf);
                let r_opt = i_opt
                    .call(
                        id,
                        &[
                            forge_interp::Val::u64(pa2),
                            forge_interp::Val::u64(la as u64),
                            forge_interp::Val::u64(pb2),
                            forge_interp::Val::u64(lb as u64),
                            forge_interp::Val::u64(iters as u64),
                        ],
                    )
                    .unwrap();
                assert_eq!(r_orig, r_opt, "mismatch for la={la} lb={lb} mm={mm} iters={iters}");
            }
        }
    }

    #[test]
    fn nowrap_add_bound_and_ule_rel_negative_controls() {
        // 1. Edge cases for `nowrap_add_bound`: `limit < 8` AND `i0 = u64::MAX - 8, limit = u64::MAX`
        //    must agree bit-for-bit with original (testing Lean Counterexamples 3.3 & 3.4).
        let wrap_src = r#"
func @step8(i64, i64) -> i64 export {
block0(i0: i64, limit: i64):
  c8 = iconst.i64 8
  jump block1(i0)
block1(i: i64):
  r = iadd i, c8
  c1 = icmp uge limit, r
  brif c1, block2, block4(i)
block2:
  c2 = icmp ugt i, r
  brif c2, block4(i), block3
block3:
  jump block1(r)
block4(res: i64):
  return res
}
"#;
        let orig = parse_module(wrap_src).unwrap();
        let mut opt = orig.clone();
        let id = opt.decls.func_by_name("step8").unwrap();
        let cx = PassCtx { decls: &opt.decls, level: OptLevel::O3, attrs: None };
        assert!(run(opt.bodies[id.index()].as_mut().unwrap(), &cx));
        verify_module(&opt).unwrap();
        for &(i0, lim) in &[
            (0u64, 0u64),
            (0, 5),
            (0, 7),
            (0, 8),
            (0, 15),
            (0, 16),
            (u64::MAX - 8, u64::MAX),
            (u64::MAX - 7, u64::MAX),
            (u64::MAX, u64::MAX),
            (u64::MAX - 16, u64::MAX - 1),
        ] {
            let args = [forge_interp::Val::i64(i0 as i64), forge_interp::Val::i64(lim as i64)];
            let a = forge_interp::run_outcome(&orig, id, &args, 100);
            let b = forge_interp::run_outcome(&opt, id, &args, 100);
            forge_interp::check_refines(&a, &b).unwrap();
        }

        // 2. Negative control: impure header (has a store) MUST NOT hoist `nowrap_add_bound`.
        let impure_src = r#"
func @impure_hdr(i64, i64, i64) -> i64 export {
block0(ptr: i64, i0: i64, limit: i64):
  c8 = iconst.i64 8
  jump block1(i0)
block1(i: i64):
  store notrap aligned i, ptr
  r = iadd i, c8
  c1 = icmp uge limit, r
  brif c1, block2, block4(i)
block2:
  c2 = icmp ugt i, r
  brif c2, block4(i), block3
block3:
  jump block1(r)
block4(res: i64):
  return res
}
"#;
        let mut imp_m = parse_module(impure_src).unwrap();
        let imp_id = imp_m.decls.func_by_name("impure_hdr").unwrap();
        let cx_imp = PassCtx { decls: &imp_m.decls, level: OptLevel::O3, attrs: None };
        assert!(!nowrap_add_bound_run(imp_m.bodies[imp_id.index()].as_mut().unwrap()));
        let _ = cx_imp;

        // 3. Negative control: signed min `select(a <s b, a, b)` MUST NOT prove `<=u`
        //    (Lean `UleRelProp.signed_min_unsound_counterexample`), and unguarded `ctz(x) >> 3`
        //    without `x != 0` MUST NOT prove `i + (ctz(x) >> 3) <u i + 8`
        //    (Lean `UleRelProp.zero_ctz_shr3_counterexample`).
        let neg_rel_src = r#"
func @neg_rel(i64, i64, i64) -> i8 export {
block0(a: i64, b: i64, x: i64):
  c3 = iconst.i64 3
  c8 = iconst.i64 8
  slt = icmp slt a, b
  smin = select slt, a, b
  bad_ule = icmp ule smin, a
  r = iadd a, c8
  nw = icmp ule a, r
  brif nw, block1, block2(bad_ule)
block1:
  tz = ctz.i64 x
  sh = ushr tz, c3
  cand = iadd a, sh
  bad_lt = icmp ult cand, r
  out = bor bad_ule, bad_lt
  jump block2(out)
block2(res: i8):
  return res
}
"#;
        let mut neg_m = parse_module(neg_rel_src).unwrap();
        let neg_id = neg_m.decls.func_by_name("neg_rel").unwrap();
        assert!(!ule_rel_run(neg_m.bodies[neg_id.index()].as_mut().unwrap()));

        // 4. Negative control: non-inductive loop param (backedge increments unboundedly)
        //    MUST be pruned by GFP and NOT fold `p <=u lim`.
        let non_ind_src = r#"
func @non_ind(i64, i64) -> i8 export {
block0(lim: i64, n: i64):
  c0 = iconst.i64 0
  c1 = iconst.i64 1
  jump block1(c0, lim)
block1(k: i64, p: i64):
  done = icmp eq k, n
  brif done, block3, block2
block2:
  k1 = iadd k, c1
  p1 = iadd p, c1
  jump block1(k1, p1)
block3:
  chk = icmp ule p, lim
  return chk
}
"#;
        let mut ni_m = parse_module(non_ind_src).unwrap();
        let ni_id = ni_m.decls.func_by_name("non_ind").unwrap();
        assert!(!ule_rel_run(ni_m.bodies[ni_id.index()].as_mut().unwrap()));
    }

    #[test]
    fn ule_rel_rejects_loop_varying_header_param_bound_repro1() {
        // P0 Repro 1: `j` is a header param of `block1` (reflexive dominance, NOT strict).
        // `i <u j` gives `i + 1 <=u j` (old `j`), NOT `i + 1 <=u j - 1` (next-iter `j`).
        // With `n = 1`, original returns 0 (`1 <=u 0` is false); buggy reflexive dominance folds to 1.
        let src = r#"
func @repro1(i64) -> i64 export {
block0(n: i64):
  c0 = iconst.i64 0
  c1 = iconst.i64 1
  jump block1(c0, n)
block1(i: i64, j: i64):
  cond = icmp ult i, j
  brif cond, block2, block3
block2:
  i1 = iadd i, c1
  j1 = isub j, c1
  jump block1(i1, j1)
block3:
  res = icmp ule i, j
  out = uext.i64 res
  return out
}
"#;
        let orig = parse_module(src).unwrap();
        let mut opt = orig.clone();
        let id = opt.decls.func_by_name("repro1").unwrap();
        let cx = PassCtx { decls: &opt.decls, level: OptLevel::O3, attrs: None };
        let changed = run(opt.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&opt).unwrap();
        for n in [0u64, 1, 2, 3, 4, 5, 10] {
            let a = forge_interp::Interpreter::new(&orig).call(id, &[forge_interp::Val::u64(n)]).unwrap();
            let b = forge_interp::Interpreter::new(&opt).call(id, &[forge_interp::Val::u64(n)]).unwrap();
            assert_eq!(a, b, "repro1 miscompiled for n={n} (changed={changed}): orig={a:?}, opt={b:?}");
        }
        assert!(!changed, "repro1 must not fold i <=u j for loop-varying header param j");
    }

    #[test]
    fn ule_rel_rejects_loop_varying_header_inst_bound_repro2() {
        // P0 Repro 2: `u = umin(j, 100)` is defined inside header `block1` (reflexive dominance, NOT strict).
        // `j -= 2` shrinks `u` across iterations; with `n = 2`, original returns 0 (`1 <=u 0` is false).
        let src = r#"
func @repro2(i64) -> i64 export {
block0(n: i64):
  c0 = iconst.i64 0
  c1 = iconst.i64 1
  c2 = iconst.i64 2
  c100 = iconst.i64 100
  jump block1(c0, n)
block1(i: i64, j: i64):
  u = umin j, c100
  cond = icmp ult i, u
  brif cond, block2, block3
block2:
  i1 = iadd i, c1
  j1 = isub j, c2
  jump block1(i1, j1)
block3:
  res = icmp ule i, u
  out = uext.i64 res
  return out
}
"#;
        let orig = parse_module(src).unwrap();
        let mut opt = orig.clone();
        let id = opt.decls.func_by_name("repro2").unwrap();
        let cx = PassCtx { decls: &opt.decls, level: OptLevel::O3, attrs: None };
        let changed = run(opt.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&opt).unwrap();
        for n in [0u64, 1, 2, 3, 4, 5, 10, 105] {
            let a = forge_interp::Interpreter::new(&orig).call(id, &[forge_interp::Val::u64(n)]).unwrap();
            let b = forge_interp::Interpreter::new(&opt).call(id, &[forge_interp::Val::u64(n)]).unwrap();
            assert_eq!(a, b, "repro2 miscompiled for n={n} (changed={changed}): orig={a:?}, opt={b:?}");
        }
        assert!(!changed, "repro2 must not fold i <=u u for loop-varying header inst u");
    }

    /// Over random graphs of bounds, minima, steps and loops: a round that
    /// only looks at what lost a candidate finds what a full one does (the
    /// assertion in [`ule_rel_run`]).
    #[test]
    fn ule_later_rounds_match_a_full_one_on_random_bodies() {
        use std::fmt::Write;
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % n as u64) as usize
        };
        let mut changed = 0;
        for _ in 0..12000 {
            // Every block has an earlier one that goes to it; other edges go anywhere.
            let n = 2 + next(6);
            let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
            for b in 1..n {
                let mut p = next(b);
                while succs[p].len() == 2 {
                    p = (p + 1) % b;
                }
                succs[p].push(b);
            }
            for s in &mut succs {
                while s.len() < 2 && next(3) > 0 {
                    s.push(1 + next(n - 1));
                }
            }
            // `doms[b]`: the blocks every path to `b` goes through.
            let mut doms = vec![(1u32 << n) - 1; n];
            doms[0] = 1;
            for _ in 0..n {
                for b in 1..n {
                    let over = (0..n).filter(|&p| succs[p].contains(&b)).fold(u32::MAX, |d, p| d & doms[p]);
                    doms[b] = (over & ((1 << n) - 1)) | 1 << b;
                }
            }
            let params: Vec<usize> = (0..n).map(|b| if b == 0 { 0 } else { next(3) }).collect();
            let mut vals: Vec<Vec<String>> = (0..n).map(|b| (0..params[b]).map(|k| format!("p{b}x{k}")).collect()).collect();
            vals[0] = ["a", "b", "c", "k0", "k1", "k7", "k8", "m8", "nz"].map(String::from).to_vec();
            let mut body = vec![String::new(); n];
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by_key(|&b| doms[b].count_ones());
            for &b in &order {
                let mut conds: Vec<String> = Vec::new();
                for i in 0..next(7) {
                    let seen: Vec<String> = (0..n).filter(|&d| doms[b] >> d & 1 == 1).flat_map(|d| vals[d].iter().cloned()).collect();
                    let any = |next: &mut dyn FnMut(usize) -> usize| {
                        // Mostly what is near: the values of this block and the last ones.
                        let own = &vals[b];
                        if next(2) == 0 && !own.is_empty() { own[next(own.len())].clone() } else { seen[next(seen.len())].clone() }
                    };
                    let (x, y, r) = (any(&mut next), any(&mut next), format!("v{b}x{i}"));
                    let k = ["k1", "k7", "k8", "m8"][next(4)];
                    let cc = ["ult", "ule", "ugt", "uge"][next(4)];
                    let out = &mut body[b];
                    match next(12) {
                        0 => writeln!(out, "  {r} = umin {x}, {y}"),
                        1 => writeln!(out, "  {r} = band {x}, {y}"),
                        2 | 3 => writeln!(out, "  {r} = iadd {x}, {k}"),
                        4 => writeln!(out, "  {r} = isub {x}, {k}"),
                        5 => writeln!(out, "  {r}c = icmp {cc} {x}, {y}\n  {r} = select {r}c, {x}, {y}"),
                        6 => writeln!(out, "  {r}z = ctz.i64 {x}\n  {r}s = ushr {r}z, k3\n  {r} = iadd {y}, {r}s"),
                        _ => {
                            conds.push(r.clone());
                            writeln!(out, "  {r} = icmp {cc} {x}, {y}").unwrap();
                            continue;
                        }
                    }
                    .unwrap();
                    vals[b].push(r);
                }
                let seen: Vec<String> = (0..n).filter(|&d| doms[b] >> d & 1 == 1).flat_map(|d| vals[d].iter().cloned()).collect();
                let edge = |next: &mut dyn FnMut(usize) -> usize, to: usize| {
                    let args: Vec<String> = (0..params[to]).map(|_| seen[next(seen.len())].clone()).collect();
                    if args.is_empty() { format!("block{to}") } else { format!("block{to}({})", args.join(", ")) }
                };
                let out = &mut body[b];
                match succs[b][..] {
                    [] => writeln!(out, "  return a"),
                    [s] => writeln!(out, "  jump {}", edge(&mut next, s)),
                    [s, t] => {
                        let c = conds.last().cloned().unwrap_or_else(|| seen[next(seen.len())].clone());
                        writeln!(out, "  brif {c}, {}, {}", edge(&mut next, s), edge(&mut next, t))
                    }
                    _ => unreachable!(),
                }
                .unwrap();
            }
            let mut src = String::from(
                "func @f(i64, i64, i64) -> i64 export {\nblock0(a: i64, b: i64, c: i64):\n  k0 = iconst.i64 0\n  k1 = iconst.i64 1\n  \
                 k3 = iconst.i64 3\n  k7 = iconst.i64 7\n  k8 = iconst.i64 8\n  m8 = iconst.i64 -8\n  nz = bor a, k1\n",
            );
            for b in 0..n {
                if b > 0 {
                    let list: Vec<String> = (0..params[b]).map(|k| format!("p{b}x{k}: i64")).collect();
                    writeln!(src, "block{b}{}:", if list.is_empty() { String::new() } else { format!("({})", list.join(", ")) }).unwrap();
                }
                src.push_str(&body[b]);
            }
            src.push_str("}\n");
            let m = parse_module(&src).unwrap_or_else(|e| panic!("{e:?}\n{src}"));
            verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{src}"));
            let id = m.decls.func_by_name("f").unwrap();
            let mut m = m;
            changed += usize::from(ule_rel_run(m.bodies[id.index()].as_mut().unwrap()));
        }
        assert!(changed > 1000, "only {changed} bodies changed");
    }

    /// Both arms prove `p < u` on their own, so the facts of the blocks that
    /// meet in `block6` stay the same when the candidate `p <= u` of the
    /// header is dropped: only its dominator's change says to look again.
    #[test]
    fn ule_join_follows_its_dominator() {
        let src = r#"func @f(i64, i64, i64) -> i64 export {
block0(u: i64, c: i64, d: i64):
  jump block1(u)
block1(p: i64):
  m = isub u, d
  brif c, block2, block3
block2:
  a = icmp ult p, u
  brif a, block4, block7
block3:
  b = icmp ult p, u
  brif b, block5, block7
block4:
  jump block6
block5:
  jump block6
block6:
  t = icmp ule p, u
  x = uext.i64 t
  n = iadd p, x
  brif d, block1(n), block7
block7:
  return p
}
"#;
        let mut m = parse_module(src).unwrap();
        let id = m.decls.func_by_name("f").unwrap();
        assert!(!ule_rel_run(m.bodies[id.index()].as_mut().unwrap()));
        verify_module(&m).unwrap();
    }
}
