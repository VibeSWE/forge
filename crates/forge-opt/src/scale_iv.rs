//! Scaled-IV strength reduction for multi-scale indexed loops (x86-64 `i64`).
//!
//! ```text
//!   block3(i: i64):                   block3(j: i64):
//!     off64 = ishl i, 6                 off64 = ishl j, 3    # SIB [base + j*8]
//!     off8  = ishl i, 3       =>        # j directly!        # SIB [base + j*1]
//!     i'    = iadd i, 1                 j'    = iadd j, 8
//!     c     = icmp ult i', 16           c     = icmp ult j', 128
//!     brif c, block3(i'), exit          brif c, block3(j'), exit
//! ```
//!
//! When an innermost counted `i64` loop increments a zero-based IV `i` by `1`
//! and every non-increment, non-compare use of `i` is `ishl(i, k)` with
//! `k >= s` (and at least one address shift has `k > 3` and becomes SIB-encodable
//! `k - s <= 3`), scaling the IV by `2^s` (`s ∈ {1, 2, 3}`) eliminates the
//! explicit shift + copy on every iteration (`xxhash_rust::xxh3::xxh3_64_long_default`).
//!
//! Formally verified in `wave23_backedge_layout_and_scale_iv.lean` §2 (T10–T24),
//! including exact wraparound bounds for every normalized continuation predicate:
//! - `Ult`: `end <= M` (`M = (1 << (64 - s)) - 1`)
//! - `Ule`: `end < M`
//! - `Ne` (testing `i`): `end <= M`
//! - `Ne` (testing `i + 1`): `0 < end <= M`

use forge_ir::*;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::util::{self, iconst_of, incoming_edges, make1, make_const};

#[derive(Clone, Copy, PartialEq, Eq)]
enum CmpKind {
    Cur,
    Inc,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum NormCc {
    Ult,
    Ule,
    Ne,
}

struct ScalePlan {
    preheader: Block,
    header: Block,
    iv: Value,
    inc_inst: Inst,
    inc_const_is_lhs: bool,
    cmp_inst: Inst,
    end_val: Value,
    end_const: Option<u64>,
    end_is_lhs: bool,
    scale: u32,
    shifts: SmallVec<[(Inst, u32); 4]>,
}

/// Normalizes `(cc, ca, cb, cont_on_true)` into **continue when `t norm_cc end_val`**,
/// returning `(norm_cc, cmp_kind, end_val, end_is_lhs)`.
fn normalize_continue_cmp(
    cc: IntCC,
    ca: Value,
    cb: Value,
    cont_on_true: bool,
    iv: Value,
    inc_val: Value,
) -> Option<(NormCc, CmpKind, Value, bool)> {
    let eff = if cont_on_true { cc } else { cc.inverse() };
    let (kind, end_val, end_is_lhs, norm_cc) = if ca == iv || ca == inc_val {
        let kind = if ca == iv { CmpKind::Cur } else { CmpKind::Inc };
        let norm = match eff {
            IntCC::Ult => NormCc::Ult,
            IntCC::Ule => NormCc::Ule,
            IntCC::Ne => NormCc::Ne,
            _ => return None,
        };
        (kind, cb, false, norm)
    } else if cb == iv || cb == inc_val {
        let kind = if cb == iv { CmpKind::Cur } else { CmpKind::Inc };
        let norm = match eff {
            IntCC::Ugt => NormCc::Ult,
            IntCC::Uge => NormCc::Ule,
            IntCC::Ne => NormCc::Ne,
            _ => return None,
        };
        (kind, ca, true, norm)
    } else {
        return None;
    };
    Some((norm_cc, kind, end_val, end_is_lhs))
}

/// Checks whether `end_val` is statically proved to satisfy the exact range
/// certificate for `(norm_cc, cmp_kind, scale)` (Lean T16–T18, T22–T24).
fn proves_end_bound(
    f: &Function,
    end_val: Value,
    norm_cc: NormCc,
    cmp_kind: CmpKind,
    scale: u32,
) -> Option<Option<u64>> {
    debug_assert!((1..=3).contains(&scale));
    let max_m: u64 = (1u64 << (64 - scale)) - 1;
    let strict_lt_m = norm_cc == NormCc::Ule;
    let need_nonzero = norm_cc == NormCc::Ne && cmp_kind == CmpKind::Inc;

    // Certificate 1: literal i64 constant.
    if let Some((ty, c)) = iconst_of(f, end_val) {
        if ty != Type::I64 {
            return None;
        }
        let c = c as u64;
        let upper_ok = if strict_lt_m { c < max_m } else { c <= max_m };
        if upper_ok && (!need_nonzero || c > 0) {
            return Some(Some(c));
        }
        return None;
    }

    // Dynamic certificates below do not prove `end > 0` by themselves.
    if need_nonzero {
        return None;
    }

    let inst_data = f.value_inst_data(end_val)?;
    match *inst_data {
        // Certificate 2: `ushr(x, r)` with effective unmasked `scale <= r < 64`
        // (and `r > scale` for `Ule`, where `2^(64-r) - 1 < 2^(64-scale) - 1`).
        InstData::Binary { op: BinaryOp::Ushr, args: [_, sh] } => {
            let (ty, r) = iconst_of(f, sh)?;
            if ty != Type::I64 {
                return None;
            }
            let r = r as u64;
            let min_r = if strict_lt_m { u64::from(scale) + 1 } else { u64::from(scale) };
            if r >= min_r && r < 64 {
                return Some(None);
            }
            None
        }
        // Certificate 3: `band(x, mask)` with `mask <= M` (or `< M` for `Ule`).
        InstData::Binary { op: BinaryOp::Band, args: [a, b] } => {
            for opnd in [a, b] {
                if let Some((ty, m)) = iconst_of(f, opnd)
                    && ty == Type::I64
                {
                    let m = m as u64;
                    let ok = if strict_lt_m { m < max_m } else { m <= max_m };
                    if ok {
                        return Some(None);
                    }
                }
            }
            None
        }
        _ => None,
    }
}

/// Returns whether value `v` feeds an address calculation (`iadd` chain into a
/// `Load`/`Store` within the loop blocks), matching x86-64 `LeaIndex` folding.
fn feeds_address(f: &Function, loop_blocks: &[Block], root: Value) -> bool {
    let mut work: SmallVec<[Value; 8]> = SmallVec::new();
    work.push(root);
    let mut depth = 0usize;
    while let Some(cur) = work.pop() {
        depth += 1;
        if depth > 16 {
            break;
        }
        for &b in loop_blocks {
            for &i in f.block_insts(b) {
                match *f.inst(i) {
                    InstData::Load { addr, .. } | InstData::Store { addr, .. } => {
                        if f.resolve(addr) == cur {
                            return true;
                        }
                    }
                    InstData::Binary { op: BinaryOp::Iadd, args: [a, b_arg] } => {
                        if (f.resolve(a) == cur || f.resolve(b_arg) == cur)
                            && let Some(res) = f.inst_results(i).next()
                        {
                            work.push(res);
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    false
}

/// AArch64 `[base, idx, LSL #log2B]` folding predicate (Lean Wave 26 T24):
/// `sh == 0` folds for single-use `iadd`, while `sh == log2B` (`1..=4`, i.e.,
/// 2/4/8/16-byte accesses) folds for single- or multi-use `iadd` (`ops.rs:461-665`).
#[inline]
fn aarch64_mem_folds(sh: u32, log2_b: u32, single_addr_use: bool) -> bool {
    (sh == 0 && single_addr_use) || (log2_b > 0 && log2_b <= 4 && sh == log2_b)
}

/// Evaluates whether scaling by `s` yields a strictly positive net in-loop
/// shift/addr-gen reduction on AArch64 with zero per-user regressions
/// (Lean Wave 26 T23–T24, matching `forge-aarch64/src/lower/ops.rs:461-665,1964`).
fn aarch64_scale_saving(
    f: &Function,
    loop_blocks: &[Block],
    iblock: &[Block],
    shifts: &[(Inst, u32)],
    s: u32,
) -> Option<i32> {
    let mut net_saved = 0i32;

    for &(si, k) in shifts {
        let rv = f.inst_results(si).next()?;
        let si_blk = iblock[si.index()];
        let mut rv_uses: SmallVec<[(Block, Inst); 4]> = SmallVec::new();
        for &b in &f.layout {
            for &i in f.block_insts(b) {
                let mut count = 0usize;
                visit_inst_values(f, i, |v, _| {
                    if v == rv {
                        count += 1;
                    }
                });
                for _ in 0..count {
                    rv_uses.push((b, i));
                }
            }
        }
        if rv_uses.is_empty() {
            continue;
        }

        let new_k = k - s;
        // Returns `Some(Ok((old_cost, new_cost)))` when every user of `add_inst` is
        // a same-block zero-offset memory access (checking EVERY consumer independently
        // so mixed-width accesses like `i64` + `i8` cannot hide a fold regression),
        // `Some(Err(()))` if any individual memory consumer regresses, or `None` if
        // `add_inst` is not a pure zero-offset memory address calculation.
        let eval_iadd_mem = |add_blk: Block, add_inst: Inst| -> Option<Result<(u32, u32), ()>> {
            let InstData::Binary { op: BinaryOp::Iadd, args: [a, b_arg] } = *f.inst(add_inst) else {
                return None;
            };
            let other = if f.resolve(a) == rv { f.resolve(b_arg) } else { f.resolve(a) };
            if other == rv || iconst_of(f, other).is_some() {
                return None;
            }
            let addr = f.inst_results(add_inst).next()?;
            let mut addr_uses: SmallVec<[(Block, Inst); 4]> = SmallVec::new();
            for &b in &f.layout {
                for &i in f.block_insts(b) {
                    let mut count = 0usize;
                    visit_inst_values(f, i, |v, _| {
                        if v == addr {
                            count += 1;
                        }
                    });
                    for _ in 0..count {
                        addr_uses.push((b, i));
                    }
                }
            }
            if addr_uses.is_empty() {
                return None;
            }
            let single = addr_uses.len() == 1;
            let mut all_foldable = true;
            let mut any_old_unfolded = false;
            let mut any_new_unfolded = false;
            for &(ub, ui) in &addr_uses {
                if ub != add_blk || !loop_blocks.contains(&ub) {
                    all_foldable = false;
                    continue;
                }
                let access_bytes = match *f.inst(ui) {
                    InstData::Load { ty, addr: a_op, offset, .. } if offset == 0 && f.resolve(a_op) == addr => ty.bytes(),
                    InstData::Store { value, addr: a_op, offset, .. }
                        if offset == 0 && f.resolve(a_op) == addr && f.resolve(value) != addr =>
                    {
                        f.value_type(value).bytes()
                    }
                    _ => {
                        all_foldable = false;
                        continue;
                    }
                };
                if !access_bytes.is_power_of_two() || access_bytes > 16 {
                    all_foldable = false;
                    continue;
                }
                let log2_b = access_bytes.trailing_zeros();
                let o = u32::from(!aarch64_mem_folds(k, log2_b, single));
                let n = u32::from(!aarch64_mem_folds(new_k, log2_b, single));
                if n > o {
                    return Some(Err(()));
                }
                any_old_unfolded |= o != 0;
                any_new_unfolded |= n != 0;
            }
            if all_foldable {
                Some(Ok((u32::from(any_old_unfolded), u32::from(any_new_unfolded))))
            } else {
                None
            }
        };

        let (old_cost, new_cost) = if rv_uses.len() == 1 && rv_uses[0].0 == si_blk && loop_blocks.contains(&si_blk) {
            let (ub, ui) = rv_uses[0];
            if let Some(res) = eval_iadd_mem(ub, ui) {
                match res {
                    Ok(pair) => pair,
                    Err(()) => return None,
                }
            } else {
                // Single-use same-block `Iadd`/`Isub`/`Band`/`Bor`/`Bxor` absorbs any shift
                // into AArch64 `AluRRRShift` (`ops.rs:1964`): 0 shift cost before and after.
                let absorbed = matches!(
                    *f.inst(ui),
                    InstData::Binary {
                        op: BinaryOp::Iadd | BinaryOp::Isub | BinaryOp::Band | BinaryOp::Bor | BinaryOp::Bxor,
                        ..
                    }
                );
                if absorbed {
                    (0, 0)
                } else {
                    (1, u32::from(new_k != 0))
                }
            }
        } else {
            // Shared shift: check EVERY memory consumer individually for fold
            // regressions first (P1-3 / Lean T23 `h_no_reg`), so a shared `k=3`
            // shift feeding both an `i64` load and an `i8` load cannot conceal
            // the `i64` fold regression when `new_k = 2`.
            let mut all_mem = true;
            let mut any_old_explicit = false;
            let mut any_new_explicit = false;
            for &(ub, ui) in &rv_uses {
                if let Some(res) = eval_iadd_mem(ub, ui) {
                    let Ok((o, n)) = res else { return None };
                    if n > o {
                        return None;
                    }
                    any_old_explicit |= o != 0;
                    any_new_explicit |= n != 0;
                } else {
                    all_mem = false;
                }
            }
            if all_mem {
                (u32::from(any_old_explicit), u32::from(any_new_explicit))
            } else {
                (1, u32::from(new_k != 0))
            }
        };

        // Strict no-regression guard (Lean T23 `h_no_reg`).
        if new_cost > old_cost {
            return None;
        }
        net_saved += (old_cost as i32) - (new_cost as i32);
    }

    (net_saved > 0).then_some(net_saved)
}

/// Visits every value operand read by instruction `i`: first all operands via
/// `f.for_each_arg(i, ...)` with `None`, and additionally every block-call edge
/// argument via `f.for_each_dest(i, ...)` with `Some((dest.block, idx))`.
fn visit_inst_values(f: &Function, i: Inst, mut cb: impl FnMut(Value, Option<(Block, usize)>)) {
    f.for_each_arg(i, |v| cb(f.resolve(v), None));
    f.for_each_dest(i, |bc| {
        for (idx, &v) in f.list(bc.args).iter().enumerate() {
            cb(f.resolve(v), Some((bc.block, idx)));
        }
    });
}

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    let is_x86 = cx.decls.x86_64;
    let is_a64 = cx.decls.aarch64 && !is_x86;
    if (!is_x86 && !is_a64) || f.ptr_32 || f.opt_size != OptSize::None || f.layout.len() < 2 {
        return false;
    }

    let ana = util::analyses_loops(f);
    let (dt, li) = (ana.dt(), ana.li());
    if li.loops.is_empty() {
        return false;
    }

    let num_loops = li.loops.len();
    let mut has_child = vec![false; num_loops];
    for lp in &li.loops {
        if let Some(p) = lp.parent {
            has_child[p as usize] = true;
        }
    }

    let mut iblock = vec![Block::INVALID; f.insts.len()];
    for &b in &f.layout {
        for &i in f.block_insts(b) {
            iblock[i.index()] = b;
        }
    }
    let inc = incoming_edges(f);

    let mut plans: Vec<ScalePlan> = Vec::new();
    let mut used_headers: SmallVec<[Block; 8]> = SmallVec::new();

    for (l_idx, lp) in li.loops.iter().enumerate() {
        if has_child[l_idx] {
            continue;
        }
        let header = lp.header;
        if used_headers.contains(&header) || f.blocks[header.index()].cold {
            continue;
        }
        if lp.blocks.len() > 2 {
            continue;
        }
        let in_loop = |b: Block| lp.blocks.contains(&b);

        // Require exactly 2 incoming edges to header: 1 preheader (outside) and 1 latch (inside).
        let h_edges = &inc[header.index()];
        if h_edges.len() != 2 {
            continue;
        }
        let mut pre_edge = None;
        let mut latch_edge = None;
        for &(term, eidx) in h_edges {
            let src = iblock[term.index()];
            if !src.is_valid() {
                continue;
            }
            if in_loop(src) {
                latch_edge = Some((src, term, eidx));
            } else {
                pre_edge = Some((src, term, eidx));
            }
        }
        let (Some((preheader, pre_term, pre_eidx)), Some((latch, latch_term, latch_eidx))) = (pre_edge, latch_edge)
        else {
            continue;
        };
        if !dt.dominates(preheader, header) {
            continue;
        }

        // Identify the loop's single exit-control `Brif` (`cond`, `cont_on_true`):
        // - Shape A (1-block self-latch): `header == latch`, `Brif` in `header` with one arm to `header`.
        // - Shape B (2-block header-tested): `header != latch`, `Brif` in `header` with one arm to `latch`
        //   and the other outside the loop; `latch` ends in `Jump` to `header`.
        // - Shape C (2-block bottom-tested, pre-cfg_simplify rotated loop): `header != latch`,
        //   `header` ends in `Jump` to `latch` (0 args), `latch` ends in `Brif` with one arm to `header`
        //   and the other outside the loop.
        let (brif_inst, cond_val, cont_on_true) = if lp.blocks.len() == 1 {
            if latch != header {
                continue;
            }
            let InstData::Brif { cond, then_dest, else_dest } = *f.inst(latch_term) else {
                continue;
            };
            if then_dest.block == header && !in_loop(else_dest.block) {
                (latch_term, f.resolve(cond), true)
            } else if else_dest.block == header && !in_loop(then_dest.block) {
                (latch_term, f.resolve(cond), false)
            } else {
                continue;
            }
        } else {
            if latch == header {
                continue;
            }
            let Some(h_term) = f.terminator(header) else { continue };
            match (*f.inst(h_term), *f.inst(latch_term)) {
                (InstData::Brif { cond, then_dest, else_dest }, InstData::Jump { .. }) => {
                    if then_dest.block == latch && !in_loop(else_dest.block) {
                        (h_term, f.resolve(cond), true)
                    } else if else_dest.block == latch && !in_loop(then_dest.block) {
                        (h_term, f.resolve(cond), false)
                    } else {
                        continue;
                    }
                }
                (InstData::Jump { dest }, InstData::Brif { cond, then_dest, else_dest })
                    if dest.block == latch && f.list(dest.args).is_empty() =>
                {
                    if then_dest.block == header && !in_loop(else_dest.block) {
                        (latch_term, f.resolve(cond), true)
                    } else if else_dest.block == header && !in_loop(then_dest.block) {
                        (latch_term, f.resolve(cond), false)
                    } else {
                        continue;
                    }
                }
                _ => continue,
            }
        };

        // `cond_val` must be an in-loop `Icmp` used solely by `brif_inst`.
        let ValueDef::Result(cmp_inst, _) = f.value_def(cond_val) else {
            continue;
        };
        if !in_loop(iblock[cmp_inst.index()]) {
            continue;
        }
        let InstData::Icmp { cc, args: [ca_raw, cb_raw] } = *f.inst(cmp_inst) else {
            continue;
        };
        let (ca, cb) = (f.resolve(ca_raw), f.resolve(cb_raw));

        // Ensure `cond_val` is used ONLY by `brif_inst` across the entire function.
        let mut cond_uses = 0u32;
        for &b in &f.layout {
            for &i in f.block_insts(b) {
                f.for_each_arg(i, |v| {
                    if f.resolve(v) == cond_val {
                        cond_uses += 1;
                    }
                });
            }
        }
        if cond_uses != 1 {
            continue;
        }

        let pre_bc = util::edge(f, pre_term, pre_eidx as usize);
        let latch_bc = util::edge(f, latch_term, latch_eidx as usize);
        let params: SmallVec<[Value; 8]> = SmallVec::from_slice(f.block_params(header));

        for (pi, &iv) in params.iter().enumerate() {
            if f.value_type(iv) != Type::I64 {
                continue;
            }
            // Start value must be 0.
            let pre_arg = f.resolve(f.list(pre_bc.args)[pi]);
            if !iconst_of(f, pre_arg).is_some_and(|(ty, c)| ty == Type::I64 && c == 0) {
                continue;
            }
            // Latch argument must be an in-loop `iadd iv, 1` (or `iadd 1, iv`).
            let inc_val = f.resolve(f.list(latch_bc.args)[pi]);
            let ValueDef::Result(inc_inst, _) = f.value_def(inc_val) else {
                continue;
            };
            if !in_loop(iblock[inc_inst.index()]) {
                continue;
            }
            let InstData::Binary { op: BinaryOp::Iadd, args: [ia_raw, ib_raw] } = *f.inst(inc_inst) else {
                continue;
            };
            let (ia, ib) = (f.resolve(ia_raw), f.resolve(ib_raw));
            let inc_const_is_lhs = if ia == iv && iconst_of(f, ib).is_some_and(|(ty, c)| ty == Type::I64 && c == 1) {
                false
            } else if ib == iv && iconst_of(f, ia).is_some_and(|(ty, c)| ty == Type::I64 && c == 1) {
                true
            } else {
                continue;
            };

            // Normalize the exit comparison.
            let Some((norm_cc, cmp_kind, end_val, end_is_lhs)) =
                normalize_continue_cmp(cc, ca, cb, cont_on_true, iv, inc_val)
            else {
                continue;
            };
            if f.value_type(end_val) != Type::I64 {
                continue;
            }
            // `end_val` must either be an in-loop literal constant or a value dominating `preheader`
            // (and if defined in `preheader` itself, strictly before `end_insert_pos(preheader)` so
            // `scaled_end` can safely be inserted before any invoking call).
            let end_is_const = iconst_of(f, end_val).is_some();
            if !end_is_const {
                let (end_def_block, end_def_inst) = match f.value_def(end_val) {
                    ValueDef::Param(b, _) => (b, None),
                    ValueDef::Result(ei, _) => (iblock[ei.index()], Some(ei)),
                    ValueDef::Alias(_) => continue,
                };
                if !end_def_block.is_valid() || in_loop(end_def_block) || !dt.dominates(end_def_block, preheader) {
                    continue;
                }
                if end_def_block == preheader
                    && let Some(ei) = end_def_inst
                {
                    let insert_at = f.end_insert_pos(preheader);
                    let Some(epos) = f.block_insts(preheader).iter().position(|&x| x == ei) else {
                        continue;
                    };
                    if epos >= insert_at {
                        continue;
                    }
                }
            }

            // Complete-use accounting across the ENTIRE function for `iv` and `inc_val`.
            let mut valid = true;
            let mut shifts: SmallVec<[(Inst, u32); 4]> = SmallVec::new();
            let mut inc_latch_edges = 0u32;
            'scan: for &b in &f.layout {
                for &i in f.block_insts(b) {
                    let mut saw_iv_non_edge = 0u32;
                    let mut saw_inc_non_edge = 0u32;
                    visit_inst_values(f, i, |v, edge_opt| {
                        if !valid {
                            return;
                        }
                        if v == iv {
                            if edge_opt.is_some() {
                                valid = false;
                            } else {
                                saw_iv_non_edge += 1;
                            }
                        } else if v == inc_val {
                            if let Some((tgt, idx)) = edge_opt {
                                if i == latch_term && tgt == header && idx == pi {
                                    inc_latch_edges += 1;
                                } else {
                                    valid = false;
                                }
                            } else {
                                saw_inc_non_edge += 1;
                            }
                        }
                    });
                    if !valid {
                        break 'scan;
                    }
                    // Note: `for_each_value` also visits edge arguments on terminators, so
                    // subtract any validated latch edge count when checking `saw_inc_non_edge`.
                    if i == latch_term && inc_latch_edges > 0 {
                        // Each latch edge use appeared once in `for_each_value` too.
                        if saw_inc_non_edge >= inc_latch_edges {
                            saw_inc_non_edge -= inc_latch_edges;
                        } else {
                            valid = false;
                            break 'scan;
                        }
                    }
                    if saw_inc_non_edge > 0 {
                        if i == cmp_inst && cmp_kind == CmpKind::Inc && saw_inc_non_edge == 1 {
                            // Allowed: single compare operand.
                        } else {
                            valid = false;
                            break 'scan;
                        }
                    }
                    if saw_iv_non_edge > 0 {
                        if !in_loop(b) {
                            valid = false;
                            break 'scan;
                        }
                        if i == inc_inst && saw_iv_non_edge == 1 {
                            // Allowed: the `+ 1` recurrence.
                        } else if i == cmp_inst && cmp_kind == CmpKind::Cur && saw_iv_non_edge == 1 {
                            // Allowed: the loop compare.
                        } else if let InstData::Binary { op: BinaryOp::Ishl, args: [lhs, rhs] } = *f.inst(i)
                            && saw_iv_non_edge == 1
                            && f.resolve(lhs) == iv
                            && let Some((ty, k)) = iconst_of(f, rhs)
                            && ty == Type::I64
                            && (1..64).contains(&k)
                        {
                            shifts.push((i, k as u32));
                        } else {
                            valid = false;
                            break 'scan;
                        }
                    }
                }
            }
            if !valid || inc_latch_edges != 1 || shifts.is_empty() {
                continue;
            }

            let min_k = shifts.iter().map(|&(_, k)| k).min().unwrap();
            let max_s = min_k.min(3);
            if max_s == 0 {
                continue;
            }
            let chosen: Option<(u32, Option<u64>)> = if is_x86 {
                // x86-64: pick `s = min(min_k, 3)`. Require at least one shift `k > 3`
                // whose reduced shift `k - s <= 3` fits SIB addressing and feeds an
                // in-loop address calculation.
                let scale = max_s;
                let profitable = shifts.iter().any(|&(si, k)| {
                    k > 3
                        && k - scale <= 3
                        && f.inst_results(si).next().is_some_and(|rv| feeds_address(f, &lp.blocks, rv))
                });
                if profitable {
                    proves_end_bound(f, end_val, norm_cc, cmp_kind, scale).map(|ec| (scale, ec))
                } else {
                    None
                }
            } else {
                // AArch64 (Wave 26.3b): enumerate `s in 1..=min(3, min_k)` using the
                // exact `[base, idx, LSL #log2(B)]` + shifted-`add` cost model (Lean T23–T24).
                let mut best: Option<(i32, u32, Option<u64>)> = None;
                for s in 1..=max_s {
                    let Some(saving) = aarch64_scale_saving(f, &lp.blocks, &iblock, &shifts, s) else {
                        continue;
                    };
                    let Some(ec) = proves_end_bound(f, end_val, norm_cc, cmp_kind, s) else {
                        continue;
                    };
                    if best.is_none_or(|(bs, bscale, _)| saving > bs || (saving == bs && s > bscale)) {
                        best = Some((saving, s, ec));
                    }
                }
                best.map(|(_, s, ec)| (s, ec))
            };
            let Some((scale, end_const)) = chosen else {
                continue;
            };

            // Note: ensure `brif_inst` is not invalidated; one scaled IV per header per run.
            let _ = brif_inst;
            plans.push(ScalePlan {
                preheader,
                header,
                iv,
                inc_inst,
                inc_const_is_lhs,
                cmp_inst,
                end_val,
                end_const,
                end_is_lhs,
                scale,
                shifts,
            });
            used_headers.push(header);
            break;
        }
    }

    drop(ana);
    if plans.is_empty() {
        return false;
    }

    let mut need_resolve = false;
    for p in plans {
        // 1. Insert fresh step constant `(1 << scale)` before `inc_inst` (never mutate shared `1`).
        let step_bits = 1u128 << p.scale;
        let (step_i, step_v) = make_const(f, Type::I64, step_bits).unwrap();
        f.copy_loc(p.inc_inst, step_i);
        let inc_blk = iblock[p.inc_inst.index()];
        let inc_pos = f.blocks[inc_blk.index()].insts.iter().position(|&x| x == p.inc_inst).unwrap();
        f.blocks[inc_blk.index()].insts.insert(inc_pos, step_i);
        if let InstData::Binary { args, .. } = f.inst_mut(p.inc_inst) {
            if p.inc_const_is_lhs {
                args[0] = step_v;
            } else {
                args[1] = step_v;
            }
        }

        // 2. Materialize scaled end bound without mutating any shared constant or bound.
        let scaled_end = if let Some(c) = p.end_const {
            let (ec_i, ec_v) = make_const(f, Type::I64, u128::from(c << p.scale)).unwrap();
            f.copy_loc(p.cmp_inst, ec_i);
            let cmp_blk = iblock[p.cmp_inst.index()];
            let cmp_pos = f.blocks[cmp_blk.index()].insts.iter().position(|&x| x == p.cmp_inst).unwrap();
            f.blocks[cmp_blk.index()].insts.insert(cmp_pos, ec_i);
            ec_v
        } else {
            let (sh_i, sh_v) = make_const(f, Type::I64, u128::from(p.scale)).unwrap();
            let (se_i, se_v) = make1(f, InstData::Binary { op: BinaryOp::Ishl, args: [p.end_val, sh_v] }, Type::I64);
            let at = f.end_insert_pos(p.preheader);
            let anchor = f.block_insts(p.preheader)[at];
            f.copy_loc(anchor, sh_i);
            f.copy_loc(anchor, se_i);
            f.blocks[p.preheader.index()].insts.splice(at..at, [sh_i, se_i]);
            se_v
        };
        if let InstData::Icmp { args, .. } = f.inst_mut(p.cmp_inst) {
            if p.end_is_lhs {
                args[0] = scaled_end;
            } else {
                args[1] = scaled_end;
            }
        }

        // 3. Rewrite every `ishl iv, k` use to `iv` (if `k == scale`) or `ishl iv, (k - scale)`.
        for (shl_inst, k) in p.shifts {
            if k == p.scale {
                let res = f.inst_results(shl_inst).next();
                if let Some(res) = res {
                    f.replace_uses(res, p.iv);
                    need_resolve = true;
                }
            } else {
                let (rem_i, rem_v) = make_const(f, Type::I64, u128::from(k - p.scale)).unwrap();
                f.copy_loc(shl_inst, rem_i);
                let sb = iblock[shl_inst.index()];
                let spos = f.blocks[sb.index()].insts.iter().position(|&x| x == shl_inst).unwrap();
                f.blocks[sb.index()].insts.insert(spos, rem_i);
                if let InstData::Binary { args, .. } = f.inst_mut(shl_inst) {
                    args[1] = rem_v;
                }
            }
        }
        let _ = p.header;
    }

    if need_resolve {
        util::resolve_aliases(f);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_ir::parse::parse_module;
    use forge_ir::verify::verify_module;

    fn run_x86(src: &str) -> (Module, bool) {
        let mut m = parse_module(src).unwrap();
        m.decls.x86_64 = true;
        let id = m.decls.func_by_name("f").unwrap();
        let changed = {
            let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
            let f = m.bodies[id.index()].as_mut().unwrap();
            run(f, &cx)
        };
        verify_module(&m).unwrap();
        (m, changed)
    }

    fn dump_f(m: &Module) -> String {
        let id = m.decls.func_by_name("f").unwrap();
        let f = m.bodies[id.index()].as_ref().unwrap();
        let mut s = String::new();
        forge_ir::print::write_function(&mut s, f, Some(&m.decls), Some(id)).unwrap();
        s
    }

    #[test]
    fn wave23_scales_xxh3_self_latching_loop() {
        let src = r#"
func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  v3 = iconst.i64 1
  v4 = iconst.i64 3
  v5 = iconst.i64 6
  jump block1(v2, v2)
block1(v6: i64, v7: i64):
  v8 = ishl v6, v5
  v9 = iadd v0, v8
  v10 = ishl v6, v4
  v11 = iadd v1, v10
  v12 = load.i64 notrap v9
  v13 = load.i64 notrap v11
  v14 = iadd v12, v13
  v15 = iadd v7, v14
  v16 = iadd v3, v6
  v17 = iconst.i64 16
  v18 = icmp ult v16, v17
  brif v18, block1(v16, v15), block2
block2:
  return v15
}
"#;
        let (m, changed) = run_x86(src);
        assert!(changed);
        let printed = dump_f(&m);
        assert!(printed.contains("iconst.i64 8"), "expected step 8:\n{printed}");
        assert!(printed.contains("iconst.i64 128"), "expected bound 128:\n{printed}");
        // `v10 = ishl v6, 3` is replaced directly by `v6` in `iadd v1, v6`.
        assert!(printed.contains("iadd v1, v6"), "expected unshifted secret idx:\n{printed}");
    }

    #[test]
    fn wave23_scales_xxh3_two_block_bottom_tested_rotated_loop() {
        let src = r#"
func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  v3 = iconst.i64 1
  v4 = iconst.i64 3
  v5 = iconst.i64 6
  jump block1(v2, v2)
block1(v6: i64, v7: i64):
  jump block2
block2:
  v8 = ishl v6, v5
  v9 = iadd v0, v8
  v10 = ishl v6, v4
  v11 = iadd v1, v10
  v12 = load.i64 notrap v9
  v13 = load.i64 notrap v11
  v14 = iadd v12, v13
  v15 = iadd v7, v14
  v16 = iadd v3, v6
  v17 = iconst.i64 16
  v18 = icmp ult v16, v17
  brif v18, block1(v16, v15), block3
block3:
  return v15
}
"#;
        let (m, changed) = run_x86(src);
        assert!(changed);
        let printed = dump_f(&m);
        assert!(printed.contains("iconst.i64 8"), "expected step 8:\n{printed}");
        assert!(printed.contains("iconst.i64 128"), "expected bound 128:\n{printed}");
        assert!(printed.contains("iadd v1, v6"), "expected unshifted secret idx:\n{printed}");
    }

    #[test]
    fn wave23_scales_xxh3_two_block_ushr_loop() {
        let src = r#"
func @f(i64, i64, i64) -> i64 export {
block0(v0: i64, v1: i64, v2: i64):
  v3 = iconst.i64 0
  v4 = iconst.i64 1
  v5 = iconst.i64 3
  v6 = iconst.i64 6
  v7 = ushr v2, v6
  jump block1(v3, v3)
block1(v8: i64, v9: i64):
  v10 = icmp ugt v7, v8
  brif v10, block2, block3
block2:
  v11 = ishl v8, v6
  v12 = iadd v0, v11
  v13 = ishl v8, v5
  v14 = iadd v1, v13
  v15 = load.i64 notrap v12
  v16 = load.i64 notrap v14
  v17 = iadd v15, v16
  v18 = iadd v9, v17
  v19 = iadd v4, v8
  jump block1(v19, v18)
block3:
  return v9
}
"#;
        let (m, changed) = run_x86(src);
        assert!(changed);
        let printed = dump_f(&m);
        assert!(printed.contains("iconst.i64 8"), "expected step 8:\n{printed}");
        assert!(printed.contains("ishl v7,"), "expected preheader scaled bound:\n{printed}");
        assert!(printed.contains("iadd v1, v8"), "expected unshifted secret idx:\n{printed}");
    }

    #[test]
    fn wave23_rejects_post_inc_ne_zero_ule_max_and_masked_ushr() {
        // Negative 1: post-inc `Ne` with `end = 0` (256 vs 32 wraparound counterexample).
        let ne_zero = r#"
func @f(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 0
  v2 = iconst.i64 1
  v3 = iconst.i64 6
  jump block1(v1, v1)
block1(v4: i64, v5: i64):
  v6 = ishl v4, v3
  v7 = iadd v0, v6
  v8 = load.i64 notrap v7
  v9 = iadd v5, v8
  v10 = iadd v4, v2
  v11 = icmp ne v10, v1
  brif v11, block1(v10, v9), block2
block2:
  return v9
}
"#;
        assert!(!run_x86(ne_zero).1);

        // Negative 2: `Ule` with `end = maxUnscaled64(3) = (1 << 61) - 1` (wraps on terminal inc!).
        let ule_max = r#"
func @f(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 0
  v2 = iconst.i64 1
  v3 = iconst.i64 6
  v4 = iconst.i64 2305843009213693951
  jump block1(v1, v1)
block1(v5: i64, v6: i64):
  v7 = ishl v5, v3
  v8 = iadd v0, v7
  v9 = load.i64 notrap v8
  v10 = iadd v6, v9
  v11 = iadd v5, v2
  v12 = icmp ule v11, v4
  brif v12, block1(v11, v10), block2
block2:
  return v10
}
"#;
        assert!(!run_x86(ule_max).1);

        // Negative 3: `ushr(x, 64)` masks to 0 in hardware and proves no bound!
        let masked_ushr = r#"
func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  v3 = iconst.i64 1
  v4 = iconst.i64 6
  v5 = iconst.i64 64
  v6 = ushr v1, v5
  jump block1(v2, v2)
block1(v7: i64, v8: i64):
  v9 = icmp ult v7, v6
  brif v9, block2, block3
block2:
  v10 = ishl v7, v4
  v11 = iadd v0, v10
  v12 = load.i64 notrap v11
  v13 = iadd v8, v12
  v14 = iadd v7, v3
  jump block1(v14, v13)
block3:
  return v8
}
"#;
        assert!(!run_x86(masked_ushr).1);

        // Negative 4: external use of IV after loop must be rejected.
        let ext_use = r#"
func @f(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 0
  v2 = iconst.i64 1
  v3 = iconst.i64 6
  v4 = iconst.i64 16
  jump block1(v1, v1)
block1(v5: i64, v6: i64):
  v7 = ishl v5, v3
  v8 = iadd v0, v7
  v9 = load.i64 notrap v8
  v10 = iadd v6, v9
  v11 = iadd v5, v2
  v12 = icmp ult v11, v4
  brif v12, block1(v11, v10), block2
block2:
  v13 = iadd v10, v5
  return v13
}
"#;
        assert!(!run_x86(ext_use).1);
    }

    #[test]
    fn wave23_handles_invoke_preheader_normal_and_unwind_entries_safely() {
        // Unwind-entered loop whose preheader ends in `call @g; invoke normal, unwind block1(0, 0)`.
        // `scaled_end` must be inserted BEFORE `call @g` (`end_insert_pos`), preserving adjacency
        // and dominance even after `split_invoke_tails`.
        let unwind_src = r#"
unwind
func @g() local {
block0:
  return
}
func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  v3 = iconst.i64 1
  v4 = iconst.i64 6
  v5 = ushr v1, v4
  call @g()
  invoke block3, unwind block1(v2, v2)
block1(v6: i64, v7: i64):
  v8 = icmp ult v6, v5
  brif v8, block2, block3
block2:
  v9 = ishl v6, v4
  v10 = iadd v0, v9
  v11 = load.i64 notrap v10
  v12 = iadd v7, v11
  v13 = iadd v6, v3
  jump block1(v13, v12)
block3:
  return v2
}
"#;
        let (mut m, changed) = run_x86(unwind_src);
        assert!(changed);
        let id = m.decls.func_by_name("f").unwrap();
        forge_ir::unwind::split_invoke_tails(m.bodies[id.index()].as_mut().unwrap());
        verify_module(&m).unwrap();

        // Normal-edge invoke entry with dynamic `band` bound.
        let normal_src = r#"
unwind
func @g() local {
block0:
  return
}
func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  v3 = iconst.i64 1
  v4 = iconst.i64 6
  v5 = iconst.i64 255
  v6 = band v1, v5
  call @g()
  invoke block1(v2, v2), unwind block3
block1(v7: i64, v8: i64):
  v9 = icmp ule v7, v6
  brif v9, block2, block3
block2:
  v10 = ishl v7, v4
  v11 = iadd v0, v10
  v12 = load.i64 notrap v11
  v13 = iadd v8, v12
  v14 = iadd v7, v3
  jump block1(v14, v13)
block3:
  return v2
}
"#;
        let (mut m2, changed2) = run_x86(normal_src);
        assert!(changed2);
        let id2 = m2.decls.func_by_name("f").unwrap();
        forge_ir::unwind::split_invoke_tails(m2.bodies[id2.index()].as_mut().unwrap());
        verify_module(&m2).unwrap();
    }

    #[test]
    fn wave23_positive_ne_and_ule_bounds_and_duplicate_edge_rejection() {
        // Positive post-inc `Ne` with `0 < end <= M` (`end = 16`).
        let ne_pos = r#"
func @f(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 0
  v2 = iconst.i64 1
  v3 = iconst.i64 6
  v4 = iconst.i64 16
  jump block1(v1, v1)
block1(v5: i64, v6: i64):
  v7 = ishl v5, v3
  v8 = iadd v0, v7
  v9 = load.i64 notrap v8
  v10 = iadd v6, v9
  v11 = iadd v5, v2
  v12 = icmp ne v11, v4
  brif v12, block1(v11, v10), block2
block2:
  return v10
}
"#;
        let (m, changed) = run_x86(ne_pos);
        assert!(changed);
        assert!(dump_f(&m).contains("iconst.i64 128"));

        // Negative: duplicate edge passing `inc` to two different params must be rejected.
        let dup_edge = r#"
func @f(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 0
  v2 = iconst.i64 1
  v3 = iconst.i64 6
  v4 = iconst.i64 16
  jump block1(v1, v1)
block1(v5: i64, v6: i64):
  v7 = ishl v5, v3
  v8 = iadd v0, v7
  v9 = load.i64 notrap v8
  v10 = iadd v6, v9
  v11 = iadd v5, v2
  v12 = icmp ult v11, v4
  brif v12, block1(v11, v11), block2
block2:
  return v10
}
"#;
        assert!(!run_x86(dup_edge).1);
    }

    fn run_a64(src: &str) -> (Module, bool) {
        let mut m = parse_module(src).unwrap();
        m.decls.x86_64 = false;
        m.decls.aarch64 = true;
        let id = m.decls.func_by_name("f").unwrap();
        let changed = {
            let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
            let f = m.bodies[id.index()].as_mut().unwrap();
            run(f, &cx)
        };
        verify_module(&m).unwrap();
        (m, changed)
    }

    #[test]
    fn wave26_aarch64_scales_i64_stride64_into_reg_offset_lsl3() {
        let src = r#"
func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  v3 = iconst.i64 1
  v4 = iconst.i64 3
  v5 = iconst.i64 6
  jump block1(v2, v2)
block1(v6: i64, v7: i64):
  v8 = ishl v6, v5
  v9 = iadd v0, v8
  v10 = ishl v6, v4
  v11 = iadd v1, v10
  v12 = load.i64 notrap v9
  v13 = load.i64 notrap v11
  v14 = iadd v12, v13
  v15 = iadd v7, v14
  v16 = iadd v3, v6
  v17 = iconst.i64 16
  v18 = icmp ult v16, v17
  brif v18, block1(v16, v15), block2
block2:
  return v15
}
"#;
        let (m, changed) = run_a64(src);
        assert!(changed, "AArch64 should scale stride-64 i64 loop by s=3 so lsl#6 -> lsl#3 folds into ldr");
        let printed = dump_f(&m);
        assert!(printed.contains("iconst.i64 8"), "expected step 8:\n{printed}");
        assert!(printed.contains("iconst.i64 128"), "expected bound 128:\n{printed}");
        assert!(printed.contains("iadd v1, v6"), "expected k=3 -> k'=0:\n{printed}");
    }

    #[test]
    fn wave26_aarch64_rejects_byte_load_and_nonzero_offset_and_regression() {
        // Negative A: byte load (`B=1`, `log2B=0`) with `k=4`: `s=3` yields `k'=1`, which does NOT fold on AArch64!
        let byte_load = r#"
func @f(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 0
  v2 = iconst.i64 1
  v3 = iconst.i64 4
  v4 = iconst.i64 16
  jump block1(v1, v1)
block1(v5: i64, v6: i64):
  v7 = ishl v5, v3
  v8 = iadd v0, v7
  v9 = load.i8 notrap v8
  v10 = uext.i64 v9
  v11 = iadd v6, v10
  v12 = iadd v5, v2
  v13 = icmp ult v12, v4
  brif v13, block1(v12, v11), block2
block2:
  return v11
}
"#;
        assert!(!run_a64(byte_load).1, "AArch64 byte load with k=4 cannot fold k'=1");

        // Negative B: `addr = base + (i << 6)` used by a nonzero-offset load already folds into `add base, i, lsl #6`.
        let nonzero_off = r#"
func @f(i64) -> i64 export {
block0(v0: i64):
  v1 = iconst.i64 0
  v2 = iconst.i64 1
  v3 = iconst.i64 6
  v4 = iconst.i64 16
  jump block1(v1, v1)
block1(v5: i64, v6: i64):
  v7 = ishl v5, v3
  v8 = iadd v0, v7
  v9 = load.i64 notrap v8+8
  v10 = iadd v6, v9
  v11 = iadd v5, v2
  v12 = icmp ult v11, v4
  brif v12, block1(v11, v10), block2
block2:
  return v10
}
"#;
        assert!(!run_a64(nonzero_off).1, "AArch64 shifted-add already absorbs lsl #6 when offset != 0");

        // Negative C: `min_k = 1` with `k1 = 3` (already folded `i64` load!) and `k2 = 1` (`i8` load, `s=1` would fold k2->0
        // BUT break k1 from 3->2!): must reject due to regression on k1.
        let regression = r#"
func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  v3 = iconst.i64 1
  v4 = iconst.i64 3
  v5 = iconst.i64 16
  jump block1(v2, v2)
block1(v6: i64, v7: i64):
  v8 = ishl v6, v4
  v9 = iadd v0, v8
  v10 = ishl v6, v3
  v11 = iadd v1, v10
  v12 = load.i64 notrap v9
  v13 = load.i8 notrap v11
  v14 = uext.i64 v13
  v15 = iadd v12, v14
  v16 = iadd v7, v15
  v17 = iadd v6, v3
  v18 = icmp ult v17, v5
  brif v18, block1(v17, v16), block2
block2:
  return v16
}
"#;
        assert!(!run_a64(regression).1, "AArch64 must reject scaling when an already-folded lsl #3 load would regress to lsl #2");

        // Negative D (P1-3 & P2): `min_k = 1` forces `s = 1` as the sole candidate.
        // A shared `k=3` shift feeding BOTH an `i64` load (folded!) and an `i8` load
        // (unfolded), PLUS a shared `k=1` `i8` load (`s=1` would fold `k=1 -> 0` while
        // regressing the shared `k=3` `i64` user to `k'=2`!): MUST reject!
        let shared_regression = r#"
func @f(i64, i64, i64) -> i64 export {
block0(v0: i64, v1: i64, v2: i64):
  v3 = iconst.i64 0
  v4 = iconst.i64 1
  v5 = iconst.i64 3
  v7 = iconst.i64 16
  jump block1(v3, v3)
block1(v8: i64, v9: i64):
  v10 = ishl v8, v5
  v11 = iadd v0, v10
  v12 = iadd v1, v10
  v13 = load.i64 notrap v11
  v14 = load.i8 notrap v12
  v15 = uext.i64 v14
  v16 = ishl v8, v4
  v17 = iadd v2, v16
  v18 = load.i8 notrap v17
  v19 = uext.i64 v18
  v20 = iadd v13, v15
  v21 = iadd v20, v19
  v22 = iadd v9, v21
  v23 = iadd v8, v4
  v24 = icmp ult v23, v7
  brif v24, block1(v23, v22), block2
block2:
  return v22
}
"#;
        assert!(!run_a64(shared_regression).1, "min_k=1 must reject s=1 when shared k=3 i64 fold would regress to k'=2");

        // Negative E (P1 re-audit): single shared address `v11 = v0 + (i << 3)` feeding
        // mixed-width `i64` + `i8` loads, with `min_k = 1`: must still detect the `i64`
        // `k=3 -> 2` fold regression and reject `s = 1`!
        let mixed_width_addr_regression = r#"
func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  v3 = iconst.i64 1
  v4 = iconst.i64 3
  v5 = iconst.i64 16
  jump block1(v2, v2)
block1(v6: i64, v7: i64):
  v8 = ishl v6, v4
  v9 = iadd v0, v8
  v10 = load.i64 notrap v9
  v11 = load.i8 notrap v9
  v12 = uext.i64 v11
  v13 = ishl v6, v3
  v14 = iadd v1, v13
  v15 = load.i8 notrap v14
  v16 = uext.i64 v15
  v17 = iadd v10, v12
  v18 = iadd v17, v16
  v19 = iadd v7, v18
  v20 = iadd v6, v3
  v21 = icmp ult v20, v5
  brif v21, block1(v20, v19), block2
block2:
  return v19
}
"#;
        assert!(!run_a64(mixed_width_addr_regression).1, "mixed-width shared address must reject s=1 when i64 fold regresses");

        // Negative F (P1 sign-off): nonzero-offset load PRECEDING a zero-offset `i64` load
        // on the same shared address `v9 = v0 + (i << 3)` must NOT skip the `i64` fold check.
        let ordered_nonzero_then_zero = r#"
func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  v3 = iconst.i64 1
  v4 = iconst.i64 3
  v5 = iconst.i64 16
  jump block1(v2, v2)
block1(v6: i64, v7: i64):
  v8 = ishl v6, v4
  v9 = iadd v0, v8
  v10 = load.i64 notrap v9+8
  v11 = load.i64 notrap v9
  v12 = ishl v6, v3
  v13 = iadd v1, v12
  v14 = load.i8 notrap v13
  v15 = uext.i64 v14
  v16 = iadd v10, v11
  v17 = iadd v16, v15
  v18 = iadd v7, v17
  v19 = iadd v6, v3
  v20 = icmp ult v19, v5
  brif v20, block1(v19, v18), block2
block2:
  return v18
}
"#;
        assert!(!run_a64(ordered_nonzero_then_zero).1, "nonzero-offset load preceding zero-offset i64 load must not mask k=3->2 fold regression");
    }
}
