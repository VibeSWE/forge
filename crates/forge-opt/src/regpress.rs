//! Intra-block GPR register-pressure sinker for pure instructions (`regpress`).
//!
//! Run from [`crate::fsched::run`] at O2+ after `sink_slack` and before
//! `schedule_blocks`. In high-pressure integer blocks (such as slicing-by-16
//! CRC32C, AES T-tables, lookup-table hashing, and decoders), source code often
//! extracts many narrow values (`bswap`, `ushr`, `trunc`, `uext`, address
//! arithmetic) ahead of their table lookups or uses, spiking simultaneous live
//! GPRs above the target register budget (`13` on x86-64, `26` on AArch64).
//! Sinking pure single-result GPR computations down to their first in-block
//! consumer collapses those premature live ranges and avoids allocator spills
//! and `SymbolAddr` rematerializations inside hot loops.
//!
//! # Soundness invariants
//!
//! 1. Only `is_pure()` (non-trapping) single-result instructions move. Loads,
//!    stores, calls, atomics, fences, traps, and landing pads are anchors and
//!    never move. Memory and effect order are unchanged bit for bit.
//! 2. Instructions only move down within their block, to a slot still before
//!    every user. Operands were already earlier, so SSA dominance holds.
//! 3. Nothing moves past `end_insert_pos(b)` (invoke and unwind values) or
//!    across a barrier (memory write, call, sync barrier, or trap).
//! 4. The pass is a pure permutation: no instruction is created or deleted,
//!    and `f.locs` (keyed by `Inst`) is untouched. Line-table stepping may
//!    shift, as it already does with `fsched`.
//! 5. Heuristic guarantee: the committed order never has a higher estimated
//!    GPR peak than the original (re-evaluated by the same linear sweep and
//!    committed only when `new_peak < old_peak`).

use forge_ir::*;
use smallvec::SmallVec;

use crate::PassCtx;

const MAX_INSTS: usize = 2000;
const NONE: u32 = u32::MAX;

#[derive(Default)]
struct RegpressScratch {
    total_uses: Vec<u32>,
    val_idx: Vec<u32>,
    touched_vals: Vec<u32>,
    val_def_pos: Vec<u32>,
    val_local_uses: Vec<u32>,
    val_tail_uses: Vec<u32>,
    val_last_use: Vec<u32>,
    val_max_key: Vec<(u32, u32)>,
    val_user_head: Vec<u32>,
    user_slot: Vec<u32>,
    user_next: Vec<u32>,
    defs_at: Vec<u32>,
    kills_at: Vec<u32>,
    dead_defs_at: Vec<u32>,
    barrier_prefix: Vec<u32>,
    anchor: Vec<u32>,
    group_count: Vec<u32>,
    group_off: Vec<u32>,
    candidate: Vec<Inst>,
}

impl RegpressScratch {
    #[inline]
    fn intern(&mut self, v: Value) -> u32 {
        let vi = v.index();
        let existing = self.val_idx[vi];
        if existing != NONE {
            return existing;
        }
        let lv = self.touched_vals.len() as u32;
        self.val_idx[vi] = lv;
        self.touched_vals.push(v.0);
        self.val_def_pos.push(NONE);
        self.val_local_uses.push(0);
        self.val_tail_uses.push(0);
        self.val_last_use.push(NONE);
        self.val_max_key.push((0, 0));
        self.val_user_head.push(NONE);
        lv
    }

    fn clear_block(&mut self) {
        for &vi in &self.touched_vals {
            self.val_idx[vi as usize] = NONE;
        }
        self.touched_vals.clear();
        self.val_def_pos.clear();
        self.val_local_uses.clear();
        self.val_tail_uses.clear();
        self.val_last_use.clear();
        self.val_max_key.clear();
        self.val_user_head.clear();
        self.user_slot.clear();
        self.user_next.clear();
    }

    #[inline]
    fn add_user(&mut self, lv: u32, slot: u32) {
        let head = self.val_user_head[lv as usize];
        if head == NONE || self.user_slot[head as usize] != slot {
            let edge = self.user_slot.len() as u32;
            self.user_slot.push(slot);
            self.user_next.push(head);
            self.val_user_head[lv as usize] = edge;
        }
    }
}

thread_local! {
    static REGPRESS_SCRATCH: std::cell::RefCell<RegpressScratch> =
        std::cell::RefCell::new(RegpressScratch::default());
}

fn recycle_scratch(sc: RegpressScratch) {
    if sc.total_uses.capacity() <= 1 << 16
        && sc.val_idx.capacity() <= 1 << 16
        && sc.touched_vals.capacity() <= 1 << 14
        && sc.user_slot.capacity() <= 1 << 15
        && sc.candidate.capacity() <= 1 << 12
    {
        let _ = REGPRESS_SCRATCH.try_with(|s| *s.borrow_mut() = sc);
    }
}

/// Allocatable GPR budget for the current target (`None` disables the pass).
#[inline]
fn gpr_budget(decls: &ModuleDecls) -> Option<usize> {
    if decls.x86_64 {
        Some(13)
    } else if decls.aarch64 {
        Some(26)
    } else {
        None
    }
}

#[inline]
fn resolve(f: &Function, resolved: bool, v: Value) -> Value {
    if resolved { v } else { f.resolve(v) }
}

/// True for values that backends rematerialize instead of occupying a live GPR
/// across a region.
#[inline]
fn is_remat_val(f: &Function, v: Value) -> bool {
    matches!(
        f.value_inst_data(v),
        Some(
            InstData::Iconst { .. }
                | InstData::Fconst { .. }
                | InstData::Vconst { .. }
                | InstData::SymbolAddr { .. }
                | InstData::StackAddr { .. }
                | InstData::TlsAddr { .. }
        )
    )
}

#[inline]
fn is_gpr_ty(ty: Type) -> bool {
    ty.is_int() && ty.bits() <= 64
}

#[inline]
fn is_counted_gpr(f: &Function, v: Value) -> bool {
    is_gpr_ty(f.value_type(v)) && !is_remat_val(f, v)
}

/// Pure single-result instruction kinds eligible for pressure-driven sinking.
#[inline]
fn is_movable_op(d: &InstData) -> bool {
    d.is_pure()
        && !matches!(
            d,
            InstData::Iconst { .. }
                | InstData::Fconst { .. }
                | InstData::Vconst { .. }
                | InstData::SymbolAddr { .. }
                | InstData::StackAddr { .. }
                | InstData::TlsAddr { .. }
                | InstData::VariadicStart
                | InstData::Unary { op: UnaryOp::NonNull, .. }
        )
}

/// Barrier predicate matching x86-64 load-fusion epochs (`lower.rs`):
/// memory writes (excluding zero-code `Lifetime` markers), calls, sync
/// barriers, and traps.
#[inline]
fn is_barrier(d: &InstData) -> bool {
    (d.writes_memory() && !matches!(d, InstData::Lifetime { .. }))
        || d.is_call()
        || d.is_sync_barrier()
        || matches!(d, InstData::Trap { .. })
}

fn compute_use_counts(f: &Function, resolved: bool, out: &mut Vec<u32>) {
    out.clear();
    out.resize(f.values.len(), 0);
    for (_, inst) in f.layout_insts() {
        f.for_each_arg(inst, |v| {
            out[resolve(f, resolved, v).index()] += 1;
        });
    }
}

/// Step 2: O(n) peak simultaneous live GPR estimate across `order` (with
/// fixed `tail` instructions following `order`).
fn estimate_peak(
    f: &Function,
    order: &[Inst],
    tail: &[Inst],
    resolved: bool,
    sc: &mut RegpressScratch,
) -> usize {
    let n = order.len();
    sc.defs_at.clear();
    sc.defs_at.resize(n, 0);
    sc.kills_at.clear();
    sc.kills_at.resize(n, 0);
    sc.dead_defs_at.clear();
    sc.dead_defs_at.resize(n, 0);

    for (pos, &inst) in order.iter().enumerate() {
        for r in f.inst_results(inst) {
            if is_counted_gpr(f, r) {
                let lv = sc.intern(r) as usize;
                sc.val_def_pos[lv] = pos as u32;
                sc.defs_at[pos] += 1;
            }
        }
        f.for_each_arg(inst, |v| {
            let v = resolve(f, resolved, v);
            if is_counted_gpr(f, v) {
                let lv = sc.intern(v) as usize;
                sc.val_local_uses[lv] += 1;
                sc.val_last_use[lv] = pos as u32;
            }
        });
    }

    for &inst in tail {
        f.for_each_arg(inst, |v| {
            let v = resolve(f, resolved, v);
            if is_counted_gpr(f, v) {
                if f.value_inst(v).is_some_and(|di| tail.contains(&di)) {
                    return;
                }
                let lv = sc.intern(v) as usize;
                sc.val_tail_uses[lv] += 1;
            }
        });
    }

    let mut init_live = 0usize;
    for lv in 0..sc.touched_vals.len() {
        let vi = sc.touched_vals[lv] as usize;
        let def_pos = sc.val_def_pos[lv];
        let local_u = sc.val_local_uses[lv];
        let live_past_n = sc.total_uses[vi] > local_u;
        if def_pos == NONE {
            init_live += 1;
            if !live_past_n {
                let lu = sc.val_last_use[lv];
                debug_assert_ne!(lu, NONE);
                sc.kills_at[lu as usize] += 1;
            }
        } else if !live_past_n {
            if local_u == 0 {
                sc.dead_defs_at[def_pos as usize] += 1;
            } else {
                let lu = sc.val_last_use[lv];
                debug_assert_ne!(lu, NONE);
                sc.kills_at[lu as usize] += 1;
            }
        }
    }

    let mut live = init_live;
    let mut peak = live;
    for pos in 0..n {
        live -= sc.kills_at[pos] as usize;
        live += sc.defs_at[pos] as usize;
        if live > peak {
            peak = live;
        }
        live -= sc.dead_defs_at[pos] as usize;
    }

    sc.clear_block();
    peak
}

/// Runs the GPR register-pressure sinker on every qualifying block of `f`.
pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    let Some(budget) = gpr_budget(cx.decls) else {
        return false;
    };
    let resolved = !f.has_aliases();
    let mut sc = REGPRESS_SCRATCH.try_with(|s| std::mem::take(&mut *s.borrow_mut())).unwrap_or_default();
    let mut have_uses = false;
    let mut changed = false;

    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        let n = f.end_insert_pos(b);

        // Step 1: O(1) size prefilter, then skip landing-pad and FP-expensive blocks.
        if n < budget + 2 || n > MAX_INSTS {
            continue;
        }
        {
            let orig = f.block_insts(b);
            if orig.iter().any(|&i| matches!(f.inst(i), InstData::LandingPad)) {
                continue;
            }
            if orig.iter().filter(|&&i| crate::fsched::expensive(f.inst(i))).count() >= 2 {
                continue;
            }
        }

        if !have_uses {
            compute_use_counts(f, resolved, &mut sc.total_uses);
            if sc.val_idx.len() < f.values.len() {
                sc.val_idx.resize(f.values.len(), NONE);
            }
            have_uses = true;
        }

        // Step 2: O(n) GPR peak pressure estimate; stop immediately if within budget.
        let old_peak = {
            let orig = f.block_insts(b);
            estimate_peak(f, &orig[..n], &orig[n..], resolved, &mut sc)
        };
        if old_peak <= budget {
            continue;
        }

        // Step 3: Populate block use lists, barriers, and max-user keys, then run
        // the reverse anchor pass over `0..n`.
        let any_moved = {
            let orig = f.block_insts(b);
            let slice = &orig[..n];
            let tail = &orig[n..];

            sc.barrier_prefix.clear();
            sc.barrier_prefix.reserve(n + 1);
            sc.barrier_prefix.push(0);
            let mut bcount = 0u32;

            for (pos, &inst) in slice.iter().enumerate() {
                if is_barrier(f.inst(inst)) {
                    bcount += 1;
                }
                sc.barrier_prefix.push(bcount);

                for r in f.inst_results(inst) {
                    if !is_remat_val(f, r) {
                        let lv = sc.intern(r) as usize;
                        sc.val_def_pos[lv] = pos as u32;
                    }
                }
                f.for_each_arg(inst, |v| {
                    let v = resolve(f, resolved, v);
                    if !is_remat_val(f, v) {
                        let lv = sc.intern(v);
                        sc.val_local_uses[lv as usize] += 1;
                        sc.val_last_use[lv as usize] = pos as u32;
                        sc.add_user(lv, pos as u32);
                    }
                });
            }

            for &inst in tail {
                f.for_each_arg(inst, |v| {
                    let v = resolve(f, resolved, v);
                    if !is_remat_val(f, v) {
                        if f.value_inst(v).is_some_and(|di| tail.contains(&di)) {
                            return;
                        }
                        let lv = sc.intern(v);
                        sc.val_tail_uses[lv as usize] += 1;
                        sc.add_user(lv, n as u32);
                    }
                });
            }

            // Initialize each value's maximum user key `(anchor, orig_idx)`.
            // Local defs used outside block `b` must be live-out by SSA dominance,
            // so they never die inside `0..n`. External values only count in-block
            // users (including `tail` at `(n, n)`), conservatively treating them as
            // dying at their last in-block use when not used in `tail`.
            for lv in 0..sc.touched_vals.len() {
                let vi = sc.touched_vals[lv] as usize;
                let def_pos = sc.val_def_pos[lv];
                let local_u = sc.val_local_uses[lv];
                let tail_u = sc.val_tail_uses[lv];
                sc.val_max_key[lv] = if def_pos != NONE && sc.total_uses[vi] > local_u + tail_u {
                    (n as u32 + 1, 0)
                } else if tail_u > 0 {
                    (n as u32, n as u32)
                } else if sc.val_last_use[lv] != NONE {
                    let lu = sc.val_last_use[lv];
                    (lu, lu)
                } else {
                    (0, 0)
                };
            }

            sc.anchor.clear();
            sc.anchor.extend(0..n as u32);

            let mut moved = false;
            let mut ops: SmallVec<[u32; 4]> = SmallVec::new();

            for k in (0..n).rev() {
                let inst = slice[k];
                if f.num_results(inst) != 1 {
                    continue;
                }
                let r = f.first_result(inst);
                if !is_gpr_ty(f.value_type(r)) || !is_movable_op(f.inst(inst)) {
                    continue;
                }
                let lv_r = sc.val_idx[r.index()];
                if lv_r == NONE {
                    continue;
                }
                let tot = sc.total_uses[r.index()];
                if tot == 0 || tot != sc.val_local_uses[lv_r as usize] + sc.val_tail_uses[lv_r as usize] {
                    continue;
                }

                // Target: first user by key `(anchor[u], u)`. Every user `u > k`
                // is already decided.
                let mut edge = sc.val_user_head[lv_r as usize];
                if edge == NONE {
                    continue;
                }
                let mut best_key = (u32::MAX, u32::MAX);
                while edge != NONE {
                    let u = sc.user_slot[edge as usize];
                    let a_u = if (u as usize) < n { sc.anchor[u as usize] } else { n as u32 };
                    let key = (a_u, u);
                    if key < best_key {
                        best_key = key;
                    }
                    edge = sc.user_next[edge as usize];
                }
                let target_anchor = best_key.0 as usize;
                debug_assert!(target_anchor > k && target_anchor <= n);

                // No barrier between `k + 1` and `target_anchor` (exclusive of `target_anchor`).
                if sc.barrier_prefix[target_anchor] != sc.barrier_prefix[k + 1] {
                    continue;
                }

                // Pressure delta `delta = dies - 1 <= 0` <=> `dies <= 1`.
                let new_key = (target_anchor as u32, k as u32);
                ops.clear();
                f.for_each_arg(inst, |v| {
                    let v = resolve(f, resolved, v);
                    if !is_remat_val(f, v) {
                        let lv = sc.val_idx[v.index()];
                        if lv != NONE && !ops.contains(&lv) {
                            ops.push(lv);
                        }
                    }
                });

                let mut dies = 0usize;
                for &lv in &ops {
                    if sc.val_max_key[lv as usize] <= new_key {
                        dies += 1;
                    }
                }
                if dies > 1 {
                    continue;
                }

                sc.anchor[k] = target_anchor as u32;
                moved = true;
                for &lv in &ops {
                    let slot = &mut sc.val_max_key[lv as usize];
                    if new_key > *slot {
                        *slot = new_key;
                    }
                }
            }

            sc.clear_block();
            moved
        };

        if !any_moved {
            continue;
        }

        // Step 4: O(n) counting sort rebuild into `sc.candidate`.
        sc.group_count.clear();
        sc.group_count.resize(n + 1, 0);
        for &a in &sc.anchor[..n] {
            sc.group_count[a as usize] += 1;
        }
        sc.group_off.clear();
        sc.group_off.resize(n + 1, 0);
        let mut off = 0u32;
        for g in 0..=n {
            sc.group_off[g] = off;
            off += sc.group_count[g];
        }
        debug_assert_eq!(off as usize, n);

        let mut cand = std::mem::take(&mut sc.candidate);
        cand.clear();
        cand.resize(n, Inst::new(0));
        {
            let orig = f.block_insts(b);
            for (k, &inst) in orig[..n].iter().enumerate() {
                let g = sc.anchor[k] as usize;
                let dst = sc.group_off[g] as usize;
                cand[dst] = inst;
                sc.group_off[g] = (dst + 1) as u32;
            }
        }

        // Step 5: Re-evaluate peak on `cand` and commit only on strict improvement.
        let new_peak = {
            let tail = &f.block_insts(b)[n..];
            estimate_peak(f, &cand, tail, resolved, &mut sc)
        };
        if new_peak < old_peak {
            f.blocks[b.index()].insts[..n].copy_from_slice(&cand);
            changed = true;
        }
        sc.candidate = cand;
    }

    recycle_scratch(sc);
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Val, check_refines, run_outcome};
    use forge_ir::parse::parse_module;

    fn run_fsched_x64(src: &str) -> Module {
        let mut m = parse_module(src).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        m.decls.x86_64 = true;
        let id = m.decls.func_by_name("f").unwrap();
        let decls = m.decls.clone();
        let cx = PassCtx { decls: &decls, level: crate::OptLevel::O2, attrs: None };
        crate::run_pass("fsched", m.bodies[id.index()].as_mut().unwrap(), &cx);
        forge_ir::verify::verify_module(&m).unwrap();
        m
    }

    fn peak_of_block(f: &Function, b: Block) -> usize {
        let n = f.end_insert_pos(b);
        let orig = f.block_insts(b);
        let resolved = !f.has_aliases();
        let mut sc = RegpressScratch::default();
        compute_use_counts(f, resolved, &mut sc.total_uses);
        sc.val_idx.resize(f.values.len(), NONE);
        estimate_peak(f, &orig[..n], &orig[n..], resolved, &mut sc)
    }

    /// Builds a slicing-by-16 CRC32C-like single-block function with a 16x256x4
    /// byte lookup table, 4 word loads, `a ^ crc`, 4 `bswap`, 12 `ushr`,
    /// 16 `trunc`/`uext`, 16 table loads, and a `bxor` chain.
    fn crc_slicing16_ir() -> String {
        let mut tbl_bytes = String::new();
        let mut state: u32 = 0x1234_5678;
        for _ in 0..(16 * 256) {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            for b in state.to_le_bytes() {
                tbl_bytes.push_str(&format!("\\{b:02x}"));
            }
        }
        let mut s = format!(
            "data @table local rodata align 4 = \"{tbl_bytes}\"\n\
             func @f(i64, i32) -> i32 export {{\n\
             block0(ptr: i64, crc: i32):\n\
               tbl = symbol_addr @table\n\
               c2 = iconst.i64 2\n\
               s8 = iconst.i32 8\n\
               s16 = iconst.i32 16\n\
               s24 = iconst.i32 24\n\
               w0 = load.i32 notrap ptr\n\
               w1 = load.i32 notrap ptr+4\n\
               w2 = load.i32 notrap ptr+8\n\
               w3 = load.i32 notrap ptr+12\n\
               a = bxor w0, crc\n\
               b0 = bswap.i32 a\n\
               b1 = bswap.i32 w1\n\
               b2 = bswap.i32 w2\n\
               b3 = bswap.i32 w3\n"
        );
        // Extract all 16 bytes early (12 ushr + 16 trunc.i8) before table lookups.
        for w in 0..4 {
            s.push_str(&format!("  sh{w}_1 = ushr b{w}, s8\n"));
            s.push_str(&format!("  sh{w}_2 = ushr b{w}, s16\n"));
            s.push_str(&format!("  sh{w}_3 = ushr b{w}, s24\n"));
        }
        for w in 0..4 {
            s.push_str(&format!("  t{w}_0 = trunc.i8 b{w}\n"));
            s.push_str(&format!("  t{w}_1 = trunc.i8 sh{w}_1\n"));
            s.push_str(&format!("  t{w}_2 = trunc.i8 sh{w}_2\n"));
            s.push_str(&format!("  t{w}_3 = trunc.i8 sh{w}_3\n"));
        }
        // 16 table lookups (w=3..0 so `a`-bytes are consumed last, mirroring reassoc).
        let mut prev_acc: Option<String> = None;
        let mut row = 0usize;
        for w in (0..4).rev() {
            for k in 0..4 {
                let off = row * 1024;
                s.push_str(&format!("  u{row} = uext.i64 t{w}_{k}\n"));
                s.push_str(&format!("  idx{row} = ishl u{row}, c2\n"));
                s.push_str(&format!("  addr{row} = iadd tbl, idx{row}\n"));
                if off == 0 {
                    s.push_str(&format!("  v{row} = load.i32 notrap addr{row}\n"));
                } else {
                    s.push_str(&format!("  v{row} = load.i32 notrap addr{row}+{off}\n"));
                }
                if let Some(acc) = prev_acc {
                    s.push_str(&format!("  acc{row} = bxor {acc}, v{row}\n"));
                    prev_acc = Some(format!("acc{row}"));
                } else {
                    prev_acc = Some(format!("v{row}"));
                }
                row += 1;
            }
        }
        s.push_str(&format!("  return {}\n}}\n", prev_acc.unwrap()));
        s
    }

    #[test]
    fn crc_slicing16_drops_peak_below_budget_and_refines() {
        let src = crc_slicing16_ir();
        let orig = parse_module(&src).unwrap();
        let after = run_fsched_x64(&src);
        let id = orig.decls.func_by_name("f").unwrap();
        let f_orig = orig.body(id).unwrap();
        let f_after = after.body(id).unwrap();

        let b0_orig = f_orig.layout[0];
        let b0_after = f_after.layout[0];
        let peak_before = peak_of_block(f_orig, b0_orig);
        let peak_after = peak_of_block(f_after, b0_after);
        assert!(peak_before > 13, "expected initial peak > 13, got {peak_before}");
        assert!(peak_after < 13, "expected post-regpress peak < 13, got {peak_after} (was {peak_before})");

        // Every `ushr` must sit right before its `trunc` -> `uext` -> `ishl` -> `iadd` -> `load`.
        let insts = f_after.block_insts(b0_after);
        let mut ushr_count = 0usize;
        for (pos, &inst) in insts.iter().enumerate() {
            if matches!(f_after.inst(inst), InstData::Binary { op: BinaryOp::Ushr, .. }) {
                ushr_count += 1;
                let r_ushr = f_after.first_result(inst);
                // Next instruction must be its `trunc.i8`.
                let next_inst = insts[pos + 1];
                assert!(
                    matches!(f_after.inst(next_inst), InstData::Unary { op: UnaryOp::Trunc, arg, .. } if f_after.resolve(*arg) == r_ushr),
                    "expected trunc immediately after ushr at pos {pos}:\n{f_after}"
                );
                let r_trunc = f_after.first_result(next_inst);
                let uext_inst = insts[pos + 2];
                assert!(
                    matches!(f_after.inst(uext_inst), InstData::Unary { op: UnaryOp::Uext, arg, .. } if f_after.resolve(*arg) == r_trunc),
                    "expected uext immediately after trunc at pos {pos}:\n{f_after}"
                );
            }
        }
        assert_eq!(ushr_count, 12);

        // Verify semantic equivalence with interpreter on multiple random 16-byte inputs.
        // Allocate a 16-byte stack buffer via a wrapper function in a module copy.
        let mut wrapper_orig = orig.clone();
        let mut wrapper_after = after.clone();
        let add_driver = |m: &mut Module| -> FuncId {
            let sig = Signature {
                params: vec![AbiParam::new(Type::I64), AbiParam::new(Type::I64), AbiParam::new(Type::I32)],
                returns: vec![AbiParam::new(Type::I32)],
                ..Default::default()
            };
            let driver_id = m.declare_func("driver", sig.clone(), Linkage::Export);
            let mut df = Function::new("driver", sig);
            let slot = df.create_stack_slot(16, 4);
            let bb = df.append_block();
            let lo = df.append_block_param(bb, Type::I64);
            let hi = df.append_block_param(bb, Type::I64);
            let crc = df.append_block_param(bb, Type::I32);
            let p = df.make_inst(InstData::StackAddr { slot, offset: 0 }, &[Type::I64]);
            df.append_inst(bb, p);
            let pv = df.first_result(p);
            let st0 = df.make_inst(InstData::Store { value: lo, addr: pv, offset: 0, flags: MemFlags::NOTRAP }, &[]);
            df.append_inst(bb, st0);
            let st1 = df.make_inst(InstData::Store { value: hi, addr: pv, offset: 8, flags: MemFlags::NOTRAP }, &[]);
            df.append_inst(bb, st1);
            let args = df.make_list(&[pv, crc]);
            let call = df.make_inst(InstData::Call { callee: id, args }, &[Type::I32]);
            df.append_inst(bb, call);
            let rv = df.first_result(call);
            let rets = df.make_list(&[rv]);
            let ret = df.make_inst(InstData::Return { args: rets }, &[]);
            df.append_inst(bb, ret);
            m.define_func(driver_id, df);
            driver_id
        };
        let d_orig = add_driver(&mut wrapper_orig);
        let d_after = add_driver(&mut wrapper_after);
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..8 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let lo = rng;
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let hi = rng;
            let crc = (rng >> 32) as u32;
            let args = [
                Val::new(Type::I64, lo as u128),
                Val::new(Type::I64, hi as u128),
                Val::new(Type::I32, crc as u128),
            ];
            check_refines(
                &run_outcome(&wrapper_orig, d_orig, &args, 50_000),
                &run_outcome(&wrapper_after, d_after, &args, 50_000),
            )
            .unwrap();
        }
    }

    #[test]
    fn low_pressure_block_is_byte_identical() {
        let src = r#"
func @f(i64, i64, i64, i64) -> i64 export {
block0(a: i64, b: i64, c: i64, d: i64):
  k1 = iconst.i64 1
  k2 = iconst.i64 2
  k3 = iconst.i64 3
  t0 = iadd a, k1
  t1 = bxor b, k2
  t2 = ushr c, k3
  t3 = iadd d, k1
  s0 = iadd t0, t1
  s1 = bxor s0, t2
  s2 = iadd s1, t3
  u0 = iadd s2, a
  u1 = bxor u0, b
  u2 = iadd u1, c
  u3 = bxor u2, d
  u4 = iadd u3, k1
  u5 = bxor u4, k2
  return u5
}
"#;
        let orig = parse_module(src).unwrap();
        let after = run_fsched_x64(src);
        let id = orig.decls.func_by_name("f").unwrap();
        assert!(peak_of_block(orig.body(id).unwrap(), orig.body(id).unwrap().layout[0]) <= 13);
        assert_eq!(
            forge_ir::print::function_to_string(orig.body(id).unwrap(), Some(&orig.decls)),
            forge_ir::print::function_to_string(after.body(id).unwrap(), Some(&after.decls)),
        );
    }

    #[test]
    fn never_crosses_store_call_sync_or_end_insert_pos() {
        // 1. Store barrier: pure ops defined before a store must not sink past it.
        let mut store_ir = String::from(
            "decl @side(i64) import\n\
             func @f(i64, i64) -> i64 export {\n\
             block0(p: i64, x: i64):\n\
               k1 = iconst.i64 1\n",
        );
        for i in 0..16 {
            store_ir.push_str(&format!("  c{i} = iconst.i64 {}\n", i + 1));
            store_ir.push_str(&format!("  v{i} = ushr x, c{i}\n"));
        }
        store_ir.push_str("  store x, p\n");
        let mut acc = String::from("x");
        for i in 0..16 {
            store_ir.push_str(&format!("  a{i} = bxor {acc}, v{i}\n"));
            acc = format!("a{i}");
        }
        store_ir.push_str(&format!("  return {acc}\n}}\n"));

        let after_store = run_fsched_x64(&store_ir);
        let id = after_store.decls.func_by_name("f").unwrap();
        let f_s = after_store.body(id).unwrap();
        let insts_s = f_s.block_insts(f_s.layout[0]);
        let store_pos = insts_s.iter().position(|&i| matches!(f_s.inst(i), InstData::Store { .. })).unwrap();
        for (pos, &inst) in insts_s.iter().enumerate() {
            if matches!(f_s.inst(inst), InstData::Binary { op: BinaryOp::Ushr, .. }) {
                assert!(pos < store_pos, "ushr crossed store barrier:\n{f_s}");
            }
        }

        // 2. Call barrier: pure ops before a call must not sink past it.
        let call_ir = store_ir.replace("  store x, p\n", "  call @side(p)\n");
        let after_call = run_fsched_x64(&call_ir);
        let f_c = after_call.body(after_call.decls.func_by_name("f").unwrap()).unwrap();
        let insts_c = f_c.block_insts(f_c.layout[0]);
        let call_pos = insts_c.iter().position(|&i| matches!(f_c.inst(i), InstData::Call { .. })).unwrap();
        for (pos, &inst) in insts_c.iter().enumerate() {
            if matches!(f_c.inst(inst), InstData::Binary { op: BinaryOp::Ushr, .. }) {
                assert!(pos < call_pos, "ushr crossed call barrier:\n{f_c}");
            }
        }

        // 3. Sync barrier (fence): pure ops before a fence must not sink past it.
        let fence_ir = store_ir.replace("  store x, p\n", "  fence seqcst\n");
        let after_fence = run_fsched_x64(&fence_ir);
        let f_f = after_fence.body(after_fence.decls.func_by_name("f").unwrap()).unwrap();
        let insts_f = f_f.block_insts(f_f.layout[0]);
        let fence_pos = insts_f.iter().position(|&i| matches!(f_f.inst(i), InstData::Fence { .. })).unwrap();
        for (pos, &inst) in insts_f.iter().enumerate() {
            if matches!(f_f.inst(inst), InstData::Binary { op: BinaryOp::Ushr, .. }) {
                assert!(pos < fence_pos, "ushr crossed fence barrier:\n{f_f}");
            }
        }

        // 4. Invoke end_insert_pos: nothing moves past the invoking call.
        let mut inv_ir = String::from(
            "decl @may_throw(i64) import\n\
             func @f(i64, i64) -> i64 export {\n\
             block0(p: i64, x: i64):\n",
        );
        for i in 0..16 {
            inv_ir.push_str(&format!("  c{i} = iconst.i64 {}\n", i + 1));
            inv_ir.push_str(&format!("  v{i} = ushr x, c{i}\n"));
        }
        let mut acc = String::from("x");
        for i in 0..16 {
            inv_ir.push_str(&format!("  a{i} = bxor {acc}, v{i}\n"));
            acc = format!("a{i}");
        }
        inv_ir.push_str(&format!(
            "  call @may_throw({acc})\n\
               invoke block1({acc}), unwind block2\n\
             block1(res: i64):\n\
               return res\n\
             block2:\n\
               lp = landingpad\n\
               return x\n\
             }}\n"
        ));
        let mut m_inv = parse_module(&inv_ir).unwrap();
        m_inv.decls.unwind = true;
        m_inv.decls.x86_64 = true;
        forge_ir::verify::verify_module(&m_inv).unwrap();
        let id_inv = m_inv.decls.func_by_name("f").unwrap();
        let decls_inv = m_inv.decls.clone();
        let cx_inv = PassCtx { decls: &decls_inv, level: crate::OptLevel::O2, attrs: None };
        crate::run_pass("fsched", m_inv.bodies[id_inv.index()].as_mut().unwrap(), &cx_inv);
        forge_ir::verify::verify_module(&m_inv).unwrap();
        let f_inv = m_inv.body(id_inv).unwrap();
        let b0_inv = f_inv.layout[0];
        let insts_inv = f_inv.block_insts(b0_inv);
        let inv_n = f_inv.end_insert_pos(b0_inv);
        assert!(matches!(f_inv.inst(insts_inv[inv_n]), InstData::Call { .. }));
        assert!(matches!(f_inv.inst(insts_inv[inv_n + 1]), InstData::Invoke { .. }));
        assert_eq!(insts_inv.len(), inv_n + 2, "nothing may be inserted after invoking call:\n{f_inv}");
    }

    #[test]
    fn target_budget_gates_pass() {
        let src = crc_slicing16_ir();
        // Neither x86_64 nor aarch64 set (e.g. wasm/interpreter): no-op.
        let mut m_none = parse_module(&src).unwrap();
        let id = m_none.decls.func_by_name("f").unwrap();
        let before = forge_ir::print::function_to_string(m_none.body(id).unwrap(), Some(&m_none.decls));
        let decls_none = m_none.decls.clone();
        let cx_none = PassCtx { decls: &decls_none, level: crate::OptLevel::O2, attrs: None };
        assert!(!run(m_none.bodies[id.index()].as_mut().unwrap(), &cx_none));
        assert_eq!(before, forge_ir::print::function_to_string(m_none.body(id).unwrap(), Some(&m_none.decls)));

        // AArch64 budget is 26: the ~20-peak CRC block is within budget and unchanged.
        let mut m_arm = parse_module(&src).unwrap();
        m_arm.decls.aarch64 = true;
        let decls_arm = m_arm.decls.clone();
        let cx_arm = PassCtx { decls: &decls_arm, level: crate::OptLevel::O2, attrs: None };
        assert!(!run(m_arm.bodies[id.index()].as_mut().unwrap(), &cx_arm));
        assert_eq!(before, forge_ir::print::function_to_string(m_arm.body(id).unwrap(), Some(&m_arm.decls)));
    }

    #[test]
    fn loads_never_move() {
        let mut ir = String::from(
            "func @f(i64) -> i64 export {\n\
             block0(p: i64):\n",
        );
        // 16 loads up front (peak > 13), then consumed in reverse order.
        for i in 0..16 {
            let off = i * 8;
            if off == 0 {
                ir.push_str(&format!("  v{i} = load.i64 notrap p\n"));
            } else {
                ir.push_str(&format!("  v{i} = load.i64 notrap p+{off}\n"));
            }
        }
        let mut acc = String::from("v15");
        for i in (0..15).rev() {
            ir.push_str(&format!("  a{i} = bxor {acc}, v{i}\n"));
            acc = format!("a{i}");
        }
        ir.push_str(&format!("  return {acc}\n}}\n"));

        let orig = parse_module(&ir).unwrap();
        let after = run_fsched_x64(&ir);
        let id = orig.decls.func_by_name("f").unwrap();
        let f_orig = orig.body(id).unwrap();
        let f_after = after.body(id).unwrap();
        let load_seq = |f: &Function| -> Vec<i32> {
            f.block_insts(f.layout[0])
                .iter()
                .filter_map(|&i| match *f.inst(i) {
                    InstData::Load { offset, .. } => Some(offset),
                    _ => None,
                })
                .collect()
        };
        assert_eq!(load_seq(f_orig), load_seq(f_after));
        // All 16 loads must remain at the front before the first bxor.
        let insts = f_after.block_insts(f_after.layout[0]);
        for (idx, &inst) in insts.iter().take(16).enumerate() {
            assert!(
                matches!(f_after.inst(inst), InstData::Load { offset, .. } if *offset == (idx as i32) * 8),
                "load {idx} moved:\n{f_after}"
            );
        }
    }
}
