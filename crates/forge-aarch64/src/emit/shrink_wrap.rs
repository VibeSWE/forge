//! Machine-level shrink-wrapping for AArch64.
//!
//! When a function needs a frame (`frame.needs_frame`) but has an acyclic
//! entry prefix that can take one or more early returns without needing a
//! frame, we emit the entry prefix and its early-return blocks *before*
//! `prologue()` and defer `prologue()` until the single entry into the rest of
//! the function.
//!
//! Because register allocation runs before shrink-wrapping, entry blocks often
//! copy incoming argument registers into callee-saved registers (`mov x19, x0`)
//! or spill them / materialize constants / compute `stack_addr` for the main
//! body. Any such pure def in the guard prefix whose source is never
//! overwritten before the prologue is *sunk* into `deferred` (emitted right
//! after `prologue()`), while reads of those callee-saved registers inside the
//! guard prefix and early-return blocks are rewritten to read the original
//! caller-saved source register directly.
//!
//! Soundness invariants:
//! * Disabled on Windows ARM64 (`frame.ms`), variadic functions with register
//!   save homes (`frame.varargs_home != 0`), and stack-protector functions
//!   (`lc.canary_slot.is_some()`).
//! * Every non-sunk instruction, allocator edit, rematerialized value, and
//!   hoisted select in pre-prologue blocks touches neither callee-saved
//!   registers (`x19..=x28`, `v8..=v15`) nor `sp`/`fp`/`lr` nor any stack
//!   slot/argument or call/unwind/trap/jump-table/raw instruction.
//! * Every sunk move's source register is caller-saved and never modified along
//!   the guard chain between the sunk move and `prologue()`.
//! * Pre-prologue guard blocks form a strict linear chain rooted at entry with
//!   zero incoming edges from outside the chain, so every sunk op executes on
//!   every path into `prologue_block`.
//! * Early-return blocks reachable only from the guard chain are moved before
//!   the prologue; early-return blocks shared with the post-prologue body are
//!   cloned (capped at `MAX_CLONE_INSTS`) so the body keeps its full epilogue.
//! * A dedicated `prologue_label` is bound right before `prologue()`, while
//!   `prologue_block`'s own label is bound right after `prologue()` and
//!   `deferred`, so loop back-edges targeting `prologue_block` never re-execute
//!   the prologue or deferred setup moves.
//! * All pre-prologue code lies strictly in `[0, prologue_off)`, keeping
//!   Mach-O `__compact_unwind` valid and ELF `.eh_frame` exact via
//!   `DW_CFA_advance_loc`.

use forge_codegen::{Edit, Loc, OperandKind, PReg, PRegSet, Reg};

use super::{Frame, NONE, edge_csel};
use crate::inst::{AMode, CallInfo, MInst, Place};
use crate::lower::LowerCtx;
use crate::regs::{self, FP, LR, SP};

/// Maximum number of guard blocks in the pre-prologue chain.
const MAX_GUARD_BLOCKS: usize = 8;
/// Maximum total instructions duplicated when cloning shared early-return blocks.
const MAX_CLONE_INSTS: usize = 16;

/// `FORGE_NO_SHRINK_WRAP=1` disables machine-level shrink-wrapping.
pub(super) fn enabled() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    !*OFF.get_or_init(|| std::env::var_os("FORGE_NO_SHRINK_WRAP").is_some_and(|v| v != "0"))
}

pub(super) enum DeferredOp {
    Inst(MInst),
    Edit(Edit),
}

pub(super) struct PreBlock {
    pub orig_li: usize,
    pub emit_label: u32,
    pub edits: Vec<Edit>,
    pub selects: Vec<edge_csel::Select>,
    pub insts: Vec<(u32, MInst)>,
}

pub(super) struct ShrinkWrapPlan {
    /// Emitted pre-prologue blocks in emission order (already alias-rewritten
    /// with sunk ops removed).
    pub pre_blocks: Vec<PreBlock>,
    /// Sunk callee-save moves, spills, constants, and `StackAddr`s emitted
    /// immediately after `em.prologue()` and before `post_blocks[0]`.
    pub deferred: Vec<DeferredOp>,
    /// Emitted post-prologue blocks in emission order (`mblock_index`),
    /// beginning with the single `prologue_block`.
    pub post_blocks: Vec<usize>,
    /// Synthetic label bound immediately before `em.prologue()`.
    pub prologue_label: u32,
    /// Total number of labels (`lc.num_mblock_ids + 1 + cloned_blocks`).
    pub total_labels: usize,
    /// Forwarding table used while emitting `pre_blocks`.
    pub pre_forward: Vec<u32>,
}

type AliasMap = [Option<PReg>; 64];

#[inline]
fn is_forbidden_reg(p: PReg, callee_saved: PRegSet) -> bool {
    p == SP || p == FP || p == LR || callee_saved.contains(p)
}

#[inline]
fn resolve_alias(p: PReg, alias: &AliasMap) -> PReg {
    if (p.0 as usize) < 64 { alias[p.0 as usize].unwrap_or(p) } else { p }
}

fn clear_alias_source(alias: &mut AliasMap, src: PReg) {
    for slot in alias.iter_mut() {
        if *slot == Some(src) {
            *slot = None;
        }
    }
}

fn remat_inst_frame_free(mi: MInst, infos: &[CallInfo], callee_saved: PRegSet) -> bool {
    if matches!(mi, MInst::StackAddr { .. }) {
        return false;
    }
    let mut bad = false;
    mi.visit_operands_ref(infos, |r, _| {
        if r.is_virtual() || is_forbidden_reg(r.to_preg(), callee_saved) {
            bad = true;
        }
    });
    !bad
}

type GuardTemps<'a> = (&'a mut PRegSet, &'a PRegSet, &'a mut Vec<PReg>, &'a mut AliasMap, &'a mut Vec<DeferredOp>);

#[inline]
fn is_ret_owned_scratch(p: PReg) -> bool {
    // G4.2: caller-saved temporary registers x9..=x15 only (excludes x16/x17/x18 under Darwin).
    (9..=15).contains(&p.0)
}

/// Rewrites `mi` in place using `alias`, returning `false` if `mi` cannot
/// legally execute before the prologue.
///
/// When `guard_temps` is `Some((sunk_srcs, pinned_temps, free_temps, owned_tmp, deferred))`
/// (guard block):
/// * writing any register in `sunk_srcs` is forbidden (it would clobber a
///   deferred move's source),
/// * a single-GPR `Def` writing a callee-saved register `d` (`x19..=x28`) can
///   be redirected into an exclusively owned free caller-saved temp
///   (`x9..=x15`), sinking `mov d, tmp` into `deferred` and aliasing `d -> tmp`.
///
/// When `guard_temps` is `None` (early-return block), writing a caller-saved
/// register is allowed and clears any alias reading from it. When `ret_owned`
/// is `Some(owned)` (non-Mach-O), a single-GPR `Def` writing callee-saved `d`
/// may also redirect to `d`'s exclusively guard-owned scratch temp `tmp`.
fn rewrite_pre_inst(
    mi: &mut MInst,
    infos: &[CallInfo],
    callee_saved: PRegSet,
    alias: &mut AliasMap,
    deferred_only: PRegSet,
    mut guard_temps: Option<GuardTemps<'_>>,
    mut ret_owned: Option<&mut AliasMap>,
) -> bool {
    let clobbers = mi.clobbers(infos);
    if let (Some(clob), Some((sunk_srcs, _, _, _, _))) = (clobbers, guard_temps.as_ref()) {
        if clob.iter().any(|c| sunk_srcs.contains(c) || is_forbidden_reg(c, callee_saved)) {
            return false;
        }
    } else if let Some(clob) = clobbers
        && clob.iter().any(|c| is_forbidden_reg(c, callee_saved))
    {
        return false;
    }
    // Probe raw operands BEFORE `AMode` / `MemInline` rewrites so we know exact
    // original register identities for owned-temp exclusivity.
    let mut cs_def: Option<PReg> = None;
    let mut def_count = 0usize;
    let mut has_early_def = false;
    let mut raw_regs = PRegSet::EMPTY;
    mi.visit_operands_ref(infos, |r, kind| {
        if r.is_virtual() {
            return;
        }
        let p = r.to_preg();
        raw_regs.insert(p);
        match kind {
            OperandKind::Def => {
                def_count += 1;
                if (19..=28).contains(&p.0) {
                    cs_def = Some(p);
                }
            }
            OperandKind::EarlyDef => {
                def_count += 1;
                has_early_def = true;
            }
            OperandKind::Use => {}
        }
    });

    match mi {
        MInst::Call { .. }
        | MInst::CallInd { .. }
        | MInst::Invoke { .. }
        | MInst::TailCall { .. }
        | MInst::TailCallInd { .. }
        | MInst::TlsAddr { .. }
        | MInst::StackAddr { .. }
        | MInst::JumpTable { .. }
        | MInst::Raw { .. }
        | MInst::VecLdSt { .. }
        | MInst::Trap { .. } => return false,
        MInst::Load { mem, .. }
        | MInst::Store { mem, .. }
        | MInst::LoadPair { mem, .. }
        | MInst::StorePair { mem, .. } => match mem {
            AMode::RegOff { rn, .. } => {
                if rn.is_virtual() { return false; }
                let p = rn.to_preg();
                if deferred_only.contains(p) { return false; }
                let r = resolve_alias(p, alias);
                if is_forbidden_reg(r, callee_saved) { return false; }
                *rn = Reg::preg(r);
            }
            AMode::RegReg { rn, rm, .. } | AMode::RegExt { rn, rm, .. } => {
                for reg in [rn, rm] {
                    if reg.is_virtual() { return false; }
                    let p = reg.to_preg();
                    if deferred_only.contains(p) { return false; }
                    let r = resolve_alias(p, alias);
                    if is_forbidden_reg(r, callee_saved) { return false; }
                    *reg = Reg::preg(r);
                }
            }
            AMode::Symbol { .. } => {}
            AMode::Slot { .. } | AMode::OutArg { .. } | AMode::InArg { .. } => return false,
        },
        MInst::MemInline { dst, src, .. } => {
            for place in [dst, src] {
                match place {
                    Place::Reg(reg) => {
                        if reg.is_virtual() { return false; }
                        let p = reg.to_preg();
                        if deferred_only.contains(p) { return false; }
                        let r = resolve_alias(p, alias);
                        if is_forbidden_reg(r, callee_saved) { return false; }
                        *reg = Reg::preg(r);
                    }
                    Place::Slot { .. } => return false,
                }
            }
        }
        MInst::Ret { info }
            if infos[*info as usize].uses.iter().any(|p| is_forbidden_reg(p, callee_saved) || deferred_only.contains(p)) =>
        {
            return false;
        }
        _ => {}
    }

    let redirect: Option<(PReg, PReg)> = if let (Some(d), Some((sunk_srcs, pinned_temps, free_temps, owned_tmp, deferred))) = (cs_def, guard_temps.as_mut())
        && def_count == 1
        && !has_early_def
        && !deferred_only.contains(d)
    {
        if let Some(existing) = owned_tmp[d.0 as usize]
            && alias[d.0 as usize] == Some(existing)
            && !pinned_temps.contains(existing)
            && !clobbers.is_some_and(|c| c.contains(existing))
        {
            Some((d, existing))
        } else if let Some(tmp) = free_temps.pop() {
            if clobbers.is_some_and(|c| c.contains(tmp)) {
                free_temps.push(tmp);
                None
            } else {
                owned_tmp[d.0 as usize] = Some(tmp);
                sunk_srcs.insert(tmp);
                deferred.push(DeferredOp::Inst(MInst::Mov { rd: Reg::preg(d), rm: Reg::preg(tmp) }));
                Some((d, tmp))
            }
        } else {
            None
        }
    } else if let (Some(d), Some(owned)) = (cs_def, ret_owned.as_deref())
        && def_count == 1
        && !has_early_def
        && !deferred_only.contains(d)
        && let Some(tmp) = owned[d.0 as usize]
        && alias[d.0 as usize] == Some(tmp)
        && is_ret_owned_scratch(tmp)
        && !raw_regs.contains(tmp)
        && !clobbers.is_some_and(|c| c.contains(tmp))
        && alias.iter().enumerate().all(|(k, v)| k == d.0 as usize || *v != Some(tmp))
        && owned.iter().enumerate().all(|(k, v)| k == d.0 as usize || *v != Some(tmp))
    {
        // Wave 30.1 (Lean T1–T3): exclusive guard-owned scratch def redirection
        // on the early-return path.
        Some((d, tmp))
    } else {
        None
    };

    let mut bad = false;
    let mut defs = PRegSet::EMPTY;
    let mut early_defs = PRegSet::EMPTY;
    let mut uses = PRegSet::EMPTY;
    let sunk_check = guard_temps.as_ref().map(|g| *g.0);
    mi.visit_operands(infos, &mut |r, kind| {
        if r.is_virtual() {
            bad = true;
            return;
        }
        let p = r.to_preg();
        match kind {
            OperandKind::Use => {
                if deferred_only.contains(p) {
                    bad = true;
                    return;
                }
                let mapped = resolve_alias(p, alias);
                if is_forbidden_reg(mapped, callee_saved) {
                    bad = true;
                    return;
                }
                *r = Reg::preg(mapped);
                uses.insert(mapped);
            }
            OperandKind::Def | OperandKind::EarlyDef => {
                if kind == OperandKind::Def && let Some((d, tmp)) = redirect && p == d {
                    *r = Reg::preg(tmp);
                    defs.insert(tmp);
                    return;
                }
                if is_forbidden_reg(p, callee_saved) || deferred_only.contains(p) {
                    bad = true;
                    return;
                }
                if sunk_check.is_some_and(|s| s.contains(p)) {
                    bad = true;
                    return;
                }
                defs.insert(p);
                if kind == OperandKind::EarlyDef {
                    early_defs.insert(p);
                }
            }
        }
    });
    if bad {
        return false;
    }
    if early_defs.iter().any(|p| uses.contains(p)) {
        return false;
    }
    if let Some((d, tmp)) = redirect {
        alias[d.0 as usize] = Some(tmp);
        if let Some(owned) = ret_owned.as_deref_mut() {
            owned[d.0 as usize] = Some(tmp);
        }
    } else if guard_temps.is_none() {
        for d in defs.iter() {
            clear_alias_source(alias, d);
            if let Some(owned) = ret_owned.as_deref_mut() {
                clear_alias_source(owned, d);
            }
        }
    }
    if guard_temps.is_none()
        && let Some(clob) = clobbers
    {
        for c in clob.iter() {
            clear_alias_source(alias, c);
            if let Some(owned) = ret_owned.as_deref_mut() {
                clear_alias_source(owned, c);
            }
        }
    }
    true
}

/// Try to emit guard block `li` before the prologue, sinking pure callee-save
/// moves / spills / constants / `StackAddr` into `deferred` and rewriting uses
/// through `alias`.
#[allow(clippy::too_many_arguments)]
fn analyze_guard_block(
    lc: &LowerCtx,
    li: usize,
    emit_label: u32,
    edits: &[Edit],
    remat_def: &[u32],
    selects: &[edge_csel::Select],
    callee_saved: PRegSet,
    alias: &mut AliasMap,
    deferred_only: &mut PRegSet,
    sunk_srcs: &mut PRegSet,
    pinned_temps: &mut PRegSet,
    free_temps: &mut Vec<PReg>,
    owned_tmp: &mut AliasMap,
    deferred: &mut Vec<DeferredOp>,
) -> Option<PreBlock> {
    let mb = &lc.mblocks[li];
    if mb.end <= mb.start {
        return None;
    }
    let mut pre_edits = Vec::new();
    let mut pre_selects = Vec::new();
    let mut pre_insts = Vec::with_capacity((mb.end - mb.start) as usize);

    let mut ek = edits.partition_point(|e| e.gap < mb.start);
    let mut sk = selects.partition_point(|s| s.gap < mb.start);

    for i in mb.start..mb.end {
        while ek < edits.len() && edits[ek].gap == i {
            let mut e = edits[ek];
            ek += 1;
            // Sink moves into callee-saved registers or stack spill slots.
            match (e.from, e.to) {
                (Loc::Reg(src), Loc::Reg(dst)) if callee_saved.contains(dst) => {
                    if deferred_only.contains(src) {
                        return None;
                    }
                    let real_src = resolve_alias(src, alias);
                    if is_forbidden_reg(real_src, callee_saved) {
                        return None;
                    }
                    e.from = Loc::Reg(real_src);
                    deferred.push(DeferredOp::Edit(e));
                    if (dst.0 as usize) < 64 {
                        alias[dst.0 as usize] = Some(real_src);
                        owned_tmp[dst.0 as usize] = None;
                    }
                    deferred_only.remove(dst);
                    sunk_srcs.insert(real_src);
                    pinned_temps.insert(real_src);
                    continue;
                }
                (Loc::Reg(src), Loc::Stack(_)) => {
                    if deferred_only.contains(src) {
                        return None;
                    }
                    let real_src = resolve_alias(src, alias);
                    if is_forbidden_reg(real_src, callee_saved) {
                        return None;
                    }
                    e.from = Loc::Reg(real_src);
                    deferred.push(DeferredOp::Edit(e));
                    sunk_srcs.insert(real_src);
                    pinned_temps.insert(real_src);
                    continue;
                }
                (Loc::Remat(_), Loc::Reg(dst)) if callee_saved.contains(dst) => {
                    deferred.push(DeferredOp::Edit(e));
                    if (dst.0 as usize) < 64 {
                        alias[dst.0 as usize] = None;
                        owned_tmp[dst.0 as usize] = None;
                    }
                    deferred_only.insert(dst);
                    continue;
                }
                (Loc::Remat(_), Loc::Stack(_)) => {
                    deferred.push(DeferredOp::Edit(e));
                    continue;
                }
                _ => {}
            }
            // Non-sunk edit: must stay entirely in caller-saved registers.
            match e.from {
                Loc::Reg(src) => {
                    if deferred_only.contains(src) {
                        return None;
                    }
                    let real_src = resolve_alias(src, alias);
                    if is_forbidden_reg(real_src, callee_saved) {
                        return None;
                    }
                    e.from = Loc::Reg(real_src);
                }
                Loc::Stack(_) | Loc::RematBase(_, _) => return None,
                Loc::Remat(v) => {
                    let di = remat_def.get(v as usize).copied().unwrap_or(NONE);
                    if di == NONE || !remat_inst_frame_free(lc.insts[di as usize], &lc.call_infos, callee_saved) {
                        return None;
                    }
                }
                Loc::Scratch => {}
            }
            match e.to {
                Loc::Reg(dst) => {
                    if is_forbidden_reg(dst, callee_saved) || sunk_srcs.contains(dst) || deferred_only.contains(dst) {
                        return None;
                    }
                }
                Loc::Stack(_) | Loc::Remat(_) | Loc::RematBase(_, _) => return None,
                Loc::Scratch => {}
            }
            pre_edits.push(e);
        }

        while sk < selects.len() && selects[sk].gap == i {
            let mut s = selects[sk];
            sk += 1;
            let orig_dst = s.dst;
            let redirected = if let Some(tmp) = (orig_dst.0 < 64).then(|| owned_tmp[orig_dst.0 as usize]).flatten()
                && alias[orig_dst.0 as usize] == Some(tmp)
                && !deferred_only.contains(orig_dst)
                && !pinned_temps.contains(tmp)
            {
                s.dst = tmp;
                Some((orig_dst, tmp))
            } else if is_forbidden_reg(orig_dst, callee_saved) || sunk_srcs.contains(orig_dst) || deferred_only.contains(orig_dst) {
                return None;
            } else {
                None
            };
            match s.src {
                edge_csel::SelSrc::Reg(r) => {
                    if deferred_only.contains(r) {
                        return None;
                    }
                    let real = resolve_alias(r, alias);
                    if is_forbidden_reg(real, callee_saved) {
                        return None;
                    }
                    s.src = edge_csel::SelSrc::Reg(real);
                }
                edge_csel::SelSrc::Temp(t, v) => {
                    if is_forbidden_reg(t, callee_saved) || sunk_srcs.contains(t) || deferred_only.contains(t) {
                        return None;
                    }
                    let di = remat_def.get(v as usize).copied().unwrap_or(NONE);
                    if di == NONE || !remat_inst_frame_free(lc.insts[di as usize], &lc.call_infos, callee_saved) {
                        return None;
                    }
                }
                edge_csel::SelSrc::Zero | edge_csel::SelSrc::One | edge_csel::SelSrc::Ones => {}
            }
            if let Some((d, tmp)) = redirected {
                alias[d.0 as usize] = Some(tmp);
            }
            pre_selects.push(s);
        }

        let mut mi = lc.insts[i as usize];
        // Sink pure copies/constants/addresses/in-arg loads into callee-saved regs.
        match mi {
            MInst::Mov { rd, rm } if rd == rm => continue,
            MInst::Mov { rd, rm } if !rd.is_virtual() && !rm.is_virtual() && callee_saved.contains(rd.to_preg()) => {
                let sp = rm.to_preg();
                if deferred_only.contains(sp) { return None; }
                let real_src = resolve_alias(sp, alias);
                if is_forbidden_reg(real_src, callee_saved) { return None; }
                let dp = rd.to_preg();
                deferred.push(DeferredOp::Inst(MInst::Mov { rd, rm: Reg::preg(real_src) }));
                if (dp.0 as usize) < 64 {
                    alias[dp.0 as usize] = Some(real_src);
                    owned_tmp[dp.0 as usize] = None;
                }
                deferred_only.remove(dp);
                sunk_srcs.insert(real_src);
                pinned_temps.insert(real_src);
                continue;
            }
            MInst::FMov { rd, rn } if !rd.is_virtual() && !rn.is_virtual() && callee_saved.contains(rd.to_preg()) => {
                let sp = rn.to_preg();
                if deferred_only.contains(sp) { return None; }
                let real_src = resolve_alias(sp, alias);
                if is_forbidden_reg(real_src, callee_saved) { return None; }
                let dp = rd.to_preg();
                deferred.push(DeferredOp::Inst(MInst::FMov { rd, rn: Reg::preg(real_src) }));
                if (dp.0 as usize) < 64 {
                    alias[dp.0 as usize] = Some(real_src);
                    owned_tmp[dp.0 as usize] = None;
                }
                deferred_only.remove(dp);
                sunk_srcs.insert(real_src);
                pinned_temps.insert(real_src);
                continue;
            }
            MInst::VMov { rd, rn } if !rd.is_virtual() && !rn.is_virtual() && callee_saved.contains(rd.to_preg()) => {
                let sp = rn.to_preg();
                if deferred_only.contains(sp) { return None; }
                let real_src = resolve_alias(sp, alias);
                if is_forbidden_reg(real_src, callee_saved) { return None; }
                let dp = rd.to_preg();
                deferred.push(DeferredOp::Inst(MInst::VMov { rd, rn: Reg::preg(real_src) }));
                if (dp.0 as usize) < 64 {
                    alias[dp.0 as usize] = Some(real_src);
                    owned_tmp[dp.0 as usize] = None;
                }
                deferred_only.remove(dp);
                sunk_srcs.insert(real_src);
                pinned_temps.insert(real_src);
                continue;
            }
            MInst::LoadConst { rd, .. }
            | MInst::FpuLoadConst { rd, .. }
            | MInst::VecLoadConst { rd, .. }
            | MInst::SymbolAddr { rd, .. }
            | MInst::Load { rd, mem: AMode::InArg { .. }, .. }
                if !rd.is_virtual() && callee_saved.contains(rd.to_preg()) =>
            {
                let dp = rd.to_preg();
                deferred.push(DeferredOp::Inst(mi));
                if (dp.0 as usize) < 64 {
                    alias[dp.0 as usize] = None;
                    owned_tmp[dp.0 as usize] = None;
                }
                deferred_only.insert(dp);
                continue;
            }
            MInst::StackAddr { rd, .. } if !rd.is_virtual() && !sunk_srcs.contains(rd.to_preg()) => {
                let dp = rd.to_preg();
                if dp == SP || dp == FP || dp == LR {
                    return None;
                }
                deferred.push(DeferredOp::Inst(mi));
                if (dp.0 as usize) < 64 {
                    alias[dp.0 as usize] = None;
                    owned_tmp[dp.0 as usize] = None;
                }
                deferred_only.insert(dp);
                continue;
            }
            _ => {}
        }

        if !rewrite_pre_inst(&mut mi, &lc.call_infos, callee_saved, alias, *deferred_only, Some((sunk_srcs, pinned_temps, free_temps, owned_tmp, deferred)), None) {
            return None;
        }
        pre_insts.push((i, mi));
    }

    Some(PreBlock { orig_li: li, emit_label, edits: pre_edits, selects: pre_selects, insts: pre_insts })
}

/// Verify and rewrite an early-return block `li` under the incoming `alias` /
/// `deferred_only` state. Returns the rewritten `PreBlock` and the outgoing
/// `alias` state (for multi-block early-return paths).
#[allow(clippy::too_many_arguments)]
fn analyze_ret_block(
    lc: &LowerCtx,
    li: usize,
    emit_label: u32,
    edits: &[Edit],
    remat_def: &[u32],
    selects: &[edge_csel::Select],
    callee_saved: PRegSet,
    mut alias: AliasMap,
    mut owned: AliasMap,
    deferred_only: PRegSet,
    allow_owned_ret_def: bool,
) -> Option<(PreBlock, AliasMap, AliasMap)> {
    let mb = &lc.mblocks[li];
    if mb.end <= mb.start {
        return None;
    }
    let mut pre_edits = Vec::new();
    let mut pre_selects = Vec::new();
    let mut pre_insts = Vec::with_capacity((mb.end - mb.start) as usize);

    let mut ek = edits.partition_point(|e| e.gap < mb.start);
    let mut sk = selects.partition_point(|s| s.gap < mb.start);

    for i in mb.start..mb.end {
        while ek < edits.len() && edits[ek].gap == i {
            let mut e = edits[ek];
            ek += 1;
            match e.from {
                Loc::Reg(src) => {
                    if deferred_only.contains(src) { return None; }
                    let real = resolve_alias(src, &alias);
                    if is_forbidden_reg(real, callee_saved) { return None; }
                    e.from = Loc::Reg(real);
                }
                Loc::Stack(_) | Loc::RematBase(_, _) => return None,
                Loc::Remat(v) => {
                    let di = remat_def.get(v as usize).copied().unwrap_or(NONE);
                    if di == NONE || !remat_inst_frame_free(lc.insts[di as usize], &lc.call_infos, callee_saved) {
                        return None;
                    }
                }
                Loc::Scratch => {}
            }
            match e.to {
                Loc::Reg(dst) => {
                    if is_forbidden_reg(dst, callee_saved) || deferred_only.contains(dst) { return None; }
                    clear_alias_source(&mut alias, dst);
                    clear_alias_source(&mut owned, dst);
                }
                Loc::Stack(_) | Loc::Remat(_) | Loc::RematBase(_, _) => return None,
                Loc::Scratch => {}
            }
            pre_edits.push(e);
        }

        while sk < selects.len() && selects[sk].gap == i {
            let mut s = selects[sk];
            sk += 1;
            if is_forbidden_reg(s.dst, callee_saved) || deferred_only.contains(s.dst) {
                return None;
            }
            match s.src {
                edge_csel::SelSrc::Reg(r) => {
                    if deferred_only.contains(r) { return None; }
                    let real = resolve_alias(r, &alias);
                    if is_forbidden_reg(real, callee_saved) { return None; }
                    s.src = edge_csel::SelSrc::Reg(real);
                }
                edge_csel::SelSrc::Temp(t, v) => {
                    if is_forbidden_reg(t, callee_saved) || deferred_only.contains(t) { return None; }
                    let di = remat_def.get(v as usize).copied().unwrap_or(NONE);
                    if di == NONE || !remat_inst_frame_free(lc.insts[di as usize], &lc.call_infos, callee_saved) {
                        return None;
                    }
                    clear_alias_source(&mut alias, t);
                    clear_alias_source(&mut owned, t);
                }
                edge_csel::SelSrc::Zero | edge_csel::SelSrc::One | edge_csel::SelSrc::Ones => {}
            }
            clear_alias_source(&mut alias, s.dst);
            clear_alias_source(&mut owned, s.dst);
            pre_selects.push(s);
        }

        let mut mi = lc.insts[i as usize];
        let ret_owned_arg = allow_owned_ret_def.then_some(&mut owned);
        if !rewrite_pre_inst(&mut mi, &lc.call_infos, callee_saved, &mut alias, deferred_only, None, ret_owned_arg) {
            return None;
        }
        pre_insts.push((i, mi));
    }

    Some((PreBlock { orig_li: li, emit_label, edits: pre_edits, selects: pre_selects, insts: pre_insts }, alias, owned))
}

/// Quick structural check: can block `li` possibly be part of `ret_only`
/// (ignoring callee-save reads, which are validated against the guard's
/// `alias` map once the guard chain is known)?
#[allow(clippy::too_many_arguments)]
fn block_ret_candidate(
    lc: &LowerCtx,
    li: usize,
    edits: &[Edit],
    remat_def: &[u32],
    selects: &[edge_csel::Select],
    callee_saved: PRegSet,
    allow_owned_ret_def: bool,
    saw_cs_def: &mut bool,
) -> bool {
    let mb = &lc.mblocks[li];
    if mb.end <= mb.start {
        return false;
    }
    for i in mb.start..mb.end {
        let mi = lc.insts[i as usize];
        match mi {
            MInst::Call { .. }
            | MInst::CallInd { .. }
            | MInst::Invoke { .. }
            | MInst::TailCall { .. }
            | MInst::TailCallInd { .. }
            | MInst::TlsAddr { .. }
            | MInst::StackAddr { .. }
            | MInst::JumpTable { .. }
            | MInst::Raw { .. }
            | MInst::VecLdSt { .. }
            | MInst::Trap { .. } => return false,
            MInst::Load { mem: AMode::Slot { .. } | AMode::OutArg { .. } | AMode::InArg { .. }, .. }
            | MInst::Store { mem: AMode::Slot { .. } | AMode::OutArg { .. } | AMode::InArg { .. }, .. }
            | MInst::LoadPair { mem: AMode::Slot { .. } | AMode::OutArg { .. } | AMode::InArg { .. }, .. }
            | MInst::StorePair { mem: AMode::Slot { .. } | AMode::OutArg { .. } | AMode::InArg { .. }, .. } => return false,
            MInst::MemInline { dst: Place::Slot { .. }, .. } | MInst::MemInline { src: Place::Slot { .. }, .. } => return false,
            _ => {}
        }
        let mut bad = false;
        let mut def_count = 0usize;
        let mut cs_gpr_def = false;
        mi.visit_operands_ref(&lc.call_infos, |r, kind| {
            if r.is_virtual() {
                bad = true;
                return;
            }
            let p = r.to_preg();
            match kind {
                OperandKind::Def => {
                    def_count += 1;
                    if is_forbidden_reg(p, callee_saved) {
                        if allow_owned_ret_def && (19..=28).contains(&p.0) {
                            cs_gpr_def = true;
                        } else {
                            bad = true;
                        }
                    }
                }
                OperandKind::EarlyDef => {
                    def_count += 1;
                    if is_forbidden_reg(p, callee_saved) {
                        bad = true;
                    }
                }
                OperandKind::Use => {}
            }
        });
        if bad || (cs_gpr_def && def_count != 1) {
            return false;
        }
        if cs_gpr_def {
            *saw_cs_def = true;
        }
    }
    let mut ek = edits.partition_point(|e| e.gap < mb.start);
    while ek < edits.len() && edits[ek].gap < mb.end {
        let e = edits[ek];
        if matches!(e.from, Loc::Stack(_) | Loc::RematBase(_, _))
            || matches!(e.to, Loc::Stack(_) | Loc::Remat(_) | Loc::RematBase(_, _))
        {
            return false;
        }
        if let Loc::Reg(dst) = e.to && is_forbidden_reg(dst, callee_saved) {
            return false;
        }
        if let Loc::Remat(v) = e.from {
            let di = remat_def.get(v as usize).copied().unwrap_or(NONE);
            if di == NONE || !remat_inst_frame_free(lc.insts[di as usize], &lc.call_infos, callee_saved) {
                return false;
            }
        }
        ek += 1;
    }
    let mut sk = selects.partition_point(|s| s.gap < mb.start);
    while sk < selects.len() && selects[sk].gap < mb.end {
        if is_forbidden_reg(selects[sk].dst, callee_saved) {
            return false;
        }
        sk += 1;
    }
    true
}

fn push_unique(v: &mut Vec<u32>, x: u32) {
    if !v.contains(&x) {
        v.push(x);
    }
}

/// G4.1 (`wave31_forge_zero_risk.lean` T27): verify that no synchronous
/// unwind-capable instruction or stack-slot access appears in any pre-prologue
/// or early-return block.
#[cfg(debug_assertions)]
fn debug_assert_pre_blocks_frame_free(p: &ShrinkWrapPlan) {
    for pb in &p.pre_blocks {
        for &(_, mi) in &pb.insts {
            debug_assert!(
                !matches!(
                    mi,
                    MInst::Call { .. }
                        | MInst::CallInd { .. }
                        | MInst::Invoke { .. }
                        | MInst::TailCall { .. }
                        | MInst::TailCallInd { .. }
                        | MInst::TlsAddr { .. }
                        | MInst::JumpTable { .. }
                        | MInst::Raw { .. }
                        | MInst::VecLdSt { .. }
                        | MInst::Trap { .. }
                        | MInst::Load { mem: AMode::Slot { .. } | AMode::OutArg { .. }, .. }
                        | MInst::Store { mem: AMode::Slot { .. } | AMode::OutArg { .. }, .. }
                        | MInst::LoadPair { mem: AMode::Slot { .. } | AMode::OutArg { .. }, .. }
                        | MInst::StorePair { mem: AMode::Slot { .. } | AMode::OutArg { .. }, .. }
                        | MInst::StackAddr { .. }
                ),
                "shrink-wrap pre-block contains non-frame-free instruction: {mi:?}"
            );
        }
    }
}

pub(super) fn plan(
    lc: &LowerCtx,
    frame: &Frame,
    forward: &[u32],
    edits: &[Edit],
    remat_def: &[u32],
    selects: &[edge_csel::Select],
    live: &[usize],
) -> Option<ShrinkWrapPlan> {
    if !enabled() || !frame.needs_frame || frame.ms || frame.varargs_home != 0 || lc.canary_slot.is_some() || live.len() < 2 {
        return None;
    }
    // Wave 31 Pillar 4 (`wave31_forge_zero_risk.lean` T27–T28): enable
    // early-return owned-scratch def redirection on both ELF and Mach-O
    // (`lc.darwin`), falling back to `false` only if a newly admitted candidate
    // prevented a valid plan.
    let mut saw_cs_def = false;
    if let Some(p) = plan_inner(lc, forward, edits, remat_def, selects, live, true, &mut saw_cs_def) {
        #[cfg(debug_assertions)]
        debug_assert_pre_blocks_frame_free(&p);
        return Some(p);
    }
    if !saw_cs_def {
        return None;
    }
    let mut ignored = false;
    let res = plan_inner(lc, forward, edits, remat_def, selects, live, false, &mut ignored);
    #[cfg(debug_assertions)]
    if let Some(ref p) = res {
        debug_assert_pre_blocks_frame_free(p);
    }
    res
}

#[allow(clippy::too_many_arguments)]
fn plan_inner(
    lc: &LowerCtx,
    forward: &[u32],
    edits: &[Edit],
    remat_def: &[u32],
    selects: &[edge_csel::Select],
    live: &[usize],
    allow_owned_ret_def: bool,
    saw_cs_def: &mut bool,
) -> Option<ShrinkWrapPlan> {
    let callee_saved = regs::callee_saved();
    // Zero-allocation fast reject: the entry block must not immediately execute
    // a call, stack-slot access, jump table, or trap, and there must be at
    // least one frame-free `Ret` block in the function.
    {
        let entry_mb = &lc.mblocks[live[0]];
        if entry_mb.end <= entry_mb.start {
            return None;
        }
        for i in entry_mb.start..entry_mb.end {
            match lc.insts[i as usize] {
                MInst::Call { .. }
                | MInst::CallInd { .. }
                | MInst::Invoke { .. }
                | MInst::TailCall { .. }
                | MInst::TailCallInd { .. }
                | MInst::TlsAddr { .. }
                | MInst::JumpTable { .. }
                | MInst::Raw { .. }
                | MInst::VecLdSt { .. }
                | MInst::Trap { .. }
                | MInst::Ret { .. } => return None,
                MInst::Load { mem: AMode::Slot { .. } | AMode::OutArg { .. }, .. }
                | MInst::Store { mem: AMode::Slot { .. } | AMode::OutArg { .. }, .. }
                | MInst::LoadPair { mem: AMode::Slot { .. } | AMode::OutArg { .. }, .. }
                | MInst::StorePair { mem: AMode::Slot { .. } | AMode::OutArg { .. }, .. }
                | MInst::MemInline { dst: Place::Slot { .. }, .. }
                | MInst::MemInline { src: Place::Slot { .. }, .. } => return None,
                _ => {}
            }
        }
        let has_ret_cand = live[1..].iter().any(|&li| {
            let mb = &lc.mblocks[li];
            mb.end > mb.start
                && matches!(lc.insts[mb.end as usize - 1], MInst::Ret { .. })
                && block_ret_candidate(lc, li, edits, remat_def, selects, callee_saved, allow_owned_ret_def, saw_cs_def)
        });
        if !has_ret_cand {
            return None;
        }
    }
    let num_ids = lc.num_mblock_ids as usize;
    let entry_id = lc.mblocks[live[0]].id;

    let mut index_of = vec![NONE; num_ids];
    for &li in live {
        index_of[lc.mblocks[li].id as usize] = li as u32;
    }
    let mut pads = vec![false; num_ids];
    for mb in &lc.mblocks {
        if mb.end > mb.start
            && let MInst::Invoke { pad, .. } = lc.insts[mb.end as usize - 1]
        {
            pads[forward[pad as usize] as usize] = true;
        }
    }

    let mut succs: Vec<Vec<u32>> = vec![Vec::new(); num_ids];
    let mut preds: Vec<Vec<u32>> = vec![Vec::new(); num_ids];
    for &li in live {
        let mb = &lc.mblocks[li];
        let id = mb.id;
        for i in mb.start..mb.end {
            match lc.insts[i as usize] {
                MInst::Jump { target } => push_unique(&mut succs[id as usize], forward[target as usize]),
                MInst::Invoke { normal, pad, .. } => {
                    push_unique(&mut succs[id as usize], forward[normal as usize]);
                    push_unique(&mut succs[id as usize], forward[pad as usize]);
                }
                MInst::CondBr { taken, not_taken, .. } => {
                    push_unique(&mut succs[id as usize], forward[taken as usize]);
                    push_unique(&mut succs[id as usize], forward[not_taken as usize]);
                }
                MInst::CmpBr3 { eq, lt, gt } => {
                    push_unique(&mut succs[id as usize], forward[eq as usize]);
                    push_unique(&mut succs[id as usize], forward[lt as usize]);
                    push_unique(&mut succs[id as usize], forward[gt as usize]);
                }
                MInst::JumpTable { start, len, .. } => {
                    for k in start..start + len {
                        push_unique(&mut succs[id as usize], forward[lc.jt_targets[k as usize] as usize]);
                    }
                }
                _ => {}
            }
        }
        for &s in &succs[id as usize] {
            push_unique(&mut preds[s as usize], id);
        }
    }

    if !preds[entry_id as usize].is_empty() || pads[entry_id as usize] {
        return None;
    }

    // Structural `ret_only` candidates (acyclic paths whose every exit is `Ret`).
    let mut ret_cand = vec![false; num_ids];
    for &li in live {
        let id = lc.mblocks[li].id as usize;
        if !pads[id] && block_ret_candidate(lc, li, edits, remat_def, selects, callee_saved, allow_owned_ret_def, saw_cs_def) {
            ret_cand[id] = true;
        }
    }
    let mut ret_only = vec![false; num_ids];
    for &li in live {
        let mb = &lc.mblocks[li];
        if ret_cand[mb.id as usize] && matches!(lc.insts[mb.end as usize - 1], MInst::Ret { .. }) {
            ret_only[mb.id as usize] = true;
        }
    }
    for _ in 0..4 {
        let mut changed = false;
        for &li in live {
            let id = lc.mblocks[li].id as usize;
            if ret_cand[id] && !ret_only[id] && !succs[id].is_empty() && succs[id].iter().all(|&s| ret_only[s as usize]) {
                ret_only[id] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    if ret_only[entry_id as usize] {
        return None;
    }

    // Collect scratch GPRs (`x9..=x15`) not touched by any `ret_only` block:
    // these are never live at function entry and safe to hold redirected
    // callee-saved defs (e.g. `ldr x21, [x0, #len]` -> `ldr x9, [x0, #len]`).
    let mut busy_temps = PRegSet::EMPTY;
    let mark_block_temps = |li: usize, busy: &mut PRegSet| {
        let mb = &lc.mblocks[li];
        for i in mb.start..mb.end {
            lc.insts[i as usize].visit_operands_ref(&lc.call_infos, |r, _| {
                if !r.is_virtual() {
                    busy.insert(r.to_preg());
                }
            });
        }
        let mut ek = edits.partition_point(|e| e.gap < mb.start);
        while ek < edits.len() && edits[ek].gap < mb.end {
            for loc in [edits[ek].from, edits[ek].to] {
                match loc {
                    Loc::Reg(p) | Loc::RematBase(_, Some(p)) => busy.insert(p),
                    Loc::Stack(_) | Loc::Scratch | Loc::Remat(_) | Loc::RematBase(_, None) => {}
                }
            }
            ek += 1;
        }
        let mut sk = selects.partition_point(|s| s.gap < mb.start);
        while sk < selects.len() && selects[sk].gap < mb.end {
            busy.insert(selects[sk].dst);
            match selects[sk].src {
                edge_csel::SelSrc::Reg(r) | edge_csel::SelSrc::Temp(r, _) => busy.insert(r),
                _ => {}
            }
            sk += 1;
        }
    };
    for &li in live {
        if ret_only[lc.mblocks[li].id as usize] {
            mark_block_temps(li, &mut busy_temps);
        }
    }

    // Greedily build the linear guard chain from `entry_id`, validating each
    // guard block with alias/sunk-move tracking as we go.
    let mut guards: Vec<u32> = Vec::new();
    let mut guard_blocks: Vec<PreBlock> = Vec::new();
    let mut guard_aliases: Vec<AliasMap> = Vec::new();
    let mut guard_owned: Vec<AliasMap> = Vec::new();
    let mut guard_deferred_only: Vec<PRegSet> = Vec::new();
    let mut guard_deferred_len: Vec<usize> = Vec::new();
    let mut in_guards = vec![false; num_ids];

    let mut alias: AliasMap = [None; 64];
    let mut owned_tmp: AliasMap = [None; 64];
    let mut deferred_only = PRegSet::EMPTY;
    let mut sunk_srcs = PRegSet::EMPTY;
    let mut pinned_temps = PRegSet::EMPTY;
    let mut deferred: Vec<DeferredOp> = Vec::new();

    let mut cur = entry_id;
    let mut any_ret = false;
    let mut best: Option<(usize, u32)> = None;

    while guards.len() < MAX_GUARD_BLOCKS {
        let li = index_of[cur as usize];
        if li == NONE || pads[cur as usize] {
            break;
        }
        mark_block_temps(li as usize, &mut busy_temps);
        let mut free_temps: Vec<PReg> = (9..=15).rev().map(regs::x).filter(|&p| !busy_temps.contains(p) && !sunk_srcs.contains(p)).collect();
        let saved_def_len = deferred.len();
        let Some(pb) = analyze_guard_block(
            lc,
            li as usize,
            cur,
            edits,
            remat_def,
            selects,
            callee_saved,
            &mut alias,
            &mut deferred_only,
            &mut sunk_srcs,
            &mut pinned_temps,
            &mut free_temps,
            &mut owned_tmp,
            &mut deferred,
        ) else {
            deferred.truncate(saved_def_len);
            break;
        };

        guards.push(cur);
        in_guards[cur as usize] = true;
        guard_blocks.push(pb);
        guard_aliases.push(alias);
        guard_owned.push(owned_tmp);
        guard_deferred_only.push(deferred_only);
        guard_deferred_len.push(deferred.len());

        let mut next_other = NONE;
        let mut other_count = 0usize;
        for &s in &succs[cur as usize] {
            if ret_only[s as usize] {
                any_ret = true;
            } else {
                next_other = s;
                other_count += 1;
            }
        }
        if other_count != 1 || next_other == NONE || in_guards[next_other as usize] || index_of[next_other as usize] == NONE {
            break;
        }
        if any_ret {
            best = Some((guards.len(), next_other));
        }
        if !ret_only[next_other as usize] && preds[next_other as usize].iter().all(|&p| in_guards[p as usize]) {
            cur = next_other;
        } else {
            break;
        }
    }

    let (guard_len, prologue_block) = best?;
    guards.truncate(guard_len);
    guard_blocks.truncate(guard_len);
    guard_aliases.truncate(guard_len);
    guard_owned.truncate(guard_len);
    guard_deferred_only.truncate(guard_len);
    deferred.truncate(guard_deferred_len[guard_len - 1]);
    in_guards.fill(false);
    for &g in &guards {
        in_guards[g as usize] = true;
    }

    // Collect `ret_closure` (all `ret_only` blocks reachable from `guards`).
    let mut ret_closure: Vec<u32> = Vec::new();
    let mut in_ret = vec![false; num_ids];
    for &g in guards.iter().rev() {
        let mut queue: std::collections::VecDeque<u32> = std::collections::VecDeque::new();
        for &s in &succs[g as usize] {
            if ret_only[s as usize] && !in_ret[s as usize] {
                in_ret[s as usize] = true;
                queue.push_back(s);
            }
        }
        while let Some(r) = queue.pop_front() {
            ret_closure.push(r);
            for &s in &succs[r as usize] {
                if ret_only[s as usize] && !in_ret[s as usize] {
                    in_ret[s as usize] = true;
                    queue.push_back(s);
                }
            }
        }
    }
    if ret_closure.is_empty() {
        return None;
    }

    // Blocks reachable after `prologue_block` (any shared `ret_closure` block
    // must be cloned so post-prologue returns still execute the epilogue).
    let mut body_reachable = vec![false; num_ids];
    let mut stack = vec![prologue_block];
    body_reachable[prologue_block as usize] = true;
    while let Some(b) = stack.pop() {
        for &s in &succs[b as usize] {
            if !body_reachable[s as usize] {
                body_reachable[s as usize] = true;
                stack.push(s);
            }
        }
    }
    let mut clone_insts = 0usize;
    for &r in &ret_closure {
        if body_reachable[r as usize] {
            let mb = &lc.mblocks[index_of[r as usize] as usize];
            clone_insts += (mb.end - mb.start) as usize;
            if clone_insts > MAX_CLONE_INSTS {
                return None;
            }
        }
    }

    let prologue_label = num_ids as u32;
    let mut next_label = prologue_label + 1;
    let mut clone_label = vec![NONE; num_ids];
    for &r in &ret_closure {
        if body_reachable[r as usize] {
            clone_label[r as usize] = next_label;
            next_label += 1;
        }
    }

    // Validate & rewrite every `ret_closure` block in topological order,
    // intersecting incoming aliases and unioning incoming `deferred_only` sets
    // across all reaching guard paths.
    let mut ret_in_alias: Vec<Option<AliasMap>> = vec![None; num_ids];
    let mut ret_in_owned: Vec<Option<AliasMap>> = vec![None; num_ids];
    let mut ret_in_deferred: Vec<PRegSet> = vec![PRegSet::EMPTY; num_ids];
    let intersect_alias = |a: &mut AliasMap, b: &AliasMap| {
        for k in 0..64 {
            if a[k] != b[k] {
                a[k] = None;
            }
        }
    };
    for (gi, &g) in guards.iter().enumerate() {
        for &s in &succs[g as usize] {
            if in_ret[s as usize] {
                match &mut ret_in_alias[s as usize] {
                    Some(cur) => intersect_alias(cur, &guard_aliases[gi]),
                    slot => *slot = Some(guard_aliases[gi]),
                }
                match &mut ret_in_owned[s as usize] {
                    Some(cur) => intersect_alias(cur, &guard_owned[gi]),
                    slot => *slot = Some(guard_owned[gi]),
                }
                ret_in_deferred[s as usize] = ret_in_deferred[s as usize].union(guard_deferred_only[gi]);
            }
        }
    }
    // Topological order over `ret_closure` (acyclic by construction).
    let mut ret_in_deg = vec![0usize; num_ids];
    for &r in &ret_closure {
        for &s in &succs[r as usize] {
            if in_ret[s as usize] {
                ret_in_deg[s as usize] += 1;
            }
        }
    }
    let mut topo_q: std::collections::VecDeque<u32> = ret_closure.iter().copied().filter(|&r| ret_in_deg[r as usize] == 0).collect();
    let mut ret_rewritten: Vec<Option<PreBlock>> = (0..num_ids).map(|_| None).collect();
    let mut visited_ret = 0usize;
    while let Some(r) = topo_q.pop_front() {
        visited_ret += 1;
        let in_al = ret_in_alias[r as usize]?;
        let in_ow = ret_in_owned[r as usize].unwrap_or([None; 64]);
        let def_only = ret_in_deferred[r as usize];
        let lbl = if clone_label[r as usize] != NONE { clone_label[r as usize] } else { r };
        let (pb, out_al, out_ow) = analyze_ret_block(
            lc,
            index_of[r as usize] as usize,
            lbl,
            edits,
            remat_def,
            selects,
            callee_saved,
            in_al,
            in_ow,
            def_only,
            allow_owned_ret_def,
        )?;
        ret_rewritten[r as usize] = Some(pb);
        for &s in &succs[r as usize] {
            if in_ret[s as usize] {
                match &mut ret_in_alias[s as usize] {
                    Some(cur) => intersect_alias(cur, &out_al),
                    slot => *slot = Some(out_al),
                }
                match &mut ret_in_owned[s as usize] {
                    Some(cur) => intersect_alias(cur, &out_ow),
                    slot => *slot = Some(out_ow),
                }
                ret_in_deferred[s as usize] = ret_in_deferred[s as usize].union(def_only);
                ret_in_deg[s as usize] -= 1;
                if ret_in_deg[s as usize] == 0 {
                    topo_q.push_back(s);
                }
            }
        }
    }
    if visited_ret != ret_closure.len() {
        return None;
    }

    let mut pre_forward = forward[..num_ids].to_vec();
    for dst in &mut pre_forward {
        let t = *dst;
        if t == prologue_block {
            *dst = prologue_label;
        } else if (t as usize) < num_ids && clone_label[t as usize] != NONE {
            *dst = clone_label[t as usize];
        }
    }
    for l in num_ids as u32..next_label {
        pre_forward.push(l);
    }

    let mut pre_blocks = Vec::with_capacity(guard_blocks.len() + ret_closure.len());
    pre_blocks.extend(guard_blocks);
    for &r in &ret_closure {
        pre_blocks.push(ret_rewritten[r as usize].take()?);
    }

    let mut post_blocks = Vec::with_capacity(live.len());
    post_blocks.push(index_of[prologue_block as usize] as usize);
    for &li in live {
        let id = lc.mblocks[li].id;
        if id == prologue_block || in_guards[id as usize] || (in_ret[id as usize] && !body_reachable[id as usize]) {
            continue;
        }
        post_blocks.push(li);
    }

    Some(ShrinkWrapPlan {
        pre_blocks,
        deferred,
        post_blocks,
        prologue_label,
        total_labels: next_label as usize,
        pre_forward,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inst::{AluOp, Cond, CondBrKind, Size};
    use crate::lower::MBlock;
    use forge_codegen::RelocTarget;
    use forge_ir::FuncId;

    fn test_frame() -> Frame {
        Frame {
            ms: false,
            probe_page: 16384,
            varargs_home: 0,
            needs_frame: true,
            pairs: vec![(regs::x(19), regs::x(20))],
            cs_size: 16,
            locals: 0,
            realign: 0,
            spill_base: 0,
        }
    }

    fn build_lc(blocks: &[(u32, &[MInst])]) -> (LowerCtx, Vec<u32>, Vec<usize>) {
        let mut lc = LowerCtx::default();
        lc.call_infos.push(CallInfo { uses: PRegSet::EMPTY.with(regs::x(0)), defs: PRegSet::EMPTY, clobbers: PRegSet::EMPTY });
        lc.call_infos.push(CallInfo { uses: PRegSet::EMPTY, defs: PRegSet::EMPTY, clobbers: PRegSet::EMPTY });
        let mut max_id = 0u32;
        for &(id, insts) in blocks {
            max_id = max_id.max(id + 1);
            let start = lc.insts.len() as u32;
            lc.insts.extend_from_slice(insts);
            let end = lc.insts.len() as u32;
            lc.mblocks.push(MBlock { id, start, end, ..MBlock::default() });
        }
        lc.num_mblock_ids = max_id;
        let forward: Vec<u32> = (0..max_id).collect();
        let live: Vec<usize> = (0..lc.mblocks.len()).collect();
        (lc, forward, live)
    }

    fn sim_guard_and_deferred(plan: &ShrinkWrapPlan, mut regs_val: [u64; 32], select_taken: bool) -> [u64; 32] {
        let pb = &plan.pre_blocks[0];
        let mut sk = 0usize;
        for &(orig_i, mi) in &pb.insts {
            while sk < pb.selects.len() && pb.selects[sk].gap <= orig_i {
                let s = pb.selects[sk];
                sk += 1;
                if select_taken {
                    regs_val[s.dst.0 as usize] = match s.src {
                        edge_csel::SelSrc::Reg(r) => regs_val[r.0 as usize],
                        edge_csel::SelSrc::Zero => 0,
                        edge_csel::SelSrc::One => 1,
                        edge_csel::SelSrc::Ones => u64::MAX,
                        edge_csel::SelSrc::Temp(_, _) => panic!("unexpected remat temp in sim"),
                    };
                }
            }
            match mi {
                MInst::AluRRImm12 { op: AluOp::Add, rd, rn, imm, lsl12, .. } => {
                    let v = if lsl12 { (imm as u64) << 12 } else { imm as u64 };
                    regs_val[rd.to_preg().0 as usize] = regs_val[rn.to_preg().0 as usize].wrapping_add(v);
                }
                MInst::Mov { rd, rm } => {
                    regs_val[rd.to_preg().0 as usize] = regs_val[rm.to_preg().0 as usize];
                }
                MInst::CondBr { .. } => {}
                other => panic!("unexpected pre inst in sim: {other:?}"),
            }
        }
        for op in &plan.deferred {
            match *op {
                DeferredOp::Inst(MInst::Mov { rd, rm }) => {
                    regs_val[rd.to_preg().0 as usize] = regs_val[rm.to_preg().0 as usize];
                }
                DeferredOp::Edit(Edit { from: Loc::Reg(src), to: Loc::Reg(dst), .. }) => {
                    regs_val[dst.0 as usize] = regs_val[src.0 as usize];
                }
                _ => panic!("unexpected deferred op in sim"),
            }
        }
        regs_val
    }

    #[test]
    fn redirect_sink_redirect_preserves_final_value() {
        let x0 = Reg::preg(regs::x(0));
        let x1 = Reg::preg(regs::x(1));
        let x2 = Reg::preg(regs::x(2));
        let x19 = Reg::preg(regs::x(19));
        let guard = [
            MInst::AluRRImm12 { op: AluOp::Add, sz: Size::X, rd: x19, rn: x0, imm: 1, lsl12: false },
            MInst::Mov { rd: x19, rm: x1 },
            MInst::AluRRImm12 { op: AluOp::Add, sz: Size::X, rd: x19, rn: x19, imm: 2, lsl12: false },
            MInst::CondBr { kind: CondBrKind::Zero(x2, Size::X), taken: 1, not_taken: 2 },
        ];
        let ret_blk = [MInst::Mov { rd: x0, rm: x1 }, MInst::Ret { info: 0 }];
        let body_blk = [MInst::Call { target: RelocTarget::Func(FuncId::new(0)), info: 1 }, MInst::Ret { info: 0 }];
        let (lc, forward, live) = build_lc(&[(0, &guard), (1, &ret_blk), (2, &body_blk)]);
        let frame = test_frame();

        let p = plan(&lc, &frame, &forward, &[], &[], &[], &live).expect("redirect -> sink -> redirect should shrink-wrap with a fresh temp");
        let mut init = [0u64; 32];
        init[0] = 100;
        init[1] = 10;
        init[2] = 1;
        let out = sim_guard_and_deferred(&p, init, false);
        assert_eq!(out[19], 12, "x19 must be x1 + 2 (12), not stale x1 (10)");
    }

    #[test]
    fn edge_select_rejects_stale_owned_tmp_after_sink_and_redirects_live_owned_tmp() {
        let x0 = Reg::preg(regs::x(0));
        let x1 = Reg::preg(regs::x(1));
        let x2 = Reg::preg(regs::x(2));
        let x19 = Reg::preg(regs::x(19));
        let ret_blk = [MInst::Mov { rd: x0, rm: x1 }, MInst::Ret { info: 0 }];
        let body_blk = [MInst::Call { target: RelocTarget::Func(FuncId::new(0)), info: 1 }, MInst::Ret { info: 0 }];
        let frame = test_frame();

        // After `mov x19, x1` sinks, `owned_tmp[x19]` is cleared so an edge select
        // targeting `x19` must not reuse the stale scratch register.
        let guard_after_sink = [
            MInst::AluRRImm12 { op: AluOp::Add, sz: Size::X, rd: x19, rn: x0, imm: 1, lsl12: false },
            MInst::Mov { rd: x19, rm: x1 },
            MInst::CondBr { kind: CondBrKind::Zero(x2, Size::X), taken: 1, not_taken: 2 },
        ];
        let (lc, forward, live) = build_lc(&[(0, &guard_after_sink), (1, &ret_blk), (2, &body_blk)]);
        let sel = [edge_csel::Select { gap: 2, dst: regs::x(19), src: edge_csel::SelSrc::Reg(regs::x(3)), cond: Cond::Eq }];
        assert!(plan(&lc, &frame, &forward, &[], &[], &sel, &live).is_none(), "csel targeting sunk callee-saved reg must not reuse stale owned_tmp");

        // Without an intervening sink, `owned_tmp[x19]` is live and unpinned:
        // redirecting the edge select updates the temp and yields the right value.
        let guard_live = [
            MInst::AluRRImm12 { op: AluOp::Add, sz: Size::X, rd: x19, rn: x0, imm: 1, lsl12: false },
            MInst::CondBr { kind: CondBrKind::Zero(x2, Size::X), taken: 1, not_taken: 2 },
        ];
        let (lc2, forward2, live2) = build_lc(&[(0, &guard_live), (1, &ret_blk), (2, &body_blk)]);
        let sel2 = [edge_csel::Select { gap: 1, dst: regs::x(19), src: edge_csel::SelSrc::Reg(regs::x(3)), cond: Cond::Eq }];
        let p = plan(&lc2, &frame, &forward2, &[], &[], &sel2, &live2).expect("csel on live owned_tmp should shrink-wrap");
        let mut init = [0u64; 32];
        init[0] = 100;
        init[3] = 77;
        assert_eq!(sim_guard_and_deferred(&p, init, true)[19], 77);
        assert_eq!(sim_guard_and_deferred(&p, init, false)[19], 101);
    }

    #[test]
    fn early_return_block_unions_deferred_only_across_guards() {
        let x0 = Reg::preg(regs::x(0));
        let x1 = Reg::preg(regs::x(1));
        let x9 = Reg::preg(regs::x(9));
        // guard0 -> ret_blk (deferred_only = {}) or guard1
        // guard1 sinks `StackAddr x9` (deferred_only = {x9}) -> ret_blk or body_blk
        // ret_blk reads x9 -> must be rejected because x9 is stale on the guard1 path.
        let guard0 = [MInst::CondBr { kind: CondBrKind::Zero(x0, Size::X), taken: 2, not_taken: 1 }];
        let guard1 = [
            MInst::StackAddr { rd: x9, slot: 0, off: 0 },
            MInst::CondBr { kind: CondBrKind::Zero(x1, Size::X), taken: 2, not_taken: 3 },
        ];
        let ret_blk = [MInst::Mov { rd: x0, rm: x9 }, MInst::Ret { info: 0 }];
        let body_blk = [MInst::Call { target: RelocTarget::Func(FuncId::new(0)), info: 1 }, MInst::Ret { info: 0 }];
        let (lc, forward, live) = build_lc(&[(0, &guard0), (1, &guard1), (2, &ret_blk), (3, &body_blk)]);
        let frame = test_frame();

        assert!(plan(&lc, &frame, &forward, &[], &[], &[], &live).is_none(), "ret block reading register sunk in guard1 must refuse shrink-wrap");
    }

    #[test]
    fn remat_base_edit_is_handled_soundly() {
        use forge_codegen::RegClass;

        let x0 = Reg::preg(regs::x(0));
        let x1 = Reg::preg(regs::x(1));
        let guard = [MInst::CondBr { kind: CondBrKind::Zero(x0, Size::X), taken: 1, not_taken: 2 }];
        let ret_blk = [MInst::Mov { rd: x0, rm: x1 }, MInst::Ret { info: 0 }];
        let body_blk = [MInst::Call { target: RelocTarget::Func(FuncId::new(0)), info: 1 }, MInst::Ret { info: 0 }];
        let (lc, forward, live) = build_lc(&[(0, &guard), (1, &ret_blk), (2, &body_blk)]);
        let frame = test_frame();

        // Guard edit with `Loc::RematBase(_, Some(reg))` declines shrink-wrapping cleanly.
        let guard_edit = [Edit { gap: 0, from: Loc::RematBase(0, Some(regs::x(0))), to: Loc::Reg(regs::x(9)), class: RegClass::Int }];
        assert!(plan(&lc, &frame, &forward, &guard_edit, &[], &[], &live).is_none());

        // Guard edit with `Loc::RematBase(_, None)` (scratch base) declines cleanly.
        let scratch_edit = [Edit { gap: 0, from: Loc::RematBase(0, None), to: Loc::Reg(regs::x(9)), class: RegClass::Int }];
        assert!(plan(&lc, &frame, &forward, &scratch_edit, &[], &[], &live).is_none());

        // Early-return edit with `Loc::RematBase(_, Some(reg))` declines cleanly.
        let ret_edit = [Edit { gap: 1, from: Loc::RematBase(0, Some(regs::x(1))), to: Loc::Reg(regs::x(0)), class: RegClass::Int }];
        assert!(plan(&lc, &frame, &forward, &ret_edit, &[], &[], &live).is_none());

        // Second guard block with `Loc::RematBase` stops guard extension and stays post-prologue.
        let guard0 = [MInst::CondBr { kind: CondBrKind::Zero(x0, Size::X), taken: 2, not_taken: 1 }];
        let guard1 = [MInst::CondBr { kind: CondBrKind::Zero(x1, Size::X), taken: 2, not_taken: 3 }];
        let (lc2, forward2, live2) = build_lc(&[(0, &guard0), (1, &guard1), (2, &ret_blk), (3, &body_blk)]);
        let g1_edit = [Edit { gap: 1, from: Loc::RematBase(0, Some(regs::x(9))), to: Loc::Reg(regs::x(10)), class: RegClass::Int }];
        let p = plan(&lc2, &frame, &forward2, &g1_edit, &[], &[], &live2).expect("guard0 alone should still shrink-wrap");
        assert!(p.post_blocks.contains(&1), "guard1 containing RematBase must stay post-prologue");
        assert!(
            p.pre_blocks.iter().all(|pb| pb.edits.iter().all(|e| !matches!(e.from, Loc::RematBase(_, _)))),
            "pre_blocks must not contain RematBase edits"
        );
    }

    #[test]
    fn wave30_owned_ret_def_vec_push_and_negative_guards() {
        let x0 = Reg::preg(regs::x(0));
        let x1 = Reg::preg(regs::x(1));
        let x2 = Reg::preg(regs::x(2));
        let x3 = Reg::preg(regs::x(3));
        let x19 = Reg::preg(regs::x(19));
        let x20 = Reg::preg(regs::x(20));
        let x21 = Reg::preg(regs::x(21));
        let frame = test_frame();

        // 1. Positive (`Vec::push` shape): guard loads `x21 = [x19, #16]` (redirected to `x9..=x15`),
        //    fast_ret updates `x21 += 1` and stores `[x19, #16] = x21`.
        let guard = [
            MInst::Mov { rd: x19, rm: x0 },
            MInst::Mov { rd: x20, rm: x1 },
            MInst::Load { op: crate::inst::LoadOp::X64, rd: x21, mem: AMode::RegOff { rn: x19, off: 16 } },
            MInst::CondBr { kind: CondBrKind::Zero(x2, Size::X), taken: 2, not_taken: 1 },
        ];
        let fast_ret = [
            MInst::Load { op: crate::inst::LoadOp::X64, rd: x3, mem: AMode::RegOff { rn: x19, off: 8 } },
            MInst::Store { op: crate::inst::StoreOp::X64, rt: x20, mem: AMode::RegReg { rn: x3, rm: x21, scaled: true } },
            MInst::AluRRImm12 { op: AluOp::Add, sz: Size::X, rd: x21, rn: x21, imm: 1, lsl12: false },
            MInst::Store { op: crate::inst::StoreOp::X64, rt: x21, mem: AMode::RegOff { rn: x19, off: 16 } },
            MInst::Ret { info: 1 },
        ];
        let slow_grow = [
            MInst::Call { target: RelocTarget::Func(FuncId::new(0)), info: 1 },
            MInst::Jump { target: 1 },
        ];
        let (lc, forward, live) = build_lc(&[(0, &guard), (1, &fast_ret), (2, &slow_grow)]);
        let p = plan(&lc, &frame, &forward, &[], &[], &[], &live).expect("Vec::push shape must shrink-wrap on ELF AArch64");
        let callee_saved = regs::callee_saved();
        for pb in &p.pre_blocks {
            for &(_, mi) in &pb.insts {
                mi.visit_operands_ref(&lc.call_infos, |r, _| {
                    assert!(!callee_saved.contains(r.to_preg()), "callee-saved reg leaked into pre_blocks: {mi:?}");
                });
            }
        }
        assert!(
            p.pre_blocks.iter().flat_map(|pb| &pb.insts).any(|&(_, mi)| {
                matches!(mi, MInst::AluRRImm12 { op: AluOp::Add, rd, rn, imm: 1, .. }
                    if rd == rn && (9..=15).contains(&rd.to_preg().0))
            }),
            "expected redirected `add x9..15, x9..15, #1` in pre_blocks"
        );
        assert!(
            p.deferred.iter().any(|d| matches!(d, DeferredOp::Inst(MInst::Mov { rd, rm })
                if *rd == x21 && (9..=15).contains(&rm.to_preg().0))),
            "deferred must restore x21 from its owned scratch temp"
        );

        // 2. Wave 31 Pillar 4 (Mach-O parity, G4.1–G4.3): identical shape ALSO shrink-wraps
        //    when `lc.darwin == true`, using caller-saved scratch regs x9..=x15 only (never x16..=x18)
        //    and producing the identical compact unwind encoding (`frame` untouched).
        let (mut lc_darwin, fwd_d, live_d) = build_lc(&[(0, &guard), (1, &fast_ret), (2, &slow_grow)]);
        lc_darwin.darwin = true;
        let pd = plan(&lc_darwin, &frame, &fwd_d, &[], &[], &[], &live_d)
            .expect("Mach-O must enable Wave 30.1 owned ret def redirection");
        for pb in &pd.pre_blocks {
            for &(_, mi) in &pb.insts {
                mi.visit_operands_ref(&lc_darwin.call_infos, |r, _| {
                    let p = r.to_preg();
                    assert!(!callee_saved.contains(p), "callee-saved reg leaked on Darwin: {mi:?}");
                    assert!(!(16..=18).contains(&p.0), "platform/IP reg x16..=x18 leaked on Darwin: {mi:?}");
                });
            }
        }
        assert_eq!(pd.post_blocks, p.post_blocks, "Darwin and ELF shrink-wrap plans must partition identically");

        // 2b. Wave 31 Pillar 4 (G4.3): Darwin function with `Invoke` + landing pad (LSDA shape)
        //     must keep `Invoke` and landing pad strictly in `post_blocks` and frame-free `pre_blocks`.
        let slow_invoke = [
            MInst::Call { target: RelocTarget::Func(FuncId::new(0)), info: 1 },
            MInst::Invoke { normal: 1, pad: 3, catch: true, noreturn: false },
        ];
        let lpad = [MInst::Ret { info: 0 }];
        let (mut lc_lsda, fwd_l, live_l) = build_lc(&[(0, &guard), (1, &fast_ret), (2, &slow_invoke), (3, &lpad)]);
        lc_lsda.darwin = true;
        let pl = plan(&lc_lsda, &frame, &fwd_l, &[], &[], &[], &live_l)
            .expect("Darwin LSDA function with frame-free guard+fast_ret must shrink-wrap");
        assert!(pl.post_blocks.contains(&2), "Invoke block must stay post-prologue");
        assert!(pl.post_blocks.contains(&3), "Landing pad must stay post-prologue");

        // 3. Negative (Astra 6 T2 counterexample): `mov x21, x0` is sunk (NOT owned_tmp),
        //    so `add x21, x21, #1; mov x0, x0; ret` MUST NOT redirect `x21 -> x0`.
        let guard_alias = [
            MInst::Mov { rd: x21, rm: x0 },
            MInst::CondBr { kind: CondBrKind::Zero(x1, Size::X), taken: 1, not_taken: 2 },
        ];
        let ret_clobber = [
            MInst::AluRRImm12 { op: AluOp::Add, sz: Size::X, rd: x21, rn: x21, imm: 1, lsl12: false },
            MInst::Mov { rd: x0, rm: x0 },
            MInst::Ret { info: 0 },
        ];
        let body = [MInst::Call { target: RelocTarget::Func(FuncId::new(0)), info: 1 }, MInst::Ret { info: 0 }];
        let (lc_a, fwd_a, live_a) = build_lc(&[(0, &guard_alias), (1, &ret_clobber), (2, &body)]);
        assert!(plan(&lc_a, &frame, &fwd_a, &[], &[], &[], &live_a).is_none(), "non-owned alias def must be rejected");

        // 4. Negative (competing alias): `x21` owns `x9`, `x20 = x21` also aliases `x9` -> reject.
        let guard_shared = [
            MInst::Load { op: crate::inst::LoadOp::X64, rd: x21, mem: AMode::RegOff { rn: x0, off: 16 } },
            MInst::Mov { rd: x20, rm: x21 },
            MInst::CondBr { kind: CondBrKind::Zero(x1, Size::X), taken: 1, not_taken: 2 },
        ];
        let ret_shared = [
            MInst::AluRRImm12 { op: AluOp::Add, sz: Size::X, rd: x21, rn: x21, imm: 1, lsl12: false },
            MInst::Mov { rd: x0, rm: x20 },
            MInst::Ret { info: 0 },
        ];
        let (lc_s, fwd_s, live_s) = build_lc(&[(0, &guard_shared), (1, &ret_shared), (2, &body)]);
        assert!(plan(&lc_s, &frame, &fwd_s, &[], &[], &[], &live_s).is_none(), "shared-alias temp def must be rejected");

        // 5. Fallback monotonicity: `guard0 -> ret_ok` / `guard1 -> ret_clobber` still shrink-wraps `guard0`.
        let g0 = [MInst::CondBr { kind: CondBrKind::Zero(x0, Size::X), taken: 2, not_taken: 1 }];
        let g1 = [
            MInst::Mov { rd: x21, rm: x0 },
            MInst::CondBr { kind: CondBrKind::Zero(x1, Size::X), taken: 3, not_taken: 4 },
        ];
        let ret_ok = [MInst::Mov { rd: x0, rm: x1 }, MInst::Ret { info: 0 }];
        let (lc_m, fwd_m, live_m) = build_lc(&[(0, &g0), (1, &g1), (2, &ret_ok), (3, &ret_clobber), (4, &body)]);
        let pm = plan(&lc_m, &frame, &fwd_m, &[], &[], &[], &live_m).expect("must fall back and shrink-wrap guard0");
        assert!(pm.post_blocks.contains(&1), "guard1 must remain post-prologue after fallback");

        // 6. Positive (`AMode` address operand using `x21` on owned def `x21 = ldr [x21]`):
        //    probing raw operands BEFORE `AMode` rewrite redirects both def and base to `x9..=x15`.
        let guard_x21 = [
            MInst::Load { op: crate::inst::LoadOp::X64, rd: x21, mem: AMode::RegOff { rn: x0, off: 16 } },
            MInst::CondBr { kind: CondBrKind::Zero(x1, Size::X), taken: 1, not_taken: 2 },
        ];
        let ret_amode = [
            MInst::Load { op: crate::inst::LoadOp::X64, rd: x21, mem: AMode::RegOff { rn: x21, off: 0 } },
            MInst::Mov { rd: x0, rm: x21 },
            MInst::Ret { info: 0 },
        ];
        let (lc_am, fwd_am, live_am) = build_lc(&[(0, &guard_x21), (1, &ret_amode), (2, &body)]);
        let p_am = plan(&lc_am, &frame, &fwd_am, &[], &[], &[], &live_am).expect("ldr x21, [x21] must redirect both def and base to owned temp");
        assert!(
            p_am.pre_blocks.iter().flat_map(|pb| &pb.insts).any(|&(_, mi)| {
                matches!(mi, MInst::Load { rd, mem: AMode::RegOff { rn, off: 0 }, .. }
                    if rd == rn && (9..=15).contains(&rd.to_preg().0))
            }),
            "expected `ldr x9..15, [x9..15]` in pre_blocks"
        );

        // 7. Negative (raw scratch overlap exhausting x9..=x15): if `ret` touches every scratch
        //    `x9..=x15`, no owned temp can be allocated and `x21` def declines.
        let mut ret_all_scratch = Vec::new();
        for r in 9..=15u8 {
            ret_all_scratch.push(MInst::AluRRImm12 { op: AluOp::Add, sz: Size::X, rd: x21, rn: x21, imm: 1, lsl12: false });
            ret_all_scratch.push(MInst::Mov { rd: x0, rm: Reg::preg(regs::x(r)) });
        }
        ret_all_scratch.push(MInst::Ret { info: 0 });
        let (lc_raw, fwd_raw, live_raw) = build_lc(&[(0, &guard_x21), (1, &ret_all_scratch), (2, &body)]);
        assert!(plan(&lc_raw, &frame, &fwd_raw, &[], &[], &[], &live_raw).is_none(), "exhausted scratch regs must reject");

        // 8. Negative (ownership loss at join in `ret_closure`).
        let gj0 = [MInst::CondBr { kind: CondBrKind::Zero(x0, Size::X), taken: 2, not_taken: 1 }];
        let gj1 = [
            MInst::Load { op: crate::inst::LoadOp::X64, rd: x21, mem: AMode::RegOff { rn: x0, off: 16 } },
            MInst::CondBr { kind: CondBrKind::Zero(x1, Size::X), taken: 2, not_taken: 3 },
        ];
        let ret_join = [
            MInst::AluRRImm12 { op: AluOp::Add, sz: Size::X, rd: x21, rn: x21, imm: 1, lsl12: false },
            MInst::Mov { rd: x0, rm: x21 },
            MInst::Ret { info: 0 },
        ];
        let (lc_j, fwd_j, live_j) = build_lc(&[(0, &gj0), (1, &gj1), (2, &ret_join), (3, &body)]);
        assert!(plan(&lc_j, &frame, &fwd_j, &[], &[], &[], &live_j).is_none(), "ownership lost at join must reject");

        // 9. Direct ownership-invalidation check on `analyze_ret_block`: seed `alias[x21] = Some(x9)`
        //    and `owned[x21] = Some(x9)` directly (bypassing `busy_temps`), then verify:
        //    (a) an edge select writing `x9` clears BOTH `out_alias[x21]` and `out_owned[x21]`,
        //    (b) an edit writing `x9` clears BOTH `out_alias[x21]` and `out_owned[x21]`,
        //    (c) a subsequent `add x21, x21, #1` after the select kill returns `None`.
        use forge_codegen::RegClass;
        let mut seeded_al: AliasMap = [None; 64];
        seeded_al[21] = Some(regs::x(9));
        let seeded_ow: AliasMap = seeded_al;
        let ret_only_ret = [MInst::Mov { rd: x0, rm: x1 }, MInst::Ret { info: 0 }];
        let (lc_sk1, _, _) = build_lc(&[(0, &ret_only_ret)]);
        let sel_kill_x9 = [edge_csel::Select { gap: 0, dst: regs::x(9), src: edge_csel::SelSrc::Reg(regs::x(2)), cond: Cond::Eq }];
        let (_, out_al1, out_ow1) = analyze_ret_block(
            &lc_sk1, 0, 0, &[], &[], &sel_kill_x9, callee_saved, seeded_al, seeded_ow, PRegSet::EMPTY, true,
        ).expect("select killing x9 with no later x21 use should clear ownership");
        assert_eq!(out_al1[21], None, "select writing x9 must clear alias[x21]");
        assert_eq!(out_ow1[21], None, "select writing x9 must clear owned[x21]");

        let edit_kill_x9 = [Edit { gap: 0, from: Loc::Reg(regs::x(2)), to: Loc::Reg(regs::x(9)), class: RegClass::Int }];
        let (_, out_al2, out_ow2) = analyze_ret_block(
            &lc_sk1, 0, 0, &edit_kill_x9, &[], &[], callee_saved, seeded_al, seeded_ow, PRegSet::EMPTY, true,
        ).expect("edit killing x9 with no later x21 use should clear ownership");
        assert_eq!(out_al2[21], None, "edit writing x9 must clear alias[x21]");
        assert_eq!(out_ow2[21], None, "edit writing x9 must clear owned[x21]");

        let ret_kill_then_def = [
            MInst::AluRRImm12 { op: AluOp::Add, sz: Size::X, rd: x21, rn: x21, imm: 1, lsl12: false },
            MInst::Ret { info: 0 },
        ];
        let (lc_sk3, _, _) = build_lc(&[(0, &ret_kill_then_def)]);
        assert!(
            analyze_ret_block(&lc_sk3, 0, 0, &[], &[], &sel_kill_x9, callee_saved, seeded_al, seeded_ow, PRegSet::EMPTY, true).is_none(),
            "x21 def after select killing x9 must be rejected"
        );

        // 10. Negative (`EarlyDef` on callee-saved reg declines).
        let ret_early = [
            MInst::VecTbl2 { rd: x21, a: x0, b: x1, ia: x2, ib: x3 },
            MInst::Ret { info: 0 },
        ];
        let (lc_ed, fwd_ed, live_ed) = build_lc(&[(0, &guard_x21), (1, &ret_early), (2, &body)]);
        assert!(plan(&lc_ed, &frame, &fwd_ed, &[], &[], &[], &live_ed).is_none(), "non-redirectable/atomic EarlyDef must reject");
    }
}
