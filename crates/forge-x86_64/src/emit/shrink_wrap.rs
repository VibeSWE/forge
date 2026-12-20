//! Machine-level shrink-wrapping for SysV x86-64 (ELF & Mach-O).
//!
//! Mirror of AArch64 shrink-wrapping: sinks pure callee-save moves, spills,
//! constants, addresses, and incoming-arg loads from an acyclic guard prefix
//! into `deferred` (emitted immediately after `em.prologue()`), rewriting reads
//! in the guard prefix and early-return blocks to the original caller-saved
//! source registers.
//!
//! Disabled on Win64 SEH (`frame.win64`) and stack-protector functions
//! (`lc.canary_slot.is_some()`).

use forge_codegen::{Edit, Loc, OperandKind, PReg, PRegSet, Reg};

use super::{Frame, NONE};
use crate::inst::{AMode, AluOp, CallInfo, MInst, Sz};
use crate::lower::LowerCtx;
use crate::regs::{self, RBP, RSP};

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
    pub insts: Vec<(u32, MInst)>,
}

pub(super) struct ShrinkWrapPlan {
    /// Emitted pre-prologue blocks in emission order (alias-rewritten, sunk
    /// ops removed).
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

type AliasMap = [Option<PReg>; 32];
type ImmMap = [Option<(Sz, u64)>; 32];

#[inline]
fn is_forbidden_reg(p: PReg, callee_saved: PRegSet) -> bool {
    p == RSP || p == RBP || callee_saved.contains(p)
}

#[inline]
fn resolve_alias(p: PReg, alias: &AliasMap) -> PReg {
    if (p.0 as usize) < 32 { alias[p.0 as usize].unwrap_or(p) } else { p }
}

fn clear_alias_source(alias: &mut AliasMap, src: PReg) {
    for slot in alias.iter_mut() {
        if *slot == Some(src) {
            *slot = None;
        }
    }
}

fn remat_inst_frame_free(mut mi: MInst, infos: &[CallInfo], callee_saved: PRegSet) -> bool {
    if matches!(mi, MInst::StackAddr { .. }) {
        return false;
    }
    let mut bad = false;
    mi.visit_operands(infos, &mut |r, _| {
        if r.is_virtual() || is_forbidden_reg(r.to_preg(), callee_saved) {
            bad = true;
        }
    });
    !bad
}

fn rewrite_amode(mem: &mut AMode, callee_saved: PRegSet, alias: &AliasMap, deferred_only: PRegSet) -> bool {
    match mem {
        AMode::Base { base, .. } => {
            if base.is_virtual() { return false; }
            let p = base.to_preg();
            if deferred_only.contains(p) { return false; }
            let r = resolve_alias(p, alias);
            if is_forbidden_reg(r, callee_saved) { return false; }
            *base = Reg::preg(r);
            true
        }
        AMode::Index { base, index, .. } => {
            for reg in [base, index] {
                if reg.is_virtual() { return false; }
                let p = reg.to_preg();
                if deferred_only.contains(p) { return false; }
                let r = resolve_alias(p, alias);
                if is_forbidden_reg(r, callee_saved) { return false; }
                *reg = Reg::preg(r);
            }
            true
        }
        AMode::Slot { .. } | AMode::SlotIndex { .. } | AMode::OutArg { .. } | AMode::InArg { .. } | AMode::Spill(_) => false,
    }
}

type GuardTemps<'a> = (&'a mut PRegSet, &'a PRegSet, &'a mut Vec<PReg>, &'a mut AliasMap, &'a mut Vec<DeferredOp>);

fn rewrite_pre_inst(
    mi: &mut MInst,
    infos: &[CallInfo],
    callee_saved: PRegSet,
    alias: &mut AliasMap,
    deferred_only: PRegSet,
    mut guard_temps: Option<GuardTemps<'_>>,
) -> bool {
    match mi {
        MInst::Call { .. }
        | MInst::CallInd { .. } | MInst::CallIndMem { .. }
        | MInst::RawCall { .. }
        | MInst::Asm { .. }
        | MInst::Invoke { .. }
        | MInst::TailCall { .. }
        | MInst::TailCallInd { .. } | MInst::TailCallIndMem { .. }
        | MInst::TlsAddr { .. }
        | MInst::StackAddr { .. }
        | MInst::JumpTable { .. }
        | MInst::LoadFs { .. }
        | MInst::TlsLoad { .. }
        | MInst::TlsStore { .. }
        | MInst::Trap { .. } => return false,
        MInst::AluMem { mem, .. }
        | MInst::AluMemImm { mem, .. }
        | MInst::AluMemReg { mem, .. }
        | MInst::Crc32Mem { mem, .. }
        | MInst::ImulMemImm { mem, .. }
        | MInst::CmpMemImm { mem, .. }
        | MInst::CmpMem { mem, .. } | MInst::CmpMemRev { mem, .. }
        | MInst::FCmpMem { mem, .. }
        | MInst::TestMem { mem, .. }
        | MInst::TestMemImm { mem, .. }
        | MInst::Lea { mem, .. }
        | MInst::Load { mem, .. }
        | MInst::Store { mem, .. }
        | MInst::StoreImm { mem, .. }
        | MInst::VAluMem { mem, .. }
        | MInst::VConcatMem { mem, .. }
        | MInst::VHalfHiStore { mem, .. }
        | MInst::VexAluMem256 { mem, .. }
        | MInst::VexUnMem256 { mem, .. }
        | MInst::VUnMem { mem, .. }
        | MInst::VexBroadcastMem { mem, .. }
        | MInst::VexMaskLoad { mem, .. }
        | MInst::VexMaskStore { mem, .. }
        | MInst::EvexTernMem { mem, .. }
        | MInst::EvexMem { mem, .. }
        | MInst::EvexMaskLoad { mem, .. }
        | MInst::EvexMaskStore { mem, .. }
        | MInst::LockCmpxchg { mem, .. }
        | MInst::LockXadd { mem, .. }
        | MInst::Xchg { mem, .. }
        | MInst::AtomicRmwLoop { mem, .. }
        | MInst::Prefetch { mem, .. } => {
            if !rewrite_amode(mem, callee_saved, alias, deferred_only) {
                return false;
            }
        }
        MInst::MemCopy256 { dst, src } => {
            if !rewrite_amode(dst, callee_saved, alias, deferred_only)
                || !rewrite_amode(src, callee_saved, alias, deferred_only)
            {
                return false;
            }
        }
        MInst::Ret { info }
            if infos[*info as usize].uses.iter().any(|p| is_forbidden_reg(p, callee_saved) || deferred_only.contains(p)) =>
        {
            return false;
        }
        _ => {}
    }

    let mut cs_def: Option<PReg> = None;
    let mut def_count = 0usize;
    let mut has_early_def = false;
    let mut probe = *mi;
    probe.visit_operands(infos, &mut |r, kind| {
        if r.is_virtual() {
            return;
        }
        let p = r.to_preg();
        match kind {
            OperandKind::Def => {
                def_count += 1;
                if callee_saved.contains(p) && p.0 < 16 && p != RBP && p != RSP {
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
    let redirect: Option<(PReg, PReg)> = if let (Some(d), Some((sunk_srcs, pinned_temps, free_temps, owned_tmp, deferred))) = (cs_def, guard_temps.as_mut())
        && def_count == 1
        && !has_early_def
        && !deferred_only.contains(d)
    {
        if let Some(existing) = owned_tmp[d.0 as usize]
            && alias[d.0 as usize] == Some(existing)
            && !pinned_temps.contains(existing)
        {
            Some((d, existing))
        } else if let Some(tmp) = free_temps.pop() {
            owned_tmp[d.0 as usize] = Some(tmp);
            sunk_srcs.insert(tmp);
            deferred.push(DeferredOp::Inst(MInst::Mov { rd: Reg::preg(d), rm: Reg::preg(tmp) }));
            Some((d, tmp))
        } else {
            None
        }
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
    } else if guard_temps.is_none() {
        for d in defs.iter() {
            clear_alias_source(alias, d);
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn analyze_guard_block(
    lc: &LowerCtx,
    li: usize,
    emit_label: u32,
    edits: &[Edit],
    remat_def: &[u32],
    callee_saved: PRegSet,
    alias: &mut AliasMap,
    deferred_only: &mut PRegSet,
    deferred_imm: &mut ImmMap,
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
    let mut pre_insts = Vec::with_capacity((mb.end - mb.start) as usize);
    let mut ek = edits.partition_point(|e| e.gap < mb.start);

    for i in mb.start..mb.end {
        while ek < edits.len() && edits[ek].gap == i {
            let mut e = edits[ek];
            ek += 1;
            match (e.from, e.to) {
                (Loc::Reg(src), Loc::Reg(dst)) if callee_saved.contains(dst) => {
                    if deferred_only.contains(src) { return None; }
                    let real_src = resolve_alias(src, alias);
                    if is_forbidden_reg(real_src, callee_saved) { return None; }
                    e.from = Loc::Reg(real_src);
                    deferred.push(DeferredOp::Edit(e));
                    if (dst.0 as usize) < 32 {
                        alias[dst.0 as usize] = Some(real_src);
                        owned_tmp[dst.0 as usize] = None;
                        deferred_imm[dst.0 as usize] = None;
                    }
                    deferred_only.remove(dst);
                    sunk_srcs.insert(real_src);
                    pinned_temps.insert(real_src);
                    continue;
                }
                (Loc::Reg(src), Loc::Stack(_)) => {
                    if deferred_only.contains(src) { return None; }
                    let real_src = resolve_alias(src, alias);
                    if is_forbidden_reg(real_src, callee_saved) { return None; }
                    e.from = Loc::Reg(real_src);
                    deferred.push(DeferredOp::Edit(e));
                    sunk_srcs.insert(real_src);
                    pinned_temps.insert(real_src);
                    continue;
                }
                (Loc::Remat(v), Loc::Reg(dst)) if callee_saved.contains(dst) => {
                    deferred.push(DeferredOp::Edit(e));
                    if (dst.0 as usize) < 32 {
                        alias[dst.0 as usize] = None;
                        owned_tmp[dst.0 as usize] = None;
                        let di = remat_def.get(v as usize).copied().unwrap_or(NONE);
                        deferred_imm[dst.0 as usize] = if di != NONE {
                            match lc.insts[di as usize] {
                                MInst::MovImm { sz, value, .. } => Some((sz, value)),
                                _ => None,
                            }
                        } else {
                            None
                        };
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
            match e.from {
                Loc::Reg(src) => {
                    if deferred_only.contains(src) { return None; }
                    let real = resolve_alias(src, alias);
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
                    if is_forbidden_reg(dst, callee_saved) || sunk_srcs.contains(dst) || deferred_only.contains(dst) {
                        return None;
                    }
                }
                Loc::Stack(_) | Loc::Remat(_) | Loc::RematBase(_, _) => return None,
                Loc::Scratch => {}
            }
            pre_edits.push(e);
        }

        let mut mi = lc.insts[i as usize];
        match mi {
            MInst::Mov { rd, rm } if rd == rm => continue,
            MInst::Mov { rd, rm } if !rd.is_virtual() && !rm.is_virtual() && callee_saved.contains(rd.to_preg()) => {
                let sp = rm.to_preg();
                if deferred_only.contains(sp) { return None; }
                let real_src = resolve_alias(sp, alias);
                if is_forbidden_reg(real_src, callee_saved) { return None; }
                let dp = rd.to_preg();
                deferred.push(DeferredOp::Inst(MInst::Mov { rd, rm: Reg::preg(real_src) }));
                if (dp.0 as usize) < 32 {
                    alias[dp.0 as usize] = Some(real_src);
                    owned_tmp[dp.0 as usize] = None;
                    deferred_imm[dp.0 as usize] = None;
                }
                deferred_only.remove(dp);
                sunk_srcs.insert(real_src);
                pinned_temps.insert(real_src);
                continue;
            }
            MInst::MovImm { rd, .. }
            | MInst::FConst { rd, .. }
            | MInst::VConst { rd, .. }
            | MInst::VConst256 { rd, .. }
            | MInst::VConst512 { rd, .. }
            | MInst::SymbolAddr { rd, .. }
            | MInst::Load { rd, mem: AMode::InArg { .. }, .. }
                if !rd.is_virtual() && callee_saved.contains(rd.to_preg()) =>
            {
                let dp = rd.to_preg();
                deferred.push(DeferredOp::Inst(mi));
                if (dp.0 as usize) < 32 {
                    alias[dp.0 as usize] = None;
                    owned_tmp[dp.0 as usize] = None;
                    deferred_imm[dp.0 as usize] = match mi {
                        MInst::MovImm { sz, value, .. } => Some((sz, value)),
                        _ => None,
                    };
                }
                deferred_only.insert(dp);
                continue;
            }
            MInst::StackAddr { rd, .. } if !rd.is_virtual() && !sunk_srcs.contains(rd.to_preg()) => {
                let dp = rd.to_preg();
                if dp == RSP || dp == RBP { return None; }
                deferred.push(DeferredOp::Inst(mi));
                if (dp.0 as usize) < 32 {
                    alias[dp.0 as usize] = None;
                    owned_tmp[dp.0 as usize] = None;
                    deferred_imm[dp.0 as usize] = None;
                }
                deferred_only.insert(dp);
                continue;
            }
            _ => {}
        }

        if !rewrite_pre_inst(&mut mi, &lc.call_infos, callee_saved, alias, *deferred_only, Some((sunk_srcs, pinned_temps, free_temps, owned_tmp, deferred))) {
            return None;
        }
        pre_insts.push((i, mi));
    }

    Some(PreBlock { orig_li: li, emit_label, edits: pre_edits, insts: pre_insts })
}

#[allow(clippy::too_many_arguments)]
fn analyze_ret_block(
    lc: &LowerCtx,
    li: usize,
    emit_label: u32,
    edits: &[Edit],
    remat_def: &[u32],
    callee_saved: PRegSet,
    mut alias: AliasMap,
    deferred_only: PRegSet,
    deferred_imm: &ImmMap,
) -> Option<(PreBlock, AliasMap)> {
    let mb = &lc.mblocks[li];
    if mb.end <= mb.start {
        return None;
    }
    let mut pre_edits = Vec::new();
    let mut pre_insts = Vec::with_capacity((mb.end - mb.start) as usize);
    let mut ek = edits.partition_point(|e| e.gap < mb.start);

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
                }
                Loc::Stack(_) | Loc::Remat(_) | Loc::RematBase(_, _) => return None,
                Loc::Scratch => {}
            }
            pre_edits.push(e);
        }

        let mut mi = lc.insts[i as usize];
        // Simplify reads of callee-saved registers that hold a sunk constant
        // on the early-return path (e.g. a TRE accumulator initialized to 0
        // combined with the base-case return value via `lea` or `add`/`or`/`xor`).
        let imm_of = |r: Reg| -> Option<(Sz, u64)> {
            if r.is_virtual() { return None; }
            let p = r.to_preg();
            (deferred_only.contains(p) && (p.0 as usize) < 32).then(|| deferred_imm[p.0 as usize]).flatten()
        };
        match mi {
            MInst::Lea { sz, rd, mem: AMode::Index { base, index, shift, disp } } => {
                if imm_of(index).is_some_and(|(_, v)| v == 0) {
                    mi = if disp == 0 && sz == Sz::Q {
                        MInst::Mov { rd, rm: base }
                    } else {
                        MInst::Lea { sz, rd, mem: AMode::Base { base, disp } }
                    };
                } else if shift == 0 && imm_of(base).is_some_and(|(_, v)| v == 0) {
                    mi = if disp == 0 && sz == Sz::Q {
                        MInst::Mov { rd, rm: index }
                    } else {
                        MInst::Lea { sz, rd, mem: AMode::Base { base: index, disp } }
                    };
                }
            }
            MInst::Mov { rd, rm } => {
                if let Some((sz, value)) = imm_of(rm) {
                    mi = MInst::MovImm { sz, rd, value };
                }
            }
            MInst::Alu { op: AluOp::Add | AluOp::Or | AluOp::Xor, sz: Sz::Q, flags: false, rd, rn, rm } => {
                if imm_of(rm).is_some_and(|(_, v)| v == 0) {
                    mi = MInst::Mov { rd, rm: rn };
                } else if imm_of(rn).is_some_and(|(_, v)| v == 0) {
                    mi = MInst::Mov { rd, rm };
                }
            }
            _ => {}
        }
        if !rewrite_pre_inst(&mut mi, &lc.call_infos, callee_saved, &mut alias, deferred_only, None) {
            return None;
        }
        pre_insts.push((i, mi));
    }

    Some((PreBlock { orig_li: li, emit_label, edits: pre_edits, insts: pre_insts }, alias))
}

fn block_ret_candidate(lc: &LowerCtx, li: usize, edits: &[Edit], remat_def: &[u32], callee_saved: PRegSet) -> bool {
    let mb = &lc.mblocks[li];
    if mb.end <= mb.start {
        return false;
    }
    for i in mb.start..mb.end {
        let mut mi = lc.insts[i as usize];
        match mi {
            MInst::Call { .. }
            | MInst::CallInd { .. } | MInst::CallIndMem { .. }
            | MInst::RawCall { .. }
            | MInst::Asm { .. }
            | MInst::Invoke { .. }
            | MInst::TailCall { .. }
            | MInst::TailCallInd { .. } | MInst::TailCallIndMem { .. }
            | MInst::TlsAddr { .. }
            | MInst::StackAddr { .. }
            | MInst::JumpTable { .. }
            | MInst::LoadFs { .. }
            | MInst::Trap { .. } => return false,
            MInst::AluMem { mem, .. }
            | MInst::AluMemImm { mem, .. }
            | MInst::AluMemReg { mem, .. }
            | MInst::Crc32Mem { mem, .. }
            | MInst::ImulMemImm { mem, .. }
            | MInst::CmpMemImm { mem, .. }
            | MInst::CmpMem { mem, .. } | MInst::CmpMemRev { mem, .. }
            | MInst::FCmpMem { mem, .. }
            | MInst::TestMem { mem, .. }
            | MInst::TestMemImm { mem, .. }
            | MInst::Lea { mem, .. }
            | MInst::Load { mem, .. }
            | MInst::Store { mem, .. }
            | MInst::StoreImm { mem, .. }
            | MInst::VAluMem { mem, .. }
            | MInst::VConcatMem { mem, .. }
            | MInst::VHalfHiStore { mem, .. }
            | MInst::VexAluMem256 { mem, .. }
            | MInst::VexUnMem256 { mem, .. }
            | MInst::VUnMem { mem, .. }
            | MInst::VexBroadcastMem { mem, .. }
            | MInst::VexMaskLoad { mem, .. }
            | MInst::VexMaskStore { mem, .. }
            | MInst::EvexTernMem { mem, .. }
            | MInst::EvexMem { mem, .. }
            | MInst::EvexMaskLoad { mem, .. }
            | MInst::EvexMaskStore { mem, .. }
            | MInst::LockCmpxchg { mem, .. }
            | MInst::LockXadd { mem, .. }
            | MInst::Xchg { mem, .. }
            | MInst::AtomicRmwLoop { mem, .. }
            | MInst::Prefetch { mem, .. }
                if matches!(mem, AMode::Slot { .. } | AMode::SlotIndex { .. } | AMode::OutArg { .. } | AMode::InArg { .. } | AMode::Spill(_)) =>
            {
                return false;
            }
            MInst::MemCopy256 { dst, src }
                if matches!(dst, AMode::Slot { .. } | AMode::SlotIndex { .. } | AMode::OutArg { .. } | AMode::InArg { .. } | AMode::Spill(_))
                    || matches!(src, AMode::Slot { .. } | AMode::SlotIndex { .. } | AMode::OutArg { .. } | AMode::InArg { .. } | AMode::Spill(_)) =>
            {
                return false;
            }
            _ => {}
        }
        let mut bad = false;
        mi.visit_operands(&lc.call_infos, &mut |r, kind| {
            if r.is_virtual()
                || (matches!(kind, OperandKind::Def | OperandKind::EarlyDef) && is_forbidden_reg(r.to_preg(), callee_saved))
            {
                bad = true;
            }
        });
        if bad {
            return false;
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
    true
}

fn push_unique(v: &mut Vec<u32>, x: u32) {
    if !v.contains(&x) {
        v.push(x);
    }
}

pub(super) fn plan(
    lc: &LowerCtx,
    frame: &Frame,
    forward: &[u32],
    edits: &[Edit],
    remat_def: &[u32],
    live: &[usize],
) -> Option<ShrinkWrapPlan> {
    if !enabled() || !frame.needs_frame || frame.win64 || frame.win64_abi || lc.canary_slot.is_some() || live.len() < 2 {
        return None;
    }
    // `rbp` is deliberately absent here even when a frameless function
    // allocates it as callee-saved: `is_forbidden_reg` rejects every guard
    // instruction/edit touching physical `rbp`, so shrink-wrapping declines
    // rather than treating it as a movable frame register.
    debug_assert!(!regs::callee_saved().contains(RBP));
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
                | MInst::CallInd { .. } | MInst::CallIndMem { .. }
                | MInst::RawCall { .. }
                | MInst::Asm { .. }
                | MInst::Invoke { .. }
                | MInst::TailCall { .. }
                | MInst::TailCallInd { .. } | MInst::TailCallIndMem { .. }
                | MInst::TlsAddr { .. }
                | MInst::JumpTable { .. }
                | MInst::LoadFs { .. }
                | MInst::Trap { .. }
                | MInst::Ret { .. } => return None,
                MInst::AluMem { mem, .. }
                | MInst::AluMemImm { mem, .. }
                | MInst::AluMemReg { mem, .. }
                | MInst::Crc32Mem { mem, .. }
                | MInst::ImulMemImm { mem, .. }
                | MInst::CmpMemImm { mem, .. }
                | MInst::CmpMem { mem, .. } | MInst::CmpMemRev { mem, .. }
                | MInst::FCmpMem { mem, .. }
                | MInst::TestMem { mem, .. }
                | MInst::TestMemImm { mem, .. }
                | MInst::Lea { mem, .. }
                | MInst::Load { mem, .. }
                | MInst::Store { mem, .. }
                | MInst::StoreImm { mem, .. }
                | MInst::VAluMem { mem, .. }
                | MInst::VConcatMem { mem, .. }
                | MInst::VHalfHiStore { mem, .. }
                | MInst::VexAluMem256 { mem, .. }
                | MInst::VexUnMem256 { mem, .. }
                | MInst::VUnMem { mem, .. }
                | MInst::VexBroadcastMem { mem, .. }
                | MInst::VexMaskLoad { mem, .. }
                | MInst::VexMaskStore { mem, .. }
                | MInst::EvexTernMem { mem, .. }
                | MInst::EvexMem { mem, .. }
                | MInst::EvexMaskLoad { mem, .. }
                | MInst::EvexMaskStore { mem, .. }
                | MInst::LockCmpxchg { mem, .. }
                | MInst::LockXadd { mem, .. }
                | MInst::Xchg { mem, .. }
                | MInst::AtomicRmwLoop { mem, .. }
                | MInst::Prefetch { mem, .. }
                    if matches!(mem, AMode::Slot { .. } | AMode::SlotIndex { .. } | AMode::OutArg { .. } | AMode::Spill(_)) =>
                {
                    return None;
                }
                MInst::MemCopy256 { dst, src }
                    if matches!(dst, AMode::Slot { .. } | AMode::SlotIndex { .. } | AMode::OutArg { .. } | AMode::InArg { .. } | AMode::Spill(_))
                        || matches!(src, AMode::Slot { .. } | AMode::SlotIndex { .. } | AMode::OutArg { .. } | AMode::InArg { .. } | AMode::Spill(_)) =>
                {
                    return None;
                }
                _ => {}
            }
        }
        let has_ret_cand = live[1..].iter().any(|&li| {
            let mb = &lc.mblocks[li];
            mb.end > mb.start
                && matches!(lc.insts[mb.end as usize - 1], MInst::Ret { .. })
                && block_ret_candidate(lc, li, edits, remat_def, callee_saved)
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
    // Implicit fallthrough target for terminatorless blocks split by `tail_merge`.
    let mut fallthrough = vec![NONE; num_ids];
    for (pos, &li) in live.iter().enumerate() {
        let mb = &lc.mblocks[li];
        let id = mb.id;
        let mut has_term = false;
        for i in mb.start..mb.end {
            match lc.insts[i as usize] {
                MInst::Jump { target } => {
                    push_unique(&mut succs[id as usize], forward[target as usize]);
                    has_term = true;
                }
                MInst::Invoke { normal, pad, .. } => {
                    push_unique(&mut succs[id as usize], forward[normal as usize]);
                    push_unique(&mut succs[id as usize], forward[pad as usize]);
                    has_term = true;
                }
                MInst::CondBr { taken, not_taken, .. } => {
                    push_unique(&mut succs[id as usize], forward[taken as usize]);
                    push_unique(&mut succs[id as usize], forward[not_taken as usize]);
                    has_term = true;
                }
                MInst::CmpBr3 { eq, lt, gt } => {
                    push_unique(&mut succs[id as usize], forward[eq as usize]);
                    push_unique(&mut succs[id as usize], forward[lt as usize]);
                    push_unique(&mut succs[id as usize], forward[gt as usize]);
                    has_term = true;
                }
                MInst::JumpTable { start, len, .. } => {
                    for k in start..start + len {
                        push_unique(&mut succs[id as usize], forward[lc.jt_targets[k as usize] as usize]);
                    }
                    has_term = true;
                }
                MInst::Ret { .. } | MInst::TailCall { .. } | MInst::TailCallInd { .. } | MInst::TailCallIndMem { .. } | MInst::Trap { .. } => {
                    has_term = true;
                }
                _ => {}
            }
        }
        if !has_term {
            let &next_li = live.get(pos + 1)?;
            let next_id = forward[lc.mblocks[next_li].id as usize];
            fallthrough[id as usize] = next_id;
            push_unique(&mut succs[id as usize], next_id);
        }
        for &s in &succs[id as usize] {
            push_unique(&mut preds[s as usize], id);
        }
    }

    if !preds[entry_id as usize].is_empty() || pads[entry_id as usize] {
        return None;
    }

    let mut ret_cand = vec![false; num_ids];
    for &li in live {
        let id = lc.mblocks[li].id as usize;
        if !pads[id] && block_ret_candidate(lc, li, edits, remat_def, callee_saved) {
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

    let mut busy_temps = PRegSet::EMPTY;
    let mark_block_temps = |li: usize, busy: &mut PRegSet| {
        let mb = &lc.mblocks[li];
        for i in mb.start..mb.end {
            let mut mi = lc.insts[i as usize];
            mi.visit_operands(&lc.call_infos, &mut |r, _| {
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
    };
    for &li in live {
        if ret_only[lc.mblocks[li].id as usize] {
            mark_block_temps(li, &mut busy_temps);
        }
    }

    let mut guards: Vec<u32> = Vec::new();
    let mut guard_blocks: Vec<PreBlock> = Vec::new();
    let mut guard_aliases: Vec<AliasMap> = Vec::new();
    let mut guard_deferred_only: Vec<PRegSet> = Vec::new();
    let mut guard_deferred_imm: Vec<ImmMap> = Vec::new();
    let mut guard_deferred_len: Vec<usize> = Vec::new();
    let mut in_guards = vec![false; num_ids];

    let mut alias: AliasMap = [None; 32];
    let mut owned_tmp: AliasMap = [None; 32];
    let mut deferred_only = PRegSet::EMPTY;
    let mut deferred_imm: ImmMap = [None; 32];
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
        // `r10` is never an incoming SysV argument register.
        let mut free_temps: Vec<PReg> = [regs::R10].into_iter().filter(|&p| !busy_temps.contains(p) && !sunk_srcs.contains(p)).collect();
        let saved_def_len = deferred.len();
        let Some(mut pb) = analyze_guard_block(
            lc,
            li as usize,
            cur,
            edits,
            remat_def,
            callee_saved,
            &mut alias,
            &mut deferred_only,
            &mut deferred_imm,
            &mut sunk_srcs,
            &mut pinned_temps,
            &mut free_temps,
            &mut owned_tmp,
            &mut deferred,
        ) else {
            deferred.truncate(saved_def_len);
            break;
        };
        if fallthrough[cur as usize] != NONE {
            let last_i = lc.mblocks[li as usize].end - 1;
            pb.insts.push((last_i, MInst::Jump { target: fallthrough[cur as usize] }));
        }

        guards.push(cur);
        in_guards[cur as usize] = true;
        guard_blocks.push(pb);
        guard_aliases.push(alias);
        guard_deferred_only.push(deferred_only);
        guard_deferred_imm.push(deferred_imm);
        guard_deferred_len.push(deferred.len());

        let mut others: [u32; 2] = [NONE; 2];
        let mut other_count = 0usize;
        for &s in &succs[cur as usize] {
            if ret_only[s as usize] {
                any_ret = true;
            } else {
                if other_count < 2 {
                    others[other_count] = s;
                }
                other_count += 1;
            }
        }
        if other_count == 1 {
            let next_other = others[0];
            if next_other == NONE || in_guards[next_other as usize] || index_of[next_other as usize] == NONE {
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
        } else if other_count == 2 {
            // 1-level guard diamond (`cur -> s0 -> join`, `cur -> s1 -> join`)
            // or if-then bypass (`cur -> arm -> join`, `cur -> join`):
            // allowed when every diamond arm emits zero deferred ops and leaves
            // alias/deferred state identical at `join`.
            let (s0, s1) = (others[0], others[1]);
            let mut arms: Vec<u32> = Vec::new();
            let mut join = NONE;
            if s0 != s1
                && !in_guards[s0 as usize]
                && !in_guards[s1 as usize]
                && !pads[s0 as usize]
                && !pads[s1 as usize]
                && index_of[s0 as usize] != NONE
                && index_of[s1 as usize] != NONE
            {
                if preds[s0 as usize].len() == 1
                    && preds[s0 as usize][0] == cur
                    && preds[s1 as usize].len() == 1
                    && preds[s1 as usize][0] == cur
                    && succs[s0 as usize].len() == 1
                    && succs[s1 as usize].len() == 1
                    && succs[s0 as usize][0] == succs[s1 as usize][0]
                {
                    let j = succs[s0 as usize][0];
                    if j != cur
                        && !in_guards[j as usize]
                        && !ret_only[j as usize]
                        && !pads[j as usize]
                        && index_of[j as usize] != NONE
                        && preds[j as usize].iter().all(|&p| p == s0 || p == s1 || in_guards[p as usize])
                    {
                        arms.push(s0);
                        arms.push(s1);
                        join = j;
                    }
                } else if preds[s0 as usize].len() == 1
                    && preds[s0 as usize][0] == cur
                    && succs[s0 as usize].len() == 1
                    && succs[s0 as usize][0] == s1
                    && preds[s1 as usize].iter().all(|&p| p == cur || p == s0 || in_guards[p as usize])
                {
                    arms.push(s0);
                    join = s1;
                } else if preds[s1 as usize].len() == 1
                    && preds[s1 as usize][0] == cur
                    && succs[s1 as usize].len() == 1
                    && succs[s1 as usize][0] == s0
                    && preds[s0 as usize].iter().all(|&p| p == cur || p == s1 || in_guards[p as usize])
                {
                    arms.push(s1);
                    join = s0;
                }
            }
            if join == NONE || guards.len() + arms.len() >= MAX_GUARD_BLOCKS {
                break;
            }
            let saved_def_len = deferred.len();
            let mut arm_pbs: Vec<(u32, PreBlock)> = Vec::with_capacity(arms.len());
            let mut arms_ok = true;
            for &arm in &arms {
                let arm_li = index_of[arm as usize];
                let mut arm_alias = alias;
                let mut arm_deferred_only = deferred_only;
                let mut arm_deferred_imm = deferred_imm;
                let mut arm_sunk = sunk_srcs;
                let mut arm_pinned = pinned_temps;
                let mut arm_owned = owned_tmp;
                let mut arm_free: Vec<PReg> = Vec::new();
                let Some(mut apb) = analyze_guard_block(
                    lc,
                    arm_li as usize,
                    arm,
                    edits,
                    remat_def,
                    callee_saved,
                    &mut arm_alias,
                    &mut arm_deferred_only,
                    &mut arm_deferred_imm,
                    &mut arm_sunk,
                    &mut arm_pinned,
                    &mut arm_free,
                    &mut arm_owned,
                    &mut deferred,
                ) else {
                    arms_ok = false;
                    break;
                };
                if deferred.len() != saved_def_len
                    || arm_alias != alias
                    || arm_deferred_only != deferred_only
                    || arm_deferred_imm != deferred_imm
                {
                    arms_ok = false;
                    break;
                }
                if fallthrough[arm as usize] != NONE {
                    let last_i = lc.mblocks[arm_li as usize].end - 1;
                    apb.insts.push((last_i, MInst::Jump { target: fallthrough[arm as usize] }));
                }
                arm_pbs.push((arm, apb));
            }
            if !arms_ok {
                deferred.truncate(saved_def_len);
                break;
            }
            for (arm, apb) in arm_pbs {
                mark_block_temps(index_of[arm as usize] as usize, &mut busy_temps);
                guards.push(arm);
                in_guards[arm as usize] = true;
                guard_blocks.push(apb);
                guard_aliases.push(alias);
                guard_deferred_only.push(deferred_only);
                guard_deferred_imm.push(deferred_imm);
                guard_deferred_len.push(deferred.len());
            }
            if any_ret {
                best = Some((guards.len(), join));
            }
            cur = join;
        } else {
            break;
        }
    }

    let (guard_len, prologue_block) = best?;
    guards.truncate(guard_len);
    guard_blocks.truncate(guard_len);
    guard_aliases.truncate(guard_len);
    guard_deferred_only.truncate(guard_len);
    guard_deferred_imm.truncate(guard_len);
    deferred.truncate(guard_deferred_len[guard_len - 1]);
    in_guards.fill(false);
    for &g in &guards {
        in_guards[g as usize] = true;
    }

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

    let mut ret_in_alias: Vec<Option<AliasMap>> = vec![None; num_ids];
    let mut ret_in_deferred: Vec<PRegSet> = vec![PRegSet::EMPTY; num_ids];
    let mut ret_in_imm: Vec<Option<ImmMap>> = vec![None; num_ids];
    let intersect_alias = |a: &mut AliasMap, b: &AliasMap| {
        for k in 0..32 {
            if a[k] != b[k] {
                a[k] = None;
            }
        }
    };
    let intersect_imm = |a: &mut ImmMap, b: &ImmMap| {
        for k in 0..32 {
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
                match &mut ret_in_imm[s as usize] {
                    Some(cur) => intersect_imm(cur, &guard_deferred_imm[gi]),
                    slot => *slot = Some(guard_deferred_imm[gi]),
                }
                ret_in_deferred[s as usize] = ret_in_deferred[s as usize].union(guard_deferred_only[gi]);
            }
        }
    }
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
        let def_only = ret_in_deferred[r as usize];
        let in_imm = ret_in_imm[r as usize].unwrap_or([None; 32]);
        let lbl = if clone_label[r as usize] != NONE { clone_label[r as usize] } else { r };
        let (mut pb, out_al) = analyze_ret_block(
            lc,
            index_of[r as usize] as usize,
            lbl,
            edits,
            remat_def,
            callee_saved,
            in_al,
            def_only,
            &in_imm,
        )?;
        if fallthrough[r as usize] != NONE {
            let last_i = lc.mblocks[index_of[r as usize] as usize].end - 1;
            pb.insts.push((last_i, MInst::Jump { target: fallthrough[r as usize] }));
        }
        ret_rewritten[r as usize] = Some(pb);
        for &s in &succs[r as usize] {
            if in_ret[s as usize] {
                match &mut ret_in_alias[s as usize] {
                    Some(cur) => intersect_alias(cur, &out_al),
                    slot => *slot = Some(out_al),
                }
                match &mut ret_in_imm[s as usize] {
                    Some(cur) => intersect_imm(cur, &in_imm),
                    slot => *slot = Some(in_imm),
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

    // Trailing guard blocks whose instructions all sank into `deferred` become
    // empty jump trampolines to `prologue_label`; forward them away so the
    // preceding guard branch can invert and fall through into `ret_closure`.
    while guard_blocks.len() > 1 {
        let is_empty_trampoline = guard_blocks.last().is_some_and(|pb| {
            pb.edits.is_empty()
                && matches!(
                    pb.insts.as_slice(),
                    [(_, MInst::Jump { target })] if pre_forward[*target as usize] == prologue_label
                )
        });
        if !is_empty_trampoline {
            break;
        }
        let dropped = guard_blocks.pop().unwrap().emit_label;
        for dst in &mut pre_forward {
            if *dst == dropped {
                *dst = prologue_label;
            }
        }
    }

    let mut pre_blocks = Vec::with_capacity(guard_blocks.len() + ret_closure.len());
    pre_blocks.extend(guard_blocks);
    for &r in &ret_closure {
        pre_blocks.push(ret_rewritten[r as usize].take()?);
    }

    let mut post_blocks = Vec::with_capacity(live.len());
    let mut placed = vec![false; num_ids];
    let mut cur = prologue_block;
    while cur != NONE && !placed[cur as usize] {
        let li = index_of[cur as usize];
        if li == NONE || in_guards[cur as usize] || (in_ret[cur as usize] && !body_reachable[cur as usize]) {
            return None;
        }
        post_blocks.push(li as usize);
        placed[cur as usize] = true;
        cur = fallthrough[cur as usize];
    }
    for &li in live {
        let id = lc.mblocks[li].id;
        if placed[id as usize] || in_guards[id as usize] || (in_ret[id as usize] && !body_reachable[id as usize]) {
            continue;
        }
        post_blocks.push(li);
    }
    // Every terminatorless block in `post_blocks` (split by `tail_merge`) must
    // remain immediately followed by its implicit fallthrough target.
    for (pos, &li) in post_blocks.iter().enumerate() {
        let ft = fallthrough[lc.mblocks[li].id as usize];
        if ft != NONE && post_blocks.get(pos + 1).is_none_or(|&n| forward[lc.mblocks[n].id as usize] != ft) {
            return None;
        }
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
    use crate::inst::{AluOp, Cc, Sz};
    use crate::lower::MBlock;
    use forge_codegen::RelocTarget;
    use forge_ir::FuncId;

    fn test_frame() -> Frame {
        Frame {
            win64: false,
            win64_abi: false,
            msvc: false,
            avx: false,
            avx2: false,
            ymm: false,
            zmm: false,
            features: crate::X86Features::default(),
            needs_vzeroupper: false,
            sysv_wide_param: false,
            xscratch: 15,
            needs_frame: true,
            red_zone: false,
            fp: true,
            fp_bias: 0,
            saved: vec![regs::RBX],
            saved_xmm: Vec::new(),
            locals: 0,
            realign: 0,
            spill_off: Vec::new(),
            funclet: false,
            parent_slots: Vec::new(),
            unwind_help: None,
        }
    }

    fn build_lc(blocks: &[(u32, &[MInst])]) -> (LowerCtx, Vec<u32>, Vec<usize>) {
        let mut lc = LowerCtx::default();
        lc.call_infos.push(CallInfo { uses: PRegSet::EMPTY.with(regs::RAX), ..CallInfo::default() });
        lc.call_infos.push(CallInfo::default());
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

    fn sim_guard_and_deferred(plan: &ShrinkWrapPlan, mut regs_val: [u64; 16]) -> [u64; 16] {
        for &(_, mi) in &plan.pre_blocks[0].insts {
            match mi {
                MInst::AluImm { op: AluOp::Add, rd, rn, imm, .. } => {
                    regs_val[rd.to_preg().0 as usize] = regs_val[rn.to_preg().0 as usize].wrapping_add(imm as i64 as u64);
                }
                MInst::Mov { rd, rm } => {
                    regs_val[rd.to_preg().0 as usize] = regs_val[rm.to_preg().0 as usize];
                }
                MInst::CmpImm { .. } | MInst::CondBr { .. } => {}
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
    fn redirect_sink_redirect_does_not_miscompile() {
        let rax = Reg::preg(regs::RAX);
        let rbx = Reg::preg(regs::RBX);
        let rdi = Reg::preg(regs::RDI);
        let rsi = Reg::preg(regs::RSI);
        let rdx = Reg::preg(regs::RDX);
        let guard = [
            MInst::AluImm { op: AluOp::Add, sz: Sz::Q, flags: false, rd: rbx, rn: rdi, imm: 1 },
            MInst::Mov { rd: rbx, rm: rsi },
            MInst::AluImm { op: AluOp::Add, sz: Sz::Q, flags: false, rd: rbx, rn: rbx, imm: 2 },
            MInst::CmpImm { sz: Sz::Q, rn: rdx, imm: 0 },
            MInst::CondBr { cc: Cc::E, taken: 1, not_taken: 2 },
        ];
        let ret_blk = [MInst::Mov { rd: rax, rm: rsi }, MInst::Ret { info: 0 }];
        let body_blk = [MInst::Call { target: RelocTarget::Func(FuncId::new(0)), info: 1 }, MInst::Ret { info: 0 }];
        let (lc, forward, live) = build_lc(&[(0, &guard), (1, &ret_blk), (2, &body_blk)]);
        let frame = test_frame();

        if let Some(p) = plan(&lc, &frame, &forward, &[], &[], &live) {
            let mut init = [0u64; 16];
            init[regs::RDI.0 as usize] = 100;
            init[regs::RSI.0 as usize] = 10;
            init[regs::RDX.0 as usize] = 1;
            let out = sim_guard_and_deferred(&p, init);
            assert_eq!(out[regs::RBX.0 as usize], 12, "rbx must be rsi + 2 (12), not stale rsi (10)");
        }
    }

    #[test]
    fn early_return_block_unions_deferred_only_across_guards() {
        let rax = Reg::preg(regs::RAX);
        let rdi = Reg::preg(regs::RDI);
        let rsi = Reg::preg(regs::RSI);
        let r10 = Reg::preg(regs::R10);
        // guard0 -> ret_blk (deferred_only = {}) or guard1
        // guard1 sinks `StackAddr r10` (deferred_only = {r10}) -> ret_blk or body_blk
        // ret_blk reads r10 -> must be rejected because r10 is stale on the guard1 path.
        let guard0 = [
            MInst::CmpImm { sz: Sz::Q, rn: rdi, imm: 0 },
            MInst::CondBr { cc: Cc::E, taken: 2, not_taken: 1 },
        ];
        let guard1 = [
            MInst::StackAddr { rd: r10, slot: 0, off: 0 },
            MInst::CmpImm { sz: Sz::Q, rn: rsi, imm: 0 },
            MInst::CondBr { cc: Cc::E, taken: 2, not_taken: 3 },
        ];
        let ret_blk = [MInst::Mov { rd: rax, rm: r10 }, MInst::Ret { info: 0 }];
        let body_blk = [MInst::Call { target: RelocTarget::Func(FuncId::new(0)), info: 1 }, MInst::Ret { info: 0 }];
        let (lc, forward, live) = build_lc(&[(0, &guard0), (1, &guard1), (2, &ret_blk), (3, &body_blk)]);
        let frame = test_frame();

        assert!(plan(&lc, &frame, &forward, &[], &[], &live).is_none(), "ret block reading register sunk in guard1 must refuse shrink-wrap");
    }

    #[test]
    fn remat_base_edit_is_handled_soundly() {
        use forge_codegen::RegClass;

        let rax = Reg::preg(regs::RAX);
        let rdi = Reg::preg(regs::RDI);
        let rsi = Reg::preg(regs::RSI);
        let guard = [
            MInst::CmpImm { sz: Sz::Q, rn: rdi, imm: 0 },
            MInst::CondBr { cc: Cc::E, taken: 1, not_taken: 2 },
        ];
        let ret_blk = [MInst::Mov { rd: rax, rm: rsi }, MInst::Ret { info: 0 }];
        let body_blk = [MInst::Call { target: RelocTarget::Func(FuncId::new(0)), info: 1 }, MInst::Ret { info: 0 }];
        let (lc, forward, live) = build_lc(&[(0, &guard), (1, &ret_blk), (2, &body_blk)]);
        let frame = test_frame();

        // Guard edit with `Loc::RematBase(_, Some(reg))` declines shrink-wrapping cleanly.
        let guard_edit = [Edit { gap: 0, from: Loc::RematBase(0, Some(regs::RDI)), to: Loc::Reg(regs::R10), class: RegClass::Int }];
        assert!(plan(&lc, &frame, &forward, &guard_edit, &[], &live).is_none());

        // Guard edit with `Loc::RematBase(_, None)` (scratch base) declines cleanly.
        let scratch_edit = [Edit { gap: 0, from: Loc::RematBase(0, None), to: Loc::Reg(regs::R10), class: RegClass::Int }];
        assert!(plan(&lc, &frame, &forward, &scratch_edit, &[], &live).is_none());

        // Early-return edit with `Loc::RematBase(_, Some(reg))` declines cleanly.
        let ret_edit = [Edit { gap: 2, from: Loc::RematBase(0, Some(regs::RSI)), to: Loc::Reg(regs::RAX), class: RegClass::Int }];
        assert!(plan(&lc, &frame, &forward, &ret_edit, &[], &live).is_none());

        // Second guard block with `Loc::RematBase` stops guard extension and stays post-prologue.
        let guard0 = [
            MInst::CmpImm { sz: Sz::Q, rn: rdi, imm: 0 },
            MInst::CondBr { cc: Cc::E, taken: 2, not_taken: 1 },
        ];
        let guard1 = [
            MInst::CmpImm { sz: Sz::Q, rn: rsi, imm: 0 },
            MInst::CondBr { cc: Cc::E, taken: 2, not_taken: 3 },
        ];
        let (lc2, forward2, live2) = build_lc(&[(0, &guard0), (1, &guard1), (2, &ret_blk), (3, &body_blk)]);
        let g1_edit = [Edit { gap: 2, from: Loc::RematBase(0, Some(regs::R10)), to: Loc::Reg(regs::RCX), class: RegClass::Int }];
        let p = plan(&lc2, &frame, &forward2, &g1_edit, &[], &live2).expect("guard0 alone should still shrink-wrap");
        assert!(p.post_blocks.contains(&1), "guard1 containing RematBase must stay post-prologue");
        assert!(
            p.pre_blocks.iter().all(|pb| pb.edits.iter().all(|e| !matches!(e.from, Loc::RematBase(_, _)))),
            "pre_blocks must not contain RematBase edits"
        );
    }

    #[test]
    fn tail_merge_fallthrough_from_prologue_to_shared_ret_is_preserved() {
        let rax = Reg::preg(regs::RAX);
        let rbx = Reg::preg(regs::RBX);
        let rdi = Reg::preg(regs::RDI);
        // Exact `Storage::get_or_init_slow` shape after `tail_merge`:
        //   0 (guard):     mov rbx, rdi; cmp rdi, 0; je 2 (shared_ret) else 1 (slow)
        //   1 (slow):      call ext; [no terminator: implicit fallthrough to 2]
        //   2 (shared_ret): mov rax, rbx; ret
        let guard = [
            MInst::Mov { rd: rbx, rm: rdi },
            MInst::CmpImm { sz: Sz::Q, rn: rdi, imm: 0 },
            MInst::CondBr { cc: Cc::E, taken: 2, not_taken: 1 },
        ];
        let slow_fallthrough = [MInst::Call { target: RelocTarget::Func(FuncId::new(0)), info: 1 }];
        let shared_ret = [MInst::Mov { rd: rax, rm: rbx }, MInst::Ret { info: 0 }];
        let (lc, forward, live) = build_lc(&[(0, &guard), (1, &slow_fallthrough), (2, &shared_ret)]);
        let frame = test_frame();

        let p = plan(&lc, &frame, &forward, &[], &[], &live).expect("must shrink-wrap while keeping shared_ret in post_blocks");
        assert_eq!(p.post_blocks, vec![1, 2], "terminatorless prologue_block (1) must stay followed by shared_ret (2)");
        assert_ne!(p.pre_forward[2], 2, "shared_ret (2) must be cloned for pre_blocks since post_blocks still reaches it");
    }

    #[test]
    fn tail_merge_fallthrough_hoists_chain_past_intervening_block() {
        let rax = Reg::preg(regs::RAX);
        let rbx = Reg::preg(regs::RBX);
        let rdi = Reg::preg(regs::RDI);
        // `live` order: [0 (guard), 3 (other), 1 (prologue_block, terminatorless), 2 (shared_ret)].
        // Hoisting `prologue_block` (1) to post_blocks[0] must also hoist its fallthrough target (2)
        // right after it, not let `other` (3) slip in between.
        let guard = [
            MInst::Mov { rd: rbx, rm: rdi },
            MInst::CmpImm { sz: Sz::Q, rn: rdi, imm: 0 },
            MInst::CondBr { cc: Cc::E, taken: 2, not_taken: 1 },
        ];
        let other = [MInst::Call { target: RelocTarget::Func(FuncId::new(0)), info: 1 }, MInst::Jump { target: 2 }];
        let slow_fallthrough = [MInst::Call { target: RelocTarget::Func(FuncId::new(0)), info: 1 }];
        let shared_ret = [MInst::Mov { rd: rax, rm: rbx }, MInst::Ret { info: 0 }];
        let (lc, forward, live) = build_lc(&[(0, &guard), (3, &other), (1, &slow_fallthrough), (2, &shared_ret)]);
        let frame = test_frame();

        let p = plan(&lc, &frame, &forward, &[], &[], &live).expect("must hoist fallthrough chain intact");
        let post_ids: Vec<u32> = p.post_blocks.iter().map(|&li| lc.mblocks[li].id).collect();
        assert_eq!(post_ids, vec![1, 2, 3], "fallthrough chain [1, 2] must stay contiguous ahead of 3");
    }

    #[test]
    fn tail_merge_fallthrough_into_prologue_block_declines_shrink_wrap() {
        let rax = Reg::preg(regs::RAX);
        let rdi = Reg::preg(regs::RDI);
        // Block 3 falls through implicitly into block 1 (`prologue_block`), which is hoisted to
        // post_blocks[0]; that would separate 3 from 1, so shrink-wrapping must decline cleanly.
        let guard = [
            MInst::CmpImm { sz: Sz::Q, rn: rdi, imm: 0 },
            MInst::CondBr { cc: Cc::E, taken: 2, not_taken: 1 },
        ];
        let other_fallthrough = [MInst::Call { target: RelocTarget::Func(FuncId::new(0)), info: 1 }];
        let prologue_shared = [
            MInst::Call { target: RelocTarget::Func(FuncId::new(0)), info: 1 },
            MInst::CmpImm { sz: Sz::Q, rn: rax, imm: 0 },
            MInst::CondBr { cc: Cc::E, taken: 3, not_taken: 2 },
        ];
        let ret_blk = [MInst::Mov { rd: rax, rm: rdi }, MInst::Ret { info: 0 }];
        let (lc, forward, live) = build_lc(&[(0, &guard), (3, &other_fallthrough), (1, &prologue_shared), (2, &ret_blk)]);
        let frame = test_frame();

        assert!(plan(&lc, &frame, &forward, &[], &[], &live).is_none());
    }

    #[test]
    fn tail_merge_fallthrough_in_pre_blocks_gets_explicit_jump() {
        let rax = Reg::preg(regs::RAX);
        let rdi = Reg::preg(regs::RDI);
        let rsi = Reg::preg(regs::RSI);
        // `ret_prefix` (block 1) is terminatorless and falls through into `ret_tail` (block 2).
        // When `ret_prefix` is emitted in `pre_blocks`, an explicit `Jump { target: 2 }` must be
        // appended so reordering `pre_blocks` cannot fall into the wrong block.
        let guard = [
            MInst::CmpImm { sz: Sz::Q, rn: rdi, imm: 0 },
            MInst::CondBr { cc: Cc::E, taken: 1, not_taken: 3 },
        ];
        let ret_prefix = [MInst::AluImm { op: AluOp::Add, sz: Sz::Q, flags: false, rd: rax, rn: rsi, imm: 1 }];
        let ret_tail = [MInst::Ret { info: 0 }];
        let body = [MInst::Call { target: RelocTarget::Func(FuncId::new(0)), info: 1 }, MInst::Ret { info: 0 }];
        let (lc, forward, live) = build_lc(&[(0, &guard), (1, &ret_prefix), (2, &ret_tail), (3, &body)]);
        let frame = test_frame();

        let p = plan(&lc, &frame, &forward, &[], &[], &live).expect("must handle terminatorless ret_only block");
        let ret_pb = p.pre_blocks.iter().find(|pb| pb.emit_label == 1).expect("ret_prefix in pre_blocks");
        assert!(
            matches!(ret_pb.insts.last(), Some(&(_, MInst::Jump { target: 2 }))),
            "expected explicit Jump to fallthrough target 2, got {:?}",
            ret_pb.insts
        );
    }

    #[test]
    fn memcopy256_frame_operand_never_runs_before_prologue() {
        let rax = Reg::preg(regs::RAX);
        let rdi = Reg::preg(regs::RDI);
        let rsi = Reg::preg(regs::RSI);
        // Entry: `if p == null { return 0; }`.
        // Block 1: copies 32 B from `*p` into stack slot 0, then `if x == 0 { return 1; }`.
        // Block 1 writes to `AMode::Slot { slot: 0, off: 0 }`, so it MUST NOT become a
        // pre-prologue guard block (before `sub rsp`), or the 32 B store corrupts the caller's frame.
        let entry = [
            MInst::CmpImm { sz: Sz::Q, rn: rdi, imm: 0 },
            MInst::CondBr { cc: Cc::E, taken: 2, not_taken: 1 },
        ];
        let copy_block = [
            MInst::MemCopy256 {
                dst: AMode::Slot { slot: 0, off: 0 },
                src: AMode::Base { base: rdi, disp: 0 },
            },
            MInst::CmpImm { sz: Sz::Q, rn: rsi, imm: 0 },
            MInst::CondBr { cc: Cc::E, taken: 3, not_taken: 4 },
        ];
        let early_ret0 = [MInst::MovImm { sz: Sz::Q, rd: rax, value: 0 }, MInst::Ret { info: 0 }];
        let early_ret1 = [MInst::MovImm { sz: Sz::Q, rd: rax, value: 1 }, MInst::Ret { info: 0 }];
        let body = [MInst::Call { target: RelocTarget::Func(FuncId::new(0)), info: 1 }, MInst::Ret { info: 0 }];
        let (lc, forward, live) =
            build_lc(&[(0, &entry), (1, &copy_block), (2, &early_ret0), (3, &early_ret1), (4, &body)]);
        let frame = test_frame();

        let p = plan(&lc, &frame, &forward, &[], &[], &live).expect("entry guard must still shrink-wrap so block placement is checked");
        let pre_ids: Vec<u32> = p.pre_blocks.iter().map(|pb| lc.mblocks[pb.orig_li].id).collect();
        let post_ids: Vec<u32> = p.post_blocks.iter().map(|&li| lc.mblocks[li].id).collect();
        assert!(
            !pre_ids.contains(&1),
            "block 1 with frame-addressed MemCopy256 must not be placed in pre_blocks: pre={pre_ids:?}, post={post_ids:?}"
        );
        assert_eq!(post_ids.first(), Some(&1), "block 1 must start post_blocks after prologue: post={post_ids:?}");
        for pb in &p.pre_blocks {
            for &(_, mi) in &pb.insts {
                if let MInst::MemCopy256 { dst, src } = mi {
                    assert!(
                        !matches!(dst, AMode::Slot { .. } | AMode::SlotIndex { .. } | AMode::OutArg { .. } | AMode::InArg { .. } | AMode::Spill(_))
                            && !matches!(src, AMode::Slot { .. } | AMode::SlotIndex { .. } | AMode::OutArg { .. } | AMode::InArg { .. } | AMode::Spill(_)),
                        "frame-addressed MemCopy256 leaked into pre_blocks: {mi:?}"
                    );
                }
            }
        }

        // Entry block with `InArg`-addressed MemCopy256 must also decline shrink-wrapping.
        let entry_inarg = [
            MInst::MemCopy256 {
                dst: AMode::Base { base: rdi, disp: 0 },
                src: AMode::InArg { off: 0 },
            },
            MInst::CmpImm { sz: Sz::Q, rn: rsi, imm: 0 },
            MInst::CondBr { cc: Cc::E, taken: 1, not_taken: 2 },
        ];
        let ret_inarg = [MInst::MovImm { sz: Sz::Q, rd: rax, value: 0 }, MInst::Ret { info: 0 }];
        let body_inarg = [MInst::Call { target: RelocTarget::Func(FuncId::new(0)), info: 1 }, MInst::Ret { info: 0 }];
        let (lc2, fwd2, live2) = build_lc(&[(0, &entry_inarg), (1, &ret_inarg), (2, &body_inarg)]);
        assert!(
            plan(&lc2, &frame, &fwd2, &[], &[], &live2).is_none(),
            "entry block with InArg-addressed MemCopy256 must decline shrink-wrapping"
        );
    }
}
