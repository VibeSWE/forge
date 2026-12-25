//! Hoist the moves of an edge block into the conditional branch before it.
//!
//! The lowering gives a conditional edge that passes block arguments (or
//! goes to a block with other predecessors) a block of its own: a lone
//! jump. After register allocation that block holds the allocator's moves
//! for the edge. When the registers those moves write are dead on the
//! branch's other side, the moves can run before the branch, which then
//! goes straight to the jump's target:
//!
//! ```text
//!         cmp rdi, rsi               mov rax, rcx
//!         je E                       cmp rdi, rsi
//!         ...                =>      je J
//!     E:  mov rax, rcx               ...
//!         jmp J
//! ```
//!
//! The edge block is then a lone jump, which `compute_forwarding` skips:
//! one `jmp` less in the code and on the taken path.
//!
//! Soundness (each checked below):
//! - the edge block is entered from that branch only (no other branch,
//!   jump table or landing pad names it), so its moves run nowhere else;
//! - the registers written are dead on the branch's other side:
//!   post-allocation liveness of the allocator's registers, over every
//!   successor (both sides, jump tables, landing pads), from the operands
//!   and clobbers the allocator itself was given, and its edits;
//! - only moves that leave the flags and memory alone and need no scratch
//!   register go: copies between allocator registers, constants and stack
//!   addresses the allocator rematerializes (the emitter picks `mov r, 0`
//!   over `xor r, r` wherever the flags are live), and reloads of spill
//!   slots. Spills and the scratch register of a copy cycle stay;
//! - a spill slot is written by allocator edits only, and none stands
//!   between the new place of a reload and its old one;
//! - the moves go before the instruction that precedes the branch (to keep
//!   a compare and its branch together) only when no allocator edit sits
//!   between the two and that instruction neither reads nor writes what
//!   the moves write, nor writes what they read. Otherwise they go right
//!   before the branch.
//!
//! The moves then also run on the other side, so they stay out of a hot
//! path when the edge is cold, and off a loop's back edge when the edge
//! leaves the loop.
//!
//! The other side, when the branch is its only way in, then drops the moves
//! of its own that the hoisted ones already made (`drop_repeated_moves`).
//!
//! `FORGE_X86_NO_EDGE_HOIST=1` turns it off, `FORGE_X86_NO_EDGE_DEDUP=1`
//! the dropping alone.

use forge_codegen::{Edit, Loc, OperandKind, PReg, PRegSet, Reg, RegClass, RegEnv};

use super::NONE;
use crate::inst::*;
use crate::lower::LowerCtx;
use crate::regs::*;

/// At most this many moves go into the branching block (they run on both
/// of its sides).
const MAX_MOVES: usize = 4;

/// `FORGE_X86_NO_EDGE_HOIST=1`: edge blocks keep their moves.
pub(super) fn enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !std::env::var("FORGE_X86_NO_EDGE_HOIST").is_ok_and(|v| !v.is_empty() && v != "0"))
}

/// `FORGE_X86_EDGE_HOIST_RELOADS=0`: reloads of spill slots stay in their
/// edge block.
pub(super) fn reloads() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var_os("FORGE_X86_EDGE_HOIST_RELOADS").is_none_or(|v| v != "0"))
}

/// The allocator's registers (see [`is_ra_preg`]), as a bit set.
#[inline]
fn bit(p: PReg) -> u64 {
    if is_ra_preg(p) { 1 << p.0 } else { 0 }
}

/// Every allocator register: an operand the allocation left virtual reads
/// them all.
const ALL: u64 = !0;

/// Registers an instruction reads and writes (calls: also what they
/// clobber).
fn uses_defs(mi: MInst, infos: &[CallInfo]) -> (u64, u64) {
    let (mut uses, mut defs) = (0u64, 0u64);
    let mut mi = mi;
    mi.visit_operands(infos, &mut |r, k| {
        if r.is_virtual() {
            uses = ALL;
        } else if k == OperandKind::Use {
            uses |= bit(r.to_preg());
        } else {
            defs |= bit(r.to_preg());
        }
    });
    if let Some(c) = mi.clobbers(infos) {
        for p in c.iter() {
            defs |= bit(p);
        }
    }
    (uses, defs)
}

fn edit_uses_defs(e: &Edit) -> (u64, u64) {
    let u = e.from.read_reg().map_or(0, bit);
    let d = if let Loc::Reg(b) = e.to { bit(b) } else { 0 };
    (u, d)
}

/// Successors (block ids) of a block's last instruction; `None` when it is
/// not a known terminator (then everything counts as live after it).
fn succs(mi: &MInst, jt: &[u32], out: &mut Vec<u32>) -> Option<()> {
    out.clear();
    match *mi {
        MInst::Jump { target } => out.push(target),
        MInst::Invoke { normal, pad, .. } => out.extend([normal, pad]),
        MInst::CondBr { taken, not_taken, .. } => out.extend([taken, not_taken]),
        MInst::CmpBr3 { eq, lt, gt } => out.extend([eq, lt, gt]),
        MInst::JumpTable { start, len, .. } => out.extend_from_slice(&jt[start as usize..(start + len) as usize]),
        MInst::Ret { .. } | MInst::TailCall { .. } | MInst::TailCallInd { .. } | MInst::TailCallIndMem { .. } | MInst::Trap { .. } => {}
        _ => return None,
    }
    Some(())
}

/// Allocator registers live into each block (by index in `mblocks`), after
/// allocation: instructions and the allocator's edits. The landing pad of
/// an `invoke` is reached from its call: the edits between the call and
/// the `invoke` (and the `invoke`) only run on the normal edge.
fn live_in(lc: &LowerCtx, edits: &[Edit], index_of: &[u32]) -> Vec<u64> {
    let nb = lc.mblocks.len();
    let mut gen_ = vec![0u64; nb];
    let mut kill = vec![0u64; nb];
    let mut out_all = vec![false; nb];
    let mut succ_start = Vec::with_capacity(nb + 1);
    let mut succ_data: Vec<u32> = Vec::new();
    // The landing pad of a block that ends with `invoke`, and what the
    // normal edge alone reads and writes after the call.
    let mut pad_of = vec![NONE; nb];
    let mut normal_only = vec![(0u64, 0u64); nb];
    let mut tmp = Vec::new();
    let to_index = |t: u32| index_of.get(t as usize).copied().filter(|&x| x != NONE);
    for (li, mb) in lc.mblocks.iter().enumerate() {
        succ_start.push(succ_data.len() as u32);
        let (mut g, mut k) = (0u64, 0u64);
        let invoke = mb.end > mb.start && matches!(lc.insts[mb.end as usize - 1], MInst::Invoke { .. });
        let mut ek = edits.partition_point(|e| e.gap < mb.end);
        for i in (mb.start..mb.end).rev() {
            let (u, d) = uses_defs(lc.insts[i as usize], &lc.call_infos);
            g = (g & !d) | u;
            k |= d;
            while ek > 0 && edits[ek - 1].gap == i {
                ek -= 1;
                let (u, d) = edit_uses_defs(&edits[ek]);
                g = (g & !d) | u;
                k |= d;
            }
            if invoke && i + 1 == mb.end {
                normal_only[li] = (g, k);
                (g, k) = (0, 0);
            }
        }
        (gen_[li], kill[li]) = (g, k);
        if mb.end == mb.start || succs(&lc.insts[mb.end as usize - 1], &lc.jt_targets, &mut tmp).is_none() {
            out_all[li] = true;
        } else if let MInst::Invoke { normal, pad, .. } = lc.insts[mb.end as usize - 1] {
            match (to_index(normal), to_index(pad)) {
                (Some(ni), Some(pi)) => {
                    succ_data.push(ni);
                    pad_of[li] = pi;
                }
                _ => out_all[li] = true,
            }
        } else {
            for &t in &tmp {
                match to_index(t) {
                    Some(si) => succ_data.push(si),
                    None => out_all[li] = true,
                }
            }
        }
    }
    succ_start.push(succ_data.len() as u32);
    let mut live = gen_.clone();
    loop {
        let mut changed = false;
        for li in (0..nb).rev() {
            let mut out = 0u64;
            for &s in &succ_data[succ_start[li] as usize..succ_start[li + 1] as usize] {
                out |= live[s as usize];
            }
            // After the call of an `invoke`: the normal edge's own edits,
            // or the pad.
            let (g, k) = normal_only[li];
            out = g | (out & !k);
            if pad_of[li] != NONE {
                out |= live[pad_of[li] as usize];
            }
            if out_all[li] {
                out = ALL;
            }
            let v = gen_[li] | (out & !kill[li]);
            if v != live[li] {
                live[li] = v;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    live
}

/// The moves of an edge block: `edits[first..last]`, the registers they
/// write and read, the block its jump goes to (raw id).
struct EdgeMoves {
    target: u32,
    first: usize,
    last: usize,
    writes: u64,
    reads: u64,
}

/// The block at `li` is a lone jump (with copies the allocation made
/// empty) whose edits can all run before the branch into it.
fn edge_moves(lc: &LowerCtx, edits: &[Edit], li: usize, reloads: bool) -> Option<EdgeMoves> {
    let mb = &lc.mblocks[li];
    let (last_inst, body) = lc.insts[mb.start as usize..mb.end as usize].split_last()?;
    let MInst::Jump { target } = *last_inst else { return None };
    if !body.iter().all(super::elided_copy) {
        return None;
    }
    let first = edits.partition_point(|e| e.gap < mb.start);
    let last = first + edits[first..].partition_point(|e| e.gap < mb.end);
    if first == last || last - first > MAX_MOVES {
        return None;
    }
    let mut em = EdgeMoves { target, first, last, writes: 0, reads: 0 };
    for e in &edits[first..last] {
        let Loc::Reg(b) = e.to else { return None };
        if !is_ra_preg(b) {
            return None;
        }
        match e.from {
            Loc::Reg(a) if is_ra_preg(a) => em.reads |= bit(a),
            // `mov r, imm`, `lea r, [slot]`, a literal load, `xorps`.
            Loc::Remat(_) => {}
            Loc::Stack(_) if reloads => {}
            // Spills, the scratch register of a copy cycle.
            _ => return None,
        }
        em.writes |= bit(b);
    }
    Some(em)
}

/// Moves the moves of edge blocks into the conditional branches before
/// them (see the module comment). `forward` is the branch forwarding of
/// `compute_forwarding`, to compute again afterwards: the edge blocks left
/// without moves are lone jumps. `reloads`: reloads of spill slots move
/// too. `env`: the allocation's register environment. `remat_def`: the
/// defining instruction of each rematerialized value (by virtual register).
/// Returns the number of edge blocks emptied.
pub(super) fn hoist(lc: &mut LowerCtx, forward: &[u32], edits: &mut Vec<Edit>, reloads: bool, env: &RegEnv, remat_def: &[u32]) -> u32 {
    let nb = lc.mblocks.len();
    if nb < 3 || edits.is_empty() {
        return 0;
    }
    let n = lc.num_mblock_ids as usize;
    let mut index_of = vec![NONE; n];
    for (li, mb) in lc.mblocks.iter().enumerate() {
        index_of[mb.id as usize] = li as u32;
    }
    let emitted = |li: usize| li == 0 || forward[lc.mblocks[li].id as usize] == lc.mblocks[li].id;
    let block_at = |id: u32| index_of.get(id as usize).copied().filter(|&x| x != NONE).map(|x| x as usize);
    // Candidate edges: (P, taken side?, E, E's moves).
    let mut cands: Vec<(usize, bool, usize, EdgeMoves)> = Vec::new();
    for p in 0..nb {
        let mb = &lc.mblocks[p];
        if !emitted(p) || mb.end <= mb.start {
            continue;
        }
        let MInst::CondBr { taken, not_taken, .. } = lc.insts[mb.end as usize - 1] else { continue };
        for (side, t, other) in [(true, taken, not_taken), (false, not_taken, taken)] {
            let Some(e) = block_at(forward[t as usize]) else { continue };
            if e == 0 || e == p || forward[other as usize] == lc.mblocks[e].id {
                continue;
            }
            // Moves of a cold edge stay off a hot path.
            if lc.mblocks[e].cold && !mb.cold {
                continue;
            }
            if let Some(em) = edge_moves(lc, edits, e, reloads) {
                cands.push((p, side, e, em));
                // (One site per branching block.)
                break;
            }
        }
    }
    if cands.is_empty() {
        return 0;
    }
    // References to each block from the emitted ones (after forwarding):
    // branches, jump tables, landing pads.
    let mut refs = vec![0u32; n];
    let mut tmp = Vec::new();
    for li in 0..nb {
        let mb = &lc.mblocks[li];
        if !emitted(li) || mb.end <= mb.start {
            continue;
        }
        if succs(&lc.insts[mb.end as usize - 1], &lc.jt_targets, &mut tmp).is_none() {
            // An unknown way out: nothing is known about who enters what.
            return 0;
        }
        for &t in &tmp {
            if let Some(r) = refs.get_mut(forward[t as usize] as usize) {
                *r += 1;
            }
        }
    }
    let live = live_in(lc, edits, &index_of);
    // The IR block of each machine block (auxiliary blocks belong to the
    // main block before them), for loops.
    let mut owner = vec![NONE; nb];
    let mut at = NONE;
    for (li, mb) in lc.mblocks.iter().enumerate() {
        if let Some(&b) = lc.order_block.get(mb.id as usize) {
            at = b;
        }
        owner[li] = at;
    }
    let loop_of = |li: usize| lc.loop_of.get(owner[li] as usize).copied().unwrap_or(NONE);
    let inside = |li: usize, l: u32| {
        let mut k = loop_of(li);
        while k != NONE && k != l {
            k = lc.loop_parent.get(k as usize).copied().unwrap_or(NONE);
        }
        k == l
    };
    // The block emitted after each emitted block (`emit_body`'s order).
    let mut next_emitted = vec![NONE; nb];
    let mut prev = NONE;
    for &li in &lc.emit_seq {
        if emitted(li as usize) {
            if prev != NONE {
                next_emitted[prev as usize] = li;
            }
            prev = li;
        }
    }
    // The sites that qualify: (edge block's edits, gap they go to), and the
    // branch to redirect.
    let mut removed = vec![false; edits.len()];
    let mut ins: Vec<Edit> = Vec::new();
    let mut others: Vec<(usize, usize, usize)> = Vec::new();
    let mut count = 0;
    for (p, side, e, m) in &cands {
        let (p, e) = (*p, *e);
        let mb = &lc.mblocks[p];
        let last = mb.end - 1;
        let MInst::CondBr { taken, not_taken, .. } = lc.insts[last as usize] else { unreachable!() };
        let other = if *side { not_taken } else { taken };
        let (s, j) = (forward[other as usize], forward[m.target as usize]);
        let (Some(si), Some(ji)) = (block_at(s), block_at(j)) else { continue };
        // Entered from this branch only.
        if refs[lc.mblocks[e].id as usize] != 1 {
            continue;
        }
        if s == lc.mblocks[e].id || j == lc.mblocks[e].id || s == j || j == mb.id {
            continue;
        }
        // An edge block right before its target falls into it: there is
        // no jump to save, and its moves are better off the other side.
        if next_emitted[e] == ji as u32 {
            continue;
        }
        // The moves on the way out of a loop stay off its back edge.
        let l = loop_of(p);
        if l != NONE && inside(si, l) && !inside(ji, l) {
            continue;
        }
        // What the moves write is dead on the other side.
        if m.writes & live[si] != 0 {
            continue;
        }
        // Where the moves go: before the instruction that precedes the
        // branch (the compare that sets its flags), when no edit sits
        // between the two and it leaves what the moves touch alone; else
        // right before the branch (they leave the flags alone).
        let gap_free = |g: u32| edits.get(edits.partition_point(|e| e.gap < g)).is_none_or(|e| e.gap != g);
        let mut gap = last;
        if last > mb.start && gap_free(last) {
            let (u, d) = uses_defs(lc.insts[last as usize - 1], &lc.call_infos);
            if m.writes & (u | d) == 0 && m.reads & d == 0 {
                gap = last - 1;
            }
        }
        for k in m.first..m.last {
            removed[k] = true;
            ins.push(Edit { gap, ..edits[k] });
        }
        if let MInst::CondBr { taken, not_taken, .. } = &mut lc.insts[last as usize] {
            *(if *side { taken } else { not_taken }) = m.target;
        }
        if dedup_enabled() && refs[s as usize] == 1 && si != 0 {
            others.push((si, m.first, m.last));
        }
        count += 1;
    }
    if count == 0 {
        return 0;
    }
    // The moves now also run on the other side, which often begins with
    // the same moves of its own (the allocator reloads a value for both
    // successors): those find their register already holding the value.
    for &(si, first, last) in &others {
        drop_repeated_moves(lc, edits, &mut removed, &edits[first..last], si, &ins, env, remat_def);
    }
    // The moves of a site keep their order and follow the edits already in
    // their gap (one site per branching block, so one run per gap).
    ins.sort_by_key(|e| e.gap);
    let mut out = Vec::with_capacity(edits.len());
    let mut k = 0;
    for (i, e) in edits.iter().enumerate() {
        if removed[i] {
            continue;
        }
        while k < ins.len() && ins[k].gap < e.gap {
            out.push(ins[k]);
            k += 1;
        }
        out.push(*e);
    }
    out.extend_from_slice(&ins[k..]);
    *edits = out;
    count
}

/// Pure, non-trapping, register-only update that can be hoisted from a
/// single-predecessor edge block `E` before a flag-redefining instruction
/// in `P` (`wave19_edge_hoist_bzhi_xmm_eq.lean` §1 T1–T8).
/// Returns `(reads, writes)` bitmasks over RA pregs; rejects virtual regs
/// and `RSP` (preserving stack-pointer ABI invariants, T5).
fn hoistable_edge_inst(mi: MInst) -> Option<(u64, u64)> {
    let chk = |r: Reg| -> Option<PReg> {
        let p = r.as_preg()?;
        (is_ra_preg(p) && !is_xmm(p) && p != RSP).then_some(p)
    };
    match mi {
        MInst::AluImm { op: AluOp::Add | AluOp::Sub, sz: Sz::L | Sz::Q, flags: false, rd, rn, .. } => {
            let (d, n) = (chk(rd)?, chk(rn)?);
            Some((bit(n), bit(d)))
        }
        MInst::Lea { sz: Sz::L | Sz::Q, rd, mem: AMode::Base { base, .. } } => {
            let (d, b) = (chk(rd)?, chk(base)?);
            Some((bit(b), bit(d)))
        }
        MInst::Lea { sz: Sz::L | Sz::Q, rd, mem: AMode::Index { base, index, .. } } => {
            let (d, b, ix) = (chk(rd)?, chk(base)?, chk(index)?);
            Some((bit(b) | bit(ix), bit(d)))
        }
        MInst::LeaIndex { sz: Sz::L | Sz::Q, rd, index, .. } => {
            let (d, ix) = (chk(rd)?, chk(index)?);
            Some((bit(ix), bit(d)))
        }
        _ => None,
    }
}

/// True iff `mi` reads NO condition flags and unconditionally overwrites ALL
/// arithmetic condition flags `(CF, OF, SF, ZF, PF)` before `CondBr` (T1–T4, T8).
/// Excludes `imm == ±1` on `AluImm { flags: true }` so emitter `inc`/`dec`
/// selection (which preserves `CF`) can never observe stale flags.
fn is_full_flag_setter(mi: MInst) -> bool {
    match mi {
        MInst::Cmp { .. }
        | MInst::CmpImm { .. }
        | MInst::CmpMem { .. }
        | MInst::CmpMemRev { .. }
        | MInst::CmpMemImm { .. }
        | MInst::Test { .. }
        | MInst::TestImm { .. }
        | MInst::TestMem { .. }
        | MInst::TestMemImm { .. }
        | MInst::Alu { op: AluOp::Add | AluOp::Sub | AluOp::And | AluOp::Or | AluOp::Xor, flags: true, .. } => true,
        MInst::AluImm { op: AluOp::Add | AluOp::Sub, flags: true, imm, .. } => imm != 1 && imm != -1,
        MInst::AluImm { op: AluOp::And | AluOp::Or | AluOp::Xor, flags: true, .. } => true,
        _ => false,
    }
}

/// Edge block `li` containing zero allocator edits, one pure hoistable
/// register update (`inst_idx`), any number of elided copies, and a trailing
/// `MInst::Jump { target }`.
struct EdgeSingleInst {
    target: u32,
    inst_idx: usize,
    reads: u64,
    writes: u64,
}

fn edge_single_inst(lc: &LowerCtx, edits: &[Edit], li: usize) -> Option<EdgeSingleInst> {
    let mb = &lc.mblocks[li];
    let (last_inst, body) = lc.insts[mb.start as usize..mb.end as usize].split_last()?;
    let MInst::Jump { target } = *last_inst else { return None };
    let first = edits.partition_point(|e| e.gap < mb.start);
    let last = first + edits[first..].partition_point(|e| e.gap < mb.end);
    if first != last {
        return None;
    }
    let mut found: Option<(usize, u64, u64)> = None;
    for (off, mi) in body.iter().enumerate() {
        if super::elided_copy(mi) {
            continue;
        }
        if found.is_some() {
            return None;
        }
        let (reads, writes) = hoistable_edge_inst(*mi)?;
        found = Some((mb.start as usize + off, reads, writes));
    }
    let (inst_idx, reads, writes) = found?;
    Some(EdgeSingleInst { target, inst_idx, reads, writes })
}

/// Wave 19.1: Hoist a single pure register update (`add/sub imm`, `lea`,
/// `lea_index`) out of a single-predecessor, non-fallthrough, non-exit edge
/// block `E` into `P` right before `P`'s flag-redefining instruction, so `E`
/// becomes a lone jump that `compute_forwarding` eliminates (e.g., removing
/// `add $0x20, %rcx; jmp header` backedge trampolines in hot loops).
/// Proved sound in `wave19_edge_hoist_bzhi_xmm_eq.lean` §1 (T1–T8).
pub(super) fn hoist_insts(
    lc: &mut LowerCtx,
    forward: &[u32],
    edits: &mut [Edit],
    remat_def: &mut [u32],
) -> u32 {
    let nb = lc.mblocks.len();
    if nb < 3 {
        return 0;
    }
    let n = lc.num_mblock_ids as usize;
    let mut index_of = vec![NONE; n];
    for (li, mb) in lc.mblocks.iter().enumerate() {
        index_of[mb.id as usize] = li as u32;
    }
    let emitted = |li: usize| li == 0 || forward[lc.mblocks[li].id as usize] == lc.mblocks[li].id;
    let block_at = |id: u32| index_of.get(id as usize).copied().filter(|&x| x != NONE).map(|x| x as usize);

    let mut cands: Vec<(usize, bool, usize, EdgeSingleInst)> = Vec::new();
    for p in 0..nb {
        let mb = &lc.mblocks[p];
        if !emitted(p) || mb.end.saturating_sub(mb.start) < 2 {
            continue;
        }
        let MInst::CondBr { taken, not_taken, .. } = lc.insts[mb.end as usize - 1] else { continue };
        for (side, t, other) in [(true, taken, not_taken), (false, not_taken, taken)] {
            let Some(e) = block_at(forward[t as usize]) else { continue };
            if e == 0 || e == p || forward[other as usize] == lc.mblocks[e].id {
                continue;
            }
            if lc.mblocks[e].cold && !mb.cold {
                continue;
            }
            if let Some(ei) = edge_single_inst(lc, edits, e) {
                cands.push((p, side, e, ei));
                break;
            }
        }
    }
    if cands.is_empty() {
        return 0;
    }

    let mut refs = vec![0u32; n];
    let mut tmp = Vec::new();
    for li in 0..nb {
        let mb = &lc.mblocks[li];
        if !emitted(li) || mb.end <= mb.start {
            continue;
        }
        if succs(&lc.insts[mb.end as usize - 1], &lc.jt_targets, &mut tmp).is_none() {
            return 0;
        }
        for &t in &tmp {
            if let Some(r) = refs.get_mut(forward[t as usize] as usize) {
                *r += 1;
            }
        }
    }
    let live = live_in(lc, edits, &index_of);
    let mut owner = vec![NONE; nb];
    let mut at = NONE;
    for (li, mb) in lc.mblocks.iter().enumerate() {
        if let Some(&b) = lc.order_block.get(mb.id as usize) {
            at = b;
        }
        owner[li] = at;
    }
    let loop_of = |li: usize| lc.loop_of.get(owner[li] as usize).copied().unwrap_or(NONE);
    let inside = |li: usize, l: u32| {
        let mut k = loop_of(li);
        while k != NONE && k != l {
            k = lc.loop_parent.get(k as usize).copied().unwrap_or(NONE);
        }
        k == l
    };
    let mut next_emitted = vec![NONE; nb];
    let mut prev_em = NONE;
    for &li in &lc.emit_seq {
        if emitted(li as usize) {
            if prev_em != NONE {
                next_emitted[prev_em as usize] = li;
            }
            prev_em = li;
        }
    }

    let old_len = lc.insts.len();
    let mut insert_before: Vec<Option<usize>> = vec![None; old_len];
    let mut removed = vec![false; old_len];
    let mut count = 0u32;

    for (p, side, e, ei) in &cands {
        let (p, e) = (*p, *e);
        let mb = &lc.mblocks[p];
        let last = mb.end - 1;
        let MInst::CondBr { taken, not_taken, .. } = lc.insts[last as usize] else { unreachable!() };
        let other = if *side { not_taken } else { taken };
        let (s, j) = (forward[other as usize], forward[ei.target as usize]);
        let (Some(si), Some(ji)) = (block_at(s), block_at(j)) else { continue };
        if refs[lc.mblocks[e].id as usize] != 1 {
            continue;
        }
        if s == lc.mblocks[e].id || j == lc.mblocks[e].id || s == j {
            continue;
        }
        // If E already falls through into J, hoisting saves no jump.
        if next_emitted[e] == ji as u32 {
            continue;
        }
        // Keep loop-exit updates off the loop backedge.
        let l = loop_of(p);
        if l != NONE && inside(si, l) && !inside(ji, l) {
            continue;
        }
        // Destination register must be dead on the other branch (`T3`).
        if ei.writes & live[si] != 0 {
            continue;
        }
        // No allocator edits between the flag-setter and `CondBr`.
        let gap_free = |g: u32| edits.get(edits.partition_point(|ed| ed.gap < g)).is_none_or(|ed| ed.gap != g);
        if !gap_free(last) {
            continue;
        }
        let prev_idx = (last - 1) as usize;
        let prev_mi = lc.insts[prev_idx];
        if !is_full_flag_setter(prev_mi) {
            continue;
        }
        let (u_prev, d_prev) = uses_defs(prev_mi, &lc.call_infos);
        if ei.writes & (u_prev | d_prev) != 0 || ei.reads & d_prev != 0 {
            continue;
        }
        insert_before[prev_idx] = Some(ei.inst_idx);
        removed[ei.inst_idx] = true;
        if let MInst::CondBr { taken, not_taken, .. } = &mut lc.insts[last as usize] {
            *(if *side { taken } else { not_taken }) = ei.target;
        }
        count += 1;
    }

    if count == 0 {
        return 0;
    }

    let dbg = lc.inst_locs.len() == old_len;
    let mut new_insts = Vec::with_capacity(old_len);
    let mut new_locs = if dbg { Vec::with_capacity(old_len) } else { Vec::new() };
    let mut old_to_new = vec![NONE; old_len];

    for mb in &mut lc.mblocks {
        let new_start = new_insts.len() as u32;
        for i in mb.start as usize..mb.end as usize {
            if let Some(src) = insert_before[i] {
                let hoisted_pos = new_insts.len() as u32;
                // Edits originally at gap `i` (before `prev_mi`) run BEFORE the
                // hoisted instruction so it sees post-edit inputs and doesn't
                // clobber `rd` before an edit reads it.
                old_to_new[i] = hoisted_pos;
                old_to_new[src] = hoisted_pos;
                new_insts.push(lc.insts[src]);
                if dbg {
                    new_locs.push(lc.inst_locs[src]);
                }
                new_insts.push(lc.insts[i]);
                if dbg {
                    new_locs.push(lc.inst_locs[i]);
                }
            } else if !removed[i] {
                old_to_new[i] = new_insts.len() as u32;
                new_insts.push(lc.insts[i]);
                if dbg {
                    new_locs.push(lc.inst_locs[i]);
                }
            }
        }
        mb.start = new_start;
        mb.end = new_insts.len() as u32;
    }

    // Preserve out-of-block instructions stashed past `mblocks` (e.g. by
    // `elide_dead_remat_defs`) so every `remat_def` index stays valid.
    for i in 0..old_len {
        if old_to_new[i] == NONE && !removed[i] {
            old_to_new[i] = new_insts.len() as u32;
            new_insts.push(lc.insts[i]);
            if dbg {
                new_locs.push(lc.inst_locs[i]);
            }
        }
    }

    lc.insts = new_insts;
    if dbg {
        lc.inst_locs = new_locs;
    }
    for e in edits.iter_mut() {
        let mapped = old_to_new[e.gap as usize];
        debug_assert_ne!(mapped, NONE, "hoist_insts removed an instruction with an attached edit");
        e.gap = mapped;
    }
    for d in remat_def.iter_mut() {
        if *d != NONE && (*d as usize) < old_to_new.len() {
            let mapped = old_to_new[*d as usize];
            if mapped != NONE {
                *d = mapped;
            }
        }
    }
    count
}

/// `FORGE_X86_NO_EDGE_DEDUP=1`: the other side of a branch keeps the moves
/// that hoisted ones already made.
fn dedup_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !std::env::var("FORGE_X86_NO_EDGE_DEDUP").is_ok_and(|v| !v.is_empty() && v != "0"))
}

/// The value of a rematerialized integer constant, as its register gets it.
fn konst(lc: &LowerCtx, remat_def: &[u32], v: u32) -> Option<u64> {
    match *lc.insts.get(*remat_def.get(v as usize)? as usize)? {
        MInst::MovImm { sz: Sz::L, value, .. } => Some(value & 0xffff_ffff),
        MInst::MovImm { sz: Sz::Q, value, .. } => Some(value),
        _ => None,
    }
}

/// Whether writing `w` (of class `wc`) changes what `l` (of class `l_class`)
/// holds: a vector takes `vector_units` spill slots.
fn overlaps(l: Loc, l_class: RegClass, w: Loc, wc: RegClass, vector_units: u32) -> bool {
    let units = |c: RegClass| if c == RegClass::Vector { vector_units } else { 1 };
    match (l, w) {
        (Loc::Stack(a), Loc::Stack(b)) => a < b + units(wc) && b < a + units(l_class),
        _ => l == w,
    }
}

/// After `hoisted` (in order) ran right before the branch into block `si`,
/// which nothing else enters, the edits of `si` that copy what a location
/// already holds are marked `removed`. A fact `to == from` lasts until
/// something writes `to` or `from`; `from` is an allocator register, a
/// spill slot or a constant (not the base register of a rematerialized
/// value); two integer constants of the same value are the same source.
/// A call ends the facts of a vector in a register it saves only partly
/// (`RegEnv::partially_saved`, e.g. the upper halves of `ymm6`..`ymm15`
/// across a Win64 call). Edits hoisted into `si` itself (`ins`, at its
/// end) bound the walk.
#[allow(clippy::too_many_arguments)]
fn drop_repeated_moves(lc: &LowerCtx, edits: &[Edit], removed: &mut [bool], hoisted: &[Edit], si: usize, ins: &[Edit], env: &RegEnv, remat_def: &[u32]) {
    type Fact = (Loc, Loc, RegClass);
    let mb = &lc.mblocks[si];
    let vector_units = env.vector_units;
    let src = |a: Loc, b: Loc| {
        a == b
            || matches!((a, b), (Loc::Remat(x), Loc::Remat(y))
                if konst(lc, remat_def, x).is_some_and(|k| konst(lc, remat_def, y) == Some(k)))
    };
    let kill = |facts: &mut Vec<Fact>, w: &Edit| {
        facts.retain(|&(to, from, c)| !overlaps(to, c, w.to, w.class, vector_units) && !overlaps(from, c, w.to, w.class, vector_units))
    };
    let trackable = |e: &Edit| {
        matches!(e.to, Loc::Reg(p) if is_ra_preg(p))
            && match e.from {
                Loc::Reg(p) => is_ra_preg(p) && Loc::Reg(p) != e.to,
                Loc::Stack(_) | Loc::Remat(_) => true,
                Loc::Scratch | Loc::RematBase(..) => false,
            }
    };
    let mut facts: Vec<Fact> = Vec::with_capacity(hoisted.len());
    for h in hoisted {
        kill(&mut facts, h);
        if trackable(h) {
            facts.push((h.to, h.from, h.class));
        }
    }
    let stop = ins.iter().filter(|e| e.gap >= mb.start && e.gap < mb.end).map(|e| e.gap).min().unwrap_or(mb.end);
    let mut k = edits.partition_point(|e| e.gap < mb.start);
    for i in mb.start..stop {
        while k < edits.len() && edits[k].gap == i {
            let e = edits[k];
            if !removed[k] {
                let same = facts.iter().any(|&(to, from, c)| {
                    c == e.class && ((to == e.to && src(from, e.from)) || (to == e.from && from == e.to))
                });
                if same {
                    removed[k] = true;
                } else {
                    kill(&mut facts, &e);
                    if trackable(&e) {
                        facts.push((e.to, e.from, e.class));
                    }
                }
            }
            k += 1;
        }
        if facts.is_empty() {
            return;
        }
        let mi = lc.insts[i as usize];
        let (_, d) = uses_defs(mi, &lc.call_infos);
        let r = |l: Loc| if let Loc::Reg(p) = l { bit(p) } else { 0 };
        let partly = if mi.clobbers(&lc.call_infos).is_some() { env.partially_saved } else { PRegSet::EMPTY };
        let p = |l: Loc| matches!(l, Loc::Reg(q) if partly.contains(q));
        facts.retain(|&(to, from, c)| (r(to) | r(from)) & d == 0 && !(c == RegClass::Vector && (p(to) || p(from))));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lower::MBlock;
    use forge_codegen::Reg;

    fn r(p: PReg) -> Reg {
        Reg::preg(p)
    }

    fn build(blocks: &[&[MInst]]) -> LowerCtx {
        let mut lc = LowerCtx::default();
        for (id, insts) in blocks.iter().enumerate() {
            let start = lc.insts.len() as u32;
            lc.insts.extend_from_slice(insts);
            lc.mblocks.push(MBlock { id: id as u32, start, end: lc.insts.len() as u32, ..Default::default() });
        }
        lc.num_mblock_ids = blocks.len() as u32;
        lc.emit_seq = (0..blocks.len() as u32).collect();
        // 0: what `ret` returns; 1: a call.
        lc.call_infos.push(CallInfo { uses: PRegSet::EMPTY.with(RAX), ..Default::default() });
        lc.call_infos.push(CallInfo { clobbers: caller_saved(), ..Default::default() });
        // 2: a Win64 call.
        lc.call_infos.push(CallInfo { clobbers: call_clobbers(true), ..Default::default() });
        lc
    }

    fn add(d: PReg, n: PReg, m: PReg) -> MInst {
        MInst::Alu { op: AluOp::Add, sz: Sz::Q, flags: false, rd: r(d), rn: r(n), rm: r(m) }
    }

    fn cmp(n: PReg, m: PReg) -> MInst {
        MInst::Cmp { sz: Sz::Q, rn: r(n), rm: r(m) }
    }

    fn br(taken: u32, not_taken: u32) -> MInst {
        MInst::CondBr { cc: Cc::E, taken, not_taken }
    }

    fn edit(gap: u32, from: PReg, to: PReg) -> Edit {
        Edit { gap, from: Loc::Reg(from), to: Loc::Reg(to), class: RegClass::Int }
    }

    const RET: MInst = MInst::Ret { info: 0 };
    const JUMP: MInst = MInst::Jump { target: 2 };

    fn run(lc: &mut LowerCtx, edits: &mut Vec<Edit>) -> u32 {
        let forward: Vec<u32> = (0..lc.num_mblock_ids).collect();
        hoist(lc, &forward, edits, true, &reg_env(), &[])
    }

    /// 0: cmp rdi, rsi; je 3, 1    1: S    2: J (reads rdx)    3: E: jmp 2
    /// (instruction indices: the compare 0, the branch 1, E's jump last).
    fn diamond(s: &[MInst]) -> (LowerCtx, u32) {
        let lc = build(&[&[cmp(RDI, RSI), br(3, 1)], s, &[add(RAX, RAX, RDX), RET], &[JUMP]]);
        let gap = lc.mblocks[3].start;
        (lc, gap)
    }

    #[test]
    fn moves_dead_on_the_other_side_go_before_the_compare() {
        let (mut lc, g) = diamond(&[add(RAX, RAX, RSI), RET]);
        let mut edits = vec![edit(g, RCX, RDX), edit(g, R8, R9)];
        assert_eq!(run(&mut lc, &mut edits), 1);
        // The branch goes to the jump's target, the moves before the compare.
        assert_eq!(lc.insts[1], br(2, 1));
        assert_eq!(edits, [edit(0, RCX, RDX), edit(0, R8, R9)]);
    }

    #[test]
    fn a_register_live_on_the_other_side_stays() {
        // S reads rdx.
        let (mut lc, g) = diamond(&[add(RAX, RAX, RDX), RET]);
        let mut edits = vec![edit(g, RCX, RDX)];
        assert_eq!(run(&mut lc, &mut edits), 0);
        assert_eq!(lc.insts[1], br(3, 1));
        assert_eq!(edits, [edit(g, RCX, RDX)]);
    }

    #[test]
    fn liveness_follows_the_other_side_through_its_successors() {
        // S jumps to a block that reads rdx: live through S.
        let mut lc = build(&[&[cmp(RDI, RSI), br(3, 1)], &[MInst::Jump { target: 4 }], &[add(RAX, RAX, RDX), RET], &[JUMP], &[add(RAX, RDX, RDX), RET]]);
        let g = lc.mblocks[3].start;
        let mut edits = vec![edit(g, RCX, RDX)];
        assert_eq!(run(&mut lc, &mut edits), 0);
        // ...and dead when that block writes it first.
        let mut lc = build(&[&[cmp(RDI, RSI), br(3, 1)], &[MInst::Jump { target: 4 }], &[add(RAX, RAX, RDX), RET], &[JUMP], &[add(RDX, RAX, RAX), add(RAX, RDX, RDX), RET]]);
        let mut edits = vec![edit(g, RCX, RDX)];
        assert_eq!(run(&mut lc, &mut edits), 1);
    }

    #[test]
    fn a_register_a_call_on_the_other_side_clobbers_is_dead() {
        let call = MInst::CallInd { rn: r(R10), info: 1 };
        let (mut lc, g) = diamond(&[call, RET]);
        let mut edits = vec![edit(g, RCX, RDX)];
        assert_eq!(run(&mut lc, &mut edits), 1);
        // A callee-saved register survives the call and is read after it.
        let (mut lc, g) = diamond(&[call, add(RAX, RAX, RBX), RET]);
        let mut edits = vec![edit(g, RCX, RBX)];
        assert_eq!(run(&mut lc, &mut edits), 0);
    }

    #[test]
    fn the_compare_keeps_its_operands() {
        // The move writes what the compare reads: it goes after it.
        let (mut lc, g) = diamond(&[add(RAX, RAX, RSI), RET]);
        lc.insts[2] = add(RAX, RAX, RAX);
        let mut edits = vec![edit(g, RCX, RDI)];
        assert_eq!(run(&mut lc, &mut edits), 1);
        assert_eq!(edits, [edit(1, RCX, RDI)]);
        // The instruction before the branch writes what the move reads.
        let mut lc = build(&[&[add(RCX, RDI, RSI), br(3, 1)], &[add(RAX, RAX, RSI), RET], &[add(RAX, RAX, RDX), RET], &[JUMP]]);
        let g = lc.mblocks[3].start;
        let mut edits = vec![edit(g, RCX, RDX)];
        assert_eq!(run(&mut lc, &mut edits), 1);
        assert_eq!(edits, [edit(1, RCX, RDX)]);
    }

    #[test]
    fn an_edit_before_the_branch_keeps_the_moves_after_it() {
        let (mut lc, g) = diamond(&[add(RAX, RAX, RSI), RET]);
        // An edit of the branching block between its compare and branch.
        let mut edits = vec![edit(1, R9, R8), edit(g, R8, RDX)];
        assert_eq!(run(&mut lc, &mut edits), 1);
        assert_eq!(edits, [edit(1, R9, R8), edit(1, R8, RDX)]);
    }

    #[test]
    fn a_block_with_another_way_in_keeps_its_moves() {
        // S also jumps to the edge block.
        let (mut lc, g) = diamond(&[MInst::Jump { target: 3 }]);
        let mut edits = vec![edit(g, RCX, RDX)];
        assert_eq!(run(&mut lc, &mut edits), 0);
        assert_eq!(edits, [edit(g, RCX, RDX)]);
    }

    #[test]
    fn spills_scratch_moves_and_long_runs_stay() {
        let (lc, g) = diamond(&[add(RAX, RAX, RSI), RET]);
        let spill = Edit { gap: g, from: Loc::Reg(RCX), to: Loc::Stack(0), class: RegClass::Int };
        let cycle = Edit { gap: g, from: Loc::Reg(RCX), to: Loc::Scratch, class: RegClass::Int };
        let unmanaged = edit(g, R11, RDX);
        for bad in [spill, cycle, unmanaged] {
            let mut lc = build(&[&lc.insts[0..2], &lc.insts[2..4], &lc.insts[4..6], &[JUMP]]);
            let mut edits = vec![edit(g, R8, R9), bad];
            assert_eq!(run(&mut lc, &mut edits), 0, "{bad:?}");
        }
        let mut lc = build(&[&lc.insts[0..2], &lc.insts[2..4], &lc.insts[4..6], &[JUMP]]);
        let mut edits: Vec<Edit> = [R8, R9, R10, RBX, R12].into_iter().map(|d| edit(g, RCX, d)).collect();
        assert_eq!(run(&mut lc, &mut edits), 0);
    }

    #[test]
    fn constants_and_reloads_move_with_the_copies() {
        let (mut lc, g) = diamond(&[add(RAX, RAX, RSI), RET]);
        let konst = Edit { gap: g, from: Loc::Remat(7), to: Loc::Reg(RDX), class: RegClass::Int };
        let reload = Edit { gap: g, from: Loc::Stack(3), to: Loc::Reg(R8), class: RegClass::Int };
        let mut edits = vec![konst, reload];
        assert_eq!(run(&mut lc, &mut edits), 1);
        assert_eq!(edits, [Edit { gap: 0, ..konst }, Edit { gap: 0, ..reload }]);
        // Reloads stay when they are not asked for.
        let (mut lc, _) = diamond(&[add(RAX, RAX, RSI), RET]);
        let mut edits = vec![konst, reload];
        let forward: Vec<u32> = (0..lc.num_mblock_ids).collect();
        assert_eq!(hoist(&mut lc, &forward, &mut edits, false, &reg_env(), &[]), 0);
    }

    #[test]
    fn cold_edges_and_loop_exits_keep_their_moves() {
        let (mut lc, g) = diamond(&[add(RAX, RAX, RSI), RET]);
        lc.mblocks[3].cold = true;
        let mut edits = vec![edit(g, RCX, RDX)];
        assert_eq!(run(&mut lc, &mut edits), 0);
        // ...unless the branch is cold too.
        lc.mblocks[0].cold = true;
        assert_eq!(run(&mut lc, &mut edits), 1);
        // Blocks 0 and 1 form a loop that the edge leaves.
        let (mut lc, g) = diamond(&[MInst::Jump { target: 0 }]);
        lc.order_block = vec![0, 1, 2];
        lc.loop_of = vec![0, 0, NONE];
        lc.loop_parent = vec![NONE];
        let mut edits = vec![edit(g, RCX, RDX)];
        assert_eq!(run(&mut lc, &mut edits), 0);
        // The same edge inside the loop.
        lc.loop_of = vec![0, 0, 0];
        assert_eq!(run(&mut lc, &mut edits), 1);
    }

    fn reload(gap: u32, slot: u32, to: PReg) -> Edit {
        Edit { gap, from: Loc::Stack(slot), to: Loc::Reg(to), class: RegClass::Int }
    }

    #[test]
    fn the_other_side_drops_the_moves_already_made() {
        // S begins with the same reload and copy as the edge block.
        let (mut lc, g) = diamond(&[add(RAX, R8, RDX), RET]);
        let s = lc.mblocks[1].start;
        let mut edits = vec![reload(s, 3, R8), edit(s, RCX, RDX), reload(g, 3, R8), edit(g, RCX, RDX)];
        assert_eq!(run(&mut lc, &mut edits), 1);
        assert_eq!(edits, [reload(0, 3, R8), edit(0, RCX, RDX)]);
    }

    #[test]
    fn the_other_side_keeps_moves_whose_value_changed() {
        let s = 2;
        let hoisted = |g| [reload(g, 3, R8), edit(g, RCX, RDX)];
        // The source, the destination, or the slot is written first.
        let cases: [(&[MInst], Edit); 4] = [
            (&[add(RCX, RAX, RAX), add(RAX, RCX, RDX), RET], edit(s + 1, RCX, RDX)),
            (&[add(RDX, RAX, RAX), add(RAX, RAX, RDX), RET], edit(s + 1, RCX, RDX)),
            (&[MInst::CallInd { rn: r(R10), info: 1 }, add(RAX, RAX, RDX), RET], edit(s + 1, RCX, RDX)),
            (&[add(RAX, RAX, R8), RET], reload(s, 3, R8)),
        ];
        for (body, kept) in cases {
            let (mut lc, g) = diamond(body);
            let mut edits = vec![kept];
            edits.extend(hoisted(g));
            if kept.gap == s {
                // A spill of another value to the slot (a vector over slots
                // 2 and 3) before the reload.
                edits.insert(0, Edit { gap: s, from: Loc::Reg(xmm(0)), to: Loc::Stack(2), class: RegClass::Vector });
            }
            let before = edits.clone();
            assert_eq!(run(&mut lc, &mut edits), 1);
            assert_eq!(edits.len(), before.len(), "{kept:?}");
            assert!(edits.contains(&kept), "{kept:?}");
        }
        // A value rematerialized from a register that changed since.
        let (mut lc, g) = diamond(&[add(RBX, RBX, RBX), add(RAX, RAX, R9), add(RDX, RAX, RAX), RET]);
        let remat = |gap| Edit { gap, from: Loc::RematBase(5, Some(RBX)), to: Loc::Reg(R9), class: RegClass::Int };
        let mut edits = vec![remat(s), remat(s + 1), edit(g, RCX, RDX)];
        assert_eq!(run(&mut lc, &mut edits), 1);
        assert_eq!(edits, [edit(0, RCX, RDX), remat(s), remat(s + 1)]);
    }

    #[test]
    fn wide_vector_slots_overlap_every_slot_they_cover() {
        let s = 2;
        let vreload = |gap, slot, to| Edit { gap, from: Loc::Stack(slot), to: Loc::Reg(to), class: RegClass::Vector };
        let vspill = |gap, slot| Edit { gap, from: Loc::Reg(xmm(0)), to: Loc::Stack(slot), class: RegClass::Vector };
        let ispill = |gap, slot| Edit { gap, from: Loc::Reg(RAX), to: Loc::Stack(slot), class: RegClass::Int };
        // (A write, then the move S repeats after it, the hoisted move.)
        let cases = |g: u32| {
            [
                // A vector over slots 2.. written over a reload of slot 5.
                (vspill(s, 2), reload(s, 5, R8), reload(g, 5, R8)),
                // Slot 5 written inside a vector reloaded from slots 2...
                (ispill(s, 5), vreload(s, 2, xmm(1)), vreload(g, 2, xmm(1))),
            ]
        };
        let g = diamond(&[add(RAX, RAX, RSI), RET]).1;
        for units in [2, 4, 8] {
            for (write, again, hoisted) in cases(g) {
                let (mut lc, _) = diamond(&[add(RAX, RAX, RSI), RET]);
                let mut edits = vec![write, again, hoisted];
                let forward: Vec<u32> = (0..lc.num_mblock_ids).collect();
                let env = RegEnv { vector_units: units, ..reg_env() };
                assert_eq!(hoist(&mut lc, &forward, &mut edits, true, &env, &[]), 1);
                // ...which reach slot 5 only when they are 256 or 512 bits.
                let kept = edits.contains(&again);
                assert_eq!(kept, units > 2, "{units} {write:?}");
            }
        }
    }

    #[test]
    fn a_win64_call_ends_what_a_wide_vector_register_holds() {
        // S reloads xmm6 (as the hoisted move did), calls a Win64 function,
        // and reloads it again.
        let s = 2;
        let call = MInst::CallInd { rn: r(R10), info: 2 };
        let reload = |gap, class| Edit { gap, from: Loc::Stack(2), to: Loc::Reg(xmm(6)), class };
        let cases = [
            (RegClass::Vector, win64_avx_reg_env(), true),
            (RegClass::Vector, avx_reg_env(), true),
            // A 128-bit vector, or a float: the call keeps the low 128 bits.
            (RegClass::Vector, win64_reg_env(), false),
            (RegClass::Float, win64_avx_reg_env(), false),
        ];
        for (class, env, kept) in cases {
            let (mut lc, g) = diamond(&[call, add(RAX, RAX, RSI), RET]);
            let mut edits = vec![reload(s, class), reload(s + 1, class), reload(g, class)];
            let forward: Vec<u32> = (0..lc.num_mblock_ids).collect();
            assert_eq!(hoist(&mut lc, &forward, &mut edits, true, &env, &[]), 1);
            let mut want = vec![reload(0, class)];
            if kept {
                want.push(reload(s + 1, class));
            }
            assert_eq!(edits, want, "{class:?} {}", env.vector_units);
        }
    }

    #[test]
    fn the_other_side_tracks_only_allocator_registers() {
        // r11 (the emitter's scratch) changes behind the allocator's back.
        let s = 2;
        let (mut lc, g) = diamond(&[add(R11, RAX, RAX), add(RAX, RAX, RCX), RET]);
        let copy = |gap| Edit { gap, from: Loc::Reg(R11), to: Loc::Reg(RCX), class: RegClass::Int };
        let mut edits = vec![copy(s), copy(s + 1), reload(g, 3, R8)];
        assert_eq!(run(&mut lc, &mut edits), 1);
        assert_eq!(edits, [reload(0, 3, R8), copy(s), copy(s + 1)]);
    }

    #[test]
    fn two_constants_of_the_same_value_are_the_same_move() {
        // Values 7, 8 and 9 are rematerialized from `mov rdx, ..`; 7 and 9
        // put the same value in the register.
        let s = 2;
        let (mut lc, g) = diamond(&[add(RAX, RAX, RSI), RET]);
        let at = lc.insts.len() as u32;
        lc.insts.push(MInst::MovImm { sz: Sz::Q, rd: r(RDX), value: 0x1_0000_0005 });
        lc.insts.push(MInst::MovImm { sz: Sz::L, rd: r(RDX), value: 0x1_0000_0005 });
        let remat_def = [NONE, NONE, NONE, NONE, NONE, NONE, NONE, at, at + 1, at];
        let konst = |gap, v| Edit { gap, from: Loc::Remat(v), to: Loc::Reg(RCX), class: RegClass::Int };
        let forward: Vec<u32> = (0..lc.num_mblock_ids).collect();
        let mut edits = vec![konst(s, 9), konst(s + 1, 8), konst(g, 7)];
        assert_eq!(hoist(&mut lc, &forward, &mut edits, true, &reg_env(), &remat_def), 1);
        // (A 32-bit move clears the upper half: another value.)
        assert_eq!(edits, [konst(0, 7), konst(s + 1, 8)]);
    }

    #[test]
    fn the_other_side_keeps_its_moves_when_entered_elsewhere() {
        // Block 4 also jumps to S, without the hoisted moves.
        let mut lc = build(&[&[cmp(RDI, RSI), br(3, 1)], &[add(RAX, R8, RAX), RET], &[add(RAX, RAX, RDX), RET], &[JUMP], &[MInst::Jump { target: 1 }]]);
        let (s, g) = (lc.mblocks[1].start, lc.mblocks[3].start);
        let mut edits = vec![reload(s, 3, R8), reload(g, 3, R8)];
        assert_eq!(run(&mut lc, &mut edits), 1);
        assert_eq!(edits, [reload(0, 3, R8), reload(s, 3, R8)]);
    }

    #[test]
    fn a_landing_pad_reads_what_its_call_leaves() {
        // The other side invokes; its pad reads rbx.
        let call = MInst::CallInd { rn: r(R10), info: 1 };
        let invoke = MInst::Invoke { normal: 4, pad: 5, catch: false, noreturn: false };
        let blocks: [&[MInst]; 6] = [&[cmp(RDI, RSI), br(3, 1)], &[call, invoke], &[add(RAX, RAX, RDX), RET], &[JUMP], &[RET], &[add(RAX, RBX, RBX), RET]];
        let mut lc = build(&blocks);
        let g = lc.mblocks[3].start;
        let mut edits = vec![edit(g, RCX, RBX)];
        assert_eq!(run(&mut lc, &mut edits), 0);
        // A register the call clobbers and the pad does not read is dead.
        let mut lc = build(&blocks);
        let mut edits = vec![edit(g, RCX, RDX)];
        assert_eq!(run(&mut lc, &mut edits), 1);
        // An edit of the normal edge (after the call) does not define the
        // register for the pad.
        let mut lc = build(&blocks);
        let at = lc.mblocks[1].end - 1;
        let mut edits = vec![edit(at, RCX, RBX), edit(g, RCX, RBX)];
        assert_eq!(run(&mut lc, &mut edits), 0);
    }

    #[test]
    fn wave19_hoist_insts_eliminates_self_loop_backedge_trampoline() {
        // Mirrors `ahash::fallback_hash::write_over_16`:
        // 0 (loop body): cmp r8, 32; ja 2, 1   1 (exit): ret (rcx dead)
        // 2 (edge): add rcx, 32; jmp 0
        let inc_ptr = MInst::AluImm { op: AluOp::Add, sz: Sz::Q, flags: false, rd: r(RCX), rn: r(RCX), imm: 32 };
        let cmp_len = MInst::CmpImm { sz: Sz::Q, rn: r(R8), imm: 32 };
        let br_loop = MInst::CondBr { cc: Cc::A, taken: 2, not_taken: 1 };
        let mut lc = build(&[&[cmp_len, br_loop], &[RET], &[inc_ptr, MInst::Jump { target: 0 }]]);
        lc.order_block = vec![0, 1, 0];
        lc.loop_of = vec![0, NONE];
        lc.loop_parent = vec![NONE];
        let mut edits = Vec::new();
        // Include an out-of-block stashed `remat_def` (as created by `elide_dead_remat_defs`).
        let stashed_idx = lc.insts.len() as u32;
        let stashed_const = MInst::MovImm { sz: Sz::Q, rd: r(RAX), value: 0x1234 };
        lc.insts.push(stashed_const);
        let mut remat = vec![stashed_idx];
        let forward: Vec<u32> = (0..lc.num_mblock_ids).collect();
        assert_eq!(hoist_insts(&mut lc, &forward, &mut edits, &mut remat), 1);
        let b0 = &lc.insts[lc.mblocks[0].start as usize..lc.mblocks[0].end as usize];
        assert_eq!(b0, &[inc_ptr, cmp_len, MInst::CondBr { cc: Cc::A, taken: 0, not_taken: 1 }]);
        let b2 = &lc.insts[lc.mblocks[2].start as usize..lc.mblocks[2].end as usize];
        assert_eq!(b2, &[MInst::Jump { target: 0 }]);
        assert_eq!(lc.insts[remat[0] as usize], stashed_const, "stashed out-of-block remat_def must remain valid");
    }

    #[test]
    fn wave19_hoist_insts_respects_liveness_cmp_operands_and_partial_flags() {
        let inc_ptr = MInst::AluImm { op: AluOp::Add, sz: Sz::Q, flags: false, rd: r(RCX), rn: r(RCX), imm: 32 };
        let cmp_len = MInst::CmpImm { sz: Sz::Q, rn: r(R8), imm: 32 };
        let br_loop = MInst::CondBr { cc: Cc::A, taken: 2, not_taken: 1 };
        // 1. Live on exit path S -> must NOT hoist (T6).
        let mut lc = build(&[&[cmp_len, br_loop], &[add(RAX, RAX, RCX), RET], &[inc_ptr, MInst::Jump { target: 0 }]]);
        let forward: Vec<u32> = (0..lc.num_mblock_ids).collect();
        assert_eq!(hoist_insts(&mut lc, &forward, &mut Vec::new(), &mut Vec::new()), 0);
        // 2. Compare reads rd -> must NOT hoist (T7).
        let cmp_rcx = MInst::CmpImm { sz: Sz::Q, rn: r(RCX), imm: 32 };
        let mut lc = build(&[&[cmp_rcx, br_loop], &[RET], &[inc_ptr, MInst::Jump { target: 0 }]]);
        assert_eq!(hoist_insts(&mut lc, &forward, &mut Vec::new(), &mut Vec::new()), 0);
        // 3. Partial-flag setter (`AluImm { Add, flags: true, imm: 1 }` -> `inc`) -> must NOT hoist (T8).
        let inc_flags = MInst::AluImm { op: AluOp::Add, sz: Sz::Q, flags: true, rd: r(R8), rn: r(R8), imm: 1 };
        let mut lc = build(&[&[inc_flags, br_loop], &[RET], &[inc_ptr, MInst::Jump { target: 0 }]]);
        assert_eq!(hoist_insts(&mut lc, &forward, &mut Vec::new(), &mut Vec::new()), 0);
        // 4. RSP destination -> must NOT hoist (T5).
        let bad_rsp = MInst::AluImm { op: AluOp::Add, sz: Sz::Q, flags: false, rd: r(RSP), rn: r(RCX), imm: 32 };
        let mut lc = build(&[&[cmp_len, br_loop], &[RET], &[bad_rsp, MInst::Jump { target: 0 }]]);
        assert_eq!(hoist_insts(&mut lc, &forward, &mut Vec::new(), &mut Vec::new()), 0);
    }
}
