//! Place single-predecessor loop back-edge split blocks immediately before
//! their loop header so the back-edge falls straight through into the header
//! with zero unconditional `jmp`.
//!
//! ```text
//!     pre: ...                     pre: ...
//!     H:   <body>                       jmp H
//!          cmp i, N                E:   <back-edge phi moves>
//!          jae exit       =>       H:   <body>
//!     E:   <back-edge moves>            cmp i, N
//!          jmp H                        jb E
//!     exit: ...                    exit: ...
//! ```
//!
//! When `edge_hoist` cannot hoist a loop's back-edge parallel moves (e.g.,
//! `> MAX_MOVES`, register rotation cycles using `R11`, or moves overwriting
//! exit-live registers as in `sha2::sha512::compress512`), placing the
//! auxiliary edge block `E` immediately before `H` eliminates one unconditional
//! `jmp` per continuing iteration while treating `E` as an opaque state
//! transformer (zero register-allocation or live-range changes).
//!
//! Formally verified in `wave23_backedge_layout_and_scale_iv.lean` §1 (T1–T9).
//!
//! `FORGE_X86_NO_BACKEDGE_LAYOUT=1` disables this pass.

use super::{LowerCtx, MInst, NONE, elided_copy, is_terminator_inst};

/// `FORGE_X86_NO_BACKEDGE_LAYOUT=1`: keep back-edge split blocks in place.
pub(super) fn enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !std::env::var("FORGE_X86_NO_BACKEDGE_LAYOUT").is_ok_and(|v| !v.is_empty() && v != "0"))
}

/// Relocates qualifying innermost-loop back-edge auxiliary split blocks `E`
/// immediately before their loop header `H` in `lc.emit_seq`.
///
/// Must run after `tail_merge` and `call_sink` and before `ec.live_blocks` /
/// `shrink_wrap::plan`. Returns the number of relocated edge blocks.
pub(super) fn place(lc: &mut LowerCtx, forward: &[u32], tails_from: u32) -> u32 {
    if lc.fast
        || lc.skip_fetch_padding
        || lc.loop_of.is_empty()
        || lc.loop_header.is_empty()
        || lc.emit_seq.len() < 3
        || lc.pgo_entry_count.is_some()
    {
        return 0;
    }

    let main_blocks = lc.order_block.len() as u32;
    let num_ids = lc.num_mblock_ids as usize;
    let num_loops = lc.loop_header.len();

    let emitted = |li: u32| li == 0 || forward[lc.mblocks[li as usize].id as usize] == lc.mblocks[li as usize].id;
    let (mut live, skipped): (Vec<u32>, Vec<u32>) = lc.emit_seq.iter().copied().partition(|&li| emitted(li));
    if live.len() < 3 {
        return 0;
    }

    // Track fixed blocks (landing pads and jump-table targets) that must not be relocated.
    let mut fixed = vec![false; num_ids];
    for mi in &lc.insts {
        if let MInst::Invoke { pad, .. } = *mi {
            let p = forward[pad as usize] as usize;
            if p < num_ids {
                fixed[p] = true;
            }
        }
    }
    for &t in &lc.jt_targets {
        let f = forward[t as usize] as usize;
        if f < num_ids {
            fixed[f] = true;
        }
    }

    // Identify inner loops (loops that have no child loop).
    let mut has_child = vec![false; num_loops];
    for &p in &lc.loop_parent {
        if p != NONE && (p as usize) < num_loops {
            has_child[p as usize] = true;
        }
    }

    // Check whether a live block is terminatorless (falls through implicitly,
    // e.g. a `tail_merge` host block falling into its shared suffix).
    let is_terminatorless = |li: u32| -> bool {
        let mb = &lc.mblocks[li as usize];
        mb.end <= mb.start || !is_terminator_inst(lc.insts[mb.end as usize - 1])
    };

    // Count ALL incoming edges (explicit forwarded branches + implicit fallthroughs)
    // and record unique CondBr predecessors for each forwarded block ID.
    let mut in_refs = vec![0u32; num_ids];
    let mut cond_pred: Vec<Option<(usize, u32)>> = vec![None; num_ids];
    for (pos, &li) in live.iter().enumerate() {
        let mb = &lc.mblocks[li as usize];
        if is_terminatorless(li) {
            if pos + 1 < live.len() {
                let next_id = forward[lc.mblocks[live[pos + 1] as usize].id as usize] as usize;
                if next_id < num_ids {
                    in_refs[next_id] += 1;
                }
            }
            continue;
        }
        let last = lc.insts[mb.end as usize - 1];
        match last {
            MInst::Jump { target } => {
                let t = forward[target as usize] as usize;
                if t < num_ids {
                    in_refs[t] += 1;
                }
            }
            MInst::Invoke { normal, pad, .. } => {
                for tgt in [normal, pad] {
                    let t = forward[tgt as usize] as usize;
                    if t < num_ids {
                        in_refs[t] += 1;
                    }
                }
            }
            MInst::CondBr { taken, not_taken, .. } => {
                let t = forward[taken as usize];
                let e = forward[not_taken as usize];
                if (t as usize) < num_ids {
                    in_refs[t as usize] += 1;
                }
                if (e as usize) < num_ids {
                    in_refs[e as usize] += 1;
                }
                if t != e {
                    if (t as usize) < num_ids {
                        cond_pred[t as usize] = Some((pos, e));
                    }
                    if (e as usize) < num_ids {
                        cond_pred[e as usize] = Some((pos, t));
                    }
                }
            }
            MInst::CmpBr3 { eq, lt, gt } => {
                for tgt in [eq, lt, gt] {
                    let t = forward[tgt as usize] as usize;
                    if t < num_ids {
                        in_refs[t] += 1;
                    }
                }
            }
            MInst::JumpTable { start, len, .. } => {
                let slice = &lc.jt_targets[start as usize..(start + len) as usize];
                for &tgt in slice {
                    let t = forward[tgt as usize] as usize;
                    if t < num_ids {
                        in_refs[t] += 1;
                    }
                }
            }
            MInst::Ret { .. }
            | MInst::TailCall { .. }
            | MInst::TailCallInd { .. }
            | MInst::TailCallIndMem { .. }
            | MInst::Trap { .. } => {}
            _ => return 0,
        }
    }

    // Record pre-move implicit fallthrough successors so we can assert
    // exact preservation after reordering (Lean T5–T6).
    #[cfg(debug_assertions)]
    let orig_implicit: Vec<(u32, Option<u32>)> = live
        .iter()
        .enumerate()
        .filter(|&(_, &li)| is_terminatorless(li))
        .map(|(pos, &li)| (li, live.get(pos + 1).copied()))
        .collect();

    // Map each loop header IR block to its emitted main machine block id.
    let mut moved = 0u32;
    for l in 0..num_loops {
        if has_child[l] {
            continue;
        }
        let hdr_ir = lc.loop_header[l];
        let Some(h_pos) = live.iter().position(|&li| {
            let mb = &lc.mblocks[li as usize];
            mb.id < main_blocks && lc.order_block.get(mb.id as usize) == Some(&hdr_ir)
        }) else {
            continue;
        };
        if h_pos == 0 {
            continue;
        }
        let h_li = live[h_pos];
        let h_mb = &lc.mblocks[h_li as usize];
        if h_mb.cold || h_mb.sunk || h_mb.ir_block == NONE {
            continue;
        }
        let h_id = h_mb.id;

        // Find all genuine auxiliary back-edge split blocks jumping to `H`
        // from inside loop `l`. Require a single latch candidate.
        let mut cand: Option<usize> = None;
        let mut multi = false;
        for (e_pos, &e_li) in live.iter().enumerate() {
            if e_pos == 0 || e_pos == h_pos {
                continue;
            }
            let e_mb = &lc.mblocks[e_li as usize];
            let e_id = e_mb.id;
            // Must jump to H.
            if e_mb.end <= e_mb.start {
                continue;
            }
            let (last_inst, body) = lc.insts[e_mb.start as usize..e_mb.end as usize].split_last().unwrap();
            let MInst::Jump { target } = *last_inst else { continue };
            if forward[target as usize] != h_id {
                continue;
            }
            // Must be directly inside loop `l`.
            if e_mb.ir_block == NONE || lc.loop_of.get(e_mb.ir_block as usize).copied().unwrap_or(NONE) != l as u32 {
                continue;
            }
            // Reject multi-latch loops if any other in-loop block also jumps to H.
            if cand.is_some() {
                multi = true;
                break;
            }
            // Must sit strictly after H (otherwise it already precedes or falls into H),
            // be a genuine auxiliary edge block (not main, not tail_merge suffix),
            // non-cold, non-sunk, not fixed, purely edge copies + Jump.
            if e_pos <= h_pos
                || e_id < main_blocks
                || e_id >= tails_from
                || e_mb.shared_tail
                || e_mb.cold
                || e_mb.sunk
                || fixed[e_id as usize]
                || !body.iter().all(elided_copy)
            {
                multi = true;
                break;
            }
            // Exactly one incoming edge (a CondBr with distinct targets from inside loop `l`).
            if in_refs[e_id as usize] != 1 {
                multi = true;
                break;
            }
            let Some((pred_pos, other_id)) = cond_pred[e_id as usize] else {
                multi = true;
                break;
            };
            if other_id == e_id {
                multi = true;
                break;
            }
            let pred_mb = &lc.mblocks[live[pred_pos] as usize];
            if pred_mb.ir_block == NONE || lc.loop_of.get(pred_mb.ir_block as usize).copied().unwrap_or(NONE) != l as u32 {
                multi = true;
                break;
            }
            cand = Some(e_pos);
        }
        if multi {
            continue;
        }
        let Some(e_pos) = cand else { continue };
        // Also reject if any other in-loop block directly branches to H via CondBr
        // or falls through into H (keeps strictly single-latch loops).
        let other_in_loop_backedge = live.iter().enumerate().any(|(pos, &li)| {
            if pos == e_pos {
                return false;
            }
            let mb = &lc.mblocks[li as usize];
            if mb.ir_block == NONE || lc.loop_of.get(mb.ir_block as usize).copied().unwrap_or(NONE) != l as u32 {
                return false;
            }
            if is_terminatorless(li) {
                return pos + 1 == h_pos;
            }
            match lc.insts[mb.end as usize - 1] {
                MInst::Jump { target } => forward[target as usize] == h_id,
                MInst::CondBr { taken, not_taken, .. } => {
                    forward[taken as usize] == h_id || forward[not_taken as usize] == h_id
                }
                MInst::Invoke { normal, pad, .. } => forward[normal as usize] == h_id || forward[pad as usize] == h_id,
                MInst::CmpBr3 { eq, lt, gt } => {
                    forward[eq as usize] == h_id || forward[lt as usize] == h_id || forward[gt as usize] == h_id
                }
                MInst::JumpTable { start, len, .. } => lc.jt_targets[start as usize..(start + len) as usize]
                    .iter()
                    .any(|&tgt| forward[tgt as usize] == h_id),
                _ => false,
            }
        });
        if other_in_loop_backedge {
            continue;
        }
        // Mandatory implicit-fallthrough preservation guards (Lean T5–T6):
        // never break adjacency of a terminatorless (`tail_merge`) block at
        // `h_pos - 1` or `e_pos - 1`.
        if is_terminatorless(live[h_pos - 1]) || is_terminatorless(live[e_pos - 1]) {
            continue;
        }
        // Perform `moveBefore(live, h_pos, e_pos)`: remove E at `e_pos` and insert at `h_pos`.
        let e_li = live.remove(e_pos);
        live.insert(h_pos, e_li);
        // Keep `cond_pred` positions accurate for subsequent loops.
        for (p, _) in cond_pred.iter_mut().flatten() {
            if *p == e_pos {
                *p = h_pos;
            } else if *p >= h_pos && *p < e_pos {
                *p += 1;
            }
        }
        moved += 1;
    }

    if moved == 0 {
        return 0;
    }

    #[cfg(debug_assertions)]
    {
        for (tli, orig_next) in orig_implicit {
            let pos = live.iter().position(|&x| x == tli).expect("terminatorless block preserved");
            assert_eq!(live.get(pos + 1).copied(), orig_next, "implicit fallthrough must be preserved");
        }
    }

    let mut seq = Vec::with_capacity(lc.emit_seq.len());
    seq.extend_from_slice(&live);
    seq.extend_from_slice(&skipped);
    debug_assert_eq!(seq.len(), lc.emit_seq.len());
    debug_assert_eq!(seq[0], lc.emit_seq[0]);
    lc.emit_seq = seq;
    moved
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inst::Cc;
    use crate::lower::MBlock;
    use crate::regs::RAX;
    use forge_codegen::Reg;

    fn mk_block(id: u32, start: u32, end: u32, ir_block: u32) -> MBlock {
        MBlock {
            id,
            start,
            end,
            params: Default::default(),
            args: Default::default(),
            cold: false,
            sunk: false,
            shared_tail: false,
            ir_block,
        }
    }

    #[test]
    fn wave23_places_backedge_split_block_before_loop_header() {
        // Layout: B0 (preheader) -> B1 (header, loop 0) -> B3 (aux backedge -> B1) -> B2 (exit)
        // IR blocks: 0 (pre, no loop), 1 (header/latch, loop 0), 2 (exit, no loop).
        let mut lc = LowerCtx::default();
        lc.insts = vec![
            MInst::Jump { target: 1 },                         // B0: 0..1
            MInst::CondBr { cc: Cc::B, taken: 3, not_taken: 2 }, // B1: 1..2
            MInst::Ret { info: 0 },                            // B2: 2..3
            MInst::Jump { target: 1 },                         // B3 (aux): 3..4
        ];
        lc.mblocks = vec![
            mk_block(0, 0, 1, 0),
            mk_block(1, 1, 2, 1),
            mk_block(2, 2, 3, 2),
            mk_block(3, 3, 4, 1),
        ];
        lc.num_mblock_ids = 4;
        lc.order_block = vec![0, 1, 2]; // ids 0..3 are main, id 3 is aux
        lc.loop_of = vec![NONE, 0, NONE];
        lc.loop_parent = vec![NONE];
        lc.loop_header = vec![1];
        lc.emit_seq = vec![0, 1, 3, 2];
        let forward = vec![0, 1, 2, 3];

        let moved = place(&mut lc, &forward, NONE);
        assert_eq!(moved, 1);
        assert_eq!(lc.emit_seq, vec![0, 3, 1, 2]);
    }

    #[test]
    fn wave23_refuses_breaking_terminatorless_tail_merge_fallthrough() {
        // B0 is terminatorless (tail_merge host falling straight into B1)!
        let mut lc = LowerCtx::default();
        lc.insts = vec![
            MInst::Mov { rd: Reg::preg(RAX), rm: Reg::preg(RAX) }, // B0: terminatorless!
            MInst::CondBr { cc: Cc::B, taken: 3, not_taken: 2 }, // B1: header
            MInst::Ret { info: 0 },                            // B2: exit
            MInst::Jump { target: 1 },                         // B3: aux backedge
        ];
        lc.mblocks = vec![
            mk_block(0, 0, 1, 0),
            mk_block(1, 1, 2, 1),
            mk_block(2, 2, 3, 2),
            mk_block(3, 3, 4, 1),
        ];
        lc.num_mblock_ids = 4;
        lc.order_block = vec![0, 1, 2];
        lc.loop_of = vec![NONE, 0, NONE];
        lc.loop_parent = vec![NONE];
        lc.loop_header = vec![1];
        lc.emit_seq = vec![0, 1, 3, 2];
        let forward = vec![0, 1, 2, 3];

        let moved = place(&mut lc, &forward, NONE);
        assert_eq!(moved, 0);
        assert_eq!(lc.emit_seq, vec![0, 1, 3, 2]);
    }

    #[test]
    fn wave23_refuses_shared_tail_and_nested_loop_header() {
        // Case A: E.id >= tails_from (shared tail block) must not move.
        let mut lc = LowerCtx::default();
        lc.insts = vec![
            MInst::Jump { target: 1 },
            MInst::CondBr { cc: Cc::B, taken: 3, not_taken: 2 },
            MInst::Ret { info: 0 },
            MInst::Jump { target: 1 },
        ];
        lc.mblocks = vec![
            mk_block(0, 0, 1, 0),
            mk_block(1, 1, 2, 1),
            mk_block(2, 2, 3, 2),
            mk_block(3, 3, 4, 1),
        ];
        lc.num_mblock_ids = 4;
        lc.order_block = vec![0, 1, 2];
        lc.loop_of = vec![NONE, 0, NONE];
        lc.loop_parent = vec![NONE];
        lc.loop_header = vec![1];
        lc.emit_seq = vec![0, 1, 3, 2];
        let forward = vec![0, 1, 2, 3];

        assert_eq!(place(&mut lc, &forward, 3), 0);

        // Case B: loop 0 has a child loop 1 -> outer loop 0 must not move.
        lc.loop_parent = vec![NONE, 0];
        lc.loop_header = vec![1, 2];
        assert_eq!(place(&mut lc, &forward, NONE), 0);
    }

    #[test]
    fn wave23_relocates_two_independent_loops_and_rejects_jt_multi_latch() {
        // Two independent innermost loops (loop 0: H1 with aux E4; loop 1: H2 with aux E5)
        // separated by exit B3; both back-edge split blocks must relocate cleanly.
        let mut lc = LowerCtx::default();
        lc.insts = vec![
            MInst::Jump { target: 1 },                           // B0 (pre0): 0..1
            MInst::CondBr { cc: Cc::B, taken: 4, not_taken: 2 }, // B1 (H0): 1..2
            MInst::CondBr { cc: Cc::B, taken: 5, not_taken: 3 }, // B2 (H1): 2..3
            MInst::Ret { info: 0 },                              // B3 (exit): 3..4
            MInst::Jump { target: 1 },                           // B4 (E0 -> H0): 4..5
            MInst::Jump { target: 2 },                           // B5 (E1 -> H1): 5..6
        ];
        lc.mblocks = vec![
            mk_block(0, 0, 1, 0),
            mk_block(1, 1, 2, 1),
            mk_block(2, 2, 3, 2),
            mk_block(3, 3, 4, 3),
            mk_block(4, 4, 5, 1),
            mk_block(5, 5, 6, 2),
        ];
        lc.num_mblock_ids = 6;
        lc.order_block = vec![0, 1, 2, 3];
        lc.loop_of = vec![NONE, 0, 1, NONE];
        lc.loop_parent = vec![NONE, NONE];
        lc.loop_header = vec![1, 2];
        lc.emit_seq = vec![0, 1, 4, 2, 5, 3];
        let forward = vec![0, 1, 2, 3, 4, 5];

        let moved = place(&mut lc, &forward, NONE);
        assert_eq!(moved, 2);
        assert_eq!(lc.emit_seq, vec![0, 4, 1, 5, 2, 3]);
    }
}
