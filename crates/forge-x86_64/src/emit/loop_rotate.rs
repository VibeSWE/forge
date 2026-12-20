//! Rotate loops whose exit test sits at the top: move the header behind the
//! latch that jumps back to it, so the latch falls into the test and the
//! test's branch back into the body replaces the latch's `jmp`.
//!
//! ```text
//!     P:  ...                     P:  ...         (a jump to H, or a copy of a
//!     H:  cmp i, n                                 2-instruction test: `entry_test`)
//!         jae X                   B:  <body>
//!     B:  <body>                      ...
//!         ...             =>      L:  <latch>
//!     L:  <latch>                 H:  cmp i, n
//!         jmp H                       jb B
//!     X:  ...                     X:  ...
//! ```
//!
//! Every iteration through the latch runs one branch instruction less (the
//! latch's `jmp`; one taken branch per iteration either way). Rotation is
//! skipped where it would cost a taken branch per iteration or per entry:
//!
//! - another block of the loop branches back to the header (a `continue`
//!   path, the exits of an unrolled body): it would now reach the test and
//!   then branch back to the body, a second taken branch per iteration;
//! - the block before the header falls into it, unless it does so by a jump
//!   the emitter replaces by a copy of a lone test (`entry_test`) falling
//!   into the header's old successor (which the block falls into after the
//!   move).
//!
//! Entries that already jumped to the header pay the test's branch to the
//! body once per entry, and the exit pays a `jmp` when the block after the
//! latch is not the test's exit.
//!
//! The header may bring the block before it along when the latch jumps to
//! that block and it only falls into the header (a back-edge block of moves
//! or a latch tail the IR layout put in front of the header): `[E, H]` moves
//! as one unit, keeping `E` falling into `H`.
//!
//! The pass only permutes `lc.emit_seq`: every block keeps its instructions
//! and its branch targets (labels), and the emitter materializes whichever
//! fallthroughs the new order lacks. It refuses to change the successor of a
//! block without a terminator (a `tail_merge` host falling into its shared
//! suffix), never moves the entry block, landing pads, jump-table targets,
//! shared tails, cold or sunk blocks.
//!
//! Formally verified in `wave27_layout_loop_rotation.lean`:
//! `emit_simulates_cfg` (any order with the entry first and terminatorless
//! successors kept runs the CFG), `rotate_preserves_semantics` (the guards
//! below imply those conditions), and `rotated_loop_saves_one_branch` (cost).
//!
//! `FORGE_X86_NO_LOOP_ROTATE=1` disables this pass.

use forge_codegen::Edit;

use super::{LowerCtx, MInst, NONE, is_terminator_inst};

/// `FORGE_X86_NO_LOOP_ROTATE=1`: keep loop headers in front of their bodies.
pub(super) fn enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !std::env::var("FORGE_X86_NO_LOOP_ROTATE").is_ok_and(|v| !v.is_empty() && v != "0"))
}

/// Functions with more emitted blocks than this keep their order (the pass
/// is quadratic in the worst case).
const MAX_BLOCKS: usize = 20_000;

/// Rotates top-tested loops behind their jump latch in `lc.emit_seq`.
///
/// Must run after `backedge_layout::place` and before `ec.live_blocks` /
/// `shrink_wrap::plan`. Returns the number of rotated loops.
pub(super) fn rotate(lc: &mut LowerCtx, forward: &[u32], tails_from: u32, edits: &[Edit]) -> u32 {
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
    if live.len() < 3 || live.len() > MAX_BLOCKS {
        return 0;
    }

    // Landing pads and jump-table targets stay where they are.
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

    let is_terminatorless = |li: u32| -> bool {
        let mb = &lc.mblocks[li as usize];
        mb.end <= mb.start || !is_terminator_inst(lc.insts[mb.end as usize - 1])
    };
    let last_inst = |li: u32| -> Option<MInst> {
        let mb = &lc.mblocks[li as usize];
        (mb.end > mb.start).then(|| lc.insts[mb.end as usize - 1])
    };
    // Whether machine block `li` belongs to loop `l` (directly or nested).
    let in_loop = |li: u32, l: u32| -> bool {
        let ir = lc.mblocks[li as usize].ir_block;
        if ir == NONE {
            return false;
        }
        let mut x = lc.loop_of.get(ir as usize).copied().unwrap_or(NONE);
        while x != NONE {
            if x == l {
                return true;
            }
            x = lc.loop_parent.get(x as usize).copied().unwrap_or(NONE);
        }
        false
    };
    // The forwarded branch targets of block `li`'s terminator.
    let targets = |li: u32, out: &mut Vec<u32>| {
        out.clear();
        match last_inst(li) {
            Some(MInst::Jump { target }) => out.push(target),
            Some(MInst::CondBr { taken, not_taken, .. }) => out.extend([taken, not_taken]),
            Some(MInst::Invoke { normal, pad, .. }) => out.extend([normal, pad]),
            Some(MInst::CmpBr3 { eq, lt, gt }) => out.extend([eq, lt, gt]),
            Some(MInst::JumpTable { start, len, .. }) => {
                out.extend_from_slice(&lc.jt_targets[start as usize..(start + len) as usize]);
            }
            _ => {}
        }
        for t in out.iter_mut() {
            *t = forward[*t as usize];
        }
        out.sort_unstable();
        out.dedup();
    };
    // Branch predecessors of every emitted block, by forwarded id (a
    // permutation changes no branch target, so this stays valid).
    let mut preds: Vec<Vec<u32>> = vec![Vec::new(); num_ids];
    let mut tbuf = Vec::new();
    for &li in &live {
        targets(li, &mut tbuf);
        for &t in &tbuf {
            if let Some(v) = preds.get_mut(t as usize) {
                v.push(li);
            }
        }
    }
    // A lone test the emitter copies in place of a jump to it (`entry_tests`
    // in emit.rs, minus its dead-instruction check).
    let copyable_test = |li: u32| -> bool {
        let mb = &lc.mblocks[li as usize];
        let i = mb.start as usize;
        if mb.end as usize != i + 2 {
            return false;
        }
        let test = matches!(lc.insts[i], MInst::Cmp { .. } | MInst::CmpImm { .. } | MInst::Test { .. } | MInst::TestImm { .. });
        let k = edits.partition_point(|e| e.gap < mb.start);
        test && matches!(lc.insts[i + 1], MInst::CondBr { .. }) && !edits.get(k).is_some_and(|e| e.gap < mb.end)
    };
    // A block that may move: hot, in place, not a landing pad / jump-table
    // target / shared tail.
    let movable = |li: u32| -> bool {
        let mb = &lc.mblocks[li as usize];
        !mb.cold && !mb.sunk && !mb.shared_tail && mb.id < tails_from && !fixed[mb.id as usize]
    };

    // Innermost loops first: a nested loop's rotation never moves an outer
    // header, and the outer one then sees the final inner order.
    let mut depth = vec![0u32; num_loops];
    for (l, d) in depth.iter_mut().enumerate() {
        let mut p = lc.loop_parent.get(l).copied().unwrap_or(NONE);
        while p != NONE && (p as usize) < num_loops {
            *d += 1;
            p = lc.loop_parent.get(p as usize).copied().unwrap_or(NONE);
        }
    }
    let mut loops: Vec<u32> = (0..num_loops as u32).collect();
    loops.sort_by_key(|&l| std::cmp::Reverse(depth[l as usize]));

    #[cfg(debug_assertions)]
    let orig_implicit: Vec<(u32, Option<u32>)> = live
        .iter()
        .enumerate()
        .filter(|&(_, &li)| is_terminatorless(li))
        .map(|(pos, &li)| (li, live.get(pos + 1).copied()))
        .collect();

    // Latches already made to fall into their header: their successor stays.
    let mut pinned = vec![false; num_ids];
    let mut rotated = 0u32;
    for l in loops {
        let hdr_ir = lc.loop_header[l as usize];
        let Some(h_pos) = live.iter().position(|&li| {
            let mb = &lc.mblocks[li as usize];
            mb.id < main_blocks && lc.order_block.get(mb.id as usize) == Some(&hdr_ir)
        }) else {
            continue;
        };
        let h_li = live[h_pos];
        let h_id = lc.mblocks[h_li as usize].id;
        if h_pos == 0 || !movable(h_li) || !in_loop(h_li, l) {
            continue;
        }
        // The header tests: a conditional branch with two distinct targets.
        let Some(MInst::CondBr { taken, not_taken, .. }) = last_inst(h_li) else { continue };
        if forward[taken as usize] == forward[not_taken as usize] {
            continue;
        }
        // The last block of loop `l` after the header that jumps back to it
        // (or to the block falling into it, `E`).
        let e_li = (h_pos >= 2).then(|| live[h_pos - 1]).filter(|&e| {
            matches!(last_inst(e), Some(MInst::Jump { target }) if forward[target as usize] == h_id)
                && movable(e)
                && in_loop(e, l)
        });
        let mut pick: Option<(usize, usize)> = None; // (latch pos, unit start)
        for pos in (h_pos + 1..live.len()).rev() {
            let li = live[pos];
            let Some(MInst::Jump { target }) = last_inst(li) else { continue };
            let t = forward[target as usize];
            let start = if t == h_id {
                h_pos
            } else if e_li.is_some_and(|e| lc.mblocks[e as usize].id == t) {
                h_pos - 1
            } else {
                continue;
            };
            let mb = &lc.mblocks[li as usize];
            if mb.cold || mb.sunk || !in_loop(li, l) {
                continue;
            }
            pick = Some((pos, start));
            break;
        }
        let Some((l_pos, u_start)) = pick else { continue };
        // Guards (`rotate_preserves_semantics`): the entry stays first, the
        // block before the unit and the latch have terminators (their new
        // successor is explicit), and a previously rotated latch keeps its
        // header after it.
        if u_start == 0 {
            continue;
        }
        let p_li = live[u_start - 1];
        if is_terminatorless(p_li) || is_terminatorless(live[l_pos]) || pinned[lc.mblocks[p_li as usize].id as usize] {
            continue;
        }
        // Profitability (not needed for correctness). The latch must be the
        // only way back into the unit: any other back edge (a `continue`, a
        // loop-exit of an unrolled inner body) would arrive at the test and
        // then take a second branch back to the body on every iteration.
        let latch = live[l_pos];
        let u_id = lc.mblocks[live[u_start] as usize].id;
        let other_back_edge = |id: u32, internal: u32| {
            preds.get(id as usize).is_some_and(|ps| ps.iter().any(|&q| q != latch && q != internal && in_loop(q, l)))
        };
        if other_back_edge(u_id, NONE) || (u_start < h_pos && other_back_edge(h_id, live[u_start])) {
            continue;
        }
        // The entry falling into the unit would pay a jump to the test and a
        // taken branch to the body each time the loop starts, unless the
        // emitter copies the test into it (a lone test that falls through to
        // the header's old successor, which the entry falls into after the
        // move).
        let reaches = |id: u32| preds.get(id as usize).is_some_and(|ps| ps.contains(&p_li));
        if reaches(u_id) || reaches(h_id) {
            let jumps_to_h = matches!(last_inst(p_li), Some(MInst::Jump { target }) if forward[target as usize] == h_id);
            let succ = lc.mblocks[live[h_pos + 1] as usize].id;
            let t = (forward[taken as usize], forward[not_taken as usize]);
            if !jumps_to_h || !copyable_test(h_li) || (t.0 != succ && t.1 != succ) {
                continue;
            }
        }
        // Move `live[u_start..=h_pos]` to right after `live[l_pos]`.
        let unit: Vec<u32> = live.drain(u_start..=h_pos).collect();
        let at = l_pos + 1 - unit.len();
        pinned[lc.mblocks[live[at - 1] as usize].id as usize] = true;
        for (k, li) in unit.into_iter().enumerate() {
            live.insert(at + k, li);
        }
        rotated += 1;
    }

    if rotated == 0 {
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
    rotated
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inst::{Cc, Sz};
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

    fn test_inst() -> MInst {
        MInst::CmpImm { sz: Sz::Q, rn: Reg::preg(RAX), imm: 0 }
    }

    /// `B0: jmp B1 | B1: cmp; jae B3 | B2: body; jmp B1 | B3: ret`, one loop
    /// `{B1, B2}` headed by `B1`.
    fn top_tested() -> LowerCtx {
        let mut lc = LowerCtx::default();
        lc.insts = vec![
            MInst::Jump { target: 1 },                           // B0: 0..1
            test_inst(),                                         // B1: 1..3
            MInst::CondBr { cc: Cc::Ae, taken: 3, not_taken: 2 },
            MInst::Mov { rd: Reg::preg(RAX), rm: Reg::preg(RAX) }, // B2: 3..5
            MInst::Jump { target: 1 },
            MInst::Ret { info: 0 },                              // B3: 5..6
        ];
        lc.mblocks = vec![mk_block(0, 0, 1, 0), mk_block(1, 1, 3, 1), mk_block(2, 3, 5, 2), mk_block(3, 5, 6, 3)];
        lc.num_mblock_ids = 4;
        lc.order_block = vec![0, 1, 2, 3];
        lc.loop_of = vec![NONE, 0, 0, NONE];
        lc.loop_parent = vec![NONE];
        lc.loop_header = vec![1];
        lc.emit_seq = vec![0, 1, 2, 3];
        lc
    }

    #[test]
    fn wave27_rotates_header_behind_jump_latch() {
        let mut lc = top_tested();
        assert_eq!(rotate(&mut lc, &[0, 1, 2, 3], NONE, &[]), 1);
        assert_eq!(lc.emit_seq, vec![0, 2, 1, 3]);
    }

    #[test]
    fn wave27_refuses_second_back_edge() {
        // B2 ends `jb B1` / falls to B4 (the latch): two ways back to B1.
        let mut lc = top_tested();
        lc.insts[4] = MInst::CondBr { cc: Cc::B, taken: 1, not_taken: 4 };
        lc.insts.push(MInst::Jump { target: 1 }); // B4: 6..7
        lc.mblocks.push(mk_block(4, 6, 7, 2));
        lc.num_mblock_ids = 5;
        lc.emit_seq = vec![0, 1, 2, 4, 3];
        assert_eq!(rotate(&mut lc, &[0, 1, 2, 3, 4], NONE, &[]), 0);
        assert_eq!(lc.emit_seq, vec![0, 1, 2, 4, 3]);
    }

    #[test]
    fn wave27_refuses_fallthrough_entry_without_copyable_test() {
        // The header is not a lone test: the entry would pay a jump and a
        // taken branch to the body.
        let mut lc = top_tested();
        lc.insts.insert(1, MInst::Mov { rd: Reg::preg(RAX), rm: Reg::preg(RAX) });
        lc.mblocks = vec![mk_block(0, 0, 1, 0), mk_block(1, 1, 4, 1), mk_block(2, 4, 6, 2), mk_block(3, 6, 7, 3)];
        assert_eq!(rotate(&mut lc, &[0, 1, 2, 3], NONE, &[]), 0);
        assert_eq!(lc.emit_seq, vec![0, 1, 2, 3]);
    }

    #[test]
    fn wave27_refuses_terminatorless_predecessor_and_entry_header() {
        // `rotate_preserves_semantics` guard: the block before the header
        // keeps its implicit successor.
        let mut lc = top_tested();
        lc.insts[0] = MInst::Mov { rd: Reg::preg(RAX), rm: Reg::preg(RAX) };
        assert_eq!(rotate(&mut lc, &[0, 1, 2, 3], NONE, &[]), 0);
        // The header is the entry block: it stays first.
        let mut lc = top_tested();
        lc.loop_of = vec![0, NONE, 0, NONE];
        lc.loop_header = vec![0];
        assert_eq!(rotate(&mut lc, &[0, 1, 2, 3], NONE, &[]), 0);
    }

    #[test]
    fn wave27_keeps_landing_pads_and_shared_tails_in_place() {
        let mut lc = top_tested();
        lc.mblocks[1].shared_tail = true;
        assert_eq!(rotate(&mut lc, &[0, 1, 2, 3], NONE, &[]), 0);
        let mut lc = top_tested();
        lc.jt_targets = vec![1];
        assert_eq!(rotate(&mut lc, &[0, 1, 2, 3], NONE, &[]), 0);
    }
}
