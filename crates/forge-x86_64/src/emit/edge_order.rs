//! Order of the edge blocks of two successive tests in a loop.
//!
//! An edge block (the work of one edge of a branch, which is no block of the
//! IR) is emitted right after its branch. When two tests choose one of three
//! ways back to the start of a loop, the second test goes first:
//!
//! ```text
//!     A:  ..                      A:  ..
//!         jae B                       jb E
//!     E:  ..                      B:  ..
//!         jmp J                       jae C
//!     B:  ..            =>        F:  ..
//!         jae C                       jmp J
//!     F:  ..                      E:  ..
//!         jmp J                       jmp J
//!     C:  ..                      C:  ..
//!         jmp J                       jmp J
//! ```
//!
//! The ways through `F` and `C` then take one branch less, the one through
//! `E` one more. Decoding the characters of a string is the case this is
//! for: `E`, `F` and `C` end characters of two, three and four bytes.
//!
//! Only edge blocks move: the order of the IR blocks, which the optimizer
//! chose, stays. With the counts of a profile, that order already follows
//! the likely edges. Loops in other loops keep theirs too: measured, it costs
//! them nothing once `align_loops` has their short path in one line.

use super::{LowerCtx, MInst, NONE};

/// Reorders `live`, the blocks in emission order (none is skipped by
/// `forward`).
pub(super) fn reorder(lc: &LowerCtx, forward: &[u32], live: &mut [usize]) {
    if lc.skip_fetch_padding || !lc.has_emit_order || lc.loop_of.is_empty() || lc.pgo_entry_count == Some(0) || !lc.pgo_block_counts.is_empty() {
        return;
    }
    // Edge blocks have the ids after those of the IR blocks.
    let main = lc.order_block.len() as u32;
    let id = |li: usize| lc.mblocks[li].id;
    let last = |li: usize| lc.insts[lc.mblocks[li].end as usize - 1];
    let loop_of = |li: usize| lc.loop_of.get(lc.mblocks[li].ir_block as usize).copied().unwrap_or(NONE);
    // Where the branch at the end of `li` goes when it does not go to `edge`.
    let other = |li: usize, edge: usize| match last(li) {
        MInst::CondBr { taken, not_taken, .. } => {
            let (t, n) = (forward[taken as usize], forward[not_taken as usize]);
            if n == id(edge) { Some(t) } else if t == id(edge) { Some(n) } else { None }
        }
        _ => None,
    };
    let jump = |li: usize| match last(li) {
        MInst::Jump { target } => Some(forward[target as usize]),
        _ => None,
    };
    // Place of each block in `live`, by id, from the first candidate on. (The
    // blocks that move are no target of a jump back.)
    let mut place: Vec<u32> = Vec::new();
    for k in 0..live.len().saturating_sub(4) {
        let [a, e, b, f, c] = live[k..k + 5] else { continue };
        if id(e) < main || id(f) < main || other(a, e) != Some(id(b)) || other(b, f) != Some(id(c)) {
            continue;
        }
        let l = loop_of(a);
        let in_loop = |li: usize| loop_of(li) == l && !lc.mblocks[li].cold && !lc.mblocks[li].sunk;
        if lc.loop_parent.get(l as usize) != Some(&NONE) || ![a, e, b, f, c].into_iter().all(in_loop) {
            continue;
        }
        if place.is_empty() {
            place.resize(lc.num_mblock_ids as usize, NONE);
            for (at, &li) in live.iter().enumerate() {
                place[id(li) as usize] = at as u32;
            }
        }
        let back = |li: usize| jump(li).filter(|&t| place[t as usize] as usize <= k && in_loop(live[place[t as usize] as usize]));
        if back(e).is_some() && back(e) == back(f) && back(c).is_some() {
            live[k + 1..k + 4].rotate_left(1);
        }
    }
}
