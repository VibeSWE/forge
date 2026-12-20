//! Calls on the rare side of a loop branch go out of line.
//!
//! In a loop, a block that makes a call on the side of a branch where two
//! values are equal (or one is zero) and then rejoins the block after it
//! goes to the end of the function:
//!
//! ```text
//!     X:  jne J                  X:  je C
//!     C:  mov rdi, rbx           J:  ...
//!         call grow_one              jne X
//!     J:  ...             =>         ...
//!         jne X                  C:  mov rdi, rbx
//!                                    call grow_one
//!                                    jmp J
//! ```
//!
//! `len == capacity` in `Vec::push` is the case this is for: the path with
//! room left then takes one branch per turn of the loop instead of two.
//! The path through the call, which already pays for `call` and `ret`,
//! takes one more jump, and the function grows by that `jmp`. A branch on
//! a value being nonzero (`if let Some(b) = x { drop(b) }`) is left alone.
//! Same rule as the AArch64 backend's `sink_call_blocks`.

use super::{LowerCtx, MInst, NONE};
use crate::inst::Cc;

/// `FORGE_NO_CALL_SINKING=1`: blocks stay in place.
pub(super) fn enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var_os("FORGE_NO_CALL_SINKING").is_none())
}

/// Reorders `lc.emit_seq` (blocks `forward` skips keep no place in the
/// emitted code and go last). `X`, `C` and `J`, emitted one after the
/// other, are hot main blocks of one loop; `X` ends in `je C` / `jne J`
/// (either way round), `C` holds a call and ends in a jump (or an invoke
/// returning) to `J`, and is no landing pad or jump-table target. Returns
/// the number of blocks moved.
pub(super) fn sink(lc: &mut LowerCtx, forward: &[u32]) -> u32 {
    if lc.loop_of.is_empty() || lc.emit_seq.len() < 4 {
        return 0;
    }
    let main = lc.order_block.len() as u32;
    // The IR block of each machine block (auxiliary blocks belong to the
    // main block before them).
    let mut owner = vec![NONE; lc.mblocks.len()];
    let mut at = NONE;
    for (li, mb) in lc.mblocks.iter().enumerate() {
        if let Some(&b) = lc.order_block.get(mb.id as usize) {
            at = b;
        }
        owner[li] = at;
    }
    // Landing pads and jump-table targets.
    let mut fixed = vec![false; lc.num_mblock_ids as usize];
    for mi in &lc.insts {
        if let MInst::Invoke { pad, .. } = *mi {
            fixed[forward[pad as usize] as usize] = true;
        }
    }
    for &t in &lc.jt_targets {
        fixed[forward[t as usize] as usize] = true;
    }
    let emitted = |li: u32| li == 0 || forward[lc.mblocks[li as usize].id as usize] == lc.mblocks[li as usize].id;
    let (live, skipped): (Vec<u32>, Vec<u32>) = lc.emit_seq.iter().partition(|&&li| emitted(li));
    let id = |li: u32| lc.mblocks[li as usize].id;
    let hot_main = |li: u32| {
        let mb = &lc.mblocks[li as usize];
        mb.id < main && !mb.cold
    };
    let last = |li: u32| {
        let mb = &lc.mblocks[li as usize];
        (mb.end > mb.start).then(|| lc.insts[mb.end as usize - 1])
    };
    let loop_of = |li: u32| lc.loop_of.get(owner[li as usize] as usize).copied().unwrap_or(NONE);
    let calls = |li: u32| {
        let mb = &lc.mblocks[li as usize];
        lc.insts[mb.start as usize..mb.end as usize]
            .iter()
            .any(|mi| matches!(mi, MInst::Call { .. } | MInst::CallInd { .. } | MInst::CallIndMem { .. }))
    };
    let sinks = |x: u32, c: u32, j: u32| {
        hot_main(x)
            && hot_main(c)
            && hot_main(j)
            && !fixed[id(c) as usize]
            && loop_of(x) != NONE
            && loop_of(c) == loop_of(x)
            && loop_of(j) == loop_of(x)
            && match last(x) {
                Some(MInst::CondBr { cc, taken, not_taken }) => {
                    let (t, n) = (forward[taken as usize], forward[not_taken as usize]);
                    (t == id(c) && n == id(j) && cc == Cc::E) || (t == id(j) && n == id(c) && cc == Cc::Ne)
                }
                _ => false,
            }
            && match last(c) {
                Some(MInst::Jump { target }) | Some(MInst::Invoke { normal: target, noreturn: false, .. }) => {
                    forward[target as usize] == id(j)
                }
                _ => false,
            }
            && calls(c)
    };
    let mut seq = Vec::with_capacity(lc.emit_seq.len());
    let mut sunk = Vec::new();
    let mut k = 0;
    while k < live.len() {
        seq.push(live[k]);
        // (`J` is then the next `X`.)
        if k + 2 < live.len() && sinks(live[k], live[k + 1], live[k + 2]) {
            sunk.push(live[k + 1]);
            k += 2;
        } else {
            k += 1;
        }
    }
    if sunk.is_empty() {
        return 0;
    }
    for &li in &sunk {
        lc.mblocks[li as usize].sunk = true;
    }
    seq.extend_from_slice(&sunk);
    seq.extend_from_slice(&skipped);
    debug_assert_eq!(seq.len(), lc.emit_seq.len());
    lc.emit_seq = seq;
    sunk.len() as u32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inst::{AluOp, CallInfo, Sz};
    use crate::lower::MBlock;
    use crate::regs::*;
    use forge_codegen::{Reg, RelocTarget};

    fn r(p: forge_codegen::PReg) -> Reg {
        Reg::preg(p)
    }

    /// Main blocks: E (entry), X (the test), C (the call), J (the join
    /// and latch), R (the return); X, C and J form a loop.
    fn build(cc: Cc, taken: u32, not_taken: u32, c: &[MInst]) -> LowerCtx {
        let mov = MInst::Alu { op: AluOp::Add, sz: Sz::Q, flags: false, rd: r(RAX), rn: r(RAX), rm: r(RDX) };
        let cmp = MInst::Cmp { sz: Sz::Q, rn: r(RDI), rm: r(RSI) };
        let blocks: [&[MInst]; 5] = [
            &[MInst::Jump { target: 1 }],
            &[cmp, MInst::CondBr { cc, taken, not_taken }],
            c,
            &[mov, cmp, MInst::CondBr { cc: Cc::E, taken: 4, not_taken: 1 }],
            &[MInst::Ret { info: 0 }],
        ];
        let mut lc = LowerCtx::default();
        for (id, insts) in blocks.iter().enumerate() {
            let start = lc.insts.len() as u32;
            lc.insts.extend_from_slice(insts);
            lc.mblocks.push(MBlock { id: id as u32, start, end: lc.insts.len() as u32, ..Default::default() });
        }
        lc.num_mblock_ids = 5;
        lc.emit_seq = (0..5).collect();
        lc.order_block = (0..5).collect();
        lc.loop_parent = vec![NONE];
        lc.loop_of = vec![NONE, 0, 0, 0, NONE];
        lc.call_infos.push(CallInfo::default());
        lc
    }

    fn place(mut lc: LowerCtx) -> Vec<u32> {
        let forward: Vec<u32> = (0..lc.num_mblock_ids).collect();
        sink(&mut lc, &forward);
        lc.emit_seq
    }

    fn call() -> MInst {
        MInst::Call { target: RelocTarget::LibCall(forge_codegen::LibCall::Memcpy), info: 0 }
    }

    #[test]
    fn calls_on_the_equal_side_of_a_loop_branch_go_out_of_line() {
        let mov = MInst::Alu { op: AluOp::Add, sz: Sz::Q, flags: false, rd: r(RDI), rn: r(RDI), rm: r(RBX) };
        let c = [mov, call(), MInst::Jump { target: 3 }];
        let sunk = [0, 1, 3, 4, 2];
        let kept = [0, 1, 2, 3, 4];
        // `je C` or `jne J`.
        assert_eq!(place(build(Cc::E, 2, 3, &c)), sunk);
        assert_eq!(place(build(Cc::Ne, 3, 2, &c)), sunk);
        // The call on the side that is not equal, another condition, or
        // no call.
        assert_eq!(place(build(Cc::Ne, 2, 3, &c)), kept);
        assert_eq!(place(build(Cc::E, 3, 2, &c)), kept);
        assert_eq!(place(build(Cc::B, 2, 3, &c)), kept);
        assert_eq!(place(build(Cc::E, 2, 3, &[mov, mov, MInst::Jump { target: 3 }])), kept);
        // Not in a loop, cold, or a landing pad.
        let mut lc = build(Cc::E, 2, 3, &c);
        lc.loop_of = vec![NONE; 5];
        assert_eq!(place(lc), kept);
        let mut lc = build(Cc::E, 2, 3, &c);
        lc.mblocks[2].cold = true;
        assert_eq!(place(lc), kept);
        let mut lc = build(Cc::E, 2, 3, &c);
        lc.insts.push(MInst::Invoke { normal: 4, pad: 2, noreturn: false, catch: false });
        lc.mblocks[4].end += 1;
        assert_eq!(place(lc), kept);
    }

    #[test]
    fn skipped_blocks_do_not_separate_the_three() {
        let c = [call(), MInst::Jump { target: 3 }];
        let mut lc = build(Cc::E, 2, 3, &c);
        // A lone jump to J between C and J, skipped by the forwarding.
        let start = lc.insts.len() as u32;
        lc.insts.push(MInst::Jump { target: 3 });
        lc.mblocks.push(MBlock { id: 5, start, end: start + 1, ..Default::default() });
        lc.num_mblock_ids = 6;
        lc.emit_seq = vec![0, 1, 2, 5, 3, 4];
        let forward = vec![0, 1, 2, 3, 4, 3];
        sink(&mut lc, &forward);
        assert_eq!(lc.emit_seq, [0, 1, 3, 4, 2, 5]);
    }
}
