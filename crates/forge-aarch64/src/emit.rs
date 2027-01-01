//! Register allocation driver, frame layout and machine-code emission.
//!
//! Frame layout (Apple arm64, frame-pointer based; addresses grow upward):
//!
//! ```text
//!   incoming stack args        <- fp + 16 + off
//!   saved lr                   <- fp + 8
//!   saved fp                   <- fp
//!   callee-saved pairs         <- fp - 16, fp - 32, ... (x19/x20 first, then
//!                                 x21/x22, ..., d8/d9, ...; the order compact
//!                                 unwind's FRAME mode expects)
//!   IR stack slots
//!   spill slots                (8-byte units from a 16-byte aligned base;
//!                                 v128 values take 16-byte aligned pairs)
//!   outgoing stack args        <- sp
//! ```
//!
//! Leaf functions that need no stack and no callee-saved registers get no
//! frame at all.

use forge_codegen::{Literal, append_literals, intern_literal};
use forge_codegen::regalloc::{
    INST_IS_MOVE as INST_IS_MOVE_FLAG, INST_REUSE_HINT as INST_REUSE_HINT_FLAG, INST_UNWINDS as INST_UNWINDS_FLAG, NO_CLOBBER as NO_CLOBBER_ID,
};
use forge_codegen::{
    CodegenError, CompiledFunction, Edit, Loc, Operand, OperandKind, PReg, RaFunc, RaOutput, Reg, RegAllocator, RegClass, RegEnv, Reloc,
    RelocKind, RelocTarget, UnwindInfo,
};
use forge_ir::Function;

use crate::encode::*;
use crate::inst::*;
use crate::lower::LowerCtx;
use crate::regs::*;

mod edge_csel;
mod edge_hoist;
mod sched;
mod shrink_wrap;
mod value_tables;

const NONE: u32 = u32::MAX;
const NO_COPY: u8 = u8::MAX;

/// `FORGE_DUMP_MIR=1` prints the machine code before register allocation.
fn dump_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FORGE_DUMP_MIR").is_some())
}

#[derive(Copy, Clone, Debug)]
enum FixKind {
    B26,
    B19,
    B14,
    /// Jump-table entry: `target - base` as a 32-bit word.
    Jt32 { base: u32 },
    /// Jump-table entry of one byte: `(target - base) / 4`, unsigned.
    /// `table` names the table (its `start`), to widen it if this fails.
    Jt8 { base: u32, table: u32 },
    /// Jump-table entry of two bytes: `(target - base) / 4`, signed.
    Jt16 { base: u32, table: u32 },
    /// `b` to the code offset in `label` (see `merge_jump_tails`).
    B26At,
    /// Conditional branches to the code offset in `label`.
    B19At,
    B14At,
    /// The instruction is gone.
    Gone,
}

#[derive(Copy, Clone, Debug)]
struct Fixup {
    at: u32,
    label: u32,
    kind: FixKind,
    /// The machine instruction being emitted ([`Emitter::at`]) when the
    /// branch was, or NONE: a bit test out of reach is emitted long on the
    /// next try (see `far_tests` in [`finish`]).
    src: u32,
    /// IR block index of the block that emitted this branch (or NONE for
    /// cold blocks, jump tables, and synthetic fixups), used by
    /// [`align_loops`] to identify genuine loop backedges.
    src_block: u32,
}

impl FixKind {
    fn table_entry(self) -> Option<(u32, u32)> {
        match self {
            Self::Jt8 { base, .. } => Some((base, 1)),
            Self::Jt16 { base, .. } => Some((base, 2)),
            Self::Jt32 { base } => Some((base, 4)),
            _ => None,
        }
    }
}

impl Fixup {
    fn target(self, ec: &EmitCtx) -> Option<u32> {
        match self.kind {
            FixKind::Gone => None,
            FixKind::B26At | FixKind::B19At | FixKind::B14At => Some(self.label),
            _ => Some(ec.label_off[ec.forward[self.label as usize] as usize]),
        }
    }
}

fn word_at(code: &[u8], offset: u32) -> Option<u32> {
    Some(u32::from_le_bytes(*code.get(offset as usize..)?.first_chunk()?))
}

/// The indexed load in the four instructions immediately before a jump
/// table. Return its selector register and X/UXTW addressing option.
fn jump_table_index(code: &[u8], base: u32, width: u32) -> Option<(u32, u32)> {
    let adr = base.checked_sub(16)?;
    let load = word_at(code, adr + 4)?;
    let index = load >> 16 & 31;
    let extend = load >> 13 & 7;
    let (op, add) = match width {
        1 => (LoadOp::U8, enc_alu_rrr_shift(AluOp::Add, Size::X, 16, 16, 17, ShiftOp::Lsl, 2)),
        2 => (LoadOp::S16X, enc_alu_rrr_shift(AluOp::Add, Size::X, 16, 16, 17, ShiftOp::Lsl, 2)),
        _ => (LoadOp::S32, enc_alu_rrr(AluOp::Add, Size::X, 16, 16, 17)),
    };
    (matches!(extend, 2 | 3)
        && word_at(code, adr) == Some(enc_adr(16, 16))
        && load == enc_ldst_reg(ldst_base_load(op), 17, 16, index, extend, width > 1)
        && word_at(code, adr + 8) == Some(add)
        && word_at(code, adr + 12) == Some(enc_br(16)))
        .then_some((index, extend))
}

/// Per-thread emission scratch.
#[derive(Default)]
pub struct EmitCtx {
    pub ra: RaFunc,
    pub ra_out: RaOutput,
    pub regalloc: RegAllocator,
    id_to_index: Vec<u32>,
    forward: Vec<u32>,
    label_off: Vec<u32>,
    /// Per machine block id: natural loop id whose header this non-cold block
    /// is, or NONE. Populated during `emit_body` for `align_loops`.
    loop_header_of: Vec<u32>,
    fixups: Vec<Fixup>,
    relocs: Vec<Reloc>,
    code: Vec<u8>,
    slot_off: Vec<u64>,
    dce_uses: Vec<u32>,
    /// Scratch of the pre-allocation scheduler.
    sched: sched::Scratch,
    /// Selects before conditional branches (see `edge_csel`), by gap.
    selects: Vec<edge_csel::Select>,
    /// vreg -> index of its constant-materializing definition (or NONE).
    remat_def: Vec<u32>,
    /// vreg -> it is an integer constant read only as a block argument of
    /// the block that defines it (see `const_arg_forward`).
    arg_only: Vec<bool>,
    scratch_u32: Vec<u32>,
    scratch_bool: Vec<bool>,
    live_blocks: Vec<usize>,
    /// Literal pool appended after the code.
    pool: Vec<Literal>,
    /// (offset of the literal load, pool index)
    pool_fix: Vec<(u32, u32)>,
    value_pool: value_tables::Pool,
    /// (offset of the call, landing pad label, action) per unwind edge.
    call_sites: Vec<(u32, u32, u32)>,
    /// (offset of the call, packed source location): line-table rows.
    lines: Vec<(u32, u64)>,
    debug_stores: Option<Box<forge_codegen::lines::DebugStores>>,
    /// Windows ARM64 epilogue offsets. The extent includes the final branch.
    win_epilogues: Vec<u32>,
    win_epilogue_words: usize,
    /// (code offset, block flags: BLK_COLD / BLK_LOOP) of each emitted block,
    /// by offset (see `LowerCtx::cold_ids`).
    block_cold: Vec<(u32, u8)>,
    /// Reusable per-block incoming `IntConstants` table for DAG propagation.
    in_const: Vec<IntConstants>,
    /// Code offsets right after a call that does not return, in order.
    dead_ends: Vec<u32>,
    /// Some `MInst::Raw` emitted a branch to a register ([`is_branch_reg`]:
    /// `blr`, `blraa`, `br`...): unlike the calls Forge emits (ABI calls, TLS
    /// calls), it may enter local code ([`calls_local_code`]).
    raw_branch_reg: bool,
    /// True if the function contains any `MInst::CompilerBarrier` (volatile or
    /// relaxed atomic access): disables post-emission `pair_adjacent_ldst`.
    has_barrier: bool,
    /// `merge_jump_tails`: per code word, 1 = removed, 2 = kept as the
    /// copy others jump into, 3 = not comparable (fixup, relocation).
    word_state: Vec<u8>,
    /// `merge_jump_tails`: (start, end of the removed words, end of the
    /// tail, end of its copy), by position.
    merges: Vec<(u32, u32, u32, u32)>,
    /// Reusable per-function buffers for `emit_body`.
    emit_bound: Vec<u32>,
    emit_npreds: Vec<u32>,
    emit_index_of: Vec<u32>,
    emit_pads: Vec<bool>,
    emit_tg: Vec<u32>,
    emit_prev_targets: Vec<u32>,
    /// Reusable per-function buffers for `layout_frame`.
    frame_vector_slots: forge_ir::BitSet,
    frame_slot_size: Vec<u32>,
    frame_slot_align: Vec<u32>,
    frame_group_off: Vec<u64>,
}

struct Frame {
    /// Pairs are stored lower register first (see `LowerCtx::ms_frame`).
    ms: bool,
    /// Stack-probe interval in bytes: 16 KiB on Darwin (Apple Silicon guard
    /// page), 4 KiB on Linux and Windows.
    probe_page: u32,
    varargs_home: u32,
    /// `swifttailcc`: the function leaves by popping `stack_in` bytes of stack
    /// arguments, and the functions of `tail_args` (`LowerCtx::tail_args`)
    /// find theirs where those were. `tail_home` bytes between the frame
    /// record and the caller's stack make room for the longest.
    stack_in: u32,
    tail_home: u32,
    tail_args: smallvec::SmallVec<[(u32, u32); 2]>,
    /// The frame has an asynchronous context, in `x22` at entry. Then it is an
    /// extended frame: bit 60 of the saved x29 says that the 8 bytes below the
    /// record are that context (Swift's backtraces follow it to the callers).
    /// Here it is the first of `pairs`, with the zero register.
    context: Option<ContextFlag>,
    needs_frame: bool,
    /// Callee-saved pairs in canonical order (first at fp-16).
    pairs: smallvec::SmallVec<[(PReg, PReg); 12]>,
    cs_size: u32,
    /// Bytes below the callee-saved area.
    locals: u64,
    realign: u32,
    spill_base: u32,
}

impl Frame {
    /// Bytes between the frame record and the caller's stack.
    fn home(&self) -> u32 {
        self.varargs_home + self.tail_home
    }
}

/// How the prologue of an extended frame sets bit 60 of x29.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum ContextFlag {
    Always,
    /// The unwinders of older systems do not know the bit. The address of
    /// [`forge_ir::SWIFT_ASYNC_FRAME_FLAG`] is the bit where they do, and zero
    /// where they do not.
    Symbol(forge_ir::DataId),
}

/// Bit 60 of x29.
const CONTEXT_FLAG: u64 = 1 << 60;

/// Block flags stored in [`EmitCtx::block_cold`].
const BLK_COLD: u8 = 1;
const BLK_LOOP: u8 = 2;

/// Full X-register values. Scratch, frame, link and stack registers may
/// change during instruction expansion and never enter this table.
#[derive(Copy, Clone, Default)]
struct IntConstants {
    known: u32,
    values: [u64; 29],
}

impl IntConstants {
    fn get(&self, r: PReg) -> Option<u64> {
        if r == XZR { return Some(0); }
        (r.0 < 29 && self.known & (1 << r.0) != 0).then(|| self.values[r.index()])
    }

    fn set(&mut self, r: PReg, value: Option<u64>) {
        if r.0 >= 29 || r == X16 || r == X17 { return; }
        if let Some(value) = value {
            self.values[r.index()] = value;
            self.known |= 1 << r.0;
        } else {
            self.known &= !(1 << r.0);
        }
    }

    fn intersect(&mut self, other: &Self) {
        let mut common = self.known & other.known;
        let mut keep = 0u32;
        while common != 0 {
            let i = common.trailing_zeros() as usize;
            if self.values[i] == other.values[i] {
                keep |= 1 << i;
            }
            common &= common - 1;
        }
        self.known = keep;
    }

    fn register_holding(&self, value: u64) -> Option<PReg> {
        let mut known = self.known;
        while known != 0 {
            let i = known.trailing_zeros() as usize;
            if self.values[i] == value { return Some(PReg(i as u8)); }
            known &= known - 1;
        }
        None
    }
}

struct Emitter<'a> {
    insts: &'a [MInst],
    infos: &'a [CallInfo],
    call_locs: &'a [u64],
    /// Source location of each instruction (empty without debug info),
    /// and the location of the line-table row in effect.
    inst_locs: &'a [u64],
    cur_row: u64,
    lines: &'a mut Vec<(u32, u64)>,
    debug_stores: Option<&'a mut forge_codegen::lines::DebugStores>,
    win_epilogues: &'a mut Vec<u32>,
    remat_def: &'a [u32],
    arg_only: &'a [bool],
    /// Within a single-predecessor path, `copies[r]` is the register whose value
    /// `r` currently duplicates (NO_COPY if unknown). `copies_active` /
    /// `copy_sources` are bitmasks of destinations and sources in `copies`.
    copies: [u8; 64],
    copies_active: u64,
    copy_sources: u64,
    constants: IntConstants,
    pub removed_moves: u32,
    code: &'a mut Vec<u8>,
    fixups: &'a mut Vec<Fixup>,
    relocs: &'a mut Vec<Reloc>,
    frame: &'a Frame,
    slot_off: &'a [u64],
    /// Selects emitted before conditional branches, by gap.
    selects: &'a [edge_csel::Select],
    /// Every conditional branch hops over a `b` to its target.
    long_branches: bool,
    /// The bit tests that do, by [`Emitter::at`] (sorted): those out of
    /// reach on an earlier try (32 KB, where the others reach 1 MB).
    far_tests: &'a [u32],
    /// Jump tables (by `start`) whose entries are wider than a byte: 1 =
    /// two bytes, 2 = four.
    jt_wide: &'a [(u32, u8)],
    num_insts: u32,
    pool: &'a mut Vec<Literal>,
    pool_fix: &'a mut Vec<(u32, u32)>,
    /// Build 128-bit constants from GPRs instead of the literal pool (the
    /// pool would be out of `ldr` literal range).
    no_pool: bool,
    /// Offset of labels already placed (backward branch targets), or NONE.
    bound: Vec<u32>,
    /// `FORGE_NO_BUMPED_ACCESS=1`: keep `add rn, rn, #k; ldur rt, [rn, #-k]`.
    no_bumped: bool,
    /// `FORGE_NO_CONST_FORWARD=1`: keep `mov x9, #c; mov x21, x9; b`.
    no_const_forward: bool,
    /// The last compare emitted in this block, while its flags hold.
    last_cmp: Option<MInst>,
    /// [`LowerCtx::swift_tail`].
    swift_tail: bool,
    /// Offset of the call instruction emitted last.
    last_call: u32,
    /// For the names of called functions (absent in some tests).
    decls: Option<&'a forge_ir::ModuleDecls>,
    /// Offset of the first epilogue emitted, or NONE.
    epilogue_at: u32,
    /// Offset of the first epilogue emitted in a hot block, or NONE.
    hot_epilogue_at: u32,
    /// The block being emitted is cold.
    cold: bool,
    /// Returns in hot blocks that restore the frame themselves (see
    /// [`Emitter::shared_epilogue`]).
    hot_returns: u32,
    /// Offset of the first block that only traps, or NONE.
    trap_at: u32,
    /// End of a non-returning call or jump table, or NONE.
    dead_end: u32,
    call_sites: &'a mut Vec<(u32, u32, u32)>,
    block_cold: &'a mut Vec<(u32, u8)>,
    dead_ends: &'a mut Vec<u32>,
    raw_branch_reg: &'a mut bool,
    /// `Some((base, b))`: x16 holds `base + b` (see [`Emitter::far_disp`]).
    far_base: Option<(u32, i64)>,
    /// x17 holds this register plus this signed displacement: a multiple
    /// of 4096 (see [`Emitter::address_page`]), or any value for a vector
    /// access to a far slot (see [`Emitter::vec_far`]).
    page_base: Option<(u32, i64)>,
    /// Per-function use counts of multi-instruction integer constants
    /// (`(bits, is_w, count)`) for literal-pool pricing.
    const_uses: smallvec::SmallVec<[(u64, bool, u16); 16]>,
    /// The instruction being emitted and the end of its block.
    at: u32,
    blk_end: u32,
    /// IR block index of the block currently being emitted (NONE for cold
    /// blocks), attached to emitted branch fixups for [`align_loops`].
    cur_src_block: u32,
    /// True while emitting shrink-wrapped pre-prologue blocks: `MInst::Ret`
    /// emits a bare `ret` without restoring a frame or setting `epilogue_at`.
    in_pre_prologue: bool,
}

/// `d` is the offset of an `ldp`/`stp` of `size`-byte registers.
#[inline]
fn pair_fits(d: i64, size: i64) -> bool {
    d % size == 0 && (-64 * size..64 * size).contains(&d)
}

/// `[base + d]` encodes as one `ldr`/`str` of `size` bytes (scaled
/// unsigned or unscaled signed displacement).
#[inline]
fn fits_ldst(d: i64, size: i64) -> bool {
    (d >= 0 && d % size == 0 && d / size < 4096) || (-256..256).contains(&d)
}

/// The base to address a pair at `sp + off` from, and the instructions
/// that set it: one `add`, of `off` or of the multiple of 4096 next to it.
fn far_base_of(off: i64, size: i64) -> (i64, u32) {
    if imm12(off as u64).is_some() {
        return (off, 1);
    }
    let m = (off + 2048) & !4095;
    if imm12(m as u64).is_some() && pair_fits(off - m, size) { (m, 1) } else { (off, 2) }
}

/// The instruction `w` leaves x16 and sp as they are, and what follows it
/// runs after it only: a load or store with a plain offset (not into
/// x16), or integer data processing into another register. Conservative:
/// false for everything else.
fn keeps_address_regs(w: u32, scratch: u32, base: u32) -> bool {
    // Direct branches preserve both registers. A successor may use this
    // fact only when this is its sole predecessor.
    if w & 0xfc00_0000 == 0x1400_0000 || w & 0xff00_0010 == 0x5400_0000
        || w & 0x7e00_0000 == 0x3400_0000 || w & 0x7e00_0000 == 0x3600_0000 {
        return true;
    }
    let (rt, rt2) = (w & 31, w >> 10 & 31);
    let gpr = w & (1 << 26) == 0;
    // A memory instruction's register 31 denotes ZR, never SP.
    let keeps = |r| r != scratch && (base == 31 || r != base);
    // ldp/stp, signed offset.
    if w & 0x3b80_0000 == 0x2900_0000 {
        return !gpr || (keeps(rt) && keeps(rt2));
    }
    // Unsigned scaled offset, unscaled offset, register offset.
    if w & 0x3b00_0000 == 0x3900_0000 || w & 0x3b20_0c00 == 0x3800_0000 || w & 0x3b20_0c00 == 0x3820_0800 {
        return !gpr || keeps(rt);
    }
    // Data processing, immediate or register: writes its rd only (31 may
    // be sp).
    if w & 0x1c00_0000 == 0x1000_0000 || w & 0x0e00_0000 == 0x0a00_0000 {
        return rt != scratch && rt != base;
    }
    false
}

/// Returns restore the frame where they stand: a branch to one shared copy
/// of the epilogue is a taken branch on the return path. Every return after
/// the first branches to the epilogue when it has at least this many
/// instructions, `ret` included.
/// Stack-probe interval on Linux and Windows (4 KiB guard pages).
const STACK_PROBE_PAGE: u32 = 4096;
/// Stack-probe interval on Darwin (16 KiB hardware guard pages on Apple Silicon).
const STACK_PROBE_PAGE_DARWIN: u32 = 16384;
/// Bytes a prologue may leave between sp and the last touched address.
const STACK_PROBE_MAX_UNPROBED: u32 = 1024;
/// `str xzr, [sp]`: touches the page at sp (a guard page faults).
const STR_XZR_SP: u32 = 0xf900_03ff;
/// `ldr xzr, [sp]`: non-destructive page probe (safe even if sp == saved x29).
const LDR_XZR_SP: u32 = 0xf940_03ff;
/// `cmp x16, x17` (`subs xzr, x16, x17`).
const CMP_X16_X17: u32 = 0xeb11_021f;
/// `csel x16, x16, x17, hi`.
const CSEL_X16_X16_X17_HI: u32 = 0x9a91_8210;

const SHARED_EPILOGUE_MIN: u32 = 5;
/// A return in a cold block branches to the epilogue emitted first when it
/// has at least this many instructions (`ldp x29, x30` and `ret`: the `b`
/// saves a word, and the path is not run).
const COLD_SHARED_EPILOGUE_MIN: u32 = 2;
/// A return in a hot block branches to the first hot epilogue when it has
/// at least this many instructions (a callee-saved pair or `sub sp` too)
/// and the function has `shared_epilogue_returns()` hot returns. The first
/// hot return keeps its copy, so a function with fewer returns (a test and
/// two exits) takes no extra branch.
const HOT_SHARED_EPILOGUE_MIN: u32 = 3;

/// Hot returns a function needs, at least, for those after the first to
/// share its epilogue (`FORGE_SHARED_EPILOGUE_RETURNS=<n>`, tuning). 0
/// turns off the cold and the hot rules: only epilogues of
/// `SHARED_EPILOGUE_MIN` instructions are shared.
fn shared_epilogue_returns() -> u32 {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("FORGE_SHARED_EPILOGUE_RETURNS").ok().and_then(|v| v.parse().ok()).unwrap_or(3))
}

type R<T> = Result<T, CodegenError>;

fn err<T>(s: impl Into<String>) -> R<T> {
    Err(CodegenError::Invalid(s.into()))
}

fn align_up(v: u32, a: u32) -> u32 {
    v.next_multiple_of(a)
}

/// Runs register allocation on the lowered function and emits machine code.
pub fn finish(lc: &mut LowerCtx, ec: &mut EmitCtx, env: &RegEnv, f: &Function, decls: &forge_ir::ModuleDecls) -> R<CompiledFunction> {
    let fast = lc.fast;
    if dump_enabled() {
        eprintln!("== machine code of {} (before register allocation)", f.name);
        for mb in &lc.mblocks {
            eprintln!(
                "mblock {} params {:?} args {:?}",
                mb.id,
                &lc.params_pool[mb.params.0 as usize..mb.params.1 as usize],
                &lc.args_pool[mb.args.0 as usize..mb.args.1 as usize]
            );
            for i in mb.start..mb.end {
                eprintln!("  {i}: {:?}", lc.insts[i as usize]);
            }
        }
    }
    if !fast {
        machine_dce(lc, &mut ec.dce_uses, &mut ec.scratch_bool);
        if fold_lsr_pow2_cmp(lc, &mut ec.dce_uses) {
            machine_dce(lc, &mut ec.dce_uses, &mut ec.scratch_bool);
        }
        reuse_branch_compare(lc, &mut ec.dce_uses);
        if sched::enabled() && !lc.loop_of.is_empty() {
            // Blocks of a loop that are not cold (the lowering's own blocks,
            // such as edge moves, are left alone).
            ec.scratch_bool.clear();
            let mut any_sched = false;
            for mb in &lc.mblocks {
                let yes = !lc.cold_ids.get(mb.id as usize).copied().unwrap_or(false)
                    && lc.order.get(mb.id as usize).and_then(|b| lc.loop_of.get(b.index())).is_some_and(|&l| l != NONE);
                any_sched |= yes;
                ec.scratch_bool.push(yes);
            }
            if any_sched {
                let locs = if lc.inst_locs.len() == lc.insts.len() { &mut lc.inst_locs[..] } else { &mut [] };
                sched::schedule(&mut lc.insts, locs, &lc.mblocks, &ec.scratch_bool, &ec.dce_uses, &lc.vreg_class, &mut ec.sched);
            }
        }
    }
    build_ra_func(lc, ec, fast)?;
    // Go has no callee-saved registers.
    let callee_pairs: &[(PReg, PReg)] = if env.callee_saved == forge_codegen::PRegSet::EMPTY {
        &[]
    } else if lc.swift_tail {
        SWIFT_TAIL_PAIRS
    } else {
        CALLEE_PAIRS
    };
    ec.regalloc.set_callee_pairs(callee_pairs, env);
    ec.regalloc.set_branching_loop_heuristics(true);
    ec.ra.preserve_spills = f.has_returns_twice;
    ec.regalloc.set_fast(fast);
    ec.regalloc.run(&ec.ra, env, &mut ec.ra_out).map_err(CodegenError::RegAlloc)?;
    // Rewrite virtual registers.
    {
        let allocs = &ec.ra_out.allocs;
        let mut k = 0usize;
        let infos = std::mem::take(&mut lc.call_infos);
        for i in 0..lc.insts.len() {
            lc.insts[i].visit_operands(&infos, &mut |r, _| {
                if r.is_virtual() {
                    *r = Reg::preg(allocs[k]);
                }
                k += 1;
            });
        }
        lc.call_infos = infos;
        debug_assert_eq!(k, allocs.len());
    }
    if !fast {
        elide_dead_remat_defs(lc, &mut ec.remat_def, &ec.ra_out.dead_remat_defs);
        fold_result_copies(lc, &mut ec.ra_out.edits);
    }
    let frame = layout_frame(lc, ec, f, decls)?;
    compute_forwarding(lc, ec);
    // Moves of edge blocks into the branches before them; the blocks no
    // branch goes to any more are then skipped.
    let mut cached_live: Option<Vec<u64>> = None;
    ec.selects.clear();
    if !fast {
        if edge_hoist::enabled() {
            let mut dropped = Vec::new();
            if edge_hoist::hoist_with_live(lc, &ec.forward, &mut ec.ra_out.edits, &ec.remat_def, &ec.arg_only, &ec.slot_off, &mut dropped, &mut cached_live) > 0 {
                edge_hoist::drop_blocks(&mut ec.forward, &dropped);
            }
        }
        // Moves of edge blocks whose registers are live on the branch's other
        // side: selects before the branch.
        if edge_csel::enabled() {
            let mut dropped = Vec::new();
            if edge_csel::convert_with_live(lc, &ec.forward, &mut ec.ra_out.edits, &ec.remat_def, &ec.arg_only, &ec.slot_off, &mut dropped, &mut ec.selects, cached_live.as_deref()) > 0 {
                edge_hoist::drop_blocks(&mut ec.forward, &dropped);
            }
        }
    }
    let fn_cold = decls.func_by_name(&f.name).is_some_and(|id| {
        let d = decls.func(id);
        d.cold || d.noreturn
    });
    ec.live_blocks.clear();
    ec.live_blocks.extend(
        lc.emit_seq.iter().map(|&li| li as usize).filter(|&li| li == 0 || ec.forward[lc.mblocks[li].id as usize] == lc.mblocks[li].id),
    );
    let shrink = if !fast {
        place_edge_blocks(lc, &ec.forward, &ec.ra_out.edits, &ec.selects, &mut ec.live_blocks, fallthrough_repair());
        if !frame.needs_frame && !fn_cold {
            place_leaf_cleanup(f, lc, &ec.forward, &ec.ra_out.edits, &mut ec.live_blocks);
        }
        sink_spill_stores_for_pairing(lc, &frame, &mut ec.ra_out.edits);
        hoist_spill_reloads(lc, &mut ec.ra_out.edits);
        sink_zero_offset_load_for_writeback(lc, &ec.ra_out.edits);
        if lc.takes_returned_object {
            join_returned_objects(lc, decls, &mut ec.ra_out.edits);
        }
        shrink_wrap::plan(lc, &frame, &ec.forward, &ec.ra_out.edits, &ec.remat_def, &ec.selects, &ec.live_blocks)
    } else {
        None
    };
    let total_labels = shrink.as_ref().map_or(lc.num_mblock_ids as usize, |p| p.total_labels);
    if ec.forward.len() < total_labels {
        let from = ec.forward.len() as u32;
        ec.forward.extend(from..total_labels as u32);
    }
    // 0: short branches; 2: every conditional branch long.
    ec.debug_stores = forge_codegen::lines::DebugStores::new(f);
    let mut long = 0u8;
    // A function of 32 KB to 1 MB: the bit tests (by `Emitter::at`) out
    // of their reach on an earlier try. Only they hop over a `b`; the other
    // bit tests and conditional branches keep one instruction.
    let mut far_tests: Vec<u32> = Vec::new();
    let mut no_pool = f.sig.call_conv == forge_ir::CallConv::Go;
    // Jump tables that need entries wider than a byte: (start, width level).
    let mut jt_wide: Vec<(u32, u8)> = Vec::new();
    ec.has_barrier = lc.insts.iter().any(|mi| matches!(mi, MInst::CompilerBarrier | MInst::Raw { .. }));
    loop {
        ec.code.clear();
        ec.fixups.clear();
        ec.relocs.clear();
        ec.pool.clear();
        ec.pool_fix.clear();
        ec.value_pool.clear();
        ec.call_sites.clear();
        ec.block_cold.clear();
        ec.dead_ends.clear();
        ec.raw_branch_reg = false;
        ec.lines.clear();
        if let Some(stores) = &mut ec.debug_stores {
            stores.reset();
        }
        ec.win_epilogues.clear();
        ec.win_epilogue_words = 2 + frame.pairs.len() + usize::from(frame.locals > 0 || frame.realign > 0);
        ec.label_off.clear();
        ec.label_off.resize(total_labels, NONE);
        ec.loop_header_of.clear();
        ec.loop_header_of.resize(total_labels, NONE);
        let slot_off = std::mem::take(&mut ec.slot_off);
        let mut emit_bound = std::mem::take(&mut ec.emit_bound);
        emit_bound.clear();
        emit_bound.resize(total_labels, NONE);
        let mut emit_npreds = std::mem::take(&mut ec.emit_npreds);
        let mut emit_index_of = std::mem::take(&mut ec.emit_index_of);
        let mut emit_pads = std::mem::take(&mut ec.emit_pads);
        let mut emit_tg = std::mem::take(&mut ec.emit_tg);
        let mut emit_prev_targets = std::mem::take(&mut ec.emit_prev_targets);
        let mut em = Emitter {
            insts: &lc.insts,
            infos: &lc.call_infos,
            call_locs: &lc.call_locs,
            inst_locs: if lc.inst_locs.len() == lc.insts.len() { &lc.inst_locs } else { &[] },
            cur_row: 0,
            lines: &mut ec.lines,
            debug_stores: ec.debug_stores.as_deref_mut(),
            win_epilogues: &mut ec.win_epilogues,
            remat_def: &ec.remat_def,
            arg_only: &ec.arg_only,
            copies: [NO_COPY; 64],
            copies_active: 0,
            copy_sources: 0,
            constants: IntConstants::default(),
            removed_moves: 0,
            code: &mut ec.code,
            fixups: &mut ec.fixups,
            relocs: &mut ec.relocs,
            frame: &frame,
            slot_off: &slot_off,
            selects: &ec.selects,
            long_branches: long == 2,
            far_tests: &far_tests,
            jt_wide: &jt_wide,
            num_insts: 0,
            pool: &mut ec.pool,
            pool_fix: &mut ec.pool_fix,
            no_pool,
            bound: emit_bound,
            no_bumped: {
                static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                *OFF.get_or_init(|| std::env::var_os("FORGE_NO_BUMPED_ACCESS").is_some())
            },
            no_const_forward: {
                static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                *OFF.get_or_init(|| std::env::var_os("FORGE_NO_CONST_FORWARD").is_some())
            },
            last_cmp: None,
            swift_tail: lc.swift_tail,
            last_call: NONE,
            decls: Some(decls),
            epilogue_at: NONE,
            hot_epilogue_at: NONE,
            cold: false,
            hot_returns: 0,
            trap_at: NONE,
            dead_end: NONE,
            call_sites: &mut ec.call_sites,
            block_cold: &mut ec.block_cold,
            dead_ends: &mut ec.dead_ends,
            raw_branch_reg: &mut ec.raw_branch_reg,
            far_base: None,
            page_base: None,
            const_uses: smallvec::SmallVec::new(),
            at: 0,
            blk_end: 0,
            cur_src_block: NONE,
            in_pre_prologue: false,
        };
        let r = emit_body(
            &mut em,
            lc,
            &ec.ra_out,
            &ec.forward,
            &mut ec.label_off,
            &mut ec.loop_header_of,
            &mut ec.live_blocks,
            &mut emit_npreds,
            &mut emit_index_of,
            &mut emit_pads,
            &mut emit_tg,
            &mut emit_prev_targets,
            &mut ec.in_const,
            shrink.as_ref(),
        );
        let mut num_insts = em.num_insts;
        ec.emit_bound = em.bound;
        ec.emit_npreds = emit_npreds;
        ec.emit_index_of = emit_index_of;
        ec.emit_pads = emit_pads;
        ec.emit_tg = emit_tg;
        ec.emit_prev_targets = emit_prev_targets;
        ec.slot_off = slot_off;
        let min_off = r?;
        let all_long = long != 0;
        if !fast && (!ec.fixups.is_empty() || ec.dead_ends.len() >= 2) {
            num_insts -= merge_jump_tails(ec, all_long);
        } else if ec.debug_stores.is_none() && !ec.has_barrier {
            // Tail merging normally does this after register allocation.
            // Straight-line code and the fast path skip that pass. Pair
            // adjacent accesses here without crossing a source location.
            let mut state = std::mem::take(&mut ec.word_state);
            let mut merges = std::mem::take(&mut ec.merges);
            num_insts -= pair_adjacent_ldst(ec, &mut merges, &mut state, true) / 4;
            ec.word_state = state;
            ec.merges = merges;
        }
        if !fast {
            if !lc.jt_targets.is_empty() {
                num_insts -= fold_uniform_jump_tables(ec);
                num_insts -= value_tables::fold(ec, !frame.needs_frame, !no_pool);
                fold_small_jump_tables(ec, !lc.has_calls, &mut num_insts);
            }
            if !all_long && !ec.fixups.is_empty() {
                num_insts -= remove_fallthrough_jumps(ec);
            }
            if !frame.needs_frame && !ec.fixups.is_empty() {
                num_insts -= fold_leaf_returns(ec);
            }
        }
        let loop_align = if !fast && !fn_cold {
            let (la, added) = align_loops(lc, ec, min_off);
            num_insts += added;
            la
        } else {
            0
        };
        if !fast && !fn_cold {
            fuse_sub_test(ec);
        }
        // Resolve fixups.
        let mut ok = true;
        // A branch out of reach that is not a short bit test.
        let mut all_long = false;
        // The short bit tests out of reach (their `Fixup::src`).
        let mut new_far: Vec<u32> = Vec::new();
        let mut widen: Vec<u32> = Vec::new();
        for fx in ec.fixups.iter() {
            let Some(target) = fx.target(ec) else { continue };
            if target == NONE {
                return err(format!("unbound label {}", fx.label));
            }
            let at = fx.at as usize;
            match fx.kind {
                FixKind::Jt8 { base, table } => {
                    let d = target as i64 - base as i64;
                    if d & 3 == 0 && (0..1024).contains(&d) {
                        ec.code[at] = (d >> 2) as u8;
                    } else if widen.last() != Some(&table) {
                        widen.push(table);
                    }
                    continue;
                }
                FixKind::Jt16 { base, table } => {
                    let d = target as i64 - base as i64;
                    if d & 3 == 0 && (-(1 << 17)..1 << 17).contains(&d) {
                        ec.code[at..at + 2].copy_from_slice(&((d >> 2) as i16).to_le_bytes());
                    } else if widen.last() != Some(&table) {
                        widen.push(table);
                    }
                    continue;
                }
                _ => {}
            }
            let word = u32::from_le_bytes(ec.code[at..at + 4].try_into().unwrap());
            let new = match fx.kind {
                FixKind::B26 | FixKind::B26At | FixKind::B19 | FixKind::B14 | FixKind::B19At | FixKind::B14At => {
                    patch_branch(word, target as i64 - fx.at as i64)
                }
                FixKind::Jt32 { base } => Some((target as i64 - base as i64) as i32 as u32),
                FixKind::Jt8 { .. } | FixKind::Jt16 { .. } | FixKind::Gone => unreachable!(),
            };
            match new {
                Some(w) => ec.code[at..at + 4].copy_from_slice(&w.to_le_bytes()),
                None => {
                    ok = false;
                    if long == 0 && matches!(fx.kind, FixKind::B14 | FixKind::B14At) && fx.src != NONE {
                        // Look for the other bit tests out of reach.
                        new_far.push(fx.src);
                        continue;
                    }
                    all_long = true;
                    break;
                }
            }
        }
        if ok && !widen.is_empty() {
            // Some table's targets are out of reach of its entries: emit
            // again with those tables one size up.
            for t in widen {
                match jt_wide.iter_mut().find(|e| e.0 == t) {
                    Some(e) => e.1 += 1,
                    None => jt_wide.push((t, 1)),
                }
            }
            continue;
        }
        // A function with a call-free loop that spans fetch lines starts on
        // a 64-byte line (`align_loops` asks for it): where that loop and its
        // branches fall in the front end's fetch lines is then its own,
        // rather than shifted by the size of whatever code the object puts
        // before it (all of a program's code often shares one section). On
        // an M4 the same `miniz_oxide` inflate loop ran 0.98x to 1.10x LLVM's
        // time depending on that phase alone. A loop that calls, or that
        // fits in the 16 or 32 bytes it is aligned to, keeps the function at
        // the loop's alignment: 64 would only add padding.
        let mut align = 4u32.max(loop_align);
        if ok && !ec.pool.is_empty() {
            align = align.max(append_literals(&mut ec.code, &mut ec.pool, 0));
            for &(at, idx) in ec.pool_fix.iter() {
                let at = at as usize;
                let word = u32::from_le_bytes(ec.code[at..at + 4].try_into().unwrap());
                match patch_literal(word, ec.pool[idx as usize].offset as i64 - at as i64) {
                    Some(w) => ec.code[at..at + 4].copy_from_slice(&w.to_le_bytes()),
                    None => {
                        if no_pool {
                            return err("literal pool out of range");
                        }
                        no_pool = true;
                        break;
                    }
                }
            }
            if no_pool && !ec.pool.is_empty() {
                continue;
            }
        }
        if ok {
            let Some(value_align) = ec.value_pool.append(&mut ec.code) else {
                no_pool = true;
                continue;
            };
            align = align.max(value_align);
            let frame_code = compact_unwind(&frame);
            let prologue_off = shrink.as_ref().map_or(0, |p| ec.label_off[p.prologue_label as usize]);
            let unwind = if let Some(cfi) = dwarf_unwind(&frame) {
                UnwindInfo::DwarfCfi(cfi)
            } else if frame.ms && frame.needs_frame {
                ec.win_epilogues.sort_unstable();
                UnwindInfo::WindowsArm64 {
                    frame: frame_code,
                    varargs_home: frame.varargs_home != 0,
                    reset_sp: frame.locals > 0 || frame.realign > 0,
                    epilogues: ec.win_epilogues.as_slice().into(),
                }
            } else if prologue_off > 0 && frame.needs_frame {
                UnwindInfo::CompactUnwindAt { encoding: frame_code, prologue_offset: prologue_off }
            } else {
                UnwindInfo::CompactUnwind(frame_code)
            };
            let mut lsda = Vec::new();
            let mut lsda_relocs = Vec::new();
            if !ec.call_sites.is_empty() {
                let mut sites = Vec::with_capacity(ec.call_sites.len());
                for &(start, pad, action) in ec.call_sites.iter() {
                    let pad = ec.label_off[ec.forward[pad as usize] as usize];
                    if pad == NONE || start == NONE {
                        return err("landing pad without code");
                    }
                    sites.push(forge_codegen::CallSite { start, len: 4, pad, action });
                }
                // A BL to a nounwind definition cannot start a language
                // unwind. Other direct and indirect calls remain barriers.
                let mut nounwind: Vec<_> = ec.relocs.iter().filter_map(|r| match r.target {
                    RelocTarget::Func(id) if r.kind == RelocKind::Arm64Call26 && decls.func(id).nounwind => Some(r.offset),
                    _ => None,
                }).collect();
                nounwind.sort_unstable();
                forge_codegen::coalesce_call_sites(&mut sites, ec.code.len() as u32, |start, end| {
                    non_call_gap(&ec.code[start as usize..end as usize], start, &nounwind)
                });
                (lsda, lsda_relocs) = forge_codegen::build_lsda_eh(&mut sites, ec.code.len() as u32, f.eh.as_deref());
            }
            let mut lines = std::mem::take(&mut ec.lines);
            if !lines.is_empty() {
                // Code moved after emission: back in address order.
                let end = ec.code.len() as u32;
                lines.retain(|l| l.0 < end);
                // Of a block's row and a call's at the same place, the
                // call's (pushed last) stays.
                lines.sort_by_key(|l| l.0);
                lines.reverse();
                lines.dedup_by_key(|l| l.0);
                lines.reverse();
            }
            let has_debug_vars = decls
                .debug
                .as_ref()
                .zip(decls.func_by_name(&f.name))
                .is_some_and(|(d, fid)| d.has_vars_for(fid));
            let (debug_frame_base, debug_slots) = if f.sig.call_conv == forge_ir::CallConv::Go {
                let slots = ec.slot_off.iter().take(f.slots.len()).enumerate().map(|(slot, &off)| (slot as u32, off as i64)).collect();
                (forge_codegen::DebugFrameBase::StackPointer, slots)
            } else if has_debug_vars {
                let nir = f.slots.len().min(ec.slot_off.len());
                if frame.ms {
                    if !frame.needs_frame || frame.realign > 0 {
                        let slots = ec.slot_off[..nir]
                            .iter()
                            .enumerate()
                            .map(|(slot, &off)| (slot as u32, off as i64))
                            .collect();
                        (forge_codegen::DebugFrameBase::StackPointer, slots)
                    } else {
                        let fp_above_locals = frame.locals as i64 + frame.cs_size as i64;
                        let slots = ec.slot_off[..nir]
                            .iter()
                            .enumerate()
                            .map(|(slot, &off)| (slot as u32, off as i64 - fp_above_locals))
                            .collect();
                        (forge_codegen::DebugFrameBase::FramePointer, slots)
                    }
                } else if frame.realign > 0 {
                    let slots = ec.slot_off[..nir]
                        .iter()
                        .enumerate()
                        .map(|(slot, &off)| (slot as u32, off as i64))
                        .collect();
                    (forge_codegen::DebugFrameBase::StackPointer, slots)
                } else if frame.needs_frame {
                    let cfa_above_locals =
                        frame.locals as i64 + frame.cs_size as i64 + 16 + frame.home() as i64;
                    let slots = ec.slot_off[..nir]
                        .iter()
                        .enumerate()
                        .map(|(slot, &off)| (slot as u32, off as i64 - cfa_above_locals))
                        .collect();
                    (forge_codegen::DebugFrameBase::Cfa, slots)
                } else {
                    let slots = ec.slot_off[..nir]
                        .iter()
                        .enumerate()
                        .map(|(slot, &off)| (slot as u32, off as i64))
                        .collect();
                    (forge_codegen::DebugFrameBase::Cfa, slots)
                }
            } else {
                (forge_codegen::DebugFrameBase::Cfa, Vec::new())
            };
            return Ok(CompiledFunction {
                lines,
                code: std::mem::take(&mut ec.code),
                relocs: ec.relocs.clone(),
                align,
                unwind,
                num_insts,
                lsda,
                cold: false,
                debug_frame_base,
                debug_slots,
                debug_slot_ranges: ec.debug_stores.as_ref().map(|stores| stores.ranges()),
                jump_tables: Vec::new(),
                lsda_relocs,
                personality: f.personality(),
                constants: Vec::new(),
            });
        }
        if long == 2 {
            return err("branch out of range even with long branches");
        }
        // A function of 32 KB to 1 MB: only some bit tests are out of
        // reach, and only those hop over a `b` next time. (The set only
        // grows, so this ends; a test already in it cannot fail again as a
        // short one, but if it did every branch would go long.)
        let before = far_tests.len();
        if !all_long {
            far_tests.extend_from_slice(&new_far);
            far_tests.sort_unstable();
            far_tests.dedup();
        }
        if all_long || far_tests.len() == before {
            long = 2;
        }
    }
}

/// An instruction that does the same wherever it stands: no branch, no
/// PC-relative address, no trap (and no data word).
fn position_independent(w: u32) -> bool {
    !(w & 0x7c00_0000 == 0x1400_0000 // b, bl
        || w & 0xff00_0010 == 0x5400_0000 // b.cond
        || w & 0x7e00_0000 == 0x3400_0000 // cbz, cbnz
        || w & 0x7e00_0000 == 0x3600_0000 // tbz, tbnz
        || w & 0x1f00_0000 == 0x1000_0000 // adr, adrp
        || w & 0x3b00_0000 == 0x1800_0000 // ldr (literal)
        || w & 0xfe00_0000 == 0xd600_0000 // br, blr, ret
        || w & 0xff00_0000 == 0xd400_0000 // brk, svc
        || w >> 16 == 0) // udf
}

/// A64 data processing, loads/stores, and branches that do not set LR
/// cannot be the call site of a synchronous exception. Keep calls,
/// system instructions, traps and unknown encodings as range boundaries.
fn non_call_gap(code: &[u8], start: u32, nounwind: &[u32]) -> bool {
    code.as_chunks::<4>().0.iter().enumerate().all(|(i, bytes)| {
        let w = u32::from_le_bytes(*bytes);
        matches!((w >> 25) & 15, 4..=9 | 12..=15)
            || w & 0xfc00_0000 == 0x9400_0000 && nounwind.binary_search(&(start + 4 * i as u32)).is_ok()
            || w & 0xfc00_0000 == 0x1400_0000 // B
            || w & 0xff00_0010 == 0x5400_0000 // B.cond
            || w & 0x7e00_0000 == 0x3400_0000 // CBZ / CBNZ
            || w & 0x7e00_0000 == 0x3600_0000 // TBZ / TBNZ
            || w & 0xffff_fc1f == 0xd61f_0000 // BR
            || w & 0xffff_fc1f == 0xd65f_0000 // RET
            || w == NOP
    })
}

/// Nothing falls into the instruction at `at`: an unconditional branch, a
/// return or a trap stands before it, and it is not where a long
/// conditional branch (`b.cc +8; b far`, see `Emitter::cond_branch`)
/// continues: that one comes here without a label. (Branches with a label
/// still have a zero offset at this point.)
fn starts_run(code: &[u8], at: u32) -> bool {
    let word = |p: u32| u32::from_le_bytes(code[p as usize..p as usize + 4].try_into().unwrap());
    if at < 4 {
        return false;
    }
    let w = word(at - 4);
    if !(w & 0xfc00_0000 == 0x1400_0000 || w & 0xffff_fc1f == 0xd61f_0000 || w == RET || w & 0xffe0_001f == 0xd420_0000) {
        return false;
    }
    if at >= 8 && w & 0xfc00_0000 == 0x1400_0000 && is_hop(word(at - 8)) {
        return false;
    }
    true
}

/// `c` is the conditional branch of a long one, `b.cc +8; b far` (see
/// `Emitter::cond_branch`): it hops over the `b` after it, to the next
/// instruction. (Branches with a label have a zero offset until the fixups
/// are resolved; no other conditional branch the emitter writes hops 8.)
fn is_hop(c: u32) -> bool {
    ((c & 0xff00_0010 == 0x5400_0000 || c & 0x7e00_0000 == 0x3400_0000) && (c >> 5) & 0x7ffff == 2)
        || (c & 0x7e00_0000 == 0x3600_0000 && (c >> 5) & 0x3fff == 2)
}

/// `merge_jump_tails`: the words that are not comparable (state 3).
fn init_word_state(ec: &EmitCtx, state: &mut Vec<u8>) {
    state.clear();
    state.resize(ec.code.len() / 4, 0);
    // A call or a symbol address is the same wherever it stands when its
    // relocation and its landing pad are (state 4; `same_word` looks them
    // up by offset).
    let word = |at: u32| u32::from_le_bytes(ec.code[at as usize..at as usize + 4].try_into().unwrap());
    let sorted = reloc_tails()
        && ec.relocs.windows(2).all(|w| w[0].offset < w[1].offset)
        && ec.call_sites.windows(2).all(|w| w[0].0 < w[1].0)
        && ec.call_sites.last().is_none_or(|c| c.0 != NONE);
    for r in ec.relocs.iter() {
        let same_anywhere = sorted
            && match r.kind {
                RelocKind::Arm64Call26 => word(r.offset) & 0xfc00_0000 == 0x9400_0000,
                RelocKind::Arm64Page21 | RelocKind::Arm64PageOff12 => true,
                _ => false,
            };
        state[r.offset as usize / 4] = if same_anywhere { 4 } else { 3 };
    }
    for f in ec.fixups.iter() {
        state[f.at as usize / 4] = 3;
    }
    // An asynchronous stack walk can observe every instruction in
    // a Windows epilogue. Keep its restore sequence contiguous.
    for &start in &ec.win_epilogues {
        let first = start as usize / 4;
        state[first..first + ec.win_epilogue_words].fill(3);
    }
    for &(at, _) in ec.pool_fix.iter() {
        state[at as usize / 4] = 3;
    }
    for &(at, _, _) in ec.call_sites.iter() {
        if at != NONE && state[at as usize / 4] != 4 {
            state[at as usize / 4] = 3;
        }
    }
}

/// `FORGE_NO_NORETURN_BLOCKS=1`: keep every copy of a block that ends
/// with a call that does not return.
fn noreturn_blocks() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var_os("FORGE_NO_NORETURN_BLOCKS").is_none())
}

/// `FORGE_NO_RELOC_TAILS=1`: calls and symbol addresses end a shared tail.
fn reloc_tails() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var_os("FORGE_NO_RELOC_TAILS").is_none())
}

/// `merge_jump_tails`: the word at `xa` (to remove) does what the one at
/// `ya` (to keep) does: the same position-independent instruction, or the
/// same instruction with the same relocation and, for a call, the same
/// landing pad.
fn same_word(ec: &EmitCtx, state: &[u8], xa: u32, ya: u32) -> bool {
    let word = |at: u32| u32::from_le_bytes(ec.code[at as usize..at as usize + 4].try_into().unwrap());
    let w = word(xa);
    if w != word(ya) {
        return false;
    }
    match (state[xa as usize / 4], state[ya as usize / 4]) {
        (0, 0 | 2) => position_independent(w),
        (4, 4 | 5) => {
            let reloc = |at: u32| ec.relocs.binary_search_by_key(&at, |r| r.offset).ok().map(|k| ec.relocs[k]);
            let (Some(rx), Some(ry)) = (reloc(xa), reloc(ya)) else { return false };
            if rx.kind != ry.kind || rx.target != ry.target || rx.addend != ry.addend {
                return false;
            }
            let pad = |at: u32| {
                ec.call_sites.binary_search_by_key(&at, |c| c.0).ok().map(|k| {
                    let c = ec.call_sites[k];
                    (ec.label_off[ec.forward[c.1 as usize] as usize], c.2)
                })
            };
            pad(xa) == pad(ya)
        }
        _ => false,
    }
}

/// `merge_jump_tails`: the word at `ya` is the copy others jump into.
fn keep_word(state: &mut [u8], ya: u32) {
    let s = &mut state[ya as usize / 4];
    *s = if *s >= 4 { 5 } else { 2 };
}

/// Shortest tail two jumps to one target share for one of them to become
/// a jump into the other's (`FORGE_SIBLING_TAIL=<n>`, tuning; 0: never).
/// Returns `(min, overridden)`. Outside loops, the default uses 2.
fn sibling_tail_min() -> (u32, bool) {
    static V: std::sync::OnceLock<(u32, bool)> = std::sync::OnceLock::new();
    *V.get_or_init(|| match std::env::var("FORGE_SIBLING_TAIL").ok().and_then(|v| v.parse().ok()) {
        Some(n) => (n, true),
        None => (3, false),
    })
}

/// `FORGE_SIBLING_COLD=<n>` (tuning): the minimum length in cold blocks
/// (0: the general one).
fn cold_min() -> u32 {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("FORGE_SIBLING_COLD").ok().and_then(|v| v.parse().ok()).unwrap_or(1))
}

/// `FORGE_SIBLING_WHOLE=0` (tuning): a tail that is only reached by
/// branches needs the minimum length too.
fn whole_min() -> u32 {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("FORGE_SIBLING_WHOLE").ok().and_then(|v| v.parse().ok()).unwrap_or(1))
}

/// O(1) lookup for whether a code offset has a label or an incoming branch/pad,
/// replacing repeated linear scans of `label_off`, `fixups`, and `call_sites`.
struct TargetIndex {
    has_label: Vec<bool>,
    refs: Vec<u32>,
}

impl TargetIndex {
    #[inline]
    fn target_of(ec: &EmitCtx, g: Fixup) -> u32 {
        match g.kind {
            FixKind::Gone => NONE,
            FixKind::B26At | FixKind::B19At | FixKind::B14At => g.label,
            _ => ec.label_off[ec.forward[g.label as usize] as usize],
        }
    }

    fn build(ec: &EmitCtx) -> Self {
        let n = ec.code.len() / 4 + 1;
        let mut has_label = vec![false; n];
        for &off in &ec.label_off {
            if off != NONE {
                let w = off as usize / 4;
                if w < n {
                    has_label[w] = true;
                }
            }
        }
        let mut refs = vec![0u32; n];
        for &g in &ec.fixups {
            let t = Self::target_of(ec, g);
            if t != NONE {
                let w = t as usize / 4;
                if w < n {
                    refs[w] += 1;
                }
            }
        }
        for &(_, pad, _) in &ec.call_sites {
            let t = ec.label_off[ec.forward[pad as usize] as usize];
            if t != NONE {
                let w = t as usize / 4;
                if w < n {
                    refs[w] += 1;
                }
            }
        }
        Self { has_label, refs }
    }

    #[inline]
    fn has_label(&self, at: u32) -> bool {
        self.has_label.get(at as usize / 4).copied().unwrap_or(false)
    }

    #[inline]
    fn branched_to(&self, ec: &EmitCtx, skip: usize, at: u32) -> bool {
        let Some(&c) = self.refs.get(at as usize / 4) else { return false };
        let self_ref = u32::from(Self::target_of(ec, ec.fixups[skip]) == at);
        c > self_ref
    }

    #[inline]
    fn retarget(&mut self, old_t: u32, new_t: u32) {
        if old_t != NONE
            && let Some(c) = self.refs.get_mut(old_t as usize / 4)
        {
            *c -= 1;
        }
        if new_t != NONE
            && let Some(c) = self.refs.get_mut(new_t as usize / 4)
        {
            *c += 1;
        }
    }
}

/// Cross-jumping on the emitted code, for what the optimizer's tail
/// merging cannot see (instructions that are the same only once registers
/// are assigned, the allocator's moves, single instructions):
///
/// ```text
///         add x9, x9, #32            add x9, x9, #32      <- 2:
///     1:  ...                    1:  ...
///         add x9, x9, #32            b 2b
///         b 1b
/// ```
/// The instructions before a `b` that repeat the ones falling through
/// into its target are removed, and the `b` goes to that copy: the path
/// runs the same instructions, the jump among them. Labels inside the
/// removed code move to the copy; when nothing else reaches the `b`, it
/// goes too. Returns the number of instructions removed.
fn merge_jump_tails(ec: &mut EmitCtx, long: bool) -> u32 {
    const MAX_TAIL: u32 = 32;
    let word = |code: &[u8], at: u32| u32::from_le_bytes(code[at as usize..at as usize + 4].try_into().unwrap());
    let mut state = std::mem::take(&mut ec.word_state);
    let mut merges = std::mem::take(&mut ec.merges);
    let mut removed = 0u32;
    for pass in 0..2 {
    if pass > 0 {
        ec.fixups.retain(|f| !matches!(f.kind, FixKind::Gone));
    }
    merges.clear();
    let mut ready = false;
    let mut targets: Option<TargetIndex> = None;
    for i in 0..ec.fixups.len() {
        let fx = ec.fixups[i];
        let a = fx.at;
        let t = match fx.kind {
            FixKind::B26 => ec.label_off[ec.forward[fx.label as usize] as usize],
            FixKind::B26At => fx.label,
            _ => continue,
        };
        if word(&ec.code, a) & 0xfc00_0000 != 0x1400_0000 {
            continue;
        }
        if t == NONE || t == a || a < 4 || t < 4 || word(&ec.code, a - 4) != word(&ec.code, t - 4) {
            continue;
        }
        if !ready {
            ready = true;
            init_word_state(ec, &mut state);
        }
        let mut k = 0;
        while k < MAX_TAIL {
            let d = 4 * (k + 1);
            // The tail and its copy stay apart (and the `b` out of the copy).
            if a < d || t < d || (if t > a { t - a <= d } else { a - t < d }) {
                break;
            }
            if !same_word(ec, &state, a - d, t - d) {
                break;
            }
            k += 1;
        }
        if k == 0 {
            continue;
        }
        let ti = targets.get_or_insert_with(|| TargetIndex::build(ec));
        // The `b` is a block of its own that other code branches to (a
        // return after the first one is a `b` to the epilogue; a landing
        // pad that only jumps): those paths do not run the tail.
        let labeled = ti.has_label(a);
        if labeled && ti.branched_to(ec, i, a) {
            continue;
        }
        let start = a - 4 * k;
        for j in 1..=k {
            state[(a - 4 * j) as usize / 4] = 1;
            keep_word(&mut state, t - 4 * j);
        }
        // Nothing falls into the tail and no block starts at the `b`:
        // only the labels of the tail led to it.
        let closed = starts_run(&ec.code, start);
        if closed && !labeled {
            state[a as usize / 4] = 1;
            ti.retarget(t, NONE);
            ec.fixups[i].kind = FixKind::Gone;
            merges.push((start, a + 4, a, t));
        } else {
            let new_t = t - 4 * k;
            ti.retarget(t, new_t);
            ec.fixups[i].kind = FixKind::B26At;
            ec.fixups[i].label = new_t;
            merges.push((start, a, a, t));
        }
    }
    // Two jumps to one target after the same instructions (neither tail
    // falls into the target): the later one jumps into the earlier one's.
    //         ldr x0, [x19]              2:  ldr x0, [x19]
    //         mov x1, x20                    mov x1, x20
    //         add x2, sp, #16                add x2, sp, #16
    //         b 1f                           b 1f
    //         ...                            ...
    //         ldr x0, [x19]                  b 2b
    //         mov x1, x20
    //         add x2, sp, #16
    //         b 1f
    let (min, min_override) = sibling_tail_min();
    if min != 0 && ec.fixups.len() >= 2 {
        // (target, word before the jump, jump, fixup)
        let mut cand: Vec<(u32, u32, u32, u32)> = Vec::new();
        for (i, fx) in ec.fixups.iter().enumerate() {
            let a = fx.at;
            let t = match fx.kind {
                FixKind::B26 => ec.label_off[ec.forward[fx.label as usize] as usize],
                FixKind::B26At => fx.label,
                _ => continue,
            };
            if a < 4 || word(&ec.code, a) & 0xfc00_0000 != 0x1400_0000 {
                continue;
            }
            if ready && state[a as usize / 4 - 1] == 1 {
                continue;
            }
            let w = word(&ec.code, a - 4);
            if t != NONE && t != a {
                cand.push((t, w, a, i as u32));
            }
        }
        cand.sort_unstable();
        let mut any = false;
        let mut g = 0;
        while g < cand.len() {
            let mut e = g + 1;
            while e < cand.len() && cand[e].0 == cand[g].0 && cand[e].1 == cand[g].1 {
                e += 1;
            }
            if e - g < 2 {
                g = e;
                continue;
            }
            // The jumps of the group whose tails stay (the first one, and
            // each one that shares too little with those before it).
            let mut kept: smallvec::SmallVec<[u32; 8]> = smallvec::SmallVec::new();
            kept.push(cand[g].2);
            for &(_, _, a, i) in &cand[g + 1..e] {
                if !ready {
                    ready = true;
                    init_word_state(ec, &mut state);
                }
                // The kept tail that shares most with this one.
                let (mut k, mut a0) = (0, 0);
                for &b in kept.iter() {
                    let mut n = 0;
                    while n < MAX_TAIL {
                        let d = 4 * (n + 1);
                        if a < d || b < d {
                            break;
                        }
                        if !same_word(ec, &state, a - d, b - d) {
                            break;
                        }
                        n += 1;
                    }
                    if n > k {
                        (k, a0) = (n, b);
                    }
                }
                let start = a - 4 * k;
                let ti = targets.get_or_insert_with(|| TargetIndex::build(ec));
                let labeled = ti.has_label(a);
                // Nothing falls into the tail and no block starts at the
                // `b`: the tail is only reached by branches, which go to
                // the copy instead at no cost, whatever its length.
                let closed = k != 0 && whole_min() != 0 && starts_run(&ec.code, start) && !labeled;
                // In a cold block the extra jump does not count; outside loops
                // a 2-instruction tail already saves code without hot-loop cost.
                let blk_flags = {
                    let b = ec.block_cold.partition_point(|x| x.0 <= a);
                    if b > 0 { ec.block_cold[b - 1].1 } else { 0 }
                };
                let min = if cold_min() != 0 && blk_flags & BLK_COLD != 0 {
                    cold_min()
                } else if !min_override && blk_flags & BLK_LOOP == 0 {
                    min.min(2)
                } else {
                    min
                };
                if k == 0 || (!closed && (k < min || (labeled && ti.branched_to(ec, i as usize, a)))) {
                    if kept.len() < 32 {
                        kept.push(a);
                    }
                    continue;
                }
                for j in 1..=k {
                    state[(a - 4 * j) as usize / 4] = 1;
                    keep_word(&mut state, a0 - 4 * j);
                }
                let old_t = TargetIndex::target_of(ec, ec.fixups[i as usize]);
                if closed {
                    state[a as usize / 4] = 1;
                    ti.retarget(old_t, NONE);
                    ec.fixups[i as usize].kind = FixKind::Gone;
                    merges.push((start, a + 4, a, a0));
                } else {
                    let new_t = a0 - 4 * k;
                    ti.retarget(old_t, new_t);
                    ec.fixups[i as usize].kind = FixKind::B26At;
                    ec.fixups[i as usize].label = new_t;
                    merges.push((start, a, a, a0));
                }
                any = true;
            }
            g = e;
        }
        if any {
            merges.sort_unstable();
        }
    }
    // Two blocks that end with the same call that does not return, after
    // the same instructions (the panic of one source line in several
    // inlined copies, the allocation failure of one layout): one stays,
    // the branches to the other go to it. When only a suffix of >= 2
    // instructions matches (e.g. shared argument setup + call with distinct
    // source locations), the suffix becomes a `b` to the kept copy's suffix.
    let mut added_fixups = false;
    if noreturn_blocks() && ec.dead_ends.len() >= 2 && ec.dead_ends.windows(2).all(|w| w[0] < w[1]) {
        if !ready {
            ready = true;
            init_word_state(ec, &mut state);
        }
        // Jump-table targets stay where the table reaches them.
        let mut jt: Vec<u32> = Vec::new();
        for f in ec.fixups.iter() {
            if matches!(f.kind, FixKind::Jt32 { .. } | FixKind::Jt8 { .. } | FixKind::Jt16 { .. }) {
                jt.push(ec.label_off[ec.forward[f.label as usize] as usize]);
            }
        }
        jt.sort_unstable();
        // (callee, end of the block, length of the block when nothing
        // falls into it and all of it is comparable, else 0). Callees are
        // numbered as the code first calls them. Their IDs change with the
        // rest of the program, which must not change the order the groups
        // are merged in (see `forge_ir::body_cache::BodyKey`).
        let mut ends: Vec<(u32, u32, u32)> = Vec::new();
        let mut callees: rustc_hash::FxHashMap<(RelocKind, RelocTarget, i64), u32> = Default::default();
        for &e in ec.dead_ends.iter() {
            if e < 8 || e as usize > ec.code.len() || state[e as usize / 4 - 1] != 4 {
                continue;
            }
            let Ok(r) = ec.relocs.binary_search_by_key(&(e - 4), |r| r.offset) else { continue };
            let next = callees.len() as u32;
            let key = *callees.entry((ec.relocs[r].kind, ec.relocs[r].target, ec.relocs[r].addend)).or_insert(next);
            let mut len = 0;
            for j in 1..=MAX_TAIL {
                let at = e - 4 * j;
                let st = state[at as usize / 4];
                if !(st == 4 || (st == 0 && position_independent(word(&ec.code, at)))) {
                    break;
                }
                if at < 4 {
                    break;
                }
                if starts_run(&ec.code, at) || ec.dead_ends.binary_search(&at).is_ok() {
                    len = j;
                    break;
                }
            }
            ends.push((key, e, len));
        }
        ends.sort_unstable();
        let mut any = false;
        let mut g = 0;
        while g < ends.len() {
            let mut e = g + 1;
            while e < ends.len() && ends[e].0 == ends[g].0 {
                e += 1;
            }
            if e - g < 2 {
                g = e;
                continue;
            }
            for x in g..e {
                let (_, ex, len) = ends[x];
                if len != 0 {
                    let start = ex - 4 * len;
                    let k = jt.partition_point(|&t| t < start);
                    if !(k < jt.len() && jt[k] < ex)
                        && let Some(ey) = ends[g..e].iter().take(64).map(|y| y.1).find(|&ey| {
                            ey != ex
                                && ey >= 4 * len
                                && ey.abs_diff(ex) >= 4 * len
                                && (1..=len).all(|j| same_word(ec, &state, ex - 4 * j, ey - 4 * j))
                        })
                    {
                        for j in 1..=len {
                            state[(ex - 4 * j) as usize / 4] = 1;
                            keep_word(&mut state, ey - 4 * j);
                        }
                        merges.push((start, ex, ex, ey));
                        any = true;
                        continue;
                    }
                }
                // Partial suffix merge: >= 2 trailing instructions (including
                // the noreturn `bl`) match another dead end. Replace the `bl`
                // with `b (ey - 4 * k)` and remove the `k - 1` words before it.
                if state[ex as usize / 4 - 1] != 4 {
                    continue;
                }
                let ti = targets.get_or_insert_with(|| TargetIndex::build(ec));
                if ti.has_label(ex - 4) {
                    continue;
                }
                let (mut best_k, mut best_ey) = (0u32, 0u32);
                for &(_, ey, _) in ends[g..e].iter().take(64) {
                    if ey == ex {
                        continue;
                    }
                    let dist = ey.abs_diff(ex);
                    let mut n = 0u32;
                    while n < MAX_TAIL {
                        let d = 4 * (n + 1);
                        if ex < d || ey < d || dist < d || !same_word(ec, &state, ex - d, ey - d) {
                            break;
                        }
                        n += 1;
                    }
                    if n > best_k {
                        (best_k, best_ey) = (n, ey);
                    }
                }
                if best_k < 2 {
                    continue;
                }
                let start = ex - 4 * best_k;
                let k = jt.partition_point(|&t| t < start);
                if k < jt.len() && jt[k] < ex {
                    continue;
                }
                for j in 2..=best_k {
                    state[(ex - 4 * j) as usize / 4] = 1;
                }
                // State 6: replaced `bl` with `b` (drop its reloc/call_site
                // and dead_end mark, keep the instruction slot).
                state[(ex - 4) as usize / 4] = 6;
                for j in 1..=best_k {
                    keep_word(&mut state, best_ey - 4 * j);
                }
                ec.code[(ex - 4) as usize..ex as usize].copy_from_slice(&enc_b(0).to_le_bytes());
                ec.fixups.push(Fixup { at: ex - 4, label: best_ey - 4 * best_k, kind: FixKind::B26At, src: NONE, src_block: NONE });
                added_fixups = true;
                merges.push((start, ex - 4, ex, best_ey));
                any = true;
            }
            g = e;
        }
        if any {
            merges.sort_unstable();
        }
    }
    drop(targets);
    if added_fixups {
        ec.fixups.sort_unstable_by_key(|f| f.at);
        ec.dead_ends.retain(|&d| d < 4 || state[d as usize / 4 - 1] != 6);
    }
    // The relocations and landing pads of removed calls go with them.
    if ready && !merges.is_empty() {
        ec.relocs.retain(|r| !matches!(state[r.offset as usize / 4], 1 | 6));
        ec.call_sites.retain(|c| c.0 == NONE || !matches!(state[c.0 as usize / 4], 1 | 6));
    }
    let mut pass_removed = remove_code(ec, &merges, &state);
    pass_removed += thread_jumps(ec, &mut state, &mut merges);
    // A conditional branch over a `b`, to the instruction after it (the
    // block between them went away: a shared trap or epilogue, a tail
    // removed above): the opposite branch to where the `b` goes.
    //     b.eq 1f; b L; 1:    =>    b.ne L
    merges.clear();
    let mut cond_targets: Option<TargetIndex> = None;
    let mut prev_fix: Option<usize> = None;
    for i in 0..ec.fixups.len() {
        let j = ec.fixups[i];
        if matches!(j.kind, FixKind::Gone) {
            continue;
        }
        let Some(pi) = prev_fix else {
            prev_fix = Some(i);
            continue;
        };
        prev_fix = Some(i);
        let c = ec.fixups[pi];
        if !matches!(c.kind, FixKind::B19 | FixKind::B19At | FixKind::B14 | FixKind::B14At) || c.at + 4 != j.at {
            continue;
        }
        let dest = match j.kind {
            FixKind::B26 => ec.label_off[ec.forward[j.label as usize] as usize],
            FixKind::B26At => j.label,
            _ => continue,
        };
        // (A block that is only the `b` goes with it when nothing else
        // leads there: its label then moves to the instruction after, which
        // nothing reaches by it. Not a `b` to itself, an endless loop.)
        if word(&ec.code, j.at) & 0xfc00_0000 != 0x1400_0000
            || c.target(ec) != Some(j.at + 4)
            || dest == NONE
            || dest == j.at
        {
            continue;
        }
        // (`tbz` reaches 32 KB.)
        let is_b14 = matches!(c.kind, FixKind::B14 | FixKind::B14At);
        if is_b14 && (dest as i64 - c.at as i64).abs() >= 1 << 14 {
            continue;
        }
        let ti = cond_targets.get_or_insert_with(|| TargetIndex::build(ec));
        if ti.has_label(j.at) && ti.branched_to(ec, i, j.at) {
            continue;
        }
        let w = word(&ec.code, c.at);
        // `b.cond`: the condition's low bit; `cbz`/`tbz`: the op bit.
        let w = if w & 0xff00_0010 == 0x5400_0000 { w ^ 1 } else { w ^ (1 << 24) };
        ec.code[c.at as usize..c.at as usize + 4].copy_from_slice(&w.to_le_bytes());
        ti.retarget(j.at + 4, dest);
        ti.retarget(dest, NONE);
        ec.fixups[pi].label = j.label;
        ec.fixups[pi].kind = match (is_b14, matches!(j.kind, FixKind::B26At)) {
            (true, true) => FixKind::B14At,
            (true, false) => FixKind::B14,
            (false, true) => FixKind::B19At,
            (false, false) => FixKind::B19,
        };
        ec.fixups[i].kind = FixKind::Gone;
        merges.push((j.at, j.at + 4, j.at, j.at));
    }
    if !merges.is_empty() {
        state.clear();
        state.resize(ec.code.len() / 4, 0);
        for m in merges.iter() {
            state[m.0 as usize / 4] = 1;
        }
        pass_removed += remove_code(ec, &merges, &state);
    }
    removed += pass_removed;
    if pass_removed == 0 {
        break;
    }
    }
    if !long {
        removed += chain_runs(ec, &mut state);
    }
    if !long {
        let guards = ccmp_guards();
        removed += fuse_ccmp(ec, &mut merges, &mut state, guards);
        if guards {
            removed += fuse_ccmp_guards(ec, &mut state);
        }
    }
    removed += pair_adjacent_ldst(ec, &mut merges, &mut state, false);
    removed += fuse_pre_index(ec, &mut merges, &mut state);
    ec.word_state = state;
    ec.merges = merges;
    removed / 4
}

/// Branches to a `b` go where it goes, and a `b` nothing reaches any more
/// goes:
///
/// ```text
///         cbz x0, 1f                 cbz x0, 2f
///         ...                        ...
///         ret                        ret
///     1:  b 2f
/// ```
///
/// A block left with only its jump once emitted (its moves redundant by
/// copy propagation, its constants forwarded or dead, its code merged
/// into another tail) is one `compute_forwarding` could not skip. Going
/// to a `b` and going where it goes do the same. The `b` is then removed
/// when no branch, jump table or landing pad leads to it and nothing falls
/// into it ([`starts_run`]: a `b`, `br`, `ret` or `brk` before it, and not
/// the `b` of a long conditional branch). A conditional branch moves only
/// within half its reach: after this the code only gets shorter, but for
/// `chain_runs`, in a function shorter than any reach (and a bit test out
/// of reach after all is emitted long on the next try). Returns the number
/// of bytes removed.
fn thread_jumps(ec: &mut EmitCtx, state: &mut Vec<u8>, merges: &mut Vec<(u32, u32, u32, u32)>) -> u32 {
    let word = |code: &[u8], at: u32| u32::from_le_bytes(code[at as usize..at as usize + 4].try_into().unwrap());
    let target = |ec: &EmitCtx, f: &Fixup| match f.kind {
        FixKind::B26At | FixKind::B19At | FixKind::B14At => f.label,
        _ => ec.label_off[ec.forward[f.label as usize] as usize],
    };
    let words = ec.code.len() / 4;
    // The fixup of the `b` at each word (NONE: none).
    let mut jump_at = vec![NONE; words];
    let mut any = false;
    for (k, f) in ec.fixups.iter().enumerate() {
        if matches!(f.kind, FixKind::B26 | FixKind::B26At) && word(&ec.code, f.at) & 0xfc00_0000 == 0x1400_0000 {
            jump_at[f.at as usize / 4] = k as u32;
            any = true;
        }
    }
    if !any {
        return 0;
    }
    let mut threaded = false;
    for i in 0..ec.fixups.len() {
        let f = ec.fixups[i];
        let reach: i64 = match f.kind {
            FixKind::B26 | FixKind::B26At => 1 << 26,
            FixKind::B19 | FixKind::B19At => 1 << 19,
            FixKind::B14 | FixKind::B14At => 1 << 14,
            _ => continue,
        };
        // Along a few `b`s in a row (a cycle of them never ends anyway).
        let (mut t, mut via) = (target(&*ec, &f), NONE);
        for _ in 0..16 {
            if t == NONE || t as usize / 4 >= words {
                break;
            }
            let g = jump_at[t as usize / 4];
            if g == NONE || g as usize == i {
                break;
            }
            let d = target(&*ec, &ec.fixups[g as usize]);
            if d == NONE || d == t {
                break;
            }
            (t, via) = (d, g);
        }
        if via == NONE || t == f.at || (t as i64 - f.at as i64).abs() >= reach {
            continue;
        }
        // The branch takes the last `b`'s target, as a label or an offset.
        let g = ec.fixups[via as usize];
        let at = matches!(g.kind, FixKind::B26At);
        ec.fixups[i].label = g.label;
        ec.fixups[i].kind = match f.kind {
            FixKind::B26 | FixKind::B26At => if at { FixKind::B26At } else { FixKind::B26 },
            FixKind::B19 | FixKind::B19At => if at { FixKind::B19At } else { FixKind::B19 },
            _ => if at { FixKind::B14At } else { FixKind::B14 },
        };
        threaded = true;
    }
    if !threaded {
        return 0;
    }
    // Decide in code order, accounting for each removed jump as we go.
    merges.clear();
    let mut ti = TargetIndex::build(ec);
    for (w, &g) in jump_at.iter().enumerate() {
        let at = 4 * w as u32;
        if g == NONE || !starts_run(&ec.code, at) || ti.branched_to(ec, g as usize, at) {
            continue;
        }
        let old_t = TargetIndex::target_of(ec, ec.fixups[g as usize]);
        ti.retarget(old_t, NONE);
        ec.fixups[g as usize].kind = FixKind::Gone;
        merges.push((at, at + 4, at, at));
    }
    if merges.is_empty() {
        return 0;
    }
    state.clear();
    state.resize(words, 0);
    for m in merges.iter() {
        state[m.0 as usize / 4] = 1;
    }
    remove_code(ec, merges.as_slice(), state.as_slice())
}

/// Block placement on the emitted code. A *run* is the code from one
/// instruction nothing falls into (it follows a `b`, `br`, `ret`, `brk` or
/// a jump table) up to the next: wherever it stands, it is entered by
/// branches only. A run some `b` at the end of another run goes to is
/// placed right after that run, and the `b` is removed:
///
/// ```text
///         cbz x0, 1f                 cbz x0, 1f
///         ...                        ...
///         b 2f                   2:  ldr x0, [x19]
///     1:  ...                        ...
///         ret                        ret
///     2:  ldr x0, [x19]          1:  ...
///         ...                        ret
///         ret
/// ```
/// The first run stays first, and so does a run holding a jump table or
/// one of its targets (a table reaches them by short forward offsets); a
/// run only moves to a jump within `MAX_DIST` of it.
/// Not with long branches (a conditional branch then hops over the `b`
/// after it). Returns the number of bytes removed.
fn chain_runs(ec: &mut EmitCtx, state: &mut Vec<u8>) -> u32 {
    const START: u8 = 1;
    const TABLE: u8 = 2;
    const FIXED: u8 = 4;
    const MOVED: u8 = 8;
    const GONE_W: u8 = 16;
    /// A run moves at most this far (bytes): hot code stays where the
    /// block order put it, away from the cold blocks at the end (without
    /// the limit realworld runs 0.8% more cycles; with 2048, 0.3%).
    const MAX_DIST: i64 = 128;
    let len = ec.code.len();
    let n = len / 4;
    // Keep every B19 branch in reach (1 MiB). When the function is >= 32 KiB
    // and contains B14 (`tbz`/`tbnz`) branches, keep runs within `MAX_DIST`
    // and verify every previously in-range B14 stays within +-32 KiB.
    if len % 4 != 0 || len >= 1 << 20 {
        return 0;
    }
    let has_b14 = len >= 1 << 15 && ec.fixups.iter().any(|f| matches!(f.kind, FixKind::B14 | FixKind::B14At));
    let word = |code: &[u8], i: usize| u32::from_le_bytes(code[4 * i..4 * i + 4].try_into().unwrap());
    let uncond = |w: u32| w & 0xfc00_0000 == 0x1400_0000 || w & 0xffff_fc1f == 0xd61f_0000 || w == RET || w & 0xffe0_001f == 0xd420_0000;
    let ends_run = |code: &[u8], i: usize| {
        let w = word(code, i);
        uncond(w) && !(i > 0 && w & 0xfc00_0000 == 0x1400_0000 && is_hop(word(code, i - 1)))
    };
    let dest = |label_off: &[u32], forward: &[u32], f: &Fixup| match f.kind {
        FixKind::Gone => NONE,
        FixKind::B26At | FixKind::B19At | FixKind::B14At => f.label,
        _ => label_off[forward[f.label as usize] as usize],
    };
    // (A call that does not return ends a run like an unconditional
    // branch: `FORGE_NO_DEAD_END_RUNS=1` turns that off.)
    static NO_DEAD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let dead: &[u32] = if *NO_DEAD.get_or_init(|| std::env::var_os("FORGE_NO_DEAD_END_RUNS").is_some()) || !ec.dead_ends.windows(2).all(|w| w[0] < w[1]) {
        &[]
    } else {
        &ec.dead_ends
    };
    // Some `b` goes to an instruction that follows an unconditional one?
    let any = ec.fixups.iter().any(|f| {
        matches!(f.kind, FixKind::B26 | FixKind::B26At) && {
            let t = dest(&ec.label_off, &ec.forward, f) as usize;
            t >= 4 && t < len && t % 4 == 0 && (starts_run(&ec.code, t as u32) || dead.binary_search(&(t as u32)).is_ok())
        }
    });
    if !any {
        return 0;
    }
    state.clear();
    state.resize(n, 0);
    let is_jt = |k: FixKind| matches!(k, FixKind::Jt32 { .. } | FixKind::Jt8 { .. } | FixKind::Jt16 { .. });
    for f in ec.fixups.iter() {
        if is_jt(f.kind) {
            state[f.at as usize / 4] |= TABLE;
        }
    }
    // Run starts (word indices), in order.
    let mut starts: Vec<u32> = Vec::new();
    let mut ended = true;
    let mut next_dead = 0;
    for (i, word_state) in state.iter_mut().enumerate() {
        if *word_state & TABLE != 0 {
            ended = true;
            continue;
        }
        if ended {
            *word_state |= START;
            starts.push(i as u32);
        }
        while next_dead < dead.len() && (dead[next_dead] as usize) < 4 * (i + 1) {
            next_dead += 1;
        }
        ended = ends_run(&ec.code, i) || (next_dead < dead.len() && dead[next_dead] as usize == 4 * (i + 1));
    }
    let nr = starts.len();
    let run_of = |starts: &[u32], i: usize| starts.partition_point(|&s| s as usize <= i) - 1;
    for f in ec.fixups.iter() {
        if is_jt(f.kind) {
            // The table's run and its targets' runs stay.
            state[starts[run_of(&starts, f.at as usize / 4)] as usize] |= FIXED;
            let t = dest(&ec.label_off, &ec.forward, f) as usize;
            if t < len {
                state[starts[run_of(&starts, t / 4)] as usize] |= FIXED;
            }
        }
    }
    // `FORGE_NO_COLD_CHAINS=1`: cold runs keep to `MAX_DIST` too.
    static NO_COLD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let cold_far = !has_b14 && !*NO_COLD.get_or_init(|| std::env::var_os("FORGE_NO_COLD_CHAINS").is_some());
    let block_cold = &ec.block_cold;
    let is_cold = |at: u32| {
        let b = block_cold.partition_point(|x| x.0 <= at);
        b > 0 && block_cold[b - 1].1 & BLK_COLD != 0
    };
    // Chains: `succ[k]` is the run placed after run `k`; `parent` (union
    // find) keeps them free of cycles.
    let mut parent: Vec<u32> = (0..nr as u32).collect();
    let mut succ: Vec<u32> = vec![NONE; nr];
    fn find(parent: &mut [u32], mut x: u32) -> u32 {
        while parent[x as usize] != x {
            parent[x as usize] = parent[parent[x as usize] as usize];
            x = parent[x as usize];
        }
        x
    }
    let mut chained = 0u32;
    let mut gone_fixups: Vec<usize> = Vec::new();
    for i in 0..ec.fixups.len() {
        let f = ec.fixups[i];
        if !matches!(f.kind, FixKind::B26 | FixKind::B26At) {
            continue;
        }
        let a = f.at as usize / 4;
        let t = dest(&ec.label_off, &ec.forward, &f) as usize;
        if word(&ec.code, a) & 0xfc00_0000 != 0x1400_0000
            || (a > 0 && is_hop(word(&ec.code, a - 1)))
            || t >= len
            || t % 4 != 0
        {
            continue;
        }
        let ti = t / 4;
        if ti == 0 || state[ti] & START == 0 || state[ti] & (FIXED | MOVED) != 0 {
            continue;
        }
        // (Cold code to cold code: any distance.)
        if (t as i64 - f.at as i64).abs() > MAX_DIST && !(cold_far && is_cold(f.at) && is_cold(t as u32)) {
            continue;
        }
        let (k, r) = (run_of(&starts, a), run_of(&starts, ti));
        let k_end = if k + 1 < nr { starts[k + 1] as usize } else { n };
        if a + 1 != k_end || succ[k] != NONE {
            continue;
        }
        let (pk, pr) = (find(&mut parent, k as u32), find(&mut parent, r as u32));
        if pk == pr {
            continue;
        }
        parent[pr as usize] = pk;
        succ[k] = r as u32;
        state[ti] |= MOVED;
        state[a] |= GONE_W;
        gone_fixups.push(i);
        chained += 1;
    }
    if chained == 0 {
        return 0;
    }
    // The new code, and where each old word went (a removed `b`: where the
    // run it went to now starts).
    let mut newpos: Vec<u32> = vec![0; n + 1];
    let mut out: Vec<u8> = Vec::with_capacity(len);
    for h in 0..nr {
        if state[starts[h] as usize] & MOVED != 0 {
            continue;
        }
        let mut r = h;
        loop {
            let (s, e) = (starts[r] as usize, if r + 1 < nr { starts[r + 1] as usize } else { n });
            for i in s..e {
                newpos[i] = out.len() as u32;
                if state[i] & GONE_W == 0 {
                    out.extend_from_slice(&ec.code[4 * i..4 * i + 4]);
                }
            }
            if succ[r] == NONE {
                break;
            }
            r = succ[r] as usize;
        }
    }
    newpos[n] = out.len() as u32;
    debug_assert_eq!(out.len() as u32, len as u32 - 4 * chained);
    let map = |p: u32| match newpos.get(p as usize / 4) {
        Some(&q) => q + p % 4,
        None => p - len as u32 + newpos[n],
    };
    if has_b14 {
        for f in ec.fixups.iter() {
            if !matches!(f.kind, FixKind::B14 | FixKind::B14At) {
                continue;
            }
            let t = dest(&ec.label_off, &ec.forward, f);
            if t == NONE {
                continue;
            }
            let old_d = t as i64 - f.at as i64;
            if (-(1 << 15)..(1 << 15)).contains(&old_d) {
                let new_d = map(t) as i64 - map(f.at) as i64;
                if !(-(1 << 15)..(1 << 15)).contains(&new_d) {
                    return 0;
                }
            }
        }
    }
    for i in gone_fixups {
        ec.fixups[i].kind = FixKind::Gone;
    }
    for l in ec.label_off.iter_mut() {
        if *l != NONE {
            *l = map(*l);
        }
    }
    for f in ec.fixups.iter_mut() {
        match &mut f.kind {
            FixKind::Gone => continue,
            FixKind::B26At | FixKind::B19At | FixKind::B14At => f.label = map(f.label),
            FixKind::Jt32 { base } | FixKind::Jt8 { base, .. } | FixKind::Jt16 { base, .. } => *base = map(*base),
            _ => {}
        }
        f.at = map(f.at);
    }
    for r in ec.relocs.iter_mut() {
        r.offset = map(r.offset);
    }
    for f in ec.pool_fix.iter_mut() {
        f.0 = map(f.0);
    }
    for c in ec.call_sites.iter_mut() {
        if c.0 != NONE {
            c.0 = map(c.0);
        }
    }
    for l in ec.lines.iter_mut() {
        l.0 = map(l.0);
    }
    if let Some(stores) = &mut ec.debug_stores {
        stores.remap(|pc| *pc = map(*pc));
    }
    for pos in &mut ec.win_epilogues {
        *pos = map(*pos);
    }
    for d in ec.dead_ends.iter_mut() {
        if *d >= 4 {
            *d = map(*d - 4) + 4;
        }
    }
    ec.dead_ends.sort_unstable();
    for b in ec.block_cold.iter_mut() {
        b.0 = map(b.0);
    }
    ec.block_cold.sort_by_key(|b| b.0);
    ec.code = out;
    4 * chained
}

/// A countdown can branch back when the counter is nonzero or exit when
/// it reaches zero. Replace an adjacent `sub; cb(n)z` with `subs; b.eq/ne`
/// to branch on flags without waiting for the register result. Neither
/// successor may need the old flags, and no other edge can enter at the test.
fn fuse_sub_test(ec: &mut EmitCtx) {
    let word = |code: &[u8], at: u32| u32::from_le_bytes(code[at as usize..at as usize + 4].try_into().unwrap());
    let mut candidates: Vec<(u32, u32, u32, u32)> = Vec::new();
    for i in 0..ec.code.len() / 4 {
        let at = (i * 4) as u32;
        if at + 8 > ec.code.len() as u32 {
            break;
        }
        let w_sub = word(&ec.code, at);
        // SUB (immediate, no flags): W 0x51..., X 0xD1..., imm12 = 1,
        // lsl #12 clear, rd == rn, a general register.
        if w_sub & 0x7f80_0000 != 0x5100_0000
            || w_sub & 0x0040_0000 != 0
            || (w_sub >> 10) & 0xfff != 1
        {
            continue;
        }
        let rd = w_sub & 31;
        if rd == 31 || rd != (w_sub >> 5) & 31 {
            continue;
        }
        let w_c = word(&ec.code, at + 4);
        // CBZ or CBNZ rd, label, same width, no hop over a long branch.
        if w_c & 0x7e00_0000 != 0x3400_0000
            || (w_c & 0x8000_0000) != (w_sub & 0x8000_0000)
            || w_c & 31 != rd
            || is_hop(w_c)
        {
            continue;
        }
        let Some(skip) = ec.fixups.iter().position(|f| f.at == at + 4 && matches!(f.kind, FixKind::B19 | FixKind::B19At)) else {
            continue;
        };
        let Some(target) = ec.fixups[skip].target(ec) else { continue };
        if target == NONE || target == at + 4 {
            continue;
        }
        candidates.push((at, w_sub, w_c, skip as u32));
    }
    if candidates.is_empty() {
        return;
    }
    let ti = TargetIndex::build(ec);
    let mut fix_at = vec![NONE; ec.code.len() / 4];
    let mut targets: Vec<Option<u32>> = Vec::with_capacity(ec.fixups.len());
    for (q, f) in ec.fixups.iter().enumerate() {
        if matches!(f.kind, FixKind::B19 | FixKind::B19At | FixKind::B14 | FixKind::B14At | FixKind::B26 | FixKind::B26At) {
            fix_at[f.at as usize / 4] = q as u32;
        }
        targets.push(f.target(ec));
    }
    let mut relocs: Vec<u32> = ec.relocs.iter().filter(|r| r.kind == RelocKind::Arm64Call26).map(|r| r.offset).collect();
    relocs.sort_unstable();
    let jump = |p: u32| match *fix_at.get(p as usize / 4)? {
        NONE => relocs.binary_search(&p).is_ok().then_some(NONE),
        q => targets.get(q as usize).copied().flatten(),
    };
    let leaves = !calls_local_code(&ec.code, ec.raw_branch_reg, jump);
    for (at, w_sub, w_c, skip) in candidates {
        if ti.branched_to(ec, skip as usize, at + 4) {
            continue;
        }
        let Some(target) = targets.get(skip as usize).copied().flatten() else { continue };
        let subs = (w_sub | 0x2000_0000).to_le_bytes();
        // Bit 24 selects nonzero. EQ and NE use condition codes 0 and 1.
        let branch = (0x5400_0000 | (w_c & 0x00ff_ffe0) | ((w_c >> 24) & 1)).to_le_bytes();
        ec.code[at as usize..at as usize + 4].copy_from_slice(&subs);
        ec.code[at as usize + 4..at as usize + 8].copy_from_slice(&branch);
        if !flags_dead_at(&ec.code, target, leaves, jump) || !flags_dead_at(&ec.code, at + 8, leaves, jump) {
            ec.code[at as usize..at as usize + 4].copy_from_slice(&w_sub.to_le_bytes());
            ec.code[at as usize + 4..at as usize + 8].copy_from_slice(&w_c.to_le_bytes());
        }
    }
}

/// NZCV that makes each condition true (its inverse: false).
const NZCV_TRUE: [u32; 14] = [4, 0, 2, 0, 8, 0, 1, 0, 2, 0, 0, 8, 0, 4];

/// `FORGE_NO_CCMP_GUARD=1`: no conditional compare for the loop guards
/// [`fuse_ccmp`] and [`fuse_ccmp_guards`] find beyond two branches around
/// a compare (a guard ending in a `b`, a guard in its own block).
fn ccmp_guards() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !std::env::var("FORGE_NO_CCMP_GUARD").is_ok_and(|v| v != "0"))
}

/// The `ccmp` / `ccmn` / `fccmp` (condition and NZCV zero) that compares what `w`
/// does: a `cmp` / `cmn` of two registers, or of a register and a constant
/// below 32, or a scalar `fcmp` of two registers.
fn ccmp_of(w: u32) -> Option<u32> {
    let (sf, rn) = (w & 0x8000_0000, w & 0x3e0);
    if w & 0xffa0_fc1f == 0x1e20_2000 {
        // FCMP Sn, Sm or Dn, Dm. Keep the precision and register fields.
        // FCCMP has no #0.0 form. FCMPE would require FCCMPE.
        Some(0x1e20_0400 | (w & 0x005f_03e0))
    } else if w & 0x7fe0_fc1f == 0x6b00_001f {
        Some(0x7a40_0000 | sf | (w & 0x1f_0000) | rn)
    } else if w & 0x7fe0_fc1f == 0x2b00_001f {
        Some(0x3a40_0000 | sf | (w & 0x1f_0000) | rn)
    } else if (w & 0x7fc0_001f == 0x7100_001f || w & 0x7fc0_001f == 0x3100_001f) && (w >> 10) & 0xfff < 32 && rn != 0x3e0 {
        Some((if w & 0x4000_0000 != 0 { 0x7a40_0800 } else { 0x3a40_0800 }) | sf | ((w >> 10) & 0x1f) << 16 | rn)
    } else {
        None
    }
}

/// The code at `at` sets the flags before anything reads them: it does not
/// rely on the NZCV it is entered with. Straight-line code, and both ways
/// of a `cbz` / `tbz` and the way of a `b` that `jump` knows the target
/// of (NONE: out of the function, a tail call), for 64 instructions in
/// all; another branch, an instruction not known here or the end of the
/// code says no. A call `jump` knows to be one (a `bl` with a call
/// relocation: NONE), a trap, and a return when `ret_leaves` say yes
/// (NZCV does not survive a call). Any other `bl` (local code, which may
/// read the flags) and every `blr` say no. `ret_leaves`: no `bl` or raw
/// `blr` in the code calls local code ([`calls_local_code`]), so a `ret`
/// leaves the function; otherwise it may go back to local code after such
/// a call, which may read the flags.
fn flags_dead_at(code: &[u8], at: u32, ret_leaves: bool, jump: impl Fn(u32) -> Option<u32>) -> bool {
    fn dead(code: &[u8], mut p: u32, ret_leaves: bool, jump: &dyn Fn(u32) -> Option<u32>, budget: &mut u32) -> bool {
        loop {
            if *budget == 0 {
                return false;
            }
            *budget -= 1;
            let Some(w) = word_at(code, p) else { return false };
            if w & 0xfc00_0000 == 0x9400_0000 {
                // bl: a call only with a call relocation.
                return jump(p) == Some(NONE);
            }
            if w & 0xffff_fc1f == 0xd63f_0000 {
                // blr: not known to be a call.
                return false;
            }
            if w & 0xffff_fc1f == 0xd65f_0000 {
                // ret: out of the function, or back after a local `bl`.
                return ret_leaves;
            }
            if w & 0xffe0_001f == 0xd420_0000 {
                // brk
                return true;
            }
            if w & 0xfc00_0000 == 0x1400_0000 {
                // b
                match jump(p) {
                    Some(NONE) => return true,
                    Some(t) if t != p => {
                        p = t;
                        continue;
                    }
                    _ => return false,
                }
            }
            if w & 0x7e00_0000 == 0x3400_0000 || w & 0x7e00_0000 == 0x3600_0000 {
                // cbz / cbnz / tbz / tbnz: both ways.
                match jump(p) {
                    Some(t) if t != p && t != NONE && dead(code, t, ret_leaves, jump, budget) => {
                        p += 4;
                        continue;
                    }
                    _ => return false,
                }
            }
            p += 4;
            if w & 0x0a00_0000 == 0x0800_0000 {
                // Loads and stores.
                continue;
            }
            if w & 0x1c00_0000 == 0x1000_0000 {
                // Data processing, immediate: adds / subs and ands set the
                // flags, nothing reads them.
                if (w & 0x1f80_0000 == 0x1100_0000 && w & 0x2000_0000 != 0) || (w & 0x1f80_0000 == 0x1200_0000 && w >> 29 & 3 == 3) {
                    return true;
                }
                continue;
            }
            if w & 0x1f00_0000 == 0x0a00_0000 {
                // Logical, shifted register: ands / bics set the flags.
                if w >> 29 & 3 == 3 {
                    return true;
                }
                continue;
            }
            if w & 0x1f00_0000 == 0x0b00_0000 {
                // Add / subtract, shifted or extended register.
                if w & 0x2000_0000 != 0 {
                    return true;
                }
                continue;
            }
            // One and two sources (`udiv`, `lsl`, `rbit`...), three sources
            // (`madd`...). Not the ones that read the flags: `adc` / `sbc`,
            // `ccmp`, `csel` and the like.
            if w & 0x1fe0_0000 == 0x1ac0_0000 || w & 0x1f00_0000 == 0x1b00_0000 {
                continue;
            }
            // Scalar floating-point compare (`fcmp` / `fcmpe`): writes all
            // four NZCV flags and reads none.
            if w & 0xff20_fc07 == 0x1e20_2000 && (w >> 22) & 3 != 2 {
                return true;
            }
            // Vector and other SIMD instructions, not scalar floating point
            // (`fcmp`, `fccmp`, `fcsel`) nor branches, system instructions.
            if w & 0x0e00_0000 == 0x0e00_0000 && w & 0x5f20_0000 != 0x1e20_0000 {
                continue;
            }
            if w & 0xffff_f01f == 0xd503_201f {
                // nop and the other hints.
                continue;
            }
            return false;
        }
    }
    dead(code, at, ret_leaves, &jump, &mut 64)
}

/// If `w` is a pure, non-trapping, flag-preserving integer ALU instruction
/// that writes a single GPR `rd` (`0..31`, never SP/XZR) without reading or
/// writing NZCV or memory, returns `Some(rd)`.
fn pure_flag_preserving_rd(w: u32) -> Option<u8> {
    let rd = (w & 31) as u8;
    if rd == 31 {
        return None;
    }
    // Bitfield (`sbfm` / `bfm` / `ubfm`: `uxtb`, `uxth`, `ubfx`, `sxtb`,
    // `sxth`, `sxtw`, `sbfx`, `lsr #imm`, `lsl #imm`, `asr #imm`).
    if w & 0x1f80_0000 == 0x1300_0000 && (w >> 29) & 3 != 3 {
        return Some(rd);
    }
    // Logical immediate (`and`, `orr`, `eor`; exclude `ands` = opc 3).
    if w & 0x1f80_0000 == 0x1200_0000 && (w >> 29) & 3 != 3 {
        return Some(rd);
    }
    // Move wide (`movn`, `movz`, `movk`; exclude unallocated opc 1).
    if w & 0x1f80_0000 == 0x1280_0000 && (w >> 29) & 3 != 1 {
        return Some(rd);
    }
    // Add / subtract immediate (`add`, `sub`; exclude `adds` / `subs`).
    if w & 0x3f80_0000 == 0x1100_0000 {
        return Some(rd);
    }
    // Logical shifted register (`and`, `orr`/`mov`, `eor`, `bic`, `orn`, `eon`;
    // exclude `ands` / `bics` = opc 3).
    if w & 0x1f00_0000 == 0x0a00_0000 && (w >> 29) & 3 != 3 {
        return Some(rd);
    }
    // Add / subtract shifted register (`add`, `sub`; exclude `adds`/`subs` and
    // reserved shift 11).
    if w & 0x3f20_0000 == 0x0b00_0000 && (w >> 22) & 3 != 3 {
        return Some(rd);
    }
    None
}

/// Conservatively proves that GPR `rd` (`0..31`) is dead at code offset `at`:
/// every instruction walked along straight-line / unconditional-branch paths
/// neither reads `rd` before overwriting it nor leaves with `rd` potentially
/// live. Caller-saved non-argument scratch registers (`x9..=x15`) are dead at
/// external calls (`bl` with call reloc), tail calls, and returns when
/// `ret_leaves` is true.
fn gpr_dead_at(code: &[u8], at: u32, rd: u8, ret_leaves: bool, jump: impl Fn(u32) -> Option<u32>) -> bool {
    let mut p = at;
    let is_scratch = (9..=15).contains(&rd);
    for _ in 0..32 {
        let Some(w) = word_at(code, p) else { return false };
        if w & 0xffe0_001f == 0xd420_0000 {
            // brk
            return true;
        }
        if w & 0xffff_fc1f == 0xd65f_0000 {
            // ret (also check Rn in case of a non-x30 return register).
            return ret_leaves && is_scratch && ((w >> 5) & 31) as u8 != rd;
        }
        if w & 0xfc00_0000 == 0x9400_0000 {
            // bl: external call with call relocation.
            return jump(p) == Some(NONE) && is_scratch;
        }
        if w & 0xfc00_0000 == 0x1400_0000 {
            // b
            match jump(p) {
                Some(NONE) => return is_scratch,
                Some(t) if t != p => {
                    p = t;
                    continue;
                }
                _ => return false,
            }
        }
        p += 4;
        if w == 0xd503_201f {
            // nop
            continue;
        }
        let d = (w & 31) as u8;
        let rn = ((w >> 5) & 31) as u8;
        if w & 0x1f00_0000 == 0x1000_0000 {
            // adr / adrp: writes Rd, reads no GPR.
            if d == rd {
                return true;
            }
            continue;
        }
        if w & 0x1f80_0000 == 0x1280_0000 {
            // movn / movz / movk.
            let opc = (w >> 29) & 3;
            if opc == 1 {
                return false;
            }
            if opc == 3 {
                // movk reads and writes Rd.
                if d == rd {
                    return false;
                }
            } else if d == rd {
                return true;
            }
            continue;
        }
        if w & 0x1f80_0000 == 0x1100_0000 || w & 0x1f80_0000 == 0x1200_0000 {
            // add/sub/adds/subs immediate, logical immediate.
            if rn == rd {
                return false;
            }
            if d == rd {
                return true;
            }
            continue;
        }
        if w & 0x1f80_0000 == 0x1300_0000 {
            // sbfm / bfm / ubfm.
            let opc = (w >> 29) & 3;
            if opc == 3 {
                return false;
            }
            if rn == rd {
                return false;
            }
            if opc == 1 {
                if d == rd {
                    return false;
                }
            } else if d == rd {
                return true;
            }
            continue;
        }
        if w & 0x1f00_0000 == 0x0a00_0000 || w & 0x1f00_0000 == 0x0b00_0000 {
            // logical shifted reg, add/sub shifted or extended reg.
            let rm = ((w >> 16) & 31) as u8;
            if rn == rd || rm == rd {
                return false;
            }
            if d == rd {
                return true;
            }
            continue;
        }
        if w & 0x3b00_0000 == 0x3900_0000 {
            // load/store register (unsigned offset), GPR or FP/SIMD.
            if rn == rd {
                return false;
            }
            if w & 0x0400_0000 == 0 {
                let opc = (w >> 22) & 3;
                let size = (w >> 30) & 3;
                if opc == 0 {
                    if d == rd {
                        return false;
                    }
                } else if !(opc == 2 && size == 3) && d == rd {
                    return true;
                }
            }
            continue;
        }
        if w & 0x3a00_0000 == 0x2800_0000 {
            // load/store pair (signed/pre/post/no-allocate), GPR or FP/SIMD.
            if rn == rd {
                return false;
            }
            if w & 0x0400_0000 == 0 {
                let rt2 = ((w >> 10) & 31) as u8;
                let is_load = (w >> 22) & 1 != 0;
                if !is_load {
                    if d == rd || rt2 == rd {
                        return false;
                    }
                } else if d == rd || rt2 == rd {
                    return true;
                }
            }
            continue;
        }
        return false;
    }
    false
}

/// The "unconditional branch (register)" group: `br`, `blr`, `ret`, their
/// pointer-authenticated forms (`braa`, `blraaz`, `retab`...), `eret`. Any
/// of them may enter local code, or set up a `ret` that goes back into it.
fn is_branch_reg(w: u32) -> bool {
    w & 0xfe00_0000 == 0xd600_0000
}

/// Some `bl` in the code that `jump` does not know to be a call (NONE), or
/// a branch to a register that Forge did not emit as a call
/// (`raw_branch_reg`, from `MInst::Raw`): a call of local code, whose `ret`
/// goes back into this code.
fn calls_local_code(code: &[u8], raw_branch_reg: bool, jump: impl Fn(u32) -> Option<u32>) -> bool {
    raw_branch_reg
        || code
            .as_chunks::<4>()
            .0
            .iter()
            .enumerate()
            .any(|(i, b)| u32::from_le_bytes(*b) & 0xfc00_0000 == 0x9400_0000 && jump(4 * i as u32) != Some(NONE))
}

/// Two conditional branches around a compare of registers (or of a
/// register and a constant below 32), where both go to one block or the
/// first one skips the second: the compare is conditional, and the first
/// branch goes.
///
/// ```text
///     b.eq L                         ccmp x1, x2, #0, ne   (lo if eq)
///     cmp x1, x2              =>     b.lo L
///     b.lo L
///
///     b.eq 1f                        ccmp x1, #5, #2, ne   (hs if eq)
///     cmp x1, #5              =>     b.lo L
///     b.lo L                     1:
/// 1:
/// ```
/// The block the first branch goes to is now entered with the NZCV of
/// the `ccmp` on that way: its code must set the flags before it reads
/// them ([`flags_dead_at`]). Nothing else leads to the compare or to the
/// second branch.
///
/// With `guards`, also a loop guard whose second branch goes back and
/// whose first one leaves the loop where a `b` after the second one goes:
/// as if the first one skipped the second (the code there must set the
/// flags before it reads them, [`flags_dead_at`]: it is now entered with
/// the NZCV of the `ccmp` on that way):
///
/// ```text
///     b.eq X                         ccmp x1, x2, #0, ne   (lo if eq)
///     cmp x1, x2              =>     b.lo 1b
///     b.lo 1b                        b X
///     b X
/// ```
/// The loop runs one instruction fewer per turn. Returns the number of
/// bytes removed.
fn fuse_ccmp(ec: &mut EmitCtx, merges: &mut Vec<(u32, u32, u32, u32)>, state: &mut Vec<u8>, guards: bool) -> u32 {
    let word = |code: &[u8], at: u32| u32::from_le_bytes(code[at as usize..at as usize + 4].try_into().unwrap());
    merges.clear();
    let mut ready = false;
    // Whether a `ret` leaves the function ([`calls_local_code`]).
    let mut ret_leaves: Option<bool> = None;
    let mut fix_at: Vec<u32> = Vec::new();
    // The offsets of the relocations (a `b` with one is a tail call).
    let mut relocs: Vec<u32> = Vec::new();
    for i in 0..ec.fixups.len() {
        let j = ec.fixups[i];
        if !matches!(j.kind, FixKind::B19 | FixKind::B19At) || j.at < 8 {
            continue;
        }
        let wj = word(&ec.code, j.at);
        let c2 = wj & 15;
        if wj & 0xff00_0010 != 0x5400_0000 || c2 >= 14 || is_hop(wj) {
            continue;
        }
        let cmp_at = j.at - 4;
        let Some(cc) = ccmp_of(word(&ec.code, cmp_at)) else { continue };
        let is_bcond = |w: u32| w & 0xff00_0010 == 0x5400_0000 && (w & 15) < 14 && !is_hop(w);
        let (cat, mid_rd) = {
            let w8 = word(&ec.code, j.at - 8);
            if is_bcond(w8) {
                (j.at - 8, None)
            } else if j.at >= 12
                && let Some(rd) = pure_flag_preserving_rd(w8)
                && is_bcond(word(&ec.code, j.at - 12))
            {
                (j.at - 12, Some(rd))
            } else {
                continue;
            }
        };
        let wc = word(&ec.code, cat);
        let c1 = wc & 15;
        if !ready {
            // 3: carries a fixup or a relocation, 4: something leads here.
            ready = true;
            state.clear();
            state.resize(ec.code.len() / 4, 0);
            fix_at.resize(ec.code.len() / 4, NONE);
            for (q, f) in ec.fixups.iter().enumerate() {
                if matches!(f.kind, FixKind::B19 | FixKind::B19At | FixKind::B14 | FixKind::B14At | FixKind::B26 | FixKind::B26At) {
                    fix_at[f.at as usize / 4] = q as u32;
                }
            }
            for f in ec.fixups.iter() {
                if matches!(f.kind, FixKind::Gone) {
                    continue;
                }
                state[f.at as usize / 4] |= 3;
                let t = match f.kind {
                    FixKind::B26At | FixKind::B19At | FixKind::B14At => f.label,
                    _ => ec.label_off[ec.forward[f.label as usize] as usize],
                };
                if t != NONE && (t as usize) < ec.code.len() {
                    state[t as usize / 4] |= 4;
                }
            }
            for r in ec.relocs.iter() {
                state[r.offset as usize / 4] |= 3;
                if r.kind == RelocKind::Arm64Call26 {
                    relocs.push(r.offset);
                }
            }
            relocs.sort_unstable();
            for &(_, pad, _) in ec.call_sites.iter() {
                let t = ec.label_off[ec.forward[pad as usize] as usize];
                if t != NONE && (t as usize) < ec.code.len() {
                    state[t as usize / 4] |= 4;
                }
            }
        }
        let ci = fix_at[cat as usize / 4];
        if ci == NONE || !matches!(ec.fixups[ci as usize].kind, FixKind::B19 | FixKind::B19At) {
            continue;
        }
        let c = ec.fixups[ci as usize];
        let (Some(tc), Some(tj)) = (c.target(ec), j.target(ec)) else { continue };
        if tc == NONE || tj == NONE {
            continue;
        }
        // The `b` after the second branch, to where the first one goes.
        let exit_jump = || {
            let b = *fix_at.get(j.at as usize / 4 + 1)?;
            let f = *ec.fixups.get(b as usize)?;
            (matches!(f.kind, FixKind::B26 | FixKind::B26At) && word(&ec.code, f.at) & 0xfc00_0000 == 0x1400_0000).then(|| f.target(ec))?
        };
        // Where a `b` goes, for `flags_dead_at` (NONE: a tail call, or a
        // `bl` that is a call).
        let jump = |p: u32| match *fix_at.get(p as usize / 4)? {
            NONE => relocs.binary_search(&p).is_ok().then_some(NONE),
            q => ec.fixups.get(q as usize)?.target(ec),
        };
        let nzcv = if tc == tj {
            NZCV_TRUE[c2 as usize]
        } else if tc == j.at + 4 || (guards && tj <= cat && exit_jump() == Some(tc)) {
            NZCV_TRUE[(c2 ^ 1) as usize]
        } else {
            continue;
        };
        // When the first condition holds, the code at `tc` is entered with
        // the made-up NZCV: it must set the flags before it reads them.
        if state[c.at as usize / 4 + 1] != 0 || state[cmp_at as usize / 4] != 0 || state[j.at as usize / 4] & 4 != 0 {
            continue;
        }
        let leaves = *ret_leaves.get_or_insert_with(|| !calls_local_code(&ec.code, ec.raw_branch_reg, jump));
        if !flags_dead_at(&ec.code, tc, leaves, jump) {
            continue;
        }
        if let Some(rd) = mid_rd
            && !gpr_dead_at(&ec.code, tc, rd, leaves, jump)
        {
            continue;
        }
        let new = cc | (c1 ^ 1) << 12 | nzcv;
        ec.code[cmp_at as usize..cmp_at as usize + 4].copy_from_slice(&new.to_le_bytes());
        ec.fixups[ci as usize].kind = FixKind::Gone;
        merges.push((c.at, c.at + 4, c.at, c.at));
    }
    if merges.is_empty() {
        return 0;
    }
    // (By position: the fixups are no longer in the order of the code.)
    merges.sort_unstable();
    for s in state.iter_mut() {
        *s = 0;
    }
    for m in merges.iter() {
        state[m.0 as usize / 4] = 1;
    }
    remove_code(ec, merges, state)
}

/// A loop guard in a block of its own, a compare of registers and a
/// branch out of the loop, that only the loop's latch branches to and
/// that falls into the loop body: its compare is conditional at the latch,
/// which branches back itself.
///
/// ```text
///         b 2f
///     1:  cmp x1, x0             2:  ldr w9, [x0, #32]!
///         b.eq X                     cmp w9, #5
///     2:  ldr w9, [x0, #32]!  =>     ccmp x1, x0, #4, eq   (eq if ne)
///         cmp w9, #5                 b.ne 2b
///         b.eq 1b                    b X
///         b X
/// ```
/// When the latch's condition holds the guard's compare decides, as
/// before; when it does not, the flags make the guard's condition true and
/// the loop is left where the latch's `b` went (the guard's branch goes
/// there too). The guard's registers are the ones at the latch: the
/// latch's branch is its only way in (nothing else branches to the guard
/// or to its branch, nothing falls into it), and no code runs between.
/// The exit is where the `b` after the latch goes (the only way to that
/// `b`, which stays after the new branch) or the code after the latch.
/// The exit is entered with the flags the `ccmp` sets where it was
/// with the latch's: its code must not read them ([`flags_dead_at`]). The
/// loop is entered by a `b` over the guard, the only branch to its body:
/// it now goes to the next instruction and goes too. The loop runs one
/// instruction fewer per turn (`cmp` and two branches become a `ccmp`
/// and one), as many as before when it is left on the first test (the
/// `b` in for the `ccmp`), and the code is two instructions shorter. One
/// pass over the code. Returns the number of bytes removed.
fn fuse_ccmp_guards(ec: &mut EmitCtx, state: &mut Vec<u8>) -> u32 {
    const DROP: u8 = 1;
    const LATCH: u8 = 2;
    const KEEP: u8 = 3;
    let len = ec.code.len();
    let n = len / 4;
    if len % 4 != 0 {
        return 0;
    }
    let word = |code: &[u8], at: u32| u32::from_le_bytes(code[at as usize..at as usize + 4].try_into().unwrap());
    let is_bcond = |w: u32| w & 0xff00_0010 == 0x5400_0000 && w & 15 < 14;
    let is_b = |w: u32| w & 0xfc00_0000 == 0x1400_0000;
    // A conditional branch back: some latch?
    let any = ec.fixups.iter().any(|f| {
        matches!(f.kind, FixKind::B19 | FixKind::B19At)
            && f.at as usize + 8 <= len
            && is_bcond(word(&ec.code, f.at))
            && f.target(ec).is_some_and(|t| t < f.at)
    });
    if !any {
        return 0;
    }
    // The fixup of the branch at each word, and how many ways lead to
    // each word (2: two or more, or a landing pad).
    let mut fix_at: Vec<u32> = vec![NONE; n];
    let mut ways: Vec<u8> = vec![0; n + 1];
    for (q, f) in ec.fixups.iter().enumerate() {
        let Some(t) = f.target(ec) else { continue };
        if matches!(f.kind, FixKind::B19 | FixKind::B19At | FixKind::B14 | FixKind::B14At | FixKind::B26 | FixKind::B26At) {
            fix_at[f.at as usize / 4] = q as u32;
        }
        if t != NONE && (t as usize) < len {
            let w = &mut ways[t as usize / 4];
            *w = (*w + 1).min(2);
        }
    }
    for &(_, pad, _) in ec.call_sites.iter() {
        let t = ec.label_off[ec.forward[pad as usize] as usize];
        if t != NONE && (t as usize) < len {
            ways[t as usize / 4] = 2;
        }
    }
    // The offsets of the relocations (a `b` with one is a tail call).
    let mut relocs: Vec<u32> = ec.relocs.iter().filter(|r| r.kind == RelocKind::Arm64Call26).map(|r| r.offset).collect();
    relocs.sort_unstable();
    let follow = |p: u32| match *fix_at.get(p as usize / 4)? {
        NONE => relocs.binary_search(&p).is_ok().then_some(NONE),
        q => ec.fixups.get(q as usize)?.target(ec),
    };
    // Whether a `ret` leaves the function ([`calls_local_code`]).
    let ret_leaves = !calls_local_code(&ec.code, ec.raw_branch_reg, follow);
    state.clear();
    state.resize(n, 0);
    // (latch word, the fixup of its branch, where the loop body starts,
    // the new branch, the `ccmp`), and the fixups that go.
    let mut sites: Vec<(u32, u32, u32, u32, u32)> = Vec::new();
    let mut gone: Vec<u32> = Vec::new();
    for i in 0..ec.fixups.len() {
        let l = ec.fixups[i];
        if !matches!(l.kind, FixKind::B19 | FixKind::B19At) || l.at as usize + 8 > len {
            continue;
        }
        let (a, wl) = (l.at, word(&ec.code, l.at));
        let (ai, bi) = (a as usize / 4, a as usize / 4 + 1);
        if !is_bcond(wl) || state[ai] != 0 {
            continue;
        }
        // The loop's exit: where the `b` after the latch goes, or the
        // code after it.
        let xf = fix_at[bi];
        let jump = xf != NONE && is_b(word(&ec.code, a + 4)) && matches!(ec.fixups[xf as usize].kind, FixKind::B26 | FixKind::B26At);
        let exit = if jump {
            if ways[bi] != 0 || state[bi] != 0 {
                continue;
            }
            match ec.fixups[xf as usize].target(ec) {
                Some(t) => t,
                None => continue,
            }
        } else {
            a + 4
        };
        let Some(guard) = l.target(ec) else { continue };
        if exit == NONE || guard == NONE {
            continue;
        }
        // The guard: `cmp; b.cond exit`, before the loop body, which
        // reaches the latch.
        let body = guard as usize + 8;
        if guard % 4 != 0 || body > a as usize || exit as usize == body || exit == guard {
            continue;
        }
        let (gi, gbi) = (guard as usize / 4, guard as usize / 4 + 1);
        if ways[gi] != 1 || ways[gbi] != 0 || state[gi] != 0 || state[gbi] != 0 || !starts_run(&ec.code, guard) {
            continue;
        }
        let Some(cc) = ccmp_of(word(&ec.code, guard)) else { continue };
        let wg = word(&ec.code, guard + 4);
        let gf = fix_at[gbi];
        if !is_bcond(wg) || gf == NONE || ec.fixups[gf as usize].target(ec) != Some(exit) || !flags_dead_at(&ec.code, exit, ret_leaves, follow) {
            continue;
        }
        // The way into the loop: a `b` over the guard to the loop body,
        // the only branch there (not the `b` of a long conditional branch).
        // It goes, so that a loop left on its first test runs as many
        // instructions as before (the `ccmp` and the new branch for the
        // latch's branch and that `b`), and one fewer on each turn.
        if gi < 2 || state[gi - 1] != 0 || fix_at[gi - 1] == NONE || ways[body / 4] != 1 {
            continue;
        }
        let jf = fix_at[gi - 1];
        let j = ec.fixups[jf as usize];
        if !is_b(word(&ec.code, guard - 4)) || is_hop(word(&ec.code, guard - 8)) || !matches!(j.kind, FixKind::B26 | FixKind::B26At) || j.target(ec) != Some(body as u32) {
            continue;
        }
        let (c1, c2) = (wl & 15, wg & 15);
        sites.push((a, i as u32, body as u32, 0x5400_0000 | (c2 ^ 1), cc | c1 << 12 | NZCV_TRUE[c2 as usize]));
        state[ai] = LATCH;
        if jump {
            state[bi] = KEEP;
        }
        state[gi] = DROP;
        state[gbi] = DROP;
        state[gi - 1] = DROP;
        gone.extend([gf, jf]);
    }
    if sites.is_empty() {
        return 0;
    }
    sites.sort_unstable();
    // The new code, and where each word went (a dropped one: where the
    // next one went).
    let mut newpos: Vec<u32> = vec![0; n + 1];
    let mut out: Vec<u8> = Vec::with_capacity(len + 4 * sites.len());
    let mut next = 0;
    for i in 0..n {
        newpos[i] = out.len() as u32;
        match state[i] {
            DROP => {}
            LATCH => {
                let (_, _, _, br, cc) = sites[next];
                next += 1;
                out.extend_from_slice(&cc.to_le_bytes());
                out.extend_from_slice(&br.to_le_bytes());
            }
            _ => out.extend_from_slice(&ec.code[4 * i..4 * i + 4]),
        }
    }
    newpos[n] = out.len() as u32;
    // (A position past the end, as a block placed after the code that is
    // gone, moves with the end.)
    let map = |p: u32| match newpos.get(p as usize / 4) {
        Some(&q) => q + p % 4,
        None => p - len as u32 + newpos[n],
    };
    for l in ec.label_off.iter_mut() {
        if *l != NONE {
            *l = map(*l);
        }
    }
    for &g in gone.iter() {
        ec.fixups[g as usize].kind = FixKind::Gone;
    }
    for f in ec.fixups.iter_mut() {
        match &mut f.kind {
            FixKind::Gone => continue,
            FixKind::B26At | FixKind::B19At | FixKind::B14At => f.label = map(f.label),
            FixKind::Jt32 { base } | FixKind::Jt8 { base, .. } | FixKind::Jt16 { base, .. } => *base = map(*base),
            _ => {}
        }
        f.at = map(f.at);
    }
    // The latch's branch is now the new one, to the loop body.
    for &(a, i, body, _, _) in sites.iter() {
        let f = &mut ec.fixups[i as usize];
        f.at = map(a) + 4;
        f.label = map(body);
        f.kind = FixKind::B19At;
    }
    for r in ec.relocs.iter_mut() {
        r.offset = map(r.offset);
    }
    for f in ec.pool_fix.iter_mut() {
        f.0 = map(f.0);
    }
    ec.value_pool.shift_positions(map);
    for c in ec.call_sites.iter_mut() {
        if c.0 != NONE {
            c.0 = map(c.0);
        }
    }
    // (The row of a dropped word is the row of the word after it.)
    for l in ec.lines.iter_mut() {
        l.0 = map(l.0);
    }
    if let Some(stores) = &mut ec.debug_stores {
        stores.remap(|pc| *pc = map(*pc));
    }
    for pos in &mut ec.win_epilogues {
        *pos = map(*pos);
    }
    for d in ec.dead_ends.iter_mut() {
        *d = map(*d);
    }
    for b in ec.block_cold.iter_mut() {
        b.0 = map(b.0);
    }
    let removed = (len - out.len()) as u32;
    ec.code = out;
    removed
}

/// Pre-index accesses on the emitted code, for the pairs that only stand
/// next to each other now (the increment is the tail of a block, shared by
/// `merge_jump_tails`, that falls into the access):
///
/// ```text
///     add x9, x9, #32
///     ldr w11, [x9]          =>    ldr w11, [x9, #32]!
/// ```
/// when no branch, table or landing pad leads to the access itself.
/// Returns the number of bytes removed.
fn fuse_pre_index(ec: &mut EmitCtx, merges: &mut Vec<(u32, u32, u32, u32)>, state: &mut Vec<u8>) -> u32 {
    let word = |code: &[u8], at: usize| u32::from_le_bytes(code[at..at + 4].try_into().unwrap());
    merges.clear();
    let mut ready = false;
    let mut at = 0;
    while at + 8 <= ec.code.len() {
        let a = word(&ec.code, at);
        at += 4;
        // add / sub xN, xN, #k (64-bit, unshifted, no flags)
        if a & 0xbfc0_0000 != 0x9100_0000 {
            continue;
        }
        let (rn, k) = (a & 31, (a >> 10 & 0xfff) as i32);
        let k = if a & 0x4000_0000 == 0 { k } else { -k };
        if a >> 5 & 31 != rn || rn == 31 || k == 0 {
            continue;
        }
        let Some(w) = pre_index_word(word(&ec.code, at), rn, k) else { continue };
        if !ready {
            // 3: carries a fixup or a relocation (its immediate is not
            // final), 4: something leads here, 7: both.
            ready = true;
            state.clear();
            state.resize(ec.code.len() / 4, 0);
            for f in ec.fixups.iter() {
                if matches!(f.kind, FixKind::Gone) {
                    continue;
                }
                state[f.at as usize / 4] |= 3;
                let t = match f.kind {
                    FixKind::B26At | FixKind::B19At | FixKind::B14At => f.label,
                    _ => ec.label_off[ec.forward[f.label as usize] as usize],
                };
                if t != NONE && (t as usize) < ec.code.len() {
                    state[t as usize / 4] |= 4;
                }
            }
            for r in ec.relocs.iter() {
                state[r.offset as usize / 4] |= 3;
            }
            for &(_, pad, _) in ec.call_sites.iter() {
                let t = ec.label_off[ec.forward[pad as usize] as usize];
                if t != NONE && (t as usize) < ec.code.len() {
                    state[t as usize / 4] |= 4;
                }
            }
        }
        if state[at / 4 - 1] & 3 != 0 || state[at / 4] != 0 {
            continue;
        }
        ec.code[at..at + 4].copy_from_slice(&w.to_le_bytes());
        let p = at as u32 - 4;
        merges.push((p, p + 4, p, p));
        at += 4;
    }
    if merges.is_empty() {
        return 0;
    }
    for s in state.iter_mut() {
        *s = 0;
    }
    for m in merges.iter() {
        state[m.0 as usize / 4] = 1;
    }
    remove_code(ec, merges, state)
}

/// The access `w` at `[x<rn>]`, of one register or two, which also adds `k`
/// to its base first. An integer register it moves is not the base.
fn pre_index_word(w: u32, rn: u32, k: i32) -> Option<u32> {
    if w >> 5 & 31 != rn { return None; }
    let fpr = w & 1 << 26 != 0;
    let free = |r: u32| fpr || r & 31 != rn;
    // ldr / str rt, [xN] (unsigned offset 0), not a prefetch
    if w & 0x3b00_0000 == 0x3900_0000 && w >> 10 & 0xfff == 0 {
        return ((-256..256).contains(&k) && free(w) && (fpr || w & 0xffc0_0000 != 0xf980_0000))
            .then(|| enc_ldst_simm9(w & !0x003f_fc00, 0, 0, k) | 0xc00);
    }
    // ldp / stp rt, rt2, [xN] (signed offset 0)
    if w & 0x3bbf_8000 != 0x2900_0000 || !free(w) || !free(w >> 10) { return None; }
    let load = w & 1 << 22 != 0;
    let size = match (w >> 30, fpr) {
        (0, _) => 4,
        (1, true) => 8,
        (1, false) if load => 4, // ldpsw
        (2, false) => 8,
        (2, true) => 16,
        _ => return None,
    };
    pair_fits(i64::from(k), size).then(|| w | 1 << 23 | ((k / size as i32) as u32 & 0x7f) << 15)
}

/// Decodes an unsigned-scaled-offset `ldr` / `str` of 4, 8, or 16 bytes
/// (W/S/X/D/Q) into `(load, fp, log2, rt, rn, byte_offset)`.
fn decode_uimm_ldst(w: u32) -> Option<(bool, bool, u32, u32, u32, u32)> {
    if w & 0x3b00_0000 != 0x3900_0000 {
        return None;
    }
    let size_bits = w >> 30;
    let fp = (w >> 26) & 1 != 0;
    let opc = (w >> 22) & 3;
    let (load, log2) = match (fp, size_bits, opc) {
        (false, 2, 0) => (false, 2), // str w
        (false, 2, 1) => (true, 2),  // ldr w
        (false, 3, 0) => (false, 3), // str x
        (false, 3, 1) => (true, 3),  // ldr x
        (true, 2, 0) => (false, 2),  // str s
        (true, 2, 1) => (true, 2),   // ldr s
        (true, 3, 0) => (false, 3),  // str d
        (true, 3, 1) => (true, 3),   // ldr d
        (true, 0, 2) => (false, 4),  // str q
        (true, 0, 3) => (true, 4),   // ldr q
        _ => return None,
    };
    let rt = w & 31;
    let rn = (w >> 5) & 31;
    let off = ((w >> 10) & 0xfff) << log2;
    Some((load, fp, log2, rt, rn, off))
}

/// True if `w` is a store that could alias `[rn + lo, rn + hi)` (for
/// store-to-load forwarding safety when pairing two loads into `ldp`).
fn store_may_overlap(w: u32, rn: u32, lo: u32, hi: u32) -> bool {
    // Unsigned scaled offset store (`str` / `strb` / `strh`)
    if w & 0x3b00_0000 == 0x3900_0000 {
        let fp = (w >> 26) & 1 != 0;
        let opc = (w >> 22) & 3;
        let is_store = if fp && (w >> 30) == 0 { opc == 2 } else { opc == 0 };
        if !is_store {
            return false;
        }
        let s_rn = (w >> 5) & 31;
        if s_rn != rn {
            return false;
        }
        let log2 = if fp && (w >> 30) == 0 { 4 } else { w >> 30 };
        let s_lo = ((w >> 10) & 0xfff) << log2;
        let s_hi = s_lo + (1u32 << log2);
        return s_lo < hi && lo < s_hi;
    }
    // Pair store (`stp`, any addressing mode: signed, pre, post)
    if w & 0x3a40_0000 == 0x2800_0000 {
        let s_rn = (w >> 5) & 31;
        if s_rn != rn {
            return false;
        }
        let fp = (w >> 26) & 1 != 0;
        let opc = w >> 30;
        let log2 = match (opc, fp) {
            (0, _) => 2,
            (1, true) => 3,
            (2, false) => 3,
            (2, true) => 4,
            _ => return true,
        };
        let imm7 = (((w >> 15) & 0x7f) as i32) << 25 >> 25;
        let s_lo = imm7 << log2;
        let s_hi = s_lo + (2i32 << log2);
        return s_lo < hi as i32 && (lo as i32) < s_hi;
    }
    // Unscaled / pre / post / register-offset store (`stur`/`str` reg/wb)
    if w & 0x3b20_0000 == 0x3800_0000 {
        let fp = (w >> 26) & 1 != 0;
        let opc = (w >> 22) & 3;
        let is_store = if fp && (w >> 30) == 0 { opc == 2 } else { opc == 0 };
        return is_store && ((w >> 5) & 31) == rn;
    }
    // SIMD structure store (`st1`..`st4`) or store-release/exclusive/atomic
    if w & 0x0a00_0000 == 0x0800_0000 {
        // Loads have bit 22 == 1 in load-exclusive / load-acquire / ld1;
        // conservatively flag any remaining store-class encoding.
        return (w & (1 << 22)) == 0;
    }
    false
}

/// Pair adjacent unsigned-offset `ldr`+`ldr` -> `ldp` and `str`+`str` -> `stp`
/// on the emitted code (e.g. accesses across distinct stack slots laid out
/// adjacently, or an allocator spill/reload next to a stack-slot access).
/// Skips functions with `MInst::CompilerBarrier` (volatile/atomic) and
/// respects store-to-load forwarding by not fusing loads right after an
/// overlapping store to the same base register.
fn pair_adjacent_ldst(
    ec: &mut EmitCtx,
    merges: &mut Vec<(u32, u32, u32, u32)>,
    state: &mut Vec<u8>,
    preserve_lines: bool,
) -> u32 {
    if ec.has_barrier || ec.code.len() < 8 || ec.code.len() % 4 != 0 {
        return 0;
    }
    let word = |code: &[u8], at: usize| u32::from_le_bytes(code[at..at + 4].try_into().unwrap());
    let epi_bytes = 4 * ec.win_epilogue_words as u32;
    let in_win_epi = |at: u32| epi_bytes > 0 && ec.win_epilogues.iter().any(|&e| at >= e && at < e + epi_bytes);
    merges.clear();
    let mut ready = false;
    let mut at = 0usize;
    while at + 8 <= ec.code.len() {
        let w1 = word(&ec.code, at);
        let w2 = word(&ec.code, at + 4);
        let Some((load1, fp1, log2_1, rt1, rn1, off1)) = decode_uimm_ldst(w1) else {
            at += 4;
            continue;
        };
        let Some((load2, fp2, log2_2, rt2, rn2, off2)) = decode_uimm_ldst(w2) else {
            at += 8;
            continue;
        };
        let bytes = 1u32 << log2_1;
        if load1 != load2 || fp1 != fp2 || log2_1 != log2_2 || rn1 != rn2 {
            at += 4;
            continue;
        }
        let (lo, r1, r2) = if off1 + bytes == off2 {
            (off1, rt1, rt2)
        } else if off2 + bytes == off1 {
            (off2, rt2, rt1)
        } else {
            at += 4;
            continue;
        };
        if !pair_fits(i64::from(lo), i64::from(bytes)) {
            at += 4;
            continue;
        }
        if load1 {
            if r1 == r2 || (!fp1 && (r1 == 31 || r2 == 31)) {
                at += 4;
                continue;
            }
            // First load writing the base register changes the second load's address.
            if !fp1 && rt1 == rn1 && rn1 != 31 {
                at += 4;
                continue;
            }
        } else if bytes == 16 {
            // Avoid widening two 16-byte `str q` stores into a 32-byte `stp q`,
            // which stalls partial 16-byte `ldr q` store-to-load forwarding and
            // can split 64-byte cache lines.
            at += 4;
            continue;
        }
        if in_win_epi(at as u32) || in_win_epi(at as u32 + 4) {
            at += 4;
            continue;
        }
        if !ready {
            ready = true;
            state.clear();
            state.resize(ec.code.len() / 4, 0);
            if preserve_lines {
                // A line row may start a pair, but its PC cannot disappear
                // as the second word. Keep it distinct from branch targets.
                for &(pc, _) in &ec.lines {
                    if let Some(flags) = state.get_mut(pc as usize / 4) {
                        *flags |= 8;
                    }
                }
            }
            for f in ec.fixups.iter() {
                if matches!(f.kind, FixKind::Gone) {
                    continue;
                }
                state[f.at as usize / 4] |= 3;
                let t = match f.kind {
                    FixKind::B26At | FixKind::B19At | FixKind::B14At => f.label,
                    _ => ec.label_off[ec.forward[f.label as usize] as usize],
                };
                if t != NONE && (t as usize) < ec.code.len() {
                    state[t as usize / 4] |= 4;
                }
            }
            for r in ec.relocs.iter() {
                state[r.offset as usize / 4] |= 3;
            }
            for &(_, pad, _) in ec.call_sites.iter() {
                let t = ec.label_off[ec.forward[pad as usize] as usize];
                if t != NONE && (t as usize) < ec.code.len() {
                    state[t as usize / 4] |= 4;
                }
            }
        }
        if state[at / 4] & 3 != 0 || state[at / 4 + 1] != 0 {
            at += 4;
            continue;
        }
        // Store-to-load forwarding guard: do not widen `ldr+ldr` to `ldp`
        // right after a store to the same base whose range overlaps.
        if load1 {
            let mut stlf = false;
            let mut p = at;
            for _ in 0..8 {
                if p < 4 || state[p / 4] & 4 != 0 || starts_run(&ec.code, p as u32) {
                    break;
                }
                p -= 4;
                let wp = word(&ec.code, p);
                if wp & 0xfc00_0000 == 0x9400_0000 || wp & 0xffff_fc1f == 0xd63f_0000 {
                    break;
                }
                if store_may_overlap(wp, rn1, lo, lo + 2 * bytes) {
                    stlf = true;
                    break;
                }
            }
            if stlf {
                at += 4;
                continue;
            }
        }
        let paired = enc_pair(load1, fp1, log2_1, 2, r1, r2, rn1, lo as i32);
        ec.code[at..at + 4].copy_from_slice(&paired.to_le_bytes());
        let p = at as u32 + 4;
        merges.push((p, p + 4, p, p));
        at += 8;
    }
    if merges.is_empty() {
        return 0;
    }
    for s in state.iter_mut() {
        *s = 0;
    }
    for m in merges.iter() {
        state[m.0 as usize / 4] = 1;
    }
    remove_code(ec, merges, state)
}

/// Tail merging can make every entry of a jump table lead to the same
/// instruction. Keep any preceding bounds guard, but replace the table's
/// address/load/add/indirect-branch sequence with one direct branch.
fn fold_uniform_jump_tables(ec: &mut EmitCtx) -> u32 {
    let mut cuts = Vec::new();
    let mut branches = Vec::new();
    let mut k = 0;
    while k < ec.fixups.len() {
        let Some((base, width)) = ec.fixups[k].kind.table_entry() else { k += 1; continue };
        let first = k;
        let label = ec.fixups[k].label;
        let target = ec.label_off[ec.forward[label as usize] as usize];
        let mut same = target != NONE;
        while k < ec.fixups.len() && ec.fixups[k].kind.table_entry() == Some((base, width)) {
            same &= ec.label_off[ec.forward[ec.fixups[k].label as usize] as usize] == target;
            k += 1;
        }
        if !same || base < 16 { continue; }
        let end = align_up(ec.fixups[k - 1].at + width, 4);
        let start = base - 12;
        // The table and the three instructions following ADR have no
        // independently reachable labels. Be conservative if that changes.
        if ec.label_off.iter().any(|&p| start <= p && p < end) { continue; }
        let adr = base - 16;
        let w = u32::from_le_bytes(ec.code[adr as usize..adr as usize + 4].try_into().unwrap());
        if w != enc_adr(16, 16) { continue; }
        ec.code[adr as usize..adr as usize + 4].copy_from_slice(&enc_b(0).to_le_bytes());
        let src_block = ec.fixups[first].src_block;
        for fx in &mut ec.fixups[first..k] { fx.kind = FixKind::Gone; }
        branches.push(Fixup { at: adr, label, kind: FixKind::B26, src: NONE, src_block });
        cuts.push((start, end, start, start));
    }
    if cuts.is_empty() { return 0; }
    cuts.sort_unstable();
    let mut state = vec![0; ec.code.len() / 4];
    for &(start, end, _, _) in &cuts { state[start as usize / 4..end as usize / 4].fill(1); }
    ec.fixups.extend(branches);
    remove_code(ec, &cuts, &state);
    3 * cuts.len() as u32
}

/// Three to five in-range jump-table indices fit a compact bit-test decision
/// tree that never exceeds the dispatch and table bytes, removing an indirect
/// branch and inline table load. In hot non-leaf functions, only fold compact
/// trees (`<= 3` instructions) so hot multi-way indirect branches keep their
/// single-branch predictor behavior.
fn fold_small_jump_tables(ec: &mut EmitCtx, leaf: bool, num_insts: &mut u32) {
    use smallvec::SmallVec;

    let mut cuts = Vec::new();
    let mut branches = Vec::new();
    let mut entries = None;
    let mut k = 0;
    while k < ec.fixups.len() {
        let Some((base, width)) = ec.fixups[k].kind.table_entry() else { k += 1; continue };
        let first = k;
        while k < ec.fixups.len() && ec.fixups[k].kind.table_entry() == Some((base, width)) { k += 1; }
        let n = k - first;
        if !(3..=5).contains(&n) { continue; }
        let Some((idx, _)) = jump_table_index(&ec.code, base, width) else { continue };
        let table = &ec.fixups[first..k];
        let adr = base - 16;
        let end = align_up(base + n as u32 * width, 4);
        if table.iter().enumerate().any(|(i, fx)| fx.at != base + i as u32 * width) { continue; }
        let entries = entries.get_or_insert_with(|| {
            let mut incoming = ec.label_off.clone();
            incoming.extend(ec.fixups.iter().filter_map(|&f| f.target(ec)));
            incoming.sort_unstable();
            incoming
        });
        if entries.get(entries.partition_point(|&p| p <= adr)).is_some_and(|&p| p < end) { continue; }

        let targets: SmallVec<[u32; 5]> = table.iter().map(|&f| f.target(ec).unwrap()).collect();
        let mut code = SmallVec::<[(u32, u32, FixKind); 6]>::new();
        let test = |bit, set, t| (enc_tbz(set, idx, bit, 0), t, FixKind::B14At);
        if n == 3 {
            let (t0, t1, t2) = (targets[0], targets[1], targets[2]);
            if t0 == t1 {
                if t2 == end {
                    code.push(test(1, false, t0));
                } else {
                    code.push(test(1, true, t2));
                    if t0 != end {
                        code.push((enc_b(0), t0, FixKind::B26At));
                    }
                }
            } else {
                code.push(test(1, true, t2));
                if t1 == end {
                    code.push(test(0, false, t0));
                } else {
                    code.push(test(0, true, t1));
                    if t0 != end {
                        code.push((enc_b(0), t0, FixKind::B26At));
                    }
                }
            }
        } else {
            if n == 5 { code.push(test(2, true, targets[4])); }
            let swap = targets[..2].contains(&end);
            let (first_pair, last_pair) = if swap { (2, 0) } else { (0, 2) };
            let (f0, f1) = (targets[first_pair], targets[first_pair + 1]);
            let split = code.len();
            code.push(test(1, !swap, end));
            if f0 == f1 {
                code.push((enc_b(0), f0, FixKind::B26At));
            } else {
                code.push(test(0, true, f1));
                code.push((enc_b(0), f0, FixKind::B26At));
            }
            let last_pair_start = code.len();
            let (even, odd) = (targets[last_pair], targets[last_pair + 1]);
            if even == odd {
                if even != end {
                    code.push((enc_b(0), even, FixKind::B26At));
                }
            } else if odd == end {
                code.push(test(0, false, even));
            } else {
                code.push(test(0, true, odd));
                if even != end { code.push((enc_b(0), even, FixKind::B26At)); }
            }
            // If the last pair emits nothing, target the original table end
            // so the branch follows the next block through code compaction.
            if last_pair_start < code.len() {
                code[split].1 = adr + 4 * last_pair_start as u32;
            }
        }
        let is_cold = {
            let b = ec.block_cold.partition_point(|x| x.0 <= adr);
            b > 0 && ec.block_cold[b - 1].1 & BLK_COLD != 0
        };
        if !leaf && !is_cold && code.len() > 3 { continue; }
        let start = adr + 4 * code.len() as u32;
        if start > end { continue; }
        let fits = code.iter().enumerate().all(|(i, &(w, target, _))| {
            target != NONE && patch_branch(w, i64::from(target) - i64::from(adr + 4 * i as u32)).is_some()
        });
        if !fits { continue; }
        let src_block = ec.fixups[first].src_block;
        for fx in &mut ec.fixups[first..k] { fx.kind = FixKind::Gone; }
        for (i, &(w, label, kind)) in code.iter().enumerate() {
            let at = adr + 4 * i as u32;
            ec.code[at as usize..at as usize + 4].copy_from_slice(&w.to_le_bytes());
            branches.push(Fixup { at, label, kind, src: NONE, src_block });
        }
        *num_insts = (*num_insts as i64 + code.len() as i64 - 4) as u32;
        if start < end { cuts.push((start, end, start, start)); }
    }
    ec.fixups.extend(branches);
    if cuts.is_empty() { return; }
    cuts.sort_unstable();
    let mut state = vec![0; ec.code.len() / 4];
    for &(start, end, _, _) in &cuts { state[start as usize / 4..end as usize / 4].fill(1); }
    remove_code(ec, &cuts, &state);
}

/// Remove zero-distance unconditional branches (`b +4`) exposed after
/// post-emission jump-table folding passes delete intervening code.
fn remove_fallthrough_jumps(ec: &mut EmitCtx) -> u32 {
    let mut cuts = Vec::new();
    for i in 0..ec.fixups.len() {
        let fx = ec.fixups[i];
        if !matches!(fx.kind, FixKind::B26 | FixKind::B26At) || word_at(&ec.code, fx.at) != Some(enc_b(0)) {
            continue;
        }
        if fx.target(ec) != Some(fx.at + 4) {
            continue;
        }
        if fx.at >= 4 && is_hop(word_at(&ec.code, fx.at - 4).unwrap()) {
            continue;
        }
        ec.fixups[i].kind = FixKind::Gone;
        cuts.push((fx.at, fx.at + 4, fx.at, fx.at));
    }
    if cuts.is_empty() {
        return 0;
    }
    cuts.sort_unstable();
    let mut state = vec![0; ec.code.len() / 4];
    for &(at, _, _, _) in &cuts {
        state[at as usize / 4] = 1;
    }
    remove_code(ec, &cuts, &state) / 4
}

/// Two out-of-line paths can share a bare return and a cleanup loop.
/// Put the loop first so both paths end in an unconditional jump to the
/// return, which fold_leaf_returns turns into a RET. Otherwise the first
/// path falls into the loop and takes a branch just to return.
fn place_leaf_cleanup(f: &Function, lc: &LowerCtx, forward: &[u32], edits: &[Edit], live: &mut [usize]) {
    let [.., r, a, b] = *live else { return };
    if a == 0 || lc.pgo_entry_count.is_some() || !lc.pgo_ids.is_empty()
        || !lc.jt_targets.is_empty() || f.opt_size.level() != 0 || !f.sig.returns.is_empty()
    {
        return;
    }
    let ret = &lc.mblocks[r];
    if ret.end != ret.start + 1 || !matches!(lc.insts[ret.start as usize], MInst::Ret { .. })
        || edits.iter().any(|e| e.gap == ret.start)
    {
        return;
    }
    let tail = lc.mblocks[b].id;
    let cleanup = |i: usize| {
        let mb = &lc.mblocks[i];
        let Some(&block) = lc.order.get(mb.id as usize) else { return false };
        if !f.blocks[block.index()].aside || f.blocks[block.index()].cold || mb.start == mb.end {
            return false;
        }
        let MInst::CondBr { taken, not_taken, .. } = lc.insts[mb.end as usize - 1] else { return false };
        let pair = (forward[taken as usize], forward[not_taken as usize]);
        pair == (tail, ret.id) || pair == (ret.id, tail)
    };
    if cleanup(a) && cleanup(b) {
        live.swap(live.len() - 2, live.len() - 1);
    }
}

/// A direct jump to a bare RET can itself return in a frameless function.
/// Keep any RET that other paths can still reach.
fn fold_leaf_returns(ec: &mut EmitCtx) -> u32 {
    let mut targets = Vec::new();
    for i in 0..ec.fixups.len() {
        let fx = ec.fixups[i];
        if !matches!(fx.kind, FixKind::B26 | FixKind::B26At) || word_at(&ec.code, fx.at) != Some(enc_b(0)) {
            continue;
        }
        let target = fx.target(ec).unwrap();
        if word_at(&ec.code, target) != Some(RET) { continue; }
        ec.code[fx.at as usize..fx.at as usize + 4].copy_from_slice(&RET.to_le_bytes());
        ec.fixups[i].kind = FixKind::Gone;
        targets.push(target);
    }
    if targets.is_empty() { return 0; }
    targets.sort_unstable();
    targets.dedup();
    let mut incoming: Vec<_> = ec.fixups.iter().filter_map(|&f| f.target(ec)).collect();
    incoming.extend(ec.call_sites.iter().map(|&(_, pad, _)| ec.label_off[ec.forward[pad as usize] as usize]));
    incoming.extend(ec.relocs.iter().map(|r| r.offset));
    incoming.sort_unstable();
    let cuts: Vec<_> = targets.into_iter().filter(|&at| {
        starts_run(&ec.code, at)
            // A long conditional branch still skips its now-replaced B.
            && (at < 8 || !is_hop(word_at(&ec.code, at - 8).unwrap()))
            && incoming.binary_search(&at).is_err()
    }).map(|at| (at, at + 4, at, at)).collect();
    if cuts.is_empty() { return 0; }
    let mut state = vec![0; ec.code.len() / 4];
    for &(at, _, _, _) in &cuts { state[at as usize / 4] = 1; }
    remove_code(ec, &cuts, &state);
    cuts.len() as u32
}

/// True when IR block `ir_block` lies inside natural loop `target_loop`
/// (including nested inner loops).
fn block_in_loop(lc: &LowerCtx, ir_block: u32, target_loop: u32) -> bool {
    if ir_block == NONE || target_loop == NONE {
        return false;
    }
    let mut l = lc.loop_of.get(ir_block as usize).copied().unwrap_or(NONE);
    while l != NONE {
        if l == target_loop {
            return true;
        }
        l = lc.loop_parent.get(l as usize).copied().unwrap_or(NONE);
    }
    false
}

/// Alignment of a function with a call-free aligned loop longer than the
/// alignment it got (see [`finish`]).
const FN_LOOP_ALIGN: u32 = 64;

/// Aligns genuine non-cold loop headers by inserting AArch64 `nop`
/// (`0xd503201f`) padding after post-emission optimizations and before final
/// fixup patching: tight call-free inner loops (`<= 32 B`) to 32 bytes, and
/// other non-cold loops to 16 bytes, only when every `B14`, `B19`, `B26`,
/// `Jt8`, `Jt16`, literal-pool `ldr`, and value-pool `adr` remains strictly
/// within range. Returns `(fn_align, added_nops)`: the alignment the
/// function needs for its loops ([`FN_LOOP_ALIGN`] when a call-free aligned
/// loop is longer than the alignment it got, the largest loop alignment
/// otherwise; 0 without aligned loops).
fn align_loops(lc: &LowerCtx, ec: &mut EmitCtx, min_off: u32) -> (u32, u32) {
    if lc.loop_parent.is_empty() || ec.code.len() % 4 != 0 || lc.pgo_entry_count == Some(0) {
        return (0, 0);
    }
    let pgo_hot_loop = |loop_id: u32| -> bool {
        let Some(entry_cnt) = lc.pgo_entry_count else {
            return true;
        };
        if lc.loop_pgo.is_empty() {
            return entry_cnt > 0;
        }
        let hdr_cnt = lc.loop_pgo.get(loop_id as usize).copied().unwrap_or(0);
        hdr_cnt >= 16 || (hdr_cnt >= 4 && hdr_cnt >= entry_cnt.saturating_mul(2))
    };
    let code_len = ec.code.len() as u32;
    let mut has_child = vec![false; lc.loop_parent.len()];
    for &p in &lc.loop_parent {
        if p != NONE && (p as usize) < has_child.len() {
            has_child[p as usize] = true;
        }
    }
    let mut hdr_by_off: Vec<(u32, u32)> = Vec::new();
    for (id, &loop_id) in ec.loop_header_of.iter().enumerate() {
        if loop_id == NONE {
            continue;
        }
        let off = ec.label_off.get(id).copied().unwrap_or(NONE);
        if off != NONE && off >= min_off && off < code_len && off % 4 == 0 {
            hdr_by_off.push((off, loop_id));
        }
    }
    if hdr_by_off.is_empty() {
        return (0, 0);
    }
    hdr_by_off.sort_unstable();
    hdr_by_off.dedup();

    let is_cold = |at: u32| {
        let b = ec.block_cold.partition_point(|x| x.0 <= at);
        b > 0 && ec.block_cold[b - 1].1 & BLK_COLD != 0
    };
    let epi_bytes = 4 * ec.win_epilogue_words as u32;
    let safe_pos = |pos: u32| -> bool {
        if pos < min_off || pos >= code_len || pos % 4 != 0 || is_cold(pos) {
            return false;
        }
        if pos >= 4 && is_hop(word_at(&ec.code, pos - 4).unwrap()) {
            return false;
        }
        if epi_bytes > 0 && ec.win_epilogues.iter().any(|&e| e < pos && pos < e + epi_bytes) {
            return false;
        }
        true
    };

    let is_dead_pad = |pos: u32| -> bool {
        if pos < 4 {
            return false;
        }
        let Some(prev) = word_at(&ec.code, pos - 4) else {
            return false;
        };
        let is_uncond = prev & 0xfc00_0000 == 0x1400_0000 // b
            || prev & 0xffff_fc1f == 0xd65f_0000 // ret
            || prev & 0xffff_fc1f == 0xd61f_0000; // br
        is_uncond && !(pos >= 8 && word_at(&ec.code, pos - 8).is_some_and(is_hop))
    };

    let mut raw_headers: Vec<(u32, u32, u32)> = Vec::new();
    let mut superseded: Vec<u32> = Vec::new();
    for fx in &ec.fixups {
        if !matches!(fx.kind, FixKind::B26 | FixKind::B26At | FixKind::B19 | FixKind::B19At | FixKind::B14 | FixKind::B14At)
            || fx.src_block == NONE
        {
            continue;
        }
        let Some(target) = fx.target(ec) else { continue };
        if target == NONE || target < min_off || target % 4 != 0 || fx.at < target {
            continue;
        }
        let matched = match fx.kind {
            FixKind::B26 | FixKind::B19 | FixKind::B14 => {
                let lbl = ec.forward[fx.label as usize];
                let loop_id = ec.loop_header_of.get(lbl as usize).copied().unwrap_or(NONE);
                (loop_id != NONE && block_in_loop(lc, fx.src_block, loop_id)).then_some((target, loop_id))
            }
            FixKind::B26At | FixKind::B19At | FixKind::B14At => {
                let lo = hdr_by_off.partition_point(|&(off, _)| off < target);
                if let Some(&(_, loop_id)) = hdr_by_off[lo..]
                    .iter()
                    .take_while(|&&(off, _)| off == target)
                    .find(|&&(_, lid)| block_in_loop(lc, fx.src_block, lid))
                {
                    Some((target, loop_id))
                } else if matches!(fx.kind, FixKind::B26At) {
                    // `merge_jump_tails` may hoist a preheader tail immediately
                    // before the loop header and redirect the backedge there.
                    // Never insert NOPs between that tail and the header; align
                    // the tail start instead.
                    hdr_by_off[lo..]
                        .iter()
                        .take_while(|&&(h_off, _)| h_off <= target.saturating_add(128))
                        .find(|&&(h_off, lid)| {
                            block_in_loop(lc, fx.src_block, lid)
                                && (target + 4..=h_off).step_by(4).all(|p| !starts_run(&ec.code, p))
                        })
                        .map(|&(h_off, lid)| {
                            superseded.push(h_off);
                            (target, lid)
                        })
                } else {
                    None
                }
            }
            _ => None,
        };
        if let Some((cand, loop_id)) = matched && pgo_hot_loop(loop_id) {
            // Avoid executing alignment NOPs on entry to low-trip loops.
            // Keep padding after unconditional transfers, where it is free.
            if lc.few_backedges.get(loop_id as usize) == Some(&true) && !is_dead_pad(cand) {
                continue;
            }
            raw_headers.push((cand, fx.at + 4, loop_id));
        }
    }
    if raw_headers.is_empty() {
        return (0, 0);
    }
    superseded.sort_unstable();
    superseded.dedup();
    raw_headers.retain(|&(t, _, _)| superseded.binary_search(&t).is_err() && safe_pos(t));
    if raw_headers.is_empty() {
        return (0, 0);
    }
    raw_headers.sort_unstable_by_key(|&(t, _, _)| t);
    let mut merged: Vec<(u32, u32, bool)> = Vec::with_capacity(raw_headers.len());
    // Per merged header: one of its loops makes no call.
    let mut call_free: Vec<bool> = Vec::with_capacity(raw_headers.len());
    for (t, end, loop_id) in raw_headers {
        let no_call = !lc.loop_has_call.get(loop_id as usize).copied().unwrap_or(false);
        let tight = !has_child[loop_id as usize] && no_call;
        if let Some(last) = merged.last_mut() && last.0 == t {
            last.1 = last.1.max(end);
            last.2 &= tight;
            *call_free.last_mut().unwrap() |= no_call;
        } else {
            merged.push((t, end, tight));
            call_free.push(no_call);
        }
    }

    // Collect every range-limited reference that spans at least one candidate
    // header. If any fixup or pool reference is already out of range, skip
    // alignment on this try and let `finish` widen/retry cleanly.
    struct RangeSpan {
        c0: u32,
        c1: u32,
        slack: u32,
    }
    let mut spans: Vec<RangeSpan> = Vec::new();
    let push_signed_span = |spans: &mut Vec<RangeSpan>, from: u32, tgt: u32, range: i64| -> bool {
        let orig = i64::from(tgt) - i64::from(from);
        if !(-range..range).contains(&orig) {
            return false;
        }
        let lo = from.min(tgt);
        let hi = from.max(tgt);
        let c0 = merged.partition_point(|&(p, _, _)| p <= lo);
        let c1 = merged.partition_point(|&(p, _, _)| p <= hi);
        if c0 < c1 {
            let slack = if tgt >= from { (range - 4) - orig } else { range + orig };
            spans.push(RangeSpan { c0: c0 as u32, c1: c1 as u32, slack: slack.max(0) as u32 });
        }
        true
    };
    for fx in &ec.fixups {
        let Some(tgt) = fx.target(ec) else { continue };
        if tgt == NONE {
            continue;
        }
        match fx.kind {
            FixKind::B14 | FixKind::B14At => {
                if !push_signed_span(&mut spans, fx.at, tgt, 1 << 15) {
                    return (0, 0);
                }
            }
            FixKind::B19 | FixKind::B19At => {
                if !push_signed_span(&mut spans, fx.at, tgt, 1 << 20) {
                    return (0, 0);
                }
            }
            FixKind::B26 | FixKind::B26At => {
                if !push_signed_span(&mut spans, fx.at, tgt, 1 << 27) {
                    return (0, 0);
                }
            }
            FixKind::Jt8 { base, .. } => {
                let d = i64::from(tgt) - i64::from(base);
                if d & 3 != 0 || !(0..1024).contains(&d) {
                    return (0, 0);
                }
                let c0 = merged.partition_point(|&(p, _, _)| p <= base);
                let c1 = merged.partition_point(|&(p, _, _)| p <= tgt);
                if c0 < c1 {
                    spans.push(RangeSpan { c0: c0 as u32, c1: c1 as u32, slack: (1020 - d) as u32 });
                }
            }
            FixKind::Jt16 { base, .. } => {
                let d = i64::from(tgt) - i64::from(base);
                if d & 3 != 0 || !push_signed_span(&mut spans, base, tgt, 1 << 17) {
                    return (0, 0);
                }
            }
            FixKind::Jt32 { .. } | FixKind::Gone => {}
        }
    }

    let mut pool_pad = 0u32;
    let mut pool_bytes = 0u32;
    if !ec.pool.is_empty() {
        let pool_align = ec.pool.iter().map(|c| c.size).max().unwrap_or(4);
        pool_pad = pool_align.saturating_sub(4);
        let mut rel_off = vec![0u32; ec.pool.len()];
        let mut off = 0u32;
        for sz in [16, 8, 4] {
            for (i, c) in ec.pool.iter().enumerate() {
                if c.size == sz {
                    rel_off[i] = off;
                    off += sz;
                }
            }
        }
        pool_bytes = off;
        let max_disp = (1i64 << 20) - 4;
        for &(at, idx) in &ec.pool_fix {
            let worst_tgt = i64::from(code_len) + i64::from(pool_pad) + i64::from(rel_off[idx as usize]);
            let orig = worst_tgt - i64::from(at);
            if orig > max_disp {
                return (0, 0);
            }
            let c0 = merged.partition_point(|&(p, _, _)| p <= at);
            if c0 < merged.len() {
                spans.push(RangeSpan { c0: c0 as u32, c1: merged.len() as u32, slack: (max_disp - orig) as u32 });
            }
        }
    }
    if !ec.value_pool.is_empty() {
        let vp_pad = ec.value_pool.align().saturating_sub(4);
        let base_after_pool = i64::from(code_len) + i64::from(pool_pad) + i64::from(pool_bytes) + i64::from(vp_pad);
        let max_disp = (1i64 << 20) - 4;
        for &(at, offset) in ec.value_pool.refs() {
            let orig = base_after_pool + i64::from(offset) - i64::from(at);
            if orig > max_disp {
                return (0, 0);
            }
            let c0 = merged.partition_point(|&(p, _, _)| p <= at);
            if c0 < merged.len() {
                spans.push(RangeSpan { c0: c0 as u32, c1: merged.len() as u32, slack: (max_disp - orig) as u32 });
            }
        }
    }

    let n = merged.len();
    let dead_pad: Vec<bool> = merged.iter().map(|&(t, _, _)| is_dead_pad(t)).collect();
    let mut want: Vec<u32> = merged
        .iter()
        .enumerate()
        .map(|(i, &(t, end, tight))| {
            let has_code_call = || {
                (t..end).step_by(4).any(|p| {
                    word_at(&ec.code, p).is_some_and(|w| w & 0xfc00_0000 == 0x9400_0000 || w & 0xffff_fc1f == 0xd63f_0000)
                })
            };
            if (tight && end - t <= 32 && !has_code_call()) || (call_free[i] && dead_pad[i] && !has_code_call()) {
                32
            } else {
                16
            }
        })
        .collect();
    let mut pads = vec![0u32; n];
    let mut eff_want = vec![0u32; n];
    let mut prefix = vec![0u32; n + 1];
    let mut downgraded = vec![false; n];
    let mut iter = 0u32;
    loop {
        let mut total = 0u32;
        prefix[0] = 0;
        for i in 0..n {
            let mut w = want[i];
            let t = merged[i].0 + total;
            let mut pad = if w == 0 || t == 0 {
                0
            } else {
                (w - (t & (w - 1))) & (w - 1)
            };
            // Cap executed fallthrough NOP padding at 12 B (3 NOPs) like LLVM's
            // max-bytes: if 32 B alignment would emit >3 executed NOPs, fall
            // back to 16 B (<= 12 B). Padding after an unconditional barrier
            // (`b`/`br`/`ret`) is never executed, so allow up to 28 B there.
            if w == 32 && !dead_pad[i] && pad > 12 {
                w = 16;
                pad = (16 - (t & 15)) & 15;
            }
            eff_want[i] = w;
            pads[i] = pad;
            total += pad;
            prefix[i + 1] = total;
        }
        let mut changed = false;
        downgraded.fill(false);
        for span in &spans {
            let (c0, c1) = (span.c0 as usize, span.c1 as usize);
            let extra = prefix[c1] - prefix[c0];
            if extra <= span.slack {
                continue;
            }
            if iter >= 32 {
                for s in &spans {
                    for w in &mut want[s.c0 as usize..s.c1 as usize] {
                        if *w != 0 {
                            *w = 0;
                            changed = true;
                        }
                    }
                }
                break;
            }
            if iter >= 16 {
                for c in c0..c1 {
                    if pads[c] > 0 && want[c] != 0 {
                        want[c] = 0;
                        changed = true;
                    }
                }
                continue;
            }
            if (c0..c1).any(|c| downgraded[c]) {
                continue;
            }
            if let Some(best) = (c0..c1).filter(|&c| pads[c] > 0 && want[c] > 0).max_by_key(|&c| (pads[c], want[c])) {
                want[best] = if want[best] == 32 { 16 } else { 0 };
                downgraded[best] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
        iter += 1;
    }

    let total = prefix[n];
    let final_len = ec.code.len() + total as usize;
    let mut max_align = 0u32;
    let mut line = false;
    let mut positions: Vec<u32> = Vec::new();
    let mut cum: Vec<u32> = Vec::new();
    for i in 0..n {
        let w = eff_want[i];
        if w != 0 {
            let eff = if merged[i].0 == 0 && final_len <= 16 { w.min(16) } else { w };
            max_align = max_align.max(eff);
            // Where the loop falls in the 64-byte fetch lines depends on
            // where the function starts, unless it makes calls (their cost
            // hides the phase) or it fits in the block it is aligned to.
            line |= call_free[i] && merged[i].1 - merged[i].0 > eff;
        }
        if pads[i] > 0 {
            positions.push(merged[i].0);
            cum.push(prefix[i + 1]);
        }
    }
    if line {
        max_align = FN_LOOP_ALIGN;
    }
    if total == 0 {
        return (max_align, 0);
    }

    let shift = |p: u32| -> u32 {
        let k = positions.partition_point(|&pos| pos <= p);
        if k > 0 { p + cum[k - 1] } else { p }
    };
    let map = |x: &mut u32| {
        if *x != NONE {
            *x = shift(*x);
        }
    };
    for l in ec.label_off.iter_mut() {
        map(l);
    }
    for fx in ec.fixups.iter_mut() {
        match &mut fx.kind {
            FixKind::Gone => continue,
            FixKind::B26At | FixKind::B19At | FixKind::B14At => map(&mut fx.label),
            FixKind::Jt32 { base } | FixKind::Jt8 { base, .. } | FixKind::Jt16 { base, .. } => map(base),
            _ => {}
        }
        map(&mut fx.at);
    }
    for r in ec.relocs.iter_mut() {
        map(&mut r.offset);
    }
    for f in ec.pool_fix.iter_mut() {
        map(&mut f.0);
    }
    ec.value_pool.shift_positions(shift);
    for c in ec.call_sites.iter_mut() {
        map(&mut c.0);
    }
    for l in ec.lines.iter_mut() {
        map(&mut l.0);
    }
    if let Some(stores) = &mut ec.debug_stores {
        stores.remap(map);
    }
    for pos in &mut ec.win_epilogues {
        map(pos);
    }
    for d in ec.dead_ends.iter_mut() {
        if *d != NONE && *d >= 4 {
            let mut prev = *d - 4;
            map(&mut prev);
            *d = prev + 4;
        } else {
            map(d);
        }
    }
    for b in ec.block_cold.iter_mut() {
        map(&mut b.0);
    }

    // Rebuild `ec.code` once in place from back to front (words only move up).
    let old_len = ec.code.len();
    ec.code.resize(old_len + total as usize, 0);
    let mut read_end = old_len;
    let mut write_end = old_len + total as usize;
    let nop = NOP.to_le_bytes();
    for k in (0..positions.len()).rev() {
        let pos = positions[k] as usize;
        let pad = (cum[k] - if k == 0 { 0 } else { cum[k - 1] }) as usize;
        let chunk = read_end - pos;
        write_end -= chunk;
        ec.code.copy_within(pos..read_end, write_end);
        write_end -= pad;
        for slot in ec.code[write_end..write_end + pad].as_chunks_mut::<4>().0 {
            slot.copy_from_slice(&nop);
        }
        read_end = pos;
    }
    debug_assert_eq!(write_end, read_end);
    (max_align, total / 4)
}

/// Removes the code of `merges` (by position: start and end of the removed
/// words, end of the tail whose labels move, end of its copy), the words
/// `state` marks 1, and moves every recorded position. Returns the number
/// of bytes removed.
fn remove_code(ec: &mut EmitCtx, merges: &[(u32, u32, u32, u32)], state: &[u8]) -> u32 {
    let mut removed = 0;
    if !merges.is_empty() {
        // Bytes removed before each merge.
        let mut before: Vec<u32> = Vec::with_capacity(merges.len() + 1);
        for m in merges.iter() {
            before.push(removed);
            removed += m.1 - m.0;
        }
        before.push(removed);
        // New offset of a position that stays.
        let shift = |p: u32| p - before[merges.partition_point(|m| m.1 <= p)];
        // New offset of a branch target: inside a removed tail, the same
        // place in the copy.
        let target = |p: u32| match merges.get(merges.partition_point(|m| m.1 <= p)) {
            Some(m) if m.0 <= p && p < m.2 => shift(m.3 - (m.2 - p)),
            _ => shift(p),
        };
        for l in ec.label_off.iter_mut() {
            if *l != NONE {
                *l = target(*l);
            }
        }
        for f in ec.fixups.iter_mut() {
            match &mut f.kind {
                FixKind::Gone => continue,
                FixKind::B26At | FixKind::B19At | FixKind::B14At => f.label = target(f.label),
                FixKind::Jt32 { base } | FixKind::Jt8 { base, .. } | FixKind::Jt16 { base, .. } => *base = shift(*base),
                _ => {}
            }
            f.at = shift(f.at);
        }
        for r in ec.relocs.iter_mut() {
            r.offset = shift(r.offset);
        }
        for f in ec.pool_fix.iter_mut() {
            f.0 = shift(f.0);
        }
        ec.value_pool.shift_positions(shift);
        for c in ec.call_sites.iter_mut() {
            if c.0 != NONE {
                c.0 = shift(c.0);
            }
        }
        // A line-table row of removed code goes with it: `shift` would leave
        // it past the code that now ends there (a removed tail at the end
        // of the function: past the end of the function).
        ec.lines.retain(|l| merges.get(merges.partition_point(|m| m.1 <= l.0)).is_none_or(|m| l.0 < m.0));
        for l in ec.lines.iter_mut() {
            l.0 = shift(l.0);
        }
        if let Some(stores) = &mut ec.debug_stores {
            // A deleted tail can be shared with another path. Do not
            // claim an entry-block location in that copy.
            stores.truncate(merges[0].0);
        }
        for pos in &mut ec.win_epilogues {
            *pos = shift(*pos);
        }
        // A dead end whose call went away is none: the code after it now
        // follows whatever stood before the removed words.
        ec.dead_ends.retain(|&d| merges.get(merges.partition_point(|m| m.1 < d)).is_none_or(|m| m.0 >= d));
        for d in ec.dead_ends.iter_mut() {
            *d = shift(*d);
        }
        for b in ec.block_cold.iter_mut() {
            let k = merges.partition_point(|m| m.1 <= b.0);
            b.0 = match merges.get(k) {
                Some(m) if m.0 <= b.0 => m.0 - before[k],
                _ => b.0 - before[k],
            };
        }
        let mut to = 0;
        for (i, &word_state) in state.iter().enumerate() {
            if word_state != 1 {
                if to != i {
                    ec.code.copy_within(4 * i..4 * i + 4, 4 * to);
                }
                to += 1;
            }
        }
        ec.code.truncate(4 * to);
    }
    removed
}

/// Side-effect-free instructions whose only effect is their single register def,
/// returning the defined `VReg` if virtual.
#[inline]
fn pure_def_vreg(mi: &MInst) -> Option<forge_codegen::VReg> {
    let s = |op: AluOp| !matches!(op, AluOp::Adds | AluOp::Subs | AluOp::Ands | AluOp::Bics);
    let rd = match *mi {
        MInst::AluRRR { op, rd, .. }
        | MInst::AluRRRShift { op, rd, .. }
        | MInst::AluRRRExt { op, rd, .. }
        | MInst::AluRRImm12 { op, rd, .. }
        | MInst::AluRRImmLogic { op, rd, .. }
            if s(op) =>
        {
            rd
        }
        MInst::AluRRRR { rd, .. }
        | MInst::BitRR { rd, .. }
        | MInst::Bfm { rd, .. }
        | MInst::BfmInsert { rd, .. }
        | MInst::Extr { rd, .. }
        | MInst::LoadConst { rd, .. }
        | MInst::Mov { rd, .. }
        | MInst::CSel { rd, .. }
        | MInst::FpuRR { rd, .. }
        | MInst::FpuRRR { rd, .. }
        | MInst::FMov { rd, .. }
        | MInst::VMov { rd, .. }
        | MInst::VecFromHalves { rd, .. }
        | MInst::VecGetHi { rd, .. }
        | MInst::FpuLoadConst { rd, .. }
        | MInst::MovToFpu { rd, .. }
        | MInst::MovFromFpu { rd, .. }
        | MInst::IntToFpu { rd, .. }
        | MInst::FpuToInt { rd, .. }
        | MInst::FCopysign { rd, .. }
        | MInst::VecCnt { rd, .. }
        | MInst::VecAddv { rd, .. }
        | MInst::VecRRR { rd, .. }
        | MInst::VecRR { rd, .. }
        | MInst::VecReduce { rd, .. }
        | MInst::VecShiftImm { rd, .. }
        | MInst::VecShiftAccum { rd, .. }
        | MInst::VecLogicImm { rd, .. }
        | MInst::VecExt { rd, .. }
        | MInst::VecDupGpr { rd, .. }
        | MInst::VecDupElem { rd, .. }
        | MInst::VecFmulElem { rd, .. }
        | MInst::VecMulElem { rd, .. }
        | MInst::VecUmov { rd, .. }
        | MInst::VecInsGpr { rd, .. }
        | MInst::VecInsElem { rd, .. }
        | MInst::VecBsl { rd, .. }
        | MInst::VecTbl2 { rd, .. }
        | MInst::VecMla { rd, .. }
        | MInst::VecMull { rd, .. }
        | MInst::VecAccum { rd, .. }
        | MInst::VecDotMmla { rd, .. }
        | MInst::VecCrypto { rd, .. }
        | MInst::VecEorMul { rd, .. }
        | MInst::VecLoadConst { rd, .. }
        | MInst::VecLane0 { rd, .. }
        | MInst::StackAddr { rd, .. }
        | MInst::SymbolAddr { rd, .. } => rd,
        _ => return None,
    };
    rd.as_vreg()
}

/// Branch on the high bits of the original input to
/// `lsr dst, src, #k; cmp dst, #(1 << m); b.lo/b.hs`.
/// With one use, DCE drops the shift, leaving a TST and a branch.
/// For a live loop-carried shift, compute `src >> (k + m)` in parallel
/// with `src >> k` and branch directly on the former with CBZ/CBNZ.
/// Returns whether another DCE pass is needed.
fn fold_lsr_pow2_cmp(lc: &mut LowerCtx, uses: &mut Vec<u32>) -> bool {
    if uses.len() != lc.vreg_class.len() {
        return false;
    }
    let mut changed = false;
    for mb in &lc.mblocks {
        if mb.end - mb.start < 3 {
            continue;
        }
        let br_idx = mb.end as usize - 1;
        let cmp_idx = mb.end as usize - 2;
        let lsr_idx = mb.end as usize - 3;
        let MInst::CondBr { kind: CondBrKind::Cond(cc @ (Cond::Lo | Cond::Hs)), taken, not_taken } = lc.insts[br_idx] else {
            continue;
        };
        let MInst::AluRRImm12 { op: AluOp::Subs, sz, rd, rn: cmp_rn, imm, lsl12 } = lc.insts[cmp_idx] else {
            continue;
        };
        if rd != zr() {
            continue;
        }
        let Some(cmp_v) = cmp_rn.as_vreg() else {
            continue;
        };
        let single = uses[cmp_v.index()] == 1;
        if !single && !lc.order.get(mb.id as usize).and_then(|b| lc.loop_of.get(b.index())).is_some_and(|&l| l != NONE) {
            continue;
        }
        let c = if lsl12 { u64::from(imm) << 12 } else { u64::from(imm) };
        if !c.is_power_of_two() {
            continue;
        }
        let m = c.trailing_zeros();
        let width: u32 = match sz {
            Size::W => 32,
            Size::X => 64,
        };
        let MInst::Bfm { signed: false, sz: lsr_sz, rd: lsr_rd, rn: src, immr: k, imms } = lc.insts[lsr_idx] else {
            continue;
        };
        if lsr_sz != sz || lsr_rd != cmp_rn || !src.is_virtual() || u32::from(imms) != width - 1 || k == 0 {
            continue;
        }
        let total = u32::from(k) + m;
        if total >= width {
            continue;
        }
        if !single {
            // Read src before the live shift so it can still reuse src's register.
            let high = Reg::vreg(forge_codegen::VReg(lc.vreg_class.len() as u32));
            lc.vreg_class.push(RegClass::Int);
            uses.push(1);
            uses[cmp_v.index()] -= 1;
            uses[src.as_vreg().unwrap().index()] += 1;
            lc.insts[cmp_idx] = lc.insts[lsr_idx];
            lc.insts[lsr_idx] = MInst::Bfm { signed: false, sz, rd: high, rn: src, immr: total as u8, imms };
            let kind = if cc == Cond::Lo { CondBrKind::Zero(high, sz) } else { CondBrKind::NotZero(high, sz) };
            lc.insts[br_idx] = MInst::CondBr { kind, taken, not_taken };
            if lc.inst_locs.len() == lc.insts.len() {
                lc.inst_locs.swap(lsr_idx, cmp_idx);
            }
            continue;
        }
        let mask = match sz {
            Size::X => !((1u64 << total) - 1),
            Size::W => u64::from(!((1u32 << total) - 1)),
        };
        let Some(bits) = logical_imm(mask, width) else {
            continue;
        };
        lc.insts[cmp_idx] = MInst::AluRRImmLogic { op: AluOp::Ands, sz, rd: zr(), rn: src, bits };
        let new_cc = if cc == Cond::Lo { Cond::Eq } else { Cond::Ne };
        lc.insts[br_idx] = MInst::CondBr { kind: CondBrKind::Cond(new_cc), taken, not_taken };
        changed = true;
    }
    changed
}

/// Removes pure instructions whose virtual-register result is never used
/// (e.g. a constant materialized at its definition whose uses in later
/// blocks were all folded into immediates).
fn machine_dce(lc: &mut LowerCtx, uses: &mut Vec<u32>, dead: &mut Vec<bool>) {
    let nv = lc.vreg_class.len();
    if nv == 0 || lc.insts.is_empty() {
        return;
    }
    uses.clear();
    uses.resize(nv, 0);
    let infos = std::mem::take(&mut lc.call_infos);
    for mi in lc.insts.iter() {
        mi.visit_operands_ref(&infos, |r, k| {
            if k == forge_codegen::OperandKind::Use
                && let Some(v) = r.as_vreg()
            {
                uses[v.index()] += 1;
            }
        });
    }
    for v in &lc.args_pool {
        uses[v.index()] += 1;
    }
    dead.clear();
    dead.resize(lc.insts.len(), false);
    let mut any = false;
    for _round in 0..3 {
        let mut any_zeroed = false;
        for i in (0..lc.insts.len()).rev() {
            if dead[i] {
                continue;
            }
            let mi = &lc.insts[i];
            let Some(v) = pure_def_vreg(mi) else {
                continue;
            };
            if uses[v.index()] != 0 {
                continue;
            }
            dead[i] = true;
            any = true;
            mi.visit_operands_ref(&infos, |r, k| {
                if k == forge_codegen::OperandKind::Use
                    && let Some(u) = r.as_vreg()
                {
                    let c = &mut uses[u.index()];
                    *c -= 1;
                    if *c == 0 {
                        any_zeroed = true;
                    }
                }
            });
        }
        if !any_zeroed {
            break;
        }
    }
    lc.call_infos = infos;
    if !any {
        return;
    }
    // Compact, fixing block ranges.
    let mut w = 0u32;
    for mb in lc.mblocks.iter_mut() {
        let start = w;
        for i in mb.start..mb.end {
            if !dead[i as usize] {
                lc.insts[w as usize] = lc.insts[i as usize];
                w += 1;
            }
        }
        mb.start = start;
        mb.end = w;
    }
    lc.insts.truncate(w as usize);
    forge_codegen::lines::compact_locs(&mut lc.inst_locs, dead, w as usize);
}

/// Reuse the result of a block-ending compare (`subs`/`adds`/`ands` with
/// `rd == xzr`) when dominated single-predecessor successor(s) recompute the
/// same `sub`/`add`/`and` on the same virtual operands. Writing the compare's
/// result into a fresh vreg and replacing the duplicate ALU op(s) with a
/// coalescable `mov` eliminates the duplicate instruction(s) at zero cost.
///
/// Guarded so live-register pressure never increases: only fires when BOTH
/// conditional successors match (saving >= 2 instructions) or at least one
/// source operand has no other uses (so the result replaces the dying source).
fn reuse_branch_compare(lc: &mut LowerCtx, uses: &mut Vec<u32>) {
    let nb = lc.num_mblock_ids as usize;
    if lc.mblocks.len() < 2 || nb == 0 || uses.len() != lc.vreg_class.len() {
        return;
    }
    let mut id_to_mb = vec![NONE; nb];
    let mut preds = vec![0u32; nb];
    preds[lc.mblocks[0].id as usize] = 1; // function entry
    let mut succs = smallvec::SmallVec::<[u32; 4]>::new();
    for (li, mb) in lc.mblocks.iter().enumerate() {
        id_to_mb[mb.id as usize] = li as u32;
        if mb.end > mb.start {
            term_succs(&lc.insts[mb.end as usize - 1], &lc.jt_targets, &mut succs);
            for &s in &succs {
                if (s as usize) < nb {
                    preds[s as usize] += 1;
                }
            }
        }
    }

    #[derive(Copy, Clone)]
    enum CmpKind {
        Imm12 { op: AluOp, sz: Size, rn: Reg, imm: u16, lsl12: bool },
        Rrr { op: AluOp, sz: Size, rn: Reg, rm: Reg },
        ImmLogic { sz: Size, rn: Reg, bits: u16 },
    }

    let match_inst = |mi: &MInst, kind: CmpKind| -> Option<Reg> {
        match (kind, *mi) {
            (
                CmpKind::Imm12 { op, sz, rn, imm, lsl12 },
                MInst::AluRRImm12 { op: sop, sz: ssz, rd, rn: srn, imm: simm, lsl12: slsl12 },
            ) if sop == op && ssz == sz && srn == rn && simm == imm && slsl12 == lsl12 && rd.is_virtual() => Some(rd),
            (
                CmpKind::Rrr { op, sz, rn, rm },
                MInst::AluRRR { op: sop, sz: ssz, rd, rn: srn, rm: srm },
            ) if sop == op && ssz == sz && rd.is_virtual()
                && ((srn == rn && srm == rm) || (matches!(op, AluOp::Add | AluOp::And) && srn == rm && srm == rn)) =>
            {
                Some(rd)
            }
            (
                CmpKind::ImmLogic { sz, rn, bits },
                MInst::AluRRImmLogic { op: AluOp::And, sz: ssz, rd, rn: srn, bits: sbits },
            ) if ssz == sz && srn == rn && sbits == bits && rd.is_virtual() => Some(rd),
            _ => None,
        }
    };

    let infos = std::mem::take(&mut lc.call_infos);
    for li in 0..lc.mblocks.len() {
        let mb_id = lc.mblocks[li].id;
        let mb_start = lc.mblocks[li].start;
        let mb_end = lc.mblocks[li].end;
        if mb_end - mb_start < 2 {
            continue;
        }
        // Preserve 2-instruction multi-predecessor test blocks so `copyable_test`
        // can duplicate the pure compare into incoming jumps instead of forcing
        // an extra branch.
        if mb_end - mb_start == 2 && preds[mb_id as usize] >= 2 {
            continue;
        }
        let br_idx = mb_end as usize - 1;
        let cmp_idx = mb_end as usize - 2;
        let MInst::CondBr { kind: CondBrKind::Cond(_), taken, not_taken } = lc.insts[br_idx] else {
            continue;
        };
        if taken == not_taken {
            continue;
        }
        let kind = match lc.insts[cmp_idx] {
            MInst::AluRRImm12 { op: AluOp::Subs, sz, rd, rn, imm, lsl12 } if rd == zr() && rn.is_virtual() => {
                CmpKind::Imm12 { op: AluOp::Sub, sz, rn, imm, lsl12 }
            }
            MInst::AluRRImm12 { op: AluOp::Adds, sz, rd, rn, imm, lsl12 } if rd == zr() && rn.is_virtual() => {
                CmpKind::Imm12 { op: AluOp::Add, sz, rn, imm, lsl12 }
            }
            MInst::AluRRR { op: op @ (AluOp::Subs | AluOp::Adds | AluOp::Ands | AluOp::Bics), sz, rd, rn, rm }
                if rd == zr() && rn.is_virtual() && rm.is_virtual() =>
            {
                let non_flag = match op {
                    AluOp::Subs => AluOp::Sub,
                    AluOp::Adds => AluOp::Add,
                    AluOp::Ands => AluOp::And,
                    AluOp::Bics => AluOp::Bic,
                    _ => unreachable!(),
                };
                CmpKind::Rrr { op: non_flag, sz, rn, rm }
            }
            MInst::AluRRImmLogic { op: AluOp::Ands, sz, rd, rn, bits } if rd == zr() && rn.is_virtual() => {
                CmpKind::ImmLogic { sz, rn, bits }
            }
            _ => continue,
        };

        let (rn, rm) = match kind {
            CmpKind::Imm12 { rn, .. } | CmpKind::ImmLogic { rn, .. } => (rn, None),
            CmpKind::Rrr { rn, rm, .. } => (rn, Some(rm)),
        };

        let scan_succ = |succ_id: u32, out: &mut smallvec::SmallVec<[(usize, Reg); 4]>| {
            let sid = succ_id as usize;
            if succ_id == mb_id || sid >= nb || preds[sid] != 1 {
                return;
            }
            let sli = id_to_mb[sid];
            if sli == NONE {
                return;
            }
            let smb = &lc.mblocks[sli as usize];
            let s0 = smb.start as usize;
            for (off, mi) in lc.insts[s0..smb.end as usize].iter().enumerate() {
                if let Some(dst) = match_inst(mi, kind) {
                    out.push((s0 + off, dst));
                }
                let mut redefs = false;
                mi.visit_operands_ref(&infos, |r, k| {
                    if k != OperandKind::Use && (r == rn || rm == Some(r)) {
                        redefs = true;
                    }
                });
                if redefs {
                    break;
                }
            }
        };

        let mut matches_taken = smallvec::SmallVec::<[(usize, Reg); 4]>::new();
        let mut matches_nt = smallvec::SmallVec::<[(usize, Reg); 4]>::new();
        scan_succ(taken, &mut matches_taken);
        scan_succ(not_taken, &mut matches_nt);
        let total = (matches_taken.len() + matches_nt.len()) as u32;
        if total == 0 {
            continue;
        }
        let both_arms = !matches_taken.is_empty() && !matches_nt.is_empty();
        let kills_src = match rm {
            None => uses[rn.as_vreg().unwrap().index()] == 1 + total,
            Some(rm) if rm == rn => uses[rn.as_vreg().unwrap().index()] == 2 * (1 + total),
            Some(rm) => {
                uses[rn.as_vreg().unwrap().index()] == 1 + total || uses[rm.as_vreg().unwrap().index()] == 1 + total
            }
        };
        if !both_arms && !kills_src {
            continue;
        }

        let res = Reg::vreg(forge_codegen::VReg(lc.vreg_class.len() as u32));
        lc.vreg_class.push(RegClass::Int);
        uses.push(total);
        match &mut lc.insts[cmp_idx] {
            MInst::AluRRImm12 { rd, .. } | MInst::AluRRR { rd, .. } | MInst::AluRRImmLogic { rd, .. } => {
                *rd = res;
            }
            _ => unreachable!(),
        }
        for &(idx, dst) in matches_taken.iter().chain(matches_nt.iter()) {
            lc.insts[idx] = MInst::Mov { rd: dst, rm: res };
        }
        uses[rn.as_vreg().unwrap().index()] -= total;
        if let Some(rm) = rm {
            uses[rm.as_vreg().unwrap().index()] -= total;
        }
    }
    lc.call_infos = infos;
}

fn term_succs(mi: &MInst, jt: &[u32], out: &mut smallvec::SmallVec<[u32; 4]>) {
    out.clear();
    match *mi {
        MInst::Jump { target } => out.push(target),
        MInst::Invoke { normal, pad, .. } => {
            out.push(normal);
            out.push(pad);
        }
        MInst::CondBr { taken, not_taken, .. } => {
            out.push(taken);
            if not_taken != taken {
                out.push(not_taken);
            }
        }
        MInst::CmpBr3 { eq, lt, gt } => {
            out.push(eq);
            if lt != eq {
                out.push(lt);
            }
            if gt != eq && gt != lt {
                out.push(gt);
            }
        }
        MInst::JumpTable { start, len, .. } => {
            for &t in &jt[start as usize..(start + len) as usize] {
                if !out.contains(&t) {
                    out.push(t);
                }
            }
        }
        _ => {}
    }
}

/// Can `offset` be added to a symbol without a scratch register? (In the
/// relocations or, after a load from the GOT, as one or two `add`/`sub`.)
fn sym_offset_in_reach(offset: i64) -> bool {
    (-(1 << 23)..(1 << 23)).contains(&offset)
}

fn build_ra_func(lc: &mut LowerCtx, ec: &mut EmitCtx, fast: bool) -> R<()> {
    let ra = &mut ec.ra;
    ra.clear();
    ra.vreg_class.extend_from_slice(&lc.vreg_class);
    // Constants are rematerialized instead of spilled.
    let nv = lc.vreg_class.len();
    ra.remat.resize(nv, false);
    ec.remat_def.clear();
    ec.remat_def.resize(nv, NONE);
    ec.arg_only.clear();
    ec.arg_only.resize(nv, false);
    let ext_remat = !fast && forge_codegen::regalloc::ext_remat_enabled();
    for (i, mi) in lc.insts.iter().enumerate() {
        match *mi {
            MInst::LoadConst { rd, .. }
            | MInst::FpuLoadConst { rd, .. }
            | MInst::VecLoadConst { rd, .. }
            | MInst::StackAddr { rd, .. } => {
                if let Some(v) = rd.as_vreg() {
                    ra.remat[v.index()] = true;
                    ec.remat_def[v.index()] = i as u32;
                    ec.arg_only[v.index()] = !fast && matches!(mi, MInst::LoadConst { .. });
                }
            }
            // A spilled address would be computed and stored before the loop
            // it was hoisted out of, then loaded at each use: two
            // instructions at the use cost less than that.
            MInst::SymbolAddr { rd, offset, .. } if !fast && sym_offset_in_reach(offset) => {
                if let Some(v) = rd.as_vreg() {
                    ra.remat[v.index()] = true;
                    ec.remat_def[v.index()] = i as u32;
                }
            }
            MInst::AluRRImm12 { op: AluOp::Add | AluOp::Sub, rd, rn, .. } if ext_remat => {
                if let (Some(v), Some(base)) = (rd.as_vreg(), rn.as_vreg())
                    && v != base
                {
                    if ra.remat_base.is_empty() {
                        ra.remat_base.resize(nv, forge_codegen::VReg(NONE));
                    }
                    ra.remat_base[v.index()] = base;
                    ec.remat_def[v.index()] = i as u32;
                }
            }
            _ => {}
        }
    }
    let arg_only = &mut ec.arg_only;
    ec.id_to_index.clear();
    ec.id_to_index.resize(lc.num_mblock_ids as usize, NONE);
    for (li, mb) in lc.mblocks.iter().enumerate() {
        ec.id_to_index[mb.id as usize] = li as u32;
    }
    let infos = std::mem::take(&mut lc.call_infos);
    let mut succs = smallvec::SmallVec::<[u32; 4]>::new();
    ra.block_cold.reserve(lc.mblocks.len());
    let has_pgo = !lc.pgo_ids.is_empty();
    if has_pgo {
        ra.block_pgo.reserve(lc.mblocks.len());
    }
    let mut last_main_pgo = 0u64;
    for mb in lc.mblocks.iter() {
        ra.begin_block();
        let is_cold = lc.cold_ids.get(mb.id as usize).copied().unwrap_or(false);
        ra.block_cold.push(is_cold);
        if has_pgo {
            let pgo = if is_cold {
                0
            } else if let Some(&cnt) = lc.pgo_ids.get(mb.id as usize) {
                last_main_pgo = cnt;
                cnt
            } else {
                last_main_pgo
            };
            ra.block_pgo.push(pgo);
        }
        for &p in &lc.params_pool[mb.params.0 as usize..mb.params.1 as usize] {
            ra.add_param(p);
        }
        for i in mb.start..mb.end {
            let op_start = ra.operands.len() as u32;
            let mi = &lc.insts[i as usize];
            mi.visit_operands_ref(&infos, |r, k| {
                if k == forge_codegen::OperandKind::Use
                    && let Some(v) = r.as_vreg()
                {
                    arg_only[v.index()] = false;
                }
                ra.operands.push(Operand::new(r, k))
            });
            let flags = if mi.is_move() {
                INST_IS_MOVE_FLAG
            } else if mi.wants_reuse() {
                INST_REUSE_HINT_FLAG
            } else if matches!(mi, MInst::Invoke { .. }) {
                INST_UNWINDS_FLAG
            } else {
                0
            };
            let clobber = match mi.clobbers(&infos) {
                Some(s) => ra.add_clobber_set(s),
                None => NO_CLOBBER_ID,
            };
            ra.add_inst(op_start, flags, clobber);
        }
        if mb.start == mb.end {
            lc.call_infos = infos;
            return err("empty machine block");
        }
        term_succs(&lc.insts[mb.end as usize - 1], &lc.jt_targets, &mut succs);
        for &s in &succs {
            let li = ec.id_to_index[s as usize];
            if li == NONE {
                lc.call_infos = infos;
                return err(format!("branch to unknown block id {s}"));
            }
            ra.add_succ(li);
        }
        for &a in &lc.args_pool[mb.args.0 as usize..mb.args.1 as usize] {
            let d = ec.remat_def[a.index()];
            if !(mb.start..mb.end).contains(&d) {
                arg_only[a.index()] = false;
            }
            ra.add_arg(a);
        }
    }
    lc.call_infos = infos;
    Ok(())
}

fn elide_dead_remat_defs(lc: &mut LowerCtx, remat_def: &mut [u32], dead: &[(u32, u32)]) {
    if dead.is_empty() {
        return;
    }
    let has_locs = lc.inst_locs.len() == lc.insts.len();
    let nop = MInst::Mov { rd: Reg::preg(PReg(0)), rm: Reg::preg(PReg(0)) };
    for &(v, def_inst) in dead {
        let di = def_inst as usize;
        if remat_def.get(v as usize).copied() != Some(def_inst) || di >= lc.insts.len() {
            continue;
        }
        let saved = lc.insts.len() as u32;
        lc.insts.push(lc.insts[di]);
        if has_locs {
            lc.inst_locs.push(0);
        }
        remat_def[v as usize] = saved;
        lc.insts[di] = nop;
    }
}

/// Bytes above sp within reach of an `ldp`/`stp` of 8-byte registers.
const PAIR_REACH: u32 = 512;

/// `f` never writes to the register its `swiftself` comes in: the caller finds
/// it as it left it, without a save. Most Swift methods only read `self`, and
/// pass it on to the other methods they call.
fn keeps_swift_self(lc: &LowerCtx, edits: &[Edit], f: &Function) -> bool {
    use crate::regs::SWIFT_SELF;
    // (A `swifttailcc` function saves the register in no case.)
    if lc.swift_tail || !f.sig.params.iter().any(|p| p.purpose == forge_ir::ArgPurpose::SwiftSelf) {
        return false;
    }
    let writes = |mi: &MInst| {
        if let MInst::Mov { rd, rm } = *mi
            && rd == rm
        {
            return false;
        }
        let mut found = mi.clobbers(&lc.call_infos).is_some_and(|c| c.contains(SWIFT_SELF));
        mi.visit_operands_ref(&lc.call_infos, |r, kind| found |= kind != OperandKind::Use && r.to_preg() == SWIFT_SELF);
        found
    };
    let itself = Loc::Reg(SWIFT_SELF);
    !edits.iter().any(|e| e.to == itself && e.from != itself) && !lc.insts.iter().any(writes)
}

fn layout_frame(lc: &LowerCtx, ec: &mut EmitCtx, f: &Function, decls: &forge_ir::ModuleDecls) -> R<Frame> {
    let fast = lc.fast;
    // The allocator does not count the registers calls name.
    let mut used = ec.ra_out.used.union(lc.swift_regs);
    if f.sig.has_swift_error() {
        // What the function returns there must stay.
        used.remove(crate::regs::SWIFT_ERROR);
    }
    if used.contains(crate::regs::SWIFT_SELF) && keeps_swift_self(lc, &ec.ra_out.edits, f) {
        used.remove(crate::regs::SWIFT_SELF);
    }
    let callee_pairs = if lc.swift_tail { SWIFT_TAIL_PAIRS } else { CALLEE_PAIRS };
    let mut pairs: smallvec::SmallVec<[(PReg, PReg); 12]> = callee_pairs.iter().copied().filter(|&(a, b)| used.contains(a) || used.contains(b)).collect();
    let tail_home = lc.tail_args.iter().map(|&(_, n)| n.saturating_sub(lc.stack_in)).max().unwrap_or(0);
    // The prologue makes the room with the offset of one `stp`.
    if tail_home > 256 {
        return Err(CodegenError::Unsupported("a tail call with more than 256 bytes of stack arguments".into()));
    }
    // The frame of a Go function is there already, and none of its registers
    // needs saving.
    let go = f.sig.call_conv == forge_ir::CallConv::Go;
    if go {
        pairs.clear();
    }
    let outgoing = align_up(lc.outgoing_size, 16);
    // 16-byte aligned (sp is): even spill units hold 16-byte vector slots.
    let spill_base = outgoing;
    // Placed in u64: Windows ARM64 SEH caps frames at 4 GiB, while Unix/Darwin
    // frames support multi-gigabyte stack slots (e.g. `[u8; u32::MAX]`) up to 1 TiB.
    let frame_max: u64 = if lc.ms_frame { u32::MAX as u64 } else { 1u64 << 40 };
    let too_big = || err(format!("stack frame of `{}` exceeds target stack limit", f.name));
    let spill_end = outgoing as u64 + 8 * ec.ra_out.num_spill_slots as u64;
    if spill_end > frame_max {
        return too_big();
    }
    let mut off = spill_end;
    let mut max_align = 16;
    ec.slot_off.clear();
    let slots_at = off;
    // A pair of Q registers needs an offset that is a multiple of 16.
    ec.frame_vector_slots.reset(f.slots.len());
    if !f.slots.is_empty() {
        for mi in &lc.insts {
            if let MInst::LoadPair { op: LoadOp::Q128, mem: AMode::Slot { slot, off }, .. }
            | MInst::StorePair { op: StoreOp::Q128, mem: AMode::Slot { slot, off }, .. } = *mi
                && off % 16 == 0
            {
                ec.frame_vector_slots.insert(slot as usize);
            }
        }
    }
    // A slot gets the alignment of its widest store at an offset that is a
    // multiple of the store's size (up to 8): such a store is then one
    // scaled `str` (the zero stores `merge_zero_stores` widens over byte
    // buffers).
    let mut store_align = std::mem::take(&mut ec.scratch_u32);
    store_align.clear();
    store_align.resize(f.slots.len(), 1);
    if !fast && crate::narrow_peephole() {
        for mi in &lc.insts {
            if let MInst::Store { op: op @ (StoreOp::H16 | StoreOp::W32 | StoreOp::X64), mem: AMode::Slot { slot, off }, .. } = *mi {
                let size = 1u32 << op.log2();
                if off % size as i64 == 0 {
                    let a = &mut store_align[slot as usize];
                    *a = (*a).max(size);
                }
            }
        }
    }
    // The stack-protector canary goes above all the other slots (placed
    // last, below).
    let canary = lc.canary_slot.map(|c| c as usize);
    ec.frame_slot_size.clear();
    ec.frame_slot_size.extend(f.slots.iter().map(|s| s.size));
    ec.frame_slot_align.clear();
    ec.frame_slot_align.extend((0..f.slots.len()).map(|i| {
        f.slots[i].align.max(store_align[i]).max(if ec.frame_vector_slots.contains(i) { 16 } else { 1 })
    }));
    ec.scratch_u32 = store_align;
    // Skip CFG stack-slot lifetime coloring at -O0 when all local slots fit
    // comfortably in 4 KiB; keep coloring for larger frames to avoid blowing
    // stack limits on functions with big temporary arrays/structs.
    const FAST_SLOT_COLOR_BYTES: u64 = 4096;
    let total_slot_bytes: u64 = if fast { ec.frame_slot_size.iter().map(|&s| u64::from(s)).sum() } else { u64::MAX };
    // The slots of a Go function may hold pointers Go's stack maps know the
    // place of: each has its own.
    let identity_slots = (fast && total_slot_bytes <= FAST_SLOT_COLOR_BYTES) || f.sig.call_conv == forge_ir::CallConv::Go;
    let coloring = if identity_slots {
        ec.slot_off.resize(f.slots.len(), 0);
        for i in 0..f.slots.len() {
            if Some(i) == canary {
                continue;
            }
            let a = ec.frame_slot_align[i].max(1);
            max_align = max_align.max(a);
            let at = off.next_multiple_of(a as u64);
            let end = at + ec.frame_slot_size[i] as u64;
            if end > frame_max {
                return too_big();
            }
            ec.slot_off[i] = at;
            off = end;
        }
        None
    } else {
        let coloring = forge_codegen::stack_slots::color_stack_slots(
            f,
            decls,
            lc.canary_slot,
            &ec.frame_slot_size,
            &ec.frame_slot_align,
        );
        let ng = coloring.groups.len();
        let canary_group = canary.map(|c| coloring.group_of[c] as usize);
        ec.frame_group_off.clear();
        ec.frame_group_off.resize(ng, 0);
        for (g, &(sz, a)) in coloring.groups.iter().enumerate() {
            if Some(g) == canary_group {
                continue;
            }
            let a = a.max(1);
            max_align = max_align.max(a);
            let at = off.next_multiple_of(a as u64);
            let end = at + sz as u64;
            if end > frame_max {
                return too_big();
            }
            ec.frame_group_off[g] = at;
            off = end;
        }
        ec.slot_off.reserve(f.slots.len());
        for i in 0..f.slots.len() {
            ec.slot_off.push(ec.frame_group_off[coloring.group_of[i] as usize]);
        }
        Some(coloring)
    };
    let ng = coloring.as_ref().map_or(f.slots.len(), |c| c.groups.len());
    // The prologue reserves FP/LR, the varargs home, the callee-saved
    // pairs, the locals and, when realigning, up to `realign - 1` more
    // bytes: all of it must fit `frame_max`.
    let varargs_home: u64 = if lc.varargs_home { 64 } else { u64::from(tail_home) };
    // With the pair of the asynchronous context.
    let cs_size = 16 * (pairs.len() as u32 + u32::from(lc.async_context));
    let realign_pad: u64 = if max_align > 16 && !f.slots.is_empty() { max_align as u64 - 1 } else { 0 };
    let fits = |end: u64| end.next_multiple_of(16) + cs_size as u64 + 16 + varargs_home + realign_pad <= frame_max;
    // Too big in this order: the reordered placement below may still fit.
    if !fits(off) && !(off > PAIR_REACH as u64 && ng > 1) {
        return too_big();
    }
    if (!fast || !fits(off)) && off > PAIR_REACH as u64 && ng > 1 {
        let coloring = coloring.unwrap_or_else(|| {
            forge_codegen::stack_slots::SlotColoring::identity(&ec.frame_slot_size, &ec.frame_slot_align)
        });
        let canary_group = canary.map(|c| coloring.group_of[c] as usize);
        // `ldp`/`stp` reach 504 bytes above sp (a pair further away is two
        // accesses): the slot groups with most pair accesses per byte go lowest.
        let weight = &mut ec.scratch_u32;
        weight.clear();
        weight.resize(ng, 0);
        // Q pairs of two registers are the chunks of inline copies: from a
        // far slot they share one base register (see `vec_far`), so they
        // do not claim the window. A zeroed register stored twice (a zero
        // fill, or `stp xzr` runs turned into `stp q`) counts as the two
        // `stp xzr` it replaces, so that the slot keeps its place.
        for mi in &lc.insts {
            if let MInst::LoadPair { op, mem: AMode::Slot { slot, off }, .. } = *mi
                && op != LoadOp::Q128
                && (0..PAIR_REACH as i64).contains(&off)
            {
                weight[coloring.group_of[slot as usize] as usize] += 1;
            }
            if let MInst::StorePair { op, rt1, rt2, mem: AMode::Slot { slot, off } } = *mi
                && (op != StoreOp::Q128 || rt1 == rt2)
                && (0..PAIR_REACH as i64).contains(&off)
            {
                weight[coloring.group_of[slot as usize] as usize] += if op == StoreOp::Q128 { 2 } else { 1 };
            }
        }
        if let Some(cg) = canary_group {
            weight[cg] = 0;
        }
        if weight.iter().any(|&w| w != 0) {
            let mut hot: Vec<u32> = (0..ng as u32).filter(|&g| weight[g as usize] != 0).collect();
            hot.sort_by_key(|&g| {
                let window = coloring.groups[g as usize].0.clamp(8, PAIR_REACH) as u64;
                std::cmp::Reverse(weight[g as usize] as u64 * 1024 / window)
            });
            // Placed in u64 first: the new order can need more padding than
            // the old one, past `frame_max`. Then the old order stays.
            let mut new_group_off = vec![0u64; ng];
            let mut cand = slots_at;
            let align_u64 = |v: u64, a: u64| v.div_ceil(a) * a;
            let mut place = |g: u32, off: &mut u64| {
                let (sz, al) = coloring.groups[g as usize];
                *off = align_u64(*off, al.max(1) as u64);
                new_group_off[g as usize] = *off;
                *off += sz as u64;
            };
            // The densest fill the window above sp; the next ones go to
            // the top of the frame, the densest nearest x29 (a pair also
            // reaches 512 bytes below it); the slot groups without pair
            // accesses lie in between, in their order.
            let mut k = 0;
            while k < hot.len() && cand < PAIR_REACH as u64 {
                place(hot[k], &mut cand);
                k += 1;
            }
            for g in 0..ng as u32 {
                if weight[g as usize] == 0 && Some(g as usize) != canary_group {
                    place(g, &mut cand);
                }
            }
            for &g in hot[k..].iter().rev() {
                place(g, &mut cand);
            }
            if fits(cand) {
                for i in 0..f.slots.len() {
                    ec.slot_off[i] = new_group_off[coloring.group_of[i] as usize];
                }
                off = cand;
            }
        }
    }
    if let Some(c) = canary {
        // Highest slot, right below the callee-saved registers and the
        // frame record: a buffer overflowing upward reaches it first.
        let at = off.next_multiple_of(8);
        let end = at + 8;
        if end > frame_max {
            return too_big();
        }
        ec.slot_off[c] = at;
        off = end;
    }
    if !fits(off) {
        return too_big();
    }
    let locals = off.next_multiple_of(16);
    let realign = if max_align > 16 && !f.slots.is_empty() { max_align } else { 0 };
    // An over-aligned slot realigns sp: that prologue is needed even when
    // nothing else is kept on the stack (a zero-sized slot alone).
    // A value in LR overwrites the return address: the frame record keeps it.
    let needs_frame = lc.has_calls || locals > 0 || !pairs.is_empty() || lc.uses_incoming_stack || lc.needs_record || realign > 0 || used.contains(LR) || lc.stores_context || tail_home > 0;
    if go && (lc.has_calls || lc.uses_incoming_stack || lc.needs_record || realign > 0 || used.contains(LR)) {
        return err(format!("`{}` needs a frame of its own in gocc", f.name));
    }
    let needs_frame = needs_frame && !go;
    let context = if lc.async_context && needs_frame { Some(context_flag(lc, decls)?) } else { None };
    if context.is_some() {
        pairs.insert(0, (crate::regs::SWIFT_ASYNC, XZR));
    }
    let cs_size = 16 * pairs.len() as u32;
    let probe_page = if lc.darwin && !decls.probe_stack_4k {
        STACK_PROBE_PAGE_DARWIN
    } else {
        STACK_PROBE_PAGE
    };
    Ok(Frame { ms: lc.ms_frame, probe_page, varargs_home: if lc.varargs_home { 64 } else { 0 }, stack_in: lc.stack_in, tail_home, tail_args: lc.tail_args.clone(), context, needs_frame, pairs, cs_size, locals, realign, spill_base })
}

fn context_flag(lc: &LowerCtx, decls: &forge_ir::ModuleDecls) -> R<ContextFlag> {
    if !lc.old_unwinders {
        return Ok(ContextFlag::Always);
    }
    match decls.data_by_name(forge_ir::SWIFT_ASYNC_FRAME_FLAG) {
        Some(id) if decls.data(id).linkage == forge_ir::Linkage::WeakImport => Ok(ContextFlag::Symbol(id)),
        _ => Err(CodegenError::Unsupported(format!("an asynchronous frame for an older system, without `{}`", forge_ir::SWIFT_ASYNC_FRAME_FLAG))),
    }
}

/// The frame as DWARF call frame information, where compact unwind cannot say
/// it: the pairs of [`SWIFT_TAIL_PAIRS`], saved registers below an
/// asynchronous context, and room above the frame record.
fn dwarf_unwind(fr: &Frame) -> Option<Vec<u8>> {
    let odd = |&(a, b): &(PReg, PReg)| !CALLEE_PAIRS.contains(&(a, b));
    let saved = if fr.context.is_some() { &fr.pairs[1..] } else { &fr.pairs[..] };
    let compact = fr.tail_home == 0 && if fr.context.is_some() { saved.is_empty() } else { !saved.iter().any(odd) };
    if !fr.needs_frame || compact {
        return None;
    }
    // The prologue up to `add x29, sp, #cs`.
    let flag = match fr.context {
        None => 0,
        Some(ContextFlag::Always) => 1,
        Some(ContextFlag::Symbol(_)) => 3,
    };
    let insts = flag + fr.pairs.len() as u8 + 2;
    let mut cfi = vec![0x02, 4 * insts]; // DW_CFA_advance_loc1
    let uleb = |cfi: &mut Vec<u8>, mut v: u32| loop {
        let more = v >= 0x80;
        cfi.push((v & 0x7f) as u8 | if more { 0x80 } else { 0 });
        v >>= 7;
        if !more {
            break;
        }
    };
    let cfa = 16 + fr.home();
    cfi.extend([0x0c, 29]); // DW_CFA_def_cfa
    uleb(&mut cfi, cfa);
    // `at`: bytes from x29.
    let mut offset = |reg: PReg, at: i32| {
        let slot = (cfa as i32 - at) as u32 / 8;
        if is_fpr(reg) {
            cfi.extend([0x05, 64 + hw(reg) as u8]); // DW_CFA_offset_extended
        } else {
            cfi.push(0x80 | hw(reg) as u8); // DW_CFA_offset
        }
        uleb(&mut cfi, slot);
    };
    offset(LR, 8);
    offset(FP, 0);
    let first = fr.pairs.len() - saved.len();
    for (k, &(a, b)) in saved.iter().enumerate() {
        let at = -16 * (first + k + 1) as i32;
        offset(a, at + 8);
        offset(b, at);
    }
    Some(cfi)
}

fn compact_unwind(fr: &Frame) -> u32 {
    if !fr.needs_frame {
        return 0x0200_0000;
    }
    let mut enc = 0x0400_0000;
    for &(a, _) in &fr.pairs {
        enc |= match a.0 {
            19 => 0x001,
            21 => 0x002,
            23 => 0x004,
            25 => 0x008,
            27 => 0x010,
            40 => 0x100,
            42 => 0x200,
            44 => 0x400,
            46 => 0x800,
            _ => 0,
        };
    }
    enc
}

/// Blocks consisting of a lone jump with no allocator moves are skipped;
/// branches to them go straight to their final target.
fn compute_forwarding(lc: &LowerCtx, ec: &mut EmitCtx) {
    let n = lc.num_mblock_ids as usize;
    ec.forward.clear();
    ec.forward.extend(0..n as u32);
    let edits = &ec.ra_out.edits;
    let direct = &mut ec.scratch_u32;
    direct.clear();
    direct.resize(n, NONE);
    for (li, mb) in lc.mblocks.iter().enumerate() {
        if li == 0 || mb.end == mb.start {
            continue;
        }
        // Only moves of a register to itself (left by coalescing) before the jump.
        let self_moves = lc.insts[mb.start as usize..mb.end as usize - 1].iter().all(|mi| match *mi {
            MInst::Mov { rd, rm } => rd == rm,
            MInst::FMov { rd, rn } | MInst::VMov { rd, rn } => rd == rn,
            _ => false,
        });
        if !self_moves {
            continue;
        }
        let target = match lc.insts[mb.end as usize - 1] {
            MInst::Jump { target } => target,
            MInst::CondBr { taken, not_taken, .. } if taken == not_taken => taken,
            MInst::CmpBr3 { eq, lt, gt } if eq == lt && lt == gt => eq,
            _ => continue,
        };
        let k = edits.partition_point(|e| e.gap < mb.start);
        if k < edits.len() && edits[k].gap < mb.end {
            continue;
        }
        direct[mb.id as usize] = target;
    }
    for (id, forward) in ec.forward[..n].iter_mut().enumerate() {
        let mut t = id as u32;
        let mut steps = 0;
        while direct[t as usize] != NONE && steps < 64 {
            t = direct[t as usize];
            steps += 1;
        }
        if steps < 64 {
            *forward = t;
        }
    }
    // Blocks that only move (the allocator's edge moves on a split
    // critical edge) and jump: those with the same moves to the same
    // target are one block. `(target, first edit, number of edits, id)`.
    let mut cands: smallvec::SmallVec<[(u32, u32, u32, u32); 16]> = smallvec::SmallVec::new();
    for (li, mb) in lc.mblocks.iter().enumerate() {
        if li == 0 || mb.end == mb.start || direct[mb.id as usize] != NONE {
            continue;
        }
        let MInst::Jump { target } = lc.insts[mb.end as usize - 1] else { continue };
        let self_moves = lc.insts[mb.start as usize..mb.end as usize - 1].iter().all(|mi| match *mi {
            MInst::Mov { rd, rm } => rd == rm,
            MInst::FMov { rd, rn } | MInst::VMov { rd, rn } => rd == rn,
            // A constant passed as a block argument (compared below).
            MInst::LoadConst { .. } => true,
            _ => false,
        });
        if !self_moves {
            continue;
        }
        let k = edits.partition_point(|e| e.gap < mb.start);
        let n = edits[k..].partition_point(|e| e.gap < mb.end);
        cands.push((ec.forward[target as usize], k as u32, n as u32, mb.id));
    }
    if cands.len() < 2 {
        return;
    }
    // A block that falls through into its target (the next block emitted)
    // is the one kept: on that path the moves then cost no branch, where
    // forwarding it to a copy elsewhere would add two.
    let falls: smallvec::SmallVec<[bool; 16]> = {
        let seq = &lc.emit_seq;
        let mut pos = vec![NONE; n];
        for (p, &li) in seq.iter().enumerate() {
            pos[lc.mblocks[li as usize].id as usize] = p as u32;
        }
        cands
            .iter()
            .map(|c| {
                let p = pos[c.3 as usize] as usize;
                if p >= seq.len() {
                    return false;
                }
                seq[p + 1..]
                    .iter()
                    .map(|&li| lc.mblocks[li as usize].id)
                    .find(|&id| ec.forward[id as usize] == id)
                    .is_some_and(|id| id == c.0)
            })
            .collect()
    };
    let mut idx: smallvec::SmallVec<[u32; 16]> = (0..cands.len() as u32).collect();
    idx.sort_unstable_by_key(|&i| (cands[i as usize].0, cands[i as usize].2, !falls[i as usize], i));
    let cands: smallvec::SmallVec<[(u32, u32, u32, u32); 16]> = idx.iter().map(|&i| cands[i as usize]).collect();
    let same = |a: &(u32, u32, u32, u32), b: &(u32, u32, u32, u32)| {
        a.0 == b.0
            && a.2 == b.2
            && (0..a.2 as usize).all(|j| {
                let (x, y) = (&edits[a.1 as usize + j], &edits[b.1 as usize + j]);
                x.from == y.from && x.to == y.to && x.class == y.class
            })
            && {
                // Blocks that also set constants: the same instructions,
                // with the moves at the same places between them.
                let (ma, mb) = (&lc.mblocks[ec.id_to_index[a.3 as usize] as usize], &lc.mblocks[ec.id_to_index[b.3 as usize] as usize]);
                let (ia, ib) = (&lc.insts[ma.start as usize..ma.end as usize - 1], &lc.insts[mb.start as usize..mb.end as usize - 1]);
                let consts = |s: &[MInst]| s.iter().any(|mi| matches!(mi, MInst::LoadConst { .. }));
                (!consts(ia) && !consts(ib))
                    || (ia == ib && (0..a.2 as usize).all(|j| edits[a.1 as usize + j].gap - ma.start == edits[b.1 as usize + j].gap - mb.start))
            }
    };
    let mut merged = false;
    for i in 1..cands.len() {
        // The first block of the run with the same target and length
        // that has the same moves (it is kept: nothing is forwarded to a
        // forwarded block).
        let mut j = i;
        while j > 0 && cands[j - 1].0 == cands[i].0 && cands[j - 1].2 == cands[i].2 {
            j -= 1;
        }
        if let Some(keep) = (j..i).find(|&k| direct[cands[k].3 as usize] == NONE && same(&cands[k], &cands[i])) {
            direct[cands[i].3 as usize] = cands[keep].3;
            merged = true;
        }
    }
    if merged {
        for forward in &mut ec.forward[..n] {
            let t = *forward as usize;
            if direct[t] != NONE && lc_is_merged(direct, t) {
                *forward = direct[t];
            }
        }
    }
}

/// `direct[t]` was set by the merge of identical move blocks (its target is
/// a kept block, which forwards nowhere).
#[inline]
fn lc_is_merged(direct: &[u32], t: usize) -> bool {
    direct[direct[t] as usize] == NONE
}

/// A block that is only a test (a conditional branch, or a compare and
/// one, with no moves in it) that `emit_body` copies into a jump to it
/// when one of its sides comes next: its sides and its length.
fn copyable_test(
    lc: &LowerCtx, forward: &[u32], edits: &[Edit], index_of: &[u32], t: u32, selects: &[edge_csel::Select],
) -> Option<(u32, u32, u32)> {
    let ti = *index_of.get(t as usize)?;
    if ti == NONE {
        return None;
    }
    let tb = &lc.mblocks[ti as usize];
    let n = tb.end - tb.start;
    if !(n == 1 || (n == 2 && is_compare(&lc.insts[tb.start as usize]))) {
        return None;
    }
    let MInst::CondBr { taken, not_taken, .. } = lc.insts[tb.end as usize - 1] else { return None };
    let (a, b) = (forward[taken as usize], forward[not_taken as usize]);
    let k = edits.partition_point(|e| e.gap < tb.start);
    // (Selects before the branch are not copied with it.)
    (a != b && !(k < edits.len() && edits[k].gap < tb.end) && !edge_csel::has_selects(selects, tb.end - 1)).then_some((a, b, n))
}

/// Place an edge block (its moves and a jump) right before its target,
/// where nothing falls into the target, and the branch before the edge
/// block can fall through to what follows it:
///
/// ```text
///         cbz x0, F                  cbnz x0, E
///     E:  mov x1, x2             F:  ...
///         b T                =>      ret
///     F:  ...                    E:  mov x1, x2
///         ret                    T:  ...
///     T:  ...
/// ```
/// The edge takes one branch as before, and the other path takes one less.
/// It only looks at blocks that are emitted (`forward` is resolved).
/// Loops stay contiguous, hot code stays apart from cold code, and targets
/// of jump tables stay within the reach of their entries.
fn place_edge_blocks(
    lc: &LowerCtx, forward: &[u32], edits: &[Edit], selects: &[edge_csel::Select], live: &mut Vec<usize>, repair: bool,
) {
    let main = lc.order.len();
    if live.len() < 4 || (lc.mblocks.len() == main && !repair) {
        return;
    }
    let n = lc.num_mblock_ids as usize;
    let mut index_of = vec![NONE; n];
    // The IR block of each machine block: auxiliary blocks belong to the
    // main block before them.
    let mut owner = vec![NONE; lc.mblocks.len()];
    let mut at = NONE;
    for (li, mb) in lc.mblocks.iter().enumerate() {
        index_of[mb.id as usize] = li as u32;
        if let Some(b) = lc.order.get(mb.id as usize) {
            at = b.index() as u32;
        }
        owner[li] = at;
    }
    let mut fixed = vec![false; n];
    for &t in &lc.jt_targets {
        fixed[forward[t as usize] as usize] = true;
    }
    for mi in &lc.insts {
        if let MInst::Invoke { pad, .. } = *mi {
            fixed[forward[pad as usize] as usize] = true;
        }
    }
    let loop_of = |li: usize| lc.loop_of.get(owner[li] as usize).copied().unwrap_or(NONE);
    let inside = |li: usize, l: u32| {
        let mut k = loop_of(li);
        while k != NONE && k != l {
            k = lc.loop_parent[k as usize];
        }
        k == l
    };
    let cold = |li: usize| lc.cold_ids.get(lc.mblocks[li].id as usize).copied().unwrap_or(false);
    let last = |li: usize| {
        let mb = &lc.mblocks[li];
        (mb.end > mb.start).then(|| lc.insts[mb.end as usize - 1])
    };
    // The successors of `li` that could come next. The first: a jump's.
    let follows = |li: usize| match last(li) {
        Some(MInst::Jump { target: t } | MInst::Invoke { normal: t, .. }) => [forward[t as usize], NONE, NONE],
        Some(MInst::CondBr { taken, not_taken, .. }) => [forward[taken as usize], forward[not_taken as usize], NONE],
        Some(MInst::CmpBr3 { eq, lt, gt }) => [forward[eq as usize], forward[lt as usize], forward[gt as usize]],
        _ => [NONE, NONE, NONE],
    };
    // The emitted blocks as a list, by index in `mblocks`.
    let mut next = vec![NONE; lc.mblocks.len()];
    let mut prev = vec![NONE; lc.mblocks.len()];
    for w in live.windows(2) {
        next[w[0]] = w[1] as u32;
        prev[w[1]] = w[0] as u32;
    }
    let id_at = |li: u32| if li == NONE { NONE } else { lc.mblocks[li as usize].id };
    let mut moved = false;
    for &e in live[1..].iter() {
        let mb = &lc.mblocks[e];
        if (mb.id as usize) < main || fixed[mb.id as usize] {
            continue;
        }
        let Some(MInst::Jump { target }) = last(e) else { continue };
        let t_id = forward[target as usize];
        if t_id as usize >= main || t_id == mb.id {
            continue;
        }
        let t = index_of[t_id as usize] as usize;
        let (x, f) = (prev[e], next[e]);
        // Already next, or the entry.
        if f == t as u32 || prev[t] == NONE || x == NONE {
            continue;
        }
        // The block before branches here and to the next one, or not here.
        let fx = follows(x as usize);
        if fx.contains(&mb.id) && (f == NONE || !fx.contains(&id_at(f))) {
            continue;
        }
        // Nothing falls into the target, also after a call that returns.
        let p = prev[t] as usize;
        if follows(p).contains(&t_id) || p == e {
            continue;
        }
        // Targets that share a copy emitted before them, when they can.
        let tb = &lc.mblocks[t];
        if tb.end - tb.start == 1 && !matches!(last(t), Some(MInst::Jump { .. } | MInst::CondBr { .. } | MInst::CmpBr3 { .. })) {
            continue;
        }
        // A test that is copied into the jump to it (see `emit_body`).
        if let Some(MInst::CondBr { .. }) = last(t)
            && tb.end - tb.start <= 2
            && f != NONE
            && follows(t).contains(&id_at(f))
        {
            continue;
        }
        // Cold code does not go between hot blocks, nor code from outside
        // a loop between two blocks of it.
        if cold(e) && !(cold(t) && cold(p)) {
            continue;
        }
        let mut l = loop_of(t);
        while l != NONE && (inside(e, l) || !inside(p, l)) {
            l = lc.loop_parent[l as usize];
        }
        if l != NONE {
            continue;
        }
        next[x as usize] = f;
        if f != NONE {
            prev[f as usize] = x;
        }
        (prev[e], next[e]) = (p as u32, t as u32);
        (next[p], prev[t]) = (e as u32, e as u32);
        moved = true;
    }
    if repair {
        moved |= repair_fallthroughs(lc, forward, edits, selects, live[0], &index_of, &fixed, &owner, &mut next, &mut prev);
        if call_sinking() {
            moved |= sink_call_blocks(lc, forward, live[0], &fixed, &owner, &mut next, &mut prev);
        }
    }
    if moved {
        let mut at = live[0] as u32;
        live.clear();
        while at != NONE {
            live.push(at as usize);
            at = next[at as usize];
        }
    }
}

/// `FORGE_NO_FALLTHROUGH_REPAIR=1`: no `repair_fallthroughs`.
fn fallthrough_repair() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var_os("FORGE_NO_FALLTHROUGH_REPAIR").is_none())
}

/// `FORGE_NO_CALL_SINKING=1`: no `sink_call_blocks`.
fn call_sinking() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var_os("FORGE_NO_CALL_SINKING").is_none())
}

/// In a loop, a block that makes a call on one side of a branch and then
/// rejoins the block after it goes to the end of the function:
///
/// ```text
///     X:  b.ne J                 X:  b.eq C
///     C:  mov x0, x21            J:  ...
///         bl grow_one                b.ne X
///     J:  ...             =>         ...
///         b.ne X                 C:  mov x0, x21
///                                    bl grow_one
///                                    b J
/// ```
/// Only when the call is on the side where two values are equal (or one is
/// zero), which is the rare one: `len == capacity` in `Vec::push`, but not
/// the `Some` of `if let Some(b) = x { drop(b) }`. The path that skips the
/// call (`Vec::push` with room left) then runs one taken branch per turn
/// of the loop instead of two; the path through the call, which already
/// takes two for `bl` and `ret`, gets one more and the function one `b`.
/// `X`, `C` and `J` are hot main blocks of one innermost loop, `C` is no
/// landing pad or table target.
fn sink_call_blocks(
    lc: &LowerCtx,
    forward: &[u32],
    entry: usize,
    fixed: &[bool],
    owner: &[u32],
    next: &mut [u32],
    prev: &mut [u32],
) -> bool {
    if lc.loop_of.is_empty() {
        return false;
    }
    let main = lc.order.len() as u32;
    let id = |li: u32| lc.mblocks[li as usize].id;
    let cold = |li: u32| lc.cold_ids.get(id(li) as usize).copied().unwrap_or(false);
    let last = |li: u32| {
        let mb = &lc.mblocks[li as usize];
        (mb.end > mb.start).then(|| lc.insts[mb.end as usize - 1])
    };
    let loop_of = |li: u32| lc.loop_of.get(owner[li as usize] as usize).copied().unwrap_or(NONE);
    let calls = |li: u32| {
        let mb = &lc.mblocks[li as usize];
        lc.insts[mb.start as usize..mb.end as usize].iter().any(|mi| matches!(mi, MInst::Call { .. } | MInst::CallInd { .. }))
    };
    let mut tail = entry as u32;
    while next[tail as usize] != NONE {
        tail = next[tail as usize];
    }
    let mut moved = false;
    let mut x = entry as u32;
    while x != NONE {
        let c = next[x as usize];
        if c == NONE {
            break;
        }
        let j = next[c as usize];
        let sink = j != NONE
            && id(x) < main
            && id(c) < main
            && id(j) < main
            && !fixed[id(c) as usize]
            && !cold(x)
            && !cold(c)
            && !cold(j)
            && loop_of(x) != NONE
            && loop_of(c) == loop_of(x)
            && loop_of(j) == loop_of(x)
            && match last(x) {
                Some(MInst::CondBr { kind, taken, not_taken }) => {
                    let (t, n) = (forward[taken as usize], forward[not_taken as usize]);
                    let equal = |k| matches!(k, CondBrKind::Cond(Cond::Eq) | CondBrKind::Zero(..));
                    (t == id(c) && n == id(j) && equal(kind)) || (t == id(j) && n == id(c) && equal(kind.invert()))
                }
                _ => false,
            }
            && match last(c) {
                Some(MInst::Jump { target }) | Some(MInst::Invoke { normal: target, noreturn: false, .. }) => forward[target as usize] == id(j),
                _ => false,
            }
            && calls(c);
        if !sink {
            x = c;
            continue;
        }
        next[x as usize] = j;
        prev[j as usize] = x;
        (prev[c as usize], next[c as usize]) = (tail, NONE);
        next[tail as usize] = c;
        tail = c;
        moved = true;
        x = j;
    }
    moved
}

/// Move a hot block right after a hot block that jumps to it, when the
/// branch forwarding left them apart (`b.cond A; b T` or `b T`):
///
/// ```text
///     X:  b.eq A                 X:  b.eq A
///         b T                    T:  ...
///     F:  ...             =>         ret
///     T:  ...                    F:  ...
///         ret
/// ```
/// Only when nothing falls into `T`, and the three blocks whose next block
/// changes (`X`, `T`, and the one before `T`) take fewer instructions in
/// all (a test copied into a jump, see `emit_body`, is no shorter than the
/// jump). `T` and `X` are hot ordinary blocks of the same innermost loop
/// (loops stay contiguous), `T` is not the entry, a landing pad, a table's
/// target or dispatch, and nothing goes between a table and its targets
/// (they stay within the reach of its entries).
#[allow(clippy::too_many_arguments)]
fn repair_fallthroughs(
    lc: &LowerCtx,
    forward: &[u32],
    edits: &[Edit],
    selects: &[edge_csel::Select],
    entry: usize,
    index_of: &[u32],
    fixed: &[bool],
    owner: &[u32],
    next: &mut [u32],
    prev: &mut [u32],
) -> bool {
    let main = lc.order.len();
    let cold = |li: usize| lc.cold_ids.get(lc.mblocks[li].id as usize).copied().unwrap_or(false);
    // (Edge blocks belong to the block before them in `mblocks`, which
    // may be in another loop than where they are emitted.)
    let loop_of = |li: usize| {
        if lc.loop_of.is_empty() {
            Some(NONE)
        } else if (lc.mblocks[li].id as usize) < main {
            Some(lc.loop_of.get(owner[li] as usize).copied().unwrap_or(NONE))
        } else {
            None
        }
    };
    let last = |li: usize| {
        let mb = &lc.mblocks[li];
        (mb.end > mb.start).then(|| lc.insts[mb.end as usize - 1])
    };
    let id_at = |li: u32| if li == NONE { NONE } else { lc.mblocks[li as usize].id };
    let test = |id: u32| copyable_test(lc, forward, edits, index_of, id, selects);
    // The instructions that end `a` when `b` comes next (fewest, most):
    // a jump to `b` goes, one to a test copied there becomes the test.
    let cost = |a: u32, b: u32| {
        let b = id_at(b);
        match last(a as usize) {
            Some(MInst::Jump { target }) => {
                let t = forward[target as usize];
                match test(t) {
                    _ if t == b => (0, 0),
                    Some((x, y, n)) if x == b || y == b => (1, n as i32),
                    _ => (1, 1),
                }
            }
            Some(MInst::Invoke { normal, .. }) => ((forward[normal as usize] != b) as i32, (forward[normal as usize] != b) as i32),
            Some(MInst::CondBr { taken, not_taken, .. }) => {
                let k = 2 - (forward[taken as usize] == b || forward[not_taken as usize] == b) as i32;
                (k, k)
            }
            Some(MInst::CmpBr3 { eq, lt, gt }) => {
                let k = 3 - (forward[eq as usize] == b || forward[lt as usize] == b || forward[gt as usize] == b) as i32;
                (k, k)
            }
            _ => (0, 0),
        }
    };
    // `a` ends with a branch to `b`, so `b` right after it saves one (or
    // jumps to a test copied into it that branches to `b`).
    let falls = |a: u32, b: u32| {
        if a == NONE || b == NONE {
            return false;
        }
        let id = id_at(b);
        match last(a as usize) {
            Some(MInst::Jump { target: t }) => {
                let t = forward[t as usize];
                t == id || test(t).is_some_and(|(x, y, _)| x == id || y == id)
            }
            Some(MInst::Invoke { normal: t, .. }) => forward[t as usize] == id,
            Some(MInst::CondBr { taken, not_taken, .. }) => forward[taken as usize] == id || forward[not_taken as usize] == id,
            Some(MInst::CmpBr3 { eq, lt, gt }) => forward[eq as usize] == id || forward[lt as usize] == id || forward[gt as usize] == id,
            _ => false,
        }
    };
    // Jump tables: each dispatch block, and the blocks from it (or its
    // first target) up to its last target, but that last one: what goes
    // after them would push a target further from the table.
    let nb = lc.mblocks.len();
    let mut dispatch = vec![false; nb];
    let mut in_table = vec![false; nb];
    if !lc.jt_targets.is_empty() {
        let mut order = Vec::with_capacity(nb);
        let mut pos = vec![NONE; nb];
        let mut at = entry as u32;
        while at != NONE {
            pos[at as usize] = order.len() as u32;
            order.push(at);
            at = next[at as usize];
        }
        for &li in &order {
            let mb = &lc.mblocks[li as usize];
            for i in mb.start..mb.end {
                let MInst::JumpTable { start, len, .. } = lc.insts[i as usize] else { continue };
                dispatch[li as usize] = true;
                let (mut lo, mut hi) = (pos[li as usize], pos[li as usize]);
                for k in start..start + len {
                    let t = index_of[forward[lc.jt_targets[k as usize] as usize] as usize];
                    if t != NONE && pos[t as usize] != NONE {
                        lo = lo.min(pos[t as usize]);
                        hi = hi.max(pos[t as usize]);
                    }
                }
                for &b in &order[lo as usize..hi as usize] {
                    in_table[b as usize] = true;
                }
            }
        }
    }
    // Linear: the walk visits each block once, and once more after it is
    // moved right after the block being visited; a block moves at most
    // once (`done`), so there are at most 2n visits of two candidates.
    let mut done = vec![false; nb];
    let mut moved = false;
    let mut x = entry as u32;
    while x != NONE {
        let xi = x as usize;
        let f = next[xi];
        let cands = match last(xi) {
            Some(MInst::Jump { target }) => [forward[target as usize], NONE, NONE],
            Some(MInst::Invoke { normal, noreturn: false, .. }) => [forward[normal as usize], NONE, NONE],
            Some(MInst::CondBr { taken, not_taken, .. }) => [forward[not_taken as usize], forward[taken as usize], NONE],
            Some(MInst::CmpBr3 { eq, lt, gt }) => [forward[lt as usize], forward[gt as usize], forward[eq as usize]],
            _ => [NONE, NONE, NONE],
        };
        if cands[0] == NONE || in_table[xi] || falls(x, f) {
            x = f;
            continue;
        }
        let x_cold = cold(xi);
        for t_id in cands {
            if t_id == NONE || t_id as usize >= main || fixed[t_id as usize] || t_id == lc.mblocks[xi].id {
                continue;
            }
            let ti = index_of[t_id as usize];
            if ti == NONE {
                continue;
            }
            let t = ti as usize;
            let (p, n) = (prev[t], next[t]);
            // The entry, or not emitted (forwarded), or something falls in,
            // or hot/cold mismatch.
            if p == NONE || done[t] || dispatch[t] || falls(p, ti) || cold(t) != x_cold {
                continue;
            }
            let tb = &lc.mblocks[t];
            // Returns and traps shared with a copy emitted before them,
            // and tests copied into the jumps to them (see `emit_body`).
            let len = tb.end - tb.start;
            if (len == 1 && !matches!(last(t), Some(MInst::Jump { .. } | MInst::CondBr { .. } | MInst::CmpBr3 { .. })))
                || (len <= 2 && matches!(last(t), Some(MInst::CondBr { .. })))
            {
                continue;
            }
            match (loop_of(xi), loop_of(t)) {
                (Some(a), Some(b)) if a == b => {}
                _ => continue,
            }
            // Instructions saved, at least: `x`, `p` and `t` change their
            // next block.
            let gain = |(lo, _): (i32, i32), (_, hi): (i32, i32)| lo - hi;
            if gain(cost(x, f), cost(x, ti)) + gain(cost(p, ti), cost(p, n)) + gain(cost(ti, n), cost(ti, f)) <= 0 {
                continue;
            }
            next[p as usize] = n;
            if n != NONE {
                prev[n as usize] = p;
            }
            (prev[t], next[t]) = (x, f);
            next[xi] = ti;
            if f != NONE {
                prev[f as usize] = ti;
            }
            done[t] = true;
            moved = true;
            break;
        }
        x = next[xi];
    }
    moved
}

#[allow(clippy::too_many_arguments)]
fn emit_body(
    em: &mut Emitter<'_>,
    lc: &LowerCtx,
    ra: &RaOutput,
    forward: &[u32],
    label_off: &mut [u32],
    loop_header_of: &mut [u32],
    live: &mut Vec<usize>,
    npreds: &mut Vec<u32>,
    index_of: &mut Vec<u32>,
    pads: &mut Vec<bool>,
    tg: &mut Vec<u32>,
    prev_targets: &mut Vec<u32>,
    in_const: &mut Vec<IntConstants>,
    shrink: Option<&shrink_wrap::ShrinkWrapPlan>,
) -> R<u32> {
    let edits = &ra.edits;
    let selects = em.selects;
    if live.is_empty() && !lc.emit_seq.is_empty() {
        // Direct unit-test callers pass an empty `live` buffer.
        live.extend(lc.emit_seq.iter().map(|&li| li as usize).filter(|&li| li == 0 || forward[lc.mblocks[li].id as usize] == lc.mblocks[li].id));
        place_edge_blocks(lc, forward, edits, selects, live, fallthrough_repair());
    }
    let inst_locs = em.inst_locs;
    let dbg = !inst_locs.is_empty();
    let total_labels = label_off.len();

    // Count multi-instruction integer constant sites so `int_const` only pays
    // for a literal-pool entry when it saves bytes.
    em.const_uses.clear();
    {
        let mut bump_const = |bits: u64, sz: Size| {
            let bits = if sz == Size::W { bits & 0xffff_ffff } else { bits };
            let cost = const_cost(bits, sz);
            if cost == 2 || cost == 3 {
                let is_w = sz == Size::W;
                if let Some(e) = em.const_uses.iter_mut().find(|e| e.0 == bits && e.1 == is_w) {
                    e.2 = e.2.saturating_add(1);
                } else if em.const_uses.len() < 64 {
                    em.const_uses.push((bits, is_w, 1));
                }
            }
        };
        if let Some(plan) = shrink {
            for pb in &plan.pre_blocks {
                for &(_, mi) in &pb.insts {
                    if let MInst::LoadConst { sz, value, .. } = mi {
                        bump_const(value, sz);
                    }
                }
            }
            for op in &plan.deferred {
                if let shrink_wrap::DeferredOp::Inst(MInst::LoadConst { sz, value, .. }) = *op {
                    bump_const(value, sz);
                }
            }
            for &li in &plan.post_blocks {
                let mb = &lc.mblocks[li];
                for i in mb.start..mb.end {
                    if let MInst::LoadConst { sz, value, .. } = lc.insts[i as usize] {
                        bump_const(value, sz);
                    }
                }
            }
        } else {
            for &li in live.iter() {
                let mb = &lc.mblocks[li];
                for i in mb.start..mb.end {
                    if let MInst::LoadConst { sz, value, .. } = lc.insts[i as usize] {
                        bump_const(value, sz);
                    }
                }
            }
        }
        for e in edits {
            if let Loc::Remat(v) = e.from
                && let Some(&di) = em.remat_def.get(v as usize)
                && di != NONE
                && let MInst::LoadConst { sz, value, .. } = lc.insts[di as usize]
            {
                bump_const(value, sz);
            }
        }
    }

    // Emit shrink-wrapped pre-prologue blocks, then the deferred prologue and
    // any sunk callee-save moves/spills/addresses.
    let min_off: u32;
    if let Some(plan) = shrink {
        em.in_pre_prologue = true;
        for (ppos, pb) in plan.pre_blocks.iter().enumerate() {
            let mb = &lc.mblocks[pb.orig_li];
            let block_start = em.code.len() as u32;
            label_off[pb.emit_label as usize] = block_start;
            em.bound[pb.emit_label as usize] = block_start;
            em.cold = lc.cold_ids.get(mb.id as usize).copied().unwrap_or(false);
            em.cur_src_block = if em.cold || (mb.id as usize) >= lc.order.len() { NONE } else { lc.order[mb.id as usize].index() as u32 };
            em.block_cold.push((block_start, u8::from(em.cold)));
            if dbg || !lc.block_locs.is_empty() {
                em.cur_row = 0;
                let loc = match lc.block_locs.get(mb.id as usize) {
                    Some(&loc) if loc != 0 => loc,
                    _ => inst_locs.get(mb.start as usize..mb.end as usize).and_then(|l| l.iter().copied().find(|&l| l != 0)).unwrap_or(0),
                };
                if !em.code.is_empty() {
                    em.row(loc);
                }
            }
            em.copies = [NO_COPY; 64];
            em.copies_active = 0;
            em.copy_sources = 0;
            em.last_cmp = None;
            em.constants.known = 0;
            em.far_base = None;
            em.page_base = None;
            em.blk_end = mb.end;
            let next = plan.pre_blocks.get(ppos + 1).map_or(plan.prologue_label, |n| n.emit_label);
            let mut pek = 0usize;
            let mut psk = 0usize;
            let mut idx = 0usize;
            while idx < pb.insts.len() {
                let (orig_i, mi) = pb.insts[idx];
                em.at = orig_i;
                if dbg {
                    em.row(inst_locs[orig_i as usize]);
                }
                while pek < pb.edits.len() && pb.edits[pek].gap <= orig_i {
                    let e = pb.edits[pek];
                    em.last_cmp = None;
                    let vec = e.class == RegClass::Vector;
                    match (e.from, e.to) {
                        (Loc::Reg(a), Loc::Reg(b)) if is_fpr(a) == is_fpr(b) => em.copy(b, a),
                        (Loc::Remat(v), to) => em.remat(v, to)?,
                        (_, Loc::Reg(b)) => {
                            em.cp_def(b);
                            em.emit_edit(e.from, e.to, vec)?;
                        }
                        _ => em.emit_edit(e.from, e.to, vec)?,
                    }
                    pek += 1;
                }
                while psk < pb.selects.len() && pb.selects[psk].gap <= orig_i {
                    let s = pb.selects[psk];
                    if let edge_csel::SelSrc::Temp(t, v) = s.src {
                        em.remat(v, Loc::Reg(t))?;
                        em.last_cmp = None;
                    }
                    let smi = s.inst();
                    em.track_flags(&smi);
                    em.emit_inst(&smi, next, &plan.pre_forward, &lc.jt_targets)?;
                    em.cp_after(&smi);
                    psk += 1;
                }
                // Fuse `cmp r, #0; b.eq/b.ne` into `cbz/cbnz` when adjacent.
                if idx + 2 == pb.insts.len()
                    && is_compare(&mi)
                    && pb.edits.get(pek).is_none_or(|e| e.gap > pb.insts[idx + 1].0)
                    && pb.selects.get(psk).is_none_or(|s| s.gap > pb.insts[idx + 1].0)
                    && let Some(br) = em.zero_test(&mi, &pb.insts[idx + 1].1)
                {
                    em.emit_inst(&br, next, &plan.pre_forward, &lc.jt_targets)?;
                    em.last_cmp = None;
                    idx += 2;
                    continue;
                }
                // As in the body after the prologue, consecutive selects
                // can share their comparison until flags or inputs change.
                if is_compare(&mi) {
                    if em.last_cmp == Some(mi) {
                        idx += 1;
                        continue;
                    }
                    em.last_cmp = Some(mi);
                } else {
                    em.track_flags(&mi);
                }
                match mi {
                    MInst::Mov { rd, rm: rn } | MInst::FMov { rd, rn } | MInst::VMov { rd, rn } => {
                        em.copy(rd.to_preg(), rn.to_preg());
                    }
                    MInst::LoadConst { sz, rd, value } => em.int_const(hw(rd.to_preg()), value, sz),
                    _ => {
                        em.emit_inst(&mi, next, &plan.pre_forward, &lc.jt_targets)?;
                        em.cp_after(&mi);
                    }
                }
                idx += 1;
            }
            // Flush any trailing edits/selects whose gap was on a skipped tail inst.
            while pek < pb.edits.len() {
                let e = pb.edits[pek];
                let vec = e.class == RegClass::Vector;
                match (e.from, e.to) {
                    (Loc::Reg(a), Loc::Reg(b)) if is_fpr(a) == is_fpr(b) => em.copy(b, a),
                    (Loc::Remat(v), to) => em.remat(v, to)?,
                    _ => em.emit_edit(e.from, e.to, vec)?,
                }
                pek += 1;
            }
        }
        em.in_pre_prologue = false;
        let pro_at = em.code.len() as u32;
        label_off[plan.prologue_label as usize] = pro_at;
        em.bound[plan.prologue_label as usize] = pro_at;
        em.prologue();
        em.copies = [NO_COPY; 64];
        em.copies_active = 0;
        em.copy_sources = 0;
        em.last_cmp = None;
        em.constants.known = 0;
        em.far_base = None;
        em.page_base = None;
        for op in &plan.deferred {
            match *op {
                shrink_wrap::DeferredOp::Inst(mi) => match mi {
                    MInst::Mov { rd, rm: rn } | MInst::FMov { rd, rn } | MInst::VMov { rd, rn } => {
                        em.copy(rd.to_preg(), rn.to_preg());
                    }
                    MInst::LoadConst { sz, rd, value } => em.int_const(hw(rd.to_preg()), value, sz),
                    _ => {
                        em.emit_inst(&mi, NONE, forward, &lc.jt_targets)?;
                    }
                },
                shrink_wrap::DeferredOp::Edit(e) => {
                    let vec = e.class == RegClass::Vector;
                    match (e.from, e.to) {
                        (Loc::Reg(a), Loc::Reg(b)) if is_fpr(a) == is_fpr(b) => em.copy(b, a),
                        (Loc::Remat(v), to) => em.remat(v, to)?,
                        _ => em.emit_edit(e.from, e.to, vec)?,
                    }
                }
            }
        }
        min_off = em.code.len() as u32;
    } else {
        em.prologue();
        min_off = em.code.len() as u32;
    }

    let post_live: &[usize] = shrink.map_or(live.as_slice(), |p| p.post_blocks.as_slice());
    let mut ek;
    // Branch predecessors of each block (after forwarding): a block entered
    // only from the block emitted before it starts with that block's flags.
    npreds.clear();
    npreds.resize(total_labels, 0);
    let targets_of = |mb: &crate::lower::MBlock, out: &mut Vec<u32>| {
        out.clear();
        for i in mb.start..mb.end {
            match lc.insts[i as usize] {
                MInst::Jump { target } => out.push(forward[target as usize]),
                // (Not the landing pad: nothing of this block's state
                // holds there.)
                MInst::Invoke { normal, .. } => out.push(forward[normal as usize]),
                MInst::CondBr { taken, not_taken, .. } => {
                    out.push(forward[taken as usize]);
                    out.push(forward[not_taken as usize]);
                }
                MInst::CmpBr3 { eq, lt, gt } => {
                    out.push(forward[eq as usize]);
                    out.push(forward[lt as usize]);
                    out.push(forward[gt as usize]);
                }
                MInst::JumpTable { start, len, .. } => {
                    for k in start..start + len {
                        out.push(forward[lc.jt_targets[k as usize] as usize]);
                    }
                }
                _ => {}
            }
        }
    };
    // Block id -> index in `mblocks`.
    index_of.clear();
    index_of.resize(total_labels, NONE);
    for (li, mb) in lc.mblocks.iter().enumerate() {
        if let Some(x) = index_of.get_mut(mb.id as usize) {
            *x = li as u32;
        }
    }
    // A test copied into a jump to it (see below) branches from the jump's
    // block to its sides too, without the flags or registers of the test.
    // (Its sides and its index in `mblocks`.)
    let long_branches = em.long_branches;
    let copied_test = |mb: &crate::lower::MBlock, next: u32| {
        let Some(&MInst::Jump { target }) = lc.insts[mb.start as usize..mb.end as usize].last() else { return None };
        let t = forward[target as usize];
        let (a, b, _) = copyable_test(lc, forward, edits, index_of, t, selects).filter(|_| t != next && !long_branches)?;
        (a == next || b == next).then(|| (a, b, index_of[t as usize]))
    };
    tg.clear();
    for (pos, &li) in post_live.iter().enumerate() {
        let mb = &lc.mblocks[li];
        targets_of(mb, tg);
        let next = post_live.get(pos + 1).map_or(NONE, |&n| lc.mblocks[n].id);
        if let Some((a, b, _)) = copied_test(mb, next) {
            tg.extend([a, b]);
        }
        for &t in tg.iter() {
            npreds[t as usize] += 1;
        }
    }
    // Returns in hot blocks that restore the frame themselves. A lone `ret`
    // block is skipped (redirected to the first epilogue) only after an
    // epilogue has been emitted and when nothing falls through into it.
    em.hot_returns = 0;
    let mut seen_epilogue = false;
    for (pos, &li) in post_live.iter().enumerate() {
        let mb = &lc.mblocks[li];
        if mb.end > mb.start && matches!(lc.insts[mb.end as usize - 1], MInst::Ret { .. }) {
            let k = edits.partition_point(|e| e.gap < mb.start);
            let alone = mb.end - mb.start == 1 && !(k < edits.len() && edits[k].gap <= mb.start);
            let falls_in = (pos == 0 && shrink.is_some()) || (pos > 0 && {
                let prev = &lc.mblocks[post_live[pos - 1]];
                (prev.end > prev.start
                    && match lc.insts[prev.end as usize - 1] {
                        MInst::Jump { target } => forward[target as usize] == mb.id,
                        MInst::Invoke { normal, noreturn: false, .. } => forward[normal as usize] == mb.id,
                        MInst::CondBr { taken, not_taken, .. } => {
                            forward[taken as usize] == mb.id || forward[not_taken as usize] == mb.id
                        }
                        MInst::CmpBr3 { eq, lt, gt } => {
                            forward[eq as usize] == mb.id || forward[lt as usize] == mb.id || forward[gt as usize] == mb.id
                        }
                        _ => false,
                    })
                    || copied_test(prev, mb.id).is_some()
            });
            if !alone || !seen_epilogue || em.long_branches || falls_in {
                seen_epilogue = true;
                if !lc.cold_ids.get(mb.id as usize).copied().unwrap_or(false) {
                    em.hot_returns += 1;
                }
            }
        }
    }
    // A landing pad can also have ordinary predecessors; an unwind edge
    // invalidates any register state inherited from the preceding block.
    pads.clear();
    pads.resize(total_labels, false);
    for mb in &lc.mblocks {
        if mb.end > mb.start
            && let MInst::Invoke { pad, .. } = lc.insts[mb.end as usize - 1]
        {
            pads[forward[pad as usize] as usize] = true;
        }
    }
    // Forward DAG propagation of known 64-bit register constants across all
    // already-emitted predecessors (incorporating equality-edge facts).
    let entry_id = post_live.first().map_or(NONE, |&li| lc.mblocks[li].id);
    in_const.clear();
    in_const.resize(total_labels, IntConstants::default());
    let mut seen_preds = vec![0u32; total_labels];
    prev_targets.clear();
    let mut seen_loop = vec![false; lc.loop_parent.len()];
    let mut owner = Vec::new();
    if !seen_loop.is_empty() {
        owner.resize(lc.mblocks.len(), NONE);
        let mut at = NONE;
        for (li, mb) in lc.mblocks.iter().enumerate() {
            if let Some(b) = lc.order.get(mb.id as usize) {
                at = b.index() as u32;
            }
            owner[li] = at;
        }
    }
    let mut falls_in = true;
    let mut prev_fallthrough_ir_block = NONE;
    for (pos, &li) in post_live.iter().enumerate() {
        let mb = &lc.mblocks[li];
        let inherits = pos > 0 && npreds[mb.id as usize] == 1 && prev_targets.contains(&mb.id) && !pads[mb.id as usize];
        if !inherits {
            em.far_base = None;
            em.page_base = None;
        }
        em.blk_end = mb.end;
        ek = edits.partition_point(|e| e.gap < mb.start);
        // A block that only traps: one per function. Later ones are the
        // first one, when nothing falls through to them.
        if mb.end - mb.start == 1
            && matches!(lc.insts[mb.start as usize], MInst::Trap { code, .. } if code < forge_ir::TRAP_BRK_IMM)
            && !(ek < edits.len() && edits[ek].gap <= mb.start)
        {
            if em.trap_at == NONE {
                em.trap_at = em.code.len() as u32;
            } else if !em.long_branches && !falls_in {
                label_off[mb.id as usize] = em.trap_at;
                em.bound[mb.id as usize] = em.trap_at;
                em.last_cmp = None;
                prev_targets.clear();
                continue;
            }
        }
        // A block that only returns, when nothing falls through to it, is
        // the epilogue emitted before: branches to it go there, instead
        // of to a branch to it (or to another copy of a short epilogue).
        if mb.end - mb.start == 1
            && matches!(lc.insts[mb.start as usize], MInst::Ret { .. })
            && !(ek < edits.len() && edits[ek].gap <= mb.start)
            && em.epilogue_at != NONE
            && !em.long_branches
            && !falls_in
        {
            label_off[mb.id as usize] = em.epilogue_at;
            em.bound[mb.id as usize] = em.epilogue_at;
            em.last_cmp = None;
            prev_targets.clear();
            continue;
        }
        let block_start = em.code.len() as u32;
        label_off[mb.id as usize] = block_start;
        em.cold = lc.cold_ids.get(mb.id as usize).copied().unwrap_or(false);
        let is_main = (mb.id as usize) < lc.order.len();
        let ir_block = if is_main {
            lc.order[mb.id as usize].index() as u32
        } else {
            owner.get(li).copied().unwrap_or(NONE)
        };
        em.cur_src_block = if em.cold { NONE } else { ir_block };
        if !em.cold && is_main && !seen_loop.is_empty() {
            let mut l = lc.loop_of.get(ir_block as usize).copied().unwrap_or(NONE);
            while l != NONE {
                if !seen_loop[l as usize] && (!falls_in || !block_in_loop(lc, prev_fallthrough_ir_block, l)) {
                    loop_header_of[mb.id as usize] = l;
                }
                l = lc.loop_parent.get(l as usize).copied().unwrap_or(NONE);
            }
        }
        let in_loop = lc.order.get(mb.id as usize)
            .and_then(|b| lc.loop_of.get(b.index()))
            .is_some_and(|&l| l != NONE)
            || (mb.id as usize >= lc.order.len()
                && mb.end > mb.start
                && matches!(lc.insts[mb.end as usize - 1], MInst::Jump { target }
                    if lc.order.get(forward[target as usize] as usize)
                        .and_then(|b| lc.loop_of.get(b.index()))
                        .is_some_and(|&l| l != NONE)));
        em.block_cold.push((em.code.len() as u32, u8::from(em.cold) | (u8::from(in_loop) << 1)));
        em.bound[mb.id as usize] = em.code.len() as u32;
        // A line-table row where the block starts, whatever the row
        // before it is (code moves after emission, block by block): the
        // block's location, or the first one of its instructions. (The
        // prologue keeps the function's line.)
        if dbg || !lc.block_locs.is_empty() {
            em.cur_row = 0;
            // The entry block starts with `lower_params` and debug-variable prelude
            // stores at loc == 0; keep them on the function's own line so
            // `prologue_end` lands on the first body statement after argument spills.
            if mb.id != entry_id || !dbg {
                let loc = match lc.block_locs.get(mb.id as usize) {
                    Some(&loc) if loc != 0 => loc,
                    _ => inst_locs.get(mb.start as usize..mb.end as usize).and_then(|l| l.iter().copied().find(|&l| l != 0)).unwrap_or(0),
                };
                if !em.code.is_empty() {
                    em.row(loc);
                }
            }
        }
        let next = post_live.get(pos + 1).map_or(NONE, |&n| lc.mblocks[n].id);
        let all_preds_seen = mb.id != entry_id
            && !pads[mb.id as usize]
            && npreds[mb.id as usize] > 0
            && seen_preds[mb.id as usize] == npreds[mb.id as usize];
        if !inherits {
            em.copies = [NO_COPY; 64];
            em.copies_active = 0;
            em.copy_sources = 0;
            em.last_cmp = None;
        }
        if all_preds_seen {
            em.constants = in_const[mb.id as usize];
        } else if !inherits {
            em.constants.known = 0;
        }
        targets_of(mb, prev_targets);
        let mut last_cond_br: Option<MInst> = None;
        let mut did_copied_test: Option<(u32, u32)> = None;
        let mut skip_at = NONE;
        // Post-index increments already absorbed (and skipped) by an earlier
        // access's fused word.
        let mut wb_skip: smallvec::SmallVec<[u32; 4]> = smallvec::SmallVec::new();
        // Pre-index writebacks deferred to their access:
        // `(increment pos, access pos, fused word)`.
        let mut deferred: smallvec::SmallVec<[(u32, u32, u32); 4]> = smallvec::SmallVec::new();
        // Constants materialized straight into the registers of the block
        // parameters they are passed to (see `const_arg_forward`): the
        // register the allocator gave them, their vreg.
        let mut fwd: smallvec::SmallVec<[(PReg, u32); 4]> = smallvec::SmallVec::new();
        for i in mb.start..mb.end {
            em.at = i;
            // A line-table row where the source location changes.
            if dbg {
                em.row(inst_locs[i as usize]);
                if let Some(stores) = &mut em.debug_stores
                    && (mb.id != entry_id || i + 1 == mb.end || lc.insts[i as usize].is_call())
                {
                    stores.stop(em.code.len() as u32);
                }
            }
            while ek < edits.len() && edits[ek].gap < i {
                ek += 1;
            }
            let gap_start = ek;
            let mut gap_end = ek;
            while gap_end < edits.len() && edits[gap_end].gap == i {
                gap_end += 1;
            }
            while ek < gap_end {
                em.last_cmp = None;
                let e = edits[ek];
                let vec = e.class == RegClass::Vector;
                if i + 1 == mb.end
                    && let Loc::Reg(a) = e.from
                    && let Some(&(_, v)) = fwd.iter().find(|x| x.0 == a)
                {
                    em.remat(v, e.to)?;
                    ek += 1;
                    continue;
                }
                // Two reloads from, or two stores to, neighbouring spill
                // slots: one ldp / stp.
                if ek + 1 < gap_end
                    && let Some(word) = em.pair_edits(&edits[gap_start..gap_end], ek - gap_start)
                {
                    em.put(word);
                    ek += 2;
                    continue;
                }
                match (e.from, e.to) {
                    (Loc::Reg(a), Loc::Reg(b)) if is_fpr(a) == is_fpr(b) => {
                        em.copy(b, a);
                    }
                    (Loc::Remat(v), to) => em.remat(v, to)?,
                    (Loc::RematBase(v, base), to) => em.remat_base(v, base, to)?,
                    (_, Loc::Reg(b)) => {
                        em.cp_def(b);
                        em.emit_edit(e.from, e.to, vec)?;
                    }
                    _ => em.emit_edit(e.from, e.to, vec)?,
                }
                ek += 1;
            }
            // Selects before the branch (after the allocator's moves).
            if i + 1 == mb.end && edge_csel::has_selects(selects, i) {
                let k = selects.partition_point(|s| s.gap < i);
                for s in selects[k..].iter().take_while(|s| s.gap == i) {
                    if let edge_csel::SelSrc::Temp(t, v) = s.src {
                        em.remat(v, Loc::Reg(t))?;
                        em.last_cmp = None;
                    }
                    let mi = s.inst();
                    em.track_flags(&mi);
                    if let MInst::CSel { op: CselOp::Csel, sz, rd, rn, rm, .. } = mi
                        && rd != zr()
                        && let (Some(v1), Some(v2)) = (em.constants.get(rn.to_preg()), em.constants.get(rm.to_preg()))
                        && {
                            let mask = if sz == Size::W { 0xffff_ffff } else { u64::MAX };
                            (v1 & mask) == (v2 & mask) && const_cost(v1 & mask, sz) <= 1
                        }
                    {
                        let mask = if sz == Size::W { 0xffff_ffff } else { u64::MAX };
                        em.int_const(hw(rd.to_preg()), v1 & mask, sz);
                    } else {
                        em.emit_inst(&mi, next, forward, &lc.jt_targets)?;
                        em.cp_after(&mi);
                    }
                }
            }
            let mi = lc.insts[i as usize];
            if let Some(pos) = deferred.iter().position(|&(_, j, _)| i == j) {
                let (at, _, word) = deferred.remove(pos);
                em.track_flags(&mi);
                em.track_flags(&lc.insts[at as usize]);
                em.cp_after(&mi);
                em.cp_after(&lc.insts[at as usize]);
                em.put(word);
                continue;
            }
            if i == skip_at {
                skip_at = NONE;
                continue;
            }
            if let Some(pos) = wb_skip.iter().position(|&j| i == j) {
                wb_skip.remove(pos);
                continue;
            }
            if skip_at == NONE
                && let Some((j, word, bump_first)) = writeback_at(lc, edits, ek, i, mb.end, !em.no_bumped)
                && !wb_skip.contains(&j)
                && !deferred.iter().any(|&(at, target, _)| at == j || target == j)
            {
                if bump_first {
                    deferred.push((i, j, word));
                } else {
                    em.track_flags(&mi);
                    em.track_flags(&lc.insts[j as usize]);
                    em.cp_after(&mi);
                    em.cp_after(&lc.insts[j as usize]);
                    em.put(word);
                    wb_skip.push(j);
                }
                continue;
            }
            let pending_writeback = !wb_skip.is_empty() || !deferred.is_empty();
            // A constant whose register is written again before any read
            // (a hoisted constant whose interval was split right away).
            if let MInst::LoadConst { rd, .. } = mi
                && overwritten_before_read(lc, &edits[ek..], i + 1, mb.end, rd.to_preg())
            {
                continue;
            }
            if let MInst::LoadConst { rd, value, .. } = mi
                && !em.no_const_forward
                && let Some(v) = const_arg_forward(lc, em.remat_def, em.arg_only, edits, i, mb, rd.to_preg(), value, em.infos)
            {
                fwd.push((rd.to_preg(), v));
                continue;
            }
            // Compute a value and its comparison in one flag-setting ALU
            // instruction. A comparison of the result with zero can share N/Z
            // only when the subsequent condition cannot observe carry/overflow.
            if skip_at == NONE && !pending_writeback
                && let Some((j, fused, exact)) = alu_compare_at(lc, &edits[ek..], i, mb.end)
            {
                em.emit_inst(&fused, next, forward, &lc.jt_targets)?;
                em.cp_after(&mi);
                em.last_cmp = exact.then_some(lc.insts[j as usize]);
                skip_at = j;
                continue;
            }
            // A compare identical to the last one, with neither the flags
            // nor its registers changed since, is redundant (`a < b` then
            // `a == b` on the same operands, as in tuple comparisons).
            if is_compare(&mi) {
                if em.last_cmp == Some(mi) {
                    continue;
                }
                // Fold `tst rn, #mask; b.eq/b.ne` when `rn` holds a known constant.
                if i + 2 == mb.end
                    && skip_at == NONE
                    && !pending_writeback
                    && edits.get(ek).is_none_or(|e| e.gap != i + 1)
                    && !edge_csel::has_selects(selects, i + 1)
                    && let MInst::AluRRImmLogic { op: AluOp::Ands, sz, rd, rn, bits } = mi
                    && rd == zr()
                    && let Some(val) = em.constants.get(rn.to_preg())
                    && let Some(mask) = decode_logical_imm(bits, sz)
                    && let MInst::CondBr { kind: CondBrKind::Cond(c @ (Cond::Eq | Cond::Ne)), taken, not_taken } = lc.insts[i as usize + 1]
                {
                    let masked = if sz == Size::W { (val as u32 & mask as u32) as u64 } else { val & mask };
                    let take = if c == Cond::Eq { masked == 0 } else { masked != 0 };
                    let jump = MInst::Jump { target: if take { taken } else { not_taken } };
                    em.emit_inst(&jump, next, forward, &lc.jt_targets)?;
                    em.last_cmp = None;
                    skip_at = i + 1;
                    continue;
                }
                // With a register that holds zero, the block's last compare
                // and its branch (with no move between them) are one `cbz`.
                if i + 2 == mb.end
                    && skip_at == NONE
                    && !pending_writeback
                    && edits.get(ek).is_none_or(|e| e.gap != i + 1)
                    && !edge_csel::has_selects(selects, i + 1)
                    && let Some(br) = em.zero_test(&mi, &lc.insts[i as usize + 1])
                {
                    em.emit_inst(&br, next, forward, &lc.jt_targets)?;
                    last_cond_br = Some(br);
                    em.last_cmp = None;
                    skip_at = i + 1;
                    continue;
                }
                em.emit_inst(&mi, next, forward, &lc.jt_targets)?;
                em.cp_after(&mi);
                em.last_cmp = Some(mi);
                continue;
            }
            // A jump to a block that is only a test (a loop entered at
            // the test below its body), one of whose sides is the next
            // block: the test is copied here and falls through, instead of
            // two taken branches to get there.
            if let MInst::Jump { .. } = mi
                && i + 1 == mb.end
                && let Some((a, b, ti)) = copied_test(mb, next)
            {
                did_copied_test = Some((a, b));
                let tb = &lc.mblocks[ti as usize];
                // (A compare with the zero the moves above just set, as
                // the index of a loop that starts at zero: one `cbz`.)
                let (cmp, br) = (lc.insts[tb.start as usize], lc.insts[tb.end as usize - 1]);
                if tb.end - tb.start == 2
                    && let Some(z) = em.zero_test(&cmp, &br)
                {
                    em.emit_inst(&z, next, forward, &lc.jt_targets)?;
                } else {
                    for j in tb.start..tb.end {
                        em.emit_inst(&lc.insts[j as usize], next, forward, &lc.jt_targets)?;
                    }
                }
                em.last_cmp = None;
                continue;
            }
            if repeated_extension(lc, edits, i, mb.start) {
                continue;
            }
            em.track_flags(&mi);
            match mi {
                MInst::Mov { rd, rm: rn } | MInst::FMov { rd, rn } | MInst::VMov { rd, rn } => {
                    em.copy(rd.to_preg(), rn.to_preg());
                }
                MInst::LoadConst { sz, rd, value } => em.int_const(hw(rd.to_preg()), value, sz),
                MInst::Bfm { signed, sz, rd, rn, immr, imms } => {
                    if rd != zr()
                        && let Some(val) = em.constants.get(rn.to_preg())
                        && let Some(res) = eval_bfm_const(signed, sz, val, immr, imms)
                        && const_cost(res, sz) <= 1
                    {
                        em.int_const(hw(rd.to_preg()), res, sz);
                    } else {
                        em.emit_inst(&mi, next, forward, &lc.jt_targets)?;
                        em.cp_after(&mi);
                    }
                }
                MInst::CSel { op, sz, cond, rd, rn, rm } => {
                    let mask = if sz == Size::W { 0xffff_ffff } else { u64::MAX };
                    let c1 = em.constants.get(rn.to_preg()).map(|v| v & mask);
                    let c2 = em.constants.get(rm.to_preg()).map(|v| v & mask);
                    if op == CselOp::Csel
                        && rd != zr()
                        && let (Some(v1), Some(v2)) = (c1, c2)
                        && v1 == v2
                        && const_cost(v1, sz) <= 1
                    {
                        em.int_const(hw(rd.to_preg()), v1, sz);
                    } else if op == CselOp::Csel && rd != zr() && rn == rm && sz == Size::X {
                        em.copy(rd.to_preg(), rn.to_preg());
                    } else {
                        let rn = if c1 == Some(0) { zr() } else { rn };
                        let rm = if c2 == Some(0) { zr() } else { rm };
                        let mi2 = MInst::CSel { op, sz, cond, rd, rn, rm };
                        em.emit_inst(&mi2, next, forward, &lc.jt_targets)?;
                        em.cp_after(&mi2);
                    }
                }
                MInst::CondBr { kind, taken, not_taken } => {
                    let folded = match kind {
                        CondBrKind::Zero(r, sz) => em.constants.get(r.to_preg()).map(|v| {
                            let z = if sz == Size::W { v as u32 == 0 } else { v == 0 };
                            if z { taken } else { not_taken }
                        }),
                        CondBrKind::NotZero(r, sz) => em.constants.get(r.to_preg()).map(|v| {
                            let nz = if sz == Size::W { v as u32 != 0 } else { v != 0 };
                            if nz { taken } else { not_taken }
                        }),
                        CondBrKind::TestBit(r, bit, set) => em.constants.get(r.to_preg()).map(|v| {
                            let b = (v >> bit) & 1 != 0;
                            if b == set { taken } else { not_taken }
                        }),
                        CondBrKind::Cond(_) => None,
                    };
                    if let Some(target) = folded {
                        em.emit_inst(&MInst::Jump { target }, next, forward, &lc.jt_targets)?;
                    } else {
                        last_cond_br = Some(mi);
                        em.emit_inst(&mi, next, forward, &lc.jt_targets)?;
                    }
                    em.cp_after(&mi);
                }
                _ => {
                    em.emit_inst(&mi, next, forward, &lc.jt_targets)?;
                    em.cp_after(&mi);
                }
            }
        }
        debug_assert!(wb_skip.is_empty() && deferred.is_empty(), "pending writeback at block end: {wb_skip:?} {deferred:?}");
        let mut prop = |tgt: u32, c: &IntConstants| {
            let t = tgt as usize;
            if seen_preds[t] == 0 {
                in_const[t] = *c;
            } else {
                in_const[t].intersect(c);
            }
            seen_preds[t] += 1;
        };
        if let Some((a, b)) = did_copied_test {
            let empty = IntConstants::default();
            for &t in prev_targets.iter() {
                prop(t, &empty);
            }
            prop(a, &empty);
            prop(b, &empty);
        } else {
            let fact = if let Some(MInst::CondBr { kind, taken, not_taken }) = last_cond_br {
                let (tk, ft) = (forward[taken as usize], forward[not_taken as usize]);
                if tk != ft {
                    match kind {
                        CondBrKind::NotZero(r, Size::X) => Some((ft, r.to_preg(), 0u64)),
                        CondBrKind::Zero(r, Size::X) => Some((tk, r.to_preg(), 0u64)),
                        CondBrKind::Cond(cc @ (Cond::Eq | Cond::Ne)) => match em.last_cmp {
                            Some(MInst::AluRRImm12 { op: op @ (AluOp::Subs | AluOp::Adds), sz: Size::X, rd, rn, imm, lsl12 })
                                if rd == zr() =>
                            {
                                let raw = if lsl12 { u64::from(imm) << 12 } else { u64::from(imm) };
                                let val = if op == AluOp::Subs { raw } else { raw.wrapping_neg() };
                                let tgt = if cc == Cond::Eq { tk } else { ft };
                                Some((tgt, rn.to_preg(), val))
                            }
                            Some(MInst::AluRRR { op: AluOp::Subs, sz: Size::X, rd, rn, rm })
                                if rd == zr() =>
                            {
                                let tgt = if cc == Cond::Eq { tk } else { ft };
                                match em.constants.get(rm.to_preg()) {
                                    Some(v) => Some((tgt, rn.to_preg(), v)),
                                    None => em.constants.get(rn.to_preg()).map(|v| (tgt, rm.to_preg(), v)),
                                }
                            }
                            _ => None,
                        },
                        _ => None,
                    }
                } else {
                    None
                }
            } else {
                None
            };
            for &t in prev_targets.iter() {
                if let Some((ftgt, r, v)) = fact && t == ftgt {
                    let mut c = em.constants;
                    c.set(r, Some(v));
                    prop(t, &c);
                } else {
                    prop(t, &em.constants);
                }
            }
        }
        // An empty block can still be a branch target. It falls through
        // even when the instruction before its label ends control flow.
        let end = em.pos();
        falls_in = end == block_start || (end != em.dead_end && !starts_run(em.code, end));
        if end > block_start {
            prev_fallthrough_ir_block = ir_block;
            if !em.cold && is_main && !seen_loop.is_empty() {
                let mut l = lc.loop_of.get(ir_block as usize).copied().unwrap_or(NONE);
                while l != NONE {
                    seen_loop[l as usize] = true;
                    l = lc.loop_parent.get(l as usize).copied().unwrap_or(NONE);
                }
            }
        }
    }
    em.in_pre_prologue = false;
    Ok(min_off)
}

/// Evaluates `UBFM`/`SBFM` on a known constant input `val`.
fn eval_bfm_const(signed: bool, sz: Size, val: u64, immr: u8, imms: u8) -> Option<u64> {
    let w = sz.bits();
    let r = u32::from(immr);
    let s = u32::from(imms);
    if r >= w || s >= w {
        return None;
    }
    let mask = if w == 32 { 0xffff_ffff } else { u64::MAX };
    let src = val & mask;
    let res = if s >= r {
        let width = s - r + 1;
        let field = (src >> r) & if width == 64 { u64::MAX } else { (1u64 << width) - 1 };
        if signed {
            if width == 64 { field } else { (((field << (64 - width)) as i64) >> (64 - width)) as u64 & mask }
        } else {
            field
        }
    } else {
        let width = s + 1;
        let shift = w - r;
        let field = src & ((1u64 << width) - 1);
        let ext = if signed {
            (((field << (64 - width)) as i64) >> (64 - width)) as u64
        } else {
            field
        };
        ext.wrapping_shl(shift) & mask
    };
    Some(res)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CopyKind {
    Int,
    Float,
    Vector,
}

/// Destination register of `mi` that writes `src` and can be redirected to `dst`
/// without changing semantics (inputs are all read before the result is written).
fn copyable_result_for(mi: &mut MInst, src: PReg, dst: PReg, kind: CopyKind) -> Option<&mut Reg> {
    match kind {
        CopyKind::Int => match mi {
            MInst::AluRRR { rd, .. } | MInst::AluRRRShift { rd, .. } | MInst::AluRRRExt { rd, .. }
            | MInst::AluRRImm12 { rd, .. } | MInst::AluRRImmLogic { rd, .. } | MInst::AluRRRR { rd, .. }
            | MInst::BitRR { rd, .. } | MInst::Bfm { rd, .. } | MInst::Extr { rd, .. }
            | MInst::LoadConst { rd, .. } | MInst::Mov { rd, .. } | MInst::CSel { rd, .. }
            | MInst::Load { rd, .. } | MInst::StackAddr { rd, .. } | MInst::SymbolAddr { rd, .. }
            | MInst::MovFromFpu { rd, .. } | MInst::FpuToInt { rd, .. }
            | MInst::VecGetHi { rd, .. } | MInst::VecUmov { rd, .. } => (rd.to_preg() == src).then_some(rd),
            MInst::LoadAcquire { rt, .. } => (rt.to_preg() == src).then_some(rt),
            MInst::LoadPair { op: LoadOp::U32 | LoadOp::S32 | LoadOp::X64, rd1, rd2, .. } => {
                if rd1.to_preg() == src && rd2.to_preg() != src && rd2.to_preg() != dst {
                    Some(rd1)
                } else if rd2.to_preg() == src && rd1.to_preg() != src && rd1.to_preg() != dst {
                    Some(rd2)
                } else {
                    None
                }
            }
            _ => None,
        },
        CopyKind::Float => match mi {
            MInst::FpuRR { rd, .. } | MInst::FpuRRR { rd, .. } | MInst::FpuCsel { rd, .. }
            | MInst::FpuLoadConst { rd, .. } | MInst::FMov { rd, .. } | MInst::IntToFpu { rd, .. }
            | MInst::MovToFpu { rd, .. }
            | MInst::Load { op: LoadOp::F16 | LoadOp::F32 | LoadOp::F64, rd, .. } => {
                (rd.to_preg() == src).then_some(rd)
            }
            MInst::LoadPair { op: LoadOp::F32 | LoadOp::F64, rd1, rd2, .. } => {
                if rd1.to_preg() == src && rd2.to_preg() != src && rd2.to_preg() != dst {
                    Some(rd1)
                } else if rd2.to_preg() == src && rd1.to_preg() != src && rd1.to_preg() != dst {
                    Some(rd2)
                } else {
                    None
                }
            }
            _ => None,
        },
        CopyKind::Vector => match mi {
            MInst::FpuRR { rd, .. } | MInst::FpuRRR { rd, .. } | MInst::FpuCsel { rd, .. }
            | MInst::FpuLoadConst { rd, .. } | MInst::FMov { rd, .. } | MInst::IntToFpu { rd, .. }
            | MInst::MovToFpu { rd, .. }
            | MInst::VecRRR { rd, .. } | MInst::VecRR { rd, .. } | MInst::VecReduce { rd, .. }
            | MInst::VecShiftImm { rd, .. } | MInst::VecExt { rd, .. } | MInst::VecDupGpr { rd, .. }
            | MInst::VecDupElem { rd, .. } | MInst::VecFmulElem { rd, .. } | MInst::VecMulElem { rd, .. } | MInst::VecMull { rd, .. }
            | MInst::VecEorMul { rd, .. } | MInst::VecLoadConst { rd, .. } | MInst::VecLd1r { rd, .. }
            | MInst::VecLane0 { rd, .. } | MInst::VecAddv { rd, .. } | MInst::VecCnt { rd, .. }
            | MInst::VMov { rd, .. } | MInst::Load { rd, .. } => (rd.to_preg() == src).then_some(rd),
            MInst::LoadPair { op: LoadOp::F32 | LoadOp::F64 | LoadOp::Q128, rd1, rd2, .. } => {
                if rd1.to_preg() == src && rd2.to_preg() != src && rd2.to_preg() != dst {
                    Some(rd1)
                } else if rd2.to_preg() == src && rd1.to_preg() != src && rd1.to_preg() != dst {
                    Some(rd2)
                } else {
                    None
                }
            }
            _ => None,
        },
    }
}

#[derive(Clone, Copy)]
enum AllocSite {
    Inst(usize),
    Edit(usize),
}

/// Find the definition of `src` that can write `dst` directly. Nothing
/// between it and the copy may read or write either register.
fn copy_producer(
    recent: impl Iterator<Item = AllocSite>, lc: &LowerCtx, edits: &[Edit], src: PReg, dst: PReg, kind: CopyKind,
) -> Option<AllocSite> {
    let touches = |r| r == src || r == dst;
    let edit_ok = |c: RegClass| match kind {
        CopyKind::Int => c == RegClass::Int,
        CopyKind::Float => c == RegClass::Float,
        CopyKind::Vector => c == RegClass::Vector,
    };
    for site in recent {
        match site {
            AllocSite::Inst(j) => {
                let mut mi = lc.insts[j];
                if copyable_result_for(&mut mi, src, dst, kind).is_some() {
                    return Some(site);
                }
                if mi.is_call() || matches!(mi, MInst::Raw { .. } | MInst::Ret { .. } | MInst::TailCall { .. } | MInst::TailCallInd { .. } | MInst::Jump { .. }
                    | MInst::CondBr { .. } | MInst::CmpBr3 { .. } | MInst::Invoke { .. } | MInst::JumpTable { .. } | MInst::Trap { .. }) {
                    break;
                }
                let mut hit = false;
                mi.visit_operands_ref(&lc.call_infos, |r, _| hit |= touches(r.to_preg()));
                if hit { break; }
            }
            AllocSite::Edit(j) => {
                let e = edits[j];
                if edit_ok(e.class) && e.to == Loc::Reg(src) { return Some(site); }
                if e.from.read_reg().is_some_and(touches) || matches!(e.to, Loc::Reg(r) if touches(r)) { break; }
            }
        }
    }
    None
}

/// Coalesce a physical definition and a copy across up to 16 unrelated
/// instructions or allocator edits. Keep instruction indices intact for
/// rematerialization and branch fixups. A self-copy emits no code.
fn fold_result_copies(lc: &mut LowerCtx, edits: &mut Vec<Edit>) {
    const WINDOW: usize = 16;
    let mut recent_buf = [AllocSite::Inst(0); WINDOW];
    let mut k = 0usize;
    for mb in &lc.mblocks {
        let mut r_head = 0usize;
        let mut r_len = 0usize;
        if k > 0 && edits[k - 1].gap >= mb.start {
            k = edits.partition_point(|e| e.gap < mb.start);
        } else {
            while k < edits.len() && edits[k].gap < mb.start {
                k += 1;
            }
        }
        for i in mb.start..mb.end {
            let first = k;
            while k < edits.len() && edits[k].gap == i { k += 1; }
            for site in (first..k).map(AllocSite::Edit).chain(std::iter::once(AllocSite::Inst(i as usize))) {
                let copy = match site {
                    AllocSite::Inst(j) => match lc.insts[j] {
                        MInst::Mov { rd, rm } => Some((rd.to_preg(), rm.to_preg(), CopyKind::Int)),
                        MInst::FMov { rd, rn } => Some((rd.to_preg(), rn.to_preg(), CopyKind::Float)),
                        MInst::VMov { rd, rn } => Some((rd.to_preg(), rn.to_preg(), CopyKind::Vector)),
                        _ => None,
                    },
                    AllocSite::Edit(j) => match edits[j] {
                        Edit { to: Loc::Reg(d), from: Loc::Reg(s), class: RegClass::Int, .. } => Some((d, s, CopyKind::Int)),
                        Edit { to: Loc::Reg(d), from: Loc::Reg(s), class: RegClass::Float, .. } => Some((d, s, CopyKind::Float)),
                        Edit { to: Loc::Reg(d), from: Loc::Reg(s), class: RegClass::Vector, .. } => Some((d, s, CopyKind::Vector)),
                        _ => None,
                    },
                };
                if let Some((d, s, kind)) = copy {
                    if d == s { continue; }
                    let valid = is_ra_preg(d) && is_ra_preg(s) && match kind {
                        CopyKind::Int => !is_fpr(d) && !is_fpr(s),
                        CopyKind::Float | CopyKind::Vector => is_fpr(d) && is_fpr(s),
                    };
                    if valid {
                        let rev_iter = (0..r_len).rev().map(|o| recent_buf[(r_head + o) % WINDOW]);
                        if let Some(producer) = copy_producer(rev_iter, lc, edits, s, d, kind) {
                            let (start, rest) = match site {
                                AllocSite::Inst(_) => (i + 1, &edits[k..]),
                                AllocSite::Edit(j) => (i, &edits[j + 1..]),
                            };
                            if overwritten_before_read(lc, rest, start, mb.end.min(start.saturating_add(32)), s) {
                                match producer {
                                    AllocSite::Inst(j) => *copyable_result_for(&mut lc.insts[j], s, d, kind).unwrap() = Reg::preg(d),
                                    AllocSite::Edit(j) => edits[j].to = Loc::Reg(d),
                                }
                                match site {
                                    AllocSite::Inst(j) => lc.insts[j] = match kind {
                                        CopyKind::Int => MInst::Mov { rd: Reg::preg(d), rm: Reg::preg(d) },
                                        CopyKind::Float => MInst::FMov { rd: Reg::preg(d), rn: Reg::preg(d) },
                                        CopyKind::Vector => MInst::VMov { rd: Reg::preg(d), rn: Reg::preg(d) },
                                    },
                                    AllocSite::Edit(j) => edits[j].from = Loc::Reg(d),
                                }
                                continue;
                            }
                        }
                    }
                }
                if r_len == WINDOW {
                    recent_buf[r_head] = site;
                    r_head = (r_head + 1) % WINDOW;
                } else {
                    recent_buf[(r_head + r_len) % WINDOW] = site;
                    r_len += 1;
                }
            }
        }
    }
    edits.retain(|e| e.from != e.to);
}

fn loc_overlap(a: Loc, ca: RegClass, b: Loc, cb: RegClass) -> bool {
    match (a, b) {
        (Loc::Reg(r1), Loc::Reg(r2)) => r1 == r2,
        (Loc::Stack(s1), Loc::Stack(s2)) => {
            let n1 = if ca == RegClass::Vector { 2 } else { 1 };
            let n2 = if cb == RegClass::Vector { 2 } else { 1 };
            s1 < s2 + n2 && s2 < s1 + n1
        }
        (Loc::Scratch, Loc::Scratch) => true,
        _ => {
            if let (Some(r1), Loc::Reg(r2)) = (a.read_reg(), b) {
                r1 == r2
            } else if let (Loc::Reg(r1), Some(r2)) = (a, b.read_reg()) {
                r1 == r2
            } else {
                false
            }
        }
    }
}

fn edits_conflict(a: &Edit, b: &Edit) -> bool {
    a.from.uses_scratch()
        || a.to.uses_scratch()
        || b.from.uses_scratch()
        || b.to.uses_scratch()
        || loc_overlap(a.from, a.class, b.to, b.class)
        || loc_overlap(a.to, a.class, b.from, b.class)
        || loc_overlap(a.to, a.class, b.to, b.class)
}

fn spill_pair_direct(frame: &Frame, lo_slot: u32, size: i64) -> bool {
    let off = (frame.spill_base + 8 * lo_slot) as i64;
    if off % size != 0 {
        return false;
    }
    if off >= 0 && pair_fits(off, size) {
        return true;
    }
    if frame.needs_frame && frame.realign == 0 {
        let d = frame.locals as i64 + frame.cs_size as i64 - off;
        return d % size == 0 && (1..=64 * size).contains(&d);
    }
    false
}

fn edits_pair_compatible(a: &Edit, b: &Edit, frame: &Frame) -> bool {
    let vec = match (a.class == RegClass::Vector, b.class == RegClass::Vector) {
        (true, true) => true,
        (false, false) => false,
        _ => return false,
    };
    let (ra, s, rb, t) = match (a.from, a.to, b.from, b.to) {
        (Loc::Stack(s), Loc::Reg(ra), Loc::Stack(t), Loc::Reg(rb)) if ra != rb => (ra, s, rb, t),
        (Loc::Reg(ra), Loc::Stack(s), Loc::Reg(rb), Loc::Stack(t)) if !vec => (ra, s, rb, t),
        _ => return false,
    };
    if is_fpr(ra) != is_fpr(rb) || (vec && !is_fpr(ra)) || ra.0 >= 64 || rb.0 >= 64 {
        return false;
    }
    let step = if vec { 2 } else { 1 };
    let size = if vec { 16 } else { 8 };
    let Some(lo) = (if s + step == t { Some(s) } else if t + step == s { Some(t) } else { None }) else {
        return false;
    };
    spill_pair_direct(frame, lo, size)
}

/// Reorder non-conflicting edits within the same gap so compatible adjacent-slot
/// spill stores or reloads sit side by side for `pair_edits` (`stp` / `ldp`).
fn reorder_gap_edits_for_pairing(edits: &mut [Edit], frame: &Frame) {
    let mut g0 = 0;
    while g0 < edits.len() {
        let gap = edits[g0].gap;
        let mut g1 = g0 + 1;
        while g1 < edits.len() && edits[g1].gap == gap {
            g1 += 1;
        }
        if g1 - g0 >= 3 {
            let mut i = g0;
            while i + 1 < g1 {
                if edits_pair_compatible(&edits[i], &edits[i + 1], frame) {
                    i += 2;
                    continue;
                }
                let is_spill_or_reload = matches!(
                    (edits[i].from, edits[i].to),
                    (Loc::Stack(_), Loc::Reg(_)) | (Loc::Reg(_), Loc::Stack(_))
                );
                if is_spill_or_reload {
                    let mut partner = None;
                    for j in i + 2..g1 {
                        if edits_pair_compatible(&edits[i], &edits[j], frame)
                            && (i + 1..j).all(|k| !edits_conflict(&edits[j], &edits[k]))
                        {
                            partner = Some(j);
                            break;
                        }
                    }
                    if let Some(j) = partner {
                        edits[i + 1..=j].rotate_right(1);
                        i += 2;
                        continue;
                    }
                }
                i += 1;
            }
        }
        g0 = g1;
    }
}

/// Nothing between a call that takes a returned object and the call that
/// returns it (`forge_codegen::objc`).
#[cold]
fn join_returned_objects(lc: &LowerCtx, decls: &forge_ir::ModuleDecls, edits: &mut Vec<Edit>) {
    use forge_codegen::objc::{CodeBlock, Step, join_calls, takes_returned_object};
    let call = |info: u32| {
        let info = &lc.call_infos[info as usize];
        (info.uses, info.clobbers.union(info.defs))
    };
    let step = |i| match lc.insts[i as usize] {
        MInst::Call { target, info } => {
            let (used, clobbers) = call(info);
            let takes = matches!(target, RelocTarget::Func(id) if takes_returned_object(&decls.func(id).name));
            Step::Call { used, clobbers, takes }
        }
        MInst::CallInd { rn, info } => {
            let (used, clobbers) = call(info);
            Step::Call { used: used.with(rn.to_preg()), clobbers, takes: false }
        }
        MInst::Jump { target } => Step::Goto(target),
        MInst::Invoke { normal, .. } => Step::Invoke(normal),
        MInst::Mov { rd, rm: rn } | MInst::FMov { rd, rn } | MInst::VMov { rd, rn } => Step::Copy(rd.to_preg(), rn.to_preg()),
        _ => Step::Other,
    };
    let blocks: Vec<CodeBlock> = lc.mblocks.iter().map(|b| CodeBlock { id: b.id, start: b.start, end: b.end }).collect();
    join_calls(edits, &blocks, step, |last, out| term_succs(&lc.insts[last as usize], &lc.jt_targets, out));
}

/// Sink spill-store allocator edits within the same basic block down to a
/// neighbouring-slot spill store so `pair_edits` emits a single `stp`.
///
/// Only pairs `(lo, lo + step)` when the function also reloads `(lo, lo + step)`
/// as a paired `ldp`: eliminating `str`+`str` -> `ldp` narrow-to-wide forwarding
/// stalls while avoiding `stp` -> single-`ldr` partial forwards or overlapping
/// adjacent `ldp` pairs.
fn sink_spill_stores_for_pairing(lc: &LowerCtx, frame: &Frame, edits: &mut [Edit]) {
    reorder_gap_edits_for_pairing(edits, frame);
    const WINDOW: u32 = 16;
    if edits.len() < 4 {
        return;
    }
    let mut paired_reloads = Vec::<(u32, bool)>::new();
    let mut r = 0;
    while r + 1 < edits.len() {
        let a = edits[r];
        let b = edits[r + 1];
        if a.gap == b.gap
            && let (Loc::Stack(s), Loc::Reg(_), Loc::Stack(t), Loc::Reg(_)) = (a.from, a.to, b.from, b.to)
            && edits_pair_compatible(&a, &b, frame)
        {
            paired_reloads.push((s.min(t), a.class == RegClass::Vector));
            r += 2;
        } else {
            r += 1;
        }
    }
    if paired_reloads.is_empty() {
        return;
    }
    paired_reloads.sort_unstable();
    paired_reloads.dedup();
    let mut paired = Vec::<bool>::new();
    for mb in &lc.mblocks {
        if mb.end <= mb.start {
            continue;
        }
        let lo = edits.partition_point(|e| e.gap < mb.start);
        let hi = edits.partition_point(|e| e.gap < mb.end);
        let n = hi - lo;
        if n < 2 {
            continue;
        }
        let blk = &mut edits[lo..hi];
        paired.clear();
        paired.resize(n, false);
        let mut k = 0;
        while k + 1 < n {
            if blk[k].gap == blk[k + 1].gap && edits_pair_compatible(&blk[k], &blk[k + 1], frame) {
                paired[k] = true;
                paired[k + 1] = true;
                k += 2;
            } else {
                k += 1;
            }
        }
        let mut i = 0;
        while i < n {
            if paired[i] {
                i += 1;
                continue;
            }
            let e1 = blk[i];
            let (Loc::Reg(r1), Loc::Stack(s1)) = (e1.from, e1.to) else {
                i += 1;
                continue;
            };
            let is_vec = e1.class == RegClass::Vector;
            if r1.0 >= 64 || (is_vec && !is_fpr(r1)) {
                i += 1;
                continue;
            }
            let step = if is_vec { 2 } else { 1 };
            let size = if is_vec { 16 } else { 8 };
            let g1 = e1.gap;
            let mut checked_inst = g1;
            let mut found = None;
            for j in i + 1..n {
                let ej = blk[j];
                let g2 = ej.gap;
                if g2 - g1 > WINDOW {
                    break;
                }
                let mut blocked = false;
                while checked_inst < g2 {
                    let mi = &lc.insts[checked_inst as usize];
                    if mi.is_call()
                        || crate::lower::mem_effect(mi) == 2
                        || matches!(
                            mi,
                            MInst::Ret { .. }
                                | MInst::TailCall { .. }
                                | MInst::TailCallInd { .. }
                                | MInst::Jump { .. }
                                | MInst::Invoke { .. }
                                | MInst::CondBr { .. }
                                | MInst::CmpBr3 { .. }
                                | MInst::JumpTable { .. }
                                | MInst::Trap { .. }
                                | MInst::Raw { .. }
                                | MInst::AluRRR { op: AluOp::Udiv | AluOp::Sdiv, .. }
                                | MInst::CompilerBarrier
                        )
                    {
                        blocked = true;
                        break;
                    }
                    if mi.clobbers(&lc.call_infos).is_some_and(|c| c.contains(r1)) {
                        blocked = true;
                        break;
                    }
                    mi.visit_operands_ref(&lc.call_infos, |r, kind| {
                        if kind != OperandKind::Use && r.to_preg() == r1 {
                            blocked = true;
                        }
                    });
                    if blocked {
                        break;
                    }
                    checked_inst += 1;
                }
                if blocked {
                    break;
                }
                if !paired[j]
                    && let (Loc::Reg(r2), Loc::Stack(s2)) = (ej.from, ej.to)
                    && (ej.class == RegClass::Vector) == is_vec
                    && is_fpr(r1) == is_fpr(r2)
                    && r2.0 < 64
                    && (s1 + step == s2 || s2 + step == s1)
                    && paired_reloads.binary_search(&(s1.min(s2), is_vec)).is_ok()
                    && spill_pair_direct(frame, s1.min(s2), size)
                {
                    found = Some((j, g2));
                    break;
                }
                // Check if ej interferes with sinking e1 past it.
                if ej.to == Loc::Reg(r1)
                    || loc_overlap(ej.from, ej.class, e1.to, e1.class)
                    || loc_overlap(ej.to, ej.class, e1.to, e1.class)
                {
                    break;
                }
            }
            if let Some((j, g2)) = found {
                blk[i..j].rotate_left(1);
                blk[j - 1].gap = g2;
                paired[i..j].rotate_left(1);
                paired[j - 1] = true;
                paired[j] = true;
                // Do not increment `i`: old `i + 1` is now at `i`.
            } else {
                i += 1;
            }
        }
    }
}

/// In a straight-line leaf, start independent integer reloads before
/// the instruction that needs them. Stay within a run of pure ALU ops,
/// never pass an allocator edit, and keep same-gap moves together.
fn hoist_spill_reloads(lc: &LowerCtx, edits: &mut [Edit]) {
    if lc.mblocks.len() != 1 || lc.has_calls {
        return;
    }
    let mut prev = lc.mblocks[0].start;
    for i in 0..edits.len() {
        let Edit { gap, from: Loc::Stack(_), to: Loc::Reg(rd), class: RegClass::Int } = edits[i] else {
            prev = edits[i].gap;
            continue;
        };
        if edits.get(i + 1).is_some_and(|e| e.gap == gap) {
            prev = gap;
            continue;
        }
        let mut to = gap;
        while to > prev && gap - to < sched::LOAD_LEAD {
            let mi = &lc.insts[to as usize - 1];
            if !matches!(mi, MInst::AluRRR { .. } | MInst::AluRRImm12 { .. } | MInst::AluRRImmLogic { .. }
                | MInst::AluRRRShift { .. } | MInst::Extr { .. } | MInst::Bfm { .. } | MInst::BitRR { .. })
            {
                break;
            }
            let mut busy = false;
            mi.visit_operands_ref(&lc.call_infos, |r, _| busy |= r.to_preg() == rd);
            if busy {
                break;
            }
            to -= 1;
        }
        edits[i].gap = to;
        prev = to;
    }
}

/// Sink an offset-0 load past immediately following sibling loads from the same
/// base register when doing so lets it absorb a later `add/sub base, base, #k`
/// into a post-index load (`[base], #k`) without adding an AGU dependency onto
/// the sibling loads.
fn sink_zero_offset_load_for_writeback(lc: &mut LowerCtx, edits: &[Edit]) {
    let has_locs = lc.inst_locs.len() == lc.insts.len();
    for mb in &lc.mblocks {
        let mut i = mb.start;
        while i + 2 < mb.end {
            let first = lc.insts[i as usize];
            let (base, rd1, rd2) = match first {
                MInst::Load { rd, mem: AMode::RegOff { rn, off: 0 }, .. } if is_ra_preg(rn.to_preg()) && rd != rn => {
                    (rn, rd, zr())
                }
                MInst::LoadPair { rd1, rd2, mem: AMode::RegOff { rn, off: 0 }, .. }
                    if is_ra_preg(rn.to_preg()) && rd1 != rn && rd2 != rn && rd1 != rd2 =>
                {
                    (rn, rd1, rd2)
                }
                _ => {
                    i += 1;
                    continue;
                }
            };
            let ek = edits.partition_point(|e| e.gap < i);
            let mut last = i;
            for k in i + 1..mb.end.min(i + 8) {
                if edits.get(ek).is_some_and(|e| e.gap <= k) {
                    break;
                }
                let ok_sibling = match lc.insts[k as usize] {
                    MInst::Load { rd, mem: AMode::RegOff { rn, off }, .. } => {
                        rn == base && off != 0 && rd != base && rd != rd1 && (rd2 == zr() || rd != rd2)
                    }
                    MInst::LoadPair { rd1: a, rd2: b, mem: AMode::RegOff { rn, off }, .. } => {
                        rn == base
                            && off != 0
                            && a != base
                            && b != base
                            && a != rd1
                            && b != rd1
                            && (rd2 == zr() || (a != rd2 && b != rd2))
                    }
                    _ => false,
                };
                if ok_sibling {
                    last = k;
                } else {
                    break;
                }
            }
            if last > i {
                // Check if `base` is untouched after `last` up to a matching `base_increment`.
                let mut can_absorb = false;
                for j in last + 1..mb.end.min(last + 1 + MULTI_POST_INDEX_WINDOW) {
                    if edits.get(ek).is_some_and(|e| e.gap <= j) {
                        break;
                    }
                    let mut other = lc.insts[j as usize];
                    if let Some((rn, k)) = base_increment(other)
                        && rn == base
                        && writeback_word(first, base, false, k).is_some()
                    {
                        can_absorb = true;
                        break;
                    }
                    if other.is_call()
                        || matches!(
                            other,
                            MInst::Ret { .. }
                                | MInst::TailCall { .. }
                                | MInst::TailCallInd { .. }
                                | MInst::Jump { .. }
                                | MInst::Invoke { .. }
                                | MInst::CondBr { .. }
                                | MInst::CmpBr3 { .. }
                                | MInst::JumpTable { .. }
                                | MInst::Trap { .. }
                                | MInst::Raw { .. }
                                | MInst::AluRRR { op: AluOp::Udiv | AluOp::Sdiv, .. }
                                | MInst::CompilerBarrier
                        )
                    {
                        break;
                    }
                    let mut touches = false;
                    other.visit_operands(&lc.call_infos, &mut |r, _| touches |= *r == base);
                    if touches {
                        break;
                    }
                }
                if can_absorb {
                    lc.insts[i as usize..=last as usize].rotate_left(1);
                    if has_locs {
                        lc.inst_locs[i as usize..=last as usize].rotate_left(1);
                    }
                    i = last + 1;
                    continue;
                }
            }
            i += 1;
        }
    }
}

/// Look for a kill of `r` before its next use. `edits` starts immediately
/// after the definition or copy being checked, possibly part-way through a
/// gap. Successors may read any live-out. Calls and returns have ABI uses.
fn overwritten_before_read(lc: &LowerCtx, edits: &[Edit], start: u32, end: u32, r: PReg) -> bool {
    if !is_ra_preg(r) { return false; }
    let mut k = 0;
    for j in start..end {
        while k < edits.len() && edits[k].gap == j {
            let e = edits[k];
            if e.from.read_reg() == Some(r) { return false; }
            if e.to == Loc::Reg(r) { return true; }
            k += 1;
        }
        let mi = &lc.insts[j as usize];
        if matches!(*mi, MInst::Mov { rd, rm } if rd == rm)
            || matches!(*mi, MInst::FMov { rd, rn } | MInst::VMov { rd, rn } if rd == rn)
        {
            continue;
        }
        let (mut used, mut def) = (false, false);
        mi.visit_operands_ref(&lc.call_infos, |x, kind| {
            if x.to_preg() == r {
                if kind == OperandKind::Use { used = true; } else { def = true; }
            }
        });
        if used { return false; }
        if def || matches!(*mi, MInst::Ret { .. } | MInst::TailCall { .. } | MInst::TailCallInd { .. }) { return true; }
        if let Some(clobbers) = mi.clobbers(&lc.call_infos) { return clobbers.contains(r); }
        if matches!(*mi, MInst::Jump { .. } | MInst::Invoke { .. } | MInst::CondBr { .. } | MInst::CmpBr3 { .. } | MInst::JumpTable { .. } | MInst::Raw { .. } | MInst::Trap { .. }) {
            return false;
        }
    }
    false
}

/// The constant defined into `r` by instruction `i` of block `mb` is only
/// read by the allocator's moves before the block's final jump (it is
/// passed to block parameters and nothing else): the vreg of the constant.
/// Those moves then materialize the constant in their destinations and
/// the definition is dropped: `mov x9, #0; mov x21, x9; b` is
/// `mov x21, #0; b`.
#[allow(clippy::too_many_arguments)]
fn const_arg_forward(
    lc: &LowerCtx,
    remat_def: &[u32],
    arg_only: &[bool],
    edits: &[forge_codegen::Edit],
    i: u32,
    mb: &crate::lower::MBlock,
    r: PReg,
    value: u64,
    infos: &[CallInfo],
) -> Option<u32> {
    const WINDOW: u32 = 16;
    let last = mb.end - 1;
    if i >= last || last - i > WINDOW || !matches!(lc.insts[last as usize], MInst::Jump { .. }) {
        return None;
    }
    let (mut v, mut n) = (NONE, 0);
    for &a in &lc.args_pool[mb.args.0 as usize..mb.args.1 as usize] {
        if remat_def[a.index()] == i {
            v = a.0;
            n += 1;
        }
    }
    // (Several destinations: only when one instruction loads the constant.)
    if n == 0 || !arg_only[v as usize] || (n > 1 && value > 0xffff) {
        return None;
    }
    // Nothing between the definition and the jump touches the register.
    for j in i + 1..last {
        let mut mi = lc.insts[j as usize];
        if mi.clobbers(infos).is_some() {
            return None;
        }
        let mut hit = false;
        mi.visit_operands(infos, &mut |x, _| hit |= x.to_preg() == r);
        if hit {
            return None;
        }
    }
    // Its only readers are the moves at the jump, one per argument, each
    // into a register.
    let mut k = edits.partition_point(|e| e.gap <= i);
    let mut reads = 0;
    while k < edits.len() && edits[k].gap <= last {
        let e = edits[k];
        if e.from == Loc::Reg(r) {
            if e.gap != last || e.class != RegClass::Int || !matches!(e.to, Loc::Reg(_) | Loc::Scratch) {
                return None;
            }
            reads += 1;
        } else if e.from.read_reg() == Some(r) || (e.to == Loc::Reg(r) && reads < n) {
            return None;
        }
        k += 1;
    }
    (reads == n).then_some(v)
}

/// Window searched after a load/store for the increment of its base.
const POST_INDEX_WINDOW: u32 = 4;
/// Wider window for offset-0 post-index writeback when the base register is
/// untouched between the access and its increment.
const MULTI_POST_INDEX_WINDOW: u32 = 28;

/// Fuse an access with an increment of its base before or after it, when
/// the access is at the old address (post-index) or at the new one
/// (pre-index). Only the increment moves. Intervening instructions must leave
/// its register untouched, and each gap must be free of allocator edits.
fn writeback_at(lc: &LowerCtx, edits: &[Edit], ek: usize, i: u32, end: u32, allow_bump_first: bool) -> Option<(u32, u32, bool)> {
    let first = lc.insts[i as usize];
    let (base, bump_first) = match first {
        MInst::Load { mem, .. } | MInst::Store { mem, .. } | MInst::LoadPair { mem, .. } | MInst::StorePair { mem, .. } => {
            let AMode::RegOff { rn, .. } = mem else { return None };
            (rn, false)
        }
        _ if allow_bump_first => (base_increment(first)?.0, true),
        _ => return None,
    };
    if !is_ra_preg(base.to_preg()) { return None; }
    // Most accesses are fields. One already at the new address fuses with
    // the next instruction only.
    let first_off = match first {
        MInst::Load { mem: AMode::RegOff { off, .. }, .. }
        | MInst::Store { mem: AMode::RegOff { off, .. }, .. }
        | MInst::LoadPair { mem: AMode::RegOff { off, .. }, .. }
        | MInst::StorePair { mem: AMode::RegOff { off, .. }, .. } => off,
        _ => 0,
    };
    let window = if !bump_first && first_off == 0 {
        MULTI_POST_INDEX_WINDOW
    } else if first_off == 0 {
        POST_INDEX_WINDOW
    } else {
        1
    };
    for j in i + 1..end.min(i + 1 + window) {
        if edits.get(ek).is_some_and(|e| e.gap <= j) { break; }
        let mut other = lc.insts[j as usize];
        let (access, bump) = if bump_first { (other, first) } else { (first, other) };
        if let Some((rn, k)) = base_increment(bump)
            && rn == base
            && let Some(word) = writeback_word(access, base, bump_first, k)
        {
            return Some((j, word, bump_first));
        }
        if other.is_call() || matches!(other, MInst::Ret { .. } | MInst::TailCall { .. } | MInst::TailCallInd { .. } | MInst::Jump { .. }
            | MInst::Invoke { .. } | MInst::CondBr { .. } | MInst::CmpBr3 { .. } | MInst::JumpTable { .. } | MInst::Trap { .. } | MInst::Raw { .. } | MInst::CompilerBarrier)
        {
            break;
        }
        let mut touches = false;
        other.visit_operands(&lc.call_infos, &mut |r, _| touches |= *r == base);
        if touches { break; }
    }
    None
}

fn base_increment(mi: MInst) -> Option<(Reg, i32)> {
    let MInst::AluRRImm12 { op: op @ (AluOp::Add | AluOp::Sub), sz: Size::X, rd, rn, imm, lsl12: false } = mi else { return None };
    (rd == rn && imm != 0).then_some((rn, if op == AluOp::Add { i32::from(imm) } else { -i32::from(imm) }))
}

/// Keep the load extension through both offset and writeback addressing.
#[derive(Clone, Copy)]
enum PairOp {
    Load(LoadOp),
    Store(StoreOp),
}

impl PairOp {
    fn fp(self) -> bool {
        matches!(self, Self::Load(LoadOp::F32 | LoadOp::F64 | LoadOp::Q128)
            | Self::Store(StoreOp::F32 | StoreOp::F64 | StoreOp::Q128))
    }

    fn log2(self) -> u32 {
        match self {
            Self::Load(op) => op.log2(),
            Self::Store(op) => op.log2(),
        }
    }

    fn encode(self, mode: u32, rt: u32, rt2: u32, rn: u32, off: i32) -> u32 {
        let word = enc_pair(matches!(self, Self::Load(_)), self.fp(), self.log2(), mode, rt, rt2, rn, off);
        // LDPSW has the same 4-byte scale as LDP W, but uses opc = 01.
        if matches!(self, Self::Load(LoadOp::S32)) { word | (1 << 30) } else { word }
    }
}

/// The access that also adds `bump` to its base. `bumped`: its offset is
/// from the new base.
fn writeback_word(access: MInst, base: Reg, bumped: bool, bump: i32) -> Option<u32> {
    let h = |r: Reg| hw(r.to_preg());
    let mode = |mem| {
        let AMode::RegOff { rn, off } = mem else { return None };
        // From the old base.
        let off = if bumped { off.checked_add(bump.into())? } else { off };
        if rn != base { None } else if off == 0 { Some(1) } else { (off == i64::from(bump)).then_some(3) }
    };
    let (MInst::Load { mem, .. } | MInst::Store { mem, .. } | MInst::LoadPair { mem, .. } | MInst::StorePair { mem, .. }) = access else {
        return None;
    };
    let mode = mode(mem)?;
    match access {
        MInst::Load { op, rd, .. } if rd != base && (-256..256).contains(&bump) =>
            Some(enc_ldst_simm9(ldst_base_load(op), h(rd), h(base), bump) | mode << 10),
        MInst::Store { op, rt, .. } if rt != base && (-256..256).contains(&bump) =>
            Some(enc_ldst_simm9(ldst_base_store(op), h(rt), h(base), bump) | mode << 10),
        MInst::LoadPair { op, rd1, rd2, .. } if rd1 != rd2 && rd1 != base && rd2 != base && pair_fits(i64::from(bump), 1 << op.log2()) =>
            Some(PairOp::Load(op).encode(mode, h(rd1), h(rd2), h(base), bump)),
        MInst::StorePair { op, rt1, rt2, .. } if rt1 != base && rt2 != base && pair_fits(i64::from(bump), 1 << op.log2()) =>
            Some(PairOp::Store(op).encode(mode, h(rt1), h(rt2), h(base), bump)),
        _ => None,
    }
}

fn alu_fields(mi: &mut MInst) -> Option<(&mut AluOp, &mut Reg, Size)> {
    match mi {
        MInst::AluRRR { op, rd, sz, .. } | MInst::AluRRRShift { op, rd, sz, .. } | MInst::AluRRRExt { op, rd, sz, .. }
        | MInst::AluRRImm12 { op, rd, sz, .. } | MInst::AluRRImmLogic { op, rd, sz, .. } => Some((op, rd, *sz)),
        _ => None,
    }
}

/// Move the setting of NZCV back to its producer. Instructions between
/// them may neither read nor write flags. Allocator edits preserve flags
/// but may change the value that the compare would read.
fn alu_compare_at(lc: &LowerCtx, edits: &[Edit], i: u32, end: u32) -> Option<(u32, MInst, bool)> {
    let mut alu = lc.insts[i as usize];
    let (op, rd, _) = alu_fields(&mut alu)?;
    let rd = *rd;
    if !matches!(*op, AluOp::Add | AluOp::Adds | AluOp::Sub | AluOp::Subs | AluOp::And | AluOp::Ands | AluOp::Bic | AluOp::Bics)
        || !is_ra_preg(rd.to_preg())
    {
        return None;
    }
    // The operation's inputs: a compare that recomputes the operation
    // itself (`sub x9, x1, x2; ...; cmp x1, x2`) reads them again, so they
    // must survive the gap as well.
    let mut inputs: smallvec::SmallVec<[PReg; 2]> = smallvec::SmallVec::new();
    alu.visit_operands(&lc.call_infos, &mut |r, k| {
        if k == OperandKind::Use {
            inputs.push(r.to_preg());
        }
    });
    let mut edits = edits.iter().peekable();
    let mut adjacent = true;
    let mut inputs_kept = true;
    for j in i + 1..end.min(i + 9) {
        while let Some(e) = edits.next_if(|e| e.gap == j) {
            if e.to == Loc::Reg(rd.to_preg()) { return None; }
            if matches!(e.to, Loc::Reg(r) if inputs.contains(&r)) { inputs_kept = false; }
            adjacent = false;
        }
        let next = lc.insts[j as usize];
        if is_compare(&next) {
            // CMP of the result only needs the result to survive the gap;
            // recomputing the operation needs its inputs unchanged too.
            // Every instruction between keeps the flags and reads none (see
            // below), so setting them earlier, at the operation, is the same.
            let of_result = matches!(next, MInst::AluRRImm12 { op: AluOp::Subs, rn, imm: 0, .. } if rn == rd);
            if !adjacent && !of_result && !inputs_kept {
                return None;
            }
            let (fused, exact) = alu_with_compare(alu, next, &lc.insts[j as usize + 1..end as usize])?;
            return Some((j, fused, exact));
        }
        if !keeps_flags(&next) || reads_flags(&next) || matches!(next, MInst::Jump { .. }) {
            break;
        }
        let mut changed = false;
        next.visit_operands_ref(&lc.call_infos, |r, k| {
            if k != OperandKind::Use {
                changed |= r == rd;
                inputs_kept &= !inputs.contains(&r.to_preg());
            }
        });
        if changed { break; }
        adjacent = false;
    }
    None
}

/// Returns the fused instruction and whether all four flags match `cmp`.
fn alu_with_compare(mut alu: MInst, cmp: MInst, after: &[MInst]) -> Option<(MInst, bool)> {
    let mut expected = alu;
    let (op, dst, sz) = alu_fields(&mut alu)?;
    let dst = *dst;
    if !is_ra_preg(dst.to_preg()) { return None; }
    *op = match *op {
        AluOp::Add | AluOp::Adds => AluOp::Adds,
        AluOp::Sub | AluOp::Subs => AluOp::Subs,
        AluOp::And | AluOp::Ands => AluOp::Ands,
        AluOp::Bic | AluOp::Bics => AluOp::Bics,
        _ => return None,
    };
    let is_logic = matches!(*op, AluOp::Ands | AluOp::Bics);
    let (cmp_op, cmp_dst, _) = alu_fields(&mut expected)?;
    *cmp_op = *op;
    *cmp_dst = zr();
    if cmp == expected {
        let mut overwritten = false;
        expected.visit_operands_ref(&[], |r, kind| overwritten |= kind == OperandKind::Use && r == dst);
        return (!overwritten).then_some((alu, true));
    }
    if !matches!(cmp, MInst::AluRRImm12 { op: AluOp::Subs, sz: cmp_sz, rd, rn, imm: 0, .. } if cmp_sz == sz && rd == zr() && rn == dst) {
        return None;
    }
    // CMP r,#0 supplies C=1 and V=0. ADDS/SUBS only guarantee N and Z agree
    // (V may be 1 on signed overflow); ANDS/BICS always clear V=0 so all 10
    // non-carry conditions agree (only Hs/Lo/Hi/Ls read C and differ).
    let ok = |c| match c {
        Cond::Eq | Cond::Ne | Cond::Mi | Cond::Pl => true,
        Cond::Ge | Cond::Lt | Cond::Gt | Cond::Le | Cond::Vs | Cond::Vc => is_logic,
        _ => false,
    };
    for mut mi in after.iter().copied().take(64) {
        match mi {
            MInst::CSel { cond, .. } | MInst::FpuCsel { cond, .. } if ok(cond) => continue,
            MInst::CSel { .. } | MInst::FpuCsel { .. } => return None,
            MInst::CCmp { cond, .. }
            | MInst::CCmpImm { cond, .. }
            | MInst::FpuCCmp { cond, .. }
            | MInst::CondBr { kind: CondBrKind::Cond(cond), .. } => return ok(cond).then_some((alu, false)),
            MInst::CmpBr3 { .. } => return None,
            // `adc` / `sbc` read C, which `cmp r, #0` sets.
            MInst::AluRRR { op, .. } if op.reads_flags() => return None,
            MInst::Ret { .. } | MInst::TailCall { .. } | MInst::TailCallInd { .. } | MInst::Jump { .. } | MInst::CondBr { .. }
            | MInst::Call { .. } | MInst::CallInd { .. } | MInst::FpuCmp { .. } => return Some((alu, false)),
            _ if keeps_flags(&mi) => continue,
            // Among ALU operations only ADDS/SUBS/ANDS/BICS fail keeps_flags.
            _ => return alu_fields(&mut mi).is_some().then_some((alu, false)),
        }
    }
    None
}

/// An extension or bit-field extraction (`uxtb`, `sxth`, `ubfx`...) into
/// a register other than its source that repeats one a few instructions
/// before it in the block, with neither register written since and no
/// allocator edit between: its destination still holds the result. A
/// compare lowered again for each of its users extends its operand again
/// (`uxtb w12, w11; cmp w12, w9, uxtb; csel ...; uxtb w12, w11; cmp w12,
/// w9, uxtb; csel ...`); without the second extension the second compare is
/// the first one too, and goes as well (`last_cmp`).
fn repeated_extension(lc: &LowerCtx, edits: &[Edit], i: u32, start: u32) -> bool {
    let mi = lc.insts[i as usize];
    let MInst::Bfm { rd, rn, .. } = mi else { return false };
    let (d, n) = (rd.to_preg(), rn.to_preg());
    if d == n || !is_ra_preg(d) || !is_ra_preg(n) {
        return false;
    }
    for p in (start.max(i.saturating_sub(8))..i).rev() {
        // No edit in the gaps after `p`, up to and including `i`'s.
        let k = edits.partition_point(|e| e.gap <= p);
        if edits.get(k).is_some_and(|e| e.gap <= i) {
            return false;
        }
        let prev = &lc.insts[p as usize];
        if *prev == mi {
            return true;
        }
        if matches!(*prev, MInst::Raw { .. }) || prev.clobbers(&lc.call_infos).is_some() {
            return false;
        }
        let mut hit = false;
        prev.visit_operands_ref(&lc.call_infos, |r, k| hit |= k != OperandKind::Use && (r.to_preg() == d || r.to_preg() == n));
        if hit {
            return false;
        }
    }
    false
}

/// A flag-setting compare with no other effect.
fn is_compare(mi: &MInst) -> bool {
    let s = |op: AluOp, rd: Reg| matches!(op, AluOp::Subs | AluOp::Adds | AluOp::Ands | AluOp::Bics) && rd == zr();
    match *mi {
        MInst::AluRRR { op, rd, .. }
        | MInst::AluRRRShift { op, rd, .. }
        | MInst::AluRRRExt { op, rd, .. }
        | MInst::AluRRImm12 { op, rd, .. }
        | MInst::AluRRImmLogic { op, rd, .. } => s(op, rd),
        MInst::FpuCmp { .. } => true,
        _ => false,
    }
}

/// Instructions that leave the flags alone and read them.
fn reads_flags(mi: &MInst) -> bool {
    match *mi {
        MInst::AluRRR { op, .. } => op.reads_flags(),
        MInst::CSel { .. } | MInst::FpuCsel { .. } | MInst::CondBr { .. } | MInst::CmpBr3 { .. } => true,
        _ => false,
    }
}

/// Instructions that leave the flags alone.
fn keeps_flags(mi: &MInst) -> bool {
    let s = |op: AluOp| matches!(op, AluOp::Subs | AluOp::Adds | AluOp::Ands | AluOp::Bics);
    match *mi {
        MInst::AluRRR { op, .. }
        | MInst::AluRRRShift { op, .. }
        | MInst::AluRRRExt { op, .. }
        | MInst::AluRRImm12 { op, .. }
        | MInst::AluRRImmLogic { op, .. } => !s(op),
        MInst::AluRRRR { .. }
        | MInst::BitRR { .. }
        | MInst::Bfm { .. }
        | MInst::BfmInsert { .. }
        | MInst::Extr { .. }
        | MInst::LoadConst { .. }
        | MInst::Mov { .. }
        | MInst::StackAddr { .. }
        | MInst::SymbolAddr { .. }
        | MInst::CSel { .. }
        | MInst::Load { .. }
        | MInst::Store { .. }
        | MInst::LoadPair { .. }
        | MInst::StorePair { .. }
        | MInst::FpuRR { .. }
        | MInst::FpuRRR { .. }
        | MInst::FpuCsel { .. }
        | MInst::FMov { .. }
        | MInst::VMov { .. }
        | MInst::FpuLoadConst { .. }
        | MInst::MovToFpu { .. }
        | MInst::MovFromFpu { .. }
        | MInst::IntToFpu { .. }
        | MInst::FpuToInt { .. }
        | MInst::Jump { .. }
        | MInst::CondBr { .. }
        | MInst::CmpBr3 { .. } => true,
        _ => false,
    }
}

impl Emitter<'_> {
    /// Forgets the last compare when `mi` may change the flags or one of
    /// the compare's registers.
    fn track_flags(&mut self, mi: &MInst) {
        let Some(c) = self.last_cmp else { return };
        if !keeps_flags(mi) {
            self.last_cmp = None;
            return;
        }
        let mut used = 0u64;
        c.visit_operands_ref(self.infos, |r, _| {
            let p = r.to_preg().0;
            if p < 64 {
                used |= 1u64 << p;
            }
        });
        let mut hit = false;
        mi.visit_operands_ref(self.infos, |r, k| {
            if k != forge_codegen::OperandKind::Use {
                let p = r.to_preg().0;
                if p < 64 && used & (1u64 << p) != 0 {
                    hit = true;
                }
            }
        });
        if hit {
            self.last_cmp = None;
        }
    }

    // ------------------------------------------------- copy propagation

    /// Emit a full register copy from its original source. For example, two
    /// live copies of x0 can both read x0 without depending on one another.
    fn copy(&mut self, d: PReg, s: PReg) {
        if d == s || s == XZR && self.constants.get(d) == Some(0) {
            self.removed_moves += 1;
            return;
        }
        // Emitter scratch registers have implicit writes. Cross-bank moves
        // transfer only 64 bits and do not establish full-register equality.
        if !is_ra_preg(d) || !(is_ra_preg(s) || s == XZR) || is_fpr(d) != is_fpr(s) {
            self.cp_def(d);
            self.mov_preg(d, s);
            return;
        }
        let root = match self.copies[s.index()] {
            NO_COPY => s,
            index => PReg(index),
        };
        if d == root || self.copies[d.index()] == root.0 {
            self.removed_moves += 1;
            return;
        }
        let value = self.constants.get(s);
        self.cp_def(d);
        self.copies[d.index()] = root.0;
        self.copies_active |= 1u64 << d.0;
        self.copy_sources |= 1u64 << root.0;
        self.constants.set(d, value);
        self.mov_preg(d, root);
    }

    /// `cmp a, b` and the branch `b.cc` after it as one `cbz`/`cbnz` (or
    /// `tbz`/`tbnz` of the sign bit) when `a` or `b` holds zero: the loop
    /// test copied ahead of a loop whose index starts at zero, `mov x9, #0;
    /// cmp x21, x9; b.ls` (leave when `len <= i`), is `mov x9, #0; cbz x21`.
    /// The branch replaces both; the flags are then not set, so the caller
    /// forgets its last compare.
    fn zero_test(&self, cmp: &MInst, br: &MInst) -> Option<MInst> {
        let MInst::AluRRR { op: AluOp::Subs, sz, rd, rn, rm } = *cmp else { return None };
        let MInst::CondBr { kind: CondBrKind::Cond(c), taken, not_taken } = *br else { return None };
        if rd != zr() {
            return None;
        }
        let sign: u8 = if sz == Size::W { 31 } else { 63 };
        let kind = if self.constants.get(rm.to_preg()) == Some(0) {
            // `a cc 0`: unsigned `a <= 0` is `a == 0`; signed `a < 0` is
            // its sign bit.
            match c {
                Cond::Eq | Cond::Ls => CondBrKind::Zero(rn, sz),
                Cond::Ne | Cond::Hi => CondBrKind::NotZero(rn, sz),
                Cond::Lt => CondBrKind::TestBit(rn, sign, true),
                Cond::Ge => CondBrKind::TestBit(rn, sign, false),
                _ => return None,
            }
        } else if self.constants.get(rn.to_preg()) == Some(0) {
            // `0 cc b`: unsigned `0 >= b` is `b == 0`; signed `0 > b` is
            // the sign bit of `b`.
            match c {
                Cond::Eq | Cond::Hs => CondBrKind::Zero(rm, sz),
                Cond::Ne | Cond::Lo => CondBrKind::NotZero(rm, sz),
                Cond::Gt => CondBrKind::TestBit(rm, sign, true),
                Cond::Le => CondBrKind::TestBit(rm, sign, false),
                _ => return None,
            }
        } else {
            return None;
        };
        Some(MInst::CondBr { kind, taken, not_taken })
    }

    /// `r` was overwritten: forget every copy relation involving it.
    #[inline]
    fn cp_def(&mut self, r: PReg) {
        if !is_ra_preg(r) {
            return;
        }
        let bit = 1u64 << r.0;
        if r.0 < 32 && self.constants.known & (1u32 << r.0) != 0 {
            self.constants.set(r, None);
        }
        if self.copies_active & bit != 0 {
            self.copies[r.index()] = NO_COPY;
            self.copies_active &= !bit;
        }
        if self.copy_sources & bit != 0 {
            let mut active = self.copies_active;
            while active != 0 {
                let idx = active.trailing_zeros() as usize;
                active &= active - 1;
                if self.copies[idx] == r.0 {
                    self.copies[idx] = NO_COPY;
                    self.copies_active &= !(1u64 << idx);
                }
            }
            self.copy_sources &= !bit;
        }
    }

    /// Updates copy tracking after a non-move instruction.
    #[inline]
    fn cp_after(&mut self, mi: &MInst) {
        if self.copies_active == 0 && self.constants.known == 0 {
            return;
        }
        let mut defs = 0u64;
        if let Some(clobbers) = mi.clobbers(self.infos) {
            // Preserve callee-saved GPRs (`x19..x28`) across calls; invalidate
            // clobbered GPRs and all FPRs (`v8..v15` only save low 64 bits).
            let tracked = self.copies_active | self.copy_sources | u64::from(self.constants.known);
            defs = (clobbers.0[0] | (u64::MAX << 32)) & tracked;
        }
        mi.visit_operands_ref(self.infos, |r, k| {
            if k != forge_codegen::OperandKind::Use {
                let p = r.to_preg();
                if is_ra_preg(p) {
                    defs |= 1u64 << p.0;
                }
            }
        });
        while defs != 0 {
            let p = defs.trailing_zeros() as u8;
            defs &= defs - 1;
            self.cp_def(PReg(p));
        }
    }

    #[inline]
    fn put(&mut self, w: u32) {
        if self.far_base.is_some_and(|(base, _)| !keeps_address_regs(w, 16, base)) {
            self.far_base = None;
        }
        if self.page_base.is_some_and(|(base, _)| !keeps_address_regs(w, 17, base)) {
            self.page_base = None;
        }
        self.code.extend_from_slice(&w.to_le_bytes());
        self.num_insts += 1;
    }
    /// A line-table row at the call being emitted.
    #[inline]
    fn line_row(&mut self, info: u32) {
        if let Some(&loc) = self.call_locs.get(info as usize) {
            self.row(loc);
        }
    }

    /// A line-table row for the code that follows, unless `loc` (none: 0)
    /// is already in effect.
    #[inline]
    fn row(&mut self, loc: u64) {
        let at = self.code.len() as u32;
        forge_codegen::lines::line_row(self.lines, &mut self.cur_row, at, loc);
    }

    #[inline]
    fn pos(&self) -> u32 {
        self.code.len() as u32
    }

    fn branch(&mut self, word: u32, label: u32, kind: FixKind) {
        self.fixups.push(Fixup { at: self.pos(), label, kind, src: self.at, src_block: self.cur_src_block });
        self.put(word);
    }

    // ----------------------------------------------------------- frame

    fn prologue(&mut self) {
        let fr = self.frame;
        if !fr.needs_frame {
            return;
        }
        let cs = fr.cs_size;
        let n = fr.pairs.len();
        match fr.context {
            None => {}
            Some(ContextFlag::Always) => {
                let bit = logical_imm(CONTEXT_FLAG, 64).unwrap();
                self.put(enc_logic_imm(AluOp::Orr, Size::X, 29, 29, bit));
            }
            Some(ContextFlag::Symbol(flag)) => {
                let flag = RelocTarget::Data(flag);
                self.reloc(RelocKind::Arm64GotPage21, flag, 0);
                self.put(enc_adrp(16));
                self.reloc(RelocKind::Arm64GotPageOff12, flag, 0);
                self.put(enc_ldst_uimm(ldst_base_load(LoadOp::X64), 16, 16, 0));
                self.put(enc_alu_rrr(AluOp::Orr, Size::X, 29, 29, 16));
            }
        }
        if n == 0 {
            self.put(enc_ldp_stp(false, false, 3, 29, 30, 31, -((16 + fr.home()) as i32)));
        } else {
            let order = |(a, b): (PReg, PReg)| if fr.ms { (a, b) } else { (b, a) };
            let (a, _) = fr.pairs[n - 1];
            let (lo, hi) = order(fr.pairs[n - 1]);
            self.put(enc_ldp_stp(false, is_fpr(a), 3, hw(lo), hw(hi), 31, -((16 + cs + fr.home()) as i32)));
            for (k, &pair) in fr.pairs[..n - 1].iter().enumerate() {
                let (a, _) = pair;
                let (lo, hi) = order(pair);
                self.put(enc_ldp_stp(false, is_fpr(a), 2, hw(lo), hw(hi), 31, (cs - 16 * (k as u32 + 1)) as i32));
            }
            self.put(enc_ldp_stp(false, false, 2, 29, 30, 31, cs as i32));
        }
        // add x29, sp, #cs
        self.put(enc_alu_imm12(AluOp::Add, Size::X, 29, 31, cs as u16, false));
        // The save area is immediately below the caller's stack arguments.
        // x0-x7 are volatile, so these stores need no unwind operations.
        if fr.varargs_home != 0 {
            for reg in (0..8).step_by(2) {
                self.put(enc_ldp_stp(false, false, 2, reg, reg + 1, 29, (16 + 8 * reg) as i32));
            }
        }
        // Stack-clash protection (the inline form of `___chkstk_darwin` /
        // `-fstack-clash-protection`): sp never moves more than a page below
        // the last address touched, so a large frame cannot jump over the
        // guard page into another mapping. The `stp` above writes at the new
        // sp; the probes leave at most `STACK_PROBE_MAX_UNPROBED` bytes
        // untouched below it, so the next callee's `stp` (at most 16 + 160 +
        // 64 bytes further down) stays within a page of a touched address.
        // Darwin uses 16 KiB hardware guard pages; Linux and Windows use 4 KiB.
        let probe_page = u64::from(fr.probe_page);
        let probe_step = (fr.probe_page >> 12) as u16;
        let mut l = fr.locals;
        if l > 0 {
            if l >= probe_page {
                let pages = l / probe_page;
                if pages <= 8 {
                    for _ in 0..pages {
                        self.put(enc_alu_imm12(AluOp::Sub, Size::X, 31, 31, probe_step, true));
                        self.put(STR_XZR_SP);
                    }
                } else {
                    materialize_const(17, pages, Size::X, |w| self.put(w));
                    let top = self.pos();
                    self.put(enc_alu_imm12(AluOp::Sub, Size::X, 31, 31, probe_step, true));
                    self.put(STR_XZR_SP);
                    self.put(enc_alu_imm12(AluOp::Subs, Size::X, 17, 17, 1, false));
                    let off = top as i64 - self.pos() as i64;
                    self.put(enc_bcond(Cond::Ne, off));
                }
                l %= probe_page;
            }
            if l >= 4096 {
                self.put(enc_alu_imm12(AluOp::Sub, Size::X, 31, 31, (l >> 12) as u16, true));
            }
            if l & 0xfff > 0 {
                self.put(enc_alu_imm12(AluOp::Sub, Size::X, 31, 31, (l & 0xfff) as u16, false));
            }
        }
        // Realigning drops sp by up to `realign - 16` more bytes.
        let slack = u64::from(fr.realign.saturating_sub(16));
        if l > 0 && l + slack > u64::from(STACK_PROBE_MAX_UNPROBED) {
            self.put(STR_XZR_SP);
            l = 0;
        }
        if fr.realign > 0 {
            // mov x16, sp ; and sp, x16, #-align
            self.put(enc_alu_imm12(AluOp::Add, Size::X, 16, 31, 0, false));
            let bits = logical_imm(!(fr.realign as u64 - 1), 64).unwrap();
            self.put(enc_logic_imm(AluOp::And, Size::X, 31, 16, bits));
            if u64::from(fr.realign) > probe_page {
                // Touch every page from the old sp (x16) down to the new one
                // with a non-destructive load (if locals == 0 and sp was
                // already aligned, sp still points at the saved frame record):
                //   mov x17, sp
                //   top: sub x16, x16, #probe_step, lsl #12 ; cmp x16, x17
                //        csel x16, x16, x17, hi ; ldr xzr, [x16] ; b.hi top
                self.put(enc_alu_imm12(AluOp::Add, Size::X, 17, 31, 0, false));
                let top = self.pos();
                self.put(enc_alu_imm12(AluOp::Sub, Size::X, 16, 16, probe_step, true));
                self.put(CMP_X16_X17);
                self.put(CSEL_X16_X16_X17_HI);
                self.put(enc_ldst_uimm(ldst_base_load(LoadOp::X64), 31, 16, 0));
                let off = top as i64 - self.pos() as i64;
                self.put(enc_bcond(Cond::Hi, off));
            } else if l + slack > u64::from(STACK_PROBE_MAX_UNPROBED) {
                self.put(LDR_XZR_SP);
            }
        }
    }

    fn epilogue(&mut self) {
        self.leave(None);
        self.put(RET);
    }

    /// The end of the function: what `ret`, or the jump of the tail call with
    /// `info`, needs. The stack arguments go with the function, except that
    /// the callee of a guaranteed tail call finds its own there.
    fn leave(&mut self, info: Option<u32>) {
        let fr = self.frame;
        if !self.swift_tail {
            return self.restore_frame();
        }
        let args = info.and_then(|i| fr.tail_args.iter().find(|a| a.0 == i)).map_or(0, |a| a.1);
        let popped = i64::from(fr.stack_in) - i64::from(args);
        if !fr.needs_frame {
            if popped != 0 {
                self.add_imm(31, 31, popped);
            }
            return;
        }
        let cs = fr.cs_size;
        if fr.locals > 0 || fr.realign > 0 {
            // sub sp, x29, #cs
            self.put(enc_alu_imm12(AluOp::Sub, Size::X, 31, 29, cs as u16, false));
        }
        self.put(enc_ldp_stp(true, false, 2, 29, 30, 31, cs as i32));
        if fr.context.is_some() {
            let keep = logical_imm(!CONTEXT_FLAG, 64).unwrap();
            self.put(enc_logic_imm(AluOp::And, Size::X, 29, 29, keep));
        }
        // sp moves once, so that what is below it is never read again.
        let up = i64::from(16 + cs + fr.home()) + popped;
        let saved = usize::from(fr.context.is_some());
        let mut moved = false;
        for k in saved..fr.pairs.len() {
            let (a, b) = fr.pairs[k];
            moved = k + 1 == fr.pairs.len() && up <= 504;
            let (mode, at) = if moved { (1, up) } else { (2, i64::from(cs) - 16 * (k as i64 + 1)) };
            self.put(enc_ldp_stp(true, is_fpr(a), mode, hw(b), hw(a), 31, at as i32));
        }
        if !moved {
            self.add_imm(31, 31, up);
        }
    }

    /// The epilogue a return here branches to instead of restoring the
    /// frame itself, or NONE: one emitted before, when the copy saved is
    /// long, or the return is cold, or the function has many hot returns
    /// (a big `match` whose arms each return). A hot return only goes to a
    /// hot copy. The branch is a body instruction, so the unwind
    /// information (the Windows epilogue list) only knows the copies.
    fn shared_epilogue(&self) -> u32 {
        let fr = self.frame;
        let len = if fr.needs_frame { 2 + fr.pairs.len() as u32 + (fr.locals > 0 || fr.realign > 0) as u32 } else { 1 };
        if len >= SHARED_EPILOGUE_MIN {
            return self.epilogue_at;
        }
        let returns = shared_epilogue_returns();
        if returns == 0 {
            NONE
        } else if self.cold {
            if len >= COLD_SHARED_EPILOGUE_MIN { self.epilogue_at } else { NONE }
        } else if len >= HOT_SHARED_EPILOGUE_MIN && self.hot_returns >= returns {
            self.hot_epilogue_at
        } else {
            NONE
        }
    }

    /// Epilogue without the final `ret`: callee-saved registers, fp/lr and
    /// sp are back to their values at entry.
    fn restore_frame(&mut self) {
        let fr = self.frame;
        if !fr.needs_frame {
            return;
        }
        if fr.ms {
            self.win_epilogues.push(self.pos());
        }
        let cs = fr.cs_size;
        if fr.locals > 0 || fr.realign > 0 {
            // sub sp, x29, #cs
            self.put(enc_alu_imm12(AluOp::Sub, Size::X, 31, 29, cs as u16, false));
        }
        let n = fr.pairs.len();
        if n == 0 {
            self.put(enc_ldp_stp(true, false, 1, 29, 30, 31, (16 + fr.home()) as i32));
        } else {
            self.put(enc_ldp_stp(true, false, 2, 29, 30, 31, cs as i32));
            let order = |(a, b): (PReg, PReg)| if fr.ms { (a, b) } else { (b, a) };
            for (k, &pair) in fr.pairs[..n - 1].iter().enumerate() {
                let (a, _) = pair;
                let (lo, hi) = order(pair);
                self.put(enc_ldp_stp(true, is_fpr(a), 2, hw(lo), hw(hi), 31, (cs - 16 * (k as u32 + 1)) as i32));
            }
            let (a, _) = fr.pairs[n - 1];
            let (lo, hi) = order(fr.pairs[n - 1]);
            self.put(enc_ldp_stp(true, is_fpr(a), 1, hw(lo), hw(hi), 31, (16 + cs + fr.home()) as i32));
        }
    }

    // ----------------------------------------------------------- moves

    fn spill_off(&self, s: u32) -> i64 {
        (self.frame.spill_base + 8 * s) as i64
    }

    /// Two consecutive allocator moves one `ldp` / `stp` does: two reloads
    /// into different registers of one bank, or two stores, from or to two
    /// neighbouring 8-byte (scalar) or 16-byte (vector) spill slots. Returns
    /// `(load, first and second register, offset of the first slot from sp, size)`.
    fn edit_pair(&self, a: &forge_codegen::Edit, b: &forge_codegen::Edit) -> Option<(bool, PReg, PReg, i64, i64)> {
        let vec = match (a.class == RegClass::Vector, b.class == RegClass::Vector) {
            (true, true) => true,
            (false, false) => false,
            _ => return None,
        };
        let (load, ra, s, rb, t) = match (a.from, a.to, b.from, b.to) {
            (Loc::Stack(s), Loc::Reg(ra), Loc::Stack(t), Loc::Reg(rb)) if ra != rb => (true, ra, s, rb, t),
            (Loc::Reg(ra), Loc::Stack(s), Loc::Reg(rb), Loc::Stack(t)) if !vec => (false, ra, s, rb, t),
            _ => return None,
        };
        if is_fpr(ra) != is_fpr(rb) || (vec && !is_fpr(ra)) || ra.0 >= 64 || rb.0 >= 64 {
            return None;
        }
        let step = if vec { 2 } else { 1 };
        let size = if vec { 16 } else { 8 };
        let (lo, r1, r2) = if s + step == t {
            (s, ra, rb)
        } else if t + step == s {
            (t, rb, ra)
        } else {
            return None;
        };
        let off = self.spill_off(lo);
        if off % size != 0 {
            return None;
        }
        Some((load, r1, r2, off, size))
    }

    /// `sp + off` is out of the reach of a pair of `size`-byte registers,
    /// from sp and from x29.
    fn is_far(&self, off: i64, size: i64) -> bool {
        !(off >= 0 && pair_fits(off, size)) && !self.fp_dist(off).is_some_and(|d| d % size == 0 && (1..=64 * size).contains(&d))
    }

    /// The offset from x16 of a pair at `base + off` that direct addressing
    /// cannot reach. x16 is the scratch register of the emitter: it holds
    /// `base + b` from the `add` emitted here until an instruction that is not
    /// known to keep both registers ([`keeps_address_regs`], checked by `put`),
    /// or the end of the block. The `add` is emitted when `more(b)`, the
    /// pairs that follow within reach of that base, pay for it:
    ///
    /// ```text
    ///     str x9, [sp, #0x370]           add x16, sp, #0x370
    ///     str x22, [sp, #0x378]          stp x9, x22, [x16]
    ///     str x21, [sp, #0x380]    =>    stp x21, x8, [x16, #16]
    ///     str x8, [sp, #0x388]
    /// ```
    fn far_disp(&mut self, base: u32, off: i64, size: i64, more: impl FnOnce(&Self, i64) -> u32) -> Option<i64> {
        if let Some((b_reg, b)) = self.far_base
            && b_reg == base
            && pair_fits(off - b, size)
        {
            return Some(off - b);
        }
        if base == 16 || !(0..1 << 24).contains(&off) {
            return None;
        }
        let (b, cost) = far_base_of(off, size);
        if more(self, b) < cost {
            return None;
        }
        self.add_imm(16, base, b);
        self.far_base = Some((base, b));
        Some(off - b)
    }

    /// A vector access (a pair when `pair`) of `size`-byte registers at
    /// `sp + off` reaches it directly from sp or x29.
    fn vec_near(&self, off: i64, size: i64, pair: bool) -> bool {
        if pair {
            !self.is_far(off, size)
        } else {
            fits_ldst(off, size) || self.fp_dist(off).is_some_and(|d| (1..=256).contains(&d))
        }
    }

    /// The base register (x16 or x17) and displacement of a vector access
    /// (a pair when `pair`) at `sp + off` out of reach of sp and x29.
    ///
    /// Inline copies and zero fills address their stack slots this way: x16
    /// and x17 hold `sp + b` for two bases (one for the source, one for the
    /// destination of a copy), so the vector data never competes with them.
    /// A base is set by one `add`, as the address register it replaces in
    /// a copy through registers, and kept while [`keeps_address_regs`] says
    /// so. A new base replaces one that no later far vector access within
    /// the lookahead window needs.
    fn vec_far(&mut self, off: i64, size: i64, pair: bool) -> Option<(u32, i64)> {
        let fits = |d: i64| if pair { pair_fits(d, size) } else { fits_ldst(d, size) };
        if let Some((31, b)) = self.far_base
            && fits(off - b)
        {
            return Some((16, off - b));
        }
        if let Some((31, b)) = self.page_base
            && fits(off - b)
        {
            return Some((17, off - b));
        }
        if off < 0 {
            return None;
        }
        // One `add`: of `off`, or of a multiple of 4096 next to it. Two
        // (`add` of the page, then of the rest) for a pair that two more
        // far accesses share.
        let page = off & !4095;
        let b = if imm12(off as u64).is_some() {
            off
        } else if let Some(m) = [page, page + 4096].into_iter().find(|&m| imm12(m as u64).is_some() && fits(off - m)) {
            m
        } else if pair && self.vec_far_ahead(off) >= 2 {
            off
        } else {
            return None;
        };
        // From 16 MiB, `add_imm` builds the offset in x16 first.
        let far = b >= 1 << 24;
        let needed = |em: &Self, base: Option<i64>| base.is_some_and(|b| em.vec_far_ahead(b) > 0);
        let x17 = needed(self, self.far_base.and_then(|(r, b)| (r == 31).then_some(b)))
            && !needed(self, self.page_base.and_then(|(r, b)| (r == 31).then_some(b)));
        let rd = if x17 { 17 } else { 16 };
        self.add_imm(rd, 31, b);
        if x17 {
            self.page_base = Some((31, b));
            if far {
                self.far_base = None;
            }
        } else {
            self.far_base = Some((31, b));
        }
        Some((rd, off - b))
    }

    /// The vector accesses out of reach of sp and x29 within reach of
    /// `sp + b` among the instructions after the current one, up to a call
    /// or a branch.
    fn vec_far_ahead(&self, b: i64) -> u32 {
        let mut n = 0;
        for j in self.at + 1..(self.at + 1 + 16).min(self.blk_end) {
            let (mem, size, pair) = match self.insts[j as usize] {
                MInst::LoadPair { op: LoadOp::Q128, mem, .. } | MInst::StorePair { op: StoreOp::Q128, mem, .. } => (mem, 16, true),
                MInst::Load { op: LoadOp::Q128, mem, .. } | MInst::Store { op: StoreOp::Q128, mem, .. } => (mem, 16, false),
                ref mi if crate::lower::mem_effect(mi) == 2 => break,
                _ => continue,
            };
            let AMode::Slot { slot, off } = mem else { continue };
            let o = self.slot_off[slot as usize] as i64 + off;
            let d = o - b;
            if !self.vec_near(o, size, pair) && if pair { pair_fits(d, size) } else { fits_ldst(d, size) } {
                n += 1;
            }
        }
        n
    }

    /// The far pairs (see [`Emitter::far_disp`]) within reach of `base + b`
    /// among the instructions after the current one, up to a call, branch,
    /// or modification of `base` / `x16`.
    fn far_pairs_ahead(&self, base: u32, b: i64) -> u32 {
        let mut n = 0;
        for j in self.at + 1..(self.at + 1 + 16).min(self.blk_end) {
            let mut mi = self.insts[j as usize];
            match mi {
                MInst::LoadPair { op, mem, .. } => {
                    let size = 1i64 << op.log2();
                    let matched_off = match mem {
                        AMode::Slot { slot, off } if base == 31 => Some(self.slot_off[slot as usize] as i64 + off),
                        AMode::OutArg { off } if base == 31 => Some(off),
                        AMode::RegOff { rn, off } if base != 31 && hw(rn.to_preg()) == base => Some(off),
                        _ => None,
                    };
                    if let Some(off) = matched_off {
                        let far = if base == 31 { self.is_far(off, size) } else { !pair_fits(off, size) };
                        if far && pair_fits(off - b, size) {
                            n += 1;
                        }
                    }
                }
                MInst::StorePair { op, mem, .. } => {
                    let size = 1i64 << op.log2();
                    let matched_off = match mem {
                        AMode::Slot { slot, off } if base == 31 => Some(self.slot_off[slot as usize] as i64 + off),
                        AMode::OutArg { off } if base == 31 => Some(off),
                        AMode::RegOff { rn, off } if base != 31 && hw(rn.to_preg()) == base => Some(off),
                        _ => None,
                    };
                    if let Some(off) = matched_off {
                        let far = if base == 31 { self.is_far(off, size) } else { !pair_fits(off, size) };
                        if far && pair_fits(off - b, size) {
                            n += 1;
                        }
                    }
                }
                MInst::Load { mem: AMode::Symbol { .. }, .. } | MInst::Store { mem: AMode::Symbol { .. }, .. } => break,
                MInst::Store { .. } => {}
                MInst::StackAddr { slot, off, .. } => {
                    let o = self.slot_off[slot as usize] as i64 + off;
                    if o.unsigned_abs() >= (1 << 24) {
                        break;
                    }
                }
                MInst::SymbolAddr { offset, .. } => {
                    if offset.unsigned_abs() >= (1 << 24) {
                        break;
                    }
                }
                MInst::MemInline { .. } | MInst::Raw { .. } => break,
                _ if crate::lower::mem_effect(&mi) == 2 => break,
                _ => {}
            }
            if base != 31 {
                let mut writes_base = false;
                mi.visit_operands(self.infos, &mut |r, k| {
                    if k != forge_codegen::OperandKind::Use && !is_fpr(r.to_preg()) && hw(r.to_preg()) == base {
                        writes_base = true;
                    }
                });
                if writes_base {
                    break;
                }
            }
        }
        n
    }

    /// The `ldp` / `stp` that does the allocator moves `gap[k]` and
    /// `gap[k + 1]` at once (see [`Emitter::edit_pair`]); `gap` holds the
    /// moves of one gap.
    fn pair_edits(&mut self, gap: &[forge_codegen::Edit], k: usize) -> Option<u32> {
        let (load, r1, r2, off, size) = self.edit_pair(&gap[k], &gap[k + 1])?;
        let log2 = if size == 16 { 4 } else { 3 };
        // From sp, or from x29 for a slot at the top of a large frame, or
        // from x16 (not while it is the scratch location of these moves).
        let (base, off) = if off >= 0 && pair_fits(off, size) {
            (31, off)
        } else {
            match self.fp_dist(off) {
                Some(d) if d % size == 0 && (1..=64 * size).contains(&d) => (29, -d),
                _ => {
                    let scratch = gap.iter().any(|e| e.from.uses_scratch() || e.to.uses_scratch());
                    let d = self.far_disp(31, off, size, |em, b| {
                        if scratch {
                            return 0;
                        }
                        let (mut n, mut j) = (0, k + 2);
                        while j + 1 < gap.len() {
                            if let Some((_, _, _, o, sz)) = em.edit_pair(&gap[j], &gap[j + 1])
                                && sz == size
                                && em.is_far(o, size)
                                && pair_fits(o - b, size)
                            {
                                n += 1;
                                j += 2;
                            } else {
                                j += 1;
                            }
                        }
                        n
                    })?;
                    (16, d)
                }
            }
        };
        if load {
            self.cp_def(r1);
            self.cp_def(r2);
        }
        Some(enc_pair(load, is_fpr(r1), log2, 2, hw(r1), hw(r2), base, off as i32))
    }

    /// Emits an allocator move; `vec` moves a 128-bit vector value.
    fn emit_edit(&mut self, from: Loc, to: Loc, vec: bool) -> R<()> {
        if vec {
            return self.emit_vec_edit(from, to);
        }
        match (from, to) {
            (Loc::Reg(a), Loc::Reg(b)) => self.mov_preg(b, a),
            (Loc::Reg(a), Loc::Stack(s)) => {
                let op = if is_fpr(a) { StoreOp::F64 } else { StoreOp::X64 };
                let off = self.spill_off(s);
                self.store(op, hw(a), 31, off)?;
            }
            (Loc::Stack(s), Loc::Reg(b)) => {
                let op = if is_fpr(b) { LoadOp::F64 } else { LoadOp::X64 };
                let off = self.spill_off(s);
                self.load(op, hw(b), 31, off)?;
            }
            (Loc::Stack(s), Loc::Stack(t)) => {
                let (o1, o2) = (self.spill_off(s), self.spill_off(t));
                self.load(LoadOp::X64, 17, 31, o1)?;
                self.store(StoreOp::X64, 17, 31, o2)?;
            }
            (Loc::Reg(a), Loc::Scratch) => self.mov_preg(X16, a),
            (Loc::Scratch, Loc::Reg(b)) => self.mov_preg(b, X16),
            (Loc::Stack(s), Loc::Scratch) => {
                let off = self.spill_off(s);
                self.load(LoadOp::X64, 16, 31, off)?
            }
            (Loc::Scratch, Loc::Stack(t)) => {
                let off = self.spill_off(t);
                self.store(StoreOp::X64, 16, 31, off)?
            }
            (Loc::Scratch, Loc::Scratch) => {}
            (Loc::Remat(v), to) => self.remat(v, to)?,
            (Loc::RematBase(v, base), to) => self.remat_base(v, base, to)?,
            (_, Loc::Remat(_) | Loc::RematBase(_, _)) => return err("internal: move into a rematerialized location"),
        }
        Ok(())
    }

    /// 128-bit moves: q-register loads/stores (vector spill slots are 16-byte
    /// aligned) and full `mov v.16b` copies. The allocator breaks 128-bit
    /// cycles through a spill slot, so the 64-bit scratch never appears.
    fn emit_vec_edit(&mut self, from: Loc, to: Loc) -> R<()> {
        match (from, to) {
            (Loc::Reg(a), Loc::Reg(b)) if is_fpr(a) && is_fpr(b) => self.vmov(b, a),
            (Loc::Reg(a), Loc::Stack(s)) if is_fpr(a) => {
                let off = self.spill_off(s);
                self.store(StoreOp::Q128, hw(a), 31, off)?;
            }
            (Loc::Stack(s), Loc::Reg(b)) if is_fpr(b) => {
                let off = self.spill_off(s);
                self.load(LoadOp::Q128, hw(b), 31, off)?;
            }
            (Loc::Remat(v), to) => self.remat(v, to)?,
            (Loc::Stack(s), Loc::Stack(t)) => {
                // Two 8-byte halves through x17 (x16 may hold the 64-bit
                // scratch value of the same parallel move).
                for k in 0..2 {
                    let (o1, o2) = (self.spill_off(s) + 8 * k, self.spill_off(t) + 8 * k);
                    self.load(LoadOp::X64, 17, 31, o1)?;
                    self.store(StoreOp::X64, 17, 31, o2)?;
                }
            }
            _ => return err(format!("internal: unsupported 128-bit move {from:?} -> {to:?}")),
        }
        Ok(())
    }

    fn vmov(&mut self, rd: PReg, rn: PReg) {
        if rd != rn {
            self.put(enc_vmov16b(hw(rd), hw(rn)));
        }
    }

    /// The address `target + offset` in register `d`.
    fn symbol_addr(&mut self, d: u32, target: RelocTarget, offset: i64, got: bool) {
        // What the relocations add, and what an `add` does after them.
        let (in_reloc, after) = if !got && sym_offset_in_reach(offset) { (offset, 0) } else { (0, offset) };
        if got {
            self.reloc(RelocKind::Arm64GotPage21, target, 0);
            self.put(enc_adrp(d));
            self.reloc(RelocKind::Arm64GotPageOff12, target, 0);
            self.put(enc_ldst_uimm(ldst_base_load(LoadOp::X64), d, d, 0));
        } else {
            self.reloc(RelocKind::Arm64Page21, target, in_reloc);
            self.put(enc_adrp(d));
            self.reloc(RelocKind::Arm64PageOff12, target, in_reloc);
            self.put(enc_alu_imm12(AluOp::Add, Size::X, d, d, 0, false));
        }
        if after != 0 {
            self.add_imm(d, d, after);
        }
    }

    /// Recomputes the constant defining vreg `v` into `to`.
    fn remat(&mut self, v: u32, to: Loc) -> R<()> {
        let di = self.remat_def[v as usize];
        if di == NONE {
            return err("internal: rematerialization of a non-constant");
        }
        let definition = self.insts[di as usize];
        // int_const checks the old destination before recording the new value.
        if let Loc::Reg(p) = to && (is_fpr(p) || !matches!(definition, MInst::LoadConst { .. } | MInst::FpuLoadConst { .. })) {
            self.cp_def(p);
        }
        let (bits, is_float, sz) = match definition {
            MInst::VecLoadConst { bits, .. } => {
                let b = bits[0] as u128 | (bits[1] as u128) << 64;
                match to {
                    Loc::Reg(p) if is_fpr(p) => self.vec_const(hw(p), b),
                    Loc::Stack(s) => {
                        for (k, bits) in bits.into_iter().enumerate() {
                            // Zero halves store xzr directly.
                            let rt = if bits == 0 { 31 } else { 17 };
                            if bits != 0 {
                                materialize_const(17, bits, Size::X, |w| self.put(w));
                            }
                            let off = self.spill_off(s) + 8 * k as i64;
                            self.store(StoreOp::X64, rt, 31, off)?;
                        }
                    }
                    _ => return err(format!("internal: vector constant rematerialized into {to:?}")),
                }
                return Ok(());
            }
            MInst::StackAddr { slot, off, .. } => {
                let o = self.slot_off[slot as usize] as i64 + off;
                match to {
                    Loc::Reg(p) if !is_fpr(p) => {
                        self.sp_addr(hw(p), o);
                    }
                    Loc::Scratch => self.sp_addr(16, o),
                    Loc::Stack(s) => {
                        self.sp_addr(17, o);
                        let off = self.spill_off(s);
                        self.store(StoreOp::X64, 17, 31, off)?;
                    }
                    _ => return err(format!("internal: slot address rematerialized into {to:?}")),
                }
                return Ok(());
            }
            MInst::SymbolAddr { target, offset, got, .. } => {
                match to {
                    Loc::Reg(p) if !is_fpr(p) => self.symbol_addr(hw(p), target, offset, got),
                    Loc::Scratch => self.symbol_addr(16, target, offset, got),
                    Loc::Stack(s) => {
                        self.symbol_addr(17, target, offset, got);
                        let off = self.spill_off(s);
                        self.store(StoreOp::X64, 17, 31, off)?;
                    }
                    _ => return err(format!("internal: symbol address rematerialized into {to:?}")),
                }
                return Ok(());
            }
            MInst::LoadConst { sz, value, .. } => (value, false, sz),
            MInst::FpuLoadConst { sz, bits, .. } => {
                (if sz == FSize::S { bits & 0xffff_ffff } else { bits }, true, if sz == FSize::S { Size::W } else { Size::X })
            }
            _ => return err("internal: bad remat definition"),
        };
        match to {
            Loc::Reg(p) if is_fpr(p) => self.fp_const(hw(p), bits, if sz == Size::W { FSize::S } else { FSize::D }),
            Loc::Reg(p) => self.int_const(hw(p), bits, sz),
            Loc::Scratch => self.int_const(16, bits, Size::X),
            Loc::Stack(s) => {
                // A zero spills as `str xzr` (as ordinary integer stores do).
                let rt = if bits == 0 { 31 } else { 17 };
                if bits != 0 {
                    self.int_const(17, bits, Size::X);
                }
                let off = self.spill_off(s);
                self.store(StoreOp::X64, rt, 31, off)?;
            }
            Loc::Remat(_) | Loc::RematBase(_, _) => return err("internal: remat to remat"),
        }
        let _ = is_float;
        Ok(())
    }

    /// Recomputes a 1-input rematerializable vreg (`AddImm` / `SubImm`) from
    /// its live base register (`Some(r)` or `None` = scratch `x16`) into `to`.
    fn remat_base(&mut self, v: u32, base: Option<PReg>, to: Loc) -> R<()> {
        let di = self.remat_def[v as usize];
        if di == NONE {
            return err("internal: remat_base of an unknown definition");
        }
        let src_hw = base.map_or(16, hw);
        let MInst::AluRRImm12 { op: op @ (AluOp::Add | AluOp::Sub), sz, imm, lsl12, .. } = self.insts[di as usize] else {
            return err("internal: bad remat_base definition");
        };
        match to {
            Loc::Reg(p) if !is_fpr(p) => {
                self.cp_def(p);
                self.put(enc_alu_imm12(op, sz, hw(p), src_hw, imm, lsl12));
            }
            Loc::Scratch => {
                self.put(enc_alu_imm12(op, sz, 16, src_hw, imm, lsl12));
            }
            Loc::Stack(s) => {
                self.put(enc_alu_imm12(op, sz, 17, src_hw, imm, lsl12));
                let off = self.spill_off(s);
                self.store(StoreOp::X64, 17, 31, off)?;
            }
            _ => return err(format!("internal: add-imm rematerialized into {to:?}")),
        }
        Ok(())
    }

    /// Materializes an integer constant into `rd`, using the literal pool only
    /// when pooling saves code+pool bytes over inline `movz`/`movk`.
    fn int_const(&mut self, rd: u32, bits: u64, sz: Size) {
        let dest = PReg(rd as u8);
        let bits = if sz == Size::W { bits & 0xffff_ffff } else { bits };
        if self.constants.get(dest) == Some(bits) { return; }
        let cost = const_cost(bits, sz);
        if cost > 1 && let Some(src) = self.constants.register_holding(bits) {
            self.copy(dest, src);
            return;
        }
        self.cp_def(dest);
        self.constants.set(dest, Some(bits));
        let byte_size = if sz == Size::W { 4 } else { 8 };
        let use_pool = !self.no_pool && (cost >= 4 || (cost >= 2 && {
            let already_pooled = self.pool.iter().any(|l| l.size == byte_size && l.bits == bits as u128);
            if already_pooled {
                true
            } else {
                let is_w = sz == Size::W;
                let uses = self.const_uses.iter().find(|e| e.0 == bits && e.1 == is_w).map_or(1, |e| e.2);
                (cost == 3 && uses >= 2) || (cost == 2 && uses >= if is_w { 3 } else { 4 })
            }
        }));
        if use_pool {
            let idx = intern_literal(self.pool, bits as u128, byte_size);
            self.pool_fix.push((self.pos(), idx));
            self.put(enc_ldr_int_literal(sz, rd, 0));
        } else {
            materialize_const(rd, bits, sz, |w| self.put(w));
        }
    }

    /// Materializes a scalar float constant into `rd`: `movi`/`fmov #imm`,
    /// a single `mov` + `fmov`, else an `ldr s|d` literal (one instruction,
    /// which keeps rematerialization under register pressure cheap).
    fn fp_const(&mut self, rd: u32, bits: u64, sz: FSize) {
        if sz == FSize::H {
            self.fp_const(rd, bits & 0xffff, FSize::S);
            return;
        }
        let (bits, isz) = if sz == FSize::S { (bits & 0xffff_ffff, Size::W) } else { (bits, Size::X) };
        if bits == 0 {
            self.put(enc_movi_zero(rd));
        } else if let Some(i8) = fp_imm8(bits, sz) {
            self.put(enc_fmov_imm(sz, rd, i8));
        } else if self.no_pool || const_cost(bits, isz) <= 1 {
            materialize_const(16, bits, isz, |w| self.put(w));
            self.put(enc_mov_to_fpu(sz, rd, 16));
        } else {
            self.literal(rd, bits as u128, if sz == FSize::S { 2 } else { 3 });
        }
    }

    /// `ldr` (s/d/q per `log2`) of `bits` from the literal pool.
    fn literal(&mut self, rd: u32, bits: u128, log2: u32) {
        let size = 1 << log2;
        let idx = intern_literal(self.pool, bits, size);
        self.pool_fix.push((self.pos(), idx));
        self.put(enc_ldr_fp_literal(log2, rd, 0));
    }

    /// Materializes a 128-bit constant into vector register `rd` (may use x16).
    fn vec_const(&mut self, rd: u32, bits: u128) {
        if let Some((op, cmode, imm)) = vec_modimm(bits) {
            self.put(enc_vec_modimm(rd, op, cmode, imm));
            return;
        }
        // Sign-bit patterns: fneg of an immediate (e.g. 0x8000... = -0.0).
        let s64 = 1u128 << 63 | 1u128 << 127;
        let s32 = 0x8000_0000_8000_0000_8000_0000_8000_0000u128;
        for (size, sign) in [(3u8, s64), (2, s32)] {
            if let Some((op, cmode, imm)) = vec_modimm(bits ^ sign) {
                self.put(enc_vec_modimm(rd, op, cmode, imm));
                self.put(enc_vec_rr(VecOp2::Fneg, size, rd, rd));
                return;
            }
        }
        // Splat of a lane value that one mov(z/n) or orr materializes.
        for size in [1u8, 2, 3] {
            let lb = 8u32 << size;
            let m = u128::MAX >> (128 - lb);
            let e = bits & m;
            let splat = (0..128 / lb).fold(0u128, |a, i| a | e << (i * lb));
            if splat == bits {
                let sz = if size == 3 { Size::X } else { Size::W };
                if const_cost(e as u64, sz) <= 1 {
                    materialize_const(16, e as u64, sz, |w| self.put(w));
                    self.put(enc_dup_gpr(size, rd, 16));
                    return;
                }
            }
        }
        if !self.no_pool {
            self.literal(rd, bits, 4);
            return;
        }
        let (lo, hi) = (bits as u64, (bits >> 64) as u64);
        materialize_const(16, lo, Size::X, |w| self.put(w));
        if lo == hi {
            self.put(enc_dup_gpr(3, rd, 16));
        } else {
            self.put(enc_mov_to_fpu(FSize::D, rd, 16));
            materialize_const(16, hi, Size::X, |w| self.put(w));
            self.put(enc_ins_d1(rd, 16));
        }
    }

    /// Copies between physical registers of any class (64 bits).
    fn mov_preg(&mut self, rd: PReg, rn: PReg) {
        if rd == rn {
            return;
        }
        match (is_fpr(rd), is_fpr(rn)) {
            (false, false) => self.put(enc_alu_rrr(AluOp::Orr, Size::X, hw(rd), 31, hw(rn))),
            // mov.16b: a rename-time move, where fmov d, d is an FP uop
            // with latency (the upper lanes of a scalar are don't-care).
            (true, true) => self.put(enc_vmov16b(hw(rd), hw(rn))),
            (true, false) => self.put(enc_mov_to_fpu(FSize::D, hw(rd), hw(rn))),
            (false, true) => self.put(enc_mov_from_fpu(FSize::D, hw(rd), hw(rn))),
        }
    }

    // ---------------------------------------------------- memory access

    /// `ldr`-family access at `[base + off]`; `base` may be 31 = SP. Uses x17
    /// for out-of-range offsets.
    fn access(&mut self, base_word: u32, log2: u32, rt: u32, base: u32, off: i64) -> R<()> {
        let size = 1i64 << log2;
        if off >= 0 && off % size == 0 && off / size < 4096 {
            self.put(enc_ldst_uimm(base_word, rt, base, (off / size) as u32));
        } else if (-256..256).contains(&off) {
            self.put(enc_ldst_simm9(base_word, rt, base, off as i32));
        } else {
            // (bit 26 set: rt is a SIMD&FP register, v17 does not clash.)
            if (rt == 17 && base_word & (1 << 26) == 0) || base == 17 {
                // x17 is the data or the base (a stack-to-stack move or a
                // rematerialized constant, in a frame over 32 KB): the
                // offset goes in x16, which may hold the scratch value of
                // the same parallel move, so it is saved below sp around
                // the access. (Lowering sp keeps the frame above it safe.)
                if rt == 16 && base_word & (1 << 26) == 0 {
                    return err(format!("internal: x16 and x17 both taken in a large-offset access (off {off})"));
                }
                let off = if base == 31 { off + 16 } else { off };
                self.put(enc_ldp_stp(false, false, 3, 16, 31, 31, -16));
                materialize_const(16, off as u64, Size::X, |w| self.put(w));
                self.put(enc_ldst_reg(base_word, rt, base, 16, 3, false));
                self.put(enc_ldp_stp(true, false, 1, 16, 31, 31, 16));
                return Ok(());
            }
            // Large fields often fit a shifted add/sub plus the load's
            // displacement. Avoid constructing a multi-instruction constant.
            // Try both adjacent pages so unaligned accesses near a page end
            // can use a negative unscaled displacement.
            let page = off.div_euclid(4096);
            for high in [page, page + 1] {
                if high.unsigned_abs() > 4095 {
                    continue;
                }
                let low = off - high * 4096;
                let scaled = low >= 0 && low % size == 0 && low / size < 4096;
                if scaled || (-256..256).contains(&low) {
                    self.address_page(base, high);
                    self.put(if scaled { enc_ldst_uimm(base_word, rt, 17, (low / size) as u32) }
                        else { enc_ldst_simm9(base_word, rt, 17, low as i32) });
                    return Ok(());
                }
            }
            materialize_const(17, off as u64, Size::X, |w| self.put(w));
            self.put(enc_ldst_reg(base_word, rt, base, 17, 3, false));
        }
        Ok(())
    }

    fn address_page(&mut self, base: u32, high: i64) {
        if self.page_base != Some((base, high * 4096)) {
            let op = if high < 0 { AluOp::Sub } else { AluOp::Add };
            self.put(enc_alu_imm12(op, Size::X, 17, base, high.unsigned_abs() as u16, true));
            self.page_base = Some((base, high * 4096));
        }
    }

    fn load(&mut self, op: LoadOp, rt: u32, base: u32, off: i64) -> R<()> {
        self.access(ldst_base_load(op), op.log2(), rt, base, off)
    }
    fn store(&mut self, op: StoreOp, rt: u32, base: u32, off: i64) -> R<()> {
        self.access(ldst_base_store(op), op.log2(), rt, base, off)
    }

    fn mem(&mut self, base_word: u32, log2: u32, rt: u32, m: AMode) -> R<()> {
        match m {
            AMode::Symbol { data, off } => {
                let target = RelocTarget::Data(data);
                self.reloc(RelocKind::Arm64Page21, target, off);
                self.put(enc_adrp(16));
                self.reloc(RelocKind::Arm64PageOff12, target, off);
                self.put(enc_ldst_uimm(base_word, rt, 16, 0));
                Ok(())
            }
            AMode::RegOff { rn, off } => self.access(base_word, log2, rt, hw(rn.to_preg()), off),
            AMode::Slot { slot, off } => {
                let o = self.slot_off[slot as usize] as i64 + off;
                // A 16-byte vector access out of reach of sp (a copy tail):
                // from x29, or from a far base its copy shares.
                if log2 == 4 && base_word & (1 << 26) != 0 && !fits_ldst(o, 16) {
                    if let Some(d) = self.fp_dist(o)
                        && (1..=256).contains(&d)
                    {
                        self.put(enc_ldst_simm9(base_word, rt, 29, -d as i32));
                        return Ok(());
                    }
                    if let Some((rn, d)) = self.vec_far(o, 16, false) {
                        self.put(if d >= 0 && d % 16 == 0 && d / 16 < 4096 {
                            enc_ldst_uimm(base_word, rt, rn, (d / 16) as u32)
                        } else {
                            enc_ldst_simm9(base_word, rt, rn, d as i32)
                        });
                        return Ok(());
                    }
                }
                self.access(base_word, log2, rt, 31, o)
            }
            AMode::OutArg { off } => self.access(base_word, log2, rt, 31, off),
            AMode::InArg { off } => self.access(base_word, log2, rt, 29, 16 + i64::from(self.frame.home()) + off),
            AMode::RegReg { rn, rm, scaled } => {
                self.put(enc_ldst_reg(base_word, rt, hw(rn.to_preg()), hw(rm.to_preg()), 3, scaled && log2 > 0));
                Ok(())
            }
            AMode::RegExt { rn, rm, signed, scaled } => {
                let opt = if signed { 6 } else { 2 };
                self.put(enc_ldst_reg(base_word, rt, hw(rn.to_preg()), hw(rm.to_preg()), opt, scaled && log2 > 0));
                Ok(())
            }
        }
    }

    /// ldp/stp of two 4-, 8- or 16-byte registers at `m` and `m + size`; two
    /// single accesses when the offset is not a scaled 7-bit immediate.
    fn mem_pair(&mut self, op: PairOp, r1: u32, r2: u32, m: AMode) -> R<()> {
        let fp = op.fp();
        let log2 = op.log2();
        let (base, off) = match m {
            AMode::RegOff { rn, off } => (hw(rn.to_preg()), off),
            AMode::Slot { slot, off } => (31, self.slot_off[slot as usize] as i64 + off),
            AMode::OutArg { off } => (31, off),
            AMode::InArg { off } => (29, 16 + i64::from(self.frame.home()) + off),
            _ => return err("internal: register-offset load/store pair"),
        };
        let size = 1i64 << log2;
        let pair = |rn, disp| op.encode(2, r1, r2, rn, disp);
        if off % size == 0 && (-64 * size..64 * size).contains(&off) {
            self.put(pair(base, off as i32));
            return Ok(());
        }
        // Out of reach from sp, but within reach below x29.
        if base == 31
            && let Some(d) = self.fp_dist(off)
            && d % size == 0
            && (1..=64 * size).contains(&d)
        {
            let d = -d as i32;
            self.put(pair(29, d));
            return Ok(());
        }
        // A pair of Q registers: from x16 or x17 (see `vec_far`).
        if base == 31
            && fp
            && size == 16
            && let Some((rn, d)) = self.vec_far(off, size, true)
        {
            self.put(pair(rn, d as i32));
            return Ok(());
        }
        // Out of reach of direct addressing: from x16, when several pairs share it.
        if (base == 31 || (base != 16 && (fp || (r1 != 16 && r2 != 16))))
            && let Some(d) = self.far_disp(base, off, size, |em, b| em.far_pairs_ahead(base, b))
        {
            let d = d as i32;
            self.put(pair(16, d));
            return Ok(());
        }
        if base != 17 && (fp || (r1 != 17 && r2 != 17)) && (off < -256 || off / size >= 4096) {
            let page = off.div_euclid(4096);
            for high in [page, page + 1] {
                if high.unsigned_abs() <= 4095 {
                    let low = off - high * 4096;
                    if pair_fits(low, size) {
                        self.address_page(base, high);
                        self.put(pair(17, low as i32));
                        return Ok(());
                    }
                }
            }
        }
        let base_word = match op {
            PairOp::Load(op) => ldst_base_load(op),
            PairOp::Store(op) => ldst_base_store(op),
        };
        // A load overwriting the base register goes last.
        if matches!(op, PairOp::Load(_)) && r1 == base && !fp {
            self.access(base_word, log2, r2, base, off + size)?;
            self.access(base_word, log2, r1, base, off)
        } else {
            self.access(base_word, log2, r1, base, off)?;
            self.access(base_word, log2, r2, base, off + size)
        }
    }

    /// The distance from `sp + off` up to x29, when the frame fixes it (a
    /// realigned frame does not).
    fn fp_dist(&self, off: i64) -> Option<i64> {
        let fr = self.frame;
        (fr.needs_frame && fr.realign == 0).then(|| fr.locals as i64 + fr.cs_size as i64 - off)
    }

    /// rd = sp + off: from x29 when that takes one instruction and sp two.
    fn sp_addr(&mut self, rd: u32, off: i64) {
        if imm12(off as u64).is_none()
            && let Some(d) = self.fp_dist(off)
            && d > 0
            && let Some((i, sh)) = imm12(d as u64)
        {
            self.put(enc_alu_imm12(AluOp::Sub, Size::X, rd, 29, i, sh));
        } else {
            self.add_imm(rd, 31, off);
        }
    }

    /// rd = rn + imm (any 64-bit immediate); rn may be SP (31). Uses x16
    /// for large values.
    fn add_imm(&mut self, rd: u32, rn: u32, imm: i64) {
        let (op, mag) = if imm >= 0 { (AluOp::Add, imm as u64) } else { (AluOp::Sub, imm.unsigned_abs()) };
        if let Some((i, sh)) = imm12(mag) {
            self.put(enc_alu_imm12(op, Size::X, rd, rn, i, sh));
        } else if mag < (1 << 24) {
            self.put(enc_alu_imm12(op, Size::X, rd, rn, (mag >> 12) as u16, true));
            self.put(enc_alu_imm12(op, Size::X, rd, rd, (mag & 0xfff) as u16, false));
        } else {
            materialize_const(16, mag, Size::X, |w| self.put(w));
            // add/sub (extended register, uxtx) allows SP as rn/rd.
            self.put(enc_alu_rrr_ext(op, Size::X, rd, rn, 16, ExtOp::Uxtx, 0));
        }
    }

    // ------------------------------------------------------ instructions

    fn emit_inst(&mut self, mi: &MInst, next: u32, forward: &[u32], jt: &[u32]) -> R<()> {
        let h = |r: Reg| hw(r.to_preg());
        match *mi {
            MInst::AluRRR { op, sz, rd, rn, rm } => self.put(enc_alu_rrr(op, sz, h(rd), h(rn), h(rm))),
            MInst::AluRRRShift { op, sz, rd, rn, rm, shift, amt } => {
                self.put(enc_alu_rrr_shift(op, sz, h(rd), h(rn), h(rm), shift, amt))
            }
            MInst::AluRRRExt { op, sz, rd, rn, rm, ext, amt } => {
                if rn.to_preg() == XZR {
                    return err("extended-register ALU op with zero register as rn");
                }
                self.put(enc_alu_rrr_ext(op, sz, h(rd), h(rn), h(rm), ext, amt))
            }
            MInst::AluRRImm12 { op, sz, rd, rn, imm, lsl12 } => self.put(enc_alu_imm12(op, sz, h(rd), h(rn), imm, lsl12)),
            MInst::AluRRImmLogic { op, sz, rd, rn, bits } => self.put(enc_logic_imm(op, sz, h(rd), h(rn), bits)),
            MInst::AluRRRR { op, sz, rd, rn, rm, ra } => self.put(enc_alu3(op, sz, h(rd), h(rn), h(rm), h(ra))),
            MInst::BitRR { op, sz, rd, rn } => self.put(enc_bit(op, sz, h(rd), h(rn))),
            MInst::Bfm { signed, sz, rd, rn, immr, imms } => self.put(enc_bfm(signed, sz, h(rd), h(rn), immr, imms)),
            MInst::BfmInsert { sz, rd, base, src, immr, imms } => {
                let (d, b, s) = (h(rd), h(base), h(src));
                if d == b {
                    self.put(enc_bfm_insert(sz, d, s, immr, imms));
                } else if d != s {
                    self.mov_preg(rd.to_preg(), base.to_preg());
                    self.put(enc_bfm_insert(sz, d, s, immr, imms));
                } else if immr > 0 && imms + 1 == immr && (immr as u32) < sz.bits() {
                    // `bfi d, s, #lsb, #(bits - lsb)` when `d == s`:
                    // `(base & ((1 << lsb) - 1)) | (src << lsb)` in 2 insns without `mov`.
                    let lsb = sz.bits() - immr as u32;
                    let clear_mask = (1u64 << lsb) - 1;
                    let bits = logical_imm(clear_mask, sz.bits()).expect("contiguous low mask is a valid logical imm");
                    self.put(enc_logic_imm(AluOp::And, sz, 16, b, bits));
                    self.put(enc_alu_rrr_shift(AluOp::Orr, sz, d, 16, s, ShiftOp::Lsl, lsb as u8));
                } else {
                    self.put(enc_alu_rrr(AluOp::Orr, Size::X, 16, 31, s));
                    self.mov_preg(rd.to_preg(), base.to_preg());
                    self.put(enc_bfm_insert(sz, d, 16, immr, imms));
                }
            }
            MInst::Extr { sz, rd, rn, rm, lsb } => self.put(enc_extr(sz, h(rd), h(rn), h(rm), lsb)),
            MInst::LoadConst { sz, rd, value } => self.int_const(h(rd), value, sz),
            MInst::Mov { rd, rm } => self.mov_preg(rd.to_preg(), rm.to_preg()),
            MInst::FMov { rd, rn } => self.mov_preg(rd.to_preg(), rn.to_preg()),
            MInst::VMov { rd, rn } => self.vmov(rd.to_preg(), rn.to_preg()),
            MInst::VecFromHalves { rd, lo, hi } => {
                self.put(enc_mov_to_fpu(FSize::D, h(rd), h(lo)));
                self.put(enc_ins_d1(h(rd), h(hi)));
            }
            MInst::VecGetHi { rd, rn } => self.put(enc_umov_d1(h(rd), h(rn))),
            MInst::CSel { op, sz, cond, rd, rn, rm } => self.put(enc_csel(op, sz, cond, h(rd), h(rn), h(rm))),
            MInst::Prefetch { hint, mem } => self.mem(0xf980_0000, 3, u32::from(hint), mem)?,
            MInst::CCmp { sz, rn, rm, nzcv, cond } => self.put(enc_ccmp(sz, h(rn), h(rm), nzcv, cond)),
            MInst::CCmpImm { sz, rn, imm, nzcv, cond, neg } => {
                self.put(if neg { enc_ccmn_imm(sz, h(rn), imm, nzcv, cond) } else { enc_ccmp_imm(sz, h(rn), imm, nzcv, cond) })
            }
            MInst::Load { op, rd, mem } => self.mem(ldst_base_load(op), op.log2(), h(rd), mem)?,
            MInst::Store { op, rt, mem } => {
                self.mem(ldst_base_store(op), op.log2(), h(rt), mem)?;
                if let Some(stores) = &mut self.debug_stores
                    && let AMode::Slot { slot, off } = mem
                {
                    stores.store(slot, off, 1 << op.log2(), self.code.len() as u32);
                }
            }
            MInst::LoadPair { op, rd1, rd2, mem } => {
                self.mem_pair(PairOp::Load(op), h(rd1), h(rd2), mem)?
            }
            MInst::StorePair { op, rt1, rt2, mem } => {
                self.mem_pair(PairOp::Store(op), h(rt1), h(rt2), mem)?
            }
            MInst::FpuRR { op, sz, rd, rn } => self.put(enc_fpu_rr(op, sz, h(rd), h(rn))),
            MInst::FpuRRR { op, sz, rd, rn, rm } => self.put(enc_fpu_rrr(op, sz, h(rd), h(rn), h(rm))),
            MInst::FpuCmp { sz, rn, rm } => self.put(enc_fcmp(sz, h(rn), h(rm))),
            MInst::FpuCCmp { sz, rn, rm, nzcv, cond } => self.put(enc_fccmp(sz, h(rn), h(rm), nzcv, cond)),
            MInst::FpuCsel { sz, cond, rd, rn, rm } => self.put(enc_fcsel(sz, cond, h(rd), h(rn), h(rm))),
            MInst::FpuLoadConst { sz, rd, bits } => self.fp_const(h(rd), bits, sz),
            MInst::MovToFpu { sz, rd, rn } => self.put(enc_mov_to_fpu(sz, h(rd), h(rn))),
            MInst::MovFromFpu { sz, rd, rn } => self.put(enc_mov_from_fpu(sz, h(rd), h(rn))),
            MInst::IntToFpu { signed, isz, fsz, rd, rn } => self.put(enc_int_to_fpu(signed, isz, fsz, h(rd), h(rn))),
            MInst::FpuToInt { signed, isz, fsz, rd, rn } => self.put(enc_fpu_to_int(signed, isz, fsz, h(rd), h(rn))),
            MInst::FCopysign { sz, rd, rn, rm } => {
                let d = h(rd);
                self.put(enc_movi_zero(d));
                self.put(enc_fpu_rr(FpuOp1::Neg, sz, d, d));
                self.put(enc_bsl8b(d, h(rm), h(rn)));
            }
            MInst::VecCnt { rd, rn } => self.put(enc_cnt8b(h(rd), h(rn))),
            MInst::VecRRR { op, size, rd, rn, rm } => self.put(enc_vec_rrr(op, size, h(rd), h(rn), h(rm))),
            MInst::VecRR { op, size, rd, rn } => self.put(enc_vec_rr(op, size, h(rd), h(rn))),
            MInst::VecReduce { op, size, rd, rn } => self.put(enc_vec_reduce(op, size, h(rd), h(rn))),
            MInst::VecShiftImm { op, size, rd, rn, amt } => self.put(enc_vec_shift_imm(op, size, h(rd), h(rn), amt)),
            MInst::VecShiftAccum { signed, size, rd, acc, rn, amt } => {
                let (d, a, n) = (h(rd), h(acc), h(rn));
                if d == a {
                    self.put(enc_vec_shift_acc(signed, size, d, n, amt));
                } else if d == n {
                    // Preserve the distinct accumulator when the destination
                    // overlaps the shifted source: shift in place, then add.
                    let op = if signed { VecShiftOp::Sshr } else { VecShiftOp::Ushr };
                    self.put(enc_vec_shift_imm(op, size, d, n, amt));
                    self.put(enc_vec_rrr(VecOp3::Add, size, d, d, a));
                } else {
                    self.put(enc_vmov16b(d, a));
                    self.put(enc_vec_shift_acc(signed, size, d, n, amt));
                }
            }
            MInst::VecLogicImm { bic, cmode, imm, rd, rn } => {
                let (d, n) = (h(rd), h(rn));
                if d != n {
                    self.put(enc_vmov16b(d, n));
                }
                self.put(enc_vec_modimm(d, u8::from(bic), cmode, imm));
            }
            MInst::VecExt { rd, rn, rm, imm } => self.put(enc_vec_ext(h(rd), h(rn), h(rm), imm)),
            MInst::VecDupGpr { size, rd, rn } => self.put(enc_dup_gpr(size, h(rd), h(rn))),
            MInst::VecDupElem { size, rd, rn, lane, scalar } => self.put(enc_dup_elem(size, h(rd), h(rn), lane, scalar)),
            MInst::VecFmulElem { size, rd, rn, rm, lane, scalar } => self.put(enc_fmul_elem(size, h(rd), h(rn), h(rm), lane, scalar)),
            MInst::VecMulElem { rd, rn, rm, lane } => self.put(enc_mul_elem_s(h(rd), h(rn), h(rm), lane)),
            MInst::VecUmov { size, rd, rn, lane } => self.put(enc_umov(size, h(rd), h(rn), lane)),
            MInst::VecInsGpr { size, rd, rn, rm, lane } => {
                self.vmov(rd.to_preg(), rn.to_preg());
                self.put(enc_ins_gpr(size, h(rd), h(rm), lane));
            }
            MInst::VecInsElem { size, rd, rn, rm, dst, src } => {
                if rd == rn {
                    self.put(enc_ins_elem(size, h(rd), h(rm), dst, src));
                } else if rd != rm {
                    self.vmov(rd.to_preg(), rn.to_preg());
                    self.put(enc_ins_elem(size, h(rd), h(rm), dst, src));
                } else {
                    // rd holds the lane source: go through x16.
                    self.put(enc_umov(size, 16, h(rm), src));
                    self.vmov(rd.to_preg(), rn.to_preg());
                    self.put(enc_ins_gpr(size, h(rd), 16, dst));
                }
            }
            MInst::VecBsl { rd, mask, a, b, .. } => {
                let (d, m, a, b) = (h(rd), h(mask), h(a), h(b));
                if d == m {
                    self.put(enc_bsl_family(1, d, a, b));
                } else if d == b {
                    self.put(enc_bsl_family(2, d, a, m)); // bit: insert a where mask
                } else if d == a {
                    self.put(enc_bsl_family(3, d, b, m)); // bif: insert b where !mask
                } else {
                    self.put(enc_vmov16b(d, m));
                    self.put(enc_bsl_family(1, d, a, b));
                }
            }
            MInst::VecMla { sub, size, rd, acc, rn, rm } => {
                let (d, a, n, m) = (h(rd), h(acc), h(rn), h(rm));
                if d == a {
                    self.put(enc_mla(sub, size, d, n, m));
                } else if d == n || d == m {
                    // rd holds a multiplicand: multiply first, then add.
                    self.put(enc_vec_rrr(VecOp3::Mul, size, d, n, m));
                    if sub {
                        self.put(enc_vec_rrr(VecOp3::Sub, size, d, a, d));
                    } else {
                        self.put(enc_vec_rrr(VecOp3::Add, size, d, d, a));
                    }
                } else {
                    self.put(enc_vmov16b(d, a));
                    self.put(enc_mla(sub, size, d, n, m));
                }
            }
            MInst::VecMull { signed, size, hi, rd, rn, rm } => self.put(enc_vec_mull(signed, size, hi, h(rd), h(rn), h(rm))),
            MInst::VecAccum { op, size, hi, rd, acc, rn, rm } => {
                let (d, a, n, m) = (h(rd), h(acc), h(rn), h(rm));
                let signed = op.signed();
                if d != a && (d == n || d == m) {
                    // rd holds an operand: the sum on its own, then the accumulator.
                    let addlp = if signed { VecOp2::Saddlp } else { VecOp2::Uaddlp };
                    match op {
                        VecAccOp::Umlal | VecAccOp::Smlal | VecAccOp::Umlsl | VecAccOp::Smlsl =>
                            self.put(enc_vec_mull(signed, size, hi, d, n, m)),
                        VecAccOp::Uadalp | VecAccOp::Sadalp => self.put(enc_vec_rr(addlp, size, d, n)),
                        VecAccOp::Udot | VecAccOp::Sdot => {
                            self.put(enc_vec_rr(addlp, 0, d, n));
                            self.put(enc_vec_rr(addlp, 1, d, d));
                        }
                    }
                    let wide = if matches!(op, VecAccOp::Udot | VecAccOp::Sdot) { 2 } else { size + 1 };
                    if matches!(op, VecAccOp::Umlsl | VecAccOp::Smlsl) {
                        self.put(enc_vec_rrr(VecOp3::Sub, wide, d, a, d));
                    } else {
                        self.put(enc_vec_rrr(VecOp3::Add, wide, d, d, a));
                    }
                } else {
                    if d != a {
                        self.put(enc_vmov16b(d, a));
                    }
                    self.put(match op {
                        VecAccOp::Umlal | VecAccOp::Smlal => enc_vec_mlal(signed, size, hi, d, n, m),
                        VecAccOp::Umlsl | VecAccOp::Smlsl => enc_vec_mlsl(signed, size, hi, d, n, m),
                        VecAccOp::Uadalp | VecAccOp::Sadalp => enc_vec_adalp(signed, size, d, n),
                        VecAccOp::Udot | VecAccOp::Sdot => enc_vec_dot(signed, d, n, m),
                    });
                }
            }
            MInst::VecDotMmla { op, rd, acc, rn, rm } => {
                let (d, a, n, m) = (h(rd), h(acc), h(rn), h(rm));
                if d == a {
                    self.put(enc_vec_dot_mmla(op, d, n, m));
                } else if d != n && d != m {
                    self.put(enc_vmov16b(d, a));
                    self.put(enc_vec_dot_mmla(op, d, n, m));
                } else {
                    // rd aliases rn or rm while rd != acc: save acc in scratch
                    // GPRs x16/x17, accumulate in acc, copy to rd, restore acc.
                    self.put(enc_umov(3, 16, a, 0));
                    self.put(enc_umov(3, 17, a, 1));
                    self.put(enc_vec_dot_mmla(op, a, n, m));
                    self.put(enc_vmov16b(d, a));
                    self.put(enc_ins_gpr(3, a, 16, 0));
                    self.put(enc_ins_gpr(3, a, 17, 1));
                }
            }
            MInst::VecLdSt { word, rn, first } => self.put(word | (h(rn) << 5) | u32::from(first)),
            MInst::Neon { enc, rd, rn, rm, acc } => {
                let (d, n, m) = (h(rd), h(rn), rm.map_or(0, h));
                let op = enc | (n << 5) | (m << 16);
                let Some(a) = acc.map(h) else { self.put(op | d); return Ok(()); };
                if d == a {
                    self.put(op | d);
                } else if d != n && (rm.is_none() || d != m) {
                    self.put(enc_vmov16b(d, a));
                    self.put(op | d);
                } else {
                    // Same preservation strategy as VecDotMmla: rd is a
                    // source, so execute in the accumulator register, then
                    // copy the result and restore the original accumulator.
                    self.put(enc_umov(3, 16, a, 0));
                    self.put(enc_umov(3, 17, a, 1));
                    self.put(op | a);
                    self.put(enc_vmov16b(d, a));
                    self.put(enc_ins_gpr(3, a, 16, 0));
                    self.put(enc_ins_gpr(3, a, 17, 1));
                }
            }
            MInst::Raw { enc: crate::SVC, .. } => self.put(crate::SVC),
            // It works on x30 alone, which may hold another value, or be
            // either register: x16 and x17 are never allocated.
            MInst::Raw { enc: crate::XPACLRI, regs, n: 2, .. } => {
                let mut mov = |d, s| self.put(enc_alu_rrr(AluOp::Orr, Size::X, d, 31, s));
                mov(17, h(regs[1]));
                mov(16, 30);
                mov(30, 17);
                self.put(crate::XPACLRI);
                let mut mov = |d, s| self.put(enc_alu_rrr(AluOp::Orr, Size::X, d, 31, s));
                mov(17, 30);
                mov(30, 16);
                mov(h(regs[0]), 17);
            }
            MInst::Raw { enc, regs, shifts, n, tied, .. } => {
                if tied != 0 {
                    let (d, s) = (h(regs[0]), h(regs[n as usize]));
                    if d != s {
                        self.put(if tied == 2 { enc_vmov16b(d, s) } else { enc_alu_rrr(AluOp::Orr, Size::X, d, 31, s) });
                    }
                }
                let mut word = enc;
                for i in 0..n as usize {
                    word |= h(regs[i]) << shifts[i];
                }
                if is_branch_reg(word) {
                    *self.raw_branch_reg = true;
                }
                self.put(word);
            }
            MInst::VecCrypto { op, rd, acc, rn, rm } => {
                let (d, a) = (h(rd), h(acc));
                if op.destructive() && d != a {
                    self.put(enc_vmov16b(d, a));
                }
                self.put(enc_crypto(op, d, h(rn), h(rm), a));
            }
            MInst::VecEorMul { rd, rn, rm } => self.put(enc_vec_rrr(VecOp3::Eor, 0, h(rd), h(rn), h(rm))),
            MInst::VecTbl2 { rd, a, b, ia, ib } => {
                self.put(enc_vec_rrr(VecOp3::Tbl, 0, h(rd), h(a), h(ia)));
                self.put(enc_tbx(h(rd), h(b), h(ib)));
            }
            MInst::VecLoadConst { rd, bits } => self.vec_const(h(rd), bits[0] as u128 | (bits[1] as u128) << 64),
            MInst::VecLd1r { size, rd, rn } => self.put(enc_ld1r(size, h(rd), h(rn))),
            MInst::VecLane0 { rd, rn } => {
                if rd != rn {
                    self.put(enc_vmov16b(h(rd), h(rn)));
                }
            }
            MInst::VecAddv { rd, rn } => self.put(enc_addv8b(h(rd), h(rn))),
            MInst::AtomicRmw { op, size, ord, rs, rt, rn, lse: true } => self.put(enc_lse(op, size, ord, h(rs), h(rt), h(rn))),
            MInst::AtomicRmw { op, size, ord, rs, rt, rn, lse: false } => {
                // rt (early def: not rs, not rn) = old; x17 = new; w16 = status.
                let (s, t, n) = (h(rs), h(rt), h(rn));
                let sz = if size == 3 { Size::X } else { Size::W };
                let top = self.pos();
                self.put(enc_ldxr(size, ord.acquire, t, n));
                let new = match op {
                    AtomicOp::Swp => s,
                    AtomicOp::Add | AtomicOp::Clr | AtomicOp::Eor | AtomicOp::Set => {
                        let alu = match op {
                            AtomicOp::Add => AluOp::Add,
                            AtomicOp::Clr => AluOp::Bic,
                            AtomicOp::Eor => AluOp::Eor,
                            _ => AluOp::Orr,
                        };
                        self.put(enc_alu_rrr(alu, Size::X, 17, t, s));
                        17
                    }
                    AtomicOp::Smax | AtomicOp::Smin | AtomicOp::Umax | AtomicOp::Umin => {
                        // The load zero-extended the old value; the upper
                        // bits of rs are unspecified below 32 bits.
                        let signed = matches!(op, AtomicOp::Smax | AtomicOp::Smin);
                        if size >= 2 {
                            self.put(enc_alu_rrr(AluOp::Subs, sz, 31, t, s));
                        } else if signed {
                            let ext = if size == 0 { ExtOp::Sxtb } else { ExtOp::Sxth };
                            self.put(enc_bfm(true, Size::W, 17, t, 0, if size == 0 { 7 } else { 15 }));
                            self.put(enc_alu_rrr_ext(AluOp::Subs, Size::W, 31, 17, s, ext, 0));
                        } else {
                            let ext = if size == 0 { ExtOp::Uxtb } else { ExtOp::Uxth };
                            self.put(enc_alu_rrr_ext(AluOp::Subs, Size::W, 31, t, s, ext, 0));
                        }
                        let keep_old = match op {
                            AtomicOp::Smax => Cond::Gt,
                            AtomicOp::Smin => Cond::Lt,
                            AtomicOp::Umax => Cond::Hi,
                            _ => Cond::Lo,
                        };
                        self.put(enc_csel(CselOp::Csel, sz, keep_old, 17, t, s));
                        17
                    }
                };
                self.put(enc_stxr(size, ord.release, 16, new, n));
                let off = top as i64 - self.pos() as i64;
                self.put(enc_cbz(true, Size::W, 16, off));
            }
            MInst::AtomicCas { size, ord, rd, rexp, rnew, rn, lse: false } => {
                // rd (early def) = old; stored only when it equals rexp.
                let (d, e, n) = (h(rd), h(rexp), h(rn));
                let top = self.pos();
                self.put(enc_ldxr(size, ord.acquire, d, n));
                match size {
                    0 => self.put(enc_alu_rrr_ext(AluOp::Subs, Size::W, 31, d, e, ExtOp::Uxtb, 0)),
                    1 => self.put(enc_alu_rrr_ext(AluOp::Subs, Size::W, 31, d, e, ExtOp::Uxth, 0)),
                    2 => self.put(enc_alu_rrr(AluOp::Subs, Size::W, 31, d, e)),
                    _ => self.put(enc_alu_rrr(AluOp::Subs, Size::X, 31, d, e)),
                }
                self.put(enc_bcond(Cond::Ne, 12));
                self.put(enc_stxr(size, ord.release, 16, h(rnew), n));
                let off = top as i64 - self.pos() as i64;
                self.put(enc_cbz(true, Size::W, 16, off));
            }
            MInst::AtomicNand { size, ord, rd, rn, rv, lse: false } => {
                let top = self.pos();
                self.put(enc_ldxr(size, ord.acquire, h(rd), h(rn)));
                self.put(enc_alu_rrr(AluOp::And, Size::X, 17, h(rd), h(rv)));
                self.put(enc_alu_rrr(AluOp::Orn, Size::X, 17, 31, 17));
                self.put(enc_stxr(size, ord.release, 16, 17, h(rn)));
                let off = top as i64 - self.pos() as i64;
                self.put(enc_cbz(true, Size::W, 16, off));
            }
            MInst::AtomicCas { size, ord, rd, rexp, rnew, rn, .. } => {
                // CAS ties its expected input to its result. The allocated
                // result may overlap a dying address or desired input, so
                // keep the scratch path for those layouts only.
                let result = if h(rd) != 31 && h(rd) != h(rnew) && h(rd) != h(rn) { h(rd) } else { 16 };
                if result != h(rexp) {
                    self.put(enc_alu_rrr(AluOp::Orr, Size::X, result, 31, h(rexp)));
                }
                self.put(enc_cas(size, ord, result, h(rnew), h(rn)));
                if h(rd) != result {
                    self.put(enc_alu_rrr(AluOp::Orr, Size::X, h(rd), 31, result));
                }
            }
            MInst::AtomicNand { size, ord, rd, rn, rv, .. } => {
                let lop = match size {
                    0 => LoadOp::U8,
                    1 => LoadOp::U16,
                    2 => LoadOp::U32,
                    _ => LoadOp::X64,
                };
                let sz = if size == 3 { Size::X } else { Size::W };
                self.put(enc_ldst_uimm(ldst_base_load(lop), 16, h(rn), 0));
                let top = self.pos();
                self.put(enc_alu_rrr(AluOp::And, Size::X, 17, 16, h(rv)));
                self.put(enc_alu_rrr(AluOp::Orn, Size::X, 17, 31, 17));
                self.put(enc_alu_rrr(AluOp::Orr, Size::X, h(rd), 31, 16));
                self.put(enc_cas(size, ord, 16, 17, h(rn)));
                self.put(enc_alu_rrr(AluOp::Subs, sz, 31, 16, h(rd)));
                let off = top as i64 - self.pos() as i64;
                self.put(enc_bcond(Cond::Ne, off));
            }
            MInst::LoadAcquire { size, rt, rn } => self.put(enc_ldar(size, h(rt), h(rn))),
            MInst::StoreRelease { size, rt, rn } => self.put(enc_stlr(size, h(rt), h(rn))),
            MInst::Fence { ld } => self.put(if ld { DMB_ISHLD } else { DMB_ISH }),
            MInst::CompilerBarrier => {}
            MInst::SymbolAddr { rd, target, offset, got } => {
                self.symbol_addr(h(rd), target, offset, got);
            }
            MInst::TlsAddr { target, model: TlsModel::WinTeb, .. } => {
                // x16 = the thread's TLS array (TEB + 0x58), indexed by the
                // module's `_tls_index`; the variable sits at its section
                // offset in that block.
                let index = RelocTarget::LibCall(forge_codegen::LibCall::WinTlsIndex);
                self.put(enc_ldst_uimm(ldst_base_load(LoadOp::X64), 16, 18, 0x58 / 8));
                self.reloc(RelocKind::Arm64Page21, index, 0);
                self.put(enc_adrp(17));
                self.reloc(RelocKind::Arm64PageOff12, index, 0);
                self.put(enc_ldst_uimm(ldst_base_load(LoadOp::U32), 17, 17, 0));
                self.put(enc_ldst_reg(ldst_base_load(LoadOp::X64), 16, 16, 17, 3, true));
                self.reloc(RelocKind::Arm64SecRelHigh12A, target, 0);
                self.put(enc_alu_imm12(AluOp::Add, Size::X, 0, 16, 0, true));
                self.reloc(RelocKind::Arm64SecRelLow12A, target, 0);
                self.put(enc_alu_imm12(AluOp::Add, Size::X, 0, 0, 0, false));
            }
            MInst::TlsAddr { target, model: TlsModel::Desc, .. } => {
                // ELF TLS descriptor call. The linker relaxes these four
                // instructions to initial-exec or local-exec when it links
                // an executable, so their shape (x0, then `blr`) is fixed.
                // The resolver returns the variable's offset from the
                // thread pointer in x0.
                self.reloc(RelocKind::Arm64TlsDescPage21, target, 0);
                self.put(enc_adrp(0));
                self.reloc(RelocKind::Arm64TlsDescLd64Lo12, target, 0);
                self.put(enc_ldst_uimm(ldst_base_load(LoadOp::X64), 1, 0, 0));
                self.reloc(RelocKind::Arm64TlsDescAddLo12, target, 0);
                self.put(enc_alu_imm12(AluOp::Add, Size::X, 0, 0, 0, false));
                self.reloc(RelocKind::Arm64TlsDescCall, target, 0);
                self.put(enc_blr(1));
                self.put(MRS_TPIDR_EL0 | 1);
                self.put(enc_alu_rrr(AluOp::Add, Size::X, 0, 1, 0));
            }
            MInst::TlsAddr { target, .. } => {
                self.reloc(RelocKind::Arm64TlvPage21, target, 0);
                self.put(enc_adrp(0));
                self.reloc(RelocKind::Arm64TlvPageOff12, target, 0);
                self.put(enc_ldst_uimm(ldst_base_load(LoadOp::X64), 0, 0, 0));
                self.put(enc_ldst_uimm(ldst_base_load(LoadOp::X64), 16, 0, 0));
                self.put(enc_blr(16));
            }
            MInst::StackAddr { rd, slot, off } => {
                let o = self.slot_off[slot as usize] as i64 + off;
                self.sp_addr(h(rd), o);
            }
            MInst::Call { target, info } => {
                if self.last_call != NONE && self.last_call + 4 == self.pos() && self.takes_returned_object(target) {
                    // The callee finds this at its return address, and then
                    // returns the object without the autorelease pool. Only
                    // right before this call: the object would leak if
                    // nothing took it.
                    self.put(MOV_FP_FP);
                }
                self.last_call = self.pos();
                self.line_row(info);
                self.reloc(RelocKind::Arm64Call26, target, 0);
                self.put(enc_bl(0));
            }
            MInst::CallInd { rn, info } => {
                self.last_call = self.pos();
                self.line_row(info);
                self.put(enc_blr(h(rn)))
            }
            MInst::Invoke { normal, pad, action, noreturn } => {
                self.call_sites.push((self.last_call, pad, action));
                let t = forward[normal as usize];
                if noreturn && self.last_call != NONE && self.last_call + 4 == self.pos() {
                    // The normal edge is never taken.
                    self.dead_end = self.pos();
                    self.dead_ends.push(self.pos());
                } else if t != next {
                    self.branch(enc_b(0), t, FixKind::B26);
                }
            }
            MInst::Ret { .. } => {
                if self.in_pre_prologue {
                    self.put(RET);
                } else {
                    let at = self.shared_epilogue();
                    if at != NONE {
                        self.branch(enc_b(0), at, FixKind::B26At);
                    } else {
                        if self.epilogue_at == NONE {
                            self.epilogue_at = self.pos();
                        }
                        if self.hot_epilogue_at == NONE && !self.cold {
                            self.hot_epilogue_at = self.pos();
                        }
                        self.epilogue();
                    }
                }
            }
            MInst::TailCall { target, info } => {
                self.leave(Some(info));
                self.reloc(RelocKind::Arm64Call26, target, 0);
                self.put(enc_b(0));
            }
            MInst::TailCallInd { rn, info } => {
                let mut r = h(rn);
                if self.frame.needs_frame && r >= 19 {
                    self.put(enc_alu_rrr(AluOp::Orr, Size::X, 16, 31, r));
                    r = 16;
                }
                self.leave(Some(info));
                self.put(enc_br(r));
            }
            MInst::Jump { target } => {
                let t = forward[target as usize];
                if t != next {
                    self.branch(enc_b(0), t, FixKind::B26);
                }
            }
            MInst::CondBr { kind, taken, not_taken } => {
                self.emit_cond_br(kind, taken, not_taken, next, forward);
            }
            MInst::CmpBr3 { eq, lt, gt } => {
                let (e, l, g) = (forward[eq as usize], forward[lt as usize], forward[gt as usize]);
                if e == l && l == g {
                    if e != next {
                        self.branch(enc_b(0), e, FixKind::B26);
                    }
                } else if l == g {
                    self.emit_cond_br(CondBrKind::Cond(Cond::Eq), eq, lt, next, forward);
                } else if e == l {
                    self.emit_cond_br(CondBrKind::Cond(Cond::Ls), eq, gt, next, forward);
                } else if e == g {
                    self.emit_cond_br(CondBrKind::Cond(Cond::Hs), eq, lt, next, forward);
                } else if l == next {
                    self.cond_branch(CondBrKind::Cond(Cond::Hi), g);
                    self.cond_branch(CondBrKind::Cond(Cond::Eq), e);
                } else if g == next {
                    self.cond_branch(CondBrKind::Cond(Cond::Lo), l);
                    self.cond_branch(CondBrKind::Cond(Cond::Eq), e);
                } else if e == next {
                    self.cond_branch(CondBrKind::Cond(Cond::Lo), l);
                    self.cond_branch(CondBrKind::Cond(Cond::Hi), g);
                } else {
                    self.cond_branch(CondBrKind::Cond(Cond::Lo), l);
                    self.cond_branch(CondBrKind::Cond(Cond::Eq), e);
                    self.branch(enc_b(0), g, FixKind::B26);
                }
            }
            MInst::JumpTable { idx, sz, start, len } => {
                // The table follows the `br`. Its entries are offsets from
                // the table to the targets: in instructions, as unsigned
                // bytes (targets within 1 KB after the table, the usual
                // case) or signed halfwords, else in bytes as words.
                let level = self.jt_wide.iter().find(|e| e.0 == start).map_or(0, |e| e.1);
                let extend = if sz == Size::W { 2 } else { 3 }; // UXTW or LSL
                self.put(enc_adr(16, 16));
                match level {
                    0 => {
                        self.put(enc_ldst_reg(ldst_base_load(LoadOp::U8), 17, 16, h(idx), extend, false));
                        self.put(enc_alu_rrr_shift(AluOp::Add, Size::X, 16, 16, 17, ShiftOp::Lsl, 2));
                    }
                    1 => {
                        self.put(enc_ldst_reg(ldst_base_load(LoadOp::S16X), 17, 16, h(idx), extend, true));
                        self.put(enc_alu_rrr_shift(AluOp::Add, Size::X, 16, 16, 17, ShiftOp::Lsl, 2));
                    }
                    _ => {
                        self.put(enc_ldst_reg(ldst_base_load(LoadOp::S32), 17, 16, h(idx), extend, true));
                        self.put(enc_alu_rrr(AluOp::Add, Size::X, 16, 16, 17));
                    }
                }
                self.put(enc_br(16));
                let base = self.pos();
                for k in start..start + len {
                    let t = forward[jt[k as usize] as usize];
                    let (kind, size) = match level {
                        0 => (FixKind::Jt8 { base, table: start }, 1),
                        1 => (FixKind::Jt16 { base, table: start }, 2),
                        _ => (FixKind::Jt32 { base }, 4),
                    };
                    self.fixups.push(Fixup { at: self.pos(), label: t, kind, src: NONE, src_block: self.cur_src_block });
                    self.code.extend_from_slice(&[0u8; 4][..size]);
                }
                while self.code.len() % 4 != 0 {
                    self.code.push(0);
                }
                // Nothing falls through a table.
                self.dead_end = self.pos();
            }
            MInst::Trap { code, after_noreturn } => {
                // Nothing after a call that does not return (as LLVM does
                // for Rust): one instruction per panic site.
                if after_noreturn && self.last_call != NONE && self.last_call + 4 == self.pos() {
                    self.dead_end = self.pos();
                    self.dead_ends.push(self.pos());
                } else {
                    self.put(enc_brk(if code >= forge_ir::TRAP_BRK_IMM { code } else { 1 }))
                }
            }
            MInst::MemInline { kind, dst, src, len } => self.mem_inline(kind, dst, src, len)?,
        }
        Ok(())
    }

    fn emit_cond_br(&mut self, kind: CondBrKind, taken: u32, not_taken: u32, next: u32, forward: &[u32]) {
        let (t, nt) = (forward[taken as usize], forward[not_taken as usize]);
        if t == nt {
            if t != next {
                self.branch(enc_b(0), t, FixKind::B26);
            }
        } else if nt == next {
            self.cond_branch(kind, t);
        } else if t == next {
            self.cond_branch(kind.invert(), nt);
        } else {
            // Prefer the nearest backward target (innermost loop).
            let at = |l: u32| self.bound.get(l as usize).copied().unwrap_or(NONE);
            let (pt, pn) = (at(t), at(nt));
            if pn != NONE && (pt == NONE || pn > pt) {
                // This loop latch can take one branch per iteration.
                self.cond_branch(kind.invert(), nt);
                self.branch(enc_b(0), t, FixKind::B26);
            } else {
                self.cond_branch(kind, t);
                self.branch(enc_b(0), nt, FixKind::B26);
            }
        }
    }

    fn cond_branch(&mut self, kind: CondBrKind, target: u32) {
        let far_test = matches!(kind, CondBrKind::TestBit(..)) && self.far_tests.binary_search(&self.at).is_ok();
        if self.long_branches || far_test {
            // Inverted short branch over an unconditional one.
            let inv = kind.invert();
            let w = self.cond_word(inv, 8);
            self.put(w);
            self.branch(enc_b(0), target, FixKind::B26);
            return;
        }
        let fk = match kind {
            CondBrKind::TestBit(..) => FixKind::B14,
            _ => FixKind::B19,
        };
        let w = self.cond_word(kind, 0);
        self.branch(w, target, fk);
    }

    fn cond_word(&self, kind: CondBrKind, off: i64) -> u32 {
        match kind {
            CondBrKind::Cond(c) => enc_bcond(c, off),
            CondBrKind::Zero(r, sz) => enc_cbz(false, sz, hw(r.to_preg()), off),
            CondBrKind::NotZero(r, sz) => enc_cbz(true, sz, hw(r.to_preg()), off),
            CondBrKind::TestBit(r, bit, set) => enc_tbz(set, hw(r.to_preg()), bit, off),
        }
    }

    /// Whether the Objective-C runtime function `target` takes the object that
    /// the call right before it returned: those whose caller says so with
    /// [`MOV_FP_FP`] between the two calls.
    /// (`objc_claimAutoreleasedReturnValue` does without.)
    #[cold]
    fn takes_returned_object(&self, target: RelocTarget) -> bool {
        let (RelocTarget::Func(id), Some(decls)) = (target, self.decls) else { return false };
        let name = decls.func(id).name.as_str();
        forge_codegen::objc::takes_returned_object(name) && name != "objc_claimAutoreleasedReturnValue"
    }

    fn reloc(&mut self, kind: RelocKind, target: RelocTarget, addend: i64) {
        self.relocs.push(Reloc { offset: self.pos(), kind, target, addend });
    }

    fn mem_inline(&mut self, kind: MemKind, dst: Place, src: Place, len: u32) -> R<()> {
        let base = |p: Place| match p {
            Place::Reg(r) => (hw(r.to_preg()), 0),
            Place::Slot { slot, off } => (31, self.slot_off[slot as usize] as i64 + i64::from(off)),
        };
        let dst_place = dst;
        let ((dst, dst_off), (src, src_off)) = (base(dst), base(src));
        let len = len as i64;
        // Chunks (offset, log2 size) covering [0, len), possibly overlapping.
        let mut chunks: smallvec::SmallVec<[(i64, u32); 12]> = smallvec::SmallVec::new();
        let mut off = 0;
        while len - off >= 16 {
            chunks.push((off, 4));
            off += 16;
        }
        let rem = len - off;
        if rem > 0 {
            if len >= 16 {
                // Overlapping tail; ldp/stp need 8-byte aligned offsets.
                if (len - 16) % 8 == 0 {
                    chunks.push((len - 16, 4));
                } else if rem <= 8 {
                    chunks.push((len - 8, 3));
                } else {
                    chunks.push((len - 16, 3));
                    chunks.push((len - 8, 3));
                }
            } else {
                let lg = 63 - (rem as u64).leading_zeros(); // floor(log2(rem))
                chunks.push((0, lg));
                if rem != 1 << lg {
                    chunks.push((len - (1 << lg), lg));
                }
            }
        }
        let lop = |lg: u32| match lg {
            0 => LoadOp::U8,
            1 => LoadOp::U16,
            2 => LoadOp::U32,
            _ => LoadOp::X64,
        };
        let sop = |lg: u32| match lg {
            0 => StoreOp::B8,
            1 => StoreOp::H16,
            2 => StoreOp::W32,
            _ => StoreOp::X64,
        };
        match kind {
            MemKind::Set => {
                for &(o, lg) in &chunks {
                    if lg == 4 {
                        let mem = match dst_place {
                            Place::Reg(rn) => AMode::RegOff { rn, off: o },
                            Place::Slot { slot, off } => AMode::Slot { slot, off: i64::from(off) + o },
                        };
                        self.mem_pair(PairOp::Store(StoreOp::X64), src, src, mem)?;
                    } else {
                        self.store(sop(lg), src, dst, dst_off + o)?;
                    }
                }
            }
            MemKind::Copy => {
                for &(o, lg) in &chunks {
                    let (s, d) = (src_off + o, dst_off + o);
                    if lg < 4 {
                        self.load(lop(lg), 16, src, s)?;
                        self.store(sop(lg), 16, dst, d)?;
                    } else if pair_fits(s, 8) && pair_fits(d, 8) {
                        self.put(enc_ldp_stp(true, false, 2, 16, 17, src, s as i32));
                        self.put(enc_ldp_stp(false, false, 2, 16, 17, dst, d as i32));
                    } else {
                        // A slot out of reach (its frame holds many spills):
                        // x17 may have to hold its address.
                        for o in [0, 8] {
                            self.load(LoadOp::X64, 16, src, s + o)?;
                            self.store(StoreOp::X64, 16, dst, d + o)?;
                        }
                    }
                }
            }
            MemKind::Move => {
                if len > 16 {
                    return err("inline memmove longer than 16 bytes");
                }
                if chunks.len() == 1 && chunks[0].1 == 4 {
                    self.put(enc_ldp_stp(true, false, 2, 16, 17, src, 0));
                    self.put(enc_ldp_stp(false, false, 2, 16, 17, dst, 0));
                } else {
                    let regs = [16u32, 17];
                    for (k, &(o, lg)) in chunks.iter().enumerate() {
                        self.load(lop(lg), regs[k], src, o)?;
                    }
                    for (k, &(o, lg)) in chunks.iter().enumerate() {
                        self.store(sop(lg), regs[k], dst, o)?;
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod post_alloc_tests {
    use super::*;
    use crate::lower::MBlock;
    use forge_codegen::PRegSet;

    fn block(insts: &[MInst]) -> LowerCtx {
        let mut lc = LowerCtx::default();
        lc.insts.extend_from_slice(insts);
        lc.mblocks.push(MBlock { end: insts.len() as u32, ..Default::default() });
        lc.call_infos.push(CallInfo { uses: PRegSet::EMPTY.with(x(0)), clobbers: caller_saved(false), ..Default::default() });
        lc
    }

    fn edit(gap: u32, from: Loc, to: Loc) -> Edit {
        Edit { gap, from, to, class: RegClass::Int }
    }

    fn ld_x(rd: u8, rn: u8, off: i64) -> MInst {
        MInst::Load { op: LoadOp::X64, rd: xr(rd), mem: AMode::RegOff { rn: xr(rn), off } }
    }
    fn ldp_x(rd1: u8, rd2: u8, rn: u8, off: i64) -> MInst {
        MInst::LoadPair { op: LoadOp::X64, rd1: xr(rd1), rd2: xr(rd2), mem: AMode::RegOff { rn: xr(rn), off } }
    }
    fn stp_x(rt1: u8, rt2: u8, rn: u8, off: i64) -> MInst {
        MInst::StorePair { op: StoreOp::X64, rt1: xr(rt1), rt2: xr(rt2), mem: AMode::RegOff { rn: xr(rn), off } }
    }
    fn add_x(r: u8, imm: u16) -> MInst {
        MInst::AluRRImm12 { op: AluOp::Add, sz: Size::X, rd: xr(r), rn: xr(r), imm, lsl12: false }
    }
    fn mov_x(rd: u8, rm: u8) -> MInst {
        MInst::Mov { rd: xr(rd), rm: xr(rm) }
    }
    fn post_load(op: LoadOp, rt: u8, rn: u8, bump: i32) -> u32 {
        enc_ldst_simm9(ldst_base_load(op), rt as u32, rn as u32, bump) | (1 << 10)
    }
    fn pre_load(op: LoadOp, rt: u8, rn: u8, bump: i32) -> u32 {
        enc_ldst_simm9(ldst_base_load(op), rt as u32, rn as u32, bump) | (3 << 10)
    }

    #[test]
    fn allocator_edits_and_flag_readers_bound_compare_fusion() {
        let alu = MInst::AluRRR { op: AluOp::Add, sz: Size::X, rd: xr(9), rn: xr(1), rm: xr(2) };
        let mov = |d, s| MInst::Mov { rd: xr(d), rm: xr(s) };
        let cmp = MInst::AluRRImm12 { op: AluOp::Subs, sz: Size::X, rd: zr(), rn: xr(9), imm: 0, lsl12: false };
        let sel = |cond| MInst::CSel { op: CselOp::Csel, sz: Size::X, cond, rd: xr(0), rn: xr(3), rm: xr(4) };
        let ret = MInst::Ret { info: 0 };
        let lc = block(&[alu, mov(1, 3), cmp, sel(Cond::Eq), sel(Cond::Ne), ret]);
        let fused = |c: &LowerCtx, edits: &[Edit]| alu_compare_at(c, edits, 0, c.insts.len() as u32).is_some();
        assert!(fused(&lc, &[edit(2, Loc::Reg(x(9)), Loc::Stack(0))]));
        assert!(!fused(&lc, &[edit(2, Loc::Stack(0), Loc::Reg(x(9)))]));
        // `adc` reads C: setting the flags at the `add` would change its carry.
        let adc = MInst::AluRRR { op: AluOp::Adc, sz: Size::X, rd: xr(5), rn: xr(6), rm: xr(7) };
        for gap in [mov(9, 3), sel(Cond::Eq), MInst::CallInd { rn: xr(3), info: 0 }, adc] {
            assert!(!fused(&block(&[alu, gap, cmp, sel(Cond::Eq), ret]), &[]));
        }
        for cond in [Cond::Hs, Cond::Vs, Cond::Gt] {
            assert!(!fused(&block(&[alu, cmp, sel(Cond::Eq), sel(cond), ret]), &[]));
        }
        // `cmp r, #0` sets C; `adds` sets it from the sum: an `adc` after
        // the compare keeps it.
        assert!(!fused(&block(&[alu, cmp, sel(Cond::Eq), adc, ret]), &[]));
        let sbc = MInst::AluRRR { op: AluOp::Sbc, sz: Size::X, rd: xr(5), rn: xr(6), rm: zr() };
        assert!(!fused(&block(&[alu, cmp, sbc, sel(Cond::Ne), ret]), &[]));
        let ccmp = |cond| MInst::CCmp { sz: Size::X, rn: xr(1), rm: xr(2), nzcv: 4, cond };
        assert!(fused(&block(&[alu, cmp, ccmp(Cond::Ne), sel(Cond::Vs), ret]), &[]));
        assert!(!fused(&block(&[alu, cmp, ccmp(Cond::Hi), ret]), &[]));
    }

    #[test]
    fn distant_compares_recompute_the_operation_only_with_its_inputs_intact() {
        let sub = |sz, d, n, m| MInst::AluRRR { op: AluOp::Sub, sz, rd: xr(d), rn: xr(n), rm: xr(m) };
        let cmp = MInst::AluRRR { op: AluOp::Subs, sz: Size::X, rd: zr(), rn: xr(1), rm: xr(2) };
        let sel = |cond| MInst::CSel { op: CselOp::Csel, sz: Size::X, cond, rd: xr(0), rn: xr(9), rm: xr(11) };
        let mov = |d, s| MInst::Mov { rd: xr(d), rm: xr(s) };
        let ret = MInst::Ret { info: 0 };
        let at = |c: &LowerCtx, edits: &[Edit]| alu_compare_at(c, edits, 0, c.insts.len() as u32);
        // `a.abs_diff(b)`: `sub; sub; cmp; csel` -> `subs; sub; csel`.
        let abs = [sub(Size::X, 9, 1, 2), sub(Size::X, 11, 2, 1), cmp, sel(Cond::Hs), ret];
        let subs = MInst::AluRRR { op: AluOp::Subs, sz: Size::X, rd: xr(9), rn: xr(1), rm: xr(2) };
        assert_eq!(at(&block(&abs), &[]), Some((2, subs, true)));
        // An allocator edit between that writes none of the registers.
        assert!(at(&block(&abs), &[edit(1, Loc::Reg(x(9)), Loc::Stack(0))]).is_some());
        let (words, _) = emit_blocks(&build_blocks(&[&abs]));
        assert_eq!(&words[..3], &[
            enc_alu_rrr(AluOp::Subs, Size::X, 9, 1, 2),
            enc_alu_rrr(AluOp::Sub, Size::X, 11, 2, 1),
            enc_csel(CselOp::Csel, Size::X, Cond::Hs, 0, 9, 11),
        ]);
        assert!(!words.contains(&enc_alu_rrr(AluOp::Subs, Size::X, 31, 1, 2)), "{words:08x?}");
        // An input written between: the compare reads another value.
        for gap in [mov(1, 3), mov(2, 3), sub(Size::X, 2, 3, 4)] {
            assert_eq!(at(&block(&[sub(Size::X, 9, 1, 2), gap, cmp, sel(Cond::Hs), ret]), &[]), None, "{gap:?}");
        }
        assert_eq!(at(&block(&abs), &[edit(2, Loc::Stack(0), Loc::Reg(x(2)))]), None);
        assert_eq!(at(&block(&abs), &[edit(1, Loc::Stack(0), Loc::Reg(x(1)))]), None);
        // The result overwrites an input (`sub x1, x1, x2; ...; cmp x1, x2`).
        assert_eq!(at(&block(&[sub(Size::X, 1, 1, 2), sub(Size::X, 11, 2, 1), cmp, sel(Cond::Hs), ret]), &[]), None);
        // A flag reader or writer between.
        let adds = MInst::AluRRImm12 { op: AluOp::Adds, sz: Size::X, rd: xr(5), rn: xr(6), imm: 1, lsl12: false };
        for gap in [sel(Cond::Eq), adds] {
            assert_eq!(at(&block(&[sub(Size::X, 9, 1, 2), gap, cmp, sel(Cond::Hs), ret]), &[]), None, "{gap:?}");
        }
        // Another width, or the operands the other way round.
        assert_eq!(at(&block(&[sub(Size::W, 9, 1, 2), mov(5, 6), cmp, sel(Cond::Hs), ret]), &[]), None);
        assert_eq!(at(&block(&[sub(Size::X, 9, 2, 1), mov(5, 6), cmp, sel(Cond::Hs), ret]), &[]), None);
    }

    #[test]
    fn repeated_extensions_and_their_compares_are_emitted_once() {
        let ext = |signed, d, n| MInst::Bfm { signed, sz: Size::W, rd: xr(d), rn: xr(n), immr: 0, imms: 7 };
        let cmp = MInst::AluRRRExt { op: AluOp::Subs, sz: Size::W, rd: zr(), rn: xr(12), rm: xr(9), ext: ExtOp::Uxtb, amt: 0 };
        let sel = |d| MInst::CSel { op: CselOp::Csel, sz: Size::W, cond: Cond::Hs, rd: xr(d), rn: xr(9), rm: xr(10) };
        let ret = MInst::Ret { info: 0 };
        let uxtb = ext(false, 12, 11);
        let twice = [uxtb, cmp, sel(23), uxtb, cmp, sel(24), ret];
        assert!(repeated_extension(&block(&twice), &[], 3, 0));
        let (words, _) = emit_blocks(&build_blocks(&[&twice]));
        assert_eq!(&words[..4], &[
            enc_bfm(false, Size::W, 12, 11, 0, 7),
            enc_alu_rrr_ext(AluOp::Subs, Size::W, 31, 12, 9, ExtOp::Uxtb, 0),
            enc_csel(CselOp::Csel, Size::W, Cond::Hs, 23, 9, 10),
            enc_csel(CselOp::Csel, Size::W, Cond::Hs, 24, 9, 10),
        ]);
        // Its source or destination written between (the select's result).
        for d in [11, 12] {
            let lc = block(&[uxtb, cmp, sel(d), uxtb, cmp, sel(24), ret]);
            assert!(!repeated_extension(&lc, &[], 3, 0), "{d}");
        }
        // Not the same extension, in place, or after a call or an edit.
        assert!(!repeated_extension(&block(&[ext(true, 12, 11), cmp, sel(23), uxtb, ret]), &[], 3, 0));
        let inplace = ext(false, 12, 12);
        assert!(!repeated_extension(&block(&[inplace, cmp, sel(23), inplace, ret]), &[], 3, 0));
        let call = MInst::CallInd { rn: xr(3), info: 0 };
        assert!(!repeated_extension(&block(&[uxtb, cmp, call, uxtb, ret]), &[], 3, 0));
        assert!(!repeated_extension(&block(&twice), &[edit(3, Loc::Stack(0), Loc::Reg(x(5)))], 3, 0));
        assert!(!repeated_extension(&block(&twice), &[edit(1, Loc::Reg(x(5)), Loc::Stack(0))], 3, 0));
        // An edit before the first one does not matter.
        assert!(repeated_extension(&block(&twice), &[edit(0, Loc::Stack(0), Loc::Reg(x(11)))], 3, 0));
    }

    #[test]
    fn coalesces_copies_across_machine_instructions_and_ordered_edits() {
        let reg = |n| Loc::Reg(x(n));
        let mov = |d, s| MInst::Mov { rd: xr(d), rm: xr(s) };
        let ret = MInst::Ret { info: 0 };
        let mut lc = block(&[mov(9, 3), mov(0, 10), ret]);
        let mut edits = vec![edit(1, reg(9), reg(10))];
        fold_result_copies(&mut lc, &mut edits);
        assert!(edits.is_empty());
        assert_eq!(lc.insts, [mov(0, 3), mov(0, 0), ret]);

        let mut lc = block(&[ret]);
        let mut edits = vec![edit(0, Loc::Stack(0), reg(9)), edit(0, reg(9), reg(10)), edit(0, reg(10), reg(0))];
        fold_result_copies(&mut lc, &mut edits);
        assert_eq!(edits, [edit(0, Loc::Stack(0), reg(0))]);

        // A later edit in the very same gap still reads the intermediate.
        let mut lc = block(&[ret]);
        let mut edits = vec![edit(0, Loc::Stack(0), reg(9)), edit(0, reg(9), reg(0)), edit(0, reg(9), Loc::Stack(1))];
        let original = edits.clone();
        fold_result_copies(&mut lc, &mut edits);
        assert_eq!(edits, original);
    }

    #[test]
    fn intervening_register_uses_protect_chained_copies() {
        let reg = |n| Loc::Reg(x(n));
        let mov = |d, s| MInst::Mov { rd: xr(d), rm: xr(s) };
        let load = |d| MInst::Load { op: LoadOp::X64, rd: xr(d), mem: AMode::RegOff { rn: xr(1), off: 0 } };
        let ret = MInst::Ret { info: 0 };
        let insts = [load(9), mov(0, 9), ret];
        let mut lc = block(&insts);
        let mut edits = vec![edit(1, reg(3), Loc::Stack(0))];
        fold_result_copies(&mut lc, &mut edits);
        assert_eq!(lc.insts, [load(0), mov(0, 0), ret]);
        assert_eq!(edits, [edit(1, reg(3), Loc::Stack(0))]);
        for gap in [edit(1, reg(0), Loc::Stack(0)), edit(1, reg(9), Loc::Stack(0)), edit(1, Loc::Stack(0), reg(0))] {
            let mut lc = block(&insts);
            let mut edits = vec![gap];
            fold_result_copies(&mut lc, &mut edits);
            assert_eq!(lc.insts, insts);
            assert_eq!(edits, [gap]);
        }
        // The first copy can move onto the load. A store of the old x0
        // still stands between that load and the second copy.
        let store = MInst::Store { op: StoreOp::X64, rt: xr(0), mem: AMode::RegOff { rn: xr(1), off: 0 } };
        let mut lc = block(&[load(9), store, mov(10, 9), mov(0, 10), ret]);
        fold_result_copies(&mut lc, &mut Vec::new());
        assert_eq!(lc.insts, [load(10), store, mov(10, 10), mov(0, 10), ret]);
    }

    #[test]
    fn copy_liveness_respects_call_arguments_clobbers_and_live_outs() {
        let call = MInst::CallInd { rn: xr(8), info: 0 };
        let lc = block(&[call, MInst::Jump { target: 1 }]);
        for (r, dead) in [(0, false), (8, false), (9, true), (19, false), (16, false)] {
            assert_eq!(overwritten_before_read(&lc, &[], 0, 2, x(r)), dead);
        }
        assert!(!overwritten_before_read(&lc, &[], 1, 2, x(9)));
    }

    #[test]
    fn writeback_obeys_pair_ranges_and_intervening_edits() {
        let mem = AMode::RegOff { rn: xr(0), off: 0 };
        let pair = MInst::LoadPair { op: LoadOp::X64, rd1: xr(1), rd2: xr(2), mem };
        for k in [-520, -511, 1, 512] {
            assert!(writeback_word(pair, xr(0), false, k).is_none());
        }
        let bump = MInst::AluRRImm12 { op: AluOp::Add, sz: Size::X, rd: xr(0), rn: xr(0), imm: 16, lsl12: false };
        let lc = block(&[pair, bump]);
        assert!(writeback_at(&lc, &[], 0, 0, 2, true).is_some());
        assert!(writeback_at(&lc, &[edit(1, Loc::Reg(x(0)), Loc::Reg(x(3)))], 0, 0, 2, true).is_none());
        for middle in [MInst::CompilerBarrier, MInst::Mov { rd: xr(3), rm: xr(0) }, MInst::CallInd { rn: xr(8), info: 0 }] {
            let lc = block(&[pair, middle, bump]);
            assert!(writeback_at(&lc, &[], 0, 0, 3, true).is_none());
        }
    }

    #[test]
    fn edge_blocks_go_before_targets_nothing_falls_into() {
        let jump = |target| MInst::Jump { target };
        let br = |taken, not_taken| MInst::CondBr { kind: CondBrKind::Zero(xr(0), Size::X), taken, not_taken };
        let mov = MInst::Mov { rd: xr(1), rm: xr(2) };
        let ret = MInst::Ret { info: 0 };
        // Main blocks 0..4 = X, F, T, P; 4 = the edge block E. F returns,
        // T only follows F in the order.
        let build = |blocks: &[(u32, &[MInst])]| {
            let mut lc = LowerCtx::default();
            for &(id, insts) in blocks {
                let start = lc.insts.len() as u32;
                lc.insts.extend_from_slice(insts);
                lc.mblocks.push(MBlock { id, start, end: lc.insts.len() as u32, ..Default::default() });
            }
            lc.order = (0..4).map(forge_ir::Block::new).collect();
            lc.num_mblock_ids = 5;
            lc
        };
        let place = |lc: &LowerCtx, live: &[usize]| {
            let mut live = live.to_vec();
            place_edge_blocks(lc, &[0, 1, 2, 3, 4], &[], &[], &mut live, false);
            live.iter().map(|&li| lc.mblocks[li].id).collect::<Vec<_>>()
        };
        let x = [br(4, 1)];
        let (edge, f, t, p) = ([mov, jump(2)], [mov, ret], [mov, mov, ret], [mov, jump(3)]);
        let blocks: [(u32, &[MInst]); 5] = [(0, &x), (4, &edge), (1, &f), (2, &t), (3, &p)];
        let all = [0, 1, 2, 3, 4];
        assert_eq!(place(&build(&blocks), &all), [0, 1, 4, 2, 3]);
        // The target is already next, or something falls into it.
        assert_eq!(place(&build(&blocks), &[0, 2, 1, 3, 4]), [0, 1, 4, 2, 3]);
        assert_eq!(place(&build(&[(0, &x), (4, &edge), (1, &[mov, jump(2)]), blocks[3], blocks[4]]), &all), [0, 4, 1, 2, 3]);
        // The branch before it would lose its fallthrough.
        assert_eq!(place(&build(&[(0, &[br(4, 3)]), blocks[1], blocks[2], blocks[3], blocks[4]]), &all), [0, 4, 1, 2, 3]);
        assert_eq!(place(&build(&[(0, &[jump(4)]), blocks[1], blocks[2], blocks[3], blocks[4]]), &all), [0, 4, 1, 2, 3]);
        // A shared return, a table's target, a landing pad.
        assert_eq!(place(&build(&[blocks[0], blocks[1], blocks[2], (2, &[ret]), blocks[4]]), &all), [0, 4, 1, 2, 3]);
        let mut lc = build(&blocks);
        lc.jt_targets.push(4);
        assert_eq!(place(&lc, &all), [0, 4, 1, 2, 3]);
        let pad = [mov, MInst::Invoke { normal: 3, pad: 4, noreturn: false, action: 0 }];
        assert_eq!(place(&build(&[blocks[0], blocks[1], blocks[2], blocks[3], (3, &pad)]), &all), [0, 4, 1, 2, 3]);
        // Cold code stays out of hot code.
        let mut lc = build(&blocks);
        lc.cold_ids = vec![false, false, false, false, true];
        assert_eq!(place(&lc, &all), [0, 4, 1, 2, 3]);
        lc.cold_ids = vec![false, true, true, false, true];
        assert_eq!(place(&lc, &all), [0, 1, 4, 2, 3]);
        // F and T are in one loop that X is not part of.
        let mut lc = build(&blocks);
        lc.loop_parent = vec![NONE];
        lc.loop_of = vec![NONE, 0, 0, NONE];
        assert_eq!(place(&lc, &all), [0, 4, 1, 2, 3]);
        lc.loop_of = vec![0, 0, 0, NONE];
        assert_eq!(place(&lc, &all), [0, 1, 4, 2, 3]);
        lc.loop_of = vec![NONE, NONE, 0, 0];
        assert_eq!(place(&lc, &all), [0, 1, 4, 2, 3]);
    }

    #[test]
    fn calls_on_the_equal_side_of_a_loop_branch_go_out_of_line() {
        let jump = |target| MInst::Jump { target };
        let mov = MInst::Mov { rd: xr(1), rm: xr(2) };
        let call = MInst::Call { target: RelocTarget::LibCall(forge_codegen::LibCall::Memcpy), info: 0 };
        let ret = MInst::Ret { info: 0 };
        // Main blocks: E (entry), X (the test), C (the call), J (the join
        // and latch), R (the return); X, C and J form a loop.
        let build = |kind: CondBrKind, taken: u32, not_taken: u32, c: &[MInst]| {
            let blocks: [&[MInst]; 5] = [
                &[jump(1)],
                &[mov, MInst::CondBr { kind, taken, not_taken }],
                c,
                &[mov, MInst::CondBr { kind: CondBrKind::Zero(xr(3), Size::X), taken: 4, not_taken: 1 }],
                &[ret],
            ];
            let mut lc = LowerCtx::default();
            for (id, insts) in blocks.iter().enumerate() {
                let start = lc.insts.len() as u32;
                lc.insts.extend_from_slice(insts);
                lc.mblocks.push(MBlock { id: id as u32, start, end: lc.insts.len() as u32, ..Default::default() });
            }
            lc.order = (0..5).map(forge_ir::Block::new).collect();
            lc.num_mblock_ids = 5;
            lc.loop_parent = vec![NONE];
            lc.loop_of = vec![NONE, 0, 0, 0, NONE];
            lc
        };
        let place = |lc: &LowerCtx| {
            let mut live: Vec<usize> = (0..5).collect();
            place_edge_blocks(lc, &[0, 1, 2, 3, 4], &[], &[], &mut live, true);
            live.iter().map(|&li| lc.mblocks[li].id).collect::<Vec<_>>()
        };
        let zero = CondBrKind::Zero(xr(0), Size::X);
        let eq = CondBrKind::Cond(Cond::Eq);
        let c = [mov, call, jump(3)];
        let sunk = [0, 1, 3, 4, 2];
        let kept = [0, 1, 2, 3, 4];
        // The call when x0 is zero, or when the flags say equal, either way
        // round.
        assert_eq!(place(&build(zero, 2, 3, &c)), sunk);
        assert_eq!(place(&build(zero.invert(), 3, 2, &c)), sunk);
        assert_eq!(place(&build(eq, 2, 3, &c)), sunk);
        // The call on the side that is not equal, or not a call.
        assert_eq!(place(&build(zero, 3, 2, &c)), kept);
        assert_eq!(place(&build(CondBrKind::Cond(Cond::Lo), 2, 3, &c)), kept);
        assert_eq!(place(&build(zero, 2, 3, &[mov, mov, jump(3)])), kept);
        // Not in a loop, or cold, or a landing pad.
        let mut lc = build(zero, 2, 3, &c);
        lc.loop_of = vec![NONE; 5];
        assert_eq!(place(&lc), kept);
        let mut lc = build(zero, 2, 3, &c);
        lc.cold_ids = vec![false, false, true, false, false];
        assert_eq!(place(&lc), kept);
        let mut lc = build(zero, 2, 3, &c);
        lc.insts.push(MInst::Invoke { normal: 4, pad: 2, noreturn: false, action: 0 });
        lc.mblocks[4].end += 1;
        assert_eq!(place(&lc), kept);
    }

    #[test]
    fn hot_targets_left_apart_by_forwarding_come_next() {
        let jump = |target| MInst::Jump { target };
        let br = |taken, not_taken| MInst::CondBr { kind: CondBrKind::Zero(xr(0), Size::X), taken, not_taken };
        let mov = MInst::Mov { rd: xr(1), rm: xr(2) };
        let ret = MInst::Ret { info: 0 };
        // Main blocks 0..5 = X, F, P, T, N, emitted in that order.
        let build = |blocks: &[&[MInst]]| {
            let mut lc = LowerCtx::default();
            for (id, insts) in blocks.iter().enumerate() {
                let start = lc.insts.len() as u32;
                lc.insts.extend_from_slice(insts);
                lc.mblocks.push(MBlock { id: id as u32, start, end: lc.insts.len() as u32, ..Default::default() });
            }
            lc.order = (0..blocks.len()).map(forge_ir::Block::new).collect();
            lc.num_mblock_ids = blocks.len() as u32;
            lc
        };
        let place = |lc: &LowerCtx, forward: &[u32], repair: bool| {
            let mut live: Vec<usize> = (0..lc.mblocks.len()).filter(|&li| li == 0 || forward[li] == li as u32).collect();
            place_edge_blocks(lc, forward, &[], &[], &mut live, repair);
            live.iter().map(|&li| lc.mblocks[li].id).collect::<Vec<_>>()
        };
        let id: [u32; 5] = [0, 1, 2, 3, 4];
        let unchanged = [0, 1, 2, 3, 4];
        let moved = [0, 3, 1, 2, 4];
        // X: `b.cond P; b T` (neither is F): T comes next, the `b` goes.
        let body = [mov, mov, ret];
        let (x, xj) = ([br(2, 3)], [mov, jump(3)]);
        let blocks: [&[MInst]; 5] = [&x, &body, &body, &body, &body];
        assert_eq!(place(&build(&blocks), &id, true), moved);
        // An unconditional `b T`.
        assert_eq!(place(&build(&[&xj, &body, &body, &body, &body]), &id, true), moved);
        // `FORGE_NO_FALLTHROUGH_REPAIR=1`.
        assert_eq!(place(&build(&blocks), &id, false), unchanged);
        assert_eq!(place(&build(&[&xj, &body, &body, &body, &body]), &id, false), unchanged);
        // X already falls through to F.
        assert_eq!(place(&build(&[&[br(3, 1)], &body, &body, &body, &body]), &id, true), unchanged);
        // Something falls into T: P jumps or branches to it.
        assert_eq!(place(&build(&[&xj, &body, &[mov, jump(3)], &body, &body]), &id, true), unchanged);
        assert_eq!(place(&build(&[&xj, &body, &[mov, mov, br(3, 0)], &body, &body]), &id, true), unchanged);
        // P jumps to a test copied into it that branches to T.
        let lc = build(&[&xj, &body, &[mov, jump(5)], &body, &body, &[br(3, 0)]]);
        assert_eq!(place(&lc, &[0, 1, 2, 3, 4, 5], true), [0, 1, 2, 3, 4, 5]);
        // T falls into N: moving it breaks that for no net gain...
        let tj = [mov, mov, jump(4)];
        assert_eq!(place(&build(&[&xj, &body, &body, &tj, &body]), &id, true), unchanged);
        // ...unless P then falls into N, or T into F.
        assert_eq!(place(&build(&[&xj, &body, &[mov, jump(4)], &tj, &body]), &id, true), moved);
        assert_eq!(place(&build(&[&xj, &body, &body, &[mov, mov, br(4, 1)], &body]), &id, true), moved);
        // A shared return, a test copied into the jump to it.
        assert_eq!(place(&build(&[&xj, &body, &body, &[ret], &body]), &id, true), unchanged);
        assert_eq!(place(&build(&[&xj, &body, &body, &[mov, br(4, 1)], &body]), &id, true), unchanged);
        // The entry.
        assert_eq!(place(&build(&[&body, &body, &body, &body, &[mov, jump(0)]]), &id, true), unchanged);
        // A landing pad, a table's target.
        let pad = [mov, MInst::Invoke { normal: 0, pad: 3, noreturn: false, action: 0 }];
        assert_eq!(place(&build(&[&xj, &body, &pad, &body, &body]), &id, true), unchanged);
        // An invoke's normal continuation moves right after it when free.
        let inv = [mov, MInst::Invoke { normal: 4, pad: 3, noreturn: false, action: 0 }];
        assert_eq!(place(&build(&[&xj, &body, &inv, &body, &body]), &id, true), [0, 1, 2, 4, 3]);
        let mut lc = build(&[&xj, &body, &body, &body, &body]);
        lc.jt_targets.push(3);
        assert_eq!(place(&lc, &id, true), unchanged);
        // Cold blocks stay at the end, hot ones out of them.
        lc = build(&[&xj, &body, &body, &body, &body]);
        lc.cold_ids = vec![false, false, false, true, true];
        assert_eq!(place(&lc, &id, true), unchanged);
        lc.cold_ids = vec![true, true, true, false, false];
        assert_eq!(place(&lc, &id, true), unchanged);
        // Loops stay contiguous: T only moves within its innermost loop.
        lc = build(&[&xj, &body, &body, &body, &body]);
        lc.loop_parent = vec![NONE, 0];
        lc.loop_of = vec![NONE, NONE, 0, 0, 0];
        assert_eq!(place(&lc, &id, true), unchanged);
        lc.loop_of = vec![0, 0, 1, 1, NONE];
        assert_eq!(place(&lc, &id, true), unchanged);
        lc.loop_of = vec![0, 0, 0, 0, NONE];
        assert_eq!(place(&lc, &id, true), moved);
        // Through forwarding: X jumps to block 4, forwarded to T.
        let lc = build(&[&[mov, jump(4)], &body, &body, &body, &[jump(3)]]);
        assert_eq!(place(&lc, &[0, 1, 2, 3, 3], true), [0, 3, 1, 2]);
        assert_eq!(place(&lc, &[0, 1, 2, 3, 3], false), [0, 1, 2, 3]);
    }

    #[test]
    fn only_shared_leaf_cleanup_moves_before_its_other_entry() {
        let mut f = Function::new("cleanup", forge_ir::Signature::new(&[], &[]));
        for _ in 0..4 { f.create_block(); }
        f.blocks[2].aside = true;
        f.blocks[3].aside = true;
        let ret = MInst::Ret { info: 0 };
        let branch = |taken, not_taken| MInst::CondBr { kind: CondBrKind::Cond(Cond::Ne), taken, not_taken };
        let mut lc = build_blocks(&[&[branch(1, 2)], &[ret], &[branch(3, 1)], &[branch(1, 3)]]);
        let order = |f: &Function, lc: &LowerCtx, forward: &[u32], edits: &[Edit]| {
            let mut live = [0, 1, 2, 3];
            place_leaf_cleanup(f, lc, forward, edits, &mut live);
            live
        };
        let ids = [0, 1, 2, 3];
        let keep = [0, 1, 2, 3];
        assert_eq!(order(&f, &lc, &ids, &[]), [0, 1, 3, 2]);
        assert_eq!(order(&f, &lc, &[0, 1, 2, 0], &[]), keep);
        assert_eq!(order(&f, &lc, &ids, &[edit(1, Loc::Stack(0), Loc::Reg(x(9)))]), keep);
        for count in [0, 1] {
            lc.pgo_entry_count = Some(count);
            assert_eq!(order(&f, &lc, &ids, &[]), keep);
        }
        lc.pgo_entry_count = None;
        f.blocks[2].aside = false;
        assert_eq!(order(&f, &lc, &ids, &[]), keep);
        f.blocks[2].aside = true;
        lc.insts[3] = branch(2, 1);
        assert_eq!(order(&f, &lc, &ids, &[]), keep);
    }

    /// Main blocks 0.. with these instructions, emitted in that order.
    fn build_blocks(blocks: &[&[MInst]]) -> LowerCtx {
        let mut lc = LowerCtx::default();
        for (id, insts) in blocks.iter().enumerate() {
            let start = lc.insts.len() as u32;
            lc.insts.extend_from_slice(insts);
            lc.mblocks.push(MBlock { id: id as u32, start, end: lc.insts.len() as u32, ..Default::default() });
        }
        lc.order = (0..blocks.len()).map(forge_ir::Block::new).collect();
        lc.num_mblock_ids = blocks.len() as u32;
        lc.emit_seq = (0..blocks.len() as u32).collect();
        // (What `ret` returns.)
        lc.call_infos.push(CallInfo { uses: PRegSet::EMPTY.with(x(0)), clobbers: caller_saved(false), ..Default::default() });
        lc
    }

    /// The order `place_edge_blocks` emits the blocks in (no forwarding).
    fn placed(lc: &LowerCtx, repair: bool) -> Vec<u32> {
        let forward: Vec<u32> = (0..lc.num_mblock_ids).collect();
        let mut live: Vec<usize> = (0..lc.mblocks.len()).collect();
        place_edge_blocks(lc, &forward, &[], &[], &mut live, repair);
        live.iter().map(|&li| lc.mblocks[li].id).collect()
    }

    /// Runs `f` on an emitter of `lc`'s instructions, with `frame`, the
    /// constant definitions `remat_def` and the slot offsets `slot_off`:
    /// what `f` returns and the code words.
    fn with_emitter<T>(
        lc: &LowerCtx,
        frame: &Frame,
        remat_def: &[u32],
        slot_off: &[u64],
        f: impl FnOnce(&mut Emitter) -> T,
    ) -> (T, Vec<u32>) {
        let (mut lines, mut win_epilogues, mut code, mut fixups, mut relocs) = Default::default();
        let (mut pool, mut pool_fix, mut call_sites, mut block_cold, mut dead_ends) = Default::default();
        let mut raw_branch_reg = false;
        let n = lc.num_mblock_ids as usize;
        let mut em = Emitter {
            insts: &lc.insts,
            infos: &lc.call_infos,
            call_locs: &lc.call_locs,
            inst_locs: &lc.inst_locs,
            cur_row: 0,
            lines: &mut lines,
            debug_stores: None,
            win_epilogues: &mut win_epilogues,
            remat_def,
            arg_only: &[],
            copies: [NO_COPY; 64],
            copies_active: 0,
            copy_sources: 0,
            constants: IntConstants::default(),
            removed_moves: 0,
            code: &mut code,
            fixups: &mut fixups,
            relocs: &mut relocs,
            frame,
            slot_off,
            selects: &[],
            long_branches: false,
            far_tests: &[],
            jt_wide: &[],
            num_insts: 0,
            pool: &mut pool,
            pool_fix: &mut pool_fix,
            no_pool: false,
            bound: vec![NONE; n],
            no_bumped: false,
            no_const_forward: false,
            last_cmp: None,
            swift_tail: lc.swift_tail,
            last_call: NONE,
            decls: None,
            epilogue_at: NONE,
            hot_epilogue_at: NONE,
            cold: false,
            hot_returns: 0,
            trap_at: NONE,
            dead_end: NONE,
            call_sites: &mut call_sites,
            block_cold: &mut block_cold,
            dead_ends: &mut dead_ends,
            raw_branch_reg: &mut raw_branch_reg,
            far_base: None,
            page_base: None,
            const_uses: smallvec::SmallVec::new(),
            at: 0,
            blk_end: lc.insts.len() as u32,
            cur_src_block: NONE,
            in_pre_prologue: false,
        };
        let r = f(&mut em);
        (r, code.chunks(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect())
    }

    /// A frame without x29 (so nothing is addressed from it).
    fn no_frame() -> Frame {
        Frame { ms: false, probe_page: STACK_PROBE_PAGE, varargs_home: 0, stack_in: 0, tail_home: 0, tail_args: smallvec::SmallVec::new(), context: None, needs_frame: false, pairs: smallvec::SmallVec::new(), cs_size: 0, locals: 0, realign: 0, spill_base: 0 }
    }

    /// `emit_body` of a function with no frame and no forwarding: the code
    /// words and the blocks in the order emitted.
    fn emit_blocks(lc: &LowerCtx) -> (Vec<u32>, Vec<u32>) {
        emit_blocks_opt(lc, &[], false)
    }

    fn emit_blocks_opt(lc: &LowerCtx, edits: &[Edit], no_bumped: bool) -> (Vec<u32>, Vec<u32>) {
        let n = lc.num_mblock_ids as usize;
        let ra = RaOutput { edits: edits.to_vec(), ..Default::default() };
        let (live, words) = with_emitter(lc, &no_frame(), &[], &[], |em| {
            em.blk_end = 0;
            em.no_bumped = no_bumped;
            let forward: Vec<u32> = (0..n as u32).collect();
            let mut label_off = vec![NONE; n];
            let mut loop_header_of = vec![NONE; n];
            let mut live = Vec::new();
            let mut in_const = Vec::new();
            let (mut npreds, mut index_of, mut pads, mut tg, mut prev_targets) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
            emit_body(
                em,
                lc,
                &ra,
                &forward,
                &mut label_off,
                &mut loop_header_of,
                &mut live,
                &mut npreds,
                &mut index_of,
                &mut pads,
                &mut tg,
                &mut prev_targets,
                &mut in_const,
                None,
            )
            .unwrap();
            live
        });
        (words, live.iter().map(|&li| lc.mblocks[li].id).collect())
    }

    #[test]
    fn reordered_slots_that_overflow_the_frame_keep_their_order() {
        // Slot 0: Q pairs (align 16); slot 1: X pairs; slot 2 fills the
        // rest of a 0xFFFFFFE0-byte Windows SEH frame (FP/LR take the last 16 bytes).
        // Moving slot 1 first pads slot 0 past u32.
        let qpair = MInst::LoadPair { op: LoadOp::Q128, rd1: vr(0), rd2: vr(1), mem: AMode::Slot { slot: 0, off: 0 } };
        let xpair = MInst::LoadPair { op: LoadOp::X64, rd1: xr(9), rd2: xr(10), mem: AMode::Slot { slot: 1, off: 0 } };
        let mut lc = build_blocks(&[&[qpair, xpair, MInst::Ret { info: 0 }]]);
        lc.ms_frame = true;
        let f = Function {
            slots: vec![
                forge_ir::StackSlotData { size: 32, align: 16 },
                forge_ir::StackSlotData { size: 24, align: 8 },
                forge_ir::StackSlotData { size: 0xFFFF_FFA8, align: 8 },
            ],
            ..Default::default()
        };
        let mut ec = EmitCtx::default();
        let decls = forge_ir::ModuleDecls::default();
        let fr = layout_frame(&lc, &mut ec, &f, &decls).unwrap();
        assert_eq!(fr.locals, 0xFFFF_FFE0);
        assert_eq!(ec.slot_off, [0, 32, 56]);
    }

    #[test]
    fn frames_past_u32_are_rejected() {
        // Windows ARM64 SEH caps frames at 4 GiB: two 3 GiB slots are rejected.
        let mut lc = LowerCtx::default();
        lc.ms_frame = true;
        let mut f = Function { slots: vec![forge_ir::StackSlotData { size: 3 << 30, align: 8 }; 2], ..Default::default() };
        let mut ec = EmitCtx::default();
        let decls = forge_ir::ModuleDecls::default();
        assert!(layout_frame(&lc, &mut ec, &f, &decls).is_err());
        // One 3 GiB slot still fits.
        f.slots.pop();
        assert_eq!(layout_frame(&lc, &mut ec, &f, &decls).unwrap().locals, 3 << 30);
        // Locals that fit u32 alone but not with the FP/LR pair on Windows SEH.
        f.slots = vec![forge_ir::StackSlotData { size: 0xFFFF_FFF0, align: 8 }];
        assert!(layout_frame(&lc, &mut ec, &f, &decls).is_err());
        // Unix/Darwin frames support 4 GiB stack slots (e.g. `[u8; u32::MAX]`).
        lc.ms_frame = false;
        f.slots = vec![forge_ir::StackSlotData { size: u32::MAX, align: 1 }];
        assert_eq!(layout_frame(&lc, &mut ec, &f, &decls).unwrap().locals, 1u64 << 32);
    }

    #[test]
    fn copies_beyond_16_mib_share_one_base() {
        let q = |off| MInst::LoadPair { op: LoadOp::Q128, rd1: vr(0), rd2: vr(1), mem: AMode::Slot { slot: 0, off } };
        let lc = build_blocks(&[&[q(0), q(32), q(64), MInst::Ret { info: 0 }]]);
        let base = (1i64 << 24) + 16;
        let (r, words) = with_emitter(&lc, &no_frame(), &[], &[base as u64], |em| {
            let mut r = Vec::new();
            for k in 0..3 {
                em.at = k;
                r.push(em.vec_far(base + 32 * k as i64, 16, true));
            }
            r
        });
        assert_eq!(r, [Some((16, 0)), Some((16, 32)), Some((16, 64))]);
        // movz, movk and one add: the address is built once.
        assert_eq!(words.len(), 3);
    }

    #[test]
    fn zero_constants_spill_from_the_zero_register() {
        // v0 = 0 (X), v1 = 0 (W), v2 = 5, v3 = 0.0, v4 = <0, 7> (vector).
        let lc = build_blocks(&[&[
            MInst::LoadConst { sz: Size::X, rd: xr(9), value: 0 },
            MInst::LoadConst { sz: Size::W, rd: xr(9), value: 0 },
            MInst::LoadConst { sz: Size::X, rd: xr(9), value: 5 },
            MInst::FpuLoadConst { sz: FSize::D, rd: v(8).into(), bits: 0 },
            MInst::VecLoadConst { rd: v(8).into(), bits: [0, 7] },
            MInst::Ret { info: 0 },
        ]]);
        let frame = Frame { spill_base: 16, ..no_frame() };
        let remat = |v: u32, s: u32| {
            with_emitter(&lc, &frame, &[0, 1, 2, 3, 4], &[], |em| em.remat(v, Loc::Stack(s)).unwrap()).1
        };
        // str xzr, [sp, #16 + 8s]
        let str_xzr = |off: u32| 0xf900_03ff | (off / 8) << 10;
        assert_eq!(remat(0, 0), [str_xzr(16)]);
        assert_eq!(remat(1, 2), [str_xzr(32)]);
        assert_eq!(remat(3, 1), [str_xzr(24)]);
        // A nonzero value still goes through x17: mov x17, #5; str x17.
        assert_eq!(remat(2, 0), [0xd280_00b1, 0xf900_0bf1]);
        // The zero half of a vector constant too: str xzr; mov x17, #7; str x17.
        assert_eq!(remat(4, 0), [str_xzr(16), 0xd280_00f1, 0xf900_0ff1]);
    }

    #[test]
    fn a_symbol_address_is_made_again_as_it_was_defined() {
        let target = RelocTarget::Func(forge_ir::FuncId(3));
        let frame = Frame { spill_base: 16, ..no_frame() };
        for got in [false, true] {
            for offset in [0, 24, -8, 0x1238, -(1 << 23), (1 << 23) - 1] {
                assert!(sym_offset_in_reach(offset));
                let def = |rd| MInst::SymbolAddr { rd, target, offset, got };
                let lc = build_blocks(&[&[def(xr(9)), MInst::Ret { info: 0 }]]);
                // The relocations and the words.
                let emit = |f: &dyn Fn(&mut Emitter)| {
                    with_emitter(&lc, &frame, &[0], &[], |em| {
                        f(em);
                        em.relocs.iter().map(|r| (r.offset, r.kind, r.target, r.addend)).collect::<Vec<_>>()
                    })
                };
                let defined = |r: u8| emit(&|em| em.emit_inst(&def(xr(r)), 1, &[0], &[]).unwrap());
                let remat = |to: Loc| emit(&|em| em.remat(0, to).unwrap());
                assert_eq!(remat(Loc::Reg(x(9))), defined(9), "{got} {offset}");
                assert_eq!(remat(Loc::Reg(x(21))), defined(21), "{got} {offset}");
                assert_eq!(remat(Loc::Scratch), defined(16), "{got} {offset}");
                // Into a slot through x17, with nothing else changed (x16 may
                // hold a value on its way): str x17, [sp, #16 + 8 * 2].
                let (relocs, mut words) = remat(Loc::Stack(2));
                assert_eq!(words.pop(), Some(0xf900_13f1), "{got} {offset}");
                assert_eq!((relocs, words), defined(17), "{got} {offset}");
            }
        }
        // Out of reach it takes a scratch register: not made again.
        assert!(!sym_offset_in_reach(1 << 23) && !sym_offset_in_reach(-(1 << 23) - 1));
    }

    #[test]
    fn far_vector_accesses_share_two_scratch_bases() {
        // A copy between two slots out of reach of sp: ldp from one, stp to
        // the other, alternating. x16 takes the first base and x17 the
        // second; the following chunks and the unaligned tail reuse them.
        let ld = |off| MInst::LoadPair { op: LoadOp::Q128, rd1: v(16).into(), rd2: v(17).into(), mem: AMode::Slot { slot: 0, off } };
        let st = |off| MInst::StorePair { op: StoreOp::Q128, rt1: v(16).into(), rt2: v(17).into(), mem: AMode::Slot { slot: 1, off } };
        let lt = MInst::Load { op: LoadOp::Q128, rd: v(16).into(), mem: AMode::Slot { slot: 0, off: 0x48 } };
        let tt = MInst::Store { op: StoreOp::Q128, rt: v(16).into(), mem: AMode::Slot { slot: 1, off: 0x48 } };
        let insts = [ld(0), st(0), ld(32), st(32), lt, tt, MInst::Ret { info: 0 }];
        let lc = build_blocks(&[&insts]);
        let frame = Frame { locals: 0x4000, ..no_frame() };
        let emit = |slot_off: &[u64]| {
            with_emitter(&lc, &frame, &[], slot_off, |em| {
                for (k, mi) in insts[..6].iter().enumerate() {
                    em.at = k as u32;
                    em.emit_inst(mi, k as u32 + 1, &[0], &[]).unwrap();
                }
            })
            .1
        };
        let add = |rd: u32, imm: u32| 0x9100_03e0 | imm << 10 | rd;
        let pair = |load: bool, rn: u32, imm: u32| if load { 0xad40_4400 } else { 0xad00_4400 } | rn << 5 | (imm / 16) << 15 | 16;
        let single = |load: bool, rn: u32, d: u32| if load { 0x3cc0_0000 } else { 0x3c80_0000 } | rn << 5 | d << 12 | 16;
        assert_eq!(
            emit(&[0x600, 0xa00]),
            [
                add(16, 0x600),
                pair(true, 16, 0),
                add(17, 0xa00),
                pair(false, 17, 0),
                pair(true, 16, 32),
                pair(false, 17, 32),
                single(true, 16, 0x48),
                single(false, 17, 0x48),
            ]
        );
        // Bases past 4 KB: a page (in reach of the pairs from it), or a page
        // and the rest. The unaligned tails out of both bases' reach keep
        // their register offset in x17 (`mov` + `ldr`).
        let w = emit(&[0x1200, 0x2410]);
        let adds = w.iter().filter(|&&w| w & 0xff00_0000 == 0x9100_0000).count();
        assert_eq!((w.len(), adds), (11, 3), "{w:08x?}");
        assert!(w[..7].iter().filter(|&&w| w & 0xff00_0000 != 0x9100_0000).all(|&w| matches!(w >> 5 & 31, 16 | 17)), "{w:08x?}");
        // Pairs within reach of sp take no base; the unaligned tails past
        // the 256 bytes of `ldur` share one.
        let w = emit(&[0x100, 0x200]);
        assert!(w[..4].iter().all(|&w| w >> 5 & 31 == 31), "{w:08x?}");
        assert_eq!(w[4..], [add(16, 0x148), single(true, 16, 0) | 1 << 24, single(false, 16, 0) | 1 << 24 | 0x10 << 10], "{w:08x?}");
    }

    #[test]
    fn a_test_copied_into_a_jump_is_a_predecessor_of_its_sides() {
        // X F P T N Q Z, emitted in that order. P jumps to the test Q, one
        // of whose sides (T) comes next: Q is copied into P, as a `cbz`
        // (x2 holds zero there) that branches to Z without setting the
        // flags. Q falls into Z, which starts with Q's compare: Z is also
        // entered from P, so it keeps its compare.
        let jump = |target| MInst::Jump { target };
        let mov = MInst::Mov { rd: xr(5), rm: xr(6) };
        let ret = MInst::Ret { info: 0 };
        let cmp = MInst::AluRRR { op: AluOp::Subs, sz: Size::X, rd: zr(), rn: xr(1), rm: xr(2) };
        let blocks: [&[MInst]; 7] = [
            &[MInst::CondBr { kind: CondBrKind::Zero(xr(0), Size::X), taken: 4, not_taken: 1 }],
            &[mov, MInst::CondBr { kind: CondBrKind::Zero(xr(7), Size::X), taken: 5, not_taken: 2 }],
            &[MInst::LoadConst { sz: Size::X, rd: xr(2), value: 0 }, jump(5)],
            &[mov, ret],
            &[mov, jump(5)],
            &[cmp, MInst::CondBr { kind: CondBrKind::Cond(Cond::Ne), taken: 3, not_taken: 6 }],
            &[cmp, MInst::CSel { op: CselOp::Csel, sz: Size::X, cond: Cond::Eq, rd: xr(0), rn: xr(3), rm: xr(4) }, ret],
        ];
        let lc = build_blocks(&blocks);
        let (code, order) = emit_blocks(&lc);
        assert_eq!(order, [0, 1, 2, 3, 4, 5, 6]);
        // `cbz x1` in P, `cmp x1, x2` in Q and in Z.
        assert_eq!(code.iter().filter(|&&w| w & 0xff00_001f == 0xb400_0001).count(), 1);
        assert_eq!(code.iter().filter(|&&w| w == 0xeb02_003f).count(), 2);
    }

    #[test]
    fn small_jump_table_bit_test_reaches_the_start_of_the_next_block() {
        let next = 32;
        let other = 40;
        let first = 0xd280_0020; // mov x0, #1
        let mut ec = EmitCtx {
            code: [
                enc_adr(16, 16),
                enc_ldst_reg(ldst_base_load(LoadOp::S32), 17, 16, 0, 3, true),
                enc_alu_rrr(AluOp::Add, Size::X, 16, 16, 17),
                enc_br(16),
                0, 0, 0, 0,
                first, RET,
                RET,
            ].into_iter().flat_map(u32::to_le_bytes).collect(),
            forward: vec![0, 1],
            label_off: vec![next, other],
            fixups: [0, 0, 0, 1].into_iter().enumerate().map(|(i, label)| Fixup {
                at: 16 + 4 * i as u32,
                label,
                kind: FixKind::Jt32 { base: 16 },
                src: NONE,
                src_block: NONE,
            }).collect(),
            ..EmitCtx::default()
        };

        let mut num_insts = 4;
        fold_small_jump_tables(&mut ec, true, &mut num_insts);
        assert_eq!(remove_fallthrough_jumps(&mut ec), 1);
        let test = ec.fixups.iter().find(|f| f.at == 0 && matches!(f.kind, FixKind::B14At)).unwrap();
        let target = test.target(&ec).unwrap();
        assert_eq!(target, 8);
        assert_eq!(target, ec.label_off[0]);
        assert_eq!(word_at(&ec.code, target), Some(first));
        assert_eq!(patch_branch(word_at(&ec.code, test.at).unwrap(), i64::from(target)), Some(enc_tbz(false, 0, 1, 8)));
    }

    #[test]
    fn nothing_goes_between_a_jump_table_and_its_targets() {
        // D (a table, to J), X (`b T`), J, N, T: T after X would push J
        // further from the table.
        let mov = MInst::Mov { rd: xr(1), rm: xr(2) };
        let ret = MInst::Ret { info: 0 };
        let body = [mov, mov, ret];
        let table = [MInst::JumpTable { idx: xr(0), sz: Size::X, start: 0, len: 1 }];
        let x = [mov, MInst::Jump { target: 4 }];
        let mut lc = build_blocks(&[&table, &x, &body, &body, &body]);
        lc.jt_targets.push(2);
        assert_eq!(placed(&lc, true), [0, 1, 2, 3, 4]);
        // With J after X instead, T goes after X (and J moves away from the
        // table, still within its reach).
        let mut lc = build_blocks(&[&table, &body, &x, &body, &body]);
        lc.jt_targets.push(1);
        assert_eq!(placed(&lc, true), [0, 1, 2, 4, 3]);
        // A block from outside the span...
        let mut lc = build_blocks(&[&body, &x, &body, &table, &body]);
        lc.jt_targets.push(4);
        assert_eq!(placed(&lc, true), [0, 1, 2, 3, 4]);
    }

    #[test]
    fn a_test_copied_into_a_jump_saves_no_instruction() {
        // X (`b T`), F, P (`b Q`), T (`b N`), N, Q (a test, to N or X).
        // T after X saves X's `b` but adds one to T, and P's `b Q` becomes
        // Q copied into it: no fewer instructions.
        let mov = MInst::Mov { rd: xr(1), rm: xr(2) };
        let ret = MInst::Ret { info: 0 };
        let body = [mov, mov, ret];
        let x = [mov, MInst::Jump { target: 3 }];
        let p = [mov, MInst::Jump { target: 5 }];
        let t = [mov, mov, MInst::Jump { target: 4 }];
        let cmp = MInst::AluRRR { op: AluOp::Subs, sz: Size::X, rd: zr(), rn: xr(1), rm: xr(2) };
        let q2 = [cmp, MInst::CondBr { kind: CondBrKind::Cond(Cond::Ne), taken: 4, not_taken: 0 }];
        let q1 = [MInst::CondBr { kind: CondBrKind::Zero(xr(0), Size::X), taken: 4, not_taken: 0 }];
        for q in [&q2[..], &q1[..]] {
            let lc = build_blocks(&[&x, &body, &p, &t, &body, q]);
            assert_eq!(placed(&lc, true), [0, 1, 2, 3, 4, 5]);
        }
        // When P jumps to N itself, that `b` goes too.
        let p = [mov, MInst::Jump { target: 4 }];
        let lc = build_blocks(&[&x, &body, &p, &t, &body, &q2]);
        assert_eq!(placed(&lc, true), [0, 3, 1, 2, 4, 5]);
    }

    #[test]
    fn fallthrough_repair_follows_the_environment() {
        // Run by `no_fallthrough_repair_in_the_environment_keeps_the_order`
        // in a process of its own, with and without the variable.
        let mov = MInst::Mov { rd: xr(1), rm: xr(2) };
        let ret = MInst::Ret { info: 0 };
        let body = [mov, mov, ret];
        let x = [mov, MInst::Jump { target: 3 }];
        let lc = build_blocks(&[&x, &body, &body, &body, &body]);
        let (_, order) = emit_blocks(&lc);
        let repair = std::env::var_os("FORGE_NO_FALLTHROUGH_REPAIR").is_none();
        assert_eq!(order, if repair { [0, 3, 1, 2, 4] } else { [0, 1, 2, 3, 4] });
    }

    #[test]
    fn no_fallthrough_repair_in_the_environment_keeps_the_order() {
        let name = "emit::post_alloc_tests::fallthrough_repair_follows_the_environment";
        for set in [true, false] {
            let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
            cmd.args(["--exact", name, "--test-threads=1"]);
            if set {
                cmd.env("FORGE_NO_FALLTHROUGH_REPAIR", "1");
            } else {
                cmd.env_remove("FORGE_NO_FALLTHROUGH_REPAIR");
            }
            let out = cmd.output().unwrap();
            let stdout = String::from_utf8_lossy(&out.stdout);
            assert!(out.status.success() && stdout.contains("1 passed"), "{stdout}{}", String::from_utf8_lossy(&out.stderr));
        }
    }

    #[test]
    fn signed_pair_preserves_sign_extension_across_addressing_modes() {
        let load = |off| MInst::LoadPair {
            op: LoadOp::S32, rd1: xr(8), rd2: xr(9), mem: AMode::RegOff { rn: xr(0), off },
        };
        let bump = add_x(0, 8);
        let ret = MInst::Ret { info: 0 };
        let emit = |insts: &[MInst]| emit_blocks(&build_blocks(&[insts])).0;
        // ldpsw x8, x9, [x0], #8
        assert_eq!(emit(&[load(0), bump, ret]), [0x68c1_2408, RET]);
        // ldpsw x8, x9, [x0, #8]!
        assert_eq!(emit(&[load(8), bump, ret]), [0x69c1_2408, RET]);
        assert_eq!(emit(&[bump, load(0), ret]), [0x69c1_2408, RET]);
        // Just beyond the pair's range, both scalar loads must still be LDRSW.
        assert_eq!(emit(&[load(256), ret]), [0xb981_0008, 0xb981_0409, RET]);
    }

    #[test]
    fn accesses_at_the_new_address_use_pre_index_writeback() {
        let at = |off| AMode::RegOff { rn: xr(0), off };
        let bump = MInst::AluRRImm12 { op: AluOp::Add, sz: Size::X, rd: xr(0), rn: xr(0), imm: 16, lsl12: false };
        let pre = enc_pair(true, false, 3, 3, 1, 2, 0, 16);
        let ldp = |off| MInst::LoadPair { op: LoadOp::X64, rd1: xr(1), rd2: xr(2), mem: at(off) };
        assert_eq!(writeback_at(&block(&[ldp(16), bump]), &[], 0, 0, 2, true), Some((1, pre, false)));
        assert_eq!(writeback_at(&block(&[bump, ldp(0)]), &[], 0, 0, 2, true), Some((1, pre, true)));
        assert_eq!(writeback_at(&block(&[ldp(8), bump]), &[], 0, 0, 2, true), None);
        assert_eq!(writeback_at(&block(&[bump, ldp(16)]), &[], 0, 0, 2, true), None);
        let str = MInst::Store { op: StoreOp::X64, rt: xr(3), mem: at(16) };
        assert_eq!(
            writeback_at(&block(&[str, bump]), &[], 0, 0, 2, true),
            Some((1, enc_ldst_simm9(ldst_base_store(StoreOp::X64), 3, 0, 16) | 0xc00, false))
        );
        // Only the next instruction; the data is not the base.
        let nop = MInst::Mov { rd: xr(5), rm: xr(6) };
        assert_eq!(writeback_at(&block(&[ldp(16), nop, bump]), &[], 0, 0, 3, true), None);
        for bad in [
            MInst::LoadPair { op: LoadOp::X64, rd1: xr(1), rd2: xr(0), mem: at(16) },
            MInst::StorePair { op: StoreOp::X64, rt1: xr(0), rt2: xr(1), mem: at(16) },
            MInst::Store { op: StoreOp::X64, rt: xr(0), mem: at(16) },
        ] {
            assert_eq!(writeback_at(&block(&[bad, bump]), &[], 0, 0, 2, true), None);
        }
    }

    #[test]
    fn emitted_increments_fuse_into_pairs() {
        let pair = |load, fp, log2, r1, r2, k| enc_pair(load, fp, log2, if k == 0 { 2 } else { 3 }, r1, r2, 9, k);
        for (load, fp, log2, k) in [(true, false, 3, 16), (false, false, 2, -256), (true, true, 4, 1008), (false, true, 3, -512)] {
            assert_eq!(pre_index_word(pair(load, fp, log2, 1, 2, 0), 9, k), Some(pair(load, fp, log2, 1, 2, k)));
            assert_eq!(pre_index_word(pair(load, fp, log2, 1, 2, 0), 8, k), None);
            // Not a multiple of the register size, or out of range.
            assert_eq!(pre_index_word(pair(load, fp, log2, 1, 2, 0), 9, 2), None);
            assert_eq!(pre_index_word(pair(load, fp, log2, 1, 2, 0), 9, 64 << log2), None);
        }
        assert_eq!(pre_index_word(0x6940_0921, 9, 4), Some(0x69c0_8921)); // ldpsw x1, x2, [x9]
        assert_eq!(pre_index_word(0x6900_0921, 9, 16), None); // stgp
        for (r1, r2) in [(9, 1), (1, 9)] {
            assert_eq!(pre_index_word(pair(true, false, 3, r1, r2, 0), 9, 16), None);
            assert!(pre_index_word(pair(true, true, 3, r1, r2, 0), 9, 16).is_some());
        }
        assert_eq!(pre_index_word(enc_pair(true, false, 3, 2, 1, 2, 9, 16), 9, 16), None);
        assert_eq!(pre_index_word(enc_pair(true, false, 3, 1, 1, 2, 9, 0), 9, 16), None);
        // ldnp has no writeback; ldr, prfm.
        assert_eq!(pre_index_word(0xa840_0921, 9, 16), None);
        let ldr = enc_ldst_uimm(ldst_base_load(LoadOp::X64), 1, 9, 0);
        assert_eq!(pre_index_word(ldr, 9, 16), Some(enc_ldst_simm9(ldst_base_load(LoadOp::X64), 1, 9, 16) | 0xc00));
        assert_eq!(pre_index_word(0xf980_0120, 9, 16), None);
    }

    #[test]
    fn multiple_post_index_streams_fuse_exact_words() {
        // Two independent post-index loads.
        let insts = [ld_x(1, 0, 0), ld_x(2, 1, 0), add_x(0, 8), add_x(1, 8), MInst::Ret { info: 0 }];
        let (words, _) = emit_blocks(&build_blocks(&[&insts]));
        assert_eq!(words, [post_load(LoadOp::X64, 1, 0, 8), post_load(LoadOp::X64, 2, 1, 8), RET]);

        // Three streams including a load pair and a store pair.
        let insts = [
            ldp_x(1, 2, 3, 0),
            ld_x(7, 8, 0),
            stp_x(4, 5, 6, 0),
            add_x(3, 16),
            add_x(8, 8),
            add_x(6, 16),
            MInst::Ret { info: 0 },
        ];
        let (words, _) = emit_blocks(&build_blocks(&[&insts]));
        assert_eq!(
            words,
            [
                enc_pair(true, false, 3, 1, 1, 2, 3, 16),
                post_load(LoadOp::X64, 7, 8, 8),
                enc_pair(false, false, 3, 1, 4, 5, 6, 16),
                RET,
            ]
        );
    }

    #[test]
    fn multiple_pre_index_pairs_and_mixed_pre_post_fuse_exact_words() {
        let insts = [
            add_x(3, 16),
            ldp_x(1, 2, 3, 0),
            add_x(6, 16),
            ldp_x(4, 5, 6, 0),
            MInst::Ret { info: 0 },
        ];
        let (words, _) = emit_blocks(&build_blocks(&[&insts]));
        assert_eq!(
            words,
            [
                enc_pair(true, false, 3, 3, 1, 2, 3, 16),
                enc_pair(true, false, 3, 3, 4, 5, 6, 16),
                RET,
            ]
        );

        // A post-index pair and a deferred pre-index pair coexist in one block.
        let insts = [
            ldp_x(1, 2, 3, 0),
            add_x(6, 16),
            ldp_x(4, 5, 6, 0),
            add_x(3, 16),
            MInst::Ret { info: 0 },
        ];
        let (words, _) = emit_blocks(&build_blocks(&[&insts]));
        assert_eq!(
            words,
            [
                enc_pair(true, false, 3, 1, 1, 2, 3, 16),
                enc_pair(true, false, 3, 3, 4, 5, 6, 16),
                RET,
            ]
        );
    }

    #[test]
    fn writeback_claims_are_unique_and_range_guards_hold() {
        // Two offset-0 loads with one increment: only the access adjacent to
        // the increment consumes it.
        let insts = [ld_x(1, 0, 0), ld_x(2, 0, 0), add_x(0, 8), MInst::Ret { info: 0 }];
        let (words, _) = emit_blocks(&build_blocks(&[&insts]));
        assert_eq!(
            words,
            [
                enc_ldst_uimm(ldst_base_load(LoadOp::X64), 1, 0, 0),
                post_load(LoadOp::X64, 2, 0, 8),
                RET,
            ]
        );

        // An access is consumed once: a later increment is not folded into a
        // different access position after the first pre-index fusion.
        let insts = [add_x(0, 8), ld_x(1, 0, 0), add_x(0, 8), MInst::Ret { info: 0 }];
        let (words, _) = emit_blocks(&build_blocks(&[&insts]));
        assert_eq!(words, [pre_load(LoadOp::X64, 1, 0, 8), enc_alu_imm12(AluOp::Add, Size::X, 0, 0, 8, false), RET]);

        // Out-of-range or misaligned increments keep the separate increment.
        let insts = [ld_x(1, 0, 0), add_x(0, 300), MInst::Ret { info: 0 }];
        let (words, _) = emit_blocks(&build_blocks(&[&insts]));
        assert_eq!(
            words,
            [
                enc_ldst_uimm(ldst_base_load(LoadOp::X64), 1, 0, 0),
                enc_alu_imm12(AluOp::Add, Size::X, 0, 0, 300, false),
                RET,
            ]
        );
        for bump in [520u16, 12] {
            let insts = [ldp_x(1, 2, 0, 0), add_x(0, bump), MInst::Ret { info: 0 }];
            let (words, _) = emit_blocks(&build_blocks(&[&insts]));
            assert_eq!(
                words,
                [
                    enc_pair(true, false, 3, 2, 1, 2, 0, 0),
                    enc_alu_imm12(AluOp::Add, Size::X, 0, 0, bump, false),
                    RET,
                ]
            );
        }
    }

    #[test]
    fn intervening_use_edit_and_barrier_block_only_their_stream() {
        let insts = [
            ld_x(5, 0, 0),
            ld_x(6, 1, 0),
            mov_x(7, 0),
            add_x(0, 8),
            add_x(1, 8),
            MInst::Ret { info: 0 },
        ];
        let (words, _) = emit_blocks(&build_blocks(&[&insts]));
        assert_eq!(
            words,
            [
                enc_ldst_uimm(ldst_base_load(LoadOp::X64), 5, 0, 0),
                post_load(LoadOp::X64, 6, 1, 8),
                enc_alu_rrr(AluOp::Orr, Size::X, 7, 31, 0),
                enc_alu_imm12(AluOp::Add, Size::X, 0, 0, 8, false),
                RET,
            ]
        );

        let insts = [
            ld_x(5, 0, 0),
            ld_x(6, 1, 0),
            add_x(0, 8),
            add_x(1, 8),
            MInst::Ret { info: 0 },
        ];
        let lc = build_blocks(&[&insts]);
        let edits = [edit(1, Loc::Reg(x(9)), Loc::Reg(x(10)))];
        let (words, _) = emit_blocks_opt(&lc, &edits, false);
        assert_eq!(
            words,
            [
                enc_ldst_uimm(ldst_base_load(LoadOp::X64), 5, 0, 0),
                enc_alu_rrr(AluOp::Orr, Size::X, 10, 31, 9),
                post_load(LoadOp::X64, 6, 1, 8),
                enc_alu_imm12(AluOp::Add, Size::X, 0, 0, 8, false),
                RET,
            ]
        );

        let insts = [
            ld_x(5, 0, 0),
            MInst::CompilerBarrier,
            ld_x(6, 1, 0),
            add_x(0, 8),
            add_x(1, 8),
            MInst::Ret { info: 0 },
        ];
        let (words, _) = emit_blocks(&build_blocks(&[&insts]));
        assert_eq!(
            words,
            [
                enc_ldst_uimm(ldst_base_load(LoadOp::X64), 5, 0, 0),
                post_load(LoadOp::X64, 6, 1, 8),
                enc_alu_imm12(AluOp::Add, Size::X, 0, 0, 8, false),
                RET,
            ]
        );

        // A call between the first access and its increment blocks only the
        // first stream.
        let insts = [
            ld_x(5, 0, 0),
            MInst::CallInd { rn: xr(9), info: 0 },
            ld_x(6, 1, 0),
            add_x(0, 8),
            add_x(1, 8),
            MInst::Ret { info: 0 },
        ];
        let (words, _) = emit_blocks(&build_blocks(&[&insts]));
        assert!(!words.contains(&post_load(LoadOp::X64, 5, 0, 8)));
        assert!(words.contains(&post_load(LoadOp::X64, 6, 1, 8)));
        assert!(words.contains(&enc_ldst_uimm(ldst_base_load(LoadOp::X64), 5, 0, 0)));

        // A branch to another block starts a new scope for writebacks; the
        // other stream fuses within its own block.
        let block0 = [ld_x(5, 0, 0), MInst::Jump { target: 1 }];
        let block1 = [ld_x(6, 1, 0), add_x(0, 8), add_x(1, 8), MInst::Ret { info: 0 }];
        let (words, _) = emit_blocks(&build_blocks(&[&block0, &block1]));
        assert!(!words.contains(&post_load(LoadOp::X64, 5, 0, 8)));
        assert!(words.contains(&post_load(LoadOp::X64, 6, 1, 8)));
    }

    #[test]
    fn fused_writeback_tracks_flags_and_copies() {
        let cmp = MInst::AluRRR { op: AluOp::Subs, sz: Size::X, rd: zr(), rn: xr(1), rm: xr(2) };
        // Operands untouched by the fused access/increment: the repeated
        // compare is redundant and is not emitted.
        let insts = [cmp, ld_x(3, 0, 0), add_x(0, 8), cmp, MInst::Ret { info: 0 }];
        let (words, _) = emit_blocks(&build_blocks(&[&insts]));
        assert_eq!(words, [enc_alu_rrr(AluOp::Subs, Size::X, 31, 1, 2), post_load(LoadOp::X64, 3, 0, 8), RET]);

        // The access defines a compare operand: flags tracking must forget it.
        let cmp_rd = MInst::AluRRR { op: AluOp::Subs, sz: Size::X, rd: zr(), rn: xr(3), rm: xr(2) };
        let insts = [cmp_rd, ld_x(3, 0, 0), add_x(0, 8), cmp_rd, MInst::Ret { info: 0 }];
        let (words, _) = emit_blocks(&build_blocks(&[&insts]));
        assert_eq!(
            words,
            [
                enc_alu_rrr(AluOp::Subs, Size::X, 31, 3, 2),
                post_load(LoadOp::X64, 3, 0, 8),
                enc_alu_rrr(AluOp::Subs, Size::X, 31, 3, 2),
                RET,
            ]
        );

        // The increment defines a compare operand: also forget the flags.
        let cmp_base = MInst::AluRRR { op: AluOp::Subs, sz: Size::X, rd: zr(), rn: xr(0), rm: xr(2) };
        let insts = [cmp_base, ld_x(3, 0, 0), add_x(0, 8), cmp_base, MInst::Ret { info: 0 }];
        let (words, _) = emit_blocks(&build_blocks(&[&insts]));
        assert_eq!(
            words,
            [
                enc_alu_rrr(AluOp::Subs, Size::X, 31, 0, 2),
                post_load(LoadOp::X64, 3, 0, 8),
                enc_alu_rrr(AluOp::Subs, Size::X, 31, 0, 2),
                RET,
            ]
        );

        // A fused access redefining x3 invalidates the copy x7 = x3, so the
        // later move is emitted again.
        let insts = [mov_x(7, 3), ld_x(3, 0, 0), add_x(0, 8), mov_x(7, 3), MInst::Ret { info: 0 }];
        let (words, _) = emit_blocks(&build_blocks(&[&insts]));
        assert_eq!(
            words,
            [
                enc_alu_rrr(AluOp::Orr, Size::X, 7, 31, 3),
                post_load(LoadOp::X64, 3, 0, 8),
                enc_alu_rrr(AluOp::Orr, Size::X, 7, 31, 3),
                RET,
            ]
        );

        // The fused increment redefining x0 invalidates the copy x7 = x0.
        let insts = [mov_x(7, 0), ld_x(3, 0, 0), add_x(0, 8), mov_x(7, 0), MInst::Ret { info: 0 }];
        let (words, _) = emit_blocks(&build_blocks(&[&insts]));
        assert_eq!(
            words,
            [
                enc_alu_rrr(AluOp::Orr, Size::X, 7, 31, 0),
                post_load(LoadOp::X64, 3, 0, 8),
                enc_alu_rrr(AluOp::Orr, Size::X, 7, 31, 0),
                RET,
            ]
        );
    }

    #[test]
    fn no_bumped_access_keeps_pre_index_increments_separate() {
        let insts = [
            ldp_x(1, 2, 3, 0),
            add_x(6, 16),
            ldp_x(4, 5, 6, 0),
            add_x(3, 16),
            MInst::Ret { info: 0 },
        ];
        let lc = build_blocks(&[&insts]);
        let (words, _) = emit_blocks_opt(&lc, &[], true);
        assert_eq!(
            words,
            [
                enc_pair(true, false, 3, 1, 1, 2, 3, 16),
                enc_alu_imm12(AluOp::Add, Size::X, 6, 6, 16, false),
                enc_pair(true, false, 3, 2, 4, 5, 6, 0),
                RET,
            ]
        );
    }

    #[test]
    fn sink_zero_offset_load_does_not_rotate_across_edits() {
        let insts = [
            ld_x(4, 12, 0),
            ld_x(3, 12, 8),
            ld_x(2, 12, 16),
            ld_x(1, 12, 24),
            add_x(12, 32),
            MInst::Ret { info: 0 },
        ];
        // An edit at the gap before the offset-0 load must stop the rotation;
        // moving the load across the edit would reorder the move and the load.
        for gap in [0u32, 1] {
            let mut lc = build_blocks(&[&insts]);
            let edits = [edit(gap, Loc::Reg(x(9)), Loc::Reg(x(10)))];
            sink_zero_offset_load_for_writeback(&mut lc, &edits);
            assert_eq!(lc.insts, insts, "edit gap {gap} must prevent rotation");
        }
        let mut clean = build_blocks(&[&insts]);
        sink_zero_offset_load_for_writeback(&mut clean, &[]);
        assert_eq!(clean.insts[3], ld_x(4, 12, 0), "no edit: offset-0 load still rotates after its siblings");
    }
}

#[cfg(test)]
mod lsda_tests {
    fn coalesce_call_sites(sites: &mut Vec<CallSite>, code: &[u8]) {
        forge_codegen::coalesce_call_sites(sites, code.len() as u32, |start, end| {
            super::non_call_gap(&code[start as usize..end as usize], start, &[])
        });
    }
    use forge_codegen::CallSite;

    #[test]
    fn cached_address_is_invalidated_by_register_writes_and_calls() {
        use crate::encode::*;
        use crate::inst::*;
        let add = |rd| enc_alu_imm12(AluOp::Add, Size::X, rd, 1, 8, false);
        assert!(super::keeps_address_regs(add(3), 17, 1));
        for rd in [1, 17] { assert!(!super::keeps_address_regs(add(rd), 17, 1)); }
        assert!(!super::keeps_address_regs(add(31), 17, 31));
        let load = |rd| enc_ldst_uimm(ldst_base_load(LoadOp::X64), rd, 17, 0);
        assert!(super::keeps_address_regs(load(3), 17, 1));
        for rd in [1, 17] { assert!(!super::keeps_address_regs(load(rd), 17, 1)); }
        for instruction in [0x1400_0000, 0x5400_0000, 0xb400_0000, 0x3600_0000] {
            assert!(super::keeps_address_regs(instruction, 17, 1));
        }
        for instruction in [0x9400_0000, 0xd65f_03c0] {
            assert!(!super::keeps_address_regs(instruction, 17, 1));
        }
    }

    #[test]
    fn removed_code_takes_its_line_rows() {
        // 18 words; the last three (a tail merged into a copy elsewhere)
        // go. A line row inside them would point past the new end.
        let mut ec = super::EmitCtx { code: [0xd503_201fu32; 18].into_iter().flat_map(u32::to_le_bytes).collect(), ..Default::default() };
        ec.lines = vec![(0, 1), (40, 2), (60, 3), (68, 4), (72, 5)];
        let mut state = vec![0u8; 18];
        state[15..].fill(1);
        assert_eq!(super::remove_code(&mut ec, &[(60, 72, 60, 60)], &state), 12);
        assert_eq!(ec.code.len(), 60);
        assert_eq!(ec.lines, vec![(0, 1), (40, 2), (60, 5)]);
    }

    #[test]
    fn only_a_known_nounwind_direct_call_can_join_a_gap() {
        let bl = 0x9400_0000u32.to_le_bytes();
        let blr = 0xd63f_0200u32.to_le_bytes();
        assert!(super::non_call_gap(&bl, 12, &[12]));
        assert!(!super::non_call_gap(&bl, 12, &[4]));
        assert!(!super::non_call_gap(&blr, 12, &[12]));
    }

    #[test]
    fn non_linking_branches_and_returns_need_no_exception_rows() {
        let words = [0x9400_0000u32, 0x5400_0000, 0x3400_0000, 0x3600_0000, 0x1400_0000, 0xd61f_0200, 0x9400_0000, 0xd65f_03c0];
        let code: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
        let site = |start, len| CallSite { start, len, pad: 28, action: 0 };
        let mut sites = vec![site(0, 4), site(24, 4)];
        coalesce_call_sites(&mut sites, &code);
        assert_eq!(sites, [site(0, 32)]);
        for barrier in [0x9400_0000u32, 0xd63f_0200, 0xd400_0001, 0xd420_0000] {
            let mut sites = vec![site(0, 4)];
            let code: Vec<_> = [words[0], barrier, words[7]].into_iter().flat_map(u32::to_le_bytes).collect();
            coalesce_call_sites(&mut sites, &code);
            assert_eq!(sites, [site(0, 4)]);
        }
    }

    #[test]
    fn coalesce_only_across_non_call_instructions() {
        const BL: u32 = 0x9400_0000;
        const BLR: u32 = 0xd63f_0000;
        const ADD: u32 = 0x9100_0400;
        let code: Vec<_> = [ADD, BL, ADD, BL, BLR, BL, ADD, BL].into_iter()
            .flat_map(u32::to_le_bytes).collect();
        let site = |start, len, action| CallSite { start, len, pad: 32, action };
        let mut sites = vec![site(28, 4, 1), site(4, 4, 0), site(12, 4, 0), site(20, 4, 0)];
        coalesce_call_sites(&mut sites, &code);
        assert_eq!(sites, [site(0, 16, 0), site(20, 4, 0), site(24, 8, 1)]);
    }
}

#[cfg(test)]
mod literal_tests {
    use super::{append_literals, Literal};

    #[test]
    fn loads_of_shared_bits_use_the_widest_literal() {
        let m = forge_ir::parse::parse_module(r#"
func @write(ptr) export {
block0(p: ptr):
  s = fconst.f32 0x12345678
  store s, p
  d = fconst.f64 0x12345678
  store d, p+8
  return
}
"#).unwrap();
        let (_, f) = m.defined_funcs().next().unwrap();
        let isa = crate::isa(forge_codegen::Triple::parse("aarch64-apple-darwin").unwrap());
        let code = isa.compile_function(&m.decls, f, &mut forge_codegen::CodegenContext::default()).unwrap();
        let mut loads = Vec::new();
        for (i, bytes) in code.code.as_chunks::<4>().0.iter().enumerate() {
            let w = u32::from_le_bytes(*bytes);
            if w & 0x3f00_0000 == 0x1c00_0000 {
                let displacement = ((w << 8) as i32 >> 13) * 4;
                loads.push((w >> 30, (4 * i as i32 + displacement) as usize));
            }
        }
        assert_eq!(code.align, 8);
        assert_eq!(loads.len(), 2);
        let at = loads[0].1;
        assert_eq!(at % 8, 0);
        loads.sort_unstable();
        assert_eq!(loads, [(0, at), (1, at)]);
        assert_eq!(&code.code[at..at + 8], &0x1234_5678u64.to_le_bytes());
    }

    #[test]
    fn scalar_and_vector_literals_keep_their_width_and_alignment() {
        let entry = |size| Literal { bits: u128::MAX, hi: 0, upper: [0; 2], size, offset: 0 };
        let mut entries = [entry(4), entry(16), entry(8), entry(4)];
        let mut code = vec![0; 12];
        assert_eq!(append_literals(&mut code, &mut entries, 0), 16);
        assert_eq!(entries.map(|c| c.offset), [40, 16, 32, 44]);
        assert_eq!(code.len(), 48);
        let mut entries = [entry(4)];
        let mut code = vec![0; 12];
        assert_eq!(append_literals(&mut code, &mut entries, 0), 4);
        assert_eq!(code.len(), 16);
        assert_eq!(&code[12..], &[255; 4]);
    }
}

#[cfg(test)]
mod branch_tests {
    use crate::encode::*;
    use crate::inst::*;
    use crate::regs::{xr, zr};

    const RET_WORD: u32 = 0xd65f_03c0;

    fn bytes(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    #[test]
    fn hops_are_conditional_branches_over_the_next_instruction() {
        let hops = [
            enc_bcond(Cond::Ne, 8),
            enc_cbz(false, Size::X, 3, 8),
            enc_cbz(true, Size::W, 3, 8),
            enc_tbz(false, 3, 2, 8),
            enc_tbz(true, 3, 62, 8),
        ];
        for w in hops {
            assert!(super::is_hop(w), "{w:08x}");
        }
        // Other offsets (a label not resolved yet is 0), other branches.
        for w in [enc_bcond(Cond::Ne, 12), enc_bcond(Cond::Ne, 0), enc_cbz(false, Size::X, 3, 4), enc_tbz(true, 3, 62, 16), enc_b(8), RET_WORD] {
            assert!(!super::is_hop(w), "{w:08x}");
        }
        // The `b` of a hop does not end what comes before it: the code
        // after it is reached by falling through.
        assert!(!super::starts_run(&bytes(&[enc_tbz(false, 3, 40, 8), enc_b(64), RET_WORD]), 8));
        assert!(super::starts_run(&bytes(&[enc_tbz(false, 3, 40, 0), enc_b(64), RET_WORD]), 8));
        assert!(super::starts_run(&bytes(&[RET_WORD, RET_WORD]), 4));
    }

    /// Emitted code with labels (offsets, by id) and fixups (at, label, kind).
    fn ctx(words: &[u32], labels: &[u32], fixups: &[(u32, u32, super::FixKind)]) -> super::EmitCtx {
        super::EmitCtx {
            code: bytes(words),
            label_off: labels.to_vec(),
            forward: (0..labels.len() as u32).collect(),
            fixups: fixups.iter().map(|&(at, label, kind)| super::Fixup { at, label, kind, src: super::NONE, src_block: super::NONE }).collect(),
            ..Default::default()
        }
    }

    #[test]
    fn branches_to_a_jump_go_where_it_goes() {
        use super::FixKind::*;
        let brk = 0xd420_0020;
        //  0: b.eq L1;  4: tbz w0, #3, L1;  8: ret
        // 12: L1: b L3
        // 16: tbz w1, #0, +8; 20: b L1 (a long conditional branch)
        // 24: L2: b L4 (the long branch falls into it)
        // 28: L3: brk #1; 32: L4: ret
        let words = [enc_bcond(Cond::Eq, 0), enc_tbz(false, 0, 3, 0), RET_WORD, enc_b(0), enc_tbz(false, 1, 0, 8), enc_b(0), enc_b(0), brk, RET_WORD];
        let mut ec = ctx(&words, &[0, 12, 24, 28, 32], &[(0, 1, B19), (4, 1, B14), (12, 3, B26), (20, 1, B26), (24, 4, B26)]);
        let (mut state, mut merges) = (Vec::new(), Vec::new());
        // The `b` at 12 goes; the one at 24 stays.
        assert_eq!(super::thread_jumps(&mut ec, &mut state, &mut merges), 4);
        assert_eq!(ec.code.len(), 32);
        let f = |k: usize| (ec.fixups[k].at, ec.fixups[k].label, ec.fixups[k].kind);
        assert!(matches!(f(0), (0, 3, B19)), "{:?}", f(0));
        assert!(matches!(f(1), (4, 3, B14)), "{:?}", f(1));
        assert!(matches!(f(2).2, Gone), "{:?}", f(2));
        assert!(matches!(f(3), (16, 3, B26)), "{:?}", f(3));
        assert!(matches!(f(4), (20, 4, B26)), "{:?}", f(4));
        assert_eq!(ec.label_off, [0, 12, 20, 24, 28]);
    }

    #[test]
    fn a_jump_a_landing_pad_or_branch_leads_to_stays() {
        use super::FixKind::*;
        //  0: cbz x0, L1;  4: cbz x1, @16;  8: ret
        // 12: L1: b @20 (also a landing pad)
        // 16: b @16 (to itself)
        // 20: ret
        let words = [enc_cbz(false, Size::X, 0, 0), enc_cbz(false, Size::X, 1, 0), RET_WORD, enc_b(0), enc_b(0), RET_WORD];
        let mut ec = ctx(&words, &[0, 12], &[(0, 1, B19), (4, 16, B19At), (12, 20, B26At), (16, 16, B26At)]);
        ec.call_sites.push((8, 1, 0));
        let (mut state, mut merges) = (Vec::new(), Vec::new());
        assert_eq!(super::thread_jumps(&mut ec, &mut state, &mut merges), 0);
        assert_eq!(ec.code.len(), 24);
        let f = |k: usize| (ec.fixups[k].at, ec.fixups[k].label, ec.fixups[k].kind);
        assert!(matches!(f(0), (0, 20, B19At)), "{:?}", f(0));
        assert!(matches!(f(1), (4, 16, B19At)), "{:?}", f(1));
        assert!(matches!(f(3), (16, 16, B26At)), "{:?}", f(3));
    }

    #[test]
    fn leaf_returns_replace_jumps_and_keep_shared_targets() {
        use super::FixKind::*;
        let words = [enc_bcond(Cond::Eq, 0), enc_b(0), RET_WORD, RET_WORD];
        for (target, removed) in [(8, 1), (12, 0)] {
            let mut ec = ctx(&words, &[8, 12], &[(0, target, B19At), (4, 1, B26)]);
            assert_eq!(super::fold_leaf_returns(&mut ec), removed);
            assert!(matches!(ec.fixups[1].kind, Gone));
            assert_eq!(super::word_at(&ec.code, 4), Some(RET_WORD));
            assert_eq!(ec.code.len(), 16 - 4 * removed as usize);
        }
        let mut ec = ctx(&words, &[8, 12], &[(0, 0, B19), (4, 1, B26)]);
        ec.call_sites.push((super::NONE, 1, 0));
        assert_eq!(super::fold_leaf_returns(&mut ec), 0);
        assert_eq!(super::word_at(&ec.code, 12), Some(RET_WORD));

        // The B's taken path returns directly, while the inverse bit
        // test still hops over it to the original RET.
        let words = [enc_tbz(false, 0, 62, 8), enc_b(0), RET_WORD];
        let mut ec = ctx(&words, &[8], &[(4, 0, B26)]);
        assert_eq!(super::fold_leaf_returns(&mut ec), 0);
        assert_eq!(ec.code, bytes(&[words[0], RET_WORD, RET_WORD]));
    }

    #[test]
    fn shifted_subtraction_and_comparison_share_flags() {
        let (d, a, b) = (xr(0), xr(1), xr(2));
        let sub = |rd, amt| MInst::AluRRRShift { op: AluOp::Sub, sz: Size::X, rd, rn: a, rm: b, shift: ShiftOp::Lsl, amt };
        let subs = |rd, amt| MInst::AluRRRShift { op: AluOp::Subs, sz: Size::X, rd, rn: a, rm: b, shift: ShiftOp::Lsl, amt };
        let fuse = |a, b| super::alu_with_compare(a, b, &[]).map(|(mi, _)| mi);
        assert_eq!(fuse(sub(d, 3), subs(zr(), 3)), Some(subs(d, 3)));
        // Another shift; the subtraction writing an operand of the compare.
        assert_eq!(fuse(sub(d, 3), subs(zr(), 2)), None);
        assert_eq!(fuse(sub(b, 3), subs(zr(), 3)), None);
        // Unshifted, as before.
        let plain = |op, rd| MInst::AluRRR { op, sz: Size::W, rd, rn: a, rm: b };
        assert_eq!(fuse(plain(AluOp::Sub, d), plain(AluOp::Subs, zr())), Some(plain(AluOp::Subs, d)));
        assert_eq!(fuse(plain(AluOp::Sub, d), subs(zr(), 0)), None);
    }

    #[test]
    fn bics_and_ten_cond_logic_compare_fusion() {
        let (d, a, b) = (xr(0), xr(1), xr(2));
        let cmp0 = |sz| MInst::AluRRImm12 { op: AluOp::Subs, sz, rd: zr(), rn: d, imm: 0, lsl12: false };
        let br = |cond| MInst::CondBr { kind: CondBrKind::Cond(cond), taken: 1, not_taken: 2 };
        let bic_r = |sz| MInst::AluRRR { op: AluOp::Bic, sz, rd: d, rn: a, rm: b };
        let bics_r = |sz, rd| MInst::AluRRR { op: AluOp::Bics, sz, rd, rn: a, rm: b };
        let bic_s = |sz, shift, amt| MInst::AluRRRShift { op: AluOp::Bic, sz, rd: d, rn: a, rm: b, shift, amt };
        let bics_s = |sz, rd, shift, amt| MInst::AluRRRShift { op: AluOp::Bics, sz, rd, rn: a, rm: b, shift, amt };

        // Exact `bic` + `bics zr` fusion (register and all 4 shifts).
        assert_eq!(super::alu_with_compare(bic_r(Size::X), bics_r(Size::X, zr()), &[]), Some((bics_r(Size::X, d), true)));
        for (sh, amt) in [(ShiftOp::Lsl, 3), (ShiftOp::Lsr, 5), (ShiftOp::Asr, 7), (ShiftOp::Ror, 11)] {
            assert_eq!(
                super::alu_with_compare(bic_s(Size::X, sh, amt), bics_s(Size::X, zr(), sh, amt), &[]),
                Some((bics_s(Size::X, d, sh, amt), true))
            );
        }

        // All 10 non-carry conditions fuse for `Ands` and `Bics` (both X and W).
        let ten_ok = [Cond::Eq, Cond::Ne, Cond::Mi, Cond::Pl, Cond::Ge, Cond::Lt, Cond::Gt, Cond::Le, Cond::Vs, Cond::Vc];
        let four_carry = [Cond::Hs, Cond::Lo, Cond::Hi, Cond::Ls];
        for sz in [Size::X, Size::W] {
            let and_i = MInst::AluRRR { op: AluOp::And, sz, rd: d, rn: a, rm: b };
            let ands_i = MInst::AluRRR { op: AluOp::Ands, sz, rd: d, rn: a, rm: b };
            let add_i = MInst::AluRRR { op: AluOp::Add, sz, rd: d, rn: a, rm: b };
            let adds_i = MInst::AluRRR { op: AluOp::Adds, sz, rd: d, rn: a, rm: b };
            for cond in ten_ok {
                assert_eq!(super::alu_with_compare(and_i, cmp0(sz), &[br(cond)]), Some((ands_i, false)), "and {sz:?} {cond:?}");
                assert_eq!(super::alu_with_compare(bic_r(sz), cmp0(sz), &[br(cond)]), Some((bics_r(sz, d), false)), "bic {sz:?} {cond:?}");
                let want_add = matches!(cond, Cond::Eq | Cond::Ne | Cond::Mi | Cond::Pl).then_some((adds_i, false));
                assert_eq!(super::alu_with_compare(add_i, cmp0(sz), &[br(cond)]), want_add, "add {sz:?} {cond:?}");
            }
            for cond in four_carry {
                assert_eq!(super::alu_with_compare(and_i, cmp0(sz), &[br(cond)]), None, "and carry {sz:?} {cond:?}");
                assert_eq!(super::alu_with_compare(bic_r(sz), cmp0(sz), &[br(cond)]), None, "bic carry {sz:?} {cond:?}");
                assert_eq!(super::alu_with_compare(add_i, cmp0(sz), &[br(cond)]), None, "add carry {sz:?} {cond:?}");
            }
            // `FpuCCmp` respects the same condition guard.
            let fccmp_gt = MInst::FpuCCmp { sz: FSize::D, rn: crate::regs::vr(0), rm: crate::regs::vr(1), nzcv: 0, cond: Cond::Gt };
            let fccmp_hs = MInst::FpuCCmp { sz: FSize::D, rn: crate::regs::vr(0), rm: crate::regs::vr(1), nzcv: 0, cond: Cond::Hs };
            assert_eq!(super::alu_with_compare(bic_r(sz), cmp0(sz), &[fccmp_gt]), Some((bics_r(sz, d), false)));
            assert_eq!(super::alu_with_compare(bic_r(sz), cmp0(sz), &[fccmp_hs]), None);
            assert_eq!(super::alu_with_compare(add_i, cmp0(sz), &[fccmp_gt]), None);
        }
    }
}

#[cfg(test)]
mod ccmp_guard_tests {
    use super::*;

    fn code(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    #[test]
    fn compares_of_registers_and_small_constants_become_conditional() {
        assert_eq!(ccmp_of(0xeb01_001f), Some(0xfa41_0000)); // cmp x0, x1
        assert_eq!(ccmp_of(0xf100_141f), Some(0xfa45_0800)); // cmp x0, #5
        assert_eq!(ccmp_of(0x3100_0c3f), Some(0x3a43_0820)); // cmn w1, #3
        assert_eq!(ccmp_of(0xf100_fc1f), None); // cmp x0, #63
        assert_eq!(ccmp_of(0xeb01_081f), None); // cmp x0, x1, lsl #2
        assert_eq!(ccmp_of(0xf100_07ff), None); // cmp sp, #1
        assert_eq!(ccmp_of(0xf940_0009), None); // ldr x9, [x0]
    }

    #[test]
    fn only_register_float_compares_become_conditional() {
        assert_eq!(ccmp_of(enc_fcmp(FSize::D, 25, 19)), Some(0x1e73_0720));
        assert_eq!(ccmp_of(enc_fcmp(FSize::S, 1, 2)), Some(0x1e22_0420));
        assert_eq!(ccmp_of(enc_fcmp(FSize::D, 1, 0) | 8), None); // fcmp d1, #0.0
        assert_eq!(ccmp_of(enc_fcmp(FSize::S, 1, 2) | 16), None); // fcmpe s1, s2
    }

    #[test]
    fn countdown_exit_preserves_live_flags_and_other_entries() {
        let sub = 0xd100_0400; // sub x0, x0, #1
        let cbz = 0xb400_0000;
        let csel = 0x9a81_0000; // csel x0, x0, x1, eq
        let pair = |test, fall, taken, alternate| {
            let mut ec = EmitCtx {
                code: code(&[sub, test, fall, RET, taken, RET, 0x1400_0000]),
                fixups: vec![Fixup {
                    at: 4,
                    label: 16,
                    kind: FixKind::B19At,
                    src: 0,
                    src_block: NONE,
                }],
                ..Default::default()
            };
            if alternate {
                ec.fixups.push(Fixup {
                    at: 24,
                    label: 4,
                    kind: FixKind::B26At,
                    src: 0,
                    src_block: NONE,
                });
            }
            fuse_sub_test(&mut ec);
            (word_at(&ec.code, 0).unwrap(), word_at(&ec.code, 4).unwrap())
        };
        assert_eq!(pair(cbz, RET, RET, false), (0xf100_0400, 0x5400_0000));
        assert_eq!(pair(cbz, csel, RET, false), (sub, cbz));
        assert_eq!(pair(cbz, RET, csel, false), (sub, cbz));
        assert_eq!(pair(cbz, RET, RET, true), (sub, cbz));
        // Testing W0 would ignore the high half of the 64-bit decrement.
        assert_eq!(pair(0x3400_0000, RET, RET, false), (sub, 0x3400_0000));
    }

    #[test]
    fn flags_are_dead_where_code_sets_them_before_reading() {
        let none = |_: u32| None;
        // ldr x9, [x0]; cmp x9, #1 / add x0, x0, #1; ret / tst x0, #1
        assert!(flags_dead_at(&code(&[0xf940_0009, 0xf100_053f]), 0, true, none));
        assert!(flags_dead_at(&code(&[0x9100_0400, RET]), 0, true, none));
        assert!(flags_dead_at(&code(&[0xf240_001f]), 0, true, none));
        // `fcmp` / `fcmpe` (reg and #0.0) overwrite NZCV without reading it.
        assert!(flags_dead_at(&code(&[enc_fcmp(FSize::D, 25, 20)]), 0, true, none));
        assert!(flags_dead_at(&code(&[enc_fcmp(FSize::S, 0, 0) | 8]), 0, true, none));
        assert!(flags_dead_at(&code(&[enc_fcmp(FSize::D, 0, 1) | 0x10]), 0, true, none));
        // `fccmp` reads NZCV, so flags are NOT dead.
        assert!(!flags_dead_at(&code(&[0x1e73_b722, enc_fcmp(FSize::D, 0, 1)]), 0, true, none));
        // cinc / b.eq / adc / fcsel read them; the end or `b` nowhere: no.
        for w in [0x9a80_1400, 0x5400_0000, 0x9a02_0020, 0x1e62_0c20] {
            assert!(!flags_dead_at(&code(&[0x9100_0400, w]), 0, true, none), "{w:08x}");
        }
        assert!(!flags_dead_at(&code(&[0x9100_0400]), 0, true, none));
        assert!(!flags_dead_at(&code(&[0x1400_0000, 0xeb01_001f]), 0, true, none));
        // A `b` to a compare, over a reader; a tail call.
        assert!(flags_dead_at(&code(&[0x1400_0000, 0x9a80_1400, 0xeb01_001f]), 0, true, |p| (p == 0).then_some(8)));
        assert!(flags_dead_at(&code(&[0x9100_0400, 0x1400_0000]), 0, true, |p| (p == 4).then_some(NONE)));
        // `cbz x0`: both ways set them first, or one reads them.
        let c = code(&[0xb400_0000, 0xeb01_001f, 0xeb01_001f, 0x9a80_1400]);
        assert!(flags_dead_at(&c, 0, true, |p| (p == 0).then_some(8)));
        assert!(!flags_dead_at(&c, 0, true, |p| (p == 0).then_some(12)));
        assert!(!flags_dead_at(&c, 0, true, |_| None));
        // A `ret` that may go back to local code after a `bl`: no.
        assert!(!flags_dead_at(&code(&[0x9100_0400, RET]), 0, false, none));
        // `blr x9`: no; a `bl` that is a call: yes, local code: no.
        assert!(!flags_dead_at(&code(&[0xd63f_0120, 0xeb01_001f]), 0, true, none));
        assert!(flags_dead_at(&code(&[0x9400_0000, 0xeb01_001f]), 0, true, |p| (p == 0).then_some(NONE)));
        assert!(!flags_dead_at(&code(&[0x9400_0000, 0xeb01_001f]), 0, true, none));
        assert!(calls_local_code(&code(&[0x9100_0400, 0x9400_0000]), false, none));
        assert!(!calls_local_code(&code(&[0x9100_0400, 0x9400_0000]), false, |p| (p == 4).then_some(NONE)));
        // A `blr` from `MInst::Raw` may enter local code.
        assert!(calls_local_code(&code(&[0x9100_0400, 0xd63f_0120]), true, none));
        // Authenticated `blr` / `ret` never mean the flags are dead.
        for w in [0xd63f_095f, 0xd63f_0d5f, 0xd73f_0940, 0xd73f_0d40, 0xd65f_0bff, 0xd65f_0fff] {
            assert!(!flags_dead_at(&code(&[0x9100_0400, w, 0xeb01_001f]), 0, true, none), "{w:08x}");
        }
    }

    #[test]
    fn every_branch_to_a_register_is_one() {
        // blr x9, br x9, ret, blraaz x10, blrabz x10, blraa x10, x0,
        // blrab x10, x0, braa x10, x0, retaa, retab, eret.
        for w in [0xd63f_0120, 0xd61f_0120, RET, 0xd63f_095f, 0xd63f_0d5f, 0xd73f_0940, 0xd73f_0d40, 0xd71f_0940, 0xd65f_0bff, 0xd65f_0fff, 0xd69f_03e0] {
            assert!(is_branch_reg(w), "{w:08x}");
        }
        // bl, b, b.eq, cbz, add, nop: no.
        for w in [0x9400_0000, 0x1400_0000, 0x5400_0000, 0xb400_0000, 0x9100_0400, 0xd503_201f] {
            assert!(!is_branch_reg(w), "{w:08x}");
        }
    }
}

#[cfg(test)]
mod loop_align_and_large_fn_tests {
    use super::*;

    fn words_to_bytes(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    #[test]
    fn align_loops_inserts_nops_and_shifts_all_metadata() {
        // Prologue / preheader at 0..4 (1 word), tight call-free inner loop
        // at 4..20 (4 words = 16 B <= 32 B -> align to 32 B, inserts 7 NOPs = 28 B),
        // followed by a jump table, reloc, pool_fix, call_site, line, and win_epilogue.
        let mut lc = LowerCtx::default();
        lc.loop_parent = vec![NONE];
        lc.loop_of = vec![0];
        lc.loop_has_call = vec![false];

        let mut ec = EmitCtx {
            forward: vec![0, 1, 2],
            loop_header_of: vec![0, NONE, NONE],
            ..Default::default()
        };
        // Words:
        //  0 (0):  add x0, x0, #1    (preheader)
        //  1 (4):  subs x0, x0, #1   (loop header lbl 0)
        //  2 (8):  add x1, x1, #1
        //  3 (12): b.ne lbl 0        (backedge, B19)
        //  4 (16): bl @foo           (reloc + call_site -> pad lbl 2)
        //  5 (20): ldr x2, [pc]      (pool_fix)
        //  6 (24): adr x16, +16      (jt base = 40)
        //  7 (28): ldrb w17, [x16, x0]
        //  8 (32): add x16, x16, x17, lsl #2
        //  9 (36): br x16
        // 10 (40): jt8 entry -> lbl 1 (at 44)
        // 11 (44): ret               (lbl 1 & win_epilogue)
        // 12 (48): ret               (lbl 2 = landing pad)
        let add_w = enc_alu_imm12(AluOp::Add, Size::X, 0, 0, 1, false);
        let subs_w = enc_alu_imm12(AluOp::Subs, Size::X, 0, 0, 1, false);
        let words = [
            add_w,
            subs_w,
            add_w,
            enc_bcond(Cond::Ne, 0),
            enc_bl(0),
            enc_ldr_int_literal(Size::X, 2, 0),
            enc_adr(16, 16),
            enc_ldst_reg(ldst_base_load(LoadOp::U8), 17, 16, 0, 3, false),
            enc_alu_rrr_shift(AluOp::Add, Size::X, 16, 16, 17, ShiftOp::Lsl, 2),
            enc_br(16),
            0, // jt8 bytes at 40..44
            RET,
            RET,
        ];
        ec.code = words_to_bytes(&words);
        ec.label_off = vec![4, 44, 48];
        ec.fixups = vec![
            Fixup { at: 12, label: 0, kind: FixKind::B19, src: NONE, src_block: 0 },
            Fixup { at: 40, label: 1, kind: FixKind::Jt8 { base: 40, table: 0 }, src: NONE, src_block: NONE },
        ];
        ec.relocs.push(Reloc { offset: 16, kind: RelocKind::Arm64Call26, target: RelocTarget::LibCall(forge_codegen::LibCall::Memcpy), addend: 0 });
        ec.pool.push(Literal { bits: 0x1122_3344_5566_7788, hi: 0, upper: [0; 2], size: 8, offset: 0 });
        ec.pool_fix.push((20, 0));
        ec.call_sites.push((16, 2, 0));
        ec.lines.push((4, 100));
        ec.lines.push((16, 101));
        ec.win_epilogues.push(44);
        ec.win_epilogue_words = 1;

        let (align, added) = align_loops(&lc, &mut ec, 0);
        assert_eq!(align, 16);
        assert_eq!(added, 3); // 4 -> 32 would need 28 B (> 12 B cap), so falls back to 16 B (3 NOPs)
        assert_eq!(ec.label_off, [16, 56, 60]);
        assert_eq!(ec.fixups[0].at, 24);
        assert_eq!(ec.fixups[1].at, 52);
        assert!(matches!(ec.fixups[1].kind, FixKind::Jt8 { base: 52, table: 0 }));
        assert_eq!(ec.relocs[0].offset, 28);
        assert_eq!(ec.pool_fix[0].0, 32);
        assert_eq!(ec.call_sites[0].0, 28);
        assert_eq!(ec.lines, [(16, 100), (28, 101)]);
        assert_eq!(ec.win_epilogues, [56]);
        // Preheader stays at 0, NOPs fill 4..16, loop header starts at 16.
        assert_eq!(word_at(&ec.code, 0), Some(add_w));
        for off in (4..16).step_by(4) {
            assert_eq!(word_at(&ec.code, off), Some(NOP), "expected NOP at {off}");
        }
        assert_eq!(word_at(&ec.code, 16), Some(subs_w));
    }

    #[test]
    fn align_loops_respects_b14_jt8_and_pool_limits() {
        // Case 1: spanning B14 (`tbz`, max forward +32764).
        let run_b14 = |hdr: u32, dist: u32| -> (u32, u32) {
            let mut lc = LowerCtx::default();
            lc.loop_parent = vec![NONE];
            lc.loop_of = vec![0];
            lc.loop_has_call = vec![false];
            let mut ec = EmitCtx {
                forward: vec![0, 1],
                loop_header_of: vec![0, NONE],
                code: vec![0u8; dist as usize + 4],
                ..Default::default()
            };
            let put = |code: &mut [u8], at: u32, w: u32| code[at as usize..at as usize + 4].copy_from_slice(&w.to_le_bytes());
            put(&mut ec.code, 0, enc_tbz(false, 0, 0, 0));
            put(&mut ec.code, hdr + 8, enc_bcond(Cond::Ne, 0));
            put(&mut ec.code, dist, RET);
            ec.label_off = vec![hdr, dist];
            ec.fixups = vec![
                Fixup { at: 0, label: 1, kind: FixKind::B14, src: NONE, src_block: NONE },
                Fixup { at: hdr + 8, label: 0, kind: FixKind::B19, src: NONE, src_block: 0 },
            ];
            let (align, _) = align_loops(&lc, &mut ec, 0);
            // Verify B14 still fits.
            let off = ec.label_off[1] as i64 - ec.fixups[0].at as i64;
            assert!(patch_branch(word_at(&ec.code, ec.fixups[0].at).unwrap(), off).is_some());
            (align, ec.label_off[0])
        };
        // Header at 20 needs +12 (<= 12 B cap) for 32 B; dist = 32752 -> slack = 12 -> 32 B fits!
        assert_eq!(run_b14(20, 32752), (32, 32));
        // Header at 12 needs +20 (> 12 B cap) for 32 B, so caps to 16 B (+4) even with slack = 20!
        assert_eq!(run_b14(12, 32744), (16, 16));
        // dist = 32756 -> slack = 8 -> 16 B (+4) fits!
        assert_eq!(run_b14(12, 32756), (16, 16));
        // dist = 32764 -> slack = 0 -> skipped!
        assert_eq!(run_b14(12, 32764), (0, 12));

        // Case 2: spanning Jt8 (max forward +1020).
        // Jt8 base at 16, loop header at 20 (needs +12 for 32 B, +12 for 16 B -> wait: 20->32 is +12 for both 16 and 32;
        // put header at 24 so 16 B needs +8 and 32 B needs +8, or header at 44 so 16 B needs +4 and 32 B needs +20!).
        let run_jt8 = |target: u32| -> (u32, u32) {
            let mut lc = LowerCtx::default();
            lc.loop_parent = vec![NONE];
            lc.loop_of = vec![0];
            lc.loop_has_call = vec![false];
            let mut ec = EmitCtx {
                forward: vec![0, 1],
                loop_header_of: vec![0, NONE],
                code: vec![0u8; target as usize + 4],
                ..Default::default()
            };
            let put = |code: &mut [u8], at: u32, w: u32| code[at as usize..at as usize + 4].copy_from_slice(&w.to_le_bytes());
            put(&mut ec.code, 52, enc_bcond(Cond::Ne, 0));
            put(&mut ec.code, target, RET);
            ec.label_off = vec![44, target];
            ec.fixups = vec![
                Fixup { at: 16, label: 1, kind: FixKind::Jt8 { base: 16, table: 0 }, src: NONE, src_block: NONE },
                Fixup { at: 52, label: 0, kind: FixKind::B19, src: NONE, src_block: 0 },
            ];
            let (align, _) = align_loops(&lc, &mut ec, 0);
            let FixKind::Jt8 { base, .. } = ec.fixups[0].kind else { unreachable!() };
            let d = ec.label_off[1] as i64 - base as i64;
            assert!(d & 3 == 0 && (0..1024).contains(&d), "Jt8 overflow: {d}");
            (align, ec.label_off[0])
        };
        // base = 16, target = 1028 -> d = 1012 -> slack = 8: 32 B (+20) fails, 16 B (+4) fits!
        assert_eq!(run_jt8(1028), (16, 48));
        // base = 16, target = 1036 -> d = 1020 -> slack = 0: skipped!
        assert_eq!(run_jt8(1036), (0, 44));

        // Case 3: spanning literal-pool `ldr` (max forward +1048572).
        let mut lc = LowerCtx::default();
        lc.loop_parent = vec![NONE];
        lc.loop_of = vec![0];
        lc.loop_has_call = vec![false];
        let mut ec = EmitCtx {
            forward: vec![0],
            loop_header_of: vec![0],
            // Code length 1048572 with 4-byte literal at end -> slack = 0.
            code: vec![0u8; 1048572],
            ..Default::default()
        };
        ec.code[20..24].copy_from_slice(&enc_bcond(Cond::Ne, 0).to_le_bytes());
        ec.label_off = vec![12];
        ec.fixups = vec![Fixup { at: 20, label: 0, kind: FixKind::B19, src: NONE, src_block: 0 }];
        ec.pool.push(Literal { bits: 0x1234, hi: 0, upper: [0; 2], size: 4, offset: 0 });
        ec.pool_fix.push((0, 0));
        assert_eq!(align_loops(&lc, &mut ec, 0), (0, 0));
        assert_eq!(ec.label_off[0], 12);
    }

    #[test]
    fn align_loops_pgo_gates_cold_loops_and_aligns_hot_loops() {
        let run = |entry_cnt: Option<u64>, loop_cnt: u64, few: bool| -> (u32, u32) {
            let mut lc = LowerCtx::default();
            lc.loop_parent = vec![NONE];
            lc.loop_of = vec![0];
            lc.loop_has_call = vec![false];
            lc.pgo_entry_count = entry_cnt;
            if entry_cnt.is_some() {
                lc.loop_pgo = vec![loop_cnt];
                lc.few_backedges = vec![few];
            }
            let mut ec = EmitCtx {
                forward: vec![0],
                loop_header_of: vec![0],
                code: vec![0u8; 32],
                ..Default::default()
            };
            ec.code[20..24].copy_from_slice(&enc_bcond(Cond::Ne, 0).to_le_bytes());
            ec.label_off = vec![12];
            ec.fixups = vec![Fixup { at: 20, label: 0, kind: FixKind::B19, src: NONE, src_block: 0 }];
            align_loops(&lc, &mut ec, 0)
        };
        // Cold function -> skip alignment.
        assert_eq!(run(Some(0), 0, false), (0, 0));
        // Hot function, cold loop (count == 0) -> skip alignment.
        assert_eq!(run(Some(100), 0, false), (0, 0));
        // Hot function, rarely executed loop (count 1 <= entry 100) -> skip alignment.
        assert_eq!(run(Some(100), 1, false), (0, 0));
        assert_eq!(run(Some(100), 110, true), (0, 0));
        assert!(run(Some(100), 110, false).1 > 0);
        assert!(run(None, 0, false).1 > 0);
        // Hot function, genuinely hot loop -> align!
        let (align, added) = run(Some(100), 1000, false);
        assert!(align >= 16 && added > 0, "expected hot loop alignment, got ({align}, {added})");
    }

    #[test]
    fn align_loops_uses_32b_dead_pad_after_unconditional_branch() {
        let mut lc = LowerCtx::default();
        lc.loop_parent = vec![NONE];
        lc.loop_of = vec![0];
        lc.loop_has_call = vec![false];
        lc.pgo_entry_count = Some(100);
        lc.loop_pgo = vec![110];
        lc.few_backedges = vec![true];
        let mut ec = EmitCtx {
            forward: vec![0],
            loop_header_of: vec![0],
            // Unconditional `b` at offset 4, followed by a 64-byte call-free loop at offset 8.
            // 8 -> 32 requires 24 B (6 unreachable NOPs), allowed because offset 4 is an
            // unconditional branch and not preceded by a long-branch hop.
            code: vec![0u8; 72],
            ..Default::default()
        };
        ec.code[4..8].copy_from_slice(&enc_b(0).to_le_bytes());
        ec.code[68..72].copy_from_slice(&enc_bcond(Cond::Ne, 0).to_le_bytes());
        ec.label_off = vec![8];
        ec.fixups = vec![Fixup { at: 68, label: 0, kind: FixKind::B19, src: NONE, src_block: 0 }];
        let (align, added) = align_loops(&lc, &mut ec, 0);
        assert_eq!(align, FN_LOOP_ALIGN);
        assert_eq!(added, 6);
        assert_eq!(ec.label_off[0], 32);

        // When preceded by a long-branch hop (`b.cc +8; b far`), the padding position is
        // reachable by fallthrough, so it must stay capped at 16 B (2 NOPs here).
        let mut ec_hop = EmitCtx {
            forward: vec![0],
            loop_header_of: vec![0],
            code: vec![0u8; 72],
            ..Default::default()
        };
        ec_hop.code[0..4].copy_from_slice(&enc_bcond(Cond::Eq, 8).to_le_bytes());
        ec_hop.code[4..8].copy_from_slice(&enc_b(0).to_le_bytes());
        ec_hop.code[68..72].copy_from_slice(&enc_bcond(Cond::Ne, 0).to_le_bytes());
        ec_hop.label_off = vec![8];
        ec_hop.fixups = vec![Fixup { at: 68, label: 0, kind: FixKind::B19, src: NONE, src_block: 0 }];
        lc.few_backedges[0] = false;
        let (align_hop, added_hop) = align_loops(&lc, &mut ec_hop, 0);
        assert_eq!(align_hop, FN_LOOP_ALIGN);
        assert_eq!(added_hop, 2);
        assert_eq!(ec_hop.label_off[0], 16);
    }

    #[test]
    fn function_alignment_policy_respects_cold_size_and_tight_loops() {
        let ir = r#"
func @tiny(i64) -> i64 export {
block0(x: i64):
  return x
}
func @straight(i64, i64) -> i64 export {
block0(a: i64, b: i64):
  c = iadd a, b
  d = imul c, a
  e = isub d, b
  f = bxor e, c
  g = iadd f, d
  return g
}
func @tight_loop(i64) -> i64 export {
block0(n: i64):
  z = iconst.i64 0
  jump block1(z, n)
block1(acc: i64, i: i64):
  acc2 = iadd acc, i
  one = iconst.i64 1
  i2 = isub i, one
  brif i2, block1(acc2, i2), block2(acc2)
block2(res: i64):
  return res
}
func @cold_loop(i64) -> i64 export cold {
block0(n: i64):
  z = iconst.i64 0
  jump block1(z, n)
block1(acc: i64, i: i64):
  acc2 = iadd acc, i
  one = iconst.i64 1
  i2 = isub i, one
  brif i2, block1(acc2, i2), block2(acc2)
block2(res: i64):
  return res
}
func @long_loop(i64, i64) -> i64 export {
block0(n: i64, k: i64):
  z = iconst.i64 0
  jump block1(z, n)
block1(acc: i64, i: i64):
  a1 = imul acc, k
  a2 = bxor a1, i
  a3 = iadd a2, k
  a4 = imul a3, i
  a5 = bxor a4, acc
  a6 = iadd a5, a1
  a7 = imul a6, a2
  a8 = bxor a7, a3
  a9 = iadd a8, a4
  a10 = bxor a9, a5
  one = iconst.i64 1
  i2 = isub i, one
  brif i2, block1(a10, i2), block2(a10)
block2(res: i64):
  return res
}
decl @g(i64) -> i64 import
func @calling_loop(i64, i64) -> i64 export {
block0(n: i64, k: i64):
  z = iconst.i64 0
  jump block1(z, n)
block1(acc: i64, i: i64):
  a1 = imul acc, k
  a2 = bxor a1, i
  a3 = iadd a2, k
  a4 = imul a3, i
  a5 = bxor a4, acc
  a6 = iadd a5, a1
  a7 = imul a6, a2
  a8 = bxor a7, a3
  a9 = iadd a8, a4
  c = call @g(a9)
  a10 = bxor c, a5
  one = iconst.i64 1
  i2 = isub i, one
  brif i2, block1(a10, i2), block2(a10)
block2(res: i64):
  return res
}
"#;
        let m = forge_ir::parse::parse_module(ir).unwrap();
        let isa = crate::isa(forge_codegen::Triple::parse("aarch64-apple-darwin").unwrap());
        let mut ctx = forge_codegen::CodegenContext::default();
        let compile = |name: &str, ctx: &mut forge_codegen::CodegenContext| {
            let id = m.decls.func_by_name(name).unwrap();
            isa.compile_function(&m.decls, m.body(id).unwrap(), ctx).unwrap()
        };
        let tiny = compile("tiny", &mut ctx);
        assert!(tiny.code.len() < 16);
        assert_eq!(tiny.align, 4);

        let straight = compile("straight", &mut ctx);
        assert!(straight.code.len() >= 16);
        assert_eq!(straight.align, 4);

        // Its loop fits in the 32 bytes it is aligned to: the function
        // needs that alignment, not a 64-byte line.
        let tight = compile("tight_loop", &mut ctx);
        assert!(tight.align == 16 || tight.align == 32, "{}", tight.align);

        // A call-free loop longer than its alignment: where it falls in the
        // fetch lines depends on where the function starts, which is then
        // the start of a 64-byte line.
        let long = compile("long_loop", &mut ctx);
        assert!(long.code.len() > 48);
        assert_eq!(long.align, FN_LOOP_ALIGN);

        // The same loop with a call keeps the loop's alignment.
        let calling = compile("calling_loop", &mut ctx);
        assert!(calling.align == 16 || calling.align == 32, "{}", calling.align);

        let cold = compile("cold_loop", &mut ctx);
        assert_eq!(cold.align, 4);
        let cold_words: Vec<u32> = cold.code.as_chunks::<4>().0.iter().copied().map(u32::from_le_bytes).collect();
        assert!(!cold_words.contains(&NOP), "cold function should not receive alignment NOPs");
    }

    #[test]
    fn chain_runs_and_remove_fallthrough_respect_hops_in_large_functions() {
        // Build a > 32 KiB function containing:
        // - a hopped far tbz (`tbz x0, #0, +8; b far_end`) at offset 0..8
        // - a chainable `b L_run` at offset 8 (fallthrough of the hop!)
        // - an unrelated run at offset 12..16 (`ret`)
        // - `L_run` at offset 16..20 (`mov x0, #1; ret`)
        // - 9000 filler words (> 32 KiB)
        // - an in-range local `tbz` near the end
        // - `far_end` at the end (`ret`)
        let mov1 = enc_movwide(2, Size::X, 0, 1, 0);
        let add_nop = enc_alu_imm12(AluOp::Add, Size::X, 1, 1, 1, false);
        let mut words = vec![
            enc_tbz(false, 0, 0, 8), // 0: hop over b at 4 -> lands on 8
            enc_b(0),                // 4: b far_end (part of hop, MUST stay)
            enc_b(0),                // 8: b L_run (chainable!)
            RET,                     // 12: intervening run
            mov1,                    // 16: L_run
            RET,                     // 20
        ];
        words.resize(9000, add_nop);
        let local_tbz_at = (words.len() * 4) as u32;
        words.push(enc_tbz(false, 1, 0, 0));
        words.push(add_nop);
        let far_end = (words.len() * 4) as u32;
        words.push(RET);

        let mut ec = EmitCtx {
            code: words_to_bytes(&words),
            label_off: vec![0, 16, far_end],
            forward: vec![0, 1, 2],
            fixups: vec![
                Fixup { at: 4, label: 2, kind: FixKind::B26, src: 0, src_block: NONE },
                Fixup { at: 8, label: 1, kind: FixKind::B26, src: 1, src_block: NONE },
                Fixup { at: local_tbz_at, label: 2, kind: FixKind::B14, src: 2, src_block: NONE },
            ],
            ..Default::default()
        };
        let mut state = Vec::new();
        // `chain_runs` must succeed on this >32 KiB function, remove `b L_run` at 8,
        // move `L_run` right after the hop, and keep `tbz +8; b far_end` intact!
        let removed = chain_runs(&mut ec, &mut state);
        assert_eq!(removed, 4);
        assert_eq!(word_at(&ec.code, 0), Some(enc_tbz(false, 0, 0, 8)));
        assert_eq!(word_at(&ec.code, 4), Some(enc_b(0)));
        // Fallthrough target of the hop (offset 8) is now `mov1` (`L_run`).
        assert_eq!(word_at(&ec.code, 8), Some(mov1));
        assert_eq!(word_at(&ec.code, 12), Some(RET));
        // The hop's `b` fixup is still live at offset 4.
        assert!(matches!(ec.fixups[0].kind, FixKind::B26) && ec.fixups[0].at == 4);
        assert!(matches!(ec.fixups[1].kind, FixKind::Gone));
    }

    #[test]
    fn darwin_16k_vs_linux_4k_stack_probe_prologues() {
        let ir = |size: u32| {
            format!(
                "decl @sink(i64) import\nfunc @f() -> i64 export {{\n  ss0 = slot {size} align 16\nblock0:\n  p = stack_addr ss0\n  call @sink(p)\n  v = load.i64 p\n  return v\n}}\n"
            )
        };
        let compile = |size: u32, triple: &str, probe_stack_4k: bool| -> Vec<u32> {
            let mut m = forge_ir::parse::parse_module(&ir(size)).unwrap();
            m.decls.probe_stack_4k = probe_stack_4k;
            let isa = crate::isa(forge_codegen::Triple::parse(triple).unwrap());
            let (_, f) = m.defined_funcs().next().unwrap();
            let cf = isa.compile_function(&m.decls, f, &mut forge_codegen::CodegenContext::default()).unwrap();
            cf.code.as_chunks::<4>().0.iter().copied().map(u32::from_le_bytes).collect()
        };
        let compile_words = |size, triple| compile(size, triple, false);
        let sub_4k = enc_alu_imm12(AluOp::Sub, Size::X, 31, 31, 1, true);
        let sub_12k = enc_alu_imm12(AluOp::Sub, Size::X, 31, 31, 3, true);
        let sub_16k = enc_alu_imm12(AluOp::Sub, Size::X, 31, 31, 4, true);
        let sub_256 = enc_alu_imm12(AluOp::Sub, Size::X, 31, 31, 256, false);

        // 12 KiB frame: Darwin uses one `sub sp, sp, #3, lsl #12` + 1 probe;
        // Linux uses three 4 KiB probes.
        let darwin_12k = compile_words(12288, "aarch64-apple-darwin");
        assert!(darwin_12k.contains(&sub_12k), "{darwin_12k:08x?}");
        assert!(!darwin_12k.contains(&sub_4k), "{darwin_12k:08x?}");
        assert_eq!(darwin_12k.iter().filter(|&&w| w == STR_XZR_SP).count(), 1);

        let blood = compile(12288, "aarch64-apple-darwin", true);
        assert_eq!(blood.iter().filter(|&&w| w == sub_4k).count(), 3);
        assert_eq!(blood.iter().filter(|&&w| w == STR_XZR_SP).count(), 3);

        let linux_12k = compile_words(12288, "aarch64-unknown-linux-gnu");
        assert_eq!(linux_12k.iter().filter(|&&w| w == sub_4k).count(), 3);
        assert_eq!(linux_12k.iter().filter(|&&w| w == STR_XZR_SP).count(), 3);

        // Android keeps Linux's 4 KiB probes: 16 KiB-page devices (Android
        // 15+) stay safe because probing more often than the guard page is
        // conservative; Darwin's 16 KiB interval must not leak in.
        let android_12k = compile_words(12288, "aarch64-linux-android");
        assert_eq!(android_12k.iter().filter(|&&w| w == sub_4k).count(), 3);
        assert_eq!(android_12k.iter().filter(|&&w| w == STR_XZR_SP).count(), 3);

        // Armv8.0 iOS device targets keep 4 KiB probes (A7/A8 have 4 KiB pages).
        let ios_12k = compile_words(12288, "aarch64-apple-ios");
        assert_eq!(ios_12k.iter().filter(|&&w| w == sub_4k).count(), 3);
        assert_eq!(ios_12k.iter().filter(|&&w| w == STR_XZR_SP).count(), 3);

        // 12 KiB + 256 B residual on Darwin: split into `sub #3, lsl #12` + `sub #256` + 1 probe.
        let darwin_12k_256 = compile_words(12288 + 256, "aarch64-apple-darwin");
        assert!(darwin_12k_256.contains(&sub_12k), "{darwin_12k_256:08x?}");
        assert!(darwin_12k_256.contains(&sub_256), "{darwin_12k_256:08x?}");
        assert_eq!(darwin_12k_256.iter().filter(|&&w| w == STR_XZR_SP).count(), 1);

        // 32 KiB frame on Darwin: two 16 KiB probes (`sub sp, sp, #4, lsl #12`).
        let darwin_32k = compile_words(32768, "aarch64-apple-darwin");
        assert_eq!(darwin_32k.iter().filter(|&&w| w == sub_16k).count(), 2);
        assert_eq!(darwin_32k.iter().filter(|&&w| w == STR_XZR_SP).count(), 2);
    }

    #[test]
    fn add_imm_and_stack_addr_remat_avoid_spill_slots() {
        use forge_codegen::PRegSet;
        // Tiny register env: 2 caller-saved (x0, x1) and 2 callee-saved (x19, x20).
        // `base` and `other` fill both callee-saved regs across the call;
        // `sa` (StackAddr) and `derived` (AddImm base, 24) must spill and
        // rematerialize via Loc::Remat and Loc::RematBase with 0 spill slots.
        let mut callee_saved = PRegSet::EMPTY;
        for r in 19..=28 {
            callee_saved = callee_saved.with(x(r));
        }
        for r in 8..=15 {
            callee_saved = callee_saved.with(v(r));
        }
        let env = RegEnv {
            allocatable: [vec![x(0), x(1), x(19), x(20)], vec![v(0)]],
            callee_saved,
            partially_saved: PRegSet::EMPTY,
            vector_units: 2,
        };
        let mut lc = LowerCtx::default();
        let mk_vreg = |lc: &mut LowerCtx| {
            let v = forge_codegen::VReg(lc.vreg_class.len() as u32);
            lc.vreg_class.push(RegClass::Int);
            Reg::vreg(v)
        };
        let base = mk_vreg(&mut lc);
        let other = mk_vreg(&mut lc);
        let sa = mk_vreg(&mut lc);
        let derived = mk_vreg(&mut lc);
        let sum1 = mk_vreg(&mut lc);
        let sum2 = mk_vreg(&mut lc);
        let sum3 = mk_vreg(&mut lc);
        let call_clob = PRegSet::EMPTY.with(x(0)).with(x(1));
        let ci = lc.call_infos.len() as u32;
        lc.call_infos.push(CallInfo { uses: PRegSet::EMPTY, defs: PRegSet::EMPTY, clobbers: call_clob });
        let ret_ci = lc.call_infos.len() as u32;
        lc.call_infos.push(CallInfo {
            uses: PRegSet::EMPTY.with(x(0)),
            defs: PRegSet::EMPTY,
            clobbers: PRegSet::EMPTY,
        });
        lc.insts = vec![
            MInst::Mov { rd: base, rm: Reg::preg(x(0)) },
            MInst::Mov { rd: other, rm: Reg::preg(x(1)) },
            MInst::StackAddr { rd: sa, slot: 0, off: 8 },
            MInst::AluRRImm12 { op: AluOp::Add, sz: Size::X, rd: derived, rn: base, imm: 24, lsl12: false },
            MInst::Call { target: RelocTarget::Func(forge_ir::FuncId(0)), info: ci },
            MInst::AluRRR { op: AluOp::Add, sz: Size::X, rd: sum1, rn: derived, rm: base },
            MInst::AluRRR { op: AluOp::Add, sz: Size::X, rd: sum2, rn: sum1, rm: sa },
            MInst::AluRRR { op: AluOp::Add, sz: Size::X, rd: sum3, rn: sum2, rm: other },
            MInst::Mov { rd: Reg::preg(x(0)), rm: sum3 },
            MInst::Ret { info: ret_ci },
        ];
        lc.mblocks.push(crate::lower::MBlock {
            id: 0,
            start: 0,
            end: lc.insts.len() as u32,
            params: (0, 0),
            args: (0, 0),
        });
        lc.num_mblock_ids = 1;
        lc.emit_seq = vec![0];
        lc.has_calls = true;
        let mut f = Function::new("remat_aarch64", forge_ir::Signature::new(&[forge_ir::Type::I64, forge_ir::Type::I64], &[forge_ir::Type::I64]));
        f.create_stack_slot(32, 8);
        let decls = forge_ir::ModuleDecls::default();
        let mut ec = EmitCtx::default();
        let compiled = finish(&mut lc, &mut ec, &env, &f, &decls).unwrap();
        assert_eq!(ec.ra_out.num_spill_slots, 0, "expected 0 spill slots, edits={:?}", ec.ra_out.edits);
        assert!(
            ec.ra_out.edits.iter().any(|e| matches!(e.from, Loc::Remat(_))),
            "expected StackAddr Loc::Remat edit: {:?}",
            ec.ra_out.edits
        );
        assert!(
            ec.ra_out.edits.iter().any(|e| matches!(e.from, Loc::RematBase(_, Some(_)))),
            "expected AddImm Loc::RematBase edit: {:?}",
            ec.ra_out.edits
        );
        let words: Vec<u32> = compiled.code.as_chunks::<4>().0.iter().copied().map(u32::from_le_bytes).collect();
        // Verify exactly ONE `add x?, x?, #24` was emitted (the rematerialization
        // after the call; the dead original definition before the call is elided).
        assert!(
            ec.ra_out.dead_remat_defs.iter().any(|&(v, _)| v == derived.as_vreg().unwrap().0),
            "expected dead_remat_defs to contain `derived`: {:?}",
            ec.ra_out.dead_remat_defs
        );
        let add24_count = words.iter().filter(|&&w| (w & 0xFFC0_0000) == 0x9100_0000 && ((w >> 10) & 0xfff) == 24).count();
        assert_eq!(add24_count, 1, "expected exactly 1 `add x?, x?, #24` (no dead original def): {words:08x?}");
    }

    #[test]
    fn disjoint_local_slots_shrink_aarch64_frame() {
        let mut f = Function::new("slot_color_a64", forge_ir::Signature::new(&[], &[forge_ir::Type::I64]));
        let s0 = f.create_stack_slot(64, 8);
        let s1 = f.create_stack_slot(64, 8);
        let mut ssa = forge_ir::builder::SsaState::default();
        let mut b = forge_ir::builder::FunctionBuilder::new(&mut f, &mut ssa);
        let entry = b.create_block();
        b.switch_to_block(entry);
        let p0 = b.stack_addr(s0, 0);
        let c1 = b.iconst(forge_ir::Type::I64, 1);
        b.store(forge_ir::MemFlags::trusted(), c1, p0, 0);
        let v0 = b.load(forge_ir::Type::I64, forge_ir::MemFlags::trusted(), p0, 0);
        let p1 = b.stack_addr(s1, 0);
        let c2 = b.iconst(forge_ir::Type::I64, 2);
        b.store(forge_ir::MemFlags::trusted(), c2, p1, 0);
        let v1 = b.load(forge_ir::Type::I64, forge_ir::MemFlags::trusted(), p1, 0);
        let sum = b.iadd(v0, v1);
        b.ret(&[sum]);

        let lc = LowerCtx::default();
        let mut ec = EmitCtx::default();
        let decls = forge_ir::ModuleDecls::default();
        let fr = layout_frame(&lc, &mut ec, &f, &decls).unwrap();
        assert_eq!(ec.slot_off[0], ec.slot_off[1]);
        assert_eq!(fr.locals, 64);
    }
}

#[cfg(test)]
mod peephole_pairing_tests {
    use super::*;
    use forge_codegen::{PRegSet, VReg};

    fn vr(id: u32) -> Reg {
        Reg::vreg(VReg(id))
    }

    fn make_frame() -> Frame {
        Frame {
            ms: false,
            probe_page: 16384,
            varargs_home: 0,
            stack_in: 0,
            tail_home: 0,
            tail_args: smallvec::SmallVec::new(),
            context: None,
            needs_frame: true,
            pairs: smallvec::SmallVec::new(),
            cs_size: 0,
            locals: 128,
            realign: 0,
            spill_base: 0,
        }
    }

    #[test]
    fn reuse_branch_compare_fuses_both_arms_and_respects_pressure() {
        // Both successors compute `sub %dst, %0, #1` after `cmp %0, #1; b.hi`:
        // should rewrite `cmp` into `subs %res, %0, #1` and replace both `sub`s with `mov`.
        let mut lc = LowerCtx::default();
        lc.call_infos.push(CallInfo { uses: PRegSet::EMPTY, defs: PRegSet::EMPTY, clobbers: PRegSet::EMPTY });
        lc.vreg_class = vec![RegClass::Int; 3];
        lc.num_mblock_ids = 3;
        lc.insts = vec![
            MInst::AluRRImm12 { op: AluOp::Subs, sz: Size::X, rd: zr(), rn: vr(0), imm: 1, lsl12: false },
            MInst::CondBr { kind: CondBrKind::Cond(Cond::Hi), taken: 1, not_taken: 2 },
            MInst::AluRRImm12 { op: AluOp::Sub, sz: Size::X, rd: vr(1), rn: vr(0), imm: 1, lsl12: false },
            MInst::Ret { info: 0 },
            MInst::AluRRImm12 { op: AluOp::Sub, sz: Size::X, rd: vr(2), rn: vr(0), imm: 1, lsl12: false },
            MInst::Ret { info: 0 },
        ];
        lc.mblocks = vec![
            crate::lower::MBlock { id: 0, start: 0, end: 2, params: (0, 0), args: (0, 0) },
            crate::lower::MBlock { id: 1, start: 2, end: 4, params: (0, 0), args: (0, 0) },
            crate::lower::MBlock { id: 2, start: 4, end: 6, params: (0, 0), args: (0, 0) },
        ];
        let mut uses = vec![3, 0, 0];
        reuse_branch_compare(&mut lc, &mut uses);
        assert!(matches!(lc.insts[0], MInst::AluRRImm12 { op: AluOp::Subs, rd, .. } if rd == vr(3)));
        assert_eq!(lc.insts[2], MInst::Mov { rd: vr(1), rm: vr(3) });
        assert_eq!(lc.insts[4], MInst::Mov { rd: vr(2), rm: vr(3) });
        assert_eq!(uses[0], 1);
        assert_eq!(uses[3], 2);

        // Single successor match when `%0` has another use: must NOT fire (keeps register pressure).
        let mut lc2 = LowerCtx::default();
        lc2.call_infos.push(CallInfo { uses: PRegSet::EMPTY, defs: PRegSet::EMPTY, clobbers: PRegSet::EMPTY });
        lc2.vreg_class = vec![RegClass::Int; 3];
        lc2.num_mblock_ids = 3;
        lc2.insts = vec![
            MInst::AluRRImm12 { op: AluOp::Subs, sz: Size::X, rd: zr(), rn: vr(0), imm: 1, lsl12: false },
            MInst::CondBr { kind: CondBrKind::Cond(Cond::Hi), taken: 1, not_taken: 2 },
            MInst::AluRRImm12 { op: AluOp::Sub, sz: Size::X, rd: vr(1), rn: vr(0), imm: 1, lsl12: false },
            MInst::Ret { info: 0 },
            MInst::AluRRImm12 { op: AluOp::Add, sz: Size::X, rd: vr(2), rn: vr(0), imm: 5, lsl12: false },
            MInst::Ret { info: 0 },
        ];
        lc2.mblocks = lc.mblocks.clone();
        let mut uses2 = vec![3, 0, 0];
        reuse_branch_compare(&mut lc2, &mut uses2);
        assert!(matches!(lc2.insts[0], MInst::AluRRImm12 { rd, .. } if rd == zr()));

        // Shared 2-instruction test block (preds >= 2, e.g. loop header): must NOT fire so
        // `copyable_test` can duplicate the compare into incoming jumps.
        let mut lc3 = LowerCtx::default();
        lc3.call_infos.push(CallInfo { uses: PRegSet::EMPTY, defs: PRegSet::EMPTY, clobbers: PRegSet::EMPTY });
        lc3.vreg_class = vec![RegClass::Int; 3];
        lc3.num_mblock_ids = 3;
        lc3.insts = vec![
            MInst::AluRRImm12 { op: AluOp::Subs, sz: Size::X, rd: zr(), rn: vr(0), imm: 1, lsl12: false },
            MInst::CondBr { kind: CondBrKind::Cond(Cond::Hi), taken: 1, not_taken: 2 },
            MInst::AluRRImm12 { op: AluOp::Sub, sz: Size::X, rd: vr(1), rn: vr(0), imm: 1, lsl12: false },
            MInst::Jump { target: 0 }, // back-edge gives block 0 preds == 2
            MInst::Ret { info: 0 },
        ];
        lc3.mblocks = vec![
            crate::lower::MBlock { id: 0, start: 0, end: 2, params: (0, 0), args: (0, 0) },
            crate::lower::MBlock { id: 1, start: 2, end: 4, params: (0, 0), args: (0, 0) },
            crate::lower::MBlock { id: 2, start: 4, end: 5, params: (0, 0), args: (0, 0) },
        ];
        let mut uses3 = vec![2, 0, 0];
        reuse_branch_compare(&mut lc3, &mut uses3);
        assert!(matches!(lc3.insts[0], MInst::AluRRImm12 { rd, .. } if rd == zr()));
    }

    #[test]
    fn fold_lsr_pow2_cmp_eliminates_single_use_shift_only() {
        let mut lc = LowerCtx::default();
        lc.vreg_class = vec![RegClass::Int; 2];
        lc.num_mblock_ids = 3;
        lc.insts = vec![
            MInst::Bfm { signed: false, sz: Size::X, rd: vr(1), rn: vr(0), immr: 7, imms: 63 },
            MInst::AluRRImm12 { op: AluOp::Subs, sz: Size::X, rd: zr(), rn: vr(1), imm: 128, lsl12: false },
            MInst::CondBr { kind: CondBrKind::Cond(Cond::Lo), taken: 1, not_taken: 2 },
        ];
        lc.mblocks = vec![crate::lower::MBlock { id: 0, start: 0, end: 3, params: (0, 0), args: (0, 0) }];

        // Multi-use shift: must NOT fire (keeps `cmp`+`b.lo` macro-fused).
        assert!(!fold_lsr_pow2_cmp(&mut lc, &mut vec![1, 2]));
        assert!(matches!(lc.insts[1], MInst::AluRRImm12 { op: AluOp::Subs, .. }));

        // In a loop, test the unshifted value and keep the live shift.
        lc.order.push(forge_ir::Block(0));
        lc.loop_of.push(0);
        let mut uses = vec![1, 3];
        let saved = lc.insts.clone();
        assert!(!fold_lsr_pow2_cmp(&mut lc, &mut uses));
        assert_eq!(uses, [2, 2, 1]);
        assert_eq!(lc.insts[1], saved[0]);
        assert!(matches!(lc.insts[0], MInst::Bfm { rn, immr: 14, .. } if rn == vr(0)));
        assert!(matches!(lc.insts[2], MInst::CondBr { kind: CondBrKind::Zero(r, Size::X), .. } if r == vr(2)));
        lc.insts = saved;
        lc.vreg_class.pop();

        // Single-use shift: rewrites to `tst %0, #~0x3fff; b.eq` so `machine_dce` drops `lsr`.
        assert!(fold_lsr_pow2_cmp(&mut lc, &mut vec![1, 1]));
        assert_eq!(
            lc.insts[1],
            MInst::AluRRImmLogic {
                op: AluOp::Ands,
                sz: Size::X,
                rd: zr(),
                rn: vr(0),
                bits: logical_imm(!0x3fffu64, 64).unwrap(),
            }
        );
        assert_eq!(lc.insts[2], MInst::CondBr { kind: CondBrKind::Cond(Cond::Eq), taken: 1, not_taken: 2 });
    }

    #[test]
    fn loop_shift_test_respects_width_and_unsigned_condition() {
        let mut lc = LowerCtx::default();
        lc.order.push(forge_ir::Block(0));
        lc.loop_of.push(0);
        lc.vreg_class = vec![RegClass::Int; 2];
        lc.mblocks = vec![crate::lower::MBlock { id: 0, start: 0, end: 3, params: (0, 0), args: (0, 0) }];
        let shift = |immr| MInst::Bfm { signed: false, sz: Size::W, rd: vr(1), rn: vr(0), immr, imms: 31 };
        lc.insts = vec![
            shift(20),
            MInst::AluRRImm12 { op: AluOp::Subs, sz: Size::W, rd: zr(), rn: vr(1), imm: 1, lsl12: true },
            MInst::CondBr { kind: CondBrKind::Cond(Cond::Hs), taken: 1, not_taken: 2 },
        ];
        let mut uses = vec![1, 2];
        let saved = lc.insts.clone();
        assert!(!fold_lsr_pow2_cmp(&mut lc, &mut uses));
        assert_eq!(lc.insts, saved);
        lc.insts[0] = shift(19);
        lc.inst_locs = vec![1, 2, 3];
        assert!(!fold_lsr_pow2_cmp(&mut lc, &mut uses));
        assert_eq!(lc.inst_locs, [2, 1, 3]);
        assert_eq!(lc.insts[1], shift(19));
        assert!(matches!(lc.insts[0], MInst::Bfm { immr: 31, .. }));
        assert!(matches!(lc.insts[2], MInst::CondBr { kind: CondBrKind::NotZero(r, Size::W), .. } if r == vr(2)));
    }

    #[test]
    fn reload_waits_for_the_previous_register_use_barriers_and_other_edits() {
        let mut lc = LowerCtx::default();
        lc.mblocks = vec![crate::lower::MBlock { id: 0, start: 0, end: 5, params: (0, 0), args: (0, 0) }];
        let add = |rn| MInst::AluRRImm12 { op: AluOp::Add, sz: Size::X, rd: xr(1), rn: xr(rn), imm: 1, lsl12: false };
        lc.insts = vec![add(1), add(2), add(1), add(1), add(2)];
        let reload = Edit { gap: 4, from: Loc::Stack(0), to: Loc::Reg(x(2)), class: RegClass::Int };
        let mut a = [reload];
        hoist_spill_reloads(&lc, &mut a);
        assert_eq!(a[0].gap, 2);
        let mut b = [Edit { gap: 3, from: Loc::Reg(x(4)), to: Loc::Stack(0), class: RegClass::Int }, reload];
        hoist_spill_reloads(&lc, &mut b);
        assert_eq!(b[1].gap, 3);
        let mut c = [reload, Edit { from: Loc::Stack(1), to: Loc::Reg(x(3)), ..reload }];
        hoist_spill_reloads(&lc, &mut c);
        assert_eq!([c[0].gap, c[1].gap], [4, 4]);
        lc.insts[3] = MInst::CompilerBarrier;
        let mut d = [reload];
        hoist_spill_reloads(&lc, &mut d);
        assert_eq!(d[0].gap, 4);
    }

    #[test]
    fn sink_spill_stores_pairs_matching_ldp_reloads_only_and_blocks_on_clobber() {
        let fr = make_frame();
        let mut lc = LowerCtx::default();
        lc.call_infos.push(CallInfo { uses: PRegSet::EMPTY, defs: PRegSet::EMPTY, clobbers: PRegSet::EMPTY });
        lc.mblocks = vec![crate::lower::MBlock { id: 0, start: 0, end: 4, params: (0, 0), args: (0, 0) }];
        lc.insts = vec![
            MInst::AluRRImm12 { op: AluOp::Add, sz: Size::X, rd: xr(3), rn: xr(3), imm: 1, lsl12: false },
            MInst::AluRRImm12 { op: AluOp::Add, sz: Size::X, rd: xr(4), rn: xr(4), imm: 1, lsl12: false },
            MInst::AluRRImm12 { op: AluOp::Add, sz: Size::X, rd: xr(5), rn: xr(5), imm: 1, lsl12: false },
            MInst::Ret { info: 0 },
        ];
        // Without a matching paired reload of (slot 2, slot 3), stores stay unpaired.
        let mut edits_no_ldp = vec![
            Edit { gap: 0, from: Loc::Reg(x(1)), to: Loc::Stack(2), class: RegClass::Int },
            Edit { gap: 2, from: Loc::Reg(x(2)), to: Loc::Stack(3), class: RegClass::Int },
            Edit { gap: 3, from: Loc::Stack(2), to: Loc::Reg(x(6)), class: RegClass::Int },
        ];
        sink_spill_stores_for_pairing(&lc, &fr, &mut edits_no_ldp);
        assert_eq!(edits_no_ldp[0].gap, 0);
        assert_eq!(edits_no_ldp[1].gap, 2);

        // With a matching paired reload (slot 2, slot 3) at gap 3, slot 2 sinks to gap 2.
        let mut edits = vec![
            Edit { gap: 0, from: Loc::Reg(x(1)), to: Loc::Stack(2), class: RegClass::Int },
            Edit { gap: 2, from: Loc::Reg(x(2)), to: Loc::Stack(3), class: RegClass::Int },
            Edit { gap: 3, from: Loc::Stack(2), to: Loc::Reg(x(6)), class: RegClass::Int },
            Edit { gap: 3, from: Loc::Stack(3), to: Loc::Reg(x(7)), class: RegClass::Int },
        ];
        sink_spill_stores_for_pairing(&lc, &fr, &mut edits);
        assert_eq!(edits[0].gap, 2);
        assert_eq!(edits[1].gap, 2);

        // If instruction 1 writes x1, sinking must NOT happen even with a matching `ldp`.
        lc.insts[1] = MInst::AluRRImm12 { op: AluOp::Add, sz: Size::X, rd: xr(1), rn: xr(1), imm: 1, lsl12: false };
        let mut edits2 = vec![
            Edit { gap: 0, from: Loc::Reg(x(1)), to: Loc::Stack(2), class: RegClass::Int },
            Edit { gap: 2, from: Loc::Reg(x(2)), to: Loc::Stack(3), class: RegClass::Int },
            Edit { gap: 3, from: Loc::Stack(2), to: Loc::Reg(x(6)), class: RegClass::Int },
            Edit { gap: 3, from: Loc::Stack(3), to: Loc::Reg(x(7)), class: RegClass::Int },
        ];
        sink_spill_stores_for_pairing(&lc, &fr, &mut edits2);
        assert_eq!(edits2[0].gap, 0);
        assert_eq!(edits2[1].gap, 2);

        // Multi-cycle integer divider (`udiv`/`sdiv`) also blocks sinking.
        lc.insts[1] = MInst::AluRRR { op: AluOp::Udiv, sz: Size::X, rd: xr(4), rn: xr(4), rm: xr(5) };
        let mut edits3 = vec![
            Edit { gap: 0, from: Loc::Reg(x(1)), to: Loc::Stack(2), class: RegClass::Int },
            Edit { gap: 2, from: Loc::Reg(x(2)), to: Loc::Stack(3), class: RegClass::Int },
            Edit { gap: 3, from: Loc::Stack(2), to: Loc::Reg(x(6)), class: RegClass::Int },
            Edit { gap: 3, from: Loc::Stack(3), to: Loc::Reg(x(7)), class: RegClass::Int },
        ];
        sink_spill_stores_for_pairing(&lc, &fr, &mut edits3);
        assert_eq!(edits3[0].gap, 0);
        assert_eq!(edits3[1].gap, 2);
    }

    #[test]
    fn sink_zero_offset_load_enables_parallel_post_index_writeback() {
        let mut lc = LowerCtx::default();
        lc.call_infos.push(CallInfo { uses: PRegSet::EMPTY, defs: PRegSet::EMPTY, clobbers: PRegSet::EMPTY });
        lc.mblocks = vec![crate::lower::MBlock { id: 0, start: 0, end: 6, params: (0, 0), args: (0, 0) }];
        lc.insts = vec![
            MInst::Load { op: LoadOp::U8, rd: xr(4), mem: AMode::RegOff { rn: xr(12), off: 0 } },
            MInst::Load { op: LoadOp::U8, rd: xr(3), mem: AMode::RegOff { rn: xr(12), off: 1 } },
            MInst::Load { op: LoadOp::U8, rd: xr(2), mem: AMode::RegOff { rn: xr(12), off: 2 } },
            MInst::Load { op: LoadOp::U8, rd: xr(1), mem: AMode::RegOff { rn: xr(12), off: 3 } },
            MInst::AluRRImm12 { op: AluOp::Add, sz: Size::X, rd: xr(12), rn: xr(12), imm: 4, lsl12: false },
            MInst::Ret { info: 0 },
        ];
        sink_zero_offset_load_for_writeback(&mut lc, &[]);
        // Offset-0 load rotated to index 3; `writeback_at` at index 3 absorbs index 4 (`add x12, #4`).
        assert_eq!(lc.insts[3], MInst::Load { op: LoadOp::U8, rd: xr(4), mem: AMode::RegOff { rn: xr(12), off: 0 } });
        let wb = writeback_at(&lc, &[], 0, 3, 6, true);
        assert_eq!(wb, Some((4, enc_ldst_simm9(ldst_base_load(LoadOp::U8), 4, 12, 4) | 0x400, false)));
    }

    #[test]
    fn eval_bfm_const_handles_ubfx_sbfx_and_shifts() {
        // ubfx w, #8, #8 on 0x1234 -> 0x12
        assert_eq!(eval_bfm_const(false, Size::W, 0x1234, 8, 15), Some(0x12));
        // sbfx w, #0, #8 on 0x80 -> 0xffff_ff80
        assert_eq!(eval_bfm_const(true, Size::W, 0x80, 0, 7), Some(0xffff_ff80));
        // sbfx x, #0, #8 on 0x80 -> -128i64 as u64
        assert_eq!(eval_bfm_const(true, Size::X, 0x80, 0, 7), Some((-128i64) as u64));
        // lsl x, #4 (immr = 60, imms = 59) on 0x12 -> 0x120
        assert_eq!(eval_bfm_const(false, Size::X, 0x12, 60, 59), Some(0x120));
    }

    #[test]
    fn reorder_gap_edits_pairs_non_adjacent_and_respects_conflicts_and_q128_rules() {
        let fr = make_frame();
        // Non-adjacent int reloads of slots 0 and 1 separated by an independent reload of slot 4.
        let mut edits = vec![
            Edit { gap: 1, from: Loc::Stack(0), to: Loc::Reg(x(1)), class: RegClass::Int },
            Edit { gap: 1, from: Loc::Stack(4), to: Loc::Reg(x(3)), class: RegClass::Int },
            Edit { gap: 1, from: Loc::Stack(1), to: Loc::Reg(x(2)), class: RegClass::Int },
        ];
        reorder_gap_edits_for_pairing(&mut edits, &fr);
        assert_eq!(edits[0].from, Loc::Stack(0));
        assert_eq!(edits[1].from, Loc::Stack(1));
        assert_eq!(edits[2].from, Loc::Stack(4));

        // Conflicting intervening edit writing slot 1 must block reordering.
        let mut conflict = vec![
            Edit { gap: 1, from: Loc::Stack(0), to: Loc::Reg(x(1)), class: RegClass::Int },
            Edit { gap: 1, from: Loc::Reg(x(5)), to: Loc::Stack(1), class: RegClass::Int },
            Edit { gap: 1, from: Loc::Stack(1), to: Loc::Reg(x(2)), class: RegClass::Int },
        ];
        reorder_gap_edits_for_pairing(&mut conflict, &fr);
        assert_eq!(conflict[1].to, Loc::Stack(1));

        // Q128 vector reloads pair (slots 0 and 2), while Q128 vector stores stay unpaired.
        let mut vec_reloads = vec![
            Edit { gap: 2, from: Loc::Stack(0), to: Loc::Reg(v(1)), class: RegClass::Vector },
            Edit { gap: 2, from: Loc::Stack(4), to: Loc::Reg(v(3)), class: RegClass::Vector },
            Edit { gap: 2, from: Loc::Stack(2), to: Loc::Reg(v(2)), class: RegClass::Vector },
        ];
        reorder_gap_edits_for_pairing(&mut vec_reloads, &fr);
        assert_eq!(vec_reloads[0].from, Loc::Stack(0));
        assert_eq!(vec_reloads[1].from, Loc::Stack(2));

        assert!(!edits_pair_compatible(
            &Edit { gap: 2, from: Loc::Reg(v(1)), to: Loc::Stack(0), class: RegClass::Vector },
            &Edit { gap: 2, from: Loc::Reg(v(2)), to: Loc::Stack(2), class: RegClass::Vector },
            &fr,
        ));
    }

    #[test]
    fn fold_result_copies_handles_fp_vector_and_load_pair() {
        let mut lc = LowerCtx::default();
        lc.call_infos.push(CallInfo { uses: PRegSet::EMPTY, defs: PRegSet::EMPTY, clobbers: PRegSet::EMPTY });
        lc.mblocks = vec![crate::lower::MBlock { id: 0, start: 0, end: 3, params: (0, 0), args: (0, 0) }];
        lc.insts = vec![
            MInst::FpuRR { op: FpuOp1::Neg, sz: FSize::D, rd: Reg::preg(v(5)), rn: Reg::preg(v(1)) },
            MInst::LoadPair { op: LoadOp::X64, rd1: xr(4), rd2: xr(5), mem: AMode::RegOff { rn: xr(0), off: 0 } },
            MInst::Ret { info: 0 },
        ];
        let mut edits = vec![
            Edit { gap: 1, from: Loc::Reg(v(5)), to: Loc::Reg(v(0)), class: RegClass::Float },
            Edit { gap: 2, from: Loc::Reg(x(4)), to: Loc::Reg(x(1)), class: RegClass::Int },
        ];
        fold_result_copies(&mut lc, &mut edits);
        assert!(edits.is_empty(), "expected both FP and LoadPair result copies to fold: {edits:?}");
        assert_eq!(lc.insts[0], MInst::FpuRR { op: FpuOp1::Neg, sz: FSize::D, rd: Reg::preg(v(0)), rn: Reg::preg(v(1)) });
        assert_eq!(
            lc.insts[1],
            MInst::LoadPair { op: LoadOp::X64, rd1: xr(1), rd2: xr(5), mem: AMode::RegOff { rn: xr(0), off: 0 } }
        );
    }

    #[test]
    fn fast_store_pairs_respect_source_locations() {
        use forge_codegen::{CodegenContext, TargetIsa, Triple};
        let m = forge_ir::parse::parse_module(r#"
func @write(i64, i64, i64) export {
block0(p: i64, a: i64, b: i64):
  store a, p
  store b, p+8
  return
}
"#).unwrap();
        let isa = crate::Aarch64Isa::new(Triple::parse("aarch64-apple-darwin").unwrap());
        let mut ctx = CodegenContext::new();
        ctx.fast = true;
        let cf = isa.compile_function(&m.decls, m.bodies[0].as_ref().unwrap(), &mut ctx).unwrap();
        let words: Vec<_> = cf.code.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect();
        assert!(words.contains(&enc_pair(false, false, 3, 2, 1, 2, 0, 0)), "{words:#x?}");

        let stores = [0, 1].map(|i| enc_ldst_uimm(ldst_base_store(StoreOp::X64), i + 1, 0, i));
        for (next_row, removed) in [(4, 0), (8, 4)] {
            let mut ec = EmitCtx { lines: vec![(0, 1), (next_row, 2)], ..Default::default() };
            for w in [stores[0], stores[1], RET] {
                ec.code.extend_from_slice(&w.to_le_bytes());
            }
            let bytes = pair_adjacent_ldst(&mut ec, &mut Vec::new(), &mut Vec::new(), true);
            assert_eq!(bytes, removed);
            assert_eq!(ec.lines, [(0, 1), (4, 2)]);
        }
    }

    #[test]
    fn pair_adjacent_ldst_pairs_safe_and_guards_q128_store_barrier_base_clobber_and_stlf() {
        let run = |words: &[u32], has_barrier: bool| -> Vec<u32> {
            let mut ec = EmitCtx { has_barrier, ..Default::default() };
            for &w in words {
                ec.code.extend_from_slice(&w.to_le_bytes());
            }
            let mut merges = Vec::new();
            let mut state = Vec::new();
            pair_adjacent_ldst(&mut ec, &mut merges, &mut state, false);
            ec.code.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect()
        };
        let ldr_x = |rt: u32, rn: u32, off: u32| enc_ldst_uimm(ldst_base_load(LoadOp::X64), rt, rn, off / 8);
        let str_x = |rt: u32, rn: u32, off: u32| enc_ldst_uimm(ldst_base_store(StoreOp::X64), rt, rn, off / 8);
        let ldr_q = |rt: u32, rn: u32, off: u32| enc_ldst_uimm(ldst_base_load(LoadOp::Q128), rt, rn, off / 16);
        let str_q = |rt: u32, rn: u32, off: u32| enc_ldst_uimm(ldst_base_store(StoreOp::Q128), rt, rn, off / 16);

        // Adjacent X loads and X stores pair into ldp/stp.
        let out = run(&[ldr_x(1, 0, 0), ldr_x(2, 0, 8), str_x(1, 3, 16), str_x(2, 3, 24)], false);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0], enc_pair(true, false, 3, 2, 1, 2, 0, 0));
        assert_eq!(out[1], enc_pair(false, false, 3, 2, 1, 2, 3, 16));

        // Q128 loads pair into ldp q, while Q128 stores stay unpaired str q.
        let out_q = run(&[ldr_q(1, 0, 0), ldr_q(2, 0, 16), str_q(1, 3, 0), str_q(2, 3, 16)], false);
        assert_eq!(out_q.len(), 3);
        assert_eq!(out_q[0], enc_pair(true, true, 4, 2, 1, 2, 0, 0));
        assert_eq!(out_q[1], str_q(1, 3, 0));
        assert_eq!(out_q[2], str_q(2, 3, 16));

        // CompilerBarrier disables post-emission pairing.
        let out_bar = run(&[ldr_x(1, 0, 0), ldr_x(2, 0, 8)], true);
        assert_eq!(out_bar.len(), 2);

        // Base-clobbering first load must not pair.
        let out_clob = run(&[ldr_x(0, 0, 0), ldr_x(2, 0, 8)], false);
        assert_eq!(out_clob.len(), 2);

        // Overlapping preceding store to same base blocks ldr+ldr -> ldp (STLF guard).
        let out_stlf = run(&[str_x(5, 0, 0), ldr_x(1, 0, 0), ldr_x(2, 0, 8)], false);
        assert_eq!(out_stlf.len(), 3);
    }

    #[test]
    fn pure_flag_preserving_rd_and_gpr_dead_at_soundness() {
        // uxtb w12, w12 / lsr x10, x10, #8 / and w11, w11, #0xff / add w9, w9, #1 / movz w13, #2
        assert_eq!(pure_flag_preserving_rd(enc_bfm(false, Size::W, 12, 12, 0, 7)), Some(12));
        assert_eq!(pure_flag_preserving_rd(enc_bfm(false, Size::X, 10, 10, 8, 63)), Some(10));
        let imm_ff = logical_imm(0xff, 32).unwrap();
        assert_eq!(pure_flag_preserving_rd(enc_logic_imm(AluOp::And, Size::W, 11, 11, imm_ff)), Some(11));
        assert_eq!(pure_flag_preserving_rd(enc_alu_imm12(AluOp::Add, Size::W, 9, 9, 1, false)), Some(9));
        assert_eq!(pure_flag_preserving_rd(enc_movwide(2, Size::W, 13, 2, 0)), Some(13));
        // Reject flag-setting, SP/XZR destination, loads, and branches.
        assert_eq!(pure_flag_preserving_rd(enc_alu_imm12(AluOp::Subs, Size::W, 9, 9, 1, false)), None);
        assert_eq!(pure_flag_preserving_rd(enc_logic_imm(AluOp::Ands, Size::W, 11, 11, imm_ff)), None);
        assert_eq!(pure_flag_preserving_rd(enc_alu_imm12(AluOp::Add, Size::X, 31, 31, 16, false)), None);
        assert_eq!(pure_flag_preserving_rd(enc_ldst_uimm(ldst_base_load(LoadOp::X64), 9, 0, 0)), None);
        assert_eq!(pure_flag_preserving_rd(enc_b(0)), None);

        // gpr_dead_at: overwrite proves dead; read before overwrite rejects;
        // ret proves scratch x9..=x15 dead (and rejects x0 and x19).
        let to_bytes = |ws: &[u32]| -> Vec<u8> { ws.iter().flat_map(|w| w.to_le_bytes()).collect() };
        let ret_only = to_bytes(&[RET]);
        assert!(gpr_dead_at(&ret_only, 0, 12, true, |_| None));
        assert!(!gpr_dead_at(&ret_only, 0, 12, false, |_| None));
        assert!(!gpr_dead_at(&ret_only, 0, 0, true, |_| None));
        assert!(!gpr_dead_at(&ret_only, 0, 19, true, |_| None));

        // Overwriting x0 before ret makes even x0 dead at entry.
        let clobber_x0 = to_bytes(&[enc_movwide(2, Size::X, 0, 7, 0), RET]);
        assert!(gpr_dead_at(&clobber_x0, 0, 0, true, |_| None));

        // Reading x12 before overwriting rejects.
        let read_x12 = to_bytes(&[enc_alu_imm12(AluOp::Add, Size::X, 0, 12, 1, false), RET]);
        assert!(!gpr_dead_at(&read_x12, 0, 12, true, |_| None));

        // movk reads its destination register, so it must reject.
        let movk_x12 = to_bytes(&[enc_movwide(3, Size::X, 12, 1, 1), RET]);
        assert!(!gpr_dead_at(&movk_x12, 0, 12, true, |_| None));

        // bfm reads its destination register, so it must reject.
        let bfm_x12 = to_bytes(&[0x3300_1d4c, RET]);
        assert!(!gpr_dead_at(&bfm_x12, 0, 12, true, |_| None));

        // External call (bl with call reloc) proves scratch x9..=x15 dead,
        // rejects x0/x19, and rejects local bl without call reloc.
        let bl_only = to_bytes(&[0x9400_0000]);
        assert!(gpr_dead_at(&bl_only, 0, 12, true, |p| (p == 0).then_some(NONE)));
        assert!(!gpr_dead_at(&bl_only, 0, 0, true, |p| (p == 0).then_some(NONE)));
        assert!(!gpr_dead_at(&bl_only, 0, 19, true, |p| (p == 0).then_some(NONE)));
        assert!(!gpr_dead_at(&bl_only, 0, 12, true, |_| None));

        // Store reading x12 rejects; load overwriting x12 (with different base) proves dead;
        // PRFM (size=3, opc=2) does not write Rt so must not prove x12 dead.
        let str_x12 = to_bytes(&[enc_ldst_uimm(ldst_base_store(StoreOp::X64), 12, 0, 0), RET]);
        assert!(!gpr_dead_at(&str_x12, 0, 12, true, |_| None));
        let ldr_x12 = to_bytes(&[enc_ldst_uimm(ldst_base_load(LoadOp::X64), 12, 0, 0), RET]);
        assert!(gpr_dead_at(&ldr_x12, 0, 12, true, |_| None));
        let ldr_base_x12 = to_bytes(&[enc_ldst_uimm(ldst_base_load(LoadOp::X64), 12, 12, 0), RET]);
        assert!(!gpr_dead_at(&ldr_base_x12, 0, 12, true, |_| None));
        // prfm #12, [x0] -> size=11, 111, V=0, 01, opc=10, imm12=0, Rn=0, Rt=12 -> 0xf980_000c
        let prfm_x12 = to_bytes(&[0xf980_000c, enc_alu_imm12(AluOp::Add, Size::X, 0, 12, 1, false), RET]);
        assert!(!gpr_dead_at(&prfm_x12, 0, 12, true, |_| None));

        // ldp overwriting x12 proves dead; stp reading x12 rejects.
        // ldp x11, x12, [x0] -> 0xa940_300b; stp x11, x12, [x0] -> 0xa900_300b
        let ldp_x12 = to_bytes(&[0xa940_300b, RET]);
        assert!(gpr_dead_at(&ldp_x12, 0, 12, true, |_| None));
        let stp_x12 = to_bytes(&[0xa900_300b, RET]);
        assert!(!gpr_dead_at(&stp_x12, 0, 12, true, |_| None));
    }

    #[test]
    fn fuse_ccmp_across_uxtb_fuses_dead_reg_and_guards_live_reg() {
        let run_pair = |err_tail: &[u32], rd: u32| -> Vec<u32> {
            let mut ec = EmitCtx::default();
            // 0: cmp w9, #2
            // 4: b.ne err
            // 8: uxtb w{rd}, w10
            // 12: cmp w{rd}, #2
            // 16: b.ne err
            // 20: mov w0, #1
            // 24: ret
            // 28: err_tail...
            let words = [
                enc_alu_imm12(AluOp::Subs, Size::W, 31, 9, 2, false),
                enc_bcond(Cond::Ne, 0),
                enc_bfm(false, Size::W, rd, 10, 0, 7),
                enc_alu_imm12(AluOp::Subs, Size::W, 31, rd, 2, false),
                enc_bcond(Cond::Ne, 0),
                enc_movwide(2, Size::W, 0, 1, 0),
                RET,
            ];
            for &w in &words {
                ec.code.extend_from_slice(&w.to_le_bytes());
            }
            let err_off = ec.code.len() as u32;
            for &w in err_tail {
                ec.code.extend_from_slice(&w.to_le_bytes());
            }
            ec.fixups.push(Fixup { at: 4, label: err_off, kind: FixKind::B19At, src: 0, src_block: NONE });
            ec.fixups.push(Fixup { at: 16, label: err_off, kind: FixKind::B19At, src: 0, src_block: NONE });
            let mut merges = Vec::new();
            let mut state = Vec::new();
            fuse_ccmp(&mut ec, &mut merges, &mut state, true);
            ec.code.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect()
        };

        // Scratch w12 is dead at `err` (which sets w0 = 0 and returns): must fuse!
        let err_dead = [enc_movwide(2, Size::W, 0, 0, 0), RET];
        let fused = run_pair(&err_dead, 12);
        assert_eq!(fused.len(), 8, "first b.ne should be removed, leaving 8 words");
        // Word 2 (after cmp and uxtb) must be ccmp w12, #2, #0, eq.
        assert_eq!(fused[2], enc_ccmp_imm(Size::W, 12, 2, 0, Cond::Eq));

        // If `err` reads w12 (`add w0, w12, #0; ret`), fusion must NOT run.
        let err_live = [enc_alu_imm12(AluOp::Add, Size::W, 0, 12, 0, false), RET];
        let unfused = run_pair(&err_live, 12);
        assert_eq!(unfused.len(), 9, "must not fuse when intervening uxtb clobbers a register live at target");
    }

    #[test]
    fn switch_jump_table_falls_through_guard_and_narrow_tst_folds_shift() {
        use forge_codegen::{CodegenContext, TargetIsa, Triple};
        // Non-exhaustive 6-arm switch inside a loop where arm 0 passes an updated
        // block arg back to the loop header (creating an aux edge trampoline).
        let ir = r#"
func @vm_loop(i64, i64) -> i64 export {
block0(code: i64, n: i64):
  z = iconst.i64 0
  jump block1(z, z)
block1(ip: i64, acc: i64):
  done = icmp uge ip, n
  brif done, block8, block2
block2:
  p = iadd code, ip
  op = load.i8 p
  one = iconst.i64 1
  ip1 = iadd ip, one
  switch op, block8 [0: block1(ip1, acc), 1: block3, 2: block4, 3: block5, 4: block6, 5: block7]
block3:
  a1 = iadd acc, one
  jump block1(ip1, a1)
block4:
  k2 = iconst.i64 2
  a2 = iadd acc, k2
  jump block1(ip1, a2)
block5:
  k3 = iconst.i64 3
  a3 = iadd acc, k3
  jump block1(ip1, a3)
block6:
  k4 = iconst.i64 4
  a4 = iadd acc, k4
  jump block1(ip1, a4)
block7:
  k5 = iconst.i64 5
  a5 = iadd acc, k5
  jump block1(ip1, a5)
block8:
  return acc
}
"#;
        let isa = crate::Aarch64Isa::new(Triple::parse("aarch64-apple-darwin").unwrap());
        let mut ctx = CodegenContext::new();
        let m = forge_ir::parse::parse_module(ir).unwrap();
        let out = isa.compile_function(&m.decls, m.bodies[0].as_ref().unwrap(), &mut ctx).unwrap();
        let words: Vec<u32> = out.code.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect();
        // Find the jump-table `br x16` (0xd61f_0200): 3 words earlier is `adr x16, #16`,
        // and the instruction immediately before `adr x16, #16` must be `b.hi` (not an
        // unconditional `b` jumping over arm 0's edge block).
        let br_idx = words.iter().position(|&w| w == 0xd61f_0200).expect("expected jump-table br x16");
        let adr_idx = br_idx - 3;
        assert_eq!(words[adr_idx], 0x1000_0090, "expected adr x16, #16");
        let before_adr = words[adr_idx - 1];
        assert_ne!(before_adr & 0xfc00_0000, 0x1400_0000, "guard must fall straight through into jump table without unconditional b");
        assert_eq!(before_adr & 0xff00_001f, 0x5400_0008, "expected b.hi guard directly before adr x16, #16");

        // Narrow `trunc.i8(ushr.i64(x, 8)) == 0` should fold into a single `tst x0, #0xff00`
        // without emitting a separate `lsr` or `uxtb`.
        let ir_tst = r#"
func @byte1_zero(i64) -> i64 export {
block0(x: i64):
  k8 = iconst.i64 8
  s = ushr x, k8
  b = trunc.i8 s
  z = iconst.i8 0
  c = icmp eq b, z
  brif c, block1, block2
block1:
  r1 = iconst.i64 1
  return r1
block2:
  r0 = iconst.i64 0
  return r0
}
"#;
        let m2 = forge_ir::parse::parse_module(ir_tst).unwrap();
        let out2 = isa.compile_function(&m2.decls, m2.bodies[0].as_ref().unwrap(), &mut ctx).unwrap();
        let words2: Vec<u32> = out2.code.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect();
        let tst_ff00 = enc_logic_imm(AluOp::Ands, Size::X, 31, 0, logical_imm(0xff00, 64).unwrap());
        assert!(words2.contains(&tst_ff00), "expected fused tst x0, #0xff00 in {words2:#x?}");
        // Must not contain ubfm/lsr on x0.
        assert!(
            !words2.iter().any(|&w| w & 0x7f80_0000 == 0x5300_0000),
            "unexpected ubfm/lsr/uxtb alongside fused tst x0, #0xff00: {words2:#x?}"
        );

        // Same fold for i16: `trunc.i16(ushr.i64(x, 16)) != 0` -> `tst x0, #0xffff0000`.
        let ir_tst16 = r#"
func @half1_nonzero(i64) -> i64 export {
block0(x: i64):
  k16 = iconst.i64 16
  s = ushr x, k16
  h = trunc.i16 s
  z = iconst.i16 0
  c = icmp ne h, z
  brif c, block1, block2
block1:
  r1 = iconst.i64 1
  return r1
block2:
  r0 = iconst.i64 0
  return r0
}
"#;
        let m3 = forge_ir::parse::parse_module(ir_tst16).unwrap();
        let out3 = isa.compile_function(&m3.decls, m3.bodies[0].as_ref().unwrap(), &mut ctx).unwrap();
        let words3: Vec<u32> = out3.code.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect();
        let tst_ffff0000 = enc_logic_imm(AluOp::Ands, Size::X, 31, 0, logical_imm(0xffff_0000, 64).unwrap());
        assert!(words3.contains(&tst_ffff0000), "expected fused tst x0, #0xffff0000 in {words3:#x?}");

        // Fast (-O0) mode must also compile both functions cleanly.
        let mut fast_ctx = CodegenContext::new();
        fast_ctx.fast = true;
        let out_fast = isa.compile_function(&m.decls, m.bodies[0].as_ref().unwrap(), &mut fast_ctx).unwrap();
        assert!(!out_fast.code.is_empty());
        let out2_fast = isa.compile_function(&m2.decls, m2.bodies[0].as_ref().unwrap(), &mut fast_ctx).unwrap();
        assert!(!out2_fast.code.is_empty());
    }
}
