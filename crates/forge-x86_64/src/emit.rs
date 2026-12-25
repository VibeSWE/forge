//! Register allocation driver, frame layout and machine-code emission.
//!
//! Frame layout (frame-pointer based; addresses grow upward):
//!
//! ```text
//!   incoming stack args        <- rbp + 16 + off
//!   return address             <- rbp + 8
//!   saved rbp                  <- rbp
//!   callee-saved pushes        <- rbp - 8, rbp - 16, ... (rbx, r12-r15)
//!   scratch slots, IR slots
//!   spill slots                (8-byte units from a 16-byte aligned base)
//!   nonvolatile XMM saves      (Win64: 16-byte slots for used xmm6-xmm15)
//!   outgoing stack args        <- rsp
//! ```
//!
//! On ELF when the frame record is optional and optimizing for size, rbp
//! can point `fp_bias` bytes below the saved rbp. Add that bias to the rbp
//! offsets above.
//!
//! Leaf functions that need no stack and no callee-saved registers get no
//! frame at all. On ELF, a function that calls nothing (tail calls aside)
//! gets no frame record either: it pushes the callee-saved registers it
//! uses, moves rsp for its slots, and addresses everything from rsp (the
//! DWARF CFI describes the pushes; see `Frame::fp`).
//!
//! Scratch registers: r11 and the per-function SSE scratch register
//! (`Frame::xscratch`) are never allocated. Win64 functions use xmm5 unless a
//! SysV call or inline-asm operand conflicts, and fall back to xmm15 otherwise;
//! other functions use xmm15. r11 is the parallel-move cycle breaker
//! ([`Loc::Scratch`]) and the temp of instruction expansions; allocator edits
//! never use it as a temp (stack to stack moves go through the SSE scratch
//! register), so a cycle in progress is never disturbed.
//! Edits never change the condition flags.

use forge_codegen::{Constant, Literal, intern_literal, intern_literal256, intern_literal512};
use forge_codegen::regalloc::{
    INST_IS_MOVE as INST_IS_MOVE_FLAG, INST_REUSE_COMMUTES as INST_REUSE_COMMUTES_FLAG, INST_REUSE_HINT as INST_REUSE_HINT_FLAG, INST_UNWINDS as INST_UNWINDS_FLAG, NO_CLOBBER as NO_CLOBBER_ID,
};
use forge_codegen::{
    CodegenError, CompiledFunction, Loc, Operand, OperandKind, PReg, RaFunc, RaOutput, Reg, RegAllocator, RegClass, RegEnv, Reloc,
    RelocKind, RelocTarget, UnwindInfo,
};
use forge_ir::Function;

use crate::encode::{self as enc, KWidth, Mask, Mem, VecLen, VexMap, VexPp};
use crate::evex::{self, EvexArgs, EvexOp, RegMem};
use crate::inst::*;
use crate::lower::LowerCtx;
use crate::regs::*;

mod backedge_layout;
mod call_sink;
mod edge_hoist;
mod shrink_wrap;
mod tail_merge;

const NONE: u32 = u32::MAX;
const R11H: u8 = 11;

const RSPH: u8 = 4;
const RBPH: u8 = 5;

/// `FORGE_DUMP_MIR=1` prints the machine code before register allocation.
fn dump_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FORGE_DUMP_MIR").is_some())
}

#[derive(Copy, Clone, Debug)]
struct Fixup {
    /// Offset of the rel32 field.
    at: u32,
    label: u32,
    /// Target offset when `label` is NONE (the shared epilogue).
    target: u32,
    /// Jump-table entry: `target - base`; branches use `target - (at + 4)`.
    jt_base: u32,
    /// Ordinal of the branch among the function's branches to labels
    /// (NONE: a jump-table entry, a backward branch, a jump to the
    /// epilogue).
    ord: u32,
    /// Owning IR block of the emitting machine block, or `NONE` for cold /
    /// `call_sink`-sunk blocks and non-branch fixups.
    src_block: u32,
    kind: FixKind,
    /// Byte length of an immediately preceding macro-fusable flag-setting
    /// instruction (for Jcc fixups; 0 otherwise).
    fuse_len: u8,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum FixKind {
    /// A rel32 that stays one.
    #[allow(dead_code)]
    Rel32,
    /// `E9 rel32`: becomes `EB rel8` when the target is near.
    Jmp32,
    /// `0F 8x rel32`: becomes `7x rel8` when the target is near.
    Jcc32,
    /// A rel8: `target - (at + 1)`.
    Rel8,
}

/// Per-thread emission scratch.
#[derive(Default)]
pub struct EmitCtx {
    pub(crate) relocatable_jump_tables: bool,
    short_tables: bool,
    seh_record: Vec<u8>,
    /// End byte offset of the prologue described by `cfi_rows`.
    prologue_end: u32,
    /// The DWARF CFA rules of a frame, at code offsets: its prologue, and
    /// on ELF each of its epilogues (Mach-O describes the prologue of the
    /// frames compact unwind cannot represent). Relaxation and loop
    /// alignment move these offsets like the others; `finish` encodes them.
    cfi_rows: Vec<(u32, CfiRow)>,
    /// (offset of a call, packed source location): line-table rows.
    lines: Vec<(u32, u64)>,
    pub ra: RaFunc,
    pub ra_out: RaOutput,
    pub regalloc: RegAllocator,
    id_to_index: Vec<u32>,
    forward: Vec<u32>,
    label_off: Vec<u32>,
    /// Natural loop index for which each block label is an eligible emitted
    /// loop header (`NONE` otherwise).
    loop_header_of: Vec<u32>,
    label_falls_in: Vec<bool>,
    fixups: Vec<Fixup>,
    relocs: Vec<Reloc>,
    code: Vec<u8>,
    slot_off: Vec<u64>,
    dce_uses: Vec<u32>,
    remat_def: Vec<u32>,
    /// Blocks with this id or a later one are the shared tails of
    /// [`tail_merge`]: the block before each falls into it, so they are
    /// never skipped.
    tails_from: u32,
    scratch_u32: Vec<u32>,
    scratch_bool: Vec<bool>,
    dead_inst: Vec<bool>,
    /// Per block id: whether upper YMM/ZMM AVX state may be dirty on entry.
    dirty_upper: Vec<bool>,
    /// Per block label: the compare of a block that only compares and
    /// branches (see [`entry_tests`]), `NONE` for other blocks.
    entry_tests: Vec<u32>,
    live_blocks: Vec<usize>,
    pool: Vec<Literal>,
    /// (offset of a rel32 in the code, its literal's index in `pool`, bytes
    /// from the rel32 to the end of its instruction).
    pool_fix: Vec<(u32, u32, u8)>,
    /// The arrays of the function's `MInst::LoadTable`s, each distinct one
    /// once.
    value_tables: Vec<Constant>,
    /// Deferred jump tables `(lea_disp_off, jt_start, jt_len)` resolved
    /// after relaxation, either locally or by the ELF writer.
    jt_tables: Vec<(u32, u32, u32)>,
    /// Calls, TLS sequences and explicit traps, in emission order. Branch
    /// relaxation remaps these offsets along with the protected calls.
    unwind_barriers: Vec<u32>,
    /// The offsets of the calls, in emission order (remapped as
    /// `unwind_barriers`): `align_loops` leaves loops that call at 16 bytes.
    call_offs: Vec<u32>,
    /// Aligned inline `asm!` blocks: (offset of the `align - 1` NOP bytes
    /// reserved before the code, alignment, code length). Relaxation and
    /// loop alignment move these offsets like the others.
    asm_pads: Vec<(u32, u32, u32)>,
    /// Branch relaxation scratch: `(start, end, target, fixup)` of every
    /// rel32 branch, which of them become short, the ends of those and
    /// the bytes removed up to each.
    rx_cands: Vec<(u32, u32, u32, u32)>,
    rx_short: Vec<bool>,
    rx_ends: Vec<u32>,
    rx_cum: Vec<u32>,
    /// `FORGE_RELAX_VERIFY`: per branch ordinal, the forward branch is
    /// short (the function is emitted again that way and compared).
    short_br: Vec<bool>,
    /// MSVC C++ EH ([`forge_codegen::wineh`]): the function is the parent
    /// of funclets, or one of them.
    pub eh: Option<EhFrame>,
    /// What the funclet assembly needs back (with `eh`).
    pub eh_out: EhOut,
}

/// The frame of a function with MSVC funclets ([`EmitCtx::eh`]).
#[derive(Clone, Debug)]
pub enum EhFrame {
    /// The parent: its frame gets an UnwindHelp word, which the prologue
    /// sets to -2, and the funclets' slots. `slot_coloring` colors the
    /// pre-outlining IR slots across the whole function (parent and
    /// cleanup/catch pads); any slots appended by outlining, legalization,
    /// or stack protection keep their own groups.
    Parent { slot_coloring: forge_codegen::stack_slots::SlotColoring },
    /// A funclet. It keeps the parent's establisher frame (rdx at entry)
    /// in rbp and finds the parent's slots, which are its IR slots, at
    /// these offsets from it.
    Funclet { parent_slot_off: Vec<u32> },
}

/// Code positions of a function compiled with [`EmitCtx::eh`].
#[derive(Clone, Debug, Default)]
pub struct EhOut {
    /// `(offset, length, IR block of the pad)` of each invoking call.
    pub call_sites: Vec<(u32, u32, u32)>,
    /// Offset of each IR block's code (by block index; `NONE`: none).
    pub block_off: Vec<u32>,
    /// Offset of each stack slot (IR slots first) from the final rsp.
    pub slot_off: Vec<u32>,
    /// Bytes of the callee-saved pushes, rbp's included, and of the locals:
    /// the final rsp plus this is the return address's place.
    pub frame_size: u32,
    /// The parent's UnwindHelp slot (an extra slot) and its offset.
    pub unwind_help_slot: Option<u32>,
    pub unwind_help: u32,
}

/// `EhOut::block_off` of a block without code.
pub const NO_BLOCK: u32 = NONE;

/// Records the array that the `lea` displacement at `at` names: `values` at
/// `width` bytes each, shared with an equal array of the function.
fn push_value_table(tables: &mut Vec<Constant>, at: u32, values: &[u64], width: u32) {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes().into_iter().take(width as usize)).collect();
    if let Some(t) = tables.iter_mut().find(|t| t.bytes == bytes) {
        t.align = t.align.max(width);
        t.refs.push(at);
    } else {
        tables.push(Constant { bytes, align: width, refs: vec![at], imm8_refs: Vec::new() });
    }
}

struct Frame {
    /// Target uses Windows COFF/SEH framing and unwind records.
    win64: bool,
    /// Function uses the Win64 calling convention (including off Windows).
    win64_abi: bool,
    msvc: bool,
    /// Function target features enable AVX (`+avx` or higher): allowlisted
    /// legacy SSE ops are re-encoded as VEX.128 (`L=0`).
    avx: bool,
    /// Function target features enable AVX2 (`+avx2` or higher).
    avx2: bool,
    /// Function uses 256-bit `ymm` values (`RegEnv::vector_units == 4`).
    ymm: bool,
    /// Function uses 512-bit `zmm` values (`RegEnv::vector_units == 8`):
    /// vector moves and spills are `EVEX.512`. Set only with AVX512F.
    zmm: bool,
    /// The function's target features: no `EVEX` instruction is emitted
    /// that they do not enable.
    features: crate::X86Features,
    /// Function executes `L=1` (256-bit) VEX ops, any 512-bit `EVEX` op, or
    /// receives a `v256`/`v512` in `ymm`/`zmm`: run the 1-bit `dirty_upper`
    /// dataflow and emit `vzeroupper` before dirty non-YMM calls, tail calls,
    /// and returns.
    needs_vzeroupper: bool,
    /// Entry receives a SysV `v256`/`v512` parameter in `ymm`/`zmm`, so
    /// `dirty_upper` starts `true` at function entry.
    sysv_wide_param: bool,
    xscratch: u8,
    needs_frame: bool,
    /// System V x86-64 128-byte red-zone leaf allocation: locals live at
    /// `[rsp - locals .. rsp)` without `sub rsp` / `add rsp`.
    red_zone: bool,
    /// The prologue saves rbp and uses it as a fixed frame base.
    /// Without it (`needs_frame` and not `fp`: an ELF leaf function), the
    /// prologue only pushes the callee-saved registers and moves rsp, which
    /// the DWARF CFI describes, and everything is addressed from rsp.
    fp: bool,
    /// Distance from rbp up to the saved rbp. Zero for a frame record.
    fp_bias: i32,
    /// Callee-saved registers in push order.
    saved: Vec<PReg>,
    /// Nonvolatile XMM registers and their offsets above the final rsp.
    saved_xmm: Vec<(u8, u32)>,
    /// Bytes below the callee-saved area.
    locals: u64,
    realign: u32,
    /// Offset of each 8-byte spill unit above the final rsp.
    spill_off: Vec<u64>,
    /// An MSVC funclet: rbp holds the parent's establisher frame, and the
    /// function's IR stack slots are the parent's, at these offsets from
    /// it. Everything else of the funclet is addressed from rsp.
    funclet: bool,
    parent_slots: Vec<u32>,
    /// The parent of MSVC funclets: offset of its UnwindHelp word, which
    /// the prologue sets to -2.
    unwind_help: Option<u32>,
}

/// A change of the DWARF CFA rules of a frame, at a code offset
/// ([`EmitCtx::cfi_rows`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CfiRow {
    /// The CFA is rsp + this.
    CfaOffset(u32),
    /// The CFA is rbp + this (`mov` or `lea` after `push rbp`).
    CfaRbp(u32),
    /// The CFA is rsp + this again (`pop rbp`).
    CfaRsp(u32),
    /// The register (DWARF number) is saved at CFA - this.
    Saved(u8, u64),
    /// The register (DWARF number) is saved at rsp + this (a realigned
    /// frame: the CFA is no fixed distance from rsp).
    SavedAboveRsp(u8, u32),
    /// The register (DWARF number) holds the caller's value again.
    Restored(u8),
    /// An epilogue starts: keeps the rules of the body.
    Remember,
    /// An epilogue has ended (`ret` or tail call): the rules of the body
    /// hold again for the code after it.
    RestoreState,
}

/// Out-of-line slow path for `MInst::U64ToF` (`rn >= 2^63`), emitted after
/// the function's blocks so the hot `< 2^63` path has no taken branch or dead
/// bytes inline.
struct U64ToFStub {
    fsz: FSz,
    d: u8,
    n: u8,
    /// Index in `Emitter::fixups` of the hot `js <stub>` branch.
    js_fixup: usize,
    /// Code offset right after `cvtsi2sd`/`cvtsi2ss` where the stub returns.
    resume_off: u32,
    /// Source location active at the `MInst::U64ToF` site (for `.debug_line`).
    loc: u64,
    /// True when the hot path elided `vxorps d, d, d` via AVX 3-op `vcvtsi2s{s,d}`
    /// using another known-zero XMM register, so the cold stub must clear `d`.
    need_xor: bool,
}

/// Out-of-line NaN slow path for `MInst::FMinMax`, emitted after the function's
/// blocks so the hot non-NaN path has no inline NaN handler or skip jump.
struct FMinMaxStub {
    sz: FSz,
    d: u8,
    a: u8,
    b: u8,
    /// Index in `Emitter::fixups` of the hot `jp <stub>` branch.
    jp_fixup: usize,
    /// Code offset right after the non-NaN sequence where the stub returns.
    resume_off: u32,
    /// Source location active at the `MInst::FMinMax` site (for `.debug_line`).
    loc: u64,
}

/// Out-of-line NaN/overflow slow path for `MInst::FToInt`, emitted after the
/// function's blocks so the hot in-range conversion has no inline slow path.
struct FToIntStub {
    signed: bool,
    isz: Sz,
    fsz: FSz,
    d: u8,
    n: u8,
    /// Index in `Emitter::fixups` of the hot branch to this stub.
    br_fixup: usize,
    /// Code offset right after the hot branch where the stub returns.
    resume_off: u32,
    /// Source location active at the `MInst::FToInt` site (for `.debug_line`).
    loc: u64,
}

struct Emitter<'a> {
    seh_record: &'a mut Vec<u8>,
    prologue_end: &'a mut u32,
    cfi_rows: &'a mut Vec<(u32, CfiRow)>,
    insts: &'a [MInst],
    infos: &'a [CallInfo],
    asm: &'a [crate::lower::AsmBlob],
    call_locs: &'a [u64],
    /// Source location of each instruction (empty without debug info),
    /// and the location of the line-table row in effect.
    inst_locs: &'a [u64],
    cur_row: u64,
    lines: &'a mut Vec<(u32, u64)>,
    remat_def: &'a [u32],
    table_values: &'a [u64],
    short_tables: bool,
    /// The words of each `MInst::VConst512`.
    consts512: &'a [[u64; 8]],
    /// The words of each `MInst::VexAluPool256` literal.
    consts256: &'a [[u64; 4]],
    value_tables: &'a mut Vec<Constant>,
    jt_tables: &'a mut Vec<(u32, u32, u32)>,
    code: &'a mut Vec<u8>,
    fixups: &'a mut Vec<Fixup>,
    relocs: &'a mut Vec<Reloc>,
    pool: &'a mut Vec<Literal>,
    pool_fix: &'a mut Vec<(u32, u32, u8)>,
    unwind_barriers: &'a mut Vec<u32>,
    call_offs: &'a mut Vec<u32>,
    asm_pads: &'a mut Vec<(u32, u32, u32)>,
    frame: &'a Frame,
    slot_off: &'a [u64],
    /// Offsets of the labels bound so far (NONE otherwise).
    bound: Vec<u32>,
    scratch_busy: bool,
    /// The flags are dead at the gap whose edits are being emitted: a
    /// rematerialized zero may be an `xor` (2-3 bytes instead of 5-6).
    gap_flags_live: bool,
    /// The selected SSE scratch register holds the float value of a parallel
    /// move.
    xscratch_busy: bool,
    /// Cached sign mask currently in `xmm15` (`(sz, abs)`), valid within one
    /// block when `frame.xscratch == 15`.
    xscratch_mask: Option<(FSz, bool)>,
    /// Cached 64-bit constant currently in scratch `r11` (valid within one
    /// block when `!asm_regs.contains(R11)` and cleared by any non-whitelisted
    /// instruction or RA edit).
    r11_const: Option<u64>,
    /// Intra-block bitmask of hardware GPRs (`0..15`, never bit 4 `RSP`)
    /// currently known to hold `0u64` (`wave7_spill_zero_and_bits.lean` §2).
    zero_regs: u16,
    /// Intra-block bitmask of hardware GPRs (`0..15`, never bit 4 `RSP`)
    /// currently known to hold a zero-extended `u8` (bits 8..63 == 0;
    /// `wave8_narrow_forward_and_bits.lean` §3).
    u8_regs: u16,
    /// Intra-block bitmask of hardware GPRs (`0..15`, never bit 4 `RSP`)
    /// currently known to hold a zero-extended `u32` (bits 32..63 == 0;
    /// `wave8_narrow_forward_and_bits.lean` §3).
    u32_regs: u16,
    /// Intra-block (and unique-predecessor) exact 64-bit constant currently held
    /// by each hardware GPR `0..15` (slot 4 `RSP` always `None`;
    /// `wave9_bt_hoist_fallthrough_const.lean` §4).
    reg_const: [Option<u64>; 16],
    /// Symmetric GPR copy-equivalence bitmask (`reg_eq[i]` has bit `j` set iff
    /// `i != j`, neither is `RSP`/`R11`, and full 64-bit `GPR[i] == GPR[j]`;
    /// `wave10_continuity_copyeq_and_fold.lean` §2).
    reg_eq: [u16; 16],
    /// Pure register/immediate `Cmp`/`CmpImm`/`Test`/`TestImm` that produced
    /// the current `RFLAGS` value, preserved across single-predecessor
    /// edges (`wave9_bt_hoist_fallthrough_const.lean` §3,
    /// `wave10_continuity_copyeq_and_fold.lean` §1).
    last_flags: Option<MInst>,
    /// Intra-block bitmask of hardware XMM/YMM registers (`0..15`) currently
    /// known to hold all-zeros (`wave7_spill_zero_and_bits.lean` §3).
    /// Bitmask of XMM registers (`0..16`) guaranteed to have bits `[127:64] == 0`
    /// (`wave17_devirt_select_licm_avx_inttof.lean` T14, safe as AVX `vcvtsi2sd` `vvvv`).
    zero_hi64_xmms: u16,
    /// Bitmask of XMM registers (`0..16`) guaranteed to have bits `[511:128] == 0`
    /// on AVX (`wave19_edge_hoist_bzhi_xmm_eq.lean` §3 T20, T23).
    zero_hi128_xmms: u16,
    zero_xmms: u16,
    /// Symmetric full-width vector copy-equivalence bitmask over `xmm0..xmm15`
    /// excluding `frame.xscratch` (`wave19_edge_hoist_bzhi_xmm_eq.lean` §3 T20–T23).
    vec_eq: [u16; 16],
    /// k2 is reserved for the sole constant byte-permute mask of a leaf loop.
    vpermb_mask: Option<u64>,
    /// The adjacent sequence compare -> compress-store -> zero-extend can
    /// reuse k1 and the zero-extended KMOVW result. The byte offset catches
    /// intervening register-allocation edits and address materialization.
    compress_mask: Option<(u32, u8, bool)>,
    rsp_bias: i32,
    num_insts: u32,
    darwin: bool,
    /// Offset and length of the call instruction emitted last.
    last_call: (u32, u32),
    /// (offset of the call, its length, landing pad label, catch) per
    /// unwind edge.
    call_sites: Vec<(u32, u32, u32, bool)>,
    /// Forward branches to emit with a rel8, by ordinal (empty: none;
    /// only for `FORGE_RELAX_VERIFY`).
    short_br: &'a [bool],
    /// Ordinal of the next branch to a label.
    br_ord: u32,
    /// Offset of the first block that only traps, or NONE.
    trap_at: u32,
    /// Offset and length of the first clean epilogue emitted (`ret` included),
    /// or NONE.
    epilogue_at: u32,
    epilogue_len: u32,
    /// Offset and length of the dirty (`vzeroupper`-prefixed) epilogue entry,
    /// or NONE (falls through into `epilogue_at = epilogue_vzero_at + 3`, or
    /// jumps to `epilogue_at`).
    epilogue_vzero_at: u32,
    epilogue_vzero_len: u32,
    /// Current 1-bit upper YMM/ZMM AVX-SSE dirty state while emitting a block.
    dirty_upper: bool,
    cold: bool,
    /// Owning IR block for branch fixups emitted in the current block, or
    /// `NONE` when the block is cold or `call_sink`-sunk.
    cur_src_block: u32,
    /// Code offset that nothing falls through to: the end of a `jmp`,
    /// `ret`, `ud2`, jump table or call that does not return.
    dead_end: u32,
    /// The register of the `setcc` emitted next was zeroed before the
    /// comparison it reads (see [`setcc_zero_first`]).
    setcc_zeroed: bool,
    /// `(code end, spill slot, hw GPR)` of the GPR spill store emitted last;
    /// a reload of that slot emitted right after it (same code offset, no label
    /// bound in between) reads the stored register (`wave26` §3).
    last_spill: Option<(u32, u32, u8)>,
    /// True while emitting shrink-wrapped pre-prologue blocks: `MInst::Ret`
    /// emits a bare `ret` without restoring a frame or setting `epilogue_at`.
    in_pre_prologue: bool,
    /// Function targets minimum code size (`-C opt-level=z`).
    min_size: bool,
    /// Natural loop index for each emitted loop header label (`NONE` otherwise).
    loop_header_of: &'a mut [u32],
    label_falls_in: &'a mut [bool],
    /// Innermost natural loop for each IR block (`NONE` outside loops).
    loop_of: &'a [u32],
    /// Enclosing parent loop for each natural loop (`NONE` for outermost).
    loop_parent: &'a [u32],
    /// Deferred `MInst::U64ToF` `>= 2^63` slow-path stubs emitted after blocks.
    u64tof_stubs: Vec<U64ToFStub>,
    /// Deferred `MInst::FMinMax` NaN slow-path stubs emitted after blocks.
    fminmax_stubs: Vec<FMinMaxStub>,
    /// Deferred `MInst::FToInt` NaN/overflow slow-path stubs emitted after blocks.
    ftoint_stubs: Vec<FToIntStub>,
    /// Whether `MInst::U64ToF` emits its `>= 2^63` slow path out-of-line.
    allow_cold_stubs: bool,
    /// See [`EmitCtx::entry_tests`].
    entry_tests: &'a [u32],
    /// Code range `[start, end)` of the last macro-fusable flag-setting instruction.
    last_fuse_start: u32,
    last_fuse_end: u32,
    /// Whether `CF` (carry/borrow) is read by any flag consumer after the current
    /// instruction (`wave6_perf_and_logic.lean` §2).
    carry_live: bool,
}

/// Shortest epilogue (bytes, `ret` included) kept in one copy: the returns
/// after the first jump to it (2 or 5 bytes). Shorter ones are repeated at
/// every return (a jump saves little, and costs a taken branch).
const SHARED_EPILOGUE_MIN: u32 = 8;

/// Stack-probe interval: the smallest guard page (4 KiB) on every target.
const STACK_PROBE_PAGE: u32 = 4096;
/// Bytes a prologue may leave between rsp and the last touched address.
/// The next `call` (or `push`) touches the stack again within a page.
const STACK_PROBE_MAX_UNPROBED: u32 = 1024;
/// Largest frame: rsp/rbp displacements are i32.
const X86_FRAME_MAX: u64 = 0x7fff_0000;
/// Largest frameless-`rbp` stack frame (`Frame::locals`) allowed on ELF.
///
/// `leaf_prologue` probes pages below `rsp` via negative `r11` offsets without
/// moving `rsp` so the `rsp`-based DWARF CFA stays exact until the single
/// `sub rsp, locals`. On Linux kernels older than 4.20, `__do_page_fault`
/// refuses to expand the main-thread stack if a fault occurs more than
/// `65536 + 256` bytes below `rsp`. Capping the conservative upper bound at
/// 60 KiB guarantees `fr.locals < 65536` on every Linux kernel while keeping
/// larger frames on the normal framed prologue (which steps `rsp` page by page).
pub(crate) const FRAMELESS_RBP_STACK_MAX: u64 = 60 * 1024;
/// Upper bound for non-Win64 frames with multi-gigabyte stack slots whose
/// accessed base offsets still fit within `i32` displacements from `rsp`/`rbp`.
const X86_HUGE_FRAME_MAX: u64 = 1u64 << 40;

type R<T> = Result<T, CodegenError>;

fn err<T>(s: impl Into<String>) -> R<T> {
    Err(CodegenError::Invalid(s.into()))
}

fn align_up(v: u32, a: u32) -> u32 {
    (v + a - 1) & !(a - 1)
}

/// Runs register allocation on the lowered function and emits machine code.
pub fn finish(lc: &mut LowerCtx, ec: &mut EmitCtx, env: &RegEnv, f: &Function, decls: &forge_ir::ModuleDecls, darwin: bool) -> R<CompiledFunction> {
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
    ec.eh_out = EhOut::default();
    if matches!(ec.eh, Some(EhFrame::Parent { .. })) {
        lc.extra_slots.push((8, 8));
        ec.eh_out.unwind_help_slot = Some((f.slots.len() + lc.extra_slots.len() - 1) as u32);
    }
    if !fast {
        hoist_pool_consts(lc);
        machine_dce(lc, &mut ec.dce_uses, &mut ec.scratch_bool, &mut ec.scratch_u32);
    }
    // `env` has `xmm16..xmm31` exactly when the function allocates them.
    build_ra_func(lc, ec, env.allocatable[1].contains(&crate::regs::simd(16)), fast)?;
    // The SSE scratch register (`Frame::xscratch`) is never allocated and
    // holds a whole vector: vector cycles go through it, as float ones do.
    ec.regalloc.set_vector_scratch(true);
    ec.regalloc.set_fast(fast);
    ec.regalloc.set_loop_spill_costs(true);
    ec.regalloc.run(&ec.ra, env, &mut ec.ra_out).map_err(CodegenError::RegAlloc)?;
    // A loop that does not fit in the other GPRs is worth the save and the
    // restore of rbp: allocate again with it, and keep the better result
    // (the first one too if the second allocation fails).
    // With more spills than the 128 bytes above rsp hold, the shorter
    // displacements from rbp are worth more than one more register.
    let rbp_env;
    let mut env = env;
    if lc.rbp_on_loop_spill && !fast {
        let spills = ec.regalloc.int_loop_spill_weight(&ec.ra_out);
        if spills > 0 {
            rbp_env = crate::regs::with_rbp(env);
            let without = std::mem::take(&mut ec.ra_out);
            if ec.regalloc.run(&ec.ra, &rbp_env, &mut ec.ra_out).is_ok()
                && ec.ra_out.num_spill_slots <= 128 / 8
                && ec.regalloc.int_loop_spill_weight(&ec.ra_out) < spills
            {
                lc.allow_rbp = true;
                env = &rbp_env;
            } else {
                ec.ra_out = without;
            }
        }
    }
    ec.ra_out.edits.retain(|e| e.from != e.to);
    apply_allocations(lc, &ec.ra_out);
    if !fast {
        elide_dead_remat_defs(lc, &mut ec.remat_def, &ec.ra_out.dead_remat_defs);
        if peepholes() {
            forward_dead_copies(lc, &mut ec.ra_out.edits, env.callee_saved);
            forward_dead_edit_copies(lc, &mut ec.ra_out.edits, &mut ec.remat_def, env.callee_saved);
            backward_fold_copies(lc, &mut ec.ra_out.edits);
            elide_redundant_spill_stores(lc, &mut ec.ra_out.edits);
        }
    }
    let frame = layout_frame(lc, ec, env, f, decls, darwin)?;
    if lc.win64 && frame.realign > 0 {
        return Err(CodegenError::Unsupported("over-aligned Win64 frame".into()));
    }
    ec.tails_from = NONE;
    compute_forwarding(lc, ec);
    if !fast {
        // Edge blocks whose moves can run before the branch into them become
        // lone jumps, which the forwarding then skips. (Without the loops of
        // the function, nothing says which moves would land on a back edge.)
        if edge_hoist::enabled() && lc.has_emit_order && !lc.loop_of.is_empty() {
            if edge_hoist::hoist(lc, &ec.forward, &mut ec.ra_out.edits, edge_hoist::reloads(), env, &ec.remat_def) > 0 {
                compute_forwarding(lc, ec);
            }
            if edge_hoist::hoist_insts(lc, &ec.forward, &mut ec.ra_out.edits, &mut ec.remat_def) > 0 {
                compute_forwarding(lc, ec);
            }
        }
        // Blocks that end the same way before a jump to the same block share
        // one copy of that end.
        let ids = lc.num_mblock_ids;
        if tail_merge::enabled() && tail_merge::merge(lc, &mut ec.forward, &mut ec.ra_out.edits, &mut ec.remat_def) > 0 {
            ec.tails_from = ids;
            compute_forwarding(lc, ec);
        }
        // Calls on the rare side of a loop branch go to the end.
        if call_sink::enabled() && lc.has_emit_order {
            call_sink::sink(lc, &ec.forward);
        }
        // Single-predecessor innermost-loop back-edge split blocks go right
        // before their header so they fall through with zero `jmp`.
        if backedge_layout::enabled() && lc.has_emit_order {
            backedge_layout::place(lc, &ec.forward, ec.tails_from);
        }
    }
    // One reverse walk per block, including through long runs of loads and
    // copies. The same liveness controls zero rematerialization at RA gaps.
    ec.scratch_bool.resize(lc.insts.len(), false);
    for mb in &lc.mblocks {
        let mut live = false;
        for i in (mb.start as usize..mb.end as usize).rev() {
            let mi = lc.insts[i];
            ec.scratch_bool[i] = live;
            live = mi.reads_flags() || (live && mi.keeps_flags());
        }
    }
    ec.live_blocks.clear();
    ec.live_blocks.extend(
        lc.emit_seq.iter().map(|&li| li as usize).filter(|&li| li == 0 || ec.forward[lc.mblocks[li].id as usize] == lc.mblocks[li].id),
    );
    let shrink = if !fast {
        shrink_wrap::plan(lc, &frame, &ec.forward, &ec.ra_out.edits, &ec.remat_def, &ec.live_blocks, darwin)
    } else {
        None
    };
    if let Some(ref p) = shrink
        && ec.forward.len() < p.total_labels
    {
        let from = ec.forward.len() as u32;
        ec.forward.extend(from..p.total_labels as u32);
    }
    if fast {
        ec.dead_inst.clear();
        ec.dead_inst.resize(lc.insts.len(), false);
        ec.entry_tests.clear();
        ec.entry_tests.resize(lc.num_mblock_ids as usize, NONE);
    } else {
        compute_dead_insts(lc, ec);
        optimize_setcc_and_flags(lc, ec, shrink.as_ref());
        entry_tests(lc, ec);
    }
    compute_dirty_upper(lc, ec, &frame);
    let slot_off = std::mem::take(&mut ec.slot_off);
    let mut short_br = std::mem::take(&mut ec.short_br);
    short_br.clear();
    let r = emit_relaxed(lc, ec, &frame, &slot_off, &mut short_br, darwin, shrink.as_ref());
    ec.slot_off = slot_off;
    ec.short_br = short_br;
    let (num_insts, call_sites, loop_align) = r?;
    let prologue_off = shrink.as_ref().map_or(0, |p| ec.label_off[p.prologue_label as usize]);
    let unwind = if lc.win64 {
        if frame.needs_frame {
            UnwindInfo::WindowsX64 { record: ec.seh_record.clone(), code_len: ec.code.len() as u32, ranges: Vec::new(), cxx: None }
        } else {
            UnwindInfo::None
        }
    } else if needs_dwarf_cfi(&frame) || (frame.needs_frame && !darwin) {
        UnwindInfo::DwarfCfi(encode_cfi_rows(&ec.cfi_rows, ec.code.len() as u32))
    } else {
        compact_unwind(&frame, prologue_off)
    };
    // Also at least the alignment of every `asm!` block (`place_aligned_asm`).
    // Size-optimized (-Os/-Oz) functions default to 1-byte alignment (matching
    // LLVM), keeping only the alignment required by inline jump tables, inline
    // assembly, or explicit function alignment. Link-isolated cold functions
    // without `opt_size` keep a 4-byte floor.
    let base_align = if lc.opt_size {
        1
    } else if lc.skip_fetch_padding {
        4
    } else {
        16
    };
    let mut align = loop_align.max(base_align);
    if !lc.skip_fetch_padding && ec.code.len() <= 64 && ec.jt_tables.is_empty() && loop_align <= 64 {
        // Align small functions to the next power of two of their size (4
        // to 64 bytes) so they never straddle a 16B/32B fetch block or a
        // 64B cache and op-cache line: a hot small function (a recursive
        // one, a callee in a loop) then fetches from one line.
        align = (ec.code.len() as u32).next_power_of_two().clamp(4, 64).max(loop_align);
    }
    let constants = take_constants(ec);
    let mut jump_tables = Vec::new();
    if !ec.jt_tables.is_empty() {
        for &(lea_at, start, len) in &ec.jt_tables {
            let targets = lc.jt_targets[start as usize..(start + len) as usize].iter()
                .map(|&b| ec.label_off[ec.forward[b as usize] as usize]);
            if ec.relocatable_jump_tables {
                jump_tables.push(forge_codegen::JumpTable { lea: lea_at, targets: targets.collect() });
                continue;
            }
            align = align.max(4);
            while !ec.code.len().is_multiple_of(4) {
                ec.code.push(0xCC);
            }
            let base = ec.code.len() as u32;
            let Ok(lea_disp) = i32::try_from(base as i64 - (lea_at as i64 + 4)) else {
                return err("internal: jump table out of rel32 reach");
            };
            ec.code[lea_at as usize..lea_at as usize + 4].copy_from_slice(&lea_disp.to_le_bytes());
            for target in targets {
                let rel = target as i64 - base as i64;
                if ec.short_tables {
                    let off = i16::try_from(rel)
                        .map_err(|_| CodegenError::Invalid("jump table entry out of reach".into()))?;
                    ec.code.extend_from_slice(&off.to_le_bytes());
                } else {
                    let Ok(rel) = i32::try_from(rel) else {
                        return err("internal: jump table entry out of rel32 reach");
                    };
                    ec.code.extend_from_slice(&rel.to_le_bytes());
                }
            }
        }
    }
    // Every code offset in this emitter is a `u32` and every displacement an
    // `i32`: a function past 2 GiB would have had offsets narrowed above, so
    // refuse it here rather than emit wrong addresses.
    if ec.code.len() > i32::MAX as usize {
        return err("function too large: code exceeds 2 GiB");
    }
    if !frame.funclet
        && let Some(fid) = decls.func_by_name(&f.name)
    {
        align = align.max(decls.func(fid).align);
    }
    // Landing pads: the call-site table (a jump table after the code is
    // never a return address; the call-site table covers it all the same).
    let mut lsda = Vec::new();
    if ec.eh.is_some() {
        // The funclet assembly turns these into the C++ EH tables.
        let out = &mut ec.eh_out;
        for &(start, len, pad, _) in call_sites.iter() {
            if start == NONE {
                return err("landing pad without code");
            }
            let block = lc.order_block.get(pad as usize).copied().ok_or_else(|| CodegenError::Invalid("landing pad without a block".into()))?;
            out.call_sites.push((start, len, block));
        }
        out.block_off = lc.mblock_of.iter().map(|&m| if m == NONE { NONE } else { ec.label_off[ec.forward[m as usize] as usize] }).collect();
        out.slot_off = ec.slot_off.iter().map(|&o| o as u32).collect();
        out.frame_size = 8 + 8 * frame.saved.len() as u32 + frame.locals as u32;
        out.unwind_help = frame.unwind_help.unwrap_or(0);
    } else if !call_sites.is_empty() {
        let mut sites = Vec::with_capacity(call_sites.len());
        for &(start, len, pad, catch) in call_sites.iter() {
            let pad = ec.label_off[ec.forward[pad as usize] as usize];
            if pad == NONE || start == NONE {
                return err("landing pad without code");
            }
            sites.push(forge_codegen::CallSite { start, len, pad, catch });
        }
        forge_codegen::coalesce_call_sites(&mut sites, ec.code.len() as u32, |start, end| {
            let i = ec.unwind_barriers.partition_point(|&at| at < start);
            ec.unwind_barriers.get(i).is_none_or(|&at| at >= end)
        });
        lsda = forge_codegen::build_lsda(&mut sites, ec.code.len() as u32);
    }
    let has_debug_vars = !frame.funclet
        && decls
            .debug
            .as_ref()
            .zip(decls.func_by_name(&f.name))
            .is_some_and(|(d, fid)| d.has_vars_for(fid));
    let (debug_frame_base, debug_slots) = if has_debug_vars {
        let nir = f.slots.len().min(ec.slot_off.len());
        if frame.win64 {
            if !frame.needs_frame || frame.realign > 0 {
                let slots = ec.slot_off[..nir]
                    .iter()
                    .enumerate()
                    .filter(|&(slot, _)| f.slots[slot].align <= 16)
                    .map(|(slot, &off)| (slot as u32, off as i64))
                    .collect();
                (forge_codegen::DebugFrameBase::StackPointer, slots)
            } else {
                let rbp_above_locals = frame.locals as i64 + 8 * frame.saved.len() as i64;
                let slots = ec.slot_off[..nir]
                    .iter()
                    .enumerate()
                    .filter(|&(slot, _)| f.slots[slot].align <= 16)
                    .map(|(slot, &off)| (slot as u32, off as i64 - rbp_above_locals))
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
        } else {
            let cfa_above_locals =
                frame.locals as i64 + 8 * frame.saved.len() as i64 + if frame.fp { 16 } else { 8 };
            let slots = ec.slot_off[..nir]
                .iter()
                .enumerate()
                .map(|(slot, &off)| (slot as u32, off as i64 - cfa_above_locals))
                .collect();
            (forge_codegen::DebugFrameBase::Cfa, slots)
        }
    } else {
        (forge_codegen::DebugFrameBase::Cfa, Vec::new())
    };
    Ok(CompiledFunction {
        lines: std::mem::take(&mut ec.lines),
        code: std::mem::take(&mut ec.code),
        relocs: ec.relocs.clone(),
        align,
        // Also the frame description the ELF writer turns into `.eh_frame`.
        unwind,
        num_insts,
        lsda,
        cold: false,
        debug_frame_base,
        debug_slots,
        jump_tables,
        constants,
    })
}

/// The constants the emitted code refers to, as the object writer takes them.
fn take_constants(ec: &mut EmitCtx) -> Vec<Constant> {
    let mut out: Vec<Constant> = ec
        .pool
        .iter()
        .map(|lit| Constant { bytes: lit.to_bytes()[..lit.size as usize].to_vec(), align: lit.size, refs: Vec::new(), imm8_refs: Vec::new() })
        .collect();
    for &(at, idx, end_off) in &ec.pool_fix {
        let c = &mut out[idx as usize];
        if end_off == 5 { c.imm8_refs.push(at) } else { c.refs.push(at) }
    }
    out.append(&mut ec.value_tables);
    out
}

type EmittedCallSites = Vec<(u32, u32, u32, bool)>;

/// Substitute physical registers and discard copies between GPRs known to
/// contain the same bits (notably two shifts loading the same count into CL).
fn apply_allocations(lc: &mut LowerCtx, ra: &RaOutput) {
    let distinct: [usize; 16] = std::array::from_fn(|i| i);
    let mut operand = 0;
    let mut edit = 0;
    for mb in &lc.mblocks {
        let mut contents = distinct;
        for i in mb.start..mb.end {
            let mi = &mut lc.insts[i as usize];
            if ra.edits.get(edit).is_some_and(|e| e.gap == i) {
                contents = distinct;
                while ra.edits.get(edit).is_some_and(|e| e.gap == i) { edit += 1; }
            }
            if mi.clobbers(&lc.call_infos).is_some() { contents = distinct; }
            let copy = matches!(mi, MInst::Mov { .. });
            mi.visit_operands(&lc.call_infos, &mut |r, kind| {
                if r.is_virtual() { *r = Reg::preg(ra.allocs[operand]); }
                if !copy && kind != OperandKind::Use && !is_xmm(r.to_preg()) {
                    contents[r.to_preg().index()] = distinct.len() + operand;
                }
                operand += 1;
            });
            if let MInst::Mov { rd, rm } = mi {
                let (d, s) = (rd.to_preg(), rm.to_preg());
                if !is_xmm(d) && !is_xmm(s) && is_ra_preg(d) && is_ra_preg(s) {
                    if contents[d.index()] == contents[s.index()] { *rm = *rd; }
                    contents[d.index()] = contents[s.index()];
                } else if !is_xmm(d) && is_ra_preg(d) {
                    contents[d.index()] = distinct.len() + operand - 1;
                }
            }
        }
    }
    debug_assert_eq!(operand, ra.allocs.len());
}

/// `FORGE_NO_SHL_REMAT=1`: no rematerialization of `x << 1..=3`.
fn shl_remat_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FORGE_NO_SHL_REMAT").is_none())
}

/// Replaces dead rematerializable definitions (whose defining piece is never
/// read after register allocation) with elided self-copies, while preserving
/// their original `MInst` past the end of all `mblocks` for `remat_def`
/// lookups.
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
        // `machine_dce` drops a redundant `test rd, rd` after a flag-setting
        // `AluImm` (e.g. `add`/`sub`), leaving a later `setcc`/`cmov`/`jcc`
        // reading its flags without reading `rd`. Never elide a flag-writing
        // def whose flags still reach a reader in the same block.
        if !lc.insts[di].keeps_flags() {
            let Some(mb) = lc.mblocks.iter().find(|mb| (mb.start as usize..mb.end as usize).contains(&di)) else {
                continue;
            };
            let mut flags_read = false;
            for mi in &lc.insts[di + 1..mb.end as usize] {
                if mi.reads_flags() {
                    flags_read = true;
                    break;
                }
                if !mi.keeps_flags() {
                    break;
                }
            }
            if flags_read {
                continue;
            }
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

/// Forwards pure GPR producers (`Mov`, `MovImm`, `Lea`, `LeaIndex`, `StackAddr`,
/// `SymbolAddr`, GPR `Load`/`LoadSymbol`, `Ext`, `Setcc`) directly into the
/// destination of a subsequent copy — either `MInst::Mov { rd: p_dst, rm: p_src }`
/// or an RA edit `Edit { from: Loc::Reg(p_src), to: Loc::Reg(p_dst) }` — within
/// the same basic block when neither `p_src` nor `p_dst` is touched in between
/// and `p_src` is proved dead afterwards (`wave8_narrow_forward_and_bits.lean` §2).
fn forward_dead_copies(
    lc: &mut LowerCtx,
    edits: &mut Vec<forge_codegen::Edit>,
    callee_saved: forge_codegen::PRegSet,
) {
    const WINDOW: u32 = 8;
    #[derive(Clone, Copy)]
    enum CopyTarget {
        Inst { k: u32, p_dst: PReg },
        Edit { k: u32, ek_idx: usize, p_dst: PReg },
    }
    let is_gpr_load = |op: LoadOp| {
        matches!(
            op,
            LoadOp::U8
                | LoadOp::U16
                | LoadOp::U32
                | LoadOp::S8L
                | LoadOp::S8Q
                | LoadOp::S16L
                | LoadOp::S16Q
                | LoadOp::S32Q
                | LoadOp::Q64
                | LoadOp::Be32
                | LoadOp::Be64
        )
    };
    let producer_rd = |mi: &MInst| -> Option<PReg> {
        let rd = match *mi {
            MInst::Mov { rd, rm } if rd != rm => rd,
            MInst::MovImm { rd, .. }
            | MInst::Lea { rd, .. }
            | MInst::LeaIndex { rd, .. }
            | MInst::StackAddr { rd, .. }
            | MInst::SymbolAddr { rd, .. }
            | MInst::Ext { rd, .. }
            | MInst::Setcc { rd, .. } => rd,
            MInst::Load { op, rd, .. } | MInst::LoadSymbol { op, rd, .. } if is_gpr_load(op) => rd,
            _ => return None,
        };
        let p = rd.as_preg()?;
        (!is_xmm(p) && is_ra_preg(p)).then_some(p)
    };
    let set_producer_rd = |mi: &mut MInst, dst: Reg| match mi {
        MInst::Mov { rd, .. }
        | MInst::MovImm { rd, .. }
        | MInst::Lea { rd, .. }
        | MInst::LeaIndex { rd, .. }
        | MInst::StackAddr { rd, .. }
        | MInst::SymbolAddr { rd, .. }
        | MInst::Ext { rd, .. }
        | MInst::Setcc { rd, .. }
        | MInst::Load { rd, .. }
        | MInst::LoadSymbol { rd, .. } => *rd = dst,
        _ => unreachable!(),
    };
    let edit_reads = |e: &forge_codegen::Edit, p: PReg| {
        e.from != e.to && (e.from == Loc::Reg(p) || matches!(e.from, Loc::RematBase(_, Some(b)) if b == p))
    };
    let edit_writes = |e: &forge_codegen::Edit, p: PReg| e.from != e.to && e.to == Loc::Reg(p);
    let is_barrier = |mi: &MInst| {
        matches!(
            mi,
            MInst::Call { .. }
                | MInst::CallInd { .. }
                | MInst::CallIndMem { .. }
                | MInst::RawCall { .. }
                | MInst::TlsAddr { .. }
                | MInst::Asm { .. }
                | MInst::MemInline { .. }
                | MInst::MemCopy256 { .. }
                | MInst::Jump { .. }
                | MInst::CondBr { .. }
                | MInst::CmpBr3 { .. }
                | MInst::JumpTable { .. }
                | MInst::Invoke { .. }
                | MInst::Ret { .. }
                | MInst::TailCall { .. }
                | MInst::TailCallInd { .. }
                | MInst::TailCallIndMem { .. }
                | MInst::Trap { .. }
        )
    };

    let mut any_edit_removed = false;
    for mb in &lc.mblocks {
        if mb.end <= mb.start + 1 {
            continue;
        }
        let block_has_invoke = matches!(lc.insts[mb.end as usize - 1], MInst::Invoke { .. });
        let blk_ek = edits.partition_point(|e| e.gap < mb.start);
        for i in mb.start..mb.end - 1 {
            let Some(p_src) = producer_rd(&lc.insts[i as usize]) else {
                continue;
            };
            let limit = mb.end.min(i + 1 + WINDOW);
            let mut found: Option<CopyTarget> = None;
            let mut ek = blk_ek;
            while ek < edits.len() && edits[ek].gap <= i {
                ek += 1;
            }
            for k in i + 1..limit {
                let mut src_touched = false;
                while ek < edits.len() && edits[ek].gap == k {
                    let e = &edits[ek];
                    if e.from == e.to {
                        ek += 1;
                        continue;
                    }
                    if e.class == RegClass::Int
                        && e.from == Loc::Reg(p_src)
                        && let Loc::Reg(p_dst) = e.to
                        && p_dst != p_src
                        && !is_xmm(p_dst)
                        && is_ra_preg(p_dst)
                    {
                        found = Some(CopyTarget::Edit { k, ek_idx: ek, p_dst });
                        break;
                    }
                    if edit_reads(e, p_src) || edit_writes(e, p_src) {
                        src_touched = true;
                        break;
                    }
                    ek += 1;
                }
                if found.is_some() || src_touched {
                    break;
                }
                let mk = lc.insts[k as usize];
                if let MInst::Mov { rd, rm } = mk {
                    if rd == rm {
                        continue;
                    }
                    if rm.as_preg() == Some(p_src)
                        && let Some(p_dst) = rd.as_preg()
                        && p_dst != p_src
                        && !is_xmm(p_dst)
                        && is_ra_preg(p_dst)
                    {
                        found = Some(CopyTarget::Inst { k, p_dst });
                        break;
                    }
                }
                if is_barrier(&mk) {
                    break;
                }
                let mut touched = false;
                let mut tmp = mk;
                tmp.visit_operands(&lc.call_infos, &mut |r, _| {
                    if r.as_preg() == Some(p_src) {
                        touched = true;
                    }
                });
                if touched || mk.clobbers(&lc.call_infos).is_some_and(|c| c.contains(p_src)) {
                    break;
                }
            }
            let Some(target) = found else {
                continue;
            };
            let (k, p_dst, edit_stop) = match target {
                CopyTarget::Inst { k, p_dst } => (k, p_dst, None),
                CopyTarget::Edit { k, ek_idx, p_dst } => (k, p_dst, Some(ek_idx)),
            };
            let mut dst_ok = true;
            let mut dek = blk_ek;
            while dek < edits.len() && edits[dek].gap <= i {
                dek += 1;
            }
            while dek < edits.len() && edits[dek].gap <= k {
                if edit_stop == Some(dek) {
                    break;
                }
                let e = &edits[dek];
                if edit_reads(e, p_dst) || edit_writes(e, p_dst) {
                    dst_ok = false;
                    break;
                }
                dek += 1;
            }
            if !dst_ok {
                continue;
            }
            for m in i + 1..k {
                let mut tmp = lc.insts[m as usize];
                if matches!(tmp, MInst::Mov { rd, rm } if rd == rm) {
                    continue;
                }
                let mut touched = false;
                tmp.visit_operands(&lc.call_infos, &mut |r, _| {
                    if r.as_preg() == Some(p_dst) {
                        touched = true;
                    }
                });
                if touched || tmp.clobbers(&lc.call_infos).is_some_and(|c| c.contains(p_dst)) {
                    dst_ok = false;
                    break;
                }
            }
            if !dst_ok {
                continue;
            }
            let mut dead = false;
            let mut decided_in_gap = false;
            let (j_start, mut sek) = match target {
                CopyTarget::Edit { k, ek_idx, .. } => {
                    let mut s = ek_idx + 1;
                    while s < edits.len() && edits[s].gap == k {
                        let e = &edits[s];
                        if edit_reads(e, p_src) {
                            decided_in_gap = true;
                            dead = false;
                            break;
                        }
                        if edit_writes(e, p_src) {
                            decided_in_gap = true;
                            dead = true;
                            break;
                        }
                        s += 1;
                    }
                    (k, s)
                }
                CopyTarget::Inst { k, .. } => {
                    let mut s = blk_ek;
                    while s < edits.len() && edits[s].gap <= k {
                        s += 1;
                    }
                    (k + 1, s)
                }
            };
            if !decided_in_gap {
                for j in j_start..mb.end {
                    if !(matches!(target, CopyTarget::Edit { k: ek_gap, .. } if j == ek_gap)) {
                        let mut decided = false;
                        while sek < edits.len() && edits[sek].gap == j {
                            let e = &edits[sek];
                            if edit_reads(e, p_src) {
                                decided = true;
                                dead = false;
                                break;
                            }
                            if edit_writes(e, p_src) {
                                decided = true;
                                dead = true;
                                break;
                            }
                            sek += 1;
                        }
                        if decided {
                            break;
                        }
                    }
                    let mut mj = lc.insts[j as usize];
                    if matches!(mj, MInst::Mov { rd, rm } if rd == rm) {
                        continue;
                    }
                    if matches!(mj, MInst::Asm { .. } | MInst::MemInline { .. } | MInst::MemCopy256 { .. }) {
                        break;
                    }
                    let mut reads = false;
                    let mut defs = false;
                    mj.visit_operands(&lc.call_infos, &mut |r, kind| {
                        if r.as_preg() == Some(p_src) {
                            if kind == OperandKind::Use {
                                reads = true;
                            } else {
                                defs = true;
                            }
                        }
                    });
                    if reads {
                        break;
                    }
                    if defs && !matches!(mj, MInst::Cmov { .. }) {
                        dead = true;
                        break;
                    }
                    if mj.clobbers(&lc.call_infos).is_some_and(|c| c.contains(p_src)) {
                        dead = true;
                        break;
                    }
                    if matches!(
                        mj,
                        MInst::Ret { .. }
                            | MInst::TailCall { .. }
                            | MInst::TailCallInd { .. }
                            | MInst::TailCallIndMem { .. }
                    ) {
                        dead = !callee_saved.contains(p_src);
                        break;
                    }
                    if matches!(
                        mj,
                        MInst::Call { .. } | MInst::CallInd { .. } | MInst::CallIndMem { .. } | MInst::RawCall { .. } | MInst::TlsAddr { .. }
                    ) {
                        if block_has_invoke {
                            break;
                        }
                        continue;
                    }
                    if is_barrier(&mj) {
                        break;
                    }
                }
            }
            if !dead {
                continue;
            }
            let dst_reg = Reg::preg(p_dst);
            set_producer_rd(&mut lc.insts[i as usize], dst_reg);
            match target {
                CopyTarget::Inst { k, .. } => {
                    lc.insts[k as usize] = MInst::Mov { rd: dst_reg, rm: dst_reg };
                }
                CopyTarget::Edit { ek_idx, .. } => {
                    edits[ek_idx].from = edits[ek_idx].to;
                    any_edit_removed = true;
                }
            }
        }
    }
    if any_edit_removed {
        edits.retain(|e| e.from != e.to);
    }
}

/// Forwards a post-RA `Edit(Remat | RematBase | Stack -> Reg(p_src))` across an
/// immediately following `MInst::Mov { rd: p_dst, rm: p_src }` (or same-gap
/// `Edit(Reg(p_src) -> Reg(p_dst))`) whenever `p_src` is provably dead after
/// the copy (`wave11_edit_fwd_memconst_and_bitmut.lean` §1, Theorems 1-4).
fn forward_dead_edit_copies(
    lc: &mut LowerCtx,
    edits: &mut Vec<forge_codegen::Edit>,
    remat_def: &mut [u32],
    callee_saved: forge_codegen::PRegSet,
) {
    let edit_reads = |e: &forge_codegen::Edit, p: PReg| {
        e.from != e.to && (e.from == Loc::Reg(p) || matches!(e.from, Loc::RematBase(_, Some(b)) if b == p))
    };
    let edit_writes = |e: &forge_codegen::Edit, p: PReg| e.from != e.to && e.to == Loc::Reg(p);
    let is_barrier = |mi: &MInst| {
        matches!(
            mi,
            MInst::Call { .. }
                | MInst::CallInd { .. }
                | MInst::CallIndMem { .. }
                | MInst::RawCall { .. }
                | MInst::TlsAddr { .. }
                | MInst::Asm { .. }
                | MInst::MemInline { .. }
                | MInst::MemCopy256 { .. }
                | MInst::Jump { .. }
                | MInst::CondBr { .. }
                | MInst::CmpBr3 { .. }
                | MInst::JumpTable { .. }
                | MInst::Invoke { .. }
                | MInst::Ret { .. }
                | MInst::TailCall { .. }
                | MInst::TailCallInd { .. }
                | MInst::TailCallIndMem { .. }
                | MInst::Trap { .. }
        )
    };
    let is_dead_after = |lc: &LowerCtx,
                         edits: &[forge_codegen::Edit],
                         mb_end: u32,
                         block_has_invoke: bool,
                         j_start: u32,
                         mut sek: usize,
                         p_src: PReg|
     -> bool {
        for j in j_start..mb_end {
            while sek < edits.len() && edits[sek].gap < j {
                sek += 1;
            }
            while sek < edits.len() && edits[sek].gap == j {
                let e = &edits[sek];
                if edit_reads(e, p_src) {
                    return false;
                }
                if edit_writes(e, p_src) {
                    return true;
                }
                sek += 1;
            }
            let mut mj = lc.insts[j as usize];
            if matches!(mj, MInst::Mov { rd, rm } if rd == rm) {
                continue;
            }
            if matches!(mj, MInst::Asm { .. } | MInst::MemInline { .. } | MInst::MemCopy256 { .. }) {
                return false;
            }
            let mut reads = false;
            let mut defs = false;
            mj.visit_operands(&lc.call_infos, &mut |r, kind| {
                if r.as_preg() == Some(p_src) {
                    if kind == OperandKind::Use {
                        reads = true;
                    } else {
                        defs = true;
                    }
                }
            });
            if reads {
                return false;
            }
            if defs && !matches!(mj, MInst::Cmov { .. }) {
                return true;
            }
            if mj.clobbers(&lc.call_infos).is_some_and(|c| c.contains(p_src)) {
                return true;
            }
            if matches!(
                mj,
                MInst::Ret { .. }
                    | MInst::TailCall { .. }
                    | MInst::TailCallInd { .. }
                    | MInst::TailCallIndMem { .. }
            ) {
                return !callee_saved.contains(p_src);
            }
            if matches!(
                mj,
                MInst::Call { .. } | MInst::CallInd { .. } | MInst::CallIndMem { .. } | MInst::RawCall { .. } | MInst::TlsAddr { .. }
            ) {
                if block_has_invoke {
                    return false;
                }
                continue;
            }
            if is_barrier(&mj) {
                return false;
            }
        }
        false
    };

    let amode_uses_preg = |mem: AMode, p: PReg| -> bool {
        match mem {
            AMode::Base { base, .. } => base.as_preg() == Some(p),
            AMode::Index { base, index, .. } => base.as_preg() == Some(p) || index.as_preg() == Some(p),
            AMode::SlotIndex { index, .. } => index.as_preg() == Some(p),
            AMode::Slot { .. } | AMode::OutArg { .. } | AMode::InArg { .. } | AMode::Spill(_) => false,
        }
    };
    let fold_movimm_storeimm = |msz: Sz, value: u64, op: StoreOp| -> Option<(Sz, i32)> {
        let v64 = if msz == Sz::L { value & 0xffff_ffff } else { value };
        match op {
            StoreOp::B8 => Some((Sz::B, (v64 as u8) as i8 as i32)),
            StoreOp::W16 => Some((Sz::W, (v64 as u16) as i16 as i32)),
            StoreOp::L32 => Some((Sz::L, v64 as u32 as i32)),
            StoreOp::Q64 if v64 == (v64 as i32 as i64 as u64) => Some((Sz::Q, v64 as i32)),
            _ => None,
        }
    };
    let has_locs = lc.inst_locs.len() == lc.insts.len();

    let mut any_edit_removed = false;
    for mb in &lc.mblocks {
        if mb.end <= mb.start {
            continue;
        }
        let block_has_invoke = matches!(lc.insts[mb.end as usize - 1], MInst::Invoke { .. });
        let mut ek = edits.partition_point(|e| e.gap < mb.start);
        for i in mb.start..mb.end {
            while ek < edits.len() && edits[ek].gap < i {
                ek += 1;
            }
            let ek_start = ek;
            while ek < edits.len() && edits[ek].gap == i {
                ek += 1;
            }
            let ek_end = ek;
            // Wave 12.3: fold dead `Edit(Remat(MovImm) -> p_src)` or adjacent
            // dead `MInst::MovImm { rd: p_src, .. }` into `MInst::StoreImm`
            // (`wave12_pgo_epilogue_callindmem_storeimm.lean` §3, Theorems 13-22).
            if !lc.has_volatile
                && let MInst::Store { op, rs, mem } = lc.insts[i as usize]
                && matches!(op, StoreOp::B8 | StoreOp::W16 | StoreOp::L32 | StoreOp::Q64)
                && let Some(p_src) = rs.as_preg()
                && !is_xmm(p_src)
                && is_ra_preg(p_src)
                && !amode_uses_preg(mem, p_src)
            {
                let mut touched_by_gap = false;
                if ek_start < ek_end {
                    for idx in (ek_start..ek_end).rev() {
                        let e = edits[idx];
                        if e.from == e.to {
                            continue;
                        }
                        if e.class == RegClass::Int
                            && e.to == Loc::Reg(p_src)
                            && let Loc::Remat(v) = e.from
                        {
                            touched_by_gap = true;
                            let di = remat_def.get(v as usize).copied().unwrap_or(NONE);
                            if let Some(MInst::MovImm { sz: msz, value, .. }) = lc.insts.get(di as usize).copied()
                                && let Some((sz, imm)) = fold_movimm_storeimm(msz, value, op)
                                && is_dead_after(lc, edits, mb.end, block_has_invoke, i + 1, ek_end, p_src)
                            {
                                lc.insts[i as usize] = MInst::StoreImm { sz, imm, mem };
                                edits[idx].from = edits[idx].to;
                                any_edit_removed = true;
                            }
                            break;
                        }
                        if edit_reads(&e, p_src) || edit_writes(&e, p_src) {
                            touched_by_gap = true;
                            break;
                        }
                    }
                }
                if !touched_by_gap && i > mb.start {
                    // Walk back across any already-elided self-move no-ops (with no edits on `p_src`)
                    // to find an adjacent `MInst::MovImm { rd: p_src, .. }`.
                    let mut prev = i - 1;
                    while prev > mb.start
                        && matches!(lc.insts[prev as usize], MInst::Mov { rd, rm } if rd == rm)
                        && !edits[..ek_start].iter().rev().take_while(|e| e.gap >= prev).any(|e| e.gap == prev && (edit_reads(e, p_src) || edit_writes(e, p_src)))
                    {
                        prev -= 1;
                    }
                    if let MInst::MovImm { sz: msz, rd, value } = lc.insts[prev as usize]
                        && rd == rs
                        && let Some((sz, imm)) = fold_movimm_storeimm(msz, value, op)
                        && is_dead_after(lc, edits, mb.end, block_has_invoke, i + 1, ek_end, p_src)
                    {
                        if remat_def.contains(&prev) {
                            let saved = lc.insts.len() as u32;
                            lc.insts.push(lc.insts[prev as usize]);
                            if has_locs {
                                lc.inst_locs.push(0);
                            }
                            for d in remat_def.iter_mut() {
                                if *d == prev {
                                    *d = saved;
                                }
                            }
                        }
                        lc.insts[prev as usize] = MInst::Mov { rd, rm: rd };
                        lc.insts[i as usize] = MInst::StoreImm { sz, imm, mem };
                    }
                }
                continue;
            }
            if ek_start == ek_end {
                continue;
            }
            let MInst::Mov { rd, rm } = lc.insts[i as usize] else {
                continue;
            };
            if rd == rm {
                continue;
            }
            let (Some(p_dst), Some(p_src)) = (rd.as_preg(), rm.as_preg()) else {
                continue;
            };
            if p_dst == p_src || is_xmm(p_dst) || is_xmm(p_src) || !is_ra_preg(p_dst) || !is_ra_preg(p_src) {
                continue;
            }
            // Scan edits at `gap == i` backwards for a producer of `p_src` with no
            // later same-gap read/write of `p_src` or `p_dst`.
            for idx in (ek_start..ek_end).rev() {
                let e = edits[idx];
                if e.from == e.to {
                    continue;
                }
                if e.class == RegClass::Int
                    && e.to == Loc::Reg(p_src)
                    && matches!(e.from, Loc::Remat(_) | Loc::RematBase(..) | Loc::Stack(_))
                {
                    if is_dead_after(lc, edits, mb.end, block_has_invoke, i + 1, ek_end, p_src) {
                        edits[idx].to = Loc::Reg(p_dst);
                        lc.insts[i as usize] = MInst::Mov { rd, rm: rd };
                    }
                    break;
                }
                if edit_reads(&e, p_src) || edit_writes(&e, p_src) || edit_reads(&e, p_dst) || edit_writes(&e, p_dst) {
                    break;
                }
            }
        }
        // Also handle same-gap `Edit(Remat|RematBase|Stack -> p_src)` followed by
        // `Edit(p_src -> p_dst)` at the same gap when `p_src` is dead afterwards.
        let mut ek2 = edits.partition_point(|e| e.gap < mb.start);
        while ek2 < edits.len() && edits[ek2].gap < mb.end {
            let gap = edits[ek2].gap;
            let g_start = ek2;
            while ek2 < edits.len() && edits[ek2].gap == gap {
                ek2 += 1;
            }
            let g_end = ek2;
            if g_end - g_start < 2 {
                continue;
            }
            for a in g_start..g_end - 1 {
                let ea = edits[a];
                if ea.from == ea.to
                    || ea.class != RegClass::Int
                    || !matches!(ea.from, Loc::Remat(_) | Loc::RematBase(..) | Loc::Stack(_))
                {
                    continue;
                }
                let Loc::Reg(p_src) = ea.to else { continue };
                if is_xmm(p_src) || !is_ra_preg(p_src) {
                    continue;
                }
                let eb = edits[a + 1];
                if eb.from != Loc::Reg(p_src) || eb.class != RegClass::Int {
                    continue;
                }
                let Loc::Reg(p_dst) = eb.to else { continue };
                if p_dst == p_src || is_xmm(p_dst) || !is_ra_preg(p_dst) {
                    continue;
                }
                let mut rest_decided = false;
                let mut dead = false;
                for ec in &edits[a + 2..g_end] {
                    if edit_reads(ec, p_src) {
                        rest_decided = true;
                        dead = false;
                        break;
                    }
                    if edit_writes(ec, p_src) {
                        rest_decided = true;
                        dead = true;
                        break;
                    }
                }
                if !rest_decided {
                    dead = is_dead_after(lc, edits, mb.end, block_has_invoke, gap, g_end, p_src);
                }
                if dead {
                    edits[a].to = Loc::Reg(p_dst);
                    edits[a + 1].from = edits[a + 1].to;
                    any_edit_removed = true;
                }
            }
        }
    }
    if any_edit_removed {
        edits.retain(|e| e.from != e.to);
    }
}

/// Wave 21.4: Elide redundant same-slot integer spill stores
/// (`Edit(Stack(s) -> Reg(p)) ... Edit(Reg(p) -> Stack(s))`) within a basic
/// block whenever neither `p` nor spill slot `s` is modified in between.
/// Verified in `wave21_fsched_promote_uext_spill.lean` §4 (T20–T24).
fn elide_redundant_spill_stores(lc: &LowerCtx, edits: &mut Vec<forge_codegen::Edit>) {
    if edits.len() < 2 {
        return;
    }
    let mut any_removed = false;
    for mb in &lc.mblocks {
        if mb.start == mb.end {
            continue;
        }
        let mut reg_from_spill: [Option<u32>; 16] = [None; 16];
        let mut ek = edits.partition_point(|e| e.gap < mb.start);
        for i in mb.start..mb.end {
            while ek < edits.len() && edits[ek].gap == i {
                let e = edits[ek];
                if e.from != e.to {
                    if e.class == RegClass::Int {
                        match (e.from, e.to) {
                            (Loc::Stack(s), Loc::Reg(p)) if (p.0 as usize) < 16 => {
                                reg_from_spill[p.0 as usize] = Some(s);
                            }
                            (Loc::Reg(p), Loc::Stack(s)) if (p.0 as usize) < 16 => {
                                if reg_from_spill[p.0 as usize] == Some(s) {
                                    edits[ek].from = edits[ek].to;
                                    any_removed = true;
                                } else {
                                    for slot in &mut reg_from_spill {
                                        if *slot == Some(s) {
                                            *slot = None;
                                        }
                                    }
                                }
                            }
                            (Loc::Reg(src), Loc::Reg(dst))
                                if (src.0 as usize) < 16 && (dst.0 as usize) < 16 =>
                            {
                                reg_from_spill[dst.0 as usize] = reg_from_spill[src.0 as usize];
                            }
                            _ => {
                                if let Loc::Reg(p) = e.to
                                    && (p.0 as usize) < 16
                                {
                                    reg_from_spill[p.0 as usize] = None;
                                }
                                if let Loc::Stack(s) = e.to {
                                    for slot in &mut reg_from_spill {
                                        if *slot == Some(s) {
                                            *slot = None;
                                        }
                                    }
                                }
                            }
                        }
                    } else {
                        if let Loc::Reg(p) = e.to
                            && (p.0 as usize) < 16
                        {
                            reg_from_spill[p.0 as usize] = None;
                        }
                        if let Loc::Stack(s) = e.to {
                            // Conservatively clear up to 4 contiguous 8B units (YMM vector spill).
                            for slot in &mut reg_from_spill {
                                if let Some(sv) = *slot
                                    && sv >= s
                                    && sv < s.saturating_add(4)
                                {
                                    *slot = None;
                                }
                            }
                        }
                    }
                }
                ek += 1;
            }
            let mi = lc.insts[i as usize];
            if matches!(mi, MInst::Asm { .. }) {
                reg_from_spill = [None; 16];
                continue;
            }
            if let Some(clob) = mi.clobbers(&lc.call_infos) {
                for p in clob.iter() {
                    if (p.0 as usize) < 16 {
                        reg_from_spill[p.0 as usize] = None;
                    }
                }
            }
            if let MInst::Mov { rd, rm } = mi
                && let (Some(dp), Some(sp)) = (rd.as_preg(), rm.as_preg())
                && (dp.0 as usize) < 16
                && (sp.0 as usize) < 16
            {
                reg_from_spill[dp.0 as usize] = reg_from_spill[sp.0 as usize];
            } else {
                let mut mi_copy = mi;
                mi_copy.visit_operands(&lc.call_infos, &mut |r, k| {
                    if k != OperandKind::Use
                        && let Some(p) = r.as_preg()
                        && (p.0 as usize) < 16
                    {
                        reg_from_spill[p.0 as usize] = None;
                    }
                });
            }
            match mi {
                MInst::Store { mem: AMode::Spill(s), .. }
                | MInst::StoreImm { mem: AMode::Spill(s), .. }
                | MInst::AluMem { mem: AMode::Spill(s), .. }
                | MInst::AluMemImm { mem: AMode::Spill(s), .. }
                | MInst::VHalfHiStore { mem: AMode::Spill(s), .. }
                | MInst::VexMaskStore { mem: AMode::Spill(s), .. }
                | MInst::EvexMaskStore { mem: AMode::Spill(s), .. } => {
                    for slot in &mut reg_from_spill {
                        if let Some(sv) = *slot
                            && sv >= s
                            && sv < s.saturating_add(4)
                        {
                            *slot = None;
                        }
                    }
                }
                _ => {}
            }
        }
    }
    if any_removed {
        edits.retain(|e| e.from != e.to);
    }
}

/// Backward-folds a post-RA GPR copy (`Edit(Reg(s) -> Reg(d))` at gap `i` or
/// adjacent `MInst::Mov { rd: d, rm: s }`) directly into an immediately
/// following 3-address-capable instruction that unconditionally overwrites `d`
/// (`wave10_continuity_copyeq_and_fold.lean` §4, Theorems 20-22).
fn backward_fold_copies(lc: &mut LowerCtx, edits: &mut Vec<forge_codegen::Edit>) {
    let is_gpr_load = |op: LoadOp| {
        matches!(
            op,
            LoadOp::U8
                | LoadOp::U16
                | LoadOp::U32
                | LoadOp::S8L
                | LoadOp::S8Q
                | LoadOp::S16L
                | LoadOp::S16Q
                | LoadOp::S32Q
                | LoadOp::Q64
                | LoadOp::Be32
                | LoadOp::Be64
        )
    };
    let amode_subst = |mem: &mut AMode, old: Reg, new: Reg| -> bool {
        let mut changed = false;
        match mem {
            AMode::Base { base, .. } => {
                if *base == old {
                    *base = new;
                    changed = true;
                }
            }
            AMode::Index { base, index, .. } => {
                if *base == old {
                    *base = new;
                    changed = true;
                }
                if *index == old {
                    *index = new;
                    changed = true;
                }
            }
            AMode::SlotIndex { index, .. } => {
                if *index == old {
                    *index = new;
                    changed = true;
                }
            }
            AMode::Slot { .. } | AMode::OutArg { .. } | AMode::InArg { .. } | AMode::Spill(_) => {}
        }
        changed
    };
    let try_fold = |mi: &mut MInst, pd: PReg, ps: PReg, flags_live: bool| -> bool {
        let rd_reg = Reg::preg(pd);
        let rs_reg = Reg::preg(ps);
        match mi {
            MInst::AluImm { op: op @ (AluOp::Add | AluOp::Sub), sz: Sz::L | Sz::Q, flags: false, rd, rn, imm }
                if *rd == rd_reg && *rn == rd_reg && !flags_live && (*op == AluOp::Add || *imm != i32::MIN) =>
            {
                *rn = rs_reg;
                true
            }
            MInst::AluImm { op: AluOp::Imul, sz: Sz::L | Sz::Q, rd, rn, .. }
                if *rd == rd_reg && *rn == rd_reg =>
            {
                *rn = rs_reg;
                true
            }
            MInst::Alu { op: AluOp::Add, sz: Sz::L | Sz::Q, flags: false, rd, rn, rm }
                if *rd == rd_reg && !flags_live && (*rn == rd_reg || *rm == rd_reg) =>
            {
                if *rn == rd_reg {
                    *rn = rs_reg;
                }
                if *rm == rd_reg {
                    *rm = rs_reg;
                }
                true
            }
            MInst::ShiftImm { op: ShOp::Shl, sz: Sz::L | Sz::Q, rd, rn, amt }
                if *rd == rd_reg && *rn == rd_reg && !flags_live && (1..=3).contains(amt) =>
            {
                *rn = rs_reg;
                true
            }
            MInst::Ext { rd, rn, .. } if *rd == rd_reg && *rn == rd_reg => {
                *rn = rs_reg;
                true
            }
            MInst::Lea { sz: Sz::L | Sz::Q, rd, mem } if *rd == rd_reg => {
                amode_subst(mem, rd_reg, rs_reg)
            }
            MInst::LeaIndex { sz: Sz::L | Sz::Q, rd, index, .. }
                if *rd == rd_reg && *index == rd_reg =>
            {
                *index = rs_reg;
                true
            }
            MInst::Load { op, rd, mem } if is_gpr_load(*op) && *rd == rd_reg => {
                amode_subst(mem, rd_reg, rs_reg)
            }
            MInst::Bmi { rd, rn, rm, .. }
                if *rd == rd_reg && (*rn == rd_reg || *rm == rd_reg) =>
            {
                if *rn == rd_reg {
                    *rn = rs_reg;
                }
                if *rm == rd_reg {
                    *rm = rs_reg;
                }
                true
            }
            MInst::BmiUn { rd, rn, .. } | MInst::Rorx { rd, rn, .. }
                if *rd == rd_reg && *rn == rd_reg =>
            {
                *rn = rs_reg;
                true
            }
            _ => false,
        }
    };

    let mut flags_after_blk = Vec::new();
    let mut any_edit_removed = false;
    for mb in &lc.mblocks {
        if mb.end <= mb.start {
            continue;
        }
        let len = (mb.end - mb.start) as usize;
        flags_after_blk.clear();
        flags_after_blk.resize(len, false);
        let mut live = false;
        for k in (0..len).rev() {
            flags_after_blk[k] = live;
            let mi = lc.insts[mb.start as usize + k];
            live = mi.reads_flags() || (live && mi.keeps_flags());
        }
        let mut ek = edits.partition_point(|e| e.gap < mb.start);
        for i in mb.start..mb.end {
            while ek < edits.len() && edits[ek].gap < i {
                ek += 1;
            }
            let ek_start = ek;
            while ek < edits.len() && edits[ek].gap == i {
                ek += 1;
            }
            let ek_end = ek;
            let fl = flags_after_blk[(i - mb.start) as usize];
            if ek_start < ek_end {
                let mut blocked_read = 0u16;
                let mut blocked_write = 0u16;
                for idx in (ek_start..ek_end).rev() {
                    let e = edits[idx];
                    if e.from == e.to {
                        continue;
                    }
                    if e.class == RegClass::Int
                        && let (Loc::Reg(ps), Loc::Reg(pd)) = (e.from, e.to)
                        && ps != pd
                        && !is_xmm(ps)
                        && !is_xmm(pd)
                    {
                        let (sh, dh) = (hw(ps), hw(pd));
                        if sh != RSPH
                            && dh != RSPH
                            && (blocked_read & (1u16 << dh)) == 0
                            && (blocked_write & (1u16 << dh)) == 0
                            && (blocked_write & (1u16 << sh)) == 0
                            && try_fold(&mut lc.insts[i as usize], pd, ps, fl)
                        {
                            edits[idx].from = edits[idx].to;
                            any_edit_removed = true;
                            break;
                        }
                    }
                    match e.from {
                        Loc::Reg(r) | Loc::RematBase(_, Some(r)) if !is_xmm(r) => {
                            blocked_read |= 1u16 << hw(r);
                        }
                        Loc::Scratch if e.class == RegClass::Int => {
                            blocked_read |= 1u16 << R11H;
                        }
                        _ => {}
                    }
                    match e.to {
                        Loc::Reg(r) if !is_xmm(r) => {
                            blocked_write |= 1u16 << hw(r);
                        }
                        Loc::Scratch if e.class == RegClass::Int => {
                            blocked_write |= 1u16 << R11H;
                        }
                        _ => {}
                    }
                }
            } else if i > mb.start
                && let MInst::Mov { rd, rm } = lc.insts[i as usize - 1]
                && rd != rm
                && let (Some(pd), Some(ps)) = (rd.as_preg(), rm.as_preg())
                && !is_xmm(pd)
                && !is_xmm(ps)
                && hw(pd) != RSPH
                && hw(ps) != RSPH
                && try_fold(&mut lc.insts[i as usize], pd, ps, fl)
            {
                lc.insts[i as usize - 1] = MInst::Mov { rd, rm: rd };
            }
        }
    }
    if any_edit_removed {
        edits.retain(|e| e.from != e.to);
    }
}

/// Finds the blocks that only compare two integers (or one with an
/// immediate) and branch on the result, with no moves of the allocator in
/// them: the test of a loop laid out with its test at the bottom, entered by
/// a jump to that test. A jump to such a block that would fall through to
/// one of the branch's targets is emitted as a copy of the test instead
/// (`Emitter::entry_test`), as a rotated loop: the entry costs no taken
/// branch, and a loop that does not run at all skips it with one.
fn entry_tests(lc: &LowerCtx, ec: &mut EmitCtx) {
    ec.entry_tests.clear();
    ec.entry_tests.resize(lc.num_mblock_ids as usize, NONE);
    let edits = &ec.ra_out.edits;
    for mb in &lc.mblocks {
        let i = mb.start as usize;
        if mb.end as usize != i + 2 || mb.id as usize >= ec.entry_tests.len() {
            continue;
        }
        let test = matches!(lc.insts[i], MInst::Cmp { .. } | MInst::CmpImm { .. } | MInst::Test { .. } | MInst::TestImm { .. });
        if !test || !matches!(lc.insts[i + 1], MInst::CondBr { .. }) || ec.dead_inst[i] || ec.dead_inst[i + 1] {
            continue;
        }
        let k = edits.partition_point(|e| e.gap < mb.start);
        if edits.get(k).is_some_and(|e| e.gap < mb.end) {
            continue;
        }
        ec.entry_tests[mb.id as usize] = i as u32;
    }
}

/// Emits the function, relaxes its branches, aligns loop headers and aligned
/// `asm!` blocks, and resolves them.
fn emit_relaxed(
    lc: &LowerCtx,
    ec: &mut EmitCtx,
    frame: &Frame,
    slot_off: &[u64],
    short_br: &mut Vec<bool>,
    darwin: bool,
    shrink: Option<&shrink_wrap::ShrinkWrapPlan>,
) -> R<(u32, EmittedCallSites, u32)> {
    let fast = lc.fast;
    // Try half-width jump tables. Before relaxation the entire function is
    // an upper bound on every table displacement, except for up to 31 bytes
    // of padding per loop header. Inline asm already reserved its padding.
    // Re-emit only oversized dispatchers, before any fixups are applied.
    // A table in another section has no function-local distance bound.
    ec.short_tables = !ec.relocatable_jump_tables && !fast && !lc.jt_targets.is_empty();
    let mut emitted = emit_once(lc, ec, frame, slot_off, &[], darwin, shrink)?;
    if ec.short_tables {
        let headers = ec.loop_header_of.iter().filter(|&&l| l != NONE).count();
        // Bound the last table's base, not its end: entries point back
        // into the code. Include inter-table padding in the same order as
        // final emission.
        let mut bound = ec.code.len() + 31 * headers;
        let too_far = ec.jt_tables.iter().any(|&(_, _, len)| {
            let base = bound.next_multiple_of(4);
            bound = base + 2 * len as usize;
            base > 1 << 15
        });
        if too_far {
            ec.short_tables = false;
            emitted = emit_once(lc, ec, frame, slot_off, &[], darwin, shrink)?;
        }
    }
    let (num_insts, mut call_sites, num_branches) = emitted;
    let loop_align = if !fast {
        thread_jumps(ec);
        if !relax_env().0 {
            relax(ec, &mut call_sites);
        }
        if relax_env().1 {
            resolve(ec)?;
            // The same function emitted with the same branches short must be
            // the same bytes.
            let code = ec.code.clone();
            let labels = ec.label_off.clone();
            let relocs: Vec<u32> = ec.relocs.iter().map(|r| r.offset).collect();
            short_br.clear();
            short_br.resize(num_branches as usize, false);
            for fx in ec.fixups.iter() {
                if fx.ord != NONE && fx.kind == FixKind::Rel8 {
                    short_br[fx.ord as usize] = true;
                }
            }
            let again = emit_once(lc, ec, frame, slot_off, short_br, darwin, shrink)?;
            thread_jumps(ec);
            resolve(ec)?;
            let same = code == ec.code
                && labels == ec.label_off
                && relocs.iter().copied().eq(ec.relocs.iter().map(|r| r.offset))
                && call_sites == again.1
                && again.2 == num_branches;
            if !same {
                return err(format!(
                    "branch relaxation: compacted code ({} bytes) differs from the code emitted short ({} bytes)",
                    code.len(),
                    ec.code.len()
                ));
            }
        }
        let min_off = if lc.win64 && frame.needs_frame && ec.seh_record.len() >= 2 {
            u32::from(ec.seh_record[1])
        } else if needs_dwarf_cfi(frame) {
            ec.prologue_end
        } else if let Some(p) = shrink {
            ec.label_off[lc.mblocks[p.post_blocks[0]].id as usize]
        } else {
            0
        };
        // Every label offset read after this point by something other than a
        // fixup: jump-table entries, landing pads and the shrink-wrapped
        // prologue / first post-prologue block. Funclet EH (`ec.eh`) exports
        // every block offset (`EhOut::block_off`), so it keeps the
        // all-labels pin set.
        let pins: Option<Vec<u32>> = if ec.eh.is_some() {
            None
        } else {
            let lo = |l: u32| ec.label_off[ec.forward[l as usize] as usize];
            let mut v: Vec<u32> = lc.jt_targets.iter().map(|&b| lo(b)).collect();
            v.extend(call_sites.iter().map(|&(_, _, pad, _)| lo(pad)));
            if let Some(p) = shrink {
                v.push(ec.label_off[p.prologue_label as usize]);
                if let Some(&b) = p.post_blocks.first() {
                    v.push(ec.label_off[lc.mblocks[b].id as usize]);
                }
            }
            Some(v)
        };
        let cond_tail = !darwin && !lc.win64 && !frame.win64;
        fold_trivial_jumps(ec, &mut call_sites, min_off, pins.as_deref(), cond_tail);
        align_loops(lc, ec, &mut call_sites, min_off)
    } else {
        0
    };
    let asm_align = place_aligned_asm(ec);
    resolve(ec)?;
    Ok((num_insts, call_sites, loop_align.max(asm_align)))
}

/// (`FORGE_NO_RELAX`, `FORGE_RELAX_VERIFY`).
fn relax_env() -> (bool, bool) {
    static ENV: std::sync::OnceLock<(bool, bool)> = std::sync::OnceLock::new();
    *ENV.get_or_init(|| (std::env::var_os("FORGE_NO_RELAX").is_some(), std::env::var_os("FORGE_RELAX_VERIFY").is_some()))
}

/// One emission of the body: `(instructions, call sites, branches to labels)`.
fn emit_once(
    lc: &LowerCtx,
    ec: &mut EmitCtx,
    frame: &Frame,
    slot_off: &[u64],
    short_br: &[bool],
    darwin: bool,
    shrink: Option<&shrink_wrap::ShrinkWrapPlan>,
) -> R<(u32, EmittedCallSites, u32)> {
    let total_labels = shrink.map_or(lc.num_mblock_ids as usize, |p| p.total_labels);
    ec.prologue_end = 0;
    ec.cfi_rows.clear();
    ec.code.clear();
    ec.fixups.clear();
    ec.relocs.clear();
    ec.pool.clear();
    ec.pool_fix.clear();
    ec.value_tables.clear();
    ec.jt_tables.clear();
    ec.unwind_barriers.clear();
    ec.call_offs.clear();
    ec.asm_pads.clear();
    ec.lines.clear();
    ec.label_off.clear();
    ec.label_off.resize(total_labels, NONE);
    ec.loop_header_of.clear();
    ec.loop_header_of.resize(total_labels, NONE);
    ec.label_falls_in.clear();
    ec.label_falls_in.resize(total_labels, false);
    let mut em = Emitter {
        seh_record: &mut ec.seh_record,
        prologue_end: &mut ec.prologue_end,
        cfi_rows: &mut ec.cfi_rows,
        insts: &lc.insts,
        infos: &lc.call_infos,
        asm: &lc.asm,
        call_locs: &lc.call_locs,
        inst_locs: if lc.inst_locs.len() == lc.insts.len() { &lc.inst_locs } else { &[] },
        cur_row: 0,
        lines: &mut ec.lines,
        remat_def: &ec.remat_def,
        table_values: &lc.table_values,
        short_tables: ec.short_tables,
        consts512: &lc.consts512,
        consts256: &lc.consts256,
        value_tables: &mut ec.value_tables,
        jt_tables: &mut ec.jt_tables,
        code: &mut ec.code,
        fixups: &mut ec.fixups,
        relocs: &mut ec.relocs,
        pool: &mut ec.pool,
        pool_fix: &mut ec.pool_fix,
        unwind_barriers: &mut ec.unwind_barriers,
        call_offs: &mut ec.call_offs,
        asm_pads: &mut ec.asm_pads,
        frame,
        slot_off,
        bound: vec![NONE; total_labels],
        scratch_busy: false,
        gap_flags_live: true,
        xscratch_busy: false,
        xscratch_mask: None,
        r11_const: None,
        zero_regs: 0,
        u8_regs: 0,
        u32_regs: 0,
        reg_const: [None; 16],
        reg_eq: [0; 16],
        last_flags: None,
        zero_hi64_xmms: 0,
        zero_hi128_xmms: 0,
        vec_eq: [0; 16],
        zero_xmms: 0,
        vpermb_mask: None,
        compress_mask: None,
        rsp_bias: 0,
        num_insts: 0,
        darwin,
        last_call: (NONE, 0),
        call_sites: Vec::new(),
        short_br,
        br_ord: 0,
        trap_at: NONE,
        epilogue_at: NONE,
        epilogue_len: 0,
        epilogue_vzero_at: NONE,
        epilogue_vzero_len: 0,
        dirty_upper: false,
        cold: false,
        cur_src_block: NONE,
        dead_end: NONE,
        setcc_zeroed: false,
        last_spill: None,
        in_pre_prologue: false,
        min_size: lc.min_size,
        loop_header_of: &mut ec.loop_header_of,
        label_falls_in: &mut ec.label_falls_in,
        loop_of: &lc.loop_of,
        loop_parent: &lc.loop_parent,
        u64tof_stubs: Vec::new(),
        fminmax_stubs: Vec::new(),
        ftoint_stubs: Vec::new(),
        allow_cold_stubs: true,
        entry_tests: &ec.entry_tests,
        last_fuse_start: NONE,
        last_fuse_end: NONE,
        carry_live: true,
    };
    emit_body(
        &mut em,
        lc,
        &ec.ra_out,
        &ec.forward,
        &mut ec.label_off,
        &mut ec.live_blocks,
        &ec.scratch_bool,
        shrink,
        &ec.dead_inst,
        &ec.dirty_upper,
    )?;
    // Offsets recorded while emitting are `u32` and narrowed displacements
    // `i32`; relaxation and folding only shrink the code afterwards, so the
    // size has to be bounded here, before they run (and again in `finish`).
    if em.code.len() > i32::MAX as usize {
        return err("function too large: code exceeds 2 GiB");
    }
    Ok((em.num_insts, std::mem::take(&mut em.call_sites), em.br_ord))
}

/// Threads branches and jump-table entries past unconditional `jmp`
/// trampolines (`jmp L1` -> `L1: jmp L2` becomes `jmp L2`).
///
/// Preserves `FORGE_RELAX_VERIFY=1`: any backward branch to an already-emitted
/// `jmp` is emitted with an ordinal (not pre-shortened to `Rel8` in
/// `emit_body`), so both unrelaxed and `short_br` emissions thread the exact
/// same fixups.
fn thread_jumps(ec: &mut EmitCtx) -> bool {
    let target_of = |ec: &EmitCtx, fx: &Fixup| {
        if fx.label != NONE {
            ec.label_off[ec.forward[fx.label as usize] as usize]
        } else {
            fx.target
        }
    };
    let mut jumps: Vec<(u32, u32)> = Vec::new();
    for (k, fx) in ec.fixups.iter().enumerate() {
        if fx.jt_base != NONE {
            continue;
        }
        let is_jmp = match fx.kind {
            FixKind::Jmp32 => fx.at >= 1 && ec.code[fx.at as usize - 1] == 0xE9,
            FixKind::Rel8 => fx.at >= 1 && ec.code[fx.at as usize - 1] == 0xEB,
            _ => false,
        };
        if is_jmp {
            jumps.push((fx.at - 1, k as u32));
        }
    }
    if jumps.is_empty() {
        return false;
    }
    jumps.sort_unstable_by_key(|&(start, _)| start);
    let mut changed = false;
    for i in 0..ec.fixups.len() {
        let fx = ec.fixups[i];
        if fx.label == NONE {
            continue;
        }
        let fx_start = match fx.kind {
            FixKind::Jmp32 | FixKind::Rel8 => fx.at - 1,
            FixKind::Jcc32 => fx.at - 2,
            FixKind::Rel32 => NONE,
        };
        let mut t = target_of(ec, &fx);
        if t == NONE {
            continue;
        }
        let mut via = NONE;
        for _ in 0..16 {
            let Ok(pos) = jumps.binary_search_by_key(&t, |&(start, _)| start) else { break };
            let g_idx = jumps[pos].1;
            if g_idx as usize == i {
                break;
            }
            let g = ec.fixups[g_idx as usize];
            let d = target_of(ec, &g);
            if d == NONE || d == t || d == fx_start {
                break;
            }
            t = d;
            via = g_idx;
        }
        if via == NONE {
            continue;
        }
        if fx.kind == FixKind::Rel8 && !(-128..=127).contains(&(t as i64 - (fx.at as i64 + 1))) {
            continue;
        }
        let g = ec.fixups[via as usize];
        ec.fixups[i].label = g.label;
        ec.fixups[i].target = g.target;
        changed = true;
    }
    changed
}

/// Sorted code offsets something may enter other than by fallthrough: every
/// fixup target plus `pins` (`Some`: exact; `None`: every bound label).
fn referenced_offsets(ec: &EmitCtx, pins: Option<&[u32]>) -> Vec<u32> {
    let mut v: Vec<u32> = match pins {
        Some(p) => p.iter().copied().filter(|&x| x != NONE).collect(),
        None => ec.label_off.iter().copied().filter(|&x| x != NONE).collect(),
    };
    for fx in &ec.fixups {
        let t = if fx.label != NONE { ec.label_off[ec.forward[fx.label as usize] as usize] } else { fx.target };
        if t != NONE {
            v.push(t);
        }
    }
    v.sort_unstable();
    v.dedup();
    v
}

/// Removes fallthrough jumps (`jmp +0` to the immediately following
/// instruction) and folds `jcc 1f; jmp L; 1:` into `j!cc L` after branch
/// relaxation. Only deletes bytes (strictly shortening all `Rel8` spans) and
/// runs before `align_loops` and `resolve`.
///
/// `pins` names every code offset that something other than a fixup enters
/// (jump-table entries, landing pads, the shrink-wrap prologue). `Some`
/// makes the "nothing else enters the `jmp`" test exact: a block label that
/// no fixup and no pin references is entered only by fallthrough from the
/// `jcc` right before it (`wave26_jump_fold_and_spill_fwd.lean` §1). `None`
/// keeps the conservative test (every block label counts as a reference).
///
/// When the `jcc` is short and `L` is out of rel8 reach from it, the pair
/// `7x rel8; E9 rel32` (7B) becomes one `0F 8x^1 rel32` (6B): one byte and
/// one taken branch fewer on the not-taken path (`wave26` §2).
/// Widening runs only below this function size. `align_loops` adds at most
/// 31 bytes per loop header and there is at most one header per code byte,
/// so the final code is under `32 * WIDEN_MAX_CODE = 2^31` bytes and every
/// widened rel32 stays in reach (`resolve` also refuses any that would not).
const WIDEN_MAX_CODE: u32 = 1 << 26;

fn fold_trivial_jumps(
    ec: &mut EmitCtx,
    call_sites: &mut [(u32, u32, u32, bool)],
    min_off: u32,
    pins: Option<&[u32]>,
    cond_tail: bool,
) -> u32 {
    let target_of = |ec: &EmitCtx, fx: &Fixup| {
        if fx.label != NONE {
            ec.label_off[ec.forward[fx.label as usize] as usize]
        } else {
            fx.target
        }
    };
    let jmp_span = |code: &[u8], fx: &Fixup| -> Option<(u32, u32)> {
        if fx.jt_base != NONE || fx.at == 0 {
            return None;
        }
        match fx.kind {
            FixKind::Jmp32 if code[fx.at as usize - 1] == 0xE9 => Some((fx.at - 1, fx.at + 4)),
            FixKind::Rel8 if code[fx.at as usize - 1] == 0xEB => Some((fx.at - 1, fx.at + 1)),
            _ => None,
        }
    };
    let jcc_span = |code: &[u8], fx: &Fixup| -> Option<(u32, u32, bool)> {
        if fx.jt_base != NONE || fx.label == NONE {
            return None;
        }
        match fx.kind {
            FixKind::Jcc32 if fx.at >= 2 && code[fx.at as usize - 2] == 0x0F && (code[fx.at as usize - 1] & 0xF0) == 0x80 => {
                Some((fx.at - 2, fx.at + 4, false))
            }
            FixKind::Rel8 if fx.at >= 1 && (code[fx.at as usize - 1] & 0xF0) == 0x70 => {
                Some((fx.at - 1, fx.at + 1, true))
            }
            _ => None,
        }
    };

    let code_len = ec.code.len() as u32;
    let mut removed_fix = vec![false; ec.fixups.len()];
    // `jcc` fixups already retargeted by a fold (not reused by another).
    let mut modified_fix = vec![false; ec.fixups.len()];
    // Sorted non-overlapping byte ranges `(start, end)` to delete from `ec.code`.
    let mut spans: Vec<(u32, u32)> = Vec::new();
    let mut targets_sorted: Option<Vec<u32>> = None;
    // Offsets (pre-compaction) of old `jcc` targets that become fallthrough.
    let mut falls_in: Vec<u32> = Vec::new();
    // `(j_start, j_end)` of every folded hop, whose line rows are fixed up below.
    let mut line_spans: Vec<(u32, u32)> = Vec::new();

    for i in 0..ec.fixups.len() {
        let j = ec.fixups[i];
        let Some((j_start, j_end)) = jmp_span(&ec.code, &j) else { continue };
        if j_start < min_off || j_end >= code_len {
            continue;
        }
        let j_tgt = target_of(ec, &j);
        if j_tgt == NONE {
            continue;
        }
        // Case 1: fallthrough jump (`jmp` directly to the next instruction).
        if j_tgt == j_end {
            removed_fix[i] = true;
            spans.push((j_start, j_end));
            continue;
        }
        // Case 2: `jcc j_end; jmp L; j_end:` -> `j!cc L` when nothing else
        // enters `j_start`.
        if i == 0 || removed_fix[i - 1] || j_tgt == j_start {
            continue;
        }
        let c = ec.fixups[i - 1];
        let Some((c_start, c_end, c_short)) = jcc_span(&ec.code, &c) else { continue };
        if c_end != j_start || target_of(ec, &c) != j_end {
            continue;
        }
        // Short `jcc` whose inverted target is out of rel8 reach: widen it
        // to rel32 in place of the `E9 rel32` (only when that saves bytes).
        let mut widen = false;
        if c_short {
            let new_disp = if j_tgt >= j_end {
                j_tgt as i64 - j_end as i64
            } else {
                j_tgt as i64 - c_end as i64
            };
            if !(-128..=127).contains(&new_disp) {
                // `WIDEN_MAX_CODE` keeps every widened rel32 in reach after
                // `align_loops` padding (`wave26` `widen_fits_after_padding`).
                if pins.is_none() || j.kind != FixKind::Jmp32 || j_end - j_start != 5 || ec.code.len() >= WIDEN_MAX_CODE as usize {
                    continue;
                }
                widen = true;
            }
        }
        let referenced = targets_sorted.get_or_insert_with(|| referenced_offsets(ec, pins));
        if referenced.binary_search(&j_start).is_ok() {
            continue;
        }
        // A block label at `j_start` may carry a CFI row (a state restore);
        // keep such hops so no row moves onto another block's code.
        if pins.is_some() && ec.cfi_rows.iter().any(|&(at, _)| (j_start..j_end).contains(&at)) {
            continue;
        }
        if widen {
            // `7x rel8; E9 rel32` -> `0F 8(x^1) rel32`; the last byte of the
            // old `jmp` is deleted.
            let cc = ec.code[c_start as usize] & 0x0F;
            let at = c_start as usize;
            ec.code[at] = 0x0F;
            ec.code[at + 1] = 0x80 | (cc ^ 1);
            ec.code[at + 2..at + 6].fill(0);
            ec.fixups[i - 1].at = c_start + 2;
            ec.fixups[i - 1].kind = FixKind::Jcc32;
            ec.fixups[i - 1].label = j.label;
            ec.fixups[i - 1].target = j.target;
            modified_fix[i - 1] = true;
            removed_fix[i] = true;
            spans.push((c_start + 6, j_end));
            falls_in.push(j_end);
            line_spans.push((j_start, j_end));
            // The old `jmp`'s offset is now inside the widened `jcc`: move
            // its (unreferenced) label to the next instruction, where the
            // plain fold leaves it too.
            for l in ec.label_off.iter_mut() {
                if (j_start..j_end).contains(l) {
                    *l = j_end;
                }
            }
            continue;
        }
        // Invert the condition bit (bit 0 of `0x7x` or `0x0F 0x8x`).
        if c_short {
            ec.code[c_start as usize] ^= 1;
        } else {
            ec.code[c_start as usize + 1] ^= 1;
        }
        ec.fixups[i - 1].label = j.label;
        ec.fixups[i - 1].target = j.target;
        modified_fix[i - 1] = true;
        removed_fix[i] = true;
        spans.push((j_start, j_end));
        falls_in.push(j_end);
        line_spans.push((j_start, j_end));
    }
    // Conditional tail calls (ELF only, exact pins): `jcc 1f; jmp sym; 1:`
    // where `jmp sym` is a whole (frameless) tail-call block becomes
    // `j!cc sym`, the `R_X86_64_PLT32` moving to the `jcc`'s rel32 field
    // (`wave26_jump_fold_and_spill_fwd.lean` §4). Win64 is excluded: its
    // unwinder accepts no `jcc` as an epilogue end.
    if cond_tail && pins.is_some() {
        let mut by_end: Vec<(u32, usize)> = (0..ec.fixups.len())
            .filter(|&k| !removed_fix[k] && !modified_fix[k])
            .filter_map(|k| jcc_span(&ec.code, &ec.fixups[k]).map(|(_, e, _)| (e, k)))
            .collect();
        by_end.sort_unstable();
        for ri in 0..ec.relocs.len() {
            let (kind, addend, off) = (ec.relocs[ri].kind, ec.relocs[ri].addend, ec.relocs[ri].offset);
            if kind != RelocKind::X86CallPc32 || addend != 0 || off == 0 {
                continue;
            }
            let (j_start, j_end) = (off - 1, off + 4);
            if ec.code[j_start as usize] != 0xE9 || j_start < min_off || j_end >= code_len {
                continue;
            }
            let Ok(p) = by_end.binary_search_by_key(&j_start, |&(e, _)| e) else { continue };
            let k = by_end[p].1;
            if removed_fix[k] || modified_fix[k] {
                continue;
            }
            let c = ec.fixups[k];
            let Some((c_start, c_end, c_short)) = jcc_span(&ec.code, &c) else { continue };
            if c_end != j_start || target_of(ec, &c) != j_end || c_start < min_off {
                continue;
            }
            let referenced = targets_sorted.get_or_insert_with(|| referenced_offsets(ec, pins));
            if referenced.binary_search(&j_start).is_ok()
                || ec.cfi_rows.iter().any(|&(at, _)| (j_start..j_end).contains(&at))
            {
                continue;
            }
            let at = c_start as usize;
            if c_short {
                // `7x rel8; E9 rel32` -> `0F 8(x^1) rel32`.
                let cc = ec.code[at] & 0x0F;
                ec.code[at] = 0x0F;
                ec.code[at + 1] = 0x80 | (cc ^ 1);
                spans.push((c_start + 6, j_end));
            } else {
                // `0F 8x rel32; E9 rel32` -> `0F 8(x^1) rel32`.
                ec.code[at + 1] ^= 1;
                spans.push((j_start, j_end));
            }
            ec.code[at + 2..at + 6].fill(0);
            ec.relocs[ri].offset = c_start + 2;
            removed_fix[k] = true;
            falls_in.push(j_end);
            line_spans.push((j_start, j_end));
            for l in ec.label_off.iter_mut() {
                if (j_start..j_end).contains(l) {
                    *l = j_end;
                }
            }
        }
    }
    // Line rows of a deleted hop: the code at `j_end` is the other path, so
    // the hop's line must not land on it when that code has a row of its
    // own. Without one, the last row keeps describing `j_end` as before.
    if !line_spans.is_empty() {
        line_spans.sort_unstable();
        let has_row_at = |lines: &[(u32, u64)], at: u32| lines.iter().any(|&(o, _)| o == at);
        for &(s, e) in &line_spans {
            if has_row_at(&ec.lines, e) {
                ec.lines.retain(|&(o, _)| !(s..e).contains(&o));
            } else if let Some(last) = ec.lines.iter().rposition(|&(o, _)| (s..e).contains(&o)) {
                ec.lines[last].0 = e;
                let mut idx = 0usize;
                ec.lines.retain(|&(o, _)| {
                    let keep = idx == last || !(s..e).contains(&o);
                    idx += 1;
                    keep
                });
            }
        }
    }
    // The old `jcc` target now follows it: its labels are entered by
    // fallthrough (`align_loops` padding policy).
    if !falls_in.is_empty() {
        falls_in.sort_unstable();
        for (l, &off) in ec.label_off.iter().enumerate() {
            if off != NONE && falls_in.binary_search(&off).is_ok() && let Some(f) = ec.label_falls_in.get_mut(l) {
                *f = true;
            }
        }
    }

    if spans.is_empty() {
        return 0;
    }
    spans.sort_unstable_by_key(|&(s, _)| s);
    let mut ends: Vec<u32> = Vec::with_capacity(spans.len());
    let mut cum: Vec<u32> = Vec::with_capacity(spans.len());
    let mut total = 0u32;
    for &(s, e) in &spans {
        total += e - s;
        ends.push(e);
        cum.push(total);
    }
    let removed = |x: u32| -> u32 {
        let k = ends.partition_point(|&e| e <= x);
        if k == 0 { 0 } else { cum[k - 1] }
    };
    let map = |x: &mut u32| {
        if *x != NONE {
            *x -= removed(*x);
        }
    };
    let mut keep_idx = 0usize;
    ec.fixups.retain_mut(|fx| {
        let drop = removed_fix[keep_idx];
        keep_idx += 1;
        if drop {
            return false;
        }
        map(&mut fx.at);
        map(&mut fx.target);
        map(&mut fx.jt_base);
        true
    });
    for l in ec.label_off.iter_mut() {
        map(l);
    }
    for r in ec.relocs.iter_mut() {
        map(&mut r.offset);
    }
    for f in ec.pool_fix.iter_mut() {
        map(&mut f.0);
    }
    for at in ec.value_tables.iter_mut().flat_map(|t| &mut t.refs) {
        map(at);
    }
    for jt in ec.jt_tables.iter_mut() {
        map(&mut jt.0);
    }
    for at in ec.unwind_barriers.iter_mut().chain(ec.call_offs.iter_mut()) {
        map(at);
    }
    for p in &mut ec.asm_pads {
        map(&mut p.0);
    }
    for c in call_sites.iter_mut() {
        map(&mut c.0);
    }
    for l in ec.lines.iter_mut() {
        map(&mut l.0);
    }
    for r in ec.cfi_rows.iter_mut() {
        map(&mut r.0);
    }
    let code = &mut ec.code;
    let (mut w, mut prev) = (0usize, 0usize);
    for &(s, e) in &spans {
        let (s, e) = (s as usize, e as usize);
        code.copy_within(prev..s, w);
        w += s - prev;
        prev = e;
    }
    code.copy_within(prev.., w);
    w += code.len() - prev;
    code.truncate(w);
    total
}

/// Branch relaxation. Every jump to a label or to the epilogue was emitted
/// with a rel32 unless it was a backward one within rel8 reach. Those whose
/// target is within rel8 reach once the others are short become short (to a
/// fixed point: shortening only brings targets closer), and the code is
/// compacted: every recorded offset moves down by the bytes removed before
/// it. (Jumps inside one instruction's code never span a branch.)
fn relax(ec: &mut EmitCtx, call_sites: &mut [(u32, u32, u32, bool)]) {
    let cands = &mut ec.rx_cands;
    cands.clear();
    for (k, fx) in ec.fixups.iter().enumerate() {
        let start = match fx.kind {
            FixKind::Jmp32 => fx.at - 1,
            FixKind::Jcc32 => fx.at - 2,
            _ => continue,
        };
        let target = if fx.label != NONE { ec.label_off[ec.forward[fx.label as usize] as usize] } else { fx.target };
        if target != NONE {
            cands.push((start, fx.at + 4, target, k as u32));
        }
    }
    if cands.is_empty() {
        return;
    }
    let (short, ends, cum) = (&mut ec.rx_short, &mut ec.rx_ends, &mut ec.rx_cum);
    short.clear();
    short.resize(cands.len(), false);
    ends.clear();
    cum.clear();
    // Bytes removed before offset `x`: those of the short branches that
    // end at or before it.
    fn removed(ends: &[u32], cum: &[u32], x: u32) -> u32 {
        let k = ends.partition_point(|&e| e <= x);
        if k == 0 { 0 } else { cum[k - 1] }
    }
    loop {
        let mut changed = false;
        for (i, &(start, end, target, _)) in cands.iter().enumerate() {
            if short[i] {
                continue;
            }
            let t = (target - removed(ends, cum, target)) as i64;
            let before = removed(ends, cum, start);
            // Forward: from the end of the long form (the target moves
            // down with it). Backward: from the end of the short form.
            let from = if target >= end { end - before } else { start - before + 2 };
            if (-128..=127).contains(&(t - from as i64)) {
                short[i] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
        ends.clear();
        cum.clear();
        let mut total = 0;
        for (i, &(start, end, ..)) in cands.iter().enumerate() {
            if short[i] {
                total += end - start - 2;
                ends.push(end);
                cum.push(total);
            }
        }
    }
    if ends.is_empty() {
        return;
    }
    let (ends, cum) = (&ends[..], &cum[..]);
    let map = |x: &mut u32| {
        if *x != NONE {
            *x -= removed(ends, cum, *x);
        }
    };
    for fx in ec.fixups.iter_mut() {
        map(&mut fx.at);
        map(&mut fx.target);
        map(&mut fx.jt_base);
    }
    for l in ec.label_off.iter_mut() {
        map(l);
    }
    for r in ec.relocs.iter_mut() {
        map(&mut r.offset);
    }
    for f in ec.pool_fix.iter_mut() {
        map(&mut f.0);
    }
    for at in ec.value_tables.iter_mut().flat_map(|t| &mut t.refs) {
        map(at);
    }
    for jt in ec.jt_tables.iter_mut() {
        map(&mut jt.0);
    }
    for at in ec.unwind_barriers.iter_mut().chain(ec.call_offs.iter_mut()) {
        map(at);
    }
    for p in &mut ec.asm_pads {
        map(&mut p.0);
    }
    for c in call_sites.iter_mut() {
        map(&mut c.0);
    }
    for l in ec.lines.iter_mut() {
        map(&mut l.0);
    }
    for r in ec.cfi_rows.iter_mut() {
        map(&mut r.0);
    }
    // In place: the bytes only move down.
    let code = &mut ec.code;
    let (mut w, mut prev) = (0usize, 0usize);
    for (i, &(start, end, _, k)) in cands.iter().enumerate() {
        if !short[i] {
            continue;
        }
        let start = start as usize;
        let fx = &mut ec.fixups[k as usize];
        // `E9` -> `EB`; `0F 8x` -> `7x`.
        let opcode = if fx.kind == FixKind::Jmp32 { 0xEB } else { code[start + 1] - 0x10 };
        code.copy_within(prev..start, w);
        w += start - prev;
        code[w] = opcode;
        code[w + 1] = 0;
        fx.at = w as u32 + 1;
        fx.kind = FixKind::Rel8;
        w += 2;
        prev = end as usize;
    }
    code.copy_within(prev.., w);
    w += code.len() - prev;
    code.truncate(w);
}

/// Intel/AMD recommended multi-byte NOP encodings (1..=9 bytes, at most one
/// 0x66 prefix so decoders never stall on long prefix runs).
const X86_NOPS: [&[u8]; 9] = [
    &[0x90],
    &[0x66, 0x90],
    &[0x0f, 0x1f, 0x00],
    &[0x0f, 0x1f, 0x40, 0x00],
    &[0x0f, 0x1f, 0x44, 0x00, 0x00],
    &[0x66, 0x0f, 0x1f, 0x44, 0x00, 0x00],
    &[0x0f, 0x1f, 0x80, 0x00, 0x00, 0x00, 0x00],
    &[0x0f, 0x1f, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00],
    &[0x66, 0x0f, 0x1f, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00],
];

fn write_nops(dst: &mut Vec<u8>, mut count: usize) {
    while count > 0 {
        let n = count.min(X86_NOPS.len());
        dst.extend_from_slice(X86_NOPS[n - 1]);
        count -= n;
    }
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

/// Aligns genuine non-cold loop headers after branch relaxation: tight loops
/// (<= 32B) without calls to 32 bytes so the entire loop fits in a single
/// fetch/op-cache window, and other loops to 16 bytes. Returns the largest
/// alignment actually applied (0, 16, or 32) so the function alignment
/// preserves those offsets at runtime. Skipped for `skip_fetch_padding`
/// builds (size-optimized or link-isolated cold) and PGO-unexecuted
/// functions.
fn align_loops(lc: &LowerCtx, ec: &mut EmitCtx, call_sites: &mut [(u32, u32, u32, bool)], min_off: u32) -> u32 {
    if lc.skip_fetch_padding || lc.loop_parent.is_empty() || lc.pgo_entry_count == Some(0) {
        return 0;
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
    struct LoopHeader {
        target: u32,
        end: u32,
        /// `[fuse_start, jcc_end)` range of a conditional backedge targeting `target`.
        jcc_span: Option<(u32, u32)>,
        nested_fallthrough: bool,
    }
    let mut headers: Vec<LoopHeader> = Vec::new();
    for fx in &ec.fixups {
        if fx.jt_base != NONE || fx.label == NONE || fx.src_block == NONE {
            continue;
        }
        let lbl = ec.forward[fx.label as usize];
        let loop_id = ec.loop_header_of[lbl as usize];
        if loop_id == NONE || !block_in_loop(lc, fx.src_block, loop_id) || !pgo_hot_loop(loop_id) {
            continue;
        }
        let target = ec.label_off[lbl as usize];
        if target == NONE || target < min_off || fx.at < target {
            continue;
        }
        let end = fx.at + if fx.kind == FixKind::Rel8 { 1 } else { 4 };
        let jcc_start = match fx.kind {
            FixKind::Rel8 if fx.at >= 1 && (0x70..=0x7F).contains(&ec.code[fx.at as usize - 1]) => Some(fx.at - 1),
            FixKind::Jcc32 if fx.at >= 2 => Some(fx.at - 2),
            _ => None,
        };
        let jcc_span = jcc_start.map(|js| (js.saturating_sub(u32::from(fx.fuse_len)).max(target), end));
        let nested_fallthrough =
            lc.loop_parent.get(loop_id as usize).copied().unwrap_or(NONE) != NONE
                && ec.label_falls_in.get(lbl as usize).copied().unwrap_or(false);
        headers.push(LoopHeader { target, end, jcc_span, nested_fallthrough });
    }
    if headers.is_empty() {
        return 0;
    }
    headers.sort_unstable_by_key(|h| h.target);
    let mut merged: Vec<(u32, u32)> = Vec::with_capacity(headers.len());
    let mut jcc_backedges: Vec<Option<(u32, u32)>> = Vec::with_capacity(headers.len());
    let mut header_falls_in: Vec<bool> = Vec::with_capacity(headers.len());
    for h in headers {
        if let Some(last) = merged.last_mut() && last.0 == h.target {
            last.1 = last.1.max(h.end);
            let slot = jcc_backedges.last_mut().unwrap();
            if slot.is_none() {
                *slot = h.jcc_span;
            }
            let fslot = header_falls_in.last_mut().unwrap();
            *fslot |= h.nested_fallthrough;
        } else {
            merged.push((h.target, h.end));
            jcc_backedges.push(h.jcc_span);
            header_falls_in.push(h.nested_fallthrough);
        }
    }

    // Only `Rel8` branches that actually span at least one candidate header
    // can have their displacement changed by padding.
    struct Rel8Span {
        c0: u32,
        c1: u32,
        slack: u16,
    }
    let mut rel8s: Vec<Rel8Span> = Vec::new();
    for fx in &ec.fixups {
        if fx.kind != FixKind::Rel8 {
            continue;
        }
        let tgt = if fx.label != NONE {
            ec.label_off[ec.forward[fx.label as usize] as usize]
        } else {
            fx.target
        };
        if tgt == NONE {
            continue;
        }
        let lo = fx.at.min(tgt);
        let hi = fx.at.max(tgt);
        let c0 = merged.partition_point(|&(p, _)| p <= lo);
        let c1 = merged.partition_point(|&(p, _)| p <= hi);
        if c0 == c1 {
            continue;
        }
        let orig = tgt as i64 - (fx.at as i64 + 1);
        let slack = if tgt >= fx.at { 127 - orig } else { 128 + orig };
        rel8s.push(Rel8Span { c0: c0 as u32, c1: c1 as u32, slack: slack.max(0) as u16 });
    }

    let n = merged.len();
    // A loop that makes a call leaves its fetch window on every iteration,
    // so fitting the body in one window gains nothing, while the padding
    // runs on each entry (once per call when the function recurses). Such
    // a loop gets the 16-byte header alignment of larger loops.
    let calls = &ec.call_offs;
    let calls_in = |t: u32, end: u32| {
        let i = calls.partition_point(|&at| at < t);
        calls.get(i).is_some_and(|&at| at < end)
    };
    let mut want: Vec<u32> = Vec::with_capacity(n);
    let mut phase: Vec<u32> = vec![0u32; n];
    let mut jcc_pinned: Vec<bool> = vec![false; n];
    for (i, &(t, end)) in merged.iter().enumerate() {
        if end - t <= 32 && !calls_in(t, end) {
            want.push(32);
        } else {
            let mut w = 16;
            // Avoid landing a 16-byte-aligned loop's conditional backedge (and
            // its fused compare/test) across or ending on a 32-byte boundary
            // (Intel JCC erratum / Zen 2-3 macro-fusion and Op Cache split).
            // When one mod-32 parity is hazardous and the other is clean, pin
            // the header to the clean mod-32 parity and bump function align to 32.
            if t > 0
                && let Some((js, je)) = jcc_backedges[i]
                && js >= t
                && je > js
            {
                let (rs, re) = (js - t, je - t);
                let hazard = |r: u32| -> bool {
                    let a = rs + r;
                    let b = re + r;
                    (b & 31) == 0 || (a >> 5) != ((b - 1) >> 5)
                };
                let haz0 = hazard(0);
                let haz16 = hazard(16);
                if haz0 != haz16 {
                    w = 32;
                    phase[i] = if haz0 { 16 } else { 0 };
                    jcc_pinned[i] = true;
                }
            }
            want.push(w);
        }
    }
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
                let rem = t & (w - 1);
                let target_rem = phase[i] & (w - 1);
                (target_rem + w - rem) & (w - 1)
            };
            // Match `.p2align 5, , 15` on fallthrough loop entries: emitting
            // 16..31 bytes (2-3 NOPs) on a hot fallthrough entry path (such as
            // an inner loop inside an outer loop) costs more retired NOPs than
            // aligning to 16 bytes — EXCEPT when `jcc_pinned[i]` chose `phase == 0`
            // specifically to avoid landing the backedge JCC on a 32-byte boundary!
            if w == 32 && phase[i] == 0 && !jcc_pinned[i] && header_falls_in[i] && pad > 15 {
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
        for span in &rel8s {
            let (c0, c1) = (span.c0 as usize, span.c1 as usize);
            let extra = prefix[c1] - prefix[c0];
            if extra <= u32::from(span.slack) {
                continue;
            }
            if iter >= 32 {
                // Guaranteed O(N) termination fallback for adversarial cascades.
                for s in &rel8s {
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
    let mut positions: Vec<u32> = Vec::new();
    let mut cum: Vec<u32> = Vec::new();
    for i in 0..n {
        let w = eff_want[i];
        if w != 0 && !(merged[i].0 == 0 && final_len < 16) {
            let mut fn_align = w;
            // A call-free multi-cache-line loop (> 64 B) whose conditional
            // backedge was phase-pinned (phase != 0, w == 32) spans several
            // 64-byte op-cache windows; step function alignment to 64 bytes so
            // unrelated 32-byte link shifts cannot flip its op-cache packing.
            if w == 32 && phase[i] != 0 && merged[i].1 - merged[i].0 > 64 && !calls_in(merged[i].0, merged[i].1) {
                fn_align = 64;
            }
            max_align = max_align.max(fn_align);
        }
        if pads[i] > 0 {
            positions.push(merged[i].0);
            cum.push(prefix[i + 1]);
        }
    }
    if total == 0 {
        return max_align;
    }

    let map = |x: &mut u32| {
        if *x != NONE {
            let k = positions.partition_point(|&p| p <= *x);
            if k > 0 {
                *x += cum[k - 1];
            }
        }
    };
    for fx in ec.fixups.iter_mut() {
        map(&mut fx.at);
        map(&mut fx.target);
        map(&mut fx.jt_base);
    }
    for l in ec.label_off.iter_mut() {
        map(l);
    }
    for r in ec.relocs.iter_mut() {
        map(&mut r.offset);
    }
    for f in ec.pool_fix.iter_mut() {
        map(&mut f.0);
    }
    for at in ec.value_tables.iter_mut().flat_map(|t| &mut t.refs) {
        map(at);
    }
    for jt in ec.jt_tables.iter_mut() {
        map(&mut jt.0);
    }
    for at in ec.unwind_barriers.iter_mut().chain(ec.call_offs.iter_mut()) {
        map(at);
    }
    for p in &mut ec.asm_pads {
        map(&mut p.0);
    }
    for c in call_sites.iter_mut() {
        map(&mut c.0);
    }
    for l in ec.lines.iter_mut() {
        map(&mut l.0);
    }
    // A CFI row starts after the instruction before it: padding put at its
    // offset runs under it (the rules that hold at a loop's padding are
    // those of the code that falls into it).
    for r in ec.cfi_rows.iter_mut() {
        let k = positions.partition_point(|&p| p < r.0);
        if k > 0 {
            r.0 += cum[k - 1];
        }
    }

    // Rebuild `ec.code` once in place from back to front (bytes only move up).
    let old_len = ec.code.len();
    ec.code.resize(old_len + total as usize, 0);
    let mut read_end = old_len;
    let mut write_end = old_len + total as usize;
    let mut nops = Vec::with_capacity(32);
    for k in (0..positions.len()).rev() {
        let pos = positions[k] as usize;
        let pad = (cum[k] - if k == 0 { 0 } else { cum[k - 1] }) as usize;
        let chunk = read_end - pos;
        write_end -= chunk;
        ec.code.copy_within(pos..read_end, write_end);
        write_end -= pad;
        nops.clear();
        write_nops(&mut nops, pad);
        ec.code[write_end..write_end + pad].copy_from_slice(&nops);
        read_end = pos;
    }
    debug_assert_eq!(write_end, read_end);
    max_align
}

/// Starts every aligned inline `asm!` block at a multiple of its alignment
/// (the function is aligned at least as much): the assembler padded the
/// block's own alignment directives for such a start. Emission reserved
/// `align - 1` NOP bytes before each block; once no offset moves any more,
/// as many as the alignment needs stay before the code and the rest follow
/// it, so nothing outside the block moves, and only the block's relocations
/// (all inside its code) move down with it. Returns the largest alignment.
fn place_aligned_asm(ec: &mut EmitCtx) -> u32 {
    let mut max_align = 0;
    let mut nops = Vec::new();
    for &(at, align, len) in &ec.asm_pads {
        let reserved = align - 1;
        let before = at.wrapping_neg() & reserved;
        let after = reserved - before;
        let (at, code_at, len) = (at as usize, (at + reserved) as usize, len as usize);
        ec.code.copy_within(code_at..code_at + len, at + before as usize);
        nops.clear();
        write_nops(&mut nops, before as usize);
        ec.code[at..at + before as usize].copy_from_slice(&nops);
        nops.clear();
        write_nops(&mut nops, after as usize);
        ec.code[code_at + len - after as usize..code_at + len].copy_from_slice(&nops);
        for r in ec.relocs.iter_mut() {
            if (code_at..code_at + len).contains(&(r.offset as usize)) {
                r.offset -= after;
            }
        }
        max_align = max_align.max(align);
    }
    max_align
}

/// Writes the displacement of every branch and jump-table entry.
fn resolve(ec: &mut EmitCtx) -> R<()> {
    for fx in ec.fixups.iter() {
        let target = if fx.label != NONE { ec.label_off[ec.forward[fx.label as usize] as usize] } else { fx.target };
        if target == NONE {
            return err(format!("unbound label {}", fx.label));
        }
        let at = fx.at as usize;
        if fx.kind == FixKind::Rel8 {
            let v = target as i64 - (at as i64 + 1);
            if !(-128..=127).contains(&v) {
                return err("internal: short branch out of reach");
            }
            ec.code[at] = v as u8;
            continue;
        }
        let v = if fx.jt_base != NONE { target as i64 - fx.jt_base as i64 } else { target as i64 - (at as i64 + 4) };
        // Never wrap: a displacement outside i32 is a compile error, not a
        // silently wrong branch.
        let Ok(v) = i32::try_from(v) else {
            return err("internal: rel32 branch out of reach");
        };
        ec.code[at..at + 4].copy_from_slice(&v.to_le_bytes());
    }
    Ok(())
}

/// Side-effect-free instructions whose only effect is their register def.
fn is_pure_def(mi: &MInst) -> bool {
    match *mi {
        MInst::Alu { flags, .. } | MInst::AluImm { flags, .. } => !flags,
        MInst::Mov { .. }
        | MInst::MovImm { .. }
        | MInst::Bmi { .. }
        | MInst::BmiUn { .. }
        | MInst::Rorx { .. }
        | MInst::Mulx { .. }
        | MInst::Crc32 { .. }
        | MInst::Un { op: UnOp::Neg | UnOp::Not | UnOp::Bswap, .. }
        | MInst::ShiftImm { .. }
        | MInst::DoubleShift { .. }
        | MInst::Lea { .. }
        | MInst::LeaIndex { .. }
        | MInst::Ext { .. }
        | MInst::FMov { .. }
        | MInst::VMov { .. }
        | MInst::FConst { .. }
        | MInst::VConst { .. }
        | MInst::VConst256 { .. }
        | MInst::VConst512 { .. }
        | MInst::Evex { .. }
        | MInst::EvexTern { .. }
        | MInst::EvexPoolBcst { .. }
        | MInst::EvexTernPoolBcst { .. }
        | MInst::EvexCmpVec { .. }
        | MInst::EvexToGpr { .. }
        | MInst::EvexK { .. }
        | MInst::VConcat { .. }
        | MInst::VHalfHi { .. }
        | MInst::VexAlu256 { .. }
        | MInst::VexAluImm256 { .. }
        | MInst::VexUn256 { .. }
        | MInst::VexUnImm256 { .. }
        | MInst::Vcvtps2ph { .. }
        | MInst::VexShiftImm256 { .. }
        | MInst::VexBlendv256 { .. }
        | MInst::VexBlendv { .. }
        | MInst::VexMovmsk256 { .. }
        | MInst::Fma { .. }
        | MInst::VexDot { .. }
        | MInst::VAlu { .. }
        | MInst::VPsadbwZero { .. }
        | MInst::VAluImm { .. }
        | MInst::VAluPool { .. }
        | MInst::VAluPoolV { .. }
        | MInst::VexAluPool256 { .. }
        | MInst::VUn { .. }
        | MInst::VUnImm { .. }
        | MInst::VShiftImm { .. }
        | MInst::VInsr { .. }
        | MInst::VExtr { .. }
        | MInst::VExtrHiF64 { .. }
        | MInst::GprToXmm { .. }
        | MInst::XmmToGpr { .. }
        | MInst::CvtFToSi { .. }
        | MInst::StackAddr { .. }
        | MInst::LoadTable { .. }
        | MInst::TlsExec { initial: false, .. }
        | MInst::SymbolAddr { .. } => true,
        _ => false,
    }
}

/// Upper bound on the number of significant bits, for instructions that
/// actually define the whole GPR. A narrow SSA type alone proves nothing.
fn unsigned_result(mi: MInst, widths: &[u32]) -> Option<(Reg, u32)> {
    let result = match mi {
        MInst::Mov { rd, rm } => (rd, widths[rm.as_vreg()?.index()]),
        MInst::MovImm { sz, rd, value } => (rd, sz.bits().min(64 - value.leading_zeros())),
        MInst::Ext { signed: false, from, rd, .. } => (rd, from.bits()),
        MInst::Setcc { rd, .. } | MInst::VexPtest256 { rd, .. } => (rd, 1),
        MInst::Bit { rd, .. } => (rd, 7),
        MInst::VExtr { rd, size, .. } => (rd, 8 << size),
        MInst::Load { op, rd, .. } | MInst::LoadSymbol { op, rd, .. } | MInst::LoadTable { op, rd, .. } => (rd, match op {
            LoadOp::U8 => 8,
            LoadOp::U16 => 16,
            LoadOp::U32 | LoadOp::S8L | LoadOp::S16L | LoadOp::Be32 => 32,
            _ => return None,
        }),
        MInst::AluImm { op: AluOp::And, sz: sz @ (Sz::L | Sz::Q), rd, rn, imm, .. } => {
            let rn_bits = rn.as_vreg().map_or(64, |v| widths[v.index()]);
            let bits = if imm >= 0 {
                rn_bits.min(32 - imm.leading_zeros()).min(sz.bits())
            } else {
                rn_bits.min(sz.bits())
            };
            (rd, bits)
        }
        MInst::AluImm { op: AluOp::Or | AluOp::Xor, sz: sz @ (Sz::L | Sz::Q), rd, rn, imm, .. } if imm >= 0 => {
            let rn_bits = rn.as_vreg().map_or(64, |v| widths[v.index()]);
            let imm_bits = 32 - imm.leading_zeros();
            (rd, rn_bits.max(imm_bits).min(sz.bits()))
        }
        MInst::AluImm { op: AluOp::Add, sz: sz @ (Sz::L | Sz::Q), rd, rn, imm, .. } if imm >= 0 => {
            let rn_bits = rn.as_vreg().map_or(64, |v| widths[v.index()]);
            let imm_bits = 32 - imm.leading_zeros();
            (rd, rn_bits.max(imm_bits).saturating_add(1).min(sz.bits()))
        }
        MInst::Alu { op: AluOp::And, sz: sz @ (Sz::L | Sz::Q), rd, rn, rm, .. } => {
            let rn_bits = rn.as_vreg().map_or(64, |v| widths[v.index()]);
            let rm_bits = rm.as_vreg().map_or(64, |v| widths[v.index()]);
            (rd, rn_bits.min(rm_bits).min(sz.bits()))
        }
        MInst::Alu { op: AluOp::Or | AluOp::Xor, sz: sz @ (Sz::L | Sz::Q), rd, rn, rm, .. } => {
            let rn_bits = rn.as_vreg().map_or(64, |v| widths[v.index()]);
            let rm_bits = rm.as_vreg().map_or(64, |v| widths[v.index()]);
            (rd, rn_bits.max(rm_bits).min(sz.bits()))
        }
        MInst::Alu { op: AluOp::Add, sz: sz @ (Sz::L | Sz::Q), rd, rn, rm, .. } => {
            let rn_bits = rn.as_vreg().map_or(64, |v| widths[v.index()]);
            let rm_bits = rm.as_vreg().map_or(64, |v| widths[v.index()]);
            (rd, rn_bits.max(rm_bits).saturating_add(1).min(sz.bits()))
        }
        MInst::AluMem { op: AluOp::And, sz: sz @ (Sz::L | Sz::Q), rd, rn, .. } => {
            let rn_bits = rn.as_vreg().map_or(64, |v| widths[v.index()]);
            (rd, rn_bits.min(sz.bits()))
        }
        MInst::Bmi { op: BmiOp::Andn, sz: sz @ (Sz::L | Sz::Q), rd, rm, .. } => {
            let rm_bits = rm.as_vreg().map_or(64, |v| widths[v.index()]);
            (rd, rm_bits.min(sz.bits()))
        }
        MInst::BmiUn { op: BmiUnOp::Blsr | BmiUnOp::Blsi, sz: sz @ (Sz::L | Sz::Q), rd, rn } => {
            let rn_bits = rn.as_vreg().map_or(64, |v| widths[v.index()]);
            (rd, rn_bits.min(sz.bits()))
        }
        MInst::Cmov { rd, rn, rm, .. } => {
            // Sound even if RA assigns `rd == rn == rm` (`wave7_spill_zero_and_bits.lean` §4.1).
            let rn_bits = rn.as_vreg().map_or(64, |v| widths[v.index()]);
            let rm_bits = rm.as_vreg().map_or(64, |v| widths[v.index()]);
            (rd, rn_bits.max(rm_bits))
        }
        MInst::ShiftImm { op: ShOp::Shr, sz: sz @ (Sz::L | Sz::Q), rd, rn, amt } if u32::from(amt) % sz.bits() != 0 => {
            let rn_bits = rn.as_vreg().map_or(64, |v| widths[v.index()]);
            let k = u32::from(amt) % sz.bits();
            (rd, rn_bits.min(sz.bits()).saturating_sub(k))
        }
        MInst::ShiftImm { op: ShOp::Shl, sz: sz @ (Sz::L | Sz::Q), rd, rn, amt } => {
            let rn_bits = rn.as_vreg().map_or(64, |v| widths[v.index()]);
            let k = u32::from(amt) % sz.bits();
            let bits = if k == 0 {
                rn_bits
            } else {
                rn_bits.saturating_add(k).min(sz.bits())
            };
            (rd, bits)
        }
        MInst::Shift { op: ShOp::Shr, sz: sz @ (Sz::L | Sz::Q), rd, rn } => {
            let rn_bits = rn.as_vreg().map_or(64, |v| widths[v.index()]);
            (rd, rn_bits.min(sz.bits()))
        }
        MInst::XmmToGpr { sz: Sz::W, rd, .. } => (rd, 16),
        MInst::Alu { sz: Sz::L, rd, .. } | MInst::AluImm { sz: Sz::L, rd, .. } | MInst::AluMem { sz: Sz::L, rd, .. }
        | MInst::Bts { sz: Sz::L, rd, .. }
        | MInst::Bmi { sz: Sz::L, rd, .. }
        | MInst::BmiUn { sz: Sz::L, rd, .. }
        | MInst::Rorx { sz: Sz::L, rd, .. }
        | MInst::Mulx { sz: Sz::L, hi: rd, lo: None, .. }
        | MInst::Crc32 { rd, .. }
        | MInst::Crc32Mem { rd, .. }
        | MInst::ImulMemImm { sz: Sz::L, rd, .. } | MInst::Un { sz: Sz::L, rd, .. } | MInst::Lea { sz: Sz::L, rd, .. } | MInst::LeaIndex { sz: Sz::L, rd, .. } | MInst::Ext { to: Sz::L, rd, .. }
        | MInst::XmmToGpr { sz: Sz::L, rd, .. } | MInst::CvtFToSi { isz: Sz::L, rd, .. } | MInst::VMovmsk { rd, .. } | MInst::VexMovmsk256 { rd, .. } => (rd, 32),
        MInst::DoubleShift { sz: Sz::L, amt: Some(a), rd, .. } if a & 31 != 0 => (rd, 32),
        MInst::ShiftImm { sz: Sz::L, rd, amt, .. } if amt & 31 != 0 => (rd, 32),
        _ => return None,
    };
    Some(result)
}

#[derive(Clone, Copy)]
enum FlagMask {
    /// All TEST flags agree (ZF, PF, SF, CF=0, OF=0).
    All,
    /// ZF, SF and PF agree; CF and OF may differ (ADD/SUB vs same-width TEST).
    Result,
    /// ZF, PF, CF=0 and OF=0 agree; SF may differ (32-bit logical op vs 64-bit TEST).
    NoSign,
    /// Only ZF and PF agree (32-bit ADD/SUB vs 64-bit TEST).
    ZeroParity,
    /// Only ZF and SF agree; PF is undefined and CF/OF may differ (BMI1 `andn`/`blsr`/`blsi`).
    ZeroSign,
    /// Only ZF agrees; PF is undefined and SF/CF/OF may differ (32-bit BMI1 vs 64-bit TEST).
    ZeroOnly,
}

fn reads_within_flags(insts: &[MInst], dead: &[bool], start: usize, end: usize, mask: FlagMask) -> bool {
    if matches!(mask, FlagMask::All) {
        return true;
    }
    for i in start..end {
        if dead[i] { continue; }
        let mi = insts[i];
        if mi.reads_flags() {
            let ok = match mi {
                MInst::Setcc { cc, .. } | MInst::Cmov { cc, .. } | MInst::FCmov { cc, .. } | MInst::CondBr { cc, .. } => match mask {
                    FlagMask::All => true,
                    FlagMask::Result => matches!(cc, Cc::E | Cc::Ne | Cc::S | Cc::Ns | Cc::P | Cc::Np),
                    FlagMask::NoSign => matches!(cc, Cc::O | Cc::No | Cc::B | Cc::Ae | Cc::E | Cc::Ne | Cc::Be | Cc::A | Cc::P | Cc::Np),
                    FlagMask::ZeroParity => matches!(cc, Cc::E | Cc::Ne | Cc::P | Cc::Np),
                    FlagMask::ZeroSign => matches!(cc, Cc::E | Cc::Ne | Cc::S | Cc::Ns),
                    FlagMask::ZeroOnly => matches!(cc, Cc::E | Cc::Ne),
                },
                MInst::CmpBr3 { .. } => matches!(mask, FlagMask::All | FlagMask::NoSign),
                _ => false,
            };
            if !ok {
                return false;
            }
        }
        if !mi.keeps_flags() { break; }
    }
    true
}

/// Whether any flag consumer in `insts[start..end]` before the next flag-writing
/// instruction reads `CF` (carry/borrow). `inc`/`dec` and `add/sub ±128` agree
/// identically on value, `ZF`, `SF`, `PF`, and `OF` (`wave6_perf_and_logic.lean` §2).
fn carry_live_after(insts: &[MInst], dead: &[bool], start: usize, end: usize) -> bool {
    for (offset, &mi) in insts[start..end].iter().enumerate() {
        if dead.get(start + offset).copied().unwrap_or(false) {
            continue;
        }
        if mi.reads_flags() {
            let reads_cf = match mi {
                MInst::Setcc { cc, .. }
                | MInst::Cmov { cc, .. }
                | MInst::FCmov { cc, .. }
                | MInst::CondBr { cc, .. } => matches!(cc, Cc::B | Cc::Ae | Cc::Be | Cc::A),
                _ => true,
            };
            if reads_cf {
                return true;
            }
        }
        if !mi.keeps_flags() {
            return false;
        }
    }
    false
}

/// Hoists repeated `VAluPoolV` vector constants (`>= 2` identical constants
/// inside a call-free loop) into the loop's single outside predecessor as a
/// rematerializable `VConst` / `VConst256`, turning repeated RIP-relative
/// memory-operand vector ops (e.g. `vandps xmm, xmm, [rip+...]` for `vfabs`
/// or `vpshufb ymm, ymm, [rip+...]`) into shorter reg-reg instructions.
fn hoist_pool_consts(lc: &mut LowerCtx) {
    if lc.has_landings || lc.loop_parent.is_empty() || lc.mblocks.len() < 2 {
        return;
    }
    let nb = lc.mblocks.len();
    let nl = lc.loop_parent.len();
    let mut id_to_idx = vec![NONE; lc.num_mblock_ids as usize];
    for (b, mb) in lc.mblocks.iter().enumerate() {
        if (mb.id as usize) < id_to_idx.len() {
            id_to_idx[mb.id as usize] = b as u32;
        }
    }
    let mut preds: Vec<smallvec::SmallVec<[u32; 2]>> = vec![smallvec::SmallVec::new(); nb];
    let mut succs_idx: Vec<smallvec::SmallVec<[u32; 4]>> = vec![smallvec::SmallVec::new(); nb];
    let mut succs = smallvec::SmallVec::<[u32; 4]>::new();
    for b in 0..nb {
        let mb = &lc.mblocks[b];
        if mb.start < mb.end {
            term_succs(&lc.insts[mb.end as usize - 1], &lc.jt_targets, &mut succs);
            for &su_id in &succs {
                let Some(&su) = id_to_idx.get(su_id as usize) else { continue };
                if su != NONE && (su as usize) < nb {
                    preds[su as usize].push(b as u32);
                    succs_idx[b].push(su);
                }
            }
        }
    }
    // BFS reachability from entry block 0 so unreachable dead blocks never
    // confuse dominance or preheader detection.
    let mut reach = vec![false; nb];
    let mut q: Vec<usize> = Vec::with_capacity(nb);
    reach[0] = true;
    q.push(0);
    let mut head = 0usize;
    while head < q.len() {
        let u = q[head];
        head += 1;
        for &v in &succs_idx[u] {
            let vi = v as usize;
            if !reach[vi] {
                reach[vi] = true;
                q.push(vi);
            }
        }
    }
    let mb_in_loop = |lc: &LowerCtx, b: u32, target_loop: u32| -> bool {
        let irb = lc.mblocks[b as usize].ir_block;
        block_in_loop(lc, irb, target_loop)
    };
    let mut loop_blocks: Vec<smallvec::SmallVec<[u32; 4]>> = vec![smallvec::SmallVec::new(); nl];
    let mut loop_has_call = vec![false; nl];
    let mut loop_header = vec![NONE; nl];
    for b in 0..nb {
        if !reach[b] {
            continue;
        }
        let irb = lc.mblocks[b].ir_block;
        if irb == NONE {
            continue;
        }
        let mut l = lc.loop_of.get(irb as usize).copied().unwrap_or(NONE);
        while l != NONE {
            let li = l as usize;
            loop_blocks[li].push(b as u32);
            if !loop_has_call[li] {
                let mb = &lc.mblocks[b];
                for i in mb.start..mb.end {
                    if matches!(
                        lc.insts[i as usize],
                        MInst::Call { .. } | MInst::RawCall { .. } | MInst::CallInd { .. } | MInst::CallIndMem { .. } | MInst::Invoke { .. } | MInst::Asm { .. } | MInst::TlsAddr { .. }
                    ) {
                        loop_has_call[li] = true;
                        break;
                    }
                }
            }
            if loop_header[li] == NONE && preds[b].iter().any(|&pr| reach[pr as usize] && !mb_in_loop(lc, pr, l)) {
                loop_header[li] = b as u32;
            }
            l = lc.loop_parent[li];
        }
    }
    let mut pre_inserts: Vec<(usize, MInst)> = Vec::new();
    let mut rewrites: Vec<(usize, MInst)> = Vec::new();
    let mut claimed = vec![false; lc.insts.len()];
    let mut order: Vec<usize> = (0..nl).collect();
    order.sort_by_key(|&li| loop_blocks[li].len());
    for li in order {
        let l = li as u32;
        if loop_has_call[li] || loop_blocks[li].is_empty() || mb_in_loop(lc, 0, l) {
            continue;
        }
        let hdr = loop_header[li];
        if hdr == NONE || hdr == 0 {
            continue;
        }
        let mut outside_preds: smallvec::SmallVec<[u32; 2]> = smallvec::SmallVec::new();
        for &pr in &preds[hdr as usize] {
            if reach[pr as usize] && !mb_in_loop(lc, pr, l) {
                outside_preds.push(pr);
            }
        }
        if outside_preds.len() != 1 {
            continue;
        }
        let pre = outside_preds[0] as usize;
        let pre_mb = &lc.mblocks[pre];
        if pre_mb.start == pre_mb.end {
            continue;
        }
        // Reject Invoke terminators (cannot insert after/before an invoking edge safely).
        if matches!(lc.insts[pre_mb.end as usize - 1], MInst::Invoke { .. }) {
            continue;
        }
        // Reject irreducible loops with outside entries into non-header blocks.
        if loop_blocks[li]
            .iter()
            .any(|&b| b != hdr && preds[b as usize].iter().any(|&pr| reach[pr as usize] && !mb_in_loop(lc, pr, l)))
        {
            continue;
        }
        let mut counts: Vec<([u64; 2], bool, smallvec::SmallVec<[usize; 6]>)> = Vec::new();
        for &b in &loop_blocks[li] {
            let mb = &lc.mblocks[b as usize];
            for i in mb.start as usize..mb.end as usize {
                if claimed[i] {
                    continue;
                }
                if let MInst::VAluPoolV { bits, wide, .. } = lc.insts[i] {
                    if let Some(e) = counts.iter_mut().find(|e| e.0 == bits && e.1 == wide) {
                        e.2.push(i);
                    } else {
                        counts.push((bits, wide, smallvec::smallvec![i]));
                    }
                }
            }
        }
        if !counts.iter().any(|e| e.2.len() >= 2) {
            continue;
        }
        // Only hoist `VAluPoolV` constants when the loop has spare vector
        // registers to hold them without spilling or rematerializing: a
        // folded `[rip + ...]` operand is cheaper than evicting live loop
        // state (e.g. multi-way hash kernels) or emitting `vmovdqa [rip]`
        // before every use.
        let avail_vregs: usize = if crate::upper::enabled(&lc.features) { 30 } else { 15 };
        let peak_vecs = loop_vec_pressure(lc, &loop_blocks[li], hdr);
        let max_hoist = avail_vregs.saturating_sub(peak_vecs).min(2);
        if max_hoist == 0 {
            continue;
        }
        counts.sort_by_key(|a| std::cmp::Reverse(a.2.len()));
        let mut hoisted_here = 0usize;
        for (bits, wide, idxs) in counts {
            if idxs.len() < 2 || hoisted_here >= max_hoist {
                continue;
            }
            let c = Reg::vreg(forge_codegen::VReg(lc.vreg_class.len() as u32));
            lc.vreg_class.push(RegClass::Vector);
            let def = if wide {
                MInst::VConst256 { rd: c, bits: [bits[0], bits[1], bits[0], bits[1]] }
            } else {
                MInst::VConst { rd: c, bits }
            };
            pre_inserts.push((pre, def));
            for i in idxs {
                claimed[i] = true;
                let MInst::VAluPoolV { op, rd, rn, .. } = lc.insts[i] else { unreachable!() };
                let repl = if wide {
                    MInst::VexAlu256 { op, rd, rn, rm: c }
                } else {
                    let comm = matches!(
                        op,
                        sse::ANDPS | sse::XORPS | sse::ORPS | sse::PAND | sse::POR | sse::PXOR
                    );
                    MInst::VAlu { op, comm, rd, rn, rm: c }
                };
                rewrites.push((i, repl));
            }
            hoisted_here += 1;
        }
    }
    if pre_inserts.is_empty() {
        return;
    }
    for (i, repl) in rewrites {
        lc.insts[i] = repl;
    }
    let mut drop_inst = vec![false; lc.insts.len()];
    if lc.avx {
        let mut vuses = vec![0u32; lc.vreg_class.len()];
        let infos = std::mem::take(&mut lc.call_infos);
        for mi in &mut lc.insts {
            mi.visit_operands(&infos, &mut |r, k| {
                if k == OperandKind::Use
                    && let Some(v) = r.as_vreg()
                {
                    vuses[v.index()] = vuses[v.index()].saturating_add(1);
                }
            });
        }
        for b in 0..nb {
            let start = lc.mblocks[b].start as usize;
            let end = lc.mblocks[b].end as usize;
            for i in start..end {
                if !claimed[i] {
                    continue;
                }
                let MInst::VAlu { op, comm: true, rd, rn, rm: c } = lc.insts[i] else { continue };
                let Some(rv) = rn.as_vreg() else { continue };
                if vuses[rv.index()] != 1 {
                    continue;
                }
                let scan_lo = i.saturating_sub(4).max(start);
                for j in (scan_lo..i).rev() {
                    match lc.insts[j] {
                        MInst::Load { op: LoadOp::V128, rd: lrd, mem } if lrd == rn => {
                            let (mem_ok, r0, r1) = match mem {
                                AMode::Base { base, .. } => (base.as_vreg().is_some(), Some(base), None),
                                AMode::Index { base, index, .. } => {
                                    (base.as_vreg().is_some() && index.as_vreg().is_some(), Some(base), Some(index))
                                }
                                AMode::Slot { .. } | AMode::InArg { .. } | AMode::OutArg { .. } | AMode::Spill(_) => (true, None, None),
                                AMode::SlotIndex { index, .. } => (index.as_vreg().is_some(), Some(index), None),
                            };
                            let mut clobbered = false;
                            if mem_ok {
                                for k in (j + 1)..i {
                                    if drop_inst[k] {
                                        continue;
                                    }
                                    lc.insts[k].visit_operands(&infos, &mut |r, kind| {
                                        if kind != OperandKind::Use
                                            && (*r == rn || r0 == Some(*r) || r1 == Some(*r))
                                        {
                                            clobbered = true;
                                        }
                                    });
                                    if clobbered {
                                        break;
                                    }
                                }
                            }
                            if mem_ok && !clobbered {
                                lc.insts[i] = MInst::VAluMem { op, rd, rn: c, mem };
                                drop_inst[j] = true;
                            }
                            break;
                        }
                        MInst::Load { .. }
                        | MInst::VAlu { .. }
                        | MInst::VAluImm { .. }
                        | MInst::VAluMem { .. }
                        | MInst::VAluPoolV { .. }
                        | MInst::VUn { .. }
                        | MInst::VUnMem { .. }
                        | MInst::VexAlu256 { .. }
                        | MInst::VexBroadcastMem { .. }
                        | MInst::VConst { .. }
                        | MInst::VConst256 { .. }
                        | MInst::Lea { .. }
                        | MInst::LeaIndex { .. }
                        | MInst::Mov { .. }
                        | MInst::MovImm { .. } => {}
                        _ => break,
                    }
                }
            }
        }
        lc.call_infos = infos;
    }
    let mut by_block: Vec<smallvec::SmallVec<[MInst; 2]>> = vec![smallvec::SmallVec::new(); nb];
    for (b, mi) in pre_inserts {
        by_block[b].push(mi);
    }
    let extra: usize = by_block.iter().map(|v| v.len()).sum();
    let has_locs = lc.inst_locs.len() == lc.insts.len();
    let mut new_insts = Vec::with_capacity(lc.insts.len() + extra);
    let mut new_locs = if has_locs { Vec::with_capacity(lc.inst_locs.len() + extra) } else { Vec::new() };
    for b in 0..nb {
        let old_start = lc.mblocks[b].start as usize;
        let old_end = lc.mblocks[b].end as usize;
        let new_start = new_insts.len() as u32;
        let has_drop = (old_start..old_end).any(|k| drop_inst[k]);
        if !has_drop && (by_block[b].is_empty() || old_start == old_end) {
            new_insts.extend_from_slice(&lc.insts[old_start..old_end]);
            if has_locs {
                new_locs.extend_from_slice(&lc.inst_locs[old_start..old_end]);
            }
        } else if by_block[b].is_empty() {
            for k in old_start..old_end {
                if !drop_inst[k] {
                    new_insts.push(lc.insts[k]);
                    if has_locs {
                        new_locs.push(lc.inst_locs[k]);
                    }
                }
            }
        } else {
            // Insert before the terminator (and before an adjacent flag-setting
            // instruction if the terminator reads flags).
            let mut split = old_end - 1;
            // VConst / VConst256 never clobbers EFLAGS, so placing right before
            // the terminator is safe even when a preceding cmp/test feeds Jcc;
            // keeping it before an immediately-preceding cmp/test preserves
            // macro-fusion of cmp+jcc.
            if split > old_start
                && matches!(lc.insts[split], MInst::CondBr { .. })
                && !lc.insts[split - 1].keeps_flags()
            {
                split -= 1;
            }
            for k in old_start..split {
                if !drop_inst[k] {
                    new_insts.push(lc.insts[k]);
                    if has_locs {
                        new_locs.push(lc.inst_locs[k]);
                    }
                }
            }
            new_insts.extend_from_slice(&by_block[b]);
            if has_locs {
                let loc = lc.inst_locs[split];
                new_locs.resize(new_locs.len() + by_block[b].len(), loc);
            }
            for k in split..old_end {
                if !drop_inst[k] {
                    new_insts.push(lc.insts[k]);
                    if has_locs {
                        new_locs.push(lc.inst_locs[k]);
                    }
                }
            }
        }
        lc.mblocks[b].start = new_start;
        lc.mblocks[b].end = new_insts.len() as u32;
    }
    lc.insts = new_insts;
    if has_locs {
        lc.inst_locs = new_locs;
    }
}

/// Estimates peak simultaneous live vector virtual registers inside a loop.
/// Counts vector vregs carried into/across the loop (header block params and
/// vector vregs used in the loop but defined outside) plus the peak local
/// vector vregs live simultaneously within any block of the loop.
fn loop_vec_pressure(lc: &mut LowerCtx, blocks: &[u32], hdr: u32) -> usize {
    use rustc_hash::{FxHashMap, FxHashSet};
    let is_vec = |r: Reg, classes: &[RegClass]| -> Option<u32> {
        let v = r.as_vreg()?;
        matches!(classes.get(v.index()).copied(), Some(RegClass::Float | RegClass::Vector)).then_some(v.0)
    };
    let mut def_in_loop: FxHashSet<u32> = FxHashSet::default();
    let mut def_block: FxHashMap<u32, u32> = FxHashMap::default();
    let mut live_in: FxHashSet<u32> = FxHashSet::default();
    let mut cross_block: FxHashSet<u32> = FxHashSet::default();
    let infos = std::mem::take(&mut lc.call_infos);
    for &b in blocks {
        let mb = &lc.mblocks[b as usize];
        for &p in &lc.params_pool[mb.params.0 as usize..mb.params.1 as usize] {
            if matches!(lc.vreg_class.get(p.index()).copied(), Some(RegClass::Float | RegClass::Vector)) {
                let v = p.0;
                def_in_loop.insert(v);
                def_block.insert(v, b);
                if b == hdr {
                    live_in.insert(v);
                }
                cross_block.insert(v);
            }
        }
        for i in mb.start as usize..mb.end as usize {
            lc.insts[i].visit_operands(&infos, &mut |r, k| {
                if k != OperandKind::Use
                    && let Some(v) = is_vec(*r, &lc.vreg_class)
                {
                    def_in_loop.insert(v);
                    def_block.entry(v).or_insert(b);
                }
            });
        }
    }
    for &b in blocks {
        let mb = &lc.mblocks[b as usize];
        for i in mb.start as usize..mb.end as usize {
            lc.insts[i].visit_operands(&infos, &mut |r, k| {
                if k != OperandKind::Def
                    && let Some(v) = is_vec(*r, &lc.vreg_class)
                {
                    if !def_in_loop.contains(&v) {
                        live_in.insert(v);
                        cross_block.insert(v);
                    } else if def_block.get(&v).copied() != Some(b) {
                        cross_block.insert(v);
                    }
                }
            });
        }
    }
    let mut peak = live_in.len();
    let mut last_use: FxHashMap<u32, usize> = FxHashMap::default();
    let mut active: FxHashSet<u32> = FxHashSet::default();
    for &b in blocks {
        let mb = &lc.mblocks[b as usize];
        last_use.clear();
        active.clear();
        for i in mb.start as usize..mb.end as usize {
            lc.insts[i].visit_operands(&infos, &mut |r, k| {
                if k != OperandKind::Def
                    && let Some(v) = is_vec(*r, &lc.vreg_class)
                    && !live_in.contains(&v)
                {
                    last_use.insert(v, i);
                }
            });
        }
        for &v in last_use.keys() {
            if def_block.get(&v).copied() != Some(b) {
                active.insert(v);
            }
        }
        peak = peak.max(live_in.len() + active.len());
        for i in mb.start as usize..mb.end as usize {
            let mut defs: smallvec::SmallVec<[u32; 4]> = smallvec::SmallVec::new();
            let mut uses: smallvec::SmallVec<[u32; 4]> = smallvec::SmallVec::new();
            lc.insts[i].visit_operands(&infos, &mut |r, k| {
                if let Some(v) = is_vec(*r, &lc.vreg_class)
                    && !live_in.contains(&v)
                {
                    if k != OperandKind::Def {
                        uses.push(v);
                    }
                    if k != OperandKind::Use {
                        defs.push(v);
                    }
                }
            });
            for v in uses {
                if !cross_block.contains(&v) && last_use.get(&v).copied() == Some(i) {
                    active.remove(&v);
                }
            }
            for v in defs {
                active.insert(v);
            }
            peak = peak.max(live_in.len() + active.len());
        }
    }
    lc.call_infos = infos;
    peak
}

/// Removes pure instructions whose virtual-register result is never used
/// (e.g. a constant materialized at its definition whose uses in later
/// blocks were all folded into immediates).
fn machine_dce(lc: &mut LowerCtx, uses: &mut Vec<u32>, dead: &mut Vec<bool>, widths: &mut Vec<u32>) {
    let nv = lc.vreg_class.len();
    uses.clear();
    uses.resize(nv, 0);
    widths.clear();
    widths.resize(nv, 64);
    let infos = std::mem::take(&mut lc.call_infos);

    // Sound Knaster-Tarski post-fixpoint bit-width propagation across non-entry
    // block parameters (`wave7_spill_zero_and_bits.lean` §4.5-4.6).
    let mut param_edges: Vec<(u32, u32)> = Vec::new();
    let mut tracked_params: Vec<u32> = Vec::new();
    if !lc.params_pool.is_empty() && lc.mblocks.len() > 1 {
        let mut id_to_idx = vec![NONE; lc.num_mblock_ids as usize];
        for (idx, mb) in lc.mblocks.iter().enumerate() {
            if (mb.id as usize) < id_to_idx.len() {
                id_to_idx[mb.id as usize] = idx as u32;
            }
        }
        let mut pred_counts = vec![0u32; lc.mblocks.len()];
        let mut bad_block = vec![false; lc.mblocks.len()];
        let mut succs = smallvec::SmallVec::<[u32; 4]>::new();
        for mb in &lc.mblocks {
            if mb.start == mb.end {
                continue;
            }
            let term = lc.insts[mb.end as usize - 1];
            term_succs(&term, &lc.jt_targets, &mut succs);
            if let MInst::Invoke { pad, .. } = term
                && let Some(&pi) = id_to_idx.get(pad as usize)
                && pi != NONE
            {
                bad_block[pi as usize] = true;
            }
            let args = &lc.args_pool[mb.args.0 as usize..mb.args.1 as usize];
            let mut off = 0usize;
            for &s in &succs {
                let Some(&ti) = id_to_idx.get(s as usize) else { continue };
                if ti == NONE {
                    continue;
                }
                let tmb = &lc.mblocks[ti as usize];
                let np = (tmb.params.1 - tmb.params.0) as usize;
                pred_counts[ti as usize] += 1;
                if off + np <= args.len() {
                    let params = &lc.params_pool[tmb.params.0 as usize..tmb.params.1 as usize];
                    for k in 0..np {
                        param_edges.push((args[off + k].index() as u32, params[k].index() as u32));
                    }
                    off += np;
                } else {
                    bad_block[ti as usize] = true;
                }
            }
            if off != args.len() {
                for &s in &succs {
                    if let Some(&ti) = id_to_idx.get(s as usize) && ti != NONE {
                        bad_block[ti as usize] = true;
                    }
                }
            }
        }
        for (bi, mb) in lc.mblocks.iter().enumerate().skip(1) {
            if pred_counts[bi] == 0 || bad_block[bi] {
                continue;
            }
            for &p in &lc.params_pool[mb.params.0 as usize..mb.params.1 as usize] {
                let pi = p.index();
                if pi < nv && lc.vreg_class[pi] == RegClass::Int {
                    widths[pi] = 0;
                    tracked_params.push(pi as u32);
                }
            }
        }
    }
    if !tracked_params.is_empty() {
        let mut is_tracked = vec![false; nv];
        for &p in &tracked_params {
            is_tracked[p as usize] = true;
        }
        let mut prev_param_w = vec![0u32; nv];
        let mut converged = false;
        for round in 0..8 {
            let mut changed = false;
            for mi in lc.insts.iter() {
                if let Some((rd, bits)) = unsigned_result(*mi, widths) && let Some(v) = rd.as_vreg() {
                    let vi = v.index();
                    if widths[vi] != bits {
                        widths[vi] = bits;
                        changed = true;
                    }
                } else if let MInst::Mulx { sz: Sz::L, hi, lo: Some(lo), .. } = *mi {
                    if let Some(v) = hi.as_vreg() && widths[v.index()] != 32 {
                        widths[v.index()] = 32;
                        changed = true;
                    }
                    if let Some(v) = lo.as_vreg() && widths[v.index()] != 32 {
                        widths[v.index()] = 32;
                        changed = true;
                    }
                }
            }
            for &p in &tracked_params {
                prev_param_w[p as usize] = widths[p as usize];
            }
            for &(a, p) in &param_edges {
                let pi = p as usize;
                if is_tracked[pi] {
                    let aw = widths[a as usize];
                    if aw > widths[pi] {
                        widths[pi] = aw;
                        changed = true;
                    }
                }
            }
            if !changed {
                converged = true;
                break;
            }
            // Widen any still-growing loop param to 64 after round 4 so the lattice
            // always reaches an exact sound post-fixpoint (`wave7_spill_zero_and_bits.lean` §4.6).
            if round == 4 {
                for &p in &tracked_params {
                    let pi = p as usize;
                    if widths[pi] > prev_param_w[pi] {
                        widths[pi] = 64;
                    }
                }
            }
        }
        if !converged {
            widths.fill(64);
        }
    }

    for mi in lc.insts.iter_mut() {
        if let MInst::Ext { signed, from, rd, rn, .. } = *mi
            && let Some(v) = rn.as_vreg()
            && widths[v.index()] + u32::from(signed) <= from.bits()
        {
            *mi = MInst::Mov { rd, rm: rn };
        }
        if let Some((rd, bits)) = unsigned_result(*mi, widths) && let Some(v) = rd.as_vreg() {
            widths[v.index()] = bits;
        } else if let MInst::Mulx { sz: Sz::L, hi, lo: Some(lo), .. } = *mi {
            if let Some(v) = hi.as_vreg() {
                widths[v.index()] = 32;
            }
            if let Some(v) = lo.as_vreg() {
                widths[v.index()] = 32;
            }
        }
        mi.visit_operands(&infos, &mut |r, k| {
            if k == OperandKind::Use
                && let Some(v) = r.as_vreg()
            {
                uses[v.index()] += 1;
            }
        });
    }
    for &a in &lc.args_pool {
        uses[a.index()] += 1;
    }
    dead.clear();
    dead.resize(lc.insts.len(), false);
    let mut any = false;
    for i in (0..lc.insts.len()).rev() {
        let mut mi = lc.insts[i];
        if !is_pure_def(&mi) {
            continue;
        }
        let mut has_def = false;
        let mut all_dead = true;
        mi.visit_operands(&infos, &mut |r, k| {
            if k != OperandKind::Use {
                has_def = true;
                match r.as_vreg() {
                    Some(d) if uses[d.index()] == 0 => {}
                    _ => all_dead = false,
                }
            }
        });
        if !has_def || !all_dead {
            continue;
        }
        dead[i] = true;
        any = true;
        mi.visit_operands(&infos, &mut |r, k| {
            if k == OperandKind::Use
                && let Some(v) = r.as_vreg()
            {
                uses[v.index()] -= 1;
            }
        });
    }
    // Write a single-use result directly to its copy destination. Work on
    // SSA values so edge arguments and uses in other blocks also count.
    for mb in &lc.mblocks {
        for i in mb.start as usize..mb.end as usize {
            if dead[i] { continue; }
            let Some((dst, src)) = lc.insts[i].copy_regs() else { continue };
            let Some(v) = src.as_vreg() else { continue };
            if uses[v.index()] != 1 || dst.as_vreg().is_some_and(|d| lc.vreg_class[v.index()] != lc.vreg_class[d.index()]) {
                continue;
            }
            for j in (i.saturating_sub(4).max(mb.start as usize)..i).rev() {
                if dead[j] { continue; }
                let mut producer = lc.insts[j];
                if producer.clobbers(&infos).is_some() { break; }
                if producer.copy_regs() == Some((src, dst)) {
                    dead[j] = true;
                    dead[i] = true;
                    any = true;
                    break;
                }
                let mut found = false;
                let mut conflict = false;
                producer.visit_operands(&infos, &mut |r, kind| {
                    conflict |= *r == dst;
                    if *r == src && kind == OperandKind::Def {
                        *r = dst;
                        found = true;
                    }
                });
                if conflict { break; }
                if found {
                    lc.insts[j] = producer;
                    dead[i] = true;
                    any = true;
                    break;
                }
            }
        }
    }
    // A comparison equal to the previous one of its block, with only
    // flag-preserving instructions between that leave its operands alone
    // (two selects on one condition: `cmp; cmov; cmp; cmov`).
    for mb in lc.mblocks.iter() {
        let mut cur: Option<MInst> = None;
        let mut cur_producer: Option<usize> = None;
        let mut cur_cmp: Option<(MInst, usize)> = None;
        let mut result_flags_only = false;
        let mut no_parity = false;
        let mut zext32 = false;
        let mut cur_bits = 64u32;
        for i in mb.start as usize..mb.end as usize {
            if dead[i] {
                continue;
            }
            let mut mi = lc.insts[i];
            match mi {
                MInst::Cmp { .. }
                | MInst::CmpImm { .. }
                | MInst::Test { .. }
                | MInst::TestImm { .. }
                | MInst::BtImm { .. }
                | MInst::FCmp { .. } => {
                    if let MInst::CmpImm { sz, rn, imm: 0 } = mi {
                        mi = MInst::Test { sz, rn, rm: rn };
                    }
                    let mut flag_producer: Option<usize> = None;
                    let mask = if cur == Some(mi) {
                        flag_producer = cur_producer;
                        Some(if no_parity {
                            FlagMask::ZeroSign
                        } else if result_flags_only {
                            FlagMask::Result
                        } else {
                            FlagMask::All
                        })
                    } else if let Some((cmp_mi, prod)) = cur_cmp && cmp_mi == mi {
                        flag_producer = Some(prod);
                        Some(FlagMask::All)
                    } else if zext32
                        && let (
                            Some(MInst::Test { sz: Sz::L, rn, rm }),
                            MInst::Test { sz: Sz::Q, rn: qn, rm: qm },
                        ) = (cur, mi)
                        && rn == rm
                        && qn == rn
                        && qm == rn
                    {
                        flag_producer = cur_producer;
                        // A 32-bit ALU/shift write zero-extends `rn` to 64 bits: ZF and PF always match
                        // `testq rn, rn`, logical ops also clear CF/OF, and SF (=0 in 64 bits)
                        // matches whenever bit 31 of the result is known to be clear.
                        let sign_clear = cur_bits <= 31;
                        Some(if no_parity {
                            FlagMask::ZeroOnly
                        } else {
                            match (result_flags_only, sign_clear) {
                                (false, true) => FlagMask::All,
                                (false, false) => FlagMask::NoSign,
                                (true, true) => FlagMask::Result,
                                (true, false) => FlagMask::ZeroParity,
                            }
                        })
                    } else if let (
                            Some(MInst::Test { sz: Sz::L | Sz::Q, rn, rm }),
                            MInst::Test { sz: narrow @ (Sz::B | Sz::W), rn: qn, rm: qm },
                        ) = (cur, mi)
                        && rn == rm
                        && qn == rn
                        && qm == rn
                        && cur_bits <= narrow.bits()
                    {
                        flag_producer = cur_producer;
                        // Upper bits at or above `narrow.bits()` are known zero (`wave6_perf_and_logic.lean` §3):
                        // wide ZF and PF match `testb`/`testw`, logical ops also clear CF/OF,
                        // and SF (= 0) matches whenever `cur_bits < narrow.bits()`.
                        let sign_ok = cur_bits < narrow.bits();
                        Some(if no_parity {
                            if sign_ok { FlagMask::ZeroSign } else { FlagMask::ZeroOnly }
                        } else {
                            match (result_flags_only, sign_ok) {
                                (false, true) => FlagMask::All,
                                (false, false) => FlagMask::NoSign,
                                (true, true) => FlagMask::Result,
                                (true, false) => FlagMask::ZeroParity,
                            }
                        })
                    } else {
                        None
                    };
                    if let Some(mask) = mask && reads_within_flags(&lc.insts, dead, i + 1, mb.end as usize, mask) {
                        if let Some(prod) = flag_producer {
                            match &mut lc.insts[prod] {
                                MInst::Alu { flags, .. } | MInst::AluImm { flags, .. } => *flags = true,
                                _ => {}
                            }
                        }
                        dead[i] = true;
                        any = true;
                    } else {
                        cur = Some(mi);
                        cur_producer = None;
                        cur_cmp = None;
                        result_flags_only = false;
                        no_parity = false;
                        zext32 = false;
                        cur_bits = 64;
                    }
                }
                MInst::Alu { op, sz, rd, rn, rm, .. }
                    if matches!(op, AluOp::And | AluOp::Or | AluOp::Xor | AluOp::Add | AluOp::Sub | AluOp::Adc | AluOp::Sbb) => {
                    // Arithmetic agrees with TEST on ZF, SF and PF only.
                    // Keep the ALU form when those flags are live at emission.
                    result_flags_only = matches!(op, AluOp::Add | AluOp::Sub | AluOp::Adc | AluOp::Sbb);
                    no_parity = false;
                    zext32 = sz == Sz::L;
                    cur_bits = unsigned_result(mi, widths).map_or(64, |(_, b)| b);
                    cur = Some(MInst::Test { sz, rn: rd, rm: rd });
                    cur_producer = Some(i);
                    cur_cmp = if op == AluOp::Sub && rd != rn && rd != rm {
                        Some((MInst::Cmp { sz, rn, rm }, i))
                    } else {
                        None
                    };
                }
                MInst::AluImm { op, sz, rd, rn, imm, .. }
                    if matches!(op, AluOp::And | AluOp::Or | AluOp::Xor | AluOp::Add | AluOp::Sub | AluOp::Adc | AluOp::Sbb) => {
                    result_flags_only = matches!(op, AluOp::Add | AluOp::Sub | AluOp::Adc | AluOp::Sbb);
                    no_parity = false;
                    zext32 = sz == Sz::L;
                    cur_bits = unsigned_result(mi, widths).map_or(64, |(_, b)| b);
                    cur = Some(MInst::Test { sz, rn: rd, rm: rd });
                    cur_producer = Some(i);
                    cur_cmp = if op == AluOp::Sub && rd != rn && imm != 0 {
                        Some((MInst::CmpImm { sz, rn, imm }, i))
                    } else {
                        None
                    };
                }
                MInst::AluMem { op, sz, rd, .. }
                    if matches!(op, AluOp::And | AluOp::Or | AluOp::Xor | AluOp::Add | AluOp::Sub | AluOp::Adc | AluOp::Sbb) => {
                    result_flags_only = matches!(op, AluOp::Add | AluOp::Sub | AluOp::Adc | AluOp::Sbb);
                    no_parity = false;
                    zext32 = sz == Sz::L;
                    cur_bits = unsigned_result(mi, widths).map_or(64, |(_, b)| b);
                    cur = Some(MInst::Test { sz, rn: rd, rm: rd });
                    cur_producer = None;
                    cur_cmp = None;
                }
                MInst::ShiftImm { op: ShOp::Shl | ShOp::Shr | ShOp::Sar, sz, rd, amt, .. }
                    if u32::from(amt) % sz.bits() != 0 => {
                    result_flags_only = true;
                    no_parity = false;
                    zext32 = sz == Sz::L;
                    cur_bits = unsigned_result(mi, widths).map_or(64, |(_, b)| b);
                    cur = Some(MInst::Test { sz, rn: rd, rm: rd });
                    cur_producer = None;
                    cur_cmp = None;
                }
                MInst::Un { op: UnOp::Neg | UnOp::NegFlags, sz, rd, .. } => {
                    result_flags_only = true;
                    no_parity = false;
                    zext32 = sz == Sz::L;
                    cur_bits = unsigned_result(mi, widths).map_or(64, |(_, b)| b);
                    cur = Some(MInst::Test { sz, rn: rd, rm: rd });
                    cur_producer = None;
                    cur_cmp = None;
                }
                // BMI1 `andn`/`blsr`/`blsi` set ZF and SF faithfully (PF is undefined;
                // `blsr`/`blsi` set CF from src ==/!= 0, NEVER FlagMask::All).
                // `blsmsk` always sets ZF = 0 and is intentionally excluded here.
                MInst::Bmi { op: BmiOp::Andn, sz, rd, .. }
                | MInst::BmiUn { op: BmiUnOp::Blsr | BmiUnOp::Blsi, sz, rd, .. } => {
                    result_flags_only = true;
                    no_parity = true;
                    zext32 = sz == Sz::L;
                    cur_bits = unsigned_result(mi, widths).map_or(64, |(_, b)| b);
                    cur = Some(MInst::Test { sz, rn: rd, rm: rd });
                    cur_producer = None;
                    cur_cmp = None;
                }
                MInst::ShiftImm { op: ShOp::Shl | ShOp::Shr | ShOp::Sar, sz, rd, amt, .. }
                    if matches!(sz, Sz::L | Sz::Q) && amt != 0 && u32::from(amt) < sz.bits() => {
                    // A nonzero constant shift sets ZF, SF and PF from its result.
                    // CF/OF do not generally agree with TEST, and no shift by a
                    // masked-to-zero count can supply these flags.
                    result_flags_only = true;
                    zext32 = sz == Sz::L;
                    no_parity = false;
                    cur_bits = unsigned_result(mi, widths).map_or(64, |(_, b)| b);
                    cur = Some(MInst::Test { sz, rn: rd, rm: rd });
                    cur_producer = None;
                    cur_cmp = None;
                }
                _ if !mi.keeps_flags() => {
                    cur = None;
                    cur_producer = None;
                    cur_cmp = None;
                    no_parity = false;
                    zext32 = false;
                    cur_bits = 64;
                }
                _ => {
                    let invalidates = |mi: &mut MInst, c: MInst| {
                        let (a, b) = match c {
                            MInst::Cmp { rn, rm, .. } | MInst::Test { rn, rm, .. } | MInst::FCmp { rn, rm, .. } => (rn, rm),
                            MInst::CmpImm { rn, .. } | MInst::TestImm { rn, .. } | MInst::BtImm { rn, .. } => (rn, rn),
                            _ => unreachable!(),
                        };
                        let mut hit = false;
                        mi.visit_operands(&infos, &mut |r, k| hit |= k != OperandKind::Use && (*r == a || *r == b));
                        hit
                    };
                    if let Some(c) = cur && invalidates(&mut mi, c) {
                        cur = None;
                        cur_producer = None;
                        zext32 = false;
                        cur_bits = 64;
                    }
                    if let Some((c, _)) = cur_cmp && invalidates(&mut mi, c) {
                        cur_cmp = None;
                    }
                }
            }
        }
    }
    if peepholes() {
        any |= fold_test_neg_pow2(lc, dead);
        any |= three_way_sbb(lc, &infos, uses, dead);
        any |= narrow_ext_tests(lc, &infos, uses, dead);
        any |= merge_const_stores(lc, &infos, dead);
        any |= merge_zero_stores(lc, &infos, dead);
        any |= merge_zero_stores_v256(lc, &infos, dead);
    }
    lc.call_infos = infos;
    if !any {
        return;
    }
    let mut w = 0;
    for mb in lc.mblocks.iter_mut() {
        let start = w;
        for i in mb.start as usize..mb.end as usize {
            if !dead[i] {
                lc.insts[w] = lc.insts[i];
                w += 1;
            }
        }
        mb.start = start as u32;
        mb.end = w as u32;
    }
    lc.insts.truncate(w);
    forge_codegen::lines::compact_locs(&mut lc.inst_locs, dead, w);
}

/// Rewrites `test $-2^k, r` (`k in 1..=7`) followed solely by `E`/`Ne` flag
/// consumers into 3-4 byte macro-fusing `cmp $(2^k - 1), r` (`Be`/`A`)
/// (`wave7_spill_zero_and_bits.lean` §5.1-5.2).
fn fold_test_neg_pow2(lc: &mut LowerCtx, dead: &[bool]) -> bool {
    let mut any = false;
    for mb in &lc.mblocks {
        let (start, end) = (mb.start as usize, mb.end as usize);
        for i in start..end {
            if dead[i] {
                continue;
            }
            let MInst::TestImm { sz: sz @ (Sz::L | Sz::Q), rn, imm } = lc.insts[i] else { continue };
            if !(-128..0).contains(&imm) {
                continue;
            }
            let pow2 = (-imm) as u32;
            if pow2 < 2 || !pow2.is_power_of_two() {
                continue;
            }
            let mut reader_idxs = smallvec::SmallVec::<[usize; 4]>::new();
            let mut ok = true;
            for k in (i + 1)..end {
                if dead[k] {
                    continue;
                }
                let mi = lc.insts[k];
                if mi.reads_flags() {
                    match mi {
                        MInst::CondBr { cc: Cc::E | Cc::Ne, .. }
                        | MInst::Setcc { cc: Cc::E | Cc::Ne, .. }
                        | MInst::Cmov { cc: Cc::E | Cc::Ne, .. }
                        | MInst::FCmov { cc: Cc::E | Cc::Ne, .. } => {
                            reader_idxs.push(k);
                        }
                        _ => {
                            ok = false;
                            break;
                        }
                    }
                }
                if !mi.keeps_flags() {
                    break;
                }
            }
            if !ok || reader_idxs.is_empty() {
                continue;
            }
            lc.insts[i] = MInst::CmpImm { sz, rn, imm: (pow2 - 1) as i32 };
            for &k in &reader_idxs {
                let remap = |cc: &mut Cc| match *cc {
                    Cc::E => *cc = Cc::Be,
                    Cc::Ne => *cc = Cc::A,
                    _ => {}
                };
                match &mut lc.insts[k] {
                    MInst::CondBr { cc, .. }
                    | MInst::Setcc { cc, .. }
                    | MInst::Cmov { cc, .. }
                    | MInst::FCmov { cc, .. } => remap(cc),
                    _ => {}
                }
            }
            any = true;
        }
    }
    any
}

/// `movzx r32, x8; test r32, r32` (or `cmp r32, imm` with an unsigned
/// immediate of the narrow width) when nothing else reads `r32`: `test
/// x8, x8` (`cmp x8, imm`). CF, ZF and PF agree between the widths; only
/// readers of those are allowed (not SF or OF).
fn narrow_ext_tests(lc: &mut LowerCtx, infos: &[CallInfo], uses: &mut [u32], dead: &mut [bool]) -> bool {
    let mut any = false;
    for mb in &lc.mblocks {
        let (start, end) = (mb.start as usize, mb.end as usize);
        for i in start..end {
            if dead[i] {
                continue;
            }
            let MInst::Ext { signed: false, from: from @ (Sz::B | Sz::W), to: Sz::L | Sz::Q, rd, rn } = lc.insts[i] else { continue };
            let (Some(d), Some(_)) = (rd.as_vreg(), rn.as_vreg()) else { continue };
            if !matches!(uses[d.index()], 1 | 2) {
                continue;
            }
            // The user, in this block, before anything redefines `rn`.
            let mut user = None;
            for j in i + 1..end.min(i + 8) {
                if dead[j] {
                    continue;
                }
                let mut mi = lc.insts[j];
                let mut reads = false;
                let mut redef = false;
                mi.visit_operands(infos, &mut |r, k| {
                    reads |= *r == rd && k == OperandKind::Use;
                    redef |= (*r == rn || *r == rd) && k != OperandKind::Use;
                });
                if reads {
                    user = Some(j);
                    break;
                }
                if redef {
                    break;
                }
            }
            let Some(j) = user else { continue };
            let narrow = match lc.insts[j] {
                MInst::Test { sz: Sz::L | Sz::Q, rn: a, rm: b } if a == rd && b == rd && uses[d.index()] == 2 => {
                    MInst::Test { sz: from, rn, rm: rn }
                }
                MInst::CmpImm { sz: Sz::L | Sz::Q, rn: a, imm } if a == rd && uses[d.index()] == 1 && imm >= 0 && u64::from(imm as u32) < 1u64 << from.bits() => {
                    MInst::CmpImm { sz: from, rn, imm }
                }
                _ => continue,
            };
            // Every reader of these flags, up to the next writer.
            let mut ok = true;
            for k in j + 1..end {
                if dead[k] {
                    continue;
                }
                let mi = lc.insts[k];
                if mi.reads_flags() {
                    ok &= match mi {
                        MInst::Setcc { cc, .. } | MInst::Cmov { cc, .. } | MInst::CondBr { cc, .. } => {
                            matches!(cc, Cc::B | Cc::Ae | Cc::E | Cc::Ne | Cc::Be | Cc::A | Cc::P | Cc::Np)
                        }
                        MInst::CmpBr3 { .. } => true,
                        _ => false,
                    };
                }
                if !ok || !mi.keeps_flags() {
                    break;
                }
            }
            if !ok {
                continue;
            }
            lc.insts[j] = narrow;
            dead[i] = true;
            uses[d.index()] = 0;
            any = true;
        }
    }
    any
}

/// An unsigned three-way comparison, `(a > b) - (a < b)`: `seta r1;
/// setb r2; sub r1, r2` is `seta r1; sbb r1, 0`, the carry of the
/// comparison being `a < b` (`Ord::cmp` on unsigned integers).
fn three_way_sbb(lc: &mut LowerCtx, infos: &[CallInfo], uses: &mut [u32], dead: &mut [bool]) -> bool {
    let mut any = false;
    for mb in &lc.mblocks {
        let (start, end) = (mb.start as usize, mb.end as usize);
        for i in start..end {
            if dead[i] {
                continue;
            }
            let MInst::Alu { op: AluOp::Sub, sz, flags: false, rd, rn, rm } = lc.insts[i] else { continue };
            if rn == rm || rm.as_vreg().is_none_or(|v| uses[v.index()] != 1) {
                continue;
            }
            // Back to `setb rm` and then `seta rn`, over instructions that
            // keep the flags and leave both alone.
            let mut below = None;
            let mut ok = false;
            for j in (start..i).rev() {
                if dead[j] {
                    continue;
                }
                let mut mi = lc.insts[j];
                match (mi, below) {
                    (MInst::Setcc { cc: Cc::B, rd: r }, None) if r == rm => below = Some(j),
                    (MInst::Setcc { cc: Cc::A, rd: r }, Some(_)) if r == rn => {
                        ok = true;
                        break;
                    }
                    _ => {
                        if !mi.keeps_flags() || (mi.reads_flags() && !matches!(mi, MInst::Setcc { .. })) {
                            break;
                        }
                        let mut hit = false;
                        mi.visit_operands(infos, &mut |r, k| hit |= k != OperandKind::Use && (*r == rn || *r == rm));
                        if hit {
                            break;
                        }
                    }
                }
            }
            if let (true, Some(j)) = (ok, below) {
                dead[j] = true;
                uses[rm.as_vreg().unwrap().index()] = 0;
                lc.insts[i] = MInst::AluImm { op: AluOp::Sbb, sz, flags: false, rd, rn, imm: 0 };
                any = true;
            }
        }
    }
    any
}

/// `FORGE_X86_NO_PEEPHOLE=1` turns off [`merge_zero_stores`], the zeroed
/// `setcc` destination (see [`setcc_zero_first`]), [`three_way_sbb`] and
/// [`narrow_ext_tests`].
fn peepholes() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !std::env::var("FORGE_X86_NO_PEEPHOLE").is_ok_and(|v| !v.is_empty() && v != "0"))
}

/// An addressing mode without its displacement, and the displacement.
/// Register bases must be virtual: a physical one may be rewritten by an
/// instruction that does not name it as an operand.
fn split_amode(m: AMode) -> Option<(AMode, i64)> {
    match m {
        AMode::Base { base, disp } => base.is_virtual().then_some((AMode::Base { base, disp: 0 }, disp.into())),
        AMode::Index { base, index, shift, disp } => {
            (base.is_virtual() && index.is_virtual()).then_some((AMode::Index { base, index, shift, disp: 0 }, disp.into()))
        }
        AMode::Slot { slot, off } => Some((AMode::Slot { slot, off: 0 }, off.into())),
        AMode::SlotIndex { .. } | AMode::Spill(_) => None,
        AMode::OutArg { off } => Some((AMode::OutArg { off: 0 }, off.into())),
        AMode::InArg { off } => Some((AMode::InArg { off: 0 }, off.into())),
    }
}

/// A store writes eight zero bytes at `base + disp`. Returns the store of
/// eight zero bytes right below or above it that it can join: the next one
/// in `after` (the instructions that follow it) reached through
/// instructions that neither read nor write memory nor redefine the
/// address registers, and through stores to bytes surely apart from its
/// own. Only immediate stores and the stores of `zeros` (the vector
/// registers this pass made) are such stores: a `Store` of another
/// register may be atomic or volatile, and must stay after every plain store
/// that precedes it.
fn zero_partner(insts: &[MInst], dead: &[bool], infos: &[CallInfo], zeros: u32, after: std::ops::Range<usize>, base: AMode, disp: i64) -> Option<usize> {
    let apart = |m: AMode, size: i64| match split_amode(m) {
        Some((b, d)) if b == base => d + size <= disp || disp + 8 <= d,
        Some((AMode::Slot { .. }, _)) => matches!(base, AMode::Slot { .. }),
        _ => false,
    };
    for j in after {
        if dead[j] {
            continue;
        }
        let mut mi = insts[j];
        match mi {
            MInst::StoreImm { sz: Sz::Q, imm: 0, mem }
                if split_amode(mem).is_some_and(|(b, d)| b == base && (d == disp + 8 || d + 8 == disp)) =>
            {
                return Some(j);
            }
            MInst::StoreImm { sz, mem, .. } if apart(mem, sz.bytes().into()) => {}
            MInst::Store { op: StoreOp::V128, rs, mem } if rs.as_vreg().is_some_and(|v| v.0 >= zeros) && apart(mem, 16) => {}
            MInst::Store { op: StoreOp::F64, rs, mem } if rs.as_vreg().is_some_and(|v| v.0 >= zeros) && apart(mem, 8) => {}
            MInst::Store { op: StoreOp::F32, rs, mem } if rs.as_vreg().is_some_and(|v| v.0 >= zeros) && apart(mem, 4) => {}
            _ if is_pure_def(&mi) => {
                let mut redefines = false;
                mi.visit_operands(infos, &mut |r, k| {
                    redefines |= k != OperandKind::Use
                        && match base {
                            AMode::Base { base, .. } => *r == base,
                            AMode::Index { base, index, .. } => *r == base || *r == index,
                            _ => false,
                        };
                });
                if redefines {
                    return None;
                }
            }
            _ => return None,
        }
    }
    None
}

/// Partner finder for adjacent constant-store coalescing (`wave5_store_merge_and_opts.lean` §1).
/// Returns the first subsequent `StoreImm` of the same width `sz` at `disp ± width`
/// reachable across only non-aliasing `StoreImm` and non-redefining pure defs.
fn const_store_partner(
    insts: &[MInst],
    dead: &[bool],
    infos: &[CallInfo],
    after: std::ops::Range<usize>,
    sz: Sz,
    base: AMode,
    disp: i64,
) -> Option<usize> {
    let width = i64::from(sz.bytes());
    let apart = |m: AMode, size: i64| match split_amode(m) {
        Some((b, d)) if b == base => d + size <= disp || disp + width <= d,
        Some((AMode::Slot { .. }, _)) => matches!(base, AMode::Slot { .. }),
        _ => false,
    };
    for j in after {
        if dead[j] {
            continue;
        }
        let mut mi = insts[j];
        match mi {
            MInst::StoreImm { sz: sz2, mem, .. }
                if sz2 == sz && split_amode(mem).is_some_and(|(b, d)| b == base && (d == disp + width || d + width == disp)) =>
            {
                return Some(j);
            }
            MInst::StoreImm { sz: sz2, mem, .. } if apart(mem, sz2.bytes().into()) => {}
            _ if is_pure_def(&mi) => {
                let mut redefines = false;
                mi.visit_operands(infos, &mut |r, k| {
                    redefines |= k != OperandKind::Use
                        && match base {
                            AMode::Base { base, .. } => *r == base,
                            AMode::Index { base, index, .. } => *r == base || *r == index,
                            _ => false,
                        };
                });
                if redefines {
                    return None;
                }
            }
            _ => return None,
        }
    }
    None
}

/// Coalesces adjacent little-endian immediate stores (`B+B -> W`, `W+W -> L`,
/// and sign-extended `L+L -> Q`) within each basic block (`wave5_store_merge_and_opts.lean` §1).
/// Runs right before [`merge_zero_stores`] so coalesced zero quadwords also fold into 16B `movups`.
fn merge_const_stores(lc: &mut LowerCtx, infos: &[CallInfo], dead: &mut [bool]) -> bool {
    const WINDOW: usize = 16;
    let mut any = false;
    for sz in [Sz::B, Sz::W, Sz::L] {
        let next_sz = match sz {
            Sz::B => Sz::W,
            Sz::W => Sz::L,
            Sz::L => Sz::Q,
            Sz::Q => unreachable!(),
        };
        for bi in 0..lc.mblocks.len() {
            let (start, end) = (lc.mblocks[bi].start as usize, lc.mblocks[bi].end as usize);
            for i in start..end {
                if dead[i] {
                    continue;
                }
                let MInst::StoreImm { sz: s, imm: imm_i, mem: mem_i } = lc.insts[i] else { continue };
                if s != sz {
                    continue;
                }
                let Some((base, disp_i)) = split_amode(mem_i) else { continue };
                let Some(j) = const_store_partner(&lc.insts, dead, infos, i + 1..end.min(i + 1 + WINDOW), sz, base, disp_i) else {
                    continue;
                };
                let MInst::StoreImm { imm: imm_j, mem: mem_j, .. } = lc.insts[j] else { unreachable!() };
                let Some((_, disp_j)) = split_amode(mem_j) else { continue };
                let (low_mem, lo, hi) = if disp_i < disp_j { (mem_i, imm_i, imm_j) } else { (mem_j, imm_j, imm_i) };
                let merged = match sz {
                    Sz::B => Some(((lo as u32 & 0xff) | ((hi as u32 & 0xff) << 8)) as i32),
                    Sz::W => Some(((lo as u32 & 0xffff) | ((hi as u32 & 0xffff) << 16)) as i32),
                    Sz::L => ((lo >= 0 && hi == 0) || (lo < 0 && hi == -1)).then_some(lo),
                    Sz::Q => unreachable!(),
                };
                if let Some(imm) = merged {
                    dead[i] = true;
                    lc.insts[j] = MInst::StoreImm { sz: next_sz, imm, mem: low_mem };
                    any = true;
                }
            }
        }
    }
    any
}

/// Two stores of eight zero bytes to adjacent addresses become one store
/// of a zeroed vector register (`mov qword [rsp + 32], 0` twice is 18
/// bytes; `xorps xmm0, xmm0; movups [rsp + 32], xmm0` is 8). The first
/// store moves down to the second (see [`zero_partner`] for what it may
/// pass). The register serves the following pairs of the block up to the
/// next call, and its low half the lone zero stores of four or eight bytes
/// (`movsd` / `movss`, two or three bytes shorter than the immediate).
fn merge_zero_stores(lc: &mut LowerCtx, infos: &[CallInfo], dead: &mut [bool]) -> bool {
    const WINDOW: usize = 16;
    let zeros = lc.vreg_class.len() as u32;
    let mut any = false;
    for bi in 0..lc.mblocks.len() {
        let (start, end) = (lc.mblocks[bi].start as usize, lc.mblocks[bi].end as usize);
        let mut zero: Option<Reg> = None;
        for i in start..end {
            if dead[i] {
                continue;
            }
            let mi = lc.insts[i];
            if mi.clobbers(infos).is_some() {
                zero = None;
                continue;
            }
            let MInst::StoreImm { sz, imm: 0, mem } = mi else { continue };
            let partner = (sz == Sz::Q)
                .then(|| split_amode(mem))
                .flatten()
                .and_then(|(base, disp)| Some((zero_partner(&lc.insts, dead, infos, zeros, i + 1..end.min(i + 1 + WINDOW), base, disp)?, disp)));
            if let Some((j, disp)) = partner {
                let MInst::StoreImm { mem: other, .. } = lc.insts[j] else { unreachable!() };
                let low = if split_amode(other).is_some_and(|(_, d)| d < disp) { other } else { mem };
                let rs = match zero {
                    Some(z) => {
                        dead[i] = true;
                        any = true;
                        z
                    }
                    None => {
                        let z = Reg::vreg(forge_codegen::VReg(lc.vreg_class.len() as u32));
                        lc.vreg_class.push(RegClass::Vector);
                        lc.insts[i] = MInst::VConst { rd: z, bits: [0, 0] };
                        zero = Some(z);
                        z
                    }
                };
                lc.insts[j] = MInst::Store { op: StoreOp::V128, rs, mem: low };
            } else if let Some(rs) = zero
                && matches!(sz, Sz::Q | Sz::L)
            {
                lc.insts[i] = MInst::Store { op: if sz == Sz::Q { StoreOp::F64 } else { StoreOp::F32 }, rs, mem };
            }
        }
    }
    any
}

/// Under AVX (`lc.avx && !lc.has_volatile`), merges two adjacent 16-byte stores
/// (`StoreOp::V128`) of block-local zero registers (defined by `VConst [0,0]` or
/// `VConst256 [0;4]` with no intervening call) into a single 32-byte `StoreOp::V256`
/// (`wave27_memory_avx_memops_and_copies.lean` §2 `T2_1_merge_zero_stores_v256_sound`,
/// `C2_1`, `C2_2`, `C2_3`). Under `-Oz` (`lc.min_size`), fires only if the function
/// already uses wide vectors (`lc.ymm || lc.zmm`) so it never introduces `vzeroupper`.
fn merge_zero_stores_v256(lc: &mut LowerCtx, infos: &[CallInfo], dead: &mut [bool]) -> bool {
    const WINDOW: usize = 16;
    if !lc.avx || lc.has_volatile || (lc.min_size && !lc.ymm && !lc.zmm) {
        return false;
    }
    let store_width = |op: StoreOp| -> Option<i64> {
        match op {
            StoreOp::V256 => Some(32),
            StoreOp::V128 => Some(16),
            StoreOp::F64 => Some(8),
            StoreOp::F32 => Some(4),
            _ => None,
        }
    };
    let update_zeros = |mi: &MInst, zeros: &mut smallvec::SmallVec<[u32; 4]>| {
        let mut copy = *mi;
        copy.visit_operands(infos, &mut |r, k| {
            if k != OperandKind::Use
                && let Some(v) = r.as_vreg()
            {
                zeros.retain(|z| *z != v.0);
            }
        });
        match *mi {
            MInst::VConst { rd, bits: [0, 0] } | MInst::VConst256 { rd, bits: [0, 0, 0, 0] } => {
                if let Some(v) = rd.as_vreg()
                    && !zeros.contains(&v.0)
                {
                    zeros.push(v.0);
                }
            }
            _ => {}
        }
    };
    let mut any = false;
    for bi in 0..lc.mblocks.len() {
        let (start, end) = (lc.mblocks[bi].start as usize, lc.mblocks[bi].end as usize);
        let mut local_zeros: smallvec::SmallVec<[u32; 4]> = smallvec::SmallVec::new();
        for i in start..end {
            if dead[i] {
                continue;
            }
            let mi = lc.insts[i];
            if mi.clobbers(infos).is_some() {
                local_zeros.clear();
                continue;
            }
            if let MInst::Store { op: StoreOp::V128, rs, mem } = mi
                && rs.as_vreg().is_some_and(|v| local_zeros.contains(&v.0))
                && let Some((base, disp)) = split_amode(mem)
            {
                let apart = |m: AMode, size: i64| {
                    split_amode(m).is_some_and(|(b, d)| b == base && (d + size <= disp || disp + 16 <= d))
                };
                let mut mid_zeros = local_zeros.clone();
                let mut found: Option<(usize, Reg, AMode)> = None;
                for j in (i + 1)..end.min(i + 1 + WINDOW) {
                    if dead[j] {
                        continue;
                    }
                    let mut mj = lc.insts[j];
                    if mj.clobbers(infos).is_some() {
                        break;
                    }
                    match mj {
                        // The partner must already be zero before the first store and
                        // still be zero here (T2_1 requires `z2` zero before store 1;
                        // review P3: a partner zeroed between the stores is refused).
                        MInst::Store { op: StoreOp::V128, rs: rs2, mem: mem2 }
                            if rs2.as_vreg().is_some_and(|v| local_zeros.contains(&v.0) && mid_zeros.contains(&v.0))
                                && split_amode(mem2).is_some_and(|(b, d)| b == base && (d == disp + 16 || d + 16 == disp)) =>
                        {
                            let low = if split_amode(mem2).is_some_and(|(_, d)| d < disp) { mem2 } else { mem };
                            found = Some((j, rs2, low));
                            break;
                        }
                        MInst::StoreImm { sz, mem: m2, .. } if apart(m2, sz.bytes().into()) => {}
                        MInst::Store { op: op2, rs: rs2, mem: m2 }
                            if rs2.as_vreg().is_some_and(|v| mid_zeros.contains(&v.0))
                                && store_width(op2).is_some_and(|w| apart(m2, w)) => {}
                        _ if is_pure_def(&mj) => {
                            let mut redefines = false;
                            mj.visit_operands(infos, &mut |r, k| {
                                redefines |= k != OperandKind::Use
                                    && match base {
                                        AMode::Base { base, .. } => *r == base,
                                        AMode::Index { base, index, .. } => *r == base || *r == index,
                                        _ => false,
                                    };
                            });
                            if redefines {
                                break;
                            }
                            update_zeros(&mj, &mut mid_zeros);
                        }
                        _ => break,
                    }
                }
                if let Some((j, rs2, low)) = found {
                    dead[i] = true;
                    lc.insts[j] = MInst::Store { op: StoreOp::V256, rs: rs2, mem: low };
                    any = true;
                    continue;
                }
            }
            update_zeros(&mi, &mut local_zeros);
        }
    }
    any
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

/// The allocator's view of the function. `upper`: vector values may take
/// `xmm16..xmm31` where every instruction that touches them can name one
/// ([`crate::upper::takes_upper`]), and take them first where none costs
/// more there ([`crate::upper::dearer_upper`]).
fn build_ra_func(lc: &mut LowerCtx, ec: &mut EmitCtx, upper: bool, fast: bool) -> R<()> {
    let ra = &mut ec.ra;
    ra.clear();
    ra.vreg_class.extend_from_slice(&lc.vreg_class);
    let nv = lc.vreg_class.len();
    if upper {
        ra.upper = crate::upper::regs();
        ra.upper_ok.extend(lc.vreg_class.iter().map(|&c| c == RegClass::Vector));
        ra.upper_first.extend_from_slice(&ra.upper_ok);
    }
    ra.remat.resize(nv, false);
    ra.cheap_remat = true;
    if !lc.remat_keep_across_call.is_empty() {
        ra.remat_keep_across_call.resize(nv, false);
        for &v in &lc.remat_keep_across_call {
            if (v as usize) < nv {
                ra.remat_keep_across_call[v as usize] = true;
            }
        }
    }
    ec.remat_def.clear();
    ec.remat_def.resize(nv, NONE);
    let ext_remat = !fast && forge_codegen::regalloc::ext_remat_enabled();
    for (i, mi) in lc.insts.iter().enumerate() {
        match *mi {
            MInst::MovImm { rd, .. }
            | MInst::FConst { rd, .. }
            | MInst::VConst { rd, .. }
            | MInst::VConst256 { rd, .. }
            | MInst::VConst512 { rd, .. }
            | MInst::StackAddr { rd, .. }
            | MInst::SymbolAddr { rd, got: false, .. } => {
                if let Some(v) = rd.as_vreg() {
                    ra.remat[v.index()] = true;
                    ec.remat_def[v.index()] = i as u32;
                }
            }
            MInst::Lea { sz: Sz::Q | Sz::L, rd, mem: AMode::Base { base, .. } } if ext_remat => {
                if let (Some(v), Some(base_v)) = (rd.as_vreg(), base.as_vreg())
                    && v != base_v
                {
                    if ra.remat_base.is_empty() {
                        ra.remat_base.resize(nv, forge_codegen::VReg(NONE));
                    }
                    ra.remat_base[v.index()] = base_v;
                    ec.remat_def[v.index()] = i as u32;
                }
            }
            MInst::AluImm { op: AluOp::Add, sz: Sz::Q | Sz::L, flags: false, rd, rn, .. } if ext_remat => {
                if let (Some(v), Some(base_v)) = (rd.as_vreg(), rn.as_vreg())
                    && v != base_v
                {
                    if ra.remat_base.is_empty() {
                        ra.remat_base.resize(nv, forge_codegen::VReg(NONE));
                    }
                    ra.remat_base[v.index()] = base_v;
                    ec.remat_def[v.index()] = i as u32;
                }
            }
            // `idx << 1..=3` (an index scaled for an address): recomputing it
            // from its base again with one `lea` beats a spill store and a reload.
            MInst::ShiftImm { op: ShOp::Shl, sz: Sz::Q | Sz::L, rd, rn, amt: 1..=3 } if ext_remat && shl_remat_enabled() => {
                if let (Some(v), Some(base_v)) = (rd.as_vreg(), rn.as_vreg())
                    && v != base_v
                {
                    if ra.remat_base.is_empty() {
                        ra.remat_base.resize(nv, forge_codegen::VReg(NONE));
                    }
                    ra.remat_base[v.index()] = base_v;
                    ec.remat_def[v.index()] = i as u32;
                }
            }
            MInst::AluImm { op: AluOp::Sub, sz: Sz::Q | Sz::L, flags: false, rd, rn, imm }
                if ext_remat && imm.checked_neg().is_some() =>
            {
                if let (Some(v), Some(base_v)) = (rd.as_vreg(), rn.as_vreg())
                    && v != base_v
                {
                    if ra.remat_base.is_empty() {
                        ra.remat_base.resize(nv, forge_codegen::VReg(NONE));
                    }
                    ra.remat_base[v.index()] = base_v;
                    ec.remat_def[v.index()] = i as u32;
                }
            }
            _ => {}
        }
    }
    ec.id_to_index.clear();
    ec.id_to_index.resize(lc.num_mblock_ids as usize, NONE);
    for (li, mb) in lc.mblocks.iter().enumerate() {
        ec.id_to_index[mb.id as usize] = li as u32;
    }
    let infos = std::mem::take(&mut lc.call_infos);
    let mut succs = smallvec::SmallVec::<[u32; 4]>::new();
    ra.block_cold.reserve(lc.mblocks.len());
    let has_pgo = !lc.pgo_block_counts.is_empty();
    if has_pgo {
        ra.block_pgo.reserve(lc.mblocks.len());
    }
    let mut last_main_pgo = 0u64;
    for mb in lc.mblocks.iter() {
        ra.begin_block();
        ra.block_cold.push(mb.cold);
        if has_pgo {
            let pgo = if mb.cold {
                0
            } else if mb.ir_block != NONE {
                let cnt = lc.pgo_block_counts.get(mb.ir_block as usize).copied().unwrap_or(0);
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
            let mi = &mut lc.insts[i as usize];
            let keeps_low = upper && !crate::upper::takes_upper(mi, &lc.features);
            let prefers_low = keeps_low || (upper && crate::upper::dearer_upper(mi));
            mi.visit_operands(&infos, &mut |r, k| {
                if prefers_low && let Some(v) = r.as_vreg() {
                    ra.upper_first[v.index()] = false;
                    ra.upper_ok[v.index()] &= !keeps_low;
                }
                ra.operands.push(Operand::new(*r, k))
            });
            let flags = if mi.is_move() {
                INST_IS_MOVE_FLAG
            } else if mi.wants_reuse_for(lc.avx) {
                if mi.reuse_commutes() { INST_REUSE_HINT_FLAG | INST_REUSE_COMMUTES_FLAG } else { INST_REUSE_HINT_FLAG }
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
            ra.add_arg(a);
        }
    }
    lc.call_infos = infos;
    Ok(())
}

/// The stack slot and static byte offset an instruction addresses, if any.
fn slot_access_of(mi: &MInst) -> Option<(u32, i32)> {
    match *mi {
        MInst::AluMem { mem, .. }
        | MInst::Crc32Mem { mem, .. }
        | MInst::TestMemImm { mem, .. }
        | MInst::CmpMemImm { mem, .. }
        | MInst::CmpMem { mem, .. }
        | MInst::CmpMemRev { mem, .. }
        | MInst::TestMem { mem, .. }
        | MInst::FCmpMem { mem, .. }
        | MInst::ImulMemImm { mem, .. }
        | MInst::Lea { mem, .. }
        | MInst::Load { mem, .. }
        | MInst::Store { mem, .. }
        | MInst::StoreImm { mem, .. }
        | MInst::CallIndMem { mem, .. }
        | MInst::TailCallIndMem { mem, .. }
        | MInst::Prefetch { mem, .. }
        | MInst::VAluMem { mem, .. }
        | MInst::VConcatMem { mem, .. }
        | MInst::VHalfHiStore { mem, .. }
        | MInst::VexAluMem256 { mem, .. }
        | MInst::VexUnMem256 { mem, .. }
        | MInst::VUnMem { mem, .. }
        | MInst::VexBroadcastMem { mem, .. }
        | MInst::VexMaskLoad { mem, .. }
        | MInst::VexMaskStore { mem, .. }
        | MInst::EvexBinMem { mem, .. }
        | MInst::EvexTernMem { mem, .. }
        | MInst::EvexMem { mem, .. }
        | MInst::VpermbZeroConst { source: PermuteSrc::Mem(mem), .. }
        | MInst::EvexUnMem { mem, .. }
        | MInst::EvexMaskLoad { mem, .. }
        | MInst::EvexMaskStore { mem, .. }
        | MInst::LockCmpxchg { mem, .. }
        | MInst::AluMemImm { mem, .. }
        | MInst::BitMemImm { mem, .. }
        | MInst::AluMemReg { mem, .. }
        | MInst::LockXadd { mem, .. }
        | MInst::Xchg { mem, .. }
        | MInst::AtomicRmwLoop { mem, .. } => match mem {
            AMode::Slot { slot, off } | AMode::SlotIndex { slot, off, .. } => Some((slot, off)),
            _ => None,
        },
        MInst::StackAddr { slot, off, .. } => Some((slot, off)),
        _ => None,
    }
}

/// Calls `f(slot, off)` for every stack-slot access performed by `mi`
/// (up to two for `MInst::MemCopy256`).
fn for_each_slot_access(mi: &MInst, mut f: impl FnMut(u32, i32)) {
    match *mi {
        MInst::MemCopy256 { dst, src } => {
            for mem in [dst, src] {
                if let AMode::Slot { slot, off } | AMode::SlotIndex { slot, off, .. } = mem {
                    f(slot, off);
                }
            }
        }
        _ => {
            if let Some((slot, off)) = slot_access_of(mi) {
                f(slot, off);
            }
        }
    }
}

/// The stack slot an instruction addresses, if any.
pub(crate) fn slot_of(mi: &MInst) -> Option<u32> {
    let mut first = None;
    for_each_slot_access(mi, |slot, _| {
        if first.is_none() {
            first = Some(slot);
        }
    });
    first
}

/// Frame layout, from the final rsp up: outgoing arguments, the spill
/// units and the stack slots, the callee-saved registers. An access is a
/// 4-byte `[rbp + disp8]` within 128 bytes below rbp, a 5-byte
/// `[rsp + disp8]` within 128 bytes above rsp, and 7 or 8 bytes elsewhere:
/// the spill groups and slots accessed most go into those two windows (the
/// one below rbp first), the others between them in their order. A frame
/// without a record (see [`Frame::fp`]) is addressed from rsp alone: its
/// only short window is the one above rsp.
fn layout_frame(lc: &LowerCtx, ec: &mut EmitCtx, env: &RegEnv, f: &Function, decls: &forge_ir::ModuleDecls, darwin: bool) -> R<Frame> {
    let fast = lc.fast;
    let win64 = crate::abi::uses_win64(&f.sig, lc.win64);
    // A SysV call may overwrite registers that a Win64 caller expects back,
    // even when this function allocated no value to them.
    let calls_sysv = win64 && lc.call_infos.iter().any(|call| call.clobbers.contains(xmm(15)));
    let used = if win64 && calls_sysv { ec.ra_out.used.union(call_clobbers(false)) } else { ec.ra_out.used };
    let used = used.union(lc.asm_regs);
    // XMM5 is an incoming/outgoing SysV argument and may also be an inline-asm
    // operand on Win64. XMM15 is reserved in both register environments and
    // saved when the Windows ABI requires it.
    let xscratch = if win64 && !calls_sysv && !lc.asm_regs.contains(xmm(5)) { 5 } else { 15 };
    let used = if win64 && xscratch == 15 { used.with(xmm(15)) } else { used };
    let mut saved: Vec<PReg> = saved_gprs(win64).iter().copied().filter(|&p| used.contains(p)).collect();
    let rbp_allocated = lc.allow_rbp && used.contains(crate::regs::RBP);
    if rbp_allocated {
        saved.push(crate::regs::RBP);
    }
    let mut outgoing = align_up(lc.outgoing_size, 16);
    let mut saved_xmm = Vec::new();
    if win64 {
        for r in 6..16 {
            if used.contains(xmm(r)) {
                saved_xmm.push((r, outgoing));
                outgoing += 16;
            }
        }
    }
    let nunits = ec.ra_out.num_spill_slots as usize;
    // Spill units: accesses, and whether unit s+k+1 goes with unit s+k
    // (contiguous 16-byte or 32-byte vector spill slot).
    let mut ucount = vec![0u32; nunits];
    let mut tied = vec![false; nunits];
    let vec_units = env.vector_units as usize;
    for e in &ec.ra_out.edits {
        for l in [e.from, e.to] {
            if let Loc::Stack(s) = l {
                let s = s as usize;
                if s < nunits {
                    ucount[s] += 1;
                    if e.class == RegClass::Vector {
                        for k in 0..vec_units.saturating_sub(1) {
                            if s + k + 1 < nunits {
                                tied[s + k] = true;
                            }
                        }
                    }
                }
            }
        }
    }
    // A funclet's IR slots are the parent's: none of them is in its frame.
    let funclet = matches!(ec.eh, Some(EhFrame::Funclet { .. }));
    let mut slots: Vec<(u32, u32)> = f
        .slots
        .iter()
        .map(|s| if funclet { (0, 1) } else { (s.size, s.align) })
        .chain(lc.extra_slots.iter().copied())
        .collect();
    if lc.win64 {
        for (size, align) in &mut slots {
            if *align > 16 {
                *size = size.checked_add(*align - 16).ok_or_else(|| CodegenError::Abi("stack slot too large".into()))?;
                *align = 16;
            }
        }
    }
    let mut scount = vec![0u32; slots.len()];
    if !fast {
        for mi in &lc.insts {
            for_each_slot_access(mi, |sl, _| {
                if let Some(c) = scount.get_mut(sl as usize) {
                    *c += 1;
                }
            });
        }
    }
    // Items: (accesses, size, align, spill group start or slot / slot group).
    enum It {
        Spill(usize, usize),
        SlotGroup(usize),
        Slot(usize),
    }
    let mut items: Vec<(u32, u32, u32, It)> = Vec::new();
    let mut u = 0;
    while u < nunits {
        let start = u;
        let mut c = ucount[u];
        while tied[u] && u + 1 < nunits {
            u += 1;
            c += ucount[u];
        }
        u += 1;
        // Vector spill slots (16B, 32B or 64B) sit on 16-byte stack alignment
        // (never >16B so Win64 frames are never realigned; spills use unaligned vmovups).
        // A 64-byte slot also starts at a multiple of 64 from rsp: its
        // `EVEX` displacement then fits one byte (`disp8*64`) up to 8 KiB.
        // That is an offset, not an alignment of rsp, which stays 16 bytes.
        let align = if lc.zmm && u - start >= 8 { 64 } else if u - start >= 2 { 16 } else { 8 };
        items.push((c, 8 * (u - start) as u32, align, It::Spill(start, u)));
    }
    // The stack-protector canary is placed above everything else (below).
    let canary = lc.canary_slot.map(|c| c as usize);
    let nir = f.slots.len();
    let ir_size: Vec<u32> = slots[..nir].iter().map(|s| s.0).collect();
    let ir_align: Vec<u32> = slots[..nir].iter().map(|s| s.1.max(1)).collect();
    // For functions with MSVC funclets, the parent uses the coloring computed
    // on the pre-outlining IR (covering parent and all cleanup/catch pads),
    // with any post-outlining slots (demoted values, catch/selector slots,
    // i128 helpers, canary) kept in their own groups.
    let coloring = match &ec.eh {
        Some(EhFrame::Parent { slot_coloring }) => {
            let mut coloring = slot_coloring.clone();
            debug_assert!(coloring.group_of.len() <= nir);
            for i in coloring.group_of.len()..nir {
                coloring.group_of.push(coloring.groups.len() as u32);
                coloring.groups.push((ir_size[i], ir_align[i]));
            }
            coloring
        }
        Some(EhFrame::Funclet { .. }) => forge_codegen::stack_slots::SlotColoring::identity(&ir_size, &ir_align),
        None => {
            // Skip CFG stack-slot lifetime coloring at -O0 when all local slots fit
            // comfortably in 4 KiB; keep coloring for larger frames (and for MSVC EH
            // funclets above) to avoid blowing stack limits.
            const FAST_SLOT_COLOR_BYTES: u64 = 4096;
            let total_slot_bytes: u64 = if fast { ir_size.iter().map(|&s| u64::from(s)).sum() } else { u64::MAX };
            if fast && total_slot_bytes <= FAST_SLOT_COLOR_BYTES {
                forge_codegen::stack_slots::SlotColoring::identity(&ir_size, &ir_align)
            } else {
                forge_codegen::stack_slots::color_stack_slots(f, decls, lc.canary_slot, &ir_size, &ir_align)
            }
        }
    };
    let canary_group = canary.filter(|&c| c < nir).map(|c| coloring.group_of[c] as usize);
    let mut gcount = vec![0u32; coloring.groups.len()];
    for i in 0..nir {
        if Some(i) != canary {
            gcount[coloring.group_of[i] as usize] = gcount[coloring.group_of[i] as usize].saturating_add(scount[i]);
        }
    }
    for (g, &(size, align)) in coloring.groups.iter().enumerate() {
        if Some(g) != canary_group {
            items.push((gcount[g], size, align.max(1), It::SlotGroup(g)));
        }
    }
    for (i, &(size, align)) in slots.iter().enumerate().skip(nir) {
        if Some(i) != canary {
            items.push((scount[i], size, align.max(1), It::Slot(i)));
        }
    }
    let canary_bytes = if canary.is_some() { 8 } else { 0 };
    let max_align = slots.iter().map(|s| s.1.max(1)).fold(lc.outgoing_align, u32::max);
    let realign = if max_align > 16 { max_align } else { 0 };
    // A function the frame-pointer policy lets go without its frame record
    // (a leaf by default, any function under rustc's `may-omit`) needs none
    // on ELF, where the CFI describes rsp-based frames: it pushes what it
    // saves and addresses its slots from rsp, like LLVM's functions without
    // a frame pointer. The rsp of its body is the one of every call it
    // makes, which the CFI also describes for unwinding through them.
    // Mach-O keeps the record (compact unwind, Apple's frame pointer
    // convention), Win64 its SEH frames; over-aligned slots, the stack
    // protector and inline asm that uses the stack keep theirs too, and so
    // does a frame of a page or more (see `fp` below) or one whose slots
    // are reached in fewer bytes from rbp (see `rsp_only`).
    if lc.allow_rbp {
        debug_assert!(realign == 0 && !lc.asm_stack && lc.canary_slot.is_none() && ec.eh.is_none());
    }
    let leaf = rbp_allocated
        || (lc.frame_pointers.may_omit(lc.has_calls)
            && !(lc.asm_stack
                || win64
                || lc.win64
                || darwin
                || funclet
                || realign > 0
                || lc.canary_slot.is_some()
                || ec.eh.is_some()));
    // The frame size from which a leaf keeps its record: the prologue
    // probes it page by page.
    let leaf_max = u64::from(STACK_PROBE_PAGE) - 8;
    let frame_max = if lc.win64 || funclet { X86_FRAME_MAX } else { X86_HUGE_FRAME_MAX };
    let too_big = || CodegenError::Abi(format!("stack frame of `{}` exceeds 2 GiB", f.name));
    let raw_sum = items.iter().try_fold(outgoing as u64, |o, &(_, size, align, _)| {
        if u64::from(align) > X86_FRAME_MAX {
            return None;
        }
        let next = o.checked_add(u64::from(size))?;
        (next <= frame_max).then_some(next)
    });
    if raw_sum.is_none_or(|t| t + canary_bytes as u64 + 8 * saved.len() as u64 + u64::from(realign) > frame_max) {
        return Err(too_big());
    }
    // 0: bottom window, 1: middle, 2: top window.
    let align_up_u64 = |v: u64, a: u64| v.div_ceil(a) * a;
    // A pushed word can supply half of the final 16-byte alignment.
    // Account for it before rounding so the frame stays tight for all frames.
    let aligned_locals = |size: u64, skew: u64| align_up_u64(size + skew, 16) - skew;
    let mut place = vec![1u8; items.len()];
    // The frame size as estimated from the sizes (alignment gaps may make
    // it larger).
    let est = align_up_u64(items.iter().fold(outgoing as u64, |o, it| align_up_u64(o, it.2 as u64) + it.1 as u64), 8) + canary_bytes as u64;
    // Whether a leaf goes without its record (see `fp` below).
    let mut rsp_only = rbp_allocated || (leaf && align_up_u64(est, 16) < leaf_max);
    let mut fp_bias = 0;
    let mut bias_candidate = (0, 0);
    if !fast && !env_flag_frame_order() {
        let mut order: Vec<usize> = (0..items.len()).filter(|&i| items[i].0 > 0).collect();
        // Accesses per byte of window taken (8-byte units).
        order.sort_by_key(|&i| std::cmp::Reverse((items[i].0 as u64 * 64 / align_up_u64(u64::from(items[i].1).max(8), 8), items[i].0)));
        // The top window loses the callee-saved pushes and the padding
        // that aligns the frame (alignment gaps may push the last items
        // out).
        let pad = aligned_locals(est, 8 * (saved.len() as u64 % 2)) - est;
        let fill = |mut top_cap: i64, place: &mut [u8]| {
            let mut bot_cap: i64 = 128 - outgoing as i64;
            for &i in &order {
                let sz = align_up_u64(items[i].1 as u64, items[i].2 as u64) as i64;
                if sz <= top_cap {
                    top_cap -= sz;
                    place[i] = 2;
                } else if sz <= bot_cap {
                    bot_cap -= sz;
                    place[i] = 0;
                }
            }
        };
        let top = if realign == 0 { 128 - 8 * saved.len() as i64 - pad as i64 - canary_bytes as i64 } else { 0 };
        fill(top, &mut place);
        // Bytes beyond [rbp + disp8]: one for an rsp SIB, three for
        // disp32 from rbp, four for disp32 from rsp.
        let cost = |place: &[u8], far: u64| -> u64 {
            order.iter().map(|&i| u64::from(items[i].0) * match place[i] { 2 => 0, 0 => 1, _ => far }).sum()
        };
        if rsp_only {
            // Without a frame record there is no window below rbp: what it
            // holds takes a 4-byte displacement from rsp. The leaf keeps
            // its record when that costs more bytes than the record itself
            // (`push rbp; mov rbp, rsp`, and a `pop rbp` in each epilogue).
            let mut leaf_place = vec![1u8; items.len()];
            fill(0, &mut leaf_place);
            let exits = lc.insts.iter().filter(|mi| matches!(mi, MInst::Ret { .. } | MInst::TailCall { .. } | MInst::TailCallInd { .. } | MInst::TailCallIndMem { .. })).count();
            rsp_only = rbp_allocated || cost(&leaf_place, 4) <= cost(&place, 3) + 4 + exits.max(1) as u64;
            if rsp_only {
                place = leaf_place;
            }
        }
        // Only frames already using rbp in size-optimized builds. EVEX
        // compressed displacements have a different cost model and benefit
        // from aligned offsets.
        if lc.opt_size && leaf && !rsp_only && est > top as u64 && est < X86_FRAME_MAX && !lc.zmm {
            let (bias, overhead) = frame_bias(&lc.insts, saved.is_empty());
            if bias > 0 {
                let mut wider = vec![1u8; items.len()];
                fill(top + i64::from(bias), &mut wider);
                if cost(&wider, 3) + overhead < cost(&place, 3) {
                    place = wider;
                    fp_bias = bias;
                } else {
                    bias_candidate = (bias, overhead);
                }
            }
        }
    }
    let mut seq: Vec<usize> = Vec::with_capacity(items.len());
    let mut bottom: Vec<usize> = (0..items.len()).filter(|&i| place[i] == 0).collect();
    bottom.sort_by_key(|&i| (std::cmp::Reverse(items[i].2), std::cmp::Reverse(items[i].0)));
    seq.extend(bottom);
    let mut middle: Vec<usize> = (0..items.len()).filter(|&i| place[i] == 1).collect();
    if raw_sum.is_some_and(|t| t > X86_FRAME_MAX) {
        // Place small slots and spills before multi-gigabyte slots so every
        // slot's base offset stays within the 2 GiB rsp-relative window.
        middle.sort_by_key(|&i| items[i].1);
    } else {
        middle.sort_by_key(|&i| items[i].2);
    }
    seq.extend(middle);
    let mut top: Vec<usize> = (0..items.len()).filter(|&i| place[i] == 2).collect();
    top.sort_by_key(|&i| (std::cmp::Reverse(items[i].2), items[i].0));
    seq.extend(top);
    let mut spill_off = vec![0u64; nunits];
    ec.slot_off.clear();
    ec.slot_off.resize(slots.len(), 0);
    // Every rsp/rbp-relative access takes an i32 displacement: reject frames
    // past `frame_max` and (for multi-gigabyte non-Win64 frames) verify every
    // accessed offset stays within an i32 displacement from rsp or rbp.
    let total = seq.iter().try_fold(outgoing as u64, |o, &i| {
        let (_, size, align, _) = items[i];
        let end = align_up_u64(o, align as u64) + size as u64;
        (end <= frame_max).then_some(end)
    });
    if total.is_none_or(|t| t + 8 + 16 + 8 * saved.len() as u64 + u64::from(realign) > frame_max) {
        return Err(too_big());
    }
    let mut off = outgoing as u64;
    let mut group_off = vec![0u64; coloring.groups.len()];
    for i in seq {
        let (_, size, align, ref it) = items[i];
        off = align_up_u64(off, align as u64);
        match *it {
            It::Spill(a, b) => {
                for (k, s) in (a..b).enumerate() {
                    spill_off[s] = off + 8 * k as u64;
                }
            }
            It::SlotGroup(g) => group_off[g] = off,
            It::Slot(sl) => ec.slot_off[sl] = off,
        }
        off += size as u64;
    }
    for i in 0..nir {
        if Some(i) != canary {
            ec.slot_off[i] = group_off[coloring.group_of[i] as usize];
        }
    }
    if let Some(c) = canary {
        // Highest slot, right below the callee-saved pushes, the saved rbp
        // and the return address: a buffer overflowing upward reaches it
        // first.
        off = align_up_u64(off, 8);
        ec.slot_off[c] = off;
        off = off.checked_add(8).ok_or_else(|| CodegenError::Abi("stack frame too large".into()))?;
    }
    // An over-aligned slot realigns rsp: that prologue is needed even when
    // nothing else is kept on the stack (a zero-sized slot alone).
    let needs_frame = lc.has_calls || off > 0 || !saved.is_empty() || funclet || realign > 0;
    // Only force a frameless prologue past `leaf_max` when regalloc actually
    // allocated `rbp`; large frames that never used `rbp` keep the normal
    // framed prologue.
    let fp = needs_frame && !rbp_allocated && (!rsp_only || align_up_u64(off, 16) >= leaf_max);
    // After `push rbp` the stack is 16-byte aligned; keep it so below the
    // callee-saved pushes. Without the record, the return address and the
    // pushes take `8 + 8 * saved` bytes: stack slots and calls still get a
    // 16-byte aligned rsp, a leaf without slots moves no rsp at all.
    let odd = if fp { saved.len() % 2 == 1 } else { (off > 0 || lc.has_calls) && saved.len() % 2 == 0 };
    let locals = aligned_locals(off, if needs_frame && odd { 8 } else { 0 });
    if rbp_allocated {
        debug_assert!(locals <= FRAMELESS_RBP_STACK_MAX);
    }
    if locals > X86_FRAME_MAX {
        let can_address = |o: i64| -> bool {
            let from_rsp = o >= 0 && o <= X86_FRAME_MAX as i64;
            let from_rbp = fp && realign == 0 && !funclet && {
                let d = o - (locals as i64 + 8 * saved.len() as i64);
                (-(X86_FRAME_MAX as i64)..=0).contains(&d)
            };
            from_rsp || from_rbp
        };
        let unit_bytes = 8 * vec_units as i64;
        for &o in &spill_off {
            if !can_address(o as i64) || !can_address(o as i64 + unit_bytes) {
                return Err(too_big());
            }
        }
        for &(_, o) in &saved_xmm {
            if !can_address(i64::from(o)) {
                return Err(too_big());
            }
        }
        for &o in &ec.slot_off {
            if !can_address(o as i64) {
                return Err(too_big());
            }
        }
        for mi in &lc.insts {
            let mut oob = false;
            for_each_slot_access(mi, |slot, disp| {
                let target = ec.slot_off[slot as usize] as i64 + i64::from(disp);
                if !can_address(target) {
                    oob = true;
                }
            });
            if oob {
                return Err(too_big());
            }
        }
    }
    let (funclet, parent_slots) = match &ec.eh {
        Some(EhFrame::Funclet { parent_slot_off }) => (true, parent_slot_off.clone()),
        _ => (false, Vec::new()),
    };
    let unwind_help = ec.eh_out.unwind_help_slot.map(|k| ec.slot_off[k as usize] as u32);
    let (ymm, zmm) = (lc.ymm, lc.zmm);
    let sysv_wide_param = !win64 && f.sig.params.iter().any(|p| matches!(p.ty, forge_ir::Type::V256 | forge_ir::Type::V512));
    let edit_uses_ymm_any = ec.ra_out.edits.iter().any(|e| edit_uses_ymm(e, lc, &ec.remat_def, ymm || zmm));
    let needs_vzeroupper = lc.avx
        && (sysv_wide_param
            || lc.has_v256_call_ret
            || lc.has_v512_call_ret
            || edit_uses_ymm_any
            || lc.insts.iter().any(|mi| inst_uses_ymm(mi, ymm || zmm, lc.avx, lc.avx2, lc.min_size)));
    let depth = locals + 8 * saved.len() as u64;
    if depth > X86_FRAME_MAX {
        fp_bias = 0;
    } else if bias_candidate.0 != 0 && depth > 128 {
        // A large slot may fit in neither window as a whole, but many
        // of its individual fields can still use short displacements.
        let (bias, overhead) = bias_candidate;
        let saving = |off: i64| {
            if off <= 0 || !(129..=128 + i64::from(bias)).contains(&(depth as i64 - off)) {
                0
            } else if off < 128 {
                1
            } else {
                3
            }
        };
        let mut gain: u64 = spill_off.iter().zip(&ucount).map(|(&off, &n)| saving(off as i64) * u64::from(n)).sum();
        for mi in &lc.insts {
            for_each_slot_access(mi, |slot, off| {
                gain += saving(ec.slot_off[slot as usize] as i64 + i64::from(off));
            });
        }
        if gain > overhead {
            fp_bias = bias;
        }
    }
    // System V x86-64 128-byte red-zone for pure leaf functions (`agent_03_x86_frames.lean` §1):
    // locals sit at `[rsp - locals .. rsp)` without `sub rsp` / `add rsp`.
    let has_tail_calls = lc.insts.iter().any(|mi| {
        matches!(mi, MInst::TailCall { .. } | MInst::TailCallInd { .. } | MInst::TailCallIndMem { .. })
    });
    let has_remat_push = ec.ra_out.edits.iter().any(|e| {
        matches!(e.to, Loc::Stack(_))
            && match e.from {
                Loc::RematBase(_, _) => true,
                Loc::Remat(v) => matches!(
                    ec.remat_def.get(v as usize).and_then(|&di| lc.insts.get(di as usize)),
                    Some(MInst::StackAddr { .. } | MInst::SymbolAddr { .. })
                ),
                _ => false,
            }
    });
    let red_zone = !lc.disable_redzone
        && !win64
        && !lc.win64
        && !funclet
        && ec.eh.is_none()
        && !lc.has_calls
        && !has_tail_calls
        && lc.asm.is_empty()
        && lc.canary_slot.is_none()
        && realign == 0
        && outgoing == 0
        && fp_bias == 0
        && locals > 0
        && locals <= 128
        && !has_remat_push;
    let needs_frame = if red_zone && !fp && saved.is_empty() { false } else { needs_frame };
    Ok(Frame {
        win64: lc.win64,
        win64_abi: win64,
        msvc: lc.msvc,
        avx: lc.avx,
        avx2: lc.avx2,
        ymm,
        zmm,
        features: lc.features,
        needs_vzeroupper,
        sysv_wide_param,
        xscratch,
        needs_frame,
        red_zone,
        fp,
        fp_bias,
        saved,
        saved_xmm,
        locals,
        realign,
        spill_off,
        funclet,
        parent_slots,
        unwind_help,
    })
}

/// When ELF permits omitting the frame record in size-optimized builds,
/// point rbp into the locals so both signs of disp8 reach slots. Keep the
/// setup/teardown LEAs and incoming stack arguments within disp8 too.
fn frame_bias(insts: &[MInst], no_saves: bool) -> (i32, u64) {
    // The prologue can encode -128; for the epilogue to encode the
    // reverse displacement there must be at least one saved GPR.
    let mut bias = if no_saves { 120 } else { 128 };
    // Two more bytes for LEA instead of MOV, up to two for the CFA offset.
    let mut cost = 4;
    for mi in insts {
        match mi {
            MInst::Load { mem: AMode::InArg { off }, .. } | MInst::Lea { mem: AMode::InArg { off }, .. } => {
                if !(0..=104).contains(off) {
                    return (0, 0);
                }
                bias = bias.min(104 - off);
            }
            MInst::Ret { .. } | MInst::TailCall { .. } | MInst::TailCallInd { .. } | MInst::TailCallIndMem { .. }
                if no_saves => cost += 1,
            _ => {}
        }
    }
    (bias, cost)
}

/// True when a non-COFF frame cannot be encoded in Apple's x86-64 RBP compact
/// unwind format (which only supports up to 5 GPRs from `{rbx, r12..r15}` and
/// no XMM saves).
fn needs_dwarf_cfi(fr: &Frame) -> bool {
    fr.needs_frame
        && (!fr.fp
            || !fr.saved_xmm.is_empty()
            || fr.saved.len() > 5
            || fr.saved.iter().any(|&p| !matches!(p.0, 3 | 12 | 13 | 14 | 15)))
}

fn cfi_uleb(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let mut b = (v & 0x7f) as u8;
        v >>= 7;
        if v != 0 {
            b |= 0x80;
        }
        out.push(b);
        if v == 0 {
            break;
        }
    }
}

fn cfi_sleb(out: &mut Vec<u8>, mut v: i64) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        let done = (v == 0 && b & 0x40 == 0) || (v == -1 && b & 0x40 != 0);
        out.push(if done { b } else { b | 0x80 });
        if done {
            break;
        }
    }
}

fn cfi_advance(out: &mut Vec<u8>, last_pc: &mut u32, cur_pc: u32) {
    let delta = cur_pc - *last_pc;
    if delta == 0 {
        return;
    }
    if delta < 64 {
        out.push(0x40 | delta as u8); // DW_CFA_advance_loc
    } else if delta <= u8::MAX as u32 {
        out.push(0x02); // DW_CFA_advance_loc1
        out.push(delta as u8);
    } else if delta <= u16::MAX as u32 {
        out.push(0x03); // DW_CFA_advance_loc2
        out.extend_from_slice(&(delta as u16).to_le_bytes());
    } else {
        out.push(0x04); // DW_CFA_advance_loc4
        out.extend_from_slice(&delta.to_le_bytes());
    }
    *last_pc = cur_pc;
}

/// The DWARF CFA instructions of `rows` (see [`EmitCtx::cfi_rows`]) from
/// the function's start. An epilogue that ends the code needs neither its
/// [`CfiRow::RestoreState`] nor its [`CfiRow::Remember`]: both are left
/// out, and every `remember_state` has its `restore_state`.
fn encode_cfi_rows(rows: &[(u32, CfiRow)], code_len: u32) -> Vec<u8> {
    let last_remember = match rows.last() {
        Some(&(at, CfiRow::RestoreState)) if at >= code_len => rows.iter().rposition(|r| r.1 == CfiRow::Remember),
        _ => None,
    };
    let mut out = Vec::with_capacity(4 * rows.len());
    let mut last_pc = 0;
    for (k, &(at, row)) in rows.iter().enumerate() {
        match row {
            CfiRow::CfaOffset(n) => {
                cfi_advance(&mut out, &mut last_pc, at);
                out.push(0x0e); // DW_CFA_def_cfa_offset
                cfi_uleb(&mut out, u64::from(n));
            }
            CfiRow::CfaRbp(n) => {
                cfi_advance(&mut out, &mut last_pc, at);
                out.push(if n == 16 { 0x0d } else { 0x0c }); // def_cfa_register or def_cfa
                cfi_uleb(&mut out, 6); // rbp
                if n != 16 {
                    cfi_uleb(&mut out, u64::from(n));
                }
            }
            CfiRow::CfaRsp(n) => {
                cfi_advance(&mut out, &mut last_pc, at);
                out.push(0x0c); // DW_CFA_def_cfa
                cfi_uleb(&mut out, 7); // rsp
                cfi_uleb(&mut out, u64::from(n));
            }
            CfiRow::Saved(reg, off) => {
                cfi_advance(&mut out, &mut last_pc, at);
                cfi_offset(&mut out, reg, off);
            }
            CfiRow::SavedAboveRsp(reg, off) => {
                cfi_advance(&mut out, &mut last_pc, at);
                let mut expr = Vec::with_capacity(8);
                expr.push(0x77); // DW_OP_breg7 (rsp)
                cfi_sleb(&mut expr, i64::from(off));
                out.push(0x10); // DW_CFA_expression
                cfi_uleb(&mut out, u64::from(reg));
                cfi_uleb(&mut out, expr.len() as u64);
                out.extend_from_slice(&expr);
            }
            CfiRow::Restored(reg) => {
                cfi_advance(&mut out, &mut last_pc, at);
                debug_assert!(reg < 64);
                out.push(0xc0 | reg); // DW_CFA_restore
            }
            CfiRow::Remember if Some(k) == last_remember => {}
            // The rules of the row before: no new row is needed.
            CfiRow::Remember => out.push(0x0a), // DW_CFA_remember_state
            CfiRow::RestoreState if at < code_len => {
                cfi_advance(&mut out, &mut last_pc, at);
                out.push(0x0b); // DW_CFA_restore_state
            }
            CfiRow::RestoreState => {}
        }
    }
    out
}

/// DWARF register number of a callee-saved GPR.
fn dwarf_gpr(p: PReg) -> u8 {
    match p.0 {
        3 => 3,   // rbx
        5 => 6,   // rbp (saved as a GPR in frameless functions)
        6 => 4,   // rsi
        7 => 5,   // rdi
        12 => 12, // r12
        13 => 13, // r13
        14 => 14, // r14
        15 => 15, // r15
        _ => unreachable!("unexpected saved GPR {p:?}"),
    }
}

fn cfi_offset(out: &mut Vec<u8>, dwarf_reg: u8, cfa_off: u64) {
    debug_assert!(dwarf_reg < 64 && cfa_off % 8 == 0);
    out.push(0x80 | dwarf_reg); // DW_CFA_offset
    cfi_uleb(out, cfa_off / 8);
}

/// `FORGE_X86_FRAME_ORDER=1` keeps spill units and slots in their order (for A/B checks).
fn env_flag_frame_order() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FORGE_X86_FRAME_ORDER").is_some_and(|v| v == "1"))
}

/// Mach-O compact unwind encoding (x86-64).
fn compact_unwind(fr: &Frame, prologue_offset: u32) -> UnwindInfo {
    if !fr.needs_frame {
        // UNWIND_X86_64_MODE_STACK_IMMD, stack size 8 (the return address).
        return UnwindInfo::CompactUnwind(0x0201_0000);
    }
    // UNWIND_X86_64_MODE_RBP_FRAME: up to 5 saved registers from {rbx, r12..r15},
    // starting at rbp - 8 * offset, lowest address (last pushed) first.
    debug_assert!(fr.saved.len() <= 5 && fr.saved_xmm.is_empty());
    let n = fr.saved.len() as u32;
    let mut enc = 0x0100_0000 | n << 16;
    for (k, p) in fr.saved.iter().rev().enumerate() {
        let code = match p.0 {
            3 => 1,
            12 => 2,
            13 => 3,
            14 => 4,
            15 => 5,
            _ => unreachable!("non-compact-unwind register {p:?} must use DwarfCfi"),
        };
        enc |= code << (3 * k as u32);
    }
    if prologue_offset > 0 {
        UnwindInfo::CompactUnwindAt { encoding: enc, prologue_offset }
    } else {
        UnwindInfo::CompactUnwind(enc)
    }
}

/// Resolve jump chains in linear time. For a cycle, keep one block whose
/// unconditional jump will target itself. The entry is always an anchor.
fn resolve_jump_chains(direct: &[u32], forward: &mut [u32]) {
    const VISITING: u32 = NONE - 1;
    forward.fill(NONE);
    for id in 0..direct.len() {
        if forward[id] != NONE { continue; }
        let mut t = id;
        while forward[t] == NONE && direct[t] != NONE {
            forward[t] = VISITING;
            t = direct[t] as usize;
        }
        let target = match forward[t] {
            NONE => { forward[t] = t as u32; t as u32 }
            VISITING => t as u32,
            known => known,
        };
        let mut t = id;
        while forward[t] == VISITING {
            forward[t] = target;
            t = direct[t] as usize;
        }
    }
}

/// These instructions emit zero bytes after allocation.
fn elided_copy(mi: &MInst) -> bool {
    mi.copy_regs().is_some_and(|(d, s)| d == s)
        || matches!(mi, MInst::Cmov { rd, rn, rm, .. } | MInst::FCmov { rd, rn, rm, .. } if rd == rn && rd == rm)
}

/// Blocks consisting of a lone jump with no allocator moves are skipped;
/// branches to them go straight to their final target.
fn compute_forwarding(lc: &LowerCtx, ec: &mut EmitCtx) {
    let n = lc.num_mblock_ids as usize;
    ec.forward.resize(n, NONE);
    let edits = &ec.ra_out.edits;
    let tails_from = ec.tails_from;
    let direct = &mut ec.scratch_u32;
    direct.clear();
    direct.resize(n, NONE);
    // Blocks with edge moves are candidates for merging after jump threading.
    // (target, first edit, number of edits, id).
    let mut cands: smallvec::SmallVec<[(u32, u32, u32, u32); 16]> = smallvec::SmallVec::new();
    for mb in lc.mblocks.iter().skip(1) {
        let Some((last, body)) = lc.insts[mb.start as usize..mb.end as usize].split_last() else { continue };
        let target = match *last {
            MInst::Jump { target } => target,
            MInst::CondBr { taken, not_taken, .. } if taken == not_taken => taken,
            MInst::CmpBr3 { eq, lt, gt } if eq == lt && lt == gt => eq,
            _ => continue,
        };
        if !body.iter().all(elided_copy) { continue; }
        let k = edits.partition_point(|e| e.gap < mb.start);
        let count = edits[k..].partition_point(|e| e.gap < mb.end);
        if count == 0 {
            // (A shared tail is fallen into: it stays where it is.)
            if mb.id < tails_from {
                direct[mb.id as usize] = target;
            }
        } else if matches!(*last, MInst::Jump { .. }) {
            cands.push((target, k as u32, count as u32, mb.id));
        }
    }
    resolve_jump_chains(direct, &mut ec.forward);
    for cand in &mut cands {
        cand.0 = ec.forward[cand.0 as usize];
    }
    if cands.len() < 2 {
        return;
    }
    // The old first-equivalent choice followed machine-block allocation
    // order, not the chosen layout. In a profiled function a hot edge could
    // be redirected to a distant cold duplicate, losing a fallthrough and
    // requiring a long jump back to the hot text. Prefer a warm copy and
    // one that already falls into the resolved target. The owning IR
    // block's count is an upper bound on edge traffic, not an exact edge
    // count; use it only to break remaining ties.
    let placement = (lc.has_emit_order && lc.pgo_entry_count.is_some_and(|c| c > 0)
        && !lc.pgo_block_counts.is_empty()).then(|| {
        let mut info = vec![(false, NONE, 0u64); n];
        let mut next = NONE;
        for &li in lc.emit_seq.iter().rev() {
            let mb = &lc.mblocks[li as usize];
            if li != 0 && ec.forward[mb.id as usize] != mb.id {
                continue;
            }
            let count = lc.pgo_block_counts.get(mb.ir_block as usize).copied()
                .filter(|&c| c != u64::MAX).unwrap_or(0);
            info[mb.id as usize] = (mb.cold, next, count);
            next = mb.id;
        }
        info
    });
    // Shared tails first in their run: they are kept, because a preceding
    // block falls into the tail. On a profile, avoid merging warm edges
    // into a cold shared tail (below), and prefer warm adjacent copies.
    cands.sort_unstable_by_key(|c| {
        let (cold, next, count) = placement.as_ref().map_or((false, c.0, 0), |p| p[c.3 as usize]);
        (c.0, c.2, c.3 < tails_from, cold, next != c.0, std::cmp::Reverse(count))
    });
    let same = |a: &(u32, u32, u32, u32), b: &(u32, u32, u32, u32)| {
        a.0 == b.0
            && a.2 == b.2
            && (0..a.2 as usize).all(|j| {
                let (x, y) = (&edits[a.1 as usize + j], &edits[b.1 as usize + j]);
                x.from == y.from && x.to == y.to && x.class == y.class
            })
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
        if cands[i].3 >= tails_from {
            continue;
        }
        if let Some(keep) = (j..i).find(|&k| {
            let from = cands[i].3 as usize;
            let to = cands[k].3 as usize;
            direct[to] == NONE
                && placement.as_ref().is_none_or(|p| p[from].0 || !p[to].0)
                && same(&cands[k], &cands[i])
        }) {
            direct[cands[i].3 as usize] = cands[keep].3;
            merged = true;
        }
    }
    if merged {
        for forward in &mut ec.forward[..n] {
            let t = *forward as usize;
            // (Set by the merge: its target is a kept block, which
            // forwards nowhere.)
            if direct[t] != NONE && direct[direct[t] as usize] == NONE {
                *forward = direct[t];
            }
        }
    }
}

/// Whether `mi` reads no incoming flags and its *encoded* form unconditionally
/// overwrites every condition flag (`CF`, `ZF`, `SF`, `OF`, `PF`)
/// (`Wave27Isel.isFullFlagSetter`, `w27_3_guarded_setcc_hoist_simulates`,
/// `w27_3_guarded_two_setcc_hoist_simulates`).
/// Excludes `Adc`/`Sbb` (read `CF`), `Imul` (leaves ZF/SF/PF undef), `Alu { flags: false }`
/// (may lower to `lea`), `AluImm { op: Add | Sub, imm: 1 | -1 }` (may lower to `inc`/`dec`,
/// which preserve incoming `CF`, see `w27_3_cex_inc_hoist_clobbers_cf`), and `AluMemImm`
/// (may lower to non-CF `inc`/`dec`).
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
        | MInst::FCmp { .. }
        | MInst::FCmpMem { .. }
        | MInst::VTest { .. }
        | MInst::Alu {
            op: AluOp::Add | AluOp::Sub | AluOp::And | AluOp::Or | AluOp::Xor,
            flags: true,
            ..
        }
        | MInst::AluImm {
            op: AluOp::And | AluOp::Or | AluOp::Xor,
            flags: true,
            ..
        }
        | MInst::AluMem {
            op: AluOp::Add | AluOp::Sub | AluOp::And | AluOp::Or | AluOp::Xor,
            ..
        }
        | MInst::AluMemReg {
            op: AluOp::Add | AluOp::Sub | AluOp::And | AluOp::Or | AluOp::Xor,
            ..
        } => true,
        MInst::AluImm {
            op: AluOp::Add | AluOp::Sub,
            flags: true,
            imm,
            ..
        } => !matches!(imm, 1 | -1),
        _ => false,
    }
}

/// Whether `cc` is a single-instruction hardware x86-64 condition code (`0..=15`,
/// matching Lean `Wave27Isel.evalCc : Fin 16`), strictly excluding compound float
/// predicates (`Cc::FEq | Cc::FNe`) that emit two `SETcc` instructions plus `AND`/`OR`.
#[inline]
fn is_single_hw_cc(cc: Cc) -> bool {
    matches!(
        cc,
        Cc::O
            | Cc::No
            | Cc::B
            | Cc::Ae
            | Cc::E
            | Cc::Ne
            | Cc::Be
            | Cc::A
            | Cc::S
            | Cc::Ns
            | Cc::P
            | Cc::Np
            | Cc::L
            | Cc::Ge
            | Cc::Le
            | Cc::G
    )
}

/// Positive whitelist of straight-line instructions guaranteed to preserve both
/// RFLAGS and Emitter `reg_const` on all untouched GPRs (`Wave27Isel.mid_list_disjoint`).
fn is_flag_preserving_hoist_mid(mi: MInst) -> bool {
    mi.keeps_flags()
        && matches!(
            mi,
            MInst::Mov { .. }
                | MInst::MovImm { .. }
                | MInst::Lea { .. }
                | MInst::LeaIndex { .. }
                | MInst::StackAddr { .. }
                | MInst::SymbolAddr { .. }
                | MInst::Ext { .. }
                | MInst::Load { .. }
                | MInst::Store { .. }
                | MInst::StoreImm { .. }
                | MInst::Cmov { .. }
                | MInst::FMov { .. }
                | MInst::VMov { .. }
                | MInst::FConst { .. }
                | MInst::VConst { .. }
                | MInst::VConst256 { .. }
                | MInst::Setcc { .. }
        )
        && match mi {
            MInst::Setcc { cc, .. } => is_single_hw_cc(cc),
            _ => true,
        }
}

/// Pre-existing single-step adjacent `cmp; setcc r8; movzx r32, r8` ->
/// `xor r32, r32; cmp; setcc r8` (strictly for direct `i + 1` with no dead
/// instruction and no allocator edit between `first` and `next`).
/// Kept strictly as a subset of `main` (excluding `AluImm(Add|Sub, ±1)` which
/// may encode as non-CF `inc`/`dec`); W27.3 multi-step hoisting uses
/// [`is_full_flag_setter`] and [`is_single_hw_cc`] exclusively.
fn setcc_zero_first(mut first: MInst, next: MInst, flags_after_next: bool, infos: &[CallInfo]) -> Option<u8> {
    if !peepholes() {
        return None;
    }
    let MInst::Setcc { cc, rd } = next else { return None };
    let ok = match first {
        MInst::Cmp { .. }
        | MInst::CmpImm { .. }
        | MInst::CmpMem { .. }
        | MInst::CmpMemRev { .. }
        | MInst::CmpMemImm { .. }
        | MInst::Test { .. }
        | MInst::TestImm { .. }
        | MInst::TestMem { .. }
        | MInst::TestMemImm { .. }
        | MInst::FCmp { .. }
        | MInst::FCmpMem { .. }
        | MInst::VTest { .. }
        | MInst::Alu {
            op: AluOp::Add | AluOp::Sub | AluOp::And | AluOp::Or | AluOp::Xor,
            flags: true,
            ..
        }
        | MInst::AluImm {
            op: AluOp::And | AluOp::Or | AluOp::Xor,
            flags: true,
            ..
        } => true,
        MInst::AluImm {
            op: AluOp::Add | AluOp::Sub,
            flags: true,
            imm,
            ..
        } => !matches!(imm, 1 | -1),
        MInst::Bt { .. } | MInst::BtImm { .. } => !flags_after_next && matches!(cc, Cc::B | Cc::Ae),
        _ => false,
    };
    if !ok {
        return None;
    }
    let mut touched = false;
    first.visit_operands(infos, &mut |r, _| touched |= *r == rd);
    (!touched).then(|| hw(rd.to_preg()))
}

fn dead_def_reg(mi: MInst) -> Option<PReg> {
    let rd = match mi {
        MInst::MovImm { rd, .. }
        | MInst::FConst { rd, .. }
        | MInst::VConst { rd, .. }
        | MInst::VConst256 { rd, .. }
        | MInst::VConst512 { rd, .. }
        | MInst::Evex { rd, .. }
        | MInst::EvexTern { rd, .. }
        | MInst::EvexPoolBcst { rd, .. }
        | MInst::EvexTernPoolBcst { rd, .. }
        | MInst::Rorx { rd, .. }
        | MInst::EvexCmpVec { rd, .. }
        | MInst::EvexToGpr { rd, .. }
        | MInst::EvexK { rd, .. }
        | MInst::VConcat { rd, .. }
        | MInst::VHalfHi { rd, .. }
        | MInst::VexAlu256 { rd, .. }
        | MInst::VPsadbwZero { rd, .. }
        | MInst::VexAluImm256 { rd, .. }
        | MInst::VexUn256 { rd, .. }
        | MInst::VexUnImm256 { rd, .. }
        | MInst::Vcvtps2ph { rd, .. }
        | MInst::VexShiftImm256 { rd, .. }
        | MInst::VexBlendv256 { rd, .. }
        | MInst::VexBlendv { rd, .. }
        | MInst::VexMovmsk256 { rd, .. }
        | MInst::Fma { rd, .. }
        | MInst::VexDot { rd, .. }
        | MInst::StackAddr { rd, .. }
        | MInst::SymbolAddr { rd, got: false, .. }
        | MInst::Mov { rd, .. }
        | MInst::FMov { rd, .. }
        | MInst::VMov { rd, .. }
        | MInst::Lea { rd, .. }
        | MInst::LeaIndex { rd, .. } => rd,
        _ => return None,
    };
    let p = rd.to_preg();
    is_ra_preg(p).then_some(p)
}

fn is_terminator_inst(mi: MInst) -> bool {
    matches!(
        mi,
        MInst::Jump { .. }
            | MInst::Invoke { .. }
            | MInst::CondBr { .. }
            | MInst::CmpBr3 { .. }
            | MInst::JumpTable { .. }
            | MInst::Ret { .. }
            | MInst::TailCall { .. }
            | MInst::TailCallInd { .. } | MInst::TailCallIndMem { .. }
            | MInst::Trap { .. }
    )
}

/// Mark side-effect-free register comparisons whose flags reach no reader.
/// Compare/branch pairs can become dead after allocation when both branch
/// destinations forward to the same block. Flags are block-local, just as in
/// the emitter's flag liveness walk; the conditional edges read them only
/// when the emitted control flow actually depends on their condition.
/// Memory comparisons are not pure: even a dead result may have to fault.
fn dead_integer_compares(lc: &LowerCtx, forward: &[u32], dead: &mut [bool], live_blocks: &[usize]) {
    for &li in live_blocks {
        let mb = &lc.mblocks[li];
        let mut live = false;
        for i in (mb.start as usize..mb.end as usize).rev() {
            if dead[i] { continue; }
            let mi = lc.insts[i];
            if !live && matches!(mi, MInst::Cmp { .. } | MInst::CmpImm { .. } | MInst::Test { .. } | MInst::TestImm { .. }) {
                dead[i] = true;
                continue;
            }
            let reads = match mi {
                MInst::CondBr { taken, not_taken, .. } => forward[taken as usize] != forward[not_taken as usize],
                MInst::CmpBr3 { eq, lt, gt } => forward[eq as usize] != forward[lt as usize] || forward[lt as usize] != forward[gt as usize],
                _ => mi.reads_flags(),
            };
            // Only clear the dependency on a guaranteed full integer-flag
            // writer; other writers can leave some flags alone (INC/DEC, BT,
            // or a shift by zero). This is deliberately more conservative
            // than the emitter's ordinary local liveness walk.
            if reads {
                live = true;
            } else if matches!(mi, MInst::Cmp { .. } | MInst::CmpImm { .. } | MInst::Test { .. } | MInst::TestImm { .. }
                | MInst::CmpMem { .. } | MInst::CmpMemImm { .. } | MInst::TestMem { .. } | MInst::TestMemImm { .. }) {
                live = false;
            }
        }
    }
}

/// Folds a dead integer spill-reload or exact-width `MInst::Load` directly into
/// `mi` (`wave7_spill_zero_and_bits.lean` §1, `wave13_cmpmemrev_loadfold_vmov.lean` §1-2).
/// `exact_sz = None` for 8-byte little-endian RA spill slots (`Sz::B|W|L|Q` all valid);
/// `exact_sz = Some(lsz)` for `MInst::Load` (must match `sz == lsz` to preserve bus width and flags).
fn fold_dead_mem_load(
    mi: MInst,
    p: PReg,
    mem: AMode,
    exact_sz: Option<Sz>,
    flags_live_after: bool,
    unsigned_eq_flags_only: bool,
) -> Option<MInst> {
    let pr = Reg::preg(p);
    let sz_ok = |sz: Sz| exact_sz.is_none_or(|ls| ls == sz);
    match mi {
        MInst::Cmp { sz, rn, rm } if sz_ok(sz) && rm == pr && rn != pr => {
            Some(MInst::CmpMem { sz, rn, mem })
        }
        MInst::Cmp { sz, rn, rm } if sz_ok(sz) && rn == pr && rm != pr => {
            // Wave 13.1: `cmp [mem], rm` (`0x39 /r`) matches `mov p, [mem]; cmp p, rm`
            // on all 5 arithmetic flags and all 16 condition codes (`wave13` §1 T1, T9).
            Some(MInst::CmpMemRev { sz, mem, rm })
        }
        MInst::Test { sz, rn, rm } if sz_ok(sz) && rn == pr && rm == pr => {
            // `cmp $0, [mem]` matches `test r, r` on all 5 arithmetic flags (`wave13` §1 T3-T6).
            Some(MInst::CmpMemImm { sz, mem, imm: 0 })
        }
        // Wave 15.4: `LoadOp::U8`/`U16` + `Test(L|Q, p, p)` -> `CmpMemImm(B|W, mem, 0)`
        // when the sole flag consumer uses an unsigned/equality predicate (`wave15` §5 T24-T25).
        MInst::Test { sz: Sz::L | Sz::Q, rn, rm }
            if unsigned_eq_flags_only
                && matches!(exact_sz, Some(Sz::B | Sz::W))
                && rn == pr
                && rm == pr =>
        {
            Some(MInst::CmpMemImm { sz: exact_sz.unwrap(), mem, imm: 0 })
        }
        MInst::Test { sz, rn, rm } if sz_ok(sz) && rm == pr && rn != pr => {
            Some(MInst::TestMem { sz, rn, mem })
        }
        MInst::Test { sz, rn, rm } if sz_ok(sz) && rn == pr && rm != pr => {
            Some(MInst::TestMem { sz, rn: rm, mem })
        }
        MInst::CmpImm { sz, rn, imm } if sz_ok(sz) && rn == pr => {
            Some(MInst::CmpMemImm { sz, mem, imm })
        }
        // Wave 15.4: `LoadOp::U8` + `CmpImm(L|Q, 0..=255)` -> `CmpMemImm(B, mem, imm)`
        // and `LoadOp::U16` + `CmpImm(L|Q, 0..=65535)` -> `CmpMemImm(W, mem, imm)`
        // when the sole flag consumer uses an unsigned/equality CC (`wave15` §5 T23, T25-T26).
        MInst::CmpImm { sz: Sz::L | Sz::Q, rn, imm }
            if unsigned_eq_flags_only && rn == pr =>
        {
            match exact_sz {
                Some(Sz::B) if (0..=0xFF).contains(&imm) => {
                    Some(MInst::CmpMemImm { sz: Sz::B, mem, imm: imm as u8 as i8 as i32 })
                }
                Some(Sz::W) if (0..=0xFFFF).contains(&imm) => {
                    Some(MInst::CmpMemImm { sz: Sz::W, mem, imm: imm as u16 as i16 as i32 })
                }
                _ => None,
            }
        }
        MInst::TestImm { sz, rn, imm } if sz_ok(sz) && rn == pr => {
            Some(MInst::TestMemImm { sz, mem, imm })
        }
        // Wave 15.4: `LoadOp::U8` + `TestImm(L|Q, 0..=127)` -> `TestMemImm(B, mem, imm)`
        // is unconditionally exact on all 5 flags (`wave15` §5 T22).
        MInst::TestImm { sz: Sz::L | Sz::Q, rn, imm }
            if exact_sz == Some(Sz::B) && rn == pr && (0..=0x7F).contains(&imm) =>
        {
            Some(MInst::TestMemImm { sz: Sz::B, mem, imm })
        }
        MInst::Alu {
            op: op @ (AluOp::Add | AluOp::Sub | AluOp::And | AluOp::Or | AluOp::Xor | AluOp::Imul),
            sz,
            flags,
            rd,
            rn,
            rm,
        } if sz_ok(sz)
            && (op != AluOp::Imul || matches!(sz, Sz::L | Sz::Q))
            && rd != pr
            && (flags || !flags_live_after) =>
        {
            if rm == pr && rn != pr {
                Some(MInst::AluMem { op, sz, rd, rn, mem })
            } else if op.commutes() && rn == pr && rm != pr {
                Some(MInst::AluMem { op, sz, rd, rn: rm, mem })
            } else {
                None
            }
        }
        _ => None,
    }
}

fn amode_preg_mask(mem: AMode) -> u32 {
    let bit = |r: Reg| {
        let p = r.to_preg();
        if is_ra_preg(p) { 1u32 << p.0 } else { 0 }
    };
    match mem {
        AMode::Base { base, .. } => bit(base),
        AMode::Index { base, index, .. } => bit(base) | bit(index),
        AMode::SlotIndex { index, .. } => bit(index),
        AMode::Slot { .. } | AMode::OutArg { .. } | AMode::InArg { .. } | AMode::Spill(_) => 0,
    }
}

fn load_op_exact_sz(op: LoadOp) -> Option<Sz> {
    match op {
        LoadOp::U8 => Some(Sz::B),
        LoadOp::U16 => Some(Sz::W),
        LoadOp::U32 => Some(Sz::L),
        LoadOp::Q64 => Some(Sz::Q),
        _ => None,
    }
}

fn fold_movimm_to_storeimm(msz: Sz, value: u64, op: StoreOp) -> Option<(Sz, i32)> {
    let v64 = if msz == Sz::L { value & 0xffff_ffff } else { value };
    match op {
        StoreOp::B8 => Some((Sz::B, (v64 as u8) as i8 as i32)),
        StoreOp::W16 => Some((Sz::W, (v64 as u16) as i16 as i32)),
        StoreOp::L32 => Some((Sz::L, v64 as u32 as i32)),
        StoreOp::Q64 if v64 == (v64 as i32 as i64 as u64) => Some((Sz::Q, v64 as i32)),
        _ => None,
    }
}

/// Wave 15.3: returns the exact `i32` immediate encoding of `v64` at width `sz`
/// (`wave15_bugfixes_retarget_movimm_narrowload.lean` §4 T16-T21).
fn movimm_fits_sz(sz: Sz, v64: u64) -> Option<i32> {
    match sz {
        Sz::B => Some((v64 as u8) as i8 as i32),
        Sz::W => Some((v64 as u16) as i16 as i32),
        Sz::L => Some(v64 as u32 as i32),
        Sz::Q => (v64 == (v64 as i32 as i64 as u64)).then_some(v64 as i32),
    }
}

/// Wave 15.3: folds a dead `MovImm` / `Remat(MovImm)` in `p` into an immediately
/// following `Cmp`, `Test`, or `Alu` (`wave15` §4 T16-T21).
fn fold_dead_movimm_into_alu_cmp(
    mi: MInst,
    p: PReg,
    msz: Sz,
    value: u64,
    p_dead_after: bool,
) -> Option<MInst> {
    let v64 = if msz == Sz::L { value & 0xffff_ffff } else { value };
    let pr = Reg::preg(p);
    match mi {
        MInst::Cmp { sz, rn, rm } if p_dead_after && rm == pr && rn != pr => {
            let imm = movimm_fits_sz(sz, v64)?;
            Some(MInst::CmpImm { sz, rn, imm })
        }
        MInst::Test { sz, rn, rm } if p_dead_after && (rm == pr || rn == pr) && rn != rm => {
            let imm = movimm_fits_sz(sz, v64)?;
            let other = if rm == pr { rn } else { rm };
            Some(MInst::TestImm { sz, rn: other, imm })
        }
        MInst::Alu {
            op: op @ (AluOp::Add | AluOp::Sub | AluOp::And | AluOp::Or | AluOp::Xor | AluOp::Imul),
            sz,
            flags,
            rd,
            rn,
            rm,
        } if (p_dead_after || rd == pr)
            && (op != AluOp::Imul || matches!(sz, Sz::L | Sz::Q)) =>
        {
            let imm = movimm_fits_sz(sz, v64)?;
            if rm == pr && rn != pr {
                Some(MInst::AluImm { op, sz, flags, rd, rn, imm })
            } else if op.commutes() && rn == pr && rm != pr {
                Some(MInst::AluImm { op, sz, flags, rd, rn: rm, imm })
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Wave 15.1: retargets the single destination `rd == old_p` of a pure non-destructive
/// producer directly to `new_p`, eliminating a following dead-source `Mov`/`VMov`/`FMov`
/// or gap `Edit(old_p -> new_p)` (`wave15` §2 T5-T10).
fn retarget_producer_rd(
    mi: MInst,
    old_p: PReg,
    new_p: PReg,
    class: RegClass,
    flags_live_after_prev: bool,
) -> Option<MInst> {
    let old_r = Reg::preg(old_p);
    let new_r = Reg::preg(new_p);
    if class == RegClass::Int {
        if is_xmm(old_p) || is_xmm(new_p) {
            return None;
        }
        match mi {
            MInst::Load { op, rd, mem }
                if rd == old_r
                    && !matches!(
                        op,
                        LoadOp::F16 | LoadOp::F32 | LoadOp::F64 | LoadOp::V128 | LoadOp::V256 | LoadOp::V512
                    ) =>
            {
                Some(MInst::Load { op, rd: new_r, mem })
            }
            MInst::LoadSymbol { op, rd, target, offset }
                if rd == old_r
                    && !matches!(
                        op,
                        LoadOp::F16 | LoadOp::F32 | LoadOp::F64 | LoadOp::V128 | LoadOp::V256 | LoadOp::V512
                    ) =>
            {
                Some(MInst::LoadSymbol { op, rd: new_r, target, offset })
            }
            MInst::LoadFs { rd, disp } if rd == old_r => Some(MInst::LoadFs { rd: new_r, disp }),
            MInst::TlsLoad { rd, target, offset } if rd == old_r => {
                Some(MInst::TlsLoad { rd: new_r, target, offset })
            }
            MInst::Lea { sz, rd, mem } if rd == old_r => Some(MInst::Lea { sz, rd: new_r, mem }),
            MInst::LeaIndex { sz, rd, index, shift, disp } if rd == old_r => {
                Some(MInst::LeaIndex { sz, rd: new_r, index, shift, disp })
            }
            MInst::StackAddr { rd, slot, off } if rd == old_r => {
                Some(MInst::StackAddr { rd: new_r, slot, off })
            }
            MInst::SymbolAddr { rd, target, offset, got } if rd == old_r => {
                Some(MInst::SymbolAddr { rd: new_r, target, offset, got })
            }
            MInst::MovImm { sz, rd, value } if rd == old_r => {
                Some(MInst::MovImm { sz, rd: new_r, value })
            }
            MInst::Ext { signed, from, to, rd, rn } if rd == old_r => {
                Some(MInst::Ext { signed, from, to, rd: new_r, rn })
            }
            MInst::ImulMemImm { sz, rd, mem, imm } if rd == old_r => {
                Some(MInst::ImulMemImm { sz, rd: new_r, mem, imm })
            }
            MInst::AluImm { op: AluOp::Imul, sz, flags, rd, rn, imm } if rd == old_r => {
                Some(MInst::AluImm { op: AluOp::Imul, sz, flags, rd: new_r, rn, imm })
            }
            MInst::AluImm { op: AluOp::Add, sz: sz @ (Sz::L | Sz::Q), flags: false, rd, rn, imm }
                if rd == old_r && !flags_live_after_prev =>
            {
                Some(MInst::AluImm { op: AluOp::Add, sz, flags: false, rd: new_r, rn, imm })
            }
            MInst::AluImm { op: AluOp::Sub, sz: sz @ (Sz::L | Sz::Q), flags: false, rd, rn, imm }
                if rd == old_r && !flags_live_after_prev && imm != i32::MIN =>
            {
                Some(MInst::AluImm { op: AluOp::Sub, sz, flags: false, rd: new_r, rn, imm })
            }
            MInst::Alu { op: AluOp::Add, sz: sz @ (Sz::L | Sz::Q), flags: false, rd, rn, rm }
                if rd == old_r && !flags_live_after_prev =>
            {
                Some(MInst::Alu { op: AluOp::Add, sz, flags: false, rd: new_r, rn, rm })
            }
            MInst::ShiftImm { op: ShOp::Shl, sz: sz @ (Sz::L | Sz::Q), rd, rn, amt }
                if rd == old_r && !flags_live_after_prev && (1..=3).contains(&amt) =>
            {
                Some(MInst::ShiftImm { op: ShOp::Shl, sz, rd: new_r, rn, amt })
            }
            MInst::Rorx { sz, rd, rn, amt } if rd == old_r => {
                Some(MInst::Rorx { sz, rd: new_r, rn, amt })
            }
            MInst::Bmi { op, sz, rd, rn, rm } if rd == old_r => {
                Some(MInst::Bmi { op, sz, rd: new_r, rn, rm })
            }
            MInst::BmiUn { op, sz, rd, rn } if rd == old_r => {
                Some(MInst::BmiUn { op, sz, rd: new_r, rn })
            }
            MInst::Setcc { cc, rd } if rd == old_r => Some(MInst::Setcc { cc, rd: new_r }),
            MInst::SbbMask { sz, rd } if rd == old_r => Some(MInst::SbbMask { sz, rd: new_r }),
            MInst::XmmToGpr { sz, rd, rn } if rd == old_r => {
                Some(MInst::XmmToGpr { sz, rd: new_r, rn })
            }
            MInst::CvtFToSi { truncate, isz, fsz, rd, rn } if rd == old_r => {
                Some(MInst::CvtFToSi { truncate, isz, fsz, rd: new_r, rn })
            }
            MInst::VMovmsk { op, rd, rn } if rd == old_r => {
                Some(MInst::VMovmsk { op, rd: new_r, rn })
            }
            MInst::VexMovmsk256 { op, rd, rn } if rd == old_r => {
                Some(MInst::VexMovmsk256 { op, rd: new_r, rn })
            }
            _ => None,
        }
    } else {
        if !is_xmm(old_p) || !is_xmm(new_p) {
            return None;
        }
        let full_vec = class == RegClass::Vector;
        match mi {
            MInst::Load { op, rd, mem }
                if rd == old_r
                    && matches!(
                        op,
                        LoadOp::F32 | LoadOp::F64 | LoadOp::V128 | LoadOp::V256 | LoadOp::V512
                    )
                    && (full_vec || matches!(op, LoadOp::F32 | LoadOp::F64)) =>
            {
                Some(MInst::Load { op, rd: new_r, mem })
            }
            MInst::LoadSymbol { op, rd, target, offset }
                if rd == old_r
                    && matches!(op, LoadOp::F32 | LoadOp::F64 | LoadOp::V128 | LoadOp::V256)
                    && (full_vec || matches!(op, LoadOp::F32 | LoadOp::F64)) =>
            {
                Some(MInst::LoadSymbol { op, rd: new_r, target, offset })
            }
            MInst::FConst { sz, rd, bits } if rd == old_r => {
                Some(MInst::FConst { sz, rd: new_r, bits })
            }
            MInst::VConst { rd, bits } if full_vec && rd == old_r => {
                Some(MInst::VConst { rd: new_r, bits })
            }
            MInst::VConst256 { rd, bits } if full_vec && rd == old_r => {
                Some(MInst::VConst256 { rd: new_r, bits })
            }
            MInst::GprToXmm { sz, rd, rn } if rd == old_r => {
                Some(MInst::GprToXmm { sz, rd: new_r, rn })
            }
            MInst::IntToF { isz, fsz, rd, rn } if rd == old_r => {
                Some(MInst::IntToF { isz, fsz, rd: new_r, rn })
            }
            MInst::VexAlu256 { op, rd, rn, rm } if full_vec && rd == old_r => {
                Some(MInst::VexAlu256 { op, rd: new_r, rn, rm })
            }
            MInst::VexAluImm256 { op, rd, rn, rm, imm } if full_vec && rd == old_r => {
                Some(MInst::VexAluImm256 { op, rd: new_r, rn, rm, imm })
            }
            MInst::VexAluMem256 { op, rd, rn, mem } if full_vec && rd == old_r => {
                Some(MInst::VexAluMem256 { op, rd: new_r, rn, mem })
            }
            MInst::VexUn256 { op, rd, rn } if full_vec && rd == old_r => {
                Some(MInst::VexUn256 { op, rd: new_r, rn })
            }
            MInst::VexUnImm256 { op, rd, rn, imm } if full_vec && rd == old_r => {
                Some(MInst::VexUnImm256 { op, rd: new_r, rn, imm })
            }
            MInst::VexUnMem256 { op, rd, mem } if full_vec && rd == old_r => {
                Some(MInst::VexUnMem256 { op, rd: new_r, mem })
            }
            MInst::VexShiftImm256 { op, ext, rd, rn, amt } if full_vec && rd == old_r => {
                Some(MInst::VexShiftImm256 { op, ext, rd: new_r, rn, amt })
            }
            MInst::VexBroadcastMem { op, wide, rd, mem } if full_vec && rd == old_r => {
                Some(MInst::VexBroadcastMem { op, wide, rd: new_r, mem })
            }
            MInst::VexBroadcastSym { op, wide, rd, target, offset } if full_vec && rd == old_r => {
                Some(MInst::VexBroadcastSym { op, wide, rd: new_r, target, offset })
            }
            MInst::VConcat { rd, lo, hi } if full_vec && rd == old_r => {
                Some(MInst::VConcat { rd: new_r, lo, hi })
            }
            MInst::VConcatMem { rd, lo, mem } if full_vec && rd == old_r => {
                Some(MInst::VConcatMem { rd: new_r, lo, mem })
            }
            MInst::VHalfHi { rd, rn } if full_vec && rd == old_r => {
                Some(MInst::VHalfHi { rd: new_r, rn })
            }
            _ => None,
        }
    }
}

/// Wave 13.4: substitutes a dead XMM/YMM copy destination `x_dst` with its source
/// `x_src` in a non-destructive consumer (`wave13_cmpmemrev_loadfold_vmov.lean` §4).
fn subst_dead_xmm_consumer(mi: MInst, x_dst: PReg, x_src: PReg, full_vec: bool) -> Option<MInst> {
    let dst = Reg::preg(x_dst);
    let src = Reg::preg(x_src);
    match mi {
        MInst::Store { op, rs, mem }
            if rs == dst
                && matches!(op, StoreOp::F16 | StoreOp::F32 | StoreOp::F64 | StoreOp::V128 | StoreOp::V256 | StoreOp::V512)
                && (full_vec || matches!(op, StoreOp::F16 | StoreOp::F32 | StoreOp::F64)) =>
        {
            Some(MInst::Store { op, rs: src, mem })
        }
        MInst::XmmToGpr { sz, rd, rn } if rn == dst => Some(MInst::XmmToGpr { sz, rd, rn: src }),
        MInst::FCmp { sz, rn, rm } if rn == dst || rm == dst => Some(MInst::FCmp {
            sz,
            rn: if rn == dst { src } else { rn },
            rm: if rm == dst { src } else { rm },
        }),
        MInst::FCmpMem { sz, rn, mem } if rn == dst => Some(MInst::FCmpMem { sz, rn: src, mem }),
        MInst::FToInt { signed, isz, fsz, rd, rn } if rn == dst => Some(MInst::FToInt { signed, isz, fsz, rd, rn: src }),
        MInst::CvtFToSi { truncate, isz, fsz, rd, rn } if rn == dst => Some(MInst::CvtFToSi { truncate, isz, fsz, rd, rn: src }),
        MInst::FMov { rd, rn } if rn == dst => Some(MInst::FMov { rd, rn: src }),
        MInst::VMov { rd, rn } if full_vec && rn == dst => Some(MInst::VMov { rd, rn: src }),
        MInst::VHalfHiStore { rn, mem } if full_vec && rn == dst => Some(MInst::VHalfHiStore { rn: src, mem }),
        MInst::VMovmsk { op, rd, rn } if full_vec && rn == dst => Some(MInst::VMovmsk { op, rd, rn: src }),
        MInst::VexMovmsk256 { op, rd, rn } if full_vec && rn == dst => Some(MInst::VexMovmsk256 { op, rd, rn: src }),
        _ => None,
    }
}

#[derive(Copy, Clone)]
enum LeaOrigin {
    Base(Reg),
    Slot(u32),
}

/// Wave 14.3: folds a dead `Lea { sz: Q, rd, mem: Base { base, disp: d1 } }` or
/// `StackAddr { rd, slot, off: d1 }` into an immediately following memory instruction
/// whose only read of `rd` is `AMode::Base { base: rd, disp: d2 }` (`wave14` §3 T15–T19).
fn fold_dead_lea_into_mem(
    mi: MInst,
    p_rd: PReg,
    origin: LeaOrigin,
    d1: i32,
    rd_dead_after: bool,
) -> Option<MInst> {
    let pr = Reg::preg(p_rd);
    let combine = |mem: AMode| -> Option<AMode> {
        let AMode::Base { base, disp: d2 } = mem else { return None };
        if base != pr {
            return None;
        }
        let disp = d1.checked_add(d2)?;
        Some(match origin {
            LeaOrigin::Base(b) => AMode::Base { base: b, disp },
            // The slot's own frame offset is still to be added: keep the sum
            // far from the 32-bit limit, as lowering does.
            LeaOrigin::Slot(slot) => {
                i16::try_from(disp).ok()?;
                AMode::Slot { slot, off: disp }
            }
        })
    };
    match mi {
        MInst::Load { op, rd, mem } if rd_dead_after || rd == pr => {
            Some(MInst::Load { op, rd, mem: combine(mem)? })
        }
        MInst::Lea { sz: Sz::Q, rd, mem } if rd_dead_after || rd == pr => {
            Some(MInst::Lea { sz: Sz::Q, rd, mem: combine(mem)? })
        }
        MInst::Store { op, rs, mem } if rd_dead_after && rs != pr => {
            Some(MInst::Store { op, rs, mem: combine(mem)? })
        }
        MInst::StoreImm { sz, imm, mem } if rd_dead_after => {
            Some(MInst::StoreImm { sz, imm, mem: combine(mem)? })
        }
        MInst::CmpMem { sz, rn, mem } if rd_dead_after && rn != pr => {
            Some(MInst::CmpMem { sz, rn, mem: combine(mem)? })
        }
        MInst::CmpMemRev { sz, mem, rm } if rd_dead_after && rm != pr => {
            Some(MInst::CmpMemRev { sz, mem: combine(mem)?, rm })
        }
        MInst::CmpMemImm { sz, mem, imm } if rd_dead_after => {
            Some(MInst::CmpMemImm { sz, mem: combine(mem)?, imm })
        }
        MInst::TestMem { sz, rn, mem } if rd_dead_after && rn != pr => {
            Some(MInst::TestMem { sz, rn, mem: combine(mem)? })
        }
        MInst::TestMemImm { sz, mem, imm } if rd_dead_after => {
            Some(MInst::TestMemImm { sz, mem: combine(mem)?, imm })
        }
        MInst::AluMem { op, sz, rd, rn, mem } if (rd_dead_after || rd == pr) && rn != pr => {
            Some(MInst::AluMem { op, sz, rd, rn, mem: combine(mem)? })
        }
        MInst::AluMemImm { sz, op, mem, imm, locked } if rd_dead_after => {
            Some(MInst::AluMemImm { sz, op, mem: combine(mem)?, imm, locked })
        }
        MInst::AluMemReg { sz, op, rs, mem } if rd_dead_after && rs != pr => {
            Some(MInst::AluMemReg { sz, op, rs, mem: combine(mem)? })
        }
        MInst::CallIndMem { mem, info } if rd_dead_after => {
            Some(MInst::CallIndMem { mem: combine(mem)?, info })
        }
        MInst::Prefetch { hint, mem } if rd_dead_after => {
            Some(MInst::Prefetch { hint, mem: combine(mem)? })
        }
        _ => None,
    }
}

/// Positive x86 ISA whitelist of 128-bit vector ops accepting an `r/m128`
/// memory operand in both SSE2 and 3-operand VEX.128 encodings (`VAluPoolV`).
fn valu_pool_ok(op: SseOp) -> bool {
    vex128_kind(op) == Some(Vex128Kind::V3)
        && matches!(
            op,
            sse::PADDB
                | sse::PADDW
                | sse::PADDD
                | sse::PADDQ
                | sse::PSUBB
                | sse::PSUBW
                | sse::PSUBD
                | sse::PSUBQ
                | sse::PSUBUSB
                | sse::PSUBUSW
                | sse::PADDUSB
                | sse::PADDUSW
                | sse::PADDSB
                | sse::PADDSW
                | sse::PSUBSB
                | sse::PSUBSW
                | sse::PMULLW
                | sse::PMULLD
                | sse::PMULUDQ
                | sse::PMULDQ
                | sse::PMULHW
                | sse::PMULHUW
                | sse::PMADDUBSW
                | sse::PAND
                | sse::PANDN
                | sse::POR
                | sse::PXOR
                | sse::ANDPS
                | sse::ANDNPS
                | sse::ORPS
                | sse::XORPS
                | sse::ADDPS
                | sse::ADDPD
                | sse::SUBPS
                | sse::SUBPD
                | sse::MULPS
                | sse::MULPD
                | sse::DIVPS
                | sse::DIVPD
                | sse::MINPS
                | sse::MINPD
                | sse::MAXPS
                | sse::MAXPD
                | sse::PCMPEQB
                | sse::PCMPEQW
                | sse::PCMPEQD
                | sse::PCMPEQQ
                | sse::PCMPGTB
                | sse::PCMPGTW
                | sse::PCMPGTD
                | sse::PCMPGTQ
                | sse::PMINUB
                | sse::PMAXUB
                | sse::PMINSW
                | sse::PMAXSW
                | sse::PMINSB
                | sse::PMINSD
                | sse::PMINUW
                | sse::PMINUD
                | sse::PMAXSB
                | sse::PMAXSD
                | sse::PMAXUW
                | sse::PMAXUD
                | sse::PSHUFB
        )
}

/// Commutative 256-bit VEX ops safe to swap `rn`/`rm` without altering NaN semantics.
fn valu_pool256_comm(op: SseOp) -> bool {
    matches!(
        op,
        sse::PADDB
            | sse::PADDW
            | sse::PADDD
            | sse::PADDQ
            | sse::PMULLW
            | sse::PMULLD
            | sse::PMULUDQ
            | sse::PMULDQ
            | sse::PMULHW
            | sse::PMULHUW
            | sse::PAND
            | sse::POR
            | sse::PXOR
            | sse::ANDPS
            | sse::ORPS
            | sse::XORPS
            | sse::PCMPEQB
            | sse::PCMPEQW
            | sse::PCMPEQD
            | sse::PCMPEQQ
            | sse::PMINUB
            | sse::PMAXUB
            | sse::PMINSW
            | sse::PMAXSW
            | sse::PMINSB
            | sse::PMINSD
            | sse::PMINUW
            | sse::PMINUD
            | sse::PMAXSB
            | sse::PMAXSD
            | sse::PMAXUW
            | sse::PMAXUD
    )
}

/// Wave 19.3a: Folds a dead or overwritten non-zero 128-bit `VConst` load into
/// a subsequent `VAlu` as a RIP-relative `VAluPoolV` operand (`wave19` §3 T17–T19).
fn fold_dead_vconst_into_valu(mi: MInst, p: PReg, bits: [u64; 2], p_dead: bool) -> Option<MInst> {
    if bits == [0, 0] || is_upper(p) {
        return None;
    }
    let MInst::VAlu { op, comm, rd, rn, rm } = mi else {
        return None;
    };
    if !valu_pool_ok(op) {
        return None;
    }
    let (Some(dp), Some(np), Some(mp)) = (rd.as_preg(), rn.as_preg(), rm.as_preg()) else {
        return None;
    };
    if is_upper(dp) || is_upper(np) || is_upper(mp) || !(p_dead || dp == p) {
        return None;
    }
    let pr = Reg::preg(p);
    if rm == pr && rn != pr {
        Some(MInst::VAluPoolV { op, rd, rn, bits, wide: false })
    } else if comm && rn == pr && rm != pr {
        Some(MInst::VAluPoolV { op, rd, rn: rm, bits, wide: false })
    } else {
        None
    }
}

/// Wave 19.3a: Folds a dead or overwritten non-zero 256-bit `VConst256` load into
/// a subsequent `VexAlu256` as a RIP-relative `VexAluPool256` operand (`wave19` §3 T17–T19).
fn fold_dead_vconst256_into_vexalu(
    mi: MInst,
    p: PReg,
    bits: [u64; 4],
    p_dead: bool,
    consts256: &mut Vec<[u64; 4]>,
) -> Option<MInst> {
    if bits == [0, 0, 0, 0] || is_upper(p) {
        return None;
    }
    let MInst::VexAlu256 { op, rd, rn, rm } = mi else {
        return None;
    };
    if !valu_pool_ok(op) || op.to_vex().is_none() {
        return None;
    }
    let (Some(dp), Some(np), Some(mp)) = (rd.as_preg(), rn.as_preg(), rm.as_preg()) else {
        return None;
    };
    if is_upper(dp) || is_upper(np) || is_upper(mp) || !(p_dead || dp == p) {
        return None;
    }
    let pr = Reg::preg(p);
    let other = if rm == pr && rn != pr {
        rn
    } else if valu_pool256_comm(op) && rn == pr && rm != pr {
        rm
    } else {
        return None;
    };
    let idx = consts256.len() as u32;
    consts256.push(bits);
    Some(MInst::VexAluPool256 { op, rd, rn: other, idx })
}

/// Wave 20.3: Folds a preceding dead or overwritten narrow integer load into
/// an immediately following `Ext` (`movzwl + movswl -> movswl`, etc.) with
/// exact memory-access width preservation (`wave20_bt_adc_bmi2_loadext.lean` §3 T16–T24).
fn fold_dead_load_into_ext(
    load_op: LoadOp,
    load_rd: Reg,
    mem: AMode,
    mi: MInst,
    p_dead: bool,
) -> Option<MInst> {
    let MInst::Ext { signed, from, to, rd: ext_rd, rn: ext_rn } = mi else {
        return None;
    };
    if ext_rn != load_rd || !(p_dead || ext_rd == load_rd) {
        return None;
    }
    let fused_op = match (load_op, signed, from, to) {
        (LoadOp::U8, true, Sz::B, Sz::L) => LoadOp::S8L,
        (LoadOp::U8, true, Sz::B, Sz::Q) => LoadOp::S8Q,
        (LoadOp::U16, true, Sz::W, Sz::L) => LoadOp::S16L,
        (LoadOp::U16, true, Sz::W, Sz::Q) => LoadOp::S16Q,
        (LoadOp::U32, true, Sz::L, Sz::Q) => LoadOp::S32Q,
        (LoadOp::S8L, true, Sz::L, Sz::Q) => LoadOp::S8Q,
        (LoadOp::S16L, true, Sz::L, Sz::Q) => LoadOp::S16Q,
        (LoadOp::U8, false, Sz::B, Sz::L | Sz::Q) => LoadOp::U8,
        (LoadOp::U16, false, Sz::W, Sz::L | Sz::Q) => LoadOp::U16,
        (LoadOp::U32, false, Sz::L, Sz::L | Sz::Q) => LoadOp::U32,
        _ => return None,
    };
    Some(MInst::Load { op: fused_op, rd: ext_rd, mem })
}

/// Wave 27.4a: folds an RA integer spill-reload `Edit(Loc::Stack(s) -> Loc::Reg(p))`
/// followed by `MInst::Ext` into a single extending `MInst::Load` from the 8-byte
/// little-endian spill slot (`Wave27Isel.w27_4_spill_reload_ext_simulates`).
/// Caller guarantees `p` is untouched and slot `s` is not overwritten by any
/// intervening edit between the reload and `Ext`.
fn fold_spill_into_ext(mi: MInst, p: PReg, slot: u32, p_dead: bool) -> Option<MInst> {
    let MInst::Ext { signed, from, to, rd, rn } = mi else {
        return None;
    };
    let pr = Reg::preg(p);
    if rn != pr || !(p_dead || rd == pr) {
        return None;
    }
    let op = match (signed, from, to) {
        (false, Sz::B, Sz::L | Sz::Q) => LoadOp::U8,
        (false, Sz::W, Sz::L | Sz::Q) => LoadOp::U16,
        (false, Sz::L, Sz::L | Sz::Q) => LoadOp::U32,
        (true, Sz::B, Sz::L) => LoadOp::S8L,
        (true, Sz::B, Sz::Q) => LoadOp::S8Q,
        (true, Sz::W, Sz::L) => LoadOp::S16L,
        (true, Sz::W, Sz::Q) => LoadOp::S16Q,
        (true, Sz::L, Sz::Q) => LoadOp::S32Q,
        _ => return None,
    };
    Some(MInst::Load { op, rd, mem: AMode::Spill(slot) })
}

/// Wave 14.4 + Wave 15.2: substitutes a dead (or overwritten) GPR copy destination
/// `p_dst` with its source `p_src` in a non-destructive or 3-op/overwriting consumer
/// (`wave14` §4 T20–T24, `wave15` §3 T11–T15).
fn subst_dead_gpr_consumer(
    mi: MInst,
    p_dst: PReg,
    p_src: PReg,
    dst_dead_after: bool,
    flags_live_after: bool,
) -> Option<MInst> {
    let dst = Reg::preg(p_dst);
    let src = Reg::preg(p_src);
    let sub_r = |r: Reg, ch: &mut bool| -> Reg {
        if r == dst {
            *ch = true;
            src
        } else {
            r
        }
    };
    let sub_m = |m: AMode, ch: &mut bool| -> AMode {
        match m {
            AMode::Base { base, disp } => AMode::Base { base: sub_r(base, ch), disp },
            AMode::Index { base, index, shift, disp } => {
                AMode::Index { base: sub_r(base, ch), index: sub_r(index, ch), shift, disp }
            }
            AMode::SlotIndex { slot, off, index, shift } => {
                AMode::SlotIndex { slot, off, index: sub_r(index, ch), shift }
            }
            other => other,
        }
    };
    let mut ch = false;
    let out = match mi {
        MInst::Mov { rd, rm } if dst_dead_after || rd == dst => {
            MInst::Mov { rd, rm: sub_r(rm, &mut ch) }
        }
        MInst::Ext { signed, from, to, rd, rn } if dst_dead_after || rd == dst => {
            MInst::Ext { signed, from, to, rd, rn: sub_r(rn, &mut ch) }
        }
        MInst::Load { op, rd, mem } if dst_dead_after || rd == dst => {
            MInst::Load { op, rd, mem: sub_m(mem, &mut ch) }
        }
        MInst::Lea { sz, rd, mem } if dst_dead_after || rd == dst => {
            MInst::Lea { sz, rd, mem: sub_m(mem, &mut ch) }
        }
        MInst::LeaIndex { sz, rd, index, shift, disp } if dst_dead_after || rd == dst => {
            MInst::LeaIndex { sz, rd, index: sub_r(index, &mut ch), shift, disp }
        }
        MInst::Cmp { sz, rn, rm } if dst_dead_after => {
            MInst::Cmp { sz, rn: sub_r(rn, &mut ch), rm: sub_r(rm, &mut ch) }
        }
        MInst::Test { sz, rn, rm } if dst_dead_after => {
            MInst::Test { sz, rn: sub_r(rn, &mut ch), rm: sub_r(rm, &mut ch) }
        }
        MInst::Bt { sz, rn, rm } if dst_dead_after => {
            MInst::Bt { sz, rn: sub_r(rn, &mut ch), rm: sub_r(rm, &mut ch) }
        }
        MInst::CmpImm { sz, rn, imm } if dst_dead_after => {
            MInst::CmpImm { sz, rn: sub_r(rn, &mut ch), imm }
        }
        MInst::TestImm { sz, rn, imm } if dst_dead_after => {
            MInst::TestImm { sz, rn: sub_r(rn, &mut ch), imm }
        }
        MInst::BtImm { rn, bit } if dst_dead_after => {
            MInst::BtImm { rn: sub_r(rn, &mut ch), bit }
        }
        MInst::CmpMem { sz, rn, mem } if dst_dead_after => {
            MInst::CmpMem { sz, rn: sub_r(rn, &mut ch), mem: sub_m(mem, &mut ch) }
        }
        MInst::CmpMemRev { sz, mem, rm } if dst_dead_after => {
            MInst::CmpMemRev { sz, mem: sub_m(mem, &mut ch), rm: sub_r(rm, &mut ch) }
        }
        MInst::TestMem { sz, rn, mem } if dst_dead_after => {
            MInst::TestMem { sz, rn: sub_r(rn, &mut ch), mem: sub_m(mem, &mut ch) }
        }
        MInst::CmpMemImm { sz, mem, imm } if dst_dead_after => {
            MInst::CmpMemImm { sz, mem: sub_m(mem, &mut ch), imm }
        }
        MInst::TestMemImm { sz, mem, imm } if dst_dead_after => {
            MInst::TestMemImm { sz, mem: sub_m(mem, &mut ch), imm }
        }
        MInst::Store { op, rs, mem } if dst_dead_after => {
            MInst::Store { op, rs: sub_r(rs, &mut ch), mem: sub_m(mem, &mut ch) }
        }
        MInst::StoreImm { sz, imm, mem } if dst_dead_after => {
            MInst::StoreImm { sz, imm, mem: sub_m(mem, &mut ch) }
        }
        MInst::AluMemImm { sz, op, mem, imm, locked } if dst_dead_after => {
            MInst::AluMemImm { sz, op, mem: sub_m(mem, &mut ch), imm, locked }
        }
        MInst::AluMemReg { sz, op, rs, mem } if dst_dead_after => {
            MInst::AluMemReg { sz, op, rs: sub_r(rs, &mut ch), mem: sub_m(mem, &mut ch) }
        }
        MInst::AluMem { op, sz, rd, rn, mem }
            if (dst_dead_after || rd == dst) && rn != dst =>
        {
            MInst::AluMem { op, sz, rd, rn, mem: sub_m(mem, &mut ch) }
        }
        MInst::ImulMemImm { sz, rd, mem, imm } if dst_dead_after || rd == dst => {
            MInst::ImulMemImm { sz, rd, mem: sub_m(mem, &mut ch), imm }
        }
        MInst::Alu { op, sz, flags, rd, rn, rm }
            if dst_dead_after && rd != dst && rm == dst && rn != dst =>
        {
            ch = true;
            MInst::Alu { op, sz, flags, rd, rn, rm: src }
        }
        MInst::Alu { op, sz, flags, rd, rn, rm }
            if dst_dead_after && rd != dst && op.commutes() && rn == dst && rm != dst && rd == rm =>
        {
            ch = true;
            MInst::Alu { op, sz, flags, rd, rn: src, rm }
        }
        MInst::Alu { op: AluOp::Add, sz: sz @ (Sz::L | Sz::Q), flags: false, rd, rn, rm }
            if (dst_dead_after || rd == dst) && !flags_live_after && (rn == dst || rm == dst) =>
        {
            MInst::Alu {
                op: AluOp::Add,
                sz,
                flags: false,
                rd,
                rn: sub_r(rn, &mut ch),
                rm: sub_r(rm, &mut ch),
            }
        }
        MInst::AluImm { op: AluOp::Imul, sz, flags, rd, rn, imm }
            if (dst_dead_after || rd == dst) && rn == dst =>
        {
            ch = true;
            MInst::AluImm { op: AluOp::Imul, sz, flags, rd, rn: src, imm }
        }
        MInst::AluImm { op: AluOp::Add, sz: sz @ (Sz::L | Sz::Q), flags: false, rd, rn, imm }
            if (dst_dead_after || rd == dst) && !flags_live_after && rn == dst =>
        {
            ch = true;
            MInst::AluImm { op: AluOp::Add, sz, flags: false, rd, rn: src, imm }
        }
        MInst::AluImm { op: AluOp::Sub, sz: sz @ (Sz::L | Sz::Q), flags: false, rd, rn, imm }
            if (dst_dead_after || rd == dst) && !flags_live_after && rn == dst && imm != i32::MIN =>
        {
            ch = true;
            MInst::AluImm { op: AluOp::Sub, sz, flags: false, rd, rn: src, imm }
        }
        MInst::ShiftImm { op: ShOp::Shl, sz: sz @ (Sz::L | Sz::Q), rd, rn, amt }
            if (dst_dead_after || rd == dst)
                && !flags_live_after
                && (1..=3).contains(&amt)
                && rn == dst =>
        {
            ch = true;
            MInst::ShiftImm { op: ShOp::Shl, sz, rd, rn: src, amt }
        }
        MInst::Cmov { sz, cc, rd, rn, rm }
            if dst_dead_after && rd != dst && rm == dst && rn != dst =>
        {
            ch = true;
            MInst::Cmov { sz, cc, rd, rn, rm: src }
        }
        MInst::Rorx { sz, rd, rn, amt } if dst_dead_after || rd == dst => {
            MInst::Rorx { sz, rd, rn: sub_r(rn, &mut ch), amt }
        }
        MInst::Bmi { op, sz, rd, rn, rm } if dst_dead_after || rd == dst => {
            MInst::Bmi { op, sz, rd, rn: sub_r(rn, &mut ch), rm: sub_r(rm, &mut ch) }
        }
        MInst::BmiUn { op, sz, rd, rn } if dst_dead_after || rd == dst => {
            MInst::BmiUn { op, sz, rd, rn: sub_r(rn, &mut ch) }
        }
        MInst::GprToXmm { sz, rd, rn } if dst_dead_after => {
            MInst::GprToXmm { sz, rd, rn: sub_r(rn, &mut ch) }
        }
        MInst::IntToF { isz, fsz, rd, rn } if dst_dead_after => {
            MInst::IntToF { isz, fsz, rd, rn: sub_r(rn, &mut ch) }
        }
        MInst::CallInd { rn, info } if dst_dead_after => {
            MInst::CallInd { rn: sub_r(rn, &mut ch), info }
        }
        MInst::CallIndMem { mem, info } if dst_dead_after => {
            MInst::CallIndMem { mem: sub_m(mem, &mut ch), info }
        }
        MInst::Prefetch { hint, mem } if dst_dead_after => {
            MInst::Prefetch { hint, mem: sub_m(mem, &mut ch) }
        }
        _ => return None,
    };
    ch.then_some(out)
}

/// Post-regalloc backward physical-register liveness over the emitted CFG to
/// identify dead pure definitions (notably evicted rematerializable constants
/// whose uses all became `Loc::Remat`) and fold dead integer spill reloads
/// into memory-operand instructions (`wave7_spill_zero_and_bits.lean` §1).
fn compute_dead_insts(lc: &mut LowerCtx, ec: &mut EmitCtx) {
    ec.dead_inst.clear();
    ec.dead_inst.resize(lc.insts.len(), false);
    if !lc.asm.is_empty() || lc.insts.is_empty() {
        return;
    }
    let forward = &ec.forward;
    if ec.live_blocks.is_empty() && !lc.emit_seq.is_empty() {
        ec.live_blocks.extend(
            lc.emit_seq
                .iter()
                .map(|&li| li as usize)
                .filter(|&li| li == 0 || forward[lc.mblocks[li].id as usize] == lc.mblocks[li].id),
        );
    }
    let live_blocks = &ec.live_blocks;
    dead_integer_compares(lc, forward, &mut ec.dead_inst, live_blocks);
    let mut id_to_li = vec![NONE; lc.num_mblock_ids as usize];
    for &li in live_blocks {
        id_to_li[lc.mblocks[li].id as usize] = li as u32;
    }
    let mut live_in = vec![0u32; lc.mblocks.len()];
    let edits = &ec.ra_out.edits;
    let mut dead_edit = vec![false; edits.len()];
    let mut any_edit_folded = false;
    let mut succs = smallvec::SmallVec::<[u32; 4]>::new();
    // Whether every branch goes to a block later in `live_blocks`, each
    // block listed once. The backward walk then reads the final live-in of
    // every successor, and its first pass is the fixed point: a second one
    // would only confirm it.
    let forward_only = {
        let mut pos_of = vec![u32::MAX; lc.mblocks.len()];
        let mut ok = true;
        for (pos, &li) in live_blocks.iter().enumerate() {
            ok &= std::mem::replace(&mut pos_of[li], pos as u32) == u32::MAX;
        }
        for (pos, &li) in live_blocks.iter().enumerate() {
            let mb = &lc.mblocks[li];
            if !ok {
                break;
            }
            if mb.start == mb.end {
                continue;
            }
            let last = lc.insts[mb.end as usize - 1];
            if is_terminator_inst(last) {
                term_succs(&last, &lc.jt_targets, &mut succs);
                for &s in &succs {
                    let tli = id_to_li[forward[s as usize] as usize];
                    ok &= tli == NONE || pos_of[tli as usize] > pos as u32;
                }
            }
        }
        ok
    };

    for _round in 0..4 {
        live_in.fill(0);
        // Converge physical-register live-in bitmasks across all emitted blocks.
        loop {
            let mut changed = false;
            for (pos, &li) in live_blocks.iter().enumerate().rev() {
                let mb = &lc.mblocks[li];
                if mb.start == mb.end {
                    continue;
                }
                let mut live = 0u32;
                let last = lc.insts[mb.end as usize - 1];
                if is_terminator_inst(last) {
                    term_succs(&last, &lc.jt_targets, &mut succs);
                    for &s in &succs {
                        let tli = id_to_li[forward[s as usize] as usize];
                        if tli != NONE {
                            live |= live_in[tli as usize];
                        }
                    }
                } else if let Some(&next_li) = live_blocks.get(pos + 1) {
                    live |= live_in[next_li];
                }
                let mut ek = edits.partition_point(|e| e.gap < mb.end);
                for i in (mb.start..mb.end).rev() {
                    if !ec.dead_inst[i as usize] {
                        let mut mi = lc.insts[i as usize];
                        if let Some(clob) = mi.clobbers(&lc.call_infos) {
                            for p in clob.iter() {
                                if is_ra_preg(p) {
                                    live &= !(1u32 << p.0);
                                }
                            }
                        }
                        let mut uses_mask = 0u32;
                        let mut defs_mask = 0u32;
                        mi.visit_operands(&lc.call_infos, &mut |r, k| {
                            let p = r.to_preg();
                            if is_ra_preg(p) {
                                if k == OperandKind::Use {
                                    uses_mask |= 1u32 << p.0;
                                } else {
                                    defs_mask |= 1u32 << p.0;
                                }
                            }
                        });
                        live = (live & !defs_mask) | uses_mask;
                    }
                    while ek > 0 && edits[ek - 1].gap == i {
                        ek -= 1;
                        if dead_edit[ek] {
                            continue;
                        }
                        let e = edits[ek];
                        if let Loc::Reg(p) = e.to
                            && is_ra_preg(p)
                        {
                            live &= !(1u32 << p.0);
                        }
                        if let Loc::Reg(p) | Loc::RematBase(_, Some(p)) = e.from
                            && is_ra_preg(p)
                        {
                            live |= 1u32 << p.0;
                        }
                    }
                }
                if live != live_in[li] {
                    live_in[li] = live;
                    changed = true;
                }
            }
            if !changed || forward_only {
                break;
            }
        }
        // Mark dead pure definitions and fold dead spill reloads using converged liveness.
        let mut newly_dead = false;
        let fold_reloads = peepholes();
        for (pos, &li) in live_blocks.iter().enumerate().rev() {
            let mb = &lc.mblocks[li];
            if mb.start == mb.end {
                continue;
            }
            let mut live = 0u32;
            let last = lc.insts[mb.end as usize - 1];
            if is_terminator_inst(last) {
                term_succs(&last, &lc.jt_targets, &mut succs);
                for &s in &succs {
                    let tli = id_to_li[forward[s as usize] as usize];
                    if tli != NONE {
                        live |= live_in[tli as usize];
                    }
                }
            } else if let Some(&next_li) = live_blocks.get(pos + 1) {
                live |= live_in[next_li];
            }
            let mut ek = edits.partition_point(|e| e.gap < mb.end);
            for i in (mb.start..mb.end).rev() {
                let gap_end = ek;
                let mut gap_start = gap_end;
                while gap_start > 0 && edits[gap_start - 1].gap == i {
                    gap_start -= 1;
                }
                if !ec.dead_inst[i as usize] {
                    let live_after = live;
                    let mut mi = lc.insts[i as usize];
                    if let Some(p) = dead_def_reg(mi)
                        && (live_after & (1u32 << p.0)) == 0
                    {
                        ec.dead_inst[i as usize] = true;
                        newly_dead = true;
                    } else {
                        if fold_reloads {
                            let flags_live_after = ec.scratch_bool.get(i as usize).copied().unwrap_or(true);
                            // Wave 15.4: check if the sole flag consumer of `i` in this block uses an
                            // unsigned/equality predicate (`Cc::E | Ne | B | Ae | Be | A`).
                            let unsigned_eq_flags_only = if !flags_live_after {
                                true
                            } else {
                                let mut nx = i + 1;
                                while nx < mb.end && ec.dead_inst[nx as usize] {
                                    nx += 1;
                                }
                                if nx < mb.end {
                                    let is_ueq = |cc: Cc| {
                                        matches!(cc, Cc::E | Cc::Ne | Cc::B | Cc::Ae | Cc::Be | Cc::A)
                                    };
                                    match lc.insts[nx as usize] {
                                        MInst::CondBr { cc, .. } => is_ueq(cc),
                                        MInst::Setcc { cc, .. } | MInst::Cmov { cc, .. } => {
                                            is_ueq(cc)
                                                && !ec.scratch_bool.get(nx as usize).copied().unwrap_or(true)
                                        }
                                        _ => false,
                                    }
                                } else {
                                    false
                                }
                            };
                            let mut folded_this = false;
                            let mut gap_written_regs = 0u32;
                            let mut gap_touched_regs = 0u32;
                            let mut gap_wrote_stack = false;
                            if gap_start < gap_end {
                                let mut written_slots = smallvec::SmallVec::<[u32; 4]>::new();
                                for k in (gap_start..gap_end).rev() {
                                    if dead_edit[k] {
                                        continue;
                                    }
                                    let e = edits[k];
                                    // 1. Fold dead/overwritten integer spill reload (`Loc::Stack(s) -> Loc::Reg(p)`).
                                    if e.class == RegClass::Int
                                        && let (Loc::Stack(s), Loc::Reg(p)) = (e.from, e.to)
                                        && is_ra_preg(p)
                                        && !is_xmm(p)
                                        && (gap_touched_regs & (1u32 << p.0)) == 0
                                        && !written_slots.contains(&s)
                                    {
                                        let p_dead = (live_after & (1u32 << p.0)) == 0;
                                        let folded_opt = if p_dead {
                                            fold_dead_mem_load(
                                                mi,
                                                p,
                                                AMode::Spill(s),
                                                None,
                                                flags_live_after,
                                                unsigned_eq_flags_only,
                                            )
                                            .or_else(|| fold_spill_into_ext(mi, p, s, true))
                                        } else {
                                            fold_spill_into_ext(mi, p, s, false)
                                        };
                                        if let Some(folded) = folded_opt {
                                            lc.insts[i as usize] = folded;
                                            mi = folded;
                                            dead_edit[k] = true;
                                            any_edit_folded = true;
                                            newly_dead = true;
                                            folded_this = true;
                                            break;
                                        }
                                    }
                                    // 2. Wave 13.3 + Wave 15.3: Global-liveness fold of dead `Remat(MovImm)`
                                    //    into `StoreImm`, `CmpImm`, `TestImm`, or `AluImm`.
                                    if e.class == RegClass::Int
                                        && let (Loc::Remat(v), Loc::Reg(p)) = (e.from, e.to)
                                        && is_ra_preg(p)
                                        && !is_xmm(p)
                                        && (gap_touched_regs & (1u32 << p.0)) == 0
                                        && let Some(&di) = ec.remat_def.get(v as usize)
                                        && let Some(MInst::MovImm { sz: msz, value, .. }) = lc.insts.get(di as usize).copied()
                                    {
                                        let p_dead = (live_after & (1u32 << p.0)) == 0;
                                        let folded_opt = if !lc.has_volatile
                                            && p_dead
                                            && let MInst::Store { op, rs, mem } = mi
                                            && rs == Reg::preg(p)
                                            && (amode_preg_mask(mem) & (1u32 << p.0)) == 0
                                            && let Some((sz, imm)) = fold_movimm_to_storeimm(msz, value, op)
                                        {
                                            Some(MInst::StoreImm { sz, imm, mem })
                                        } else {
                                            fold_dead_movimm_into_alu_cmp(mi, p, msz, value, p_dead)
                                        };
                                        if let Some(folded) = folded_opt {
                                            lc.insts[i as usize] = folded;
                                            mi = folded;
                                            dead_edit[k] = true;
                                            any_edit_folded = true;
                                            newly_dead = true;
                                            folded_this = true;
                                            break;
                                        }
                                    }
                                    // 3. Wave 13.4: Global-liveness fold of dead Float/Vec `Edit(Reg(x_src) -> Reg(x_dst))`.
                                    if e.class != RegClass::Int
                                        && let (Loc::Reg(x_src), Loc::Reg(x_dst)) = (e.from, e.to)
                                        && x_src != x_dst
                                        && is_ra_preg(x_src)
                                        && is_ra_preg(x_dst)
                                        && (live_after & (1u32 << x_dst.0)) == 0
                                        && (gap_touched_regs & (1u32 << x_dst.0)) == 0
                                        && (gap_written_regs & (1u32 << x_src.0)) == 0
                                        && let Some(folded) = subst_dead_xmm_consumer(mi, x_dst, x_src, true)
                                    {
                                        lc.insts[i as usize] = folded;
                                        mi = folded;
                                        dead_edit[k] = true;
                                        any_edit_folded = true;
                                        newly_dead = true;
                                        folded_this = true;
                                        break;
                                    }
                                    // 3b. Wave 14.4 + 15.2: Global-liveness fold of dead/overwritten GPR `Edit(Reg(p_src) -> Reg(p_dst))`.
                                    if e.class == RegClass::Int
                                        && let (Loc::Reg(p_src), Loc::Reg(p_dst)) = (e.from, e.to)
                                        && p_src != p_dst
                                        && is_ra_preg(p_src)
                                        && is_ra_preg(p_dst)
                                        && !is_xmm(p_src)
                                        && !is_xmm(p_dst)
                                        && (gap_touched_regs & (1u32 << p_dst.0)) == 0
                                        && (gap_written_regs & (1u32 << p_src.0)) == 0
                                        && let Some(folded) = subst_dead_gpr_consumer(
                                            mi,
                                            p_dst,
                                            p_src,
                                            (live_after & (1u32 << p_dst.0)) == 0,
                                            flags_live_after,
                                        )
                                    {
                                        lc.insts[i as usize] = folded;
                                        mi = folded;
                                        dead_edit[k] = true;
                                        any_edit_folded = true;
                                        newly_dead = true;
                                        folded_this = true;
                                        break;
                                    }
            // Wave 19.3a: Global-liveness fold of dead/overwritten `Remat(VConst)` /
            // `Remat(VConst256)` into `VAluPoolV` / `VexAluPool256` (`wave19` §3 T17–T19).
            if e.class != RegClass::Int
                && let (Loc::Remat(v), Loc::Reg(p)) = (e.from, e.to)
                && is_ra_preg(p)
                && is_xmm(p)
                && !is_upper(p)
                && (gap_touched_regs & (1u32 << p.0)) == 0
                && let Some(&di) = ec.remat_def.get(v as usize)
            {
                let p_dead = (live_after & (1u32 << p.0)) == 0;
                let folded_opt = match lc.insts.get(di as usize).copied() {
                    Some(MInst::VConst { bits, .. }) => fold_dead_vconst_into_valu(mi, p, bits, p_dead),
                    Some(MInst::VConst256 { bits, .. }) => {
                        fold_dead_vconst256_into_vexalu(mi, p, bits, p_dead, &mut lc.consts256)
                    }
                    _ => None,
                };
                if let Some(folded) = folded_opt {
                    lc.insts[i as usize] = folded;
                    mi = folded;
                    dead_edit[k] = true;
                    any_edit_folded = true;
                    newly_dead = true;
                    folded_this = true;
                    break;
                }
            }
            if let Loc::Reg(q) = e.to
                                        && is_ra_preg(q)
                                    {
                                        gap_written_regs |= 1u32 << q.0;
                                        gap_touched_regs |= 1u32 << q.0;
                                    } else if let Loc::Stack(ds) = e.to {
                                        if e.class == RegClass::Vector {
                                            // Vector spills cover up to 8 contiguous 8-byte spill units (ZMM = 64B).
                                            for u in 0..8u32 {
                                                written_slots.push(ds.saturating_add(u));
                                            }
                                        } else {
                                            written_slots.push(ds);
                                        }
                                        gap_wrote_stack = true;
                                    }
                                    if let Loc::Reg(q) | Loc::RematBase(_, Some(q)) = e.from
                                        && is_ra_preg(q)
                                    {
                                        gap_touched_regs |= 1u32 << q.0;
                                    }
                                }
                            }
                            // 4. Wave 13.2-13.4: Fold immediately preceding dead `MInst::Load`,
                            //    `MInst::MovImm`, or `MInst::VMov`/`FMov` across any intervening
                            //    dead insts when intervening live edits do not interfere.
                            if !folded_this && i > mb.start {
                                let mut prev = i - 1;
                                let mut iv_written = gap_written_regs;
                                let mut iv_touched = gap_touched_regs;
                                let mut iv_wrote_stack = gap_wrote_stack;
                                let mut scan_ek = gap_start;
                                while prev > mb.start && ec.dead_inst[prev as usize] {
                                    while scan_ek > 0 && edits[scan_ek - 1].gap == prev {
                                        scan_ek -= 1;
                                        if dead_edit[scan_ek] {
                                            continue;
                                        }
                                        let e = edits[scan_ek];
                                        if let Loc::Reg(q) = e.to
                                            && is_ra_preg(q)
                                        {
                                            iv_written |= 1u32 << q.0;
                                            iv_touched |= 1u32 << q.0;
                                        } else if matches!(e.to, Loc::Stack(_)) {
                                            iv_wrote_stack = true;
                                        }
                                        if let Loc::Reg(q) | Loc::RematBase(_, Some(q)) = e.from
                                            && is_ra_preg(q)
                                        {
                                            iv_touched |= 1u32 << q.0;
                                        }
                                    }
                                    prev -= 1;
                                }
                                if !ec.dead_inst[prev as usize] {
                                    // Wave 15.1a: Backward dead-destination retargeting into pure
                                    // producer `prev` when `mi` is `Mov`/`VMov`/`FMov(r1 -> r2)`
                                    // and `r1` is dead after `i` (`wave15` §2 T5, T7-T10).
                                    let mut retargeted_copy = false;
                                    if let Some((r1, r2, cls)) = match mi {
                                        MInst::Mov { rd, rm } => Some((rm, rd, RegClass::Int)),
                                        MInst::VMov { rd, rn } => Some((rn, rd, RegClass::Vector)),
                                        MInst::FMov { rd, rn } => Some((rn, rd, RegClass::Float)),
                                        _ => None,
                                    } && r1 != r2
                                        && let (Some(p1), Some(p2)) = (r1.as_preg(), r2.as_preg())
                                        && is_ra_preg(p1)
                                        && is_ra_preg(p2)
                                        && (live_after & (1u32 << p1.0)) == 0
                                        && (iv_touched & ((1u32 << p1.0) | (1u32 << p2.0))) == 0
                                        && let Some(new_prev) = retarget_producer_rd(
                                            lc.insts[prev as usize],
                                            p1,
                                            p2,
                                            cls,
                                            ec.scratch_bool.get(prev as usize).copied().unwrap_or(true),
                                        )
                                    {
                                        lc.insts[prev as usize] = new_prev;
                                        ec.dead_inst[i as usize] = true;
                                        newly_dead = true;
                                        retargeted_copy = true;
                                    }
                                    if !retargeted_copy {
                                    match lc.insts[prev as usize] {
                                        // Wave 20.3: Fold dead/overwritten narrow `Load` + `Ext` into a
                                        // single sign/zero-extending `Load` (`wave20` §3 T16–T24).
                                        MInst::Load { op, rd, mem }
                                            if !lc.has_volatile
                                                && !iv_wrote_stack
                                                && let Some(p) = rd.as_preg()
                                                && is_ra_preg(p)
                                                && !is_xmm(p)
                                                && (iv_touched & (1u32 << p.0)) == 0
                                                && (iv_written & amode_preg_mask(mem)) == 0
                                                && let Some(folded) = fold_dead_load_into_ext(
                                                    op,
                                                    rd,
                                                    mem,
                                                    mi,
                                                    (live_after & (1u32 << p.0)) == 0,
                                                ) =>
                                        {
                                            lc.insts[i as usize] = folded;
                                            mi = folded;
                                            ec.dead_inst[prev as usize] = true;
                                            newly_dead = true;
                                        }
                                        MInst::Load { op, rd, mem }
                                            if !lc.has_volatile
                                                && !iv_wrote_stack
                                                && let Some(lsz) = load_op_exact_sz(op)
                                                && let Some(p) = rd.as_preg()
                                                && is_ra_preg(p)
                                                && !is_xmm(p)
                                                && (live_after & (1u32 << p.0)) == 0
                                                && (iv_touched & (1u32 << p.0)) == 0
                                                && (iv_written & amode_preg_mask(mem)) == 0
                                                && let Some(folded) = fold_dead_mem_load(
                                                    mi,
                                                    p,
                                                    mem,
                                                    Some(lsz),
                                                    flags_live_after,
                                                    unsigned_eq_flags_only,
                                                ) =>
                                        {
                                            lc.insts[i as usize] = folded;
                                            mi = folded;
                                            ec.dead_inst[prev as usize] = true;
                                            newly_dead = true;
                                        }
                                        MInst::MovImm { sz: msz, rd, value }
                                            if let Some(p) = rd.as_preg()
                                                && is_ra_preg(p)
                                                && !is_xmm(p)
                                                && (iv_touched & (1u32 << p.0)) == 0
                                                && let Some(folded) = {
                                                    let p_dead = (live_after & (1u32 << p.0)) == 0;
                                                    if !lc.has_volatile
                                                        && p_dead
                                                        && let MInst::Store { op, rs, mem } = mi
                                                        && rd == rs
                                                        && (amode_preg_mask(mem) & (1u32 << p.0)) == 0
                                                        && let Some((sz, imm)) = fold_movimm_to_storeimm(msz, value, op)
                                                    {
                                                        Some(MInst::StoreImm { sz, imm, mem })
                                                    } else {
                                                        fold_dead_movimm_into_alu_cmp(mi, p, msz, value, p_dead)
                                                    }
                                                } =>
                                        {
                                            lc.insts[i as usize] = folded;
                                            mi = folded;
                                            ec.dead_inst[prev as usize] = true;
                                            newly_dead = true;
                                        }
                                        MInst::VMov { rd, rn } | MInst::FMov { rd, rn }
                                            if rd != rn
                                                && let (Some(x_dst), Some(x_src)) = (rd.as_preg(), rn.as_preg())
                                                && is_ra_preg(x_dst)
                                                && is_ra_preg(x_src)
                                                && is_xmm(x_dst)
                                                && is_xmm(x_src)
                                                && (live_after & (1u32 << x_dst.0)) == 0
                                                && (iv_touched & (1u32 << x_dst.0)) == 0
                                                && (iv_written & (1u32 << x_src.0)) == 0
                                                && let Some(folded) = subst_dead_xmm_consumer(
                                                    mi,
                                                    x_dst,
                                                    x_src,
                                                    matches!(lc.insts[prev as usize], MInst::VMov { .. }),
                                                ) =>
                                        {
                                            lc.insts[i as usize] = folded;
                                            mi = folded;
                                            ec.dead_inst[prev as usize] = true;
                                            newly_dead = true;
                                        }
                                        // Wave 19.3a: Immediately preceding dead/overwritten `VConst` / `VConst256`
                                        // folded into `VAluPoolV` / `VexAluPool256` (`wave19` §3 T17–T19).
                                        MInst::VConst { rd, bits }
                                            if let Some(p) = rd.as_preg()
                                                && is_ra_preg(p)
                                                && is_xmm(p)
                                                && !is_upper(p)
                                                && (iv_touched & (1u32 << p.0)) == 0
                                                && let Some(folded) = fold_dead_vconst_into_valu(
                                                    mi,
                                                    p,
                                                    bits,
                                                    (live_after & (1u32 << p.0)) == 0,
                                                ) =>
                                        {
                                            lc.insts[i as usize] = folded;
                                            mi = folded;
                                            ec.dead_inst[prev as usize] = true;
                                            newly_dead = true;
                                        }
                                        MInst::VConst256 { rd, bits }
                                            if let Some(p) = rd.as_preg()
                                                && is_ra_preg(p)
                                                && is_xmm(p)
                                                && !is_upper(p)
                                                && (iv_touched & (1u32 << p.0)) == 0
                                                && let Some(folded) = fold_dead_vconst256_into_vexalu(
                                                    mi,
                                                    p,
                                                    bits,
                                                    (live_after & (1u32 << p.0)) == 0,
                                                    &mut lc.consts256,
                                                ) =>
                                        {
                                            lc.insts[i as usize] = folded;
                                            mi = folded;
                                            ec.dead_inst[prev as usize] = true;
                                            newly_dead = true;
                                        }
                                        // Wave 14.2 + Wave 27.4b: Redundant `Ext(from -> L|Q)` before
                                        // `Shl(Q, amt >= 64 - from.bits())` (`Wave27Isel.w27_4_ext_shl64_simulates`,
                                        // `w27_4_ext_shl64_val_eq`, `w27_4_ext_shl64_cf_eq`).
                                        MInst::Ext { signed: _, from: from @ (Sz::B | Sz::W | Sz::L), to: Sz::L | Sz::Q, rd, rn }
                                            if let MInst::ShiftImm { op: ShOp::Shl, sz: Sz::Q, rd: s_rd, rn: s_rn, amt } = mi
                                                && s_rn == rd
                                                && let (Some(p_rd), Some(p_rn)) = (rd.as_preg(), rn.as_preg())
                                                && is_ra_preg(p_rd)
                                                && is_ra_preg(p_rn)
                                                && !is_xmm(p_rd)
                                                && !is_xmm(p_rn)
                                                && (s_rd == rd || (live_after & (1u32 << p_rd.0)) == 0)
                                                && (iv_touched & (1u32 << p_rd.0)) == 0
                                                && (iv_written & (1u32 << p_rn.0)) == 0
                                                && {
                                                    let k = amt & 63;
                                                    let min_k = (64 - from.bits()) as u8;
                                                    if flags_live_after { k > min_k } else { k >= min_k }
                                                } =>
                                        {
                                            let folded = MInst::ShiftImm { op: ShOp::Shl, sz: Sz::Q, rd: s_rd, rn, amt };
                                            lc.insts[i as usize] = folded;
                                            mi = folded;
                                            ec.dead_inst[prev as usize] = true;
                                            newly_dead = true;
                                        }
                                        // Wave 14.3a: Dead/overwritten `Lea(base + d1)` folded into `[rd + d2]`.
                                        MInst::Lea { sz: Sz::Q, rd, mem: AMode::Base { base, disp: d1 } }
                                            if let (Some(p_rd), Some(p_base)) = (rd.as_preg(), base.as_preg())
                                                && is_ra_preg(p_rd)
                                                && is_ra_preg(p_base)
                                                && !is_xmm(p_rd)
                                                && !is_xmm(p_base)
                                                && (iv_touched & (1u32 << p_rd.0)) == 0
                                                && (iv_written & (1u32 << p_base.0)) == 0
                                                && let Some(folded) = fold_dead_lea_into_mem(
                                                    mi,
                                                    p_rd,
                                                    LeaOrigin::Base(base),
                                                    d1,
                                                    (live_after & (1u32 << p_rd.0)) == 0,
                                                ) =>
                                        {
                                            lc.insts[i as usize] = folded;
                                            mi = folded;
                                            ec.dead_inst[prev as usize] = true;
                                            newly_dead = true;
                                        }
                                        // Wave 14.3b: Dead/overwritten `StackAddr(slot, d1)` folded into `[rd + d2]`.
                                        MInst::StackAddr { rd, slot, off: d1 }
                                            if let Some(p_rd) = rd.as_preg()
                                                && is_ra_preg(p_rd)
                                                && !is_xmm(p_rd)
                                                && (iv_touched & (1u32 << p_rd.0)) == 0
                                                && let Some(folded) = fold_dead_lea_into_mem(
                                                    mi,
                                                    p_rd,
                                                    LeaOrigin::Slot(slot),
                                                    d1,
                                                    (live_after & (1u32 << p_rd.0)) == 0,
                                                ) =>
                                        {
                                            lc.insts[i as usize] = folded;
                                            mi = folded;
                                            ec.dead_inst[prev as usize] = true;
                                            newly_dead = true;
                                        }
                                        // Wave 14.4 + 15.2: Global-liveness dead/overwritten GPR `Mov(p_src -> p_dst)` forwarding.
                                        MInst::Mov { rd, rm }
                                            if rd != rm
                                                && let (Some(p_dst), Some(p_src)) = (rd.as_preg(), rm.as_preg())
                                                && is_ra_preg(p_dst)
                                                && is_ra_preg(p_src)
                                                && !is_xmm(p_dst)
                                                && !is_xmm(p_src)
                                                && (iv_touched & (1u32 << p_dst.0)) == 0
                                                && (iv_written & (1u32 << p_src.0)) == 0
                                                && let Some(folded) = subst_dead_gpr_consumer(
                                                    mi,
                                                    p_dst,
                                                    p_src,
                                                    (live_after & (1u32 << p_dst.0)) == 0,
                                                    flags_live_after,
                                                ) =>
                                        {
                                            lc.insts[i as usize] = folded;
                                            mi = folded;
                                            ec.dead_inst[prev as usize] = true;
                                            newly_dead = true;
                                        }
                                        _ => {}
                                    }
                                    }
                                }
                            }
                        }
                        if !ec.dead_inst[i as usize] {
                            if let Some(clob) = mi.clobbers(&lc.call_infos) {
                                for p in clob.iter() {
                                    if is_ra_preg(p) {
                                        live &= !(1u32 << p.0);
                                    }
                                }
                            }
                            let mut uses_mask = 0u32;
                            let mut defs_mask = 0u32;
                            mi.visit_operands(&lc.call_infos, &mut |r, k| {
                                let p = r.to_preg();
                                if is_ra_preg(p) {
                                    if k == OperandKind::Use {
                                        uses_mask |= 1u32 << p.0;
                                    } else {
                                        defs_mask |= 1u32 << p.0;
                                    }
                                }
                            });
                            live = (live & !defs_mask) | uses_mask;
                        }
                    }
                }
                while ek > gap_start {
                    ek -= 1;
                    if dead_edit[ek] {
                        continue;
                    }
                    let e = edits[ek];
                    // Wave 15.1b: Backward dead-destination retargeting of gap
                    // `Edit(Reg(r1) -> Reg(r2))` into the immediately preceding pure
                    // producer `prev` (`wave15` §2 T5-T10).
                    if fold_reloads
                        && i > mb.start
                        && let (Loc::Reg(r1), Loc::Reg(r2)) = (e.from, e.to)
                        && r1 != r2
                        && is_ra_preg(r1)
                        && is_ra_preg(r2)
                        && is_xmm(r1) == is_xmm(r2)
                        && (live & (1u32 << r1.0)) == 0
                    {
                        let mut iv_touched = 0u32;
                        for k2 in gap_start..ek {
                            if dead_edit[k2] {
                                continue;
                            }
                            let e2 = edits[k2];
                            if let Loc::Reg(q) = e2.to
                                && is_ra_preg(q)
                            {
                                iv_touched |= 1u32 << q.0;
                            }
                            if let Loc::Reg(q) | Loc::RematBase(_, Some(q)) = e2.from
                                && is_ra_preg(q)
                            {
                                iv_touched |= 1u32 << q.0;
                            }
                        }
                        let mut prev = i - 1;
                        let mut scan_ek = gap_start;
                        while prev > mb.start && ec.dead_inst[prev as usize] {
                            while scan_ek > 0 && edits[scan_ek - 1].gap == prev {
                                scan_ek -= 1;
                                if dead_edit[scan_ek] {
                                    continue;
                                }
                                let e2 = edits[scan_ek];
                                if let Loc::Reg(q) = e2.to
                                    && is_ra_preg(q)
                                {
                                    iv_touched |= 1u32 << q.0;
                                }
                                if let Loc::Reg(q) | Loc::RematBase(_, Some(q)) = e2.from
                                    && is_ra_preg(q)
                                {
                                    iv_touched |= 1u32 << q.0;
                                }
                            }
                            prev -= 1;
                        }
                        if !ec.dead_inst[prev as usize]
                            && (iv_touched & ((1u32 << r1.0) | (1u32 << r2.0))) == 0
                            && let Some(new_prev) = retarget_producer_rd(
                                lc.insts[prev as usize],
                                r1,
                                r2,
                                e.class,
                                ec.scratch_bool.get(prev as usize).copied().unwrap_or(true),
                            )
                        {
                            lc.insts[prev as usize] = new_prev;
                            dead_edit[ek] = true;
                            any_edit_folded = true;
                            newly_dead = true;
                            continue;
                        }
                    }
                    if let Loc::Reg(p) = e.to
                        && is_ra_preg(p)
                    {
                        live &= !(1u32 << p.0);
                    }
                    if let Loc::Reg(p) | Loc::RematBase(_, Some(p)) = e.from
                        && is_ra_preg(p)
                    {
                        live |= 1u32 << p.0;
                    }
                }
            }
        }
        if !newly_dead {
            break;
        }
    }
    if any_edit_folded {
        let mut idx = 0usize;
        ec.ra_out.edits.retain(|_| {
            let keep = !dead_edit[idx];
            idx += 1;
            keep
        });
    }
}

/// Reinterpret a raw 32-bit bit pattern as the `i32` immediate carried by
/// `MInst::CmpImm` / `MInst::AluImm` (bit-preserving two's-complement conversion,
/// avoiding unchecked `as i32`).
#[inline]
fn u32_bits_to_imm32(u: u32) -> i32 {
    i32::from_le_bytes(u.to_le_bytes())
}

/// Encode the 32-bit bitmask `1u32 << amt` (`1 <= amt <= 31`) as the `i32`
/// bit pattern expected by `MInst::AluImm { op: And, sz: Sz::L, imm }`
/// (`Wave27Isel.w27_1_mask31_is_i32_min`). `amt == 31` explicitly maps to
/// `i32::MIN` (`0x8000_0000`).
#[inline]
fn shl_mask_imm32(amt: u8) -> Option<i32> {
    if !(1..=31).contains(&amt) {
        return None;
    }
    if amt == 31 {
        Some(i32::MIN)
    } else {
        i32::try_from(1u32 << amt).ok()
    }
}

/// Wave 27.1: exact unsigned increment of a `CmpImm { sz, rn, imm }` immediate
/// (`Wave27Isel.w27_1_uinc_be_iff_b`, `w27_1_uinc_a_iff_ae`,
/// `w27_1_low_width_encoding_equiv_b`, `w27_1_low_width_encoding_equiv_w`,
/// `w27_1_uinc_b_127_equiv`).
/// - `Sz::B`: increments the low 8-bit unsigned immediate (`0..=254 -> 1..=255`),
///   returning `1..=255` via `i32::from` (matching `imm8` encoding and Lean `uIncExact .B`).
/// - `Sz::W`: increments the low 16-bit unsigned immediate (`0..=65534 -> 1..=65535`),
///   returning `1..=65535` via `i32::from` (matching `imm16` encoding and Lean `uIncExact .W`).
/// - `Sz::L`: increments the 32-bit unsigned immediate (`0..=u32::MAX - 1`),
///   preserving the exact 32-bit bit pattern via `u32_bits_to_imm32`.
/// - `Sz::Q`: `imm` is sign-extended from 32 bits, so `i32::MAX` and `-1` are rejected
///   and `imm.checked_add(1)` is exact.
fn u_inc_exact(sz: Sz, imm: i32) -> Option<i32> {
    let bytes = imm.to_le_bytes();
    match sz {
        Sz::B => bytes[0].checked_add(1).map(i32::from),
        Sz::W => u16::from_le_bytes([bytes[0], bytes[1]]).checked_add(1).map(i32::from),
        Sz::L => u32::from_le_bytes(bytes).checked_add(1).map(u32_bits_to_imm32),
        Sz::Q => (imm != -1).then(|| imm.checked_add(1)).flatten(),
    }
}

/// Wave 27.1 post-RA optimization pass on `post_live` blocks:
/// 1. W27.1a: `[CmpImm(k)] + Setcc(B|Be) + ShiftImm(Shl, 1..=31)` ->
///    `[CmpImm(k+1)] + SbbMask(L) + AluImm(And, L, 1 << amt)`
///    (`Wave27Isel.w27_1_carry_mask_shift_simulates`, `w27_1_direct_setb_shl_simulates`).
/// 2. W27.1b: Standalone colliding `CmpImm(k) + Setcc(Be|A)` -> `CmpImm(k+1) + Setcc(B|Ae)`
///    unlocking 4B `sbb; neg/inc` (`Wave27Isel.w27_1_uinc_be_iff_b`, `w27_1_uinc_a_iff_ae`,
///    `w27_1_uinc_be_a_simulates`).
///
/// Also refreshes `ec.scratch_bool` (`flags_after`) on `post_live` blocks skipping `dead_inst`.
fn optimize_setcc_and_flags(
    lc: &mut LowerCtx,
    ec: &mut EmitCtx,
    shrink: Option<&shrink_wrap::ShrinkWrapPlan>,
) {
    let post_live: &[usize] = shrink.map_or(ec.live_blocks.as_slice(), |p| p.post_blocks.as_slice());
    if post_live.is_empty() || !peepholes() {
        return;
    }

    // Refresh `flags_after` on `post_live` blocks skipping `dead_inst` (never mutating
    // `shrink.pre_blocks`, which keep their pre-DCE `flags_after` copy).
    let refresh_block_flags = |insts: &[MInst], dead: &[bool], flags_after: &mut [bool], mb_start: u32, mb_end: u32| {
        let mut live = false;
        for idx in (mb_start as usize..mb_end as usize).rev() {
            flags_after[idx] = live;
            if !dead[idx] {
                let mi = insts[idx];
                live = mi.reads_flags() || (live && mi.keeps_flags());
            }
        }
    };
    for &li in post_live {
        let mb = &lc.mblocks[li];
        refresh_block_flags(&lc.insts, &ec.dead_inst, &mut ec.scratch_bool, mb.start, mb.end);
    }

    // Converge global physical-register `live_in` across all `ec.live_blocks`.
    let forward = &ec.forward;
    let live_blocks = &ec.live_blocks;
    let edits = &ec.ra_out.edits;
    let mut id_to_li = vec![NONE; lc.num_mblock_ids as usize];
    for (li, mb) in lc.mblocks.iter().enumerate() {
        id_to_li[mb.id as usize] = li as u32;
    }
    let mut live_in = vec![0u32; lc.mblocks.len()];
    let mut succs = smallvec::SmallVec::<[u32; 4]>::new();
    let mut pos_of = vec![NONE; lc.mblocks.len()];
    for (pos, &li) in live_blocks.iter().enumerate() {
        pos_of[li] = pos as u32;
    }
    let forward_only = {
        let mut ok = true;
        for (pos, &li) in live_blocks.iter().enumerate() {
            let mb = &lc.mblocks[li];
            if mb.start < mb.end && is_terminator_inst(lc.insts[mb.end as usize - 1]) {
                term_succs(&lc.insts[mb.end as usize - 1], &lc.jt_targets, &mut succs);
                for &s in &succs {
                    let tli = id_to_li[forward[s as usize] as usize];
                    ok &= tli == NONE || pos_of[tli as usize] > pos as u32;
                }
            }
        }
        ok
    };
    loop {
        let mut changed = false;
        for (pos, &li) in live_blocks.iter().enumerate().rev() {
            let mb = &lc.mblocks[li];
            if mb.start == mb.end {
                continue;
            }
            let mut live = 0u32;
            let last = lc.insts[mb.end as usize - 1];
            if is_terminator_inst(last) {
                term_succs(&last, &lc.jt_targets, &mut succs);
                for &s in &succs {
                    let tli = id_to_li[forward[s as usize] as usize];
                    if tli != NONE {
                        live |= live_in[tli as usize];
                    }
                }
            } else if let Some(&next_li) = live_blocks.get(pos + 1) {
                live |= live_in[next_li];
            }
            let mut ek = edits.partition_point(|e| e.gap < mb.end);
            for i in (mb.start..mb.end).rev() {
                if !ec.dead_inst[i as usize] {
                    let mut mi = lc.insts[i as usize];
                    if let Some(clob) = mi.clobbers(&lc.call_infos) {
                        for p in clob.iter() {
                            if is_ra_preg(p) {
                                live &= !(1u32 << p.0);
                            }
                        }
                    }
                    let mut uses_mask = 0u32;
                    let mut defs_mask = 0u32;
                    mi.visit_operands(&lc.call_infos, &mut |r, k| {
                        let p = r.to_preg();
                        if is_ra_preg(p) {
                            if k == OperandKind::Use {
                                uses_mask |= 1u32 << p.0;
                            } else {
                                defs_mask |= 1u32 << p.0;
                            }
                        }
                    });
                    live = (live & !defs_mask) | uses_mask;
                }
                while ek > 0 && edits[ek - 1].gap == i {
                    ek -= 1;
                    let e = edits[ek];
                    if let Loc::Reg(p) = e.to
                        && is_ra_preg(p)
                    {
                        live &= !(1u32 << p.0);
                    }
                    if let Loc::Reg(p) | Loc::RematBase(_, Some(p)) = e.from
                        && is_ra_preg(p)
                    {
                        live |= 1u32 << p.0;
                    }
                }
            }
            if live != live_in[li] {
                live_in[li] = live;
                changed = true;
            }
        }
        if !changed || forward_only {
            break;
        }
    }

    let mut live_after_blk = Vec::new();

    for &li in post_live {
        let mb_start = lc.mblocks[li].start;
        let mb_end = lc.mblocks[li].end;
        if mb_start == mb_end {
            continue;
        }
        let mut live_out = 0u32;
        let last = lc.insts[mb_end as usize - 1];
        if is_terminator_inst(last) {
            term_succs(&last, &lc.jt_targets, &mut succs);
            for &s in &succs {
                let tli = id_to_li[forward[s as usize] as usize];
                if tli != NONE {
                    live_out |= live_in[tli as usize];
                }
            }
        } else if pos_of[li] != NONE
            && let Some(&next_li) = live_blocks.get(pos_of[li] as usize + 1)
        {
            live_out |= live_in[next_li];
        }
        let len = (mb_end - mb_start) as usize;
        live_after_blk.clear();
        live_after_blk.resize(len, 0);
        {
            let mut live = live_out;
            let mut ek = edits.partition_point(|e| e.gap < mb_end);
            for i in (mb_start..mb_end).rev() {
                live_after_blk[(i - mb_start) as usize] = live;
                if !ec.dead_inst[i as usize] {
                    let mut mi = lc.insts[i as usize];
                    if let Some(clob) = mi.clobbers(&lc.call_infos) {
                        for p in clob.iter() {
                            if is_ra_preg(p) {
                                live &= !(1u32 << p.0);
                            }
                        }
                    }
                    let mut uses_mask = 0u32;
                    let mut defs_mask = 0u32;
                    mi.visit_operands(&lc.call_infos, &mut |r, k| {
                        let p = r.to_preg();
                        if is_ra_preg(p) {
                            if k == OperandKind::Use {
                                uses_mask |= 1u32 << p.0;
                            } else {
                                defs_mask |= 1u32 << p.0;
                            }
                        }
                    });
                    live = (live & !defs_mask) | uses_mask;
                }
                while ek > 0 && edits[ek - 1].gap == i {
                    ek -= 1;
                    let e = edits[ek];
                    if let Loc::Reg(p) = e.to
                        && is_ra_preg(p)
                    {
                        live &= !(1u32 << p.0);
                    }
                    if let Loc::Reg(p) | Loc::RematBase(_, Some(p)) = e.from
                        && is_ra_preg(p)
                    {
                        live |= 1u32 << p.0;
                    }
                }
            }
        }

        let has_edits_in = |gap_lo: u32, gap_hi: u32| -> bool {
            let k = edits.partition_point(|e| e.gap < gap_lo);
            k < edits.len() && edits[k].gap <= gap_hi
        };

        // Pass A (W27.1a): Carry-mask shift fusion
        // `[CmpImm(k)] + Setcc(B|Be, rd) + ShiftImm(Shl, L|Q, srd, rd, 1..=31)`
        // -> `[CmpImm(k+1)] + SbbMask(L, srd) + AluImm(And, L, srd, srd, 1 << amt)`.
        let mut blk_changed_a = false;
        for j in mb_start..mb_end {
            if ec.dead_inst[j as usize] {
                continue;
            }
            let MInst::Setcc { cc: cc @ (Cc::B | Cc::Be), rd } = lc.insts[j as usize] else {
                continue;
            };
            if ec.scratch_bool[j as usize] {
                continue;
            }
            let Some(p_rd) = rd.as_preg() else { continue };
            if !is_ra_preg(p_rd) || is_xmm(p_rd) {
                continue;
            }
            // Find the immediately following live instruction `k > j`.
            let mut k = j + 1;
            while k < mb_end && ec.dead_inst[k as usize] {
                k += 1;
            }
            if k >= mb_end || ec.scratch_bool[k as usize] {
                continue;
            }
            let MInst::ShiftImm { op: ShOp::Shl, sz: Sz::L | Sz::Q, rd: s_rd, rn: s_rn, amt } = lc.insts[k as usize] else {
                continue;
            };
            let Some(mask_imm) = shl_mask_imm32(amt) else {
                continue;
            };
            if s_rn != rd {
                continue;
            }
            let Some(p_srd) = s_rd.as_preg() else { continue };
            if !is_ra_preg(p_srd) || is_xmm(p_srd) {
                continue;
            }
            let rd_dead_after_k = (live_after_blk[(k - mb_start) as usize] & (1u32 << p_rd.0)) == 0;
            if s_rd != rd && !rd_dead_after_k {
                continue;
            }
            // No intervening allocator edit between `j` and `k` (matches Lean adjacent sequence).
            if has_edits_in(j + 1, k) {
                continue;
            }
            if cc == Cc::Be {
                // Find the immediately preceding live `CmpImm` (no intervening live inst/edit).
                let mut i = j;
                while i > mb_start {
                    i -= 1;
                    if !ec.dead_inst[i as usize] {
                        break;
                    }
                }
                if i == j || ec.dead_inst[i as usize] || has_edits_in(i + 1, j) {
                    continue;
                }
                let MInst::CmpImm { sz, rn, imm } = lc.insts[i as usize] else {
                    continue;
                };
                let Some(imm_next) = u_inc_exact(sz, imm) else {
                    continue;
                };
                if amt > 6 && sz != Sz::B && imm == 127 {
                    continue;
                }
                lc.insts[i as usize] = MInst::CmpImm { sz, rn, imm: imm_next };
            }
            lc.insts[j as usize] = MInst::SbbMask { sz: Sz::L, rd: s_rd };
            lc.insts[k as usize] = MInst::AluImm {
                op: AluOp::And,
                sz: Sz::L,
                flags: false,
                rd: s_rd,
                rn: s_rd,
                imm: mask_imm,
            };
            blk_changed_a = true;
        }
        if blk_changed_a {
            refresh_block_flags(&lc.insts, &ec.dead_inst, &mut ec.scratch_bool, mb_start, mb_end);
        }

        // Pass B (W27.1b): standalone colliding `CmpImm(k) + Setcc(Be|A)` ->
        // `CmpImm(k+1) + Setcc(B|Ae)` unlocking 4B `sbb; neg/inc`.
        for j in mb_start..mb_end {
            if ec.dead_inst[j as usize] || ec.scratch_bool[j as usize] {
                continue;
            }
            let MInst::Setcc { cc: cc @ (Cc::Be | Cc::A), rd } = lc.insts[j as usize] else {
                continue;
            };
            let mut i = j;
            while i > mb_start {
                i -= 1;
                if !ec.dead_inst[i as usize] {
                    break;
                }
            }
            if i == j || ec.dead_inst[i as usize] || has_edits_in(i + 1, j) {
                continue;
            }
            let MInst::CmpImm { sz, rn, imm } = lc.insts[i as usize] else {
                continue;
            };
            if rn != rd || (sz != Sz::B && imm == 127) {
                continue;
            }
            let Some(imm_next) = u_inc_exact(sz, imm) else {
                continue;
            };
            lc.insts[i as usize] = MInst::CmpImm { sz, rn, imm: imm_next };
            lc.insts[j as usize] = MInst::Setcc { cc: if cc == Cc::Be { Cc::B } else { Cc::Ae }, rd };
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_body(
    em: &mut Emitter<'_>,
    lc: &LowerCtx,
    ra: &RaOutput,
    forward: &[u32],
    label_off: &mut [u32],
    live: &mut Vec<usize>,
    flags_after: &[bool],
    shrink: Option<&shrink_wrap::ShrinkWrapPlan>,
    dead_inst: &[bool],
    dirty_upper_in: &[bool],
) -> R<()> {
    let edits = &ra.edits;
    let wide = em.frame.ymm || em.frame.zmm;
    let track_dirty = em.frame.needs_vzeroupper;
    if live.is_empty() && !lc.emit_seq.is_empty() {
        live.extend(lc.emit_seq.iter().map(|&li| li as usize).filter(|&li| li == 0 || forward[lc.mblocks[li].id as usize] == lc.mblocks[li].id));
    }
    let inst_locs = em.inst_locs;
    let dbg = !inst_locs.is_empty();

    if let Some(plan) = shrink {
        em.in_pre_prologue = true;
        for (ppos, pb) in plan.pre_blocks.iter().enumerate() {
            let mb = &lc.mblocks[pb.orig_li];
            em.bind_block(pb.emit_label, label_off);
            em.last_spill = None;
            em.cold = mb.cold;
            em.cur_src_block = if mb.cold || mb.sunk { NONE } else { mb.ir_block };
            em.dirty_upper = track_dirty && dirty_upper_in.get(mb.id as usize).copied().unwrap_or(false);
            if dbg {
                em.cur_row = 0;
                let loc = inst_locs[mb.start as usize..mb.end as usize].iter().copied().find(|&l| l != 0).unwrap_or(0);
                if !em.code.is_empty() {
                    em.row(loc);
                }
            }
            let next = plan.pre_blocks.get(ppos + 1).map_or(plan.prologue_label, |n| n.emit_label);
            let mut pek = 0usize;
            em.reset_gpr_state();
            for &(orig_i, mi) in &pb.insts {
                em.scratch_busy = false;
                em.xscratch_busy = false;
                if dbg {
                    em.row(inst_locs[orig_i as usize]);
                }
                let flags_live = flags_after[orig_i as usize];
                em.gap_flags_live = mi.reads_flags() || (flags_live && mi.keeps_flags());
                while pek < pb.edits.len() && pb.edits[pek].gap <= orig_i {
                    let e = pb.edits[pek];
                    if track_dirty && edit_uses_ymm(&e, lc, em.remat_def, wide) {
                        em.dirty_upper = true;
                    }
                    em.emit_edit(e.from, e.to, e.class)?;
                    pek += 1;
                }
                em.gap_flags_live = true;
                em.emit_inst(&mi, next, &plan.pre_forward, &lc.jt_targets, flags_live)?;
                em.update_zero_after_inst(&mi);
                if track_dirty {
                    em.dirty_upper = step_dirty_upper(
                        em.dirty_upper,
                        &mi,
                        em.infos,
                        wide,
                        em.frame.avx,
                        em.frame.avx2,
                        em.min_size,
                        em.frame.win64,
                    );
                }
            }
            while pek < pb.edits.len() {
                let e = pb.edits[pek];
                if track_dirty && edit_uses_ymm(&e, lc, em.remat_def, wide) {
                    em.dirty_upper = true;
                }
                em.gap_flags_live = false;
                em.emit_edit(e.from, e.to, e.class)?;
                pek += 1;
            }
        }
        em.in_pre_prologue = false;
        em.bind_block(plan.prologue_label, label_off);
        em.last_spill = None;
        em.prologue();
        em.reset_gpr_state();
        for op in &plan.deferred {
            em.scratch_busy = false;
            em.xscratch_busy = false;
            em.gap_flags_live = false;
            match *op {
                shrink_wrap::DeferredOp::Inst(mi) => {
                    em.emit_inst(&mi, NONE, forward, &lc.jt_targets, false)?;
                    em.update_zero_after_inst(&mi);
                }
                shrink_wrap::DeferredOp::Edit(e) => {
                    em.emit_edit(e.from, e.to, e.class)?;
                }
            }
        }
    } else {
        em.prologue();
        // k2 is not otherwise used by generated code. Set it once before the
        // loop only when no call, opaque assembly or alternate entry can
        // clobber it. Ordinary non-loop kernels and functions with calls
        // keep the scratch-k1 implementation.
        if !lc.loop_parent.is_empty() && !lc.has_calls && !lc.has_landings
            && !lc.insts.iter().any(|i| matches!(i, MInst::Call { .. } | MInst::RawCall { .. } | MInst::CallInd { .. }
                | MInst::Invoke { .. } | MInst::Asm { .. } | MInst::TlsAddr { .. }))
            && let Some(mask) = lc.insts.iter().find_map(|i| match *i {
                MInst::VpermbZeroConst { mask, .. } => Some(mask),
                _ => None,
            })
        {
            em.vpermb_mask = Some(mask);
            em.load_permute_mask(2, mask);
        }
    }

    let post_live: &[usize] = shrink.map_or(live.as_slice(), |p| p.post_blocks.as_slice());
    #[derive(Clone, Copy)]
    struct BlockExitState {
        xscratch_mask: Option<(FSz, bool)>,
        r11_const: Option<u64>,
        zero_regs: u16,
        u8_regs: u16,
        u32_regs: u16,
        /// Bitmask of XMM registers (`0..16`) guaranteed to have bits `[127:64] == 0`
    /// (`wave17_devirt_select_licm_avx_inttof.lean` T14, safe as AVX `vcvtsi2sd` `vvvv`).
    zero_hi64_xmms: u16,
    /// Bitmask of XMM registers (`0..16`) guaranteed to have bits `[511:128] == 0`
    /// on AVX (`wave19_edge_hoist_bzhi_xmm_eq.lean` §3 T20, T23).
    zero_hi128_xmms: u16,
    zero_xmms: u16,
    /// Symmetric full-width vector copy-equivalence bitmask over `xmm0..xmm15`
    /// excluding `frame.xscratch` (`wave19_edge_hoist_bzhi_xmm_eq.lean` §3 T20–T23).
    vec_eq: [u16; 16],
        reg_const: [Option<u64>; 16],
        reg_eq: [u16; 16],
        last_flags: Option<MInst>,
        dirty_upper: bool,
    }
    let num_ids = forward.len().max(lc.num_mblock_ids as usize);
    // Precompute which entry-test blocks are actually inlined by any live
    // `MInst::Jump` (`wave10_continuity_copyeq_and_fold.lean` §1).
    let mut entry_test_used = vec![false; num_ids];
    if let Some(plan) = shrink {
        for (pi, pb) in plan.pre_blocks.iter().enumerate() {
            let next = plan.pre_blocks.get(pi + 1).map_or(plan.prologue_label, |n| n.emit_label);
            if let Some(&(_, MInst::Jump { target })) = pb.insts.last() {
                let t = plan.pre_forward[target as usize];
                if em.entry_test(t, next, &plan.pre_forward).is_some()
                    && let Some(slot) = entry_test_used.get_mut(t as usize)
                {
                    *slot = true;
                }
            }
        }
    }
    for (p, &li) in post_live.iter().enumerate() {
        let mb = &lc.mblocks[li];
        let next = post_live.get(p + 1).map_or(NONE, |&n| lc.mblocks[n].id);
        if let MInst::Jump { target } = lc.insts[mb.end as usize - 1] {
            let t = forward[target as usize];
            if em.entry_test(t, next, forward).is_some()
                && let Some(slot) = entry_test_used.get_mut(t as usize)
            {
                *slot = true;
            }
        }
    }
    // Compute incoming edge counts and sole predecessor per block ID for
    // unique-predecessor state continuity (`wave9_bt_hoist_fallthrough_const.lean` §3).
    let mut pred_count = vec![0u8; num_ids];
    let mut sole_pred = vec![NONE; num_ids];
    let mut out_state: Vec<Option<BlockExitState>> = vec![None; num_ids];
    let bump = |pc: &mut [u8], sp: &mut [u32], id: u32, from: u32, n: u8| {
        if let Some(slot) = pc.get_mut(id as usize) {
            if *slot == 0 && n == 1 {
                sp[id as usize] = from;
            } else {
                sp[id as usize] = NONE;
            }
            *slot = slot.saturating_add(n);
        }
    };
    if let Some(plan) = shrink {
        for pb in &plan.pre_blocks {
            if let Some(&(_, last)) = pb.insts.last() {
                match last {
                    MInst::Jump { target } => bump(&mut pred_count, &mut sole_pred, plan.pre_forward[target as usize], NONE, 2),
                    MInst::CondBr { taken, not_taken, .. } => {
                        bump(&mut pred_count, &mut sole_pred, plan.pre_forward[taken as usize], NONE, 2);
                        bump(&mut pred_count, &mut sole_pred, plan.pre_forward[not_taken as usize], NONE, 2);
                    }
                    MInst::CmpBr3 { lt, eq, gt } => {
                        bump(&mut pred_count, &mut sole_pred, plan.pre_forward[lt as usize], NONE, 2);
                        bump(&mut pred_count, &mut sole_pred, plan.pre_forward[eq as usize], NONE, 2);
                        bump(&mut pred_count, &mut sole_pred, plan.pre_forward[gt as usize], NONE, 2);
                    }
                    MInst::JumpTable { start, len, .. } => {
                        for &t in &lc.jt_targets[start as usize..(start + len) as usize] {
                            bump(&mut pred_count, &mut sole_pred, plan.pre_forward[t as usize], NONE, 2);
                        }
                    }
                    MInst::Invoke { normal, pad, .. } => {
                        bump(&mut pred_count, &mut sole_pred, plan.pre_forward[normal as usize], NONE, 2);
                        bump(&mut pred_count, &mut sole_pred, plan.pre_forward[pad as usize], NONE, 2);
                    }
                    _ => {}
                }
            }
        }
    }
    for (p, &li) in post_live.iter().enumerate() {
        let mb = &lc.mblocks[li];
        let last = lc.insts[mb.end as usize - 1];
        let extra = if entry_test_used.get(mb.id as usize).copied().unwrap_or(false) { 2u8 } else { 1u8 };
        match last {
            MInst::Jump { target } => bump(&mut pred_count, &mut sole_pred, forward[target as usize], mb.id, extra),
            MInst::CondBr { taken, not_taken, .. } => {
                let t = forward[taken as usize];
                let e = forward[not_taken as usize];
                bump(&mut pred_count, &mut sole_pred, t, mb.id, extra);
                if e != t {
                    bump(&mut pred_count, &mut sole_pred, e, mb.id, extra);
                }
            }
            MInst::CmpBr3 { lt, eq, gt } => {
                bump(&mut pred_count, &mut sole_pred, forward[lt as usize], NONE, 2);
                bump(&mut pred_count, &mut sole_pred, forward[eq as usize], NONE, 2);
                bump(&mut pred_count, &mut sole_pred, forward[gt as usize], NONE, 2);
            }
            MInst::JumpTable { start, len, .. } => {
                for &t in &lc.jt_targets[start as usize..(start + len) as usize] {
                    bump(&mut pred_count, &mut sole_pred, forward[t as usize], NONE, 2);
                }
            }
            MInst::Invoke { normal, pad, .. } => {
                bump(&mut pred_count, &mut sole_pred, forward[normal as usize], NONE, 2);
                bump(&mut pred_count, &mut sole_pred, forward[pad as usize], NONE, 2);
            }
            MInst::Ret { .. }
            | MInst::TailCall { .. }
            | MInst::TailCallInd { .. }
            | MInst::TailCallIndMem { .. }
            | MInst::Trap { .. } => {}
            _ => {
                if let Some(&nli) = post_live.get(p + 1) {
                    bump(&mut pred_count, &mut sole_pred, lc.mblocks[nli].id, mb.id, extra);
                }
            }
        }
    }
    // Wave 11.3: When shrink-wrapping emits `plan.deferred` directly before
    // `post_live[0]` and no other edge targets `post_live[0]`, preserve
    // `plan.deferred`'s GPR state into `post_live[0]`
    // (`wave11_edit_fwd_memconst_and_bitmut.lean` §3, Theorems 11-14).
    let deferred_enters_first = shrink.is_some()
        && post_live
            .first()
            .is_some_and(|&first_li| pred_count.get(lc.mblocks[first_li].id as usize).copied().unwrap_or(1) == 0);
    if let Some(&first_li) = post_live.first() {
        bump(&mut pred_count, &mut sole_pred, lc.mblocks[first_li].id, NONE, 2);
    }
    // Wave 17.3: Cross-block `zero_xmms` / `zero_hi64_xmms` meet dataflow for AVX
    // `IntToF`/`U64ToF` (`wave17_devirt_select_licm_avx_inttof.lean` T13–T20).
    let (zero_xmms_in, zero_hi64_in) = if em.frame.avx && peepholes() {
        compute_zero_xmms_in(
            lc,
            edits,
            em.remat_def,
            em.frame.xscratch,
            post_live,
            forward,
            shrink,
            num_ids,
        )
    } else {
        (Vec::new(), Vec::new())
    };
    let mut seen_loop = vec![false; lc.loop_parent.len()];
    let mut prev_fallthrough_ir_block = NONE;
    let mut prev_shared_tail = false;
    for (pos, &li) in post_live.iter().enumerate() {
        let mb = &lc.mblocks[li];
        let mut ek = edits.partition_point(|e| e.gap < mb.start);
        em.cold = mb.cold;
        em.cur_src_block = if mb.cold || mb.sunk { NONE } else { mb.ir_block };
        let (last, body) = lc.insts[mb.start as usize..mb.end as usize].split_last().unwrap();
        let bare_exit = matches!(last, MInst::Trap { .. } | MInst::Ret { .. })
            && edits.get(ek).is_none_or(|e| e.gap >= mb.end) && body.iter().all(elided_copy);
        // A block that only traps: one per function. Later ones are the
        // first one, when nothing falls through to them.
        if bare_exit && matches!(last, MInst::Trap { code, .. } if *code < forge_ir::TRAP_BRK_IMM)
        {
            if em.trap_at == NONE {
                em.trap_at = em.code.len() as u32;
            } else if em.no_fallthrough() {
                label_off[mb.id as usize] = em.trap_at;
                em.bound[mb.id as usize] = em.trap_at;
                continue;
            }
        }
        // A block that only returns, when nothing falls through to it, aliases
        // the matching entry of the dual-entry shared epilogue (`epilogue_vzero_at`
        // for dirty returns, `epilogue_at` for clean returns).
        if bare_exit
            && let MInst::Ret { info } = *last
            && em.no_fallthrough()
        {
            let emit_vzero = track_dirty
                && dirty_upper_in.get(mb.id as usize).copied().unwrap_or(false)
                && !lc.call_infos[info as usize].keeps_ymm;
            let target = if emit_vzero { em.epilogue_vzero_at } else { em.epilogue_at };
            if target != NONE {
                label_off[mb.id as usize] = target;
                em.bound[mb.id as usize] = target;
                continue;
            }
        }
        let falls_in = !em.no_fallthrough();
        em.label_falls_in[mb.id as usize] = falls_in;
        let block_start = em.bind_block(mb.id, label_off);
        em.last_spill = None;
        em.dirty_upper = track_dirty && dirty_upper_in.get(mb.id as usize).copied().unwrap_or(false);
        if !mb.cold && !mb.sunk && mb.ir_block != NONE && !seen_loop.is_empty() {
            let mut l = lc.loop_of.get(mb.ir_block as usize).copied().unwrap_or(NONE);
            while l != NONE {
                if !seen_loop[l as usize] && (!falls_in || (!prev_shared_tail && !block_in_loop(lc, prev_fallthrough_ir_block, l))) {
                    em.loop_header_of[mb.id as usize] = l;
                }
                l = lc.loop_parent.get(l as usize).copied().unwrap_or(NONE);
            }
        }
        // A line-table row where the block starts, whatever the row before
        // it is: the first location of its instructions. (The prologue
        // keeps the function's line.)
        if dbg {
            em.cur_row = 0;
            // The entry block starts with `lower_params` and debug-variable prelude
            // stores at loc == 0; keep them on the function's own line so
            // `prologue_end` lands on the first body statement after argument spills.
            if li != 0 {
                let loc = inst_locs[mb.start as usize..mb.end as usize].iter().copied().find(|&l| l != 0).unwrap_or(0);
                if !em.code.is_empty() {
                    em.row(loc);
                }
            }
        }
        let next = post_live.get(pos + 1).map_or(NONE, |&n| lc.mblocks[n].id);
        em.compress_mask = None;
        let restored = if pos == 0 && peepholes() && deferred_enters_first {
            true
        } else if pos > 0
            && peepholes()
            && pred_count.get(mb.id as usize).copied().unwrap_or(2) == 1
            && let Some(&sp) = sole_pred.get(mb.id as usize)
            && sp != NONE
            && let Some(st) = out_state.get(sp as usize).and_then(|s| *s)
            && (!track_dirty || st.dirty_upper == em.dirty_upper)
        {
            em.xscratch_mask = st.xscratch_mask;
            em.r11_const = st.r11_const;
            em.zero_regs = st.zero_regs;
            em.u8_regs = st.u8_regs;
            em.u32_regs = st.u32_regs;
            em.zero_hi64_xmms = st.zero_hi64_xmms;
            em.zero_hi128_xmms = st.zero_hi128_xmms;
            em.zero_xmms = st.zero_xmms;
            em.vec_eq = st.vec_eq;
            em.reg_const = st.reg_const;
            em.reg_eq = st.reg_eq;
            em.last_flags = st.last_flags;
            true
        } else {
            false
        };
        if !restored {
            em.reset_gpr_state();
            if let Some(&z) = zero_xmms_in.get(mb.id as usize) {
                em.zero_xmms = z;
            }
            if let Some(&zh) = zero_hi64_in.get(mb.id as usize) {
                em.zero_hi64_xmms = zh;
            }
        } else if let Some(&zh) = zero_hi64_in.get(mb.id as usize) {
            em.zero_hi64_xmms = zh | em.zero_xmms;
        }
        let r11_free = !lc.asm_regs.contains(R11);
        let mut pending_setcc_zero = smallvec::SmallVec::<[u32; 4]>::new();
        em.setcc_zeroed = false;
        for i in mb.start..mb.end {
            em.scratch_busy = false;
            em.xscratch_busy = false;
            // A line-table row where the source location changes.
            if dbg {
                em.row(inst_locs[i as usize]);
            }
            while ek < edits.len() && edits[ek].gap < i {
                ek += 1;
            }
            let is_dead = dead_inst.get(i as usize).copied().unwrap_or(false);
            let mi = lc.insts[i as usize];
            let flags_live = flags_after[i as usize];
            em.gap_flags_live = if is_dead {
                flags_live
            } else {
                mi.reads_flags() || (flags_live && mi.keeps_flags())
            };
            while ek < edits.len() && edits[ek].gap == i {
                let e = edits[ek];
                if track_dirty && edit_uses_ymm(&e, lc, em.remat_def, wide) {
                    em.dirty_upper = true;
                }
                if matches!(e.from, Loc::Remat(_)) && matches!(e.to, Loc::Stack(_))
                    && !lc.asm_regs.contains(xmm(em.frame.xscratch))
                    && let Some(n) = em.zero_spills(&edits[ek..])
                {
                    ek += n;
                    continue;
                }
                // Only clear `r11_const` when the edit may clobber `r11` (preserves
                // `r11_const` across `Remat(imm) -> Stack` and plain GPR/XMM moves).
                let fscratch = e.class != RegClass::Int;
                let may_clobber_r11 = (!fscratch && (e.to == Loc::Scratch || e.from == Loc::Scratch))
                    || e.to == Loc::Reg(R11)
                    || matches!(e.from, Loc::RematBase(..))
                    || (matches!(e.from, Loc::Stack(_)) && matches!(e.to, Loc::Stack(_)) && em.xscratch_busy);
                if may_clobber_r11 {
                    em.r11_const = None;
                }
                em.emit_edit(e.from, e.to, e.class)?;
                ek += 1;
            }
            em.gap_flags_live = true;
            if is_dead {
                continue;
            }
            if let Some(zpos) = pending_setcc_zero.iter().position(|&idx| idx == i) {
                pending_setcc_zero.swap_remove(zpos);
                em.setcc_zeroed = true;
            }
            let dup_cmp = peepholes() && em.matches_last_flags(&mi);
            let mut zeroed_next_d: Option<u8> = None;
            // Pre-existing single-step adjacent `setcc_zero_first` (unchanged from `main`,
            // strictly adjacent `i + 1`, non-dead, edit-free).
            if !dup_cmp
                && i + 1 < mb.end
                && !dead_inst.get(i as usize + 1).copied().unwrap_or(false)
                && edits.get(ek).is_none_or(|e| e.gap != i + 1)
                && let Some(d) = setcc_zero_first(mi, lc.insts[i as usize + 1], flags_after[i as usize + 1], &lc.call_infos)
                && (em.u8_regs & (1u16 << d)) == 0
            {
                em.grp1_rr(6, Sz::L, d, d);
                em.setcc_zeroed = true;
                em.r11_const = None;
                em.clear_gpr_known(d);
                em.clear_gpr_known(R11H);
                em.last_flags = None;
                zeroed_next_d = Some(d);
            }
            // Wave 27.3: Generalized multi-step `setcc` zero-first hoisting before any
            // full-flag-overwriting instruction (`is_full_flag_setter`),
            // restricted strictly to single-instruction hardware `Setcc` predicates (`is_single_hw_cc`,
            // excluding compound float `Cc::FEq | Cc::FNe`) and rejecting partial flag setters such as
            // `Bt`/`BtImm` (`Wave27Isel.w27_3_guarded_setcc_hoist_simulates`,
            // `w27_3_guarded_two_setcc_hoist_simulates`). A live-flag `MovImm(0)`/`Remat(0)`
            // is not hoisted: recording the zero in the constant cache before the
            // intervening instructions changes how they encode (e.g. `StoreImm(0)` no
            // longer materializes R11), which the proof does not model (review P1).
            if !dup_cmp && peepholes() && i + 1 < mb.end && is_full_flag_setter(mi) {
                let mut touched_gprs: u16 = (1u16 << RSPH) | (1u16 << R11H);
                if let Some(d0) = zeroed_next_d {
                    touched_gprs |= 1u16 << d0;
                }
                let mut tmp = mi;
                tmp.visit_operands(&lc.call_infos, &mut |r, _| {
                    let p = r.to_preg();
                    if !is_xmm(p) && !is_upper(p) && !is_k(p) {
                        touched_gprs |= 1u16 << hw(p);
                    }
                });
                if let Some(clob) = mi.clobbers(&lc.call_infos) {
                    for p in clob.iter() {
                        if !is_xmm(p) && !is_upper(p) && !is_k(p) {
                            touched_gprs |= 1u16 << hw(p);
                        }
                    }
                }
                let mut setcc_cands = smallvec::SmallVec::<[(u32, u8); 4]>::new();
                let mut scan_ek = ek;
                let max_k = mb.end.min(i + 9);
                for k in (i + 1)..max_k {
                    while scan_ek < edits.len() && edits[scan_ek].gap < k {
                        scan_ek += 1;
                    }
                    let k_dead = dead_inst.get(k as usize).copied().unwrap_or(false);
                    let mi_k = lc.insts[k as usize];
                    let k_gap_fl = if k_dead {
                        flags_after[k as usize]
                    } else {
                        mi_k.reads_flags() || (flags_after[k as usize] && mi_k.keeps_flags())
                    };
                    if !k_gap_fl {
                        break;
                    }
                    while scan_ek < edits.len() && edits[scan_ek].gap == k {
                        let e = edits[scan_ek];
                        if let Loc::Reg(r) | Loc::RematBase(_, Some(r)) = e.from
                            && !is_xmm(r)
                            && !is_upper(r)
                            && !is_k(r)
                        {
                            touched_gprs |= 1u16 << hw(r);
                        }
                        if let Loc::Reg(r) = e.to
                            && !is_xmm(r)
                            && !is_upper(r)
                            && !is_k(r)
                        {
                            touched_gprs |= 1u16 << hw(r);
                        }
                        scan_ek += 1;
                    }
                    if k_dead {
                        continue;
                    }
                    match mi_k {
                        MInst::Setcc { cc, rd } if is_single_hw_cc(cc) && !(k == i + 1 && zeroed_next_d.is_some()) => {
                            let d = hw(rd.to_preg());
                            // `d` must carry no emitter-cache fact (constant, zero/u8/u32
                            // range, register equality): the hoisted `xor` then changes no
                            // cached state the intervening instructions encode from, so they
                            // emit exactly as before (review P1/P2: clearing a cached `d`
                            // or R11 made them rematerialize R11 or push/pop through memory).
                            if (touched_gprs & (1u16 << d)) == 0
                                && ((em.u8_regs | em.u32_regs | em.zero_regs) & (1u16 << d)) == 0
                                && em.reg_const[d as usize].is_none()
                                && em.reg_eq[d as usize] == 0
                                && setcc_cands.len() < 4
                            {
                                setcc_cands.push((k, d));
                                touched_gprs |= 1u16 << d;
                            }
                        }
                        _ => {}
                    }
                    if !is_flag_preserving_hoist_mid(mi_k)
                        || !flags_after[k as usize]
                        || matches!(mi_k, MInst::LeaIndex { index, .. } if hw(index.to_preg()) == RSPH)
                    {
                        break;
                    }
                    let mut tmp_k = mi_k;
                    tmp_k.visit_operands(&lc.call_infos, &mut |r, _| {
                        let p = r.to_preg();
                        if !is_xmm(p) && !is_upper(p) && !is_k(p) {
                            touched_gprs |= 1u16 << hw(p);
                        }
                    });
                }
                for (k, d) in setcc_cands {
                    // `d` has no cached facts (checked above), so nothing to clear but
                    // the flags the `xor` clobbers; R11's cache is left untouched.
                    em.grp1_rr(6, Sz::L, d, d);
                    em.last_flags = None;
                    pending_setcc_zero.push(k);
                }
            }
            if r11_free && let MInst::StoreImm { sz, imm, mem } = mi {
                // Hoist an imminent `MovImm(z, 0)` across consecutive `StoreImm(0)`
                // instructions when flags are dead and no zero reg is cached yet
                // (`wave8_narrow_forward_and_bits.lean` §4): turns `movq $0, [m]; xor z, z`
                // into `xor z, z; mov [m], z` (-4B, 0 extra uOps).
                if peepholes()
                    && imm == 0
                    && matches!(sz, Sz::Q | Sz::L)
                    && !flags_live
                    && em.zero_regs == 0
                    && em.r11_const != Some(0)
                {
                    let mut scan_ek = ek;
                    let limit = mb.end.min(i + 5);
                    let mut cand_zh: Option<u8> = None;
                    let mut stop_j = i;
                    for j in i + 1..limit {
                        while scan_ek < edits.len() && edits[scan_ek].gap < j {
                            scan_ek += 1;
                        }
                        if scan_ek < edits.len() && edits[scan_ek].gap == j {
                            let mut touched_gprs = 0u16;
                            while scan_ek < edits.len() && edits[scan_ek].gap == j {
                                let e = edits[scan_ek];
                                if e.class == RegClass::Int
                                    && let (Loc::Remat(v), Loc::Reg(p)) = (e.from, e.to)
                                    && !is_xmm(p)
                                {
                                    let zh = hw(p);
                                    if zh != RSPH
                                        && zh != R11H
                                        && (touched_gprs & (1u16 << zh)) == 0
                                        && let Some(&di) = em.remat_def.get(v as usize)
                                        && let Some(MInst::MovImm { sz: msz, value: mv, .. }) =
                                            lc.insts.get(di as usize)
                                    {
                                        let v0 = if *msz == Sz::L { mv & 0xffff_ffff } else { *mv };
                                        if v0 == 0 {
                                            cand_zh = Some(zh);
                                            stop_j = j;
                                            break;
                                        }
                                    }
                                }
                                if let Loc::Reg(r) | Loc::RematBase(_, Some(r)) = e.from
                                    && !is_xmm(r)
                                {
                                    touched_gprs |= 1u16 << hw(r);
                                }
                                if let Loc::Reg(r) = e.to
                                    && !is_xmm(r)
                                {
                                    touched_gprs |= 1u16 << hw(r);
                                }
                                scan_ek += 1;
                            }
                            break;
                        }
                        if dead_inst.get(j as usize).copied().unwrap_or(false) {
                            continue;
                        }
                        match lc.insts[j as usize] {
                            MInst::StoreImm { imm: 0, .. } => {}
                            MInst::MovImm { sz: msz, rd: zrd, value: mv } => {
                                let v = if msz == Sz::L { mv & 0xffff_ffff } else { mv };
                                if v == 0 {
                                    let zh = hw(zrd.to_preg());
                                    if zh != RSPH && zh != R11H {
                                        cand_zh = Some(zh);
                                        stop_j = j;
                                    }
                                }
                                break;
                            }
                            _ => break,
                        }
                    }
                    if let Some(zh) = cand_zh {
                        let mut addr_safe = true;
                        for t in i..stop_j {
                            if t > i && dead_inst.get(t as usize).copied().unwrap_or(false) {
                                continue;
                            }
                            if let MInst::StoreImm { mem: sm, .. } = lc.insts[t as usize] {
                                let am = em.amode(sm);
                                if am.base == zh || am.index == zh {
                                    addr_safe = false;
                                    break;
                                }
                            }
                        }
                        if addr_safe {
                            em.grp1_rr(6, Sz::L, zh, zh);
                            em.set_gpr_const(zh, 0);
                        }
                    }
                }
                em.emit_store_imm_cached(sz, imm, mem, flags_live, &lc.insts, dead_inst, edits, ek, i, mb.end);
                if let Some(v) = em.r11_const {
                    em.set_gpr_const(R11H, v);
                }
            } else {
                em.carry_live = if flags_live
                    && peepholes()
                    && matches!(mi, MInst::AluImm { op: AluOp::Add | AluOp::Sub, flags: true, imm: 1 | -1 | 128, .. })
                {
                    carry_live_after(&lc.insts, dead_inst, i as usize + 1, mb.end as usize)
                } else {
                    true
                };
                em.emit_inst(&mi, next, forward, &lc.jt_targets, flags_live)?;
                em.carry_live = true;
                if !r11_preserving(&mi) {
                    em.r11_const = None;
                }
                em.update_zero_after_inst(&mi);
            }
            if track_dirty {
                em.dirty_upper = step_dirty_upper(
                    em.dirty_upper,
                    &mi,
                    em.infos,
                    wide,
                    em.frame.avx,
                    em.frame.avx2,
                    em.min_size,
                    em.frame.win64,
                );
            }
            if em.frame.win64 && matches!(mi, MInst::Call { .. } | MInst::CallInd { .. } | MInst::CallIndMem { .. }) {
                // The Windows unwinder classifies a caller by its return PC.
                // Keep a byte before an epilogue or a block boundary. These
                // instructions always emit body code, even without RA edits.
                let body_follows = i + 1 < mb.end && matches!(lc.insts[i as usize + 1],
                    MInst::Load { .. } | MInst::Store { .. } | MInst::StoreImm { .. }
                    | MInst::Cmp { .. } | MInst::CmpImm { .. } | MInst::CmpMem { .. } | MInst::CmpMemRev { .. } | MInst::CmpMemImm { .. }
                    | MInst::Test { .. } | MInst::TestImm { .. } | MInst::TestMem { .. } | MInst::TestMemImm { .. }
                    | MInst::Call { .. } | MInst::CallInd { .. } | MInst::CallIndMem { .. });
                if !body_follows { em.b(0x90); }
            }
        }
        if em.code.len() as u32 > block_start {
            prev_fallthrough_ir_block = mb.ir_block;
            prev_shared_tail = mb.shared_tail;
            if !mb.cold && !mb.sunk && mb.ir_block != NONE && !seen_loop.is_empty() {
                let mut l = lc.loop_of.get(mb.ir_block as usize).copied().unwrap_or(NONE);
                while l != NONE {
                    seen_loop[l as usize] = true;
                    l = lc.loop_parent.get(l as usize).copied().unwrap_or(NONE);
                }
            }
        }
        if !entry_test_used.get(mb.id as usize).copied().unwrap_or(false)
            && (matches!(last, MInst::CondBr { .. } | MInst::Jump { .. }) || !is_terminator_inst(*last))
        {
            let jump_inlined_test = matches!(*last, MInst::Jump { target } if em.entry_test(forward[target as usize], next, forward).is_some());
            if !jump_inlined_test && let Some(slot) = out_state.get_mut(mb.id as usize) {
                *slot = Some(BlockExitState {
                    xscratch_mask: em.xscratch_mask,
                    r11_const: em.r11_const,
                    zero_regs: em.zero_regs,
                    u8_regs: em.u8_regs,
                    u32_regs: em.u32_regs,
                    zero_hi64_xmms: em.zero_hi64_xmms,
                    zero_hi128_xmms: em.zero_hi128_xmms,
                    zero_xmms: em.zero_xmms,
                    vec_eq: em.vec_eq,
                    reg_const: em.reg_const,
                    reg_eq: em.reg_eq,
                    last_flags: em.last_flags,
                    dirty_upper: em.dirty_upper,
                });
            }
        }
    }
    em.in_pre_prologue = false;
    em.emit_u64tof_stubs(dbg);
    em.emit_fminmax_stubs(dbg);
    em.emit_ftoint_stubs(dbg);
    Ok(())
}

/// True when an RA edit in a `wide` (`ymm`/`zmm`) function executes an `L=1`
/// or 512-bit vector instruction that leaves upper AVX state dirty.
fn edit_uses_ymm(e: &forge_codegen::Edit, lc: &LowerCtx, remat_def: &[u32], wide: bool) -> bool {
    if !wide || e.class != RegClass::Vector {
        return false;
    }
    match (e.from, e.to) {
        (Loc::Reg(a), Loc::Reg(b)) => a != b,
        (Loc::Remat(v), Loc::Reg(_)) => {
            let di = remat_def.get(v as usize).copied().unwrap_or(NONE);
            di != NONE
                && match lc.insts.get(di as usize) {
                    Some(MInst::VConst256 { bits, .. }) => *bits != [0, 0, 0, 0],
                    Some(MInst::VConst512 { .. }) => true,
                    _ => false,
                }
        }
        _ => true,
    }
}

/// Cross-block forward meet dataflow computing, for each block ID, the bitmask
/// of XMM registers (`0..16`) guaranteed to hold all-zero bits on EVERY path
/// entering that block (`wave17_devirt_select_licm_avx_inttof.lean` T13–T20).
/// Only runs when AVX peepholes are active and the function contains an
/// `IntToF` or `U64ToF` instruction.
#[allow(clippy::too_many_arguments)]
fn compute_zero_xmms_in(
    lc: &LowerCtx,
    edits: &[forge_codegen::Edit],
    remat_def: &[u32],
    xscratch: u8,
    post_live: &[usize],
    forward: &[u32],
    shrink: Option<&shrink_wrap::ShrinkWrapPlan>,
    num_ids: usize,
) -> (Vec<u16>, Vec<u16>) {
    let has_int_to_f = post_live.iter().any(|&li| {
        let mb = &lc.mblocks[li];
        lc.insts[mb.start as usize..mb.end as usize]
            .iter()
            .any(|m| matches!(m, MInst::IntToF { .. } | MInst::U64ToF { .. }))
    });
    if !has_int_to_f {
        return (Vec::new(), Vec::new());
    }
    let is_zero_const_inst = |mi: &MInst| match *mi {
        MInst::FConst { bits, .. } => bits == 0,
        MInst::VConst { bits, .. } => bits == [0, 0],
        MInst::VConst256 { bits, .. } => bits == [0, 0, 0, 0],
        MInst::VConst512 { idx, .. } => lc.consts512[idx as usize] == [0; 8],
        _ => false,
    };
    let is_hi64_zero_const_inst = |mi: &MInst| {
        is_zero_const_inst(mi)
            || matches!(
                *mi,
                MInst::FConst { sz: FSz::S | FSz::D, .. } | MInst::Load { op: LoadOp::F32 | LoadOp::F64, .. }
            )
    };
    let mut gen_z = vec![0u16; num_ids];
    let mut gen_hi64 = vec![0u16; num_ids];
    let mut kill = vec![0xFFFFu16; num_ids];
    let mut preds: Vec<Vec<u32>> = vec![Vec::new(); num_ids];
    let mut pinned_zero = vec![false; num_ids];

    let apply_edit = |e: &forge_codegen::Edit, g: &mut u16, gh: &mut u16, k: &mut u16| {
        if e.class == RegClass::Int {
            return;
        }
        if let Loc::Reg(to_p) = e.to
            && is_xmm(to_p)
            && !is_upper(to_p)
        {
            let bit = 1u16 << hw(to_p);
            match e.from {
                Loc::Reg(from_p) if from_p == to_p => {}
                Loc::Reg(from_p) if is_xmm(from_p) && !is_upper(from_p) => {
                    let sbit = 1u16 << hw(from_p);
                    *k |= bit;
                    if (*g & sbit) != 0 {
                        *g |= bit;
                    } else {
                        *g &= !bit;
                    }
                    if (*gh & sbit) != 0 {
                        *gh |= bit;
                    } else {
                        *gh &= !bit;
                    }
                }
                Loc::Remat(v) => {
                    let di = remat_def.get(v as usize).copied().unwrap_or(NONE);
                    *k |= bit;
                    if di != NONE && lc.insts.get(di as usize).is_some_and(is_zero_const_inst) {
                        *g |= bit;
                        *gh |= bit;
                    } else if di != NONE && lc.insts.get(di as usize).is_some_and(is_hi64_zero_const_inst) {
                        *g &= !bit;
                        *gh |= bit;
                    } else {
                        *g &= !bit;
                        *gh &= !bit;
                    }
                }
                _ => {
                    *k |= bit;
                    *g &= !bit;
                    *gh &= !bit;
                }
            }
        }
    };

    for &li in post_live {
        let mb = &lc.mblocks[li];
        let id = mb.id as usize;
        let mut g = 0u16;
        let mut gh = 0u16;
        let mut k = 1u16 << xscratch;
        let mut ek = edits.partition_point(|e| e.gap < mb.start);
        for i in mb.start..mb.end {
            while ek < edits.len() && edits[ek].gap == i {
                apply_edit(&edits[ek], &mut g, &mut gh, &mut k);
                ek += 1;
            }
            let mi = lc.insts[i as usize];
            match mi {
                MInst::Call { .. }
                | MInst::CallInd { .. }
                | MInst::CallIndMem { .. }
                | MInst::Invoke { .. }
                | MInst::TailCall { .. }
                | MInst::TailCallInd { .. }
                | MInst::TailCallIndMem { .. }
                | MInst::Asm { .. }
                | MInst::TlsAddr { .. }
                | MInst::TlsLoad { .. }
                | MInst::TlsStore { .. } => {
                    k = 0xFFFF;
                    g = 0;
                    gh = 0;
                }
                MInst::FConst { rd, bits: 0, .. }
                | MInst::VConst { rd, bits: [0, 0], .. }
                | MInst::VConst256 { rd, bits: [0, 0, 0, 0], .. } => {
                    let p = rd.to_preg();
                    if is_xmm(p) && !is_upper(p) {
                        let bit = 1u16 << hw(p);
                        k |= bit;
                        g |= bit;
                        gh |= bit;
                    }
                }
                MInst::VConst512 { rd, idx } if lc.consts512[idx as usize] == [0; 8] => {
                    let p = rd.to_preg();
                    if is_xmm(p) && !is_upper(p) {
                        let bit = 1u16 << hw(p);
                        k |= bit;
                        g |= bit;
                        gh |= bit;
                    }
                }
                MInst::FConst { sz: FSz::S | FSz::D, rd, .. }
                | MInst::Load { op: LoadOp::F32 | LoadOp::F64, rd, .. }
                | MInst::GprToXmm { rd, .. } => {
                    let p = rd.to_preg();
                    if is_xmm(p) && !is_upper(p) {
                        let bit = 1u16 << hw(p);
                        k |= bit;
                        g &= !bit;
                        gh |= bit;
                    }
                }
                MInst::FMov { rd, rn } | MInst::VMov { rd, rn } => {
                    let (dp, sp) = (rd.to_preg(), rn.to_preg());
                    if dp != sp && is_xmm(dp) && !is_upper(dp) {
                        let bit = 1u16 << hw(dp);
                        k |= bit;
                        if is_xmm(sp) && !is_upper(sp) {
                            let sbit = 1u16 << hw(sp);
                            if (g & sbit) != 0 { g |= bit; } else { g &= !bit; }
                            if (gh & sbit) != 0 { gh |= bit; } else { gh &= !bit; }
                        } else {
                            g &= !bit;
                            gh &= !bit;
                        }
                    }
                }
                _ => {
                    let mut tmp = mi;
                    tmp.visit_operands(&lc.call_infos, &mut |r, kind| {
                        if kind != OperandKind::Use {
                            let p = r.to_preg();
                            if is_xmm(p) && !is_upper(p) {
                                let bit = 1u16 << hw(p);
                                k |= bit;
                                g &= !bit;
                                gh &= !bit;
                            }
                        }
                    });
                    if let Some(clob) = mi.clobbers(&lc.call_infos) {
                        for p in clob.iter() {
                            if is_xmm(p) && !is_upper(p) {
                                let bit = 1u16 << hw(p);
                                k |= bit;
                                g &= !bit;
                                gh &= !bit;
                            }
                        }
                    }
                }
            }
        }
        while ek < edits.len() && edits[ek].gap == mb.end {
            apply_edit(&edits[ek], &mut g, &mut gh, &mut k);
            ek += 1;
        }
        gen_z[id] = g;
        gen_hi64[id] = gh;
        kill[id] = k;
    }

    // Entry and shrink-wrap pre-block targets cannot assume any zero XMMs.
    if let Some(&first_li) = post_live.first() {
        pinned_zero[lc.mblocks[first_li].id as usize] = true;
    }
    if let Some(plan) = shrink {
        for pb in &plan.pre_blocks {
            if let Some(&(_, last)) = pb.insts.last() {
                let mut pin = |t: u32| {
                    let id = plan.pre_forward[t as usize] as usize;
                    if id < num_ids {
                        pinned_zero[id] = true;
                    }
                };
                match last {
                    MInst::Jump { target } => pin(target),
                    MInst::CondBr { taken, not_taken, .. } => {
                        pin(taken);
                        pin(not_taken);
                    }
                    MInst::CmpBr3 { lt, eq, gt } => {
                        pin(lt);
                        pin(eq);
                        pin(gt);
                    }
                    MInst::JumpTable { start, len, .. } => {
                        for &t in &lc.jt_targets[start as usize..(start + len) as usize] {
                            pin(t);
                        }
                    }
                    MInst::Invoke { normal, pad, .. } => {
                        pin(normal);
                        pin(pad);
                    }
                    _ => {}
                }
            }
        }
    }

    for (p, &li) in post_live.iter().enumerate() {
        let mb = &lc.mblocks[li];
        let from = mb.id;
        let last = lc.insts[mb.end as usize - 1];
        let mut add_edge = |to_id: u32, pin: bool| {
            let tid = to_id as usize;
            if tid >= num_ids {
                return;
            }
            if pin {
                pinned_zero[tid] = true;
            } else if !preds[tid].contains(&from) {
                preds[tid].push(from);
            }
        };
        match last {
            MInst::Jump { target } => add_edge(forward[target as usize], false),
            MInst::CondBr { taken, not_taken, .. } => {
                add_edge(forward[taken as usize], false);
                add_edge(forward[not_taken as usize], false);
            }
            MInst::CmpBr3 { lt, eq, gt } => {
                add_edge(forward[lt as usize], false);
                add_edge(forward[eq as usize], false);
                add_edge(forward[gt as usize], false);
            }
            MInst::JumpTable { start, len, .. } => {
                for &t in &lc.jt_targets[start as usize..(start + len) as usize] {
                    add_edge(forward[t as usize], true);
                }
            }
            MInst::Invoke { normal, pad, .. } => {
                add_edge(forward[normal as usize], true);
                add_edge(forward[pad as usize], true);
            }
            MInst::Ret { .. }
            | MInst::TailCall { .. }
            | MInst::TailCallInd { .. }
            | MInst::TailCallIndMem { .. }
            | MInst::Trap { .. } => {}
            _ => {
                if let Some(&nli) = post_live.get(p + 1) {
                    add_edge(lc.mblocks[nli].id, false);
                }
            }
        }
    }

    let mut in_zero = vec![0u16; num_ids];
    let mut out_zero = vec![0u16; num_ids];
    let mut in_hi64 = vec![0u16; num_ids];
    let mut out_hi64 = vec![0u16; num_ids];
    for &li in post_live {
        let id = lc.mblocks[li].id as usize;
        if !pinned_zero[id] && !preds[id].is_empty() {
            in_zero[id] = 0xFFFF;
            in_hi64[id] = 0xFFFF;
        }
        out_zero[id] = (in_zero[id] & !kill[id]) | gen_z[id];
        out_hi64[id] = (in_hi64[id] & !kill[id]) | gen_hi64[id];
    }
    for _ in 0..16 {
        let mut changed = false;
        for &li in post_live {
            let id = lc.mblocks[li].id as usize;
            if !pinned_zero[id] && !preds[id].is_empty() {
                let mut m = 0xFFFFu16;
                let mut mh = 0xFFFFu16;
                for &pr in &preds[id] {
                    m &= out_zero[pr as usize];
                    mh &= out_hi64[pr as usize];
                }
                if m != in_zero[id] {
                    in_zero[id] = m;
                    changed = true;
                }
                if mh != in_hi64[id] {
                    in_hi64[id] = mh;
                    changed = true;
                }
            }
            let o = (in_zero[id] & !kill[id]) | gen_z[id];
            if o != out_zero[id] {
                out_zero[id] = o;
                changed = true;
            }
            let oh = (in_hi64[id] & !kill[id]) | gen_hi64[id];
            if oh != out_hi64[id] {
                out_hi64[id] = oh;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    (in_zero, in_hi64)
}

/// Abstract 1-bit `dirty_upper` transfer function (`agent_03_x86_frames.lean` §3).
#[allow(clippy::too_many_arguments)]
fn step_dirty_upper(dirty: bool, mi: &MInst, infos: &[CallInfo], wide: bool, avx: bool, avx2: bool, min_size: bool, win64: bool) -> bool {
    match *mi {
        MInst::Call { info, .. } | MInst::CallInd { info, .. } | MInst::CallIndMem { info, .. } => {
            let ci = &infos[info as usize];
            ci.keeps_ymm || ci.returns_ymm
        }
        MInst::TlsAddr { .. } if !win64 => false,
        MInst::Asm { .. } => true,
        MInst::Ret { info } => {
            if dirty && !infos[info as usize].keeps_ymm {
                false
            } else {
                dirty
            }
        }
        _ => dirty || inst_uses_ymm(mi, wide, avx, avx2, min_size),
    }
}

/// CFG-wide 1-bit monotone forward dataflow (`Clean < Dirty`) computing
/// `ec.dirty_upper[mb.id]` for every machine block (`agent_03_x86_frames.lean` §3).
fn compute_dirty_upper(lc: &LowerCtx, ec: &mut EmitCtx, frame: &Frame) {
    let n = lc.num_mblock_ids as usize;
    ec.dirty_upper.clear();
    ec.dirty_upper.resize(n, false);
    if !frame.needs_vzeroupper || lc.mblocks.is_empty() {
        return;
    }
    let wide = frame.ymm || frame.zmm;
    let entry_id = lc.mblocks[0].id as usize;
    if entry_id < n {
        ec.dirty_upper[entry_id] = frame.sysv_wide_param;
    }
    let edits = &ec.ra_out.edits;
    let forward = &ec.forward;
    let dead_inst = &ec.dead_inst;
    let mut changed = true;
    while changed {
        changed = false;
        for &li in &lc.emit_seq {
            let mb = &lc.mblocks[li as usize];
            if li != 0 && forward[mb.id as usize] != mb.id {
                continue;
            }
            let mut dirty = ec.dirty_upper[mb.id as usize];
            let mut ek = edits.partition_point(|e| e.gap < mb.start);
            for i in mb.start..mb.end {
                while ek < edits.len() && edits[ek].gap < i {
                    ek += 1;
                }
                while ek < edits.len() && edits[ek].gap == i {
                    if edit_uses_ymm(&edits[ek], lc, &ec.remat_def, wide) {
                        dirty = true;
                    }
                    ek += 1;
                }
                if dead_inst.get(i as usize).copied().unwrap_or(false) {
                    continue;
                }
                dirty = step_dirty_upper(
                    dirty,
                    &lc.insts[i as usize],
                    &lc.call_infos,
                    wide,
                    frame.avx,
                    frame.avx2,
                    lc.min_size,
                    frame.win64,
                );
            }
            if !dirty || mb.end <= mb.start {
                continue;
            }
            let mut mark = |target: u32| {
                let dst = forward[target as usize] as usize;
                if !ec.dirty_upper[dst] {
                    ec.dirty_upper[dst] = true;
                    changed = true;
                }
            };
            match lc.insts[mb.end as usize - 1] {
                MInst::Jump { target } => mark(target),
                MInst::CondBr { taken, not_taken, .. } => {
                    mark(taken);
                    mark(not_taken);
                }
                MInst::CmpBr3 { eq, lt, gt } => {
                    mark(eq);
                    mark(lt);
                    mark(gt);
                }
                MInst::JumpTable { start, len, .. } => {
                    for &t in &lc.jt_targets[start as usize..(start + len) as usize] {
                        mark(t);
                    }
                }
                MInst::Invoke { normal, pad, noreturn, .. } => {
                    if !noreturn {
                        mark(normal);
                    }
                    mark(pad);
                }
                _ => {}
            }
        }
    }
}

/// True when `mi` emits at least one `L=1` (256-bit) VEX instruction or
/// a 512-bit `EVEX` one: either leaves the upper state dirty. `wide`: the
/// function's vector moves are 256 or 512 bits.
fn inst_uses_ymm(mi: &MInst, wide: bool, avx: bool, avx2: bool, min_size: bool) -> bool {
    match *mi {
        MInst::Load { op: LoadOp::V256 | LoadOp::V512, .. }
        | MInst::LoadSymbol { op: LoadOp::V256 | LoadOp::V512, .. }
        | MInst::LoadTable { op: LoadOp::V256 | LoadOp::V512, .. }
        | MInst::Store { op: StoreOp::V256 | StoreOp::V512, .. }
        | MInst::MemCopy256 { .. }
        | MInst::VConst512 { .. }
        | MInst::VpermbZeroConst { .. }
        | MInst::EvexCmpVec { .. }
        | MInst::VConcat { .. }
        | MInst::VConcatMem { .. }
        | MInst::VHalfHi { .. }
        | MInst::VHalfHiStore { .. }
        | MInst::VexAlu256 { .. }
        | MInst::VPsadbwZero { wide256: true, .. }
        | MInst::VexAluMem256 { .. }
        | MInst::VexAluImm256 { .. }
        | MInst::VexUn256 { .. }
        | MInst::VexUnMem256 { .. }
        | MInst::VexUnImm256 { .. }
        | MInst::VexShiftImm256 { .. }
        | MInst::VexBlendv256 { .. }
        | MInst::VexMovmsk256 { .. }
        | MInst::VexPtest256 { .. }
        | MInst::Vcvtps2ph { wide: true, .. }
        | MInst::VexBlendv { wide: true, .. }
        | MInst::VAluPoolV { wide: true, .. }
        | MInst::VexAluPool256 { .. }
        | MInst::VTest { wide: true, .. }
        | MInst::VexBroadcastMem { wide: true, .. }
        | MInst::VexBroadcastSym { wide: true, .. }
        | MInst::VexMaskLoad { wide: true, .. }
        | MInst::VexMaskStore { wide: true, .. }
        | MInst::VexDot { wide: true, .. }
        | MInst::VexGather { wide: true, .. }
        | MInst::Fma { kind: FmaKind::Ps256 | FmaKind::Pd256, .. } => true,
        // VConst256 [0; 4] emits L=0 `vxorps xmm, xmm, xmm`; non-zero emits L=1.
        MInst::VConst256 { bits, .. } => bits != [0, 0, 0, 0],
        MInst::Evex { ll, .. }
        | MInst::EvexTern { ll, .. }
        | MInst::EvexTernMem { ll, .. }
        | MInst::EvexMem { ll, .. }
        | MInst::EvexPoolBcst { ll, .. }
        | MInst::EvexTernPoolBcst { ll, .. }
        | MInst::EvexBinMem { ll, .. }
        | MInst::EvexToGpr { ll, .. }
        | MInst::EvexK { ll, .. }
        | MInst::EvexUnMem { ll, .. }
        | MInst::EvexMaskLoad { ll, .. }
        | MInst::EvexMaskStore { ll, .. } => ll != VecLen::L128,
        MInst::VMov { rd, rn } => wide && rd != rn,
        // `mem_inline` copies/zeroes through `ymm` / `zmm` when wide or AVX (not `-Oz`)
        // is enabled, and broadcasts non-zero `Set` through `ymm` when AVX2 (not `-Oz`) is enabled.
        MInst::MemInline { kind: MemKind::Copy | MemKind::SetZero, len, .. } => ((avx && !min_size) || wide) && len >= 32,
        MInst::MemInline { kind: MemKind::Set, len, .. } => avx2 && !min_size && len >= 32,
        _ => false,
    }
}

/// The bytes one move of an inline copy/zero takes, sized by enabled target
/// features (`wave27_memory_avx_memops_and_copies.lean` §1 `T1_4_memCopyChunk_legal`):
/// 64B when `zmm && !no_v512()`, 32B when `ymm || zmm || (avx && !min_size)`
/// (keeping `-Oz` unchanged on non-YMM functions so no `vzeroupper` is introduced),
/// else 16B.
pub(crate) fn mem_copy_chunk(avx: bool, ymm: bool, zmm: bool, min_size: bool) -> u32 {
    if zmm && !crate::no_v512() {
        64
    } else if ymm || zmm || (avx && !min_size) {
        32
    } else {
        16
    }
}

/// How an allowlisted legacy SSE opcode maps to VEX.128 (`L=0`) in AVX functions.
///
/// Opcodes not in this allowlist (SHA-NI, implicit-`xmm0` `pblendvb` /
/// `blendvps` / `blendvpd`) stay legacy SSE.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub(crate) enum Vex128Kind {
    /// 2-operand VEX.128 (`VEX.vvvv = 0`).
    V2,
    /// 3-operand VEX.128 (`VEX.vvvv = first source`, or `dst` for in-place SSE forms).
    V3,
    /// Memory loads/stores use `VEX.vvvv = 0`; reg-reg uses `VEX.vvvv = first source`
    /// (`movss`/`movsd`).
    V2MemOnly,
}

pub(crate) fn vex128_kind(op: SseOp) -> Option<Vex128Kind> {
    use Vex128Kind::*;
    match op {
        sse::SQRTPS
        | sse::SQRTPD
        | sse::RCPPS
        | sse::RSQRTPS
        | sse::UCOMISS
        | sse::UCOMISD
        | sse::MOVAPS
        | sse::MOVUPS
        | sse::MOVUPS_ST
        | sse::MOVDDUP
        | sse::MOVSLDUP
        | sse::MOVSHDUP
        | sse::ROUNDPS
        | sse::ROUNDPD
        | sse::PERMILPS_IMM
        | sse::PERMILPD_IMM
        | sse::VTESTPS
        | sse::VTESTPD
        | sse::PTEST
        | sse::CVTDQ2PS
        | sse::CVTTPS2DQ
        | sse::CVTPS2DQ
        | sse::CVTPD2DQ
        | sse::CVTTPD2DQ
        | sse::CVTDQ2PD
        | sse::CVTPS2PD
        | sse::CVTPD2PS
        | sse::VCVTPH2PS
        | sse::PMOVZXBW
        | sse::PMOVZXBD
        | sse::PMOVZXBQ
        | sse::PMOVZXWD
        | sse::PMOVZXWQ
        | sse::PMOVZXDQ
        | sse::PABSB
        | sse::PABSW
        | sse::PABSD
        | sse::PHMINPOSUW
        | sse::PSHUFD
        | sse::PSHUFLW
        | sse::PSHUFHW
        | sse::PEXTRB
        | sse::PEXTRW
        | sse::PEXTRD
        | sse::MOVMSKPS
        | sse::MOVMSKPD
        | sse::PMOVMSKB
        | sse::VPBROADCASTB
        | sse::VPBROADCASTW
        | sse::VPBROADCASTD
        | sse::VPBROADCASTQ
        | sse::AESIMC
        | sse::AESKEYGENASSIST => Some(V2),

        sse::MOVSS | sse::MOVSS_ST | sse::MOVSD | sse::MOVSD_ST => Some(V2MemOnly),

        sse::ADDSS
        | sse::ADDSD
        | sse::ADDPS
        | sse::ADDPD
        | sse::HADDPS
        | sse::HADDPD
        | sse::HSUBPS
        | sse::HSUBPD
        | sse::ADDSUBPS
        | sse::ADDSUBPD
        | sse::BLENDPS
        | sse::BLENDPD
        | sse::PERMILPS_VAR
        | sse::PERMILPD_VAR
        | sse::MULSS
        | sse::MULSD
        | sse::MULPS
        | sse::MULPD
        | sse::SUBSS
        | sse::SUBSD
        | sse::SUBPS
        | sse::SUBPD
        | sse::MINSS
        | sse::MINSD
        | sse::MINPS
        | sse::MINPD
        | sse::DIVSS
        | sse::DIVSD
        | sse::DIVPS
        | sse::DIVPD
        | sse::MAXSS
        | sse::MAXSD
        | sse::MAXPS
        | sse::MAXPD
        | sse::SQRTSS
        | sse::SQRTSD
        | sse::RCPSS
        | sse::RSQRTSS
        | sse::CVTSS2SD
        | sse::CVTSD2SS
        | sse::ROUNDSS
        | sse::ROUNDSD
        | sse::ANDPS
        | sse::ANDNPS
        | sse::ORPS
        | sse::XORPS
        | sse::MOVLHPS
        | sse::MOVHLPS
        | sse::UNPCKLPS
        | sse::UNPCKHPS
        | sse::UNPCKLPD
        | sse::UNPCKHPD
        | sse::DPPS
        | sse::DPPD
        | sse::MPSADBW
        | sse::PCLMULQDQ
        | sse::CMPPS
        | sse::CMPPD
        | sse::CMPSS
        | sse::CMPSD
        | sse::SHUFPS
        | sse::SHUFPD
        | sse::PXOR
        | sse::PAND
        | sse::PANDN
        | sse::POR
        | sse::PADDB
        | sse::PADDW
        | sse::PADDD
        | sse::PADDQ
        | sse::PSUBB
        | sse::PSUBW
        | sse::PSUBD
        | sse::PSUBQ
        | sse::PSUBUSB
        | sse::PSUBUSW
        // Wave 31: the saturating adds/subtracts take their VEX.128 form in AVX
        // code like `psubus*` (no `movaps` + legacy SSE op, no SSE/AVX transition).
        | sse::PADDUSB
        | sse::PADDUSW
        | sse::PADDSB
        | sse::PADDSW
        | sse::PSUBSB
        | sse::PSUBSW
        | sse::PMULLW
        | sse::PMULLD
        | sse::PMULUDQ
        | sse::PMULDQ
        | sse::PCMPEQB
        | sse::PCMPEQW
        | sse::PCMPEQD
        | sse::PCMPEQQ
        | sse::PCMPGTB
        | sse::PCMPGTW
        | sse::PCMPGTD
        | sse::PCMPGTQ
        | sse::PMINUB
        | sse::PMAXUB
        | sse::PMINSW
        | sse::PMAXSW
        | sse::PMINSB
        | sse::PMINSD
        | sse::PMINUW
        | sse::PMINUD
        | sse::PMAXSB
        | sse::PMAXSD
        | sse::PMAXUW
        | sse::PMAXUD
        | sse::PMULHW
        | sse::PMULHUW
        | sse::PMADDUBSW
        | sse::PSIGNB
        | sse::PSIGNW
        | sse::PSIGND
        | sse::PMULHRSW
        | sse::PACKUSDW
        | sse::PSHUFB
        | sse::PUNPCKLBW
        | sse::PUNPCKLWD
        | sse::PUNPCKLDQ
        | sse::PUNPCKLQDQ
        | sse::PUNPCKHBW
        | sse::PUNPCKHWD
        | sse::PUNPCKHDQ
        | sse::PUNPCKHQDQ
        | sse::PSADBW
        | sse::PAVGB
        | sse::PAVGW
        | sse::PMADDWD
        | sse::PACKSSWB
        | sse::PACKSSDW
        | sse::PACKUSWB
        | sse::PALIGNR
        | sse::PBLENDW
        | sse::PSLLW
        | sse::PSLLD
        | sse::PSLLQ
        | sse::PSRLW
        | sse::PSRLD
        | sse::PSRLQ
        | sse::PSRAW
        | sse::PSRAD
        | sse::VPSLLVD
        | sse::VPSLLVQ
        | sse::VPSRLVD
        | sse::VPSRLVQ
        | sse::VPSRAVD
        | sse::PINSRB
        | sse::PINSRW
        | sse::PINSRD
        | sse::INSERTPS
        | sse::AESENC
        | sse::AESENCLAST
        | sse::AESDEC
        | sse::AESDECLAST
        | sse::GF2P8MULB
        | sse::GF2P8AFFINEQB
        | sse::GF2P8AFFINEINVQB => Some(V3),

        // Explicitly kept legacy (SHA-NI has no VEX form; implicit-xmm0 blends are not listed).
        _ => None,
    }
}

/// Epilogue caller context determining which dead scratch register may be
/// popped to undo an 8-byte SysV alignment slot (`wave3_abi_and_opts.lean` §2).
#[derive(Copy, Clone, PartialEq, Eq)]
enum EpilogueKind {
    /// Normal function return: `rdi` on SysV (`r11` on Linux `extern "win64"`) is
    /// volatile, never in `INT_RETS`, and never callee-saved (`wave12` §1).
    Ret,
    /// Direct tail call (or indirect tail call not targeting `r11`): `r11` is
    /// volatile and never a SysV argument or return register.
    TailCallFreeR11,
    /// Indirect tail call whose target register/address uses `r11`.
    TailCallKeepR11,
}

/// Conservative whitelist of `MInst`s guaranteed never to clobber scratch `r11`
/// when `!lc.asm_regs.contains(R11)` (`wave3_abi_and_opts.lean` §1, Wave 4).
fn r11_preserving(mi: &MInst) -> bool {
    match *mi {
        MInst::StoreImm { .. } => true,
        MInst::Store { op, .. } => !matches!(op, StoreOp::F16),
        MInst::Load { op, rd, .. } | MInst::LoadSymbol { op, rd, .. } => {
            !matches!(op, LoadOp::F16) && rd.as_preg() != Some(R11)
        }
        MInst::Mov { rd, .. }
        | MInst::MovImm { rd, .. }
        | MInst::Lea { rd, .. }
        | MInst::LeaIndex { rd, .. }
        | MInst::StackAddr { rd, .. }
        | MInst::SymbolAddr { rd, .. }
        | MInst::Ext { rd, .. }
        | MInst::Bmi { rd, .. }
        | MInst::BmiUn { rd, .. }
        | MInst::Rorx { rd, .. } => rd.as_preg() != Some(R11),
        MInst::Cmp { .. }
        | MInst::CmpImm { .. }
        | MInst::CmpMem { .. }
        | MInst::CmpMemRev { .. }
        | MInst::CmpMemImm { .. }
        | MInst::Test { .. }
        | MInst::TestImm { .. }
        | MInst::TestMem { .. }
        | MInst::TestMemImm { .. }
        | MInst::Bt { .. }
        | MInst::BtImm { .. }
        | MInst::FMov { .. }
        | MInst::VMov { .. }
        | MInst::FConst { .. }
        | MInst::VConst { .. }
        | MInst::VConst256 { .. }
        | MInst::VAlu { .. }
        | MInst::VPsadbwZero { .. }
        | MInst::VexAlu256 { .. } => true,
        MInst::Un { op: UnOp::Not | UnOp::Neg | UnOp::NegFlags | UnOp::Bswap, rd, rn, .. } => {
            rd == rn && rd.as_preg() != Some(R11)
        }
        MInst::Alu { op, rd, rn, rm, .. } => {
            rd.as_preg() != Some(R11) && (rd == rn || (rd == rm && op.commutes()))
        }
        MInst::AluImm { rd, rn, .. } | MInst::ShiftImm { rd, rn, .. } | MInst::BitMutImm { rd, rn, .. } => {
            rd == rn && rd.as_preg() != Some(R11)
        }
        _ => false,
    }
}

/// Strictly bit-exact commutative 3-operand VEX ops on map `0F` with `W=0`.
/// Swapping `(vvvv, rm)` when `vvvv < 8 && rm >= 8` shrinks 3-byte `0xC4` VEX
/// to 2-byte `0xC5` VEX without altering any output bit (including NaN payloads).
fn is_strictly_comm_vex_of(op: SseOp) -> bool {
    matches!(
        op,
        sse::PAND
            | sse::POR
            | sse::PXOR
            | sse::ANDPS
            | sse::ORPS
            | sse::XORPS
            | sse::PADDB
            | sse::PADDW
            | sse::PADDD
            | sse::PADDQ
            | sse::PADDSB
            | sse::PADDSW
            | sse::PADDUSB
            | sse::PADDUSW
            | sse::PAVGB
            | sse::PAVGW
            | sse::PMULLW
            | sse::PMULHW
            | sse::PMULHUW
            | sse::PMULUDQ
            | sse::PMADDWD
            | sse::PCMPEQB
            | sse::PCMPEQW
            | sse::PCMPEQD
            | sse::PMINUB
            | sse::PMAXUB
            | sse::PMINSW
            | sse::PMAXSW
            | sse::PSADBW
    )
}

/// Zero-`.rodata` vector constant synthesized from all-ones via one shift or `pabsb`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum SynthMask {
    ShlW(u8),
    ShrW(u8),
    ShlD(u8),
    ShrD(u8),
    ShlQ(u8),
    ShrQ(u8),
    ByteOnes,
}

/// Classifies a uniform 64-bit word `w` (all 64-bit lanes equal, `w != 0 && w != !0`)
/// if it can be synthesized from all-ones in one lane shift or `pabsb`.
fn classify_uniform_synth(w: u64) -> Option<SynthMask> {
    if w == 0 || w == u64::MAX {
        return None;
    }
    if w == 0x0101_0101_0101_0101 {
        return Some(SynthMask::ByteOnes);
    }
    // 64-bit lane contiguous high/low ones.
    let tz64 = w.trailing_zeros();
    if tz64 > 0 && tz64 < 64 && w == (u64::MAX << tz64) {
        return Some(SynthMask::ShlQ(tz64 as u8));
    }
    let lz64 = w.leading_zeros();
    if lz64 > 0 && lz64 < 64 && w == (u64::MAX >> lz64) {
        return Some(SynthMask::ShrQ(lz64 as u8));
    }
    // 32-bit lane splat contiguous high/low ones.
    let d = w as u32;
    if d != 0 && d != u32::MAX && w == (u64::from(d) | (u64::from(d) << 32)) {
        let tz32 = d.trailing_zeros();
        if tz32 > 0 && tz32 < 32 && d == (u32::MAX << tz32) {
            return Some(SynthMask::ShlD(tz32 as u8));
        }
        let lz32 = d.leading_zeros();
        if lz32 > 0 && lz32 < 32 && d == (u32::MAX >> lz32) {
            return Some(SynthMask::ShrD(lz32 as u8));
        }
    }
    // 16-bit lane splat contiguous high/low ones.
    let h = w as u16;
    if h != 0 && h != u16::MAX && w == u64::from(h).wrapping_mul(0x0001_0001_0001_0001) {
        let tz16 = h.trailing_zeros();
        if tz16 > 0 && tz16 < 16 && h == (u16::MAX << tz16) {
            return Some(SynthMask::ShlW(tz16 as u8));
        }
        let lz16 = h.leading_zeros();
        if lz16 > 0 && lz16 < 16 && h == (u16::MAX >> lz16) {
            return Some(SynthMask::ShrW(lz16 as u8));
        }
    }
    None
}

/// Returns `Some(d)` if every 32-bit lane of `bits` equals `d`.
fn uniform_u32(bits: &[u64]) -> Option<u32> {
    let w0 = bits[0];
    let d = w0 as u32;
    let rep = u64::from(d) | (u64::from(d) << 32);
    (w0 == rep && bits.iter().all(|&w| w == rep)).then_some(d)
}

/// Returns `Some(q)` if every 64-bit lane of `bits` equals `q`.
fn uniform_u64(bits: &[u64]) -> Option<u64> {
    let q = bits[0];
    bits.iter().all(|&w| w == q).then_some(q)
}

impl Emitter<'_> {
    // ------------------------------------------------------- primitives

    /// Binding a label here opens a new path, even if the block emits no
    /// bytes. Its successor must then accept fallthrough from that label.
    fn bind_block(&mut self, label: u32, label_off: &mut [u32]) -> u32 {
        let at = self.pos();
        label_off[label as usize] = at;
        self.bound[label as usize] = at;
        self.dead_end = NONE;
        at
    }

    /// The last instruction stops control flow and no block starts after it.
    #[inline]
    fn no_fallthrough(&self) -> bool {
        self.dead_end == self.pos()
    }

    /// A line-table row at the call being emitted.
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

    fn pos(&self) -> u32 {
        self.code.len() as u32
    }
    #[inline]
    fn b(&mut self, v: u8) {
        self.code.push(v);
    }

    /// 64-bit (`Q`) or 32-bit register copy.
    fn mov_rr(&mut self, sz: Sz, d: u8, s: u8) {
        enc::rr(self.code, 0, sz == Sz::Q, 0x89, s, d, 0);
    }
    fn mov_ri_compact(&mut self, d: u8, v: u64, flags_live: bool) {
        let sv = v as i64;
        // Under `-Oz` (`MinSize`), `push imm8; pop r64` encodes sign-extended
        // 8-bit immediates in 3 bytes (r0-r7) or 4 bytes (r8-r15) instead of
        // 5-6 bytes (`mov r32, imm32`) or 7 bytes (`mov r64, imm32`) without
        // clobbering EFLAGS (matching LLVM's `-Oz` x86-64 lowering). Frame-pointer
        // bodies keep async DWARF CFA on `rbp` (0B `.eh_frame`); frameless
        // non-red-zone framed bodies emit exact `CfaOffset` (+8/-8) rows
        // (`gap_closure_proofs.lean` §4).
        let in_loop = self.cur_src_block != NONE
            && self.loop_of.get(self.cur_src_block as usize).copied().unwrap_or(NONE) != NONE;
        let cfa_base = 8u32
            .saturating_add(8 * self.frame.saved.len() as u32)
            .saturating_add(self.frame.locals as u32);
        let can_push_pop = self.min_size
            && (self.frame.fp || (self.frame.needs_frame && self.frame.realign == 0 && self.frame.locals < u64::from(u32::MAX - 128)))
            && !self.frame.red_zone
            && !self.frame.win64
            && !self.frame.funclet
            && !self.in_pre_prologue
            && d != 4;
        if can_push_pop && (-128..=127).contains(&sv) {
            self.b(0x6A);
            self.b(sv as i8 as u8);
            if !self.frame.fp {
                self.cfi_rows.push((self.pos(), CfiRow::CfaOffset(cfa_base + 8)));
            }
            enc::op_plus_reg(self.code, false, 0x58, d);
            if !self.frame.fp {
                self.cfi_rows.push((self.pos(), CfiRow::CfaOffset(cfa_base)));
            }
            return;
        }
        // Shrink 7-byte `movq $-1, r64` when flags are dead (`wave4_memops_and_opts.lean` §3,
        // `gap_closure_proofs.lean` §4): 4-byte `or $-1, r64` under `-Oz` (including loops),
        // or 5-6 byte dependency-breaking `xor r32, r32; dec r64` outside hot loops under `-O3`.
        if v == u64::MAX && !flags_live {
            if self.min_size {
                self.grp1_ri(1, Sz::Q, d, -1);
                return;
            }
            if !in_loop {
                self.grp1_rr(6, Sz::L, d, d);
                enc::rr(self.code, 0, true, 0xFF, 1, d, 0);
                return;
            }
        }
        // Under `-Oz`, `or $-1, r32` (3-4B) produces exact `0x0000_0000_FFFF_FFFF`
        // via 32-bit zero-extension (`wave7_spill_zero_and_bits.lean` §5.3).
        if self.min_size && !flags_live && v == u32::MAX as u64 {
            self.grp1_ri(1, Sz::L, d, -1);
            return;
        }
        // Under `-Oz`, shrink 10-byte `movabs` into 7-9 bytes
        // (`wave2c_tuning.lean` §4, `gap_closure_proofs.lean` §4):
        if self.min_size && v > u32::MAX as u64 && sv != (sv as i32) as i64 {
            // 1. Flag-preserving complement form: `mov r32, ~v; not r64` (8-9B).
            if (!v) <= u32::MAX as u64 {
                enc::op_plus_reg(self.code, false, 0xB8, d);
                enc::imm32(self.code, (!v) as u32 as i32);
                enc::rr(self.code, 0, true, 0xF7, 2, d, 0);
                return;
            }
            // 2. Shifted small/u32 constant when flags are dead.
            let tz = v.trailing_zeros();
            if !flags_live && tz > 0 && tz < 64 {
                let sbase = sv >> tz;
                if can_push_pop && (-128..=127).contains(&sbase) && (((sbase as i8 as i64) << tz) as u64) == v {
                    self.b(0x6A);
                    self.b(sbase as i8 as u8);
                    if !self.frame.fp {
                        self.cfi_rows.push((self.pos(), CfiRow::CfaOffset(cfa_base + 8)));
                    }
                    enc::op_plus_reg(self.code, false, 0x58, d);
                    if !self.frame.fp {
                        self.cfi_rows.push((self.pos(), CfiRow::CfaOffset(cfa_base)));
                    }
                    self.shift_imm(ShOp::Shl, Sz::Q, d, tz as u8);
                    return;
                }
                let ubase = v >> tz;
                if d < 8 && ubase <= u32::MAX as u64 {
                    enc::op_plus_reg(self.code, false, 0xB8, d);
                    enc::imm32(self.code, ubase as u32 as i32);
                    self.shift_imm(ShOp::Shl, Sz::Q, d, tz as u8);
                    return;
                }
            }
        }
        self.mov_ri(d, v);
    }
    fn mov_ri(&mut self, d: u8, v: u64) {
        if v <= u32::MAX as u64 {
            enc::op_plus_reg(self.code, false, 0xB8, d);
            enc::imm32(self.code, v as u32 as i32);
        } else if v as i64 == (v as i64 as i32) as i64 {
            enc::rr(self.code, 0, true, 0xC7, 0, d, 0);
            enc::imm32(self.code, v as i64 as i32);
        } else {
            enc::op_plus_reg(self.code, true, 0xB8, d);
            enc::imm64(self.code, v);
        }
    }
    fn movaps(&mut self, d: u8, s: u8) {
        if d != s {
            if self.frame.avx {
                // Store-form 0x29 puts `s` (>= 8) in ModRM.reg and `d` (< 8) in
                // ModRM.rm, fitting in 2-byte `0xC5` VEX (4 bytes instead of 5).
                if d < 8 && s >= 8 {
                    enc::vex_rr(self.code, VexMap::Of, VexPp::None, false, false, 0x29, s, 0, d);
                } else {
                    enc::vex_rr(self.code, VexMap::Of, VexPp::None, false, false, 0x28, d, 0, s);
                }
            } else {
                enc::rr(self.code, 0, false, 0x0F28, d, s, 0);
            }
        }
    }
    fn vmovaps256(&mut self, d: u8, s: u8) {
        if d != s {
            if d < 8 && s >= 8 {
                enc::vex_rr(self.code, VexMap::Of, VexPp::None, false, true, 0x29, s, 0, d);
            } else {
                enc::vex_rr(self.code, VexMap::Of, VexPp::None, false, true, 0x28, d, 0, s);
            }
        }
    }

    fn vmovups256_ld(&mut self, d: u8, m: Mem) -> usize {
        enc::vex_rm(self.code, VexMap::Of, VexPp::None, false, true, 0x10, d, 0, m)
    }
    fn vmovups256_st(&mut self, s: u8, m: Mem) {
        enc::vex_rm(self.code, VexMap::Of, VexPp::None, false, true, 0x11, s, 0, m);
    }

    // ------------------------------------------------- AVX-512 (EVEX)
    //
    // Every `EVEX` instruction goes through `evex_enc`, which refuses one
    // the function's features do not enable. The lowering selects only
    // enabled forms and returns `Unsupported` otherwise; this is the
    // backstop, so a slip can never put an instruction the CPU may lack
    // into the output.

    fn evex_enc(&mut self, op: &EvexOp, a: EvexArgs) -> usize {
        assert!(
            op.enabled(a.ll, &self.frame.features),
            "`{}` at {:?} selected in a function whose target features do not enable it",
            op.name,
            a.ll
        );
        op.encode(self.code, a)
    }
    /// `op` on registers, operands by role as in `MInst::Evex`.
    #[allow(clippy::too_many_arguments)]
    fn evex_rr(&mut self, op: &EvexOp, ll: VecLen, rd: u8, rn: u8, rm: u8, imm: u8, mask: Mask) {
        let f = &op.form;
        let (reg, vvvv, src) = match f.dst {
            evex::Dst::Reg => (rd, if f.vvvv.is_some() { rn } else { 0 }, rm),
            evex::Dst::Rm => (rm, 0, rd),
            evex::Dst::Vvvv => (0, rd, rm),
        };
        self.evex_enc(op, EvexArgs { ll, reg, vvvv, rm: RegMem::Reg(src), mask, bcst: false, imm });
    }
    /// `op reg, [m]` (a load) or `op [m], reg` (a store): no `vvvv`.
    fn evex_mem(&mut self, op: &EvexOp, ll: VecLen, reg: u8, m: Mem) -> usize {
        self.evex_enc(op, EvexArgs { ll, reg, vvvv: 0, rm: RegMem::Mem(m), mask: Mask::NONE, bcst: false, imm: 0 })
    }
    /// Vector length of a whole vector value of the function: what its
    /// moves, spills and reloads copy.
    fn vec_len(&self) -> VecLen {
        if self.frame.zmm {
            VecLen::L512
        } else if self.frame.ymm {
            VecLen::L256
        } else {
            VecLen::L128
        }
    }
    /// `vmovdqa64 d, s` of a whole vector, one of them in xmm16-xmm31.
    fn vmov_upper(&mut self, d: PReg, s: PReg) {
        let (d, s) = (hw5(d), hw5(s));
        self.evex_rr(&evex::VMOVDQA64, self.vec_len(), d, s, s, 0, Mask::NONE);
    }
    /// `vpxord xd, xd, xd`: zeroes all of `p`, xmm16-xmm31 included.
    fn zero_upper(&mut self, p: PReg) {
        let d = hw5(p);
        self.evex_rr(&evex::VPXORD, VecLen::L128, d, d, d, 0, Mask::NONE);
    }
    /// `vpblendd d, a, b, imm` (dword `i` of `b` where bit `i` of `imm` is
    /// set, of `a` elsewhere) with a register in xmm16-xmm31, which `VEX`
    /// cannot name: `vpternlogq` selects the bits of `b` under a mask of
    /// those dwords, loaded from the literal pool into the scratch
    /// register, in `d` holding `a` (or `b`, with the inputs' roles
    /// exchanged).
    fn blend_upper(&mut self, d: PReg, a: PReg, b: PReg, imm: u8) {
        let ll = VecLen::L256;
        if a == b {
            if d != a {
                self.vmov_upper(d, a);
            }
            return;
        }
        let dword = |i: u32| if imm >> i & 1 != 0 { u128::from(u32::MAX) } else { 0 };
        let half = |h: u32| (0..4).fold(0u128, |m, i| m | dword(4 * h + i) << (32 * i));
        let idx = intern_literal256(self.pool, half(0), half(1), 32);
        const SELECT: u8 = crate::upper::BLEND_SELECT;
        let (other, imm) = if d == b { (a, crate::inst::tern_permute(SELECT, [1, 0, 2])) } else { (b, SELECT) };
        if d != a && d != b {
            self.vmov_upper(d, a);
        }
        self.xscratch_mask = None;
        let x = self.frame.xscratch;
        let at = self.vmovups256_ld(x, Mem::rip());
        self.push_pool_fix(at, idx, false);
        self.evex_rr(&evex::VPTERNLOGQ, ll, hw5(d), hw5(other), x, imm, Mask::NONE);
    }
    /// Try synthesizing a uniform mask in EVEX register `d` at length `ll`
    /// (`vpternlogd $0xff` + one shift or `vpabsb`). Returns `true` if emitted.
    fn try_evex_synth_const(&mut self, ll: VecLen, d: u8, w: u64) -> bool {
        let Some(mask) = classify_uniform_synth(w) else { return false };
        let bw = self.frame.features.avx512bw;
        let (op, imm): (&'static EvexOp, u8) = match mask {
            SynthMask::ShlW(k) if bw => (&evex::VPSLLW_I, k),
            SynthMask::ShrW(k) if bw => (&evex::VPSRLW_I, k),
            SynthMask::ShlD(k) => (&evex::VPSLLD_I, k),
            SynthMask::ShrD(k) => (&evex::VPSRLD_I, k),
            SynthMask::ShlQ(k) => (&evex::VPSLLQ_I, k),
            SynthMask::ShrQ(k) => (&evex::VPSRLQ_I, k),
            SynthMask::ByteOnes if bw => {
                self.evex_rr(&evex::VPTERNLOGD, ll, d, d, d, 0xFF, Mask::NONE);
                self.evex_rr(&evex::VPABSB, ll, d, d, d, 0, Mask::NONE);
                return true;
            }
            _ => return false,
        };
        self.evex_rr(&evex::VPTERNLOGD, ll, d, d, d, 0xFF, Mask::NONE);
        self.evex_rr(op, ll, d, d, d, imm, Mask::NONE);
        true
    }
    /// A 128- or 256-bit constant (two or four words) into xmm16-xmm31:
    /// a zeroing idiom, all ones from `vpternlogd`, shift/pabsb synthesis,
    /// sub-width broadcast, or a load from the literal pool.
    fn vconst_upper(&mut self, p: PReg, bits: &[u64]) {
        let d = hw5(p);
        let ll = if bits.len() == 4 { VecLen::L256 } else { VecLen::L128 };
        if bits.iter().all(|&w| w == 0) {
            self.zero_upper(p);
        } else if bits.iter().all(|&w| w == u64::MAX) {
            self.evex_rr(&evex::VPTERNLOGD, ll, d, d, d, 0xFF, Mask::NONE);
        } else if let Some(q) = uniform_u64(bits) && self.try_evex_synth_const(ll, d, q) {
        } else if let Some(dw) = uniform_u32(bits) {
            let idx = intern_literal(self.pool, u128::from(dw), 4);
            let at = self.evex_mem(&evex::VPBROADCASTD, ll, d, Mem::rip());
            self.push_pool_fix(at, idx, false);
        } else if let Some(q) = uniform_u64(bits) {
            let idx = intern_literal(self.pool, u128::from(q), 8);
            let at = self.evex_mem(&evex::VPBROADCASTQ, ll, d, Mem::rip());
            self.push_pool_fix(at, idx, false);
        } else if bits.len() == 4 && bits[0] == bits[2] && bits[1] == bits[3] {
            let idx = intern_literal(self.pool, u128::from(bits[0]) | (u128::from(bits[1]) << 64), 16);
            let at = self.evex_mem(&evex::VBROADCASTI32X4, ll, d, Mem::rip());
            self.push_pool_fix(at, idx, false);
        } else {
            let w = |k: usize| bits[2 * k] as u128 | (bits[2 * k + 1] as u128) << 64;
            let idx = if bits.len() == 4 { intern_literal256(self.pool, w(0), w(1), 32) } else { intern_literal(self.pool, w(0), 16) };
            let at = self.evex_mem(&evex::VMOVDQU64, ll, d, Mem::rip());
            self.push_pool_fix(at, idx, false);
        }
    }
    fn vmovaps512(&mut self, d: u8, s: u8) {
        if d != s {
            self.evex_rr(&evex::VMOVAPS, VecLen::L512, d, s, s, 0, Mask::NONE);
        }
    }
    /// Unaligned 64-byte spill and reload (`vmovups zmm`).
    fn vmovups512_ld(&mut self, d: u8, m: Mem) -> usize {
        self.evex_mem(&evex::VMOVUPS, VecLen::L512, d, m)
    }
    fn vmovups512_st(&mut self, s: u8, m: Mem) {
        self.evex_mem(&evex::VMOVUPS_ST, VecLen::L512, s, m);
    }
    /// Unaligned 64-byte load and store of a `v512` (`vmovdqu64 zmm`).
    fn vmovdqu512_ld(&mut self, d: u8, m: Mem) -> usize {
        self.evex_mem(&evex::VMOVDQU64, VecLen::L512, d, m)
    }
    fn vmovdqu512_st(&mut self, s: u8, m: Mem) {
        self.evex_mem(&evex::VMOVDQU64_ST, VecLen::L512, s, m);
    }
    /// A 512-bit constant: `vpxord` zeroes, `vpternlogd $0xff` sets every
    /// bit, shift/`vpabsb` synthesizes structured masks with zero `.rodata`,
    /// 4/8/16-byte repeated patterns use `vpbroadcast{d,q}` / `vbroadcasti32x4`,
    /// anything else is loaded from a 64-byte literal.
    fn vconst512(&mut self, rd: u8, bits: [u64; 8]) {
        let ll = VecLen::L512;
        if bits == [0; 8] {
            self.evex_rr(&evex::VPXORD, ll, rd, rd, rd, 0, Mask::NONE);
        } else if bits == [u64::MAX; 8] {
            self.evex_rr(&evex::VPTERNLOGD, ll, rd, rd, rd, 0xFF, Mask::NONE);
        } else if let Some(q) = uniform_u64(&bits) && self.try_evex_synth_const(ll, rd, q) {
        } else if let Some(dw) = uniform_u32(&bits) {
            let idx = intern_literal(self.pool, u128::from(dw), 4);
            let at = self.evex_mem(&evex::VPBROADCASTD, ll, rd, Mem::rip());
            self.push_pool_fix(at, idx, false);
        } else if let Some(q) = uniform_u64(&bits) {
            let idx = intern_literal(self.pool, u128::from(q), 8);
            let at = self.evex_mem(&evex::VPBROADCASTQ, ll, rd, Mem::rip());
            self.push_pool_fix(at, idx, false);
        } else if bits.chunks(2).all(|c| c == &bits[..2]) {
            let idx = intern_literal(self.pool, bits[0] as u128 | (bits[1] as u128) << 64, 16);
            let at = self.evex_mem(&evex::VBROADCASTI32X4, ll, rd, Mem::rip());
            self.push_pool_fix(at, idx, false);
        } else {
            let w = |k: usize| bits[2 * k] as u128 | (bits[2 * k + 1] as u128) << 64;
            let idx = intern_literal512(self.pool, [w(0), w(1), w(2), w(3)], 64);
            let at = self.vmovdqu512_ld(rd, Mem::rip());
            self.push_pool_fix(at, idx, false);
        }
        // Wave 15.0 (T1): keep `zero_xmms` consistent when `vconst512` writes a
        // lower ZMM register (`0..16`), including via `remat(VConst512 -> Reg)`.
        if rd < 16 {
            self.clear_vec_eq(rd);
            if bits == [0; 8] {
                self.zero_xmms |= 1u16 << rd;
                if self.frame.avx {
                    self.zero_hi128_xmms |= 1u16 << rd;
                }
            } else {
                self.zero_xmms &= !(1u16 << rd);
                self.zero_hi128_xmms &= !(1u16 << rd);
            }
        }
    }
    /// Whether the function's features enable `kmov` at width `kw`.
    fn kmov_ok(&self, kw: KWidth) -> bool {
        let f = &self.frame.features;
        match kw {
            KWidth::W => f.avx512f,
            KWidth::B => f.avx512dq,
            KWidth::D | KWidth::Q => f.avx512bw,
        }
    }

    /// Load the 64 result-lane enables for a byte permute.
    fn load_permute_mask(&mut self, k: u8, bits: u64) {
        let idx = intern_literal(self.pool, u128::from(bits), 8);
        let at = enc::kmov_km(self.code, KWidth::Q, k, Mem::rip());
        self.push_pool_fix(at, idx, false);
    }
    /// `kmov{kw} gpr, k1` after a compare or sign-bit move into `k1`.
    fn kmov_from_k1(&mut self, kw: KWidth, gpr: u8) {
        assert!(self.kmov_ok(kw), "kmov{kw:?} selected in a function whose target features do not enable it");
        enc::kmov_gk(self.code, kw, gpr, 1);
    }
    /// `kmov{kw} k1, gpr`: the lane mask of the masked instruction that
    /// follows. `k1` is written here and read by that one instruction only.
    fn kmov_to_k1(&mut self, kw: KWidth, gpr: u8) {
        assert!(self.kmov_ok(kw), "kmov{kw:?} selected in a function whose target features do not enable it");
        enc::kmov_kg(self.code, kw, 1, gpr);
    }
    /// SSE reg-reg: `op reg, rm` (re-encoded as VEX.128 when `frame.avx` and allowlisted).
    fn sse(&mut self, op: SseOp, reg: u8, mut rm: u8) {
        if self.frame.avx
            && let Some(kind) = vex128_kind(op)
            && let Some((map, pp, w, opc)) = op.to_vex()
        {
            let mut vvvv = match kind {
                Vex128Kind::V2 => 0,
                Vex128Kind::V3 | Vex128Kind::V2MemOnly => reg,
            };
            if kind == Vex128Kind::V3 && map == VexMap::Of && !w && vvvv < 8 && rm >= 8 && is_strictly_comm_vex_of(op) {
                std::mem::swap(&mut vvvv, &mut rm);
            }
            enc::vex_rr(self.code, map, pp, w, false, opc, reg, vvvv, rm);
            return;
        }
        enc::rr(self.code, op.pfx(), false, op.opc(), reg, rm, 0);
    }
    /// Non-destructive 3-operand VEX.128 reg-reg (`op reg, vvvv, rm`).
    fn sse3(&mut self, op: SseOp, reg: u8, mut vvvv: u8, mut rm: u8) {
        let (map, pp, w, opc) = op.to_vex().expect("allowlisted SSE op has VEX map");
        if map == VexMap::Of && !w && vvvv < 8 && rm >= 8 && is_strictly_comm_vex_of(op) {
            std::mem::swap(&mut vvvv, &mut rm);
        }
        enc::vex_rr(self.code, map, pp, w, false, opc, reg, vvvv, rm);
    }
    fn sse_m(&mut self, op: SseOp, reg: u8, m: Mem) -> usize {
        if self.frame.avx
            && let Some(kind) = vex128_kind(op)
            && let Some((map, pp, w, opc)) = op.to_vex()
        {
            let vvvv = match kind {
                Vex128Kind::V2 | Vex128Kind::V2MemOnly => 0,
                Vex128Kind::V3 => reg,
            };
            return enc::vex_rm(self.code, map, pp, w, false, opc, reg, vvvv, m);
        }
        enc::rm(self.code, op.pfx(), false, op.opc(), reg, m, false)
    }
    /// Non-destructive 3-operand VEX.128 reg-mem (`op reg, vvvv, [m]`).
    fn sse_m3(&mut self, op: SseOp, reg: u8, vvvv: u8, m: Mem) -> usize {
        let (map, pp, w, opc) = op.to_vex().expect("allowlisted SSE op has VEX map");
        enc::vex_rm(self.code, map, pp, w, false, opc, reg, vvvv, m)
    }
    fn movdq_to_xmm(&mut self, w: bool, d: u8, s: u8) {
        if self.frame.avx {
            enc::vex_rr(self.code, VexMap::Of, VexPp::P66, w, false, 0x6E, d, 0, s);
        } else {
            enc::rr(self.code, 0x66, w, 0x0F6E, d, s, 0);
        }
    }
    fn movdq_from_xmm(&mut self, w: bool, s: u8, d: u8) {
        if self.frame.avx {
            enc::vex_rr(self.code, VexMap::Of, VexPp::P66, w, false, 0x7E, s, 0, d);
        } else {
            enc::rr(self.code, 0x66, w, 0x0F7E, s, d, 0);
        }
    }
    fn movq_load(&mut self, d: u8, m: Mem) {
        if self.frame.avx {
            enc::vex_rm(self.code, VexMap::Of, VexPp::PF3, false, false, 0x7E, d, 0, m);
        } else {
            enc::rm(self.code, 0xF3, false, 0x0F7E, d, m, false);
        }
    }
    fn movq_store(&mut self, s: u8, m: Mem) {
        if self.frame.avx {
            enc::vex_rm(self.code, VexMap::Of, VexPp::P66, false, false, 0xD6, s, 0, m);
        } else {
            enc::rm(self.code, 0x66, false, 0x0FD6, s, m, false);
        }
    }
    fn movd_load(&mut self, d: u8, m: Mem) {
        if self.frame.avx {
            enc::vex_rm(self.code, VexMap::Of, VexPp::P66, false, false, 0x6E, d, 0, m);
        } else {
            enc::rm(self.code, 0x66, false, 0x0F6E, d, m, false);
        }
    }
    fn movd_store(&mut self, s: u8, m: Mem) {
        if self.frame.avx {
            enc::vex_rm(self.code, VexMap::Of, VexPp::P66, false, false, 0x7E, s, 0, m);
        } else {
            enc::rm(self.code, 0x66, false, 0x0F7E, s, m, false);
        }
    }
    fn vshift_imm(&mut self, op: SseOp, ext: u8, d: u8, n: u8, amt: u8) {
        if self.frame.avx {
            let (map, pp, w, opc) = op.to_vex().expect("PSHIFT op has VEX map");
            enc::vex_rr(self.code, map, pp, w, false, opc, ext, d, n);
            self.b(amt);
        } else {
            self.two_addr_x(d, n, false, |me, dst| {
                enc::rr(me.code, op.pfx(), false, op.opc(), ext, dst, 0);
                me.b(amt);
            });
        }
    }
    /// Integer ALU `dst = dst op src`.
    fn alu_rr(&mut self, op: AluOp, sz: Sz, dst: u8, src: u8) {
        if op == AluOp::Imul {
            enc::rr(self.code, 0, sz == Sz::Q, 0x0FAF, dst, src, 0);
        } else {
            self.grp1_rr(op as u8, sz, dst, src);
        }
    }
    /// `op r/m, r` of the classic ALU group (`n` = 0 add ... 7 cmp).
    fn grp1_rr(&mut self, n: u8, sz: Sz, rm: u8, reg: u8) {
        self.last_flags = None;
        let (pfx, opc, byte) = match sz {
            Sz::B => (0, n << 3, 3),
            Sz::W => (0x66, n << 3 | 1, 0),
            _ => (0, n << 3 | 1, 0),
        };
        enc::rr(self.code, pfx, sz == Sz::Q, opc as u32, reg, rm, byte);
    }
    fn grp1_ri(&mut self, n: u8, sz: Sz, rm: u8, imm: i32) {
        self.last_flags = None;
        let short = match sz {
            Sz::B => false,
            Sz::W => (-128..=127).contains(&i32::from(imm as i16)),
            Sz::L | Sz::Q => (-128..=127).contains(&imm),
        };
        if rm == hw(RAX) && !short {
            self.accumulator_opcode(sz, n << 3 | 4);
        } else {
            let opcode = if short { 0x83 } else if sz == Sz::B { 0x80 } else { 0x81 };
            enc::rr(self.code, if sz == Sz::W { 0x66 } else { 0 }, sz == Sz::Q, opcode, n, rm, if sz == Sz::B { 2 } else { 0 });
        }
        self.sized_imm(if short { Sz::B } else { sz }, imm);
    }
    /// AL/AX/EAX/RAX immediate forms omit the ModRM byte.
    fn accumulator_opcode(&mut self, sz: Sz, byte_opcode: u8) {
        match sz {
            Sz::W => self.b(0x66),
            Sz::Q => self.b(0x48),
            _ => {}
        }
        self.b(byte_opcode + u8::from(sz != Sz::B));
    }
    fn sized_imm(&mut self, sz: Sz, imm: i32) {
        match sz {
            Sz::B => enc::imm8(self.code, imm),
            Sz::W => enc::imm16(self.code, imm),
            Sz::L | Sz::Q => enc::imm32(self.code, imm),
        }
    }
    /// `op r, [m]` of the classic ALU group.
    fn grp1_rm(&mut self, n: u8, sz: Sz, reg: u8, m: Mem) {
        self.last_flags = None;
        let (pfx, opc) = match sz {
            Sz::B => (0, n << 3 | 2),
            Sz::W => (0x66, n << 3 | 3),
            _ => (0, n << 3 | 3),
        };
        enc::rm(self.code, pfx, sz == Sz::Q, opc as u32, reg, m, sz == Sz::B);
    }
    /// `op [m], r` of the classic ALU group.
    fn grp1_mr(&mut self, n: u8, sz: Sz, m: Mem, reg: u8) {
        let (pfx, opc) = match sz {
            Sz::B => (0, n << 3),
            Sz::W => (0x66, n << 3 | 1),
            _ => (0, n << 3 | 1),
        };
        enc::rm(self.code, pfx, sz == Sz::Q, opc as u32, reg, m, sz == Sz::B);
    }
    fn grp1_mi(&mut self, n: u8, sz: Sz, m: Mem, imm: i32) {
        match sz {
            Sz::B => {
                enc::rm(self.code, 0, false, 0x80, n, m, false);
                enc::imm8(self.code, imm);
            }
            _ => {
                let pfx = if sz == Sz::W { 0x66 } else { 0 };
                let short = if sz == Sz::W {
                    (-128..=127).contains(&i32::from(imm as i16))
                } else {
                    (-128..=127).contains(&imm)
                };
                if short {
                    enc::rm(self.code, pfx, sz == Sz::Q, 0x83, n, m, false);
                    enc::imm8(self.code, imm);
                } else {
                    enc::rm(self.code, pfx, sz == Sz::Q, 0x81, n, m, false);
                    if sz == Sz::W { enc::imm16(self.code, imm) } else { enc::imm32(self.code, imm) }
                }
            }
        }
    }
    fn alu_ri(&mut self, op: AluOp, sz: Sz, dst: u8, imm: i32) {
        if op == AluOp::Imul {
            self.imul_rri(sz, dst, dst, imm);
        } else {
            self.grp1_ri(op as u8, sz, dst, imm);
        }
    }
    fn imul_rri(&mut self, sz: Sz, dst: u8, src: u8, imm: i32) {
        if (-128..=127).contains(&imm) {
            enc::rr(self.code, 0, sz == Sz::Q, 0x6B, dst, src, 0);
            enc::imm8(self.code, imm);
        } else {
            enc::rr(self.code, 0, sz == Sz::Q, 0x69, dst, src, 0);
            enc::imm32(self.code, imm);
        }
    }
    fn lea(&mut self, sz: Sz, d: u8, m: Mem) {
        // `lea d, [b]` (4 bytes with rsp, r12 or r13 as base) is `mov d, b`.
        if m.base != enc::NONE && m.base & 7 >= 4 && m.index == enc::NONE && m.disp == 0 && m.base != d {
            self.mov_rr(if sz == Sz::Q { Sz::Q } else { Sz::L }, d, m.base);
            return;
        }
        enc::rm(self.code, 0, sz == Sz::Q, 0x8D, d, m, false);
    }
    /// 64-bit load / store of a GPR.
    fn load64(&mut self, d: u8, m: Mem) {
        enc::rm(self.code, 0, true, 0x8B, d, m, false);
    }
    fn store64(&mut self, s: u8, m: Mem) {
        enc::rm(self.code, 0, true, 0x89, s, m, false);
    }
    /// Returns the displacement offset for a RIP-relative operand.
    fn load_reg(&mut self, op: LoadOp, d: u8, m: Mem) -> usize {
        match op {
            LoadOp::U8 => enc::rm(self.code, 0, false, 0x0FB6, d, m, false),
            LoadOp::U16 => enc::rm(self.code, 0, false, 0x0FB7, d, m, false),
            LoadOp::U32 => enc::rm(self.code, 0, false, 0x8B, d, m, false),
            LoadOp::S8L => enc::rm(self.code, 0, false, 0x0FBE, d, m, false),
            LoadOp::S8Q => enc::rm(self.code, 0, true, 0x0FBE, d, m, false),
            LoadOp::S16L => enc::rm(self.code, 0, false, 0x0FBF, d, m, false),
            LoadOp::S16Q => enc::rm(self.code, 0, true, 0x0FBF, d, m, false),
            LoadOp::S32Q => enc::rm(self.code, 0, true, 0x63, d, m, false),
            LoadOp::Q64 => enc::rm(self.code, 0, true, 0x8B, d, m, false),
            LoadOp::Be32 => enc::rm(self.code, 0, false, 0x0F38F0, d, m, false),
            LoadOp::Be64 => enc::rm(self.code, 0, true, 0x0F38F0, d, m, false),
            LoadOp::F16 => {
                let at = enc::rm(self.code, 0, false, 0x0FB7, R11H, m, false);
                self.movdq_to_xmm(false, d, R11H);
                at
            }
            LoadOp::F32 => self.sse_m(sse::MOVSS, d, m),
            LoadOp::F64 => self.sse_m(sse::MOVSD, d, m),
            LoadOp::V128 => self.sse_m(sse::MOVUPS, d, m),
            LoadOp::V256 => self.vmovups256_ld(d, m),
            LoadOp::V512 => self.vmovdqu512_ld(d, m),
            LoadOp::Z32x2 => self.sse_m(sse::PMOVZXDQ, d, m),
        }
    }

    /// Store of the low `sz` bytes of a GPR.
    fn store(&mut self, sz: Sz, s: u8, m: Mem) {
        match sz {
            Sz::B => enc::rm(self.code, 0, false, 0x88, s, m, true),
            Sz::W => enc::rm(self.code, 0x66, false, 0x89, s, m, false),
            Sz::L => enc::rm(self.code, 0, false, 0x89, s, m, false),
            Sz::Q => enc::rm(self.code, 0, true, 0x89, s, m, false),
        };
    }
    /// Zero-extending load of `sz` bytes.
    fn loadz(&mut self, sz: Sz, d: u8, m: Mem) {
        match sz {
            Sz::B => enc::rm(self.code, 0, false, 0x0FB6, d, m, false),
            Sz::W => enc::rm(self.code, 0, false, 0x0FB7, d, m, false),
            Sz::L => enc::rm(self.code, 0, false, 0x8B, d, m, false),
            Sz::Q => enc::rm(self.code, 0, true, 0x8B, d, m, false),
        };
    }
    fn store_imm(&mut self, sz: Sz, m: Mem, imm: i32) {
        match sz {
            Sz::B => {
                enc::rm(self.code, 0, false, 0xC6, 0, m, false);
                enc::imm8(self.code, imm);
            }
            Sz::W => {
                enc::rm(self.code, 0x66, false, 0xC7, 0, m, false);
                enc::imm16(self.code, imm);
            }
            _ => {
                enc::rm(self.code, 0, sz == Sz::Q, 0xC7, 0, m, false);
                enc::imm32(self.code, imm);
            }
        }
    }
    /// Picks an intra-block known-zero hardware GPR (`0..15`, never RSP),
    /// preferring `r0..r3` for 8-bit stores (no REX) and `r0..r7` otherwise.
    fn pick_zero_reg(&self, sz: Sz) -> Option<u8> {
        let mut m = self.zero_regs & !(1u16 << 4);
        if self.scratch_busy {
            m &= !(1u16 << R11H);
        }
        if m == 0 {
            return None;
        }
        if sz == Sz::B && (m & 0x000F) != 0 {
            return Some((m & 0x000F).trailing_zeros() as u8);
        }
        if (m & 0x00FF) != 0 {
            return Some((m & 0x00FF).trailing_zeros() as u8);
        }
        Some(m.trailing_zeros() as u8)
    }

    /// Picks an intra-block known-zero hardware XMM/YMM register (`0..15`),
    /// preferring `xmm0..xmm7` for 2-byte `0xC5` VEX encoding.
    fn pick_zero_xmm(&self) -> Option<u8> {
        let mut m = self.zero_xmms;
        if self.xscratch_busy {
            m &= !(1u16 << self.frame.xscratch);
        }
        if m == 0 {
            None
        } else {
            Some(m.trailing_zeros() as u8)
        }
    }

    fn reset_gpr_state(&mut self) {
        self.compress_mask = None;
        self.xscratch_mask = None;
        self.r11_const = None;
        self.zero_regs = 0;
        self.u8_regs = 0;
        self.u32_regs = 0;
        self.zero_xmms = 0;
        self.zero_hi64_xmms = 0;
        self.zero_hi128_xmms = 0;
        self.reg_const = [None; 16];
        self.reg_eq = [0; 16];
        self.vec_eq = [0; 16];
        self.last_flags = None;
    }

    fn clear_vec_eq(&mut self, r: u8) {
        let mut peers = self.vec_eq[r as usize];
        self.vec_eq[r as usize] = 0;
        let bit = !(1u16 << r);
        while peers != 0 {
            let k = peers.trailing_zeros() as usize;
            self.vec_eq[k] &= bit;
            peers &= peers - 1;
        }
    }

    /// Records a full-width vector copy `d <- s` (`xmm0..xmm15`, excluding
    /// `frame.xscratch`) in `vec_eq` and updates `zero_hi128_xmms`
    /// (`wave19_edge_hoist_bzhi_xmm_eq.lean` §3 T20–T23).
    fn copy_vec_eq(&mut self, d: u8, s: u8) {
        if d == s {
            return;
        }
        self.clear_vec_eq(d);
        let xs = self.frame.xscratch;
        if d != xs && s != xs {
            let cl = (self.vec_eq[s as usize] | (1u16 << s))
                & !(1u16 << d)
                & !(1u16 << xs);
            self.vec_eq[d as usize] = cl;
            let mask = 1u16 << d;
            let mut m = cl;
            while m != 0 {
                let k = m.trailing_zeros() as usize;
                self.vec_eq[k] |= mask;
                m &= m - 1;
            }
        }
        if !self.frame.ymm && !self.frame.zmm {
            if self.frame.avx {
                self.zero_hi128_xmms |= 1u16 << d;
            }
        } else if (self.zero_hi128_xmms & (1u16 << s)) != 0 {
            self.zero_hi128_xmms |= 1u16 << d;
        } else {
            self.zero_hi128_xmms &= !(1u16 << d);
        }
    }

    /// True iff a full-width vector move `d <- s` (`xmm0..xmm15`) is a bit-exact
    /// no-op across all architectural vector bits (`wave19` §3 T20, T21, T23).
    fn can_elide_vmov(&self, d: u8, s: u8) -> bool {
        if !peepholes() || d == s {
            return false;
        }
        let xs = self.frame.xscratch;
        if d == xs || s == xs || (self.vec_eq[d as usize] & (1u16 << s)) == 0 {
            return false;
        }
        // In 128-bit AVX mode, `vmovaps xmmD, xmmS` zeroes `d[128..511]`, so
        // elision requires `d[128..511] == 0` (`zero_hi128_xmms`, T20/T23).
        if !self.frame.ymm && !self.frame.zmm && self.frame.avx {
            (self.zero_hi128_xmms & (1u16 << d)) != 0
        } else {
            true
        }
    }

    fn clear_gpr_eq(&mut self, r: u8) {
        let mut peers = self.reg_eq[r as usize];
        self.reg_eq[r as usize] = 0;
        let bit = !(1u16 << r);
        while peers != 0 {
            let k = peers.trailing_zeros() as usize;
            self.reg_eq[k] &= bit;
            peers &= peers - 1;
        }
    }

    fn invalidate_last_flags_reg(&mut self, hw_reg: u8) {
        if let Some(lf) = self.last_flags {
            let hit = match lf {
                MInst::Cmp { rn, rm, .. } | MInst::Test { rn, rm, .. } => {
                    hw(rn.to_preg()) == hw_reg || hw(rm.to_preg()) == hw_reg
                }
                MInst::CmpImm { rn, .. } | MInst::TestImm { rn, .. } => hw(rn.to_preg()) == hw_reg,
                _ => true,
            };
            if hit {
                self.last_flags = None;
            }
        }
    }

    fn clear_gpr_known(&mut self, d: u8) {
        let bit = !(1u16 << d);
        self.zero_regs &= bit;
        self.u8_regs &= bit;
        self.u32_regs &= bit;
        self.reg_const[d as usize] = None;
        self.clear_gpr_eq(d);
        self.invalidate_last_flags_reg(d);
    }

    fn set_gpr_const(&mut self, d: u8, v: u64) {
        self.invalidate_last_flags_reg(d);
        self.clear_gpr_eq(d);
        if d == RSPH {
            self.clear_gpr_known(d);
            return;
        }
        let bit = 1u16 << d;
        if v == 0 {
            self.zero_regs |= bit;
        } else {
            self.zero_regs &= !bit;
        }
        if v <= 0xFF {
            self.u8_regs |= bit;
        } else {
            self.u8_regs &= !bit;
        }
        if v <= 0xFFFF_FFFF {
            self.u32_regs |= bit;
        } else {
            self.u32_regs &= !bit;
        }
        self.reg_const[d as usize] = Some(v);
        if d != R11H {
            let mut cl = 0u16;
            for (k, &cv) in self.reg_const.iter().enumerate() {
                let kh = k as u8;
                if kh != d && kh != RSPH && kh != R11H && cv == Some(v) {
                    cl |= 1u16 << kh;
                }
            }
            if cl != 0 {
                self.reg_eq[d as usize] = cl;
                let mut m = cl;
                while m != 0 {
                    let k = m.trailing_zeros() as usize;
                    self.reg_eq[k] |= bit;
                    m &= m - 1;
                }
            }
        }
    }

    fn copy_gpr_known(&mut self, d: u8, s: u8) {
        if d == s || (peepholes() && (self.reg_eq[d as usize] & (1u16 << s)) != 0) {
            return;
        }
        self.invalidate_last_flags_reg(d);
        self.clear_gpr_eq(d);
        if d == RSPH {
            self.clear_gpr_known(d);
            return;
        }
        let mask = 1u16 << d;
        if (self.zero_regs & (1u16 << s)) != 0 {
            self.zero_regs |= mask;
        } else {
            self.zero_regs &= !mask;
        }
        if (self.u8_regs & (1u16 << s)) != 0 {
            self.u8_regs |= mask;
        } else {
            self.u8_regs &= !mask;
        }
        if (self.u32_regs & (1u16 << s)) != 0 {
            self.u32_regs |= mask;
        } else {
            self.u32_regs &= !mask;
        }
        self.reg_const[d as usize] = self.reg_const[s as usize];
        if s != RSPH && d != R11H && s != R11H {
            let cl = (self.reg_eq[s as usize] | (1u16 << s))
                & !(1u16 << d)
                & !(1u16 << RSPH)
                & !(1u16 << R11H);
            self.reg_eq[d as usize] = cl;
            let mut m = cl;
            while m != 0 {
                let k = m.trailing_zeros() as usize;
                self.reg_eq[k] |= mask;
                m &= m - 1;
            }
        }
    }

    /// Picks a hardware GPR (`0..15`, never `RSP`, never `R11` if forbidden/busy)
    /// holding exact 64-bit constant `v`, preferring low registers `0..8`.
    fn pick_const_reg(&self, v: u64, forbid_r11: bool) -> Option<u8> {
        let mut best: Option<u8> = None;
        for (idx, &c) in self.reg_const.iter().enumerate() {
            let r = idx as u8;
            if r == RSPH || (r == R11H && (forbid_r11 || self.scratch_busy)) {
                continue;
            }
            if c == Some(v) {
                if r < 8 {
                    return Some(r);
                }
                if best.is_none() {
                    best = Some(r);
                }
            }
        }
        best
    }

    /// Picks a hardware GPR whose low 32 bits equal `v32` (for 32-bit `StoreImm`).
    fn pick_const_low32_reg(&self, v32: u32, forbid_r11: bool) -> Option<u8> {
        let target = u64::from(v32);
        let mut best: Option<u8> = None;
        for (idx, &c) in self.reg_const.iter().enumerate() {
            let r = idx as u8;
            if r == RSPH || (r == R11H && (forbid_r11 || self.scratch_busy)) {
                continue;
            }
            if let Some(cv) = c && (cv & 0xffff_ffff) == target {
                if r < 8 {
                    return Some(r);
                }
                if best.is_none() {
                    best = Some(r);
                }
            }
        }
        best
    }

    /// Picks a cached constant GPR `s` strictly shorter than an immediate operand
    /// for `CmpMemImm` / `AluMemImm` (`wave11_edit_fwd_memconst_and_bitmut.lean` §2,
    /// Theorems 5-7).
    fn pick_const_for_mem_op(&self, sz: Sz, imm: i32, m: Mem) -> Option<u8> {
        let forbid_r11 = m.base == R11H || m.index == R11H;
        let mem_has_rex = (m.base != enc::NONE && m.base >= 8) || (m.index != enc::NONE && m.index >= 8);
        match sz {
            Sz::Q => self.pick_const_reg(imm as i64 as u64, forbid_r11),
            Sz::L => {
                let s = self.pick_const_low32_reg(imm as u32, forbid_r11)?;
                let fits_imm8 = (-128..=127).contains(&imm);
                (!fits_imm8 || s < 8 || mem_has_rex).then_some(s)
            }
            Sz::W => {
                let target = u64::from(imm as u16);
                let fits_imm8 = (-128..=127).contains(&i32::from(imm as i16));
                let mut best: Option<u8> = None;
                for (idx, &c) in self.reg_const.iter().enumerate() {
                    let r = idx as u8;
                    if r == RSPH || (r == R11H && (forbid_r11 || self.scratch_busy)) {
                        continue;
                    }
                    if let Some(cv) = c && (cv & 0xFFFF) == target {
                        if r < 8 {
                            return Some(r);
                        }
                        if best.is_none() {
                            best = Some(r);
                        }
                    }
                }
                let s = best?;
                (!fits_imm8 || s < 8 || mem_has_rex).then_some(s)
            }
            Sz::B => {
                let target = u64::from(imm as u8);
                let mut best: Option<u8> = None;
                for (idx, &c) in self.reg_const.iter().enumerate() {
                    let r = idx as u8;
                    if r == RSPH || (r == R11H && (forbid_r11 || self.scratch_busy)) {
                        continue;
                    }
                    if let Some(cv) = c && (cv & 0xFF) == target {
                        if r < 4 {
                            return Some(r);
                        }
                        if best.is_none() {
                            best = Some(r);
                        }
                    }
                }
                let s = best?;
                (s < 4 || mem_has_rex).then_some(s)
            }
        }
    }

    fn canon_flag_inst(mi: &MInst) -> Option<MInst> {
        match *mi {
            MInst::Cmp { sz, rn, rm } => Some(MInst::Cmp { sz, rn, rm }),
            MInst::CmpImm { sz, rn, imm: 0 } => Some(MInst::Test { sz, rn, rm: rn }),
            MInst::CmpImm { sz, rn, imm } => Some(MInst::CmpImm { sz, rn, imm }),
            MInst::Test { sz, rn, rm } => Some(MInst::Test { sz, rn, rm }),
            MInst::TestImm { sz, rn, imm } => Some(MInst::TestImm { sz, rn, imm }),
            _ => None,
        }
    }

    fn matches_last_flags(&self, mi: &MInst) -> bool {
        let Some(lf) = self.last_flags else { return false };
        let Some(c) = Self::canon_flag_inst(mi) else { return false };
        if lf == c {
            return true;
        }
        if let (MInst::Test { sz: s1, rn: a1, rm: b1 }, MInst::Test { sz: s2, rn: a2, rm: b2 }) = (lf, c) {
            return s1 == s2 && a1 == b2 && b1 == a2;
        }
        false
    }

    /// Updates `zero_regs`, `u8_regs`, `u32_regs`, `reg_const`, `last_flags`, and
    /// `zero_xmms` after emitting `mi`, using a strict positive whitelist
    /// (`wave7_spill_zero_and_bits.lean` §2.3 & §3.3, `wave8_narrow_forward_and_bits.lean` §3,
    /// `wave9_bt_hoist_fallthrough_const.lean` §3-4).
    fn update_zero_after_inst(&mut self, mi: &MInst) {
        match *mi {
            MInst::CondBr { .. } | MInst::Jump { .. } => {
                // Branches preserve all GPRs, XMMs, and RFLAGS along fallthrough
                // (`wave9_bt_hoist_fallthrough_const.lean` §3.1).
            }
            MInst::Call { .. } | MInst::CallInd { .. } | MInst::CallIndMem { .. } => {
                self.last_flags = None;
                if let Some(clob) = mi.clobbers(self.infos) {
                    for p in clob.iter() {
                        if !is_xmm(p) {
                            self.clear_gpr_known(hw(p));
                        } else if !is_upper(p) {
                            let x = hw(p);
                            self.zero_xmms &= !(1u16 << x);
                            self.zero_hi64_xmms &= !(1u16 << x);
                            self.clear_vec_eq(x);
                        }
                    }
                    // Callees may clobber upper 128..511 bits even on Win64 callee-saved XMMs.
                    self.zero_hi128_xmms = 0;
                    if self.frame.ymm || self.frame.zmm {
                        self.vec_eq = [0; 16];
                    }
                    self.clear_gpr_known(R11H);
                    self.zero_xmms &= !(1u16 << self.frame.xscratch);
                    self.zero_hi64_xmms &= !(1u16 << self.frame.xscratch);
                } else {
                    self.reset_gpr_state();
                }
            }
            MInst::Mov { rd, rm } => {
                self.copy_gpr_known(hw(rd.to_preg()), hw(rm.to_preg()));
            }
            MInst::MovImm { sz, rd, value } => {
                let d = hw(rd.to_preg());
                let v = if sz == Sz::L { value & 0xffff_ffff } else { value };
                self.set_gpr_const(d, v);
            }
            MInst::VMov { rd, rn } => {
                let (dp, np) = (rd.to_preg(), rn.to_preg());
                if !is_upper(dp) {
                    let d = hw(dp);
                    if !is_upper(np) {
                        let s = hw(np);
                        if (self.zero_xmms & (1u16 << s)) != 0 {
                            self.zero_xmms |= 1u16 << d;
                        } else {
                            self.zero_xmms &= !(1u16 << d);
                        }
                        if (self.zero_hi64_xmms & (1u16 << s)) != 0 {
                            self.zero_hi64_xmms |= 1u16 << d;
                        } else {
                            self.zero_hi64_xmms &= !(1u16 << d);
                        }
                        self.copy_vec_eq(d, s);
                    } else {
                        self.zero_xmms &= !(1u16 << d);
                        self.zero_hi64_xmms &= !(1u16 << d);
                        self.clear_vec_eq(d);
                        if !self.frame.ymm && !self.frame.zmm && self.frame.avx {
                            self.zero_hi128_xmms |= 1u16 << d;
                        } else {
                            self.zero_hi128_xmms &= !(1u16 << d);
                        }
                    }
                }
            }
            MInst::FMov { rd, rn } => {
                let (dp, np) = (rd.to_preg(), rn.to_preg());
                if !is_upper(dp) {
                    let d = hw(dp);
                    self.zero_xmms &= !(1u16 << d);
                    self.zero_hi64_xmms &= !(1u16 << d);
                    if !self.frame.ymm && !self.frame.zmm && !is_upper(np) {
                        self.copy_vec_eq(d, hw(np));
                    } else {
                        self.clear_vec_eq(d);
                        if self.frame.avx {
                            self.zero_hi128_xmms |= 1u16 << d;
                        } else {
                            self.zero_hi128_xmms &= !(1u16 << d);
                        }
                    }
                }
            }
            MInst::VConst { rd, bits } => {
                let dp = rd.to_preg();
                if !is_upper(dp) {
                    let d = hw(dp);
                    self.clear_vec_eq(d);
                    if bits == [0, 0] {
                        self.zero_xmms |= 1u16 << d;
                    } else {
                        self.zero_xmms &= !(1u16 << d);
                    }
                    if self.frame.avx {
                        self.zero_hi128_xmms |= 1u16 << d;
                    }
                }
            }
            MInst::VConst256 { rd, bits } => {
                let dp = rd.to_preg();
                if !is_upper(dp) {
                    let d = hw(dp);
                    self.clear_vec_eq(d);
                    if bits == [0, 0, 0, 0] {
                        self.zero_xmms |= 1u16 << d;
                        if self.frame.avx {
                            self.zero_hi128_xmms |= 1u16 << d;
                        }
                    } else {
                        self.zero_xmms &= !(1u16 << d);
                        self.zero_hi128_xmms &= !(1u16 << d);
                    }
                }
            }
            MInst::FConst { sz, rd, bits } => {
                let dp = rd.to_preg();
                if !is_upper(dp) {
                    let d = hw(dp);
                    self.clear_vec_eq(d);
                    let b = match sz {
                        FSz::H => bits & 0xffff,
                        FSz::S => bits & 0xffff_ffff,
                        FSz::D => bits,
                    };
                    if b == 0 {
                        self.zero_xmms |= 1u16 << d;
                    } else {
                        self.zero_xmms &= !(1u16 << d);
                    }
                    if self.frame.avx {
                        self.zero_hi128_xmms |= 1u16 << d;
                    }
                }
            }
            MInst::StoreImm { .. }
            | MInst::Store { .. }
            | MInst::Load { .. }
            | MInst::LoadSymbol { .. }
            | MInst::LoadTable { .. }
            | MInst::LoadFs { .. }
            | MInst::TlsLoad { .. }
            | MInst::TlsStore { .. }
            | MInst::Lea { .. }
            | MInst::LeaIndex { .. }
            | MInst::StackAddr { .. }
            | MInst::SymbolAddr { .. }
            | MInst::Ext { .. }
            | MInst::Cmp { .. }
            | MInst::CmpImm { .. }
            | MInst::CmpMem { .. }
            | MInst::CmpMemRev { .. }
            | MInst::CmpMemImm { .. }
            | MInst::Test { .. }
            | MInst::TestImm { .. }
            | MInst::TestMem { .. }
            | MInst::TestMemImm { .. }
            | MInst::Bt { .. }
            | MInst::BtImm { .. }
            | MInst::FCmp { .. }
            | MInst::FCmpMem { .. }
            | MInst::VTest { .. }
            | MInst::Alu { .. }
            | MInst::AluImm { .. }
            | MInst::AluMem { .. }
            | MInst::AluMemImm { .. }
            | MInst::AluMemReg { .. }
            | MInst::Un { .. }
            | MInst::Shift { .. }
            | MInst::ShiftImm { .. }
            | MInst::DoubleShift { .. }
            | MInst::ImulMemImm { .. }
            | MInst::Bmi { .. }
            | MInst::BmiUn { .. }
            | MInst::Rorx { .. }
            | MInst::Crc32 { .. }
            | MInst::Crc32Mem { .. }
            | MInst::Bit { .. }
            | MInst::BitMutImm { .. }
            | MInst::Setcc { .. }
            | MInst::SbbMask { .. }
            | MInst::Cmov { .. }
            | MInst::FCmov { .. }
            | MInst::VAlu { .. }
            | MInst::VPsadbwZero { .. }
            | MInst::VAluImm { .. }
            | MInst::VAluMem { .. }
            | MInst::VAluPool { .. }
            | MInst::VAluPoolV { .. }
            | MInst::VUn { .. }
            | MInst::VUnImm { .. }
            | MInst::VUnMem { .. }
            | MInst::VShiftImm { .. }
            | MInst::VInsr { .. }
            | MInst::VExtr { .. }
            | MInst::VExtrHiF64 { .. }
            | MInst::VMovmsk { .. }
            | MInst::VConcat { .. }
            | MInst::VConcatMem { .. }
            | MInst::VHalfHi { .. }
            | MInst::VHalfHiStore { .. }
            | MInst::VexAlu256 { .. }
            | MInst::VexAluImm256 { .. }
            | MInst::VexAluMem256 { .. }
            | MInst::VexAluPool256 { .. }
            | MInst::VexUn256 { .. }
            | MInst::VexUnImm256 { .. }
            | MInst::VexUnMem256 { .. }
            | MInst::VexShiftImm256 { .. }
            | MInst::VexBlendv { .. }
            | MInst::VexBlendv256 { .. }
            | MInst::VexMovmsk256 { .. }
            | MInst::VexPtest256 { .. }
            | MInst::VexBroadcastMem { .. }
            | MInst::VexBroadcastSym { .. }
            | MInst::Fma { .. }
            | MInst::FNegAbs { .. }
            | MInst::FCopysign { .. }
            | MInst::FMinMax { .. }
            | MInst::IntToF { .. }
            | MInst::CvtFToSi { .. }
            | MInst::GprToXmm { .. }
            | MInst::XmmToGpr { .. }
            | MInst::F16Cvt { .. }
            | MInst::Prefetch { .. } => {
                let old_u8 = self.u8_regs;
                let old_u32 = self.u32_regs;
                let old_flags = self.last_flags;
                let mut tmp = *mi;
                let infos = self.infos;
                let mut clr_g = 0u16;
                let mut clr_x = 0u16;
                tmp.visit_operands(infos, &mut |r, k| {
                    if k != OperandKind::Use {
                        let p = r.to_preg();
                        if !is_xmm(p) {
                            clr_g |= 1u16 << hw(p);
                        } else if !is_upper(p) {
                            clr_x |= 1u16 << hw(p);
                        }
                    }
                });
                if let Some(clob) = mi.clobbers(infos) {
                    for p in clob.iter() {
                        if !is_xmm(p) {
                            clr_g |= 1u16 << hw(p);
                        } else if !is_upper(p) {
                            clr_x |= 1u16 << hw(p);
                        }
                    }
                }
                let mut g = clr_g;
                while g != 0 {
                    let b = g.trailing_zeros() as u8;
                    self.clear_gpr_known(b);
                    g &= g - 1;
                }
                self.zero_xmms &= !clr_x;
                self.zero_hi64_xmms &= !clr_x;
                self.zero_hi128_xmms &= !clr_x;
                let mut x = clr_x;
                while x != 0 {
                    let b = x.trailing_zeros() as u8;
                    self.clear_vec_eq(b);
                    x &= x - 1;
                }
                if self.frame.avx {
                    // 128-bit VEX-encoded writes unconditionally zero bits `[511:128]`
                    // of `rd` (`wave19_edge_hoist_bzhi_xmm_eq.lean` §3 T20, T22).
                    let vex128_rd: Option<Reg> = match *mi {
                        MInst::VAlu { op, rd, .. }
                        | MInst::VAluImm { op, rd, .. }
                        | MInst::VAluMem { op, rd, .. }
                        | MInst::VAluPool { op, rd, .. }
                        | MInst::VAluPoolV { op, rd, wide: false, .. }
                        | MInst::VUn { op, rd, .. }
                        | MInst::VUnImm { op, rd, .. }
                        | MInst::VUnMem { op, rd, .. }
                            if vex128_kind(op).is_some() =>
                        {
                            Some(rd)
                        }
                        MInst::VShiftImm { rd, .. }
                        | MInst::VInsr { rd, .. }
                        | MInst::VHalfHi { rd, .. }
                        | MInst::VexBlendv { rd, .. }
                        | MInst::VPsadbwZero { wide256: false, rd, .. }
                        | MInst::GprToXmm { rd, .. }
                        | MInst::FNegAbs { rd, .. }
                        | MInst::FCopysign { rd, .. }
                        | MInst::FMinMax { rd, .. }
                        | MInst::IntToF { rd, .. } => Some(rd),
                        _ => None,
                    };
                    if let Some(rd) = vex128_rd {
                        let dp = rd.to_preg();
                        if !is_upper(dp) {
                            self.zero_hi128_xmms |= 1u16 << hw(dp);
                        }
                    }
                }
                if !r11_preserving(mi) {
                    self.clear_gpr_known(R11H);
                }
                if let Some(cf) = Self::canon_flag_inst(mi) {
                    self.last_flags = Some(cf);
                } else if !mi.keeps_flags() {
                    self.last_flags = None;
                }
                // Hardware zero-extending GPR producers (`wave8_narrow_forward_and_bits.lean` §3,
                // `wave10_continuity_copyeq_and_fold.lean` §3).
                match *mi {
                    MInst::Setcc { rd, .. }
                    | MInst::Bit { rd, .. }
                    | MInst::VExtr { size: 0, rd, .. }
                    | MInst::Ext { signed: false, from: Sz::B, rd, .. }
                    | MInst::Load { op: LoadOp::U8, rd, .. }
                    | MInst::LoadSymbol { op: LoadOp::U8, rd, .. }
                    | MInst::LoadTable { op: LoadOp::U8, rd, .. } => {
                        let d = hw(rd.to_preg());
                        self.u8_regs |= 1u16 << d;
                        self.u32_regs |= 1u16 << d;
                    }
                    MInst::Cmov { sz, cc, rd, rn, rm } => {
                        let eff_q = sz == Sz::Q;
                        let (d, x, y) = (hw(rd.to_preg()), hw(rn.to_preg()), hw(rm.to_preg()));
                        let flags_zero = |r: u8, req_q: bool| -> bool {
                            matches!(
                                old_flags,
                                Some(MInst::Test { sz: fsz, rn: a, rm: b })
                                    if a == b
                                        && hw(a.to_preg()) == r
                                        && if req_q {
                                            fsz == Sz::Q
                                        } else {
                                            matches!(fsz, Sz::L | Sz::Q)
                                        }
                            )
                        };
                        let rn_u8 = (old_u8 & (1u16 << x)) != 0 || (cc == Cc::E && flags_zero(x, eff_q));
                        let rm_u8 = (old_u8 & (1u16 << y)) != 0 || (cc == Cc::Ne && flags_zero(y, eff_q));
                        if rn_u8 && rm_u8 {
                            self.u8_regs |= 1u16 << d;
                            self.u32_regs |= 1u16 << d;
                        } else if !eff_q && (x != y || d != x || (old_u32 & (1u16 << x)) != 0) {
                            self.u32_regs |= 1u16 << d;
                        } else if eff_q {
                            let rn_u32 = (old_u32 & (1u16 << x)) != 0 || (cc == Cc::E && flags_zero(x, true));
                            let rm_u32 = (old_u32 & (1u16 << y)) != 0 || (cc == Cc::Ne && flags_zero(y, true));
                            if rn_u32 && rm_u32 {
                                self.u32_regs |= 1u16 << d;
                            }
                        }
                    }
                    MInst::ShiftImm { op: ShOp::Shr, sz: sz @ (Sz::L | Sz::Q), rd, rn, amt } => {
                        let (d, n) = (hw(rd.to_preg()), hw(rn.to_preg()));
                        let k = amt & if sz == Sz::Q { 63 } else { 31 };
                        if (sz == Sz::Q && k >= 56)
                            || (sz == Sz::L && k >= 24)
                            || ((old_u8 & (1u16 << n)) != 0 && (sz == Sz::Q || k != 0 || (old_u32 & (1u16 << n)) != 0))
                        {
                            self.u8_regs |= 1u16 << d;
                            self.u32_regs |= 1u16 << d;
                        } else if (sz == Sz::Q && (k >= 32 || (old_u32 & (1u16 << n)) != 0))
                            || (sz == Sz::L && k != 0)
                        {
                            self.u32_regs |= 1u16 << d;
                        }
                    }
                    MInst::AluImm { op: AluOp::And, sz: Sz::L | Sz::Q, rd, imm, .. } if (0..=0xFF).contains(&imm) => {
                        let d = hw(rd.to_preg());
                        self.u8_regs |= 1u16 << d;
                        self.u32_regs |= 1u16 << d;
                    }
                    MInst::AluImm { op: AluOp::Or | AluOp::Xor, sz: sz @ (Sz::L | Sz::Q), rd, rn, imm, .. } => {
                        let (d, n) = (hw(rd.to_preg()), hw(rn.to_preg()));
                        if (0..=0xFF).contains(&imm) && (old_u8 & (1u16 << n)) != 0 {
                            self.u8_regs |= 1u16 << d;
                            self.u32_regs |= 1u16 << d;
                        } else if sz == Sz::L || (imm >= 0 && (old_u32 & (1u16 << n)) != 0) {
                            self.u32_regs |= 1u16 << d;
                        }
                    }
                    MInst::Alu { op: AluOp::And, sz: sz @ (Sz::L | Sz::Q), rd, rn, rm, .. } => {
                        let (d, n, m) = (hw(rd.to_preg()), hw(rn.to_preg()), hw(rm.to_preg()));
                        if (old_u8 & (1u16 << n)) != 0 || (old_u8 & (1u16 << m)) != 0 {
                            self.u8_regs |= 1u16 << d;
                            self.u32_regs |= 1u16 << d;
                        } else if sz == Sz::L || (old_u32 & (1u16 << n)) != 0 || (old_u32 & (1u16 << m)) != 0 {
                            self.u32_regs |= 1u16 << d;
                        }
                    }
                    MInst::Alu { op: AluOp::Or | AluOp::Xor, sz: sz @ (Sz::L | Sz::Q), rd, rn, rm, .. } => {
                        let (d, n, m) = (hw(rd.to_preg()), hw(rn.to_preg()), hw(rm.to_preg()));
                        if (old_u8 & (1u16 << n)) != 0 && (old_u8 & (1u16 << m)) != 0 {
                            self.u8_regs |= 1u16 << d;
                            self.u32_regs |= 1u16 << d;
                        } else if sz == Sz::L || ((old_u32 & (1u16 << n)) != 0 && (old_u32 & (1u16 << m)) != 0) {
                            self.u32_regs |= 1u16 << d;
                        }
                    }
                    MInst::AluImm { op: AluOp::And, sz: Sz::Q, rd, imm, .. } if imm >= 0 => {
                        self.u32_regs |= 1u16 << hw(rd.to_preg());
                    }
                    MInst::Load { op, rd, .. }
                    | MInst::LoadSymbol { op, rd, .. }
                    | MInst::LoadTable { op, rd, .. }
                        if matches!(
                            op,
                            LoadOp::U16 | LoadOp::U32 | LoadOp::S8L | LoadOp::S16L | LoadOp::Be32
                        ) =>
                    {
                        self.u32_regs |= 1u16 << hw(rd.to_preg());
                    }
                    MInst::Ext { signed: false, rd, .. }
                    | MInst::Ext { to: Sz::L, rd, .. }
                    | MInst::Alu { sz: Sz::L, rd, .. }
                    | MInst::AluImm { sz: Sz::L, rd, .. }
                    | MInst::AluMem { sz: Sz::L, rd, .. }
                    | MInst::Un { sz: Sz::L, rd, .. }
                    | MInst::Lea { sz: Sz::L, rd, .. }
                    | MInst::LeaIndex { sz: Sz::L, rd, .. }
                    | MInst::ImulMemImm { sz: Sz::L, rd, .. }
                    | MInst::Bmi { sz: Sz::L, rd, .. }
                    | MInst::BmiUn { sz: Sz::L, rd, .. }
                    | MInst::Rorx { sz: Sz::L, rd, .. }
                    | MInst::Crc32 { rd, .. }
                    | MInst::Crc32Mem { rd, .. }
                    | MInst::VMovmsk { rd, .. }
                    | MInst::VexMovmsk256 { rd, .. }
                    | MInst::XmmToGpr { sz: Sz::W | Sz::L, rd, .. }
                    | MInst::CvtFToSi { isz: Sz::L, rd, .. } => {
                        self.u32_regs |= 1u16 << hw(rd.to_preg());
                    }
                    MInst::ShiftImm { sz: Sz::L, rd, amt, .. } if amt & 31 != 0 => {
                        self.u32_regs |= 1u16 << hw(rd.to_preg());
                    }
                    _ => {}
                }
                let preserves_xscratch = matches!(
                    mi,
                    MInst::StoreImm { .. }
                        | MInst::Store { .. }
                        | MInst::Load { .. }
                        | MInst::LoadSymbol { .. }
                        | MInst::LoadTable { .. }
                        | MInst::LoadFs { .. }
                        | MInst::TlsLoad { .. }
                        | MInst::TlsStore { .. }
                        | MInst::Lea { .. }
                        | MInst::LeaIndex { .. }
                        | MInst::StackAddr { .. }
                        | MInst::SymbolAddr { .. }
                        | MInst::Ext { .. }
                        | MInst::Cmp { .. }
                        | MInst::CmpImm { .. }
                        | MInst::CmpMem { .. }
                        | MInst::CmpMemRev { .. }
                        | MInst::CmpMemImm { .. }
                        | MInst::Test { .. }
                        | MInst::TestImm { .. }
                        | MInst::TestMem { .. }
                        | MInst::TestMemImm { .. }
                        | MInst::Bt { .. }
                        | MInst::BtImm { .. }
                        | MInst::FCmp { .. }
                        | MInst::FCmpMem { .. }
                        | MInst::VTest { .. }
                        | MInst::Alu { .. }
                        | MInst::AluImm { .. }
                        | MInst::AluMem { .. }
                        | MInst::AluMemImm { .. }
                        | MInst::AluMemReg { .. }
                        | MInst::Un { .. }
                        | MInst::Shift { .. }
                        | MInst::ShiftImm { .. }
                        | MInst::DoubleShift { .. }
                        | MInst::ImulMemImm { .. }
                        | MInst::Bmi { .. }
                        | MInst::BmiUn { .. }
                        | MInst::Rorx { .. }
                        | MInst::Crc32 { .. }
                        | MInst::Crc32Mem { .. }
                        | MInst::Bit { .. }
                        | MInst::BitMutImm { .. }
                        | MInst::Setcc { .. }
                        | MInst::SbbMask { .. }
                        | MInst::Cmov { .. }
                        | MInst::VPsadbwZero { .. }
                        | MInst::VUnImm { .. }
                        | MInst::VUnMem { .. }
                        | MInst::VExtr { .. }
                        | MInst::VExtrHiF64 { .. }
                        | MInst::VMovmsk { .. }
                        | MInst::VHalfHi { .. }
                        | MInst::VHalfHiStore { .. }
                        | MInst::VexAlu256 { .. }
                        | MInst::VexAluImm256 { .. }
                        | MInst::VexAluMem256 { .. }
                        | MInst::VexAluPool256 { .. }
                        | MInst::VexUn256 { .. }
                        | MInst::VexUnImm256 { .. }
                        | MInst::VexUnMem256 { .. }
                        | MInst::VexShiftImm256 { .. }
                        | MInst::VexMovmsk256 { .. }
                        | MInst::VexPtest256 { .. }
                        | MInst::VexBroadcastMem { .. }
                        | MInst::VexBroadcastSym { .. }
                        | MInst::GprToXmm { .. }
                        | MInst::XmmToGpr { .. }
                        | MInst::IntToF { .. }
                        | MInst::CvtFToSi { .. }
                        | MInst::Prefetch { .. }
                ) || (self.frame.avx
                    && match mi {
                        MInst::VAlu { op, .. } | MInst::VAluImm { op, .. } | MInst::VAluMem { op, .. } => {
                            vex128_kind(*op).is_some()
                        }
                        MInst::VShiftImm { .. } => true,
                        _ => false,
                    });
                if !preserves_xscratch {
                    self.zero_xmms &= !(1u16 << self.frame.xscratch);
                }
            }
            MInst::MemCopy256 { .. } => {
                let x = self.frame.xscratch;
                self.zero_xmms &= !(1u16 << x);
                self.zero_hi64_xmms &= !(1u16 << x);
                self.zero_hi128_xmms &= !(1u16 << x);
                self.clear_vec_eq(x);
            }
            MInst::U64ToF { rd, .. } => {
                let saved_zero_xmms = self.zero_xmms;
                let saved_hi64 = self.zero_hi64_xmms;
                let d = hw(rd.to_preg());
                self.reset_gpr_state();
                self.zero_xmms = saved_zero_xmms & !(1u16 << d);
                self.zero_hi64_xmms = saved_hi64 & !(1u16 << d);
            }
            _ => {
                self.reset_gpr_state();
            }
        }
        self.zero_regs &= !(1u16 << 4);
        self.u8_regs &= !(1u16 << 4);
        self.u32_regs &= !(1u16 << 4);
        self.reg_const[RSPH as usize] = None;
        if let Some(v) = self.r11_const && !self.scratch_busy {
            let bit = 1u16 << R11H;
            if v == 0 {
                self.zero_regs |= bit;
            } else {
                self.zero_regs &= !bit;
            }
            if v <= 0xFF {
                self.u8_regs |= bit;
            } else {
                self.u8_regs &= !bit;
            }
            if v <= 0xFFFF_FFFF {
                self.u32_regs |= bit;
            } else {
                self.u32_regs &= !bit;
            }
            self.reg_const[R11H as usize] = Some(v);
        } else if self.r11_const.is_some() {
            let bit = !(1u16 << R11H);
            self.zero_regs &= bit;
            self.u8_regs &= bit;
            self.u32_regs &= bit;
            self.reg_const[R11H as usize] = None;
        }
    }

    /// Emits `MInst::StoreImm`, reusing any intra-block known-zero GPR (`zero_regs`)
    /// or non-allocatable scratch `r11` across repeated same-constant stores within
    /// a basic block (`wave3_abi_and_opts.lean` §1, `wave7_spill_zero_and_bits.lean` §2).
    #[allow(clippy::too_many_arguments)]
    fn emit_store_imm_cached(
        &mut self,
        sz: Sz,
        imm: i32,
        mem: AMode,
        flags_live: bool,
        insts: &[MInst],
        dead_inst: &[bool],
        edits: &[forge_codegen::Edit],
        ek: usize,
        cur_i: u32,
        block_end: u32,
    ) {
        let m = self.amode(mem);
        if !peepholes() {
            self.store_imm(sz, m, imm);
            return;
        }
        if imm == 0 && let Some(z) = self.pick_zero_reg(sz) {
            self.store(sz, z, m);
            return;
        }
        let forbid_r11 = m.base == R11H || m.index == R11H;
        if sz == Sz::Q && let Some(s) = self.pick_const_reg(imm as i64 as u64, forbid_r11) {
            self.store(Sz::Q, s, m);
            return;
        }
        if sz == Sz::L && let Some(s) = self.pick_const_low32_reg(imm as u32, forbid_r11) {
            self.store(Sz::L, s, m);
            return;
        }
        if forbid_r11 {
            self.store_imm(sz, m, imm);
            return;
        }
        let val = imm as i64 as u64;
        if (matches!(sz, Sz::Q | Sz::L) && self.r11_const == Some(val))
            || (imm == 0 && self.r11_const == Some(0))
        {
            self.store(sz, R11H, m);
            return;
        }
        if !matches!(sz, Sz::Q | Sz::L) {
            self.store_imm(sz, m, imm);
            return;
        }
        const WINDOW: u32 = 16;
        let limit = block_end.min(cur_i + 1 + WINDOW);
        let mut scan_ek = ek;
        let mut extra_q = 0u32;
        let mut extra_l = 0u32;
        for j in (cur_i + 1)..limit {
            while scan_ek < edits.len() && edits[scan_ek].gap < j {
                scan_ek += 1;
            }
            let mut clobbered = false;
            while scan_ek < edits.len() && edits[scan_ek].gap == j {
                let e = edits[scan_ek];
                let fscratch = e.class != RegClass::Int;
                let may_clobber_r11 = (!fscratch && (e.to == Loc::Scratch || e.from == Loc::Scratch))
                    || e.to == Loc::Reg(R11)
                    || matches!(e.from, Loc::RematBase(..))
                    || (matches!(e.from, Loc::Stack(_)) && matches!(e.to, Loc::Stack(_)));
                if may_clobber_r11 {
                    clobbered = true;
                    break;
                }
                if let (Loc::Remat(v), Loc::Stack(_)) = (e.from, e.to) {
                    let di = self.remat_def[v as usize];
                    if let Some(MInst::MovImm { sz: msz, value, .. }) = insts.get(di as usize) {
                        let ev = if *msz == Sz::L { value & 0xffff_ffff } else { *value };
                        if ev == val {
                            extra_q += 1;
                        }
                    }
                }
                scan_ek += 1;
            }
            if clobbered {
                break;
            }
            if dead_inst.get(j as usize).copied().unwrap_or(false) {
                continue;
            }
            let nj = insts[j as usize];
            if !r11_preserving(&nj) {
                break;
            }
            if let MInst::StoreImm { sz: sz2, imm: imm2, mem: mem2 } = nj
                && imm2 == imm
            {
                let m2 = self.amode(mem2);
                if m2.base != R11H && m2.index != R11H {
                    match sz2 {
                        Sz::Q => extra_q += 1,
                        Sz::L => extra_l += 1,
                        _ => {}
                    }
                }
            }
        }
        if imm == 0 && !flags_live {
            if extra_q + extra_l >= 1 || (self.min_size && sz == Sz::Q) {
                self.grp1_rr(6, Sz::L, R11H, R11H);
                self.r11_const = Some(0);
                self.store(sz, R11H, m);
                return;
            }
        } else if sz == Sz::Q && extra_q >= 1 {
            let cfa_base = 8u32
                .saturating_add(8 * self.frame.saved.len() as u32)
                .saturating_add(self.frame.locals as u32);
            let can_push_pop = self.min_size
                && (self.frame.fp || (self.frame.needs_frame && self.frame.realign == 0 && self.frame.locals < u64::from(u32::MAX - 128)))
                && !self.frame.red_zone
                && !self.frame.win64
                && !self.frame.funclet
                && !self.in_pre_prologue;
            if can_push_pop && (-128..=127).contains(&imm) {
                self.b(0x6A);
                self.b(imm as i8 as u8);
                if !self.frame.fp {
                    self.cfi_rows.push((self.pos(), CfiRow::CfaOffset(cfa_base + 8)));
                }
                enc::op_plus_reg(self.code, false, 0x58, R11H);
                if !self.frame.fp {
                    self.cfi_rows.push((self.pos(), CfiRow::CfaOffset(cfa_base)));
                }
                self.r11_const = Some(val);
                self.store(sz, R11H, m);
                return;
            } else if imm == -1 && !flags_live {
                if self.min_size {
                    self.grp1_ri(1, Sz::Q, R11H, -1);
                } else {
                    self.grp1_rr(6, Sz::L, R11H, R11H);
                    enc::rr(self.code, 0, true, 0xF7, 2, R11H, 0);
                }
                self.r11_const = Some(val);
                self.store(sz, R11H, m);
                return;
            } else if imm > 0 {
                enc::op_plus_reg(self.code, false, 0xB8, R11H);
                enc::imm32(self.code, imm);
                self.r11_const = Some(val);
                self.store(sz, R11H, m);
                return;
            } else if extra_q >= 2 || self.min_size {
                enc::rr(self.code, 0, true, 0xC7, 0, R11H, 0);
                enc::imm32(self.code, imm);
                self.r11_const = Some(val);
                self.store(sz, R11H, m);
                return;
            }
        }
        self.store_imm(sz, m, imm);
    }
    fn push(&mut self, r: u8) {
        enc::op_plus_reg(self.code, false, 0x50, r);
    }
    fn pop(&mut self, r: u8) {
        enc::op_plus_reg(self.code, false, 0x58, r);
    }
    /// `setcc r8` (simple conditions only).
    fn setcc(&mut self, cc: Cc, r: u8) {
        enc::rr(self.code, 0, false, 0x0F90 + cc.enc() as u32, 0, r, 2);
    }
    fn cmov(&mut self, sz: Sz, cc: Cc, d: u8, s: u8) {
        enc::rr(self.code, 0, sz == Sz::Q, 0x0F40 + cc.enc() as u32, d, s, 0);
    }
    /// Short conditional jump to a local label bound later with [`Self::bind8`].
    fn jcc8(&mut self, cc: Cc) -> usize {
        self.b(0x70 + cc.enc());
        self.b(0);
        self.code.len()
    }
    fn jmp8(&mut self) -> usize {
        self.b(0xEB);
        self.b(0);
        self.code.len()
    }
    fn bind8(&mut self, j: usize) {
        let d = self.code.len() - j;
        debug_assert!(d < 128);
        self.code[j - 1] = d as u8;
    }
    fn jcc32(&mut self, cc: Cc) -> usize {
        self.b(0x0F);
        self.b(0x80 + cc.enc());
        enc::imm32(self.code, 0);
        self.code.len()
    }
    fn jmp32(&mut self) -> usize {
        self.b(0xE9);
        enc::imm32(self.code, 0);
        self.code.len()
    }
    fn bind32(&mut self, j: usize) {
        let d = (self.code.len() - j) as i32;
        self.code[j - 4..j].copy_from_slice(&d.to_le_bytes());
    }
    /// Short backward jump to `target`.
    fn jcc8_back(&mut self, cc: Cc, target: usize) {
        let d = target as i64 - (self.code.len() as i64 + 2);
        debug_assert!(d >= -128);
        self.b(0x70 + cc.enc());
        self.b(d as u8);
    }
    /// Jumps to local labels when the (possibly compound) condition holds;
    /// returns the jumps to bind.
    fn jump_if8(&mut self, cc: Cc) -> [usize; 2] {
        match cc {
            Cc::FNe => {
                let a = self.jcc8(Cc::Ne);
                let b = self.jcc8(Cc::P);
                [a, b]
            }
            Cc::FEq => {
                let over = self.jcc8(Cc::Ne);
                let a = self.jcc8(Cc::Np);
                self.bind8(over);
                [a, a]
            }
            c => {
                let a = self.jcc8(c);
                [a, a]
            }
        }
    }
    fn bind8s(&mut self, js: [usize; 2]) {
        self.bind8(js[0]);
        if js[1] != js[0] {
            self.bind8(js[1]);
        }
    }

    fn reloc(&mut self, at: usize, kind: RelocKind, target: RelocTarget, addend: i64) {
        self.relocs.push(Reloc { offset: at as u32, kind, target, addend });
    }

    #[inline]
    fn push_pool_fix(&mut self, at: usize, idx: u32, has_imm8: bool) {
        self.pool_fix.push((at as u32, idx, if has_imm8 { 5 } else { 4 }));
    }

    fn sse_pool(&mut self, op: SseOp, reg: u8, bits: u128, size: u32) {
        let idx = intern_literal(self.pool, bits, size);
        let at = self.sse_m(op, reg, Mem::rip());
        self.push_pool_fix(at, idx, false);
    }

    fn sse_pool3(&mut self, op: SseOp, reg: u8, vvvv: u8, bits: u128, size: u32) {
        let idx = intern_literal(self.pool, bits, size);
        let at = self.sse_m3(op, reg, vvvv, Mem::rip());
        self.push_pool_fix(at, idx, false);
    }

    fn finish_call(&mut self, start: u32, nounwind: bool) {
        if !nounwind {
            self.unwind_barriers.push(start);
        }
        self.call_offs.push(start);
        self.last_call = (start, self.pos() - start);
    }

    // ------------------------------------------------------------ frame

    /// Memory operand for the frame location `off` bytes above the final rsp.
    fn sp_mem(&self, off: i64) -> Mem {
        let f = self.frame;
        if f.fp && f.realign == 0 && !f.funclet {
            let d = off - (f.locals as i64 + 8 * f.saved.len() as i64) + i64::from(f.fp_bias);
            if (-128..=127).contains(&d) || (off > 127 && i32::try_from(d).is_ok()) {
                return Mem::base(RBPH, d as i32);
            }
        }
        let base_off = if f.red_zone { off - f.locals as i64 } else { off };
        Mem::base(RSPH, base_off as i32 + self.rsp_bias)
    }
    /// A stack slot: the parent's, from rbp, for an IR slot of a funclet.
    fn slot_mem(&self, slot: u32, off: i32) -> Mem {
        match self.frame.parent_slots.get(slot as usize) {
            Some(&p) => Mem::base(RBPH, (p as i64 + off as i64) as i32),
            None => self.sp_mem(self.slot_off[slot as usize] as i64 + off as i64),
        }
    }
    fn spill(&self, s: u32) -> Mem {
        self.sp_mem(self.frame.spill_off[s as usize] as i64)
    }
    fn amode(&self, m: AMode) -> Mem {
        match m {
            AMode::Base { base, disp } => Mem::base(hw(base.to_preg()), disp),
            AMode::Index { base, index, shift, disp } => {
                Mem { base: hw(base.to_preg()), index: hw(index.to_preg()), shift, disp }
            }
            AMode::Slot { slot, off } => self.slot_mem(slot, off),
            AMode::SlotIndex { slot, off, index, shift } => {
                let base = self.slot_mem(slot, off);
                Mem { index: hw(index.to_preg()), shift, ..base }
            }
            AMode::OutArg { off } => Mem::base(RSPH, off + self.rsp_bias),
            AMode::InArg { off } => {
                let f = self.frame;
                if f.fp {
                    Mem::base(RBPH, 16 + f.fp_bias + off)
                } else {
                    // Above the locals (0 in a red-zone leaf), the pushes and the return address
                    // (no locals nor pushes without a frame).
                    let below = if f.red_zone { 0 } else { f.locals as i32 } + 8 * f.saved.len() as i32;
                    Mem::base(RSPH, below + 8 + off + self.rsp_bias)
                }
            }
            AMode::Spill(s) => self.spill(s),
        }
    }

    fn prologue(&mut self) {
        let fr = self.frame;
        if !fr.needs_frame {
            return;
        }
        if fr.win64 {
            self.win64_prologue();
            return;
        }
        if !fr.fp {
            self.leaf_prologue();
            return;
        }
        // The DWARF CFI describes the frame on ELF, and on Mach-O the
        // frames compact unwind cannot represent.
        let record_cfi = !self.darwin || needs_dwarf_cfi(fr);
        self.push(RBPH);
        if record_cfi {
            let at = self.pos();
            self.cfi_rows.push((at, CfiRow::CfaOffset(16)));
            self.cfi_rows.push((at, CfiRow::Saved(6, 16))); // rbp = DWARF 6
        }
        self.lea(Sz::Q, RBPH, Mem::base(RSPH, -fr.fp_bias));
        if record_cfi {
            self.cfi_rows.push((self.pos(), CfiRow::CfaRbp(16 + fr.fp_bias as u32)));
        }
        for (j, &p) in fr.saved.iter().enumerate() {
            self.push(hw(p));
            if record_cfi {
                self.cfi_rows.push((self.pos(), CfiRow::Saved(dwarf_gpr(p), 16 + 8 * (j as u64 + 1))));
            }
        }
        let mut n = if fr.red_zone { 0 } else { fr.locals };
        // Stack-clash protection: rsp never moves more than a page below
        // the last address touched, so a large frame cannot jump over the
        // guard page into another mapping. The `push`es above and every
        // `call` touch the stack; the probes keep at most
        // `STACK_PROBE_MAX_UNPROBED` bytes untouched when the prologue ends.
        let page = u64::from(STACK_PROBE_PAGE);
        if n >= page {
            let pages = n / page;
            if pages <= 4 {
                for _ in 0..pages {
                    self.grp1_ri(5, Sz::Q, RSPH, STACK_PROBE_PAGE as i32);
                    self.probe_rsp();
                }
            } else {
                self.mov_ri(R11H, pages);
                let top = self.code.len();
                self.grp1_ri(5, Sz::Q, RSPH, STACK_PROBE_PAGE as i32);
                self.probe_rsp();
                let cnt_sz = if pages > u64::from(u32::MAX) { Sz::Q } else { Sz::L };
                self.grp1_ri(5, cnt_sz, R11H, 1);
                self.jcc8_back(Cc::Ne, top);
            }
            n -= pages * page;
        }
        if n > 0 {
            if n == 8 && fr.realign == 0 {
                // 1-byte `push rbp` adjusts rsp by 8 without a stack-engine
                // sync uop, without clobbering `rax` (variadic safety), and
                // without changing the rbp-based CFA.
                self.push(RBPH);
            } else if n == 128 {
                // `add rsp, -128` (4 bytes) vs `sub rsp, 128` (7 bytes).
                self.grp1_ri(0, Sz::Q, RSPH, -128);
            } else {
                self.grp1_ri(5, Sz::Q, RSPH, n as i32);
            }
        }
        // Realigning drops rsp by up to `realign - 16` more bytes.
        let slack = u64::from(fr.realign.saturating_sub(16));
        if n > 0 && n + slack > u64::from(STACK_PROBE_MAX_UNPROBED) {
            self.probe_rsp();
            n = 0;
        }
        if fr.realign > 0 {
            if fr.realign > STACK_PROBE_PAGE {
                // mov r11, rsp ; and rsp, -align ; then touch every page
                // from the old rsp down to the new one:
                // top: sub r11, 4096 ; cmp r11, rsp ; cmovbe r11, rsp
                //      test [r11], r11 ; cmp r11, rsp ; jne top
                self.mov_rr(Sz::Q, R11H, RSPH);
                self.grp1_ri(4, Sz::Q, RSPH, -(fr.realign as i32));
                let top = self.code.len();
                self.grp1_ri(5, Sz::Q, R11H, STACK_PROBE_PAGE as i32);
                self.grp1_rr(7, Sz::Q, R11H, RSPH);
                self.cmov(Sz::Q, Cc::Be, R11H, RSPH);
                enc::rm(self.code, 0, true, 0x85, R11H, Mem::base(R11H, 0), false);
                self.grp1_rr(7, Sz::Q, R11H, RSPH);
                self.jcc8_back(Cc::Ne, top);
            } else {
                self.grp1_ri(4, Sz::Q, RSPH, -(fr.realign as i32));
                if n + slack > u64::from(STACK_PROBE_MAX_UNPROBED) {
                    self.probe_rsp();
                }
            }
        }
        for &(reg, off) in &fr.saved_xmm {
            self.sse_m(sse::MOVUPS_ST, reg, self.sp_mem(i64::from(off)));
            // Apple's x86-64 libunwind rejects DWARF CFI register numbers > 16
            // (kMaxRegisterNumber == UNW_X86_64_RIP), so emit XMM CFI on ELF only.
            if record_cfi && !self.darwin {
                let dw = 17 + reg; // xmm0..15 = DWARF 17..32
                let row = if fr.realign == 0 {
                    CfiRow::Saved(dw, 16 + fr.locals + 8 * fr.saved.len() as u64 - u64::from(off))
                } else {
                    CfiRow::SavedAboveRsp(dw, off)
                };
                self.cfi_rows.push((self.pos(), row));
            }
        }
        if record_cfi {
            *self.prologue_end = self.pos();
        }
    }

    /// The prologue of a frame without a record (see [`Frame::fp`]): the
    /// pushes, then the locals, probed page by page as [`Self::prologue`]
    /// probes a framed allocation.
    fn leaf_prologue(&mut self) {
        let fr = self.frame;
        let mut cfa = 8u32;
        for &p in &fr.saved {
            self.push(hw(p));
            cfa += 8;
            let at = self.pos();
            self.cfi_rows.push((at, CfiRow::CfaOffset(cfa)));
            self.cfi_rows.push((at, CfiRow::Saved(dwarf_gpr(p), u64::from(cfa))));
        }
        if fr.locals > 0 && !fr.red_zone {
            let page = u64::from(STACK_PROBE_PAGE);
            let cfa_off = cfa + fr.locals as u32;
            if fr.locals == 8 {
                // One slot (often only the call alignment) is a `push`:
                // `sub rsp` after pushes costs a stack-engine sync and puts
                // an ALU result on the path of every later rsp access (the
                // call's return address, the pops), which deep recursion
                // pays on each level. The pushed value is never read.
                self.push(hw(RAX));
                self.cfi_rows.push((self.pos(), CfiRow::CfaOffset(cfa_off)));
            } else if fr.locals == 128 {
                self.grp1_ri(0, Sz::Q, RSPH, -128);
                self.cfi_rows.push((self.pos(), CfiRow::CfaOffset(cfa_off)));
            } else if fr.locals < page {
                self.grp1_ri(5, Sz::Q, RSPH, fr.locals as i32);
                self.cfi_rows.push((self.pos(), CfiRow::CfaOffset(cfa_off)));
                // Stack-clash protection: at most `STACK_PROBE_MAX_UNPROBED`
                // bytes below the last push stay untouched.
                if fr.locals > u64::from(STACK_PROBE_MAX_UNPROBED) {
                    self.probe_rsp();
                }
            } else {
                // Probe the pages below rsp strictly top-down without moving
                // rsp, then make the single rsp transition (and its CFI row)
                // atomically. Moving rsp page by page in a loop would leave
                // the rsp-based CFA wrong inside the loop, and starting at
                // rsp - locals would jump over a guard page. Addressing via a
                // negative offset in r11 touches only the emitter scratch
                // register (leaving r10 and all allocatable registers intact):
                //   mov r11, -4096
                // top:
                //   test [rsp + r11], r11
                //   sub r11, 4096
                //   cmp r11, -locals
                //   jge top
                //   sub rsp, locals
                debug_assert!(fr.locals < 65536);
                let step = STACK_PROBE_PAGE as i32;
                let neg_locals = -(fr.locals as i32);
                self.mov_ri(R11H, (-i64::from(step)) as u64);
                let top = self.code.len();
                let mem = Mem { base: RSPH, index: R11H, shift: 0, disp: 0 };
                enc::rm(self.code, 0, true, 0x85, R11H, mem, false);
                self.grp1_ri(5, Sz::Q, R11H, step);
                self.grp1_ri(7, Sz::Q, R11H, neg_locals);
                self.jcc8_back(Cc::Ge, top);
                self.grp1_ri(5, Sz::Q, RSPH, fr.locals as i32);
                self.cfi_rows.push((self.pos(), CfiRow::CfaOffset(cfa_off)));
                let rem = fr.locals % page;
                if rem > u64::from(STACK_PROBE_MAX_UNPROBED) {
                    self.probe_rsp();
                }
            }
        }
        *self.prologue_end = self.pos();
    }

    /// `test [rsp], esp`: touches the page at rsp (a guard page faults).
    fn probe_rsp(&mut self) {
        enc::rm(self.code, 0, false, 0x85, RSPH, Mem::base(RSPH, 0), false);
    }

    /// Encode unwind operations at the end of the instructions they describe.
    /// With a fixed rsp, unwind needs only the pushes and the stack allocation.
    fn win64_prologue(&mut self) {
        let fr = self.frame;
        let mut pushes = Vec::new();
        if fr.funclet {
            // mov [rsp+16], rdx: the parent's establisher frame, where
            // `__CxxFrameHandler3` looks for it from a catch funclet's
            // frame (`HandlerType::dispFrame`).
            enc::rm(self.code, 0, true, 0x89, hw(RDX), Mem::base(RSPH, 16), false);
        }
        self.push(RBPH);
        pushes.push([self.pos() as u8, RBPH << 4]); // UWOP_PUSH_NONVOL
        if !fr.funclet {
            self.mov_rr(Sz::Q, RBPH, RSPH);
        }
        for &reg in &fr.saved {
            self.push(hw(reg));
            pushes.push([self.pos() as u8, hw(reg) << 4]);
        }
        let size = fr.locals as u32;
        if size >= 4096 {
            self.mov_ri(hw(RAX), u64::from(size));
            self.unwind_barriers.push(self.pos());
            self.b(0xe8);
            let at = self.code.len();
            enc::imm32(self.code, 0);
            let probe = if fr.msvc { forge_codegen::LibCall::WinChkstkMsvc } else { forge_codegen::LibCall::WinChkstk };
            self.reloc(at, RelocKind::X86CallPc32, RelocTarget::LibCall(probe), 0);
        }
        if size != 0 {
            self.grp1_ri(5, Sz::Q, RSPH, size as i32);
        }
        let allocation_end = self.pos() as u8;
        let mut saves = Vec::new();
        for &(reg, off) in &fr.saved_xmm {
            self.sse_m(sse::MOVUPS_ST, reg, self.sp_mem(i64::from(off)));
            saves.push((self.pos() as u8, reg, off));
        }
        let end = self.pos() as u8;
        let rec = &mut self.seh_record;
        rec.clear();
        rec.extend_from_slice(&[1, end, 0, 0]); // version, prologue length, count, frame register
        for (pc, reg, offset) in saves.into_iter().rev() {
            if let Ok(scaled) = u16::try_from(offset / 16) {
                rec.extend_from_slice(&[pc, reg << 4 | 8]); // UWOP_SAVE_XMM128
                rec.extend_from_slice(&scaled.to_le_bytes());
            } else {
                rec.extend_from_slice(&[pc, reg << 4 | 9]); // UWOP_SAVE_XMM128_FAR
                rec.extend_from_slice(&offset.to_le_bytes());
            }
        }
        match size {
            0 => {}
            8..=128 => rec.extend_from_slice(&[allocation_end, (((size / 8 - 1) as u8) << 4) | 2]), // ALLOC_SMALL
            129..=524280 => {
                rec.extend_from_slice(&[allocation_end, 1]); // ALLOC_LARGE, scaled u16
                rec.extend_from_slice(&((size / 8) as u16).to_le_bytes());
            }
            _ => {
                rec.extend_from_slice(&[allocation_end, 0x11]); // ALLOC_LARGE, unscaled u32
                rec.extend_from_slice(&size.to_le_bytes());
            }
        }
        for op in pushes.into_iter().rev() {
            rec.extend_from_slice(&op);
        }
        rec[2] = ((rec.len() - 4) / 2) as u8;
        rec.resize(rec.len().next_multiple_of(4), 0);
        if fr.funclet {
            // The parent's frame, for its slots.
            self.mov_rr(Sz::Q, RBPH, hw(RDX));
        }
        if let Some(off) = fr.unwind_help {
            // mov qword [UnwindHelp], -2
            let m = self.sp_mem(i64::from(off));
            enc::rm(self.code, 0, true, 0xC7, 0, m, false);
            enc::imm32(self.code, -2);
        }
    }

    /// Undoes the prologue. On ELF the CFI describes each step (and
    /// `end_epilogue` the code after the `ret` or the jump): each register
    /// holds the caller's value again once restored, and the CFA moves
    /// from rbp to rsp at `pop rbp`.
    fn epilogue(&mut self, kind: EpilogueKind) {
        let fr = self.frame;
        if !fr.needs_frame {
            return;
        }
        let cfi = self.epilogue_cfi();
        if cfi {
            self.cfi_rows.push((self.pos(), CfiRow::Remember));
        }
        for &(reg, off) in &fr.saved_xmm {
            self.sse_m(sse::MOVUPS, reg, self.sp_mem(i64::from(off)));
            if cfi {
                self.cfi_rows.push((self.pos(), CfiRow::Restored(17 + reg)));
            }
        }
        if !fr.fp {
            let mut cfa = 8 + 8 * fr.saved.len() as u32;
            if fr.locals > 0 && !fr.red_zone {
                if fr.locals == 8 && !fr.win64 && kind == EpilogueKind::Ret {
                    // 1-byte `pop rdi` on SysV (never in `INT_RETS` = `[RAX, RDX, RCX, R8, R9]`,
                    // never callee-saved on SysV); 2-byte `pop r11` on Linux `extern "win64"`
                    // where `RDI` is callee-saved (`wave12_pgo_epilogue_callindmem_storeimm.lean` §1).
                    self.pop(if fr.win64_abi { R11H } else { hw(RDI) });
                } else if fr.locals == 8 && !fr.win64 && kind == EpilogueKind::TailCallFreeR11 {
                    // 2-byte `pop r11`: never a SysV argument or callee-saved reg.
                    self.pop(R11H);
                } else if fr.locals == 128 {
                    self.grp1_ri(5, Sz::Q, RSPH, -128);
                } else {
                    self.grp1_ri(0, Sz::Q, RSPH, fr.locals as i32);
                }
                self.cfi_rows.push((self.pos(), CfiRow::CfaOffset(cfa)));
            }
            for &p in fr.saved.iter().rev() {
                self.pop(hw(p));
                cfa -= 8;
                let at = self.pos();
                self.cfi_rows.push((at, CfiRow::CfaOffset(cfa)));
                self.cfi_rows.push((at, CfiRow::Restored(dwarf_gpr(p))));
            }
            return;
        }
        if !fr.win64 && fr.saved.is_empty() && fr.fp_bias == 0 && !fr.red_zone && (fr.locals > 0 || fr.realign > 0) {
            // `leave` (`0xC9`, 1 byte) executes `mov rsp, rbp; pop rbp` (4 bytes),
            // preserving all other registers for both `ret` and tail calls.
            self.b(0xC9);
            if cfi {
                let at = self.pos();
                self.cfi_rows.push((at, CfiRow::CfaRsp(8)));
                self.cfi_rows.push((at, CfiRow::Restored(6)));
            }
            return;
        }
        if fr.win64 {
            // The x64 unwinder recognizes add rsp, imm; pop...; ret.
            if fr.locals > 0 { self.grp1_ri(0, Sz::Q, RSPH, fr.locals as i32); }
        } else if !fr.red_zone && (fr.locals > 0 || fr.realign > 0) {
            if fr.realign == 0 && fr.fp_bias == 0 && fr.locals == 8 && kind == EpilogueKind::Ret {
                // `rsp_body + 8 == rbp - 8*k`: 1-byte `pop rdi` (SysV) / 2-byte `pop r11`
                // (Win64 ABI) vs 4-byte `lea`; preserves all 5 `INT_RETS` + callee-saved regs
                // (`wave12_pgo_epilogue_callindmem_storeimm.lean` §1).
                self.pop(if fr.win64_abi { R11H } else { hw(RDI) });
            } else if fr.realign == 0 && fr.fp_bias == 0 && fr.locals == 8 && kind == EpilogueKind::TailCallFreeR11 {
                // 2-byte `pop r11` vs 4-byte `lea`.
                self.pop(R11H);
            } else {
                self.lea(Sz::Q, RSPH, Mem::base(RBPH, fr.fp_bias - 8 * fr.saved.len() as i32));
            }
        }
        for &p in fr.saved.iter().rev() {
            self.pop(hw(p));
            if cfi {
                self.cfi_rows.push((self.pos(), CfiRow::Restored(dwarf_gpr(p))));
            }
        }
        self.pop(RBPH);
        if cfi {
            let at = self.pos();
            self.cfi_rows.push((at, CfiRow::CfaRsp(8)));
            self.cfi_rows.push((at, CfiRow::Restored(6)));
        }
    }

    /// The CFI describes the epilogues: a frame on ELF (Win64 has SEH,
    /// Mach-O compact unwind).
    fn epilogue_cfi(&self) -> bool {
        self.frame.needs_frame && !self.frame.win64 && !self.darwin
    }

    /// After the `ret` or the jump that ends an epilogue: the code after it
    /// runs in the frame again.
    fn end_epilogue(&mut self) {
        if self.epilogue_cfi() {
            self.cfi_rows.push((self.pos(), CfiRow::RestoreState));
        }
    }

    // ------------------------------------------------------------ edits

    /// Consecutive zero spills in one parallel move can share an XMM
    /// zero, and adjacent spill slots can take both words in one store.
    fn zero_spills(&mut self, edits: &[forge_codegen::Edit]) -> Option<usize> {
        if self.xscratch_busy || edits.get(1)?.gap != edits[0].gap {
            return None;
        }
        let offset = |e: &forge_codegen::Edit| {
            let (Loc::Remat(v), Loc::Stack(s)) = (e.from, e.to) else { return None };
            if e.gap != edits[0].gap || e.class != RegClass::Int {
                return None;
            }
            let def = self.remat_def[v as usize];
            matches!(self.insts.get(def as usize), Some(MInst::MovImm { value: 0, .. })).then(|| self.frame.spill_off[s as usize])
        };
        // Keep singletons as immediate stores. The XORPS leaves live
        // flags intact but overwrites any sign mask cached in the scratch.
        offset(&edits[0])?;
        offset(&edits[1])?;
        let x = self.frame.xscratch;
        self.xscratch_mask = None;
        self.vconst(x, [0, 0]);
        let mut slots = edits.iter().map_while(offset).fuse().peekable();
        let mut n = 0;
        while let Some(a) = slots.next() {
            if let Some(b) = slots.next_if(|&b| a.abs_diff(b) == 8) {
                self.sse_m(sse::MOVUPS_ST, x, self.sp_mem(a.min(b) as i64));
                n += 2;
            } else {
                self.sse_m(sse::MOVSD_ST, x, self.sp_mem(a as i64));
                n += 1;
            }
        }
        Some(n)
    }

    fn emit_edit(&mut self, from: Loc, to: Loc, class: RegClass) -> R<()> {
        // Only the edit right after a GPR spill may forward from it.
        let last_spill = self.last_spill.take();
        let mut spilled: Option<(u32, u8)> = None;
        let mut forwarded: Option<u8> = None;
        if class != RegClass::Int || (matches!(from, Loc::Stack(_)) && matches!(to, Loc::Stack(_))) {
            self.xscratch_mask = None;
        }
        // The scratch location of a parallel move: r11, or the selected SSE
        // scratch register for floats and vectors (a cycle of loop-carried
        // floats or vectors then costs a register move on the back edge,
        // not a trip through a general register or a spill slot and back).
        let fscratch = class != RegClass::Int;
        let scratch = if fscratch { xmm(self.frame.xscratch) } else { R11 };
        let reg_of = |l: Loc| match l {
            Loc::Reg(p) => Some(p),
            Loc::Scratch => Some(scratch),
            _ => None,
        };
        if from == Loc::Scratch {
            if fscratch {
                self.xscratch_busy = false;
            } else {
                self.scratch_busy = false;
            }
        }
        if let Loc::Remat(v) = from {
            return self.remat(v, to, scratch);
        }
        if let Loc::RematBase(v, base) = from {
            return self.remat_base(v, base, to, scratch);
        }
        match (reg_of(from), reg_of(to)) {
            (Some(a), Some(b)) if is_upper(a) || is_upper(b) => {
                debug_assert!(is_xmm(a) && is_xmm(b), "a vector in xmm16-xmm31 moves between vector registers");
                if a != b {
                    self.vmov_upper(b, a);
                }
            }
            (Some(a), None) if is_upper(a) => {
                let Loc::Stack(s) = to else { return err("bad edit") };
                let m = self.spill(s);
                self.evex_mem(&evex::VMOVDQU64_ST, self.vec_len(), hw5(a), m);
            }
            (None, Some(b)) if is_upper(b) => {
                let Loc::Stack(s) = from else { return err("bad edit") };
                let m = self.spill(s);
                self.evex_mem(&evex::VMOVDQU64, self.vec_len(), hw5(b), m);
            }
            (Some(a), Some(b)) => {
                match (is_xmm(a), is_xmm(b)) {
                    (false, false) => {
                        let (dh, sh) = (hw(b), hw(a));
                        let already_eq = peepholes()
                            && dh != sh
                            && (self.reg_eq[dh as usize] & (1u16 << sh)) != 0;
                        if a != b && !already_eq {
                            self.mov_rr(Sz::Q, dh, sh);
                        }
                    }
                    (true, true) => {
                        let (dh, sh) = (hw(b), hw(a));
                        let full_width = class == RegClass::Vector || (!self.frame.ymm && !self.frame.zmm);
                        if full_width && self.can_elide_vmov(dh, sh) {
                            // Bit-exact no-op across all architectural vector bits (`wave19` T20/T21).
                        } else if class == RegClass::Vector && self.frame.zmm {
                            self.vmovaps512(dh, sh);
                        } else if class == RegClass::Vector && self.frame.ymm {
                            self.vmovaps256(dh, sh);
                        } else {
                            self.movaps(dh, sh);
                        }
                    }
                    // movq gpr <- xmm / xmm <- gpr (cycle through r11).
                    (true, false) => self.movdq_from_xmm(true, hw(a), hw(b)),
                    (false, true) => self.movdq_to_xmm(true, hw(b), hw(a)),
                }
            }
            (Some(a), None) => {
                let Loc::Stack(s) = to else { return err("bad edit") };
                let m = self.spill(s);
                if !is_xmm(a) {
                    self.store64(hw(a), m);
                    spilled = Some((s, hw(a)));
                } else if class == RegClass::Vector {
                    if self.frame.zmm {
                        // Unaligned 64-byte spill, like the 32-byte one.
                        self.vmovups512_st(hw(a), m);
                    } else if self.frame.ymm {
                        // Unaligned 32-byte spill (Win64 frames keep 16-byte stack alignment).
                        self.vmovups256_st(hw(a), m);
                    } else {
                        self.sse_m(sse::MOVUPS_ST, hw(a), m);
                    }
                } else {
                    self.sse_m(sse::MOVSD_ST, hw(a), m);
                }
            }
            (None, Some(b)) => {
                let Loc::Stack(s) = from else { return err("bad edit") };
                let m = self.spill(s);
                if !is_xmm(b) {
                    // Spill-to-reload forwarding: `mov [s], a` immediately
                    // followed (same offset, same block) by `mov b, [s]`
                    // reads `a`; copy the register instead of the store
                    // forwarding round trip, or emit nothing when `b == a`
                    // (`wave26_jump_fold_and_spill_fwd.lean` §3).
                    let at = self.code.len() as u32;
                    match last_spill {
                        Some((end, s0, a)) if peepholes() && end == at && s0 == s => {
                            let bh = hw(b);
                            if a != bh && (self.reg_eq[bh as usize] & (1u16 << a)) == 0 {
                                self.mov_rr(Sz::Q, bh, a);
                            }
                            forwarded = Some(a);
                        }
                        _ => self.load64(hw(b), m),
                    }
                } else if class == RegClass::Vector {
                    if self.frame.zmm {
                        self.vmovups512_ld(hw(b), m);
                    } else if self.frame.ymm {
                        self.vmovups256_ld(hw(b), m);
                    } else {
                        self.sse_m(sse::MOVUPS, hw(b), m);
                    }
                } else {
                    self.sse_m(sse::MOVSD, hw(b), m);
                }
            }
            (None, None) => {
                let (Loc::Stack(s), Loc::Stack(d)) = (from, to) else { return err("bad edit") };
                let (ms, md) = (self.spill(s), self.spill(d));
                if self.xscratch_busy {
                    // The SSE scratch register is taken, so r11 is free (one scratch value at a time).
                    let units = match class {
                        RegClass::Vector if self.frame.zmm => 8,
                        RegClass::Vector if self.frame.ymm => 4,
                        RegClass::Vector => 2,
                        _ => 1,
                    };
                    for half in 0..units {
                        let (mut a, mut b) = (ms, md);
                        a.disp += 8 * half;
                        b.disp += 8 * half;
                        self.load64(R11H, a);
                        self.store64(R11H, b);
                    }
                } else if class == RegClass::Vector {
                    if self.frame.zmm {
                        self.vmovups512_ld(self.frame.xscratch, ms);
                        self.vmovups512_st(self.frame.xscratch, md);
                    } else if self.frame.ymm {
                        self.vmovups256_ld(self.frame.xscratch, ms);
                        self.vmovups256_st(self.frame.xscratch, md);
                    } else {
                        self.sse_m(sse::MOVUPS, self.frame.xscratch, ms);
                        self.sse_m(sse::MOVUPS_ST, self.frame.xscratch, md);
                    }
                } else {
                    self.movq_load(self.frame.xscratch, ms);
                    self.movq_store(self.frame.xscratch, md);
                }
            }
        }
        if to == Loc::Scratch {
            if fscratch {
                self.xscratch_busy = true;
            } else {
                self.scratch_busy = true;
            }
        }
        match (reg_of(from), reg_of(to)) {
            (Some(a), Some(b)) => match (is_xmm(a), is_xmm(b)) {
                (false, false) => {
                    self.copy_gpr_known(hw(b), hw(a));
                }
                (true, true) => {
                    if !is_upper(b) {
                        let bh = hw(b);
                        let full_width = class == RegClass::Vector || (!self.frame.ymm && !self.frame.zmm);
                        if !is_upper(a) && (self.zero_xmms & (1u16 << hw(a))) != 0 {
                            self.zero_xmms |= 1u16 << bh;
                        } else {
                            self.zero_xmms &= !(1u16 << bh);
                        }
                        if full_width && !is_upper(a) {
                            self.copy_vec_eq(bh, hw(a));
                        } else {
                            self.clear_vec_eq(bh);
                            if !full_width && self.frame.avx {
                                self.zero_hi128_xmms |= 1u16 << bh;
                            } else {
                                self.zero_hi128_xmms &= !(1u16 << bh);
                            }
                        }
                    }
                }
                (true, false) => {
                    self.clear_gpr_known(hw(b));
                }
                (false, true) => {
                    if !is_upper(b) {
                        let bh = hw(b);
                        self.zero_xmms &= !(1u16 << bh);
                        self.zero_hi64_xmms &= !(1u16 << bh);
                        self.clear_vec_eq(bh);
                        if self.frame.avx {
                            self.zero_hi128_xmms |= 1u16 << bh;
                        } else {
                            self.zero_hi128_xmms &= !(1u16 << bh);
                        }
                    }
                }
            },
            (None, Some(b)) => {
                if !is_xmm(b) {
                    match forwarded {
                        // `b` holds `a`'s bits (`a == b`: nothing changed).
                        Some(a) if a != hw(b) => self.copy_gpr_known(hw(b), a),
                        Some(_) => {}
                        None => self.clear_gpr_known(hw(b)),
                    }
                } else if !is_upper(b) {
                    let bh = hw(b);
                    self.zero_xmms &= !(1u16 << bh);
                    self.zero_hi64_xmms &= !(1u16 << bh);
                    self.clear_vec_eq(bh);
                    if self.frame.avx && (!self.frame.ymm && !self.frame.zmm || class != RegClass::Vector) {
                        self.zero_hi128_xmms |= 1u16 << bh;
                    } else {
                        self.zero_hi128_xmms &= !(1u16 << bh);
                    }
                }
            }
            (None, None) => {
                if self.xscratch_busy {
                    self.clear_gpr_known(R11H);
                } else {
                    self.zero_xmms &= !(1u16 << self.frame.xscratch);
                }
            }
            (Some(_), None) => {}
        }
        self.last_spill = spilled.map(|(s, a)| (self.code.len() as u32, s, a));
        Ok(())
    }

    /// Stores a 64-bit immediate without flag changes.
    ///
    /// When `v` is `0` and any GPR is already known zero, stores that register
    /// directly (4 bytes vs 7-8 bytes); when `v` does not fit in a sign-extended
    /// 32-bit immediate and `r11` is free, materializes `v` into `r11`.
    fn store_imm64(&mut self, m: Mem, v: u64) {
        let forbid_r11 = m.base == R11H || m.index == R11H;
        if peepholes() && let Some(s) = self.pick_const_reg(v, forbid_r11) {
            self.store64(s, m);
        } else if !self.scratch_busy && self.r11_const == Some(v) && !forbid_r11 {
            self.store64(R11H, m);
        } else if v as i64 == (v as i64 as i32) as i64 {
            self.store_imm(Sz::Q, m, v as i64 as i32);
        } else if !self.scratch_busy {
            self.mov_ri(R11H, v);
            self.r11_const = Some(v);
            self.set_gpr_const(R11H, v);
            self.store64(R11H, m);
        } else {
            self.store_imm(Sz::L, m, v as u32 as i32);
            let mut hi = m;
            hi.disp += 4;
            self.store_imm(Sz::L, hi, (v >> 32) as u32 as i32);
        }
    }

    /// Recomputes the rematerializable vreg `v` into `to` (flags untouched
    /// unless [`Self::gap_flags_live`] is false).
    fn remat(&mut self, v: u32, to: Loc, scratch: PReg) -> R<()> {
        let di = self.remat_def[v as usize];
        if di == NONE {
            return err("rematerialization of a non-constant");
        }
        let to = if to == Loc::Scratch {
            if is_xmm(scratch) {
                self.xscratch_busy = true;
            } else {
                self.scratch_busy = true;
            }
            Loc::Reg(scratch)
        } else {
            to
        };
        match (self.insts[di as usize], to) {
            (MInst::MovImm { sz, value, .. }, Loc::Reg(p)) => {
                let value = if sz == Sz::L { value & 0xffff_ffff } else { value };
                let d = hw(p);
                if peepholes() && self.reg_const[d as usize] == Some(value) {
                    return Ok(());
                }
                if value == 0 && !self.gap_flags_live {
                    self.grp1_rr(6, Sz::L, d, d);
                } else if peepholes() && let Some(s) = self.pick_const_reg(value, false) {
                    self.mov_rr(if value <= 0xFFFF_FFFF { Sz::L } else { Sz::Q }, d, s);
                } else {
                    self.mov_ri_compact(d, value, self.gap_flags_live);
                }
                self.set_gpr_const(d, value);
            }
            (MInst::MovImm { sz, value, .. }, Loc::Stack(s)) => {
                let value = if sz == Sz::L { value & 0xffff_ffff } else { value };
                let m = self.spill(s);
                self.store_imm64(m, value);
            }
            (MInst::FConst { sz, bits, .. }, Loc::Reg(p)) => {
                if is_xmm(p) {
                    self.fconst(sz, hw(p), bits);
                } else {
                    let val = match sz {
                        FSz::H => bits & 0xffff,
                        FSz::S => bits & 0xffff_ffff,
                        FSz::D => bits,
                    };
                    let d = hw(p);
                    if peepholes() && self.reg_const[d as usize] == Some(val) {
                        return Ok(());
                    }
                    if val == 0 && !self.gap_flags_live {
                        self.grp1_rr(6, Sz::L, d, d);
                    } else if peepholes() && let Some(s) = self.pick_const_reg(val, false) {
                        self.mov_rr(if val <= 0xFFFF_FFFF { Sz::L } else { Sz::Q }, d, s);
                    } else {
                        self.mov_ri_compact(d, val, self.gap_flags_live);
                    }
                    self.set_gpr_const(d, val);
                }
            }
            (MInst::FConst { sz, bits, .. }, Loc::Stack(s)) => {
                let m = self.spill(s);
                let val = match sz {
                    FSz::H => bits & 0xffff,
                    FSz::S => bits & 0xffff_ffff,
                    FSz::D => bits,
                };
                self.store_imm64(m, val);
            }
            (MInst::VConst { bits, .. }, Loc::Reg(p)) if is_upper(p) => self.vconst_upper(p, &bits),
            (MInst::VConst256 { bits, .. }, Loc::Reg(p)) if is_upper(p) => self.vconst_upper(p, &bits),
            (MInst::VConst { bits, .. }, Loc::Reg(p)) => self.vconst(hw(p), bits),
            (MInst::VConst { bits, .. }, Loc::Stack(s)) if self.xscratch_busy => {
                let m = self.spill(s);
                let mut hi = m;
                hi.disp += 8;
                self.store_imm64(m, bits[0]);
                self.store_imm64(hi, bits[1]);
            }
            (MInst::VConst { bits, .. }, Loc::Stack(s)) => {
                self.vconst(self.frame.xscratch, bits);
                let m = self.spill(s);
                self.sse_m(sse::MOVUPS_ST, self.frame.xscratch, m);
            }
            (MInst::VConst256 { bits, .. }, Loc::Reg(p)) => self.vconst256(hw(p), bits),
            (MInst::VConst256 { bits, .. }, Loc::Stack(s)) if self.xscratch_busy => {
                let m = self.spill(s);
                for (k, &word) in bits.iter().enumerate() {
                    let mut dst = m;
                    dst.disp += 8 * k as i32;
                    self.store_imm64(dst, word);
                }
            }
            (MInst::VConst256 { bits, .. }, Loc::Stack(s)) => {
                self.vconst256(self.frame.xscratch, bits);
                let m = self.spill(s);
                self.vmovups256_st(self.frame.xscratch, m);
            }
            (MInst::VConst512 { idx, .. }, Loc::Reg(p)) => self.vconst512(hw5(p), self.consts512[idx as usize]),
            (MInst::VConst512 { idx, .. }, Loc::Stack(s)) if self.xscratch_busy => {
                let m = self.spill(s);
                for (k, &word) in self.consts512[idx as usize].iter().enumerate() {
                    let mut dst = m;
                    dst.disp += 8 * k as i32;
                    self.store_imm64(dst, word);
                }
            }
            (MInst::VConst512 { idx, .. }, Loc::Stack(s)) => {
                self.vconst512(self.frame.xscratch, self.consts512[idx as usize]);
                let m = self.spill(s);
                self.vmovups512_st(self.frame.xscratch, m);
            }
            (MInst::StackAddr { slot, off, .. }, Loc::Reg(p)) => {
                let m = self.amode(AMode::Slot { slot, off });
                self.lea(Sz::Q, hw(p), m);
                self.clear_gpr_known(hw(p));
            }
            (MInst::StackAddr { slot, off, .. }, Loc::Stack(s)) => {
                if self.scratch_busy {
                    self.push(R11H);
                    self.rsp_bias += 8;
                }
                let m = self.amode(AMode::Slot { slot, off });
                self.lea(Sz::Q, R11H, m);
                let d = self.spill(s);
                self.store64(R11H, d);
                if self.scratch_busy {
                    self.rsp_bias -= 8;
                    self.pop(R11H);
                } else {
                    self.clear_gpr_known(R11H);
                }
            }
            (MInst::SymbolAddr { target, offset, got: false, .. }, Loc::Reg(p)) => {
                let at = enc::rm(self.code, 0, true, 0x8D, hw(p), Mem::rip(), false);
                self.reloc(at, RelocKind::X86PcRel32, target, offset as i64);
                self.clear_gpr_known(hw(p));
            }
            (MInst::SymbolAddr { target, offset, got: false, .. }, Loc::Stack(s)) => {
                if self.scratch_busy {
                    self.push(R11H);
                    self.rsp_bias += 8;
                }
                let at = enc::rm(self.code, 0, true, 0x8D, R11H, Mem::rip(), false);
                self.reloc(at, RelocKind::X86PcRel32, target, offset as i64);
                let d = self.spill(s);
                self.store64(R11H, d);
                if self.scratch_busy {
                    self.rsp_bias -= 8;
                    self.pop(R11H);
                } else {
                    self.clear_gpr_known(R11H);
                }
            }
            _ => return err("bad rematerialization"),
        }
        Ok(())
    }

    /// Recomputes a 1-input rematerializable vreg (`Lea` / `AddImm` / `SubImm` / `Shl`)
    /// from its live base register (`Some(r)` or `None` = scratch `r11`) into
    /// `to`, always via `LEA` so condition flags (`RFLAGS`) are never clobbered.
    fn remat_base(&mut self, v: u32, base: Option<PReg>, to: Loc, scratch: PReg) -> R<()> {
        let di = self.remat_def[v as usize];
        if di == NONE {
            return err("remat_base of an unknown definition");
        }
        // `disp` is the displacement, or with `shift` the scaled `src << shift`.
        let (sz, disp, shift) = match self.insts[di as usize] {
            MInst::Lea { sz: sz @ (Sz::Q | Sz::L), mem: AMode::Base { disp, .. }, .. } => (sz, disp, 0),
            MInst::AluImm { op: AluOp::Add, sz: sz @ (Sz::Q | Sz::L), flags: false, imm, .. } => (sz, imm, 0),
            MInst::AluImm { op: AluOp::Sub, sz: sz @ (Sz::Q | Sz::L), flags: false, imm, .. } => {
                let Some(neg) = imm.checked_neg() else {
                    return err("bad remat_base sub immediate");
                };
                (sz, neg, 0)
            }
            MInst::ShiftImm { op: ShOp::Shl, sz: sz @ (Sz::Q | Sz::L), amt: amt @ 1..=3, .. } => (sz, 0, amt),
            _ => return err("bad remat_base definition"),
        };
        let src_hw = base.map_or(R11H, hw);
        let lea = |me: &mut Self, d: u8| match shift {
            0 => me.lea(sz, d, Mem::base(src_hw, disp)),
            1 => me.lea(sz, d, Mem { base: src_hw, index: src_hw, shift: 0, disp: 0 }),
            _ => enc::rm_index_only(me.code, sz == Sz::Q, 0x8D, d, src_hw, shift, 0),
        };
        let to = if to == Loc::Scratch {
            self.scratch_busy = true;
            Loc::Reg(scratch)
        } else {
            to
        };
        match to {
            Loc::Reg(p) if !is_xmm(p) => {
                let ph = hw(p);
                lea(self, ph);
                self.clear_gpr_known(ph);
                if sz == Sz::L {
                    self.u32_regs |= (1u16 << ph) & !(1u16 << 4);
                }
            }
            Loc::Stack(s) => {
                let save = self.scratch_busy || base.is_none();
                if save {
                    self.push(R11H);
                    self.rsp_bias += 8;
                }
                lea(self, R11H);
                let d = self.spill(s);
                self.store64(R11H, d);
                if save {
                    self.rsp_bias -= 8;
                    self.pop(R11H);
                } else {
                    self.clear_gpr_known(R11H);
                    if sz == Sz::L {
                        self.u32_regs |= 1u16 << R11H;
                    }
                }
            }
            _ => return err("bad remat_base destination"),
        }
        Ok(())
    }

    fn fconst(&mut self, sz: FSz, rd: u8, bits: u64) {
        let bits = match sz {
            FSz::H => bits & 0xffff,
            FSz::S => bits & 0xffff_ffff,
            FSz::D => bits,
        };
        if bits == 0 {
            if peepholes() && (self.zero_xmms & (1u16 << rd)) != 0 {
                return;
            }
            self.sse(sse::XORPS, rd, rd);
            self.zero_xmms |= 1u16 << rd;
        } else {
            let (op, size) = match sz {
                FSz::H | FSz::S => (sse::MOVSS, 4),
                FSz::D => (sse::MOVSD, 8),
            };
            self.sse_pool(op, rd, bits as u128, size);
            self.zero_xmms &= !(1u16 << rd);
        }
        self.clear_vec_eq(rd);
        if self.frame.avx {
            self.zero_hi128_xmms |= 1u16 << rd;
        }
    }
    fn vconst(&mut self, rd: u8, bits: [u64; 2]) {
        if bits == [0, 0] {
            // In AVX functions that use YMM (`needs_vzeroupper`), a Win64 callee-saved
            // XMM may keep its low 128 bits zero across a call while its upper 128 bits
            // are clobbered; require `zero_hi128_xmms` before eliding `vxorps`
            // (`wave27_memory_avx_memops_and_copies.lean` §2 `C2_3`).
            if peepholes()
                && (self.zero_xmms & (1u16 << rd)) != 0
                && (!self.frame.avx || !self.frame.needs_vzeroupper || (self.zero_hi128_xmms & (1u16 << rd)) != 0)
            {
                return;
            }
            // One byte shorter than `pxor`, and a zeroing idiom like it.
            self.sse(sse::XORPS, rd, rd);
            self.zero_xmms |= 1u16 << rd;
            self.clear_vec_eq(rd);
            if self.frame.avx {
                self.zero_hi128_xmms |= 1u16 << rd;
            }
            return;
        } else if bits == [u64::MAX, u64::MAX] {
            self.sse(sse::PCMPEQD, rd, rd);
        } else if let Some(q) = uniform_u64(&bits) && let Some(mask) = classify_uniform_synth(q) {
            self.sse(sse::PCMPEQD, rd, rd);
            match mask {
                SynthMask::ShlW(k) => self.vshift_imm(sse::PSHIFTW, 6, rd, rd, k),
                SynthMask::ShrW(k) => self.vshift_imm(sse::PSHIFTW, 2, rd, rd, k),
                SynthMask::ShlD(k) => self.vshift_imm(sse::PSHIFTD, 6, rd, rd, k),
                SynthMask::ShrD(k) => self.vshift_imm(sse::PSHIFTD, 2, rd, rd, k),
                SynthMask::ShlQ(k) => self.vshift_imm(sse::PSHIFTQ, 6, rd, rd, k),
                SynthMask::ShrQ(k) => self.vshift_imm(sse::PSHIFTQ, 2, rd, rd, k),
                SynthMask::ByteOnes => self.sse(sse::PABSB, rd, rd),
            }
        } else if self.frame.avx && let Some(dw) = uniform_u32(&bits) {
            let idx = intern_literal(self.pool, u128::from(dw), 4);
            let at = enc::vex_rm(self.code, VexMap::Of38, VexPp::P66, false, false, 0x18, rd, 0, Mem::rip());
            self.push_pool_fix(at, idx, false);
        } else if let Some(q) = uniform_u64(&bits) {
            // `movddup` / `vmovddup xmm, qword ptr [rip+disp]` (SSE3/AVX1): 8-byte literal.
            self.sse_pool(sse::MOVDDUP, rd, u128::from(q), 8);
        } else {
            self.sse_pool(sse::MOVUPS, rd, bits[0] as u128 | (bits[1] as u128) << 64, 16);
        }
        self.zero_xmms &= !(1u16 << rd);
        self.clear_vec_eq(rd);
        if self.frame.avx {
            self.zero_hi128_xmms |= 1u16 << rd;
        }
    }
    fn vconst256(&mut self, rd: u8, bits: [u64; 4]) {
        if bits == [0, 0, 0, 0] {
            if peepholes()
                && (self.zero_xmms & (1u16 << rd)) != 0
                && (self.zero_hi128_xmms & (1u16 << rd)) != 0
            {
                return;
            }
            // VEX.128 vxorps zeroes the full 256-bit YMM register.
            enc::vex_rr(self.code, VexMap::Of, VexPp::None, false, false, 0x57, rd, rd, rd);
            self.zero_xmms |= 1u16 << rd;
            self.clear_vec_eq(rd);
            if self.frame.avx {
                self.zero_hi128_xmms |= 1u16 << rd;
            }
            return;
        } else if bits == [u64::MAX; 4] && self.frame.avx2 {
            enc::vex_rr(self.code, VexMap::Of, VexPp::P66, false, true, 0x76, rd, rd, rd);
        } else if self.frame.avx2 && let Some(q) = uniform_u64(&bits) && let Some(mask) = classify_uniform_synth(q) {
            enc::vex_rr(self.code, VexMap::Of, VexPp::P66, false, true, 0x76, rd, rd, rd);
            match mask {
                SynthMask::ShlW(k) => {
                    enc::vex_rr(self.code, VexMap::Of, VexPp::P66, false, true, 0x71, 6, rd, rd);
                    self.b(k);
                }
                SynthMask::ShrW(k) => {
                    enc::vex_rr(self.code, VexMap::Of, VexPp::P66, false, true, 0x71, 2, rd, rd);
                    self.b(k);
                }
                SynthMask::ShlD(k) => {
                    enc::vex_rr(self.code, VexMap::Of, VexPp::P66, false, true, 0x72, 6, rd, rd);
                    self.b(k);
                }
                SynthMask::ShrD(k) => {
                    enc::vex_rr(self.code, VexMap::Of, VexPp::P66, false, true, 0x72, 2, rd, rd);
                    self.b(k);
                }
                SynthMask::ShlQ(k) => {
                    enc::vex_rr(self.code, VexMap::Of, VexPp::P66, false, true, 0x73, 6, rd, rd);
                    self.b(k);
                }
                SynthMask::ShrQ(k) => {
                    enc::vex_rr(self.code, VexMap::Of, VexPp::P66, false, true, 0x73, 2, rd, rd);
                    self.b(k);
                }
                SynthMask::ByteOnes => {
                    enc::vex_rr(self.code, VexMap::Of38, VexPp::P66, false, true, 0x1C, rd, 0, rd);
                }
            }
        } else if let Some(dw) = uniform_u32(&bits) {
            // 4-byte literal + `vbroadcastss ymm, dword ptr [rip+disp]` (AVX1).
            let idx = intern_literal(self.pool, u128::from(dw), 4);
            let at = enc::vex_rm(self.code, VexMap::Of38, VexPp::P66, false, true, 0x18, rd, 0, Mem::rip());
            self.push_pool_fix(at, idx, false);
        } else if let Some(q) = uniform_u64(&bits) {
            // 8-byte literal + `vbroadcastsd ymm, qword ptr [rip+disp]` (AVX1).
            let idx = intern_literal(self.pool, u128::from(q), 8);
            let at = enc::vex_rm(self.code, VexMap::Of38, VexPp::P66, false, true, 0x19, rd, 0, Mem::rip());
            self.push_pool_fix(at, idx, false);
        } else if bits[0] == bits[2] && bits[1] == bits[3] {
            // 16-byte literal + `vbroadcasti128` (AVX2) / `vbroadcastf128` (AVX1).
            let lo = bits[0] as u128 | ((bits[1] as u128) << 64);
            let idx = intern_literal(self.pool, lo, 16);
            let opc = if self.frame.avx2 { 0x5A } else { 0x1A };
            let at = enc::vex_rm(self.code, VexMap::Of38, VexPp::P66, false, true, opc, rd, 0, Mem::rip());
            self.push_pool_fix(at, idx, false);
        } else {
            let lo = bits[0] as u128 | ((bits[1] as u128) << 64);
            let hi = bits[2] as u128 | ((bits[3] as u128) << 64);
            let idx = intern_literal256(self.pool, lo, hi, 32);
            let at = self.vmovups256_ld(rd, Mem::rip());
            self.push_pool_fix(at, idx, false);
        }
        self.zero_xmms &= !(1u16 << rd);
        self.clear_vec_eq(rd);
        self.zero_hi128_xmms &= !(1u16 << rd);
    }

    // ----------------------------------------------------- instructions

    /// `rd = rn; op(rd)` for a destructive integer op; `conflict`: another
    /// input of the op lives in `rd`'s register.
    fn two_addr(&mut self, sz: Sz, rd: u8, rn: u8, conflict: bool, op: impl FnOnce(&mut Self, u8)) {
        let msz = if sz == Sz::Q { Sz::Q } else { Sz::L };
        if rd == rn {
            op(self, rd);
        } else if !conflict {
            self.mov_rr(msz, rd, rn);
            op(self, rd);
        } else {
            self.mov_rr(msz, R11H, rn);
            op(self, R11H);
            self.mov_rr(Sz::Q, rd, R11H);
        }
    }
    /// Same for xmm registers (using the selected SSE scratch register).
    fn two_addr_x(&mut self, rd: u8, rn: u8, conflict: bool, op: impl FnOnce(&mut Self, u8)) {
        if rd == rn {
            op(self, rd);
        } else if !conflict {
            self.movaps(rd, rn);
            op(self, rd);
        } else {
            self.xscratch_mask = None;
            self.movaps(self.frame.xscratch, rn);
            op(self, self.frame.xscratch);
            self.movaps(rd, self.frame.xscratch);
        }
    }

    /// Set the SSE scratch register to the sign mask (`abs`: its complement) of every lane.
    fn sign_mask(&mut self, sz: FSz, abs: bool) {
        if self.frame.xscratch == 15 && self.xscratch_mask == Some((sz, abs)) {
            return;
        }
        self.sse(sse::PCMPEQD, self.frame.xscratch, self.frame.xscratch);
        let (op, n) = match sz {
            FSz::H => (sse::PSHIFTW, 15),
            FSz::S => (sse::PSHIFTD, 31),
            FSz::D => (sse::PSHIFTQ, 63),
        };
        let (ext, amt) = if abs { (2, 1) } else { (6, n) };
        self.vshift_imm(op, ext, self.frame.xscratch, self.frame.xscratch, amt);
        self.zero_xmms &= !(1u16 << self.frame.xscratch);
        if self.frame.xscratch == 15 {
            self.xscratch_mask = Some((sz, abs));
        }
    }

    /// The displacement field of a branch to `label` (or to the offset
    /// `target`), resolved once the code is laid out.
    fn branch_field(&mut self, label: u32, target: u32, ord: u32, kind: FixKind) {
        self.branch_field_fused(label, target, ord, kind, 0);
    }
    fn branch_field_fused(&mut self, label: u32, target: u32, ord: u32, kind: FixKind, fuse_len: u8) {
        let at = self.pos();
        if kind == FixKind::Rel8 {
            self.b(0);
        } else {
            enc::imm32(self.code, 0);
        }
        self.fixups.push(Fixup { at, label, target, jt_base: NONE, ord, src_block: self.cur_src_block, kind, fuse_len });
    }
    /// The ordinal of the branch being emitted (NONE when it is a
    /// backward one), and whether it is a forward branch to emit short.
    fn branch_ord(&mut self, bound: u32) -> (u32, bool) {
        let ord = self.br_ord;
        self.br_ord += 1;
        if bound != NONE {
            return (NONE, false);
        }
        (ord, self.short_br.get(ord as usize).copied().unwrap_or(false))
    }
    /// `jmp` to a label, or to the offset `target` when `label` is NONE:
    /// short when the target is bound and near (relaxation makes the
    /// others short when they can be).
    fn jmp_to(&mut self, label: u32, target: u32, t: u32, ord: u32, short: bool) {
        let near = t != NONE && t as i64 - (self.pos() as i64 + 2) >= -128;
        if near || short {
            self.b(0xEB);
            self.branch_field(label, target, ord, FixKind::Rel8);
        } else {
            self.b(0xE9);
            self.branch_field(label, target, ord, FixKind::Jmp32);
        }
        self.dead_end = self.pos();
    }
    /// True when `t` is already bound and starts with an unconditional `jmp`
    /// (`0xEB` / `0xE9`), so `thread_jumps` may retarget branches to it.
    fn is_bound_jmp(&self, t: u32) -> bool {
        t != NONE && self.code.get(t as usize).is_some_and(|&b| b == 0xEB || b == 0xE9)
    }
    /// Jump to a block label.
    fn jmp_label(&mut self, label: u32, forward: &[u32]) {
        let dst = forward[label as usize];
        let t = self.bound[dst as usize];
        let eff = if self.is_bound_jmp(t) { NONE } else { t };
        let (ord, short) = self.branch_ord(eff);
        self.jmp_to(dst, NONE, eff, ord, short);
    }
    fn jcc_label(&mut self, cc: Cc, label: u32, forward: &[u32]) {
        match cc {
            Cc::FNe => {
                self.jcc_label(Cc::Ne, label, forward);
                self.jcc_label(Cc::P, label, forward);
                return;
            }
            Cc::FEq => {
                // `jne over; jnp label; over:`. The jump over spans a
                // branch that relaxation may shorten: its target is an
                // offset, resolved with the others.
                self.b(0x70 + Cc::Ne.enc());
                let over = self.fixups.len();
                self.branch_field(NONE, NONE, NONE, FixKind::Rel8);
                self.jcc_label(Cc::Np, label, forward);
                self.fixups[over].target = self.pos();
                return;
            }
            _ => {}
        }
        let dst = forward[label as usize];
        let t = self.bound[dst as usize];
        let eff = if self.is_bound_jmp(t) { NONE } else { t };
        let (ord, short) = self.branch_ord(eff);
        let jcc_pos = self.pos();
        let fuse_len = if self.last_fuse_end == jcc_pos {
            (jcc_pos - self.last_fuse_start).min(15) as u8
        } else {
            0
        };
        let near = eff != NONE && eff as i64 - (jcc_pos as i64 + 2) >= -128;
        if near || short {
            self.b(0x70 + cc.enc());
            self.branch_field_fused(dst, NONE, ord, FixKind::Rel8, fuse_len);
        } else {
            self.b(0x0F);
            self.b(0x80 + cc.enc());
            self.branch_field_fused(dst, NONE, ord, FixKind::Jcc32, fuse_len);
        }
    }

    /// Nesting depth (1-based) of the enclosing loop whose emitted header is
    /// `lbl`, or `0` if `lbl` is not an already-emitted header of a loop
    /// containing `cur_src_block`.
    fn backedge_loop_depth(&self, lbl: u32) -> u32 {
        if self.cur_src_block == NONE {
            return 0;
        }
        let hdr_loop = self.loop_header_of.get(lbl as usize).copied().unwrap_or(NONE);
        if hdr_loop == NONE {
            return 0;
        }
        let mut l = self.loop_of.get(self.cur_src_block as usize).copied().unwrap_or(NONE);
        let mut in_loop = false;
        while l != NONE {
            if l == hdr_loop {
                in_loop = true;
                break;
            }
            l = self.loop_parent.get(l as usize).copied().unwrap_or(NONE);
        }
        if !in_loop {
            return 0;
        }
        let mut depth = 1u32;
        let mut p = self.loop_parent.get(hdr_loop as usize).copied().unwrap_or(NONE);
        while p != NONE {
            depth += 1;
            p = self.loop_parent.get(p as usize).copied().unwrap_or(NONE);
        }
        depth
    }

    /// The test of block `label` (see [`entry_tests`]) to emit in place of
    /// a jump to it: when one of its branch targets is `next`, the copy
    /// falls through there instead of jumping to the test.
    fn entry_test(&self, label: u32, next: u32, forward: &[u32]) -> Option<(MInst, Cc, u32, u32)> {
        if self.in_pre_prologue || next == NONE {
            return None;
        }
        let i = *self.entry_tests.get(label as usize)?;
        if i == NONE {
            return None;
        }
        let MInst::CondBr { cc, taken, not_taken } = self.insts[i as usize + 1] else { return None };
        let (t, e) = (forward[taken as usize], forward[not_taken as usize]);
        (t != e && (t == next || e == next)).then_some((self.insts[i as usize], cc, taken, not_taken))
    }

    fn emit_cond_br(&mut self, cc: Cc, taken: u32, not_taken: u32, next: u32, forward: &[u32]) {
        let (t, e) = (forward[taken as usize], forward[not_taken as usize]);
        if t == e {
            if t != next {
                self.jmp_label(taken, forward);
            }
        } else if e == next {
            self.jcc_label(cc, taken, forward);
        } else if t == next {
            self.jcc_label(cc.invert(), not_taken, forward);
        } else if self.backedge_loop_depth(e) > self.backedge_loop_depth(t) {
            self.jcc_label(cc.invert(), not_taken, forward);
            self.jmp_label(taken, forward);
        } else {
            self.jcc_label(cc, taken, forward);
            self.jmp_label(not_taken, forward);
        }
    }

    fn emit_u64tof_slow_path(&mut self, fsz: FSz, d: u8, n: u8, need_xor: bool) {
        if need_xor {
            self.sse(sse::XORPS, d, d);
        }
        self.mov_rr(Sz::Q, R11H, n);
        self.shift_imm(ShOp::Shr, Sz::Q, R11H, 1);
        let even = self.jcc8(Cc::Ae);
        self.grp1_ri(1, Sz::Q, R11H, 1);
        self.bind8(even);
        self.cvtsi2f(Sz::Q, fsz, d, R11H);
        let add = match fsz {
            FSz::S => sse::ADDSS,
            FSz::D => sse::ADDSD,
            FSz::H => unreachable!("f16 int conversions lower through f32"),
        };
        self.sse(add, d, d);
    }

    fn emit_u64tof_stubs(&mut self, dbg: bool) {
        if self.u64tof_stubs.is_empty() {
            return;
        }
        self.cold = true;
        self.cur_src_block = NONE;
        let stubs = std::mem::take(&mut self.u64tof_stubs);
        for stub in stubs {
            let stub_off = self.pos();
            self.fixups[stub.js_fixup].target = stub_off;
            if dbg {
                self.row(stub.loc);
            }
            self.emit_u64tof_slow_path(stub.fsz, stub.d, stub.n, stub.need_xor);
            self.jmp_to(NONE, stub.resume_off, stub.resume_off, NONE, false);
        }
    }

    /// `d` = the min or max of `a` and `b`, neither a NaN. Of two equal
    /// operands the instruction gives the second, so -0 < +0 takes it both
    /// ways round.
    fn fminmax_ordered(&mut self, max: bool, any_zero: bool, sz: FSz, d: u8, a: u8, b: u8) {
        let op = match (sz, max) {
            (FSz::H, _) => unreachable!("f16 minmax is promoted to f32"),
            (FSz::S, false) => sse::MINSS,
            (FSz::S, true) => sse::MAXSS,
            (FSz::D, false) => sse::MINSD,
            (FSz::D, true) => sse::MAXSD,
        };
        if any_zero && self.frame.avx {
            self.sse3(op, d, a, b);
            return;
        }
        if !any_zero {
            self.movaps(self.frame.xscratch, b);
            self.sse(op, self.frame.xscratch, a);
        }
        self.movaps(d, a);
        self.sse(op, d, b);
        if !any_zero {
            self.sse(if max { sse::ANDPS } else { sse::ORPS }, d, self.frame.xscratch);
        }
    }

    fn emit_fminmax_stubs(&mut self, dbg: bool) {
        if self.fminmax_stubs.is_empty() {
            return;
        }
        self.cold = true;
        self.cur_src_block = NONE;
        let stubs = std::mem::take(&mut self.fminmax_stubs);
        for stub in stubs {
            let stub_off = self.pos();
            self.fixups[stub.jp_fixup].target = stub_off;
            if dbg {
                self.row(stub.loc);
            }
            let (cmp, sub) = match stub.sz {
                FSz::H => unreachable!("f16 minmax is promoted to f32"),
                FSz::S => (sse::UCOMISS, sse::SUBSS),
                FSz::D => (sse::UCOMISD, sse::SUBSD),
            };
            self.xscratch_mask = None;
            self.sse(cmp, stub.b, stub.b);
            self.movaps(stub.d, stub.b);
            let done = self.jcc8(Cc::Np);
            self.sse(sse::XORPS, self.frame.xscratch, self.frame.xscratch);
            self.movaps(stub.d, stub.a);
            self.sse(sub, stub.d, self.frame.xscratch);
            self.bind8(done);
            self.jmp_to(NONE, stub.resume_off, stub.resume_off, NONE, false);
        }
    }

    fn emit_ftoint_stubs(&mut self, dbg: bool) {
        if self.ftoint_stubs.is_empty() {
            return;
        }
        self.cold = true;
        self.cur_src_block = NONE;
        let stubs = std::mem::take(&mut self.ftoint_stubs);
        for stub in stubs {
            let stub_off = self.pos();
            self.fixups[stub.br_fixup].target = stub_off;
            if dbg {
                self.row(stub.loc);
            }
            self.xscratch_mask = None;
            self.f_to_int_slow(stub.signed, stub.isz, stub.fsz, stub.d, stub.n);
            self.jmp_to(NONE, stub.resume_off, stub.resume_off, NONE, false);
        }
    }

    fn f_to_int_slow(&mut self, signed: bool, isz: Sz, fsz: FSz, d: u8, n: u8) {
        let ucomis = match fsz {
            FSz::S => sse::UCOMISS,
            FSz::D => sse::UCOMISD,
            FSz::H => unreachable!("f16 int conversions lower through f32"),
        };
        if signed {
            self.sse(ucomis, n, n);
            let nan = self.jcc8(Cc::P);
            self.sse(sse::XORPS, self.frame.xscratch, self.frame.xscratch);
            self.sse(ucomis, n, self.frame.xscratch);
            let done2 = self.jcc8(Cc::Be);
            self.mov_ri(d, if isz == Sz::Q { i64::MAX as u64 } else { i32::MAX as u64 });
            let done3 = self.jmp8();
            self.bind8(nan);
            self.mov_ri(d, 0);
            self.bind8(done2);
            self.bind8(done3);
        } else if isz == Sz::L {
            self.sse(sse::XORPS, self.frame.xscratch, self.frame.xscratch);
            self.sse(ucomis, n, self.frame.xscratch);
            self.mov_ri(d, 0);
            let done2 = self.jcc8(Cc::Be);
            self.mov_ri(d, u32::MAX as u64);
            self.bind8(done2);
        } else {
            self.sse(ucomis, n, n);
            let zero = self.jcc8(Cc::P);
            match fsz {
                FSz::S => {
                    self.mov_ri(R11H, 0xDF00_0000);
                    self.movdq_to_xmm(false, self.frame.xscratch, R11H);
                    self.sse(sse::ADDSS, self.frame.xscratch, n);
                    self.movdq_from_xmm(false, self.frame.xscratch, R11H);
                    self.test_rr(Sz::L, R11H, R11H);
                }
                FSz::D => {
                    self.mov_ri(R11H, 0xC3E0_0000_0000_0000);
                    self.movdq_to_xmm(true, self.frame.xscratch, R11H);
                    self.sse(sse::ADDSD, self.frame.xscratch, n);
                    self.movdq_from_xmm(true, self.frame.xscratch, R11H);
                    self.test_rr(Sz::Q, R11H, R11H);
                }
                FSz::H => unreachable!("f16 int conversions lower through f32"),
            }
            let zero2 = self.jcc8(Cc::S);
            self.cvttf2si(Sz::Q, fsz, d, self.frame.xscratch);
            self.test_rr(Sz::Q, d, d);
            let max = self.jcc8(Cc::S);
            enc::rr(self.code, 0, true, 0x0FBA, 7, d, 0);
            self.b(63);
            let done2 = self.jmp8();
            self.bind8(max);
            self.mov_ri(d, u64::MAX);
            let done3 = self.jmp8();
            self.bind8(zero);
            self.bind8(zero2);
            self.mov_ri(d, 0);
            self.bind8(done2);
            self.bind8(done3);
        }
    }

    /// `call target` (`modrm` 0x15) or `jmp target` (0x25): `[rip + target@GOTPCREL]`
    /// for a hot call through the GOT ([`CallInfo::got`]), else 5-byte `rel32`.
    fn direct_call(&mut self, target: RelocTarget, info: u32, modrm: u8) {
        let kind = if self.infos[info as usize].got && !self.cold {
            self.code.extend_from_slice(&[0xFF, modrm]);
            RelocKind::X86GotPcRel32
        } else {
            self.b(if modrm == 0x15 { 0xE8 } else { 0xE9 });
            RelocKind::X86CallPc32
        };
        let at = self.code.len();
        enc::imm32(self.code, 0);
        self.reloc(at, kind, target, 0);
    }

    #[allow(clippy::only_used_in_recursion)]
    fn emit_inst(&mut self, mi: &MInst, next: u32, forward: &[u32], jt: &[u32], flags_live: bool) -> R<()> {
        let inst_start = self.pos();
        let compress_mask = self.compress_mask.take();
        self.num_insts += 1;
        let h = |r: Reg| hw(r.to_preg());
        // The full register number, for `EVEX`: xmm16-xmm31 too.
        let h5 = |r: Reg| hw5(r.to_preg());
        let up = |r: Reg| is_upper(r.to_preg());
        // A `VEX` instruction the allocator gave an upper register: its
        // `EVEX` twin (see `crate::upper`). Check the original instruction's
        // registers, not only the twin's, so a twin that drops an unread
        // operand never falls back to VEX on an upper register.
        let twin;
        let mi = match crate::upper::as_evex_for_upper(mi) {
            Some(e) => {
                twin = e;
                &twin
            }
            None => mi,
        };
        match *mi {
            MInst::Mov { rd, rm } => {
                let (d, s) = (h(rd), h(rm));
                if d != s && !(peepholes() && (self.reg_eq[d as usize] & (1u16 << s)) != 0) {
                    self.mov_rr(Sz::Q, d, s);
                } else {
                    self.num_insts -= 1;
                }
            }
            MInst::MovImm { sz, rd, value } => {
                let value = if sz == Sz::L { value & 0xffff_ffff } else { value };
                let d = h(rd);
                if peepholes() && self.reg_const[d as usize] == Some(value) {
                    self.num_insts -= 1;
                } else if value == 0 && !flags_live {
                    self.grp1_rr(6, Sz::L, d, d);
                } else if peepholes() && let Some(s) = self.pick_const_reg(value, false) {
                    self.mov_rr(if value <= 0xFFFF_FFFF { Sz::L } else { Sz::Q }, d, s);
                } else {
                    self.mov_ri_compact(d, value, flags_live);
                }
            }
            MInst::Alu { op, sz, flags, rd, rn, rm } => {
                let (d, n, m) = (h(rd), h(rn), h(rm));
                if d == n {
                    self.alu_rr(op, sz, d, m);
                } else if d == m {
                    if op.commutes() {
                        self.alu_rr(op, sz, d, n);
                    } else if op == AluOp::Sub && !flags {
                        // rd = rn - rd
                        enc::rr(self.code, 0, sz == Sz::Q, 0xF7, 3, d, 0);
                        self.alu_rr(AluOp::Add, sz, d, n);
                    } else {
                        self.mov_rr(sz, R11H, n);
                        self.alu_rr(op, sz, R11H, m);
                        self.mov_rr(Sz::Q, d, R11H);
                    }
                } else if op == AluOp::Add && !flags && !flags_live {
                    self.lea(sz, d, Mem { base: n, index: m, shift: 0, disp: 0 });
                } else {
                    self.mov_rr(sz, d, n);
                    self.alu_rr(op, sz, d, m);
                }
            }
            MInst::AluImm { op, sz, flags, rd, rn, imm } => {
                let (d, n) = (h(rd), h(rn));
                if op == AluOp::Imul {
                    self.imul_rri(sz, d, n, imm);
                } else if d != n && matches!(sz, Sz::L | Sz::Q) && !flags && !flags_live
                    && let Some(disp) = match op {
                        AluOp::Add => Some(imm),
                        // Exact in 64-bit mode iff `imm != i32::MIN`.
                        AluOp::Sub => imm.checked_neg(),
                        _ => None,
                    }
                {
                    self.lea(sz, d, Mem::base(n, disp));
                } else {
                    if d != n {
                        self.mov_rr(sz, d, n);
                    }
                    let step = match (op, imm) {
                        (AluOp::Add, 1) | (AluOp::Sub, -1) => Some(0),
                        (AluOp::Add, -1) | (AluOp::Sub, 1) => Some(1),
                        _ => None,
                    };
                    let keep_cf = flags && self.carry_live;
                    match step {
                        // `inc` / `dec` (one byte shorter, macro-fuses with jcc):
                        // they leave CF alone, and no consumer reads it (`wave6_perf_and_logic.lean` §2).
                        Some(ext) if !keep_cf && matches!(sz, Sz::L | Sz::Q) => {
                            enc::rr(self.code, 0, sz == Sz::Q, 0xFF, ext, d, 0)
                        }
                        // `sub/add r, 128` -> `add/sub r, -128` (4 bytes vs 7);
                        // exact on value/ZF/SF/PF/OF (CF inverted, so `!keep_cf`).
                        _ if !keep_cf && sz != Sz::B && imm == 128 && op == AluOp::Sub => {
                            self.grp1_ri(0, sz, d, -128);
                        }
                        _ if !keep_cf && sz != Sz::B && imm == 128 && op == AluOp::Add => {
                            self.grp1_ri(5, sz, d, -128);
                        }
                        // `xor $-1, r32/r64` -> `not r32/r64` when flags are dead (-1B;
                        // `wave11_edit_fwd_memconst_and_bitmut.lean` §2, Theorems 9-10).
                        _ if peepholes()
                            && op == AluOp::Xor
                            && imm == -1
                            && !flags
                            && !flags_live
                            && matches!(sz, Sz::L | Sz::Q) =>
                        {
                            enc::rr(self.code, 0, sz == Sz::Q, 0xF7, 2, d, 0);
                        }
                        // Reuse a cached GPR holding a 32-bit immediate (-3..-4B, exact flags;
                        // `wave11_edit_fwd_memconst_and_bitmut.lean` §2, Theorems 7-8).
                        _ if peepholes()
                            && matches!(sz, Sz::L | Sz::Q)
                            && matches!(op, AluOp::Add | AluOp::Sub | AluOp::And | AluOp::Or | AluOp::Xor)
                            && !(-128..=127).contains(&imm)
                            && let Some(s) = if sz == Sz::Q {
                                self.pick_const_reg(imm as i64 as u64, false)
                            } else {
                                self.pick_const_low32_reg(imm as u32, false)
                            }
                            && (d == n || s != d) =>
                        {
                            self.alu_rr(op, sz, d, s);
                        }
                        _ => self.alu_ri(op, sz, d, imm),
                    }
                }
            }
            MInst::AluMem { op, sz, rd, rn, mem } => {
                let m = self.amode(mem);
                let d = h(rd);
                self.two_addr(sz, d, h(rn), m.uses(d), |me, d| {
                    if op == AluOp::Imul {
                        enc::rm(me.code, 0, sz == Sz::Q, 0x0FAF, d, m, false);
                    } else {
                        me.grp1_rm(op as u8, sz, d, m);
                    }
                });
            }
            MInst::AluMemImm { sz, op, mem, imm, locked } => {
                let m = self.amode(mem);
                if locked {
                    self.b(0xf0);
                }
                // No reader of this form needs CF, including fused atomic comparisons.
                let simm = match sz {
                    Sz::B => i32::from(imm as i8),
                    Sz::W => i32::from(imm as i16),
                    Sz::L | Sz::Q => imm,
                };
                match (op, simm) {
                    (AluOp::Add, 1) | (AluOp::Sub, -1) => {
                        let opcode = if sz == Sz::B { 0xfe } else { 0xff };
                        enc::rm(self.code, if sz == Sz::W { 0x66 } else { 0 }, sz == Sz::Q, opcode, 0, m, false);
                    }
                    (AluOp::Add, -1) | (AluOp::Sub, 1) => {
                        let opcode = if sz == Sz::B { 0xfe } else { 0xff };
                        enc::rm(self.code, if sz == Sz::W { 0x66 } else { 0 }, sz == Sz::Q, opcode, 1, m, false);
                    }
                    (AluOp::Add, 128) if sz != Sz::B => self.grp1_mi(5, sz, m, -128),
                    (AluOp::Sub, 128) if sz != Sz::B => self.grp1_mi(0, sz, m, -128),
                    _ if peepholes()
                        && let Some(s) = self.pick_const_for_mem_op(sz, imm, m) =>
                    {
                        self.grp1_mr(op as u8, sz, m, s);
                    }
                    _ => self.grp1_mi(op as u8, sz, m, imm),
                }
            }
            MInst::BitMemImm { op, mem, bit } => {
                debug_assert!(bit < 64);
                let m = self.amode(mem);
                enc::rm(self.code, 0, true, 0x0fba, op as u8, m, false);
                self.b(bit);
            }
            MInst::AluMemReg { sz, op, mem, rs } => {
                let m = self.amode(mem);
                self.grp1_mr(op as u8, sz, m, h(rs));
            }
            MInst::Cmp { sz, rn, rm } => {
                if peepholes() && self.matches_last_flags(mi) {
                    self.num_insts -= 1;
                } else {
                    self.grp1_rr(7, sz, h(rn), h(rm));
                }
            }
            MInst::CmpImm { sz, rn, imm } => {
                if peepholes() && self.matches_last_flags(mi) {
                    self.num_insts -= 1;
                } else if imm == 0 {
                    self.test_rr(sz, h(rn), h(rn));
                } else if peepholes()
                    && matches!(sz, Sz::L | Sz::Q)
                    && !(-128..=127).contains(&imm)
                    && let Some(s) = if sz == Sz::Q {
                        self.pick_const_reg(imm as i64 as u64, false)
                    } else {
                        self.pick_const_low32_reg(imm as u32, false)
                    }
                {
                    self.grp1_rr(7, sz, h(rn), s);
                } else {
                    self.grp1_ri(7, sz, h(rn), imm);
                }
            }
            MInst::CmpMemImm { sz, mem, imm } => {
                let m = self.amode(mem);
                if peepholes() && let Some(s) = self.pick_const_for_mem_op(sz, imm, m) {
                    self.grp1_mr(7, sz, m, s);
                } else {
                    self.grp1_mi(7, sz, m, imm);
                }
            }
            MInst::CmpMem { sz, rn, mem } => {
                let m = self.amode(mem);
                self.grp1_rm(7, sz, h(rn), m);
            }
            MInst::CmpMemRev { sz, mem, rm } => {
                let m = self.amode(mem);
                self.grp1_mr(7, sz, m, h(rm));
            }
            MInst::TestMem { sz, rn, mem } => {
                let m = self.amode(mem);
                let byte = sz == Sz::B;
                enc::rm(self.code, if sz == Sz::W { 0x66 } else { 0 }, sz == Sz::Q, if byte { 0x84 } else { 0x85 }, h(rn), m, byte);
            }
            MInst::ImulMemImm { sz, rd, mem, imm } => {
                let m = self.amode(mem);
                if (-128..=127).contains(&imm) {
                    enc::rm(self.code, 0, sz == Sz::Q, 0x6b, h(rd), m, false);
                    enc::imm8(self.code, imm);
                } else {
                    enc::rm(self.code, 0, sz == Sz::Q, 0x69, h(rd), m, false);
                    enc::imm32(self.code, imm);
                }
            }
            MInst::TestMemImm { sz, mem, imm } => {
                let m = self.amode(mem);
                // Narrow little-endian `test mem, imm` on `0..=0x7F` (L/Q -> B, -4B)
                // and `0..=0x7FFF_FFFF` (Q -> L, -1B) (`wave7_spill_zero_and_bits.lean` §1.4-1.5).
                let sz = if peepholes() && matches!(sz, Sz::L | Sz::Q) && (0..=0x7F).contains(&imm) {
                    Sz::B
                } else if peepholes() && sz == Sz::Q && imm >= 0 {
                    Sz::L
                } else {
                    sz
                };
                let opcode = if sz == Sz::B { 0xf6 } else { 0xf7 };
                enc::rm(self.code, if sz == Sz::W { 0x66 } else { 0 }, sz == Sz::Q, opcode, 0, m, false);
                match sz {
                    Sz::B => enc::imm8(self.code, imm),
                    Sz::W => enc::imm16(self.code, imm),
                    _ => enc::imm32(self.code, imm),
                }
            }
            MInst::Test { sz, rn, rm } => {
                if peepholes() && self.matches_last_flags(mi) {
                    self.num_insts -= 1;
                } else {
                    self.test_rr(sz, h(rn), h(rm));
                }
            }
            MInst::BtImm { rn, bit } => {
                debug_assert!(bit < 64);
                enc::rr(self.code, 0, bit >= 32, 0x0fba, 4, h(rn), 0);
                self.b(bit);
            }
            MInst::Bt { sz, rn, rm } => {
                debug_assert!(matches!(sz, Sz::L | Sz::Q));
                enc::rr(self.code, 0, sz == Sz::Q, 0x0fa3, h(rm), h(rn), 0);
            }
            MInst::BitMutImm { op, rd, rn, bit } => {
                debug_assert!(bit < 64);
                self.two_addr(Sz::Q, h(rd), h(rn), false, |me, d| {
                    enc::rr(me.code, 0, true, 0x0fba, op as u8, d, 0);
                    me.b(bit);
                });
            }
            MInst::Bts { sz, rd, rn, rm } => {
                debug_assert!(matches!(sz, Sz::L | Sz::Q));
                let (d, n, m) = (h(rd), h(rn), h(rm));
                self.two_addr(sz, d, n, d == m, |this, dst| {
                    enc::rr(this.code, 0, sz == Sz::Q, 0x0fab, m, dst, 0);
                });
            }
            MInst::TestImm { sz, rn, imm } => {
                if peepholes() && self.matches_last_flags(mi) {
                    self.num_insts -= 1;
                    return Ok(());
                }
                self.last_flags = None;
                let r = h(rn);
                // `0..=0x7F` preserves all flags (ZF, SF, PF, CF, OF) across widths;
                // `0x80..=0x7FFF_FFFF` preserves all flags when narrowing Q -> L.
                let sz = if matches!(sz, Sz::L | Sz::Q) && (0..=0x7F).contains(&imm) {
                    Sz::B
                } else if sz == Sz::Q && imm >= 0 {
                    Sz::L
                } else {
                    sz
                };
                if r == hw(RAX) {
                    self.accumulator_opcode(sz, 0xa8);
                } else {
                    let byte = sz == Sz::B;
                    enc::rr(self.code, if sz == Sz::W { 0x66 } else { 0 }, sz == Sz::Q,
                        if byte { 0xf6 } else { 0xf7 }, 0, r, if byte { 2 } else { 0 });
                }
                self.sized_imm(sz, imm);
            }
            MInst::Un { op, sz, rd, rn } => {
                self.two_addr(sz, h(rd), h(rn), false, |me, d| match op {
                    UnOp::Neg | UnOp::NegFlags | UnOp::Not => {
                        // F6 /n is the 8-bit form; a word needs the 0x66 prefix.
                        let (opc, byte) = if sz == Sz::B { (0xF6, 2) } else { (0xF7, 0) };
                        let ext = if matches!(op, UnOp::Neg | UnOp::NegFlags) { 3 } else { 2 };
                        enc::rr(me.code, if sz == Sz::W { 0x66 } else { 0 }, sz == Sz::Q, opc, ext, d, byte);
                    }
                    UnOp::Bswap => enc::op_plus_reg(me.code, sz == Sz::Q, 0x0FC8, d),
                });
            }
            MInst::Shift { op, sz, rd, rn } => {
                let d = h(rd);
                // (`two_addr` goes through r11 when rd is rcx.)
                self.two_addr(sz, d, h(rn), d == 1, |me, d| me.shift_cl(op, sz, d));
            }
            MInst::DoubleShift { left, sz, rd, rn, rm, amt } => {
                let d = h(rd);
                let opcode = if left { 0x0fa4 } else { 0x0fac } + u32::from(amt.is_none());
                let conflict = d == h(rm) || (amt.is_none() && d == hw(RCX));
                self.two_addr(sz, d, h(rn), conflict, |me, dest| {
                    // A word operand needs its operand-size prefix: without it
                    // `shld ax, dx, n` would be the 32-bit shift, which reads
                    // bits of the source above 15 and writes the upper half.
                    enc::rr(me.code, if sz == Sz::W { 0x66 } else { 0 }, sz == Sz::Q, opcode, h(rm), dest, 0);
                    if let Some(count) = amt { me.b(count); }
                });
            }
            MInst::ShiftImm { op, sz, rd, rn, amt } => {
                let (d, n) = (h(rd), h(rn));
                if !flags_live && op == ShOp::Shl && d != n && (1..=3).contains(&amt) && matches!(sz, Sz::L | Sz::Q) {
                    if amt == 1 {
                        self.lea(sz, d, Mem { base: n, index: n, shift: 0, disp: 0 });
                    } else {
                        enc::rm_index_only(self.code, sz == Sz::Q, 0x8D, d, n, amt, 0);
                    }
                } else if self.frame.features.bmi2 && d != n && !flags_live
                    && matches!(op, ShOp::Rol | ShOp::Ror) && matches!(sz, Sz::L | Sz::Q)
                {
                    // RORX saves the source copy when the allocator could not
                    // coalesce the rotate. Keep the shorter legacy form in-place.
                    let count = if op == ShOp::Rol { (sz.bits() as u8).wrapping_sub(amt) } else { amt };
                    enc::vex_gpr_rr(self.code, 0x03F0, 3, sz == Sz::Q, d, 0, n);
                    self.b(count & (sz.bits() as u8 - 1));
                } else {
                    self.two_addr(sz, d, n, false, |me, d| me.shift_imm(op, sz, d, amt));
                }
            }
            MInst::Lea { sz, rd, mem } => {
                let d = h(rd);
                let m = self.amode(mem);
                // Compact self-`Lea` shrinking when flags are dead
                // (`wave10_continuity_copyeq_and_fold.lean` §4, Theorems 17-19).
                if peepholes()
                    && matches!(sz, Sz::L | Sz::Q)
                    && m.index == enc::NONE
                    && m.base == d
                    && d != RSPH
                {
                    if m.disp == 0 {
                        if sz == Sz::Q || (self.u32_regs & (1u16 << d)) != 0 {
                            self.num_insts -= 1;
                            return Ok(());
                        }
                    } else if !flags_live {
                        if m.disp == 1 {
                            self.last_flags = None;
                            enc::rr(self.code, 0, sz == Sz::Q, 0xFF, 0, d, 0);
                            return Ok(());
                        } else if m.disp == -1 {
                            self.last_flags = None;
                            enc::rr(self.code, 0, sz == Sz::Q, 0xFF, 1, d, 0);
                            return Ok(());
                        } else if m.disp == 128 {
                            self.grp1_ri(5, sz, d, -128);
                            return Ok(());
                        } else if (d & 7) == 4 || (d == 0 && !(-128..=127).contains(&m.disp)) {
                            self.alu_ri(AluOp::Add, sz, d, m.disp);
                            return Ok(());
                        }
                    }
                }
                self.lea(sz, d, m);
            }
            MInst::LeaIndex { sz, rd, index, shift, disp } => {
                let (d, n) = (h(rd), h(index));
                debug_assert!((1..=3).contains(&shift) && matches!(sz, Sz::L | Sz::Q));
                if n == RSPH {
                    // SIB index == 4 (RSP) means "no index"; RSP is non-allocatable
                    // in normal codegen, but guard safely against direct test inputs.
                    self.mov_rr(sz, d, n);
                    self.shift_imm(ShOp::Shl, sz, d, shift);
                    if disp != 0 {
                        self.alu_ri(AluOp::Add, sz, d, disp);
                    }
                } else {
                    enc::rm_index_only(self.code, sz == Sz::Q, 0x8D, d, n, shift, disp);
                }
            }
            MInst::Ext { signed, from, to, rd, rn } => {
                let (d, n) = (h(rd), h(rn));
                if !signed && peepholes() {
                    if d == n {
                        match from {
                            Sz::B | Sz::W if (self.u8_regs & (1u16 << d)) != 0 => {
                                self.num_insts -= 1;
                                return Ok(());
                            }
                            Sz::L if (self.u32_regs & (1u16 << d)) != 0 => {
                                self.num_insts -= 1;
                                return Ok(());
                            }
                            _ => {}
                        }
                    } else {
                        match from {
                            Sz::B | Sz::W if (self.u8_regs & (1u16 << n)) != 0 => {
                                if (self.reg_eq[d as usize] & (1u16 << n)) != 0 {
                                    self.num_insts -= 1;
                                } else {
                                    self.mov_rr(Sz::L, d, n);
                                }
                                return Ok(());
                            }
                            Sz::L if (self.u32_regs & (1u16 << n)) != 0
                                && (self.reg_eq[d as usize] & (1u16 << n)) != 0 =>
                            {
                                self.num_insts -= 1;
                                return Ok(());
                            }
                            _ => {}
                        }
                    }
                }
                let w = to == Sz::Q;
                match (signed, from) {
                    (false, Sz::B) => enc::rr(self.code, 0, false, 0x0FB6, d, n, 2),
                    (false, Sz::W) if d == n && compress_mask == Some((self.pos(), n, true)) => {
                        self.num_insts -= 1;
                    }
                    (false, Sz::W) => enc::rr(self.code, 0, false, 0x0FB7, d, n, 0),
                    (false, _) => enc::rr(self.code, 0, false, 0x8B, d, n, 0),
                    (true, Sz::B) => enc::rr(self.code, 0, w, 0x0FBE, d, n, 2),
                    (true, Sz::W) => enc::rr(self.code, 0, w, 0x0FBF, d, n, 0),
                    (true, _) => {
                        if d == 0 && n == 0 {
                            // `cdqe` (`48 98`, 2B) vs `movsxd rax, eax` (`48 63 c0`, 3B).
                            self.code.extend_from_slice(&[0x48, 0x98]);
                        } else {
                            enc::rr(self.code, 0, true, 0x63, d, n, 0);
                        }
                    }
                }
            }
            MInst::Prefetch { hint, mem } => {
                let m = self.amode(mem);
                enc::rm(self.code, 0, false, 0x0F18, hint, m, false);
            }
            MInst::Load { op: op @ (LoadOp::V128 | LoadOp::V256 | LoadOp::V512), rd, mem } if up(rd) => {
                let m = self.amode(mem);
                let ll = match op {
                    LoadOp::V128 => VecLen::L128,
                    LoadOp::V256 => VecLen::L256,
                    _ => VecLen::L512,
                };
                self.evex_mem(&evex::VMOVDQU64, ll, h5(rd), m);
            }
            MInst::Load { op, rd, mem } => {
                self.load_reg(op, h(rd), self.amode(mem));
            }
            MInst::LoadFs { rd, disp } => {
                // fs: REX.W 8B /r with a SIB of no base and no index: an
                // absolute disp32 in the fs segment.
                let d = h(rd);
                self.code.extend_from_slice(&[0x64, 0x48 | (d >> 3) << 2, 0x8B, (d & 7) << 3 | 4, 0x25]);
                self.code.extend_from_slice(&disp.to_le_bytes());
            }
            MInst::TlsLoad { rd, target, offset } => {
                // fs: REX.W 8B /r with a SIB of no base and no index: an
                // absolute disp32 in the fs segment, relocated.
                let d = h(rd);
                self.code.extend_from_slice(&[0x64, 0x48 | (d >> 3) << 2, 0x8B, (d & 7) << 3 | 4, 0x25]);
                let at = self.code.len();
                self.code.extend_from_slice(&[0; 4]);
                self.reloc(at, RelocKind::X86TpOff32, target, i64::from(offset));
            }
            MInst::TlsStore { rs, target, offset } => {
                let s = h(rs);
                self.code.extend_from_slice(&[0x64, 0x48 | (s >> 3) << 2, 0x89, (s & 7) << 3 | 4, 0x25]);
                let at = self.code.len();
                self.code.extend_from_slice(&[0; 4]);
                self.reloc(at, RelocKind::X86TpOff32, target, i64::from(offset));
            }
            MInst::LoadSymbol { op, rd, target, offset } => {
                let at = self.load_reg(op, h(rd), Mem::rip());
                self.reloc(at, RelocKind::X86PcRel32, target, i64::from(offset));
            }
            MInst::Store { op: op @ (StoreOp::V128 | StoreOp::V256 | StoreOp::V512), rs, mem } if up(rs) => {
                let m = self.amode(mem);
                let ll = match op {
                    StoreOp::V128 => VecLen::L128,
                    StoreOp::V256 => VecLen::L256,
                    _ => VecLen::L512,
                };
                self.evex_mem(&evex::VMOVDQU64_ST, ll, h5(rs), m);
            }
            MInst::Store { op, rs, mem } => {
                let m = self.amode(mem);
                let s = h(rs);
                match op {
                    StoreOp::B8 => self.store(Sz::B, s, m),
                    StoreOp::W16 => self.store(Sz::W, s, m),
                    StoreOp::L32 => self.store(Sz::L, s, m),
                    StoreOp::Q64 => self.store(Sz::Q, s, m),
                    StoreOp::Be16 => { enc::rm(self.code, 0x66, false, 0x0F38F1, s, m, false); }
                    StoreOp::Be32 => { enc::rm(self.code, 0, false, 0x0F38F1, s, m, false); }
                    StoreOp::Be64 => { enc::rm(self.code, 0, true, 0x0F38F1, s, m, false); }
                    StoreOp::F16 => {
                        self.movdq_from_xmm(false, s, R11H);
                        self.store(Sz::W, R11H, m);
                    }
                    StoreOp::F32 => { self.sse_m(sse::MOVSS_ST, s, m); }
                    StoreOp::F64 => { self.sse_m(sse::MOVSD_ST, s, m); }
                    StoreOp::V128 => { self.sse_m(sse::MOVUPS_ST, s, m); }
                    StoreOp::V256 => self.vmovups256_st(s, m),
                    StoreOp::V512 => self.vmovdqu512_st(s, m),
                }
            }
            MInst::StoreImm { sz, imm, mem } => {
                let m = self.amode(mem);
                self.store_imm(sz, m, imm);
            }
            MInst::Setcc { cc, rd } => {
                let d = h(rd);
                let zeroed = std::mem::take(&mut self.setcc_zeroed);
                let already_u8 = peepholes() && (self.u8_regs & (1u16 << d)) != 0;
                // When `setcc_zero_first` could not hoist `xor` before the compare and
                // flags are dead after `Setcc`, `sbb d32, d32; neg/inc d32` is 2 bytes
                // shorter than `setb/setae d8; movzbl d8, d32` with zero partial-reg write
                // (`wave5_store_merge_and_opts.lean` §2).
                if !zeroed && !already_u8 && !flags_live && peepholes() && matches!(cc, Cc::B | Cc::Ae) {
                    self.grp1_rr(3, Sz::L, d, d);
                    if cc == Cc::B {
                        enc::rr(self.code, 0, false, 0xF7, 3, d, 0);
                    } else {
                        enc::rr(self.code, 0, false, 0xFF, 0, d, 0);
                    }
                    return Ok(());
                }
                match cc {
                    Cc::FEq | Cc::FNe => {
                        let (c1, c2, opc) = if cc == Cc::FEq { (Cc::Np, Cc::E, 0x20) } else { (Cc::P, Cc::Ne, 0x08) };
                        self.setcc(c1, R11H);
                        self.setcc(c2, d);
                        enc::rr(self.code, 0, false, opc, R11H, d, 3);
                    }
                    _ => self.setcc(cc, d),
                }
                if !zeroed && !already_u8 {
                    enc::rr(self.code, 0, false, 0x0FB6, d, d, 2);
                }
            }
            MInst::SbbMask { sz, rd } => {
                let d = h(rd);
                self.grp1_rr(3, sz, d, d);
            }
            MInst::Cmov { sz, cc, rd, rn, rm } => {
                let sz = if sz == Sz::Q { Sz::Q } else { Sz::L };
                let (d, mut x, mut y, mut cc) = (h(rd), h(rn), h(rm), cc);
                if x == y {
                    if d != x {
                        self.mov_rr(sz, d, x);
                    }
                    return Ok(());
                }
                if cc == Cc::FEq {
                    (x, y, cc) = (y, x, Cc::FNe);
                }
                if cc == Cc::FNe {
                    // d = (ne || p) ? x : y
                    let t = if d == y {
                        d
                    } else if d != x {
                        self.mov_rr(sz, d, y);
                        d
                    } else {
                        self.mov_rr(sz, R11H, y);
                        R11H
                    };
                    self.cmov(sz, Cc::Ne, t, x);
                    self.cmov(sz, Cc::P, t, x);
                    if t != d {
                        self.mov_rr(sz, d, t);
                    }
                } else if d == x {
                    self.cmov(sz, cc.invert(), d, y);
                } else {
                    if d != y {
                        self.mov_rr(sz, d, y);
                    }
                    self.cmov(sz, cc, d, x);
                }
            }
            MInst::FCmov { cc, rd, rn, rm } => {
                let (d, x, y) = (h(rd), h(rn), h(rm));
                if x == y {
                    self.movaps(d, x);
                } else if d == x {
                    let js = self.jump_if8(cc);
                    self.movaps(d, y);
                    self.bind8s(js);
                } else {
                    self.movaps(d, y);
                    let js = self.jump_if8(cc.invert());
                    self.movaps(d, x);
                    self.bind8s(js);
                }
            }
            MInst::Cqo { sz } => {
                if sz == Sz::Q {
                    self.b(0x48);
                }
                self.b(0x99);
            }
            MInst::Div { signed, sz, rm } => {
                // F6 /n is the 8-bit form (a byte operand may need a REX prefix);
                // a word operand needs the 0x66 operand-size prefix.
                let (opc, byte) = if sz == Sz::B { (0xF6, 2) } else { (0xF7, 0) };
                enc::rr(self.code, if sz == Sz::W { 0x66 } else { 0 }, sz == Sz::Q, opc, if signed { 7 } else { 6 }, h(rm), byte);
            }
            MInst::Mul1 { signed, sz, rm } => {
                let (opc, byte) = if sz == Sz::B { (0xF6, 2) } else { (0xF7, 0) };
                enc::rr(self.code, if sz == Sz::W { 0x66 } else { 0 }, sz == Sz::Q, opc, if signed { 5 } else { 4 }, h(rm), byte);
            }
            MInst::Bit { op, sz, rd, rn } => {
                let (d, n) = (h(rd), h(rn));
                let w = sz == Sz::Q;
                let bits = sz.bits();
                match op {
                    BitOp::Lzcnt => enc::rr(self.code, 0xF3, w, 0x0FBD, d, n, 0),
                    BitOp::Tzcnt => enc::rr(self.code, 0xF3, w, 0x0FBC, d, n, 0),
                    BitOp::Popcnt => enc::rr(self.code, 0xF3, w, 0x0FB8, d, n, 0),
                    BitOp::CtzNonZero => enc::rr(self.code, 0, w, 0x0FBC, d, n, 0),
                    BitOp::Bsr => enc::rr(self.code, 0, w, 0x0FBD, d, n, 0),
                    BitOp::ClzNonZero if self.frame.features.lzcnt => {
                        enc::rr(self.code, 0xF3, w, 0x0FBD, d, n, 0);
                    }
                    BitOp::ClzNonZero => {
                        enc::rr(self.code, 0, w, 0x0FBD, d, n, 0);
                        self.grp1_ri(6, Sz::L, d, bits as i32 - 1);
                    }
                    BitOp::Clz if self.frame.features.lzcnt => {
                        enc::rr(self.code, 0xF3, w, 0x0FBD, d, n, 0);
                    }
                    BitOp::Clz => {
                        enc::rr(self.code, 0, w, 0x0FBD, d, n, 0);
                        self.mov_ri(R11H, 2 * bits as u64 - 1);
                        self.cmov(Sz::L, Cc::E, d, R11H);
                        self.grp1_ri(6, Sz::L, d, bits as i32 - 1);
                    }
                    BitOp::Ctz if self.frame.features.bmi1 => {
                        enc::rr(self.code, 0xF3, w, 0x0FBC, d, n, 0);
                    }
                    BitOp::Ctz => {
                        enc::rr(self.code, 0, w, 0x0FBC, d, n, 0);
                        self.mov_ri(R11H, bits as u64);
                        self.cmov(Sz::L, Cc::E, d, R11H);
                    }
                }
            }
            MInst::Bmi { op, sz, rd, rn, rm } => {
                let (d, n, m) = (h(rd), h(rn), h(rm));
                let w = sz == Sz::Q;
                // In-place BMI2 shifts with count already in `rcx` and dead flags:
                // legacy `shl/shr/sar d, cl` is 2-3 bytes vs 5-byte VEX (`wave2c_tuning.lean` §2),
                // but costs 3 uops and reads RFLAGS on Intel; restrict to `-Os`/`-Oz` (`min_size`,
                // `wave20_bt_adc_bmi2_loadext.lean` §1 T4).
                if self.min_size && d == n && m == hw(RCX) && !flags_live {
                    match op {
                        BmiOp::Shlx => { self.shift_cl(ShOp::Shl, sz, d); return Ok(()); }
                        BmiOp::Shrx => { self.shift_cl(ShOp::Shr, sz, d); return Ok(()); }
                        BmiOp::Sarx => { self.shift_cl(ShOp::Sar, sz, d); return Ok(()); }
                        _ => {}
                    }
                }
                match op {
                    BmiOp::Bextr => enc::vex_gpr_rr(self.code, 0x02F7, 0, w, d, m, n),
                    BmiOp::Bzhi => enc::vex_gpr_rr(self.code, 0x02F5, 0, w, d, m, n),
                    BmiOp::Pdep => enc::vex_gpr_rr(self.code, 0x02F5, 3, w, d, n, m),
                    BmiOp::Pext => enc::vex_gpr_rr(self.code, 0x02F5, 2, w, d, n, m),
                    BmiOp::Shlx => enc::vex_gpr_rr(self.code, 0x02F7, 1, w, d, m, n),
                    BmiOp::Shrx => enc::vex_gpr_rr(self.code, 0x02F7, 3, w, d, m, n),
                    BmiOp::Sarx => enc::vex_gpr_rr(self.code, 0x02F7, 2, w, d, m, n),
                    BmiOp::Andn => enc::vex_gpr_rr(self.code, 0x02F2, 0, w, d, n, m),
                }
            }
            MInst::BmiUn { op, sz, rd, rn } => {
                let ext = match op {
                    BmiUnOp::Blsr => 1,
                    BmiUnOp::Blsmsk => 2,
                    BmiUnOp::Blsi => 3,
                };
                enc::vex_gpr_rr(self.code, 0x02F3, 0, sz == Sz::Q, ext, h(rd), h(rn));
            }
            MInst::Rorx { sz, rd, rn, amt } => {
                let (d, n) = (h(rd), h(rn));
                let bits: u8 = if sz == Sz::Q { 64 } else { 32 };
                let k = amt & (bits - 1);
                // In-place `rorx d, d, k` with dead flags shrinks from 6 bytes to
                // 2-4 bytes via legacy `ror`/`rol` under `-Os`/`-Oz` (`min_size`),
                // while `-O3` keeps 1-uop flag-free `rorx` to avoid partial-flag
                // RFLAGS stalls (`wave20_bt_adc_bmi2_loadext.lean` §1 T1–T3).
                if self.min_size && d == n && !flags_live && k != 0 {
                    if k == 1 {
                        self.shift_imm(ShOp::Ror, sz, d, 1);
                    } else if k == bits - 1 {
                        self.shift_imm(ShOp::Rol, sz, d, 1);
                    } else {
                        self.shift_imm(ShOp::Ror, sz, d, k);
                    }
                } else {
                    enc::vex_gpr_rr(self.code, 0x03F0, 3, sz == Sz::Q, d, 0, n);
                    self.b(amt);
                }
            }
            MInst::Mulx { sz, hi, lo, rm } => {
                let hi_hw = h(hi);
                let lo_hw = lo.map_or(hi_hw, h);
                debug_assert!(lo.is_none() || hi_hw != lo_hw, "mulx dual-output hi and lo must be distinct");
                enc::vex_gpr_rr(self.code, 0x02F6, 3, sz == Sz::Q, hi_hw, lo_hw, h(rm));
            }
            MInst::Crc32 { sz, rd, rn, rm } => {
                let (d, n, m) = (h(rd), h(rn), h(rm));
                self.two_addr(sz, d, n, d == m, |me, dst| match sz {
                    Sz::B => enc::rr(me.code, 0xF2, false, 0x0F38F0, dst, m, 2),
                    Sz::W => {
                        me.b(0x66);
                        enc::rr(me.code, 0xF2, false, 0x0F38F1, dst, m, 0);
                    }
                    Sz::L => enc::rr(me.code, 0xF2, false, 0x0F38F1, dst, m, 0),
                    Sz::Q => enc::rr(me.code, 0xF2, true, 0x0F38F1, dst, m, 0),
                });
            }
            MInst::Crc32Mem { sz, rd, rn, mem } => {
                let m = self.amode(mem);
                let d = h(rd);
                self.two_addr(sz, d, h(rn), m.uses(d), |me, dst| match sz {
                    Sz::B => {
                        enc::rm(me.code, 0xF2, false, 0x0F38F0, dst, m, false);
                    }
                    Sz::W => {
                        me.b(0x66);
                        enc::rm(me.code, 0xF2, false, 0x0F38F1, dst, m, false);
                    }
                    Sz::L => {
                        enc::rm(me.code, 0xF2, false, 0x0F38F1, dst, m, false);
                    }
                    Sz::Q => {
                        enc::rm(me.code, 0xF2, true, 0x0F38F1, dst, m, false);
                    }
                });
            }
            MInst::FMov { rd, rn } => {
                if rd != rn
                    && !(!up(rd) && !up(rn) && !self.frame.ymm && !self.frame.zmm && self.can_elide_vmov(h(rd), h(rn)))
                {
                    self.movaps(h(rd), h(rn));
                } else {
                    self.num_insts -= 1;
                }
            }
            MInst::VMov { rd, rn } if rd != rn && (up(rd) || up(rn)) => {
                self.vmov_upper(rd.to_preg(), rn.to_preg());
            }
            MInst::VMov { rd, rn } => {
                if rd != rn && !self.can_elide_vmov(h(rd), h(rn)) {
                    if self.frame.zmm {
                        self.vmovaps512(h(rd), h(rn));
                    } else if self.frame.ymm {
                        self.vmovaps256(h(rd), h(rn));
                    } else {
                        self.movaps(h(rd), h(rn));
                    }
                } else {
                    self.num_insts -= 1;
                }
            }
            MInst::FConst { sz, rd, bits } => self.fconst(sz, h(rd), bits),
            MInst::VConst { rd, bits } if up(rd) => self.vconst_upper(rd.to_preg(), &bits),
            MInst::VConst256 { rd, bits } if up(rd) => self.vconst_upper(rd.to_preg(), &bits),
            MInst::VConst { rd, bits } => self.vconst(h(rd), bits),
            MInst::VConst256 { rd, bits } => self.vconst256(h(rd), bits),
            MInst::VConst512 { rd, idx } => self.vconst512(h5(rd), self.consts512[idx as usize]),
            MInst::Evex { op, ll, rd, rn, rm, imm } => self.evex_rr(op, ll, h5(rd), h5(rn), h5(rm), imm, Mask::NONE),
            MInst::EvexTern { op, ll, rd, ra, rb, rc, imm } => {
                let (d, a, b, c) = (h5(rd), h5(ra), h5(rb), h5(rc));
                let copy = |me: &mut Self, d: u8, s: u8| {
                    if d != s {
                        me.evex_rr(&evex::VMOVDQA64, ll, d, s, s, 0, Mask::NONE);
                    }
                };
                if d == b && let Some(alt) = crate::inst::permt2(op) {
                    // `rd` holds the first table: `vpermt2* rd, idx, b`.
                    self.evex_rr(alt, ll, d, a, c, imm, Mask::NONE);
                } else if d == a || (d != b && d != c) {
                    copy(self, d, a);
                    self.evex_rr(op, ll, d, b, c, imm, Mask::NONE);
                } else if let Some(op213) = crate::inst::fma213(op) {
                    // `rd` holds a factor: `vfmadd213 rd, other factor, addend`.
                    let other = if d == b { c } else { b };
                    self.evex_rr(op213, ll, d, other, a, imm, Mask::NONE);
                } else if crate::inst::is_ternlog(op) {
                    // `rd` holds `rb` or `rc`: `vpternlog` reads that input
                    // from its destination instead, with the truth table
                    // permuted to match.
                    if d == b {
                        self.evex_rr(op, ll, d, a, c, crate::inst::tern_permute(imm, [1, 0, 2]), Mask::NONE);
                    } else {
                        self.evex_rr(op, ll, d, b, a, crate::inst::tern_permute(imm, [2, 1, 0]), Mask::NONE);
                    }
                } else {
                    // `rd` holds another input: work in the scratch register.
                    self.xscratch_mask = None;
                    let x = self.frame.xscratch;
                    copy(self, x, a);
                    self.evex_rr(op, ll, x, b, c, imm, Mask::NONE);
                    copy(self, d, x);
                }
            }
            MInst::VpermbZeroConst { rd, index, source, mask } => {
                let k = if self.vpermb_mask == Some(mask) {
                    2
                } else {
                    self.load_permute_mask(1, mask);
                    1
                };
                let rm = match source {
                    PermuteSrc::Reg(r) => RegMem::Reg(h5(r)),
                    PermuteSrc::Mem(m) => RegMem::Mem(self.amode(m)),
                };
                let a = EvexArgs { ll: VecLen::L512, reg: h5(rd), vvvv: h5(index), rm, mask: Mask::zero(k), bcst: false, imm: 0 };
                self.evex_enc(&evex::VPERMB, a);
            }
            MInst::EvexCmpVec { cmp, to_vec, rd, rn, rm, imm } => {
                let ll = VecLen::L512;
                self.evex_enc(cmp, EvexArgs { ll, reg: 1, vvvv: h(rn), rm: RegMem::Reg(h(rm)), mask: Mask::NONE, bcst: false, imm });
                let d = h(rd);
                if to_vec.form.rm == evex::Opd::K {
                    self.evex_enc(to_vec, EvexArgs { ll, reg: d, vvvv: 0, rm: RegMem::Reg(1), mask: Mask::NONE, bcst: false, imm: 0 });
                } else {
                    // `vpternlog rd{k1}{z}, rd, rd, $0xff`: ones where k1 is set.
                    self.evex_enc(to_vec, EvexArgs { ll, reg: d, vvvv: d, rm: RegMem::Reg(d), mask: Mask::zero(1), bcst: false, imm: 0xFF });
                }
            }
            MInst::EvexToGpr { op, ll, kw, rd, rn, rm, imm } => {
                let a = if op.form.vvvv.is_some() {
                    EvexArgs { ll, reg: 1, vvvv: h(rn), rm: RegMem::Reg(h(rm)), mask: Mask::NONE, bcst: false, imm }
                } else {
                    EvexArgs { ll, reg: 1, vvvv: 0, rm: RegMem::Reg(h(rn)), mask: Mask::NONE, bcst: false, imm: 0 }
                };
                self.evex_enc(op, a);
                self.kmov_from_k1(kw, h(rd));
                if kw == KWidth::W {
                    self.compress_mask = Some((self.pos(), h(rd), false));
                }
            }
            MInst::EvexK { op, ll, kw, mode, k, rd, src, rn, rm, imm } => {
                let (d, n, m) = (h(rd), h(rn), h(rm));
                // `src` is an operand of the merge form only: the register
                // allocator leaves it alone otherwise.
                let s = if mode == KMode::Merge { h(src) } else { d };
                let copy = |me: &mut Self, d: u8, s: u8| {
                    if d != s {
                        me.evex_rr(&evex::VMOVDQA64, ll, d, s, s, 0, Mask::NONE);
                    }
                };
                self.kmov_to_k1(kw, h(k));
                match mode {
                    KMode::Zero => self.evex_rr(op, ll, d, n, m, imm, Mask::zero(1)),
                    KMode::Blend => self.evex_rr(op, ll, d, n, m, imm, Mask::merge(1)),
                    // The lanes `k1` clears keep `src`: start from it.
                    KMode::Merge if d == s || (d != n && d != m) => {
                        copy(self, d, s);
                        self.evex_rr(op, ll, d, n, m, imm, Mask::merge(1));
                    }
                    KMode::Merge => {
                        // `rd` holds another input: work in the scratch register.
                        self.xscratch_mask = None;
                        let x = self.frame.xscratch;
                        copy(self, x, s);
                        self.evex_rr(op, ll, x, n, m, imm, Mask::merge(1));
                        copy(self, d, x);
                    }
                }
            }
            MInst::EvexMaskLoad { op, ll, kw, merge, k, rd, src, mem } => {
                let m = self.amode(mem);
                let d = h(rd);
                // The address and the mask are general registers, so `rd`
                // can only share its register with `src`.
                if merge && d != h(src) {
                    self.evex_rr(&evex::VMOVDQA64, ll, d, h(src), h(src), 0, Mask::NONE);
                }
                self.kmov_to_k1(kw, h(k));
                let mask = if merge { Mask::merge(1) } else { Mask::zero(1) };
                self.evex_enc(op, EvexArgs { ll, reg: d, vvvv: 0, rm: RegMem::Mem(m), mask, bcst: false, imm: 0 });
            }
            MInst::EvexMaskStore { op, ll, kw, k, rs, mem } => {
                let m = self.amode(mem);
                let reuse = op.name == evex::VPCOMPRESSD.name
                    && kw == KWidth::W && compress_mask == Some((self.pos(), h(k), false));
                if !reuse {
                    self.kmov_to_k1(kw, h(k));
                }
                self.evex_enc(op, EvexArgs { ll, reg: h(rs), vvvv: 0, rm: RegMem::Mem(m), mask: Mask::merge(1), bcst: false, imm: 0 });
                if reuse {
                    self.compress_mask = Some((self.pos(), h(k), true));
                }
            }
            MInst::VConcat { rd, lo, hi } => {
                let opc = if self.frame.avx2 { 0x38 } else { 0x18 };
                enc::vex_rr(self.code, VexMap::Of3a, VexPp::P66, false, true, opc, h(rd), h(lo), h(hi));
                self.b(1);
            }
            MInst::VConcatMem { rd, lo, mem } => {
                let m = self.amode(mem);
                let opc = if self.frame.avx2 { 0x38 } else { 0x18 };
                enc::vex_rm(self.code, VexMap::Of3a, VexPp::P66, false, true, opc, h(rd), h(lo), m);
                self.b(1);
            }
            MInst::VHalfHi { rd, rn } => {
                let opc = if self.frame.avx2 { 0x39 } else { 0x19 };
                enc::vex_rr(self.code, VexMap::Of3a, VexPp::P66, false, true, opc, h(rn), 0, h(rd));
                self.b(1);
            }
            MInst::VHalfHiStore { rn, mem } => {
                let m = self.amode(mem);
                let opc = if self.frame.avx2 { 0x39 } else { 0x19 };
                enc::vex_rm(self.code, VexMap::Of3a, VexPp::P66, false, true, opc, h(rn), 0, m);
                self.b(1);
            }
            MInst::VexAlu256 { op, rd, rn, rm } => {
                let (map, pp, w, opc) = op.to_vex().expect("VexAlu256 op has VEX map");
                let (mut n, mut m) = (h(rn), h(rm));
                if map == VexMap::Of && !w && n < 8 && m >= 8 && is_strictly_comm_vex_of(op) {
                    std::mem::swap(&mut n, &mut m);
                }
                enc::vex_rr(self.code, map, pp, w, true, opc, h(rd), n, m);
            }
            MInst::VexAluMem256 { op, rd, rn, mem } => {
                let m = self.amode(mem);
                let (map, pp, w, opc) = op.to_vex().expect("VexAluMem256 op has VEX map");
                enc::vex_rm(self.code, map, pp, w, true, opc, h(rd), h(rn), m);
            }
            MInst::VexUnMem256 { op, rd, mem } => {
                let m = self.amode(mem);
                let (map, pp, w, opc) = op.to_vex().expect("VexUnMem256 op has VEX map");
                enc::vex_rm(self.code, map, pp, w, true, opc, h(rd), 0, m);
            }
            MInst::VexAluImm256 { op: sse::VPBLENDD, rd, rn, rm, imm } if up(rd) || up(rn) || up(rm) => {
                self.blend_upper(rd.to_preg(), rn.to_preg(), rm.to_preg(), imm);
            }
            MInst::VexAluImm256 { op, rd, rn, rm, imm } => {
                let (map, pp, w, opc) = op.to_vex().expect("VexAluImm256 op has VEX map");
                enc::vex_rr(self.code, map, pp, w, true, opc, h(rd), h(rn), h(rm));
                self.b(imm);
            }
            MInst::VexUn256 { op, rd, rn } => {
                let (map, pp, w, opc) = op.to_vex().expect("VexUn256 op has VEX map");
                enc::vex_rr(self.code, map, pp, w, true, opc, h(rd), 0, h(rn));
            }
            MInst::VexUnImm256 { op, rd, rn, imm } => {
                let (map, pp, w, opc) = op.to_vex().expect("VexUnImm256 op has VEX map");
                enc::vex_rr(self.code, map, pp, w, true, opc, h(rd), 0, h(rn));
                self.b(imm);
            }
            MInst::Vcvtps2ph { wide, rd, rn, imm } => {
                enc::vex_rr(self.code, VexMap::Of3a, VexPp::P66, false, wide, 0x1D, h(rn), 0, h(rd));
                self.b(imm);
            }
            MInst::VexShiftImm256 { op, ext, rd, rn, amt } => {
                let (map, pp, w, opc) = op.to_vex().expect("VexShiftImm256 op has VEX map");
                enc::vex_rr(self.code, map, pp, w, true, opc, ext, h(rd), h(rn));
                self.b(amt);
            }
            MInst::VexBlendv256 { op, rd, rn, rm, mask } => {
                let (map, pp, w, opc) = op.to_vex().expect("VexBlendv256 op has VEX map");
                enc::vex_rr_is4(self.code, map, pp, w, true, opc, h(rd), h(rn), h(rm), h(mask));
            }
            MInst::VexMovmsk256 { op, rd, rn } => {
                let (map, pp, w, opc) = op.to_vex().expect("VexMovmsk256 op has VEX map");
                enc::vex_rr(self.code, map, pp, w, true, opc, h(rd), 0, h(rn));
            }
            MInst::VexPtest256 { cc, rd, rn, rm } => {
                enc::vex_rr(self.code, VexMap::Of38, VexPp::P66, false, true, 0x17, h(rn), 0, h(rm));
                let d = h(rd);
                self.setcc(cc, d);
                enc::rr(self.code, 0, false, 0x0FB6, d, d, 2);
            }
            MInst::VexBlendv { op, wide, rd, rn, rm, mask } => {
                let (map, pp, w, opc) = op.to_vex().expect("VexBlendv op has VEX map");
                enc::vex_rr_is4(self.code, map, pp, w, wide, opc, h(rd), h(rn), h(rm), h(mask));
            }
            MInst::VTest { op, wide, rn, rm } => {
                if op == sse::PTEST && !wide {
                    self.sse(op, h(rn), h(rm));
                } else {
                    let (map, pp, w, opc) = op.to_vex().expect("VTest op has VEX map");
                    enc::vex_rr(self.code, map, pp, w, wide, opc, h(rn), 0, h(rm));
                }
            }
            MInst::VexBroadcastMem { op, wide, rd, mem } => {
                let m = self.amode(mem);
                let (map, pp, w, opc) = op.to_vex().expect("VexBroadcastMem op has VEX map");
                enc::vex_rm(self.code, map, pp, w, wide, opc, h(rd), 0, m);
            }
            MInst::VexBroadcastSym { op, wide, rd, target, offset } => {
                let (map, pp, w, opc) = op.to_vex().expect("VexBroadcastSym op has VEX map");
                let at = enc::vex_rm(self.code, map, pp, w, wide, opc, h(rd), 0, Mem::rip());
                self.reloc(at, RelocKind::X86PcRel32, target, i64::from(offset));
            }
            MInst::VexMaskLoad { pd, int, wide, rd, mask, mem } => {
                let m = self.amode(mem);
                // `vpmaskmovd`/`q` (AVX2) select the lane size with `VEX.W`.
                let (opc, w) = if int { (0x8C, pd) } else if pd { (0x2D, false) } else { (0x2C, false) };
                enc::vex_rm(self.code, VexMap::Of38, VexPp::P66, w, wide, opc, h(rd), h(mask), m);
            }
            MInst::VexMaskStore { pd, int, wide, rs, mask, mem } => {
                let m = self.amode(mem);
                let (opc, w) = if int { (0x8E, pd) } else if pd { (0x2F, false) } else { (0x2E, false) };
                enc::vex_rm(self.code, VexMap::Of38, VexPp::P66, w, wide, opc, h(rs), h(mask), m);
            }
            MInst::VexDot { op, wide, rd, ra, rb, rc } => {
                let (d, a, b, c) = (h(rd), h(ra), h(rb), h(rc));
                let dot = |me: &mut Self, d: u8| {
                    enc::vex_rr(me.code, VexMap::Of38, VexPp::P66, false, wide, op.opcode(), d, b, c);
                };
                let copy = |me: &mut Self, d: u8, s: u8| {
                    if wide { me.vmovaps256(d, s) } else { me.movaps(d, s) }
                };
                if d == a || (d != b && d != c) {
                    copy(self, d, a);
                    dot(self, d);
                } else {
                    // `rd` holds a multiplicand: accumulate in the scratch register.
                    self.xscratch_mask = None;
                    let x = self.frame.xscratch;
                    copy(self, x, a);
                    dot(self, x);
                    copy(self, d, x);
                }
            }
            MInst::VexGather { op, wide, rd, src, base, idx, scale, disp, mask, mt } => {
                let (d, s, b, i, m, t) = (h(rd), h(src), h(base), h(idx), h(mask), h(mt));
                // `rd` and `mt` are early defs: the allocator never gives them
                // the register of an input or of each other, which is what
                // keeps the gather from `#UD`.
                // `copy(d, s)` comes first, so `rd` must not hold the mask
                // that `copy(t, m)` reads next.
                assert!(d != i && d != t && i != t && d != m, "{}: destination, index and mask must differ", op.name());
                let dst_wide = op.dst_wide(wide);
                let copy = |me: &mut Self, d: u8, s: u8| {
                    if dst_wide { me.vmovaps256(d, s) } else { me.movaps(d, s) }
                };
                copy(self, d, s);
                // The gather zeroes its mask register: work on a copy.
                copy(self, t, m);
                let (opc, w) = op.encoding();
                enc::vex_vsib(self.code, VexMap::Of38, VexPp::P66, w, wide, opc, d, t, b, i, scale, disp);
            }
            MInst::Fma { op, kind, rd, ra, rb, rc } => {
                let (d, a, b, c) = (h(rd), h(ra), h(rb), h(rc));
                let (w, l, scalar) = match kind {
                    FmaKind::Ss => (false, false, true),
                    FmaKind::Sd => (true, false, true),
                    FmaKind::Ps128 => (false, false, false),
                    FmaKind::Pd128 => (true, false, false),
                    FmaKind::Ps256 => (false, true, false),
                    FmaKind::Pd256 => (true, true, false),
                };
                let low = match (op, scalar) {
                    (FmaOp::Fmadd, false) => 0x08,
                    (FmaOp::Fmadd, true) => 0x09,
                    (FmaOp::Fmsub, false) => 0x0A,
                    (FmaOp::Fmsub, true) => 0x0B,
                    (FmaOp::Fnmadd, false) => 0x0C,
                    (FmaOp::Fnmadd, true) => 0x0D,
                    (FmaOp::Fnmsub, false) => 0x0E,
                    (FmaOp::Fnmsub, true) => 0x0F,
                    (FmaOp::Fmaddsub, false) => 0x06,
                    (FmaOp::Fmsubadd, false) => 0x07,
                    _ => unreachable!("fmaddsub/fmsubadd are packed-only"),
                };
                let (form, vvvv, rm) = if d == c {
                    (0xB0, a, b)
                } else if d == b {
                    (0xA0, a, c)
                } else if d == a {
                    (0x90, c, b)
                } else {
                    if l {
                        self.vmovaps256(d, c);
                    } else {
                        self.movaps(d, c);
                    }
                    (0xB0, a, b)
                };
                enc::vex_rr(self.code, VexMap::Of38, VexPp::P66, w, l, form | low, d, vvvv, rm);
            }
            MInst::VAlu { op, comm, rd, rn, rm } => {
                let (d, mut n, mut m) = (h(rd), h(rn), h(rm));
                if self.frame.avx && matches!(vex128_kind(op), Some(Vex128Kind::V3 | Vex128Kind::V2MemOnly)) {
                    if comm && n < 8 && m >= 8 && let Some((VexMap::Of, _, false, _)) = op.to_vex() {
                        std::mem::swap(&mut n, &mut m);
                    }
                    self.sse3(op, d, n, m);
                } else if d == m && d != n && comm {
                    self.sse(op, d, n);
                } else {
                    self.two_addr_x(d, n, d == m, |me, d| me.sse(op, d, m));
                }
            }
            MInst::VPsadbwZero { wide256, rd, rn } => {
                let (d, n) = (h(rd), h(rn));
                if self.frame.avx {
                    let z = if let Some(z) = self.pick_zero_xmm() {
                        z
                    } else {
                        let x = self.frame.xscratch;
                        self.xscratch_mask = None;
                        enc::vex_rr(self.code, VexMap::Of, VexPp::None, false, false, 0x57, x, x, x);
                        self.zero_xmms |= 1u16 << x;
                        x
                    };
                    // `vpsadbw(rn, 0) == vpsadbw(0, rn)` (`wave7_spill_zero_and_bits.lean` §3.1):
                    // put the low register (`< 8`) in `rm` for 2-byte `0xC5` VEX encoding.
                    let (mut a, mut b) = (n, z);
                    if a < 8 && b >= 8 {
                        std::mem::swap(&mut a, &mut b);
                    }
                    enc::vex_rr(self.code, VexMap::Of, VexPp::P66, false, wide256, 0xF6, d, a, b);
                } else {
                    debug_assert!(!wide256, "256-bit VPsadbwZero requires AVX");
                    let z = if let Some(z) = self.pick_zero_xmm() {
                        z
                    } else {
                        let x = self.frame.xscratch;
                        self.xscratch_mask = None;
                        enc::rr(self.code, 0, false, 0x0F57, x, x, 0);
                        self.zero_xmms |= 1u16 << x;
                        x
                    };
                    self.two_addr_x(d, n, d == z, |me, dst| me.sse(sse::PSADBW, dst, z));
                }
            }
            MInst::VAluImm { op, rd, rn, rm, imm } => {
                let (d, n, m) = (h(rd), h(rn), h(rm));
                if self.frame.avx && vex128_kind(op) == Some(Vex128Kind::V3) {
                    self.sse3(op, d, n, m);
                    self.b(imm);
                } else {
                    self.two_addr_x(d, n, d == m, |me, d| {
                        me.sse(op, d, m);
                        me.b(imm);
                    });
                }
            }
            MInst::Sha256Rnds2 { rd, rn, rm } => {
                let (d, n, m) = (h(rd), h(rn), h(rm));
                self.two_addr_x(d, n, d == m || d == hw(xmm(0)), |me, dst| {
                    me.sse(sse::SHA256RNDS2, dst, m);
                });
            }
            MInst::EvexUnMem { op, ll, rd, mem } => {
                let m = self.amode(mem);
                self.evex_mem(op, ll, h5(rd), m);
            }
            MInst::EvexBinMem { op, ll, rd, rn, mem } => {
                let m = self.amode(mem);
                self.evex_enc(op, EvexArgs { ll, reg: h5(rd), vvvv: h5(rn), rm: RegMem::Mem(m), mask: Mask::NONE, bcst: false, imm: 0 });
            }
            MInst::EvexTernMem { op, ll, rd, ra, rb, mem, bcst, imm } => {
                let m = self.amode(mem);
                let (d, mut a, mut b) = (h5(rd), h5(ra), h5(rb));
                let (mut out, mut imm) = (d, imm);
                if d != a && d == b {
                    if crate::inst::is_ternlog(op) {
                        std::mem::swap(&mut a, &mut b);
                        imm = crate::inst::tern_permute(imm, [1, 0, 2]);
                    } else {
                        // A dot product cannot overwrite a factor with the
                        // accumulator. Preserve source order and use scratch.
                        self.xscratch_mask = None;
                        out = self.frame.xscratch;
                    }
                }
                if out != a {
                    self.evex_rr(&evex::VMOVDQA64, ll, out, a, a, 0, Mask::NONE);
                }
                self.evex_enc(op, EvexArgs { ll, reg: out, vvvv: b, rm: RegMem::Mem(m), mask: Mask::NONE, bcst, imm });
                if out != d {
                    self.evex_rr(&evex::VMOVDQA64, ll, d, out, out, 0, Mask::NONE);
                }
            }
            MInst::EvexMem { op, ll, rd, rn, mem, bcst, imm } => {
                let m = self.amode(mem);
                let vvvv = if op.form.vvvv.is_some() { h5(rn) } else { 0 };
                self.evex_enc(op, EvexArgs { ll, reg: h5(rd), vvvv, rm: RegMem::Mem(m), mask: Mask::NONE, bcst, imm });
            }
            MInst::EvexPoolBcst { op, ll, rd, rn, bits } => {
                let size = if op.w { 8 } else { 4 };
                let mask_bits = if op.w { u128::from(bits) } else { u128::from(bits as u32) };
                let idx = intern_literal(self.pool, mask_bits, size);
                let vvvv = if op.form.vvvv.is_some() { h5(rn) } else { 0 };
                let at = self.evex_enc(op, EvexArgs { ll, reg: h5(rd), vvvv, rm: RegMem::Mem(Mem::rip()), mask: Mask::NONE, bcst: true, imm: 0 });
                self.push_pool_fix(at, idx, op.form.imm8);
            }
            MInst::EvexTernPoolBcst { op, ll, rd, ra, rb, bits, imm } => {
                debug_assert!(crate::inst::is_ternlog(op));
                let size = if op.w { 8 } else { 4 };
                let mask_bits = if op.w { u128::from(bits) } else { u128::from(bits as u32) };
                let idx = intern_literal(self.pool, mask_bits, size);
                let (d, a, b) = (h5(rd), h5(ra), h5(rb));
                let (a, b, imm) = if d != a && d == b { (b, a, crate::inst::tern_permute(imm, [1, 0, 2])) } else { (a, b, imm) };
                if d != a {
                    self.evex_rr(&evex::VMOVDQA64, ll, d, a, a, 0, Mask::NONE);
                }
                let at = self.evex_enc(op, EvexArgs { ll, reg: d, vvvv: b, rm: RegMem::Mem(Mem::rip()), mask: Mask::NONE, bcst: true, imm });
                self.push_pool_fix(at, idx, true);
            }
            MInst::VAluMem { op, rd, rn, mem } => {
                let m = self.amode(mem);
                if self.frame.avx && vex128_kind(op) == Some(Vex128Kind::V3) {
                    self.sse_m3(op, h(rd), h(rn), m);
                } else {
                    self.two_addr_x(h(rd), h(rn), false, |me, d| { me.sse_m(op, d, m); });
                }
            }
            MInst::VAluPool { op, rd, rn, bits, size } => {
                if self.frame.avx && vex128_kind(op) == Some(Vex128Kind::V3) {
                    self.sse_pool3(op, h(rd), h(rn), u128::from(bits), u32::from(size));
                } else {
                    self.two_addr_x(h(rd), h(rn), false, |me, d| me.sse_pool(op, d, u128::from(bits), u32::from(size)));
                }
            }
            MInst::VAluPoolV { op, rd, rn, bits, wide } => {
                let lo = u128::from(bits[0]) | u128::from(bits[1]) << 64;
                if wide {
                    let (map, pp, w, opc) = op.to_vex().expect("VAluPoolV op has VEX map");
                    let idx = intern_literal256(self.pool, lo, lo, 32);
                    let at = enc::vex_rm(self.code, map, pp, w, true, opc, h(rd), h(rn), Mem::rip());
                    self.push_pool_fix(at, idx, false);
                } else if self.frame.avx && vex128_kind(op) == Some(Vex128Kind::V3) {
                    self.sse_pool3(op, h(rd), h(rn), lo, 16);
                } else {
                    // The legacy encoding faults on an unaligned operand: a
                    // 16-byte literal is 16-byte aligned (`Constant::align`).
                    self.two_addr_x(h(rd), h(rn), false, |me, d| me.sse_pool(op, d, lo, 16));
                }
            }
            MInst::VexAluPool256 { op, rd, rn, idx } => {
                let bits = self.consts256[idx as usize];
                let half = |k: usize| u128::from(bits[2 * k]) | u128::from(bits[2 * k + 1]) << 64;
                let idx = intern_literal256(self.pool, half(0), half(1), 32);
                let at = if up(rd) || up(rn) {
                    let e = crate::upper::alu(op).expect("an upper register only where the op has an `EVEX` twin");
                    let rm = RegMem::Mem(Mem::rip());
                    self.evex_enc(e, EvexArgs { ll: VecLen::L256, reg: h5(rd), vvvv: h5(rn), rm, mask: Mask::NONE, bcst: false, imm: 0 })
                } else {
                    let (map, pp, w, opc) = op.to_vex().expect("VexAluPool256 op has a VEX map");
                    enc::vex_rm(self.code, map, pp, w, true, opc, h(rd), h(rn), Mem::rip())
                };
                self.push_pool_fix(at, idx, false);
            }
            MInst::VUn { op, rd, rn } => {
                if self.frame.avx && vex128_kind(op) == Some(Vex128Kind::V3) {
                    self.sse3(op, h(rd), h(rn), h(rn));
                } else {
                    self.sse(op, h(rd), h(rn));
                }
            }
            MInst::VUnMem { op, rd, mem } => {
                let m = self.amode(mem);
                self.sse_m(op, h(rd), m);
            }
            MInst::VUnImm { op, rd, rn, imm } => {
                if self.frame.avx && vex128_kind(op) == Some(Vex128Kind::V3) {
                    self.sse3(op, h(rd), h(rn), h(rn));
                } else {
                    self.sse(op, h(rd), h(rn));
                }
                self.b(imm);
            }
            MInst::VShiftImm { op, ext, rd, rn, amt } => {
                self.vshift_imm(op, ext, h(rd), h(rn), amt);
            }
            MInst::VInsr { size, rd, rn, rm, lane } => {
                let (d, n, m) = (h(rd), h(rn), h(rm));
                let op = match size {
                    0 => sse::PINSRB,
                    1 => sse::PINSRW,
                    _ => sse::PINSRD,
                };
                if self.frame.avx {
                    let (map, pp, _, opc) = op.to_vex().expect("PINSR op has VEX map");
                    enc::vex_rr(self.code, map, pp, size == 3, false, opc, d, n, m);
                    self.b(lane);
                } else {
                    self.two_addr_x(d, n, false, |me, d| {
                        enc::rr(me.code, op.pfx(), size == 3, op.opc(), d, m, 0);
                        me.b(lane);
                    });
                }
            }
            MInst::VExtr { size, rd, rn, lane } => {
                let (d, n) = (h(rd), h(rn));
                if lane == 0 && size >= 2 {
                    self.movdq_from_xmm(size == 3, n, d);
                } else if self.frame.avx {
                    match size {
                        0 => enc::vex_rr(self.code, VexMap::Of3a, VexPp::P66, false, false, 0x14, n, 0, d),
                        1 => enc::vex_rr(self.code, VexMap::Of, VexPp::P66, false, false, 0xC5, d, 0, n),
                        _ => enc::vex_rr(self.code, VexMap::Of3a, VexPp::P66, size == 3, false, 0x16, n, 0, d),
                    }
                    self.b(lane);
                } else {
                    let op = match size {
                        0 => sse::PEXTRB,
                        1 => sse::PEXTRW,
                        _ => sse::PEXTRD,
                    };
                    enc::rr(self.code, op.pfx(), size == 3, op.opc(), n, d, 0);
                    self.b(lane);
                }
            }
            MInst::VExtrHiF64 { rd, rn } => {
                let (d, n) = (h(rd), h(rn));
                if d == n {
                    self.sse(sse::UNPCKHPD, d, d);
                } else if self.frame.avx {
                    self.sse3(sse::MOVHLPS, d, n, n);
                } else {
                    // `movhlps` keeps the high half of `d`: zero it first, or
                    // the extract waits for whatever last wrote `d` (in a
                    // loop, often the previous iteration's `divsd`).
                    self.sse(sse::XORPS, d, d);
                    self.sse(sse::MOVHLPS, d, n);
                }
            }
            MInst::VMovmsk { op, rd, rn } => self.sse(op, h(rd), h(rn)),
            MInst::FNegAbs { abs, sz, rd, rn } => {
                self.sign_mask(sz, abs);
                let op = if abs { sse::ANDPS } else { sse::XORPS };
                let (d, n) = (h(rd), h(rn));
                if self.frame.avx {
                    // 3-operand VEX (`vxorps/vandps d, xscratch, n`, `wave6_perf_and_logic.lean` §1):
                    // eliminates `vmovaps` and uses 2-byte `0xC5` VEX whenever `n < 8`.
                    self.sse3(op, d, self.frame.xscratch, n);
                } else {
                    self.movaps(d, n);
                    self.sse(op, d, self.frame.xscratch);
                }
            }
            MInst::FCopysign { sz, rd, rn, rm } => {
                let (d, n, m) = (h(rd), h(rn), h(rm));
                self.sign_mask(sz, false);
                self.xscratch_mask = None;
                if self.frame.avx {
                    // 3-operand VEX (`wave6_perf_and_logic.lean` §1): `rd` is `EarlyDef`
                    // (`d != n && d != m`), eliminating `vmovaps` and using 2-byte `0xC5` VEX.
                    self.sse3(sse::ANDPS, d, self.frame.xscratch, m);
                    self.sse3(sse::ANDNPS, self.frame.xscratch, self.frame.xscratch, n);
                    self.sse3(sse::ORPS, d, d, self.frame.xscratch);
                } else {
                    self.movaps(d, self.frame.xscratch);
                    self.sse(sse::ANDPS, d, m);
                    self.sse(sse::ANDNPS, self.frame.xscratch, n);
                    self.sse(sse::ORPS, d, self.frame.xscratch);
                }
            }
            MInst::FMinMax { max, any_zero, sz, rd, rn, rm } => {
                self.xscratch_mask = None;
                let (d, a, b) = (h(rd), h(rn), h(rm));
                let (cmp, sub) = match sz {
                    FSz::H => unreachable!("f16 minmax is promoted to f32"),
                    FSz::S => (sse::UCOMISS, sse::SUBSS),
                    FSz::D => (sse::UCOMISD, sse::SUBSD),
                };
                self.sse(cmp, a, b);
                if !self.cold && self.allow_cold_stubs && !self.in_pre_prologue {
                    let (ord, short) = self.branch_ord(NONE);
                    let jp_fixup = self.fixups.len();
                    if short {
                        self.b(0x70 + Cc::P.enc());
                        self.branch_field(NONE, NONE, ord, FixKind::Rel8);
                    } else {
                        self.b(0x0F);
                        self.b(0x80 + Cc::P.enc());
                        self.branch_field(NONE, NONE, ord, FixKind::Jcc32);
                    }
                    self.fminmax_ordered(max, any_zero, sz, d, a, b);
                    let resume_off = self.pos();
                    self.fminmax_stubs.push(FMinMaxStub { sz, d, a, b, jp_fixup, resume_off, loc: self.cur_row });
                } else {
                    let nan = self.jcc8(Cc::P);
                    self.fminmax_ordered(max, any_zero, sz, d, a, b);
                    let done = self.jmp8();
                    // A NaN operand: the other one; of two NaNs the first,
                    // quieted, as the vector form and the reference do
                    // (`a - 0` is `a`, quieted if it is a NaN).
                    self.bind8(nan);
                    self.sse(cmp, b, b);
                    self.movaps(d, b);
                    let done2 = self.jcc8(Cc::Np);
                    self.sse(sse::XORPS, self.frame.xscratch, self.frame.xscratch);
                    self.movaps(d, a);
                    self.sse(sub, d, self.frame.xscratch);
                    self.bind8(done);
                    self.bind8(done2);
                }
            }
            MInst::FRoundAway { sz, rd, rn } => {
                let (d, n) = (h(rd), h(rn));
                self.sign_mask(sz, false);
                self.xscratch_mask = None;
                self.sse(sse::ANDPS, self.frame.xscratch, n);
                let (c, add, round) = match sz {
                    FSz::H => unreachable!("f16 round is promoted to f32"),
                    FSz::S => (0x3EFF_FFFFu64, sse::ADDSS, sse::ROUNDSS),
                    FSz::D => (0x3FDF_FFFF_FFFF_FFFFu64, sse::ADDSD, sse::ROUNDSD),
                };
                self.fconst(sz, d, c);
                self.sse(sse::ORPS, d, self.frame.xscratch);
                self.sse(add, d, n);
                self.sse(round, d, d);
                self.b(0x0B);
            }
            MInst::FCmp { sz, rn, rm } => {
                let opc = match sz {
                    FSz::S => sse::UCOMISS,
                    FSz::D => sse::UCOMISD,
                    FSz::H => unreachable!("f16 comparisons lower through f32"),
                };
                self.sse(opc, h(rn), h(rm));
            }
            MInst::FCmpMem { sz, rn, mem } => {
                let m = self.amode(mem);
                let opc = match sz {
                    FSz::S => sse::UCOMISS,
                    FSz::D => sse::UCOMISD,
                    FSz::H => unreachable!("f16 comparisons lower through f32"),
                };
                self.sse_m(opc, h(rn), m);
            }
            MInst::IntToF { isz, fsz, rd, rn } => {
                let d = h(rd);
                if self.frame.avx && peepholes() {
                    let clean_mask = if fsz == FSz::D {
                        self.zero_xmms | self.zero_hi64_xmms
                    } else {
                        self.zero_xmms
                    };
                    let other_zero = clean_mask & !(1u16 << d);
                    if other_zero != 0 {
                        self.cvtsi2f_src(isz, fsz, d, other_zero.trailing_zeros() as u8, h(rn));
                    } else if (clean_mask & (1u16 << d)) != 0 {
                        self.cvtsi2f_src(isz, fsz, d, d, h(rn));
                    } else {
                        self.sse(sse::XORPS, d, d);
                        self.cvtsi2f(isz, fsz, d, h(rn));
                    }
                } else {
                    self.sse(sse::XORPS, d, d);
                    self.cvtsi2f(isz, fsz, d, h(rn));
                }
            }
            MInst::U64ToF { fsz, rd, rn } => {
                let (d, n) = (h(rd), h(rn));
                let (src_opt, need_slow_xor) = if self.frame.avx && peepholes() {
                    let clean_mask = if fsz == FSz::D {
                        self.zero_xmms | self.zero_hi64_xmms
                    } else {
                        self.zero_xmms
                    };
                    let other_zero = clean_mask & !(1u16 << d);
                    if other_zero != 0 {
                        (Some(other_zero.trailing_zeros() as u8), true)
                    } else if (clean_mask & (1u16 << d)) != 0 {
                        (Some(d), fsz == FSz::D && (self.zero_xmms & (1u16 << d)) == 0)
                    } else {
                        (None, false)
                    }
                } else {
                    (None, false)
                };
                if src_opt.is_none() {
                    self.sse(sse::XORPS, d, d);
                }
                self.test_rr(Sz::Q, n, n);
                if self.allow_cold_stubs && !self.in_pre_prologue {
                    let (ord, short) = self.branch_ord(NONE);
                    let js_fixup = self.fixups.len();
                    if short {
                        self.b(0x70 + Cc::S.enc());
                        self.branch_field(NONE, NONE, ord, FixKind::Rel8);
                    } else {
                        self.b(0x0F);
                        self.b(0x80 + Cc::S.enc());
                        self.branch_field(NONE, NONE, ord, FixKind::Jcc32);
                    }
                    if let Some(src) = src_opt {
                        self.cvtsi2f_src(Sz::Q, fsz, d, src, n);
                    } else {
                        self.cvtsi2f(Sz::Q, fsz, d, n);
                    }
                    let resume_off = self.pos();
                    self.u64tof_stubs.push(U64ToFStub {
                        fsz,
                        d,
                        n,
                        js_fixup,
                        resume_off,
                        loc: self.cur_row,
                        need_xor: need_slow_xor,
                    });
                } else {
                    let big = self.jcc8(Cc::S);
                    if let Some(src) = src_opt {
                        self.cvtsi2f_src(Sz::Q, fsz, d, src, n);
                    } else {
                        self.cvtsi2f(Sz::Q, fsz, d, n);
                    }
                    let done = self.jmp8();
                    self.bind8(big);
                    self.emit_u64tof_slow_path(fsz, d, n, need_slow_xor);
                    self.bind8(done);
                }
            }
            MInst::FToInt { signed, isz, fsz, rd, rn } => {
                self.xscratch_mask = None;
                self.f_to_int(signed, isz, fsz, h(rd), h(rn));
            }
            MInst::CvtFToSi { truncate, isz, fsz, rd, rn } => self.cvtf2si(truncate, isz, fsz, h(rd), h(rn)),
            MInst::GprToXmm { sz, rd, rn } => {
                if sz == Sz::W {
                    enc::rr(self.code, 0, false, 0x0FB7, R11H, h(rn), 0);
                    self.movdq_to_xmm(false, h(rd), R11H);
                } else {
                    self.movdq_to_xmm(sz == Sz::Q, h(rd), h(rn));
                }
            }
            MInst::XmmToGpr { sz, rd, rn } => {
                if sz == Sz::W {
                    self.movdq_from_xmm(false, h(rn), h(rd));
                    enc::rr(self.code, 0, false, 0x0FB7, h(rd), h(rd), 0);
                } else {
                    self.movdq_from_xmm(sz == Sz::Q, h(rn), h(rd));
                }
            }
            MInst::F16Cvt { kind, rd, rn } => self.f16_cvt(kind, h(rd), h(rn)),

            MInst::LockCmpxchg { sz, mem, rnew } => {
                let m = self.amode(mem);
                self.lock_cmpxchg(sz, m, h(rnew));
            }
            MInst::LockXadd { sz, sub, rd, rs, mem } => {
                let m = self.amode(mem);
                self.mov_rr(Sz::Q, R11H, h(rs));
                if sub {
                    enc::rr(self.code, 0, true, 0xF7, 3, R11H, 0);
                }
                self.b(0xF0);
                let (pfx, opc) = match sz {
                    Sz::B => (0, 0x0FC0),
                    Sz::W => (0x66, 0x0FC1),
                    _ => (0, 0x0FC1),
                };
                enc::rm(self.code, pfx, sz == Sz::Q, opc, R11H, m, sz == Sz::B);
                self.mov_rr(Sz::Q, h(rd), R11H);
            }
            MInst::Xchg { sz, rd, rs, mem } => {
                let m = self.amode(mem);
                self.mov_rr(Sz::Q, R11H, h(rs));
                let (pfx, opc) = match sz {
                    Sz::B => (0, 0x86),
                    Sz::W => (0x66, 0x87),
                    _ => (0, 0x87),
                };
                enc::rm(self.code, pfx, sz == Sz::Q, opc, R11H, m, sz == Sz::B);
                self.mov_rr(Sz::Q, h(rd), R11H);
            }
            MInst::AtomicRmwLoop { op, sz, mem, rs } => {
                let m = self.amode(mem);
                let s = h(rs);
                self.loadz(sz, 0, m);
                let top = self.code.len();
                self.mov_rr(Sz::Q, R11H, 0);
                let osz = if sz == Sz::Q { Sz::Q } else { Sz::L };
                match op {
                    RmwOp::And => self.grp1_rr(4, osz, R11H, s),
                    RmwOp::Or => self.grp1_rr(1, osz, R11H, s),
                    RmwOp::Xor => self.grp1_rr(6, osz, R11H, s),
                    RmwOp::Nand => {
                        self.grp1_rr(4, osz, R11H, s);
                        enc::rr(self.code, 0, osz == Sz::Q, 0xF7, 2, R11H, 0);
                    }
                    RmwOp::Smin | RmwOp::Smax | RmwOp::Umin | RmwOp::Umax => {
                        self.grp1_rr(7, sz, R11H, s);
                        let cc = match op {
                            RmwOp::Smin => Cc::G,
                            RmwOp::Smax => Cc::L,
                            RmwOp::Umin => Cc::A,
                            _ => Cc::B,
                        };
                        self.cmov(osz, cc, R11H, s);
                    }
                }
                self.lock_cmpxchg(sz, m, R11H);
                self.jcc8_back(Cc::Ne, top);
            }
            // lock or qword ptr [rsp], 0 (clobbers EFLAGS; keeps_flags() is false).
            // Uses 8-byte width at [rsp] to match the 8-byte return address (avoiding
            // partial STLF stalls) without relying on a red zone (safe on Linux/macOS/Windows).
            MInst::SeqCstFence => self.code.extend_from_slice(&[0xF0, 0x48, 0x83, 0x0C, 0x24, 0x00]),
            MInst::Mfence => self.code.extend_from_slice(&[0x0F, 0xAE, 0xF0]),
            MInst::Lfence => self.code.extend_from_slice(&[0x0F, 0xAE, 0xE8]),
            MInst::Sfence => self.code.extend_from_slice(&[0x0F, 0xAE, 0xF8]),

            MInst::SymbolAddr { rd, target, offset, got } => {
                let d = h(rd);
                if got {
                    let at = enc::rm(self.code, 0, true, 0x8B, d, Mem::rip(), false);
                    self.reloc(at, RelocKind::X86GotPcRel32, target, 0);
                    if offset != 0 {
                        self.lea(Sz::Q, d, Mem::base(d, offset));
                    }
                } else {
                    let at = enc::rm(self.code, 0, true, 0x8D, d, Mem::rip(), false);
                    self.reloc(at, RelocKind::X86PcRel32, target, offset as i64);
                }
            }
            MInst::TlsAddr { target, .. } => {
                self.xscratch_mask = None;
                if self.frame.needs_vzeroupper && self.dirty_upper && !self.frame.win64 {
                    enc::vzeroupper(self.code);
                }
                self.unwind_barriers.push(self.pos());
                if self.frame.win64 {
                    // eax = module TLS slot, rcx = TEB.ThreadLocalStoragePointer.
                    let at = self.code.len() + 2;
                    self.code.extend_from_slice(&[0x8b, 0x05, 0, 0, 0, 0]);
                    self.reloc(at, RelocKind::X86PcRel32, RelocTarget::LibCall(forge_codegen::LibCall::WinTlsIndex), 0);
                    self.code.extend_from_slice(&[0x65, 0x48, 0x8b, 0x0c, 0x25, 0x58, 0, 0, 0]);
                    self.code.extend_from_slice(&[0x48, 0x8b, 0x04, 0xc1]); // mov rax, [rcx+rax*8]
                    self.code.extend_from_slice(&[0x48, 0x8d, 0x80]); // lea rax, [rax+disp32]
                    let at = self.code.len();
                    enc::imm32(self.code, 0);
                    self.reloc(at, RelocKind::X86SecRel32, target, 0);
                } else if !self.darwin {
                    // ELF general dynamic, in the fixed 16-byte form linkers
                    // relax to initial-exec or local-exec in executables:
                    //   data16 lea rdi, [rip + sym@TLSGD]
                    //   data16 data16 rex.W call __tls_get_addr@PLT
                    self.code.extend_from_slice(&[0x66, 0x48, 0x8D, 0x3D]);
                    let at = self.code.len();
                    enc::imm32(self.code, 0);
                    self.reloc(at, RelocKind::X86TlsGd, target, 0);
                    self.code.extend_from_slice(&[0x66, 0x66, 0x48, 0xE8]);
                    let at = self.code.len();
                    enc::imm32(self.code, 0);
                    self.reloc(at, RelocKind::X86CallPc32, RelocTarget::LibCall(forge_codegen::LibCall::TlsGetAddr), 0);
                } else {
                    // mov rdi, [rip + sym@TLVP]; call [rdi]
                    let at = enc::rm(self.code, 0, true, 0x8B, 7, Mem::rip(), false);
                    self.reloc(at, RelocKind::X86TlvPcRel32, target, 0);
                    enc::rm(self.code, 0, false, 0xFF, 2, Mem::base(7, 0), false);
                }
            }
            MInst::TlsExec { rd, target, initial } => {
                let d = h(rd);
                self.code.extend_from_slice(&[0x64, 0x48 | (d >> 3) << 2, 0x8B, (d & 7) << 3 | 4, 0x25, 0, 0, 0, 0]);
                if initial {
                    let at = enc::rm(self.code, 0, true, 0x03, d, Mem::rip(), false);
                    self.reloc(at, RelocKind::X86GotTpOff32, target, 0);
                } else {
                    // lea rd, [rd + disp32]: always a 32-bit displacement for the relocation.
                    self.code.extend_from_slice(&[0x48 | (d >> 3) << 2 | d >> 3, 0x8D, 0x80 | (d & 7) << 3 | (d & 7)]);
                    if d & 7 == 4 {
                        self.code.push(0x24);
                    }
                    let at = self.code.len();
                    enc::imm32(self.code, 0);
                    self.reloc(at, RelocKind::X86TpOff32, target, 0);
                }
            }
            MInst::StackAddr { rd, slot, off } => {
                let m = self.amode(AMode::Slot { slot, off });
                self.lea(Sz::Q, h(rd), m);
            }

            MInst::Call { target, info } => {
                self.xscratch_mask = None;
                if self.frame.needs_vzeroupper && self.dirty_upper && !self.infos[info as usize].keeps_ymm {
                    enc::vzeroupper(self.code);
                }
                if let Some(n) = self.infos[info as usize].vararg_xmm {
                    self.mov_ri(0, n as u64);
                }
                let start = self.pos();
                self.line_row(info);
                self.direct_call(target, info, 0x15);
                self.finish_call(start, self.infos[info as usize].nounwind);
            }
            // rbx is callee-saved and `cpuid` writes it: r8 keeps it.
            MInst::RawCall { kind: 0, win64_args, .. } => {
                self.unwind_barriers.push(self.pos());
                let (leaf, subleaf) = if win64_args { (RCX, RDX) } else { (RDI, RSI) };
                self.mov_rr(Sz::L, hw(RAX), hw(leaf));
                self.mov_rr(Sz::L, hw(RCX), hw(subleaf));
                self.code.extend_from_slice(&[
                0x49, 0x89, 0xD8, // mov r8, rbx
                0x0F, 0xA2, // cpuid
                0x89, 0xC0, // mov eax, eax
                0x48, 0xC1, 0xE3, 0x20, // shl rbx, 32
                0x48, 0x09, 0xD8, // or rax, rbx
                0x89, 0xC9, // mov ecx, ecx
                0x48, 0xC1, 0xE2, 0x20, // shl rdx, 32
                0x48, 0x09, 0xCA, // or rdx, rcx
                0x4C, 0x89, 0xC3, // mov rbx, r8
                ]);
            }
            MInst::RawCall { win64_args, .. } => {
                self.unwind_barriers.push(self.pos());
                if !win64_args { self.mov_rr(Sz::L, hw(RCX), hw(RDI)); }
                self.code.extend_from_slice(&[
                0x0F, 0x01, 0xD0, // xgetbv
                0x89, 0xC0, // mov eax, eax
                0x48, 0xC1, 0xE2, 0x20, // shl rdx, 32
                0x48, 0x09, 0xD0, // or rax, rdx
                ]);
            }
            MInst::Asm { idx, .. } => {
                self.xscratch_mask = None;
                self.unwind_barriers.push(self.pos());
                let (r11_in, r11_out, xmm15_in, xmm15_out) = {
                    let b = &self.asm[idx as usize];
                    (b.r11_in, b.r11_out, b.xmm15_in, b.xmm15_out)
                };
                if let Some((slot, ty)) = r11_in {
                    let m = self.sp_mem(self.slot_off[slot as usize] as i64);
                    self.loadz(if ty == forge_ir::Type::I32 { Sz::L } else { Sz::Q }, R11H, m);
                }
                if let Some((slot, ty)) = xmm15_in {
                    let m = self.sp_mem(self.slot_off[slot as usize] as i64);
                    let op = match ty {
                        forge_ir::Type::F32 => sse::MOVSS,
                        forge_ir::Type::F64 => sse::MOVSD,
                        _ => sse::MOVUPS,
                    };
                    self.sse_m(op, hw(XMM15), m);
                }
                let blob = &self.asm[idx as usize];
                if blob.align > 1 {
                    // `place_aligned_asm` moves the code to its aligned offset in this room.
                    self.asm_pads.push((self.pos(), blob.align, blob.code.len() as u32));
                    write_nops(self.code, blob.align as usize - 1);
                }
                let start = self.code.len();
                self.code.extend_from_slice(&self.asm[idx as usize].code);
                for i in 0..self.asm[idx as usize].relocs.len() {
                    let r = self.asm[idx as usize].relocs[i];
                    self.reloc(start + r.offset as usize, r.kind, r.target, r.addend);
                }
                if let Some((slot, ty)) = r11_out {
                    let m = self.sp_mem(self.slot_off[slot as usize] as i64);
                    self.store(if ty == forge_ir::Type::I32 { Sz::L } else { Sz::Q }, R11H, m);
                }
                if let Some((slot, ty)) = xmm15_out {
                    let m = self.sp_mem(self.slot_off[slot as usize] as i64);
                    let op = match ty {
                        forge_ir::Type::F32 => sse::MOVSS_ST,
                        forge_ir::Type::F64 => sse::MOVSD_ST,
                        _ => sse::MOVUPS_ST,
                    };
                    self.sse_m(op, hw(XMM15), m);
                }
            }
            MInst::CallInd { rn, info } => {
                self.xscratch_mask = None;
                if self.frame.needs_vzeroupper && self.dirty_upper && !self.infos[info as usize].keeps_ymm {
                    enc::vzeroupper(self.code);
                }
                let mut r = h(rn);
                if let Some(n) = self.infos[info as usize].vararg_xmm {
                    if r == 0 {
                        self.mov_rr(Sz::Q, R11H, 0);
                        r = R11H;
                    }
                    self.mov_ri(0, n as u64);
                }
                let start = self.pos();
                self.line_row(info);
                enc::rr(self.code, 0, false, 0xFF, 2, r, 0);
                self.finish_call(start, false);
            }
            MInst::CallIndMem { mem, info } => {
                self.xscratch_mask = None;
                if self.frame.needs_vzeroupper && self.dirty_upper && !self.infos[info as usize].keeps_ymm {
                    enc::vzeroupper(self.code);
                }
                let m = self.amode(mem);
                // If SysV variadic `mov eax, num_xmm` would clobber `RAX` used in `m`,
                // materialize the target into `R11` first (`wave12_pgo_epilogue_callindmem_storeimm.lean` §2).
                if let Some(n) = self.infos[info as usize].vararg_xmm {
                    if m.base == 0 || m.index == 0 {
                        enc::rm(self.code, 0, true, 0x8B, R11H, m, false);
                        self.mov_ri(0, n as u64);
                        let start = self.pos();
                        self.line_row(info);
                        enc::rr(self.code, 0, false, 0xFF, 2, R11H, 0);
                        self.finish_call(start, false);
                    } else {
                        self.mov_ri(0, n as u64);
                        let start = self.pos();
                        self.line_row(info);
                        enc::rm(self.code, 0, false, 0xFF, 2, m, false);
                        self.finish_call(start, false);
                    }
                } else {
                    let start = self.pos();
                    self.line_row(info);
                    enc::rm(self.code, 0, false, 0xFF, 2, m, false);
                    self.finish_call(start, false);
                }
            }
            MInst::Ret { info } => {
                let emit_vzero = self.frame.needs_vzeroupper && self.dirty_upper && !self.infos[info as usize].keeps_ymm;
                if self.in_pre_prologue {
                    if emit_vzero {
                        enc::vzeroupper(self.code);
                    }
                    self.b(0xC3);
                    self.dead_end = self.pos();
                } else {
                    // Dual-entry shared epilogue (`agent_03_x86_frames.lean` Theorem 3.5):
                    // dirty returns target `epilogue_vzero_at` (`vzeroupper` falling through
                    // into `epilogue_at = start + 3`, or `vzeroupper; jmp epilogue_at`), while
                    // clean returns target `epilogue_at` directly and skip `vzeroupper`.
                    let min = if self.cold { 5 } else { SHARED_EPILOGUE_MIN };
                    if emit_vzero {
                        if self.epilogue_vzero_at != NONE && self.epilogue_vzero_len >= min {
                            self.jmp_to(NONE, self.epilogue_vzero_at, self.epilogue_vzero_at, NONE, false);
                        } else if self.epilogue_at != NONE && self.epilogue_len >= min {
                            let start = self.pos();
                            enc::vzeroupper(self.code);
                            self.jmp_to(NONE, self.epilogue_at, self.epilogue_at, NONE, false);
                            if self.epilogue_vzero_at == NONE {
                                self.epilogue_vzero_at = start;
                                self.epilogue_vzero_len = self.epilogue_len + 3;
                            }
                        } else {
                            let start = self.pos();
                            enc::vzeroupper(self.code);
                            let clean_start = self.pos();
                            self.epilogue(EpilogueKind::Ret);
                            self.b(0xC3);
                            self.end_epilogue();
                            let end = self.pos();
                            if self.epilogue_vzero_at == NONE {
                                self.epilogue_vzero_at = start;
                                self.epilogue_vzero_len = end - start;
                            }
                            if self.epilogue_at == NONE {
                                self.epilogue_at = clean_start;
                                self.epilogue_len = end - clean_start;
                            }
                        }
                    } else if self.epilogue_at != NONE && self.epilogue_len >= min {
                        self.jmp_to(NONE, self.epilogue_at, self.epilogue_at, NONE, false);
                    } else {
                        let start = self.pos();
                        self.epilogue(EpilogueKind::Ret);
                        self.b(0xC3);
                        self.end_epilogue();
                        if self.epilogue_at == NONE {
                            self.epilogue_at = start;
                            self.epilogue_len = self.pos() - start;
                        }
                    }
                    self.dead_end = self.pos();
                }
            }
            MInst::TailCall { target, info } => {
                if self.frame.needs_vzeroupper && self.dirty_upper && !self.infos[info as usize].keeps_ymm {
                    enc::vzeroupper(self.code);
                }
                self.epilogue(EpilogueKind::TailCallFreeR11);
                self.direct_call(target, info, 0x25);
                self.end_epilogue();
                self.dead_end = self.pos();
            }
            MInst::TailCallInd { rn, info } => {
                if self.frame.needs_vzeroupper && self.dirty_upper && !self.infos[info as usize].keeps_ymm {
                    enc::vzeroupper(self.code);
                }
                let mut r = h(rn);
                if self.frame.needs_frame && (r == RBPH || self.frame.saved.iter().any(|&p| hw(p) == r)) {
                    self.mov_rr(Sz::Q, R11H, r);
                    r = R11H;
                }
                let kind = if r == R11H { EpilogueKind::TailCallKeepR11 } else { EpilogueKind::TailCallFreeR11 };
                self.epilogue(kind);
                enc::rr(self.code, 0, self.frame.win64, 0xFF, 4, r, 0);
                self.end_epilogue();
                self.dead_end = self.pos();
            }
            MInst::TailCallIndMem { mem, info } => {
                if self.frame.needs_vzeroupper && self.dirty_upper && !self.infos[info as usize].keeps_ymm {
                    enc::vzeroupper(self.code);
                }
                let m = self.amode(mem);
                // The epilogue moves rsp and restores rbp and the saved
                // registers: an address made of those is read before it.
                let restored = |r: u8| r == RSPH || (self.frame.needs_frame && (r == RBPH || self.frame.saved.iter().any(|&p| hw(p) == r)));
                // The x64 unwinder takes a `jmp [mem]` ending a framed
                // epilogue only with ModRM mod=00: no displacement, and no
                // rbp/r13 base (whose mod=00 encoding means something else).
                let unwindable = !(self.frame.win64 && self.frame.needs_frame) || (m.disp == 0 && m.base & 7 != 5);
                if restored(m.base) || restored(m.index) || !unwindable {
                    enc::rm(self.code, 0, true, 0x8B, R11H, m, false);
                    self.epilogue(EpilogueKind::TailCallKeepR11);
                    enc::rr(self.code, 0, self.frame.win64, 0xFF, 4, R11H, 0);
                } else {
                    let kind = if m.base == R11H || m.index == R11H {
                        EpilogueKind::TailCallKeepR11
                    } else {
                        EpilogueKind::TailCallFreeR11
                    };
                    self.epilogue(kind);
                    enc::rm(self.code, 0, self.frame.win64, 0xFF, 4, m, false);
                }
                self.end_epilogue();
                self.dead_end = self.pos();
            }
            MInst::Jump { target } => {
                if forward[target as usize] == next {
                    self.num_insts -= 1;
                } else if let Some((test, cc, taken, not_taken)) = self.entry_test(forward[target as usize], next, forward) {
                    self.last_flags = None;
                    self.emit_inst(&test, NONE, forward, jt, false)?;
                    self.emit_cond_br(cc, taken, not_taken, next, forward);
                    self.last_flags = None;
                } else {
                    self.jmp_label(target, forward);
                }
            }
            MInst::Invoke { normal, pad, catch, noreturn } => {
                self.call_sites.push((self.last_call.0, self.last_call.1, pad, catch));
                let after_call = self.last_call.0 != NONE && self.last_call.0 + self.last_call.1 == self.pos();
                self.last_call = (NONE, 0);
                if noreturn && after_call {
                    // The normal edge is never taken.
                    self.dead_end = self.pos();
                    self.num_insts -= 1;
                } else if forward[normal as usize] != next {
                    self.jmp_label(normal, forward);
                } else {
                    self.num_insts -= 1;
                }
            }
            MInst::CondBr { cc, taken, not_taken } => {
                self.emit_cond_br(cc, taken, not_taken, next, forward);
            }
            MInst::CmpBr3 { eq, lt, gt } => {
                let (e, l, g) = (forward[eq as usize], forward[lt as usize], forward[gt as usize]);
                if e == l && l == g {
                    if e != next {
                        self.jmp_label(eq, forward);
                    }
                } else if l == g {
                    self.emit_cond_br(Cc::E, eq, lt, next, forward);
                } else if e == l {
                    self.emit_cond_br(Cc::Be, eq, gt, next, forward);
                } else if e == g {
                    self.emit_cond_br(Cc::Ae, eq, lt, next, forward);
                } else if l == next {
                    self.jcc_label(Cc::A, gt, forward);
                    self.jcc_label(Cc::E, eq, forward);
                } else if g == next {
                    self.jcc_label(Cc::B, lt, forward);
                    self.jcc_label(Cc::E, eq, forward);
                } else if e == next {
                    self.jcc_label(Cc::B, lt, forward);
                    self.jcc_label(Cc::A, gt, forward);
                } else {
                    self.jcc_label(Cc::B, lt, forward);
                    self.jcc_label(Cc::E, eq, forward);
                    self.jmp_label(gt, forward);
                }
            }
            MInst::JumpTable { idx, tmp, start, len } => {
                let (i, t) = (h(idx), h(tmp));
                // lea r11, [rip + table] (patched locally or by an ELF relocation)
                let at = enc::rm(self.code, 0, true, 0x8D, R11H, Mem::rip(), false);
                // Sign-extend into tmp, keeping a live index intact.
                let (opcode, shift) = if self.short_tables { (0x0fbf, 1) } else { (0x63, 2) };
                enc::rm(self.code, 0, true, opcode, t, Mem { base: R11H, index: i, shift, disp: 0 }, false);
                self.grp1_rr(0, Sz::Q, t, R11H);
                enc::rr(self.code, 0, false, 0xFF, 4, t, 0);
                self.jt_tables.push((at as u32, start, len));
                self.dead_end = self.pos();
            }
            MInst::LoadTable { op, rd, idx, start, len } => {
                let (d, i) = (h(rd), h(idx));
                let base = if d == i { R11H } else { d };
                let at = enc::rm(self.code, 0, true, 0x8D, base, Mem::rip(), false);
                let values = &self.table_values[start as usize..(start + len) as usize];
                let width = op.bytes();
                push_value_table(self.value_tables, at as u32, values, width);
                self.load_reg(op, d, Mem { base, index: i, shift: width.trailing_zeros() as u8, disp: 0 });
            }
            MInst::Trap { after_noreturn, .. } => {
                // Nothing after a call that does not return (as LLVM does
                // for Rust): one instruction per panic site.
                if !(after_noreturn && self.last_call.0 != NONE && self.last_call.0 + self.last_call.1 == self.pos()) {
                    self.unwind_barriers.push(self.pos());
                    self.b(0x0F);
                    self.b(0x0B);
                } else {
                    self.num_insts -= 1;
                }
                self.dead_end = self.pos();
            }
            MInst::MemInline { kind: MemKind::SetZero, dst, len, .. } => {
                self.mem_inline(MemKind::SetZero, h(dst), 0, len as i32);
            }
            MInst::MemInline { kind, dst, src, len } => self.mem_inline(kind, h(dst), h(src), len as i32),
            MInst::MemCopy256 { dst, src } => {
                assert!(self.frame.avx, "MemCopy256 requires AVX");
                self.xscratch_mask = None;
                let x = self.frame.xscratch;
                let ms = self.amode(src);
                let md = self.amode(dst);
                self.vmovups256_ld(x, ms);
                self.vmovups256_st(x, md);
            }
            MInst::RepMovsb => {
                self.b(0xF3);
                self.b(0xA4);
            }
            MInst::RepStosb => {
                self.b(0xF3);
                self.b(0xAA);
            }
        }
        if matches!(
            *mi,
            MInst::Cmp { .. }
                | MInst::CmpImm { .. }
                | MInst::CmpMem { .. }
                | MInst::CmpMemRev { .. }
                | MInst::CmpMemImm { .. }
                | MInst::Test { .. }
                | MInst::TestImm { .. }
                | MInst::Alu { op: AluOp::Add | AluOp::Sub | AluOp::And, .. }
                | MInst::AluImm { op: AluOp::Add | AluOp::Sub | AluOp::And, .. }
                | MInst::AluMem { op: AluOp::Add | AluOp::Sub | AluOp::And, .. }
        ) && self.pos() > inst_start
        {
            self.last_fuse_start = inst_start;
            self.last_fuse_end = self.pos();
        }
        Ok(())
    }

    fn test_rr(&mut self, sz: Sz, a: u8, b: u8) {
        self.last_flags = None;
        let (pfx, opc, byte) = match sz {
            Sz::B => (0, 0x84, 3),
            Sz::W => (0x66, 0x85, 0),
            _ => (0, 0x85, 0),
        };
        enc::rr(self.code, pfx, sz == Sz::Q, opc, b, a, byte);
    }
    fn shift_cl(&mut self, op: ShOp, sz: Sz, d: u8) {
        match sz {
            Sz::B => enc::rr(self.code, 0, false, 0xD2, op as u8, d, 2),
            Sz::W => enc::rr(self.code, 0x66, false, 0xD3, op as u8, d, 0),
            _ => enc::rr(self.code, 0, sz == Sz::Q, 0xD3, op as u8, d, 0),
        }
    }
    fn shift_imm(&mut self, op: ShOp, sz: Sz, d: u8, amt: u8) {
        self.last_flags = None;
        let opcode = if amt == 1 { 0xd0 } else { 0xc0 } + u32::from(sz != Sz::B);
        enc::rr(self.code, if sz == Sz::W { 0x66 } else { 0 }, sz == Sz::Q, opcode, op as u8, d, if sz == Sz::B { 2 } else { 0 });
        if amt != 1 {
            self.b(amt);
        }
    }
    fn cvtsi2f(&mut self, isz: Sz, fsz: FSz, d: u8, n: u8) {
        if self.frame.avx {
            self.cvtsi2f_src(isz, fsz, d, d, n);
            return;
        }
        let pfx = match fsz {
            FSz::S => 0xF3,
            FSz::D => 0xF2,
            FSz::H => unreachable!("f16 int conversions lower through f32"),
        };
        enc::rr(self.code, pfx, isz == Sz::Q, 0x0F2A, d, n, 0);
    }
    /// AVX 3-operand `vcvtsi2ss`/`vcvtsi2sd d, src, n` copying upper bits from `src`.
    fn cvtsi2f_src(&mut self, isz: Sz, fsz: FSz, d: u8, src: u8, n: u8) {
        debug_assert!(self.frame.avx);
        let pp = match fsz {
            FSz::S => VexPp::PF3,
            FSz::D => VexPp::PF2,
            FSz::H => unreachable!("f16 int conversions lower through f32"),
        };
        enc::vex_rr(self.code, VexMap::Of, pp, isz == Sz::Q, false, 0x2A, d, src, n);
    }
    /// cvt{,t}ss2si / cvt{,t}sd2si
    fn cvtf2si(&mut self, truncate: bool, isz: Sz, fsz: FSz, d: u8, n: u8) {
        if self.frame.avx {
            let opc = if truncate { 0x2C } else { 0x2D };
            let pp = match fsz {
                FSz::S => VexPp::PF3,
                FSz::D => VexPp::PF2,
                FSz::H => unreachable!("f16 int conversions lower through f32"),
            };
            enc::vex_rr(self.code, VexMap::Of, pp, isz == Sz::Q, false, opc, d, 0, n);
            return;
        }
        let opc = if truncate { 0x0F2C } else { 0x0F2D };
        let pfx = match fsz {
            FSz::S => 0xF3,
            FSz::D => 0xF2,
            FSz::H => unreachable!("f16 int conversions lower through f32"),
        };
        enc::rr(self.code, pfx, isz == Sz::Q, opc, d, n, 0);
    }
    /// cvttss2si / cvttsd2si
    fn cvttf2si(&mut self, isz: Sz, fsz: FSz, d: u8, n: u8) {
        self.cvtf2si(true, isz, fsz, d, n);
    }
    fn lock_cmpxchg(&mut self, sz: Sz, m: Mem, r: u8) {
        self.b(0xF0);
        let (pfx, opc) = match sz {
            Sz::B => (0, 0x0FB0),
            Sz::W => (0x66, 0x0FB1),
            _ => (0, 0x0FB1),
        };
        enc::rm(self.code, pfx, sz == Sz::Q, opc, r, m, sz == Sz::B);
    }

    /// Saturating float -> int conversion with NaN -> 0 (Rust `as`).
    fn f_to_int(&mut self, signed: bool, isz: Sz, fsz: FSz, d: u8, n: u8) {
        if !self.cold && self.allow_cold_stubs && !self.in_pre_prologue {
            let cc = if signed {
                self.cvttf2si(isz, fsz, d, n);
                self.grp1_ri(7, isz, d, 1);
                Cc::O
            } else if isz == Sz::L {
                self.cvttf2si(Sz::Q, fsz, d, n);
                self.mov_rr(Sz::L, R11H, d);
                self.grp1_rr(7, Sz::Q, R11H, d);
                Cc::Ne
            } else {
                self.cvttf2si(Sz::Q, fsz, d, n);
                self.test_rr(Sz::Q, d, d);
                Cc::S
            };
            let (ord, short) = self.branch_ord(NONE);
            let br_fixup = self.fixups.len();
            if short {
                self.b(0x70 + cc.enc());
                self.branch_field(NONE, NONE, ord, FixKind::Rel8);
            } else {
                self.b(0x0F);
                self.b(0x80 + cc.enc());
                self.branch_field(NONE, NONE, ord, FixKind::Jcc32);
            }
            let resume_off = self.pos();
            self.ftoint_stubs.push(FToIntStub { signed, isz, fsz, d, n, br_fixup, resume_off, loc: self.cur_row });
            return;
        }
        let ucomis = match fsz {
            FSz::S => sse::UCOMISS,
            FSz::D => sse::UCOMISD,
            FSz::H => unreachable!("f16 int conversions lower through f32"),
        };
        if signed {
            self.cvttf2si(isz, fsz, d, n);
            // The "integer indefinite" result (INT_MIN) marks NaN/overflow.
            self.grp1_ri(7, isz, d, 1);
            let done = self.jcc8(Cc::No);
            self.sse(ucomis, n, n);
            let nan = self.jcc8(Cc::P);
            self.sse(sse::XORPS, self.frame.xscratch, self.frame.xscratch);
            self.sse(ucomis, n, self.frame.xscratch);
            let done2 = self.jcc8(Cc::Be);
            self.mov_ri(d, if isz == Sz::Q { i64::MAX as u64 } else { i32::MAX as u64 });
            let done3 = self.jmp8();
            self.bind8(nan);
            self.mov_ri(d, 0);
            self.bind8(done);
            self.bind8(done2);
            self.bind8(done3);
        } else if isz == Sz::L {
            self.cvttf2si(Sz::Q, fsz, d, n);
            self.mov_rr(Sz::L, R11H, d);
            self.grp1_rr(7, Sz::Q, R11H, d);
            let done = self.jcc8(Cc::E);
            self.sse(sse::XORPS, self.frame.xscratch, self.frame.xscratch);
            self.sse(ucomis, n, self.frame.xscratch);
            self.mov_ri(d, 0);
            let done2 = self.jcc8(Cc::Be);
            self.mov_ri(d, u32::MAX as u64);
            self.bind8(done);
            self.bind8(done2);
        } else {
            self.cvttf2si(Sz::Q, fsz, d, n);
            self.test_rr(Sz::Q, d, d);
            let done = self.jcc8(Cc::Ns);
            self.sse(ucomis, n, n);
            let zero = self.jcc8(Cc::P);
            // xscratch = n - 2^63
            match fsz {
                FSz::S => {
                    self.mov_ri(R11H, 0xDF00_0000);
                    self.movdq_to_xmm(false, self.frame.xscratch, R11H);
                    self.sse(sse::ADDSS, self.frame.xscratch, n);
                    self.movdq_from_xmm(false, self.frame.xscratch, R11H);
                    self.test_rr(Sz::L, R11H, R11H);
                }
                FSz::D => {
                    self.mov_ri(R11H, 0xC3E0_0000_0000_0000);
                    self.movdq_to_xmm(true, self.frame.xscratch, R11H);
                    self.sse(sse::ADDSD, self.frame.xscratch, n);
                    self.movdq_from_xmm(true, self.frame.xscratch, R11H);
                    self.test_rr(Sz::Q, R11H, R11H);
                }
                FSz::H => unreachable!("f16 int conversions lower through f32"),
            }
            let zero2 = self.jcc8(Cc::S);
            self.cvttf2si(Sz::Q, fsz, d, self.frame.xscratch);
            self.test_rr(Sz::Q, d, d);
            let max = self.jcc8(Cc::S);
            // btc d, 63
            enc::rr(self.code, 0, true, 0x0FBA, 7, d, 0);
            self.b(63);
            let done2 = self.jmp8();
            self.bind8(max);
            self.mov_ri(d, u64::MAX);
            let done3 = self.jmp8();
            self.bind8(zero);
            self.bind8(zero2);
            self.mov_ri(d, 0);
            self.bind8(done);
            self.bind8(done2);
            self.bind8(done3);
        }
    }

    /// Software IEEE-754 scalar binary16 conversions (`HToS`, `SToH`, `DToH`).
    /// Uses only baseline x86-64 SSE2 + GPRs (`RAX`, `RCX`, `RDX`, `R11`).
    fn f16_cvt(&mut self, kind: F16CvtKind, d: u8, n: u8) {
        const RAXH: u8 = hw(RAX);
        const RCXH: u8 = hw(RCX);
        const RDXH: u8 = hw(RDX);
        match kind {
            F16CvtKind::HToS => {
                // eax = low 32 bits of rn
                self.movdq_from_xmm(false, n, RAXH);
                // edx = (eax & 0x8000) << 16  (f32 sign bit)
                self.mov_rr(Sz::L, RDXH, RAXH);
                self.grp1_ri(4, Sz::L, RDXH, 0x8000);
                self.shift_imm(ShOp::Shl, Sz::L, RDXH, 16);
                // eax = eax & 0x7fff  (exp + mant)
                self.grp1_ri(4, Sz::L, RAXH, 0x7fff);
                // cmp eax, 0x7c00; jae inf_or_nan
                self.grp1_ri(7, Sz::L, RAXH, 0x7c00);
                let inf_or_nan = self.jcc32(Cc::Ae);
                // cmp eax, 0x0400; jb sub_or_zero
                self.grp1_ri(7, Sz::L, RAXH, 0x0400);
                let sub_or_zero = self.jcc32(Cc::B);
                // Normal: (eax << 13) + 0x3800_0000
                self.shift_imm(ShOp::Shl, Sz::L, RAXH, 13);
                self.grp1_ri(0, Sz::L, RAXH, 0x3800_0000u32 as i32);
                let done1 = self.jmp32();
                // Subnormal or zero
                self.bind32(sub_or_zero);
                self.test_rr(Sz::L, RAXH, RAXH);
                let done2 = self.jcc32(Cc::E);
                // bsr ecx, eax (0..=9)
                enc::rr(self.code, 0, false, 0x0FBD, RCXH, RAXH, 0);
                // r11d = (ecx + 103) << 23
                self.mov_rr(Sz::L, R11H, RCXH);
                self.grp1_ri(0, Sz::L, R11H, 103);
                self.shift_imm(ShOp::Shl, Sz::L, R11H, 23);
                // ecx = 23 - ecx (14..=23)
                enc::rr(self.code, 0, false, 0xF7, 3, RCXH, 0);
                self.grp1_ri(0, Sz::L, RCXH, 23);
                // eax = ((eax << cl) & 0x007f_ffff) | r11d
                self.shift_cl(ShOp::Shl, Sz::L, RAXH);
                self.grp1_ri(4, Sz::L, RAXH, 0x007f_ffff);
                self.grp1_rr(1, Sz::L, RAXH, R11H);
                let done3 = self.jmp32();
                // Inf or NaN: ((eax & 0x03ff) << 13) | 0x7f80_0000
                self.bind32(inf_or_nan);
                self.grp1_ri(4, Sz::L, RAXH, 0x03ff);
                self.shift_imm(ShOp::Shl, Sz::L, RAXH, 13);
                self.grp1_ri(1, Sz::L, RAXH, 0x7f80_0000u32 as i32);
                // Done: eax |= edx; movd d, eax
                self.bind32(done1);
                self.bind32(done2);
                self.bind32(done3);
                self.grp1_rr(1, Sz::L, RAXH, RDXH);
                self.movdq_to_xmm(false, d, RAXH);
            }
            F16CvtKind::SToH => {
                // eax = f32 bits
                self.movdq_from_xmm(false, n, RAXH);
                // edx = (eax >> 16) & 0x8000  (f16 sign bit)
                self.mov_rr(Sz::L, RDXH, RAXH);
                self.shift_imm(ShOp::Shr, Sz::L, RDXH, 16);
                self.grp1_ri(4, Sz::L, RDXH, 0x8000);
                // eax = abs = eax & 0x7fff_ffff
                self.grp1_ri(4, Sz::L, RAXH, 0x7fff_ffff);
                // ecx = exp = eax >> 23
                self.mov_rr(Sz::L, RCXH, RAXH);
                self.shift_imm(ShOp::Shr, Sz::L, RCXH, 23);
                // cmp ecx, 0xff; je inf_or_nan
                self.grp1_ri(7, Sz::L, RCXH, 0xff);
                let inf_or_nan = self.jcc32(Cc::E);
                // cmp ecx, 0x8f; jae overflow  (|x| >= 65536.0)
                self.grp1_ri(7, Sz::L, RCXH, 0x8f);
                let overflow = self.jcc32(Cc::Ae);
                // cmp ecx, 0x71; jb sub_or_zero  (|x| < 2^-14)
                self.grp1_ri(7, Sz::L, RCXH, 0x71);
                let sub_or_zero = self.jcc32(Cc::B);
                // Normal: ((eax - 0x3800_0000) + ((eax >> 13) & 1) + 0x0fff) >> 13
                self.grp1_ri(5, Sz::L, RAXH, 0x3800_0000u32 as i32);
                self.mov_rr(Sz::L, R11H, RAXH);
                self.shift_imm(ShOp::Shr, Sz::L, R11H, 13);
                self.grp1_ri(4, Sz::L, R11H, 1);
                self.grp1_rr(0, Sz::L, RAXH, R11H);
                self.grp1_ri(0, Sz::L, RAXH, 0x0fff);
                self.shift_imm(ShOp::Shr, Sz::L, RAXH, 13);
                let done1 = self.jmp32();
                // Subnormal or underflow
                self.bind32(sub_or_zero);
                // cmp ecx, 0x66; jb underflow  (|x| < 2^-25)
                self.grp1_ri(7, Sz::L, RCXH, 0x66);
                let underflow = self.jcc32(Cc::B);
                // shift = 126 - exp (14..=24) in ecx
                enc::rr(self.code, 0, false, 0xF7, 3, RCXH, 0);
                self.grp1_ri(0, Sz::L, RCXH, 126);
                // mant = (eax & 0x007f_ffff) | 0x0080_0000
                self.grp1_ri(4, Sz::L, RAXH, 0x007f_ffff);
                self.grp1_ri(1, Sz::L, RAXH, 0x0080_0000);
                // q_lsb = (mant >> cl) & 1
                self.mov_rr(Sz::L, R11H, RAXH);
                self.shift_cl(ShOp::Shr, Sz::L, R11H);
                self.grp1_ri(4, Sz::L, R11H, 1);
                self.grp1_rr(0, Sz::L, RAXH, R11H);
                // half_minus_1 = ((1u32 << cl) >> 1) - 1
                self.mov_ri(R11H, 1);
                self.shift_cl(ShOp::Shl, Sz::L, R11H);
                self.shift_imm(ShOp::Shr, Sz::L, R11H, 1);
                self.grp1_ri(5, Sz::L, R11H, 1);
                self.grp1_rr(0, Sz::L, RAXH, R11H);
                self.shift_cl(ShOp::Shr, Sz::L, RAXH);
                let done2 = self.jmp32();
                // Underflow -> 0
                self.bind32(underflow);
                self.grp1_rr(6, Sz::L, RAXH, RAXH);
                let done3 = self.jmp32();
                // Inf or NaN
                self.bind32(inf_or_nan);
                self.shift_imm(ShOp::Shl, Sz::L, RAXH, 9);
                let is_inf = self.jcc32(Cc::E);
                // NaN: quiet + top 9 payload bits
                self.shift_imm(ShOp::Shr, Sz::L, RAXH, 22);
                self.grp1_ri(1, Sz::L, RAXH, 0x7e00);
                let done4 = self.jmp32();
                // Overflow / Inf -> 0x7c00
                self.bind32(overflow);
                self.bind32(is_inf);
                self.mov_ri(RAXH, 0x7c00);
                // Done
                self.bind32(done1);
                self.bind32(done2);
                self.bind32(done3);
                self.bind32(done4);
                self.grp1_rr(1, Sz::L, RAXH, RDXH);
                self.movdq_to_xmm(false, d, RAXH);
            }
            F16CvtKind::DToH => {
                // rax = f64 bits
                self.movdq_from_xmm(true, n, RAXH);
                // edx = ((rax >> 48) & 0x8000)  (f16 sign bit)
                self.mov_rr(Sz::Q, RDXH, RAXH);
                self.shift_imm(ShOp::Shr, Sz::Q, RDXH, 48);
                self.grp1_ri(4, Sz::L, RDXH, 0x8000);
                // rax = abs = rax & 0x7fff_ffff_ffff_ffff
                self.mov_ri(R11H, 0x7fff_ffff_ffff_ffff);
                self.grp1_rr(4, Sz::Q, RAXH, R11H);
                // rcx = exp = rax >> 52 (0..=2047)
                self.mov_rr(Sz::Q, RCXH, RAXH);
                self.shift_imm(ShOp::Shr, Sz::Q, RCXH, 52);
                // cmp ecx, 0x7ff; je inf_or_nan
                self.grp1_ri(7, Sz::L, RCXH, 0x7ff);
                let inf_or_nan = self.jcc32(Cc::E);
                // cmp ecx, 0x40f; jae overflow  (|x| >= 65536.0)
                self.grp1_ri(7, Sz::L, RCXH, 0x40f);
                let overflow = self.jcc32(Cc::Ae);
                // cmp ecx, 0x3f1; jb sub_or_zero  (|x| < 2^-14)
                self.grp1_ri(7, Sz::L, RCXH, 0x3f1);
                let sub_or_zero = self.jcc32(Cc::B);
                // Normal: ((rax - 0x3f00_0000_0000_0000) + ((rax >> 42) & 1) + 0x0000_01ff_ffff_ffff) >> 42
                self.mov_ri(R11H, 0x3f00_0000_0000_0000);
                self.grp1_rr(5, Sz::Q, RAXH, R11H);
                self.mov_rr(Sz::Q, R11H, RAXH);
                self.shift_imm(ShOp::Shr, Sz::Q, R11H, 42);
                self.grp1_ri(4, Sz::L, R11H, 1);
                self.grp1_rr(0, Sz::Q, RAXH, R11H);
                self.mov_ri(R11H, 0x0000_01ff_ffff_ffff);
                self.grp1_rr(0, Sz::Q, RAXH, R11H);
                self.shift_imm(ShOp::Shr, Sz::Q, RAXH, 42);
                let done1 = self.jmp32();
                // Subnormal or underflow
                self.bind32(sub_or_zero);
                // cmp ecx, 0x3e6; jb underflow  (|x| < 2^-25)
                self.grp1_ri(7, Sz::L, RCXH, 0x3e6);
                let underflow = self.jcc32(Cc::B);
                // shift = 1051 - exp (43..=53) in ecx
                enc::rr(self.code, 0, false, 0xF7, 3, RCXH, 0);
                self.grp1_ri(0, Sz::L, RCXH, 1051);
                // mant = (rax & 0x000f_ffff_ffff_ffff) | 0x0010_0000_0000_0000
                self.mov_ri(R11H, 0x000f_ffff_ffff_ffff);
                self.grp1_rr(4, Sz::Q, RAXH, R11H);
                self.mov_ri(R11H, 0x0010_0000_0000_0000);
                self.grp1_rr(1, Sz::Q, RAXH, R11H);
                // q_lsb = (mant >> cl) & 1
                self.mov_rr(Sz::Q, R11H, RAXH);
                self.shift_cl(ShOp::Shr, Sz::Q, R11H);
                self.grp1_ri(4, Sz::L, R11H, 1);
                self.grp1_rr(0, Sz::Q, RAXH, R11H);
                // half_minus_1 = ((1u64 << cl) >> 1) - 1
                self.mov_ri(R11H, 1);
                self.shift_cl(ShOp::Shl, Sz::Q, R11H);
                self.shift_imm(ShOp::Shr, Sz::Q, R11H, 1);
                self.grp1_ri(5, Sz::Q, R11H, 1);
                self.grp1_rr(0, Sz::Q, RAXH, R11H);
                self.shift_cl(ShOp::Shr, Sz::Q, RAXH);
                let done2 = self.jmp32();
                // Underflow -> 0
                self.bind32(underflow);
                self.grp1_rr(6, Sz::L, RAXH, RAXH);
                let done3 = self.jmp32();
                // Inf or NaN
                self.bind32(inf_or_nan);
                self.shift_imm(ShOp::Shl, Sz::Q, RAXH, 12);
                let is_inf = self.jcc32(Cc::E);
                // NaN: quiet + top 9 payload bits
                self.shift_imm(ShOp::Shr, Sz::Q, RAXH, 54);
                self.grp1_ri(1, Sz::L, RAXH, 0x7e00);
                let done4 = self.jmp32();
                // Overflow / Inf -> 0x7c00
                self.bind32(overflow);
                self.bind32(is_inf);
                self.mov_ri(RAXH, 0x7c00);
                // Done
                self.bind32(done1);
                self.bind32(done2);
                self.bind32(done3);
                self.bind32(done4);
                self.grp1_rr(1, Sz::L, RAXH, RDXH);
                self.movdq_to_xmm(false, d, RAXH);
            }
        }
    }

    fn mem_inline(&mut self, kind: MemKind, dst: u8, src: u8, len: i32) {
        self.xscratch_mask = None;
        let d = |off: i32| Mem::base(dst, off);
        let s = |off: i32| Mem::base(src, off);
        match kind {
            MemKind::Copy => {
                // Chunks of the widest vector the function already holds
                // (`copy_chunk`) and narrower ones down to 16 bytes, then
                // one 16-byte chunk overlapping the one before.
                let x = self.frame.xscratch;
                let chunk = |me: &mut Self, w: i32, off: i32| match w {
                    64 => {
                        me.vmovdqu512_ld(x, s(off));
                        me.vmovdqu512_st(x, d(off));
                    }
                    32 => {
                        me.vmovups256_ld(x, s(off));
                        me.vmovups256_st(x, d(off));
                    }
                    _ => {
                        me.sse_m(sse::MOVUPS, x, s(off));
                        me.sse_m(sse::MOVUPS_ST, x, d(off));
                    }
                };
                let widest = mem_copy_chunk(self.frame.avx, self.frame.ymm, self.frame.zmm, self.min_size) as i32;
                let mut off = 0;
                for w in [64, 32, 16] {
                    while w <= widest && len - off >= w {
                        chunk(self, w, off);
                        off += w;
                    }
                }
                let rem = len - off;
                if rem == 0 {
                    return;
                }
                if len >= 16 {
                    chunk(self, 16, len - 16);
                    return;
                }
                let sz = if rem >= 8 {
                    Sz::Q
                } else if rem >= 4 {
                    Sz::L
                } else if rem >= 2 {
                    Sz::W
                } else {
                    Sz::B
                };
                let n = sz.bytes() as i32;
                self.loadz(sz, R11H, s(off));
                self.store(sz, R11H, d(off));
                if rem > n {
                    self.loadz(sz, R11H, s(len - n));
                    self.store(sz, R11H, d(len - n));
                }
            }
            MemKind::Move => {
                // Everything is read before anything is written.
                if len == 16 {
                    self.sse_m(sse::MOVUPS, self.frame.xscratch, s(0));
                    self.sse_m(sse::MOVUPS_ST, self.frame.xscratch, d(0));
                } else if len >= 8 {
                    self.loadz(Sz::Q, R11H, s(0));
                    self.movq_load(self.frame.xscratch, s(len - 8));
                    self.store(Sz::Q, R11H, d(0));
                    self.movq_store(self.frame.xscratch, d(len - 8));
                } else if len >= 4 {
                    self.loadz(Sz::L, R11H, s(0));
                    self.movd_load(self.frame.xscratch, s(len - 4));
                    self.store(Sz::L, R11H, d(0));
                    self.movd_store(self.frame.xscratch, d(len - 4));
                } else {
                    let sz = if len == 2 { Sz::W } else { Sz::B };
                    self.loadz(sz, R11H, s(0));
                    self.store(sz, R11H, d(0));
                }
            }
            MemKind::Set => {
                // AVX2 32-byte non-zero memset (`wave27_memory_avx_memops_and_copies.lean` §1 `T1_2b`, `T1_3`):
                // `src` holds `byte * 0x0101_0101_0101_0101`; broadcast to all 4 qwords of `ymm(xscratch)`.
                // Skipped under `-Oz` (`min_size`) to avoid introducing `vzeroupper`.
                if self.frame.avx2 && !self.min_size && len >= 32 {
                    let x = self.frame.xscratch;
                    self.movdq_to_xmm(true, x, src);
                    enc::vex_rr(self.code, VexMap::Of38, VexPp::P66, false, true, 0x59, x, 0, x);
                    let mut off = 0;
                    while len - off >= 32 {
                        self.vmovups256_st(x, d(off));
                        off += 32;
                    }
                    if off < len {
                        self.vmovups256_st(x, d(len - 32));
                    }
                    return;
                }
                if len >= 16 {
                    self.movdq_to_xmm(true, self.frame.xscratch, src);
                    self.sse(sse::PUNPCKLQDQ, self.frame.xscratch, self.frame.xscratch);
                    let mut off = 0;
                    while len - off >= 16 {
                        self.sse_m(sse::MOVUPS_ST, self.frame.xscratch, d(off));
                        off += 16;
                    }
                    if off < len {
                        self.sse_m(sse::MOVUPS_ST, self.frame.xscratch, d(len - 16));
                    }
                    return;
                }
                let sz = if len >= 8 {
                    Sz::Q
                } else if len >= 4 {
                    Sz::L
                } else if len >= 2 {
                    Sz::W
                } else {
                    Sz::B
                };
                let n = sz.bytes() as i32;
                self.store(sz, src, d(0));
                if len > n {
                    self.store(sz, src, d(len - n));
                }
            }
            MemKind::SetZero => {
                // Zero `xscratch` directly (zeroes full XMM/YMM/ZMM width under AVX/AVX-512)
                // and emit widest vector stores + overlapping tail (`wave4_memops_and_opts.lean` §2).
                let x = self.frame.xscratch;
                let widest = mem_copy_chunk(self.frame.avx, self.frame.ymm, self.frame.zmm, self.min_size) as i32;
                if widest == 64 && len >= 64 {
                    self.vconst512(x, [0; 8]);
                } else {
                    self.vconst(x, [0, 0]);
                }
                let store_w = |me: &mut Self, w: i32, off: i32| match w {
                    64 => me.vmovdqu512_st(x, d(off)),
                    32 => me.vmovups256_st(x, d(off)),
                    _ => { me.sse_m(sse::MOVUPS_ST, x, d(off)); }
                };
                let mut off = 0;
                for w in [64, 32, 16] {
                    while w <= widest && len - off >= w {
                        store_w(self, w, off);
                        off += w;
                    }
                }
                if off < len {
                    store_w(self, 16, len - 16);
                }
            }
        }
    }
}

/// Encodes one instruction whose operands are all physical registers, as it
/// would be emitted in a frameless function (no stack slots; calls and
/// literal-pool constants get zero displacements). For encoding tests.
/// `flags_live`: the condition flags are read after the instruction.
pub fn encode_inst(mi: &MInst, flags_live: bool) -> Result<Vec<u8>, CodegenError> {
    encode_inst_with(mi, flags_live, crate::X86Features::default(), false)
}

/// Like [`encode_inst`], with AVX / AVX2 / YMM feature flags enabled.
pub fn encode_inst_avx(mi: &MInst, flags_live: bool, avx2: bool, ymm: bool) -> Result<Vec<u8>, CodegenError> {
    encode_inst_with(mi, flags_live, crate::X86Features { avx: true, avx2, ..Default::default() }, ymm)
}

fn encode_inst_with(mi: &MInst, flags_live: bool, features: crate::X86Features, ymm: bool) -> Result<Vec<u8>, CodegenError> {
    let frame = Frame {
        win64: false,
        win64_abi: false,
        msvc: false,
        avx: features.avx,
        avx2: features.avx2,
        ymm,
        zmm: features.avx512f,
        features,
        needs_vzeroupper: false,
        sysv_wide_param: false,
        xscratch: 15,
        needs_frame: false,
        red_zone: false,
        fp: false,
        fp_bias: 0,
        saved: Vec::new(),
        saved_xmm: Vec::new(),
        locals: 0,
        realign: 0,
        spill_off: Vec::new(),
        funclet: false,
        parent_slots: Vec::new(),
        unwind_help: None,
    };
    let infos = [CallInfo::default()];
    let (mut code, mut fixups, mut relocs, mut pool, mut pool_fix) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut lines = Vec::new();
    let mut prologue_end = 0;
    let mut em = Emitter {
        seh_record: &mut Vec::new(),
        prologue_end: &mut prologue_end,
        cfi_rows: &mut Vec::new(),
        insts: std::slice::from_ref(mi),
        infos: &infos,
        asm: &[],
        call_locs: &[],
        inst_locs: &[],
        cur_row: 0,
        lines: &mut lines,
        remat_def: &[],
        table_values: &[],
        short_tables: false,
        consts512: &[],
        consts256: &[],
        value_tables: &mut Vec::new(),
        jt_tables: &mut Vec::new(),
        code: &mut code,
        fixups: &mut fixups,
        relocs: &mut relocs,
        pool: &mut pool,
        pool_fix: &mut pool_fix,
        unwind_barriers: &mut Vec::new(),
        call_offs: &mut Vec::new(),
        asm_pads: &mut Vec::new(),
        frame: &frame,
        slot_off: &[],
        bound: vec![NONE; 4],
        scratch_busy: false,
        gap_flags_live: true,
        xscratch_busy: false,
        xscratch_mask: None,
        r11_const: None,
        zero_regs: 0,
        u8_regs: 0,
        u32_regs: 0,
        reg_const: [None; 16],
        reg_eq: [0; 16],
        last_flags: None,
        zero_hi64_xmms: 0,
        zero_hi128_xmms: 0,
        vec_eq: [0; 16],
        zero_xmms: 0,
        vpermb_mask: None,
        compress_mask: None,
        rsp_bias: 0,
        num_insts: 0,
        darwin: true,
        last_call: (NONE, 0),
        call_sites: Vec::new(),
        short_br: &[],
        br_ord: 0,
        trap_at: NONE,
        epilogue_at: NONE,
        epilogue_len: 0,
        epilogue_vzero_at: NONE,
        epilogue_vzero_len: 0,
        dirty_upper: false,
        cold: false,
        cur_src_block: NONE,
        dead_end: NONE,
        setcc_zeroed: false,
        last_spill: None,
        in_pre_prologue: false,
        min_size: false,
        loop_header_of: &mut [],
        label_falls_in: &mut [],
        loop_of: &[],
        loop_parent: &[],
        u64tof_stubs: Vec::new(),
        fminmax_stubs: Vec::new(),
        ftoint_stubs: Vec::new(),
        allow_cold_stubs: false,
        entry_tests: &[],
        last_fuse_start: NONE,
        last_fuse_end: NONE,
        carry_live: true,
    };
    em.emit_inst(mi, 0, &[0, 1, 2, 3], &[], flags_live)?;
    Ok(code)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lower::MBlock;
    use forge_codegen::VReg;

    /// AVX-512 with IFMA, VL, BW and VBMI, as dalek's IFMA and byte-permute
    /// backends compile.
    fn encode_evex(mi: &MInst) -> Vec<u8> {
        let features = crate::X86Features {
            avx: true,
            avx2: true,
            fma: true,
            avx512f: true,
            avx512vl: true,
            avx512bw: true,
            avx512ifma: true,
            avx512vbmi: true,
            ..Default::default()
        };
        encode_inst_with(mi, false, features, true).unwrap()
    }

    /// `op rd, rn, rm` (`op rd, rm` without a `vvvv` operand).
    fn evex_bytes(op: &EvexOp, ll: VecLen, rd: u8, rn: u8, rm: u8, imm: u8) -> Vec<u8> {
        assert!(matches!(op.form.dst, evex::Dst::Reg));
        let vvvv = if op.form.vvvv.is_some() { rn } else { 0 };
        let mut code = Vec::new();
        op.encode(&mut code, evex::EvexArgs { ll, reg: rd, vvvv, rm: RegMem::Reg(rm), mask: Mask::NONE, bcst: false, imm });
        code
    }

    /// `vpternlog` whose destination holds its second or third input reads
    /// that input from the destination, its truth table permuted: one
    /// instruction. `vpmadd52luq` there (its accumulator elsewhere) goes
    /// through the scratch register: its inputs do not commute with it.
    #[test]
    fn evex_ternary_reads_the_input_its_destination_holds() {
        use crate::inst::tern_permute;
        let x = |n: u8| Reg::preg(crate::regs::xmm(n));
        let ll = VecLen::L256;
        for imm in [0x96, 0xe8, 0xca, 0x1b] {
            let tern = |rd, ra, rb, rc| encode_evex(&MInst::EvexTern { op: &evex::VPTERNLOGQ, ll, rd: x(rd), ra: x(ra), rb: x(rb), rc: x(rc), imm });
            assert_eq!(tern(1, 1, 2, 3), evex_bytes(&evex::VPTERNLOGQ, ll, 1, 2, 3, imm));
            assert_eq!(tern(2, 1, 2, 3), evex_bytes(&evex::VPTERNLOGQ, ll, 2, 1, 3, tern_permute(imm, [1, 0, 2])));
            assert_eq!(tern(3, 1, 2, 3), evex_bytes(&evex::VPTERNLOGQ, ll, 3, 2, 1, tern_permute(imm, [2, 1, 0])));
            let mut copied = evex_bytes(&evex::VMOVDQA64, ll, 4, 1, 1, 0);
            copied.extend(evex_bytes(&evex::VPTERNLOGQ, ll, 4, 2, 3, imm));
            assert_eq!(tern(4, 1, 2, 3), copied);
        }
        let madd = encode_evex(&MInst::EvexTern { op: &evex::VPMADD52LUQ, ll, rd: x(2), ra: x(1), rb: x(2), rc: x(3), imm: 0 });
        let mut want = evex_bytes(&evex::VMOVDQA64, ll, 15, 1, 1, 0);
        want.extend(evex_bytes(&evex::VPMADD52LUQ, ll, 15, 2, 3, 0));
        want.extend(evex_bytes(&evex::VMOVDQA64, ll, 2, 15, 15, 0));
        assert_eq!(madd, want);
        assert!(!MInst::EvexTern { op: &evex::VPMADD52LUQ, ll, rd: x(2), ra: x(1), rb: x(2), rc: x(3), imm: 0 }.reuse_commutes());
        assert!(MInst::EvexTern { op: &evex::VPTERNLOGD, ll, rd: x(2), ra: x(1), rb: x(2), rc: x(3), imm: 0 }.reuse_commutes());
    }

    /// `vpermi2* rd, a, b` reads its index from `rd`, while `vpermt2* rd,
    /// idx, b` reads the first table from `rd`. When the result takes the
    /// first table's register it uses the `vpermt2*` form; elsewhere it
    /// copies the index into the destination first.
    #[test]
    fn evex_permute2_reads_either_tied_input_from_its_destination() {
        let x = |n: u8| Reg::preg(crate::regs::xmm(n));
        let ll = VecLen::L512;
        for (i2, t2) in [
            (&evex::VPERMI2B, &evex::VPERMT2B),
            (&evex::VPERMI2W, &evex::VPERMT2W),
            (&evex::VPERMI2D, &evex::VPERMT2D),
            (&evex::VPERMI2Q, &evex::VPERMT2Q),
            (&evex::VPERMI2PS, &evex::VPERMT2PS),
            (&evex::VPERMI2PD, &evex::VPERMT2PD),
        ] {
            assert_eq!(crate::inst::permt2(i2).map(|o| o.name), Some(t2.name));
            assert!(crate::inst::permt2(t2).is_none());
            assert!(MInst::EvexTern { op: i2, ll, rd: x(2), ra: x(1), rb: x(2), rc: x(3), imm: 0 }.reuse_commutes());
            assert!(!MInst::EvexTern { op: t2, ll, rd: x(2), ra: x(1), rb: x(2), rc: x(3), imm: 0 }.reuse_commutes());
            // `rd`, index, first table, second table.
            let perm = |rd, ra, rb, rc| encode_evex(&MInst::EvexTern { op: i2, ll, rd: x(rd), ra: x(ra), rb: x(rb), rc: x(rc), imm: 0 });
            // `rd` is the index: `vpermi2*` in place.
            assert_eq!(perm(1, 1, 2, 3), evex_bytes(i2, ll, 1, 2, 3, 0));
            // `rd` is the first table: `vpermt2*` in place.
            assert_eq!(perm(2, 1, 2, 3), evex_bytes(t2, ll, 2, 1, 3, 0));
            // `rd` is elsewhere: copy the index into `rd`, then `vpermi2*`.
            let mut copied = evex_bytes(&evex::VMOVDQA64, ll, 4, 1, 1, 0);
            copied.extend(evex_bytes(i2, ll, 4, 2, 3, 0));
            assert_eq!(perm(4, 1, 2, 3), copied);
            // `rd` is the second table: work in the scratch register.
            let mut copied = evex_bytes(&evex::VMOVDQA64, ll, 15, 1, 1, 0);
            copied.extend(evex_bytes(i2, ll, 15, 2, 3, 0));
            copied.extend(evex_bytes(&evex::VMOVDQA64, ll, 3, 15, 15, 0));
            assert_eq!(perm(3, 1, 2, 3), copied);
        }
    }

    /// `vfmadd231 rd, b, c` with the addend in `rd`; `rd` holding a factor
    /// takes `vfmadd213 rd, other factor, addend` instead: one instruction
    /// either way, `rd` elsewhere a copy of the addend first.
    #[test]
    fn evex_fma_reads_the_input_its_destination_holds() {
        let x = |n: u8| Reg::preg(crate::regs::xmm(n));
        let ll = VecLen::L512;
        for (op231, op213) in [
            (&evex::VFMADD231PS, &evex::VFMADD213PS),
            (&evex::VFMADD231PD, &evex::VFMADD213PD),
            (&evex::VFMSUB231PS, &evex::VFMSUB213PS),
            (&evex::VFMSUB231PD, &evex::VFMSUB213PD),
            (&evex::VFNMADD231PS, &evex::VFNMADD213PS),
            (&evex::VFNMADD231PD, &evex::VFNMADD213PD),
            (&evex::VFNMSUB231PS, &evex::VFNMSUB213PS),
            (&evex::VFNMSUB231PD, &evex::VFNMSUB213PD),
        ] {
            assert_eq!(crate::inst::fma213(op231).map(|o| o.name), Some(op213.name));
            let fma = |rd, ra, rb, rc| encode_evex(&MInst::EvexTern { op: op231, ll, rd: x(rd), ra: x(ra), rb: x(rb), rc: x(rc), imm: 0 });
            // rd = a + b * c
            assert_eq!(fma(1, 1, 2, 3), evex_bytes(op231, ll, 1, 2, 3, 0));
            assert_eq!(fma(2, 1, 2, 3), evex_bytes(op213, ll, 2, 3, 1, 0));
            assert_eq!(fma(3, 1, 2, 3), evex_bytes(op213, ll, 3, 2, 1, 0));
            assert_eq!(fma(2, 1, 2, 2), evex_bytes(op213, ll, 2, 2, 1, 0));
            let mut copied = evex_bytes(&evex::VMOVDQA64, ll, 4, 1, 1, 0);
            copied.extend(evex_bytes(op231, ll, 4, 2, 3, 0));
            assert_eq!(fma(4, 1, 2, 3), copied);
            assert!(MInst::EvexTern { op: op231, ll, rd: x(2), ra: x(1), rb: x(2), rc: x(3), imm: 0 }.reuse_commutes());
            assert!(crate::inst::fma213(op213).is_none());
        }
    }

    /// The memory form reads its first two inputs in either order.
    #[test]
    fn evex_ternary_memory_form_reads_either_register_input_from_its_destination() {
        use crate::inst::tern_permute;
        let x = |n: u8| Reg::preg(crate::regs::xmm(n));
        let mem = AMode::Base { base: Reg::preg(crate::regs::RDI), disp: 64 };
        let m = Mem::base(7, 64);
        let enc = |rd, ra, rb| encode_evex(&MInst::EvexTernMem { op: &evex::VPTERNLOGQ, ll: VecLen::L512, rd: x(rd), ra: x(ra), rb: x(rb), mem, bcst: false, imm: 0xe8 });
        let bytes = |d: u8, b: u8, imm: u8| {
            let mut code = Vec::new();
            evex::VPTERNLOGQ.encode(&mut code, evex::EvexArgs { ll: VecLen::L512, reg: d, vvvv: b, rm: RegMem::Mem(m), mask: Mask::NONE, bcst: false, imm });
            code
        };
        assert_eq!(enc(1, 1, 2), bytes(1, 2, 0xe8));
        assert_eq!(enc(2, 1, 2), bytes(2, 1, tern_permute(0xe8, [1, 0, 2])));
        let mut copied = evex_bytes(&evex::VMOVDQA64, VecLen::L512, 3, 1, 1, 0);
        copied.extend(bytes(3, 2, 0xe8));
        assert_eq!(enc(3, 1, 2), copied);
    }

    /// Encodes an EVEX register instruction of any `Dst` layout for byte comparison.
    fn evex_rr_bytes(op: &EvexOp, ll: VecLen, rd: u8, rn: u8, rm: u8, imm: u8) -> Vec<u8> {
        let (reg, vvvv, src) = match op.form.dst {
            evex::Dst::Reg => (rd, if op.form.vvvv.is_some() { rn } else { 0 }, rm),
            evex::Dst::Rm => (rm, 0, rd),
            evex::Dst::Vvvv => (0, rd, rm),
        };
        let mut code = Vec::new();
        op.encode(&mut code, evex::EvexArgs { ll, reg, vvvv, rm: RegMem::Reg(src), mask: Mask::NONE, bcst: false, imm });
        code
    }

    /// `vperm2i128` must emit its EVEX `vshufi64x2` twin whenever any operand
    /// of the original instruction is in `xmm16..xmm31`, including immediates
    /// like `1` (drops `rm`) or `0x22` (drops `rn`) where the dropped operand
    /// is the only upper register.
    #[test]
    fn vperm2i128_emits_evex_twin_when_any_original_operand_is_upper() {
        let s = |n: u8| Reg::preg(crate::regs::simd(n));
        let features = crate::X86Features { avx: true, avx2: true, avx512f: true, avx512vl: true, ..Default::default() };
        let enc = |mi: &MInst| encode_inst_with(mi, false, features, true).unwrap();

        // Exact aho-corasick FatAVX2 reproducer: rd=ymm8, rn=ymm0, rm=ymm18, imm=1.
        let diag = MInst::VexAluImm256 { op: sse::VPERM2I128, rd: s(8), rn: s(0), rm: s(18), imm: 1 };
        assert_eq!(enc(&diag), evex_rr_bytes(&evex::VSHUFI64X2, VecLen::L256, 8, 0, 0, 1));

        // Sweep every non-zeroing immediate across all 8 low/upper operand combinations.
        for imm in 0..=255u8 {
            if imm & 0x88 != 0 {
                continue;
            }
            for mask in 0..8u8 {
                let rd = if mask & 1 != 0 { 16 } else { 1 };
                let rn = if mask & 2 != 0 { 18 } else { 2 };
                let rm = if mask & 4 != 0 { 31 } else { 3 };
                let mi = MInst::VexAluImm256 { op: sse::VPERM2I128, rd: s(rd), rn: s(rn), rm: s(rm), imm };
                let got = enc(&mi);
                if mask == 0 {
                    // All operands below ymm16 keep the shorter VEX encoding.
                    assert_eq!(got[0], 0xC4, "all-low imm={imm:#x} expected VEX");
                    assert_eq!(*got.last().unwrap(), imm);
                } else {
                    let from = |bit: u8| if imm & bit != 0 { rm } else { rn };
                    let want_imm = (imm & 1) | ((imm >> 4 & 1) << 1);
                    let want = evex_rr_bytes(&evex::VSHUFI64X2, VecLen::L256, rd, from(0x02), from(0x20), want_imm);
                    assert_eq!(got, want, "upper vperm2i128 mask={mask:#b} imm={imm:#x}");
                }
            }
        }
    }

    #[test]
    fn qword_memory_bit_update_encodings_preserve_full_width() {
        let mem = AMode::Base { base: rr(RDI), disp: 0 };
        for (op, modrm) in [(BitMemOp::Set, 0x2f), (BitMemOp::Reset, 0x37), (BitMemOp::Complement, 0x3f)] {
            let mi = MInst::BitMemImm { op, mem, bit: 63 };
            assert_eq!(encode_inst(&mi, false).unwrap(), [0x48, 0x0f, 0xba, modrm, 63]);
            assert!(!mi.keeps_flags());
            assert!(!mi.reads_flags());
        }
        let indexed = AMode::Index { base: rr(R12), index: rr(R13), shift: 3, disp: 8 };
        let mi = MInst::BitMemImm { op: BitMemOp::Reset, mem: indexed, bit: 34 };
        assert_eq!(encode_inst(&mi, false).unwrap(), [0x4b, 0x0f, 0xba, 0x74, 0xec, 8, 34]);
    }

    #[test]
    fn scalar_bmi_encodings_and_flags() {
        let rd = rr(PReg(9));
        let rn = rr(PReg(12));
        let rm = rr(PReg(13));
        for (op, bytes, preserves) in [
            (BmiOp::Shlx, [0xc4, 0x42, 0x91, 0xf7, 0xcc], true),
            (BmiOp::Shrx, [0xc4, 0x42, 0x93, 0xf7, 0xcc], true),
            (BmiOp::Sarx, [0xc4, 0x42, 0x92, 0xf7, 0xcc], true),
            (BmiOp::Andn, [0xc4, 0x42, 0x98, 0xf2, 0xcd], false),
            (BmiOp::Bzhi, [0xc4, 0x42, 0x90, 0xf5, 0xcc], false),
        ] {
            let mi = MInst::Bmi { op, sz: Sz::Q, rd, rn, rm };
            assert_eq!(encode_inst(&mi, false).unwrap(), bytes);
            assert_eq!(mi.keeps_flags(), preserves);
            assert!(!mi.wants_reuse());
            let mut narrow = bytes;
            narrow[2] &= 0x7f;
            assert_eq!(encode_inst(&MInst::Bmi { op, sz: Sz::L, rd, rn, rm }, false).unwrap(), narrow);
        }
        let bit = |op, sz| MInst::Bit { op, sz, rd, rn };
        let un = |op, sz| MInst::BmiUn { op, sz, rd, rn };
        for (mi, narrow_mi, bytes) in [
            (un(BmiUnOp::Blsi, Sz::Q), un(BmiUnOp::Blsi, Sz::L), &[0xc4, 0xc2, 0xb0, 0xf3, 0xdc][..]),
            (un(BmiUnOp::Blsr, Sz::Q), un(BmiUnOp::Blsr, Sz::L), &[0xc4, 0xc2, 0xb0, 0xf3, 0xcc][..]),
            (bit(BitOp::Lzcnt, Sz::Q), bit(BitOp::Lzcnt, Sz::L), &[0xf3, 0x4d, 0x0f, 0xbd, 0xcc][..]),
            (bit(BitOp::Tzcnt, Sz::Q), bit(BitOp::Tzcnt, Sz::L), &[0xf3, 0x4d, 0x0f, 0xbc, 0xcc][..]),
        ] {
            assert_eq!(encode_inst(&mi, false).unwrap(), bytes);
            assert!(!mi.keeps_flags());
            let mut narrow = bytes.to_vec();
            if narrow[0] == 0xc4 { narrow[2] &= 0x7f; } else { narrow[1] &= !8; }
            assert_eq!(encode_inst(&narrow_mi, false).unwrap(), narrow);
        }
        let mi = MInst::ShiftImm { op: ShOp::Ror, sz: Sz::Q, rd, rn, amt: 13 };
        let bmi2 = crate::X86Features::from_names(["bmi2"]);
        assert_eq!(encode_inst_with(&mi, false, bmi2, false).unwrap(), [0xc4, 0x43, 0xfb, 0xf0, 0xcc, 13]);
        assert_ne!(encode_inst(&mi, false).unwrap()[0], 0xc4);
        assert_ne!(encode_inst_with(&mi, true, bmi2, false).unwrap()[0], 0xc4);
    }

    #[test]
    fn vpdpbusd_vex_encodes_both_widths_and_preserves_aliased_sources() {
        let x = |n| Reg::preg(crate::regs::xmm(n));
        let avx_vnni = crate::X86Features::from_names(["avx", "avxvnni"]);
        for wide in [false, true] {
            let mi = |dst| MInst::VexDot { op: crate::inst::VnniOp::Busd, wide, rd: x(dst), ra: x(0), rb: x(1), rc: x(2) };
            let bytes = |dst| encode_inst_with(&mi(dst), false, avx_vnni, wide).unwrap();
            // {vex} vpdpbusd ymm0, ymm1, ymm2 (without L when using xmm).
            assert_eq!(bytes(0), [0xc4, 0xe2, 0x71 | (u8::from(wide) << 2), 0x50, 0xc2]);
            for src in [1, 2] {
                // Use scratch for the accumulator so copying it does not
                // overwrite either input. Copy the result back afterward.
                let code = bytes(src);
                // The copy back is the store form, which fits a 2-byte VEX prefix.
                assert_eq!(code.len(), 13);
                assert_eq!(&code[..4], &[0xc5, 0x78 | (u8::from(wide) << 2), 0x28, 0xf8]);
                assert_eq!(&code[4..9], &[0xc4, 0x62, 0x71 | (u8::from(wide) << 2), 0x50, 0xfa]);
            }
        }
    }

    /// Every `upper::as_evex` twin and `vpblendd` upper lowering encodes
    /// without panicking across all low/upper operand slot combinations and
    /// emits exact EVEX bytes whenever an operand is in `xmm16..xmm31`.
    #[test]
    fn all_upper_twins_encode_cleanly_across_operand_slots() {
        let s = |n: u8| Reg::preg(crate::regs::simd(n));
        let features = crate::X86Features { avx: true, avx2: true, avx512f: true, avx512vl: true, avx512bw: true, ..Default::default() };
        let enc = |mi: &MInst| encode_inst_with(mi, false, features, true).unwrap();
        let ll = VecLen::L256;

        // VConcat -> vinserti32x4
        for mask in 0..8u8 {
            let rd = if mask & 1 != 0 { 16 } else { 1 };
            let lo = if mask & 2 != 0 { 20 } else { 2 };
            let hi = if mask & 4 != 0 { 31 } else { 3 };
            let got = enc(&MInst::VConcat { rd: s(rd), lo: s(lo), hi: s(hi) });
            if mask == 0 {
                assert_eq!(got[0], 0xC4);
            } else {
                assert_eq!(got, evex_rr_bytes(&evex::VINSERTI32X4, ll, rd, lo, hi, 1), "VConcat mask={mask:#b}");
            }
        }

        // VHalfHi -> vextracti32x4 (Dst::Rm)
        for mask in 0..4u8 {
            let rd = if mask & 1 != 0 { 17 } else { 1 };
            let rn = if mask & 2 != 0 { 29 } else { 2 };
            let got = enc(&MInst::VHalfHi { rd: s(rd), rn: s(rn) });
            if mask == 0 {
                assert_eq!(got[0], 0xC4);
            } else {
                assert_eq!(got, evex_rr_bytes(&evex::VEXTRACTI32X4, ll, rd, rn, rn, 1), "VHalfHi mask={mask:#b}");
            }
        }

        // VexAlu256 twins
        for (op, ev) in [
            (sse::PADDD, &evex::VPADDD),
            (sse::PADDQ, &evex::VPADDQ),
            (sse::PSUBD, &evex::VPSUBD),
            (sse::PSUBQ, &evex::VPSUBQ),
            (sse::PMULLD, &evex::VPMULLD),
            (sse::PMULUDQ, &evex::VPMULUDQ),
            (sse::PMULDQ, &evex::VPMULDQ),
            (sse::PAND, &evex::VPANDQ),
            (sse::PANDN, &evex::VPANDNQ),
            (sse::POR, &evex::VPORQ),
            (sse::PXOR, &evex::VPXORQ),
            (sse::PUNPCKLDQ, &evex::VPUNPCKLDQ),
            (sse::PUNPCKHDQ, &evex::VPUNPCKHDQ),
            (sse::PUNPCKLQDQ, &evex::VPUNPCKLQDQ),
            (sse::PUNPCKHQDQ, &evex::VPUNPCKHQDQ),
        ] {
            for mask in 0..8u8 {
                let rd = if mask & 1 != 0 { 16 } else { 1 };
                let rn = if mask & 2 != 0 { 22 } else { 2 };
                let rm = if mask & 4 != 0 { 30 } else { 3 };
                let got = enc(&MInst::VexAlu256 { op, rd: s(rd), rn: s(rn), rm: s(rm) });
                if mask == 0 {
                    assert!(matches!(got[0], 0xC4 | 0xC5), "{} low expected VEX", ev.name);
                } else {
                    assert_eq!(got, evex_rr_bytes(ev, ll, rd, rn, rm, 0), "{} mask={mask:#b}", ev.name);
                }
            }
        }

        // PALIGNR -> vpalignr
        for mask in 0..8u8 {
            let rd = if mask & 1 != 0 { 16 } else { 1 };
            let rn = if mask & 2 != 0 { 19 } else { 2 };
            let rm = if mask & 4 != 0 { 28 } else { 3 };
            let got = enc(&MInst::VexAluImm256 { op: sse::PALIGNR, rd: s(rd), rn: s(rn), rm: s(rm), imm: 8 });
            if mask == 0 {
                assert_eq!(got[0], 0xC4);
            } else {
                assert_eq!(got, evex_rr_bytes(&evex::VPALIGNR, ll, rd, rn, rm, 8), "PALIGNR mask={mask:#b}");
            }
        }

        // VexUn256 (vpbroadcastd, vpbroadcastq)
        for (op, ev) in [(sse::VPBROADCASTD, &evex::VPBROADCASTD), (sse::VPBROADCASTQ, &evex::VPBROADCASTQ)] {
            for mask in 0..4u8 {
                let rd = if mask & 1 != 0 { 18 } else { 1 };
                let rn = if mask & 2 != 0 { 25 } else { 2 };
                let got = enc(&MInst::VexUn256 { op, rd: s(rd), rn: s(rn) });
                if mask == 0 {
                    assert_eq!(got[0], 0xC4);
                } else {
                    assert_eq!(got, evex_rr_bytes(ev, ll, rd, rn, rn, 0), "{} mask={mask:#b}", ev.name);
                }
            }
        }

        // VexUnImm256 (vpermq, vpshufd)
        for (op, ev) in [(sse::VPERMQ, &evex::VPERMQ_I), (sse::PSHUFD, &evex::VPSHUFD)] {
            for mask in 0..4u8 {
                let rd = if mask & 1 != 0 { 19 } else { 1 };
                let rn = if mask & 2 != 0 { 26 } else { 2 };
                let got = enc(&MInst::VexUnImm256 { op, rd: s(rd), rn: s(rn), imm: 0x4E });
                if mask == 0 {
                    assert!(matches!(got[0], 0xC4 | 0xC5));
                } else {
                    assert_eq!(got, evex_rr_bytes(ev, ll, rd, rn, rn, 0x4E), "{} mask={mask:#b}", ev.name);
                }
            }
        }

        // VexShiftImm256 (Dst::Vvvv)
        for (op, ext, ev) in [
            (sse::PSHIFTD, 2, &evex::VPSRLD_I),
            (sse::PSHIFTD, 4, &evex::VPSRAD_I),
            (sse::PSHIFTD, 6, &evex::VPSLLD_I),
            (sse::PSHIFTQ, 2, &evex::VPSRLQ_I),
            (sse::PSHIFTQ, 6, &evex::VPSLLQ_I),
        ] {
            for mask in 0..4u8 {
                let rd = if mask & 1 != 0 { 21 } else { 1 };
                let rn = if mask & 2 != 0 { 27 } else { 2 };
                let got = enc(&MInst::VexShiftImm256 { op, ext, rd: s(rd), rn: s(rn), amt: 7 });
                if mask == 0 {
                    assert!(matches!(got[0], 0xC4 | 0xC5));
                } else {
                    assert_eq!(got, evex_rr_bytes(ev, ll, rd, rn, rn, 7), "{} mask={mask:#b}", ev.name);
                }
            }
        }

        // VPBLENDD upper lowering (blend_upper via vpternlogq or vmovdqa64)
        for (rd, rn, rm) in [
            (16, 1, 2),
            (1, 18, 2),
            (1, 2, 31),
            (16, 16, 2),
            (18, 1, 18),
            (20, 21, 21),
            (20, 20, 20),
            (16, 18, 31),
        ] {
            let got = enc(&MInst::VexAluImm256 { op: sse::VPBLENDD, rd: s(rd), rn: s(rn), rm: s(rm), imm: 0xAA });
            if rn == rm && rd == rn {
                assert!(got.is_empty());
            } else {
                assert!(got.contains(&0x62), "VPBLENDD ({rd},{rn},{rm}) should emit EVEX");
            }
        }
    }

    fn optimize(insts: &[MInst], edge_uses: &[VReg]) -> Vec<MInst> {
        let mut lc = LowerCtx::default();
        lc.insts.extend_from_slice(insts);
        lc.vreg_class.resize(4, RegClass::Int);
        lc.args_pool.extend_from_slice(edge_uses);
        lc.call_infos.push(CallInfo::default());
        lc.mblocks.push(MBlock { end: insts.len() as u32, ..MBlock::default() });
        machine_dce(&mut lc, &mut Vec::new(), &mut Vec::new(), &mut Vec::new());
        lc.insts
    }

    #[test]
    fn redirect_across_independent_instructions_but_preserve_live_registers() {
        let tmp = Reg::vreg(forge_codegen::VReg(0));
        let load = |rd| MInst::Load { op: LoadOp::Q64, rd, mem: AMode::Base { base: rr(RDI), disp: 0 } };
        let store = |rs| MInst::Store { op: StoreOp::Q64, rs, mem: AMode::Base { base: rr(RSI), disp: 8 } };
        let copy = MInst::Mov { rd: rr(RAX), rm: tmp };
        let gap = store(rr(RDX));
        for n in 0..=3 {
            let mut code = vec![load(tmp)];
            code.extend(std::iter::repeat_n(gap, n));
            code.push(copy);
            let mut want = code[..code.len() - 1].to_vec();
            want[0] = load(rr(RAX));
            assert_eq!(optimize(&code, &[]), want);
            assert_eq!(optimize(&code, &[VReg(0)]), code);
        }
        for barrier in [store(rr(RAX)), store(tmp), MInst::MovImm { rd: rr(RAX), sz: Sz::Q, value: 4 },
            MInst::CallInd { rn: rr(RCX), info: 0 }] {
            let code = [load(tmp), barrier, copy];
            assert_eq!(optimize(&code, &[]), code);
        }
    }

    #[test]
    fn extensions_require_a_full_register_proof() {
        let tmp = Reg::vreg(forge_codegen::VReg(0));
        let ext = |signed, from, rn| MInst::Ext { signed, from, to: Sz::Q, rd: rr(RAX), rn };
        let mul = |rd, sz| MInst::Alu { op: AluOp::Imul, sz, flags: false, rd, rn: rr(RDI), rm: rr(RSI) };
        assert_eq!(optimize(&[mul(tmp, Sz::L), ext(false, Sz::L, tmp)], &[]), [mul(rr(RAX), Sz::L)]);
        for (sz, signed, from) in [(Sz::Q, false, Sz::L), (Sz::L, true, Sz::L), (Sz::L, false, Sz::W)] {
            let code = [mul(tmp, sz), ext(signed, from, tmp)];
            assert_eq!(optimize(&code, &[]), code);
        }
        let abi_input = ext(false, Sz::L, rr(RDI));
        assert_eq!(optimize(&[abi_input], &[]), [abi_input]);
    }

    #[test]
    fn allocated_copies_observe_register_writes_calls_and_gap_edits() {
        let copy = MInst::Mov { rd: rr(RCX), rm: rr(RDX) };
        let shift = MInst::Shift { op: ShOp::Shr, sz: Sz::Q, rd: rr(RAX), rn: rr(RAX) };
        for (middle, gap, elided) in [
            (shift, false, true), (shift, true, false),
            (MInst::MovImm { rd: rr(RDX), sz: Sz::Q, value: 0 }, false, false),
            (MInst::CallInd { rn: rr(RDI), info: 0 }, false, false),
        ] {
            let mut lc = LowerCtx::default();
            lc.insts = vec![copy, middle, copy];
            lc.mblocks.push(MBlock { end: 3, ..MBlock::default() });
            lc.call_infos.push(CallInfo::default());
            let mut ra = RaOutput::default();
            for mi in &mut lc.insts {
                mi.visit_operands(&lc.call_infos, &mut |r, _| ra.allocs.push(r.to_preg()));
            }
            if gap {
                ra.edits.push(forge_codegen::regalloc::Edit { gap: 2, from: Loc::Stack(0), to: Loc::Reg(RCX), class: RegClass::Int });
            }
            apply_allocations(&mut lc, &ra);
            assert_eq!(elided_copy(&lc.insts[2]), elided);
        }
    }

    #[test]
    fn result_flag_reuse_respects_width_carry_and_every_reader() {
        let tmp = Reg::vreg(forge_codegen::VReg(0));
        let test = MInst::Test { sz: Sz::Q, rn: tmp, rm: tmp };
        let set = |cc| MInst::Setcc { cc, rd: rr(RAX) };
        for op in [AluOp::Add, AluOp::Sub, AluOp::And, AluOp::Or, AluOp::Xor] {
            let alu = MInst::Alu { op, sz: Sz::Q, flags: false, rd: tmp, rn: rr(RDI), rm: rr(RSI) };
            let alu_f = MInst::Alu { op, sz: Sz::Q, flags: true, rd: tmp, rn: rr(RDI), rm: rr(RSI) };
            let cmp = MInst::CmpImm { sz: Sz::Q, rn: tmp, imm: 0 };
            assert_eq!(optimize(&[alu, cmp, set(Cc::Ns)], &[]), [alu_f, set(Cc::Ns)]);
            let narrow = MInst::Test { sz: Sz::L, rn: tmp, rm: tmp };
            assert_eq!(optimize(&[alu, narrow, set(Cc::Ne)], &[]), [alu, narrow, set(Cc::Ne)]);
            let both = [alu, test, set(Cc::E), set(Cc::B)];
            if matches!(op, AluOp::Add | AluOp::Sub) {
                assert_eq!(optimize(&both, &[]), both);
            } else {
                assert_eq!(optimize(&both, &[]), [alu_f, set(Cc::E), set(Cc::B)]);
            }
            let clobbered = [alu, set(Cc::FEq), test, set(Cc::E)];
            assert_eq!(optimize(&clobbered, &[]), clobbered);
        }
    }

    #[test]
    fn immediate_shift_result_flags_across_neutral_instructions() {
        let tmp = Reg::vreg(VReg(0));
        let set = |cc| MInst::Setcc { cc, rd: rr(RAX) };
        let load = MInst::Load { op: LoadOp::Q64, rd: rr(RDX), mem: AMode::Base { base: rr(RSI), disp: 0 } };
        for sz in [Sz::L, Sz::Q] {
            let test = MInst::Test { sz, rn: tmp, rm: tmp };
            for op in [ShOp::Shl, ShOp::Shr, ShOp::Sar] {
                for amt in [1, 2, sz.bits() as u8 - 1] {
                    let shift = MInst::ShiftImm { op, sz, rd: tmp, rn: rr(RDI), amt };
                    for cc in [Cc::E, Cc::Ne, Cc::S, Cc::Ns, Cc::P, Cc::Np] {
                        assert_eq!(optimize(&[shift, load, test, set(cc)], &[]), [shift, load, set(cc)]);
                    }
                    for cc in [Cc::B, Cc::Ae, Cc::O, Cc::No, Cc::L, Cc::G] {
                        let code = [shift, load, test, set(cc)];
                        assert_eq!(optimize(&code, &[]), code);
                    }
                    let code = [shift, load, test, set(Cc::E), set(Cc::B)];
                    assert_eq!(optimize(&code, &[]), code);
                }
                for amt in [0, sz.bits() as u8] {
                    let shift = MInst::ShiftImm { op, sz, rd: tmp, rn: rr(RDI), amt };
                    let code = [shift, test, set(Cc::E)];
                    assert_eq!(optimize(&code, &[]), code);
                }
            }
            for op in [ShOp::Rol, ShOp::Ror] {
                let shift = MInst::ShiftImm { op, sz, rd: tmp, rn: rr(RDI), amt: 1 };
                let code = [shift, test, set(Cc::E)];
                assert_eq!(optimize(&code, &[]), code);
            }
        }
        // Allocation may choose a distinct destination and the LEA spelling of
        // small left shifts. Once TEST has been dropped, that spelling is illegal.
        let shift = MInst::ShiftImm { op: ShOp::Shl, sz: Sz::Q, rd: rr(RAX), rn: rr(RDI), amt: 1 };
        let no_flags = encode_inst(&shift, false).unwrap();
        let with_flags = encode_inst(&shift, true).unwrap();
        assert!(no_flags.contains(&0x8d), "{no_flags:02x?}");
        assert!(!with_flags.contains(&0x8d) && with_flags.contains(&0xd1), "{with_flags:02x?}");
    }

    #[test]
    fn zext32_alu_flags_satisfy_qword_test_only_for_valid_flags() {
        let tmp = Reg::vreg(forge_codegen::VReg(0));
        let test_q = MInst::Test { sz: Sz::Q, rn: tmp, rm: tmp };
        let set = |cc| MInst::Setcc { cc, rd: rr(RAX) };

        // `andl $3, tmp` clears bit 31 and zero-extends to 64 bits: every TEST flag matches `testq`.
        let low_and = MInst::AluImm { op: AluOp::And, sz: Sz::L, flags: false, rd: tmp, rn: rr(RDI), imm: 3 };
        let low_and_f = MInst::AluImm { op: AluOp::And, sz: Sz::L, flags: true, rd: tmp, rn: rr(RDI), imm: 3 };
        for cc in [Cc::E, Cc::Ne, Cc::S, Cc::Ns, Cc::B, Cc::L, Cc::G] {
            assert_eq!(optimize(&[low_and, test_q, set(cc)], &[]), [low_and_f, set(cc)], "{cc:?}");
        }

        // `andl $0x8000_0003, tmp` can set bit 31 (SF=1), whereas `testq` always produces SF=0.
        let high_and = MInst::AluImm { op: AluOp::And, sz: Sz::L, flags: false, rd: tmp, rn: rr(RDI), imm: 0x8000_0003u32 as i32 };
        let high_and_f = MInst::AluImm { op: AluOp::And, sz: Sz::L, flags: true, rd: tmp, rn: rr(RDI), imm: 0x8000_0003u32 as i32 };
        for cc in [Cc::E, Cc::Ne, Cc::B, Cc::A, Cc::O, Cc::P] {
            assert_eq!(optimize(&[high_and, test_q, set(cc)], &[]), [high_and_f, set(cc)], "{cc:?}");
        }
        for cc in [Cc::S, Cc::Ns, Cc::L, Cc::Ge, Cc::Le, Cc::G] {
            let code = [high_and, test_q, set(cc)];
            assert_eq!(optimize(&code, &[]), code, "{cc:?}");
        }
        // Dropping an earlier ZF-only `testq` must not let a later SF reader skip its own `testq`.
        assert_eq!(
            optimize(&[high_and, test_q, set(Cc::Ne), test_q, set(Cc::S)], &[]),
            [high_and_f, set(Cc::Ne), test_q, set(Cc::S)],
        );

        // 32-bit ADD/SUB only agree with 64-bit TEST on ZF and PF.
        for op in [AluOp::Add, AluOp::Sub] {
            let alu32 = MInst::Alu { op, sz: Sz::L, flags: false, rd: tmp, rn: rr(RDI), rm: rr(RSI) };
            let alu32_f = MInst::Alu { op, sz: Sz::L, flags: true, rd: tmp, rn: rr(RDI), rm: rr(RSI) };
            for cc in [Cc::E, Cc::Ne, Cc::P, Cc::Np] {
                assert_eq!(optimize(&[alu32, test_q, set(cc)], &[]), [alu32_f, set(cc)], "{op:?} {cc:?}");
            }
            for cc in [Cc::S, Cc::Ns, Cc::B, Cc::O, Cc::L] {
                let code = [alu32, test_q, set(cc)];
                assert_eq!(optimize(&code, &[]), code, "{op:?} {cc:?}");
            }
        }

        // A 32-bit `testl` does not zero-extend the register, so a following `testq` must stay.
        let test_l = MInst::Test { sz: Sz::L, rn: rr(RDI), rm: rr(RDI) };
        let test_q_rdi = MInst::Test { sz: Sz::Q, rn: rr(RDI), rm: rr(RDI) };
        let non_writing = [test_l, test_q_rdi, set(Cc::E)];
        assert_eq!(optimize(&non_writing, &[]), non_writing);
    }

    #[test]
    fn profiled_edge_move_forwarding_keeps_warm_fallthrough() {
        // Allocation order gives cold edge 1 the first equivalent move.
        // Emission order is entry -> warm edge 2 -> join -> cold edge 1.
        let build = |cold: bool, shared_tail: bool, profiled: bool| {
            let mut lc = LowerCtx::default();
            lc.insts = vec![
                MInst::CondBr { cc: Cc::E, taken: 1, not_taken: 2 },
                MInst::Jump { target: 3 },
                MInst::Jump { target: 3 },
                MInst::Ret { info: 0 },
            ];
            lc.mblocks = (0..4).map(|id| MBlock {
                id,
                ir_block: id,
                start: id,
                end: id + 1,
                cold: id == 1 && cold,
                ..Default::default()
            }).collect();
            lc.num_mblock_ids = 4;
            lc.emit_seq = vec![0, 2, 3, 1];
            lc.has_emit_order = true;
            if profiled {
                lc.pgo_entry_count = Some(1000);
                lc.pgo_block_counts = vec![1000, 10, 990, 1000];
            }
            let mut ec = EmitCtx { tails_from: NONE, ..Default::default() };
            if shared_tail {
                // Give the cold candidate the first shared-tail id. The
                // actual block order stays unchanged.
                lc.mblocks[1].id = 4;
                lc.insts[0] = MInst::CondBr { cc: Cc::E, taken: 4, not_taken: 2 };
                lc.num_mblock_ids = 5;
                ec.tails_from = 4;
            }
            ec.ra_out.edits = vec![
                forge_codegen::Edit { gap: 1, from: Loc::Reg(RAX), to: Loc::Reg(RBX), class: RegClass::Int },
                forge_codegen::Edit { gap: 2, from: Loc::Reg(RAX), to: Loc::Reg(RBX), class: RegClass::Int },
            ];
            compute_forwarding(&lc, &mut ec);
            ec.forward
        };
        // Cold/warm selection, and adjacency preference even when both
        // copies are warm. Both paths execute identical allocator edits.
        assert_eq!(build(true, false, true), [0, 2, 2, 3]);
        assert_eq!(build(false, false, true), [0, 2, 2, 3]);
        // An existing shared tail must be kept, but must not become the
        // representative of a warm edge through an out-of-line cold block.
        let shared = build(true, true, true);
        assert_eq!(shared[2], 2);
        assert_eq!(shared[4], 4);
        let no_pgo = build(true, false, false);
        assert_eq!(no_pgo[1], no_pgo[2]);
    }

    #[test]
    fn dead_compares_after_branch_forwarding_and_overwritten_flags() {
        let test = MInst::Test { sz: Sz::L, rn: rr(RCX), rm: rr(RCX) };
        let copy = MInst::Mov { rd: rr(RDX), rm: rr(RCX) };
        let cmp = MInst::CmpImm { sz: Sz::Q, rn: rr(RDX), imm: 9 };
        let br = MInst::CondBr { cc: Cc::E, taken: 1, not_taken: 2 };
        let mem = MInst::CmpMemImm { sz: Sz::Q, mem: AMode::Base { base: rr(RDI), disp: 0 }, imm: 0 };
        let adc = MInst::AluImm { op: AluOp::Adc, sz: Sz::Q, rd: rr(RAX), rn: rr(RAX), imm: 0, flags: false };
        let check = |insts: &[MInst], forward: &[u32]| {
            let mut lc = LowerCtx::default();
            lc.insts.extend_from_slice(insts);
            lc.mblocks.push(MBlock { end: insts.len() as u32, ..MBlock::default() });
            let mut dead = vec![false; insts.len()];
            dead_integer_compares(&lc, forward, &mut dead, &[0]);
            dead
        };
        assert_eq!(check(&[test, copy, cmp, br], &[0, 1, 2]), [true, false, false, false]);
        assert_eq!(check(&[test, copy, cmp, br], &[0, 2, 2]), [true, false, true, false]);
        assert_eq!(check(&[mem, copy, br], &[0, 2, 2]), [false, false, false]);
        assert_eq!(check(&[test, adc, br], &[0, 2, 2]), [false, false, false]);
        assert_eq!(check(&[test, MInst::Setcc { cc: Cc::E, rd: rr(RAX) }, cmp, br], &[0, 2, 2]), [false, false, true, false]);
        let br3 = MInst::CmpBr3 { eq: 1, lt: 2, gt: 3 };
        assert_eq!(check(&[cmp, br3], &[0, 3, 3, 3]), [true, false]);
        assert_eq!(check(&[cmp, br3], &[0, 2, 2, 3]), [false, false]);
    }

    #[test]
    fn zero_spills_combine_only_within_a_free_scratch_gap() {
        use forge_codegen::Edit;
        let mut lc = LowerCtx::default();
        lc.insts = vec![
            MInst::Mov { rd: rr(RAX), rm: rr(RDI) },
            MInst::Ret { info: 0 },
            MInst::MovImm { sz: Sz::Q, rd: rr(RAX), value: 0 },
        ];
        lc.call_infos.push(CallInfo::default());
        lc.mblocks.push(MBlock { end: 2, ir_block: NONE, ..MBlock::default() });
        lc.num_mblock_ids = 1;
        lc.emit_seq.push(0);
        let f = Function::new("spills", forge_ir::Signature::new(&[], &[]));
        let spill = |gap, s| Edit { gap, from: Loc::Remat(0), to: Loc::Stack(s), class: RegClass::Int };
        let emit = |edits| {
            let mut ec = EmitCtx::default();
            ec.ra_out.edits = edits;
            ec.ra_out.num_spill_slots = 2;
            ec.remat_def.push(2);
            ec.scratch_bool.resize(2, false);
            ec.forward.push(0);
            let frame = layout_frame(&lc, &mut ec, &reg_env(), &f, &Default::default(), false).unwrap();
            emit_once(&lc, &mut ec, &frame, &[], &[], false, None).unwrap();
            ec.code
        };
        let together = emit(vec![spill(0, 1), spill(0, 0)]);
        assert!(together.windows(2).any(|w| w == [0x0f, 0x11]));
        let separated = emit(vec![spill(0, 0), spill(1, 1)]);
        let save = Edit { gap: 0, from: Loc::Reg(xmm(0)), to: Loc::Scratch, class: RegClass::Vector };
        let restore = Edit { from: Loc::Scratch, to: Loc::Reg(xmm(1)), ..save };
        let busy = emit(vec![save, spill(0, 0), spill(0, 1), restore]);
        for code in [separated, busy] {
            assert_eq!(code.iter().filter(|&&b| b == 0xc7).count(), 2, "{code:02x?}");
        }
    }

    #[test]
    fn remat_non_simm32_to_spill_slot_uses_single_64bit_store_when_r11_free() {
        use forge_codegen::Edit;
        let emit_for = |val: u64, busy_scratch: bool| {
            let mut lc = LowerCtx::default();
            lc.insts = vec![
                MInst::Mov { rd: rr(RAX), rm: rr(RDI) },
                MInst::Ret { info: 0 },
                MInst::MovImm { sz: Sz::Q, rd: rr(RAX), value: val },
            ];
            lc.call_infos.push(CallInfo::default());
            lc.mblocks.push(MBlock { end: 2, ir_block: NONE, ..MBlock::default() });
            lc.num_mblock_ids = 1;
            lc.emit_seq.push(0);
            let f = Function::new("imm_spill", forge_ir::Signature::new(&[], &[]));
            let mut ec = EmitCtx::default();
            let spill = Edit { gap: 0, from: Loc::Remat(0), to: Loc::Stack(0), class: RegClass::Int };
            ec.ra_out.edits = if busy_scratch {
                vec![
                    Edit { gap: 0, from: Loc::Reg(RAX), to: Loc::Scratch, class: RegClass::Int },
                    spill,
                    Edit { gap: 0, from: Loc::Scratch, to: Loc::Reg(RCX), class: RegClass::Int },
                ]
            } else {
                vec![spill]
            };
            ec.ra_out.num_spill_slots = 1;
            ec.remat_def.push(2);
            ec.scratch_bool.resize(2, false);
            ec.forward.push(0);
            let frame = layout_frame(&lc, &mut ec, &reg_env(), &f, &Default::default(), false).unwrap();
            emit_once(&lc, &mut ec, &frame, &[], &[], false, None).unwrap();
            ec.code
        };

        // 0xffff_fffe (Peekable None sentinel) does not fit in simm32.
        // When r11 is free, store_imm64 must load r11d (41 bb fe ff ff ff) and
        // emit one 64-bit store (movq %r11, mem: opcode 0x89 with REX.WR), not
        // two 32-bit movl imm, mem stores (0xc7).
        let free_u32 = emit_for(0xffff_fffe, false);
        assert!(
            free_u32.windows(6).any(|w| w == [0x41, 0xbb, 0xfe, 0xff, 0xff, 0xff]),
            "expected movl $0xfffffffe, %r11d: {free_u32:02x?}"
        );
        assert_eq!(
            free_u32.iter().filter(|&&b| b == 0xc7).count(),
            0,
            "must not emit split 32-bit movl imm stores when r11 is free: {free_u32:02x?}"
        );

        // Full 64-bit immediate when r11 is free: movabsq imm64, %r11 (49 bb ...) + one 64-bit store.
        let free_u64 = emit_for(0x0123_4567_89ab_cdef, false);
        assert!(
            free_u64.windows(2).any(|w| w == [0x49, 0xbb]),
            "expected movabsq imm64, %r11: {free_u64:02x?}"
        );
        assert_eq!(
            free_u64.iter().filter(|&&b| b == 0xc7).count(),
            0,
            "must not emit split 32-bit movl imm stores for u64 when r11 is free: {free_u64:02x?}"
        );

        // When r11 is busy (holding a parallel-move cycle scratch value), fall
        // back to two 32-bit movl imm stores (two 0xc7 opcodes) without clobbering r11.
        let busy_u32 = emit_for(0xffff_fffe, true);
        assert_eq!(
            busy_u32.iter().filter(|&&b| b == 0xc7).count(),
            2,
            "expected two 32-bit movl imm fallback stores when r11 is busy: {busy_u32:02x?}"
        );
    }

    /// `machine_dce` on one block.
    fn stores(insts: &[MInst]) -> Vec<MInst> {
        let mut lc = LowerCtx::default();
        lc.insts.extend_from_slice(insts);
        lc.vreg_class.resize(4, RegClass::Int);
        lc.call_infos.push(CallInfo::default());
        lc.mblocks.push(MBlock { end: insts.len() as u32, ..MBlock::default() });
        machine_dce(&mut lc, &mut Vec::new(), &mut Vec::new(), &mut Vec::new());
        assert_eq!(lc.mblocks[0].end as usize, lc.insts.len());
        lc.insts
    }

    #[test]
    fn zero_store_pairs_merge_only_across_what_cannot_observe_them() {
        let base = Reg::vreg(forge_codegen::VReg(0));
        let other = Reg::vreg(forge_codegen::VReg(1));
        let at = |disp| AMode::Base { base, disp };
        let zero = |disp| MInst::StoreImm { sz: Sz::Q, imm: 0, mem: at(disp) };
        // The register the pass makes: the first vreg after the lowering's.
        let z = Reg::vreg(forge_codegen::VReg(4));
        let vconst = MInst::VConst { rd: z, bits: [0, 0] };
        let wide = |disp| MInst::Store { op: StoreOp::V128, rs: z, mem: at(disp) };
        // Both orders; the merged store is at the lower address, in the
        // place of the second one.
        assert_eq!(stores(&[zero(8), zero(16)]), [vconst, wide(8)]);
        assert_eq!(stores(&[zero(16), zero(8)]), [vconst, wide(8)]);
        // Later pairs reuse the register; then lone stores of 8 and 4 bytes.
        let lone4 = MInst::StoreImm { sz: Sz::L, imm: 0, mem: at(100) };
        assert_eq!(
            stores(&[zero(0), zero(8), zero(32), zero(24), zero(64), lone4]),
            [
                vconst,
                wide(0),
                wide(24),
                MInst::Store { op: StoreOp::F64, rs: z, mem: at(64) },
                MInst::Store { op: StoreOp::F32, rs: z, mem: at(100) },
            ]
        );
        // Without a pair nothing changes: lone stores, a gap, narrow or
        // non-zero stores, a physical base (an instruction may rewrite it
        // without naming it).
        let narrow = |disp| MInst::StoreImm { sz: Sz::L, imm: 0, mem: at(disp) };
        let one = |disp| MInst::StoreImm { sz: Sz::Q, imm: 1, mem: at(disp) };
        let phys = |disp| MInst::StoreImm { sz: Sz::Q, imm: 0, mem: AMode::Base { base: rr(RDI), disp } };
        for code in [vec![zero(8)], vec![zero(8), zero(24)], vec![narrow(8), narrow(16)], vec![one(8), one(16)], vec![phys(8), phys(16)], vec![zero(8), lone4]] {
            assert_eq!(stores(&code), code);
        }
        assert_eq!(stores(&[narrow(8), narrow(12)]), [zero(8)]);
        // What the first store may pass: pure definitions of other
        // registers, immediate stores to other bytes of the same base.
        let def = |rd| MInst::MovImm { sz: Sz::Q, rd, value: 3 };
        let used = MInst::Store { op: StoreOp::Q64, rs: other, mem: AMode::Base { base: rr(RSI), disp: 0 } };
        assert_eq!(stores(&[zero(8), def(other), zero(16), used]), [vconst, def(other), wide(8), used]);
        assert_eq!(stores(&[zero(8), one(32), zero(16)]), [vconst, one(32), wide(8)]);
        // (With the register at hand, the narrow zero stores use it too.)
        let low4 = |disp| MInst::Store { op: StoreOp::F32, rs: z, mem: at(disp) };
        assert_eq!(stores(&[zero(8), narrow(4), narrow(16), zero(0)]), [vconst, low4(4), low4(16), wide(0)]);
        // What it may not pass.
        let load = |mem| MInst::Load { op: LoadOp::Q64, rd: other, mem };
        let reg_store = |mem| MInst::Store { op: StoreOp::Q64, rs: other, mem };
        let elsewhere = AMode::Base { base: other, disp: 64 };
        let slot = AMode::Slot { slot: 0, off: 0 };
        for barrier in [
            // Its own bytes, written or read.
            narrow(12),
            MInst::StoreImm { sz: Sz::B, imm: 0, mem: at(15) },
            load(at(8)),
            // Memory that may be the same: another register, a stack slot.
            MInst::StoreImm { sz: Sz::Q, imm: 0, mem: elsewhere },
            MInst::StoreImm { sz: Sz::Q, imm: 0, mem: slot },
            load(elsewhere),
            // A store of a register may be an atomic one (it publishes the
            // plain stores before it), even to other bytes of the base.
            reg_store(at(64)),
            reg_store(elsewhere),
            // The address changes; anything may happen in a call; flags
            // and arithmetic are not looked into.
            def(base),
            MInst::CallInd { rn: other, info: 0 },
            MInst::SeqCstFence,
            MInst::Mfence,
            MInst::Lfence,
            MInst::Sfence,
            MInst::CmpImm { sz: Sz::Q, rn: other, imm: 1 },
        ] {
            let code = [def(other), zero(8), barrier, zero(16), used];
            assert_eq!(stores(&code), code, "{barrier:?}");
        }
        // Stack slots: another slot is apart, the same bytes are not.
        let on_slot = |slot, off| MInst::StoreImm { sz: Sz::Q, imm: 0, mem: AMode::Slot { slot, off } };
        let slot_store = |op, slot| MInst::Store { op, rs: z, mem: AMode::Slot { slot, off: 0 } };
        let got = stores(&[on_slot(0, 0), on_slot(1, 0), on_slot(0, 8)]);
        assert_eq!(got, [vconst, slot_store(StoreOp::F64, 1), slot_store(StoreOp::V128, 0)]);
        let code = [on_slot(0, 0), MInst::StoreImm { sz: Sz::L, imm: 0, mem: AMode::Slot { slot: 0, off: 4 } }, on_slot(0, 8)];
        assert_eq!(stores(&code), code);
        // The register does not outlive a call, nor the window of the search.
        let call = MInst::CallInd { rn: other, info: 0 };
        assert_eq!(stores(&[def(other), zero(0), zero(8), call, zero(64)]), [def(other), vconst, wide(0), call, zero(64)]);
        let mut far = vec![zero(8)];
        far.extend((0..20).map(|k| one(64 + 8 * k)));
        far.push(zero(16));
        assert_eq!(stores(&far), far);
    }

    #[test]
    fn setcc_is_zeroed_first_only_when_the_compare_leaves_its_register_alone() {
        let infos = [CallInfo::default()];
        let set = |cc, rd| MInst::Setcc { cc, rd: rr(rd) };
        let mem = |base| AMode::Base { base: rr(base), disp: 8 };
        let index = AMode::Index { base: rr(RDI), index: rr(RAX), shift: 3, disp: 0 };
        // Every pure comparison, with the result in a register it does
        // not read.
        for first in [
            MInst::Cmp { sz: Sz::Q, rn: rr(RDI), rm: rr(RSI) },
            MInst::CmpImm { sz: Sz::L, rn: rr(RDI), imm: 7 },
            MInst::CmpMem { sz: Sz::Q, rn: rr(RSI), mem: mem(RDI) },
            MInst::CmpMemImm { sz: Sz::B, mem: mem(RDI), imm: 1 },
            MInst::Test { sz: Sz::Q, rn: rr(RDI), rm: rr(RDI) },
            MInst::TestImm { sz: Sz::L, rn: rr(RSI), imm: 8 },
            MInst::TestMem { sz: Sz::Q, rn: rr(RSI), mem: mem(RDI) },
            MInst::TestMemImm { sz: Sz::B, mem: mem(RDI), imm: 1 },
            MInst::FCmp { sz: FSz::D, rn: rr(PReg(16)), rm: rr(PReg(17)) },
            MInst::VTest { op: sse::PTEST, wide: false, rn: rr(PReg(16)), rm: rr(PReg(17)) },
            MInst::Alu { op: AluOp::Sub, sz: Sz::Q, flags: true, rd: rr(RDI), rn: rr(RDI), rm: rr(RSI) },
            MInst::AluImm { op: AluOp::Add, sz: Sz::Q, flags: true, rd: rr(RDI), rn: rr(RDI), imm: 2 },
        ] {
            assert!(is_full_flag_setter(first), "{first:?}");
            assert_eq!(setcc_zero_first(first, set(Cc::B, RAX), false, &infos), Some(0), "{first:?}");
            assert_eq!(setcc_zero_first(first, set(Cc::B, RAX), true, &infos), Some(0), "{first:?}");
            assert_eq!(setcc_zero_first(first, set(Cc::FEq, RDX), false, &infos), Some(2), "{first:?}");
            // Not before another instruction than the `setcc`.
            assert_eq!(setcc_zero_first(first, MInst::Mov { rd: rr(RAX), rm: rr(RDX) }, false, &infos), None);
        }
        // Single-instruction hardware predicates match Lean `Fin 16`; compound float predicates are rejected by W27.3.
        for cc in [
            Cc::O, Cc::No, Cc::B, Cc::Ae, Cc::E, Cc::Ne, Cc::Be, Cc::A,
            Cc::S, Cc::Ns, Cc::P, Cc::Np, Cc::L, Cc::Ge, Cc::Le, Cc::G,
        ] {
            assert!(is_single_hw_cc(cc), "{cc:?}");
        }
        assert!(!is_single_hw_cc(Cc::FEq));
        assert!(!is_single_hw_cc(Cc::FNe));
        // Pre-existing adjacent `Bt`/`BtImm` only when `!flags_after_next` and `Cc::B | Cc::Ae`,
        // while W27.3 `is_full_flag_setter` strictly rejects `Bt`/`BtImm`.
        for bt in [
            MInst::Bt { sz: Sz::Q, rn: rr(RDI), rm: rr(RSI) },
            MInst::BtImm { rn: rr(RDI), bit: 9 },
        ] {
            assert!(!is_full_flag_setter(bt), "{bt:?}");
            assert_eq!(setcc_zero_first(bt, set(Cc::B, RAX), false, &infos), Some(0), "{bt:?}");
            assert_eq!(setcc_zero_first(bt, set(Cc::Ae, RAX), false, &infos), Some(0), "{bt:?}");
            assert_eq!(setcc_zero_first(bt, set(Cc::B, RAX), true, &infos), None, "{bt:?} live flags");
            assert_eq!(setcc_zero_first(bt, set(Cc::E, RAX), false, &infos), None, "{bt:?} non-CF cc");
            assert_eq!(setcc_zero_first(bt, set(Cc::B, RDI), false, &infos), None, "{bt:?} reads rd");
        }
        // The comparison reads or writes `rd`: as an operand, destination, base, or index.
        for first in [
            MInst::Cmp { sz: Sz::Q, rn: rr(RAX), rm: rr(RSI) },
            MInst::Cmp { sz: Sz::Q, rn: rr(RSI), rm: rr(RAX) },
            MInst::CmpImm { sz: Sz::L, rn: rr(RAX), imm: 7 },
            MInst::Test { sz: Sz::Q, rn: rr(RAX), rm: rr(RAX) },
            MInst::CmpMem { sz: Sz::Q, rn: rr(RSI), mem: mem(RAX) },
            MInst::CmpMemImm { sz: Sz::B, mem: index, imm: 1 },
            MInst::TestMemImm { sz: Sz::B, mem: mem(RAX), imm: 1 },
            MInst::Alu { op: AluOp::Sub, sz: Sz::Q, flags: true, rd: rr(RAX), rn: rr(RDI), rm: rr(RSI) },
        ] {
            assert_eq!(setcc_zero_first(first, set(Cc::E, RAX), false, &infos), None, "{first:?}");
        }
        // Instructions that read incoming flags (`Adc`/`Sbb`), don't guarantee all flags
        // (`flags: false`, `Imul`, `Add/Sub ±1` which may encode as non-CF `inc`/`dec`), or don't set flags.
        for first in [
            MInst::Alu { op: AluOp::Adc, sz: Sz::Q, flags: true, rd: rr(RDI), rn: rr(RDI), rm: rr(RSI) },
            MInst::Alu { op: AluOp::Sbb, sz: Sz::Q, flags: true, rd: rr(RDI), rn: rr(RDI), rm: rr(RSI) },
            MInst::AluImm { op: AluOp::Adc, sz: Sz::Q, flags: true, rd: rr(RDI), rn: rr(RDI), imm: 0 },
            MInst::AluImm { op: AluOp::Sbb, sz: Sz::Q, flags: true, rd: rr(RDI), rn: rr(RDI), imm: 0 },
            MInst::AluImm { op: AluOp::Add, sz: Sz::Q, flags: true, rd: rr(RDI), rn: rr(RDI), imm: 1 },
            MInst::AluImm { op: AluOp::Add, sz: Sz::L, flags: true, rd: rr(RDI), rn: rr(RDI), imm: -1 },
            MInst::AluImm { op: AluOp::Sub, sz: Sz::Q, flags: true, rd: rr(RDI), rn: rr(RDI), imm: 1 },
            MInst::AluImm { op: AluOp::Sub, sz: Sz::L, flags: true, rd: rr(RDI), rn: rr(RDI), imm: -1 },
            MInst::AluMemImm { sz: Sz::Q, op: AluOp::Add, mem: mem(RDI), imm: 1, locked: false },
            MInst::Alu { op: AluOp::Imul, sz: Sz::Q, flags: true, rd: rr(RDI), rn: rr(RDI), rm: rr(RSI) },
            MInst::Alu { op: AluOp::Sub, sz: Sz::Q, flags: false, rd: rr(RDI), rn: rr(RDI), rm: rr(RSI) },
            MInst::Load { op: LoadOp::Q64, rd: rr(RDI), mem: mem(RSI) },
            set(Cc::A, RCX),
            MInst::CallInd { rn: rr(RDI), info: 0 },
        ] {
            assert_eq!(setcc_zero_first(first, set(Cc::B, RAX), false, &infos), None, "{first:?}");
            assert!(!is_full_flag_setter(first), "{first:?}");
        }
    }

    #[test]
    fn threading_resolves_long_chains_and_keeps_a_loop_target() {
        let mut jumps: Vec<_> = (1..=200).collect();
        jumps[199] = NONE;
        let mut targets = vec![NONE; jumps.len()];
        resolve_jump_chains(&jumps, &mut targets);
        assert!(targets.iter().all(|&t| t == 199));
        jumps[199] = 175;
        resolve_jump_chains(&jumps, &mut targets);
        let loop_head = targets[0];
        assert!(loop_head >= 175 && targets.iter().all(|&t| t == loop_head));
    }

    #[test]
    fn align_loops_handles_many_loops_and_reports_applied_alignment() {
        // 8,000 sequential tight loops: must stay O(N log P), align every header
        // to 32B, and resolve all Rel8 backedges cleanly.
        const N: usize = 8_000;
        let mut lc = LowerCtx::default();
        let mut ec = EmitCtx::default();
        lc.loop_parent = vec![NONE; N];
        lc.loop_of = (0..N as u32).collect();
        ec.forward = (0..N as u32).collect();
        ec.loop_header_of = (0..N as u32).collect();
        ec.label_off = Vec::with_capacity(N);
        // 3-byte prologue so loop 0 starts unaligned.
        ec.code.extend_from_slice(&[0x31, 0xc0, 0x90]);
        for i in 0..N as u32 {
            let hdr = ec.code.len() as u32;
            ec.label_off.push(hdr);
            // 10 bytes of body + 2-byte `jne hdr` (12B loop <= 32B -> want 32).
            ec.code.extend_from_slice(&[0x48, 0xff, 0xc0, 0x48, 0xff, 0xc0, 0x48, 0x39, 0xf8, 0x75, 0x00]);
            let at = ec.code.len() as u32 - 1;
            ec.fixups.push(Fixup { at, label: i, target: NONE, jt_base: NONE, ord: NONE, src_block: i, kind: FixKind::Rel8, fuse_len: 0 });
        }
        let align = align_loops(&lc, &mut ec, &mut [], 0);
        assert_eq!(align, 32);
        resolve(&mut ec).unwrap();
        for &off in &ec.label_off {
            assert_eq!(off % 32, 0, "loop header at {off} not 32B-aligned");
        }

        // Downgrade 32B -> 16B and skip (0) when a spanning Rel8 branch lacks slack.
        let run_case = |hdr_off: u32, span_after_hdr: u32| -> (u32, u32) {
            let mut lc = LowerCtx::default();
            let mut ec = EmitCtx::default();
            lc.loop_parent = vec![NONE];
            lc.loop_of = vec![0];
            ec.forward = vec![0, 1];
            ec.loop_header_of = vec![0, NONE];
            // Forward Rel8 branch at byte 0..2 jumping over the loop header at `hdr_off` to `end_lbl`.
            let end_off = hdr_off + span_after_hdr;
            ec.code.resize(end_off as usize + 1, 0xcc);
            ec.code[0] = 0x74; // je rel8
            ec.code[1] = 0x00;
            ec.code[hdr_off as usize + 8] = 0x75; // jne rel8 backedge
            ec.code[hdr_off as usize + 9] = 0x00;
            ec.label_off = vec![hdr_off, end_off];
            ec.fixups.push(Fixup { at: 1, label: 1, target: NONE, jt_base: NONE, ord: NONE, src_block: NONE, kind: FixKind::Rel8, fuse_len: 0 });
            ec.fixups.push(Fixup { at: hdr_off + 9, label: 0, target: NONE, jt_base: NONE, ord: NONE, src_block: 0, kind: FixKind::Rel8, fuse_len: 0 });
            let a = align_loops(&lc, &mut ec, &mut [], 0);
            resolve(&mut ec).unwrap();
            (a, ec.label_off[0])
        };
        // Header at 10 (needs +22 for 32B, +6 for 16B). `orig_disp = 118` -> slack = 9:
        // 32B (+22) fails, downgrades to 16B (+6) -> succeeds, returns 16!
        assert_eq!(run_case(10, 110), (16, 16));
        // Header at 10 (needs +22 for 32B, +6 for 16B). `orig_disp = 124` -> slack = 3:
        // both 32B and 16B fail -> skipped, returns 0!
        assert_eq!(run_case(10, 116), (0, 10));
    }

    #[test]
    fn thread_jumps_retargets_chains_and_exposes_loop_header() {
        // Layout:
        //   0: je L1 (0F 84 rel32, 6B)
        //   6: jmp L1 (E9 rel32, 5B)
        //  11: L_hdr: nop (1B); jmp L1 (E9 rel32, 5B)   [backedge via trampoline]
        //  17: L1: jmp L2 (EB rel8, 2B)
        //  19: L2: jmp L_hdr (E9 rel32, 5B)
        let mut lc = LowerCtx::default();
        let mut ec = EmitCtx::default();
        lc.loop_parent = vec![NONE];
        lc.loop_of = vec![0];
        // Labels: 0 = entry, 1 = L_hdr, 2 = L1, 3 = L2.
        ec.forward = vec![0, 1, 2, 3];
        ec.loop_header_of = vec![NONE, 0, NONE, NONE];
        ec.label_off = vec![0, 11, 17, 19];
        ec.code = vec![
            0x0F, 0x84, 0, 0, 0, 0, // 0: je L1
            0xE9, 0, 0, 0, 0, // 6: jmp L1
            0x90, 0xE9, 0, 0, 0, 0, // 11: L_hdr: nop; jmp L1
            0xEB, 0, // 17: L1: jmp L2
            0xE9, 0, 0, 0, 0, // 19: L2: jmp L_hdr
        ];
        ec.fixups = vec![
            Fixup { at: 2, label: 2, target: NONE, jt_base: NONE, ord: 0, src_block: NONE, kind: FixKind::Jcc32, fuse_len: 0 },
            Fixup { at: 7, label: 2, target: NONE, jt_base: NONE, ord: 1, src_block: NONE, kind: FixKind::Jmp32, fuse_len: 0 },
            Fixup { at: 13, label: 2, target: NONE, jt_base: NONE, ord: 2, src_block: 0, kind: FixKind::Jmp32, fuse_len: 0 },
            Fixup { at: 18, label: 3, target: NONE, jt_base: NONE, ord: 3, src_block: NONE, kind: FixKind::Rel8, fuse_len: 0 },
            Fixup { at: 20, label: 1, target: NONE, jt_base: NONE, ord: 4, src_block: NONE, kind: FixKind::Jmp32, fuse_len: 0 },
        ];
        assert!(thread_jumps(&mut ec));
        // Every branch to L1 now targets L_hdr (label 1) directly.
        assert_eq!(ec.fixups[0].label, 1);
        assert_eq!(ec.fixups[1].label, 1);
        assert_eq!(ec.fixups[2].label, 1);
        assert_eq!(ec.fixups[3].label, 1);
        // Relaxation + loop alignment now see the real loop backedge to L_hdr.
        relax(&mut ec, &mut []);
        let align = align_loops(&lc, &mut ec, &mut [], 0);
        assert!(align >= 16, "expected L_hdr to be aligned, got {align}");
        resolve(&mut ec).unwrap();
        assert_eq!(ec.label_off[1] % align, 0);
    }

    #[test]
    fn align_loops_pgo_gates_cold_loops_and_aligns_hot_loops() {
        let run = |entry_cnt: Option<u64>, loop_cnt: u64, skip: bool| -> u32 {
            let mut lc = LowerCtx::default();
            lc.loop_parent = vec![NONE];
            lc.loop_of = vec![0];
            lc.pgo_entry_count = entry_cnt;
            lc.skip_fetch_padding = skip;
            if entry_cnt.is_some() {
                lc.loop_pgo = vec![loop_cnt];
            }
            let mut ec = EmitCtx {
                forward: vec![0, 1],
                loop_header_of: vec![NONE, 0],
                label_off: vec![0, 5],
                code: vec![0x90; 16],
                fixups: vec![Fixup {
                    at: 10,
                    label: 1,
                    target: NONE,
                    jt_base: NONE,
                    ord: 0,
                    src_block: 0,
                    kind: FixKind::Rel8,
                    fuse_len: 0,
                }],
                ..Default::default()
            };
            align_loops(&lc, &mut ec, &mut [], 0)
        };
        assert_eq!(run(Some(0), 0, false), 0);
        assert_eq!(run(Some(100), 0, false), 0);
        assert_eq!(run(Some(100), 1, false), 0);
        assert!(run(Some(100), 1000, false) >= 16);
        assert_eq!(run(None, 0, true), 0);
        assert_eq!(run(Some(100), 1000, true), 0);
    }

    #[test]
    fn align_loops_gives_loops_with_calls_sixteen_bytes() {
        // A 13-byte loop at offset 3 (`call; inc; cmp; jne`): 32-byte
        // aligned as a tight loop, 16-byte aligned once the call counts.
        let run = |call_at: Option<u32>| -> (u32, u32) {
            let mut lc = LowerCtx::default();
            let mut ec = EmitCtx::default();
            lc.loop_parent = vec![NONE];
            lc.loop_of = vec![0];
            ec.forward = vec![0];
            ec.loop_header_of = vec![0];
            ec.label_off = vec![3];
            ec.code = vec![0x31, 0xc0, 0x90, 0xe8, 0, 0, 0, 0, 0x48, 0xff, 0xc0, 0x48, 0x39, 0xf8, 0x75, 0x00];
            ec.fixups.push(Fixup { at: 15, label: 0, target: NONE, jt_base: NONE, ord: NONE, src_block: 0, kind: FixKind::Rel8, fuse_len: 0 });
            ec.call_offs = call_at.into_iter().collect();
            let align = align_loops(&lc, &mut ec, &mut [], 0);
            resolve(&mut ec).unwrap();
            if let Some(&at) = ec.call_offs.first() {
                assert_eq!(at, ec.label_off[0], "the call moves with the loop");
            }
            (align, ec.label_off[0])
        };
        assert_eq!(run(None), (32, 32));
        assert_eq!(run(Some(3)), (16, 16));
    }

    #[test]
    fn fold_trivial_jumps_removes_fallthrough_and_inverts_hop() {
        // 0: je L_after (74 rel8, 2B)
        // 2: jmp L_end  (EB rel8, 2B)   <- private hop: folds with je -> jne L_end
        // 4: L_after: jmp L_next (EB rel8, 2B) <- fallthrough jump: removed
        // 6: L_next: nop (1B)
        // 7: L_end: ret (1B)
        let mut ec = EmitCtx {
            forward: vec![0, 1, 2, 3],
            label_off: vec![0, 4, 6, 7],
            code: vec![
                0x74, 0, // 0: je L_after (4)
                0xEB, 0, // 2: jmp L_end (7)
                0xEB, 0, // 4: L_after: jmp L_next (6)
                0x90, // 6: L_next: nop
                0xC3, // 7: L_end: ret
            ],
            fixups: vec![
                Fixup { at: 1, label: 1, target: NONE, jt_base: NONE, ord: NONE, src_block: NONE, kind: FixKind::Rel8, fuse_len: 0 },
                Fixup { at: 3, label: 3, target: NONE, jt_base: NONE, ord: NONE, src_block: NONE, kind: FixKind::Rel8, fuse_len: 0 },
                Fixup { at: 5, label: 2, target: NONE, jt_base: NONE, ord: NONE, src_block: NONE, kind: FixKind::Rel8, fuse_len: 0 },
            ],
            ..Default::default()
        };
        let removed = fold_trivial_jumps(&mut ec, &mut [], 0, None, false);
        assert_eq!(removed, 4);
        resolve(&mut ec).unwrap();
        // Remaining: `jne +1 (L_end); nop; ret` => 4 bytes total.
        assert_eq!(ec.code, vec![0x75, 0x01, 0x90, 0xC3]);
    }

    /// `je L_c; L_b: jmp L_d; L_c: nop; L_d: ret` where `L_b` is a block
    /// label that no fixup enters (`wave26_jump_fold_and_spill_fwd.lean` §1).
    fn orphan_hop_ctx() -> EmitCtx {
        EmitCtx {
            forward: vec![0, 1, 2, 3],
            label_off: vec![0, 2, 4, 5],
            label_falls_in: vec![false; 4],
            code: vec![
                0x74, 0, // 0: L_a: je L_c (4)
                0xEB, 0, // 2: L_b: jmp L_d (5)
                0x90, // 4: L_c: nop
                0xC3, // 5: L_d: ret
            ],
            fixups: vec![
                Fixup { at: 1, label: 2, target: NONE, jt_base: NONE, ord: NONE, src_block: NONE, kind: FixKind::Rel8, fuse_len: 0 },
                Fixup { at: 3, label: 3, target: NONE, jt_base: NONE, ord: NONE, src_block: NONE, kind: FixKind::Rel8, fuse_len: 0 },
            ],
            ..Default::default()
        }
    }

    #[test]
    fn fold_trivial_jumps_exact_pins_fold_unreferenced_block_label() {
        // The conservative test keeps the hop: `L_b` is a block label.
        let mut ec = orphan_hop_ctx();
        assert_eq!(fold_trivial_jumps(&mut ec, &mut [], 0, None, false), 0);
        // With exact pins nothing enters `L_b` but the fallthrough from `je`.
        let mut ec = orphan_hop_ctx();
        assert_eq!(fold_trivial_jumps(&mut ec, &mut [], 0, Some(&[]), false), 2);
        resolve(&mut ec).unwrap();
        assert_eq!(ec.code, vec![0x75, 0x01, 0x90, 0xC3], "jne L_d; nop; ret");
        assert!(ec.label_falls_in[2], "L_c is now entered by fallthrough");
    }

    #[test]
    fn fold_trivial_jumps_exact_pins_keep_pinned_or_cfi_hop() {
        // A jump-table entry / landing pad at `L_b` pins it.
        let mut ec = orphan_hop_ctx();
        assert_eq!(fold_trivial_jumps(&mut ec, &mut [], 0, Some(&[2]), false), 0);
        // A CFI row at `L_b` keeps it too.
        let mut ec = orphan_hop_ctx();
        ec.cfi_rows.push((2, CfiRow::CfaOffset(8)));
        assert_eq!(fold_trivial_jumps(&mut ec, &mut [], 0, Some(&[]), false), 0);
        // A second fixup entering `L_b` keeps it.
        let mut ec = orphan_hop_ctx();
        ec.code.extend_from_slice(&[0xEB, 0]);
        ec.fixups.push(Fixup { at: 7, label: 1, target: NONE, jt_base: NONE, ord: NONE, src_block: NONE, kind: FixKind::Rel8, fuse_len: 0 });
        assert_eq!(fold_trivial_jumps(&mut ec, &mut [], 0, Some(&[]), false), 0);
    }

    #[test]
    fn fold_trivial_jumps_conditional_tail_call() {
        // `lock dec [rax]; jne L; jmp sym; L: ret` drop-glue shape, both jcc widths.
        let tail = |long: bool| {
            let mut code = if long { vec![0x0F, 0x85, 0, 0, 0, 0] } else { vec![0x75, 0] };
            let j = code.len() as u32;
            code.extend_from_slice(&[0xE9, 0, 0, 0, 0, 0xC3]);
            EmitCtx {
                forward: vec![0, 1, 2],
                label_off: vec![0, j, j + 5],
                label_falls_in: vec![false; 3],
                code,
                fixups: vec![Fixup {
                    at: if long { 2 } else { 1 },
                    label: 2,
                    target: NONE,
                    jt_base: NONE,
                    ord: NONE,
                    src_block: NONE,
                    kind: if long { FixKind::Jcc32 } else { FixKind::Rel8 },
                    fuse_len: 0,
                }],
                relocs: vec![Reloc {
                    offset: j + 1,
                    kind: RelocKind::X86CallPc32,
                    target: RelocTarget::LibCall(forge_codegen::LibCall::TlsGetAddr),
                    addend: 0,
                }],
                ..Default::default()
            }
        };
        for long in [false, true] {
            // Off (Mach-O / Win64 / conservative pins): unchanged.
            let mut ec = tail(long);
            assert_eq!(fold_trivial_jumps(&mut ec, &mut [], 0, Some(&[]), false), 0);
            let mut ec = tail(long);
            assert_eq!(fold_trivial_jumps(&mut ec, &mut [], 0, None, true), 0);
            // On: `je sym; ret`, the PLT32 field now the `jcc`'s.
            let mut ec = tail(long);
            assert_eq!(fold_trivial_jumps(&mut ec, &mut [], 0, Some(&[]), true), if long { 5 } else { 1 });
            resolve(&mut ec).unwrap();
            assert_eq!(ec.code, vec![0x0F, 0x84, 0, 0, 0, 0, 0xC3], "je rel32 sym; ret (long={long})");
            assert_eq!(ec.relocs[0].offset, 2);
            assert!(ec.fixups.is_empty());
            assert!(ec.label_falls_in[2], "the `ret` block is now entered by fallthrough");
            // A pinned tail block (e.g. a jump-table entry) is kept.
            let mut ec = tail(long);
            let j = ec.label_off[1];
            assert_eq!(fold_trivial_jumps(&mut ec, &mut [], 0, Some(&[j]), true), 0);
            // Line rows: the deleted call's row never lands on the `ret` path
            // when the `ret` has its own row; without one, the last row keeps
            // describing the `ret` as it did before.
            let mut ec = tail(long);
            ec.lines = vec![(0, 1), (j, 2), (j + 5, 3)];
            fold_trivial_jumps(&mut ec, &mut [], 0, Some(&[]), true);
            assert_eq!(ec.lines, vec![(0, 1), (6, 3)], "long={long}");
            let mut ec = tail(long);
            ec.lines = vec![(0, 1), (j, 2)];
            fold_trivial_jumps(&mut ec, &mut [], 0, Some(&[]), true);
            assert_eq!(ec.lines, vec![(0, 1), (6, 2)], "long={long}");
        }
    }

    #[test]
    fn fold_trivial_jumps_widens_short_jcc_over_far_jmp() {
        // 0: je L_c (74 rel8)          2: L_b: jmp L_far (E9 rel32)
        // 7: L_c: 200 x nop             207: L_far: ret
        let mut code = vec![0x74, 0, 0xE9, 0, 0, 0, 0];
        code.extend(std::iter::repeat_n(0x90, 200));
        code.push(0xC3);
        let mut ec = EmitCtx {
            forward: vec![0, 1, 2, 3],
            label_off: vec![0, 2, 7, 207],
            label_falls_in: vec![false; 4],
            code,
            fixups: vec![
                Fixup { at: 1, label: 2, target: NONE, jt_base: NONE, ord: NONE, src_block: NONE, kind: FixKind::Rel8, fuse_len: 0 },
                Fixup { at: 3, label: 3, target: NONE, jt_base: NONE, ord: NONE, src_block: NONE, kind: FixKind::Jmp32, fuse_len: 0 },
            ],
            lines: vec![(0, 1), (2, 2), (7, 3)],
            ..Default::default()
        };
        // Conservative pins never widen.
        let mut ec0 = EmitCtx { code: ec.code.clone(), fixups: ec.fixups.clone(), label_off: ec.label_off.clone(), forward: ec.forward.clone(), label_falls_in: vec![false; 4], ..Default::default() };
        assert_eq!(fold_trivial_jumps(&mut ec0, &mut [], 0, None, false), 0);
        assert_eq!(fold_trivial_jumps(&mut ec, &mut [], 0, Some(&[]), false), 1);
        resolve(&mut ec).unwrap();
        // jne rel32 to L_far: 206 - (0 + 6) = 200.
        assert_eq!(&ec.code[..6], &[0x0F, 0x85, 200, 0, 0, 0]);
        assert_eq!(ec.code.len(), 207);
        assert_eq!(ec.code[206], 0xC3);
        assert_eq!(ec.label_off, vec![0, 6, 6, 206]);
        // The deleted `jmp`'s line doesn't land on `L_c`, which has its own row.
        assert_eq!(ec.lines, vec![(0, 1), (6, 3)]);
        assert!(ec.label_falls_in[2]);
    }

    #[test]
    fn resolve_refuses_rel32_out_of_reach() {
        let mut ec = EmitCtx {
            code: vec![0xE9, 0, 0, 0, 0],
            fixups: vec![Fixup { at: 1, label: NONE, target: 0x9000_0000, jt_base: NONE, ord: NONE, src_block: NONE, kind: FixKind::Jmp32, fuse_len: 0 }],
            ..Default::default()
        };
        assert!(resolve(&mut ec).is_err(), "a displacement outside i32 must not wrap");
        ec.fixups[0].target = 0x7FFF_0000;
        resolve(&mut ec).unwrap();
    }

    #[test]
    fn add_imm_and_stack_addr_remat_emit_lea_preserving_flags() {
        use forge_codegen::PRegSet;
        // Tiny register env: 2 caller-saved (RDI, RSI) and 2 callee-saved (RBX, R12).
        // `base` and `other` fill both callee-saved regs across the call;
        // `sa` (StackAddr) and `derived` (AluImm Add +24) spill and rematerialize
        // with 0 spill slots, using LEA (0x8D) rather than ADD so RFLAGS is preserved.
        let env = RegEnv {
            allocatable: [vec![RDI, RSI, RBX, R12], vec![xmm(0)]],
            callee_saved: PRegSet::EMPTY.with(RBX).with(R12),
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
        let call_clob = PRegSet::EMPTY.with(RDI).with(RSI);
        let ci = lc.call_infos.len() as u32;
        lc.call_infos.push(CallInfo { uses: PRegSet::EMPTY, defs: PRegSet::EMPTY, clobbers: call_clob, vararg_xmm: None, nounwind: true, keeps_ymm: false, returns_ymm: false, got: false });
        let ret_ci = lc.call_infos.len() as u32;
        lc.call_infos.push(CallInfo {
            uses: PRegSet::EMPTY.with(RDI),
            defs: PRegSet::EMPTY,
            clobbers: PRegSet::EMPTY,
            vararg_xmm: None,
            nounwind: true,
            keeps_ymm: false,
            returns_ymm: false,
            got: false,
        });
        lc.insts = vec![
            MInst::Mov { rd: base, rm: Reg::preg(RDI) },
            MInst::Mov { rd: other, rm: Reg::preg(RSI) },
            MInst::StackAddr { rd: sa, slot: 0, off: 8 },
            MInst::AluImm { op: AluOp::Add, sz: Sz::Q, flags: false, rd: derived, rn: base, imm: 24 },
            MInst::Call { target: RelocTarget::Func(forge_ir::FuncId(0)), info: ci },
            // Compare sets RFLAGS before using `derived`; rematerialization of
            // `derived` must emit LEA (0x8D), never ADD, to keep RFLAGS intact.
            MInst::CmpImm { sz: Sz::Q, rn: other, imm: 0 },
            MInst::Cmov { sz: Sz::Q, cc: Cc::Ne, rd: sum1, rn: derived, rm: base },
            MInst::Alu { op: AluOp::Add, sz: Sz::Q, flags: false, rd: sum2, rn: sum1, rm: sa },
            MInst::Mov { rd: Reg::preg(RDI), rm: sum2 },
            MInst::Ret { info: ret_ci },
        ];
        lc.mblocks.push(crate::lower::MBlock {
            id: 0,
            cold: false,
            sunk: false,
            ir_block: NONE,
            shared_tail: false,
            start: 0,
            end: lc.insts.len() as u32,
            params: (0, 0),
            args: (0, 0),
        });
        lc.num_mblock_ids = 1;
        lc.emit_seq = vec![0];
        lc.has_calls = true;
        let mut f = Function::new("remat_x86", forge_ir::Signature::new(&[forge_ir::Type::I64, forge_ir::Type::I64], &[forge_ir::Type::I64]));
        f.create_stack_slot(32, 8);
        let decls = forge_ir::ModuleDecls::default();
        let mut ec = EmitCtx::default();
        let compiled = finish(&mut lc, &mut ec, &env, &f, &decls, false).unwrap();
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
        // Verify the emitted code contains exactly ONE LEA (0x8D) with disp8=24
        // (the rematerialization after the call) and the dead original AddImm
        // definition before the call was elided.
        assert!(
            ec.ra_out.dead_remat_defs.iter().any(|&(v, _)| v == derived.as_vreg().unwrap().0),
            "expected dead_remat_defs to contain `derived`: {:?}",
            ec.ra_out.dead_remat_defs
        );
        assert!(elided_copy(&lc.insts[3]), "dead AddImm def must be elided: {:?}", lc.insts[3]);
        let lea_24_count = compiled.code.windows(3).filter(|w| w[0] == 0x8d && w[2] == 24).count()
            + compiled.code.windows(4).filter(|w| w[0] == 0x8d && w[2] == 0x24 && w[3] == 24).count();
        assert_eq!(lea_24_count, 1, "expected exactly 1 LEA +24 (no dead original def) in {:02x?}", compiled.code);
        // Verify no `add r64, 24` (0x83 /0 0x18) was emitted anywhere.
        let has_add_imm_24 = compiled.code.windows(3).any(|w| w[0] == 0x83 && (w[1] & 0xf8) == 0xc0 && w[2] == 24);
        assert!(!has_add_imm_24, "must use LEA, not ADD, and elide dead def: {:02x?}", compiled.code);
    }

    #[test]
    fn shl_remat_emits_lea_preserving_flags() {
        use forge_codegen::PRegSet;
        // `scaled = base << amt` is live across the call with both callee-saved
        // regs taken, so it is rematerialized from `base` between the compare and
        // the `cmov`: it must be a LEA, never a flag-clobbering SHL.
        for amt in [1, 3] {
            let env = RegEnv {
                allocatable: [vec![RDI, RSI, RBX, R12], vec![xmm(0)]],
                callee_saved: PRegSet::EMPTY.with(RBX).with(R12),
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
            let scaled = mk_vreg(&mut lc);
            let sum1 = mk_vreg(&mut lc);
            let ci = lc.call_infos.len() as u32;
            let clobbers = PRegSet::EMPTY.with(RDI).with(RSI);
            lc.call_infos.push(CallInfo { uses: PRegSet::EMPTY, defs: PRegSet::EMPTY, clobbers, vararg_xmm: None, nounwind: true, keeps_ymm: false, returns_ymm: false, got: false });
            let ret_ci = lc.call_infos.len() as u32;
            let uses = PRegSet::EMPTY.with(RDI);
            lc.call_infos.push(CallInfo { uses, defs: PRegSet::EMPTY, clobbers: PRegSet::EMPTY, vararg_xmm: None, nounwind: true, keeps_ymm: false, returns_ymm: false, got: false });
            lc.insts = vec![
                MInst::Mov { rd: base, rm: Reg::preg(RDI) },
                MInst::Mov { rd: other, rm: Reg::preg(RSI) },
                MInst::ShiftImm { op: ShOp::Shl, sz: Sz::Q, rd: scaled, rn: base, amt },
                MInst::Call { target: RelocTarget::Func(forge_ir::FuncId(0)), info: ci },
                MInst::CmpImm { sz: Sz::Q, rn: other, imm: 0 },
                MInst::Cmov { sz: Sz::Q, cc: Cc::Ne, rd: sum1, rn: scaled, rm: base },
                MInst::Mov { rd: Reg::preg(RDI), rm: sum1 },
                MInst::Ret { info: ret_ci },
            ];
            lc.mblocks.push(crate::lower::MBlock {
                id: 0,
                cold: false,
                sunk: false,
                ir_block: NONE,
                shared_tail: false,
                start: 0,
                end: lc.insts.len() as u32,
                params: (0, 0),
                args: (0, 0),
            });
            lc.num_mblock_ids = 1;
            lc.emit_seq = vec![0];
            lc.has_calls = true;
            let f = Function::new("shl_remat", forge_ir::Signature::new(&[forge_ir::Type::I64, forge_ir::Type::I64], &[forge_ir::Type::I64]));
            let decls = forge_ir::ModuleDecls::default();
            let mut ec = EmitCtx::default();
            let compiled = finish(&mut lc, &mut ec, &env, &f, &decls, false).unwrap();
            assert!(
                ec.ra_out.edits.iter().any(|e| matches!(e.from, Loc::RematBase(v, _) if v == scaled.as_vreg().unwrap().0)),
                "expected a Loc::RematBase edit of the shift: {:?}",
                ec.ra_out.edits
            );
            assert!(elided_copy(&lc.insts[2]), "dead shift def must be elided: {:?}", lc.insts[2]);
            let code = &compiled.code;
            let shl = code.windows(2).any(|w| matches!(w[0], 0xC1 | 0xD1) && w[1] & 0xF8 == 0xE0);
            assert!(!shl, "amt {amt}: remat of a shift must not emit SHL: {code:02x?}");
            let lea_sib = code.windows(2).any(|w| w[0] == 0x8D && w[1] & 0x07 == 0x04);
            assert!(lea_sib, "amt {amt}: expected an indexed LEA: {code:02x?}");
        }
    }

    #[test]
    fn dead_remat_def_preserves_live_flags_for_setcc() {
        use forge_codegen::PRegSet;
        let env = RegEnv {
            allocatable: [vec![RDI, RSI, RBX, R12], vec![xmm(0)]],
            callee_saved: PRegSet::EMPTY.with(RBX).with(R12),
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
        let z = mk_vreg(&mut lc);
        let sum3 = mk_vreg(&mut lc);
        let call_clob = PRegSet::EMPTY.with(RDI).with(RSI);
        let ci = lc.call_infos.len() as u32;
        lc.call_infos.push(CallInfo {
            uses: PRegSet::EMPTY,
            defs: PRegSet::EMPTY,
            clobbers: call_clob,
            vararg_xmm: None,
            nounwind: true,
            keeps_ymm: false,
            returns_ymm: false,
            got: false,
        });
        let ret_ci = lc.call_infos.len() as u32;
        lc.call_infos.push(CallInfo {
            uses: PRegSet::EMPTY.with(RDI),
            defs: PRegSet::EMPTY,
            clobbers: PRegSet::EMPTY,
            vararg_xmm: None,
            nounwind: true,
            keeps_ymm: false,
            returns_ymm: false,
            got: false,
        });
        lc.insts = vec![
            MInst::Mov { rd: base, rm: Reg::preg(RDI) },
            MInst::Mov { rd: other, rm: Reg::preg(RSI) },
            MInst::StackAddr { rd: sa, slot: 0, off: 8 },
            MInst::AluImm { op: AluOp::Add, sz: Sz::Q, flags: false, rd: derived, rn: base, imm: 24 },
            // `machine_dce` drops this TEST because the preceding ADD already sets ZF.
            MInst::Test { sz: Sz::Q, rn: derived, rm: derived },
            MInst::Setcc { cc: Cc::E, rd: z },
            MInst::Alu { op: AluOp::Add, sz: Sz::Q, flags: false, rd: sum3, rn: other, rm: z },
            MInst::Call { target: RelocTarget::Func(forge_ir::FuncId(0)), info: ci },
            MInst::CmpImm { sz: Sz::Q, rn: sum3, imm: 0 },
            MInst::Cmov { sz: Sz::Q, cc: Cc::Ne, rd: sum1, rn: derived, rm: base },
            MInst::Alu { op: AluOp::Add, sz: Sz::Q, flags: false, rd: sum2, rn: sum1, rm: sa },
            MInst::Mov { rd: Reg::preg(RDI), rm: sum2 },
            MInst::Ret { info: ret_ci },
        ];
        lc.mblocks.push(crate::lower::MBlock {
            id: 0,
            cold: false,
            sunk: false,
            ir_block: NONE,
            shared_tail: false,
            start: 0,
            end: lc.insts.len() as u32,
            params: (0, 0),
            args: (0, 0),
        });
        lc.num_mblock_ids = 1;
        lc.emit_seq = vec![0];
        lc.has_calls = true;
        let mut f = Function::new(
            "remat_flags",
            forge_ir::Signature::new(&[forge_ir::Type::I64, forge_ir::Type::I64], &[forge_ir::Type::I64]),
        );
        f.create_stack_slot(32, 8);
        let decls = forge_ir::ModuleDecls::default();
        let mut ec = EmitCtx::default();
        let _compiled = finish(&mut lc, &mut ec, &env, &f, &decls, false).unwrap();
        let setcc_at = (0..lc.insts.len()).find(|&i| matches!(lc.insts[i], MInst::Setcc { .. })).unwrap();
        let prev = (0..setcc_at).rev().find(|&i| !elided_copy(&lc.insts[i])).unwrap();
        assert!(
            matches!(lc.insts[prev], MInst::AluImm { op: AluOp::Add, imm: 24, .. }),
            "SETE no longer reads the flags of base+24; preceded by {:?}",
            lc.insts[prev]
        );
    }

    #[test]
    fn disjoint_local_slots_shrink_x86_64_frame() {
        let mut f = Function::new("slot_color_x86", forge_ir::Signature::new(&[], &[forge_ir::Type::I64]));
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
        let env = crate::regs::reg_env();
        let fr = layout_frame(&lc, &mut ec, &env, &f, &decls, true).unwrap();
        assert_eq!(ec.slot_off[0], ec.slot_off[1]);
        assert!(fr.fp);
        assert_eq!(fr.locals, 64);
        // On ELF this leaf has no frame record: rsp moves past the return
        // address to a 16-byte boundary.
        let mut ec = EmitCtx::default();
        let fr = layout_frame(&lc, &mut ec, &env, &f, &decls, false).unwrap();
        assert_eq!(ec.slot_off[0], ec.slot_off[1]);
        assert!(!fr.fp);
        assert_eq!(fr.locals, 72);
    }

    #[test]
    fn huge_stack_slot_places_small_slots_in_rsp_window_and_rejects_unreachable() {
        let mut f = Function::new("huge_stack_x86", forge_ir::Signature::new(&[], &[forge_ir::Type::I8]));
        let huge = f.create_stack_slot(u32::MAX, 1);
        let small = f.create_stack_slot(16, 8);
        let mut ssa = forge_ir::builder::SsaState::default();
        let mut b = forge_ir::builder::FunctionBuilder::new(&mut f, &mut ssa);
        let entry = b.create_block();
        b.switch_to_block(entry);
        let p_huge = b.stack_addr(huge, 0);
        let c = b.iconst(forge_ir::Type::I8, 123);
        b.store(forge_ir::MemFlags::trusted(), c, p_huge, 2);
        let p_small = b.stack_addr(small, 0);
        b.store(forge_ir::MemFlags::trusted(), c, p_small, 0);
        let v = b.load(forge_ir::Type::I8, forge_ir::MemFlags::trusted(), p_huge, 2);
        b.ret(&[v]);

        let lc = LowerCtx::default();
        let mut ec = EmitCtx::default();
        let decls = forge_ir::ModuleDecls::default();
        let env = crate::regs::reg_env();
        let fr = layout_frame(&lc, &mut ec, &env, &f, &decls, false).unwrap();
        // Past a stack-probe page: a frame record, even in an ELF leaf.
        assert!(fr.fp);
        assert!(fr.locals >= 1u64 << 32);
        assert!(ec.slot_off[small.index()] < ec.slot_off[huge.index()]);
        assert!(ec.slot_off[huge.index()] <= X86_FRAME_MAX);

        // Two 4 GiB slots make the second slot's base unreachable from both rsp and rbp.
        let mut f2 = Function::new("too_huge_x86", forge_ir::Signature::new(&[], &[]));
        f2.create_stack_slot(u32::MAX, 1);
        f2.create_stack_slot(u32::MAX, 1);
        let mut ec2 = EmitCtx::default();
        assert!(layout_frame(&lc, &mut ec2, &env, &f2, &decls, false).is_err());
    }

    #[test]
    fn align_loops_avoids_32b_jcc_boundary_crossing_on_16b_loop() {
        // 34-byte loop (> 32B -> normally 16B aligned) whose fused `cmp` (3B at +29)
        // + `jne` (2B at +32) crosses byte +32 when the header is at 0 mod 32,
        // but sits cleanly inside [32, 64) when the header is at 16 mod 32.
        let mut lc = LowerCtx::default();
        let mut ec = EmitCtx::default();
        lc.loop_parent = vec![NONE];
        lc.loop_of = vec![0];
        ec.forward = vec![0];
        ec.loop_header_of = vec![0];
        ec.label_falls_in = vec![false];
        let mut code = vec![0x90u8; 2];
        let hdr = code.len() as u32;
        ec.label_off = vec![hdr];
        code.extend(std::iter::repeat_n(0x90u8, 29));
        code.extend_from_slice(&[0x49, 0x3b, 0x1f]);
        code.extend_from_slice(&[0x75, 0x00]);
        let at = code.len() as u32 - 1;
        ec.code = code;
        ec.fixups.push(Fixup { at, label: 0, target: NONE, jt_base: NONE, ord: NONE, src_block: 0, kind: FixKind::Rel8, fuse_len: 3 });
        let align = align_loops(&lc, &mut ec, &mut [], 0);
        resolve(&mut ec).unwrap();
        assert_eq!(align, 32);
        assert_eq!(ec.label_off[0] % 32, 16, "header should pick clean 16 mod 32 parity");
    }

    #[test]
    fn align_loops_caps_fallthrough_32b_padding_for_nested_loops_only() {
        let run = |nested: bool| -> (u32, u32) {
            let mut lc = LowerCtx::default();
            let mut ec = EmitCtx::default();
            lc.loop_parent = if nested { vec![NONE, 0] } else { vec![NONE, NONE] };
            lc.loop_of = vec![1];
            ec.forward = vec![0];
            ec.loop_header_of = vec![1];
            ec.label_falls_in = vec![true];
            let mut code = vec![0x90u8; 8];
            let hdr = code.len() as u32;
            ec.label_off = vec![hdr];
            code.extend(std::iter::repeat_n(0x90u8, 20));
            code.extend_from_slice(&[0x75, 0x00]);
            let at = code.len() as u32 - 1;
            ec.code = code;
            ec.fixups.push(Fixup { at, label: 0, target: NONE, jt_base: NONE, ord: NONE, src_block: 0, kind: FixKind::Rel8, fuse_len: 0 });
            let align = align_loops(&lc, &mut ec, &mut [], 0);
            resolve(&mut ec).unwrap();
            (align, ec.label_off[0])
        };
        assert_eq!(run(true), (16, 16), "nested fallthrough loop caps padding at 15B");
        assert_eq!(run(false), (32, 32), "top-level loop keeps full 32B alignment");
    }

    #[test]
    fn fast_o0_handles_tied_fixed_regs_calls_and_large_frames() {
        use forge_codegen::TargetIsa;
        let mut src = String::from(
            "decl @helper(i64, i64, i64, i64) -> i64 import\n\
             func @stress_x86(i64, i64, i64, f64, v128) -> i64 export {\n",
        );
        for i in 0..8 {
            src.push_str(&format!("  ss{i} = slot 1024 align 8\n"));
        }
        src.push_str(
            "block0(a: i64, b: i64, c: i64, fx: f64, vx: v128):\n\
               zero = iconst.i64 0\n\
               jump block1(a, b, zero)\n\
             block1(x: i64, y: i64, i: i64):\n\
               lim = iconst.i64 8\n\
               cond = icmp ult i, lim\n\
               brif cond, block2, block3\n\
             block2:\n\
               s1 = ishl x, y\n\
               s2 = sshr s1, c\n\
               s3 = ushr s2, b\n\
               one = iconst.i64 1\n\
               denom = bor y, one\n\
               q = sdiv s3, denom\n\
               rem = srem s3, denom\n\
               prod = imul q, x\n\
               diff = isub prod, rem\n\
               gt = icmp sgt diff, x\n\
               sel = select gt, diff, y\n\
               fa = fadd fx, fx\n\
               fb = fsub fa, fx\n\
               fm = fmin fa, fb\n\
               fi = ftos_sat.i64 fm\n\
               va = viadd.i64x2 vx, vx\n\
               vl = extractlane.i64x2 va, 0\n\
               res = call @helper(sel, fi, vl, c)\n\
               nx = iadd res, x\n\
               ni = iadd i, one\n\
               jump block1(nx, y, ni)\n\
             block3:\n",
        );
        let mut acc = "x".to_string();
        for i in 0..8 {
            src.push_str(&format!(
                "  lifetime_start ss{i}\n\
                   p{i} = stack_addr ss{i}\n\
                   store {acc}, p{i}\n\
                   v{i} = load.i64 p{i}\n\
                   lifetime_end ss{i}\n"
            ));
            acc = format!("v{i}");
        }
        src.push_str(&format!("  return {acc}\n}}\n"));

        let module = forge_ir::parse::parse_module(&src).unwrap();
        forge_ir::verify::verify_module(&module).unwrap();
        let (_, f) = module.defined_funcs().next().unwrap();

        for triple_str in ["x86_64-unknown-linux-gnu", "x86_64-pc-windows-msvc", "x86_64-pc-windows-gnu"] {
            let isa = crate::X64Isa::new(forge_codegen::Triple::parse(triple_str).unwrap());
            let mut fast_ctx = forge_codegen::CodegenContext::new();
            fast_ctx.fast = true;
            let mut full_ctx = forge_codegen::CodegenContext::new();

            let fast_cf = isa.compile_function(&module.decls, f, &mut fast_ctx).unwrap();
            let full_cf = isa.compile_function(&module.decls, f, &mut full_ctx).unwrap();
            assert!(!fast_cf.code.is_empty(), "{triple_str}: empty fast code");
            assert!(!full_cf.code.is_empty(), "{triple_str}: empty full code");

            // Frame layout on >4 KiB sequential slots must still color them into ~1 KiB.
            let mut lc = LowerCtx::default();
            lc.win64 = triple_str.contains("windows");
            lc.msvc = triple_str.contains("msvc");
            lc.fast = true;
            let mut ec_fast = EmitCtx::default();
            let env = if lc.win64 { crate::regs::win64_reg_env() } else { crate::regs::reg_env() };
            let fr_fast = layout_frame(&lc, &mut ec_fast, &env, f, &module.decls, false).unwrap();
            lc.fast = false;
            let mut ec_full = EmitCtx::default();
            let fr_full = layout_frame(&lc, &mut ec_full, &env, f, &module.decls, false).unwrap();
            assert!(
                fr_fast.locals <= 2048,
                "{triple_str}: fast -O0 must still color >4 KiB frames, got {} bytes",
                fr_fast.locals
            );
            assert_eq!(fr_fast.locals, fr_full.locals, "{triple_str}: >4 KiB frame size diverged");

            // Switching the same context back to fast=false must match a fresh full compile.
            fast_ctx.fast = false;
            let parity_cf = isa.compile_function(&module.decls, f, &mut fast_ctx).unwrap();
            assert_eq!(parity_cf.code, full_cf.code, "{triple_str}: fast=false parity mismatch");
            assert_eq!(parity_cf.relocs, full_cf.relocs, "{triple_str}: reloc parity mismatch");
        }
    }

    #[test]
    fn symbol_addr_hoists_out_of_call_free_and_side_call_loops_with_cap() {
        use forge_codegen::TargetIsa;
        let triple = forge_codegen::Triple::parse("x86_64-unknown-linux-gnu").unwrap();
        let isa = crate::X64Isa::new(triple);

        // 1. Call-free byte-scan loop: `symbol_addr @tbl` hoists to preheader
        //    so its relocation appears BEFORE the loop body.
        let call_free_ir = r#"
data @tbl local rodata align 1 = "\00\00\01\00"
func @scan(i64, i64) -> i64 export {
block0(ptr: i64, len: i64):
  z = iconst.i64 0
  c0 = icmp ugt len, z
  brif c0, block1(z), block3(len)
block1(i: i64):
  sym = symbol_addr @tbl
  p = iadd ptr, i
  b = load.i8 notrap p
  be = uext.i64 b
  tp = iadd sym, be
  e = load.i8 notrap tp
  brif e, block3(i), block2
block2:
  one = iconst.i64 1
  i1 = iadd i, one
  more = icmp ugt len, i1
  brif more, block1(i1), block3(len)
block3(res: i64):
  return res
}
"#;
        let m = forge_ir::parse::parse_module(call_free_ir).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        let (_, f) = m.defined_funcs().next().unwrap();
        let mut lc = LowerCtx::default();
        crate::lower::Lower { f, decls: &m.decls, c: &mut lc, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
        // Hoisted into block0 (preheader), not emitted in block1 (loop header).
        let b0 = &lc.mblocks[0];
        let b1 = &lc.mblocks[1];
        assert!(
            lc.insts[b0.start as usize..b0.end as usize].iter().any(|i| matches!(i, MInst::SymbolAddr { .. })),
            "expected SymbolAddr hoisted into preheader"
        );
        assert!(
            !lc.insts[b1.start as usize..b1.end as usize].iter().any(|i| matches!(i, MInst::SymbolAddr { .. })),
            "expected no SymbolAddr remaining in loop body"
        );
        let cf = isa.compile_function(&m.decls, f, &mut forge_codegen::CodegenContext::new()).unwrap();
        assert_eq!(cf.relocs.len(), 1, "expected a single hoisted table relocation");

        // 2. Loop with a rare side-call: `symbol_addr @tbl` on the call-free
        //    fast cycle is hoisted and marked `remat_keep_across_call`.
        let side_call_ir = r#"
data @tbl local rodata align 1 = "\00\00\01\00"
decl @on_hit(i8) import
func @scan_cb(i64, i64) -> i64 export {
block0(ptr: i64, len: i64):
  z = iconst.i64 0
  c0 = icmp ugt len, z
  brif c0, block1(z, z), block4(z)
block1(i: i64, hits: i64):
  sym = symbol_addr @tbl
  p = iadd ptr, i
  b = load.i8 notrap p
  be = uext.i64 b
  tp = iadd sym, be
  e = load.i8 notrap tp
  brif e, block2, block3(hits)
block2:
  call @on_hit(e)
  one = iconst.i64 1
  h1 = iadd hits, one
  jump block3(h1)
block3(h: i64):
  one2 = iconst.i64 1
  i1 = iadd i, one2
  more = icmp ugt len, i1
  brif more, block1(i1, h), block4(h)
block4(res: i64):
  return res
}
"#;
        let m2 = forge_ir::parse::parse_module(side_call_ir).unwrap();
        forge_ir::verify::verify_module(&m2).unwrap();
        let (_, f2) = m2.defined_funcs().next().unwrap();
        let mut lc2 = LowerCtx::default();
        crate::lower::Lower { f: f2, decls: &m2.decls, c: &mut lc2, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
        assert!(!lc2.remat_keep_across_call.is_empty(), "expected remat_keep_across_call set for fast-cycle symbol");
        let cf2 = isa.compile_function(&m2.decls, f2, &mut forge_codegen::CodegenContext::new()).unwrap();
        let tbl_relocs = cf2.relocs.iter().filter(|r| matches!(r.target, forge_codegen::RelocTarget::Data(_))).count();
        assert_eq!(tbl_relocs, 1, "expected table address kept in callee-saved reg across side call");

        // 3. Per-loop cap: a loop referencing 4 distinct lookup tables hoists
        //    at most 2 to avoid register-pressure blowups.
        let capped_ir = r#"
data @t0 local rodata align 1 = "\01\02"
data @t1 local rodata align 1 = "\03\04"
data @t2 local rodata align 1 = "\05\06"
data @t3 local rodata align 1 = "\07\08"
func @four_tables(i64, i64) -> i64 export {
block0(n: i64, idx: i64):
  z = iconst.i64 0
  jump block1(z, z)
block1(i: i64, acc: i64):
  s0 = symbol_addr @t0
  s1 = symbol_addr @t1
  s2 = symbol_addr @t2
  s3 = symbol_addr @t3
  p0 = iadd s0, idx
  p1 = iadd s1, idx
  p2 = iadd s2, idx
  p3 = iadd s3, idx
  b0 = load.i8 notrap p0
  b1 = load.i8 notrap p1
  b2 = load.i8 notrap p2
  b3 = load.i8 notrap p3
  u0 = uext.i64 b0
  u1 = uext.i64 b1
  u2 = uext.i64 b2
  u3 = uext.i64 b3
  a0 = iadd u0, u1
  a1 = iadd u2, u3
  a2 = iadd a0, a1
  acc1 = iadd acc, a2
  one = iconst.i64 1
  i1 = iadd i, one
  more = icmp ult i1, n
  brif more, block1(i1, acc1), block2
block2:
  return acc1
}
"#;
        let m3 = forge_ir::parse::parse_module(capped_ir).unwrap();
        forge_ir::verify::verify_module(&m3).unwrap();
        let (_, f3) = m3.defined_funcs().next().unwrap();
        let mut lc3 = LowerCtx::default();
        crate::lower::Lower { f: f3, decls: &m3.decls, c: &mut lc3, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
        let pre_syms = lc3.insts[lc3.mblocks[0].start as usize..lc3.mblocks[0].end as usize]
            .iter()
            .filter(|i| matches!(i, MInst::SymbolAddr { .. }))
            .count();
        assert_eq!(pre_syms, 2, "expected per-loop symbol hoist cap of 2");

        // 4. GOT-indirect (`import`) symbols must not be hoisted out of loops.
        let got_ir = r#"
data @ext_tbl import rodata align 1 = ""
func @scan_ext(i64, i64) -> i64 export {
block0(ptr: i64, len: i64):
  z = iconst.i64 0
  c0 = icmp ugt len, z
  brif c0, block1(z), block3(len)
block1(i: i64):
  sym = symbol_addr @ext_tbl
  p = iadd ptr, i
  b = load.i8 notrap p
  be = uext.i64 b
  tp = iadd sym, be
  e = load.i8 notrap tp
  brif e, block3(i), block2
block2:
  one = iconst.i64 1
  i1 = iadd i, one
  more = icmp ugt len, i1
  brif more, block1(i1), block3(len)
block3(res: i64):
  return res
}
"#;
        let m4 = forge_ir::parse::parse_module(got_ir).unwrap();
        forge_ir::verify::verify_module(&m4).unwrap();
        let (_, f4) = m4.defined_funcs().next().unwrap();
        let mut lc4 = LowerCtx::default();
        crate::lower::Lower { f: f4, decls: &m4.decls, c: &mut lc4, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
        let pre_has_sym = lc4
            .mblocks
            .iter()
            .filter(|mb| mb.ir_block == 0)
            .any(|mb| lc4.insts[mb.start as usize..mb.end as usize].iter().any(|i| matches!(i, MInst::SymbolAddr { .. })));
        let body_has_got_sym = lc4
            .mblocks
            .iter()
            .filter(|mb| mb.ir_block == 1)
            .any(|mb| lc4.insts[mb.start as usize..mb.end as usize].iter().any(|i| matches!(i, MInst::SymbolAddr { got: true, .. })));
        assert!(!pre_has_sym, "expected GOT symbol not hoisted into preheader");
        assert!(
            body_has_got_sym,
            "expected GOT symbol kept inside loop body: mblocks={:?}, insts={:?}",
            lc4.mblocks, lc4.insts
        );

        // 5. Pre-existing entry-block `SymbolAddr` (not hoisted for the loop)
        //    must not be flagged in `remat_keep_across_call`.
        let pre_entry_ir = r#"
data @tbl local rodata align 1 = "\00\00\01\00"
decl @on_hit(i8) import
func @scan_pre_entry(i64, i64) -> i64 export {
block0(ptr: i64, len: i64):
  sym = symbol_addr @tbl
  z = iconst.i64 0
  c0 = icmp ugt len, z
  brif c0, block1(z, z), block4(z)
block1(i: i64, hits: i64):
  p = iadd ptr, i
  b = load.i8 notrap p
  be = uext.i64 b
  tp = iadd sym, be
  e = load.i8 notrap tp
  brif e, block2, block3(hits)
block2:
  call @on_hit(e)
  one = iconst.i64 1
  h1 = iadd hits, one
  jump block3(h1)
block3(h: i64):
  one2 = iconst.i64 1
  i1 = iadd i, one2
  more = icmp ugt len, i1
  brif more, block1(i1, h), block4(h)
block4(res: i64):
  return res
}
"#;
        let m5 = forge_ir::parse::parse_module(pre_entry_ir).unwrap();
        forge_ir::verify::verify_module(&m5).unwrap();
        let (_, f5) = m5.defined_funcs().next().unwrap();
        let mut lc5 = LowerCtx::default();
        crate::lower::Lower { f: f5, decls: &m5.decls, c: &mut lc5, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
        assert!(
            lc5.remat_keep_across_call.is_empty(),
            "pre-existing entry-block symbol must not be flagged in remat_keep_across_call"
        );
    }

    #[test]
    fn hoist_pool_consts_hoists_repeated_fabs_and_folds_avx_load() {
        let ir = r#"func @sum_abs(i64, i64) -> v128 export target_features "avx" {
block0(p: i64, n: i64):
  z = vconst 0, 0
  i0 = iconst.i64 0
  ok0 = icmp ult i0, n
  brif ok0, block1(i0, z), block2(z)
block1(i: i64, acc: v128):
  five = iconst.i64 5
  off = ishl i, five
  a0 = iadd p, off
  v0 = load.v128 notrap a0
  v1 = load.v128 notrap a0+16
  f0 = vfabs.f32x4 v0
  f1 = vfabs.f32x4 v1
  s0 = vfadd.f32x4 acc, f0
  s1 = vfadd.f32x4 s0, f1
  one = iconst.i64 1
  i1 = iadd i, one
  more = icmp ult i1, n
  brif more, block1(i1, s1), block2(s1)
block2(res: v128):
  return res
}
"#;
        let m = forge_ir::parse::parse_module(ir).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        let (_, f) = m.defined_funcs().next().unwrap();
        let mut lc = LowerCtx::default();
        lc.avx = true;
        crate::lower::Lower { f, decls: &m.decls, c: &mut lc, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
        let pool_before = lc.insts.iter().filter(|i| matches!(i, MInst::VAluPoolV { .. })).count();
        assert_eq!(pool_before, 2, "expected 2 VAluPoolV before hoist");
        hoist_pool_consts(&mut lc);
        let pool_after = lc.insts.iter().filter(|i| matches!(i, MInst::VAluPoolV { .. })).count();
        let mem_after = lc.insts.iter().filter(|i| matches!(i, MInst::VAluMem { op: sse::ANDPS, .. })).count();
        let loads_after = lc.insts.iter().filter(|i| matches!(i, MInst::Load { op: LoadOp::V128, .. })).count();
        assert_eq!(pool_after, 0, "repeated VAluPoolV should be hoisted");
        assert_eq!(mem_after, 2, "single-use V128 loads should fold into VAluMem ANDPS on AVX");
        assert_eq!(loads_after, 0, "folded V128 loads should be dropped");
        use forge_codegen::TargetIsa;
        let isa = crate::X64Isa::new(crate::Triple::parse("x86_64-unknown-linux-gnu").unwrap());
        let mut ctx = forge_codegen::CodegenContext::default();
        isa.compile_function(&m.decls, f, &mut ctx).unwrap();
    }

    #[test]
    fn hoist_pool_consts_avx_load_fold_bails_when_addr_reg_redefined() {
        use crate::lower::MBlock;
        use forge_codegen::reg::{RegClass, VReg};
        let build = |use_index: bool, clobber: fn(Reg, Reg) -> MInst| -> LowerCtx {
            let mut lc = LowerCtx::default();
            lc.avx = true;
            let mut alloc = |cls: RegClass| -> Reg {
                let id = lc.vreg_class.len() as u32;
                lc.vreg_class.push(cls);
                Reg::vreg(VReg(id))
            };
            let base = alloc(RegClass::Int);
            let idx = alloc(RegClass::Int);
            let other = alloc(RegClass::Int);
            let v0 = alloc(RegClass::Float);
            let v1 = alloc(RegClass::Float);
            let r0 = alloc(RegClass::Float);
            let r1 = alloc(RegClass::Float);
            let mem0 = if use_index {
                AMode::Index { base, index: idx, shift: 0, disp: 0 }
            } else {
                AMode::Base { base, disp: 0 }
            };
            let mem1 = AMode::Base { base: other, disp: 0 };
            let clobber_reg = if use_index { idx } else { base };

            // block 0: preheader -> block 1
            lc.num_mblock_ids = 2;
            lc.loop_parent = vec![u32::MAX];
            lc.loop_of = vec![u32::MAX, 0];
            let b0_start = lc.insts.len() as u32;
            lc.insts.push(MInst::Jump { target: 1 });
            let b0_end = lc.insts.len() as u32;
            lc.mblocks.push(MBlock { id: 0, ir_block: 0, start: b0_start, end: b0_end, ..MBlock::default() });

            // block 1: self-loop with two VAluPoolV ANDPS ops; first load's
            // base/index reg is redefined before the VAluPoolV use.
            let b1_start = lc.insts.len() as u32;
            lc.insts.push(MInst::Load { op: LoadOp::V128, rd: v0, mem: mem0 });
            lc.insts.push(clobber(clobber_reg, other));
            lc.insts.push(MInst::VAluPoolV {
                op: sse::ANDPS,
                rd: r0,
                rn: v0,
                bits: [0x7fff_ffff_7fff_ffff, 0x7fff_ffff_7fff_ffff],
                wide: false,
            });
            lc.insts.push(MInst::Load { op: LoadOp::V128, rd: v1, mem: mem1 });
            lc.insts.push(MInst::VAluPoolV {
                op: sse::ANDPS,
                rd: r1,
                rn: v1,
                bits: [0x7fff_ffff_7fff_ffff, 0x7fff_ffff_7fff_ffff],
                wide: false,
            });
            lc.insts.push(MInst::Jump { target: 1 });
            let b1_end = lc.insts.len() as u32;
            lc.mblocks.push(MBlock { id: 1, ir_block: 1, start: b1_start, end: b1_end, ..MBlock::default() });
            lc
        };

        type ClobberFn = fn(Reg, Reg) -> MInst;
        let cases: [(&str, bool, ClobberFn); 4] = [
            ("mov redefines base", false, |dst, src| MInst::Mov { rd: dst, rm: src }),
            ("lea redefines base", false, |dst, src| MInst::Lea { sz: Sz::Q, rd: dst, mem: AMode::Base { base: src, disp: 16 } }),
            ("load redefines base", false, |dst, src| MInst::Load { op: LoadOp::Q64, rd: dst, mem: AMode::Base { base: src, disp: 0 } }),
            ("lea redefines index", true, |dst, src| MInst::Lea { sz: Sz::Q, rd: dst, mem: AMode::Base { base: src, disp: 8 } }),
        ];

        for (label, use_index, clobber) in cases {
            let mut lc = build(use_index, clobber);
            hoist_pool_consts(&mut lc);
            let pool_after = lc.insts.iter().filter(|i| matches!(i, MInst::VAluPoolV { .. })).count();
            let mem_after = lc.insts.iter().filter(|i| matches!(i, MInst::VAluMem { op: sse::ANDPS, .. })).count();
            let loads_after = lc.insts.iter().filter(|i| matches!(i, MInst::Load { op: LoadOp::V128, .. })).count();
            assert_eq!(pool_after, 0, "{label}: VAluPoolV should still hoist");
            assert_eq!(mem_after, 1, "{label}: only the unclobbered second load may fold into VAluMem");
            assert_eq!(loads_after, 1, "{label}: clobbered first V128 load must NOT be folded/dropped");
        }
    }

    #[test]
    fn hoist_pool_consts_skips_under_high_vector_register_pressure() {
        use crate::lower::MBlock;
        use forge_codegen::reg::{RegClass, VReg};
        let mut lc = LowerCtx::default();
        lc.avx = true;
        let mut alloc = |cls: RegClass| -> Reg {
            let id = lc.vreg_class.len() as u32;
            lc.vreg_class.push(cls);
            Reg::vreg(VReg(id))
        };
        // 15 loop-carried vector registers saturate the 15-reg YMM file.
        let live_vecs: Vec<Reg> = (0..15).map(|_| alloc(RegClass::Vector)).collect();
        let tmp: Vec<Reg> = (0..13).map(|_| alloc(RegClass::Vector)).collect();
        let r0 = alloc(RegClass::Vector);
        let r1 = alloc(RegClass::Vector);

        lc.num_mblock_ids = 2;
        lc.loop_parent = vec![u32::MAX];
        lc.loop_of = vec![u32::MAX, 0];
        let b0_start = lc.insts.len() as u32;
        lc.insts.push(MInst::Jump { target: 1 });
        let b0_end = lc.insts.len() as u32;
        lc.mblocks.push(MBlock { id: 0, ir_block: 0, start: b0_start, end: b0_end, ..MBlock::default() });

        let p_start = lc.params_pool.len() as u32;
        for &v in &live_vecs {
            lc.params_pool.push(v.as_vreg().unwrap());
        }
        let p_end = lc.params_pool.len() as u32;
        let b1_start = lc.insts.len() as u32;
        for (idx, &v) in live_vecs[..13].iter().enumerate() {
            lc.insts.push(MInst::VexAlu256 { op: sse::PADDD, rd: tmp[idx], rn: v, rm: live_vecs[13] });
        }
        lc.insts.push(MInst::VAluPoolV {
            op: sse::PSHUFB,
            rd: r0,
            rn: live_vecs[13],
            bits: [0x0100_0302_0504_0706, 0x0908_0b0a_0d0c_0f0e],
            wide: true,
        });
        lc.insts.push(MInst::VAluPoolV {
            op: sse::PSHUFB,
            rd: r1,
            rn: live_vecs[14],
            bits: [0x0100_0302_0504_0706, 0x0908_0b0a_0d0c_0f0e],
            wide: true,
        });
        lc.insts.push(MInst::Jump { target: 1 });
        let b1_end = lc.insts.len() as u32;
        lc.mblocks.push(MBlock { id: 1, ir_block: 1, params: (p_start, p_end), start: b1_start, end: b1_end, ..MBlock::default() });

        hoist_pool_consts(&mut lc);
        let pool_after = lc.insts.iter().filter(|i| matches!(i, MInst::VAluPoolV { .. })).count();
        assert_eq!(pool_after, 2, "high-pressure vector loop must keep VAluPoolV folded instead of hoisting");
    }

    #[test]
    fn opt_size_function_alignment_is_one_unless_required() {
        use forge_codegen::{CodegenContext, TargetIsa, Triple};

        let compile = |triple: &str, ir: &str, relocatable_jt: bool, cold: Option<bool>| -> CompiledFunction {
            let m = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("{e}\n{ir}"));
            forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{ir}"));
            let (_, f) = m.defined_funcs().next().unwrap();
            let isa = crate::X64Isa::new(Triple::parse(triple).unwrap());
            let mut ctx = CodegenContext::default();
            ctx.relocatable_jump_tables = relocatable_jt;
            ctx.function_cold = cold;
            isa.compile_function(&m.decls, f, &mut ctx).unwrap()
        };
        let linux = "x86_64-unknown-linux-gnu";
        let darwin = "x86_64-apple-darwin";
        let win64 = "x86_64-pc-windows-msvc";

        // 1. Plain -Oz and -Os functions (including loops) align to 1 byte on all x86-64 targets.
        for triple in [linux, darwin, win64] {
            for policy in ["s", "z"] {
                let simple = format!(
                    "func @plain(i64, i64) -> i64 export {{\n  opt_size {policy}\nblock0(a: i64, b: i64):\n  r = iadd a, b\n  return r\n}}\n"
                );
                let cf = compile(triple, &simple, false, None);
                assert_eq!(cf.align, 1, "{triple}: opt_size {policy} plain function must have align 1");

                let looped = format!(
                    "func @looped(i64, i64) -> i64 export {{\n  opt_size {policy}\nblock0(n: i64, x: i64):\n  z = iconst.i64 0\n  one = iconst.i64 1\n  jump block1(z, x)\nblock1(i: i64, acc: i64):\n  c = icmp ult i, n\n  brif c, block2, block3\nblock2:\n  a = iadd acc, i\n  next = iadd i, one\n  jump block1(next, a)\nblock3:\n  return acc\n}}\n"
                );
                let cf = compile(triple, &looped, false, None);
                assert_eq!(cf.align, 1, "{triple}: opt_size {policy} loop function must have align 1");
            }
        }

        // 2. Non-size-optimized functions preserve existing alignment (small
        // power-of-two >= 4, loops >= 16, link-isolated cold non-opt_size == 4).
        let plain_speed = "func @plain(i64, i64) -> i64 export {\nblock0(a: i64, b: i64):\n  r = iadd a, b\n  return r\n}\n";
        let cf_plain_speed = compile(linux, plain_speed, false, None);
        assert!(cf_plain_speed.align >= 4 && cf_plain_speed.align.is_power_of_two(), "got {}", cf_plain_speed.align);

        let loop_speed = "func @looped(i64, i64) -> i64 export {\nblock0(n: i64, x: i64):\n  z = iconst.i64 0\n  one = iconst.i64 1\n  jump block1(z, x)\nblock1(i: i64, acc: i64):\n  c = icmp ult i, n\n  brif c, block2, block3\nblock2:\n  a = iadd acc, i\n  next = iadd i, one\n  jump block1(next, a)\nblock3:\n  return acc\n}\n";
        let cf_loop_speed = compile(linux, loop_speed, false, None);
        assert!(cf_loop_speed.align >= 16, "O2/O3 loop function must stay >= 16B aligned, got {}", cf_loop_speed.align);
        let cf_loop_cold = compile(darwin, loop_speed, false, Some(true));
        assert_eq!(cf_loop_cold.align, 4, "link-isolated cold non-opt_size function keeps 4-byte floor");

        // 3. Explicit function alignment attribute is preserved under -Oz.
        let explicit_align = "func @aligned(i64) -> i64 export align 16 {\n  opt_size z\nblock0(x: i64):\n  return x\n}\n";
        let cf_explicit = compile(linux, explicit_align, false, None);
        assert_eq!(cf_explicit.align, 16, "-Oz function with explicit align 16 must preserve align 16");

        // 4. A literal is outside the code: it keeps its own alignment, and
        // the function the 1 byte of -Oz.
        let literal_pool = "func @fp(f64) -> f64 export {\n  opt_size z\nblock0(x: f64):\n  c = fconst.f64 0x400921fb54442d18\n  r = fadd x, c\n  return r\n}\n";
        let cf_pool = compile(linux, literal_pool, false, None);
        assert_eq!(cf_pool.align, 1, "a literal does not align the function that reads it");
        let [pi] = &cf_pool.constants[..] else { panic!("{:?}", cf_pool.constants) };
        assert_eq!((&pi.bytes[..], pi.align, pi.refs.len()), (&0x400921fb54442d18u64.to_le_bytes()[..], 8, 1));

        // 5. So does a switch value table (8 bytes).
        let mut vt_cases = Vec::new();
        let mut vt_arms = String::new();
        for i in 0..8u64 {
            vt_cases.push(format!("{i}: block{}", i + 1));
            let val = 0x0123_4567_89ab_cdef_i64.wrapping_mul(i as i64 | 1);
            vt_arms.push_str(&format!("block{}:\n  v{i} = iconst.i64 {val}\n  jump block10(v{i})\n", i + 1));
        }
        let value_table_ir = format!(
            "func @vt(i32) -> i64 export {{\n  opt_size z\nblock0(x: i32):\n  switch x, block9 [{}]\n{vt_arms}block9:\n  d = iconst.i64 7\n  jump block10(d)\nblock10(r: i64):\n  return r\n}}\n",
            vt_cases.join(", ")
        );
        let cf_vt = compile(linux, &value_table_ir, false, None);
        assert_eq!(cf_vt.align, 1, "a value table does not align the function that reads it");
        let [table] = &cf_vt.constants[..] else { panic!("{:?}", cf_vt.constants) };
        assert_eq!((table.bytes.len(), table.align, table.refs.len()), (8 * 8, 8, 1));

        // 6. Inline jump table alignment (4 bytes) is preserved under -Oz;
        // out-of-line relocatable jump tables keep 1-byte function alignment.
        let mut jt_cases = Vec::new();
        let mut jt_arms = String::new();
        for i in 0..8u64 {
            jt_cases.push(format!("{i}: block{}", i + 1));
            jt_arms.push_str(&format!(
                "block{}:\n  k{i} = iconst.i64 {}\n  r{i} = iadd y, k{i}\n  return r{i}\n",
                i + 1,
                (i + 1) * 100
            ));
        }
        let jt_ir = format!(
            "func @jt(i32, i64) -> i64 export {{\n  opt_size z\nblock0(x: i32, y: i64):\n  switch x, block9 [{}]\n{jt_arms}block9:\n  return y\n}}\n",
            jt_cases.join(", ")
        );
        let cf_jt_inline = compile(linux, &jt_ir, false, None);
        assert!(cf_jt_inline.jump_tables.is_empty(), "expected inline jump table");
        assert_eq!(cf_jt_inline.align, 4, "-Oz function with inline jump table must preserve 4-byte alignment");
        let cf_jt_reloc = compile(linux, &jt_ir, true, None);
        assert!(!cf_jt_reloc.jump_tables.is_empty(), "expected out-of-line relocatable jump table");
        assert_eq!(cf_jt_reloc.align, 1, "-Oz function with out-of-line jump table keeps 1-byte alignment");
    }

    #[test]
    fn proved_compact_epilogue_prologue_and_bmi_lzcnt_encodings() {
        use forge_codegen::{CodegenContext, TargetIsa, Triple};

        let compile = |triple: &str, ir: &str| -> CompiledFunction {
            let m = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("{e}\n{ir}"));
            forge_ir::verify::verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{ir}"));
            let (_, f) = m.defined_funcs().next().unwrap();
            let isa = crate::X64Isa::new(Triple::parse(triple).unwrap());
            let mut ctx = CodegenContext::default();
            isa.compile_function(&m.decls, f, &mut ctx).unwrap()
        };

        // 1. Framed non-Win64 function with locals and no callee-saved regs uses
        // `leave; ret` (`C9 C3`) instead of `mov rsp, rbp; pop rbp; ret`, and
        // `add rsp, -128` (`48 83 C4 80`) for a 128-byte local allocation.
        let framed_128 = "\
decl @sink(i64) import
func @framed128() -> i64 export {
  ss0 = slot 128 align 8
block0:
  p = stack_addr ss0
  call @sink(p)
  v = load.i64 p
  return v
}
";
        let cf_linux = compile("x86_64-unknown-linux-gnu", framed_128);
        assert!(cf_linux.code.ends_with(&[0xC9, 0xC3]), "expected `leave; ret`, got {:02x?}", cf_linux.code);
        assert!(
            cf_linux.code.windows(4).any(|w| w == [0x48, 0x83, 0xC4, 0x80]),
            "expected `add rsp, -128`, got {:02x?}",
            cf_linux.code
        );
        // Win64 must NOT emit `leave` (SEH unwinder requires canonical `add rsp; pop rbp; ret`).
        let cf_win = compile("x86_64-pc-windows-msvc", framed_128);
        assert!(!cf_win.code.ends_with(&[0xC9, 0xC3]), "win64 must not emit `leave`: {:02x?}", cf_win.code);

        // 2. Framed function with 8-byte local slot uses 1-byte `push rbp` (`55`) instead of `sub rsp, 8`.
        let framed_8 = "\
decl @sink(i64) import
func @framed8() -> i64 export {
  ss0 = slot 8 align 8
block0:
  p = stack_addr ss0
  call @sink(p)
  v = load.i64 p
  return v
}
";
        let cf_f8 = compile("x86_64-unknown-linux-gnu", framed_8);
        assert!(!cf_f8.code.windows(4).any(|w| w == [0x48, 0x83, 0xEC, 0x08]), "expected push rbp instead of sub rsp, 8: {:02x?}", cf_f8.code);
        assert!(cf_f8.code.ends_with(&[0xC9, 0xC3]), "expected `leave; ret`, got {:02x?}", cf_f8.code);

        // 3. `lzcnt` and `tzcnt` emit single instructions when target features enable them,
        // and stay on baseline `bsr`/`bsf` sequences when they are absent.
        let clz_base = "func @clz_base(i64) -> i64 export {\nblock0(x: i64):\n  r = clz.i64 x\n  return r\n}\n";
        let clz_lzcnt = "func @clz_lzcnt(i64) -> i64 export target_features \"lzcnt\" {\nblock0(x: i64):\n  r = clz.i64 x\n  return r\n}\n";
        let ctz_base = "func @ctz_base(i64) -> i64 export {\nblock0(x: i64):\n  r = ctz.i64 x\n  return r\n}\n";
        let ctz_bmi1 = "func @ctz_bmi1(i64) -> i64 export target_features \"bmi1\" {\nblock0(x: i64):\n  r = ctz.i64 x\n  return r\n}\n";

        let cb = compile("x86_64-unknown-linux-gnu", clz_base);
        let cl = compile("x86_64-unknown-linux-gnu", clz_lzcnt);
        assert!(cl.code.len() + 8 <= cb.code.len(), "lzcnt should shrink clz: {} vs {}", cl.code.len(), cb.code.len());
        assert!(cl.code.windows(4).any(|w| w[0] == 0xF3 && (w[1] & 0xF8) == 0x48 && w[2] == 0x0F && w[3] == 0xBD), "expected lzcnt: {:02x?}", cl.code);

        let tb = compile("x86_64-unknown-linux-gnu", ctz_base);
        let tm = compile("x86_64-unknown-linux-gnu", ctz_bmi1);
        assert!(tm.code.len() + 6 <= tb.code.len(), "tzcnt should shrink ctz: {} vs {}", tm.code.len(), tb.code.len());
        assert!(tm.code.windows(4).any(|w| w[0] == 0xF3 && (w[1] & 0xF8) == 0x48 && w[2] == 0x0F && w[3] == 0xBC), "expected tzcnt: {:02x?}", tm.code);
    }

    #[test]
    fn machine_dce_sub_cmp_fusion_and_shift_neg_adc_sbb_test_elision() {
        let tmp = Reg::vreg(forge_codegen::VReg(0));
        let test_q = MInst::Test { sz: Sz::Q, rn: tmp, rm: tmp };
        let test_l = MInst::Test { sz: Sz::L, rn: tmp, rm: tmp };
        let set = |cc| MInst::Setcc { cc, rd: rr(RAX) };

        // 1. `sub tmp, rdi, rsi; cmp rdi, rsi; setb/setl` elides `cmp` and sets `flags = true` on `sub`.
        let live_tmp = &[VReg(0)];
        let sub_rr = MInst::Alu { op: AluOp::Sub, sz: Sz::Q, flags: false, rd: tmp, rn: rr(RDI), rm: rr(RSI) };
        let sub_rr_f = MInst::Alu { op: AluOp::Sub, sz: Sz::Q, flags: true, rd: tmp, rn: rr(RDI), rm: rr(RSI) };
        let cmp_rr = MInst::Cmp { sz: Sz::Q, rn: rr(RDI), rm: rr(RSI) };
        for cc in [Cc::B, Cc::Ae, Cc::L, Cc::Ge, Cc::E, Cc::Ne, Cc::O] {
            assert_eq!(optimize(&[sub_rr, cmp_rr, set(cc)], live_tmp), [sub_rr_f, set(cc)], "{cc:?}");
        }
        // `sub` clobbering one of its inputs (`rd == rn` or `rd == rm`) must NOT elide a later `cmp`.
        let sub_overwrite = MInst::Alu { op: AluOp::Sub, sz: Sz::Q, flags: false, rd: rr(RDI), rn: rr(RDI), rm: rr(RSI) };
        assert_eq!(optimize(&[sub_overwrite, cmp_rr, set(Cc::B)], &[]), [sub_overwrite, cmp_rr, set(Cc::B)]);
        // `sub` followed by a flag-preserving overwrite of `rn` invalidates `cur_cmp`.
        let clob_rdi = MInst::Mov { rd: rr(RDI), rm: rr(RDX) };
        assert_eq!(optimize(&[sub_rr, clob_rdi, cmp_rr, set(Cc::B)], live_tmp), [sub_rr, clob_rdi, cmp_rr, set(Cc::B)]);

        // 2. `sub tmp, rdi, 5; cmp rdi, 5; setb` elides `cmp` and sets `flags = true`.
        let sub_ri = MInst::AluImm { op: AluOp::Sub, sz: Sz::Q, flags: false, rd: tmp, rn: rr(RDI), imm: 5 };
        let sub_ri_f = MInst::AluImm { op: AluOp::Sub, sz: Sz::Q, flags: true, rd: tmp, rn: rr(RDI), imm: 5 };
        let cmp_ri = MInst::CmpImm { sz: Sz::Q, rn: rr(RDI), imm: 5 };
        assert_eq!(optimize(&[sub_ri, cmp_ri, set(Cc::B)], live_tmp), [sub_ri_f, set(Cc::B)]);
        // `add tmp, rdi, -5` must NEVER match `cmp rdi, 5` (CF/OF differ).
        let add_neg = MInst::AluImm { op: AluOp::Add, sz: Sz::Q, flags: false, rd: tmp, rn: rr(RDI), imm: -5 };
        assert_eq!(optimize(&[add_neg, cmp_ri, set(Cc::B)], live_tmp), [add_neg, cmp_ri, set(Cc::B)]);

        // 3. `ShiftImm` (`Shl`, `Shr`, `Sar` with `amt % bits != 0`) satisfies `FlagMask::Result` `Test`.
        for op in [ShOp::Shl, ShOp::Shr, ShOp::Sar] {
            let sh = MInst::ShiftImm { op, sz: Sz::Q, rd: tmp, rn: rr(RDI), amt: 3 };
            for cc in [Cc::E, Cc::Ne, Cc::S, Cc::Ns, Cc::P, Cc::Np] {
                assert_eq!(optimize(&[sh, test_q, set(cc)], live_tmp), [sh, set(cc)], "{op:?} {cc:?}");
            }
            for cc in [Cc::B, Cc::Ae, Cc::L, Cc::Ge, Cc::Le, Cc::G, Cc::O] {
                assert_eq!(optimize(&[sh, test_q, set(cc)], live_tmp), [sh, test_q, set(cc)], "{op:?} {cc:?}");
            }
        }
        // `amt % bits == 0` leaves flags untouched, and `Rol`/`Ror` leave ZF/SF/PF untouched.
        for bad in [
            MInst::ShiftImm { op: ShOp::Shr, sz: Sz::Q, rd: tmp, rn: rr(RDI), amt: 0 },
            MInst::ShiftImm { op: ShOp::Shr, sz: Sz::L, rd: tmp, rn: rr(RDI), amt: 32 },
            MInst::ShiftImm { op: ShOp::Rol, sz: Sz::Q, rd: tmp, rn: rr(RDI), amt: 1 },
            MInst::ShiftImm { op: ShOp::Ror, sz: Sz::Q, rd: tmp, rn: rr(RDI), amt: 1 },
        ] {
            assert_eq!(optimize(&[bad, test_q, set(Cc::E)], live_tmp), [bad, test_q, set(Cc::E)]);
            assert_eq!(optimize(&[bad, test_l, set(Cc::E)], live_tmp), [bad, test_l, set(Cc::E)]);
        }
        // 32-bit `shr` clears bit 31 and zero-extends to 64 bits: matches `testq` on ZF, SF, PF.
        let shr32 = MInst::ShiftImm { op: ShOp::Shr, sz: Sz::L, rd: tmp, rn: rr(RDI), amt: 1 };
        for cc in [Cc::E, Cc::Ne, Cc::S, Cc::Ns, Cc::P, Cc::Np] {
            assert_eq!(optimize(&[shr32, test_q, set(cc)], live_tmp), [shr32, set(cc)], "{cc:?}");
        }
        assert_eq!(optimize(&[shr32, test_q, set(Cc::B)], live_tmp), [shr32, test_q, set(Cc::B)]);

        // 4. `UnOp::Neg`, `Adc`, `Sbb` satisfy `FlagMask::Result`; `UnOp::Not` does not.
        let neg = MInst::Un { op: UnOp::Neg, sz: Sz::Q, rd: tmp, rn: rr(RDI) };
        let not = MInst::Un { op: UnOp::Not, sz: Sz::Q, rd: tmp, rn: rr(RDI) };
        let adc = MInst::AluImm { op: AluOp::Adc, sz: Sz::Q, flags: false, rd: tmp, rn: rr(RDI), imm: 0 };
        let adc_f = MInst::AluImm { op: AluOp::Adc, sz: Sz::Q, flags: true, rd: tmp, rn: rr(RDI), imm: 0 };
        let sbb = MInst::Alu { op: AluOp::Sbb, sz: Sz::Q, flags: false, rd: tmp, rn: rr(RDI), rm: rr(RSI) };
        let sbb_f = MInst::Alu { op: AluOp::Sbb, sz: Sz::Q, flags: true, rd: tmp, rn: rr(RDI), rm: rr(RSI) };
        for (prod, prod_f) in [(neg, neg), (adc, adc_f), (sbb, sbb_f)] {
            for cc in [Cc::E, Cc::Ne, Cc::S, Cc::Ns] {
                assert_eq!(optimize(&[prod, test_q, set(cc)], live_tmp), [prod_f, set(cc)], "{prod:?} {cc:?}");
            }
            for cc in [Cc::B, Cc::L, Cc::O] {
                assert_eq!(optimize(&[prod, test_q, set(cc)], live_tmp), [prod, test_q, set(cc)], "{prod:?} {cc:?}");
            }
        }
        assert_eq!(optimize(&[not, test_q, set(Cc::E)], live_tmp), [not, test_q, set(Cc::E)]);
    }

    #[test]
    fn canonical_sib_swap_and_tight_frame_layout() {
        // 1. Canonical `[rbp/r13 + idx]` -> `[idx + rbp/r13]` saves 1 byte across legacy, VEX, EVEX.
        let m_rbp = Mem { base: 5, index: 0, shift: 0, disp: 0 };
        let m_rax = Mem { base: 0, index: 5, shift: 0, disp: 0 };
        let (mut c1, mut c2) = (Vec::new(), Vec::new());
        enc::rm(&mut c1, 0, true, 0x8D, 7, m_rbp, false);
        enc::rm(&mut c2, 0, true, 0x8D, 7, m_rax, false);
        assert_eq!(c1, c2);
        assert_eq!(c1.len(), 4, "swapped lea [rax + rbp] omits disp8=0: {c1:02x?}");

        let m_r13 = Mem { base: 13, index: 1, shift: 0, disp: 0 };
        let m_rcx = Mem { base: 1, index: 13, shift: 0, disp: 0 };
        let (mut v1, mut v2) = (Vec::new(), Vec::new());
        enc::vex_rm(&mut v1, enc::VexMap::Of, enc::VexPp::None, false, true, 0x10, 0, 0, m_r13);
        enc::vex_rm(&mut v2, enc::VexMap::Of, enc::VexPp::None, false, true, 0x10, 0, 0, m_rcx);
        assert_eq!(v1, v2);
        assert_eq!(v1.len(), 6, "swapped VEX rm omits disp8=0: {v1:02x?}");

        let (mut e1, mut e2) = (Vec::new(), Vec::new());
        enc::evex_rm(&mut e1, enc::VexMap::Of, enc::VexPp::P66, true, VecLen::L512, 0x6F, 16, 0, m_r13, 64, enc::Mask::NONE, false);
        enc::evex_rm(&mut e2, enc::VexMap::Of, enc::VexPp::P66, true, VecLen::L512, 0x6F, 16, 0, m_rcx, 64, enc::Mask::NONE, false);
        assert_eq!(e1, e2);
        assert_eq!(e1.len(), 7, "swapped EVEX rm omits disp8=0: {e1:02x?}");

        // Non-zero shift must NOT swap.
        let shifted = Mem { base: 5, index: 0, shift: 1, disp: 0 };
        assert_eq!(shifted.canonicalize(), shifted);

        // 2. Universal tight `aligned_locals`: framed function with 1 saved GPR (`skew = 8`)
        // and an 8-byte local slot allocates 8 bytes (not 24) on all targets (SysV, Darwin, Win64).
        let mut lc = LowerCtx::default();
        lc.has_calls = true;
        lc.insts = vec![MInst::Ret { info: 0 }];
        lc.call_infos.push(CallInfo::default());
        lc.mblocks.push(MBlock { end: 1, ..MBlock::default() });
        let mut f = Function::new("tight", forge_ir::Signature::new(&[], &[]));
        f.slots.push(forge_ir::StackSlotData { size: 8, align: 8 });
        let mut ec = EmitCtx::default();
        ec.ra_out.used = ec.ra_out.used.with(RBX); // 1 callee-saved GPR => skew = 8
        let frame_darwin = layout_frame(&lc, &mut ec, &reg_env(), &f, &Default::default(), true).unwrap();
        assert!(frame_darwin.fp);
        assert_eq!(frame_darwin.locals, 8, "tight aligned_locals must allocate 8B, not 24B");

        // 3. Monotonic alignment packing in `middle`: interleaved 1/16/1/16/1/16 slots
        // pack tightly without repeated 15-byte padding holes.
        let mut f_pack = Function::new("pack", forge_ir::Signature::new(&[], &[]));
        for _ in 0..4 {
            f_pack.slots.push(forge_ir::StackSlotData { size: 1, align: 1 });
            f_pack.slots.push(forge_ir::StackSlotData { size: 16, align: 16 });
        }
        let mut lc_pack = LowerCtx::default();
        lc_pack.has_calls = true;
        lc_pack.insts = vec![MInst::Ret { info: 0 }];
        lc_pack.call_infos.push(CallInfo::default());
        lc_pack.mblocks.push(MBlock { end: 1, ..MBlock::default() });
        let mut ec_pack = EmitCtx::default();
        let frame_pack = layout_frame(&lc_pack, &mut ec_pack, &reg_env(), &f_pack, &Default::default(), false).unwrap();
        // Raw bytes = 4*1 + 4*16 = 68. Interleaved order would take 4*32 = 128B;
        // ascending-align packing puts four 1B slots (4B) then 12B pad then four 16B slots (64B) = 80B!
        assert_eq!(frame_pack.locals, 80, "expected 80B tightly packed locals, got {}", frame_pack.locals);
    }

    #[test]
    fn bmi1_bmi2_movbe_rflags_and_lowering() {
        use crate::X64Isa;
        use forge_codegen::{TargetIsa, Triple};

        // 1. RFLAGS guards in machine_dce:
        //    - `andn`/`blsr`/`blsi` leave PF UNDEFINED and `blsr`/`blsi` set CF from src:
        //      MUST ONLY elide `test` for `E`/`Ne`/`S`/`Ns` (same width) or `E`/`Ne` (32->64),
        //      NEVER for `P`/`Np`/`B`/`Ae`/`L`/`Ge`/`O`!
        //    - `blsmsk` always sets ZF = 0: MUST NEVER elide `test` even for `E`/`Ne`!
        let optimize = |body: &[MInst]| -> Vec<MInst> {
            let mut lc = LowerCtx::default();
            lc.vreg_class = vec![RegClass::Int; 4];
            lc.args_pool.push(VReg(0));
            lc.call_infos.push(CallInfo::default());
            lc.insts.extend_from_slice(body);
            let end = lc.insts.len() as u32;
            lc.mblocks.push(MBlock { end, ..MBlock::default() });
            machine_dce(&mut lc, &mut Vec::new(), &mut Vec::new(), &mut Vec::new());
            lc.insts
        };
        let tmp = Reg::vreg(VReg(0));
        let test_q = MInst::Test { sz: Sz::Q, rn: tmp, rm: tmp };
        let test_l = MInst::Test { sz: Sz::L, rn: tmp, rm: tmp };
        let set = |cc| MInst::Setcc { cc, rd: rr(RAX) };

        let andn_q = MInst::Bmi { op: BmiOp::Andn, sz: Sz::Q, rd: tmp, rn: rr(RDI), rm: rr(RSI) };
        let blsr_q = MInst::BmiUn { op: BmiUnOp::Blsr, sz: Sz::Q, rd: tmp, rn: rr(RDI) };
        let blsi_q = MInst::BmiUn { op: BmiUnOp::Blsi, sz: Sz::Q, rd: tmp, rn: rr(RDI) };
        let blsmsk_q = MInst::BmiUn { op: BmiUnOp::Blsmsk, sz: Sz::Q, rd: tmp, rn: rr(RDI) };

        for prod in [andn_q, blsr_q, blsi_q] {
            for cc in [Cc::E, Cc::Ne, Cc::S, Cc::Ns] {
                assert_eq!(optimize(&[prod, test_q, set(cc)]), [prod, set(cc)], "{prod:?} {cc:?}");
            }
            for cc in [Cc::P, Cc::Np, Cc::B, Cc::Ae, Cc::L, Cc::Ge, Cc::O, Cc::No] {
                assert_eq!(optimize(&[prod, test_q, set(cc)]), [prod, test_q, set(cc)], "{prod:?} {cc:?}");
            }
        }
        // 32-bit `andn`/`blsr`/`blsi` vs 64-bit `testq`: ONLY `E`/`Ne`, never `S`/`P`/`B`.
        let blsr_l = MInst::BmiUn { op: BmiUnOp::Blsr, sz: Sz::L, rd: tmp, rn: rr(RDI) };
        assert_eq!(optimize(&[blsr_l, test_q, set(Cc::E)]), [blsr_l, set(Cc::E)]);
        assert_eq!(optimize(&[blsr_l, test_q, set(Cc::Ne)]), [blsr_l, set(Cc::Ne)]);
        for cc in [Cc::S, Cc::Ns, Cc::P, Cc::Np, Cc::B] {
            assert_eq!(optimize(&[blsr_l, test_q, set(cc)]), [blsr_l, test_q, set(cc)], "32->64 {cc:?}");
        }
        // `blsmsk`: NEVER elide `test` even for `E`/`Ne`/`S`/`Ns`.
        for cc in [Cc::E, Cc::Ne, Cc::S, Cc::Ns, Cc::P, Cc::B] {
            assert_eq!(optimize(&[blsmsk_q, test_q, set(cc)]), [blsmsk_q, test_q, set(cc)], "blsmsk {cc:?}");
        }
        let blsmsk_l = MInst::BmiUn { op: BmiUnOp::Blsmsk, sz: Sz::L, rd: tmp, rn: rr(RDI) };
        assert_eq!(optimize(&[blsmsk_l, test_l, set(Cc::E)]), [blsmsk_l, test_l, set(Cc::E)]);

        // BMI2 `shlx`/`shrx`/`sarx`/`rorx`/`mulx` preserve flags!
        assert!(MInst::Bmi { op: BmiOp::Shlx, sz: Sz::Q, rd: tmp, rn: rr(RDI), rm: rr(RSI) }.keeps_flags());
        assert!(MInst::Bmi { op: BmiOp::Shrx, sz: Sz::Q, rd: tmp, rn: rr(RDI), rm: rr(RSI) }.keeps_flags());
        assert!(MInst::Bmi { op: BmiOp::Sarx, sz: Sz::Q, rd: tmp, rn: rr(RDI), rm: rr(RSI) }.keeps_flags());
        assert!(MInst::Rorx { sz: Sz::Q, rd: tmp, rn: rr(RDI), amt: 5 }.keeps_flags());
        assert!(MInst::Mulx { sz: Sz::Q, hi: tmp, lo: None, rm: rr(RSI) }.keeps_flags());
        assert!(!andn_q.keeps_flags() && !blsr_q.keeps_flags() && !blsi_q.keeps_flags() && !blsmsk_q.keeps_flags());

        // 2. End-to-end lowering & emission verification for BMI1/BMI2/MOVBE.
        let lower_fn = |ir: &str| {
            let m = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("{e}\n{ir}"));
            forge_ir::verify::verify_module(&m).unwrap();
            let (_, f) = m.defined_funcs().next().unwrap();
            let isa = X64Isa::new(Triple::parse("x86_64-unknown-linux-gnu").unwrap());
            let mut ctx = forge_codegen::CodegenContext::default();
            let cf = isa.compile_function(&m.decls, f, &mut ctx).unwrap();
            let mut lc = LowerCtx::default();
            let feat = crate::X86Features::of(&m.decls, f);
            lc.set_features(feat, false, false);
            crate::lower::Lower { f, decls: &m.decls, c: &mut lc, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
            (lc.insts, cf.code)
        };

        // BMI2 variable shifts (64/32/16/8-bit) and constant rotate -> shlx/shrx/sarx/rorx, zero `Shift`.
        let (insts, _) = lower_fn(
            "func @s(i64, i64, i32, i32, i8, i8) -> i64 export target_features \"bmi2\" {\n\
             block0(a: i64, b: i64, c: i32, d: i32, e: i8, f: i8):\n\
               x0 = ishl a, b\n  x1 = ushr x0, b\n  x2 = sshr x1, b\n\
               k7 = iconst.i64 7\n  x3 = rotl x2, k7\n  k3 = iconst.i64 3\n  x4 = rotr x3, k3\n\
               y0 = ishl c, d\n  y1 = ushr y0, d\n  y2 = uext.i64 y1\n\
               z0 = sshr e, f\n  z1 = uext.i64 z0\n  r0 = iadd x4, y2\n  r = iadd r0, z1\n  return r\n}\n",
        );
        assert!(!insts.iter().any(|i| matches!(i, MInst::Shift { .. })), "expected BMI2 shifts: {insts:?}");
        assert!(insts.iter().any(|i| matches!(i, MInst::Bmi { op: BmiOp::Shlx, sz: Sz::Q, .. })));
        assert!(insts.iter().any(|i| matches!(i, MInst::Bmi { op: BmiOp::Shrx, sz: Sz::Q, .. })));
        assert!(insts.iter().any(|i| matches!(i, MInst::Bmi { op: BmiOp::Sarx, sz: Sz::Q, .. })));
        assert!(insts.iter().any(|i| matches!(i, MInst::Bmi { op: BmiOp::Sarx, sz: Sz::L, .. })));
        assert!(insts.iter().any(|i| matches!(i, MInst::Rorx { sz: Sz::Q, amt: 57, .. })));
        assert!(insts.iter().any(|i| matches!(i, MInst::Rorx { sz: Sz::Q, amt: 3, .. })));

        // BMI1 `andn`/`blsr`/`blsi`/`blsmsk`.
        let (insts, _) = lower_fn(
            "func @b(i64, i64) -> i64 export target_features \"bmi1\" {\n\
             block0(x: i64, y: i64):\n\
               nx = bnot.i64 x\n  r0 = band nx, y\n\
               one = iconst.i64 1\n  xm1 = isub x, one\n  r1 = band x, xm1\n\
               negx = ineg.i64 x\n  r2 = band x, negx\n\
               xm2 = isub y, one\n  r3 = bxor y, xm2\n\
               s0 = iadd r0, r1\n  s1 = iadd r2, r3\n  s = iadd s0, s1\n  return s\n}\n",
        );
        assert!(insts.iter().any(|i| matches!(i, MInst::Bmi { op: BmiOp::Andn, sz: Sz::Q, .. })));
        assert!(insts.iter().any(|i| matches!(i, MInst::BmiUn { op: BmiUnOp::Blsr, sz: Sz::Q, .. })));
        assert!(insts.iter().any(|i| matches!(i, MInst::BmiUn { op: BmiUnOp::Blsi, sz: Sz::Q, .. })));
        assert!(insts.iter().any(|i| matches!(i, MInst::BmiUn { op: BmiUnOp::Blsmsk, sz: Sz::Q, .. })));

        // MOVBE: 32/64 loads + 16/32/64 stores fuse; 16-bit load & volatile load/store MUST NOT fuse!
        let (insts, _) = lower_fn(
            "func @m(i64, i16, i32, i64) -> i64 export target_features \"movbe\" {\n\
             block0(p: i64, w: i16, d: i32, q: i64):\n\
               l32 = load.i32 p\n  b32 = bswap.i32 l32\n  e32 = uext.i64 b32\n\
               l64 = load.i64 p+8\n  b64 = bswap.i64 l64\n\
               l16 = load.i16 p+16\n  b16 = bswap.i16 l16\n  e16 = uext.i64 b16\n\
               sw = bswap.i16 w\n  store sw, p+24\n\
               sd = bswap.i32 d\n  store sd, p+28\n\
               sq = bswap.i64 q\n  store sq, p+32\n\
               lv = load.i64 volatile p+40\n  bv = bswap.i64 lv\n\
               s0 = iadd e32, b64\n  s1 = iadd e16, bv\n  s = iadd s0, s1\n  return s\n}\n",
        );
        assert!(insts.iter().any(|i| matches!(i, MInst::Load { op: LoadOp::Be32, .. })));
        assert!(insts.iter().any(|i| matches!(i, MInst::Load { op: LoadOp::Be64, .. })));
        assert!(insts.iter().any(|i| matches!(i, MInst::Store { op: StoreOp::Be16, .. })));
        assert!(insts.iter().any(|i| matches!(i, MInst::Store { op: StoreOp::Be32, .. })));
        assert!(insts.iter().any(|i| matches!(i, MInst::Store { op: StoreOp::Be64, .. })));
        // 16-bit load stays LoadOp::U16 + rol16, volatile load stays Q64 + bswap!
        assert!(insts.iter().any(|i| matches!(i, MInst::Load { op: LoadOp::U16, .. })));
        assert!(insts.iter().any(|i| matches!(i, MInst::Load { op: LoadOp::Q64, .. })));
        assert!(insts.iter().any(|i| matches!(i, MInst::Un { op: UnOp::Bswap, sz: Sz::Q, .. })));

        // BMI2 `mulx`: single-output `umulhi` and dual-output `mul_both_words`, while `OverflowOp::Umul` stays `Mul1`!
        let (insts_hi, _) = lower_fn(
            "func @hi(i64, i64) -> i64 export target_features \"bmi2\" {\n\
             block0(a: i64, b: i64):\n  h = umulhi a, b\n  return h\n}\n",
        );
        assert!(insts_hi.iter().any(|i| matches!(i, MInst::Mulx { sz: Sz::Q, lo: None, .. })), "{insts_hi:?}");
        assert!(!insts_hi.iter().any(|i| matches!(i, MInst::Mul1 { .. })));

        let (insts_both, _) = lower_fn(
            "func @both(i64, i64) -> i64 export target_features \"bmi2\" {\n\
             block0(a: i64, b: i64):\n  lo = imul a, b\n  hi = umulhi a, b\n  r = iadd lo, hi\n  return r\n}\n",
        );
        assert!(insts_both.iter().any(|i| matches!(i, MInst::Mulx { sz: Sz::Q, lo: Some(_), .. })), "{insts_both:?}");
        assert!(!insts_both.iter().any(|i| matches!(i, MInst::Mul1 { .. })));

        let (insts_ovf, _) = lower_fn(
            "func @ovf(i64, i64) -> i8 export target_features \"bmi2\" {\n\
             block0(a: i64, b: i64):\n  v, o = umul_overflow a, b\n  return o\n}\n",
        );
        assert!(insts_ovf.iter().any(|i| matches!(i, MInst::Mul1 { signed: false, sz: Sz::Q, .. })), "{insts_ovf:?}");
        assert!(!insts_ovf.iter().any(|i| matches!(i, MInst::Mulx { .. })));

        // Wave 25.3: narrow `i8`/`i16` BMI1 `blsr`/`blsi`/`andn` lower at `Sz::L`,
        // while narrow `blsmsk`, constant-operand `band`, and non-BMI1 targets stay excluded.
        let (insts_n16, _) = lower_fn(
            "func @n16(i16, i16) -> i16 export target_features \"bmi1\" {\n\
             block0(x: i16, y: i16):\n\
               one = iconst.i16 1\n  xm1 = isub x, one\n  r0 = band x, xm1\n\
               negx = ineg.i16 x\n  r1 = band x, negx\n\
               nx = bnot.i16 x\n  r2 = band nx, y\n\
               ym1 = isub y, one\n  r3 = bxor y, ym1\n\
               s0 = iadd r0, r1\n  s1 = iadd r2, r3\n  s = iadd s0, s1\n  return s\n}\n",
        );
        assert!(insts_n16.iter().any(|i| matches!(i, MInst::BmiUn { op: BmiUnOp::Blsr, sz: Sz::L, .. })), "{insts_n16:?}");
        assert!(insts_n16.iter().any(|i| matches!(i, MInst::BmiUn { op: BmiUnOp::Blsi, sz: Sz::L, .. })), "{insts_n16:?}");
        assert!(insts_n16.iter().any(|i| matches!(i, MInst::Bmi { op: BmiOp::Andn, sz: Sz::L, .. })), "{insts_n16:?}");
        assert!(
            !insts_n16.iter().any(|i| matches!(i, MInst::BmiUn { op: BmiUnOp::Blsmsk, .. })),
            "narrow blsmsk must stay disabled: {insts_n16:?}"
        );

        let (insts_n8, _) = lower_fn(
            "func @n8(i8, i8) -> i8 export target_features \"bmi1\" {\n\
             block0(x: i8, y: i8):\n\
               m1 = iconst.i8 -1\n  xm1 = iadd x, m1\n  r0 = band x, xm1\n\
               z = iconst.i8 0\n  negx = isub z, x\n  r1 = band x, negx\n\
               nx = bxor x, m1\n  r2 = band nx, y\n\
               s0 = iadd r0, r1\n  s = iadd s0, r2\n  return s\n}\n",
        );
        assert!(insts_n8.iter().any(|i| matches!(i, MInst::BmiUn { op: BmiUnOp::Blsr, sz: Sz::L, .. })), "{insts_n8:?}");
        assert!(insts_n8.iter().any(|i| matches!(i, MInst::BmiUn { op: BmiUnOp::Blsi, sz: Sz::L, .. })), "{insts_n8:?}");
        assert!(insts_n8.iter().any(|i| matches!(i, MInst::Bmi { op: BmiOp::Andn, sz: Sz::L, .. })), "{insts_n8:?}");

        // Constant-operand narrow `band`: MUST NOT emit `andn` (preserves `known_zext` on `uext`!).
        let (insts_const_and, _) = lower_fn(
            "func @nc(i16) -> i64 export target_features \"bmi1\" {\n\
             block0(x: i16):\n\
               nx = bnot.i16 x\n  k = iconst.i16 255\n  r = band nx, k\n  w = uext.i64 r\n  return w\n}\n",
        );
        assert!(
            !insts_const_and.iter().any(|i| matches!(i, MInst::Bmi { op: BmiOp::Andn, .. })),
            "constant-operand narrow band must not use andn (preserves known_zext): {insts_const_and:?}"
        );

        // Without BMI1 feature, narrow idioms must stay plain ALU.
        let (insts_nobmi, _) = lower_fn(
            "func @nobmi(i16) -> i16 export {\n\
             block0(x: i16):\n  one = iconst.i16 1\n  xm1 = isub x, one\n  r = band x, xm1\n  return r\n}\n",
        );
        assert!(!insts_nobmi.iter().any(|i| matches!(i, MInst::BmiUn { .. } | MInst::Bmi { .. })));

        // Narrow `testw` elision guard: dirty-upper `blsr.l` MUST retain `testw`!
        let test_w = MInst::Test { sz: Sz::W, rn: tmp, rm: tmp };
        assert_eq!(optimize(&[blsr_l, test_w, set(Cc::Ne)]), [blsr_l, test_w, set(Cc::Ne)]);
        // Bounded 16-bit source (e.g. `load.u16` / `vpmovmskb`) -> `blsr.l`: `testw` elides for
        // `E`/`Ne`, but MUST NOT elide for `S`/`Ns` (`cur_bits < 16` is false!).
        let v_in = Reg::vreg(VReg(1));
        let load_u16 = MInst::Load { op: LoadOp::U16, rd: v_in, mem: AMode::Base { base: rr(RDI), disp: 0 } };
        let blsr_u16 = MInst::BmiUn { op: BmiUnOp::Blsr, sz: Sz::L, rd: tmp, rn: v_in };
        assert_eq!(optimize(&[load_u16, blsr_u16, test_w, set(Cc::Ne)]), [load_u16, blsr_u16, set(Cc::Ne)]);
        assert_eq!(optimize(&[load_u16, blsr_u16, test_w, set(Cc::S)]), [load_u16, blsr_u16, test_w, set(Cc::S)]);
    }

    #[test]
    fn wave4_memops_overlap_safety_and_compact_neg1() {
        use crate::X64Isa;
        use forge_codegen::{TargetIsa, Triple};
        let lower_and_emit = |ir: &str| {
            let m = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("{e}\n{ir}"));
            forge_ir::verify::verify_module(&m).unwrap();
            let (_, f) = m.defined_funcs().next().unwrap();
            let isa = X64Isa::new(Triple::parse("x86_64-unknown-linux-gnu").unwrap());
            let mut ctx = forge_codegen::CodegenContext::default();
            let cf = isa.compile_function(&m.decls, f, &mut ctx).unwrap();
            let mut lc = LowerCtx::default();
            let feat = crate::X86Features::of(&m.decls, f);
            lc.set_features(feat, false, false);
            crate::lower::Lower { f, decls: &m.decls, c: &mut lc, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
            (lc.insts, cf.code)
        };

        // 1. Under `-Oz`, non-overlapping 64B memcpy lowers to `RepMovsb` (`f3 a4`),
        //    whereas 64B memmove MUST NOT lower to `RepMovsb` (overlap safety!).
        let (cpy_oz, cpy_oz_code) = lower_and_emit(
            "func @cpy_oz(i64, i64) export {\n  opt_size z\nblock0(dst: i64, src: i64):\n  n = iconst.i64 64\n  memcpy dst, src, n\n  return\n}\n",
        );
        assert!(cpy_oz.iter().any(|i| matches!(i, MInst::RepMovsb)), "expected RepMovsb under -Oz: {cpy_oz:?}");
        assert!(cpy_oz_code.windows(2).any(|w| w == [0xF3, 0xA4]), "expected f3 a4 bytes: {cpy_oz_code:02x?}");

        let (mov_oz, mov_oz_code) = lower_and_emit(
            "func @mov_oz(i64, i64) export {\n  opt_size z\nblock0(dst: i64, src: i64):\n  n = iconst.i64 64\n  memmove dst, src, n\n  return\n}\n",
        );
        assert!(!mov_oz.iter().any(|i| matches!(i, MInst::RepMovsb)), "memmove must NEVER emit RepMovsb: {mov_oz:?}");
        assert!(!mov_oz_code.windows(2).any(|w| w == [0xF3, 0xA4]), "memmove must NEVER emit f3 a4: {mov_oz_code:02x?}");

        // 2. Under `-Oz`, 64B non-zero memset lowers to `RepStosb` (`f3 aa`).
        let (set_oz, set_oz_code) = lower_and_emit(
            "func @set_oz(i64) export {\n  opt_size z\nblock0(dst: i64):\n  v = iconst.i8 90\n  n = iconst.i64 64\n  memset dst, v, n\n  return\n}\n",
        );
        assert!(set_oz.iter().any(|i| matches!(i, MInst::RepStosb)), "expected RepStosb under -Oz: {set_oz:?}");
        assert!(set_oz_code.windows(2).any(|w| w == [0xF3, 0xAA]), "expected f3 aa bytes: {set_oz_code:02x?}");

        // 3. Under `-O3`, 64B zero memset lowers to `MemKind::SetZero` (vector zero stores).
        let (zero_o3, zero_o3_code) = lower_and_emit(
            "func @zero_o3(i64) export {\nblock0(dst: i64):\n  v = iconst.i8 0\n  n = iconst.i64 64\n  memset dst, v, n\n  return\n}\n",
        );
        assert!(
            zero_o3.iter().any(|i| matches!(i, MInst::MemInline { kind: MemKind::SetZero, len: 64, .. })),
            "expected MemKind::SetZero: {zero_o3:?}",
        );
        // Must contain `0f 11` (movups store) and NOT `f3 aa` (rep stosb).
        assert!(zero_o3_code.windows(2).any(|w| w == [0x0F, 0x11]), "expected movups zero stores: {zero_o3_code:02x?}");
        assert!(!zero_o3_code.windows(2).any(|w| w == [0xF3, 0xAA]));

        // 4. Under `-Oz` in a frameless leaf (`!can_push_pop`), `movq $-1, %rax` encodes as 4-byte `or $-1, %rax` (`48 83 c8 ff`).
        let (_, neg1_oz_code) = lower_and_emit(
            "func @neg1_oz() -> i64 export {\n  opt_size z\nblock0:\n  v = iconst.i64 -1\n  return v\n}\n",
        );
        assert_eq!(neg1_oz_code, [0x48, 0x83, 0xC8, 0xFF, 0xC3], "expected `or rax, -1; ret`: {neg1_oz_code:02x?}");
    }

    #[test]
    fn wave5_const_store_merge_cdqe_and_sbb_setcc() {
        let p = Reg::vreg(forge_codegen::VReg(0));
        let base = |disp| AMode::Base { base: p, disp };
        let st = |sz, imm, disp| MInst::StoreImm { sz, imm, mem: base(disp) };

        // 1. 4x consecutive byte stores coalesce through B+B->W and W+W->L into one L store.
        let b4 = [st(Sz::B, 0x11, 0), st(Sz::B, 0x22, 1), st(Sz::B, 0x33, 2), st(Sz::B, 0x44, 3)];
        assert_eq!(optimize(&b4, &[]), [st(Sz::L, 0x4433_2211u32 as i32, 0)]);

        // 2. Sign-extended L+L -> Q merges (pos, 0) and (neg, -1), but REJECTS (i32::MIN, 0)!
        assert_eq!(optimize(&[st(Sz::L, 0x1234, 8), st(Sz::L, 0, 12)], &[]), [st(Sz::Q, 0x1234, 8)]);
        assert_eq!(optimize(&[st(Sz::L, -5, 8), st(Sz::L, -1, 12)], &[]), [st(Sz::Q, -5, 8)]);
        let bad_ll = [st(Sz::L, i32::MIN, 8), st(Sz::L, 0, 12)];
        assert_eq!(optimize(&bad_ll, &[]), bad_ll, "must not sign-extend high bit into hi=0");

        // 3. 4x W(0) + Q(0) coalesce into Q(0)+Q(0) and then VConst(0) + Store(V128)!
        let z16 = [st(Sz::W, 0, 0), st(Sz::W, 0, 2), st(Sz::W, 0, 4), st(Sz::W, 0, 6), st(Sz::Q, 0, 8)];
        let opt_z16 = optimize(&z16, &[]);
        assert!(opt_z16.iter().any(|i| matches!(i, MInst::Store { op: StoreOp::V128, .. })), "{opt_z16:?}");
        assert!(!opt_z16.iter().any(|i| matches!(i, MInst::StoreImm { .. })), "{opt_z16:?}");

        // 4. Intervening load blocks store coalescing.
        let blocked = [st(Sz::B, 1, 0), MInst::Load { op: LoadOp::U8, rd: rr(RAX), mem: base(0) }, st(Sz::B, 2, 1)];
        assert_eq!(optimize(&blocked, &[]), blocked);

        // 5. `sext.i64` of `%eax -> %rax` emits 2-byte `cdqe` (`48 98`).
        let cdqe = encode_inst(&MInst::Ext { signed: true, from: Sz::L, to: Sz::Q, rd: rr(RAX), rn: rr(RAX) }, false).unwrap();
        assert_eq!(cdqe, [0x48, 0x98], "expected cdqe: {cdqe:02x?}");

        // 6. `Setcc(Cc::B / Cc::Ae)` emits 4-byte `sbb; neg/inc` when flags are dead,
        //    and preserves flags (`setb/setae; movzx`) when flags are live.
        let setb_dead = encode_inst(&MInst::Setcc { cc: Cc::B, rd: rr(RAX) }, false).unwrap();
        assert_eq!(setb_dead.len(), 4, "expected 4-byte `sbb eax, eax; neg eax`: {setb_dead:02x?}");
        let setae_dead = encode_inst(&MInst::Setcc { cc: Cc::Ae, rd: rr(RAX) }, false).unwrap();
        assert_eq!(setae_dead.len(), 4, "expected 4-byte `sbb eax, eax; inc eax`: {setae_dead:02x?}");
        let setb_live = encode_inst(&MInst::Setcc { cc: Cc::B, rd: rr(RAX) }, true).unwrap();
        assert_eq!(setb_live.len(), 6, "expected 6-byte `setb al; movzx eax, al`: {setb_live:02x?}");
    }

    #[test]
    fn wave6_avx_fneg_dec_narrow_test_and_lea_index() {
        use crate::X64Isa;
        use forge_codegen::{TargetIsa, Triple};
        let compile_fn = |ir: &str| {
            let m = forge_ir::parse::parse_module(ir).unwrap_or_else(|e| panic!("{e}\n{ir}"));
            forge_ir::verify::verify_module(&m).unwrap();
            let (_, f) = m.defined_funcs().next().unwrap();
            let isa = X64Isa::new(Triple::parse("x86_64-unknown-linux-gnu").unwrap());
            let mut ctx = forge_codegen::CodegenContext::default();
            let cf = isa.compile_function(&m.decls, f, &mut ctx).unwrap();
            let mut lc = LowerCtx::default();
            let feat = crate::X86Features::of(&m.decls, f);
            lc.set_features(feat, false, false);
            crate::lower::Lower { f, decls: &m.decls, c: &mut lc, darwin: false, cur_block: 0, cur_pos: 0 }.run().unwrap();
            (lc.insts, cf.code)
        };

        // 1. AVX `FNegAbs`: single 3-operand `vxorps/vandps d, xmm15, n` without `vmovaps`.
        //    `fneg(a)` with `rd = xmm0, rn = xmm1` under `+avx` must NOT emit `vmovaps` (`c5 f8 28`).
        let (_, fneg_avx) = compile_fn(
            "func @fneg_second(f64, f64) -> f64 export target_features \"avx\" {\n\
             block0(a: f64, b: f64):\n  r = fneg.f64 b\n  return r\n}\n",
        );
        assert!(!fneg_avx.windows(3).any(|w| w == [0xC5, 0xF8, 0x28]), "unexpected vmovaps in AVX fneg: {fneg_avx:02x?}");
        // Must contain 2-byte `0xC5` VEX `vxorps xmm0, xmm15, xmm1` (`c5 80 57 c1`).
        assert!(fneg_avx.windows(4).any(|w| w == [0xC5, 0x80, 0x57, 0xC1]), "expected 4-byte 0xC5 vxorps: {fneg_avx:02x?}");

        // 2. Non-carry-live `dec` vs carry-live `sub $1`:
        //    `dec %rdi; je ...` (3-byte `48 ff cf`, no `48 83 ef 01` or `48 83 c7 ff`).
        let (_, dec_eq) = compile_fn(
            "func @dec_eq(i64) -> i64 export {\n\
             block0(n: i64):\n  one = iconst.i64 1\n  m = isub n, one\n  z = iconst.i64 0\n  c = icmp eq m, z\n  brif c, block1, block2\n\
             block1:\n  return z\n\
             block2:\n  return m\n}\n",
        );
        assert!(dec_eq.windows(3).any(|w| w == [0x48, 0xFF, 0xCF]), "expected 3-byte `dec rdi` (`48 ff cf`): {dec_eq:02x?}");

        //    Carry-live `carry_live_after` MUST return true for `Cc::B` / `Adc` and false for `Cc::E` / `Cc::L`.
        let r0 = rr(RAX);
        assert!(!carry_live_after(&[MInst::CondBr { cc: Cc::E, taken: 1, not_taken: 2 }], &[false], 0, 1));
        assert!(!carry_live_after(&[MInst::CondBr { cc: Cc::L, taken: 1, not_taken: 2 }], &[false], 0, 1));
        assert!(carry_live_after(&[MInst::CondBr { cc: Cc::B, taken: 1, not_taken: 2 }], &[false], 0, 1));
        assert!(carry_live_after(&[MInst::AluImm { op: AluOp::Adc, sz: Sz::Q, flags: false, rd: r0, rn: r0, imm: 0 }], &[false], 0, 1));

        // 3. Narrow-width `testb` elision after `xor $1, bool` (and safety rejection when upper bits are unknown):
        let v0 = Reg::vreg(VReg(0));
        let v1 = Reg::vreg(VReg(1));
        let v2 = Reg::vreg(VReg(2));
        let bool_xor_testb = [
            MInst::Setcc { cc: Cc::E, rd: v0 },
            MInst::AluImm { op: AluOp::Xor, sz: Sz::L, flags: false, rd: v1, rn: v0, imm: 1 },
            MInst::Test { sz: Sz::B, rn: v1, rm: v1 },
            MInst::CondBr { cc: Cc::Ne, taken: 1, not_taken: 2 },
        ];
        let opt_bool = optimize(&bool_xor_testb, &[]);
        assert!(!opt_bool.iter().any(|i| matches!(i, MInst::Test { .. })), "expected testb elided after bool xor $1: {opt_bool:?}");
        assert!(opt_bool.iter().any(|i| matches!(i, MInst::AluImm { op: AluOp::Xor, flags: true, .. })));

        // Unknown-width `v2` (`widths = 64`): `xor $1, v2` may have bits 8..31 set -> MUST keep `testb`!
        let wide_xor_testb = [
            MInst::AluImm { op: AluOp::Xor, sz: Sz::L, flags: false, rd: v1, rn: v2, imm: 1 },
            MInst::Test { sz: Sz::B, rn: v1, rm: v1 },
            MInst::CondBr { cc: Cc::Ne, taken: 1, not_taken: 2 },
        ];
        let opt_wide = optimize(&wide_xor_testb, &[]);
        assert!(opt_wide.iter().any(|i| matches!(i, MInst::Test { sz: Sz::B, .. })), "must keep testb when upper bits unknown: {opt_wide:?}");

        // 4. Single-instruction `lea` for `(x << 2) + 8`, `(x << 3) - 16`, and `(x * 5) + 12`,
        //    while `(x << 2) - i32::MIN` MUST NOT wrap-negate `i32::MIN`.
        let (shl2_add8, _) = compile_fn(
            "func @shl2_add8(i64) -> i64 export {\n\
             block0(x: i64):\n  k = iconst.i64 2\n  s = ishl x, k\n  d = iconst.i64 8\n  r = iadd s, d\n  return r\n}\n",
        );
        assert!(shl2_add8.iter().any(|i| matches!(i, MInst::LeaIndex { sz: Sz::Q, shift: 2, disp: 8, .. })), "{shl2_add8:?}");
        assert!(!shl2_add8.iter().any(|i| matches!(i, MInst::ShiftImm { .. })));

        let (mul5_sub12, _) = compile_fn(
            "func @mul5_sub12(i64) -> i64 export {\n\
             block0(x: i64):\n  k = iconst.i64 5\n  p = imul x, k\n  d = iconst.i64 12\n  r = isub p, d\n  return r\n}\n",
        );
        assert!(
            mul5_sub12.iter().any(|i| matches!(i, MInst::Lea { sz: Sz::Q, mem: AMode::Index { shift: 2, disp: -12, .. }, .. })),
            "{mul5_sub12:?}",
        );

        let (sub_min, _) = compile_fn(
            "func @sub_i32_min(i64) -> i64 export {\n\
             block0(x: i64):\n  k = iconst.i64 2\n  s = ishl x, k\n  d = iconst.i64 -2147483648\n  r = isub s, d\n  return r\n}\n",
        );
        assert!(!sub_min.iter().any(|i| matches!(i, MInst::LeaIndex { .. })), "must not negate i32::MIN into LeaIndex: {sub_min:?}");
    }

    #[test]
    fn gap_closure_avx_reuse_and_oz_push_pop_cfi() {
        use forge_codegen::{TargetIsa, Triple};
        // 1. AVX 3-operand VEX instructions drop the destructive two-address hint
        //    under `avx == true` while preserving it under SSE2 (`avx == false`).
        let valu = MInst::VAlu { op: sse::ADDSD, comm: true, rd: rr(xmm(0)), rn: rr(xmm(1)), rm: rr(xmm(2)) };
        assert!(valu.wants_reuse_for(false));
        assert!(!valu.wants_reuse_for(true));
        let fneg = MInst::FNegAbs { abs: false, sz: FSz::D, rd: rr(xmm(0)), rn: rr(xmm(1)) };
        assert!(fneg.wants_reuse_for(false));
        assert!(!fneg.wants_reuse_for(true));
        let fma = MInst::Fma { op: FmaOp::Fmadd, kind: FmaKind::Sd, rd: rr(xmm(0)), ra: rr(xmm(1)), rb: rr(xmm(2)), rc: rr(xmm(3)) };
        assert!(fma.wants_reuse_for(true), "FMA remains destructive under AVX");

        // 2. Frameless non-red-zone `-Oz` leaf (`160 B` slot -> `!fp, needs_frame, !red_zone`)
        //    emits 3B `push imm8; pop r64` (`6a 07 58`) AND records paired DWARF
        //    `DW_CFA_def_cfa_offset` (`0x0e`) rows (+8 / -8).
        let ir = "func @oz_frameless(i64) -> i64 export {\n  opt_size z\n  ss0 = slot 160 align 8\n\
                  block0(x: i64):\n  p = stack_addr ss0\n  store.i64 x, p\n  c = iconst.i64 7\n  return c\n}\n";
        let m = forge_ir::parse::parse_module(ir).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        let (_, f) = m.defined_funcs().next().unwrap();
        let isa = crate::X64Isa::new(Triple::parse("x86_64-unknown-linux-gnu").unwrap());
        let mut ctx = forge_codegen::CodegenContext::default();
        let cf = isa.compile_function(&m.decls, f, &mut ctx).unwrap();
        assert!(cf.code.windows(2).any(|w| w == [0x6A, 0x07]), "expected push 7; pop r64: {:02x?}", cf.code);
        let UnwindInfo::DwarfCfi(cfi) = &cf.unwind else { panic!("expected DwarfCfi, got {:?}", cf.unwind) };
        assert!(cfi.iter().filter(|&&b| b == 0x0E).count() >= 3, "expected prologue + paired push/pop DW_CFA_def_cfa_offset rows: {:02x?}", cfi);
    }

    #[test]
    fn wave8_forward_dead_copies_and_u8_u32_tracking() {
        use forge_codegen::PRegSet;
        let mut lc = LowerCtx::default();
        let call_ci = lc.call_infos.len() as u32;
        lc.call_infos.push(CallInfo {
            uses: PRegSet::EMPTY.with(RDI).with(RSI),
            defs: PRegSet::EMPTY.with(RAX),
            clobbers: PRegSet::EMPTY.with(RAX).with(RCX).with(RDX).with(RSI).with(RDI),
            ..CallInfo::default()
        });
        let ret_ci = lc.call_infos.len() as u32;
        lc.call_infos.push(CallInfo {
            uses: PRegSet::EMPTY.with(RAX),
            ..CallInfo::default()
        });
        let callee_saved = PRegSet::EMPTY.with(RBX).with(R12);

        // 1. Multi-arg forwarding: `mov $42, %rcx; lea [rbp-16], %rax; mov %rax, %rdi; mov %rcx, %rsi; call`
        //    forwards BOTH `%rcx -> %rsi` and `%rax -> %rdi` (both clobbered by `call`).
        lc.insts = vec![
            MInst::MovImm { sz: Sz::L, rd: rr(RCX), value: 42 },
            MInst::Lea { sz: Sz::Q, rd: rr(RAX), mem: AMode::Base { base: rr(RBP), disp: -16 } },
            MInst::Mov { rd: rr(RDI), rm: rr(RAX) },
            MInst::Mov { rd: rr(RSI), rm: rr(RCX) },
            MInst::Call { target: RelocTarget::Func(forge_ir::FuncId(0)), info: call_ci },
            MInst::Ret { info: ret_ci },
        ];
        lc.mblocks.push(crate::lower::MBlock {
            id: 0,
            cold: false,
            sunk: false,
            ir_block: NONE,
            shared_tail: false,
            start: 0,
            end: lc.insts.len() as u32,
            params: (0, 0),
            args: (0, 0),
        });
        let mut edits = Vec::new();
        forward_dead_copies(&mut lc, &mut edits, callee_saved);
        assert_eq!(lc.insts[0], MInst::MovImm { sz: Sz::L, rd: rr(RSI), value: 42 });
        assert_eq!(lc.insts[1], MInst::Lea { sz: Sz::Q, rd: rr(RDI), mem: AMode::Base { base: rr(RBP), disp: -16 } });
        assert_eq!(lc.insts[2], MInst::Mov { rd: rr(RDI), rm: rr(RDI) });
        assert_eq!(lc.insts[3], MInst::Mov { rd: rr(RSI), rm: rr(RSI) });

        // 1b. RA-edit forwarding: `mov $22, %rcx` + `Edit(gap=1: Reg(RCX) -> Reg(RDX))` before `Call`
        //     forwards `%rcx -> %rdx` and deletes the edit; multi-reader edit MUST NOT forward.
        lc.insts = vec![
            MInst::MovImm { sz: Sz::L, rd: rr(RCX), value: 22 },
            MInst::Call { target: RelocTarget::Func(forge_ir::FuncId(0)), info: call_ci },
            MInst::Ret { info: ret_ci },
        ];
        lc.mblocks[0].end = lc.insts.len() as u32;
        edits = vec![forge_codegen::Edit { gap: 1, from: Loc::Reg(RCX), to: Loc::Reg(RDX), class: RegClass::Int }];
        forward_dead_copies(&mut lc, &mut edits, callee_saved);
        assert_eq!(lc.insts[0], MInst::MovImm { sz: Sz::L, rd: rr(RDX), value: 22 });
        assert!(edits.is_empty(), "forwarded RA edit should be removed: {edits:?}");

        lc.insts = vec![
            MInst::MovImm { sz: Sz::L, rd: rr(RAX), value: 1 },
            MInst::Call { target: RelocTarget::Func(forge_ir::FuncId(0)), info: call_ci },
            MInst::Ret { info: ret_ci },
        ];
        lc.mblocks[0].end = lc.insts.len() as u32;
        edits = vec![
            forge_codegen::Edit { gap: 1, from: Loc::Reg(RAX), to: Loc::Reg(RDX), class: RegClass::Int },
            forge_codegen::Edit { gap: 1, from: Loc::Reg(RAX), to: Loc::Reg(RCX), class: RegClass::Int },
        ];
        forward_dead_copies(&mut lc, &mut edits, callee_saved);
        assert_eq!(lc.insts[0], MInst::MovImm { sz: Sz::L, rd: rr(RAX), value: 1 }, "fan-out edit must not forward");
        assert_eq!(edits.len(), 2);

        // 2. Live source after copy MUST NOT be forwarded (`rax` is returned by `Ret`).
        lc.insts = vec![
            MInst::MovImm { sz: Sz::L, rd: rr(RAX), value: 7 },
            MInst::Mov { rd: rr(RDI), rm: rr(RAX) },
            MInst::Ret { info: ret_ci },
        ];
        lc.mblocks[0].end = lc.insts.len() as u32;
        edits.clear();
        forward_dead_copies(&mut lc, &mut edits, callee_saved);
        assert_eq!(lc.insts[0], MInst::MovImm { sz: Sz::L, rd: rr(RAX), value: 7 });
        assert_eq!(lc.insts[1], MInst::Mov { rd: rr(RDI), rm: rr(RAX) });

        // 3. Callee-saved source before `Call` in an `Invoke` block MUST NOT look past `Call`.
        lc.insts = vec![
            MInst::MovImm { sz: Sz::L, rd: rr(RBX), value: 9 },
            MInst::Mov { rd: rr(RDI), rm: rr(RBX) },
            MInst::Call { target: RelocTarget::Func(forge_ir::FuncId(0)), info: call_ci },
            MInst::MovImm { sz: Sz::L, rd: rr(RBX), value: 0 },
            MInst::Invoke { normal: 1, pad: 2, catch: false, noreturn: false },
        ];
        lc.mblocks[0].end = lc.insts.len() as u32;
        forward_dead_copies(&mut lc, &mut edits, callee_saved);
        assert_eq!(lc.insts[0], MInst::MovImm { sz: Sz::L, rd: rr(RBX), value: 9 });
        assert_eq!(lc.insts[1], MInst::Mov { rd: rr(RDI), rm: rr(RBX) });

        // 4. `u8_regs` / `u32_regs` tracking elides redundant `Ext` and `Setcc`'s `movzbl`,
        //    and clears cleanly on 64-bit `LoadOp::Q64`.
        let frame = Frame {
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
            needs_frame: false,
            red_zone: false,
            fp: false,
            fp_bias: 0,
            saved: Vec::new(),
            saved_xmm: Vec::new(),
            locals: 0,
            realign: 0,
            spill_off: Vec::new(),
            funclet: false,
            parent_slots: Vec::new(),
            unwind_help: None,
        };
        let mut code = Vec::new();
        let mut seh = Vec::new();
        let mut pe = 0u32;
        let mut cfi = Vec::new();
        let mut lines = Vec::new();
        let mut vt = Vec::new();
        let mut jt = Vec::new();
        let mut fixups = Vec::new();
        let mut relocs = Vec::new();
        let mut pool = Vec::new();
        let mut pool_fix = Vec::new();
        let mut ub = Vec::new();
        let mut co = Vec::new();
        let mut ap = Vec::new();
        let mut em = Emitter {
            seh_record: &mut seh,
            prologue_end: &mut pe,
            cfi_rows: &mut cfi,
            insts: &[],
            infos: &[],
            asm: &[],
            call_locs: &[],
            inst_locs: &[],
            cur_row: 0,
            lines: &mut lines,
            remat_def: &[],
            table_values: &[],
            short_tables: false,
            consts512: &[],
            consts256: &[],
            value_tables: &mut vt,
            jt_tables: &mut jt,
            code: &mut code,
            fixups: &mut fixups,
            relocs: &mut relocs,
            pool: &mut pool,
            pool_fix: &mut pool_fix,
            unwind_barriers: &mut ub,
            call_offs: &mut co,
            asm_pads: &mut ap,
            frame: &frame,
            slot_off: &[],
            bound: vec![NONE; 4],
            scratch_busy: false,
            gap_flags_live: true,
            xscratch_busy: false,
            xscratch_mask: None,
            vpermb_mask: None,
            compress_mask: None,
            r11_const: None,
            zero_regs: 0,
            u8_regs: 0,
            u32_regs: 0,
            reg_const: [None; 16],
            reg_eq: [0; 16],
            last_flags: None,
            zero_hi64_xmms: 0,
        zero_hi128_xmms: 0,
        vec_eq: [0; 16],
        zero_xmms: 0,
            rsp_bias: 0,
            num_insts: 0,
            darwin: false,
            last_call: (NONE, 0),
            call_sites: Vec::new(),
            short_br: &[],
            br_ord: 0,
            trap_at: NONE,
            epilogue_at: NONE,
            epilogue_len: 0,
            epilogue_vzero_at: NONE,
            epilogue_vzero_len: 0,
            dirty_upper: false,
            cold: false,
            cur_src_block: NONE,
            dead_end: NONE,
            setcc_zeroed: false,
            last_spill: None,
            in_pre_prologue: false,
            min_size: false,
            loop_header_of: &mut [],
            label_falls_in: &mut [],
            loop_of: &[],
            loop_parent: &[],
            u64tof_stubs: Vec::new(),
            fminmax_stubs: Vec::new(),
            ftoint_stubs: Vec::new(),
            allow_cold_stubs: false,
            entry_tests: &[],
            last_fuse_start: NONE,
            last_fuse_end: NONE,
            carry_live: true,
        };
        let ld32 = MInst::Load { op: LoadOp::U32, rd: rr(R8), mem: AMode::Base { base: rr(RDI), disp: 12 } };
        em.emit_inst(&ld32, NONE, &[], &[], false).unwrap();
        em.update_zero_after_inst(&ld32);
        let len_after_ld32 = em.code.len();
        let zext32 = MInst::Ext { signed: false, from: Sz::L, to: Sz::Q, rd: rr(R8), rn: rr(R8) };
        em.emit_inst(&zext32, NONE, &[], &[], false).unwrap();
        em.update_zero_after_inst(&zext32);
        assert_eq!(em.code.len(), len_after_ld32, "self mov r8d, r8d after Load(U32) must elide");

        let ld8 = MInst::Load { op: LoadOp::U8, rd: rr(RAX), mem: AMode::Base { base: rr(RDI), disp: 0 } };
        em.emit_inst(&ld8, NONE, &[], &[], false).unwrap();
        em.update_zero_after_inst(&ld8);
        let len_after_ld8 = em.code.len();
        let set_e = MInst::Setcc { cc: Cc::E, rd: rr(RAX) };
        em.emit_inst(&set_e, NONE, &[], &[], false).unwrap();
        em.update_zero_after_inst(&set_e);
        assert_eq!(em.code.len() - len_after_ld8, 3, "Setcc on known-u8 reg must emit 3B `sete al` without `movzbl`");

        // 64-bit load MUST clear u32_regs/u8_regs so a subsequent Ext is NOT elided.
        let ld64 = MInst::Load { op: LoadOp::Q64, rd: rr(R8), mem: AMode::Base { base: rr(RDI), disp: 0 } };
        em.emit_inst(&ld64, NONE, &[], &[], false).unwrap();
        em.update_zero_after_inst(&ld64);
        let len_after_ld64 = em.code.len();
        em.emit_inst(&zext32, NONE, &[], &[], false).unwrap();
        assert!(em.code.len() > len_after_ld64, "Ext after 64-bit load must NOT be elided");

        // 5. Wave 9.4 `reg_const` tracking: self-elide identical MovImm, copy-from-reg on second GPR,
        //    and invalidate cleanly when register is overwritten.
        em.reset_gpr_state();
        let mi1 = MInst::MovImm { sz: Sz::L, rd: rr(RAX), value: 0x1234 };
        em.emit_inst(&mi1, NONE, &[], &[], false).unwrap();
        em.update_zero_after_inst(&mi1);
        let len1 = em.code.len();
        em.emit_inst(&mi1, NONE, &[], &[], false).unwrap();
        em.update_zero_after_inst(&mi1);
        assert_eq!(em.code.len(), len1, "duplicate MovImm to same GPR must elide");

        let mi2 = MInst::MovImm { sz: Sz::L, rd: rr(RCX), value: 0x1234 };
        em.emit_inst(&mi2, NONE, &[], &[], false).unwrap();
        em.update_zero_after_inst(&mi2);
        assert_eq!(em.code.len() - len1, 2, "duplicate MovImm to other low GPR must emit 2B `mov eax, ecx`");

        // 6. Wave 9.3 `last_flags`: duplicate `Cmp` elides, and writing an operand invalidates `last_flags`.
        let cmp = MInst::Cmp { sz: Sz::Q, rn: rr(RDI), rm: rr(RSI) };
        em.emit_inst(&cmp, NONE, &[], &[], false).unwrap();
        em.update_zero_after_inst(&cmp);
        let len_cmp = em.code.len();
        em.emit_inst(&cmp, NONE, &[], &[], false).unwrap();
        em.update_zero_after_inst(&cmp);
        assert_eq!(em.code.len(), len_cmp, "duplicate Cmp must elide");

        let clob_rdi = MInst::MovImm { sz: Sz::L, rd: rr(RDI), value: 99 };
        em.emit_inst(&clob_rdi, NONE, &[], &[], true).unwrap();
        em.update_zero_after_inst(&clob_rdi);
        let len_clob = em.code.len();
        em.emit_inst(&cmp, NONE, &[], &[], false).unwrap();
        em.update_zero_after_inst(&cmp);
        assert!(em.code.len() > len_clob, "Cmp after modifying RDI must NOT elide");
    }

    #[test]
    fn wave26_spill_reload_forwarding() {
        let rr = Reg::preg;
        let frame = Frame {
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
            needs_frame: false,
            red_zone: false,
            fp: false,
            fp_bias: 0,
            saved: Vec::new(),
            saved_xmm: Vec::new(),
            locals: 0,
            realign: 0,
            spill_off: vec![16, 24],
            funclet: false,
            parent_slots: Vec::new(),
            unwind_help: None,
        };
        let mut code = Vec::new();
        let mut seh = Vec::new();
        let mut pe = 0u32;
        let mut cfi = Vec::new();
        let mut lines = Vec::new();
        let mut vt = Vec::new();
        let mut jt = Vec::new();
        let mut fixups = Vec::new();
        let mut relocs = Vec::new();
        let mut pool = Vec::new();
        let mut pool_fix = Vec::new();
        let mut ub = Vec::new();
        let mut co = Vec::new();
        let mut ap = Vec::new();
        let mut em = Emitter {
            seh_record: &mut seh,
            prologue_end: &mut pe,
            cfi_rows: &mut cfi,
            insts: &[],
            infos: &[],
            asm: &[],
            call_locs: &[],
            inst_locs: &[],
            cur_row: 0,
            lines: &mut lines,
            remat_def: &[],
            table_values: &[],
            short_tables: false,
            consts512: &[],
            consts256: &[],
            value_tables: &mut vt,
            jt_tables: &mut jt,
            code: &mut code,
            fixups: &mut fixups,
            relocs: &mut relocs,
            pool: &mut pool,
            pool_fix: &mut pool_fix,
            unwind_barriers: &mut ub,
            call_offs: &mut co,
            asm_pads: &mut ap,
            frame: &frame,
            slot_off: &[],
            bound: vec![NONE; 4],
            scratch_busy: false,
            gap_flags_live: true,
            xscratch_busy: false,
            xscratch_mask: None,
            vpermb_mask: None,
            compress_mask: None,
            r11_const: None,
            zero_regs: 0,
            u8_regs: 0,
            u32_regs: 0,
            reg_const: [None; 16],
            reg_eq: [0; 16],
            last_flags: None,
            zero_hi64_xmms: 0,
        zero_hi128_xmms: 0,
        vec_eq: [0; 16],
        zero_xmms: 0,
            rsp_bias: 0,
            num_insts: 0,
            darwin: false,
            last_call: (NONE, 0),
            call_sites: Vec::new(),
            short_br: &[],
            br_ord: 0,
            trap_at: NONE,
            epilogue_at: NONE,
            epilogue_len: 0,
            epilogue_vzero_at: NONE,
            epilogue_vzero_len: 0,
            dirty_upper: false,
            cold: false,
            cur_src_block: NONE,
            dead_end: NONE,
            setcc_zeroed: false,
            last_spill: None,
            in_pre_prologue: false,
            min_size: false,
            loop_header_of: &mut [],
            label_falls_in: &mut [],
            loop_of: &[],
            loop_parent: &[],
            u64tof_stubs: Vec::new(),
            fminmax_stubs: Vec::new(),
            ftoint_stubs: Vec::new(),
            allow_cold_stubs: false,
            entry_tests: &[],
            last_fuse_start: NONE,
            last_fuse_end: NONE,
            carry_live: true,
        };

        let _ = rr;
        let ld_rdi_slot0: [u8; 5] = [0x48, 0x8B, 0x7C, 0x24, 0x10]; // mov rdi, [rsp+0x10]
        // 1. `mov [s0], rbx; mov rdi, [s0]` -> `mov [s0], rbx; mov rdi, rbx`.
        em.emit_edit(Loc::Reg(RBX), Loc::Stack(0), RegClass::Int).unwrap();
        let st = em.code.len();
        em.emit_edit(Loc::Stack(0), Loc::Reg(RDI), RegClass::Int).unwrap();
        assert_eq!(&em.code[st..], &[0x48, 0x89, 0xDF], "reload forwards from the spilled register");
        assert_ne!(em.reg_eq[RDI.0 as usize] & (1u16 << RBX.0), 0, "rdi == rbx is known");
        // 2. Reload into the spilled register itself: nothing.
        em.reset_gpr_state();
        em.emit_edit(Loc::Reg(RBX), Loc::Stack(0), RegClass::Int).unwrap();
        let st = em.code.len();
        em.emit_edit(Loc::Stack(0), Loc::Reg(RBX), RegClass::Int).unwrap();
        assert_eq!(em.code.len(), st, "reload of the same register is elided");
        // 3. Another slot: a real load.
        em.emit_edit(Loc::Reg(RBX), Loc::Stack(1), RegClass::Int).unwrap();
        let st = em.code.len();
        em.emit_edit(Loc::Stack(0), Loc::Reg(RDI), RegClass::Int).unwrap();
        assert_eq!(&em.code[st..], &ld_rdi_slot0, "a different slot is loaded");
        // 4. Any instruction between the spill and the reload: a real load.
        em.reset_gpr_state();
        em.emit_edit(Loc::Reg(RBX), Loc::Stack(0), RegClass::Int).unwrap();
        let clob = MInst::AluImm { op: AluOp::Add, sz: Sz::Q, flags: false, rd: Reg::preg(RBX), rn: Reg::preg(RBX), imm: 1 };
        em.emit_inst(&clob, NONE, &[], &[], false).unwrap();
        em.update_zero_after_inst(&clob);
        let st = em.code.len();
        em.emit_edit(Loc::Stack(0), Loc::Reg(RDI), RegClass::Int).unwrap();
        assert_eq!(&em.code[st..], &ld_rdi_slot0, "an intervening instruction blocks forwarding");
        // 5. A label bound between them (block start): a real load.
        em.emit_edit(Loc::Reg(RBX), Loc::Stack(0), RegClass::Int).unwrap();
        em.last_spill = None;
        let st = em.code.len();
        em.emit_edit(Loc::Stack(0), Loc::Reg(RDI), RegClass::Int).unwrap();
        assert_eq!(&em.code[st..], &ld_rdi_slot0, "a bound label blocks forwarding");
        // 6. Only the very next edit forwards; a reg-reg edit in between blocks it.
        em.reset_gpr_state();
        em.emit_edit(Loc::Reg(RBX), Loc::Stack(0), RegClass::Int).unwrap();
        em.emit_edit(Loc::Reg(RSI), Loc::Reg(RDX), RegClass::Int).unwrap();
        let st = em.code.len();
        em.emit_edit(Loc::Stack(0), Loc::Reg(RDI), RegClass::Int).unwrap();
        assert_eq!(&em.code[st..], &ld_rdi_slot0, "an intervening edit blocks forwarding");
        // 7. The scratch register (r11) forwards too: `mov rax, r11`.
        em.reset_gpr_state();
        em.scratch_busy = true;
        em.emit_edit(Loc::Scratch, Loc::Stack(0), RegClass::Int).unwrap();
        let st = em.code.len();
        em.emit_edit(Loc::Stack(0), Loc::Reg(RAX), RegClass::Int).unwrap();
        assert_eq!(&em.code[st..], &[0x4C, 0x89, 0xD8], "mov rax, r11");
    }

    #[test]
    fn wave10_reg_eq_width_lea_and_backward_fold() {
        let rr = Reg::preg;
        let frame = Frame {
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
            needs_frame: false,
            red_zone: false,
            fp: false,
            fp_bias: 0,
            saved: Vec::new(),
            saved_xmm: Vec::new(),
            locals: 0,
            realign: 0,
            spill_off: Vec::new(),
            funclet: false,
            parent_slots: Vec::new(),
            unwind_help: None,
        };
        let mut code = Vec::new();
        let mut seh = Vec::new();
        let mut pe = 0u32;
        let mut cfi = Vec::new();
        let mut lines = Vec::new();
        let mut vt = Vec::new();
        let mut jt = Vec::new();
        let mut fixups = Vec::new();
        let mut relocs = Vec::new();
        let mut pool = Vec::new();
        let mut pool_fix = Vec::new();
        let mut ub = Vec::new();
        let mut co = Vec::new();
        let mut ap = Vec::new();
        let mut em = Emitter {
            seh_record: &mut seh,
            prologue_end: &mut pe,
            cfi_rows: &mut cfi,
            insts: &[],
            infos: &[],
            asm: &[],
            call_locs: &[],
            inst_locs: &[],
            cur_row: 0,
            lines: &mut lines,
            remat_def: &[],
            table_values: &[],
            short_tables: false,
            consts512: &[],
            consts256: &[],
            value_tables: &mut vt,
            jt_tables: &mut jt,
            code: &mut code,
            fixups: &mut fixups,
            relocs: &mut relocs,
            pool: &mut pool,
            pool_fix: &mut pool_fix,
            unwind_barriers: &mut ub,
            call_offs: &mut co,
            asm_pads: &mut ap,
            frame: &frame,
            slot_off: &[],
            bound: vec![NONE; 4],
            scratch_busy: false,
            gap_flags_live: true,
            xscratch_busy: false,
            xscratch_mask: None,
            vpermb_mask: None,
            compress_mask: None,
            r11_const: None,
            zero_regs: 0,
            u8_regs: 0,
            u32_regs: 0,
            reg_const: [None; 16],
            reg_eq: [0; 16],
            last_flags: None,
            zero_hi64_xmms: 0,
        zero_hi128_xmms: 0,
        vec_eq: [0; 16],
        zero_xmms: 0,
            rsp_bias: 0,
            num_insts: 0,
            darwin: false,
            last_call: (NONE, 0),
            call_sites: Vec::new(),
            short_br: &[],
            br_ord: 0,
            trap_at: NONE,
            epilogue_at: NONE,
            epilogue_len: 0,
            epilogue_vzero_at: NONE,
            epilogue_vzero_len: 0,
            dirty_upper: false,
            cold: false,
            cur_src_block: NONE,
            dead_end: NONE,
            setcc_zeroed: false,
            last_spill: None,
            in_pre_prologue: false,
            min_size: false,
            loop_header_of: &mut [],
            label_falls_in: &mut [],
            loop_of: &[],
            loop_parent: &[],
            u64tof_stubs: Vec::new(),
            fminmax_stubs: Vec::new(),
            ftoint_stubs: Vec::new(),
            allow_cold_stubs: false,
            entry_tests: &[],
            last_fuse_start: NONE,
            last_fuse_end: NONE,
            carry_live: true,
        };

        // 1. Wave 10.2: `reg_eq` elides reverse and transitive copies, and invalidates on write.
        let m1 = MInst::Mov { rd: rr(RBX), rm: rr(RDI) };
        em.emit_inst(&m1, NONE, &[], &[], false).unwrap();
        em.update_zero_after_inst(&m1);
        let len_after_m1 = em.code.len();
        let m_rev = MInst::Mov { rd: rr(RDI), rm: rr(RBX) };
        em.emit_inst(&m_rev, NONE, &[], &[], false).unwrap();
        em.update_zero_after_inst(&m_rev);
        assert_eq!(em.code.len(), len_after_m1, "back-and-forth `mov rbx, rdi` must elide");

        let m2 = MInst::Mov { rd: rr(R12), rm: rr(RBX) };
        em.emit_inst(&m2, NONE, &[], &[], false).unwrap();
        em.update_zero_after_inst(&m2);
        let len_after_m2 = em.code.len();
        em.emit_edit(Loc::Reg(R12), Loc::Reg(RDI), RegClass::Int).unwrap();
        assert_eq!(em.code.len(), len_after_m2, "transitive edit `r12 -> rdi` must elide");

        let clob_rbx = MInst::AluImm { op: AluOp::Add, sz: Sz::Q, flags: false, rd: rr(RBX), rn: rr(RBX), imm: 1 };
        em.emit_inst(&clob_rbx, NONE, &[], &[], false).unwrap();
        em.update_zero_after_inst(&clob_rbx);
        let len_after_clob = em.code.len();
        em.emit_inst(&m_rev, NONE, &[], &[], false).unwrap();
        assert!(em.code.len() > len_after_clob, "mov after mutating RBX must NOT elide");

        // 2. Wave 10.3: `test esi, esi; cmove esi, eax` keeps `u8_regs` on 32-bit Cmov,
        //    while 32-bit `test` + 64-bit `cmove` MUST NOT assume `u8_regs` (width mismatch!).
        em.reset_gpr_state();
        let set_al = MInst::Setcc { cc: Cc::Be, rd: rr(RAX) };
        em.emit_inst(&set_al, NONE, &[], &[], false).unwrap();
        em.update_zero_after_inst(&set_al);
        let test_esi = MInst::Test { sz: Sz::L, rn: rr(RSI), rm: rr(RSI) };
        em.emit_inst(&test_esi, NONE, &[], &[], false).unwrap();
        em.update_zero_after_inst(&test_esi);
        let cmov32 = MInst::Cmov { sz: Sz::L, cc: Cc::E, rd: rr(RAX), rn: rr(RSI), rm: rr(RAX) };
        em.emit_inst(&cmov32, NONE, &[], &[], false).unwrap();
        em.update_zero_after_inst(&cmov32);
        let len_cmov32 = em.code.len();
        let zext_al = MInst::Ext { signed: false, from: Sz::B, to: Sz::L, rd: rr(RAX), rn: rr(RAX) };
        em.emit_inst(&zext_al, NONE, &[], &[], false).unwrap();
        assert_eq!(em.code.len(), len_cmov32, "movzbl after `test esi,esi; cmove esi,eax` must elide");

        // Negative width-mismatch check: 32-bit `test esi, esi` + 64-bit `cmove rsi, rax` must keep `movzbl`.
        em.reset_gpr_state();
        em.emit_inst(&set_al, NONE, &[], &[], false).unwrap();
        em.update_zero_after_inst(&set_al);
        em.emit_inst(&test_esi, NONE, &[], &[], false).unwrap();
        em.update_zero_after_inst(&test_esi);
        let cmov64 = MInst::Cmov { sz: Sz::Q, cc: Cc::E, rd: rr(RAX), rn: rr(RSI), rm: rr(RAX) };
        em.emit_inst(&cmov64, NONE, &[], &[], false).unwrap();
        em.update_zero_after_inst(&cmov64);
        let len_cmov64 = em.code.len();
        em.emit_inst(&zext_al, NONE, &[], &[], false).unwrap();
        assert!(em.code.len() > len_cmov64, "32-bit test + 64-bit cmove must NOT elide movzbl");

        // 3. Wave 10.3: `shr $56, %rax` sets `u8_regs`, `xor $1, %eax` preserves `u8_regs`,
        //    and cross-reg `Ext(B -> L)` emits 2B `mov eax, ecx` instead of 3B `movzbl al, ecx`.
        em.reset_gpr_state();
        let shr56 = MInst::ShiftImm { op: ShOp::Shr, sz: Sz::Q, rd: rr(RAX), rn: rr(RAX), amt: 56 };
        em.emit_inst(&shr56, NONE, &[], &[], false).unwrap();
        em.update_zero_after_inst(&shr56);
        let xor1 = MInst::AluImm { op: AluOp::Xor, sz: Sz::L, flags: false, rd: rr(RAX), rn: rr(RAX), imm: 1 };
        em.emit_inst(&xor1, NONE, &[], &[], false).unwrap();
        em.update_zero_after_inst(&xor1);
        let len_xor1 = em.code.len();
        em.emit_inst(&zext_al, NONE, &[], &[], false).unwrap();
        assert_eq!(em.code.len(), len_xor1, "movzbl after `shr 56; xor 1` must elide");

        let cross_ext = MInst::Ext { signed: false, from: Sz::B, to: Sz::L, rd: rr(RCX), rn: rr(RAX) };
        em.emit_inst(&cross_ext, NONE, &[], &[], false).unwrap();
        assert_eq!(em.code.len() - len_xor1, 2, "cross-reg zext from known-u8 low reg must emit 2B `mov eax, ecx`");

        // 4. Wave 10.4 Part A: Compact self-`Lea` shrinking (and `last_flags` invalidation).
        em.reset_gpr_state();
        let cmp = MInst::Cmp { sz: Sz::Q, rn: rr(RDI), rm: rr(RSI) };
        em.emit_inst(&cmp, NONE, &[], &[], false).unwrap();
        em.update_zero_after_inst(&cmp);
        assert!(em.last_flags.is_some());
        let lea_inc = MInst::Lea { sz: Sz::Q, rd: rr(RAX), mem: AMode::Base { base: rr(RAX), disp: 1 } };
        let len_before_inc = em.code.len();
        em.emit_inst(&lea_inc, NONE, &[], &[], false).unwrap();
        assert_eq!(em.code.len() - len_before_inc, 3, "`lea 1(%rax), %rax` with dead flags must emit 3B `inc %rax`");
        assert!(em.last_flags.is_none(), "flag-clobbering self-Lea `inc` must invalidate `last_flags`");

        let lea_128 = MInst::Lea { sz: Sz::Q, rd: rr(RAX), mem: AMode::Base { base: rr(RAX), disp: 128 } };
        let len_before_128 = em.code.len();
        em.emit_inst(&lea_128, NONE, &[], &[], false).unwrap();
        assert_eq!(em.code.len() - len_before_128, 4, "`lea 128(%rax), %rax` with dead flags must emit 4B `sub $-128, %rax`");

        let lea_live = em.code.len();
        em.emit_inst(&lea_inc, NONE, &[], &[], true).unwrap();
        assert_eq!(em.code.len() - lea_live, 4, "`lea 1(%rax), %rax` with live flags must remain 4B `lea`");

        // 5. Wave 10.4 Part B: `backward_fold_copies` folds Edit(s -> d) into 3-addr ops and respects barriers.
        let mut lc = LowerCtx::default();
        lc.insts = vec![
            MInst::AluImm { op: AluOp::Add, sz: Sz::Q, flags: false, rd: rr(RDX), rn: rr(RDX), imm: 0x78 },
            MInst::AluImm { op: AluOp::Add, sz: Sz::Q, flags: false, rd: rr(RCX), rn: rr(RCX), imm: 4 },
            MInst::CondBr { cc: Cc::E, taken: 0, not_taken: 0 },
        ];
        lc.mblocks.push(MBlock {
            id: 0,
            start: 0,
            end: 3,
            params: (0, 0),
            args: (0, 0),
            cold: false,
            sunk: false,
            shared_tail: false,
            ir_block: NONE,
        });
        let mut edits = vec![
            // Gap 0: safe fold `RBX -> RDX` into `Add(RDX, RDX, 0x78)` (flags dead at gap 0).
            forge_codegen::Edit { gap: 0, from: Loc::Reg(RBX), to: Loc::Reg(RDX), class: RegClass::Int },
            // Gap 1: flags ARE live after inst 1 (consumed by CondBr at inst 2), so must NOT fold!
            forge_codegen::Edit { gap: 1, from: Loc::Reg(RSI), to: Loc::Reg(RCX), class: RegClass::Int },
        ];
        backward_fold_copies(&mut lc, &mut edits);
        assert_eq!(
            lc.insts[0],
            MInst::AluImm { op: AluOp::Add, sz: Sz::Q, flags: false, rd: rr(RDX), rn: rr(RBX), imm: 0x78 },
            "edit `RBX -> RDX` must fold into 3-addr AddImm when flags are dead"
        );
        assert_eq!(edits.len(), 1, "folded edit must be removed, live-flag edit must stay");
        assert_eq!(edits[0].gap, 1);
        assert_eq!(
            lc.insts[1],
            MInst::AluImm { op: AluOp::Add, sz: Sz::Q, flags: false, rd: rr(RCX), rn: rr(RCX), imm: 4 },
            "edit before live-flag AddImm must NOT fold"
        );
    }

    #[test]
    fn wave11_edit_fwd_memconst_not_and_bitmut() {
        let rr = Reg::preg;
        let callee_saved = forge_codegen::PRegSet::EMPTY.with(RBX).with(R12);

        // 1. Wave 11.1: `forward_dead_edit_copies` forwards `Remat -> RAX` through `Mov(RAX -> RDX)`
        //    before a `Ret` (where caller-saved `RAX` is dead if overwritten by `Ret`? Use `AluImm` def on RAX!).
        let mut lc = LowerCtx::default();
        lc.insts = vec![
            MInst::Mov { rd: rr(RDX), rm: rr(RAX) },
            MInst::MovImm { sz: Sz::L, rd: rr(RAX), value: 0 },
            MInst::Ret { info: 0 },
        ];
        lc.mblocks.push(MBlock {
            id: 0,
            start: 0,
            end: 3,
            params: (0, 0),
            args: (0, 0),
            cold: false,
            sunk: false,
            shared_tail: false,
            ir_block: NONE,
        });
        let mut edits = vec![
            forge_codegen::Edit { gap: 0, from: Loc::Remat(0), to: Loc::Reg(RAX), class: RegClass::Int },
        ];
        forward_dead_edit_copies(&mut lc, &mut edits, &mut [], callee_saved);
        assert_eq!(edits[0].to, Loc::Reg(RDX), "Remat -> RAX before Mov(RAX->RDX) + dead RAX must forward to RDX");
        assert_eq!(lc.insts[0], MInst::Mov { rd: rr(RDX), rm: rr(RDX) }, "forwarded Mov must become self-move no-op");

        // Negative barrier check: a later edit at the same gap reads RAX -> MUST NOT forward!
        lc.insts[0] = MInst::Mov { rd: rr(RDX), rm: rr(RAX) };
        let mut edits_blocked = vec![
            forge_codegen::Edit { gap: 0, from: Loc::Remat(0), to: Loc::Reg(RAX), class: RegClass::Int },
            forge_codegen::Edit { gap: 0, from: Loc::Reg(RAX), to: Loc::Reg(RSI), class: RegClass::Int },
        ];
        forward_dead_edit_copies(&mut lc, &mut edits_blocked, &mut [], callee_saved);
        assert_eq!(edits_blocked[0].to, Loc::Reg(RAX), "same-gap reader of RAX must block forwarding to Mov");
        assert_eq!(lc.insts[0], MInst::Mov { rd: rr(RDX), rm: rr(RAX) });

        // Negative liveness check: `Jump` after `Mov` -> RAX might be live across edge -> MUST NOT forward!
        lc.insts = vec![
            MInst::Mov { rd: rr(RDX), rm: rr(RAX) },
            MInst::Jump { target: 0 },
        ];
        lc.mblocks[0].end = 2;
        let mut edits_live = vec![
            forge_codegen::Edit { gap: 0, from: Loc::Remat(0), to: Loc::Reg(RAX), class: RegClass::Int },
        ];
        forward_dead_edit_copies(&mut lc, &mut edits_live, &mut [], callee_saved);
        assert_eq!(edits_live[0].to, Loc::Reg(RAX), "potentially live RAX across Jump must NOT forward");

        // 2. Wave 11.2 & 11.4: Emitter encoding checks (`CmpMemImm` const reuse, `CmpImm` imm32 reuse,
        //    `Xor(-1) -> Not`, `BitMutImm` 5B encoding).
        let frame = Frame {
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
            needs_frame: false,
            red_zone: false,
            fp: false,
            fp_bias: 0,
            saved: Vec::new(),
            saved_xmm: Vec::new(),
            locals: 0,
            realign: 0,
            spill_off: Vec::new(),
            funclet: false,
            parent_slots: Vec::new(),
            unwind_help: None,
        };
        let mut code = Vec::new();
        let mut seh = Vec::new();
        let mut pe = 0u32;
        let mut cfi = Vec::new();
        let mut lines = Vec::new();
        let mut vt = Vec::new();
        let mut jt = Vec::new();
        let mut fixups = Vec::new();
        let mut relocs = Vec::new();
        let mut pool = Vec::new();
        let mut pool_fix = Vec::new();
        let mut ub = Vec::new();
        let mut co = Vec::new();
        let mut ap = Vec::new();
        let mut em = Emitter {
            seh_record: &mut seh,
            prologue_end: &mut pe,
            cfi_rows: &mut cfi,
            insts: &[],
            infos: &[],
            asm: &[],
            call_locs: &[],
            inst_locs: &[],
            cur_row: 0,
            lines: &mut lines,
            remat_def: &[],
            table_values: &[],
            short_tables: false,
            consts512: &[],
            consts256: &[],
            value_tables: &mut vt,
            jt_tables: &mut jt,
            code: &mut code,
            fixups: &mut fixups,
            relocs: &mut relocs,
            pool: &mut pool,
            pool_fix: &mut pool_fix,
            unwind_barriers: &mut ub,
            call_offs: &mut co,
            asm_pads: &mut ap,
            frame: &frame,
            slot_off: &[],
            bound: vec![NONE; 4],
            scratch_busy: false,
            gap_flags_live: true,
            xscratch_busy: false,
            xscratch_mask: None,
            vpermb_mask: None,
            compress_mask: None,
            r11_const: None,
            zero_regs: 0,
            u8_regs: 0,
            u32_regs: 0,
            reg_const: [None; 16],
            reg_eq: [0; 16],
            last_flags: None,
            zero_hi64_xmms: 0,
        zero_hi128_xmms: 0,
        vec_eq: [0; 16],
        zero_xmms: 0,
            rsp_bias: 0,
            num_insts: 0,
            darwin: false,
            last_call: (NONE, 0),
            call_sites: Vec::new(),
            short_br: &[],
            br_ord: 0,
            trap_at: NONE,
            epilogue_at: NONE,
            epilogue_len: 0,
            epilogue_vzero_at: NONE,
            epilogue_vzero_len: 0,
            dirty_upper: false,
            cold: false,
            cur_src_block: NONE,
            dead_end: NONE,
            setcc_zeroed: false,
            last_spill: None,
            in_pre_prologue: false,
            min_size: false,
            loop_header_of: &mut [],
            label_falls_in: &mut [],
            loop_of: &[],
            loop_parent: &[],
            u64tof_stubs: Vec::new(),
            fminmax_stubs: Vec::new(),
            ftoint_stubs: Vec::new(),
            allow_cold_stubs: false,
            entry_tests: &[],
            last_fuse_start: NONE,
            last_fuse_end: NONE,
            carry_live: true,
        };

        // `CmpMemImm` with known-zero RAX emits 3B `cmp %rax, (%rdi)` instead of 4B `cmpq $0, (%rdi)`.
        let z0 = MInst::MovImm { sz: Sz::L, rd: rr(RAX), value: 0 };
        em.emit_inst(&z0, NONE, &[], &[], false).unwrap();
        em.update_zero_after_inst(&z0);
        let p0 = em.code.len();
        let cmp_mem0 = MInst::CmpMemImm { sz: Sz::Q, mem: AMode::Base { base: rr(RDI), disp: 0 }, imm: 0 };
        em.emit_inst(&cmp_mem0, NONE, &[], &[], true).unwrap();
        assert_eq!(&em.code[p0..], &[0x48, 0x39, 0x07], "CmpMemImm(0) with zero RAX must emit 3B `cmp %rax, (%rdi)`");

        // `CmpImm` with cached 32-bit immediate emits 3B `cmp %rax, %rcx` instead of 7B `cmp $0x123456, %rcx`.
        let kbig = MInst::MovImm { sz: Sz::Q, rd: rr(RAX), value: 0x123456 };
        em.emit_inst(&kbig, NONE, &[], &[], false).unwrap();
        em.update_zero_after_inst(&kbig);
        let p1 = em.code.len();
        let cmp_big = MInst::CmpImm { sz: Sz::Q, rn: rr(RCX), imm: 0x123456 };
        em.emit_inst(&cmp_big, NONE, &[], &[], true).unwrap();
        assert_eq!(em.code.len() - p1, 3, "CmpImm(imm32) with cached GPR must emit 3B `cmp %rax, %rcx`");

        // `AluImm` Xor(-1) with dead flags emits 3B `not %rcx`; with live flags keeps 4B `xor $-1, %rcx`.
        let xor_m1 = MInst::AluImm { op: AluOp::Xor, sz: Sz::Q, flags: false, rd: rr(RCX), rn: rr(RCX), imm: -1 };
        let p2 = em.code.len();
        em.emit_inst(&xor_m1, NONE, &[], &[], false).unwrap();
        assert_eq!(&em.code[p2..], &[0x48, 0xf7, 0xd1], "Xor(-1) with dead flags must emit 3B `not %rcx`");
        let p3 = em.code.len();
        em.emit_inst(&xor_m1, NONE, &[], &[], true).unwrap();
        assert_eq!(em.code.len() - p3, 4, "Xor(-1) with live flags must keep 4B `xor $-1, %rcx`");

        // `BitMutImm` emits exact 5-byte `bts`/`btr`/`btc r64, imm8`.
        let p4 = em.code.len();
        let btc63 = MInst::BitMutImm { op: BitMutOp::Btc, rd: rr(RAX), rn: rr(RAX), bit: 63 };
        em.emit_inst(&btc63, NONE, &[], &[], false).unwrap();
        assert_eq!(&em.code[p4..], &[0x48, 0x0f, 0xba, 0xf8, 0x3f], "BitMutImm::Btc 63 must emit 5B `btc %rax, 63`");
    }

    #[test]
    fn wave12_epilogue_pop_callindmem_and_storeimm() {
        let rr = Reg::preg;
        let callee_saved = forge_codegen::PRegSet::EMPTY.with(RBX).with(R12);

        // 1. Wave 12.1: `fr.locals == 8` epilogue must emit `pop rdi` (0x5F) on SysV
        //    (preserving all 5 `INT_RETS` including `RCX`!) and `pop r11` (0x41 0x5B)
        //    on Linux `extern "win64"` (preserving callee-saved `RDI`).
        for &(fp, win64_abi, expected_pop) in &[
            (false, false, &[0x5Fu8][..]),
            (true, false, &[0x5Fu8][..]),
            (false, true, &[0x41u8, 0x5B][..]),
            (true, true, &[0x41u8, 0x5B][..]),
        ] {
            let frame = Frame {
                win64: false,
                win64_abi,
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
                fp,
                fp_bias: 0,
                saved: vec![RBX],
                saved_xmm: Vec::new(),
                locals: 8,
                realign: 0,
                spill_off: Vec::new(),
                funclet: false,
                parent_slots: Vec::new(),
                unwind_help: None,
            };
            let mut code = Vec::new();
            let mut seh = Vec::new();
            let mut pe = 0u32;
            let mut cfi = Vec::new();
            let mut lines = Vec::new();
            let mut vt = Vec::new();
            let mut jt = Vec::new();
            let mut fixups = Vec::new();
            let mut relocs = Vec::new();
            let mut pool = Vec::new();
            let mut pool_fix = Vec::new();
            let mut ub = Vec::new();
            let mut co = Vec::new();
            let mut ap = Vec::new();
            let mut em = Emitter {
                seh_record: &mut seh,
                prologue_end: &mut pe,
                cfi_rows: &mut cfi,
                insts: &[],
                infos: &[],
                asm: &[],
                call_locs: &[],
                inst_locs: &[],
                cur_row: 0,
                lines: &mut lines,
                remat_def: &[],
                table_values: &[],
                short_tables: false,
                consts512: &[],
                consts256: &[],
                value_tables: &mut vt,
                jt_tables: &mut jt,
                code: &mut code,
                fixups: &mut fixups,
                relocs: &mut relocs,
                pool: &mut pool,
                pool_fix: &mut pool_fix,
                unwind_barriers: &mut ub,
                call_offs: &mut co,
                asm_pads: &mut ap,
                frame: &frame,
                slot_off: &[],
                bound: vec![NONE; 4],
                scratch_busy: false,
                gap_flags_live: true,
                xscratch_busy: false,
                xscratch_mask: None,
                vpermb_mask: None,
                compress_mask: None,
                r11_const: None,
                zero_regs: 0,
                u8_regs: 0,
                u32_regs: 0,
                reg_const: [None; 16],
                reg_eq: [0; 16],
                last_flags: None,
                zero_hi64_xmms: 0,
        zero_hi128_xmms: 0,
        vec_eq: [0; 16],
        zero_xmms: 0,
                rsp_bias: 0,
                num_insts: 0,
                darwin: false,
                last_call: (NONE, 0),
                call_sites: Vec::new(),
                short_br: &[],
                br_ord: 0,
                trap_at: NONE,
                epilogue_at: NONE,
                epilogue_len: 0,
                epilogue_vzero_at: NONE,
                epilogue_vzero_len: 0,
                dirty_upper: false,
                cold: false,
                cur_src_block: NONE,
                dead_end: NONE,
                setcc_zeroed: false,
                last_spill: None,
                in_pre_prologue: false,
                min_size: false,
                loop_header_of: &mut [],
                label_falls_in: &mut [],
                loop_of: &[],
                loop_parent: &[],
                u64tof_stubs: Vec::new(),
                fminmax_stubs: Vec::new(),
                ftoint_stubs: Vec::new(),
                allow_cold_stubs: false,
                entry_tests: &[],
                last_fuse_start: NONE,
                last_fuse_end: NONE,
                carry_live: true,
            };
            em.epilogue(EpilogueKind::Ret);
            assert!(
                em.code.starts_with(expected_pop),
                "fp={fp} win64_abi={win64_abi}: expected prefix {expected_pop:02x?}, got {:02x?}",
                em.code
            );
            assert_ne!(em.code[0], 0x59, "must NEVER emit `pop rcx` (0x59) in Ret epilogue!");
        }

        // 2. Wave 12.2: `MInst::CallIndMem` encoding (non-variadic + variadic with RAX base).
        let infos = vec![
            CallInfo::default(),
            CallInfo { vararg_xmm: Some(2), ..Default::default() },
        ];
        let frame_plain = Frame {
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
            needs_frame: false,
            red_zone: false,
            fp: false,
            fp_bias: 0,
            saved: Vec::new(),
            saved_xmm: Vec::new(),
            locals: 0,
            realign: 0,
            spill_off: Vec::new(),
            funclet: false,
            parent_slots: Vec::new(),
            unwind_help: None,
        };
        let mut code = Vec::new();
        let mut seh = Vec::new();
        let mut pe = 0u32;
        let mut cfi = Vec::new();
        let mut lines = Vec::new();
        let mut vt = Vec::new();
        let mut jt = Vec::new();
        let mut fixups = Vec::new();
        let mut relocs = Vec::new();
        let mut pool = Vec::new();
        let mut pool_fix = Vec::new();
        let mut ub = Vec::new();
        let mut co = Vec::new();
        let mut ap = Vec::new();
        let mut em = Emitter {
            seh_record: &mut seh,
            prologue_end: &mut pe,
            cfi_rows: &mut cfi,
            insts: &[],
            infos: &infos,
            asm: &[],
            call_locs: &[],
            inst_locs: &[],
            cur_row: 0,
            lines: &mut lines,
            remat_def: &[],
            table_values: &[],
            short_tables: false,
            consts512: &[],
            consts256: &[],
            value_tables: &mut vt,
            jt_tables: &mut jt,
            code: &mut code,
            fixups: &mut fixups,
            relocs: &mut relocs,
            pool: &mut pool,
            pool_fix: &mut pool_fix,
            unwind_barriers: &mut ub,
            call_offs: &mut co,
            asm_pads: &mut ap,
            frame: &frame_plain,
            slot_off: &[],
            bound: vec![NONE; 4],
            scratch_busy: false,
            gap_flags_live: true,
            xscratch_busy: false,
            xscratch_mask: None,
            vpermb_mask: None,
            compress_mask: None,
            r11_const: None,
            zero_regs: 0,
            u8_regs: 0,
            u32_regs: 0,
            reg_const: [None; 16],
            reg_eq: [0; 16],
            last_flags: None,
            zero_hi64_xmms: 0,
        zero_hi128_xmms: 0,
        vec_eq: [0; 16],
        zero_xmms: 0,
            rsp_bias: 0,
            num_insts: 0,
            darwin: false,
            last_call: (NONE, 0),
            call_sites: Vec::new(),
            short_br: &[],
            br_ord: 0,
            trap_at: NONE,
            epilogue_at: NONE,
            epilogue_len: 0,
            epilogue_vzero_at: NONE,
            epilogue_vzero_len: 0,
            dirty_upper: false,
            cold: false,
            cur_src_block: NONE,
            dead_end: NONE,
            setcc_zeroed: false,
            last_spill: None,
            in_pre_prologue: false,
            min_size: false,
            loop_header_of: &mut [],
            label_falls_in: &mut [],
            loop_of: &[],
            loop_parent: &[],
            u64tof_stubs: Vec::new(),
            fminmax_stubs: Vec::new(),
            ftoint_stubs: Vec::new(),
            allow_cold_stubs: false,
            entry_tests: &[],
            last_fuse_start: NONE,
            last_fuse_end: NONE,
            carry_live: true,
        };
        let p0 = em.code.len();
        em.emit_inst(&MInst::CallIndMem { mem: AMode::Base { base: rr(RBX), disp: 0x18 }, info: 0 }, NONE, &[], &[], false).unwrap();
        assert_eq!(&em.code[p0..], &[0xFF, 0x53, 0x18], "CallIndMem [rbx+0x18] must emit 3B `ff 53 18`");
        let p1 = em.code.len();
        em.emit_inst(&MInst::CallIndMem { mem: AMode::Base { base: rr(RAX), disp: 0x18 }, info: 1 }, NONE, &[], &[], false).unwrap();
        // Expect `mov r11, [rax+0x18]` (4c 8b 58 18), `mov eax, 2` (b8 02 00 00 00), `call r11` (41 ff d3).
        assert_eq!(
            &em.code[p1..],
            &[0x4C, 0x8B, 0x58, 0x18, 0xB8, 0x02, 0x00, 0x00, 0x00, 0x41, 0xFF, 0xD3],
            "variadic CallIndMem with RAX base must materialize into R11 before setting AL"
        );

        // 3. Wave 12.3: Dead `Remat(MovImm)` / `MovImm` -> `StoreImm` folding + negative guards.
        let mut lc = LowerCtx::default();
        let mem_rdi = AMode::Base { base: rr(RDI), disp: 8 };
        lc.insts = vec![
            MInst::Store { op: StoreOp::Q64, rs: rr(RAX), mem: mem_rdi },
            MInst::MovImm { sz: Sz::L, rd: rr(RAX), value: 0 },
            MInst::Ret { info: 0 },
            // Saved remat def at index 3 (outside mblock 0..3):
            MInst::MovImm { sz: Sz::Q, rd: rr(RAX), value: -1i64 as u64 },
        ];
        lc.mblocks.push(MBlock {
            id: 0, start: 0, end: 3, params: (0, 0), args: (0, 0),
            cold: false, sunk: false, shared_tail: false, ir_block: NONE,
        });
        let mut edits = vec![
            forge_codegen::Edit { gap: 0, from: Loc::Remat(0), to: Loc::Reg(RAX), class: RegClass::Int },
        ];
        let mut remat_def = vec![3u32];
        forward_dead_edit_copies(&mut lc, &mut edits, &mut remat_def, callee_saved);
        assert!(edits.is_empty(), "dead Remat(MovImm) edit must be deleted after folding into StoreImm");
        assert_eq!(lc.insts[0], MInst::StoreImm { sz: Sz::Q, imm: -1, mem: mem_rdi });

        // Negative: `MovImm { sz: Sz::L, value: 0x8000_0000 }` into `StoreOp::Q64` MUST NOT fold!
        lc.insts = vec![
            MInst::MovImm { sz: Sz::L, rd: rr(RAX), value: 0x8000_0000 },
            MInst::Store { op: StoreOp::Q64, rs: rr(RAX), mem: mem_rdi },
            MInst::MovImm { sz: Sz::L, rd: rr(RAX), value: 0 },
            MInst::Ret { info: 0 },
        ];
        lc.mblocks[0].end = 4;
        let mut remat_empty = Vec::new();
        forward_dead_edit_copies(&mut lc, &mut edits, &mut remat_empty, callee_saved);
        assert!(matches!(lc.insts[1], MInst::Store { op: StoreOp::Q64, .. }), "MovImm(L, 0x8000_0000) must NOT fold into Q64 StoreImm");

        // Negative: `mem` uses `p_src` (`[rax + 8]`) MUST NOT fold!
        let mem_rax = AMode::Base { base: rr(RAX), disp: 8 };
        lc.insts = vec![
            MInst::MovImm { sz: Sz::Q, rd: rr(RAX), value: 42 },
            MInst::Store { op: StoreOp::Q64, rs: rr(RAX), mem: mem_rax },
            MInst::MovImm { sz: Sz::L, rd: rr(RAX), value: 0 },
            MInst::Ret { info: 0 },
        ];
        forward_dead_edit_copies(&mut lc, &mut edits, &mut remat_empty, callee_saved);
        assert!(matches!(lc.insts[1], MInst::Store { .. }), "Store whose mem uses p_src must NOT fold");

        // Positive adjacent `MovImm + Store` WITH `remat_def` pointing to `i - 1`: relocates remat_def!
        lc.insts = vec![
            MInst::MovImm { sz: Sz::Q, rd: rr(RAX), value: 42 },
            MInst::Store { op: StoreOp::Q64, rs: rr(RAX), mem: mem_rdi },
            MInst::MovImm { sz: Sz::L, rd: rr(RAX), value: 0 },
            MInst::Ret { info: 0 },
        ];
        let mut remat_adj = vec![0u32];
        forward_dead_edit_copies(&mut lc, &mut edits, &mut remat_adj, callee_saved);
        assert_eq!(lc.insts[0], MInst::Mov { rd: rr(RAX), rm: rr(RAX) });
        assert_eq!(lc.insts[1], MInst::StoreImm { sz: Sz::Q, imm: 42, mem: mem_rdi });
        assert_eq!(remat_adj[0], 4, "remat_def pointing to folded MovImm must be relocated past end");
        assert_eq!(lc.insts[4], MInst::MovImm { sz: Sz::Q, rd: rr(RAX), value: 42 });
    }

    #[test]
    fn wave13_cmpmemrev_loadfold_global_storeimm_and_vmov() {
        let rr = Reg::preg;
        let mem_rdi = AMode::Base { base: rr(RDI), disp: 16 };

        // 1. Wave 13.1: `fold_dead_mem_load` folds `Cmp { sz, rn: p, rm }` -> `CmpMemRev`
        //    for ALL condition codes (not just E/Ne), and exact-width `Load` rejects mismatched width.
        let cmp_rev = MInst::Cmp { sz: Sz::Q, rn: rr(RAX), rm: rr(RCX) };
        assert_eq!(
            fold_dead_mem_load(cmp_rev, RAX, mem_rdi, Some(Sz::Q), true, false),
            Some(MInst::CmpMemRev { sz: Sz::Q, mem: mem_rdi, rm: rr(RCX) })
        );
        assert_eq!(
            fold_dead_mem_load(MInst::Cmp { sz: Sz::L, rn: rr(RAX), rm: rr(RCX) }, RAX, mem_rdi, Some(Sz::B), true, false),
            None,
            "mismatched Load width (B8 vs L32) must NOT fold"
        );
        // Spill reload (`exact_sz = None`) allows little-endian narrowing (e.g. L32 on 8B spill).
        assert_eq!(
            fold_dead_mem_load(MInst::Cmp { sz: Sz::L, rn: rr(RAX), rm: rr(RCX) }, RAX, AMode::Spill(0), None, true, false),
            Some(MInst::CmpMemRev { sz: Sz::L, mem: AMode::Spill(0), rm: rr(RCX) })
        );

        // 2. Wave 13.2 + 13.3 + 13.4 inside `compute_dead_insts` (global CFG liveness across `Jump`!):
        //    Block 0:
        //      0: Load(Q64, RAX, [RDI+16])      -> folds into inst 1 `CmpMemRev([RDI+16], RCX)`!
        //      1: Cmp(Q, RAX, RCX)
        //      2: MovImm(Q, RDX, 5)             -> folds into inst 3 `StoreImm(Q, 5, [RDI+16])` (RDX dead across Jump)!
        //      3: Store(Q64, RDX, [RDI+16])
        //      4: VMov(XMM6, XMM7)              -> forwards into inst 5 `Store(F64, XMM7, [RDI+16])` (XMM6 dead across Jump)!
        //      5: Store(F64, XMM6, [RDI+16])
        //      6: CondBr(E, 1, 2), which keeps the compare
        //    Block 1:
        //      7: MovImm(Q, RAX, 0)
        //      8: Ret(0)
        let mut lc = LowerCtx::default();
        lc.call_infos.push(CallInfo::default());
        lc.insts = vec![
            MInst::Load { op: LoadOp::Q64, rd: rr(RAX), mem: mem_rdi },
            MInst::Cmp { sz: Sz::Q, rn: rr(RAX), rm: rr(RCX) },
            MInst::MovImm { sz: Sz::Q, rd: rr(RDX), value: 5 },
            MInst::Store { op: StoreOp::Q64, rs: rr(RDX), mem: mem_rdi },
            MInst::VMov { rd: rr(xmm(6)), rn: rr(xmm(7)) },
            MInst::Store { op: StoreOp::F64, rs: rr(xmm(6)), mem: mem_rdi },
            MInst::CondBr { cc: Cc::E, taken: 1, not_taken: 2 },
            MInst::MovImm { sz: Sz::Q, rd: rr(RAX), value: 0 },
            MInst::Ret { info: 0 },
            MInst::Ret { info: 0 },
        ];
        lc.mblocks.push(MBlock {
            id: 0, start: 0, end: 7, params: (0, 0), args: (0, 0),
            cold: false, sunk: false, shared_tail: false, ir_block: NONE,
        });
        lc.mblocks.push(MBlock {
            id: 1, start: 7, end: 9, params: (0, 0), args: (0, 0),
            cold: false, sunk: false, shared_tail: false, ir_block: NONE,
        });
        lc.mblocks.push(MBlock {
            id: 2, start: 9, end: 10, params: (0, 0), args: (0, 0),
            cold: false, sunk: false, shared_tail: false, ir_block: NONE,
        });
        lc.num_mblock_ids = 3;
        lc.emit_seq = vec![0, 1, 2];
        let mut ec = EmitCtx {
            forward: vec![0, 1, 2],
            scratch_bool: vec![false; lc.insts.len()],
            ..Default::default()
        };
        compute_dead_insts(&mut lc, &mut ec);

        assert!(ec.dead_inst[0], "dead Load must be folded into CmpMemRev");
        assert_eq!(lc.insts[1], MInst::CmpMemRev { sz: Sz::Q, mem: mem_rdi, rm: rr(RCX) });
        assert!(ec.dead_inst[2], "cross-Jump dead MovImm must be folded into StoreImm");
        assert_eq!(lc.insts[3], MInst::StoreImm { sz: Sz::Q, imm: 5, mem: mem_rdi });
        assert!(ec.dead_inst[4], "cross-Jump dead VMov must be forwarded into F64 Store");
        assert_eq!(lc.insts[5], MInst::Store { op: StoreOp::F64, rs: rr(xmm(7)), mem: mem_rdi });

        // 3. Negative guard: intervening edit writing `RDI` (base of `mem`) MUST block Load folding,
        //    and intervening edit writing `XMM7` MUST block VMov forwarding!
        let mut lc2 = LowerCtx::default();
        lc2.call_infos.push(CallInfo::default());
        lc2.insts = vec![
            MInst::Load { op: LoadOp::Q64, rd: rr(RAX), mem: mem_rdi },
            MInst::Cmp { sz: Sz::Q, rn: rr(RAX), rm: rr(RCX) },
            MInst::VMov { rd: rr(xmm(6)), rn: rr(xmm(7)) },
            MInst::Store { op: StoreOp::F64, rs: rr(xmm(6)), mem: mem_rdi },
            MInst::Ret { info: 0 },
        ];
        lc2.mblocks.push(MBlock {
            id: 0, start: 0, end: 5, params: (0, 0), args: (0, 0),
            cold: false, sunk: false, shared_tail: false, ir_block: NONE,
        });
        lc2.num_mblock_ids = 1;
        lc2.emit_seq = vec![0];
        let mut ec2 = EmitCtx {
            forward: vec![0],
            scratch_bool: vec![false; lc2.insts.len()],
            ..Default::default()
        };
        ec2.ra_out.edits = vec![
            forge_codegen::Edit { gap: 1, from: Loc::Reg(RSI), to: Loc::Reg(RDI), class: RegClass::Int },
            forge_codegen::Edit { gap: 3, from: Loc::Reg(xmm(5)), to: Loc::Reg(xmm(7)), class: RegClass::Float },
        ];
        compute_dead_insts(&mut lc2, &mut ec2);
        assert!(!ec2.dead_inst[0], "intervening edit writing RDI must block Load folding");
        assert_eq!(lc2.insts[1], MInst::Cmp { sz: Sz::Q, rn: rr(RAX), rm: rr(RCX) });
        assert!(!ec2.dead_inst[2], "intervening edit writing XMM7 must block VMov forwarding");
        assert_eq!(lc2.insts[3], MInst::Store { op: StoreOp::F64, rs: rr(xmm(6)), mem: mem_rdi });
    }

    #[test]
    fn wave14_bugfixes_extshl_leafold_and_gprcopy() {
        let rr = Reg::preg;

        // 1. Wave 14.1a Regression Test (Bug #1): `F16Cvt` clobbers RAX, RCX, RDX;
        //    `update_zero_after_inst` MUST clear `zero_regs`/`reg_const`/`u8_regs`/`u32_regs` on all three!
        //    And Wave 14.1b Regression Test (Bug #2): `shift_imm` (e.g. `-Oz` `mov_ri_compact`) MUST clear `last_flags`!
        let frame_oz = Frame {
            win64: false,
            win64_abi: false,
            msvc: false,
            avx: true,
            avx2: true,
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
            saved: Vec::new(),
            saved_xmm: Vec::new(),
            locals: 16,
            realign: 0,
            spill_off: Vec::new(),
            funclet: false,
            parent_slots: Vec::new(),
            unwind_help: None,
        };
        let mut code = Vec::new();
        let mut seh = Vec::new();
        let mut pe = 0u32;
        let mut cfi = Vec::new();
        let mut lines = Vec::new();
        let mut vt = Vec::new();
        let mut jt = Vec::new();
        let mut fixups = Vec::new();
        let mut relocs = Vec::new();
        let mut pool = Vec::new();
        let mut pool_fix = Vec::new();
        let mut ub = Vec::new();
        let mut co = Vec::new();
        let mut ap = Vec::new();
        let mut em = Emitter {
            seh_record: &mut seh,
            prologue_end: &mut pe,
            cfi_rows: &mut cfi,
            insts: &[],
            infos: &[],
            asm: &[],
            call_locs: &[],
            inst_locs: &[],
            cur_row: 0,
            lines: &mut lines,
            remat_def: &[],
            table_values: &[],
            short_tables: false,
            consts512: &[],
            consts256: &[],
            value_tables: &mut vt,
            jt_tables: &mut jt,
            code: &mut code,
            fixups: &mut fixups,
            relocs: &mut relocs,
            pool: &mut pool,
            pool_fix: &mut pool_fix,
            unwind_barriers: &mut ub,
            call_offs: &mut co,
            asm_pads: &mut ap,
            frame: &frame_oz,
            slot_off: &[],
            bound: vec![NONE; 4],
            scratch_busy: false,
            gap_flags_live: true,
            xscratch_busy: false,
            xscratch_mask: None,
            vpermb_mask: None,
            compress_mask: None,
            r11_const: None,
            zero_regs: 0,
            u8_regs: 0,
            u32_regs: 0,
            reg_const: [None; 16],
            reg_eq: [0; 16],
            last_flags: None,
            zero_hi64_xmms: 0,
        zero_hi128_xmms: 0,
        vec_eq: [0; 16],
        zero_xmms: 0,
            rsp_bias: 0,
            num_insts: 0,
            darwin: false,
            last_call: (NONE, 0),
            call_sites: Vec::new(),
            short_br: &[],
            br_ord: 0,
            trap_at: NONE,
            epilogue_at: NONE,
            epilogue_len: 0,
            epilogue_vzero_at: NONE,
            epilogue_vzero_len: 0,
            dirty_upper: false,
            cold: false,
            cur_src_block: NONE,
            dead_end: NONE,
            setcc_zeroed: false,
            last_spill: None,
            in_pre_prologue: false,
            min_size: true,
            loop_header_of: &mut [],
            label_falls_in: &mut [],
            loop_of: &[],
            loop_parent: &[],
            u64tof_stubs: Vec::new(),
            fminmax_stubs: Vec::new(),
            ftoint_stubs: Vec::new(),
            allow_cold_stubs: false,
            entry_tests: &[],
            last_fuse_start: NONE,
            last_fuse_end: NONE,
            carry_live: true,
        };
        // Set RAX, RCX, RDX, RBX known zero; emit `F16Cvt` -> RAX, RCX, RDX MUST be cleared, RBX preserved!
        for r in [RAX, RCX, RDX, RBX] {
            em.set_gpr_const(hw(r), 0);
        }
        let f16 = MInst::F16Cvt { kind: F16CvtKind::HToS, rd: rr(xmm(0)), rn: rr(xmm(1)) };
        em.update_zero_after_inst(&f16);
        for clob in [RAX, RCX, RDX] {
            assert_eq!(em.zero_regs & (1u16 << hw(clob)), 0, "F16Cvt must clear zero_regs for clobbered {clob:?}");
            assert_eq!(em.reg_const[hw(clob) as usize], None, "F16Cvt must clear reg_const for clobbered {clob:?}");
        }
        assert_ne!(em.zero_regs & (1u16 << hw(RBX)), 0, "F16Cvt preserves callee-saved RBX");

        // Bug #2: `-Oz` `MovImm(1 << 40)` uses `push+pop+shl` (`shift_imm`) -> MUST clear `last_flags`!
        let cmp = MInst::Cmp { sz: Sz::Q, rn: rr(RDI), rm: rr(RSI) };
        em.emit_inst(&cmp, NONE, &[], &[], true).unwrap();
        em.update_zero_after_inst(&cmp);
        assert!(em.last_flags.is_some());
        let sh_const = MInst::MovImm { sz: Sz::Q, rd: rr(RCX), value: 1u64 << 40 };
        em.emit_inst(&sh_const, NONE, &[], &[], false).unwrap();
        em.update_zero_after_inst(&sh_const);
        assert!(em.last_flags.is_none(), "`-Oz` MovImm emitting `shl` MUST clear `last_flags`");

        // 2. Wave 14.2 + 14.3 + 14.4 inside `compute_dead_insts`:
        //    0: Ext(U32Q, RDX, RDX)       -> dead before inst 1 `Shl(Q, RDX, 32)` (flags dead)!
        //    1: ShiftImm(Shl, Q, RDX, 32)
        //    2: Lea(Q, RSI, [R14 + 0x28]) -> folds into inst 3 `Load(Q64, RCX, [R14 + 0x30])`!
        //    3: Load(Q64, RCX, [RSI + 8])
        //    4: Mov(R8, RCX)              -> forwards into inst 5 `Cmp(Q, RAX, RCX)` (R8 dead across Jump)!
        //    5: Cmp(Q, RAX, R8)
        //    6: Mov(R9, RAX)              -> forwards into inst 7 `Load(Q64, R9, [RAX + 0x10])` (R9 overwritten & LIVE)!
        //    7: Load(Q64, R9, [R9 + 0x10])
        //    8: CondBr(E, 1, 2), which keeps the compare
        //    Block 1:
        //    9: Mov(RAX, R9)
        //   10: Ret(0)
        let mut lc = LowerCtx::default();
        lc.call_infos.push(CallInfo::default());
        lc.insts = vec![
            MInst::Ext { signed: false, from: Sz::L, to: Sz::Q, rd: rr(RDX), rn: rr(RDX) },
            MInst::ShiftImm { op: ShOp::Shl, sz: Sz::Q, rd: rr(RDX), rn: rr(RDX), amt: 32 },
            MInst::Lea { sz: Sz::Q, rd: rr(RSI), mem: AMode::Base { base: rr(R14), disp: 0x28 } },
            MInst::Load { op: LoadOp::Q64, rd: rr(RCX), mem: AMode::Base { base: rr(RSI), disp: 8 } },
            MInst::Mov { rd: rr(R8), rm: rr(RCX) },
            MInst::Cmp { sz: Sz::Q, rn: rr(RAX), rm: rr(R8) },
            MInst::Mov { rd: rr(R9), rm: rr(RAX) },
            MInst::Load { op: LoadOp::Q64, rd: rr(R9), mem: AMode::Base { base: rr(R9), disp: 0x10 } },
            MInst::CondBr { cc: Cc::E, taken: 1, not_taken: 2 },
            MInst::Mov { rd: rr(RAX), rm: rr(R9) },
            MInst::Ret { info: 0 },
            MInst::Ret { info: 0 },
        ];
        lc.mblocks.push(MBlock {
            id: 0, start: 0, end: 9, params: (0, 0), args: (0, 0),
            cold: false, sunk: false, shared_tail: false, ir_block: NONE,
        });
        lc.mblocks.push(MBlock {
            id: 1, start: 9, end: 11, params: (0, 0), args: (0, 0),
            cold: false, sunk: false, shared_tail: false, ir_block: NONE,
        });
        lc.mblocks.push(MBlock {
            id: 2, start: 11, end: 12, params: (0, 0), args: (0, 0),
            cold: false, sunk: false, shared_tail: false, ir_block: NONE,
        });
        lc.num_mblock_ids = 3;
        lc.emit_seq = vec![0, 1, 2];
        let mut ec = EmitCtx {
            forward: vec![0, 1, 2],
            scratch_bool: vec![false; lc.insts.len()],
            ..Default::default()
        };
        compute_dead_insts(&mut lc, &mut ec);

        assert!(ec.dead_inst[0], "Ext(U32Q) before Shl(32) with dead flags must be elided");
        assert!(ec.dead_inst[2], "dead Lea([R14+0x28]) before Load([RSI+8]) must fold");
        assert!(ec.dead_inst[3], "Load([R14+0x30]) must compose with Wave 13 into CmpMem");
        assert!(ec.dead_inst[4], "dead GPR Mov(R8, RCX) before Cmp must forward");
        assert_eq!(
            lc.insts[5],
            MInst::CmpMem { sz: Sz::Q, rn: rr(RAX), mem: AMode::Base { base: rr(R14), disp: 0x30 } },
            "4-instruction chain (Lea + Load + Mov + Cmp) must collapse into 1 CmpMem [R14+0x30]"
        );
        assert!(ec.dead_inst[6], "overwritten GPR Mov(R9, RAX) before Load(R9, [R9+0x10]) must forward even with live R9");
        assert_eq!(lc.insts[7], MInst::Load { op: LoadOp::Q64, rd: rr(R9), mem: AMode::Base { base: rr(RAX), disp: 0x10 } });

        // 3. Negative guard: `Ext(U32Q) + Shl(32)` with `flags_live_after == true` MUST NOT fold (CF depends on bit 32!).
        let mut lc3 = LowerCtx::default();
        lc3.call_infos.push(CallInfo::default());
        lc3.insts = vec![
            MInst::Ext { signed: false, from: Sz::L, to: Sz::Q, rd: rr(RDX), rn: rr(RDX) },
            MInst::ShiftImm { op: ShOp::Shl, sz: Sz::Q, rd: rr(RDX), rn: rr(RDX), amt: 32 },
            MInst::Setcc { cc: Cc::B, rd: rr(RAX) },
            MInst::Ret { info: 0 },
        ];
        lc3.mblocks.push(MBlock {
            id: 0, start: 0, end: 4, params: (0, 0), args: (0, 0),
            cold: false, sunk: false, shared_tail: false, ir_block: NONE,
        });
        lc3.num_mblock_ids = 1;
        lc3.emit_seq = vec![0];
        let mut ec3 = EmitCtx {
            forward: vec![0],
            scratch_bool: vec![false, true, false, false],
            ..Default::default()
        };
        compute_dead_insts(&mut lc3, &mut ec3);
        assert!(!ec3.dead_inst[0], "Ext(U32Q) before Shl(32) with LIVE flags (CF!) must NOT be elided");
    }

    #[test]
    fn wave15_bugfixes_retarget_movimm_and_narrowload() {
        let rr = Reg::preg;

        // 1. Wave 15.0: `vconst512` & `sign_mask` keep `zero_xmms` consistent.
        let frame = Frame {
            win64: false,
            win64_abi: false,
            msvc: false,
            avx: true,
            avx2: true,
            ymm: true,
            zmm: true,
            features: crate::X86Features { avx512f: true, ..crate::X86Features::default() },
            needs_vzeroupper: false,
            sysv_wide_param: false,
            xscratch: 15,
            needs_frame: true,
            red_zone: false,
            fp: true,
            fp_bias: 0,
            saved: Vec::new(),
            saved_xmm: Vec::new(),
            locals: 16,
            realign: 0,
            spill_off: Vec::new(),
            funclet: false,
            parent_slots: Vec::new(),
            unwind_help: None,
        };
        let mut code = Vec::new();
        let mut seh = Vec::new();
        let mut pe = 0u32;
        let mut cfi = Vec::new();
        let mut lines = Vec::new();
        let mut vt = Vec::new();
        let mut jt = Vec::new();
        let mut fixups = Vec::new();
        let mut relocs = Vec::new();
        let mut pool = Vec::new();
        let mut pool_fix = Vec::new();
        let mut ub = Vec::new();
        let mut co = Vec::new();
        let mut ap = Vec::new();
        let mut em = Emitter {
            seh_record: &mut seh,
            prologue_end: &mut pe,
            cfi_rows: &mut cfi,
            insts: &[],
            infos: &[],
            asm: &[],
            call_locs: &[],
            inst_locs: &[],
            cur_row: 0,
            lines: &mut lines,
            remat_def: &[],
            table_values: &[],
            short_tables: false,
            consts512: &[],
            consts256: &[],
            value_tables: &mut vt,
            jt_tables: &mut jt,
            code: &mut code,
            fixups: &mut fixups,
            relocs: &mut relocs,
            pool: &mut pool,
            pool_fix: &mut pool_fix,
            unwind_barriers: &mut ub,
            call_offs: &mut co,
            asm_pads: &mut ap,
            frame: &frame,
            slot_off: &[],
            bound: vec![NONE; 4],
            scratch_busy: false,
            gap_flags_live: true,
            xscratch_busy: false,
            xscratch_mask: None,
            vpermb_mask: None,
            compress_mask: None,
            r11_const: None,
            zero_regs: 0,
            u8_regs: 0,
            u32_regs: 0,
            reg_const: [None; 16],
            reg_eq: [0; 16],
            last_flags: None,
            zero_hi64_xmms: 0,
            zero_hi128_xmms: 0,
            vec_eq: [0; 16],
            zero_xmms: (1u16 << 3) | (1u16 << 15),
            rsp_bias: 0,
            num_insts: 0,
            darwin: false,
            last_call: (NONE, 0),
            call_sites: Vec::new(),
            short_br: &[],
            br_ord: 0,
            trap_at: NONE,
            epilogue_at: NONE,
            epilogue_len: 0,
            epilogue_vzero_at: NONE,
            epilogue_vzero_len: 0,
            dirty_upper: false,
            cold: false,
            cur_src_block: NONE,
            dead_end: NONE,
            setcc_zeroed: false,
            last_spill: None,
            in_pre_prologue: false,
            min_size: false,
            loop_header_of: &mut [],
            label_falls_in: &mut [],
            loop_of: &[],
            loop_parent: &[],
            u64tof_stubs: Vec::new(),
            fminmax_stubs: Vec::new(),
            ftoint_stubs: Vec::new(),
            allow_cold_stubs: false,
            entry_tests: &[],
            last_fuse_start: NONE,
            last_fuse_end: NONE,
            carry_live: true,
        };
        em.vconst512(3, [1, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(em.zero_xmms & (1u16 << 3), 0, "non-zero vconst512 must clear zero_xmms bit");
        em.vconst512(3, [0; 8]);
        assert_ne!(em.zero_xmms & (1u16 << 3), 0, "zero vconst512 must set zero_xmms bit");
        em.sign_mask(FSz::D, false);
        assert_eq!(em.zero_xmms & (1u16 << 15), 0, "sign_mask must clear xscratch from zero_xmms");

        // 2. Wave 15.1–15.4 positive tests inside `compute_dead_insts`.
        let mut lc = LowerCtx::default();
        lc.call_infos.push(CallInfo::default());
        lc.insts = vec![
            // [0..2] Wave 15.1a: `Load(R8, [RDI]) ; Mov(R9, R8)` -> `Load(R9, [RDI])`
            MInst::Load { op: LoadOp::Q64, rd: rr(R8), mem: AMode::Base { base: rr(RDI), disp: 0 } },
            MInst::Mov { rd: rr(R9), rm: rr(R8) },
            // [2..4] Wave 15.2: `Mov(R10, R9) ; Alu(Add, RAX, RAX, R10)` -> `Alu(Add, RAX, RAX, R9)`
            MInst::Mov { rd: rr(R10), rm: rr(R9) },
            MInst::Alu { op: AluOp::Add, sz: Sz::Q, flags: false, rd: rr(RAX), rn: rr(RAX), rm: rr(R10) },
            // [4..7] Wave 15.3: `MovImm(RCX, 0) ; Cmp(Q, RAX, RCX)` -> `CmpImm(Q, RAX, 0)`
            // (the `Setcc`s read the flags, which keeps the compares)
            MInst::MovImm { sz: Sz::L, rd: rr(RCX), value: 0 },
            MInst::Cmp { sz: Sz::Q, rn: rr(RAX), rm: rr(RCX) },
            MInst::Setcc { cc: Cc::E, rd: rr(R11) },
            // [7..10] Wave 15.4a: `Load(U8, RDX, [RSI]) ; TestImm(L, RDX, 0x40)` -> `TestMemImm(B, [RSI], 0x40)`
            MInst::Load { op: LoadOp::U8, rd: rr(RDX), mem: AMode::Base { base: rr(RSI), disp: 0 } },
            MInst::TestImm { sz: Sz::L, rn: rr(RDX), imm: 0x40 },
            MInst::Setcc { cc: Cc::E, rd: rr(R11) },
            // [10..13] Wave 15.4b: `Load(U8, RDX, [RSI+1]) ; CmpImm(L, RDX, 0x2B) ; CondBr(E)` -> `CmpMemImm(B, [RSI+1], 0x2B)`
            MInst::Load { op: LoadOp::U8, rd: rr(RDX), mem: AMode::Base { base: rr(RSI), disp: 1 } },
            MInst::CmpImm { sz: Sz::L, rn: rr(RDX), imm: 0x2B },
            MInst::CondBr { cc: Cc::E, taken: 1, not_taken: 2 },
            // Blocks 1 and 2: [13] Ret, [14] Ret
            MInst::Ret { info: 0 },
            MInst::Ret { info: 0 },
        ];
        lc.mblocks.push(MBlock {
            id: 0, start: 0, end: 13, params: (0, 0), args: (0, 0),
            cold: false, sunk: false, shared_tail: false, ir_block: NONE,
        });
        lc.mblocks.push(MBlock {
            id: 1, start: 13, end: 14, params: (0, 0), args: (0, 0),
            cold: false, sunk: false, shared_tail: false, ir_block: NONE,
        });
        lc.mblocks.push(MBlock {
            id: 2, start: 14, end: 15, params: (0, 0), args: (0, 0),
            cold: false, sunk: false, shared_tail: false, ir_block: NONE,
        });
        lc.num_mblock_ids = 3;
        lc.emit_seq = vec![0, 1, 2];
        let mut flags_live = vec![false; lc.insts.len()];
        for i in [5, 8, 11] {
            flags_live[i] = true; // read by the instruction after it
        }
        let mut ec = EmitCtx {
            forward: vec![0, 1, 2],
            scratch_bool: flags_live,
            ..Default::default()
        };
        compute_dead_insts(&mut lc, &mut ec);

        assert!(ec.dead_inst[0] && ec.dead_inst[1] && ec.dead_inst[2], "4-insn chain Load+Mov+Mov+Add must collapse completely");
        assert_eq!(
            lc.insts[3],
            MInst::AluMem { op: AluOp::Add, sz: Sz::Q, rd: rr(RAX), rn: rr(RAX), mem: AMode::Base { base: rr(RDI), disp: 0 } },
            "Wave 15.1+15.2+13.2 fixpoint must collapse Load+Mov+Mov+Add into 1 AluMem"
        );
        assert!(ec.dead_inst[4], "Wave 15.3 must fold dead MovImm(0) into CmpImm(0)");
        assert_eq!(lc.insts[5], MInst::CmpImm { sz: Sz::Q, rn: rr(RAX), imm: 0 });
        assert!(ec.dead_inst[7], "Wave 15.4a must fold dead Load(U8) + TestImm(0x40) into TestMemImm(B)");
        assert_eq!(
            lc.insts[8],
            MInst::TestMemImm { sz: Sz::B, mem: AMode::Base { base: rr(RSI), disp: 0 }, imm: 0x40 }
        );
        assert!(ec.dead_inst[10], "Wave 15.4b must fold dead Load(U8) + CmpImm(0x2B) before CondBr(E)");
        assert_eq!(
            lc.insts[11],
            MInst::CmpMemImm { sz: Sz::B, mem: AMode::Base { base: rr(RSI), disp: 1 }, imm: 0x2B }
        );

        // 3. Wave 15.1b: Gap `Edit(R8 -> RAX)` before `Ret` retargets preceding `Lea` directly into `RAX`.
        let mut lc_e = LowerCtx::default();
        lc_e.call_infos.push(CallInfo::default());
        lc_e.insts = vec![
            MInst::Lea { sz: Sz::Q, rd: rr(R8), mem: AMode::Base { base: rr(RDI), disp: 16 } },
            MInst::Ret { info: 0 },
        ];
        lc_e.mblocks.push(MBlock {
            id: 0, start: 0, end: 2, params: (0, 0), args: (0, 0),
            cold: false, sunk: false, shared_tail: false, ir_block: NONE,
        });
        lc_e.num_mblock_ids = 1;
        lc_e.emit_seq = vec![0];
        let mut ec_e = EmitCtx {
            forward: vec![0],
            scratch_bool: vec![false, false],
            ..Default::default()
        };
        ec_e.ra_out.edits.push(forge_codegen::regalloc::Edit {
            gap: 1,
            from: Loc::Reg(R8),
            to: Loc::Reg(RAX),
            class: RegClass::Int,
        });
        compute_dead_insts(&mut lc_e, &mut ec_e);
        assert_eq!(lc_e.insts[0], MInst::Lea { sz: Sz::Q, rd: rr(RAX), mem: AMode::Base { base: rr(RDI), disp: 16 } });
        assert!(ec_e.ra_out.edits.is_empty(), "Wave 15.1b must retarget Lea into RAX and drop gap Edit");

        // 4. Negative guards:
        //    (a) `Load(U8) + CmpImm(L, 0x80)` before signed `CondBr(L)` MUST NOT fold (`T26`).
        //    (b) `MovImm(Q, 0x8000_0000) + Cmp(Q)` MUST NOT fold into sign-extended `CmpImm(Q)` (`T21`).
        let mut lc_neg = LowerCtx::default();
        lc_neg.call_infos.push(CallInfo::default());
        lc_neg.insts = vec![
            MInst::MovImm { sz: Sz::Q, rd: rr(RCX), value: 0x8000_0000 },
            MInst::Cmp { sz: Sz::Q, rn: rr(RAX), rm: rr(RCX) },
            MInst::Setcc { cc: Cc::E, rd: rr(R11) },
            MInst::Load { op: LoadOp::U8, rd: rr(RDX), mem: AMode::Base { base: rr(RSI), disp: 0 } },
            MInst::CmpImm { sz: Sz::L, rn: rr(RDX), imm: 0x80 },
            MInst::CondBr { cc: Cc::L, taken: 1, not_taken: 1 },
            MInst::Ret { info: 0 },
        ];
        lc_neg.mblocks.push(MBlock {
            id: 0, start: 0, end: 6, params: (0, 0), args: (0, 0),
            cold: false, sunk: false, shared_tail: false, ir_block: NONE,
        });
        lc_neg.mblocks.push(MBlock {
            id: 1, start: 6, end: 7, params: (0, 0), args: (0, 0),
            cold: false, sunk: false, shared_tail: false, ir_block: NONE,
        });
        lc_neg.num_mblock_ids = 2;
        lc_neg.emit_seq = vec![0, 1];
        let mut ec_neg = EmitCtx {
            forward: vec![0, 1],
            scratch_bool: vec![false, true, false, false, true, false, false],
            ..Default::default()
        };
        compute_dead_insts(&mut lc_neg, &mut ec_neg);
        assert!(!ec_neg.dead_inst[0], "64-bit MovImm(0x8000_0000) must NOT fold into sign-extended CmpImm(Q)");
        assert!(!ec_neg.dead_inst[3], "Load(U8) + CmpImm(0x80) before signed CondBr(L) must NOT fold to CmpMemImm(B)");
    }

    #[test]
    fn wave19_vconst_pool_fold_and_vec_eq_avx_zero_hi128() {
        let rr = Reg::preg;
        let k_bits = [0x428a_2f98_7137_4491u64, 0xb5c0_fbcf_e9b5_dba5u64];

        // 1. Wave 19.3a: `fold_dead_vconst_into_valu` folds dead/overwritten non-zero VConst,
        //    commutes when `comm == true`, and rejects live `p` (T19), zero `[0, 0]`, or `rn == rm == p`.
        let vadd_rhs = MInst::VAlu { op: sse::PADDD, comm: true, rd: rr(xmm(14)), rn: rr(xmm(5)), rm: rr(xmm(0)) };
        assert_eq!(
            fold_dead_vconst_into_valu(vadd_rhs, xmm(0), k_bits, true),
            Some(MInst::VAluPoolV { op: sse::PADDD, rd: rr(xmm(14)), rn: rr(xmm(5)), bits: k_bits, wide: false })
        );
        // Live `p` with `rd != p` MUST NOT fold (T19).
        assert_eq!(fold_dead_vconst_into_valu(vadd_rhs, xmm(0), k_bits, false), None);
        // Overwritten `p == rd` MAY fold even if `p` is live after `VAlu` (T17).
        let vadd_overwrite = MInst::VAlu { op: sse::PADDD, comm: true, rd: rr(xmm(0)), rn: rr(xmm(5)), rm: rr(xmm(0)) };
        assert_eq!(
            fold_dead_vconst_into_valu(vadd_overwrite, xmm(0), k_bits, false),
            Some(MInst::VAluPoolV { op: sse::PADDD, rd: rr(xmm(0)), rn: rr(xmm(5)), bits: k_bits, wide: false })
        );
        // Commutative LHS fold (`rn == p`, `rm != p`, T18).
        let vadd_lhs = MInst::VAlu { op: sse::PADDD, comm: true, rd: rr(xmm(14)), rn: rr(xmm(0)), rm: rr(xmm(5)) };
        assert_eq!(
            fold_dead_vconst_into_valu(vadd_lhs, xmm(0), k_bits, true),
            Some(MInst::VAluPoolV { op: sse::PADDD, rd: rr(xmm(14)), rn: rr(xmm(5)), bits: k_bits, wide: false })
        );
        // Non-commutative LHS (`psubd`) MUST NOT fold `rn == p`.
        let vsub_lhs = MInst::VAlu { op: sse::PSUBD, comm: false, rd: rr(xmm(14)), rn: rr(xmm(0)), rm: rr(xmm(5)) };
        assert_eq!(fold_dead_vconst_into_valu(vsub_lhs, xmm(0), k_bits, true), None);
        // Zero `[0, 0]` stays `vpxor`, and `rn == rm == p` rejects.
        assert_eq!(fold_dead_vconst_into_valu(vadd_rhs, xmm(0), [0, 0], true), None);
        let vadd_both = MInst::VAlu { op: sse::PADDD, comm: true, rd: rr(xmm(14)), rn: rr(xmm(0)), rm: rr(xmm(0)) };
        assert_eq!(fold_dead_vconst_into_valu(vadd_both, xmm(0), k_bits, true), None);

        // 2. Wave 19.3b: `vec_eq` + AVX `zero_hi128_xmms` (T20–T23).
        let frame = Frame {
            win64: false,
            win64_abi: false,
            msvc: false,
            avx: true,
            avx2: true,
            ymm: false,
            zmm: false,
            features: crate::X86Features::default(),
            needs_vzeroupper: false,
            sysv_wide_param: false,
            xscratch: 15,
            needs_frame: false,
            red_zone: false,
            fp: false,
            fp_bias: 0,
            saved: Vec::new(),
            saved_xmm: Vec::new(),
            locals: 0,
            realign: 0,
            spill_off: Vec::new(),
            funclet: false,
            parent_slots: Vec::new(),
            unwind_help: None,
        };
        let mut code = Vec::new();
        let mut seh = Vec::new();
        let mut pe = 0u32;
        let mut cfi = Vec::new();
        let mut lines = Vec::new();
        let mut vt = Vec::new();
        let mut jt = Vec::new();
        let mut fixups = Vec::new();
        let mut relocs = Vec::new();
        let mut pool = Vec::new();
        let mut pool_fix = Vec::new();
        let mut ub = Vec::new();
        let mut co = Vec::new();
        let mut ap = Vec::new();
        let mut em = Emitter {
            seh_record: &mut seh,
            prologue_end: &mut pe,
            cfi_rows: &mut cfi,
            insts: &[],
            infos: &[],
            asm: &[],
            call_locs: &[],
            inst_locs: &[],
            cur_row: 0,
            lines: &mut lines,
            remat_def: &[],
            table_values: &[],
            short_tables: false,
            consts512: &[],
            consts256: &[],
            value_tables: &mut vt,
            jt_tables: &mut jt,
            code: &mut code,
            fixups: &mut fixups,
            relocs: &mut relocs,
            pool: &mut pool,
            pool_fix: &mut pool_fix,
            unwind_barriers: &mut ub,
            call_offs: &mut co,
            asm_pads: &mut ap,
            frame: &frame,
            slot_off: &[],
            bound: vec![NONE; 4],
            scratch_busy: false,
            gap_flags_live: true,
            xscratch_busy: false,
            xscratch_mask: None,
            vpermb_mask: None,
            compress_mask: None,
            r11_const: None,
            zero_regs: 0,
            u8_regs: 0,
            u32_regs: 0,
            reg_const: [None; 16],
            reg_eq: [0; 16],
            last_flags: None,
            zero_hi64_xmms: 0,
            zero_hi128_xmms: 0,
            vec_eq: [0; 16],
            zero_xmms: 0,
            rsp_bias: 0,
            num_insts: 0,
            darwin: false,
            last_call: (NONE, 0),
            call_sites: Vec::new(),
            short_br: &[],
            br_ord: 0,
            trap_at: NONE,
            epilogue_at: NONE,
            epilogue_len: 0,
            epilogue_vzero_at: NONE,
            epilogue_vzero_len: 0,
            dirty_upper: false,
            cold: false,
            cur_src_block: NONE,
            dead_end: NONE,
            setcc_zeroed: false,
            last_spill: None,
            in_pre_prologue: false,
            min_size: false,
            loop_header_of: &mut [],
            label_falls_in: &mut [],
            loop_of: &[],
            loop_parent: &[],
            u64tof_stubs: Vec::new(),
            fminmax_stubs: Vec::new(),
            ftoint_stubs: Vec::new(),
            allow_cold_stubs: false,
            entry_tests: &[],
            last_fuse_start: NONE,
            last_fuse_end: NONE,
            carry_live: true,
        };
        // After `vmovaps xmm0 -> xmm4` WITHOUT prior 128-bit VEX write to xmm0:
        // `zero_hi128_xmms` is set for xmm4, NOT xmm0 -> reverse `xmm4 -> xmm0` MUST NOT elide (T23)!
        em.copy_vec_eq(4, 0);
        assert!(!em.can_elide_vmov(0, 4), "AVX 128-bit reverse copy must NOT elide when dst zero_hi128 is unknown (T23)");
        assert!(em.can_elide_vmov(4, 0), "duplicate xmm0 -> xmm4 may elide once xmm4 has zero_hi128 (T20)");
        // Once xmm0 ALSO has `zero_hi128` (e.g., produced by `vpaddd -> xmm0`), reverse copy `xmm4 -> xmm0` ELIDES!
        em.zero_hi128_xmms |= 1u16 << 0;
        assert!(em.can_elide_vmov(0, 4), "AVX 128-bit reverse copy elides when dst has zero_hi128 (T20)");
        // Writing xmm4 invalidates the equivalence class symmetrically.
        em.clear_vec_eq(4);
        assert!(!em.can_elide_vmov(0, 4));
        assert!(!em.can_elide_vmov(4, 0));
    }

    #[test]
    fn wave20_fold_dead_load_into_ext_exact_width_and_liveness() {
        let rr = Reg::preg;
        let mem = AMode::Index { base: rr(RBX), index: rr(R10), shift: 1, disp: 0xa00 };
        let ext_s16l = MInst::Ext { signed: true, from: Sz::W, to: Sz::L, rd: rr(R13), rn: rr(R10) };
        let ext_s16q = MInst::Ext { signed: true, from: Sz::W, to: Sz::Q, rd: rr(R13), rn: rr(R10) };
        let ext_s32q = MInst::Ext { signed: true, from: Sz::L, to: Sz::Q, rd: rr(R13), rn: rr(R10) };
        // Positive: `Load(U16) + Ext(signed, W -> L)` -> `Load(S16L)` (T16).
        assert_eq!(
            fold_dead_load_into_ext(LoadOp::U16, rr(R10), mem, ext_s16l, true),
            Some(MInst::Load { op: LoadOp::S16L, rd: rr(R13), mem })
        );
        // Positive: `Load(U16) + Ext(signed, W -> Q)` -> `Load(S16Q)` (T17).
        assert_eq!(
            fold_dead_load_into_ext(LoadOp::U16, rr(R10), mem, ext_s16q, true),
            Some(MInst::Load { op: LoadOp::S16Q, rd: rr(R13), mem })
        );
        // Positive: `Load(S16L) + Ext(signed, L -> Q)` -> `Load(S16Q)` (T20).
        assert_eq!(
            fold_dead_load_into_ext(LoadOp::S16L, rr(R10), mem, ext_s32q, true),
            Some(MInst::Load { op: LoadOp::S16Q, rd: rr(R13), mem })
        );
        // Positive: overwritten destination (`ext_rd == load_rd`) folds even when live_after (T22).
        let ext_inplace = MInst::Ext { signed: true, from: Sz::W, to: Sz::L, rd: rr(R10), rn: rr(R10) };
        assert_eq!(
            fold_dead_load_into_ext(LoadOp::U16, rr(R10), mem, ext_inplace, false),
            Some(MInst::Load { op: LoadOp::S16L, rd: rr(R10), mem })
        );
        // Negative: live `load_rd` with `ext_rd != load_rd` MUST NOT fold (T22).
        assert_eq!(fold_dead_load_into_ext(LoadOp::U16, rr(R10), mem, ext_s16l, false), None);
        // Negative: `Load(U8) + Ext(signed, W -> L)` MUST NOT widen memory access to S16L (T24).
        assert_eq!(fold_dead_load_into_ext(LoadOp::U8, rr(R10), mem, ext_s16l, true), None);
    }

    #[test]
    fn wave21_elide_redundant_same_slot_spill_stores() {
        let rr = Reg::preg;
        let mut lc = LowerCtx::default();
        lc.insts.push(MInst::AluImm { op: AluOp::Add, sz: Sz::Q, flags: false, rd: rr(RAX), rn: rr(RAX), imm: 1 });
        lc.insts.push(MInst::AluImm { op: AluOp::Add, sz: Sz::Q, flags: false, rd: rr(RCX), rn: rr(RCX), imm: 2 });
        lc.insts.push(MInst::Mov { rd: rr(RDX), rm: rr(RDX) });
        lc.mblocks.push(MBlock { end: 3, ..MBlock::default() });

        // Positive (T20/T21): reload RDI <- Stack(5), unrelated inst on RAX, store Stack(5) <- RDI => elided!
        let mut edits = vec![
            forge_codegen::Edit { gap: 0, from: Loc::Stack(5), to: Loc::Reg(RDI), class: RegClass::Int },
            forge_codegen::Edit { gap: 1, from: Loc::Reg(RDI), to: Loc::Stack(5), class: RegClass::Int },
        ];
        elide_redundant_spill_stores(&lc, &mut edits);
        assert_eq!(edits.len(), 1, "redundant same-slot spill store should be elided: {edits:?}");
        assert_eq!(edits[0].from, Loc::Stack(5));

        // Negative (T23): RAX is modified by inst 0 before store back to Stack(5) => MUST NOT elide!
        let mut edits_mod = vec![
            forge_codegen::Edit { gap: 0, from: Loc::Stack(5), to: Loc::Reg(RAX), class: RegClass::Int },
            forge_codegen::Edit { gap: 1, from: Loc::Reg(RAX), to: Loc::Stack(5), class: RegClass::Int },
        ];
        elide_redundant_spill_stores(&lc, &mut edits_mod);
        assert_eq!(edits_mod.len(), 2, "modified reg spill must NOT be elided: {edits_mod:?}");

        // Negative (T24): reload from Stack(5), store to DIFFERENT Stack(6) => MUST NOT elide!
        let mut edits_diff = vec![
            forge_codegen::Edit { gap: 0, from: Loc::Stack(5), to: Loc::Reg(RDI), class: RegClass::Int },
            forge_codegen::Edit { gap: 1, from: Loc::Reg(RDI), to: Loc::Stack(6), class: RegClass::Int },
        ];
        elide_redundant_spill_stores(&lc, &mut edits_diff);
        assert_eq!(edits_diff.len(), 2, "different-slot spill copy must NOT be elided: {edits_diff:?}");
    }

    #[test]
    fn wave27_merge_zero_stores_v256_and_guards() {
        let base = Reg::vreg(forge_codegen::VReg(0));
        let z = Reg::vreg(forge_codegen::VReg(1));
        let make_lc = |avx: bool, has_volatile: bool, insts: Vec<MInst>| -> LowerCtx {
            let mut lc = LowerCtx::default();
            lc.avx = avx;
            lc.has_volatile = has_volatile;
            lc.vreg_class = vec![RegClass::Int, RegClass::Vector];
            let end = insts.len() as u32;
            lc.insts = insts;
            lc.mblocks.push(MBlock { end, ..MBlock::default() });
            lc
        };
        let st128 = |d: i32| MInst::Store { op: StoreOp::V128, rs: z, mem: AMode::Base { base, disp: d } };
        let vzero = MInst::VConst { rd: z, bits: [0, 0] };

        // Positive (T2_1): adjacent descending V128 zero stores past a disjoint StoreImm merge to V256.
        let mut lc = make_lc(
            true,
            false,
            vec![
                vzero,
                st128(16),
                MInst::StoreImm { sz: Sz::Q, imm: 7, mem: AMode::Base { base, disp: 32 } },
                st128(0),
            ],
        );
        let mut dead = vec![false; lc.insts.len()];
        assert!(merge_zero_stores_v256(&mut lc, &[], &mut dead));
        assert!(dead[1]);
        assert!(matches!(
            lc.insts[3],
            MInst::Store { op: StoreOp::V256, rs, mem: AMode::Base { base: b, disp: 0 } } if rs == z && b == base
        ));
        assert!(inst_uses_ymm(&lc.insts[3], false, true, true, false));

        // Negative (C2_1): aliasing StoreImm between V128 zero stores blocks merge.
        let mut lc_alias = make_lc(
            true,
            false,
            vec![vzero, st128(0), MInst::StoreImm { sz: Sz::B, imm: 7, mem: AMode::Base { base, disp: 0 } }, st128(16)],
        );
        let mut dead_a = vec![false; lc_alias.insts.len()];
        assert!(!merge_zero_stores_v256(&mut lc_alias, &[], &mut dead_a));

        // Negative (C2_2): base-register redefinition between V128 zero stores blocks merge.
        let mut lc_redef = make_lc(
            true,
            false,
            vec![vzero, st128(0), MInst::MovImm { sz: Sz::Q, rd: base, value: 64 }, st128(16)],
        );
        let mut dead_r = vec![false; lc_redef.insts.len()];
        assert!(!merge_zero_stores_v256(&mut lc_redef, &[], &mut dead_r));

        // Negative (C2_3): intervening call clobbering upper YMM blocks merge.
        let mut lc_call = make_lc(
            true,
            false,
            vec![
                vzero,
                st128(0),
                MInst::Call { target: forge_codegen::RelocTarget::Func(forge_ir::FuncId(0)), info: 0 },
                st128(16),
            ],
        );
        let infos = [CallInfo::default()];
        let mut dead_c = vec![false; lc_call.insts.len()];
        assert!(!merge_zero_stores_v256(&mut lc_call, &infos, &mut dead_c));

        // Negative: has_volatile or !avx blocks merge.
        let mut lc_vol = make_lc(true, true, vec![vzero, st128(0), st128(16)]);
        let mut dead_v = vec![false; lc_vol.insts.len()];
        assert!(!merge_zero_stores_v256(&mut lc_vol, &[], &mut dead_v));
        let mut lc_noavx = make_lc(false, false, vec![vzero, st128(0), st128(16)]);
        let mut dead_n = vec![false; lc_noavx.insts.len()];
        assert!(!merge_zero_stores_v256(&mut lc_noavx, &[], &mut dead_n));
    }

    #[test]
    fn wave27_encode_memcopy256_and_avx2_memset() {
        let rr = Reg::preg;
        // MemCopy256 emits 2x VEX.256 vmovups (load 0x10 + store 0x11) through ymm15.
        let copy = MInst::MemCopy256 {
            dst: AMode::Base { base: rr(RDI), disp: 0 },
            src: AMode::Base { base: rr(RSI), disp: 0 },
        };
        let bytes = encode_inst_avx(&copy, false, true, false).unwrap();
        assert_eq!(&bytes[..2], &[0xC5, 0x7C], "expected 2-byte VEX.256 prefix on vmovups ymm15 load: {bytes:02x?}");
        assert_eq!(bytes[2], 0x10);
        assert!(bytes.windows(2).any(|w| w == [0x7C, 0x11]), "expected vmovups ymm15 store: {bytes:02x?}");

        // AVX2 MemInline::Set (64B) emits vpbroadcastq ymm15, xmm15 (0x59) + 2x 32B vmovups stores (T1_2b, T1_3).
        let set64 = MInst::MemInline { kind: MemKind::Set, dst: rr(RDI), src: rr(RSI), len: 64 };
        let sbytes = encode_inst_avx(&set64, false, true, false).unwrap();
        assert!(
            sbytes.windows(4).any(|w| w[0] == 0xC4 && w[2] == 0x7D && w[3] == 0x59),
            "expected vpbroadcastq ymm15, xmm15: {sbytes:02x?}"
        );
        let st256_cnt = sbytes.windows(3).filter(|w| w == &[0xC5, 0x7C, 0x11]).count();
        assert_eq!(st256_cnt, 2, "64B AVX2 memset should emit 2x 32B stores: {sbytes:02x?}");

        // AVX MemInline::SetZero (64B) even with ymm=false emits 2x 32B stores (T1_2).
        let z64 = MInst::MemInline { kind: MemKind::SetZero, dst: rr(RDI), src: rr(RAX), len: 64 };
        let zbytes = encode_inst_avx(&z64, false, false, false).unwrap();
        let z_cnt = zbytes.windows(3).filter(|w| w == &[0xC5, 0x7C, 0x11]).count();
        assert_eq!(z_cnt, 2, "64B AVX SetZero should emit 2x 32B stores: {zbytes:02x?}");

        // Under `-Oz` (`min_size = true`) on a non-YMM function, AVX memops stay 16B and do not dirty YMM.
        assert_eq!(mem_copy_chunk(true, false, false, true), 16);
        assert_eq!(mem_copy_chunk(true, true, false, true), 32);
        let c32 = MInst::MemInline { kind: MemKind::Copy, dst: rr(RDI), src: rr(RSI), len: 32 };
        let s32 = MInst::MemInline { kind: MemKind::Set, dst: rr(RDI), src: rr(RSI), len: 32 };
        let z32 = MInst::MemInline { kind: MemKind::SetZero, dst: rr(RDI), src: rr(RAX), len: 32 };
        assert!(!inst_uses_ymm(&c32, false, true, true, true));
        assert!(!inst_uses_ymm(&s32, false, true, true, true));
        assert!(!inst_uses_ymm(&z32, false, true, true, true));
        assert!(inst_uses_ymm(&c32, true, true, true, true));
    }

    #[test]
    fn wave27_uinc_exact_and_carry_mask_shift_fusion_guards() {
        let rr = Reg::preg;
        // W27.1 `u_inc_exact` and `shl_mask_imm32` positive & negative boundary cases
        // (matching Lean `uIncExact`, `w27_1_uinc_b_127_equiv`, `w27_1_mask31_is_i32_min`).
        assert_eq!(u_inc_exact(Sz::B, 0x19), Some(0x1a));
        assert_eq!(u_inc_exact(Sz::B, 127), Some(128));
        assert_eq!(u_inc_exact(Sz::B, -2), Some(255));   // 254 -> 255
        assert_eq!(u_inc_exact(Sz::B, -1), None);        // 255 wraps! (`w27_1_cex_b8_255`)
        assert_eq!(u_inc_exact(Sz::B, 255), None);       // 255 wraps!
        assert_eq!(u_inc_exact(Sz::W, 32767), Some(32768));
        assert_eq!(u_inc_exact(Sz::W, -1), None);        // 65535 wraps!
        assert_eq!(u_inc_exact(Sz::L, i32::MAX), Some(i32::MIN));
        assert_eq!(u_inc_exact(Sz::L, -1), None);        // u32::MAX wraps!
        assert_eq!(u_inc_exact(Sz::Q, i32::MAX), None);  // `w27_1_cex_q64_i32_max`
        assert_eq!(u_inc_exact(Sz::Q, -1), None);        // `w27_1_cex_q64_neg1`
        assert_eq!(u_inc_exact(Sz::Q, -2), Some(-1));
        assert_eq!(u_inc_exact(Sz::Q, 0), Some(1));
        assert_eq!(shl_mask_imm32(0), None);
        assert_eq!(shl_mask_imm32(1), Some(2));
        assert_eq!(shl_mask_imm32(5), Some(32));
        assert_eq!(shl_mask_imm32(30), Some(1 << 30));
        assert_eq!(shl_mask_imm32(31), Some(i32::MIN));
        assert_eq!(shl_mask_imm32(32), None);

        let ret_uses = |regs: &[PReg]| -> CallInfo {
            let mut uses = forge_codegen::PRegSet::EMPTY;
            for &r in regs {
                uses = uses.with(r);
            }
            CallInfo { uses, ..Default::default() }
        };
        let run_opt = |insts: Vec<MInst>, ret_info: CallInfo, edits: Vec<forge_codegen::Edit>| -> Vec<MInst> {
            let n = insts.len();
            let mut lc = LowerCtx::default();
            lc.call_infos.push(ret_info);
            lc.insts = insts;
            lc.mblocks.push(MBlock { id: 0, start: 0, end: n as u32, ..MBlock::default() });
            lc.num_mblock_ids = 1;
            lc.emit_seq = vec![0];
            let mut ec = EmitCtx {
                forward: vec![0],
                live_blocks: vec![0],
                dead_inst: vec![false; n],
                scratch_bool: vec![false; n],
                ..Default::default()
            };
            ec.ra_out.edits = edits;
            optimize_setcc_and_flags(&mut lc, &mut ec, None);
            lc.insts
        };

        // Positive (W27.1a): `CmpImm(B, RDI, 0x19) + Setcc(Be, RDI) + ShiftImm(Shl, L, RDI, RDI, 5)`
        // -> `CmpImm(B, RDI, 0x1a) + SbbMask(L, RDI) + AluImm(And, L, RDI, RDI, 0x20)`.
        let pos = run_opt(
            vec![
                MInst::CmpImm { sz: Sz::B, rn: rr(RDI), imm: 0x19 },
                MInst::Setcc { cc: Cc::Be, rd: rr(RDI) },
                MInst::ShiftImm { op: ShOp::Shl, sz: Sz::L, rd: rr(RDI), rn: rr(RDI), amt: 5 },
                MInst::Alu { op: AluOp::Or, sz: Sz::L, flags: false, rd: rr(RAX), rn: rr(RSI), rm: rr(RDI) },
                MInst::Ret { info: 0 },
            ],
            ret_uses(&[RAX]),
            Vec::new(),
        );
        assert_eq!(pos[0], MInst::CmpImm { sz: Sz::B, rn: rr(RDI), imm: 0x1a });
        assert_eq!(pos[1], MInst::SbbMask { sz: Sz::L, rd: rr(RDI) });
        assert_eq!(pos[2], MInst::AluImm { op: AluOp::And, sz: Sz::L, flags: false, rd: rr(RDI), rn: rr(RDI), imm: 0x20 });

        // Positive (W27.1a, amt == 31, dead flags): `and r32, i32::MIN`.
        let pos31 = run_opt(
            vec![
                MInst::Cmp { sz: Sz::Q, rn: rr(RSI), rm: rr(RDI) },
                MInst::Setcc { cc: Cc::B, rd: rr(RAX) },
                MInst::ShiftImm { op: ShOp::Shl, sz: Sz::Q, rd: rr(RAX), rn: rr(RAX), amt: 31 },
                MInst::Ret { info: 0 },
            ],
            ret_uses(&[RAX]),
            Vec::new(),
        );
        assert_eq!(pos31[1], MInst::SbbMask { sz: Sz::L, rd: rr(RAX) });
        assert_eq!(pos31[2], MInst::AluImm { op: AluOp::And, sz: Sz::L, flags: false, rd: rr(RAX), rn: rr(RAX), imm: i32::MIN });

        // Negative 1 (single-cause: `Q + i32::MAX` rejected by `u_inc_exact`).
        let neg_imax = run_opt(
            vec![
                MInst::CmpImm { sz: Sz::Q, rn: rr(RDI), imm: i32::MAX },
                MInst::Setcc { cc: Cc::Be, rd: rr(RDI) },
                MInst::ShiftImm { op: ShOp::Shl, sz: Sz::L, rd: rr(RDI), rn: rr(RDI), amt: 5 },
                MInst::Mov { rd: rr(RAX), rm: rr(RDI) },
                MInst::Ret { info: 0 },
            ],
            ret_uses(&[RAX]),
            Vec::new(),
        );
        assert!(matches!(neg_imax[1], MInst::Setcc { cc: Cc::Be, .. }), "Q + i32::MAX must not fuse");

        // Negative 2 (single-cause: `amt == 32` rejected by `shl_mask_imm32`; same dst, dead flags).
        let neg_amt32 = run_opt(
            vec![
                MInst::Cmp { sz: Sz::Q, rn: rr(RSI), rm: rr(RDI) },
                MInst::Setcc { cc: Cc::B, rd: rr(RAX) },
                MInst::ShiftImm { op: ShOp::Shl, sz: Sz::Q, rd: rr(RAX), rn: rr(RAX), amt: 32 },
                MInst::Ret { info: 0 },
            ],
            ret_uses(&[RAX]),
            Vec::new(),
        );
        assert!(matches!(neg_amt32[1], MInst::Setcc { cc: Cc::B, .. }), "amt == 32 must not fuse");

        // Negative 3 (single-cause: separate dst `RDX != RAX` with `RAX` genuinely live at `Ret`,
        // valid `amt = 5`, dead flags — fails ONLY because `s_rd != rd && !rd_dead_after_k`).
        let neg_live_rd = run_opt(
            vec![
                MInst::Cmp { sz: Sz::Q, rn: rr(RSI), rm: rr(RDI) },
                MInst::Setcc { cc: Cc::B, rd: rr(RAX) },
                MInst::ShiftImm { op: ShOp::Shl, sz: Sz::L, rd: rr(RDX), rn: rr(RAX), amt: 5 },
                MInst::Ret { info: 0 },
            ],
            ret_uses(&[RAX, RDX]),
            Vec::new(),
        );
        assert!(matches!(neg_live_rd[1], MInst::Setcc { cc: Cc::B, .. }), "live rd with srd != rd must not fuse");

        // Negative 4 (single-cause: `Sz::Q`, `amt == 31`, live flags after `Shl` via `Setcc(S)` —
        // fails ONLY because `ec.scratch_bool[k]` is true, `w27_1_cex_live_flags_q64_shl31`).
        let neg_live_flags = run_opt(
            vec![
                MInst::Cmp { sz: Sz::Q, rn: rr(RSI), rm: rr(RDI) },
                MInst::Setcc { cc: Cc::B, rd: rr(RDI) },
                MInst::ShiftImm { op: ShOp::Shl, sz: Sz::Q, rd: rr(RDI), rn: rr(RDI), amt: 31 },
                MInst::Setcc { cc: Cc::S, rd: rr(RAX) },
                MInst::Ret { info: 0 },
            ],
            ret_uses(&[RAX, RDI]),
            Vec::new(),
        );
        assert!(matches!(neg_live_flags[1], MInst::Setcc { cc: Cc::B, .. }), "live flags after Shl must not fuse");
    }

    #[test]
    fn wave27_w27_3_hoist_rejects_compound_float_cc_and_bt_setters() {
        let rr = Reg::preg;
        let frame = Frame {
            win64: false, win64_abi: false, msvc: false, avx: false, avx2: false,
            ymm: false, zmm: false, features: Default::default(), needs_vzeroupper: false,
            sysv_wide_param: false, xscratch: 15, needs_frame: false, red_zone: false,
            fp: false, fp_bias: 0, saved: Vec::new(), saved_xmm: Vec::new(), locals: 0,
            realign: 0, spill_off: Vec::new(), funclet: false, parent_slots: Vec::new(),
            unwind_help: None,
        };
        let emit_block = |insts: Vec<MInst>, dead_inst: Vec<bool>| -> Vec<u8> {
            let n = insts.len();
            assert_eq!(n, dead_inst.len());
            let mut flags_after = vec![false; n];
            let mut live = false;
            for i in (0..n).rev() {
                flags_after[i] = live;
                if !dead_inst[i] {
                    let mi = insts[i];
                    live = mi.reads_flags() || (live && mi.keeps_flags());
                }
            }
            let mut lc = LowerCtx::default();
            lc.call_infos.push(CallInfo::default());
            lc.insts = insts;
            lc.mblocks.push(MBlock { id: 0, start: 0, end: n as u32, ..MBlock::default() });
            lc.num_mblock_ids = 1;
            lc.emit_seq = vec![0];
            let mut ec = EmitCtx {
                forward: vec![0],
                live_blocks: vec![0],
                dead_inst,
                scratch_bool: flags_after,
                entry_tests: vec![NONE],
                dirty_upper: vec![false],
                ..Default::default()
            };
            emit_once(&lc, &mut ec, &frame, &[], &[], false, None).unwrap();
            ec.code
        };
        let has_bytes = |code: &[u8], pat: &[u8]| code.windows(pat.len()).any(|w| w == pat);
        let xor_eax = [0x31, 0xc0];
        let movzx_eax_al = [0x0f, 0xb6, 0xc0];

        // 1. Single-cause compound float `Setcc(FEq | FNe)` guard (`is_single_hw_cc`):
        //    Positive control (`Cc::E`): `FCmp; Mov; Setcc(E, RAX)` DOES hoist `xor eax, eax`
        //    before `ucomisd` and drops trailing `movzx eax, al`.
        let pos_fcmp = emit_block(
            vec![
                MInst::FCmp { sz: FSz::D, rn: rr(PReg(16)), rm: rr(PReg(17)) },
                MInst::Mov { rd: rr(RSI), rm: rr(RDI) },
                MInst::Setcc { cc: Cc::E, rd: rr(RAX) },
                MInst::Ret { info: 0 },
            ],
            vec![false; 4],
        );
        assert!(pos_fcmp.starts_with(&xor_eax), "positive FCmp+Setcc(E) must hoist xor eax, eax: {pos_fcmp:02x?}");
        assert!(!has_bytes(&pos_fcmp, &movzx_eax_al), "positive FCmp+Setcc(E) must omit movzx: {pos_fcmp:02x?}");

        //    Single-cause negative (`Cc::FEq` and `Cc::FNe`): IDENTICAL block with only
        //    `Cc::E` changed to `Cc::FEq` / `Cc::FNe` MUST NOT hoist `xor eax, eax` and MUST
        //    keep `movzx eax, al` (fails immediately if `is_single_hw_cc` is removed).
        for compound_cc in [Cc::FEq, Cc::FNe] {
            let neg_fcmp = emit_block(
                vec![
                    MInst::FCmp { sz: FSz::D, rn: rr(PReg(16)), rm: rr(PReg(17)) },
                    MInst::Mov { rd: rr(RSI), rm: rr(RDI) },
                    MInst::Setcc { cc: compound_cc, rd: rr(RAX) },
                    MInst::Ret { info: 0 },
                ],
                vec![false; 4],
            );
            assert!(
                !has_bytes(&neg_fcmp, &xor_eax),
                "W27.3 must NOT hoist xor for compound float {compound_cc:?}: {neg_fcmp:02x?}"
            );
            assert!(
                has_bytes(&neg_fcmp, &movzx_eax_al),
                "W27.3 must keep movzx for compound float {compound_cc:?}: {neg_fcmp:02x?}"
            );
        }

        // 2. Single-cause `Bt` / `BtImm` setter guard (`is_full_flag_setter`):
        //    Positive control (`CmpImm`): `CmpImm; dead; Setcc(B, RAX)` DOES hoist `xor eax, eax`
        //    before `cmp` and emits `setb al` without `movzx`.
        let pos_cmp_dead = emit_block(
            vec![
                MInst::CmpImm { sz: Sz::Q, rn: rr(RDI), imm: 3 },
                MInst::Mov { rd: rr(R8), rm: rr(R9) },
                MInst::Setcc { cc: Cc::B, rd: rr(RAX) },
                MInst::Ret { info: 0 },
            ],
            vec![false, true, false, false],
        );
        assert!(pos_cmp_dead.starts_with(&xor_eax), "positive CmpImm+dead+Setcc(B) must hoist xor: {pos_cmp_dead:02x?}");
        assert!(has_bytes(&pos_cmp_dead, &[0x0f, 0x92, 0xc0]), "positive CmpImm+dead+Setcc(B) must emit setb al: {pos_cmp_dead:02x?}");

        //    Single-cause negative (`BtImm` across dead inst, `Bt` across dead inst, and adjacent `BtImm`):
        //    IDENTICAL block with only the flag setter changed to `BtImm` / `Bt` MUST NOT hoist
        //    `xor eax, eax` (matching `Wave27Isel.w27_3_cex_bt_hoist_clobbers_zf`; fails immediately
        //    if `Bt`/`BtImm` hoisting is re-enabled).
        let neg_btimm_dead = emit_block(
            vec![
                MInst::BtImm { rn: rr(RDI), bit: 3 },
                MInst::Mov { rd: rr(R8), rm: rr(R9) },
                MInst::Setcc { cc: Cc::B, rd: rr(RAX) },
                MInst::Ret { info: 0 },
            ],
            vec![false, true, false, false],
        );
        assert!(!has_bytes(&neg_btimm_dead, &xor_eax), "W27.3 must NOT hoist xor before BtImm+dead+Setcc(B): {neg_btimm_dead:02x?}");
        assert!(neg_btimm_dead.starts_with(&[0x0f, 0xba, 0xe7, 0x03]), "BtImm must remain first instruction: {neg_btimm_dead:02x?}");

        let neg_bt_dead = emit_block(
            vec![
                MInst::Bt { sz: Sz::Q, rn: rr(RDI), rm: rr(RSI) },
                MInst::Mov { rd: rr(R8), rm: rr(R9) },
                MInst::Setcc { cc: Cc::Ae, rd: rr(RAX) },
                MInst::Ret { info: 0 },
            ],
            vec![false, true, false, false],
        );
        assert!(!has_bytes(&neg_bt_dead, &xor_eax), "W27.3 must NOT hoist xor before Bt+dead+Setcc(Ae): {neg_bt_dead:02x?}");

        let neg_btimm_mid = emit_block(
            vec![
                MInst::BtImm { rn: rr(RDI), bit: 3 },
                MInst::Mov { rd: rr(RSI), rm: rr(RDX) },
                MInst::Setcc { cc: Cc::B, rd: rr(RAX) },
                MInst::Ret { info: 0 },
            ],
            vec![false; 4],
        );
        assert!(!has_bytes(&neg_btimm_mid, &xor_eax), "W27.3 must NOT hoist xor before BtImm+Mov+Setcc(B): {neg_btimm_mid:02x?}");

        //    Also verify W27.3-only setter (`AluMem`) rejects `Setcc(FEq)` while accepting `Setcc(E)`.
        let pos_alumem = emit_block(
            vec![
                MInst::AluMem { op: AluOp::Add, sz: Sz::Q, rd: rr(RDI), rn: rr(RDI), mem: AMode::Base { base: rr(RSI), disp: 0 } },
                MInst::Setcc { cc: Cc::E, rd: rr(RAX) },
                MInst::Ret { info: 0 },
            ],
            vec![false; 3],
        );
        assert!(pos_alumem.starts_with(&xor_eax), "W27.3 AluMem+Setcc(E) must hoist xor: {pos_alumem:02x?}");
        let neg_alumem_feq = emit_block(
            vec![
                MInst::AluMem { op: AluOp::Add, sz: Sz::Q, rd: rr(RDI), rn: rr(RDI), mem: AMode::Base { base: rr(RSI), disp: 0 } },
                MInst::Setcc { cc: Cc::FEq, rd: rr(RAX) },
                MInst::Ret { info: 0 },
            ],
            vec![false; 3],
        );
        assert!(!has_bytes(&neg_alumem_feq, &xor_eax), "W27.3 AluMem+Setcc(FEq) must NOT hoist xor: {neg_alumem_feq:02x?}");
        assert!(has_bytes(&neg_alumem_feq, &movzx_eax_al), "W27.3 AluMem+Setcc(FEq) must keep movzx: {neg_alumem_feq:02x?}");

        //    Also verify partial setter `AluImm(Add, imm: 1)` (may lower to `inc`) does not hoist.
        let neg_inc = emit_block(
            vec![
                MInst::AluImm { op: AluOp::Add, sz: Sz::Q, flags: true, rd: rr(RDI), rn: rr(RDI), imm: 1 },
                MInst::Setcc { cc: Cc::E, rd: rr(RAX) },
                MInst::Ret { info: 0 },
            ],
            vec![false; 3],
        );
        assert!(!has_bytes(&neg_inc, &xor_eax), "W27.3 must NOT hoist xor before Add 1 (possible inc): {neg_inc:02x?}");
        assert!(has_bytes(&neg_inc, &movzx_eax_al), "W27.3 must keep movzx after Add 1: {neg_inc:02x?}");
    }

    #[test]
    fn wave27_w27_3_hoist_requires_cache_free_setcc_destination() {
        // Review P1/P2 (round 4): hoisting `xor d, d` before the flag setter must not change
        // the emitter's constant cache that the intervening instructions encode from. So the
        // hoist only fires when `d` carries no cached fact, and R11's cache is never cleared.
        let rr = Reg::preg;
        let frame = Frame {
            win64: false, win64_abi: false, msvc: false, avx: false, avx2: false,
            ymm: false, zmm: false, features: Default::default(), needs_vzeroupper: false,
            sysv_wide_param: false, xscratch: 15, needs_frame: false, red_zone: false,
            fp: false, fp_bias: 0, saved: Vec::new(), saved_xmm: Vec::new(), locals: 0,
            realign: 0, spill_off: Vec::new(), funclet: false, parent_slots: Vec::new(),
            unwind_help: None,
        };
        let emit_block = |insts: Vec<MInst>| -> Vec<u8> {
            let n = insts.len();
            let dead_inst = vec![false; n];
            let mut flags_after = vec![false; n];
            let mut live = false;
            for i in (0..n).rev() {
                flags_after[i] = live;
                let mi = insts[i];
                live = mi.reads_flags() || (live && mi.keeps_flags());
            }
            let mut lc = LowerCtx::default();
            lc.call_infos.push(CallInfo::default());
            lc.insts = insts;
            lc.mblocks.push(MBlock { id: 0, start: 0, end: n as u32, ..MBlock::default() });
            lc.num_mblock_ids = 1;
            lc.emit_seq = vec![0];
            let mut ec = EmitCtx {
                forward: vec![0],
                live_blocks: vec![0],
                dead_inst,
                scratch_bool: flags_after,
                entry_tests: vec![NONE],
                dirty_upper: vec![false],
                ..Default::default()
            };
            emit_once(&lc, &mut ec, &frame, &[], &[], false, None).unwrap();
            ec.code
        };
        let has_bytes = |code: &[u8], pat: &[u8]| code.windows(pat.len()).any(|w| w == pat);
        let xor_eax = [0x31, 0xc0];
        let movzx_eax_al = [0x0f, 0xb6, 0xc0];
        let store = MInst::StoreImm { sz: Sz::Q, imm: 256, mem: AMode::Base { base: rr(RDX), disp: 0 } };
        let cmp = MInst::Cmp { sz: Sz::Q, rn: rr(RDI), rm: rr(RSI) };
        let setcc = MInst::Setcc { cc: Cc::E, rd: rr(RAX) };

        // Positive control: RAX carries no cached fact, so the hoist fires.
        let pos = emit_block(vec![cmp, store, setcc, MInst::Ret { info: 0 }]);
        assert!(pos.starts_with(&xor_eax), "cache-free RAX must hoist xor eax, eax: {pos:02x?}");
        assert!(!has_bytes(&pos, &movzx_eax_al), "cache-free RAX must omit movzx: {pos:02x?}");

        // Single cause: RAX holds a cached constant (256) when the flag setter is reached.
        // The hoist must not fire; the setcc keeps its movzx after the original flag use.
        let neg = emit_block(vec![
            MInst::MovImm { sz: Sz::Q, rd: rr(RAX), value: 256 },
            cmp,
            store,
            setcc,
            MInst::Ret { info: 0 },
        ]);
        assert!(
            has_bytes(&neg, &movzx_eax_al),
            "W27.3 must NOT hoist xor over a setcc destination with a cached constant: {neg:02x?}"
        );

        // R11 cache: repeated 64-bit stores of one immediate materialize it once in R11
        // (`mov r11d, 256`). The store after the compare must reuse R11, hoist or not.
        let r11 = emit_block(vec![store, cmp, store, setcc, MInst::Ret { info: 0 }]);
        let mov_r11d_256 = [0x41, 0xbb, 0x00, 0x01, 0x00, 0x00];
        let store_r11 = [0x4c, 0x89, 0x1a]; // mov [rdx], r11
        let count = |pat: &[u8]| r11.windows(pat.len()).filter(|w| *w == pat).count();
        assert!(has_bytes(&r11, &xor_eax), "cache-free RAX must still hoist with R11 cached: {r11:02x?}");
        assert_eq!(count(&mov_r11d_256), 1, "R11 is materialized once: {r11:02x?}");
        assert_eq!(count(&store_r11), 2, "the hoist must keep R11's cached constant: {r11:02x?}");
    }

    #[test]
    fn wave27_spill_reload_ext_and_unsigned_ext_shl_folding() {
        let rr = Reg::preg;
        let ret_uses = |regs: &[PReg]| -> CallInfo {
            let mut uses = forge_codegen::PRegSet::EMPTY;
            for &r in regs {
                uses = uses.with(r);
            }
            CallInfo { uses, ..Default::default() }
        };
        // Positive 1 (W27.4a, overwriting `rd == pr` with `p` live after):
        // `Edit(Stack(3) -> Reg(R10)) + Ext(false, L -> L, R10, R10)` -> `Load(U32, R10, Spill(3))`.
        let mut lc = LowerCtx::default();
        lc.call_infos.push(ret_uses(&[R10]));
        lc.insts = vec![
            MInst::Ext { signed: false, from: Sz::L, to: Sz::L, rd: rr(R10), rn: rr(R10) },
            MInst::Ret { info: 0 },
        ];
        lc.mblocks.push(MBlock { id: 0, start: 0, end: 2, ..MBlock::default() });
        lc.num_mblock_ids = 1;
        lc.emit_seq = vec![0];
        let mut ec = EmitCtx {
            forward: vec![0],
            scratch_bool: vec![false; 2],
            ..Default::default()
        };
        ec.ra_out.edits.push(forge_codegen::Edit {
            gap: 0, from: Loc::Stack(3), to: Loc::Reg(R10), class: RegClass::Int,
        });
        compute_dead_insts(&mut lc, &mut ec);
        assert_eq!(lc.insts[0], MInst::Load { op: LoadOp::U32, rd: rr(R10), mem: AMode::Spill(3) });
        assert!(ec.ra_out.edits.is_empty(), "spill reload edit should fold into extending Load");

        // Positive 2 (W27.4a, separate `rd != pr` with `p` dead after):
        // `Edit(Stack(3) -> Reg(R10)) + Ext(true, B -> Q, RAX, R10)` -> `Load(S8Q, RAX, Spill(3))`.
        let mut lc_sep = LowerCtx::default();
        lc_sep.call_infos.push(ret_uses(&[RAX]));
        lc_sep.insts = vec![
            MInst::Ext { signed: true, from: Sz::B, to: Sz::Q, rd: rr(RAX), rn: rr(R10) },
            MInst::Ret { info: 0 },
        ];
        lc_sep.mblocks.push(MBlock { id: 0, start: 0, end: 2, ..MBlock::default() });
        lc_sep.num_mblock_ids = 1;
        lc_sep.emit_seq = vec![0];
        let mut ec_sep = EmitCtx {
            forward: vec![0],
            scratch_bool: vec![false; 2],
            ..Default::default()
        };
        ec_sep.ra_out.edits.push(forge_codegen::Edit {
            gap: 0, from: Loc::Stack(3), to: Loc::Reg(R10), class: RegClass::Int,
        });
        compute_dead_insts(&mut lc_sep, &mut ec_sep);
        assert_eq!(lc_sep.insts[0], MInst::Load { op: LoadOp::S8Q, rd: rr(RAX), mem: AMode::Spill(3) });
        assert!(ec_sep.ra_out.edits.is_empty(), "dead-source spill reload edit should fold into S8Q Load");

        // Negative 1 (W27.4a, `w27_4_cex_spill_slot_overwritten`): intervening edit overwrites slot 3
        // after the reload and before `Ext` -> MUST NOT fold!
        let mut lc_ow = LowerCtx::default();
        lc_ow.call_infos.push(ret_uses(&[R10]));
        lc_ow.insts = vec![
            MInst::Ext { signed: false, from: Sz::L, to: Sz::L, rd: rr(R10), rn: rr(R10) },
            MInst::Ret { info: 0 },
        ];
        lc_ow.mblocks.push(MBlock { id: 0, start: 0, end: 2, ..MBlock::default() });
        lc_ow.num_mblock_ids = 1;
        lc_ow.emit_seq = vec![0];
        let mut ec_ow = EmitCtx {
            forward: vec![0],
            scratch_bool: vec![false; 2],
            ..Default::default()
        };
        ec_ow.ra_out.edits.push(forge_codegen::Edit {
            gap: 0, from: Loc::Stack(3), to: Loc::Reg(R10), class: RegClass::Int,
        });
        ec_ow.ra_out.edits.push(forge_codegen::Edit {
            gap: 0, from: Loc::Reg(RDI), to: Loc::Stack(3), class: RegClass::Int,
        });
        compute_dead_insts(&mut lc_ow, &mut ec_ow);
        assert!(matches!(lc_ow.insts[0], MInst::Ext { .. }), "overwritten spill slot must not fold into Ext");
        assert_eq!(ec_ow.ra_out.edits.len(), 2, "reload edit must remain when slot is overwritten");

        // Negative 2 (W27.4a, `w27_4_cex_spill_p_live_out`): `rd != rn` (`RAX != R10`) with `R10`
        // still live at `Ret` -> MUST NOT fold!
        let mut lc_live = LowerCtx::default();
        lc_live.call_infos.push(ret_uses(&[RAX, R10]));
        lc_live.insts = vec![
            MInst::Ext { signed: false, from: Sz::L, to: Sz::L, rd: rr(RAX), rn: rr(R10) },
            MInst::Ret { info: 0 },
        ];
        lc_live.mblocks.push(MBlock { id: 0, start: 0, end: 2, ..MBlock::default() });
        lc_live.num_mblock_ids = 1;
        lc_live.emit_seq = vec![0];
        let mut ec_live = EmitCtx {
            forward: vec![0],
            scratch_bool: vec![false; 2],
            ..Default::default()
        };
        ec_live.ra_out.edits.push(forge_codegen::Edit {
            gap: 0, from: Loc::Stack(3), to: Loc::Reg(R10), class: RegClass::Int,
        });
        compute_dead_insts(&mut lc_live, &mut ec_live);
        assert!(matches!(lc_live.insts[0], MInst::Ext { .. }), "live source R10 with rd != rn must not fold");
        assert_eq!(ec_live.ra_out.edits.len(), 1);

        // Negative 3 (W27.4a, `w27_4_cex_spill_p_touched_by_mid`): intervening edit reads `R10` -> MUST NOT fold!
        let mut lc_rd = LowerCtx::default();
        lc_rd.call_infos.push(ret_uses(&[R10, RSI]));
        lc_rd.insts = vec![
            MInst::Ext { signed: false, from: Sz::L, to: Sz::L, rd: rr(R10), rn: rr(R10) },
            MInst::Ret { info: 0 },
        ];
        lc_rd.mblocks.push(MBlock { id: 0, start: 0, end: 2, ..MBlock::default() });
        lc_rd.num_mblock_ids = 1;
        lc_rd.emit_seq = vec![0];
        let mut ec_rd = EmitCtx {
            forward: vec![0],
            scratch_bool: vec![false; 2],
            ..Default::default()
        };
        ec_rd.ra_out.edits.push(forge_codegen::Edit {
            gap: 0, from: Loc::Stack(3), to: Loc::Reg(R10), class: RegClass::Int,
        });
        ec_rd.ra_out.edits.push(forge_codegen::Edit {
            gap: 0, from: Loc::Reg(R10), to: Loc::Reg(RSI), class: RegClass::Int,
        });
        compute_dead_insts(&mut lc_rd, &mut ec_rd);
        assert!(matches!(lc_rd.insts[0], MInst::Ext { .. }), "intervening read of R10 must not fold");
        assert_eq!(ec_rd.ra_out.edits.len(), 2);

        // Positive & Negative (W27.4b): `Ext(false, L -> L, RDI, RDI) + ShiftImm(Shl, Q, RDI, RDI, 32)`
        // kills `Ext` when flags are dead, and KEEPS `Ext` when flags are live (`w27_4_cex_ext_shl64_cf_boundary`).
        for flags_live in [false, true] {
            let mut lc_s = LowerCtx::default();
            lc_s.call_infos.push(ret_uses(&[RAX]));
            lc_s.insts = vec![
                MInst::Ext { signed: false, from: Sz::L, to: Sz::L, rd: rr(RDI), rn: rr(RDI) },
                MInst::ShiftImm { op: ShOp::Shl, sz: Sz::Q, rd: rr(RDI), rn: rr(RDI), amt: 32 },
                MInst::Mov { rd: rr(RAX), rm: rr(RDI) },
                MInst::Ret { info: 0 },
            ];
            lc_s.mblocks.push(MBlock { id: 0, start: 0, end: 4, ..MBlock::default() });
            lc_s.num_mblock_ids = 1;
            lc_s.emit_seq = vec![0];
            let mut ec_s = EmitCtx {
                forward: vec![0],
                scratch_bool: vec![false, flags_live, false, false],
                ..Default::default()
            };
            compute_dead_insts(&mut lc_s, &mut ec_s);
            assert_eq!(ec_s.dead_inst[0], !flags_live, "flags_live={flags_live} mismatch");
        }
    }

}
