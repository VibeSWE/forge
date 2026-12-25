//! Linear-scan register allocation with live-range splitting.
//!
//! The algorithm follows Wimmer & Franz, *Linear Scan Register Allocation on
//! SSA Form* (CGO 2010), simplified:
//!
//! * **Input** ([`RaFunc`]): machine instructions in their final linear
//!   order, grouped in blocks, each with register [`Operand`]s. Virtual
//!   registers are in SSA form (one definition each). Control-flow joins use
//!   block parameters: a block with exactly one successor may pass
//!   arguments to that successor's parameters. Physical-register operands
//!   (ABI constraints) are allowed but must be block-local: a preg is defined
//!   and used within one block (or used at the entry block before being
//!   defined, for incoming arguments).
//! * **Positions**: instruction `i` reads its uses at position `2i` and
//!   writes its defs at `2i+1` (early defs at `2i`). Moves inserted by the
//!   allocator live in the *gap* before instruction `i` (between `2i-1` and
//!   `2i`).
//! * **Liveness**: per-vreg path exploration from uses to the definition
//!   (SSA makes this output-sensitive: no per-block bit vectors).
//! * **Allocation**: intervals (lists of ranges with holes) are processed by
//!   start position. A free register is taken for the whole interval when
//!   possible (move hints first, caller-saved before callee-saved);
//!   otherwise the interval is split where the register stops being free.
//!   When no register is free, the interval whose next use is farthest away
//!   (around a loop: on its next turn) is split and spilled, or inside a
//!   loop first the one whose spill costs the fewest loads and stores per
//!   turn (see [`RegAllocator::set_loop_spill_costs`]). Every use gets a
//!   register; spilled pieces are reloaded by moves before their next use.
//!   A piece whose next use is in a loop that begins after the place where
//!   it lost its register starts at the header of the outermost such loop,
//!   so that edge resolution reloads it on the edges entering the loop and
//!   not on every turn. It only takes a register that is free through the
//!   loop: it evicts nothing, and otherwise waits in its slot for the use.
//! * **Resolution**: moves between split pieces inside blocks, data-flow
//!   resolution on CFG edges (including block-parameter moves), and one
//!   spill store right after each spilled value's definition (later stores
//!   to its slot are redundant in SSA and elided). Moves at one gap form a
//!   parallel move that is sequentialized with one scratch location.
//!   A spilled block parameter and its spilled arguments share one slot
//!   when their live ranges allow it: the edge then moves nothing, and a
//!   parameter defined in a register is stored on the edges that do not
//!   already have it in the slot instead of at the block start (a value
//!   that waits in memory around a loop costs no store per turn).
//!   A value with a slot is sent back to it where its
//!   register only costs reloads: between two uses far apart in the linear
//!   order, when the blocks in between are entered from places where it
//!   is in the slot, and after its last use (see `trim_reloads`).
//!   Once spill placement is settled, pieces can change registers to elide
//!   copies at instructions, split boundaries, and CFG edges.
//! * **Vector values** ([`RegClass::Vector`]): allocated in the float bank
//!   together with `Float` values, but the [`RegEnv::partially_saved`]
//!   registers count as clobbered by every call for them (e.g. AArch64
//!   preserves only the low 64 bits of v8-v15), their spill slots are 16
//!   bytes, and 128-bit parallel-move cycles are broken through a 16-byte
//!   spill slot instead of [`Loc::Scratch`]. Every [`Edit`] carries the class
//!   of the value it moves.
//!
//! The ISA must split critical edges: on an edge `P -> S`, either `P` has a
//! single successor (moves go before `P`'s terminator) or `S` has a single
//! predecessor (moves go at the start of `S`).

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use smallvec::SmallVec;

pub use crate::moves::Loc;
use crate::moves::sequentialize_with_fanout;
use crate::reg::*;

/// The register file description the allocator works with.
#[derive(Clone, Debug)]
pub struct RegEnv {
    /// Allocatable registers per bank ([`RegClass::bank`]), in preference
    /// order. Put caller-saved registers first.
    pub allocatable: [Vec<PReg>; RegClass::NUM_BANKS],
    /// Callee-saved registers (using one costs a save/restore).
    pub callee_saved: PRegSet,
    /// Callee-saved registers that calls preserve only partially (the low
    /// bits): for [`RegClass::Vector`] values they count as clobbered by
    /// every instruction with a clobber set.
    pub partially_saved: PRegSet,
    /// Spill-slot width of [`RegClass::Vector`] values in 8-byte units:
    /// `2` for 128-bit `xmm`/`v`, `4` for 256-bit `ymm` in AVX functions,
    /// `8` for 512-bit `zmm` in AVX-512 functions. No other value is valid.
    pub vector_units: u32,
}

impl RegEnv {
    /// Spill-slot width of `class` in 8-byte units.
    #[inline]
    pub fn slot_units(&self, class: RegClass) -> u32 {
        if class == RegClass::Vector {
            debug_assert!(matches!(self.vector_units, 2 | 4 | 8));
            self.vector_units
        } else {
            1
        }
    }
}

/// Instruction flag: a register-to-register copy `Def(dst), Use(src)`.
pub const INST_IS_MOVE: u8 = 1;
/// Instruction flag: operand 0 (a `Def`) prefers the register of operand 1
/// (a `Use`), e.g. a destructive two-address instruction that otherwise
/// needs a copy first (AArch64 `ins`, `bsl`). Only a hint.
pub const INST_REUSE_HINT: u8 = 2;
/// Instruction flag, with [`INST_REUSE_HINT`]: the operation commutes, so
/// operand 0 may as well take the register of operand 2 (the ISA then
/// swaps the two inputs instead of copying).
pub const INST_REUSE_COMMUTES: u8 = 8;
/// Instruction flag, with [`INST_REUSE_HINT`]: the operation has a form that
/// writes another register at the same cost (x86 `lea` for an add), so a copy
/// elsewhere matters more.
pub const INST_REUSE_FREE: u8 = 16;
/// Instruction flag, on the terminator of a block whose last call may
/// unwind: the successors after the first are entered from that call, not
/// from the end of the block.
pub const INST_UNWINDS: u8 = 4;
pub const NO_CLOBBER: u16 = u16::MAX;

#[derive(Copy, Clone, Debug, Default)]
pub struct RaInst {
    pub op_start: u32,
    pub op_len: u16,
    pub flags: u8,
    /// Index into [`RaFunc::clobbers`], or [`NO_CLOBBER`].
    pub clobber: u16,
}

#[derive(Copy, Clone, Debug, Default)]
pub struct RaBlock {
    pub inst_start: u32,
    pub inst_end: u32,
    pub succ_start: u32,
    pub succ_len: u32,
    pub param_start: u32,
    pub param_len: u32,
    pub arg_start: u32,
    pub arg_len: u32,
}

/// Allocator input. Build it with the helper methods; it is reusable.
#[derive(Default, Debug)]
pub struct RaFunc {
    pub insts: Vec<RaInst>,
    pub operands: Vec<Operand>,
    pub blocks: Vec<RaBlock>,
    pub succs: Vec<u32>,
    pub params: Vec<VReg>,
    pub args: Vec<VReg>,
    pub vreg_class: Vec<RegClass>,
    pub clobbers: Vec<PRegSet>,
    /// Vregs whose (single) definition can be recomputed anywhere, e.g. a
    /// constant: spilled pieces become [`Loc::Remat`] instead of a stack
    /// slot. Indexed by vreg; missing entries mean `false`.
    pub remat: Vec<bool>,
    /// Vregs defined by a cheap, pure, flag-preserving 1-input op (e.g.
    /// `AddImm(base, imm)` / `Lea(base, off)`), storing the base [`VReg`].
    /// `VReg(u32::MAX)` or missing entries mean not a 1-input remat candidate.
    /// When spilled, reloads where `base` is live in a register become
    /// [`Loc::RematBase`] instead of stack reloads, and the spill store/slot
    /// is omitted if every reload rematerializes.
    pub remat_base: Vec<VReg>,
    /// Every [`RaFunc::remat`] value is recreated by one instruction that
    /// reads no other register (e.g. x86 `mov` of an immediate, `lea` of
    /// a symbol or a stack slot). Such a value then keeps no register
    /// across a call: a caller-saved one is clobbered there, and a
    /// callee-saved one costs a save and a restore and is taken from a
    /// value that has to cross the call in it or else go through the
    /// stack. The value has a register up to the call, and is recreated
    /// where it is next used after it.
    pub cheap_remat: bool,
    /// Optional per-vreg override for [`RaFunc::cheap_remat`]: vregs marked
    /// `true` (e.g. a loop-invariant symbol address hoisted out of a loop with
    /// a call-free fast cycle) remain rematerializable under register pressure
    /// but are allowed to keep a callee-saved register across calls.
    pub remat_keep_across_call: Vec<bool>,
    /// Per-block coldness flags (e.g., panic/error/unlikely slow paths).
    /// Indexed by block; missing entries or an empty vec mean `false`.
    pub block_cold: Vec<bool>,
    /// Optional PGO execution counts per block (from `Function::pgo_block_counts`).
    /// Indexed by block; empty when no PGO profile applies.
    pub block_pgo: Vec<u64>,
    /// Allocatable registers that only the vregs marked in [`RaFunc::upper_ok`]
    /// may take, e.g. x86 `xmm16..xmm31`, which only `EVEX` instructions can
    /// name: a value goes there only if every instruction that reads or
    /// writes it can. Empty: every vreg may take every register of its bank.
    pub upper: PRegSet,
    /// Vregs that may take the [`RaFunc::upper`] registers. Indexed by vreg;
    /// missing entries mean `false`.
    pub upper_ok: Vec<bool>,
    /// Vregs among [`RaFunc::upper_ok`] that cost nothing more in an upper
    /// register. Where the bank's values outnumber its other registers,
    /// they take an upper one first, which leaves the others to the vregs
    /// that cannot take an upper register or would cost more there.
    /// Indexed by vreg; missing entries mean `false`.
    pub upper_first: Vec<bool>,
}

impl RaFunc {
    pub fn clear(&mut self) {
        self.insts.clear();
        self.operands.clear();
        self.blocks.clear();
        self.succs.clear();
        self.params.clear();
        self.args.clear();
        self.vreg_class.clear();
        self.clobbers.clear();
        self.remat.clear();
        self.remat_base.clear();
        self.cheap_remat = false;
        self.remat_keep_across_call.clear();
        self.block_cold.clear();
        self.block_pgo.clear();
        self.upper = PRegSet::EMPTY;
        self.upper_ok.clear();
        self.upper_first.clear();
    }
    pub fn new_vreg(&mut self, class: RegClass) -> VReg {
        let v = VReg(self.vreg_class.len() as u32);
        self.vreg_class.push(class);
        v
    }
    /// Starts a new block (blocks must be added in linear order).
    pub fn begin_block(&mut self) {
        let n = self.insts.len() as u32;
        self.blocks.push(RaBlock {
            inst_start: n,
            inst_end: n,
            succ_start: self.succs.len() as u32,
            succ_len: 0,
            param_start: self.params.len() as u32,
            param_len: 0,
            arg_start: self.args.len() as u32,
            arg_len: 0,
        });
    }
    pub fn add_param(&mut self, v: VReg) {
        self.params.push(v);
        self.blocks.last_mut().unwrap().param_len += 1;
    }
    /// Adds an instruction whose operands were pushed onto `operands` since
    /// `op_start`.
    pub fn add_inst(&mut self, op_start: u32, flags: u8, clobber: u16) {
        let op_len = (self.operands.len() as u32 - op_start) as u16;
        self.insts.push(RaInst { op_start, op_len, flags, clobber });
        self.blocks.last_mut().unwrap().inst_end = self.insts.len() as u32;
    }
    pub fn add_succ(&mut self, b: u32) {
        self.succs.push(b);
        self.blocks.last_mut().unwrap().succ_len += 1;
    }
    pub fn add_arg(&mut self, v: VReg) {
        self.args.push(v);
        self.blocks.last_mut().unwrap().arg_len += 1;
    }
    pub fn add_clobber_set(&mut self, s: PRegSet) -> u16 {
        if let Some(i) = self.clobbers.iter().position(|c| *c == s) {
            return i as u16;
        }
        self.clobbers.push(s);
        (self.clobbers.len() - 1) as u16
    }
    #[inline]
    pub fn inst_operands(&self, i: usize) -> &[Operand] {
        let ri = &self.insts[i];
        &self.operands[ri.op_start as usize..ri.op_start as usize + ri.op_len as usize]
    }
    #[inline]
    pub fn block_succs(&self, b: usize) -> &[u32] {
        let bl = &self.blocks[b];
        &self.succs[bl.succ_start as usize..(bl.succ_start + bl.succ_len) as usize]
    }
    #[inline]
    pub fn block_params(&self, b: usize) -> &[VReg] {
        let bl = &self.blocks[b];
        &self.params[bl.param_start as usize..(bl.param_start + bl.param_len) as usize]
    }
    #[inline]
    pub fn block_args(&self, b: usize) -> &[VReg] {
        let bl = &self.blocks[b];
        &self.args[bl.arg_start as usize..(bl.arg_start + bl.arg_len) as usize]
    }
    #[inline]
    pub fn is_block_cold(&self, b: usize) -> bool {
        self.block_cold.get(b).copied().unwrap_or(false)
    }
}

/// A move inserted by the allocator before instruction `gap`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Edit {
    pub gap: u32,
    pub from: Loc,
    pub to: Loc,
    /// Class of the moved value (how many bits to copy).
    pub class: RegClass,
}

#[derive(Default, Debug)]
pub struct RaOutput {
    /// Physical register of every operand (parallel to [`RaFunc::operands`]).
    pub allocs: Vec<PReg>,
    /// Moves, sorted by gap; within a gap, execute in order.
    pub edits: Vec<Edit>,
    /// Size of the spill area in 8-byte units (see [`Loc::Stack`]).
    pub num_spill_slots: u32,
    /// Every physical register assigned to some virtual register.
    pub used: PRegSet,
    /// `(vreg, def_inst)` for pure rematerializable definitions (`remat` or
    /// `remat_base`) whose defining register value is never read (all uses
    /// were rematerialized and no spill store, transfer, or reload-forward
    /// reads the defining piece).
    pub dead_remat_defs: Vec<(u32, u32)>,
}

// ---------------------------------------------------------------------------

const NONE: u32 = u32::MAX;
const NO_REG: u8 = u8::MAX;
/// `vreg_hot_flags` bit: vreg is a loop-header parameter, live-in to a loop
/// header, or defined in a loop header and live-out into the loop body.
const VREG_LOOP_CARRIED: u8 = 1;
/// `vreg_hot_flags` bit: vreg has at least one register use in a loop header.
const VREG_USED_IN_HEADER: u8 = 2;
/// `vreg_hot_flags` bit: non-rematerializable vreg has no register `Use`
/// operands (only optionally its own `Def` and block-argument copies).
const VREG_BLOCK_ARG_ONLY: u8 = 4;
/// Marks a fixed register (in the low byte) among copy affinities.
const PREG_TAG: u32 = 1 << 31;
/// How many affinities of a vreg (and of each neighbour, for the second
/// step) [`RegAllocator::affinity_hints`] looks at: keeps it linear.
const MAX_HINT_NEIGHBORS: usize = 24;

/// A loop with a block of more successors than this dispatches: a turn runs
/// few of its blocks, so block weights say little about the cost of a spill.
const MAX_TURN_ARMS: usize = 4;
/// How much more a copy to or from a fixed register weighs, among the
/// copies [`RegAllocator::affinity_hints`] tries to save, than one between
/// two vregs.
const FIXED_AFFINITY: u64 = 4;

/// Maximum scaled PGO block weight in [`RegAllocator::block_weight`].
/// Bounded so sums and `2 * w` across thousands of blocks never overflow `u32`.
pub const MAX_PGO_BLOCK_WEIGHT: u32 = 16_384;

/// Maps a raw 64-bit PGO block execution count to an overflow-safe `u32` weight
/// in `0..=MAX_PGO_BLOCK_WEIGHT`, preserving `0` for cold blocks, exact ratios
/// for small counts, and strict order-of-magnitude monotonicity up to `u64::MAX`.
#[inline]
pub fn scale_pgo_weight(cnt: u64, max_cnt: u64) -> u32 {
    if cnt == 0 || max_cnt == 0 {
        return 0;
    }
    if max_cnt <= u64::from(MAX_PGO_BLOCK_WEIGHT) {
        return (cnt as u32).max(1);
    }
    let lin = ((u128::from(cnt) * 16_128) / u128::from(max_cnt)) as u32;
    let log = cnt.ilog2() * 4 + 1;
    lin.saturating_add(log).clamp(1, MAX_PGO_BLOCK_WEIGHT)
}

/// `FORGE_NO_RELOAD_FORWARD=1` turns [`forward_reloads`] off.
fn forward_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FORGE_NO_RELOAD_FORWARD").is_none())
}

/// How a register is freed when every one is taken
/// ([`RegAllocator::set_evict_policy`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EvictPolicy {
    /// By how hot the occupants are, then (in loops) the cost of their
    /// spill, then the distance to their next use.
    #[default]
    NextUse,
    /// By the stores and reloads each choice costs, at the weights of the
    /// blocks they happen in: those of the occupants, or those of the new
    /// interval waiting in its slot until its first use.
    Cost,
}

/// Opt-in allocator choices that a backend takes from its configuration
/// ([`RegAllocator::set_options`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RaOptions {
    /// See [`RegAllocator::set_reforward`].
    pub reforward: bool,
    /// See [`RegAllocator::set_evict_policy`].
    pub evict: EvictPolicy,
}

impl RaOptions {
    /// `FORGE_RA_REFORWARD=1` sets `reforward`, `FORGE_RA_EVICT=cost`
    /// selects [`EvictPolicy::Cost`].
    pub fn from_env() -> Self {
        let evict = if std::env::var("FORGE_RA_EVICT").is_ok_and(|v| v == "cost") { EvictPolicy::Cost } else { EvictPolicy::NextUse };
        RaOptions { reforward: std::env::var_os("FORGE_RA_REFORWARD").is_some(), evict }
    }

    pub fn cache_bits(self) -> u64 {
        u64::from(self.reforward) | u64::from(self.evict == EvictPolicy::Cost) << 1
    }
}

/// `FORGE_NO_EXT_REMAT=1` disables extended rematerialization (`AddImm`/`Lea`).
pub fn ext_remat_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FORGE_NO_EXT_REMAT").is_none())
}

/// (register, slot, class of the value): the register holds the slot's
/// contents. `REMAT | v` in place of a slot: it holds what [`Loc::Remat`]
/// of vreg `v` computes. `regs` is a bitmask of the registers present in
/// `list` so `kill_reg` and clobber checks skip scanning in O(1).
#[derive(Clone, Default)]
struct Holds {
    list: SmallVec<[(PReg, u32, RegClass); 16]>,
    regs: PRegSet,
}

impl Holds {
    #[inline]
    fn new() -> Self {
        Self { list: SmallVec::new(), regs: PRegSet::EMPTY }
    }
    #[inline]
    fn is_empty(&self) -> bool {
        self.list.is_empty()
    }
    #[inline]
    fn clear(&mut self) {
        self.list.clear();
        self.regs = PRegSet::EMPTY;
    }
    #[inline]
    fn contains(&self, h: &(PReg, u32, RegClass)) -> bool {
        self.regs.contains(h.0) && self.list.contains(h)
    }
    #[inline]
    fn iter(&self) -> std::slice::Iter<'_, (PReg, u32, RegClass)> {
        self.list.iter()
    }
    #[inline]
    fn rebuild_regs(&mut self) {
        let mut r = PRegSet::EMPTY;
        for h in &self.list {
            r.insert(h.0);
        }
        self.regs = r;
    }
    #[inline]
    fn retain(&mut self, mut f: impl FnMut(&(PReg, u32, RegClass)) -> bool) {
        let before = self.list.len();
        self.list.retain(|h| f(h));
        if self.list.len() != before {
            self.rebuild_regs();
        }
    }
}

const REMAT: u32 = 1 << 31;

#[inline]
fn kill_reg(holds: &mut Holds, r: PReg) {
    if !holds.regs.contains(r) {
        return;
    }
    holds.list.retain(|h| h.0 != r);
    holds.regs.remove(r);
}

#[inline]
fn kill_slot(holds: &mut Holds, s: u32, class: RegClass, env: &RegEnv) {
    if holds.list.is_empty() {
        return;
    }
    let su = env.slot_units(class);
    holds.retain(|h| h.1 + env.slot_units(h.2) <= s || s + su <= h.1);
}

fn add_hold(holds: &mut Holds, h: (PReg, u32, RegClass)) {
    if holds.contains(&h) {
        return;
    }
    // The oldest goes, a constant first: it costs least to load again.
    if holds.list.len() == 16 {
        let k = holds.list.iter().position(|h| h.1 & REMAT != 0).unwrap_or(0);
        let removed = holds.list.remove(k);
        if !holds.list.iter().any(|x| x.0 == removed.0) {
            holds.regs.remove(removed.0);
        }
    }
    holds.regs.insert(h.0);
    holds.list.push(h);
}

/// The two sets hold the same facts.
#[inline]
fn same_holds(a: &Holds, b: &Holds) -> bool {
    a.list.len() == b.list.len() && a.regs == b.regs && a.list.iter().all(|h| b.list.contains(h))
}

fn keep_forwarded_remat(forwarded_remat: &mut [bool], fact: u32) {
    if fact & REMAT != 0 && let Some(needed) = forwarded_remat.get_mut((fact & !REMAT) as usize) {
        *needed = true;
    }
}

/// What the move `e` does to `holds`, and what is left of it: nothing for a
/// reload into the register that already mirrors the slot, a constant
/// loaded into the register that has it, a store of a register into the
/// slot it mirrors or a move between two registers that mirror one slot;
/// a register move for a reload of a slot that another register mirrors.
fn forward_edit(holds: &mut Holds, mut e: Edit, env: &RegEnv, forwarded_remat: &mut [bool]) -> Option<Edit> {
    match (e.from, e.to) {
        (Loc::Stack(s), Loc::Reg(q)) => {
            if holds.contains(&(q, s, e.class)) {
                return None;
            }
            if let Some(h) = holds.iter().find(|h| h.1 == s && h.2 == e.class) {
                e.from = Loc::Reg(h.0);
            }
            kill_reg(holds, q);
            add_hold(holds, (q, s, e.class));
        }
        (Loc::Reg(r), Loc::Stack(s)) => {
            if holds.contains(&(r, s, e.class)) {
                return None;
            }
            kill_slot(holds, s, e.class, env);
            add_hold(holds, (r, s, e.class));
        }
        (Loc::Reg(r), Loc::Reg(q)) => {
            let facts: SmallVec<[u32; 4]> = holds.iter().filter(|h| h.0 == r && h.2 == e.class).map(|h| h.1).collect();
            let mut shared = false;
            for &s in &facts {
                if holds.contains(&(q, s, e.class)) {
                    // This copy can be the only reason the destination has the
                    // constant after its original definition would be elided.
                    keep_forwarded_remat(forwarded_remat, s);
                    shared = true;
                }
            }
            if shared {
                return None;
            }
            kill_reg(holds, q);
            for s in facts {
                add_hold(holds, (q, s, e.class));
            }
        }
        (Loc::Remat(v), Loc::Reg(q)) => {
            let h = (q, REMAT | v, e.class);
            if holds.contains(&h) {
                keep_forwarded_remat(forwarded_remat, h.1);
                return None;
            }
            kill_reg(holds, q);
            add_hold(holds, h);
        }
        (_, Loc::Reg(q)) => kill_reg(holds, q),
        (_, Loc::Stack(s)) => kill_slot(holds, s, e.class, env),
        _ => {}
    }
    Some(e)
}

/// The registers instruction `i` writes stop mirroring their slots. A
/// constant it defines is in its register (those that are `rematted`: the
/// constants some move loads again).
fn forward_inst(
    f: &RaFunc,
    env: &RegEnv,
    allocs: &[PReg],
    rematted: &[bool],
    is_remat: bool,
    holds: &mut Holds,
    i: u32,
) {
    if holds.is_empty() && !is_remat {
        return;
    }
    let inst = &f.insts[i as usize];
    let ops = inst.op_start as usize..inst.op_start as usize + inst.op_len as usize;
    if !holds.is_empty() {
        for k in ops.clone() {
            if f.operands[k].kind != OperandKind::Use {
                kill_reg(holds, allocs[k]);
            }
        }
        if inst.clobber != NO_CLOBBER && !holds.is_empty() {
            // (A call keeps the low bits of the partially saved registers,
            // which is all of a value of another class.)
            let c = f.clobbers[inst.clobber as usize];
            if !holds.regs.intersect(c).is_empty() || !holds.regs.intersect(env.partially_saved).is_empty() {
                holds.retain(|h| !c.contains(h.0) && !(h.2 == RegClass::Vector && env.partially_saved.contains(h.0)));
            }
        }
    }
    if is_remat && inst.clobber == NO_CLOBBER {
        for k in ops {
            let o = f.operands[k];
            if o.kind != OperandKind::Use
                && let Some(v) = o.reg.as_vreg()
                && rematted[v.index()]
            {
                add_hold(holds, (allocs[k], REMAT | v.0, f.vreg_class[v.index()]));
            }
        }
    }
}

/// The gap between the invoking call of block `b` and the block's
/// terminator ([`INST_UNWINDS`]): the instruction index whose moves run
/// only if the call returns. The unwind edge leaves from the call: what
/// the moves in that gap do is not done on that edge. (The backends end
/// such a block right at its call and put nothing there; the passes over
/// the moves do not rely on it.)
fn after_invoking_call(f: &RaFunc, b: usize) -> Option<u32> {
    let blk = &f.blocks[b];
    (blk.inst_end > blk.inst_start && f.insts[blk.inst_end as usize - 1].flags & INST_UNWINDS != 0).then(|| blk.inst_end - 1)
}

/// The edits of each block (those in the gaps before its instructions), as
/// index ranges of `edits`; what follows the last instruction goes to the
/// last block.
fn block_edits(f: &RaFunc, edits: &[Edit]) -> Vec<(u32, u32)> {
    let mut out = Vec::with_capacity(f.blocks.len());
    let mut ei = 0;
    for (b, blk) in f.blocks.iter().enumerate() {
        let start = ei;
        while ei < edits.len() && (edits[ei].gap < blk.inst_end || b + 1 == f.blocks.len()) {
            ei += 1;
        }
        out.push((start as u32, ei as u32));
    }
    out
}

#[derive(Clone, Copy)]
struct BlockPredecessors<'a> {
    blocks: &'a [u32],
    offsets: &'a [u32],
}

impl BlockPredecessors<'_> {
    fn at(&self, block: usize) -> &[u32] {
        &self.blocks[self.offsets[block] as usize..self.offsets[block + 1] as usize]
    }
}

/// What the registers mirror at the start of every block: what they mirror
/// at the end of each of its predecessors (the entry block starts with
/// nothing). `None` when the facts did not settle in a few rounds.
#[allow(clippy::too_many_arguments)]
fn mirrors_at_block_starts(
    f: &RaFunc,
    env: &RegEnv,
    allocs: &[PReg],
    rematted: &[bool],
    remat_defs: &[u32],
    edits: &[Edit],
    ranges: &[(u32, u32)],
    predecessors: BlockPredecessors<'_>,
    outs: &mut Vec<Option<Holds>>,
) -> Option<Vec<Holds>> {
    let nb = f.blocks.len();
    outs.clear();
    outs.resize(nb, None);
    let mut ins: Vec<Holds> = vec![Holds::new(); nb];
    let mut dirty = vec![true; nb];
    for _ in 0..8 {
        let mut again = false;
        let mut ri_hint = 0usize;
        for b in 0..nb {
            if !std::mem::replace(&mut dirty[b], false) {
                continue;
            }
            // The facts every predecessor seen so far agrees on (a back
            // edge not walked yet agrees with anything: it is checked on
            // the next round).
            let mut inb: Option<Holds> = None;
            if b > 0 {
                for &p in predecessors.at(b) {
                    let Some(po) = &outs[p as usize] else { continue };
                    match &mut inb {
                        None => inb = Some(po.clone()),
                        Some(cur) => cur.retain(|h| po.contains(h)),
                    }
                }
            }
            let inb = inb.unwrap_or_default();
            if outs[b].is_some() && same_holds(&inb, &ins[b]) {
                continue;
            }
            let mut holds = inb.clone();
            ins[b] = inb;
            let blk = &f.blocks[b];
            let (mut ei, ee) = (ranges[b].0 as usize, ranges[b].1 as usize);
            while ri_hint < remat_defs.len() && remat_defs[ri_hint] < blk.inst_start {
                ri_hint += 1;
            }
            let mut ri = ri_hint;
            let has_block_remat = ri < remat_defs.len() && remat_defs[ri] < blk.inst_end;
            // What holds right after an invoking call.
            let tail = after_invoking_call(f, b);
            let mut at_call: Option<Holds> = None;
            if !(holds.is_empty() && ei == ee && !has_block_remat) {
                let mut i = blk.inst_start;
                while i < blk.inst_end {
                    if holds.is_empty() {
                        let next_edit = if ei < ee { edits[ei].gap } else { blk.inst_end };
                        let next_remat = if ri < remat_defs.len() { remat_defs[ri] } else { blk.inst_end };
                        let next_i = next_edit.min(next_remat).min(blk.inst_end);
                        if next_i >= blk.inst_end {
                            break;
                        }
                        if next_i > i {
                            i = next_i;
                        }
                    }
                    if tail == Some(i) && ei < ee {
                        at_call = Some(holds.clone());
                    }
                    while ei < ee && edits[ei].gap <= i {
                        forward_edit(&mut holds, edits[ei], env, &mut []);
                        ei += 1;
                    }
                    while ri < remat_defs.len() && remat_defs[ri] < i {
                        ri += 1;
                    }
                    let is_remat = ri < remat_defs.len() && remat_defs[ri] == i;
                    if is_remat {
                        ri += 1;
                    }
                    forward_inst(f, env, allocs, rematted, is_remat, &mut holds, i);
                    i += 1;
                }
                while ei < ee {
                    forward_edit(&mut holds, edits[ei], env, &mut []);
                    ei += 1;
                }
            }
            // The unwind edge leaves from the call: the successors get
            // what holds both there and at the end of the block.
            if let Some(c) = at_call {
                holds.retain(|h| c.contains(h));
            }
            if outs[b].as_ref().is_some_and(|o| same_holds(o, &holds)) {
                continue;
            }
            outs[b] = Some(holds);
            for &s in f.block_succs(b) {
                dirty[s as usize] = true;
                again |= s as usize <= b;
            }
        }
        if !again {
            return Some(ins);
        }
    }
    None
}

/// `FORGE_NO_CHAIN_HOIST=1` turns off the second step of
/// [`hoist_partial_reloads`]: reloads in a successor whose only predecessor
/// is the block (see there).
fn chain_hoist_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FORGE_NO_CHAIN_HOIST").is_none())
}

/// `FORGE_NO_RELOAD_AFTER_CALL=1` turns off
/// [`RegAllocator::reload_after_call`].
fn reload_after_call_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    #[cfg(test)]
    if tests::RAC_OFF.with(std::cell::Cell::get) {
        return false;
    }
    *ON.get_or_init(|| std::env::var_os("FORGE_NO_RELOAD_AFTER_CALL").is_none())
}

/// `FORGE_NO_CALL_EDGE_HOIST=1`: in [`hoist_partial_reloads`], an empty
/// edge block on the way back from a call does not take reloads.
fn call_edge_hoist_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FORGE_NO_CALL_EDGE_HOIST").is_none())
}

/// The registers each block reads before it writes them, on some way on
/// from its start: a backward data flow over the instructions as allocated
/// and the moves. What is live right after an invoking call is also what
/// its unwind edges need (the moves in the gap after the call run only if
/// it returns). `None` if the flow does not settle in a few rounds. Its
/// fixpoint is a `liveCert` of wave27_regalloc_chain_hoist.lean: a register
/// not live into a block is written before it is read, or not read, on
/// every way on (reads before writes within an instruction, a clobber
/// writes).
fn regs_live_in(f: &RaFunc, allocs: &[PReg], edits: &[Edit], ranges: &[(u32, u32)]) -> Option<Vec<PRegSet>> {
    let nb = f.blocks.len();
    let minus = |a: PRegSet, b: PRegSet| PRegSet([a.0[0] & !b.0[0], a.0[1] & !b.0[1]]);
    let back = |e: &Edit, cur: &mut PRegSet| {
        if let Loc::Reg(r) = e.to {
            cur.remove(r);
        }
        if let Some(r) = e.from.read_reg() {
            cur.insert(r);
        }
    };
    let mut live = vec![PRegSet::EMPTY; nb];
    for _ in 0..32 {
        let mut changed = false;
        for b in (0..nb).rev() {
            let blk = &f.blocks[b];
            let unwinds = after_invoking_call(f, b);
            let (mut cur, mut unwind_live) = (PRegSet::EMPTY, PRegSet::EMPTY);
            for (k, &s) in f.block_succs(b).iter().enumerate() {
                if unwinds.is_some() && k > 0 {
                    unwind_live = unwind_live.union(live[s as usize]);
                } else {
                    cur = cur.union(live[s as usize]);
                }
            }
            let (es, mut ei) = (ranges[b].0 as usize, ranges[b].1 as usize);
            while ei > es && edits[ei - 1].gap >= blk.inst_end {
                ei -= 1;
                back(&edits[ei], &mut cur);
            }
            for i in (blk.inst_start..blk.inst_end).rev() {
                let inst = &f.insts[i as usize];
                let ops = inst.op_start as usize..inst.op_start as usize + inst.op_len as usize;
                for k in ops.clone() {
                    if f.operands[k].kind != OperandKind::Use {
                        cur.remove(allocs[k]);
                    }
                }
                if inst.clobber != NO_CLOBBER {
                    cur = minus(cur, f.clobbers[inst.clobber as usize]);
                }
                for k in ops {
                    if f.operands[k].kind == OperandKind::Use {
                        cur.insert(allocs[k]);
                    }
                }
                while ei > es && edits[ei - 1].gap == i {
                    ei -= 1;
                    back(&edits[ei], &mut cur);
                }
                if unwinds == Some(i) {
                    cur = cur.union(unwind_live);
                }
            }
            if cur != live[b] {
                live[b] = cur;
                changed = true;
            }
        }
        if !changed {
            return Some(live);
        }
    }
    None
}

/// Whether the way from block `o` on is colder than a block of weight `w`
/// (`block_weight`): `o`, or a block that `o` comes to through at most
/// three blocks with one successor each, has a lower weight or leaves the
/// function. A loop's exit edge block, laid out inside the loop, counts as
/// what it jumps to.
fn way_is_colder(f: &RaFunc, block_weight: &[u32], mut o: usize, w: u32) -> bool {
    for _ in 0..4 {
        if block_weight[o] < w {
            return true;
        }
        match f.block_succs(o) {
            [] => return true,
            &[s] => o = s as usize,
            _ => return false,
        }
    }
    false
}

/// Reloads in a block with several predecessors, before anything touches
/// their register, that only some of the predecessors need: the others
/// arrive with the register still mirroring the slot. Such a reload moves to the end of the predecessors that need
/// it (each has this block for only successor: critical edges are split),
/// where [`forward_reloads`] then finds it redundant in the block itself. A
/// value that waits in its slot around a loop and is used at the loop's
/// start is then loaded once, on the way in, and not on every turn of the
/// short way around that never gave its register away.
///
/// A predecessor takes the reload when it costs no branch there: it has
/// code of its own, it falls into the block, or it enters a loop whose
/// back edge has the register (an empty edge block would otherwise stop
/// being a conditional branch straight to the block). It also takes it
/// when it is the empty edge block on the way back from a call (its one
/// predecessor calls): the branch is small next to the call.
///
/// With `block_weight`, a reload also qualifies in a successor `c` whose
/// only predecessor is the block, when its register is dead at the start
/// of the block (no way on from there reads it before writing it:
/// [`regs_live_in`]), the block calls nothing and touches neither the
/// register nor the slot (nor do `c`'s instructions and moves before the
/// reload), and every other way out of the block is colder than `c` (it
/// leaves `c`'s loop): the reload could as well be at the start of the
/// block, and it moves on from there. A latch that tests for the end of a
/// loop and then steps to the next turn reloads, every turn, the values that
/// only a rare call in the loop takes from their registers; now only the way
/// back from that call does.
///
/// Each reload goes to a predecessor once, however many successors of the
/// block reload it, and none goes when two reloads into one register (from
/// different slots) qualify at one block: each would undo the other at the
/// predecessors that take both.
///
/// Why this is sound (wave27_regalloc_chain_hoist.lean): every move added
/// is a reload at the end of a predecessor, before its jump to the block
/// (its only successor; the jump neither reads nor clobbers the register),
/// into a register that is dead at the start of the block: `insert_refines`
/// (any number of them at once). The register is dead there because the
/// block's own moves start with a reload into it, before anything reads or
/// writes it or calls (`liveCert_entry_write`), or because
/// [`regs_live_in`]'s fixpoint (`liveCert`) says so. Which reloads became
/// redundant is then up to [`forward_reloads`], on the facts it recomputes
/// and checks after the insertions (`forward_refines`; together
/// `hoist_refines`). Everything else here (which predecessors already have
/// the fact, the weights, the slot not written before the reload, in the
/// chain step the block calling nothing and it and `c` not touching the
/// register, one reload into a register per block) only decides where a
/// reload pays. Returns whether `edits` changed.
#[allow(clippy::too_many_arguments)]
fn hoist_partial_reloads(
    f: &RaFunc,
    env: &RegEnv,
    allocs: &[PReg],
    edits: &mut Vec<Edit>,
    ranges: &[(u32, u32)],
    predecessors: BlockPredecessors<'_>,
    outs: &[Option<Holds>],
    ins: &[Holds],
    block_weight: Option<&[u32]>,
    has_pairs: bool,
) -> bool {
    // (index in `edits` to insert before, the reload)
    let mut inserts: Vec<(u32, Edit)> = Vec::new();
    let call_edge = call_edge_hoist_enabled();
    // An empty block that only jumps on, entered from a block that calls.
    let after_call = |p: u32| {
        let pb = &f.blocks[p as usize];
        let pp = predecessors.at(p as usize);
        call_edge
            && pb.inst_end - pb.inst_start == 1
            && ranges[p as usize].0 == ranges[p as usize].1
            && pp.len() == 1
            && (f.blocks[pp[0] as usize].inst_start..f.blocks[pp[0] as usize].inst_end).any(|i| f.insts[i as usize].clobber != NO_CLOBBER)
    };
    // The predecessors of `h` that the reload `fact` moves to (those that
    // do not have it), if some predecessor has it and all others take it.
    let takers = |h: usize, fact: (PReg, u32, RegClass), out: &mut SmallVec<[u32; 4]>| {
        let ps = predecessors.at(h);
        let q = fact.0;
        let has = |p: u32| outs[p as usize].as_ref().is_some_and(|o| o.contains(&fact));
        let around = ps.iter().any(|&p| p as usize >= h && has(p));
        let takes = |p: u32| {
            let pb = &f.blocks[p as usize];
            let term = pb.inst_end - 1;
            let ops = f.insts[term as usize].op_start as usize;
            // The reload goes before the predecessor's jump, its only way
            // on, which neither reads nor writes the register nor clobbers
            // (`insert_refines`: the register is dead from there).
            let free = f.insts[term as usize].clobber == NO_CLOBBER && (ops..ops + f.insts[term as usize].op_len as usize).all(|k| allocs[k] != q);
            let own_code = pb.inst_end - pb.inst_start > 1 || ranges[p as usize].0 != ranges[p as usize].1;
            pb.succ_len == 1 && free && (own_code || p as usize + 1 == h || ((p as usize) < h && around) || after_call(p))
        };
        out.clear();
        if ps.iter().any(|&p| has(p)) && ps.iter().all(|&p| has(p) || takes(p)) {
            out.extend(ps.iter().copied().filter(|&p| !has(p)));
            true
        } else {
            false
        }
    };
    let mut takers_buf: SmallVec<[u32; 4]> = SmallVec::new();
    let chain = chain_hoist_enabled();
    let mut live: Option<Option<Vec<PRegSet>>> = None;
    // The reloads that move to the predecessors of the current block, each
    // once (its register is dead at the start of the block).
    let mut hoist: SmallVec<[(PReg, u32, RegClass); 8]> = SmallVec::new();
    for (h, blk) in f.blocks.iter().enumerate() {
        let ps = predecessors.at(h);
        if h == 0 || ps.len() < 2 || ps.iter().any(|&p| outs[p as usize].is_none()) {
            continue;
        }
        hoist.clear();
        // The moves of the block, in order, up to its first call: a reload
        // qualifies while nothing before it read or wrote its register or
        // wrote its slot (it could as well be at the start of the block, and
        // its register is dead there: `liveCert_entry_write`).
        let mut regs = PRegSet::EMPTY;
        let mut slots: SmallVec<[(u32, u32); 4]> = SmallVec::new();
        let all = &edits[ranges[h].0 as usize..ranges[h].1 as usize];
        let mut i = blk.inst_start;
        'block: for (k, e) in all.iter().enumerate() {
            while i < e.gap.min(blk.inst_end) {
                let inst = &f.insts[i as usize];
                if inst.clobber != NO_CLOBBER {
                    break 'block;
                }
                let start = inst.op_start as usize;
                for &reg in &allocs[start..start + inst.op_len as usize] {
                    regs.insert(reg);
                }
                i += 1;
            }
            if let (Loc::Stack(s), Loc::Reg(q)) = (e.from, e.to) {
                let fact = (q, s, e.class);
                let written = slots.iter().any(|&(t, n)| t < s + env.slot_units(e.class) && s < t + n);
                let mirrored = ins[h].iter().any(|m| m.1 == s && m.2 == e.class);
                // One `ldp` with the reload next to it: half of it is no gain
                // (only where loads pair: on x86-64 each reload is its own).
                let pairs = |o: &Edit| {
                    has_pairs
                        && o.gap == e.gap
                        && o.class != RegClass::Vector
                        && e.class != RegClass::Vector
                        && matches!((o.from, o.to), (Loc::Stack(t), Loc::Reg(_)) if t + 1 == s || s + 1 == t)
                };
                let paired = (k > 0 && pairs(&all[k - 1])) || all.get(k + 1).is_some_and(pairs);
                if !regs.contains(q) && !written && !mirrored && !paired && !hoist.contains(&fact) && takers(h, fact, &mut takers_buf) {
                    hoist.push(fact);
                }
            }
            if let Some(r) = e.from.read_reg() {
                regs.insert(r);
            }
            if let Loc::Reg(r) = e.to {
                regs.insert(r);
            }
            if let Loc::Stack(t) = e.to {
                slots.push((t, env.slot_units(e.class)));
            }
        }
        // Reloads in a successor `c` whose only predecessor is `h`, into a
        // register `q` that is dead at the start of `h` (`regs_live_in`, the
        // `liveCert` of `hoist_refines`; with the takers' jumps this is the
        // guard of `insert_refines`). The rest only chooses where it pays:
        // `h` calls nothing and neither its instructions nor its moves touch
        // `q` or write the slot (`hregs`, `hslots`), nor do `c`'s before the
        // reload (up to its first call), `c` is in a loop that every other
        // way out of `h` leaves, every predecessor without the fact takes
        // it and `c` is not one of them.
        'chain: {
            let Some(weight) = block_weight else { break 'chain };
            let succs = f.block_succs(h);
            if !chain || succs.len() < 2 || (blk.inst_start..blk.inst_end).any(|i| f.insts[i as usize].clobber != NO_CLOBBER) {
                break 'chain;
            }
            // What all of `h` reads and writes, registers and slots.
            let mut hregs = PRegSet::EMPTY;
            for i in blk.inst_start..blk.inst_end {
                let inst = &f.insts[i as usize];
                let start = inst.op_start as usize;
                for &reg in &allocs[start..start + inst.op_len as usize] {
                    hregs.insert(reg);
                }
            }
            let mut hslots: SmallVec<[(u32, u32); 4]> = SmallVec::new();
            for e in all {
                if let Some(r) = e.from.read_reg() {
                    hregs.insert(r);
                }
                if let Loc::Reg(r) = e.to {
                    hregs.insert(r);
                }
                if let Loc::Stack(t) = e.to {
                    hslots.push((t, env.slot_units(e.class)));
                }
            }
            for &c in succs {
                let c = c as usize;
                if c == 0 || c == h || predecessors.at(c) != [h as u32] || ranges[c].0 == ranges[c].1 {
                    continue;
                }
                // `c` is in a loop and every other way out of `h` leaves it.
                if weight[c] <= weight[0] || !succs.iter().all(|&o| o as usize == c || way_is_colder(f, weight, o as usize, weight[c])) {
                    continue;
                }
                let Some(live) = live.get_or_insert_with(|| regs_live_in(f, allocs, edits, ranges)) else { break 'chain };
                let cblk = &f.blocks[c];
                let cedits = &edits[ranges[c].0 as usize..ranges[c].1 as usize];
                let mut regs = hregs;
                let mut slots = hslots.clone();
                let mut i = cblk.inst_start;
                'c: for (k, e) in cedits.iter().enumerate() {
                    while i < e.gap.min(cblk.inst_end) {
                        let inst = &f.insts[i as usize];
                        if inst.clobber != NO_CLOBBER {
                            break 'c;
                        }
                        let start = inst.op_start as usize;
                        for &reg in &allocs[start..start + inst.op_len as usize] {
                            regs.insert(reg);
                        }
                        i += 1;
                    }
                    if let (Loc::Stack(s), Loc::Reg(q)) = (e.from, e.to) {
                        let fact = (q, s, e.class);
                        let written = slots.iter().any(|&(t, n)| t < s + env.slot_units(e.class) && s < t + n);
                        let mirrored = ins[c].iter().any(|m| m.1 == s && m.2 == e.class);
                        let pairs = |o: &Edit| {
                            has_pairs
                                && o.gap == e.gap
                                && o.class != RegClass::Vector
                                && e.class != RegClass::Vector
                                && matches!((o.from, o.to), (Loc::Stack(t), Loc::Reg(_)) if t + 1 == s || s + 1 == t)
                        };
                        let paired = (k > 0 && pairs(&cedits[k - 1])) || cedits.get(k + 1).is_some_and(pairs);
                        if !live[h].contains(q)
                            && !regs.contains(q)
                            && !written
                            && !mirrored
                            && !paired
                            && !hoist.contains(&fact)
                            && takers(h, fact, &mut takers_buf)
                            && !takers_buf.contains(&(c as u32))
                        {
                            hoist.push(fact);
                        }
                    }
                    if let Some(r) = e.from.read_reg() {
                        regs.insert(r);
                    }
                    if let Loc::Reg(r) = e.to {
                        regs.insert(r);
                    }
                    if let Loc::Stack(t) = e.to {
                        slots.push((t, env.slot_units(e.class)));
                    }
                }
            }
        }
        // To the predecessors that take them: one reload into a register
        // per block, or none (another slot's reload into it would undo this
        // one at the predecessors that take both).
        for &fact in &hoist {
            if hoist.iter().any(|o| o.0 == fact.0 && *o != fact) || !takers(h, fact, &mut takers_buf) {
                continue;
            }
            for &p in &takers_buf {
                let gap = f.blocks[p as usize].inst_end - 1;
                inserts.push((ranges[p as usize].1, Edit { gap, from: Loc::Stack(fact.1), to: Loc::Reg(fact.0), class: fact.2 }));
            }
        }
    }
    if inserts.is_empty() {
        return false;
    }
    // Predecessors with no moves of their own share an insertion index:
    // their reloads must still come out in gap order (the passes after
    // this one, and the backends, find a block's moves by binary search).
    inserts.sort_by_key(|i| (i.0, i.1.gap));
    let old = std::mem::take(edits);
    edits.reserve(old.len() + inserts.len());
    let mut k = 0;
    for (i, e) in old.into_iter().enumerate() {
        while k < inserts.len() && inserts[k].0 as usize == i {
            edits.push(inserts[k].1);
            k += 1;
        }
        edits.push(e);
    }
    edits.extend(inserts[k..].iter().map(|i| i.1));
    true
}

/// Reloads of values that are still in a register.
///
/// A spilled value is stored once, right after its definition, and every
/// later piece of its interval reloads it from the slot, also when the
/// register it was stored from (or last reloaded into) has not been written
/// since: the allocator only knows that the register is free there. A
/// pointer that steps around a loop and is kept for a path that calls then
/// goes through memory on every turn (`str x28, [sp]; ..; ldr x20, [sp]`:
/// the loop's dependency chain waits for the store to be forwarded).
///
/// This walks the final code with the registers known to hold what a slot
/// holds: a reload from such a slot becomes a register move, or nothing
/// when it is the same register, and a store of a register into the slot
/// it mirrors is dropped. Constants the allocator loads again instead of
/// reloading them count as slots that never change. A register stops mirroring a slot at any
/// definition, clobber or move into it, a slot at any move into it. A block
/// starts with what all its predecessors end with
/// ([`mirrors_at_block_starts`]), after the reloads that only some of them
/// need have moved to those ([`hoist_partial_reloads`]).
///
/// Why this is sound (wave27_regalloc_chain_hoist.lean, `forward_refines`):
/// what a register is said to mirror is true whenever the walk gets there
/// (`sat_transR`: [`forward_edit`] keeps the facts of a move it drops, which
/// changes nothing where they hold), so each move dropped or turned into a
/// register move does what it did; the facts a block starts with are
/// checked against its predecessors' ends before they count
/// ([`forward_walk`]).
#[cfg(test)]
fn forward_reloads(f: &RaFunc, env: &RegEnv, out: &mut RaOutput) {
    forward_reloads_weighted(f, env, None, true, out);
}

/// [`forward_reloads`] with block weights (which turn on the chain step of
/// [`hoist_partial_reloads`]) and the target's load pairing.
#[cfg(test)]
fn forward_reloads_weighted(f: &RaFunc, env: &RegEnv, block_weight: Option<&[u32]>, has_pairs: bool, out: &mut RaOutput) {
    let nb = f.blocks.len();
    let mut pred_start: Vec<u32> = vec![0; nb + 1];
    for &s in &f.succs {
        pred_start[s as usize + 1] += 1;
    }
    for b in 0..nb {
        pred_start[b + 1] += pred_start[b];
    }
    let mut preds: Vec<u32> = vec![0; f.succs.len()];
    let mut fill = pred_start.clone();
    for b in 0..nb {
        for &s in f.block_succs(b) {
            preds[fill[s as usize] as usize] = b as u32;
            fill[s as usize] += 1;
        }
    }
    let predecessors = BlockPredecessors { blocks: &preds, offsets: &pred_start };
    forward_reloads_with_preds(f, env, predecessors, None, block_weight, has_pairs, out);
}

fn forward_reloads_with_preds(
    f: &RaFunc,
    env: &RegEnv,
    predecessors: BlockPredecessors<'_>,
    def_pos: Option<&[u32]>,
    block_weight: Option<&[u32]>,
    has_pairs: bool,
    out: &mut RaOutput,
) {
    let mut reloads = false;
    let mut rematted: Vec<bool> = Vec::new();
    let mut remat_vregs: SmallVec<[u32; 16]> = SmallVec::new();
    for e in &out.edits {
        match (e.from, e.to) {
            (Loc::Stack(_), _) => reloads = true,
            (Loc::Remat(v), Loc::Reg(_)) => {
                if rematted.is_empty() {
                    rematted.resize(f.vreg_class.len(), false);
                }
                if !rematted[v as usize] {
                    rematted[v as usize] = true;
                    remat_vregs.push(v);
                }
            }
            _ => {}
        }
    }
    if !reloads && rematted.is_empty() {
        return;
    }
    let mut remat_defs: Vec<u32> = Vec::new();
    if !remat_vregs.is_empty() {
        if let Some(dp) = def_pos {
            remat_defs.reserve(remat_vregs.len());
            for &v in &remat_vregs {
                let p = dp[v as usize];
                if p != NONE {
                    let i = p / 2;
                    if (i as usize) < f.insts.len() && f.insts[i as usize].clobber == NO_CLOBBER {
                        remat_defs.push(i);
                    }
                }
            }
            remat_defs.sort_unstable();
            remat_defs.dedup();
        } else {
            for (i, inst) in f.insts.iter().enumerate() {
                if inst.clobber != NO_CLOBBER {
                    continue;
                }
                let ops = inst.op_start as usize..inst.op_start as usize + inst.op_len as usize;
                if ops.into_iter().any(|k| {
                    let o = f.operands[k];
                    o.kind != OperandKind::Use && o.reg.as_vreg().is_some_and(|v| rematted[v.index()])
                }) {
                    remat_defs.push(i as u32);
                }
            }
        }
    }
    let mut ranges = block_edits(f, &out.edits);
    let mut outs: Vec<Option<Holds>> = Vec::new();
    let mut ins = mirrors_at_block_starts(f, env, &out.allocs, &rematted, &remat_defs, &out.edits, &ranges, predecessors, &mut outs);
    let mut hoisted_any = false;
    if let Some(i) = &ins
        && hoist_partial_reloads(f, env, &out.allocs, &mut out.edits, &ranges, predecessors, &outs, i, block_weight, has_pairs)
    {
        hoisted_any = true;
        ranges = block_edits(f, &out.edits);
        ins = mirrors_at_block_starts(f, env, &out.allocs, &rematted, &remat_defs, &out.edits, &ranges, predecessors, &mut outs);
    }
    let track_dead_remat = !out.dead_remat_defs.is_empty() && !rematted.is_empty();
    let fresh_forwarded_remat = || -> Vec<bool> {
        if track_dead_remat {
            if hoisted_any { rematted.clone() } else { vec![false; f.vreg_class.len()] }
        } else {
            Vec::new()
        }
    };
    let mut forwarded_remat = fresh_forwarded_remat();
    let edits = std::mem::take(&mut out.edits);
    let walk = |ins: Option<&[Holds]>, forwarded_remat: &mut [bool]| {
        forward_walk(f, env, predecessors, ins, &ranges, &edits, &out.allocs, &rematted, &remat_defs, forwarded_remat)
    };
    let kept = match walk(ins.as_deref(), &mut forwarded_remat) {
        Some(kept) => kept,
        // The facts at the block starts do not all follow from what the
        // predecessors end with: none of them counts.
        None => {
            forwarded_remat = fresh_forwarded_remat();
            walk(None, &mut forwarded_remat).unwrap_or_else(|| edits.clone())
        }
    };
    if track_dead_remat {
        out.dead_remat_defs.retain(|&(v, _)| !forwarded_remat[v as usize]);
    }
    out.edits = kept;
}

/// The walk of [`forward_reloads`] that keeps what [`forward_edit`] leaves
/// of each move, with what the registers mirror from `ins` at the start of
/// each block, or without `ins` from what the block right before leaves
/// when it is the only predecessor.
///
/// It checks `ins` as it goes (wave27_regalloc_chain_hoist.lean,
/// `forward_refines`: its `FwdCert` holds): the entry block starts with
/// nothing (`entry`), and what a block starts with holds at the end of
/// each predecessor as this walk leaves it, at its invoking call too for
/// the unwind edge (`meet`). The walk itself, [`forward_edit`] and
/// [`forward_inst`] on each move and instruction, is `walk` (`Fwd` with
/// `transR`). `None` if a check fails; without `ins` there is nothing to
/// check.
#[allow(clippy::too_many_arguments)]
fn forward_walk(
    f: &RaFunc,
    env: &RegEnv,
    predecessors: BlockPredecessors<'_>,
    ins: Option<&[Holds]>,
    ranges: &[(u32, u32)],
    edits: &[Edit],
    allocs: &[PReg],
    rematted: &[bool],
    remat_defs: &[u32],
    forwarded_remat: &mut [bool],
) -> Option<Vec<Edit>> {
    if ins.is_some_and(|ins| ins.first().is_some_and(|h| !h.is_empty())) {
        return None;
    }
    let mut kept: Vec<Edit> = Vec::with_capacity(edits.len());
    let mut holds = Holds::new();
    let mut ri = 0usize;
    for (b, blk) in f.blocks.iter().enumerate() {
        match ins {
            Some(ins) => holds.clone_from(&ins[b]),
            // Unsettled: only what a block's single predecessor, the block
            // right before it, leaves.
            None => {
                let s = predecessors.offsets[b] as usize;
                let e = predecessors.offsets[b + 1] as usize;
                if !(b > 0 && e - s == 1 && predecessors.blocks[s] == b as u32 - 1) {
                    holds.clear();
                }
            }
        }
        let (mut ei, ee) = (ranges[b].0 as usize, ranges[b].1 as usize);
        while ri < remat_defs.len() && remat_defs[ri] < blk.inst_start {
            ri += 1;
        }
        let has_block_remat = ri < remat_defs.len() && remat_defs[ri] < blk.inst_end;
        let tail = after_invoking_call(f, b);
        let mut at_call: Option<Holds> = None;
        if !(holds.is_empty() && ei == ee && !has_block_remat) {
            let mut i = blk.inst_start;
            while i < blk.inst_end {
                if holds.is_empty() {
                    let next_edit = if ei < ee { edits[ei].gap } else { blk.inst_end };
                    let next_remat = if ri < remat_defs.len() { remat_defs[ri] } else { blk.inst_end };
                    let next_i = next_edit.min(next_remat).min(blk.inst_end);
                    if next_i >= blk.inst_end {
                        break;
                    }
                    if next_i > i {
                        i = next_i;
                    }
                }
                if tail == Some(i) && ei < ee {
                    at_call = Some(holds.clone());
                }
                while ei < ee && edits[ei].gap <= i {
                    kept.extend(forward_edit(&mut holds, edits[ei], env, forwarded_remat));
                    ei += 1;
                }
                while ri < remat_defs.len() && remat_defs[ri] < i {
                    ri += 1;
                }
                let is_remat = ri < remat_defs.len() && remat_defs[ri] == i;
                if is_remat {
                    ri += 1;
                }
                forward_inst(f, env, allocs, rematted, is_remat, &mut holds, i);
                i += 1;
            }
            while ei < ee {
                kept.extend(forward_edit(&mut holds, edits[ei], env, forwarded_remat));
                ei += 1;
            }
        }
        if let Some(c) = at_call {
            holds.retain(|h| c.contains(h));
        }
        if let Some(ins) = ins
            && f.block_succs(b).iter().any(|&s| !ins[s as usize].iter().all(|h| holds.contains(h)))
        {
            return None;
        }
    }
    Some(kept)
}

/// Spill stores nothing reads, and stores only some ways out of their
/// block read.
///
/// A spilled value is stored right after its definition, whatever happens
/// to it next. Once [`forward_reloads`] has turned the reloads of a value
/// still in a register into register moves, the slot of many a value is
/// read on some paths only, or on none: a pointer that steps around a loop
/// and waits in its slot on the long way around was stored on every turn
/// of the short way too.
///
/// With the slots that a reload may still read at the start of every block
/// (a backward data flow over the moves), a store whose slot no path reads
/// before writing it again is dropped. A store whose slot is only read
/// past the end of its block, in a block that ends in a branch, moves to
/// the start of the successors that read it (the block is their only
/// predecessor: critical edges are split) when its register is still
/// intact there and at least one successor does not read it; from there
/// it can move on. A successor only takes a store when it has code of its
/// own (an empty edge block would stop being a conditional branch
/// straight to its target), and a store that makes an `stp` with its
/// neighbour stays.
#[cfg(test)]
fn sink_spill_stores(f: &RaFunc, env: &RegEnv, out: &mut RaOutput) {
    sink_spill_stores_with(f, env, &[], true, out);
}

fn sink_spill_stores_with(f: &RaFunc, env: &RegEnv, block_weight: &[u32], has_pairs: bool, out: &mut RaOutput) {
    let max_live_visits = 32usize.saturating_mul(f.blocks.len().max(1));
    sink_spill_stores_with_limit(f, env, block_weight, has_pairs, max_live_visits, out);
}

fn sink_spill_stores_with_limit(
    f: &RaFunc, env: &RegEnv, block_weight: &[u32], has_pairs: bool, max_live_visits: usize, out: &mut RaOutput,
) {
    const MAX_LIVE_WORDS: usize = 1 << 20;
    let nslots = out.num_spill_slots as usize;
    if nslots == 0 || !out.edits.iter().any(|e| matches!(e.to, Loc::Stack(_))) {
        return;
    }
    let nb = f.blocks.len();
    let w = nslots.div_ceil(64);
    if nb.saturating_mul(w) > MAX_LIVE_WORDS {
        // Sound no-sink fallback (`capped_iteration_safe` at k = 0).
        return;
    }
    let ranges = block_edits(f, &out.edits);
    let orig_edits = std::mem::take(&mut out.edits);
    let mut block_edits_vec: Vec<Vec<Edit>> = (0..nb)
        .map(|b| orig_edits[ranges[b].0 as usize..ranges[b].1 as usize].to_vec())
        .collect();
    let units = |s: u32, c: RegClass| (s as usize..(s + env.slot_units(c)) as usize).filter(move |&u| u < nslots);
    let get = |set: &[u64], u: usize| set[u / 64] >> (u % 64) & 1 != 0;

    let mut npred = vec![0u32; nb];
    let mut preds: Vec<Vec<u32>> = vec![Vec::new(); nb];
    let mut has_invoke = vec![false; nb];
    // Per block: registers written by instructions (not edits), and vector partly-clobber set.
    let mut inst_written = vec![PRegSet::EMPTY; nb];
    let mut inst_partly = vec![PRegSet::EMPTY; nb];
    for (b, blk) in f.blocks.iter().enumerate() {
        for &s in f.block_succs(b) {
            npred[s as usize] += 1;
            preds[s as usize].push(b as u32);
        }
        has_invoke[b] = after_invoking_call(f, b).is_some();
        let mut wr = PRegSet::EMPTY;
        let mut pa = PRegSet::EMPTY;
        for i in blk.inst_start..blk.inst_end {
            let inst = &f.insts[i as usize];
            for o in inst.op_start as usize..inst.op_start as usize + inst.op_len as usize {
                if f.operands[o].kind != OperandKind::Use {
                    wr.insert(out.allocs[o]);
                }
            }
            if inst.clobber != NO_CLOBBER {
                wr = wr.union(f.clobbers[inst.clobber as usize]);
                pa = env.partially_saved;
            }
        }
        inst_written[b] = wr;
        inst_partly[b] = pa;
    }

    let mut live_in = vec![0u64; nb * w];
    let mut defs = vec![0u64; nb * w];
    let mut local_reads = vec![0u64; nb * w];
    let mut live = vec![0u64; w];
    let mut worklist: Vec<u32> = Vec::with_capacity(nb);
    let mut in_worklist = vec![false; nb];
    let live_out = |live: &mut [u64], live_in: &[u64], b: usize| {
        live.fill(0);
        for &s in f.block_succs(b) {
            for k in 0..w {
                live[k] |= live_in[s as usize * w + k];
            }
        }
    };

    for _round in 0..2 {
        live_in.fill(0);
        defs.fill(0);
        local_reads.fill(0);
        for b in 0..nb {
            let u = &mut live_in[b * w..(b + 1) * w];
            let d = &mut defs[b * w..(b + 1) * w];
            let lr = &mut local_reads[b * w..(b + 1) * w];
            let tail = after_invoking_call(f, b).unwrap_or(u32::MAX);
            for e in &block_edits_vec[b] {
                if let Loc::Stack(s) = e.from {
                    for x in units(s, e.class) {
                        lr[x / 64] |= 1 << (x % 64);
                        if !get(d, x) {
                            u[x / 64] |= 1 << (x % 64);
                        }
                    }
                }
                // (A store after an invoking call is not made on the unwind
                // edge: the slot is not rewritten there.)
                if let Loc::Stack(s) = e.to
                    && e.gap < tail
                {
                    for x in units(s, e.class) {
                        d[x / 64] |= 1 << (x % 64);
                    }
                }
            }
        }
        // Backward worklist seeded so blocks pop in reverse layout order.
        // Certified identical to round-robin at convergence (T4.2 `converged_unique`).
        worklist.clear();
        worklist.extend(0..nb as u32);
        in_worklist.fill(true);
        let mut visits = 0usize;
        let mut converged = true;
        while let Some(b) = worklist.pop() {
            let bu = b as usize;
            in_worklist[bu] = false;
            if visits >= max_live_visits {
                converged = false;
                break;
            }
            visits += 1;
            live_out(&mut live, &live_in, bu);
            let mut changed = false;
            let base = bu * w;
            for k in 0..w {
                let v = live_in[base + k] | (live[k] & !defs[base + k]);
                changed |= v != live_in[base + k];
                live_in[base + k] = v;
            }
            if changed {
                for &p in &preds[bu] {
                    let pu = p as usize;
                    if pu != bu && !in_worklist[pu] {
                        in_worklist[pu] = true;
                        worklist.push(p);
                    }
                }
            }
        }
        if !converged {
            // Soundness guard (N4.1 `cex_unconverged_drops_live_store`): never
            // drop or sink stores using an unconverged optimistic bitset. Break
            // before modifying edits, preserving the previous converged round
            // (or the original un-sunk edits on round 0; T4.1 `capped_iteration_safe`).
            break;
        }

        let mut fronts: Vec<Vec<Edit>> = Vec::new();
        let mut next_edits: Vec<Vec<Edit>> = vec![Vec::new(); nb];
        let mut list: Vec<Edit> = Vec::new();
        let mut keep: Vec<bool> = Vec::new();
        let mut touched = vec![0u64; w];
        let mut sunk_backward = false;

        for (b, blk) in f.blocks.iter().enumerate() {
            list.clear();
            if let Some(fr) = fronts.get_mut(b) {
                list.append(fr);
            }
            list.extend_from_slice(&block_edits_vec[b]);
            if !list.iter().any(|e| matches!(e.to, Loc::Stack(_))) {
                next_edits[b].append(&mut list);
                continue;
            }
            live_out(&mut live, &live_in, b);
            touched.fill(0);
            keep.clear();
            keep.resize(list.len(), true);
            let tail = after_invoking_call(f, b).unwrap_or(u32::MAX);
            // Registers written between a point and the end of the block; the
            // others of which a call kept only the low bits.
            let mut written = PRegSet::EMPTY;
            let mut partly = PRegSet::EMPTY;
            let mut k = list.len();
            let mut i = blk.inst_end;
            loop {
                // The moves after instruction `i - 1` (before `i`), last first.
                while k > 0 && (i == blk.inst_start || list[k - 1].gap >= i) {
                    k -= 1;
                    let e = list[k];
                    if let Loc::Stack(s) = e.to {
                        if !units(s, e.class).any(|x| get(&live, x)) {
                            keep[k] = false;
                            continue;
                        }
                        if e.gap >= tail {
                            // After an invoking call: it stays, and what was in
                            // the slot may be read on the unwind edge.
                            for x in units(s, e.class) {
                                touched[x / 64] |= 1 << (x % 64);
                            }
                            continue;
                        }
                        let succs = f.block_succs(b);
                        let reads = |t: u32| units(s, e.class).any(|x| get(&live_in[t as usize * w..], x));
                        let own_code = |t: u32| {
                            let tb = &f.blocks[t as usize];
                            tb.inst_end - tb.inst_start > 1
                                || !block_edits_vec[t as usize].is_empty()
                                || fronts.get(t as usize).is_some_and(|fr| !fr.is_empty())
                        };
                        let takes = |t: u32| t != 0 && t as usize != b && npred[t as usize] == 1 && own_code(t);
                        let bw = block_weight.get(b).copied().unwrap_or(1);
                        let sinks_colder = succs.iter().all(|&t| !reads(t) || block_weight.get(t as usize).copied().unwrap_or(1) < bw);
                        let phys_pairs = |o: &Edit| {
                            has_pairs
                                && o.gap == e.gap
                                && o.class != RegClass::Vector
                                && e.class != RegClass::Vector
                                && matches!((o.from, o.to), (Loc::Reg(_), Loc::Stack(t)) if t + 1 == s || s + 1 == t)
                        };
                        let pairs = |o: &Edit| !sinks_colder && phys_pairs(o);
                        let block_preserves = |m: u32, r: PReg| -> bool {
                            let mi = m as usize;
                            if has_invoke[mi]
                                || inst_written[mi].contains(r)
                                || (e.class == RegClass::Vector && inst_partly[mi].contains(r))
                                || units(s, e.class).any(|x| get(&defs[mi * w..], x) || get(&local_reads[mi * w..], x))
                            {
                                return false;
                            }
                            let edit_writes_r = |ed: &Edit| matches!(ed.to, Loc::Reg(q) if q == r);
                            !block_edits_vec[mi].iter().any(edit_writes_r)
                                && !fronts.get(mi).is_some_and(|fr| fr.iter().any(edit_writes_r))
                        };
                        // Check whether starting from single-pred block `start`, a
                        // chain of up to 8 single-pred blocks (weight <= bw,
                        // preserving `r` and not touching `s`) reaches a branch
                        // with at least one successor that does not read `s`.
                        let chain_reaches_skip = |mut cur: u32, r: PReg| -> bool {
                            if !takes(cur) || !reads(cur) || block_weight.get(cur as usize).copied().unwrap_or(1) > bw {
                                return false;
                            }
                            for _ in 0..8 {
                                if !block_preserves(cur, r) {
                                    return false;
                                }
                                let cs = f.block_succs(cur as usize);
                                if cs.len() >= 2 {
                                    return cs.iter().any(|&u| !reads(u));
                                }
                                if cs.len() == 1 {
                                    let nxt = cs[0];
                                    if nxt == 0
                                        || nxt == cur
                                        || nxt as usize == b
                                        || npred[nxt as usize] != 1
                                        || !reads(nxt)
                                        || block_weight.get(nxt as usize).copied().unwrap_or(1) > bw
                                    {
                                        return false;
                                    }
                                    cur = nxt;
                                } else {
                                    return false;
                                }
                            }
                            false
                        };
                        // Also check a short-circuit diamond: `b` branches to `t`
                        // and `mid`, where `t` (2..=4 preds) is ONLY entered from `b`
                        // and a chain of single-pred `r`/`s`-preserving blocks from
                        // `b` whose other successors do not read `s` (e.g.,
                        // `if a == 0 || x != y { push_new() } else { hot_backedge }`).
                        // Since `b` strictly dominates `t` and every path `b -> t`
                        // preserves `r`, sinking the store to `t` is sound even if `t < b`.
                        // Look through a single-predecessor empty jump-only trampoline
                        // block (e.g. a critical-edge block before `tail_merge`).
                        let is_empty_trampoline = |u: u32| -> Option<u32> {
                            let ui = u as usize;
                            let ub = &f.blocks[ui];
                            if u != 0
                                && npred[ui] == 1
                                && ub.inst_end - ub.inst_start <= 1
                                && block_edits_vec[ui].is_empty()
                                && !fronts.get(ui).is_some_and(|fr| !fr.is_empty())
                                && !has_invoke[ui]
                                && inst_written[ui].is_empty()
                                && f.block_succs(ui).len() == 1
                            {
                                Some(f.block_succs(ui)[0])
                            } else {
                                None
                            }
                        };
                        let resolve_target = |mut u: u32| -> u32 {
                            for _ in 0..2 {
                                if let Some(nxt) = is_empty_trampoline(u) {
                                    u = nxt;
                                } else {
                                    break;
                                }
                            }
                            u
                        };
                        let pred_origin = |mut p: u32| -> u32 {
                            for _ in 0..2 {
                                if is_empty_trampoline(p).is_some() {
                                    p = preds[p as usize][0];
                                } else {
                                    break;
                                }
                            }
                            p
                        };
                        let diamond_target = |r: PReg| -> Option<u32> {
                            if has_invoke[b] || succs.len() != 2 {
                                return None;
                            }
                            for &(raw_t, raw_mid0) in &[(succs[0], succs[1]), (succs[1], succs[0])] {
                                let t = resolve_target(raw_t);
                                let ti = t as usize;
                                if t == 0
                                    || ti == b
                                    || !reads(t)
                                    || !own_code(t)
                                    || npred[ti] < 2
                                    || npred[ti] > 4
                                    || block_weight.get(ti).copied().unwrap_or(1) > bw
                                {
                                    continue;
                                }
                                // Walk single-pred chain starting at `raw_mid0` collecting
                                // all chain nodes; verify every non-`b` pred of `t` originates
                                // from `b` or this chain, and every off-chain succ skips `s`.
                                let mut chain: [u32; 4] = [0; 4];
                                let mut clen = 0usize;
                                let mut cur = raw_mid0;
                                let mut ok = true;
                                let mut finished = false;
                                while clen < 4 {
                                    if cur == 0 || cur as usize == b || cur == t || npred[cur as usize] != 1 || !block_preserves(cur, r) {
                                        ok = false;
                                        break;
                                    }
                                    chain[clen] = cur;
                                    clen += 1;
                                    let cs = f.block_succs(cur as usize);
                                    let mut next_mid = None;
                                    for &u in cs {
                                        if resolve_target(u) == t {
                                            continue;
                                        }
                                        if !reads(u) {
                                            continue;
                                        }
                                        if next_mid.is_some() {
                                            ok = false;
                                            break;
                                        }
                                        next_mid = Some(u);
                                    }
                                    if !ok {
                                        break;
                                    }
                                    match next_mid {
                                        Some(nm) => cur = nm,
                                        None => {
                                            finished = true;
                                            break;
                                        }
                                    }
                                }
                                if !ok || !finished || clen == 0 {
                                    continue;
                                }
                                // Every predecessor of `t` (through empty trampolines) must
                                // be `b` or in `chain[..clen]`.
                                if preds[ti].iter().all(|&p| {
                                    let po = pred_origin(p);
                                    po as usize == b || chain[..clen].contains(&po)
                                }) {
                                    return Some(t);
                                }
                            }
                            None
                        };

                        let colder_boundary_targets = |r: PReg, not_paired: bool| -> Option<SmallVec<[u32; 8]>> {
                            const MAX_PASS: usize = 64;
                            const MAX_TARGETS: usize = 8;
                            const MAX_COLD: usize = 64;
                            if has_invoke[b] || block_weight.is_empty() || bw == 0 {
                                return None;
                            }
                            let overlaps_s = |st: u32, sc: RegClass| {
                                let lo = st;
                                let hi = st + env.slot_units(sc);
                                let slo = s;
                                let shi = s + env.slot_units(e.class);
                                lo < shi && slo < hi
                            };
                            let slot_written_by_sunk = |ui: usize| {
                                let has_w = |eds: &[Edit]| {
                                    eds.iter().any(|ed| matches!(ed.to, Loc::Stack(st) if overlaps_s(st, ed.class)))
                                };
                                fronts.get(ui).is_some_and(|fr| has_w(fr)) || (ui < b && has_w(&next_edits[ui]))
                            };
                            // Wave 31 Pillar 1 (`wave31_forge_zero_risk.lean` T1–T2, G1.1):
                            // `defs[ui]` intentionally skips post-invoke stores (`gap >= tail`),
                            // so for `has_invoke[ui]` we inspect every edit in the block
                            // (pre- and post-invoke, plus `fronts` and `next_edits`) via `overlaps_s`.
                            let slot_clean = |u: u32| -> bool {
                                let ui = u as usize;
                                if has_invoke[ui] {
                                    let eds: &[Edit] = if ui < b { &next_edits[ui] } else { &block_edits_vec[ui] };
                                    let writes_s = |list: &[Edit]| {
                                        list.iter().any(|ed| matches!(ed.to, Loc::Stack(st) if overlaps_s(st, ed.class)))
                                    };
                                    !writes_s(eds) && !fronts.get(ui).is_some_and(|fr| writes_s(fr))
                                } else {
                                    !units(s, e.class).any(|x| get(&defs[ui * w..], x))
                                        && !slot_written_by_sunk(ui)
                                }
                            };
                            // Forward transfer of predicate `R` (`r` holds the same value as stack
                            // slot `s` of class `e.class`) across block `u`, given `r_in` at entry
                            // to `u` (assuming `slot_clean(u)` holds so `s` is never overwritten in `u`).
                            // Wave 31 Pillar 1 (`wave31_forge_zero_risk.lean` T3–T7, G1.2–G1.3):
                            // for `has_invoke[ui]`, compute BOTH `r_unwind` (state at the invoking
                            // call before `gap >= tail` edits, killing non-callee-saved / partially-
                            // saved vector regs including exception-data regs) and `r_normal` (full
                            // block), returning `r_unwind && r_normal`.
                            let simulate_block_r = |u: u32, r_in: bool| -> bool {
                                let ui = u as usize;
                                let tb = &f.blocks[ui];
                                let inv_tail = if has_invoke[ui] {
                                    after_invoking_call(f, ui)
                                } else {
                                    None
                                };
                                let mut holds = r_in;
                                let mut r_unwind = true;
                                let apply_edit = |ed: Edit, holds: &mut bool| {
                                    if matches!(ed.to, Loc::Reg(q) if q == r) {
                                        *holds = ed.from == Loc::Stack(s) && ed.class == e.class;
                                    }
                                };
                                if ui > b
                                    && let Some(fr) = fronts.get(ui)
                                {
                                    for &ed in fr {
                                        apply_edit(ed, &mut holds);
                                    }
                                }
                                let eds: &[Edit] = if ui < b { &next_edits[ui] } else { &block_edits_vec[ui] };
                                let mut ei = 0usize;
                                for inst_idx in tb.inst_start..tb.inst_end {
                                    if inv_tail == Some(inst_idx) {
                                        // Snapshot unwind-edge state strictly before `gap >= tail`
                                        // normal-only edits execute. Also apply any clobber on the
                                        // unwinding terminator itself (synthetic 1-inst blocks) and
                                        // kill any non-callee-saved / partially-saved vector reg
                                        // (which covers all exception-data regs x0/x1, rax/rdx).
                                        let mut unw = holds
                                            && env.callee_saved.contains(r)
                                            && !(e.class == RegClass::Vector && env.partially_saved.contains(r));
                                        let term = &f.insts[inst_idx as usize];
                                        if term.clobber != NO_CLOBBER
                                            && (f.clobbers[term.clobber as usize].contains(r)
                                                || (e.class == RegClass::Vector && env.partially_saved.contains(r)))
                                        {
                                            unw = false;
                                        }
                                        r_unwind = unw;
                                    }
                                    while ei < eds.len() && eds[ei].gap <= inst_idx {
                                        apply_edit(eds[ei], &mut holds);
                                        ei += 1;
                                    }
                                    let inst = &f.insts[inst_idx as usize];
                                    for o in inst.op_start as usize..inst.op_start as usize + inst.op_len as usize {
                                        if f.operands[o].kind != OperandKind::Use && out.allocs[o] == r {
                                            holds = false;
                                        }
                                    }
                                    if inst.clobber != NO_CLOBBER
                                        && (f.clobbers[inst.clobber as usize].contains(r)
                                            || (e.class == RegClass::Vector && env.partially_saved.contains(r)))
                                    {
                                        holds = false;
                                    }
                                }
                                while ei < eds.len() {
                                    apply_edit(eds[ei], &mut holds);
                                    ei += 1;
                                }
                                holds && r_unwind
                            };
                            let mut pass: SmallVec<[u32; 16]> = SmallVec::new();
                            let mut targets: SmallVec<[u32; 8]> = SmallVec::new();
                            let mut work: SmallVec<[u32; 16]> = SmallVec::new();
                            for &v in succs {
                                if reads(v) {
                                    work.push(v);
                                }
                            }
                            while let Some(u) = work.pop() {
                                if pass.contains(&u) || targets.contains(&u) {
                                    continue;
                                }
                                if u == 0 || u as usize == b {
                                    return None;
                                }
                                let ui = u as usize;
                                let uw = block_weight.get(ui).copied().unwrap_or(1);
                                if uw < bw {
                                    // G1.5 (`wave31_forge_zero_risk.lean` T8): an invoke target
                                    // must have `inst_start < after_invoking_call` so the sunk
                                    // store placed at `inst_start` executes strictly before the
                                    // invoking call (visible on both normal and unwind edges).
                                    if !own_code(u)
                                        || targets.len() >= MAX_TARGETS
                                        || (has_invoke[ui]
                                            && f.blocks[ui].inst_start >= after_invoking_call(f, ui).unwrap_or(0))
                                    {
                                        return None;
                                    }
                                    targets.push(u);
                                } else {
                                    // Wave 25.1a (`wave25_regalloc_store_bmi1.lean` T1–T8): allow
                                    // hotter inner-loop `pass` blocks (`uw >= bw`) because no
                                    // store is placed in `pass`; profitability is enforced on the
                                    // aggregate weight of `targets` below.
                                    if pass.len() >= MAX_PASS
                                        || !block_preserves(u, r)
                                        || slot_written_by_sunk(ui)
                                    {
                                        return None;
                                    }
                                    pass.push(u);
                                    for &v in f.block_succs(ui) {
                                        if reads(v) {
                                            work.push(v);
                                        }
                                    }
                                }
                            }
                            if targets.is_empty() {
                                return None;
                            }
                            let target_weight_sum: u64 = targets
                                .iter()
                                .map(|&t| u64::from(block_weight.get(t as usize).copied().unwrap_or(1)))
                                .sum();
                            if target_weight_sum >= u64::from(bw)
                                || (!not_paired && target_weight_sum.saturating_mul(2) >= u64::from(bw))
                            {
                                return None;
                            }

                            // Wave 25.1b (`wave25_regalloc_store_bmi1.lean` `SinkCert` T5–T7):
                            // collect external predecessors of `pass ∪ targets` (blocks outside
                            // `{b} ∪ pass`). Any such predecessor must lie in a bounded cold
                            // subgraph `cold_ok` structurally dominated by `targets_in_cold`
                            // (guaranteeing slot `s` is initialized and never overwritten), and
                            // must satisfy must-dataflow `r_out[p] == true` (`r == s` on exit).
                            let mut ext_preds: SmallVec<[u32; 16]> = SmallVec::new();
                            for &u in pass.iter().chain(targets.iter()) {
                                if preds[u as usize].is_empty() {
                                    return None;
                                }
                                for &p in &preds[u as usize] {
                                    if p as usize != b && !pass.contains(&p) && !ext_preds.contains(&p) {
                                        if ext_preds.len() >= MAX_COLD + MAX_TARGETS {
                                            return None;
                                        }
                                        ext_preds.push(p);
                                    }
                                }
                            }
                            if ext_preds.is_empty() {
                                return Some(targets);
                            }

                            let mut targets_in_cold: SmallVec<[u32; 8]> = SmallVec::new();
                            let mut cold_ok: SmallVec<[u32; 16]> = SmallVec::new();
                            let mut back_work: SmallVec<[u32; 16]> = ext_preds.clone();
                            while let Some(c) = back_work.pop() {
                                if targets.contains(&c) {
                                    if !targets_in_cold.contains(&c) {
                                        if !slot_clean(c) {
                                            return None;
                                        }
                                        targets_in_cold.push(c);
                                    }
                                    continue;
                                }
                                if c == 0 || c as usize == b || pass.contains(&c) {
                                    return None;
                                }
                                if cold_ok.contains(&c) {
                                    continue;
                                }
                                let ci = c as usize;
                                if cold_ok.len() >= MAX_COLD || preds[ci].is_empty() || !slot_clean(c) {
                                    return None;
                                }
                                cold_ok.push(c);
                                for &p in &preds[ci] {
                                    back_work.push(p);
                                }
                            }

                            let n_tgt = targets_in_cold.len();
                            let n_nodes = n_tgt + cold_ok.len();
                            let mut nodes: SmallVec<[u32; 24]> = SmallVec::with_capacity(n_nodes);
                            nodes.extend_from_slice(&targets_in_cold);
                            nodes.extend_from_slice(&cold_ok);

                            // Precompute each `cold_ok` block's monotone transfer `(out_if_false, out_if_true)`.
                            let mut cold_tf: SmallVec<[(bool, bool); 16]> = SmallVec::with_capacity(cold_ok.len());
                            for &c in &cold_ok {
                                cold_tf.push((simulate_block_r(c, false), simulate_block_r(c, true)));
                            }

                            let mut r_out: SmallVec<[bool; 24]> = SmallVec::with_capacity(n_nodes);
                            for &t in &targets_in_cold {
                                r_out.push(simulate_block_r(t, true));
                            }
                            r_out.resize(n_nodes, true);

                            // Greatest fixed point over `cold_ok` (monotone decreasing, <= |cold_ok| + 1 iters).
                            loop {
                                let mut changed = false;
                                for ci in 0..cold_ok.len() {
                                    let idx = n_tgt + ci;
                                    if !r_out[idx] {
                                        continue;
                                    }
                                    let c = cold_ok[ci];
                                    let r_in = preds[c as usize].iter().all(|&p| {
                                        nodes.iter().position(|&x| x == p).is_some_and(|pi| r_out[pi])
                                    });
                                    let (out_f, out_t) = cold_tf[ci];
                                    let new_out = if r_in { out_t } else { out_f };
                                    if new_out != r_out[idx] {
                                        r_out[idx] = new_out;
                                        changed = true;
                                    }
                                }
                                if !changed {
                                    break;
                                }
                            }

                            if !ext_preds.iter().all(|&p| {
                                nodes.iter().position(|&x| x == p).is_some_and(|pi| r_out[pi])
                            }) {
                                return None;
                            }
                            Some(targets)
                        };

                        if let Loc::Reg(r) = e.from
                            && !written.contains(r)
                            && !(e.class == RegClass::Vector && partly.contains(r))
                            && !units(s, e.class).any(|x| get(&touched, x))
                        {
                            let not_paired = !(k > 0 && pairs(&list[k - 1]))
                                && !(k + 1 < list.len() && keep[k + 1] && pairs(&list[k + 1]));
                            let not_phys_paired = !(k > 0 && phys_pairs(&list[k - 1]))
                                && !(k + 1 < list.len() && keep[k + 1] && phys_pairs(&list[k + 1]));
                            if not_paired {
                                // Normal single-pred sink (skip branch, single-succ chain, or
                                // hot-loop header where one arm is strictly colder and the
                                // hot arm chains to a skip branch).
                                let normal_sink = (succs.len() >= 2
                                    && succs.iter().any(|&t| !reads(t))
                                    && succs.iter().all(|&t| !reads(t) || (takes(t) && (t as usize > b || block_weight.get(t as usize).copied().unwrap_or(1) <= bw))))
                                    || (succs.len() == 1 && chain_reaches_skip(succs[0], r))
                                    || (!has_invoke[b]
                                        && succs.len() >= 2
                                        && succs.iter().all(|&t| reads(t) && takes(t))
                                        && succs.iter().any(|&t| block_weight.get(t as usize).copied().unwrap_or(1) < bw)
                                        && succs.iter().all(|&t| {
                                            block_weight.get(t as usize).copied().unwrap_or(1) < bw || chain_reaches_skip(t, r)
                                        }));
                                if normal_sink {
                                    keep[k] = false;
                                    for &t in succs.iter().filter(|&&t| reads(t)) {
                                        let ti = t as usize;
                                        if ti < b {
                                            next_edits[ti].insert(0, Edit { gap: f.blocks[ti].inst_start, ..e });
                                            sunk_backward = true;
                                        } else {
                                            if fronts.len() < nb {
                                                fronts.resize(nb, Vec::new());
                                            }
                                            // Before the moves of the edge, in the order the stores had.
                                            fronts[ti].insert(0, Edit { gap: f.blocks[ti].inst_start, ..e });
                                        }
                                    }
                                    continue;
                                }
                                if let Some(t) = diamond_target(r) {
                                    keep[k] = false;
                                    let ti = t as usize;
                                    if ti < b {
                                        next_edits[ti].insert(0, Edit { gap: f.blocks[ti].inst_start, ..e });
                                        sunk_backward = true;
                                    } else {
                                        if fronts.len() < nb {
                                            fronts.resize(nb, Vec::new());
                                        }
                                        fronts[ti].insert(0, Edit { gap: f.blocks[ti].inst_start, ..e });
                                    }
                                    continue;
                                }
                            }
                            if let Some(targets) = colder_boundary_targets(r, not_phys_paired) {
                                keep[k] = false;
                                for t in targets {
                                    let ti = t as usize;
                                    debug_assert!(
                                        f.blocks[ti].inst_start < after_invoking_call(f, ti).unwrap_or(u32::MAX),
                                        "sunk store at inst_start must precede invoking call"
                                    );
                                    if ti < b {
                                        next_edits[ti].insert(0, Edit { gap: f.blocks[ti].inst_start, ..e });
                                        sunk_backward = true;
                                    } else {
                                        if fronts.len() < nb {
                                            fronts.resize(nb, Vec::new());
                                        }
                                        fronts[ti].insert(0, Edit { gap: f.blocks[ti].inst_start, ..e });
                                    }
                                }
                                for x in units(s, e.class) {
                                    live[x / 64] &= !(1 << (x % 64));
                                    touched[x / 64] |= 1 << (x % 64);
                                }
                                continue;
                            }
                        }
                        for x in units(s, e.class) {
                            live[x / 64] &= !(1 << (x % 64));
                            touched[x / 64] |= 1 << (x % 64);
                        }
                    }
                    if let Loc::Stack(s) = e.from {
                        for x in units(s, e.class) {
                            live[x / 64] |= 1 << (x % 64);
                            touched[x / 64] |= 1 << (x % 64);
                        }
                    }
                    if let Loc::Reg(q) = e.to {
                        written.insert(q);
                    }
                }
                if i == blk.inst_start {
                    break;
                }
                i -= 1;
                let inst = &f.insts[i as usize];
                for o in inst.op_start as usize..inst.op_start as usize + inst.op_len as usize {
                    if f.operands[o].kind != OperandKind::Use {
                        written.insert(out.allocs[o]);
                    }
                }
                if inst.clobber != NO_CLOBBER {
                    written = written.union(f.clobbers[inst.clobber as usize]);
                    partly = env.partially_saved;
                }
            }
            next_edits[b].extend(list.iter().zip(&keep).filter(|(_, k)| **k).map(|(e, _)| *e));
        }
        block_edits_vec = next_edits;
        if !sunk_backward {
            break;
        }
    }

    let total: usize = block_edits_vec.iter().map(Vec::len).sum();
    let mut kept = Vec::with_capacity(total);
    for mut v in block_edits_vec {
        kept.append(&mut v);
    }
    out.edits = kept;
}

/// Renumbers the spill slots the final moves still use, without gaps, and
/// gives two slots of one width that are never needed at once the same
/// place in the frame.
///
/// Every spilled value got a slot of its own while its pieces were being
/// allocated; since then slots were joined ([`RegAllocator::share_slots`])
/// and many lost all their moves ([`forward_reloads`],
/// [`sink_spill_stores`]). What a slot holds matters from a store to the
/// reloads it reaches, so liveness is that of the slots in the moves, not
/// of the values (a slot can outlive or fall short of the pieces of its
/// value in registers). Two slots interfere when one is written while the
/// other may still be read; a move from one to the other does not make
/// them interfere (it disappears when they get one place).
///
/// Slots moved by neighbouring moves are placed side by side first, by
/// weight (see [`RegAllocator::pair_slots`]: `ldp` / `stp`), then the rest,
/// the most used first, each at the lowest place that is free. 16-byte
/// slots come after the 8-byte ones, which the pair instructions only
/// reach near the start of the area. A function too large for the bit
/// matrix only loses its unused slots.
fn color_spill_slots(f: &RaFunc, env: &RegEnv, block_weight: &[u32], out: &mut RaOutput) {
    const MAX_CELLS: usize = 1024;
    const MAX_WORDS: usize = 1 << 17;
    const MAX_ROUNDS: usize = 16;
    let nslots = out.num_spill_slots as usize;
    if nslots == 0 {
        return;
    }
    let vec_units = env.vector_units;
    // Slots still in use, by their first unit: 1 or `vec_units` units.
    let mut width = vec![0u8; nslots];
    for e in &out.edits {
        for l in [e.from, e.to] {
            if let Loc::Stack(s) = l {
                let n = env.slot_units(e.class) as u8;
                let w = &mut width[s as usize];
                debug_assert!(*w == 0 || *w == n, "slot {s} used with two widths");
                *w = (*w).max(n);
            }
        }
    }
    let cells: Vec<u32> = (0..nslots as u32).filter(|&s| width[s as usize] != 0).collect();
    let nc = cells.len();
    let mut cell_of = vec![NONE; nslots];
    for (c, &s) in cells.iter().enumerate() {
        cell_of[s as usize] = c as u32;
    }
    let wide = |c: usize| width[cells[c] as usize] > 1;
    let cell = |l: Loc| match l {
        Loc::Stack(s) => Some(cell_of[s as usize] as usize),
        _ => None,
    };
    let w = nc.div_ceil(64);
    let nb = f.blocks.len();
    let mut interfere = if nc > 1 && nc <= MAX_CELLS && nb * w <= MAX_WORDS {
        let ranges = block_edits(f, &out.edits);
        slot_interference(f, &out.edits, &ranges, nc, cell, MAX_ROUNDS)
    } else {
        None
    };
    // The place of every cell, in units of its width.
    let mut place = vec![NONE; nc];
    let mut used = [0u32; 2];
    if let Some(interfere) = &mut interfere {
        place_slots(f, block_weight, &out.edits, interfere, &wide, &cell, &mut place, &mut used);
    } else {
        for c in 0..nc {
            let u = &mut used[wide(c) as usize];
            place[c] = *u;
            *u += 1;
        }
    }
    // Vector spill slots sit on 16-byte alignment (even 8-byte unit index).
    let wide_start = if used[1] != 0 { used[0].next_multiple_of(2) } else { used[0] };
    for e in &mut out.edits {
        for l in [&mut e.from, &mut e.to] {
            if let Some(c) = cell(*l) {
                *l = Loc::Stack(if wide(c) { wide_start + vec_units * place[c] } else { place[c] });
            }
        }
    }
    out.edits.retain(|e| e.from != e.to);
    out.num_spill_slots = wide_start + vec_units * used[1];
    sort_spill_runs(&mut out.edits);
}

/// The slots (as `cell` numbers the `nc` of them) that interfere, as a
/// symmetric bit matrix. `None` when liveness did not settle in `rounds`.
fn slot_interference(f: &RaFunc, edits: &[Edit], ranges: &[(u32, u32)], nc: usize, cell: impl Fn(Loc) -> Option<usize>, rounds: usize) -> Option<Vec<u64>> {
    let nb = f.blocks.len();
    let w = nc.div_ceil(64);
    let set = |s: &mut [u64], c: usize| s[c / 64] |= 1 << (c % 64);
    let mut live_in = vec![0u64; nb * w];
    let mut defs = vec![0u64; nb * w];
    for b in 0..nb {
        let (u, d) = (&mut live_in[b * w..(b + 1) * w], &mut defs[b * w..(b + 1) * w]);
        let tail = after_invoking_call(f, b).unwrap_or(u32::MAX);
        for e in &edits[ranges[b].0 as usize..ranges[b].1 as usize] {
            if let Some(c) = cell(e.from)
                && d[c / 64] >> (c % 64) & 1 == 0
            {
                set(u, c);
            }
            // (A store after an invoking call is not made on the unwind edge.)
            if let Some(c) = cell(e.to)
                && e.gap < tail
            {
                set(d, c);
            }
        }
    }
    let mut settled = false;
    for _ in 0..rounds {
        let mut changed = false;
        for b in (0..nb).rev() {
            for k in 0..w {
                let live = f.block_succs(b).iter().fold(0, |l, &s| l | live_in[s as usize * w + k]);
                let v = live_in[b * w + k] | (live & !defs[b * w + k]);
                changed |= v != live_in[b * w + k];
                live_in[b * w + k] = v;
            }
        }
        if !changed {
            settled = true;
            break;
        }
    }
    if !settled {
        return None;
    }
    let mut interfere = vec![0u64; nc * w];
    let mut live = vec![0u64; w];
    for b in 0..nb {
        if ranges[b].0 == ranges[b].1 {
            continue;
        }
        live.fill(0);
        for &s in f.block_succs(b) {
            for k in 0..w {
                live[k] |= live_in[s as usize * w + k];
            }
        }
        let tail = after_invoking_call(f, b).unwrap_or(u32::MAX);
        for e in edits[ranges[b].0 as usize..ranges[b].1 as usize].iter().rev() {
            let from = cell(e.from);
            if let Some(c) = cell(e.to) {
                for k in 0..w {
                    let copied = from.filter(|s| s / 64 == k).map_or(0, |s| 1 << (s % 64));
                    interfere[c * w + k] |= live[k] & !copied;
                }
                if e.gap < tail {
                    live[c / 64] &= !(1 << (c % 64));
                }
            }
            if let Some(c) = from {
                set(&mut live, c);
            }
        }
    }
    for c in 0..nc {
        interfere[c * w + c / 64] &= !(1 << (c % 64));
        for k in 0..w {
            let mut bits = interfere[c * w + k];
            while bits != 0 {
                let d = 64 * k + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                set(&mut interfere[d * w..(d + 1) * w], c);
            }
        }
    }
    Some(interfere)
}

/// Chooses the places of [`color_spill_slots`]: `place` per cell, `used`
/// per width how many there are.
#[allow(clippy::too_many_arguments)]
fn place_slots(
    f: &RaFunc,
    block_weight: &[u32],
    edits: &[Edit],
    interfere: &[u64],
    wide: &impl Fn(usize) -> bool,
    cell: &impl Fn(Loc) -> Option<usize>,
    place: &mut [u32],
    used: &mut [u32; 2],
) {
    let nc = place.len();
    let w = nc.div_ceil(64);
    // How often each slot is moved, the slots moved together, and the
    // moves from slot to slot.
    let mut weight = vec![0u32; nc];
    let mut want: Vec<(u32, u32, u32)> = Vec::new();
    let mut copies: Vec<(usize, usize)> = Vec::new();
    let mut run: SmallVec<[u32; 16]> = SmallVec::new();
    let mut b = 0;
    let mut k = 0;
    while k < edits.len() {
        let e = edits[k];
        while b + 1 < f.blocks.len() && e.gap >= f.blocks[b].inst_end {
            b += 1;
        }
        let at = block_weight.get(b).copied().unwrap_or(1);
        let n = spill_run(&edits[k..]);
        for e in &edits[k..k + n] {
            let (from, to) = (cell(e.from), cell(e.to));
            for c in [from, to].into_iter().flatten() {
                weight[c] = weight[c].saturating_add(at);
            }
            if let (Some(x), Some(y)) = (from, to) {
                copies.push((x, y));
            }
        }
        if n > 1 {
            // Two by two, starting with the neighbours there are.
            run.clear();
            let one = |e: &Edit| cell(e.from).or(cell(e.to)).unwrap() as u32;
            let slot = |e: &Edit| match (e.from, e.to) {
                (Loc::Stack(s), _) | (_, Loc::Stack(s)) => s,
                _ => NONE,
            };
            let mut i = k;
            while i < k + n {
                if i + 1 < k + n && slot(&edits[i]).abs_diff(slot(&edits[i + 1])) == 1 {
                    let (x, y) = (one(&edits[i]), one(&edits[i + 1]));
                    want.push((x.min(y), x.max(y), at));
                    i += 2;
                } else {
                    run.push(one(&edits[i]));
                    i += 1;
                }
            }
            for p in run.as_chunks::<2>().0.iter().filter(|p| p[0] != p[1]) {
                want.push((p[0].min(p[1]), p[0].max(p[1]), at));
            }
        }
        k += n;
    }
    copies.sort_unstable();
    copies.dedup();
    copies.truncate(256);
    want.sort_unstable();
    want.dedup_by(|x, y| {
        let same = (x.0, x.1) == (y.0, y.1);
        if same {
            y.2 = y.2.saturating_add(x.2);
        }
        same
    });
    want.sort_unstable_by(|x, y| y.2.cmp(&x.2).then(x.cmp(y)));

    // Per cell, the places its neighbours took.
    let mut blocked = vec![0u64; nc * w];
    let free = |c: usize, at: u32, blocked: &[u64]| blocked[c * w + at as usize / 64] >> (at % 64) & 1 == 0;
    let mut todo: SmallVec<[usize; 4]> = SmallVec::new();
    let mut put = |c: usize, at: u32, place: &mut [u32], used: &mut [u32; 2], blocked: &mut [u64]| {
        let u = &mut used[wide(c) as usize];
        *u = (*u).max(at + 1);
        todo.push(c);
        while let Some(c) = todo.pop() {
            if place[c] != NONE || !free(c, at, blocked) {
                continue;
            }
            place[c] = at;
            for k in 0..w {
                let mut bits = interfere[c * w + k];
                while bits != 0 {
                    let d = 64 * k + bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    if wide(d) == wide(c) {
                        blocked[d * w + at as usize / 64] |= 1 << (at % 64);
                    }
                }
            }
            // A slot it is moved to or from goes to the same place.
            for &(x, y) in &copies {
                if x == c || y == c {
                    todo.push(x ^ y ^ c);
                }
            }
        }
    };
    for &(x, y, _) in &want {
        let (x, y) = (x as usize, y as usize);
        match (place[x], place[y]) {
            (NONE, NONE) => {
                let n = used[0];
                // (The place at `n` is new: free for anything.)
                let found = (0..n).find_map(|p| {
                    let fits = |a: usize, b: usize| free(a, p, &blocked) && (p + 1 == n || free(b, p + 1, &blocked));
                    if fits(x, y) {
                        Some((p, p + 1))
                    } else if fits(y, x) {
                        Some((p + 1, p))
                    } else {
                        None
                    }
                });
                let (px, py) = found.unwrap_or((n, n + 1));
                put(x, px, place, used, &mut blocked);
                if place[y] == NONE && (py >= n || free(y, py, &blocked)) {
                    put(y, py, place, used, &mut blocked);
                }
            }
            (NONE, p) | (p, NONE) => {
                let c = if place[x] == NONE { x } else { y };
                let at = [Some(p + 1), p.checked_sub(1)].into_iter().flatten().find(|&q| q >= used[0] || free(c, q, &blocked));
                if let Some(q) = at {
                    put(c, q, place, used, &mut blocked);
                }
            }
            _ => {}
        }
    }
    let mut order: Vec<usize> = (0..nc).collect();
    order.sort_by_key(|&c| std::cmp::Reverse(weight[c]));
    for c in order {
        if place[c] != NONE {
            continue;
        }
        let n = used[wide(c) as usize];
        let at = (0..n).find(|&p| free(c, p, &blocked)).unwrap_or(n);
        put(c, at, place, used, &mut blocked);
    }
}

/// How many of the first `edits` are 8-byte stores of one bank, or 8-byte
/// reloads of one bank, in one gap (1 for anything else).
fn spill_run(edits: &[Edit]) -> usize {
    let kind = |e: &Edit| match (e.from, e.to) {
        _ if e.class.slot_units() != 1 => None,
        (Loc::Reg(_), Loc::Stack(_)) => Some((e.gap, true, e.class.bank())),
        (Loc::Stack(_), Loc::Reg(_)) => Some((e.gap, false, e.class.bank())),
        _ => None,
    };
    let Some(first) = edits.first().and_then(kind) else { return 1 };
    edits.iter().take_while(|e| kind(e) == Some(first)).count()
}

/// Puts consecutive stores, and consecutive reloads, in slot order (see
/// [`order_spill_moves`]). Moves of one kind do not read what others of it
/// write; only two to one place keep their order.
fn sort_spill_runs(edits: &mut [Edit]) {
    let mut k = 0;
    while k < edits.len() {
        let n = spill_run(&edits[k..]);
        let run = &mut edits[k..k + n];
        k += n;
        if n < 2 || (1..n).any(|i| run[..i].iter().any(|e| e.to == run[i].to)) {
            continue;
        }
        run.sort_by_key(|e| match (e.from, e.to) {
            (Loc::Stack(s), _) | (_, Loc::Stack(s)) => s,
            _ => NONE,
        });
    }
}

/// `FORGE_RA_STATS=1` prints per-function allocator statistics to stderr.
fn stats_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FORGE_RA_STATS").is_some())
}

/// `FORGE_RA_EDIT_STATS=1` prints one `raedits` line per function with the
/// allocator's moves by kind and place (for measuring coalescing).
fn edit_stats_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FORGE_RA_EDIT_STATS").is_some())
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct Range {
    from: u32,
    to: u32,
}

#[derive(Copy, Clone)]
struct FixedCopy {
    reg: PReg,
    range: Range,
}

/// A use position: `pos << 1 | needs_reg`.
type UsePos = u32;

#[derive(Clone, Debug)]
struct Interval {
    vreg: u32,
    class: RegClass,
    ranges: SmallVec<[Range; 2]>,
    /// This piece's part of the allocator's use-position table.
    use_range: std::ops::Range<u32>,
    reg: u8,
    spilled: bool,
    /// Not 0: the piece starts at a loop header only to be reloaded outside
    /// the loop, which ends here. It takes a register that is free up to
    /// there (or to its own end) and otherwise waits in its slot for its
    /// first use, as it would have without the loop: it evicts nothing.
    lazy_until: u32,
    /// While active or inactive: the index of the first range ending after
    /// the current position, where scans of `ranges` start. Only a hint,
    /// checked before use (see [`seek_hint`]).
    scan: u32,
}

impl Interval {
    #[inline]
    fn start(&self) -> u32 {
        self.ranges[0].from
    }
    #[inline]
    fn end(&self) -> u32 {
        self.ranges[self.ranges.len() - 1].to
    }
    #[inline]
    fn covers(&self, pos: u32) -> bool {
        if self.ranges.len() == 1 {
            let r = self.ranges[0];
            return r.from <= pos && pos < r.to;
        }
        let k = self.ranges.partition_point(|r| r.to <= pos);
        k < self.ranges.len() && self.ranges[k].from <= pos
    }
    #[inline]
    fn uses<'a>(&self, uses: &'a [UsePos]) -> &'a [UsePos] {
        &uses[self.use_range.start as usize..self.use_range.end as usize]
    }
    /// First use needing a register at or after `from`.
    #[inline]
    fn next_reg_use(&self, uses: &[UsePos], from: u32) -> Option<u32> {
        self.uses(uses).iter().find(|&&u| u & 1 != 0 && (u >> 1) >= from).map(|&u| u >> 1)
    }
}

/// Where the standard calls that a piece lives across take registers from
/// it ([`RegAllocator::call_hits`]).
///
/// The first one takes the registers it clobbers (`std_mask`, at
/// `std_hit`). A value recreated by one instruction (see
/// [`RaFunc::cheap_remat`]) gives up the callee-saved ones as well
/// (`remat_mask`), at the first call that does not read it in a register
/// (`remat_hit`): it is recreated after that call. A call that reads it
/// leaves no gap between the read and its clobbers to give a register up
/// in, so the value keeps a callee-saved one through that call.
#[derive(Clone, Copy)]
struct CallHits {
    std_mask: PRegSet,
    std_hit: Option<u32>,
    remat_mask: PRegSet,
    remat_hit: Option<u32>,
}

impl CallHits {
    /// The registers taken from the piece somewhere in the range searched.
    #[inline]
    fn blocked(&self) -> PRegSet {
        let std = if self.std_hit.is_some() { self.std_mask } else { PRegSet::EMPTY };
        if self.remat_hit.is_some() { std.union(self.remat_mask) } else { std }
    }

    /// The first position where `r` is taken from the piece.
    #[inline]
    fn at(&self, r: PReg) -> Option<u32> {
        if self.std_mask.contains(r) {
            self.std_hit
        } else if self.remat_mask.contains(r) {
            self.remat_hit
        } else {
            None
        }
    }
}

/// First position `>= from` covered by both range lists.
#[inline]
fn next_intersection(a: &[Range], b: &[Range], from: u32) -> Option<u32> {
    next_intersection_below(a, b, from, u32::MAX)
}

/// [`next_intersection`] when only a result below `limit` matters (the
/// caller keeps a minimum that is already `limit`): `None` as soon as no
/// intersection before `limit` remains possible.
#[inline]
fn next_intersection_below(a: &[Range], b: &[Range], from: u32, limit: u32) -> Option<u32> {
    next_intersection_hinted(a, 0, b, from, limit)
}

/// [`next_intersection_below`], starting the search in `a` at the hint `ia`.
#[inline]
fn next_intersection_hinted(a: &[Range], ia: u32, b: &[Range], from: u32, limit: u32) -> Option<u32> {
    if limit <= from {
        return None;
    }
    if b.len() == 1 {
        let y = b[0];
        let lim = y.to.min(limit);
        let start = from.max(y.from);
        if start >= lim {
            return None;
        }
        let i = seek_hint(a, ia, start);
        if i < a.len() {
            let lo = a[i].from.max(start);
            if lo < lim {
                return Some(lo);
            }
        }
        return None;
    }
    let mut i = seek_hint(a, ia, from);
    let mut j = seek_range(b, 0, from);
    while i < a.len() && j < b.len() {
        let (x, y) = (a[i], b[j]);
        // Every later intersection lies in a range at or after `i` and `j`.
        let lo = x.from.max(y.from).max(from);
        if lo >= limit {
            return None;
        }
        if lo < x.to && lo < y.to {
            return Some(lo);
        }
        // The ranges that end before the other list's current range starts
        // cannot meet it or anything after it.
        if x.to <= y.to {
            i = seek_range(a, i + 1, y.from)
        } else {
            j = seek_range(b, j + 1, x.from)
        }
    }
    None
}

/// The first index of a range ending after `pos`, searched from `hint`
/// when no range before it ends after `pos` (from the start otherwise).
#[inline]
fn seek_hint(a: &[Range], hint: u32, pos: u32) -> usize {
    let mut i = (hint as usize).min(a.len());
    if i > 0 && a[i - 1].to > pos {
        i = 0;
    }
    seek_range(a, i, pos)
}

/// The first index `>= i` of a range ending after `pos` (`len` if none),
/// by galloping: usually the next one, and a long run costs a logarithm.
#[inline]
fn seek_range(a: &[Range], i: usize, pos: u32) -> usize {
    if i >= a.len() || a[i].to > pos {
        return i;
    }
    // a[lo].to <= pos
    let (mut lo, mut step) = (i, 1);
    loop {
        let hi = lo + step;
        if hi >= a.len() || a[hi].to > pos {
            let hi = hi.min(a.len());
            return lo + 1 + a[lo + 1..hi].partition_point(|r| r.to <= pos);
        }
        lo = hi;
        step *= 2;
    }
}

/// Puts the stores into spill slots first and the reloads last, each in
/// slot order: neighbouring slots end up next to each other, where an ISA
/// with pair instructions does two moves at once. The moves were one
/// parallel move: a store reads a register that no earlier move wrote, a
/// reload writes one that no later move reads. Only a slot that is both
/// read and written here fixes an order, and then nothing is changed.
fn order_spill_moves(m: &mut [(Loc, Loc, RegClass)]) {
    let kind = |x: &(Loc, Loc, RegClass)| match (x.0, x.1) {
        _ if x.2 == RegClass::Vector => (1, 0),
        (Loc::Reg(_), Loc::Stack(s)) => (0, s),
        (Loc::Stack(s), Loc::Reg(_)) => (2, s),
        _ => (1, 0),
    };
    if m.iter().filter(|x| kind(x).0 != 1).count() < 2 {
        return;
    }
    let reads_written = m.iter().any(|a| matches!(a.0, Loc::Stack(_)) && m.iter().any(|b| b.1 == a.0));
    if reads_written {
        return;
    }
    m.sort_by_key(kind);
}

/// A move between allocated pieces, before choosing their final registers.
#[derive(Copy, Clone)]
struct Transfer {
    gap: u32,
    phase: u8,
    /// NONE for a reload from the destination value's slot at block entry.
    from: u32,
    to: u32,
}

/// A copy affinity between two interval pieces, or a piece and a fixed
/// operand. Endpoints below PREG_LIMIT denote physical registers.
/// Top bit of `CopyLink::weight` / `affinities` entry weight: marks an
/// anti-affinity (avoid) link between `rd` and `rm` of a non-commuting
/// two-address instruction, where sharing a register adds a scratch-bounce copy.
const AVOID_LINK: u32 = 1 << 31;
const _: () = assert!(2 * MAX_PGO_BLOCK_WEIGHT < AVOID_LINK);

#[derive(Copy, Clone)]
struct CopyLink {
    from: u32,
    to: u32,
    weight: u32,
}

#[derive(Copy, Clone, Default, PartialEq, Eq, PartialOrd, Ord)]
struct CopyScore {
    count: i32,
    weight: i64,
}

impl CopyScore {
    fn add(&mut self, weight: u32) {
        if weight & AVOID_LINK != 0 {
            self.count -= 1;
            self.weight -= i64::from(weight & !AVOID_LINK);
        } else {
            self.count += 1;
            self.weight += i64::from(weight);
        }
    }

    fn difference(self, old: Self) -> Self {
        Self { count: self.count - old.count, weight: self.weight - old.weight }
    }

    fn plus(self, other: Self) -> Self {
        Self { count: self.count + other.count, weight: self.weight + other.weight }
    }

    fn improves(self) -> bool {
        self.count >= 0 && self.weight >= 0 && (self.count != 0 || self.weight != 0)
    }
}

type CopyScores = SmallVec<[(u8, CopyScore); 8]>;
type RawEdit = (u32, u8, Loc, Loc, RegClass);

fn range_holders(occ: &[(Range, u32)], range: Range) -> impl Iterator<Item = u32> + '_ {
    let start = occ.partition_point(|(r, _)| r.to <= range.from);
    occ[start..].iter().take_while(move |(r, _)| r.from < range.to).map(|&(_, id)| id)
}

/// For each block, the one that weighs more than all others leading to it, or
/// `NONE`: also with only one block leading to it.
fn heaviest_ways_in(f: &RaFunc, weight: &[u32]) -> Vec<u32> {
    // The heaviest so far, its weight, and the most of the others.
    let mut found = vec![(NONE, 0u32, None::<u32>); f.blocks.len()];
    for (b, block) in f.blocks.iter().enumerate() {
        for &t in &f.succs[block.succ_start as usize..(block.succ_start + block.succ_len) as usize] {
            let (first, most, other) = &mut found[t as usize];
            if *first == b as u32 {
                continue;
            }
            if *first == NONE || weight[b] > *most {
                if *first != NONE {
                    *other = Some(*most);
                }
                (*first, *most) = (b as u32, weight[b]);
            } else {
                *other = (*other).max(Some(weight[b]));
            }
        }
    }
    found.into_iter().map(|(first, most, other)| if other.is_some_and(|o| o < most) { first } else { NONE }).collect()
}

/// The only other piece that holds this register across any of `ranges`,
/// an empty register, or `Err` for multiple holders.
fn copy_holder(occ: &[(Range, u32)], ranges: &[Range], skip: u32) -> Result<Option<u32>, ()> {
    let mut holder = None;
    let mut cursor = 0usize;
    for &range in ranges {
        if cursor >= occ.len() {
            break;
        }
        if occ[cursor].0.to <= range.from {
            cursor += occ[cursor..].partition_point(|(r, _)| r.to <= range.from);
        }
        let mut k = cursor;
        while k < occ.len() && occ[k].0.from < range.to {
            let id = occ[k].1;
            if id != skip {
                if holder.is_some_and(|h| h != id) {
                    return Err(());
                }
                holder = Some(id);
            }
            k += 1;
        }
        cursor = k;
    }
    Ok(holder)
}

/// Removes the ranges of a piece from a register's occupation list.
fn take(occ: &mut Vec<(Range, u32)>, ranges: &[Range], id: u32) {
    debug_assert!(ranges.windows(2).all(|w| w[0].from < w[1].from));
    debug_assert!(occ.windows(2).all(|w| w[0].0.from <= w[1].0.from));
    if ranges.len() <= 2 {
        for rg in ranges {
            let k = occ.partition_point(|x| x.0.from < rg.from);
            debug_assert_eq!(occ[k], (*rg, id));
            occ.remove(k);
        }
        return;
    }
    // Single linear retain pass (T4.3 `batch_take_identical`).
    let before = occ.len();
    occ.retain(|e| e.1 != id);
    debug_assert_eq!(before - occ.len(), ranges.len());
}

/// Adds the ranges of a piece to a register's occupation list.
fn put(occ: &mut Vec<(Range, u32)>, ranges: &[Range], id: u32, scratch: &mut Vec<(Range, u32)>) {
    debug_assert!(ranges.windows(2).all(|w| w[0].from < w[1].from));
    debug_assert!(occ.windows(2).all(|w| w[0].0.from <= w[1].0.from));
    if ranges.len() <= 2 {
        for rg in ranges {
            let k = occ.partition_point(|x| x.0.from < rg.from);
            occ.insert(k, (*rg, id));
        }
        return;
    }
    // Single linear sorted merge placing new entries BEFORE existing entries
    // on equal `from` (matching `partition_point`; T4.3 `batch_put_identical`).
    scratch.clear();
    scratch.reserve(occ.len() + ranges.len());
    let (mut oi, mut ri) = (0usize, 0usize);
    while oi < occ.len() && ri < ranges.len() {
        if ranges[ri].from <= occ[oi].0.from {
            scratch.push((ranges[ri], id));
            ri += 1;
        } else {
            scratch.push(occ[oi]);
            oi += 1;
        }
    }
    if oi < occ.len() {
        scratch.extend_from_slice(&occ[oi..]);
    }
    while ri < ranges.len() {
        scratch.push((ranges[ri], id));
        ri += 1;
    }
    std::mem::swap(occ, scratch);
    debug_assert!(occ.windows(2).all(|w| w[0].0.from <= w[1].0.from));
}

/// Compact active-interval entry kept inline so `allocate_bank` and
/// `try_alloc_free` avoid chasing pointers into `self.intervals` for the
/// common single-range case.
#[derive(Copy, Clone)]
struct ActiveEntry {
    id: u32,
    cur_to: u32,
    reg: u8,
    single: bool,
}

/// Compact inactive-interval entry kept inline so `allocate_bank` and
/// `try_alloc_free` avoid dereferencing `self.intervals` on non-overlapping
/// inactive intervals.
#[derive(Copy, Clone)]
struct InactiveEntry {
    id: u32,
    next_from: u32,
    reg: u8,
}

/// The register allocator. Keep one per thread: all buffers are reused.
#[derive(Default)]
pub struct RegAllocator {
    inst_block: Vec<u32>,
    /// Per block: it ends in an invoking call ([`after_invoking_call`]).
    block_unwinds: Vec<bool>,
    pred_start: Vec<u32>,
    preds: Vec<u32>,
    block_mark: Vec<u32>,
    worklist: Vec<u32>,
    /// Per entry of `RaFunc::succs`: see [`RegAllocator::find_loop_edges`].
    loop_edge: Vec<bool>,
    /// Loops, taken from the linear block order: a block that is the target
    /// of a backward edge (a `loop_edge`) heads the loop of all blocks up to the last such
    /// edge. Per block: the last block of the loop it heads (or NONE), the
    /// header of the innermost loop it is in (itself for a header), and for
    /// a header the header of the enclosing loop.
    loop_end: Vec<u32>,
    loop_inner: Vec<u32>,
    loop_parent: Vec<u32>,
    /// Per loop header: whether any non-cold block in the loop branches to two
    /// or more distinct non-cold in-loop successors (e.g. a switch / parser /
    /// VM dispatch loop where individual arms run less often than the header).
    loop_branching: Vec<bool>,
    /// Per loop header: whether a block of the loop, or of one around or
    /// inside it, has more than [`MAX_TURN_ARMS`] successors.
    loop_dispatch: Vec<bool>,
    /// Per block: true for a loop header and the linear chain of single-pred
    /// non-cold blocks directly reached from it before any in-loop branch
    /// (e.g. a VM dispatch header spine that runs on every turn).
    loop_spine: Vec<bool>,
    /// Per loop header: true when the loop is branching and has more block
    /// parameters than callee-saved integer registers, so spilling is inevitable
    /// across calls inside the loop body.
    loop_many_params: Vec<bool>,
    /// Per block in a loop: where the nearest jump back to the header of
    /// its innermost loop ends, at or after the block (or NONE).
    back_pos: Vec<u32>,
    block_start: Vec<u32>,
    /// Per block: how much a move there costs, 0 for explicitly cold blocks
    /// and 4 to the power of the loop depth (at most 4^4) otherwise: a move
    /// that runs every turn of a loop counts for more than one that runs once
    /// on its way in.
    block_weight: Vec<u32>,
    /// Per block: copy-coalescing weight. Equals `block_weight` when PGO counts
    /// are supplied or in fast mode; otherwise refines `block_weight` with static
    /// intra-loop branch-split frequencies so shallower paths outrank deeper
    /// nested arms during copy affinity hinting and recoloring.
    copy_weight: Vec<u32>,
    has_pgo: bool,
    has_loops: bool,
    vreg_weights_ready: bool,
    /// Per vreg: sum of `block_weight[b]` over register uses (plus header
    /// weight for loop-header block parameters). Populated lazily on the first
    /// `alloc_blocked` call.
    vreg_use_weight: Vec<u32>,
    /// Per vreg: maximum `block_weight[b]` over register uses.
    vreg_max_weight: Vec<u32>,
    /// Per vreg hotness flags (`VREG_LOOP_CARRIED`, `VREG_USED_IN_HEADER`,
    /// `VREG_BLOCK_ARG_ONLY`).
    vreg_hot_flags: Vec<u8>,

    def_pos: Vec<u32>,
    def_block: Vec<u32>,
    use_start: Vec<u32>,
    use_fill: Vec<u32>,
    uses: Vec<UsePos>,
    hint_preg: Vec<u8>,
    hint_vreg: Vec<u32>,
    /// For the `Def` vreg of a non-commuting `INST_REUSE_HINT` instruction
    /// (e.g. `BfmInsert` / `VecInsGpr`), the second input (`src`) vreg whose
    /// register should be avoided when `Def` cannot reuse the first input
    /// (`base`), preventing an extra scratch copy.
    reuse_avoid: Vec<u32>,
    /// Union-find over vregs joined by a block argument / parameter pair or
    /// a vreg-to-vreg move: values that cost no move when they share a
    /// register. Per root: the register the first allocated member got, and
    /// the register asked for by a fixed hint of some member.
    copy_class: Vec<u32>,
    /// Instructions that can elide a copy when two operands share a register.
    copy_insts: Vec<u32>,
    /// Copy affinities between vregs (and from vregs to fixed registers),
    /// as `(a, b, block)`: a move, a reuse hint, or a block argument and its
    /// parameter. `b` is a vreg, or `PREG_TAG | preg`.
    copy_edges: Vec<(u32, u32, u32)>,
    /// The same affinities per vreg (CSR over `copy_adj`), both directions,
    /// each weighted by the loop depth of the block where the copy runs.
    copy_adj_start: Vec<u32>,
    copy_adj: Vec<(u32, u32, u32)>,
    /// Per block passing arguments: its arguments, and the parameters of
    /// its successor (`(arg, param)` pairs, a copy of `RaFunc::args` and
    /// `RaFunc::params`), as a range of `edge_pairs`.
    edge_range: Vec<(u32, u32)>,
    edge_pairs: Vec<(u32, u32)>,
    class_pref: Vec<u8>,
    class_reg: Vec<u8>,
    last_reg: Vec<u8>,
    spill_slot: Vec<u32>,
    remat_flags: Vec<bool>,
    /// What a [`RaFunc::remat`] value gives up at a call besides the
    /// registers the call clobbers: the callee-saved ones with
    /// [`RaFunc::cheap_remat`], none otherwise (see [`CallHits`]).
    remat_call_mask: PRegSet,
    remat_keep_across_call: Vec<bool>,
    remat_base: Vec<u32>,
    remat_base_covers: Vec<bool>,
    has_remat_base: bool,
    num_slots: u32,
    /// Spill-slot width of `RegClass::Vector` in 8-byte units (`env.vector_units`).
    vector_units: u32,
    /// An unused 8-byte unit left by aligning a vector slot (or NONE).
    slot_hole: u32,
    /// Vector slot breaking vector parallel-move cycles (or NONE).
    vector_scratch_slot: u32,

    livein_start: Vec<u32>,
    livein: Vec<u32>,
    tmp_blocks: Vec<u32>,

    intervals: Vec<Interval>,
    fixed: Vec<Vec<Range>>,
    /// The fixed register can overlap its source's interval after an
    /// outgoing copy: both names refer to the same value until it is
    /// overwritten. One such range per vreg is enough for the common case.
    fixed_copy: Vec<Option<FixedCopy>>,
    /// Extra fixed ranges of the partially saved registers (calls), which
    /// only `Vector` intervals must respect.
    fixed_vec: Vec<Vec<Range>>,
    /// Shared clobber ranges for the common call convention in this function,
    /// avoiding duplicating every call's `(2*i+1, 2*i+2)` across ~40 per-reg
    /// `fixed` lists and re-scanning it per register during allocation.
    std_clobber_mask: PRegSet,
    std_vec_clobber_mask: PRegSet,
    std_clobbers: Vec<Range>,
    /// Search hints into `fixed`, `fixed_vec`, and `std_clobbers` (last slot):
    /// within a bank the allocation position only grows, and a stale hint is
    /// caught by [`seek_hint`].
    fixed_scan: Vec<u32>,
    fixed_nonempty: PRegSet,
    fixed_vec_nonempty: PRegSet,
    allocatable: PRegSet,
    /// `RaFunc::upper`, `RaFunc::upper_ok` and `RaFunc::upper_first` of the
    /// function being allocated.
    upper: PRegSet,
    upper_ok: Vec<bool>,
    upper_first: Vec<bool>,
    used_callee: PRegSet,
    callee_pairs: &'static [(PReg, PReg)],
    /// See [`RegAllocator::set_vector_scratch`].
    vector_scratch: bool,
    /// See [`RegAllocator::set_branching_loop_heuristics`].
    branching_loop_heuristics: bool,
    /// See [`RegAllocator::set_loop_spill_costs`].
    loop_spill_costs: bool,
    /// See [`RegAllocator::set_reforward`].
    reforward: bool,
    /// See [`RegAllocator::set_evict_policy`].
    evict_policy: EvictPolicy,

    unhandled: BinaryHeap<Reverse<u64>>,
    unhandled_init: Vec<u64>,
    active: Vec<ActiveEntry>,
    inactive: Vec<InactiveEntry>,
    min_active_to: u32,
    min_inactive_from: u32,

    // resolution
    child_order: Vec<u32>,
    child_starts: Vec<u32>,
    child_start: Vec<u32>,
    raw_edits: Vec<RawEdit>,
    /// Preserve the float bank's colors if recoloring adds vector cycle spills.
    before_float_recolor: Vec<(u32, u8)>,
    alternate_edits: Vec<RawEdit>,
    alternate_sequence: Vec<Edit>,
    /// Per interval piece: true when its register value is read by a transfer,
    /// spill store, or instruction operand use (populated when `has_spills`).
    piece_read: Vec<bool>,
    alternate_piece_read: Vec<bool>,
    pm_in: Vec<(Loc, Loc, RegClass)>,
    pm_work: Vec<(Loc, Loc, RegClass)>,
    pm_out: Vec<(Loc, Loc, RegClass)>,
    transfers: Vec<Transfer>,
    copy_links: Vec<CopyLink>,
    /// Per-piece affinity lists (CSR), holding (endpoint, weight).
    affinity_start: Vec<u32>,
    affinities: Vec<(u32, u32)>,
    /// Per register, the ranges it is taken (see `recolor`).
    occ: Vec<Vec<(Range, u32)>>,
    /// Scratch buffer reused by `put` for linear sorted merges into `occ[reg]`.
    occ_scratch: Vec<(Range, u32)>,
    occ_nonempty: PRegSet,
    /// Single interval per vreg when `!has_splits` (`NONE` for dead vregs).
    vreg_interval: Vec<u32>,
    /// Piece ids that have at least one copy affinity.
    copy_pieces: Vec<u32>,
    bank_count: [u32; RegClass::NUM_BANKS],
    has_splits: bool,
    has_spills: bool,
    has_vectors: bool,
    /// Fast `-O0` mode: skip loop analysis, copy coalescing/recoloring, and
    /// post-allocation reload/store optimizations.
    fast: bool,
    stat_n: u64,
    stat_active: u64,
    stat_inactive: u64,
}

impl RegAllocator {
    pub fn new() -> Self {
        Self::default()
    }

    /// Enables or disables fast `-O0` register allocation mode.
    pub fn set_fast(&mut self, fast: bool) {
        self.fast = fast;
        self.before_float_recolor.clear();
    }

    /// Allocates registers for `f`. Results go to `out` (cleared first).
    pub fn run(&mut self, f: &RaFunc, env: &RegEnv, out: &mut RaOutput) -> Result<(), String> {
        out.allocs.clear();
        out.edits.clear();
        out.dead_remat_defs.clear();
        out.num_spill_slots = 0;
        out.used = PRegSet::EMPTY;
        self.before_float_recolor.clear();
        let stats = stats_enabled();
        let now = || if stats { Some(std::time::Instant::now()) } else { None };
        let t0 = now();
        self.prepare(f, env)?;
        self.find_loops(f, env);
        if self.fast {
            self.copy_weight.clear();
            self.copy_adj_start.clear();
            self.copy_adj.clear();
        } else {
            self.compute_copy_weights(f);
            self.build_copy_adj(f.vreg_class.len());
        }
        let t1 = now();
        self.build_intervals(f, env)?;
        let t2 = now();
        for bank in 0..RegClass::NUM_BANKS {
            self.allocate_bank(bank, env)?;
        }
        let t3 = now();
        self.resolve(f, env, out)?;
        if !self.fast && forward_enabled() {
            if self.has_spills {
                let predecessors = BlockPredecessors { blocks: &self.preds, offsets: &self.pred_start };
                let has_pairs = !self.callee_pairs.is_empty();
                forward_reloads_with_preds(f, env, predecessors, Some(&self.def_pos), Some(&self.block_weight), has_pairs, out);
            }
            if out.num_spill_slots > 0 {
                sink_spill_stores_with(f, env, &self.block_weight, !self.callee_pairs.is_empty(), out);
            }
        }
        // Keep spill-slot coloring at -O0 only for large spill counts so huge
        // functions do not blow their stack frames.
        const FAST_SPILL_COLOR_THRESHOLD: u32 = 32;
        if out.num_spill_slots > if self.fast { FAST_SPILL_COLOR_THRESHOLD } else { 0 } {
            color_spill_slots(f, env, &self.block_weight, out);
            if self.reforward && !self.fast && forward_enabled() && self.has_spills {
                let predecessors = BlockPredecessors { blocks: &self.preds, offsets: &self.pred_start };
                forward_reloads_with_preds(f, env, predecessors, Some(&self.def_pos), None, !self.callee_pairs.is_empty(), out);
            }
        }
        debug_assert!(out.edits.is_sorted_by_key(|e| e.gap), "edits out of gap order");
        if edit_stats_enabled() {
            self.print_edit_stats(f, out);
        }
        let t4 = now();
        if let (Some(t0), Some(t1), Some(t2), Some(t3), Some(t4)) = (t0, t1, t2, t3, t4) {
            eprintln!(
                "ra times (ms): prepare {:.2} liveness {:.2} alloc {:.2} resolve {:.2}",
                (t1 - t0).as_secs_f64() * 1e3,
                (t2 - t1).as_secs_f64() * 1e3,
                (t3 - t2).as_secs_f64() * 1e3,
                (t4 - t3).as_secs_f64() * 1e3
            );
            eprintln!(
                "ra: {} insts {} vregs {} intervals {} allocs avg active {:.1} inactive {:.1} livein {} slots {}",
                f.insts.len(),
                f.vreg_class.len(),
                self.intervals.len(),
                self.stat_n,
                self.stat_active as f64 / self.stat_n.max(1) as f64,
                self.stat_inactive as f64 / self.stat_n.max(1) as f64,
                self.livein.len(),
                self.num_slots
            );
            self.stat_n = 0;
            self.stat_active = 0;
            self.stat_inactive = 0;
        }
        Ok(())
    }

    /// Total weight of the loads and stores of integer spill slots that the
    /// last [`RegAllocator::run`], which filled `out`, left inside loops.
    pub fn int_loop_spill_weight(&self, out: &RaOutput) -> u64 {
        if !self.has_loops || !self.has_spills {
            return 0;
        }
        let slot = |l: Loc| matches!(l, Loc::Stack(_));
        out.edits
            .iter()
            .filter(|e| e.class == RegClass::Int && e.from != e.to && (slot(e.from) || slot(e.to)))
            .map(|e| self.inst_block[e.gap as usize] as usize)
            .filter(|&b| self.loop_inner[b] != NONE)
            .map(|b| u64::from(self.block_weight[b]))
            .sum()
    }

    // ------------------------------------------------------------ prepare

    fn find_loops(&mut self, f: &RaFunc, env: &RegEnv) {
        let nb = f.blocks.len();
        self.has_loops = false;
        self.vreg_weights_ready = false;
        self.loop_end.clear();
        self.loop_end.resize(nb, NONE);
        self.loop_inner.clear();
        self.loop_inner.resize(nb, NONE);
        self.loop_parent.clear();
        self.loop_parent.resize(nb, NONE);
        self.loop_branching.clear();
        self.loop_branching.resize(nb, false);
        self.loop_dispatch.clear();
        self.loop_dispatch.resize(nb, false);
        self.block_start.clear();
        self.block_start.extend(f.blocks.iter().map(|b| 2 * b.inst_start));
        self.block_weight.clear();
        let pgo_max = if f.block_pgo.is_empty() {
            0
        } else {
            f.block_pgo
                .iter()
                .enumerate()
                .filter(|&(b, _)| !f.is_block_cold(b))
                .map(|(_, &c)| c)
                .max()
                .unwrap_or(0)
        };
        self.has_pgo = pgo_max > 0;
        if pgo_max > 0 {
            self.block_weight.extend((0..nb).map(|b| {
                if f.is_block_cold(b) {
                    0
                } else {
                    scale_pgo_weight(f.block_pgo.get(b).copied().unwrap_or(0), pgo_max)
                }
            }));
        } else if f.block_cold.is_empty() {
            self.block_weight.resize(nb, 1);
        } else {
            self.block_weight.extend((0..nb).map(|b| u32::from(!f.is_block_cold(b))));
        }
        if self.fast || !(0..nb).any(|b| f.block_succs(b).iter().any(|&s| s as usize <= b)) {
            return;
        }
        self.find_loop_edges(f);
        let mut any = false;
        for b in 0..nb {
            let bl = &f.blocks[b];
            for k in bl.succ_start as usize..(bl.succ_start + bl.succ_len) as usize {
                let e = &mut self.loop_end[f.succs[k] as usize];
                if self.loop_edge[k] && (*e == NONE || (*e as usize) < b) {
                    *e = b as u32;
                    any = true;
                }
            }
        }
        if !any {
            return;
        }
        self.has_loops = true;
        let mut stack = std::mem::take(&mut self.worklist);
        stack.clear();
        for b in 0..nb as u32 {
            while stack.last().is_some_and(|&h| self.loop_end[h as usize] < b) {
                stack.pop();
            }
            let e = self.loop_end[b as usize];
            if e != NONE {
                // Loops that overlap without nesting: widen the outer ones.
                for &h in &stack {
                    if self.loop_end[h as usize] < e {
                        self.loop_end[h as usize] = e;
                    }
                }
                self.loop_parent[b as usize] = stack.last().copied().unwrap_or(NONE);
                stack.push(b);
            }
            if f.is_block_cold(b as usize) {
                self.loop_inner[b as usize] = NONE;
                self.block_weight[b as usize] = 0;
            } else {
                self.loop_inner[b as usize] = stack.last().copied().unwrap_or(NONE);
                if pgo_max == 0 {
                    self.block_weight[b as usize] = 1 << (2 * stack.len().min(4));
                }
            }
        }
        for b in 0..nb {
            let h = self.loop_inner[b];
            if h != NONE && f.block_succs(b).len() > MAX_TURN_ARMS {
                let mut q = h;
                while q != NONE {
                    self.loop_dispatch[q as usize] = true;
                    q = self.loop_parent[q as usize];
                }
            }
            if h != NONE && !self.loop_branching[h as usize] {
                let end = self.loop_end[h as usize];
                let mut first_s = NONE;
                for &s in f.block_succs(b) {
                    if s >= h && s <= end && !f.is_block_cold(s as usize) {
                        if first_s == NONE {
                            first_s = s;
                        } else if s != first_s {
                            self.loop_branching[h as usize] = true;
                            break;
                        }
                    }
                }
            }
        }
        // The loops inside a dispatch loop run in some of its arms only.
        for h in 0..nb {
            let p = self.loop_parent[h];
            if self.loop_end[h] != NONE && p != NONE && self.loop_dispatch[p as usize] {
                self.loop_dispatch[h] = true;
            }
        }
        if self.branching_loop_heuristics {
            // Mark each loop's header spine: the header plus any single-predecessor
            // non-cold blocks sequentially entered before the loop fans out.
            self.loop_spine.clear();
            self.loop_spine.resize(nb, false);
            self.loop_many_params.clear();
            self.loop_many_params.resize(nb, false);
            let callee_int = env.allocatable[RegClass::Int.bank()]
                .iter()
                .filter(|&&r| env.callee_saved.contains(r))
                .count();
            for h in 0..nb {
                let end = self.loop_end[h];
                if end == NONE {
                    continue;
                }
                if self.loop_branching[h] && f.block_params(h).len() > callee_int {
                    self.loop_many_params[h] = true;
                }
                self.loop_spine[h] = true;
                let mut cur = h as u32;
                loop {
                    let mut uniq = NONE;
                    let mut multi = false;
                    for &s in f.block_succs(cur as usize) {
                        if s > cur && s <= end && !f.is_block_cold(s as usize) {
                            if uniq == NONE {
                                uniq = s;
                            } else if s != uniq {
                                multi = true;
                                break;
                            }
                        }
                    }
                    if multi
                        || uniq == NONE
                        || self.pred_start[uniq as usize + 1] - self.pred_start[uniq as usize] != 1
                        || self.loop_spine[uniq as usize]
                    {
                        break;
                    }
                    self.loop_spine[uniq as usize] = true;
                    cur = uniq;
                }
            }
        } else {
            self.loop_spine.clear();
            self.loop_many_params.clear();
        }
        // The nearest back edge after each block. Going backwards, the
        // back edge seen last is the nearest one (kept per header, in
        // `stack`, which is empty here and as long as the blocks).
        stack.clear();
        stack.resize(nb, NONE);
        self.back_pos.clear();
        self.back_pos.resize(nb, NONE);
        for b in (0..nb).rev() {
            let bl = &f.blocks[b];
            for k in bl.succ_start as usize..(bl.succ_start + bl.succ_len) as usize {
                if self.loop_edge[k] {
                    stack[f.succs[k] as usize] = 2 * bl.inst_end;
                }
            }
            let h = self.loop_inner[b];
            if h != NONE {
                self.back_pos[b] = stack[h as usize];
            }
        }
        stack.clear();
        self.worklist = stack;
    }

    /// Which edges (as indices into `f.succs`) close a loop in the linear
    /// block order. Not every backward edge does: a block laid out at the
    /// end because it rarely runs (a call that grows a buffer, say) jumps
    /// back to the code it left. Taken for a loop, all between the two would
    /// seem to run many times, and every loop around the place it goes back
    /// to would seem to last to the end of the function: a value would be
    /// kept from being spilled for a next turn that never comes, and
    /// reloads would be put where a loop does not start.
    ///
    /// A backward edge closes a loop when a depth-first search finds its
    /// target still open (it goes to a loop's header), or when it enters
    /// the body of a loop whose header was moved below it. A header jumped
    /// to from the rarely run blocks too ends its loop at the last of the
    /// other jumps.
    fn find_loop_edges(&mut self, f: &RaFunc) {
        let nb = f.blocks.len();
        self.loop_edge.clear();
        self.loop_edge.resize(f.succs.len(), false);
        // Depth-first search. Per block: 0 not seen, 1 open, 2 done.
        let mut state = vec![0u8; nb];
        // Per loop header, the first block that jumps back to it.
        let mut latch = vec![NONE; nb];
        let mut work: Vec<(u32, u32)> = Vec::new();
        state[0] = 1;
        work.push((0, f.blocks[0].succ_start));
        while let Some((b, k)) = work.last_mut() {
            let bl = &f.blocks[*b as usize];
            if *k == bl.succ_start + bl.succ_len {
                state[*b as usize] = 2;
                work.pop();
                continue;
            }
            let s = f.succs[*k as usize];
            if state[s as usize] == 1 && !f.is_block_cold(*b as usize) && !f.is_block_cold(s as usize) {
                self.loop_edge[*k as usize] = s <= *b;
                latch[s as usize] = latch[s as usize].min(*b);
            }
            *k += 1;
            if state[s as usize] == 0 {
                state[s as usize] = 1;
                work.push((s, f.blocks[s as usize].succ_start));
            }
        }
        // The test of a loop laid out below the body: its header, or one
        // of the few blocks right after it that only it leads to.
        let enters_body = |b: u32, s: u32| {
            let mut h = b;
            while latch[h as usize] == NONE {
                let (ps, pe) = (self.pred_start[h as usize] as usize, self.pred_start[h as usize + 1] as usize);
                if pe - ps != 1 || self.preds[ps] >= h || b - self.preds[ps] > 4 {
                    return false;
                }
                h = self.preds[ps];
            }
            (s..h).contains(&latch[h as usize])
        };
        // The first block that jumps back to where it came from; the
        // rarely run blocks are the last.
        let mut cold = NONE;
        for b in 0..nb as u32 {
            if f.is_block_cold(b as usize) {
                continue;
            }
            let bl = &f.blocks[b as usize];
            for k in bl.succ_start..bl.succ_start + bl.succ_len {
                let s = f.succs[k as usize];
                if s <= b && !self.loop_edge[k as usize] && !f.is_block_cold(s as usize) {
                    self.loop_edge[k as usize] = state[b as usize] == 0 || enters_body(b, s);
                    if !self.loop_edge[k as usize] {
                        cold = cold.min(b);
                    }
                }
            }
        }
        if cold == NONE {
            return;
        }
        for b in cold..nb as u32 {
            let bl = &f.blocks[b as usize];
            for k in bl.succ_start..bl.succ_start + bl.succ_len {
                let s = f.succs[k as usize];
                if s < cold && (latch[s as usize] < cold) {
                    self.loop_edge[k as usize] = false;
                }
            }
        }
    }

    /// Where to reload a value that waits in its slot from `lo` to a use at
    /// `u`: the start of the outermost loop that holds the use and begins at
    /// or after `lo` (edge resolution then reloads on the edges entering the
    /// loop, not on every turn), or `u` itself when there is none. Also the
    /// end of that loop (0 without one), see [`Interval::lazy_until`].
    #[inline]
    fn reload_pos(&self, lo: u32, u: u32) -> (u32, u32) {
        let u = u & !1;
        let mut h = self.loop_inner[self.inst_block[(u / 2) as usize] as usize];
        let mut best = (u, 0);
        while h != NONE {
            let hs = self.block_start[h as usize];
            if hs < lo {
                break;
            }
            if hs < u {
                let e = self.loop_end[h as usize] as usize + 1;
                best = (hs, self.block_start.get(e).copied().unwrap_or(u32::MAX));
            }
            h = self.loop_parent[h as usize];
        }
        best
    }

    fn prepare(&mut self, f: &RaFunc, env: &RegEnv) -> Result<(), String> {
        let ni = f.insts.len();
        let nb = f.blocks.len();
        let nv = f.vreg_class.len();
        self.allocatable = PRegSet::EMPTY;
        self.upper = f.upper;
        self.upper_ok.clear();
        self.upper_first.clear();
        if !f.upper.is_empty() {
            self.upper_ok.extend((0..nv).map(|v| f.upper_ok.get(v).copied().unwrap_or(false)));
            self.upper_first.extend((0..nv).map(|v| self.upper_ok[v] && f.upper_first.get(v).copied().unwrap_or(false)));
        }
        self.vector_units = env.vector_units;
        debug_assert!(matches!(self.vector_units, 2 | 4 | 8));
        for c in &env.allocatable {
            for &p in c {
                self.allocatable.insert(p);
            }
        }
        self.used_callee = PRegSet::EMPTY;

        self.inst_block.clear();
        self.inst_block.resize(ni, 0);
        self.block_unwinds.clear();
        for (b, bl) in f.blocks.iter().enumerate() {
            if bl.inst_start == bl.inst_end {
                return Err(format!("block {b} is empty"));
            }
            self.block_unwinds.push(after_invoking_call(f, b).is_some());
            for i in bl.inst_start..bl.inst_end {
                self.inst_block[i as usize] = b as u32;
            }
            if bl.arg_len > 0 {
                if bl.succ_len != 1 {
                    return Err(format!("block {b} passes arguments but has {} successors", bl.succ_len));
                }
                let s = f.succs[bl.succ_start as usize] as usize;
                if f.blocks[s].param_len != bl.arg_len {
                    return Err(format!("block {b} passes {} args to block {s} with {} params", bl.arg_len, f.blocks[s].param_len));
                }
            }
        }
        // Predecessors (CSR).
        self.pred_start.clear();
        self.pred_start.resize(nb + 1, 0);
        for &s in &f.succs {
            self.pred_start[s as usize + 1] += 1;
        }
        for b in 0..nb {
            self.pred_start[b + 1] += self.pred_start[b];
        }
        self.preds.clear();
        self.preds.resize(f.succs.len(), 0);
        self.tmp_blocks.clear();
        self.tmp_blocks.extend_from_slice(&self.pred_start[..nb]);
        for (b, bl) in f.blocks.iter().enumerate() {
            for &s in f.block_succs(b) {
                let k = &mut self.tmp_blocks[s as usize];
                self.preds[*k as usize] = b as u32;
                *k += 1;
            }
            let _ = bl;
        }
        for b in 0..nb {
            let np = self.pred_start[b + 1] - self.pred_start[b];
            if np > 1 {
                for &p in &self.preds[self.pred_start[b] as usize..self.pred_start[b + 1] as usize] {
                    if f.blocks[p as usize].succ_len > 1 {
                        return Err(format!("critical edge {p} -> {b} not split"));
                    }
                }
            }
        }

        // Defs, use counts, hints.
        self.def_pos.clear();
        self.def_pos.resize(nv, NONE);
        self.def_block.clear();
        self.def_block.resize(nv, NONE);
        self.use_start.clear();
        self.use_start.resize(nv + 1, 0);
        self.hint_preg.clear();
        self.hint_preg.resize(nv, NO_REG);
        self.hint_vreg.clear();
        self.hint_vreg.resize(nv, NONE);
        self.reuse_avoid.clear();
        self.reuse_avoid.resize(nv, NONE);
        self.copy_class.clear();
        self.copy_class.extend(0..nv as u32);
        self.copy_insts.clear();
        self.copy_edges.clear();
        self.edge_range.clear();
        self.edge_pairs.clear();
        self.class_pref.clear();
        self.class_pref.resize(nv, NO_REG);
        self.class_reg.clear();
        self.class_reg.resize(nv, NO_REG);
        self.last_reg.clear();
        self.last_reg.resize(nv, NO_REG);
        self.spill_slot.clear();
        self.spill_slot.resize(nv, NONE);
        self.num_slots = 0;
        self.slot_hole = NONE;
        self.vector_scratch_slot = NONE;
        self.remat_flags.clear();
        self.remat_flags.extend_from_slice(&f.remat);
        self.remat_call_mask = if f.cheap_remat { env.callee_saved } else { PRegSet::EMPTY };
        self.remat_keep_across_call.clear();
        if !f.remat_keep_across_call.is_empty() {
            self.remat_keep_across_call.extend_from_slice(&f.remat_keep_across_call);
        }
        self.remat_base.clear();
        self.has_remat_base = false;
        if ext_remat_enabled() && !f.remat_base.is_empty() {
            self.remat_base.resize(nv, NONE);
            for (v, &base) in f.remat_base.iter().enumerate().take(nv) {
                if base.0 != NONE
                    && base.index() < nv
                    && base.index() != v
                    && f.vreg_class[v] == RegClass::Int
                    && f.vreg_class[base.index()] == RegClass::Int
                    && !self.is_remat(v as u32)
                {
                    self.remat_base[v] = base.0;
                    self.has_remat_base = true;
                }
            }
        }

        let def = |v: VReg, pos: u32, b: u32, dp: &mut Vec<u32>, db: &mut Vec<u32>| -> Result<(), String> {
            let vi = v.index();
            if vi >= nv {
                return Err(format!("vreg {v:?} out of range"));
            }
            if dp[vi] != NONE {
                return Err(format!("vreg {v:?} defined twice"));
            }
            dp[vi] = pos;
            db[vi] = b;
            Ok(())
        };
        for (b, bl) in f.blocks.iter().enumerate() {
            for &p in f.block_params(b) {
                def(p, bl.inst_start * 2, b as u32, &mut self.def_pos, &mut self.def_block)?;
            }
            for i in bl.inst_start..bl.inst_end {
                let ops = f.inst_operands(i as usize);
                for op in ops {
                    if let Some(v) = op.reg.as_vreg() {
                        match op.kind {
                            OperandKind::Use => {
                                if v.index() >= nv {
                                    return Err(format!("vreg {v:?} out of range"));
                                }
                                self.use_start[v.index() + 1] += 1
                            }
                            OperandKind::Def => {
                                def(v, 2 * i + 1, b as u32, &mut self.def_pos, &mut self.def_block)?;
                                self.use_start[v.index() + 1] += 1
                            }
                            OperandKind::EarlyDef => {
                                def(v, 2 * i, b as u32, &mut self.def_pos, &mut self.def_block)?;
                                self.use_start[v.index() + 1] += 1
                            }
                        }
                    }
                }
                let flags = f.insts[i as usize].flags;
                if (flags & INST_IS_MOVE != 0 && ops.len() == 2 || flags & INST_REUSE_HINT != 0 && ops.len() >= 2)
                    && ops[0].kind == OperandKind::Def
                    && ops[1].kind == OperandKind::Use
                {
                    self.copy_insts.push(i);
                }
                if f.insts[i as usize].flags & INST_REUSE_HINT != 0
                    && ops.len() >= 2
                    && ops[0].kind == OperandKind::Def
                    && ops[1].kind == OperandKind::Use
                    && let (Some(dv), Some(sv)) = (ops[0].reg.as_vreg(), ops[1].reg.as_vreg())
                {
                    self.copy_edges.push((dv.0, sv.0, b as u32));
                    if self.hint_vreg[dv.index()] == NONE {
                        self.hint_vreg[dv.index()] = sv.0;
                    }
                    if f.insts[i as usize].flags & INST_REUSE_COMMUTES == 0
                        && let Some(o2) = ops.get(2)
                        && o2.kind == OperandKind::Use
                        && let Some(mv) = o2.reg.as_vreg()
                        && mv != sv
                        && f.vreg_class[dv.index()].bank() == f.vreg_class[mv.index()].bank()
                    {
                        self.reuse_avoid[dv.index()] = mv.0;
                    }
                    if f.insts[i as usize].flags & INST_REUSE_COMMUTES != 0
                        && let Some(o2) = ops.get(2)
                        && o2.kind == OperandKind::Use
                        && let Some(mv) = o2.reg.as_vreg()
                        && mv != sv
                    {
                        self.copy_edges.push((dv.0, mv.0, b as u32));
                    }
                }
                if f.insts[i as usize].flags & INST_IS_MOVE != 0 && ops.len() == 2 {
                    let (d, s) = (ops[0].reg, ops[1].reg);
                    match (d.as_vreg(), s.as_vreg()) {
                        (Some(dv), Some(sv)) => {
                            self.copy_edges.push((dv.0, sv.0, b as u32));
                            self.union_copies(dv.0, sv.0);
                            if self.hint_vreg[dv.index()] == NONE {
                                self.hint_vreg[dv.index()] = sv.0;
                            }
                            if self.hint_vreg[sv.index()] == NONE {
                                self.hint_vreg[sv.index()] = dv.0;
                            }
                        }
                        (Some(dv), None) => {
                            if self.allocatable.contains(s.to_preg()) {
                                self.copy_edges.push((dv.0, PREG_TAG | s.to_preg().0 as u32, b as u32));
                            }
                            if self.hint_preg[dv.index()] == NO_REG {
                                self.hint_preg[dv.index()] = s.to_preg().0;
                            }
                        }
                        (None, Some(sv)) => {
                            if self.allocatable.contains(d.to_preg()) {
                                self.copy_edges.push((sv.0, PREG_TAG | d.to_preg().0 as u32, b as u32));
                            }
                            if self.hint_preg[sv.index()] == NO_REG {
                                self.hint_preg[sv.index()] = d.to_preg().0;
                            }
                        }
                        _ => {}
                    }
                }
            }
            for &a in f.block_args(b) {
                self.use_start[a.index() + 1] += 1;
            }
            self.edge_range.push((self.edge_pairs.len() as u32, 0));
            if bl.arg_len > 0 {
                let s = f.succs[bl.succ_start as usize] as usize;
                self.edge_pairs.extend(f.block_args(b).iter().zip(f.block_params(s)).map(|(a, p)| (a.0, p.0)));
                self.edge_range[b].1 = bl.arg_len;
                for (&a, &p) in f.block_args(b).iter().zip(f.block_params(s)) {
                    self.copy_edges.push((a.0, p.0, b as u32));
                    self.union_copies(a.0, p.0);
                    if self.hint_vreg[p.index()] == NONE {
                        self.hint_vreg[p.index()] = a.0;
                    }
                    if self.hint_vreg[a.index()] == NONE {
                        self.hint_vreg[a.index()] = p.0;
                    }
                }
            }
        }
        for v in 0..nv {
            self.use_start[v + 1] += self.use_start[v];
            // A parent always has a smaller index (see `union_copies`):
            // in index order, every vreg points straight at its root.
            let p = self.copy_class[v] as usize;
            self.copy_class[v] = self.copy_class[p];
            let h = self.hint_preg[v];
            if h != NO_REG {
                let r = self.class_root(v as u32) as usize;
                if self.class_pref[r] == NO_REG {
                    self.class_pref[r] = h;
                }
            }
        }
        self.uses.clear();
        self.uses.resize(self.use_start[nv] as usize, 0);
        self.use_fill.clear();
        self.use_fill.extend_from_slice(&self.use_start[..nv]);
        for (b, bl) in f.blocks.iter().enumerate() {
            for i in bl.inst_start..bl.inst_end {
                for op in f.inst_operands(i as usize) {
                    if let Some(v) = op.reg.as_vreg() {
                        let pos = if op.kind == OperandKind::Def { 2 * i + 1 } else { 2 * i };
                        let k = &mut self.use_fill[v.index()];
                        self.uses[*k as usize] = pos << 1 | 1;
                        *k += 1;
                    }
                }
            }
            let term = bl.inst_end - 1;
            for &a in f.block_args(b) {
                let k = &mut self.use_fill[a.index()];
                self.uses[*k as usize] = (2 * term) << 1;
                *k += 1;
            }
        }
        Ok(())
    }

    #[inline]
    fn block_start_pos(f: &RaFunc, b: u32) -> u32 {
        f.blocks[b as usize].inst_start * 2
    }
    #[inline]
    fn block_end_pos(f: &RaFunc, b: u32) -> u32 {
        f.blocks[b as usize].inst_end * 2
    }

    // ----------------------------------------------------------- liveness

    /// Dense-liveness cliff threshold (`non_local_vregs * num_blocks`).
    /// Above this product, `build_intervals` switches from per-vreg backward
    /// BFS to a word-parallel `u64` bitset backward worklist (certified
    /// identical by T4.2 `converged_unique`).
    const DENSE_LIVENESS_THRESHOLD: usize = 1 << 22;

    #[inline]
    fn push_vreg_interval(&mut self, f: &RaFunc, v: usize, ranges: SmallVec<[Range; 2]>) {
        let class = f.vreg_class[v];
        self.has_vectors |= class == RegClass::Vector;
        self.bank_count[class.bank()] += 1;
        let id = self.intervals.len() as u32;
        self.vreg_interval[v] = id;
        self.intervals.push(Interval {
            vreg: v as u32,
            class,
            ranges,
            use_range: self.use_start[v]..self.use_start[v + 1],
            reg: NO_REG,
            spilled: false,
            lazy_until: 0,
            scan: 0,
        });
    }

    fn push_local_or_dead_vreg(&mut self, f: &RaFunc, v: usize, contiguous_blocks: bool) -> Result<(), String> {
        let us = self.use_start[v] as usize..self.use_start[v + 1] as usize;
        let dp = self.def_pos[v];
        if dp == NONE {
            if !us.is_empty() {
                return Err(format!("vreg %{v} used but never defined"));
            }
            return Ok(());
        }
        let db = self.def_block[v];
        if us.is_empty()
            && dp == Self::block_start_pos(f, db)
            && f.block_params(db as usize).iter().any(|p| p.index() == v)
        {
            return Ok(());
        }
        let uses_sorted = &self.uses[us];
        let mut ranges: SmallVec<[Range; 2]> = SmallVec::new();
        if uses_sorted.is_empty() {
            ranges.push(Range { from: dp, to: dp + 1 });
        } else {
            debug_assert!(contiguous_blocks);
            if uses_sorted.iter().any(|&u| (u >> 1) < dp) {
                return Err(format!("vreg %{v} used before its definition"));
            }
            let last_pos = uses_sorted[uses_sorted.len() - 1] >> 1;
            ranges.push(Range { from: dp, to: last_pos + 1 });
        }
        self.push_vreg_interval(f, v, ranges);
        Ok(())
    }

    fn build_intervals_bitset(&mut self, f: &RaFunc, contiguous_blocks: bool, non_local: &[u32]) -> Result<(), String> {
        const MAX_CHUNK_WORDS: usize = 64; // 4096 vregs per bitset chunk
        const TARGET_LIVE_WORDS: usize = 1 << 18; // ~2 MiB per bitset
        let nb = f.blocks.len();
        let nv = f.vreg_class.len();
        let chunk_words = (TARGET_LIVE_WORDS / nb.max(1)).clamp(1, MAX_CHUNK_WORDS);
        let chunk_vregs = chunk_words * 64;

        let mut live_in: Vec<u64> = Vec::new();
        let mut kill: Vec<u64> = Vec::new();
        let mut live_out_buf: Vec<u64> = Vec::new();
        let mut in_worklist = vec![false; nb];
        let mut use_before_def: Vec<bool> = Vec::new();
        let mut chunk_offsets: Vec<u32> = Vec::new();
        let mut chunk_fill: Vec<u32> = Vec::new();
        let mut chunk_livein: Vec<u32> = Vec::new();

        let mut v_cursor = 0usize;
        for chunk in non_local.chunks(chunk_vregs) {
            let chunk_len = chunk.len();
            let words = chunk_len.div_ceil(64);
            live_in.clear();
            live_in.resize(nb * words, 0);
            kill.clear();
            kill.resize(nb * words, 0);
            live_out_buf.resize(words, 0);
            use_before_def.clear();
            use_before_def.resize(chunk_len, false);

            for (idx, &v) in chunk.iter().enumerate() {
                let vu = v as usize;
                let db = self.def_block[vu];
                let dp = self.def_pos[vu];
                let w_idx = idx >> 6;
                let mask = 1u64 << (idx & 63);
                kill[db as usize * words + w_idx] |= mask;
                let us = self.use_start[vu] as usize..self.use_start[vu + 1] as usize;
                let mut last_ub = NONE;
                for k in us {
                    let pos = self.uses[k] >> 1;
                    let ub = self.inst_block[(pos / 2) as usize];
                    if ub == db {
                        if pos < dp {
                            use_before_def[idx] = true;
                        }
                        continue;
                    }
                    if ub != last_ub {
                        last_ub = ub;
                        live_in[ub as usize * words + w_idx] |= mask;
                    }
                }
            }

            // Word-parallel backward worklist seeded so blocks pop in reverse
            // block order (certified identical to per-vreg BFS by T4.2 `converged_unique`).
            self.worklist.clear();
            self.worklist.extend(0..nb as u32);
            in_worklist.fill(true);
            while let Some(b) = self.worklist.pop() {
                let bu = b as usize;
                in_worklist[bu] = false;
                let succs = f.block_succs(bu);
                if succs.is_empty() {
                    continue;
                }
                let base = bu * words;
                let mut changed = false;
                if succs.len() == 1 {
                    let sbase = succs[0] as usize * words;
                    for k in 0..words {
                        let old = live_in[base + k];
                        let new = old | (live_in[sbase + k] & !kill[base + k]);
                        changed |= new != old;
                        live_in[base + k] = new;
                    }
                } else {
                    live_out_buf.fill(0);
                    for &s in succs {
                        let sbase = s as usize * words;
                        for k in 0..words {
                            live_out_buf[k] |= live_in[sbase + k];
                        }
                    }
                    for k in 0..words {
                        let old = live_in[base + k];
                        let new = old | (live_out_buf[k] & !kill[base + k]);
                        changed |= new != old;
                        live_in[base + k] = new;
                    }
                }
                if changed {
                    for pi in self.pred_start[bu]..self.pred_start[bu + 1] {
                        let p = self.preds[pi as usize];
                        let pu = p as usize;
                        if pu != bu && !in_worklist[pu] {
                            in_worklist[pu] = true;
                            self.worklist.push(p);
                        }
                    }
                }
            }

            // Extract per-vreg live-in blocks in ascending block order via 2-pass CSR.
            chunk_offsets.clear();
            chunk_offsets.resize(chunk_len + 1, 0);
            for b in 0..nb {
                let base = b * words;
                for w in 0..words {
                    let mut bits = live_in[base + w];
                    while bits != 0 {
                        let tz = bits.trailing_zeros() as usize;
                        chunk_offsets[w * 64 + tz + 1] += 1;
                        bits &= bits - 1;
                    }
                }
            }
            for i in 0..chunk_len {
                chunk_offsets[i + 1] += chunk_offsets[i];
            }
            let total = chunk_offsets[chunk_len] as usize;
            chunk_livein.resize(total, 0);
            chunk_fill.clear();
            chunk_fill.extend_from_slice(&chunk_offsets[..chunk_len]);
            for b in 0..nb {
                let base = b * words;
                for w in 0..words {
                    let mut bits = live_in[base + w];
                    while bits != 0 {
                        let tz = bits.trailing_zeros() as usize;
                        let idx = w * 64 + tz;
                        let dst = &mut chunk_fill[idx];
                        chunk_livein[*dst as usize] = b as u32;
                        *dst += 1;
                        bits &= bits - 1;
                    }
                }
            }

            let mut ci = 0usize;
            let end_v = chunk[chunk_len - 1] as usize;
            while v_cursor <= end_v {
                let v = v_cursor;
                v_cursor += 1;
                self.livein_start[v] = self.livein.len() as u32;
                if ci < chunk_len && chunk[ci] as usize == v {
                    let idx = ci;
                    ci += 1;
                    if use_before_def[idx] {
                        return Err(format!("vreg %{v} used before its definition"));
                    }
                    let db = self.def_block[v];
                    let dp = self.def_pos[v];
                    let w_idx = idx >> 6;
                    let mask = 1u64 << (idx & 63);
                    if db != 0 && (live_in[w_idx] & mask) != 0 {
                        return Err(format!("vreg %{v} is live into the entry block (use not dominated by its def)"));
                    }
                    let us = self.use_start[v] as usize..self.use_start[v + 1] as usize;
                    let uses_sorted = &self.uses[us];
                    let mut ranges: SmallVec<[Range; 2]> = SmallVec::new();
                    let li_slice = &chunk_livein[chunk_offsets[idx] as usize..chunk_offsets[idx + 1] as usize];
                    if li_slice.is_empty() {
                        let to = uses_sorted.last().map_or(dp, |&u| (u >> 1).max(dp)) + 1;
                        ranges.push(Range { from: dp, to });
                    } else {
                        debug_assert_eq!(live_in[db as usize * words + w_idx] & mask, 0);
                        self.livein.extend_from_slice(li_slice);
                        let live_out = |b: u32| {
                            f.block_succs(b as usize)
                                .iter()
                                .any(|&s| (live_in[s as usize * words + w_idx] & mask) != 0)
                        };
                        let mut ui = 0usize;
                        let ulen = uses_sorted.len();
                        let mut emit_block = |b: u32| {
                            let from = if b == db { dp } else { Self::block_start_pos(f, b) };
                            let to = if live_out(b) {
                                Self::block_end_pos(f, b)
                            } else {
                                let bstart = Self::block_start_pos(f, b);
                                let bend = Self::block_end_pos(f, b);
                                while ui < ulen && (uses_sorted[ui] >> 1) < bend {
                                    ui += 1;
                                }
                                let last = if ui > 0 {
                                    let p = uses_sorted[ui - 1] >> 1;
                                    if p >= bstart { Some(p) } else { None }
                                } else {
                                    None
                                };
                                last.unwrap_or(from).max(from) + 1
                            };
                            if let Some(last) = ranges.last_mut()
                                && last.to >= from
                            {
                                last.to = last.to.max(to);
                                return;
                            }
                            ranges.push(Range { from, to });
                        };
                        let mut db_done = false;
                        for &b in li_slice {
                            if !db_done && db < b {
                                emit_block(db);
                                db_done = true;
                            }
                            emit_block(b);
                        }
                        if !db_done {
                            emit_block(db);
                        }
                    }
                    self.push_vreg_interval(f, v, ranges);
                } else {
                    self.push_local_or_dead_vreg(f, v, contiguous_blocks)?;
                }
            }
        }
        while v_cursor < nv {
            let v = v_cursor;
            v_cursor += 1;
            self.livein_start[v] = self.livein.len() as u32;
            self.push_local_or_dead_vreg(f, v, contiguous_blocks)?;
        }
        self.livein_start[nv] = self.livein.len() as u32;
        Ok(())
    }

    fn build_intervals(&mut self, f: &RaFunc, env: &RegEnv) -> Result<(), String> {
        self.build_intervals_with_threshold(f, env, Self::DENSE_LIVENESS_THRESHOLD)
    }

    fn build_intervals_with_threshold(&mut self, f: &RaFunc, env: &RegEnv, dense_threshold: usize) -> Result<(), String> {
        let nb = f.blocks.len();
        let nv = f.vreg_class.len();
        self.intervals.clear();
        self.vreg_interval.clear();
        self.vreg_interval.resize(nv, NONE);
        self.bank_count = [0; RegClass::NUM_BANKS];
        self.has_splits = false;
        self.has_spills = false;
        self.has_vectors = false;
        // Per-vreg live-in block lists (CSR, indexed by vreg).
        self.livein_start.clear();
        self.livein_start.resize(nv + 1, 0);
        self.livein.clear();

        if nb == 1 && f.succs.is_empty() {
            for v in 0..nv {
                let us = self.use_start[v] as usize..self.use_start[v + 1] as usize;
                let dp = self.def_pos[v];
                if dp == NONE {
                    if !us.is_empty() {
                        return Err(format!("vreg %{v} used but never defined"));
                    }
                    continue;
                }
                if us.is_empty() && dp == 0 && f.block_params(0).iter().any(|p| p.index() == v) {
                    continue;
                }
                let uses_sorted = &self.uses[us.clone()];
                if uses_sorted.iter().any(|&u| (u >> 1) < dp) {
                    return Err(format!("vreg %{v} used before its definition"));
                }
                let to = uses_sorted.last().map_or(dp, |&u| (u >> 1).max(dp)) + 1;
                let mut ranges: SmallVec<[Range; 2]> = SmallVec::new();
                ranges.push(Range { from: dp, to });
                self.push_vreg_interval(f, v, ranges);
            }
        } else {
            let contiguous_blocks = f.blocks.windows(2).all(|w| w[0].inst_end == w[1].inst_start);
            let mut non_local: Vec<u32> = Vec::new();
            let use_bitset = if nv.saturating_mul(nb) > dense_threshold {
                for v in 0..nv {
                    let dp = self.def_pos[v];
                    if dp == NONE {
                        continue;
                    }
                    let us = self.use_start[v] as usize..self.use_start[v + 1] as usize;
                    if us.is_empty() {
                        continue;
                    }
                    if contiguous_blocks {
                        let uses_sorted = &self.uses[us];
                        let first_pos = uses_sorted[0] >> 1;
                        let last_pos = uses_sorted[uses_sorted.len() - 1] >> 1;
                        if first_pos >= dp && last_pos < Self::block_end_pos(f, self.def_block[v]) {
                            continue;
                        }
                    }
                    non_local.push(v as u32);
                }
                !non_local.is_empty() && non_local.len().saturating_mul(nb) > dense_threshold
            } else {
                false
            };

            if use_bitset {
                self.build_intervals_bitset(f, contiguous_blocks, &non_local)?;
            } else {
                self.block_mark.clear();
                self.block_mark.resize(nb, NONE);
                for v in 0..nv {
                    self.livein_start[v] = self.livein.len() as u32;
                    let us = self.use_start[v] as usize..self.use_start[v + 1] as usize;
                    let dp = self.def_pos[v];
                    if dp == NONE {
                        if !us.is_empty() {
                            return Err(format!("vreg %{v} used but never defined"));
                        }
                        continue;
                    }
                    let db = self.def_block[v];
                    if us.is_empty() && dp == Self::block_start_pos(f, db) && f.block_params(db as usize).iter().any(|p| p.index() == v) {
                        continue; // dead block parameter: no interval needed
                    }
                    let uses_sorted = &self.uses[us.clone()];
                    let mut ranges: SmallVec<[Range; 2]> = SmallVec::new();
                    // Fast path: when blocks are laid out sequentially, a vreg whose
                    // first and last uses lie in `[dp, db_end)` is strictly local to `db`.
                    if contiguous_blocks {
                        if uses_sorted.is_empty() {
                            ranges.push(Range { from: dp, to: dp + 1 });
                            self.push_vreg_interval(f, v, ranges);
                            continue;
                        }
                        let first_pos = uses_sorted[0] >> 1;
                        let last_pos = uses_sorted[uses_sorted.len() - 1] >> 1;
                        if first_pos >= dp && last_pos < Self::block_end_pos(f, db) {
                            // A def can precede a same-instruction use in operand order.
                            if uses_sorted.iter().any(|&u| (u >> 1) < dp) {
                                return Err(format!("vreg %{v} used before its definition"));
                            }
                            ranges.push(Range { from: dp, to: last_pos + 1 });
                            self.push_vreg_interval(f, v, ranges);
                            continue;
                        }
                    }
                    let stamp = v as u32;
                    self.tmp_blocks.clear();
                    self.worklist.clear();
                    let mut last_ub = NONE;
                    for k in us.clone() {
                        let pos = self.uses[k] >> 1;
                        let ub = self.inst_block[(pos / 2) as usize];
                        if ub == db {
                            if pos >= dp {
                                continue;
                            }
                            return Err(format!("vreg %{v} used before its definition"));
                        }
                        if ub != last_ub {
                            last_ub = ub;
                            if self.block_mark[ub as usize] != stamp {
                                self.block_mark[ub as usize] = stamp;
                                self.tmp_blocks.push(ub);
                                self.worklist.push(ub);
                            }
                        }
                    }
                    while let Some(b) = self.worklist.pop() {
                        if b as usize == 0 && db != 0 {
                            return Err(format!("vreg %{v} is live into the entry block (use not dominated by its def)"));
                        }
                        for pi in self.pred_start[b as usize]..self.pred_start[b as usize + 1] {
                            let p = self.preds[pi as usize];
                            if p == db {
                                continue;
                            }
                            if self.block_mark[p as usize] != stamp {
                                self.block_mark[p as usize] = stamp;
                                self.tmp_blocks.push(p);
                                self.worklist.push(p);
                            }
                        }
                    }
                    // Ranges.
                    if self.tmp_blocks.is_empty() {
                        let to = uses_sorted.last().map_or(dp, |&u| (u >> 1).max(dp)) + 1;
                        ranges.push(Range { from: dp, to });
                    } else {
                        if self.block_mark[db as usize] == stamp {
                            return Err(format!("vreg %{v} live-in at its own definition block"));
                        }
                        let mark = &self.block_mark;
                        let live_out = |b: u32| f.block_succs(b as usize).iter().any(|&s| mark[s as usize] == stamp);
                        match self.tmp_blocks.len() {
                            0 | 1 => {}
                            2 => {
                                if self.tmp_blocks[0] > self.tmp_blocks[1] {
                                    self.tmp_blocks.swap(0, 1);
                                }
                            }
                            _ => self.tmp_blocks.sort_unstable(),
                        }
                        self.livein.extend_from_slice(&self.tmp_blocks);
                        // Visit `db` and `self.tmp_blocks` in block order without shifting
                        // `tmp_blocks`, advancing a monotonic cursor over `uses_sorted`.
                        let mut ui = 0usize;
                        let ulen = uses_sorted.len();
                        let mut emit_block = |b: u32| {
                            let from = if b == db { dp } else { Self::block_start_pos(f, b) };
                            let to = if live_out(b) {
                                Self::block_end_pos(f, b)
                            } else {
                                let bstart = Self::block_start_pos(f, b);
                                let bend = Self::block_end_pos(f, b);
                                while ui < ulen && (uses_sorted[ui] >> 1) < bend {
                                    ui += 1;
                                }
                                let last = if ui > 0 {
                                    let p = uses_sorted[ui - 1] >> 1;
                                    if p >= bstart { Some(p) } else { None }
                                } else {
                                    None
                                };
                                last.unwrap_or(from).max(from) + 1
                            };
                            if let Some(last) = ranges.last_mut()
                                && last.to >= from
                            {
                                last.to = last.to.max(to);
                                return;
                            }
                            ranges.push(Range { from, to });
                        };
                        let mut db_done = false;
                        for &b in &self.tmp_blocks {
                            if !db_done && db < b {
                                emit_block(db);
                                db_done = true;
                            }
                            emit_block(b);
                        }
                        if !db_done {
                            emit_block(db);
                        }
                    }
                    self.push_vreg_interval(f, v, ranges);
                }
                self.livein_start[nv] = self.livein.len() as u32;
            }
        }

        self.remat_base_covers.clear();
        if self.has_remat_base {
            self.remat_base_covers.resize(nv, false);
            for v in 0..nv {
                let base = self.remat_base[v];
                if base == NONE {
                    continue;
                }
                let vi = self.vreg_interval[v];
                let bi = self.vreg_interval[base as usize];
                if vi == NONE || bi == NONE {
                    self.remat_base[v] = NONE;
                    continue;
                }
                let bp = self.def_pos[base as usize];
                if bp == NONE || self.intervals[vi as usize].covers(bp) {
                    // Belt-and-suspenders SSA guard: never rematerialize `v`
                    // if `v` is somehow live across `base`'s definition.
                    self.remat_base[v] = NONE;
                    continue;
                }
                let bit = &self.intervals[bi as usize];
                let uses = &self.uses[self.use_start[v] as usize..self.use_start[v + 1] as usize];
                let all_covered = !uses.is_empty()
                    && uses.iter().all(|&u| {
                        let p = u >> 1;
                        bit.covers(p)
                    });
                self.remat_base_covers[v] = all_covered;
            }
        }

        // Fixed (physical register) ranges.
        if self.fixed.len() < PREG_LIMIT as usize {
            self.fixed.resize_with(PREG_LIMIT as usize, Vec::new);
            self.fixed_vec.resize_with(PREG_LIMIT as usize, Vec::new);
        }
        for p in self.fixed_nonempty.iter() {
            self.fixed[p.index()].clear();
        }
        for p in self.fixed_vec_nonempty.iter() {
            self.fixed_vec[p.index()].clear();
        }
        self.fixed_scan.clear();
        self.fixed_scan.resize(2 * PREG_LIMIT as usize + 1, 0);
        self.fixed_copy.clear();
        self.fixed_copy.resize(nv, None);
        self.fixed_nonempty = PRegSet::EMPTY;
        self.fixed_vec_nonempty = PRegSet::EMPTY;
        self.std_clobber_mask = PRegSet::EMPTY;
        self.std_vec_clobber_mask = PRegSet::EMPTY;
        self.std_clobbers.clear();
        let pv_alloc = if self.has_vectors { env.partially_saved.intersect(self.allocatable) } else { PRegSet::EMPTY };
        let mut pending: [u32; PREG_LIMIT as usize] = [NONE; PREG_LIMIT as usize];
        let mut touched: SmallVec<[u8; 16]> = SmallVec::new();
        for bl in f.blocks.iter().rev() {
            let mut next_clobber = 2 * bl.inst_end;
            for i in (bl.inst_start..bl.inst_end).rev() {
                let ops = f.inst_operands(i as usize);
                let ri = &f.insts[i as usize];
                if ri.clobber != NO_CLOBBER {
                    next_clobber = 2 * i + 1;
                    let cl = f.clobbers[ri.clobber as usize];
                    let cl_alloc = cl.intersect(self.allocatable);
                    let vec_cl = PRegSet([pv_alloc.0[0] & !cl.0[0], pv_alloc.0[1] & !cl.0[1]]);
                    if !cl_alloc.is_empty() || !vec_cl.is_empty() {
                        if self.std_clobbers.is_empty() {
                            self.std_clobber_mask = cl_alloc;
                            self.std_vec_clobber_mask = vec_cl;
                        }
                        if cl_alloc == self.std_clobber_mask && vec_cl == self.std_vec_clobber_mask {
                            self.std_clobbers.push(Range { from: 2 * i + 1, to: 2 * i + 2 });
                        } else {
                            self.fixed_nonempty = self.fixed_nonempty.union(cl_alloc);
                            for p in cl_alloc.iter() {
                                self.fixed[p.index()].push(Range { from: 2 * i + 1, to: 2 * i + 2 });
                            }
                            if !vec_cl.is_empty() {
                                self.fixed_vec_nonempty = self.fixed_vec_nonempty.union(vec_cl);
                                for p in vec_cl.iter() {
                                    self.fixed_vec[p.index()].push(Range { from: 2 * i + 1, to: 2 * i + 2 });
                                }
                            }
                        }
                    }
                }
                for op in ops {
                    let Some(p) = op.reg.as_preg() else { continue };
                    if !self.allocatable.contains(p) {
                        continue;
                    }
                    let from = match op.kind {
                        OperandKind::Use => continue,
                        OperandKind::Def => 2 * i + 1,
                        OperandKind::EarlyDef => 2 * i,
                    };
                    let pe = std::mem::replace(&mut pending[p.index()], NONE);
                    let to = if pe == NONE { from + 1 } else { pe };
                    self.fixed[p.index()].push(Range { from, to });
                    self.fixed_nonempty.insert(p);
                    if ri.flags & INST_IS_MOVE != 0
                        && let [dst, src] = ops
                        && dst.kind == OperandKind::Def
                        && src.kind == OperandKind::Use
                        && let Some(v) = src.reg.as_vreg()
                        && f.vreg_class[v.index()] != RegClass::Vector
                        && self.uses[self.use_start[v.index() + 1] as usize - 1] >> 1 >= from
                    {
                        // The last fixed read and the next call each bound
                        // the range in which the names hold the same value.
                        let to = to.min(next_clobber);
                        if from < to && self.fixed_copy[v.index()].is_none_or(|c| c.range.from >= 2 * bl.inst_end) {
                            self.fixed_copy[v.index()] = Some(FixedCopy { reg: p, range: Range { from, to } });
                        }
                    }
                }
                for op in ops {
                    let Some(p) = op.reg.as_preg() else { continue };
                    if op.kind != OperandKind::Use || !self.allocatable.contains(p) {
                        continue;
                    }
                    if pending[p.index()] == NONE {
                        pending[p.index()] = 2 * i + 1;
                        touched.push(p.0);
                    }
                }
            }
            for &p in &touched {
                let pe = std::mem::replace(&mut pending[p as usize], NONE);
                if pe != NONE {
                    self.fixed[p as usize].push(Range { from: bl.inst_start * 2, to: pe });
                    self.fixed_nonempty.insert(PReg(p));
                }
            }
            touched.clear();
        }
        let coalesce = |v: &mut Vec<Range>| {
            if v.len() > 1 {
                v.reverse();
                if !v.windows(2).all(|w| w[0].from <= w[1].from) {
                    v.sort_unstable_by_key(|r| r.from);
                }
                let mut w = 0;
                for r in 1..v.len() {
                    if v[r].from <= v[w].to {
                        v[w].to = v[w].to.max(v[r].to);
                    } else {
                        w += 1;
                        v[w] = v[r];
                    }
                }
                v.truncate(w + 1);
            }
        };
        self.std_clobbers.reverse();
        for p in self.fixed_nonempty.iter() {
            coalesce(&mut self.fixed[p.index()]);
        }
        for p in self.fixed_vec_nonempty.iter() {
            coalesce(&mut self.fixed_vec[p.index()]);
        }
        Ok(())
    }

    // --------------------------------------------------------- allocation

    /// Computes static CFG-refined block weights for copy coalescing and
    /// recoloring. When PGO counts are available, uses `block_weight` verbatim.
    /// Otherwise, splits each loop's base weight across non-cold non-exit
    /// branches in topological order over intra-loop DAG edges so shallower
    /// branches outrank deeper nested arms (for example in cascading if/else
    /// chains like UTF-8 or varint decoding). An exit takes no share, see
    /// [`Self::count_staying_succs`].
    fn compute_copy_weights(&mut self, f: &RaFunc) {
        let nb = f.blocks.len();
        self.copy_weight.clear();
        if self.has_pgo || nb <= 1 || !f.blocks.iter().any(|b| b.succ_len > 1) {
            self.copy_weight.extend_from_slice(&self.block_weight);
            return;
        }
        // `block_weight[b]` is `1 << (2 * depth)` for non-cold blocks (depth <= 4).
        // `cap(b) = 16 * bw^2 = 16 << (4 * depth)` gives 4 bits of branch-split
        // resolution inside each loop while preserving strict loop-depth hierarchy
        // and staying far below `AVOID_LINK` (`1 << 31`).
        let cap_of = |b: usize| -> u32 {
            if f.is_block_cold(b) {
                0
            } else {
                let bw = self.block_weight[b];
                bw.saturating_mul(bw).saturating_mul(16)
            }
        };
        let is_dag_edge = |b: usize, k: usize, s: usize| -> bool {
            !f.is_block_cold(b)
                && !f.is_block_cold(s)
                && s != b
                && !(self.has_loops && self.loop_edge[k])
                && self.loop_end[s] == NONE
                && self.loop_inner[s] == self.loop_inner[b]
        };

        let mut in_deg = vec![0u32; nb];
        for (b, bl) in f.blocks.iter().enumerate() {
            let start = bl.succ_start as usize;
            let end = (bl.succ_start + bl.succ_len) as usize;
            for (off, &succ) in f.succs[start..end].iter().enumerate() {
                let s = succ as usize;
                if is_dag_edge(b, start + off, s) {
                    in_deg[s] += 1;
                }
            }
        }

        let n_stay = self.count_staying_succs(f);
        self.copy_weight.resize(nb, 0);
        let mut queue = std::mem::take(&mut self.tmp_blocks);
        queue.clear();
        for (b, deg) in in_deg.iter().enumerate() {
            if !f.is_block_cold(b) && *deg == 0 {
                self.copy_weight[b] = cap_of(b);
                queue.push(b as u32);
            }
        }
        let mut head = 0usize;
        while head < queue.len() {
            let b = queue[head] as usize;
            head += 1;
            let fb = self.copy_weight[b];
            let bl = &f.blocks[b];
            let start = bl.succ_start as usize;
            let end = (bl.succ_start + bl.succ_len) as usize;
            let share = fb.checked_div(n_stay[b]).map_or(0, |q| q.max(1));
            for (off, &succ) in f.succs[start..end].iter().enumerate() {
                let s = succ as usize;
                if is_dag_edge(b, start + off, s) {
                    self.copy_weight[s] = self.copy_weight[s].saturating_add(share).min(cap_of(s));
                    in_deg[s] -= 1;
                    if in_deg[s] == 0 {
                        queue.push(s as u32);
                    }
                }
            }
        }
        self.tmp_blocks = queue;
        for (b, w) in self.copy_weight.iter_mut().enumerate() {
            if !f.is_block_cold(b) && *w == 0 {
                *w = cap_of(b);
            }
        }
    }

    /// Per block: how many of its edges share its frequency in
    /// [`Self::compute_copy_weights`]. In a loop these are the edges that can
    /// come back to its header. The place of a block does not tell: the edge
    /// block of an exit, or a whole path that returns, is laid out among the
    /// blocks of the loop it leaves.
    ///
    /// Goes through the blocks backwards, so that all but the edges to a
    /// block above know which loops their target comes back to. Loops nest by
    /// position: of two loops around a block, the inner one has the higher
    /// header. Loops are kept as header + 1, and 0 is no loop.
    fn count_staying_succs(&self, f: &RaFunc) -> Vec<u32> {
        let nb = f.blocks.len();
        let mut n_stay = vec![0u32; nb];
        // Per block, the innermost loop it can come back to.
        let mut inner = vec![0u32; nb];
        // Per loop header, the next loop out that its blocks come back to.
        let mut outer = vec![0u32; nb];
        for b in (0..nb).rev() {
            if f.is_block_cold(b) {
                continue;
            }
            let bl = &f.blocks[b];
            for k in bl.succ_start as usize..(bl.succ_start + bl.succ_len) as usize {
                let s = f.succs[k] as usize;
                if f.is_block_cold(s) {
                    continue;
                }
                let mut t = if s > b {
                    inner[s]
                } else if self.has_loops && self.loop_edge[k] {
                    s as u32 + 1
                } else {
                    self.loop_inner[s].wrapping_add(1)
                };
                // The edge enters the loops that start below it.
                while t > b as u32 + 1 {
                    t = outer[t as usize - 1];
                }
                let (mut hi, mut lo) = (inner[b].max(t), inner[b].min(t));
                if t > inner[b] {
                    inner[b] = t;
                    n_stay[b] = 0;
                }
                if t == inner[b] && self.block_weight[s] >= self.block_weight[b] {
                    n_stay[b] += 1;
                }
                // What comes back to both loops makes the outer one hold the
                // inner one.
                while lo != 0 && lo != hi {
                    let o = &mut outer[hi as usize - 1];
                    (hi, lo) = ((*o).max(lo), (*o).min(lo));
                    *o = hi;
                }
            }
        }
        n_stay
    }

    /// Indexes `copy_edges` per vreg, weighted by block (loop depth and branch frequency).
    fn build_copy_adj(&mut self, nv: usize) {
        self.copy_adj_start.clear();
        self.copy_adj_start.resize(nv + 1, 0);
        self.copy_adj.clear();
        if self.copy_edges.is_empty() {
            return;
        }
        for &(a, b, _) in &self.copy_edges {
            self.copy_adj_start[a as usize + 1] += 1;
            if b & PREG_TAG == 0 {
                self.copy_adj_start[b as usize + 1] += 1;
            }
        }
        for v in 0..nv {
            self.copy_adj_start[v + 1] += self.copy_adj_start[v];
        }
        self.copy_adj.resize(self.copy_adj_start[nv] as usize, (0, 0, 0));
        let mut fill = std::mem::take(&mut self.tmp_blocks);
        fill.clear();
        fill.extend_from_slice(&self.copy_adj_start[..nv]);
        for &(a, b, blk) in &self.copy_edges {
            let w = self.copy_weight[blk as usize];
            self.copy_adj[fill[a as usize] as usize] = (b, w, blk);
            fill[a as usize] += 1;
            if b & PREG_TAG == 0 {
                self.copy_adj[fill[b as usize] as usize] = (a, w, blk);
                fill[b as usize] += 1;
            }
        }
        self.tmp_blocks = fill;
    }

    #[inline]
    fn copy_adj_of(&self, v: u32) -> &[(u32, u32, u32)] {
        match self.copy_adj_start.get(v as usize + 1) {
            Some(&e) => &self.copy_adj[self.copy_adj_start[v as usize] as usize..e as usize],
            None => &[],
        }
    }

    /// Registers that save copies if `vreg` takes them, best first: the
    /// registers of the vregs it is copied to or from (moves, block
    /// arguments and parameters, in both directions), and the fixed
    /// registers it is copied to or from, each weighted by the loop depth
    /// of the copy. A neighbour not allocated yet passes on, at half
    /// weight, the registers of its own allocated neighbours: a block
    /// argument reaches, through a parameter not allocated yet, the
    /// registers of the arguments of the other edges.
    fn affinity_hints(&self, vreg: u32, out: &mut SmallVec<[(u8, u64); 8]>) {
        out.clear();
        let add = |out: &mut SmallVec<[(u8, u64); 8]>, r: u8, w: u64| {
            if let Some(e) = out.iter_mut().find(|e| e.0 == r) {
                e.1 += w;
            } else {
                out.push((r, w));
            }
        };
        for &(n, w, _) in self.copy_adj_of(vreg).iter().take(MAX_HINT_NEIGHBORS) {
            let w = u64::from(w) * 2;
            if n & PREG_TAG != 0 {
                // A copy from or to a fixed register (an argument, a
                // result) stays a copy unless this choice removes it:
                // recoloring later only moves virtual pieces among
                // themselves.
                add(out, n as u8, w * FIXED_AFFINITY);
                continue;
            }
            let r = self.last_reg[n as usize];
            if r != NO_REG {
                add(out, r, w);
                continue;
            }
            for &(n2, w2, _) in self.copy_adj_of(n).iter().take(MAX_HINT_NEIGHBORS) {
                if n2 == vreg {
                    continue;
                }
                let r2 = if n2 & PREG_TAG != 0 { n2 as u8 } else { self.last_reg[n2 as usize] };
                if r2 != NO_REG {
                    add(out, r2, (w / 2).min(u64::from(w2)));
                }
            }
        }
        // Stable: on equal weight, the first neighbour (in program order) wins.
        out.sort_by_key(|e| Reverse(e.1));
    }

    /// Registers in which `vreg`, passed on an edge to a parameter whose
    /// register it cannot have, would close a cycle of moves on that edge:
    /// those of the other parameters there whose argument is in the
    /// register of `vreg`'s parameter (`a, b = b, a + b`). The cycle costs
    /// one move more, through the scratch register.
    ///
    /// Also says whether such an edge runs in a loop: there the cycle
    /// costs a move per turn, more than saving one more callee-saved
    /// register once.
    fn cycle_regs(&self, vreg: u32) -> (PRegSet, bool) {
        let mut set = PRegSet::EMPTY;
        let mut hot = false;
        for &(n, _, blk) in self.copy_adj_of(vreg).iter().take(MAX_HINT_NEIGHBORS) {
            if n & PREG_TAG != 0 {
                continue;
            }
            let rn = self.last_reg[n as usize];
            let (s, l) = self.edge_range[blk as usize];
            let pairs = &self.edge_pairs[s as usize..(s + l) as usize];
            if rn == NO_REG || !pairs.contains(&(vreg, n)) {
                continue;
            }
            for &(a, q) in pairs.iter().take(4 * MAX_HINT_NEIGHBORS) {
                if q != n && self.last_reg[a as usize] == rn {
                    let r = self.last_reg[q as usize];
                    if r != NO_REG && r != rn {
                        set.insert(PReg(r));
                        hot |= self.block_weight[blk as usize] > 1;
                    }
                }
            }
        }
        (set, hot)
    }

    fn class_root(&self, mut v: u32) -> u32 {
        while self.copy_class[v as usize] != v {
            v = self.copy_class[v as usize];
        }
        v
    }

    fn union_copies(&mut self, a: u32, b: u32) {
        let cc = &mut self.copy_class;
        // Path halving keeps the trees flat.
        let mut find = |mut v: u32| {
            while cc[v as usize] != v {
                let g = cc[cc[v as usize] as usize];
                cc[v as usize] = g;
                v = g;
            }
            v
        };
        let (ra, rb) = (find(a), find(b));
        if ra != rb {
            let (lo, hi) = if ra < rb { (ra, rb) } else { (rb, ra) };
            cc[hi as usize] = lo;
        }
    }

    /// The register the copy class of `vreg` would like: the register of
    /// the first member allocated, else the fixed hint of a member. (A
    /// fixed hint first would pull the whole class towards, say, the
    /// register of one call result, away from where its other members
    /// already are.)
    #[inline]
    fn class_hint(&self, vreg: u32) -> Option<PReg> {
        let r = self.class_root(vreg) as usize;
        let h = if self.class_reg[r] != NO_REG { self.class_reg[r] } else { self.class_pref[r] };
        (h != NO_REG).then_some(PReg(h))
    }

    #[inline]
    fn push_unhandled(&mut self, id: u32) {
        let s = self.intervals[id as usize].start();
        self.unhandled.push(Reverse((s as u64) << 32 | id as u64));
    }

    fn hint_for(&self, vreg: u32) -> Option<PReg> {
        let h = self.hint_preg[vreg as usize];
        if h != NO_REG {
            return Some(PReg(h));
        }
        let hv = self.hint_vreg[vreg as usize];
        if hv != NONE {
            let r = self.last_reg[hv as usize];
            if r != NO_REG {
                return Some(PReg(r));
            }
            // Not allocated yet: use its own fixed-register hint, if any.
            let h2 = self.hint_preg[hv as usize];
            if h2 != NO_REG {
                return Some(PReg(h2));
            }
            // Nor has it a fixed register: follow its own hint one step.
            // A block argument reaches, through the parameter that is not
            // allocated yet, the register of the argument of another edge:
            // the parameter can then take the register of both, and
            // neither edge moves anything.
            let hv2 = self.hint_vreg[hv as usize];
            if hv2 != NONE && hv2 != vreg {
                let r = self.last_reg[hv2 as usize];
                if r != NO_REG {
                    return Some(PReg(r));
                }
            }
        }
        None
    }

    /// Declare callee-saved register pairs that the frame prologue saves and
    /// restores together (e.g. AArch64 `stp`/`ldp` pairs), so once either
    /// register in a pair is used its mate incurs no extra prologue/epilogue cost.
    ///
    /// Panics if a register is out of range, is not callee-saved in `env`,
    /// or appears more than once.
    /// Whether the ISA's [`Loc::Scratch`] holds a whole vector register (a
    /// reserved SIMD register beside the integer one): vector
    /// parallel-move cycles then go through it, a register-to-register
    /// rotation, instead of a spill slot (a store and a reload on the path
    /// of the values that rotate, loop-carried ones included). Off by
    /// default: the scratch location is a 64-bit register.
    pub fn set_vector_scratch(&mut self, on: bool) {
        self.vector_scratch = on;
    }

    /// Enables branching-loop register allocation heuristics (header-spine
    /// tracking, pre-spilling single-use non-spine header parameters that cross
    /// calls when parameters exceed callee-saved GPRs, zero-use split-tail
    /// trimming, and refined branching-loop eviction tiers).
    ///
    /// Intended for ISAs with wide register files (such as AArch64) where large
    /// switch / VM-dispatch loops benefit from keeping header-spine state in
    /// callee-saved registers. Off by default so narrower register files (such
    /// as 16-GPR x86-64) avoid extra spills on vectorized loops with runtime
    /// alias checks.
    pub fn set_branching_loop_heuristics(&mut self, on: bool) {
        self.branching_loop_heuristics = on;
    }

    /// Inside loops, whether to evict the value whose spill costs the fewest
    /// memory accesses per turn, and only among equals the one used again
    /// last. A value from outside the loop is stored once, before it, and
    /// only reloaded on each turn, whereas a loop-carried one is stored on
    /// each turn too. Not in a loop that dispatches to many arms, nor in the
    /// loops around it or in its arms: the costs count every arm as run on
    /// each turn, and would keep the values of rare arms over those of the
    /// dispatch itself.
    pub fn set_loop_spill_costs(&mut self, on: bool) {
        self.loop_spill_costs = on;
    }

    /// Whether to forward reloads again after spill-slot coloring: a block
    /// parameter and its arguments, or values whose lives do not overlap,
    /// may now name one slot, and a register that holds the value of that
    /// slot needs no reload under the other name. Off by default.
    pub fn set_reforward(&mut self, on: bool) {
        self.reforward = on;
    }

    pub fn set_evict_policy(&mut self, policy: EvictPolicy) {
        self.evict_policy = policy;
    }

    pub fn set_options(&mut self, options: RaOptions) {
        self.set_reforward(options.reforward);
        self.set_evict_policy(options.evict);
    }

    pub fn set_callee_pairs(&mut self, pairs: &'static [(PReg, PReg)], env: &RegEnv) {
        let mut seen = PRegSet::EMPTY;
        for reg in pairs.iter().flat_map(|&(a, b)| [a, b]) {
            assert!(reg.0 < 128, "callee-pair register out of range: {}", reg.0);
            assert!(env.callee_saved.contains(reg), "callee-pair register is not callee-saved: {}", reg.0);
            assert!(!seen.contains(reg), "duplicate callee-pair register: {}", reg.0);
            seen.insert(reg);
        }
        self.callee_pairs = pairs;
    }

    #[inline]
    fn callee_mate(&self, reg: PReg) -> Option<PReg> {
        for &(a, b) in self.callee_pairs {
            if reg == a {
                return Some(b);
            }
            if reg == b {
                return Some(a);
            }
        }
        None
    }

    fn assign(&mut self, id: u32, reg: PReg, env: &RegEnv) {
        let it = &mut self.intervals[id as usize];
        it.reg = reg.0;
        let v = it.vreg;
        self.last_reg[v as usize] = reg.0;
        let r = self.class_root(v) as usize;
        if self.class_reg[r] == NO_REG {
            self.class_reg[r] = reg.0;
        }
        if env.callee_saved.contains(reg) {
            self.used_callee.insert(reg);
            if let Some(mate) = self.callee_mate(reg).filter(|&mate| env.callee_saved.contains(mate)) {
                self.used_callee.insert(mate);
            }
        }
    }

    fn slot_of(&mut self, vreg: u32, class: RegClass) -> u32 {
        if self.is_remat(vreg) {
            return NONE;
        }
        if self.spill_slot[vreg as usize] == NONE {
            let s = self.new_slot(class);
            self.spill_slot[vreg as usize] = s;
        }
        self.spill_slot[vreg as usize]
    }

    /// A fresh spill slot for a value of `class` (8-byte units; vector
    /// slots are 16-byte aligned, the alignment hole is reused).
    fn new_slot(&mut self, class: RegClass) -> u32 {
        if class == RegClass::Vector {
            if self.num_slots % 2 == 1 {
                debug_assert_eq!(self.slot_hole, NONE);
                self.slot_hole = self.num_slots;
                self.num_slots += 1;
            }
            let s = self.num_slots;
            self.num_slots += self.vector_units;
            s
        } else if self.slot_hole != NONE {
            std::mem::replace(&mut self.slot_hole, NONE)
        } else {
            self.num_slots += 1;
            self.num_slots - 1
        }
    }

    #[inline]
    fn is_remat(&self, vreg: u32) -> bool {
        self.remat_flags.get(vreg as usize).copied().unwrap_or(false)
    }

    /// True when `vreg` is a 1-input remat candidate whose base covers all of
    /// its uses and currently sits in a register without having been spilled.
    #[inline]
    fn is_cheap_remat_base(&self, vreg: u32) -> bool {
        if !self.has_remat_base {
            return false;
        }
        let base = self.remat_base[vreg as usize];
        base != NONE
            && self.remat_base_covers[vreg as usize]
            && self.spill_slot[base as usize] == NONE
            && self.last_reg[base as usize] != NO_REG
    }

    /// Where a value sitting in its spill location lives.
    #[inline]
    fn spill_loc(&self, vreg: u32) -> Loc {
        if self.is_remat(vreg) { Loc::Remat(vreg) } else { Loc::Stack(self.spill_slot[vreg as usize]) }
    }

    fn allocate_bank(&mut self, bank: usize, env: &RegEnv) -> Result<(), String> {
        if self.bank_count[bank] == 0 {
            return Ok(());
        }
        let regs: &[PReg] = &env.allocatable[bank];
        // The registers of the bank a vreg that may not take an upper one
        // chooses from.
        let lower: SmallVec<[PReg; 32]> = regs.iter().copied().filter(|&r| !self.upper.contains(r)).collect();
        let stats = stats_enabled();
        self.unhandled.clear();
        self.unhandled_init.clear();
        let mut sorted = true;
        let mut prev_k = 0u64;
        for id in 0..self.intervals.len() as u32 {
            let it = &self.intervals[id as usize];
            if it.class.bank() == bank {
                let k = (it.start() as u64) << 32 | id as u64;
                if k < prev_k {
                    sorted = false;
                }
                prev_k = k;
                self.unhandled_init.push(k);
            }
        }
        if !sorted {
            self.unhandled_init.sort_unstable();
        }
        // The upper registers first, for the vregs that cost nothing more
        // there, where the bank's values outnumber its lower registers.
        let upper_first: SmallVec<[PReg; 32]> = if lower.len() < regs.len() && self.overlap_exceeds(lower.len()) {
            regs.iter().copied().filter(|&r| self.upper.contains(r)).chain(lower.iter().copied()).collect()
        } else {
            SmallVec::new()
        };
        let mut init_idx = 0usize;
        self.active.clear();
        self.inactive.clear();
        self.min_active_to = u32::MAX;
        self.min_inactive_from = u32::MAX;
        loop {
            let k = if self.unhandled.is_empty() {
                if init_idx >= self.unhandled_init.len() {
                    break;
                }
                let k = self.unhandled_init[init_idx];
                init_idx += 1;
                k
            } else if init_idx < self.unhandled_init.len()
                && self.unhandled_init[init_idx] < self.unhandled.peek().unwrap().0
            {
                let k = self.unhandled_init[init_idx];
                init_idx += 1;
                k
            } else {
                self.unhandled.pop().unwrap().0
            };
            let id = k as u32;
            let pos = ((k >> 32) as u32) & !1;
            // Update active / inactive sets only when at least one entry can
            // expire or become active at `pos`.
            if pos >= self.min_active_to {
                let mut next_min_to = u32::MAX;
                let mut i = 0;
                while i < self.active.len() {
                    let e = self.active[i];
                    if e.cur_to > pos {
                        if e.cur_to < next_min_to {
                            next_min_to = e.cur_to;
                        }
                        i += 1;
                        continue;
                    }
                    if e.single {
                        self.active.swap_remove(i);
                        continue;
                    }
                    let it = &mut self.intervals[e.id as usize];
                    let k = seek_hint(&it.ranges, it.scan, pos);
                    it.scan = k as u32;
                    if k == it.ranges.len() {
                        self.active.swap_remove(i);
                    } else if it.ranges[k].from > pos {
                        let nf = it.ranges[k].from;
                        self.active.swap_remove(i);
                        self.inactive.push(InactiveEntry {
                            id: e.id,
                            next_from: nf,
                            reg: e.reg,
                        });
                        if nf < self.min_inactive_from {
                            self.min_inactive_from = nf;
                        }
                    } else {
                        let ct = it.ranges[k].to;
                        self.active[i].cur_to = ct;
                        if ct < next_min_to {
                            next_min_to = ct;
                        }
                        i += 1;
                    }
                }
                self.min_active_to = next_min_to;
            }
            if pos >= self.min_inactive_from {
                let mut next_min_from = u32::MAX;
                let mut i = 0;
                while i < self.inactive.len() {
                    let e = self.inactive[i];
                    if e.next_from > pos {
                        if e.next_from < next_min_from {
                            next_min_from = e.next_from;
                        }
                        i += 1;
                        continue;
                    }
                    let it = &mut self.intervals[e.id as usize];
                    let k = seek_hint(&it.ranges, it.scan, pos);
                    it.scan = k as u32;
                    if k == it.ranges.len() {
                        self.inactive.swap_remove(i);
                    } else if it.ranges[k].from <= pos {
                        let ct = it.ranges[k].to;
                        self.inactive.swap_remove(i);
                        self.active.push(ActiveEntry {
                            id: e.id,
                            cur_to: ct,
                            reg: e.reg,
                            single: it.ranges.len() == 1,
                        });
                        if ct < self.min_active_to {
                            self.min_active_to = ct;
                        }
                    } else {
                        let nf = it.ranges[k].from;
                        self.inactive[i].next_from = nf;
                        if nf < next_min_from {
                            next_min_from = nf;
                        }
                        i += 1;
                    }
                }
                self.min_inactive_from = next_min_from;
            }
            if stats {
                self.stat_n += 1;
                self.stat_active += self.active.len() as u64;
                self.stat_inactive += self.inactive.len() as u64;
            }
            let vreg = self.intervals[id as usize].vreg;
            if !self.fast && self.has_loops && bank == RegClass::Int.bank() && reload_after_call_enabled() {
                let regs: &[PReg] = if !self.takes_upper(vreg) { &lower } else { regs };
                if self.reload_after_call(id, regs, env) {
                    continue;
                }
            }
            // If `vreg` is already stored in its spill slot (or rematerializable)
            // and this split child extends past its last register use (e.g. a
            // spilled loop-carried switch value live-through subsequent arms),
            // return the zero-use tail to its spill location immediately. This
            // avoids holding a register with no remaining uses and prevents
            // cascading dead reloads at the entry of later switch arms.
            if self.branching_loop_heuristics
                && !self.fast
                && self.intervals[id as usize].start() > self.def_pos[vreg as usize]
                && (self.spill_slot[vreg as usize] != NONE || self.is_remat(vreg))
            {
                let (istart, iend, last_use) = {
                    let it = &self.intervals[id as usize];
                    let lu = it.uses(&self.uses).iter().rev().filter(|&&u| u & 1 != 0).map(|&u| u >> 1).next();
                    (it.start(), it.end(), lu)
                };
                match last_use {
                    None => {
                        self.intervals[id as usize].spilled = true;
                        self.has_spills = true;
                        continue;
                    }
                    Some(lu) => {
                        let mut cut = (lu + 2) & !1;
                        if cut < iend {
                            if let Some(&b) = self.inst_block.get((cut / 2) as usize) {
                                let mut h = self.loop_inner[b as usize];
                                while h != NONE {
                                    if !self.intervals[id as usize].covers(self.block_start[h as usize]) {
                                        break;
                                    }
                                    let e = self.loop_end[h as usize] as usize + 1;
                                    let loop_end_pos = self.block_start.get(e).copied().unwrap_or(u32::MAX);
                                    if loop_end_pos > iend {
                                        break;
                                    }
                                    cut = cut.max(loop_end_pos);
                                    h = self.loop_parent[h as usize];
                                }
                            }
                            if cut > istart && cut < iend {
                                let tail = self.split(id, cut);
                                if tail != NONE {
                                    self.intervals[tail as usize].spilled = true;
                                    self.has_spills = true;
                                }
                            }
                        }
                    }
                }
            }
            // In a branching loop with more header parameters than callee-saved
            // registers (e.g. a large VM dispatch switch), keep single-use
            // non-spine parameters that cross calls in their spill slot at the
            // loop header instead of letting `try_alloc_free` hand them scarce
            // callee-saved registers that other arms then have to reload on
            // every backedge.
            if self.branching_loop_heuristics && !self.fast && bank == RegClass::Int.bank() && self.has_loops {
                let (istart, iend) = {
                    let it = &self.intervals[id as usize];
                    (it.start(), it.end())
                };
                let cur_b = self.inst_block[(istart / 2) as usize] as usize;
                if self.loop_many_params[cur_b] && istart == self.block_start[cur_b] {
                    self.ensure_vreg_weights();
                    let w_cur = self.block_weight[cur_b];
                    let flags = self.vreg_hot_flags[vreg as usize];
                    if flags & VREG_USED_IN_HEADER == 0
                        && self.vreg_max_weight[vreg as usize] <= w_cur
                        && self.vreg_use_weight[vreg as usize] <= w_cur.saturating_mul(2)
                    {
                        let (fu, class, crosses_call) = {
                            let it = &self.intervals[id as usize];
                            let fu = it.next_reg_use(&self.uses, istart);
                            let cc = self.call_hits(&mut [], it, istart, iend).blocked() != PRegSet::EMPTY;
                            (fu, it.class, cc)
                        };
                        if crosses_call && fu.is_none_or(|u| (u & !1) > istart) {
                            self.slot_of(vreg, class);
                            self.intervals[id as usize].spilled = true;
                            self.has_spills = true;
                            if let Some(u) = fu {
                                let (sp, lazy) = self.reload_pos((istart & !1) + 2, u);
                                let child = self.split(id, sp);
                                if child != NONE {
                                    self.intervals[child as usize].lazy_until = lazy;
                                    self.push_unhandled(child);
                                }
                            }
                            continue;
                        }
                    }
                }
            }
            let regs: &[PReg] = if !self.takes_upper(vreg) {
                &lower
            } else if !upper_first.is_empty() && self.upper_first[vreg as usize] {
                &upper_first
            } else {
                regs
            };
            if !self.try_alloc_free(id, regs, env) {
                self.alloc_blocked(id, regs, env)?;
            }
            let it = &self.intervals[id as usize];
            if it.reg != NO_REG {
                let ct = it.ranges[0].to;
                self.active.push(ActiveEntry {
                    id,
                    cur_to: ct,
                    reg: it.reg,
                    single: it.ranges.len() == 1,
                });
                if ct < self.min_active_to {
                    self.min_active_to = ct;
                }
            }
        }
        Ok(())
    }

    /// A piece that starts in a loop block at or before a call in that
    /// block (the call, or the moves of its arguments, took its register),
    /// that nothing reads in a register up to the call, and that lives on to
    /// the end of the loop (the next turn reads the value before the call),
    /// is reloaded right after the call into a register free from there to
    /// the end of the loop: the way back from the call reloads it, not every
    /// turn of the loop.
    ///
    /// Without this, the piece starts where the call's clobbers still cover
    /// every caller-saved register: no register is free for it, it waits in
    /// its slot to the end of the loop, and the back edge (the way every
    /// turn takes, also those that do not call) reloads the value for the
    /// piece in a register at the top of the loop. The values a loop keeps
    /// for a rare call (a `memcmp` after a hash match, `RawVec::grow_one`
    /// in a `push` loop) then go through memory on every turn.
    ///
    /// The piece is split right after the call `c`: its start up to `c + 2`
    /// waits in the slot (no register read in it, and the call itself, where
    /// the value is in no caller-saved register), `[c + 2, end of loop)`
    /// takes a register that is free all the way
    /// (it evicts nothing, and no call or fixed use of the register lies in
    /// it), and what follows the loop is queued as before. Returns whether
    /// it did; when no register is free, nothing changes.
    ///
    /// Why this is sound (`wave29_eq_short_eq_and_cold_spill_sinking.lean`,
    /// `sink_refines`): the value was stored to its slot right after its
    /// definition, which comes before the call on every way to it, and the
    /// slot is not written again (SSA): the reload after the call reads the
    /// value (`slot_holds`). The register is written by nothing else in the
    /// piece (`reg_free`): every later read of it in the piece, and the
    /// edge moves out of the piece, see the value. The call's block does not
    /// end in an invoking call, so every edge out of it leaves after the
    /// reload (`sink_refines_exc`). Which register, and whether to do it at
    /// all, only decides the cost.
    fn reload_after_call(&mut self, id: u32, regs: &[PReg], env: &RegEnv) -> bool {
        let (s, e, vreg, class) = {
            let it = &self.intervals[id as usize];
            (it.start(), it.end(), it.vreg, it.class)
        };
        if s & 1 != 0 || class != RegClass::Int || self.is_remat(vreg) {
            return false;
        }
        // The first standard call at or after `s` (its clobbers at `c + 1`),
        // in the block of `s`; the reload goes into the gap right after it,
        // in that block too.
        let Some(c) = self.std_clobbers.get(self.std_clobbers.partition_point(|r| r.from <= s)).map(|r| r.from - 1) else {
            return false;
        };
        let (i, b) = ((c / 2) as usize, self.inst_block[(s / 2) as usize]);
        if self.inst_block[i] != b || i + 1 >= self.inst_block.len() || self.inst_block[i + 1] != b {
            return false;
        }
        // Not in a block that ends in an invoking call: if the call is that
        // one, the reload sits in the gap after it, which its unwind edge
        // skips, while the edge moves take the register as holding the value
        // on every edge out of the block (Lean: `unwind_skips_reload_breaks`;
        // the guard is `noUnwind` in `sink_refines_exc`). The whole block is
        // refused, an earlier call in it as well, which keeps the rule
        // simple.
        if self.block_unwinds[b as usize] {
            return false;
        }
        let s = c;
        let h = self.loop_inner[b as usize];
        if h == NONE {
            return false;
        }
        let hs = self.block_start[h as usize];
        let le = self.block_start.get(self.loop_end[h as usize] as usize + 1).copied().unwrap_or(2 * self.inst_block.len() as u32);
        let after = s + 2;
        let cur = &self.intervals[id as usize];
        // Nothing reads it in a register up to the call (Lean:
        // `reg_use_before_reload_breaks`), it lives through the last position
        // of the loop (around the back edge), and the loop reads it in a
        // register before the call (on the next turn).
        if cur.next_reg_use(&self.uses, cur.start()).is_some_and(|u| u < after) || after >= e.min(le) || !cur.covers(le - 1) {
            return false;
        }
        let all = &self.uses[self.use_start[vreg as usize] as usize..self.use_start[vreg as usize + 1] as usize];
        let k = all.partition_point(|&u| (u >> 1) < hs);
        if !all[k..].iter().any(|&u| u & 1 != 0 && (u >> 1) < s) {
            return false;
        }
        let mut rest: SmallVec<[Range; 4]> = SmallVec::new();
        for r in &cur.ranges {
            let (from, to) = (r.from.max(after), r.to.min(le));
            if from < to {
                rest.push(Range { from, to });
            }
        }
        if rest.is_empty() {
            return false;
        }
        // Registers some allocated piece, call or fixed use takes in `rest`
        // (Lean: `Free`; `reg_written_breaks`, `clobbered_breaks`).
        let mut blocked = PRegSet::EMPTY;
        if next_intersection(&self.std_clobbers, &rest, 0).is_some() {
            blocked = blocked.union(self.std_clobber_mask);
        }
        for a in self.active.iter().map(|e| (e.id, e.reg)).chain(self.inactive.iter().map(|e| (e.id, e.reg))) {
            if !blocked.contains(PReg(a.1)) && next_intersection(&self.intervals[a.0 as usize].ranges, &rest, 0).is_some() {
                blocked.insert(PReg(a.1));
            }
        }
        #[cfg(test)]
        if tests::RAC_IGNORE_BLOCKED.with(std::cell::Cell::get) {
            blocked = PRegSet::EMPTY;
        }
        let free = |r: PReg| {
            regs.contains(&r)
                && !blocked.contains(r)
                && (!env.callee_saved.contains(r) || self.used_callee.contains(r))
                && next_intersection(&self.fixed[r.index()], &rest, 0).is_none()
        };
        // The register the value has at the top of the loop, so the back
        // edge moves nothing; else the first free one.
        let last = self.last_reg[vreg as usize];
        let Some(reg) = (last != NO_REG).then_some(PReg(last)).filter(|&r| free(r)).or_else(|| regs.iter().copied().find(|&r| free(r))) else {
            return false;
        };
        // The start of the piece waits in the slot, which the spill store
        // after the definition fills before the call (Lean: `slot_holds`,
        // `slot_stale_breaks`).
        self.slot_of(vreg, class);
        let piece = self.split(id, after);
        self.intervals[id as usize].spilled = true;
        self.has_spills = true;
        if piece == NONE {
            return true;
        }
        if e > le {
            let tail = self.split(piece, le);
            if tail != NONE {
                self.push_unhandled(tail);
            }
        }
        self.assign(piece, reg, env);
        // It starts after the current position: inactive until then.
        let from = self.intervals[piece as usize].start();
        self.inactive.push(InactiveEntry { id: piece, next_from: from, reg: reg.0 });
        self.min_inactive_from = self.min_inactive_from.min(from);
        true
    }

    #[inline]
    fn std_mask_for(&self, class: RegClass) -> PRegSet {
        if class == RegClass::Vector {
            self.std_clobber_mask.union(self.std_vec_clobber_mask)
        } else {
            self.std_clobber_mask
        }
    }

    /// Where the standard calls that `cur` lives across, from `start` below
    /// `limit`, take registers from it (see [`CallHits`]).
    #[inline]
    fn call_hits(&self, scan: &mut [u32], cur: &Interval, start: u32, limit: u32) -> CallHits {
        let std_mask = self.std_mask_for(cur.class);
        let std_hit = if !std_mask.is_empty() { self.next_std_clobber(scan, cur, start, limit) } else { None };
        let mut hits = CallHits { std_mask, std_hit, remat_mask: PRegSet::EMPTY, remat_hit: None };
        if std_hit.is_some()
            && !self.remat_call_mask.is_empty()
            && self.is_remat(cur.vreg)
            && !self.remat_keep_across_call.get(cur.vreg as usize).copied().unwrap_or(false)
        {
            hits.remat_mask = self.remat_call_mask;
            let mut hit = std_hit;
            while let Some(p) = hit
                && self.reads_in_reg(cur, p - 1)
            {
                hit = self.next_std_clobber(scan, cur, p + 1, limit);
            }
            hits.remat_hit = hit;
        }
        hits
    }

    /// Whether piece `it` is read in a register at position `pos`.
    #[inline]
    fn reads_in_reg(&self, it: &Interval, pos: u32) -> bool {
        let us = it.uses(&self.uses);
        let k = us.partition_point(|&u| (u >> 1) < pos);
        us[k..].iter().take_while(|&&u| u >> 1 == pos).any(|&u| u & 1 != 0)
    }

    #[inline]
    fn next_std_clobber(&self, scan: &mut [u32], cur: &Interval, start: u32, limit: u32) -> Option<u32> {
        if limit <= start || self.std_clobbers.first().is_none_or(|x| x.from >= cur.end().min(limit)) {
            return None;
        }
        Self::fixed_hinted(scan, &self.std_clobbers, 2 * PREG_LIMIT as usize, cur, start, limit)
    }

    /// First position `>= start` (below `limit`) where `cur` intersects an
    /// explicit fixed range of `r` (excluding the shared `std_clobbers` list).
    #[inline]
    fn next_explicit_fixed_below(&self, scan: &mut [u32], r: PReg, cur: &Interval, start: u32, limit: u32) -> Option<u32> {
        if limit <= start {
            return None;
        }
        // Sorted by start: a list that starts after `cur` ends misses it.
        let end = cur.end();
        let a = if self.fixed_nonempty.contains(r) {
            let fx = &self.fixed[r.index()];
            if fx.first().is_none_or(|x| x.from >= end) { None } else { Self::fixed_hinted(scan, fx, r.index(), cur, start, limit) }
        } else {
            None
        };
        if cur.class != RegClass::Vector || !self.fixed_vec_nonempty.contains(r) {
            return a;
        }
        let fv = &self.fixed_vec[r.index()];
        let limit = a.unwrap_or(limit);
        if limit <= start {
            return a;
        }
        let b = if fv.first().is_none_or(|x| x.from >= end) { None } else { Self::fixed_hinted(scan, fv, PREG_LIMIT as usize + r.index(), cur, start, limit) };
        b.or(a)
    }

    /// [`next_intersection_below`] of the fixed list `fx` with hint `slot`.
    #[inline]
    fn fixed_hinted(scan: &mut [u32], fx: &[Range], slot: usize, cur: &Interval, start: u32, limit: u32) -> Option<u32> {
        let hint = scan.get_mut(slot);
        let k = seek_hint(fx, hint.as_deref().copied().unwrap_or(0), start);
        if let Some(h) = hint {
            *h = k as u32;
        }
        next_intersection_hinted(fx, k as u32, &cur.ranges, start, limit)
    }

    /// Whether `vreg` may take the [`RaFunc::upper`] registers.
    #[inline]
    fn takes_upper(&self, vreg: u32) -> bool {
        self.upper_ok.get(vreg as usize).copied().unwrap_or(false)
    }

    /// Whether more than `n` intervals of `unhandled_init` (the bank's, by
    /// start) overlap at some position, counting each from its start to
    /// its end, holes included.
    fn overlap_exceeds(&self, n: usize) -> bool {
        let mut ends = BinaryHeap::new();
        for &k in &self.unhandled_init {
            let it = &self.intervals[k as u32 as usize];
            let start = it.start();
            while ends.peek().is_some_and(|&Reverse(e)| e <= start) {
                ends.pop();
            }
            ends.push(Reverse(it.end()));
            if ends.len() > n {
                return true;
            }
        }
        false
    }

    /// Whether piece `it` cannot move to `r`: a fixed use of `r` or a call
    /// that clobbers it overlaps it, or `r` is an upper register its vreg
    /// may not take (so recoloring never puts it there either).
    fn conflicts_with_fixed(&self, r: PReg, it: &Interval) -> bool {
        if self.upper.contains(r) && !self.takes_upper(it.vreg) {
            return true;
        }
        if self.call_hits(&mut [], it, it.start(), it.end()).at(r).is_some() {
            return true;
        }
        self.conflicts_with_explicit_fixed_scan(&mut [], r, it)
    }

    /// A whole-piece assignment can share the fixed range created by its
    /// outgoing copy. Prefix allocation still respects the original fixed
    /// range, so the hint cannot introduce an extra split at a clobber.
    #[inline]
    fn conflicts_with_explicit_fixed_scan(&self, scan: &mut [u32], r: PReg, it: &Interval) -> bool {
        let Some(pos) = self.next_explicit_fixed_below(scan, r, it, it.start(), u32::MAX) else { return false };
        let Some(copy) = self.fixed_copy[it.vreg as usize] else { return true };
        copy.reg != r
            || pos < copy.range.from
            || pos >= copy.range.to
            || next_intersection(&self.fixed[r.index()], &it.ranges, copy.range.to).is_some()
    }

    fn try_alloc_free(&mut self, id: u32, regs: &[PReg], env: &RegEnv) -> bool {
        let lazy = std::mem::take(&mut self.intervals[id as usize].lazy_until);
        let cur = &self.intervals[id as usize];
        let start = cur.start();
        let end = cur.end();
        let single_range = cur.ranges.len() == 1;
        // Fast path: track whole-interval register conflicts in a 16-byte bitset
        // instead of filling a 512-byte `free_until` array on every interval.
        let mut scan = std::mem::take(&mut self.fixed_scan);
        let calls = self.call_hits(&mut scan, cur, start, end);
        let mut blocked = calls.blocked();
        for &e in &self.active {
            let pr = PReg(e.reg);
            if blocked.contains(pr) {
                continue;
            }
            if e.cur_to > start {
                blocked.insert(pr);
            } else if !e.single {
                let it = &self.intervals[e.id as usize];
                let k = it.scan as usize;
                if k + 1 < it.ranges.len() {
                    if single_range {
                        if it.ranges[k + 1].from < end {
                            blocked.insert(pr);
                        }
                    } else if next_intersection_hinted(&it.ranges, it.scan + 1, &cur.ranges, start, end).is_some() {
                        blocked.insert(pr);
                    }
                }
            }
        }
        if end > self.min_inactive_from {
            for &e in &self.inactive {
                let pr = PReg(e.reg);
                if blocked.contains(pr) || e.next_from >= end {
                    continue;
                }
                if single_range {
                    blocked.insert(pr);
                } else {
                    let it = &self.intervals[e.id as usize];
                    if next_intersection_hinted(&it.ranges, it.scan, &cur.ranges, start, end).is_some() {
                        blocked.insert(pr);
                    }
                }
            }
        }
        let mut whole = |r: PReg| {
            !blocked.contains(r) && !self.conflicts_with_explicit_fixed_scan(&mut scan, r, cur)
        };
        let reuse_avoid_reg = (cur.start() == self.def_pos[cur.vreg as usize])
            .then(|| self.reuse_avoid.get(cur.vreg as usize).copied().unwrap_or(NONE))
            .filter(|&av| av != NONE)
            .map(|av| self.last_reg[av as usize])
            .filter(|&p| p != NO_REG)
            .map(PReg);
        let mut hints = SmallVec::new();
        self.affinity_hints(cur.vreg, &mut hints);
        for &(h, _) in &hints {
            let h = PReg(h);
            if reuse_avoid_reg != Some(h) && regs.contains(&h) && whole(h) {
                self.fixed_scan = scan;
                self.assign(id, h, env);
                return true;
            }
        }
        if let Some(h) = self.hint_for(cur.vreg)
            && reuse_avoid_reg != Some(h)
            && regs.contains(&h)
            && whole(h)
        {
            self.fixed_scan = scan;
            self.assign(id, h, env);
            return true;
        }
        // The class register saves no copy by itself (no copy joins `cur`
        // to the member that has it), and in a register that closes a
        // cycle of moves it costs one.
        let (mut avoid, hot_cycle) = self.cycle_regs(cur.vreg);
        if let Some(pr) = reuse_avoid_reg {
            avoid.insert(pr);
        }
        if let Some(h) = self.class_hint(cur.vreg)
            && regs.contains(&h)
            && !avoid.contains(h)
            && whole(h)
        {
            self.fixed_scan = scan;
            self.assign(id, h, env);
            return true;
        }
        // No copy to save: the first free register that costs no new
        // save, else the first free one; among those, preferably not one
        // that closes a cycle of moves (see `cycle_regs`) or triggers a
        // hot-loop scratch bounce, which outweighs a new callee save.
        let hot_avoid = hot_cycle
            || (reuse_avoid_reg.is_some()
                && self.block_weight[self.def_block[cur.vreg as usize] as usize] > 1);
        let (save_cost, cycle_cost) = if hot_avoid { (2, 3) } else { (2, 1) };
        let mut pick: Option<(u8, PReg)> = None;
        for &r in regs {
            let rank = save_cost * u8::from(env.callee_saved.contains(r) && !self.used_callee.contains(r)) + cycle_cost * u8::from(avoid.contains(r));
            if pick.is_some_and(|(b, _)| b <= rank) {
                continue;
            }
            if whole(r) {
                pick = Some((rank, r));
                if rank == 0 {
                    break;
                }
            }
        }
        if let Some((_, r)) = pick {
            self.fixed_scan = scan;
            self.assign(id, r, env);
            return true;
        }
        // Fallback: no single register covers `[start, end)`. Compute exact
        // `free_until` positions for partial-prefix allocation or lazy spilling.
        let mut free_until = [u32::MAX; PREG_LIMIT as usize];
        for &e in &self.active {
            let r = e.reg as usize;
            let fu = free_until[r];
            if fu <= start {
                continue;
            }
            if e.cur_to > start {
                free_until[r] = start;
            } else if !e.single {
                let it = &self.intervals[e.id as usize];
                let k = it.scan as usize;
                if k + 1 < it.ranges.len() {
                    if single_range {
                        let lo = it.ranges[k + 1].from;
                        if lo < end && lo < fu {
                            free_until[r] = lo;
                        }
                    } else if let Some(p) = next_intersection_hinted(&it.ranges, it.scan + 1, &cur.ranges, start, fu) {
                        free_until[r] = p;
                    }
                }
            }
        }
        if end > self.min_inactive_from {
            for &e in &self.inactive {
                let r = e.reg as usize;
                let fu = free_until[r];
                if fu <= start || e.next_from >= fu || e.next_from >= end {
                    continue;
                }
                if single_range {
                    free_until[r] = e.next_from;
                } else {
                    let it = &self.intervals[e.id as usize];
                    if let Some(p) = next_intersection_hinted(&it.ranges, it.scan, &cur.ranges, start, fu) {
                        free_until[r] = p;
                    }
                }
            }
        }
        for &r in regs {
            if let Some(p) = calls.at(r)
                && p < free_until[r.index()]
            {
                free_until[r.index()] = p;
            }
            if let Some(p) = self.next_explicit_fixed_below(&mut scan, r, cur, start, free_until[r.index()]) {
                free_until[r.index()] = p;
            }
        }
        self.fixed_scan = scan;
        let cur = &self.intervals[id as usize];
        if lazy != 0 && !regs.iter().any(|r| free_until[r.index()] >= end.min(lazy)) {
            // No register is free through the loop: wait in the slot.
            if let Some(fu) = cur.next_reg_use(&self.uses, start)
                && (fu & !1) > start
            {
                let (vreg, class) = (cur.vreg, cur.class);
                self.slot_of(vreg, class);
                let child = self.split(id, fu & !1);
                self.intervals[id as usize].spilled = true;
                self.has_spills = true;
                if child != NONE {
                    self.push_unhandled(child);
                }
                return true;
            }
        }
        // Partial: register free for the longest prefix. Break ties toward
        // the register's copy/affinity hint to avoid an extra move at the split.
        let fallback_hint = self.hint_for(cur.vreg).or_else(|| self.class_hint(cur.vreg));
        let rank_reg = |r: PReg| {
            let aff = hints
                .iter()
                .find(|&&(h, _)| PReg(h) == r && reuse_avoid_reg != Some(r))
                .map_or(0, |&(_, w)| w.max(1));
            let fhint = u8::from(Some(r) == fallback_hint && reuse_avoid_reg != Some(r));
            let no_avoid = u8::from(!avoid.contains(r));
            let no_new_save = u8::from(!env.callee_saved.contains(r) || self.used_callee.contains(r));
            (free_until[r.index()], aff, fhint, no_avoid, no_new_save)
        };
        let mut best = regs[0];
        let mut best_rank = rank_reg(best);
        for &r in &regs[1..] {
            let rk = rank_reg(r);
            if rk > best_rank {
                best = r;
                best_rank = rk;
            }
        }
        let eff = free_until[best.index()] & !1;
        if eff <= start {
            return false;
        }
        // A register for a prefix without any use only adds moves (and
        // reloads inside loops): let `alloc_blocked` spill or evict instead.
        // Exception: a non-rematerializable interval with block-argument copy
        // uses (`u & 1 == 0`) that has a hot copy use before a strictly colder
        // split point (e.g. a cold call at the end of a loop) keeps the value
        // in a register across the hot path and only spills on the cold edge.
        let cur = &self.intervals[id as usize];
        let has_use_before_eff = if cur.next_reg_use(&self.uses, start).is_some_and(|u| u < eff) {
            true
        } else if eff < end && !self.fast && !self.is_remat(cur.vreg) {
            let eff_w = self.block_weight[self.inst_block[(eff / 2) as usize] as usize];
            cur.uses(&self.uses).iter().any(|&u| {
                let p = u >> 1;
                p >= start
                    && p < eff
                    && self.block_weight[self.inst_block[(p / 2) as usize] as usize] > eff_w
            })
        } else {
            false
        };
        if !has_use_before_eff {
            return false;
        }
        // A split inside a loop that `cur` already lives at the entry of
        // (a loop-carried or invariant value losing its register, typically
        // at a call clobber) moves it on every turn: evict instead.
        if eff < end {
            let h = self.loop_inner[self.inst_block[(eff / 2) as usize] as usize];
            if h != NONE && cur.covers(self.block_start[h as usize]) {
                return false;
            }
        }
        self.assign(id, best, env);
        let child = self.split(id, eff);
        if child != NONE {
            self.push_unhandled(child);
        }
        true
    }

    /// The next use of piece `it` that needs a register, at or after
    /// `start`, as the program runs: a value that lives around a loop that
    /// `start` is in, and is used in it before `start`, is used again on
    /// the next turn, however far its next use in the linear order is
    /// (after the loop, or never). Such a use counts as lying past the
    /// nearest jump back to the loop's header (for an enclosing loop: past
    /// its end) by its distance from the header. Without this the value
    /// that a loop reads on every turn is the first one evicted in it, and
    /// every back edge reloads it.
    ///
    /// Also whether the piece is used in the innermost loop around `start`,
    /// and the weight of the block of that next use (0 without one).
    fn next_use_around(&self, it: &Interval, start: u32) -> (u32, bool, u32) {
        debug_assert!(self.vreg_weights_ready);
        let mut u = it.next_reg_use(&self.uses, start).unwrap_or(u32::MAX);
        let b = self.inst_block[(start / 2) as usize] as usize;
        let cur_loop = self.loop_inner[b];
        let cur_end = if cur_loop != NONE {
            self.block_start.get(self.loop_end[cur_loop as usize] as usize + 1).copied().unwrap_or(u32::MAX)
        } else {
            0
        };
        // For a non-rematerializable value with no register `Use` operands
        // (only optionally its own `Def` and block-argument copies), fall back
        // to its next in-loop block-argument copy at least as hot as `b` so
        // hot loop-carried state is not treated as dead and evicted ahead of
        // constants or outer-loop values. Restricting to in-loop copies with
        // weight >= `block_weight[b]` prevents outer-loop, prologue, or cold
        // exit copies from outranking real register uses in inner loops.
        if u == u32::MAX && cur_loop != NONE && self.vreg_hot_flags[it.vreg as usize] & VREG_BLOCK_ARG_ONLY != 0 {
            let w_cur = self.block_weight[b];
            let us = it.uses(&self.uses);
            let k = us.partition_point(|&x| (x >> 1) < start);
            for &x in &us[k..] {
                let p = x >> 1;
                if p >= cur_end {
                    break;
                }
                if self.block_weight[self.inst_block[(p / 2) as usize] as usize] >= w_cur {
                    u = p;
                    break;
                }
            }
        }
        let weight_at = |p: u32| if p == u32::MAX { 0 } else { self.block_weight[self.inst_block[(p / 2) as usize] as usize] };
        let mut used_in_cur_loop = cur_loop != NONE && u < cur_end;
        let mut h = cur_loop;
        let mut back = if h != NONE { self.back_pos[b] } else { NONE };
        while h != NONE {
            let hs = self.block_start[h as usize];
            let he = if back != NONE { back } else { self.block_start.get(self.loop_end[h as usize] as usize + 1).copied().unwrap_or(2 * self.inst_block.len() as u32) };
            back = NONE;
            if u < he {
                break;
            }
            if it.covers(hs) {
                let us = &self.uses[self.use_start[it.vreg as usize] as usize..self.use_start[it.vreg as usize + 1] as usize];
                let k = us.partition_point(|&x| (x >> 1) < hs);
                if let Some(&x) = us[k..].iter().find(|&&x| x & 1 != 0)
                    && (x >> 1) < start
                {
                    if h == cur_loop {
                        used_in_cur_loop = true;
                    }
                    let around = he.saturating_add((x >> 1) - hs);
                    return if around < u { (around, used_in_cur_loop, weight_at(x >> 1)) } else { (u, used_in_cur_loop, weight_at(u)) };
                }
            }
            h = self.loop_parent[h as usize];
        }
        (u, used_in_cur_loop, weight_at(u))
    }

    /// Weight of the store that evicting `vreg` adds after its definition: 0
    /// for a value that already has a slot. A value that does not outlive
    /// the turn of a loop always counts it: all are stored at most once, and
    /// in a long body (the rounds of a hash) sparing the others would evict
    /// the few already stored over and over, however soon they are used.
    fn spill_store_weight(&self, vreg: u32) -> u32 {
        let v = vreg as usize;
        if self.spill_slot[v] != NONE && self.vreg_hot_flags[v] & VREG_LOOP_CARRIED != 0 {
            return 0;
        }
        match self.def_block[v] {
            NONE => 0,
            b => self.block_weight[b as usize],
        }
    }

    /// Populates per-vreg hotness summaries lazily on the first spill eviction
    /// (`alloc_blocked`), adding zero overhead for functions that never spill.
    fn ensure_vreg_weights(&mut self) {
        if self.vreg_weights_ready {
            return;
        }
        self.vreg_weights_ready = true;
        let nv = self.def_pos.len();
        self.vreg_use_weight.clear();
        self.vreg_use_weight.resize(nv, 0);
        self.vreg_max_weight.clear();
        self.vreg_max_weight.resize(nv, 0);
        self.vreg_hot_flags.clear();
        self.vreg_hot_flags.resize(nv, 0);
        let has_loops = self.has_loops;
        for v in 0..nv {
            let s = self.use_start[v] as usize;
            let e = self.use_start[v + 1] as usize;
            let mut sum = 0u32;
            let mut max_w = 0u32;
            let mut arg_sum = 0u32;
            let mut arg_max_w = 0u32;
            let mut has_reg_read = false;
            let mut flags = 0u8;
            for &u in &self.uses[s..e] {
                let b = self.inst_block[(u >> 2) as usize] as usize;
                let w = self.block_weight[b];
                if u & 1 != 0 {
                    // Instruction `Def`s sit at odd positions (`u & 3 == 3`);
                    // `Use`s sit at even positions (`u & 3 == 1`).
                    if u & 2 == 0 {
                        has_reg_read = true;
                    }
                    sum = sum.saturating_add(w);
                    if w > max_w {
                        max_w = w;
                    }
                    if has_loops
                        && if self.branching_loop_heuristics {
                            self.loop_spine[b]
                        } else {
                            self.loop_end[b] != NONE
                        }
                    {
                        flags |= VREG_USED_IN_HEADER;
                    }
                } else {
                    arg_sum = arg_sum.saturating_add(w);
                    if w > arg_max_w {
                        arg_max_w = w;
                    }
                }
            }
            if !has_reg_read && arg_max_w > 0 && !self.is_remat(v as u32) {
                flags |= VREG_BLOCK_ARG_ONLY;
                if max_w == 0 {
                    max_w = arg_max_w;
                    sum = arg_sum;
                }
            }
            if has_loops {
                let db = self.def_block[v];
                if db != NONE {
                    let ls = self.livein_start[v] as usize;
                    let le = self.livein_start[v + 1] as usize;
                    if self.loop_end[db as usize] != NONE && self.def_pos[v] == self.block_start[db as usize] {
                        // Block parameter of a loop header (loop-carried phi).
                        flags |= VREG_LOOP_CARRIED;
                        sum = sum.saturating_add(self.block_weight[db as usize]);
                    } else if (self.loop_end[db as usize] != NONE && ls < le)
                        || self.livein[ls..le].iter().any(|&b| self.loop_end[b as usize] != NONE)
                    {
                        flags |= VREG_LOOP_CARRIED;
                    }
                }
            }
            self.vreg_use_weight[v] = sum;
            self.vreg_max_weight[v] = max_w;
            self.vreg_hot_flags[v] = flags;
        }
    }

    /// Eviction cost tier of `v` relative to an interval starting in `cur_b`
    /// (with block weight `w_cur` and innermost loop `cur_loop`):
    /// - `0`: rematerializable constant, live-through without uses in `cur_loop`,
    ///   single-use non-spine branching-loop param, or only used in colder blocks
    /// - `1`: normal (same-depth value in a non-branching loop or loop header,
    ///   or non-hot local temporary)
    /// - `2`: multi-arm loop-carried value in a non-header arm of a branching
    ///   loop (or rematerializable loop value viewed from a cold block)
    /// - `3`: loop-carried value used on a branching loop's header spine
    /// - `4`: used in a strictly hotter block than `cur_b` (e.g. an inner loop)
    #[inline]
    fn hot_tier(&self, v: u32, w_cur: u32, cur_b: usize, cur_loop: u32, used_in_cur_loop: bool) -> u8 {
        let mw = self.vreg_max_weight[v as usize];
        if self.is_remat(v) {
            return if w_cur == 0 && mw >= 4 {
                2
            } else if mw > w_cur {
                1
            } else {
                0
            };
        }
        if mw <= w_cur && self.is_cheap_remat_base(v) {
            return 0;
        }
        if mw < w_cur {
            return 0;
        }
        if mw > w_cur {
            return if self.branching_loop_heuristics { 4 } else { 2 };
        }
        // A value live-through `cur_loop` with no register uses anywhere inside
        // `cur_loop` (including wrapped around its backedge) costs zero reloads
        // inside `cur_loop` when evicted, so never protect it ahead of active
        // inner-loop values.
        if cur_loop != NONE && !used_in_cur_loop {
            return 0;
        }
        if self.branching_loop_heuristics {
            // In a branching loop (e.g. VM dispatch or parser switch), values used
            // on the header spine run on every turn (tier 3), multi-arm loop-carried
            // values are protected over single-arm temporaries (tier 2), and
            // single-use loop-carried values never used on the header spine are
            // deprioritized (tier 0) so they do not displace hot state at the header.
            if w_cur >= 4 && cur_loop != NONE && self.loop_branching[cur_loop as usize] {
                let flags = self.vreg_hot_flags[v as usize];
                if flags & VREG_LOOP_CARRIED != 0 {
                    let uw = self.vreg_use_weight[v as usize];
                    if flags & VREG_USED_IN_HEADER != 0 {
                        return 3;
                    }
                    if uw <= w_cur.saturating_mul(2) {
                        return 0;
                    }
                    if cur_b != cur_loop as usize {
                        return 2;
                    }
                }
            }
        } else if w_cur >= 4
            && cur_loop != NONE
            && cur_b != cur_loop as usize
            && self.loop_branching[cur_loop as usize]
        {
            // Only protect same-depth loop-carried values over local temporaries
            // when `cur_b` is a non-header block of a branching loop (e.g. a rare
            // VM-dispatch or parser switch arm). Inside a loop header or a
            // non-branching loop every instruction runs on every turn, so Belady's
            // furthest-next-use rule must remain in effect to avoid spilling
            // short-lived temporaries ahead of dormant loop-carried values.
            let flags = self.vreg_hot_flags[v as usize];
            if flags & VREG_LOOP_CARRIED != 0 {
                let uw = self.vreg_use_weight[v as usize];
                if uw > w_cur.saturating_mul(2) || flags & VREG_USED_IN_HEADER != 0 {
                    return 2;
                }
            }
        }
        1
    }

    fn alloc_blocked(&mut self, id: u32, regs: &[PReg], env: &RegEnv) -> Result<(), String> {
        self.ensure_vreg_weights();
        let mut use_pos = [u32::MAX; PREG_LIMIT as usize];
        let mut block_pos = [u32::MAX; PREG_LIMIT as usize];
        let mut reg_tier = [0u8; PREG_LIMIT as usize];
        let mut reg_has_vreg = [false; PREG_LIMIT as usize];
        let mut reg_max_weight = [0u32; PREG_LIMIT as usize];
        let mut reg_use_weight = [0u32; PREG_LIMIT as usize];
        // Weight of the store and the reload that evicting the occupant of
        // the register costs (see `set_loop_spill_costs`).
        let mut reg_spill_cost = [0u32; PREG_LIMIT as usize];
        // What evicting the occupants of the register costs under
        // `EvictPolicy::Cost`: the stores they still need and their
        // reloads, at the weights of the blocks they happen in.
        let mut reg_evict_cost = [0u32; PREG_LIMIT as usize];
        let by_cost = self.evict_policy == EvictPolicy::Cost;
        let (start, end, first_use, vreg, class) = {
            let cur = &self.intervals[id as usize];
            (cur.start(), cur.end(), cur.next_reg_use(&self.uses, cur.start()), cur.vreg, cur.class)
        };
        let cur_b = self.inst_block[(start / 2) as usize] as usize;
        let w_cur = self.block_weight[cur_b];
        let cur_loop = self.loop_inner[cur_b];
        let spill_costs = self.loop_spill_costs && cur_loop != NONE && !self.loop_dispatch[cur_loop as usize];
        let cur_cost = self.spill_store_weight(vreg).saturating_add(w_cur);
        // Check uses from `start & !1` so an active interval used at the same
        // instruction as an odd `Def` (`2i + 1`) is never evicted and forced
        // back to `2i` in a ping-pong loop.
        let use_from = start & !1;
        {
            let cur = &self.intervals[id as usize];
            for a in self.active.iter().map(|e| e.id).chain(self.inactive.iter().map(|e| e.id)) {
                let it = &self.intervals[a as usize];
                if next_intersection_hinted(&it.ranges, it.scan, &cur.ranges, start, u32::MAX).is_some() {
                    let (u, used_in_cur_loop, reload_weight) = self.next_use_around(it, use_from);
                    let r = it.reg as usize;
                    use_pos[r] = use_pos[r].min(u);
                    reg_has_vreg[r] = true;
                    if by_cost {
                        let store = if self.is_remat(it.vreg) { 0 } else { self.spill_store_weight(it.vreg) };
                        reg_evict_cost[r] = reg_evict_cost[r].saturating_add(store.saturating_add(reload_weight));
                    }
                    if spill_costs && !self.is_remat(it.vreg) {
                        let cost = self.spill_store_weight(it.vreg).saturating_add(reload_weight);
                        reg_spill_cost[r] = reg_spill_cost[r].max(cost);
                    }
                    let tier = if u == u32::MAX {
                        0
                    } else {
                        self.hot_tier(it.vreg, w_cur, cur_b, cur_loop, used_in_cur_loop)
                    };
                    if tier > reg_tier[r] {
                        reg_tier[r] = tier;
                    }
                    if tier >= 2 {
                        let mw = self.vreg_max_weight[it.vreg as usize];
                        let uw = self.vreg_use_weight[it.vreg as usize];
                        if (mw, uw) > (reg_max_weight[r], reg_use_weight[r]) {
                            reg_max_weight[r] = mw;
                            reg_use_weight[r] = uw;
                        }
                    }
                }
            }
            let mut scan = std::mem::take(&mut self.fixed_scan);
            let calls = self.call_hits(&mut scan, cur, start, end);
            for &r in regs {
                let mut p = calls.at(r);
                let lim = p.unwrap_or(u32::MAX);
                if let Some(q) = self.next_explicit_fixed_below(&mut scan, r, cur, start, lim) {
                    p = Some(q);
                }
                if let Some(p) = p {
                    block_pos[r.index()] = block_pos[r.index()].min(p);
                    use_pos[r.index()] = use_pos[r.index()].min(p);
                }
            }
            self.fixed_scan = scan;
        }
        for &r in regs {
            let ri = r.index();
            if block_pos[ri] != u32::MAX && (block_pos[ri] & !1) <= start {
                use_pos[ri] = 0;
            }
            // A register that forces `cur` to split at a future fixed range /
            // clobber (or has no virtual occupant) should not outrank tier-1
            // victims, preserving loop-split avoidance at call clobbers.
            if (!reg_has_vreg[ri] || block_pos[ri] < end) && reg_tier[ri] < 1 {
                reg_tier[ri] = 1;
            }
            // Such a register also sends `cur` itself through the stack.
            if spill_costs && block_pos[ri] < end {
                reg_spill_cost[ri] = reg_spill_cost[ri].saturating_add(cur_cost);
            }
        }
        let Some(fu) = first_use else {
            // No use needs a register: spill the whole interval.
            self.slot_of(vreg, class);
            self.intervals[id as usize].spilled = true;
            self.has_spills = true;
            return Ok(());
        };
        let hint = self.hint_for(vreg);
        let mut best = None;
        for &r in regs {
            let ri = r.index();
            let up = use_pos[ri];
            if up <= fu {
                continue;
            }
            let tier = reg_tier[ri];
            let (t2_mw, t2_uw) = if tier >= 2 { (reg_max_weight[ri], reg_use_weight[ri]) } else { (0, 0) };
            // In tier 0 the loop either does not read the value or computes it
            // again (a constant), which is cheap but not free: only distance.
            let cost = if tier >= 1 { reg_spill_cost[ri] } else { 0 };
            let key = (tier, t2_mw, t2_uw, cost, Reverse(up), Some(r) != hint);
            if best.is_none_or(|(_, bk)| key < bk) {
                best = Some((r, key));
            }
        }
        let mut spill_cur = match best {
            None => true,
            Some((reg, (best_tier, _, _, _, _, _))) if (fu & !1) > start => {
                let ri = reg.index();
                if w_cur == 0 && best_tier >= 2 {
                    // Cold block: never evict a hot/loop interval when `cur`
                    // does not require a register at `start`.
                    true
                } else if (self.is_remat(vreg) || (self.vreg_max_weight[vreg as usize] <= w_cur && self.is_cheap_remat_base(vreg))) && best_tier >= 1 {
                    // Rematerializing `cur` at `fu` avoids a stack spill.
                    true
                } else if best_tier >= 2 {
                    // Every candidate holds a hot/loop-carried value: prefer
                    // spilling `cur` when `cur` is lower-tier, in a lower-weight
                    // block, or in a non-header arm with strictly lower use weight.
                    let cur_tier = self.hot_tier(vreg, w_cur, cur_b, cur_loop, true);
                    let cur_mw = self.vreg_max_weight[vreg as usize];
                    let cur_uw = self.vreg_use_weight[vreg as usize];
                    cur_tier < best_tier
                        || (cur_tier == best_tier
                            && (cur_mw < reg_max_weight[ri]
                                || (cur_b != cur_loop as usize
                                    && cur_mw == reg_max_weight[ri]
                                    && cur_uw < reg_use_weight[ri])))
                } else if self.branching_loop_heuristics
                    && best_tier >= 1
                    && self.hot_tier(vreg, w_cur, cur_b, cur_loop, true) == 0
                {
                    // Do not evict a hot/normal interval for a tier-0 interval
                    // (e.g. a single-arm loop param in a branching switch loop)
                    // that does not need a register at `start`.
                    true
                } else {
                    false
                }
            }
            Some(_) => false,
        };
        let mut best = best.map(|(r, _)| r);
        if by_cost {
            // The cheapest register to free, against `cur` waiting in its
            // slot until its first use. A tie keeps the choice above.
            let cur_wait = if (fu & !1) > start {
                let fu_w = self.block_weight[self.inst_block[(fu / 2) as usize] as usize];
                (if self.is_remat(vreg) { 0 } else { self.spill_store_weight(vreg) }).saturating_add(fu_w)
            } else {
                u32::MAX
            };
            let cheapest = regs
                .iter()
                .copied()
                .filter(|r| use_pos[r.index()] > fu)
                .min_by_key(|&r| (reg_evict_cost[r.index()], Reverse(use_pos[r.index()]), Some(r) != hint));
            if let Some(r) = cheapest {
                let c = reg_evict_cost[r.index()];
                if c < cur_wait {
                    (best, spill_cur) = (Some(r), false);
                } else if c > cur_wait {
                    spill_cur = true;
                }
            }
        }
        if spill_cur {
            // Every register is needed before `cur` needs one, or every
            // candidate is hotter than `cur` and `cur` can wait in a spill
            // slot until its first register use.
            if (fu & !1) <= start {
                return Err(format!(
                    "no register available for vreg %{vreg} at position {start} (too many simultaneously live operands)"
                ));
            }
            let (sp, lazy) = self.reload_pos((start & !1) + 2, fu);
            self.slot_of(vreg, class);
            let child = self.split(id, sp);
            self.intervals[id as usize].spilled = true;
            self.has_spills = true;
            if child != NONE {
                self.intervals[child as usize].lazy_until = lazy;
                self.push_unhandled(child);
            }
            return Ok(());
        }
        let reg = best.unwrap();
        self.assign(id, reg, env);
        if block_pos[reg.index()] < end {
            let child = self.split(id, block_pos[reg.index()] & !1);
            if child != NONE {
                self.push_unhandled(child);
            }
        }
        // Evict the other intervals in `reg` that intersect `cur`.
        let mut victims: SmallVec<[u32; 4]> = SmallVec::new();
        {
            let cur = &self.intervals[id as usize];
            for (a, ar) in self.active.iter().map(|e| (e.id, e.reg)).chain(self.inactive.iter().map(|e| (e.id, e.reg))) {
                if ar == reg.0 {
                    let it = &self.intervals[a as usize];
                    if next_intersection_hinted(&it.ranges, it.scan, &cur.ranges, start, u32::MAX).is_some() {
                        victims.push(a);
                    }
                }
            }
        }
        for v in victims {
            self.split_and_spill(v, start);
        }
        Ok(())
    }

    /// `p` (at most `limit`), or the end of the outermost loop around it
    /// that ends at or before `limit`.
    #[inline]
    fn after_loops(&self, p: u32, limit: u32) -> u32 {
        let p = p.min(limit);
        let Some(&b) = self.inst_block.get((p / 2) as usize) else { return p };
        let mut q = p;
        let mut h = self.loop_inner[b as usize];
        while h != NONE {
            let e = self.loop_end[h as usize] as usize + 1;
            let end = self.block_start.get(e).copied().unwrap_or(u32::MAX);
            if end > limit {
                break;
            }
            q = q.max(end);
            h = self.loop_parent[h as usize];
        }
        q
    }

    /// Splits `id` at `pos` (rounded down to a gap); the part after the split
    /// lives on the stack until its next register use, from where it is
    /// re-queued for allocation.
    fn split_and_spill(&mut self, id: u32, pos: u32) {
        // Spill as early as possible: right after the last register use
        // before `pos`. The value is already in its slot (stored at the
        // definition), so this costs nothing and avoids reloading a value
        // that is about to be evicted anyway (e.g. at a loop entry).
        let pe = pos & !1;
        let p = {
            let it = &self.intervals[id as usize];
            match it.uses(&self.uses).iter().rev().filter(|&&u| u & 1 != 0).map(|&u| u >> 1).find(|&u| u < pe) {
                // Not inside a loop that ends before `pos`: the blocks of
                // that loop after the use (its header, when the body is
                // laid out first) would find the value in its slot, and
                // every turn would reload it for the use (a loop-carried
                // value would also go through the slot on every turn). The
                // register is this interval's up to `pos` either way.
                Some(u) => self.after_loops((u + 2) & !1, pe),
                None => it.start(),
            }
        };
        let rem = if p <= self.intervals[id as usize].start() {
            self.intervals[id as usize].reg = NO_REG;
            self.active.retain(|a| a.id != id);
            self.inactive.retain(|a| a.id != id);
            id
        } else {
            let c = self.split(id, p);
            if let Some(e) = self.active.iter_mut().find(|a| a.id == id) {
                let it = &self.intervals[id as usize];
                e.single = it.ranges.len() == 1;
                e.cur_to = it.ranges[(it.scan as usize).min(it.ranges.len() - 1)].to;
                if e.cur_to < self.min_active_to {
                    self.min_active_to = e.cur_to;
                }
            } else if let Some(idx) = self.inactive.iter().position(|a| a.id == id) {
                let it = &self.intervals[id as usize];
                if (it.scan as usize) < it.ranges.len() {
                    let nf = it.ranges[it.scan as usize].from;
                    self.inactive[idx].next_from = nf;
                    if nf < self.min_inactive_from {
                        self.min_inactive_from = nf;
                    }
                } else {
                    self.inactive.swap_remove(idx);
                }
            }
            if c == NONE {
                return;
            }
            c
        };
        let (rs, nu, vreg, class) = {
            let it = &self.intervals[rem as usize];
            (it.start(), it.next_reg_use(&self.uses, it.start()), it.vreg, it.class)
        };
        match nu {
            None => {
                self.slot_of(vreg, class);
                self.intervals[rem as usize].spilled = true;
                self.has_spills = true;
            }
            Some(u) if (u & !1) <= rs => self.push_unhandled(rem),
            Some(u) => {
                let (q, lazy) = self.reload_pos(rs.max(pe), u);
                if q <= rs {
                    self.intervals[rem as usize].lazy_until = lazy;
                    self.push_unhandled(rem);
                    return;
                }
                self.slot_of(vreg, class);
                let c2 = self.split(rem, q);
                self.intervals[rem as usize].spilled = true;
                self.has_spills = true;
                if c2 != NONE {
                    self.intervals[c2 as usize].lazy_until = lazy;
                    self.push_unhandled(c2);
                }
            }
        }
    }

    /// Splits interval `id` at position `at`; returns the new interval
    /// covering `[at, end)` or `NONE` if there is nothing after `at`.
    fn split(&mut self, id: u32, at: u32) -> u32 {
        self.has_splits = true;
        let it = &mut self.intervals[id as usize];
        debug_assert!(at > it.start(), "split at {at} <= start {}", it.start());
        if at >= it.end() {
            return NONE;
        }
        let k = it.ranges.partition_point(|r| r.to <= at);
        let mut child_ranges: SmallVec<[Range; 2]> = SmallVec::new();
        if it.ranges[k].from < at {
            child_ranges.push(Range { from: at, to: it.ranges[k].to });
            it.ranges[k].to = at;
            child_ranges.extend_from_slice(&it.ranges[k + 1..]);
            it.ranges.truncate(k + 1);
        } else {
            child_ranges.extend_from_slice(&it.ranges[k..]);
            it.ranges.truncate(k);
        }
        let offset = it.uses(&self.uses).partition_point(|&u| (u >> 1) < at);
        let split_use = it.use_range.start + offset as u32;
        let child_uses = split_use..it.use_range.end;
        it.use_range.end = split_use;
        let child = Interval {
            vreg: it.vreg,
            class: it.class,
            ranges: child_ranges,
            use_range: child_uses,
            reg: NO_REG,
            spilled: false,
            lazy_until: 0,
            scan: 0,
        };
        self.intervals.push(child);
        (self.intervals.len() - 1) as u32
    }

    // --------------------------------------------------------- resolution

    /// Do the live ranges of two vregs intersect? (Taken to when there are
    /// too many pieces to look at.)
    fn vregs_interfere(&self, x: u32, y: u32) -> bool {
        let kx = &self.child_order[self.child_start[x as usize] as usize..self.child_start[x as usize + 1] as usize];
        let ky = &self.child_order[self.child_start[y as usize] as usize..self.child_start[y as usize + 1] as usize];
        if kx.len() * ky.len() > 256 {
            return true;
        }
        kx.iter().any(|&a| ky.iter().any(|&b| next_intersection(&self.intervals[a as usize].ranges, &self.intervals[b as usize].ranges, 0).is_some()))
    }

    /// Gives a spilled block parameter and its spilled arguments one spill
    /// slot when their live ranges allow it (no vreg of one slot is live
    /// together with one of the other): the move on the edge is then no
    /// move, instead of a load and a store per turn of a loop for a value
    /// that only waits in memory.
    fn share_slots(&mut self, f: &RaFunc) {
        let mut members: Vec<SmallVec<[u32; 2]>> = Vec::new();
        for p in 0..f.blocks.len() {
            let pb = &f.blocks[p];
            if pb.arg_len == 0 {
                continue;
            }
            let s = f.succs[pb.succ_start as usize];
            let p_end = 2 * (pb.inst_end - 1);
            let s_start = 2 * f.blocks[s as usize].inst_start;
            let pw = self.block_weight[p];
            let sw = self.block_weight[s as usize];
            for (&a, &par) in f.block_args(p).iter().zip(f.block_params(s as usize)) {
                let (sa, sp) = (self.spill_slot[a.index()], self.spill_slot[par.index()]);
                if sa == NONE || sp == NONE || sa == sp || f.vreg_class[a.index()].slot_units() != f.vreg_class[par.index()].slot_units() {
                    continue;
                }
                // When both sides of the edge are in registers and either value
                // is only spilled in strictly colder blocks (e.g. cold calls),
                // keep their slots distinct so `sink_spill_stores` can sink
                // each store out of the hot region independently;
                // `color_spill_slots` still merges disjoint slots afterward.
                let a_in_reg = self.intervals[self.child_at(a.0, p_end) as usize].reg != NO_REG;
                let par_in_reg = self.intervals[self.child_at(par.0, s_start) as usize].reg != NO_REG;
                if a_in_reg && par_in_reg {
                    let only_colder_spills = |v: usize, w: u32| {
                        let (cs, ce) = (self.child_start[v] as usize, self.child_start[v + 1] as usize);
                        let mut any = false;
                        for &cid in &self.child_order[cs..ce] {
                            let it = &self.intervals[cid as usize];
                            if it.reg == NO_REG {
                                any = true;
                                for r in &it.ranges {
                                    let mut pos = r.from;
                                    while pos < r.to {
                                        let b = self.inst_block[(pos / 2) as usize] as usize;
                                        if self.block_weight[b] >= w {
                                            return false;
                                        }
                                        pos = 2 * f.blocks[b].inst_end;
                                    }
                                }
                            }
                        }
                        any
                    };
                    if only_colder_spills(a.index(), pw) || only_colder_spills(par.index(), sw) {
                        continue;
                    }
                }
                if members.is_empty() {
                    members.resize(self.num_slots as usize, SmallVec::new());
                    for (v, &sl) in self.spill_slot.iter().enumerate() {
                        if sl != NONE {
                            members[sl as usize].push(v as u32);
                        }
                    }
                }
                let (ma, mp) = (&members[sa as usize], &members[sp as usize]);
                if ma.len() * mp.len() > 16 || ma.iter().any(|&x| mp.iter().any(|&y| self.vregs_interfere(x, y))) {
                    continue;
                }
                let moved = std::mem::take(&mut members[sa as usize]);
                for &x in &moved {
                    self.spill_slot[x as usize] = sp;
                }
                members[sp as usize].extend(moved);
            }
        }
    }

    fn loc_of(&self, id: u32) -> Loc {
        let it = &self.intervals[id as usize];
        if it.reg != NO_REG {
            Loc::Reg(PReg(it.reg))
        } else {
            debug_assert!(it.spilled, "interval of %{} neither in a register nor spilled", it.vreg);
            self.spill_loc(it.vreg)
        }
    }

    /// The piece of `vreg` covering (or most recently started before) `pos`.
    #[inline]
    fn child_at(&self, vreg: u32, pos: u32) -> u32 {
        if !self.has_splits {
            return self.vreg_interval[vreg as usize];
        }
        let s = self.child_start[vreg as usize] as usize;
        let e = self.child_start[vreg as usize + 1] as usize;
        let kids = &self.child_order[s..e];
        if kids.len() == 1 {
            return kids[0];
        }
        let k = self.child_starts[s..e].partition_point(|&st| st <= pos);
        debug_assert!(k > 0, "no piece of %{vreg} at {pos}");
        kids[k.saturating_sub(1)]
    }

    #[inline]
    fn endpoint_reg(&self, endpoint: u32) -> u8 {
        if endpoint < PREG_LIMIT {
            endpoint as u8
        } else {
            self.intervals[(endpoint - PREG_LIMIT) as usize].reg
        }
    }

    /// Index real copies by both endpoint pieces, including copies currently
    /// elided. Their weights must also count when considering a new color.
    fn build_affinities(&mut self, f: &RaFunc, env: &RegEnv, allowed: PRegSet) -> bool {
        let banks = env.allocatable.each_ref().map(|regs| {
            regs.iter().fold(PRegSet::EMPTY, |bank, &reg| bank.with(reg)).intersect(allowed)
        });
        let mut links = std::mem::take(&mut self.copy_links);
        links.clear();
        let mut has_moves = false;
        let mut ways_in: Vec<u32> = Vec::new();
        let mut add = |from: u32, to: u32, gap: u32, edge: bool, avoid: bool, free: bool| {
            if from == to || (from < PREG_LIMIT && to < PREG_LIMIT) {
                return;
            }
            let (a, b) = (self.endpoint_reg(from), self.endpoint_reg(to));
            if a == NO_REG || b == NO_REG {
                return;
            }
            let id = from.max(to) - PREG_LIMIT;
            let bank = banks[self.intervals[id as usize].class.bank()];
            if !bank.contains(PReg(a)) || !bank.contains(PReg(b)) {
                return;
            }
            has_moves |= if avoid { a == b } else { a != b };
            let b = self.inst_block[gap as usize] as usize;
            let block = &f.blocks[b];
            let mut weight = self.copy_weight[b];
            // A remaining copy can keep an edge block and its jump alive. The
            // heaviest of several ways into a later block falls into it: no jump.
            if edge && b != 0 && block.succ_len == 1 && block.inst_end - block.inst_start == 1
                && f.insts[gap as usize].op_len == 0 && f.insts[gap as usize].clobber == NO_CLOBBER
            {
                if ways_in.is_empty() {
                    ways_in = heaviest_ways_in(f, &self.copy_weight);
                }
                let to = f.succs[block.succ_start as usize] as usize;
                if to <= b || ways_in[to] != b as u32 {
                    weight = weight.saturating_mul(2);
                }
            }
            debug_assert!(weight & AVOID_LINK == 0);
            if free {
                weight = weight.div_ceil(2);
            }
            if avoid {
                weight |= AVOID_LINK;
            }
            links.push(CopyLink { from, to, weight });
        };
        for &i in &self.copy_insts {
            let ops = f.inst_operands(i as usize);
            let flags = f.insts[i as usize].flags;
            let endpoint = |r: Reg, pos| match r.as_vreg() {
                Some(v) => PREG_LIMIT + self.child_at(v.0, pos),
                None => r.bits(),
            };
            let dst = endpoint(ops[0].reg, 2 * i + 1);
            // A commuting operation costs no copy when the result shares a
            // register with either input: count the one it shares now.
            let src = if flags & INST_REUSE_COMMUTES != 0
                && let Some(o2) = ops.get(2)
                && o2.kind == OperandKind::Use
                && self.endpoint_reg(endpoint(o2.reg, 2 * i)) == self.endpoint_reg(dst)
            {
                endpoint(o2.reg, 2 * i)
            } else {
                endpoint(ops[1].reg, 2 * i)
            };
            add(src, dst, i, false, false, flags & INST_REUSE_FREE != 0);
            // A non-commuting two-address operation whose result takes the
            // register of `rm` incurs an extra scratch-bounce copy.
            if flags & INST_REUSE_HINT != 0
                && flags & INST_REUSE_COMMUTES == 0
                && let Some(o2) = ops.get(2)
                && o2.kind == OperandKind::Use
            {
                let rm = endpoint(o2.reg, 2 * i);
                if rm != src {
                    add(rm, dst, i, false, true, false);
                }
            }
        }
        for &t in &self.transfers {
            if t.from != NONE {
                add(PREG_LIMIT + t.from, PREG_LIMIT + t.to, t.gap, t.phase != 2, false, false);
            }
        }
        self.copy_links = links;
        if !has_moves {
            return false;
        }
        let len = self.intervals.len();
        self.affinity_start.clear();
        self.affinity_start.resize(len + 1, 0);
        for link in &self.copy_links {
            for endpoint in [link.from, link.to] {
                if endpoint >= PREG_LIMIT {
                    self.affinity_start[(endpoint - PREG_LIMIT) as usize + 1] += 1;
                }
            }
        }
        self.copy_pieces.clear();
        for id in 0..len {
            if self.affinity_start[id + 1] != 0 {
                self.copy_pieces.push(id as u32);
            }
            self.affinity_start[id + 1] += self.affinity_start[id];
        }
        self.affinities.clear();
        self.affinities.resize(self.affinity_start[len] as usize, (0, 0));
        self.use_fill.clear();
        self.use_fill.extend_from_slice(&self.affinity_start[..len]);
        for &CopyLink { from, to, weight } in &self.copy_links {
            for (endpoint, other) in [(from, to), (to, from)] {
                if endpoint >= PREG_LIMIT {
                    let k = &mut self.use_fill[(endpoint - PREG_LIMIT) as usize];
                    self.affinities[*k as usize] = (other, weight);
                    *k += 1;
                }
            }
        }
        true
    }

    #[inline]
    fn copy_neighbors(&self, id: u32) -> &[(u32, u32)] {
        let id = id as usize;
        &self.affinities[self.affinity_start[id] as usize..self.affinity_start[id + 1] as usize]
    }

    fn add_copy_score(scores: &mut CopyScores, reg: u8, weight: u32) {
        if let Some((_, score)) = scores.iter_mut().find(|(r, _)| *r == reg) {
            score.add(weight);
        } else {
            let mut score = CopyScore::default();
            score.add(weight);
            scores.push((reg, score));
        }
    }

    fn score_copies(&self, id: u32, changed: (u32, u8), scores: &mut CopyScores) {
        scores.clear();
        for &(endpoint, weight) in self.copy_neighbors(id) {
            let reg = if endpoint == changed.0 { changed.1 } else { self.endpoint_reg(endpoint) };
            Self::add_copy_score(scores, reg, weight);
        }
    }

    fn score_for(scores: &CopyScores, r: u8) -> CopyScore {
        scores.iter().find(|a| a.0 == r).map_or(CopyScore::default(), |a| a.1)
    }

    fn copy_blocker(&self, occ: &[Vec<(Range, u32)>], id: u32, to: u8, skip: u32) -> Result<Option<u32>, ()> {
        let it = &self.intervals[id as usize];
        if self.conflicts_with_fixed(PReg(to), it) {
            return Err(());
        }
        copy_holder(&occ[to as usize], &it.ranges, skip)
    }

    fn recolor_piece(&mut self, occ: &mut [Vec<(Range, u32)>], id: u32, to: u8) {
        let it = &mut self.intervals[id as usize];
        take(&mut occ[it.reg as usize], &it.ranges, id);
        put(&mut occ[to as usize], &it.ranges, id, &mut self.occ_scratch);
        self.occ_nonempty.insert(PReg(to));
        it.reg = to;
    }

    /// Move a single blocker to the old register or another free register.
    /// Score it with `id` already in the proposed register so their shared
    /// copies contribute only once to the combined improvement.
    fn displace(
        &self, occ: &[Vec<(Range, u32)>], id: u32, blocker: u32, gain: CopyScore, regs: &[PReg],
        scores: &mut CopyScores,
    ) -> Option<u8> {
        let cur = self.intervals[id as usize].reg;
        let blocked = self.intervals[blocker as usize].reg;
        self.score_copies(blocker, (PREG_LIMIT + id, blocked), scores);
        let without_copies = gain.difference(Self::score_for(scores, blocked));
        let mut best = None;
        for &(reg, score) in &*scores {
            if reg == blocked {
                continue;
            }
            let gain = without_copies.plus(score);
            if !gain.improves() || best.is_some_and(|(r, s)| s > gain || s == gain && r == cur) {
                continue;
            }
            if self.copy_blocker(occ, blocker, reg, id) == Ok(None) {
                best = Some((reg, gain));
            }
        }
        if let Some((reg, _)) = best {
            return Some(reg);
        }
        if !without_copies.improves() {
            return None;
        }
        // When none of the blocker's affinities can be satisfied, stop at
        // the first free register that keeps the combined move profitable.
        // Try the other half of the swap first.
        std::iter::once(PReg(cur)).chain(regs.iter().copied().filter(|r| r.0 != cur))
            .find(|r| {
                r.0 != blocked
                    && without_copies.plus(Self::score_for(scores, r.0)).improves()
                    && self.copy_blocker(occ, blocker, r.0, id) == Ok(None)
            })
            .map(|r| r.0)
    }

    /// Exchange the colors of a coalesced group and at most two blocking
    /// pieces. Neither side may interfere with a piece left in place.
    fn swap_copy_group(&mut self, occ: &mut [Vec<(Range, u32)>], members: &[u32], cur: u8, to: u8) -> bool {
        const MAX_BLOCKERS: usize = 2;
        let mut blockers = SmallVec::<[u32; MAX_BLOCKERS]>::new();
        let occupied = &occ[to as usize];
        for &id in members {
            let it = &self.intervals[id as usize];
            if self.conflicts_with_fixed(PReg(to), it) {
                return false;
            }
            for &range in &it.ranges {
                for holder in range_holders(occupied, range) {
                    if !blockers.contains(&holder) {
                        if blockers.len() == MAX_BLOCKERS {
                            return false;
                        }
                        blockers.push(holder);
                    }
                }
            }
        }
        if blockers.is_empty() || blockers.len() == 1 && members.len() == 1 {
            // The single-piece pass already tries to displace one blocker.
            return false;
        }
        let occupied = &occ[cur as usize];
        for &id in &blockers {
            let it = &self.intervals[id as usize];
            if self.conflicts_with_fixed(PReg(cur), it) {
                return false;
            }
            for &range in &it.ranges {
                if range_holders(occupied, range).any(|holder| !members.contains(&holder)) {
                    return false;
                }
            }
        }
        let mut before = CopyScore::default();
        let mut after = CopyScore::default();
        for (group, from, to) in [(members, cur, to), (&blockers, to, cur)] {
            for &id in group {
                for &(other, weight) in self.copy_neighbors(id) {
                    // Copies within or between the two groups have the
                    // same cost before and after exchanging their colors.
                    if other >= PREG_LIMIT && (members.contains(&(other - PREG_LIMIT)) || blockers.contains(&(other - PREG_LIMIT))) {
                        continue;
                    }
                    let color = self.endpoint_reg(other);
                    if color == from {
                        before.add(weight);
                    } else if color == to {
                        after.add(weight);
                    }
                }
            }
        }
        if !after.difference(before).improves() {
            return false;
        }
        for (group, color) in [(members, cur), (&blockers, to)] {
            for &id in group {
                take(&mut occ[color as usize], &self.intervals[id as usize].ranges, id);
            }
        }
        for (group, color) in [(members, to), (&blockers, cur)] {
            self.occ_nonempty.insert(PReg(color));
            for &id in group {
                let it = &mut self.intervals[id as usize];
                put(&mut occ[color as usize], &it.ranges, id, &mut self.occ_scratch);
                it.reg = color;
            }
        }
        true
    }

    /// Already-coalesced pieces can be stuck in one register because moving
    /// any one piece would split their copies. Try moving a small connected
    /// group together, preserving its internal copies.
    fn recolor_groups(&mut self, occ: &mut Vec<Vec<(Range, u32)>>, scores: &mut CopyScores, mut built: bool) {
        const MAX_PIECES: usize = 32;
        // Occupancy-list updates shift ranges. Keep the extra search
        // bounded and leave large functions on the existing path.
        let mut swaps_left = if self.inst_block.len() <= 4096 { 96 } else { 0 };
        let mut members: SmallVec<[u32; MAX_PIECES]> = SmallVec::new();
        self.use_fill.clear();
        self.use_fill.resize(self.intervals.len(), 0);
        for i in 0..self.copy_links.len() {
            let CopyLink { from, to, weight } = self.copy_links[i];
            let unsatisfied = if weight & AVOID_LINK != 0 {
                self.endpoint_reg(from) == self.endpoint_reg(to)
            } else {
                self.endpoint_reg(from) != self.endpoint_reg(to)
            };
            if !unsatisfied {
                continue;
            }
            'candidate: for endpoint in [from, to] {
                if endpoint < PREG_LIMIT {
                    continue;
                }
                let id = endpoint - PREG_LIMIT;
                if std::mem::replace(&mut self.use_fill[id as usize], 1) != 0 {
                    continue;
                }
                let cur = self.intervals[id as usize].reg;
                if swaps_left == 0 && !self.copy_neighbors(id).iter().any(|&(other, w)| w & AVOID_LINK == 0 && other >= PREG_LIMIT && self.endpoint_reg(other) == cur) {
                    continue;
                }
                members.clear();
                members.push(id);
                let mut k = 0;
                while k < members.len() {
                    let id = members[k];
                    for &(other, weight) in self.copy_neighbors(id) {
                        if weight & AVOID_LINK == 0 && other >= PREG_LIMIT && self.endpoint_reg(other) == cur {
                            let neighbor = other - PREG_LIMIT;
                            if !members.contains(&neighbor) {
                                if members.len() == MAX_PIECES {
                                    for &member in &members {
                                        self.use_fill[member as usize] = 1;
                                    }
                                    continue 'candidate;
                                }
                                members.push(neighbor);
                            }
                        }
                    }
                    k += 1;
                }
                for &id in &members {
                    self.use_fill[id as usize] = 1;
                }
                scores.clear();
                for &member in &members {
                    for &(other, weight) in self.copy_neighbors(member) {
                        if other >= PREG_LIMIT && members.contains(&(other - PREG_LIMIT)) {
                            continue;
                        }
                        Self::add_copy_score(scores, self.endpoint_reg(other), weight);
                    }
                }
                let here = Self::score_for(scores, cur);
                scores.retain(|(r, score)| *r != cur && score.difference(here).improves());
                if scores.is_empty() {
                    continue;
                }
                if !built {
                    self.build_occ(occ);
                    built = true;
                }
                scores.sort_unstable_by_key(|&(_, score)| Reverse(score));
                if members.len() > 1 {
                    for &(to, _) in &*scores {
                        if members.iter().all(|&id| self.copy_blocker(occ, id, to, NONE) == Ok(None)) {
                            for &id in &members {
                                self.recolor_piece(occ, id, to);
                            }
                            continue 'candidate;
                        }
                    }
                }
                for &(to, _) in &*scores {
                    if swaps_left == 0 {
                        break;
                    }
                    swaps_left -= 1;
                    if self.swap_copy_group(occ, &members, cur, to) {
                        break;
                    }
                }
            }
        }
    }

    /// Recolor after all splitting and spill placement is finished. Every
    /// change must improve the total number or loop weight of actual copies
    /// without worsening the other. It can coalesce part of a merge even
    /// when any individual argument must stay in its current register.
    fn recolor(&mut self, f: &RaFunc, env: &RegEnv, used: PRegSet) {
        // Every new assignment to a callee-saved register must reuse one
        // that already survives spill placement, or its already-saved pair mate.
        let mut free_saved = used;
        for &(a, b) in self.callee_pairs {
            if env.callee_saved.contains(a) && env.callee_saved.contains(b) && (used.contains(a) || used.contains(b)) {
                free_saved.insert(a);
                free_saved.insert(b);
            }
        }
        let [saved_lo, saved_hi] = env.callee_saved.0;
        let allowed = self.allocatable.intersect(PRegSet([free_saved.0[0] | !saved_lo, free_saved.0[1] | !saved_hi]));
        self.before_float_recolor.clear();
        if !self.build_affinities(f, env, allowed) {
            return;
        }
        if self.has_vectors {
            self.before_float_recolor.extend(
                self.intervals.iter().enumerate()
                    .filter(|(_, it)| it.reg != NO_REG && it.class.bank() == RegClass::Float.bank())
                    .map(|(id, it)| (id as u32, it.reg)),
            );
        }
        let regs = env.allocatable.each_ref().map(|bank| {
            bank.iter().copied().filter(|r| allowed.contains(*r)).collect::<SmallVec<[_; 32]>>()
        });
        let mut occ = std::mem::take(&mut self.occ);
        let mut built = false;
        let mut scores = CopyScores::new();
        let mut displaced = CopyScores::new();
        for _ in 0..3 {
            let mut changed = false;
            for ci in 0..self.copy_pieces.len() {
                let id = self.copy_pieces[ci];
                let neighbors = self.copy_neighbors(id);
                let cur_reg = self.intervals[id as usize].reg;
                if !neighbors.iter().any(|&(ep, w)| {
                    let r = self.endpoint_reg(ep);
                    if w & AVOID_LINK != 0 { r == cur_reg } else { r != cur_reg }
                }) {
                    continue;
                }
                let it = &self.intervals[id as usize];
                let bank = &regs[it.class.bank()];
                self.score_copies(id, (NONE, NO_REG), &mut scores);
                let here = Self::score_for(&scores, it.reg);
                let neutral_improves = CopyScore::default().difference(here).improves();
                scores.retain(|(r, score)| *r != it.reg && (*score == here || score.difference(here).improves()));
                if scores.is_empty() && !neutral_improves {
                    continue;
                }
                scores.sort_unstable_by_key(|&(_, score)| Reverse(score));
                if !built {
                    self.build_occ(&mut occ);
                    built = true;
                }
                let mut moved = false;
                for &(to, score) in &scores {
                    let Ok(holder) = self.copy_blocker(&occ, id, to, NONE) else { continue };
                    if let Some(y) = holder {
                        let Some(q) = self.displace(&occ, id, y, score.difference(here), bank, &mut displaced)
                        else { continue };
                        // Remove both pieces before inserting either: in a
                        // swap their old ranges can overlap the new ranges.
                        let (x, yit) = (&self.intervals[id as usize], &self.intervals[y as usize]);
                        take(&mut occ[x.reg as usize], &x.ranges, id);
                        take(&mut occ[yit.reg as usize], &yit.ranges, y);
                        put(&mut occ[to as usize], &x.ranges, id, &mut self.occ_scratch);
                        put(&mut occ[q as usize], &yit.ranges, y, &mut self.occ_scratch);
                        self.occ_nonempty.insert(PReg(to));
                        self.occ_nonempty.insert(PReg(q));
                        self.intervals[id as usize].reg = to;
                        self.intervals[y as usize].reg = q;
                    } else if score != here {
                        self.recolor_piece(&mut occ, id, to);
                    } else {
                        continue;
                    }
                    moved = true;
                    changed = true;
                    break;
                }
                if !moved && neutral_improves {
                    // Currently suffering an avoid collision (`here < 0`): any
                    // free register with no neighbors has score 0 and eliminates
                    // the scratch bounce.
                    if let Some(&r) = bank.iter().find(|r| {
                        r.0 != cur_reg
                            && !self.copy_neighbors(id).iter().any(|&(ep, _)| self.endpoint_reg(ep) == r.0)
                            && self.copy_blocker(&occ, id, r.0, NONE) == Ok(None)
                    }) {
                        self.recolor_piece(&mut occ, id, r.0);
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        self.recolor_groups(&mut occ, &mut scores, built);
        self.occ = occ;
    }

    /// The allocated virtual ranges of each register, sorted by start.
    /// Fixed ranges are checked separately because a fixed and a virtual
    /// name may overlap when both refer to the value of an outgoing copy.
    fn build_occ(&mut self, occ: &mut Vec<Vec<(Range, u32)>>) {
        if occ.len() < PREG_LIMIT as usize {
            occ.resize_with(PREG_LIMIT as usize, Vec::new);
            self.occ_nonempty = PRegSet::EMPTY;
        }
        for p in self.occ_nonempty.iter() {
            occ[p.index()].clear();
        }
        self.occ_nonempty = PRegSet::EMPTY;
        let bank_mask = if self.copy_pieces.is_empty() {
            u8::MAX
        } else {
            let mut m = 0u8;
            for &id in &self.copy_pieces {
                m |= 1u8 << self.intervals[id as usize].class.bank();
            }
            m
        };
        let mut unsorted = PRegSet::EMPTY;
        for (i, it) in self.intervals.iter().enumerate() {
            if it.reg != NO_REG && (bank_mask & (1u8 << it.class.bank())) != 0 {
                let pr = PReg(it.reg);
                self.occ_nonempty.insert(pr);
                let v = &mut occ[it.reg as usize];
                if let Some(&(last, _)) = v.last()
                    && it.ranges[0].from < last.from
                {
                    unsorted.insert(pr);
                }
                v.extend(it.ranges.iter().map(|&rg| (rg, i as u32)));
            }
        }
        for p in unsorted.iter() {
            occ[p.index()].sort_unstable_by_key(|x| x.0.from);
        }
    }

    /// Renumbers the 8-byte spill slots so that two slots reloaded together
    /// (or stored together) are neighbours, which `order_spill_moves` then
    /// puts side by side: one `ldp` / `stp` where the ISA has them. Slots
    /// are numbered as values happen to be spilled; which ones are read
    /// together is only known here. The reloads of each gap are taken two
    /// by two in slot order, the stores likewise; the pairs wanted most
    /// often get two neighbouring units. 16-byte slots stay where they are.
    fn pair_slots(&mut self) {
        let n = self.num_slots as usize;
        if n < 3 {
            return;
        }
        let mut want: Vec<(u32, u32)> = Vec::new();
        let mut wide: SmallVec<[u32; 4]> = SmallVec::new();
        let mut group: SmallVec<[(u8, u32); 16]> = SmallVec::new();
        let mut k = 0;
        while k < self.raw_edits.len() {
            let (gap, phase) = (self.raw_edits[k].0, self.raw_edits[k].1);
            group.clear();
            while k < self.raw_edits.len() && self.raw_edits[k].0 == gap && self.raw_edits[k].1 == phase {
                let (_, _, from, to, class) = self.raw_edits[k];
                k += 1;
                if class == RegClass::Vector {
                    for l in [from, to] {
                        if let Loc::Stack(s) = l {
                            wide.push(s);
                        }
                    }
                    continue;
                }
                match (from, to) {
                    (Loc::Stack(s), Loc::Reg(_)) => group.push((class.bank() as u8, s)),
                    (Loc::Reg(_), Loc::Stack(s)) => group.push((2 + class.bank() as u8, s)),
                    _ => {}
                }
            }
            if group.len() < 2 {
                continue;
            }
            group.sort_unstable();
            group.dedup();
            let mut i = 0;
            while i + 1 < group.len() {
                if group[i].0 == group[i + 1].0 {
                    want.push((group[i].1, group[i + 1].1));
                    i += 2;
                } else {
                    i += 1;
                }
            }
        }
        if want.iter().all(|&(a, b)| a + 1 == b) {
            return;
        }
        // Most wanted first.
        want.sort_unstable();
        let mut counted: Vec<(u32, u32, u32)> = Vec::new();
        for &(a, b) in &want {
            match counted.last_mut() {
                Some(c) if c.1 == a && c.2 == b => c.0 += 1,
                _ => counted.push((1, a, b)),
            }
        }
        counted.sort_unstable_by(|x, y| y.0.cmp(&x.0).then(x.cmp(y)));
        let mut mate = vec![NONE; n];
        for &(_, a, b) in &counted {
            if mate[a as usize] == NONE && mate[b as usize] == NONE {
                mate[a as usize] = b;
                mate[b as usize] = a;
            }
        }
        // The units that are not part of a vector slot, in order, are
        // given to the 8-byte slots: each with its mate right after it.
        let mut new = vec![NONE; n];
        for &s in &wide {
            for u in s..s + self.vector_units {
                if (u as usize) < n {
                    new[u as usize] = u;
                }
            }
        }
        let cells: Vec<u32> = (0..n as u32).filter(|&u| new[u as usize] == NONE).collect();
        let mut next = 0;
        for a in 0..n {
            if new[a] != NONE {
                continue;
            }
            new[a] = cells[next];
            next += 1;
            let b = mate[a];
            if b != NONE && new[b as usize] == NONE {
                new[b as usize] = cells[next];
                next += 1;
            }
        }
        for e in &mut self.raw_edits {
            if e.4 == RegClass::Vector {
                continue;
            }
            for l in [&mut e.2, &mut e.3] {
                if let Loc::Stack(s) = l {
                    *s = new[*s as usize];
                }
            }
        }
    }

    /// Groups the pieces per vreg, sorted by start.
    fn group_pieces(&mut self, nv: usize) {
        self.child_start.clear();
        self.child_start.resize(nv + 1, 0);
        for it in &self.intervals {
            self.child_start[it.vreg as usize + 1] += 1;
        }
        for v in 0..nv {
            self.child_start[v + 1] += self.child_start[v];
        }
        self.child_order.clear();
        self.child_order.resize(self.intervals.len(), 0);
        {
            let mut fill = std::mem::take(&mut self.tmp_blocks);
            fill.clear();
            fill.extend_from_slice(&self.child_start[..nv]);
            for (i, it) in self.intervals.iter().enumerate() {
                let k = &mut fill[it.vreg as usize];
                self.child_order[*k as usize] = i as u32;
                *k += 1;
            }
            self.tmp_blocks = fill;
        }
        for v in 0..nv {
            let (s, e) = (self.child_start[v] as usize, self.child_start[v + 1] as usize);
            if e - s > 1 {
                let ints = &self.intervals;
                self.child_order[s..e].sort_unstable_by_key(|&c| ints[c as usize].start());
            }
        }
        self.child_starts.clear();
        self.child_starts.extend(self.child_order.iter().map(|&c| self.intervals[c as usize].start()));
    }

    /// A block parameter that starts in a register where no instruction
    /// reads it for a while, while some argument arrives in the slot they
    /// share, is loaded on that edge only to sit there: around a loop,
    /// once per turn (a result carried to the exit, with a cold call in
    /// the loop that sent it to memory). It waits in the slot instead, up
    /// to the block of the first instruction that reads it, when the
    /// reloads this brings (where it is in a register afterwards, and
    /// where it is passed on to a parameter that is not in the slot) are
    /// fewer and no more weighted by loop depth, or weigh half as much at
    /// most. The edges then store what they had in a register, as they
    /// did, and the shared slot costs nothing.
    fn params_wait_in_slot(&mut self, f: &RaFunc) {
        let nv = f.vreg_class.len();
        for v in 0..nv {
            let slot = self.spill_slot[v];
            let (s, e) = (self.child_start[v] as usize, self.child_start[v + 1] as usize);
            if slot == NONE || e - s < 2 {
                continue;
            }
            let dp = self.def_pos[v];
            let db = self.def_block[v] as usize;
            if dp != 2 * f.blocks[db].inst_start {
                continue;
            }
            let Some(k) = f.block_params(db).iter().position(|p| p.index() == v) else { continue };
            let first = self.child_at(v as u32, dp);
            let it = &self.intervals[first as usize];
            if it.reg == NO_REG || it.start() != dp {
                continue;
            }
            let here = Loc::Stack(slot);
            // (count, weight) of the reloads that go and of those that come.
            let (mut gone, mut new) = ((0u32, 0u32), (0u32, 0u32));
            let mut ok = true;
            for &p in &self.preds[self.pred_start[db] as usize..self.pred_start[db + 1] as usize] {
                let pb = &f.blocks[p as usize];
                let Some(&a) = f.block_args(p as usize).get(k) else {
                    ok = false;
                    break;
                };
                if pb.succ_len != 1 || self.child_start[a.index()] == self.child_start[a.index() + 1] {
                    ok = false;
                    break;
                }
                if self.loc_of(self.child_at(a.0, 2 * (pb.inst_end - 1))) == here {
                    gone = (gone.0 + 1, gone.1.saturating_add(self.block_weight[p as usize]));
                }
            }
            if !ok || gone.0 == 0 {
                continue;
            }
            // The instructions that read it are in one block: it is in its
            // register from the start of that block to the last of them
            // (`r..r2`), and waits in the slot before and after.
            let end = it.end();
            let mut reads = it.uses(&self.uses).iter().filter(|&&u| u & 1 != 0).map(|&u| u >> 1);
            let (r, r2) = match reads.next() {
                Some(u0) => {
                    let ub = self.inst_block[(u0 / 2) as usize];
                    let mut last = u0;
                    let mut one = true;
                    for u in reads {
                        one &= self.inst_block[(u / 2) as usize] == ub;
                        last = u;
                    }
                    if !one {
                        continue;
                    }
                    (self.block_start[ub as usize], ((last | 1) + 1).min(end))
                }
                None => (end, end),
            };
            if r <= dp {
                continue;
            }
            let waits = |pos: u32| it.covers(pos) && !(r <= pos && pos < r2);
            // A reload in a block the parameter's block cannot be reached
            // from runs once, on the way out (whatever the linear order
            // makes of the cold blocks laid out after it).
            let mut seen: Vec<bool> = Vec::new();
            let mut work: Vec<u32> = Vec::new();
            let mut weight_at = |b: usize, w: u32| -> u32 {
                seen.clear();
                seen.resize(f.blocks.len(), false);
                work.clear();
                work.push(b as u32);
                seen[b] = true;
                while let Some(x) = work.pop() {
                    if x as usize == db {
                        return w;
                    }
                    for &sx in f.block_succs(x as usize) {
                        if !std::mem::replace(&mut seen[sx as usize], true) {
                            work.push(sx);
                        }
                    }
                }
                1
            };
            // The next piece, when it goes on in a register inside a block.
            if (r2 < end || r == end)
                && let Some(&nx) = self.child_order[s..e].iter().find(|&&c| self.intervals[c as usize].start() >= end) {
                    let n = &self.intervals[nx as usize];
                    let nb = self.inst_block[(n.start() / 2) as usize];
                    if n.start() == end && n.reg != NO_REG && self.block_start[nb as usize] != n.start() {
                        new = (new.0 + 1, new.1.saturating_add(weight_at(nb as usize, self.block_weight[nb as usize])));
                    }
                }
            // Blocks entered from where it waits with the value in a register.
            for &sb in &self.livein[self.livein_start[v] as usize..self.livein_start[v + 1] as usize] {
                let ss = self.block_start[sb as usize];
                let in_reg = if it.covers(ss) { r <= ss && ss < r2 } else { self.intervals[self.child_at(v as u32, ss) as usize].reg != NO_REG };
                if !in_reg {
                    continue;
                }
                for &p in &self.preds[self.pred_start[sb as usize] as usize..self.pred_start[sb as usize + 1] as usize] {
                    if waits(2 * (f.blocks[p as usize].inst_end - 1)) {
                        let w = self.block_weight[if f.blocks[p as usize].succ_len == 1 { p as usize } else { sb as usize }];
                        new = (new.0 + 1, new.1.saturating_add(weight_at(sb as usize, w)));
                    }
                }
            }
            // Parameters it is passed on to from there.
            for &u in it.uses(&self.uses).iter().filter(|&&u| u & 1 == 0 && waits(u >> 1)) {
                let b = self.inst_block[(u >> 2) as usize] as usize;
                let bl = &f.blocks[b];
                if bl.arg_len == 0 {
                    continue;
                }
                let sb = f.succs[bl.succ_start as usize] as usize;
                let ss = 2 * f.blocks[sb].inst_start;
                for (&a, &par) in f.block_args(b).iter().zip(f.block_params(sb)) {
                    if a.index() != v || self.child_start[par.index()] == self.child_start[par.index() + 1] {
                        continue;
                    }
                    if self.loc_of(self.child_at(par.0, ss)) != here {
                        new = (new.0 + 1, new.1.saturating_add(weight_at(sb, self.block_weight[b])));
                    }
                }
            }
            let fewer = (new.0 < gone.0 && new.1 <= gone.1) || (new.0 == gone.0 && new.1 < gone.1);
            if !fewer && (gone.1 == 0 || new.1.saturating_mul(2) > gone.1) {
                continue;
            }
            let reg = it.reg;
            let mut regroup = false;
            if r2 < end && r2 > dp {
                let t = self.split(first, r2);
                if t != NONE {
                    self.intervals[t as usize].spilled = true;
                    regroup = true;
                }
            }
            if r < r2 {
                let t = self.split(first, r);
                if t != NONE {
                    self.intervals[t as usize].reg = reg;
                    regroup = true;
                }
            }
            let it = &mut self.intervals[first as usize];
            it.reg = NO_REG;
            it.spilled = true;
            if regroup {
                self.group_pieces(nv);
            }
        }
    }

    /// Sends a spilled value back to its slot between two uses that are
    /// far apart. Linear scan leaves a reloaded value in its register for
    /// as long as nothing evicts it; in the linear order, the blocks
    /// between this use and the next one are often entered from blocks
    /// laid out before the reload, where the value still waits in its
    /// slot, and every such edge then reloads it (the joins of the error
    /// paths of a long function, each with a handful of values to reload).
    /// The slot holds the value wherever it is live (it is stored once, at
    /// the definition): a piece cut after one use and resumed for the next
    /// costs one reload there. The cut is made when that is fewer reloads
    /// in all, and no more of them weighted by loop depth. (The two uses
    /// may be in two pieces, in one register or two: all that lies between
    /// them goes to the slot.)
    ///
    /// The piece resumes at the start of the block of the next use, where
    /// the values resumed together are reloaded together (in pairs, where
    /// the ISA has them).
    fn trim_reloads(&mut self, f: &RaFunc) -> bool {
        const MAX_TRIES: u32 = 40;
        let nv = f.vreg_class.len();
        // (vreg, cut, where it resumes), in order.
        let mut cuts: Vec<(u32, u32, u32)> = Vec::new();
        for v in 0..nv {
            let (s, e) = (self.child_start[v] as usize, self.child_start[v + 1] as usize);
            let (ls, le) = (self.livein_start[v] as usize, self.livein_start[v + 1] as usize);
            if e - s < 2 || ls == le || !self.child_order[s..e].iter().any(|&c| self.intervals[c as usize].reg == NO_REG) {
                continue;
            }
            let first = cuts.len();
            let mut tries = 0;
            // The last use, in this piece or in the pieces before it that
            // are in registers too; where these pieces end, and where
            // they start if that is after a piece in the slot.
            let mut prev = NONE;
            let (mut run_start, mut run_end, mut slot_before) = (NONE, 0, false);
            'pieces: for ki in s..=e {
                let c = if ki < e { self.child_order[ki] } else { NONE };
                if c == NONE || self.intervals[c as usize].reg == NO_REG {
                    // What is left in a register after the last use (or
                    // without any use) only carries the value to where it
                    // is in a register again.
                    let cut = if prev != NONE { (prev | 1) + 1 } else { run_start };
                    if cut < run_end {
                        let li = &self.livein[ls..le];
                        let k = li.partition_point(|&b| self.block_start[b as usize] < cut);
                        let k2 = k + li[k..].partition_point(|&b| self.block_start[b as usize] < run_end);
                        if k < k2 && tries < MAX_TRIES {
                            tries += 1;
                            if self.cut_saves_reloads(f, v as u32, cut..run_end, true, &li[k..k2], &cuts[first..]) {
                                cuts.push((v as u32, cut, run_end));
                            }
                        }
                    }
                    (prev, run_start, run_end, slot_before) = (NONE, NONE, 0, true);
                    continue;
                }
                if run_end == 0 && slot_before {
                    run_start = self.intervals[c as usize].start();
                }
                run_end = self.intervals[c as usize].end();
                for &u in self.intervals[c as usize].uses(&self.uses) {
                    let (p, pos) = (std::mem::replace(&mut prev, u >> 1), u >> 1);
                    if p == NONE || u & 1 == 0 {
                        continue;
                    }
                    let (cut, ru) = ((p | 1) + 1, pos & !1);
                    if cut >= ru {
                        continue;
                    }
                    // It resumes at the start of the block of the use; for
                    // a use in a loop that begins after the cut, at the
                    // header (the edges entering the loop then reload it,
                    // not every turn).
                    let ub = self.block_start[self.inst_block[(ru / 2) as usize] as usize];
                    let hs = self.reload_pos(cut, ru).0;
                    let r = if hs != ru {
                        hs
                    } else if ub > cut {
                        ub
                    } else {
                        ru
                    };
                    // The blocks the value is live into that start between
                    // the cut and there.
                    let li = &self.livein[ls..le];
                    let k = li.partition_point(|&b| self.block_start[b as usize] < cut);
                    let k2 = k + li[k..].partition_point(|&b| self.block_start[b as usize] < r);
                    if k == k2 {
                        continue;
                    }
                    tries += 1;
                    if tries > MAX_TRIES {
                        break 'pieces;
                    }
                    if self.cut_saves_reloads(f, v as u32, cut..r, false, &li[k..k2], &cuts[first..]) {
                        cuts.push((v as u32, cut, r));
                    }
                }
            }
        }
        // The pieces in registers of the vreg being cut.
        let mut list: SmallVec<[u32; 8]> = SmallVec::new();
        let mut cur = NONE;
        for &(v, cut, r) in &cuts {
            if v != cur {
                cur = v;
                list.clear();
                let kids = &self.child_order[self.child_start[v as usize] as usize..self.child_start[v as usize + 1] as usize];
                list.extend(kids.iter().copied().filter(|&c| self.intervals[c as usize].reg != NO_REG));
            }
            let mut i = 0;
            while i < list.len() {
                let mut x = list[i];
                i += 1;
                let (st, en, reg) = {
                    let it = &self.intervals[x as usize];
                    (it.start(), it.end(), it.reg)
                };
                if en <= cut || st >= r || reg == NO_REG {
                    continue;
                }
                if st < cut {
                    x = self.split(x, cut);
                }
                if self.intervals[x as usize].end() > r {
                    let t = self.split(x, r);
                    self.intervals[t as usize].reg = reg;
                    list.push(t);
                }
                self.intervals[x as usize].reg = NO_REG;
                self.intervals[x as usize].spilled = true;
            }
        }
        !cuts.is_empty()
    }

    /// Is a value that is in a register at the start of block `s` and in
    /// its slot at the end of the predecessors that `in_slot` says
    /// reloaded once, at the start of the block, and not on the edges? It
    /// is when it waits in its slot on every edge, and also at the header
    /// of a loop when it does on all of two or more back edges: the edges
    /// entering the loop then load what they had in a register, once.
    fn reloads_at_start(&self, s: u32, in_slot: impl Fn(u32) -> bool) -> bool {
        let preds = &self.preds[self.pred_start[s as usize] as usize..self.pred_start[s as usize + 1] as usize];
        if preds.len() < 2 {
            return false;
        }
        let header = self.loop_end[s as usize] != NONE;
        let (mut all, mut back) = (true, 0);
        for &p in preds {
            let sl = in_slot(p);
            all &= sl;
            if p >= s {
                if sl {
                    back += 1;
                } else if !header {
                    return false;
                } else {
                    back = u32::MAX / 2;
                }
            } else if !sl && !header {
                return false;
            }
        }
        all || (header && (2..u32::MAX / 2).contains(&back))
    }

    /// Would `v`, waiting in the slot over `[cut, r)` and reloaded at `r`,
    /// cost fewer reloads than it does now (`holes`: the cuts already
    /// decided for `v`)? `gap` are the blocks that `v` is live into and
    /// that start in `[cut, r)`: it is in a register all the way there.
    /// The edges into them reload nothing any more; the edges that leave
    /// them for a block where `v` is in a register now do.
    /// (`tail`: nothing follows in a register, and nothing is reloaded at
    /// `r`.)
    fn cut_saves_reloads(&self, f: &RaFunc, v: u32, cut_range: std::ops::Range<u32>, tail: bool, gap: &[u32], holes: &[(u32, u32, u32)]) -> bool {
        let (cut, r) = (cut_range.start, cut_range.end);
        let in_slot = |pos: u32| -> bool {
            if cut <= pos && pos < r {
                return false;
            }
            self.intervals[self.child_at(v, pos) as usize].reg == NO_REG || holes.iter().any(|h| h.1 <= pos && pos < h.2)
        };
        let edge_weight = |p: u32, sb: u32| self.block_weight[if f.blocks[p as usize].succ_len == 1 { p as usize } else { sb as usize }];
        // The reloads on the edges into `sb`, where `v` is in a register,
        // with the piece cut or not: (count, weight).
        let reloads_into = |sb: u32, is_cut: bool| -> (u32, u32) {
            let slot_at_end = |p: u32| {
                let pend = 2 * (f.blocks[p as usize].inst_end - 1);
                in_slot(pend) || (is_cut && cut <= pend && pend < r)
            };
            if self.reloads_at_start(sb, slot_at_end) {
                return (1, self.block_weight[sb as usize]);
            }
            let mut n = (0u32, 0u32);
            for &p in &self.preds[self.pred_start[sb as usize] as usize..self.pred_start[sb as usize + 1] as usize] {
                if slot_at_end(p) {
                    n = (n.0 + 1, n.1 + edge_weight(p, sb));
                }
            }
            n
        };
        // (count, weight) of the reloads that go and of those that come.
        let (mut gone, mut new) = ((0u32, 0u32), (0u32, 0u32));
        let rb = if tail { NONE } else { self.inst_block[(r / 2) as usize] };
        let at_block_start = !tail && self.block_start[rb as usize] == r;
        let live = &self.livein[self.livein_start[v as usize] as usize..self.livein_start[v as usize + 1] as usize];
        // A resume at a block start needs the value on every incoming edge.
        // A layout-based loop header can precede the value's definition.
        if at_block_start && live.binary_search(&rb).is_err() {
            return false;
        }
        if tail {
            // Nothing to reload at the end.
        } else if at_block_start {
            gone = reloads_into(rb, false);
            new = reloads_into(rb, true);
        } else {
            new = (1, self.block_weight[rb as usize]);
        }
        for &sb in gap {
            let n = reloads_into(sb, false);
            gone = (gone.0 + n.0, gone.1 + n.1);
        }
        if gone.0 == 0 {
            return false;
        }
        let cb = self.inst_block[(cut / 2) as usize];
        for &p in std::iter::once(&cb).chain(gap.iter().filter(|&&b| b != cb)) {
            let pend = 2 * (f.blocks[p as usize].inst_end - 1);
            if pend >= r || !self.intervals[self.child_at(v, pend) as usize].covers(pend) {
                continue;
            }
            for &sb in f.block_succs(p as usize) {
                let ss = self.block_start[sb as usize];
                if (cut <= ss && ss < r) || (at_block_start && sb == rb) || live.binary_search(&sb).is_err() || in_slot(ss) {
                    continue;
                }
                new = (new.0 + 1, new.1 + edge_weight(p, sb));
            }
        }
        (new.0 < gone.0 && new.1 <= gone.1) || (new.0 == gone.0 && new.1 < gone.1)
    }

    /// Collect the split-piece and block-argument transfers once. The same
    /// transfers drive copy coalescing and, after recoloring, edit emission.
    fn collect_transfers(&mut self, f: &RaFunc) {
        let mut transfers = std::mem::take(&mut self.transfers);
        transfers.clear();
        let edge_gap = |p: u32, s: u32| -> (u32, u8) {
            let pb = &f.blocks[p as usize];
            if pb.succ_len == 1 { (pb.inst_end - 1, 3) } else { (f.blocks[s as usize].inst_start, 0) }
        };
        if self.has_splits {
            let nv = f.vreg_class.len();
            for v in 0..nv {
                let (s, e) = (self.child_start[v] as usize, self.child_start[v + 1] as usize);
                for k in s + 1..e {
                    let (from, to) = (self.child_order[k - 1], self.child_order[k]);
                    let (a, b) = (&self.intervals[from as usize], &self.intervals[to as usize]);
                    let gap = b.start() / 2;
                    if a.end() == b.start() && self.block_start[self.inst_block[gap as usize] as usize] != b.start() && b.reg != NO_REG {
                        debug_assert_eq!(b.start() % 2, 0);
                        transfers.push(Transfer { gap, phase: 2, from, to });
                    }
                }
            }

            for v in 0..nv {
                if self.child_start[v + 1] - self.child_start[v] < 2 {
                    continue;
                }
                for &s in &self.livein[self.livein_start[v] as usize..self.livein_start[v + 1] as usize] {
                    let sstart = self.block_start[s as usize];
                    let to = self.child_at(v as u32, sstart);
                    if self.intervals[to as usize].reg == NO_REG {
                        continue;
                    }
                    let at_end = |p: u32| self.child_at(v as u32, 2 * (f.blocks[p as usize].inst_end - 1));
                    if self.reloads_at_start(s, |p| self.intervals[at_end(p) as usize].reg == NO_REG) {
                        transfers.push(Transfer { gap: sstart / 2, phase: 0, from: NONE, to });
                        continue;
                    }
                    for &p in &self.preds[self.pred_start[s as usize] as usize..self.pred_start[s as usize + 1] as usize] {
                        let from = at_end(p);
                        if from != to {
                            let (gap, phase) = edge_gap(p, s);
                            transfers.push(Transfer { gap, phase, from, to });
                        }
                    }
                }
            }
        }
        if !f.args.is_empty() {
            for (p, pb) in f.blocks.iter().enumerate() {
                if pb.arg_len == 0 {
                    continue;
                }
                let s = f.succs[pb.succ_start as usize];
                let (gap, phase) = edge_gap(p as u32, s);
                let pend = 2 * (pb.inst_end - 1);
                let sstart = self.block_start[s as usize];
                for (&a, &par) in f.block_args(p).iter().zip(f.block_params(s as usize)) {
                    let dead = if self.has_splits {
                        self.child_start[par.index()] == self.child_start[par.index() + 1]
                    } else {
                        self.vreg_interval[par.index()] == NONE
                    };
                    if dead {
                        continue; // dead parameter
                    }
                    let from = self.child_at(a.0, pend);
                    let to = self.child_at(par.0, sstart);
                    if from != to {
                        transfers.push(Transfer { gap, phase, from, to });
                    }
                }
            }
        }
        self.transfers = transfers;
    }

    /// The physical register holding `vreg` at `pos`, if it is live in a
    /// register there.
    fn vreg_reg_at(&self, vreg: u32, pos: u32) -> Option<PReg> {
        let id = if !self.has_splits {
            let id = self.vreg_interval[vreg as usize];
            if id == NONE {
                return None;
            }
            id
        } else {
            let s = self.child_start[vreg as usize] as usize;
            let e = self.child_start[vreg as usize + 1] as usize;
            if s == e {
                return None;
            }
            let k = self.child_starts[s..e].partition_point(|&st| st <= pos);
            if k == 0 {
                return None;
            }
            self.child_order[s + k - 1]
        };
        let it = &self.intervals[id as usize];
        (it.reg != NO_REG && it.covers(pos)).then_some(PReg(it.reg))
    }

    /// If `vreg` is a 1-input remat candidate (`remat_base[vreg] = base`) and
    /// `base` is guaranteed to sit in a single physical register right before
    /// the parallel move at `(gap, phase)`, returns that register.
    fn remat_base_reg_at(&self, f: &RaFunc, vreg: u32, gap: u32, phase: u8) -> Option<PReg> {
        if !self.has_remat_base {
            return None;
        }
        let base = *self.remat_base.get(vreg as usize)?;
        if base == NONE {
            return None;
        }
        match phase {
            // Mid-block split reload before `gap`: runs right after inst `gap - 1`.
            // Position `2 * gap - 1` is `gap - 1`'s Def/clobber slot, so a piece
            // covering it was neither clobbered nor dead at `gap - 1`.
            2 => {
                if gap == 0 {
                    return None;
                }
                self.vreg_reg_at(base, 2 * gap - 1)
            }
            // Edge move before terminator `gap`: runs after phases 0/1/2 at `gap`.
            3 => self.vreg_reg_at(base, 2 * gap),
            // Block-start reload at `s`: runs before block `s`'s first instruction.
            // Every predecessor must arrive with `base` in the same register.
            0 => {
                let s = self.inst_block[gap as usize] as usize;
                let sstart = self.block_start[s];
                if sstart != 2 * gap || f.block_params(s).contains(&VReg(base)) {
                    return None;
                }
                let (ps, pe) = (self.pred_start[s] as usize, self.pred_start[s + 1] as usize);
                if ps == pe {
                    return None;
                }
                // If `base` itself is reloaded at the start of `s` in Phase 0,
                // its register does not yet hold `base` before Phase 0 runs.
                if self.reloads_at_start(s as u32, |p| {
                    self.vreg_reg_at(base, 2 * (f.blocks[p as usize].inst_end - 1)).is_none()
                }) {
                    return None;
                }
                let mut common: Option<PReg> = None;
                for &p in &self.preds[ps..pe] {
                    let pb = &f.blocks[p as usize];
                    let r = if pb.succ_len == 1 {
                        // Phase 3 of `p` already placed `base` into its `sstart` location.
                        self.vreg_reg_at(base, sstart)?
                    } else {
                        // Edge moves run in this Phase 0; read at the terminator's Def/clobber
                        // slot so a terminator def or clobber cannot alias `base`'s register.
                        self.vreg_reg_at(base, 2 * (pb.inst_end - 1) + 1)?
                    };
                    if let Some(prev) = common {
                        if prev != r {
                            return None;
                        }
                    } else {
                        common = Some(r);
                    }
                }
                common
            }
            _ => None,
        }
    }

    fn build_raw_edits(&mut self, f: &RaFunc) -> Result<(), String> {
        let nv = f.vreg_class.len();
        self.piece_read.clear();
        if !self.fast && self.has_spills {
            self.piece_read.resize(self.intervals.len(), false);
        }
        let mut slot_read = if self.has_remat_base && self.num_slots > 0 {
            vec![false; self.num_slots as usize]
        } else {
            Vec::new()
        };
        // Transfers between split pieces and across CFG edges.
        self.raw_edits.clear();
        for &Transfer { gap, phase, from, to } in &self.transfers {
            let dst = &self.intervals[to as usize];
            let source = if from == NONE {
                if let Some(r_base) = self.remat_base_reg_at(f, dst.vreg, gap, phase) {
                    Loc::RematBase(dst.vreg, Some(r_base))
                } else {
                    self.spill_loc(dst.vreg)
                }
            } else {
                let src = &self.intervals[from as usize];
                if src.reg == NO_REG && !self.is_remat(src.vreg) {
                    if let Some(r_base) = self.remat_base_reg_at(f, src.vreg, gap, phase) {
                        Loc::RematBase(src.vreg, Some(r_base))
                    } else {
                        self.loc_of(from)
                    }
                } else {
                    self.loc_of(from)
                }
            };
            if from != NONE && matches!(source, Loc::Reg(_)) && !self.piece_read.is_empty() {
                self.piece_read[from as usize] = true;
            }
            let dest = self.loc_of(to);
            if source == dest {
                continue;
            }
            if from != NONE {
                let src = &self.intervals[from as usize];
                // The argument's own slot (shared with the parameter, see
                // `share_slots`) already holds it.
                if matches!(source, Loc::Reg(_)) && dest == Loc::Stack(self.spill_slot[src.vreg as usize]) {
                    continue;
                }
                if src.class != dst.class {
                    return Err(format!("block argument %{} and parameter %{} differ in class", src.vreg, dst.vreg));
                }
            }
            if !slot_read.is_empty()
                && let Loc::Stack(s) = source
            {
                slot_read[s as usize] = true;
            }
            self.raw_edits.push((gap, phase, source, dest, dst.class));
        }

        // Spill stores after definitions.
        if self.num_slots > 0 {
            // When 1-input remat eliminated all reloads of a spilled value,
            // omit its spill store too (unless a shared-slot block parameter
            // still reads the slot). Resolve shared-slot parameter edge stores
            // first so any stack-to-stack read they introduce marks its source
            // slot live before regular spill stores are filtered.
            let mut param_edges_done = if !slot_read.is_empty() { vec![false; nv] } else { Vec::new() };
            let mut deferred_stores: Vec<(u32, u8, Loc, Loc, RegClass)> = Vec::new();
            loop {
                let mut newly_read = false;
                for v in 0..nv {
                    let slot = self.spill_slot[v];
                    if slot == NONE {
                        continue;
                    }
                    if !slot_read.is_empty() && (!slot_read[slot as usize] || param_edges_done[v]) {
                        continue;
                    }
                    let s = self.child_start[v] as usize;
                    if s == self.child_start[v + 1] as usize {
                        continue;
                    }
                    let dp = self.def_pos[v];
                    let first = self.child_at(v as u32, dp);
                    let Loc::Reg(r) = self.loc_of(first) else { continue };
                    let db = self.def_block[v];
                    let class = f.vreg_class[v];
                    if !param_edges_done.is_empty() {
                        param_edges_done[v] = true;
                    }
                    if dp == 2 * f.blocks[db as usize].inst_start
                        && let Some(k) = f.block_params(db as usize).iter().position(|p| p.index() == v)
                    {
                        let (ps, pe) = (self.pred_start[db as usize] as usize, self.pred_start[db as usize + 1] as usize);
                        let arg_of = |p: u32| f.block_args(p as usize).get(k).copied();
                        let all_args = self.preds[ps..pe].iter().all(|&p| f.blocks[p as usize].succ_len == 1 && arg_of(p).is_some());
                        let shared = |a: VReg| self.spill_slot[a.index()] == slot;
                        if all_args && self.preds[ps..pe].iter().any(|&p| shared(arg_of(p).unwrap())) {
                            for pi in ps..pe {
                                let p = self.preds[pi];
                                let a = arg_of(p).unwrap();
                                if shared(a) {
                                    continue;
                                }
                                let pb = &f.blocks[p as usize];
                                let aid = self.child_at(a.0, 2 * (pb.inst_end - 1));
                                let ait = &self.intervals[aid as usize];
                                let from = if ait.reg == NO_REG && !self.is_remat(a.0) {
                                    if let Some(r_base) = self.remat_base_reg_at(f, a.0, pb.inst_end - 1, 3) {
                                        Loc::RematBase(a.0, Some(r_base))
                                    } else {
                                        self.loc_of(aid)
                                    }
                                } else {
                                    self.loc_of(aid)
                                };
                                if from != Loc::Stack(slot) {
                                    if matches!(from, Loc::Reg(_)) && !self.piece_read.is_empty() {
                                        self.piece_read[aid as usize] = true;
                                    }
                                    if !slot_read.is_empty()
                                        && let Loc::Stack(src_slot) = from
                                        && !slot_read[src_slot as usize]
                                    {
                                        slot_read[src_slot as usize] = true;
                                        newly_read = true;
                                    }
                                    deferred_stores.push((pb.inst_end - 1, 3, from, Loc::Stack(slot), class));
                                }
                            }
                        } else {
                            if !self.piece_read.is_empty() {
                                self.piece_read[first as usize] = true;
                            }
                            deferred_stores.push((f.blocks[db as usize].inst_start, 1, Loc::Reg(r), Loc::Stack(slot), class));
                        }
                    } else {
                        let i = dp / 2;
                        if !self.piece_read.is_empty() {
                            self.piece_read[first as usize] = true;
                        }
                        deferred_stores.push((i + 1, 2, Loc::Reg(r), Loc::Stack(slot), class));
                    }
                }
                if !newly_read {
                    break;
                }
            }
            self.raw_edits.extend(deferred_stores);
        }

        if self.raw_edits.len() > 1 {
            self.raw_edits.sort_by_key(|e| (e.0, e.1));
        }
        Ok(())
    }

    fn swap_float_colors(&mut self) {
        for (id, reg) in &mut self.before_float_recolor {
            std::mem::swap(&mut self.intervals[*id as usize].reg, reg);
        }
    }

    /// Recoloring can change which parallel moves need the vector scratch
    /// slot. Keep the previous float-bank colors if they need fewer wide
    /// scratch operations.
    fn resolve_edits(&mut self, f: &RaFunc, edits: &mut Vec<Edit>) -> Result<(), String> {
        let mut wide_scratch = self.sequence_edits(f, edits)?;
        if self.vector_scratch {
            // The scratch location takes vectors: no cycle costs a slot.
            return Ok(());
        }
        if wide_scratch != 0 && self.before_float_recolor.iter().any(|&(id, reg)| self.intervals[id as usize].reg != reg) {
            self.swap_float_colors();
            std::mem::swap(&mut self.raw_edits, &mut self.alternate_edits);
            std::mem::swap(&mut self.piece_read, &mut self.alternate_piece_read);
            std::mem::swap(edits, &mut self.alternate_sequence);
            let before = self.sequence_edits(f, edits)?;
            if before < wide_scratch {
                wide_scratch = before;
            } else {
                self.swap_float_colors();
                std::mem::swap(&mut self.raw_edits, &mut self.alternate_edits);
                std::mem::swap(&mut self.piece_read, &mut self.alternate_piece_read);
                std::mem::swap(edits, &mut self.alternate_sequence);
            }
        }
        if wide_scratch != 0 {
            let slot = self.new_slot(RegClass::Vector);
            self.vector_scratch_slot = slot;
            for e in edits.iter_mut().filter(|e| e.class == RegClass::Vector) {
                // The reserved scratch register only holds 64 bits.
                if e.from == Loc::Scratch {
                    e.from = Loc::Stack(slot);
                }
                if e.to == Loc::Scratch {
                    e.to = Loc::Stack(slot);
                }
            }
        }
        Ok(())
    }

    fn resolve(&mut self, f: &RaFunc, env: &RegEnv, out: &mut RaOutput) -> Result<(), String> {
        let nv = f.vreg_class.len();
        if self.has_splits {
            self.group_pieces(nv);
        }
        if self.has_spills {
            if !self.has_splits {
                self.group_pieces(nv);
            }
            if !self.fast {
                self.share_slots(f);
                self.params_wait_in_slot(f);
                if self.trim_reloads(f) {
                    self.group_pieces(nv);
                }
            }
        }
        let mut used = PRegSet::EMPTY;
        for it in &self.intervals {
            if it.reg != NO_REG {
                used.insert(PReg(it.reg));
            } else if !it.spilled {
                return Err(format!("internal: piece of %{} left unallocated", it.vreg));
            }
        }
        if !self.has_splits && !self.has_spills && f.args.is_empty() {
            self.transfers.clear();
            if !self.fast && !self.copy_insts.is_empty() {
                self.recolor(f, env, used);
            }
            out.edits.clear();
        } else {
            self.collect_transfers(f);
            if !self.fast {
                self.recolor(f, env, used);
            }
            self.resolve_edits(f, &mut out.edits)?;
        }
        if self.fast {
            out.used = used;
        } else {
            for it in &self.intervals {
                if it.reg != NO_REG {
                    out.used.insert(PReg(it.reg));
                }
            }
        }

        // Operand allocations. When no interval was split or spilled, every
        // vreg has one register for its whole lifetime.
        out.allocs.resize(f.operands.len(), PReg(0));
        if !self.has_splits && !self.has_spills {
            for (oi, &op) in f.operands.iter().enumerate() {
                out.allocs[oi] = match op.reg.as_vreg() {
                    None => op.reg.to_preg(),
                    Some(v) => {
                        let id = self.vreg_interval[v.index()];
                        debug_assert!(id != NONE && self.intervals[id as usize].reg != NO_REG);
                        PReg(self.intervals[id as usize].reg)
                    }
                };
            }
        } else {
            // Instruction index `i` (and `pos`) is monotonic, so a per-vreg
            // forward cursor avoids binary searches in `child_at`.
            self.use_fill.clear();
            self.use_fill.extend_from_slice(&self.child_start[..nv]);
            for (i, ri) in f.insts.iter().enumerate() {
                for k in 0..ri.op_len as usize {
                    let oi = ri.op_start as usize + k;
                    let op = f.operands[oi];
                    out.allocs[oi] = match op.reg.as_vreg() {
                        None => op.reg.to_preg(),
                        Some(v) => {
                            let pos = match op.kind {
                                OperandKind::Use | OperandKind::EarlyDef => 2 * i as u32,
                                OperandKind::Def => 2 * i as u32 + 1,
                            };
                            let vi = v.index();
                            let end = self.child_start[vi + 1] as usize;
                            let mut cur = self.use_fill[vi] as usize;
                            if cur + 1 < end {
                                while cur + 1 < end && self.child_starts[cur + 1] <= pos {
                                    cur += 1;
                                }
                                self.use_fill[vi] = cur as u32;
                            }
                            let c = self.child_order[cur];
                            let it = &self.intervals[c as usize];
                            if it.reg == NO_REG || !it.covers(pos) {
                                return Err(format!("internal: operand %{} at inst {i} has no register", v.0));
                            }
                            if op.kind == OperandKind::Use && !self.piece_read.is_empty() {
                                self.piece_read[c as usize] = true;
                            }
                            PReg(it.reg)
                        }
                    };
                }
            }
        }

        if self.has_spills && !self.piece_read.is_empty() {
            let mut is_base = if self.has_remat_base { vec![false; nv] } else { Vec::new() };
            if self.has_remat_base {
                for &b in &self.remat_base {
                    if b != NONE {
                        is_base[b as usize] = true;
                    }
                }
            }
            for v in 0..nv {
                let rematable = self.is_remat(v as u32) || (self.has_remat_base && self.remat_base[v] != NONE);
                if !rematable || (!is_base.is_empty() && is_base[v]) {
                    continue;
                }
                let dp = self.def_pos[v];
                if dp == NONE || (dp & 1) == 0 {
                    continue;
                }
                let def_inst = dp / 2;
                let ri = &f.insts[def_inst as usize];
                if ri.clobber != NO_CLOBBER {
                    continue;
                }
                let ops = &f.operands[ri.op_start as usize..ri.op_start as usize + ri.op_len as usize];
                let mut single_def = true;
                let mut saw_v = false;
                for op in ops {
                    if op.kind != OperandKind::Use {
                        if op.kind == OperandKind::Def && op.reg.as_vreg() == Some(VReg(v as u32)) && !saw_v {
                            saw_v = true;
                        } else {
                            single_def = false;
                            break;
                        }
                    }
                }
                if !single_def || !saw_v || self.child_start[v] == self.child_start[v + 1] {
                    continue;
                }
                let first = self.child_at(v as u32, dp);
                if self.intervals[first as usize].reg != NO_REG && !self.piece_read[first as usize] {
                    out.dead_remat_defs.push((v as u32, def_inst));
                }
            }
        }

        out.num_spill_slots = self.num_slots;
        Ok(())
    }

    /// One `raedits` line (see [`edit_stats_enabled`]): `count:weight`
    /// pairs, the weight summing the loop weight of the block each move
    /// runs in. In order: copy instructions left as copies (vreg to vreg,
    /// to a fixed register, from a fixed register), two-address results
    /// that share no register with an input they could reuse; block
    /// parameters by where their argument and they are on the edge (same
    /// place, register to register, register to slot, slot to register,
    /// slot to slot, other); then the allocator's moves by kind (register
    /// to register, store, reload, slot to slot, rematerialization,
    /// through the scratch) and place (block start, before the
    /// terminator, elsewhere).
    fn print_edit_stats(&self, f: &RaFunc, out: &RaOutput) {
        let mut line = String::from("raedits");
        let mut put = |n: u32, w: u64| line.push_str(&format!(" {n}:{w}"));
        let weight = |i: u32| u64::from(self.block_weight[self.inst_block[i as usize] as usize]);
        let mut copies = [(0u32, 0u64); 4];
        for &i in &self.copy_insts {
            let ri = &f.insts[i as usize];
            let k = ri.op_start as usize;
            let commuted = ri.flags & INST_REUSE_COMMUTES != 0 && ri.op_len >= 3 && out.allocs[k] == out.allocs[k + 2];
            if out.allocs[k] == out.allocs[k + 1] || commuted {
                continue;
            }
            let c = match (f.operands[k].reg.as_vreg(), f.operands[k + 1].reg.as_vreg()) {
                _ if ri.flags & INST_IS_MOVE == 0 => 3,
                (Some(_), Some(_)) => 0,
                (None, _) => 1,
                _ => 2,
            };
            copies[c] = (copies[c].0 + 1, copies[c].1 + weight(i));
        }
        let mut params = [(0u32, 0u64); 6];
        let has_pieces = self.has_splits || self.has_spills;
        let dead = |v: VReg| {
            if has_pieces { self.child_start[v.index()] == self.child_start[v.index() + 1] } else { self.vreg_interval[v.index()] == NONE }
        };
        for (p, pb) in f.blocks.iter().enumerate() {
            if pb.arg_len == 0 {
                continue;
            }
            let sb = f.succs[pb.succ_start as usize] as usize;
            for (&a, &par) in f.block_args(p).iter().zip(f.block_params(sb)) {
                if dead(par) || dead(a) {
                    continue;
                }
                let from = self.loc_of(self.child_at(a.0, 2 * (pb.inst_end - 1)));
                let to = self.loc_of(self.child_at(par.0, 2 * f.blocks[sb].inst_start));
                let c = match (from, to) {
                    _ if from == to => 0,
                    (Loc::Reg(_), Loc::Reg(_)) => 1,
                    (Loc::Reg(_), Loc::Stack(_)) => 2,
                    (Loc::Stack(_), Loc::Reg(_)) => 3,
                    (Loc::Stack(_), Loc::Stack(_)) => 4,
                    _ => 5,
                };
                params[c] = (params[c].0 + 1, params[c].1 + u64::from(self.block_weight[p]));
            }
        }
        let mut edits = [[(0u32, 0u64); 3]; 6];
        for e in &out.edits {
            let kind = match (e.from, e.to) {
                (Loc::Scratch, _) | (_, Loc::Scratch) => 5,
                (Loc::Remat(_), _) | (Loc::RematBase(_, _), _) => 4,
                (Loc::Reg(_), Loc::Reg(_)) => 0,
                (Loc::Reg(_), Loc::Stack(_)) => 1,
                (Loc::Stack(_), Loc::Reg(_)) => 2,
                _ => 3,
            };
            let bl = &f.blocks[self.inst_block[e.gap as usize] as usize];
            let place = if e.gap == bl.inst_start { 0 } else if e.gap + 1 == bl.inst_end { 1 } else { 2 };
            let x = &mut edits[kind][place];
            *x = (x.0 + 1, x.1 + weight(e.gap));
        }
        for (n, w) in copies.into_iter().chain(params).chain(edits.into_iter().flatten()) {
            put(n, w);
        }
        eprintln!("{line}");
    }

    fn sequence_edits(&mut self, f: &RaFunc, edits: &mut Vec<Edit>) -> Result<usize, String> {
        edits.clear();
        self.build_raw_edits(f)?;
        if self.raw_edits.is_empty() {
            return Ok(0);
        }
        let mut wide_scratch = 0;
        self.pair_slots();
        let mut k = 0;
        while k < self.raw_edits.len() {
            let (gap, phase) = (self.raw_edits[k].0, self.raw_edits[k].1);
            let mut e = k;
            self.pm_in.clear();
            while e < self.raw_edits.len() && self.raw_edits[e].0 == gap && self.raw_edits[e].1 == phase {
                let r = self.raw_edits[e];
                let m = (r.2, r.3, r.4);
                if !self.pm_in.contains(&m) {
                    self.pm_in.push(m);
                }
                e += 1;
            }
            self.pm_out.clear();
            sequentialize_with_fanout(&self.pm_in, &mut self.pm_work, &mut self.pm_out);
            order_spill_moves(&mut self.pm_out);
            for &(from, to, class) in &self.pm_out {
                wide_scratch += (class == RegClass::Vector && (from == Loc::Scratch || to == Loc::Scratch)) as usize;
                edits.push(Edit { gap, from, to, class });
            }
            k = e;
        }
        Ok(wide_scratch)
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod range_scan_tests {
    use super::*;

    fn rs(v: &[(u32, u32)]) -> Vec<Range> {
        v.iter().map(|&(from, to)| Range { from, to }).collect()
    }

    /// Position by position.
    fn naive(a: &[Range], b: &[Range], from: u32) -> Option<u32> {
        let covers = |l: &[Range], p: u32| l.iter().any(|r| r.from <= p && p < r.to);
        let end = a.iter().chain(b).map(|r| r.to).max().unwrap_or(0);
        (from..end).find(|&p| covers(a, p) && covers(b, p))
    }

    #[test]
    fn overlap_at_from_is_found_whatever_the_bound() {
        // An active interval: it covers `from`, so the answer is `from`.
        let a = rs(&[(0, 4), (10, 20)]);
        let cur = rs(&[(12, 14), (16, 30)]);
        assert_eq!(next_intersection(&a, &cur, 12), Some(12));
        assert_eq!(next_intersection_below(&a, &cur, 12, 13), Some(12));
        // A bound at or below `from` excludes everything.
        assert_eq!(next_intersection_below(&a, &cur, 12, 12), None);
        assert_eq!(next_intersection_below(&a, &cur, 12, 0), None);
    }

    #[test]
    fn intersection_at_or_after_the_bound_is_skipped() {
        // An inactive interval that comes back at 40.
        let a = rs(&[(0, 10), (40, 50)]);
        let cur = rs(&[(20, 60)]);
        assert_eq!(next_intersection(&a, &cur, 20), Some(40));
        assert_eq!(next_intersection_below(&a, &cur, 20, 41), Some(40));
        // Boundary: the bound itself is excluded.
        assert_eq!(next_intersection_below(&a, &cur, 20, 40), None);
        assert_eq!(next_intersection_below(&a, &cur, 20, 30), None);
    }

    #[test]
    fn holes_and_touching_ends_do_not_intersect() {
        // `cur` lives in the hole of `a`, ranges are half-open.
        let a = rs(&[(0, 10), (20, 30)]);
        let cur = rs(&[(10, 20)]);
        assert_eq!(next_intersection(&a, &cur, 10), None);
        assert_eq!(next_intersection(&cur, &a, 10), None);
        // One position past the hole.
        let cur = rs(&[(10, 21)]);
        assert_eq!(next_intersection(&a, &cur, 10), Some(20));
        assert_eq!(next_intersection_below(&a, &cur, 10, 21), Some(20));
        assert_eq!(next_intersection_below(&a, &cur, 10, 20), None);
        // Many short ranges, all in holes of the other list (gallops).
        let a: Vec<Range> = (0..100).map(|k| Range { from: 4 * k, to: 4 * k + 2 }).collect();
        let b: Vec<Range> = (0..100).map(|k| Range { from: 4 * k + 2, to: 4 * k + 4 }).collect();
        assert_eq!(next_intersection(&a, &b, 0), None);
        let b2 = rs(&[(2, 4), (397, 399)]);
        assert_eq!(next_intersection(&a, &b2, 0), Some(397));
    }

    #[test]
    fn matches_a_position_by_position_scan() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut rnd = |n: u32| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % n as u64) as u32
        };
        let list = |rnd: &mut dyn FnMut(u32) -> u32| {
            let mut v = Vec::new();
            let mut p = rnd(6);
            for _ in 0..rnd(12) {
                let len = 1 + rnd(5);
                v.push(Range { from: p, to: p + len });
                p += len + 1 + rnd(6);
            }
            v
        };
        for _ in 0..20_000 {
            let a = list(&mut rnd);
            let b = list(&mut rnd);
            let from = rnd(60);
            let limit = rnd(80);
            let want = naive(&a, &b, from);
            assert_eq!(next_intersection(&a, &b, from), want, "{a:?} {b:?} from {from}");
            assert_eq!(next_intersection_below(&a, &b, from, limit), want.filter(|&p| p < limit), "{a:?} {b:?} from {from} limit {limit}");
            for i in 0..=a.len() {
                let pos = rnd(70);
                let k = i + a[i..].iter().position(|r| r.to > pos).unwrap_or(a.len() - i);
                assert_eq!(seek_range(&a, i, pos), k);
                // Any hint, stale or past the end, gives the first index.
                let first = a.iter().position(|r| r.to > pos).unwrap_or(a.len());
                assert_eq!(seek_hint(&a, rnd(16), pos), first);
                let hint = rnd(16);
                let want = naive(&a, &b, from).filter(|&p| p < limit);
                assert_eq!(next_intersection_hinted(&a, hint, &b, from, limit), want, "{a:?} {b:?} hint {hint}");
            }
        }
    }
}

#[cfg(test)]
mod copy_optimization_tests {
    use super::*;
    use OperandKind::{Def, EarlyDef, Use};

    fn inst(f: &mut RaFunc, ops: &[(Reg, OperandKind)], flags: u8, clobber: u16) {
        let start = f.operands.len() as u32;
        f.operands.extend(ops.iter().map(|&(reg, kind)| Operand::new(reg, kind)));
        f.add_inst(start, flags, clobber);
    }

    #[test]
    fn argument_register_can_hold_a_value_still_used_at_the_call() {
        let mut f = RaFunc::default();
        let value = f.new_vreg(RegClass::Int).into();
        let arg = PReg(0).into();
        let clobbers = f.add_clobber_set(PRegSet::EMPTY.with(PReg(0)));
        let env = RegEnv {
            allocatable: [vec![PReg(1), PReg(0)], vec![]],
            callee_saved: PRegSet::EMPTY.with(PReg(1)),
            partially_saved: PRegSet::EMPTY,
            vector_units: 2,
        };
        f.begin_block();
        inst(&mut f, &[(value, Def)], 0, NO_CLOBBER);
        inst(&mut f, &[(arg, Def), (value, Use)], INST_IS_MOVE, NO_CLOBBER);
        inst(&mut f, &[(value, Use), (arg, Use)], 0, clobbers);

        let mut allocator = RegAllocator::new();
        let mut out = RaOutput::default();
        allocator.run(&f, &env, &mut out).unwrap();
        assert_eq!(out.allocs, [PReg(0); 5]);
        assert!(out.edits.is_empty());
        assert!(!out.used.contains(PReg(1)));

        // A use after the call needs the callee-saved register for the whole interval.
        inst(&mut f, &[(value, Use)], 0, NO_CLOBBER);
        allocator.run(&f, &env, &mut out).unwrap();
        assert_eq!(out.allocs, [PReg(1), PReg(0), PReg(1), PReg(1), PReg(0), PReg(1)]);
        assert!(out.edits.is_empty());
    }

    #[test]
    fn argument_copy_preserves_other_fixed_values_before_and_after_it() {
        let env = RegEnv {
            allocatable: [vec![PReg(0), PReg(1)], vec![]],
            callee_saved: PRegSet::EMPTY,
            partially_saved: PRegSet::EMPTY,
            vector_units: 2,
        };
        for prior_use in [false, true] {
            let mut f = RaFunc::default();
            let value = f.new_vreg(RegClass::Int).into();
            let arg = PReg(0).into();
            f.begin_block();
            inst(&mut f, &[(value, Def)], 0, NO_CLOBBER);
            if prior_use {
                inst(&mut f, &[(arg, Use)], 0, NO_CLOBBER);
            }
            inst(&mut f, &[(arg, Def), (value, Use)], INST_IS_MOVE, NO_CLOBBER);
            inst(&mut f, &[(arg, Use), (value, Use)], 0, NO_CLOBBER);
            if !prior_use {
                inst(&mut f, &[(arg, EarlyDef), (value, Use)], 0, NO_CLOBBER);
            }
            let mut out = RaOutput::default();
            RegAllocator::new().run(&f, &env, &mut out).unwrap();
            assert_eq!(out.allocs[0], PReg(1));
            assert_eq!(out.allocs.last(), Some(&PReg(1)));
            assert!(out.edits.is_empty());
        }
    }

    fn copy_group() -> RegAllocator {
        let mut allocator = RegAllocator::new();
        allocator.fixed.resize_with(PREG_LIMIT as usize, Vec::new);
        allocator.fixed_copy.resize(4, None);
        for (id, (reg, from, to)) in [(0, 0, 4), (0, 8, 12), (1, 2, 6), (1, 10, 14)].into_iter().enumerate() {
            allocator.intervals.push(Interval {
                vreg: id as u32,
                class: RegClass::Int,
                ranges: smallvec::smallvec![Range { from, to }],
                use_range: 0..0,
                reg,
                spilled: false,
                lazy_until: 0,
                scan: 0,
            });
        }
        allocator.copy_links = vec![
            CopyLink { from: PREG_LIMIT, to: PREG_LIMIT + 1, weight: 1 },
            CopyLink { from: PREG_LIMIT, to: 1, weight: 1 },
            CopyLink { from: PREG_LIMIT + 1, to: 1, weight: 1 },
        ];
        allocator.affinity_start = vec![0, 2, 4, 4, 4];
        allocator.affinities = vec![(PREG_LIMIT + 1, 1), (1, 1), (PREG_LIMIT, 1), (1, 1)];
        allocator
    }

    #[test]
    fn coalesced_group_swaps_with_two_blockers() {
        let mut allocator = copy_group();
        let mut occ = Vec::new();
        allocator.recolor_groups(&mut occ, &mut CopyScores::new(), false);
        assert_eq!(allocator.intervals.iter().map(|it| it.reg).collect::<Vec<_>>(), [1, 1, 0, 0]);
        assert_eq!(occ[0].iter().map(|&(_, id)| id).collect::<Vec<_>>(), [2, 3]);
        assert_eq!(occ[1].iter().map(|&(_, id)| id).collect::<Vec<_>>(), [0, 1]);
    }

    /// The state of a loop over text: a dozen pieces and more that already share
    /// a register, and copies at both ends of the chain.
    #[test]
    fn long_coalesced_group_moves_together() {
        for (pieces, moves) in [(7u32, true), (32, true), (33, false)] {
            let mut allocator = RegAllocator::new();
            allocator.fixed.resize_with(PREG_LIMIT as usize, Vec::new);
            allocator.fixed_copy.resize(4 * pieces as usize, None);
            for id in 0..pieces {
                allocator.intervals.push(Interval {
                    vreg: id,
                    class: RegClass::Int,
                    ranges: smallvec::smallvec![Range { from: 4 * id, to: 4 * id + 4 }],
                    use_range: 0..0,
                    reg: 0,
                    spilled: false,
                    lazy_until: 0,
                    scan: 0,
                });
            }
            let mut links: Vec<_> = (1..pieces).map(|id| CopyLink { from: PREG_LIMIT + id - 1, to: PREG_LIMIT + id, weight: 1 }).collect();
            links.push(CopyLink { from: PREG_LIMIT, to: 1, weight: 1 });
            links.push(CopyLink { from: PREG_LIMIT + pieces - 1, to: 1, weight: 1 });
            for id in 0..pieces {
                allocator.affinity_start.push(allocator.affinities.len() as u32);
                for l in &links {
                    if l.from == PREG_LIMIT + id {
                        allocator.affinities.push((l.to, l.weight));
                    } else if l.to == PREG_LIMIT + id {
                        allocator.affinities.push((l.from, l.weight));
                    }
                }
            }
            allocator.affinity_start.push(allocator.affinities.len() as u32);
            allocator.copy_links = links;
            allocator.recolor_groups(&mut Vec::new(), &mut CopyScores::new(), false);
            assert!(allocator.intervals.iter().all(|it| it.reg == u8::from(moves)), "{pieces} pieces");
        }
    }

    #[test]
    fn heaviest_way_into_a_block_is_the_only_one_so_heavy() {
        let ways = |succs: &[&[u32]], weight: &[u32]| {
            let mut f = RaFunc::default();
            for s in succs {
                let succ_start = f.succs.len() as u32;
                f.succs.extend_from_slice(s);
                f.blocks.push(RaBlock { succ_start, succ_len: s.len() as _, ..Default::default() });
            }
            heaviest_ways_in(&f, weight)
        };
        // 0 -> 1, 2; 1 -> 3; 2 -> 3: both orders, then as heavy, then alone.
        let diamond: &[&[u32]] = &[&[1, 2], &[3], &[3], &[]];
        assert_eq!(ways(diamond, &[8, 5, 3, 8]), [NONE, NONE, NONE, 1]);
        assert_eq!(ways(diamond, &[8, 3, 5, 8]), [NONE, NONE, NONE, 2]);
        assert_eq!(ways(diamond, &[8, 4, 4, 8]), [NONE; 4]);
        // Two ways from one block are one.
        assert_eq!(ways(&[&[1, 1], &[]], &[8, 8]), [NONE; 2]);
        // The second heaviest counts whichever comes first.
        assert_eq!(ways(&[&[3], &[3], &[3], &[]], &[2, 7, 7, 1]), [NONE; 4]);
        assert_eq!(ways(&[&[3], &[3], &[3], &[]], &[7, 2, 6, 1]), [NONE, NONE, NONE, 0]);
    }

    #[test]
    fn copy_group_swap_respects_fixed_registers_and_hot_copies() {
        for fixed in [false, true] {
            let mut allocator = copy_group();
            if fixed {
                allocator.fixed[0].push(Range { from: 4, to: 5 });
                allocator.fixed_nonempty.insert(PReg(0));
            } else {
                // Saving two cold copies is insufficient if the swap
                // gives up a copy already coalesced on a loop backedge.
                allocator.affinities.push((1, 4));
                allocator.affinity_start[3..].fill(5);
            }
            let mut occ = Vec::new();
            allocator.build_occ(&mut occ);
            assert!(!allocator.swap_copy_group(&mut occ, &[0, 1], 0, 1));
            assert_eq!(allocator.intervals.iter().map(|it| it.reg).collect::<Vec<_>>(), [0, 0, 1, 1]);
        }
    }

    #[test]
    fn callee_pair_mate_is_free_for_recolor() {
        let mut allocator = RegAllocator::default();
        const PAIRS: &[(PReg, PReg)] = &[(PReg(19), PReg(20))];
        let mut env = RegEnv {
            allocatable: [vec![PReg(0), PReg(19), PReg(20)], vec![]],
            callee_saved: PRegSet::EMPTY,
            partially_saved: PRegSet::EMPTY,
            vector_units: 2,
        };
        env.callee_saved.insert(PReg(19));
        env.callee_saved.insert(PReg(20));
        allocator.set_callee_pairs(PAIRS, &env);
        assert_eq!(allocator.callee_mate(PReg(19)), Some(PReg(20)));
        assert_eq!(allocator.callee_mate(PReg(20)), Some(PReg(19)));
        assert_eq!(allocator.callee_mate(PReg(21)), None);
        allocator.intervals.push(Interval {
            vreg: 0,
            class: RegClass::Int,
            reg: NO_REG,
            spilled: false,
            ranges: SmallVec::from_slice(&[Range { from: 0, to: 2 }]),
            use_range: 0..0,
            scan: 0,
            lazy_until: 0,
        });
        allocator.last_reg = vec![NO_REG];
        allocator.copy_class = vec![0];
        allocator.class_reg = vec![NO_REG];
        allocator.assign(0, PReg(19), &env);
        assert!(allocator.used_callee.contains(PReg(19)));
        assert!(allocator.used_callee.contains(PReg(20)));
    }
}

#[cfg(test)]
mod hotness_eviction_tests {
    use super::*;
    use OperandKind::{Def, Use};

    fn inst(f: &mut RaFunc, ops: &[(Reg, OperandKind)]) {
        let start = f.operands.len() as u32;
        f.operands.extend(ops.iter().map(|&(reg, kind)| Operand::new(reg, kind)));
        f.add_inst(start, 0, NO_CLOBBER);
    }

    fn int_env(n: u8) -> RegEnv {
        RegEnv {
            allocatable: [(0..n).map(PReg).collect(), vec![]],
            callee_saved: PRegSet::EMPTY,
            partially_saved: PRegSet::EMPTY,
            vector_units: 2,
        }
    }

    #[test]
    fn cold_block_does_not_evict_hot_loop_registers() {
        // 3 registers: `a` and `b` are hot loop-carried values; cold block B2
        // creates two cold temps `t0`, `t1` where `t0` is used sooner than
        // `a`/`b`. B2 must spill `t0`, never `a` or `b`, and hot loop blocks
        // must have zero spill edits.
        let mut f = RaFunc::default();
        let a = f.new_vreg(RegClass::Int);
        let b = f.new_vreg(RegClass::Int);
        let t0 = f.new_vreg(RegClass::Int);
        let t1 = f.new_vreg(RegClass::Int);

        // B0: entry (hot)
        f.begin_block();
        f.block_cold.push(false);
        inst(&mut f, &[(a.into(), Def)]);
        inst(&mut f, &[(b.into(), Def)]);
        inst(&mut f, &[]);
        f.add_succ(1);

        // B1: loop header (hot)
        f.begin_block();
        f.block_cold.push(false);
        inst(&mut f, &[(a.into(), Use), (b.into(), Use)]);
        inst(&mut f, &[(a.into(), Use), (b.into(), Use)]);
        f.add_succ(2);
        f.add_succ(3);

        // B2: cold slow path inside loop layout
        f.begin_block();
        f.block_cold.push(true);
        inst(&mut f, &[(t0.into(), Def)]);
        inst(&mut f, &[(t1.into(), Def)]);
        inst(&mut f, &[(t1.into(), Use)]);
        inst(&mut f, &[(t0.into(), Use)]);
        f.add_succ(4);

        // B3: hot body
        f.begin_block();
        f.block_cold.push(false);
        inst(&mut f, &[(a.into(), Use), (b.into(), Use)]);
        f.add_succ(4);

        // B4: hot latch test
        f.begin_block();
        f.block_cold.push(false);
        inst(&mut f, &[(a.into(), Use), (b.into(), Use)]);
        f.add_succ(5);
        f.add_succ(6);

        // B5: hot backedge
        f.begin_block();
        f.block_cold.push(false);
        inst(&mut f, &[]);
        f.add_succ(1);

        // B6: exit
        f.begin_block();
        f.block_cold.push(false);
        inst(&mut f, &[(a.into(), Use), (b.into(), Use)]);

        let mut ra = RegAllocator::new();
        let mut out = RaOutput::default();
        ra.run(&f, &int_env(3), &mut out).unwrap();

        assert_eq!(ra.block_weight[2], 0, "cold block must have weight 0");
        assert_eq!(ra.loop_inner[2], NONE, "cold block must be excluded from hot loop body");
        assert_eq!(ra.spill_slot[a.index()], NONE, "hot loop reg `a` must not spill:\n{}", ra.dump());
        assert_eq!(ra.spill_slot[b.index()], NONE, "hot loop reg `b` must not spill:\n{}", ra.dump());
        assert_ne!(ra.spill_slot[t0.index()], NONE, "cold temp `t0` should spill instead");
        for e in &out.edits {
            let blk = ra.inst_block[e.gap as usize];
            assert_eq!(blk, 2, "unexpected edit outside cold block B2: {e:?} (block {blk})");
        }

        // Also verify a cold block laid out at the end jumping back to a loop
        // header does not extend the hot loop's `loop_end`, and spills a
        // cold block-parameter whose first use is after block start rather than
        // evicting active hot loop registers.
        let mut f2 = RaFunc::default();
        let h0 = f2.new_vreg(RegClass::Int);
        let h1 = f2.new_vreg(RegClass::Int);
        let h2 = f2.new_vreg(RegClass::Int);
        let cold_p = f2.new_vreg(RegClass::Int);
        let cold_arg = f2.new_vreg(RegClass::Int);

        // B0: entry (hot)
        f2.begin_block();
        f2.block_cold.push(false);
        inst(&mut f2, &[(h0.into(), Def)]);
        inst(&mut f2, &[(h1.into(), Def)]);
        inst(&mut f2, &[(h2.into(), Def)]);
        inst(&mut f2, &[]);
        f2.add_succ(1);

        // B1: loop header (hot)
        f2.begin_block();
        f2.block_cold.push(false);
        inst(&mut f2, &[(h0.into(), Use), (h1.into(), Use), (h2.into(), Use)]);
        f2.add_succ(2);
        f2.add_succ(5);

        // B2: hot latch test
        f2.begin_block();
        f2.block_cold.push(false);
        inst(&mut f2, &[(h0.into(), Use), (h1.into(), Use), (h2.into(), Use)]);
        f2.add_succ(3);
        f2.add_succ(4);

        // B3: hot backedge
        f2.begin_block();
        f2.block_cold.push(false);
        inst(&mut f2, &[]);
        f2.add_succ(1);

        // B4: hot exit
        f2.begin_block();
        f2.block_cold.push(false);
        inst(&mut f2, &[(h0.into(), Use), (h1.into(), Use), (h2.into(), Use)]);

        // B5: cold edge block -> B6
        f2.begin_block();
        f2.block_cold.push(true);
        inst(&mut f2, &[(cold_arg.into(), Def)]);
        inst(&mut f2, &[]);
        f2.add_succ(6);
        f2.add_arg(cold_arg);

        // B6: cold slow path at the end jumping back to loop header B1
        f2.begin_block();
        f2.block_cold.push(true);
        f2.add_param(cold_p);
        inst(&mut f2, &[]);
        inst(&mut f2, &[(cold_p.into(), Use)]);
        f2.add_succ(1);

        let mut out2 = RaOutput::default();
        ra.run(&f2, &int_env(3), &mut out2).unwrap();
        assert_eq!(ra.loop_end[1], 3, "cold backedge from B6 must not extend hot loop_end");
        assert_eq!(ra.block_weight[5], 0);
        assert_eq!(ra.block_weight[6], 0);
    }

    #[test]
    fn vm_dispatch_rare_arm_spills_temp_not_hot_loop_state() {
        // Models a high-pressure VM dispatch loop (4 regs): `ip`, `sp`, `vm`
        // are hot loop-carried state used in the header and hot arms; rare
        // switch arm B5 (NOT marked cold, same loop depth) creates temporaries
        // `t0`, `t1`. Even though `t0`'s next use is closer than `ip`/`sp`/`vm`,
        // B5 must spill `t0` rather than evicting `ip`, `sp`, or `vm`.
        let mut f = RaFunc::default();
        let ip = f.new_vreg(RegClass::Int);
        let sp = f.new_vreg(RegClass::Int);
        let vm = f.new_vreg(RegClass::Int);
        let t0 = f.new_vreg(RegClass::Int);
        let t1 = f.new_vreg(RegClass::Int);

        // B0: entry
        f.begin_block();
        inst(&mut f, &[(ip.into(), Def)]);
        inst(&mut f, &[(sp.into(), Def)]);
        inst(&mut f, &[(vm.into(), Def)]);
        inst(&mut f, &[]);
        f.add_succ(1);

        // B1: VM dispatch header
        f.begin_block();
        inst(&mut f, &[(ip.into(), Use), (sp.into(), Use), (vm.into(), Use)]);
        for succ in 2..=7 {
            f.add_succ(succ);
        }

        // B2, B3, B4: hot opcode arms
        for _ in 2..=4 {
            f.begin_block();
            inst(&mut f, &[(ip.into(), Use), (sp.into(), Use), (vm.into(), Use)]);
            f.add_succ(1);
        }

        // B5: rare high-pressure opcode arm (NOT cold)
        f.begin_block();
        inst(&mut f, &[(t0.into(), Def)]);
        inst(&mut f, &[(t1.into(), Def)]);
        inst(&mut f, &[(t1.into(), Use)]);
        inst(&mut f, &[(t0.into(), Use)]);
        f.add_succ(1);

        // B6: another hot arm after B5
        f.begin_block();
        inst(&mut f, &[(ip.into(), Use), (sp.into(), Use), (vm.into(), Use)]);
        f.add_succ(1);

        // B7: exit
        f.begin_block();
        inst(&mut f, &[(ip.into(), Use), (sp.into(), Use), (vm.into(), Use)]);

        let mut ra = RegAllocator::new();
        let mut out = RaOutput::default();
        ra.set_evict_policy(EvictPolicy::NextUse);
        ra.run(&f, &int_env(4), &mut out).unwrap();

        assert_eq!(ra.spill_slot[ip.index()], NONE, "`ip` must stay in register:\n{}", ra.dump());
        assert_eq!(ra.spill_slot[sp.index()], NONE, "`sp` must stay in register:\n{}", ra.dump());
        assert_eq!(ra.spill_slot[vm.index()], NONE, "`vm` must stay in register:\n{}", ra.dump());
        assert_ne!(ra.spill_slot[t0.index()], NONE, "rare-arm temp `t0` should spill:\n{}", ra.dump());
        for e in &out.edits {
            let blk = ra.inst_block[e.gap as usize];
            assert_eq!(blk, 5, "unexpected spill/reload outside rare arm B5: {e:?} (block {blk})");
        }
        let next_use_weight = ra.int_loop_spill_weight(&out);

        // By cost, `t0` costs a store and a reload in B5, `ip` only the
        // reload: it was stored once, before the loop.
        ra.set_evict_policy(EvictPolicy::Cost);
        ra.run(&f, &int_env(4), &mut out).unwrap();
        assert_eq!(ra.spill_slot[t0.index()], NONE, "`t0` keeps its register:\n{}", ra.dump());
        assert_ne!(ra.spill_slot[ip.index()], NONE, "`ip` waits in its slot:\n{}", ra.dump());
        assert_eq!(ra.spill_slot[sp.index()], NONE, "{}", ra.dump());
        assert_eq!(ra.spill_slot[vm.index()], NONE, "{}", ra.dump());
        for e in &out.edits {
            let blk = ra.inst_block[e.gap as usize] as usize;
            let reload_in_b5 = blk == 5 && matches!(e.from, Loc::Stack(_));
            assert!(reload_in_b5 || ra.loop_inner[blk] == NONE, "store or reload in the loop: {e:?} (block {blk})\n{:?}", out.edits);
        }
        assert!(ra.int_loop_spill_weight(&out) < next_use_weight, "{:?}", out.edits);
    }

    #[test]
    fn all_tier2_eviction_always_makes_progress() {
        // All 3 registers hold tier-2 hot loop-carried values with distinct
        // use weights (`h0` hottest, `h1` medium, `h2` least hot). Inside rare
        // arm B4, `cur` is defined on an instruction that also reads `h0`
        // (`(fu & !1) <= start`), forcing eviction of a tier-2 value.
        // Allocation must terminate cleanly and evict the lowest-weight
        // tier-2 candidate (`h2`), never ping-ponging with `h0`.
        let mut f = RaFunc::default();
        let h0 = f.new_vreg(RegClass::Int);
        let h1 = f.new_vreg(RegClass::Int);
        let h2 = f.new_vreg(RegClass::Int);
        let cur = f.new_vreg(RegClass::Int);

        // B0: entry
        f.begin_block();
        inst(&mut f, &[(h0.into(), Def)]);
        inst(&mut f, &[(h1.into(), Def)]);
        inst(&mut f, &[(h2.into(), Def)]);
        inst(&mut f, &[]);
        f.add_succ(1);

        // B1: loop header
        f.begin_block();
        inst(&mut f, &[(h0.into(), Use), (h1.into(), Use), (h2.into(), Use)]);
        for succ in 2..=5 {
            f.add_succ(succ);
        }

        // B2, B3: hot arms heavily using `h0` and `h1`
        for _ in 2..=3 {
            f.begin_block();
            inst(&mut f, &[(h0.into(), Use), (h1.into(), Use)]);
            inst(&mut f, &[(h0.into(), Use), (h0.into(), Use)]);
            f.add_succ(1);
        }

        // B4: rare arm defining `cur` while reading `h0` on the same instruction
        f.begin_block();
        inst(&mut f, &[(cur.into(), Def), (h0.into(), Use)]);
        inst(&mut f, &[(cur.into(), Use)]);
        f.add_succ(1);

        // B5: exit
        f.begin_block();
        inst(&mut f, &[(h0.into(), Use), (h1.into(), Use), (h2.into(), Use)]);

        let mut ra = RegAllocator::new();
        let mut out = RaOutput::default();
        ra.set_evict_policy(EvictPolicy::NextUse);
        ra.run(&f, &int_env(3), &mut out).unwrap();

        assert_eq!(ra.spill_slot[h0.index()], NONE, "hottest loop reg `h0` must not be evicted:\n{}", ra.dump());
        assert_eq!(ra.spill_slot[h1.index()], NONE, "medium-hot loop reg `h1` must not be evicted:\n{}", ra.dump());
        assert_ne!(ra.spill_slot[h2.index()], NONE, "lowest-weight tier-2 reg `h2` should be evicted:\n{}", ra.dump());
        let next_use_weight = ra.int_loop_spill_weight(&out);

        // By cost, `h1` and `h2` cost the same (stored before the loop,
        // reloaded on the way out of B4): either may go, never `h0`.
        ra.set_evict_policy(EvictPolicy::Cost);
        ra.run(&f, &int_env(3), &mut out).unwrap();
        assert_eq!(ra.spill_slot[h0.index()], NONE, "{}", ra.dump());
        let spilled = [h1, h2].iter().filter(|v| ra.spill_slot[v.index()] != NONE).count();
        assert_eq!(spilled, 1, "{}", ra.dump());
        assert_eq!(ra.int_loop_spill_weight(&out), next_use_weight, "{:?}", out.edits);
    }

    #[test]
    fn non_branching_loop_uses_furthest_next_use() {
        // Models a tight high-pressure non-branching loop (like unrolled nbody):
        // 4 registers hold 3 loop-carried values (`a`, `b`, `c`, each used >2x
        // per turn) plus short-lived temp `tmp`. When `tmp2` needs a register
        // right before `tmp`'s use while `c` is dormant until the end of the
        // loop, every instruction in the loop runs on every turn, so Belady's
        // furthest-next-use must evict `c` rather than spilling `tmp`.
        let mut f = RaFunc::default();
        let a = f.new_vreg(RegClass::Int);
        let b = f.new_vreg(RegClass::Int);
        let c = f.new_vreg(RegClass::Int);
        let tmp = f.new_vreg(RegClass::Int);
        let tmp2 = f.new_vreg(RegClass::Int);

        // B0: entry
        f.begin_block();
        inst(&mut f, &[(a.into(), Def)]);
        inst(&mut f, &[(b.into(), Def)]);
        inst(&mut f, &[(c.into(), Def)]);
        inst(&mut f, &[]);
        f.add_succ(1);

        // B1: non-branching hot loop header/body
        f.begin_block();
        inst(&mut f, &[(tmp.into(), Def), (a.into(), Use), (b.into(), Use)]);
        inst(&mut f, &[(tmp2.into(), Def), (a.into(), Use), (b.into(), Use)]);
        inst(&mut f, &[(tmp.into(), Use), (tmp2.into(), Use)]);
        inst(&mut f, &[(a.into(), Use), (b.into(), Use)]);
        inst(&mut f, &[(c.into(), Use), (c.into(), Use), (c.into(), Use)]);
        f.add_succ(2);
        f.add_succ(3);

        // B2: split backedge latch
        f.begin_block();
        inst(&mut f, &[]);
        f.add_succ(1);

        // B3: exit
        f.begin_block();
        inst(&mut f, &[(a.into(), Use), (b.into(), Use), (c.into(), Use)]);

        let mut ra = RegAllocator::new();
        let mut out = RaOutput::default();
        ra.run(&f, &int_env(4), &mut out).unwrap();

        assert!(!ra.loop_branching[1], "non-branching loop must not be marked branching");
        assert_eq!(ra.spill_slot[tmp.index()], NONE, "short-lived temp `tmp` must not spill:\n{}", ra.dump());
        assert_ne!(ra.spill_slot[c.index()], NONE, "dormant loop-carried `c` should spill instead:\n{}", ra.dump());
    }

    #[test]
    fn branching_loop_header_uses_furthest_next_use() {
        // Even in a branching loop (`loop_branching[1] == true`), the loop
        // header B1 itself runs on every turn, so a short-lived temp `tmp` in
        // B1 must not be evicted ahead of a dormant loop-carried value `c`.
        let mut f = RaFunc::default();
        let a = f.new_vreg(RegClass::Int);
        let b = f.new_vreg(RegClass::Int);
        let c = f.new_vreg(RegClass::Int);
        let tmp = f.new_vreg(RegClass::Int);
        let tmp2 = f.new_vreg(RegClass::Int);

        // B0: entry
        f.begin_block();
        inst(&mut f, &[(a.into(), Def)]);
        inst(&mut f, &[(b.into(), Def)]);
        inst(&mut f, &[(c.into(), Def)]);
        inst(&mut f, &[]);
        f.add_succ(1);

        // B1: branching loop header
        f.begin_block();
        inst(&mut f, &[(tmp.into(), Def), (a.into(), Use), (b.into(), Use)]);
        inst(&mut f, &[(tmp2.into(), Def), (a.into(), Use), (b.into(), Use)]);
        inst(&mut f, &[(tmp.into(), Use), (tmp2.into(), Use)]);
        inst(&mut f, &[(a.into(), Use), (b.into(), Use)]);
        f.add_succ(2);
        f.add_succ(3);
        f.add_succ(4);

        // B2: hot arm using `c`
        f.begin_block();
        inst(&mut f, &[(c.into(), Use), (c.into(), Use), (c.into(), Use)]);
        f.add_succ(1);

        // B3: second in-loop arm
        f.begin_block();
        inst(&mut f, &[(a.into(), Use), (b.into(), Use)]);
        f.add_succ(1);

        // B4: exit
        f.begin_block();
        inst(&mut f, &[(a.into(), Use), (b.into(), Use), (c.into(), Use)]);

        let mut ra = RegAllocator::new();
        let mut out = RaOutput::default();
        ra.run(&f, &int_env(4), &mut out).unwrap();

        assert!(ra.loop_branching[1], "multi-arm loop must be marked branching");
        assert_eq!(ra.spill_slot[tmp.index()], NONE, "header temp `tmp` must not spill:\n{}", ra.dump());
        assert_ne!(ra.spill_slot[c.index()], NONE, "dormant `c` should spill instead:\n{}", ra.dump());
    }

    #[test]
    fn pgo_block_weight_scaling_handles_zero_and_u64_max_without_overflow() {
        assert_eq!(scale_pgo_weight(0, 0), 0);
        assert_eq!(scale_pgo_weight(0, u64::MAX), 0);
        assert_eq!(scale_pgo_weight(1, 100), 1);
        assert_eq!(scale_pgo_weight(100, 100), 100);

        let w_1 = scale_pgo_weight(1, u64::MAX);
        let w_1k = scale_pgo_weight(1_000, u64::MAX);
        let w_1m = scale_pgo_weight(1_000_000, u64::MAX);
        let w_max = scale_pgo_weight(u64::MAX, u64::MAX);
        assert!(0 < w_1 && w_1 < w_1k && w_1k < w_1m && w_1m < w_max && w_max <= MAX_PGO_BLOCK_WEIGHT);

        // Verify regalloc uses PGO weights without panic/overflow on extreme u64::MAX / 0 counts,
        // weighting cold blocks at 0 and hot blocks strictly higher than warm blocks.
        let mut f = RaFunc::default();
        let a = f.new_vreg(RegClass::Int);
        let b = f.new_vreg(RegClass::Int);
        let c = f.new_vreg(RegClass::Int);
        // block 0 (entry, warm = 100): defs c (cold-only), then a, b (hot) -> branches to 1 (hot = u64::MAX) or 2 (cold = 0).
        f.begin_block();
        inst(&mut f, &[(c.into(), Def)]);
        inst(&mut f, &[(a.into(), Def)]);
        inst(&mut f, &[(b.into(), Def)]);
        f.add_succ(1);
        f.add_succ(2);
        // block 1 (hot = u64::MAX): uses a, b -> jumps to 3.
        f.begin_block();
        inst(&mut f, &[(a.into(), Use), (b.into(), Use)]);
        f.add_succ(3);
        // block 2 (cold = 0): uses c -> jumps to 3.
        f.begin_block();
        inst(&mut f, &[(c.into(), Use)]);
        f.add_succ(3);
        // block 3 (exit = 100): uses a.
        f.begin_block();
        inst(&mut f, &[(a.into(), Use)]);
        f.block_pgo = vec![100, u64::MAX, 0, 100];

        let mut ra = RegAllocator::new();
        let mut out = RaOutput::default();
        ra.run(&f, &int_env(2), &mut out).unwrap();
        assert_eq!(ra.block_weight[2], 0, "zero-count PGO block must have weight 0");
        assert!(ra.block_weight[1] > ra.block_weight[0], "hot block weight must exceed warm block");
        assert!(ra.block_weight[1] <= MAX_PGO_BLOCK_WEIGHT);
        assert_eq!(ra.spill_slot[a.index()], NONE, "hot value `a` should stay in register");
        assert_eq!(ra.spill_slot[b.index()], NONE, "hot value `b` should stay in register");
        assert_ne!(ra.spill_slot[c.index()], NONE, "cold-only value `c` should spill");
    }

    /// A value that is live-through an inner branching loop (used in an outer
    /// or sibling loop, never inside the inner loop) must not receive tier-2
    /// protection inside the inner loop and force active inner-loop temps to
    /// spill.
    #[test]
    fn dormant_live_through_value_evicts_before_inner_loop_temp() {
        let mut f = RaFunc::default();
        let dormant = f.new_vreg(RegClass::Int);
        let a = f.new_vreg(RegClass::Int);
        let b = f.new_vreg(RegClass::Int);
        let tmp = f.new_vreg(RegClass::Int);

        // B0: entry defines dormant, a, b -> B1 (outer loop header).
        f.begin_block();
        inst(&mut f, &[(dormant.into(), Def)]);
        inst(&mut f, &[(a.into(), Def)]);
        inst(&mut f, &[(b.into(), Def)]);
        f.add_succ(1);

        // B1: inner branching loop header -> B2 (arm 1), B3 (arm 2), B4 (exit).
        f.begin_block();
        inst(&mut f, &[(a.into(), Use)]);
        f.add_succ(2);
        f.add_succ(3);
        f.add_succ(4);

        // B2: inner loop arm defines short-lived `tmp` while `a`, `b`, and
        // `dormant` are all live. Only 3 registers available: `dormant` (zero
        // uses in B1..B3, only used in sibling loop B5) must evict instead of `tmp`.
        f.begin_block();
        inst(&mut f, &[(tmp.into(), Def), (a.into(), Use)]);
        inst(&mut f, &[(b.into(), Use)]);
        inst(&mut f, &[(tmp.into(), Use), (a.into(), Use)]);
        f.add_succ(1);

        // B3: second in-loop arm (makes loop B1 branching).
        f.begin_block();
        inst(&mut f, &[(b.into(), Use)]);
        f.add_succ(1);

        // B4: preheader to sibling loop (avoids critical edge B1 -> B5).
        f.begin_block();
        inst(&mut f, &[]);
        f.add_succ(5);

        // B5: sibling loop header (same depth, uses `dormant` heavily so
        // `dormant` gets `mw == 4`, `uw > 8`, and `VREG_LOOP_CARRIED`).
        f.begin_block();
        inst(&mut f, &[(dormant.into(), Use), (dormant.into(), Use), (dormant.into(), Use)]);
        f.add_succ(6);
        f.add_succ(7);

        // B6: sibling loop latch.
        f.begin_block();
        inst(&mut f, &[]);
        f.add_succ(5);

        // B7: exit
        f.begin_block();
        inst(&mut f, &[(a.into(), Use), (b.into(), Use), (dormant.into(), Use)]);

        let mut ra = RegAllocator::new();
        let mut out = RaOutput::default();
        ra.run(&f, &int_env(3), &mut out).unwrap();

        assert!(ra.loop_branching[1], "loop B1 must be marked branching");
        assert_eq!(ra.spill_slot[tmp.index()], NONE, "hot inner-loop `tmp` must not spill:\n{}", ra.dump());
        assert_ne!(ra.spill_slot[dormant.index()], NONE, "live-through `dormant` should spill in B2:\n{}", ra.dump());
    }

    #[test]
    fn sink_spill_stores_sinks_adjacent_slots_when_no_pairs_or_colder() {
        // B0 (hot, weight 10) stores two adjacent spill slots s0, s1 and branches
        // to B1 (hot, weight 10, neither slot read) and B2 (cold, weight 1, reads both).
        let env = int_env(4);
        let mut f = RaFunc::default();
        let _v0 = f.new_vreg(RegClass::Int);
        let _v1 = f.new_vreg(RegClass::Int);
        f.begin_block(); // B0: insts 0..2
        inst(&mut f, &[]);
        inst(&mut f, &[]);
        f.add_succ(1);
        f.add_succ(2);
        f.begin_block(); // B1: insts 2..3
        inst(&mut f, &[]);
        f.begin_block(); // B2: insts 3..5
        inst(&mut f, &[]);
        inst(&mut f, &[]);
        let mut out = RaOutput {
            edits: vec![
                Edit { gap: 1, from: Loc::Reg(PReg(0)), to: Loc::Stack(0), class: RegClass::Int },
                Edit { gap: 1, from: Loc::Reg(PReg(1)), to: Loc::Stack(1), class: RegClass::Int },
                Edit { gap: 3, from: Loc::Stack(0), to: Loc::Reg(PReg(0)), class: RegClass::Int },
                Edit { gap: 3, from: Loc::Stack(1), to: Loc::Reg(PReg(1)), class: RegClass::Int },
            ],
            num_spill_slots: 2,
            ..Default::default()
        };
        sink_spill_stores_with(&f, &env, &[10, 10, 1], false, &mut out);
        assert!(
            out.edits.iter().filter(|e| matches!(e.to, Loc::Stack(_))).all(|e| e.gap >= 3),
            "adjacent spill stores must sink into cold B2 when has_pairs=false: {:?}",
            out.edits
        );
    }

    #[test]
    fn fast_mode_allocates_and_colors_large_spill_frames() {
        // Build a function with sequential non-overlapping phases that each
        // spill across a clobber, exceeding the 32-slot fast-mode coloring
        // threshold so spill-slot coloring still bounds frame growth at -O0.
        let env = int_env(3);
        let mut f = RaFunc::default();
        let mut clob_set = PRegSet::EMPTY;
        for r in 0..3 {
            clob_set.insert(PReg(r));
        }
        let clobber = f.add_clobber_set(clob_set);
        f.begin_block();
        for _ in 0..40 {
            let v = f.new_vreg(RegClass::Int);
            inst(&mut f, &[(v.into(), Def)]);
            let op_start = f.operands.len() as u32;
            f.add_inst(op_start, 0, clobber);
            inst(&mut f, &[(v.into(), Use)]);
        }

        let mut ra = RegAllocator::new();
        ra.set_fast(true);
        let mut out = RaOutput::default();
        ra.run(&f, &env, &mut out).unwrap();
        assert_eq!(out.allocs.len(), f.operands.len());
        assert!(out.edits.is_sorted_by_key(|e| e.gap));
        assert!(
            out.num_spill_slots <= 4,
            "fast mode must still color large spill counts (>32), got {} slots",
            out.num_spill_slots
        );

        // Reuse the same allocator with a small spill count (<=32) and verify
        // it allocates cleanly and resets fast-mode state without stale data.
        let mut small = RaFunc::default();
        let clobber_s = small.add_clobber_set(clob_set);
        small.begin_block();
        let a = small.new_vreg(RegClass::Int);
        let b = small.new_vreg(RegClass::Int);
        inst(&mut small, &[(a.into(), Def)]);
        inst(&mut small, &[(b.into(), Def)]);
        let op_start = small.operands.len() as u32;
        small.add_inst(op_start, 0, clobber_s);
        inst(&mut small, &[(a.into(), Use), (b.into(), Use)]);
        ra.run(&small, &env, &mut out).unwrap();
        assert_eq!(out.allocs.len(), small.operands.len());
        assert!(out.edits.is_sorted_by_key(|e| e.gap));
        assert!(out.num_spill_slots >= 2);
    }

    #[test]
    fn fast_mode_clears_stale_float_recolor_state() {
        // First run in full mode on a function with vectors and copy affinities
        // so `before_float_recolor` is populated with many interval ids.
        let mut env = int_env(2);
        env.allocatable[RegClass::Float.bank()] = vec![PReg(16), PReg(17)];

        let mut big = RaFunc::default();
        big.begin_block();
        let a = big.new_vreg(RegClass::Vector);
        let b = big.new_vreg(RegClass::Vector);
        inst(&mut big, &[(a.into(), Def)]);
        inst(&mut big, &[(b.into(), Def)]);
        // Force a copy from `a` to a fresh vreg `c` while `b` stays live, and
        // constrain `a` and `b` to opposite fixed regs at the end so affinities exist.
        let mut chain = vec![a, b];
        for _ in 0..4 {
            let next = big.new_vreg(RegClass::Vector);
            let prev = *chain.last().unwrap();
            let op_start = big.operands.len() as u32;
            big.operands.push(Operand::new(next.into(), Def));
            big.operands.push(Operand::new(prev.into(), Use));
            big.add_inst(op_start, INST_IS_MOVE, NO_CLOBBER);
            chain.push(next);
        }
        inst(&mut big, &[(PReg(16).into(), Def), (chain[0].into(), Use)]);
        inst(&mut big, &[(PReg(17).into(), Def), (chain[1].into(), Use)]);
        let last = *chain.last().unwrap();
        let op_start = big.operands.len() as u32;
        big.operands.push(Operand::new(PReg(16).into(), Def));
        big.operands.push(Operand::new(last.into(), Use));
        big.add_inst(op_start, INST_IS_MOVE, NO_CLOBBER);

        let mut ra = RegAllocator::new();
        ra.set_fast(false);
        let mut out = RaOutput::default();
        ra.run(&big, &env, &mut out).unwrap();
        assert!(!ra.before_float_recolor.is_empty(), "full mode should record pre-recolor float state");

        // Switch to fast mode: stale state must be cleared immediately and across
        // runs on a smaller function that forces a vector-swap cycle in resolve_edits.
        ra.set_fast(true);
        assert!(ra.before_float_recolor.is_empty());

        let mut small = RaFunc::default();
        small.begin_block();
        let a = small.new_vreg(RegClass::Vector);
        let b = small.new_vreg(RegClass::Vector);
        let op_start = small.operands.len() as u32;
        small.operands.push(Operand::new(a.into(), Def));
        small.operands.push(Operand::new(PReg(16).into(), Use));
        small.add_inst(op_start, INST_IS_MOVE, NO_CLOBBER);
        let op_start = small.operands.len() as u32;
        small.operands.push(Operand::new(b.into(), Def));
        small.operands.push(Operand::new(PReg(17).into(), Use));
        small.add_inst(op_start, INST_IS_MOVE, NO_CLOBBER);
        inst(&mut small, &[]);
        small.add_succ(1);
        small.add_arg(b);
        small.add_arg(a);

        small.begin_block();
        let p0 = small.new_vreg(RegClass::Vector);
        let p1 = small.new_vreg(RegClass::Vector);
        small.add_param(p0);
        small.add_param(p1);
        let op_start = small.operands.len() as u32;
        small.operands.push(Operand::new(PReg(16).into(), Def));
        small.operands.push(Operand::new(p0.into(), Use));
        small.add_inst(op_start, INST_IS_MOVE, NO_CLOBBER);
        let op_start = small.operands.len() as u32;
        small.operands.push(Operand::new(PReg(17).into(), Def));
        small.operands.push(Operand::new(p1.into(), Use));
        small.add_inst(op_start, INST_IS_MOVE, NO_CLOBBER);

        ra.run(&small, &env, &mut out).unwrap();
        assert!(ra.before_float_recolor.is_empty());
        assert_eq!(out.allocs.len(), small.operands.len());
    }

    #[test]
    fn branching_loop_spills_single_use_params_and_trims_dead_tails() {
        // Simulate a VM dispatch loop with more header block params than
        // callee-saved registers, where:
        // - header spine (block 1 -> block 2) uses `hot_a` and `hot_b` on every turn,
        // - arms (blocks 3..=6) each use at most one single-arm param and contain a call,
        // - block 3 reloads its single-arm param `cold_0`; later arms (4..=6) never read
        //   `cold_0` and must NOT get cascading dead reloads of `cold_0` at block entry.
        let p = PReg;
        let env = RegEnv {
            allocatable: [vec![p(0), p(1), p(2), p(3)], vec![]],
            callee_saved: PRegSet::EMPTY.with(p(2)).with(p(3)),
            partially_saved: PRegSet::EMPTY,
            vector_units: 2,
        };
        let call_clob = PRegSet::EMPTY.with(p(0)).with(p(1));
        let mut f = RaFunc::default();
        let clob = f.add_clobber_set(call_clob);

        // Block 0 (entry): define 5 initial values -> jump to header (block 1).
        f.begin_block();
        let init: Vec<VReg> = (0..5).map(|_| f.new_vreg(RegClass::Int)).collect();
        for &v in &init {
            inst(&mut f, &[(v.into(), Def)]);
        }
        inst(&mut f, &[]); // jump
        f.add_succ(1);
        for &v in &init {
            f.add_arg(v);
        }

        // Block 1 (header): 5 loop params (> 2 callee-saved regs):
        // params[0]=hot_a (used in b1), params[1]=hot_b (used in b2),
        // params[2..5]=cold_0..cold_2 (each used once in one arm).
        f.begin_block();
        let params: Vec<VReg> = (0..5).map(|_| f.new_vreg(RegClass::Int)).collect();
        for &v in &params {
            f.add_param(v);
        }
        let t1 = f.new_vreg(RegClass::Int);
        inst(&mut f, &[(t1.into(), Def), (params[0].into(), Use)]);
        inst(&mut f, &[(t1.into(), Use)]); // branch to b2 (spine)
        f.add_succ(2);

        // Block 2 (spine dispatch): uses hot_b, fans out to arms 3, 4, 5, 6.
        f.begin_block();
        let t2 = f.new_vreg(RegClass::Int);
        inst(&mut f, &[(t2.into(), Def), (params[1].into(), Use)]);
        inst(&mut f, &[(t2.into(), Use)]); // jump table -> 3, 4, 5, 6
        for arm in 3..=6 {
            f.add_succ(arm);
        }

        // Arm 3: uses cold_0 once, calls, jumps back to block 1.
        f.begin_block();
        let u3 = f.new_vreg(RegClass::Int);
        inst(&mut f, &[(u3.into(), Def), (params[2].into(), Use)]);
        let op_s = f.operands.len() as u32;
        f.add_inst(op_s, 0, clob);
        inst(&mut f, &[(u3.into(), Use)]);
        inst(&mut f, &[]); // jump back to 1
        f.add_succ(1);
        for &v in &params {
            f.add_arg(v);
        }

        // Arms 4, 5, 6: never read cold_0 (arms 4 and 5 read cold_1/cold_2, arm 6 reads hot_a).
        for (idx, use_param) in [params[3], params[4], params[0]].into_iter().enumerate() {
            let _ = idx;
            f.begin_block();
            let u = f.new_vreg(RegClass::Int);
            inst(&mut f, &[(u.into(), Def), (use_param.into(), Use)]);
            let op_s = f.operands.len() as u32;
            f.add_inst(op_s, 0, clob);
            inst(&mut f, &[(u.into(), Use)]);
            inst(&mut f, &[]); // jump back to 1
            f.add_succ(1);
            for &v in &params {
                f.add_arg(v);
            }
        }

        let mut ra = RegAllocator::new();
        ra.set_branching_loop_heuristics(true);
        let mut out = RaOutput::default();
        ra.run(&f, &env, &mut out).unwrap();
        assert!(ra.loop_spine[1] && ra.loop_spine[2], "header spine must cover b1 and b2");
        assert!(ra.loop_many_params[1], "b1 has more params than callee-saved GPRs");

        // Both header-spine hot values (`hot_a` and `hot_b`) must keep callee-saved
        // registers without being spilled, while single-use cold params spill.
        assert_eq!(ra.spill_slot[params[0].0 as usize], NONE, "hot_a on header spine should stay in a register");
        assert_eq!(ra.spill_slot[params[1].0 as usize], NONE, "hot_b on header spine should stay in a register");
        assert_ne!(ra.spill_slot[params[2].0 as usize], NONE, "single-use cold_0 should spill at header");

        // Arm 6 (which only reads hot_a and never reads cold_0..cold_2) must not
        // have any reload at block entry (its only stack traffic is spilling its
        // own local `u` across the call). Similarly, arms 4 and 5 must each have
        // at most one entry reload (their own single-arm param, never an earlier
        // arm's cold param).
        for (arm_idx, max_entry_reloads) in [(4usize, 1usize), (5, 1), (6, 0)] {
            let blk = &f.blocks[arm_idx];
            let entry_reloads = out
                .edits
                .iter()
                .filter(|e| e.gap == blk.inst_start && matches!(e.from, Loc::Stack(_)))
                .count();
            assert!(
                entry_reloads <= max_entry_reloads,
                "arm {arm_idx} had {entry_reloads} entry reloads (max {max_entry_reloads}): edits={:?}",
                out.edits
            );
        }

        // With branching-loop heuristics disabled (default, used by x86-64),
        // header-spine/many-params tracking and tier-3/tier-0 demotion stay off.
        let mut ra_off = RegAllocator::new();
        let mut out_off = RaOutput::default();
        ra_off.run(&f, &env, &mut out_off).unwrap();
        assert!(ra_off.loop_spine.is_empty(), "loop_spine must stay empty when disabled");
        assert!(ra_off.loop_many_params.is_empty(), "loop_many_params must stay empty when disabled");
        assert_eq!(
            ra_off.vreg_hot_flags[params[1].0 as usize] & VREG_USED_IN_HEADER,
            0,
            "spine-only param hot_b must not get VREG_USED_IN_HEADER when disabled"
        );
        let w_hdr = ra_off.block_weight[1];
        assert_eq!(
            ra_off.hot_tier(params[1].0, w_hdr, 1, 1, true),
            1,
            "hot_b must stay tier 1 at header when disabled"
        );
        assert_eq!(
            ra_off.hot_tier(params[2].0, w_hdr, 1, 1, true),
            1,
            "cold_0 must not be demoted to tier 0 when disabled"
        );
        assert_eq!(
            ra.hot_tier(params[1].0, ra.block_weight[1], 1, 1, true),
            3,
            "hot_b must be tier 3 at header when enabled"
        );
        assert_eq!(
            ra.hot_tier(params[2].0, ra.block_weight[1], 1, 1, true),
            0,
            "cold_0 must be demoted to tier 0 when enabled"
        );
        // Without header pre-spilling and dead-tail trimming, the disabled path
        // produces a strictly different allocation on this branching loop.
        assert_ne!(
            (out.allocs, out.edits),
            (out_off.allocs, out_off.edits),
            "enabled and disabled branching-loop heuristics should differ on VM-dispatch loop"
        );

        // Fast (-O0) mode must also allocate cleanly on the same branching loop
        // even when branching-loop heuristics are enabled.
        let mut ra_fast = RegAllocator::new();
        ra_fast.set_branching_loop_heuristics(true);
        ra_fast.set_fast(true);
        let mut out_fast = RaOutput::default();
        ra_fast.run(&f, &env, &mut out_fast).unwrap();
        assert!(out_fast.edits.is_sorted_by_key(|e| e.gap));
    }

    #[test]
    fn hot_block_arg_only_interval_stays_in_register_before_cold_calls() {
        // Models a Peekable<Chars> loop where a loop-carried state value is
        // passed through a multi-branch dispatch (block 2 -> {3, 4} -> 5 -> 1)
        // solely via block arguments (no register use inside blocks 2..=5),
        // while cold slow-path calls (blocks 6, 7) are laid out after the loop
        // and clobber all caller-saved registers. All callee-saved registers
        // are occupied by other live values.
        //
        // The block-arg-only interval must take a caller-saved register across
        // the hot loop (splitting only at the cold calls), and its spill store
        // must sink out of hot block 2 into cold blocks 6 and 7.
        let r0 = PReg(0); // caller-saved
        let r1 = PReg(1); // caller-saved
        let r2 = PReg(2); // caller-saved
        let r3 = PReg(3); // callee-saved (occupied by `hold`)
        let env = RegEnv {
            allocatable: [vec![r0, r1, r2, r3], vec![]],
            callee_saved: PRegSet::EMPTY.with(r3),
            partially_saved: PRegSet::EMPTY,
            vector_units: 2,
        };
        let mut g = RaFunc::default();
        let clob = g.add_clobber_set(PRegSet::EMPTY.with(r0).with(r1).with(r2));
        let hold = g.new_vreg(RegClass::Int);
        let init_state = g.new_vreg(RegClass::Int);
        let hdr_state = g.new_vreg(RegClass::Int);
        let mid_state = g.new_vreg(RegClass::Int);
        let cond = g.new_vreg(RegClass::Int);

        // B0 (entry) -> B1(init_state)
        g.begin_block();
        g.block_cold.push(false);
        inst(&mut g, &[(hold.into(), Def)]);
        inst(&mut g, &[(init_state.into(), Def)]);
        inst(&mut g, &[]);
        g.add_succ(1);
        g.add_arg(init_state);

        // B1 (header): param hdr_state -> B2 (hot) or B9 (exit)
        g.begin_block();
        g.block_cold.push(false);
        g.add_param(hdr_state);
        inst(&mut g, &[(cond.into(), Def), (hdr_state.into(), Use), (hold.into(), Use)]);
        inst(&mut g, &[(cond.into(), Use)]);
        g.add_succ(2);
        g.add_succ(9);

        // B2 (edge) -> B3(hdr_state)
        g.begin_block();
        g.block_cold.push(false);
        inst(&mut g, &[]);
        g.add_succ(3);
        g.add_arg(hdr_state);

        // B3 (hot dispatch): param mid_state (block-arg-only!) -> B4 or B5
        g.begin_block();
        g.block_cold.push(false);
        g.add_param(mid_state);
        inst(&mut g, &[(cond.into(), Use)]);
        g.add_succ(4);
        g.add_succ(5);

        // B4 (hot arm A) -> B9 (cold call) or B5 (split edge -> B8)
        g.begin_block();
        g.block_cold.push(false);
        inst(&mut g, &[(hold.into(), Use)]);
        g.add_succ(9);
        g.add_succ(5);

        // B5 (split edge A) -> B8
        g.begin_block();
        g.block_cold.push(false);
        inst(&mut g, &[]);
        g.add_succ(8);

        // B6 (hot arm B) -> B10 (cold call) or B7 (split edge -> B8)
        g.begin_block();
        g.block_cold.push(false);
        inst(&mut g, &[(hold.into(), Use)]);
        g.add_succ(10);
        g.add_succ(7);

        // B7 (split edge B) -> B8
        g.begin_block();
        g.block_cold.push(false);
        inst(&mut g, &[]);
        g.add_succ(8);

        // B8 (hot join) -> B1(mid_state)
        g.begin_block();
        g.block_cold.push(false);
        inst(&mut g, &[(hold.into(), Use)]);
        inst(&mut g, &[]);
        g.add_succ(1);
        g.add_arg(mid_state);

        // B9 (cold call A) -> B8
        g.begin_block();
        g.block_cold.push(true);
        let op_s = g.operands.len() as u32;
        g.add_inst(op_s, 0, clob);
        inst(&mut g, &[]);
        g.add_succ(8);

        // B10 (cold call B) -> B8
        g.begin_block();
        g.block_cold.push(true);
        let op_s = g.operands.len() as u32;
        g.add_inst(op_s, 0, clob);
        inst(&mut g, &[]);
        g.add_succ(8);

        // B11 (exit)
        g.begin_block();
        g.block_cold.push(false);
        inst(&mut g, &[(hold.into(), Use)]);

        // Fix B1 exit succ (9 -> 11) and B3 second succ (5 -> 6).
        let b1s = g.blocks[1].succ_start as usize;
        g.succs[b1s + 1] = 11;
        let b3s = g.blocks[3].succ_start as usize;
        g.succs[b3s + 1] = 6;

        let mut ra = RegAllocator::new();
        let mut out = RaOutput::default();
        ra.run(&g, &env, &mut out).unwrap();

        // Zero stack stores or reloads anywhere in the hot loop (B1..=B8)!
        let hot_end = g.blocks[8].inst_end;
        let hot_start = g.blocks[1].inst_start;
        let hot_stack_edits: Vec<_> = out
            .edits
            .iter()
            .filter(|e| {
                e.gap >= hot_start
                    && e.gap < hot_end
                    && (matches!(e.from, Loc::Stack(_)) || matches!(e.to, Loc::Stack(_)))
            })
            .collect();
        assert!(
            hot_stack_edits.is_empty(),
            "hot loop must have zero stack spills/reloads for block-arg-only state; got {:?}\n{}",
            hot_stack_edits,
            ra.dump()
        );
    }

    #[test]
    fn hot_block_arg_only_interval_outranks_remat_constant_under_pressure() {
        // Under tight register pressure inside a loop, a hot block-arg-only
        // value (`mid_state`, passed on the backedge B3 -> B1) must NOT be
        // evicted ahead of a rematerializable constant (`k`).
        let r0 = PReg(0);
        let r1 = PReg(1);
        let r2 = PReg(2);
        let env = RegEnv {
            allocatable: [vec![r0, r1, r2], vec![]],
            callee_saved: PRegSet::EMPTY,
            partially_saved: PRegSet::EMPTY,
            vector_units: 2,
        };
        let mut f = RaFunc::default();
        let k = f.new_vreg(RegClass::Int);
        let init = f.new_vreg(RegClass::Int);
        let hdr = f.new_vreg(RegClass::Int);
        let mid = f.new_vreg(RegClass::Int);
        let t1 = f.new_vreg(RegClass::Int);
        let t2 = f.new_vreg(RegClass::Int);
        let t3 = f.new_vreg(RegClass::Int);
        f.remat.resize(f.vreg_class.len(), false);
        f.remat[k.index()] = true;

        // B0: define remat constant `k` and `init` -> B1(init)
        f.begin_block();
        inst(&mut f, &[(k.into(), Def)]);
        inst(&mut f, &[(init.into(), Def)]);
        inst(&mut f, &[]);
        f.add_succ(1);
        f.add_arg(init);

        // B1 (loop header): param `hdr`, reads `hdr` and `k` -> B2(hdr) or B4
        f.begin_block();
        f.add_param(hdr);
        let c = f.new_vreg(RegClass::Int);
        f.remat.resize(f.vreg_class.len(), false);
        inst(&mut f, &[(c.into(), Def), (hdr.into(), Use), (k.into(), Use)]);
        inst(&mut f, &[(c.into(), Use)]);
        f.add_succ(2);
        f.add_succ(4);

        // B2 (edge) -> B3(hdr)
        f.begin_block();
        inst(&mut f, &[]);
        f.add_succ(3);
        f.add_arg(hdr);

        // B3 (loop body): param `mid` (block-arg-only!), creates 2 live temps
        // (`t1`, `t2`) plus `mid` + `k` = 4 live across 3 regs, then jumps to B1(mid).
        f.begin_block();
        f.add_param(mid);
        inst(&mut f, &[(t1.into(), Def)]);
        inst(&mut f, &[(t2.into(), Def)]);
        inst(&mut f, &[(t3.into(), Def), (t1.into(), Use), (t2.into(), Use)]);
        inst(&mut f, &[(t3.into(), Use)]);
        f.add_succ(1);
        f.add_arg(mid);

        // B4 (exit): uses `k`
        f.begin_block();
        inst(&mut f, &[(k.into(), Use)]);

        let mut ra = RegAllocator::new();
        let mut out = RaOutput::default();
        ra.run(&f, &env, &mut out).unwrap();

        assert_eq!(
            ra.spill_slot[mid.index()],
            NONE,
            "hot block-arg-only `mid` must stay in a register while remat constant `k` is evicted\n{}",
            ra.dump()
        );
    }

    #[test]
    fn sink_spill_stores_colder_boundary_respects_restore_and_side_entries() {
        // B0 (weight 16) stores r0 -> Stack(0) and branches to B1 (cold, weight 0)
        // and B2 (hot, weight 16). B1 calls (clobbering r0), optionally reloads
        // Stack(0) -> r0, and rejoins B2. B2 branches to B3 (cold, weight 0,
        // reads Stack(0)) and B4 (hot, weight 16, does not read Stack(0)).
        //
        // When B1 restores r0 from Stack(0), the store at B0 must sink into B1
        // and B3 (leaving B0 with zero stores). When B1 does NOT restore r0,
        // the store must stay in B0.
        let r0 = PReg(0);
        let r1 = PReg(1);
        let env = RegEnv {
            allocatable: [vec![r0, r1], vec![]],
            callee_saved: PRegSet::EMPTY,
            partially_saved: PRegSet::EMPTY,
            vector_units: 2,
        };
        let run_case = |restore_r0: bool, extra_side_entry: bool| {
            let mut f = RaFunc::default();
            let clob = f.add_clobber_set(PRegSet::EMPTY.with(r0));
            // B0 (hot): def r0, branch -> B1 (cold) or B2 (hot)
            f.begin_block();
            inst(&mut f, &[(r0.into(), Def)]);
            inst(&mut f, &[]);
            f.add_succ(1);
            f.add_succ(2);
            // B1 (cold): call (clobbers r0), jump -> B2
            f.begin_block();
            let op_s = f.operands.len() as u32;
            f.add_inst(op_s, 0, clob);
            inst(&mut f, &[]);
            f.add_succ(2);
            // B2 (hot): branch -> B3 (cold) or B4 (hot)
            f.begin_block();
            inst(&mut f, &[(r1.into(), Use)]);
            f.add_succ(3);
            f.add_succ(4);
            // B3 (cold): reads Stack(0) into r0, jump -> B4
            f.begin_block();
            inst(&mut f, &[(r0.into(), Use)]);
            inst(&mut f, &[]);
            f.add_succ(4);
            // B4 (hot exit)
            f.begin_block();
            inst(&mut f, &[]);
            if extra_side_entry {
                // B5 (side entry) -> B2 directly, bypassing B0.
                f.begin_block();
                inst(&mut f, &[]);
                f.add_succ(2);
            }

            let mut out = RaOutput {
                allocs: vec![r0, r1, r0],
                edits: vec![
                    Edit { gap: f.blocks[0].inst_start + 1, from: Loc::Reg(r0), to: Loc::Stack(0), class: RegClass::Int },
                    Edit {
                        gap: f.blocks[1].inst_end - 1,
                        from: Loc::Stack(0),
                        to: Loc::Reg(if restore_r0 { r0 } else { r1 }),
                        class: RegClass::Int,
                    },
                    Edit { gap: f.blocks[3].inst_start, from: Loc::Stack(0), to: Loc::Reg(r0), class: RegClass::Int },
                ],
                used: PRegSet::EMPTY.with(r0).with(r1),
                num_spill_slots: 1,
                dead_remat_defs: Vec::new(),
            };
            let weights = if extra_side_entry {
                vec![16, 0, 16, 0, 16, 16]
            } else {
                vec![16, 0, 16, 0, 16]
            };
            sink_spill_stores_with(&f, &env, &weights, false, &mut out);
            (f, out)
        };

        // Positive case: B1 restores r0 from Stack(0) and B0 dominates B1..B3.
        let (f_ok, out_ok) = run_case(true, false);
        let stores_ok: Vec<u32> = out_ok
            .edits
            .iter()
            .filter(|e| matches!(e.to, Loc::Stack(0)))
            .map(|e| e.gap)
            .collect();
        assert!(
            stores_ok.contains(&f_ok.blocks[1].inst_start) && stores_ok.contains(&f_ok.blocks[3].inst_start),
            "expected store sunk into cold B1 and B3, got {:?}",
            out_ok.edits
        );
        assert!(
            !stores_ok.contains(&(f_ok.blocks[0].inst_start + 1)),
            "hot B0 must not keep the sunk store: {:?}",
            out_ok.edits
        );

        // Negative case 1: B1 reloads into r1 (not r0), so r0 is clobbered on B1 -> B2 -> B3.
        let (f_no_restore, out_no_restore) = run_case(false, false);
        assert!(
            out_no_restore
                .edits
                .iter()
                .any(|e| e.gap == f_no_restore.blocks[0].inst_start + 1 && e.to == Loc::Stack(0)),
            "store must stay in B0 when cold target B1 does not restore r0: {:?}",
            out_no_restore.edits
        );

        // Negative case 2: side entry B5 -> B2 means B0 does not dominate B2.
        let (f_side, out_side) = run_case(true, true);
        assert!(
            out_side
                .edits
                .iter()
                .any(|e| e.gap == f_side.blocks[0].inst_start + 1 && e.to == Loc::Stack(0)),
            "store must stay in B0 when B2 has a side entry outside B0's region: {:?}",
            out_side.edits
        );
    }

    #[test]
    fn sink_spill_stores_wave25_hotter_pass_and_cold_subgraph() {
        let r0 = PReg(0);
        let r1 = PReg(1);
        let v0 = PReg(16);
        let env = RegEnv {
            allocatable: [vec![r0, r1], vec![v0]],
            callee_saved: PRegSet::EMPTY,
            partially_saved: PRegSet::EMPTY.with(v0),
            vector_units: 2,
        };

        // 1. Wave 25.1a: hotter nested inner loop `pass` (weight 64 > bw 16) +
        //    cold exit target (weight 2 < 16) -> must sink from B0 into B2.
        {
            let mut f = RaFunc::default();
            // B0 (row header, weight 16) -> B1 (hot probe loop, weight 64)
            f.begin_block();
            inst(&mut f, &[(r0.into(), Def)]);
            inst(&mut f, &[]);
            f.add_succ(1);
            // B1 (inner probe loop, weight 64): preserves r0 -> B1, B2 (cold), B3 (hot exit)
            f.begin_block();
            inst(&mut f, &[(r1.into(), Use)]);
            f.add_succ(1);
            f.add_succ(2);
            f.add_succ(3);
            // B2 (cold slow path, weight 2): reads Stack(0)
            f.begin_block();
            inst(&mut f, &[(r0.into(), Use)]);
            inst(&mut f, &[]);
            f.add_succ(3);
            // B3 (hot exit, weight 16): does not read Stack(0)
            f.begin_block();
            inst(&mut f, &[]);
            let mut out = RaOutput {
                allocs: vec![r0, r1, r0],
                edits: vec![
                    Edit { gap: f.blocks[0].inst_start + 1, from: Loc::Reg(r0), to: Loc::Stack(0), class: RegClass::Int },
                    Edit { gap: f.blocks[2].inst_start, from: Loc::Stack(0), to: Loc::Reg(r0), class: RegClass::Int },
                ],
                used: PRegSet::EMPTY.with(r0).with(r1),
                num_spill_slots: 1,
                dead_remat_defs: Vec::new(),
            };
            sink_spill_stores_with(&f, &env, &[16, 64, 2, 16], false, &mut out);
            assert!(
                out.edits.iter().any(|e| e.gap == f.blocks[2].inst_start && e.to == Loc::Stack(0))
                    && !out.edits.iter().any(|e| e.gap == f.blocks[0].inst_start + 1 && e.to == Loc::Stack(0)),
                "expected store sunk through hotter inner loop B1 into cold B2: {:?}",
                out.edits
            );
        }

        // 2. Wave 25.1a aggregate weight guard: sum(target weights) = 10 + 8 = 18 >= 16 -> reject.
        {
            let mut f = RaFunc::default();
            f.begin_block();
            inst(&mut f, &[(r0.into(), Def)]);
            inst(&mut f, &[]);
            f.add_succ(1);
            f.begin_block();
            inst(&mut f, &[(r1.into(), Use)]);
            f.add_succ(2);
            f.add_succ(3);
            f.add_succ(4);
            f.begin_block();
            inst(&mut f, &[(r0.into(), Use)]);
            inst(&mut f, &[]);
            f.add_succ(4);
            f.begin_block();
            inst(&mut f, &[(r0.into(), Use)]);
            inst(&mut f, &[]);
            f.add_succ(4);
            f.begin_block();
            inst(&mut f, &[]);
            let mut out = RaOutput {
                allocs: vec![r0, r1, r0, r0],
                edits: vec![
                    Edit { gap: f.blocks[0].inst_start + 1, from: Loc::Reg(r0), to: Loc::Stack(0), class: RegClass::Int },
                    Edit { gap: f.blocks[2].inst_start, from: Loc::Stack(0), to: Loc::Reg(r0), class: RegClass::Int },
                    Edit { gap: f.blocks[3].inst_start, from: Loc::Stack(0), to: Loc::Reg(r0), class: RegClass::Int },
                ],
                used: PRegSet::EMPTY.with(r0).with(r1),
                num_spill_slots: 1,
                dead_remat_defs: Vec::new(),
            };
            sink_spill_stores_with(&f, &env, &[16, 32, 10, 8, 16], false, &mut out);
            assert!(
                out.edits.iter().any(|e| e.gap == f.blocks[0].inst_start + 1 && e.to == Loc::Stack(0)),
                "aggregate target weight >= bw must reject sinking: {:?}",
                out.edits
            );
        }

        // 3. Wave 25.1a paired-store cost guard (`has_pairs = true`):
        //    paired adjacent stores require 2 * sum(target weights) < bw.
        let run_paired = |target_w: u32| -> bool {
            let mut f = RaFunc::default();
            f.begin_block();
            inst(&mut f, &[(r0.into(), Def), (r1.into(), Def)]);
            inst(&mut f, &[]);
            f.add_succ(1);
            f.begin_block();
            inst(&mut f, &[]);
            f.add_succ(2);
            f.add_succ(3);
            f.begin_block();
            inst(&mut f, &[(r0.into(), Use), (r1.into(), Use)]);
            inst(&mut f, &[]);
            f.add_succ(3);
            f.begin_block();
            inst(&mut f, &[(r1.into(), Use)]);
            let mut out = RaOutput {
                allocs: vec![r0, r1, r0, r1, r1],
                edits: vec![
                    Edit { gap: f.blocks[0].inst_start + 1, from: Loc::Reg(r0), to: Loc::Stack(0), class: RegClass::Int },
                    Edit { gap: f.blocks[0].inst_start + 1, from: Loc::Reg(r1), to: Loc::Stack(1), class: RegClass::Int },
                    Edit { gap: f.blocks[2].inst_start, from: Loc::Stack(0), to: Loc::Reg(r0), class: RegClass::Int },
                    Edit { gap: f.blocks[2].inst_start, from: Loc::Stack(1), to: Loc::Reg(r1), class: RegClass::Int },
                    Edit { gap: f.blocks[3].inst_start, from: Loc::Stack(1), to: Loc::Reg(r1), class: RegClass::Int },
                ],
                used: PRegSet::EMPTY.with(r0).with(r1),
                num_spill_slots: 2,
                dead_remat_defs: Vec::new(),
            };
            sink_spill_stores_with(&f, &env, &[16, 16, target_w, 16], true, &mut out);
            !out.edits.iter().any(|e| e.gap == f.blocks[0].inst_start + 1 && e.to == Loc::Stack(0))
        };
        assert!(!run_paired(9), "paired store must not split when 2 * target_w >= bw");
        assert!(!run_paired(8), "paired store must not split at threshold 2 * target_w == bw");
        assert!(run_paired(7), "paired store may sink when 2 * target_w < bw");

        // 3b. Direct cold-successor paired-store regression (B0 -> B1 directly, with restoring
        //     backedge B1 -> B2 -> B0; `sinks_colder` is true so `phys_pairs` must still enforce
        //     `2 * target_w < bw`!).
        let run_direct_paired = |target_w: u32| -> bool {
            let mut f = RaFunc::default();
            let clob = f.add_clobber_set(PRegSet::EMPTY.with(r0));
            // B0 (hot, w=16): defines r0, r1; direct branches to B1 (cold) or B2 (hot)
            f.begin_block();
            inst(&mut f, &[(r0.into(), Def), (r1.into(), Def)]);
            inst(&mut f, &[]);
            f.add_succ(1);
            f.add_succ(2);
            // B1 (direct cold target, w=target_w, npred=2 via self-loop so only
            // colder_boundary_targets applies): clobbers r0, reloads Stack(0) -> r0,
            // loops to B1 or rejoins B2.
            f.begin_block();
            let op_s = f.operands.len() as u32;
            f.add_inst(op_s, 0, clob);
            inst(&mut f, &[]);
            f.add_succ(1);
            f.add_succ(2);
            // B2 (hot exit, w=16): reads Stack(1) so Stack(1) stays live, does not read Stack(0)
            f.begin_block();
            inst(&mut f, &[(r1.into(), Use)]);
            let mut out = RaOutput {
                allocs: vec![r0, r1, r1],
                edits: vec![
                    Edit { gap: f.blocks[0].inst_start + 1, from: Loc::Reg(r0), to: Loc::Stack(0), class: RegClass::Int },
                    Edit { gap: f.blocks[0].inst_start + 1, from: Loc::Reg(r1), to: Loc::Stack(1), class: RegClass::Int },
                    Edit { gap: f.blocks[1].inst_end - 1, from: Loc::Stack(0), to: Loc::Reg(r0), class: RegClass::Int },
                    Edit { gap: f.blocks[2].inst_start, from: Loc::Stack(1), to: Loc::Reg(r1), class: RegClass::Int },
                ],
                used: PRegSet::EMPTY.with(r0).with(r1),
                num_spill_slots: 2,
                dead_remat_defs: Vec::new(),
            };
            sink_spill_stores_with(&f, &env, &[16, target_w, 16], true, &mut out);
            !out.edits.iter().any(|e| e.gap == f.blocks[0].inst_start + 1 && e.to == Loc::Stack(0))
        };
        assert!(!run_direct_paired(9), "direct cold paired store must not bypass 2*w < bw guard");
        assert!(!run_direct_paired(8), "direct cold paired store must reject threshold 2*8 == 16");
        assert!(run_direct_paired(7), "direct cold paired store may sink when 2*7 < 16");

        // 3c. Backward target sinking (`ti < b`): B1 (cold target) appears before B2 (hot source).
        {
            let mut f = RaFunc::default();
            // B0 (entry, w=16) -> B2
            f.begin_block();
            inst(&mut f, &[]);
            f.add_succ(2);
            // B1 (cold target, w=1, index < B2!): reads Stack(0) -> B4
            f.begin_block();
            inst(&mut f, &[(r0.into(), Use)]);
            inst(&mut f, &[]);
            f.add_succ(4);
            // B2 (hot source, w=16): defines r0, stores r0 -> Stack(0) -> B3
            f.begin_block();
            inst(&mut f, &[(r0.into(), Def)]);
            inst(&mut f, &[]);
            f.add_succ(3);
            // B3 (hotter inner loop, w=64): preserves r0 -> B3, B1 (backward!), B4
            f.begin_block();
            inst(&mut f, &[(r1.into(), Use)]);
            f.add_succ(3);
            f.add_succ(1);
            f.add_succ(4);
            // B4 (hot exit, w=16)
            f.begin_block();
            inst(&mut f, &[]);
            let mut out = RaOutput {
                allocs: vec![r0, r0, r1],
                edits: vec![
                    Edit { gap: f.blocks[1].inst_start, from: Loc::Stack(0), to: Loc::Reg(r0), class: RegClass::Int },
                    Edit { gap: f.blocks[2].inst_start + 1, from: Loc::Reg(r0), to: Loc::Stack(0), class: RegClass::Int },
                ],
                used: PRegSet::EMPTY.with(r0).with(r1),
                num_spill_slots: 1,
                dead_remat_defs: Vec::new(),
            };
            sink_spill_stores_with(&f, &env, &[16, 1, 16, 64, 16], false, &mut out);
            assert!(
                out.edits.iter().any(|e| e.gap == f.blocks[1].inst_start && e.to == Loc::Stack(0))
                    && !out.edits.iter().any(|e| e.gap == f.blocks[2].inst_start + 1 && e.to == Loc::Stack(0)),
                "backward target ti < b must receive sunk store: {:?}",
                out.edits
            );
        }

        // 4. Wave 25.1b: multi-block cold diamond (B2 -> {B3, B4} -> B5 -> B1),
        //    testing both-arms-reload (sinks), one-arm-missing (rejects),
        //    pass->cold bypass (rejects), and invoke-in-cold (rejects).
        let run_diamond = |b4_reloads: bool, bypass_to_b5: bool, invoke_in_b5: bool| -> bool {
            let mut f = RaFunc::default();
            let clob = f.add_clobber_set(PRegSet::EMPTY.with(r0));
            // B0 (hot row entry, w=16) -> B1
            f.begin_block();
            inst(&mut f, &[(r0.into(), Def)]);
            inst(&mut f, &[]);
            f.add_succ(1);
            // B1 (hot inner loop, w=64) -> B1, B2 (cold), B6 (cold exit), B7 (hot exit)
            f.begin_block();
            inst(&mut f, &[(r1.into(), Use)]);
            f.add_succ(1);
            f.add_succ(2);
            f.add_succ(6);
            f.add_succ(7);
            if bypass_to_b5 {
                f.add_succ(5);
            }
            // B2 (cold entry target, w=1): call clobbering r0 -> B3, B4
            f.begin_block();
            let op_s = f.operands.len() as u32;
            f.add_inst(op_s, 0, clob);
            inst(&mut f, &[]);
            f.add_succ(3);
            f.add_succ(4);
            // B3 (cold arm 1, w=1): reloads Stack(0) -> r0 -> B5
            f.begin_block();
            inst(&mut f, &[]);
            inst(&mut f, &[]);
            f.add_succ(5);
            // B4 (cold arm 2, w=1): reloads Stack(0) -> r0 iff b4_reloads -> B5
            f.begin_block();
            inst(&mut f, &[]);
            inst(&mut f, &[]);
            f.add_succ(5);
            // B5 (cold join, w=1): preserves r0 -> rejoins B1 (optionally has invoke)
            f.begin_block();
            if invoke_in_b5 {
                let c_op = f.operands.len() as u32;
                f.add_inst(c_op, 0, clob);
                f.insts.last_mut().unwrap().flags |= INST_UNWINDS;
                f.add_succ(1);
                f.add_succ(7);
            } else {
                inst(&mut f, &[]);
                f.add_succ(1);
            }
            // B6 (cold exit target, w=1): reads Stack(0) -> B7
            f.begin_block();
            inst(&mut f, &[(r0.into(), Use)]);
            inst(&mut f, &[]);
            f.add_succ(7);
            // B7 (hot exit, w=16)
            f.begin_block();
            inst(&mut f, &[]);

            let mut edits = vec![
                Edit { gap: f.blocks[0].inst_start + 1, from: Loc::Reg(r0), to: Loc::Stack(0), class: RegClass::Int },
                Edit { gap: f.blocks[3].inst_start, from: Loc::Stack(0), to: Loc::Reg(r0), class: RegClass::Int },
                Edit {
                    gap: f.blocks[4].inst_start,
                    from: Loc::Stack(0),
                    to: Loc::Reg(if b4_reloads { r0 } else { r1 }),
                    class: RegClass::Int,
                },
            ];
            if invoke_in_b5 {
                edits.push(Edit {
                    gap: f.blocks[5].inst_end - 1,
                    from: Loc::Stack(0),
                    to: Loc::Reg(r0),
                    class: RegClass::Int,
                });
            }
            edits.push(Edit { gap: f.blocks[6].inst_start, from: Loc::Stack(0), to: Loc::Reg(r0), class: RegClass::Int });
            let mut out = RaOutput {
                allocs: vec![r0, r1, r0],
                edits,
                used: PRegSet::EMPTY.with(r0).with(r1),
                num_spill_slots: 1,
                dead_remat_defs: Vec::new(),
            };
            sink_spill_stores_with(&f, &env, &[16, 64, 1, 1, 1, 1, 1, 16], false, &mut out);
            !out.edits.iter().any(|e| e.gap == f.blocks[0].inst_start + 1 && e.to == Loc::Stack(0))
                && out.edits.iter().any(|e| e.gap == f.blocks[2].inst_start && e.to == Loc::Stack(0))
                && out.edits.iter().any(|e| e.gap == f.blocks[6].inst_start && e.to == Loc::Stack(0))
        };
        assert!(run_diamond(true, false, false), "multi-block cold diamond restoring r0 on all arms must sink");
        assert!(!run_diamond(false, false, false), "one unrestored arm in cold diamond must block sinking");
        assert!(!run_diamond(true, true, false), "pass -> cold bypass skipping target init must block sinking");
        assert!(
            !run_diamond(true, false, true),
            "caller-saved reg + tail-gap reload across invoke in cold region must block sinking"
        );

        // 4b. Wave 31 Pillar 1 (`wave31_forge_zero_risk.lean` T1–T8, G1.1–G1.5):
        //     Invoke-aware `slot_clean` & `simulate_block_r`:
        //     - Positive: callee-saved `r1` preserved across 2-inst cold `Invoke` target
        //       (with pad looping back into cold_ok -> pass!) must sink to `inst_start < tail`.
        //     - Negative (G1.1): post-invoke store (`gap >= tail`) to `Stack(0)` blocks.
        //     - Negative (G1.2): tail-gap reload (`gap >= tail`) restoring `r1` only on normal edge blocks.
        //     - Negative (G1.3): caller-saved `r0` (even with NO_CLOBBER on call) blocks on unwind.
        //     - Negative (G1.3 vector): `partially_saved` vector reg across invoke blocks.
        //     - Negative (G1.5): 1-inst invoke target (`inst_start == tail`) blocks.
        #[derive(Copy, Clone)]
        enum InvokeCase {
            CalleeSavedOk,
            PostInvokeStore,
            TailReloadOnly,
            CallerSavedNoClobber,
            PartiallySavedVec,
            OneInstInvokeTarget,
        }
        let run_invoke_cold = |case: InvokeCase| -> bool {
            let mut f = RaFunc::default();
            let reg = match case {
                InvokeCase::CallerSavedNoClobber => r0,
                InvokeCase::PartiallySavedVec => v0,
                _ => r1,
            };
            let class = if matches!(case, InvokeCase::PartiallySavedVec) {
                RegClass::Vector
            } else {
                RegClass::Int
            };
            let env_cs = RegEnv {
                allocatable: [vec![r0, r1], vec![v0]],
                callee_saved: PRegSet::EMPTY.with(r1).with(v0),
                partially_saved: PRegSet::EMPTY.with(v0),
                vector_units: 2,
            };
            // Call clobbers r0 only (NO_CLOBBER for CallerSavedNoClobber and PartiallySavedVec
            // so the unwind-edge snapshot guard G1.3 itself is what rejects them).
            let call_clob = if matches!(case, InvokeCase::CallerSavedNoClobber | InvokeCase::PartiallySavedVec) {
                NO_CLOBBER
            } else {
                f.add_clobber_set(PRegSet::EMPTY.with(r0))
            };
            // B0 (hot preheader, w=16): defines `reg`, spills `reg -> Stack(0)` -> B1
            f.begin_block();
            inst(&mut f, &[(reg.into(), Def)]);
            inst(&mut f, &[]);
            f.add_succ(1);
            // B1 (hot inner loop, w=64): preserves `reg` -> B1, B2 (cold invoke target), B5 (cold exit), B6 (hot exit)
            f.begin_block();
            inst(&mut f, &[]);
            f.add_succ(1);
            f.add_succ(2);
            f.add_succ(5);
            f.add_succ(6);
            // B2 (cold invoke target, w=1): [optional def, Call, Invoke] -> [normal: B3, pad: B4]
            f.begin_block();
            if matches!(case, InvokeCase::OneInstInvokeTarget) {
                let op_s = f.operands.len() as u32;
                f.add_inst(op_s, 0, call_clob);
                f.insts.last_mut().unwrap().flags |= INST_UNWINDS;
            } else {
                if matches!(case, InvokeCase::TailReloadOnly) {
                    // Clobber `reg` before call; only tail-gap reload restores it on normal edge.
                    inst(&mut f, &[(reg.into(), Def)]);
                }
                let op_s = f.operands.len() as u32;
                f.add_inst(op_s, 0, call_clob); // invoking call at tail - 1
                inst(&mut f, &[]); // Invoke terminator at tail
                f.insts.last_mut().unwrap().flags |= INST_UNWINDS;
            }
            f.add_succ(3);
            f.add_succ(4);
            // B3 (cold normal continuation, w=1): rejoins B1
            f.begin_block();
            inst(&mut f, &[]);
            f.add_succ(1);
            // B4 (cold catch_unwind pad, w=1): loops back into B1 (tests unwind edge!)
            f.begin_block();
            inst(&mut f, &[]);
            f.add_succ(1);
            // B5 (cold exit target, w=1): reads Stack(0) -> B6
            f.begin_block();
            inst(&mut f, &[(reg.into(), Use)]);
            inst(&mut f, &[]);
            f.add_succ(6);
            // B6 (hot exit, w=16)
            f.begin_block();
            inst(&mut f, &[]);

            let mut edits = vec![Edit {
                gap: f.blocks[0].inst_start + 1,
                from: Loc::Reg(reg),
                to: Loc::Stack(0),
                class,
            }];
            match case {
                InvokeCase::PostInvokeStore => {
                    // Post-invoke store at `gap == tail` overwrites Stack(0) on normal edge.
                    edits.push(Edit {
                        gap: f.blocks[2].inst_end - 1,
                        from: Loc::Reg(r0),
                        to: Loc::Stack(0),
                        class: RegClass::Int,
                    });
                }
                InvokeCase::TailReloadOnly => {
                    // Tail-gap reload at `gap == tail` restores `reg` on normal edge only, not pad.
                    edits.push(Edit {
                        gap: f.blocks[2].inst_end - 1,
                        from: Loc::Stack(0),
                        to: Loc::Reg(reg),
                        class,
                    });
                }
                InvokeCase::OneInstInvokeTarget => {
                    // Unrelated edit so `own_code(2)` is true, isolating the G1.5 guard
                    // (`inst_start < after_invoking_call`) as the sole rejection reason.
                    edits.push(Edit {
                        gap: f.blocks[2].inst_start,
                        from: Loc::Stack(1),
                        to: Loc::Reg(r0),
                        class: RegClass::Int,
                    });
                }
                _ => {}
            }
            edits.push(Edit {
                gap: f.blocks[5].inst_start,
                from: Loc::Stack(0),
                to: Loc::Reg(reg),
                class,
            });
            let mut allocs = vec![reg];
            if matches!(case, InvokeCase::TailReloadOnly) {
                allocs.push(reg);
            }
            allocs.push(reg);
            let mut out = RaOutput {
                allocs,
                edits,
                used: PRegSet::EMPTY.with(r0).with(r1).with(v0),
                num_spill_slots: 2,
                dead_remat_defs: Vec::new(),
            };
            sink_spill_stores_with(&f, &env_cs, &[16, 64, 1, 1, 1, 1, 16], false, &mut out);
            !out.edits.iter().any(|e| e.gap == f.blocks[0].inst_start + 1 && e.to == Loc::Stack(0))
                && out.edits.iter().any(|e| e.gap == f.blocks[2].inst_start && e.to == Loc::Stack(0))
                && out.edits.iter().any(|e| e.gap == f.blocks[5].inst_start && e.to == Loc::Stack(0))
        };
        assert!(
            run_invoke_cold(InvokeCase::CalleeSavedOk),
            "callee-saved reg across 2-inst cold Invoke target with pad loopback must sink to inst_start"
        );
        assert!(
            !run_invoke_cold(InvokeCase::PostInvokeStore),
            "G1.1: post-invoke store (gap >= tail) to slot must block sinking"
        );
        assert!(
            !run_invoke_cold(InvokeCase::TailReloadOnly),
            "G1.2: tail-gap reload restoring reg only on normal edge must block sinking"
        );
        assert!(
            !run_invoke_cold(InvokeCase::CallerSavedNoClobber),
            "G1.3: non-callee-saved reg across Invoke unwind edge must block sinking even with NO_CLOBBER"
        );
        assert!(
            !run_invoke_cold(InvokeCase::PartiallySavedVec),
            "G1.3: partially-saved vector reg across Invoke unwind edge must block sinking"
        );
        assert!(
            !run_invoke_cold(InvokeCase::OneInstInvokeTarget),
            "G1.5: 1-inst Invoke target (inst_start == tail) must block sinking"
        );

        // 5. Wave 25.1b cyclic cold restoration + partially-saved vector clobber.
        let run_vec_cycle = |reload_vec: bool| -> bool {
            let mut f = RaFunc::default();
            let call_clob = f.add_clobber_set(PRegSet::EMPTY.with(r0)); // v0 is partially_saved
            f.begin_block();
            inst(&mut f, &[(v0.into(), Def)]);
            inst(&mut f, &[]);
            f.add_succ(1);
            f.begin_block();
            inst(&mut f, &[(r1.into(), Use)]);
            f.add_succ(1);
            f.add_succ(2);
            f.add_succ(4);
            f.add_succ(5);
            // B2 (cold target): call partially clobbers v0 -> B3
            f.begin_block();
            let op_s = f.operands.len() as u32;
            f.add_inst(op_s, 0, call_clob);
            inst(&mut f, &[]);
            f.add_succ(3);
            // B3 (cold loop): reloads Stack(0) -> v0 iff reload_vec, loops to B3 or rejoins B1
            f.begin_block();
            inst(&mut f, &[]);
            inst(&mut f, &[]);
            f.add_succ(3);
            f.add_succ(1);
            // B4 (cold exit target): reads Stack(0) so the spill slot is live across B1
            f.begin_block();
            inst(&mut f, &[(v0.into(), Use)]);
            inst(&mut f, &[]);
            f.add_succ(5);
            // B5 (hot exit)
            f.begin_block();
            inst(&mut f, &[]);
            let mut edits = vec![Edit {
                gap: f.blocks[0].inst_start + 1,
                from: Loc::Reg(v0),
                to: Loc::Stack(0),
                class: RegClass::Vector,
            }];
            if reload_vec {
                edits.push(Edit {
                    gap: f.blocks[3].inst_start,
                    from: Loc::Stack(0),
                    to: Loc::Reg(v0),
                    class: RegClass::Vector,
                });
            }
            edits.push(Edit {
                gap: f.blocks[4].inst_start,
                from: Loc::Stack(0),
                to: Loc::Reg(v0),
                class: RegClass::Vector,
            });
            let mut out = RaOutput {
                allocs: vec![v0, r1, v0],
                edits,
                used: PRegSet::EMPTY.with(v0).with(r1),
                num_spill_slots: 2,
                dead_remat_defs: Vec::new(),
            };
            sink_spill_stores_with(&f, &env, &[16, 64, 1, 1, 1, 16], false, &mut out);
            !out.edits.iter().any(|e| e.gap == f.blocks[0].inst_start + 1 && e.to == Loc::Stack(0))
                && out.edits.iter().any(|e| e.gap == f.blocks[2].inst_start && e.to == Loc::Stack(0))
                && out.edits.iter().any(|e| e.gap == f.blocks[4].inst_start && e.to == Loc::Stack(0))
        };
        assert!(run_vec_cycle(true), "cyclic cold vector reload must sink");
        assert!(!run_vec_cycle(false), "partially-saved vector clobber without reload must reject sinking");
    }

    #[test]
    fn share_slots_keeps_cold_only_reg_edge_slots_separate_for_sinking() {
        // Models the escape-arm -> push-char merge (B26 -> B27 -> B28 and B55 -> B28):
        // `esc_state` (B2) and `push_state` (B4) are both in registers across
        // the edge B3 -> B4 and only spilled in cold calls (B6, B7). Keeping
        // their slots separate before `sink_spill_stores` lets both spill
        // stores sink into cold blocks B6 and B7 with zero hot-loop stores.
        let r0 = PReg(0);
        let r1 = PReg(1);
        let r2 = PReg(2);
        let r3 = PReg(3); // callee-saved
        let env = RegEnv {
            allocatable: [vec![r0, r1, r2, r3], vec![]],
            callee_saved: PRegSet::EMPTY.with(r3),
            partially_saved: PRegSet::EMPTY,
            vector_units: 2,
        };
        let mut g = RaFunc::default();
        let clob = g.add_clobber_set(PRegSet::EMPTY.with(r0).with(r1).with(r2));
        let hold = g.new_vreg(RegClass::Int);
        let init = g.new_vreg(RegClass::Int);
        let hdr = g.new_vreg(RegClass::Int);
        let cond = g.new_vreg(RegClass::Int);
        let esc_state = g.new_vreg(RegClass::Int);
        let push_state = g.new_vreg(RegClass::Int);

        // B0: entry -> B1(init)
        g.begin_block();
        g.block_cold.push(false);
        inst(&mut g, &[(hold.into(), Def)]);
        inst(&mut g, &[(init.into(), Def)]);
        inst(&mut g, &[]);
        g.add_succ(1);
        g.add_arg(init);

        // B1 (header): param hdr -> B2, B3, B12 (exit)
        g.begin_block();
        g.block_cold.push(false);
        g.add_param(hdr);
        inst(&mut g, &[(cond.into(), Def), (hdr.into(), Use), (hold.into(), Use)]);
        inst(&mut g, &[(cond.into(), Use)]);
        g.add_succ(2);
        g.add_succ(3);
        g.add_succ(12);

        // B2 (edge to escape): -> B4(hdr)
        g.begin_block();
        g.block_cold.push(false);
        inst(&mut g, &[]);
        g.add_succ(4);
        g.add_arg(hdr);

        // B3 (edge to push): -> B7(hdr)
        g.begin_block();
        g.block_cold.push(false);
        inst(&mut g, &[]);
        g.add_succ(7);
        g.add_arg(hdr);

        // B4 (escape): param esc_state -> B10 (cold) or B5 (split edge -> B6)
        g.begin_block();
        g.block_cold.push(false);
        g.add_param(esc_state);
        inst(&mut g, &[(hold.into(), Use)]);
        g.add_succ(10);
        g.add_succ(5);

        // B5 (split edge escape): -> B6
        g.begin_block();
        g.block_cold.push(false);
        inst(&mut g, &[]);
        g.add_succ(6);

        // B6 (escape cont): -> B7(esc_state)
        g.begin_block();
        g.block_cold.push(false);
        inst(&mut g, &[(hold.into(), Use)]);
        inst(&mut g, &[]);
        g.add_succ(7);
        g.add_arg(esc_state);

        // B7 (push, 2 preds B3 and B6): param push_state -> B11 (cold) or B8 (split edge -> B9)
        g.begin_block();
        g.block_cold.push(false);
        g.add_param(push_state);
        inst(&mut g, &[(hold.into(), Use)]);
        g.add_succ(11);
        g.add_succ(8);

        // B8 (split edge push): -> B9
        g.begin_block();
        g.block_cold.push(false);
        inst(&mut g, &[]);
        g.add_succ(9);

        // B9 (hot backedge): -> B1(push_state)
        g.begin_block();
        g.block_cold.push(false);
        inst(&mut g, &[(hold.into(), Use)]);
        inst(&mut g, &[]);
        g.add_succ(1);
        g.add_arg(push_state);

        // B10 (cold escape call): -> B6
        g.begin_block();
        g.block_cold.push(true);
        let op_s = g.operands.len() as u32;
        g.add_inst(op_s, 0, clob);
        inst(&mut g, &[]);
        g.add_succ(6);

        // B11 (cold push call): -> B9
        g.begin_block();
        g.block_cold.push(true);
        let op_s = g.operands.len() as u32;
        g.add_inst(op_s, 0, clob);
        inst(&mut g, &[]);
        g.add_succ(9);

        // B12 (exit)
        g.begin_block();
        g.block_cold.push(false);
        inst(&mut g, &[(hold.into(), Use)]);

        let mut ra = RegAllocator::new();
        let mut out = RaOutput::default();
        ra.run(&g, &env, &mut out).unwrap();

        let hot_start = g.blocks[1].inst_start;
        let hot_end = g.blocks[9].inst_end;
        let hot_stack_edits: Vec<_> = out
            .edits
            .iter()
            .filter(|e| {
                e.gap >= hot_start
                    && e.gap < hot_end
                    && (matches!(e.from, Loc::Stack(_)) || matches!(e.to, Loc::Stack(_)))
            })
            .collect();
        assert!(
            hot_stack_edits.is_empty(),
            "hot loop must have zero stack stores/reloads across escape -> push merge; got {:?}\n{}",
            hot_stack_edits,
            ra.dump()
        );
    }

    #[test]
    fn outer_block_arg_only_value_does_not_evict_outer_reg_used_value_in_inner_loop() {
        // Models the nested-loop pressure pattern from `miniz_oxide::decompress_fast`:
        // an outer loop (B1..=B4, weight 4) contains an inner loop (B2, weight 16).
        // Live through B2 are:
        //   - `arg_only`: an outer-loop block parameter with no register uses,
        //     forwarded only as a block arg at B3 -> B4 (closer in linear order);
        //   - `reg_used`: a loop-invariant pointer with real register uses in B4
        //     (further in linear order than B3).
        // When inner loop B2 spills one tier-0 outer-loop value, `arg_only`'s
        // outer-loop block-arg copy must not give it a finite `next_use_around`
        // inside B2, so `arg_only` is evicted and `reg_used` stays in a register.
        let r0 = PReg(0);
        let r1 = PReg(1);
        let r2 = PReg(2);
        let env = RegEnv {
            allocatable: [vec![r0, r1, r2], vec![]],
            callee_saved: PRegSet::EMPTY,
            partially_saved: PRegSet::EMPTY,
            vector_units: 2,
        };
        let mut f = RaFunc::default();
        let reg_used = f.new_vreg(RegClass::Int);
        let init_arg = f.new_vreg(RegClass::Int);
        let arg_only = f.new_vreg(RegClass::Int);
        let b4_param = f.new_vreg(RegClass::Int);
        let t1 = f.new_vreg(RegClass::Int);
        let t2 = f.new_vreg(RegClass::Int);
        let t3 = f.new_vreg(RegClass::Int);
        let out_v = f.new_vreg(RegClass::Int);

        // B0 (entry): define reg_used, init_arg -> B1(init_arg)
        f.begin_block();
        inst(&mut f, &[(reg_used.into(), Def)]);
        inst(&mut f, &[(init_arg.into(), Def)]);
        inst(&mut f, &[]);
        f.add_succ(1);
        f.add_arg(init_arg);

        // B1 (outer loop header): param arg_only -> B2
        f.begin_block();
        f.add_param(arg_only);
        inst(&mut f, &[]);
        f.add_succ(2);

        // B2 (inner loop header, weight 16): needs 2 simultaneous temps (t1, t2) while
        // `reg_used` and `arg_only` are both live-through (4 live across 3 regs).
        f.begin_block();
        inst(&mut f, &[(t1.into(), Def)]);
        inst(&mut f, &[(t2.into(), Def)]);
        inst(&mut f, &[(t3.into(), Def), (t1.into(), Use), (t2.into(), Use)]);
        inst(&mut f, &[(t3.into(), Use)]);
        f.add_succ(3);
        f.add_succ(4);

        // B3 (inner loop latch): -> B2
        f.begin_block();
        inst(&mut f, &[]);
        f.add_succ(2);

        // B4 (outer loop, closer than B5): passes arg_only as a block arg to B5.
        f.begin_block();
        inst(&mut f, &[]);
        f.add_succ(5);
        f.add_arg(arg_only);

        // B5 (outer loop latch): real register uses of `reg_used` (further than B4)
        // and `b4_param`, then branches to B6 (backedge) or B7 (exit).
        f.begin_block();
        f.add_param(b4_param);
        inst(&mut f, &[(out_v.into(), Def), (reg_used.into(), Use), (b4_param.into(), Use)]);
        inst(&mut f, &[(out_v.into(), Use), (reg_used.into(), Use)]);
        f.add_succ(6);
        f.add_succ(7);

        // B6 (outer backedge): -> B1(b4_param)
        f.begin_block();
        inst(&mut f, &[]);
        f.add_succ(1);
        f.add_arg(b4_param);

        // B7 (exit)
        f.begin_block();
        inst(&mut f, &[(reg_used.into(), Use)]);

        let mut ra = RegAllocator::new();
        let mut out = RaOutput::default();
        ra.run(&f, &env, &mut out).unwrap();

        assert_eq!(
            ra.spill_slot[reg_used.index()],
            NONE,
            "outer-loop value `reg_used` must stay in a register while outer block-arg-only `arg_only` is evicted\n{}",
            ra.dump()
        );
        assert_ne!(
            ra.spill_slot[arg_only.index()],
            NONE,
            "outer-loop block-arg-only `arg_only` should be evicted inside the inner loop\n{}",
            ra.dump()
        );
    }

    #[test]
    fn past_last_reg_use_with_remaining_block_arg_is_evicted_before_live_reg_use() {
        // Inside a loop, `past` has a real register `Use` in B1 and then only a
        // block-arg copy on an exit edge in B2 (earlier in linear order than B3),
        // while `live` has a real register `Use` later in B3. Under pressure in
        // B1 after `past`'s register use, `past` (not `VREG_BLOCK_ARG_ONLY`)
        // must be evicted ahead of `live`.
        let r0 = PReg(0);
        let r1 = PReg(1);
        let r2 = PReg(2);
        let env = RegEnv {
            allocatable: [vec![r0, r1, r2], vec![]],
            callee_saved: PRegSet::EMPTY,
            partially_saved: PRegSet::EMPTY,
            vector_units: 2,
        };
        let mut f = RaFunc::default();
        let past = f.new_vreg(RegClass::Int);
        let live = f.new_vreg(RegClass::Int);
        let t1 = f.new_vreg(RegClass::Int);
        let t2 = f.new_vreg(RegClass::Int);
        let t3 = f.new_vreg(RegClass::Int);
        let exit_p = f.new_vreg(RegClass::Int);

        // B0 -> B1
        f.begin_block();
        inst(&mut f, &[]);
        f.add_succ(1);

        // B1 (loop header): defines `past` and `live`, uses `past` once in a
        // register, then needs two simultaneous temps `t1`, `t2` (4 live across 3).
        f.begin_block();
        inst(&mut f, &[(past.into(), Def)]);
        inst(&mut f, &[(live.into(), Def)]);
        inst(&mut f, &[(t1.into(), Def), (past.into(), Use)]);
        inst(&mut f, &[(t2.into(), Def)]);
        inst(&mut f, &[(t3.into(), Def), (t1.into(), Use), (t2.into(), Use)]);
        inst(&mut f, &[(t3.into(), Use)]);
        f.add_succ(2);
        f.add_succ(3);

        // B2 (exit edge, before B3 in linear order): only passes `past` as block arg.
        f.begin_block();
        inst(&mut f, &[]);
        f.add_succ(4);
        f.add_arg(past);

        // B3 (loop latch, after B2): real register use of `live`, loops to B1.
        f.begin_block();
        inst(&mut f, &[(live.into(), Use)]);
        f.add_succ(1);

        // B4 (exit): param `exit_p`
        f.begin_block();
        f.add_param(exit_p);
        inst(&mut f, &[(exit_p.into(), Use)]);

        let mut ra = RegAllocator::new();
        let mut out = RaOutput::default();
        ra.run(&f, &env, &mut out).unwrap();

        assert_eq!(
            ra.spill_slot[live.index()],
            NONE,
            "`live` (real register use in B3) must stay in a register while `past` (past its last reg use) is evicted\n{}",
            ra.dump()
        );
        assert_ne!(
            ra.spill_slot[past.index()],
            NONE,
            "`past` (no remaining reg use, only block-arg copy) should be evicted\n{}",
            ra.dump()
        );
    }

    /// Spill stores and reloads that `f` gets in block `b`.
    fn spill_moves_in(f: &RaFunc, out: &RaOutput, b: usize) -> (usize, usize) {
        let bl = &f.blocks[b];
        let count = |store: bool| {
            let slot = |e: &&Edit| matches!(if store { e.to } else { e.from }, Loc::Stack(_));
            out.edits.iter().filter(|e| (bl.inst_start..bl.inst_end).contains(&e.gap)).filter(slot).count()
        };
        (count(true), count(false))
    }

    /// A loop of three loop-carried values and two invariants, which fill
    /// five registers when its header needs two more. The carried values are
    /// the ones used again last, but they change on every turn: spilled, each
    /// costs a store and a reload per turn, an invariant only the reload.
    /// The header ends in a branch to `arms` blocks that start the next turn.
    fn carried_and_invariant_loop(arms: usize) -> RaFunc {
        let mut f = RaFunc::default();
        let vs: Vec<VReg> = (0..13).map(|_| f.new_vreg(RegClass::Int)).collect();
        let [x, y, a0, b0, c0, a, b, c, t, u, a1, b1, c1] = vs[..] else { unreachable!() };
        f.begin_block();
        for v in [x, y, a0, b0, c0] {
            inst(&mut f, &[(v.into(), Def)]);
        }
        inst(&mut f, &[]);
        f.add_succ(1);
        for v in [a0, b0, c0] {
            f.add_arg(v);
        }
        f.begin_block();
        for v in [a, b, c] {
            f.add_param(v);
        }
        inst(&mut f, &[(t.into(), Def)]);
        inst(&mut f, &[(u.into(), Def), (t.into(), Use)]);
        inst(&mut f, &[(t.into(), Use), (u.into(), Use)]);
        inst(&mut f, &[(x.into(), Use)]);
        inst(&mut f, &[(y.into(), Use)]);
        for (new, old) in [(a1, a), (b1, b), (c1, c)] {
            inst(&mut f, &[(new.into(), Def), (old.into(), Use)]);
        }
        inst(&mut f, &[]);
        for k in 0..=arms {
            f.add_succ(2 + k as u32);
        }
        for _ in 0..arms {
            f.begin_block();
            inst(&mut f, &[]);
            f.add_succ(1);
            for v in [a1, b1, c1] {
                f.add_arg(v);
            }
        }
        f.begin_block();
        inst(&mut f, &[(a1.into(), Use), (b1.into(), Use), (c1.into(), Use)]);
        f
    }

    #[test]
    fn loop_spill_costs_evict_invariants_before_loop_carried_values() {
        let f = carried_and_invariant_loop(1);
        let (mut ra, mut out) = (RegAllocator::new(), RaOutput::default());
        let mut turn = |costs: bool| {
            ra.set_evict_policy(EvictPolicy::NextUse);
            ra.set_loop_spill_costs(costs);
            ra.run(&f, &int_env(5), &mut out).unwrap();
            let ((s1, r1), (s2, r2)) = (spill_moves_in(&f, &out, 1), spill_moves_in(&f, &out, 2));
            assert_eq!(ra.int_loop_spill_weight(&out), 4 * (s1 + r1 + s2 + r2) as u64, "{:?}", out.edits);
            (s1 + s2, r1 + r2, ra.dump())
        };
        let (stores, _, dump) = turn(false);
        assert!(stores > 0, "the loop should need the costs to keep its stores out:\n{dump}");
        let (stores, reloads, dump) = turn(true);
        assert_eq!(stores, 0, "no store on each turn:\n{dump}");
        assert_eq!(reloads, 2, "one per invariant:\n{dump}");
    }

    #[test]
    fn cost_eviction_keeps_loop_carried_values_with_or_without_loop_costs() {
        // The invariants go: each costs one reload per turn, a carried value
        // a store and a reload. Also in a loop with many arms, where the
        // loop costs are off: whichever arm runs, the reloads are the same.
        let (mut ra, mut out) = (RegAllocator::new(), RaOutput::default());
        ra.set_evict_policy(EvictPolicy::Cost);
        for arms in [1, MAX_TURN_ARMS - 1, MAX_TURN_ARMS, 2 * MAX_TURN_ARMS] {
            let f = carried_and_invariant_loop(arms);
            for costs in [false, true] {
                ra.set_loop_spill_costs(costs);
                ra.run(&f, &int_env(5), &mut out).unwrap();
                let moves: Vec<_> = (1..2 + arms).map(|b| spill_moves_in(&f, &out, b)).collect();
                let stores: usize = moves.iter().map(|m| m.0).sum();
                let reloads: usize = moves.iter().map(|m| m.1).sum();
                assert_eq!((stores, reloads), (0, 2), "{arms} arms, costs {costs}: {moves:?}\n{}", ra.dump());
            }
        }
    }

    #[test]
    fn loop_spill_costs_keep_constants_that_the_loop_reads() {
        // `t` and `u` need one register more than there is. `o` is not read
        // before the end of the loop, so it goes, not the constant `k`, even
        // though `k` needs no slot: each turn would have to compute it again.
        let mut f = RaFunc::default();
        let vs: Vec<VReg> = (0..7).map(|_| f.new_vreg(RegClass::Int)).collect();
        let [k, o, p0, p, t, u, p1] = vs[..] else { unreachable!() };
        f.remat = vec![false; 7];
        f.remat[k.index()] = true;
        f.begin_block();
        for v in [k, o, p0] {
            inst(&mut f, &[(v.into(), Def)]);
        }
        inst(&mut f, &[]);
        f.add_succ(1);
        f.add_arg(p0);
        f.begin_block();
        f.add_param(p);
        inst(&mut f, &[(t.into(), Def), (p.into(), Use)]);
        inst(&mut f, &[(u.into(), Def), (t.into(), Use)]);
        inst(&mut f, &[(t.into(), Use), (u.into(), Use)]);
        inst(&mut f, &[(k.into(), Use)]);
        inst(&mut f, &[(p1.into(), Def), (p.into(), Use)]);
        f.add_succ(2);
        f.add_succ(3);
        f.begin_block();
        inst(&mut f, &[]);
        f.add_succ(1);
        f.add_arg(p1);
        f.begin_block();
        inst(&mut f, &[(o.into(), Use)]);

        let (mut ra, mut out) = (RegAllocator::new(), RaOutput::default());
        ra.set_loop_spill_costs(true);
        ra.run(&f, &int_env(4), &mut out).unwrap();
        let in_loop = f.blocks[1].inst_start..f.blocks[2].inst_end;
        assert!(!out.edits.iter().any(|e| in_loop.contains(&e.gap) && e.from != e.to), "{:?}\n{}", out.edits, ra.dump());
    }

    #[test]
    fn loop_spill_costs_leave_dispatch_loops_alone() {
        // With many arms the weight of an arm says nothing about how often it
        // runs: the costs must not change what the loop spills.
        let (mut ra, mut out) = (RegAllocator::new(), RaOutput::default());
        let mut loop_moves = |arms: usize, costs: bool| {
            let f = carried_and_invariant_loop(arms);
            ra.set_evict_policy(EvictPolicy::NextUse);
            ra.set_loop_spill_costs(costs);
            ra.run(&f, &int_env(5), &mut out).unwrap();
            (1..2 + arms).map(|b| spill_moves_in(&f, &out, b)).collect::<Vec<_>>()
        };
        assert_ne!(loop_moves(MAX_TURN_ARMS - 1, false), loop_moves(MAX_TURN_ARMS - 1, true));
        assert_eq!(loop_moves(MAX_TURN_ARMS, false), loop_moves(MAX_TURN_ARMS, true));
    }

    #[test]
    fn cascading_branch_loop_prefers_shallower_fast_path_for_phi_coalescing() {
        // Depth-1 loop with a cascading 3-way branch:
        //   B1 (header, weight 256) -> B2 (fast, 128) | B3 (mid, 128)
        //   B3 -> B4 (arm2, 64) | B5 (deep, 64)
        //   B5 -> B6 (arm3, 32) | B7 (arm4, 32)
        // All four arms jump to B8(phi) -> B1.
        // `v_fast` (defined in B1) is live through B3 and B5 (so it interferes
        // with `v_arm2`, `v_arm3`, and `v_arm4` in a 3-register environment).
        // `v_arm2` and `v_arm3` share a different register, while `v_arm4` can
        // take `v_fast`'s register. Static copy weights give B2 (128) > B4+B6 (96),
        // so `phi` must coalesce with `v_fast` leaving zero copy edits in B2.
        let env = int_env(4);
        let mut f = RaFunc::default();
        let v_fast = f.new_vreg(RegClass::Int);
        let v_shared = f.new_vreg(RegClass::Int);
        let v_arm2 = f.new_vreg(RegClass::Int);
        let v_arm3 = f.new_vreg(RegClass::Int);
        let v_arm4 = f.new_vreg(RegClass::Int);
        let phi = f.new_vreg(RegClass::Int);
        let v_sum = f.new_vreg(RegClass::Int);
        let v_next = f.new_vreg(RegClass::Int);

        // B0 (entry): -> B1(v_init)
        let v_init = f.new_vreg(RegClass::Int);
        f.begin_block();
        inst(&mut f, &[(v_init.into(), Def)]);
        inst(&mut f, &[]);
        f.add_succ(1);
        f.add_arg(v_init);

        // B1 (loop header): defines v_fast, branches to B2 (fast) or B3 (mid)
        f.begin_block();
        f.add_param(v_sum);
        inst(&mut f, &[(v_fast.into(), Def)]);
        inst(&mut f, &[(v_fast.into(), Use)]);
        f.add_succ(2);
        f.add_succ(3);

        // B2 (fast arm, 50%): passes v_fast to B8
        f.begin_block();
        let b2_gap = f.insts.len() as u32;
        inst(&mut f, &[]);
        f.add_succ(8);
        f.add_arg(v_fast);

        // B3 (mid, 50%): defines v_shared from v_fast, tests v_fast, branches to B4 or B5
        f.begin_block();
        inst(&mut f, &[(v_shared.into(), Def), (v_fast.into(), Use)]);
        inst(&mut f, &[(v_fast.into(), Use)]);
        f.add_succ(4);
        f.add_succ(5);

        // B4 (arm2, 25%): computes v_arm2 reusing v_shared, passes v_arm2 to B8
        f.begin_block();
        let op_s = f.operands.len() as u32;
        f.operands.push(Operand::new(v_arm2.into(), Def));
        f.operands.push(Operand::new(v_shared.into(), Use));
        f.add_inst(op_s, INST_REUSE_HINT, NO_CLOBBER);
        inst(&mut f, &[]);
        f.add_succ(8);
        f.add_arg(v_arm2);

        // B5 (deep, 25%): tests v_fast, branches to B6 or B7
        f.begin_block();
        inst(&mut f, &[(v_fast.into(), Use)]);
        f.add_succ(6);
        f.add_succ(7);

        // B6 (arm3, 12.5%): computes v_arm3 reusing v_shared, passes v_arm3 to B8
        f.begin_block();
        let op_s = f.operands.len() as u32;
        f.operands.push(Operand::new(v_arm3.into(), Def));
        f.operands.push(Operand::new(v_shared.into(), Use));
        f.add_inst(op_s, INST_REUSE_HINT, NO_CLOBBER);
        inst(&mut f, &[]);
        f.add_succ(8);
        f.add_arg(v_arm3);

        // B7 (arm4, 12.5%): v_fast is dead here; defines v_arm4 and passes it to B8
        f.begin_block();
        inst(&mut f, &[(v_arm4.into(), Def), (v_shared.into(), Use)]);
        inst(&mut f, &[]);
        f.add_succ(8);
        f.add_arg(v_arm4);

        // B8 (join): uses phi and v_sum -> branches to B9 (backedge) or B10 (exit)
        f.begin_block();
        f.add_param(phi);
        inst(&mut f, &[(v_next.into(), Def), (v_sum.into(), Use), (phi.into(), Use)]);
        f.add_succ(9);
        f.add_succ(10);

        // B9 (backedge): -> B1(v_next)
        f.begin_block();
        inst(&mut f, &[]);
        f.add_succ(1);
        f.add_arg(v_next);

        // B10 (exit)
        f.begin_block();
        inst(&mut f, &[(v_next.into(), Use)]);

        let mut ra = RegAllocator::new();
        let mut out = RaOutput::default();
        ra.run(&f, &env, &mut out).unwrap();

        assert!(ra.copy_weight[2] > ra.copy_weight[4], "copy_weight={:?}", ra.copy_weight);
        assert!(ra.copy_weight[4] > ra.copy_weight[6], "copy_weight={:?}", ra.copy_weight);
        assert_eq!(
            ra.last_reg[phi.index()],
            ra.last_reg[v_fast.index()],
            "phi should coalesce with the shallower fast-path value `v_fast`\n{}",
            ra.dump()
        );
        let b2_copies = out.edits.iter().filter(|e| e.gap == b2_gap).count();
        assert_eq!(b2_copies, 0, "fast-path edge B2 should have zero copy edits: {:?}", out.edits);
    }

    /// The copy weights of a function that is only control flow, given the
    /// successors of each block.
    fn copy_weights(blocks: &[&[u32]]) -> Vec<u32> {
        let mut f = RaFunc::default();
        for succs in blocks {
            f.begin_block();
            inst(&mut f, &[]);
            for &s in *succs {
                f.add_succ(s);
            }
        }
        let mut ra = RegAllocator::new();
        ra.run(&f, &int_env(4), &mut RaOutput::default()).unwrap();
        ra.copy_weight
    }

    #[test]
    fn loop_exits_take_no_share_of_the_frequency() {
        // The edge blocks of the exits (3 and 5, or 4) are laid out in the loop.
        let two_exits = copy_weights(&[&[1], &[2, 3], &[4, 5], &[6], &[6], &[1], &[]]);
        assert_eq!(two_exits[1..6], [256; 5]);
        let other_order = copy_weights(&[&[1], &[2, 3], &[6], &[4, 5], &[1], &[6], &[]]);
        assert_eq!(other_order[1..5], [256; 4]);
        // An exit that is a path of its own (3 and 4), with a branch in it.
        let returns = copy_weights(&[&[1], &[2, 5], &[3, 4], &[], &[], &[1]]);
        assert_eq!(returns[1..], [256, 256, 128, 128, 256]);
        // Branches that stay (2 and 4) still share the frequency, exit or not.
        let split = copy_weights(&[&[1], &[2, 3, 4], &[5], &[6], &[5], &[1], &[]]);
        assert_eq!(split[1..6], [256, 128, 128, 128, 256]);
        // So does one (4) that is laid out below the block it goes on with.
        let below = copy_weights(&[&[1], &[2, 4], &[3], &[5], &[3], &[6, 7], &[1], &[]]);
        assert_eq!(below[1..7], [256, 128, 256, 128, 256, 256]);
    }

    #[test]
    fn exits_of_nested_loops_take_no_share_of_the_frequency() {
        // Out of the inner loop (3 to 7) by an edge block (5) that goes on
        // with the outer one (1 to 8).
        let to_outer = copy_weights(&[&[1], &[2, 9], &[3], &[4, 5], &[6, 7], &[1], &[8], &[3], &[1], &[]]);
        assert_eq!(to_outer[1..9], [256, 256, 4096, 4096, 4096, 4096, 4096, 256]);
        // The loop at 3 is on a path that leaves the outer one (1 to 6).
        let last_loop = copy_weights(&[&[1], &[2, 6], &[3], &[4, 5], &[3], &[], &[1]]);
        assert_eq!([last_loop[1], last_loop[2], last_loop[6]], [256; 3]);
        // The same, but the outer loop goes on after the loop at 3.
        let inner_loop = copy_weights(&[&[1], &[2, 6], &[3], &[4, 5], &[3], &[1], &[1]]);
        assert_eq!([inner_loop[1], inner_loop[2], inner_loop[6]], [256, 128, 128]);
        // The loop at 3 (to 9) goes on with the outer one (1 to 10) from the
        // loop at 5 in it only, and returns otherwise.
        let from_innermost = copy_weights(&[
            &[1], &[2, 10], &[3], &[4, 11], &[5], &[6, 7], &[1], &[8, 9], &[5], &[3], &[1], &[],
        ]);
        assert_eq!([from_innermost[1], from_innermost[2], from_innermost[10]], [256, 128, 128]);
        // The loop at 6 goes on with both loops around it: the exit (4) of the
        // one at 3 (to 10) still leaves that one.
        let to_both = copy_weights(&[
            &[1], &[2, 11], &[3], &[4, 5], &[1], &[6], &[7, 8], &[1], &[9, 10], &[6], &[3], &[1],
        ]);
        assert_eq!([to_both[3], to_both[5]], [4096; 2]);
    }
}

#[cfg(test)]
impl RegAllocator {
    pub(crate) fn dump(&self) -> String {
        let mut s = String::new();
        for (i, it) in self.intervals.iter().enumerate() {
            s += &format!(
                "int{i} %{} {:?} reg={} spilled={} uses={:?}\n",
                it.vreg,
                it.ranges.iter().map(|r| (r.from, r.to)).collect::<Vec<_>>(),
                it.reg,
                it.spilled,
                it.uses(&self.uses).iter().map(|u| (u >> 1, u & 1)).collect::<Vec<_>>()
            );
        }
        for (p, f) in self.fixed.iter().enumerate() {
            if !f.is_empty() {
                s += &format!("fixed p{p}: {:?}\n", f.iter().map(|r| (r.from, r.to)).collect::<Vec<_>>());
            }
        }
        s
    }
}

#[cfg(test)]
const _: () = {
    const fn assert_sync_unwind_safe<T: Sync + std::panic::RefUnwindSafe>() {}
    assert_sync_unwind_safe::<RegAllocator>();
};
