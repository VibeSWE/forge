//! Instruction selection: Forge IR -> [`MInst`] with virtual registers.
//!
//! Each IR block is lowered *backwards* (terminator first) so that when an
//! instruction is reached, every same-block user has already decided whether
//! it folded the instruction into itself (compare+branch, shifted operands,
//! address modes, madd, ...). Each IR instruction's machine code is produced
//! forward into a small chunk; chunks are reversed at the end of the block.
//!
//! Narrow-integer invariant: an `i8`/`i16`/`i32` value lives in a 64-bit
//! register whose bits above the type width are **undefined**. Instructions
//! whose result depends on those bits (compares, division, right shifts,
//! extensions, int->float, min/max, ...) extend explicitly; values known to
//! be zero-extended (narrow loads, compare results, `uext`, masked `and`,
//! constants) skip that extension.

use forge_codegen::lines::compact_locs;
use forge_codegen::{CodegenError, OperandKind, PReg, PRegSet, Reg, RegClass, RelocTarget, VReg};
use forge_ir::*;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::abi::{ArgLoc, Platform, classify};
use crate::encode::{const_cost, fp_imm8, imm12, logical_imm};
use crate::inst::*;
use crate::regs::*;

mod crc;
mod ops;
mod strided;
mod triple;
mod vec;

/// A machine block produced by lowering.
#[derive(Clone, Debug, Default)]
pub struct MBlock {
    /// Label id (branch targets refer to ids, not positions).
    pub id: u32,
    pub start: u32,
    pub end: u32,
    pub params: (u32, u32),
    pub args: (u32, u32),
}

/// Reusable lowering state and output.
#[derive(Default)]
pub struct LowerCtx {
    // per value
    vreg_of: Vec<u32>,
    uses: Vec<u32>,
    alias: Vec<u32>,
    /// Block params known to be zero-extended (see `find_zext_params`).
    zext_param: Vec<bool>,
    /// Vector values whose upper 64 bits reach an observable use.
    high_vector: Vec<bool>,
    /// Block params whose whole 64-bit register is zero-extended.
    zext64_param: Vec<bool>,
    /// (param, incoming value, from, to) of the edges into the
    /// candidates of `find_zext_params`.
    zext_edges: Vec<(Value, Value, Block, Block)>,
    /// `(x, lo, hi, start)`: in the blocks `b` with `range_blocks[start +
    /// b]`, the register of `x` holds a number in `lo..hi` (see
    /// `find_range_facts`).
    range_facts: Vec<(Value, u32, u32, u32)>,
    range_blocks: Vec<bool>,
    /// `(x, lo, hi, block, side)`: the edge from `block` to `side` is the
    /// passing side of a range check putting `x` in `lo..hi`.
    range_checks: Vec<(Value, u32, u32, Block, Block)>,
    /// `range_facts` apply to `cur_block`: set while blocks are lowered.
    range_live: bool,
    /// Per inst: narrow `i8` add/sub of a high-half constant lowered as
    /// `sub w, x, #(256 - k)` so unsigned range checks `x - m < bound`
    /// avoid `uxtb`.
    range_sub: Vec<bool>,
    /// Per inst: sign-extending load op when every use of a narrow non-volatile
    /// integer load is a `Sext` of the same width class (see `find_sext_loads`).
    sext_load: Vec<Option<LoadOp>>,
    /// Per inst: non-cold `Iadd`/`Isub(base, imm12)` or `SymbolAddr` whose uses
    /// are all in cold blocks and rematerialized at those uses (see `plan_sink_cold`).
    sink_cold: Vec<bool>,
    /// Nonzero for a scalar compare all of whose uses are in its own block
    /// and set the flags from the compare itself (see
    /// `find_flag_only_compares`); zero for every other value.
    flag_uses: Vec<u32>,
    /// Branch-only continuations of a masked value, in reverse lowering order.
    bit_branches: SmallVec<[(Inst, Value, u8); 4]>,
    // per inst
    fused: Vec<bool>,
    inst_block: Vec<u32>,
    inst_color: Vec<u32>,
    // per block
    in_edges: Vec<u32>,
    mblock_of: Vec<u32>,
    /// Constants hoisted out of loops: per inst, the block it is emitted in
    /// (NONE = not hoisted); per block, the hoisted constants.
    hoist_to: Vec<u32>,
    hoisted: Vec<Vec<Inst>>,
    /// Per block: the preheader its constants are hoisted to (or NONE).
    block_hoist: Vec<u32>,
    /// Innermost loop of each block and parent of each loop (`NONE`: no
    /// loop); empty when the function has no loop.
    pub(crate) loop_of: Vec<u32>,
    pub(crate) loop_parent: Vec<u32>,
    /// Per-loop PGO execution count of the loop header (`empty` without PGO).
    pub(crate) loop_pgo: Vec<u64>,
    /// Exact profile counts bound the mean header visits per entry below two.
    pub(crate) few_backedges: Vec<bool>,
    pub(crate) loop_has_call: Vec<bool>,
    /// Constants created by the lowering itself inside loops: (preheader
    /// block, instruction), materialized before the preheader's terminator.
    late_consts: Vec<(u32, MInst)>,
    /// Scratch of the load/store pairing pass.
    pair_gone: Vec<bool>,
    /// Reusable scratch for `fold_into_users`, `plan_emission`, `plan_constant_hoisting`.
    fold_uses: Vec<u32>,
    fold_defs: Vec<u32>,
    fold_edge: Vec<bool>,
    plan_seen: Vec<bool>,
    plan_ord: Vec<Block>,
    plan_first: Vec<u32>,
    plan_epos: Vec<u32>,
    plan_deferred: Vec<u32>,
    hoist_edge_uses: Vec<u32>,
    hoist_has_call: Vec<bool>,
    /// Per vreg: defined by a constant rematerialized for one use (see
    /// `reuse_consts`).
    fresh_const: Vec<bool>,
    /// Wide cheap constants materialized once in the entry block and shared
    /// across blocks (see `plan_shared_consts`).
    shared_consts: Vec<SharedConst>,
    /// IR block whose zero-fill sharing `zf_shared` holds (`u32::MAX`:
    /// none).
    zf_block: u32,
    /// Sorted zero fills of `zf_block` that share a zeroed vector register.
    zf_shared: Vec<forge_ir::Inst>,
    /// Per machine block id: the block is rarely executed (a cold IR
    /// block, an edge out of one or into one). Missing entries: false.
    pub cold_ids: Vec<bool>,
    /// Function PGO entry count (`None` without PGO).
    pub pgo_entry_count: Option<u64>,
    /// Per-main-mblock PGO execution count (parallel to `order`; empty without PGO).
    pub pgo_ids: Vec<u64>,
    reachable: Vec<bool>,
    pub(crate) order: Vec<Block>,
    // output
    pub insts: Vec<MInst>,
    pub mblocks: Vec<MBlock>,
    /// Indices into `mblocks` in emission order (entry first).
    pub emit_seq: Vec<u32>,
    pub params_pool: Vec<VReg>,
    pub args_pool: Vec<VReg>,
    pub jt_targets: Vec<u32>,
    pub call_infos: Vec<CallInfo>,
    /// Source location of each call (parallel to `call_infos`; empty
    /// without debug info), and of the instruction being lowered.
    pub call_locs: Vec<u64>,
    /// Source location of the first instruction of each block that has
    /// one, by block label id (empty without debug info).
    pub block_locs: Vec<u64>,
    pub cur_loc: u64,
    /// Source location of each machine instruction (parallel to `insts`;
    /// empty without debug info, see [`forge_codegen::lines`]).
    pub inst_locs: Vec<u64>,
    pub vreg_class: Vec<RegClass>,
    pub num_mblock_ids: u32,
    pub outgoing_size: u32,
    /// The callee-saved registers the calls of this function pass something
    /// in (`regs::SWIFT_SELF`, `regs::SWIFT_ERROR`): the frame saves them.
    pub swift_regs: PRegSet,
    /// `swifttailcc` ([`forge_ir::CallConv::SwiftTail`]): the function takes
    /// `stack_in` bytes of stack arguments with it, whichever way it leaves.
    pub swift_tail: bool,
    pub stack_in: u32,
    /// The function has an asynchronous context: a frame says so to whoever
    /// walks the stack (`emit::Frame::context`).
    pub async_context: bool,
    /// The function asked for the place of that context, so it has a frame.
    pub stores_context: bool,
    /// The jumps to functions that take stack arguments: the number of the
    /// `CallInfo` and the bytes.
    pub tail_args: SmallVec<[(u32, u32); 2]>,
    /// Some call takes the object that the call before it returned
    /// (`forge_codegen::objc`).
    pub takes_returned_object: bool,
    pub has_calls: bool,
    /// The function takes the address of a stack slot (no tail calls then:
    /// the callee could still use the slot after the frame is gone).
    pub has_stack_addr: bool,
    /// Call to lower as a tail call (its block's `return` was skipped).
    pub tail_call: Option<Inst>,
    /// Invoking call of the block being lowered: its result moves are
    /// already in the block of the normal edge.
    pub invoke_call: Option<Inst>,
    pub uses_incoming_stack: bool,
    /// `return_address` reads the frame record: a leaf keeps its own too.
    pub needs_record: bool,
    /// `variadic_start` or `return_address` was lowered to a read of the
    /// frame pointer. Operand visitors skip `x29`, so shrink-wrapping cannot
    /// see that read.
    pub reads_fp: bool,
    /// Register save area between the frame record and the caller's stack
    /// on Windows ARM64. With it the va_list cursor can cross x7 in memory.
    pub varargs_home: bool,
    /// Callee-saved pairs are stored lower register first (the order
    /// Windows unwind codes describe); the other platforms use the order
    /// of Mach-O compact unwind.
    pub ms_frame: bool,
    /// Apple arm64 target (16 KiB hardware guard pages).
    pub darwin: bool,
    /// The program also runs on systems that do not know extended frames.
    pub old_unwinders: bool,
    /// The stack-protector canary slot (`forge_codegen::stack_protect`):
    /// the frame layout puts it above every other slot.
    pub canary_slot: Option<u32>,
    /// The register save area and `va_list` of an AAPCS64 variadic
    /// definition ([`crate::abi::VA_AREA_SIZE`]).
    pub va_area: Option<u32>,
    /// Fast `-O0` codegen mode: skip non-essential machine optimization passes.
    pub fast: bool,
    // scratch
    cur: Vec<MInst>,
    rev: Vec<MInst>,
    /// Parallel to `rev` (with debug info).
    rev_locs: Vec<u64>,
    /// Source location of each instruction of the block being lowered
    /// (with debug info).
    blk_locs: Vec<u64>,
    aux: Vec<AuxBlock>,
    aux_insts: Vec<MInst>,
    cases: Vec<(u64, BlockCall)>,
    stack: Vec<Block>,
    // Cached IR analyses for the current function (reused across calls).
    cfg: forge_ir::analysis::Cfg,
    dt: forge_ir::analysis::DomTree,
    li: Option<forge_ir::analysis::LoopInfo>,
    cfg_valid: bool,
}

/// A wide cheap constant shared from the entry block (see
/// `plan_shared_consts`).
#[derive(Clone, Copy)]
struct SharedConst {
    bits: u64,
    reg: Reg,
}

struct AuxBlock {
    id: u32,
    start: u32,
    end: u32,
    args: (u32, u32),
    /// Source location of the instruction it was lowered for.
    loc: u64,
}

#[derive(Clone, Copy)]
struct SwitchRange {
    lo: u64,
    hi: u64,
    dest: BlockCall,
}

#[derive(Clone, Copy)]
enum SwitchTest {
    Below(u64),
    BelowEq(u64),
    InRange(u64, u64),
}

#[derive(Clone, Copy)]
enum TreeNode {
    Cond { id: u32, test: SwitchTest, taken: u32, not_taken: u32 },
    Pivot { id: u32, pivot: u64, eq: u32, lt: u32, gt: u32 },
    JumpTable { id: u32, min: u64, span: u64, start: u32, len: u32, guard_miss: Option<u32> },
}

const NONE: u32 = u32::MAX;

/// How deep [`Lower::known_width`] follows operands.
const WIDTH_DEPTH: u32 = 5;

pub struct Lower<'a> {
    pub f: &'a Function,
    pub decls: &'a ModuleDecls,
    pub c: &'a mut LowerCtx,
    pub platform: Platform,
    /// The target has the LSE atomic instructions (ARMv8.1).
    pub lse: bool,
    /// Hardware CRC32 is part of the target baseline.
    pub crc: bool,
    /// The target has the dot product instructions (`udot`/`sdot`, FEAT_DotProd).
    pub dotprod: bool,
    pub fp16: bool,
    /// x18 is an ordinary caller-saved register (not reserved by the platform).
    pub x18: bool,
    /// IR block being lowered (index).
    pub cur_block: u32,
}

type R<T> = Result<T, CodegenError>;

fn unsupported<T>(s: impl Into<String>) -> R<T> {
    Err(CodegenError::Unsupported(s.into()))
}

#[inline]
fn size_of(ty: Type) -> Size {
    if ty.bits() > 32 { Size::X } else { Size::W }
}

fn ordering(o: AtomicOrdering) -> Ordering {
    match o {
        AtomicOrdering::Relaxed => Ordering { acquire: false, release: false },
        AtomicOrdering::Acquire => Ordering { acquire: true, release: false },
        AtomicOrdering::Release => Ordering { acquire: false, release: true },
        AtomicOrdering::AcqRel | AtomicOrdering::SeqCst => Ordering { acquire: true, release: true },
    }
}

fn int_cond(cc: IntCC) -> Cond {
    match cc {
        IntCC::Eq => Cond::Eq,
        IntCC::Ne => Cond::Ne,
        IntCC::Slt => Cond::Lt,
        IntCC::Sle => Cond::Le,
        IntCC::Sgt => Cond::Gt,
        IntCC::Sge => Cond::Ge,
        IntCC::Ult => Cond::Lo,
        IntCC::Ule => Cond::Ls,
        IntCC::Ugt => Cond::Hi,
        IntCC::Uge => Cond::Hs,
    }
}

/// Condition after `fcmp a, b` that is true iff `a cc b`.
fn float_cond(cc: FloatCC) -> Cond {
    match cc {
        FloatCC::Eq => Cond::Eq,
        FloatCC::Ne => Cond::Ne,
        FloatCC::Lt => Cond::Mi,
        FloatCC::Le => Cond::Ls,
        FloatCC::Gt => Cond::Gt,
        FloatCC::Ge => Cond::Ge,
        FloatCC::Ord => Cond::Vc,
        FloatCC::Uno => Cond::Vs,
    }
}

/// Register class of a value of type `ty`.
fn class_of(ty: Type) -> RegClass {
    match ty {
        Type::I8 | Type::I16 | Type::I32 | Type::I64 | Type::I128 => RegClass::Int,
        Type::F16 | Type::F32 | Type::F64 => RegClass::Float,
        Type::F128 | Type::V128 | Type::V256 | Type::V512 => RegClass::Vector,
    }
}

/// Register-to-register copy of a value of type `ty` (`rd`/`rn` may be
/// physical ABI registers).
pub(crate) fn copy_inst(ty: Type, rd: Reg, rn: Reg) -> MInst {
    match class_of(ty) {
        RegClass::Int => MInst::Mov { rd, rm: rn },
        RegClass::Float => MInst::FMov { rd, rn },
        RegClass::Vector => MInst::VMov { rd, rn },
    }
}

fn sext_bits(v: u64, bits: u32) -> i64 {
    if bits >= 64 { v as i64 } else { ((v << (64 - bits)) as i64) >> (64 - bits) }
}

impl<'a> Lower<'a> {
    // ------------------------------------------------------------ setup

    pub fn run(&mut self) -> R<()> {
        let f = self.f;
        if f.uses_v256() {
            return Err(CodegenError::Unsupported("256-bit vectors (v256) are not supported on aarch64".into()));
        }
        if f.uses_v512() {
            return Err(CodegenError::Unsupported("512-bit vectors (v512) are not supported on aarch64".into()));
        }
        let c = &mut *self.c;
        let nv = f.values.len();
        let ni = f.insts.len();
        let nb = f.blocks.len();
        c.vreg_of.clear();
        c.vreg_of.resize(nv, NONE);
        c.uses.clear();
        c.uses.resize(nv, 0);
        c.alias.clear();
        c.alias.resize(nv, NONE);
        c.fused.clear();
        c.fused.resize(ni, false);
        c.inst_block.clear();
        c.inst_block.resize(ni, NONE);
        c.inst_color.clear();
        c.inst_color.resize(ni, 0);
        c.in_edges.clear();
        c.in_edges.resize(nb, 0);
        c.mblock_of.clear();
        c.mblock_of.resize(nb, NONE);
        c.reachable.clear();
        c.reachable.resize(nb, false);
        c.hoist_to.clear();
        c.hoist_to.resize(ni, NONE);
        c.range_sub.clear();
        c.range_sub.resize(ni, false);
        c.sext_load.clear();
        c.sext_load.resize(ni, None);
        c.sink_cold.clear();
        c.sink_cold.resize(ni, false);
        c.block_hoist.clear();
        c.block_hoist.resize(nb, NONE);
        c.loop_of.clear();
        c.loop_parent.clear();
        c.loop_pgo.clear();
        c.few_backedges.clear();
        c.loop_has_call.clear();
        c.late_consts.clear();
        for h in &mut c.hoisted {
            h.clear();
        }
        if c.hoisted.len() < nb {
            c.hoisted.resize_with(nb, Vec::new);
        }
        c.order.clear();
        c.emit_seq.clear();
        c.insts.clear();
        c.mblocks.clear();
        c.params_pool.clear();
        c.args_pool.clear();
        c.jt_targets.clear();
        c.call_infos.clear();
        c.call_locs.clear();
        c.block_locs.clear();
        c.cur_loc = 0;
        c.inst_locs.clear();
        c.vreg_class.clear();
        c.fresh_const.clear();
        c.shared_consts.clear();
        c.zf_block = u32::MAX;
        c.zf_shared.clear();
        c.cold_ids.clear();
        c.pgo_entry_count = f.pgo_entry_count;
        c.pgo_ids.clear();
        c.outgoing_size = 0;
        c.swift_regs = PRegSet::EMPTY;
        c.swift_tail = f.sig.is_swift_tail();
        c.stack_in = if c.swift_tail { classify(&f.sig, &[], self.platform)?.stack_size } else { 0 };
        c.async_context = f.sig.params.iter().any(|p| p.purpose == ArgPurpose::SwiftAsync);
        c.stores_context = false;
        c.tail_args.clear();
        c.takes_returned_object = false;
        c.has_calls = false;
        c.uses_incoming_stack = false;
        c.needs_record = false;
        c.reads_fp = false;
        c.varargs_home = self.platform == Platform::Windows && f.sig.variadic_from.is_some()
            && f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::VariadicStart));
        c.tail_call = None;
        c.invoke_call = None;
        c.has_stack_addr = f.sig.params.iter().any(|p| matches!(p.purpose, ArgPurpose::ByVal { .. }));
        let check_stack_addr = !f.slots.is_empty() || f.sig.variadic_from.is_some();
        c.aux.clear();
        c.aux_insts.clear();
        c.bit_branches.clear();
        c.cfg_valid = false;
        c.li = None;

        let Some(entry) = f.entry_block() else { return Err(CodegenError::Invalid("function without blocks".into())) };
        // Reachability (DFS).
        c.stack.clear();
        c.stack.push(entry);
        c.reachable[entry.index()] = true;
        while let Some(b) = c.stack.pop() {
            if let Some(t) = f.terminator(b) {
                f.for_each_dest(t, |bc| {
                    if !c.reachable[bc.block.index()] {
                        c.reachable[bc.block.index()] = true;
                        c.stack.push(bc.block);
                    }
                });
            } else {
                return Err(CodegenError::Invalid(format!("{b} has no terminator")));
            }
        }
        // Block order: layout order, cold blocks last.
        for &b in &f.layout {
            if c.reachable[b.index()] && (!f.blocks[b.index()].cold || b == entry) {
                c.order.push(b);
            }
        }
        for &b in &f.layout {
            if c.reachable[b.index()] && f.blocks[b.index()].cold && b != entry {
                c.order.push(b);
            }
        }
        if !c.fast && f.emit_order.is_empty() {
            rotate_loops(f, &mut c.order, &mut c.stack);
        }
        for (i, &b) in c.order.iter().enumerate() {
            c.mblock_of[b.index()] = i as u32;
        }
        c.cold_ids.extend(c.order.iter().map(|&b| f.blocks[b.index()].cold && b != entry));
        if !f.pgo_block_counts.is_empty() {
            c.pgo_ids.extend(c.order.iter().map(|&b| f.pgo_block_counts.get(b.index()).copied().unwrap_or(0)));
        }
        c.num_mblock_ids = c.order.len() as u32;

        // Uses, colors, aliases, edges (also collecting cheap presence flags
        // to skip unnecessary pre-lowering passes).
        let has_aliases = f.has_aliases();
        let mut has_wide_iconst = false;
        let mut has_uext = false;
        let mut has_icmp = false;
        let mut has_fcmp = false;
        let mut has_brif = false;
        macro_rules! res_v {
            ($v:expr) => {
                if has_aliases { f.resolve($v) } else { $v }
            };
        }
        for &b in &c.order {
            let mut color = 0u32;
            let insts = f.block_insts(b);
            for &inst in insts {
                c.inst_block[inst.index()] = b.0;
                let d = f.inst(inst);
                // A lifetime marker emits nothing: loads fold across it.
                if (d.writes_memory() && !matches!(*d, InstData::Lifetime { .. })) || matches!(*d, InstData::Trap { .. }) {
                    color += 1;
                }
                c.inst_color[inst.index()] = color;
                match *d {
                    InstData::StackAddr { .. } | InstData::VariadicStart => {
                        if check_stack_addr {
                            c.has_stack_addr = true;
                        }
                    }
                    InstData::Iconst { ty: Type::I64, imm } => {
                        has_wide_iconst |= imm > i64::from(i32::MAX);
                    }
                    InstData::Iconst { .. }
                    | InstData::Fconst { .. }
                    | InstData::Vconst { .. }
                    | InstData::SymbolAddr { .. }
                    | InstData::TlsAddr { .. }
                    | InstData::Trap { .. }
                    | InstData::LandingPad
                    | InstData::ReturnAddress
                    | InstData::Fence { .. } => {}
                    InstData::Unary { op, arg, .. } => {
                        let ra = res_v!(arg);
                        c.uses[ra.index()] += 1;
                        if matches!(op, UnaryOp::Trunc | UnaryOp::NonNull) {
                            let r = f.first_result(inst);
                            c.alias[r.index()] = ra.0;
                        } else if op == UnaryOp::Uext {
                            has_uext = true;
                        }
                    }
                    InstData::Load { addr, .. } | InstData::AtomicLoad { addr, .. } | InstData::Splat { arg: addr, .. } => {
                        c.uses[res_v!(addr).index()] += 1;
                    }
                    InstData::Icmp { args: [a, b2], .. } => {
                        has_icmp = true;
                        c.uses[res_v!(a).index()] += 1;
                        c.uses[res_v!(b2).index()] += 1;
                    }
                    InstData::Fcmp { args: [a, b2], .. } => {
                        has_fcmp = true;
                        c.uses[res_v!(a).index()] += 1;
                        c.uses[res_v!(b2).index()] += 1;
                    }
                    InstData::Binary { args: [a, b2], .. }
                    | InstData::Overflow { args: [a, b2], .. }
                    | InstData::Store { value: a, addr: b2, .. }
                    | InstData::AtomicStore { value: a, addr: b2, .. } => {
                        c.uses[res_v!(a).index()] += 1;
                        c.uses[res_v!(b2).index()] += 1;
                    }
                    InstData::Select { cond, args: [a, b2] } => {
                        c.uses[res_v!(cond).index()] += 1;
                        c.uses[res_v!(a).index()] += 1;
                        c.uses[res_v!(b2).index()] += 1;
                    }
                    InstData::Call { args, .. } | InstData::Return { args } => {
                        for &v in f.list(args) {
                            c.uses[res_v!(v).index()] += 1;
                        }
                    }
                    InstData::Jump { dest } => {
                        for &v in f.list(dest.args) {
                            c.uses[res_v!(v).index()] += 1;
                        }
                    }
                    InstData::Brif { cond, then_dest, else_dest } => {
                        has_brif = true;
                        c.uses[res_v!(cond).index()] += 1;
                        for &v in f.list(then_dest.args) {
                            c.uses[res_v!(v).index()] += 1;
                        }
                        for &v in f.list(else_dest.args) {
                            c.uses[res_v!(v).index()] += 1;
                        }
                    }
                    _ => {
                        f.for_each_arg(inst, |v| c.uses[res_v!(v).index()] += 1);
                    }
                }
            }
            if let Some(&t) = insts.last() {
                match *f.inst(t) {
                    InstData::Jump { dest } => c.in_edges[dest.block.index()] += 1,
                    InstData::Brif { then_dest, else_dest, .. } => {
                        c.in_edges[then_dest.block.index()] += 1;
                        c.in_edges[else_dest.block.index()] += 1;
                    }
                    InstData::Invoke { normal, unwind, .. } => {
                        c.in_edges[normal.block.index()] += 1;
                        c.in_edges[unwind.block.index()] += 1;
                    }
                    InstData::Switch { table, .. } => {
                        let sw = &f.switches[table.index()];
                        for &(_, bc) in &sw.cases {
                            c.in_edges[bc.block.index()] += 1;
                        }
                        c.in_edges[sw.default.block.index()] += 1;
                    }
                    _ => {}
                }
            }
        }
        let mut has_v128 = false;
        for v in &f.values {
            if v.ty == Type::I128 {
                return unsupported("i128 values must be legalized before instruction selection");
            }
            has_v128 |= v.ty == Type::V128;
        }

        if has_v128 {
            self.find_high_vector_uses();
        } else {
            self.c.high_vector.clear();
        }
        if !self.c.fast {
            self.plan_constant_hoisting();
            if has_wide_iconst && self.c.order.len() > 1 && f.opt_size == OptSize::None {
                self.plan_shared_consts();
            }

            self.find_sext_loads();

            self.c.range_facts.clear();
            self.c.range_checks.clear();
            self.c.range_live = false;
            self.find_zext_params();
            if has_icmp {
                // Flip high-half `i8` range-check adds (`x + 0x40 <= 0x1f`) to
                // `sub w, x, #0xc0` before range facts so no `uxtb` is needed.
                self.find_range_sub();
            }
            if has_icmp && has_brif {
                // Again with the range facts: a param that only receives values
                // bounded by range checks is zero-extended too. (The facts only
                // grow the second fixpoint: they stay true.)
                self.find_range_facts();
                if !self.c.range_checks.is_empty() {
                    self.find_zext_params();
                }
            }
            if has_icmp || has_fcmp {
                self.find_flag_only_compares();
            } else {
                self.c.flag_uses.clear();
            }

            // A zero-extension of a value whose register already holds it
            // zero-extended is that register (no copy for the allocator to
            // coalesce, or not: the byte just loaded is often still live).
            if has_uext {
                for k in 0..self.c.order.len() {
                    let b = self.c.order[k];
                    for &inst in self.f.block_insts(b) {
                        if let InstData::Unary { op: UnaryOp::Uext, arg, .. } = *self.f.inst(inst)
                            && self.known_zext(arg)
                        {
                            let r = self.f.first_result(inst);
                            self.c.alias[r.index()] = if has_aliases { self.f.resolve(arg).0 } else { arg.0 };
                        }
                    }
                }
            }
            self.plan_sink_cold(entry);
        } else {
            self.c.range_facts.clear();
            self.c.range_checks.clear();
            self.c.range_live = false;
            self.c.zext_param.clear();
            self.c.zext64_param.clear();
            self.c.flag_uses.clear();
            if has_brif {
                self.plan_bit_branches();
            }
        }

        // Lower blocks.
        self.c.range_live = !self.c.range_facts.is_empty();
        for k in 0..self.c.order.len() {
            let b = self.c.order[k];
            if let Err(e) = self.lower_block(b, b == entry) {
                self.c.range_live = false;
                return Err(e);
            }
        }
        self.c.range_live = false;
        self.insert_late_consts();
        let c = &mut *self.c;
        if !c.fast {
            // (The passes that remove instructions leave their mask in
            // `pair_gone`: the instructions' source locations follow.)
            reuse_consts(&mut c.insts, &mut c.mblocks, &mut c.args_pool, &c.call_infos, &c.fresh_const, &mut c.pair_gone);
            compact_locs(&mut c.inst_locs, &c.pair_gone, c.insts.len());
            combine_extracts(c);
            // (Before `sink_edge_increments`: an increment goes after the
            // instructions that read the old value, including the folded ones.)
            fold_into_users(c);
            merge_zero_stores(&mut c.insts, &mut c.mblocks, &mut c.pair_gone, &c.call_infos);
            compact_locs(&mut c.inst_locs, &c.pair_gone, c.insts.len());
            pair_accesses(&mut c.insts, &mut c.mblocks, &mut c.pair_gone, &mut c.vreg_class, &c.call_infos);
            compact_locs(&mut c.inst_locs, &c.pair_gone, c.insts.len());
            sink_edge_increments(c);
            self.widen_final_copy(entry);
        }
        self.plan_emission(entry);
        Ok(())
    }

    /// A complete, bounded 32-byte copy that ends a single-block leaf:
    /// LDP X; LDP X; STP X; STP X -> LDP Q; STP Q. All loads still precede
    /// stores, and exact argument metadata proves the whole widened access
    /// dereferenceable and the two ranges nonoverlapping. Volatile/atomic
    /// accesses are fenced in machine code and cannot match this sequence.
    fn widen_final_copy(&mut self, entry: Block) {
        if self.c.mblocks.len() != 1 || self.c.insts.len() < 5 || self.f.noalias_args.len() < 2 {
            return;
        }
        let at = self.c.insts.len() - 5;
        let [
            MInst::LoadPair { op: LoadOp::X64, rd1: a, rd2: b, mem: src },
            MInst::LoadPair { op: LoadOp::X64, rd1: c, rd2: d, mem: src2 },
            MInst::StorePair { op: StoreOp::X64, rt1: sa, rt2: sb, mem: dst },
            MInst::StorePair { op: StoreOp::X64, rt1: sc, rt2: sd, mem: dst2 },
            MInst::Ret { .. },
        ] = self.c.insts[at..] else { return };
        if [a, b, c, d] != [sa, sb, sc, sd]
            || !next_to(src, src2, 16) || !next_to(dst, dst2, 16)
        {
            return;
        }
        let f = self.f;
        let mut arg = |mem| {
            let AMode::RegOff { rn, off } = mem else { return None };
            if off < 0 || off % 16 != 0 || off >= 1024 {
                return None;
            }
            f.deref_args.iter().copied().find_map(|(i, bytes)| {
                if i as usize >= f.block_params(entry).len()
                    || u32::try_from(off + 32).ok()? > bytes || !f.noalias_args.contains(&i)
                {
                    return None;
                }
                let v = f.block_params(entry)[i as usize];
                (self.vreg(v) == rn).then_some(i)
            })
        };
        if !matches!((arg(src), arg(dst)), (Some(a), Some(b)) if a != b) {
            return;
        }
        let q0 = self.new_vreg(RegClass::Vector);
        let q1 = self.new_vreg(RegClass::Vector);
        let c = &mut self.c;
        c.insts[at] = MInst::LoadPair { op: LoadOp::Q128, rd1: q0, rd2: q1, mem: src };
        c.insts[at + 2] = MInst::StorePair { op: StoreOp::Q128, rt1: q0, rt2: q1, mem: dst };
        c.insts.remove(at + 3);
        c.insts.remove(at + 1);
        if !c.inst_locs.is_empty() {
            c.inst_locs.remove(at + 3);
            c.inst_locs.remove(at + 1);
        }
        c.mblocks[0].end -= 2;
    }

    /// Emission order: the function's preferred block order when it has one
    /// (blocks it misses keep their place at the end); each block's
    /// auxiliary blocks stay right after it.
    fn plan_emission(&mut self, entry: Block) {
        let f = self.f;
        let c = &mut *self.c;
        c.emit_seq.clear();
        if f.emit_order.is_empty() {
            c.emit_seq.extend(0..c.mblocks.len() as u32);
            return;
        }
        let norder = c.order.len() as u32;
        c.plan_seen.clear();
        c.plan_seen.resize(f.blocks.len(), false);
        c.plan_ord.clear();
        c.plan_ord.reserve(c.order.len());
        for &b in f.emit_order.iter().chain(c.order.iter()) {
            if b.index() < c.plan_seen.len() && !c.plan_seen[b.index()] && c.mblock_of[b.index()] != NONE {
                c.plan_seen[b.index()] = true;
                c.plan_ord.push(b);
            }
        }
        if let Some(k) = c.plan_ord.iter().position(|&b| b == entry)
            && k != 0
        {
            c.plan_ord.remove(k);
            c.plan_ord.insert(0, entry);
        }
        // (The preferred order is already loop-rotated.)
        // First mblock index of each main block (ids < norder are main blocks).
        c.plan_first.clear();
        c.plan_first.resize(norder as usize, NONE);
        for (li, mb) in c.mblocks.iter().enumerate() {
            if mb.id < norder {
                c.plan_first[mb.id as usize] = li as u32;
            }
        }
        // Position of each main block in the emission order.
        c.plan_epos.clear();
        c.plan_epos.resize(norder as usize, u32::MAX);
        for (k, &b) in c.plan_ord.iter().enumerate() {
            c.plan_epos[c.mblock_of[b.index()] as usize] = k as u32;
        }
        c.plan_deferred.clear();
        let li_ref = c.li.as_ref().filter(|li| !li.loops.is_empty());
        // `t` leaves the innermost loop of `b`.
        let exits = |b: Block, t: Block| match li_ref.and_then(|li| li.block_loop[b.index()].map(|l| (li, l))) {
            None => false,
            Some((li, l)) => !li.loops[l as usize].blocks.contains(&t),
        };
        for (k, &b) in c.plan_ord.iter().enumerate() {
            let li = c.plan_first[c.mblock_of[b.index()] as usize];
            if li == NONE {
                continue;
            }
            c.emit_seq.push(li);
            let mut j = li as usize + 1;
            while j < c.mblocks.len() && c.mblocks[j].id >= norder {
                let mb = &c.mblocks[j];
                let far_forward = mb.end > mb.start
                    && matches!(c.insts[mb.end as usize - 1], MInst::Jump { target } if target < norder && c.plan_epos[target as usize] != u32::MAX && c.plan_epos[target as usize] != k as u32 + 1 && exits(b, c.order[target as usize]));
                if far_forward && !f.blocks[b.index()].cold {
                    c.plan_deferred.push(j as u32);
                } else {
                    c.emit_seq.push(j as u32);
                }
                j += 1;
            }
        }
        c.emit_seq.extend_from_slice(&c.plan_deferred);
        debug_assert_eq!(c.emit_seq.len(), c.mblocks.len());
        debug_assert_eq!(c.emit_seq.first(), Some(&0));
    }

    /// Materializes the lowering's own loop-invariant constants just
    /// before the terminator of their preheader's main machine block.
    fn insert_late_consts(&mut self) {
        let c = &mut *self.c;
        if c.late_consts.is_empty() {
            return;
        }
        let consts = std::mem::take(&mut c.late_consts);
        let old = std::mem::take(&mut c.insts);
        let mut out = Vec::with_capacity(old.len() + consts.len());
        // The constants have the source location of the terminator they
        // go before.
        let old_locs = std::mem::take(&mut c.inst_locs);
        let dbg = !old_locs.is_empty() && old_locs.len() == old.len();
        let mut locs = Vec::with_capacity(if dbg { old.len() + consts.len() } else { 0 });
        for mb in c.mblocks.iter_mut() {
            let start = out.len() as u32;
            let (s, e) = (mb.start as usize, mb.end as usize);
            let here = consts.iter().filter(|(p, _)| c.mblock_of[*p as usize] == mb.id);
            if e > s && here.clone().next().is_some() {
                out.extend_from_slice(&old[s..e - 1]);
                out.extend(here.map(|&(_, mi)| mi));
                out.push(old[e - 1]);
                if dbg {
                    locs.extend_from_slice(&old_locs[s..e - 1]);
                    locs.resize(out.len(), old_locs[e - 1]);
                }
            } else {
                out.extend_from_slice(&old[s..e]);
                if dbg {
                    locs.extend_from_slice(&old_locs[s..e]);
                }
            }
            mb.start = start;
            mb.end = out.len() as u32;
        }
        c.insts = out;
        c.inst_locs = locs;
        c.late_consts = consts;
        c.late_consts.clear();
    }

    /// Integer comparisons act independently on each lane. A chain ending
    /// only in low-half extracts does not need the upper half of its inputs.
    /// Every other vector use is conservatively treated as reading all lanes.
    fn find_high_vector_uses(&mut self) {
        let f = self.f;
        self.c.high_vector.clear();
        self.c.high_vector.resize(f.values.len(), false);
        let mut work = Vec::new();
        let mark = |v: Value, high: &mut Vec<bool>, work: &mut Vec<Value>| {
            let v = f.resolve(v);
            if f.value_type(v) == Type::V128 && !high[v.index()] {
                high[v.index()] = true;
                work.push(v);
            }
        };
        for (_, i) in f.layout_insts() {
            match f.inst(i) {
                InstData::VIcmp { .. } => {},
                InstData::ExtractLane { shape, lane, .. } if (*lane as u32 + 1) * shape.lane_bits() <= 64 => {},
                _ => f.for_each_arg(i, |v| mark(v, &mut self.c.high_vector, &mut work)),
            }
        }
        while let Some(v) = work.pop() {
            if let Some(&InstData::VIcmp { args, .. }) = f.value_inst_data(v) {
                for a in args { mark(a, &mut self.c.high_vector, &mut work); }
            }
        }
    }

    /// Finds non-volatile narrow integer loads (`i8`, `i16`, `i32`) whose every
    /// use across the function is a `Sext` of the same width class (either all
    /// to `i64`, or all to `<= 32` bits). Marks the load to emit a sign-extending
    /// load (`ldrsb`/`ldrsh`/`ldrsw`) and aliases each `Sext` to the load result.
    fn find_sext_loads(&mut self) {
        let f = self.f;
        let nv = f.values.len();
        // 0 = not candidate, 1 = candidate (no sext yet), 2 = <=32b sext only,
        // 3 = 64b sext only, 4 = disqualified.
        let mut cand = vec![0u8; nv];
        let mut any = false;
        for &b in &self.c.order {
            for &inst in f.block_insts(b) {
                if let InstData::Load { ty: Type::I8 | Type::I16 | Type::I32, flags, .. } = *f.inst(inst)
                    && !flags.contains(MemFlags::VOLATILE)
                {
                    let r = f.first_result(inst);
                    if self.c.uses[r.index()] > 0 && self.c.alias[r.index()] == NONE {
                        cand[r.index()] = 1;
                        any = true;
                    }
                }
            }
        }
        if !any {
            return;
        }
        for &a in &self.c.alias {
            if a != NONE && cand[a as usize] != 0 {
                cand[a as usize] = 4;
            }
        }
        for &b in &self.c.order {
            let insts = f.block_insts(b);
            for &inst in insts {
                match *f.inst(inst) {
                    InstData::Unary { op: UnaryOp::Sext, ty, arg } => {
                        let ra = f.resolve(arg);
                        let st = cand[ra.index()];
                        if st != 0 && st != 4 {
                            let cls = if ty == Type::I64 { 3 } else { 2 };
                            if st == 1 {
                                cand[ra.index()] = cls;
                            } else if st != cls {
                                cand[ra.index()] = 4;
                            }
                        }
                    }
                    _ => {
                        f.for_each_arg(inst, |v| {
                            let rv = f.resolve(v);
                            if cand[rv.index()] != 0 {
                                cand[rv.index()] = 4;
                            }
                        });
                    }
                }
            }
            if let Some(&t) = insts.last() {
                f.for_each_dest(t, |bc| {
                    for &a in f.list(bc.args) {
                        let rv = f.resolve(a);
                        if cand[rv.index()] != 0 {
                            cand[rv.index()] = 4;
                        }
                    }
                });
            }
        }
        let mut promoted = false;
        for &b in &self.c.order {
            for &inst in f.block_insts(b) {
                if let InstData::Load { ty, .. } = *f.inst(inst) {
                    let r = f.first_result(inst);
                    let lop = match (ty, cand[r.index()]) {
                        (Type::I8, 2) => Some(LoadOp::S8W),
                        (Type::I8, 3) => Some(LoadOp::S8X),
                        (Type::I16, 2) => Some(LoadOp::S16W),
                        (Type::I16, 3) => Some(LoadOp::S16X),
                        (Type::I32, 3) => Some(LoadOp::S32),
                        _ => None,
                    };
                    if let Some(lop) = lop {
                        self.c.sext_load[inst.index()] = Some(lop);
                        promoted = true;
                    }
                }
            }
        }
        if !promoted {
            return;
        }
        for &b in &self.c.order {
            for &inst in f.block_insts(b) {
                if let InstData::Unary { op: UnaryOp::Sext, arg, .. } = *f.inst(inst) {
                    let ra = f.resolve(arg);
                    if matches!(cand[ra.index()], 2 | 3) {
                        let r = f.first_result(inst);
                        self.c.alias[r.index()] = ra.0;
                    }
                }
            }
        }
    }

    /// Follows zero-cost `UnaryOp::NonNull` identity aliases to the underlying value.
    #[inline]
    pub(super) fn strip_nonnull(&self, mut v: Value) -> Value {
        loop {
            v = self.f.resolve(v);
            if let Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) = self.f.value_inst_data(v) {
                v = arg;
            } else {
                return v;
            }
        }
    }

    /// Decomposes a 64-bit `Iadd`/`Isub` of a register and an `imm12` constant
    /// into `(resolved_base, is_add, magnitude)`.
    pub(super) fn sink_addsub_parts(&self, op: BinaryOp, args: [Value; 2]) -> Option<(Value, bool, u64)> {
        let (base, cval, is_add) = match op {
            BinaryOp::Iadd => {
                if self.iconst(args[1]).is_some() && self.iconst(args[0]).is_none() {
                    (args[0], args[1], true)
                } else if self.iconst(args[0]).is_some() && self.iconst(args[1]).is_none() {
                    (args[1], args[0], true)
                } else {
                    return None;
                }
            }
            BinaryOp::Isub if self.iconst(args[1]).is_some() && self.iconst(args[0]).is_none() => {
                (args[0], args[1], false)
            }
            _ => return None,
        };
        let cv = self.iconst(cval)? as i64;
        let (pos, mag) = if cv >= 0 { (is_add, cv as u64) } else { (!is_add, cv.unsigned_abs()) };
        imm12(mag)?;
        Some((self.f.resolve(base), pos, mag))
    }

    /// Sinks `SymbolAddr` and `Iadd`/`Isub(base, imm12)` defined in non-cold
    /// blocks whose uses are all inside cold blocks (including blocks calling
    /// `cold`/`noreturn` functions such as `RawVec::grow_one` or trapping), or
    /// single-use non-loop `Iadd`/`Isub` across a loop into a different non-loop
    /// block, so they do not occupy callee-saved registers across hot loops.
    fn plan_sink_cold(&mut self, entry: Block) {
        let f = self.f;
        let nb = f.blocks.len();
        let mut is_cold = vec![false; nb];
        let mut has_cold = false;
        for &b in &self.c.order {
            if b == entry {
                continue;
            }
            let cold = f.blocks[b.index()].cold
                || f.block_insts(b).iter().any(|&i| match *f.inst(i) {
                    InstData::Call { callee, .. } => {
                        if let Some(lc) = forge_codegen::legalize::func_id_libcall(callee) {
                            lc.noreturn()
                        } else {
                            let d = self.decls.func(callee);
                            d.cold || d.noreturn
                        }
                    }
                    InstData::Trap { .. } => true,
                    _ => false,
                });
            if cold {
                is_cold[b.index()] = true;
                has_cold = true;
            }
        }
        let has_loops = !self.c.loop_of.is_empty();
        if !has_cold && !has_loops {
            return;
        }
        let nv = f.values.len();
        let mut cold_inst_uses = vec![0u32; nv];
        let mut call_arg_uses = vec![0u32; nv];
        let mut non_cold_uses = vec![0u32; nv];
        let mut edge_uses = vec![0u32; nv];
        let mut sole_use_block = vec![NONE; nv];
        let mut aliased_target = vec![false; nv];
        for (vi, &a) in self.c.alias.iter().enumerate() {
            if a != NONE
                && !matches!(f.value_inst_data(Value(vi as u32)), Some(InstData::Unary { op: UnaryOp::NonNull, .. }))
            {
                aliased_target[a as usize] = true;
            }
        }
        for &b in &self.c.order {
            let cold = is_cold[b.index()];
            let insts = f.block_insts(b);
            for &inst in insts {
                // `NonNull` is a zero-cost identity alias: attribute real uses
                // through `strip_nonnull` directly to the underlying value.
                if matches!(*f.inst(inst), InstData::Unary { op: UnaryOp::NonNull, .. }) {
                    continue;
                }
                if !cold {
                    match *f.inst(inst) {
                        InstData::Call { args, .. } | InstData::CallIndirect { args, .. } => {
                            for &v in f.list(args) {
                                call_arg_uses[self.strip_nonnull(v).index()] += 1;
                            }
                        }
                        _ => {}
                    }
                }
                f.for_each_arg(inst, |v| {
                    let rv = self.strip_nonnull(v);
                    if cold {
                        cold_inst_uses[rv.index()] += 1;
                    } else {
                        non_cold_uses[rv.index()] += 1;
                    }
                    let slot = &mut sole_use_block[rv.index()];
                    if *slot == NONE {
                        *slot = b.0;
                    } else if *slot != b.0 {
                        *slot = NONE - 1;
                    }
                });
            }
            if let Some(&t) = insts.last() {
                f.for_each_dest(t, |bc| {
                    for &a in f.list(bc.args) {
                        let rv = self.strip_nonnull(a);
                        edge_uses[rv.index()] += 1;
                    }
                });
            }
        }
        for k in 0..self.c.order.len() {
            let b = self.c.order[k];
            if is_cold[b.index()] {
                continue;
            }
            let def_loop = self.c.loop_of.get(b.index()).copied().unwrap_or(NONE);
            for &inst in f.block_insts(b) {
                if self.c.hoist_to[inst.index()] != NONE {
                    continue;
                }
                match *f.inst(inst) {
                    InstData::SymbolAddr { sym, offset } => {
                        let r = f.first_result(inst);
                        let u = cold_inst_uses[r.index()] + non_cold_uses[r.index()];
                        if u == 0
                            || u > 4
                            || cold_inst_uses[r.index()] != u
                            || edge_uses[r.index()] != 0
                            || aliased_target[r.index()]
                            || self.c.alias[r.index()] != NONE
                        {
                            continue;
                        }
                        if matches!(sym, Symbol::Data(id) if self.decls.data(id).kind == DataKind::ThreadLocal) {
                            continue;
                        }
                        if self.platform == Platform::Windows && !(-(1 << 20)..(1 << 20)).contains(&(offset as i64)) {
                            continue;
                        }
                        self.c.sink_cold[inst.index()] = true;
                    }
                    InstData::Binary { op: op @ (BinaryOp::Iadd | BinaryOp::Isub), args } => {
                        let r = f.first_result(inst);
                        let u = cold_inst_uses[r.index()] + non_cold_uses[r.index()];
                        if self.ty(r) != Type::I64
                            || u == 0
                            || u > 8
                            || edge_uses[r.index()] != 0
                            || aliased_target[r.index()]
                            || self.c.alias[r.index()] != NONE
                        {
                            continue;
                        }
                        // Sink if every use is in a cold block, or (in a function with
                        // loops, defined outside a loop) at <= 2 call-argument sites
                        // where `add x_arg, x_base, #imm12` avoids occupying a
                        // callee-saved register across the loop.
                        let all_cold = cold_inst_uses[r.index()] == u;
                        let loop_cold_call_arg = !all_cold
                            && has_loops
                            && def_loop == NONE
                            && call_arg_uses[r.index()] <= 2
                            && cold_inst_uses[r.index()] + call_arg_uses[r.index()] == u
                            && sole_use_block[r.index()] != b.0;
                        let post_loop_single = !all_cold
                            && !loop_cold_call_arg
                            && has_loops
                            && u == 1
                            && def_loop == NONE
                            && sole_use_block[r.index()] < nb as u32
                            && sole_use_block[r.index()] != b.0
                            && self.c.loop_of.get(sole_use_block[r.index()] as usize).copied().unwrap_or(NONE) == NONE;
                        if !all_cold && !loop_cold_call_arg && !post_loop_single {
                            continue;
                        }
                        let Some((base, _, _)) = self.sink_addsub_parts(op, args) else { continue };
                        let base_root = self.strip_nonnull(base);
                        let base_hot = matches!(f.value_def(base_root), ValueDef::Param(pb, _) if pb == entry)
                            || non_cold_uses[base_root.index()] >= 2;
                        if !base_hot || f.value_inst(base_root).is_some_and(|bd| self.c.sink_cold[bd.index()]) {
                            continue;
                        }
                        let cval = if f.resolve(args[0]) == base { args[1] } else { args[0] };
                        self.c.sink_cold[inst.index()] = true;
                        let cu = &mut self.c.uses[f.resolve(cval).index()];
                        *cu = cu.saturating_sub(1);
                    }
                    _ => {}
                }
            }
        }
    }

    /// Loop-invariant constant hoisting (forge-opt leaves constants in
    /// place): every constant defined inside a loop is materialized at the
    /// end of the preheader (the immediate dominator of the header) of the
    /// outermost enclosing loop without calls; constants of loops with
    /// calls stay in place (`FORGE_HOIST_OUTERMOST=1`: always the outermost
    /// loop, the old rule). Under register pressure the allocator
    /// rematerializes spilled constants at their uses.
    fn plan_constant_hoisting(&mut self) {
        let f = self.f;
        // Any back edge in layout order? (cheap filter)
        let has_loop = self.c.order.iter().any(|&b| {
            let p = self.c.mblock_of[b.index()];
            f.successors(b).iter().any(|s| self.c.mblock_of[s.index()] <= p)
        });
        if !has_loop {
            return;
        }
        let old_cfg = std::mem::take(&mut self.c.cfg);
        let cfg = forge_ir::analysis::Cfg::compute_in(f, old_cfg);
        let old_dt = std::mem::take(&mut self.c.dt);
        let dt = forge_ir::analysis::DomTree::compute_in(f, &cfg, old_dt);
        let li = forge_ir::analysis::LoopInfo::compute(f, &cfg, &dt);
        self.c.cfg = cfg;
        self.c.cfg_valid = true;
        if li.loops.is_empty() {
            self.c.dt = dt;
            self.c.li = Some(li);
            return;
        }
        self.c.loop_of.extend(li.block_loop.iter().map(|l| l.unwrap_or(NONE)));
        self.c.loop_parent.extend(li.loops.iter().map(|l| l.parent.unwrap_or(NONE)));
        if !f.pgo_block_counts.is_empty() {
            self.c.loop_pgo.extend(li.loops.iter().map(|l| f.pgo_block_counts.get(l.header.index()).copied().unwrap_or(0)));
            // A latch may branch elsewhere, so summing latch executions is
            // an upper bound on the number of backedges actually taken.
            let count = |b: Block| {
                f.pgo_block_counts.get(b.index()).copied().filter(|&n| {
                    n != u64::MAX && f.blocks[b.index()].pgo_trust == forge_ir::PgoTrust::Exact
                })
            };
            self.c.few_backedges.extend(li.loops.iter().map(|lp| {
                let Some(visits) = count(lp.header) else { return false };
                let bound = self.c.cfg.preds(lp.header).iter().copied()
                    .filter(|&b| dt.dominates(lp.header, b))
                    .try_fold(0u64, |sum, b| sum.checked_add(count(b)?));
                bound.is_some_and(|n| n < visits.div_ceil(2))
            }));
        }
        // Loops containing a call: a constant hoisted above one lives across
        // the call (callee-saved register or rematerialized in the loop).
        const MAX_HOISTED_SYMS: u8 = 2;
        const MAX_SYM_LOOP_BLOCKS: usize = 16;
        const MAX_SYM_LOOP_INSTS: usize = 64;

        let block_has_call: Vec<bool> = f
            .blocks
            .iter()
            .map(|blk| {
                !blk.cold
                    && blk.insts.iter().any(|&i| match f.inst(i) {
                        InstData::Call { callee, .. } => {
                            if let Some(lc) = forge_codegen::legalize::func_id_libcall(*callee) {
                                !lc.noreturn()
                            } else {
                                let d = self.decls.func(*callee);
                                // These declarations lower to inline instructions.
                                // They leave the caller-saved registers available.
                                !d.cold
                                    && !d.noreturn
                                    && !d.name.starts_with(crate::A64_INTRINSIC_PREFIX)
                                    && !d.name.starts_with("__forge_is_constant")
                            }
                        }
                        InstData::CallIndirect { .. } => true,
                        InstData::MemOp { args, .. } => {
                            f.value_inst_data(args[2]).is_none_or(|d| !matches!(d, InstData::Iconst { .. }))
                        }
                        _ => false,
                    })
            })
            .collect();
        let mut has_call = std::mem::take(&mut self.c.hoist_has_call);
        has_call.clear();
        has_call.extend(li.loops.iter().map(|lp| lp.blocks.iter().any(|&b| block_has_call[b.index()])));
        self.c.loop_has_call.extend(has_call.iter().copied());
        let loop_small_enough: Vec<bool> = li
            .loops
            .iter()
            .map(|lp| {
                lp.blocks.len() <= MAX_SYM_LOOP_BLOCKS
                    && lp
                        .blocks
                        .iter()
                        .filter(|&&b| !f.blocks[b.index()].cold)
                        .map(|&b| f.block_insts(b).len())
                        .sum::<usize>()
                        <= MAX_SYM_LOOP_INSTS
            })
            .collect();
        let mut on_call_free_cycle = vec![false; f.blocks.len()];
        if f.opt_size == forge_ir::OptSize::None {
            let mut in_lp = vec![false; f.blocks.len()];
            let mut fwd = vec![false; f.blocks.len()];
            let mut bwd = vec![false; f.blocks.len()];
            let mut work: Vec<Block> = Vec::new();
            for (li_idx, lp) in li.loops.iter().enumerate() {
                if !has_call[li_idx] || !loop_small_enough[li_idx] {
                    continue;
                }
                let h = lp.header;
                if f.blocks[h.index()].cold || block_has_call[h.index()] {
                    continue;
                }
                for &b in &lp.blocks {
                    in_lp[b.index()] = true;
                }
                fwd[h.index()] = true;
                work.push(h);
                while let Some(u) = work.pop() {
                    for &s in self.c.cfg.succs(u) {
                        let si = s.index();
                        if in_lp[si] && !fwd[si] && !f.blocks[si].cold && !block_has_call[si] {
                            fwd[si] = true;
                            work.push(s);
                        }
                    }
                }
                for &p in self.c.cfg.preds(h) {
                    let pi = p.index();
                    if in_lp[pi] && !bwd[pi] && !f.blocks[pi].cold && !block_has_call[pi] {
                        bwd[pi] = true;
                        work.push(p);
                    }
                }
                while let Some(u) = work.pop() {
                    for &p in self.c.cfg.preds(u) {
                        let pi = p.index();
                        if in_lp[pi] && !bwd[pi] && !f.blocks[pi].cold && !block_has_call[pi] {
                            bwd[pi] = true;
                            work.push(p);
                        }
                    }
                }
                for &b in &lp.blocks {
                    let bi = b.index();
                    if fwd[bi] && bwd[bi] {
                        on_call_free_cycle[bi] = true;
                    }
                    in_lp[bi] = false;
                    fwd[bi] = false;
                    bwd[bi] = false;
                }
            }
        }
        // (Per function: the environment is read once.)
        static CALL_AWARE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let call_aware = *CALL_AWARE.get_or_init(|| std::env::var_os("FORGE_HOIST_OUTERMOST").is_none());
        let mut edge_uses = std::mem::take(&mut self.c.hoist_edge_uses);
        edge_uses.clear();
        edge_uses.resize(f.values.len(), 0);
        for &b in &self.c.order {
            if let Some(t) = f.terminator(b) {
                f.for_each_dest(t, |bc| {
                    for &a in f.list(bc.args) {
                        edge_uses[f.resolve(a).index()] += 1;
                    }
                });
            }
        }
        let mut hoisted_syms = vec![0u8; li.loops.len()];
        for &b in &self.c.order {
            let Some(l0) = li.block_loop[b.index()] else { continue };
            // Outermost enclosing loop (ignoring call presence): used for
            // expensive constants (multi-insn / literal-pool 64-bit ints,
            // non-imm8 floats, vectors) and `StackAddr`, which regalloc still
            // rematerializes under pressure without spilling.
            let mut outer_l = l0;
            while let Some(p) = li.loops[outer_l as usize].parent {
                outer_l = p;
            }
            let outer_pre = dt.idom(li.loops[outer_l as usize].header).filter(|pre| self.c.reachable[pre.index()]);
            // Outermost enclosing call-free loop: used for cheap 1-insn constants.
            let call_free_pre = if call_aware && has_call[l0 as usize] {
                None
            } else {
                let mut l = l0;
                while let Some(p) = li.loops[l as usize].parent {
                    if call_aware && has_call[p as usize] {
                        break;
                    }
                    l = p;
                }
                dt.idom(li.loops[l as usize].header).filter(|pre| self.c.reachable[pre.index()])
            };
            if let Some(pre) = call_free_pre {
                self.c.block_hoist[b.index()] = pre.0;
            }
            // In a large, branching loop a side path can be skipped on
            // every trip. Pulling its single-use immediates to the preheader
            // still executes all those moves and keeps the registers live
            // along the common path. Leave cheap values on that side path.
            let header = li.loops[l0 as usize].header;
            let conditional = call_free_pre.is_some()
                && !loop_small_enough[l0 as usize]
                && b != header
                && f.pgo_block_counts.is_empty()
                && self.c.cfg.preds(header).iter().any(|&p| dt.dominates(header, p) && !dt.dominates(b, p));
            let b_cold = f.blocks[b.index()].cold;
            let sym_pre = if let Some(pre) = call_free_pre {
                loop_small_enough[l0 as usize].then_some(pre)
            } else if on_call_free_cycle[b.index()] {
                dt.idom(li.loops[l0 as usize].header).filter(|pre| self.c.reachable[pre.index()])
            } else {
                None
            };
            for &inst in f.block_insts(b) {
                let d = f.inst(inst);
                if let InstData::SymbolAddr { sym, .. } = *d {
                    // Skip GOT-indirect symbols so register pressure does not
                    // spill a GOT load across the loop.
                    if !b_cold
                        && let Some(pre) = sym_pre
                        && hoisted_syms[l0 as usize] < MAX_HOISTED_SYMS
                        && matches!(self.symbol_target(sym), Ok((_, false)))
                    {
                        let r = f.first_result(inst);
                        // Hoist only when used in `b` itself (a non-cold loop block),
                        // leaving cold-only symbols for `plan_sink_cold`.
                        let used_in_b = f.block_insts(b).iter().any(|&ui| {
                            let mut hit = false;
                            f.for_each_arg(ui, |v| hit |= f.resolve(v) == r);
                            hit
                        });
                        if used_in_b {
                            self.c.hoist_to[inst.index()] = pre.0;
                            self.c.hoisted[pre.index()].push(inst);
                            hoisted_syms[l0 as usize] += 1;
                        }
                    }
                    continue;
                }
                let is_const = matches!(d, InstData::Iconst { .. } | InstData::Fconst { .. } | InstData::Vconst { .. })
                    || Self::is_const_splat(f, d);
                let is_stack_addr = matches!(d, InstData::StackAddr { .. });
                if !is_const && !is_stack_addr {
                    continue;
                }
                let r = f.first_result(inst);
                if conditional && self.c.uses[r.index()] == 1 && self.is_cheap_const(r) {
                    continue;
                }
                // A large loop may exit at its first header test. Materializing
                // floating-point literals (including multi-instruction bit
                // patterns) before that test costs work even on zero trips.
                // Prefer the defining block if it runs less often than the
                // hoist destination. Without counts, limit this to skippable
                // single-use values in large, branching loops.
                if matches!(d, InstData::Fconst { .. })
                    && b != header
                    && f.opt_size == forge_ir::OptSize::None
                    && !has_call[l0 as usize]
                    && !loop_small_enough[l0 as usize]
                    && self.c.uses[r.index()] == 1
                    && let Some(pre) = call_free_pre
                {
                    let counts = &f.pgo_block_counts;
                    let keep_local = if counts.is_empty() {
                        conditional
                    } else {
                        f.blocks[b.index()].pgo_trust == forge_ir::PgoTrust::Exact
                            && f.blocks[pre.index()].pgo_trust == forge_ir::PgoTrust::Exact
                            && counts.get(b.index()).zip(counts.get(pre.index())).is_some_and(|(uses, entries)| *entries != u64::MAX && uses < entries)
                    };
                    if keep_local {
                        continue;
                    }
                }
                // Only truly expensive constants (literal-pool 64-bit ints with
                // `const_cost >= 3`, or non-zero vector constants) are worth
                // hoisting across hot calls into callee-saved registers. Cheap
                // 1-2 insn constants and 1-insn `StackAddr` (`add rd, sp, #imm`)
                // hoist out of all loops without hot calls (ignoring cold blocks
                // and cold/noreturn calls).
                let expensive_across_call = match *d {
                    InstData::Iconst { ty, .. } => {
                        self.iconst(r).is_some_and(|c| const_cost(c, size_of(ty)) >= 3)
                    }
                    InstData::Vconst { bits } => bits != [0, 0],
                    _ => false,
                };
                let pre = if expensive_across_call {
                    outer_pre
                } else {
                    if is_const
                        && edge_uses[r.index()] != 0
                        && edge_uses[r.index()] == self.c.uses[r.index()]
                        && self.is_cheap_const(r)
                    {
                        continue;
                    }
                    call_free_pre
                };
                if let Some(pre) = pre {
                    self.c.hoist_to[inst.index()] = pre.0;
                    self.c.hoisted[pre.index()].push(inst);
                }
            }
        }
        self.c.hoist_has_call = has_call;
        self.c.hoist_edge_uses = edge_uses;
        self.c.dt = dt;
        self.c.li = Some(li);
    }

    /// Wide single-instruction numeric constants used many times across
    /// blocks are rematerialized at every use by `reg`, though a wide
    /// address base is often cheaper in one long-lived register (the
    /// allocator can still rematerialize it under pressure). Share the most
    /// reused such constants from the entry block. Other cheap constants
    /// stay on the existing per-use path.
    fn plan_shared_consts(&mut self) {
        const MIN_MATERIALIZATIONS: u32 = 4;
        const MAX_SHARED: usize = 2;
        struct Stat {
            materializations: u32,
            first_block: Block,
            multi_block: bool,
            hoisted: bool,
        }
        let f = self.f;
        let mut stats = FxHashMap::default();
        for &b in &self.c.order {
            if f.blocks[b.index()].cold {
                continue;
            }
            for &inst in f.block_insts(b) {
                let InstData::Iconst { ty: Type::I64, imm } = *f.inst(inst) else { continue };
                let bits = imm as u64;
                if imm <= i64::from(i32::MAX) || const_cost(bits, Size::X) != 1 {
                    continue;
                }
                let uses = self.c.uses[f.first_result(inst).index()];
                if uses == 0 {
                    continue;
                }
                let s = stats.entry(bits).or_insert(Stat {
                    materializations: 0,
                    first_block: b,
                    multi_block: false,
                    hoisted: false,
                });
                s.materializations = s.materializations.saturating_add(uses);
                s.multi_block |= s.first_block != b;
                s.hoisted |= self.c.hoist_to[inst.index()] != NONE;
            }
        }
        // The operand walk only establishes cross-block use. It cannot
        // increase the materialization count computed from SSA uses.
        stats.retain(|_, s| s.materializations >= MIN_MATERIALIZATIONS && !s.hoisted);
        if stats.is_empty() {
            return;
        }
        if stats.values().any(|s| !s.multi_block) {
            for &b in &self.c.order {
                if f.blocks[b.index()].cold {
                    continue;
                }
                for &inst in f.block_insts(b) {
                    f.for_each_arg(inst, |v| {
                        let v = f.resolve(v);
                        if self.ty(v) != Type::I64 {
                            return;
                        }
                        let Some(bits) = self.iconst(v) else { return };
                        if let Some(s) = stats.get_mut(&bits) {
                            s.multi_block |= s.first_block != b;
                        }
                    });
                }
            }
        }
        let mut scored: SmallVec<[(u32, u64); 8]> = stats
            .into_iter()
            .filter(|(_, s)| s.multi_block)
            .map(|(bits, s)| (s.materializations, bits))
            .collect();
        if scored.is_empty() {
            return;
        }
        scored.sort_unstable_by(|a, b| b.cmp(a));
        for &(_, bits) in scored.iter().take(MAX_SHARED) {
            let reg = self.new_int();
            self.c.shared_consts.push(SharedConst { bits, reg });
        }
        // Shared iconsts are not separately defined by lower_inst. Their
        // canonical vregs must therefore name the entry definition even
        // when a narrower alias (e.g. trunc.i32) bypasses shared_const_reg
        // and cannot be rematerialized at its use inside a call-free loop.
        // Include cold blocks because lower_inst skips matching constants there too.
        for &b in &self.c.order {
            for &inst in f.block_insts(b) {
                let InstData::Iconst { ty: Type::I64, imm } = *f.inst(inst) else {
                    continue;
                };
                if let Some(reg) = self.shared_const(imm as u64) {
                    let v = f.first_result(inst);
                    self.c.vreg_of[v.index()] = reg.as_vreg().unwrap().0;
                }
            }
        }
    }

    #[inline]
    fn shared_const(&self, bits: u64) -> Option<Reg> {
        self.c.shared_consts.iter().find(|s| s.bits == bits).map(|s| s.reg)
    }

    /// A shared wide base plus the encodable displacement from it to `off`.
    /// This also covers constants folded as `base + field` by the optimizer.
    fn shared_base_off(&self, off: i64, size: u32) -> Option<(Reg, i64)> {
        if self.c.shared_consts.is_empty() {
            return None;
        }
        let size = i64::from(size);
        let mut best: Option<(Reg, i64)> = None;
        for s in &self.c.shared_consts {
            let delta = off.wrapping_sub(s.bits as i64);
            let encodable = delta == 0
                || (delta >= 0 && delta % size == 0 && delta / size < 4096)
                || (-256..256).contains(&delta);
            if encodable && best.is_none_or(|(_, d)| delta.unsigned_abs() < d.unsigned_abs()) {
                best = Some((s.reg, delta));
            }
        }
        best
    }

    #[inline]
    fn shared_const_reg(&self, v: Value) -> Option<Reg> {
        if self.c.shared_consts.is_empty() {
            return None;
        }
        let v = self.f.resolve(v);
        if self.ty(v) != Type::I64 {
            return None;
        }
        let bits = self.iconst(v)?;
        self.shared_const(bits)
    }

    /// Is the current block outside every loop that does not contain
    /// `def_block` (see `is_cheap_const`)?
    #[inline]
    fn remat_here(&self, def_block: u32) -> bool {
        if def_block == self.cur_block {
            return true;
        }
        let Some(&l) = self.c.loop_of.get(self.cur_block as usize) else { return true };
        if l == NONE || self.c.loop_has_call[l as usize] {
            return true;
        }
        let mut d = self.c.loop_of.get(def_block as usize).copied().unwrap_or(NONE);
        while d != NONE {
            if d == l {
                return true;
            }
            d = self.c.loop_parent[d as usize];
        }
        false
    }

    #[inline]
    fn is_hoisted(&self, v: Value) -> bool {
        self.f.value_inst(v).is_some_and(|d| self.c.hoist_to[d.index()] != NONE)
    }

    // ------------------------------------------------------------ helpers

    #[inline]
    fn emit(&mut self, i: MInst) {
        if !self.fp16 {
            match i {
                MInst::FpuRR { op: FpuOp1::Neg | FpuOp1::Abs, sz: FSize::H, rd, rn } => {
                    let op = if matches!(i, MInst::FpuRR { op: FpuOp1::Neg, .. }) { AluOp::Eor } else { AluOp::And };
                    let t = self.new_int();
                    let u = self.new_int();
                    self.emit(MInst::MovFromFpu { sz: FSize::S, rd: t, rn });
                    self.emit(MInst::AluRRImmLogic { op, sz: Size::W, rd: u, rn: t, bits: logical_imm(if op == AluOp::Eor { 0x8000 } else { 0x7fff }, 32).unwrap() });
                    self.emit(MInst::MovToFpu { sz: FSize::S, rd, rn: u });
                    return;
                }
                MInst::FpuRR { op, sz: FSize::H, rd, rn } if !matches!(op, FpuOp1::Cvt | FpuOp1::CvtTo(_)) => {
                    let rn = self.promote_half(rn);
                    let t = self.new_vreg(RegClass::Float);
                    self.emit(MInst::FpuRR { op, sz: FSize::S, rd: t, rn });
                    self.emit(MInst::FpuRR { op: FpuOp1::CvtTo(FSize::H), sz: FSize::S, rd, rn: t });
                    return;
                }
                MInst::FpuRRR { op, sz: FSize::H, rd, rn, rm } => {
                    let rn = self.promote_half(rn);
                    let rm = self.promote_half(rm);
                    let t = self.new_vreg(RegClass::Float);
                    self.emit(MInst::FpuRRR { op, sz: FSize::S, rd: t, rn, rm });
                    self.emit(MInst::FpuRR { op: FpuOp1::CvtTo(FSize::H), sz: FSize::S, rd, rn: t });
                    return;
                }
                MInst::FpuCmp { sz: FSize::H, rn, rm } => {
                    let rn = self.promote_half(rn);
                    let rm = self.promote_half(rm);
                    self.emit(MInst::FpuCmp { sz: FSize::S, rn, rm });
                    return;
                }
                MInst::FpuCCmp { sz: FSize::H, rn, rm, nzcv, cond } => {
                    let rn = self.promote_half(rn);
                    let rm = self.promote_half(rm);
                    self.emit(MInst::FpuCCmp { sz: FSize::S, rn, rm, nzcv, cond });
                    return;
                }
                MInst::FpuCsel { sz: FSize::H, cond, rd, rn, rm } => {
                    self.emit(MInst::FpuCsel { sz: FSize::S, cond, rd, rn, rm }); return;
                }
                MInst::MovToFpu { sz: FSize::H, rd, rn } => {
                    self.emit(MInst::MovToFpu { sz: FSize::S, rd, rn }); return;
                }
                MInst::MovFromFpu { sz: FSize::H, rd, rn } => {
                    let t = self.new_int();
                    self.emit(MInst::MovFromFpu { sz: FSize::S, rd: t, rn });
                    self.emit(MInst::AluRRImmLogic { op: AluOp::And, sz: Size::W, rd, rn: t, bits: logical_imm(0xffff, 32).unwrap() }); return;
                }
                MInst::FpuToInt { signed, isz, fsz: FSize::H, rd, rn } => {
                    let rn = self.promote_half(rn);
                    self.emit(MInst::FpuToInt { signed, isz, fsz: FSize::S, rd, rn }); return;
                }
                MInst::IntToFpu { signed, isz, fsz: FSize::H, rd, rn } => {
                    // f64 exactly represents every integer near a half rounding boundary.
                    let t = self.new_vreg(RegClass::Float);
                    self.emit(MInst::IntToFpu { signed, isz, fsz: FSize::D, rd: t, rn });
                    self.emit(MInst::FpuRR { op: FpuOp1::CvtTo(FSize::H), sz: FSize::D, rd, rn: t }); return;
                }
                MInst::FCopysign { sz: FSize::H, rd, rn, rm } => {
                    let a = self.new_int(); let b = self.new_int();
                    let am = self.new_int(); let bm = self.new_int(); let joined = self.new_int();
                    self.emit(MInst::MovFromFpu { sz: FSize::S, rd: a, rn });
                    self.emit(MInst::MovFromFpu { sz: FSize::S, rd: b, rn: rm });
                    self.emit(MInst::AluRRImmLogic { op: AluOp::And, sz: Size::W, rd: am, rn: a, bits: logical_imm(0x7fff, 32).unwrap() });
                    self.emit(MInst::AluRRImmLogic { op: AluOp::And, sz: Size::W, rd: bm, rn: b, bits: logical_imm(0x8000, 32).unwrap() });
                    self.emit(MInst::AluRRR { op: AluOp::Orr, sz: Size::W, rd: joined, rn: am, rm: bm });
                    self.emit(MInst::MovToFpu { sz: FSize::S, rd, rn: joined }); return;
                }
                _ => {}
            }
        }
        self.c.cur.push(i);
    }

    fn promote_half(&mut self, rn: Reg) -> Reg {
        let rd = self.new_vreg(RegClass::Float);
        self.emit(MInst::FpuRR { op: FpuOp1::CvtTo(FSize::S), sz: FSize::H, rd, rn });
        rd
    }

    fn new_vreg(&mut self, class: RegClass) -> Reg {
        let v = VReg(self.c.vreg_class.len() as u32);
        self.c.vreg_class.push(class);
        Reg::vreg(v)
    }
    #[inline]
    fn new_int(&mut self) -> Reg {
        self.new_vreg(RegClass::Int)
    }

    #[inline]
    fn ty(&self, v: Value) -> Type {
        self.f.value_type(v)
    }

    /// The canonical virtual register of `v` (follows trunc aliases).
    fn vreg(&mut self, v: Value) -> Reg {
        let mut v = self.f.resolve(v);
        while self.c.alias[v.index()] != NONE {
            v = Value(self.c.alias[v.index()]);
        }
        let e = self.c.vreg_of[v.index()];
        if e != NONE {
            return Reg::vreg(VReg(e));
        }
        let r = self.new_vreg(class_of(self.ty(v)));
        self.c.vreg_of[v.index()] = r.as_vreg().unwrap().0;
        r
    }

    /// Integer constant value of `v` (bit pattern masked to its type).
    /// Extensions of constants count: unoptimized code widens every
    /// constant shift and rotate amount (`uext.i64 (iconst.i32 13)`), which
    /// would otherwise take a register and, for a left rotate, a `neg`.
    fn iconst(&self, v: Value) -> Option<u64> {
        let v = self.f.resolve(v);
        let ty = self.ty(v);
        match self.f.value_inst_data(v)? {
            InstData::Iconst { imm, .. } => Some(*imm as u64 & ty.mask()),
            InstData::Unary { op: UnaryOp::Trunc | UnaryOp::NonNull, arg, .. } => self.iconst(*arg).map(|c| c & ty.mask()),
            // (A wider result would not fit the `u64`.)
            InstData::Unary { op: UnaryOp::Uext, arg, .. } if ty.bits() <= 64 => self.iconst(*arg).map(|c| c & ty.mask()),
            InstData::Unary { op: UnaryOp::Sext, arg, .. } if ty.bits() <= 64 => {
                self.iconst(*arg).map(|c| sext_bits(c, self.ty(*arg).bits()) as u64 & ty.mask())
            }
            _ => None,
        }
    }

    /// Cheap (single instruction) constants are rematerialized at each use
    /// (shorter live ranges, better immediates: a constant shared between
    /// blocks lives across the calls in between, in a callee-saved
    /// register the prologue then has to save), except at a use inside a
    /// loop without calls that the definition is outside of: that one
    /// shares the value computed at the definition, so constants hoisted
    /// out of loops (here or by the optimizer) stay hoisted.
    fn is_cheap_const(&self, v: Value) -> bool {
        let v = self.f.resolve(v);
        match self.f.value_inst_data(v) {
            Some(InstData::Iconst { .. }) | Some(InstData::Unary { op: UnaryOp::Trunc, .. }) => {
                self.iconst(v).is_some_and(|c| const_cost(c, size_of(self.ty(v))) <= 1)
            }
            Some(InstData::Fconst { ty, bits }) => {
                let sz = ops::fsize(*ty);
                *bits == 0 || fp_imm8(*bits, sz).is_some()
            }
            _ => false,
        }
    }

    /// `v` in a register at the current point.
    fn reg(&mut self, v: Value) -> Reg {
        let v = self.f.resolve(v);
        if let Some(r) = self.shared_const_reg(v) {
            self.consume(v);
            return r;
        }
        if self.is_cheap_const(v)
            && !self.is_hoisted(v)
            && self.f.value_inst(v).is_some_and(|d| self.remat_here(self.c.inst_block[d.index()]))
        {
            self.consume(v);
            let ty = self.ty(v);
            if ty.is_float() {
                let Some(InstData::Fconst { bits, .. }) = self.f.value_inst_data(v).copied() else { unreachable!() };
                let r = self.new_vreg(RegClass::Float);
                let sz = if ty == Type::F16 { FSize::H } else if ty == Type::F32 { FSize::S } else { FSize::D };
                self.emit(MInst::FpuLoadConst { sz, rd: r, bits });
                return r;
            }
            let c = self.iconst(v).unwrap();
            let r = self.new_int();
            self.mark_fresh(r);
            self.emit(MInst::LoadConst { sz: size_of(ty), rd: r, value: c });
            return r;
        }
        // A slot address is one `add x, sp, #off`: recomputed at each use
        // outside loops or in loops with hot calls (usually straight into an
        // argument register) instead of burning a callee-saved register + mov.
        // Inside a hot-call-free loop (ignoring cold blocks/calls), reuse a
        // hoisted / outer-block `StackAddr` vreg so hot loops don't repeat
        // `add reg, sp, #off` on every access.
        if let Some(&InstData::StackAddr { slot, offset }) = self.f.value_inst_data(v)
            && !self.is_hoisted(v)
            && self.f.value_inst(v).is_some_and(|d| self.remat_here(self.c.inst_block[d.index()]))
        {
            self.consume(v);
            let r = self.new_int();
            self.emit(MInst::StackAddr { rd: r, slot: slot.0, off: offset as i64 });
            return r;
        }
        // Values defined in non-cold code whose uses are all in cold blocks
        // (e.g. struct-field pointers `&mut self.vec` for cold grow paths, or
        // cold panic symbol addresses): rematerialize here so they don't tie up
        // callee-saved registers across hot loops.
        let orig = self.strip_nonnull(v);
        if let Some(d) = self.f.value_inst(orig)
            && self.c.sink_cold[d.index()]
        {
            match *self.f.inst(d) {
                InstData::SymbolAddr { sym, offset } => {
                    self.consume(v);
                    let (target, got) = self.symbol_target(sym).expect("validated by plan_sink_cold");
                    let r = self.new_int();
                    self.emit(MInst::SymbolAddr { rd: r, target, offset: offset as i64, got });
                    return r;
                }
                InstData::Binary { op: op @ (BinaryOp::Iadd | BinaryOp::Isub), args } => {
                    if let Some((base, pos, mag)) = self.sink_addsub_parts(op, args)
                        && let Some((imm, lsl12)) = imm12(mag)
                    {
                        self.consume(v);
                        let rn = self.reg(base);
                        let r = self.new_int();
                        let aop = if pos { AluOp::Add } else { AluOp::Sub };
                        self.emit(MInst::AluRRImm12 { op: aop, sz: Size::X, rd: r, rn, imm, lsl12 });
                        return r;
                    }
                }
                _ => {}
            }
        }
        self.vreg(v)
    }

    #[inline]
    fn consume(&mut self, v: Value) {
        let v = self.f.resolve(v);
        let u = &mut self.c.uses[v.index()];
        *u = u.saturating_sub(1);
    }

    /// Read only `needed` bits of an operand. A mask or extension upstream
    /// of this use can stay at its definition for any full-width readers.
    /// AArch64 variable shifts, for example, read only five or six bits of
    /// the count, even for the halves of a legalized 128-bit shift.
    fn value_for_bits(&mut self, mut v: Value, needed: u64) -> Value {
        // Keep repeated queries on a long chain of shared masks bounded.
        for _ in 0..8 {
            v = self.f.resolve(v);
            let Some(d) = self.f.value_inst(v) else { break };
            if self.c.inst_block[d.index()] != self.cur_block || self.c.fused[d.index()] {
                break;
            }
            let src = match *self.f.inst(d) {
                InstData::Binary { op: BinaryOp::Band, args: [x, y] } => {
                    if self.iconst(y).is_some_and(|m| m & needed == needed) {
                        x
                    } else if self.iconst(x).is_some_and(|m| m & needed == needed) {
                        y
                    } else {
                        break;
                    }
                }
                InstData::Unary { op: UnaryOp::Uext | UnaryOp::Sext | UnaryOp::Trunc, arg, .. }
                    if needed & !(self.ty(v).mask() & self.ty(arg).mask()) == 0 => arg,
                _ => break,
            };
            self.consume(v);
            v = self.f.resolve(src);
            self.c.uses[v.index()] += 1;
        }
        v
    }

    fn reg_for_bits(&mut self, v: Value, needed: u64) -> Reg {
        let v = self.value_for_bits(v, needed);
        self.reg(v)
    }

    /// If `v` is defined by an instruction that may be folded into `user`
    /// (same block, single use, pure or a load with no intervening side
    /// effect), returns that instruction.
    fn fusable(&self, v: Value, user: Inst) -> Option<Inst> {
        self.fusable_used(v, user, 1)
    }

    /// [`Lower::fusable`] for a value `user` (with what is fused into it)
    /// reads `uses` times.
    fn fusable_used(&self, v: Value, user: Inst, uses: u32) -> Option<Inst> {
        let v = self.f.resolve(v);
        let d = self.f.value_inst(v)?;
        if self.c.inst_block[d.index()] != self.c.inst_block[user.index()] || self.c.uses[v.index()] != uses {
            return None;
        }
        if self.c.fused[d.index()] {
            return None;
        }
        let data = self.f.inst(d);
        match data {
            InstData::Load { flags, .. } => {
                (!flags.contains(MemFlags::VOLATILE) && self.c.inst_color[d.index()] == self.c.inst_color[user.index()]).then_some(d)
            }
            InstData::Overflow { .. } => None,
            _ => data.is_pure().then_some(d),
        }
    }

    fn fuse(&mut self, d: Inst) {
        self.c.fused[d.index()] = true;
        for r in self.f.inst_results(d) {
            self.c.uses[r.index()] = 0;
        }
    }

    /// `v = trunc.i32 (ushr.i64 w, k)` with a constant `0 < k < 64`, all in
    /// `at`'s block: 32 bits of a word from bit `k` (its high half
    /// `(w >> 32) as u32` for `k = 32`), the `lsr #k` operand of an `x`-form
    /// `add`/`sub` at `at` (see `word_bits_operand`): `w` and `k`. Static, so
    /// that `known_zext_base` agrees with what is lowered.
    fn word_bits(&self, v: Value, at: Inst) -> Option<(Value, u8)> {
        let v = self.f.resolve(v);
        let block = self.c.inst_block[at.index()];
        let def = |v: Value| self.f.value_inst(v).filter(|d| self.c.inst_block[d.index()] == block);
        let InstData::Unary { op: UnaryOp::Trunc, ty: Type::I32, arg } = *self.f.inst(def(v)?) else { return None };
        let InstData::Binary { op: BinaryOp::Ushr, args: [w, k] } = *self.f.inst(def(self.f.resolve(arg))?) else {
            return None;
        };
        let k = self.iconst(k).filter(|k| (1..64).contains(k))?;
        (self.ty(w) == Type::I64).then_some((w, k as u8))
    }

    /// True if the 64-bit register of `v` is known to hold the zero-extended value.
    fn known_zext(&self, v: Value) -> bool {
        if self.known_zext_base(v) {
            return true;
        }
        let b = self.ty(v).bits();
        crate::narrow_peephole() && self.ty(v).is_int() && b < 64 && self.known_width(v, true, WIDTH_DEPTH) <= b
    }

    /// The facts [`Self::known_zext`] knows without [`Self::known_width`].
    fn known_zext_base(&self, v: Value) -> bool {
        let v = self.f.resolve(v);
        let ty = self.ty(v);
        if self.c.zext64_param.get(v.index()).copied().unwrap_or(false) {
            return true;
        }
        match self.f.value_def(v) {
            ValueDef::Result(i, n) => match self.f.inst(i) {
                InstData::Load { ty, .. } => ty.is_int() && self.c.sext_load[i.index()].is_none(),
                InstData::Icmp { .. } | InstData::Fcmp { .. } => true,
                InstData::Unary { op: UnaryOp::Uext, .. } => true,
                InstData::Iconst { .. } => true,
                InstData::Overflow { op, .. } => {
                    n == 1 || (ty == Type::I32 && !matches!(op, OverflowOp::Smul | OverflowOp::Umul))
                }
                InstData::Select { .. } => ty == Type::I32,
                InstData::Binary { op: BinaryOp::Smin | BinaryOp::Smax, .. } => ty == Type::I32,
                InstData::Binary { op: BinaryOp::Umin | BinaryOp::Umax, .. } => ty.bits() <= 32,
                InstData::AtomicLoad { .. } | InstData::AtomicRmw { .. } | InstData::AtomicCas { .. } => true,
                // umov / fmov w, s / reductions zero the upper bits.
                InstData::ExtractLane { shape, .. } | InstData::VReduce { shape, .. } => !shape.is_float(),
                InstData::VBitmask { .. } => true,
                // Even an all-ones i32 mask writes a W register unless
                // lower_logic proves the input already fits.
                InstData::Binary { op: BinaryOp::Band, args } => {
                    ty == Type::I32 || (ty.bits() < 32 && (self.iconst(args[0]).is_some() || self.iconst(args[1]).is_some()))
                }
                // A logical shift right by a nonzero constant is `ubfx w`
                // (`lsr w`); a variable narrow LSR first zero-extends its
                // input. Both forms clear the bits above the result type.
                InstData::Binary { op: BinaryOp::Ushr, args } => match self.iconst(args[1]) {
                    Some(k) => ty.bits() <= 32 && k & (ty.bits() as u64 - 1) != 0,
                    None => ty.bits() <= 32,
                },
                // The narrow variable left rotate extracts its result lane
                // with UBFM, unlike a constant rotate or variable RORV.
                InstData::Binary { op: BinaryOp::Rotl, args }
                    if matches!(ty, Type::I8 | Type::I16) && self.iconst(args[1]).is_none() => true,
                // The other 32-bit shifts and rotates are `lsl/asr/ror w`
                // (`ubfm/sbfm/extr w`, `lslv/asrv/rorv w`), unless a
                // constant amount is 0 modulo 32 (a plain `mov`).
                InstData::Binary { op: BinaryOp::Ishl | BinaryOp::Sshr | BinaryOp::Rotl | BinaryOp::Rotr, args } => {
                    ty == Type::I32 && self.iconst(args[1]).is_none_or(|k| k & 31 != 0)
                }
                // An addition or subtraction of bits of a word may be the
                // `x` form (`add x, x, x, lsr #32`, see `word_bits`).
                InstData::Binary { op: BinaryOp::Iadd, args } if ty == Type::I32 => {
                    !args.iter().any(|&a| self.word_bits(a, i).is_some())
                }
                InstData::Binary { op: BinaryOp::Isub, args } if ty == Type::I32 => self.word_bits(args[1], i).is_none(),
                // 32-bit arithmetic / unary ops emit a `w` instruction, which
                // clears the upper half of its register.
                InstData::Binary {
                    op: BinaryOp::Imul | BinaryOp::Bor | BinaryOp::Bxor
                        | BinaryOp::Sdiv | BinaryOp::Udiv | BinaryOp::Srem | BinaryOp::Urem,
                    ..
                } => ty == Type::I32,
                // All these counts are bounded by the operand width and
                // emitted into W for narrow integers, including zero input.
                InstData::Unary { op: UnaryOp::Clz | UnaryOp::Ctz | UnaryOp::Popcnt, .. } => ty.bits() <= 32,
                InstData::Unary {
                    op: UnaryOp::Sext | UnaryOp::Ineg | UnaryOp::Bnot | UnaryOp::Bswap | UnaryOp::Bitrev
                        | UnaryOp::FToSSat | UnaryOp::FToUSat,
                    ..
                } => ty == Type::I32,
                InstData::Unary { op: UnaryOp::Bitcast, arg, .. } => ty == Type::I32 && self.ty(*arg) == Type::F32,
                _ => false,
            },
            _ => false,
        }
    }

    /// Tracks narrow block params that only receive zero-extended values:
    /// separately for the low 32 bits and the full register (the moves into
    /// a param copy whole registers): a drop flag, a `bool` merged from
    /// constants, compare results and other such params. Testing one is
    /// then `cbz w` instead of `tst w, #0xff; b.eq`. Not the params of the
    /// entry block (see `known_zext32`) nor of a block an `invoke` leads
    /// to. Greatest fixpoint: a flag carried around a loop counts.
    fn find_zext_params(&mut self) {
        let f = self.f;
        self.c.zext_param.clear();
        self.c.zext_param.resize(f.values.len(), false);
        self.c.zext64_param.clear();
        self.c.zext64_param.resize(f.values.len(), false);
        self.c.zext_edges.clear();
        let entry = f.entry_block();
        let mut any = false;
        for k in 0..self.c.order.len() {
            let b = self.c.order[k];
            if Some(b) == entry {
                continue;
            }
            for &p in f.block_params(b) {
                let ty = f.value_type(p);
                if ty.is_int() && ty.bits() <= 32 {
                    self.c.zext_param[p.index()] = ty.bits() < 32;
                    self.c.zext64_param[p.index()] = true;
                    any = true;
                }
            }
        }
        if !any {
            return;
        }
        // (param, incoming value) of every edge into a candidate.
        for k in 0..self.c.order.len() {
            let from = self.c.order[k];
            let Some(t) = f.terminator(from) else { continue };
            let invoke = matches!(f.inst(t), InstData::Invoke { .. });
            let c = &mut *self.c;
            f.for_each_dest(t, |bc| {
                let args = f.list(bc.args);
                for (k, &p) in f.block_params(bc.block).iter().enumerate() {
                    if c.zext_param[p.index()] || c.zext64_param[p.index()] {
                        match args.get(k) {
                            Some(&a) if !invoke => c.zext_edges.push((p, f.resolve(a), from, bc.block)),
                            _ => {
                                c.zext_param[p.index()] = false;
                                c.zext64_param[p.index()] = false;
                            }
                        }
                    }
                }
            });
        }
        loop {
            let mut changed = false;
            for k in 0..self.c.zext_edges.len() {
                let (p, a, from, to) = self.c.zext_edges[k];
                let bounded = self.range_width(a, from, Some(to)) <= self.ty(p).bits();
                if self.c.zext64_param[p.index()] && !bounded && !self.known_zext(a) {
                    self.c.zext64_param[p.index()] = false;
                    changed = true;
                }
                if self.c.zext_param[p.index()] && !bounded && !self.known_zext32(a) {
                    self.c.zext_param[p.index()] = false;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
    }

    /// The narrow range checks `x - m <u K` of a branch (`x` zero-extended
    /// in its register, `m + K <= 2^bits`, see [`Self::is_range_check`]):
    /// on the side where the check holds, the register of `x` holds a
    /// number in `m..m + K`. [`Self::known_width`] then bounds the narrow
    /// `d = x + delta` (one `add w` / `sub w` of `x`'s register, its upper
    /// half clear, see [`Self::narrow_offset`]) by `m + K + delta` in every
    /// block that only such sides lead to, when `m + delta >= 0` (no
    /// wrap): `c - b'0'` used after `if (c - b'0') < 10`, or after `if (c -
    /// b'1') < 9`, needs no `uxtb`. Elsewhere `d` may have wrapped (`c <
    /// b'0'`).
    ///
    /// A forward must-analysis per checked `x` and range, greatest
    /// fixpoint: the fact holds on entry to a block when it holds on every
    /// edge into it, and on an edge when the edge is the passing side of a
    /// check of `x` within the range (not also its failing side) or leaves
    /// a block on whose entry it holds that does not define `x`. The entry
    /// block has no fact. The block that defines `x` gets none either: its
    /// own `x` is a new one (a loop). (A `d` read in a block with the fact
    /// is from the same `x`: `d`'s definition, which `x`'s dominates, comes
    /// after `x`'s on every path to the block.)
    /// Marks narrow `i8` additions/subtractions that `lower_addsub` would
    /// emit as `add w, x, #k` (`1 <= k <= 127`) when used in an unsigned
    /// range check `d <u bound` (`bound <= k`) on a zero-extended `x`.
    /// Lowering them as `sub w, x, #(256 - k)` keeps identical low 8 bits
    /// while matching [`Self::range_check_base`] without `uxtb`.
    fn find_range_sub(&mut self) {
        if !crate::narrow_peephole() {
            return;
        }
        let f = self.f;
        for k in 0..self.c.order.len() {
            let b = self.c.order[k];
            for &inst in f.block_insts(b) {
                let InstData::Icmp { cc, args: [a, b] } = *f.inst(inst) else { continue };
                let (cc, d, kv) = if self.iconst(a).is_some() && self.iconst(b).is_none() {
                    (cc.swap(), b, a)
                } else {
                    (cc, a, b)
                };
                if self.ty(d).bits() != 8 {
                    continue;
                }
                let Some(kc) = self.iconst(kv) else { continue };
                let bound = match cc {
                    IntCC::Ult | IntCC::Uge => kc,
                    IntCC::Ule | IntCC::Ugt => kc + 1,
                    _ => continue,
                };
                if bound == 0 || bound >= 256 {
                    continue;
                }
                let d = f.resolve(d);
                if self.known_zext32(d) {
                    continue;
                }
                let ValueDef::Result(i, 0) = f.value_def(d) else { continue };
                let (x, mag) = match *f.inst(i) {
                    InstData::Binary { op: BinaryOp::Iadd, args: [p, q] } => {
                        let (x, c) = if self.iconst(p).is_some() && self.iconst(q).is_none() { (q, p) } else { (p, q) };
                        match self.iconst(c) {
                            Some(c) if sext_bits(c, 8) > 0 => (x, sext_bits(c, 8) as u64),
                            _ => continue,
                        }
                    }
                    InstData::Binary { op: BinaryOp::Isub, args: [x, c] } => match self.iconst(c) {
                        Some(c) if sext_bits(c, 8) < 0 => (x, sext_bits(c, 8).unsigned_abs()),
                        _ => continue,
                    },
                    _ => continue,
                };
                if bound <= mag && self.iconst(x).is_none() && self.known_zext32(x) {
                    self.c.range_sub[i.index()] = true;
                }
            }
        }
    }

    fn find_range_facts(&mut self) {
        self.c.range_facts.clear();
        self.c.range_blocks.clear();
        self.c.range_checks.clear();
        self.c.range_live = false;
        if !crate::narrow_peephole() {
            return;
        }
        let f = self.f;
        let Some(entry) = f.entry_block() else { return };
        let mut checks = std::mem::take(&mut self.c.range_checks);
        for &b in &self.c.order {
            let Some(t) = f.terminator(b) else { continue };
            let InstData::Brif { cond, then_dest, else_dest } = *f.inst(t) else { continue };
            if then_dest.block == else_dest.block {
                continue;
            }
            let Some(&InstData::Icmp { cc, args: [lhs, rhs] }) = f.value_inst_data(f.resolve(cond)) else { continue };
            let (cc, d, k) = if self.iconst(lhs).is_some() && self.iconst(rhs).is_none() {
                (cc.swap(), rhs, lhs)
            } else {
                (cc, lhs, rhs)
            };
            let ty = self.ty(d);
            if !ty.is_int() || ty.bits() >= 32 {
                continue;
            }
            let Some(kc) = self.iconst(k) else { continue };
            // The side where `d < bound` holds.
            let (bound, side) = match cc {
                IntCC::Ult => (kc, then_dest.block),
                IntCC::Ule => (kc + 1, then_dest.block),
                IntCC::Ugt => (kc + 1, else_dest.block),
                IntCC::Uge => (kc, else_dest.block),
                _ => continue,
            };
            if bound == 0 {
                continue;
            }
            let Some((x, m)) = self.range_check_base(d, bound) else { continue };
            checks.push((x, m as u32, (m + bound) as u32, b, side));
        }
        if checks.is_empty() {
            self.c.range_checks = checks;
            return;
        }
        checks.sort_unstable_by_key(|&(x, lo, hi, ..)| (x.0, lo, hi));
        if !self.c.cfg_valid {
            let old_cfg = std::mem::take(&mut self.c.cfg);
            self.c.cfg = forge_ir::analysis::Cfg::compute_in(f, old_cfg);
            self.c.cfg_valid = true;
        }
        let cfg = std::mem::take(&mut self.c.cfg);
        let nb = f.blocks.len();
        let mut facts = std::mem::take(&mut self.c.range_facts);
        let mut pool = std::mem::take(&mut self.c.range_blocks);
        let mut k = 0;
        while k < checks.len() {
            let (x, lo, hi, ..) = checks[k];
            let first = checks.partition_point(|&(e, ..)| e.0 < x.0);
            let last = checks.partition_point(|&(e, ..)| e.0 <= x.0);
            while k < checks.len() && (checks[k].0, checks[k].1, checks[k].2) == (x, lo, hi) {
                k += 1;
            }
            // The checks of `x` that put it within `lo..hi`.
            let mine = &checks[first..last];
            let passes = |q: Block, b: Block| mine.iter().any(|&(_, l, h, p, side)| p == q && side == b && lo <= l && h <= hi);
            let def = match f.value_def(x) {
                ValueDef::Result(i, _) => Some(Block(self.c.inst_block[i.index()])),
                ValueDef::Param(b, _) => Some(b),
                _ => None,
            };
            let start = pool.len();
            pool.resize(start + nb, false);
            let fact = &mut pool[start..];
            for &b in &self.c.order {
                fact[b.index()] = b != entry;
            }
            let mut changed = true;
            while changed {
                changed = false;
                for &b in &self.c.order {
                    if !fact[b.index()] {
                        continue;
                    }
                    let holds = cfg.preds(b).iter().all(|&q| {
                        !self.c.reachable[q.index()] || passes(q, b) || (fact[q.index()] && Some(q) != def)
                    });
                    if !holds {
                        fact[b.index()] = false;
                        changed = true;
                    }
                }
            }
            if let Some(db) = def {
                fact[db.index()] = false;
            }
            if fact.iter().any(|&x| x) {
                facts.push((x, lo, hi, start as u32));
            } else {
                pool.truncate(start);
            }
        }
        self.c.cfg = cfg;
        self.c.range_facts = facts;
        self.c.range_blocks = pool;
        self.c.range_checks = checks;
    }

    /// `v`, narrow, is `x + delta` in its register: the `add` / `sub` of a
    /// nonzero constant below 4096 in magnitude that `lower_addsub` makes
    /// one 32-bit `add w` / `sub w, x, #imm`. Its register is then exactly
    /// the low 32 bits of `x`'s plus `delta` when that does not go below
    /// zero, its upper half clear.
    fn narrow_offset(&self, v: Value) -> Option<(Value, i64)> {
        let f = self.f;
        let v = f.resolve(v);
        let bits = self.ty(v).bits();
        if bits >= 32 {
            return None;
        }
        let ValueDef::Result(i, 0) = f.value_def(v) else { return None };
        let (x, mut delta) = match *f.inst(i) {
            InstData::Binary { op: BinaryOp::Isub, args: [x, c] } => (x, -sext_bits(self.iconst(c)?, bits)),
            InstData::Binary { op: BinaryOp::Iadd, args: [p, q] } => {
                // As `lower_addsub` swaps them.
                let (x, c) = if self.iconst(p).is_some() && self.iconst(q).is_none() { (q, p) } else { (p, q) };
                (x, sext_bits(self.iconst(c)?, bits))
            }
            _ => return None,
        };
        if self.c.range_sub[i.index()] {
            delta -= 1i64 << bits;
        }
        // (Not `x + 0`: a `mov` of the whole register, whose upper half
        // `x` may not have clear.)
        (self.iconst(x).is_none() && delta != 0 && delta.unsigned_abs() < 4096).then(|| (f.resolve(x), delta))
    }

    /// The bound of `v`'s register (as [`Self::known_width`]) that range
    /// facts give in block `at`, or on the edge from `at` to `edge_to`
    /// ([`Self::find_range_facts`]): `v = x + delta` with `x` in `lo..hi`
    /// there and `lo + delta >= 0`. 64 when nothing is known.
    fn range_width(&self, v: Value, at: Block, edge_to: Option<Block>) -> u32 {
        if self.c.range_checks.is_empty() {
            return 64;
        }
        let Some((x, delta)) = self.narrow_offset(v) else { return 64 };
        let mut w = 64;
        let mut bound = |lo: u32, hi: u32| {
            if lo as i64 + delta >= 0 {
                let top = (hi as i64 + delta - 1).max(0) as u64;
                w = w.min(64 - top.leading_zeros());
            }
        };
        for &(e, lo, hi, start) in &self.c.range_facts {
            if e == x && self.c.range_blocks[start as usize + at.index()] {
                bound(lo, hi);
            }
        }
        if let Some(to) = edge_to {
            for &(e, lo, hi, p, side) in &self.c.range_checks {
                if e == x && p == at && side == to {
                    bound(lo, hi);
                }
            }
        }
        w
    }

    /// `d < bound` (`d` narrow) is a range check `m <= x < m + bound`
    /// with `d = x - m`, see [`Self::is_range_check`].
    fn range_check_bound(&self, d: Value, bound: u64) -> bool {
        self.range_check_base(d, bound).is_some()
    }

    /// The `(x, m)` of [`Self::range_check_bound`].
    fn range_check_base(&self, d: Value, bound: u64) -> Option<(Value, u64)> {
        let f = self.f;
        let bits = self.ty(d).bits();
        if bits >= 32 {
            return None;
        }
        // As `lower_addsub` reads them: `x - m` is a sub of a positive or an
        // add of a negative constant.
        let ValueDef::Result(i, 0) = f.value_def(f.resolve(d)) else { return None };
        let (x, m) = match *f.inst(i) {
            InstData::Binary { op: BinaryOp::Isub, args: [x, c] } => match self.iconst(c) {
                Some(c) if sext_bits(c, bits) > 0 => (x, sext_bits(c, bits) as u64),
                Some(c) if self.c.range_sub[i.index()] && sext_bits(c, bits) < 0 => {
                    (x, (1u64 << bits) - sext_bits(c, bits).unsigned_abs())
                }
                _ => return None,
            },
            InstData::Binary { op: BinaryOp::Iadd, args: [p, q] } => {
                let (x, c) = if self.iconst(p).is_some() && self.iconst(q).is_none() { (q, p) } else { (p, q) };
                match self.iconst(c) {
                    Some(c) if sext_bits(c, bits) < 0 => (x, sext_bits(c, bits).unsigned_abs()),
                    Some(c) if self.c.range_sub[i.index()] && sext_bits(c, bits) > 0 => {
                        (x, (1u64 << bits) - sext_bits(c, bits) as u64)
                    }
                    _ => return None,
                }
            }
            _ => return None,
        };
        (m < 4096 && m + bound <= 1 << bits && self.known_zext32(x)).then(|| (f.resolve(x), m))
    }

    /// Finds the scalar compares whose every use is in their own block and
    /// sets the flags from the compare: a `select` on it, the block's
    /// `brif` on it, and `x + uext(c)` (a `cinc`, see `lower_addsub`). Each
    /// such use then compares again (the emitter drops a repeated compare)
    /// and the 0/1 value is never made: `n += c as usize` next to `if c {
    /// a } else { b }` (a stable sort's partition step) is `cmp; csel;
    /// cinc`, not `cmp; cset; csel; add`. Only a prediction, used to choose
    /// between correct forms: a use counted here that is lowered some other
    /// way (an add folded into an address) just leaves the `cset` in.
    fn find_flag_only_compares(&mut self) {
        let f = self.f;
        let mut count = std::mem::take(&mut self.c.flag_uses);
        count.clear();
        count.resize(f.values.len(), 0);
        let mut any = false;
        for k in 0..self.c.order.len() {
            let b = self.c.order[k];
            // `v` if it is a compare in `b` that a use can make again
            // (as `cond_flags` does).
            let here = |v: Value| -> Option<Value> {
                let v = f.resolve(v);
                let d = f.value_inst(v)?;
                if self.c.inst_block[d.index()] != b.0 {
                    return None;
                }
                match *f.inst(d) {
                    InstData::Icmp { args, .. } if f.value_type(args[0]).bits() <= 64 => Some(v),
                    InstData::Fcmp { .. } => Some(v),
                    _ => None,
                }
            };
            for &i in f.block_insts(b) {
                let v = match *f.inst(i) {
                    InstData::Select { cond, .. } | InstData::Brif { cond, .. } => here(cond),
                    // As `lower_addsub` tries them: no constant operand,
                    // the second operand first.
                    InstData::Binary { op: BinaryOp::Iadd, args: [p, q] } if self.iconst(p).is_none() && self.iconst(q).is_none() => {
                        [q, p].into_iter().find_map(|y| {
                            let y = f.resolve(y);
                            let d = f.value_inst(y)?;
                            if self.c.uses[y.index()] != 1 || self.c.inst_block[d.index()] != b.0 {
                                return None;
                            }
                            let InstData::Unary { op: UnaryOp::Uext, arg, .. } = *f.inst(d) else { return None };
                            here(arg)
                        })
                    }
                    _ => None,
                };
                if let Some(v) = v {
                    count[v.index()] += 1;
                    any = true;
                }
            }
        }
        if any {
            for (n, &u) in count.iter_mut().zip(self.c.uses.iter()) {
                if *n != u {
                    *n = 0;
                }
            }
        }
        self.c.flag_uses = count;
    }

    /// `cond` is a compare that `find_flag_only_compares` found, in
    /// `user`'s block and not folded into another use: `user` can set the
    /// flags by comparing again (`cond_flags`).
    fn recomparable(&self, cond: Value, user: Inst) -> bool {
        let v = self.f.resolve(cond);
        self.c.flag_uses.get(v.index()).is_some_and(|&n| n != 0)
            && self.f.value_inst(v).is_some_and(|d| {
                self.c.inst_block[d.index()] == self.c.inst_block[user.index()] && !self.c.fused[d.index()]
            })
    }

    /// The compare `cond` (operands `args`) is made again at the current
    /// use instead of being read as a 0/1 value: its operands gain a use,
    /// the value loses one.
    fn recompare(&mut self, cond: Value, args: [Value; 2]) {
        for a in args {
            let a = self.f.resolve(a);
            self.c.uses[a.index()] += 1;
        }
        self.consume(cond);
    }

    /// The low 32 bits of `v`'s register hold `v` zero-extended (the upper
    /// 32 may not): also a narrow value the calling convention extends, the
    /// single result of a call or a parameter marked `zext` (Rust's `bool`),
    /// and the `and`, `or`, `xor` of two such values (`!a`, `a | b` on
    /// `bool`s: a `w` instruction on registers whose bits 8..32 are clear).
    fn known_zext32(&self, v: Value) -> bool {
        if self.known_zext32_at(v, 3) {
            return true;
        }
        let b = self.ty(v).bits();
        crate::narrow_peephole() && self.ty(v).is_int() && b < 32 && self.known_width(v, false, WIDTH_DEPTH) <= b
    }

    fn known_zext32_at(&self, v: Value, depth: u32) -> bool {
        if self.known_zext_base(v) {
            return true;
        }
        let f = self.f;
        let v = f.resolve(v);
        if self.c.zext_param.get(v.index()).copied().unwrap_or(false) {
            return true;
        }
        let sig_ext = |sig: &forge_ir::Signature| sig.returns.len() == 1 && sig.returns[0].ext == ArgExt::Zext;
        match f.value_def(v) {
            ValueDef::Result(i, 0) => match *f.inst(i) {
                InstData::Call { callee, .. } => {
                    f.num_results(i) == 1
                        && match forge_codegen::legalize::func_id_libcall(callee) {
                            Some(lc) => sig_ext(&forge_codegen::legalize::libcall_signature(lc)),
                            None => sig_ext(&self.decls.func(callee).sig),
                        }
                }
                InstData::CallIndirect { sig, .. } => f.num_results(i) == 1 && sig_ext(&f.sigs[sig.index()]),
                // (Neither operand is a `bnot` or a shift, the forms
                // `lower_logic` folds into `orn`/`eon` or a shifted operand.)
                InstData::Binary { op: BinaryOp::Band | BinaryOp::Bor | BinaryOp::Bxor, args: [x, y] } => {
                    depth > 0 && self.known_zext32_at(x, depth - 1) && self.known_zext32_at(y, depth - 1)
                }
                _ => false,
            },
            ValueDef::Param(b, k) => {
                let k = k as usize;
                Some(b) == f.entry_block()
                    && f.sig.params.len() == f.block_params(b).len()
                    && f.sig.params[k].ext == ArgExt::Zext
                    && f.sig.params[k].ty == self.ty(v)
            }
            _ => false,
        }
    }

    /// An upper bound on the bit length of the number in `v`'s register:
    /// every bit at and above it is clear. `full`: of the whole 64-bit
    /// register, otherwise of its low 32 bits (32 then means unknown, as
    /// 64 does for the whole register). The low `ty.bits()` bits of a
    /// register always hold the value; the bits above are undefined unless
    /// this proves them clear, so `known_width(v) <= ty.bits()` means the
    /// register holds `v` zero-extended (`known_zext` / `known_zext32`).
    ///
    /// Only what the register provably holds counts, as lowering makes
    /// it: a load (`ldrb` clears the bits above the byte), a compare, a
    /// constant, a truncation (the same register), a zero-extension, the
    /// `and` / `or` / `xor` of bounded values, a logical shift right by a
    /// constant, the `umin` / `umax` of bounded values, a `select` of them,
    /// and an `add` of two bounded values whose sum stays below the sign
    /// bit of the type (so neither is a negative constant `lower_addsub`
    /// turns into a `sub`, and the sum cannot wrap). Nothing else: not a
    /// `sub` (it may go below zero), a `mul`, a left shift, a call result
    /// or a parameter (except those `known_zext_base` / `zext_param`
    /// prove). The narrow operations whose operand `lower_logic` or
    /// `lower_addsub` may fold (`bnot`, `ishl`, rotations) are never
    /// bounded themselves, so a folded operand never stands for a bounded
    /// one; a narrow right shift is never folded (`shifted_operand`).
    fn known_width(&self, v: Value, full: bool, depth: u32) -> u32 {
        let top = if full { 64 } else { 32 };
        let f = self.f;
        let v = f.resolve(v);
        let ty = self.ty(v);
        if !ty.is_int() || ty.bits() > 64 {
            return top;
        }
        let b = ty.bits();
        let mut known = top;
        if b < 64 && (if full { self.known_zext_base(v) } else { b < 32 && self.known_zext32_at(v, 3) }) {
            known = known.min(b);
        }
        if self.c.range_live {
            known = known.min(self.range_width(v, Block(self.cur_block), None));
        }
        let ValueDef::Result(i, n) = f.value_def(v) else { return known };
        if depth == 0 {
            return known;
        }
        let w = |x: Value| self.known_width(x, full, depth - 1);
        let r = match *f.inst(i) {
            InstData::Load { ty: lty, .. } if lty.is_int() && self.c.sext_load[i.index()].is_none() => lty.bits(),
            InstData::Icmp { .. } | InstData::Fcmp { .. } => 1,
            InstData::Overflow { .. } if n == 1 => 1,
            InstData::Iconst { ty: cty, imm } => {
                let c = imm as u64 & cty.mask() & if full { u64::MAX } else { u32::MAX as u64 };
                64 - c.leading_zeros()
            }
            // The same register (`alias`).
            InstData::Unary { op: UnaryOp::Trunc, arg, .. } => w(arg),
            // `rev16 w` swaps the bytes above the halfword among themselves.
            InstData::Unary { op: UnaryOp::Bswap, arg, .. } if b == 16 && self.known_width(arg, false, depth - 1) <= 16 => 16,
            // The same register when `arg` is already zero-extended
            // (`alias`), else an extension of it (a `uxtb`, a `ldrb`).
            InstData::Unary { op: UnaryOp::Uext, arg, .. } => {
                let from = self.ty(arg).bits();
                if self.c.alias[v.index()] != NONE { w(arg) } else { w(arg).min(from) }
            }
            // REV16 W swaps within each halfword. If the upper halfword
            // was clear (e.g. a halfword load), it remains clear, and the
            // W destination clears any bits above the low word as well.
            InstData::Unary { op: UnaryOp::Bswap, arg, .. }
                if b == 16 && self.known_width(arg, false, depth - 1) <= 16 => 16,
            // `Select` lowers to `csel`/`csinc` in `w` form for `<= 32` bits
            // (avoiding narrow const-pair `csinv`/`csneg` that set upper bits).
            InstData::Select { args: [a, b_arg], .. }
                if b >= 32
                    || self.iconst(a).is_none()
                    || self.iconst(b_arg).is_none()
                    || (self.iconst(a).unwrap() <= 1 && self.iconst(b_arg).unwrap() <= 1) =>
            {
                w(a).max(w(b_arg))
            }
            InstData::Binary { op, args: [x, y] } => match op {
                BinaryOp::Band => w(x).min(w(y)),
                BinaryOp::Bor | BinaryOp::Bxor => w(x).max(w(y)),
                BinaryOp::Iadd if !self.c.range_sub[i.index()] => {
                    let m = w(x).max(w(y)) + 1;
                    if m <= b { m } else { top }
                }
                BinaryOp::Ishl => match self.iconst(y) {
                    Some(k) => {
                        let k = (k & (b as u64 - 1)) as u32;
                        if k == 0 {
                            w(x)
                        } else {
                            let reg_bits = if b <= 32 { 32 } else { 64 };
                            let wx = if b <= 32 { self.known_width(x, false, depth - 1) } else { w(x) };
                            if wx == 0 { 0 } else { wx.saturating_add(k).min(reg_bits).min(top) }
                        }
                    }
                    _ => top,
                },
                BinaryOp::Ushr => match self.iconst(y) {
                    Some(k) if k & (b as u64 - 1) != 0 => {
                        let k = (k & (b as u64 - 1)) as u32;
                        // Bits of `x`'s register above the type width
                        // shift in for 64-bit `lsr`: its low 32 bits say
                        // nothing then.
                        let wx = if full || b <= 32 { w(x) } else { 64 };
                        let mut r = b - k;
                        if wx <= b {
                            r = r.min(wx.saturating_sub(k));
                        }
                        r
                    }
                    _ => top,
                },
                // Narrow: a `csel` of the two operands extended to 32 bits
                // (`ext32`); wider: a `csel` / `csinc` / `csinv` picking one
                // of the operands or the constant 0, 1, all ones.
                BinaryOp::Umin | BinaryOp::Umax if b < 32 => w(x).min(b).max(w(y).min(b)),
                BinaryOp::Umin | BinaryOp::Umax => w(x).max(w(y)),
                _ => top,
            },
            // Two constants may become a `csinv` / `csneg` of one (all ones
            // in the register for a narrow -1): only 0 and 1 then.
            InstData::Select { args: [x, y], .. } => match (self.iconst(x), self.iconst(y)) {
                (Some(p), Some(q)) => {
                    if p <= 1 && q <= 1 { 1 } else { top }
                }
                _ => w(x).max(w(y)),
            },
            _ => top,
        };
        r.min(known)
    }

    /// `v` (an int of <= 32 bits) extended to 32 bits in a register.
    fn ext32(&mut self, v: Value, signed: bool) -> Reg {
        let ty = self.ty(v);
        if ty.bits() >= 32 || (!signed && self.known_zext32(v)) {
            return self.reg(v);
        }
        if let Some(c) = self.iconst(v) {
            let val = if signed { sext_bits(c, ty.bits()) as u64 & 0xffff_ffff } else { c };
            self.consume(v);
            let r = self.new_int();
            self.emit(MInst::LoadConst { sz: Size::W, rd: r, value: val });
            return r;
        }
        if !signed && let Some(rd) = self.narrow_field(v, None) {
            return rd;
        }
        let rn = self.reg(v);
        let rd = self.new_int();
        self.emit(MInst::Bfm { signed, sz: Size::W, rd, rn, immr: 0, imms: (ty.bits() - 1) as u8 });
        rd
    }

    /// `v`, narrow, zero-extended in a new register when it is the
    /// truncation of a logical shift right by a constant of a wider value
    /// in this block (`(x >> 8) as u8`): one `ubfx` from `x` instead of
    /// `lsr` + `uxtb` (the shift is dead when this was its only use).
    pub(crate) fn narrow_field(&mut self, v: Value, rd: Option<Reg>) -> Option<Reg> {
        if !crate::narrow_peephole() {
            return None;
        }
        let f = self.f;
        let bits = self.ty(v).bits();
        let t = f.resolve(v);
        let here = |me: &Self, i: Inst| me.c.inst_block[i.index()] == me.cur_block && !me.c.fused[i.index()];
        let ti = f.value_inst(t)?;
        let InstData::Unary { op: UnaryOp::Trunc, arg, .. } = *f.inst(ti) else { return None };
        let s = f.resolve(arg);
        let si = f.value_inst(s)?;
        let InstData::Binary { op: BinaryOp::Ushr, args: [x, k] } = *f.inst(si) else { return None };
        let wide = self.ty(s).bits();
        let k = self.iconst(k)? & (wide as u64 - 1);
        if !here(self, ti) || !here(self, si) || !matches!(wide, 32 | 64) || k == 0 || k + bits as u64 > wide as u64 {
            return None;
        }
        self.consume(t);
        let x = f.resolve(x);
        self.c.uses[x.index()] += 1;
        let rn = self.reg(x);
        let rd = rd.unwrap_or_else(|| self.new_int());
        let sz = if wide == 64 { Size::X } else { Size::W };
        self.emit(MInst::Bfm { signed: false, sz, rd, rn, immr: k as u8, imms: (k as u32 + bits - 1) as u8 });
        Some(rd)
    }

    fn load_const(&mut self, sz: Size, value: u64) -> Reg {
        let r = self.new_int();
        self.emit(MInst::LoadConst { sz, rd: r, value });
        r
    }

    // ------------------------------------------------------------ blocks

    fn mblock(&self, b: Block) -> u32 {
        self.c.mblock_of[b.index()]
    }

    fn new_mblock_id(&mut self) -> u32 {
        let id = self.c.num_mblock_ids;
        self.c.num_mblock_ids += 1;
        id
    }

    /// Target block id for an edge out of a block with several successors:
    /// the real block when no edge block is needed, otherwise a new edge
    /// block holding the argument passing.
    fn edge_target(&mut self, bc: BlockCall) -> u32 {
        self.edge_target_ex(bc, false)
    }

    /// Like [`Self::edge_target`]; `force` always creates an edge block
    /// (for targets the lowering branches to from several machine blocks).
    fn edge_target_ex(&mut self, bc: BlockCall, force: bool) -> u32 {
        if !force && bc.args.is_empty() && self.c.in_edges[bc.block.index()] == 1 {
            return self.mblock(bc.block);
        }
        let target = self.mblock(bc.block);
        let id = self.new_mblock_id();
        let saved = std::mem::take(&mut self.c.cur);
        let a0 = self.c.args_pool.len() as u32;
        for k in 0..bc.args.len() {
            let a = self.f.list(bc.args)[k];
            let r = self.reg(a);
            self.c.args_pool.push(r.as_vreg().unwrap());
        }
        let a1 = self.c.args_pool.len() as u32;
        self.emit(MInst::Jump { target });
        self.push_aux(id, (a0, a1));
        if self.f.blocks[bc.block.index()].cold {
            self.set_cold(id);
        }
        self.c.cur = saved;
        id
    }

    fn set_cold(&mut self, id: u32) {
        let k = id as usize;
        if self.c.cold_ids.len() <= k {
            self.c.cold_ids.resize(k + 1, false);
        }
        self.c.cold_ids[k] = true;
    }

    /// The lowering references `bc`'s arguments once more than the IR does
    /// (a switch default reached from several machine blocks): keep the use
    /// counts exact.
    fn dup_args(&mut self, bc: BlockCall) {
        for k in 0..bc.args.len() {
            let a = self.f.resolve(self.f.list(bc.args)[k]);
            self.c.uses[a.index()] += 1;
        }
    }

    /// Finishes an auxiliary block whose code is in `cur`.
    fn push_aux(&mut self, id: u32, args: (u32, u32)) {
        let pos = self.c.aux.len();
        self.push_aux_at(id, args, pos);
    }

    /// Finishes an auxiliary block and inserts it at `pos` in `self.c.aux`
    /// so fallthrough dispatch blocks can stay directly after their guard.
    fn push_aux_at(&mut self, id: u32, args: (u32, u32), pos: usize) {
        if self.f.blocks[self.cur_block as usize].cold {
            self.set_cold(id);
        }
        let start = self.c.aux_insts.len() as u32;
        let cur = std::mem::take(&mut self.c.cur);
        self.c.aux_insts.extend_from_slice(&cur);
        self.c.cur = cur;
        self.c.cur.clear();
        let end = self.c.aux_insts.len() as u32;
        self.c.aux.insert(pos, AuxBlock { id, start, end, args, loc: self.c.cur_loc });
    }

    fn lower_block(&mut self, b: Block, is_entry: bool) -> R<()> {
        let f = self.f;
        self.cur_block = b.0;
        self.c.rev.clear();
        self.c.rev_locs.clear();
        self.c.aux.clear();
        self.c.aux_insts.clear();
        // With debug info every machine instruction has the location of
        // the instruction it was lowered for.
        let dbg = !f.locs.is_empty();
        let mut block_args = (self.c.args_pool.len() as u32, self.c.args_pool.len() as u32);
        let insts = f.block_insts(b);
        if dbg {
            // An instruction without a location (one the optimizer made)
            // has the location of the instruction before it in the block;
            // before the first one that has a location, that one's.
            let locs = &mut self.c.blk_locs;
            locs.clear();
            let mut last = 0;
            locs.extend(insts.iter().map(|i| {
                match f.locs.get(i.index()) {
                    Some(&l) if l != 0 => last = l,
                    _ => {}
                }
                last
            }));
            // In the entry block, leading loc == 0 instructions are prelude
            // argument spills (before the first body statement) and stay on
            // the function's own line so `prologue_end` lands after them.
            if !is_entry
                && let Some(k) = locs.iter().position(|&l| l != 0)
            {
                let first = locs[k];
                locs[..k].fill(first);
            }
        }
        let triple = triple::recognize(f, self.c, b);
        let mut strided = strided::recognize(f, self.c, b);
        for (k, &inst) in insts.iter().enumerate().rev() {
            let is_term = k + 1 == insts.len();
            if !is_term {
                if self.c.fused[inst.index()] || self.c.hoist_to[inst.index()] != NONE || self.c.sink_cold[inst.index()] {
                    continue;
                }
                let d = f.inst(inst);
                let dead = d.is_removable_if_unused() && f.inst_results(inst).all(|r| self.c.uses[r.index()] == 0);
                if dead {
                    let mut ops: SmallVec<[Value; 4]> = SmallVec::new();
                    f.for_each_arg(inst, |v| ops.push(v));
                    for v in ops {
                        self.consume(v);
                    }
                    continue;
                }
            }
            self.c.cur.clear();
            if dbg {
                self.c.cur_loc = self.c.blk_locs[k];
            }
            if is_term {
                block_args = self.lower_terminator(inst)?;
            } else if let Some(t) = &triple && t.anchor == inst {
                self.lower_vec_triple(t);
            } else if strided.last().is_some_and(|p| p.anchor == inst) {
                self.lower_strided(strided.pop().unwrap());
            } else {
                self.lower_inst(inst)?;
            }
            let cur = std::mem::take(&mut self.c.cur);
            self.c.rev.extend(cur.iter().rev());
            self.c.cur = cur;
            if dbg {
                self.c.rev_locs.resize(self.c.rev.len(), self.c.cur_loc);
            }
            if is_term && !self.c.hoisted[b.index()].is_empty() {
                // Constants hoisted into this block go just before its
                // terminator (dead ones are removed by machine DCE).
                self.c.cur.clear();
                let hs = std::mem::take(&mut self.c.hoisted[b.index()]);
                for &h in &hs {
                    let r = f.first_result(h);
                    if self.c.uses[r.index()] > 0 {
                        self.lower_inst(h)?;
                    }
                }
                self.c.hoisted[b.index()] = hs;
                let cur = std::mem::take(&mut self.c.cur);
                self.c.rev.extend(cur.iter().rev());
                self.c.cur = cur;
                if dbg {
                    self.c.rev_locs.resize(self.c.rev.len(), self.c.cur_loc);
                }
            }
        }
        if is_entry {
            self.c.cur.clear();
            self.lower_params()?;
            for k in 0..self.c.shared_consts.len() {
                let sc = self.c.shared_consts[k];
                self.emit(MInst::LoadConst { sz: Size::X, rd: sc.reg, value: sc.bits });
            }
            let cur = std::mem::take(&mut self.c.cur);
            self.c.rev.extend(cur.iter().rev());
            self.c.cur = cur;
            if dbg {
                // (The function's own line.)
                self.c.rev_locs.resize(self.c.rev.len(), 0);
            }
        }
        // Main block.
        let start = self.c.insts.len() as u32;
        let rev = std::mem::take(&mut self.c.rev);
        self.c.insts.extend(rev.iter().rev());
        self.c.rev = rev;
        if dbg {
            self.c.inst_locs.extend(self.c.rev_locs.iter().rev());
        }
        let end = self.c.insts.len() as u32;
        let p0 = self.c.params_pool.len() as u32;
        if !is_entry {
            for k in 0..f.block_params(b).len() {
                let p = f.block_params(b)[k];
                let r = self.vreg(p);
                self.c.params_pool.push(r.as_vreg().unwrap());
            }
        }
        let p1 = self.c.params_pool.len() as u32;
        let id = self.mblock(b);
        if dbg {
            let loc = self.c.blk_locs.first().copied().unwrap_or(0);
            if self.c.block_locs.len() <= id as usize {
                self.c.block_locs.resize(id as usize + 1, 0);
            }
            self.c.block_locs[id as usize] = loc;
        }
        self.c.mblocks.push(MBlock { id, start, end, params: (p0, p1), args: block_args });
        // Auxiliary blocks (edge blocks, switch trees).
        for k in 0..self.c.aux.len() {
            let a = &self.c.aux[k];
            let (id, s, e, args, loc) = (a.id, a.start, a.end, a.args, a.loc);
            let start = self.c.insts.len() as u32;
            for i in s..e {
                let mi = self.c.aux_insts[i as usize];
                self.c.insts.push(mi);
            }
            let end = self.c.insts.len() as u32;
            if dbg {
                self.c.inst_locs.resize(end as usize, loc);
            }
            let np = self.c.params_pool.len() as u32;
            self.c.mblocks.push(MBlock { id, start, end, params: (np, np), args });
        }
        Ok(())
    }

    /// Moves incoming arguments into their virtual registers. An `i128`
    /// signature parameter covers two consecutive (lo, hi) block params.
    fn lower_params(&mut self) -> R<()> {
        let f = self.f;
        let abi = classify(&f.sig, &[], self.platform)?;
        if let Some(slot) = self.c.va_area {
            self.save_aapcs_varargs(abi.named, slot);
        }
        let entry = f.entry_block().unwrap();
        let params = f.block_params(entry);
        let mismatch = || CodegenError::Invalid("entry block params do not match the signature".into());
        let mut pi = 0;
        for loc in abi.args.iter().copied() {
            let (slots, n): ([(ArgLoc, Value); 2], usize) = match loc {
                ArgLoc::RegPair(a, b) => {
                    let [Some(&lo), Some(&hi)] = [params.get(pi), params.get(pi + 1)] else {
                        return Err(mismatch());
                    };
                    ([(ArgLoc::Reg(a), lo), (ArgLoc::Reg(b), hi)], 2)
                }
                ArgLoc::StackPair(off) => {
                    let [Some(&lo), Some(&hi)] = [params.get(pi), params.get(pi + 1)] else {
                        return Err(mismatch());
                    };
                    ([(ArgLoc::Stack(off), lo), (ArgLoc::Stack(off + 8), hi)], 2)
                }
                l => {
                    let Some(&p) = params.get(pi) else { return Err(mismatch()) };
                    ([(l, p), (l, p)], 1)
                }
            };
            pi += n;
            for &(l, p) in &slots[..n] {
                if self.c.uses[p.index()] == 0 {
                    continue;
                }
                let ty = self.ty(p);
                let rd = self.vreg(p);
                match l {
                    ArgLoc::Reg(preg) if !is_fpr(preg) && ty.is_float() => {
                        self.emit(MInst::MovToFpu { sz: ops::fsize(ty), rd, rn: Reg::preg(preg) });
                    }
                    ArgLoc::Reg(preg) => self.emit(copy_inst(ty, rd, Reg::preg(preg))),
                    ArgLoc::Stack(off) => {
                        self.c.uses_incoming_stack = true;
                        self.emit(MInst::Load { op: load_op(ty), rd, mem: AMode::InArg { off: off as i64 } });
                    }
                    _ => unreachable!(),
                }
            }
        }
        if pi != params.len() {
            return Err(mismatch());
        }
        Ok(())
    }

    /// AAPCS64 variadic definition: spills the argument registers the named
    /// parameters leave free to the register save area, and builds the
    /// `va_list` that `variadic_start` hands out (layout:
    /// [`crate::abi::VA_AREA_SIZE`]). The offsets count up to zero, where
    /// `va_arg` moves on to the stack.
    ///
    /// The vector registers are saved whatever the caller passes: AAPCS64
    /// has no count of them (the `al` of x86-64).
    fn save_aapcs_varargs(&mut self, named: crate::abi::NamedArgs, slot: u32) {
        use crate::abi::{VA_LIST_OFFSET, VA_VR_OFFSET};
        let at = |off: u32| AMode::Slot { slot, off: i64::from(off) };
        for i in named.gprs..8 {
            self.emit(MInst::Store { op: StoreOp::X64, rt: xr(i), mem: at(8 * u32::from(i)) });
        }
        for i in named.fprs..8 {
            self.emit(MInst::Store { op: StoreOp::Q128, rt: Reg::preg(crate::regs::v(i)), mem: at(VA_VR_OFFSET + 16 * u32::from(i)) });
        }
        let stack = self.new_int();
        self.incoming_stack_addr(stack, u64::from(named.stack.next_multiple_of(8)));
        let [gr_top, vr_top] = [VA_VR_OFFSET, VA_LIST_OFFSET].map(|end| {
            let rd = self.new_int();
            self.emit(MInst::StackAddr { rd, slot, off: i64::from(end) });
            rd
        });
        let [gr_offs, vr_offs] = [8 * (i32::from(named.gprs) - 8), 16 * (i32::from(named.fprs) - 8)]
            .map(|off| if off == 0 { zr() } else { self.load_const(Size::W, u64::from(off as u32)) });
        for (op, rt, field) in [
            (StoreOp::X64, stack, 0),
            (StoreOp::X64, gr_top, 8),
            (StoreOp::X64, vr_top, 16),
            (StoreOp::W32, gr_offs, 24),
            (StoreOp::W32, vr_offs, 28),
        ] {
            self.emit(MInst::Store { op, rt, mem: at(VA_LIST_OFFSET + field) });
        }
    }

    /// `rd` = address of byte `off` of the incoming stack arguments.
    fn incoming_stack_addr(&mut self, rd: Reg, off: u64) {
        let offset = off + 16; // saved fp and lr separate the arguments from fp
        self.c.uses_incoming_stack = true;
        self.c.reads_fp = true;
        if let Some((imm, lsl12)) = imm12(offset) {
            self.emit(MInst::AluRRImm12 { op: AluOp::Add, sz: Size::X, rd, rn: xr(29), imm, lsl12 });
        } else {
            let rm = self.load_const(Size::X, offset);
            self.emit(MInst::AluRRR { op: AluOp::Add, sz: Size::X, rd, rn: xr(29), rm });
        }
    }

    // ------------------------------------------------------- terminators

    /// Lowers a terminator; returns the block-argument range of the block.
    fn lower_terminator(&mut self, inst: Inst) -> R<(u32, u32)> {
        let f = self.f;
        let none = (self.c.args_pool.len() as u32, self.c.args_pool.len() as u32);
        match *f.inst(inst) {
            InstData::Jump { dest } => {
                let target = self.mblock(dest.block);
                // Sink single-use pure computations feeding only the jump
                // (e.g. `i + 1` computed at the top of a loop body) to just
                // before it: the old and new values then don't overlap and
                // the allocator can keep both in one register. Lower them
                // in their source order: the arguments' order is the header
                // parameter order, which is not the order that minimizes a
                // hot loop's recurrence when several updates feed a backedge.
                let mut fused: SmallVec<[Inst; 4]> = SmallVec::new();
                for k in 0..dest.args.len() {
                    let a = f.list(dest.args)[k];
                    // (No side effect may lie between `d` and the jump: `d`
                    // may itself fold loads.)
                    if let Some(d) = self.fusable(a, inst)
                        && f.num_results(d) == 1
                        && self.c.inst_color[d.index()] == self.c.inst_color[inst.index()]
                        && !matches!(f.inst(d), InstData::Iconst { .. } | InstData::Fconst { .. } | InstData::Vconst { .. })
                        && self.c.hoist_to[d.index()] == NONE
                    {
                        fused.push(d);
                    }
                }
                if fused.len() > 1 {
                    let block = Block::new(self.cur_block as usize);
                    let block_insts = f.block_insts(block);
                    fused.sort_by_key(|&d| block_insts.iter().position(|&x| x == d).unwrap_or(usize::MAX));
                }
                for d in fused {
                    self.c.fused[d.index()] = true;
                    self.lower_inst(d)?;
                }
                let a0 = self.c.args_pool.len() as u32;
                for k in 0..dest.args.len() {
                    let a = f.list(dest.args)[k];
                    let r = self.reg(a);
                    self.c.args_pool.push(r.as_vreg().unwrap());
                }
                let a1 = self.c.args_pool.len() as u32;
                self.emit(MInst::Jump { target });
                Ok((a0, a1))
            }
            InstData::Brif { cond, then_dest, else_dest } => {
                let t = self.edge_target(then_dest);
                let e = self.edge_target(else_dest);
                let kind = self.lower_cond(cond, inst);
                self.emit(MInst::CondBr { kind, taken: t, not_taken: e });
                Ok(none)
            }
            InstData::Switch { arg, table } => {
                self.lower_switch(arg, table);
                Ok(none)
            }
            InstData::Return { args } => {
                if let Some(call) = self.tail_call_candidate(inst, args) {
                    self.c.tail_call = Some(call);
                    return Ok(none);
                }
                let abi = classify(&f.sig, &[], self.platform)?;
                let mut uses = PRegSet::EMPTY;
                let mut moves: SmallVec<[(Reg, Reg, Type); 4]> = SmallVec::new();
                let vals = f.list(args);
                let mut vi = 0;
                for (k, loc) in abi.rets.iter().copied().enumerate() {
                    let regs: SmallVec<[PReg; 2]> = match loc {
                        ArgLoc::Reg(p) => smallvec::smallvec![p],
                        ArgLoc::RegPair(a, b) => smallvec::smallvec![a, b],
                        _ => return unsupported("stack return value"),
                    };
                    for p in regs {
                        let a = vals[vi];
                        vi += 1;
                        let ty = self.ty(a);
                        let ext = f.sig.returns[k].ext;
                        let r = if ty.is_int() && ty.bits() < 32 && ext != ArgExt::None {
                            self.ext32(a, ext == ArgExt::Sext)
                        } else {
                            self.reg(a)
                        };
                        moves.push((Reg::preg(p), r, ty));
                        uses.insert(p);
                    }
                }
                for (p, r, ty) in moves {
                    self.emit(copy_inst(ty, p, r));
                }
                let info = self.add_info(CallInfo { uses, ..Default::default() });
                self.emit(MInst::Ret { info });
                Ok(none)
            }
            InstData::Trap { code } => {
                // `call @panic; trap`: the trap only marks the end of the
                // block. (Codes that are a `brk` immediate are asked for.)
                let insts = f.block_insts(Block::new(self.cur_block as usize));
                let after_noreturn = self.decls.no_trap_after_noreturn
                    && code.0 < forge_ir::TRAP_BRK_IMM
                    && insts.len() >= 2
                    && self.never_returns(insts[insts.len() - 2], code.0 == 1);
                self.emit(MInst::Trap { code: code.0, after_noreturn });
                Ok(none)
            }
            InstData::Invoke { normal, unwind, action } => {
                let b = Block::new(self.cur_block as usize);
                let call = f.invoking_call(b).filter(|&c| match *f.inst(c) {
                    InstData::Call { callee, .. } => {
                        forge_codegen::legalize::func_id_libcall(callee).is_none()
                            && !self.decls.func(callee).name.starts_with("__forge_is_constant")
                    }
                    _ => true,
                });
                if !unwind.args.is_empty() || self.c.in_edges[unwind.block.index()] != 1 || call.is_none() {
                    return Err(CodegenError::Invalid("unwind edge is not split (forge_ir::unwind::split_unwind_edges)".into()));
                }
                let call = call.unwrap();
                let pad = self.mblock(unwind.block);
                // The normal edge gets a block of its own: the call ends
                // this one, so the allocator's view of the unwind edge is
                // the state right after the call.
                let target = self.mblock(normal.block);
                let id = self.new_mblock_id();
                let saved = std::mem::take(&mut self.c.cur);
                let sig = match *f.inst(call) {
                    InstData::Call { callee, .. } => &self.decls.func(callee).sig,
                    InstData::CallIndirect { sig, .. } => &f.sigs[sig.index()],
                    _ => unreachable!(),
                };
                let rets = self.ret_regs(&classify(sig, &[], self.platform)?)?;
                self.emit_call_results(call, &rets);
                let a0 = self.c.args_pool.len() as u32;
                for k in 0..normal.args.len() {
                    let a = f.list(normal.args)[k];
                    let r = self.reg(a);
                    self.c.args_pool.push(r.as_vreg().unwrap());
                }
                let a1 = self.c.args_pool.len() as u32;
                self.emit(MInst::Jump { target });
                self.push_aux(id, (a0, a1));
                self.c.cur = saved;
                self.c.invoke_call = Some(call);
                // The normal edge of a call that only unwinds leads to
                // the trap that says so.
                let to_unreachable = normal.args.is_empty() && matches!(*f.block_insts(normal.block), [t] if matches!(*f.inst(t), InstData::Trap { code } if code.0 == 1));
                let noreturn = self.decls.no_trap_after_noreturn && self.never_returns(call, to_unreachable);
                self.emit(MInst::Invoke { normal: id, pad, action, noreturn });
                Ok(none)
            }
            _ => Err(CodegenError::Invalid("block does not end in a terminator".into())),
        }
    }

    /// The direct or indirect call right before `ret` if it can become a tail
    /// call: the return passes the call's results through unchanged, both
    /// signatures return the same way, the callee takes no stack arguments,
    /// and no stack slot address can outlive the frame.
    fn tail_call_candidate(&self, ret: Inst, ret_args: ValueList) -> Option<Inst> {
        let f = self.f;
        if f.has_returns_twice {
            return None;
        }
        let block = Block::new(self.cur_block as usize);
        let insts = f.block_insts(block);
        let k = insts.iter().position(|&i| i == ret)?;
        let mut call_pos = k.checked_sub(1)?;
        if self.c.swift_tail && forge_codegen::tail_call::is_guaranteed(f, self.decls, insts[call_pos]) {
            // (`lower_call` refuses the ones that do not get here.)
            return self.c.hoisted[self.cur_block as usize].is_empty().then_some(insts[call_pos]);
        }
        if self.c.canary_slot.is_some() || crate::no_tail_calls() || self.c.stack_in != 0 || f.sig.call_conv == forge_ir::CallConv::Go {
            return None;
        }
        while matches!(*f.inst(insts[call_pos]), InstData::Unary { op: UnaryOp::NonNull, .. }) {
            call_pos = call_pos.checked_sub(1)?;
        }
        let call = insts[call_pos];
        if !self.c.hoisted[self.cur_block as usize].is_empty() {
            return None;
        }
        let lib_sig;
        let (sig, args) = match *f.inst(call) {
            InstData::Call { callee, args } => {
                // Calls the backend expands in place are not calls.
                if forge_codegen::legalize::func_id_libcall(callee).is_none()
                    && self.decls.func(callee).name.starts_with("__forge_")
                {
                    return None;
                }
                let sig = match forge_codegen::legalize::func_id_libcall(callee) {
                    Some(lc) => {
                        lib_sig = forge_codegen::legalize::libcall_signature(lc);
                        &lib_sig
                    }
                    None => &self.decls.func(callee).sig,
                };
                (sig, args)
            }
            InstData::CallIndirect { sig, args, .. } => (&f.sigs[sig.index()], args),
            _ => return None,
        };
        if sig.variadic_from.is_some() || sig.returns != f.sig.returns {
            return None;
        }
        let strip_nonnull = |mut v: Value| {
            loop {
                v = f.resolve(v);
                if let ValueDef::Result(d, 0) = f.value_def(v)
                    && let InstData::Unary { op: UnaryOp::NonNull, arg, .. } = *f.inst(d)
                {
                    v = arg;
                    continue;
                }
                return v;
            }
        };
        let results: SmallVec<[Value; 2]> = f.inst_results(call).collect();
        let ret_vals = f.list(ret_args);
        if ret_vals.len() != results.len() || !ret_vals.iter().zip(&results).all(|(&a, &r)| strip_nonnull(a) == r) {
            return None;
        }
        let nflat: usize = sig.params.iter().map(|p| if p.ty == Type::I128 { 2 } else { 1 }).sum();
        if nflat != f.list(args).len() {
            return None;
        }
        // The epilogue gives `x20` back as the function got it: the callee can
        // only have the function's own `swiftself` there. (That of a
        // `swifttailcc` function does not.)
        if !self.c.swift_tail
            && let Some(k) = sig.params.iter().position(|p| p.purpose == ArgPurpose::SwiftSelf)
            && self.own_swift_self() != Some(f.resolve(f.list(args)[sig.flat_index(k)]))
        {
            return None;
        }
        let abi = classify(sig, &[], self.platform).ok()?;
        let in_regs = |l: &ArgLoc| matches!(l, ArgLoc::Reg(_) | ArgLoc::RegPair(..));
        if abi.stack_size != 0 || !abi.args.iter().all(in_regs) || !abi.rets.iter().all(in_regs) {
            return None;
        }
        if self.c.has_stack_addr && forge_codegen::tail_call::stack_addr_escapes_to_tail_call(f, self.decls, block, call) {
            return None;
        }
        Some(call)
    }

    /// The `swiftself` parameter of this function.
    fn own_swift_self(&self) -> Option<Value> {
        let sig = &self.f.sig;
        let k = sig.params.iter().position(|p| p.purpose == ArgPurpose::SwiftSelf)?;
        self.f.block_params(self.f.entry_block()?).get(sig.flat_index(k)).copied()
    }

    fn add_info(&mut self, ci: CallInfo) -> u32 {
        self.c.call_infos.push(ci);
        if !self.f.locs.is_empty() {
            self.c.call_locs.resize(self.c.call_infos.len(), 0);
            *self.c.call_locs.last_mut().unwrap() = self.c.cur_loc;
        }
        (self.c.call_infos.len() - 1) as u32
    }

    /// At O0 an ABI boolean is often masked in the call block and
    /// immediately tested in its continuation. The normal same-block
    /// matcher cannot remove a definition that was already emitted.
    /// Decide before lowering either block and keep the original input
    /// live across the edge. A second use still needs the masked value.
    fn plan_bit_branches(&mut self) {
        for k in (0..self.c.order.len()).rev() {
            let b = self.c.order[k];
            let &[branch] = self.f.block_insts(b) else { continue };
            let InstData::Brif { cond, .. } = *self.f.inst(branch) else { continue };
            let cond = self.f.resolve(cond);
            if self.c.uses[cond.index()] != 1 {
                continue;
            }
            let Some(d) = self.f.value_inst(cond) else { continue };
            let InstData::Binary { op: BinaryOp::Band, args: [x, m] } = *self.f.inst(d) else { continue };
            let pred = Block(self.c.inst_block[d.index()]);
            let Some(t) = self.f.terminator(pred) else { continue };
            match *self.f.inst(t) {
                InstData::Jump { dest } | InstData::Invoke { normal: dest, .. } if dest.block == b => {}
                _ => continue,
            }
            let (x, m) = if self.iconst(m).is_some() { (x, m) } else { (m, x) };
            let Some(mask) = self.iconst(m) else { continue };
            if !mask.is_power_of_two() || self.ty(x).bits() > 64 || mask.trailing_zeros() >= self.ty(x).bits() {
                continue;
            }
            self.fuse(d);
            self.consume(m);
            self.c.bit_branches.push((branch, x, mask.trailing_zeros() as u8));
        }
    }

    /// Lowers the branch condition `cond` (an integer, nonzero = true).
    fn lower_cond(&mut self, cond: Value, user: Inst) -> CondBrKind {
        if let Some(&(branch, x, bit)) = self.c.bit_branches.last()
            && user == branch
        {
            self.c.bit_branches.pop();
            return CondBrKind::TestBit(self.reg(x), bit, true);
        }
        if let Some(k) = self.fuse_overflow_flag(cond, user) {
            return k;
        }
        if let Some(mut d) = self.fusable(cond, user) {
            // A widened comparison is nonzero exactly when the original
            // comparison is true. Rust niche discriminants often go through
            // a pointer-sized integer before the branch, especially at O0.
            if let InstData::Unary { op: UnaryOp::Uext | UnaryOp::Sext, arg, .. } = *self.f.inst(d)
                && let Some(cmp) = self.fusable(arg, d)
                && matches!(self.f.inst(cmp), InstData::Icmp { .. } | InstData::Fcmp { .. })
            {
                self.fuse(d);
                d = cmp;
            }
            if let Some(c) = self.compare_flags(d, true) {
                self.fuse(d);
                return CondBrKind::Cond(c);
            }
            match *self.f.inst(d) {
                InstData::Icmp { cc, args } => {
                    self.fuse(d);
                    return self.lower_icmp_branch(cc, args[0], args[1], d);
                }
                InstData::Fcmp { cc, args } => {
                    self.fuse(d);
                    let c = self.emit_fcmp(cc, args[0], args[1]);
                    return CondBrKind::Cond(c);
                }
                // brif (x & (1 << k)): tbnz.
                InstData::Binary { op: BinaryOp::Band, args: [x, m] } => {
                    let (x, m) = if self.iconst(m).is_some() { (x, m) } else { (m, x) };
                    if let Some(k) = self.iconst(m)
                        && k.is_power_of_two()
                        && (k.trailing_zeros()) < self.ty(x).bits()
                    {
                        self.fuse(d);
                        self.consume(m);
                        let (r, bit) = self.bit_source(x, k.trailing_zeros(), d);
                        return CondBrKind::TestBit(r, bit, true);
                    }
                    if let Some(r) = self.var_bit(d, [x, m]) {
                        return CondBrKind::TestBit(r, 0, true);
                    }
                    if self.tst_of(cond, Some(user), true) {
                        return CondBrKind::Cond(Cond::Ne);
                    }
                }
                // Wave 31 Pillar 3 (`wave31_forge_zero_risk.lean` T20–T26, G3.1–G3.5):
                // Invert `brif (bxor(bool, 1))` directly into `b.!cc` / `cbz` instead
                // of materializing `cset; eor #1; cbnz`; also fuse general `bxor`/`isub`
                // into `cmp` (`x != y`) when `cmp_ok` holds.
                InstData::Binary { op: BinaryOp::Bxor, args: [x, y] } if self.ty(x).bits() <= 64 => {
                    let one_pair = if self.iconst(y) == Some(1) {
                        Some((x, y))
                    } else if self.iconst(x) == Some(1) {
                        Some((y, x))
                    } else {
                        None
                    };
                    if let Some((v, one)) = one_pair {
                        // (i) Single-use fusable `Icmp`/`Fcmp`: fuse both and invert.
                        if let Some(vi) = self.fusable(v, d) {
                            match *self.f.inst(vi) {
                                InstData::Icmp { cc, args } => {
                                    self.fuse(d);
                                    self.fuse(vi);
                                    self.consume(one);
                                    return self.lower_icmp_branch(cc.inverse(), args[0], args[1], vi);
                                }
                                InstData::Fcmp { cc, args } => {
                                    self.fuse(d);
                                    self.fuse(vi);
                                    self.consume(one);
                                    let c = self.emit_fcmp(cc, args[0], args[1]);
                                    debug_assert!(c != Cond::Al);
                                    return CondBrKind::Cond(c.invert());
                                }
                                _ => {}
                            }
                        }
                        // (iv) Known 0/1 boolean (including multi-use `Icmp`/`Fcmp`) with
                        // provably zero upper bits: `cbz v` (saves `eor #1`).
                        let bits = self.ty(v).bits();
                        let full = bits == 64;
                        if self.known_width(v, full, WIDTH_DEPTH) <= 1 {
                            self.fuse(d);
                            self.consume(one);
                            let sz = if full { Size::X } else { Size::W };
                            return CondBrKind::Zero(self.reg(v), sz);
                        }
                    }
                    // (v) General `x ^ y != 0` -> `x != y` when `cmp_ok` (G3.5).
                    let bits = self.ty(x).bits();
                    let sz = if bits == 64 { Size::X } else { Size::W };
                    let cmp_ok = |val: Value| match self.iconst(val) {
                        None => true,
                        Some(c) => {
                            let cv = if bits == 32 { (c as u32 as i32) as i64 } else { c as i64 };
                            imm12(cv as u64).is_some()
                                || (cv != i64::MIN && imm12(cv.wrapping_neg() as u64).is_some())
                                || logical_imm(c, sz.bits()).is_none()
                        }
                    };
                    if cmp_ok(x) && cmp_ok(y) {
                        self.fuse(d);
                        return self.lower_icmp_branch(IntCC::Ne, x, y, d);
                    }
                }
                InstData::Binary { op: BinaryOp::Isub, args: [x, y] } if self.ty(x).bits() <= 64 => {
                    self.fuse(d);
                    return self.lower_icmp_branch(IntCC::Ne, x, y, d);
                }
                _ => {}
            }
        }
        // A compare whose other uses all compare again (selects on it): so
        // does the branch, and the 0/1 value is never made.
        let cv = self.f.resolve(cond);
        if self.recomparable(cv, user)
            && let Some(d) = self.f.value_inst(cv)
        {
            match *self.f.inst(d) {
                InstData::Icmp { cc, args } => {
                    self.recompare(cv, args);
                    return self.lower_icmp_branch(cc, args[0], args[1], d);
                }
                InstData::Fcmp { cc, args } => {
                    self.recompare(cv, args);
                    return CondBrKind::Cond(self.emit_fcmp(cc, args[0], args[1]));
                }
                _ => {}
            }
        }
        if let Some(kind) = self.shared_bit_test(IntCC::Ne, cond, None) {
            return kind;
        }
        self.test_nonzero(cond, user)
    }

    /// The overflow operation whose flag is `cond`, when it can be computed
    /// right at `at` (which reads the flags): same block, the flag's only
    /// use, and its value result unused before `at` (`at` itself may read
    /// it). `at` must be lowered at its own place: not an instruction sunk
    /// into a later one (`fused`, as a `jump` does with its arguments),
    /// where the value would be defined after instructions that read it.
    fn overflow_flag_at(&self, cond: Value, at: Inst) -> Option<Inst> {
        let f = self.f;
        let cond = f.resolve(cond);
        let ValueDef::Result(d, 1) = f.value_def(cond) else { return None };
        if !matches!(f.inst(d), InstData::Overflow { .. })
            || self.c.inst_block[d.index()] != self.c.inst_block[at.index()]
            || self.c.uses[cond.index()] != 1
            || self.c.fused[d.index()]
            || self.c.fused[at.index()]
        {
            return None;
        }
        let val = f.result(d, 0);
        let insts = f.block_insts(Block(self.c.inst_block[d.index()]));
        let pos = insts.iter().position(|&i| i == d)?;
        for &i in &insts[pos + 1..] {
            if i == at {
                return Some(d);
            }
            let mut used = false;
            f.for_each_arg(i, |v| used |= f.resolve(v) == val);
            if used {
                return None;
            }
        }
        None
    }

    /// Takes the overflow operation `d` (from `overflow_flag_at`) out of
    /// its place: it is lowered here, and its flag is not made.
    fn take_overflow(&mut self, d: Inst) -> (OverflowOp, [Value; 2]) {
        let InstData::Overflow { op, args } = *self.f.inst(d) else { unreachable!() };
        self.c.fused[d.index()] = true;
        let flag = self.f.result(d, 1);
        self.c.uses[flag.index()] = 0;
        (op, args)
    }

    /// Emits the overflow operation `d` (from `overflow_flag_at`) here;
    /// returns the condition that is true on overflow.
    fn overflow_flags(&mut self, d: Inst) -> Cond {
        let (op, args) = self.take_overflow(d);
        self.emit_overflow(d, op, args[0], args[1])
    }

    /// `brif (overflow flag)`: compute the overflow op at the branch and
    /// branch on the flags directly (b.vs / b.hs / ...), when the op's value
    /// result is not used between the op and the branch.
    fn fuse_overflow_flag(&mut self, cond: Value, user: Inst) -> Option<CondBrKind> {
        let d = self.overflow_flag_at(cond, user)?;
        let (op, args) = self.take_overflow(d);
        // A 64-bit unsigned product overflows when its high half is not
        // zero: `cbnz` on it, no compare.
        if op == OverflowOp::Umul && self.ty(args[0]).bits() == 64 {
            let hi = self.emit_umul64_high(d, args[0], args[1]);
            return Some(CondBrKind::NotZero(hi, Size::X));
        }
        Some(CondBrKind::Cond(self.emit_overflow(d, op, args[0], args[1])))
    }

    /// `x & (1 << n)` with a variable `n`, tested against zero: bit 0 of
    /// `x >> n` (a bitmap's `data[i / 32] & (1 << i % 32)`: `lsr; tbz`,
    /// not `mov #1; lsl; and; cbz`). Fuses the `band` and the shift and
    /// returns the register of `x >> n`.
    fn var_bit(&mut self, band: Inst, args: [Value; 2]) -> Option<Reg> {
        let ty = self.ty(args[0]);
        if !matches!(ty, Type::I32 | Type::I64) {
            return None;
        }
        for (x, m) in [(args[0], args[1]), (args[1], args[0])] {
            if let Some(s) = self.fusable(m, band)
                && let InstData::Binary { op: BinaryOp::Ishl, args: [one, n] } = *self.f.inst(s)
                && self.iconst(one) == Some(1)
            {
                self.fuse(band);
                self.fuse(s);
                self.consume(one);
                let rn = self.reg(x);
                let rm = self.reg(n);
                let t = self.new_int();
                self.emit(MInst::AluRRR { op: AluOp::Lsrv, sz: size_of(ty), rd: t, rn, rm });
                return Some(t);
            }
        }
        None
    }

    /// Bit `j` of `x` (read by the `and` `user`, already fused), as a
    /// register and a bit to test: through a right shift by a constant that
    /// only feeds the `and`, bit `j + k` of the value shifted (`(x >> 62) &
    /// 1` is bit 62 of `x`: `tbnz x, #62` or `tst x, #(1 << 62)`, not `ubfx`
    /// and a test). Only while `j + k` is inside the type: above it, a
    /// logical shift brings in zeros and an arithmetic one the sign. (The
    /// register's bits above a narrow type are undefined: those below are
    /// not.)
    fn bit_source(&mut self, x: Value, j: u32, user: Inst) -> (Reg, u8) {
        let bits = self.ty(x).bits();
        if let Some(s) = self.fusable(x, user)
            && let InstData::Binary { op: BinaryOp::Ushr | BinaryOp::Sshr, args: [y, n] } = *self.f.inst(s)
            && let Some(k) = self.iconst(n)
            && let k = (k & (bits as u64 - 1)) as u32
            && j + k < bits
        {
            self.fuse(s);
            self.consume(n);
            let r = self.reg(y);
            return (r, (j + k) as u8);
        }
        (self.reg_for_bits(x, 1u64 << j), j as u8)
    }

    /// `(x & m) cc 0` (`a cc b`): `tst`/`bics`, which sets N, Z, and V=0 as
    /// `cmp (x & m), #0` does (so Eq/Ne always agree, and for 32/64-bit values
    /// signed Slt/Sge/Sgt/Sle also agree). Returns the condition, or None when
    /// not fusable.
    fn tst_and(&mut self, cc: IntCC, a: Value, b: Value, user: Option<Inst>) -> Option<Cond> {
        let z_only = matches!(cc, IntCC::Eq | IntCC::Ne);
        let ok_cc = z_only || (self.ty(a).bits() >= 32 && matches!(cc, IntCC::Slt | IntCC::Sge | IntCC::Sgt | IntCC::Sle));
        if !ok_cc || self.iconst(b) != Some(0) || !self.tst_of(a, user, z_only) {
            return None;
        }
        self.consume(b);
        Some(int_cond(cc))
    }

    /// Emit `tst` (`ands zr`) or `bics zr` for an AND used as a condition.
    /// `z_only` is true when only the Z flag is read (`eq`/`ne`), allowing
    /// `bit_source` to shift a single-bit test to a different bit position.
    /// A register test of a narrow type needs at least one operand with the
    /// upper bits clear; for `bics` (or a shifted `tst`) the non-inverted /
    /// unshifted operand itself must be zero-extended.
    fn tst_of(&mut self, a: Value, user: Option<Inst>, z_only: bool) -> bool {
        let ty = self.ty(a);
        let bits = ty.bits();
        if bits > 64 {
            return false;
        }
        let a = self.f.resolve(a);
        let Some(d) = self.f.value_inst(a) else { return false };
        if self.c.inst_block[d.index()] != self.cur_block || self.c.fused[d.index()] {
            return false;
        }
        let InstData::Binary { op: BinaryOp::Band, args } = *self.f.inst(d) else { return false };
        let (x, m) = if self.iconst(args[0]).is_some() { (args[1], args[0]) } else { (args[0], args[1]) };
        let sz = if bits == 64 { Size::X } else { Size::W };
        let single = user.is_some_and(|u| self.fusable(a, u) == Some(d));
        if let Some(mask) = self.iconst(m)
            && let Some(imm) = logical_imm(mask, sz.bits())
        {
            if single {
                self.fuse(d);
                self.consume(m);
            } else {
                // A repeated compare can read the source directly each
                // time. DCE drops the AND when all uses do so.
                self.consume(a);
                self.c.uses[self.f.resolve(x).index()] += 1;
            }
            let (rn, bits) = if z_only && single && mask.is_power_of_two() {
                let (rn, bit) = self.bit_source(x, mask.trailing_zeros(), d);
                (rn, logical_imm(1u64 << bit, sz.bits()).unwrap())
            } else {
                (self.reg_for_bits(x, mask), imm)
            };
            self.emit(MInst::AluRRImmLogic { op: AluOp::Ands, sz, rd: zr(), rn, bits });
            return true;
        }
        if single {
            // `(p & ~q) cc 0` -> `bics zr, p, q{, shift/ror #k}`.
            // Narrow guard: the NON-INVERTED operand `p` MUST be zero-extended
            // (upper bits of `~q` become 1, letting dirty upper bits of `p` survive).
            for (p, q) in [(x, m), (m, x)] {
                if (bits >= 32 || self.known_zext32(p))
                    && let Some(db) = self.fusable(q, d)
                    && let InstData::Unary { op: UnaryOp::Bnot, arg, .. } = *self.f.inst(db)
                {
                    self.fuse(d);
                    self.fuse(db);
                    let rn = self.logic_operand(BinaryOp::Band, p, ty);
                    if let Some((rm, shift, amt)) = self.shifted_operand(arg, db, ty) {
                        self.emit(MInst::AluRRRShift { op: AluOp::Bics, sz, rd: zr(), rn, rm, shift, amt });
                    } else if let Some((rm, amt)) = self.rotated_operand(arg, db, ty) {
                        self.emit(MInst::AluRRRShift { op: AluOp::Bics, sz, rd: zr(), rn, rm, shift: ShiftOp::Ror, amt });
                    } else {
                        let rm = self.reg(arg);
                        self.emit(MInst::AluRRR { op: AluOp::Bics, sz, rd: zr(), rn, rm });
                    }
                    return true;
                }
            }
            // `(p & shift/ror(q, #k)) cc 0` -> `tst p, q, shift/ror #k`.
            for (p, q) in [(x, m), (m, x)] {
                if bits >= 32 || self.known_zext32(p) {
                    if let Some((rm, shift, amt)) = self.shifted_operand(q, d, ty) {
                        self.fuse(d);
                        let rn = self.logic_operand(BinaryOp::Band, p, ty);
                        self.emit(MInst::AluRRRShift { op: AluOp::Ands, sz, rd: zr(), rn, rm, shift, amt });
                        return true;
                    }
                    if let Some((rm, amt)) = self.rotated_operand(q, d, ty) {
                        self.fuse(d);
                        let rn = self.logic_operand(BinaryOp::Band, p, ty);
                        self.emit(MInst::AluRRRShift { op: AluOp::Ands, sz, rd: zr(), rn, rm, shift: ShiftOp::Ror, amt });
                        return true;
                    }
                }
            }
            if bits >= 32 || self.known_zext32(x) || self.known_zext32(m) {
                self.fuse(d);
                let rn = self.reg(x);
                let rm = self.reg(m);
                self.emit(MInst::AluRRR { op: AluOp::Ands, sz, rd: zr(), rn, rm });
                return true;
            }
        }
        false
    }

    /// `icmp ne (x & (1 << j)), 0` as a value, the `and` only feeding it:
    /// the bit itself, one `ubfx` (through [`Self::bit_source`]), instead of
    /// a test and `cset`. Returns false (nothing fused or emitted) when the
    /// compare is not one.
    pub(super) fn bit_value(&mut self, cc: IntCC, args: [Value; 2], rd: Reg, icmp: Inst) -> bool {
        if cc != IntCC::Ne {
            return false;
        }
        let (a, b) = if self.iconst(args[1]) == Some(0) { (args[0], args[1]) } else { (args[1], args[0]) };
        if self.iconst(b) != Some(0) || self.ty(a).bits() > 64 {
            return false;
        }
        let a_res = self.f.resolve(a);
        let Some(d) = self.f.value_inst(a_res) else { return false };
        if self.c.inst_block[d.index()] != self.cur_block || self.c.fused[d.index()] {
            return false;
        }
        let single = self.fusable(a, icmp) == Some(d);
        let InstData::Binary { op: BinaryOp::Band, args: band } = *self.f.inst(d) else { return false };
        let (x, m) = if self.iconst(band[1]).is_some() { (band[0], band[1]) } else { (band[1], band[0]) };
        let Some(mask) = self.iconst(m) else { return false };
        if !mask.is_power_of_two() || mask.trailing_zeros() >= self.ty(a).bits() {
            return false;
        }
        if !single && self.iconst(x).is_some() {
            return false;
        }
        let (rn, bit) = if single {
            self.fuse(d);
            self.consume(b);
            self.consume(m);
            self.bit_source(x, mask.trailing_zeros(), d)
        } else {
            self.consume(b);
            self.consume(a);
            let xr = self.f.resolve(x);
            self.c.uses[xr.index()] += 1;
            (self.reg(xr), mask.trailing_zeros() as u8)
        };
        // 0 or 1 in the whole register, as a compare's `cset` leaves it.
        let sz = if bit >= 32 { Size::X } else { Size::W };
        self.emit(MInst::Bfm { signed: false, sz, rd, rn, immr: bit, imms: bit });
        true
    }

    /// Emits `tst` for a narrow (`i8`/`i16`) equality/inequality test against
    /// zero, folding a fusable `trunc(ushr(x, k))` into `tst x, #(mask << k)`.
    fn emit_narrow_tst_zero(&mut self, v: Value, bits: u32, user: Option<Inst>) {
        if let Some(u) = user
            && let Some(d) = self.fusable(v, u)
            && let InstData::Unary { op: UnaryOp::Trunc, arg, .. } = *self.f.inst(d)
            && let Some(d2) = self.fusable(arg, d)
            && let InstData::Binary { op: BinaryOp::Ushr, args: [x, shift] } = *self.f.inst(d2)
            && let Some(k) = self.iconst(shift)
        {
            let xty = self.ty(x);
            let xbits = xty.bits();
            if matches!(xbits, 32 | 64)
                && k < xbits as u64
                && k + bits as u64 <= xbits as u64
                && let Some(imm) = logical_imm(((1u64 << bits) - 1) << k, xbits)
            {
                self.fuse(d);
                self.fuse(d2);
                self.consume(shift);
                let rn = self.reg(x);
                self.emit(MInst::AluRRImmLogic { op: AluOp::Ands, sz: size_of(xty), rd: zr(), rn, bits: imm });
                return;
            }
        }
        let r = self.reg(v);
        let mask = logical_imm((1u64 << bits) - 1, 32).unwrap();
        self.emit(MInst::AluRRImmLogic { op: AluOp::Ands, sz: Size::W, rd: zr(), rn: r, bits: mask });
    }

    fn test_nonzero(&mut self, v: Value, user: Inst) -> CondBrKind {
        let ty = self.ty(v);
        match ty.bits() {
            64 => CondBrKind::NotZero(self.reg(v), Size::X),
            32 => CondBrKind::NotZero(self.reg(v), Size::W),
            _ if self.known_zext32(v) => CondBrKind::NotZero(self.reg(v), Size::W),
            bits => {
                self.emit_narrow_tst_zero(v, bits, Some(user));
                CondBrKind::Cond(Cond::Ne)
            }
        }
    }

    fn lower_icmp_branch(&mut self, cc: IntCC, a: Value, b: Value, icmp: Inst) -> CondBrKind {
        let ty = self.ty(a);
        let bits = ty.bits();
        let (mut a, mut b, mut cc) = (a, b, cc);
        if self.iconst(a).is_some() && self.iconst(b).is_none() {
            std::mem::swap(&mut a, &mut b);
            cc = cc.swap();
        }
        // Allocation-size checks use isize::MAX rounded down to the
        // element's alignment. No aligned product lies in that gap.
        if matches!(bits, 32 | 64) && matches!(cc, IntCC::Ugt | IntCC::Ule)
            && let Some(limit) = self.iconst(b)
            && self.is_sign_boundary(a, limit, bits)
        {
            self.consume(b);
            let r = self.reg(a);
            return CondBrKind::TestBit(r, (bits - 1) as u8, cc == IntCC::Ugt);
        }
        if let Some(0) = self.iconst(b) {
            if bits >= 32 {
                let sz = size_of(ty);
                match cc {
                    IntCC::Eq | IntCC::Ne => {
                        // tbz/tbnz for single-bit masks.
                        if let Some(d) = self.fusable(a, icmp) {
                            match *self.f.inst(d) {
                                InstData::Binary { op: BinaryOp::Band, args } => {
                                    let (x, m) = if self.iconst(args[1]).is_some() { (args[0], args[1]) } else { (args[1], args[0]) };
                                    if let Some(mask) = self.iconst(m)
                                        && mask.is_power_of_two()
                                    {
                                        self.fuse(d);
                                        self.consume(b);
                                        self.consume(m);
                                        let (r, bit) = self.bit_source(x, mask.trailing_zeros(), d);
                                        return CondBrKind::TestBit(r, bit, cc == IntCC::Ne);
                                    }
                                    if let Some(r) = self.var_bit(d, args) {
                                        self.consume(b);
                                        return CondBrKind::TestBit(r, 0, cc == IntCC::Ne);
                                    }
                                    if self.tst_and(cc, a, b, Some(icmp)).is_some() {
                                        return CondBrKind::Cond(int_cond(cc));
                                    }
                                }
                                // `(x ^ y) ==/!= 0` is `x ==/!= y`: avoids a temp register
                                // and enables `cmp #imm12` / `fuse_ccmp`. Keep `eor + cbz`
                                // when one side is a non-imm12 logical immediate (2 insns).
                                InstData::Binary { op: BinaryOp::Bxor, args: [x, y] } => {
                                    let cmp_ok = |v: Value| match self.iconst(v) {
                                        None => true,
                                        Some(c) => {
                                            let cv = if bits == 32 { (c as u32 as i32) as i64 } else { c as i64 };
                                            imm12(cv as u64).is_some()
                                                || (cv != i64::MIN && imm12(cv.wrapping_neg() as u64).is_some())
                                                || logical_imm(c, sz.bits()).is_none()
                                        }
                                    };
                                    if cmp_ok(x) && cmp_ok(y) {
                                        self.fuse(d);
                                        self.consume(b);
                                        let c = self.emit_icmp(cc, x, y, Some(d));
                                        return CondBrKind::Cond(c);
                                    }
                                }
                                _ => {}
                            }
                        }
                        if let Some(kind) = self.shared_bit_test(cc, a, Some(b)) {
                            return kind;
                        }
                        self.consume(b);
                        let r = self.reg(a);
                        return if cc == IntCC::Eq { CondBrKind::Zero(r, sz) } else { CondBrKind::NotZero(r, sz) };
                    }
                    IntCC::Slt | IntCC::Sge => {
                        if let Some(d) = self.fusable(a, icmp)
                            && let InstData::Unary { op: UnaryOp::Sext, arg, .. } = *self.f.inst(d)
                        {
                            self.fuse(d);
                            self.consume(b);
                            let r = self.reg(arg);
                            let fb = self.ty(arg).bits();
                            return CondBrKind::TestBit(r, (fb - 1) as u8, cc == IntCC::Slt);
                        }
                        self.consume(b);
                        let r = self.reg(a);
                        return CondBrKind::TestBit(r, (bits - 1) as u8, cc == IntCC::Slt);
                    }
                    _ => {}
                }
            } else if matches!(cc, IntCC::Eq | IntCC::Ne) {
                // Narrow compare against zero: test the low bits.
                if let Some(d) = self.fusable(a, icmp)
                    && let InstData::Binary { op: BinaryOp::Band, args } = *self.f.inst(d)
                {
                    let (x, m) = if self.iconst(args[1]).is_some() { (args[0], args[1]) } else { (args[1], args[0]) };
                    if let Some(mask) = self.iconst(m)
                        && mask.is_power_of_two()
                    {
                        self.fuse(d);
                        self.consume(b);
                        self.consume(m);
                        let (r, bit) = self.bit_source(x, mask.trailing_zeros(), d);
                        return CondBrKind::TestBit(r, bit, cc == IntCC::Ne);
                    }
                    if self.tst_and(cc, a, b, Some(icmp)).is_some() {
                        return CondBrKind::Cond(int_cond(cc));
                    }
                }
                if let Some(kind) = self.shared_bit_test(cc, a, Some(b)) {
                    return kind;
                }
                self.consume(b);
                if self.known_zext32(a) {
                    let r = self.reg(a);
                    return if cc == IntCC::Eq { CondBrKind::Zero(r, Size::W) } else { CondBrKind::NotZero(r, Size::W) };
                }
                self.emit_narrow_tst_zero(a, bits, Some(icmp));
                return CondBrKind::Cond(int_cond(cc));
            } else if matches!(cc, IntCC::Slt | IntCC::Sge) {
                self.consume(b);
                let r = self.reg(a);
                return CondBrKind::TestBit(r, (bits - 1) as u8, cc == IntCC::Slt);
            }
        }
        let c = self.emit_icmp(cc, a, b, Some(icmp));
        CondBrKind::Cond(c)
    }

    /// `(x & (1 << j)) ==/!= 0` (or a branch on `x & (1 << j)` itself, `b`
    /// `None`) where the `and` stays (it has other uses,
    /// so it does not fold into the branch): `tbz` / `tbnz` on bit `j` of
    /// `x` instead of `cbz` / `cbnz` on the `and`'s result. Same count, but
    /// the branch no longer waits for the `and`, and the `and` dies when
    /// its other uses also read `x` (machine DCE). Only an `and` of this
    /// block (`x` then lives no further than it did), never `ands` (it is
    /// not an IR operation: no flags are involved). `tbz` reaches ±32 KiB;
    /// the emitter turns a test whose target is further into an inverted
    /// test around a `b` (`far_tests`).
    fn shared_bit_test(&mut self, cc: IntCC, a: Value, b: Option<Value>) -> Option<CondBrKind> {
        if !crate::narrow_peephole() {
            return None;
        }
        let a = self.f.resolve(a);
        let d = self.f.value_inst(a)?;
        if self.c.inst_block[d.index()] != self.cur_block || self.c.fused[d.index()] {
            return None;
        }
        let (band_d, band_bits, nonzero) = match *self.f.inst(d) {
            InstData::Binary { op: BinaryOp::Band, .. } => (d, self.ty(a).bits(), cc == IntCC::Ne),
            InstData::Icmp { cc: icc @ (IntCC::Eq | IntCC::Ne), args } => {
                let (lhs, rhs) = if self.iconst(args[1]) == Some(0) { (args[0], args[1]) } else { (args[1], args[0]) };
                if self.iconst(rhs) != Some(0) {
                    return None;
                }
                let lr = self.f.resolve(lhs);
                let bd = self.f.value_inst(lr)?;
                if self.c.inst_block[bd.index()] != self.cur_block || self.c.fused[bd.index()] {
                    return None;
                }
                (bd, self.ty(lr).bits(), (cc == IntCC::Ne) == (icc == IntCC::Ne))
            }
            _ => return None,
        };
        let InstData::Binary { op: BinaryOp::Band, args } = *self.f.inst(band_d) else { return None };
        let (x, m) = if self.iconst(args[1]).is_some() { (args[0], args[1]) } else { (args[1], args[0]) };
        let mask = self.iconst(m)?;
        if !mask.is_power_of_two() || mask.trailing_zeros() >= band_bits || self.iconst(x).is_some() {
            return None;
        }
        if let Some(b) = b {
            self.consume(b);
        }
        self.consume(a);
        let x = self.f.resolve(x);
        self.c.uses[x.index()] += 1;
        let r = self.reg(x);
        Some(CondBrKind::TestBit(r, mask.trailing_zeros() as u8, nonzero))
    }

    /// Is `v > limit` (unsigned) exactly a test of v's sign bit?
    fn is_sign_boundary(&self, v: Value, limit: u64, bits: u32) -> bool {
        let max = (1u64 << (bits - 1)) - 1;
        if limit >= max {
            return limit == max;
        }
        let ValueDef::Result(i, 0) = self.f.value_def(self.f.resolve(v)) else { return false };
        let zeros = match *self.f.inst(i) {
            InstData::Binary { op: BinaryOp::Ishl, args: [_, n] } => {
                let Some(k) = self.iconst(n) else { return false };
                k as u32 & (bits - 1)
            }
            InstData::Binary { op: BinaryOp::Imul | BinaryOp::Band, args: [a, b] }
            | InstData::Overflow { op: OverflowOp::Umul | OverflowOp::Smul, args: [a, b] } => {
                let Some(k) = self.iconst(a).or_else(|| self.iconst(b)) else { return false };
                k.trailing_zeros().min(bits - 1)
            }
            _ => return false,
        };
        (max - limit) >> zeros == 0
    }

    /// Emits a flag-setting comparison for `a cc b`; returns the condition.
    fn emit_icmp(&mut self, cc: IntCC, a: Value, b: Value, user: Option<Inst>) -> Cond {
        self.emit_icmp_flags(cc, a, b, user, false)
    }

    /// [`Self::emit_icmp`]; with `exact`, the flags are those of `cmp a, b`
    /// (or `cmp b, a` when a constant `a` moves second) and the condition is
    /// `int_cond` of the predicate, so the caller can read other conditions
    /// of the same compare off them (a three-way comparison reads `<` next to
    /// `>`). Without it a constant may turn the compare into a test of other
    /// bits (`x >u 0xffff` is `tst x, #~0xffff`, `ne`).
    fn emit_icmp_flags(&mut self, cc: IntCC, a: Value, b: Value, user: Option<Inst>, exact: bool) -> Cond {
        let mut ty = self.ty(a);
        let (mut a, mut b, mut cc) = (a, b, cc);
        if self.iconst(a).is_some() && self.iconst(b).is_none() {
            std::mem::swap(&mut a, &mut b);
            cc = cc.swap();
        }
        let signed = cc.is_signed();
        // The instruction reading `a` (for what folds into it).
        let mut a_user = user;
        // An unsigned compare of a zero-extended word with a constant that
        // fits the word compares the word: no extension to make
        // (`sid as usize > MAX`).
        if !exact
            && ty == Type::I64
            && !signed
            && self.iconst(b).is_some_and(|k| k <= u32::MAX as u64)
            && let Some(u) = user
            && let Some(d) = self.fusable(a, u)
            && let InstData::Unary { op: UnaryOp::Uext, arg, .. } = *self.f.inst(d)
            && self.ty(arg) == Type::I32
        {
            self.fuse(d);
            a = arg;
            ty = Type::I32;
            a_user = Some(d);
        }
        // `(x & m) ==/!= 0`: `tst x, #m`.
        if !exact
            && let Some(c) = self.tst_and(cc, a, b, a_user)
        {
            return c;
        }
        // `(x ^ y) ==/!= 0`: `cmp x, y` (saves the `eor`).
        if !exact
            && matches!(cc, IntCC::Eq | IntCC::Ne)
            && self.iconst(b) == Some(0)
            && let Some(u) = a_user
            && let Some(d) = self.fusable(a, u)
            && let InstData::Binary { op: BinaryOp::Bxor, args: [x, y] } = *self.f.inst(d)
        {
            self.fuse(d);
            self.consume(b);
            return self.emit_icmp_flags(cc, x, y, Some(d), false);
        }
        let bits = ty.bits();
        if bits >= 32 {
            let sz = size_of(ty);
            // Above the largest signed value: negative.
            if !exact && matches!(cc, IntCC::Ugt | IntCC::Ule) && self.iconst(b) == Some((1u64 << (bits - 1)) - 1) {
                self.consume(b);
                let rn = self.reg(a);
                self.emit(MInst::AluRRImm12 { op: AluOp::Subs, sz, rd: zr(), rn, imm: 0, lsl12: false });
                return if cc == IntCC::Ugt { Cond::Lt } else { Cond::Ge };
            }
            if let Some(c) = self.iconst(b) {
                let rn = self.reg(a);
                let cv = if bits == 32 { (c as u32 as i32) as i64 } else { c as i64 };
                if let Some((imm, lsl12)) = imm12(cv as u64) {
                    self.consume(b);
                    self.emit(MInst::AluRRImm12 { op: AluOp::Subs, sz, rd: zr(), rn, imm, lsl12 });
                    return int_cond(cc);
                }
                if cv != i64::MIN
                    && let Some((imm, lsl12)) = imm12(cv.wrapping_neg() as u64)
                {
                    self.consume(b);
                    self.emit(MInst::AluRRImm12 { op: AluOp::Adds, sz, rd: zr(), rn, imm, lsl12 });
                    return int_cond(cc);
                }
                // Against a power of two (or one less) that `cmp` cannot
                // encode: a test of the bits above it, with no constant
                // to make.
                let full = if bits == 32 { 0xffff_ffff } else { u64::MAX };
                let c = c & full;
                let above = match cc {
                    _ if exact => None,
                    IntCC::Ugt | IntCC::Ule if c != full && (c + 1).is_power_of_two() => Some(!c & full),
                    IntCC::Uge | IntCC::Ult if c.is_power_of_two() => Some(!(c - 1) & full),
                    _ => None,
                };
                if let Some(m) = above
                    && let Some(mask) = logical_imm(m, bits)
                {
                    self.consume(b);
                    self.emit(MInst::AluRRImmLogic { op: AluOp::Ands, sz, rd: zr(), rn, bits: mask });
                    return if matches!(cc, IntCC::Ugt | IntCC::Uge) { Cond::Ne } else { Cond::Eq };
                }
                let rm = self.reg(b);
                self.emit(MInst::AluRRR { op: AluOp::Subs, sz, rd: zr(), rn, rm });
                return int_cond(cc);
            }
            // Shifted / extended second operand (swap if the first operand is
            // the shifted one so the shift still folds into `cmp`).
            if let Some(u) = user
                && let Some((rm, shift, amt)) = self.shifted_operand(b, u, ty)
            {
                let rn = self.reg(a);
                self.emit(MInst::AluRRRShift { op: AluOp::Subs, sz, rd: zr(), rn, rm, shift, amt });
                return int_cond(cc);
            }
            if !exact
                && let Some(u) = a_user
                && let Some((rm, shift, amt)) = self.shifted_operand(a, u, ty)
            {
                let rn_b = self.reg(b);
                self.emit(MInst::AluRRRShift { op: AluOp::Subs, sz, rd: zr(), rn: rn_b, rm, shift, amt });
                return int_cond(cc.swap());
            }
            let rn = self.reg(a);
            let rm = self.reg(b);
            self.emit(MInst::AluRRR { op: AluOp::Subs, sz, rd: zr(), rn, rm });
            return int_cond(cc);
        }
        // Narrow: extend the first operand, use an extended-register or
        // immediate compare for the second. If the second operand is already
        // zero-extended while the first is not (or is a fusable signed narrow
        // load), swap operands so the `uxtb`/`uxth` folds into `cmp`'s
        // extended-register form instead of emitting a separate `uxtb`/`uxth`.
        let fusable_signed_load = |this: &Self, v: Value| -> bool {
            signed
                && user.is_some_and(|u| {
                    this.fusable(v, u).is_some_and(|d| {
                        matches!(*this.f.inst(d), InstData::Load { ty: Type::I8 | Type::I16, .. })
                            && this.f.block_insts(Block::new(this.cur_block as usize)).last().is_some_and(|&t| {
                                this.c.inst_color[t.index()] == this.c.inst_color[d.index()]
                            })
                    })
                })
        };
        if !exact
            && self.iconst(b).is_none()
            && ((!signed && !self.known_zext(a) && self.known_zext(b))
                || (signed && !fusable_signed_load(self, a) && fusable_signed_load(self, b)))
        {
            std::mem::swap(&mut a, &mut b);
            cc = cc.swap();
        }
        // Narrow equality against 0 without known zero-extension: `tst w, #mask`
        // (or `tst x, #(mask << k)` for `trunc(ushr(x, k))`) replaces `uxtb; cmp #0`.
        if !exact && matches!(cc, IntCC::Eq | IntCC::Ne) && self.iconst(b) == Some(0) && !self.known_zext(a) {
            self.consume(b);
            self.emit_narrow_tst_zero(a, bits, a_user);
            return int_cond(cc);
        }
        let ra = if !exact && self.is_range_check(cc, a, b) {
            self.reg(a)
        } else if signed
            && let Some(u) = user
            && let Some(d) = self.fusable(a, u)
            && let InstData::Load { ty: lty @ (Type::I8 | Type::I16), addr, offset, .. } = *self.f.inst(d)
            && self.f.block_insts(Block::new(self.cur_block as usize)).last().is_some_and(|&t| self.c.inst_color[t.index()] == self.c.inst_color[d.index()])
        {
            self.fuse(d);
            let mem = self.amode(addr, offset as i64, lty.bytes(), d);
            let rd = self.new_int();
            self.emit(MInst::Load { op: if lty == Type::I8 { LoadOp::S8W } else { LoadOp::S16W }, rd, mem });
            rd
        } else {
            self.ext32(a, signed)
        };
        if let Some(c) = self.iconst(b) {
            let cv = if signed { sext_bits(c, bits) } else { c as i64 };
            if let Some((imm, lsl12)) = imm12(cv as u64) {
                self.consume(b);
                self.emit(MInst::AluRRImm12 { op: AluOp::Subs, sz: Size::W, rd: zr(), rn: ra, imm, lsl12 });
                return int_cond(cc);
            }
            if let Some((imm, lsl12)) = imm12(cv.wrapping_neg() as u64) {
                self.consume(b);
                self.emit(MInst::AluRRImm12 { op: AluOp::Adds, sz: Size::W, rd: zr(), rn: ra, imm, lsl12 });
                return int_cond(cc);
            }
        }
        let rb = self.reg(b);
        if !signed && self.known_zext32(b) {
            self.emit(MInst::AluRRR { op: AluOp::Subs, sz: Size::W, rd: zr(), rn: ra, rm: rb });
            return int_cond(cc);
        }
        let ext = match (bits, signed) {
            (8, false) => ExtOp::Uxtb,
            (8, true) => ExtOp::Sxtb,
            (16, false) => ExtOp::Uxth,
            _ => ExtOp::Sxth,
        };
        self.emit(MInst::AluRRRExt { op: AluOp::Subs, sz: Size::W, rd: zr(), rn: ra, rm: rb, ext, amt: 0 });
        int_cond(cc)
    }

    /// `(x - m) cc k` on bytes or halfwords, the test of `m <= x < m + K`:
    /// when `x` is zero-extended in its register and the range does not
    /// wrap (`m + K <= 2^bits`), the 32-bit difference `sub w, w, #m`
    /// leaves compares below `K` like the narrow one does (it is huge where
    /// the narrow one wraps to `2^bits - m` or more), so it needs no
    /// extension.
    fn is_range_check(&self, cc: IntCC, a: Value, b: Value) -> bool {
        let Some(k) = self.iconst(b) else { return false };
        let bound = match cc {
            IntCC::Ult | IntCC::Uge => k,
            IntCC::Ule | IntCC::Ugt => k + 1,
            _ => return false,
        };
        self.range_check_bound(a, bound)
    }

    fn emit_fcmp(&mut self, cc: FloatCC, a: Value, b: Value) -> Cond {
        let sz = ops::fsize(self.ty(a));
        let rn = self.reg(a);
        let rm = self.reg(b);
        self.emit(MInst::FpuCmp { sz, rn, rm });
        float_cond(cc)
    }

    /// Encode `v` as a 5-bit `ccmp` (`neg = false`, `1..=31`) or `ccmn`
    /// (`neg = true`, `1..=31`, representing `-imm5`) immediate.
    /// `ccmn #0` is never emitted (`adds #0` has `C = 0` != `subs #0`'s `C = 1`),
    /// and narrow unsigned comparisons never emit `ccmn` (zero-extended `0xff != -1`).
    fn ccmp_imm5(&self, v: Value, bits: u32, signed: bool) -> Option<(u8, bool)> {
        let c = self.iconst(v)?;
        if bits < 32 {
            if signed {
                let s = sext_bits(c, bits);
                if (1..32).contains(&s) {
                    Some((s as u8, false))
                } else if (-31..0).contains(&s) {
                    Some(((-s) as u8, true))
                } else {
                    None
                }
            } else {
                (1..32).contains(&c).then_some((c as u8, false))
            }
        } else {
            let cv = if bits == 32 { (c as u32 as i32) as i64 } else { c as i64 };
            if (1..32).contains(&c) {
                Some((c as u8, false))
            } else if (-31..0).contains(&cv) {
                Some(((-cv) as u8, true))
            } else {
                None
            }
        }
    }

    /// Combine two single-use scalar comparisons without materializing
    /// their booleans. Both comparisons already execute unconditionally.
    fn boolean_compare_flags(&mut self, inst: Inst) -> Option<Cond> {
        self.compare_flags(inst, false)
    }

    fn compare_flags(&mut self, inst: Inst, zero_test: bool) -> Option<Cond> {
        let (a, b, or, invert, constant) = match *self.f.inst(inst) {
            InstData::Binary { op: op @ (BinaryOp::Band | BinaryOp::Bor), args: [a, b] } => (a, b, op == BinaryOp::Bor, false, None),
            InstData::Select { cond, args: [a, b] } => match (self.iconst(a), self.iconst(b)) {
                (_, Some(0)) => (cond, a, false, false, Some(b)),
                (Some(0), _) => (cond, b, false, true, Some(a)),
                (_, Some(1)) => (cond, a, true, true, Some(b)),
                (Some(1), _) => (cond, b, true, false, Some(a)),
                _ => return None,
            },
            _ => return None,
        };
        let mut ia = self.fusable(a, inst)?;
        let mut ib = self.fusable(b, inst)?;
        if constant.is_none()
            && let InstData::Icmp { cc, args } = *self.f.inst(ia)
            && matches!(self.f.inst(ib), InstData::Fcmp { .. })
        {
            let bits = self.ty(args[0]).bits();
            let fits_ccmp = bits <= 64
                && match (self.iconst(args[0]), self.iconst(args[1])) {
                    (None, None) => true,
                    (None, Some(0)) | (Some(0), None) => {
                        let non_z = if self.iconst(args[0]).is_some() { args[1] } else { args[0] };
                        !matches!(self.f.value_inst_data(self.f.resolve(non_z)), Some(InstData::Binary { op: BinaryOp::Band, .. }))
                    }
                    (None, Some(_)) => self.ccmp_imm5(args[1], bits, cc.is_signed()).is_some(),
                    (Some(_), None) => self.ccmp_imm5(args[0], bits, cc.is_signed()).is_some(),
                    _ => false,
                };
            if fits_ccmp {
                std::mem::swap(&mut ia, &mut ib);
            }
        }
        let comparison = |i| match *self.f.inst(i) {
            InstData::Icmp { cc, args } if self.ty(args[0]).bits() <= 64 => Some((cc, args)),
            // Short equality tests often OR together the differences of
            // two loads. Only a direct zero test can discard the other
            // bits of the mask. Neither a live result nor XOR with 1 can.
            InstData::Binary { op: BinaryOp::Bxor, args }
                if zero_test && or && constant.is_none() && matches!(self.ty(args[0]), Type::I32 | Type::I64) =>
            {
                Some((IntCC::Ne, args))
            }
            _ => None,
        };
        let first_cmp = match *self.f.inst(ia) {
            InstData::Fcmp { cc, args } => Err((cc, args)),
            _ => Ok(comparison(ia)?),
        };
        let second_cmp = match *self.f.inst(ib) {
            InstData::Fcmp { cc, args } => Err((cc, args)),
            _ => Ok(comparison(ib)?),
        };
        self.fuse(ia);
        self.fuse(ib);
        // Materialize all operands before setting NZCV. In particular,
        // a rematerialized operand must not overwrite the first compare.
        if let Some(v) = constant { self.consume(v); }
        enum SecondEmit {
            Int { sz: Size, rn: Reg, rm: Option<Reg>, imm5: Option<(u8, bool)> },
            Float { sz: FSize, rn: Reg, rm: Reg },
        }
        let (second_emit, second) = match second_cmp {
            Ok((mut cb, mut ab)) => {
                if self.iconst(ab[0]).is_some() && self.iconst(ab[1]).is_none() {
                    ab.swap(0, 1);
                    cb = cb.swap();
                }
                let ab_bits = self.ty(ab[0]).bits();
                let narrow = ab_bits < 32;
                let imm5 = self.ccmp_imm5(ab[1], ab_bits, cb.is_signed());
                let rn = if narrow { self.ext32(ab[0], cb.is_signed()) } else { self.reg(ab[0]) };
                let rm = if imm5.is_some() {
                    self.consume(ab[1]);
                    None
                } else {
                    Some(if narrow { self.ext32(ab[1], cb.is_signed()) } else { self.reg(ab[1]) })
                };
                (SecondEmit::Int { sz: size_of(self.ty(ab[0])), rn, rm, imm5 }, int_cond(cb))
            }
            Err((cb, ab)) => {
                let mut fsz = ops::fsize(self.ty(ab[0]));
                let mut rn = self.reg(ab[0]);
                let mut rm = self.reg(ab[1]);
                if fsz == FSize::H && !self.fp16 {
                    rn = self.promote_half(rn);
                    rm = self.promote_half(rm);
                    fsz = FSize::S;
                }
                (SecondEmit::Float { sz: fsz, rn, rm }, float_cond(cb))
            }
        };
        let first = match first_cmp {
            Ok((ca, aa)) => self.emit_icmp(ca, aa[0], aa[1], Some(ia)),
            Err((ca, aa)) => self.emit_fcmp(ca, aa[0], aa[1]),
        };
        let first = if invert { first.invert() } else { first };
        const TRUE: [u8; 14] = [4, 0, 2, 0, 8, 0, 1, 0, 2, 0, 0, 8, 0, 4];
        let cond = if or { first.invert() } else { first };
        let nzcv = TRUE[if or { second as usize } else { second.invert() as usize }];
        match second_emit {
            SecondEmit::Int { sz, rn, rm, imm5 } => {
                if let Some((imm, neg)) = imm5 {
                    debug_assert!(!neg || (1..32).contains(&imm));
                    self.emit(MInst::CCmpImm { sz, rn, imm, nzcv, cond, neg });
                } else {
                    self.emit(MInst::CCmp { sz, rn, rm: rm.unwrap(), nzcv, cond });
                }
            }
            SecondEmit::Float { sz, rn, rm } => {
                self.emit(MInst::FpuCCmp { sz, rn, rm, nzcv, cond });
            }
        }
        Some(second)
    }

    /// Sets flags for a select/branch condition value; returns the condition
    /// that is true when `cond` is nonzero. `user` is the instruction being
    /// lowered, or one folded into it (only a compare is then moved).
    fn cond_flags(&mut self, cond: Value, user: Inst) -> Cond {
        // An overflow flag: the operation itself moves here and sets the
        // flags (`x.saturating_sub(k)` is `subs; csel`, not `subs; cset;
        // tst; csel`).
        if let Some(d) = self.overflow_flag_at(cond, user) {
            return self.overflow_flags(d);
        }
        if let Some(d) = self.fusable(cond, user) {
            if let Some(c) = self.compare_flags(d, true) {
                self.fuse(d);
                return c;
            }
            match *self.f.inst(d) {
                InstData::Icmp { cc, args } => {
                    self.fuse(d);
                    return self.emit_icmp(cc, args[0], args[1], Some(d));
                }
                InstData::Fcmp { cc, args } => {
                    self.fuse(d);
                    return self.emit_fcmp(cc, args[0], args[1]);
                }
                InstData::Binary { op: BinaryOp::Bxor, args: [x, y] } => {
                    for (inner, one) in [(x, y), (y, x)] {
                        if self.iconst(one) == Some(1)
                            && let Some(di) = self.fusable(inner, d)
                        {
                            if let Some(c) = self.boolean_compare_flags(di) {
                                self.fuse(d);
                                self.consume(one);
                                self.fuse(di);
                                return c.invert();
                            }
                            match *self.f.inst(di) {
                                InstData::Icmp { cc, args } => {
                                    self.fuse(d);
                                    self.consume(one);
                                    self.fuse(di);
                                    return self.emit_icmp(cc, args[0], args[1], Some(di)).invert();
                                }
                                InstData::Fcmp { cc, args } => {
                                    self.fuse(d);
                                    self.consume(one);
                                    self.fuse(di);
                                    return self.emit_fcmp(cc, args[0], args[1]).invert();
                                }
                                _ => {}
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        // A compare in this block with other uses: compare again here rather
        // than test its 0/1 value (two selects on one condition become
        // cmp, csel, csel once the repeated compare is dropped at emission).
        let cv = self.f.resolve(cond);
        if let Some(d) = self.f.value_inst(cv)
            && self.c.inst_block[d.index()] == self.c.inst_block[user.index()]
            && !self.c.fused[d.index()]
        {
            match *self.f.inst(d) {
                // A mask shared by several selects can reuse one TST too.
                InstData::Binary { op: BinaryOp::Band, .. } if self.tst_of(cv, Some(user), true) => return Cond::Ne,
                // A right shift is nonzero iff at least one of the source
                // bits it retains is set. This holds for both shift kinds,
                // including a sign bit shared by two field selections.
                InstData::Binary {
                    op: BinaryOp::Ushr | BinaryOp::Sshr,
                    args: [x, shift],
                } if self.ty(x).bits() <= 64 => {
                    let ty = self.ty(x);
                    let sz = size_of(ty);
                    if let Some(k) = self.iconst(shift)
                        && k > 0
                        && k < u64::from(ty.bits())
                    {
                        let mask = ty.mask() & (u64::MAX << k);
                        if let Some(bits) = logical_imm(mask, sz.bits()) {
                            if self.fusable(cv, user) == Some(d) {
                                self.fuse(d);
                                self.consume(shift);
                            } else {
                                self.consume(cv);
                                self.c.uses[self.f.resolve(x).index()] += 1;
                            }
                            let rn = self.reg_for_bits(x, mask);
                            self.emit(MInst::AluRRImmLogic { op: AluOp::Ands, sz, rd: zr(), rn, bits });
                            return Cond::Ne;
                        }
                    }
                }
                InstData::Icmp { cc, args } if self.ty(args[0]).bits() <= 64 => {
                    self.recompare(cv, args);
                    return self.emit_icmp(cc, args[0], args[1], None);
                }
                InstData::Fcmp { cc, args } => {
                    self.recompare(cv, args);
                    return self.emit_fcmp(cc, args[0], args[1]);
                }
                _ => {}
            }
        }
        let ty = self.ty(cond);
        let r = self.reg(cond);
        match ty.bits() {
            64 | 32 => {
                self.emit(MInst::AluRRImm12 { op: AluOp::Subs, sz: size_of(ty), rd: zr(), rn: r, imm: 0, lsl12: false });
            }
            bits => {
                let mask = logical_imm((1u64 << bits) - 1, 32).unwrap();
                self.emit(MInst::AluRRImmLogic { op: AluOp::Ands, sz: Size::W, rd: zr(), rn: r, bits: mask });
            }
        }
        Cond::Ne
    }

    /// Does the call `inst` never return to the code after it? A
    /// `noreturn` callee; or any call that `trap 1` follows
    /// (`before_unreachable`) in a module where that trap marks a point the
    /// program never reaches ([`ModuleDecls::unreachable_traps`]). With
    /// unwinding, that is the only way to tell: a function that panics may
    /// unwind into its caller's landing pads and is not `noreturn`.
    fn never_returns(&self, inst: Inst, before_unreachable: bool) -> bool {
        match *self.f.inst(inst) {
            InstData::Call { callee, .. } => {
                forge_codegen::legalize::func_id_libcall(callee).map_or_else(|| self.decls.func(callee).noreturn, |lc| lc.noreturn())
                    || (before_unreachable && self.decls.unreachable_traps)
            }
            InstData::CallIndirect { .. } => before_unreachable && self.decls.unreachable_traps,
            _ => false,
        }
    }

    fn same_switch_edge(&self, a: BlockCall, b: BlockCall) -> bool {
        a.block == b.block && a.args.len() == b.args.len()
            && self.f.list(a.args).iter().zip(self.f.list(b.args)).all(|(&a, &b)| {
                self.f.resolve(a) == self.f.resolve(b) || self.iconst(a).is_some_and(|v| self.iconst(b) == Some(v))
            })
    }

    fn discard_switch_edge(&mut self, edge: BlockCall) {
        for &v in self.f.list(edge.args) {
            self.consume(v);
        }
    }

    fn lower_switch(&mut self, arg: Value, table: SwitchRef) {
        let f = self.f;
        let data = &f.switches[table.index()];
        let mut cases = std::mem::take(&mut self.c.cases);
        cases.clear();
        cases.extend(data.cases.iter().copied());
        cases.sort_by_key(|c| c.0);
        let default = data.default;
        let ty = self.ty(arg);
        let mut key_mask = ty.mask();
        let default_insts = f.block_insts(default.block);
        let exhaustive = self.decls.unreachable_traps && default.args.is_empty()
            && default_insts.len() == 1
            && matches!(*f.inst(default_insts[0]), InstData::Trap { code } if code.0 == 1);
        let pow2 = self.pow2_switch(arg, &cases);
        if pow2.is_some() {
            for c in cases.iter_mut() {
                if c.0 <= key_mask {
                    c.0 = c.0.trailing_zeros() as u64;
                }
            }
            key_mask = ty.bits() as u64 - 1;
        }
        let mut prev = None;
        let mut ranges = SmallVec::<[SwitchRange; 16]>::new();
        let mut n = 0u64;
        for &(key, dest) in &cases {
            // The first occurrence wins. Out-of-width cases cannot match.
            let duplicate = prev == Some(key);
            prev = Some(key);
            if duplicate || key > key_mask || self.same_switch_edge(dest, default) {
                self.discard_switch_edge(dest);
                continue;
            }
            n += 1;
            if let Some(last) = ranges.last_mut()
                && last.hi.checked_add(1) == Some(key) && self.same_switch_edge(last.dest, dest)
            {
                last.hi = key;
                self.discard_switch_edge(dest);
            } else {
                ranges.push(SwitchRange { lo: key, hi: key, dest });
            }
        }
        self.c.cases = cases;
        let Some(first) = ranges.first() else {
            self.consume(arg);
            let target = self.edge_target(default);
            self.emit(MInst::Jump { target });
            return;
        };
        let (sz, sel) = match pow2 {
            Some(Pow2Sel::Count(count)) => {
                // `1 << n` is `2^k` exactly when `n` modulo the width is `k`.
                self.consume(arg);
                let rn = self.reg(count);
                let rd = self.new_int();
                let bits = logical_imm(key_mask, 32).unwrap();
                self.emit(MInst::AluRRImmLogic { op: AluOp::And, sz: Size::W, rd, rn, bits });
                (Size::W, rd)
            }
            Some(Pow2Sel::Ctz) => {
                // `x` is `2^k` exactly when it has one bit set, the `k`th.
                // Another value (none or several bits) gets the index
                // `~0`, which the range check of the table or the bitmap
                // sends to the default; with no default there is none.
                let sz = size_of(ty);
                let x = if sz == Size::X { self.reg(arg) } else { self.ext32(arg, false) };
                let r = self.new_int();
                self.emit(MInst::BitRR { op: BitOp::Rbit, sz, rd: r, rn: x });
                let k = self.new_int();
                self.emit(MInst::BitRR { op: BitOp::Clz, sz, rd: k, rn: r });
                if exhaustive {
                    (sz, k)
                } else {
                    let t = self.new_int();
                    self.emit(MInst::AluRRImm12 { op: AluOp::Sub, sz, rd: t, rn: x, imm: 1, lsl12: false });
                    self.emit(MInst::AluRRR { op: AluOp::Ands, sz, rd: zr(), rn: x, rm: t });
                    let rd = self.new_int();
                    self.emit(MInst::CSel { op: CselOp::Csinv, sz, cond: Cond::Eq, rd, rn: k, rm: zr() });
                    (sz, rd)
                }
            }
            None => {
                let sz = size_of(ty);
                (sz, if sz == Size::X { self.reg(arg) } else { self.ext32(arg, false) })
            }
        };
        let span = ranges.last().unwrap().hi - first.lo;
        let second = ranges.iter().position(|r| !self.same_switch_edge(r.dest, first.dest));
        let full = span.checked_add(1) == Some(n);
        if n >= 3 && ranges.len() > 1 && span < 64
            && second.is_none_or(|j| {
                ranges.len() > 2 && (full || exhaustive) && ranges[j + 1..].iter().all(|r| {
                    self.same_switch_edge(r.dest, first.dest) || self.same_switch_edge(r.dest, ranges[j].dest)
                })
            })
        {
            self.switch_bitmap(sel, sz, &ranges, second, default, exhaustive);
        } else if f.sig.call_conv != forge_ir::CallConv::Go
            && ranges.len() >= 4
            && (ranges.len() >= MIN_JUMP_TABLE_RANGES || self.value_arms(&ranges))
            && span < 3 * n
            && span < 1 << 16
        {
            // For a dense byte dispatch the selector is already zero
            // extended. Fill the unrepresented entries with the default
            // edge to avoid testing the range on every dispatch.
            let bounds = if exhaustive {
                Some((first.lo, ranges.last().unwrap().hi))
            } else if ty == Type::I8 && pow2.is_none() && n >= 128 && ranges.len() >= 64
                && f.opt_size == forge_ir::OptSize::None && !f.blocks[self.cur_block as usize].cold
            {
                Some((0, u64::from(u8::MAX)))
            } else {
                None
            };
            self.switch_jump_table(sel, sz, &ranges, n, default, bounds);
        } else {
            self.switch_tree(sel, sz, &ranges, default);
        }
    }

    /// Does every case only produce values: pass arguments to its
    /// destination, or run a block that writes no memory, calls nothing
    /// and leaves by a jump or a return? Emission folds a jump table over
    /// such arms into a lookup of the values ([`emit::value_tables`]), with
    /// no indirect branch left.
    fn value_arms(&self, ranges: &[SwitchRange]) -> bool {
        let f = self.f;
        ranges.iter().all(|r| {
            if !r.dest.args.is_empty() {
                return true;
            }
            let Some((&last, body)) = f.block_insts(r.dest.block).split_last() else { return false };
            matches!(f.inst(last), InstData::Jump { .. } | InstData::Return { .. })
                && body.iter().all(|&i| {
                    let d = f.inst(i);
                    (!d.writes_memory() || matches!(d, InstData::Lifetime { .. }))
                        && !d.is_terminator()
                        && !matches!(d, InstData::Load { flags, .. } if flags.contains(MemFlags::VOLATILE))
                })
        })
    }

    /// A switch whose keys inside the type are all powers of two can go
    /// on their exponents, which are dense and small: a table or a bitmap
    /// instead of a tree of compares. On `1 << n` (an `ishl` in this
    /// block: `1 << bits.trailing_zeros()` matched against the variants of
    /// a flags enum, as `regex_syntax`'s `LookSet` does), on `n` modulo the
    /// width; on another value with enough keys to pay for the test of a
    /// single bit (`regex_automata`'s `match look { Look::Start => .. }`
    /// over 18 variants), on its trailing zeros. Only when the exponents
    /// are dense enough for a table. Counts the new use of `n`.
    fn pow2_switch(&mut self, arg: Value, cases: &[(u64, BlockCall)]) -> Option<Pow2Sel> {
        if pow2_switch_off() {
            return None;
        }
        let ty = self.ty(arg);
        if !matches!(ty, Type::I8 | Type::I16 | Type::I32 | Type::I64) {
            return None;
        }
        let mut keys: SmallVec<[u64; 16]> = SmallVec::new();
        for &(key, _) in cases {
            if key > ty.mask() {
                continue;
            }
            if !key.is_power_of_two() {
                return None;
            }
            keys.push(key.trailing_zeros() as u64);
        }
        keys.dedup();
        if keys.len() < 3 || keys[keys.len() - 1] - keys[0] >= 3 * keys.len() as u64 {
            return None;
        }
        if let Some(d) = self.f.value_inst(self.f.resolve(arg))
            && self.c.inst_block[d.index()] == self.cur_block
            && !self.c.fused[d.index()]
            && let InstData::Binary { op: BinaryOp::Ishl, args: [one, n] } = *self.f.inst(d)
            && self.iconst(one) == Some(1)
            && matches!(self.ty(n), Type::I8 | Type::I16 | Type::I32 | Type::I64)
        {
            let n = self.f.resolve(n);
            self.c.uses[n.index()] += 1;
            return Some(Pow2Sel::Count(n));
        }
        (keys.len() >= pow2_ctz_min()).then_some(Pow2Sel::Ctz)
    }

    /// Subtract the first key modulo the selector width, so a single
    /// unsigned comparison rejects keys on both sides of a range.
    fn switch_index(&mut self, sel: Reg, sz: Size, base: u64) -> Reg {
        if base == 0 { return sel; }
        let rd = self.new_int();
        let neg = base.wrapping_neg() & (u64::MAX >> (64 - sz.bits()));
        if let Some((imm, lsl12)) = imm12(base) {
            self.emit(MInst::AluRRImm12 { op: AluOp::Sub, sz, rd, rn: sel, imm, lsl12 });
        } else if let Some((imm, lsl12)) = imm12(neg) {
            self.emit(MInst::AluRRImm12 { op: AluOp::Add, sz, rd, rn: sel, imm, lsl12 });
        } else {
            let rm = self.load_const(sz, base);
            self.emit(MInst::AluRRR { op: AluOp::Sub, sz, rd, rn: sel, rm });
        }
        rd
    }

    fn switch_bitmap(&mut self, sel: Reg, sz: Size, ranges: &[SwitchRange], second: Option<usize>, default: BlockCall, exhaustive: bool) {
        let lo = ranges[0].lo;
        let hi = ranges.last().unwrap().hi;
        let mut mask = 0u64;
        for (i, r) in ranges.iter().enumerate() {
            if self.same_switch_edge(r.dest, ranges[0].dest) {
                mask |= (u64::MAX >> (63 - (r.hi - r.lo))) << (r.lo - lo);
            }
            if i != 0 && Some(i) != second { self.discard_switch_edge(r.dest); }
        }
        let shift_size = |hi| if hi < 32 { Size::W } else { Size::X };
        // When an unshifted table fits, spend at most one extra word on
        // the mask to avoid subtracting from the selector at runtime. A
        // clear bit below `lo` would reach the second target, so with two
        // targets the guard must reject keys on both sides of the range.
        let (base, mask) = if (lo == 0 || second.is_none() || exhaustive) && hi < 64 && const_cost(mask << lo, shift_size(hi)) <= const_cost(mask, shift_size(hi - lo)) + 1 {
            (0, mask << lo)
        } else {
            (lo, mask)
        };
        let dest = self.edge_target(ranges[0].dest);
        let idx = self.switch_index(sel, sz, base);
        let guard = (!exhaustive).then(|| self.switch_guard(idx, sz, hi - base, default, second.is_none()));
        let miss = if let Some(j) = second {
            if exhaustive { self.discard_switch_edge(default); }
            self.edge_target(ranges[j].dest)
        } else {
            if guard.is_some() { self.dup_args(default); }
            self.edge_target_ex(default, guard.is_some())
        };
        let sz = shift_size(hi - base);
        // The bitmap should stay in registers even when it needs three or
        // four halfwords. 32-bit constants never spill to the literal pool.
        let rn = if const_cost(mask, sz) < 3 {
            self.load_const(sz, mask)
        } else {
            let rn = self.load_const(Size::W, mask & u32::MAX as u64);
            let rm = self.load_const(Size::W, mask >> 32);
            let rd = self.new_int();
            self.emit(MInst::AluRRRShift { op: AluOp::Orr, sz, rd, rn, rm, shift: ShiftOp::Lsl, amt: 32 });
            rd
        };
        let rd = self.new_int();
        self.emit(MInst::AluRRR { op: AluOp::Lsrv, sz, rd, rn, rm: idx });
        self.emit(MInst::CondBr { kind: CondBrKind::TestBit(rd, 0, true), taken: dest, not_taken: miss });
        self.finish_switch_guard(guard);
    }

    fn switch_jump_table(
        &mut self,
        sel: Reg,
        sz: Size,
        ranges: &[SwitchRange],
        n: u64,
        default: BlockCall,
        bounds: Option<(u64, u64)>,
    ) {
        let (min, max) = bounds.unwrap_or_else(|| (ranges[0].lo, ranges.last().unwrap().hi));
        let span = max - min;
        let idx = self.switch_index(sel, sz, min);
        let holes = span + 1 != n;
        let guard = bounds
            .is_none()
            .then(|| self.switch_guard(idx, sz, span, default, holes));
        let miss = if holes {
            if guard.is_some() { self.dup_args(default); }
            self.edge_target_ex(default, guard.is_some())
        } else {
            if bounds.is_some() { self.discard_switch_edge(default); }
            NONE
        };
        let start = self.c.jt_targets.len();
        self.c.jt_targets.resize(start + span as usize + 1, miss);
        for r in ranges {
            let dest = self.edge_target(r.dest);
            self.c.jt_targets[start + (r.lo - min) as usize..=start + (r.hi - min) as usize].fill(dest);
        }
        self.emit(MInst::JumpTable { idx, sz, start: start as u32, len: span as u32 + 1 });
        self.finish_switch_guard(guard);
    }

    /// Split the bounds check from the indexed dispatch. Variable shifts
    /// wrap their count and table loads must stay within the table.
    fn switch_guard(&mut self, idx: Reg, sz: Size, span: u64, default: BlockCall, split: bool) -> (u32, usize, Vec<MInst>) {
        let aux_pos = self.c.aux.len();
        let taken = self.edge_target_ex(default, split);
        let dispatch = self.new_mblock_id();
        self.cmp_imm(idx, span, sz);
        self.emit(MInst::CondBr { kind: CondBrKind::Cond(Cond::Hi), taken, not_taken: dispatch });
        (dispatch, aux_pos, std::mem::take(&mut self.c.cur))
    }

    fn finish_switch_guard(&mut self, guard: Option<(u32, usize, Vec<MInst>)>) {
        if let Some((dispatch, aux_pos, cur)) = guard {
            self.push_aux_at(dispatch, (0, 0), aux_pos);
            self.c.cur = cur;
        }
    }

    fn cmp_imm(&mut self, rn: Reg, c: u64, sz: Size) {
        if let Some((imm, lsl12)) = imm12(c) {
            self.emit(MInst::AluRRImm12 { op: AluOp::Subs, sz, rd: zr(), rn, imm, lsl12 });
        } else {
            let r = self.load_const(sz, c);
            self.emit(MInst::AluRRR { op: AluOp::Subs, sz, rd: zr(), rn, rm: r });
        }
    }

    /// Emits a binary/linear compare tree (with dense subrange jump tables) for
    /// `cases`; the first test goes into the current (main) block, the others
    /// into auxiliary blocks.
    fn switch_tree(&mut self, sel: Reg, sz: Size, ranges: &[SwitchRange], default: BlockCall) {
        let aux_start = self.c.aux.len();
        let mut nodes = Vec::new();
        // With more than one leaf chain, several blocks fall back to default.
        let force = ranges.len() > 3;
        let mut ndef = 0;
        self.tree_nodes(ranges, default, force, Some(0), None, NONE, &mut nodes, &mut ndef);
        if ndef == 0 {
            self.discard_switch_edge(default);
        }
        for node in nodes {
            let id = match node {
                TreeNode::Cond { id, .. } | TreeNode::Pivot { id, .. } | TreeNode::JumpTable { id, .. } => id,
            };
            let saved = (id != NONE).then(|| std::mem::take(&mut self.c.cur));
            match node {
                TreeNode::Cond { test, taken, not_taken, .. } => {
                    let kind = self.switch_test(sel, sz, test);
                    self.emit(MInst::CondBr { kind, taken, not_taken });
                }
                TreeNode::Pivot { pivot, eq, lt, gt, .. } => {
                    self.cmp_imm(sel, pivot, sz);
                    self.emit(MInst::CmpBr3 { eq, lt, gt });
                }
                TreeNode::JumpTable { min, span, start, len, guard_miss, .. } => {
                    let idx = self.switch_index(sel, sz, min);
                    if let Some(miss) = guard_miss {
                        let dispatch = self.new_mblock_id();
                        self.cmp_imm(idx, span, sz);
                        self.emit(MInst::CondBr { kind: CondBrKind::Cond(Cond::Hi), taken: miss, not_taken: dispatch });
                        let guard_cur = if id != NONE {
                            self.push_aux(id, (0, 0));
                            None
                        } else {
                            Some(std::mem::take(&mut self.c.cur))
                        };
                        self.emit(MInst::JumpTable { idx, sz, start, len });
                        if id == NONE {
                            self.push_aux_at(dispatch, (0, 0), aux_start);
                        } else {
                            self.push_aux(dispatch, (0, 0));
                        }
                        if let Some(main_cur) = guard_cur {
                            self.c.cur = main_cur;
                        } else if let Some(saved) = saved {
                            self.c.cur = saved;
                        }
                        continue;
                    }
                    self.emit(MInst::JumpTable { idx, sz, start, len });
                }
            }
            if let Some(saved) = saved {
                self.push_aux(id, (0, 0));
                self.c.cur = saved;
            }
        }
    }

    fn find_dense_cluster(&self, ranges: &[SwitchRange]) -> Option<(usize, usize)> {
        let m = ranges.len();
        if !(MIN_JUMP_TABLE_RANGES..=512).contains(&m) {
            return None;
        }
        let mut pref = SmallVec::<[u128; 64]>::with_capacity(m + 1);
        pref.push(0);
        for r in ranges {
            let len = u128::from(r.hi - r.lo) + 1;
            pref.push(pref.last().unwrap() + len);
        }
        let mut best: Option<(usize, usize)> = None;
        let mut best_len = MIN_JUMP_TABLE_RANGES - 1;
        for i in 0..m {
            if m - i <= best_len {
                break;
            }
            let lo = ranges[i].lo;
            for j in (i + best_len + 1..=m).rev() {
                let count = j - i;
                let span = ranges[j - 1].hi - lo;
                if span >= (1 << 16) {
                    continue;
                }
                let n = pref[j] - pref[i];
                if u128::from(span) < 3 * n {
                    best = Some((i, j));
                    best_len = count;
                    break;
                }
            }
        }
        best
    }

    fn switch_test(&mut self, sel: Reg, sz: Size, test: SwitchTest) -> CondBrKind {
        let (reg, val, cond) = match test {
            SwitchTest::Below(val) => (sel, val, Cond::Lo),
            SwitchTest::BelowEq(val) => (sel, val, Cond::Ls),
            SwitchTest::InRange(0, 0) => return CondBrKind::Zero(sel, sz),
            SwitchTest::InRange(lo, hi) if lo == hi => (sel, lo, Cond::Eq),
            SwitchTest::InRange(lo, hi) => (self.switch_index(sel, sz, lo), hi - lo, Cond::Ls),
        };
        self.cmp_imm(reg, val, sz);
        CondBrKind::Cond(cond)
    }

    #[allow(clippy::too_many_arguments)]
    fn tree_nodes(
        &mut self,
        ranges: &[SwitchRange],
        default: BlockCall,
        force: bool,
        lower_bound: Option<u64>,
        upper_bound: Option<u64>,
        id: u32,
        nodes: &mut Vec<TreeNode>,
        ndef: &mut u32,
    ) {
        if ranges.len() <= 3 {
            let mut cur_id = id;
            let mut lb = lower_bound;
            for (k, &r) in ranges.iter().enumerate() {
                let t = self.edge_target(r.dest);
                let next = if k + 1 == ranges.len() {
                    if *ndef > 0 {
                        self.dup_args(default);
                    }
                    *ndef += 1;
                    self.edge_target_ex(default, force)
                } else {
                    self.new_mblock_id()
                };
                let test = if lb == Some(r.lo) && r.lo < r.hi {
                    lb = r.hi.checked_add(1);
                    SwitchTest::BelowEq(r.hi)
                } else {
                    lb = if lb == Some(r.lo) && r.lo == r.hi { r.hi.checked_add(1) } else { None };
                    SwitchTest::InRange(r.lo, r.hi)
                };
                nodes.push(TreeNode::Cond { id: cur_id, test, taken: t, not_taken: next });
                cur_id = next;
            }
            return;
        }
        if self.f.sig.call_conv != CallConv::Go
            && let Some((a, b)) = self.find_dense_cluster(ranges)
        {
            if a == 0 && b == ranges.len() {
                let hi = ranges[b - 1].hi;
                let n: u128 = ranges.iter().map(|r| u128::from(r.hi - r.lo) + 1).sum();
                let mut min = ranges[0].lo;
                if lower_bound == Some(0) && min <= 3 && hi < (1 << 16) && u128::from(hi) < 3 * n {
                    min = 0;
                }
                let span = hi - min;
                let holes = u128::from(span) + 1 != n;
                let in_bounds = lower_bound.is_some_and(|lb| lb >= min) && upper_bound.is_some_and(|ub| ub <= hi);
                let guard_miss = if !in_bounds {
                    if *ndef > 0 {
                        self.dup_args(default);
                    }
                    *ndef += 1;
                    Some(self.edge_target_ex(default, force))
                } else {
                    None
                };
                let miss = if holes {
                    if *ndef > 0 {
                        self.dup_args(default);
                    }
                    *ndef += 1;
                    self.edge_target_ex(default, force)
                } else {
                    NONE
                };
                let start = self.c.jt_targets.len();
                self.c.jt_targets.resize(start + span as usize + 1, miss);
                for r in ranges {
                    let dest = self.edge_target(r.dest);
                    self.c.jt_targets[start + (r.lo - min) as usize..=start + (r.hi - min) as usize].fill(dest);
                }
                nodes.push(TreeNode::JumpTable { id, min, span, start: start as u32, len: span as u32 + 1, guard_miss });
                return;
            }
            let left = self.new_mblock_id();
            let right = self.new_mblock_id();
            if a == 0 {
                let hi = ranges[b - 1].hi;
                nodes.push(TreeNode::Cond { id, test: SwitchTest::BelowEq(hi), taken: left, not_taken: right });
                self.tree_nodes(&ranges[..b], default, force, lower_bound, Some(hi), left, nodes, ndef);
                self.tree_nodes(&ranges[b..], default, force, hi.checked_add(1), upper_bound, right, nodes, ndef);
            } else {
                let lo = ranges[a].lo;
                nodes.push(TreeNode::Cond { id, test: SwitchTest::Below(lo), taken: left, not_taken: right });
                self.tree_nodes(&ranges[..a], default, force, lower_bound, lo.checked_sub(1), left, nodes, ndef);
                self.tree_nodes(&ranges[a..], default, force, Some(lo), upper_bound, right, nodes, ndef);
            }
            return;
        }
        let mid = ranges.len() / 2;
        let left = self.new_mblock_id();
        let right = self.new_mblock_id();
        let pivot = ranges[mid];
        if pivot.lo == pivot.hi {
            let eq = self.edge_target(pivot.dest);
            nodes.push(TreeNode::Pivot { id, pivot: pivot.lo, eq, lt: left, gt: right });
            self.tree_nodes(&ranges[..mid], default, force, lower_bound, pivot.lo.checked_sub(1), left, nodes, ndef);
            self.tree_nodes(&ranges[mid + 1..], default, force, pivot.hi.checked_add(1), upper_bound, right, nodes, ndef);
        } else {
            nodes.push(TreeNode::Cond { id, test: SwitchTest::Below(pivot.lo), taken: left, not_taken: right });
            self.tree_nodes(&ranges[..mid], default, force, lower_bound, pivot.lo.checked_sub(1), left, nodes, ndef);
            self.tree_nodes(&ranges[mid..], default, force, Some(pivot.lo), upper_bound, right, nodes, ndef);
        }
    }
}

/// Memory effect of a machine instruction for load/store pairing: 0 none,
/// 1 reads memory, 2 writes (or is a barrier: calls, atomics, branches,
/// raw instructions from inline assembly, which may access any memory).
pub(crate) fn mem_effect(mi: &MInst) -> u8 {
    match mi {
        MInst::Load { .. } | MInst::LoadPair { .. } | MInst::VecLd1r { .. } => 1,
        MInst::VecLdSt { word, .. } => {
            if crate::inst::ldst_is_load(*word) {
                1
            } else {
                2
            }
        }
        MInst::Store { .. }
        | MInst::StorePair { .. }
        | MInst::AtomicRmw { .. }
        | MInst::AtomicCas { .. }
        | MInst::AtomicNand { .. }
        | MInst::LoadAcquire { .. }
        | MInst::StoreRelease { .. }
        | MInst::Fence { .. }
        | MInst::CompilerBarrier
        | MInst::TlsAddr { .. }
        | MInst::Call { .. }
        | MInst::CallInd { .. }
        | MInst::Ret { .. }
        | MInst::TailCall { .. }
        | MInst::TailCallInd { .. }
        | MInst::Jump { .. }
        | MInst::Invoke { .. }
        | MInst::CondBr { .. }
        | MInst::CmpBr3 { .. }
        | MInst::JumpTable { .. }
        | MInst::Trap { .. }
        | MInst::MemInline { .. }
        | MInst::Raw { .. } => 2,
        _ => 0,
    }
}

/// `b` addresses the `size` bytes right after `a` (same base).
fn next_to(a: AMode, b: AMode, size: i64) -> bool {
    match (a, b) {
        (AMode::RegOff { rn, off }, AMode::RegOff { rn: rn2, off: off2 }) => rn == rn2 && rn.is_virtual() && off.checked_add(size) == Some(off2),
        (AMode::Slot { slot, off }, AMode::Slot { slot: s2, off: off2 }) => slot == s2 && off.checked_add(size) == Some(off2),
        (AMode::OutArg { off }, AMode::OutArg { off: off2 }) | (AMode::InArg { off }, AMode::InArg { off: off2 }) => {
            off.checked_add(size) == Some(off2)
        }
        _ => false,
    }
}

/// The `asize` bytes at `a` and the `bsize` bytes at `b` do not overlap:
/// two stack slots, two areas of the frame, or separate offsets off one
/// base.
fn disjoint(a: AMode, asize: i64, b: AMode, bsize: i64) -> bool {
    // Offsets are relative to an arbitrary 64-bit base. Two nonempty
    // accesses overlap if either start is inside the other, modulo 2^64.
    let apart = |o1: i64, o2: i64| {
        o2.wrapping_sub(o1) as u64 >= asize as u64 && o1.wrapping_sub(o2) as u64 >= bsize as u64
    };
    match (a, b) {
        (AMode::Slot { slot, off }, AMode::Slot { slot: s2, off: off2 }) => slot != s2 || apart(off, off2),
        (AMode::OutArg { off }, AMode::OutArg { off: off2 }) | (AMode::InArg { off }, AMode::InArg { off: off2 }) => apart(off, off2),
        (AMode::Slot { .. } | AMode::OutArg { .. } | AMode::InArg { .. }, AMode::Slot { .. } | AMode::OutArg { .. } | AMode::InArg { .. }) => true,
        (AMode::RegOff { rn, off }, AMode::RegOff { rn: rn2, off: off2 }) => rn == rn2 && rn.is_virtual() && apart(off, off2),
        _ => false,
    }
}

/// The memory a load or store accesses: its address and size.
fn access_of(mi: &MInst) -> Option<(AMode, i64)> {
    match *mi {
        MInst::Load { op, mem, .. } => Some((mem, 1 << op.log2())),
        MInst::Store { op, mem, .. } => Some((mem, 1 << op.log2())),
        MInst::LoadPair { op, mem, .. } => Some((mem, 2 << op.log2())),
        MInst::StorePair { op, mem, .. } => Some((mem, 2 << op.log2())),
        _ => None,
    }
}

/// The registers an address reads.
fn amode_regs(m: AMode) -> [Option<Reg>; 2] {
    match m {
        AMode::RegOff { rn, .. } => [Some(rn), None],
        AMode::RegReg { rn, rm, .. } | AMode::RegExt { rn, rm, .. } => [Some(rn), Some(rm)],
        AMode::Slot { .. } | AMode::OutArg { .. } | AMode::InArg { .. } | AMode::Symbol { .. } => [None, None],
    }
}

/// None of the live (not `gone`) instructions in `insts` writes a register
/// of `kept`, nor reads `unread`: an access can move past them all.
fn clear_of(insts: &[MInst], gone: &[bool], infos: &[CallInfo], kept: &[Option<Reg>], unread: Option<Reg>) -> bool {
    insts.iter().zip(gone).filter(|&(_, &g)| !g).all(|(mi, _)| {
        let mut hit = false;
        mi.visit_operands_ref(infos, |o, kind| {
            hit |= if kind == OperandKind::Use { Some(o) == unread } else { kept.contains(&Some(o)) };
        });
        !hit
    })
}

/// Delay a loop-carried increment until after the old index's address uses.
/// Otherwise both versions overlap during allocation, forcing an extra copy
/// on the back edge. Only non-flag-setting immediate arithmetic is moved,
/// within a block and before its result's first use or any control barrier.
fn sink_edge_increments(c: &mut LowerCtx) {
    let mut edge = vec![false; c.vreg_class.len()];
    for v in &c.args_pool { edge[v.0 as usize] = true; }
    for b in &c.mblocks {
        let end = b.end as usize;
        for i in b.start as usize..end {
            let (rd, rn) = match c.insts[i] {
                MInst::AluRRImm12 { op: AluOp::Add | AluOp::Sub, rd, rn, .. }
                    if rd.is_virtual() && rn.is_virtual() && edge[rd.as_vreg().unwrap().0 as usize] => (rd, rn),
                _ => continue,
            };
            let mut last = i;
            for j in i + 1..end.min(i + 33) {
                let next = &c.insts[j];
                if mem_effect(next) == 2 && !matches!(*next, MInst::Store { .. } | MInst::StorePair { .. }) { break; }
                let (mut reads_old, mut blocked) = (false, false);
                next.visit_operands_ref(&c.call_infos, |r, kind| {
                    blocked |= r == rd || (r == rn && kind != OperandKind::Use);
                    reads_old |= r == rn && kind == OperandKind::Use;
                });
                if blocked { break; }
                if reads_old { last = j; }
            }
            if last != i {
                c.insts[i..=last].rotate_left(1);
                // The source locations move with their instructions.
                if let Some(locs) = c.inst_locs.get_mut(i..=last) { locs.rotate_left(1); }
            }
        }
    }
}

/// A contiguous, low-aligned extraction (UBFX/SBFX, including LSR and a
/// low-bit mask). A wrapped bitfield is an insertion into high bits.
fn extract(mi: MInst) -> Option<(Reg, Reg, Size, bool, u8, u8)> {
    match mi {
        MInst::Bfm { rd, rn, sz, signed, immr, imms } if immr <= imms =>
            Some((rd, rn, sz, signed, immr, imms)),
        MInst::AluRRImmLogic { op: AluOp::And, rd, rn, sz, bits }
            if bits >> 6 == if sz == Size::X { 64 } else { 0 } && u32::from(bits & 63) < sz.bits() - 1 =>
            Some((rd, rn, sz, false, 0, (bits & 63) as u8)),
        _ => None,
    }
}

/// Number of low bits a zero-extending machine definition may set.
fn unsigned_result(mi: MInst) -> Option<(Reg, u8)> {
    match mi {
        MInst::Load { rd, op: LoadOp::U8, .. } => Some((rd, 8)),
        MInst::Load { rd, op: LoadOp::U16, .. } => Some((rd, 16)),
        MInst::Load { rd, op: LoadOp::U32 | LoadOp::S8W | LoadOp::S16W, .. } => Some((rd, 32)),
        MInst::LoadAcquire { rt, size, .. } => Some((rt, 8 << size)),
        MInst::CSel { op: CselOp::Csinc, rd, rn, rm, .. } if rn == zr() && rm == zr() => Some((rd, 1)),
        MInst::AluRRR { op: AluOp::Smulh | AluOp::Umulh, .. } => None,
        MInst::AluRRR { sz: Size::W, rd, .. } | MInst::AluRRRShift { sz: Size::W, rd, .. }
        | MInst::AluRRRExt { sz: Size::W, rd, .. } | MInst::AluRRImm12 { sz: Size::W, rd, .. }
        | MInst::AluRRImmLogic { sz: Size::W, rd, .. } | MInst::BitRR { sz: Size::W, rd, .. }
        | MInst::CSel { sz: Size::W, rd, .. } | MInst::Extr { sz: Size::W, rd, .. }
        | MInst::BfmInsert { sz: Size::W, rd, .. }
        | MInst::AluRRRR { op: Alu3Op::Madd | Alu3Op::Msub, sz: Size::W, rd, .. } => Some((rd, 32)),
        _ => None,
    }
}

/// A shift followed by truncation/extension often lowers to two extracts.
/// Select the final bits directly. Work on virtual registers, before DCE
/// discards the former intermediate and before allocation assigns registers.
fn combine_extracts(c: &mut LowerCtx) {
    for b in &c.mblocks {
        for i in b.start as usize..b.end as usize {
            let (rd, rn, sz, signed, lo, hi) = match c.insts[i] {
                MInst::Bfm { rd, rn, sz, signed: false, immr, imms } if immr > imms => (rd, rn, sz, false, immr, imms),
                MInst::AluRRR { op: AluOp::Orr, sz: Size::W, rd, rn, rm } if rn == zr() => (rd, rm, Size::W, false, 0, 31),
                other => match extract(other) { Some(field) => field, None => continue },
            };
            if !rn.is_virtual() { continue; }
            for j in ((b.start as usize).max(i.saturating_sub(8))..i).rev() {
                let producer = c.insts[j];
                if !writes(producer, rn, &c.call_infos) { continue; }
                if lo == 0 && unsigned_result(producer).is_some_and(|(r, width)| r == rn && width <= hi + u8::from(!signed)) {
                    // A signed extraction is also an identity when its sign bit is clear.
                    c.insts[i] = MInst::Mov { rd, rm: rn };
                    break;
                }
                let Some((mid, src, _, inner_signed, a, z)) = extract(producer) else { break };
                if mid != rn || !src.is_virtual() || c.insts[j + 1..i].iter().any(|&mi| writes(mi, src, &c.call_infos)) { break; }
                if lo > hi {
                    // UBFIZ inserts the low (hi + 1) source bits. A
                    // preceding low mask or zero extension can be read
                    // straight from its source, including across W/X.
                    if a == 0 && !inner_signed {
                        c.insts[i] = MInst::Bfm { signed: false, sz, rd, rn: src, immr: lo, imms: hi.min(z) };
                    }
                    break;
                }
                let last = z - a;
                if lo > last || (inner_signed && hi > last) { break; }
                let signed = signed && hi <= last;
                let end = a + hi.min(last);
                // A signed W result zeros the upper half. An X extraction
                // reaching into that half would sign-extend it instead.
                if signed && sz == Size::W && end >= 32 { break; }
                let width = if end >= 32 { Size::X } else { sz };
                c.insts[i] = MInst::Bfm { signed, sz: width, rd, rn: src, immr: a + lo, imms: end };
                break;
            }
        }
    }
}

/// Folds of an instruction into the ones reading its result, on the
/// machine instructions of each block (whatever made them: the IR-level
/// folds miss those of values the lowering itself creates, and of
/// extractions `combine_extracts` just formed):
///
/// - a left shift by a constant into the additions, subtractions and
///   logical operations reading it: `lsl x8, x1, #3; add x0, x0, x8` is
///   `add x0, x0, x1, lsl #3` ([`fold_shift`]);
/// - one bit, masked or extracted, into the zero test reading it: `and w8,
///   w0, #1; cbz w8` is `tbz w0, #0`, `ubfx x8, x0, #62, #1; cbnz x8` is
///   `tbnz x0, #62` ([`fold_bit_test`]).
///
/// The instruction left without uses goes in `machine_dce`. Only virtual
/// registers: the result defined once (block parameters count), all its
/// uses in the block after it; its source not written again before the
/// last of them, nor the old value of a loop-carried increment before it
/// in the block ([`increments`]). (Before `pair_accesses` and
/// `sink_edge_increments`, which see the folded readers.)
fn fold_into_users(c: &mut LowerCtx) {
    let any_cand = c.insts.iter().any(|mi| {
        matches!(
            *mi,
            MInst::LoadConst { value: 0, .. }
                | MInst::CondBr { kind: CondBrKind::Zero(..) | CondBrKind::NotZero(..), .. }
        ) || shift_of(*mi).is_some()
    });
    if !any_cand {
        return;
    }
    let n = c.vreg_class.len();
    let mut uses = std::mem::take(&mut c.fold_uses);
    uses.clear();
    uses.resize(n, 0);
    let mut defs = std::mem::take(&mut c.fold_defs);
    defs.clear();
    defs.resize(n, 0);
    for i in 0..c.insts.len() {
        let mut mi = c.insts[i];
        mi.visit_operands(&c.call_infos, &mut |r, kind| {
            if let Some(v) = r.as_vreg() {
                let count = if kind == OperandKind::Use { &mut uses } else { &mut defs };
                if let Some(k) = count.get_mut(v.index()) {
                    *k += 1;
                }
            }
        });
    }
    for v in &c.args_pool {
        if let Some(k) = uses.get_mut(v.index()) {
            *k += 1;
        }
    }
    for v in &c.params_pool {
        if let Some(k) = defs.get_mut(v.index()) {
            *k += 1;
        }
    }
    // Block arguments (the results of the increments `sink_edge_increments`
    // moves).
    let mut edge = std::mem::take(&mut c.fold_edge);
    edge.clear();
    edge.resize(n, false);
    for v in &c.args_pool {
        if let Some(e) = edge.get_mut(v.index()) {
            *e = true;
        }
    }
    let mut users: SmallVec<[usize; 8]> = SmallVec::new();
    for b in 0..c.mblocks.len() {
        let (start, end) = (c.mblocks[b].start as usize, c.mblocks[b].end as usize);
        for i in start..end {
            let mi = c.insts[i];
            match mi {
                MInst::LoadConst { rd, value: 0, .. } => {
                    fold_zero(c, &mut uses, &defs, i, end, rd, &mut users);
                }
                mi if shift_of(mi).is_some() => {
                    fold_shift(c, &mut uses, &defs, &edge, start, i, end, &mut users);
                }
                MInst::CondBr { kind: CondBrKind::Zero(..) | CondBrKind::NotZero(..), .. } => {
                    fold_bit_test(c, &mut uses, &defs, &edge, start, i);
                }
                _ => {}
            }
        }
    }
    c.fold_uses = uses;
    c.fold_defs = defs;
    c.fold_edge = edge;
}

/// Use ZR directly where register 31 denotes zero. Immediate adds and
/// address bases, for example, interpret register 31 as SP.
fn zero_operands(mi: &mut MInst, from: Reg) -> u32 {
    let mut n = 0;
    let mut zero = |r: &mut Reg| {
        if *r == from {
            *r = zr();
            n += 1;
        }
    };
    match mi {
        MInst::AluRRR { rn, rm, .. }
        | MInst::AluRRRShift { rn, rm, .. }
        | MInst::CSel { rn, rm, .. }
        | MInst::CCmp { rn, rm, .. }
        | MInst::Extr { rn, rm, .. } => { zero(rn); zero(rm); }
        MInst::AluRRRR { rn, rm, ra, .. } => { zero(rn); zero(rm); zero(ra); }
        MInst::AluRRRExt { rm, .. } => zero(rm),
        MInst::AluRRImmLogic { rn, .. } | MInst::Bfm { rn, .. }
        | MInst::BfmInsert { src: rn, .. } | MInst::CCmpImm { rn, .. }
        | MInst::BitRR { rn, .. } | MInst::MovToFpu { rn, .. }
        | MInst::IntToFpu { rn, .. } => zero(rn),
        MInst::Store { op: StoreOp::B8 | StoreOp::H16 | StoreOp::W32 | StoreOp::X64, rt, .. }
        | MInst::StoreRelease { rt, .. } => zero(rt),
        MInst::StorePair { op: StoreOp::W32 | StoreOp::X64, rt1, rt2, .. } => { zero(rt1); zero(rt2); }
        _ => {}
    }
    n
}

fn fold_zero(c: &mut LowerCtx, uses: &mut [u32], defs: &[u32], i: usize, end: usize, r: Reg, users: &mut SmallVec<[usize; 8]>) {
    let Some(v) = r.as_vreg() else { return };
    let total = uses[v.index()];
    if defs[v.index()] != 1 || total == 0 { return; }
    users.clear();
    let mut seen = 0;
    for j in i + 1..end.min(i + 33) {
        let mut mi = c.insts[j];
        let mut count = 0;
        mi.visit_operands(&c.call_infos, &mut |op, k| count += u32::from(*op == r && k == OperandKind::Use));
        if count == 0 { continue; }
        if zero_operands(&mut mi, r) != count { return; }
        users.push(j);
        seen += count;
        if seen == total {
            for &j in users.iter() { zero_operands(&mut c.insts[j], r); }
            uses[v.index()] = 0;
            return;
        }
    }
}

/// Does `mi` write `r` (a definition of any kind)?
fn writes(mi: MInst, r: Reg, infos: &[CallInfo]) -> bool {
    let mut mi = mi;
    let mut w = false;
    mi.visit_operands(infos, &mut |o, kind| w |= *o == r && kind != OperandKind::Use);
    w
}

/// Is there, in `insts`, a loop-carried increment of `x` (`add next, x,
/// #k`, `next` a block argument: what `sink_edge_increments` moves after
/// the instructions reading `x`)? A fold that has `x` read later than its
/// result was keeps the old and the new value both live wherever the
/// increment cannot follow (past a call, a branch): a copy on the back edge
/// for an instruction saved. The folds leave such an `x` alone.
fn increments(insts: &[MInst], edge: &[bool], x: Reg) -> bool {
    insts.iter().any(|mi| {
        matches!(*mi, MInst::AluRRImm12 { op: AluOp::Add | AluOp::Sub, rd, rn, .. }
            if rn == x && rd.as_vreg().is_some_and(|v| edge.get(v.index()).copied().unwrap_or(false)))
    })
}

/// Recognizes a constant shift (`lsl`, `lsr`, `asr`) or rotate (`ror`) in
/// machine form: `(sz, rd, rn, shift, amt, reads_of_rn)`.
fn shift_of(mi: MInst) -> Option<(Size, Reg, Reg, ShiftOp, u8, u32)> {
    match mi {
        // `ubfm t, x, #(size - k), #(size - 1 - k)` is `lsl t, x, #k`.
        MInst::Bfm { signed: false, sz, rd, rn, immr, imms }
            if immr == imms + 1 && u32::from(immr) < sz.bits() =>
        {
            Some((sz, rd, rn, ShiftOp::Lsl, (sz.bits() - u32::from(immr)) as u8, 1))
        }
        // `ubfm`/`sbfm t, x, #k, #(size - 1)` is `lsr`/`asr t, x, #k`.
        MInst::Bfm { signed, sz, rd, rn, immr, imms }
            if imms == (sz.bits() - 1) as u8 && immr > 0 && u32::from(immr) < sz.bits() =>
        {
            Some((sz, rd, rn, if signed { ShiftOp::Asr } else { ShiftOp::Lsr }, immr, 1))
        }
        // `extr t, x, x, #k` is `ror t, x, #k`.
        MInst::Extr { sz, rd, rn, rm, lsb }
            if rn == rm && lsb > 0 && u32::from(lsb) < sz.bits() =>
        {
            Some((sz, rd, rn, ShiftOp::Ror, lsb, 2))
        }
        _ => None,
    }
}

/// `lsl`/`lsr`/`asr`/`ror t, x, #k` at `i` (its block ending at `end`) into
/// every instruction reading `t`, each an addition, subtraction or logical
/// operation of the same width reading it once (`ror` into logical ops only):
/// `t` as the second operand becomes `x, shift #k` (as the first, of a
/// commutative operation, the operands swap). The result of each is the same:
/// the shifted operand is `t`'s value, the width the same, and the flags of
/// `adds`, `subs`, `ands` and `bics` are those of the same operation on the
/// same values (`adds` and `ands` give the same flags either way round). `t`
/// has one definition, so every use of it reads this one; `x` is not written
/// between it and the last reader, so each reads the same `x`. Shared by
/// several, only into additions and subtractions and only `lsl` by up to 4
/// (free in the adder of Apple and recent Arm cores, LLVM's `lsl-fast`;
/// otherwise the shift would be paid at each use). Returns whether it folded.
#[allow(clippy::too_many_arguments)]
fn fold_shift(
    c: &mut LowerCtx,
    uses: &mut [u32],
    defs: &[u32],
    edge: &[bool],
    start: usize,
    i: usize,
    end: usize,
    users: &mut SmallVec<[usize; 8]>,
) -> bool {
    const WINDOW: usize = 32;
    let Some((sz, t, x, shift, k, old_x_reads)) = shift_of(c.insts[i]) else { return false };
    let (Some(tv), Some(xv)) = (t.as_vreg(), x.as_vreg()) else { return false };
    if t == x {
        return false;
    }
    let n = uses[tv.index()] as usize;
    if n == 0 || defs[tv.index()] != 1 || (n > 1 && (shift != ShiftOp::Lsl || k > 4)) {
        return false;
    }
    users.clear();
    for j in i + 1..end.min(i + 1 + WINDOW) {
        let mut mi = c.insts[j];
        let (mut reads, mut writes_x) = (0u32, false);
        mi.visit_operands(&c.call_infos, &mut |r, kind| {
            reads += u32::from(*r == t && kind == OperandKind::Use);
            writes_x |= *r == x && kind != OperandKind::Use;
        });
        if reads > 0 {
            let MInst::AluRRR { op, sz: usz, rm, .. } = mi else { return false };
            let commutes = matches!(op, AluOp::Add | AluOp::Adds | AluOp::And | AluOp::Orr | AluOp::Eor | AluOp::Ands);
            let foldable = match op {
                AluOp::Add | AluOp::Sub | AluOp::Adds | AluOp::Subs => shift != ShiftOp::Ror,
                AluOp::And | AluOp::Orr | AluOp::Eor | AluOp::Ands | AluOp::Bic | AluOp::Orn | AluOp::Eon | AluOp::Bics => n == 1,
                _ => false,
            };
            if !foldable || usz != sz || reads != 1 || (rm != t && !commutes) {
                return false;
            }
            users.push(j);
        }
        // `x` written before a reader still to come (the last reader may
        // write it: it reads its operands first).
        if writes_x && users.len() < n {
            return false;
        }
        if users.len() == n {
            break;
        }
    }
    if users.len() != n || increments(&c.insts[start..users[n - 1]], edge, x) {
        return false;
    }
    for &j in users.iter() {
        let MInst::AluRRR { op, sz, rd, rn, rm } = c.insts[j] else { unreachable!("checked above") };
        let rn = if rm == t { rn } else { rm };
        c.insts[j] = MInst::AluRRRShift { op, sz, rd, rn, rm: x, shift, amt: k };
    }
    // The readers of `t` now read `x`; the shift goes.
    uses[tv.index()] = 0;
    uses[xv.index()] = uses[xv.index()] + n as u32 - old_x_reads;
    true
}

/// `cbz t` or `cbnz t` at `i` (its block starting at `start`), `t` read
/// by nothing else and defined once, a few instructions before, as one bit
/// `j` of `x`: `and t, x, #(1 << j)` (with `j` below the width the branch
/// tests: an `x` mask leaves the upper half of `t` to a `w` test, a `w`
/// one zeros it) or `ubfx`/`sbfx t, x, #j, #1`. `t` is zero exactly when
/// bit `j` of `x` is, so the branch is `tbz x, #j` or `tbnz x, #j`, with
/// `x` not written in between. (A test bit reaches 32 KB, not a `cbz`'s
/// 1 MB: one out of reach is emitted long, see `far_tests` in
/// `emit::finish`.)
fn fold_bit_test(c: &mut LowerCtx, uses: &mut [u32], defs: &[u32], edge: &[bool], start: usize, i: usize) {
    const WINDOW: usize = 16;
    let MInst::CondBr { kind, taken, not_taken } = c.insts[i] else { return };
    let (t, csz, set) = match kind {
        CondBrKind::Zero(t, csz) => (t, csz, false),
        CondBrKind::NotZero(t, csz) => (t, csz, true),
        _ => return,
    };
    let Some(tv) = t.as_vreg() else { return };
    if uses[tv.index()] != 1 || defs[tv.index()] != 1 {
        return;
    }
    for j in (start.max(i.saturating_sub(WINDOW))..i).rev() {
        let mi = c.insts[j];
        if !writes(mi, t, &c.call_infos) {
            continue;
        }
        let (x, bit) = match mi {
            MInst::Bfm { rd, rn, immr, imms, .. } if rd == t && immr == imms => (rn, immr),
            MInst::AluRRImmLogic { op: AluOp::And, sz, rd, rn, bits } if rd == t => {
                // A single bit `1 << j` is the element of the register's
                // size rotated right by `size - j`.
                let size = sz.bits();
                let bit = (2 * size - u32::from((bits >> 6) & 63)) % size;
                if bit >= csz.bits().min(size) || logical_imm(1u64 << bit, size) != Some(bits) {
                    return;
                }
                (rn, bit as u8)
            }
            _ => return,
        };
        if !x.is_virtual()
            || x == t
            || (j + 1..i).any(|m| writes(c.insts[m], x, &c.call_infos))
            || increments(&c.insts[start..i], edge, x)
        {
            return;
        }
        c.insts[i] = MInst::CondBr { kind: CondBrKind::TestBit(x, bit, set), taken, not_taken };
        // The branch reads `x` in place of the dead mask or extraction.
        uses[tv.index()] = 0;
        return;
    }
}

/// A constant rematerialized at each use (see `mark_fresh`) that
/// another such constant of the same block already holds, a few
/// instructions before and with no call in between, is that register:
/// `mov w9, #1; strb w9, [x0, #8]; mov w9, #1; strb w9, [x0, #9]` sets
/// `w9` once. (Under register pressure the allocator rematerializes it.)
fn reuse_consts(
    insts: &mut Vec<MInst>,
    mblocks: &mut [MBlock],
    args_pool: &mut [VReg],
    infos: &[CallInfo],
    fresh: &[bool],
    gone: &mut Vec<bool>,
) {
    const WINDOW: usize = 24;
    // A zero vector serves fills further apart: vector registers are
    // seldom short in the integer code around them.
    const VEC_WINDOW: usize = 64;
    if !fresh.iter().any(|&x| x) {
        return;
    }
    // Machine block of the uses of each fresh constant (`MULTI`: several;
    // such a register is never replaced).
    const MULTI: u32 = u32::MAX - 1;
    let mut use_blk = vec![NONE; fresh.len()];
    let mut note = |r: Reg, k: usize| {
        if let Some(v) = r.as_vreg()
            && let Some(u) = use_blk.get_mut(v.0 as usize)
        {
            if *u == NONE {
                *u = k as u32;
            } else if *u != k as u32 {
                *u = MULTI;
            }
        }
    };
    for (k, mb) in mblocks.iter().enumerate() {
        for inst in &insts[mb.start as usize..mb.end as usize] {
            inst.visit_operands_ref(infos, |r, kind| {
                if matches!(kind, OperandKind::Use) {
                    note(r, k)
                }
            });
        }
        for &a in &args_pool[mb.args.0 as usize..mb.args.1 as usize] {
            note(Reg::vreg(a), k);
        }
    }
    let is_fresh = |r: Reg| r.as_vreg().is_some_and(|v| fresh.get(v.0 as usize).copied().unwrap_or(false));
    gone.clear();
    gone.resize(insts.len(), false);
    let mut any = false;
    // (register contents, vector register, register, position)
    let mut held: SmallVec<[(u64, bool, Reg, usize); 8]> = SmallVec::new();
    // Replacement of each fresh constant vreg (indexed by vreg; `None`:
    // kept), and the vregs set in the current block, to reset it.
    let mut map: Vec<Option<Reg>> = vec![None; fresh.len()];
    let mut mapped: SmallVec<[usize; 8]> = SmallVec::new();
    let lookup = |map: &[Option<Reg>], r: Reg| r.as_vreg().and_then(|v| map.get(v.0 as usize).copied().flatten());
    for (k, mb) in mblocks.iter().enumerate() {
        let (s, e) = (mb.start as usize, mb.end as usize);
        held.clear();
        for v in mapped.drain(..) {
            map[v] = None;
        }
        for i in s..e {
            if !mapped.is_empty() {
                insts[i].visit_operands(infos, &mut |r, k| {
                    if matches!(k, OperandKind::Use)
                        && let Some(to) = lookup(&map, *r)
                    {
                        *r = to;
                    }
                });
            }
            match insts[i] {
                MInst::LoadConst { sz, rd, value } if is_fresh(rd) && use_blk[rd.as_vreg().unwrap().0 as usize] == k as u32 => {
                    let bits = if sz == Size::W { value & 0xffff_ffff } else { value };
                    held.retain(|h| i - h.3 <= if h.1 { VEC_WINDOW } else { WINDOW });
                    if let Some(&(_, _, r0, _)) = held.iter().find(|h| h.0 == bits && !h.1) {
                        let v = rd.as_vreg().unwrap().0 as usize;
                        map[v] = Some(r0);
                        mapped.push(v);
                        gone[i] = true;
                        any = true;
                    } else {
                        held.push((bits, false, rd, i));
                    }
                }
                // The zero vector of an inline zero fill (`lower_memop`):
                // one `movi` for the fills of a block.
                MInst::VecLoadConst { rd, bits: [0, 0] } if is_fresh(rd) && use_blk[rd.as_vreg().unwrap().0 as usize] == k as u32 => {
                    held.retain(|h| i - h.3 <= if h.1 { VEC_WINDOW } else { WINDOW });
                    if let Some(&(_, _, r0, _)) = held.iter().find(|h| h.1) {
                        let v = rd.as_vreg().unwrap().0 as usize;
                        map[v] = Some(r0);
                        mapped.push(v);
                        gone[i] = true;
                        any = true;
                    } else {
                        held.push((0, true, rd, i));
                    }
                }
                ref mi if mi.is_call() => held.clear(),
                _ => {}
            }
        }
        if !mapped.is_empty() {
            for a in &mut args_pool[mb.args.0 as usize..mb.args.1 as usize] {
                if let Some(to) = lookup(&map, Reg::vreg(*a)) {
                    *a = to.as_vreg().unwrap();
                }
            }
        }
    }
    if !any {
        return;
    }
    let mut w = 0;
    for mb in mblocks.iter_mut() {
        let start = w;
        for i in mb.start as usize..mb.end as usize {
            if !gone[i] {
                insts[w] = insts[i];
                w += 1;
            }
        }
        mb.start = start as u32;
        mb.end = w as u32;
    }
    insts.truncate(w);
}

/// The memory a zero store writes: `strb`/`strh`/`str` of the zero
/// register, or `stp` of two. `(base, offset, size)`.
fn zero_store(mi: &MInst) -> Option<(ZeroBase, i64, i64)> {
    let (op, mem, n) = match *mi {
        MInst::Store { op: op @ (StoreOp::B8 | StoreOp::H16 | StoreOp::W32 | StoreOp::X64), rt, mem } if rt == zr() => (op, mem, 1),
        MInst::StorePair { op: op @ (StoreOp::W32 | StoreOp::X64), rt1, rt2, mem } if rt1 == zr() && rt2 == zr() => (op, mem, 2),
        _ => return None,
    };
    let size = n << op.log2();
    let (base, off) = match mem {
        AMode::RegOff { rn, off } if rn.is_virtual() => (ZeroBase::Reg(rn), off),
        AMode::Slot { slot, off } => (ZeroBase::Slot(slot), off),
        AMode::OutArg { off } => (ZeroBase::Out, off),
        _ => return None,
    };
    // The end of the bytes must be an offset too (`off + size` below).
    off.checked_add(size)?;
    Some((base, off, size))
}

/// The base of a zero store's address (see `merge_zero_stores`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ZeroBase {
    Reg(Reg),
    Slot(u32),
    Out,
}

impl ZeroBase {
    fn amode(self, off: i64) -> AMode {
        match self {
            ZeroBase::Reg(rn) => AMode::RegOff { rn, off },
            ZeroBase::Slot(slot) => AMode::Slot { slot, off },
            ZeroBase::Out => AMode::OutArg { off },
        }
    }

    /// A store of `size` bytes at `off` is one `str` / `stur`: a scaled
    /// unsigned or an unscaled signed 9-bit offset. A slot's final offset
    /// is only known after frame layout, which aligns a slot to its widest
    /// store at a multiple of the store's size (`emit`'s `align_of`): such
    /// a store is at a multiple of its size from sp.
    fn fits(self, off: i64, size: i64) -> bool {
        match self {
            ZeroBase::Reg(_) | ZeroBase::Out => (-256..256).contains(&off) || (off >= 0 && off % size == 0 && off / size < 4096),
            ZeroBase::Slot(_) => off >= 0 && off % size == 0,
        }
    }

    /// Two stores of `size` bytes at `off` and `off + size` make one `stp`.
    fn pairs(self, off: i64, size: i64) -> bool {
        size >= 4 && off % size == 0 && (-64 * size..63 * size).contains(&off)
    }
}

/// The fewest zero stores that write exactly the bytes `lo..hi` (of `base`):
/// the widest stores that fit, the last one overlapping the one before it
/// when the length is not a multiple (`stur wzr, [x, #1]; stur wzr, [x,
/// #4]` for 7 bytes), or naturally aligned pieces when they take no more
/// instructions (or the overlap does not fit). `(offset, size)`,
/// ascending; `None` when some byte has no store that fits.
fn plan_zero_range(base: ZeroBase, lo: i64, hi: i64) -> Option<SmallVec<[(i64, i64); 8]>> {
    let len = hi - lo;
    let mut best: Option<SmallVec<[(i64, i64); 8]>> = None;
    // Overlapping: chunks of the widest size, the last one ending at `hi`.
    let s = [8i64, 4, 2, 1].into_iter().find(|&s| s <= len)?;
    let mut over: SmallVec<[(i64, i64); 8]> = SmallVec::new();
    let mut p = lo;
    // `s <= hi - p`, not `p + s <= hi`: `hi` may be near `i64::MAX`.
    while s <= hi - p {
        over.push((p, s));
        p += s;
    }
    if p < hi {
        over.push((hi - s, s));
    }
    if over.iter().all(|&(o, s)| base.fits(o, s)) {
        best = Some(over);
    }
    // Greedy: the widest store that fits at each byte.
    let mut greedy: SmallVec<[(i64, i64); 8]> = SmallVec::new();
    let mut p = lo;
    while p < hi {
        let s = [8i64, 4, 2, 1].into_iter().find(|&s| s <= hi - p && base.fits(p, s))?;
        greedy.push((p, s));
        p += s;
    }
    if best.as_ref().is_none_or(|b| zero_cost(base, b) >= zero_cost(base, &greedy)) {
        best = Some(greedy);
    }
    best
}

/// Instructions for the planned stores once `pair_accesses` has made
/// `stp`s of the adjacent ones of 4 or 8 bytes.
fn zero_cost(base: ZeroBase, plan: &[(i64, i64)]) -> usize {
    let mut n = 0;
    let mut k = 0;
    while k < plan.len() {
        let (o, s) = plan[k];
        if k + 1 < plan.len() && plan[k + 1] == (o + s, s) && base.pairs(o, s) {
            k += 2;
        } else {
            k += 1;
        }
        n += 1;
    }
    n
}

/// Merges the stores of zero to adjacent or overlapping bytes off one base
/// within a block (`strb wzr` x 4 -> `str wzr`, 7 bytes -> two `stur
/// wzr`), before `pair_accesses` pairs what results. A run only spans
/// instructions that cannot see memory (no `Raw`, call, barrier, atomic,
/// trap or load: a store never moves before a load that may fault) or
/// that store to memory surely apart from every byte of the run
/// (`disjoint`), and that do not redefine the base register, so each
/// store may move anywhere within it. Volatile accesses sit between
/// `CompilerBarrier`s and so are never part of a run. Merged only when the
/// result takes fewer instructions; each store fits its offset form
/// (`ZeroBase::fits`). `FORGE_NO_NARROW_PEEPHOLE=1` turns it off.
fn merge_zero_stores(insts: &mut Vec<MInst>, mblocks: &mut [MBlock], gone: &mut Vec<bool>, infos: &[CallInfo]) {
    const WINDOW: usize = 24;
    if !crate::narrow_peephole() {
        return;
    }
    gone.clear();
    gone.resize(insts.len(), false);
    let mut any = false;
    // (position, offset, size) of the run's stores, and the other accesses
    // they move past.
    let mut run: SmallVec<[(usize, i64, i64); 16]> = SmallVec::new();
    let mut passed: SmallVec<[(usize, AMode, i64); 8]> = SmallVec::new();
    for mb in mblocks.iter() {
        let (s, e) = (mb.start as usize, mb.end as usize);
        let mut i = s;
        while i < e {
            let Some((base, off0, size0)) = (if gone[i] { None } else { zero_store(&insts[i]) }) else {
                i += 1;
                continue;
            };
            run.clear();
            passed.clear();
            run.push((i, off0, size0));
            let mut j = i + 1;
            while j < e && j < i + WINDOW {
                if let Some((b, off, size)) = zero_store(&insts[j])
                    && b == base
                {
                    run.push((j, off, size));
                    j += 1;
                    continue;
                }
                let mi = &insts[j];
                if matches!(mi, MInst::Raw { .. }) {
                    break;
                }
                // A load ends the run too: one that faults must see none of
                // the stores after it done.
                match mem_effect(mi) {
                    0 => {}
                    _ => match (mi, access_of(mi)) {
                        (MInst::Store { .. } | MInst::StorePair { .. }, Some((m, n))) if passed.len() < 8 => {
                            passed.push((j, m, n));
                        }
                        _ => break,
                    },
                }
                let mut redefines = false;
                let mut mi = insts[j];
                mi.visit_operands(infos, &mut |r, k| {
                    if !matches!(k, OperandKind::Use) && ZeroBase::Reg(*r) == base {
                        redefines = true;
                    }
                });
                if redefines {
                    break;
                }
                j += 1;
            }
            // Every access passed is apart from every byte of the run (cut
            // the run before the first that is not).
            while let Some(&(p, ..)) = passed.iter().find(|&&(_, m, n)| !run.iter().all(|&(_, off, size)| disjoint(base.amode(off), size, m, n))) {
                run.retain(|r| r.0 < p);
                passed.retain(|q| q.0 < p);
            }
            let next = run.last().map_or(i + 1, |r| r.0 + 1);
            if run.len() >= 2 {
                // The union of the bytes, as maximal ranges.
                let mut spans: SmallVec<[(i64, i64); 8]> = run.iter().map(|&(_, off, size)| (off, off + size)).collect();
                spans.sort_unstable();
                let mut ranges: SmallVec<[(i64, i64); 8]> = SmallVec::new();
                for (lo, hi) in spans {
                    match ranges.last_mut() {
                        Some(last) if lo <= last.1 => last.1 = last.1.max(hi),
                        _ => ranges.push((lo, hi)),
                    }
                }
                let mut plan: SmallVec<[(i64, i64); 16]> = SmallVec::new();
                let mut ok = true;
                for &(lo, hi) in &ranges {
                    match plan_zero_range(base, lo, hi) {
                        Some(p) => plan.extend(p),
                        None => {
                            ok = false;
                            break;
                        }
                    }
                }
                // What the run takes once `pair_accesses` has paired it.
                let mut singles: SmallVec<[(i64, i64); 16]> = SmallVec::new();
                let mut before = 0;
                for &(pos, off, size) in &run {
                    if matches!(insts[pos], MInst::StorePair { .. }) {
                        before += 1;
                    } else {
                        singles.push((off, size));
                    }
                }
                singles.sort_unstable();
                before += zero_cost(base, &singles);
                if ok && plan.len() <= run.len() && zero_cost(base, &plan) < before {
                    for (k, &(pos, ..)) in run.iter().enumerate() {
                        if let Some(&(off, size)) = plan.get(k) {
                            let op = match size {
                                1 => StoreOp::B8,
                                2 => StoreOp::H16,
                                4 => StoreOp::W32,
                                _ => StoreOp::X64,
                            };
                            insts[pos] = MInst::Store { op, rt: zr(), mem: base.amode(off) };
                        } else {
                            gone[pos] = true;
                        }
                    }
                    any = true;
                }
            }
            i = next;
        }
    }
    if !any {
        return;
    }
    let mut w = 0;
    for mb in mblocks.iter_mut() {
        let start = w;
        for i in mb.start as usize..mb.end as usize {
            if !gone[i] {
                insts[w] = insts[i];
                w += 1;
            }
        }
        mb.start = start as u32;
        mb.end = w as u32;
    }
    insts.truncate(w);
}

/// Merges loads (stores) of 4-, 8- or 16-byte registers from adjacent addresses
/// off one base into `ldp` (`stp`), like LLVM's load/store optimizer. A load
/// moves up to its partner past instructions that do not write memory, a
/// store moves down to its partner past instructions that do not touch it;
/// and each past the loads and stores of memory that is surely not theirs
/// (`disjoint`): a copy from one stack slot to another, word by word, is
/// `ldp; stp`. Neither moves past an instruction that writes a register it
/// reads (`clear_of`), nor a load past one that reads its destination.
/// A load pair that would read part of its bytes from a store in flight
/// stays two loads (see [`Forwarding`]).
fn pair_accesses(
    insts: &mut Vec<MInst>,
    mblocks: &mut [MBlock],
    gone: &mut Vec<bool>,
    vreg_class: &mut Vec<RegClass>,
    infos: &[CallInfo],
) {
    const WINDOW: usize = 12;
    gone.clear();
    gone.resize(insts.len(), false);
    let mut any = false;
    let aware = forward_aware_pairing();
    let mut fw: Option<Forwarding> = None;
    for (bi, mb) in mblocks.iter().enumerate() {
        let (s, e) = (mb.start as usize, mb.end as usize);
        for i in s..e {
            if gone[i] {
                continue;
            }
            match insts[i] {
                MInst::Load { op: op @ (LoadOp::X64 | LoadOp::U32 | LoadOp::S32 | LoadOp::F32 | LoadOp::F64 | LoadOp::Q128), rd, mem } if rd.is_virtual() => {
                    let size = 1i64 << op.log2();
                    // The stores passed on the way down.
                    let mut stores: SmallVec<[(AMode, i64); 4]> = SmallVec::new();
                    for j in i + 1..(i + WINDOW).min(e) {
                        if gone[j] {
                            continue;
                        }
                        if let MInst::Load { op: op2, rd: rd2, mem: m2 } = insts[j]
                            && op2 == op
                            && rd2.is_virtual()
                            && rd2 != rd
                        {
                            let pair = if next_to(mem, m2, size) {
                                Some(MInst::LoadPair { op, rd1: rd, rd2, mem })
                            } else if next_to(m2, mem, size) {
                                Some(MInst::LoadPair { op, rd1: rd2, rd2: rd, mem: m2 })
                            } else {
                                None
                            };
                            if let Some(p) = pair {
                                // The second load moves up past them: its
                                // base must not change on the way (nor be
                                // the first load's destination), and its
                                // destination must be neither read nor
                                // written there.
                                let base = amode_regs(m2);
                                let regs_ok = !base.contains(&Some(rd))
                                    && clear_of(&insts[i + 1..j], &gone[i + 1..j], infos, &[Some(rd2), base[0], base[1]], Some(rd2));
                                if regs_ok
                                    && stores.iter().all(|&(m, n)| disjoint(m, n, m2, size))
                                    && !(aware && fw.get_or_insert_with(|| Forwarding::new(mblocks, insts)).stored_before(insts, gone, bi, i, p))
                                {
                                    insts[i] = p;
                                    gone[j] = true;
                                    any = true;
                                }
                                break;
                            }
                        }
                        if mem_effect(&insts[j]) == 2 {
                            match insts[j] {
                                MInst::Store { .. } | MInst::StorePair { .. } if stores.len() < 4 => stores.push(access_of(&insts[j]).unwrap()),
                                _ => break,
                            }
                        }
                    }
                }
                MInst::Store { op: op @ (StoreOp::X64 | StoreOp::W32 | StoreOp::F32 | StoreOp::F64 | StoreOp::Q128), rt, mem }
                    if rt.is_virtual() || rt == zr() =>
                {
                    let size = 1i64 << op.log2();
                    for j in i + 1..(i + WINDOW).min(e) {
                        if gone[j] {
                            continue;
                        }
                        if let MInst::Store { op: op2, rt: rt2, mem: m2 } = insts[j]
                            && op2 == op
                        {
                            let pair = if next_to(mem, m2, size) {
                                Some(MInst::StorePair { op, rt1: rt, rt2, mem })
                            } else if next_to(m2, mem, size) {
                                Some(MInst::StorePair { op, rt1: rt2, rt2: rt, mem: m2 })
                            } else {
                                None
                            };
                            if let Some(p) = pair {
                                // The first store moves down to the second:
                                // its value and base must not change on
                                // the way.
                                let base = amode_regs(mem);
                                let src = (rt != zr()).then_some(rt);
                                if clear_of(&insts[i + 1..j], &gone[i + 1..j], infos, &[src, base[0], base[1]], None) {
                                    insts[j] = p;
                                    gone[i] = true;
                                    any = true;
                                }
                                break;
                            }
                        }
                        // The store moves down past the accesses of other
                        // memory.
                        if mem_effect(&insts[j]) != 0 && !access_of(&insts[j]).is_some_and(|(m, n)| disjoint(mem, size, m, n)) {
                            break;
                        }
                    }
                }
                _ => {}
            }
        }
    }
    any |= zero_q_runs(insts, mblocks, gone, vreg_class, infos);
    if !any {
        return;
    }
    // Compact, fixing the block ranges (blocks are in instruction order).
    let mut w = 0;
    for mb in mblocks.iter_mut() {
        let start = w;
        for i in mb.start as usize..mb.end as usize {
            if !gone[i] {
                insts[w] = insts[i];
                w += 1;
            }
        }
        mb.start = start as u32;
        mb.end = w as u32;
    }
    insts.truncate(w);
}

/// `FORGE_NO_FORWARD_AWARE_PAIRING=1` pairs loads whatever stores they
/// read from (see [`Forwarding`]).
fn forward_aware_pairing() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !std::env::var("FORGE_NO_FORWARD_AWARE_PAIRING").is_ok_and(|v| v != "0"))
}

/// The `asize` bytes at `a` and the `bsize` bytes at `b` surely overlap:
/// one base (register, stack slot or frame area) and intersecting offsets.
fn overlaps(a: AMode, asize: i64, b: AMode, bsize: i64) -> bool {
    let apart = |o1: i64, o2: i64| {
        o2.wrapping_sub(o1) as u64 >= asize as u64 && o1.wrapping_sub(o2) as u64 >= bsize as u64
    };
    match (a, b) {
        (AMode::RegOff { rn, off }, AMode::RegOff { rn: rn2, off: off2 }) => rn == rn2 && !apart(off, off2),
        (AMode::Slot { slot, off }, AMode::Slot { slot: s2, off: off2 }) => slot == s2 && !apart(off, off2),
        (AMode::OutArg { off }, AMode::OutArg { off: off2 }) | (AMode::InArg { off }, AMode::InArg { off: off2 }) => {
            !apart(off, off2)
        }
        _ => false,
    }
}

/// Store-to-load forwarding ahead of a candidate `ldp`.
///
/// Apple cores hand a stored register to a later load of the same address
/// and size, but an `ldp` that reads part of its bytes from a store still
/// in flight (and the rest from another store or from memory) does not
/// take that path and waits for the store to complete: on an M4 Pro,
/// `str x, [p, #8]; ldp x, x, [p]` in a dependent chain runs about 1.5
/// times slower than the same with two `ldr`. Unoptimized code keeps every
/// variable in memory and reloads what it has just stored, so a load that
/// would read a store of the last few instructions stays single, unless
/// that store wrote exactly the bytes of the pair. The scan follows
/// unconditional jumps back (unoptimized code splits straight-line code
/// into blocks), up to `FORWARD_WINDOW` live instructions.
struct Forwarding<'a> {
    mblocks: &'a [MBlock],
    /// Position of the one block that ends in a `jump` to each block id
    /// (`NONE`: no such block, or several).
    jumped_from: Vec<u32>,
}

const FORWARD_WINDOW: usize = 16;
const FORWARD_HOPS: usize = 4;

impl<'a> Forwarding<'a> {
    fn new(mblocks: &'a [MBlock], insts: &[MInst]) -> Self {
        let ids = mblocks.iter().map(|mb| mb.id as usize + 1).max().unwrap_or(0);
        let mut jumped_from = vec![NONE; ids];
        let mut jumps = vec![0u8; ids];
        for (k, mb) in mblocks.iter().enumerate() {
            if mb.end > mb.start
                && let MInst::Jump { target } = insts[mb.end as usize - 1]
                && let Some(n) = jumps.get_mut(target as usize)
            {
                *n = n.saturating_add(1);
                jumped_from[target as usize] = k as u32;
            }
        }
        for (from, n) in jumped_from.iter_mut().zip(&jumps) {
            if *n != 1 {
                *from = NONE;
            }
        }
        Forwarding { mblocks, jumped_from }
    }

    /// A store in the few instructions before `i` (in block `bi`) writes
    /// part of what the load pair `pair` reads, but not all of it from
    /// the same address.
    fn stored_before(&self, insts: &[MInst], gone: &[bool], mut bi: usize, mut i: usize, pair: MInst) -> bool {
        let (mem, size) = access_of(&pair).unwrap();
        let mut budget = FORWARD_WINDOW;
        for _ in 0..FORWARD_HOPS {
            let start = self.mblocks[bi].start as usize;
            while i > start {
                i -= 1;
                if gone[i] {
                    continue;
                }
                if budget == 0 {
                    return false;
                }
                budget -= 1;
                match insts[i] {
                    MInst::Store { .. } | MInst::StorePair { .. } => {
                        let (m, n) = access_of(&insts[i]).unwrap();
                        if overlaps(m, n, mem, size) {
                            // A store of exactly these bytes (an `stp` of
                            // the same pair) leaves the pair as it was.
                            return (m, n) != (mem, size);
                        }
                    }
                    _ if mem_effect(&insts[i]) == 2 => return false,
                    _ => {}
                }
            }
            // On into the block that jumps here, before its jump.
            let from = self.jumped_from[self.mblocks[bi].id as usize];
            if from == NONE {
                return false;
            }
            bi = from as usize;
            i = self.mblocks[bi].end as usize - 1;
        }
        false
    }
}

/// A `stp xzr, xzr` off a register, a stack slot or the outgoing
/// argument area at an offset that is a multiple of 16 (so a `stp q` there
/// is encodable: a slot holding one is 16-byte aligned, see
/// `emit::layout_frame`).
fn zero_q_pair(mi: &MInst) -> Option<(ZeroBase, i64)> {
    let MInst::StorePair { op: StoreOp::X64, rt1, rt2, mem } = *mi else { return None };
    if rt1 != zr() || rt2 != zr() {
        return None;
    }
    let (base, off) = match mem {
        AMode::RegOff { rn, off } if rn.is_virtual() && (-1024..=992).contains(&off) => (ZeroBase::Reg(rn), off),
        AMode::Slot { slot, off } if off >= 0 => (ZeroBase::Slot(slot), off),
        AMode::OutArg { off } if (0..=992).contains(&off) => (ZeroBase::Out, off),
        _ => return None,
    };
    (off % 16 == 0).then_some((base, off))
}

/// Runs of `stp xzr, xzr` over adjacent 16-byte chunks of one base (the
/// merged field stores of a struct literal) become `stp q` of a zeroed
/// vector register: 32 bytes per instruction instead of 16. The `stp`s of
/// a run need not be next to each other nor in address order: the run
/// spans instructions that do not see memory and do not redefine the base,
/// stores of zero (which commute with the run's), and stores surely apart
/// from every byte of the run (`disjoint`), so each of its chunks may be
/// written anywhere between its first and last store (the `stp q`s take the
/// first places). Loads end a run: one that faults must not see later
/// stores done. One zeroed register serves
/// every run of a block up to a call (which clobbers it), and is set up
/// only when that saves an instruction overall: a run of `n` chunks saves
/// `n / 2`, the `movi` costs one. An odd chunk stays a `stp xzr`.
/// `FORGE_NO_NARROW_PEEPHOLE=1` turns it off.
fn zero_q_runs(insts: &mut [MInst], mblocks: &[MBlock], gone: &mut [bool], vreg_class: &mut Vec<RegClass>, infos: &[CallInfo]) -> bool {
    const WINDOW: usize = 24;
    if !crate::narrow_peephole() {
        return false;
    }
    // A run: its base, the positions of its stores (ascending) and its
    // lowest offset; the chunks are at `off0 + 16 * k`.
    struct Run {
        base: ZeroBase,
        pos: SmallVec<[usize; 8]>,
        off0: i64,
    }
    let mut runs: Vec<Run> = Vec::new();
    let mut claimed = vec![false; insts.len()];
    let mut found: SmallVec<[(usize, i64); 16]> = SmallVec::new();
    let mut any = false;
    for mb in mblocks.iter() {
        let (s, e) = (mb.start as usize, mb.end as usize);
        runs.clear();
        // The runs of each stretch between calls.
        let mut seg_start = 0;
        let mut i = s;
        let flush = |runs: &mut Vec<Run>, from: usize, insts: &mut [MInst], gone: &mut [bool], vreg_class: &mut Vec<RegClass>| -> bool {
            let seg = &runs[from..];
            let saved: usize = seg.iter().map(|r| r.pos.len() / 2).sum();
            if saved < 2 {
                return false;
            }
            let z = Reg::vreg(VReg(vreg_class.len() as u32));
            vreg_class.push(RegClass::Vector);
            let mut first = true;
            for r in seg {
                let n = r.pos.len();
                if n < 2 {
                    continue;
                }
                let mut slots = r.pos.iter().copied();
                if first {
                    insts[slots.next().unwrap()] = MInst::VecLoadConst { rd: z, bits: [0, 0] };
                    first = false;
                }
                for k in 0..n / 2 {
                    insts[slots.next().unwrap()] = MInst::StorePair { op: StoreOp::Q128, rt1: z, rt2: z, mem: r.base.amode(r.off0 + 32 * k as i64) };
                }
                if n % 2 == 1 {
                    insts[slots.next().unwrap()] = MInst::StorePair { op: StoreOp::X64, rt1: zr(), rt2: zr(), mem: r.base.amode(r.off0 + 16 * (n as i64 - 1)) };
                }
                for p in slots {
                    gone[p] = true;
                }
            }
            true
        };
        while i < e {
            if gone[i] {
                i += 1;
                continue;
            }
            if insts[i].is_call() || insts[i].clobbers(infos).is_some() {
                any |= flush(&mut runs, seg_start, insts, gone, vreg_class);
                seg_start = runs.len();
                i += 1;
                continue;
            }
            let Some((base, off)) = (if claimed[i] { None } else { zero_q_pair(&insts[i]) }) else {
                i += 1;
                continue;
            };
            // Gather the `stp xzr` of `base` that may move up to `i`, and
            // the other stores they pass.
            found.clear();
            found.push((i, off));
            let mut passed: SmallVec<[(usize, AMode, i64); 8]> = SmallVec::new();
            let mut j = i + 1;
            while j < e && j < i + WINDOW {
                if gone[j] || claimed[j] {
                    j += 1;
                    continue;
                }
                let mi = insts[j];
                if let Some((b, o)) = zero_q_pair(&mi)
                    && b == base
                {
                    found.push((j, o));
                    j += 1;
                    continue;
                }
                if mi.is_call() || mi.clobbers(infos).is_some() {
                    break;
                }
                match mem_effect(&mi) {
                    0 => {}
                    // Stores of zero commute with the run's.
                    _ if zero_store(&mi).is_some() => {}
                    _ => match (mi, access_of(&mi)) {
                        (MInst::Store { .. } | MInst::StorePair { .. }, Some((m, n))) if passed.len() < 8 => passed.push((j, m, n)),
                        _ => break,
                    },
                }
                let mut redefines = false;
                let mut m2 = mi;
                m2.visit_operands(infos, &mut |r, k| {
                    if !matches!(k, OperandKind::Use) && ZeroBase::Reg(*r) == base {
                        redefines = true;
                    }
                });
                if redefines {
                    break;
                }
                j += 1;
            }
            // The chunks around the first store's, contiguous. Each is then
            // written anywhere between the first and the last store of the
            // run: the stores passed there must be apart from them all
            // (else end the run before the first that is not).
            let (mut lo, mut hi);
            loop {
                (lo, hi) = (off, off);
                while found.iter().any(|&(_, o)| Some(o) == lo.checked_sub(16)) {
                    lo -= 16;
                }
                while found.iter().any(|&(_, o)| Some(o) == hi.checked_add(16)) {
                    hi += 16;
                }
                found.retain(|&mut (_, o)| (lo..=hi).contains(&o));
                let last = found.last().map_or(i, |&(p, _)| p);
                let clash = passed.iter().find(|&&(p, m, n)| p < last && !(lo..=hi).step_by(16).all(|o| disjoint(base.amode(o), 16, m, n)));
                match clash {
                    Some(&(p, ..)) => found.retain(|&mut (q, _)| q < p),
                    None => break,
                }
            }
            let n = ((hi - lo) / 16 + 1) as usize;
            // (Two stores of one chunk: left alone.)
            if n >= 2 && found.len() == n {
                for &(p, _) in found.iter() {
                    claimed[p] = true;
                }
                runs.push(Run { base, pos: found.iter().map(|&(p, _)| p).collect(), off0: lo });
            }
            i += 1;
        }
        any |= flush(&mut runs, seg_start, insts, gone, vreg_class);
    }
    any
}

/// Loop rotation by block placement: for a loop `H: brif c, body, exit;
/// ...; L: jump H` laid out header-first, move `H` right after its last
/// latch `L`. The latch then falls through into the header test, and the
/// loop runs one taken branch per iteration instead of two (the entry pays
/// one extra jump).
fn rotate_loops(f: &Function, order: &mut Vec<Block>, scratch: &mut Vec<Block>) {
    let n = f.blocks.len();
    if order.len() < 3 {
        return;
    }
    let mut pos = vec![u32::MAX; n];
    for (i, &b) in order.iter().enumerate() {
        pos[b.index()] = i as u32;
    }
    // header -> position of its last latch, and latch count
    let mut move_after = vec![u32::MAX; n];
    let mut latches = vec![0u32; n];
    let mut any = false;
    for (li, &l) in order.iter().enumerate() {
        let Some(t) = f.terminator(l) else { continue };
        let InstData::Jump { dest } = *f.inst(t) else { continue };
        let h = dest.block;
        let hp = pos[h.index()];
        if hp == 0 || hp >= li as u32 || f.blocks[h.index()].cold {
            continue;
        }
        latches[h.index()] += 1;
        let Some(ht) = f.terminator(h) else { continue };
        let InstData::Brif { then_dest, else_dest, .. } = *f.inst(ht) else { continue };
        // The header must fall into the loop body (the block after it).
        let next = order[hp as usize + 1];
        if then_dest.block != next && else_dest.block != next {
            continue;
        }
        // Only small header blocks (the loop test) are moved.
        if f.block_insts(h).len() > 8 {
            continue;
        }
        let m = &mut move_after[h.index()];
        if *m == u32::MAX || *m < li as u32 {
            *m = li as u32;
            any = true;
        }
    }
    // Multi-latch loops (e.g. switch/VM dispatch loops) only eliminate at most
    // one backedge jump when rotated while moving the header's param defs after
    // the body for linear-scan allocation; keep them header-first.
    for h in 0..n {
        if latches[h] > 2 {
            move_after[h] = u32::MAX;
        }
    }
    if !any || move_after.iter().all(|&m| m == u32::MAX) {
        return;
    }
    scratch.clear();
    // After moving, headers keyed by their latch.
    let mut at: Vec<(u32, Block)> = Vec::new();
    for &b in order.iter() {
        let m = move_after[b.index()];
        if m != u32::MAX {
            at.push((m, b));
        }
    }
    at.sort_by_key(|x| std::cmp::Reverse(x.0));
    for (i, &b) in order.iter().enumerate() {
        if move_after[b.index()] == u32::MAX {
            scratch.push(b);
        }
        while let Some(&(m, h)) = at.last() {
            if m as usize != i {
                break;
            }
            scratch.push(h);
            at.pop();
        }
    }
    debug_assert!(at.is_empty());
    std::mem::swap(order, scratch);
}

pub(crate) fn load_op(ty: Type) -> LoadOp {
    match ty {
        Type::I8 => LoadOp::U8,
        Type::I16 => LoadOp::U16,
        Type::I32 => LoadOp::U32,
        Type::I64 => LoadOp::X64,
        Type::F16 => LoadOp::F16,
        Type::F32 => LoadOp::F32,
        Type::F64 => LoadOp::F64,
        Type::V128 | Type::F128 => LoadOp::Q128,
        Type::I128 | Type::V256 | Type::V512 => unreachable!(),
    }
}

pub(crate) fn store_op(ty: Type) -> StoreOp {
    match ty {
        Type::I8 => StoreOp::B8,
        Type::I16 => StoreOp::H16,
        Type::I32 => StoreOp::W32,
        Type::I64 => StoreOp::X64,
        Type::F16 => StoreOp::F16,
        Type::F32 => StoreOp::F32,
        Type::F64 => StoreOp::F64,
        Type::V128 | Type::F128 => StoreOp::Q128,
        Type::I128 | Type::V256 | Type::V512 => unreachable!(),
    }
}

#[cfg(test)]
mod extract_tests {
    use super::*;

    #[test]
    fn fast_continuation_branches_use_the_unmasked_bit_only_for_a_single_reader() {
        let isa = crate::isa(forge_codegen::Triple::parse("aarch64-apple-darwin").unwrap());
        let mut ctx = forge_codegen::CodegenContext::new();
        ctx.fast = true;
        for (mask, inputs, ret, bit) in [
            (1, "x, mask", "yes", Some(0)),
            (1, "x, mask", "y", None),
            (3, "mask, x", "yes", None),
            (1u64 << 47, "mask, x", "yes", Some(47)),
        ] {
            let src = format!("func @f(i64) -> i64 export {{
block0(x: i64):
  mask = iconst.i64 {mask}
  y = band {inputs}
  jump block1
block1:
  brif y, block2, block3
block2:
  yes = iconst.i64 101
  return {ret}
block3:
  no = iconst.i64 202
  return no
}}");
            let m = forge_ir::parse::parse_module(&src).unwrap();
            let (_, f) = m.defined_funcs().next().unwrap();
            forge_ir::verify::verify_function(f, Some(&m.decls)).unwrap();
            let code = isa.compile_function(&m.decls, f, &mut ctx).unwrap().code;
            let mut and = false;
            let mut test = None;
            for word in code.as_chunks::<4>().0 {
                let op = u32::from_le_bytes(*word);
                and |= op & 0x7f80_0000 == 0x1200_0000;
                if op & 0x7e00_0000 == 0x3600_0000 {
                    test = Some(((op >> 26) & 32) | ((op >> 19) & 31));
                }
            }
            assert_eq!(test, bit, "{src}\n{code:02x?}");
            assert_eq!(and, bit.is_none(), "{src}\n{code:02x?}");
        }
    }

    #[test]
    fn branch_on_an_extended_comparison_skips_cset() {
        let isa = crate::isa(forge_codegen::Triple::parse("aarch64-apple-darwin").unwrap());
        for (ty, cmp) in [("i64", "icmp ult"), ("f64", "fcmp lt")] {
            for ext in ["uext.i64", "sext.i32"] {
                let src = format!("func @f({ty}, {ty}) -> i64 export {{
block0(x: {ty}, y: {ty}):
  c = {cmp} x, y
  d = {ext} c
  brif d, block1, block2
block1:
  a = iconst.i64 101
  return a
block2:
  b = iconst.i64 202
  return b
}}");
                let m = forge_ir::parse::parse_module(&src).unwrap();
                let (_, f) = m.defined_funcs().next().unwrap();
                forge_ir::verify::verify_function(f, Some(&m.decls)).unwrap();
                for fast in [true, false] {
                    let mut ctx = forge_codegen::CodegenContext::new();
                    ctx.fast = fast;
                    let code = isa.compile_function(&m.decls, f, &mut ctx).unwrap().code;
                    for word in code.as_chunks::<4>().0 {
                        let op = u32::from_le_bytes(*word);
                        assert_ne!(op & 0x7fff_0fe0, 0x1a9f_07e0, "CSET in {src}\n{code:02x?}");
                    }
                }
            }
        }
    }

    #[test]
    fn narrow_mask_after_a_shift_needs_only_one_instruction() {
        let isa = crate::isa(forge_codegen::Triple::parse("aarch64-apple-darwin").unwrap());
        for bits in [8, 16, 32] {
            // A zero shift of a truncation still needs the mask. A load or
            // a nonzero shift already clears the high bits by itself.
            for (source, count) in [("trunc", 0), ("trunc", bits), ("load", 0), ("trunc", 1)] {
                let src = format!(
                    "func @f(i64) -> i64 export {{
block0(a: i64):
  x = {source}.i{bits} a
  k = iconst.i{bits} {count}
  s = ushr x, k
  m = iconst.i{bits} -1
  w = band s, m
  u = uext.i64 w
  return u
}}"
                );
                let m = forge_ir::parse::parse_module(&src).unwrap();
                let (_, f) = m.defined_funcs().next().unwrap();
                let code = isa.compile_function(&m.decls, f, &mut forge_codegen::CodegenContext::default()).unwrap().code;
                assert_eq!(code.len(), 8, "expected one instruction and ret: {src}\n{code:02x?}");
            }
        }
    }

    #[test]
    fn combines_high_word_and_preserves_signed_word_extension() {
        let [src, mid, out] = [0, 1, 2].map(|n| Reg::vreg(VReg(n)));
        let first = MInst::Bfm { signed: false, sz: Size::X, rd: mid, rn: src, immr: 40, imms: 55 };
        for (signed, hi, combined) in [
            (false, 7, Some((Size::X, 47))),
            (true, 7, None), // signed W result must still clear bits 32..64
            (true, 20, Some((Size::X, 55))), // the sign bit is known zero
        ] {
            let last = MInst::Bfm { signed, sz: Size::W, rd: out, rn: mid, immr: 0, imms: hi };
            let mut c = LowerCtx::default();
            c.insts.extend([first, last]);
            c.mblocks.push(MBlock { start: 0, end: 2, ..Default::default() });
            combine_extracts(&mut c);
            let expected = combined.map_or(last, |(sz, imms)| MInst::Bfm { signed: false, sz, rd: out, rn: src, immr: 40, imms });
            assert_eq!(c.insts[1], expected);
        }
    }

    /// One machine block per slice; `args` are read by block arguments.
    fn ctx(blocks: &[&[MInst]], args: &[u32]) -> LowerCtx {
        let mut c = LowerCtx::default();
        for b in blocks {
            let start = c.insts.len() as u32;
            c.insts.extend_from_slice(b);
            c.mblocks.push(MBlock { start, end: c.insts.len() as u32, ..Default::default() });
        }
        c.args_pool.extend(args.iter().map(|&n| VReg(n)));
        c.vreg_class = vec![RegClass::Int; 8];
        c
    }

    fn folded(blocks: &[&[MInst]], args: &[u32]) -> Vec<MInst> {
        let mut c = ctx(blocks, args);
        fold_into_users(&mut c);
        c.insts
    }

    fn virt(n: u32) -> Reg {
        Reg::vreg(VReg(n))
    }

    #[test]
    fn zero_register_folds_require_legal_operands_and_no_live_out() {
        let [zero, base, value] = [virt(0), virt(1), virt(2)];
        let def = MInst::LoadConst { sz: Size::X, rd: zero, value: 0 };
        let alu = MInst::AluRRRExt { op: AluOp::Add, sz: Size::X, rd: value, rn: base, rm: zero, ext: ExtOp::Uxtw, amt: 0 };
        let store = MInst::Store { op: StoreOp::X64, rt: zero, mem: AMode::RegOff { rn: base, off: 0 } };
        let new = folded(&[&[def, alu, store]], &[]);
        assert!(matches!(new[1], MInst::AluRRRExt { rm, .. } if rm == zr()));
        assert!(matches!(new[2], MInst::Store { rt, .. } if rt == zr()));
        let uses_sp = MInst::AluRRImm12 { op: AluOp::Add, sz: Size::X, rd: base, rn: zero, imm: 8, lsl12: false };
        for (block, live) in [(&[def, alu, store][..], &[0][..]), (&[def, alu, uses_sp, store][..], &[][..])] {
            assert_eq!(folded(&[block], live), block);
        }
    }

    /// `lsl rd, rn, #k`.
    fn lsl(sz: Size, rd: Reg, rn: Reg, k: u8) -> MInst {
        MInst::Bfm { signed: false, sz, rd, rn, immr: sz.bits() as u8 - k, imms: sz.bits() as u8 - 1 - k }
    }

    fn alu(op: AluOp, sz: Size, rd: Reg, rn: Reg, rm: Reg) -> MInst {
        MInst::AluRRR { op, sz, rd, rn, rm }
    }

    fn shifted(op: AluOp, sz: Size, rd: Reg, rn: Reg, rm: Reg, amt: u8) -> MInst {
        MInst::AluRRRShift { op, sz, rd, rn, rm, shift: ShiftOp::Lsl, amt }
    }

    #[test]
    fn left_shifts_fold_into_add_sub_and_logic_readers() {
        let (x, y, t, d) = (virt(0), virt(1), virt(2), virt(3));
        // One reader, any shift: as the second operand.
        for (op, sz, k) in [(AluOp::Sub, Size::X, 7), (AluOp::Subs, Size::X, 63), (AluOp::Bic, Size::X, 12), (AluOp::Add, Size::W, 31)] {
            let out = folded(&[&[lsl(sz, t, x, k), alu(op, sz, d, y, t)]], &[]);
            assert_eq!(out[1], shifted(op, sz, d, y, x, k), "{op:?}");
        }
        // As the first operand of a commutative operation: swapped.
        for op in [AluOp::Add, AluOp::Adds, AluOp::And, AluOp::Orr, AluOp::Eor, AluOp::Ands] {
            let out = folded(&[&[lsl(Size::W, t, x, 9), alu(op, Size::W, d, t, y)]], &[]);
            assert_eq!(out[1], shifted(op, Size::W, d, y, x, 9), "{op:?}");
        }
        // First of a subtraction or `orn`; another width; read twice;
        // another kind of reader: kept.
        for user in [
            alu(AluOp::Sub, Size::X, d, t, y),
            alu(AluOp::Orn, Size::X, d, t, y),
            alu(AluOp::Add, Size::W, d, y, t),
            alu(AluOp::Add, Size::X, d, t, t),
            alu(AluOp::Udiv, Size::X, d, y, t),
            MInst::CondBr { kind: CondBrKind::Zero(t, Size::X), taken: 1, not_taken: 2 },
        ] {
            let block = [lsl(Size::X, t, x, 3), user];
            assert_eq!(folded(&[&block], &[]), block, "{user:?}");
        }
        // The last reader may write `x`: it reads it first.
        let out = folded(&[&[lsl(Size::X, t, x, 2), alu(AluOp::Add, Size::X, x, y, t)]], &[]);
        assert_eq!(out[1], shifted(AluOp::Add, Size::X, x, y, x, 2));
    }

    #[test]
    fn lsr_asr_ror_shifts_fold_with_exact_guards() {
        let (x, y, t, d, e, z) = (virt(0), virt(1), virt(2), virt(3), virt(4), virt(5));
        let lsr = |sz: Size, rd, rn, k| MInst::Bfm { signed: false, sz, rd, rn, immr: k, imms: (sz.bits() - 1) as u8 };
        let asr = |sz: Size, rd, rn, k| MInst::Bfm { signed: true, sz, rd, rn, immr: k, imms: (sz.bits() - 1) as u8 };
        let ror = |sz: Size, rd, rn, k| MInst::Extr { sz, rd, rn, rm: rn, lsb: k };
        let sh = |op, sz, rd, rn, rm, shift, amt| MInst::AluRRRShift { op, sz, rd, rn, rm, shift, amt };

        // LSR / ASR fold into single-use add/sub/logic (including Bics) for both X and W.
        for (sz, k) in [(Size::X, 17u8), (Size::W, 9u8)] {
            for op in [AluOp::Add, AluOp::Sub, AluOp::Adds, AluOp::Subs, AluOp::And, AluOp::Bic, AluOp::Orn, AluOp::Eon, AluOp::Bics] {
                let out_lsr = folded(&[&[lsr(sz, t, x, k), alu(op, sz, d, y, t)]], &[]);
                assert_eq!(out_lsr[1], sh(op, sz, d, y, x, ShiftOp::Lsr, k), "lsr {op:?} {sz:?}");
                let out_asr = folded(&[&[asr(sz, t, x, k), alu(op, sz, d, y, t)]], &[]);
                assert_eq!(out_asr[1], sh(op, sz, d, y, x, ShiftOp::Asr, k), "asr {op:?} {sz:?}");
            }
            // Commutative first-operand swap works for Adds/Ands; non-commutative Bics stays unfolded.
            for op in [AluOp::Adds, AluOp::Ands] {
                let out = folded(&[&[lsr(sz, t, x, k), alu(op, sz, d, t, y)]], &[]);
                assert_eq!(out[1], sh(op, sz, d, y, x, ShiftOp::Lsr, k));
            }
            let bics_lhs = [lsr(sz, t, x, k), alu(AluOp::Bics, sz, d, t, y)];
            assert_eq!(folded(&[&bics_lhs], &[]), bics_lhs);
        }

        // ROR folds into single-use logical ops ONLY (never add/sub).
        for (sz, k) in [(Size::X, 13u8), (Size::W, 7u8)] {
            for op in [AluOp::And, AluOp::Orr, AluOp::Eor, AluOp::Ands, AluOp::Bic, AluOp::Orn, AluOp::Eon, AluOp::Bics] {
                let out = folded(&[&[ror(sz, t, x, k), alu(op, sz, d, y, t)]], &[]);
                assert_eq!(out[1], sh(op, sz, d, y, x, ShiftOp::Ror, k), "ror {op:?} {sz:?}");
            }
            for op in [AluOp::Add, AluOp::Sub, AluOp::Adds, AluOp::Subs] {
                let block = [ror(sz, t, x, k), alu(op, sz, d, y, t)];
                assert_eq!(folded(&[&block], &[]), block, "ror must not fold into {op:?}");
            }
        }

        // Multi-use LSR / ASR / ROR never fold (even with k <= 4).
        for shift_mi in [lsr(Size::X, t, x, 2), asr(Size::X, t, x, 2), ror(Size::X, t, x, 2)] {
            let block = [shift_mi, alu(AluOp::Add, Size::X, d, y, t), alu(AluOp::Sub, Size::X, e, z, t)];
            assert_eq!(folded(&[&block], &[]), block);
        }

        // Narrow `ubfx` (imms = 7, not 31) is NOT a 32-bit LSR and must NOT fold.
        let narrow_lsr = [
            MInst::Bfm { signed: false, sz: Size::W, rd: t, rn: x, immr: 1, imms: 7 },
            alu(AluOp::Orr, Size::W, d, y, t),
        ];
        assert_eq!(folded(&[&narrow_lsr], &[]), narrow_lsr);
    }

    #[test]
    fn shared_left_shifts_fold_only_into_cheap_additions() {
        let (x, y, t, d, e, z) = (virt(0), virt(1), virt(2), virt(3), virt(4), virt(5));
        // Into an addition and a subtraction, by up to 4: the shift goes.
        let out = folded(&[&[lsl(Size::X, t, x, 3), alu(AluOp::Add, Size::X, d, y, t), alu(AluOp::Sub, Size::X, e, z, t)]], &[]);
        assert_eq!(out[1..], [shifted(AluOp::Add, Size::X, d, y, x, 3), shifted(AluOp::Sub, Size::X, e, z, x, 3)]);
        // By 5, or into a logical operation: kept.
        for (k, op) in [(5, AluOp::Sub), (3, AluOp::Orr)] {
            let block = [lsl(Size::X, t, x, k), alu(AluOp::Add, Size::X, d, y, t), alu(op, Size::X, e, z, t)];
            assert_eq!(folded(&[&block], &[]), block, "{k} {op:?}");
        }
        // `x` written between the readers: kept.
        let block = [lsl(Size::X, t, x, 3), alu(AluOp::Add, Size::X, d, y, t), alu(AluOp::Add, Size::X, x, y, y), alu(AluOp::Sub, Size::X, e, z, t)];
        assert_eq!(folded(&[&block], &[]), block);
        // `t` read in another block, or by a block argument: kept.
        let block = [lsl(Size::X, t, x, 3), alu(AluOp::Add, Size::X, d, y, t)];
        let other = [alu(AluOp::Sub, Size::X, e, z, t)];
        assert_eq!(folded(&[&block, &other], &[]), [block[0], block[1], other[0]]);
        assert_eq!(folded(&[&block], &[2]), block);
    }

    #[test]
    fn folds_leave_the_old_value_of_a_loop_increment_alone() {
        let (x, y, t, d, next) = (virt(0), virt(1), virt(2), virt(3), virt(4));
        let inc = MInst::AluRRImm12 { op: AluOp::Add, sz: Size::X, rd: next, rn: x, imm: 1, lsl12: false };
        // `next` a block argument, its increment before the reader: kept.
        let block = [lsl(Size::X, t, x, 3), inc, alu(AluOp::Add, Size::X, d, y, t)];
        assert_eq!(folded(&[&block], &[4]), block);
        // Not a block argument: folded.
        assert_eq!(folded(&[&block], &[])[2], shifted(AluOp::Add, Size::X, d, y, x, 3));
        // The increment after the reader: folded.
        let out = folded(&[&[lsl(Size::X, t, x, 3), alu(AluOp::Add, Size::X, d, y, t), inc]], &[4]);
        assert_eq!(out[1], shifted(AluOp::Add, Size::X, d, y, x, 3));
        // A bit test after the increment: kept.
        let and = MInst::AluRRImmLogic { op: AluOp::And, sz: Size::X, rd: t, rn: x, bits: logical_imm(1, 64).unwrap() };
        let block = [and, inc, MInst::CondBr { kind: CondBrKind::Zero(t, Size::X), taken: 1, not_taken: 2 }];
        assert_eq!(folded(&[&block], &[4]), block);
        assert_eq!(folded(&[&block], &[])[2], MInst::CondBr { kind: CondBrKind::TestBit(x, 0, false), taken: 1, not_taken: 2 });
    }

    #[test]
    fn single_bit_zero_tests_become_bit_tests() {
        let (x, t, y) = (virt(0), virt(1), virt(2));
        let br = |kind| MInst::CondBr { kind, taken: 1, not_taken: 2 };
        let and = |sz: Size, bit: u32| MInst::AluRRImmLogic { op: AluOp::And, sz, rd: t, rn: x, bits: logical_imm(1u64 << bit, sz.bits()).unwrap() };
        let field = |signed: bool, sz: Size, lo: u8, hi: u8| MInst::Bfm { signed, sz, rd: t, rn: x, immr: lo, imms: hi };
        use CondBrKind::{NotZero, TestBit, Zero};
        for (def, test, expected) in [
            (and(Size::W, 0), Zero(t, Size::W), Some(TestBit(x, 0, false))),
            (and(Size::W, 31), NotZero(t, Size::X), Some(TestBit(x, 31, true))),
            (and(Size::X, 40), NotZero(t, Size::X), Some(TestBit(x, 40, true))),
            // An `x` mask above the word a `w` test reads (never taken).
            (and(Size::X, 40), NotZero(t, Size::W), None),
            (field(false, Size::X, 62, 62), NotZero(t, Size::W), Some(TestBit(x, 62, true))),
            (field(true, Size::W, 7, 7), Zero(t, Size::X), Some(TestBit(x, 7, false))),
            // Two bits, masked or extracted.
            (MInst::AluRRImmLogic { op: AluOp::And, sz: Size::X, rd: t, rn: x, bits: logical_imm(3, 64).unwrap() }, Zero(t, Size::X), None),
            (field(false, Size::X, 4, 5), Zero(t, Size::X), None),
        ] {
            let out = folded(&[&[def, br(test)]], &[]);
            assert_eq!(out[1], br(expected.unwrap_or(test)), "{def:?} {test:?}");
        }
        // `x` written in between, or `t` read again: kept.
        let add = |rd: Reg, rn: Reg| alu(AluOp::Add, Size::X, rd, rn, rn);
        for block in [[and(Size::X, 3), add(x, y), br(Zero(t, Size::X))], [and(Size::X, 3), add(y, t), br(Zero(t, Size::X))]] {
            assert_eq!(folded(&[&block], &[]), block);
        }
        // `(x >> 62) & 1`, made one extraction by `combine_extracts`.
        let lsr = MInst::Bfm { signed: false, sz: Size::X, rd: y, rn: x, immr: 62, imms: 63 };
        let mask = MInst::AluRRImmLogic { op: AluOp::And, sz: Size::X, rd: t, rn: y, bits: logical_imm(1, 64).unwrap() };
        let mut c = ctx(&[&[lsr, mask, br(NotZero(t, Size::X))]], &[]);
        combine_extracts(&mut c);
        fold_into_users(&mut c);
        assert_eq!(c.insts[2], br(TestBit(x, 62, true)));
    }
}

#[cfg(test)]
mod zero_store_tests {
    use super::*;

    fn zb(rn: Reg, off: i64) -> MInst {
        MInst::Store { op: StoreOp::B8, rt: zr(), mem: AMode::RegOff { rn, off } }
    }

    /// The zero stores left after merging `insts` (one block), as
    /// (offset, bytes), and how many instructions remain.
    fn merged(insts: &[MInst]) -> (Vec<(i64, i64)>, usize) {
        let mut c = LowerCtx::default();
        c.insts.extend_from_slice(insts);
        c.mblocks.push(MBlock { start: 0, end: insts.len() as u32, ..Default::default() });
        c.call_infos.push(CallInfo::default());
        merge_zero_stores(&mut c.insts, &mut c.mblocks, &mut c.pair_gone, &c.call_infos);
        let z = c.insts.iter().filter_map(zero_store).map(|(_, off, size)| (off, size)).collect();
        (z, c.insts.len())
    }

    #[test]
    fn plans_take_the_widest_stores_and_overlap_the_last() {
        let base = ZeroBase::Reg(Reg::vreg(VReg(0)));
        let plan = |lo, hi| plan_zero_range(base, lo, hi).unwrap().to_vec();
        assert_eq!(plan(0, 4), [(0, 4)]);
        assert_eq!(plan(1, 8), [(1, 4), (4, 4)]);
        assert_eq!(plan(0, 16), [(0, 8), (8, 8)]);
        assert_eq!(plan(0, 3), [(0, 2), (2, 1)]);
        assert_eq!(plan(0, 12), [(0, 8), (8, 4)]);
        // Unscaled offsets reach 255 bytes; beyond, aligned pieces.
        assert_eq!(plan(300, 304), [(300, 4)]);
        assert_eq!(plan(301, 305), [(301, 1), (302, 2), (304, 1)]);
        // A slot: only multiples of each size.
        let plan = |lo, hi| plan_zero_range(ZeroBase::Slot(0), lo, hi).unwrap().to_vec();
        assert_eq!(plan(1, 7), [(1, 1), (2, 2), (4, 2), (6, 1)]);
        assert_eq!(plan(0, 7), [(0, 4), (4, 2), (6, 1)]);
    }

    #[test]
    fn plans_near_the_end_of_the_offsets_do_not_overflow() {
        let p = Reg::vreg(VReg(0));
        let base = ZeroBase::Reg(p);
        let m = i64::MAX;
        assert_eq!(plan_zero_range(base, m - 2, m), None);
        assert_eq!(plan_zero_range(ZeroBase::Slot(0), m - 1, m).unwrap().to_vec(), [(m - 1, 1)]);
        assert_eq!(plan_zero_range(ZeroBase::Slot(0), m - 7, m).unwrap().to_vec(), [(m - 7, 4), (m - 3, 2), (m - 1, 1)]);
        assert_eq!(merged(&[zb(p, m - 2), zb(p, m - 1)]), (vec![(m - 2, 1), (m - 1, 1)], 2));
    }

    #[test]
    fn calls_barriers_raw_code_and_a_new_base_end_a_run() {
        let p = Reg::vreg(VReg(0));
        let all = [zb(p, 0), zb(p, 1), zb(p, 2), zb(p, 3)];
        assert_eq!(merged(&all), (vec![(0, 4)], 1));
        let cut = |mid: MInst| merged(&[zb(p, 0), zb(p, 1), mid, zb(p, 2), zb(p, 3)]);
        let call = MInst::Call { target: RelocTarget::Func(FuncId(0)), info: 0 };
        assert_eq!(cut(call), (vec![(0, 2), (2, 2)], 3));
        assert_eq!(cut(MInst::CompilerBarrier), (vec![(0, 2), (2, 2)], 3));
        assert_eq!(cut(MInst::Fence { ld: false }), (vec![(0, 2), (2, 2)], 3));
        let raw = MInst::Raw { enc: 0xd503_201f, regs: [p; 4], shifts: [0; 4], n: 0, ndef: 0, tied: 0 };
        assert_eq!(cut(raw), (vec![(0, 2), (2, 2)], 3));
        assert_eq!(cut(MInst::Trap { code: 0, after_noreturn: false }), (vec![(0, 2), (2, 2)], 3));
        // The base register written in between: the later stores are off
        // another address.
        let bump = MInst::AluRRImm12 { op: AluOp::Add, sz: Size::X, rd: p, rn: p, imm: 16, lsl12: false };
        assert_eq!(cut(bump), (vec![(0, 2), (2, 2)], 3));
        // Arithmetic on other registers is passed.
        let q = Reg::vreg(VReg(1));
        let other = MInst::AluRRImm12 { op: AluOp::Add, sz: Size::X, rd: q, rn: q, imm: 16, lsl12: false };
        assert_eq!(cut(other), (vec![(0, 4)], 2));
        // Atomics and acquire / release accesses.
        let rel = MInst::StoreRelease { size: 3, rt: q, rn: q };
        assert_eq!(cut(rel), (vec![(0, 2), (2, 2)], 3));
    }

    #[test]
    fn only_stores_of_zero_merge() {
        let p = Reg::vreg(VReg(0));
        let v = Reg::vreg(VReg(1));
        let one = MInst::Store { op: StoreOp::B8, rt: v, mem: AMode::RegOff { rn: p, off: 1 } };
        // Byte 1 holds `v`: bytes 0 and 2 are not adjacent.
        assert_eq!(merged(&[zb(p, 0), one, zb(p, 2)]), (vec![(0, 1), (2, 1)], 3));
        // Already as wide as it gets.
        let x = MInst::Store { op: StoreOp::X64, rt: zr(), mem: AMode::RegOff { rn: p, off: 0 } };
        let y = MInst::Store { op: StoreOp::X64, rt: zr(), mem: AMode::RegOff { rn: p, off: 8 } };
        assert_eq!(merged(&[x, y]), (vec![(0, 8), (8, 8)], 2));
    }

    #[test]
    fn a_store_whose_end_overflows_is_left_alone() {
        // `i64::MAX + 1` is no offset: the store at `i64::MAX` is no part
        // of a run, and neither store is lost.
        let p = Reg::vreg(VReg(0));
        let insts = [zb(p, 0), zb(p, i64::MAX), zb(p, 1)];
        let mut c = LowerCtx::default();
        c.insts.extend_from_slice(&insts);
        c.mblocks.push(MBlock { start: 0, end: insts.len() as u32, ..Default::default() });
        c.call_infos.push(CallInfo::default());
        merge_zero_stores(&mut c.insts, &mut c.mblocks, &mut c.pair_gone, &c.call_infos);
        let offs: Vec<i64> = c.insts.iter().filter_map(access_of).map(|(m, _)| match m {
            AMode::RegOff { off, .. } => off,
            _ => unreachable!(),
        }).collect();
        assert!(offs.contains(&i64::MAX), "{offs:?}");
        assert!(offs.contains(&0), "{offs:?}");
        assert_eq!(zero_store(&zb(p, i64::MAX)), None);
    }
}

#[cfg(test)]
mod sink_tests {
    use super::*;

    /// The increment of a block argument goes after the instructions that
    /// read the old value: its source location goes with it.
    #[test]
    fn a_sunk_increment_keeps_its_source_location() {
        let [old, new, base, other] = [0, 1, 2, 3].map(|n| Reg::vreg(VReg(n)));
        let inc = MInst::AluRRImm12 { op: AluOp::Add, sz: Size::X, rd: new, rn: old, imm: 1, lsl12: false };
        let store = MInst::Store { op: StoreOp::X64, rt: old, mem: AMode::RegOff { rn: base, off: 0 } };
        let after = MInst::AluRRImm12 { op: AluOp::Add, sz: Size::X, rd: other, rn: base, imm: 8, lsl12: false };
        let (l_inc, l_store, l_after) = (pack_loc(0, 7, 5), pack_loc(0, 8, 9), pack_loc(0, 9, 1));
        let mut c = LowerCtx {
            insts: vec![inc, store, after],
            inst_locs: vec![l_inc, l_store, l_after],
            mblocks: vec![MBlock { start: 0, end: 3, ..Default::default() }],
            vreg_class: vec![RegClass::Int; 4],
            args_pool: vec![new.as_vreg().unwrap()],
            ..Default::default()
        };
        sink_edge_increments(&mut c);
        assert_eq!(c.insts, [store, inc, after]);
        assert_eq!(c.inst_locs, [l_store, l_inc, l_after]);
        // Without debug info there is no table.
        c.insts = vec![inc, store, after];
        c.inst_locs.clear();
        sink_edge_increments(&mut c);
        assert_eq!(c.insts, [store, inc, after]);
        assert!(c.inst_locs.is_empty());
    }
}

#[cfg(test)]
mod pair_tests {
    use super::*;

    fn virt(n: u32) -> Reg {
        Reg::vreg(VReg(n))
    }

    fn at(rn: Reg, off: i64) -> AMode {
        AMode::RegOff { rn, off }
    }

    fn store(rt: Reg, mem: AMode) -> MInst {
        MInst::Store { op: StoreOp::X64, rt, mem }
    }

    fn load(rd: Reg, mem: AMode) -> MInst {
        MInst::Load { op: LoadOp::X64, rd, mem }
    }

    /// `add rd, rn, #1`.
    fn inc(rd: Reg, rn: Reg) -> MInst {
        MInst::AluRRImm12 { op: AluOp::Add, sz: Size::X, rd, rn, imm: 1, lsl12: false }
    }

    fn paired(block: &[MInst]) -> Vec<MInst> {
        let mut insts = block.to_vec();
        let mut mblocks = [MBlock { start: 0, end: insts.len() as u32, ..Default::default() }];
        let mut vreg_class = vec![RegClass::Int; 8];
        pair_accesses(&mut insts, &mut mblocks, &mut Vec::new(), &mut vreg_class, &[]);
        insts
    }

    #[test]
    fn store_pairs_across_a_disjoint_load() {
        let [base, a, b, t] = [0, 1, 2, 3].map(virt);
        let out = paired(&[store(a, at(base, 0)), load(t, at(base, 32)), store(b, at(base, 8))]);
        assert_eq!(out, [load(t, at(base, 32)), MInst::StorePair { op: StoreOp::X64, rt1: a, rt2: b, mem: at(base, 0) }]);
    }

    #[test]
    fn store_stays_when_its_source_or_base_is_overwritten() {
        let [base, a, b, x] = [0, 1, 2, 3].map(virt);
        for clobber in [inc(a, x), inc(base, x)] {
            let block = [store(a, at(base, 0)), clobber, store(b, at(base, 8))];
            assert_eq!(paired(&block), block, "{clobber:?}");
        }
    }

    #[test]
    fn load_stays_when_its_destination_is_read_or_its_base_changes() {
        let [base, a, b, x] = [0, 1, 2, 3].map(virt);
        let pair = MInst::LoadPair { op: LoadOp::X64, rd1: a, rd2: b, mem: at(base, 0) };
        assert_eq!(paired(&[load(a, at(base, 0)), inc(x, a), load(b, at(base, 8))]), [pair, inc(x, a)]);
        for between in [inc(x, b), inc(b, x), inc(base, x)] {
            let block = [load(a, at(base, 0)), between, load(b, at(base, 8))];
            assert_eq!(paired(&block), block, "{between:?}");
        }
        // The first load's destination is the second's base.
        let block = [load(base, at(base, 0)), load(b, at(base, 8))];
        assert_eq!(paired(&block), block);
    }

    fn zpair(mem: AMode) -> MInst {
        MInst::StorePair { op: StoreOp::X64, rt1: zr(), rt2: zr(), mem }
    }

    fn qpair(z: Reg, mem: AMode) -> MInst {
        MInst::StorePair { op: StoreOp::Q128, rt1: z, rt2: z, mem }
    }

    /// `paired` with one call description, for blocks with calls.
    fn paired_calls(block: &[MInst]) -> Vec<MInst> {
        let mut insts = block.to_vec();
        let mut mblocks = [MBlock { start: 0, end: insts.len() as u32, ..Default::default() }];
        let mut vreg_class = vec![RegClass::Int; 8];
        pair_accesses(&mut insts, &mut mblocks, &mut Vec::new(), &mut vreg_class, &[CallInfo::default()]);
        insts
    }

    /// The zeroed register `out` sets up first.
    fn zeroed(out: &[MInst]) -> Reg {
        match out[0] {
            MInst::VecLoadConst { rd, bits: [0, 0] } => rd,
            ref m => panic!("{m:?} in {out:?}"),
        }
    }

    #[test]
    fn zero_pair_runs_become_q_pairs() {
        let base = virt(0);
        let six: Vec<MInst> = (0..6).map(|k| zpair(at(base, 32 + 16 * k))).collect();
        let out = paired(&six);
        let z = zeroed(&out);
        assert_eq!(&out[1..], [32, 64, 96].map(|off| qpair(z, at(base, off))));
        // An odd chunk stays a `stp xzr`; slots and outgoing arguments too.
        for mem in [|o| at(virt(0), o), |o| AMode::Slot { slot: 2, off: o }, |o| AMode::OutArg { off: o }] {
            let five: Vec<MInst> = (0..5).map(|k| zpair(mem(16 * k))).collect();
            let out = paired(&five);
            let z = zeroed(&out);
            assert_eq!(&out[1..], [qpair(z, mem(0)), qpair(z, mem(32)), zpair(mem(64))]);
        }
    }

    #[test]
    fn zero_pair_runs_gather_across_other_work_in_any_order() {
        let [base, a, b, x] = [0, 1, 2, 3].map(virt);
        // Out of address order, past arithmetic, a store elsewhere and a
        // zero store of another base: the `stp q`s take the first places.
        let block = [zpair(at(base, 32)), inc(x, a), zpair(at(base, 0)), store(b, at(base, 64)), zpair(at(x, 0)), zpair(at(base, 48)), zpair(at(base, 16))];
        let out = paired(&block);
        let z = zeroed(&out);
        assert_eq!(&out[1..], [inc(x, a), qpair(z, at(base, 0)), store(b, at(base, 64)), zpair(at(x, 0)), qpair(z, at(base, 32))]);
    }

    #[test]
    fn short_zero_pair_runs_share_one_register_or_stay() {
        let [p, q] = [0, 1].map(virt);
        let two = |r: Reg| [zpair(at(r, 0)), zpair(at(r, 16))];
        // One run of two chunks alone: `movi` + `stp q` saves nothing.
        assert_eq!(paired(&two(p)), two(p));
        // Two: one `movi` for both.
        let out = paired(&[two(p), two(q)].concat());
        let z = zeroed(&out);
        assert_eq!(&out[1..], [qpair(z, at(p, 0)), qpair(z, at(q, 0))]);
        // A call between clobbers the register: each run is alone.
        let call = MInst::Call { target: RelocTarget::Func(FuncId(0)), info: 0 };
        let block = [&two(p)[..], &[call], &two(q)].concat();
        assert_eq!(paired_calls(&block), block);
    }

    #[test]
    fn zero_pair_runs_stop_at_loads_barriers_aliasing_stores_and_new_bases() {
        let [base, a, x] = [0, 1, 2].map(virt);
        let run = |mid: MInst| [zpair(at(base, 0)), zpair(at(base, 16)), mid, zpair(at(base, 32)), zpair(at(base, 48))];
        // The bytes of `base` zeroed before and after `mid` in `out`.
        let sides = |out: &[MInst], mid: MInst| {
            let k = out.iter().position(|&m| m == mid).unwrap();
            let bytes = |part: &[MInst]| {
                let mut v: Vec<(i64, i64)> = part
                    .iter()
                    .filter_map(|m| match *m {
                        MInst::StorePair { op, mem: AMode::RegOff { rn, off }, .. } if rn == base => Some((off, off + (2 << op.log2()))),
                        _ => None,
                    })
                    .collect();
                v.sort();
                v
            };
            (bytes(&out[..k]), bytes(&out[k + 1..]))
        };
        let call = MInst::Call { target: RelocTarget::Func(FuncId(0)), info: 0 };
        for mid in [
            // Any load (one that faults must not see later stores done).
            load(a, at(x, 0)),
            load(a, at(base, 128)),
            // Volatile accesses sit between barriers.
            MInst::CompilerBarrier,
            MInst::Fence { ld: false },
            // A store that may overlap.
            store(a, at(base, 40)),
            store(a, at(x, 0)),
            // The base changes.
            inc(base, a),
            call,
        ] {
            let out = paired_calls(&run(mid));
            // No store crosses it (each side may still become one `stp q`
            // of a register both share).
            let (before, after) = sides(&out, mid);
            let span = |v: &[(i64, i64)]| (v[0].0, v[v.len() - 1].1, v.windows(2).all(|w| w[0].1 == w[1].0));
            assert_eq!((span(&before), span(&after)), ((0, 32, true), (32, 64, true)), "{mid:?}: {out:?}");
        }
        // A call between: each half stays as it was (alone, a run of two
        // chunks saves nothing).
        assert_eq!(paired_calls(&run(call)), run(call));
        // Chunks that are not adjacent or not 16-byte aligned stay.
        for offs in [[0, 32, 64, 96], [8, 24, 40, 56]] {
            let block = offs.map(|o| zpair(at(base, o)));
            assert_eq!(paired(&block), block, "{offs:?}");
        }
        // Two stores of one chunk: a run holds one of them.
        let block = [zpair(at(base, 0)), zpair(at(base, 16)), zpair(at(base, 0)), zpair(at(base, 32)), zpair(at(base, 48))];
        let out = paired(&block);
        let z = zeroed(&out[1..]);
        assert_eq!(out, [zpair(at(base, 0)), MInst::VecLoadConst { rd: z, bits: [0, 0] }, qpair(z, at(base, 0)), qpair(z, at(base, 32))]);
    }

    #[test]
    fn rotate_loops_rotates_single_latch_and_keeps_multi_latch_header_first() {
        let single_ir = r#"
func @single(i64) -> i64 export {
block0(n: i64):
  z = iconst.i64 0
  jump block1(z)
block1(i: i64):
  c = icmp ult i, n
  brif c, block2, block3
block2:
  one = iconst.i64 1
  ni = iadd i, one
  jump block1(ni)
block3:
  return i
}
"#;
        let m1 = forge_ir::parse::parse_module(single_ir).unwrap();
        let f1 = m1.bodies[0].as_ref().unwrap();
        let mut ord1 = f1.layout.clone();
        let mut scratch = Vec::new();
        rotate_loops(f1, &mut ord1, &mut scratch);
        // Header block1 moves right after its single latch block2.
        assert_eq!(ord1, vec![Block::new(0), Block::new(2), Block::new(1), Block::new(3)]);

        let multi_ir = r#"
func @multi(i64) -> i64 export {
block0(n: i64):
  z = iconst.i64 0
  jump block1(z)
block1(i: i64):
  c = icmp ult i, n
  brif c, block2, block6
block2:
  switch i, block5 [0: block3, 1: block4]
block3:
  one = iconst.i64 1
  i1 = iadd i, one
  jump block1(i1)
block4:
  two = iconst.i64 2
  i2 = iadd i, two
  jump block1(i2)
block5:
  three = iconst.i64 3
  i3 = iadd i, three
  jump block1(i3)
block6:
  return i
}
"#;
        let m2 = forge_ir::parse::parse_module(multi_ir).unwrap();
        let f2 = m2.bodies[0].as_ref().unwrap();
        let mut ord2 = f2.layout.clone();
        rotate_loops(f2, &mut ord2, &mut scratch);
        // Three latches back to block1: keep header-first for linear scan.
        assert_eq!(ord2, f2.layout);
    }

    #[test]
    fn single_use_immediates_on_a_skippable_path_in_a_large_loop() {
        let mut src = String::from(r#"
func @scan(i64, i64) -> i64 export {
block0(n: i64, select: i64):
  zero = iconst.i64 0
  jump block1(zero, zero)
block1(i: i64, sum: i64):
  shared = iconst.i64 12345
  updated = imul sum, shared
  branch = icmp eq select, i
  brif branch, block2, block18(updated)
block2:
  extra = iconst.i64 23456
  product = imul updated, extra
  jump block3
"#);
        for id in 3..17 {
            src.push_str(&format!("block{id}:\n  jump block{}\n", id + 1));
        }
        src.push_str(r#"
block17:
  jump block18(product)
block18(next: i64):
  one = iconst.i64 1
  step = iadd i, one
  more = icmp ult step, n
  brif more, block1(step, next), block19
block19:
  return next
}
"#);
        let m = forge_ir::parse::parse_module(&src).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        let (_, f) = m.defined_funcs().next().unwrap();
        let mut lc = LowerCtx::default();
        Lower {
            f, decls: &m.decls, c: &mut lc, platform: Platform::Darwin,
            lse: false, crc: false, dotprod: false, fp16: false, x18: false, cur_block: 0,
        }.run().unwrap();
        let hoist = |b| lc.hoist_to[f.block_insts(f.layout[b])[0].index()];
        assert_eq!(hoist(1), f.layout[0].0);
        assert_eq!(hoist(2), NONE);
    }

    #[test]
    fn single_use_float_literals_in_a_large_loop_follow_execution_counts() {
        // A call-free loop over the 16-block limit. The `skippable` shape
        // branches around block2; the other exits from its header, so a zero
        // trip skips block2. block1 is the header and block0 the preheader.
        let source = |bits: u64, skippable: bool| {
            let mut src = String::from(
                "func @scan(i64, i64, f64) -> f64 export {
block0(n: i64, select: i64, init: f64):
  zero = iconst.i64 0
  jump block1(zero, init)
block1(i: i64, sum: f64):
",
            );
            src.push_str(if skippable {
                "  other = fconst.f64 0x3fc999999999999a
  updated = fmul sum, other
  enter = icmp eq select, i
  brif enter, block2, block18(updated)
"
            } else {
                "  other = fconst.f64 0x3fc999999999999a
  updated = fmul sum, other
  enter = icmp ult i, n
  brif enter, block2, block19(updated)
"
            });
            src.push_str(&format!("block2:\n  k = fconst.f64 {bits:#x}\n  product = fadd updated, k\n  jump block3\n"));
            for id in 3..17 {
                src.push_str(&format!("block{id}:\n  jump block{}\n", id + 1));
            }
            src.push_str("block17:\n  jump block18(product)\nblock18(next: f64):\n  one = iconst.i64 1\n  step = iadd i, one\n");
            src.push_str(if skippable {
                "  more = icmp ult step, n\n  brif more, block1(step, next), block19(next)\n"
            } else {
                "  jump block1(step, next)\n"
            });
            src.push_str("block19(result: f64):\n  return result\n}\n");
            src
        };
        // Where the literals of block1 and block2 go. `counts`: executions of
        // the preheader, the header and block2 (and the blocks after it).
        let plan = |src: &str, skippable: bool, counts: Option<[u64; 3]>, trust: Option<forge_ir::PgoTrust>| {
            let mut m = forge_ir::parse::parse_module(src).unwrap();
            forge_ir::verify::verify_module(&m).unwrap();
            let f = m.bodies[0].as_deref_mut().unwrap();
            let layout = f.layout.clone();
            if let Some([pre, header, side]) = counts {
                f.pgo_entry_count = Some(pre);
                f.pgo_block_counts = vec![0; f.blocks.len()];
                for (k, b) in layout.iter().enumerate() {
                    f.pgo_block_counts[b.index()] = match k {
                        0 | 19 => pre,
                        1 => header,
                        18 if skippable => header,
                        _ => side,
                    };
                }
            }
            if let Some(trust) = trust {
                f.blocks[layout[2].index()].pgo_trust = trust;
            }
            let (_, f) = m.defined_funcs().next().unwrap();
            let mut lc = LowerCtx::default();
            Lower {
                f, decls: &m.decls, c: &mut lc, platform: Platform::Darwin,
                lse: false, crc: false, dotprod: false, fp16: false, x18: false, cur_block: 0,
            }.run().unwrap();
            let literal = |k: usize| {
                let inst = *f.block_insts(layout[k]).iter().find(|&&i| matches!(f.inst(i), InstData::Fconst { .. })).unwrap();
                let to = lc.hoist_to[inst.index()];
                // The plan and the list the preheader materializes agree.
                assert_eq!(lc.hoisted[layout[0].index()].contains(&inst), to == layout[0].0);
                to
            };
            assert!(!lc.has_calls);
            if let Some([_, header, side]) = counts {
                let few = !skippable && side < header.div_ceil(2);
                assert_eq!(lc.few_backedges, [few]);
            }
            [literal(1), literal(2)]
        };

        // 0.1 takes several instructions; 1.0 is a single `fmov`.
        for bits in [0x3fb9_9999_9999_999a_u64, 0x3ff0_0000_0000_0000] {
            for skippable in [true, false] {
                let src = source(bits, skippable);
                let case = format!("bits {bits:#x}, skippable {skippable}");
                let pre = 0; // block0
                // The header's own literal is hoisted in every case.
                assert_eq!(plan(&src, skippable, None, None), [pre, if skippable { NONE } else { pre }], "no profile: {case}");
                assert_eq!(plan(&src, skippable, Some([100, 10_000, 10]), None), [pre, NONE], "rare: {case}");
                assert_eq!(plan(&src, skippable, Some([100, 10_000, 9_000]), None), [pre, pre], "hot: {case}");
                assert_eq!(plan(&src, skippable, Some([100, 200, 100]), None), [pre, pre], "equal: {case}");
                // A guessed count is no evidence that the block is rare.
                let guess = Some(forge_ir::PgoTrust::Guess);
                assert_eq!(plan(&src, skippable, Some([100, 10_000, 10]), guess), [pre, pre], "guessed: {case}");
            }
        }
    }

    #[test]
    fn symbol_addr_hoists_out_of_scan_loops_with_cap_on_aarch64() {
        let ir = r#"
data @t0 local rodata align 1 = "\00\01"
data @t1 local rodata align 1 = "\00\02"
data @t2 local rodata align 1 = "\00\03"
func @scan_tables(i64, i64) -> i64 export {
block0(n: i64, idx: i64):
  z = iconst.i64 0
  jump block1(z, z)
block1(i: i64, acc: i64):
  s0 = symbol_addr @t0
  s1 = symbol_addr @t1
  s2 = symbol_addr @t2
  p0 = iadd s0, idx
  p1 = iadd s1, idx
  p2 = iadd s2, idx
  b0 = load.i8 notrap p0
  b1 = load.i8 notrap p1
  b2 = load.i8 notrap p2
  u0 = uext.i64 b0
  u1 = uext.i64 b1
  u2 = uext.i64 b2
  a0 = iadd u0, u1
  a1 = iadd a0, u2
  acc1 = iadd acc, a1
  one = iconst.i64 1
  i1 = iadd i, one
  more = icmp ult i1, n
  brif more, block1(i1, acc1), block2
block2:
  return acc1
}
"#;
        let m = forge_ir::parse::parse_module(ir).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        let (_, f) = m.defined_funcs().next().unwrap();
        let mut lc = LowerCtx::default();
        Lower {
            f,
            decls: &m.decls,
            c: &mut lc,
            platform: Platform::Darwin,
            lse: false,
            crc: false,
            dotprod: false,
            fp16: false,
            x18: false,
            cur_block: 0,
        }
        .run()
        .unwrap();
        let pre_syms = lc.insts[lc.mblocks[0].start as usize..lc.mblocks[0].end as usize]
            .iter()
            .filter(|i| matches!(i, MInst::SymbolAddr { .. }))
            .count();
        let body_syms = lc.insts[lc.mblocks[1].start as usize..lc.mblocks[1].end as usize]
            .iter()
            .filter(|i| matches!(i, MInst::SymbolAddr { .. }))
            .count();
        assert_eq!(pre_syms, 2, "expected 2 symbols hoisted into preheader");
        assert_eq!(body_syms, 1, "expected 3rd symbol kept in body by cap");

        // GOT-indirect (`import`) symbols must not be hoisted out of the loop.
        let got_ir = r#"
data @ext_tbl import rodata align 1 = ""
func @scan_ext(i64, i64) -> i64 export {
block0(n: i64, idx: i64):
  z = iconst.i64 0
  jump block1(z, z)
block1(i: i64, acc: i64):
  s = symbol_addr @ext_tbl
  p = iadd s, idx
  b = load.i8 notrap p
  u = uext.i64 b
  acc1 = iadd acc, u
  one = iconst.i64 1
  i1 = iadd i, one
  more = icmp ult i1, n
  brif more, block1(i1, acc1), block2
block2:
  return acc1
}
"#;
        let mg = forge_ir::parse::parse_module(got_ir).unwrap();
        forge_ir::verify::verify_module(&mg).unwrap();
        let (_, fg) = mg.defined_funcs().next().unwrap();
        let mut lcg = LowerCtx::default();
        Lower {
            f: fg,
            decls: &mg.decls,
            c: &mut lcg,
            platform: Platform::Darwin,
            lse: false,
            crc: false,
            dotprod: false,
            fp16: false,
            x18: false,
            cur_block: 0,
        }
        .run()
        .unwrap();
        let pre_got = lcg.insts[lcg.mblocks[0].start as usize..lcg.mblocks[0].end as usize]
            .iter()
            .filter(|i| matches!(i, MInst::SymbolAddr { .. }))
            .count();
        let body_got = lcg.insts[lcg.mblocks[1].start as usize..lcg.mblocks[1].end as usize]
            .iter()
            .filter(|i| matches!(i, MInst::SymbolAddr { .. }))
            .count();
        assert_eq!(pre_got, 0, "expected GOT symbol not hoisted into preheader");
        assert_eq!(body_got, 1, "expected GOT symbol kept inside loop body");
    }

    fn shared_wide_constants(ir: &str, opt_size: forge_ir::OptSize) -> Vec<u64> {
        let mut m = forge_ir::parse::parse_module(ir).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        m.bodies.iter_mut().flatten().next().unwrap().opt_size = opt_size;
        let (_, f) = m.defined_funcs().next().unwrap();
        let mut lc = LowerCtx::default();
        Lower {
            f,
            decls: &m.decls,
            c: &mut lc,
            platform: Platform::Darwin,
            lse: false,
            crc: false,
            dotprod: false,
            fp16: false,
            x18: false,
            cur_block: 0,
        }
        .run()
        .unwrap();
        lc.shared_consts.iter().map(|s| s.bits).collect()
    }

    #[test]
    fn shared_wide_constants_count_uses_across_blocks() {
        // A single definition can qualify through its operands alone.
        let ir = "func @sum(i64) -> i64 export {
block0(x: i64):
  base = iconst.i64 70373039144960
  other = iconst.i64 70377334112256
  y = iadd x, other
  a = iadd y, base
  b = iadd a, base
  jump block1
block1:
  c = iadd b, base
  d = iadd c, base
  return d
}";
        let plan = |src: &str| shared_wide_constants(src, forge_ir::OptSize::None);
        // A second candidate already spans blocks by definition. The
        // operand walk is still needed to discover the first candidate.
        let mixed = ir.replace("  return d", "  next = iconst.i64 70377334112256
  e = iadd d, next
  f = iadd e, next
  g = iadd f, next
  return g");
        assert_eq!(plan(&mixed), vec![70377334112256, 70373039144960]);
        assert_eq!(plan(ir), vec![70373039144960]);
        assert!(plan(&ir.replace("iadd c, base", "iadd c, other")).is_empty());
        assert!(plan(&ir.replace("  jump block1\nblock1:\n", "")).is_empty());

        // Hoisting one definition to a loop preheader rules out sharing
        // the same constant from the entry block.
        let hoisted = ir.replace("  return d", "  jump block2(d)
block2(acc: i64):
  same = iconst.i64 70373039144960
  next = iadd acc, same
  brif next, block2(next), block3
block3:
  return next");
        assert!(plan(&hoisted).is_empty());
    }

    #[test]
    fn shared_wide_constants_require_wide_multi_block_reuse() {
        let add_blocks = |base: i64, blocks: usize| {
            let mut ir = "func @sum(i64) -> i64 export {\nblock0(i: i64):\n  zero = iconst.i64 0\n  jump block1(zero)\n".to_string();
            for k in 1..=blocks {
                let next = if k == blocks { format!("  return s{k}\n") } else { format!("  jump block{}(s{k})\n", k + 1) };
                ir.push_str(&format!(
                    "block{k}(a{k}: i64):\n  b{k} = iconst.i64 {base}\n  s{k} = iadd a{k}, b{k}\n{next}"
                ));
            }
            ir.push_str("}\n");
            ir
        };
        let wide = 70373039144960;
        assert_eq!(shared_wide_constants(&add_blocks(wide, 4), forge_ir::OptSize::None), vec![wide as u64]);
        assert!(shared_wide_constants(&add_blocks(0x1234, 4), forge_ir::OptSize::None).is_empty());
        assert!(shared_wide_constants(&add_blocks(-wide, 4), forge_ir::OptSize::None).is_empty());
        assert!(shared_wide_constants(&add_blocks(wide, 2), forge_ir::OptSize::None).is_empty());
        for size in [forge_ir::OptSize::Size, forge_ir::OptSize::MinSize] {
            assert!(shared_wide_constants(&add_blocks(wide, 4), size).is_empty());
        }
        let cold = add_blocks(wide, 4).replace("):\n  b", "): cold\n  b");
        assert!(shared_wide_constants(&cold, forge_ir::OptSize::None).is_empty());
    }
}

/// How a switch on powers of two finds the exponent of its selector.
#[derive(Copy, Clone)]
enum Pow2Sel {
    /// The selector is `1 << n`: `n` modulo the width.
    Count(Value),
    /// Its trailing zeros, when it has a single bit set.
    Ctz,
}

/// Keys a switch on powers of two needs to go on trailing zeros
/// (`FORGE_POW2_CTZ_MIN`, default 6).
fn pow2_ctz_min() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("FORGE_POW2_CTZ_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(6))
}

/// Fewest ranges a switch whose cases do work of their own needs before it
/// goes through a jump table rather than a tree of compares (LLVM's AArch64
/// lowering starts tables at the same count of clusters, on Apple and
/// generic CPUs alike). The table's indirect branch waits for the load of
/// its entry, so a misprediction costs more than one of the tree's
/// compares on a register: `miniz_oxide`'s `match match_len & 3` after
/// each LZ77 copy (one, two or three more bytes to store) spent a third of
/// inflate's time at the targets of its four-entry table. A smaller table
/// stays where its cases only produce values, which emission turns into
/// a branchless lookup ([`Lower::value_arms`]).
const MIN_JUMP_TABLE_RANGES: usize = 10;

/// `FORGE_NO_POW2_SWITCH=1`: no switch on the exponents of powers of two.
fn pow2_switch_off() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var_os("FORGE_NO_POW2_SWITCH").is_some())
}

#[cfg(test)]
mod wave31_tests {
    use super::*;
    use forge_ir::parse::parse_module;

    fn lower_ir(src: &str) -> Vec<MInst> {
        let m = parse_module(src).unwrap();
        forge_ir::verify::verify_module(&m).unwrap();
        let f = m.bodies[0].as_ref().unwrap();
        let mut c = LowerCtx::default();
        let mut l = Lower {
            f,
            decls: &m.decls,
            c: &mut c,
            platform: Platform::Linux,
            lse: false,
            crc: false,
            dotprod: false,
            fp16: false,
            x18: false,
            cur_block: 0,
        };
        l.run().unwrap();
        c.insts
    }

    #[test]
    fn wave31_bxor_branch_inversion_and_isub_fusion() {
        // 1. Single-use `brif (bxor(icmp eq x, y, 1))` -> `cmp; b.ne` (no Cset, no Eor).
        let insts_icmp = lower_ir(r#"
func @inv_icmp(i64, i64) -> i64 export {
block0(x: i64, y: i64):
  c = icmp eq x, y
  one = iconst.i8 1
  nc = bxor c, one
  brif nc, block1, block2
block1:
  r1 = iconst.i64 10
  return r1
block2:
  r2 = iconst.i64 20
  return r2
}
"#);
        assert!(
            !insts_icmp.iter().any(|i| matches!(i, MInst::CSel { .. } | MInst::AluRRImmLogic { op: AluOp::Eor, .. })),
            "single-use bxor(icmp, 1) must not emit CondSel/Cset or Eor: {insts_icmp:?}"
        );
        assert!(
            insts_icmp.iter().any(|i| matches!(i, MInst::CondBr { kind: CondBrKind::Cond(Cond::Ne), .. })),
            "expected inverted Cond::Ne branch: {insts_icmp:?}"
        );

        // 2. Single-use `brif (bxor(fcmp lt x, y, 1))` -> `fcmp; b.pl` (exact NaN-safe invert of Mi).
        let insts_fcmp = lower_ir(r#"
func @inv_fcmp(f64, f64) -> i64 export {
block0(x: f64, y: f64):
  c = fcmp lt x, y
  one = iconst.i8 1
  nc = bxor c, one
  brif nc, block1, block2
block1:
  r1 = iconst.i64 1
  return r1
block2:
  r2 = iconst.i64 2
  return r2
}
"#);
        assert!(
            !insts_fcmp.iter().any(|i| matches!(i, MInst::CSel { .. } | MInst::AluRRImmLogic { op: AluOp::Eor, .. })),
            "single-use bxor(fcmp, 1) must not emit CondSel/Cset or Eor: {insts_fcmp:?}"
        );
        assert!(
            insts_fcmp.iter().any(|i| matches!(i, MInst::CondBr { kind: CondBrKind::Cond(Cond::Pl), .. })),
            "expected NaN-safe inverted Cond::Pl branch for !(fcmp lt): {insts_fcmp:?}"
        );

        // 3. Known 0/1 bool (`band(x, 1)` used both as return and inverted branch) -> `cbz`, no Eor.
        let insts_bool = lower_ir(r#"
func @inv_known_bool(i32) -> i32 export {
block0(x: i32):
  one = iconst.i32 1
  b = band x, one
  nb = bxor b, one
  brif nb, block1, block2
block1:
  return b
block2:
  z = iconst.i32 7
  return z
}
"#);
        assert!(
            !insts_bool.iter().any(|i| matches!(i, MInst::AluRRImmLogic { op: AluOp::Eor, .. })),
            "known 0/1 bool bxor(_, 1) must fuse to cbz without Eor: {insts_bool:?}"
        );
        assert!(
            insts_bool.iter().any(|i| matches!(i, MInst::CondBr { kind: CondBrKind::Zero(_, Size::W), .. })),
            "expected CondBrKind::Zero(W) for !(x & 1): {insts_bool:?}"
        );

        // 3b. Multi-use `icmp` (`c` returned AND used in `brif (bxor(c, 1))`):
        //     path (iv) fuses `bxor` to `cbz` without `eor #1`.
        let insts_multi_icmp = lower_ir(r#"
func @inv_multi_icmp(i64, i64) -> i8 export {
block0(x: i64, y: i64):
  c = icmp eq x, y
  one = iconst.i8 1
  nc = bxor c, one
  brif nc, block1, block2
block1:
  return c
block2:
  z = iconst.i8 1
  return z
}
"#);
        assert!(
            !insts_multi_icmp.iter().any(|i| matches!(i, MInst::AluRRImmLogic { op: AluOp::Eor, .. })),
            "multi-use icmp in bxor(_, 1) must fold to cbz without Eor: {insts_multi_icmp:?}"
        );
        assert!(
            insts_multi_icmp.iter().any(|i| matches!(i, MInst::CondBr { kind: CondBrKind::Zero(_, Size::W), .. })),
            "expected CondBrKind::Zero(W) for multi-use !(icmp): {insts_multi_icmp:?}"
        );

        // 4. Negative (G3.1): arbitrary i8 param `x` is NOT known 0/1; `brif (bxor(x, 1))`
        //    must NOT fold to `cbz x` (`x == 2` must take taken branch!).
        let insts_nonbool = lower_ir(r#"
func @nonbool_bxor1(i8) -> i64 export {
block0(x: i8):
  one = iconst.i8 1
  nb = bxor x, one
  brif nb, block1, block2
block1:
  r1 = iconst.i64 1
  return r1
block2:
  r2 = iconst.i64 2
  return r2
}
"#);
        assert!(
            !insts_nonbool.iter().any(|i| matches!(i, MInst::CondBr { kind: CondBrKind::Zero(..), .. })),
            "non-bool i8 bxor(_, 1) must not emit CondBrKind::Zero: {insts_nonbool:?}"
        );

        // 5. `brif (isub(x, y))` -> `cmp x, y; b.ne` without `sub`.
        let insts_sub = lower_ir(r#"
func @brif_isub(i64, i64) -> i64 export {
block0(x: i64, y: i64):
  d = isub x, y
  brif d, block1, block2
block1:
  r1 = iconst.i64 1
  return r1
block2:
  r2 = iconst.i64 2
  return r2
}
"#);
        assert!(
            !insts_sub.iter().any(|i| matches!(i, MInst::AluRRR { op: AluOp::Sub, .. })),
            "brif(isub(x, y)) should compare directly without sub: {insts_sub:?}"
        );
        assert!(
            insts_sub.iter().any(|i| matches!(i, MInst::CondBr { kind: CondBrKind::Cond(Cond::Ne), .. })),
            "expected Cond::Ne for brif(isub): {insts_sub:?}"
        );
    }
}
