//! Instruction selection: Forge IR -> [`MInst`] with virtual registers.
//!
//! Same scheme as the AArch64 backend: each IR block is lowered *backwards*
//! (terminator first) so that when an instruction is reached, every
//! same-block user has already decided whether it folded the instruction
//! into itself (compare+branch, address modes, immediates, ...). Each IR
//! instruction's machine code is produced forward into a small chunk; chunks
//! are reversed at the end of the block.
//!
//! Narrow-integer invariant: an `i8`/`i16`/`i32` value lives in a 64-bit
//! register whose bits above the type width are **undefined**. Arithmetic
//! on narrow types uses 32-bit instructions; compares and tests use the
//! native 8/16-bit forms, so they need no extension. Instructions whose
//! result depends on the upper bits (division, right shifts, extensions,
//! int->float, ...) extend explicitly.
//!
//! Flags: a flag-setting instruction and its reader (`setcc`, `cmov`,
//! `jcc`) are always emitted next to each other in one chunk, with nothing
//! but flag-neutral instructions between them.

use forge_codegen::{CodegenError, PReg, PRegSet, Reg, RegClass, RelocTarget, VReg};
use forge_ir::*;
use smallvec::SmallVec;

use crate::abi::{ArgLoc, classify};
use crate::inst::*;
use crate::regs::*;

mod asm;
mod evex;
mod ops;
mod shuffle;
mod switch;
mod v512;
mod vec;

/// A machine block produced by lowering.
#[derive(Clone, Debug, Default)]
pub struct MBlock {
    /// Label id (branch targets refer to ids, not positions).
    pub id: u32,
    pub cold: bool,
    /// Moved out of line by [`crate::emit::call_sink`].
    pub sunk: bool,
    /// Owning IR block index (`u32::MAX` when synthetic).
    pub ir_block: u32,
    pub shared_tail: bool,
    pub start: u32,
    pub end: u32,
    pub params: (u32, u32),
    pub args: (u32, u32),
}

/// Machine code, relocations, and optional scratch-register staging slots of an `MInst::Asm`.
pub struct AsmBlob {
    pub code: Vec<u8>,
    /// The code starts at a multiple of this (0 or 1: anywhere).
    pub align: u32,
    pub relocs: Vec<forge_codegen::Reloc>,
    pub r11_in: Option<(u32, Type)>,
    pub r11_out: Option<(u32, Type)>,
    pub xmm15_in: Option<(u32, Type)>,
    pub xmm15_out: Option<(u32, Type)>,
}

/// Whether a function compiled without a caller-provided placement may skip
/// optional fetch padding: an explicit `cold` declaration (the object writer
/// routes it to a cold section) that a measured hot PGO entry count
/// overrides. `noreturn` alone never skips: diverging (`-> !`) functions
/// commonly host hot worker/event loops.
pub(crate) fn inferred_padding_cold(decls: &ModuleDecls, func: &Function) -> bool {
    decls.func_by_name(&func.name).is_some_and(|id| decls.func(id).cold)
        && func.pgo_entry_count.is_none_or(|count| count == 0)
}

impl LowerCtx {
    /// Records the target features of the function about to be lowered.
    /// `ymm` is whether it holds 256-bit values in `ymm` registers, `zmm`
    /// whether it holds 512-bit values in `zmm` registers.
    pub fn set_features(&mut self, features: crate::X86Features, ymm: bool, zmm: bool) {
        self.features = features;
        self.avx = features.avx;
        self.avx2 = features.avx2;
        self.fma = features.fma;
        self.f16c = features.f16c;
        self.vpclmulqdq = features.vpclmulqdq;
        self.ymm = ymm;
        self.zmm = zmm;
    }
}

/// Reusable lowering state and output.
#[derive(Default)]
pub struct LowerCtx {
    pub win64: bool,
    pub msvc: bool,
    /// Function target features enable AVX (`+avx` or higher).
    pub avx: bool,
    /// Function target features enable AVX2 (`+avx2` or higher).
    pub avx2: bool,
    /// Function target features enable FMA3 (`+fma`, or `+avx512f` which implies it).
    pub fma: bool,
    /// Function target features enable F16C (`+f16c`, or `+avx512f` which implies it).
    pub f16c: bool,
    /// Function target features enable VPCLMULQDQ (`+vpclmulqdq`).
    pub vpclmulqdq: bool,
    /// Function uses 256-bit `ymm` values (`avx && func.uses_v256()`).
    pub ymm: bool,
    /// Function uses 512-bit `zmm` values (`avx512f && func.uses_v512()`):
    /// every `Vector` register move and spill is 64 bytes wide.
    pub zmm: bool,
    /// Every target feature of the function. The `EVEX` instructions are
    /// selected only when `features` enables them.
    pub features: crate::X86Features,
    /// Any call in this function returns a `v256` value in `ymm`.
    pub has_v256_call_ret: bool,
    /// Any call in this function returns a `v512` value in `zmm`.
    pub has_v512_call_ret: bool,
    /// The words of each `MInst::VConst512`.
    pub consts512: Vec<[u64; 8]>,
    /// The words of each `MInst::VexAluPool256` literal.
    pub consts256: Vec<[u64; 4]>,
    /// ELF thread-local options (`None` on other formats).
    pub tls: Option<forge_codegen::TlsOptions>,
    /// Which functions keep their `rbp` frame record.
    pub frame_pointers: forge_codegen::FramePointers,
    /// Disables the System V x86-64 128-byte red zone (`-C no-redzone`).
    pub disable_redzone: bool,
    /// An inline asm block uses the stack or names the frame pointer: the
    /// function keeps its frame record.
    pub asm_stack: bool,
    /// The function omits its frame record and may allocate rbp as a
    /// callee-saved GPR.
    pub allow_rbp: bool,
    /// The function could omit its frame record as for `allow_rbp`, but makes
    /// no call in a loop: it only allocates rbp if a loop spills without it.
    pub rbp_on_loop_spill: bool,
    // per value
    vreg_of: Vec<u32>,
    uses: Vec<u32>,
    /// Uses other than as the address of a load / store in the defining block.
    other_uses: Vec<u32>,
    /// Uses other than as a non-constant operand of a 64-bit `iadd` in the
    /// defining block.
    non_scale_uses: Vec<u32>,
    /// Uses other than as the condition of a `select` / `brif` in the
    /// defining block.
    non_cond_uses: Vec<u32>,
    /// Of an integer constant: its uses as an operand of a 64-bit `band`
    /// with a non-constant (`mask_uses`) and its other uses
    /// (`non_mask_uses`), counted before lowering (the low-mask `band` of lower/ops.rs).
    /// Uses through a register alias (`nonnull`, `trunc`) are the constant's.
    mask_uses: Vec<u32>,
    non_mask_uses: Vec<u32>,
    /// Per value: the block (`last_read_block`) and 1 + the position in it of
    /// its last reader, filled for one block at a time on demand.
    last_read: Vec<(u32, u32)>,
    last_read_block: u32,
    /// The `iconst` each value is through value aliases (`ValueDef::Alias`)
    /// and register aliases (`nonnull`, `trunc`), or NONE: `iconst_root` of
    /// every value, found in one linear pass before lowering
    /// (`plan_const_roots`).
    const_root: Vec<u32>,
    /// Float value properties (`F_NON_NAN`, `F_NOT_NEG_ZERO`, ...).
    fprop: Vec<u8>,
    /// Per-value flag: non-entry narrow integer block parameter whose incoming
    /// arguments are all known zero-extended in their 64-bit registers.
    param_zext: Vec<bool>,
    alias: Vec<u32>,
    // per inst
    fused: Vec<bool>,
    inst_block: Vec<u32>,
    inst_color: Vec<u32>,
    /// Per stack-slot mask of 8-byte granules written by narrower (<16B) stores
    /// anywhere in the function (bit 63 covers offsets < 0 or >= 504).
    slot_narrow_mask: Vec<u64>,
    /// Payload masks that can read a rotate emitted by their sole predecessor.
    rotated_payloads: rustc_hash::FxHashMap<Inst, Reg>,
    /// Logical right shifts whose consumers observe only a low truncated
    /// field. Their low bits can be produced by a non-destructive RORX.
    rotate_truncated: BitSet,
    // per block
    in_edges: Vec<u32>,
    last_pred: Vec<Block>,
    pub(crate) mblock_of: Vec<u32>,
    hoist_to: Vec<u32>,
    hoisted: Vec<Vec<Inst>>,
    /// Per-IR-inst flag: `SymbolAddr` used on a call-free fast cycle of a loop
    /// that also contains a side-call; keeps its vreg eligible for a
    /// callee-saved register across calls while remaining rematerializable.
    pub(crate) keep_sym_inst: Vec<bool>,
    /// Vreg indices of `keep_sym_inst` definitions populated during lowering.
    pub(crate) remat_keep_across_call: Vec<u32>,
    reachable: Vec<bool>,
    order: Vec<Block>,
    /// Vreg holding the incoming struct-return pointer (returned in rax).
    sret: Option<Reg>,
    /// Frame copy for the implicit return use, which IR outlining cannot see.
    sret_slot: Option<u32>,
    /// Virtual YMM register holding the duplicated-u16 `vpshufb` mask loaded
    /// once at entry, when pre-scanned for a matching shift chain.
    pub(super) pshufb_mask: Option<Reg>,
    // output
    pub insts: Vec<MInst>,
    pub mblocks: Vec<MBlock>,
    /// Indices into `mblocks` in emission order (entry first).
    pub emit_seq: Vec<u32>,
    /// The IR block (its index) of each machine block that has one: the
    /// block with id `k` below `order_block.len()`. Auxiliary blocks have
    /// higher ids and follow the block they belong to in `mblocks`.
    pub(crate) order_block: Vec<u32>,
    /// Innermost loop of each IR block (by block index; `u32::MAX`: none)
    /// and the parent of each loop. Populated whenever the function has loops
    /// or a preferred emission order.
    pub(crate) loop_of: Vec<u32>,
    pub(crate) loop_parent: Vec<u32>,
    /// IR block index of each natural loop's header (`li.loops[l].header`).
    pub(crate) loop_header: Vec<u32>,
    /// Per-loop PGO execution count of the loop header (`empty` without PGO).
    pub(crate) loop_pgo: Vec<u64>,
    /// Function PGO entry count (`None` without PGO).
    pub(crate) pgo_entry_count: Option<u64>,
    /// Optimize code size (`-C opt-level=s` / `z`).
    pub(crate) opt_size: bool,
    /// Aggressive code-size optimization (`-C opt-level=z`).
    pub(crate) min_size: bool,
    /// Skip optional function and loop fetch padding: size-optimized, or a
    /// cold function whose cold text is link-isolated from hot text.
    pub(crate) skip_fetch_padding: bool,
    /// Cold for optional fetch padding, decided and format-gated by
    /// `X64Isa::compile_function` (Mach-O/COFF cold sections are isolated
    /// from hot text, while ELF linkers interleave `.text.unlikely.*` with
    /// hot `.text`). `None` (only standalone `LowerCtx` uses) keeps padding.
    pub(crate) cold_padding: Option<bool>,
    /// Per-IR-block PGO execution counts (`empty` without PGO).
    pub(crate) pgo_block_counts: Vec<u64>,
    /// Whether the function supplied a preferred emission order (`emit_order`).
    pub(crate) has_emit_order: bool,
    pub params_pool: Vec<VReg>,
    pub args_pool: Vec<VReg>,
    pub jt_targets: Vec<u32>,
    pub call_infos: Vec<CallInfo>,
    /// Code, relocations, and optional scratch-register slots of each `MInst::Asm`.
    pub asm: Vec<AsmBlob>,
    /// Registers inline assembly reads or writes: callee-saved ones among them are saved.
    pub asm_regs: PRegSet,
    /// Source location of each call (parallel to `call_infos`; empty
    /// without debug info), and of the instruction being lowered.
    pub call_locs: Vec<u64>,
    pub cur_loc: u64,
    /// Source location of each machine instruction (parallel to `insts`;
    /// empty without debug info, see [`forge_codegen::lines`]).
    pub inst_locs: Vec<u64>,
    pub vreg_class: Vec<RegClass>,
    pub num_mblock_ids: u32,
    pub outgoing_size: u32,
    pub outgoing_align: u32,
    pub has_calls: bool,
    /// True if any IR load or store in this function is `MemFlags::VOLATILE`.
    pub has_volatile: bool,
    pub has_stack_addr: bool,
    /// System V variadic definition that reads its arguments: the scratch
    /// slot holding the register save area and the initial `va_list`.
    pub va_area: Option<u32>,
    /// Call to lower as a tail call (its block's `return` was skipped).
    pub tail_call: Option<Inst>,
    /// Invoking call of the block being lowered: its result moves are
    /// already in the block of the normal edge.
    pub invoke_call: Option<Inst>,
    /// Scratch stack slots of the lowering `(size, align)`, numbered after
    /// the function's own slots.
    pub extra_slots: Vec<(u32, u32)>,
    /// The stack-protector canary slot (`forge_codegen::stack_protect`):
    /// the frame layout puts it above every other slot.
    pub canary_slot: Option<u32>,
    /// Fast `-O0` codegen mode: skip non-essential machine optimization passes.
    pub fast: bool,
    /// The function is an MSVC funclet (`forge_codegen::wineh::outline`):
    /// its calls are never tail calls.
    pub funclet: bool,
    /// A catch funclet returns in rax the address where its parent
    /// continues: a landing of this function ([`crate::LANDING_MARK`]).
    pub landing_of: Option<forge_ir::FuncId>,
    /// The CRT can enter this piece at a catch landing. Dominance from the
    /// ordinary entry alone cannot justify keeping constants in registers.
    pub(super) has_landings: bool,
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
    stack: Vec<Block>,
    /// Switches lowered to value tables, and the tables' elements.
    value_switches: Vec<switch::ValueSwitch>,
    pub table_values: Vec<u64>,
}

struct AuxBlock {
    id: u32,
    start: u32,
    end: u32,
    args: (u32, u32),
    /// Source location of the instruction it was lowered for.
    loc: u64,
}

const NONE: u32 = u32::MAX;

pub(super) const F_NON_NAN: u8 = 1;
pub(super) const F_NOT_NEG_ZERO: u8 = 2;
pub(super) const F_NOT_POS_ZERO: u8 = 4;
pub(super) const F_NON_NEG: u8 = 8;
pub(super) const F_NON_POS: u8 = 16;
const F_ALL: u8 = F_NON_NAN | F_NOT_NEG_ZERO | F_NOT_POS_ZERO | F_NON_NEG | F_NON_POS;

pub struct Lower<'a> {
    pub f: &'a Function,
    pub decls: &'a ModuleDecls,
    pub c: &'a mut LowerCtx,
    pub darwin: bool,
    /// IR block being lowered (index).
    pub cur_block: u32,
    /// Position in that block of the instruction being lowered.
    pub cur_pos: usize,
}

type R<T> = Result<T, CodegenError>;

fn unsupported<T>(s: impl Into<String>) -> R<T> {
    Err(CodegenError::Unsupported(s.into()))
}

/// Operation size for values of type `ty` (32-bit for narrow types).
#[inline]
fn op_sz(ty: Type) -> Sz {
    Sz::op(ty.bits())
}
/// Native size of `ty` (compares, tests, rotates, memory).
#[inline]
fn nat_sz(ty: Type) -> Sz {
    Sz::from_bits(ty.bits())
}
fn fsz(ty: Type) -> FSz {
    match ty {
        Type::F16 => FSz::H,
        Type::F32 => FSz::S,
        _ => FSz::D,
    }
}

fn int_cc(cc: IntCC) -> Cc {
    match cc {
        IntCC::Eq => Cc::E,
        IntCC::Ne => Cc::Ne,
        IntCC::Slt => Cc::L,
        IntCC::Sle => Cc::Le,
        IntCC::Sgt => Cc::G,
        IntCC::Sge => Cc::Ge,
        IntCC::Ult => Cc::B,
        IntCC::Ule => Cc::Be,
        IntCC::Ugt => Cc::A,
        IntCC::Uge => Cc::Ae,
    }
}

/// Register class of a value of type `ty`.
fn class_of(ty: Type) -> RegClass {
    match ty {
        Type::I8 | Type::I16 | Type::I32 | Type::I64 | Type::I128 => RegClass::Int,
        Type::F16 | Type::F32 | Type::F64 => RegClass::Float,
        Type::V128 | Type::V256 | Type::V512 => RegClass::Vector,
    }
}

/// Register-to-register copy of a value of type `ty`.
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

/// Recognizes `select(fcmp cc x, y, val, +0.0)` or
/// `select(fcmp cc x, y, +0.0, val)` where `x`/`y` and `val` have the same
/// scalar float type. Returns `(lhs, rhs, sse_imm, val, zero_val)` so lowering
/// can emit branchless `cmp{ss,sd} m, lhs, rhs, sse_imm; andps rd, m, val`.
pub(crate) fn select_fcmp_zero(f: &Function, cond: Value, a: Value, b: Value) -> Option<(Value, Value, u8, Value, Value)> {
    let ty = f.value_type(a);
    if !matches!(ty, Type::F32 | Type::F64) {
        return None;
    }
    let &InstData::Fcmp { cc, args: [x, y] } = f.value_inst_data(f.resolve(cond))? else { return None };
    let (x, y, a, b) = (f.resolve(x), f.resolve(y), f.resolve(a), f.resolve(b));
    if a == b || f.value_type(x) != ty {
        return None;
    }
    let is_pos_zero = |v: Value| matches!(f.value_inst_data(v), Some(InstData::Fconst { bits: 0, .. }));
    let (val, zv, inv) = if is_pos_zero(b) {
        (a, b, false)
    } else if is_pos_zero(a) {
        (b, a, true)
    } else {
        return None;
    };
    let (lhs, rhs, imm) = match (cc, inv) {
        (FloatCC::Eq, false) | (FloatCC::Ne, true) => (x, y, 0),
        (FloatCC::Lt, false) => (x, y, 1),
        (FloatCC::Le, false) => (x, y, 2),
        (FloatCC::Uno, false) | (FloatCC::Ord, true) => (x, y, 3),
        (FloatCC::Ne, false) | (FloatCC::Eq, true) => (x, y, 4),
        (FloatCC::Lt, true) => (x, y, 5),
        (FloatCC::Le, true) => (x, y, 6),
        (FloatCC::Ord, false) | (FloatCC::Uno, true) => (x, y, 7),
        (FloatCC::Gt, false) => (y, x, 1),
        (FloatCC::Ge, false) => (y, x, 2),
        (FloatCC::Gt, true) => (y, x, 5),
        (FloatCC::Ge, true) => (y, x, 6),
    };
    Some((lhs, rhs, imm, val, zv))
}

/// A scalar `select (fcmp lt|gt x, y), a, b` that is exactly one
/// `minss`/`maxss` (`minsd`/`maxsd`): `(max, rn, rm)` for `rd = rn op rm`.
///
/// `minss rn, rm` is `rn < rm ? rn : rm` and `maxss rn, rm` is
/// `rn > rm ? rn : rm`, bit for bit: a NaN on either side, or two zeros,
/// gives `rm` unchanged, as the select gives its second arm when the
/// ordered comparison is false. So `x < y ? x : y` is `minss x, y`, and
/// `x < y ? y : x`, which is `y > x ? y : x`, is `maxss y, x` (the same with
/// `gt`). `f32::clamp` is two of them once if-converted (`if x < min { min }`
/// is `maxss min, x`, then `if x > max { max }` is `minss max, x`), which
/// keeps its NaN (`self` unchanged) and `-0.0` (`(-0.0).clamp(0.0, 1.0)` is
/// `-0.0`) results. The condition is not read: the comparison is left to
/// its other uses, if any.
pub(crate) fn select_min_max(f: &Function, cond: Value, a: Value, b: Value) -> Option<(bool, Value, Value)> {
    if !matches!(f.value_type(a), Type::F32 | Type::F64) {
        return None;
    }
    let &InstData::Fcmp { cc, args: [x, y] } = f.value_inst_data(f.resolve(cond))? else { return None };
    let lt = match cc {
        FloatCC::Lt => true,
        FloatCC::Gt => false,
        _ => return None,
    };
    let (x, y, a, b) = (f.resolve(x), f.resolve(y), f.resolve(a), f.resolve(b));
    if x == y {
        return None;
    }
    if (a, b) == (x, y) {
        Some((!lt, x, y))
    } else if (a, b) == (y, x) {
        Some((lt, y, x))
    } else {
        None
    }
}

fn iconst_val(f: &Function, v: Value) -> Option<u64> {
    let v = f.resolve(v);
    let ty = f.value_type(v);
    match f.value_inst_data(v)? {
        InstData::Iconst { imm, .. } => Some(*imm as u64 & ty.mask()),
        InstData::Unary { op: UnaryOp::Trunc | UnaryOp::NonNull, arg, .. } => iconst_val(f, *arg).map(|c| c & ty.mask()),
        _ => None,
    }
}

/// True if `v` is an `i64` shift/mul by `2|4|8` of a non-constant index.
fn is_pow2_scale_def(f: &Function, v: Value) -> bool {
    let v = f.resolve(v);
    if f.value_type(v) != Type::I64 {
        return false;
    }
    let Some(InstData::Binary { op, args: [a, b] }) = f.value_inst_data(v) else { return false };
    let (index, shift) = match *op {
        BinaryOp::Ishl => {
            let Some(k) = iconst_val(f, *b) else { return false };
            (*a, k % 64)
        }
        BinaryOp::Imul => {
            let (idx, sc) = if iconst_val(f, *a).is_some() { (*b, *a) } else { (*a, *b) };
            let Some(k) = iconst_val(f, sc) else { return false };
            if !k.is_power_of_two() {
                return false;
            }
            (idx, u64::from(k.trailing_zeros()))
        }
        _ => return false,
    };
    !is_iconst_val(f, index) && (1..=3).contains(&shift)
}

/// If `v` is an `i64` `imul(idx, (3|5|9) << s)` with `s in 1..=3` and
/// non-constant `idx`, returns `(idx, odd, s)`.
pub(super) fn odd_shift_scale_def(f: &Function, v: Value) -> Option<(Value, u8, u8)> {
    let v = f.resolve(v);
    if f.value_type(v) != Type::I64 {
        return None;
    }
    let InstData::Binary { op: BinaryOp::Imul, args: [a, b] } = *f.value_inst_data(v)? else { return None };
    let (idx, sc) = if iconst_val(f, a).is_some() { (b, a) } else { (a, b) };
    if is_iconst_val(f, idx) {
        return None;
    }
    let k = iconst_val(f, sc)?;
    if k == 0 {
        return None;
    }
    let shift = k.trailing_zeros();
    let odd = k >> shift;
    ((1..=3).contains(&shift) && matches!(odd, 3 | 5 | 9)).then_some((idx, odd as u8, shift as u8))
}

fn is_iconst_val(f: &Function, v: Value) -> bool {
    iconst_root(f, v).is_some()
}

/// One step from a value toward its `iconst`, read from that value's own
/// definition: a chain of value aliases is stepped through once, never
/// resolved again from each of its values.
enum ConstStep {
    /// The value is an `iconst`.
    Iconst,
    /// The value is a value alias (`ValueDef::Alias`, as `replace_uses`
    /// leaves it) or a register alias (`trunc`, `nonnull`) of this value.
    Through(Value),
    /// The value is anything else.
    Other,
}

fn const_step(f: &Function, v: Value) -> ConstStep {
    match f.values.get(v.index()).map(|d| d.def) {
        Some(ValueDef::Alias(next)) => ConstStep::Through(next),
        Some(ValueDef::Result(i, _)) => match f.insts[i.index()] {
            InstData::Iconst { .. } => ConstStep::Iconst,
            InstData::Unary { op: UnaryOp::Trunc | UnaryOp::NonNull, arg, .. } => ConstStep::Through(arg),
            _ => ConstStep::Other,
        },
        _ => ConstStep::Other,
    }
}

/// The `iconst` that `v` is, through value aliases (`ValueDef::Alias`) and
/// register aliases (`trunc`, `nonnull`). A loop of one step per value, so a
/// chain of any length fits any stack and is walked once: a longer walk is a
/// cycle, which only unreachable code can hold.
fn iconst_root(f: &Function, mut v: Value) -> Option<Value> {
    for _ in 0..f.values.len() {
        match const_step(f, v) {
            ConstStep::Iconst => return Some(v),
            ConstStep::Through(next) => v = next,
            ConstStep::Other => return None,
        }
    }
    None
}

/// Fills `root` with `iconst_root` of every value (NONE for none) in O(n)
/// for n values, without recursion. Value aliases (`ValueDef::Alias`) and
/// register aliases are steps of one walk: a chain is walked down once, to
/// its `iconst`, to a value already resolved, or to anything else, and then
/// once more to give each of its values that root. A chain of n aliases of
/// either kind costs 2n steps, where `iconst_root` (or `Function::resolve`)
/// of each value would cost n^2 / 2. A cycle (unreachable code) has no root.
fn plan_const_roots(f: &Function, root: &mut Vec<u32>) {
    const UNSEEN: u32 = NONE - 1;
    const ON_PATH: u32 = NONE - 2;
    root.clear();
    root.resize(f.values.len(), UNSEEN);
    for i in 0..root.len() {
        if root[i] != UNSEEN {
            continue;
        }
        let start = Value(i as u32);
        let mut v = start;
        let r = loop {
            match root[v.index()] {
                UNSEEN => {}
                ON_PATH => break NONE,
                r => break r,
            }
            match const_step(f, v) {
                ConstStep::Iconst => {
                    root[v.index()] = v.0;
                    break v.0;
                }
                ConstStep::Through(next) if next.index() < root.len() => {
                    root[v.index()] = ON_PATH;
                    v = next;
                }
                _ => {
                    root[v.index()] = NONE;
                    break NONE;
                }
            }
        };
        let mut v = start;
        while root[v.index()] == ON_PATH {
            root[v.index()] = r;
            let ConstStep::Through(next) = const_step(f, v) else { break };
            v = next;
        }
    }
}

/// An entry of `plan_const_roots`.
fn root_of(root: &[u32], v: Value) -> Option<Value> {
    let r = root[v.index()];
    (r != NONE).then_some(Value(r))
}

/// True when `lower_memop` lowers this constant-length `MemOp` directly to
/// `MInst::Load`/`MInst::Store` or `MInst::MemCopy256` using folded `AMode` operands
/// (`wave27_memory_avx_memops_and_copies.lean` §1 `T1_1`, `T1_4`).
pub(super) fn memop_uses_amode(kind: MemOpKind, len: u64, chunk: u64, min_size: bool, cold_or_opt_size: bool) -> bool {
    match kind {
        MemOpKind::Copy => {
            let cap = if min_size {
                32
            } else if cold_or_opt_size {
                128
            } else {
                8 * chunk
            };
            len > 0 && len <= cap
        }
        MemOpKind::Move => (16..=if min_size { 32 } else { 64 }).contains(&len),
        MemOpKind::Set => false,
    }
}

fn mark_slot_narrow(mask: &mut [u64], slot: u32, off: i64, len: i64) {
    let Some(m) = mask.get_mut(slot as usize) else { return };
    if len <= 0 {
        return;
    }
    let hi = off.saturating_add(len);
    if off < 0 || hi > 63 * 8 {
        *m |= 1u64 << 63;
    }
    if off < 63 * 8 && hi > 0 {
        let g0 = (off.max(0) / 8).min(62) as u32;
        let g1 = ((hi - 1).max(0) / 8).min(62) as u32;
        for g in g0..=g1 {
            *m |= 1u64 << g;
        }
    }
}

fn find_base_stack_slot(f: &Function, mut v: Value, depth: u8) -> Option<u32> {
    for _ in 0..depth {
        v = f.resolve(v);
        match *f.value_inst_data(v)? {
            InstData::StackAddr { slot, .. } => return Some(slot.0),
            InstData::Unary { op: UnaryOp::NonNull, arg, .. } => v = arg,
            InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub, args: [a, b] }
                if f.value_type(v) == Type::I64 =>
            {
                if let Some(s) = find_base_stack_slot(f, a, depth - 1) {
                    return Some(s);
                }
                return find_base_stack_slot(f, b, depth - 1);
            }
            _ => return None,
        }
    }
    None
}

fn record_slot_narrow_store(
    f: &Function,
    const_root: &[u32],
    mask: &mut [u64],
    mut addr: Value,
    offset: i32,
    len: i32,
) {
    let mut off = i64::from(offset);
    let iconst = |v: Value| -> Option<i64> {
        let k = root_of(const_root, v)?;
        let InstData::Iconst { imm, .. } = *f.value_inst_data(k)? else { return None };
        Some((imm as u64 & f.value_type(k).mask() & f.value_type(v).mask()) as i64)
    };
    for _ in 0..4 {
        addr = f.resolve(addr);
        match f.value_inst_data(addr) {
            Some(&InstData::StackAddr { slot, offset: slot_off }) => {
                mark_slot_narrow(mask, slot.0, i64::from(slot_off).saturating_add(off), i64::from(len));
                return;
            }
            Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) => addr = arg,
            Some(&InstData::Binary { op: BinaryOp::Iadd, args }) if f.value_type(addr) == Type::I64 => {
                if let Some(c) = iconst(args[1]) {
                    off = off.saturating_add(c);
                    addr = args[0];
                } else if let Some(c) = iconst(args[0]) {
                    off = off.saturating_add(c);
                    addr = args[1];
                } else {
                    if let Some(slot) = find_base_stack_slot(f, addr, 4)
                        && let Some(m) = mask.get_mut(slot as usize)
                    {
                        *m = !0u64;
                    }
                    return;
                }
            }
            Some(&InstData::Binary { op: BinaryOp::Isub, args: [a, b] }) if f.value_type(addr) == Type::I64 => {
                if let Some(c) = iconst(b) {
                    off = off.saturating_sub(c);
                    addr = a;
                } else {
                    if let Some(slot) = find_base_stack_slot(f, a, 4)
                        && let Some(m) = mask.get_mut(slot as usize)
                    {
                        *m = !0u64;
                    }
                    return;
                }
            }
            _ => return,
        }
    }
    if let Some(slot) = find_base_stack_slot(f, addr, 2)
        && let Some(m) = mask.get_mut(slot as usize)
    {
        *m = !0u64;
    }
}

pub(crate) fn load_op(ty: Type) -> LoadOp {
    match ty {
        Type::I8 => LoadOp::U8,
        Type::I16 => LoadOp::U16,
        Type::I32 => LoadOp::U32,
        Type::I64 => LoadOp::Q64,
        Type::F16 => LoadOp::F16,
        Type::F32 => LoadOp::F32,
        Type::F64 => LoadOp::F64,
        Type::V128 => LoadOp::V128,
        Type::V256 => LoadOp::V256,
        Type::V512 => LoadOp::V512,
        Type::I128 => unreachable!(),
    }
}

pub(crate) fn store_op(ty: Type) -> StoreOp {
    match ty {
        Type::I8 => StoreOp::B8,
        Type::I16 => StoreOp::W16,
        Type::I32 => StoreOp::L32,
        Type::I64 => StoreOp::Q64,
        Type::F16 => StoreOp::F16,
        Type::F32 => StoreOp::F32,
        Type::F64 => StoreOp::F64,
        Type::V128 => StoreOp::V128,
        Type::V256 => StoreOp::V256,
        Type::V512 => StoreOp::V512,
        Type::I128 => unreachable!(),
    }
}

/// A returned value, or the register an inlined return already has it in.
#[derive(Copy, Clone)]
enum RetArg {
    Value(Value),
    Reg(Reg, Type),
}

impl<'a> Lower<'a> {
    // ------------------------------------------------------------ setup

    pub fn run(&mut self) -> R<()> {
        self.run_with_landings(&[])
    }

    pub(super) fn run_with_landings(&mut self, landings: &[Block]) -> R<()> {
        let f = self.f;
        // No `zmm` register and no `EVEX` instruction without AVX512F. (One
        // walk answers both widths, and none is needed when both are allowed.)
        if !self.c.features.avx512f || !self.c.avx {
            let (v256, v512) = f.vector_widths();
            if v512 && !self.c.features.avx512f {
                return Err(CodegenError::Unsupported("512-bit vectors (v512) require the `avx512f` target feature on x86-64".into()));
            }
            if v256 && !self.c.avx {
                return Err(CodegenError::Unsupported("256-bit vectors (v256) require the `avx` target feature on x86-64".into()));
            }
        }
        let c = &mut *self.c;
        let nv = f.values.len();
        let ni = f.insts.len();
        let nb = f.blocks.len();
        c.vreg_of.clear();
        c.vreg_of.resize(nv, NONE);
        c.uses.clear();
        c.uses.resize(nv, 0);
        c.other_uses.clear();
        c.other_uses.resize(nv, 0);
        c.non_scale_uses.clear();
        c.non_scale_uses.resize(nv, 0);
        c.non_cond_uses.clear();
        c.non_cond_uses.resize(nv, 0);
        c.mask_uses.clear();
        c.mask_uses.resize(nv, 0);
        c.non_mask_uses.clear();
        c.non_mask_uses.resize(nv, 0);
        c.last_read.clear();
        c.last_read.resize(nv, (NONE, 0));
        c.last_read_block = NONE;
        c.fprop.clear();
        c.param_zext.clear();
        c.alias.clear();
        c.alias.resize(nv, NONE);
        c.fused.clear();
        c.fused.resize(ni, false);
        c.inst_block.clear();
        c.inst_block.resize(ni, NONE);
        c.inst_color.clear();
        c.inst_color.resize(ni, 0);
        c.slot_narrow_mask.clear();
        c.slot_narrow_mask.resize(f.slots.len(), 0);
        c.rotated_payloads.clear();
        c.rotate_truncated.reset(if c.features.bmi2 && !c.fast && f.opt_size == OptSize::None { nv } else { 0 });
        c.in_edges.clear();
        c.in_edges.resize(nb, 0);
        c.last_pred.clear();
        c.last_pred.resize(nb, Block::INVALID);
        c.mblock_of.clear();
        c.mblock_of.resize(nb, NONE);
        c.reachable.clear();
        c.reachable.resize(nb, false);
        c.hoist_to.clear();
        c.hoist_to.resize(ni, NONE);
        c.keep_sym_inst.clear();
        c.remat_keep_across_call.clear();
        for h in &mut c.hoisted {
            h.clear();
        }
        if c.hoisted.len() < nb {
            c.hoisted.resize_with(nb, Vec::new);
        }
        c.order.clear();
        c.emit_seq.clear();
        c.loop_of.clear();
        c.loop_parent.clear();
        c.loop_header.clear();
        c.loop_pgo.clear();
        c.pgo_entry_count = f.pgo_entry_count;
        c.opt_size = f.opt_size != forge_ir::OptSize::None;
        c.min_size = f.opt_size == forge_ir::OptSize::MinSize;
        c.skip_fetch_padding = c.opt_size || c.cold_padding.unwrap_or(false);
        c.pgo_block_counts.clear();
        if !f.pgo_block_counts.is_empty() {
            c.pgo_block_counts.extend_from_slice(&f.pgo_block_counts);
        }
        c.has_emit_order = !f.emit_order.is_empty();
        c.order_block.clear();
        c.insts.clear();
        c.mblocks.clear();
        c.params_pool.clear();
        c.args_pool.clear();
        c.jt_targets.clear();
        c.value_switches.clear();
        c.table_values.clear();
        c.call_infos.clear();
        c.asm.clear();
        c.asm_regs = PRegSet::EMPTY;
        c.call_locs.clear();
        c.cur_loc = 0;
        c.inst_locs.clear();
        c.vreg_class.clear();
        c.extra_slots.clear();
        c.outgoing_size = 0;
        c.outgoing_align = 16;
        c.has_calls = false;
        c.has_volatile = false;
        c.asm_stack = false;
        c.has_v256_call_ret = false;
        c.has_v512_call_ret = false;
        c.consts512.clear();
        c.consts256.clear();
        c.pshufb_mask = None;
        c.tail_call = None;
        c.invoke_call = None;
        c.sret = None;
        c.sret_slot = None;
        c.has_landings = !landings.is_empty();
        // Blocks are lowered before the entry parameters, so the slot of a
        // System V variadic definition is allocated up front.
        c.va_area = None;
        if f.sig.variadic_from.is_some()
            && !crate::abi::uses_win64(&f.sig, c.win64)
            && f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::VariadicStart))
        {
            c.extra_slots.push((crate::abi::VA_LIST_OFFSET as u32 + 24, 16));
            c.va_area = Some((f.slots.len() + c.extra_slots.len() - 1) as u32);
        }
        c.has_stack_addr = f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::StackAddr { .. } | InstData::VariadicStart))
            || f.sig.params.iter().any(|p| matches!(p.purpose, ArgPurpose::ByVal { .. }));
        c.aux.clear();
        c.aux_insts.clear();

        plan_const_roots(f, &mut c.const_root);

        let Some(entry) = f.entry_block() else { return Err(CodegenError::Invalid("function without blocks".into())) };
        // Reachability (DFS).
        c.stack.clear();
        // The CRT can enter a shared landing even when only calls in
        // nested handlers unwind to it. In that case no invoke in this
        // piece reaches it. Outlining has demoted its live-ins to slots.
        for &b in landings {
            c.stack.push(b);
            c.reachable[b.index()] = true;
        }
        c.stack.push(entry);
        c.reachable[entry.index()] = true;
        while let Some(b) = self.c.stack.pop() {
            let Some(t) = f.terminator(b) else { return Err(CodegenError::Invalid(format!("{b} has no terminator"))) };
            let plan = self.plan_value_switch(t);
            let c = &mut *self.c;
            let mut visit = |block: Block| {
                if !c.reachable[block.index()] {
                    c.reachable[block.index()] = true;
                    c.stack.push(block);
                }
            };
            if let Some(plan) = plan {
                plan.successors().for_each(&mut visit);
                c.value_switches.push(plan);
            } else {
                f.for_each_dest(t, |bc| visit(bc.block));
            }
        }
        let c = &mut *self.c;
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
        if !c.fast {
            rotate_loops(f, &mut c.order, &mut c.stack);
        }
        for (i, &b) in c.order.iter().enumerate() {
            c.mblock_of[b.index()] = i as u32;
        }
        c.num_mblock_ids = c.order.len() as u32;

        // Uses, colors, aliases, edges. A color is the run of instructions
        // between two writes to memory: a load may be read later in its own.
        // A pure intrinsic (`vpclmulqdq`, `vpmadd52luq`, ...) is a call
        // that reads and writes registers only.
        let decls = self.decls;
        let pure_call = |d: &InstData| match *d {
            InstData::Call { callee, .. } => decls
                .funcs
                .get(callee.index())
                .is_some_and(|decl| decl.linkage == Linkage::Import && crate::is_pure_x86_intrinsic(&decl.name)),
            _ => false,
        };
        let memop_chunk = u64::from(crate::emit::mem_copy_chunk(c.avx, c.ymm, c.zmm, c.min_size));
        let const_val = |v: Value| -> Option<u64> {
            let k = root_of(&c.const_root, v)?;
            let InstData::Iconst { imm, .. } = *f.value_inst_data(k)? else { return None };
            Some(imm as u64 & f.value_type(k).mask() & f.value_type(v).mask())
        };
        let mut has_i32x8_shl = false;
        for &b in &c.order {
            let mut color = 0u32;
            for &inst in f.block_insts(b) {
                c.inst_block[inst.index()] = b.0;
                let d = f.inst(inst);
                // Record stack-slot byte ranges written by narrower (<16B)
                // stores so `pair_copy` does not widen a reload spanning them
                // into a 16-byte `movups` (which triggers STLF stalls on Zen 4).
                match *d {
                    InstData::Store { value, addr, offset, .. } if f.value_type(value).bytes() < 16 => {
                        record_slot_narrow_store(
                            f,
                            &c.const_root,
                            &mut c.slot_narrow_mask,
                            addr,
                            offset,
                            f.value_type(value).bytes() as i32,
                        );
                    }
                    InstData::AtomicStore { value, addr, .. }
                    | InstData::AtomicRmw { value, addr, .. }
                    | InstData::AtomicCas { replacement: value, addr, .. }
                        if f.value_type(value).bytes() < 16 =>
                    {
                        record_slot_narrow_store(
                            f,
                            &c.const_root,
                            &mut c.slot_narrow_mask,
                            addr,
                            0,
                            f.value_type(value).bytes() as i32,
                        );
                    }
                    InstData::MemOp { kind, args: [dst, _, len] } => {
                        if let Some(n) = const_val(len) {
                            if n > 0 && n < 16 {
                                record_slot_narrow_store(f, &c.const_root, &mut c.slot_narrow_mask, dst, 0, n as i32);
                            } else if n >= 16
                                && matches!(kind, MemOpKind::Copy | MemOpKind::Move)
                                && matches!(n % 16, 1 | 2 | 4 | 8)
                            {
                                let rem = (n % 16) as i32;
                                if let Ok(tail_off) = i32::try_from(n - u64::from(rem as u32)) {
                                    record_slot_narrow_store(f, &c.const_root, &mut c.slot_narrow_mask, dst, tail_off, rem);
                                }
                            }
                        }
                    }
                    _ => {}
                }
                if matches!(d, InstData::VBinary { op: BinaryOp::Ishl, shape: VecShape::I32x8, .. }) {
                    has_i32x8_shl = true;
                }
                // A lifetime marker emits nothing: loads fold across it. A
                // sync barrier (an acquire/seqcst load, an atomic write or a
                // fence) starts a new epoch: loads must not fold across it.
                if (d.writes_memory() && !pure_call(d) && !matches!(d, InstData::Lifetime { .. }))
                    || matches!(d, InstData::Trap { .. })
                    || d.is_sync_barrier()
                {
                    color += 1;
                }
                c.inst_color[inst.index()] = color;
                let plan = matches!(d, InstData::Switch { .. })
                    .then(|| c.value_switches.iter().position(|p| p.inst == inst)).flatten();
                let count = |v| {
                    let v = f.resolve(v).index();
                    c.uses[v] += 1;
                    c.other_uses[v] += 1;
                };
                if let Some(k) = plan {
                    c.value_switches[k].args(f).for_each(count);
                } else {
                    f.for_each_arg(inst, count);
                }
                if let InstData::Load { addr, .. } | InstData::Store { addr, .. } = *d {
                    let a = f.resolve(addr);
                    if f.value_inst(a).is_some_and(|di| c.inst_block[di.index()] == b.0) {
                        c.other_uses[a.index()] -= 1;
                    }
                } else if let InstData::MemOp { kind, args: [dst, src, len] } = *d
                    && const_val(len).is_some_and(|n| {
                        memop_uses_amode(kind, n, memop_chunk, c.min_size, f.blocks[b.index()].cold || c.opt_size)
                    })
                {
                    for addr in [dst, src] {
                        let a = f.resolve(addr);
                        if f.value_inst(a).is_some_and(|di| {
                            c.inst_block[di.index()] == b.0
                                && matches!(f.inst(di), InstData::Binary { op: BinaryOp::Iadd, .. })
                        }) {
                            c.other_uses[a.index()] -= 1;
                        }
                    }
                }
                if let InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } = *d
                    && f.value_type(f.first_result(inst)) == Type::I64
                {
                    let (rx, ry) = (f.resolve(x), f.resolve(y));
                    // A wide constant that cannot be encoded as a signed
                    // disp32 is a register base too. All users of a power-of-two
                    // scaled index can fold the scale in LEA or a memory SIB,
                    // including users in different blocks. Keep ordinary small
                    // add-immediates and odd-scale multiplication unchanged.
                    if rx != ry {
                        for (v, other) in [(rx, ry), (ry, rx)] {
                            if const_val(other).is_some_and(|k| i32::try_from(k as i64).is_err())
                                && is_pow2_scale_def(f, v)
                            {
                                c.non_scale_uses[v.index()] += 1;
                            }
                        }
                    }
                    if rx != ry && root_of(&c.const_root, rx).is_none() && root_of(&c.const_root, ry).is_none() {
                        let sx = is_pow2_scale_def(f, rx) || odd_shift_scale_def(f, rx).is_some();
                        let sy = is_pow2_scale_def(f, ry) || odd_shift_scale_def(f, ry).is_some();
                        if !(sx && sy) {
                            for (v, other) in [(rx, ry), (ry, rx)] {
                                let ok = is_pow2_scale_def(f, v)
                                    || (odd_shift_scale_def(f, v).is_some()
                                        && f.value_inst(v).is_some_and(|di| c.inst_block[di.index()] == b.0)
                                        && !matches!(
                                            f.value_inst_data(other),
                                            Some(
                                                InstData::Unary { op: UnaryOp::Uext, .. }
                                                    | InstData::Icmp { .. }
                                                    | InstData::Overflow { .. }
                                                    | InstData::Select { .. }
                                            )
                                        ));
                                if ok {
                                    c.non_scale_uses[v.index()] += 1;
                                }
                            }
                        }
                    }
                }
                // A select that is a float min or max does not read its
                // condition (see `select_min_max`).
                let min_max = matches!(*d, InstData::Select { cond, args: [a, b] } if select_min_max(f, cond, a, b).is_some());
                let fcmp_zero = if min_max {
                    None
                } else if let InstData::Select { cond, args: [a, b] } = *d {
                    select_fcmp_zero(f, cond, a, b)
                } else {
                    None
                };
                if (min_max || fcmp_zero.is_some()) && let InstData::Select { cond, .. } = *d {
                    let cv = f.resolve(cond).index();
                    c.uses[cv] -= 1;
                    c.other_uses[cv] -= 1;
                }
                if let Some((lhs, rhs, _, _, zv)) = fcmp_zero {
                    let zi = zv.index();
                    c.uses[zi] -= 1;
                    c.other_uses[zi] -= 1;
                    c.uses[lhs.index()] += 1;
                    c.other_uses[lhs.index()] += 1;
                    c.uses[rhs.index()] += 1;
                    c.other_uses[rhs.index()] += 1;
                }
                if !min_max && fcmp_zero.is_none() && let InstData::Select { cond, .. } | InstData::Brif { cond, .. } = *d {
                    let cv = f.resolve(cond);
                    if f.value_inst(cv).is_some_and(|di| c.inst_block[di.index()] == b.0) {
                        c.non_cond_uses[cv.index()] += 1;
                    }
                }
                if let InstData::Binary { op: BinaryOp::Band, args: [x, y] } = *d
                    && f.value_type(f.first_result(inst)) == Type::I64
                    && let (Some(k), None) | (None, Some(k)) = (root_of(&c.const_root, x), root_of(&c.const_root, y))
                {
                    c.mask_uses[k.index()] += 1;
                }
                if let InstData::Unary { op: UnaryOp::Trunc | UnaryOp::NonNull, arg, .. } = *d {
                    let r = f.first_result(inst);
                    c.alias[r.index()] = f.resolve(arg).0;
                }
                let edge = |block: Block| {
                    c.in_edges[block.index()] += 1;
                    c.last_pred[block.index()] = b;
                };
                if let Some(k) = plan {
                    c.value_switches[k].successors().for_each(edge);
                } else {
                    let mut edge = edge;
                    f.for_each_dest(inst, |bc| edge(bc.block));
                }
            }
        }
        // A register alias of a constant is one use of it; the alias's own
        // uses are the constant's.
        c.non_mask_uses.copy_from_slice(&c.uses);
        for (a, &p) in c.alias.iter().enumerate() {
            if p != NONE && let Some(k) = root_of(&c.const_root, Value(p)) {
                let nm = &mut c.non_mask_uses[k.index()];
                *nm = (*nm + c.uses[a]).saturating_sub(1);
            }
        }
        for (nm, &m) in c.non_mask_uses.iter_mut().zip(&c.mask_uses) {
            *nm = nm.saturating_sub(m);
        }
        for (nc, &u) in c.non_cond_uses.iter_mut().zip(&c.uses) {
            *nc = u.saturating_sub(*nc);
        }
        for (ns, &u) in c.non_scale_uses.iter_mut().zip(&c.uses) {
            *ns = u.saturating_sub(*ns);
        }
        // Multi-use narrow integer loads already zero-extend to 64 bits via
        // `movzbl`/`movzwl`/`movl` and cannot fuse into a single `uext`.
        // Alias their `uext` directly to the load's vreg to avoid a copy.
        // Integer lane extracts also define the entire GPR (PEXTRB/W/D
        // or MOVD), and can always share the register with a zero extension.
        //
        // Wave 21.3: On x86-64, every `UnaryOp::Uext` of a narrow integer
        // (`i8`/`i16`/`i32` -> `i16`/`i32`/`i64`) writes a 32-bit GPR and
        // architecturally zero-extends all 64 bits (`movzbl`/`movzwl`/`movl`).
        // Deduplicate same-block multi-width `Uext`s of the same source value
        // (e.g., `uext.i64 x` followed by `uext.i32 x` in `inflate`) by aliasing
        // the later `Uext` to the first and transferring its use counts so the
        // first `Uext` is never fused away. Verified in
        // `wave21_fsched_promote_uext_spill.lean` §3 (T13–T19).
        let mut seen_uext: smallvec::SmallVec<[(Value, Value); 8]> = smallvec::SmallVec::new();
        for &b in &f.layout {
            seen_uext.clear();
            for &inst in f.block_insts(b) {
                if c.features.bmi2 && !c.fast && !c.opt_size
                    && let InstData::Unary { op: UnaryOp::Trunc, ty, arg } = *f.inst(inst)
                    && ty.is_int()
                    && let Some(InstData::Binary { op: BinaryOp::Ushr, args: [raw, amt] }) = f.value_inst_data(arg)
                    && c.uses[f.resolve(*raw).index()] > 1
                    && matches!(f.value_type(*raw), Type::I32 | Type::I64)
                    && let Some(n) = const_val(*amt)
                    && n > 0 && n % 8 == 0 && n < u64::from(f.value_type(*raw).bits())
                    && n + u64::from(ty.bits()) <= u64::from(f.value_type(*raw).bits())
                {
                    c.rotate_truncated.insert(f.resolve(arg).index());
                }
                if let InstData::Unary { op: UnaryOp::Uext, arg, .. } = *f.inst(inst) {
                    let ra = f.resolve(arg);
                    let r = f.first_result(inst);
                    if (c.uses[ra.index()] > 1
                        && matches!(f.value_inst_data(ra), Some(InstData::Load { ty, .. }) if ty.is_int() && ty.bits() <= 32))
                        || (f.value_type(ra).is_int()
                            && f.value_type(ra).bits() <= 32
                            && matches!(f.value_inst_data(ra), Some(InstData::ExtractLane { .. })))
                    {
                        if c.alias[r.index()] == NONE {
                            c.alias[r.index()] = ra.0;
                        }
                        continue;
                    }
                    let src_ty = f.value_type(ra);
                    let dst_ty = f.value_type(r);
                    if c.uses[r.index()] == 0
                        || !src_ty.is_int()
                        || src_ty.bits() > 32
                        || !dst_ty.is_int()
                        || dst_ty.bits() > 64
                        || root_of(&c.const_root, ra).is_some()
                    {
                        continue;
                    }
                    if let Some(&(_, first_r)) = seen_uext.iter().find(|&&(k, _)| k == ra) {
                        if c.alias[r.index()] == NONE && first_r != r {
                            c.alias[r.index()] = first_r.0;
                            c.uses[first_r.index()] = c.uses[first_r.index()].saturating_add(c.uses[r.index()]);
                            c.non_cond_uses[first_r.index()] =
                                c.non_cond_uses[first_r.index()].saturating_add(c.non_cond_uses[r.index()]);
                            c.non_mask_uses[first_r.index()] =
                                c.non_mask_uses[first_r.index()].saturating_add(c.non_mask_uses[r.index()]);
                            c.non_scale_uses[first_r.index()] =
                                c.non_scale_uses[first_r.index()].saturating_add(c.non_scale_uses[r.index()]);
                        }
                    } else {
                        seen_uext.push((ra, r));
                    }
                }
            }
        }
        // A candidate may have additional users (including block arguments).
        // Inspect the original IR, not the lowering-adjusted use counts, so
        // no full-width use or too-wide truncation can see rotated-in bits.
        if !c.rotate_truncated.is_empty() {
            for (_, inst) in f.layout_insts() {
                let narrow = match *f.inst(inst) {
                    InstData::Unary { op: UnaryOp::Trunc, ty, arg } if ty.is_int() => {
                        let v = f.resolve(arg);
                        if c.rotate_truncated.contains(v.index())
                            && let Some(InstData::Binary { args: [raw, amt], .. }) = f.value_inst_data(v)
                            && const_val(*amt).is_some_and(|n| n + u64::from(ty.bits()) <= u64::from(f.value_type(*raw).bits()))
                        {
                            Some(v)
                        } else { None }
                    }
                    _ => None,
                };
                f.for_each_arg(inst, |arg| {
                    let v = f.resolve(arg);
                    if Some(v) != narrow && c.rotate_truncated.contains(v.index()) {
                        c.rotate_truncated.remove(v.index());
                    }
                });
            }
        }
        for v in &f.values {
            if v.ty == Type::I128 {
                return unsupported("i128 values must be legalized before instruction selection");
            }
        }
        if let Some(k) = f.sig.params.iter().position(|p| p.purpose == ArgPurpose::StructReturn) {
            let pi: usize = f.sig.params[..k].iter().map(|p| if p.ty == Type::I128 { 2 } else { 1 }).sum();
            let r = match f.block_params(entry).get(pi).copied() {
                Some(p) => self.vreg(p),
                None => self.new_int(),
            };
            self.c.sret = Some(r);
            if self.c.has_landings {
                self.c.sret_slot = Some(self.scratch_slot(8, 8));
            }
        }
        if !self.c.fast {
            self.compute_fprop(entry);
            self.compute_param_zext(entry);

            let has_loop = self.c.order.iter().any(|&b| {
                let p = self.c.mblock_of[b.index()];
                f.successors(b).iter().any(|s| self.c.mblock_of[s.index()] <= p)
            });
            if has_loop {
                let cfg = forge_ir::analysis::Cfg::compute(f);
                let dt = forge_ir::analysis::DomTree::compute(f, &cfg);
                let li = forge_ir::analysis::LoopInfo::compute(f, &cfg, &dt);
                self.c.loop_of.extend(li.block_loop.iter().map(|l| l.unwrap_or(NONE)));
                self.c.loop_parent.extend(li.loops.iter().map(|l| l.parent.unwrap_or(NONE)));
                self.c.loop_header.extend(li.loops.iter().map(|l| l.header.index() as u32));
                if !f.pgo_block_counts.is_empty() {
                    self.c.loop_pgo.extend(li.loops.iter().map(|l| f.pgo_block_counts.get(l.header.index()).copied().unwrap_or(0)));
                }
                if !self.c.has_landings {
                    self.plan_constant_hoisting(&cfg, &dt, &li);
                }
                self.keep_looped_masks(&li);
            } else if self.c.has_emit_order {
                self.c.loop_of.resize(f.blocks.len(), NONE);
            }
        } else if self.c.has_emit_order {
            self.c.loop_of.resize(f.blocks.len(), NONE);
        }

        let pre_scan_mask = !self.c.fast && !self.c.has_landings && self.c.avx2 && has_i32x8_shl;
        if pre_scan_mask {
            let mut found = false;
            'scan: for idx in 0..self.c.order.len() {
                let b = self.c.order[idx];
                for &i in self.f.block_insts(b) {
                    if matches!(
                        self.f.inst(i),
                        InstData::VBinary { op: BinaryOp::Ishl, shape: VecShape::I32x8, .. }
                    ) && self.matches_duplicated_u16_shift_256(i)
                    {
                        found = true;
                        break 'scan;
                    }
                }
            }
            if found {
                let mask = self.new_vec();
                self.c.pshufb_mask = Some(mask);
            }
        }

        for k in 0..self.c.order.len() {
            let b = self.c.order[k];
            self.lower_block(b, b == entry)?;
        }
        if !self.c.fast {
            sink_edge_insts(self.c);
        }
        self.plan_emission(entry);
        Ok(())
    }

    /// Emission order: the function's preferred block order when it has one
    /// (blocks it misses keep their place at the end); each block's
    /// auxiliary blocks stay right after it, except loop-exit edge blocks,
    /// which go to the end.
    fn plan_emission(&mut self, entry: Block) {
        let f = self.f;
        let c = &mut *self.c;
        c.emit_seq.clear();
        c.order_block.extend(c.order.iter().map(|b| b.index() as u32));
        if f.emit_order.is_empty() {
            c.emit_seq.extend(0..c.mblocks.len() as u32);
            return;
        }
        let norder = c.order.len() as u32;
        let mut seen = vec![false; f.blocks.len()];
        let mut ord: Vec<Block> = Vec::with_capacity(c.order.len());
        for &b in f.emit_order.iter().chain(c.order.iter()) {
            if b.index() < seen.len() && !seen[b.index()] && c.mblock_of[b.index()] != NONE {
                seen[b.index()] = true;
                ord.push(b);
            }
        }
        if let Some(k) = ord.iter().position(|&b| b == entry)
            && k != 0
        {
            ord.remove(k);
            ord.insert(0, entry);
        }
        let mut first = vec![NONE; norder as usize];
        for (li, mb) in c.mblocks.iter().enumerate() {
            if mb.id < norder {
                first[mb.id as usize] = li as u32;
            }
        }
        let mut epos = vec![u32::MAX; norder as usize];
        for (k, &b) in ord.iter().enumerate() {
            epos[c.mblock_of[b.index()] as usize] = k as u32;
        }
        let mut deferred: Vec<u32> = Vec::new();
        let exits = |b: Block, t: Block| {
            let l = c.loop_of.get(b.index()).copied().unwrap_or(NONE);
            if l == NONE {
                return false;
            }
            let mut tl = c.loop_of.get(t.index()).copied().unwrap_or(NONE);
            while tl != NONE {
                if tl == l {
                    return false;
                }
                tl = c.loop_parent.get(tl as usize).copied().unwrap_or(NONE);
            }
            true
        };
        for (k, &b) in ord.iter().enumerate() {
            let li = first[c.mblock_of[b.index()] as usize];
            if li == NONE {
                continue;
            }
            c.emit_seq.push(li);
            let mut j = li as usize + 1;
            while j < c.mblocks.len() && c.mblocks[j].id >= norder {
                let mb = &c.mblocks[j];
                let far_forward = mb.end > mb.start
                    && matches!(c.insts[mb.end as usize - 1], MInst::Jump { target } if target < norder && epos[target as usize] != u32::MAX && epos[target as usize] != k as u32 + 1 && exits(b, c.order[target as usize]));
                if far_forward && !f.blocks[b.index()].cold {
                    deferred.push(j as u32);
                } else {
                    c.emit_seq.push(j as u32);
                }
                j += 1;
            }
        }
        c.emit_seq.extend(deferred);
        debug_assert_eq!(c.emit_seq.len(), c.mblocks.len());
    }

    /// A low mask used by a `band` in a deeper loop than where the mask is
    /// materialized (its block, or the preheader it is hoisted to) keeps its
    /// constant for every use: two shifts in the loop would lengthen the
    /// chain through the masked value, and the outer uses' rewrite would not
    /// remove the constant's load (the low-mask `band` of lower/ops.rs).
    fn keep_looped_masks(&mut self, li: &forge_ir::analysis::LoopInfo) {
        let f = self.f;
        let depth_of = |b: u32| if (b as usize) < li.block_loop.len() { li.loop_depth(Block::new(b as usize)) } else { 0 };
        for &b in &self.c.order {
            let bd = depth_of(b.0);
            if bd == 0 {
                continue;
            }
            for &inst in f.block_insts(b) {
                let InstData::Binary { op: BinaryOp::Band, args: [x, y] } = *f.inst(inst) else { continue };
                if f.value_type(f.first_result(inst)) != Type::I64 {
                    continue;
                }
                // The constant itself, not a `nonnull` / `trunc` alias of it: the alias is its register.
                let ((Some(k), None) | (None, Some(k))) = (self.const_root(x), self.const_root(y)) else { continue };
                let Some(d) = f.value_inst(k) else { continue };
                let at = if self.c.hoist_to[d.index()] != NONE { self.c.hoist_to[d.index()] } else { self.c.inst_block[d.index()] };
                if bd > depth_of(at) {
                    self.c.non_mask_uses[k.index()] += 1;
                }
            }
        }
    }

    /// Loop-invariant constant hoisting (forge-opt leaves constants in
    /// place): every constant defined inside a loop is materialized at the
    /// end of the preheader of the outermost enclosing loop without calls.
    /// Loop-invariant `SymbolAddr` values (e.g. lookup tables) are also
    /// hoisted out of small/medium loops (up to `MAX_HOISTED_SYMS` per loop)
    /// when the loop is call-free or the defining/using block lies on a
    /// call-free fast cycle through the loop header. Under register pressure
    /// the allocator rematerializes them instead of spilling.
    fn plan_constant_hoisting(
        &mut self,
        cfg: &forge_ir::analysis::Cfg,
        dt: &forge_ir::analysis::DomTree,
        li: &forge_ir::analysis::LoopInfo,
    ) {
        const MAX_HOISTED_SYMS: u8 = 2;
        const MAX_SYM_LOOP_BLOCKS: usize = 16;
        const MAX_SYM_LOOP_INSTS: usize = 64;

        let f = self.f;
        if li.loops.is_empty() {
            return;
        }
        let block_has_call: Vec<bool> = f
            .blocks
            .iter()
            .map(|blk| {
                !blk.cold
                    && blk.insts.iter().any(|&i| match f.inst(i) {
                        InstData::Call { .. } | InstData::CallIndirect { .. } | InstData::Invoke { .. } => true,
                        InstData::MemOp { args, .. } => {
                            f.value_inst_data(args[2]).is_none_or(|d| !matches!(d, InstData::Iconst { .. }))
                        }
                        _ => false,
                    })
            })
            .collect();
        let has_call: Vec<bool> = li
            .loops
            .iter()
            .map(|lp| lp.blocks.iter().any(|&b| block_has_call[b.index()]))
            .collect();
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
        // For loops that contain a call on a side branch, identify blocks on a
        // call-free cycle through the loop header (e.g. a byte-scan fast path
        // that only calls out on a match/escape).
        let mut on_call_free_cycle = vec![false; f.blocks.len()];
        if !self.c.opt_size {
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
                // Forward reachability from `h` avoiding calls/cold blocks.
                fwd[h.index()] = true;
                work.push(h);
                while let Some(u) = work.pop() {
                    for &s in cfg.succs(u) {
                        let si = s.index();
                        if in_lp[si] && !fwd[si] && !f.blocks[si].cold && !block_has_call[si] {
                            fwd[si] = true;
                            work.push(s);
                        }
                    }
                }
                // Backward reachability to `h` from in-loop preds avoiding calls/cold blocks.
                for &p in cfg.preds(h) {
                    let pi = p.index();
                    if in_lp[pi] && !bwd[pi] && !f.blocks[pi].cold && !block_has_call[pi] {
                        bwd[pi] = true;
                        work.push(p);
                    }
                }
                while let Some(u) = work.pop() {
                    for &p in cfg.preds(u) {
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

        let mut hoisted_syms = vec![0u8; li.loops.len()];
        for &b in &self.c.order {
            let Some(l0) = li.block_loop[b.index()] else { continue };
            let call_free_pre = if has_call[l0 as usize] {
                None
            } else {
                let mut l = l0;
                while let Some(p) = li.loops[l as usize].parent {
                    if has_call[p as usize] {
                        break;
                    }
                    l = p;
                }
                dt.idom(li.loops[l as usize].header).filter(|pre| self.c.reachable[pre.index()])
            };
            let sym_pre = if let Some(pre) = call_free_pre {
                loop_small_enough[l0 as usize].then_some((pre, false))
            } else if on_call_free_cycle[b.index()] {
                dt.idom(li.loops[l0 as usize].header)
                    .filter(|pre| self.c.reachable[pre.index()])
                    .map(|pre| (pre, true))
            } else {
                None
            };
            let b_cold = f.blocks[b.index()].cold;
            for &inst in f.block_insts(b) {
                if let InstData::SymbolAddr { sym, .. } = *f.inst(inst) {
                    // Skip GOT-indirect symbols: GOT loads cannot be
                    // rematerialized on x86-64 and would spill under pressure.
                    if !b_cold
                        && let Some((pre, across_call)) = sym_pre
                        && hoisted_syms[l0 as usize] < MAX_HOISTED_SYMS
                        && matches!(self.symbol_target(sym), Ok((_, false)))
                    {
                        let r = f.first_result(inst);
                        if self.c.other_uses[r.index()] > 0 {
                            self.c.hoist_to[inst.index()] = pre.0;
                            self.c.hoisted[pre.index()].push(inst);
                            hoisted_syms[l0 as usize] += 1;
                            if across_call {
                                if self.c.keep_sym_inst.is_empty() {
                                    self.c.keep_sym_inst.resize(f.insts.len(), false);
                                }
                                self.c.keep_sym_inst[inst.index()] = true;
                            }
                        }
                    }
                    continue;
                }
                let Some(pre) = call_free_pre else { continue };
                // Only constants that cost a register anyway: floats and
                // vectors (integer constants fold into immediates), such as
                // a `splat` of an integer constant, the vector constant of
                // 256 and 512 bits (lowered without its argument).
                let constant = match *f.inst(inst) {
                    InstData::Fconst { .. } | InstData::Vconst { .. } => true,
                    InstData::Iconst { ty: Type::I64, imm } => {
                        let u = imm as u64;
                        u > u32::MAX as u64 && imm != (imm as i32 as i64)
                    }
                    InstData::Splat { shape, arg } => shape.lane_ty().is_int() && self.iconst(arg).is_some(),
                    _ => false,
                };
                if constant {
                    self.c.hoist_to[inst.index()] = pre.0;
                    self.c.hoisted[pre.index()].push(inst);
                }
            }
        }
    }

    #[inline]
    fn is_hoisted(&self, v: Value) -> bool {
        self.f.value_inst(v).is_some_and(|d| self.c.hoist_to[d.index()] != NONE)
    }

    #[inline]
    pub(super) fn fprop(&self, v: Value) -> u8 {
        self.c.fprop.get(self.f.resolve(v).index()).copied().unwrap_or(0)
    }

    /// Forward dataflow for float value properties (known non-NaN, sign/zero
    /// exclusions) used to lower exact single-instruction `minss`/`maxss`/
    /// `minsd`/`maxsd` and enable commutative `add`/`mul` operand reuse.
    fn compute_fprop(&mut self, entry: Block) {
        let f = self.f;
        let has_fbin = self.c.order.iter().any(|&b| {
            f.block_insts(b).iter().any(|&i| {
                matches!(
                    *f.inst(i),
                    InstData::Binary { op: BinaryOp::Fmin | BinaryOp::Fmax | BinaryOp::Fadd | BinaryOp::Fmul, .. }
                )
            })
        });
        if !has_fbin {
            return;
        }
        let fprop = &mut self.c.fprop;
        fprop.resize(f.values.len(), 0);
        let mut has_fparam = false;
        for &b in &self.c.order {
            if b != entry {
                for &p in f.block_params(b) {
                    if f.value_type(p).is_float() {
                        fprop[p.index()] = F_ALL;
                        has_fparam = true;
                    }
                }
            }
        }
        let max_iters = if has_fparam { 16 } else { 1 };
        let mut converged = false;
        for _ in 0..max_iters {
            let mut changed = false;
            for &b in &self.c.order {
                for &i in f.block_insts(b) {
                    if f.num_results(i) == 0 {
                        continue;
                    }
                    let r = f.first_result(i);
                    let rty = f.value_type(r);
                    if !rty.is_float() {
                        continue;
                    }
                    let p = match *f.inst(i) {
                        InstData::Fconst { bits, .. } => {
                            let (is_nan, is_neg_zero, is_pos_zero, sign) = match rty {
                                Type::F64 => {
                                    let exp = (bits >> 52) & 0x7ff;
                                    let frac = bits & ((1u64 << 52) - 1);
                                    (exp == 0x7ff && frac != 0, bits == 0x8000_0000_0000_0000, bits == 0, (bits >> 63) != 0)
                                }
                                Type::F32 => {
                                    let u = bits as u32;
                                    let exp = (u >> 23) & 0xff;
                                    let frac = u & 0x007f_ffff;
                                    (exp == 0xff && frac != 0, u == 0x8000_0000, u == 0, (u >> 31) != 0)
                                }
                                Type::F16 => {
                                    let u = bits as u16;
                                    let exp = (u >> 10) & 0x1f;
                                    let frac = u & 0x03ff;
                                    (exp == 0x1f && frac != 0, u == 0x8000, u == 0, (u >> 15) != 0)
                                }
                                _ => (true, true, true, false),
                            };
                            if is_nan {
                                0
                            } else {
                                let mut m = F_NON_NAN;
                                if !is_neg_zero { m |= F_NOT_NEG_ZERO; }
                                if !is_pos_zero { m |= F_NOT_POS_ZERO; }
                                if !sign { m |= F_NON_NEG; } else { m |= F_NON_POS; }
                                m
                            }
                        }
                        InstData::Unary { op: UnaryOp::SToF, .. } => F_NON_NAN | F_NOT_NEG_ZERO,
                        InstData::Unary { op: UnaryOp::UToF, .. } => F_NON_NAN | F_NOT_NEG_ZERO | F_NON_NEG,
                        InstData::Unary { op: UnaryOp::Fabs, arg, .. } => {
                            let pa = fprop[f.resolve(arg).index()];
                            let mut m = F_NOT_NEG_ZERO;
                            if pa & F_NON_NAN != 0 {
                                m |= F_NON_NAN | F_NON_NEG;
                            }
                            if pa & (F_NOT_NEG_ZERO | F_NOT_POS_ZERO) == (F_NOT_NEG_ZERO | F_NOT_POS_ZERO) {
                                m |= F_NOT_POS_ZERO;
                            }
                            m
                        }
                        InstData::Unary { op: UnaryOp::Fneg, arg, .. } => {
                            let pa = fprop[f.resolve(arg).index()];
                            let mut m = pa & F_NON_NAN;
                            if pa & F_NOT_NEG_ZERO != 0 { m |= F_NOT_POS_ZERO; }
                            if pa & F_NOT_POS_ZERO != 0 { m |= F_NOT_NEG_ZERO; }
                            if pa & F_NON_NEG != 0 { m |= F_NON_POS; }
                            if pa & F_NON_POS != 0 { m |= F_NON_NEG; }
                            m
                        }
                        InstData::Unary { op: UnaryOp::FPromote, arg, .. } => fprop[f.resolve(arg).index()],
                        InstData::Unary { op: UnaryOp::FDemote | UnaryOp::Floor | UnaryOp::Ceil | UnaryOp::FTrunc | UnaryOp::Nearest, arg, .. } => {
                            let pa = fprop[f.resolve(arg).index()];
                            let mut m = pa & (F_NON_NAN | F_NON_NEG | F_NON_POS);
                            if m & F_NON_NEG != 0 { m |= F_NOT_NEG_ZERO; }
                            if m & F_NON_POS != 0 { m |= F_NOT_POS_ZERO; }
                            m
                        }
                        InstData::Binary { op: BinaryOp::Fmax, args: [a, b] } => {
                            let pa = fprop[f.resolve(a).index()];
                            let pb = fprop[f.resolve(b).index()];
                            let non_nan = (pa | pb) & F_NON_NAN;
                            let non_neg = (pa | pb) & F_NON_NEG;
                            let non_pos = pa & pb & F_NON_POS;
                            let not_neg_zero = (pa & pb & F_NOT_NEG_ZERO) | if non_neg != 0 { F_NOT_NEG_ZERO } else { 0 };
                            let not_pos_zero = pa & pb & F_NOT_POS_ZERO;
                            non_nan | non_neg | non_pos | not_neg_zero | not_pos_zero
                        }
                        InstData::Binary { op: BinaryOp::Fmin, args: [a, b] } => {
                            let pa = fprop[f.resolve(a).index()];
                            let pb = fprop[f.resolve(b).index()];
                            let non_nan = (pa | pb) & F_NON_NAN;
                            let non_pos = (pa | pb) & F_NON_POS;
                            let non_neg = pa & pb & F_NON_NEG;
                            let not_pos_zero = (pa & pb & F_NOT_POS_ZERO) | if non_pos != 0 { F_NOT_POS_ZERO } else { 0 };
                            let not_neg_zero = pa & pb & F_NOT_NEG_ZERO;
                            non_nan | non_neg | non_pos | not_neg_zero | not_pos_zero
                        }
                        InstData::Binary { op: BinaryOp::Fadd, args: [a, b] } => {
                            let pa = fprop[f.resolve(a).index()];
                            let pb = fprop[f.resolve(b).index()];
                            let mut m = 0;
                            if (pa & pb & F_NON_NEG) != 0 {
                                m |= F_NON_NAN | F_NON_NEG | F_NOT_NEG_ZERO;
                            }
                            if (pa & pb & F_NON_POS) != 0 {
                                m |= F_NON_NAN | F_NON_POS | F_NOT_POS_ZERO;
                            }
                            m
                        }
                        InstData::Select { args: [a, b], .. } => fprop[f.resolve(a).index()] & fprop[f.resolve(b).index()],
                        _ => 0,
                    };
                    if fprop[r.index()] != p {
                        fprop[r.index()] = p;
                        changed = true;
                    }
                }
            }
            // Every edge of the function, not only those of the lowered
            // blocks: a value switch bypasses its arms and hands their
            // shared arguments straight to the join block.
            if has_fparam {
                for &b in &f.layout {
                    let Some(t) = f.terminator(b) else { continue };
                    f.for_each_dest(t, |bc| {
                        let params = f.block_params(bc.block);
                        let args = f.list(bc.args);
                        for (&par, &arg) in params.iter().zip(args) {
                            if f.value_type(par).is_float() {
                                let np = fprop[par.index()] & fprop[f.resolve(arg).index()];
                                if np != fprop[par.index()] {
                                    fprop[par.index()] = np;
                                    changed = true;
                                }
                            }
                        }
                    });
                }
            }
            if !changed {
                converged = true;
                break;
            }
        }
        if has_fparam && !converged {
            fprop.fill(0);
        }
    }

    /// Propagates [`Self::known_zext`] through non-entry narrow integer block
    /// parameters via an optimistic fixpoint: a parameter is known zero-extended
    /// when every incoming block argument is known zero-extended.
    fn compute_param_zext(&mut self, entry: Block) {
        let f = self.f;
        let mut has_param = false;
        for &b in &self.c.order {
            if b != entry && self.c.in_edges[b.index()] > 0 {
                for &p in f.block_params(b) {
                    let ty = f.value_type(p);
                    if ty.is_int() && ty.bits() <= 32 {
                        has_param = true;
                        break;
                    }
                }
                if has_param {
                    break;
                }
            }
        }
        if !has_param {
            return;
        }
        self.c.param_zext.resize(f.values.len(), false);
        for &b in &self.c.order {
            if b != entry && self.c.in_edges[b.index()] > 0 {
                for &p in f.block_params(b) {
                    let ty = f.value_type(p);
                    if ty.is_int() && ty.bits() <= 32 {
                        self.c.param_zext[p.index()] = true;
                    }
                }
            }
        }
        // Value switches bypass their IR arms and may fill narrow (`i8`/`i16`)
        // join parameters with a sign-extending table load (e.g. `LoadOp::S8L`),
        // leaving bits above the parameter type set. Clear them before the
        // fixpoint so downstream parameters also inherit `false`.
        for vs in &self.c.value_switches {
            for par in vs.narrow_table_join_params(f) {
                self.c.param_zext[par.index()] = false;
            }
        }
        let mut converged = false;
        for _ in 0..16 {
            let mut changed = false;
            // Iterate `f.layout` (not `self.c.order`) so value switches whose
            // arms bypass directly to a join block still check all incoming args.
            for &b in &f.layout {
                let Some(t) = f.terminator(b) else { continue };
                f.for_each_dest(t, |bc| {
                    let params = f.block_params(bc.block);
                    let args = f.list(bc.args);
                    for (&par, &arg) in params.iter().zip(args) {
                        if self.c.param_zext[par.index()] && !self.known_zext(arg) {
                            self.c.param_zext[par.index()] = false;
                            changed = true;
                        }
                    }
                });
            }
            if !changed {
                converged = true;
                break;
            }
        }
        if !converged {
            self.c.param_zext.fill(false);
        }
    }

    // ------------------------------------------------------------ helpers

    #[inline]
    fn emit(&mut self, i: MInst) {
        self.c.cur.push(i);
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
    fn new_float(&mut self) -> Reg {
        self.new_vreg(RegClass::Float)
    }
    #[inline]
    fn new_vec(&mut self) -> Reg {
        self.new_vreg(RegClass::Vector)
    }

    pub(super) fn promote_f16(&mut self, rn: Reg) -> Reg {
        let rd = self.new_float();
        self.emit(MInst::F16Cvt { kind: F16CvtKind::HToS, rd, rn });
        rd
    }

    /// A scratch stack slot of the lowering; returns its slot number.
    fn scratch_slot(&mut self, size: u32, align: u32) -> u32 {
        self.c.extra_slots.push((size, align));
        (self.f.slots.len() + self.c.extra_slots.len() - 1) as u32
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

    /// Integer constant value of `v` (bit pattern masked to its type). On
    /// the way from its `iconst`, `trunc` narrows and `nonnull` keeps the
    /// type, so the type of `v` is the narrowest of the chain.
    fn iconst(&self, v: Value) -> Option<u64> {
        let k = self.const_root(v)?;
        let InstData::Iconst { imm, .. } = *self.f.value_inst_data(k)? else { return None };
        Some(imm as u64 & self.ty(k).mask() & self.ty(v).mask())
    }

    /// The `iconst` that `v` is through value and register aliases (`plan_const_roots`).
    #[inline]
    fn const_root(&self, v: Value) -> Option<Value> {
        root_of(&self.c.const_root, v)
    }

    /// Scalar `f32`/`f64` constant bit pattern and byte width (4 or 8).
    fn fconst_bits(&self, v: Value) -> Option<(u64, u8)> {
        let v = self.f.resolve(v);
        match *self.f.value_inst_data(v)? {
            InstData::Fconst { ty: Type::F32, bits } => Some((bits & 0xffff_ffff, 4)),
            InstData::Fconst { ty: Type::F64, bits } => Some((bits, 8)),
            _ => None,
        }
    }

    /// True when scalar float value `v` is guaranteed not to be NaN (so SSE
    /// `add`/`mul` with `v` produces bit-for-bit identical results in either
    /// operand order, including `-0.0`, `±Inf`, subnormals, and quieted
    /// single-NaN payloads).
    fn is_known_non_nan_scalar(&self, v: Value) -> bool {
        let v = self.f.resolve(v);
        let Some(data) = self.f.value_inst_data(v) else { return false };
        match *data {
            InstData::Fconst { ty: Type::F16, bits } => (bits & 0x7fff) <= 0x7c00,
            InstData::Fconst { ty: Type::F32, bits } => !f32::from_bits(bits as u32).is_nan(),
            InstData::Fconst { ty: Type::F64, bits } => !f64::from_bits(bits).is_nan(),
            InstData::Unary { op: UnaryOp::SToF | UnaryOp::UToF, .. } => true,
            _ => false,
        }
    }

    /// True when every lane of float vector `v` is guaranteed not to be NaN.
    fn is_known_non_nan_vec(&self, v: Value, shape: VecShape) -> bool {
        let v = self.f.resolve(v);
        let Some(data) = self.f.value_inst_data(v) else { return false };
        match *data {
            InstData::Vconst { bits } => match shape {
                VecShape::F32x4 => {
                    !f32::from_bits(bits[0] as u32).is_nan()
                        && !f32::from_bits((bits[0] >> 32) as u32).is_nan()
                        && !f32::from_bits(bits[1] as u32).is_nan()
                        && !f32::from_bits((bits[1] >> 32) as u32).is_nan()
                }
                VecShape::F64x2 => !f64::from_bits(bits[0]).is_nan() && !f64::from_bits(bits[1]).is_nan(),
                _ => false,
            },
            InstData::Splat { shape: s, arg } => s == shape && self.is_known_non_nan_scalar(arg),
            InstData::VUnary { op: UnaryOp::SToF | UnaryOp::UToF, shape: s, .. } => s == shape,
            _ => false,
        }
    }

    /// `v` as a 32-bit immediate of an instruction working on `v`'s type:
    /// sign-extended for 64-bit operations, the (zero-extended) bit pattern
    /// for narrower ones.
    fn imm(&self, v: Value) -> Option<i32> {
        let c = self.iconst(v)?;
        let bits = self.ty(v).bits();
        if bits == 64 {
            let s = c as i64;
            (s == s as i32 as i64).then_some(s as i32)
        } else {
            Some(c as u32 as i32)
        }
    }

    /// Cheap scalar constants are rematerialized at each use in their defining
    /// block; multi-use 64-bit `movabs` constants and non-zero floats share a
    /// single definition in their block instead of repeating wide immediates.
    fn is_cheap_const(&self, v: Value) -> bool {
        let v = self.f.resolve(v);
        match self.f.value_inst_data(v) {
            Some(InstData::Iconst { .. }) | Some(InstData::Unary { op: UnaryOp::Trunc, .. }) => {
                self.iconst(v).is_some_and(|c| {
                    self.c.uses[v.index()] <= 1
                        || self.ty(v) != Type::I64
                        || c <= u32::MAX as u64
                        || (c as i64) == (c as i32 as i64)
                })
            }
            Some(InstData::Fconst { .. }) => true,
            _ => false,
        }
    }

    /// `v` in a register that the instruction reading it overwrites (the
    /// accumulator of `vpmadd52*`, the first input of `vpternlog`). A zero
    /// vector is materialized afresh, a zeroing idiom the CPU completes at
    /// register renaming: from one register shared by its uses it would be
    /// copied at each of them, and that register held across all of them.
    fn overwritten_reg(&mut self, v: Value) -> Reg {
        let v = self.f.resolve(v);
        let Some(ty) = self.zero_vector(v) else { return self.reg(v) };
        self.consume(v);
        let r = self.new_vec();
        match ty {
            Type::V128 => self.emit(MInst::VConst { rd: r, bits: [0; 2] }),
            Type::V256 => self.emit(MInst::VConst256 { rd: r, bits: [0; 4] }),
            _ => self.const512_into(r, [0; 8]),
        }
        r
    }

    /// The type of `v` if it is an all-zero vector constant.
    fn zero_vector(&self, v: Value) -> Option<Type> {
        match *self.f.value_inst_data(self.f.resolve(v))? {
            InstData::Vconst { bits: [0, 0] } => Some(Type::V128),
            InstData::Splat { shape, arg } if self.iconst(arg) == Some(0) => Some(shape.vec_type()),
            InstData::VConcat { args: [lo, hi] } => match (self.zero_vector(lo)?, self.zero_vector(hi)?) {
                (Type::V128, Type::V128) => Some(Type::V256),
                (Type::V256, Type::V256) => Some(Type::V512),
                _ => None,
            },
            _ => None,
        }
    }

    /// `v` in a register at the current point.
    fn reg(&mut self, v: Value) -> Reg {
        let v = self.f.resolve(v);
        if self.is_cheap_const(v)
            && !self.is_hoisted(v)
            && self.f.value_inst(v).is_some_and(|d| self.c.inst_block[d.index()] == self.cur_block)
        {
            self.consume(v);
            let ty = self.ty(v);
            if ty.is_float() {
                let Some(InstData::Fconst { bits, .. }) = self.f.value_inst_data(v).copied() else { unreachable!() };
                let r = self.new_float();
                self.emit(MInst::FConst { sz: fsz(ty), rd: r, bits });
                return r;
            }
            let c = self.iconst(v).unwrap();
            return self.load_const(op_sz(ty), c);
        }
        if let Some(&InstData::StackAddr { slot, offset }) = self.f.value_inst_data(v) {
            self.consume(v);
            let r = self.new_int();
            self.stack_addr(r, slot, offset);
            return r;
        }
        if let Some(wide) = self.low_half_source(v) {
            self.c.uses[wide.index()] += 1;
            self.consume(v);
            return self.reg(wide);
        }
        if let Some((d, wide)) = self.sinkable_high_half(v) {
            // Extracted next to its only user: the vector (live up to here
            // anyway when its low half is read later) stands for both
            // halves, where extracting every high half where the IR has it
            // holds a register for each until its use.
            self.fuse(d);
            let rn = self.reg(wide);
            let rd = self.vreg(v);
            self.emit(MInst::VHalfHi { rd, rn });
            return rd;
        }
        self.vreg(v)
    }

    /// The `vhalf.hi` defining `v` and its 256-bit vector, when `v` has
    /// one use, by the instruction of this block being lowered.
    fn sinkable_high_half(&self, v: Value) -> Option<(Inst, Value)> {
        let d = self.f.value_inst(v)?;
        let InstData::VHalf { hi: true, arg } = *self.f.inst(d) else { return None };
        let arg = self.f.resolve(arg);
        (self.ty(arg) == Type::V256
            && !self.is_half(arg)
            && self.c.uses[v.index()] == 1
            && self.c.inst_block[d.index()] == self.cur_block
            && !self.c.fused[d.index()]
            && self.c.hoist_to[d.index()] == NONE)
            .then_some((d, arg))
    }

    /// The low half of a vector shares its register. A narrower operand
    /// ignores all higher bits, even for nested low halves of a ZMM value.
    /// Keep a single-use upper half available for `fold_quarter`, which
    /// can select a quarter directly from its ZMM source.
    fn low_half_source(&self, v: Value) -> Option<Value> {
        let d = self.f.value_inst(v)?;
        let InstData::VHalf { hi: false, arg } = *self.f.inst(d) else { return None };
        let arg = self.f.resolve(arg);
        (!(self.c.uses[arg.index()] == 1 && matches!(self.f.value_inst_data(arg), Some(InstData::VHalf { hi: true, .. })))
            && self.c.inst_block[d.index()] == self.cur_block
            && !self.c.fused[d.index()]
            && self.c.hoist_to[d.index()] == NONE)
            .then_some(arg)
    }

    /// Whether `v` is a half of a wider vector: a quarter of a 512-bit
    /// vector is one extract from it (`fold_quarter`), not two.
    fn is_half(&self, v: Value) -> bool {
        matches!(self.f.value_inst_data(v), Some(InstData::VHalf { .. }))
    }

    /// Frame layout can add up to X86_FRAME_MAX (2 GiB minus 64 KiB)
    /// in either direction. Reserve half the remaining space for stack
    /// adjustments and offsets within a multiword access.
    fn fits_slot_disp(off: i32) -> bool {
        i16::try_from(off).is_ok()
    }

    fn stack_addr(&mut self, rd: Reg, slot: forge_ir::StackSlot, off: i32) {
        let align = self.f.slots[slot.index()].align;
        let realign = self.c.win64 && align > 16;
        if !realign && Self::fits_slot_disp(off) {
            self.emit(MInst::StackAddr { rd, slot: slot.0, off });
            return;
        }
        let aligned = if off == 0 { rd } else { self.new_int() };
        if realign {
            // Win64 keeps rsp fixed for SEH. Round inside an oversized slot.
            let base = self.new_int();
            self.emit(MInst::StackAddr { rd: base, slot: slot.0, off: (align - 16) as i32 });
            self.emit(MInst::AluImm { op: AluOp::And, sz: Sz::Q, flags: false, rd: aligned, rn: base, imm: (align as i32).wrapping_neg() });
        } else {
            self.emit(MInst::StackAddr { rd: aligned, slot: slot.0, off: 0 });
        }
        if off != 0 {
            self.emit(MInst::Lea { sz: Sz::Q, rd, mem: AMode::Base { base: aligned, disp: off } });
        }
    }

    #[inline]
    fn consume(&mut self, v: Value) {
        let v = self.f.resolve(v);
        let u = &mut self.c.uses[v.index()];
        *u = u.saturating_sub(1);
    }

    /// `v` is read again after `inst`, the instruction being lowered, in its block.
    fn used_later_in_block(&mut self, v: Value, inst: Inst) -> bool {
        let f = self.f;
        let b = self.cur_block;
        let insts = f.block_insts(Block::new(b as usize));
        let at = self.cur_pos;
        if insts.get(at) != Some(&inst) {
            return false;
        }
        if self.c.last_read_block != b {
            self.c.last_read_block = b;
            for (k, &i) in insts.iter().enumerate() {
                let last_read = &mut self.c.last_read;
                f.for_each_arg(i, |a| last_read[f.resolve(a).index()] = (b, k as u32 + 1));
            }
        }
        let (rb, k) = self.c.last_read[f.resolve(v).index()];
        rb == b && k as usize > at + 1
    }

    /// If `v` is defined by an instruction that may be folded into `user`
    /// (same block, single use, pure or a load with no intervening side
    /// effect), returns that instruction.
    fn fusable(&self, v: Value, user: Inst) -> Option<Inst> {
        let mut v = self.f.resolve(v);
        while let Some(nn) = self.f.value_inst(v)
            && let InstData::Unary { op: UnaryOp::NonNull, arg, .. } = *self.f.inst(nn)
        {
            if self.c.inst_block[nn.index()] != self.c.inst_block[user.index()]
                || self.c.uses[v.index()] != 1
                || self.c.fused[nn.index()]
                || self.c.hoist_to[nn.index()] != NONE
            {
                return None;
            }
            v = self.f.resolve(arg);
        }
        let d = self.f.value_inst(v)?;
        if self.c.inst_block[d.index()] != self.c.inst_block[user.index()] || self.c.uses[v.index()] != 1 {
            return None;
        }
        if self.c.fused[d.index()] || self.c.hoist_to[d.index()] != NONE {
            return None;
        }
        let data = self.f.inst(d);
        match data {
            InstData::Load { flags, .. } => {
                (!flags.contains(MemFlags::VOLATILE) && self.c.inst_color[d.index()] == self.c.inst_color[user.index()]).then_some(d)
            }
            InstData::Overflow { .. } => None,
            InstData::Call { callee, .. } => self
                .decls
                .funcs
                .get(callee.index())
                .is_some_and(|decl| decl.linkage == Linkage::Import && crate::is_pure_x86_intrinsic(&decl.name))
                .then_some(d),
            _ => data.is_pure().then_some(d),
        }
    }

    fn fuse(&mut self, d: Inst) {
        self.c.fused[d.index()] = true;
        for r in self.f.inst_results(d) {
            self.c.uses[r.index()] = 0;
        }
    }

    /// True if the 64-bit register of `v` is known to hold the zero-extended value.
    fn known_zext(&self, v: Value) -> bool {
        let v = self.f.resolve(v);
        let ty = self.ty(v);
        match self.f.value_def(v) {
            ValueDef::Result(i, n) => match self.f.inst(i) {
                InstData::Load { ty, .. } => ty.is_int(),
                // PEXTRB/W/D and MOVD write the entire 32-bit GPR,
                // zeroing its unused bits and the high half.
                InstData::ExtractLane { .. } => ty.is_int(),
                InstData::Icmp { .. } | InstData::Fcmp { .. } | InstData::VBitmask { .. } => true,
                InstData::Unary { op: UnaryOp::Ctz | UnaryOp::Clz | UnaryOp::Popcnt, .. } => true,
                // Each instruction selecting these i32 operations writes a
                // 32-bit destination and clears its upper half.
                InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub | BinaryOp::Bor | BinaryOp::Bxor, .. } => ty == Type::I32,
                InstData::Unary { op: UnaryOp::Uext, .. } => true,
                InstData::Iconst { .. } => true,
                InstData::Overflow { .. } => n == 1,
                InstData::AtomicLoad { .. } => true,
                InstData::Binary { op: BinaryOp::Band, args } => {
                    ty.bits() <= 32 && (self.iconst(args[0]).is_some() || self.iconst(args[1]).is_some())
                }
                _ => false,
            },
            ValueDef::Param(..) => self.c.param_zext.get(v.index()).copied().unwrap_or(false),
            _ => false,
        }
    }

    /// `v` (an int) zero- or sign-extended to 32 bits (`wide`: 64 bits).
    fn ext(&mut self, v: Value, signed: bool, wide: bool) -> Reg {
        let ty = self.ty(v);
        let bits = ty.bits();
        let target = if wide { 64 } else { 32 };
        if bits >= target || (!signed && self.known_zext(v)) {
            return self.reg(v);
        }
        if let Some(c) = self.iconst(v) {
            let val = if signed { sext_bits(c, bits) as u64 } else { c };
            self.consume(v);
            return self.load_const(if wide { Sz::Q } else { Sz::L }, val);
        }
        let rn = self.reg(v);
        let rd = self.new_int();
        self.emit(MInst::Ext { signed, from: nat_sz(ty), to: if wide && signed { Sz::Q } else { Sz::L }, rd, rn });
        rd
    }
    #[inline]
    fn ext32(&mut self, v: Value, signed: bool) -> Reg {
        self.ext(v, signed, false)
    }
    #[inline]
    fn ext64(&mut self, v: Value, signed: bool) -> Reg {
        self.ext(v, signed, true)
    }

    fn load_const(&mut self, sz: Sz, value: u64) -> Reg {
        let r = self.new_int();
        let sz = if sz == Sz::Q { Sz::Q } else { Sz::L };
        self.emit(MInst::MovImm { sz, rd: r, value });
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
        self.c.cur = saved;
        id
    }

    fn dup_args(&mut self, bc: BlockCall) {
        for k in 0..bc.args.len() {
            let a = self.f.resolve(self.f.list(bc.args)[k]);
            self.c.uses[a.index()] += 1;
        }
    }

    /// Finishes an auxiliary block whose code is in `cur`.
    fn push_aux(&mut self, id: u32, args: (u32, u32)) {
        let start = self.c.aux_insts.len() as u32;
        let cur = std::mem::take(&mut self.c.cur);
        self.c.aux_insts.extend_from_slice(&cur);
        self.c.cur = cur;
        self.c.cur.clear();
        let end = self.c.aux_insts.len() as u32;
        self.c.aux.push(AuxBlock { id, start, end, args, loc: self.c.cur_loc });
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
        for (k, &inst) in insts.iter().enumerate().rev() {
            let is_term = k + 1 == insts.len();
            if !is_term {
                if self.c.fused[inst.index()] || self.c.hoist_to[inst.index()] != NONE {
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
            self.cur_pos = k;
            if dbg {
                self.c.cur_loc = self.c.blk_locs[k];
            }
            if is_term {
                block_args = self.lower_terminator(inst)?;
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
            if let (Some(rs), Some(slot)) = (self.c.sret, self.c.sret_slot) {
                self.emit(MInst::Store { op: StoreOp::Q64, rs, mem: AMode::Slot { slot, off: 0 } });
            }
            if let Some(mask) = self.c.pshufb_mask {
                self.emit(MInst::VConst256 { rd: mask, bits: shuffle::duplicated_u16_shift_mask_qwords() });
            }
            let cur = std::mem::take(&mut self.c.cur);
            self.c.rev.extend(cur.iter().rev());
            self.c.cur = cur;
            if dbg {
                // (The function's own line.)
                self.c.rev_locs.resize(self.c.rev.len(), 0);
            }
        }
        let start = self.c.insts.len() as u32;
        let rev = std::mem::take(&mut self.c.rev);
        self.c.insts.extend(rev.iter().rev());
        self.c.rev = rev;
        if dbg {
            self.c.inst_locs.extend(self.c.rev_locs.iter().rev());
        }
        if self.c.loop_of.get(b.index()).is_some_and(|&l| l != NONE) && !f.blocks[b.index()].cold {
            let from = start as usize;
            let locs = if dbg { &mut self.c.inst_locs[from..] } else { &mut [][..] };
            sink_vector_updates(&mut self.c.insts[from..], locs);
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
        let cold = f.blocks[b.index()].cold;
        let ir_block = b.index() as u32;
        self.c.mblocks.push(MBlock { id, start, end, cold, sunk: false, ir_block, shared_tail: false, params: (p0, p1), args: block_args });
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
            self.c.mblocks.push(MBlock { id, start, end, cold, sunk: false, ir_block, shared_tail: false, params: (np, np), args });
        }
        Ok(())
    }

    /// Moves incoming arguments into their virtual registers. An `i128`
    /// signature parameter covers two consecutive (lo, hi) block params.
    fn lower_params(&mut self) -> R<()> {
        let f = self.f;
        let abi = classify(&f.sig, &[], self.c.win64)?;
        let win64 = crate::abi::uses_win64(&f.sig, self.c.win64);
        if win64 && f.sig.variadic_from.is_some() {
            // The home area holds one 8-byte slot per argument position, and an
            // i128 takes two: start at the first variadic position, not at the
            // parameter index.
            let (_, first) = crate::abi::variadic_home(&f.sig, self.c.win64)?;
            for (i, &reg) in crate::abi::WIN_ARGS.iter().enumerate().skip(first as usize) {
                self.emit(MInst::Store { op: StoreOp::Q64, rs: rr(reg), mem: AMode::InArg { off: 8 * i as i32 } });
            }
        } else if let Some(slot) = self.c.va_area {
            self.save_sysv_varargs(&abi, slot);
        }
        let entry = f.entry_block().unwrap();
        let params = f.block_params(entry);
        let mismatch = || CodegenError::Invalid("entry block params do not match the signature".into());
        let mut pi = 0;
        for (k, loc) in abi.args.iter().copied().enumerate() {
            let Some(&lo) = params.get(pi) else { return Err(mismatch()) };
            let (slots, n): ([(ArgLoc, Value); 2], usize) = match loc {
                ArgLoc::RegPair(..) | ArgLoc::RegStack(..) | ArgLoc::StackPair(_) => {
                    let Some(&hi) = params.get(pi + 1) else { return Err(mismatch()) };
                    let (first, second) = match loc {
                        ArgLoc::RegPair(a, b) => (ArgLoc::Reg(a), ArgLoc::Reg(b)),
                        ArgLoc::RegStack(a, off) => (ArgLoc::Reg(a), ArgLoc::Stack(off)),
                        ArgLoc::StackPair(off) => (ArgLoc::Stack(off), ArgLoc::Stack(off + 8)),
                        _ => unreachable!(),
                    };
                    ([(first, lo), (second, hi)], 2)
                }
                l => ([(l, lo), (l, lo)], 1),
            };
            pi += n;
            let is_sret = f.sig.params[k].purpose == ArgPurpose::StructReturn;
            for &(l, p) in &slots[..n] {
                let sret = if is_sret { self.c.sret } else { None };
                let used = self.c.uses[p.index()] > 0;
                if !used && sret.is_none() {
                    continue;
                }
                let ty = self.ty(p);
                let rd = if used { self.vreg(p) } else { sret.unwrap() };
                if win64 && ty.is_vector() {
                    let ptr = match l {
                        ArgLoc::Reg(p) => rr(p),
                        ArgLoc::Stack(off) => {
                            let ptr = self.new_int();
                            self.emit(MInst::Load { op: LoadOp::Q64, rd: ptr, mem: AMode::InArg { off: off as i32 } });
                            ptr
                        }
                        _ => unreachable!(),
                    };
                    self.emit(MInst::Load { op: load_op(ty), rd, mem: AMode::Base { base: ptr, disp: 0 } });
                    continue;
                }
                match l {
                    ArgLoc::Reg(preg) => self.emit(copy_inst(ty, rd, Reg::preg(preg))),
                    ArgLoc::StackValue { off, .. } => {
                        self.emit(MInst::Lea { sz: Sz::Q, rd, mem: AMode::InArg { off: off as i32 } });
                    }
                    ArgLoc::Stack(off) => {
                        self.emit(MInst::Load { op: load_op(ty), rd, mem: AMode::InArg { off: off as i32 } });
                    }
                    _ => unreachable!(),
                }
                if let Some(s) = sret
                    && s != rd
                {
                    self.emit(MInst::Mov { rd: s, rm: rd });
                }
            }
        }
        if pi != params.len() {
            return Err(mismatch());
        }
        Ok(())
    }

    /// System V variadic definition: spills the argument registers the
    /// named parameters leave free to the register save area and builds
    /// the `va_list` that `variadic_start` hands out (AMD64 ABI 3.5.7):
    ///
    /// ```text
    /// slot +   0  rdi, rsi, rdx, rcx, r8, r9        (reg_save_area)
    /// slot +  48  xmm0 .. xmm7, 16 bytes each
    /// slot + 176  gp_offset: u32, fp_offset: u32    (va_list)
    /// slot + 184  overflow_arg_area
    /// slot + 192  reg_save_area
    /// ```
    ///
    /// The vector registers are saved whatever `al` says: reading it would
    /// need a branch here, and the registers always exist.
    fn save_sysv_varargs(&mut self, abi: &crate::abi::AbiInfo, slot: u32) {
        use crate::abi::{INT_ARGS, VA_LIST_OFFSET, VA_XMM_OFFSET};
        let at = |off: i32| AMode::Slot { slot, off };
        let (ni, nf) = (i32::from(abi.num_gpr), i32::from(abi.num_xmm));
        for (i, &reg) in INT_ARGS.iter().enumerate().skip(ni as usize) {
            self.emit(MInst::Store { op: StoreOp::Q64, rs: rr(reg), mem: at(8 * i as i32) });
        }
        for i in nf..8 {
            self.emit(MInst::Store { op: StoreOp::V128, rs: Reg::preg(xmm(i as u8)), mem: at(VA_XMM_OFFSET + 16 * i) });
        }
        self.emit(MInst::StoreImm { sz: Sz::L, imm: 8 * ni, mem: at(VA_LIST_OFFSET) });
        self.emit(MInst::StoreImm { sz: Sz::L, imm: VA_XMM_OFFSET + 16 * nf, mem: at(VA_LIST_OFFSET + 4) });
        let overflow = self.new_int();
        self.emit(MInst::Lea { sz: Sz::Q, rd: overflow, mem: AMode::InArg { off: abi.stack_used.next_multiple_of(8) as i32 } });
        self.emit(MInst::Store { op: StoreOp::Q64, rs: overflow, mem: at(VA_LIST_OFFSET + 8) });
        let save_area = self.new_int();
        self.emit(MInst::StackAddr { rd: save_area, slot, off: 0 });
        self.emit(MInst::Store { op: StoreOp::Q64, rs: save_area, mem: at(VA_LIST_OFFSET + 16) });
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
                // (e.g. `i + 1`) to just before it.
                for k in 0..dest.args.len() {
                    let a = f.list(dest.args)[k];
                    if let Some(d) = self.fusable(a, inst)
                        && f.num_results(d) == 1
                        && self.c.inst_color[d.index()] == self.c.inst_color[inst.index()]
                        && !matches!(f.inst(d), InstData::Iconst { .. } | InstData::Fconst { .. } | InstData::Vconst { .. })
                    {
                        self.c.fused[d.index()] = true;
                        self.lower_inst(d)?;
                    }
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
                let cc = self.lower_store_zero_branch(cond, inst).unwrap_or_else(|| self.lower_cond(cond, inst));
                self.emit(MInst::CondBr { cc, taken: t, not_taken: e });
                Ok(none)
            }
            InstData::Switch { arg, table } => {
                if let Some(k) = self.c.value_switches.iter().position(|p| p.inst == inst) {
                    return self.lower_value_switch(k);
                }
                self.lower_switch(inst, arg, table);
                Ok(none)
            }
            InstData::Return { args } => {
                if let Some(call) = self.tail_call_candidate(inst, args) {
                    self.c.tail_call = Some(call);
                    return Ok(none);
                }
                let args: SmallVec<[_; 4]> = f.list(args).iter().map(|&v| RetArg::Value(v)).collect();
                self.emit_return(&args)?;
                Ok(none)
            }
            InstData::Trap { code } => {
                // `call @panic; trap`: the trap only marks the end of the
                // block.
                let insts = f.block_insts(Block::new(self.cur_block as usize));
                let after_noreturn = self.decls.no_trap_after_noreturn
                    && code.0 < forge_ir::TRAP_BRK_IMM
                    && insts.len() >= 2
                    && self.never_returns(insts[insts.len() - 2], code.0 == 1);
                self.emit(MInst::Trap { code: code.0, after_noreturn });
                Ok(none)
            }
            InstData::Invoke { normal, unwind, catch } => {
                let b = Block::new(self.cur_block as usize);
                let call = f.invoking_call(b).filter(|&c| match *f.inst(c) {
                    InstData::Call { callee, .. } => {
                        forge_codegen::legalize::func_id_libcall(callee).is_none() && {
                            let name = &self.decls.func(callee).name;
                            !name.starts_with("__forge_is_constant") && !name.starts_with(crate::X86_INTRINSIC_PREFIX)
                        }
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
                let rets = self.ret_regs(&classify(sig, &[], self.c.win64)?)?;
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
                self.emit(MInst::Invoke { normal: id, pad, catch, noreturn });
                Ok(none)
            }
            _ => Err(CodegenError::Invalid("block does not end in a terminator".into())),
        }
    }

    /// Moves the results into their ABI registers and returns.
    fn emit_return(&mut self, vals: &[RetArg]) -> R<()> {
        let f = self.f;
        let abi = classify(&f.sig, &[], self.c.win64)?;
        let mut uses = PRegSet::EMPTY;
        let mut moves: SmallVec<[(Reg, Reg, Type); 4]> = SmallVec::new();
        let mut vi = 0;
        for (k, loc) in abi.rets.iter().copied().enumerate() {
            let regs: SmallVec<[PReg; 2]> = match loc {
                ArgLoc::Reg(p) => smallvec::smallvec![p],
                ArgLoc::RegPair(a, b) => smallvec::smallvec![a, b],
                _ => return unsupported("stack return value"),
            };
            for p in regs {
                let arg = vals[vi];
                vi += 1;
                let ty = match arg {
                    RetArg::Value(v) => self.ty(v),
                    RetArg::Reg(_, ty) => ty,
                };
                let ext = f.sig.returns[k].ext;
                let narrow = ty.is_int() && ty.bits() < 32 && ext != ArgExt::None;
                let signed = ext == ArgExt::Sext;
                let r = match arg {
                    RetArg::Value(v) if narrow => self.ext32(v, signed),
                    RetArg::Value(v) => self.reg(v),
                    RetArg::Reg(rn, _) if narrow => {
                        let rd = self.new_int();
                        self.emit(MInst::Ext { signed, from: nat_sz(ty), to: Sz::L, rd, rn });
                        rd
                    }
                    RetArg::Reg(r, _) => r,
                };
                moves.push((Reg::preg(p), r, ty));
                uses.insert(p);
            }
        }
        if let Some(s) = self.c.sret
            && !uses.contains(RAX)
        {
            let ptr = if let Some(slot) = self.c.sret_slot {
                let rd = self.new_int();
                self.emit(MInst::Load { op: LoadOp::Q64, rd, mem: AMode::Slot { slot, off: 0 } });
                rd
            } else {
                s
            };
            moves.push((rr(RAX), ptr, Type::I64));
            uses.insert(RAX);
        }
        if let Some(func) = self.c.landing_of {
            let rd = self.new_int();
            self.emit(MInst::SymbolAddr { rd, target: RelocTarget::Func(func), offset: crate::LANDING_MARK, got: false });
            moves.push((rr(RAX), rd, Type::I64));
            uses.insert(RAX);
        }
        for (p, r, ty) in moves {
            self.emit(copy_inst(ty, p, r));
        }
        let keeps_ymm = f.sig.returns.iter().any(|r| matches!(r.ty, Type::V256 | Type::V512));
        let info = self.add_info(CallInfo { uses, keeps_ymm, ..Default::default() });
        self.emit(MInst::Ret { info });
        Ok(())
    }

    /// The direct or indirect call right before `ret` if it can become a tail
    /// call. A function with a struct-return pointer hands `rax` that pointer
    /// back: so does a callee it passes the pointer on to as the callee's own.
    fn tail_call_candidate(&self, ret: Inst, ret_args: ValueList) -> Option<Inst> {
        let f = self.f;
        if self.c.funclet || self.c.canary_slot.is_some() || crate::no_tail_calls() {
            return None;
        }
        let block = Block::new(self.cur_block as usize);
        let insts = f.block_insts(block);
        let k = insts.iter().position(|&i| i == ret)?;
        let mut call_pos = k.checked_sub(1)?;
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
                let sig = match forge_codegen::legalize::func_id_libcall(callee) {
                    Some(lc) => {
                        lib_sig = forge_codegen::legalize::libcall_signature(lc);
                        // The Win64 wide runtime adapter needs temporaries in this frame.
                        if self.c.win64 && lib_sig.params.iter().chain(&lib_sig.returns).any(|p| p.ty == Type::I128) {
                            return None;
                        }
                        &lib_sig
                    }
                    None => {
                        let name = &self.decls.func(callee).name;
                        if name.starts_with("__forge_is_constant") || name.starts_with(crate::X86_INTRINSIC_PREFIX) {
                            return None;
                        }
                        &self.decls.func(callee).sig
                    }
                };
                (sig, args)
            }
            InstData::CallIndirect { sig, args, .. } => (&f.sigs[sig.index()], args),
            _ => return None,
        };
        // A Win64 void wrapper may discard a scalar return in a volatile
        // register. Both functions must still agree on hidden sret operands.
        let win64 = crate::abi::uses_win64(sig, self.c.win64);
        if win64 != crate::abi::uses_win64(&f.sig, self.c.win64) {
            return None;
        }
        let discarded = win64 && f.sig.returns.is_empty() && self.c.sret.is_none()
            && sig.params.iter().all(|p| p.purpose != ArgPurpose::StructReturn)
            && sig.returns.len() == 1 && sig.returns[0].ty.is_int() && sig.returns[0].ty.bits() <= 64;
        if sig.variadic_from.is_some() || (!discarded && sig.returns != f.sig.returns) {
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
        if !discarded
            && (ret_vals.len() != results.len() || !ret_vals.iter().zip(&results).all(|(&a, &r)| strip_nonnull(a) == r))
        {
            return None;
        }
        let nflat: usize = sig.params.iter().map(|p| if p.ty == Type::I128 { 2 } else { 1 }).sum();
        if nflat != f.list(args).len() {
            return None;
        }
        if self.c.sret.is_some() {
            let at = |sig: &Signature| {
                let k = sig.params.iter().position(|p| p.purpose == ArgPurpose::StructReturn)?;
                Some(sig.params[..k].iter().map(|p| if p.ty == Type::I128 { 2 } else { 1 }).sum::<usize>())
            };
            let (own, theirs) = (at(&f.sig)?, at(sig)?);
            if f.resolve(f.list(args)[theirs]) != f.block_params(f.entry_block()?)[own] {
                return None;
            }
        }
        // A by-value aggregate is passed as a pointer to a copy in the
        // departing frame, which a sibling call would leave behind.
        if sig.params.iter().any(|p| matches!(p.purpose, ArgPurpose::ByVal { .. })) {
            return None;
        }
        let abi = classify(sig, &[], self.c.win64).ok()?;
        let in_regs = |l: &ArgLoc| matches!(l, ArgLoc::Reg(_) | ArgLoc::RegPair(..));
        // A Win64 tail call inherits the caller's 32-byte home area. A vector
        // argument would point into a temporary in the departing frame.
        let home_size = if win64 { 32 } else { 0 };
        if win64 && sig.params.iter().any(|p| p.ty.is_vector()) {
            return None;
        }
        if abi.stack_size != home_size || !abi.args.iter().all(in_regs) || !abi.rets.iter().all(in_regs) {
            return None;
        }
        if self.c.has_stack_addr && forge_codegen::tail_call::stack_addr_escapes_to_tail_call(f, self.decls, block, call) {
            return None;
        }
        Some(call)
    }

    fn add_info(&mut self, ci: CallInfo) -> u32 {
        self.c.call_infos.push(ci);
        if !self.f.locs.is_empty() {
            self.c.call_locs.resize(self.c.call_infos.len(), 0);
            *self.c.call_locs.last_mut().unwrap() = self.c.cur_loc;
        }
        (self.c.call_infos.len() - 1) as u32
    }

    /// Lowers the branch condition `cond` (an integer, nonzero = true).
    fn lower_cond(&mut self, cond: Value, user: Inst) -> Cc {
        if let Some(c) = self.fuse_overflow_flag(cond, user) {
            return c;
        }
        self.cond_flags(cond, user)
    }

    /// `brif` or `select` on an overflow flag: compute the overflow op where
    /// the flags are read and use them directly, when the op's value result
    /// is not used between the op and that place.
    ///
    /// The flags are read where the instruction being lowered (`cur_pos`)
    /// is emitted: `user` itself, or the `jump` that `user` (a `select`)
    /// was sunk into, which emits it right before the jump. The op defines
    /// its value result there too, so every instruction up to that place
    /// is checked, not only those up to `user`: they are all emitted before
    /// the value would be defined.
    fn fuse_overflow_flag(&mut self, cond: Value, user: Inst) -> Option<Cc> {
        let f = self.f;
        let cond = f.resolve(cond);
        let ValueDef::Result(d, 1) = f.value_def(cond) else { return None };
        let InstData::Overflow { op, args } = *f.inst(d) else { return None };
        let block = self.c.inst_block[d.index()];
        if block != self.c.inst_block[user.index()] || block != self.cur_block || self.c.uses[cond.index()] != 1 || self.c.fused[d.index()] {
            return None;
        }
        let val = f.result(d, 0);
        let insts = f.block_insts(Block(block));
        let pos = insts.iter().position(|&i| i == d)?;
        let at = self.cur_pos;
        if at <= pos || at >= insts.len() || (insts[at] != user && !self.c.fused[user.index()]) {
            return None;
        }
        for &i in &insts[pos + 1..at] {
            if i == user {
                continue;
            }
            let mut used = false;
            f.for_each_arg(i, |v| used |= f.resolve(v) == val);
            if used {
                return None;
            }
        }
        self.c.fused[d.index()] = true;
        self.c.uses[cond.index()] = 0;
        Some(self.emit_overflow(d, op, args[0], args[1]))
    }

    /// Flags for `x == 0`, where `x` ORs together every bit of a vector
    /// `v`: a `vreduce_umax` of `v` (`simd_reduce_any`), or the `bor` of the
    /// two 64-bit lanes of a `v128` (`_mm_testz_si128` and
    /// `_mm256_testz_si256` after instcombine). A `v128` that ORs or
    /// `umax`es the two halves of a `v256` tests that `v256` under AVX.
    /// Emits one `ptest` (`vptest`) and returns the condition that is true
    /// when `x` is zero:
    /// * `v = a & b`: `ptest a, b`, `ZF` (`testz`);
    /// * `v = !a & b`: `ptest a, b`, `CF` (`testc`);
    /// * else `ptest v, v`, `ZF`.
    ///
    /// Fuses nothing when it returns `None`.
    fn ptest_zero(&mut self, x: Value, user: Inst) -> Option<Cc> {
        let f = self.f;
        let d = self.fusable(x, user)?;
        let vec_ok = |me: &Self, v: Value| match me.ty(v) {
            Type::V128 => true,
            Type::V256 => me.c.avx,
            _ => false,
        };
        let v = match *f.inst(d) {
            InstData::VReduce { op: BinaryOp::Umin, shape, arg } => {
                // Early return: `Umin` zero tests must not enter `Umax`/OR-halves continuations.
                return self.ptest_umin_zero(d, shape, arg);
            }
            InstData::VReduce { op: BinaryOp::Umax, shape, arg } if !shape.is_float() && vec_ok(self, arg) => {
                self.fuse(d);
                arg
            }
            InstData::Binary { op: BinaryOp::Bor, args: [p, q] } => {
                let lane = |w: Value| match self.fusable(w, d).map(|e| (e, *f.inst(e))) {
                    Some((e, InstData::ExtractLane { shape: VecShape::I64x2, lane, arg })) => Some((e, lane, f.resolve(arg))),
                    _ => None,
                };
                let ((e0, l0, v0), (e1, l1, v1)) = (lane(p)?, lane(q)?);
                if v0 != v1 || l0 == l1 || self.ty(v0) != Type::V128 {
                    return None;
                }
                self.fuse(d);
                self.fuse(e0);
                self.fuse(e1);
                // Both lanes are read by the one test.
                self.consume(v1);
                v0
            }
            _ => return None,
        };
        // The OR (or umax) of the halves of a v256 is zero when it is.
        let halves = |me: &Self, v: Value| -> Option<(Inst, Inst, Inst, Value)> {
            if !me.c.avx {
                return None;
            }
            let e = me.fusable(v, user)?;
            let InstData::VBinary { op: BinaryOp::Bor | BinaryOp::Umax, shape, args: [p, q] } = *f.inst(e) else { return None };
            if shape.is_float() {
                return None;
            }
            let half = |w: Value| match me.fusable(w, e).map(|h| (h, *f.inst(h))) {
                Some((h, InstData::VHalf { hi, arg })) if me.ty(arg) == Type::V256 => Some((h, hi, f.resolve(arg))),
                _ => None,
            };
            let ((h0, hi0, w0), (h1, hi1, w1)) = (half(p)?, half(q)?);
            (w0 == w1 && hi0 != hi1).then_some((e, h0, h1, w0))
        };
        let v = match halves(self, v) {
            Some((e, h0, h1, w)) => {
                self.fuse(e);
                self.fuse(h0);
                self.fuse(h1);
                self.consume(w);
                w
            }
            None => v,
        };
        let wide = self.ty(v) == Type::V256;
        let mut zero = Cc::E;
        let (rn, rm) = match self.fusable(v, user).map(|e| (e, *f.inst(e))) {
            Some((e, InstData::VBinary { op: BinaryOp::Band, shape, args: [p, q] })) if !shape.is_float() => {
                self.fuse(e);
                let not = |me: &Self, w: Value| match me.fusable(w, e).map(|n| (n, *f.inst(n))) {
                    Some((n, InstData::VUnary { op: UnaryOp::Bnot, arg, .. })) => Some((n, arg)),
                    _ => None,
                };
                let (a, b) = match (not(self, p), not(self, q)) {
                    (Some((n, a)), _) => {
                        self.fuse(n);
                        zero = Cc::B;
                        (a, q)
                    }
                    (None, Some((n, a))) => {
                        self.fuse(n);
                        zero = Cc::B;
                        (a, p)
                    }
                    (None, None) => (p, q),
                };
                (self.reg(a), self.reg(b))
            }
            _ => {
                let r = self.reg(v);
                (r, r)
            }
        };
        self.emit(MInst::VTest { op: sse::PTEST, wide, rn, rm });
        Some(zero)
    }

    /// A logical right shift compared to zero tests only the input's high
    /// bits, not the shifted value itself. For a foldable NOTRAP load use
    /// the smallest naturally sized upper slice; for register operands
    /// only fold masks with a single-instruction test.
    fn shifted_zero(&mut self, value: Value, user: Inst, at: Inst) -> Option<Cc> {
        let ty = self.ty(value);
        if !matches!(ty, Type::I32 | Type::I64) { return None; }
        let d = self.fusable(value, user)?;
        let InstData::Binary { op: BinaryOp::Ushr, args: [mut src, count] } = *self.f.inst(d) else { return None; };
        let n = self.iconst(count)? % u64::from(ty.bits());
        if n == 0 { return None; }

        // A zero-extended dword has no set bits past bit 31. In particular
        // comparisons of a 28-bit packed field can test a dword immediate.
        let ext = self.fusable(src, d).filter(|&i| {
            matches!(*self.f.inst(i), InstData::Unary { op: UnaryOp::Uext, arg, .. } if self.ty(arg) == Type::I32)
        });
        if let Some(i) = ext
            && let InstData::Unary { arg, .. } = *self.f.inst(i)
        {
            src = arg;
        }
        let width = self.ty(src).bits();
        if n >= u64::from(width) { return None; }
        let bits = self.ty(src).mask() & (u64::MAX << n);
        let full_sz = nat_sz(self.ty(src));
        let imm = if width == 32 || bits as i64 == i64::from(bits as i32) {
            Some(bits as i32)
        } else {
            None
        };
        if let Some(ld) = self.fusable(src, ext.unwrap_or(d))
            && let InstData::Load { ty: lty, addr, offset, flags } = *self.f.inst(ld)
            && lty == self.ty(src)
            && self.c.inst_color[ld.index()] == self.c.inst_color[at.index()]
        {
            let remaining = width - n as u32;
            let bytes = width / 8;
            let narrow = if remaining <= 8 { Sz::B } else if remaining <= 16 { Sz::W } else if remaining <= 32 { Sz::L } else { Sz::Q };
            let (sz, byte, imm) = if flags.contains(MemFlags::NOTRAP) && narrow.bits() < width {
                let byte = bytes - narrow.bytes();
                (narrow, byte, (bits >> (byte * 8)) as i32)
            } else if let Some(imm) = imm {
                (full_sz, 0, imm)
            } else {
                // A trapping load cannot be narrowed. The full-width sign
                // comparison is still safe if exactly the sign bit is tested.
                if n != u64::from(width - 1) { return None; }
                self.fuse(d);
                if let Some(i) = ext { self.fuse(i); }
                self.fuse(ld);
                self.consume(count);
                let mem = self.amode(addr, i64::from(offset), ld);
                self.emit(MInst::CmpMemImm { sz: full_sz, mem, imm: 0 });
                return Some(Cc::S);
            };
            self.fuse(d);
            if let Some(i) = ext { self.fuse(i); }
            self.fuse(ld);
            self.consume(count);
            let mem = self.amode(addr, i64::from(offset) + i64::from(byte), ld);
            self.emit(MInst::TestMemImm { sz, mem, imm });
            return Some(Cc::Ne);
        }
        let sign = n == u64::from(width - 1);
        if !sign && imm.is_none() { return None; }
        self.fuse(d);
        if let Some(i) = ext { self.fuse(i); }
        self.consume(count);
        let rn = self.reg(src);
        if sign {
            self.emit(MInst::Test { sz: full_sz, rn, rm: rn });
            Some(Cc::S)
        } else {
            self.emit(MInst::TestImm { sz: full_sz, rn, imm: imm.unwrap() });
            Some(Cc::Ne)
        }
    }

    /// Set flags for a nonzero bitwise AND. A wide single-bit mask fits in
    /// BT's imm8 even when the mask itself would need a MOVABS.
    /// For a single-use logical right shift tested through a constant mask,
    /// move the mask back onto the original value. E.g. testing bit 1 of
    /// `x >> 62` is just a sign-bit test of x, not a shift plus test.
    /// When a foldable load supplies the bits, a byte-local mask can test
    /// that byte directly without loading the entire value into a register.
    fn shifted_mask_nonzero(&mut self, x: Value, m: Value, mask: Inst, at: Inst) -> Option<Cc> {
        let ty = self.ty(x);
        if !ty.is_int() || ty.bits() > 64 { return None; }
        let sd = self.fusable(x, mask)?;
        let InstData::Binary { op: BinaryOp::Ushr, args: [v, shift] } = *self.f.inst(sd) else { return None; };
        let n = self.iconst(shift)? % u64::from(ty.bits());
        if n == 0 { return None; }
        let moved = (self.iconst(m)? << n) & ty.mask();
        if moved == 0 { return None; }
        let low_bit = moved.trailing_zeros();
        let byte = low_bit / 8;
        let byte_mask = moved >> (byte * 8);

        // A byte test may narrow a nonvolatile, known-nontrapping load. For
        // a potentially trapping load, retain its original width: a comparison
        // with zero still tests the sign bit without shifting or narrowing.
        if let Some(ld) = self.fusable(v, sd)
            && let InstData::Load { ty: lty, flags, addr, offset } = *self.f.inst(ld)
            && lty == ty
            && self.c.inst_color[ld.index()] == self.c.inst_color[at.index()]
            && ((byte_mask <= 255 && flags.contains(MemFlags::NOTRAP))
                || moved == 1u64 << (ty.bits() - 1))
        {
            self.fuse(sd);
            self.fuse(ld);
            self.consume(shift);
            self.consume(m);
            if byte_mask <= 255 && flags.contains(MemFlags::NOTRAP) {
                let mem = self.amode(addr, i64::from(offset) + i64::from(byte), ld);
                self.emit(MInst::TestMemImm { sz: Sz::B, mem, imm: byte_mask as i32 });
                return Some(Cc::Ne);
            }
            let mem = self.amode(addr, i64::from(offset), ld);
            self.emit(MInst::CmpMemImm { sz: nat_sz(ty), mem, imm: 0 });
            return Some(Cc::S);
        }

        let imm = if moved <= 255 {
            Some((Sz::B, moved as i32))
        } else if moved <= u64::from(u32::MAX) && ty.bits() >= 32 {
            Some((Sz::L, moved as i32))
        } else if ty.bits() <= 32 || (moved as i64) == (moved as i32 as i64) {
            Some((nat_sz(ty), moved as i32))
        } else {
            None
        };
        // Do not replace a shift+test with movabs+test.
        if imm.is_none() && !moved.is_power_of_two() { return None; }
        self.fuse(sd);
        self.consume(shift);
        self.consume(m);
        let rn = self.reg(v);
        if moved.is_power_of_two() && matches!(low_bit, 7 | 15 | 31 | 63) {
            self.emit(MInst::Test { sz: Sz::from_bits(low_bit + 1), rn, rm: rn });
            return Some(Cc::S);
        }
        if let Some((sz, imm)) = imm {
            self.emit(MInst::TestImm { sz, rn, imm });
            return Some(Cc::Ne);
        }
        self.emit(MInst::BtImm { rn, bit: low_bit as u8 });
        Some(Cc::B)
    }

    fn masked_nonzero(&mut self, args: [Value; 2], mask: Option<Inst>, at: Inst) -> Cc {
        let (x, m) = if self.iconst(args[0]).is_some() { (args[1], args[0]) } else { (args[0], args[1]) };
        let ty = self.ty(x);
        if let Some(mask) = mask
            && let Some(cc) = self.shifted_mask_nonzero(x, m, mask, at)
        {
            return cc;
        }
        if matches!(ty, Type::I32 | Type::I64)
            && let Some(mask) = mask
        {
            for (base, shifted) in [(x, m), (m, x)] {
                if let Some(d) = self.fusable(shifted, mask)
                    && let InstData::Binary { op: BinaryOp::Ishl, args: [one, count] } = *self.f.inst(d)
                    && self.iconst(one) == Some(1)
                    && self.iconst(count).is_none()
                {
                    self.fuse(d);
                    self.consume(one);
                    let count = self.shift_count(count, d, ty.bits());
                    let rn = self.reg(base);
                    let rm = self.reg(count);
                    self.emit(MInst::Bt { sz: nat_sz(ty), rn, rm });
                    return Cc::B;
                }
            }
        }
        if let Some(bits) = self.iconst(m) {
            let mask_bits = bits & ty.mask();
            // Wave 9.1: `((val >> cnt) & 1) != 0` (optionally through `trunc`) -> `bt val, cnt` (`Cc::B`)
            // (`wave9_bt_hoist_fallthrough_const.lean` §1): replaces `shrx + test $1` (9B, 2 uOps)
            // with 4B, 1 uOp `bt` and frees a temporary GPR.
            if mask_bits == 1 && let Some(mu) = mask {
                let mut shift_cand: Option<(Option<Inst>, Inst, Value, Value, Type)> = None;
                if matches!(ty, Type::I32 | Type::I64)
                    && let Some(sh_d) = self.fusable(x, mu)
                    && let InstData::Binary { op: BinaryOp::Ushr | BinaryOp::Sshr, args: [val, cnt] } = *self.f.inst(sh_d)
                {
                    shift_cand = Some((None, sh_d, val, cnt, ty));
                } else if let Some(tr_d) = self.fusable(x, mu)
                    && let InstData::Unary { op: UnaryOp::Trunc, arg: wide, .. } = *self.f.inst(tr_d)
                    && let wty = self.ty(wide)
                    && matches!(wty, Type::I32 | Type::I64)
                    && let Some(sh_d) = self.fusable(wide, tr_d)
                    && let InstData::Binary { op: BinaryOp::Ushr | BinaryOp::Sshr, args: [val, cnt] } = *self.f.inst(sh_d)
                {
                    shift_cand = Some((Some(tr_d), sh_d, val, cnt, wty));
                }
                if let Some((tr_d, sh_d, val, cnt, wty)) = shift_cand {
                    if let Some(td) = tr_d {
                        self.fuse(td);
                    }
                    self.fuse(sh_d);
                    self.consume(m);
                    let count = self.shift_count(cnt, sh_d, wty.bits());
                    if let Some(c) = self.iconst(count) {
                        self.consume(count);
                        let bit = (c % u64::from(wty.bits())) as u8;
                        let rn = self.reg(val);
                        if matches!(bit, 7 | 15 | 31 | 63) {
                            self.emit(MInst::Test { sz: Sz::from_bits(u32::from(bit) + 1), rn, rm: rn });
                            return Cc::S;
                        } else if bit < 7 {
                            self.emit(MInst::TestImm { sz: Sz::B, rn, imm: 1 << bit });
                            return Cc::Ne;
                        } else {
                            self.emit(MInst::BtImm { rn, bit });
                            return Cc::B;
                        }
                    } else {
                        let rn = self.reg(val);
                        let rm = self.reg(count);
                        self.emit(MInst::Bt { sz: nat_sz(wty), rn, rm });
                        return Cc::B;
                    }
                }
            }
            // Narrow `test [mem], imm` to a single byte lane `k ∈ 0..7` (`testb [mem+k], imm8`)
            // or the high 32-bit dword (`testl [mem+4], imm32`) when `ZF` is the only consumer.
            let mem_test = if mask_bits == 0 {
                Some((Sz::B, 0i32, 0i32))
            } else {
                let k = mask_bits.trailing_zeros() / 8;
                if (mask_bits & !(0xFFu64 << (k * 8))) == 0 {
                    Some((Sz::B, ((mask_bits >> (k * 8)) & 0xFF) as i32, k as i32))
                } else if mask_bits <= u64::from(u32::MAX) && ty.bits() >= 32 {
                    Some((Sz::L, mask_bits as i32, 0))
                } else if ty == Type::I64 && (mask_bits & 0xFFFF_FFFF) == 0 {
                    Some((Sz::L, (mask_bits >> 32) as u32 as i32, 4))
                } else {
                    self.imm(m).map(|imm| (nat_sz(ty), imm, 0))
                }
            };
            if let Some(mask) = mask
                && let Some((sz, imm, extra_off)) = mem_test
                && self.c.inst_color[mask.index()] == self.c.inst_color[at.index()]
                && let Some(mem) = self.mem_operand_at(x, mask, ty, extra_off)
            {
                self.consume(m);
                self.emit(MInst::TestMemImm { sz, mem, imm });
                return Cc::Ne;
            }
            if mask_bits.is_power_of_two() && (mask_bits > 255 || mask_bits == 0x80) {
                self.consume(m);
                let rn = self.reg(x);
                let bit = mask_bits.trailing_zeros() as u8;
                if matches!(bit, 7 | 15 | 31 | 63) {
                    self.emit(MInst::Test { sz: Sz::from_bits(u32::from(bit) + 1), rn, rm: rn });
                    return Cc::S;
                }
                self.emit(MInst::BtImm { rn, bit });
                return Cc::B;
            }
            let reg_test = if mask_bits <= 255 {
                Some((Sz::B, mask_bits as i32))
            } else if mask_bits <= u64::from(u32::MAX) && ty.bits() >= 32 {
                Some((Sz::L, mask_bits as i32))
            } else {
                self.imm(m).map(|imm| (nat_sz(ty), imm))
            };
            if let Some((sz, imm)) = reg_test {
                self.consume(m);
                let rn = self.reg(x);
                self.emit(MInst::TestImm { sz, rn, imm });
                return Cc::Ne;
            }
        }
        // Wave 9.1: `(val & (1 << cnt)) != 0` -> `bt val, cnt` (`Cc::B`)
        // (`wave9_bt_hoist_fallthrough_const.lean` §1).
        if matches!(ty, Type::I32 | Type::I64) && let Some(mu) = mask {
            for (val, shl_v) in [(x, m), (m, x)] {
                if let Some(sh_d) = self.fusable(shl_v, mu)
                    && let InstData::Binary { op: BinaryOp::Ishl, args: [one, cnt] } = *self.f.inst(sh_d)
                    && self.iconst(one) == Some(1)
                {
                    self.fuse(sh_d);
                    self.consume(one);
                    let count = self.shift_count(cnt, sh_d, ty.bits());
                    if let Some(c) = self.iconst(count) {
                        self.consume(count);
                        let bit = (c % u64::from(ty.bits())) as u8;
                        let rn = self.reg(val);
                        if matches!(bit, 7 | 15 | 31 | 63) {
                            self.emit(MInst::Test { sz: Sz::from_bits(u32::from(bit) + 1), rn, rm: rn });
                            return Cc::S;
                        } else if bit < 7 {
                            self.emit(MInst::TestImm { sz: Sz::B, rn, imm: 1 << bit });
                            return Cc::Ne;
                        } else {
                            self.emit(MInst::BtImm { rn, bit });
                            return Cc::B;
                        }
                    } else {
                        let rn = self.reg(val);
                        let rm = self.reg(count);
                        self.emit(MInst::Bt { sz: nat_sz(ty), rn, rm });
                        return Cc::B;
                    }
                }
            }
        }
        // Both are read where the flags are set, perhaps after the mask.
        if let Some(mask) = mask && self.c.inst_color[mask.index()] == self.c.inst_color[at.index()] {
            for (reg, loaded) in [(x, m), (m, x)] {
                if self.fusable(loaded, mask).is_some_and(|d| matches!(self.f.inst(d), InstData::Load { ty: lty, .. } if *lty == ty)) {
                    let rn = self.reg(reg);
                    let mem = self.mem_operand(loaded, mask, ty).unwrap();
                    self.emit(MInst::TestMem { sz: nat_sz(ty), rn, mem });
                    return Cc::Ne;
                }
            }
        }
        let rn = self.reg(x);
        let rm = self.reg(m);
        self.emit(MInst::Test { sz: nat_sz(ty), rn, rm });
        Cc::Ne
    }

    /// Test the flags of a locked update when the old value is consumed
    /// only by its adjacent comparison (Arc clone and last-reference drop),
    /// or a locked compare-exchange compared directly against its expected
    /// value (reusing `ZF` set by `lock cmpxchg`).
    fn atomic_cmp_flags(&mut self, cc: IntCC, old: Value, rhs: Value, cmp: Inst) -> Option<Cc> {
        let f = self.f;
        let old = f.resolve(old);
        let d = f.value_inst(old)?;
        if let InstData::AtomicCas { ty, addr, expected, replacement, .. } = *f.inst(d) {
            if !ty.is_int() || ty == Type::I128 || !matches!(cc, IntCC::Eq | IntCC::Ne) {
                return None;
            }
            if self.c.uses[old.index()] != 1 || self.c.fused[d.index()] {
                return None;
            }
            let rhs_r = f.resolve(rhs);
            let exp_r = f.resolve(expected);
            let same_expected = rhs_r == exp_r || (self.iconst(rhs_r).is_some() && self.iconst(rhs_r) == self.iconst(exp_r));
            if !same_expected {
                return None;
            }
            let preceding = &f.block_insts(Block(self.cur_block))[..self.cur_pos];
            if preceding.iter().rev().find(|&&i| i != cmp && !matches!(f.inst(i), InstData::Iconst { .. })) != Some(&d) {
                return None;
            }
            self.fuse(d);
            self.consume(rhs);
            let rexp = self.reg(expected);
            let rnew = self.reg(replacement);
            let mem = self.amode(addr, 0, d);
            self.emit(MInst::Mov { rd: rr(RAX), rm: rexp });
            self.emit(MInst::LockCmpxchg { sz: nat_sz(ty), mem, rnew });
            return Some(int_cc(cc));
        }
        let InstData::AtomicRmw { op, addr, value, ty, .. } = *f.inst(d) else { return None };
        if self.c.uses[old.index()] != 1 || self.c.fused[d.index()] {
            return None;
        }
        let imm = self.imm(value)?;
        let k = self.iconst(rhs)?;
        let sign = 1u64 << (ty.bits() - 1);
        let (op, flags) = match op {
            // old - k is zero exactly when old == k.
            AtomicRmwOp::Sub if k == self.iconst(value)? && matches!(cc, IntCC::Eq | IntCC::Ne) => (AluOp::Sub, int_cc(cc)),
            // INC's signed LE means old + 1 <= 0. SF xor OF makes this
            // true exactly for negative old values, including wraparound.
            AtomicRmwOp::Add if imm == 1 => (AluOp::Add, match (cc, k) {
                (IntCC::Ugt, n) if n == sign - 1 => Cc::Le,
                (IntCC::Ule, n) if n == sign - 1 => Cc::G,
                (IntCC::Slt, 0) => Cc::Le,
                (IntCC::Sge, 0) => Cc::G,
                _ => return None,
            }),
            _ => return None,
        };
        // Sinking an RMW across even a plain load can change its value.
        let preceding = &f.block_insts(Block(self.cur_block))[..self.cur_pos];
        if preceding.iter().rev().find(|&&i| i != cmp && !matches!(f.inst(i), InstData::Iconst { .. })) != Some(&d) {
            return None;
        }
        self.fuse(d);
        self.consume(rhs);
        self.consume(value);
        let mem = self.amode(addr, 0, d);
        self.emit(MInst::AluMemImm { sz: nat_sz(ty), op, mem, imm, locked: true });
        Some(flags)
    }

    /// An unsigned comparison with the bound next to the sign bit only
    /// reads that bit: `x >u MAX` and `x >=u MIN` (the signed extremes) are
    /// `x <s 0`, `x <=u MAX` and `x <u MIN` are `x >=s 0`. Returns the
    /// condition to read after `test x, x`.
    fn sign_bit_test(&self, cc: IntCC, bound: Value) -> Option<Cc> {
        let bits = self.ty(bound).bits();
        if !matches!(bits, 8 | 16 | 32 | 64) {
            return None;
        }
        let k = self.iconst(bound)?;
        let min = 1u64 << (bits - 1);
        let k = if bits == 64 { k } else { k & ((1u64 << bits) - 1) };
        match cc {
            IntCC::Ugt if k == min - 1 => Some(Cc::S),
            IntCC::Uge if k == min => Some(Cc::S),
            IntCC::Ule if k == min - 1 => Some(Cc::Ns),
            IntCC::Ult if k == min => Some(Cc::Ns),
            _ => None,
        }
    }

    /// Emits a flag-setting comparison for `a cc b`; returns the condition.
    fn emit_icmp(&mut self, cc: IntCC, a: Value, b: Value, user: Option<Inst>, at: Inst) -> Cc {
        self.emit_icmp_ex(cc, a, b, user, at, false)
    }

    /// Emits a flag-setting comparison for `a cc b`. When `need_cf` is true,
    /// preserves the exact carry flag of `cmp a, b` (no endpoint narrowing or
    /// `test`-flag rewrites that alter `CF`).
    fn emit_icmp_ex(&mut self, cc: IntCC, a: Value, b: Value, user: Option<Inst>, at: Inst, need_cf: bool) -> Cc {
        let same_color = |me: &Self, d: Inst| me.c.inst_color[d.index()] == me.c.inst_color[at.index()];
        let (mut a, mut b, mut cc, mut user) = (a, b, cc, user);
        // Each pass peels one `x ^ y` or `x - y` tested against zero down to
        // its operands. A loop and not a call, so the stack stays flat
        // however long the chain is.
        loop {
            if self.iconst(a).is_some() && self.iconst(b).is_none() {
                std::mem::swap(&mut a, &mut b);
                cc = cc.swap();
            }
            if let Some(cmp) = user {
                if let Some(flags) = self.atomic_cmp_flags(cc, a, b, cmp) {
                    return flags;
                }
                if matches!(cc, IntCC::Eq | IntCC::Ne)
                    && let Some(flags) = self.atomic_cmp_flags(cc, b, a, cmp)
                {
                    return flags;
                }
            }
            // `(x & 1) ==/!= 1` is `(x & 1) !=/== 0` (`wave9_bt_hoist_fallthrough_const.lean` §1).
            if matches!(cc, IntCC::Eq | IntCC::Ne)
                && self.iconst(b) == Some(1)
                && let Some(u) = user
                && let Some(d) = self.fusable(a, u)
                && let InstData::Binary { op: BinaryOp::Band, args } = *self.f.inst(d)
                && (self.iconst(args[0]) == Some(1) || self.iconst(args[1]) == Some(1))
            {
                self.fuse(d);
                self.consume(b);
                let set = self.masked_nonzero(args, Some(d), at);
                return if cc == IntCC::Eq { set } else { set.invert() };
            }
            // (x & y) ==/!= 0: test
            if matches!(cc, IntCC::Eq | IntCC::Ne) && self.iconst(b) == Some(0) {
                if let Some(u) = user
                    && let Some(zero) = self.ptest_zero(a, u)
                {
                    self.consume(b);
                    return if cc == IntCC::Eq { zero } else { zero.invert() };
                }
                if let Some(u) = user
                    && let Some(d) = self.fusable(a, u)
                    && let InstData::Binary { op: BinaryOp::Band, args } = *self.f.inst(d)
                {
                    self.fuse(d);
                    self.consume(b);
                    let set = self.masked_nonzero(args, Some(d), at);
                    return if cc == IntCC::Eq { set.invert() } else { set };
                }
                if let Some(u) = user
                    && let Some(set) = self.shifted_zero(a, u, at)
                {
                    self.consume(b);
                    return if cc == IntCC::Eq { set.invert() } else { set };
                }
                // (x ^ y) ==/!= 0 and (x - y) ==/!= 0: cmp x, y
                if let Some(u) = user
                    && let Some(d) = self.fusable(a, u)
                    && let InstData::Binary { op: BinaryOp::Bxor | BinaryOp::Isub, args } = *self.f.inst(d)
                {
                    self.fuse(d);
                    self.consume(b);
                    (a, b, user) = (args[0], args[1], Some(d));
                    continue;
                }
                // Re-emitting a multi-use compare in the same block: when the mask
                // has no user besides the compare itself (uses == 2 after
                // `cond_flags` bumped it), test its operands directly so the final
                // user can still fuse the mask and `machine_dce` drops the duplicate.
                let av = self.f.resolve(a);
                if user.is_none()
                    && let Some(d) = self.f.value_inst(av)
                    && self.c.inst_block[d.index()] == self.c.inst_block[at.index()]
                    && self.c.uses[av.index()] == 2
                    && !self.c.fused[d.index()]
                    && self.c.hoist_to[d.index()] == NONE
                    && let InstData::Binary { op: BinaryOp::Band, args } = *self.f.inst(d)
                {
                    self.consume(a);
                    self.consume(b);
                    for arg in args {
                        let arg = self.f.resolve(arg);
                        self.c.uses[arg.index()] += 1;
                    }
                    let set = self.masked_nonzero(args, None, at);
                    return if cc == IntCC::Eq { set.invert() } else { set };
                }
            }
            break;
        }
        let ty = self.ty(a);
        let sz = nat_sz(ty);
        if let Some(imm) = self.imm(b) {
            self.consume(b);
            let for_cmov = matches!(self.f.inst(at), InstData::Select { .. } | InstData::Binary { op: BinaryOp::Iadd, .. });
            // Narrow `icmp(uext(x: i8|i16) -> i16|i32|i64, imm)` when `0 <= imm <= mask(src_ty)`
            // (`wave8_narrow_forward_and_bits.lean` §1): avoids `movzbl`/`movzwl` and
            // unlocks `cmp [mem], imm8/imm16` load fusion.
            if matches!(ty, Type::I16 | Type::I32 | Type::I64)
                && imm >= 0
                && let Some(u) = user
                && let Some(ext_d) = self.fusable(a, u)
                && let InstData::Unary { op: UnaryOp::Uext, arg: src, .. } = *self.f.inst(ext_d)
                && let src_ty = self.ty(src)
                && matches!(src_ty, Type::I8 | Type::I16)
                && src_ty.bits() < ty.bits()
                && (imm as u64) <= src_ty.mask()
            {
                let narrow_cc = match cc {
                    IntCC::Eq | IntCC::Ne | IntCC::Ult | IntCC::Ule | IntCC::Ugt | IntCC::Uge => Some(cc),
                    IntCC::Slt if !need_cf => Some(IntCC::Ult),
                    IntCC::Sle if !need_cf => Some(IntCC::Ule),
                    IntCC::Sgt if !need_cf => Some(IntCC::Ugt),
                    IntCC::Sge if !need_cf => Some(IntCC::Uge),
                    _ => None,
                };
                if let Some(ncc) = narrow_cc {
                    let nsz = nat_sz(src_ty);
                    let (ncc, nimm) = if !need_cf && nsz == Sz::W {
                        match (ncc, imm) {
                            (IntCC::Ult, 128) if self.c.opt_size || !for_cmov => (IntCC::Ule, 127),
                            (IntCC::Uge, 128) if self.c.opt_size || !for_cmov => (IntCC::Ugt, 127),
                            _ => (ncc, imm),
                        }
                    } else {
                        (ncc, imm)
                    };
                    if let Some(load_d) = self.fusable(src, ext_d)
                        && let InstData::Load { ty: lty, addr, offset, .. } = *self.f.inst(load_d)
                        && lty == src_ty
                        && same_color(self, load_d)
                    {
                        self.fuse(ext_d);
                        self.fuse(load_d);
                        let mem = self.amode(addr, offset as i64, load_d);
                        self.emit(MInst::CmpMemImm { sz: nsz, mem, imm: nimm });
                        return int_cc(ncc);
                    }
                    self.fuse(ext_d);
                    let rn = self.reg(src);
                    if nimm == 0 {
                        self.emit(MInst::Test { sz: nsz, rn, rm: rn });
                        return match ncc {
                            IntCC::Ule if !need_cf => Cc::E,
                            IntCC::Ugt if !need_cf => Cc::Ne,
                            _ => int_cc(ncc),
                        };
                    }
                    if !need_cf {
                        let test_cc = match (ncc, nimm) {
                            (IntCC::Ult, 1) => Some(Cc::E),
                            (IntCC::Uge, 1) => Some(Cc::Ne),
                            _ => None,
                        };
                        if let Some(c) = test_cc {
                            self.emit(MInst::Test { sz: nsz, rn, rm: rn });
                            return c;
                        }
                    }
                    self.emit(MInst::CmpImm { sz: nsz, rn, imm: nimm });
                    return int_cc(ncc);
                }
            }
            let simm = match sz {
                Sz::B => i32::from(imm as i8),
                Sz::W => i32::from(imm as i16),
                Sz::L | Sz::Q => imm,
            };
            // Compare against the adjacent endpoint when that turns an
            // imm32/imm16 into a sign-extended imm8. Don't cross the sign bit
            // of an i8 comparison (already a one-byte immediate), and skip when
            // the caller needs the exact carry flag (`add_with_carry`).
            let (cc, imm, simm) = if !need_cf && sz != Sz::B {
                match (cc, simm) {
                    (IntCC::Ult, 128) if self.c.opt_size || !for_cmov => (IntCC::Ule, 127, 127),
                    (IntCC::Uge, 128) if self.c.opt_size || !for_cmov => (IntCC::Ugt, 127, 127),
                    (IntCC::Slt, 128) => (IntCC::Sle, 127, 127),
                    (IntCC::Sge, 128) => (IntCC::Sgt, 127, 127),
                    (IntCC::Ule, -129) => (IntCC::Ult, -128, -128),
                    (IntCC::Ugt, -129) => (IntCC::Uge, -128, -128),
                    (IntCC::Sle, -129) => (IntCC::Slt, -128, -128),
                    (IntCC::Sgt, -129) => (IntCC::Sge, -128, -128),
                    _ => (cc, imm, simm),
                }
            } else {
                (cc, imm, simm)
            };
            // cmp [mem], imm
            if let Some(u) = user
                && let Some(d) = self.fusable(a, u)
                && let InstData::Load { ty: lty, addr, offset, .. } = *self.f.inst(d)
                && lty == ty
                && same_color(self, d)
            {
                self.fuse(d);
                let mem = self.amode(addr, offset as i64, d);
                self.emit(MInst::CmpMemImm { sz, mem, imm });
                return int_cc(cc);
            }
            let rn = self.reg(a);
            if imm == 0 {
                self.emit(MInst::Test { sz, rn, rm: rn });
                return match cc {
                    IntCC::Slt => Cc::S,
                    IntCC::Sge => Cc::Ns,
                    IntCC::Ule if !need_cf => Cc::E,
                    IntCC::Ugt if !need_cf => Cc::Ne,
                    _ => int_cc(cc),
                };
            }
            if !need_cf {
                let test_cc = match (cc, simm) {
                    (IntCC::Ult, 1) => Some(Cc::E),
                    (IntCC::Uge, 1) => Some(Cc::Ne),
                    (IntCC::Slt, 1) => Some(Cc::Le),
                    (IntCC::Sge, 1) => Some(Cc::G),
                    (IntCC::Sle, -1) => Some(Cc::S),
                    (IntCC::Sgt, -1) => Some(Cc::Ns),
                    _ => None,
                };
                if let Some(c) = test_cc {
                    self.emit(MInst::Test { sz, rn, rm: rn });
                    return c;
                }
                if let Some(sign) = self.sign_bit_test(cc, b) {
                    self.emit(MInst::Test { sz, rn, rm: rn });
                    return sign;
                }
            }
            self.emit(MInst::CmpImm { sz, rn, imm });
            return int_cc(cc);
        }
        // A 64-bit bound next to the sign bit has no immediate form:
        // `movabs r, i64::MAX; cmp x, r; ja` is `test x, x; js`.
        if !need_cf && let Some(sign) = self.sign_bit_test(cc, b) {
            self.consume(b);
            let rn = self.reg(a);
            self.emit(MInst::Test { sz, rn, rm: rn });
            return sign;
        }
        // Either input can use the memory operand. Reverse the condition
        // when the left input is loaded so flags retain their IR meaning.
        if let Some(u) = user {
            for (reg, loaded, condition) in [(a, b, cc), (b, a, cc.swap())] {
                if let Some(d) = self.fusable(loaded, u)
                    && let InstData::Load { ty: lty, addr, offset, .. } = *self.f.inst(d)
                    && lty == ty
                    && same_color(self, d)
                {
                    let rn = self.reg(reg);
                    self.fuse(d);
                    let mem = self.amode(addr, offset as i64, d);
                    self.emit(MInst::CmpMem { sz, rn, mem });
                    return int_cc(condition);
                }
            }
        }
        let rn = self.reg(a);
        let rm = self.reg(b);
        self.emit(MInst::Cmp { sz, rn, rm });
        int_cc(cc)
    }

    /// `ucomis` for `a cc b`; returns the condition.
    fn emit_fcmp(&mut self, cc: FloatCC, a: Value, b: Value, user: Option<Inst>, at: Inst) -> Cc {
        // `abs(x) < +inf` is exactly the IEEE finiteness predicate. Dropping
        // the sign bit (by doubling modulo 2^32) and comparing against
        // the doubled first infinite encoding rejects both infinities and
        // every NaN payload.
        // This avoids materializing the absolute-value mask and infinity
        // constant. PEXTRD is available with AVX2.
        if self.c.avx2 && let Some(u) = user {
            let pair = match cc {
                FloatCC::Lt => Some((a, b)),
                FloatCC::Gt => Some((b, a)),
                _ => None,
            };
            if let Some((abs, inf)) = pair
                && let Some(d) = self.fusable(abs, u)
                && let InstData::Unary { op: UnaryOp::Fabs, ty, arg } = *self.f.inst(d)
                // A computed floating result can have a long dependency
                // chain ending here; keep it in the FP domain. The integer
                // classification pays for itself on incoming/loaded data.
                && (matches!(self.f.value_def(self.f.resolve(arg)), ValueDef::Param(_, _))
                    || matches!(self.f.value_inst_data(arg), Some(InstData::Load { .. })))
                && let Some((bits, _)) = self.fconst_bits(inf)
                && matches!((ty, bits), (Type::F32, 0x7f80_0000) | (Type::F64, 0x7ff0_0000_0000_0000))
            {
                self.fuse(d);
                self.consume(inf);
                let x = self.reg(arg);
                let hi = self.new_int();
                if ty == Type::F64 {
                    self.emit(MInst::VExtr { size: 2, rd: hi, rn: x, lane: 1 });
                } else {
                    self.emit(MInst::XmmToGpr { sz: Sz::L, rd: hi, rn: x });
                }
                let signless = self.new_int();
                self.emit(MInst::Alu { op: AluOp::Add, sz: Sz::L, flags: false, rd: signless, rn: hi, rm: hi });
                let bound = if ty == Type::F64 { 0xffe0_0000u32 } else { 0xff00_0000u32 };
                self.emit(MInst::CmpImm { sz: Sz::L, rn: signless, imm: bound as i32 });
                return Cc::B;
            }
        }
        // `x == x` / `x != x` only test for NaN (`PF`): one `jnp`/`jp` or
        // `setnp`/`setp` instead of the two-flag `FEq`/`FNe` sequences.
        let cc = if self.f.resolve(a) == self.f.resolve(b) {
            match cc {
                FloatCC::Eq => FloatCC::Ord,
                FloatCC::Ne => FloatCC::Uno,
                _ => cc,
            }
        } else {
            cc
        };
        let ty = self.ty(a);
        if ty != Type::F16
            && let Some(u) = user
        {
            let same_color = |me: &Self, d: Inst| me.c.inst_color[d.index()] == me.c.inst_color[at.index()];
            let sym = matches!(cc, FloatCC::Eq | FloatCC::Ne | FloatCC::Ord | FloatCC::Uno);
            let (lhs, rhs, c) = match cc {
                FloatCC::Eq => (a, b, Cc::FEq),
                FloatCC::Ne => (a, b, Cc::FNe),
                FloatCC::Gt => (a, b, Cc::A),
                FloatCC::Ge => (a, b, Cc::Ae),
                FloatCC::Lt => (b, a, Cc::A),
                FloatCC::Le => (b, a, Cc::Ae),
                FloatCC::Ord => (a, b, Cc::Np),
                FloatCC::Uno => (a, b, Cc::P),
            };
            let pairs: &[(Value, Value)] = if sym { &[(lhs, rhs), (rhs, lhs)] } else { &[(lhs, rhs)] };
            for &(reg_v, mem_v) in pairs {
                if self.f.resolve(reg_v) != self.f.resolve(mem_v)
                    && let Some(d) = self.fusable(mem_v, u)
                    && let InstData::Load { ty: lty, addr, offset, .. } = *self.f.inst(d)
                    && lty == ty
                    && same_color(self, d)
                {
                    let rn = self.reg(reg_v);
                    self.fuse(d);
                    let mem = self.amode(addr, offset as i64, d);
                    self.emit(MInst::FCmpMem { sz: fsz(ty), rn, mem });
                    return c;
                }
            }
        }
        let mut ra = self.reg(a);
        let mut rb = self.reg(b);
        let sz = if ty == Type::F16 {
            ra = self.promote_f16(ra);
            rb = self.promote_f16(rb);
            FSz::S
        } else {
            fsz(ty)
        };
        let (rn, rm, c) = match cc {
            FloatCC::Eq => (ra, rb, Cc::FEq),
            FloatCC::Ne => (ra, rb, Cc::FNe),
            FloatCC::Gt => (ra, rb, Cc::A),
            FloatCC::Ge => (ra, rb, Cc::Ae),
            FloatCC::Lt => (rb, ra, Cc::A),
            FloatCC::Le => (rb, ra, Cc::Ae),
            FloatCC::Ord => (ra, rb, Cc::Np),
            FloatCC::Uno => (ra, rb, Cc::P),
        };
        self.emit(MInst::FCmp { sz, rn, rm });
        c
    }

    /// For a tagged pointer, rol(x, 16) puts the tag in the low word and
    /// leaves the payload one logical shift away. Keep that shift on the
    /// matching edge, where it replaces a movabs and an and.
    fn rotate_tag(&mut self, cmp: Inst, cc: IntCC, [mut tag, mut k]: [Value; 2], branch: Inst) -> Option<Cc> {
        let f = self.f;
        let InstData::Brif { then_dest, else_dest, .. } = *f.inst(branch) else { return None };
        let hit = match cc {
            IntCC::Eq => then_dest.block,
            IntCC::Ne => else_dest.block,
            _ => return None,
        };
        if self.ty(tag) != Type::I64 {
            return None;
        }
        if self.iconst(tag).is_some() {
            std::mem::swap(&mut tag, &mut k);
        }
        let shift = self.fusable(tag, cmp)?;
        let InstData::Binary { op: BinaryOp::Ushr, args: [x, n] } = *f.inst(shift) else { return None };
        let imm = u16::try_from(self.iconst(k)?).ok()?;
        if self.iconst(n) != Some(48)
            || self.c.in_edges[hit.index()] != 1
            || self.mblock(hit) <= self.mblock(Block(self.cur_block))
        {
            return None;
        }

        // Only carry the rotate into a later block that immediately masks
        // the same value for a memory address. Leave shared or hoisted
        // constants alone.
        let &band = f.block_insts(hit).iter().find(|&&i| !matches!(f.inst(i), InstData::Iconst { .. }))?;
        let InstData::Binary { op: BinaryOp::Band, args: [a, b] } = *f.inst(band) else { return None };
        let mask = if f.resolve(a) == f.resolve(x) {
            b
        } else if f.resolve(b) == f.resolve(x) {
            a
        } else {
            return None;
        };
        let payload = f.first_result(band).index();
        if self.c.uses[payload] != 1 || self.c.other_uses[payload] != 0 || self.iconst(mask) != Some(u64::MAX >> 16) {
            return None;
        }
        self.fusable(mask, band)?;

        self.fuse(shift);
        self.consume(n);
        self.consume(k);
        let rn = self.reg(x);
        let rotated = self.new_int();
        self.emit(MInst::ShiftImm { op: ShOp::Rol, sz: Sz::Q, rd: rotated, rn, amt: 16 });
        self.emit(MInst::CmpImm { sz: Sz::W, rn: rotated, imm: i32::from(imm) });
        self.c.rotated_payloads.insert(band, rotated);
        Some(int_cc(cc))
    }

    /// Sets flags for a select/branch condition value; returns the condition
    /// that is true when `cond` is nonzero.
    fn cond_flags(&mut self, cond: Value, user: Inst) -> Cc {
        if let Some(zero) = self.ptest_zero(cond, user) {
            return zero.invert();
        }
        // `brif (atomic_cas(..., expected = 0, ...))`: `lock cmpxchg` sets
        // ZF=1 iff `old == 0`, so `old != 0` is `Cc::Ne` without `test al, al`.
        {
            let cv = self.f.resolve(cond);
            if self.c.uses[cv.index()] == 1
                && let Some(d) = self.f.value_inst(cv)
                && !self.c.fused[d.index()]
                && let InstData::AtomicCas { ty, addr, expected, replacement, .. } = *self.f.inst(d)
                && ty.is_int()
                && ty != Type::I128
                && self.iconst(expected) == Some(0)
            {
                let preceding = &self.f.block_insts(Block(self.cur_block))[..self.cur_pos];
                if preceding.iter().rev().find(|&&i| !matches!(self.f.inst(i), InstData::Iconst { .. })) == Some(&d) {
                    self.fuse(d);
                    let rexp = self.reg(expected);
                    let rnew = self.reg(replacement);
                    let mem = self.amode(addr, 0, d);
                    self.emit(MInst::Mov { rd: rr(RAX), rm: rexp });
                    self.emit(MInst::LockCmpxchg { sz: nat_sz(ty), mem, rnew });
                    return Cc::Ne;
                }
            }
        }
        if let Some(d) = self.fusable(cond, user) {
            match *self.f.inst(d) {
                InstData::Icmp { cc, args } => {
                    self.fuse(d);
                    if let Some(flags) = self.rotate_tag(d, cc, args, user) {
                        return flags;
                    }
                    return self.emit_icmp(cc, args[0], args[1], Some(d), user);
                }
                InstData::Fcmp { cc, args } => {
                    self.fuse(d);
                    return self.emit_fcmp(cc, args[0], args[1], Some(d), user);
                }
                InstData::Binary { op: BinaryOp::Band, args } => {
                    self.fuse(d);
                    return self.masked_nonzero(args, Some(d), user);
                }
                // Wave 31 Pillar 3 (`wave31_forge_zero_risk.lean` T22–T24, G3.1–G3.3, G3.6):
                // `bxor(cmp, 1)` for a fusable or in-block `Icmp`/`Fcmp`: invert flags
                // directly instead of `setcc; cmp v, 1` (exact for NaN via `Cc::invert()`).
                InstData::Binary { op: BinaryOp::Bxor, args: [x, y] }
                    if self.ty(x).bits() <= 64 && (self.iconst(y) == Some(1) || self.iconst(x) == Some(1)) =>
                {
                    let (v, one) = if self.iconst(y) == Some(1) { (x, y) } else { (y, x) };
                    if let Some(vi) = self.fusable(v, d) {
                        match *self.f.inst(vi) {
                            InstData::Icmp { cc, args } => {
                                self.fuse(d);
                                self.fuse(vi);
                                self.consume(one);
                                return self.emit_icmp(cc.inverse(), args[0], args[1], Some(vi), user);
                            }
                            InstData::Fcmp { cc, args } => {
                                self.fuse(d);
                                self.fuse(vi);
                                self.consume(one);
                                return self.emit_fcmp(cc, args[0], args[1], Some(vi), user).invert();
                            }
                            _ => {}
                        }
                    }
                    let vr = self.f.resolve(v);
                    if let Some(vi) = self.f.value_inst(vr)
                        && self.c.inst_block[vi.index()] == self.c.inst_block[user.index()]
                        && !self.c.fused[vi.index()]
                    {
                        match *self.f.inst(vi) {
                            InstData::Icmp { cc, args } if self.ty(args[0]).bits() <= 64 => {
                                self.fuse(d);
                                self.consume(one);
                                self.consume(v);
                                for a in args {
                                    let a = self.f.resolve(a);
                                    self.c.uses[a.index()] += 1;
                                }
                                return self.emit_icmp(cc.inverse(), args[0], args[1], None, user);
                            }
                            InstData::Fcmp { cc, args } => {
                                self.fuse(d);
                                self.consume(one);
                                self.consume(v);
                                for a in args {
                                    let a = self.f.resolve(a);
                                    self.c.uses[a.index()] += 1;
                                }
                                return self.emit_fcmp(cc, args[0], args[1], None, user).invert();
                            }
                            _ => {}
                        }
                    }
                    self.fuse(d);
                    return self.emit_icmp(IntCC::Ne, x, y, Some(d), user);
                }
                // `x ^ y` and `x - y` are nonzero just where `x != y`: a
                // `cmp` that keeps both inputs and can read one from memory.
                InstData::Binary { op: BinaryOp::Bxor | BinaryOp::Isub, args } if self.ty(args[0]).bits() <= 64 => {
                    self.fuse(d);
                    return self.emit_icmp(IntCC::Ne, args[0], args[1], Some(d), user);
                }
                InstData::Load { ty, addr, offset, .. }
                    if ty.is_int()
                        && ty.bits() <= 64
                        && self.c.inst_color[d.index()] == self.c.inst_color[user.index()] =>
                {
                    self.fuse(d);
                    let mem = self.amode(addr, offset as i64, d);
                    self.emit(MInst::CmpMemImm { sz: nat_sz(ty), mem, imm: 0 });
                    return Cc::Ne;
                }
                _ => {}
            }
        }
        // A compare in this block with other uses: compare again here rather
        // than test its 0/1 value.
        let cv = self.f.resolve(cond);
        if let Some(d) = self.f.value_inst(cv)
            && self.c.inst_block[d.index()] == self.c.inst_block[user.index()]
            && !self.c.fused[d.index()]
        {
            match *self.f.inst(d) {
                InstData::Icmp { cc, args } if self.ty(args[0]).bits() <= 64 => {
                    for a in args {
                        let a = self.f.resolve(a);
                        self.c.uses[a.index()] += 1;
                    }
                    self.consume(cond);
                    return self.emit_icmp(cc, args[0], args[1], None, user);
                }
                InstData::Fcmp { cc, args } => {
                    for a in args {
                        let a = self.f.resolve(a);
                        self.c.uses[a.index()] += 1;
                    }
                    self.consume(cond);
                    return self.emit_fcmp(cc, args[0], args[1], None, user);
                }
                InstData::Binary { op: BinaryOp::Band, args }
                    if self.ty(args[0]).bits() <= 64
                        && self.c.non_cond_uses[cv.index()] == 0
                        && self.c.hoist_to[d.index()] == NONE =>
                {
                    for a in args {
                        let a = self.f.resolve(a);
                        self.c.uses[a.index()] += 1;
                    }
                    self.consume(cond);
                    return self.masked_nonzero(args, None, user);
                }
                _ => {}
            }
        }
        let sz = nat_sz(self.ty(cond));
        let r = self.reg(cond);
        self.emit(MInst::Test { sz, rn: r, rm: r });
        Cc::Ne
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
}

/// Folding addresses into vector instructions can extend the life of a
/// loop index past the add that advances it. Put that add after the last
/// vector read so allocation can update the index in place. Otherwise a
/// copy on the back edge can also cost a separate jump.
///
/// Work backwards through straight-line vector code and flag-dead adds.
/// Only the final load's base and index are candidates, and only one
/// dependency check scans the suffix. The listed vector ALU ops, pool
/// shuffles and stores between the add and the final load do not block sinking
/// the add; flag producers are never moved across their consumers, and the
/// relative order of memory accesses is unchanged.
fn sink_vector_updates(insts: &mut [MInst], locs: &mut [u64]) {
    let end = match insts {
        [body @ .., MInst::Jump { .. }] => body.len(),
        [body @ .., MInst::CmpImm { .. } | MInst::Cmp { .. }, MInst::CondBr { .. }] => body.len(),
        _ => return,
    };
    let mut last = None;
    for i in (0..end).rev() {
        match insts[i] {
            MInst::Load { op: LoadOp::V128 | LoadOp::V256 | LoadOp::V512, mem, .. }
            | MInst::VAluMem { mem, .. }
            | MInst::VexAluMem256 { mem, .. }
            | MInst::VexUnMem256 { mem, .. }
            | MInst::VUnMem { mem, .. }
            | MInst::EvexMem { mem, .. }
            | MInst::VpermbZeroConst { source: PermuteSrc::Mem(mem), .. }
            | MInst::EvexUnMem { mem, .. }
            | MInst::EvexBinMem { mem, .. }
            | MInst::EvexTernMem { mem, .. } => {
                last.get_or_insert((i, mem));
            }
            MInst::VAlu { .. } | MInst::VUn { .. } | MInst::VUnImm { .. } | MInst::VAluImm { .. } | MInst::VMov { .. }
            | MInst::VPsadbwZero { .. }
            | MInst::VexAlu256 { .. } | MInst::VexAluImm256 { .. } | MInst::VexAluPool256 { .. }
            | MInst::VexUn256 { .. } | MInst::VexUnImm256 { .. } | MInst::VexShiftImm256 { .. } | MInst::VexBlendv256 { .. }
            | MInst::Evex { .. } | MInst::EvexTern { .. }
            | MInst::EvexPoolBcst { .. } | MInst::EvexTernPoolBcst { .. }
            | MInst::Store { .. } | MInst::StoreImm { .. } => {}
            MInst::AluImm { op: AluOp::Add | AluOp::Sub, sz: Sz::Q, flags: false, rd, rn, .. }
                if rd.is_virtual() && rn.is_virtual() => {
                let Some((j, mem)) = last else { continue };
                let used = match mem {
                    AMode::Base { base, .. } => base == rn,
                    AMode::Index { base, index, .. } => base == rn || index == rn,
                    AMode::SlotIndex { index, .. } => index == rn,
                    _ => false,
                };
                if !used {
                    continue;
                }
                // The selected instructions above have no implicit GPR
                // operands. Keep the add before any use of its result
                // or redefinition of either register.
                for mi in &mut insts[i + 1..=j] {
                    let mut conflict = false;
                    mi.visit_operands(&[], &mut |r, k| {
                        conflict |= *r == rd || (*r == rn && k != forge_codegen::OperandKind::Use);
                    });
                    if conflict {
                        return;
                    }
                }
                insts[i..=j].rotate_left(1);
                if !locs.is_empty() {
                    locs[i..=j].rotate_left(1);
                }
                return;
            }
            _ => break,
        }
    }
}

fn is_sinkable_pure(mi: &MInst) -> Option<VReg> {
    match *mi {
        MInst::Alu { op, flags: false, rd, rn, rm, .. }
            if !matches!(op, AluOp::Adc | AluOp::Sbb) && rn.is_virtual() && rm.is_virtual() =>
        {
            rd.as_vreg()
        }
        MInst::AluImm { op, flags: false, rd, rn, .. }
            if !matches!(op, AluOp::Adc | AluOp::Sbb) && rn.is_virtual() =>
        {
            rd.as_vreg()
        }
        MInst::ShiftImm { rd, rn, .. } | MInst::Un { rd, rn, .. } | MInst::Ext { rd, rn, .. }
            if rn.is_virtual() =>
        {
            rd.as_vreg()
        }
        MInst::Mov { rd, rm } if rm.is_virtual() => rd.as_vreg(),
        MInst::LeaIndex { rd, index, .. } if index.is_virtual() => rd.as_vreg(),
        MInst::Lea { rd, mem, .. } => {
            let ok = match mem {
                AMode::Base { base, .. } => base.is_virtual(),
                AMode::Index { base, index, .. } => base.is_virtual() && index.is_virtual(),
                AMode::Slot { .. } => true,
                AMode::SlotIndex { index, .. } => index.is_virtual(),
                _ => false,
            };
            ok.then(|| rd.as_vreg()).flatten()
        }
        _ => None,
    }
}

fn has_live_in_flags(insts: &[MInst]) -> bool {
    for mi in insts {
        if mi.reads_flags() {
            return true;
        }
        if !mi.keeps_flags() {
            return false;
        }
    }
    false
}

/// Sink pure single-def register instructions from a conditional-branch block
/// into a single-predecessor successor when their result is only used there.
///
/// Moving such instructions past the branch avoids executing them on the other
/// path, shrinks their live ranges in the branching block, and lets two-address
/// operations (like pointer increments or shifts) update operands in place once
/// those operands are dead along the target edge. An empty block of a warm
/// edge takes two instructions or more: one does not pay for its jump.
fn sink_edge_insts(c: &mut LowerCtx) {
    let nb = c.mblocks.len();
    if nb < 2 || c.insts.is_empty() {
        return;
    }
    let mut id_to_idx = vec![NONE; c.num_mblock_ids as usize];
    for (li, mb) in c.mblocks.iter().enumerate() {
        id_to_idx[mb.id as usize] = li as u32;
    }
    let mut pred_count = vec![0u32; nb];
    pred_count[0] = 1;
    let mut has_candidate = false;
    for mb in &c.mblocks {
        if mb.start == mb.end {
            continue;
        }
        match c.insts[mb.end as usize - 1] {
            MInst::Jump { target } => {
                let s = id_to_idx[target as usize];
                if s != NONE {
                    pred_count[s as usize] += 1;
                }
            }
            MInst::CondBr { taken, not_taken, .. } => {
                for t in [taken, not_taken] {
                    let s = id_to_idx[t as usize];
                    if s != NONE {
                        pred_count[s as usize] += 1;
                    }
                }
                if taken != not_taken && mb.end - mb.start >= 2 {
                    has_candidate = true;
                }
            }
            MInst::CmpBr3 { eq, lt, gt } => {
                for t in [eq, lt, gt] {
                    let s = id_to_idx[t as usize];
                    if s != NONE {
                        pred_count[s as usize] += 1;
                    }
                }
            }
            MInst::Invoke { normal, pad, .. } => {
                for t in [normal, pad] {
                    let s = id_to_idx[t as usize];
                    if s != NONE {
                        pred_count[s as usize] += 1;
                    }
                }
            }
            MInst::JumpTable { start, len, .. } => {
                for &t in &c.jt_targets[start as usize..(start + len) as usize] {
                    let s = id_to_idx[t as usize];
                    if s != NONE {
                        pred_count[s as usize] += 1;
                    }
                }
            }
            _ => {}
        }
    }
    if !has_candidate {
        return;
    }
    // The branching blocks that hold an instruction to sink and a successor
    // to sink it into. The rest needs every operand of the function.
    let sinks_into = |c: &LowerCtx, p_li: usize, target: u32| -> Option<usize> {
        let si = id_to_idx[target as usize];
        let smb = c.mblocks.get(si as usize)?;
        (si as usize != p_li
            && pred_count[si as usize] == 1
            && smb.params.0 == smb.params.1
            && !has_live_in_flags(&c.insts[smb.start as usize..smb.end as usize]))
        .then_some(si as usize)
    };
    let mut branches: Vec<(usize, [Option<usize>; 2])> = Vec::new();
    for (li, mb) in c.mblocks.iter().enumerate() {
        let Some((MInst::CondBr { taken, not_taken, .. }, body)) = c.insts[mb.start as usize..mb.end as usize].split_last() else {
            continue;
        };
        if taken == not_taken || !body.iter().any(|mi| is_sinkable_pure(mi).is_some()) {
            continue;
        }
        let succs = [sinks_into(c, li, *taken), sinks_into(c, li, *not_taken)];
        if succs != [None, None] {
            branches.push((li, succs));
        }
    }
    if branches.is_empty() {
        return;
    }

    let nv = c.vreg_class.len();
    let mut total_uses = vec![0u32; nv];
    let mut def_count = vec![0u32; nv];
    // The one block that holds the uses of each register.
    const MANY: u32 = NONE - 1;
    let mut use_block = vec![NONE; nv];
    for (li, mb) in c.mblocks.iter().enumerate() {
        let mut count_use = |v: VReg| {
            total_uses[v.index()] += 1;
            let b = &mut use_block[v.index()];
            *b = if *b == NONE || *b == li as u32 { li as u32 } else { MANY };
        };
        for &p in &c.params_pool[mb.params.0 as usize..mb.params.1 as usize] {
            def_count[p.index()] += 1;
        }
        for i in mb.start as usize..mb.end as usize {
            c.insts[i].visit_operands(&c.call_infos, &mut |r, k| {
                if let Some(v) = r.as_vreg() {
                    match k {
                        forge_codegen::OperandKind::Use => count_use(v),
                        forge_codegen::OperandKind::Def | forge_codegen::OperandKind::EarlyDef => {
                            def_count[v.index()] += 1;
                        }
                    }
                }
            });
        }
        for &a in &c.args_pool[mb.args.0 as usize..mb.args.1 as usize] {
            count_use(a);
        }
    }
    // The first instruction to leave a block has all its uses in one of the
    // successors: without one, the block keeps them all.
    branches.retain(|&(li, succs)| {
        let mb = &c.mblocks[li];
        c.insts[mb.start as usize..mb.end as usize - 1].iter().filter_map(is_sinkable_pure).any(|rd| {
            def_count[rd.index()] == 1 && succs.iter().flatten().any(|&s| use_block[rd.index()] == s as u32)
        })
    });
    if branches.is_empty() {
        return;
    }

    let mut uses_in_p = vec![0u32; nv];
    let mut uses_in_p_after = vec![0u32; nv];
    let mut succ_uses = [vec![0u32; nv], vec![0u32; nv]];
    let mut p_written = vec![false; nv];
    let mut touched_mark = vec![false; nv];
    let mut touched: Vec<u32> = Vec::new();
    let mut removed = vec![false; c.insts.len()];
    let mut prepend: Vec<Vec<usize>> = vec![Vec::new(); nb];
    let mut any_sunk = false;
    let mut steps: Vec<(usize, VReg, usize)> = Vec::new();

    for (p_li, succs) in branches {
        if !prepend[p_li].is_empty() {
            continue;
        }
        let (p_start, p_end, p_args) = {
            let p_mb = &c.mblocks[p_li];
            (p_mb.start as usize, p_mb.end as usize, p_mb.args)
        };
        let s_idx = succs.map(|s| s.unwrap_or(usize::MAX));
        let eligible = succs.map(|s| s.is_some());
        let s_empty = succs.map(|s| s.is_some_and(|s| c.mblocks[s].end - c.mblocks[s].start == 1));
        let s_cold = succs.map(|s| s.is_some_and(|s| c.mblocks[s].cold));

        touched.clear();
        let mark = |v: VReg, touched_mark: &mut [bool], touched: &mut Vec<u32>| {
            let idx = v.index();
            if !touched_mark[idx] {
                touched_mark[idx] = true;
                touched.push(v.0);
            }
        };
        for i in p_start..p_end {
            c.insts[i].visit_operands(&c.call_infos, &mut |r, k| {
                if k == forge_codegen::OperandKind::Use
                    && let Some(v) = r.as_vreg()
                {
                    mark(v, &mut touched_mark, &mut touched);
                    uses_in_p[v.index()] += 1;
                }
            });
        }
        for &a in &c.args_pool[p_args.0 as usize..p_args.1 as usize] {
            mark(a, &mut touched_mark, &mut touched);
            uses_in_p[a.index()] += 1;
            uses_in_p_after[a.index()] += 1;
        }
        c.insts[p_end - 1].visit_operands(&c.call_infos, &mut |r, k| {
            if k == forge_codegen::OperandKind::Use
                && let Some(v) = r.as_vreg()
            {
                mark(v, &mut touched_mark, &mut touched);
                uses_in_p_after[v.index()] += 1;
            }
        });
        for t in 0..2 {
            if !eligible[t] {
                continue;
            }
            let (s_start, s_end, s_args) = {
                let smb = &c.mblocks[s_idx[t]];
                (smb.start as usize, smb.end as usize, smb.args)
            };
            for i in s_start..s_end {
                c.insts[i].visit_operands(&c.call_infos, &mut |r, k| {
                    if k == forge_codegen::OperandKind::Use
                        && let Some(v) = r.as_vreg()
                    {
                        mark(v, &mut touched_mark, &mut touched);
                        succ_uses[t][v.index()] += 1;
                    }
                });
            }
            for &a in &c.args_pool[s_args.0 as usize..s_args.1 as usize] {
                mark(a, &mut touched_mark, &mut touched);
                succ_uses[t][a.index()] += 1;
            }
        }

        let mut sunk_for: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
        let mut inputs: SmallVec<[VReg; 4]> = SmallVec::new();
        let mut distinct: SmallVec<[VReg; 4]> = SmallVec::new();
        for i in (p_start..p_end - 1).rev() {
            let mut sunk_target = None;
            if let Some(rd) = is_sinkable_pure(&c.insts[i])
                && def_count[rd.index()] == 1
                && total_uses[rd.index()] > 0
            {
                let target = if eligible[0] && total_uses[rd.index()] == succ_uses[0][rd.index()] {
                    Some(0)
                } else if eligible[1] && total_uses[rd.index()] == succ_uses[1][rd.index()] {
                    Some(1)
                } else {
                    None
                };
                if let Some(t) = target {
                    inputs.clear();
                    distinct.clear();
                    c.insts[i].visit_operands(&c.call_infos, &mut |r, k| {
                        if k == forge_codegen::OperandKind::Use
                            && let Some(v) = r.as_vreg()
                        {
                            inputs.push(v);
                            if !distinct.contains(&v) {
                                distinct.push(v);
                            }
                        }
                    });
                    if distinct.iter().all(|v| !p_written[v.index()]) {
                        let mut new_live = 0u32;
                        let mut breaks_interference = false;
                        for &u in &distinct {
                            let idx = u.index();
                            if total_uses[idx] == uses_in_p[idx] {
                                new_live += 1;
                            }
                            if uses_in_p_after[idx] > 0 || total_uses[idx] > uses_in_p[idx] + succ_uses[t][idx] {
                                breaks_interference = true;
                            }
                        }
                        if new_live <= 1
                            && (!s_empty[t] || s_cold[t] || !sunk_for[t].is_empty() || breaks_interference)
                        {
                            sunk_target = Some(t);
                        }
                    }
                }
            }
            if let Some(t) = sunk_target {
                removed[i] = true;
                sunk_for[t].push(i);
                any_sunk = true;
                for &u in &inputs {
                    let idx = u.index();
                    mark(u, &mut touched_mark, &mut touched);
                    uses_in_p[idx] -= 1;
                    succ_uses[t][idx] += 1;
                }
            } else {
                c.insts[i].visit_operands(&c.call_infos, &mut |r, k| {
                    if let Some(v) = r.as_vreg() {
                        mark(v, &mut touched_mark, &mut touched);
                        match k {
                            forge_codegen::OperandKind::Use => uses_in_p_after[v.index()] += 1,
                            forge_codegen::OperandKind::Def | forge_codegen::OperandKind::EarlyDef => {
                                p_written[v.index()] = true;
                            }
                        }
                    }
                });
            }
        }
        for t in 0..2 {
            // An empty edge block goes away when its parameter moves do. One
            // instruction would make it a block with a jump of its own, taken
            // on that path, to save as little on the other one. No other sunk
            // instruction depends on it: its inputs' only uses would be here.
            if s_empty[t] && !s_cold[t] && let [lone] = sunk_for[t][..] {
                removed[lone] = false;
                sunk_for[t].clear();
                if let Some(rd) = is_sinkable_pure(&c.insts[lone]) {
                    steps.push((p_li, rd, s_idx[1 - t]));
                }
            }
            if !sunk_for[t].is_empty() {
                let mut sunk = std::mem::take(&mut sunk_for[t]);
                compute_passed_last(c, s_idx[t], &mut sunk, &id_to_idx, &total_uses);
                prepend[s_idx[t]] = sunk;
            }
        }
        for &v in &touched {
            let idx = v as usize;
            touched_mark[idx] = false;
            uses_in_p[idx] = 0;
            uses_in_p_after[idx] = 0;
            succ_uses[0][idx] = 0;
            succ_uses[1][idx] = 0;
            p_written[idx] = false;
        }
    }

    if any_sunk {
        rebuild_sunk(c, &removed, &prepend);
    }
    // (Indices of the instructions change above, not the registers.)
    for (p_li, next, other) in steps {
        step_base(c, p_li, next, other, &id_to_idx, &pred_count);
    }
}

/// Rewrites the block instructions after `sink_edge_insts`.
fn rebuild_sunk(c: &mut LowerCtx, removed: &[bool], prepend: &[Vec<usize>]) {
    let dbg = !c.inst_locs.is_empty();
    let mut new_insts = Vec::with_capacity(c.insts.len());
    let mut new_locs = if dbg { Vec::with_capacity(c.inst_locs.len()) } else { Vec::new() };
    for (li, mb) in c.mblocks.iter_mut().enumerate() {
        let new_start = new_insts.len() as u32;
        for &src_i in prepend[li].iter().rev() {
            new_insts.push(c.insts[src_i]);
            if dbg {
                new_locs.push(c.inst_locs[src_i]);
            }
        }
        for i in mb.start as usize..mb.end as usize {
            if !removed[i] {
                new_insts.push(c.insts[i]);
                if dbg {
                    new_locs.push(c.inst_locs[i]);
                }
            }
        }
        mb.start = new_start;
        mb.end = new_insts.len() as u32;
    }
    c.insts = new_insts;
    if dbg {
        c.inst_locs = new_locs;
    }
}

/// Lets a loop step its pointer in place: with `next = base + k` computed in
/// block `p` for one edge only, the other edge (to block `other`) reads through
/// `next` as well, `k` lower.
///
/// ```text
///     lea  next, [base + 1]              movzx b, [base]
///     movzx b, [base]                    lea  next, [base + 1]
///     test b, b                          test b, b
///     jns  next char          =>         jns  next char
///     movzx c, [base + 1]                movzx c, [next]
///     lea  next2, [base + 2]             lea  next2, [next + 1]
/// ```
///
/// `base` then dies where `next` starts, and both take one register. Else the
/// shortest way through the loop copies `next` to `base`, in a block of its own
/// that it leaves by a jump. The same bytes are read, in the same order.
fn step_base(c: &mut LowerCtx, p: usize, next: VReg, other: usize, id_to_idx: &[u32], pred_count: &[u32]) {
    let l = c.loop_of.get(c.mblocks[p].ir_block as usize).copied().unwrap_or(NONE);
    if c.opt_size || l == NONE || other == usize::MAX {
        return;
    }
    let (start, end) = (c.mblocks[p].start as usize, c.mblocks[p].end as usize);
    let Some(at) = (start..end).find(|&i| is_sinkable_pure(&c.insts[i]) == Some(next)) else { return };
    let (base, k) = match c.insts[at] {
        MInst::AluImm { op: AluOp::Add, sz: Sz::Q, flags: false, rn, imm, .. } => (rn, imm),
        MInst::Lea { sz: Sz::Q, mem: AMode::Base { base, disp }, .. } => (base, disp),
        _ => return,
    };
    let Some(b) = base.as_vreg() else { return };
    // The place in `p` from which `next` is read: as late as the flags of the
    // branch allow, so that the reads before it keep `base`.
    let Some(from) = (at + 1..end).rev().find(|&i| !has_live_in_flags(&c.insts[i..end])) else { return };
    // What only the other edge leads to.
    let mut region: SmallVec<[usize; 16]> = SmallVec::new();
    region.push(other);
    let mut i = 0;
    while i < region.len() {
        let mb = &c.mblocks[region[i]];
        i += 1;
        let ts: [u32; 2] = match c.insts[mb.end as usize - 1] {
            MInst::Jump { target } => [target; 2],
            MInst::CondBr { taken, not_taken, .. } => [taken, not_taken],
            _ => continue,
        };
        for t in ts {
            let s = id_to_idx[t as usize];
            if s != NONE && pred_count[s as usize] == 1 && s as usize != p && !region.contains(&(s as usize)) {
                if region.len() == 16 {
                    return;
                }
                region.push(s as usize);
            }
        }
    }
    // All other uses of `base` are in the block that defines it: they come
    // before `p`, whatever the way back to them.
    let next_reg = Reg::from(next);
    let mut edits: SmallVec<[(usize, MInst); 8]> = SmallVec::new();
    for li in 0..c.mblocks.len() {
        let mb = &c.mblocks[li];
        let (s, e) = (mb.start as usize, mb.end as usize);
        let mut defines = c.params_pool[mb.params.0 as usize..mb.params.1 as usize].contains(&b);
        let passed = c.args_pool[mb.args.0 as usize..mb.args.1 as usize].contains(&b);
        let inside = li == p || region.contains(&li);
        if passed && (inside || !defines) {
            return;
        }
        let mut used = false;
        for i in s..e {
            let mut uses = 0;
            c.insts[i].visit_operands(&c.call_infos, &mut |r, kind| {
                if *r == base {
                    if kind == forge_codegen::OperandKind::Use {
                        uses += 1;
                    } else {
                        defines = true;
                    }
                }
            });
            if uses == 0 || li == p && i < from {
                continue;
            }
            used = true;
            if inside {
                let Some(mi) = rebased(&c.insts[i], base, next_reg, k).filter(|_| uses == 1) else { return };
                edits.push((i, mi));
            }
        }
        if (used || passed) && !inside && !defines {
            return;
        }
    }
    if edits.is_empty() {
        return;
    }
    for (i, mi) in edits {
        c.insts[i] = mi;
    }
    c.insts[at..from].rotate_left(1);
    if !c.inst_locs.is_empty() {
        c.inst_locs[at..from].rotate_left(1);
    }
}

/// `mi` with its one use of `base`, an address or the input of an add, made of
/// `next = base + k`.
fn rebased(mi: &MInst, base: Reg, next: Reg, k: i32) -> Option<MInst> {
    let mut mi = *mi;
    let through = |mem: &mut AMode| -> bool {
        match mem {
            AMode::Base { base: b, disp } | AMode::Index { base: b, disp, .. } if *b == base => {
                *b = next;
                disp.checked_sub(k).map(|d| *disp = d).is_some()
            }
            _ => false,
        }
    };
    let ok = match &mut mi {
        MInst::Load { mem, .. }
        | MInst::Store { mem, .. }
        | MInst::StoreImm { mem, .. }
        | MInst::Lea { mem, .. }
        | MInst::AluMem { mem, .. }
        | MInst::CmpMem { mem, .. }
        | MInst::CmpMemImm { mem, .. }
        | MInst::TestMem { mem, .. }
        | MInst::TestMemImm { mem, .. } => through(mem),
        MInst::AluImm { op: AluOp::Add, sz: Sz::Q, flags: false, rn, imm, .. } if *rn == base => {
            *rn = next;
            imm.checked_sub(k).map(|d| *imm = d).is_some()
        }
        _ => false,
    };
    if let MInst::AluImm { rd, rn, imm: 0, .. } = mi {
        mi = MInst::Mov { rd, rm: rn };
    }
    ok.then_some(mi)
}

/// Orders `sunk`, the instructions sunk into the edge block at `edge` (last one
/// first).
///
/// A value that only the edge passes on, computed from one the next block still
/// reads, needs a register of its own. Like the operands of a plain jump it
/// comes after the rest: by then the values between are dead, and that register
/// is free. Only in outermost loops, the ones whose edge blocks may move (see
/// `edge_order` in the emitter): the order elsewhere stays.
fn compute_passed_last(c: &mut LowerCtx, edge: usize, sunk: &mut Vec<usize>, id_to_idx: &[u32], total_uses: &[u32]) {
    let smb = &c.mblocks[edge];
    let l = c.loop_of.get(smb.ir_block as usize).copied().unwrap_or(NONE);
    if c.opt_size || l == NONE {
        return;
    }
    let MInst::Jump { target } = c.insts[smb.end as usize - 1] else { return };
    let Some(next) = c.mblocks.get(id_to_idx[target as usize] as usize) else { return };
    let params = next.params.0 as usize..next.params.1 as usize;
    let next = next.start as usize..next.end as usize;
    let passed: SmallVec<[usize; 4]> = c.args_pool[smb.args.0 as usize..smb.args.1 as usize]
        .iter()
        .filter(|a| total_uses[a.index()] == 1)
        .filter_map(|&a| sunk.iter().copied().find(|&i| is_sinkable_pure(&c.insts[i]) == Some(a)))
        .collect();
    let mut inputs: SmallVec<[VReg; 4]> = SmallVec::new();
    for i in passed {
        inputs.clear();
        c.insts[i].visit_operands(&c.call_infos, &mut |r, k| {
            // (A parameter of the next block has its new value there.)
            if k == forge_codegen::OperandKind::Use
                && let Some(v) = r.as_vreg()
                && !c.params_pool[params.clone()].contains(&v)
            {
                inputs.push(v);
            }
        });
        let mut read = false;
        for mi in c.insts[next.clone()].iter_mut().take(32) {
            mi.visit_operands(&c.call_infos, &mut |r, k| {
                read |= k == forge_codegen::OperandKind::Use && r.as_vreg().is_some_and(|v| inputs.contains(&v));
            });
        }
        if read {
            sunk.retain(|&j| j != i);
            sunk.insert(0, i);
        }
    }
}

/// Loop rotation by block placement: for a loop `H: brif c, body, exit;
/// ...; L: jump H` laid out header-first, move `H` right after its last
/// latch `L`. The latch then falls through into the header test.
fn rotate_loops(f: &Function, order: &mut Vec<Block>, scratch: &mut Vec<Block>) {
    let n = f.blocks.len();
    if order.len() < 3 {
        return;
    }
    let mut pos = vec![u32::MAX; n];
    for (i, &b) in order.iter().enumerate() {
        pos[b.index()] = i as u32;
    }
    let mut move_after = vec![u32::MAX; n];
    let mut any = false;
    for (li, &l) in order.iter().enumerate() {
        let Some(t) = f.terminator(l) else { continue };
        let InstData::Jump { dest } = *f.inst(t) else { continue };
        let h = dest.block;
        let hp = pos[h.index()];
        if hp == 0 || hp >= li as u32 || f.blocks[h.index()].cold {
            continue;
        }
        let Some(ht) = f.terminator(h) else { continue };
        let InstData::Brif { then_dest, else_dest, .. } = *f.inst(ht) else { continue };
        let next = order[hp as usize + 1];
        if then_dest.block != next && else_dest.block != next {
            continue;
        }
        if f.block_insts(h).len() > 8 {
            continue;
        }
        let m = &mut move_after[h.index()];
        if *m == u32::MAX || *m < li as u32 {
            *m = li as u32;
            any = true;
        }
    }
    if !any {
        return;
    }
    scratch.clear();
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
    std::mem::swap(order, scratch);
}
