//! Lowering of a single `forge_ir::Function` to WebAssembly bytecode + relocations.

use forge_codegen::{CodegenError, CompiledFunction, LibCall, Reloc, RelocKind, RelocTarget, UnwindInfo};
use forge_ir::{
    ArgExt, ArgPurpose, AtomicRmwOp, BinaryOp, Block, BlockCall, FloatCC, Function, Inst, InstData, IntCC, MemFlags,
    MemOpKind, ModuleDecls, OverflowOp, Signature, Symbol, Type, UnaryOp, Value, ValueList, VecShape, WasmFeatures,
};
use forge_ir::wasm_intrinsic::WasmIntrinsicKind;
use smallvec::SmallVec;

use crate::abi::{WasmSig, checked_align_up, ir_type_to_wasm, libcall_sig, lower_decl_sig, lower_sig, varargs_layout};
use crate::cfg::{CfgPlan, ReducibleInfo, analyze_cfg};
use crate::encode::{ValType, catch, op, sleb32, sleb32_padded5, sleb64, uleb32, uleb32_padded5};
use crate::locals::{Ctl, CtlOp, LocalOp, LocalOpKind};

/// Label stack entry for tracking Wasm structured control-flow branch depths.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
enum Label {
    /// Forward branch target (`block`): branching jumps past its `end`.
    Block(Block),
    /// Backward branch target (`loop`): branching jumps to its start.
    Loop(Block),
    /// The `block` around a rotated loop ([`LowerCx::rotation`]): branching
    /// leaves the loop.
    LoopExit(Block),
    /// Shared edge-copy stub block inside a merge block ([`LowerCx::plan_edge_stubs`]).
    Stub(u32),
    /// Shared shadow-stack epilogue block at the top of a multi-return framed function.
    Epilogue,
    /// Internal anonymous structured block (e.g. `if`, `switch` arm, or helper block).
    Anon,
    /// Internal anonymous `loop` inside the lowering of one instruction
    /// (the compare-exchange retry loop of an atomic operation): branching
    /// jumps to its start.
    AnonLoop,
}

/// Wasm local assignment for a single `forge_ir::Value`.
#[derive(Copy, Clone, Debug)]
struct LocalSlot {
    lo: u32,
    /// Only valid (`!= u32::MAX`) for `Type::I128`.
    hi: u32,
}

impl LocalSlot {
    const UNASSIGNED: Self = Self { lo: u32::MAX, hi: u32::MAX };
}

/// Where the value read by a `local.get` comes from.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
enum LocalSrc {
    /// The local: its definition was emitted where the IR has it.
    Local,
    /// A constant or an address of the frame or of a symbol, written again
    /// at each use: the local is never set.
    Remat(Inst),
    /// The single-use result of an instruction of the block being emitted
    /// that waits for its use: the first read emits it in place, so its
    /// value goes from the operand stack straight to its user.
    Pending(Inst),
}

/// An `i64` that the lowering handles as its two `i32` halves
/// ([`LowerCx::plan_pairs`]).
#[derive(Copy, Clone, Debug)]
enum Pair {
    /// A load whose result is only read as halves, each read in the
    /// load's block with no memory write in between: each half is an
    /// `i32.load` where it is read, and the `i64` is never loaded.
    LoadAtUse,
    /// A load whose result is only read as halves: `i32.load`s of the
    /// halves that are read, into these locals (`u32::MAX`: not read).
    LoadSplit { lo: u32, hi: u32 },
    /// `zext(lo) | zext(hi) << 32`: its halves are these `i32` values.
    /// With `split`, its stores are two `i32.store`s of the halves.
    Pack { lo: Half, hi: Half, split: bool },
}

/// One half of a [`Pair::Pack`].
#[derive(Copy, Clone, Debug)]
enum Half {
    /// A value of at most 32 bits, zero-extended.
    Value(Value),
    Const(u32),
}

/// What an instruction reads of a [`Pair`].
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
enum PairUse {
    None,
    /// `trunc` of the pair defined by this instruction: its low half.
    Lo(Inst),
    /// `trunc` of the pair shifted right by 32: its high half.
    Hi(Inst),
}

/// A deferred chain longer than this is cut: the emission recurses once
/// per link.
const MAX_DEFER_DEPTH: u32 = 48;

/// Canonical key for a block-call argument in [`LowerCx::plan_edge_stubs`].
#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
enum StubArgKey {
    Val(Value),
    Iconst(Type, i64),
    Fconst(Type, u64),
    StackAddr(forge_ir::StackSlot, i32),
    SymbolAddr(Symbol, i32),
    TlsAddr(forge_ir::DataId),
}

struct EdgeStub {
    target: Block,
    /// `(param_index, canonical_key, sample_arg)` for every parameter set by this stub.
    entries: SmallVec<[(u32, StubArgKey, Value); 4]>,
    /// Number of incoming edges routed to this stub (used to place the hottest stub last).
    edge_count: u32,
}

/// What a tail call calls ([`LowerCx::plan_tail_calls`]).
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
enum TailTarget {
    /// `return_call` of the function.
    Direct(forge_ir::FuncId),
    /// `return_call_indirect` of the function's table slot: its sret
    /// thunk, when the function itself returns on the operand stack.
    Table(forge_ir::FuncId),
    /// `return_call_indirect` of this table index.
    Indirect(Value),
}

/// A call that leaves the function: `return_call[_indirect]` in place of
/// `call[_indirect]` and `return`.
#[derive(Copy, Clone, Debug)]
struct TailCall {
    call: Inst,
    target: TailTarget,
    /// Marked by `__forge_wasm_musttail`: it frees the frame first. The
    /// others are only taken by a function without a frame.
    guaranteed: bool,
}

/// The part an instruction has in a tail call.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
enum TailRole {
    None,
    /// The call: emitted by its block's terminator.
    Call,
    /// A `__forge_wasm_musttail` marker whose call names its function: no
    /// code.
    Marker,
    /// A marker whose result is read (the table index of its call) or
    /// marks no call: a copy of its argument.
    MarkerCopy,
}

/// What a landing pad reads of the exception that enters it, which decides
/// the catch clause of the `try_table` around its invoking call
/// ([`LowerCx::plan_unwind`]).
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
enum PadClass {
    /// Nothing (a pad that ends the program): `catch_all`.
    Opaque,
    /// The exception itself, to throw it again when the cleanup is done or
    /// to catch it with the `__forge_wasm_catch` pseudo-op (`catch_unwind`):
    /// `catch_all_ref`, the `exnref` kept in a local.
    Rethrow,
    /// The address of the `_Unwind_Exception`, read at once:
    /// `catch $__cpp_exception`. The exceptions of another tag are not
    /// Rust's to catch and go past, out of the function.
    Pointer,
    /// Both: `catch_all_ref`, then the address out of the `exnref`
    /// ([`LowerCx::emit_exception_address`]), which an exception of
    /// another tag does not have: it goes past, as with `Pointer`.
    Both,
}

/// Symbol of the call that resumes unwinding at the end of a cleanup.
const UNWIND_RESUME: &str = "_Unwind_Resume";

/// Offsets below this go in a memarg ([`LowerCx::push_mem_base`]).
const LOW_MEMORY: i64 = 1024;

struct LowerCx<'a> {
    decls: &'a ModuleDecls,
    func: &'a Function,
    wasm_sig: WasmSig,
    code: Vec<u8>,
    relocs: Vec<Reloc>,
    num_insts: u32,

    /// Value index -> Wasm local(s).
    value_locals: Vec<LocalSlot>,
    /// Types of non-parameter locals (index `i` corresponds to Wasm local `num_params + i`).
    non_param_locals: Vec<ValType>,
    num_params: u32,

    /// Local holding hidden sret `i32` pointer (if `wasm_sig.sret.is_some()`).
    sret_local: Option<u32>,
    /// Local holding incoming variadic `va_list` pointer (if `wasm_sig.variadic_from.is_some()`).
    va_local: Option<u32>,

    /// Shadow stack frame size (16-byte aligned; 0 if no frame needed).
    frame_size: u32,
    /// Byte offset of each `StackSlot` inside the shadow stack frame.
    slot_offsets: Vec<u32>,
    /// Byte offset of the shared call scratch area (hidden sret / varargs) inside the frame.
    call_scratch_offset: u32,
    /// Local holding the function's shadow stack frame pointer (`$fp`).
    fp_local: Option<u32>,

    /// Indirect call signatures used by this function.
    indirect_sigs: Vec<Signature>,
    uses_stack_pointer: bool,
    uses_indirect_table: bool,
    /// The optional WebAssembly features the emitted code uses.
    features_used: WasmFeatures,
    /// The module has the `atomics` feature: its code may run on several
    /// threads over one shared memory. Atomic operations are then the
    /// threads proposal's (`0xFE`) and a thread-local is reached through
    /// `__tls_base`; without it they are plain accesses of plain data.
    atomics: bool,

    /// Active Wasm structured label stack (top = depth 0).
    labels: Vec<Label>,

    /// Reusable scratch locals allocated on demand.
    scratch_i32: SmallVec<[u32; 4]>,
    scratch_i64: SmallVec<[u32; 12]>,

    /// Every local access of `code`, in order ([`crate::locals::compact`]).
    local_ops: Vec<LocalOp>,
    /// Local index -> where its value comes from (absent: [`LocalSrc::Local`]).
    local_src: Vec<LocalSrc>,
    /// Instruction index -> not emitted in its block: rematerialized,
    /// deferred to its use, or unused.
    skip: Vec<bool>,
    /// Instruction index -> a deferred instruction (the others of `skip`
    /// are never emitted from their block).
    deferred: Vec<bool>,
    /// Instruction index -> emitted at the end of its block, after the
    /// instructions that read its operands ([`LowerCx::plan_values`]).
    sink: Vec<bool>,
    /// Instruction index -> the pair its result is ([`Pair`]).
    pairs: Vec<Option<Pair>>,
    /// Instruction index -> the half of a pair it reads.
    pair_use: Vec<PairUse>,
    /// Value index -> the half of a [`Pair::Pack`], whose local the pair's
    /// users read besides the value's own users.
    pair_half: Vec<bool>,
    /// Instruction index -> a deferred instruction whose result has
    /// several uses: emitted at the first, its local read by the others.
    multi_use: Vec<bool>,
    /// Every control instruction of `code`, in order ([`crate::locals::compact`]).
    ctl_ops: Vec<CtlOp>,
    /// Offsets of the integer comparisons and `eqz`s, which
    /// `locals::compact` may invert when one ends up just before a `br_if`.
    brif_cmps: Vec<u32>,
    /// Offsets of the `const 0`s (of any type), which `locals::compact`
    /// drops where they only initialize a local still zero.
    zero_consts: Vec<u32>,
    /// The depths of the `br_table`s of `ctl_ops`.
    ctl_targets: Vec<u32>,
    /// Value index -> its local holds no bit above its narrow type.
    zext: Vec<bool>,
    /// Last opcode written.
    last_op: u8,
    /// Offset and depth of the last `br` written.
    last_br: (usize, u32),
    /// End offset in `code` and local index of the last `local.set` written.
    last_set: (usize, u32),
    /// First error of an instruction emitted from `emit_local_get`.
    deferred_err: Option<CodegenError>,
    /// Block index -> a merge whose `block` has a result
    /// ([`LowerCx::plan_typed_merges`]): its forward edges leave their argument
    /// on the operand stack and `br` it out, and the param is set once
    /// after the `end`.
    typed_merge: Vec<bool>,
    /// Where the shadow stack frame is allocated when that is not the
    /// function's entry ([`LowerCx::plan_frame_home`]): `Some(None)` when
    /// no instruction uses the frame at all.
    frame_home: Option<Option<Block>>,
    /// Block index -> dominated by the frame's home: the frame is live
    /// there and its `return`s free it.
    in_frame: Vec<bool>,
    /// Shared edge-copy stubs hosted inside each merge block's `block`
    /// ([`LowerCx::plan_edge_stubs`]).
    edge_stubs: Vec<EdgeStub>,
    /// Merge block index -> indices into `edge_stubs` hosted right inside its `block`.
    merge_stubs: Vec<SmallVec<[u32; 2]>>,
    /// `(from_block, target_block, arg_list)` -> stub id assigned by `plan_edge_stubs`.
    edge_to_stub: rustc_hash::FxHashMap<(Block, Block, ValueList), u32>,
    /// True when the function body is wrapped in a single `Label::Epilogue` block
    /// that restores `__stack_pointer` once for all `Return` terminators.
    shared_epilogue: bool,
    /// Block index -> the tail call that ends it
    /// ([`LowerCx::plan_tail_calls`]).
    tail_calls: Vec<Option<TailCall>>,
    /// Instruction index -> its part in a tail call.
    tail_role: Vec<TailRole>,
    /// The function has landing pads to lower (`panic=unwind`): its
    /// `invoke`s take their unwind edge when the invoking call throws.
    has_pads: bool,
    /// Instruction index -> an invoking call: emitted by its block's
    /// terminator, inside a `try_table` (empty without pads).
    invoking: Vec<bool>,
    /// Block index -> for the destination of an unwind edge, what it reads
    /// of the exception and its `landingpad` result (empty without pads).
    pads: Vec<Option<(PadClass, Option<Value>)>>,
    /// Value index -> the `exnref` local that follows an exception pointer
    /// which may reach `_Unwind_Resume` (`u32::MAX`: none; empty when no
    /// value has one). The pointer says which exception to throw again;
    /// the `exnref` is what `throw_ref` takes.
    exn_shadow: Vec<u32>,
    /// Local holding the `__stack_pointer` of the function's body, which
    /// every landing pad restores: the callee that threw never ran its
    /// epilogue.
    sp_base: Option<u32>,
}

type SwitchCases = Vec<(u64, BlockCall)>;

fn widened_dwords(f: &Function, d: &InstData) -> Option<(Value, bool)> {
    let InstData::Shuffle { args: [packed, zero], idx } = *d else { return None };
    if !matches!(f.value_inst_data(f.resolve(zero)), Some(InstData::Vconst { bits: [0, 0] })) {
        return None;
    }
    match idx {
        VecShape::WIDEN_LOW_U32 => Some((packed, false)),
        VecShape::WIDEN_HIGH_U32 => Some((packed, true)),
        _ => None,
    }
}

fn widening_product(f: &Function, d: &InstData) -> Option<([Value; 2], bool)> {
    let InstData::VBinary { op: BinaryOp::Imul, shape: VecShape::I64x2, args: [a, b] } = *d else { return None };
    let (a, high) = widened_dwords(f, f.value_inst_data(f.resolve(a))?)?;
    let (b, high_b) = widened_dwords(f, f.value_inst_data(f.resolve(b))?)?;
    (high == high_b).then_some(([a, b], high))
}

fn for_each_lowered_arg(f: &Function, i: Inst, mut visit: impl FnMut(Value)) {
    if let Some(([a, b], _)) = widening_product(f, f.inst(i)) {
        visit(a);
        visit(b);
    } else if let Some((packed, _)) = widened_dwords(f, f.inst(i)) {
        visit(packed);
    } else {
        f.for_each_arg(i, visit);
    }
}

pub fn compile_function(decls: &ModuleDecls, func: &Function) -> Result<CompiledFunction, CodegenError> {
    if !decls.ptr_32 || !func.ptr_32 {
        return Err(CodegenError::Invalid("wasm32 requires 32-bit pointers in the module and function".into()));
    }
    if func.uses_v256() {
        return Err(CodegenError::Unsupported(format!(
            "{}: 256-bit vectors (v256) are not supported on wasm32",
            func.name
        )));
    }
    if func.uses_v512() {
        return Err(CodegenError::Unsupported(format!(
            "{}: 512-bit vectors (v512) are not supported on wasm32",
            func.name
        )));
    }
    // Landing pads are `try_table`s. Without `panic=unwind` an `invoke` is
    // a jump to its normal destination, as it always was.
    let has_pads = decls.unwind && func.has_invoke();
    if decls.unwind && !decls.wasm_features.contains(WasmFeatures::EXCEPTION_HANDLING) {
        return Err(CodegenError::Unsupported(
            "wasm32 unwinding needs the `exception-handling` target feature (or -Cpanic=abort)".into(),
        ));
    }
    // Unwind edges in the form the lowering expects (already the case for
    // modules compiled through `forge::compile_module`).
    let split = (has_pads && forge_ir::unwind::needs_unwind_split(func)).then(|| {
        let mut f = func.clone();
        forge_ir::unwind::split_unwind_edges(&mut f);
        f
    });
    let func = split.as_ref().unwrap_or(func);
    check_byval(&func.sig)?;
    let entry = func.entry_block().ok_or_else(|| CodegenError::Invalid("function has no entry block".into()))?;
    // A local function returns its results on the operand stack
    // ([`crate::abi::multivalue_returns`]).
    let wasm_sig = match decls.func_by_name(&func.name) {
        Some(id) if decls.func(id).sig == func.sig => lower_decl_sig(decls.func(id))?,
        _ => lower_sig(&func.sig)?,
    };

    let mut cx = LowerCx {
        decls,
        func,
        wasm_sig,
        code: Vec::with_capacity(func.insts.len() * 8 + 32),
        relocs: Vec::new(),
        num_insts: 0,
        value_locals: vec![LocalSlot::UNASSIGNED; func.values.len()],
        non_param_locals: Vec::new(),
        num_params: 0,
        sret_local: None,
        va_local: None,
        frame_size: 0,
        slot_offsets: Vec::with_capacity(func.slots.len()),
        call_scratch_offset: 0,
        fp_local: None,
        indirect_sigs: Vec::new(),
        uses_stack_pointer: false,
        uses_indirect_table: false,
        features_used: WasmFeatures::empty(),
        atomics: decls.wasm_features.contains(WasmFeatures::ATOMICS),
        labels: Vec::new(),
        scratch_i32: SmallVec::new(),
        scratch_i64: SmallVec::new(),
        local_ops: Vec::with_capacity(func.insts.len() * 3),
        local_src: Vec::new(),
        skip: vec![false; func.insts.len()],
        deferred: vec![false; func.insts.len()],
        multi_use: vec![false; func.insts.len()],
        sink: vec![false; func.insts.len()],
        pairs: vec![None; func.insts.len()],
        pair_use: vec![PairUse::None; func.insts.len()],
        pair_half: vec![false; func.values.len()],
        ctl_ops: Vec::new(),
        ctl_targets: Vec::new(),
        brif_cmps: Vec::new(),
        zero_consts: Vec::new(),
        zext: Vec::new(),
        last_op: op::NOP,
        last_br: (usize::MAX, 0),
        last_set: (usize::MAX, u32::MAX),
        deferred_err: None,
        typed_merge: vec![false; func.blocks.len()],
        frame_home: None,
        in_frame: Vec::new(),
        edge_stubs: Vec::new(),
        merge_stubs: Vec::new(),
        edge_to_stub: rustc_hash::FxHashMap::default(),
        shared_epilogue: false,
        tail_calls: Vec::new(),
        tail_role: Vec::new(),
        has_pads,
        invoking: Vec::new(),
        pads: Vec::new(),
        exn_shadow: Vec::new(),
        sp_base: None,
    };

    cx.plan_tail_calls()?;
    cx.layout_frame()?;
    // Only a function without a frame takes the tail calls nothing
    // guarantees: laid out again with the scratch of those calls.
    if cx.frame_size > 0 && cx.drop_unguaranteed_tail_calls() {
        cx.slot_offsets.clear();
        cx.call_scratch_offset = 0;
        cx.layout_frame()?;
    }
    cx.assign_locals(entry);
    if has_pads {
        cx.plan_unwind()?;
    }
    cx.plan_zext();
    cx.plan_pairs();

    // Analyze CFG early so `plan_values` can use dominator information for
    // `StackAddr` CSE before structured emission.
    let plan = analyze_cfg(func);
    cx.plan_values(match plan {
        CfgPlan::Reducible(ref info) => Some(info),
        CfgPlan::Irreducible { .. } => None,
    });
    // A landing pad restores `__stack_pointer` to the frame, which is
    // then allocated at entry: every pad is entered with the frame live.
    if let CfgPlan::Reducible(ref info) = plan
        && cx.frame_size > 0
        && !has_pads
    {
        cx.plan_frame_home(info)?;
    }

    // Emit shadow stack prologue if frame_size > 0 (unless it goes later).
    if cx.frame_size > 0 && cx.frame_home.is_none() {
        cx.emit_prologue();
    }
    if has_pads {
        // Without a frame the pads restore the `__stack_pointer` the
        // function was entered with.
        cx.sp_base = Some(match cx.fp_local {
            Some(fp) => fp,
            None => {
                let saved = cx.alloc_local(ValType::I32);
                cx.emit_global_get_sp();
                cx.emit_local_set(saved);
                saved
            }
        });
    }

    match plan {
        CfgPlan::Reducible(ref info) => {
            cx.plan_typed_merges(info);
            cx.plan_edge_stubs(info);
            // When a framed function with entry-allocated frame and <= 1 Wasm result
            // has 2+ reachable non-tail `Return` terminators, wrap the body in a single
            // `Label::Epilogue` block so `__stack_pointer` is restored once at the end
            // instead of duplicating the 4-instruction epilogue at every return site.
            if cx.frame_size > 0
                && !has_pads
                && cx.frame_home.is_none()
                && cx.wasm_sig.wasm_type.results.len() <= 1
            {
                let mut ret_count = 0usize;
                for &b in &func.layout {
                    if info.rpo_pos[b.index()] == u32::MAX {
                        continue;
                    }
                    if cx.tail_calls.get(b.index()).copied().flatten().is_some() {
                        continue;
                    }
                    if let Some(term) = func.terminator(b)
                        && matches!(*func.inst(term), InstData::Return { .. })
                    {
                        ret_count += 1;
                    }
                }
                if ret_count >= 2 {
                    cx.shared_epilogue = true;
                    if let Some(&vt) = cx.wasm_sig.wasm_type.results.first() {
                        cx.emit_ctl(Ctl::Block);
                        cx.emit_op(op::BLOCK);
                        cx.code.push(vt as u8);
                        cx.labels.push(Label::Epilogue);
                    } else {
                        cx.emit_block(Label::Epilogue);
                    }
                }
            }
            cx.emit_reducible_tree(info, info.entry)?;
            if cx.shared_epilogue {
                if !cx.wasm_sig.wasm_type.results.is_empty()
                    && !matches!(
                        cx.last_op,
                        op::BR | op::BR_TABLE | op::RETURN | op::UNREACHABLE | op::RETURN_CALL | op::RETURN_CALL_INDIRECT
                    )
                {
                    cx.emit_exit(op::UNREACHABLE);
                }
                cx.emit_end();
                cx.emit_epilogue();
            }
        }
        CfgPlan::Irreducible { ref blocks, ref block_to_idx } => {
            cx.emit_irreducible(blocks, block_to_idx)?;
        }
    }

    if let Some(e) = cx.deferred_err.take() {
        return Err(e);
    }

    // Every path through a valid Forge IR function terminates in `return` or
    // `trap`, so falling off the end of the top-level structured block is
    // unreachable. A function with a Wasm return value whose body ends in a
    // structured `end` needs an `unreachable` there to validate.
    if cx.shared_epilogue {
        // The shared epilogue leaves the function result (if any) on the stack
        // right before the closing `end`.
    } else if cx.last_op == op::RETURN {
        // A `return` that ends the body: the results are what is on the stack.
        cx.code.pop();
        cx.ctl_ops.pop();
        cx.num_insts -= 1;
    } else if !cx.wasm_sig.wasm_type.results.is_empty()
        && !matches!(cx.last_op, op::UNREACHABLE | op::BR | op::BR_TABLE | op::RETURN_CALL | op::RETURN_CALL_INDIRECT)
    {
        cx.emit_exit(op::UNREACHABLE);
    }

    // Function end opcode (`0x0B`).
    cx.ctl_ops.push(CtlOp { off: cx.code.len() as u32, kind: Ctl::End });
    cx.emit_op(op::END);

    let mut types = cx.wasm_sig.wasm_type.params.clone();
    debug_assert_eq!(types.len(), cx.num_params as usize);
    types.extend_from_slice(&cx.non_param_locals);
    let compacted =
        crate::locals::compact(&cx.code, &mut cx.relocs, &cx.local_ops, &cx.ctl_ops, &cx.ctl_targets, &cx.brif_cmps, &cx.zero_consts, cx.num_params, &types);
    cx.code = compacted.code;
    cx.num_insts -= compacted.removed;

    // Encode run-length-compressed local declarations prefix.
    let mut prefix = Vec::with_capacity(16);
    let mut runs: Vec<(u32, ValType)> = Vec::new();
    for &vt in &compacted.locals {
        if let Some(last) = runs.last_mut()
            && last.1 == vt
        {
            last.0 += 1;
        } else {
            runs.push((1, vt));
        }
    }
    uleb32(&mut prefix, runs.len() as u32);
    for (count, vt) in runs {
        uleb32(&mut prefix, count);
        prefix.push(vt as u8);
    }

    let prefix_len = prefix.len() as u32;
    for r in &mut cx.relocs {
        r.offset += prefix_len;
    }

    let mut final_code = Vec::with_capacity(prefix.len() + cx.code.len());
    final_code.extend_from_slice(&prefix);
    final_code.extend_from_slice(&cx.code);

    #[cfg(any(debug_assertions, test))]
    if let Err(err) = crate::shrink::check_no_branch_to_if(&final_code) {
        panic!("function `{}`: {err} (code: {:02x?})", func.name, final_code);
    }

    Ok(CompiledFunction {
        code: final_code,
        relocs: cx.relocs,
        align: 1,
        unwind: UnwindInfo::Wasm {
            indirect_sigs: cx.indirect_sigs,
            uses_stack_pointer: cx.uses_stack_pointer,
            uses_indirect_table: cx.uses_indirect_table,
            features_used: cx.features_used.bits(),
        },
        num_insts: cx.num_insts,
        lsda: Vec::new(),
        lines: Vec::new(),
        cold: false,
        ..Default::default()
    })
}

fn stack_frame_too_large() -> CodegenError {
    CodegenError::Unsupported("wasm32 stack frame exceeds the 32-bit address space".into())
}

fn check_byval(sig: &Signature) -> Result<(), CodegenError> {
    if sig.params.iter().any(|p| matches!(p.purpose, ArgPurpose::ByVal { .. })) {
        return Err(CodegenError::Unsupported("wasm32 ByVal parameters require a caller-side copy".into()));
    }
    Ok(())
}

impl<'a> LowerCx<'a> {
    // ------------------------------------------------------------------ frame & locals

    fn layout_frame(&mut self) -> Result<(), CodegenError> {
        let mut off = 0u32;
        for slot in &self.func.slots {
            // The wasm32 ABI guarantees 16-byte stack alignment.
            if slot.align > 16 {
                return Err(CodegenError::Unsupported(format!("wasm32 stack slot alignment {} exceeds 16 bytes", slot.align)));
            }
            let align = slot.align.max(1).next_power_of_two();
            off = checked_align_up(off, align).ok_or_else(stack_frame_too_large)?;
            self.slot_offsets.push(off);
            // Even a zero-sized slot may have its address taken.
            off = off.checked_add(slot.size.max(1)).ok_or_else(stack_frame_too_large)?;
        }

        // Compute maximum call scratch buffer size needed by any single call
        // (hidden sret return buffer and/or C variadic argument buffer).
        let mut max_call_scratch = 0u32;
        let mut max_call_align = 1u32;
        for (_, inst) in self.func.layout_insts() {
            let (sz, al) = self.inst_scratch_need(inst)?;
            max_call_scratch = max_call_scratch.max(sz);
            max_call_align = max_call_align.max(al);
        }

        if max_call_scratch > 0 {
            off = checked_align_up(off, max_call_align).ok_or_else(stack_frame_too_large)?;
            self.call_scratch_offset = off;
            off = off.checked_add(max_call_scratch).ok_or_else(stack_frame_too_large)?;
        }

        self.frame_size = checked_align_up(off, 16).ok_or_else(stack_frame_too_large)?;
        Ok(())
    }

    /// Bytes and alignment of the frame's call scratch area `inst` uses
    /// (`(0, 1)`: none).
    fn inst_scratch_need(&self, inst: Inst) -> Result<(u32, u32), CodegenError> {
        // A tail call reads no result: the callee writes where the caller
        // was told to.
        if self.tail_role.get(inst.index()) == Some(&TailRole::Call) {
            return Ok((0, 1));
        }
        Ok(match *self.func.inst(inst) {
            InstData::Call { callee, args } => {
                let decl = self.decls.func(callee);
                if crate::abi::multivalue_returns(decl) {
                    return Ok((0, 1));
                }
                self.call_scratch_need(&decl.sig, self.func.list(args))?
            }
            InstData::CallIndirect { sig, args, .. } => self.call_scratch_need(&self.func.sigs[sig.index()], self.func.list(args))?,
            InstData::Binary { op: BinaryOp::Sdiv | BinaryOp::Udiv | BinaryOp::Srem | BinaryOp::Urem, args }
                if self.func.value_type(self.func.resolve(args[0])) == Type::I128 =>
            {
                (16, 16)
            }
            InstData::Unary { op: UnaryOp::FToSSat | UnaryOp::FToUSat, ty: Type::I128, .. } => (16, 16),
            _ => (0, 1),
        })
    }

    /// Allocates the shadow stack frame where it is first needed rather
    /// than at entry: at the nearest common dominator `D` of the blocks
    /// that use it (a `stack_addr`, an address derived from one, a call
    /// that takes call scratch), when no path leaves the blocks `D`
    /// dominates but to return. Those blocks' `return`s free it; the paths
    /// that never reach `D` (an early return, a fast path) neither
    /// allocate nor free it. An edge may leave for a block outside that
    /// only computes and returns (no memory access): it frees the frame
    /// on the way, which costs what a `return` of the region would.
    fn plan_frame_home(&mut self, info: &ReducibleInfo) -> Result<(), CodegenError> {
        let f = self.func;
        let dom = &info.dom;
        let reachable = |b: Block| info.rpo_pos[b.index()] != u32::MAX;
        // Values that hold a frame address: `stack_addr`s and the `iadd`s
        // of one (which `push_mem_base` folds back to the frame pointer).
        let mut derived = vec![false; f.values.len()];
        let mut uses_frame = vec![false; f.blocks.len()];
        let mut order: Vec<Block> = f.layout.iter().copied().filter(|&b| reachable(b)).collect();
        order.sort_by_key(|b| info.rpo_pos[b.index()]);
        for &b in &order {
            for &i in f.block_insts(b) {
                let mut reads = false;
                f.for_each_arg(i, |v| reads |= derived[f.resolve(v).index()]);
                let frame_def = match *f.inst(i) {
                    InstData::StackAddr { .. } => true,
                    InstData::Binary { op: BinaryOp::Iadd, .. } => reads,
                    _ => false,
                };
                if frame_def {
                    for r in f.inst_results(i) {
                        derived[r.index()] = true;
                    }
                }
                if frame_def || reads || self.inst_scratch_need(i)?.0 > 0 {
                    uses_frame[b.index()] = true;
                }
            }
        }
        // A value can only become derived from a definition earlier in
        // RPO, except through a loop: a second pass catches what a back
        // edge carries (block params are never derived, their copies are
        // in the predecessor, already marked as a user).
        for &b in &order {
            for &i in f.block_insts(b) {
                let mut reads = false;
                f.for_each_arg(i, |v| reads |= derived[f.resolve(v).index()]);
                if reads {
                    uses_frame[b.index()] = true;
                    if matches!(*f.inst(i), InstData::Binary { op: BinaryOp::Iadd, .. }) {
                        for r in f.inst_results(i) {
                            derived[r.index()] = true;
                        }
                    }
                }
            }
        }
        let users: Vec<Block> = order.iter().copied().filter(|b| uses_frame[b.index()]).collect();
        let Some(&first) = users.first() else {
            self.frame_home = Some(None);
            return Ok(());
        };
        // Nearest common dominator.
        let mut d = first;
        for &u in &users[1..] {
            while !dom.dominates(d, u) {
                d = dom.idom(d).expect("the entry dominates every reachable block");
            }
        }
        // A block outside that only computes and returns.
        let pure_return = |b: Block| {
            let insts = f.block_insts(b);
            let Some((&term, body)) = insts.split_last() else { return false };
            matches!(*f.inst(term), InstData::Return { .. })
                && body.iter().all(|&i| f.inst(i).is_pure() && !matches!(*f.inst(i), InstData::StackAddr { .. } | InstData::VariadicStart))
        };
        // Climb until no edge leaves the region but to such a block.
        while d != info.entry {
            let mut closed = true;
            let mut exits = 0usize;
            let mut returns_outside = 0usize;
            for &b in &order {
                let inside = dom.dominates(d, b);
                let Some(term) = f.terminator(b) else { continue };
                if !inside {
                    returns_outside += usize::from(matches!(*f.inst(term), InstData::Return { .. }));
                    continue;
                }
                f.for_each_dest(term, |bc| {
                    let s = bc.block;
                    if reachable(s) && !dom.dominates(d, s) {
                        if pure_return(s) {
                            exits += 1;
                        } else {
                            closed = false;
                        }
                    }
                });
                if !closed {
                    break;
                }
            }
            if closed {
                // Each exit frees the frame as a `return` would.
                if exits > returns_outside {
                    break;
                }

                self.in_frame = (0..f.blocks.len()).map(|k| dom.dominates(d, Block::new(k)) && reachable(Block::new(k))).collect();
                self.frame_home = Some(Some(d));
                return Ok(());
            }
            d = dom.idom(d).expect("a block other than the entry has an idom");
        }
        Ok(())
    }

    fn call_scratch_need(&self, sig: &Signature, args: &[Value]) -> Result<(u32, u32), CodegenError> {
        check_byval(sig)?;
        let wsig = lower_sig(sig)?;
        let mut sz = 0u32;
        let mut al = 1u32;
        if let Some(ref sret) = wsig.sret {
            sz = sret.size;
            al = sret.align;
        }
        if let Some(vf) = wsig.variadic_from
            && args.len() > vf
        {
            let va_tys: SmallVec<[Type; 8]> = args[vf..]
                .iter()
                .map(|&v| self.func.value_type(self.func.resolve(v)))
                .collect();
            let (va_sz, va_al, _) = varargs_layout(&va_tys).ok_or_else(stack_frame_too_large)?;
            al = al.max(va_al);
            sz = checked_align_up(sz, va_al).and_then(|off| off.checked_add(va_sz)).ok_or_else(stack_frame_too_large)?;
        }
        Ok((sz, al))
    }

    fn assign_locals(&mut self, entry: Block) {
        let mut param_idx = 0u32;
        if self.wasm_sig.sret.is_some() {
            self.sret_local = Some(param_idx);
            param_idx += 1;
        }

        let entry_params = self.func.block_params(entry);
        let fixed_count = self.wasm_sig.variadic_from.unwrap_or(entry_params.len()).min(entry_params.len());
        for &v in &entry_params[..fixed_count] {
            let ty = self.func.value_type(v);
            if ty == Type::V128 {
                self.features_used.insert(WasmFeatures::SIMD128);
            }
            if ty == Type::I128 {
                self.value_locals[v.index()] = LocalSlot { lo: param_idx, hi: param_idx + 1 };
                param_idx += 2;
            } else {
                self.value_locals[v.index()] = LocalSlot { lo: param_idx, hi: u32::MAX };
                param_idx += 1;
            }
        }
        if self.wasm_sig.variadic_from.is_some() {
            self.va_local = Some(param_idx);
            param_idx += 1;
        }
        self.num_params = param_idx;

        if self.frame_size > 0 {
            self.fp_local = Some(self.alloc_local(ValType::I32));
        }

        // Pre-allocate non-param SSA values grouped by ValType to minimize local runs.
        for &vt in &[ValType::I32, ValType::I64, ValType::F32, ValType::F64, ValType::V128] {
            for (vi, vd) in self.func.values.iter().enumerate() {
                if self.value_locals[vi].lo != u32::MAX {
                    continue;
                }
                if matches!(vd.def, forge_ir::ValueDef::Alias(_)) {
                    continue;
                }
                let ty = vd.ty;
                if ty == Type::V128 {
                    self.features_used.insert(WasmFeatures::SIMD128);
                }
                let wts = ir_type_to_wasm(ty);
                if wts[0] != vt {
                    continue;
                }
                if ty == Type::I128 {
                    let lo = self.alloc_local(ValType::I64);
                    let hi = self.alloc_local(ValType::I64);
                    self.value_locals[vi] = LocalSlot { lo, hi };
                } else {
                    let lo = self.alloc_local(vt);
                    self.value_locals[vi] = LocalSlot { lo, hi: u32::MAX };
                }
            }
        }
    }

    /// Finds the `i64`s that are pairs of `i32`s on wasm32 (a Rust
    /// `(ptr, len)` or a struct of two `u32`s, loaded, stored or passed
    /// whole) and only read as halves: `trunc x` (the low half),
    /// `trunc (x >> 32)` (the high half) and, for a packed one, stores.
    /// Their halves are loaded, stored and read as `i32`s, without the
    /// `i64.extend_i32_u` / `i64.shl` / `i64.or` / `i64.shr_u` /
    /// `i32.wrap_i64` that build and take apart the `i64`.
    fn plan_pairs(&mut self) {
        let f = self.func;
        let mut users: Vec<SmallVec<[Inst; 2]>> = vec![SmallVec::new(); f.values.len()];
        let mut pos = vec![(u32::MAX, 0u32); f.insts.len()];
        // Memory writes before each instruction of its block.
        let mut writes_before = vec![0u32; f.insts.len()];
        for (bi, &b) in f.layout.iter().enumerate() {
            let mut w = 0u32;
            for (k, &i) in f.block_insts(b).iter().enumerate() {
                pos[i.index()] = (bi as u32, k as u32);
                writes_before[i.index()] = w;
                w += u32::from(matches!(
                    *f.inst(i),
                    InstData::Store { .. }
                        | InstData::Call { .. }
                        | InstData::CallIndirect { .. }
                        | InstData::MemOp { .. }
                        | InstData::AtomicStore { .. }
                        | InstData::AtomicRmw { .. }
                        | InstData::AtomicCas { .. }
                ));
                f.for_each_arg(i, |v| {
                    let v = f.resolve(v);
                    if !users[v.index()].contains(&i) {
                        users[v.index()].push(i);
                    }
                });
            }
        }
        let mut uses: Vec<u32> = users.iter().map(|u| u.len() as u32).collect();
        let is_i64 = |v: Value| f.value_type(f.resolve(v)) == Type::I64;
        let trunc32 = |i: Inst| matches!(*f.inst(i), InstData::Unary { op: UnaryOp::Trunc, ty: Type::I8 | Type::I16 | Type::I32, .. });
        // `x >> 32` whose every user is a `trunc`.
        let high_shift = |i: Inst, x: Value| match *f.inst(i) {
            InstData::Binary { op: BinaryOp::Ushr | BinaryOp::Sshr, args: [a, c] } => {
                f.resolve(a) == x
                    && f.resolve(c) != x
                    && f.iconst_value(f.resolve(c)) == Some(32)
                    && !users[f.first_result(i).index()].is_empty()
                    && users[f.first_result(i).index()].iter().all(|&t| trunc32(t))
            }
            _ => false,
        };
        // A value of at most 32 bits zero-extended to `i64`, as a half.
        let half = |v: Value| -> Option<Half> {
            let v = f.resolve(v);
            match *f.value_inst_data(v)? {
                InstData::Iconst { imm, .. } if (0..=i64::from(u32::MAX)).contains(&imm) => Some(Half::Const(imm as u32)),
                InstData::Unary { op: UnaryOp::Uext, ty: Type::I64, arg } if matches!(f.value_type(f.resolve(arg)), Type::I8 | Type::I16 | Type::I32) => {
                    Some(Half::Value(f.resolve(arg)))
                }
                _ => None,
            }
        };
        // A half shifted into the high 32 bits.
        let high_half = |v: Value| -> Option<Half> {
            match *f.value_inst_data(f.resolve(v))? {
                InstData::Iconst { imm, .. } if imm as u64 & 0xFFFF_FFFF == 0 => Some(Half::Const((imm as u64 >> 32) as u32)),
                InstData::Binary { op: BinaryOp::Ishl, args: [a, c] } if f.iconst_value(f.resolve(c)) == Some(32) => half(a),
                _ => None,
            }
        };

        let mut kill: Vec<Inst> = Vec::new();
        for (_, i) in f.layout_insts() {
            if f.num_results(i) != 1 {
                continue;
            }
            let x = f.first_result(i);
            if f.resolve(x) != x || !is_i64(x) || users[x.index()].is_empty() {
                continue;
            }
            match *f.inst(i) {
                InstData::Load { ty: Type::I64, flags, offset, .. } => {
                    if flags.contains(MemFlags::VOLATILE) || offset.checked_add(4).is_none() {
                        continue;
                    }
                    // Every user a half.
                    let mut halves: SmallVec<[(Inst, bool); 4]> = SmallVec::new();
                    let mut ok = true;
                    for &u in &users[x.index()] {
                        if trunc32(u) {
                            halves.push((u, false));
                        } else if high_shift(u, x) {
                            halves.extend(users[f.first_result(u).index()].iter().map(|&t| (t, true)));
                        } else {
                            ok = false;
                        }
                    }
                    if !ok {
                        continue;
                    }
                    let (bi, k) = pos[i.index()];
                    let at_use = halves.iter().all(|&(t, _)| {
                        let (tb, tk) = pos[t.index()];
                        tb == bi && tk > k && writes_before[t.index()] == writes_before[i.index()]
                    });
                    // `writes_before[i]` counts the writes before the load;
                    // none may sit between it and a half.
                    let pair = if at_use {
                        Pair::LoadAtUse
                    } else {
                        let lo = if halves.iter().any(|&(_, h)| !h) { self.alloc_local(ValType::I32) } else { u32::MAX };
                        let hi = if halves.iter().any(|&(_, h)| h) { self.alloc_local(ValType::I32) } else { u32::MAX };
                        Pair::LoadSplit { lo, hi }
                    };
                    self.pairs[i.index()] = Some(pair);
                    for &(t, h) in &halves {
                        self.pair_use[t.index()] = if h { PairUse::Hi(i) } else { PairUse::Lo(i) };
                    }
                    for &u in &users[x.index()] {
                        if !trunc32(u) {
                            self.skip[u.index()] = true;
                        }
                    }
                    if at_use {
                        self.skip[i.index()] = true;
                    }
                }
                InstData::Binary { op: BinaryOp::Bor | BinaryOp::Bxor | BinaryOp::Iadd, args: [a, b] } => {
                    let parts = match (half(a), high_half(b)) {
                        (Some(lo), Some(hi)) => Some((lo, hi, b)),
                        _ => half(b).zip(high_half(a)).map(|(lo, hi)| (lo, hi, a)),
                    };
                    let Some((lo, hi, high)) = parts else { continue };
                    // A split store writes the high half as an `i32`, which
                    // only pays when the `i64` shift goes (a high half shared
                    // with other pairs is cheaper or'ed in).
                    let split = match f.value_inst_data(f.resolve(high)) {
                        Some(InstData::Binary { op: BinaryOp::Ishl, .. }) => uses[f.resolve(high).index()] == 1,
                        _ => true,
                    };
                    self.pairs[i.index()] = Some(Pair::Pack { lo, hi, split });
                    for h in [lo, hi] {
                        if let Half::Value(v) = h {
                            self.pair_half[v.index()] = true;
                        }
                    }
                    // Halves read from their sources, stores split; the
                    // `i64` is built only for its other users.
                    let mut rest = 0u32;
                    for &u in &users[x.index()] {
                        if trunc32(u) {
                            self.pair_use[u.index()] = PairUse::Lo(i);
                        } else if high_shift(u, x) {
                            for &t in &users[f.first_result(u).index()] {
                                self.pair_use[t.index()] = PairUse::Hi(i);
                            }
                            self.skip[u.index()] = true;
                        } else if split
                            && matches!(
                                *f.inst(u),
                                InstData::Store { flags, value, addr, offset }
                                    if !flags.contains(MemFlags::VOLATILE)
                                        && offset.checked_add(4).is_some()
                                        && f.resolve(value) == x
                                        && f.resolve(addr) != x
                            )
                        {
                        } else {
                            rest += 1;
                        }
                    }
                    if rest == 0 {
                        kill.push(i);
                    }
                }
                _ => {}
            }
        }
        // What only the pairs that are never built read goes with them, but
        // not the halves, which the pairs' stores and uses still read.
        while let Some(i) = kill.pop() {
            self.skip[i.index()] = true;
            f.for_each_arg(i, |v| {
                let v = f.resolve(v);
                uses[v.index()] = uses[v.index()].saturating_sub(1);
                if uses[v.index()] == 0
                    && !self.pair_half[v.index()]
                    && let Some(d) = f.value_inst(v)
                    && !self.skip[d.index()]
                    && matches!(*f.inst(d), InstData::Unary { op: UnaryOp::Uext, .. } | InstData::Binary { op: BinaryOp::Ishl, .. })
                {
                    kill.push(d);
                }
            });
        }
    }

    /// Whether `inst` reads the halves of a pair in place of its operand
    /// (which a result deferred to it would then never be emitted for).
    fn reads_halves(&self, inst: Inst) -> bool {
        self.pair_use[inst.index()] != PairUse::None
            || matches!(
                *self.func.inst(inst),
                InstData::Store { flags, value, offset, .. }
                    if !flags.contains(MemFlags::VOLATILE) && offset.checked_add(4).is_some() && self.packed(value).is_some()
            )
    }

    /// A pair whose stores are split ([`Pair::Pack`]).
    fn packed(&self, v: Value) -> Option<(Half, Half)> {
        let d = self.func.value_inst(self.func.resolve(v))?;
        match self.pairs[d.index()]? {
            Pair::Pack { lo, hi, split: true } => Some((lo, hi)),
            _ => None,
        }
    }

    fn push_half(&mut self, h: Half) {
        match h {
            Half::Value(v) => self.push_zext_i32(v),
            Half::Const(c) => self.emit_i32_const(c as i32),
        }
    }

    /// Pushes the base of the low (or high) half of the 8 bytes at
    /// `addr + offset` and returns its memarg offset: the high half is 4
    /// past the low one in the memarg, which only traps where the whole
    /// `i64` access would.
    fn push_half_base(&mut self, addr: Value, offset: i32, high: bool, flags: MemFlags) -> u32 {
        // The base and offset the whole access would take: whatever the
        // base, the low half is at that offset.
        let low_off = self.push_mem_base(addr, offset, 8, flags);
        if !high {
            return low_off;
        }
        match low_off.checked_add(4) {
            Some(off) => off,
            None => {
                self.emit_i32_const(low_off as i32);
                self.emit_op(op::I32_ADD);
                4
            }
        }
    }

    /// The half of a pair that `inst` (a `trunc`) reads.
    fn emit_pair_half(&mut self, inst: Inst, def: Inst, high: bool) -> Result<(), CodegenError> {
        let dst = self.slot(self.func.first_result(inst)).lo;
        match self.pairs[def.index()].expect("pair use without pair") {
            Pair::LoadAtUse => {
                let InstData::Load { flags, addr, offset, .. } = *self.func.inst(def) else { unreachable!() };
                let off = self.push_half_base(addr, offset, high, flags);
                self.emit_op(op::I32_LOAD);
                self.emit_memarg(Self::natural_align_log2(Type::I32, flags), off);
            }
            Pair::LoadSplit { lo, hi } => self.emit_local_get(if high { hi } else { lo }),
            Pair::Pack { lo, hi, .. } => self.push_half(if high { hi } else { lo }),
        }
        self.emit_local_set(dst);
        Ok(())
    }

    /// Decides which results never get a `local.set` where the IR defines
    /// them (`skip`): values written again at each use, single-use results
    /// emitted at their use, and unused ones.
    fn plan_values(&mut self, reducible: Option<&ReducibleInfo>) {
        let f = self.func;
        self.local_src = vec![LocalSrc::Local; self.num_params as usize + self.non_param_locals.len()];
        let mut uses = vec![0u32; f.values.len()];
        // Uses as the address of a frame or memarg-folded access.
        let mut folded = vec![0u32; f.values.len()];
        // Values read directly by `push_mem_base` when a derived address is
        // folded into a memarg; never deferred because the hidden read is not
        // tracked in `user`/`first_user`.
        let mut hidden_read = vec![false; f.values.len()];
        let mut user = vec![u32::MAX; f.values.len()];
        // The first user of a value in the block that defines it, and how
        // many of its users there are not terminators.
        let mut first_user = vec![u32::MAX; f.values.len()];
        let mut block_users = vec![0u32; f.values.len()];
        let has_loops = reducible.is_some_and(|info| !info.loop_depth.is_empty());
        let mut max_user_depth = if has_loops { vec![0u32; f.values.len()] } else { Vec::new() };
        // Instruction -> (index of its block in the layout, index in the block).
        let mut pos = vec![(u32::MAX, 0u32); f.insts.len()];
        for (bi, &b) in f.layout.iter().enumerate() {
            for (k, &i) in f.block_insts(b).iter().enumerate() {
                pos[i.index()] = (bi as u32, k as u32);
            }
        }
        for &b in &f.layout {
            let bd = if has_loops { reducible.unwrap().loop_depth(b) } else { 0 };
            for &i in f.block_insts(b) {
                let mut folded_once = match self.folded_addr(i) {
                    Some((a, hidden_base)) => {
                        folded[a.index()] += 1;
                        if let Some(hb) = hidden_base {
                            hidden_read[hb.index()] = true;
                        }
                        Some(a)
                    }
                    None => None,
                };
                let no_read = self.is_const_query(i);
                for_each_lowered_arg(f, i, |v| {
                    let v = f.resolve(v);
                    uses[v.index()] += 1;
                    if no_read {
                        return;
                    }
                    if folded_once == Some(v) {
                        // One use of `v` in `i` is the address operand folded
                        // into a memarg by `push_mem_base`, which never emits
                        // `local.get v` for it. Clear `folded_once` so another
                        // operand of `i` reading the same value (e.g.
                        // `store v, v`) still counts as a real read.
                        folded_once = None;
                        return;
                    }
                    user[v.index()] = i.index() as u32;
                    if bd > 0 {
                        max_user_depth[v.index()] = max_user_depth[v.index()].max(bd);
                    }
                    if let Some(d) = f.value_inst(v)
                        && pos[d.index()].0 == pos[i.index()].0
                    {
                        if first_user[v.index()] == u32::MAX {
                            first_user[v.index()] = i.index() as u32;
                        }
                        if !f.inst(i).is_terminator() {
                            block_users[v.index()] += 1;
                        }
                    }
                });
            }
        }

        // Dominator CSE for non-zero `StackAddr` instructions with the same
        // frame offset: merge dominated duplicates into their dominating
        // `StackAddr` so `remat_cost` sees the combined use count and caches
        // repeated `fp + off` addresses in a single local (`local.tee` at first use).
        if let Some(info) = reducible
            && self.fp_local.is_some()
        {
            let mut order: Vec<Block> = f.layout.iter().copied().filter(|&b| info.rpo_pos[b.index()] != u32::MAX).collect();
            order.sort_by_key(|b| info.rpo_pos[b.index()]);
            type SeenAddr = (Block, Inst, Value);
            // total_off -> list of `(block, inst, value)` seen in RPO order.
            let mut seen_addrs: rustc_hash::FxHashMap<i32, SmallVec<[SeenAddr; 4]>> =
                rustc_hash::FxHashMap::default();
            for &b in &order {
                for &i in f.block_insts(b) {
                    if self.skip[i.index()] {
                        continue;
                    }
                    let InstData::StackAddr { slot, offset } = *f.inst(i) else { continue };
                    let total_off = (self.slot_offsets[slot.index()] as i32).wrapping_add(offset);
                    if total_off == 0 {
                        continue;
                    }
                    let v = f.first_result(i);
                    if f.resolve(v) != v {
                        continue;
                    }
                    let real = uses[v.index()] - folded[v.index()];
                    if real == 0 {
                        continue;
                    }
                    let list = seen_addrs.entry(total_off).or_default();
                    if let Some(&(db, _di, dv)) = list.iter().find(|&&(db, _, _)| info.dom.dominates(db, b)) {
                        self.value_locals[v.index()] = self.value_locals[dv.index()];
                        self.skip[i.index()] = true;
                        uses[dv.index()] += real;
                        hidden_read[dv.index()] |= hidden_read[v.index()];
                        if db == b {
                            block_users[dv.index()] += block_users[v.index()];
                            if first_user[v.index()] != u32::MAX {
                                let fv = first_user[v.index()];
                                let fd = first_user[dv.index()];
                                if fd == u32::MAX || pos[fv as usize].1 < pos[fd as usize].1 {
                                    first_user[dv.index()] = fv;
                                }
                            }
                        }
                    } else {
                        list.push((b, i, v));
                    }
                }
            }
        }

        // A value that does not depend on where it is computed is written
        // again at each use when that takes no more bytes than a local
        // (`local.set` once, `local.get` per use).
        let entry_immutable = f.entry_block().is_some_and(|eb| {
            let mut has_pred = false;
            for &b in &f.layout {
                if let Some(term) = f.terminator(b) {
                    f.for_each_dest(term, |bc| {
                        if bc.block == eb {
                            has_pred = true;
                        }
                    });
                }
            }
            !has_pred
        });
        for (b, i) in f.layout_insts() {
            if self.skip[i.index()] {
                continue;
            }
            let Some(cost) = self.remat_cost(i, entry_immutable) else { continue };
            let v = f.first_result(i);
            if f.resolve(v) != v {
                continue;
            }
            let n = uses[v.index()] - folded[v.index()];
            let is_nonzero_param_add = self.remat_param_add(i).is_some_and(|(_, off)| off != 0);
            let is_nonzero_addr = matches!(
                *f.inst(i),
                InstData::StackAddr { slot, offset } if (self.slot_offsets[slot.index()] as i32).wrapping_add(offset) != 0
            ) || is_nonzero_param_add;
            let sinks_into_loop = is_nonzero_param_add
                && match reducible {
                    Some(info) => has_loops && max_user_depth[v.index()] > info.loop_depth(b),
                    None => block_users[v.index()] < n,
                };
            let remat = if sinks_into_loop || (is_nonzero_addr && n == 2 && block_users[v.index()] >= 2) {
                // Keep hoisted `entry_param + off` out of deeper loops, and for
                // two uses in the same block `local.tee` + `local.get` beats remat.
                false
            } else {
                n * cost <= cost + 2 + 2 * n
            };
            if remat {
                self.skip[i.index()] = true;
                self.local_src[self.value_locals[v.index()].lo as usize] = LocalSrc::Remat(i);
            }
        }

        // An address `base + constant` that every user folds into its
        // memarg offset is never computed.
        for (_, i) in f.layout_insts() {
            if let InstData::Binary { op: BinaryOp::Iadd, .. } = *f.inst(i) {
                let v = f.first_result(i);
                if f.resolve(v) == v && uses[v.index()] != 0 && uses[v.index()] == folded[v.index()] {
                    self.skip[i.index()] = true;
                }
            }
        }

        // A result with one use, later in its block, is emitted where it is
        // read. Blocks are walked backwards so the instruction that ends up
        // emitting the user (its `root`) is known.
        let mut clobbers: Vec<u32> = Vec::new();
        let mut root: Vec<u32> = Vec::new();
        let mut depth: Vec<u32> = Vec::new();
        for (bi, &b) in f.layout.iter().enumerate() {
            let insts = f.block_insts(b);
            let n = insts.len();
            // `clobbers[k]`: instructions of `insts[..k]` that may write memory.
            clobbers.clear();
            clobbers.push(0);
            for &i in insts {
                let writes = matches!(
                    *f.inst(i),
                    InstData::Store { .. }
                        | InstData::Call { .. }
                        | InstData::CallIndirect { .. }
                        | InstData::MemOp { .. }
                        | InstData::AtomicStore { .. }
                        | InstData::AtomicRmw { .. }
                        | InstData::AtomicCas { .. }
                );
                clobbers.push(clobbers[clobbers.len() - 1] + u32::from(writes));
            }
            root.clear();
            root.resize(n, 0);
            depth.clear();
            depth.resize(n, 0);
            for k in (0..n).rev() {
                root[k] = k as u32;
                let i = insts[k];
                if k + 1 == n || self.skip[i.index()] {
                    continue;
                }
                let Some(is_load) = self.deferrable(i) else {
                    if let InstData::VReduce { op: BinaryOp::Umin | BinaryOp::Umax, shape, .. } = *f.inst(i)
                        && !shape.is_float()
                        && shape.bits() == 128
                    {
                        let v = f.first_result(i);
                        if f.resolve(v) == v
                            && !hidden_read[v.index()]
                            && uses[v.index()] - folded[v.index()] == 1
                        {
                            let u = user[v.index()] as usize;
                            if u != u32::MAX as usize {
                                let ui = Inst::new(u);
                                let (ub, uk) = pos[u];
                                let uk = uk as usize;
                                let is_zero_user = match *f.inst(ui) {
                                    InstData::Brif { cond, .. } => f.resolve(cond) == v,
                                    InstData::Icmp { cc: IntCC::Eq | IntCC::Ne, args: [a, b] } => {
                                        let ty = f.value_type(v);
                                        let is_z = |w: Value| {
                                            f.iconst_value(f.resolve(w))
                                                .is_some_and(|c| c as u64 & ty.mask() == 0)
                                        };
                                        (f.resolve(a) == v && is_z(b)) || (f.resolve(b) == v && is_z(a))
                                    }
                                    _ => false,
                                };
                                if is_zero_user
                                    && ub == bi as u32
                                    && uk > k
                                    && (!self.skip[u] || self.deferred[u])
                                    && !self.reads_halves(ui)
                                    && self.terminator_reads_value(ui, v)
                                    && depth[uk] < MAX_DEFER_DEPTH
                                {
                                    self.skip[i.index()] = true;
                                    self.deferred[i.index()] = true;
                                    root[k] = root[uk];
                                    depth[k] = depth[uk] + 1;
                                }
                            }
                        }
                    }
                    // Defer a direct scalar call (no sret/varargs scratch) into
                    // its immediately following user when every operand evaluated
                    // before the call result is pure and does not read memory.
                    // For multi-use calls, `local.set; local.get` folds into
                    // `local.tee`, saving a `local.get` and letting `store` /
                    // `call` keep the address/prefix on the operand stack.
                    if self.deferrable_call(i) {
                        let v = f.first_result(i);
                        let real_uses = uses[v.index()] - folded[v.index()];
                        if f.resolve(v) == v && !hidden_read[v.index()] && real_uses >= 1 {
                            let is_multi = real_uses > 1;
                            let u = if is_multi { first_user[v.index()] as usize } else { user[v.index()] as usize };
                            if u != u32::MAX as usize {
                                let ui = Inst::new(u);
                                let (ub, uk) = pos[u];
                                let uk = uk as usize;
                                let multi_ok = !is_multi
                                    || self.straight_line_user(ui)
                                    || (uk + 1 == n
                                        && matches!(*f.inst(ui), InstData::Brif { cond, .. } if f.resolve(cond) == v));
                                if ub == bi as u32
                                    && uk > k
                                    && !self.skip[u]
                                    && !self.reads_halves(ui)
                                    && self.terminator_reads_value(ui, v)
                                    && multi_ok
                                    && insts[k + 1..uk].iter().all(|&j| self.skip[j.index()])
                                    && self.call_user_prefix_pure(ui, v)
                                {
                                    self.skip[i.index()] = true;
                                    self.deferred[i.index()] = true;
                                    if is_multi {
                                        self.multi_use[i.index()] = true;
                                    }
                                    root[k] = uk as u32;
                                    depth[k] = 1;
                                }
                            }
                        }
                    }
                    continue;
                };
                let v = f.first_result(i);
                if f.resolve(v) != v || hidden_read[v.index()] {
                    continue;
                }
                match uses[v.index()] - folded[v.index()] {
                    0 if f.inst(i).is_removable_if_unused() => self.skip[i.index()] = true,
                    1 => {
                        let u = user[v.index()] as usize;
                        if u == u32::MAX as usize {
                            continue;
                        }
                        let ui = Inst::new(u);
                        // A user that is never emitted (an address folded
                        // into its memory accesses) does not read it.
                        if (self.skip[u] && !self.deferred[u]) || self.reads_halves(ui) || !self.terminator_reads_value(ui, v) {
                            continue;
                        }
                        let (ub, uk) = pos[u];
                        let uk = uk as usize;
                        if ub != bi as u32 || uk <= k || depth[uk] >= MAX_DEFER_DEPTH {
                            continue;
                        }
                        let r = root[uk] as usize;
                        // The load runs when `insts[r]` reads its operands:
                        // nothing emitted before that may write memory.
                        if is_load && clobbers[r] != clobbers[k + 1] {
                            continue;
                        }
                        self.skip[i.index()] = true;
                        self.deferred[i.index()] = true;
                        root[k] = r as u32;
                        depth[k] = depth[uk] + 1;
                    }
                    // Several uses: computed at the first, which keeps it
                    // in its local (`local.tee`) for the others. That user
                    // must be emitted where the IR has it, before the
                    // terminator (or as the condition of the block's `brif`,
                    // evaluated unconditionally before branching), and read
                    // its operands unconditionally, so the local is set
                    // before any other use reads it.
                    _ => {
                        let u = first_user[v.index()] as usize;
                        if u == u32::MAX as usize || self.reads_halves(Inst::new(u)) {
                            continue;
                        }
                        let uk = pos[u].1 as usize;
                        if uk <= k {
                            continue;
                        }
                        let r = if uk + 1 == n {
                            // First user in the block is the `brif` condition:
                            // `brif` always pushes its condition first.
                            if matches!(*f.inst(insts[n - 1]), InstData::Brif { cond, .. } if f.resolve(cond) == v) {
                                n - 1
                            } else {
                                continue;
                            }
                        } else if !self.skip[u] && self.straight_line_user(Inst::new(u)) {
                            uk
                        } else if let Some(r) = self.tree_root(f, insts, k, uk, &root, &depth) {
                            // The first user is in the expression tree of
                            // an instruction emitted where it is (`dx*dx`
                            // in `dx*dx + dy*dy`): emitted there, at the
                            // first read of the tree.
                            r
                        } else if self.deferred[u]
                            && !self.multi_use[u]
                            && root[uk] as usize == n - 1
                            && block_users[v.index()] == 1
                            && matches!(*f.inst(insts[n - 1]), InstData::Brif { cond, .. } if f.resolve(cond) == f.first_result(Inst::new(u)))
                        {
                            n - 1
                        } else {
                            continue;
                        };
                        if is_load && clobbers[r] != clobbers[k + 1] {
                            continue;
                        }
                        self.skip[i.index()] = true;
                        self.deferred[i.index()] = true;
                        self.multi_use[i.index()] = true;
                        root[k] = r as u32;
                        depth[k] = if r == uk { 1 } else { depth[uk] + 1 };
                    }
                }
            }
        }

        // A pure result only read after its block (a loop's `i + 1`, most
        // often) is computed at the end of the block: the operands it
        // reads are then dead where it is written, and the copy of the
        // block argument that carries it to the next iteration coalesces.
        for &b in &f.layout {
            let insts = f.block_insts(b);
            let Some((&term, body)) = insts.split_last() else { continue };
            for &i in body {
                if self.skip[i.index()] || self.pair_use[i.index()] != PairUse::None || self.deferrable(i) != Some(false) {
                    continue;
                }
                let v = f.first_result(i);
                let u = first_user[v.index()];
                if f.resolve(v) != v || (u != u32::MAX && u != term.index() as u32) {
                    continue;
                }
                // An operand still to be emitted would move with it.
                let mut pending = false;
                for_each_lowered_arg(f, i, |a| pending |= f.value_inst(f.resolve(a)).is_some_and(|d| self.deferred[d.index()]));
                if !pending {
                    self.sink[i.index()] = true;
                }
            }
        }
    }

    /// For a result of `insts[k]` with several uses whose first user,
    /// `insts[uk]`, is deferred into the expression tree of `insts[r]`
    /// ([`LowerCx::plan_values`]): `r`, when the tree reads the result
    /// before anything else may. The root must be emitted where it is and
    /// read its operands unconditionally (as every deferred instruction
    /// of its tree does), and no other user of the result in the block
    /// may be emitted before it: whichever read of the tree comes first
    /// then computes the result, on every path, and keeps it in its local
    /// for the others.
    fn tree_root(&self, f: &Function, insts: &[Inst], k: usize, uk: usize, root: &[u32], depth: &[u32]) -> Option<usize> {
        const MAX_SCAN: usize = 512;
        let u = insts[uk];
        if !self.deferred[u.index()] || self.multi_use[u.index()] || depth[uk] + 1 >= MAX_DEFER_DEPTH {
            return None;
        }
        let n = insts.len();
        let r = root[uk] as usize;
        let ri = insts[r];
        // A `return` of the values themselves pushes each once, in order.
        let returned = r + 1 == n && self.wasm_sig.sret.is_none() && matches!(*f.inst(ri), InstData::Return { .. });
        if n - k > MAX_SCAN || root[r] as usize != r || self.skip[ri.index()] {
            return None;
        }
        if !returned && (r + 1 >= n || !self.straight_line_user(ri)) {
            return None;
        }
        let v = f.first_result(insts[k]);
        let mut ok = true;
        for (w, &wi) in insts.iter().enumerate().skip(k + 1) {
            if (root[w] as usize) < r {
                for_each_lowered_arg(f, wi, |a| ok &= f.resolve(a) != v);
            }
        }
        ok.then_some(r)
    }

    /// Whether `inst` is a direct scalar call with one result and no scratch
    /// buffer or scratch local needs, safe to defer into an immediately
    /// following user whose prefix operands are pure and non-load.
    fn deferrable_call(&self, inst: Inst) -> bool {
        let f = self.func;
        let InstData::Call { callee, .. } = *f.inst(inst) else { return false };
        if self.is_const_query(inst) || f.num_results(inst) != 1 || self.tail_role.get(inst.index()).is_some_and(|&r| r != TailRole::None) {
            return false;
        }
        // An invoking call runs inside its `try_table`, where the block's
        // terminator emits it: never at the use of its result.
        if self.invoking.get(inst.index()) == Some(&true) {
            return false;
        }
        let decl = self.decls.func(callee);
        if decl.sig.variadic_from.is_some() || decl.sig.returns.len() != 1 {
            return false;
        }
        let rty = f.value_type(f.first_result(inst));
        if matches!(rty, Type::I128 | Type::V128 | Type::F16) {
            return false;
        }
        !decl.sig.params.iter().any(|p| matches!(p.ty, Type::I128 | Type::V128 | Type::F16) || p.purpose != ArgPurpose::Normal)
    }

    /// Whether `v` (and any deferred expression tree behind it) is completely
    /// pure and does not read memory, trap, or invoke a call.
    fn is_pure_nonload_val(&self, v: Value, depth: u32) -> bool {
        if depth > 16 {
            return false;
        }
        let f = self.func;
        let v = f.resolve(v);
        let Some(d) = f.value_inst(v) else { return true };
        if !self.skip[d.index()] {
            return true;
        }
        if !self.deferred[d.index()] {
            // Remat (const / stack_addr / symbol_addr) is pure and non-load.
            return true;
        }
        if self.deferrable(d) != Some(false) {
            return false;
        }
        let mut ok = true;
        f.for_each_arg(d, |a| {
            if ok {
                ok = self.is_pure_nonload_val(a, depth + 1);
            }
        });
        ok
    }

    /// Whether `ui` evaluates `v` once unconditionally and every operand it
    /// pushes onto the Wasm stack before `v` is pure and non-load (so deferring
    /// a `Call` defining `v` into `ui` preserves exact evaluation order wrt
    /// memory and traps, and uses no conflicting scratch locals).
    fn call_user_prefix_pure(&self, ui: Inst, v: Value) -> bool {
        let f = self.func;
        match *f.inst(ui) {
            InstData::Store { value, addr, .. } => {
                if f.resolve(value) != v || f.resolve(addr) == v || matches!(self.val_ty(value), Type::I128 | Type::F16) {
                    return false;
                }
                let (base, _) = self.fold_addr(addr, 0);
                self.is_pure_nonload_val(addr, 0) && self.is_pure_nonload_val(base, 0)
            }
            InstData::Call { callee, args } => {
                if self.is_const_query(ui) {
                    return false;
                }
                let decl = self.decls.func(callee);
                if decl.sig.variadic_from.is_some()
                    || decl.sig.params.iter().any(|p| matches!(p.ty, Type::I128 | Type::V128 | Type::F16))
                {
                    return false;
                }
                let list = f.list(args);
                if list.iter().filter(|&&a| f.resolve(a) == v).count() != 1 {
                    return false;
                }
                for &a in list {
                    if f.resolve(a) == v {
                        return true;
                    }
                    if !self.is_pure_nonload_val(a, 0) {
                        return false;
                    }
                }
                false
            }
            InstData::Return { args } => {
                if self.wasm_sig.sret.is_some() {
                    return false;
                }
                let list = f.list(args);
                if list.iter().filter(|&&a| f.resolve(a) == v).count() != 1 {
                    return false;
                }
                for &a in list {
                    if f.resolve(a) == v {
                        return true;
                    }
                    if !self.is_pure_nonload_val(a, 0) {
                        return false;
                    }
                }
                false
            }
            InstData::Binary { args: [a, b], .. } | InstData::Icmp { args: [a, b], .. } | InstData::Fcmp { args: [a, b], .. }
                if self.deferrable(ui) == Some(false) =>
            {
                let (ra, rb) = (f.resolve(a), f.resolve(b));
                (ra == v && rb != v) || (rb == v && ra != v && self.is_pure_nonload_val(ra, 0))
            }
            InstData::Unary { arg, .. } if self.deferrable(ui) == Some(false) => f.resolve(arg) == v,
            InstData::Brif { cond, then_dest, else_dest } => {
                f.resolve(cond) == v
                    && !f.list(then_dest.args).iter().any(|&a| f.resolve(a) == v)
                    && !f.list(else_dest.args).iter().any(|&a| f.resolve(a) == v)
            }
            _ => false,
        }
    }

    /// Whether the lowering of `inst` reads each operand once, outside of
    /// any `if` it emits: the first read of a value computed there is then
    /// executed whenever `inst` is.
    fn straight_line_user(&self, inst: Inst) -> bool {
        let f = self.func;
        let wide = f.inst_results(inst).any(|r| matches!(f.value_type(r), Type::I128 | Type::V128 | Type::F16));
        let mut wide_arg = false;
        f.for_each_arg(inst, |v| wide_arg |= matches!(self.val_ty(v), Type::I128 | Type::V128 | Type::F16));
        if wide || wide_arg {
            return false;
        }
        match *f.inst(inst) {
            InstData::Call { .. } if self.is_const_query(inst) => false,
            InstData::Store { .. } | InstData::Call { .. } | InstData::CallIndirect { .. } | InstData::MemOp { .. } => true,
            InstData::Binary { op: BinaryOp::Sdiv | BinaryOp::Udiv | BinaryOp::Srem | BinaryOp::Urem, .. } => true,
            _ => self.deferrable(inst).is_some(),
        }
    }

    /// If `inst` is a memory access whose `addr` operand is folded into its
    /// memarg by [`Self::push_mem_base`] (so `emit_local_get(addr)` is never
    /// emitted for that operand), returns the resolved `addr` value.
    fn folded_addr(&self, inst: Inst) -> Option<(Value, Option<Value>)> {
        let f = self.func;
        let (addr, offset, size, flags) = match *f.inst(inst) {
            InstData::Load { ty, addr, offset, flags } => (addr, offset, ty.bytes(), flags),
            InstData::Store { value, addr, offset, flags } => (addr, offset, self.val_ty(value).bytes(), flags),
            InstData::AtomicLoad { ty, addr, .. } | InstData::AtomicCas { ty, addr, .. } => (addr, 0, ty.bytes(), MemFlags::ALIGNED),
            InstData::AtomicStore { value, addr, .. } => (addr, 0, self.val_ty(value).bytes(), MemFlags::ALIGNED),
            // One instruction on the address with `atomics`; without, the
            // store that follows the load reads the address itself.
            InstData::AtomicRmw { ty, addr, .. } if self.atomics => (addr, 0, ty.bytes(), MemFlags::ALIGNED),
            _ => return None,
        };
        let resolved = f.resolve(addr);
        let (base, at) = self.fold_addr(addr, offset);
        if self.frame_access(base, at, size).is_some() {
            Some((resolved, None))
        } else if base != resolved && Self::memarg_offset(flags, at) {
            Some((resolved, Some(base)))
        } else {
            None
        }
    }

    /// Whether `inst` is an imported `__forge_is_constant*` intrinsic lowered
    /// directly to `0` without reading its arguments.
    fn is_const_query(&self, inst: Inst) -> bool {
        matches!(
            *self.func.inst(inst),
            InstData::Call { callee, .. }
                if self.decls.func(callee).linkage == forge_ir::Linkage::Import
                    && self.decls.func(callee).name.starts_with("__forge_is_constant")
        )
    }

    /// For a terminator `inst` that may drop unreachable edges (`Invoke`'s
    /// unwind edge on panic=abort, or `Switch`'s out-of-range / default-equal
    /// cases), whether lowering `inst` actually reads `v`.
    fn terminator_reads_value(&self, inst: Inst, v: Value) -> bool {
        let f = self.func;
        match *f.inst(inst) {
            InstData::Invoke { ref normal, .. } => f.list(normal.args).iter().any(|&a| f.resolve(a) == v),
            InstData::Switch { arg, table } => {
                let sw = &f.switches[table.index()];
                let max_key = match self.val_ty(arg) {
                    Type::I8 => u64::from(u8::MAX),
                    Type::I16 => u64::from(u16::MAX),
                    Type::I32 => u64::from(u32::MAX),
                    Type::I64 => u64::MAX,
                    _ => return false,
                };
                let same = |a: &BlockCall, b: &BlockCall| a.block == b.block && f.list(a.args) == f.list(b.args);
                // The cases `emit_switch` emits: of equal keys the first one wins,
                // and a case that goes where the default goes is the default.
                let mut seen = std::collections::HashSet::new();
                let mut has_live_case = false;
                let mut in_live_case = false;
                for &(key, ref bc) in &sw.cases {
                    if !seen.insert(key) {
                        continue;
                    }
                    if key <= max_key && !same(bc, &sw.default) {
                        has_live_case = true;
                        if f.list(bc.args).iter().any(|&a| f.resolve(a) == v) {
                            in_live_case = true;
                        }
                    }
                }
                (has_live_case && f.resolve(arg) == v)
                    || in_live_case
                    || f.list(sw.default.args).iter().any(|&a| f.resolve(a) == v)
            }
            _ => true,
        }
    }

    /// Matches `i32` `iadd(entry_param, iconst)` (in either operand order) where
    /// `entry_param` is a single-local entry block parameter.
    fn remat_param_add(&self, inst: Inst) -> Option<(u32, i32)> {
        let f = self.func;
        let InstData::Binary { op: BinaryOp::Iadd, args: [a, b] } = *f.inst(inst) else {
            return None;
        };
        if f.value_type(f.first_result(inst)) != Type::I32 {
            return None;
        }
        let entry = f.entry_block()?;
        let as_param_const = |p: Value, c: Value| -> Option<(u32, i32)> {
            let p = f.resolve(p);
            let c = f.resolve(c);
            let forge_ir::ValueDef::Param(pb, _) = f.value_def(p) else { return None };
            if pb != entry || f.value_type(p) != Type::I32 {
                return None;
            }
            let slot = self.value_locals[p.index()];
            if slot.hi != u32::MAX {
                return None;
            }
            let InstData::Iconst { imm, .. } = *f.value_inst_data(c)? else { return None };
            Some((slot.lo, imm as i32))
        };
        as_param_const(a, b).or_else(|| as_param_const(b, a))
    }

    /// Bytes it takes to write the result of `inst` at a use, for the
    /// values that can be: constants, addresses of the frame or of a symbol,
    /// and constant offsets from an immutable entry parameter.
    fn remat_cost(&self, inst: Inst, entry_immutable: bool) -> Option<u32> {
        let sleb_len = |v: i64| {
            let mut buf = Vec::with_capacity(10);
            sleb64(&mut buf, v);
            buf.len() as u32
        };
        let uleb_len = |v: u32| {
            let mut buf = Vec::with_capacity(5);
            uleb32(&mut buf, v);
            buf.len() as u32
        };
        Some(match *self.func.inst(inst) {
            InstData::Iconst { ty: Type::I8 | Type::I16 | Type::I32, imm } => 1 + sleb_len(i64::from(imm as i32)),
            InstData::Iconst { ty: Type::I64, imm } => 1 + sleb_len(imm),
            InstData::Fconst { ty: Type::F32, .. } => 5,
            InstData::Fconst { ty: Type::F64, .. } => 9,
            InstData::StackAddr { slot, offset } => {
                self.fp_local?;
                match (self.slot_offsets[slot.index()] as i32).wrapping_add(offset) {
                    0 => 2,
                    off => 4 + sleb_len(i64::from(off)),
                }
            }
            // `global.get __tls_base`, a relocated `i32.const`, `i32.add`.
            InstData::TlsAddr { .. } if self.atomics => 13,
            InstData::SymbolAddr { sym: Symbol::Data(data), .. } if self.is_thread_local(data) => 13,
            // A relocated `i32.const` keeps its five-byte immediate.
            InstData::SymbolAddr { sym: Symbol::Data(_), .. } | InstData::TlsAddr { .. } => 6,
            InstData::SymbolAddr { sym: Symbol::Func(_), offset } => {
                if offset == 0 { 6 } else { 8 + sleb_len(i64::from(offset)) }
            }
            InstData::Binary { op: BinaryOp::Iadd, .. } if entry_immutable => {
                let (loc, off) = self.remat_param_add(inst)?;
                let get = 1 + uleb_len(loc);
                if off == 0 { get } else { get + 2 + sleb_len(i64::from(off)) }
            }
            _ => return None,
        })
    }

    /// Whether `inst` may be emitted at the single use of its result
    /// instead of where the IR has it, and if so whether it reads memory.
    ///
    /// Its lowering must be straight-line, end in one `local.set` of the
    /// result, and use no scratch local nor the call scratch area: it is
    /// emitted in the middle of its user's lowering, which may hold values
    /// in both. It must also not depend on anything but its operands
    /// (locals nothing reassigns before the end of the block) and, for a
    /// load, memory.
    fn deferrable(&self, inst: Inst) -> Option<bool> {
        let f = self.func;
        if let PairUse::Lo(p) | PairUse::Hi(p) = self.pair_use[inst.index()] {
            return Some(matches!(self.pairs[p.index()], Some(Pair::LoadAtUse)));
        }
        if f.num_results(inst) != 1 {
            return None;
        }
        let ty = f.value_type(f.first_result(inst));
        let scalar = !matches!(ty, Type::I128 | Type::V128 | Type::F16);
        let pure = match *f.inst(inst) {
            InstData::Binary { op, .. } => {
                scalar
                    && match op {
                        BinaryOp::Iadd
                        | BinaryOp::Isub
                        | BinaryOp::Imul
                        | BinaryOp::Band
                        | BinaryOp::Bor
                        | BinaryOp::Bxor
                        | BinaryOp::Ishl
                        | BinaryOp::Ushr
                        | BinaryOp::Sshr
                        | BinaryOp::Smin
                        | BinaryOp::Smax
                        | BinaryOp::Umin
                        | BinaryOp::Umax
                        | BinaryOp::Fadd
                        | BinaryOp::Fsub
                        | BinaryOp::Fmul
                        | BinaryOp::Fdiv
                        | BinaryOp::Fmin
                        | BinaryOp::Fmax
                        | BinaryOp::Fcopysign => true,
                        // The narrow rotates and the 64-bit high products go through scratch locals.
                        BinaryOp::Rotl | BinaryOp::Rotr => matches!(ty, Type::I32 | Type::I64),
                        BinaryOp::Umulhi | BinaryOp::Smulhi => matches!(ty, Type::I8 | Type::I16 | Type::I32),
                        // The divisions trap: they stay where they are.
                        _ => false,
                    }
            }
            InstData::Unary { op, arg, .. } => {
                let from = self.val_ty(arg);
                scalar
                    && match op {
                        UnaryOp::NonNull
                        | UnaryOp::Ineg
                        | UnaryOp::Bnot
                        | UnaryOp::Clz
                        | UnaryOp::Ctz
                        | UnaryOp::Popcnt
                        | UnaryOp::Sext
                        | UnaryOp::Uext
                        | UnaryOp::Trunc
                        | UnaryOp::Fneg
                        | UnaryOp::Fabs
                        | UnaryOp::Sqrt
                        | UnaryOp::Floor
                        | UnaryOp::Ceil
                        | UnaryOp::FTrunc
                        | UnaryOp::Nearest
                        | UnaryOp::Round
                        | UnaryOp::FPromote
                        | UnaryOp::FDemote => true,
                        UnaryOp::Bitcast => !matches!(from, Type::I128 | Type::V128),
                        // From and to 128 bits these are library calls,
                        // and the narrow saturations use a scratch local.
                        UnaryOp::SToF | UnaryOp::UToF => from != Type::I128,
                        UnaryOp::FToSSat | UnaryOp::FToUSat => matches!(ty, Type::I32 | Type::I64),
                        _ => false,
                    }
            }
            InstData::Icmp { .. } | InstData::Fcmp { .. } => true,
            InstData::Select { .. } => scalar,
            InstData::StackAddr { .. } => self.fp_local.is_some(),
            // SIMD128 operations read their operands with `local.get`
            // only (no scratch local, no `if`), like the scalar ones
            // above: a vectorized loop's load-op-store chain stackifies.
            InstData::Vconst { .. }
            | InstData::VBinary { .. }
            | InstData::VUnary { .. }
            | InstData::VIcmp { .. }
            | InstData::VFcmp { .. }
            | InstData::Splat { .. }
            | InstData::VSelect { .. }
            | InstData::Shuffle { .. }
            | InstData::ExtractLane { .. }
            | InstData::InsertLane { .. } => true,
            InstData::Load { flags, .. } => {
                return ((scalar || ty == Type::V128) && !flags.contains(MemFlags::VOLATILE)).then_some(true);
            }
            _ => false,
        };
        pure.then_some(false)
    }

    /// Offset from the frame pointer of an access of `size` bytes at
    /// `addr + offset`, when `addr` is a `stack_addr` and the access stays
    /// inside the frame: `fp + offset` then cannot wrap, so the offset can
    /// go in the memarg (which, unlike the IR's offset, does not wrap).
    fn frame_access(&self, addr: Value, offset: i64, size: u32) -> Option<u32> {
        self.fp_local?;
        let InstData::StackAddr { slot, offset: slot_off } = *self.func.value_inst_data(addr)? else { return None };
        let at = i64::from(self.slot_offsets[slot.index()]) + i64::from(slot_off) + offset;
        (at >= 0 && at + i64::from(size) <= i64::from(self.frame_size)).then_some(at as u32)
    }

    /// `addr + offset` as a value and the sum of the constants added to it
    /// on the way (`iadd x, c`, a few deep), without wrapping.
    fn fold_addr(&self, addr: Value, offset: i32) -> (Value, i64) {
        let f = self.func;
        let (mut base, mut at) = (f.resolve(addr), i64::from(offset));
        for _ in 0..4 {
            let Some(&InstData::Binary { op: BinaryOp::Iadd, args: [a, b] }) = f.value_inst_data(base) else { break };
            let (a, b) = (f.resolve(a), f.resolve(b));
            let (x, c) = match (f.iconst_value(a), f.iconst_value(b)) {
                (_, Some(c)) => (a, c),
                (Some(c), None) => (b, c),
                (None, None) => break,
            };
            // Small steps only: the total stays far from wrapping.
            let c = i64::from(c as i32);
            if !(-LOW_MEMORY..LOW_MEMORY).contains(&c) {
                break;
            }
            base = x;
            at += c;
        }
        (base, at)
    }

    /// Whether the local of `v` holds a value below `n` (a power of two):
    /// a constant, or the `and` of a mask below it.
    fn below(&self, v: Value, n: u32) -> bool {
        let f = self.func;
        let fits = |v: Value| f.iconst_value(f.resolve(v)).is_some_and(|c| (c as u64 & f.value_type(f.resolve(v)).mask()) < u64::from(n));
        match f.value_inst_data(f.resolve(v)) {
            Some(InstData::Iconst { .. }) => fits(v),
            Some(&InstData::Binary { op: BinaryOp::Band, args: [a, b] }) => fits(a) || fits(b),
            _ => false,
        }
    }

    /// True if the local of `v` holds no bit above the width of its `i8` /
    /// `i16` type ([`LowerCx::plan_zext`]).
    #[inline]
    fn is_zero_extended(&self, v: Value) -> bool {
        self.zext[self.func.resolve(v).index()]
    }

    /// Which `i8` / `i16` values have locals that hold no bit above their
    /// width: comparison and overflow flags (0 or 1), narrow loads
    /// (`load8_u` / `load16_u`), small constants, parameters and call
    /// results the ABI zero-extends, bitwise operations of such values,
    /// and block parameters whose arguments all are (assumed of all of
    /// them at first, then dropped until nothing changes).
    fn plan_zext(&mut self) {
        let f = self.func;
        let narrow = |v: Value| matches!(f.value_type(v), Type::I8 | Type::I16);
        let mut zext: Vec<bool> = (0..f.values.len()).map(|v| narrow(Value::new(v))).collect();
        if let Some(entry) = f.entry_block() {
            let params = f.block_params(entry);
            for (k, &v) in params.iter().enumerate() {
                let abi = f.sig.params.get(k).filter(|_| params.len() == f.sig.params.len());
                zext[v.index()] &= abi.is_some_and(|p| p.ext == ArgExt::Zext && p.purpose == ArgPurpose::Normal);
            }
        }
        loop {
            let mut changed = false;
            let mut clear = |zext: &mut Vec<bool>, v: Value| {
                if zext[v.index()] {
                    zext[v.index()] = false;
                    changed = true;
                }
            };
            for &b in &f.layout {
                for &i in f.block_insts(b) {
                    let z = |v: Value| zext[f.resolve(v).index()];
                    let ok = match *f.inst(i) {
                        InstData::Icmp { .. } | InstData::Fcmp { .. } | InstData::Load { ty: Type::I8 | Type::I16, .. } => true,
                        // The narrow instructions of the threads proposal
                        // (`load8_u`, `rmw8.add_u`, ...) zero-extend.
                        InstData::AtomicLoad { .. } | InstData::AtomicRmw { .. } | InstData::AtomicCas { .. } if self.atomics => true,
                        InstData::Overflow { .. } => {
                            clear(&mut zext, f.result(i, 0));
                            true
                        }
                        InstData::Iconst { ty, imm } => imm >= 0 && imm as u64 <= ty.mask(),
                        InstData::Binary { op: BinaryOp::Band, args: [a, b] } => z(a) || z(b),
                        InstData::Binary { op: BinaryOp::Bor | BinaryOp::Bxor, args: [a, b] } => z(a) && z(b),
                        InstData::Select { args: [a, b], .. } => z(a) && z(b),
                        // At most the width of the operand: 16.
                        InstData::Unary { op: UnaryOp::Uext | UnaryOp::Clz | UnaryOp::Ctz | UnaryOp::Popcnt, .. } => true,
                        // Each result the signature zero-extends (several
                        // for a multi-value return).
                        InstData::Call { .. } | InstData::CallIndirect { .. } => {
                            let sig = match *f.inst(i) {
                                InstData::Call { callee, .. } => &self.decls.func(callee).sig,
                                InstData::CallIndirect { sig, .. } => &f.sigs[sig.index()],
                                _ => unreachable!(),
                            };
                            let n = f.num_results(i);
                            if sig.returns.len() == n {
                                for (k, r) in sig.returns.iter().enumerate() {
                                    if r.ext != ArgExt::Zext {
                                        clear(&mut zext, f.result(i, k));
                                    }
                                }
                                continue;
                            }
                            false
                        }
                        InstData::Jump { .. } | InstData::Brif { .. } | InstData::Switch { .. } | InstData::Invoke { .. } => {
                            f.for_each_dest(i, |bc| {
                                for (&arg, &param) in f.list(bc.args).iter().zip(f.block_params(bc.block)) {
                                    if !zext[f.resolve(arg).index()] {
                                        clear(&mut zext, param);
                                    }
                                }
                            });
                            continue;
                        }
                        _ => false,
                    };
                    if !ok {
                        for r in f.inst_results(i) {
                            clear(&mut zext, r);
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }
        self.zext = zext;
    }

    #[inline]
    fn alloc_local(&mut self, vt: ValType) -> u32 {
        let idx = self.num_params + self.non_param_locals.len() as u32;
        self.non_param_locals.push(vt);
        idx
    }

    fn scratch_i32(&mut self, k: usize) -> u32 {
        while self.scratch_i32.len() <= k {
            let l = self.alloc_local(ValType::I32);
            self.scratch_i32.push(l);
        }
        self.scratch_i32[k]
    }

    fn scratch_i64(&mut self, k: usize) -> u32 {
        while self.scratch_i64.len() <= k {
            let l = self.alloc_local(ValType::I64);
            self.scratch_i64.push(l);
        }
        self.scratch_i64[k]
    }

    #[inline]
    fn slot(&self, v: Value) -> LocalSlot {
        let r = self.func.resolve(v);
        let s = self.value_locals[r.index()];
        debug_assert_ne!(s.lo, u32::MAX, "unassigned local for {r}");
        s
    }

    #[inline]
    fn val_ty(&self, v: Value) -> Type {
        self.func.value_type(self.func.resolve(v))
    }

    // ------------------------------------------------------------------ low-level emitters

    #[inline]
    fn emit_op(&mut self, byte: u8) {
        self.code.push(byte);
        self.num_insts += 1;
        self.last_op = byte;
    }

    #[inline]
    fn emit_fc(&mut self, subop: u32) {
        self.emit_op(op::PREFIX_FC);
        uleb32(&mut self.code, subop);
    }

    /// Emits the instruction of a `__forge_wasm_*` pseudo-op in place of
    /// the call `inst` of it (see [`forge_ir::wasm_intrinsic`]).
    fn emit_wasm_intrinsic(&mut self, kind: WasmIntrinsicKind, inst: Inst, args: ValueList) -> Result<(), CodegenError> {
        match kind {
            // `core::arch::wasm32::memory_{size,grow}` of memory 0.
            WasmIntrinsicKind::MemorySize | WasmIntrinsicKind::MemoryGrow => {
                for &a in self.func.list(args) {
                    self.emit_local_get(self.slot(a).lo);
                }
                self.emit_op(if kind == WasmIntrinsicKind::MemorySize { op::MEMORY_SIZE } else { op::MEMORY_GROW });
                self.emit_op(0);
                let dst = self.slot(self.func.first_result(inst));
                self.emit_local_set(dst.lo);
            }
            // `core::arch::wasm32::memory_atomic_{wait32,wait64,notify}`:
            // `(address, expected, timeout)` or `(address, count)`, in
            // that order on the operand stack, at offset 0 of memory 0.
            WasmIntrinsicKind::MemoryAtomicWait32 | WasmIntrinsicKind::MemoryAtomicWait64 | WasmIntrinsicKind::MemoryAtomicNotify => {
                if !self.atomics {
                    // The object would declare `atomics` while its
                    // thread-locals and atomic operations are the
                    // single-threaded ones.
                    return Err(CodegenError::Unsupported(format!(
                        "{}: memory.atomic.wait / memory.atomic.notify need the wasm32 `atomics` target feature",
                        self.func.name
                    )));
                }
                let (subop, operands, align): (u32, &[ValType], u32) = match kind {
                    WasmIntrinsicKind::MemoryAtomicWait32 => (op::FE_MEMORY_ATOMIC_WAIT32, &[ValType::I32, ValType::I32, ValType::I64], 2),
                    WasmIntrinsicKind::MemoryAtomicWait64 => (op::FE_MEMORY_ATOMIC_WAIT64, &[ValType::I32, ValType::I64, ValType::I64], 3),
                    _ => (op::FE_MEMORY_ATOMIC_NOTIFY, &[ValType::I32, ValType::I32], 2),
                };
                let args: SmallVec<[Value; 3]> = self.func.list(args).iter().copied().collect();
                let typed = args.len() == operands.len()
                    && args.iter().zip(operands).all(|(&a, &want)| ir_type_to_wasm(self.val_ty(a)).as_slice() == [want])
                    && self.func.num_results(inst) == 1
                    && self.func.value_type(self.func.first_result(inst)) == Type::I32;
                if !typed {
                    return Err(CodegenError::Invalid(format!("{}: wrong signature for a memory.atomic pseudo-op", self.func.name)));
                }
                for &a in &args {
                    self.emit_local_get(self.slot(a).lo);
                }
                self.emit_fe(subop);
                self.emit_memarg(align, 0);
                let dst = self.slot(self.func.first_result(inst));
                self.emit_local_set(dst.lo);
            }
            // `llvm.wasm.throw(0, exception)`: `throw $__cpp_exception`.
            WasmIntrinsicKind::Throw => {
                let args: SmallVec<[Value; 2]> = self.func.list(args).iter().copied().collect();
                let typed = args.len() == 2 && args.iter().all(|&a| self.val_ty(a) == Type::I32) && self.func.num_results(inst) == 0;
                if !typed {
                    return Err(CodegenError::Invalid(format!("{}: wrong signature for the throw pseudo-op", self.func.name)));
                }
                if !self.decls.wasm_features.contains(WasmFeatures::EXCEPTION_HANDLING) {
                    return Err(CodegenError::Unsupported(format!(
                        "{}: `throw` needs the wasm32 `exception-handling` target feature",
                        self.func.name
                    )));
                }
                // LLVM numbers the tags it knows: 0 is `__cpp_exception`,
                // the only one a Rust panic or a C++ exception has.
                let tag = self.func.resolve(args[0]);
                if !matches!(self.func.value_inst_data(tag), Some(&InstData::Iconst { imm: 0, .. })) {
                    return Err(CodegenError::Unsupported(format!(
                        "{}: only the `__cpp_exception` tag (0) can be thrown on wasm32",
                        self.func.name
                    )));
                }
                self.features_used.insert(WasmFeatures::EXCEPTION_HANDLING);
                self.emit_local_get(self.slot(args[1]).lo);
                self.emit_exit(op::THROW);
                self.emit_tag_index();
            }
            // The address of the exception a pad caught, which one of
            // another tag does not have: that one is thrown again, to the
            // pad of this call when it is an invoking call.
            WasmIntrinsicKind::Catch => {
                let args: SmallVec<[Value; 1]> = self.func.list(args).iter().copied().collect();
                let typed = args.len() == 1
                    && self.val_ty(args[0]) == Type::I32
                    && self.func.num_results(inst) == 1
                    && self.func.value_type(self.func.first_result(inst)) == Type::I32;
                if !typed {
                    return Err(CodegenError::Invalid(format!("{}: wrong signature for the catch pseudo-op", self.func.name)));
                }
                if !self.decls.wasm_features.contains(WasmFeatures::EXCEPTION_HANDLING) {
                    return Err(CodegenError::Unsupported(format!(
                        "{}: `catch` needs the wasm32 `exception-handling` target feature",
                        self.func.name
                    )));
                }
                let dst = self.slot(self.func.first_result(inst)).lo;
                match self.shadow_of(args[0]) {
                    Some(shadow) => self.emit_exception_address(shadow, dst),
                    // No `exnref` follows an address that no landing pad
                    // of this function received: it is one of the tag's.
                    None => {
                        self.emit_local_get(self.slot(args[0]).lo);
                        self.emit_local_set(dst);
                    }
                }
            }
            // The marker of a guaranteed tail call is no instruction: its
            // result is its argument, where the call reads it.
            WasmIntrinsicKind::MustTail => {
                if self.tail_role.get(inst.index()) == Some(&TailRole::MarkerCopy) {
                    let a = self.func.list(args)[0];
                    self.emit_local_get(self.slot(a).lo);
                    let dst = self.slot(self.func.first_result(inst));
                    self.emit_local_set(dst.lo);
                }
            }
            // A baseline SIMD128 instruction (`core::arch::wasm32`): the
            // `v128` operands in argument order, then `0xFD opcode` with no
            // immediate, producing `i32` (`ret_i32`) or `v128`.
            WasmIntrinsicKind::Simd128 { opcode, arity, ret_i32 } => {
                let ret_ty = if ret_i32 { Type::I32 } else { Type::V128 };
                let operands = self.func.list(args);
                if operands.len() != usize::from(arity)
                    || operands.iter().any(|&a| self.val_ty(a) != Type::V128)
                    || self.func.num_results(inst) != 1
                    || self.func.value_type(self.func.first_result(inst)) != ret_ty
                {
                    return Err(CodegenError::Invalid(format!(
                        "SIMD128 instruction 0xFD {opcode:#x} takes {arity} v128 operands and returns one {ret_ty}"
                    )));
                }
                for &a in operands {
                    self.emit_local_get(self.slot(a).lo);
                }
                self.emit_fd(opcode);
                let dst = self.slot(self.func.first_result(inst));
                self.emit_local_set(dst.lo);
            }
            // A relaxed SIMD instruction (`core::arch::wasm32`'s
            // `*_relaxed_*`): the `v128` operands in argument order, then
            // `0xFD opcode` with no immediate. The opcodes start at 0x100,
            // so the ULEB takes two bytes (`0x100` is `80 02`).
            WasmIntrinsicKind::RelaxedSimd { opcode, arity } => {
                let operands = self.func.list(args);
                if operands.len() != usize::from(arity)
                    || operands.iter().any(|&a| self.val_ty(a) != Type::V128)
                    || self.func.num_results(inst) != 1
                    || self.func.value_type(self.func.first_result(inst)) != Type::V128
                {
                    return Err(CodegenError::Invalid(format!(
                        "relaxed SIMD instruction 0xFD {opcode:#x} takes {arity} v128 operands and returns one v128"
                    )));
                }
                for &a in operands {
                    self.emit_local_get(self.slot(a).lo);
                }
                // `emit_fd` records `simd128`, which `relaxed-simd` implies.
                self.features_used.insert(WasmFeatures::RELAXED_SIMD);
                self.emit_fd(opcode);
                let dst = self.slot(self.func.first_result(inst));
                self.emit_local_set(dst.lo);
            }
        }
        Ok(())
    }

    /// An instruction of the threads proposal (`0xFE` prefix): the object
    /// then declares the `atomics` feature.
    #[inline]
    fn emit_fe(&mut self, subop: u32) {
        self.features_used.insert(WasmFeatures::ATOMICS);
        self.emit_op(op::PREFIX_FE);
        uleb32(&mut self.code, subop);
    }

    #[inline]
    fn emit_fd(&mut self, subop: u32) {
        self.features_used.insert(WasmFeatures::SIMD128);
        self.emit_op(op::PREFIX_FD);
        uleb32(&mut self.code, subop);
    }

    #[inline]
    fn emit_local_op(&mut self, kind: LocalOpKind, opcode: u8, idx: u32) {
        self.local_ops.push(LocalOp { off: self.code.len() as u32, idx, kind });
        self.emit_op(opcode);
        uleb32(&mut self.code, idx);
    }

    /// Pushes the value of local `idx`: the local itself, or what stands
    /// for it ([`LocalSrc`]).
    fn emit_local_get(&mut self, idx: u32) {
        match self.local_src.get(idx as usize).copied().unwrap_or(LocalSrc::Local) {
            LocalSrc::Local => {}
            LocalSrc::Remat(inst) => return self.emit_remat(inst),
            LocalSrc::Pending(inst) => {
                // The instruction ends in `local.set idx`, which the read
                // below cancels (`locals::compact`) unless the user reads
                // the value again.
                self.local_src[idx as usize] = LocalSrc::Local;
                if let Err(e) = self.emit_inst(inst) {
                    self.deferred_err.get_or_insert(e);
                }
            }
        }
        self.emit_local_op(LocalOpKind::Get, op::LOCAL_GET, idx);
    }

    /// `i32.eqz` / `i64.eqz` of a condition: recorded with the comparisons
    /// so `locals::compact` may drop or invert it before a `br_if`.
    fn emit_eqz(&mut self, opc: u8) {
        self.brif_cmps.push(self.code.len() as u32);
        self.emit_op(opc);
    }

    #[inline]
    fn emit_local_set(&mut self, idx: u32) {
        self.emit_local_op(LocalOpKind::Set, op::LOCAL_SET, idx);
        self.last_set = (self.code.len(), idx);
    }

    #[inline]
    fn emit_local_tee(&mut self, idx: u32) {
        self.emit_local_op(LocalOpKind::Tee, op::LOCAL_TEE, idx);
    }

    /// Writes a rematerialized value ([`LocalSrc::Remat`]) at its use.
    fn emit_remat(&mut self, inst: Inst) {
        match *self.func.inst(inst) {
            InstData::Iconst { ty: Type::I64, imm } => self.emit_i64_const(imm),
            InstData::Iconst { imm, .. } => self.emit_i32_const(imm as i32),
            InstData::Fconst { ty: Type::F32, bits } => self.emit_f32_const(bits as u32),
            InstData::Fconst { bits, .. } => self.emit_f64_const(bits),
            InstData::StackAddr { slot, offset } => {
                let fp = self.fp_local.expect("stack_addr without frame");
                let total_off = (self.slot_offsets[slot.index()] as i32).wrapping_add(offset);
                self.emit_local_get(fp);
                if total_off != 0 {
                    self.emit_i32_const(total_off);
                    self.emit_op(op::I32_ADD);
                }
            }
            InstData::SymbolAddr { sym, offset } => self.emit_symbol_addr(sym, offset),
            InstData::TlsAddr { data } => self.emit_tls_addr(data, 0),
            InstData::Binary { op: BinaryOp::Iadd, .. } => {
                let (loc, off) = self.remat_param_add(inst).expect("remat param iadd");
                self.emit_local_get(loc);
                if off != 0 {
                    self.emit_i32_const(off);
                    self.emit_op(op::I32_ADD);
                }
            }
            ref other => unreachable!("not rematerializable: {other:?}"),
        }
    }

    #[inline]
    fn emit_i32_const(&mut self, v: i32) {
        if v == 0 {
            self.zero_consts.push(self.code.len() as u32);
        }
        self.emit_op(op::I32_CONST);
        sleb32(&mut self.code, v);
    }

    #[inline]
    fn emit_i64_const(&mut self, v: i64) {
        if v == 0 {
            self.zero_consts.push(self.code.len() as u32);
        }
        self.emit_op(op::I64_CONST);
        sleb64(&mut self.code, v);
    }

    #[inline]
    fn emit_f32_const(&mut self, bits: u32) {
        if bits == 0 {
            self.zero_consts.push(self.code.len() as u32);
        }
        self.emit_op(op::F32_CONST);
        self.code.extend_from_slice(&bits.to_le_bytes());
    }

    #[inline]
    fn emit_f64_const(&mut self, bits: u64) {
        if bits == 0 {
            self.zero_consts.push(self.code.len() as u32);
        }
        self.emit_op(op::F64_CONST);
        self.code.extend_from_slice(&bits.to_le_bytes());
    }

    fn emit_global_get_sp(&mut self) {
        self.uses_stack_pointer = true;
        self.emit_op(op::GLOBAL_GET);
        let offset = self.code.len() as u32;
        uleb32_padded5(&mut self.code, 0);
        self.relocs.push(Reloc {
            offset,
            kind: RelocKind::WasmGlobalIndexLeb,
            target: RelocTarget::WasmStackPointer,
            addend: 0,
        });
    }

    fn emit_global_set_sp(&mut self) {
        self.uses_stack_pointer = true;
        self.emit_op(op::GLOBAL_SET);
        let offset = self.code.len() as u32;
        uleb32_padded5(&mut self.code, 0);
        self.relocs.push(Reloc {
            offset,
            kind: RelocKind::WasmGlobalIndexLeb,
            target: RelocTarget::WasmStackPointer,
            addend: 0,
        });
    }

    #[inline]
    fn emit_memarg(&mut self, align_log2: u32, offset: u32) {
        uleb32(&mut self.code, align_log2);
        uleb32(&mut self.code, offset);
    }

    #[inline]
    fn emit_ctl(&mut self, kind: Ctl) {
        self.ctl_ops.push(CtlOp { off: self.code.len() as u32, kind });
    }

    /// `return` or `unreachable`.
    #[inline]
    fn emit_exit(&mut self, opcode: u8) {
        self.emit_ctl(Ctl::Exit);
        self.emit_op(opcode);
    }

    /// `br_table` over `depths`, then `default`.
    fn emit_br_table(&mut self, depths: &[u32], default: u32) {
        let start = self.ctl_targets.len() as u32;
        self.ctl_targets.extend_from_slice(depths);
        self.ctl_targets.push(default);
        self.emit_ctl(Ctl::BrTable { start, len: depths.len() as u32 + 1 });
        self.emit_op(op::BR_TABLE);
        uleb32(&mut self.code, depths.len() as u32);
        for &d in depths {
            uleb32(&mut self.code, d);
        }
        uleb32(&mut self.code, default);
    }

    #[inline]
    fn emit_block(&mut self, label: Label) {
        self.emit_ctl(Ctl::Block);
        self.emit_op(op::BLOCK);
        self.code.push(op::BLOCK_VOID);
        self.labels.push(label);
    }

    #[inline]
    fn emit_loop(&mut self, label: Label) {
        self.emit_ctl(Ctl::Loop);
        self.emit_op(op::LOOP);
        self.code.push(op::BLOCK_VOID);
        self.labels.push(label);
    }

    #[inline]
    fn emit_if(&mut self) {
        self.emit_ctl(Ctl::If);
        self.emit_op(op::IF);
        self.code.push(op::BLOCK_VOID);
        self.labels.push(Label::Anon);
    }

    #[inline]
    fn emit_else(&mut self) {
        self.emit_ctl(Ctl::Else);
        self.emit_op(op::ELSE);
    }

    #[inline]
    fn emit_end(&mut self) {
        // `br 0` to the end of the block it closes: falling through does the same.
        if self.last_op == op::BR && self.last_br == (self.code.len() - 2, 0) && !matches!(self.labels.last(), Some(Label::Loop(_) | Label::AnonLoop)) {
            self.code.truncate(self.code.len() - 2);
            let br = self.ctl_ops.pop();
            debug_assert!(matches!(br, Some(CtlOp { kind: Ctl::Br(0), .. })));
            self.num_insts -= 1;
        }
        self.emit_ctl(Ctl::End);
        self.emit_op(op::END);
        self.labels.pop().expect("label stack underflow");
    }

    #[inline]
    fn emit_br(&mut self, depth: u32) {
        self.last_br = (self.code.len(), depth);
        self.emit_ctl(Ctl::Br(depth));
        self.emit_op(op::BR);
        uleb32(&mut self.code, depth);
    }

    #[inline]
    fn emit_br_if(&mut self, depth: u32) {
        self.emit_ctl(Ctl::BrIf(depth));
        self.emit_op(op::BR_IF);
        uleb32(&mut self.code, depth);
    }

    fn find_label_depth(&self, target: Label) -> Option<u32> {
        self.labels.iter().rev().position(|&l| l == target).map(|p| p as u32)
    }

    // ------------------------------------------------------------------ structured CFG (reducible)

    /// A loop emitted rotated: its header `h` (a test and a few
    /// instructions, run again where each back edge leaves) sits inside a
    /// `block` whose `br_if` guards a `loop` around the body, whose back
    /// edges end in `br_if` to it, and the exit follows the `block`. Each
    /// iteration then takes one `br_if` where it took an `if` and a `br`.
    /// Returns the condition and whether the loop goes on when it is true,
    /// the edge into the body and the exit edge.
    fn rotation(&self, info: &ReducibleInfo, h: Block) -> Option<(Value, bool, BlockCall, BlockCall)> {
        let stays_on_then = info.loop_side[h.index()]?;
        let f = self.func;
        let term = f.terminator(h)?;
        let InstData::Brif { cond, then_dest, else_dest } = *f.inst(term) else { return None };
        if !f.list(then_dest.args).is_empty() || !f.list(else_dest.args).is_empty() {
            return None;
        }
        // A header that is its test (and an instruction), without side
        // effects, is cheap to run again; a longer one costs more bytes
        // than the branch it saves is worth.
        let insts = f.block_insts(h);
        let body = &insts[..insts.len() - 1];
        let emitted = body.iter().filter(|&&i| !self.skip[i.index()] || self.deferred[i.index()]).count();
        if emitted > 1
            || body.iter().any(|&i| {
                !matches!(
                    *f.inst(i),
                    InstData::Iconst { .. }
                        | InstData::Fconst { .. }
                        | InstData::Unary { .. }
                        | InstData::Binary { .. }
                        | InstData::Icmp { .. }
                        | InstData::Fcmp { .. }
                        | InstData::Select { .. }
                        | InstData::Load { .. }
                        | InstData::StackAddr { .. }
                        | InstData::SymbolAddr { .. }
                )
            })
        {
            return None;
        }
        Some(if stays_on_then { (cond, true, then_dest, else_dest) } else { (cond, false, else_dest, then_dest) })
    }

    fn push_loop_test(&mut self, cond: Value, stays_on_true: bool) -> Result<(), CodegenError> {
        if stays_on_true {
            self.push_cond_i32(cond);
            Ok(())
        } else {
            self.push_not_cond_i32(cond)
        }
    }

    fn debug_assert_no_pending_multi_use(&self, b: Block) {
        if cfg!(debug_assertions) {
            for &inst in self.func.block_insts(b) {
                if self.multi_use[inst.index()] {
                    let dst = self.slot(self.func.first_result(inst)).lo;
                    debug_assert!(
                        !matches!(self.local_src.get(dst as usize), Some(LocalSrc::Pending(_))),
                        "multi-use deferred instruction {inst} in {b} was not emitted before branching"
                    );
                }
            }
        }
    }

    fn debug_assert_no_pending(&self, b: Block) {
        if cfg!(debug_assertions) {
            for &inst in self.func.block_insts(b) {
                if self.deferred[inst.index()] {
                    let dst = self.slot(self.func.first_result(inst)).lo;
                    debug_assert!(
                        !matches!(self.local_src.get(dst as usize), Some(LocalSrc::Pending(_))),
                        "deferred instruction {inst} in {b} was not consumed before leaving {b}"
                    );
                }
            }
        }
    }

    fn emit_reducible_tree(&mut self, info: &ReducibleInfo, root: Block) -> Result<(), CodegenError> {
        // Explicit work stack so deep dominator/branch/merge chains do not
        // overflow the host thread stack (e.g. unrolled debug functions with
        // hundreds or thousands of sequential overflow checks).
        struct SwitchState {
            from: Block,
            arg: Value,
            ty: Type,
            default_label: usize,
            cases: SwitchCases,
        }

        enum TreeWork {
            EmitTree(Block),
            EmitNode(Block),
            CloseMerge(Block),
            EmitTerminator(Block),
            AssertNoPending(Block),
            EmitBranch {
                from: Block,
                bc: BlockCall,
            },
            FinishIfElse {
                from: Block,
                else_dest: BlockCall,
            },
            SwitchBsearch {
                table_idx: u32,
                start: u32,
                end: u32,
            },
            SwitchLinearCase {
                table_idx: u32,
                idx: u32,
            },
            SwitchPivotIf {
                table_idx: u32,
                idx: u32,
            },
            SwitchBrDefault {
                table_idx: u32,
            },
            EmitEnd,
            EmitElse,
        }

        let mut work = vec![TreeWork::EmitTree(root)];
        let mut switch_tables: Vec<SwitchState> = Vec::new();

        while let Some(item) = work.pop() {
            match item {
                TreeWork::EmitTree(b) => {
                    if self.frame_home == Some(Some(b)) {
                        self.emit_prologue();
                    }
                    if info.is_loop_header[b.index()]
                        && let Some((cond, stays, body, exit)) = self.rotation(info, b)
                    {
                        self.emit_block(Label::LoopExit(b));
                        self.emit_block_body(b)?;
                        self.push_loop_test(cond, !stays)?;
                        self.debug_assert_no_pending(b);
                        self.emit_br_if(0);
                        self.emit_loop(Label::Loop(b));
                        work.push(TreeWork::EmitBranch { from: b, bc: exit });
                        work.push(TreeWork::EmitEnd);
                        work.push(TreeWork::EmitEnd);
                        work.push(TreeWork::EmitBranch { from: b, bc: body });
                    } else if info.is_loop_header[b.index()] {
                        self.emit_loop(Label::Loop(b));
                        work.push(TreeWork::EmitEnd);
                        work.push(TreeWork::EmitNode(b));
                    } else {
                        work.push(TreeWork::EmitNode(b));
                    }
                }
                TreeWork::EmitNode(b) => {
                    let merges = &info.merge_children[b.index()];
                    // Open enclosing `block`s for merge children in reverse RPO order so the
                    // earliest merge child is the innermost block. Any shared edge-copy
                    // stubs for a merge sit immediately inside its `block`.
                    for &m in merges.iter().rev() {
                        match self.typed_merge[m.index()].then(|| self.merge_type(m)).flatten() {
                            Some(vt) => {
                                self.emit_ctl(Ctl::Block);
                                self.emit_op(op::BLOCK);
                                self.code.push(vt as u8);
                                self.labels.push(Label::Block(m));
                            }
                            None => {
                                self.emit_block(Label::Block(m));
                                if let Some(stubs) = self.merge_stubs.get(m.index()) {
                                    for &sid in stubs.clone().iter().rev() {
                                        self.emit_block(Label::Stub(sid));
                                    }
                                }
                            }
                        }
                    }

                    // Emit non-terminator instructions of `b`, then its terminator.
                    self.emit_block_body(b)?;

                    // Close each merge block (and its inner edge-copy stubs) and emit its dominator subtree.
                    for &m in merges.iter().rev() {
                        work.push(TreeWork::EmitTree(m));
                        work.push(TreeWork::CloseMerge(m));
                    }
                    work.push(TreeWork::EmitTerminator(b));
                }
                TreeWork::CloseMerge(m) => {
                    if self.typed_merge[m.index()] {
                        // Every edge into `m` ends in a `br` (the one that falls
                        // through lost its `br 0`, its argument is on the stack);
                        // anything else before the `end` (a void `if` both arms of
                        // which branch out) is never run past.
                        if !matches!(self.last_op, op::BR | op::BR_TABLE | op::RETURN | op::UNREACHABLE | op::RETURN_CALL | op::RETURN_CALL_INDIRECT) {
                            self.emit_exit(op::UNREACHABLE);
                        }
                        self.emit_end();
                        let p = self.slot(self.func.block_params(m)[0]).lo;
                        self.emit_local_set(p);
                    } else {
                        if let Some(stubs) = self.merge_stubs.get(m.index()).filter(|s| !s.is_empty()).cloned() {
                            let n = stubs.len();
                            for (idx, sid) in stubs.into_iter().enumerate() {
                                self.emit_end(); // close Label::Stub(sid)
                                self.emit_stub_copies(sid);
                                if idx + 1 < n {
                                    let depth = self
                                        .find_label_depth(Label::Block(m))
                                        .expect("merge block encloses its edge stubs");
                                    self.emit_br(depth);
                                }
                            }
                        }
                        self.emit_end();
                    }
                }
                TreeWork::EmitTerminator(b) => {
                    let term = self.func.terminator(b).ok_or_else(|| CodegenError::Invalid(format!("{b} has no terminator")))?;
                    if let Some(tail) = self.tail_calls.get(b.index()).copied().flatten() {
                        self.emit_tail_call(b, tail)?;
                        self.debug_assert_no_pending(b);
                        continue;
                    }
                    if cfg!(debug_assertions) {
                        work.push(TreeWork::AssertNoPending(b));
                    }
                    match *self.func.inst(term) {
                        InstData::Jump { ref dest } => {
                            self.debug_assert_no_pending_multi_use(b);
                            work.push(TreeWork::EmitBranch { from: b, bc: *dest });
                        }
                        InstData::Invoke { ref normal, ref unwind, .. } if self.has_pads => {
                            // The landing pad and all it alone leads to sit in the
                            // `block` the call leaves when it returns: the pad never
                            // falls out of it, and the normal path follows.
                            self.emit_invoking_call(b, unwind.block)?;
                            work.push(TreeWork::EmitBranch { from: b, bc: *normal });
                            work.push(TreeWork::EmitEnd);
                            work.push(TreeWork::EmitBranch { from: b, bc: *unwind });
                        }
                        InstData::Invoke { ref normal, .. } => {
                            // panic=abort on wasm32: unwind edge is never taken.
                            self.debug_assert_no_pending_multi_use(b);
                            work.push(TreeWork::EmitBranch { from: b, bc: *normal });
                        }
                        InstData::Brif { cond, ref then_dest, ref else_dest } => {
                            // An arm that is a bare `br` needs no `if`: `br_if` takes
                            // it and the other arm follows. Neither arm falls through,
                            // so nothing is needed after the `if` either.
                            if let Some(label) = self.bare_branch(info, b, then_dest) {
                                self.push_cond_i32(cond);
                                self.debug_assert_no_pending_multi_use(b);
                                let depth = self.find_label_depth(label).ok_or_else(|| CodegenError::Invalid(format!("missing label for {}", then_dest.block)))?;
                                self.emit_br_if(depth);
                                work.push(TreeWork::EmitBranch { from: b, bc: *else_dest });
                            } else if let Some(label) = self.bare_branch(info, b, else_dest) {
                                self.push_not_cond_i32(cond)?;
                                self.debug_assert_no_pending_multi_use(b);
                                let depth = self.find_label_depth(label).ok_or_else(|| CodegenError::Invalid(format!("missing label for {}", else_dest.block)))?;
                                self.emit_br_if(depth);
                                work.push(TreeWork::EmitBranch { from: b, bc: *then_dest });
                            } else {
                                self.push_cond_i32(cond);
                                self.debug_assert_no_pending_multi_use(b);
                                self.emit_if();
                                work.push(TreeWork::FinishIfElse { from: b, else_dest: *else_dest });
                                work.push(TreeWork::EmitBranch { from: b, bc: *then_dest });
                            }
                        }
                        InstData::Switch { arg, table } => {
                            self.debug_assert_no_pending_multi_use(b);
                            let default = self.func.switches[table.index()].default;
                            let prepared = {
                                let sw = &self.func.switches[table.index()];
                                self.prepare_switch(arg, &sw.cases, &sw.default)?
                            };
                            let Some((ty, sorted)) = prepared else {
                                work.push(TreeWork::EmitBranch { from: b, bc: default });
                                continue;
                            };
                            if let Some((arms, default_arm)) =
                                self.try_emit_switch_br_table(arg, ty, &sorted, &default, &|cx, bc| cx.bare_branch(info, b, bc))?
                            {
                                // No arm falls through: each ends in a branch, a return or a trap.
                                if default_arm {
                                    work.push(TreeWork::EmitBranch { from: b, bc: default });
                                    work.push(TreeWork::EmitEnd);
                                }
                                for bc in arms.into_iter().rev() {
                                    work.push(TreeWork::EmitBranch { from: b, bc });
                                    work.push(TreeWork::EmitEnd);
                                }
                            } else {
                                // Sparse switch: balanced binary search tree (or linear for <= 4 cases).
                                let default_label = self.labels.len();
                                self.emit_block(Label::Anon);
                                let table_idx = switch_tables.len() as u32;
                                let len = sorted.len() as u32;
                                switch_tables.push(SwitchState {
                                    from: b,
                                    arg,
                                    ty,
                                    default_label,
                                    cases: sorted,
                                });
                                work.push(TreeWork::EmitBranch { from: b, bc: default });
                                work.push(TreeWork::EmitEnd);
                                work.push(TreeWork::SwitchBsearch {
                                    table_idx,
                                    start: 0,
                                    end: len,
                                });
                            }
                        }
                        InstData::Return { args } => {
                            self.emit_return(b, self.func.list(args))?;
                        }
                        InstData::Trap { .. } => {
                            self.debug_assert_no_pending_multi_use(b);
                            self.emit_exit(op::UNREACHABLE);
                        }
                        _ => unreachable!("non-terminator at end of {b}"),
                    }
                }
                TreeWork::AssertNoPending(b) => {
                    self.debug_assert_no_pending(b);
                }
                TreeWork::EmitBranch { from, bc } => {
                    if let Some(dst) = self.emit_reducible_branch_inner(info, from, &bc)? {
                        work.push(TreeWork::EmitTree(dst));
                    }
                }
                TreeWork::FinishIfElse { from, else_dest } => {
                    if matches!(self.last_op, op::RETURN | op::UNREACHABLE | op::BR | op::BR_TABLE | op::RETURN_CALL | op::RETURN_CALL_INDIRECT) {
                        // The arm leaves before its end: the other one
                        // needs no `else`, it follows the `if`.
                        self.emit_end();
                        work.push(TreeWork::EmitBranch { from, bc: else_dest });
                    } else {
                        self.emit_else();
                        work.push(TreeWork::EmitEnd);
                        work.push(TreeWork::EmitBranch { from, bc: else_dest });
                    }
                }
                TreeWork::SwitchBsearch { table_idx, start, end } => {
                    if end - start <= 4 {
                        work.push(TreeWork::SwitchBrDefault { table_idx });
                        for idx in (start..end).rev() {
                            work.push(TreeWork::SwitchLinearCase { table_idx, idx });
                        }
                    } else {
                        let mid = start + (end - start) / 2;
                        let st = &switch_tables[table_idx as usize];
                        let (pivot, pivot_bc) = st.cases[mid as usize];
                        let (from, arg, ty) = (st.from, st.arg, st.ty);
                        self.push_ult_const(arg, ty, pivot);
                        self.emit_if();
                        work.push(TreeWork::EmitEnd);
                        work.push(TreeWork::EmitEnd);
                        work.push(TreeWork::SwitchBsearch { table_idx, start: mid + 1, end });
                        work.push(TreeWork::EmitElse);
                        work.push(TreeWork::EmitBranch { from, bc: pivot_bc });
                        work.push(TreeWork::SwitchPivotIf { table_idx, idx: mid });
                        work.push(TreeWork::EmitElse);
                        work.push(TreeWork::SwitchBsearch { table_idx, start, end: mid });
                    }
                }
                TreeWork::SwitchLinearCase { table_idx, idx } => {
                    let st = &switch_tables[table_idx as usize];
                    let (val, bc) = st.cases[idx as usize];
                    let (from, arg, ty) = (st.from, st.arg, st.ty);
                    self.push_eq_const(arg, ty, val);
                    if let Some(depth) = self.bare_branch(info, from, &bc).and_then(|l| self.find_label_depth(l)) {
                        self.emit_br_if(depth);
                    } else {
                        self.emit_if();
                        work.push(TreeWork::EmitEnd);
                        work.push(TreeWork::EmitBranch { from, bc });
                    }
                }
                TreeWork::SwitchPivotIf { table_idx, idx } => {
                    let st = &switch_tables[table_idx as usize];
                    let pivot = st.cases[idx as usize].0;
                    self.push_eq_const(st.arg, st.ty, pivot);
                    self.emit_if();
                }
                TreeWork::SwitchBrDefault { table_idx } => {
                    let default_label = switch_tables[table_idx as usize].default_label;
                    self.emit_br((self.labels.len() - 1 - default_label) as u32);
                }
                TreeWork::EmitEnd => self.emit_end(),
                TreeWork::EmitElse => self.emit_else(),
            }
        }
        Ok(())
    }

    /// The Wasm type of the single param of `m`, when it is one value.
    fn merge_type(&self, m: Block) -> Option<ValType> {
        let params = self.func.block_params(m);
        if params.len() != 1 {
            return None;
        }
        // An exception pointer travels with its `exnref`: two locals.
        if self.shadow_of(params[0]).is_some() {
            return None;
        }
        let tys = ir_type_to_wasm(self.val_ty(params[0]));
        (tys.len() == 1).then(|| tys[0])
    }

    /// Picks the merges whose `block` gets a result: a single param of one
    /// Wasm value, which the forward edges carry on the operand stack
    /// (`value; br $m`) instead of each writing the param's local, set once
    /// after the `end` (where `locals::compact` keeps it on the stack for
    /// its first reader). That saves a `local.set` per edge and the
    /// `local.get` after the `end` when every edge computes its argument
    /// right at the branch: a constant, a value emitted where it is read
    /// (deferred), or the last value its block computes before a `jump`.
    /// An argument already in a local (a param, a value read again) would
    /// cost a `local.get` there, where the untyped copy often coalesces
    /// away and leaves a bare `br_if`.
    fn plan_typed_merges(&mut self, info: &ReducibleInfo) {
        let f = self.func;
        let mut uses = vec![0u32; f.values.len()];
        for (_, i) in f.layout_insts() {
            for_each_lowered_arg(f, i, |v| uses[f.resolve(v).index()] += 1);
        }
        // Block index -> bytes the result saves (`None`: no candidate).
        let mut score: Vec<Option<i32>> = vec![None; f.blocks.len()];
        for &b in &f.layout {
            if info.rpo_pos[b.index()] == u32::MAX {
                continue;
            }
            let Some(term) = f.terminator(b) else { continue };
            let is_jump = matches!(*f.inst(term), InstData::Jump { .. } | InstData::Invoke { .. });
            let mut visit = |bc: &BlockCall| {
                let m = bc.block;
                if !info.is_merge[m.index()] || info.rpo_pos[m.index()] <= info.rpo_pos[b.index()] || self.merge_type(m).is_none() {
                    return;
                }
                let v = f.resolve(f.list(bc.args)[0]);
                let friendly = matches!(self.local_src.get(self.value_locals[v.index()].lo as usize), Some(LocalSrc::Remat(_)))
                    || f.value_inst(v).is_some_and(|d| {
                        uses[v.index()] == 1
                            && f.block_insts(b).contains(&d)
                            && ((self.deferred[d.index()] && !self.multi_use[d.index()])
                                || (is_jump && self.last_emitted(b) == Some(d)))
                    });
                // A friendly edge saves its `local.set`; another one costs a
                // `local.get` where its copy would often have coalesced
                // away, and on a conditional branch may cost a bare `br_if`.
                *score[m.index()].get_or_insert(2) += if friendly { 2 } else if is_jump { -2 } else { -4 };
            };
            if let InstData::Invoke { ref normal, .. } = *f.inst(term) {
                visit(normal);
            } else {
                f.for_each_dest(term, visit);
            }
        }
        for (t, sc) in self.typed_merge.iter_mut().zip(score) {
            *t = sc.is_some_and(|sc| sc > 0);
        }
    }

    /// The instruction of `b`'s body that [`LowerCx::emit_block_body`]
    /// emits last.
    fn last_emitted(&self, b: Block) -> Option<Inst> {
        let insts = self.func.block_insts(b);
        let body = &insts[..insts.len().saturating_sub(1)];
        body.iter()
            .rev()
            .find(|&&i| self.sink[i.index()])
            .or_else(|| body.iter().rev().find(|&&i| !self.skip[i.index()]))
            .copied()
    }

    /// Extract all stub-eligible `(param_idx, StubArgKey, sample_arg)` assignments
    /// for forward edge `bc`, plus whether every non-trivial copy of `bc` is covered.
    #[allow(clippy::type_complexity)]
    fn stub_eligible_entries(
        &self,
        info: &ReducibleInfo,
        idom: Block,
        bc: &BlockCall,
        def_block: &[Block],
    ) -> (SmallVec<[(u32, StubArgKey, Value); 4]>, bool) {
        let f = self.func;
        let params = f.block_params(bc.block);
        let args = f.list(bc.args);
        if params.is_empty() || params.len() != args.len() {
            return (SmallVec::new(), false);
        }
        // Keep exception-shadow merges out of partial/full stubs so `exnref`
        // parallel copies stay intact.
        if !self.exn_shadow.is_empty() && params.iter().any(|&p| self.shadow_of(p).is_some()) {
            return (SmallVec::new(), false);
        }
        let mut entries = SmallVec::new();
        let mut is_full = true;
        for (idx, (&arg, &param)) in args.iter().zip(params).enumerate() {
            let v = f.resolve(arg);
            let src = self.slot(v);
            let dst = self.slot(param);
            if src.lo == dst.lo && (src.hi == u32::MAX || src.hi == dst.hi) {
                continue;
            }
            let key = match self.local_src.get(src.lo as usize).copied().unwrap_or(LocalSrc::Local) {
                LocalSrc::Pending(_) => None,
                LocalSrc::Remat(inst) => match *f.inst(inst) {
                    InstData::Iconst { ty, imm } => Some(StubArgKey::Iconst(ty, imm)),
                    InstData::Fconst { ty, bits } => Some(StubArgKey::Fconst(ty, bits)),
                    InstData::StackAddr { slot, offset } if self.frame_live(idom) => {
                        Some(StubArgKey::StackAddr(slot, offset))
                    }
                    InstData::SymbolAddr { sym, offset } => Some(StubArgKey::SymbolAddr(sym, offset)),
                    InstData::TlsAddr { data } => Some(StubArgKey::TlsAddr(data)),
                    _ => None,
                },
                LocalSrc::Local => {
                    if f.value_inst(v).is_some_and(|d| self.deferred[d.index()]) {
                        None
                    } else {
                        let db = def_block[v.index()];
                        if db != Block::INVALID && info.dom.dominates(db, idom) && !params.contains(&v) {
                            Some(StubArgKey::Val(v))
                        } else {
                            None
                        }
                    }
                }
            };
            if let Some(k) = key {
                entries.push((idx as u32, k, v));
            } else {
                is_full = false;
            }
        }
        let full = is_full && !entries.is_empty();
        (entries, full)
    }

    /// Number of Wasm local slots copied by `entries`.
    fn stub_copy_slots(&self, entries: &[(u32, StubArgKey, Value)]) -> usize {
        entries
            .iter()
            .map(|&(_, _, v)| if self.slot(v).hi != u32::MAX { 2 } else { 1 })
            .sum()
    }

    /// Factors repeated full and partial forward edge-copy sequences targeting
    /// the same untyped merge block `m` into shared stub blocks right inside
    /// `m`'s structured `block`. Full-stub edges become bare `br`/`br_if`
    /// branches; partial-stub edges emit only their varying copies before
    /// branching to the stub, which runs the shared constant/dominating copies
    /// once.
    fn plan_edge_stubs(&mut self, info: &ReducibleInfo) {
        let f = self.func;
        let nb = f.blocks.len();
        self.merge_stubs = vec![SmallVec::new(); nb];
        self.edge_to_stub.clear();
        if !f.layout.iter().any(|&b| info.is_merge[b.index()] && !self.typed_merge[b.index()] && !f.block_params(b).is_empty()) {
            return;
        }
        let mut def_block = vec![Block::INVALID; f.values.len()];
        for &b in &f.layout {
            if info.rpo_pos[b.index()] == u32::MAX {
                continue;
            }
            for &p in f.block_params(b) {
                def_block[p.index()] = b;
            }
            for &i in f.block_insts(b) {
                for r in f.inst_results(i) {
                    def_block[r.index()] = b;
                }
            }
        }
        struct EdgeInfo {
            from: Block,
            bc: BlockCall,
            is_brif: bool,
            entries: SmallVec<[(u32, StubArgKey, Value); 4]>,
            is_full: bool,
        }
        let mut per_merge: rustc_hash::FxHashMap<Block, Vec<EdgeInfo>> = rustc_hash::FxHashMap::default();
        let mut merge_order: Vec<Block> = Vec::new();
        for &b in &f.layout {
            if info.rpo_pos[b.index()] == u32::MAX {
                continue;
            }
            let Some(term) = f.terminator(b) else { continue };
            let is_brif = matches!(*f.inst(term), InstData::Brif { .. });
            let mut visit = |bc: &BlockCall| {
                let m = bc.block;
                if !info.is_merge[m.index()]
                    || self.typed_merge[m.index()]
                    || info.rpo_pos[m.index()] <= info.rpo_pos[b.index()]
                    || self.leaves_frame(b, m)
                {
                    return;
                }
                let Some(idom) = info.dom.idom(m) else { return };
                let (entries, is_full) = self.stub_eligible_entries(info, idom, bc, &def_block);
                if entries.is_empty() {
                    return;
                }
                if !per_merge.contains_key(&m) {
                    merge_order.push(m);
                }
                per_merge.entry(m).or_default().push(EdgeInfo {
                    from: b,
                    bc: *bc,
                    is_brif,
                    entries,
                    is_full,
                });
            };
            if let InstData::Invoke { ref normal, .. } = *f.inst(term) {
                visit(normal);
            } else {
                f.for_each_dest(term, visit);
            }
        }

        for m in merge_order {
            let edges = &per_merge[&m];
            if edges.len() < 2 {
                continue;
            }
            let mut claimed = vec![false; edges.len()];

            // Pass 1: exact full stubs (preserves bare `br_if` eligibility).
            type KeyVec = SmallVec<[(u32, StubArgKey); 4]>;
            let mut full_groups: rustc_hash::FxHashMap<KeyVec, Vec<usize>> = rustc_hash::FxHashMap::default();
            let mut full_order: Vec<KeyVec> = Vec::new();
            for (ei, e) in edges.iter().enumerate() {
                if !e.is_full {
                    continue;
                }
                let key: KeyVec = e.entries.iter().map(|&(idx, k, _)| (idx, k)).collect();
                if !full_groups.contains_key(&key) {
                    full_order.push(key.clone());
                }
                full_groups.entry(key).or_default().push(ei);
            }
            for key in full_order {
                let group = &full_groups[&key];
                let cnt = group.len();
                if cnt < 2 {
                    continue;
                }
                let sample_entries = &edges[group[0]].entries;
                let copies = self.stub_copy_slots(sample_entries);
                let brif_edges = group.iter().filter(|&&ei| edges[ei].is_brif).count();
                if (cnt - 1) * 4 * copies + 3 * brif_edges > 5 {
                    let sid = self.edge_stubs.len() as u32;
                    self.edge_stubs.push(EdgeStub {
                        target: m,
                        entries: sample_entries.clone(),
                        edge_count: cnt as u32,
                    });
                    self.merge_stubs[m.index()].push(sid);
                    for &ei in group {
                        claimed[ei] = true;
                        let e = &edges[ei];
                        self.edge_to_stub.insert((e.from, e.bc.block, e.bc.args), sid);
                    }
                }
            }

            // Pass 2: partial stubs on remaining unclaimed edges (e.g. shared
            // zero-inits or dominating copies when 1-2 arguments vary per edge).
            let mut unclaimed: Vec<usize> = (0..edges.len()).filter(|&i| !claimed[i] && edges[i].entries.len() >= 2).collect();
            if unclaimed.len() >= 2 && unclaimed.len() <= 128 {
                loop {
                    let mut candidates: Vec<SmallVec<[(u32, StubArgKey, Value); 4]>> = Vec::new();
                    let mut seen_cand: rustc_hash::FxHashSet<KeyVec> = rustc_hash::FxHashSet::default();
                    let mut add_cand = |entries: SmallVec<[(u32, StubArgKey, Value); 4]>| {
                        if entries.len() < 2 {
                            return;
                        }
                        let k: KeyVec = entries.iter().map(|&(idx, key, _)| (idx, key)).collect();
                        if seen_cand.insert(k) {
                            candidates.push(entries);
                        }
                    };
                    for &ei in &unclaimed {
                        add_cand(edges[ei].entries.clone());
                        let const_only: SmallVec<[(u32, StubArgKey, Value); 4]> = edges[ei]
                            .entries
                            .iter()
                            .copied()
                            .filter(|&(_, k, _)| !matches!(k, StubArgKey::Val(_)))
                            .collect();
                        add_cand(const_only);
                    }
                    // Pairwise intersections catch shared subsets when edges differ in 1-2 slots.
                    for a in 0..unclaimed.len() {
                        let ea = &edges[unclaimed[a]].entries;
                        for b in (a + 1)..unclaimed.len() {
                            let eb = &edges[unclaimed[b]].entries;
                            let mut inter: SmallVec<[(u32, StubArgKey, Value); 4]> = SmallVec::new();
                            let (mut ia, mut ib) = (0usize, 0usize);
                            while ia < ea.len() && ib < eb.len() {
                                match ea[ia].0.cmp(&eb[ib].0) {
                                    std::cmp::Ordering::Less => ia += 1,
                                    std::cmp::Ordering::Greater => ib += 1,
                                    std::cmp::Ordering::Equal => {
                                        if ea[ia].1 == eb[ib].1 {
                                            inter.push(ea[ia]);
                                        }
                                        ia += 1;
                                        ib += 1;
                                    }
                                }
                            }
                            add_cand(inter);
                        }
                    }

                    let mut best: Option<(usize, usize, Vec<usize>)> = None; // (savings, cand_idx, matched_edges)
                    for (ci, cand) in candidates.iter().enumerate() {
                        let mut matched = Vec::new();
                        let mut brif_full = 0usize;
                        for &ei in &unclaimed {
                            let ee = &edges[ei].entries;
                            // Check cand ⊆ ee (both sorted by param_idx).
                            let mut j = 0usize;
                            let mut all = true;
                            for &(pi, pk, _) in cand {
                                while j < ee.len() && ee[j].0 < pi {
                                    j += 1;
                                }
                                if j >= ee.len() || ee[j].0 != pi || ee[j].1 != pk {
                                    all = false;
                                    break;
                                }
                            }
                            if all {
                                matched.push(ei);
                                if edges[ei].is_full && edges[ei].is_brif && cand.len() == ee.len() {
                                    brif_full += 1;
                                }
                            }
                        }
                        if matched.len() < 2 {
                            continue;
                        }
                        let copies = self.stub_copy_slots(cand);
                        let gain = (matched.len() - 1) * 4 * copies + 3 * brif_full;
                        if gain > 5 && best.as_ref().is_none_or(|b| gain > b.0) {
                            best = Some((gain, ci, matched));
                        }
                    }

                    let Some((_, ci, matched)) = best else { break };
                    let sid = self.edge_stubs.len() as u32;
                    self.edge_stubs.push(EdgeStub {
                        target: m,
                        entries: candidates[ci].clone(),
                        edge_count: matched.len() as u32,
                    });
                    self.merge_stubs[m.index()].push(sid);
                    for &ei in &matched {
                        claimed[ei] = true;
                        let e = &edges[ei];
                        self.edge_to_stub.insert((e.from, e.bc.block, e.bc.args), sid);
                    }
                    unclaimed.retain(|&ei| !claimed[ei]);
                    if unclaimed.len() < 2 {
                        break;
                    }
                }
            }

            // Place the stub with the most incoming edges last so it falls
            // straight through into `m` without a trailing `br`.
            if self.merge_stubs[m.index()].len() > 1 {
                let stubs = &mut self.merge_stubs[m.index()];
                stubs.sort_by_key(|&sid| self.edge_stubs[sid as usize].edge_count);
            }
        }
    }

    /// Returns the shared edge-copy stub for forward edge `from -> bc`, if any.
    fn edge_stub(&self, info: &ReducibleInfo, from: Block, bc: &BlockCall) -> Option<u32> {
        let m = bc.block;
        if info.rpo_pos[m.index()] <= info.rpo_pos[from.index()] || self.leaves_frame(from, m) {
            return None;
        }
        self.edge_to_stub.get(&(from, bc.block, bc.args)).copied()
    }

    /// Whether stub `sid` covers every non-identity parameter copy of `bc`.
    fn stub_is_full_for(&self, sid: u32, bc: &BlockCall) -> bool {
        let st = &self.edge_stubs[sid as usize];
        let f = self.func;
        let params = f.block_params(bc.block);
        let args = f.list(bc.args);
        if !self.exn_shadow.is_empty() && params.iter().any(|&p| self.shadow_of(p).is_some()) {
            return false;
        }
        for (idx, (&arg, &param)) in args.iter().zip(params).enumerate() {
            let (src, dst) = (self.slot(arg), self.slot(param));
            if src.lo == dst.lo && (src.hi == u32::MAX || src.hi == dst.hi) {
                continue;
            }
            if !st.entries.iter().any(|&(pi, _, _)| pi == idx as u32) {
                return false;
            }
        }
        true
    }

    /// Emits branch edge `from -> bc`. Returns `Some(dst)` when `dst` is a
    /// sole-predecessor forward target whose dominator subtree should be
    /// emitted inline next by the caller's work stack.
    fn emit_reducible_branch_inner(&mut self, info: &ReducibleInfo, from: Block, bc: &BlockCall) -> Result<Option<Block>, CodegenError> {
        if let Some(sid) = self.edge_stub(info, from, bc) {
            // Emit any varying copies not covered by the stub, then branch to the stub.
            if !self.stub_is_full_for(sid, bc) {
                let covered: SmallVec<[u32; 8]> = self.edge_stubs[sid as usize].entries.iter().map(|&(pi, _, _)| pi).collect();
                self.emit_parallel_copy_filtered(bc, |pi| !covered.contains(&(pi as u32)));
            }
            let depth = self
                .find_label_depth(Label::Stub(sid))
                .ok_or_else(|| CodegenError::Invalid(format!("missing stub label {sid} for {}", bc.block)))?;
            self.emit_br(depth);
            return Ok(None);
        }
        let dst = bc.block;
        if self.typed_merge[dst.index()] && info.rpo_pos[dst.index()] > info.rpo_pos[from.index()] {
            // The argument goes out on the stack ([`LowerCx::plan_typed_merges`]).
            let arg = self.func.list(bc.args)[0];
            self.emit_local_get(self.slot(arg).lo);
        } else {
            self.emit_parallel_copy(bc);
        }
        if self.leaves_frame(from, dst) {
            self.emit_epilogue();
        }
        if info.rpo_pos[dst.index()] <= info.rpo_pos[from.index()] {
            // Back-edge to enclosing loop header.
            let depth = self
                .find_label_depth(Label::Loop(dst))
                .ok_or_else(|| CodegenError::Invalid(format!("missing loop label for {dst}")))?;
            if let Some(exit) = self.find_label_depth(Label::LoopExit(dst)) {
                // A rotated loop: the header runs here, then the test.
                let (cond, stays, _, _) = self.rotation(info, dst).expect("rotated loop");
                self.emit_block_body(dst)?;
                self.push_loop_test(cond, stays)?;
                self.debug_assert_no_pending(dst);
                self.emit_br_if(depth);
                self.emit_br(exit);
                return Ok(None);
            }
            self.emit_br(depth);
            Ok(None)
        } else if info.is_merge[dst.index()] {
            // Forward branch to enclosing merge block.
            let depth = self
                .find_label_depth(Label::Block(dst))
                .ok_or_else(|| CodegenError::Invalid(format!("missing block label for {dst}")))?;
            self.emit_br(depth);
            Ok(None)
        } else {
            // Sole forward predecessor: caller emits `dst`'s dominator subtree next.
            Ok(Some(dst))
        }
    }

    /// The label an edge branches to when it is nothing but a `br`: no
    /// block argument to copy, and a target that is not emitted in place.
    fn bare_branch(&self, info: &ReducibleInfo, from: Block, bc: &BlockCall) -> Option<Label> {
        if let Some(sid) = self.edge_stub(info, from, bc)
            && self.stub_is_full_for(sid, bc)
        {
            return Some(Label::Stub(sid));
        }
        if self.leaves_frame(from, bc.block) {
            return None;
        }
        let params = self.func.block_params(bc.block);
        let args = self.func.list(bc.args);
        if args.iter().zip(params).any(|(&arg, &param)| {
            let (src, dst) = (self.slot(arg), self.slot(param));
            src.lo != dst.lo || src.hi != dst.hi
        }) {
            return None;
        }
        let dst = bc.block;
        if info.rpo_pos[dst.index()] <= info.rpo_pos[from.index()] {
            // The back edges of a rotated loop run its header first.
            if self.find_label_depth(Label::LoopExit(dst)).is_some() {
                return None;
            }
            Some(Label::Loop(dst))
        } else if info.is_merge[dst.index()] && !self.typed_merge[dst.index()] {
            // A typed merge takes its argument on the stack: never bare.
            Some(Label::Block(dst))
        } else {
            None
        }
    }

    // ------------------------------------------------------------------ irreducible CFG dispatcher

    fn emit_irreducible(&mut self, blocks: &[Block], block_to_idx: &[u32]) -> Result<(), CodegenError> {
        let pc = self.alloc_local(ValType::I32);
        self.emit_i32_const(0);
        self.emit_local_set(pc);

        let n = blocks.len();
        self.emit_loop(Label::Loop(blocks[0]));
        let dispatch_loop = Label::Loop(blocks[0]);

        // Open `n` anonymous blocks around `br_table 0 1 ... n-1` (default 0).
        for _ in 0..n {
            self.emit_block(Label::Anon);
        }
        self.emit_local_get(pc);
        let depths: Vec<u32> = (0..n as u32).collect();
        self.emit_br_table(&depths, 0);

        for &b in blocks {
            self.emit_end();
            self.emit_block_body(b)?;
            let term = self.func.terminator(b).ok_or_else(|| CodegenError::Invalid(format!("{b} has no terminator")))?;
            if let Some(tail) = self.tail_calls.get(b.index()).copied().flatten() {
                self.emit_tail_call(b, tail)?;
                self.debug_assert_no_pending(b);
                continue;
            }
            let jump_to = |cx: &mut Self, bc: &BlockCall| -> Result<(), CodegenError> {
                cx.emit_parallel_copy(bc);
                let target_idx = block_to_idx[bc.block.index()];
                cx.emit_i32_const(target_idx as i32);
                cx.emit_local_set(pc);
                let depth = cx.find_label_depth(dispatch_loop).unwrap();
                cx.emit_br(depth);
                Ok(())
            };
            match *self.func.inst(term) {
                InstData::Invoke { ref normal, ref unwind, .. } if self.has_pads => {
                    // The landing pad is the dispatcher's next state.
                    self.emit_invoking_call(b, unwind.block)?;
                    jump_to(self, unwind)?;
                    self.emit_end();
                    jump_to(self, normal)?;
                }
                InstData::Jump { ref dest } | InstData::Invoke { normal: ref dest, .. } => {
                    self.debug_assert_no_pending_multi_use(b);
                    jump_to(self, dest)?;
                }
                InstData::Brif { cond, ref then_dest, ref else_dest } => {
                    self.push_cond_i32(cond);
                    self.debug_assert_no_pending_multi_use(b);
                    self.emit_if();
                    jump_to(self, then_dest)?;
                    self.emit_else();
                    jump_to(self, else_dest)?;
                    self.emit_end();
                }
                InstData::Switch { arg, table } => {
                    self.debug_assert_no_pending_multi_use(b);
                    let sw = &self.func.switches[table.index()];
                    self.emit_switch(arg, &sw.cases, &sw.default, jump_to, |_, _| None)?;
                }
                InstData::Return { args } => {
                    self.emit_return(b, self.func.list(args))?;
                }
                InstData::Trap { .. } => {
                    self.debug_assert_no_pending_multi_use(b);
                    self.emit_exit(op::UNREACHABLE);
                }
                _ => unreachable!(),
            }
            self.debug_assert_no_pending(b);
        }

        self.emit_end(); // loop
        Ok(())
    }

    // ------------------------------------------------------------------ switch lowering

    /// Filters and sorts switch cases for `arg` (first entry wins on duplicate
    /// keys, keys out of range or equal to `default` are dropped). Returns
    /// `Ok(None)` when every case goes to `default`.
    fn prepare_switch(
        &self,
        arg: Value,
        cases: &[(u64, BlockCall)],
        default: &BlockCall,
    ) -> Result<Option<(Type, SwitchCases)>, CodegenError> {
        let ty = self.val_ty(arg);
        let max_key = match ty {
            Type::I8 => u64::from(u8::MAX),
            Type::I16 => u64::from(u16::MAX),
            Type::I32 => u64::from(u32::MAX),
            Type::I64 => u64::MAX,
            _ => return Err(CodegenError::Unsupported(format!("switch on {ty}"))),
        };
        let same = |a: &BlockCall, b: &BlockCall| a.block == b.block && self.func.list(a.args) == self.func.list(b.args);
        // Of equal keys the first case wins, as everywhere else: drop the
        // later ones before anything else (the table would keep the last).
        let mut seen = std::collections::HashSet::new();
        let first = cases.iter().copied().filter(|&(key, _)| seen.insert(key));
        // Cases that go where the default goes are the default.
        let mut sorted: Vec<_> = first.filter(|&(key, ref bc)| key <= max_key && !same(bc, default)).collect();
        if sorted.is_empty() {
            return Ok(None);
        }
        sorted.sort_unstable_by_key(|&(k, _)| k);
        Ok(Some((ty, sorted)))
    }

    /// Emits a dense `br_table` dispatch when `sorted` is compact enough,
    /// returning the non-bare arm targets and whether `default` needs its own
    /// arm (to be emitted after closing each arm's `block`).
    fn try_emit_switch_br_table<B>(
        &mut self,
        arg: Value,
        ty: Type,
        sorted: &[(u64, BlockCall)],
        default: &BlockCall,
        bare: &B,
    ) -> Result<Option<(Vec<BlockCall>, bool)>, CodegenError>
    where
        B: Fn(&Self, &BlockCall) -> Option<Label>,
    {
        let same = |a: &BlockCall, b: &BlockCall| a.block == b.block && self.func.list(a.args) == self.func.list(b.args);
        let n = sorted.len() as u64;
        let mut min_val = sorted.first().unwrap().0;
        let max_val = sorted.last().unwrap().0;
        // A table that starts at a small key saves the subtraction.
        if ty != Type::I64 && min_val <= 4 {
            min_val = 0;
        }
        let span = max_val.wrapping_sub(min_val);

        // A `br_table` costs a byte per entry, a comparison about seven:
        // dense enough, the table is smaller, and always faster.
        if !(n >= 2 && span < 1024 && span < 8 * n + 8) {
            return Ok(None);
        }
        // One arm per distinct edge that is more than a `br`, the
        // default's outermost; a `br` edge is taken by the table itself.
        let mut arms: Vec<BlockCall> = Vec::new();
        for (_, bc) in sorted {
            if bare(self, bc).is_none() && !arms.iter().any(|a| same(a, bc)) {
                arms.push(*bc);
            }
        }
        let default_arm = bare(self, default).is_none();
        for _ in 0..arms.len() + usize::from(default_arm) {
            self.emit_block(Label::Anon);
        }
        let depth_of = |cx: &Self, bc: &BlockCall| -> Result<u32, CodegenError> {
            if let Some(i) = arms.iter().position(|a| same(a, bc)) {
                return Ok(i as u32);
            }
            if same(bc, default) && default_arm {
                return Ok(arms.len() as u32);
            }
            let label = bare(cx, bc).expect("an edge without arm is bare");
            cx.find_label_depth(label).ok_or_else(|| CodegenError::Invalid(format!("missing label for {}", bc.block)))
        };
        let default_depth = depth_of(self, default)?;

        // `arg - min_val` as an `i32`: a key out of range is an index
        // past the table, which takes the default.
        match ty {
            Type::I8 | Type::I16 | Type::I32 => {
                self.push_zext_i32(arg);
                if min_val != 0 {
                    self.emit_i32_const(min_val as i32);
                    self.emit_op(op::I32_SUB);
                }
            }
            Type::I64 => {
                let tmp = self.scratch_i64(0);
                self.emit_local_get(self.slot(arg).lo);
                if min_val != 0 {
                    self.emit_i64_const(min_val as i64);
                    self.emit_op(op::I64_SUB);
                }
                self.emit_local_tee(tmp);
                self.emit_i64_const(span as i64);
                self.emit_op(op::I64_GT_U);
                self.emit_br_if(default_depth);
                self.emit_local_get(tmp);
                self.emit_op(op::I32_WRAP_I64);
            }
            _ => return Err(CodegenError::Unsupported(format!("switch on {ty}"))),
        }

        let mut table = vec![default_depth; (span + 1) as usize];
        for (val, bc) in sorted {
            table[(val - min_val) as usize] = depth_of(self, bc)?;
        }
        self.emit_br_table(&table, default_depth);
        Ok(Some((arms, default_arm)))
    }

    /// Lowers `switch arg`. `emit_branch` emits an edge (it never falls
    /// through) and `bare` gives the label an edge is a plain `br` to,
    /// when it is one.
    fn emit_switch<F, B>(
        &mut self,
        arg: Value,
        cases: &[(u64, BlockCall)],
        default: &BlockCall,
        mut emit_branch: F,
        bare: B,
    ) -> Result<(), CodegenError>
    where
        F: FnMut(&mut Self, &BlockCall) -> Result<(), CodegenError>,
        B: Fn(&Self, &BlockCall) -> Option<Label>,
    {
        let Some((ty, sorted)) = self.prepare_switch(arg, cases, default)? else {
            return emit_branch(self, default);
        };
        if let Some((arms, default_arm)) = self.try_emit_switch_br_table(arg, ty, &sorted, default, &bare)? {
            // No arm falls through: each ends in a branch, a return or a trap.
            for bc in &arms {
                self.emit_end();
                emit_branch(self, bc)?;
            }
            if default_arm {
                self.emit_end();
                emit_branch(self, default)?;
            }
            return Ok(());
        }

        // Sparse switch: balanced binary search tree (or linear for <= 4 cases).
        let default_label = self.labels.len();
        self.emit_block(Label::Anon);
        self.emit_switch_bsearch(arg, ty, &sorted, default_label, &mut emit_branch, &bare)?;
        self.emit_end();
        emit_branch(self, default)?;
        Ok(())
    }

    fn emit_switch_bsearch<F, B>(
        &mut self,
        arg: Value,
        ty: Type,
        cases: &[(u64, BlockCall)],
        default_label: usize,
        emit_branch: &mut F,
        bare: &B,
    ) -> Result<(), CodegenError>
    where
        F: FnMut(&mut Self, &BlockCall) -> Result<(), CodegenError>,
        B: Fn(&Self, &BlockCall) -> Option<Label>,
    {
        if cases.len() <= 4 {
            for &(val, ref bc) in cases {
                self.push_eq_const(arg, ty, val);
                if let Some(depth) = bare(self, bc).and_then(|l| self.find_label_depth(l)) {
                    self.emit_br_if(depth);
                    continue;
                }
                self.emit_if();
                emit_branch(self, bc)?;
                self.emit_end();
            }
            self.emit_br((self.labels.len() - 1 - default_label) as u32);
            return Ok(());
        }
        let mid = cases.len() / 2;
        let pivot = cases[mid].0;
        self.push_ult_const(arg, ty, pivot);
        self.emit_if();
        self.emit_switch_bsearch(arg, ty, &cases[..mid], default_label, emit_branch, bare)?;
        self.emit_else();
        self.push_eq_const(arg, ty, pivot);
        self.emit_if();
        emit_branch(self, &cases[mid].1)?;
        self.emit_else();
        self.emit_switch_bsearch(arg, ty, &cases[mid + 1..], default_label, emit_branch, bare)?;
        self.emit_end();
        self.emit_end();
        Ok(())
    }

    fn push_eq_const(&mut self, arg: Value, ty: Type, val: u64) {
        match ty {
            // A case 0 (`None`, the first variant): `eqz`.
            Type::I8 | Type::I16 | Type::I32 if val & ty.mask() == 0 => {
                self.push_zext_i32(arg);
                self.emit_op(op::I32_EQZ);
            }
            Type::I8 | Type::I16 | Type::I32 => {
                self.push_zext_i32(arg);
                self.emit_i32_const(val as i32);
                self.emit_op(op::I32_EQ);
            }
            Type::I64 if val == 0 => {
                self.emit_local_get(self.slot(arg).lo);
                self.emit_op(op::I64_EQZ);
            }
            Type::I64 => {
                self.emit_local_get(self.slot(arg).lo);
                self.emit_i64_const(val as i64);
                self.emit_op(op::I64_EQ);
            }
            _ => unreachable!(),
        }
    }

    fn push_ult_const(&mut self, arg: Value, ty: Type, val: u64) {
        match ty {
            Type::I8 | Type::I16 | Type::I32 => {
                self.push_zext_i32(arg);
                self.emit_i32_const(val as i32);
                self.emit_op(op::I32_LT_U);
            }
            Type::I64 => {
                self.emit_local_get(self.slot(arg).lo);
                self.emit_i64_const(val as i64);
                self.emit_op(op::I64_LT_U);
            }
            _ => unreachable!(),
        }
    }

    // ------------------------------------------------------------------ parallel copy

    fn emit_parallel_copy(&mut self, bc: &BlockCall) {
        self.emit_parallel_copy_filtered(bc, |_| true);
    }

    fn emit_stub_copies(&mut self, sid: u32) {
        let target = self.edge_stubs[sid as usize].target;
        let entries: SmallVec<[(u32, Value); 8]> =
            self.edge_stubs[sid as usize].entries.iter().map(|&(pi, _, v)| (pi, v)).collect();
        let params = self.func.block_params(target);
        let mut moves: SmallVec<[(u32, u32); 8]> = SmallVec::new();
        for (pi, arg) in entries {
            let src = self.slot(arg);
            let dst = self.slot(params[pi as usize]);
            if src.lo != dst.lo {
                moves.push((src.lo, dst.lo));
            }
            if src.hi != u32::MAX && src.hi != dst.hi {
                moves.push((src.hi, dst.hi));
            }
        }
        while let Some(k) = (0..moves.len()).find(|&k| !moves.iter().any(|&(src, _)| src == moves[k].1)) {
            let (src, dst) = moves.remove(k);
            self.emit_local_get(src);
            self.emit_local_set(dst);
        }
        for &(src, _) in &moves {
            self.emit_local_get(src);
        }
        for &(_, dst) in moves.iter().rev() {
            self.emit_local_set(dst);
        }
    }

    fn emit_parallel_copy_filtered(&mut self, bc: &BlockCall, include: impl Fn(usize) -> bool) {
        let params = self.func.block_params(bc.block);
        let args = self.func.list(bc.args);
        if params.is_empty() {
            return;
        }
        // The `exnref` of each exception pointer that has one follows it,
        // in parallel too. A source that is no exception (the null pointer
        // of an edge that is not an unwind edge) has none: null.
        if !self.exn_shadow.is_empty() {
            let mut shadows: SmallVec<[(Option<u32>, u32); 2]> = SmallVec::new();
            for (idx, (&arg, &param)) in args.iter().zip(params).enumerate() {
                if !include(idx) {
                    continue;
                }
                let Some(dst) = self.shadow_of(param) else { continue };
                let src = self.shadow_of(arg);
                if src != Some(dst) {
                    shadows.push((src, dst));
                }
            }
            for &(src, _) in &shadows {
                match src {
                    Some(src) => self.emit_local_get(src),
                    None => {
                        self.emit_op(op::REF_NULL);
                        self.code.push(ValType::ExnRef as u8);
                    }
                }
            }
            for &(_, dst) in shadows.iter().rev() {
                self.emit_local_set(dst);
            }
        }
        // On a stack machine, pushing all sources first and popping into
        // destinations in reverse order implements arbitrary parallel copies
        // (including permutation cycles) with zero temporary locals.
        let mut moves: SmallVec<[(u32, u32); 8]> = SmallVec::new();
        for (idx, (&arg, &param)) in args.iter().zip(params).enumerate() {
            if !include(idx) {
                continue;
            }
            let src = self.slot(arg);
            let dst = self.slot(param);
            if src.lo != dst.lo {
                moves.push((src.lo, dst.lo));
            }
            if src.hi != u32::MAX && src.hi != dst.hi {
                moves.push((src.hi, dst.hi));
            }
        }
        // A source still to be computed (a deferred instruction) reads
        // other locals, which the moves may overwrite: those are all
        // computed first and their destinations written last.
        type Moves = SmallVec<[(u32, u32); 8]>;
        let (late, mut moves): (Moves, Moves) =
            moves.into_iter().partition(|&(src, _)| matches!(self.local_src.get(src as usize), Some(LocalSrc::Pending(_))));
        for &(src, _) in &late {
            self.emit_local_get(src);
        }
        // A move whose destination no other move reads goes first, as its
        // own `local.get; local.set` (which the local coalescing can
        // delete). What is left are cycles.
        while let Some(k) = (0..moves.len()).find(|&k| !moves.iter().any(|&(src, _)| src == moves[k].1)) {
            let (src, dst) = moves.remove(k);
            self.emit_local_get(src);
            self.emit_local_set(dst);
        }
        for &(src, _) in &moves {
            self.emit_local_get(src);
        }
        for &(_, dst) in moves.iter().rev().chain(late.iter().rev()) {
            self.emit_local_set(dst);
        }
    }

    // ------------------------------------------------------------------ return

    fn emit_prologue(&mut self) {
        let fp = self.fp_local.unwrap();
        self.uses_stack_pointer = true;
        self.emit_global_get_sp();
        self.emit_i32_const(self.frame_size as i32);
        self.emit_op(op::I32_SUB);
        self.emit_local_tee(fp);
        self.emit_global_set_sp();
    }

    /// Whether the edge `from -> to` leaves the blocks the frame is
    /// allocated in ([`LowerCx::plan_frame_home`]), and frees it.
    fn leaves_frame(&self, from: Block, to: Block) -> bool {
        matches!(self.frame_home, Some(Some(_))) && self.in_frame[from.index()] && !self.in_frame[to.index()]
    }

    /// Whether the frame is allocated while `b` runs.
    fn frame_live(&self, b: Block) -> bool {
        self.frame_size > 0
            && match self.frame_home {
                None => true,
                Some(None) => false,
                Some(Some(_)) => self.in_frame[b.index()],
            }
    }

    fn emit_epilogue(&mut self) {
        if self.frame_size > 0 {
            let fp = self.fp_local.unwrap();
            self.emit_local_get(fp);
            self.emit_i32_const(self.frame_size as i32);
            self.emit_op(op::I32_ADD);
            self.emit_global_set_sp();
        }
    }

    fn emit_return(&mut self, b: Block, ret_vals: &[Value]) -> Result<(), CodegenError> {
        let frame = self.frame_live(b);
        if let Some(sret_layout) = self.wasm_sig.sret.clone() {
            let sret_ptr = self.sret_local.unwrap();
            for (&v, &(off, ty)) in ret_vals.iter().zip(&sret_layout.fields) {
                self.emit_store_value_at_local(sret_ptr, off, ty, v, MemFlags::ALIGNED)?;
            }
            if self.shared_epilogue {
                let depth = self.find_label_depth(Label::Epilogue).expect("shared epilogue label");
                self.emit_br(depth);
                return Ok(());
            }
            if frame {
                self.emit_epilogue();
            }
            self.emit_exit(op::RETURN);
            return Ok(());
        }

        // The return values wait on the operand stack while the shadow
        // stack is restored.
        for (&v, ret_abi) in ret_vals.iter().zip(self.func.sig.returns.clone()) {
            self.push_abi_arg(v, ret_abi.ty, ret_abi.ext);
        }
        if self.shared_epilogue {
            let depth = self.find_label_depth(Label::Epilogue).expect("shared epilogue label");
            self.emit_br(depth);
            return Ok(());
        }
        if frame {
            self.emit_epilogue();
        }
        self.emit_exit(op::RETURN);
        Ok(())
    }

    // ------------------------------------------------------------------ block instructions

    fn emit_block_body(&mut self, b: Block) -> Result<(), CodegenError> {
        let insts = self.func.block_insts(b);
        let non_term = insts.len().saturating_sub(1);
        for &inst in &insts[..non_term] {
            // A tail call and an invoking call are emitted by the
            // terminator, a sunk instruction after the others.
            if self.sink[inst.index()]
                || self.tail_role.get(inst.index()) == Some(&TailRole::Call)
                || self.invoking.get(inst.index()) == Some(&true)
            {
                continue;
            }
            if !self.skip[inst.index()] {
                self.emit_inst(inst)?;
            } else if self.deferred[inst.index()] {
                // Emitted by the first read of its result.
                let dst = self.slot(self.func.first_result(inst)).lo;
                self.local_src[dst as usize] = LocalSrc::Pending(inst);
            }
        }
        for &inst in &insts[..non_term] {
            if self.sink[inst.index()] {
                self.emit_inst(inst)?;
            }
        }
        Ok(())
    }

    fn emit_inst(&mut self, inst: Inst) -> Result<(), CodegenError> {
        match self.pair_use[inst.index()] {
            PairUse::Lo(p) => return self.emit_pair_half(inst, p, false),
            PairUse::Hi(p) => return self.emit_pair_half(inst, p, true),
            PairUse::None => {}
        }
        match *self.func.inst(inst) {
            InstData::Iconst { ty, imm } => {
                let dst = self.slot(self.func.first_result(inst));
                match ty {
                    Type::I8 | Type::I16 | Type::I32 => {
                        self.emit_i32_const(imm as i32);
                        self.emit_local_set(dst.lo);
                    }
                    Type::I64 => {
                        self.emit_i64_const(imm);
                        self.emit_local_set(dst.lo);
                    }
                    Type::I128 => {
                        self.emit_i64_const(imm);
                        self.emit_local_set(dst.lo);
                        self.emit_i64_const(imm >> 63);
                        self.emit_local_set(dst.hi);
                    }
                    _ => return Err(CodegenError::Invalid(format!("iconst of {ty}"))),
                }
            }
            InstData::Fconst { ty, bits } => {
                let dst = self.slot(self.func.first_result(inst));
                match ty {
                    Type::F32 => {
                        self.emit_f32_const(bits as u32);
                        self.emit_local_set(dst.lo);
                    }
                    Type::F64 => {
                        self.emit_f64_const(bits);
                        self.emit_local_set(dst.lo);
                    }
                    _ => return Err(CodegenError::Unsupported(format!("fconst of {ty}"))),
                }
            }
            InstData::Unary { op: uop, ty, arg } => {
                let res = self.func.first_result(inst);
                self.emit_unary(uop, ty, arg, res)?;
            }
            InstData::Binary { op: bop, args } => {
                let res = self.func.first_result(inst);
                self.emit_binary(bop, args[0], args[1], res)?;
            }
            InstData::Overflow { op: oop, args } => {
                let val_res = self.func.result(inst, 0);
                let ovf_res = self.func.result(inst, 1);
                self.emit_overflow(oop, args[0], args[1], val_res, ovf_res)?;
            }
            InstData::Icmp { cc, args } => {
                let res = self.func.first_result(inst);
                self.emit_icmp(cc, args[0], args[1], res)?;
            }
            InstData::Fcmp { cc, args } => {
                let res = self.func.first_result(inst);
                self.emit_fcmp(cc, args[0], args[1], res)?;
            }
            InstData::Select { cond, args } => {
                let res = self.func.first_result(inst);
                let ty = self.val_ty(res);
                let dst = self.slot(res);
                let a = self.slot(args[0]);
                let b = self.slot(args[1]);
                if ty == Type::I128 {
                    let c = self.scratch_i32(0);
                    self.push_cond_i32(cond);
                    self.emit_local_set(c);
                    self.emit_local_get(a.lo);
                    self.emit_local_get(b.lo);
                    self.emit_local_get(c);
                    self.emit_op(op::SELECT);
                    self.emit_local_set(dst.lo);
                    self.emit_local_get(a.hi);
                    self.emit_local_get(b.hi);
                    self.emit_local_get(c);
                    self.emit_op(op::SELECT);
                    self.emit_local_set(dst.hi);
                } else if let Some((false, x)) = self.pending_zero_test(cond)
                    && self.val_ty(x) == Type::I64
                {
                    // `x != 0 ? a : b` is `x == 0 ? b : a`: one `i64.eqz`.
                    self.emit_local_get(b.lo);
                    self.emit_local_get(a.lo);
                    self.push_zero_test(cond, x, true);
                    self.emit_op(op::SELECT);
                    self.emit_local_set(dst.lo);
                } else {
                    self.emit_local_get(a.lo);
                    self.emit_local_get(b.lo);
                    self.push_cond_i32(cond);
                    self.emit_op(op::SELECT);
                    self.emit_local_set(dst.lo);
                }
            }
            InstData::Load { flags, addr, offset, .. } if let Some(Pair::LoadSplit { lo, hi }) = self.pairs[inst.index()] => {
                let align = Self::natural_align_log2(Type::I32, flags);
                for (local, high) in [(lo, false), (hi, true)] {
                    if local != u32::MAX {
                        let off = self.push_half_base(addr, offset, high, flags);
                        self.emit_op(op::I32_LOAD);
                        self.emit_memarg(align, off);
                        self.emit_local_set(local);
                    }
                }
            }
            InstData::Load { ty, flags, addr, offset } => {
                let res = self.func.first_result(inst);
                self.emit_load(ty, flags, addr, offset, res)?;
            }
            InstData::Store { flags, value, addr, offset }
                if !flags.contains(MemFlags::VOLATILE) && offset.checked_add(4).is_some() && self.packed(value).is_some() =>
            {
                let (lo, hi) = self.packed(value).unwrap();
                // Two `i32` stores of the halves of a pair.
                let align = Self::natural_align_log2(Type::I32, flags);
                for (h, high) in [(lo, false), (hi, true)] {
                    let off = self.push_half_base(addr, offset, high, flags);
                    self.push_half(h);
                    self.emit_op(op::I32_STORE);
                    self.emit_memarg(align, off);
                }
            }
            InstData::Store { flags, value, addr, offset } => {
                self.emit_store(flags, value, addr, offset)?;
            }
            InstData::StackAddr { slot, offset } => {
                let res = self.slot(self.func.first_result(inst));
                let fp = self.fp_local.expect("stack_addr without frame");
                let total_off = (self.slot_offsets[slot.index()] as i32).wrapping_add(offset);
                self.emit_local_get(fp);
                if total_off != 0 {
                    self.emit_i32_const(total_off);
                    self.emit_op(op::I32_ADD);
                }
                self.emit_local_set(res.lo);
            }
            InstData::VariadicStart => {
                let res = self.slot(self.func.first_result(inst));
                let va = self.va_local.ok_or_else(|| CodegenError::Invalid("variadic_start in non-variadic function".into()))?;
                self.emit_local_get(va);
                self.emit_local_set(res.lo);
            }
            InstData::SymbolAddr { sym, offset } => {
                let res = self.slot(self.func.first_result(inst));
                self.emit_symbol_addr(sym, offset);
                self.emit_local_set(res.lo);
            }
            InstData::TlsAddr { data } => {
                let res = self.slot(self.func.first_result(inst));
                self.emit_tls_addr(data, 0);
                self.emit_local_set(res.lo);
            }
            InstData::Call { callee, args } => {
                let fdecl = self.decls.func(callee);
                if fdecl.linkage == forge_ir::Linkage::Import && fdecl.name.starts_with("__forge_is_constant") {
                    if self.func.num_results(inst) == 1 {
                        let dst = self.slot(self.func.first_result(inst));
                        self.emit_i32_const(0);
                        self.emit_local_set(dst.lo);
                    }
                    return Ok(());
                }
                // The end of a cleanup throws its exception again: no
                // unwinder is called.
                if let Some(exception) = self.unwind_resume(inst) {
                    self.emit_resume(exception);
                    return Ok(());
                }
                // A `__forge_wasm_*` pseudo-op (the frontend's import for a
                // WebAssembly instruction) is that instruction, not a call.
                if fdecl.linkage == forge_ir::Linkage::Import
                    && let Some(intrinsic) = forge_ir::wasm_intrinsic::lookup(&fdecl.name)
                {
                    return self.emit_wasm_intrinsic(intrinsic.kind, inst, args);
                }
                let sig = fdecl.sig.clone();
                let arg_vals: SmallVec<[Value; 8]> = self.func.list(args).iter().copied().collect();
                let res_vals: SmallVec<[Value; 4]> = self.func.inst_results(inst).collect();
                self.emit_call(&sig, CallTarget::Direct(callee), &arg_vals, &res_vals)?;
            }
            InstData::CallIndirect { sig, callee, args } => {
                let s = self.func.sigs[sig.index()].clone();
                let arg_vals: SmallVec<[Value; 8]> = self.func.list(args).iter().copied().collect();
                let res_vals: SmallVec<[Value; 4]> = self.func.inst_results(inst).collect();
                self.emit_call(&s, CallTarget::Indirect(callee), &arg_vals, &res_vals)?;
            }
            InstData::MemOp { kind, args } => {
                let [dst, src_or_byte, len] = args;
                self.emit_local_get(self.slot(dst).lo);
                self.emit_local_get(self.slot(src_or_byte).lo);
                self.emit_local_get(self.slot(len).lo);
                match kind {
                    MemOpKind::Copy | MemOpKind::Move => {
                        self.emit_fc(op::FC_MEMORY_COPY);
                        self.code.push(0x00); // dst mem 0
                        self.code.push(0x00); // src mem 0
                    }
                    MemOpKind::Set => {
                        self.emit_fc(op::FC_MEMORY_FILL);
                        self.code.push(0x00); // mem 0
                    }
                }
            }
            // With `atomics` the memory may be shared: the instructions of
            // the threads proposal, whatever the ordering asked for (they
            // are all sequentially consistent).
            InstData::AtomicLoad { ty, addr, .. } if self.atomics => {
                let form = Self::atomic_form(ty)?;
                let dst = self.slot(self.func.first_result(inst));
                let off = self.push_mem_base(addr, 0, ty.bytes(), MemFlags::ALIGNED);
                self.emit_atomic_access(op::FE_I32_ATOMIC_LOAD, form, off);
                self.emit_local_set(dst.lo);
            }
            InstData::AtomicStore { value, addr, .. } if self.atomics => {
                let ty = self.val_ty(value);
                let form = Self::atomic_form(ty)?;
                let off = self.push_mem_base(addr, 0, ty.bytes(), MemFlags::ALIGNED);
                self.emit_local_get(self.slot(value).lo);
                self.emit_atomic_access(op::FE_I32_ATOMIC_STORE, form, off);
            }
            InstData::AtomicRmw { op: rmw_op, ty, addr, value, .. } if self.atomics => {
                let res = self.func.first_result(inst);
                self.emit_shared_atomic_rmw(rmw_op, ty, addr, value, res)?;
            }
            InstData::AtomicCas { ty, addr, expected, replacement, .. } if self.atomics => {
                let form = Self::atomic_form(ty)?;
                let dst = self.slot(self.func.first_result(inst));
                let off = self.push_mem_base(addr, 0, ty.bytes(), MemFlags::ALIGNED);
                // A narrow `cmpxchg` wraps the expected value itself.
                self.emit_local_get(self.slot(expected).lo);
                self.emit_local_get(self.slot(replacement).lo);
                self.emit_atomic_access(op::FE_I32_ATOMIC_RMW_CMPXCHG, form, off);
                self.emit_local_set(dst.lo);
            }
            InstData::Fence { .. } if self.atomics => {
                self.emit_fe(op::FE_ATOMIC_FENCE);
                self.code.push(0x00);
            }
            // Without `atomics` the object cannot be linked into a shared
            // memory (`-shared-mem`): one thread, plain accesses.
            InstData::AtomicLoad { ty, addr, .. } => {
                let res = self.func.first_result(inst);
                self.emit_load(ty, MemFlags::ALIGNED, addr, 0, res)?;
            }
            InstData::AtomicStore { value, addr, .. } => {
                self.emit_store(MemFlags::ALIGNED, value, addr, 0)?;
            }
            InstData::AtomicRmw { op: rmw_op, ty, addr, value, .. } => {
                let res = self.func.first_result(inst);
                self.emit_atomic_rmw(rmw_op, ty, addr, value, res)?;
            }
            InstData::AtomicCas { ty, addr, expected, replacement, .. } => {
                let res = self.func.first_result(inst);
                self.emit_atomic_cas(ty, addr, expected, replacement, res)?;
            }
            InstData::Fence { .. } => {
                // Single-threaded wasm32: memory fence is a no-op.
            }
            // Slots keep their own linear-memory range: nothing to do.
            InstData::Lifetime { .. } => {}
            // What the pad reads of its exception was written where the
            // `try_table` of its invoking call landed
            // ([`LowerCx::emit_invoking_call`]).
            InstData::LandingPad if self.has_pads => {}
            InstData::LandingPad => {
                let res = self.slot(self.func.first_result(inst));
                self.emit_i32_const(0);
                self.emit_local_set(res.lo);
            }
            InstData::Vconst { bits } => {
                let res = self.slot(self.func.first_result(inst));
                if bits == [0, 0] {
                    self.zero_consts.push(self.code.len() as u32);
                } else if bits[0] == bits[1] {
                    let low = bits[0] as u32;
                    if low == (bits[0] >> 32) as u32 {
                        self.emit_i32_const(low as i32);
                        self.emit_fd(op::FD_I32X4_SPLAT);
                    } else {
                        self.emit_i64_const(bits[0] as i64);
                        self.emit_fd(op::FD_I64X2_SPLAT);
                    }
                    self.emit_local_set(res.lo);
                    return Ok(());
                }
                self.emit_fd(op::FD_V128_CONST);
                self.code.extend_from_slice(&bits[0].to_le_bytes());
                self.code.extend_from_slice(&bits[1].to_le_bytes());
                self.emit_local_set(res.lo);
            }
            InstData::Splat { shape, arg } => {
                let res = self.slot(self.func.first_result(inst));
                let src = self.slot(arg).lo;
                if shape == VecShape::I64x2
                    && let Some(&LocalSrc::Pending(load)) = self.local_src.get(src as usize)
                    && !self.multi_use[load.index()]
                    && let InstData::Load { ty: Type::I64, flags, addr, offset } = *self.func.inst(load)
                {
                    self.local_src[src as usize] = LocalSrc::Local;
                    let off = self.push_mem_base(addr, offset, 8, flags);
                    self.emit_fd(op::FD_V128_LOAD64_SPLAT);
                    self.emit_memarg(Self::natural_align_log2(Type::I64, flags), off);
                    self.emit_local_set(res.lo);
                    return Ok(());
                }
                self.emit_local_get(src);
                let subop = match shape {
                    VecShape::I8x16 => op::FD_I8X16_SPLAT,
                    VecShape::I16x8 => op::FD_I16X8_SPLAT,
                    VecShape::I32x4 => op::FD_I32X4_SPLAT,
                    VecShape::I64x2 => op::FD_I64X2_SPLAT,
                    VecShape::F32x4 => op::FD_F32X4_SPLAT,
                    VecShape::F64x2 => op::FD_F64X2_SPLAT,
                    VecShape::I8x32
                    | VecShape::I16x16
                    | VecShape::I32x8
                    | VecShape::I64x4
                    | VecShape::F32x8
                    | VecShape::F64x4
                    | VecShape::I8x64
                    | VecShape::I16x32
                    | VecShape::I32x16
                    | VecShape::I64x8
                    | VecShape::F32x16
                    | VecShape::F64x8 => {
                        return Err(CodegenError::Unsupported(
                            "256-bit and 512-bit vectors (v256, v512) are not supported on wasm32".into(),
                        ));
                    }
                };
                self.emit_fd(subop);
                self.emit_local_set(res.lo);
            }
            InstData::ExtractLane { shape, lane, arg } => {
                let res = self.slot(self.func.first_result(inst));
                self.emit_local_get(self.slot(arg).lo);
                let subop = match shape {
                    VecShape::I8x16 => op::FD_I8X16_EXTRACT_LANE_U,
                    VecShape::I16x8 => op::FD_I16X8_EXTRACT_LANE_U,
                    VecShape::I32x4 => op::FD_I32X4_EXTRACT_LANE,
                    VecShape::I64x2 => op::FD_I64X2_EXTRACT_LANE,
                    VecShape::F32x4 => op::FD_F32X4_EXTRACT_LANE,
                    VecShape::F64x2 => op::FD_F64X2_EXTRACT_LANE,
                    VecShape::I8x32
                    | VecShape::I16x16
                    | VecShape::I32x8
                    | VecShape::I64x4
                    | VecShape::F32x8
                    | VecShape::F64x4
                    | VecShape::I8x64
                    | VecShape::I16x32
                    | VecShape::I32x16
                    | VecShape::I64x8
                    | VecShape::F32x16
                    | VecShape::F64x8 => {
                        return Err(CodegenError::Unsupported(
                            "256-bit and 512-bit vectors (v256, v512) are not supported on wasm32".into(),
                        ));
                    }
                };
                self.emit_fd(subop);
                self.code.push(lane);
                self.emit_local_set(res.lo);
            }
            InstData::InsertLane { shape, lane, args } => {
                let res = self.slot(self.func.first_result(inst));
                self.emit_local_get(self.slot(args[0]).lo);
                self.emit_local_get(self.slot(args[1]).lo);
                let subop = match shape {
                    VecShape::I8x16 => op::FD_I8X16_REPLACE_LANE,
                    VecShape::I16x8 => op::FD_I16X8_REPLACE_LANE,
                    VecShape::I32x4 => op::FD_I32X4_REPLACE_LANE,
                    VecShape::I64x2 => op::FD_I64X2_REPLACE_LANE,
                    VecShape::F32x4 => op::FD_F32X4_REPLACE_LANE,
                    VecShape::F64x2 => op::FD_F64X2_REPLACE_LANE,
                    VecShape::I8x32
                    | VecShape::I16x16
                    | VecShape::I32x8
                    | VecShape::I64x4
                    | VecShape::F32x8
                    | VecShape::F64x4
                    | VecShape::I8x64
                    | VecShape::I16x32
                    | VecShape::I32x16
                    | VecShape::I64x8
                    | VecShape::F32x16
                    | VecShape::F64x8 => {
                        return Err(CodegenError::Unsupported(
                            "256-bit and 512-bit vectors (v256, v512) are not supported on wasm32".into(),
                        ));
                    }
                };
                self.emit_fd(subop);
                self.code.push(lane);
                self.emit_local_set(res.lo);
            }
            InstData::VSelect { args } => {
                // Forge IR: args = [mask, a, b] -> (mask & a) | (!mask & b)
                // Wasm v128.bitselect: (v1, v2, c) -> (v1 & c) | (v2 & !c)
                let res = self.slot(self.func.first_result(inst));
                self.emit_local_get(self.slot(args[1]).lo);
                self.emit_local_get(self.slot(args[2]).lo);
                self.emit_local_get(self.slot(args[0]).lo);
                self.emit_fd(op::FD_V128_BITSELECT);
                self.emit_local_set(res.lo);
            }
            InstData::Shuffle { args, idx } => {
                let res = self.slot(self.func.first_result(inst));
                self.emit_local_get(self.slot(args[0]).lo);
                if let Some((_, high)) = widened_dwords(self.func, self.func.inst(inst)) {
                    self.emit_fd(if high { op::FD_I64X2_EXTEND_HIGH_I32X4_U } else { op::FD_I64X2_EXTEND_LOW_I32X4_U });
                } else {
                    self.emit_local_get(self.slot(args[1]).lo);
                    self.emit_fd(op::FD_I8X16_SHUFFLE);
                    self.code.extend_from_slice(&idx);
                }
                self.emit_local_set(res.lo);
            }
            InstData::VUnary { op: uop, shape, arg } => {
                let res = self.func.first_result(inst);
                self.emit_vunary(uop, shape, arg, res)?;
            }
            InstData::VBinary { op: bop, shape, args } => {
                let res = self.func.first_result(inst);
                if let Some(([a, b], high)) = widening_product(self.func, self.func.inst(inst)) {
                    self.emit_local_get(self.slot(a).lo);
                    self.emit_local_get(self.slot(b).lo);
                    self.emit_fd(if high { op::FD_I64X2_EXTMUL_HIGH_I32X4_U } else { op::FD_I64X2_EXTMUL_LOW_I32X4_U });
                    self.emit_local_set(self.slot(res).lo);
                } else {
                    self.emit_vbinary(bop, shape, args[0], args[1], res)?;
                }
            }
            InstData::VIcmp { cc, shape, args } => {
                let res = self.func.first_result(inst);
                self.emit_vicmp(cc, shape, args[0], args[1], res)?;
            }
            InstData::VFcmp { cc, shape, args } => {
                let res = self.func.first_result(inst);
                self.emit_vfcmp(cc, shape, args[0], args[1], res)?;
            }
            InstData::VReduce { op: bop, shape, arg } => {
                let res = self.func.first_result(inst);
                self.emit_vreduce(bop, shape, arg, res)?;
            }
            InstData::VBitmask { shape, arg } => {
                let res = self.slot(self.func.first_result(inst));
                self.emit_local_get(self.slot(arg).lo);
                let subop = match shape {
                    VecShape::I8x16 => 100, // i8x16.bitmask
                    VecShape::I16x8 => 132, // i16x8.bitmask
                    VecShape::I32x4 | VecShape::F32x4 => 164, // i32x4.bitmask
                    VecShape::I64x2 | VecShape::F64x2 => 196, // i64x2.bitmask
                    VecShape::I8x32
                    | VecShape::I16x16
                    | VecShape::I32x8
                    | VecShape::I64x4
                    | VecShape::F32x8
                    | VecShape::F64x4
                    | VecShape::I8x64
                    | VecShape::I16x32
                    | VecShape::I32x16
                    | VecShape::I64x8
                    | VecShape::F32x16
                    | VecShape::F64x8 => {
                        return Err(CodegenError::Unsupported(
                            "256-bit and 512-bit vectors (v256, v512) are not supported on wasm32".into(),
                        ));
                    }
                };
                self.emit_fd(subop);
                self.emit_local_set(res.lo);
            }
            InstData::VConcat { .. } | InstData::VHalf { .. } => {
                return Err(CodegenError::Unsupported("256-bit vector instructions are not supported on wasm32".into()));
            }
            InstData::Jump { .. }
            | InstData::Brif { .. }
            | InstData::Switch { .. }
            | InstData::Return { .. }
            | InstData::Trap { .. }
            | InstData::Invoke { .. } => {
                unreachable!("terminator inside block body")
            }
        }
        Ok(())
    }

    // ------------------------------------------------------------------ helper push/normalize

    /// `v` when it is a single-use `icmp eq|ne x, 0` waiting for its use:
    /// whether it is `eq`, and `x`.
    fn pending_zero_test(&self, v: Value) -> Option<(bool, Value)> {
        let local = self.slot(v).lo;
        let Some(&LocalSrc::Pending(inst)) = self.local_src.get(local as usize) else { return None };
        if self.multi_use[inst.index()] {
            return None;
        }
        let InstData::Icmp { cc: cc @ (IntCC::Eq | IntCC::Ne), args: [a, b] } = *self.func.inst(inst) else { return None };
        let ty = self.val_ty(a);
        if !matches!(ty, Type::I8 | Type::I16 | Type::I32 | Type::I64) {
            return None;
        }
        let zero = |v: Value| self.func.iconst_value(self.func.resolve(v)).is_some_and(|c| c as u64 & ty.mask() == 0);
        let x = if zero(b) {
            a
        } else if zero(a) {
            b
        } else {
            return None;
        };
        Some((cc == IntCC::Eq, x))
    }

    /// If `v` is a pending single-use `VReduce(Umin | Umax, shape, arg)` on a 128-bit
    /// integer vector, returns `(op, shape, arg)` for direct `all_true`/`v128.any_true`
    /// fusion (Lean Wave 29 T7–T8, T13).
    fn pending_vreduce_zero(&self, v: Value) -> Option<(BinaryOp, VecShape, Value)> {
        let local = self.slot(v).lo;
        let Some(&LocalSrc::Pending(inst)) = self.local_src.get(local as usize) else { return None };
        if self.multi_use[inst.index()] {
            return None;
        }
        let InstData::VReduce { op: op @ (BinaryOp::Umin | BinaryOp::Umax), shape, arg } = *self.func.inst(inst) else {
            return None;
        };
        (!shape.is_float() && shape.bits() == 128).then_some((op, shape, arg))
    }

    /// Consumes a pending `VReduce(Umin | Umax)` and pushes an `i32` truth value:
    /// `1` iff the reduction is `== 0` (when `invert_zero`) or `!= 0` (when `!invert_zero`).
    fn push_vreduce_truth_i32(&mut self, v: Value, op: BinaryOp, shape: VecShape, arg: Value, invert_zero: bool) {
        let local = self.slot(v).lo;
        self.local_src[local as usize] = LocalSrc::Local;
        self.emit_local_get(self.slot(arg).lo);
        let subop = match (op, shape) {
            (BinaryOp::Umin, VecShape::I8x16) => op::FD_I8X16_ALL_TRUE,
            (BinaryOp::Umin, VecShape::I16x8) => op::FD_I16X8_ALL_TRUE,
            (BinaryOp::Umin, VecShape::I32x4) => op::FD_I32X4_ALL_TRUE,
            (BinaryOp::Umin, VecShape::I64x2) => op::FD_I64X2_ALL_TRUE,
            (BinaryOp::Umax, _) => op::FD_V128_ANY_TRUE,
            _ => unreachable!("non-128-bit or non-unsigned pending vreduce"),
        };
        self.emit_fd(subop);
        if invert_zero {
            self.emit_eqz(op::I32_EQZ);
        }
    }

    /// Consumes the comparison [`Self::pending_zero_test`] found and pushes
    /// `x == 0` (`zero`) or a value that is non-zero when `x` is.
    fn push_zero_test(&mut self, v: Value, x: Value, zero: bool) {
        let local = self.slot(v).lo;
        self.local_src[local as usize] = LocalSrc::Local;
        if let Some((vop, shape, arg)) = self.pending_vreduce_zero(x) {
            return self.push_vreduce_truth_i32(x, vop, shape, arg, zero);
        }
        match self.val_ty(x) {
            Type::I64 => {
                self.emit_local_get(self.slot(x).lo);
                self.emit_eqz(op::I64_EQZ);
                if !zero {
                    self.emit_eqz(op::I32_EQZ);
                }
            }
            _ => {
                self.push_zext_i32(x);
                if zero {
                    self.emit_eqz(op::I32_EQZ);
                }
            }
        }
    }

    fn push_cond_i32(&mut self, v: Value) {
        if let Some((eq, x)) = self.pending_zero_test(v) {
            return self.push_zero_test(v, x, eq);
        }
        if let Some((vop, shape, arg)) = self.pending_vreduce_zero(v) {
            return self.push_vreduce_truth_i32(v, vop, shape, arg, false);
        }
        match self.val_ty(v) {
            Type::I8 | Type::I16 if self.is_zero_extended(v) => {
                self.emit_local_get(self.slot(v).lo);
            }
            Type::I8 => {
                self.emit_local_get(self.slot(v).lo);
                self.emit_i32_const(0xFF);
                self.emit_op(op::I32_AND);
            }
            Type::I16 => {
                self.emit_local_get(self.slot(v).lo);
                self.emit_i32_const(0xFFFF);
                self.emit_op(op::I32_AND);
            }
            Type::I32 => {
                self.emit_local_get(self.slot(v).lo);
            }
            Type::I64 => {
                self.emit_local_get(self.slot(v).lo);
                self.emit_eqz(op::I64_EQZ);
                self.emit_eqz(op::I32_EQZ);
            }
            Type::I128 => {
                let s = self.slot(v);
                self.emit_local_get(s.lo);
                self.emit_local_get(s.hi);
                self.emit_op(op::I64_OR);
                self.emit_eqz(op::I64_EQZ);
                self.emit_eqz(op::I32_EQZ);
            }
            t => panic!("condition of non-int type {t}"),
        }
    }

    /// Pushes 1 if `v` is zero, else 0.
    fn push_not_cond_i32(&mut self, v: Value) -> Result<(), CodegenError> {
        if let Some((eq, x)) = self.pending_zero_test(v) {
            self.push_zero_test(v, x, !eq);
            return Ok(());
        }
        if let Some((vop, shape, arg)) = self.pending_vreduce_zero(v) {
            self.push_vreduce_truth_i32(v, vop, shape, arg, true);
            return Ok(());
        }
        // A comparison waiting for this use is emitted inverted.
        let local = self.slot(v).lo;
        if let Some(&LocalSrc::Pending(inst)) = self.local_src.get(local as usize)
            && !self.multi_use[inst.index()]
            && let InstData::Icmp { cc, args } = *self.func.inst(inst)
        {
            self.local_src[local as usize] = LocalSrc::Local;
            return self.push_icmp(cc.inverse(), args[0], args[1]);
        }
        // So is a constant that is rebuilt at each use.
        if let Some(&LocalSrc::Remat(inst)) = self.local_src.get(local as usize)
            && let InstData::Iconst { ty, imm } = *self.func.inst(inst)
        {
            self.emit_i32_const(i32::from(imm as u64 & ty.mask() == 0));
            return Ok(());
        }
        match self.val_ty(v) {
            Type::I64 => {
                self.emit_local_get(local);
                self.emit_eqz(op::I64_EQZ);
            }
            Type::I128 => {
                let s = self.slot(v);
                self.emit_local_get(s.lo);
                self.emit_local_get(s.hi);
                self.emit_op(op::I64_OR);
                self.emit_eqz(op::I64_EQZ);
            }
            _ => {
                self.push_cond_i32(v);
                self.emit_eqz(op::I32_EQZ);
            }
        }
        Ok(())
    }

    /// The narrow integer load waiting for this, its only use
    /// ([`LocalSrc::Pending`]): its type, flags, address and offset.
    fn pending_load(&self, v: Value) -> Option<(Type, MemFlags, Value, i32)> {
        if self.pair_half[self.func.resolve(v).index()] {
            return None;
        }
        let local = self.slot(v).lo;
        let Some(&LocalSrc::Pending(inst)) = self.local_src.get(local as usize) else { return None };
        if self.multi_use[inst.index()] || self.pair_use[inst.index()] != PairUse::None {
            return None;
        }
        match *self.func.inst(inst) {
            InstData::Load { ty: ty @ (Type::I8 | Type::I16 | Type::I32), flags, addr, offset } => Some((ty, flags, addr, offset)),
            _ => None,
        }
    }

    /// Consumes the load [`Self::pending_load`] found for `v` and pushes its
    /// value extended (`signed` or not) to `i32`, or to `i64` with `wide`,
    /// in one extending load. False (nothing emitted) when there is no
    /// such load, or it already loads what is asked (`i32` to `i32`).
    ///
    /// The load's local is never set: only a lowering that reads `v` once
    /// may call this.
    fn push_ext_load(&mut self, v: Value, signed: bool, wide: bool) -> bool {
        let Some((ty, flags, addr, offset)) = self.pending_load(v) else { return false };
        let opc = match (ty, signed, wide) {
            (Type::I8, false, false) => op::I32_LOAD8_U,
            (Type::I8, true, false) => op::I32_LOAD8_S,
            (Type::I16, false, false) => op::I32_LOAD16_U,
            (Type::I16, true, false) => op::I32_LOAD16_S,
            (Type::I8, false, true) => op::I64_LOAD8_U,
            (Type::I8, true, true) => op::I64_LOAD8_S,
            (Type::I16, false, true) => op::I64_LOAD16_U,
            (Type::I16, true, true) => op::I64_LOAD16_S,
            (Type::I32, false, true) => op::I64_LOAD32_U,
            (Type::I32, true, true) => op::I64_LOAD32_S,
            _ => return false,
        };
        let local = self.slot(v).lo;
        self.local_src[local as usize] = LocalSrc::Local;
        let off = self.push_mem_base(addr, offset, ty.bytes(), flags);
        self.emit_op(opc);
        self.emit_memarg(Self::natural_align_log2(ty, flags), off);
        true
    }

    /// The `i64` (or `i128`, whose low half it is) that `v` truncates, when
    /// `v` is an `i32` or narrower `trunc` waiting for this, its only use.
    fn pending_trunc64(&self, v: Value) -> Option<Value> {
        if self.pair_half[self.func.resolve(v).index()] {
            return None;
        }
        let local = self.slot(v).lo;
        let Some(&LocalSrc::Pending(inst)) = self.local_src.get(local as usize) else { return None };
        if self.multi_use[inst.index()] || self.pair_use[inst.index()] != PairUse::None {
            return None;
        }
        match *self.func.inst(inst) {
            InstData::Unary { op: UnaryOp::Trunc, ty: Type::I8 | Type::I16 | Type::I32, arg }
                if matches!(self.val_ty(arg), Type::I64 | Type::I128) =>
            {
                Some(arg)
            }
            _ => None,
        }
    }

    fn push_zext_i32(&mut self, v: Value) {
        self.emit_local_get(self.slot(v).lo);
        if self.is_zero_extended(v) {
            return;
        }
        match self.val_ty(v) {
            Type::I8 => {
                self.emit_i32_const(0xFF);
                self.emit_op(op::I32_AND);
            }
            Type::I16 => {
                self.emit_i32_const(0xFFFF);
                self.emit_op(op::I32_AND);
            }
            Type::I32 => {}
            t => panic!("push_zext_i32 on {t}"),
        }
    }

    /// [`Self::push_sext_i32`] for a lowering that reads `v` only here: a
    /// narrow load waiting for it is a sign-extending load.
    fn push_sext_i32_once(&mut self, v: Value) {
        if !self.push_ext_load(v, true, false) {
            self.push_sext_i32(v);
        }
    }

    fn push_sext_i32(&mut self, v: Value) {
        self.emit_local_get(self.slot(v).lo);
        match self.val_ty(v) {
            Type::I8 => self.emit_op(op::I32_EXTEND8_S),
            Type::I16 => self.emit_op(op::I32_EXTEND16_S),
            Type::I32 => {}
            t => panic!("push_sext_i32 on {t}"),
        }
    }

    fn push_abi_arg(&mut self, v: Value, ty: Type, ext: ArgExt) {
        match ty {
            Type::I8 | Type::I16 => match ext {
                ArgExt::Sext => self.push_sext_i32(v),
                ArgExt::Zext => self.push_zext_i32(v),
                ArgExt::None => self.emit_local_get(self.slot(v).lo),
            },
            Type::I128 => {
                let s = self.slot(v);
                self.emit_local_get(s.lo);
                self.emit_local_get(s.hi);
            }
            _ => {
                self.emit_local_get(self.slot(v).lo);
            }
        }
    }

    /// Is `data` reached through `__tls_base`: a thread-local of a module
    /// with `atomics`, which every thread has its own copy of?
    fn is_thread_local(&self, data: forge_ir::DataId) -> bool {
        self.atomics && self.decls.data(data).kind == forge_ir::DataKind::ThreadLocal
    }

    /// Pushes the address of the thread-local `data` plus `offset`.
    ///
    /// With `atomics` it is `__tls_base` (the running thread's block) plus
    /// the offset of `data` in the block, which the linker writes
    /// (`R_WASM_MEMORY_ADDR_TLS_SLEB`): LLVM's local-exec sequence. Without
    /// it there is one thread, and the thread-local is plain data.
    fn emit_tls_addr(&mut self, data: forge_ir::DataId, offset: i32) {
        if !self.atomics {
            return self.emit_symbol_addr(Symbol::Data(data), offset);
        }
        self.emit_op(op::GLOBAL_GET);
        let global_off = self.code.len() as u32;
        uleb32_padded5(&mut self.code, 0);
        self.relocs.push(Reloc {
            offset: global_off,
            kind: RelocKind::WasmGlobalIndexLeb,
            target: RelocTarget::WasmTlsBase,
            addend: 0,
        });
        self.emit_op(op::I32_CONST);
        let rel_off = self.code.len() as u32;
        sleb32_padded5(&mut self.code, 0);
        self.relocs.push(Reloc {
            offset: rel_off,
            kind: RelocKind::WasmMemoryAddrTlsSleb,
            target: RelocTarget::Data(data),
            addend: i64::from(offset),
        });
        self.emit_op(op::I32_ADD);
    }

    fn emit_symbol_addr(&mut self, sym: Symbol, offset: i32) {
        match sym {
            // The address of a thread-local is never a link-time constant
            // in a threaded module, however the IR names it.
            Symbol::Data(data_id) if self.is_thread_local(data_id) => self.emit_tls_addr(data_id, offset),
            Symbol::Data(data_id) => {
                self.emit_op(op::I32_CONST);
                let rel_off = self.code.len() as u32;
                sleb32_padded5(&mut self.code, 0);
                self.relocs.push(Reloc {
                    offset: rel_off,
                    kind: RelocKind::WasmMemoryAddrSleb,
                    target: RelocTarget::Data(data_id),
                    addend: i64::from(offset),
                });
            }
            Symbol::Func(func_id) => {
                self.uses_indirect_table = true;
                self.emit_op(op::I32_CONST);
                let rel_off = self.code.len() as u32;
                sleb32_padded5(&mut self.code, 0);
                self.relocs.push(Reloc {
                    offset: rel_off,
                    kind: RelocKind::WasmTableIndexSleb,
                    target: RelocTarget::Func(func_id),
                    addend: 0,
                });
                if offset != 0 {
                    self.emit_i32_const(offset);
                    self.emit_op(op::I32_ADD);
                }
            }
        }
    }

    // ------------------------------------------------------------------ memory load / store

    /// Pushes the base address of an access of `size` bytes at
    /// `addr + offset` and returns the offset left for the memarg.
    ///
    /// The memarg offset is added without wrapping (the access traps when
    /// the sum leaves the 32-bit address space) while the IR's offset
    /// wraps, so it only takes what cannot wrap: an offset inside the
    /// frame. The offset from a symbol goes in the relocation addend, and
    /// any other is added in `i32` arithmetic.
    fn push_mem_base(&mut self, addr: Value, offset: i32, size: u32, flags: MemFlags) -> u32 {
        let (base, at) = self.fold_addr(addr, offset);
        if let Some(at) = self.frame_access(base, at, size) {
            let fp = self.fp_local.unwrap();
            self.emit_local_get(fp);
            return at;
        }
        if Self::memarg_offset(flags, at) && (base != self.func.resolve(addr) || !self.is_symbol_addr(base)) {
            self.emit_local_get(self.slot(base).lo);
            return at as u32;
        }
        // A symbol's address read only here: one relocated constant.
        let base = self.slot(addr).lo;
        if let Some(&LocalSrc::Remat(inst)) = self.local_src.get(base as usize) {
            match *self.func.inst(inst) {
                InstData::SymbolAddr { sym: sym @ Symbol::Data(_), offset: sym_off } => {
                    self.emit_symbol_addr(sym, sym_off.wrapping_add(offset));
                    return 0;
                }
                InstData::TlsAddr { data } => {
                    self.emit_tls_addr(data, offset);
                    return 0;
                }
                _ => {}
            }
        }
        self.emit_local_get(base);
        if offset != 0 {
            self.emit_i32_const(offset);
            self.emit_op(op::I32_ADD);
        }
        0
    }

    /// Whether an access with `flags` takes the offset `at` from its base
    /// in its memarg, which adds it without wrapping. The access must be
    /// `notrap` (its address is in a live object; LLVM folds the offsets
    /// of in-bounds addresses the same way) and the offset small: the sums
    /// then only differ when the base is within `LOW_MEMORY` of the top of
    /// the address space and the object within `LOW_MEMORY` of address 0,
    /// at the bottom of the shadow stack (the linker's `--stack-first`
    /// layout), which only a stack about to overflow reaches. Any other
    /// access keeps the IR's wrapping addition.
    fn memarg_offset(flags: MemFlags, at: i64) -> bool {
        flags.contains(MemFlags::NOTRAP) && (0..LOW_MEMORY).contains(&at)
    }

    /// Is `v` the address of a data symbol rebuilt at each use, which
    /// takes the access offset in its relocation addend?
    fn is_symbol_addr(&self, v: Value) -> bool {
        let base = self.slot(v).lo;
        matches!(self.local_src.get(base as usize), Some(&LocalSrc::Remat(inst))
            if matches!(*self.func.inst(inst), InstData::SymbolAddr { sym: Symbol::Data(_), .. } | InstData::TlsAddr { .. }))
    }

    fn natural_align_log2(ty: Type, flags: MemFlags) -> u32 {
        if !flags.contains(MemFlags::ALIGNED) {
            return 0;
        }
        match ty {
            Type::I8 => 0,
            Type::I16 | Type::F16 => 1,
            Type::I32 | Type::F32 => 2,
            Type::I64 | Type::F64 | Type::I128 => 3,
            Type::V128 => 4,
            Type::V256 => 5,
            Type::V512 => 6,
        }
    }

    fn emit_load(&mut self, ty: Type, flags: MemFlags, addr: Value, offset: i32, res: Value) -> Result<(), CodegenError> {
        let dst = self.slot(res);
        let align = Self::natural_align_log2(ty, flags);
        if ty == Type::I128 {
            if let Some(at) = self.frame_access(addr, i64::from(offset), 16) {
                return self.emit_load_from_local(self.fp_local.unwrap(), at, ty, dst, flags);
            }
            let base = self.scratch_i32(0);
            let off = self.push_mem_base(addr, offset, 16, flags);
            self.emit_local_tee(base);
            self.emit_op(op::I64_LOAD);
            self.emit_memarg(align, off);
            self.emit_local_set(dst.lo);

            self.emit_local_get(base);
            self.emit_op(op::I64_LOAD);
            self.emit_memarg(align, off + 8);
            self.emit_local_set(dst.hi);
            return Ok(());
        }

        if ty == Type::F16 {
            return Err(CodegenError::Unsupported("f16 load on wasm32".into()));
        }
        let off = self.push_mem_base(addr, offset, ty.bytes(), flags);
        match ty {
            Type::I8 => {
                self.emit_op(op::I32_LOAD8_U);
                self.emit_memarg(0, off);
            }
            Type::I16 => {
                self.emit_op(op::I32_LOAD16_U);
                self.emit_memarg(align, off);
            }
            Type::I32 => {
                self.emit_op(op::I32_LOAD);
                self.emit_memarg(align, off);
            }
            Type::I64 => {
                self.emit_op(op::I64_LOAD);
                self.emit_memarg(align, off);
            }
            Type::F32 => {
                self.emit_op(op::F32_LOAD);
                self.emit_memarg(align, off);
            }
            Type::F64 => {
                self.emit_op(op::F64_LOAD);
                self.emit_memarg(align, off);
            }
            Type::V128 => {
                self.emit_fd(op::FD_V128_LOAD);
                self.emit_memarg(align, off);
            }
            Type::V256 | Type::V512 => return Err(CodegenError::Unsupported(format!("{ty} load on wasm32"))),
            Type::F16 | Type::I128 => unreachable!(),
        }
        self.emit_local_set(dst.lo);
        Ok(())
    }

    fn emit_store(&mut self, flags: MemFlags, value: Value, addr: Value, offset: i32) -> Result<(), CodegenError> {
        let ty = self.val_ty(value);
        let align = Self::natural_align_log2(ty, flags);
        let val = self.slot(value);
        if ty == Type::I128 {
            if let Some(at) = self.frame_access(addr, i64::from(offset), 16) {
                return self.emit_store_slot_at_local(self.fp_local.unwrap(), at, ty, val, flags);
            }
            let base = self.scratch_i32(0);
            let off = self.push_mem_base(addr, offset, 16, flags);
            self.emit_local_tee(base);
            self.emit_local_get(val.lo);
            self.emit_op(op::I64_STORE);
            self.emit_memarg(align, off);

            self.emit_local_get(base);
            self.emit_local_get(val.hi);
            self.emit_op(op::I64_STORE);
            self.emit_memarg(align, off + 8);
            return Ok(());
        }

        if ty == Type::F16 {
            return Err(CodegenError::Unsupported("f16 store on wasm32".into()));
        }
        let off = self.push_mem_base(addr, offset, ty.bytes(), flags);
        // The low bits of an `i64` stored by a truncating store.
        if let Some(wide) = self.pending_trunc64(value) {
            self.local_src[val.lo as usize] = LocalSrc::Local;
            self.emit_local_get(self.slot(wide).lo);
            let opc = match ty {
                Type::I8 => op::I64_STORE8,
                Type::I16 => op::I64_STORE16,
                _ => op::I64_STORE32,
            };
            self.emit_op(opc);
            self.emit_memarg(align, off);
            return Ok(());
        }
        self.emit_local_get(val.lo);
        match ty {
            Type::I8 => {
                self.emit_op(op::I32_STORE8);
                self.emit_memarg(0, off);
            }
            Type::I16 => {
                self.emit_op(op::I32_STORE16);
                self.emit_memarg(align, off);
            }
            Type::I32 => {
                self.emit_op(op::I32_STORE);
                self.emit_memarg(align, off);
            }
            Type::I64 => {
                self.emit_op(op::I64_STORE);
                self.emit_memarg(align, off);
            }
            Type::F32 => {
                self.emit_op(op::F32_STORE);
                self.emit_memarg(align, off);
            }
            Type::F64 => {
                self.emit_op(op::F64_STORE);
                self.emit_memarg(align, off);
            }
            Type::V128 => {
                self.emit_fd(op::FD_V128_STORE);
                self.emit_memarg(align, off);
            }
            Type::V256 | Type::V512 => return Err(CodegenError::Unsupported(format!("{ty} store on wasm32"))),
            Type::F16 | Type::I128 => unreachable!(),
        }
        Ok(())
    }

    fn emit_load_from_local(&mut self, base_local: u32, off: u32, ty: Type, dst: LocalSlot, flags: MemFlags) -> Result<(), CodegenError> {
        let align = Self::natural_align_log2(ty, flags);
        if ty == Type::I128 {
            self.emit_local_get(base_local);
            self.emit_op(op::I64_LOAD);
            self.emit_memarg(align, off);
            self.emit_local_set(dst.lo);
            self.emit_local_get(base_local);
            self.emit_op(op::I64_LOAD);
            self.emit_memarg(align, off + 8);
            self.emit_local_set(dst.hi);
            return Ok(());
        }
        self.emit_local_get(base_local);
        match ty {
            Type::I8 => {
                self.emit_op(op::I32_LOAD8_U);
                self.emit_memarg(0, off);
            }
            Type::I16 => {
                self.emit_op(op::I32_LOAD16_U);
                self.emit_memarg(align, off);
            }
            Type::I32 => {
                self.emit_op(op::I32_LOAD);
                self.emit_memarg(align, off);
            }
            Type::I64 => {
                self.emit_op(op::I64_LOAD);
                self.emit_memarg(align, off);
            }
            Type::F32 => {
                self.emit_op(op::F32_LOAD);
                self.emit_memarg(align, off);
            }
            Type::F64 => {
                self.emit_op(op::F64_LOAD);
                self.emit_memarg(align, off);
            }
            Type::V128 => {
                self.emit_fd(op::FD_V128_LOAD);
                self.emit_memarg(align, off);
            }
            Type::F16 => return Err(CodegenError::Unsupported("f16 load on wasm32".into())),
            Type::V256 | Type::V512 => return Err(CodegenError::Unsupported(format!("{ty} load on wasm32"))),
            Type::I128 => unreachable!(),
        }
        self.emit_local_set(dst.lo);
        Ok(())
    }

    fn emit_store_value_at_local(&mut self, base_local: u32, off: u32, ty: Type, v: Value, flags: MemFlags) -> Result<(), CodegenError> {
        let val = self.slot(v);
        self.emit_store_slot_at_local(base_local, off, ty, val, flags)
    }

    fn emit_store_slot_at_local(&mut self, base_local: u32, off: u32, ty: Type, val: LocalSlot, flags: MemFlags) -> Result<(), CodegenError> {
        let align = Self::natural_align_log2(ty, flags);
        if ty == Type::I128 {
            self.emit_local_get(base_local);
            self.emit_local_get(val.lo);
            self.emit_op(op::I64_STORE);
            self.emit_memarg(align, off);
            self.emit_local_get(base_local);
            self.emit_local_get(val.hi);
            self.emit_op(op::I64_STORE);
            self.emit_memarg(align, off + 8);
            return Ok(());
        }
        self.emit_local_get(base_local);
        self.emit_local_get(val.lo);
        match ty {
            Type::I8 => {
                self.emit_op(op::I32_STORE8);
                self.emit_memarg(0, off);
            }
            Type::I16 => {
                self.emit_op(op::I32_STORE16);
                self.emit_memarg(align, off);
            }
            Type::I32 => {
                self.emit_op(op::I32_STORE);
                self.emit_memarg(align, off);
            }
            Type::I64 => {
                self.emit_op(op::I64_STORE);
                self.emit_memarg(align, off);
            }
            Type::F32 => {
                self.emit_op(op::F32_STORE);
                self.emit_memarg(align, off);
            }
            Type::F64 => {
                self.emit_op(op::F64_STORE);
                self.emit_memarg(align, off);
            }
            Type::V128 => {
                self.emit_fd(op::FD_V128_STORE);
                self.emit_memarg(align, off);
            }
            Type::F16 => return Err(CodegenError::Unsupported("f16 store on wasm32".into())),
            Type::V256 | Type::V512 => return Err(CodegenError::Unsupported(format!("{ty} store on wasm32"))),
            Type::I128 => unreachable!(),
        }
        Ok(())
    }

    // ------------------------------------------------------------------ calls & libcalls

    fn intern_indirect_sig(&mut self, sig: &Signature) -> u32 {
        if let Some(idx) = self.indirect_sigs.iter().position(|s| s == sig) {
            return idx as u32;
        }
        let idx = self.indirect_sigs.len() as u32;
        self.indirect_sigs.push(sig.clone());
        idx
    }

    fn emit_call(
        &mut self,
        sig: &Signature,
        target: CallTarget,
        args: &[Value],
        results: &[Value],
    ) -> Result<(), CodegenError> {
        let wsig = match target {
            CallTarget::Direct(callee) => lower_decl_sig(self.decls.func(callee))?,
            _ => lower_sig(sig)?,
        };
        let fp = self.fp_local;
        let scratch_base = self.call_scratch_offset;

        // Hidden sret pointer (if callee returns > 1 Wasm slot).
        let sret_ptr_off = if let Some(sret) = &wsig.sret {
            let fp = fp.expect("sret call without shadow stack frame");
            self.emit_local_get(fp);
            if scratch_base != 0 {
                self.emit_i32_const(scratch_base as i32);
                self.emit_op(op::I32_ADD);
            }
            sret.size
        } else {
            0
        };

        // Push fixed arguments.
        let fixed_count = wsig.variadic_from.unwrap_or(sig.params.len()).min(args.len());
        for (&v, p) in args[..fixed_count].iter().zip(&sig.params[..fixed_count]) {
            self.push_abi_arg(v, p.ty, p.ext);
        }

        // Push variadic buffer pointer (if C-variadic).
        if let Some(vf) = wsig.variadic_from {
            if args.len() > vf {
                let va_args = &args[vf..];
                let va_tys: SmallVec<[Type; 8]> = va_args.iter().map(|&v| self.val_ty(v)).collect();
                let (_, va_align, va_offs) = varargs_layout(&va_tys).ok_or_else(stack_frame_too_large)?;
                let va_base = scratch_base.checked_add(sret_ptr_off)
                    .and_then(|off| checked_align_up(off, va_align))
                    .ok_or_else(stack_frame_too_large)?;
                let fp = fp.expect("variadic call without shadow stack frame");
                let va_ptr = self.scratch_i32(0);
                self.emit_local_get(fp);
                if va_base != 0 {
                    self.emit_i32_const(va_base as i32);
                    self.emit_op(op::I32_ADD);
                }
                self.emit_local_set(va_ptr);
                for ((&v, &ty), &off) in va_args.iter().zip(&va_tys).zip(&va_offs) {
                    let store_ty = match ty {
                        Type::I8 | Type::I16 => Type::I32,
                        other => other,
                    };
                    if matches!(ty, Type::I8 | Type::I16) {
                        self.emit_local_get(va_ptr);
                        self.push_zext_i32(v);
                        self.emit_op(op::I32_STORE);
                        self.emit_memarg(2, off);
                    } else {
                        self.emit_store_value_at_local(va_ptr, off, store_ty, v, MemFlags::ALIGNED)?;
                    }
                }
                self.emit_local_get(va_ptr);
            } else {
                self.emit_i32_const(0);
            }
        }

        // Emit call instruction + relocation(s).
        match target {
            CallTarget::Direct(callee) => {
                self.emit_op(op::CALL);
                let rel_off = self.code.len() as u32;
                uleb32_padded5(&mut self.code, 0);
                self.relocs.push(Reloc {
                    offset: rel_off,
                    kind: RelocKind::WasmFunctionIndexLeb,
                    target: RelocTarget::Func(callee),
                    addend: 0,
                });
            }
            CallTarget::Lib(lc) => {
                self.emit_op(op::CALL);
                let rel_off = self.code.len() as u32;
                uleb32_padded5(&mut self.code, 0);
                self.relocs.push(Reloc {
                    offset: rel_off,
                    kind: RelocKind::WasmFunctionIndexLeb,
                    target: RelocTarget::LibCall(lc),
                    addend: 0,
                });
            }
            CallTarget::Indirect(callee_val) => {
                self.uses_indirect_table = true;
                let sig_idx = self.intern_indirect_sig(sig);
                self.emit_local_get(self.slot(callee_val).lo);
                self.emit_op(op::CALL_INDIRECT);
                let type_off = self.code.len() as u32;
                uleb32_padded5(&mut self.code, 0);
                self.relocs.push(Reloc {
                    offset: type_off,
                    kind: RelocKind::WasmTypeIndexLeb,
                    target: RelocTarget::WasmType(sig_idx),
                    addend: 0,
                });
                let tbl_off = self.code.len() as u32;
                uleb32_padded5(&mut self.code, 0);
                self.relocs.push(Reloc {
                    offset: tbl_off,
                    kind: RelocKind::WasmTableNumberLeb,
                    target: RelocTarget::WasmIndirectTable,
                    addend: 0,
                });
            }
        }

        // Collect return values.
        if let Some(ref sret) = wsig.sret {
            let fp = fp.expect("sret call without shadow stack frame");
            for (&r, &(off, ty)) in results.iter().zip(&sret.fields) {
                let dst = self.slot(r);
                self.emit_load_from_local(fp, scratch_base + off, ty, dst, MemFlags::ALIGNED)?;
            }
        } else if wsig.wasm_type.results.len() > 1 {
            // Multi-value: the last result is on top.
            for &r in results.iter().rev() {
                let dst = self.slot(r);
                if dst.hi != u32::MAX {
                    self.emit_local_set(dst.hi);
                }
                self.emit_local_set(dst.lo);
            }
        } else if !wsig.wasm_type.results.is_empty() {
            if let Some(&r) = results.first() {
                let dst = self.slot(r);
                self.emit_local_set(dst.lo);
            } else {
                self.emit_op(op::DROP);
            }
        }
        Ok(())
    }

    // ------------------------------------------------------------------ unwinding

    /// The `exnref` local of an exception pointer that has one.
    #[inline]
    fn shadow_of(&self, v: Value) -> Option<u32> {
        self.exn_shadow.get(self.func.resolve(v).index()).copied().filter(|&local| local != u32::MAX)
    }

    /// The exception `inst` resumes unwinding with, when it is the call of
    /// `_Unwind_Resume` that ends a cleanup.
    fn unwind_resume(&self, inst: Inst) -> Option<Value> {
        if !self.decls.unwind {
            return None;
        }
        let InstData::Call { callee, args } = *self.func.inst(inst) else { return None };
        let decl = self.decls.func(callee);
        let args = self.func.list(args);
        (decl.linkage == forge_ir::Linkage::Import && decl.name == UNWIND_RESUME && args.len() == 1).then(|| args[0])
    }

    /// The exception `inst` catches, when it is the `__forge_wasm_catch`
    /// pseudo-op ([`WasmIntrinsicKind::Catch`]).
    fn caught_exception(&self, inst: Inst) -> Option<Value> {
        let InstData::Call { callee, args } = *self.func.inst(inst) else { return None };
        let decl = self.decls.func(callee);
        let args = self.func.list(args);
        (decl.linkage == forge_ir::Linkage::Import
            && args.len() == 1
            && forge_ir::wasm_intrinsic::lookup(&decl.name).is_some_and(|i| i.kind == WasmIntrinsicKind::Catch))
        .then(|| args[0])
    }

    /// Lowers the unwind edges of a function that has some: checks their
    /// form, marks the invoking calls and decides what each landing pad
    /// receives ([`PadClass`]).
    ///
    /// A pad is told by the uses of its `landingpad` result, followed
    /// through the block parameters that carry it, and not by the `catch`
    /// flag of its `invoke`: the inliner sets that flag on the cleanups of
    /// a body it inlines under a catching call. A value that reaches
    /// `_Unwind_Resume` is thrown again, and so may one that reaches the
    /// `__forge_wasm_catch` pseudo-op, so an `exnref` local follows it
    /// from parameter to parameter; any other use reads the address of the
    /// exception.
    fn plan_unwind(&mut self) -> Result<(), CodegenError> {
        let f = self.func;
        let invalid = |what: String| CodegenError::Invalid(format!("{}: {what}", f.name));
        let mut in_edges = vec![0u32; f.blocks.len()];
        for &b in &f.layout {
            if let Some(term) = f.terminator(b) {
                f.for_each_dest(term, |bc| in_edges[bc.block.index()] += 1);
            }
        }
        self.invoking = vec![false; f.insts.len()];
        self.pads = vec![None; f.blocks.len()];
        // Parameter <- argument, over every edge.
        let mut edges: Vec<(Value, Value)> = Vec::new();
        // Value index -> read as an address, thrown again.
        let mut pointer = vec![false; f.values.len()];
        let mut resumed = vec![false; f.values.len()];
        let mut landing: Vec<(Block, Value)> = Vec::new();
        for &b in &f.layout {
            let insts = f.block_insts(b);
            for &i in insts {
                match *f.inst(i) {
                    InstData::Jump { .. } | InstData::Invoke { .. } | InstData::Trap { .. } => {}
                    InstData::Brif { cond, .. } => pointer[f.resolve(cond).index()] = true,
                    InstData::Switch { arg, .. } => pointer[f.resolve(arg).index()] = true,
                    _ => match self.unwind_resume(i).or_else(|| self.caught_exception(i)) {
                        Some(exception) => resumed[f.resolve(exception).index()] = true,
                        None => f.for_each_arg(i, |v| pointer[f.resolve(v).index()] = true),
                    },
                }
            }
            let Some(&term) = insts.last() else { continue };
            f.for_each_dest(term, |bc| {
                for (&arg, &param) in f.list(bc.args).iter().zip(f.block_params(bc.block)) {
                    edges.push((f.resolve(param), f.resolve(arg)));
                }
            });
            let InstData::Invoke { unwind, .. } = *f.inst(term) else { continue };
            let pad = unwind.block;
            let call = insts.len().checked_sub(2).map(|k| insts[k]).filter(|&i| f.inst(i).is_call());
            let Some(call) = call else {
                return Err(invalid(format!("the `invoke` of {b} does not follow its invoking call")));
            };
            if !unwind.args.is_empty() || !f.block_params(pad).is_empty() || in_edges[pad.index()] != 1 {
                return Err(invalid(format!("the landing pad {pad} is not entered by one unwind edge without arguments")));
            }
            self.invoking[call.index()] = true;
            let result = f.block_insts(pad).iter().find(|&&i| matches!(*f.inst(i), InstData::LandingPad)).map(|&i| f.first_result(i));
            self.pads[pad.index()] = Some((PadClass::Opaque, result));
            if let Some(result) = result {
                landing.push((pad, result));
            }
        }
        if landing.is_empty() {
            return Ok(());
        }
        // What an argument is read as, its parameters are too: to a fixed
        // point, from the parameters back to what feeds them.
        loop {
            let mut changed = false;
            for &(param, arg) in &edges {
                for flags in [&mut pointer, &mut resumed] {
                    if flags[param.index()] && !flags[arg.index()] {
                        flags[arg.index()] = true;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        // The values an exception pointer flows into.
        let mut derived = vec![false; f.values.len()];
        for &(_, result) in &landing {
            derived[result.index()] = true;
        }
        loop {
            let mut changed = false;
            for &(param, arg) in &edges {
                if derived[arg.index()] && !derived[param.index()] {
                    derived[param.index()] = true;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        for &(pad, result) in &landing {
            let class = match (resumed[result.index()], pointer[result.index()]) {
                (false, false) => PadClass::Opaque,
                (true, false) => PadClass::Rethrow,
                (false, true) => PadClass::Pointer,
                (true, true) => PadClass::Both,
            };
            self.pads[pad.index()] = Some((class, Some(result)));
        }
        if (0..f.values.len()).any(|v| derived[v] && resumed[v]) {
            self.exn_shadow = vec![u32::MAX; f.values.len()];
            for v in 0..f.values.len() {
                if derived[v] && resumed[v] {
                    self.exn_shadow[v] = self.alloc_local(ValType::ExnRef);
                }
            }
        }
        Ok(())
    }

    /// `block` with one result.
    fn emit_typed_block(&mut self, result: ValType) {
        self.emit_ctl(Ctl::Block);
        self.emit_op(op::BLOCK);
        self.code.push(result as u8);
        self.labels.push(Label::Anon);
    }

    /// The index of the `__cpp_exception` tag, for the linker to fill in.
    fn emit_tag_index(&mut self) {
        let offset = self.code.len() as u32;
        uleb32_padded5(&mut self.code, 0);
        self.relocs.push(Reloc { offset, kind: RelocKind::WasmTagIndexLeb, target: RelocTarget::WasmCppException, addend: 0 });
    }

    /// `try_table` without a result and with these catch clauses: each a
    /// kind of [`catch`] and the label it branches to, counted from outside
    /// the `try_table`. The two kinds that name a tag name
    /// `__cpp_exception`. Each clause is an edge out of the body
    /// ([`Ctl::Catch`]), recorded here and by [`LowerCx::emit_catch_edges`].
    fn emit_try_table(&mut self, clauses: &[(u8, u32)]) {
        self.features_used.insert(WasmFeatures::EXCEPTION_HANDLING);
        self.emit_ctl(Ctl::Block);
        self.emit_op(op::TRY_TABLE);
        self.code.push(op::BLOCK_VOID);
        uleb32(&mut self.code, clauses.len() as u32);
        for &(kind, label) in clauses {
            self.code.push(kind);
            if matches!(kind, catch::CATCH | catch::CATCH_REF) {
                self.emit_tag_index();
            }
            uleb32(&mut self.code, label);
        }
        self.labels.push(Label::Anon);
        self.emit_catch_edges(clauses);
    }

    /// The edges of the clauses of the `try_table` being emitted, from
    /// this point of its body.
    fn emit_catch_edges(&mut self, clauses: &[(u8, u32)]) {
        for &(_, label) in clauses {
            self.emit_ctl(Ctl::Catch(label + 1));
        }
    }

    /// Whether reading `v` now would emit a call: the pending result of a
    /// call, or of an instruction that reads one.
    fn pending_call(&self, v: Value, depth: u32) -> bool {
        let f = self.func;
        let local = self.value_locals[f.resolve(v).index()].lo;
        let Some(&LocalSrc::Pending(inst)) = self.local_src.get(local as usize) else { return false };
        if f.inst(inst).is_call() || depth > MAX_DEFER_DEPTH {
            return true;
        }
        let mut found = false;
        for_each_lowered_arg(f, inst, |a| found |= self.pending_call(a, depth + 1));
        found
    }

    /// Throws again the exception whose address is `exception`
    /// (`_Unwind_Resume`): the `exnref` that came with it, unchanged. An
    /// address no `exnref` follows is thrown as a new `__cpp_exception`.
    fn emit_resume(&mut self, exception: Value) {
        self.features_used.insert(WasmFeatures::EXCEPTION_HANDLING);
        match self.shadow_of(exception) {
            Some(shadow) => {
                self.emit_local_get(shadow);
                self.emit_exit(op::THROW_REF);
            }
            None => {
                self.emit_local_get(self.slot(exception).lo);
                self.emit_exit(op::THROW);
                self.emit_tag_index();
            }
        }
    }

    /// Emits the invoking call of `b` and the entry of its landing pad
    /// `pad`, in the shape LLVM gives them:
    ///
    /// ```text
    /// block                         ;; left when the call returns
    ///   block (result exnref)       ;; or i32, or nothing
    ///     try_table (catch_all_ref 0)
    ///       <the invoking call>
    ///       br 2
    ///     end
    ///     unreachable
    ///   end
    ///   local.set $exception
    ///   <restore __stack_pointer>
    ///   ;; the caller emits the pad here, then the `end`
    /// ```
    ///
    /// Only the invoking call runs inside the `try_table`: no other call of
    /// the block unwinds to this pad.
    fn emit_invoking_call(&mut self, b: Block, pad: Block) -> Result<(), CodegenError> {
        let f = self.func;
        let insts = f.block_insts(b);
        let call = insts[insts.len() - 2];
        debug_assert!(self.invoking[call.index()], "{b} ends in an `invoke` without its invoking call");
        let (class, result) = self.pads[pad.index()].expect("the destination of an unwind edge is a landing pad");
        // A call still to be emitted where the invoking call reads its
        // result would run inside the `try_table` too.
        let mut args: SmallVec<[Value; 8]> = SmallVec::new();
        f.for_each_arg(call, |v| args.push(v));
        for v in args {
            if self.pending_call(v, 0) {
                self.force_pending(v);
            }
        }
        self.emit_block(Label::Anon);
        let clause = match class {
            PadClass::Opaque => {
                self.emit_block(Label::Anon);
                catch::CATCH_ALL
            }
            PadClass::Rethrow | PadClass::Both => {
                self.emit_typed_block(ValType::ExnRef);
                catch::CATCH_ALL_REF
            }
            PadClass::Pointer => {
                self.emit_typed_block(ValType::I32);
                catch::CATCH
            }
        };
        let clauses = [(clause, 0)];
        self.emit_try_table(&clauses);
        self.emit_inst(call)?;
        self.debug_assert_no_pending_multi_use(b);
        self.emit_catch_edges(&clauses);
        self.emit_br(2);
        self.emit_end();
        self.emit_exit(op::UNREACHABLE);
        self.emit_end();
        match (class, result) {
            (PadClass::Opaque, _) | (_, None) => {}
            (PadClass::Pointer, Some(result)) => self.emit_local_set(self.slot(result).lo),
            (PadClass::Rethrow, Some(result)) => {
                let shadow = self.shadow_of(result).expect("an exception thrown again has an `exnref` local");
                self.emit_local_set(shadow);
            }
            (PadClass::Both, Some(result)) => {
                let shadow = self.shadow_of(result).expect("an exception thrown again has an `exnref` local");
                self.emit_local_set(shadow);
                self.emit_exception_address(shadow, self.slot(result).lo);
            }
        }
        // The callee that threw never ran its epilogue.
        let sp = self.sp_base.expect("a function with landing pads keeps its stack pointer");
        self.emit_local_get(sp);
        self.emit_global_set_sp();
        Ok(())
    }

    /// Sets `dst` to the address of the `_Unwind_Exception` the `exnref`
    /// local `exn` holds: thrown again inside a `try_table` that catches it
    /// right back with its value. An exception of another tag (the
    /// embedder's) has no address to give the pad: nothing catches it here
    /// and it goes on, as it passes LLVM's `catch` of the tag, to the pad
    /// of the invoking call this is emitted for (a `__forge_wasm_catch`
    /// that unwinds to the cleanup around it) or out of the function.
    ///
    /// ```text
    /// block (result i32)
    ///   try_table (catch $__cpp_exception 0)
    ///     local.get $exn  throw_ref
    ///   end
    ///   unreachable
    /// end
    /// local.set $dst
    /// ```
    fn emit_exception_address(&mut self, exn: u32, dst: u32) {
        self.emit_typed_block(ValType::I32);
        self.emit_try_table(&[(catch::CATCH, 0)]);
        self.emit_local_get(exn);
        self.emit_exit(op::THROW_REF);
        self.emit_end();
        self.emit_exit(op::UNREACHABLE);
        self.emit_end();
        self.emit_local_set(dst);
    }

    // ------------------------------------------------------------------ tail calls

    /// Whether `inst` calls the `__forge_wasm_musttail` marker.
    fn is_musttail_marker(&self, inst: Inst) -> bool {
        let InstData::Call { callee, .. } = *self.func.inst(inst) else { return false };
        let d = self.decls.func(callee);
        d.linkage == forge_ir::Linkage::Import
            && forge_ir::wasm_intrinsic::lookup(&d.name).is_some_and(|i| i.kind == WasmIntrinsicKind::MustTail)
    }

    /// Whether `call`, the last instruction of `b` before its terminator,
    /// is followed by the `return` of exactly its results: the terminator
    /// is that `return`, or a jump to a block that only returns what the
    /// jump passes it.
    fn returns_results_of(&self, b: Block, call: Inst) -> bool {
        let f = self.func;
        let insts = f.block_insts(b);
        let n = insts.len();
        if n < 2 || insts[n - 2] != call {
            return false;
        }
        let results: SmallVec<[Value; 4]> = f.inst_results(call).collect();
        if results.iter().any(|&r| f.resolve(r) != r) {
            return false;
        }
        let same = |vals: &[Value]| vals.len() == results.len() && vals.iter().zip(&results).all(|(&v, &r)| f.resolve(v) == r);
        match *f.inst(insts[n - 1]) {
            InstData::Return { args } => same(f.list(args)),
            InstData::Jump { ref dest } => {
                let &[ret] = f.block_insts(dest.block) else { return false };
                let InstData::Return { args } = *f.inst(ret) else { return false };
                let params = f.block_params(dest.block);
                let passed = f.list(dest.args);
                if params.len() != passed.len() {
                    return false;
                }
                let returned: Option<SmallVec<[Value; 4]>> = f
                    .list(args)
                    .iter()
                    .map(|&v| {
                        let v = f.resolve(v);
                        params.iter().position(|&p| p == v).map(|k| passed[k])
                    })
                    .collect();
                returned.is_some_and(|r| same(&r))
            }
            _ => false,
        }
    }

    /// How a call of `sig` (of the function `direct`, when one is named)
    /// can replace this function's frame, or why it cannot:
    /// `return_call` hands the callee's results to the caller's caller, so
    /// both must return the same way.
    ///
    /// | caller | callee | |
    /// |---|---|---|
    /// | result | result, same types | `return_call` |
    /// | sret | sret, same types | the caller's sret pointer, `return_call` |
    /// | operand stack | operand stack, same types | `return_call` |
    /// | sret | operand stack | the callee's sret thunk, by its table slot |
    /// | operand stack | sret | not a tail call |
    /// | any | C-variadic | not a tail call (the arguments are in the frame) |
    fn tail_target(&self, sig: &Signature, direct: Option<forge_ir::FuncId>, callee: Option<Value>) -> Result<TailTarget, String> {
        if sig.variadic_from.is_some() || self.wasm_sig.variadic_from.is_some() {
            return Err("a C-variadic function keeps its arguments in the frame of its caller".into());
        }
        check_byval(sig).map_err(|e| e.to_string())?;
        let mine = &self.func.sig.returns;
        let narrow = |ty: Type| matches!(ty, Type::I8 | Type::I16);
        if sig.returns.len() != mine.len()
            || sig.returns.iter().zip(mine).any(|(c, m)| c.ty != m.ty || (narrow(m.ty) && m.ext != ArgExt::None && m.ext != c.ext))
        {
            return Err("the callee does not return what the caller returns".into());
        }
        let wsig = match direct {
            Some(id) => lower_decl_sig(self.decls.func(id)),
            None => lower_sig(sig),
        }
        .map_err(|e| e.to_string())?;
        match (self.wasm_sig.sret.is_some(), wsig.sret.is_some()) {
            (true, false) => match direct {
                Some(id) => Ok(TailTarget::Table(id)),
                None => Err("the callee does not return what the caller returns".into()),
            },
            (false, true) => {
                Err("the caller returns its results on the operand stack and the callee through a hidden pointer".into())
            }
            _ if wsig.wasm_type.results != self.wasm_sig.wasm_type.results => {
                Err("the callee does not return what the caller returns".into())
            }
            _ => match (direct, callee) {
                (Some(id), _) => Ok(TailTarget::Direct(id)),
                (None, Some(v)) => Ok(TailTarget::Indirect(v)),
                (None, None) => Err("the call names no callee".into()),
            },
        }
    }

    /// Finds the calls that leave the function as `return_call` /
    /// `return_call_indirect`: a call immediately followed by the `return`
    /// of exactly its results ([`LowerCx::returns_results_of`]) whose
    /// callee returns the way this function does
    /// ([`LowerCx::tail_target`]).
    ///
    /// * Guaranteed: an indirect call of the result of a
    ///   `__forge_wasm_musttail` marker (Rust's `become`). It is taken
    ///   whatever the frame, which the `return_call` frees first, and
    ///   whatever the module's features (the frontend only emits the marker
    ///   where `tail-call` is enabled). A marker whose call is not one is an
    ///   error: the stack would grow where the program was told it does not.
    /// * Opportunistic: any other call in tail position, with `tail-call`
    ///   enabled, kept only by a function without a frame
    ///   ([`LowerCx::drop_unguaranteed_tail_calls`]): nothing of the caller
    ///   is then left for the callee to point into, and `__stack_pointer` is
    ///   what it was at entry. Never an import by its WebAssembly name or a
    ///   `__forge_*` pseudo-op.
    ///
    /// A block that ends in an `invoke` is never one (its call is not
    /// followed by a `return`), so no `return_call` is inside what catches.
    fn plan_tail_calls(&mut self) -> Result<(), CodegenError> {
        let f = self.func;
        let opportunistic = self.decls.wasm_features.contains(WasmFeatures::TAIL_CALL);
        // Whether this body calls the marker (rather than whether the module
        // declares it): what the function's code depends on is in its body.
        let has_marker = f.layout_insts().any(|(_, i)| self.is_musttail_marker(i));
        if !opportunistic && !has_marker {
            return Ok(());
        }
        self.tail_calls = vec![None; f.blocks.len()];
        self.tail_role = vec![TailRole::None; f.insts.len()];
        let refused = |why: String| CodegenError::Unsupported(format!("{}: guaranteed tail call could not be honored: {why}", f.name));

        // Marker result -> its marker, and how its result is read.
        let mut marker_of: Vec<Option<Inst>> = Vec::new();
        let mut markers: SmallVec<[(Block, Inst); 4]> = SmallVec::new();
        if has_marker {
            for &b in &f.layout {
                for &i in f.block_insts(b) {
                    if !self.is_musttail_marker(i) {
                        continue;
                    }
                    let InstData::Call { args, .. } = *f.inst(i) else { unreachable!() };
                    let ptr = |v: Value| f.value_type(v) == Type::I32;
                    if f.num_results(i) != 1 || !ptr(f.first_result(i)) || f.list(args).len() != 1 || !ptr(f.list(args)[0]) {
                        return Err(CodegenError::Invalid(format!("{}: `{}` is `(ptr) -> ptr`", f.name, forge_ir::wasm_intrinsic::MUSTTAIL)));
                    }
                    if marker_of.is_empty() {
                        marker_of = vec![None; f.values.len()];
                    }
                    marker_of[f.first_result(i).index()] = Some(i);
                    markers.push((b, i));
                }
            }
        }
        // Marker -> (uses of its result, the call that reads it as its callee).
        let mut reads: rustc_hash::FxHashMap<Inst, (u32, Option<Inst>)> = rustc_hash::FxHashMap::default();
        if !markers.is_empty() {
            for (_, i) in f.layout_insts() {
                let callee = match *f.inst(i) {
                    InstData::CallIndirect { callee, .. } => Some(f.resolve(callee)),
                    _ => None,
                };
                f.for_each_arg(i, |v| {
                    let v = f.resolve(v);
                    if let Some(m) = marker_of[v.index()] {
                        let e = reads.entry(m).or_insert((0, None));
                        e.0 += 1;
                        if callee == Some(v) {
                            e.1 = Some(i);
                        }
                    }
                });
            }
        }
        for &(b, m) in &markers {
            let (uses, call) = reads.get(&m).copied().unwrap_or((0, None));
            if uses == 0 {
                // It marks no call.
                self.tail_role[m.index()] = TailRole::MarkerCopy;
                continue;
            }
            let Some(call) = call.filter(|_| uses == 1) else {
                return Err(refused("the callee's address is read by more than its call".into()));
            };
            let InstData::CallIndirect { sig, .. } = *f.inst(call) else { unreachable!() };
            if !self.returns_results_of(b, call) {
                return Err(refused("the call is not followed by the return of its results".into()));
            }
            let InstData::Call { args, .. } = *f.inst(m) else { unreachable!() };
            let addr = f.resolve(f.list(args)[0]);
            let sig = &f.sigs[sig.index()];
            // The function the address names, called as it is declared.
            let named = match f.value_inst_data(addr) {
                Some(&InstData::SymbolAddr { sym: Symbol::Func(id), offset: 0 }) => Some(id),
                _ => None,
            };
            if named.is_some_and(|id| {
                let d = self.decls.func(id);
                d.linkage == forge_ir::Linkage::Import && d.name.starts_with("__forge_")
            }) {
                return Err(refused("the callee is a backend pseudo-op".into()));
            }
            let direct = named.filter(|&id| self.decls.func(id).sig == *sig);
            let target = self.tail_target(sig, direct, Some(f.first_result(m))).map_err(refused)?;
            self.tail_role[m.index()] = if matches!(target, TailTarget::Indirect(_)) { TailRole::MarkerCopy } else { TailRole::Marker };
            self.tail_role[call.index()] = TailRole::Call;
            self.tail_calls[b.index()] = Some(TailCall { call, target, guaranteed: true });
        }
        if !opportunistic {
            return Ok(());
        }
        for &b in &f.layout {
            let insts = f.block_insts(b);
            if insts.len() < 2 || self.tail_calls[b.index()].is_some() {
                continue;
            }
            let call = insts[insts.len() - 2];
            let target = match *f.inst(call) {
                InstData::Call { callee, .. } => {
                    let d = self.decls.func(callee);
                    if d.wasm_import.is_some() || d.name.starts_with("__forge_") {
                        continue;
                    }
                    self.tail_target(&d.sig, Some(callee), None)
                }
                InstData::CallIndirect { sig, callee, .. } => self.tail_target(&f.sigs[sig.index()], None, Some(callee)),
                _ => continue,
            };
            if let Ok(target) = target
                && self.returns_results_of(b, call)
            {
                self.tail_role[call.index()] = TailRole::Call;
                self.tail_calls[b.index()] = Some(TailCall { call, target, guaranteed: false });
            }
        }
        Ok(())
    }

    /// Makes plain calls again of the tail calls no marker guarantees (the
    /// function has a frame) and says whether there was one.
    fn drop_unguaranteed_tail_calls(&mut self) -> bool {
        let mut dropped = false;
        for t in &mut self.tail_calls {
            if let Some(tail) = *t
                && !tail.guaranteed
            {
                self.tail_role[tail.call.index()] = TailRole::None;
                *t = None;
                dropped = true;
            }
        }
        dropped
    }

    /// Ends `b` with its tail call: the caller's sret pointer (when it has
    /// one), the arguments, then the frame is freed (the arguments wait on
    /// the operand stack) and `return_call` / `return_call_indirect` leaves.
    fn emit_tail_call(&mut self, b: Block, tail: TailCall) -> Result<(), CodegenError> {
        let (sig, args) = match *self.func.inst(tail.call) {
            InstData::Call { callee, args } => (self.decls.func(callee).sig.clone(), args),
            InstData::CallIndirect { sig, args, .. } => (self.func.sigs[sig.index()].clone(), args),
            _ => unreachable!("tail call of a non-call"),
        };
        let args: SmallVec<[Value; 8]> = self.func.list(args).iter().copied().collect();
        if let Some(sret) = self.sret_local {
            self.emit_local_get(sret);
        }
        for (&v, p) in args.iter().zip(&sig.params) {
            self.push_abi_arg(v, p.ty, p.ext);
        }
        match tail.target {
            TailTarget::Direct(_) => {}
            TailTarget::Table(id) => self.emit_symbol_addr(Symbol::Func(id), 0),
            TailTarget::Indirect(callee) => self.emit_local_get(self.slot(callee).lo),
        }
        if self.frame_live(b) {
            self.emit_epilogue();
        }
        self.features_used.insert(WasmFeatures::TAIL_CALL);
        self.emit_ctl(Ctl::Exit);
        match tail.target {
            TailTarget::Direct(callee) => {
                self.emit_op(op::RETURN_CALL);
                let offset = self.code.len() as u32;
                uleb32_padded5(&mut self.code, 0);
                self.relocs.push(Reloc { offset, kind: RelocKind::WasmFunctionIndexLeb, target: RelocTarget::Func(callee), addend: 0 });
            }
            TailTarget::Table(_) | TailTarget::Indirect(_) => {
                self.uses_indirect_table = true;
                let sig_idx = self.intern_indirect_sig(&sig);
                self.emit_op(op::RETURN_CALL_INDIRECT);
                let offset = self.code.len() as u32;
                uleb32_padded5(&mut self.code, 0);
                self.relocs.push(Reloc { offset, kind: RelocKind::WasmTypeIndexLeb, target: RelocTarget::WasmType(sig_idx), addend: 0 });
                let offset = self.code.len() as u32;
                uleb32_padded5(&mut self.code, 0);
                self.relocs.push(Reloc { offset, kind: RelocKind::WasmTableNumberLeb, target: RelocTarget::WasmIndirectTable, addend: 0 });
            }
        }
        Ok(())
    }

    fn emit_libcall(&mut self, lc: LibCall, args: &[Value], res: Value) -> Result<(), CodegenError> {
        let sig = libcall_sig(lc);
        self.emit_call(&sig, CallTarget::Lib(lc), args, &[res])
    }

    // ------------------------------------------------------------------ unary ops

    fn emit_unary(&mut self, uop: UnaryOp, ty: Type, arg: Value, res: Value) -> Result<(), CodegenError> {
        let src_ty = self.val_ty(arg);
        let src = self.slot(arg);
        let dst = self.slot(res);

        match uop {
            UnaryOp::NonNull => {
                self.emit_local_get(src.lo);
                self.emit_local_set(dst.lo);
                if src.hi != u32::MAX {
                    self.emit_local_get(src.hi);
                    self.emit_local_set(dst.hi);
                }
            }
            UnaryOp::Ineg => match ty {
                Type::I8 | Type::I16 | Type::I32 => {
                    self.emit_i32_const(0);
                    self.emit_local_get(src.lo);
                    self.emit_op(op::I32_SUB);
                    self.emit_local_set(dst.lo);
                }
                Type::I64 => {
                    self.emit_i64_const(0);
                    self.emit_local_get(src.lo);
                    self.emit_op(op::I64_SUB);
                    self.emit_local_set(dst.lo);
                }
                Type::I128 => {
                    // lo = 0 - a.lo; hi = 0 - a.hi - (a.lo != 0)
                    self.emit_i64_const(0);
                    self.emit_local_get(src.lo);
                    self.emit_op(op::I64_SUB);
                    self.emit_local_set(dst.lo);

                    self.emit_i64_const(0);
                    self.emit_local_get(src.hi);
                    self.emit_op(op::I64_SUB);
                    self.emit_local_get(src.lo);
                    self.emit_i64_const(0);
                    self.emit_op(op::I64_NE);
                    self.emit_op(op::I64_EXTEND_I32_U);
                    self.emit_op(op::I64_SUB);
                    self.emit_local_set(dst.hi);
                }
                _ => return Err(CodegenError::Invalid(format!("ineg on {ty}"))),
            },
            UnaryOp::Bnot => match ty {
                Type::I8 | Type::I16 | Type::I32 => {
                    self.emit_local_get(src.lo);
                    self.emit_i32_const(-1);
                    self.emit_op(op::I32_XOR);
                    self.emit_local_set(dst.lo);
                }
                Type::I64 => {
                    self.emit_local_get(src.lo);
                    self.emit_i64_const(-1);
                    self.emit_op(op::I64_XOR);
                    self.emit_local_set(dst.lo);
                }
                Type::I128 => {
                    self.emit_local_get(src.lo);
                    self.emit_i64_const(-1);
                    self.emit_op(op::I64_XOR);
                    self.emit_local_set(dst.lo);
                    self.emit_local_get(src.hi);
                    self.emit_i64_const(-1);
                    self.emit_op(op::I64_XOR);
                    self.emit_local_set(dst.hi);
                }
                _ => return Err(CodegenError::Invalid(format!("bnot on {ty}"))),
            },
            UnaryOp::Clz => match ty {
                Type::I8 => {
                    self.push_zext_i32(arg);
                    self.emit_op(op::I32_CLZ);
                    self.emit_i32_const(24);
                    self.emit_op(op::I32_SUB);
                    self.emit_local_set(dst.lo);
                }
                Type::I16 => {
                    self.push_zext_i32(arg);
                    self.emit_op(op::I32_CLZ);
                    self.emit_i32_const(16);
                    self.emit_op(op::I32_SUB);
                    self.emit_local_set(dst.lo);
                }
                Type::I32 => {
                    self.emit_local_get(src.lo);
                    self.emit_op(op::I32_CLZ);
                    self.emit_local_set(dst.lo);
                }
                Type::I64 => {
                    self.emit_local_get(src.lo);
                    self.emit_op(op::I64_CLZ);
                    self.emit_local_set(dst.lo);
                }
                Type::I128 => {
                    // hi == 0 ? 64 + clz(lo) : clz(hi)
                    self.emit_local_get(src.lo);
                    self.emit_op(op::I64_CLZ);
                    self.emit_i64_const(64);
                    self.emit_op(op::I64_ADD);
                    self.emit_local_get(src.hi);
                    self.emit_op(op::I64_CLZ);
                    self.emit_local_get(src.hi);
                    self.emit_op(op::I64_EQZ);
                    self.emit_op(op::SELECT);
                    self.emit_local_set(dst.lo);
                    self.emit_i64_const(0);
                    self.emit_local_set(dst.hi);
                }
                _ => return Err(CodegenError::Invalid(format!("clz on {ty}"))),
            },
            UnaryOp::Ctz => match ty {
                Type::I8 => {
                    self.push_zext_i32(arg);
                    self.emit_i32_const(0x100);
                    self.emit_op(op::I32_OR);
                    self.emit_op(op::I32_CTZ);
                    self.emit_local_set(dst.lo);
                }
                Type::I16 => {
                    self.push_zext_i32(arg);
                    self.emit_i32_const(0x10000);
                    self.emit_op(op::I32_OR);
                    self.emit_op(op::I32_CTZ);
                    self.emit_local_set(dst.lo);
                }
                Type::I32 => {
                    self.emit_local_get(src.lo);
                    self.emit_op(op::I32_CTZ);
                    self.emit_local_set(dst.lo);
                }
                Type::I64 => {
                    self.emit_local_get(src.lo);
                    self.emit_op(op::I64_CTZ);
                    self.emit_local_set(dst.lo);
                }
                Type::I128 => {
                    // lo == 0 ? 64 + ctz(hi) : ctz(lo)
                    self.emit_local_get(src.hi);
                    self.emit_op(op::I64_CTZ);
                    self.emit_i64_const(64);
                    self.emit_op(op::I64_ADD);
                    self.emit_local_get(src.lo);
                    self.emit_op(op::I64_CTZ);
                    self.emit_local_get(src.lo);
                    self.emit_op(op::I64_EQZ);
                    self.emit_op(op::SELECT);
                    self.emit_local_set(dst.lo);
                    self.emit_i64_const(0);
                    self.emit_local_set(dst.hi);
                }
                _ => return Err(CodegenError::Invalid(format!("ctz on {ty}"))),
            },
            UnaryOp::Popcnt => match ty {
                Type::I8 | Type::I16 => {
                    self.push_zext_i32(arg);
                    self.emit_op(op::I32_POPCNT);
                    self.emit_local_set(dst.lo);
                }
                Type::I32 => {
                    self.emit_local_get(src.lo);
                    self.emit_op(op::I32_POPCNT);
                    self.emit_local_set(dst.lo);
                }
                Type::I64 => {
                    self.emit_local_get(src.lo);
                    self.emit_op(op::I64_POPCNT);
                    self.emit_local_set(dst.lo);
                }
                Type::I128 => {
                    self.emit_local_get(src.lo);
                    self.emit_op(op::I64_POPCNT);
                    self.emit_local_get(src.hi);
                    self.emit_op(op::I64_POPCNT);
                    self.emit_op(op::I64_ADD);
                    self.emit_local_set(dst.lo);
                    self.emit_i64_const(0);
                    self.emit_local_set(dst.hi);
                }
                _ => return Err(CodegenError::Invalid(format!("popcnt on {ty}"))),
            },
            UnaryOp::Bswap => match ty {
                Type::I8 => {
                    self.emit_local_get(src.lo);
                    self.emit_local_set(dst.lo);
                }
                Type::I16 => {
                    let t = self.scratch_i32(0);
                    self.push_zext_i32(arg);
                    self.emit_local_tee(t);
                    self.emit_i32_const(8);
                    self.emit_op(op::I32_SHL);
                    self.emit_local_get(t);
                    self.emit_i32_const(8);
                    self.emit_op(op::I32_SHR_U);
                    self.emit_op(op::I32_OR);
                    self.emit_local_set(dst.lo);
                }
                Type::I32 => {
                    self.emit_bswap32_local(src.lo, dst.lo);
                }
                Type::I64 => {
                    self.emit_bswap64_local(src.lo, dst.lo);
                }
                Type::I128 => {
                    let t = self.scratch_i64(0);
                    self.emit_bswap64_local(src.hi, t);
                    self.emit_bswap64_local(src.lo, dst.hi);
                    self.emit_local_get(t);
                    self.emit_local_set(dst.lo);
                }
                _ => return Err(CodegenError::Invalid(format!("bswap on {ty}"))),
            },
            UnaryOp::Bitrev => match ty {
                Type::I8 => {
                    let t = self.scratch_i32(0);
                    self.emit_bitrev32_local(src.lo, t);
                    self.emit_local_get(t);
                    self.emit_i32_const(24);
                    self.emit_op(op::I32_SHR_U);
                    self.emit_local_set(dst.lo);
                }
                Type::I16 => {
                    let t = self.scratch_i32(0);
                    self.emit_bitrev32_local(src.lo, t);
                    self.emit_local_get(t);
                    self.emit_i32_const(16);
                    self.emit_op(op::I32_SHR_U);
                    self.emit_local_set(dst.lo);
                }
                Type::I32 => {
                    self.emit_bitrev32_local(src.lo, dst.lo);
                }
                Type::I64 => {
                    self.emit_bitrev64_local(src.lo, dst.lo);
                }
                Type::I128 => {
                    let t = self.scratch_i64(0);
                    self.emit_bitrev64_local(src.hi, t);
                    self.emit_bitrev64_local(src.lo, dst.hi);
                    self.emit_local_get(t);
                    self.emit_local_set(dst.lo);
                }
                _ => return Err(CodegenError::Invalid(format!("bitrev on {ty}"))),
            },
            UnaryOp::Sext => match (src_ty, ty) {
                (Type::I8, Type::I16 | Type::I32) | (Type::I16, Type::I32) => {
                    self.push_sext_i32_once(arg);
                    self.emit_local_set(dst.lo);
                }
                (Type::I8 | Type::I16 | Type::I32, Type::I64) => {
                    if !self.push_ext_load(arg, true, true) {
                        self.push_sext_i32(arg);
                        self.emit_op(op::I64_EXTEND_I32_S);
                    }
                    self.emit_local_set(dst.lo);
                }
                (Type::I8 | Type::I16 | Type::I32, Type::I128) => {
                    if !self.push_ext_load(arg, true, true) {
                        self.push_sext_i32(arg);
                        self.emit_op(op::I64_EXTEND_I32_S);
                    }
                    self.emit_local_tee(dst.lo);
                    self.emit_i64_const(63);
                    self.emit_op(op::I64_SHR_S);
                    self.emit_local_set(dst.hi);
                }
                (Type::I64, Type::I128) => {
                    self.emit_local_get(src.lo);
                    self.emit_local_tee(dst.lo);
                    self.emit_i64_const(63);
                    self.emit_op(op::I64_SHR_S);
                    self.emit_local_set(dst.hi);
                }
                _ => return Err(CodegenError::Invalid(format!("sext {src_ty} -> {ty}"))),
            },
            UnaryOp::Uext => match (src_ty, ty) {
                (Type::I8, Type::I16 | Type::I32) => {
                    self.push_zext_i32(arg);
                    self.emit_local_set(dst.lo);
                }
                (Type::I16, Type::I32) => {
                    self.push_zext_i32(arg);
                    self.emit_local_set(dst.lo);
                }
                (Type::I8 | Type::I16 | Type::I32, Type::I64) => {
                    // `uext_i64(trunc_i32(x >>_u k))` with `32 <= (k & 63) < 64`
                    // already has zero upper 32 bits: skip both `i32.wrap_i64`
                    // and `i64.extend_i32_u`.
                    let folded_hi_shift = if src_ty == Type::I32
                        && let Some(wide) = self.pending_trunc64(arg)
                        && self.val_ty(wide) == Type::I64
                        && let Some(&InstData::Binary { op: BinaryOp::Ushr, args: [_, sh] }) =
                            self.func.value_inst_data(self.func.resolve(wide))
                        && self.func.iconst_value(self.func.resolve(sh)).is_some_and(|c| (c as u64 & 63) >= 32)
                    {
                        self.local_src[src.lo as usize] = LocalSrc::Local;
                        self.emit_local_get(self.slot(wide).lo);
                        true
                    } else {
                        false
                    };
                    if !folded_hi_shift && !self.push_ext_load(arg, false, true) {
                        self.push_zext_i32(arg);
                        self.emit_op(op::I64_EXTEND_I32_U);
                    }
                    self.emit_local_set(dst.lo);
                }
                (Type::I8 | Type::I16 | Type::I32, Type::I128) => {
                    if !self.push_ext_load(arg, false, true) {
                        self.push_zext_i32(arg);
                        self.emit_op(op::I64_EXTEND_I32_U);
                    }
                    self.emit_local_set(dst.lo);
                    self.emit_i64_const(0);
                    self.emit_local_set(dst.hi);
                }
                (Type::I64, Type::I128) => {
                    self.emit_local_get(src.lo);
                    self.emit_local_set(dst.lo);
                    self.emit_i64_const(0);
                    self.emit_local_set(dst.hi);
                }
                _ => return Err(CodegenError::Invalid(format!("uext {src_ty} -> {ty}"))),
            },
            UnaryOp::Trunc => match (src_ty, ty) {
                (Type::I128, Type::I64) => {
                    self.emit_local_get(src.lo);
                    self.emit_local_set(dst.lo);
                }
                (Type::I128 | Type::I64, Type::I32 | Type::I16 | Type::I8) => {
                    self.emit_local_get(src.lo);
                    self.emit_op(op::I32_WRAP_I64);
                    self.emit_local_set(dst.lo);
                }
                (Type::I32 | Type::I16, Type::I16 | Type::I8) => {
                    self.emit_local_get(src.lo);
                    self.emit_local_set(dst.lo);
                }
                _ => return Err(CodegenError::Invalid(format!("trunc {src_ty} -> {ty}"))),
            },
            UnaryOp::Fneg | UnaryOp::Fabs | UnaryOp::Sqrt | UnaryOp::Floor | UnaryOp::Ceil | UnaryOp::FTrunc | UnaryOp::Nearest => {
                self.emit_local_get(src.lo);
                let opc = match (ty, uop) {
                    (Type::F32, UnaryOp::Fneg) => op::F32_NEG,
                    (Type::F32, UnaryOp::Fabs) => op::F32_ABS,
                    (Type::F32, UnaryOp::Sqrt) => op::F32_SQRT,
                    (Type::F32, UnaryOp::Floor) => op::F32_FLOOR,
                    (Type::F32, UnaryOp::Ceil) => op::F32_CEIL,
                    (Type::F32, UnaryOp::FTrunc) => op::F32_TRUNC,
                    (Type::F32, UnaryOp::Nearest) => op::F32_NEAREST,
                    (Type::F64, UnaryOp::Fneg) => op::F64_NEG,
                    (Type::F64, UnaryOp::Fabs) => op::F64_ABS,
                    (Type::F64, UnaryOp::Sqrt) => op::F64_SQRT,
                    (Type::F64, UnaryOp::Floor) => op::F64_FLOOR,
                    (Type::F64, UnaryOp::Ceil) => op::F64_CEIL,
                    (Type::F64, UnaryOp::FTrunc) => op::F64_TRUNC,
                    (Type::F64, UnaryOp::Nearest) => op::F64_NEAREST,
                    _ => return Err(CodegenError::Unsupported(format!("{uop:?} on {ty}"))),
                };
                self.emit_op(opc);
                self.emit_local_set(dst.lo);
            }
            UnaryOp::Round => match ty {
                // trunc(x + copysign(0.5.next_down(), x)): branchless IEEE-exact round-ties-away.
                Type::F32 => {
                    self.emit_local_get(src.lo);
                    self.emit_f32_const(0x3EFF_FFFF); // 0.5_f32.next_down()
                    self.emit_local_get(src.lo);
                    self.emit_op(op::F32_COPYSIGN);
                    self.emit_op(op::F32_ADD);
                    self.emit_op(op::F32_TRUNC);
                    self.emit_local_set(dst.lo);
                }
                Type::F64 => {
                    self.emit_local_get(src.lo);
                    self.emit_f64_const(0x3FDF_FFFF_FFFF_FFFF); // 0.5_f64.next_down()
                    self.emit_local_get(src.lo);
                    self.emit_op(op::F64_COPYSIGN);
                    self.emit_op(op::F64_ADD);
                    self.emit_op(op::F64_TRUNC);
                    self.emit_local_set(dst.lo);
                }
                _ => return Err(CodegenError::Unsupported(format!("round on {ty}"))),
            },
            UnaryOp::SToF => match (src_ty, ty) {
                (Type::I8 | Type::I16 | Type::I32, Type::F32) => {
                    self.push_sext_i32_once(arg);
                    self.emit_op(op::F32_CONVERT_I32_S);
                    self.emit_local_set(dst.lo);
                }
                (Type::I8 | Type::I16 | Type::I32, Type::F64) => {
                    self.push_sext_i32_once(arg);
                    self.emit_op(op::F64_CONVERT_I32_S);
                    self.emit_local_set(dst.lo);
                }
                (Type::I64, Type::F32) => {
                    self.emit_local_get(src.lo);
                    self.emit_op(op::F32_CONVERT_I64_S);
                    self.emit_local_set(dst.lo);
                }
                (Type::I64, Type::F64) => {
                    self.emit_local_get(src.lo);
                    self.emit_op(op::F64_CONVERT_I64_S);
                    self.emit_local_set(dst.lo);
                }
                (Type::I128, Type::F32) => self.emit_libcall(LibCall::FloatTiSf, &[arg], res)?,
                (Type::I128, Type::F64) => self.emit_libcall(LibCall::FloatTiDf, &[arg], res)?,
                _ => return Err(CodegenError::Unsupported(format!("stof {src_ty} -> {ty}"))),
            },
            UnaryOp::UToF => match (src_ty, ty) {
                (Type::I8 | Type::I16 | Type::I32, Type::F32) => {
                    self.push_zext_i32(arg);
                    self.emit_op(op::F32_CONVERT_I32_U);
                    self.emit_local_set(dst.lo);
                }
                (Type::I8 | Type::I16 | Type::I32, Type::F64) => {
                    self.push_zext_i32(arg);
                    self.emit_op(op::F64_CONVERT_I32_U);
                    self.emit_local_set(dst.lo);
                }
                (Type::I64, Type::F32) => {
                    self.emit_local_get(src.lo);
                    self.emit_op(op::F32_CONVERT_I64_U);
                    self.emit_local_set(dst.lo);
                }
                (Type::I64, Type::F64) => {
                    self.emit_local_get(src.lo);
                    self.emit_op(op::F64_CONVERT_I64_U);
                    self.emit_local_set(dst.lo);
                }
                (Type::I128, Type::F32) => self.emit_libcall(LibCall::FloatUnTiSf, &[arg], res)?,
                (Type::I128, Type::F64) => self.emit_libcall(LibCall::FloatUnTiDf, &[arg], res)?,
                _ => return Err(CodegenError::Unsupported(format!("utof {src_ty} -> {ty}"))),
            },
            UnaryOp::FToSSat => match (src_ty, ty) {
                (Type::F32, Type::I32) => {
                    self.emit_local_get(src.lo);
                    self.emit_fc(op::FC_I32_TRUNC_SAT_F32_S);
                    self.emit_local_set(dst.lo);
                }
                (Type::F64, Type::I32) => {
                    self.emit_local_get(src.lo);
                    self.emit_fc(op::FC_I32_TRUNC_SAT_F64_S);
                    self.emit_local_set(dst.lo);
                }
                (Type::F32, Type::I64) => {
                    self.emit_local_get(src.lo);
                    self.emit_fc(op::FC_I64_TRUNC_SAT_F32_S);
                    self.emit_local_set(dst.lo);
                }
                (Type::F64, Type::I64) => {
                    self.emit_local_get(src.lo);
                    self.emit_fc(op::FC_I64_TRUNC_SAT_F64_S);
                    self.emit_local_set(dst.lo);
                }
                (Type::F32 | Type::F64, Type::I8 | Type::I16) => {
                    let t = self.scratch_i32(0);
                    let (lo_bound, hi_bound) = if ty == Type::I8 { (-128, 127) } else { (-32768, 32767) };
                    self.emit_local_get(src.lo);
                    self.emit_fc(if src_ty == Type::F32 { op::FC_I32_TRUNC_SAT_F32_S } else { op::FC_I32_TRUNC_SAT_F64_S });
                    self.emit_local_tee(t);
                    self.emit_i32_const(lo_bound);
                    self.emit_local_get(t);
                    self.emit_i32_const(lo_bound);
                    self.emit_op(op::I32_GE_S);
                    self.emit_op(op::SELECT);
                    self.emit_local_tee(t);
                    self.emit_i32_const(hi_bound);
                    self.emit_local_get(t);
                    self.emit_i32_const(hi_bound);
                    self.emit_op(op::I32_LE_S);
                    self.emit_op(op::SELECT);
                    self.emit_local_set(dst.lo);
                }
                (Type::F32, Type::I128) => self.emit_libcall(LibCall::FixSfTi, &[arg], res)?,
                (Type::F64, Type::I128) => self.emit_libcall(LibCall::FixDfTi, &[arg], res)?,
                _ => return Err(CodegenError::Unsupported(format!("ftos_sat {src_ty} -> {ty}"))),
            },
            UnaryOp::FToUSat => match (src_ty, ty) {
                (Type::F32, Type::I32) => {
                    self.emit_local_get(src.lo);
                    self.emit_fc(op::FC_I32_TRUNC_SAT_F32_U);
                    self.emit_local_set(dst.lo);
                }
                (Type::F64, Type::I32) => {
                    self.emit_local_get(src.lo);
                    self.emit_fc(op::FC_I32_TRUNC_SAT_F64_U);
                    self.emit_local_set(dst.lo);
                }
                (Type::F32, Type::I64) => {
                    self.emit_local_get(src.lo);
                    self.emit_fc(op::FC_I64_TRUNC_SAT_F32_U);
                    self.emit_local_set(dst.lo);
                }
                (Type::F64, Type::I64) => {
                    self.emit_local_get(src.lo);
                    self.emit_fc(op::FC_I64_TRUNC_SAT_F64_U);
                    self.emit_local_set(dst.lo);
                }
                (Type::F32 | Type::F64, Type::I8 | Type::I16) => {
                    let t = self.scratch_i32(0);
                    let hi_bound = if ty == Type::I8 { 255 } else { 65535 };
                    self.emit_local_get(src.lo);
                    self.emit_fc(if src_ty == Type::F32 { op::FC_I32_TRUNC_SAT_F32_U } else { op::FC_I32_TRUNC_SAT_F64_U });
                    self.emit_local_tee(t);
                    self.emit_i32_const(hi_bound);
                    self.emit_local_get(t);
                    self.emit_i32_const(hi_bound);
                    self.emit_op(op::I32_LE_U);
                    self.emit_op(op::SELECT);
                    self.emit_local_set(dst.lo);
                }
                (Type::F32, Type::I128) => self.emit_libcall(LibCall::FixUnsSfTi, &[arg], res)?,
                (Type::F64, Type::I128) => self.emit_libcall(LibCall::FixUnsDfTi, &[arg], res)?,
                _ => return Err(CodegenError::Unsupported(format!("ftou_sat {src_ty} -> {ty}"))),
            },
            UnaryOp::FPromote => {
                self.emit_local_get(src.lo);
                self.emit_op(op::F64_PROMOTE_F32);
                self.emit_local_set(dst.lo);
            }
            UnaryOp::FDemote => {
                self.emit_local_get(src.lo);
                self.emit_op(op::F32_DEMOTE_F64);
                self.emit_local_set(dst.lo);
            }
            UnaryOp::Bitcast => match (src_ty, ty) {
                (Type::I32, Type::F32) => {
                    self.emit_local_get(src.lo);
                    self.emit_op(op::F32_REINTERPRET_I32);
                    self.emit_local_set(dst.lo);
                }
                (Type::F32, Type::I32) => {
                    self.emit_local_get(src.lo);
                    self.emit_op(op::I32_REINTERPRET_F32);
                    self.emit_local_set(dst.lo);
                }
                (Type::I64, Type::F64) => {
                    self.emit_local_get(src.lo);
                    self.emit_op(op::F64_REINTERPRET_I64);
                    self.emit_local_set(dst.lo);
                }
                (Type::F64, Type::I64) => {
                    self.emit_local_get(src.lo);
                    self.emit_op(op::I64_REINTERPRET_F64);
                    self.emit_local_set(dst.lo);
                }
                (Type::I128, Type::V128) => {
                    self.emit_local_get(src.lo);
                    self.emit_fd(op::FD_I64X2_SPLAT);
                    self.emit_local_get(src.hi);
                    self.emit_fd(op::FD_I64X2_REPLACE_LANE);
                    self.code.push(1);
                    self.emit_local_set(dst.lo);
                }
                (Type::V128, Type::I128) => {
                    self.emit_local_get(src.lo);
                    self.emit_fd(op::FD_I64X2_EXTRACT_LANE);
                    self.code.push(0);
                    self.emit_local_set(dst.lo);
                    self.emit_local_get(src.lo);
                    self.emit_fd(op::FD_I64X2_EXTRACT_LANE);
                    self.code.push(1);
                    self.emit_local_set(dst.hi);
                }
                (a, b) if a == b => {
                    self.emit_local_get(src.lo);
                    self.emit_local_set(dst.lo);
                    if src.hi != u32::MAX {
                        self.emit_local_get(src.hi);
                        self.emit_local_set(dst.hi);
                    }
                }
                _ => return Err(CodegenError::Unsupported(format!("bitcast {src_ty} -> {ty}"))),
            },
        }
        Ok(())
    }

    fn emit_bswap32_local(&mut self, src: u32, dst: u32) {
        // ((x & 0xff) << 24) | ((x & 0xff00) << 8) | ((x >>u 8) & 0xff00) | (x >>u 24)
        let x = self.scratch_i32(1);
        self.emit_local_get(src);
        self.emit_local_set(x);

        self.emit_local_get(x);
        self.emit_i32_const(24);
        self.emit_op(op::I32_SHL);

        self.emit_local_get(x);
        self.emit_i32_const(0xFF00);
        self.emit_op(op::I32_AND);
        self.emit_i32_const(8);
        self.emit_op(op::I32_SHL);
        self.emit_op(op::I32_OR);

        self.emit_local_get(x);
        self.emit_i32_const(8);
        self.emit_op(op::I32_SHR_U);
        self.emit_i32_const(0xFF00);
        self.emit_op(op::I32_AND);
        self.emit_op(op::I32_OR);

        self.emit_local_get(x);
        self.emit_i32_const(24);
        self.emit_op(op::I32_SHR_U);
        self.emit_op(op::I32_OR);
        self.emit_local_set(dst);
    }

    fn emit_bswap64_local(&mut self, src: u32, dst: u32) {
        let x = self.scratch_i64(1);
        self.emit_local_get(src);
        self.emit_local_set(x);
        // Step 1: swap adjacent bytes: ((x & 0x00ff...) << 8) | ((x >> 8) & 0x00ff...)
        let swap = |cx: &mut Self, mask: i64, shift: i64| {
            cx.emit_local_get(x);
            cx.emit_i64_const(mask);
            cx.emit_op(op::I64_AND);
            cx.emit_i64_const(shift);
            cx.emit_op(op::I64_SHL);
            cx.emit_local_get(x);
            cx.emit_i64_const(shift);
            cx.emit_op(op::I64_SHR_U);
            cx.emit_i64_const(mask);
            cx.emit_op(op::I64_AND);
            cx.emit_op(op::I64_OR);
            cx.emit_local_set(x);
        };
        swap(self, 0x00FF_00FF_00FF_00FFu64 as i64, 8);
        swap(self, 0x0000_FFFF_0000_FFFFu64 as i64, 16);
        self.emit_local_get(x);
        self.emit_i64_const(32);
        self.emit_op(op::I64_ROTR);
        self.emit_local_set(dst);
    }

    fn emit_bitrev32_local(&mut self, src: u32, dst: u32) {
        let x = self.scratch_i32(1);
        self.emit_local_get(src);
        self.emit_local_set(x);
        let step = |cx: &mut Self, mask: i32, shift: i32| {
            cx.emit_local_get(x);
            cx.emit_i32_const(mask);
            cx.emit_op(op::I32_AND);
            cx.emit_i32_const(shift);
            cx.emit_op(op::I32_SHL);
            cx.emit_local_get(x);
            cx.emit_i32_const(shift);
            cx.emit_op(op::I32_SHR_U);
            cx.emit_i32_const(mask);
            cx.emit_op(op::I32_AND);
            cx.emit_op(op::I32_OR);
            cx.emit_local_set(x);
        };
        step(self, 0x5555_5555u32 as i32, 1);
        step(self, 0x3333_3333u32 as i32, 2);
        step(self, 0x0F0F_0F0Fu32 as i32, 4);
        step(self, 0x00FF_00FFu32 as i32, 8);
        self.emit_local_get(x);
        self.emit_i32_const(16);
        self.emit_op(op::I32_ROTR);
        self.emit_local_set(dst);
    }

    fn emit_bitrev64_local(&mut self, src: u32, dst: u32) {
        let x = self.scratch_i64(1);
        self.emit_local_get(src);
        self.emit_local_set(x);
        let step = |cx: &mut Self, mask: i64, shift: i64| {
            cx.emit_local_get(x);
            cx.emit_i64_const(mask);
            cx.emit_op(op::I64_AND);
            cx.emit_i64_const(shift);
            cx.emit_op(op::I64_SHL);
            cx.emit_local_get(x);
            cx.emit_i64_const(shift);
            cx.emit_op(op::I64_SHR_U);
            cx.emit_i64_const(mask);
            cx.emit_op(op::I64_AND);
            cx.emit_op(op::I64_OR);
            cx.emit_local_set(x);
        };
        step(self, 0x5555_5555_5555_5555u64 as i64, 1);
        step(self, 0x3333_3333_3333_3333u64 as i64, 2);
        step(self, 0x0F0F_0F0F_0F0F_0F0Fu64 as i64, 4);
        step(self, 0x00FF_00FF_00FF_00FFu64 as i64, 8);
        step(self, 0x0000_FFFF_0000_FFFFu64 as i64, 16);
        self.emit_local_get(x);
        self.emit_i64_const(32);
        self.emit_op(op::I64_ROTR);
        self.emit_local_set(dst);
    }

    /// Leftmost non-deferred local read when pushing `v` (following single-use
    /// pure pending unary/binary trees whose first operand is pushed first).
    fn leftmost_local(&self, v: Value, depth: u32) -> Option<u32> {
        if depth > 8 {
            return None;
        }
        let s = self.slot(v).lo;
        match self.local_src.get(s as usize).copied().unwrap_or(LocalSrc::Local) {
            LocalSrc::Local => Some(s),
            LocalSrc::Remat(_) => None,
            LocalSrc::Pending(inst) => match *self.func.inst(inst) {
                InstData::Unary {
                    op:
                        UnaryOp::NonNull
                        | UnaryOp::Bnot
                        | UnaryOp::Clz
                        | UnaryOp::Ctz
                        | UnaryOp::Popcnt
                        | UnaryOp::Sext
                        | UnaryOp::Uext
                        | UnaryOp::Trunc
                        | UnaryOp::Bitcast
                        | UnaryOp::Fneg
                        | UnaryOp::Fabs
                        | UnaryOp::Sqrt
                        | UnaryOp::Floor
                        | UnaryOp::Ceil
                        | UnaryOp::FTrunc
                        | UnaryOp::Nearest
                        | UnaryOp::FPromote
                        | UnaryOp::FDemote,
                    arg,
                    ..
                } => self.leftmost_local(arg, depth + 1),
                InstData::Binary { args: [a, _], .. } if self.deferrable(inst) == Some(false) => {
                    self.leftmost_local(a, depth + 1)
                }
                _ => None,
            },
        }
    }

    // ------------------------------------------------------------------ binary ops

    fn emit_binary(&mut self, bop: BinaryOp, a: Value, b: Value, res: Value) -> Result<(), CodegenError> {
        let ty = self.val_ty(res);
        if ty == Type::I128 {
            return self.emit_binary_i128(bop, a, b, res);
        }
        let sa = self.slot(a);
        let sb = self.slot(b);
        let dst = self.slot(res);

        match bop {
            BinaryOp::Iadd | BinaryOp::Isub | BinaryOp::Imul | BinaryOp::Band | BinaryOp::Bor | BinaryOp::Bxor => {
                // For commutative ops, if `b` (or the leftmost leaf of its pure
                // pending tree) was just written by the immediately preceding
                // `local.set`, push `b` first so `locals::compact` cancels the
                // `local.set; local.get` pair.
                let commutative = !matches!(bop, BinaryOp::Isub);
                let swap = commutative
                    && sa.lo != sb.lo
                    && self.last_set.0 == self.code.len()
                    && self.leftmost_local(b, 0) == Some(self.last_set.1)
                    && self.leftmost_local(a, 0) != Some(self.last_set.1)
                    && self.is_pure_nonload_val(a, 0)
                    && self.is_pure_nonload_val(b, 0);
                let narrow_arith = matches!(ty, Type::I8 | Type::I16) && matches!(bop, BinaryOp::Iadd | BinaryOp::Isub | BinaryOp::Imul);
                let push_op = |cx: &mut Self, slot: LocalSlot| {
                    if narrow_arith
                        && let Some(LocalSrc::Remat(inst)) = cx.local_src.get(slot.lo as usize).copied()
                        && let InstData::Iconst { imm, .. } = *cx.func.inst(inst)
                    {
                        let raw = imm as i32;
                        let signed = if ty == Type::I8 { imm as i8 as i32 } else { imm as i16 as i32 };
                        // Narrow add/sub/mul ignore upper bits and their results are not
                        // zero-extended, so a smaller signed SLEB128 immediate is equivalent
                        // (e.g. `i32.const 255` -> `i32.const -1`).
                        if signed != raw && (-64..64).contains(&signed) && !(-64..64).contains(&raw) {
                            cx.emit_i32_const(signed);
                            return;
                        }
                    }
                    cx.emit_local_get(slot.lo);
                };
                if swap {
                    push_op(self, sb);
                    push_op(self, sa);
                } else {
                    push_op(self, sa);
                    push_op(self, sb);
                }
                let opc = match (ty, bop) {
                    (Type::I8 | Type::I16 | Type::I32, BinaryOp::Iadd) => op::I32_ADD,
                    (Type::I8 | Type::I16 | Type::I32, BinaryOp::Isub) => op::I32_SUB,
                    (Type::I8 | Type::I16 | Type::I32, BinaryOp::Imul) => op::I32_MUL,
                    (Type::I8 | Type::I16 | Type::I32, BinaryOp::Band) => op::I32_AND,
                    (Type::I8 | Type::I16 | Type::I32, BinaryOp::Bor) => op::I32_OR,
                    (Type::I8 | Type::I16 | Type::I32, BinaryOp::Bxor) => op::I32_XOR,
                    (Type::I64, BinaryOp::Iadd) => op::I64_ADD,
                    (Type::I64, BinaryOp::Isub) => op::I64_SUB,
                    (Type::I64, BinaryOp::Imul) => op::I64_MUL,
                    (Type::I64, BinaryOp::Band) => op::I64_AND,
                    (Type::I64, BinaryOp::Bor) => op::I64_OR,
                    (Type::I64, BinaryOp::Bxor) => op::I64_XOR,
                    _ => return Err(CodegenError::Invalid(format!("{bop:?} on {ty}"))),
                };
                self.emit_op(opc);
                self.emit_local_set(dst.lo);
            }
            BinaryOp::Sdiv | BinaryOp::Srem => match ty {
                Type::I8 | Type::I16 | Type::I32 => {
                    self.push_sext_i32(a);
                    self.push_sext_i32(b);
                    self.emit_op(if bop == BinaryOp::Sdiv { op::I32_DIV_S } else { op::I32_REM_S });
                    self.emit_local_set(dst.lo);
                }
                Type::I64 => {
                    self.emit_local_get(sa.lo);
                    self.emit_local_get(sb.lo);
                    self.emit_op(if bop == BinaryOp::Sdiv { op::I64_DIV_S } else { op::I64_REM_S });
                    self.emit_local_set(dst.lo);
                }
                _ => return Err(CodegenError::Invalid(format!("{bop:?} on {ty}"))),
            },
            BinaryOp::Udiv | BinaryOp::Urem => match ty {
                Type::I8 | Type::I16 | Type::I32 => {
                    self.push_zext_i32(a);
                    self.push_zext_i32(b);
                    self.emit_op(if bop == BinaryOp::Udiv { op::I32_DIV_U } else { op::I32_REM_U });
                    self.emit_local_set(dst.lo);
                }
                Type::I64 => {
                    self.emit_local_get(sa.lo);
                    self.emit_local_get(sb.lo);
                    self.emit_op(if bop == BinaryOp::Udiv { op::I64_DIV_U } else { op::I64_REM_U });
                    self.emit_local_set(dst.lo);
                }
                _ => return Err(CodegenError::Invalid(format!("{bop:?} on {ty}"))),
            },
            BinaryOp::Ishl => match ty {
                Type::I8 | Type::I16 => {
                    self.emit_local_get(sa.lo);
                    self.emit_local_get(sb.lo);
                    if !self.below(b, ty.bits()) {
                        self.emit_i32_const((ty.bits() - 1) as i32);
                        self.emit_op(op::I32_AND);
                    }
                    self.emit_op(op::I32_SHL);
                    self.emit_local_set(dst.lo);
                }
                Type::I32 => {
                    self.emit_local_get(sa.lo);
                    self.emit_local_get(sb.lo);
                    self.emit_op(op::I32_SHL);
                    self.emit_local_set(dst.lo);
                }
                Type::I64 => {
                    self.emit_local_get(sa.lo);
                    self.emit_local_get(sb.lo);
                    self.emit_op(op::I64_SHL);
                    self.emit_local_set(dst.lo);
                }
                _ => return Err(CodegenError::Invalid(format!("ishl on {ty}"))),
            },
            BinaryOp::Ushr => match ty {
                Type::I8 | Type::I16 => {
                    self.push_zext_i32(a);
                    self.emit_local_get(sb.lo);
                    if !self.below(b, ty.bits()) {
                        self.emit_i32_const((ty.bits() - 1) as i32);
                        self.emit_op(op::I32_AND);
                    }
                    self.emit_op(op::I32_SHR_U);
                    self.emit_local_set(dst.lo);
                }
                Type::I32 => {
                    self.emit_local_get(sa.lo);
                    self.emit_local_get(sb.lo);
                    self.emit_op(op::I32_SHR_U);
                    self.emit_local_set(dst.lo);
                }
                Type::I64 => {
                    self.emit_local_get(sa.lo);
                    self.emit_local_get(sb.lo);
                    self.emit_op(op::I64_SHR_U);
                    self.emit_local_set(dst.lo);
                }
                _ => return Err(CodegenError::Invalid(format!("ushr on {ty}"))),
            },
            BinaryOp::Sshr => match ty {
                Type::I8 | Type::I16 => {
                    self.push_sext_i32(a);
                    self.emit_local_get(sb.lo);
                    if !self.below(b, ty.bits()) {
                        self.emit_i32_const((ty.bits() - 1) as i32);
                        self.emit_op(op::I32_AND);
                    }
                    self.emit_op(op::I32_SHR_S);
                    self.emit_local_set(dst.lo);
                }
                Type::I32 => {
                    self.emit_local_get(sa.lo);
                    self.emit_local_get(sb.lo);
                    self.emit_op(op::I32_SHR_S);
                    self.emit_local_set(dst.lo);
                }
                Type::I64 => {
                    self.emit_local_get(sa.lo);
                    self.emit_local_get(sb.lo);
                    self.emit_op(op::I64_SHR_S);
                    self.emit_local_set(dst.lo);
                }
                _ => return Err(CodegenError::Invalid(format!("sshr on {ty}"))),
            },
            BinaryOp::Rotl | BinaryOp::Rotr => match ty {
                Type::I8 | Type::I16 => {
                    let bits = ty.bits() as i32;
                    let x = self.scratch_i32(0);
                    let s = self.scratch_i32(1);
                    self.push_zext_i32(a);
                    self.emit_local_set(x);
                    self.emit_local_get(sb.lo);
                    self.emit_i32_const(bits - 1);
                    self.emit_op(op::I32_AND);
                    self.emit_local_set(s);
                    let (op1, op2) = if bop == BinaryOp::Rotl {
                        (op::I32_SHL, op::I32_SHR_U)
                    } else {
                        (op::I32_SHR_U, op::I32_SHL)
                    };
                    self.emit_local_get(x);
                    self.emit_local_get(s);
                    self.emit_op(op1);
                    self.emit_local_get(x);
                    self.emit_i32_const(bits);
                    self.emit_local_get(s);
                    self.emit_op(op::I32_SUB);
                    self.emit_i32_const(bits - 1);
                    self.emit_op(op::I32_AND);
                    self.emit_op(op2);
                    self.emit_op(op::I32_OR);
                    // When s == 0, op2 shifts by 0 so (x | x) == x.
                    self.emit_local_set(dst.lo);
                }
                Type::I32 => {
                    self.emit_local_get(sa.lo);
                    self.emit_local_get(sb.lo);
                    self.emit_op(if bop == BinaryOp::Rotl { op::I32_ROTL } else { op::I32_ROTR });
                    self.emit_local_set(dst.lo);
                }
                Type::I64 => {
                    self.emit_local_get(sa.lo);
                    self.emit_local_get(sb.lo);
                    self.emit_op(if bop == BinaryOp::Rotl { op::I64_ROTL } else { op::I64_ROTR });
                    self.emit_local_set(dst.lo);
                }
                _ => return Err(CodegenError::Invalid(format!("{bop:?} on {ty}"))),
            },
            BinaryOp::Umulhi | BinaryOp::Smulhi => {
                let signed = bop == BinaryOp::Smulhi;
                match ty {
                    Type::I8 | Type::I16 => {
                        if signed {
                            self.push_sext_i32(a);
                            self.push_sext_i32(b);
                        } else {
                            self.push_zext_i32(a);
                            self.push_zext_i32(b);
                        }
                        self.emit_op(op::I32_MUL);
                        self.emit_i32_const(ty.bits() as i32);
                        self.emit_op(op::I32_SHR_U);
                        self.emit_local_set(dst.lo);
                    }
                    Type::I32 => {
                        self.emit_local_get(sa.lo);
                        self.emit_op(if signed { op::I64_EXTEND_I32_S } else { op::I64_EXTEND_I32_U });
                        self.emit_local_get(sb.lo);
                        self.emit_op(if signed { op::I64_EXTEND_I32_S } else { op::I64_EXTEND_I32_U });
                        self.emit_op(op::I64_MUL);
                        self.emit_i64_const(32);
                        self.emit_op(op::I64_SHR_U);
                        self.emit_op(op::I32_WRAP_I64);
                        self.emit_local_set(dst.lo);
                    }
                    Type::I64 => {
                        self.emit_mulhi64(sa.lo, sb.lo, dst.lo, signed);
                    }
                    _ => return Err(CodegenError::Invalid(format!("{bop:?} on {ty}"))),
                }
            }
            BinaryOp::Smin | BinaryOp::Smax | BinaryOp::Umin | BinaryOp::Umax => {
                let cc = match bop {
                    BinaryOp::Smin => IntCC::Slt,
                    BinaryOp::Smax => IntCC::Sgt,
                    BinaryOp::Umin => IntCC::Ult,
                    BinaryOp::Umax => IntCC::Ugt,
                    _ => unreachable!(),
                };
                self.emit_local_get(sa.lo);
                self.emit_local_get(sb.lo);
                self.push_icmp(cc, a, b)?;
                self.emit_op(op::SELECT);
                self.emit_local_set(dst.lo);
            }
            BinaryOp::Fadd | BinaryOp::Fsub | BinaryOp::Fmul | BinaryOp::Fdiv | BinaryOp::Fcopysign => {
                self.emit_local_get(sa.lo);
                self.emit_local_get(sb.lo);
                let opc = match (ty, bop) {
                    (Type::F32, BinaryOp::Fadd) => op::F32_ADD,
                    (Type::F32, BinaryOp::Fsub) => op::F32_SUB,
                    (Type::F32, BinaryOp::Fmul) => op::F32_MUL,
                    (Type::F32, BinaryOp::Fdiv) => op::F32_DIV,
                    (Type::F32, BinaryOp::Fcopysign) => op::F32_COPYSIGN,
                    (Type::F64, BinaryOp::Fadd) => op::F64_ADD,
                    (Type::F64, BinaryOp::Fsub) => op::F64_SUB,
                    (Type::F64, BinaryOp::Fmul) => op::F64_MUL,
                    (Type::F64, BinaryOp::Fdiv) => op::F64_DIV,
                    (Type::F64, BinaryOp::Fcopysign) => op::F64_COPYSIGN,
                    _ => return Err(CodegenError::Unsupported(format!("{bop:?} on {ty}"))),
                };
                self.emit_op(opc);
                self.emit_local_set(dst.lo);
            }
            BinaryOp::Fmin | BinaryOp::Fmax => {
                // IEEE minNum / maxNum (NaN-ignoring, matches Rust `f32::min` / `f64::max`):
                // select(a, select(b, wasm_min(a, b), a != a), b != b)
                let (ne_op, mm_op, sub_op) = match (ty, bop) {
                    (Type::F32, BinaryOp::Fmin) => (op::F32_NE, op::F32_MIN, op::F32_SUB),
                    (Type::F32, BinaryOp::Fmax) => (op::F32_NE, op::F32_MAX, op::F32_SUB),
                    (Type::F64, BinaryOp::Fmin) => (op::F64_NE, op::F64_MIN, op::F64_SUB),
                    (Type::F64, BinaryOp::Fmax) => (op::F64_NE, op::F64_MAX, op::F64_SUB),
                    _ => return Err(CodegenError::Unsupported(format!("{bop:?} on {ty}"))),
                };
                // The selects prefer the non-NaN operand and keep the first of
                // two NaNs as it was: subtracting zero quiets it, as the
                // reference (`float_minmax_bits`) does. Exact for every other
                // value, and keeps -0.
                self.emit_local_get(sa.lo);
                self.emit_local_get(sb.lo);
                self.emit_local_get(sa.lo);
                self.emit_local_get(sb.lo);
                self.emit_op(mm_op);
                self.emit_local_get(sa.lo);
                self.emit_local_get(sa.lo);
                self.emit_op(ne_op);
                self.emit_op(op::SELECT);
                self.emit_local_get(sb.lo);
                self.emit_local_get(sb.lo);
                self.emit_op(ne_op);
                self.emit_op(op::SELECT);
                if ty == Type::F32 {
                    self.emit_f32_const(0);
                } else {
                    self.emit_f64_const(0);
                }
                self.emit_op(sub_op);
                self.emit_local_set(dst.lo);
            }
            BinaryOp::Sqdmulh | BinaryOp::Sqrdmulh | BinaryOp::Swizzle => {
                return Err(CodegenError::Invalid(format!("vector-only op {bop:?} in scalar binary")));
            }
        }
        Ok(())
    }

    /// Computes high 64 bits of 64x64->128 product into `dst` via the
    /// object-local `__forge_umulhi64` helper (saving ~150 bytes per call site).
    fn emit_mulhi64(&mut self, a: u32, b: u32, dst: u32, signed: bool) {
        self.emit_local_get(a);
        self.emit_local_get(b);
        self.emit_op(op::CALL);
        let reloc_off = self.code.len() as u32;
        uleb32_padded5(&mut self.code, 0);
        self.relocs.push(Reloc {
            offset: reloc_off,
            kind: RelocKind::WasmFunctionIndexLeb,
            target: RelocTarget::WasmUmulhi64,
            addend: 0,
        });

        if signed {
            // smulhi = umulhi - ((a >>s 63) & b) - ((b >>s 63) & a)
            self.emit_local_get(a);
            self.emit_i64_const(63);
            self.emit_op(op::I64_SHR_S);
            self.emit_local_get(b);
            self.emit_op(op::I64_AND);
            self.emit_op(op::I64_SUB);

            self.emit_local_get(b);
            self.emit_i64_const(63);
            self.emit_op(op::I64_SHR_S);
            self.emit_local_get(a);
            self.emit_op(op::I64_AND);
            self.emit_op(op::I64_SUB);
        }
        self.emit_local_set(dst);
    }

    // ------------------------------------------------------------------ i128 binary ops

    fn emit_binary_i128(&mut self, bop: BinaryOp, a: Value, b: Value, res: Value) -> Result<(), CodegenError> {
        let sa = self.slot(a);
        let sb = self.slot(b);
        let dst = self.slot(res);

        match bop {
            BinaryOp::Iadd => {
                // r_lo = a.lo + b.lo; carry = (r_lo <u a.lo); r_hi = a.hi + b.hi + carry
                self.emit_local_get(sa.lo);
                self.emit_local_get(sb.lo);
                self.emit_op(op::I64_ADD);
                self.emit_local_tee(dst.lo);
                self.emit_local_get(sa.lo);
                self.emit_op(op::I64_LT_U);
                self.emit_op(op::I64_EXTEND_I32_U);
                self.emit_local_get(sa.hi);
                self.emit_local_get(sb.hi);
                self.emit_op(op::I64_ADD);
                self.emit_op(op::I64_ADD);
                self.emit_local_set(dst.hi);
            }
            BinaryOp::Isub => {
                // r_lo = a.lo - b.lo; borrow = (a.lo <u b.lo); r_hi = a.hi - b.hi - borrow
                self.emit_local_get(sa.lo);
                self.emit_local_get(sb.lo);
                self.emit_op(op::I64_SUB);
                self.emit_local_set(dst.lo);
                self.emit_local_get(sa.hi);
                self.emit_local_get(sb.hi);
                self.emit_op(op::I64_SUB);
                self.emit_local_get(sa.lo);
                self.emit_local_get(sb.lo);
                self.emit_op(op::I64_LT_U);
                self.emit_op(op::I64_EXTEND_I32_U);
                self.emit_op(op::I64_SUB);
                self.emit_local_set(dst.hi);
            }
            BinaryOp::Imul => {
                // r_lo = a.lo * b.lo; r_hi = umulhi64(a.lo, b.lo) + a.lo * b.hi + a.hi * b.lo
                let hi_part = self.scratch_i64(6);
                self.emit_mulhi64(sa.lo, sb.lo, hi_part, false);
                self.emit_local_get(sa.lo);
                self.emit_local_get(sb.lo);
                self.emit_op(op::I64_MUL);
                self.emit_local_set(dst.lo);

                self.emit_local_get(hi_part);
                self.emit_local_get(sa.lo);
                self.emit_local_get(sb.hi);
                self.emit_op(op::I64_MUL);
                self.emit_op(op::I64_ADD);
                self.emit_local_get(sa.hi);
                self.emit_local_get(sb.lo);
                self.emit_op(op::I64_MUL);
                self.emit_op(op::I64_ADD);
                self.emit_local_set(dst.hi);
            }
            BinaryOp::Umulhi | BinaryOp::Smulhi => {
                self.emit_mulhi128(sa, sb, dst, bop == BinaryOp::Smulhi);
            }
            BinaryOp::Sdiv => self.emit_libcall(LibCall::Divti3, &[a, b], res)?,
            BinaryOp::Udiv => self.emit_libcall(LibCall::Udivti3, &[a, b], res)?,
            BinaryOp::Srem => self.emit_libcall(LibCall::Modti3, &[a, b], res)?,
            BinaryOp::Urem => self.emit_libcall(LibCall::Umodti3, &[a, b], res)?,
            BinaryOp::Band | BinaryOp::Bor | BinaryOp::Bxor => {
                let opc = match bop {
                    BinaryOp::Band => op::I64_AND,
                    BinaryOp::Bor => op::I64_OR,
                    BinaryOp::Bxor => op::I64_XOR,
                    _ => unreachable!(),
                };
                self.emit_local_get(sa.lo);
                self.emit_local_get(sb.lo);
                self.emit_op(opc);
                self.emit_local_set(dst.lo);
                self.emit_local_get(sa.hi);
                self.emit_local_get(sb.hi);
                self.emit_op(opc);
                self.emit_local_set(dst.hi);
            }
            BinaryOp::Ishl => {
                if let Some(c) = self.func.iconst_value(self.func.resolve(b)) {
                    self.emit_i128_shl_const(sa, (c as u64 & 127) as u32, dst);
                } else {
                    self.emit_i128_shl(sa, sb.lo, dst);
                }
            }
            BinaryOp::Ushr => {
                if let Some(c) = self.func.iconst_value(self.func.resolve(b)) {
                    self.emit_i128_shr_const(sa, (c as u64 & 127) as u32, dst, false);
                } else {
                    self.emit_i128_shr(sa, sb.lo, dst, false);
                }
            }
            BinaryOp::Sshr => {
                if let Some(c) = self.func.iconst_value(self.func.resolve(b)) {
                    self.emit_i128_shr_const(sa, (c as u64 & 127) as u32, dst, true);
                } else {
                    self.emit_i128_shr(sa, sb.lo, dst, true);
                }
            }
            BinaryOp::Rotl | BinaryOp::Rotr => {
                let s = self.scratch_i64(7);
                let inv = self.scratch_i64(8);
                let t1 = LocalSlot { lo: self.scratch_i64(9), hi: self.scratch_i64(10) };
                let t2 = LocalSlot { lo: self.scratch_i64(11), hi: self.scratch_i64(6) };
                self.emit_local_get(sb.lo);
                self.emit_i64_const(127);
                self.emit_op(op::I64_AND);
                self.emit_local_tee(s);
                self.emit_op(op::I64_EQZ);
                self.emit_if();
                self.emit_local_get(sa.lo);
                self.emit_local_set(dst.lo);
                self.emit_local_get(sa.hi);
                self.emit_local_set(dst.hi);
                self.emit_else();
                self.emit_i64_const(128);
                self.emit_local_get(s);
                self.emit_op(op::I64_SUB);
                self.emit_local_set(inv);
                if bop == BinaryOp::Rotl {
                    self.emit_i128_shl(sa, s, t1);
                    self.emit_i128_shr(sa, inv, t2, false);
                } else {
                    self.emit_i128_shr(sa, s, t1, false);
                    self.emit_i128_shl(sa, inv, t2);
                }
                self.emit_local_get(t1.lo);
                self.emit_local_get(t2.lo);
                self.emit_op(op::I64_OR);
                self.emit_local_set(dst.lo);
                self.emit_local_get(t1.hi);
                self.emit_local_get(t2.hi);
                self.emit_op(op::I64_OR);
                self.emit_local_set(dst.hi);
                self.emit_end();
            }
            BinaryOp::Smin | BinaryOp::Smax | BinaryOp::Umin | BinaryOp::Umax => {
                let cc = match bop {
                    BinaryOp::Smin => IntCC::Slt,
                    BinaryOp::Smax => IntCC::Sgt,
                    BinaryOp::Umin => IntCC::Ult,
                    BinaryOp::Umax => IntCC::Ugt,
                    _ => unreachable!(),
                };
                let c = self.scratch_i32(0);
                self.push_icmp(cc, a, b)?;
                self.emit_local_set(c);
                self.emit_local_get(sa.lo);
                self.emit_local_get(sb.lo);
                self.emit_local_get(c);
                self.emit_op(op::SELECT);
                self.emit_local_set(dst.lo);
                self.emit_local_get(sa.hi);
                self.emit_local_get(sb.hi);
                self.emit_local_get(c);
                self.emit_op(op::SELECT);
                self.emit_local_set(dst.hi);
            }
            _ => return Err(CodegenError::Invalid(format!("{bop:?} on i128"))),
        }
        Ok(())
    }

    fn emit_i128_shl_const(&mut self, a: LocalSlot, k: u32, dst: LocalSlot) {
        if k == 0 {
            self.emit_local_get(a.lo);
            self.emit_local_set(dst.lo);
            self.emit_local_get(a.hi);
            self.emit_local_set(dst.hi);
        } else if k < 64 {
            self.emit_local_get(a.lo);
            self.emit_i64_const(i64::from(k));
            self.emit_op(op::I64_SHL);
            self.emit_local_set(dst.lo);
            self.emit_local_get(a.hi);
            self.emit_i64_const(i64::from(k));
            self.emit_op(op::I64_SHL);
            self.emit_local_get(a.lo);
            self.emit_i64_const(i64::from(64 - k));
            self.emit_op(op::I64_SHR_U);
            self.emit_op(op::I64_OR);
            self.emit_local_set(dst.hi);
        } else if k == 64 {
            self.emit_i64_const(0);
            self.emit_local_set(dst.lo);
            self.emit_local_get(a.lo);
            self.emit_local_set(dst.hi);
        } else {
            self.emit_i64_const(0);
            self.emit_local_set(dst.lo);
            self.emit_local_get(a.lo);
            self.emit_i64_const(i64::from(k - 64));
            self.emit_op(op::I64_SHL);
            self.emit_local_set(dst.hi);
        }
    }

    fn emit_i128_shr_const(&mut self, a: LocalSlot, k: u32, dst: LocalSlot, signed: bool) {
        let shr_hi = if signed { op::I64_SHR_S } else { op::I64_SHR_U };
        if k == 0 {
            self.emit_local_get(a.lo);
            self.emit_local_set(dst.lo);
            self.emit_local_get(a.hi);
            self.emit_local_set(dst.hi);
        } else if k < 64 {
            self.emit_local_get(a.lo);
            self.emit_i64_const(i64::from(k));
            self.emit_op(op::I64_SHR_U);
            self.emit_local_get(a.hi);
            self.emit_i64_const(i64::from(64 - k));
            self.emit_op(op::I64_SHL);
            self.emit_op(op::I64_OR);
            self.emit_local_set(dst.lo);
            self.emit_local_get(a.hi);
            self.emit_i64_const(i64::from(k));
            self.emit_op(shr_hi);
            self.emit_local_set(dst.hi);
        } else {
            self.emit_local_get(a.hi);
            if k > 64 {
                self.emit_i64_const(i64::from(k - 64));
                self.emit_op(shr_hi);
            }
            self.emit_local_set(dst.lo);
            if signed {
                self.emit_local_get(a.hi);
                self.emit_i64_const(63);
                self.emit_op(op::I64_SHR_S);
            } else {
                self.emit_i64_const(0);
            }
            self.emit_local_set(dst.hi);
        }
    }

    fn emit_i128_shl(&mut self, a: LocalSlot, shift_local: u32, dst: LocalSlot) {
        let s = self.scratch_i64(0);
        self.emit_local_get(shift_local);
        self.emit_i64_const(127);
        self.emit_op(op::I64_AND);
        self.emit_local_tee(s);
        self.emit_op(op::I64_EQZ);
        self.emit_if();
        self.emit_local_get(a.lo);
        self.emit_local_set(dst.lo);
        self.emit_local_get(a.hi);
        self.emit_local_set(dst.hi);
        self.emit_else();
        self.emit_local_get(s);
        self.emit_i64_const(64);
        self.emit_op(op::I64_LT_U);
        self.emit_if();
        // 1..63: lo = a.lo << s; hi = (a.hi << s) | (a.lo >>u (64 - s))
        self.emit_local_get(a.lo);
        self.emit_local_get(s);
        self.emit_op(op::I64_SHL);
        self.emit_local_set(dst.lo);
        self.emit_local_get(a.hi);
        self.emit_local_get(s);
        self.emit_op(op::I64_SHL);
        self.emit_local_get(a.lo);
        self.emit_i64_const(64);
        self.emit_local_get(s);
        self.emit_op(op::I64_SUB);
        self.emit_op(op::I64_SHR_U);
        self.emit_op(op::I64_OR);
        self.emit_local_set(dst.hi);
        self.emit_else();
        // 64..127: lo = 0; hi = a.lo << (s - 64)
        self.emit_i64_const(0);
        self.emit_local_set(dst.lo);
        self.emit_local_get(a.lo);
        self.emit_local_get(s);
        self.emit_i64_const(64);
        self.emit_op(op::I64_SUB);
        self.emit_op(op::I64_SHL);
        self.emit_local_set(dst.hi);
        self.emit_end();
        self.emit_end();
    }

    fn emit_i128_shr(&mut self, a: LocalSlot, shift_local: u32, dst: LocalSlot, signed: bool) {
        let s = self.scratch_i64(0);
        let shr_hi = if signed { op::I64_SHR_S } else { op::I64_SHR_U };
        self.emit_local_get(shift_local);
        self.emit_i64_const(127);
        self.emit_op(op::I64_AND);
        self.emit_local_tee(s);
        self.emit_op(op::I64_EQZ);
        self.emit_if();
        self.emit_local_get(a.lo);
        self.emit_local_set(dst.lo);
        self.emit_local_get(a.hi);
        self.emit_local_set(dst.hi);
        self.emit_else();
        self.emit_local_get(s);
        self.emit_i64_const(64);
        self.emit_op(op::I64_LT_U);
        self.emit_if();
        // 1..63: lo = (a.lo >>u s) | (a.hi << (64 - s)); hi = a.hi >> s
        self.emit_local_get(a.lo);
        self.emit_local_get(s);
        self.emit_op(op::I64_SHR_U);
        self.emit_local_get(a.hi);
        self.emit_i64_const(64);
        self.emit_local_get(s);
        self.emit_op(op::I64_SUB);
        self.emit_op(op::I64_SHL);
        self.emit_op(op::I64_OR);
        self.emit_local_set(dst.lo);
        self.emit_local_get(a.hi);
        self.emit_local_get(s);
        self.emit_op(shr_hi);
        self.emit_local_set(dst.hi);
        self.emit_else();
        // 64..127: lo = a.hi >> (s - 64); hi = signed ? (a.hi >>s 63) : 0
        self.emit_local_get(a.hi);
        self.emit_local_get(s);
        self.emit_i64_const(64);
        self.emit_op(op::I64_SUB);
        self.emit_op(shr_hi);
        self.emit_local_set(dst.lo);
        if signed {
            self.emit_local_get(a.hi);
            self.emit_i64_const(63);
            self.emit_op(op::I64_SHR_S);
        } else {
            self.emit_i64_const(0);
        }
        self.emit_local_set(dst.hi);
        self.emit_end();
        self.emit_end();
    }

    /// Computes high 128 bits of 128x128->256 product into `dst`.
    fn emit_mulhi128(&mut self, a: LocalSlot, b: LocalSlot, dst: LocalSlot, signed: bool) {
        // Scratch slots 6..=11 hold the partial sums/carries while 0..=5 are used by emit_mulhi64.
        let col1 = self.scratch_i64(6);
        let c1 = self.scratch_i64(7);
        let col2 = self.scratch_i64(8);
        let c2 = self.scratch_i64(9);
        let tmp = self.scratch_i64(10);
        let p3_hi = self.scratch_i64(11);

        // col1 = umulhi64(a.lo, b.lo)
        self.emit_mulhi64(a.lo, b.lo, col1, false);
        self.emit_i64_const(0);
        self.emit_local_set(c1);

        // add (a.lo * b.hi) into (col1, c1)
        self.emit_local_get(a.lo);
        self.emit_local_get(b.hi);
        self.emit_op(op::I64_MUL);
        self.emit_local_set(tmp);
        self.emit_local_get(col1);
        self.emit_local_get(tmp);
        self.emit_op(op::I64_ADD);
        self.emit_local_tee(col1);
        self.emit_local_get(tmp);
        self.emit_op(op::I64_LT_U);
        self.emit_op(op::I64_EXTEND_I32_U);
        self.emit_local_set(c1);

        // add (a.hi * b.lo) into (col1, c1)
        self.emit_local_get(a.hi);
        self.emit_local_get(b.lo);
        self.emit_op(op::I64_MUL);
        self.emit_local_set(tmp);
        self.emit_local_get(col1);
        self.emit_local_get(tmp);
        self.emit_op(op::I64_ADD);
        self.emit_local_tee(col1);
        self.emit_local_get(tmp);
        self.emit_op(op::I64_LT_U);
        self.emit_op(op::I64_EXTEND_I32_U);
        self.emit_local_get(c1);
        self.emit_op(op::I64_ADD);
        self.emit_local_set(c1);

        // col2 = umulhi64(a.lo, b.hi) + c1, track carry c2
        self.emit_mulhi64(a.lo, b.hi, col2, false);
        self.emit_local_get(col2);
        self.emit_local_get(c1);
        self.emit_op(op::I64_ADD);
        self.emit_local_tee(col2);
        self.emit_local_get(c1);
        self.emit_op(op::I64_LT_U);
        self.emit_op(op::I64_EXTEND_I32_U);
        self.emit_local_set(c2);

        // add umulhi64(a.hi, b.lo) into (col2, c2)
        self.emit_mulhi64(a.hi, b.lo, tmp, false);
        self.emit_local_get(col2);
        self.emit_local_get(tmp);
        self.emit_op(op::I64_ADD);
        self.emit_local_tee(col2);
        self.emit_local_get(tmp);
        self.emit_op(op::I64_LT_U);
        self.emit_op(op::I64_EXTEND_I32_U);
        self.emit_local_get(c2);
        self.emit_op(op::I64_ADD);
        self.emit_local_set(c2);

        // add (a.hi * b.hi) into (col2, c2)
        self.emit_local_get(a.hi);
        self.emit_local_get(b.hi);
        self.emit_op(op::I64_MUL);
        self.emit_local_set(tmp);
        self.emit_local_get(col2);
        self.emit_local_get(tmp);
        self.emit_op(op::I64_ADD);
        self.emit_local_tee(col2);
        self.emit_local_get(tmp);
        self.emit_op(op::I64_LT_U);
        self.emit_op(op::I64_EXTEND_I32_U);
        self.emit_local_get(c2);
        self.emit_op(op::I64_ADD);
        self.emit_local_set(c2);

        // col3 = umulhi64(a.hi, b.hi) + c2
        self.emit_mulhi64(a.hi, b.hi, p3_hi, false);
        self.emit_local_get(p3_hi);
        self.emit_local_get(c2);
        self.emit_op(op::I64_ADD);
        self.emit_local_set(p3_hi);

        if signed {
            // If a < 0: subtract b from (col2, p3_hi).
            self.emit_local_get(a.hi);
            self.emit_i64_const(0);
            self.emit_op(op::I64_LT_S);
            self.emit_if();
            // borrow = col2 <u b.lo
            self.emit_local_get(col2);
            self.emit_local_get(b.lo);
            self.emit_op(op::I64_LT_U);
            self.emit_op(op::I64_EXTEND_I32_U);
            self.emit_local_set(tmp);
            self.emit_local_get(col2);
            self.emit_local_get(b.lo);
            self.emit_op(op::I64_SUB);
            self.emit_local_set(col2);
            self.emit_local_get(p3_hi);
            self.emit_local_get(b.hi);
            self.emit_op(op::I64_SUB);
            self.emit_local_get(tmp);
            self.emit_op(op::I64_SUB);
            self.emit_local_set(p3_hi);
            self.emit_end();

            // If b < 0: subtract a from (col2, p3_hi).
            self.emit_local_get(b.hi);
            self.emit_i64_const(0);
            self.emit_op(op::I64_LT_S);
            self.emit_if();
            self.emit_local_get(col2);
            self.emit_local_get(a.lo);
            self.emit_op(op::I64_LT_U);
            self.emit_op(op::I64_EXTEND_I32_U);
            self.emit_local_set(tmp);
            self.emit_local_get(col2);
            self.emit_local_get(a.lo);
            self.emit_op(op::I64_SUB);
            self.emit_local_set(col2);
            self.emit_local_get(p3_hi);
            self.emit_local_get(a.hi);
            self.emit_op(op::I64_SUB);
            self.emit_local_get(tmp);
            self.emit_op(op::I64_SUB);
            self.emit_local_set(p3_hi);
            self.emit_end();
        }

        self.emit_local_get(col2);
        self.emit_local_set(dst.lo);
        self.emit_local_get(p3_hi);
        self.emit_local_set(dst.hi);
    }

    // ------------------------------------------------------------------ overflow ops

    fn emit_overflow(
        &mut self,
        oop: OverflowOp,
        a: Value,
        b: Value,
        val_res: Value,
        ovf_res: Value,
    ) -> Result<(), CodegenError> {
        let ty = self.val_ty(val_res);
        let sa = self.slot(a);
        let sb = self.slot(b);
        let dv = self.slot(val_res);
        let dovf = self.slot(ovf_res);

        match (oop, ty) {
            (OverflowOp::Uadd, Type::I8 | Type::I16) => {
                let mask = ty.mask() as i32;
                self.push_zext_i32(a);
                self.push_zext_i32(b);
                self.emit_op(op::I32_ADD);
                self.emit_local_tee(dv.lo);
                self.emit_i32_const(mask);
                self.emit_op(op::I32_GT_U);
                self.emit_local_set(dovf.lo);
            }
            (OverflowOp::Uadd, Type::I32) => {
                self.emit_local_get(sa.lo);
                self.emit_local_get(sb.lo);
                self.emit_op(op::I32_ADD);
                self.emit_local_tee(dv.lo);
                self.emit_local_get(sa.lo);
                self.emit_op(op::I32_LT_U);
                self.emit_local_set(dovf.lo);
            }
            (OverflowOp::Uadd, Type::I64) => {
                self.emit_local_get(sa.lo);
                self.emit_local_get(sb.lo);
                self.emit_op(op::I64_ADD);
                self.emit_local_tee(dv.lo);
                self.emit_local_get(sa.lo);
                self.emit_op(op::I64_LT_U);
                self.emit_local_set(dovf.lo);
            }
            (OverflowOp::Uadd, Type::I128) => {
                let c0 = self.scratch_i64(0);
                let t = self.scratch_i64(1);
                // r_lo = a.lo + b.lo; c0 = (r_lo <u a.lo)
                self.emit_local_get(sa.lo);
                self.emit_local_get(sb.lo);
                self.emit_op(op::I64_ADD);
                self.emit_local_tee(dv.lo);
                self.emit_local_get(sa.lo);
                self.emit_op(op::I64_LT_U);
                self.emit_op(op::I64_EXTEND_I32_U);
                self.emit_local_set(c0);
                // t = a.hi + b.hi; c1 = (t <u a.hi)
                self.emit_local_get(sa.hi);
                self.emit_local_get(sb.hi);
                self.emit_op(op::I64_ADD);
                self.emit_local_tee(t);
                self.emit_local_get(sa.hi);
                self.emit_op(op::I64_LT_U);
                // r_hi = t + c0; c2 = (r_hi <u t)
                self.emit_local_get(t);
                self.emit_local_get(c0);
                self.emit_op(op::I64_ADD);
                self.emit_local_tee(dv.hi);
                self.emit_local_get(t);
                self.emit_op(op::I64_LT_U);
                self.emit_op(op::I32_OR);
                self.emit_local_set(dovf.lo);
            }
            (OverflowOp::Usub, Type::I8 | Type::I16) => {
                let ax = self.scratch_i32(0);
                let bx = self.scratch_i32(1);
                self.push_zext_i32(a);
                self.emit_local_set(ax);
                self.push_zext_i32(b);
                self.emit_local_set(bx);
                self.emit_local_get(ax);
                self.emit_local_get(bx);
                self.emit_op(op::I32_SUB);
                self.emit_local_set(dv.lo);
                self.emit_local_get(ax);
                self.emit_local_get(bx);
                self.emit_op(op::I32_LT_U);
                self.emit_local_set(dovf.lo);
            }
            (OverflowOp::Usub, Type::I32) => {
                self.emit_local_get(sa.lo);
                self.emit_local_get(sb.lo);
                self.emit_op(op::I32_SUB);
                self.emit_local_set(dv.lo);
                self.emit_local_get(sa.lo);
                self.emit_local_get(sb.lo);
                self.emit_op(op::I32_LT_U);
                self.emit_local_set(dovf.lo);
            }
            (OverflowOp::Usub, Type::I64) => {
                self.emit_local_get(sa.lo);
                self.emit_local_get(sb.lo);
                self.emit_op(op::I64_SUB);
                self.emit_local_set(dv.lo);
                self.emit_local_get(sa.lo);
                self.emit_local_get(sb.lo);
                self.emit_op(op::I64_LT_U);
                self.emit_local_set(dovf.lo);
            }
            (OverflowOp::Usub, Type::I128) => {
                let b0 = self.scratch_i32(0);
                self.emit_local_get(sa.lo);
                self.emit_local_get(sb.lo);
                self.emit_op(op::I64_SUB);
                self.emit_local_set(dv.lo);
                self.emit_local_get(sa.lo);
                self.emit_local_get(sb.lo);
                self.emit_op(op::I64_LT_U);
                self.emit_local_set(b0);
                self.emit_local_get(sa.hi);
                self.emit_local_get(sb.hi);
                self.emit_op(op::I64_SUB);
                self.emit_local_get(b0);
                self.emit_op(op::I64_EXTEND_I32_U);
                self.emit_op(op::I64_SUB);
                self.emit_local_set(dv.hi);
                // ovf = (a.hi <u b.hi) | ((a.hi == b.hi) & b0)
                self.emit_local_get(sa.hi);
                self.emit_local_get(sb.hi);
                self.emit_op(op::I64_LT_U);
                self.emit_local_get(sa.hi);
                self.emit_local_get(sb.hi);
                self.emit_op(op::I64_EQ);
                self.emit_local_get(b0);
                self.emit_op(op::I32_AND);
                self.emit_op(op::I32_OR);
                self.emit_local_set(dovf.lo);
            }
            (OverflowOp::Sadd, Type::I8 | Type::I16) => {
                let sum = self.scratch_i32(0);
                self.push_sext_i32(a);
                self.push_sext_i32(b);
                self.emit_op(op::I32_ADD);
                self.emit_local_tee(sum);
                self.emit_local_set(dv.lo);
                self.emit_local_get(sum);
                self.emit_op(if ty == Type::I8 { op::I32_EXTEND8_S } else { op::I32_EXTEND16_S });
                self.emit_local_get(sum);
                self.emit_op(op::I32_NE);
                self.emit_local_set(dovf.lo);
            }
            (OverflowOp::Sadd, Type::I32) => {
                // r = a + b; ovf = ((r ^ a) & (r ^ b)) <s 0
                self.emit_local_get(sa.lo);
                self.emit_local_get(sb.lo);
                self.emit_op(op::I32_ADD);
                self.emit_local_set(dv.lo);
                self.emit_local_get(dv.lo);
                self.emit_local_get(sa.lo);
                self.emit_op(op::I32_XOR);
                self.emit_local_get(dv.lo);
                self.emit_local_get(sb.lo);
                self.emit_op(op::I32_XOR);
                self.emit_op(op::I32_AND);
                self.emit_i32_const(0);
                self.emit_op(op::I32_LT_S);
                self.emit_local_set(dovf.lo);
            }
            (OverflowOp::Sadd, Type::I64) => {
                self.emit_local_get(sa.lo);
                self.emit_local_get(sb.lo);
                self.emit_op(op::I64_ADD);
                self.emit_local_set(dv.lo);
                self.emit_local_get(dv.lo);
                self.emit_local_get(sa.lo);
                self.emit_op(op::I64_XOR);
                self.emit_local_get(dv.lo);
                self.emit_local_get(sb.lo);
                self.emit_op(op::I64_XOR);
                self.emit_op(op::I64_AND);
                self.emit_i64_const(0);
                self.emit_op(op::I64_LT_S);
                self.emit_local_set(dovf.lo);
            }
            (OverflowOp::Sadd, Type::I128) => {
                self.emit_binary_i128(BinaryOp::Iadd, a, b, val_res)?;
                self.emit_local_get(dv.hi);
                self.emit_local_get(sa.hi);
                self.emit_op(op::I64_XOR);
                self.emit_local_get(dv.hi);
                self.emit_local_get(sb.hi);
                self.emit_op(op::I64_XOR);
                self.emit_op(op::I64_AND);
                self.emit_i64_const(0);
                self.emit_op(op::I64_LT_S);
                self.emit_local_set(dovf.lo);
            }
            (OverflowOp::Ssub, Type::I8 | Type::I16) => {
                let diff = self.scratch_i32(0);
                self.push_sext_i32(a);
                self.push_sext_i32(b);
                self.emit_op(op::I32_SUB);
                self.emit_local_tee(diff);
                self.emit_local_set(dv.lo);
                self.emit_local_get(diff);
                self.emit_op(if ty == Type::I8 { op::I32_EXTEND8_S } else { op::I32_EXTEND16_S });
                self.emit_local_get(diff);
                self.emit_op(op::I32_NE);
                self.emit_local_set(dovf.lo);
            }
            (OverflowOp::Ssub, Type::I32) => {
                // r = a - b; ovf = ((a ^ b) & (a ^ r)) <s 0
                self.emit_local_get(sa.lo);
                self.emit_local_get(sb.lo);
                self.emit_op(op::I32_SUB);
                self.emit_local_set(dv.lo);
                self.emit_local_get(sa.lo);
                self.emit_local_get(sb.lo);
                self.emit_op(op::I32_XOR);
                self.emit_local_get(sa.lo);
                self.emit_local_get(dv.lo);
                self.emit_op(op::I32_XOR);
                self.emit_op(op::I32_AND);
                self.emit_i32_const(0);
                self.emit_op(op::I32_LT_S);
                self.emit_local_set(dovf.lo);
            }
            (OverflowOp::Ssub, Type::I64) => {
                self.emit_local_get(sa.lo);
                self.emit_local_get(sb.lo);
                self.emit_op(op::I64_SUB);
                self.emit_local_set(dv.lo);
                self.emit_local_get(sa.lo);
                self.emit_local_get(sb.lo);
                self.emit_op(op::I64_XOR);
                self.emit_local_get(sa.lo);
                self.emit_local_get(dv.lo);
                self.emit_op(op::I64_XOR);
                self.emit_op(op::I64_AND);
                self.emit_i64_const(0);
                self.emit_op(op::I64_LT_S);
                self.emit_local_set(dovf.lo);
            }
            (OverflowOp::Ssub, Type::I128) => {
                self.emit_binary_i128(BinaryOp::Isub, a, b, val_res)?;
                self.emit_local_get(sa.hi);
                self.emit_local_get(sb.hi);
                self.emit_op(op::I64_XOR);
                self.emit_local_get(sa.hi);
                self.emit_local_get(dv.hi);
                self.emit_op(op::I64_XOR);
                self.emit_op(op::I64_AND);
                self.emit_i64_const(0);
                self.emit_op(op::I64_LT_S);
                self.emit_local_set(dovf.lo);
            }
            (OverflowOp::Umul, Type::I8 | Type::I16) => {
                let mask = ty.mask() as i32;
                self.push_zext_i32(a);
                self.push_zext_i32(b);
                self.emit_op(op::I32_MUL);
                self.emit_local_tee(dv.lo);
                self.emit_i32_const(mask);
                self.emit_op(op::I32_GT_U);
                self.emit_local_set(dovf.lo);
            }
            (OverflowOp::Umul, Type::I32) => {
                let prod = self.scratch_i64(0);
                self.emit_local_get(sa.lo);
                self.emit_op(op::I64_EXTEND_I32_U);
                self.emit_local_get(sb.lo);
                self.emit_op(op::I64_EXTEND_I32_U);
                self.emit_op(op::I64_MUL);
                self.emit_local_tee(prod);
                self.emit_op(op::I32_WRAP_I64);
                self.emit_local_set(dv.lo);
                self.emit_local_get(prod);
                self.emit_i64_const(32);
                self.emit_op(op::I64_SHR_U);
                self.emit_i64_const(0);
                self.emit_op(op::I64_NE);
                self.emit_local_set(dovf.lo);
            }
            (OverflowOp::Umul, Type::I64) => {
                let hi = self.scratch_i64(6);
                self.emit_mulhi64(sa.lo, sb.lo, hi, false);
                self.emit_local_get(sa.lo);
                self.emit_local_get(sb.lo);
                self.emit_op(op::I64_MUL);
                self.emit_local_set(dv.lo);
                self.emit_local_get(hi);
                self.emit_i64_const(0);
                self.emit_op(op::I64_NE);
                self.emit_local_set(dovf.lo);
            }
            (OverflowOp::Umul, Type::I128) => {
                let hi_lo = self.alloc_local(ValType::I64);
                let hi_hi = self.alloc_local(ValType::I64);
                self.emit_mulhi128(sa, sb, LocalSlot { lo: hi_lo, hi: hi_hi }, false);
                self.emit_binary_i128(BinaryOp::Imul, a, b, val_res)?;
                self.emit_local_get(hi_lo);
                self.emit_local_get(hi_hi);
                self.emit_op(op::I64_OR);
                self.emit_i64_const(0);
                self.emit_op(op::I64_NE);
                self.emit_local_set(dovf.lo);
            }
            (OverflowOp::Smul, Type::I8 | Type::I16) => {
                let prod = self.scratch_i32(0);
                self.push_sext_i32(a);
                self.push_sext_i32(b);
                self.emit_op(op::I32_MUL);
                self.emit_local_tee(prod);
                self.emit_local_set(dv.lo);
                self.emit_local_get(prod);
                self.emit_op(if ty == Type::I8 { op::I32_EXTEND8_S } else { op::I32_EXTEND16_S });
                self.emit_local_get(prod);
                self.emit_op(op::I32_NE);
                self.emit_local_set(dovf.lo);
            }
            (OverflowOp::Smul, Type::I32) => {
                let prod = self.scratch_i64(0);
                self.emit_local_get(sa.lo);
                self.emit_op(op::I64_EXTEND_I32_S);
                self.emit_local_get(sb.lo);
                self.emit_op(op::I64_EXTEND_I32_S);
                self.emit_op(op::I64_MUL);
                self.emit_local_tee(prod);
                self.emit_op(op::I32_WRAP_I64);
                self.emit_local_tee(dv.lo);
                self.emit_op(op::I64_EXTEND_I32_S);
                self.emit_local_get(prod);
                self.emit_op(op::I64_NE);
                self.emit_local_set(dovf.lo);
            }
            (OverflowOp::Smul, Type::I64) => {
                let hi = self.scratch_i64(6);
                self.emit_mulhi64(sa.lo, sb.lo, hi, true);
                self.emit_local_get(sa.lo);
                self.emit_local_get(sb.lo);
                self.emit_op(op::I64_MUL);
                self.emit_local_tee(dv.lo);
                self.emit_i64_const(63);
                self.emit_op(op::I64_SHR_S);
                self.emit_local_get(hi);
                self.emit_op(op::I64_NE);
                self.emit_local_set(dovf.lo);
            }
            (OverflowOp::Smul, Type::I128) => {
                let hi_lo = self.alloc_local(ValType::I64);
                let hi_hi = self.alloc_local(ValType::I64);
                let sign = self.scratch_i64(0);
                self.emit_mulhi128(sa, sb, LocalSlot { lo: hi_lo, hi: hi_hi }, true);
                self.emit_binary_i128(BinaryOp::Imul, a, b, val_res)?;
                self.emit_local_get(dv.hi);
                self.emit_i64_const(63);
                self.emit_op(op::I64_SHR_S);
                self.emit_local_tee(sign);
                self.emit_local_get(hi_lo);
                self.emit_op(op::I64_NE);
                self.emit_local_get(sign);
                self.emit_local_get(hi_hi);
                self.emit_op(op::I64_NE);
                self.emit_op(op::I32_OR);
                self.emit_local_set(dovf.lo);
            }
            _ => return Err(CodegenError::Invalid(format!("overflow {oop:?} on {ty}"))),
        }
        Ok(())
    }

    // ------------------------------------------------------------------ comparisons

    fn emit_icmp(&mut self, cc: IntCC, a: Value, b: Value, res: Value) -> Result<(), CodegenError> {
        let dst = self.slot(res);
        self.push_icmp(cc, a, b)?;
        self.emit_local_set(dst.lo);
        Ok(())
    }

    fn push_icmp(&mut self, cc: IntCC, a: Value, b: Value) -> Result<(), CodegenError> {
        let ty = self.val_ty(a);
        // `vreduce_{umin,umax}(v) ==/!= 0`: native SIMD128 `all_true` / `v128.any_true` (Lean W29 T13).
        if matches!(cc, IntCC::Eq | IntCC::Ne) && matches!(ty, Type::I8 | Type::I16 | Type::I32 | Type::I64) {
            let zero = |v: Value| self.func.iconst_value(self.func.resolve(v)).is_some_and(|c| c as u64 & ty.mask() == 0);
            let x = if zero(b) { Some(a) } else if zero(a) { Some(b) } else { None };
            if let Some(x) = x
                && let Some((vop, shape, arg)) = self.pending_vreduce_zero(x)
            {
                self.push_vreduce_truth_i32(x, vop, shape, arg, cc == IntCC::Eq);
                return Ok(());
            }
        }
        // `x == 0`: `eqz`.
        if cc == IntCC::Eq && matches!(ty, Type::I8 | Type::I16 | Type::I32 | Type::I64) {
            let zero = |v: Value| self.func.iconst_value(self.func.resolve(v)).is_some_and(|c| c as u64 & ty.mask() == 0);
            let x = if zero(b) { Some(a) } else if zero(a) { Some(b) } else { None };
            if let Some(x) = x {
                if ty == Type::I64 {
                    self.emit_local_get(self.slot(x).lo);
                    self.emit_eqz(op::I64_EQZ);
                } else {
                    self.push_zext_i32(x);
                    self.emit_eqz(op::I32_EQZ);
                }
                return Ok(());
            }
        }
        let flip_cc = |cc: IntCC| match cc {
            IntCC::Eq => IntCC::Eq,
            IntCC::Ne => IntCC::Ne,
            IntCC::Slt => IntCC::Sgt,
            IntCC::Sle => IntCC::Sge,
            IntCC::Sgt => IntCC::Slt,
            IntCC::Sge => IntCC::Sle,
            IntCC::Ult => IntCC::Ugt,
            IntCC::Ule => IntCC::Uge,
            IntCC::Ugt => IntCC::Ult,
            IntCC::Uge => IntCC::Ule,
        };
        let sa = self.slot(a);
        let sb = self.slot(b);
        let can_swap = sa.lo != sb.lo
            && self.last_set.0 == self.code.len()
            && self.leftmost_local(b, 0) == Some(self.last_set.1)
            && self.leftmost_local(a, 0) != Some(self.last_set.1)
            && self.is_pure_nonload_val(a, 0)
            && self.is_pure_nonload_val(b, 0);
        match ty {
            Type::I8 | Type::I16 | Type::I32 => {
                let swap = can_swap && (ty == Type::I32 || (!cc.is_signed() && self.is_zero_extended(b)));
                let (a, b, cc) = if swap { (b, a, flip_cc(cc)) } else { (a, b, cc) };
                if cc.is_signed() {
                    self.push_sext_i32_once(a);
                    self.push_sext_i32_once(b);
                } else {
                    self.push_zext_i32(a);
                    self.push_zext_i32(b);
                }
                let opc = match cc {
                    IntCC::Eq => op::I32_EQ,
                    IntCC::Ne => op::I32_NE,
                    IntCC::Slt => op::I32_LT_S,
                    IntCC::Sle => op::I32_LE_S,
                    IntCC::Sgt => op::I32_GT_S,
                    IntCC::Sge => op::I32_GE_S,
                    IntCC::Ult => op::I32_LT_U,
                    IntCC::Ule => op::I32_LE_U,
                    IntCC::Ugt => op::I32_GT_U,
                    IntCC::Uge => op::I32_GE_U,
                };
                self.brif_cmps.push(self.code.len() as u32);
                self.emit_op(opc);
            }
            Type::I64 => {
                let (sa, sb, cc) = if can_swap { (sb, sa, flip_cc(cc)) } else { (sa, sb, cc) };
                self.emit_local_get(sa.lo);
                self.emit_local_get(sb.lo);
                let opc = match cc {
                    IntCC::Eq => op::I64_EQ,
                    IntCC::Ne => op::I64_NE,
                    IntCC::Slt => op::I64_LT_S,
                    IntCC::Sle => op::I64_LE_S,
                    IntCC::Sgt => op::I64_GT_S,
                    IntCC::Sge => op::I64_GE_S,
                    IntCC::Ult => op::I64_LT_U,
                    IntCC::Ule => op::I64_LE_U,
                    IntCC::Ugt => op::I64_GT_U,
                    IntCC::Uge => op::I64_GE_U,
                };
                self.brif_cmps.push(self.code.len() as u32);
                self.emit_op(opc);
            }
            Type::I128 => match cc {
                IntCC::Eq => {
                    self.emit_local_get(sa.lo);
                    self.emit_local_get(sb.lo);
                    self.emit_op(op::I64_EQ);
                    self.emit_local_get(sa.hi);
                    self.emit_local_get(sb.hi);
                    self.emit_op(op::I64_EQ);
                    self.emit_op(op::I32_AND);
                }
                IntCC::Ne => {
                    self.emit_local_get(sa.lo);
                    self.emit_local_get(sb.lo);
                    self.emit_op(op::I64_NE);
                    self.emit_local_get(sa.hi);
                    self.emit_local_get(sb.hi);
                    self.emit_op(op::I64_NE);
                    self.emit_op(op::I32_OR);
                }
                _ => {
                    let (hi_op, lo_op) = match cc {
                        IntCC::Slt => (op::I64_LT_S, op::I64_LT_U),
                        IntCC::Sle => (op::I64_LT_S, op::I64_LE_U),
                        IntCC::Sgt => (op::I64_GT_S, op::I64_GT_U),
                        IntCC::Sge => (op::I64_GT_S, op::I64_GE_U),
                        IntCC::Ult => (op::I64_LT_U, op::I64_LT_U),
                        IntCC::Ule => (op::I64_LT_U, op::I64_LE_U),
                        IntCC::Ugt => (op::I64_GT_U, op::I64_GT_U),
                        IntCC::Uge => (op::I64_GT_U, op::I64_GE_U),
                        IntCC::Eq | IntCC::Ne => unreachable!(),
                    };
                    // select(lo_cmp(a.lo, b.lo), hi_cmp(a.hi, b.hi), a.hi == b.hi)
                    self.emit_local_get(sa.lo);
                    self.emit_local_get(sb.lo);
                    self.emit_op(lo_op);
                    self.emit_local_get(sa.hi);
                    self.emit_local_get(sb.hi);
                    self.emit_op(hi_op);
                    self.emit_local_get(sa.hi);
                    self.emit_local_get(sb.hi);
                    self.emit_op(op::I64_EQ);
                    self.emit_op(op::SELECT);
                }
            },
            _ => return Err(CodegenError::Invalid(format!("icmp on {ty}"))),
        }
        Ok(())
    }

    fn emit_fcmp(&mut self, cc: FloatCC, a: Value, b: Value, res: Value) -> Result<(), CodegenError> {
        let ty = self.val_ty(a);
        if !matches!(ty, Type::F32 | Type::F64) {
            return Err(CodegenError::Unsupported(format!("fcmp {cc:?} on {ty}")));
        }
        let sa = self.slot(a);
        let sb = self.slot(b);
        let dst = self.slot(res);
        match cc {
            FloatCC::Ord => {
                let eq = if ty == Type::F32 { op::F32_EQ } else { op::F64_EQ };
                self.emit_local_get(sa.lo);
                self.emit_local_get(sa.lo);
                self.emit_op(eq);
                self.emit_local_get(sb.lo);
                self.emit_local_get(sb.lo);
                self.emit_op(eq);
                self.emit_op(op::I32_AND);
            }
            FloatCC::Uno => {
                let ne = if ty == Type::F32 { op::F32_NE } else { op::F64_NE };
                self.emit_local_get(sa.lo);
                self.emit_local_get(sa.lo);
                self.emit_op(ne);
                self.emit_local_get(sb.lo);
                self.emit_local_get(sb.lo);
                self.emit_op(ne);
                self.emit_op(op::I32_OR);
            }
            _ => {
                self.emit_local_get(sa.lo);
                self.emit_local_get(sb.lo);
                let opc = match (ty, cc) {
                    (Type::F32, FloatCC::Eq) => op::F32_EQ,
                    (Type::F32, FloatCC::Ne) => op::F32_NE,
                    (Type::F32, FloatCC::Lt) => op::F32_LT,
                    (Type::F32, FloatCC::Le) => op::F32_LE,
                    (Type::F32, FloatCC::Gt) => op::F32_GT,
                    (Type::F32, FloatCC::Ge) => op::F32_GE,
                    (Type::F64, FloatCC::Eq) => op::F64_EQ,
                    (Type::F64, FloatCC::Ne) => op::F64_NE,
                    (Type::F64, FloatCC::Lt) => op::F64_LT,
                    (Type::F64, FloatCC::Le) => op::F64_LE,
                    (Type::F64, FloatCC::Gt) => op::F64_GT,
                    (Type::F64, FloatCC::Ge) => op::F64_GE,
                    _ => return Err(CodegenError::Unsupported(format!("fcmp {cc:?} on {ty}"))),
                };
                self.emit_op(opc);
            }
        }
        self.emit_local_set(dst.lo);
        Ok(())
    }

    // ------------------------------------------------------------------ atomics (shared memory: the `atomics` feature)

    /// Which instruction of a family of the threads proposal accesses a
    /// `ty`, as its distance from the family's `i32` one (the families are
    /// all laid out alike: `i32`, `i64`, `i32` 8-bit, `i32` 16-bit, then
    /// the narrow `i64` ones, which Forge does not use), and the log2 of
    /// the size of the access.
    ///
    /// That size is the alignment of the memarg: unlike a plain access, an
    /// atomic one only validates with its natural alignment, and traps on
    /// an address that is not a multiple of it.
    fn atomic_form(ty: Type) -> Result<(u32, u32), CodegenError> {
        match ty {
            Type::I32 => Ok((0, 2)),
            Type::I64 => Ok((1, 3)),
            Type::I8 => Ok((2, 0)),
            Type::I16 => Ok((3, 1)),
            _ => Err(CodegenError::Unsupported(format!(
                "atomic access of {ty} on wasm32 with `atomics`: only integers of at most 64 bits (`max-atomic-width` is 64)"
            ))),
        }
    }

    /// The instruction `form` ([`Self::atomic_form`]) of the family that
    /// starts at `family`, at `offset` from the address on the stack.
    fn emit_atomic_access(&mut self, family: u32, form: (u32, u32), offset: u32) {
        self.emit_fe(family + form.0);
        self.emit_memarg(form.1, offset);
    }

    /// Emits now the deferred instruction whose result `v` is, if it still
    /// waits for its first read: a lowering that reads `v` inside a `loop`
    /// must not compute it once per iteration.
    fn force_pending(&mut self, v: Value) {
        let local = self.slot(v).lo;
        if let Some(&LocalSrc::Pending(inst)) = self.local_src.get(local as usize) {
            self.local_src[local as usize] = LocalSrc::Local;
            if let Err(e) = self.emit_inst(inst) {
                self.deferred_err.get_or_insert(e);
            }
        }
    }

    /// `atomic_rmw` on a memory that may be shared.
    ///
    /// Exchange, add, sub, and, or and xor are one instruction. Nand and
    /// the four min/max have none: as LLVM does, load the value, then
    /// compare-exchange it with the new one until no other thread changed
    /// it in between.
    fn emit_shared_atomic_rmw(
        &mut self,
        rmw_op: AtomicRmwOp,
        ty: Type,
        addr: Value,
        value: Value,
        res: Value,
    ) -> Result<(), CodegenError> {
        let form = Self::atomic_form(ty)?;
        let old = self.slot(res).lo;
        let family = match rmw_op {
            AtomicRmwOp::Xchg => Some(op::FE_I32_ATOMIC_RMW_XCHG),
            AtomicRmwOp::Add => Some(op::FE_I32_ATOMIC_RMW_ADD),
            AtomicRmwOp::Sub => Some(op::FE_I32_ATOMIC_RMW_SUB),
            AtomicRmwOp::And => Some(op::FE_I32_ATOMIC_RMW_AND),
            AtomicRmwOp::Or => Some(op::FE_I32_ATOMIC_RMW_OR),
            AtomicRmwOp::Xor => Some(op::FE_I32_ATOMIC_RMW_XOR),
            AtomicRmwOp::Nand | AtomicRmwOp::Smin | AtomicRmwOp::Smax | AtomicRmwOp::Umin | AtomicRmwOp::Umax => None,
        };
        if let Some(family) = family {
            let off = self.push_mem_base(addr, 0, ty.bytes(), MemFlags::ALIGNED);
            self.emit_local_get(self.slot(value).lo);
            self.emit_atomic_access(family, form, off);
            self.emit_local_set(old);
            return Ok(());
        }

        // old = load
        // loop {
        //     seen = cmpxchg(expected: old, replacement: f(old, value))
        //     changed = seen != old
        //     old = seen
        //     br_if 0 (changed)
        // }
        // `old` is the result: what the memory held when the exchange
        // succeeded. It is zero-extended (a narrow load and a narrow
        // `cmpxchg` both are), so comparing it with `seen` is exact; the
        // narrow `cmpxchg` wraps its other two operands.
        let wide = ty == Type::I64;
        let val = self.slot(value).lo;
        self.force_pending(value);
        let base = self.alloc_local(ValType::I32);
        let seen = self.alloc_local(if wide { ValType::I64 } else { ValType::I32 });
        let off = self.push_mem_base(addr, 0, ty.bytes(), MemFlags::ALIGNED);
        self.emit_local_tee(base);
        self.emit_atomic_access(op::FE_I32_ATOMIC_LOAD, form, off);
        self.emit_local_set(old);
        self.emit_loop(Label::AnonLoop);
        self.emit_local_get(base);
        self.emit_local_get(old);
        self.emit_local_get(old);
        self.emit_local_get(val);
        match rmw_op {
            AtomicRmwOp::Nand => {
                if wide {
                    self.emit_op(op::I64_AND);
                    self.emit_i64_const(-1);
                    self.emit_op(op::I64_XOR);
                } else {
                    self.emit_op(op::I32_AND);
                    self.emit_i32_const(-1);
                    self.emit_op(op::I32_XOR);
                }
            }
            _ => {
                // `select` keeps `old` where it already is the minimum
                // (maximum) of the two.
                let cc = match rmw_op {
                    AtomicRmwOp::Smin => IntCC::Slt,
                    AtomicRmwOp::Smax => IntCC::Sgt,
                    AtomicRmwOp::Umin => IntCC::Ult,
                    _ => IntCC::Ugt,
                };
                self.push_icmp(cc, res, value)?;
                self.emit_op(op::SELECT);
            }
        }
        self.emit_atomic_access(op::FE_I32_ATOMIC_RMW_CMPXCHG, form, off);
        self.emit_local_tee(seen);
        self.emit_local_get(old);
        self.emit_op(if wide { op::I64_NE } else { op::I32_NE });
        self.emit_local_get(seen);
        self.emit_local_set(old);
        self.emit_br_if(0);
        self.emit_end();
        Ok(())
    }

    // ------------------------------------------------------------------ atomics (single-threaded wasm32)

    fn emit_atomic_rmw(
        &mut self,
        rmw_op: AtomicRmwOp,
        ty: Type,
        addr: Value,
        value: Value,
        res: Value,
    ) -> Result<(), CodegenError> {
        // Load old value into `res`, compute new value, store back to `addr`.
        self.emit_load(ty, MemFlags::ALIGNED, addr, 0, res)?;
        let old = self.slot(res);
        let val = self.slot(value);
        let addr_loc = self.slot(addr).lo;

        if ty == Type::I128 {
            let new_lo = self.alloc_local(ValType::I64);
            let new_hi = self.alloc_local(ValType::I64);
            let new_slot = LocalSlot { lo: new_lo, hi: new_hi };
            match rmw_op {
                AtomicRmwOp::Xchg => {
                    self.emit_local_get(val.lo);
                    self.emit_local_set(new_lo);
                    self.emit_local_get(val.hi);
                    self.emit_local_set(new_hi);
                }
                AtomicRmwOp::Add => {
                    self.emit_local_get(old.lo);
                    self.emit_local_get(val.lo);
                    self.emit_op(op::I64_ADD);
                    self.emit_local_tee(new_lo);
                    self.emit_local_get(old.lo);
                    self.emit_op(op::I64_LT_U);
                    self.emit_op(op::I64_EXTEND_I32_U);
                    self.emit_local_get(old.hi);
                    self.emit_local_get(val.hi);
                    self.emit_op(op::I64_ADD);
                    self.emit_op(op::I64_ADD);
                    self.emit_local_set(new_hi);
                }
                AtomicRmwOp::Sub => {
                    self.emit_local_get(old.lo);
                    self.emit_local_get(val.lo);
                    self.emit_op(op::I64_SUB);
                    self.emit_local_set(new_lo);
                    self.emit_local_get(old.hi);
                    self.emit_local_get(val.hi);
                    self.emit_op(op::I64_SUB);
                    self.emit_local_get(old.lo);
                    self.emit_local_get(val.lo);
                    self.emit_op(op::I64_LT_U);
                    self.emit_op(op::I64_EXTEND_I32_U);
                    self.emit_op(op::I64_SUB);
                    self.emit_local_set(new_hi);
                }
                AtomicRmwOp::And | AtomicRmwOp::Or | AtomicRmwOp::Xor | AtomicRmwOp::Nand => {
                    let opc = match rmw_op {
                        AtomicRmwOp::And | AtomicRmwOp::Nand => op::I64_AND,
                        AtomicRmwOp::Or => op::I64_OR,
                        AtomicRmwOp::Xor => op::I64_XOR,
                        _ => unreachable!(),
                    };
                    self.emit_local_get(old.lo);
                    self.emit_local_get(val.lo);
                    self.emit_op(opc);
                    if rmw_op == AtomicRmwOp::Nand {
                        self.emit_i64_const(-1);
                        self.emit_op(op::I64_XOR);
                    }
                    self.emit_local_set(new_lo);
                    self.emit_local_get(old.hi);
                    self.emit_local_get(val.hi);
                    self.emit_op(opc);
                    if rmw_op == AtomicRmwOp::Nand {
                        self.emit_i64_const(-1);
                        self.emit_op(op::I64_XOR);
                    }
                    self.emit_local_set(new_hi);
                }
                AtomicRmwOp::Smin | AtomicRmwOp::Smax | AtomicRmwOp::Umin | AtomicRmwOp::Umax => {
                    let cc = match rmw_op {
                        AtomicRmwOp::Smin => IntCC::Slt,
                        AtomicRmwOp::Smax => IntCC::Sgt,
                        AtomicRmwOp::Umin => IntCC::Ult,
                        AtomicRmwOp::Umax => IntCC::Ugt,
                        _ => unreachable!(),
                    };
                    let c = self.scratch_i32(0);
                    self.push_icmp(cc, res, value)?;
                    self.emit_local_set(c);
                    self.emit_local_get(old.lo);
                    self.emit_local_get(val.lo);
                    self.emit_local_get(c);
                    self.emit_op(op::SELECT);
                    self.emit_local_set(new_lo);
                    self.emit_local_get(old.hi);
                    self.emit_local_get(val.hi);
                    self.emit_local_get(c);
                    self.emit_op(op::SELECT);
                    self.emit_local_set(new_hi);
                }
            }
            self.emit_store_slot_at_local(addr_loc, 0, ty, new_slot, MemFlags::ALIGNED)?;
            return Ok(());
        }

        let new_loc = if ty == Type::I64 { self.scratch_i64(0) } else { self.scratch_i32(0) };
        match rmw_op {
            AtomicRmwOp::Xchg => {
                self.emit_local_get(val.lo);
            }
            AtomicRmwOp::Add | AtomicRmwOp::Sub | AtomicRmwOp::And | AtomicRmwOp::Or | AtomicRmwOp::Xor | AtomicRmwOp::Nand => {
                self.emit_local_get(old.lo);
                self.emit_local_get(val.lo);
                let opc = match (ty == Type::I64, rmw_op) {
                    (false, AtomicRmwOp::Add) => op::I32_ADD,
                    (false, AtomicRmwOp::Sub) => op::I32_SUB,
                    (false, AtomicRmwOp::And | AtomicRmwOp::Nand) => op::I32_AND,
                    (false, AtomicRmwOp::Or) => op::I32_OR,
                    (false, AtomicRmwOp::Xor) => op::I32_XOR,
                    (true, AtomicRmwOp::Add) => op::I64_ADD,
                    (true, AtomicRmwOp::Sub) => op::I64_SUB,
                    (true, AtomicRmwOp::And | AtomicRmwOp::Nand) => op::I64_AND,
                    (true, AtomicRmwOp::Or) => op::I64_OR,
                    (true, AtomicRmwOp::Xor) => op::I64_XOR,
                    _ => unreachable!(),
                };
                self.emit_op(opc);
                if rmw_op == AtomicRmwOp::Nand {
                    if ty == Type::I64 {
                        self.emit_i64_const(-1);
                        self.emit_op(op::I64_XOR);
                    } else {
                        self.emit_i32_const(-1);
                        self.emit_op(op::I32_XOR);
                    }
                }
            }
            AtomicRmwOp::Smin | AtomicRmwOp::Smax | AtomicRmwOp::Umin | AtomicRmwOp::Umax => {
                let cc = match rmw_op {
                    AtomicRmwOp::Smin => IntCC::Slt,
                    AtomicRmwOp::Smax => IntCC::Sgt,
                    AtomicRmwOp::Umin => IntCC::Ult,
                    AtomicRmwOp::Umax => IntCC::Ugt,
                    _ => unreachable!(),
                };
                self.emit_local_get(old.lo);
                self.emit_local_get(val.lo);
                self.push_icmp(cc, res, value)?;
                self.emit_op(op::SELECT);
            }
        }
        self.emit_local_set(new_loc);
        self.emit_store_slot_at_local(addr_loc, 0, ty, LocalSlot { lo: new_loc, hi: u32::MAX }, MemFlags::ALIGNED)?;
        Ok(())
    }

    fn emit_atomic_cas(
        &mut self,
        ty: Type,
        addr: Value,
        expected: Value,
        replacement: Value,
        res: Value,
    ) -> Result<(), CodegenError> {
        self.emit_load(ty, MemFlags::ALIGNED, addr, 0, res)?;
        self.push_icmp(IntCC::Eq, res, expected)?;
        self.emit_if();
        self.emit_store(MemFlags::ALIGNED, replacement, addr, 0)?;
        self.emit_end();
        Ok(())
    }

    // ------------------------------------------------------------------ SIMD128 (v128) ops

    fn emit_vunary(&mut self, uop: UnaryOp, shape: VecShape, arg: Value, res: Value) -> Result<(), CodegenError> {
        let src = self.slot(arg);
        let dst = self.slot(res);
        self.emit_local_get(src.lo);
        let subop: u32 = match (shape, uop) {
            (_, UnaryOp::Bnot) => op::FD_V128_NOT,
            (VecShape::I8x16, UnaryOp::Ineg) => 97,
            (VecShape::I8x16, UnaryOp::Popcnt) => 98,
            (VecShape::I16x8, UnaryOp::Ineg) => 129,
            (VecShape::I32x4, UnaryOp::Ineg) => 161,
            (VecShape::I64x2, UnaryOp::Ineg) => 193,
            (VecShape::F32x4, UnaryOp::Fabs) => 224,
            (VecShape::F32x4, UnaryOp::Fneg) => 225,
            (VecShape::F32x4, UnaryOp::Sqrt) => 227,
            (VecShape::F32x4, UnaryOp::Ceil) => 103,
            (VecShape::F32x4, UnaryOp::Floor) => 104,
            (VecShape::F32x4, UnaryOp::FTrunc) => 105,
            (VecShape::F32x4, UnaryOp::Nearest) => 106,
            (VecShape::F64x2, UnaryOp::Fabs) => 236,
            (VecShape::F64x2, UnaryOp::Fneg) => 237,
            (VecShape::F64x2, UnaryOp::Sqrt) => 239,
            (VecShape::F64x2, UnaryOp::Ceil) => 116,
            (VecShape::F64x2, UnaryOp::Floor) => 117,
            (VecShape::F64x2, UnaryOp::FTrunc) => 122,
            (VecShape::F64x2, UnaryOp::Nearest) => 148,
            (VecShape::F32x4, UnaryOp::SToF) => 250,
            (VecShape::F32x4, UnaryOp::UToF) => 251,
            (VecShape::I32x4, UnaryOp::FToSSat) => 248,
            (VecShape::I32x4, UnaryOp::FToUSat) => 249,
            _ => return Err(CodegenError::Unsupported(format!("vunary {uop:?} on {shape}"))),
        };
        self.emit_fd(subop);
        self.emit_local_set(dst.lo);
        Ok(())
    }

    fn emit_vbinary(&mut self, bop: BinaryOp, shape: VecShape, a: Value, b: Value, res: Value) -> Result<(), CodegenError> {
        let sa = self.slot(a);
        let sb = self.slot(b);
        let dst = self.slot(res);
        let minmax = match (shape, bop) {
            (VecShape::F32x4, BinaryOp::Fmin) => Some((66, op::FD_F32X4_MIN)),
            (VecShape::F32x4, BinaryOp::Fmax) => Some((66, op::FD_F32X4_MAX)),
            (VecShape::F64x2, BinaryOp::Fmin) => Some((72, op::FD_F64X2_MIN)),
            (VecShape::F64x2, BinaryOp::Fmax) => Some((72, op::FD_F64X2_MAX)),
            _ => None,
        };
        if let Some((ne, minmax)) = minmax {
            // Per lane: select(a, select(b, wasm_minmax(a, b), a != a), b != b).
            self.emit_local_get(sa.lo);
            self.emit_local_get(sb.lo);
            self.emit_local_get(sa.lo);
            self.emit_local_get(sb.lo);
            self.emit_fd(minmax);
            self.emit_local_get(sa.lo);
            self.emit_local_get(sa.lo);
            self.emit_fd(ne);
            self.emit_fd(op::FD_V128_BITSELECT);
            self.emit_local_get(sb.lo);
            self.emit_local_get(sb.lo);
            self.emit_fd(ne);
            self.emit_fd(op::FD_V128_BITSELECT);
            // A lane where both operands are NaN keeps `a` as it was: quiet
            // it, as the reference (`float_minmax_bits`) does. Subtracting
            // zero is exact for every other value (and keeps -0).
            self.emit_i32_const(0);
            self.emit_fd(op::FD_I32X4_SPLAT);
            self.emit_fd(match shape {
                VecShape::F32x4 => 229, // f32x4.sub
                _ => 241,               // f64x2.sub
            });
            self.emit_local_set(dst.lo);
            return Ok(());
        }
        self.emit_local_get(sa.lo);
        self.emit_local_get(sb.lo);
        let subop: u32 = match (shape, bop) {
            (_, BinaryOp::Band) => op::FD_V128_AND,
            (_, BinaryOp::Bor) => op::FD_V128_OR,
            (_, BinaryOp::Bxor) => op::FD_V128_XOR,
            (VecShape::I8x16, BinaryOp::Swizzle) => op::FD_I8X16_SWIZZLE,
            (VecShape::I8x16, BinaryOp::Iadd) => 110,
            (VecShape::I8x16, BinaryOp::Isub) => 113,
            (VecShape::I8x16, BinaryOp::Smin) => 118,
            (VecShape::I8x16, BinaryOp::Umin) => 119,
            (VecShape::I8x16, BinaryOp::Smax) => 120,
            (VecShape::I8x16, BinaryOp::Umax) => 121,
            (VecShape::I16x8, BinaryOp::Iadd) => 142,
            (VecShape::I16x8, BinaryOp::Isub) => 145,
            (VecShape::I16x8, BinaryOp::Imul) => 149,
            (VecShape::I16x8, BinaryOp::Smin) => 150,
            (VecShape::I16x8, BinaryOp::Umin) => 151,
            (VecShape::I16x8, BinaryOp::Smax) => 152,
            (VecShape::I16x8, BinaryOp::Umax) => 153,
            (VecShape::I16x8, BinaryOp::Sqrdmulh) => 130,
            (VecShape::I32x4, BinaryOp::Iadd) => 174,
            (VecShape::I32x4, BinaryOp::Isub) => 177,
            (VecShape::I32x4, BinaryOp::Imul) => 181,
            (VecShape::I32x4, BinaryOp::Smin) => 182,
            (VecShape::I32x4, BinaryOp::Umin) => 183,
            (VecShape::I32x4, BinaryOp::Smax) => 184,
            (VecShape::I32x4, BinaryOp::Umax) => 185,
            (VecShape::I64x2, BinaryOp::Iadd) => 206,
            (VecShape::I64x2, BinaryOp::Isub) => 209,
            (VecShape::I64x2, BinaryOp::Imul) => 213,
            (VecShape::F32x4, BinaryOp::Fadd) => 228,
            (VecShape::F32x4, BinaryOp::Fsub) => 229,
            (VecShape::F32x4, BinaryOp::Fmul) => 230,
            (VecShape::F32x4, BinaryOp::Fdiv) => 231,
            (VecShape::F64x2, BinaryOp::Fadd) => 240,
            (VecShape::F64x2, BinaryOp::Fsub) => 241,
            (VecShape::F64x2, BinaryOp::Fmul) => 242,
            (VecShape::F64x2, BinaryOp::Fdiv) => 243,
            _ => return Err(CodegenError::Unsupported(format!("vbinary {bop:?} on {shape}"))),
        };
        self.emit_fd(subop);
        self.emit_local_set(dst.lo);
        Ok(())
    }

    fn emit_vicmp(&mut self, cc: IntCC, shape: VecShape, a: Value, b: Value, res: Value) -> Result<(), CodegenError> {
        let sa = self.slot(a);
        let sb = self.slot(b);
        let dst = self.slot(res);
        self.emit_local_get(sa.lo);
        self.emit_local_get(sb.lo);
        let subop: u32 = match (shape, cc) {
            (VecShape::I8x16, IntCC::Eq) => 35,
            (VecShape::I8x16, IntCC::Ne) => 36,
            (VecShape::I8x16, IntCC::Slt) => 37,
            (VecShape::I8x16, IntCC::Ult) => 38,
            (VecShape::I8x16, IntCC::Sgt) => 39,
            (VecShape::I8x16, IntCC::Ugt) => 40,
            (VecShape::I8x16, IntCC::Sle) => 41,
            (VecShape::I8x16, IntCC::Ule) => 42,
            (VecShape::I8x16, IntCC::Sge) => 43,
            (VecShape::I8x16, IntCC::Uge) => 44,
            (VecShape::I16x8, IntCC::Eq) => 45,
            (VecShape::I16x8, IntCC::Ne) => 46,
            (VecShape::I16x8, IntCC::Slt) => 47,
            (VecShape::I16x8, IntCC::Ult) => 48,
            (VecShape::I16x8, IntCC::Sgt) => 49,
            (VecShape::I16x8, IntCC::Ugt) => 50,
            (VecShape::I16x8, IntCC::Sle) => 51,
            (VecShape::I16x8, IntCC::Ule) => 52,
            (VecShape::I16x8, IntCC::Sge) => 53,
            (VecShape::I16x8, IntCC::Uge) => 54,
            (VecShape::I32x4, IntCC::Eq) => 55,
            (VecShape::I32x4, IntCC::Ne) => 56,
            (VecShape::I32x4, IntCC::Slt) => 57,
            (VecShape::I32x4, IntCC::Ult) => 58,
            (VecShape::I32x4, IntCC::Sgt) => 59,
            (VecShape::I32x4, IntCC::Ugt) => 60,
            (VecShape::I32x4, IntCC::Sle) => 61,
            (VecShape::I32x4, IntCC::Ule) => 62,
            (VecShape::I32x4, IntCC::Sge) => 63,
            (VecShape::I32x4, IntCC::Uge) => 64,
            (VecShape::I64x2, IntCC::Eq) => 214,
            (VecShape::I64x2, IntCC::Ne) => 215,
            (VecShape::I64x2, IntCC::Slt) => 216,
            (VecShape::I64x2, IntCC::Sgt) => 217,
            (VecShape::I64x2, IntCC::Sle) => 218,
            (VecShape::I64x2, IntCC::Sge) => 219,
            _ => return Err(CodegenError::Unsupported(format!("vicmp {cc:?} on {shape}"))),
        };
        self.emit_fd(subop);
        self.emit_local_set(dst.lo);
        Ok(())
    }

    fn emit_vfcmp(&mut self, cc: FloatCC, shape: VecShape, a: Value, b: Value, res: Value) -> Result<(), CodegenError> {
        let sa = self.slot(a);
        let sb = self.slot(b);
        let dst = self.slot(res);
        self.emit_local_get(sa.lo);
        self.emit_local_get(sb.lo);
        let subop: u32 = match (shape, cc) {
            (VecShape::F32x4, FloatCC::Eq) => 65,
            (VecShape::F32x4, FloatCC::Ne) => 66,
            (VecShape::F32x4, FloatCC::Lt) => 67,
            (VecShape::F32x4, FloatCC::Gt) => 68,
            (VecShape::F32x4, FloatCC::Le) => 69,
            (VecShape::F32x4, FloatCC::Ge) => 70,
            (VecShape::F64x2, FloatCC::Eq) => 71,
            (VecShape::F64x2, FloatCC::Ne) => 72,
            (VecShape::F64x2, FloatCC::Lt) => 73,
            (VecShape::F64x2, FloatCC::Gt) => 74,
            (VecShape::F64x2, FloatCC::Le) => 75,
            (VecShape::F64x2, FloatCC::Ge) => 76,
            _ => return Err(CodegenError::Unsupported(format!("vfcmp {cc:?} on {shape}"))),
        };
        self.emit_fd(subop);
        self.emit_local_set(dst.lo);
        Ok(())
    }

    fn emit_vreduce(&mut self, bop: BinaryOp, shape: VecShape, arg: Value, res: Value) -> Result<(), CodegenError> {
        let src = self.slot(arg);
        let dst = self.slot(res);
        let extract = match shape {
            VecShape::I8x16 => op::FD_I8X16_EXTRACT_LANE_U,
            VecShape::I16x8 => op::FD_I16X8_EXTRACT_LANE_U,
            VecShape::I32x4 => op::FD_I32X4_EXTRACT_LANE,
            VecShape::I64x2 => op::FD_I64X2_EXTRACT_LANE,
            VecShape::F32x4 => op::FD_F32X4_EXTRACT_LANE,
            VecShape::F64x2 => op::FD_F64X2_EXTRACT_LANE,
            VecShape::I8x32
            | VecShape::I16x16
            | VecShape::I32x8
            | VecShape::I64x4
            | VecShape::F32x8
            | VecShape::F64x4
            | VecShape::I8x64
            | VecShape::I16x32
            | VecShape::I32x16
            | VecShape::I64x8
            | VecShape::F32x16
            | VecShape::F64x8 => {
                return Err(CodegenError::Unsupported(
                    "256-bit and 512-bit vectors (v256, v512) are not supported on wasm32".into(),
                ));
            }
        };
        let lanes = shape.lanes() as u8;
        if matches!(bop, BinaryOp::Umin | BinaryOp::Umax) && !shape.is_float() {
            // Exact numerical unsigned reduction fallback (Stage A, Wave 29.2).
            let (s0, s1, cmp_op) = match shape {
                VecShape::I64x2 => (
                    self.scratch_i64(0),
                    self.scratch_i64(1),
                    if bop == BinaryOp::Umin { op::I64_LT_U } else { op::I64_GT_U },
                ),
                VecShape::I8x16 | VecShape::I16x8 | VecShape::I32x4 => (
                    self.scratch_i32(0),
                    self.scratch_i32(1),
                    if bop == BinaryOp::Umin { op::I32_LT_U } else { op::I32_GT_U },
                ),
                _ => return Err(CodegenError::Unsupported(format!("vreduce {bop:?} on {shape}"))),
            };
            self.emit_local_get(src.lo);
            self.emit_fd(extract);
            self.code.push(0);
            self.emit_local_set(s0);
            for lane in 1..lanes {
                self.emit_local_get(src.lo);
                self.emit_fd(extract);
                self.code.push(lane);
                self.emit_local_set(s1);
                // select(s0, s1, s0 <u s1) for Umin; select(s0, s1, s0 >u s1) for Umax.
                self.emit_local_get(s0);
                self.emit_local_get(s1);
                self.emit_local_get(s0);
                self.emit_local_get(s1);
                self.emit_op(cmp_op);
                self.emit_op(op::SELECT);
                self.emit_local_set(s0);
            }
            self.emit_local_get(s0);
            self.emit_local_set(dst.lo);
            return Ok(());
        }
        self.emit_local_get(src.lo);
        self.emit_fd(extract);
        self.code.push(0);
        for lane in 1..lanes {
            self.emit_local_get(src.lo);
            self.emit_fd(extract);
            self.code.push(lane);
            match (shape, bop) {
                (VecShape::I8x16 | VecShape::I16x8 | VecShape::I32x4, BinaryOp::Iadd) => self.emit_op(op::I32_ADD),
                (VecShape::I64x2, BinaryOp::Iadd) => self.emit_op(op::I64_ADD),
                (VecShape::F32x4, BinaryOp::Fadd) => self.emit_op(op::F32_ADD),
                (VecShape::F64x2, BinaryOp::Fadd) => self.emit_op(op::F64_ADD),
                _ => return Err(CodegenError::Unsupported(format!("vreduce {bop:?} on {shape}"))),
            }
        }
        self.emit_local_set(dst.lo);
        Ok(())
    }
}

enum CallTarget {
    Direct(forge_ir::FuncId),
    Lib(LibCall),
    Indirect(Value),
}
