//! Target-independent optimization passes for Forge IR.
//!
//! Entry points:
//! * [`optimize_module`]: bottom-up inlining over the call graph plus the
//!   per-function pipeline on every function, in parallel; removes local
//!   functions that end up unreferenced.
//! * [`optimize_function`]: the per-function pipeline only.
//!
//! See `README.md` for the pipeline per [`OptLevel`] and what every pass
//! guarantees. Debugging knobs (environment variables, read once):
//! * `FORGE_VERIFY_EACH_PASS=1`: run the verifier after every pass and panic
//!   naming the offending pass.
//! * `FORGE_POOL_REPORT=<file>`: append `phase<TAB>function<TAB>last phase`
//!   to the file whenever a shared operand list or switch table gets a
//!   private copy: in release builds before or after a pass, a pipeline or
//!   a module phase (debug builds panic there instead), and in every build
//!   for input from outside (`module input`, `function input`). A clean
//!   build writes nothing.
//! * `FORGE_OPT_DISABLE=pass1,pass2`: skip passes (bisecting miscompiles).
//! * `FORGE_PRINT_AFTER=pass|inline|all`: print the function after the pass
//!   (`FORGE_PRINT_FUNC=substr` limits it to matching function names).
//! * `FORGE_OPT_TIME=1`: print per-pass timings at the end of `optimize_module`.
//! * `FORGE_VECTORIZE=0`: keep `byte_pred`, `loop_vectorize`, `slp`, `slp_pairs` and `carry_lanes` out of the pipelines.
//! * `FORGE_NO_FNATTR=1`: no inferred function attributes ([`fnattr`]): every
//!   call is opaque again. `FORGE_PRINT_FNATTR=1` prints the summaries.
//! * `FORGE_NO_BOOLMASK=1`: keep every mask of a `bool` lane ([`boolmask`]).
//! * `FORGE_NO_ADDR_SINK=1`: keep shared address computations where they are
//!   on x86-64 ([`addr_sink`]).
//! * `FORGE_NO_SRET_PROMOTE=1`: keep wasm32 `sret` results in memory
//!   ([`sret_promote`]); `FORGE_SRET_RULE=all` promotes only callees all
//!   of whose calls gain; `FORGE_PRINT_SRET=1` prints its decisions.
//! * `FORGE_LATE_SINK=1`: sink pure instructions to the common dominator of
//!   their uses in whole-program bodies ([`late_sink`]); `=all` in every
//!   module.

pub mod addr_sink;
pub mod alias;
pub mod argfacts;
pub mod boolmask;
mod bytepred;
pub mod cfg_simplify;
pub mod carry;
pub mod coiv;
pub mod compact;
pub mod cse;
mod cold_args;
pub use cold_args::share_dealloc_alignments;
mod cold_outline;
mod crc;
mod fastpath;
mod append_copy;
mod loop_loads;
pub mod dce;
mod dead_args;
pub mod deadloop;
mod devirt;
pub mod dse;
pub mod heap2stack;
pub mod heapfwd;
pub mod hoist;
pub mod eqprop;
pub mod fnattr;
pub mod fold;
mod flag_pairs;
mod packed_flags;
pub mod ifconv;
pub mod inline;
pub mod ipcp;
pub mod instcombine;
pub mod late_sink;
pub mod layout;
mod length_thread;
mod low_exit;
pub mod licm;
pub mod search_vec;
pub mod magic;
mod merge_funcs;
pub mod memcpyopt;
pub mod peel;
pub mod polyiv;
pub mod pgo;
pub mod pgo_split;
mod prefix_lut;
pub mod countdown;
mod guarded_args;
mod merge_steps;
pub mod muldiv;
pub mod rewalk;
pub mod promote;
pub mod reassoc;
pub mod rangever;
pub mod rotate;
pub mod incl_range;
pub mod scale_iv;
mod bump;
pub mod sink;
pub mod slp;
pub mod runroll;
pub mod slotfwd;
pub mod slicecmp;
pub mod smallcopy;
pub mod sret_promote;
mod switch_lut;
pub mod vecload;
pub mod fsched;
pub mod regpress;
pub mod idiom;
pub(crate) mod lcssa;
pub mod loop_fill;
pub mod sroa;
pub mod tagphi;
pub mod tagsplit;
pub mod taildup;
pub mod tailmerge;
pub mod tre;
mod twin_ranges;
pub mod thread;
pub mod unroll;
pub mod unswitch;
pub mod util;
pub mod vectorize;

pub use inline::InlinePolicy;

/// Returns whether `name` is a standalone outlined cold helper created by
/// `cold_args` (`forge_cold_args_*`) or `cold_outline` (`forge_cold_return_*`).
#[inline]
pub(crate) fn is_forge_cold_helper(name: &str) -> bool {
    name.starts_with("forge_cold_args_") || name.starts_with("forge_cold_return_")
}

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use forge_ir::{BinaryOp, Function, InstData, Module, ModuleDecls, UnaryOp, Value};

/// Optimization level, mapped from rustc's `-Copt-level`.
#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Debug, Default, Hash)]
pub enum OptLevel {
    /// No optimization: fastest compile (debug builds).
    #[default]
    O0,
    /// Cheap cleanups only.
    O1,
    /// Full pipeline (release default).
    O2,
    /// Full pipeline with more aggressive inlining/unrolling thresholds.
    O3,
}

/// Read-only context handed to every pass.
pub struct PassCtx<'a> {
    pub decls: &'a ModuleDecls,
    pub level: OptLevel,
    /// Inferred function attributes of the module ([`fnattr`]); `None`
    /// without module context, and every call is then opaque.
    pub attrs: Option<fnattr::AttrView<'a>>,
}

impl PassCtx<'_> {
    /// Can a call of `callee` unwind (leave through an unwind edge, or out
    /// of the calling function)? Never without `panic=unwind`.
    #[inline]
    pub fn may_unwind(&self, callee: forge_ir::FuncId) -> bool {
        self.decls.may_unwind(callee) && !self.attrs.as_ref().is_some_and(|a| a.nounwind(callee))
    }
    /// [`PassCtx::may_unwind`] for a call instruction (an indirect call
    /// may always unwind).
    #[inline]
    pub fn call_may_unwind(&self, f: &Function, call: forge_ir::Inst) -> bool {
        match *f.inst(call) {
            forge_ir::InstData::Call { callee, .. } => self.may_unwind(callee),
            forge_ir::InstData::CallIndirect { .. } => self.decls.unwind,
            _ => false,
        }
    }
}

pub type PassFn = fn(&mut Function, &PassCtx) -> bool;

/// A named per-function pass.
pub struct Pass {
    pub name: &'static str,
    pub run: PassFn,
}

/// Every per-function pass, by name.
pub const PASSES: &[Pass] = &[
    Pass { name: "cfg_simplify", run: cfg_simplify::run },
    Pass { name: "sroa", run: sroa::run },
    Pass { name: "muldiv", run: muldiv::run },
    Pass { name: "instcombine", run: instcombine::run },
    Pass { name: "cse", run: cse::run },
    Pass { name: "dce", run: dce::run },
    Pass { name: "dse", run: dse::run },
    Pass { name: "deadloop", run: deadloop::run },
    Pass { name: "tagphi", run: tagphi::run },
    Pass { name: "tagsplit", run: tagsplit::run },
    Pass { name: "heapfwd", run: heapfwd::run },
    Pass { name: "heap2stack", run: heap2stack::run },
    Pass { name: "slice_cmp", run: slicecmp::run },
    Pass { name: "small_copy", run: smallcopy::run },
    Pass { name: "peel", run: peel::run },
    Pass { name: "late_peel", run: peel::late },
    Pass { name: "guarded_args", run: guarded_args::run },
    Pass { name: "merge_steps", run: merge_steps::run },
    Pass { name: "scale_iv", run: scale_iv::run },
    Pass { name: "rewalk", run: rewalk::run },
    Pass { name: "memcpyopt", run: memcpyopt::run },
    Pass { name: "licm", run: licm::run },
    Pass { name: "coiv", run: coiv::run },
    Pass { name: "modiv", run: coiv::run_urem },
    Pass { name: "byte_pred", run: bytepred::run },
    Pass { name: "ifconv", run: ifconv::run },
    Pass { name: "jump_thread", run: thread::run },
    Pass { name: "eqprop", run: eqprop::run },
    Pass { name: "ro_args", run: |f, _| util::mark_ro_arg_loads(f) },
    Pass { name: "branch_dup", run: |f, _| thread::branch_tail_dup(f) },
    Pass { name: "unroll", run: unroll::run },
    Pass { name: "runroll", run: runroll::run },
    Pass { name: "loop_vectorize", run: vectorize::run },
    Pass { name: "loop_unswitch", run: unswitch::run },
    Pass { name: "hoist_guards", run: unswitch::hoist_guards },
    Pass { name: "slp", run: slp::run },
    Pass { name: "slp_pairs", run: slp::run_pairs },
    Pass { name: "carry_lanes", run: slp::run_carry_lanes },
    Pass { name: "loop_idiom", run: idiom::run },
    Pass { name: "loop_fill", run: loop_fill::run },
    Pass { name: "pgo_switch_peel", run: pgo::peel_hot_switches },
    Pass { name: "switch_branches", run: idiom::switch_to_branches },
    Pass { name: "twin_ranges", run: twin_ranges::run },
    Pass { name: "two_way_switches", run: cfg_simplify::two_way_switches },
    Pass { name: "rotate", run: rotate::run },
    Pass { name: "incl_range", run: incl_range::run },
    Pass { name: "countdown", run: countdown::run },
    Pass { name: "promote", run: promote::run },
    Pass { name: "loop_loads", run: loop_loads::run },
    Pass { name: "carry_store", run: carry::run },
    Pass { name: "range_version", run: rangever::run },
    Pass { name: "poly_iv", run: polyiv::run },
    Pass { name: "hoist", run: hoist::run },
    Pass { name: "bump", run: bump::run },
    Pass { name: "append_copy", run: append_copy::run },
    Pass { name: "field_cursor", run: bump::field::run },
    Pass { name: "sink", run: sink::run },
    Pass { name: "late_sink", run: late_sink::run },
    Pass { name: "return_const_sink", run: late_sink::return_constants },
    Pass { name: "fsched", run: fsched::run },
    Pass { name: "reassoc", run: reassoc::run },
    Pass { name: "tre", run: tre::run },
    Pass { name: "chain_resumes", run: cfg_simplify::chain_resumes },
    Pass { name: "merge_ends", run: cfg_simplify::merge_ends },
    Pass { name: "merge_tails", run: tailmerge::run },
    Pass { name: "tail_dup", run: taildup::run },
    Pass { name: "addr_sink", run: addr_sink::run },
    Pass { name: "layout", run: layout::run },
    Pass { name: "compact", run: compact::run },
    Pass { name: "bit_const_diamond", run: ifconv::bit_const_diamond },
    Pass { name: "late_path_tests", run: thread::late_path_tests },
    Pass { name: "flag_pairs", run: flag_pairs::run },
    Pass { name: "hot_mask_pairs", run: thread::hot_mask_pairs },
    Pass { name: "low_exit", run: low_exit::run },
    Pass { name: "packed_flags", run: packed_flags::run },
    Pass { name: "length_thread", run: length_thread::run },
];

thread_local! {
    /// Overrides [`Options::vectorize`] for pipelines run on this thread
    /// (tests of the scalar pipeline).
    pub static VECTORIZE_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Passes that create vector instructions, or that only prepare a loop for
/// them (skipped by the pipelines unless enabled, see [`Options::vectorize`]).
const VECTORIZERS: &[&str] = &["byte_pred", "loop_vectorize", "slp", "slp_pairs", "carry_lanes"];

#[derive(Clone, Copy)]
enum Requirement {
    None,
    StackSlot,
    SlotMerge,
    MultipleBlocks,
    ThreeBlocks,
    ParamPair,
    Loop,
    HasAllocDealloc,
    HasAllocMemOp,
    HasMemOp,
    HasStoreOrMemOp,
    HasMemcmp,
    HasRoArgs,
    HasUnwind,
    /// Loop, load, store, or float multi-value / packed-i128 return seed for `slp`.
    HasSlpSeed,
    HasLoopAndStore,
    HasFpHeavy,
    HasDiv64,
    BlockLayout,
}

/// Bitmask of cheap syntactic features present in a function's live instructions,
/// computed on first demand and updated when a pass exposes new features.
#[derive(Clone, Copy, Default)]
struct FuncFlags(u16);

impl FuncFlags {
    const LOOP: u16 = 1 << 0;
    const ALLOC: u16 = 1 << 1;
    const MEMOP: u16 = 1 << 2;
    const STORE: u16 = 1 << 3;
    const LOAD: u16 = 1 << 4;
    const MEMCMP: u16 = 1 << 5;
    const INVOKE: u16 = 1 << 6;
    const FP_HEAVY: u16 = 1 << 7;
    const DEALLOC: u16 = 1 << 8;
    const CALL_INDIRECT: u16 = 1 << 9;
    const MEMCOPY: u16 = 1 << 10;
    const MULTI_RET: u16 = 1 << 11;
    const FLOAT: u16 = 1 << 12;
    /// A 64-bit `udiv` or `sdiv`: `instcombine` (also run inside `unroll`)
    /// turns the `sdiv` of a nonnegative value by a positive constant into
    /// a `udiv` with no rescan of these flags before `muldiv`.
    const DIV64: u16 = 1 << 13;

    fn compute(f: &Function, cx: &PassCtx) -> Self {
        let mut bits = 0u16;
        if f.layout.len() >= 2 && util::may_have_loops(f) {
            bits |= Self::LOOP;
        }
        let check_unwind = cx.decls.unwind;
        const CALL_FLAGS: u16 = FuncFlags::ALLOC | FuncFlags::DEALLOC | FuncFlags::MEMCMP;
        for &b in &f.layout {
            for &i in f.block_insts(b) {
                if bits & Self::FLOAT == 0 && f.num_results(i) == 1 && f.value_type(f.first_result(i)).is_float() {
                    bits |= Self::FLOAT;
                }
                match *f.inst(i) {
                    InstData::Load { .. } | InstData::AtomicLoad { .. } => bits |= Self::LOAD,
                    InstData::Store { .. } | InstData::AtomicStore { .. } => bits |= Self::STORE,
                    InstData::MemOp { kind, .. } => {
                        bits |= Self::MEMOP | Self::STORE;
                        if kind == forge_ir::MemOpKind::Copy {
                            bits |= Self::MEMCOPY;
                        }
                    }
                    InstData::Invoke { .. } | InstData::LandingPad if check_unwind => bits |= Self::INVOKE,
                    InstData::Binary { op: forge_ir::BinaryOp::Fdiv, .. }
                    | InstData::Unary { op: forge_ir::UnaryOp::Sqrt, .. } => bits |= Self::FP_HEAVY,
                    InstData::Binary { op: forge_ir::BinaryOp::Udiv | forge_ir::BinaryOp::Sdiv, .. }
                        if bits & Self::DIV64 == 0 && f.value_type(f.first_result(i)) == forge_ir::Type::I64 =>
                    {
                        bits |= Self::DIV64;
                    }
                    InstData::Unary { op: forge_ir::UnaryOp::Bitcast, arg, .. }
                        if bits & Self::FLOAT == 0 && f.value_type(arg).is_float() =>
                    {
                        bits |= Self::FLOAT;
                    }
                    InstData::CallIndirect { .. } => bits |= Self::CALL_INDIRECT,
                    InstData::Return { args } => {
                        let r = f.list(args);
                        if r.len() >= 2 || r.first().is_some_and(|&v| f.value_type(v) == forge_ir::Type::I128) {
                            bits |= Self::MULTI_RET;
                        }
                        if bits & Self::FLOAT == 0 && r.iter().any(|&v| f.value_type(v).is_float()) {
                            bits |= Self::FLOAT;
                        }
                    }
                    InstData::Call { callee, .. } if bits & CALL_FLAGS != CALL_FLAGS => {
                        let d = cx.decls.func(callee);
                        let last = d.name.as_bytes().last().copied().unwrap_or(0);
                        if last == b'p' && bits & Self::MEMCMP == 0 && d.linkage == forge_ir::Linkage::Import && d.name == "memcmp" {
                            bits |= Self::MEMCMP;
                        } else if last == b'c' {
                            if bits & Self::ALLOC == 0 && heapfwd::callee_is(cx.decls, callee, "__rust_alloc") {
                                bits |= Self::ALLOC;
                            } else if bits & Self::DEALLOC == 0 && heapfwd::callee_is(cx.decls, callee, "__rust_dealloc") {
                                bits |= Self::DEALLOC;
                            }
                        } else if last == b'd'
                            && bits & Self::ALLOC == 0
                            && heapfwd::callee_is(cx.decls, callee, "__rust_alloc_zeroed")
                        {
                            bits |= Self::ALLOC;
                        }
                    }
                    _ => {}
                }
            }
        }
        Self(bits)
    }

    #[inline]
    fn has(self, mask: u16) -> bool {
        self.0 & mask != 0
    }

    #[inline]
    fn has_all(self, mask: u16) -> bool {
        self.0 & mask == mask
    }
}

impl Requirement {
    fn for_pass(name: &str) -> Self {
        match name {
            "sroa" => Self::StackSlot,
            "tagphi" => Self::SlotMerge,
            // The verifier forbids predecessors of the entry. A lone
            // block therefore has no branches or non-entry parameters.
            "cfg_simplify" | "tagsplit" | "jump_thread" | "eqprop" | "branch_dup" | "pgo_switch_peel" | "switch_branches" | "twin_ranges" | "two_way_switches" | "length_thread" | "addr_sink" | "return_const_sink" =>
                Self::MultipleBlocks,
            // Distinct branch targets (hoist, sink) or a pair of non-entry
            // blocks to merge.
            "hoist" | "sink" | "merge_ends" | "merge_tails" | "tail_dup" | "bit_const_diamond" | "late_path_tests"
            | "flag_pairs" | "hot_mask_pairs" => Self::ThreeBlocks,
            "low_exit" => Self::Loop,
            "packed_flags" => Self::MultipleBlocks,
            // coiv also simplifies block parameters on acyclic paths.
            "coiv" => Self::ParamPair,
            // Loop-only passes: skipped immediately on acyclic functions.
            "deadloop" | "peel" | "late_peel" | "licm" | "loop_loads" | "range_version" | "unroll" | "runroll" | "loop_vectorize" | "loop_unswitch"
            | "hoist_guards" | "loop_idiom" | "loop_fill" | "rotate" | "incl_range" | "countdown" | "promote" | "append_copy" | "field_cursor" | "rewalk" | "guarded_args" | "modiv" | "poly_iv" | "byte_pred" | "scale_iv" => Self::Loop,
            "carry_store" | "merge_steps" => Self::HasLoopAndStore,
            "heap2stack" => Self::HasAllocDealloc,
            "heapfwd" => Self::HasAllocMemOp,
            "memcpyopt" | "small_copy" => Self::HasMemOp,
            "dse" => Self::HasStoreOrMemOp,
            "slice_cmp" => Self::HasMemcmp,
            "ro_args" => Self::HasRoArgs,
            "chain_resumes" => Self::HasUnwind,
            "slp" => Self::HasSlpSeed,
            "carry_lanes" => Self::Loop,
            "slp_pairs" => Self::HasFpHeavy,
            "muldiv" => Self::HasDiv64,
            "layout" => Self::BlockLayout,
            _ => Self::None,
        }
    }

    #[inline]
    fn quick_reject(self, f: &Function, cx: &PassCtx) -> bool {
        match self {
            Self::Loop | Self::HasLoopAndStore => f.layout.len() < 2,
            Self::HasRoArgs => f.ro_args.is_empty(),
            Self::HasUnwind => !cx.decls.unwind,
            Self::HasDiv64 => f.opt_size.level() != 0 || cx.decls.ptr_32 || !(cx.decls.x86_64 || cx.decls.aarch64),
            _ => false,
        }
    }

    #[inline]
    fn needs_flags(self) -> bool {
        matches!(
            self,
            Self::Loop
                | Self::HasAllocDealloc
                | Self::HasAllocMemOp
                | Self::HasMemOp
                | Self::HasStoreOrMemOp
                | Self::HasMemcmp
                | Self::HasRoArgs
                | Self::HasUnwind
                | Self::HasSlpSeed
                | Self::HasLoopAndStore
                | Self::HasFpHeavy
                | Self::HasDiv64
        )
    }

    #[inline]
    fn met(self, f: &Function, cx: &PassCtx, flags: Option<FuncFlags>) -> bool {
        match self {
            Self::None => true,
            Self::StackSlot => !f.slots.is_empty(),
            Self::SlotMerge => f.layout.len() >= 3 && !f.slots.is_empty(),
            Self::MultipleBlocks => f.layout.len() >= 2,
            Self::ThreeBlocks => f.layout.len() >= 3,
            Self::ParamPair => f.layout.iter().skip(1).any(|&b| f.block_params(b).len() >= 2),
            Self::Loop => flags.unwrap().has(FuncFlags::LOOP),
            Self::HasAllocDealloc => flags.unwrap().has_all(FuncFlags::ALLOC | FuncFlags::DEALLOC),
            Self::HasAllocMemOp => flags.unwrap().has_all(FuncFlags::ALLOC | FuncFlags::MEMCOPY),
            Self::HasMemOp => flags.unwrap().has(FuncFlags::MEMOP),
            Self::HasStoreOrMemOp => flags.unwrap().has(FuncFlags::STORE),
            Self::HasMemcmp => flags.unwrap().has(FuncFlags::MEMCMP),
            Self::HasRoArgs => !f.ro_args.is_empty() && flags.unwrap().has(FuncFlags::LOAD),
            Self::HasUnwind => cx.decls.unwind && flags.unwrap().has(FuncFlags::INVOKE),
            Self::HasSlpSeed => {
                let fl = flags.unwrap();
                fl.has(FuncFlags::LOOP | FuncFlags::STORE | FuncFlags::LOAD)
                    || fl.has_all(FuncFlags::MULTI_RET | FuncFlags::FLOAT)
            }
            Self::HasLoopAndStore => flags.unwrap().has_all(FuncFlags::LOOP | FuncFlags::STORE),
            Self::HasFpHeavy => flags.unwrap().has(FuncFlags::FP_HEAVY),
            Self::HasDiv64 => {
                f.opt_size.level() == 0
                    && !cx.decls.ptr_32
                    && (cx.decls.x86_64 || cx.decls.aarch64)
                    && flags.unwrap().has(FuncFlags::DIV64)
            }
            // Layout clears a previously set emission order even when the
            // entry is the only remaining block.
            Self::BlockLayout => f.layout.len() >= 2 || !f.emit_order.is_empty(),
        }
    }
}

#[derive(Clone, Copy)]
struct PipelineStep {
    requirement: Requirement,
    enabled: bool,
    vectorizer: bool,
    shares_alias: bool,
    adds_memop: bool,
    /// Turns calls into a loop: the function has one afterwards.
    adds_loop: bool,
    invalidates_flags: bool,
    may_drop_loop: bool,
    idempotent: bool,
    is_dce: bool,
    is_cse: bool,
    is_compact: bool,
    is_loop_xform: bool,
    is_loop_vectorize: bool,
    is_promote: bool,
    is_ifconv: bool,
    is_runroll: bool,
    is_slp: bool,
    is_cfg_simplify: bool,
    is_sroa: bool,
    is_jump_thread: bool,
    is_memcpyopt: bool,
    is_dse: bool,
    is_heap2stack: bool,
    is_heapfwd: bool,
    dirties_slots: bool,
    dirties_thread: bool,
    dirties_mem: bool,
    dirties_heap: bool,
    reads_attrs: bool,
    cfg_preserving: bool,
    cfg_read_first: bool,
    compact_preserving: bool,
    stage_d_kind: u8, // 0: none, 1: sroa, 2: instcombine, 3: cse, 4: mem_clean (memcpyopt/dse/heapfwd)
}

/// A set of [`PASSES`], by index.
pub type PassMask = u128;

const _: () = assert!(PASSES.len() <= PassMask::BITS as usize);

pub fn pass_by_name(name: &str) -> Option<&'static Pass> {
    PASSES.iter().find(|p| p.name == name)
}

/// The per-function pipeline for a level (pass names, in order):
/// [`pipeline_early`] followed by [`pipeline_late`].
pub fn pipeline(level: OptLevel) -> Vec<&'static str> {
    let mut v = pipeline_early(level).to_vec();
    v.extend_from_slice(pipeline_late(level));
    v
}

/// Cleanups run on a function before it is inlined into its callers (and
/// before its own size is measured for inlining decisions).
pub fn pipeline_early(level: OptLevel) -> &'static [&'static str] {
    match level {
        OptLevel::O0 => &[],
        OptLevel::O1 => &[
            "ro_args",
            "cfg_simplify",
            "sroa",
            "muldiv",
            "instcombine",
            "cse",
            "memcpyopt",
            "dse",
            "dce",
            "jump_thread",
            "tre",
            "cfg_simplify",
            "compact",
        ],
        OptLevel::O2 | OptLevel::O3 => {
            &["ro_args", "cfg_simplify", "loop_fill", "sroa", "muldiv", "instcombine", "cse", "memcpyopt", "dse", "heap2stack", "eqprop", "dce", "deadloop", "peel", "tagphi", "tagsplit", "heapfwd", "jump_thread", "cfg_simplify", "rewalk", "instcombine", "cse", "dce", "tre", "cfg_simplify", "compact"]
        }
    }
}

/// The rest of the pipeline, run by `optimize_module` only on functions that
/// survive inlining (in parallel, after dead functions are removed).
pub fn pipeline_late(level: OptLevel) -> &'static [&'static str] {
    match level {
        OptLevel::O0 => &[],
        OptLevel::O1 => &[
            "ro_args",
            "licm",
            "muldiv",
            "instcombine",
            "loop_loads",
            "cse",
            "memcpyopt",
            "dse",
            "ifconv",
            "eqprop",
            "jump_thread",
            // Not before threading, which needs what the edges of a switch say.
            "two_way_switches",
            "dce",
            "cfg_simplify",
            "loop_idiom",
            "rotate",
            "countdown",
            "promote",
            "dce",
            "cfg_simplify",
            "slice_cmp",
            "small_copy",
            "fsched",
            // Even O1 may inline an alwaysinline cleanup under a catch.
            "chain_resumes",
            "layout",
            "compact",
        ],
        OptLevel::O2 => &[
            "ro_args",
            // Inlining and the threading after it no longer need what the edges of a switch say.
            "two_way_switches",
            "licm",
            // `0..=n - 1` as `0..n` for the loop passes (before `rotate`).
            "incl_range",
            "coiv",
            "modiv",
            "muldiv",
            "instcombine",
            "loop_loads",
            "cse",
            "memcpyopt",
            "dse",
            "heap2stack",
            "heapfwd",
            // Inlining can expose iterator merges after the early threading
            // pipeline. Thread them before if-conversion obscures the loop
            // shape that the vectorizer recognizes.
            "jump_thread",
            "loop_unswitch",
            "byte_pred",
            "ifconv",
            "dce",
            "cfg_simplify",
            // On a clean CFG, and before versioning: a peeled dispatch is gone
            // from both copies of the loop, a versioned one from only one.
            "late_peel",
            "deadloop",
            "loop_loads",
            "range_version",
            "cfg_simplify",
            "loop_idiom",
            "loop_vectorize",
            "slp",
            "instcombine",
            // A value a trip stores for the next to load goes round in a
            // register (after the loop passes, which see the loads).
            "carry_store",
            "dce",
            // Lanes SLP leaves to `dce` no longer count as uses of the
            // carried parameters.
            "carry_lanes",
            "jump_thread",
            "branch_dup",
            "rotate",
            "countdown",
            // Rotated loops run their body at least once: what they keep
            // storing to one location is stored once on exit.
            "promote",
            "hoist_guards",
            "licm",
            // After the loop passes, which want the counters as they were.
            "poly_iv",
            "hoist",
            "bump",
            "sink",
            // Threading leaves values only dead paths used (the previous
            // contents of a word whose tag was rewritten, carried around a loop).
            "dce",
            "chain_resumes",
            "cfg_simplify",
            // Allocations that threading left alone with their free.
            "heap2stack",
            "slice_cmp",
            "small_copy",
            // After the last pass that looks at the shape of a sum.
            "reassoc",
            "fsched",
            "append_copy",
            "field_cursor",
            "pgo_switch_peel",
            "switch_branches",
            "eqprop",
            "jump_thread",
            "cfg_simplify",
            "dce",
            "twin_ranges",
            "merge_ends",
            "merge_tails",
            "tail_dup",
            "addr_sink",
            "layout",
            "late_sink",
            "compact",
        ],
        OptLevel::O3 => &[
            "ro_args",
            // Inlining and the threading after it no longer need what the edges of a switch say.
            "two_way_switches",
            "licm",
            // `0..=n - 1` as `0..n` for the loop passes (before `rotate`).
            "incl_range",
            "coiv",
            "modiv",
            "unroll",
            "cfg_simplify",
            "sroa",
            "muldiv",
            "instcombine",
            "cse",
            "memcpyopt",
            "dse",
            "heap2stack",
            "heapfwd",
            // Inlining can expose iterator merges after the early threading
            // pipeline. Thread them before if-conversion obscures the loop
            // shape that the vectorizer recognizes.
            "jump_thread",
            "loop_unswitch",
            "byte_pred",
            "ifconv",
            "dce",
            "cfg_simplify",
            // Re-run unroll for loops whose body shrank after sroa/cse/ifconv
            // (e.g. outer fixed-trip loops whose inner loop was unrolled above)
            // or whose bounds became constant after jump_thread/loop_unswitch.
            "unroll",
            "cfg_simplify",
            "deadloop",
            // Hoist invariant loads and version affine bounds checks BEFORE
            // idiom recognition, SIMD vectorization, and runtime unrolling so
            // the check-free clone can vectorize / turn into memcpy / unroll.
            "loop_loads",
            "range_version",
            "cfg_simplify",
            // Fills and SIMD get the loops they recognize as they are; scalar
            // unrolling takes those they decline.
            "loop_idiom",
            "loop_vectorize",
            "runroll",
            // Unrolling makes addresses constant only after the folds above;
            // promote the stack slots that became scalarizable.
            "sroa",
            "cfg_simplify",
            "late_peel",
            "instcombine",
            "licm",
            // After the loop passes, which look for the test in the header.
            "loop_loads",
            // A value a trip stores for the next to load goes round in a
            // register (after the loop passes, which see the loads).
            "carry_store",
            "cse",
            "memcpyopt",
            "dse",
            "heapfwd",
            "slp",
            "dce",
            "carry_lanes",
            "slp_pairs",
            "jump_thread",
            "branch_dup",
            "rotate",
            "countdown",
            // Rotated loops run their body at least once: what they keep
            // storing to one location is stored once on exit.
            "promote",
            "hoist_guards",
            "licm",
            // After the loop passes, which want the counters as they were.
            "poly_iv",
            "hoist",
            "bump",
            "sink",
            "guarded_args",
            "merge_steps",
            "scale_iv",
            // Threading leaves values only dead paths used (the previous
            // contents of a word whose tag was rewritten, carried around a loop).
            "dce",
            "chain_resumes",
            "cfg_simplify",
            // Allocations that threading left alone with their free.
            "heap2stack",
            "slice_cmp",
            "small_copy",
            // After the last pass that looks at the shape of a sum.
            "reassoc",
            "fsched",
            "append_copy",
            "field_cursor",
            "pgo_switch_peel",
            "switch_branches",
            "eqprop",
            "jump_thread",
            "cfg_simplify",
            "dce",
            "twin_ranges",
            "merge_ends",
            "merge_tails",
            "tail_dup",
            "bit_const_diamond",
            "late_path_tests",
            "flag_pairs",
            "packed_flags",
            "length_thread",
            "addr_sink",
            "layout",
            // Adds blocks to the order that the layout chose.
            "low_exit",
            // Fuse only after the original profiled CFG has chosen its
            // branch orientation. The pass removes a block but preserves
            // the existing order of all surviving blocks.
            "hot_mask_pairs",
            "late_sink",
            "return_const_sink",
            "compact",
        ],
    }
}

// ------------------------------------------------------------------ options

pub(crate) struct Options {
    pub verify_each: bool,
    /// `FORGE_POOL_REPORT=<file>`: append a line naming the phase and the
    /// function whenever a release build had to give a shared pool entry a
    /// copy of its own (see [`own_pool_entries`]).
    pub pool_report: Option<String>,
    pub disabled: Vec<String>,
    pub print_after: Option<String>,
    /// Only print functions whose name contains this (`FORGE_PRINT_FUNC`).
    pub print_func: Option<String>,
    pub time: bool,
    /// Base inlining threshold at O2/O3 (`FORGE_INLINE_THRESHOLD`, tuning).
    pub inline_threshold: Option<usize>,
    /// What a call that may unwind adds to the inlining cost of the body
    /// it is in (`FORGE_UNWIND_CALL_COST`, tuning).
    pub unwind_call_cost: Option<usize>,
    /// Largest callee a library's body takes, in a whole program, at a call
    /// its own crate could not inline (`FORGE_XCRATE_INLINE`, tuning; 0: none).
    pub xcrate_inline: Option<usize>,
    /// Run the vectorizers in the pipelines (default; `FORGE_VECTORIZE=0` disables).
    pub vectorize: bool,
    /// Charge shared inline copies against the caller's footprint budget
    /// (default; `FORGE_NO_INLINE_FOOTPRINT=1` disables).
    pub inline_footprint: bool,
    /// Copies of large shared bodies need a specialization benefit at O3
    /// (default; `FORGE_NO_INLINE_BENEFIT=1` disables).
    pub inline_benefit: bool,
    /// O3's tighter few-site inlining limits (default;
    /// `FORGE_NO_FEW_SITES_LIMIT=1` restores the wider ones).
    pub few_sites_limit: bool,
    /// Alias analysis computes the lower bounds of addresses for every
    /// pass, not only for LICM on a function with a loop pointer
    /// (`FORGE_ALIAS_LB_EAGER=1`, A/B checks).
    pub alias_lb_eager: bool,
    /// Sink the stores every predecessor of a join makes to the same place
    /// into the join (default; `FORGE_NO_STORE_SINK=1` disables).
    pub store_sink: bool,
    /// Merge identical anonymous data (disabled by `FORGE_NO_CONST_MERGE`).
    pub const_merge: bool,
    /// Inlining scopes the callee's slots that have no lifetime markers to
    /// the inlined body (default; `FORGE_NO_LIFETIMES=1` disables, as it
    /// disables the frontend's markers).
    pub lifetimes: bool,
    /// Move every constant test of a block param that only receives
    /// three-way comparisons (`Ordering`s) to its incoming edges, as
    /// compares of their operands (default; `FORGE_NO_THREEWAY_FOLD=1`
    /// disables, see `instcombine::fold_ord_params`).
    pub threeway_fold: bool,
    /// Skip redundant passes across fixpoint boundaries, DCE-only changes
    /// before CSE, and O3's post-loop-opt second scalar cleanup round when
    /// no loop transformation fired (default; `FORGE_NO_ADAPTIVE_PIPE=1`
    /// disables).
    pub adaptive_pipe: bool,
    /// Follow vtables and function pointers through joins, helper
    /// parameters and results (default; `FORGE_NO_DEVIRT=1` disables, see
    /// `devirt` and `ipcp`).
    pub devirt: bool,
    /// Lower dense constant-producing switches and equality chains to
    /// lookup tables or branchless arithmetic (default;
    /// `FORGE_NO_SWITCH_LUT=1` disables).
    pub switch_lut: bool,
    steps: [PipelineStep; PASSES.len()],
}

impl Options {
    pub(crate) fn prints(&self, func: &str) -> bool {
        self.print_func.as_deref().is_none_or(|p| func.contains(p))
    }
}

pub(crate) fn options() -> &'static Options {
    static O: OnceLock<Options> = OnceLock::new();
    O.get_or_init(|| {
        let env = |k: &str| std::env::var(k).ok().filter(|s| !s.is_empty());
        let disabled: Vec<String> = env("FORGE_OPT_DISABLE")
            .map(|s| s.split(',').map(|x| x.trim().to_string()).collect())
            .unwrap_or_default();
        let steps = std::array::from_fn(|i| {
            let name = PASSES[i].name;
            PipelineStep {
                requirement: Requirement::for_pass(name),
                enabled: !disabled.iter().any(|d| d == name),
                vectorizer: VECTORIZERS.contains(&name),
                shares_alias: alias::SHARING.contains(&name),
                adds_memop: matches!(name, "loop_idiom" | "loop_fill" | "append_copy"),
                adds_loop: name == "tre",
                invalidates_flags: name == "instcombine",
                may_drop_loop: matches!(name, "cfg_simplify" | "deadloop" | "unroll" | "loop_idiom" | "loop_vectorize" | "rewalk" | "coiv"),
                idempotent: matches!(name, "dce" | "cfg_simplify" | "sroa" | "instcombine"),
                is_dce: name == "dce",
                is_cse: name == "cse",
                is_compact: name == "compact",
                is_loop_xform: matches!(name, "unroll" | "loop_idiom" | "loop_vectorize" | "runroll" | "range_version"),
                is_loop_vectorize: name == "loop_vectorize",
                is_promote: name == "promote",
                is_ifconv: matches!(name, "ifconv" | "byte_pred"),
                is_runroll: name == "runroll",
                is_slp: name == "slp",
                is_cfg_simplify: name == "cfg_simplify",
                is_sroa: name == "sroa",
                is_jump_thread: name == "jump_thread",
                is_memcpyopt: name == "memcpyopt",
                is_dse: name == "dse",
                is_heap2stack: name == "heap2stack",
                is_heapfwd: name == "heapfwd",
                dirties_slots: !matches!(
                    name,
                    "ro_args" | "dse" | "fsched" | "reassoc" | "poly_iv" | "scale_iv"
                        | "layout" | "compact" | "coiv" | "modiv" | "hoist" | "sink"
                        | "bump" | "rotate" | "countdown" | "branch_dup" | "slp" | "slp_pairs" | "carry_lanes"
                ),
                dirties_thread: !matches!(
                    name,
                    "ro_args" | "dce" | "dse" | "memcpyopt" | "heap2stack" | "heapfwd"
                        | "fsched" | "reassoc" | "layout" | "compact" | "hoist" | "sink"
                        | "bump" | "rotate" | "countdown" | "branch_dup" | "slp" | "slp_pairs" | "carry_lanes"
                        | "small_copy" | "slice_cmp"
                ),
                dirties_mem: !matches!(
                    name,
                    "ro_args" | "coiv" | "modiv" | "poly_iv" | "scale_iv" | "hoist" | "sink" | "bump" | "rotate" | "countdown"
                        | "branch_dup" | "slp" | "slp_pairs" | "carry_lanes" | "fsched" | "reassoc" | "layout"
                        | "compact" | "chain_resumes" | "pgo_switch_peel" | "switch_branches" | "twin_ranges" | "merge_ends"
                        | "merge_tails" | "slice_cmp" | "append_copy"
                        | "field_cursor"
                ),
                dirties_heap: !matches!(
                    name,
                    "ro_args" | "dse" | "coiv" | "modiv" | "poly_iv" | "scale_iv" | "hoist" | "sink" | "bump" | "rotate" | "countdown"
                        | "branch_dup" | "slp" | "slp_pairs" | "carry_lanes" | "fsched" | "reassoc" | "layout"
                        | "compact" | "chain_resumes" | "pgo_switch_peel" | "switch_branches" | "twin_ranges" | "merge_ends"
                        | "merge_tails" | "slice_cmp" | "small_copy" | "append_copy"
                        | "field_cursor"
                ),
                reads_attrs: matches!(
                    name,
                    "cse" | "memcpyopt" | "dse" | "heap2stack" | "heapfwd" | "licm" | "hoist_guards"
                        | "append_copy" | "rewalk" | "slp" | "tagphi" | "loop_vectorize" | "cfg_simplify"
                ),
                cfg_preserving: matches!(
                    name,
                    "ro_args" | "dce" | "dse" | "fsched" | "reassoc"
                        | "memcpyopt" | "heapfwd" | "modiv" | "poly_iv" | "scale_iv"
                        | "slp" | "slp_pairs" | "carry_lanes" | "hoist" | "sink" | "tagphi"
                        | "sroa" | "instcombine" | "cse" | "licm" | "countdown"
                ),
                cfg_read_first: matches!(
                    name,
                    "cse" | "licm" | "deadloop" | "unroll" | "runroll" | "rotate"
                        | "loop_loads" | "carry_store" | "bump" | "hoist" | "sink" | "heap2stack" | "heapfwd"
                        | "memcpyopt" | "slp" | "carry_lanes" | "tagsplit" | "peel" | "rewalk" | "layout"
                ),
                compact_preserving: matches!(name, "layout" | "ro_args"),
                stage_d_kind: match name {
                    "sroa" => 1,
                    "instcombine" => 2,
                    "cse" => 3,
                    "memcpyopt" | "dse" | "heapfwd" => 4,
                    _ => 0,
                },
            }
        });
        Options {
            verify_each: env("FORGE_VERIFY_EACH_PASS").is_some_and(|s| s != "0"),
            pool_report: env("FORGE_POOL_REPORT"),
            disabled,
            print_after: env("FORGE_PRINT_AFTER"),
            print_func: env("FORGE_PRINT_FUNC"),
            time: env("FORGE_OPT_TIME").is_some_and(|s| s != "0"),
            inline_threshold: env("FORGE_INLINE_THRESHOLD").and_then(|s| s.parse().ok()),
            unwind_call_cost: env("FORGE_UNWIND_CALL_COST").and_then(|s| s.parse().ok()),
            xcrate_inline: env("FORGE_XCRATE_INLINE").and_then(|s| s.parse().ok()),
            vectorize: env("FORGE_VECTORIZE").is_none_or(|s| s != "0"),
            inline_footprint: env("FORGE_NO_INLINE_FOOTPRINT").is_none_or(|s| s == "0"),
            inline_benefit: env("FORGE_NO_INLINE_BENEFIT").is_none_or(|s| s == "0"),
            few_sites_limit: env("FORGE_NO_FEW_SITES_LIMIT").is_none_or(|s| s == "0"),
            alias_lb_eager: env("FORGE_ALIAS_LB_EAGER").is_some_and(|s| s != "0"),
            store_sink: env("FORGE_NO_STORE_SINK").is_none_or(|s| s == "0"),
            const_merge: env("FORGE_NO_CONST_MERGE").is_none_or(|s| s == "0"),
            lifetimes: env("FORGE_NO_LIFETIMES").is_none_or(|s| s == "0"),
            threeway_fold: env("FORGE_NO_THREEWAY_FOLD").is_none_or(|s| s == "0"),
            adaptive_pipe: env("FORGE_NO_ADAPTIVE_PIPE").is_none_or(|s| s == "0"),
            devirt: env("FORGE_NO_DEVIRT").is_none_or(|s| s == "0"),
            switch_lut: env("FORGE_NO_SWITCH_LUT").is_none_or(|s| s == "0"),
            steps,
        }
    })
}

static PASS_NANOS: [AtomicU64; PASSES.len()] = [const { AtomicU64::new(0) }; PASSES.len()];
static PASS_RUNS: [AtomicU64; PASSES.len()] = [const { AtomicU64::new(0) }; PASSES.len()];
/// Time and count of the runs that changed nothing (what a cheaper
/// "nothing to do" check could save).
static PASS_IDLE_NANOS: [AtomicU64; PASSES.len()] = [const { AtomicU64::new(0) }; PASSES.len()];
static PASS_IDLE_RUNS: [AtomicU64; PASSES.len()] = [const { AtomicU64::new(0) }; PASSES.len()];
pub(crate) static INLINE_NANOS: AtomicU64 = AtomicU64::new(0);
/// Time in `fnattr`: per-function summaries, and the module-wide solve.
pub(crate) static FNATTR_NANOS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Time in `argfacts`: the pointer facts parameters get from their callers.
pub(crate) static ARGFACTS_NANOS: AtomicU64 = AtomicU64::new(0);
pub(crate) static PIPELINE_INSTS: AtomicU64 = AtomicU64::new(0);

/// Runs one named pass with the debugging hooks (verify / print / timing).
pub fn run_pass(name: &str, func: &mut Function, cx: &PassCtx) -> bool {
    let opts = options();
    if opts.disabled.iter().any(|d| d == name) {
        return false;
    }
    let idx = pass_index(name);
    let step = opts.steps[idx];
    // A nested `run_pass` inside a non-`cfg_preserving` outer pass (such as
    // `ifconv`, `peel`, or `unswitch`) may run after the outer pass already
    // mutated `func`'s CFG; drop any pre-mutation cached CFG so a no-op
    // sub-pass cannot promote a stale `cached = true` into `fast = true`.
    util::pipe_fast_mark_cfg_dirty();
    util::pipe_fast_before_pass(step.cfg_preserving, step.cfg_read_first);
    let changed = run_pass_at(idx, func, cx, opts, Some(PASSES[idx].run), cx.decls.unwind, cx.decls.unwind);
    util::pipe_fast_after_pass(func, PASSES[idx].name, changed, step.cfg_preserving, step.is_compact);
    // And the outer pass may change it again before it asks for the analyses.
    util::pipe_fast_mark_cfg_dirty();
    changed
}

fn pass_index(name: &str) -> usize {
    PASSES.iter().position(|p| p.name == name).unwrap_or_else(|| panic!("unknown pass {name}"))
}

/// Resolve the built-in plans once per process, rather than looking up each
/// pass name for every function.
pub(crate) fn pipeline_indices(level: OptLevel) -> (&'static [usize], &'static [usize]) {
    type Plans = [(Vec<usize>, Vec<usize>); 4];
    static PLANS: OnceLock<Plans> = OnceLock::new();
    let plans = PLANS.get_or_init(|| {
        [OptLevel::O0, OptLevel::O1, OptLevel::O2, OptLevel::O3].map(|level| {
            let indices = |names: &[&str]| names.iter().map(|name| pass_index(name)).collect();
            (indices(pipeline_early(level)), indices(pipeline_late(level)))
        })
    });
    let (early, late) = &plans[level as usize];
    (early, late)
}

/// Passes that copy code to run faster (a loop's first turn, a tag's
/// cases, a branch's tail, inline compares and copies): left out of both
/// halves of the pipeline under `-Copt-level=s`/`z`
/// ([`InlinePolicy::size_level`] above 0), where a smaller binary is the
/// point (wasm32 modules most of all, whose `memcmp`/`memory.copy` are a
/// call or one instruction).
pub const SIZE_SKIPPED: &[&str] = &["peel", "late_peel", "tagsplit", "branch_dup", "slice_cmp", "small_copy", "loop_unswitch", "pgo_switch_peel", "tail_dup"];

/// [`pipeline_early`] or [`pipeline_late`] for a size level: without
/// [`SIZE_SKIPPED`] when it is above 0.
pub fn pipeline_sized(names: &'static [&'static str], size_level: u8) -> Vec<&'static str> {
    names.iter().copied().filter(|n| size_level == 0 || !SIZE_SKIPPED.contains(n)).collect()
}

/// [`pipeline_indices`] for a size level (see [`pipeline_sized`]). A size
/// level above 0 also leaves out the vectorizers ([`VECTORIZERS`]): a
/// vectorized loop keeps its scalar loop for the remainder and adds the
/// checks that choose between them, and `-Copt-level=s`/`z` code is sized,
/// not timed (on wasm32, SIMD128 code is wider than the scalar loop it
/// replaces as well). LLVM vectorizes at `-Os` only the loops that need
/// neither, and none at `-Oz`.
pub(crate) fn pipeline_indices_sized(level: OptLevel, size_level: u8) -> (&'static [usize], &'static [usize]) {
    if size_level == 0 {
        return pipeline_indices(level);
    }
    type Plans = [(Vec<usize>, Vec<usize>); 4];
    static PLANS: OnceLock<Plans> = OnceLock::new();
    let plans = PLANS.get_or_init(|| {
        [OptLevel::O0, OptLevel::O1, OptLevel::O2, OptLevel::O3].map(|level| {
            let indices = |names: &'static [&'static str]| {
                pipeline_sized(names, 1).into_iter().filter(|n| !VECTORIZERS.contains(n)).map(pass_index).collect()
            };
            (indices(pipeline_early(level)), indices(pipeline_late(level)))
        })
    });
    let (early, late) = &plans[level as usize];
    (early, late)
}

/// [`run_pass`] of `PASSES[idx]`, known to be enabled.
fn run_pass_at(
    idx: usize,
    func: &mut Function,
    cx: &PassCtx,
    opts: &Options,
    run: Option<PassFn>,
    force_invoke_check: bool,
    may_have_invoke: bool,
) -> bool {
    let name = PASSES[idx].name;
    if run.is_some() {
        own_pass_input(func, name, cx.decls);
        LAST_PHASE.with(|c| c.set(name));
    }
    let t0 = opts.time.then(Instant::now);
    let mut changed = run.is_some_and(|run| run(func, cx));
    // Instructions a pass left after an invoking call run on the normal
    // edge only: give them their block, so that the next pass does not
    // take their values for available on the unwind path. `compact` only
    // renumbers what is there: it moves no instruction past an invoke.
    if (force_invoke_check || (changed && may_have_invoke && !opts.steps[idx].is_compact))
        && forge_ir::unwind::has_invoke_tail(func)
        && forge_ir::unwind::split_invoke_tails(func)
    {
        util::pipe_fast_mark_cfg_dirty();
        changed = true;
    }
    if let Some(t0) = t0 {
        let ns = t0.elapsed().as_nanos() as u64;
        PASS_NANOS[idx].fetch_add(ns, Ordering::Relaxed);
        PASS_RUNS[idx].fetch_add(1, Ordering::Relaxed);
        if !changed {
            PASS_IDLE_NANOS[idx].fetch_add(ns, Ordering::Relaxed);
            PASS_IDLE_RUNS[idx].fetch_add(1, Ordering::Relaxed);
        }
    }
    if opts.print_after.as_deref().is_some_and(|p| p == name || p == "all") && opts.prints(&func.name) {
        eprintln!("; after {name}\n{}", forge_ir::print::function_to_string(func, Some(cx.decls)));
    }
    // Release builds give the next pass's input owners instead
    // (`own_pass_input`), and the pipeline's output ([`run_pipeline`]).
    if changed && pool_checks_strict() {
        own_pool_entries(func, name, cx.decls);
    }
    if verify_after_each_pass(opts.verify_each) {
        if let Some((b, i, v)) = util::find_aliased_operand(func) {
            panic!("forge-opt: pass `{name}` left aliased operand {v} in {i} ({b}) of {}", func.name);
        }
        if let Err(e) = forge_ir::verify::verify_function(func, Some(cx.decls)) {
            panic!(
                "forge-opt: pass `{name}` produced invalid IR: {e}\n{}",
                forge_ir::print::function_to_string(func, Some(cx.decls))
            );
        }
    }
    changed
}

/// Pool ownership (`forge_ir::verify::check_pool_ownership`) after `phase`
/// changed `func`: no two laid-out instructions share an operand list or a
/// switch table, so the next pass may rewrite either in place
/// ([`Function::map_args`], [`Function::for_each_dest_mut`], [`util::edge_mut`])
/// without changing the other. Debug builds and `FORGE_VERIFY_EACH_PASS`
/// panic naming the phase that left a shared entry (every creator gives
/// copies their own lists, see [`Function::copy_inst_data`]); release
/// builds give such an entry a private copy, which leaves every operand's
/// value unchanged (`wave28_pools_no_sharing.lean`:
/// `unshare_preserves_denote`, `unshare2_preserves_denote`).
pub(crate) fn own_pool_entries(func: &mut Function, phase: &'static str, decls: &ModuleDecls) {
    if pool_checks_strict() {
        if let Some(msg) = func.first_shared_pool_entry() {
            panic!(
                "forge-opt: `{phase}` left a shared pool entry in {}: {msg}\n{}",
                func.name,
                forge_ir::print::function_to_string(func, Some(decls))
            );
        }
    } else {
        repair_pool_entries(func, phase);
    }
    LAST_PHASE.with(|c| c.set(phase));
}

/// Pool ownership of what `what` (a pass, or a pipeline) is about to
/// rewrite. Everything that feeds a pass or a pipeline was made by this
/// crate (a pass may run another one in its body: `loop_unswitch` and
/// `peel` run `cfg_simplify`, `loop_vectorize` runs `instcombine`; inlining
/// and the module phases feed pipelines), so debug builds and
/// `FORGE_VERIFY_EACH_PASS` panic, naming the last phase that ran on this
/// thread. Release builds give every shared entry a copy of its own, so no
/// pass ever rewrites a list or a table another instruction reads. Input
/// from outside goes through [`own_external_input`] first.
pub(crate) fn own_pass_input(func: &mut Function, what: &str, decls: &ModuleDecls) {
    if pool_checks_strict() {
        if let Some(msg) = func.first_shared_pool_entry() {
            panic!(
                "forge-opt: {what} was handed a shared pool entry in {} (last phase on this thread: `{}`): {msg}\n{}",
                func.name,
                LAST_PHASE.with(|c| c.get()),
                forge_ir::print::function_to_string(func, Some(decls))
            );
        }
    } else {
        repair_pool_entries(func, what);
    }
}

/// Gives every shared pool entry of a body from outside the optimizer (the
/// frontend's, a reader's: [`optimize_module`] and friends,
/// [`inline::optimize_module_staged`] and [`optimize_function`] call it on
/// their input) a private copy, in every
/// build; such input need not have been checked. The values every operand
/// reads are unchanged (`wave28_pools_no_sharing.lean`:
/// `unshare2_preserves_denote`, `unshare2_owned`). The binary and wire
/// readers and the body cache repair what they decode the same way.
pub(crate) fn own_external_input(func: &mut Function, phase: &str) {
    repair_pool_entries(func, phase);
}

/// [`own_external_input`] on every body of `module`: the public module
/// entries ([`optimize_module`] and friends, [`inline::optimize_module_staged`]
/// and its wrappers) call it first.
pub(crate) fn own_module_input(module: &mut Module) {
    for f in module.bodies.iter_mut().flatten() {
        own_external_input(f, "module input");
    }
}

fn pool_checks_strict() -> bool {
    cfg!(debug_assertions) || options().verify_each
}

#[cfg(test)]
thread_local! {
    /// This thread's override of `FORGE_VERIFY_EACH_PASS` for
    /// [`run_pass_at`] (see [`TestVerifyEach`]).
    static TEST_VERIFY_EACH: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Overrides `FORGE_VERIFY_EACH_PASS` for this thread's [`run_pass_at`]
/// calls until dropped: on for a test that must verify after every pass
/// whatever the environment, off for one whose input breaks the verifier
/// on purpose.
#[cfg(test)]
pub(crate) struct TestVerifyEach(Option<bool>);

#[cfg(test)]
impl TestVerifyEach {
    pub(crate) fn set(on: bool) -> Self {
        Self(TEST_VERIFY_EACH.with(|c| c.replace(Some(on))))
    }
}

#[cfg(test)]
impl Drop for TestVerifyEach {
    fn drop(&mut self) {
        TEST_VERIFY_EACH.with(|c| c.set(self.0));
    }
}

/// Whether [`run_pass_at`] verifies its pass's output: `FORGE_VERIFY_EACH_PASS`
/// (`env`), unless a test overrides it ([`TestVerifyEach`]).
#[inline]
fn verify_after_each_pass(env: bool) -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_VERIFY_EACH.with(|c| c.get()) {
        return on;
    }
    env
}

#[cfg(test)]
thread_local! {
    /// Repairs made on this thread: a creator test asserts that a pass,
    /// release builds included (which repair instead of panicking), needed
    /// none.
    pub(crate) static POOL_REPAIRS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

thread_local! {
    /// The last pass or module phase that ran on this thread, for
    /// `FORGE_POOL_REPORT` lines and the pool-ownership panics.
    static LAST_PHASE: std::cell::Cell<&'static str> = const { std::cell::Cell::new("-") };
}

/// Unshares `func`'s pool entries; with `FORGE_POOL_REPORT=<file>`, appends
/// `phase<TAB>function<TAB>last phase` for every repair, as one write (so
/// the lines of parallel workers do not interleave).
fn repair_pool_entries(func: &mut Function, phase: &str) {
    let repaired = func.unshare_pool_entries();
    #[cfg(test)]
    if repaired {
        POOL_REPAIRS.with(|c| c.set(c.get() + 1));
    }
    if repaired
        && let Some(path) = &options().pool_report
    {
        use std::io::Write;
        let line = format!("{phase}\t{}\t{}\n", func.name, LAST_PHASE.with(|c| c.get()));
        if let Ok(mut out) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
            let _ = out.write_all(line.as_bytes());
        }
    }
}

/// [`own_pool_entries`] on every body of `module` after a module phase.
pub(crate) fn own_module_pool_entries(module: &mut Module, phase: &'static str) {
    let decls = &module.decls;
    for f in module.bodies.iter_mut().flatten() {
        own_pool_entries(f, phase, decls);
    }
}

/// Runs a list of passes in order. A pass is skipped when it already ran
/// without changing anything and no pass changed the function since
/// (passes are deterministic, so this is exactly equivalent).
pub fn run_passes(names: &[&str], func: &mut Function, cx: &PassCtx) {
    run_pass_indices(names.iter().map(|name| pass_index(name)), func, cx);
}

pub(crate) fn attrs_pass_mask() -> PassMask {
    let opts = options();
    let mut mask: PassMask = 0;
    for (idx, step) in opts.steps.iter().enumerate() {
        if step.reads_attrs {
            mask |= 1 << idx;
        }
    }
    mask
}

/// Imported pre-optimized bodies do not carry the full clean mask.
pub(crate) fn imported_clean_mask(level: OptLevel, has_invoke: bool) -> PassMask {
    if level >= OptLevel::O1 && !has_invoke {
        1 << pass_index("cfg_simplify")
    } else {
        0
    }
}

pub(crate) fn run_pass_indices(indices: impl IntoIterator<Item = usize, IntoIter: Clone>, func: &mut Function, cx: &PassCtx) {
    let opts = options();
    run_pipeline(indices, func, cx, opts, &opts.steps, 0);
}

pub(crate) fn run_pass_indices_with_clean(
    indices: impl IntoIterator<Item = usize, IntoIter: Clone>,
    func: &mut Function,
    cx: &PassCtx,
    initial_clean: PassMask,
) -> PassMask {
    let opts = options();
    run_pipeline(indices, func, cx, opts, &opts.steps, initial_clean)
}

/// Whether `v` is the address of a stack slot, or a step from one. A few
/// steps only: the chains are short, and unreachable code may hold cycles.
fn is_slot_addr(f: &Function, mut v: Value) -> bool {
    for _ in 0..8 {
        v = match f.value_inst_data(v) {
            Some(InstData::StackAddr { .. }) => return true,
            Some(&InstData::Unary { op: UnaryOp::NonNull | UnaryOp::Bitcast, arg, .. }) => arg,
            Some(&InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub, args: [x, y] }) => {
                if f.iconst_value(x).is_some() { y } else { x }
            }
            _ => return false,
        };
    }
    false
}

/// How many times `f` hands the address of a stack slot to a call, stores
/// it or passes it to a block: the uses that make `sroa` keep a slot in
/// memory. One walk over the instructions, without allocating.
fn count_slot_escapes(f: &Function) -> usize {
    let mut n = 0;
    for &b in &f.layout {
        for &i in f.block_insts(b) {
            match *f.inst(i) {
                InstData::Store { value, .. } | InstData::AtomicStore { value, .. } => n += usize::from(is_slot_addr(f, value)),
                InstData::Call { .. }
                | InstData::CallIndirect { .. }
                | InstData::Jump { .. }
                | InstData::Brif { .. }
                | InstData::Switch { .. }
                | InstData::Invoke { .. } => f.for_each_arg(i, |v| n += usize::from(is_slot_addr(f, v))),
                _ => {}
            }
        }
    }
    n
}

fn run_pipeline(
    indices: impl IntoIterator<Item = usize, IntoIter: Clone>,
    func: &mut Function,
    cx: &PassCtx,
    opts: &Options,
    steps: &[PipelineStep; PASSES.len()],
    initial_clean: PassMask,
) -> PassMask {
    if opts.time {
        PIPELINE_INSTS.fetch_add(func.num_live_insts() as u64, Ordering::Relaxed);
    }
    own_pass_input(func, "a pipeline", cx.decls);
    let mut epoch = 0u32;
    let mut non_dce_epoch = 0u32;
    let mut cse_clean_non_dce = u32::MAX;
    let mut cfg_epoch = 0u32;
    let mut cfg_clean_epoch = u32::MAX;
    let mut compact_epoch = 0u32;
    let mut compact_clean_epoch = u32::MAX;
    let mut slot_epoch = 0u32;
    let mut slot_clean_epoch = u32::MAX;
    let mut thread_epoch = 0u32;
    let mut thread_clean_epoch = u32::MAX;
    let mut mem_epoch = 0u32;
    let mut memcpyopt_clean_epoch = u32::MAX;
    let mut dse_clean_epoch = u32::MAX;
    let mut heap_epoch = 0u32;
    let mut heap2stack_clean_epoch = u32::MAX;
    let mut heapfwd_clean_epoch = u32::MAX;
    let mut clean_at = [u32::MAX; PASSES.len()];
    let mut noop_at = [u32::MAX; PASSES.len()];
    let mut cached_flags: Option<FuncFlags> = None;
    // wasm32 vectorizes only with `simd128` enabled (`ModuleDecls::wasm_simd`).
    let vectorize = (!cx.decls.ptr_32 || cx.decls.wasm_simd()) && VECTORIZE_OVERRIDE.with(|o| o.get()).unwrap_or(opts.vectorize);
    let adaptive = opts.adaptive_pipe;
    if adaptive && initial_clean != 0 {
        let mut bits = initial_clean;
        while bits != 0 {
            let idx = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            clean_at[idx] = 0;
            noop_at[idx] = 0;
            if steps[idx].is_cse {
                cse_clean_non_dce = 0;
            }
            if steps[idx].is_cfg_simplify {
                cfg_clean_epoch = 0;
            }
            if steps[idx].is_compact {
                compact_clean_epoch = 0;
            }
            if steps[idx].is_sroa {
                slot_clean_epoch = 0;
            }
            if steps[idx].is_jump_thread {
                thread_clean_epoch = 0;
            }
            if steps[idx].is_memcpyopt {
                memcpyopt_clean_epoch = 0;
            }
            if steps[idx].is_dse {
                dse_clean_epoch = 0;
            }
            if steps[idx].is_heap2stack {
                heap2stack_clean_epoch = 0;
            }
            if steps[idx].is_heapfwd {
                heapfwd_clean_epoch = 0;
            }
        }
    }
    let report_skipped = opts.time || opts.verify_each || opts.print_after.is_some();
    // Incoming IR can still have invoke tails. Once a step checks them,
    // a gated pass cannot create any new ones.
    let mut check_incoming_invoke_tails = cx.decls.unwind;
    let mut in_stage_d = false;
    let mut loop_xform_changed = false;
    let mut ifconv_changed = false;
    let mut stage_d_changed = false;
    // `heap2stack` made a slot of an allocation since the last `sroa`. Its
    // own cleanup runs `sroa` before `instcombine` folds the tests of the
    // allocation's address (`brif`, `nonnull`), which keep the slot in
    // memory: the `sroa` and `instcombine` after the loop transforms are
    // where it is promoted (`Box::new` in a loop's preheader, then a load
    // and a store of the box on every iteration).
    //
    // Also set when a pass removes a use that let the address of a slot
    // escape since the last `sroa` (`instcombine` folds the `memcmp` of a
    // `str::split` iterator's needle once its length is a constant): the
    // slot that `sroa` had to keep in memory may be promoted now.
    let mut new_slots = false;
    // Whether an `sroa` after the loop transforms is still to come for the
    // slots the last one left, and how many uses let them escape (counted
    // before the first pass that could remove one).
    let mut watch_escapes = false;
    let mut slot_escapes: Option<usize> = None;
    // Alias facts are shared between steps of this pipeline only.
    struct Sharing;
    impl Drop for Sharing {
        fn drop(&mut self) {
            alias::share(false);
        }
    }
    let _sharing = Sharing;
    if func.has_aliases() {
        util::resolve_aliases(func);
    }
    let _pipe_fast = util::pipe_fast_enter(func, true);
    let mut loop_vectorize_ran = false;
    let mut indices = indices.into_iter();
    while let Some(idx) = indices.next() {
        let step = steps[idx];
        if step.is_slp {
            in_stage_d = false;
        }
        if adaptive && step.is_sroa {
            watch_escapes = !func.slots.is_empty() && indices.clone().any(|i| steps[i].is_runroll);
            slot_escapes = None;
        }
        let mark_stage_d = step.is_runroll;
        if !vectorize && step.vectorizer {
            if mark_stage_d {
                in_stage_d = true;
            }
            continue;
        }
        if adaptive {
            if in_stage_d && !loop_xform_changed {
                let skip = match step.stage_d_kind {
                    1 => !new_slots,
                    2 => !ifconv_changed && !new_slots && !stage_d_changed,
                    3 => !ifconv_changed && !stage_d_changed,
                    4 => !stage_d_changed,
                    _ => false,
                };
                if skip {
                    continue;
                }
            }
            if step.is_cse && cse_clean_non_dce == non_dce_epoch {
                continue;
            }
            if step.is_cfg_simplify && cfg_clean_epoch == cfg_epoch {
                continue;
            }
            if step.is_compact && compact_clean_epoch == compact_epoch {
                continue;
            }
            if step.is_sroa && slot_clean_epoch == slot_epoch {
                continue;
            }
            if step.is_jump_thread && thread_clean_epoch == thread_epoch {
                continue;
            }
            if step.is_memcpyopt && memcpyopt_clean_epoch == mem_epoch {
                continue;
            }
            if step.is_dse && dse_clean_epoch == mem_epoch {
                continue;
            }
            if step.is_heap2stack && heap2stack_clean_epoch == heap_epoch {
                continue;
            }
            if step.is_heapfwd && heapfwd_clean_epoch == heap_epoch {
                continue;
            }
        }
        if clean_at[idx] == epoch {
            if mark_stage_d {
                in_stage_d = true;
            }
            continue;
        }
        if !step.enabled {
            clean_at[idx] = epoch;
            if mark_stage_d {
                in_stage_d = true;
            }
            continue;
        }
        let run_body = !step.requirement.quick_reject(func, cx) && {
            let flags = step.requirement.needs_flags().then(|| {
                *cached_flags.get_or_insert_with(|| FuncFlags::compute(func, cx))
            });
            step.requirement.met(func, cx, flags)
        };
        if !run_body && !check_incoming_invoke_tails && !report_skipped {
            clean_at[idx] = epoch;
            noop_at[idx] = epoch;
            if mark_stage_d {
                in_stage_d = true;
            }
            continue;
        }
        if watch_escapes && !step.is_sroa && slot_escapes.is_none() {
            slot_escapes = Some(count_slot_escapes(func));
        }
        alias::share(step.shares_alias);
        let made = (func.values.len(), func.insts.len());
        let dce_cfg_sig = if adaptive && step.is_dce && cfg_clean_epoch == cfg_epoch {
            let mut params = 0usize;
            let mut single = 0usize;
            for &b in &func.layout {
                params += func.blocks[b.index()].params.len();
                single += usize::from(func.blocks[b.index()].insts.len() <= 1);
            }
            Some((params, single))
        } else {
            None
        };
        let force_invoke = cx.decls.unwind && check_incoming_invoke_tails;
        let may_have_invoke = cx.decls.unwind && cached_flags.is_none_or(|fl| fl.has(FuncFlags::INVOKE));
        check_incoming_invoke_tails = false;
        util::pipe_fast_before_pass(step.cfg_preserving, step.cfg_read_first);
        // Only a pipeline that actually ran loop_vectorize may retry it.
        // This also respects size pipelines, disabled passes and target features.
        loop_vectorize_ran |= step.is_loop_vectorize && run_body;
        let run = if step.is_promote && loop_vectorize_ran { promote::run_after_vectorize } else { PASSES[idx].run };
        let pass_changed = run_pass_at(idx, func, cx, opts, run_body.then_some(run), force_invoke, may_have_invoke);
        util::pipe_fast_after_pass(func, PASSES[idx].name, pass_changed, step.cfg_preserving, step.is_compact);
        if pass_changed {
            if step.is_compact {
                // Compacting only renumbers live arenas and drops dead entries;
                // it cannot expose new rewrites for other passes.
                clean_at[idx] = epoch;
                noop_at[idx] = epoch;
                compact_clean_epoch = compact_epoch;
                alias::share(false);
            } else {
                epoch += 1;
                if !step.is_dce {
                    non_dce_epoch += 1;
                    cfg_epoch += 1;
                } else if let Some((params_before, single_before)) = dce_cfg_sig {
                    let mut params = 0usize;
                    let mut single = 0usize;
                    for &b in &func.layout {
                        params += func.blocks[b.index()].params.len();
                        single += usize::from(func.blocks[b.index()].insts.len() <= 1);
                    }
                    if params != params_before || single != single_before {
                        cfg_epoch += 1;
                    }
                } else {
                    cfg_epoch += 1;
                }
                if !step.compact_preserving {
                    compact_epoch += 1;
                }
                if step.dirties_slots {
                    slot_epoch += 1;
                }
                if step.dirties_thread {
                    thread_epoch += 1;
                }
                if step.dirties_mem {
                    mem_epoch += 1;
                }
                if step.dirties_heap {
                    heap_epoch += 1;
                }
                if adaptive && step.idempotent {
                    clean_at[idx] = epoch;
                }
                if step.is_cse {
                    cse_clean_non_dce = non_dce_epoch;
                }
                if step.is_cfg_simplify {
                    cfg_clean_epoch = cfg_epoch;
                }
                if step.is_sroa {
                    slot_clean_epoch = slot_epoch;
                }
                if step.is_loop_xform {
                    loop_xform_changed = true;
                }
                if step.is_ifconv {
                    ifconv_changed = true;
                }
                if step.is_heap2stack && !func.slots.is_empty() {
                    new_slots = true;
                } else if step.is_sroa {
                    new_slots = false;
                } else if watch_escapes
                    && !new_slots
                    && !loop_xform_changed
                    && let Some(before) = slot_escapes.filter(|&n| n > 0)
                {
                    let left = count_slot_escapes(func);
                    if left < before {
                        new_slots = true;
                        // Whatever the pass is said to leave alone.
                        slot_epoch += 1;
                    }
                    slot_escapes = Some(left);
                }
                if in_stage_d {
                    stage_d_changed = true;
                }
                alias::share(false);
                if step.invalidates_flags {
                    // Devirtualization can expose direct allocator or memcmp calls,
                    // which only happens when a CallIndirect was present.
                    if cached_flags.is_some_and(|fl| fl.has(FuncFlags::CALL_INDIRECT)) {
                        cached_flags = None;
                    }
                } else if let Some(fl) = &mut cached_flags {
                    if step.adds_memop {
                        fl.0 |= FuncFlags::MEMOP | FuncFlags::MEMCOPY | FuncFlags::STORE;
                    }
                    if step.adds_loop {
                        fl.0 |= FuncFlags::LOOP;
                    }
                    if step.may_drop_loop && fl.has(FuncFlags::LOOP) && (func.layout.len() < 2 || !util::may_have_loops(func)) {
                        fl.0 &= !FuncFlags::LOOP;
                    }
                }
            }
        } else {
            clean_at[idx] = epoch;
            noop_at[idx] = epoch;
            if step.is_cse {
                cse_clean_non_dce = non_dce_epoch;
            }
            if step.is_cfg_simplify {
                cfg_clean_epoch = cfg_epoch;
            }
            if step.is_compact {
                compact_clean_epoch = compact_epoch;
            }
            if step.is_sroa {
                slot_clean_epoch = slot_epoch;
                new_slots = false;
            }
            if step.is_jump_thread {
                thread_clean_epoch = thread_epoch;
            }
            if step.is_memcpyopt {
                memcpyopt_clean_epoch = mem_epoch;
            }
            if step.is_dse {
                dse_clean_epoch = mem_epoch;
            }
            if step.is_heap2stack {
                heap2stack_clean_epoch = heap_epoch;
            }
            if step.is_heapfwd {
                heapfwd_clean_epoch = heap_epoch;
            }
            // (Instructions made and left unused are no reported change.)
            if !step.is_compact && made != (func.values.len(), func.insts.len()) {
                compact_epoch += 1;
                alias::share(false);
            }
        }
        if mark_stage_d {
            in_stage_d = true;
        }
    }
    let mut out_clean: PassMask = 0;
    if adaptive {
        for (idx, step) in steps.iter().enumerate() {
            if noop_at[idx] == epoch
                || (step.idempotent && clean_at[idx] == epoch)
                || (step.is_cse && cse_clean_non_dce == non_dce_epoch)
                || (step.is_cfg_simplify && cfg_clean_epoch == cfg_epoch)
                || (step.is_compact && compact_clean_epoch == compact_epoch)
                || (step.is_sroa && slot_clean_epoch == slot_epoch)
                || (step.is_jump_thread && thread_clean_epoch == thread_epoch)
                || (step.is_memcpyopt && memcpyopt_clean_epoch == mem_epoch)
                || (step.is_dse && dse_clean_epoch == mem_epoch)
                || (step.is_heap2stack && heap2stack_clean_epoch == heap_epoch)
                || (step.is_heapfwd && heapfwd_clean_epoch == heap_epoch)
            {
                out_clean |= 1 << idx;
            }
        }
    } else {
        for (idx, _) in steps.iter().enumerate() {
            if noop_at[idx] == epoch {
                out_clean |= 1 << idx;
            }
        }
    }
    // What the last pass left (release builds check pass inputs only).
    own_pool_entries(func, "pipeline output", cx.decls);
    out_clean
}

pub fn print_timings() {
    let mut rows: Vec<(String, f64, u64, f64, u64)> = PASSES
        .iter()
        .enumerate()
        .map(|(i, p)| {
            (
                p.name.to_string(),
                PASS_NANOS[i].load(Ordering::Relaxed) as f64 / 1e6,
                PASS_RUNS[i].load(Ordering::Relaxed),
                PASS_IDLE_NANOS[i].load(Ordering::Relaxed) as f64 / 1e6,
                PASS_IDLE_RUNS[i].load(Ordering::Relaxed),
            )
        })
        .collect();
    rows.push(("inline(clone)".into(), INLINE_NANOS.load(Ordering::Relaxed) as f64 / 1e6, 0, 0.0, 0));
    rows.push(("fnattr(func)".into(), FNATTR_NANOS[0].load(Ordering::Relaxed) as f64 / 1e6, 0, 0.0, 0));
    rows.push(("fnattr(solve)".into(), FNATTR_NANOS[1].load(Ordering::Relaxed) as f64 / 1e6, 0, 0.0, 0));
    rows.push(("argfacts".into(), ARGFACTS_NANOS.load(Ordering::Relaxed) as f64 / 1e6, 0, 0.0, 0));
    rows.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    eprintln!(
        "forge-opt pass timings (cpu ms, summed over threads); pipeline input volume {} insts:",
        PIPELINE_INSTS.load(Ordering::Relaxed)
    );
    for (n, ms, runs, idle_ms, idle_runs) in rows {
        eprintln!("  {n:<14} {ms:>10.2} ms  {runs:>8} runs   unchanged: {idle_ms:>8.2} ms {idle_runs:>8} runs");
    }
}

// ------------------------------------------------------------------ entry points

/// `level`, lowered to the function's own cap ([`Function::opt_cap`],
/// and at most `O2` when [`Function::opt_size`] requests size optimization).
pub(crate) fn capped(level: OptLevel, f: &Function) -> OptLevel {
    let mut cap = match f.opt_cap {
        0 => level,
        1 => OptLevel::O1,
        2 => OptLevel::O2,
        _ => OptLevel::O3,
    };
    if f.opt_size != forge_ir::OptSize::None {
        cap = cap.min(OptLevel::O2);
    }
    level.min(cap)
}

/// Effective size optimization level for `f` (`0` = speed, `1` = `-Os`, `2` = `-Oz`).
/// Uses the stricter of the module's size level (when `f` runs at the module's
/// optimization level) and `f`'s own [`Function::opt_size`].
pub(crate) fn effective_size_level(module_level: OptLevel, module_size: u8, func_level: OptLevel, f: &Function) -> u8 {
    let base = if func_level == module_level { module_size } else { 0 };
    base.max(f.opt_size.level())
}

/// Optimizes a whole module: interprocedural passes (inlining) plus the
/// per-function pipeline on every defined function (in parallel).
pub fn optimize_module(module: &mut Module, level: OptLevel) {
    optimize_module_hooked(module, level, None)
}

/// [`optimize_module`], with a look at the module between inlining and the
/// late pipeline (see [`inline::optimize_module_hooked`]). Not called at O0.
pub fn optimize_module_hooked(module: &mut Module, level: OptLevel, after_inline: Option<&mut dyn FnMut(&Module)>) {
    optimize_module_hooked_for_target(module, level, after_inline, "", InlinePolicy::Default);
}

/// Optimize under `policy`, using the target's register argument limits when
/// outlining a tail call.
pub fn optimize_module_hooked_for_target(module: &mut Module, level: OptLevel, after_inline: Option<&mut dyn FnMut(&Module)>, triple: &str, policy: InlinePolicy) {
    optimize_module_hooked_for_target_pgo(module, level, after_inline, triple, policy, false);
}

/// Like [`optimize_module_hooked_for_target`], skipping post-inline code-size
/// and deduplication passes when `pgo_gen` is true (i.e. `instrument_module`
/// has already run on `module` before optimization).
pub fn optimize_module_hooked_for_target_pgo(module: &mut Module, level: OptLevel, after_inline: Option<&mut dyn FnMut(&Module)>, triple: &str, policy: InlinePolicy, pgo_gen: bool) {
    module.decls.x86_64 = triple.starts_with("x86_64-");
    module.decls.aarch64 = triple.starts_with("aarch64-") || triple.starts_with("arm64-");
    module.decls.msvc_eh = triple.ends_with("-windows-msvc");
    // Bodies from outside: every phase below sees owned lists and tables.
    own_module_input(module);
    if level == OptLevel::O0 {
        inline::inline_always(module);
        return;
    }
    let timing = options().time;
    let mut mod_phases: Vec<(&'static str, f64)> = Vec::new();
    let mut record = |name: &'static str, t0: Option<Instant>| {
        if let Some(t0) = t0 {
            mod_phases.push((name, t0.elapsed().as_secs_f64() * 1e3));
        }
    };
    if level >= OptLevel::O2 && options().switch_lut {
        let t0 = timing.then(Instant::now);
        switch_lut::run(module);
        record("switch_lut(early)", t0);
        own_module_pool_entries(module, "switch_lut(early)");
        if options().verify_each {
            forge_ir::verify::verify_module(module).unwrap_or_else(|e| panic!("switch_lut (early): {e}"));
        }
    }
    let t0 = timing.then(Instant::now);
    inline::optimize_module_staged(module, level, after_inline, false, policy);
    record("inline+pipelines", t0);
    own_module_pool_entries(module, "inline+pipelines");
    if level >= OptLevel::O2 {
        if options().switch_lut {
            let t0 = timing.then(Instant::now);
            switch_lut::run(module);
            record("switch_lut(late)", t0);
            own_module_pool_entries(module, "switch_lut(late)");
            if options().verify_each {
                forge_ir::verify::verify_module(module).unwrap_or_else(|e| panic!("switch_lut (late): {e}"));
            }
        }
        // Apple arm64 already turns these bit steps into a single hardware CRC.
        if triple.starts_with("x86_64") || (triple.starts_with("aarch64") && triple.contains("linux")) {
            let t0 = timing.then(Instant::now);
            crc::run(module, level);
            record("crc", t0);
            own_module_pool_entries(module, "crc");
        }
        if options().const_merge {
            let t0 = timing.then(Instant::now);
            merge_funcs::dedup_anon_data(module);
            record("dedup_anon_data", t0);
        }
        if !pgo_gen {
            let t0 = timing.then(Instant::now);
            cold_outline::run(module);
            record("cold_outline", t0);
            own_module_pool_entries(module, "cold_outline");
            if options().verify_each {
                forge_ir::verify::verify_module(module).unwrap_or_else(|e| panic!("cold outlining: {e}"));
            }
        }
        // A frameless fast path is a copy of what both halves reach: not
        // under `-Copt-level=s`/`z`, and not on wasm32 (`ptr_32`), where
        // ordinary calls and bulk memory ops need no shadow-stack frame.
        if !pgo_gen && policy.size_level() == 0 && !module.decls.ptr_32 {
            let t0 = timing.then(Instant::now);
            let windows = triple.contains("-windows-");
            let win64 = windows && triple.starts_with("x86_64");
            fastpath::run(module, level, win64, !windows && !triple.starts_with("wasm"));
            record("fastpath", t0);
            own_module_pool_entries(module, "fastpath");
        }
        // Hot/cold splitting adds cold helper prologues, call stubs, alignment
        // padding, and FDEs. When the root policy is not `-Copt-level=z`
        // (`policy.size_level() < 2`), `pgo_split::run` enforces per-function
        // `MinSize` gating so O2/O3 functions still split while `-Oz` deps do
        // not; with an `-Oz` root (`policy.size_level() >= 2`), skip splitting
        // for the whole module (matching `effective_size_level`).
        let mut did_direct_merge = false;
        let mut pgo_did_split = false;
        if !pgo_gen && policy.size_level() < 2 && !module.decls.ptr_32 {
            // Fold exact duplicates (summing PGO counts) before hot/cold
            // splitting so identical monomorphizations merge into one body
            // with combined profile counts instead of splitting asymmetrically.
            let has_pgo = module.bodies.iter().any(|b| b.as_ref().is_some_and(pgo::has_hot_pgo));
            if has_pgo && std::env::var_os("FORGE_NO_ICF").is_none() {
                let t0 = timing.then(Instant::now);
                merge_funcs::merge_direct_duplicates(module);
                record("merge_direct(pre_split)", t0);
                own_module_pool_entries(module, "merge_direct(pre_split)");
                if options().verify_each {
                    forge_ir::verify::verify_module(module).unwrap_or_else(|e| panic!("pre-split direct merge: {e}"));
                }
                did_direct_merge = true;
            }
            let t0 = timing.then(Instant::now);
            let split_stats = pgo_split::run(module);
            pgo_did_split = split_stats.funcs_split > 0;
            record("pgo_split", t0);
            own_module_pool_entries(module, "pgo_split");
            if options().verify_each {
                forge_ir::verify::verify_module(module).unwrap_or_else(|e| panic!("pgo hot/cold splitting: {e}"));
            }
        }
        if !pgo_gen {
            let t0 = timing.then(Instant::now);
            merge_funcs::run_sized_inner(module, policy.size_level(), !did_direct_merge || pgo_did_split);
            record("merge_funcs", t0);
            own_module_pool_entries(module, "merge_funcs");
        }
        if !pgo_gen && options().switch_lut && level == OptLevel::O3 && policy.size_level() == 0 && module.decls.whole_program && !module.decls.ptr_32 {
            let t0 = timing.then(Instant::now);
            prefix_lut::run(module);
            record("prefix_lut", t0);
            own_module_pool_entries(module, "prefix_lut");
            if options().verify_each {
                forge_ir::verify::verify_module(module).unwrap_or_else(|e| panic!("prefix_lut: {e}"));
            }
        }
        if !pgo_gen {
            let t0 = timing.then(Instant::now);
            cold_args::run(module);
            record("cold_args", t0);
            own_module_pool_entries(module, "cold_args");
        }
        let t0 = timing.then(Instant::now);
        sret_promote_and_clean(module, level);
        record("sret_promote", t0);
        own_module_pool_entries(module, "sret_promote");
        // This pass uses the x86-64 System V integer register budget.
        // Limit the default policy to the Linux ABI validated here.
        if module.decls.x86_64 && !module.decls.ptr_32 && triple.contains("-linux-") {
            let t0 = timing.then(Instant::now);
            dead_args::run(module);
            record("dead_args", t0);
            own_module_pool_entries(module, "dead_args");
        }
        if options().verify_each {
            forge_ir::verify::verify_module(module).unwrap_or_else(|e| panic!("late module optimization: {e}"));
        }
    }
    if std::env::var_os("FORGE_NO_FNATTR").is_none() {
        let t0 = timing.then(Instant::now);
        fnattr::mark_nocapture(module);
        record("mark_nocapture", t0);
    }
    if module.decls.whole_program && module.decls.unwind {
        let t0 = timing.then(Instant::now);
        fnattr::mark_local_nounwind(module);
        record("mark_local_nounwind", t0);
    }
    if timing {
        eprintln!("forge-opt module phases (wall ms):");
        for (name, ms) in mod_phases {
            eprintln!("  {name:<22} {ms:>10.2} ms");
        }
        print_timings();
    }
}

/// Passes run on the functions [`sret_promote`] changed: the callee's
/// private slot and the callers' destination slots become SSA values.
const SRET_CLEANUP: &[&str] = &["sroa", "instcombine", "cse", "dse", "dce", "cfg_simplify", "dce", "layout", "compact"];

/// [`sret_promote::run`] (wasm32 only), then [`SRET_CLEANUP`] on what it changed.
fn sret_promote_and_clean(module: &mut Module, level: OptLevel) {
    let touched = sret_promote::run(module);
    let decls = &module.decls;
    for id in touched {
        if let Some(f) = module.bodies[id.index()].as_mut() {
            let before = f.slots.len();
            run_passes(SRET_CLEANUP, f, &PassCtx { decls, level: capped(level, f), attrs: None });
            if std::env::var_os("FORGE_PRINT_SRET").is_some() {
                eprintln!("sret_promote: {} keeps {} of {before} slots", f.name, f.slots.len());
            }
        }
    }
}

/// The first half of [`optimize_module_hooked`]: inlining and the early
/// pipeline, then `after_inline` sees the module (every body marked
/// `pre_opt`) and nothing else runs. For a library whose native code is
/// only made when a link asks for it: compiling the module the hook saw
/// gives the code [`optimize_module`] would have led to. `level` is not O0.
pub fn optimize_module_early(module: &mut Module, level: OptLevel, after_inline: &mut dyn FnMut(&Module)) {
    optimize_module_early_with_policy(module, level, InlinePolicy::Default, after_inline);
}

/// [`optimize_module_early`] under `policy` (preserving `-Copt-level=s`/`z`
/// thresholds and pipeline exclusions for deferred libraries).
pub fn optimize_module_early_with_policy(
    module: &mut Module,
    level: OptLevel,
    policy: InlinePolicy,
    after_inline: &mut dyn FnMut(&Module),
) {
    debug_assert!(level != OptLevel::O0);
    own_module_input(module);
    inline::optimize_module_staged(module, level, Some(after_inline), true, policy);
    if options().time {
        print_timings();
    }
}

/// Runs the per-function pipeline on one function.
pub fn optimize_function(func: &mut Function, decls: &ModuleDecls, level: OptLevel) {
    own_external_input(func, "function input");
    let cx = PassCtx { decls, level, attrs: None };
    let (early, late) = pipeline_indices(level);
    run_pass_indices(early.iter().chain(late).copied(), func, &cx);
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod tests_ir;

#[cfg(test)]
mod tests_loops;

#[cfg(test)]
mod tests_vec;

#[cfg(test)]
mod tests_vec_inv;

#[cfg(test)]
mod tests_append;

#[cfg(test)]
mod tests_unwind;

#[cfg(test)]
mod tests_devirt;

#[cfg(test)]
mod tests_pools;

#[cfg(test)]
mod tests_lcp_fuzz;
