//! MIR -> Forge IR lowering of a function body.

use std::cell::RefCell;
use std::sync::Arc;

use forge_ir::builder::{FunctionBuilder, SsaState};
use forge_ir::verify::MAX_SLOT_ALIGN;
use forge_ir::{
    AbiParam, Block, DataId, FuncId, InlineHint, IntCC, LifetimeKind, Linkage, MemFlags, MemOpKind, Signature,
    StackSlot, Symbol as IrSym, Type, UnaryOp, Value,
};
use rustc_abi::{BackendRepr, FieldIdx, Primitive, Scalar, Size, TagEncoding, VariantIdx, Variants};
use rustc_attr_ir::OptimizeAttr;
use rustc_attr_ir::lang_items::LangItem;
use rustc_data_structures::fx::{FxHashMap, FxHashSet, FxIndexSet};
use rustc_index::{Idx, IndexVec};
use rustc_middle::middle::codegen_fn_attrs::CodegenFnAttrFlags;
use rustc_middle::mir::interpret::AllocId;
use rustc_middle::mir::visit::{MutatingUseContext, NonMutatingUseContext, PlaceContext, Visitor};
use rustc_middle::mir::{self, *};
use rustc_middle::ty::adjustment::PointerCoercion;
use rustc_middle::ty::layout::{
    self, FnAbiError, FnAbiOf, FnAbiOfHelpers, FnAbiRequest, HasTypingEnv, LayoutError, LayoutOf, LayoutOfHelpers,
    TyAndLayout,
};
#[cfg(all(forge_rustc_1_100, not(forge_rustc_1_101)))]
use rustc_middle::ty::consts::ConstExt;
use rustc_middle::ty::{self, Instance, InstanceKind, Ty, TyCtxt, TypeFoldable, TypeVisitableExt};
use rustc_span::{BytePos, SourceFile, Span, Spanned, Symbol};
use rustc_target::callconv::FnAbi;
use rustc_target::spec::{HasTargetSpec, Target};

use crate::place::{CPlace, CValue, Pointer, PointerBase, bug};

// ============================================================== module context

#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub(crate) enum TodoItem {
    Alloc(AllocId),
    Static(rustc_hir::def_id::DefId),
}

/// `__rust_alloc` and friends. An allocator must not unwind (`GlobalAlloc`):
/// `alloc` declares them `#[rustc_nounwind]`, but the definitions that
/// `#[global_allocator]` generates do not carry that attribute.
const ALLOCATOR_FLAGS: CodegenFnAttrFlags = CodegenFnAttrFlags::ALLOCATOR
    .union(CodegenFnAttrFlags::DEALLOCATOR)
    .union(CodegenFnAttrFlags::REALLOCATOR)
    .union(CodegenFnAttrFlags::ALLOCATOR_ZEROED);

/// On Forge targets the features visible to asm are the session baseline
/// plus the function attributes. Read them directly: after a backend upgrade
/// changes CPU defaults, rustc can still mark the old asm_target_features
/// query green and reject its recomputed fingerprint (#1650).
pub(crate) fn target_features<'tcx>(
    tcx: TyCtxt<'tcx>,
    def_id: Option<rustc_hir::def_id::DefId>,
) -> impl Iterator<Item = &'tcx str> {
    let local = def_id.into_iter().flat_map(move |did| {
        tcx.codegen_fn_attrs(did).target_features.iter().map(|feature| feature.name.as_str())
    });
    tcx.sess.internal_target_features.iter().map(Symbol::as_str).chain(local)
}

/// IR declarations carry features beyond the baseline and the session codegen
/// features that the backend needs even on unannotated functions.
fn declaration_target_features(
    baseline: &FxIndexSet<Symbol>,
    features: impl Iterator<Item = Symbol>,
    session_codegen: Option<&forge_ir::TargetFeatures>,
) -> Option<Box<forge_ir::TargetFeatures>> {
    let list = features
        .filter(|f| !baseline.contains(f))
        .map(|f| f.as_str().to_string())
        .chain(session_codegen.into_iter().flat_map(|tf| tf.as_slice().iter().cloned()))
        .collect();
    forge_ir::TargetFeatures::new(list)
}

/// Updates `decl`'s `target_features` and `explicit_target_features` when
/// declaring a symbol with `linkage`. A definition always settles the symbol's
/// features; a later import must not overwrite an existing definition's (or an
/// explicit import's) features with unannotated session features.
fn apply_decl_target_features(
    decl: &mut forge_ir::FuncDecl,
    linkage: Linkage,
    target_features: Option<Box<forge_ir::TargetFeatures>>,
    has_explicit_target_features: bool,
) {
    let has_def = decl.linkage.is_definition();
    if linkage.is_definition()
        || (!has_def
            && target_features.is_some()
            && (!decl.explicit_target_features || has_explicit_target_features))
    {
        decl.target_features = target_features;
        decl.explicit_target_features = has_explicit_target_features && decl.target_features.is_some();
    }
}

/// Per-CGU state: the Forge module being built plus caches.
pub(crate) struct ModuleCx<'tcx> {
    pub tcx: TyCtxt<'tcx>,
    pub module: forge_ir::Module,
    pub instances: FxHashMap<Instance<'tcx>, FuncId>,
    pub statics: FxHashMap<rustc_hir::def_id::DefId, (DataId, bool)>,
    pub anon_allocs: FxHashMap<AllocId, DataId>,
    pub weak_import_cells: FxHashMap<IrSym, DataId>,
    pub todo: Vec<TodoItem>,
    pub done: FxHashSet<TodoItem>,
    pub ssa: SsaState,
    local_scratch: LocalScratch<'tcx>,
    /// The tables of the function being built, see [`codegen_fn`].
    func_scratch: forge_ir::Function,
    pub dump_ir: Option<String>,
    /// Source file start in rustc's source map to file index in this CGU's line table.
    debug_files: FxHashMap<BytePos, u32>,
    /// Displayed file name to file index in `module.decls.debug.files`.
    debug_file_names: FxHashMap<String, u32>,
    /// Last looked-up `(SourceFile, file_index)` to avoid repeated SourceMap binary searches.
    last_debug_file: Option<(Arc<SourceFile>, u32)>,
    /// Last looked-up line byte range `(lo, hi, file_index, line_1based)`.
    last_debug_line: Option<(BytePos, BytePos, u32, u32)>,
    /// Cached `def_path_str` per `DefId` (shared across monomorphizations of the same item).
    def_path_names: FxHashMap<rustc_hir::def_id::DefId, String>,
    /// Cached `fp16` target-feature check per `DefId` (AArch64 only, when `explicit_fp16` is `None`).
    fp16_defs: FxHashMap<rustc_hir::def_id::DefId, bool>,
    /// Cached per-function target features beyond the session baseline, keyed by `DefId`.
    target_feature_defs: FxHashMap<rustc_hir::def_id::DefId, Option<Box<forge_ir::TargetFeatures>>>,
    /// Cached MIR cold-return analysis for imported functions, keyed by `DefId`.
    cold_return_defs: FxHashMap<rustc_hir::def_id::DefId, bool>,
    /// Whether each crate whose code this CGU compiles is `#![no_builtins]`.
    no_builtins_crates: FxHashMap<rustc_hir::def_id::CrateNum, bool>,
    pub infer_import_cold: bool,
    /// Session-wide target features used by instruction selection (x86-64, and
    /// non-Apple-Silicon AArch64 `crc`/`dotprod`/`fp16`/`lse`), so the backend
    /// and optimizer see them even on functions without `#[target_feature]`.
    sess_codegen_feats: Option<Box<forge_ir::TargetFeatures>>,
    /// Cached bitmask of `std_detect` x86 `Feature` discriminants kept by `codegen_cpuid`.
    pub(crate) x86_detect_kept_mask: Option<Option<u128>>,
    /// Per-CGU caches for rustc's `layout_of` and `fn_abi_of_instance` queries.
    layouts: RefCell<FxHashMap<Ty<'tcx>, TyAndLayout<'tcx>>>,
    fn_abis: RefCell<FxHashMap<Instance<'tcx>, &'tcx FnAbi<'tcx, Ty<'tcx>>>>,
    /// Hoisted `+fp16` / `-fp16` from `-C target-feature` (AArch64 only).
    explicit_fp16: Option<bool>,
    /// Native 16-byte chunks for small, constant-size copies at O0.
    vector_copies: bool,
    /// `-Z stack-protector`, given to every function (the backend decides
    /// from the optimized body which ones get a canary).
    stack_protector: forge_ir::StackProtector,
    /// Panics unwind (`-Cpanic=unwind`): calls get unwind edges to the MIR
    /// cleanup blocks. With `panic=abort` no call unwinds and cleanup
    /// blocks are dead.
    pub unwind: bool,
    /// Unwinding goes through MSVC C++ EH funclets (`x86_64-pc-windows-msvc`,
    /// in the backend): as rustc does there, a terminate pad
    /// catches everything, and a call in cleanup code needs none.
    pub msvc_eh: bool,
    /// Assembly for the system assembler: `global_asm!` (no name) and the
    /// wrappers of out-of-line `asm!` blocks (by symbol name).
    pub asm: Vec<(String, String)>,
    /// Functions and statics the assembly names (`sym` operands): they
    /// must stay visible to the linker, the assembly being its own object.
    pub asm_syms: Vec<String>,
    /// AArch64: the `#[target_feature]`s of this CGU's functions, for the
    /// `asm!` blocks of its `#[inline(always)]` functions
    /// (`asm::aarch64_feature_directives`).
    pub cgu_target_features: Vec<rustc_span::Symbol>,
}

impl<'tcx> ModuleCx<'tcx> {
    pub fn new(tcx: TyCtxt<'tcx>) -> Self {
        let dump_ir = if crate::env_flag("FORGE_DUMP_IR") {
            Some(std::env::var("FORGE_DUMP_FILTER").unwrap_or_default())
        } else {
            None
        };
        // Landing pads need the LSDA and personality in the object's unwind
        // tables (Mach-O, ELF and MinGW x64), or MSVC C++ EH funclets (MSVC
        // x64); on wasm32 they are `try_table`s, which need the
        // `exception-handling` feature (`init` refuses to unwind without
        // it). Elsewhere panics keep the old behaviour (no cleanup code:
        // build with `-Cpanic=abort`).
        let msvc = tcx.sess.target.llvm_target == "x86_64-pc-windows-msvc";
        let wasm = tcx.sess.target.arch == rustc_target::spec::Arch::Wasm32;
        let native = (tcx.sess.target.llvm_target.contains("apple") || tcx.sess.target.llvm_target.contains("linux")
                || tcx.sess.target.llvm_target == "x86_64-pc-windows-gnu" || msvc)
            && matches!(tcx.sess.target.arch, rustc_target::spec::Arch::AArch64 | rustc_target::spec::Arch::X86_64);
        let wasm_eh = wasm && tcx.sess.internal_target_features.contains(&rustc_span::Symbol::intern("exception-handling"));
        let unwind = tcx.sess.panic_strategy().unwinds() && (native || wasm_eh) && !crate::env_flag("FORGE_NO_UNWIND");
        let explicit_fp16 = if tcx.sess.target.arch == rustc_target::spec::Arch::AArch64 {
            tcx.sess.opts.cg.target_feature.split(',').rev().find_map(|f| match f {
                "+fp16" => Some(true),
                "-fp16" => Some(false),
                _ => None,
            })
        } else {
            None
        };
        // `Session::stack_protector` is `None` on targets without support
        // (rustc warns about the flag there). This rustc has no `basic`
        // mode; the IR's `Basic` serves Forge IR written by hand.
        let stack_protector = match tcx.sess.stack_protector() {
            rustc_target::spec::StackProtector::None => forge_ir::StackProtector::None,
            #[cfg(not(forge_rustc_1_102))]
            rustc_target::spec::StackProtector::Basic => forge_ir::StackProtector::Basic,
            rustc_target::spec::StackProtector::Strong => forge_ir::StackProtector::Strong,
            rustc_target::spec::StackProtector::All => forge_ir::StackProtector::All,
        };
        let mut module = forge_ir::Module::new();
        module.decls.ptr_32 = tcx.sess.target.pointer_width == 32;
        // The optional wasm features (`simd128`, ...) in the session's
        // features: what `cfg(target_feature)` sees.
        if tcx.sess.target.arch == rustc_target::spec::Arch::Wasm32 {
            for (feature, name, _) in forge_ir::WasmFeatures::ALL {
                if tcx.sess.internal_target_features.contains(&rustc_span::Symbol::intern(name)) {
                    module.decls.wasm_features.insert(feature);
                }
            }
        }
        module.decls.unwind = unwind;
        module.decls.no_trap_after_noreturn = true;
        module.decls.unreachable_traps = !crate::env_flag("FORGE_KEEP_UNREACHABLE");
        // `memcpy` and friends may be what this crate defines (or call into
        // it): no pass may synthesize a call of one (what LLVM's
        // `no-builtins` function attribute does for rustc). Code of such a
        // crate that this one instantiates or inlined sets it too
        // ([`Self::note_no_builtins`]).
        module.decls.no_builtins = tcx.is_compiler_builtins(rustc_hir::def_id::LOCAL_CRATE)
            || tcx.is_no_builtins(rustc_hir::def_id::LOCAL_CRATE);
        module.decls.commute_float_nans = true;
        module.decls.unordered_float_zeros = tcx.sess.target.arch == rustc_target::spec::Arch::X86_64;
        if !crate::env_flag("FORGE_NO_DEBUGINFO") {
            let level = match tcx.sess.opts.debuginfo {
                rustc_session::config::DebugInfo::None => None,
                rustc_session::config::DebugInfo::LineDirectivesOnly
                | rustc_session::config::DebugInfo::LineTablesOnly => Some(forge_ir::DebugLevel::LineTablesOnly),
                rustc_session::config::DebugInfo::Limited => Some(forge_ir::DebugLevel::Limited),
                rustc_session::config::DebugInfo::Full => Some(forge_ir::DebugLevel::Full),
            };
            if let Some(level) = level {
                module.decls.debug = Some(Box::new(forge_ir::DebugInfo {
                    producer: "forge (rustc_codegen_forge)".to_string(),
                    name: tcx.crate_name(rustc_hir::def_id::LOCAL_CRATE).to_string(),
                    comp_dir: tcx.sess.source_map().working_dir().path(rustc_span::RemapPathScopeComponents::DEBUGINFO).to_string_lossy().into_owned(),
                    files: Vec::new(),
                    funcs: Vec::new(),
                    vars: Vec::new(),
                    level,
                }));
            }
        }
        let sess_codegen_feats = match tcx.sess.target.arch {
            rustc_target::spec::Arch::X86_64 => {
                let mut list: Vec<String> = tcx.sess.internal_target_features
                    .iter()
                    .map(|f| f.as_str())
                    .filter(|f| {
                        matches!(
                            *f,
                            "bmi1" | "bmi2" | "lzcnt" | "popcnt" | "avx" | "avx2" | "avxvnni" | "fma" | "f16c" | "gfni" | "vaes" | "vpclmulqdq" | "avx512f" | "avx512bw" | "avx512vl" | "avx512dq" | "avx512ifma"
                            | "avx512vpopcntdq" | "avx512bf16" | "movbe"
                        )
                    })
                    .map(str::to_string)
                    .collect();
                if crate::simd::x86_cd_cli(tcx.sess) {
                    list.push("avx512cd".to_string());
                }
                forge_ir::TargetFeatures::new(list)
            }
            rustc_target::spec::Arch::AArch64 => {
                let list: Vec<String> = crate::aarch64_session_codegen_features(tcx.sess)
                    .into_iter()
                    .map(str::to_string)
                    .collect();
                forge_ir::TargetFeatures::new(list)
            }
            _ => None,
        };
        // The optimized pipeline can promote scalar pieces independently.
        // At O0 let the native selector copy full chunks and any tail.
        let vector_copies = tcx.sess.opts.optimize == rustc_session::config::OptLevel::No
            && match tcx.sess.target.arch {
                rustc_target::spec::Arch::AArch64 => {
                    tcx.sess.internal_target_features.contains(&Symbol::intern("neon"))
                        && !tcx.sess.target.features.contains("+strict-align")
                        && !tcx.sess.opts.cg.target_feature.contains("+strict-align")
                }
                rustc_target::spec::Arch::X86_64 => tcx.sess.internal_target_features.contains(&Symbol::intern("sse2")),
                _ => false,
            };
        ModuleCx {
            tcx,
            unwind,
            msvc_eh: unwind && msvc,
            asm: Vec::new(),
            asm_syms: Vec::new(),
            cgu_target_features: Vec::new(),
            module,
            instances: FxHashMap::default(),
            statics: FxHashMap::default(),
            anon_allocs: FxHashMap::default(),
            weak_import_cells: FxHashMap::default(),
            todo: Vec::new(),
            done: FxHashSet::default(),
            ssa: SsaState::default(),
            local_scratch: LocalScratch::default(),
            func_scratch: forge_ir::Function::default(),
            dump_ir,
            debug_files: FxHashMap::default(),
            debug_file_names: FxHashMap::default(),
            last_debug_file: None,
            last_debug_line: None,
            def_path_names: FxHashMap::default(),
            fp16_defs: FxHashMap::default(),
            target_feature_defs: FxHashMap::default(),
            cold_return_defs: FxHashMap::default(),
            no_builtins_crates: FxHashMap::default(),
            infer_import_cold: true,
            sess_codegen_feats,
            x86_detect_kept_mask: None,
            layouts: RefCell::new(FxHashMap::default()),
            fn_abis: RefCell::new(FxHashMap::default()),
            explicit_fp16,
            vector_copies,
            stack_protector,
        }
    }

    /// Sets [`forge_ir::ModuleDecls::no_builtins`] when the body of
    /// `instance` holds code of a `#![no_builtins]` crate. rustc marks the
    /// functions of such a crate (`NO_BUILTINS`), and a generic or inline one
    /// is compiled by the crate that uses it, whose own attributes say
    /// nothing: its `memcpy` may well be a call of that generic.
    ///
    /// rustc's MIR inliner ignores the mark, so an inlined callee is no
    /// instance of this CGU; its source scope still names it. The flag is the
    /// module's, not the function's: the helpers of `core` such a function
    /// loops with are not marked, and a merge or an inliner cannot lose it.
    /// A helper of `core` compiled in a unit of its own, away from the
    /// function that uses it, does not get the flag (LLVM behaves the same).
    ///
    /// Called for every body as it is generated, before the module has a
    /// cache key or an optimizer.
    fn note_no_builtins(&mut self, instance: Instance<'tcx>, mir: &Body<'tcx>) {
        if self.module.decls.no_builtins {
            return;
        }
        let tcx = self.tcx;
        let inlined = mir.source_scopes.iter().filter_map(|scope| scope.inlined).map(|(callee, _)| callee);
        self.module.decls.no_builtins = std::iter::once(instance).chain(inlined).any(|i| {
            // (An attribute of the crate: one query per crate.)
            *self
                .no_builtins_crates
                .entry(i.def_id().krate)
                .or_insert_with(|| tcx.codegen_instance_attrs(i.def).flags.contains(CodegenFnAttrFlags::NO_BUILTINS))
        });
    }

    pub fn reserve_mono_items(&mut self, count: usize) {
        self.instances.reserve(count);
        self.module.decls.funcs.reserve(count);
        self.module.bodies.reserve(count);
        if let Some(dbg) = self.module.decls.debug.as_mut() {
            dbg.funcs.reserve(count);
        }
    }

    #[inline]
    pub fn layout_of(&self, ty: Ty<'tcx>) -> TyAndLayout<'tcx> {
        self.spanned_layout_of(ty, rustc_span::DUMMY_SP)
    }

    #[inline]
    pub fn spanned_layout_of(&self, ty: Ty<'tcx>, span: Span) -> TyAndLayout<'tcx> {
        if let Some(&layout) = self.layouts.borrow().get(&ty) {
            return layout;
        }
        let layout = FullyMonomorphizedLayoutCx(self.tcx).spanned_layout_of(ty, span);
        self.layouts.borrow_mut().insert(ty, layout);
        layout
    }

    pub fn fn_abi(&self, instance: Instance<'tcx>) -> &'tcx FnAbi<'tcx, Ty<'tcx>> {
        if let Some(&abi) = self.fn_abis.borrow().get(&instance) {
            return abi;
        }
        let abi = crate::abi::native_fn_abi(
            self.tcx,
            FullyMonomorphizedLayoutCx(self.tcx).fn_abi_of_instance(instance, ty::List::empty()),
        );
        self.fn_abis.borrow_mut().insert(instance, abi);
        abi
    }

    /// Declares `instance` with the given linkage (or upgrades an import).
    pub fn declare_instance(&mut self, instance: Instance<'tcx>, linkage: Linkage) -> FuncId {
        let attrs = self.tcx.codegen_instance_attrs(instance.def);
        self.declare_instance_with_attrs(instance, linkage, &attrs)
    }

    /// Like [`Self::declare_instance`], reusing already-fetched `codegen_instance_attrs`.
    pub fn declare_instance_with_attrs(
        &mut self,
        instance: Instance<'tcx>,
        linkage: Linkage,
        attrs: &rustc_middle::middle::codegen_fn_attrs::CodegenFnAttrs,
    ) -> FuncId {
        let tcx = self.tcx;
        let name = crate::instance_symbol_name(tcx, instance);
        let fn_abi = self.fn_abi(instance);
        let sig = crate::abi::sig_from_fn_abi(tcx, fn_abi);
        let declared = self.module.decls.funcs.len();
        // Definitions get a body slot in define_func. Imports discovered
        // during lowering can stay declaration-only until CGU linking.
        let id = self.module.decls.declare_func(name, sig, linkage);
        let has_explicit_target_features = !attrs.target_features.is_empty();
        let target_features = if has_explicit_target_features {
            self.target_feature_defs
                .entry(instance.def_id())
                .or_insert_with(|| {
                    declaration_target_features(
                        &tcx.sess.internal_target_features,
                        attrs.target_features.iter().map(|f| f.name),
                        self.sess_codegen_feats.as_deref(),
                    )
                })
                .clone()
        } else {
            self.sess_codegen_feats.clone()
        };
        let decl = &mut self.module.decls.funcs[id.index()];
        if tcx.sess.target.arch == rustc_target::spec::Arch::Wasm32 {
            let def_id = instance.def_id();
            // `#[target_feature(enable = "atomics")]` on a function this
            // module defines: the module has the feature, as an LLVM
            // object has every feature one of its functions enables. Its
            // atomic operations are then real ones and its thread-locals
            // per thread, and its object says so.
            if linkage.is_definition() && attrs.target_features.iter().any(|f| f.name.as_str() == "atomics") {
                self.module.decls.wasm_features.insert(forge_ir::WasmFeatures::ATOMICS);
            }
            if let Some(module) = tcx.wasm_import_module_map(def_id.krate).get(&def_id) {
                let name = attrs.symbol_name.unwrap_or_else(|| tcx.item_name(def_id));
                let name = name.as_str().strip_prefix('\x01').unwrap_or(name.as_str()).to_string();
                decl.wasm_import = Some(Box::new(forge_ir::WasmImport { module: module.clone(), name }));
            }
        }
        use rustc_attr_ir::InlineAttr;
        decl.inline = match attrs.inline {
            InlineAttr::None => InlineHint::None,
            InlineAttr::Hint => InlineHint::Hint,
            InlineAttr::Always | InlineAttr::Force { .. } => InlineHint::Always,
            InlineAttr::Never => InlineHint::Never,
        };
        let mut is_cold = attrs.flags.contains(CodegenFnAttrFlags::COLD);
        if !is_cold
            && self.infer_import_cold
            && linkage == Linkage::Import
            && let ty::InstanceKind::Item(def_id) = instance.def
        {
            is_cold = mir_returns_through_cold_def(tcx, &mut self.cold_return_defs, def_id, 0);
        }
        let decl = &mut self.module.decls.funcs[id.index()];
        // The unit may declare a symbol twice, say `extern "C"` and
        // `extern "C-unwind"`, or with and without `-> !`. As when modules
        // are merged (`try_merge_modules`), a strong definition settles what
        // holds for every call; else all the declarations must agree.
        let (first, defines, defined) = (id.index() >= declared, linkage.is_strong_definition(), decl.linkage.is_strong_definition());
        let agreed = |before: bool, now: bool| {
            if first || defines { now } else { before && (now || defined) }
        };
        decl.cold = is_cold;
        decl.drop_glue = matches!(instance.def, ty::InstanceKind::Shim(ty::ShimKind::DropGlue(..)));
        if let Some(align) = attrs.alignment {
            decl.align = decl.align.max(align.bytes() as u32);
        }
        apply_decl_target_features(decl, linkage, target_features, has_explicit_target_features);
        if self.unwind {
            // A diverging function may still unwind into its caller's
            // landing pads: `noreturn` (nothing of the caller runs after
            // the call) does not hold.
            decl.cold |= fn_abi.ret.layout.is_uninhabited();
            let nounwind = !fn_abi.can_unwind
                || attrs.flags.intersects(ALLOCATOR_FLAGS)
                || std_leaf_never_unwinds(tcx, instance);
            decl.nounwind = agreed(decl.nounwind, nounwind);
        } else {
            decl.noreturn = agreed(decl.noreturn, fn_abi.ret.layout.is_uninhabited());
        }
        self.instances.insert(instance, id);
        id
    }

    /// Function id for calling `instance` (declared as an import if not
    /// defined in this CGU).
    pub fn get_func(&mut self, instance: Instance<'tcx>) -> FuncId {
        if let Some(&id) = self.instances.get(&instance) {
            return id;
        }
        self.declare_instance(instance, Linkage::Import)
    }

    /// Declares a synthesized shim definition (`main`, allocator wrappers)
    /// carrying the session codegen features so session-stamped callees can
    /// inline into it.
    pub(crate) fn declare_shim_func(&mut self, name: &str, sig: Signature, linkage: Linkage) -> FuncId {
        let id = self.module.declare_func(name, sig, linkage);
        let decl = &mut self.module.decls.funcs[id.index()];
        decl.target_features = self.sess_codegen_feats.clone();
        decl.explicit_target_features = false;
        id
    }

    /// Declares an external C function by name.
    pub fn lib_func(&mut self, name: &str, params: &[Type], returns: &[Type]) -> FuncId {
        if let Some(id) = self.module.decls.func_by_name(name)
            && self.module.decls.func(id).linkage != Linkage::WeakImport
        {
            return id;
        }
        let mut sig = Signature::new(params, returns);
        // Apple arm64: caller extends narrow int args.
        for p in &mut sig.params {
            if p.ty.is_int() && p.ty.bits() < 32 {
                p.ext = forge_ir::ArgExt::Zext;
            }
        }
        let id = self.module.decls.declare_func(name, sig, Linkage::Import);
        // C functions do not unwind (the unwinder's own entry point aside).
        self.module.decls.funcs[id.index()].nounwind = !forge_ir::unwind::is_resume_name(name);
        id
    }

    pub fn finalize_constants(&mut self) {
        crate::constant::define_all_allocs(self);
    }
}

// ============================================================ function context

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum DebugLocals {
    Off,
    Pinned,
    Optimized,
}

pub(crate) struct FunctionCx<'m, 'f, 'tcx> {
    pub mcx: &'m mut ModuleCx<'tcx>,
    pub tcx: TyCtxt<'tcx>,
    pub instance: Instance<'tcx>,
    pub mir: &'tcx Body<'tcx>,
    pub fn_abi: &'tcx FnAbi<'tcx, Ty<'tcx>>,
    pub bcx: FunctionBuilder<'f>,
    pub local_map: IndexVec<Local, CPlace<'tcx>>,
    pub caller_location: Option<CValue<'tcx>>,
    /// Emit `nonnull` markers (only when optimizing).
    pub emit_nonnull: bool,
    /// Last explicit MIR assume in the current MIR block, normalized to
    /// an SSA value being nonzero (or zero). Never carries across blocks.
    assumed_condition: Option<(Value, bool)>,
    /// Where a call of the terminator being translated unwinds to.
    pub unwind_dest: Option<Block>,
    /// Landing pad per MIR cleanup block.
    pub landing_pads: FxHashMap<BasicBlock, Block>,
    /// Landing pad of `UnwindAction::Terminate`, per reason.
    pub terminate_pads: Vec<(UnwindTerminateReason, Block)>,
    /// The exception pointer on its way from a landing pad to `resume`.
    pub exc_var: Option<forge_ir::builder::Variable>,
    /// Per MIR local: the stack slot of its own whose `StorageLive` and
    /// `StorageDead` become lifetime markers (when optimizing; empty
    /// otherwise). The backend then lets slots whose lifetimes never
    /// overlap share their storage.
    pub storage_slots: IndexVec<Local, Option<StackSlot>>,
    /// Most recently resolved `(span, packed_loc)` for debug line stamping.
    last_debug_span: Option<(Span, u64)>,
    /// Collect named stack locations. Only unoptimized code forces named
    /// values into memory. Optimized DWARF tracks existing slots.
    pub debug_locals: DebugLocals,
    /// The x86 widen, compute and narrow chains of the body, lowered to one
    /// packed instruction each (`crate::simd::find_chains`).
    pub widening: Option<Box<crate::simd::WideningChains>>,
}

impl<'tcx> LayoutOfHelpers<'tcx> for FunctionCx<'_, '_, 'tcx> {
    #[inline]
    fn handle_layout_err(&self, err: LayoutError<'tcx>, span: Span, ty: Ty<'tcx>) -> ! {
        FullyMonomorphizedLayoutCx(self.tcx).handle_layout_err(err, span, ty)
    }
}

impl<'tcx> FnAbiOfHelpers<'tcx> for FunctionCx<'_, '_, 'tcx> {
    #[inline]
    fn handle_fn_abi_err(&self, err: FnAbiError<'tcx>, span: Span, req: FnAbiRequest<'tcx>) -> ! {
        FullyMonomorphizedLayoutCx(self.tcx).handle_fn_abi_err(err, span, req)
    }
}

impl<'tcx> layout::HasTyCtxt<'tcx> for FunctionCx<'_, '_, 'tcx> {
    fn tcx<'b>(&'b self) -> TyCtxt<'tcx> {
        self.tcx
    }
}

impl<'tcx> rustc_abi::HasDataLayout for FunctionCx<'_, '_, 'tcx> {
    fn data_layout(&self) -> &rustc_abi::TargetDataLayout {
        &self.tcx.data_layout
    }
}

impl<'tcx> layout::HasTypingEnv<'tcx> for FunctionCx<'_, '_, 'tcx> {
    fn typing_env(&self) -> ty::TypingEnv<'tcx> {
        ty::TypingEnv::fully_monomorphized()
    }
}

impl<'tcx> HasTargetSpec for FunctionCx<'_, '_, 'tcx> {
    fn target_spec(&self) -> &Target {
        &self.tcx.sess.target
    }
}

pub(crate) struct FullyMonomorphizedLayoutCx<'tcx>(pub TyCtxt<'tcx>);

impl<'tcx> LayoutOfHelpers<'tcx> for FullyMonomorphizedLayoutCx<'tcx> {
    #[inline]
    fn handle_layout_err(&self, err: LayoutError<'tcx>, span: Span, ty: Ty<'tcx>) -> ! {
        let message = if let LayoutError::SizeOverflow(_) | LayoutError::InvalidSimd { .. } | LayoutError::ReferencesError(_) = err {
            err.to_string()
        } else {
            format!("failed to get layout for `{}`: {}", ty, err)
        };
        // A layout no place in the source asked for (`layout_of`): rustc
        // reports it with no place, where a dummy span is line 1, column 1
        // of the crate to whoever reads the diagnostic as JSON.
        if span.is_dummy() { self.0.sess.dcx().fatal(message) } else { self.0.sess.dcx().span_fatal(span, message) }
    }
}

impl<'tcx> FnAbiOfHelpers<'tcx> for FullyMonomorphizedLayoutCx<'tcx> {
    #[inline]
    fn handle_fn_abi_err(&self, err: FnAbiError<'tcx>, span: Span, req: FnAbiRequest<'tcx>) -> ! {
        #[cfg(forge_rustc_1_100)]
        {
            layout::codegen_handle_fn_abi_err(self.0, err, span, req).raise_fatal()
        }
        #[cfg(not(forge_rustc_1_100))]
        {
            let FnAbiError::Layout(err) = err;
            self.0.sess.dcx().span_fatal(span, format!("failed to get fn abi for `{req:?}`: {err}"))
        }
    }
}

impl<'tcx> layout::HasTyCtxt<'tcx> for FullyMonomorphizedLayoutCx<'tcx> {
    fn tcx<'b>(&'b self) -> TyCtxt<'tcx> {
        self.0
    }
}

impl<'tcx> rustc_abi::HasDataLayout for FullyMonomorphizedLayoutCx<'tcx> {
    fn data_layout(&self) -> &rustc_abi::TargetDataLayout {
        &self.0.data_layout
    }
}

impl<'tcx> layout::HasTypingEnv<'tcx> for FullyMonomorphizedLayoutCx<'tcx> {
    fn typing_env(&self) -> ty::TypingEnv<'tcx> {
        ty::TypingEnv::fully_monomorphized()
    }
}

impl<'tcx> HasTargetSpec for FullyMonomorphizedLayoutCx<'tcx> {
    fn target_spec(&self) -> &Target {
        &self.0.sess.target
    }
}

pub(crate) fn scalar_to_ir(tcx: TyCtxt<'_>, s: Scalar) -> Type {
    try_scalar_to_ir(tcx, s).unwrap_or_else(|| match s.primitive() {
        // Names the plugin: the wrapper then compiles the crate with LLVM.
        Primitive::Float(rustc_abi::Float::F16) => tcx.dcx().fatal(format!(
            "rustc_codegen_forge: scalar f16 is only supported on AArch64 and x86_64 targets, not `{}`",
            tcx.sess.target.llvm_target
        )),
        other => tcx.dcx().fatal(format!("{other:?} is not supported by rustc_codegen_forge")),
    })
}

#[inline]
pub(crate) fn ptr_ty(tcx: TyCtxt<'_>) -> Type {
    if tcx.sess.target.pointer_width == 32 { Type::I32 } else { Type::I64 }
}

pub(crate) fn try_scalar_to_ir(tcx: TyCtxt<'_>, s: Scalar) -> Option<Type> {
    use rustc_abi::{Float, Integer};
    Some(match s.primitive() {
        Primitive::Int(i, _) => match i {
            Integer::I8 => Type::I8,
            Integer::I16 => Type::I16,
            Integer::I32 => Type::I32,
            Integer::I64 => Type::I64,
            Integer::I128 => Type::I128,
        },
        Primitive::Float(f) => match f {
            Float::F16 if matches!(tcx.sess.target.arch, rustc_target::spec::Arch::AArch64 | rustc_target::spec::Arch::X86_64) => Type::F16,
            Float::F32 => Type::F32,
            Float::F64 => Type::F64,
            Float::F128 if matches!(tcx.sess.target.arch, rustc_target::spec::Arch::AArch64 | rustc_target::spec::Arch::X86_64) => Type::V128,
            _ => return None,
        },
        Primitive::Pointer(_) => ptr_ty(tcx),
    })
}

impl<'tcx> FunctionCx<'_, '_, 'tcx> {
    pub(crate) fn target_features(&self) -> impl Iterator<Item = &'tcx str> {
        target_features(self.tcx, Some(self.instance.def_id()))
    }

    #[inline]
    pub fn layout_of(&self, ty: Ty<'tcx>) -> TyAndLayout<'tcx> {
        self.mcx.layout_of(ty)
    }

    pub fn spanned_layout_of(&self, ty: Ty<'tcx>, span: Span) -> TyAndLayout<'tcx> {
        self.mcx.spanned_layout_of(ty, span)
    }

    #[inline]
    pub fn monomorphize<T>(&self, value: T) -> T
    where
        T: TypeFoldable<TyCtxt<'tcx>> + Copy,
    {
        if !value.has_type_flags(ty::TypeFlags::all().difference(ty::TypeFlags::HAS_RE_ERASED)) {
            return value;
        }
        self.instance.instantiate_mir_and_normalize_erasing_regions(
            self.tcx,
            self.typing_env(),
            ty::EarlyBinder::bind(self.tcx, value),
        )
    }

    #[inline]
    pub fn ptr_ty(&self) -> Type {
        ptr_ty(self.tcx)
    }

    #[inline]
    pub fn scalar_ty(&self, s: Scalar) -> Type {
        scalar_to_ir(self.tcx, s)
    }

    /// Load flags implied by a scalar's validity range (`bool`: 0 or 1).
    pub fn scalar_load_flags(&self, s: Scalar) -> MemFlags {
        match s {
            Scalar::Initialized { value: Primitive::Int(rustc_abi::Integer::I8, _), valid_range }
                if valid_range.start == 0 && valid_range.end == 1 =>
            {
                MemFlags::BOOL
            }
            _ => MemFlags::default(),
        }
    }

    /// Wraps `v` in a `nonnull` marker if values of scalar `s` can never be
    /// zero (references, `NonNull`, `Box`, `NonZero*`), so the optimizer can
    /// fold the null checks of `Option<&T>` and friends.
    pub fn mark_nonnull(&mut self, v: Value, s: Scalar) -> Value {
        if !self.emit_nonnull || !matches!(s.primitive(), Primitive::Pointer(_) | Primitive::Int(..)) {
            return v;
        }
        let ty = self.bcx.ty(v);
        if !ty.is_int() || ty.bits() > 64 || s.valid_range(&self.tcx).contains(0) {
            return v;
        }
        match self.bcx.func.value_inst_data(v) {
            Some(forge_ir::InstData::Iconst { .. })
            | Some(forge_ir::InstData::StackAddr { .. })
            | Some(forge_ir::InstData::SymbolAddr { .. })
            | Some(forge_ir::InstData::Unary { op: UnaryOp::NonNull, .. }) => v,
            _ => self.bcx.unary(UnaryOp::NonNull, ty, v),
        }
    }

    /// Applies [`Self::mark_nonnull`] to the scalar(s) of a by-value `CValue`.
    pub fn mark_value(&mut self, v: CValue<'tcx>) -> CValue<'tcx> {
        let layout = v.layout();
        match layout.backend_repr {
            BackendRepr::Scalar(s) => match v.try_scalar() {
                Some(x) => CValue::by_val(self.mark_nonnull(x, s), layout),
                None => v,
            },
            BackendRepr::ScalarPair { a, b, .. } => match v.try_scalar_pair() {
                Some((x, y)) => {
                    let x = self.mark_nonnull(x, a);
                    let y = self.mark_nonnull(y, b);
                    CValue::by_val_pair(x, y, layout)
                }
                None => v,
            },
            _ => v,
        }
    }

    pub fn type_has_metadata(&self, ty: Ty<'tcx>) -> bool {
        self.tcx.type_has_metadata(ty, self.typing_env())
    }

    #[inline]
    pub fn get_block(&self, bb: BasicBlock) -> Block {
        // The MIR blocks are the initial, densely numbered prefix of the
        // function. Any extra continuations and landing pads follow it.
        Block::new(bb.index())
    }

    /// How a field of `parent` maps onto parent's SSA components:
    /// `Some(0)`/`Some(1)` = scalar component a/b, `Some(2)` = the whole pair.
    pub fn scalar_projection(
        &self,
        parent: TyAndLayout<'tcx>,
        field: TyAndLayout<'tcx>,
        offset: Size,
    ) -> Option<u8> {
        match (parent.backend_repr, field.backend_repr) {
            (BackendRepr::Scalar(_), BackendRepr::Scalar(_)) if offset == Size::ZERO && field.size == parent.size => {
                Some(0)
            }
            (BackendRepr::ScalarPair { a, b, b_offset }, BackendRepr::Scalar(fs)) => {
                let dl = &self.tcx.data_layout;
                if offset == Size::ZERO && fs.size(dl) == a.size(dl) {
                    Some(0)
                } else if offset == b_offset && fs.size(dl) == b.size(dl) {
                    Some(1)
                } else {
                    None
                }
            }
            (BackendRepr::ScalarPair { b_offset: pb, .. }, BackendRepr::ScalarPair { b_offset: fb, .. })
                if offset == Size::ZERO && field.size == parent.size && pb == fb =>
            {
                Some(2)
            }
            _ => None,
        }
    }

    pub fn create_stack_slot(&mut self, size: u32, align: u32) -> Pointer {
        // Keep over-aligned locals visible to promotion and copy propagation.
        // The x86-64 backend aligns surviving slots inside a fixed frame on
        // Win64 (for SEH), and realigns the frame on System V. AArch64
        // realigns the frame on every target (Windows ARM64 SEH restores sp
        // from x29). Wasm32 saves the incoming shadow stack pointer and
        // aligns the frame once, up to the same IR limit as AArch64.
        let native_slot = match self.tcx.sess.target.arch {
            rustc_target::spec::Arch::X86_64 => {
                align <= 4096 || (!self.tcx.sess.target.is_like_windows && align <= MAX_SLOT_ALIGN)
            }
            rustc_target::spec::Arch::AArch64 | rustc_target::spec::Arch::Wasm32 => align <= MAX_SLOT_ALIGN,
            _ => false,
        };
        if align <= 16 || native_slot {
            let ss = self.bcx.func.create_stack_slot(size.max(1), align);
            Pointer::stack_slot_aligned(ss, rustc_abi::Align::from_bytes(u64::from(align)).unwrap_or(rustc_abi::Align::ONE))
        } else {
            // Over-aligned: allocate extra space and realign dynamically.
            let padded = size.checked_add(align).unwrap_or_else(|| {
                self.tcx.sess.dcx().fatal(format!("stack slot of {size} bytes aligned to {align} exceeds 4 GiB"))
            });
            let ss = self.bcx.func.create_stack_slot(padded, 16);
            let ptr_ty = self.ptr_ty();
            let base = self.bcx.stack_addr(ss, 0);
            let mask = self.bcx.iconst(ptr_ty, (align - 1) as i64);
            let t = self.bcx.iadd(base, mask);
            let m = self.bcx.iconst(ptr_ty, !((align as i64) - 1));
            Pointer::new_aligned(self.bcx.band(t, m), rustc_abi::Align::from_bytes(u64::from(align)).unwrap_or(rustc_abi::Align::ONE))
        }
    }

    /// Integer/float/pointer constant of a scalar layout.
    pub fn const_scalar_value(&mut self, layout: TyAndLayout<'tcx>, bits: u128) -> Value {
        let ty = match layout.backend_repr {
            BackendRepr::Scalar(s) => self.scalar_ty(s),
            _ => Type::int(layout.size.bits() as u32).unwrap_or_else(|| bug(format_args!("const of {:?}", layout.ty))),
        };
        self.iconst_bits(ty, bits)
    }

    pub fn iconst_bits(&mut self, ty: Type, bits: u128) -> Value {
        match ty {
            Type::V128 => self.bcx.vconst(bits),
            Type::F16 => self.bcx.fconst_bits(Type::F16, bits as u16 as u64),
            Type::F32 => self.bcx.fconst_bits(Type::F32, bits as u32 as u64),
            Type::F64 => self.bcx.fconst_bits(Type::F64, bits as u64),
            Type::I128 => {
                if (bits as i128) == (bits as i64 as i128) {
                    self.bcx.iconst(Type::I128, bits as i64)
                } else {
                    // lo | (hi << 64)
                    let lo = self.bcx.iconst(Type::I64, bits as u64 as i64);
                    let hi = self.bcx.iconst(Type::I64, (bits >> 64) as u64 as i64);
                    let lo = self.bcx.unary(UnaryOp::Uext, Type::I128, lo);
                    let hi = self.bcx.unary(UnaryOp::Uext, Type::I128, hi);
                    let s = self.bcx.iconst(Type::I128, 64);
                    let hi = self.bcx.ishl(hi, s);
                    self.bcx.bor(lo, hi)
                }
            }
            _ => self.bcx.iconst(ty, bits as u64 as i64),
        }
    }

    /// Memory copy of a constant number of bytes.
    pub fn emit_memcpy(&mut self, dst: Pointer, src: Pointer, size: u64, align: u64) {
        if size == 0 {
            return;
        }
        // Small copies: explicit loads/stores (the optimizer can promote them).
        // AArch64 (like x86-64) handles unaligned accesses in hardware, so use
        // the widest chunks regardless of alignment: 8, then 4/2/1 for the tail.
        let unaligned_ok = self.tcx.sess.target.arch == rustc_target::spec::Arch::AArch64
            || self.tcx.sess.target.arch == rustc_target::spec::Arch::X86_64
            || self.tcx.sess.target.arch == rustc_target::spec::Arch::Wasm32;
        // On wasm32 an 8-byte chunk of a 4-aligned aggregate straddles two
        // `usize` fields (a `Range`, a slice iterator): SROA would then pack
        // both into one `i64` and hide the loop index from the loop passes.
        // Only copies between stack slots (what SROA promotes) are split,
        // and only at O2/O3, where the loop vectorizer runs: elsewhere the
        // wider chunks are fewer instructions.
        use rustc_session::config::OptLevel;
        let stack_copy = matches!((dst.base, src.base), (crate::place::PointerBase::Stack(_), crate::place::PointerBase::Stack(_)));
        let speed = matches!(self.tcx.sess.opts.optimize, OptLevel::More | OptLevel::Aggressive);
        let widest = if self.tcx.sess.target.arch == rustc_target::spec::Arch::Wasm32 && stack_copy && speed { align.clamp(4, 8) } else { 8 };
        // At O0 keep larger copies together for the selector (e.g. a
        // pair of Q registers on AArch64). For 16 to 31 bytes give it
        // one vector followed by an exact scalar tail. Each pointer
        // supplies its own alignment, including for packed fields.
        let expand_limit = if self.mcx.vector_copies { 31 } else { 64 };
        if size <= expand_limit {
            let mut off = 0;
            if self.mcx.vector_copies && size >= 16 {
                let v = src.load(self, Type::V128, MemFlags::default());
                dst.store(self, v, MemFlags::default());
                off = 16;
            }
            while off < size {
                let rem = size - off;
                let unit = [8u64, 4, 2, 1]
                    .into_iter()
                    .find(|&u| u <= widest && u <= rem && (unaligned_ok || (align >= u && off % u == 0)))
                    .unwrap_or(1);
                let ty = Type::int((unit * 8) as u32).unwrap();
                // A packed field may be less aligned than its type. Let
                // each offset pointer supply its own alignment flags.
                let v = src.offset_i64(self, off as i64).load(self, ty, MemFlags::default());
                dst.offset_i64(self, off as i64).store(self, v, MemFlags::default());
                off += unit;
            }
            return;
        }
        let d = dst.get_addr(self);
        let s = src.get_addr(self);
        let len = self.bcx.iconst(self.ptr_ty(), size as i64);
        self.bcx.memop(MemOpKind::Copy, d, s, len);
    }

    pub fn get_local_place(&self, local: Local) -> CPlace<'tcx> {
        self.local_map[local]
    }

    pub fn get_caller_location(&mut self, source_info: mir::SourceInfo) -> CValue<'tcx> {
        let caller_location = self.caller_location;
        self.mir.caller_location_span(source_info, caller_location, self.tcx, |span| {
            let const_loc = self.tcx.span_as_caller_location(span);
            crate::constant::codegen_const_value(self, const_loc, self.tcx.caller_location_ty())
        })
    }

    pub fn symbol_addr(&mut self, sym: IrSym) -> Value {
        self.bcx.symbol_addr(sym, 0)
    }

    /// Calls a libc/compiler-builtins function by name.
    pub fn lib_call(&mut self, name: &str, params: &[Type], returns: &[Type], args: &[Value]) -> smallvec::SmallVec<[Value; 2]> {
        let id = self.mcx.lib_func(name, params, returns);
        let inst = self.bcx.call(id, args, returns);
        self.bcx.func.inst_results(inst).collect()
    }
}

// ================================================================ SSA analysis

/// Per-function local tables. Retain the allocations for the next body
/// in this CGU, never the places or stack slot numbers of its predecessor.
#[derive(Default)]
struct LocalScratch<'tcx> {
    info: IndexVec<Local, LocalInfo<'tcx>>,
    places: IndexVec<Local, CPlace<'tcx>>,
    slots: IndexVec<Local, Option<StackSlot>>,
}

struct SsaAnalysis<'a, 'm, 'f, 'tcx> {
    fx: &'a FunctionCx<'m, 'f, 'tcx>,
    locals: &'a mut IndexVec<Local, LocalInfo<'tcx>>,
}

#[derive(Copy, Clone)]
pub(crate) struct LocalInfo<'tcx> {
    pub layout: TyAndLayout<'tcx>,
    pub needs_address: bool,
}

impl<'tcx> LocalInfo<'tcx> {
    fn new(tcx: TyCtxt<'tcx>, layout: TyAndLayout<'tcx>) -> Self {
        use rustc_target::spec::Arch;
        let needs_address = match layout.backend_repr {
            BackendRepr::Scalar(_) | BackendRepr::ScalarPair { .. } => false,
            // At O0 whole native vectors have no later promotion pass. Keep
            // the same carrier used by SIMD operands and direct results.
            BackendRepr::SimdVector { element, count }
                if tcx.sess.opts.optimize == rustc_session::config::OptLevel::No
                    && matches!(tcx.sess.target.arch, Arch::AArch64 | Arch::X86_64)
                    && layout.ty.is_simd()
                    && matches!(layout.size.bytes(), 8 | 16)
                    && element.size(&tcx.data_layout).bytes() * count.as_u64() == layout.size.bytes() => false,
            _ => true,
        };
        Self { layout, needs_address }
    }
}

impl<'tcx> Visitor<'tcx> for SsaAnalysis<'_, '_, '_, 'tcx> {
    fn visit_assign(&mut self, place: &Place<'tcx>, rvalue: &Rvalue<'tcx>, location: Location) {
        // Aggregate construction writes individual fields, even when the MIR
        // destination itself has no projections.
        if matches!(rvalue, Rvalue::Aggregate(..) | Rvalue::Repeat(..))
            && place.projection.is_empty()
            && matches!(self.locals[place.local].layout.backend_repr, BackendRepr::SimdVector { .. })
        {
            self.locals[place.local].needs_address = true;
        }
        self.super_assign(place, rvalue, location);
    }

    fn visit_place(&mut self, place: &Place<'tcx>, context: PlaceContext, _location: Location) {
        let local = &mut self.locals[place.local];
        // At O0 there is no later promotion pass to undo a spill. A borrow,
        // drop or asm output through a pointer only needs the address of
        // the pointee, so the pointer itself can stay in SSA.
        if local.needs_address
            || (matches!(place.projection.first(), Some(PlaceElem::Deref))
                && self.fx.tcx.sess.opts.optimize == rustc_session::config::OptLevel::No)
        {
            return;
        }
        match context {
            PlaceContext::NonMutatingUse(
                NonMutatingUseContext::SharedBorrow | NonMutatingUseContext::FakeBorrow | NonMutatingUseContext::RawBorrow,
            )
            | PlaceContext::MutatingUse(
                MutatingUseContext::Borrow
                | MutatingUseContext::RawBorrow
                | MutatingUseContext::Drop
                | MutatingUseContext::AsmOutput,
            ) => {
                local.needs_address = true;
                return;
            }
            _ => {}
        }
        if place.projection.is_empty() || matches!(place.projection.first(), Some(PlaceElem::Deref)) {
            return;
        }
        if matches!(local.layout.backend_repr, BackendRepr::SimdVector { .. }) {
            local.needs_address = true;
            return;
        }
        // Projections must stay within the SSA components of the local.
        let fx = self.fx;
        let mut layout = local.layout;
        for elem in place.projection {
            match elem {
                PlaceElem::Deref => return, // the rest is memory
                PlaceElem::Field(f, _) => {
                    let fl = layout.field(fx, f.index());
                    if fl.is_zst() {
                        return;
                    }
                    if fx.scalar_projection(layout, fl, layout.fields.offset(f.index())).is_none() {
                        local.needs_address = true;
                        return;
                    }
                    layout = fl;
                }
                PlaceElem::Downcast(_, v) => layout = layout.for_variant(fx, v),
                PlaceElem::OpaqueCast(_) | PlaceElem::UnwrapUnsafeBinder(_) => {
                    local.needs_address = true;
                    return;
                }
                _ => {
                    local.needs_address = true;
                    return;
                }
            }
        }
    }
}

// =================================================================== codegen_fn

/// Index of the file of `span` in the module's debug info, its line and
/// its column (1-based, in bytes from the start of the line, as with the
/// LLVM backend: no scan of the source text; 0 for a position without a
/// line).
pub(crate) fn debug_loc(mcx: &mut ModuleCx<'_>, span: Span) -> Option<(u32, u32, u32)> {
    if span.is_dummy() || mcx.module.decls.debug.is_none() {
        return None;
    }
    let pos = span.lo();
    if let Some((lo, hi, file, line)) = mcx.last_debug_line
        && pos >= lo
        && pos < hi
    {
        return Some((file, line, (pos - lo).0 + 1));
    }
    if let Some((ref sf, file)) = mcx.last_debug_file
        && pos >= sf.start_pos
        && pos < sf.end_position()
    {
        let (line, col) = match sf.lookup_line(sf.relative_position(pos)) {
            Some(idx) => {
                let bounds = sf.line_bounds(idx);
                let line = (idx + 1) as u32;
                mcx.last_debug_line = Some((bounds.start, bounds.end, file, line));
                (line, (pos - bounds.start).0 + 1)
            }
            None => (0, 0),
        };
        return Some((file, line, col));
    }
    let dbg = mcx.module.decls.debug.as_mut()?;
    let (source, line_idx) = match mcx.tcx.sess.source_map().lookup_line(pos) {
        Ok(loc) => (loc.sf, Some(loc.line)),
        Err(empty_file) => (empty_file, None),
    };
    let remapped = !mcx.tcx.sess.opts.remap_path_prefix.is_empty()
        || mcx.tcx.sess.opts.unstable_opts.remap_cwd_prefix.is_some();
    let file = *mcx.debug_files.entry(source.start_pos).or_insert_with(|| {
        // `--remap-path-prefix` decides, as with the other backends. Without
        // it the standard library's sources keep their local names.
        let name = if remapped {
            source.name.display(rustc_span::RemapPathScopeComponents::DEBUGINFO).to_string()
        } else {
            source.name.prefer_local_unconditionally().to_string()
        };
        // Different source files can have the same displayed name.
        *mcx.debug_file_names.entry(name).or_insert_with_key(|name| {
            dbg.files.push(name.clone());
            (dbg.files.len() - 1) as u32
        })
    });
    let (line, col) = match line_idx {
        Some(idx) => {
            let bounds = source.line_bounds(idx);
            let line = (idx + 1) as u32;
            mcx.last_debug_line = Some((bounds.start, bounds.end, file, line));
            (line, (pos - bounds.start).0 + 1)
        }
        None => (0, 0),
    };
    mcx.last_debug_file = Some((source, file));
    Some((file, line, col))
}

/// Stamps instructions in `[before..after)` with the packed source location
/// of `source` (only called when `after > before`).
#[inline]
fn stamp_debug_loc(
    fx: &mut FunctionCx<'_, '_, '_>,
    before: usize,
    after: usize,
    source: SourceInfo,
    entered: &mut FxHashSet<SourceScope>,
) {
    let loc = packed_debug_loc(fx, source.span);
    fx.bcx.func.locs.resize(before, 0);
    fx.bcx.func.locs.resize(after, loc);
    // Only the entry of an inlined scope may borrow the caller's line.
    let scope = &fx.mir.source_scopes[source.scope];
    if fx.debug_locals == DebugLocals::Optimized
        && let Some((_, call)) = scope.inlined
        && entered.insert(source.scope)
        && let Some(i) = fx.bcx.func.inline_entry_store(before..after)
    {
        let call_loc = packed_debug_loc(fx, call);
        if call_loc != 0 {
            fx.bcx.func.locs[i] = call_loc;
        }
    }
}

fn packed_debug_loc(fx: &mut FunctionCx<'_, '_, '_>, span: Span) -> u64 {
    if let Some((prev_span, prev_loc)) = fx.last_debug_span
        && prev_span == span
    {
        prev_loc
    } else {
        // A statement from a macro expansion is at the macro's use (what
        // `#[collapse_debuginfo]` asks for, as with the LLVM backend).
        let collapsed = if span.is_dummy() || span.ctxt() == fx.mir.span.ctxt() {
            span
        } else {
            rustc_span::hygiene::walk_chain_collapsed(span, fx.mir.span)
        };
        let loc = match debug_loc(fx.mcx, collapsed) {
            Some((file, line, col)) => forge_ir::pack_loc(file, line, col),
            None => 0,
        };
        fx.last_debug_span = Some((span, loc));
        loc
    }
}

/// A function's name as LLVM's CodeView has it: its scope's path, its
/// name and its generic arguments, as in
/// `core::fmt::rt::Argument::new_display<u32>`. An inherent method is
/// scoped by its self type, as `rustc_codegen_llvm` scopes it.
fn codeview_name<'tcx>(tcx: TyCtxt<'tcx>, instance: Instance<'tcx>) -> String {
    use rustc_codegen_ssa::debuginfo::type_names;
    let def_id = instance.def_id();
    let typing_env = ty::TypingEnv::fully_monomorphized();
    let mut name = String::with_capacity(64);
    let self_ty = tcx.inherent_impl_of_assoc(def_id).map(|imp| {
        tcx.instantiate_and_normalize_erasing_regions(instance.args, typing_env, tcx.type_of(imp))
    });
    match self_ty.as_ref().map(|t| (t, t.kind())) {
        Some((&t, &ty::Adt(def, _))) if !def.is_box() => {
            if tcx.sess.opts.debuginfo == rustc_session::config::DebugInfo::Full && !t.has_param() {
                name.push_str(&type_names::compute_debuginfo_type_name(tcx, t, true));
            } else {
                type_names::push_item_name(tcx, def.did(), true, &mut name);
            }
        }
        _ => {
            if let Some(index) = tcx.def_key(def_id).parent {
                type_names::push_item_name(tcx, rustc_hir::def_id::DefId { krate: def_id.krate, index }, true, &mut name);
            }
        }
    }
    if !name.is_empty() {
        name.push_str("::");
    }
    type_names::push_item_name(tcx, def_id, false, &mut name);
    // A closure has the generic arguments of the function it is in. An
    // instance's arguments are not always normalized: a provided trait
    // method reached through an impl has the impl's trait arguments, as
    // `<I as Stream>::Slice` for `impl<I: Stream> Parser<I, I::Slice>`, and
    // `push_generic_args` asserts that they are (#1243). They are normalized
    // first, as `rustc_codegen_llvm` does.
    let generics = tcx.generics_of(tcx.typeck_root_def_id(def_id));
    let args = instance.args.truncate_to(tcx, generics);
    let args = tcx.normalize_erasing_regions(typing_env, ty::Unnormalized::new_wip(args));
    type_names::push_generic_args(tcx, args, &mut name);
    name
}

fn debug_type_kind(ty: Ty<'_>, size: u32, ptr_bytes: u32) -> forge_ir::DebugTypeKind {
    use forge_ir::DebugTypeKind;
    if ty.is_bool() {
        DebugTypeKind::Bool
    } else if ty.is_char() {
        DebugTypeKind::Char
    } else if ty.is_floating_point() {
        DebugTypeKind::Float
    } else if matches!(ty.kind(), ty::Int(_)) {
        DebugTypeKind::Signed
    } else if matches!(ty.kind(), ty::Uint(_)) {
        DebugTypeKind::Unsigned
    } else if matches!(ty.kind(), ty::Ref(..) | ty::RawPtr(..) | ty::FnPtr(..)) && size == ptr_bytes {
        DebugTypeKind::Pointer
    } else if size == 0 {
        DebugTypeKind::Unit
    } else {
        DebugTypeKind::Composite
    }
}

/// Only describe single-assignment places. A second assignment, a mutable
/// borrow or a partial definition could leave a stale copy in the slot.
struct DebugDefinitions(IndexVec<Local, u8>);

impl<'tcx> Visitor<'tcx> for DebugDefinitions {
    fn visit_local(&mut self, local: Local, context: PlaceContext, location: Location) {
        let count = &mut self.0[local];
        match context {
            PlaceContext::MutatingUse(MutatingUseContext::Store)
                if location.block == START_BLOCK =>
            {
                *count = count.saturating_add(1);
            }
            PlaceContext::MutatingUse(_)
            | PlaceContext::NonMutatingUse(NonMutatingUseContext::RawBorrow) => *count = 2,
            PlaceContext::NonUse(visit::NonUseContext::StorageDead)
                if location.block == START_BLOCK =>
            {
                *count = 2
            }
            _ => {}
        }
    }
}

/// Collects named arguments and locals of `fx` that live in stack slots
/// (see [`FunctionCx::debug_locals`]).
fn collect_debug_vars(fx: &mut FunctionCx<'_, '_, '_>, func: FuncId) -> Vec<forge_ir::DebugVar> {
    if fx.debug_locals == DebugLocals::Off
        || fx.local_map.is_empty()
        || fx.mir.var_debug_info.is_empty()
    {
        return Vec::new();
    }
    let optimized = fx.debug_locals == DebugLocals::Optimized;
    let bindings = fx.mir.var_debug_info.iter().filter(|var| {
        !optimized
            || var
                .source_info
                .scope
                .inlined_instance(&fx.mir.source_scopes)
                .is_none()
    });
    let mut unique = FxHashMap::default();
    let definitions = optimized.then(|| {
        // DWARF children are flat. Even a constant or register-only binding
        // can hide a stack variable, so count names before filtering places.
        for var in bindings.clone() {
            unique
                .entry(var.name)
                .and_modify(|one| *one = false)
                .or_insert(true);
        }
        let mut defs = DebugDefinitions(IndexVec::from_elem_n(0, fx.mir.local_decls.len()));
        for arg in fx.mir.args_iter() {
            defs.0[arg] = 1;
        }
        defs.visit_body(fx.mir);
        defs
    });
    let ptr_bytes = fx.tcx.data_layout.pointer_size().bytes() as u32;
    let mut vars = Vec::new();
    for var in bindings {
        let VarDebugInfoContents::Place(place) = &var.value else { continue };
        if !place.projection.is_empty() {
            continue;
        }
        let Some(ptr) = fx.local_map.get(place.local).and_then(|p| p.try_to_ptr()) else { continue };
        let PointerBase::Stack(slot) = ptr.base else { continue };
        if let Some(defs) = &definitions
            && (defs.0[place.local] != 1 || var.composite.is_some() || !unique[&var.name])
        {
            continue;
        }
        let span = var.source_info.span;
        let layout = fx.layout_of(fx.monomorphize(fx.mir.local_decls[place.local].ty));
        if optimized
            && (ptr.offset != 0
                || !matches!(layout.backend_repr, BackendRepr::Scalar(_))
                || !layout.ty.is_freeze(fx.tcx, fx.typing_env()))
        {
            continue;
        }
        let Ok(type_size) = u32::try_from(layout.size.bytes()) else { continue };
        let Some((file, line, _)) = debug_loc(fx.mcx, span) else { continue };
        let type_name = rustc_codegen_ssa::debuginfo::type_names::compute_debuginfo_type_name(fx.tcx, layout.ty, true);
        let type_kind = debug_type_kind(layout.ty, type_size, ptr_bytes);
        vars.push(forge_ir::DebugVar {
            func,
            name: var.name.to_string(),
            type_name,
            type_size,
            type_kind,
            file,
            line,
            arg: var.argument_index.is_some(),
            slot: Some(slot.index() as u32),
            offset: ptr.offset,
        });
    }
    vars
}

fn record_debug_fn<'tcx>(mcx: &mut ModuleCx<'tcx>, instance: Instance<'tcx>, func: FuncId, symbol_name: &str, span: Span) {
    let Some((file, line, _)) = debug_loc(mcx, span) else { return };
    let tcx = mcx.tcx;
    // MSVC debug info is CodeView, which names a function by its full path.
    let name = if tcx.sess.target.is_like_msvc {
        codeview_name(tcx, instance)
    } else {
        mcx.def_path_names
            .entry(instance.def_id())
            .or_insert_with(|| rustc_middle::ty::print::with_no_trimmed_paths!(tcx.def_path_str(instance.def_id())))
            .clone()
    };
    let dbg = mcx.module.decls.debug.as_mut().unwrap();
    dbg.funcs.push(forge_ir::DebugFunc {
        func,
        name,
        linkage_name: symbol_name.strip_prefix('\x01').unwrap_or(symbol_name).to_string(),
        file,
        line,
    });
}

pub(crate) fn codegen_fn<'tcx>(mcx: &mut ModuleCx<'tcx>, instance: Instance<'tcx>, optimize: OptimizeAttr) {
    let tcx = mcx.tcx;
    let func_id = mcx.get_func(instance);
    let mir = tcx.instance_mir(instance.def);
    mcx.note_no_builtins(instance, mir);
    let fn_abi = mcx.fn_abi(instance);
    let decl = mcx.module.decls.func(func_id);

    let mut func = std::mem::take(&mut mcx.func_scratch);
    func.name.clone_from(&decl.name);
    func.sig.clone_from(&decl.sig);
    func.ptr_32 = mcx.module.decls.ptr_32;
    let blocks = mir.basic_blocks.len();
    // Account for terminators separately: calls and their arguments use
    // more instructions than the typical MIR statement. Reserving twice
    // the statement count for every array overallocates on bodies with
    // many storage markers, and all these bodies coexist until emission.
    let statements: usize = mir.basic_blocks.iter().map(|bb| bb.statements.len()).sum();
    let est_insts = (statements + statements / 4 + 4 * blocks).max(12);
    func.blocks.reserve(blocks);
    func.layout.reserve(blocks);
    func.insts.reserve(est_insts);
    func.results.reserve(est_insts);
    // Stores and branches have no results. Only variable-length
    // operand lists (call and edge arguments, returns) use the pool.
    func.values.reserve((statements + 3 * blocks).max(8));
    func.pool.reserve(statements / 2 + blocks);
    if tcx.sess.target.arch == rustc_target::spec::Arch::AArch64 {
        let fp16 = match mcx.explicit_fp16 {
            Some(v) => v,
            None => *mcx
                .fp16_defs
                .entry(instance.def_id())
                .or_insert_with(|| target_features(tcx, Some(instance.def_id())).any(|f| f == "fp16")),
        };
        func.aarch64_fp16 = Some(fp16);
    }
    func.stack_protector = mcx.stack_protector;
    // Match rustc_codegen_llvm: size selects both optsize and minsize.
    // Speed cancels a crate's size preference without raising its level.
    match optimize {
        OptimizeAttr::Size => func.opt_size = forge_ir::OptSize::MinSize,
        OptimizeAttr::Speed => func.opt_speed = true,
        OptimizeAttr::Default | OptimizeAttr::DoNotOptimize => {}
    }
    if mcx.module.decls.debug.is_some() {
        func.locs.reserve(est_insts);
        record_debug_fn(mcx, instance, func_id, &func.name, mir.span);
    }
    let target_supports_debug_vars = matches!(
        tcx.sess.target.arch,
        rustc_target::spec::Arch::X86_64 | rustc_target::spec::Arch::AArch64
    ) && (!tcx.sess.target.is_like_windows
        || tcx.sess.target.is_like_msvc);
    let debug_locals = if mcx.module.decls.debug.is_none()
        || tcx.sess.opts.debuginfo != rustc_session::config::DebugInfo::Full
        || !target_supports_debug_vars
    {
        DebugLocals::Off
    } else if tcx.sess.opts.optimize == rustc_session::config::OptLevel::No {
        DebugLocals::Pinned
    } else if tcx.sess.target.is_like_windows {
        DebugLocals::Off
    } else {
        DebugLocals::Optimized
    };
    let mut ssa = std::mem::take(&mut mcx.ssa);
    let mut locals = std::mem::take(&mut mcx.local_scratch);
    locals.info.raw.reserve(mir.local_decls.len());
    locals.places.raw.reserve(mir.local_decls.len());
    let debug_vars;
    {
        let mut bcx = FunctionBuilder::new(&mut func, &mut ssa);
        for bb in mir.basic_blocks.indices() {
            let block = bcx.create_block();
            debug_assert_eq!(block.index(), bb.index());
        }
        // MIR's start block has no predecessors. Define the ABI parameters
        // there so even a leaf function needs just one Forge block.
        let start_block = Block::new(START_BLOCK.index());
        let mut fx = FunctionCx {
            mcx: &mut *mcx,
            tcx,
            instance,
            mir,
            fn_abi,
            bcx,
            local_map: locals.places,
            caller_location: None,
            emit_nonnull: tcx.sess.opts.optimize != rustc_session::config::OptLevel::No,
            assumed_condition: None,
            unwind_dest: None,
            landing_pads: FxHashMap::default(),
            terminate_pads: Vec::new(),
            exc_var: None,
            storage_slots: locals.slots,
            last_debug_span: None,
            debug_locals,
            widening: None,
        };
        codegen_fn_body(&mut fx, start_block, &mut locals.info);
        debug_vars = collect_debug_vars(&mut fx, func_id);
        fx.bcx.finalize();
        locals.places = fx.local_map;
        locals.slots = fx.storage_slots;
    }
    // A very large generated body should not pin its scratch space
    // through the rest of the compilation unit.
    if locals.info.raw.capacity() <= 4096 {
        locals.info.raw.clear();
        locals.places.raw.clear();
        locals.slots.raw.clear();
        mcx.local_scratch = locals;
    }
    if !debug_vars.is_empty()
        && let Some(dbg) = mcx.module.decls.debug.as_mut()
    {
        if debug_locals == DebugLocals::Optimized {
            func.debug_slot_map = (0..func.slots.len()).map(StackSlot::new).collect();
        }
        dbg.vars.extend(debug_vars);
    }
    if mcx.unwind {
        // One landing-pad block per unwind edge, without block arguments:
        // the optimizer then never has to compute anything "on" an unwind
        // edge (which leaves from the middle of its block).
        forge_ir::unwind::split_unwind_edges(&mut func);
    }
    mcx.ssa = ssa;
    if tcx.sess.opts.optimize != rustc_session::config::OptLevel::No {
        mark_pointer_params(tcx, &mut func, fn_abi);
    }

    if let Some(filter) = &mcx.dump_ir
        && func.name.contains(filter.as_str())
    {
        eprintln!("{}", forge_ir::print::function_to_string(&func, Some(&mcx.module.decls)));
    }
    // (Per function: the environment is read once.)
    static VERIFY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if (cfg!(debug_assertions) || *VERIFY.get_or_init(|| crate::env_flag("FORGE_VERIFY")))
        && let Err(e) = forge_ir::verify::verify_function(&func, Some(&mcx.module.decls))
    {
        eprintln!("{}", forge_ir::print::function_to_string(&func, Some(&mcx.module.decls)));
        tcx.dcx().fatal(format!("{e}"));
    }
    if tcx.sess.opts.optimize == rustc_session::config::OptLevel::No {
        // Compiled as soon as its unit is lowered: it does not wait.
        mcx.module.define_func(func_id, func);
        return;
    }
    mcx.module.define_func(func_id, func.take_exact());
    // As for the tables of MIR locals: not the room of a very large body.
    if func.insts.capacity() <= 1 << 14 {
        mcx.func_scratch = func;
    }
}

/// Records what rustc guarantees about the memory behind each pointer
/// parameter, see [`crate::abi::PointerFacts`]. The `ro_args` pass flags
/// loads through the readonly ones `readonly notrap scoped` (also after
/// inlining), so LICM can hoist them, e.g. a sort pivot. An `ro_args` entry
/// may cover 0 bytes (`&[T]`): the memory stays unchanged, but no load is
/// known not to trap.
fn mark_pointer_params<'tcx>(
    tcx: TyCtxt<'tcx>,
    func: &mut forge_ir::Function,
    fn_abi: &rustc_target::callconv::FnAbi<'tcx, rustc_middle::ty::Ty<'tcx>>,
) {
    if fn_abi.c_variadic {
        return;
    }
    let Some(entry) = func.entry_block() else { return };
    let num_params = func.block_params(entry).len();
    crate::abi::for_each_pointer_fact(tcx, fn_abi, num_params, |idx, facts| {
        if facts.noalias {
            func.noalias_args.push(idx);
        }
        if facts.dereferenceable > 0 {
            func.deref_args.push((idx, facts.dereferenceable));
        }
        if facts.readonly {
            func.ro_args.push((idx, facts.dereferenceable));
        }
    });
    crate::abi::for_each_ro_slice(tcx, fn_abi, num_params, |ptr_idx, len_idx, elem_bytes| {
        func.ro_slices.push((ptr_idx, len_idx, elem_bytes));
    });
    // An argument that the prelude marks `nonnull` (`NonZero*`, `Box`, ..) is
    // nonzero for the whole call. Record it now: once passes have moved such
    // markers above guards, their place proves nothing. (Only as far as every
    // call gets: a marker below something that may not return is no promise.)
    use forge_ir::{InstData, ValueDef};
    let nonzero: smallvec::SmallVec<[u32; 4]> = func
        .block_insts(entry)
        .iter()
        .map(|&i| func.inst(i))
        .take_while(|d| d.is_removable_if_unused() || matches!(d, InstData::Store { flags, .. } if !flags.contains(MemFlags::VOLATILE)))
        .filter_map(|d| match *d {
            InstData::Unary { op: UnaryOp::NonNull, arg, .. } => match func.value_def(arg) {
                ValueDef::Param(b, idx) if b == entry => Some(u32::from(idx)),
                _ => None,
            },
            _ => None,
        })
        .collect();
    for idx in nonzero {
        if !func.deref_args.iter().any(|&(k, _)| k == idx) {
            func.deref_args.push((idx, 0));
        }
    }
}

/// Returns true when `def_id`'s optimized MIR is small (`<= 32` blocks) and
/// every normal path from `START_BLOCK` to `Return` passes through a `#[cold]`
/// or diverging call (transitively up to `depth <= 3`), with at least one
/// `Return` reachable behind those cold blocks.
fn mir_returns_through_cold_def<'tcx>(
    tcx: TyCtxt<'tcx>,
    cache: &mut FxHashMap<rustc_hir::def_id::DefId, bool>,
    def_id: rustc_hir::def_id::DefId,
    depth: u8,
) -> bool {
    if let Some(&cached) = cache.get(&def_id) {
        return cached;
    }
    if depth > 3 {
        return false;
    }
    cache.insert(def_id, false);
    if tcx.is_foreign_item(def_id) || !tcx.is_mir_available(def_id) {
        return false;
    }
    let mir = tcx.optimized_mir(def_id);
    let n = mir.basic_blocks.len();
    if n == 0 || n > 32 {
        return false;
    }
    let mut seen = 1u32 << mir::START_BLOCK.as_u32();
    let mut stack: smallvec::SmallVec<[mir::BasicBlock; 16]> = smallvec::SmallVec::new();
    let mut cold: smallvec::SmallVec<[mir::BasicBlock; 8]> = smallvec::SmallVec::new();
    stack.push(mir::START_BLOCK);
    while let Some(bb) = stack.pop() {
        match &mir.basic_blocks[bb].terminator().kind {
            TerminatorKind::Return => return false,
            TerminatorKind::Call { func, destination, target, .. } => {
                let is_cold = target.is_none()
                    || match *func.ty(mir, tcx).kind() {
                        ty::FnDef(callee_did, _) => {
                            let flags = tcx.codegen_fn_attrs(callee_did).flags;
                            flags.contains(CodegenFnAttrFlags::COLD)
                                || mir_returns_through_cold_def(tcx, cache, callee_did, depth + 1)
                                || target.is_some_and(|t| {
                                    mir_call_only_ok_variant_cold(tcx, cache, mir, t, destination.local, callee_did, depth + 1)
                                })
                        }
                        _ => false,
                    };
                if is_cold {
                    cold.push(bb);
                    continue;
                }
                if let Some(t) = *target {
                    let bit = 1u32 << t.as_u32();
                    if seen & bit == 0 {
                        seen |= bit;
                        stack.push(t);
                    }
                }
            }
            TerminatorKind::Goto { target, .. }
            | TerminatorKind::Assert { target, .. }
            | TerminatorKind::Drop { target, .. } => {
                let bit = 1u32 << target.as_u32();
                if seen & bit == 0 {
                    seen |= bit;
                    stack.push(*target);
                }
            }
            TerminatorKind::SwitchInt { targets, .. } => {
                for &t in targets.all_targets() {
                    let bit = 1u32 << t.as_u32();
                    if seen & bit == 0 {
                        seen |= bit;
                        stack.push(t);
                    }
                }
            }
            TerminatorKind::Unreachable
            | TerminatorKind::UnwindResume
            | TerminatorKind::UnwindTerminate(_) => {}
            _ => return false,
        }
    }
    if cold.is_empty() {
        return false;
    }
    let mut cseen = 0u32;
    for &bb in &cold {
        cseen |= 1u32 << bb.as_u32();
    }
    let mut res = false;
    while let Some(bb) = cold.pop() {
        match &mir.basic_blocks[bb].terminator().kind {
            TerminatorKind::Return => {
                res = true;
                break;
            }
            TerminatorKind::Goto { target, .. }
            | TerminatorKind::Assert { target, .. }
            | TerminatorKind::Drop { target, .. } => {
                let bit = 1u32 << target.as_u32();
                if cseen & bit == 0 {
                    cseen |= bit;
                    cold.push(*target);
                }
            }
            TerminatorKind::Call { target: Some(target), .. } => {
                let bit = 1u32 << target.as_u32();
                if cseen & bit == 0 {
                    cseen |= bit;
                    cold.push(*target);
                }
            }
            TerminatorKind::SwitchInt { targets, .. } => {
                for &t in targets.all_targets() {
                    let bit = 1u32 << t.as_u32();
                    if cseen & bit == 0 {
                        cseen |= bit;
                        cold.push(t);
                    }
                }
            }
            _ => {}
        }
    }
    cache.insert(def_id, res);
    res
}

/// Checks whether `target` immediately switches on `discriminant(dst_local)`
/// where every branch except one variant `ok_val` terminates in a `#[cold]` or
/// diverging call (or `Unreachable`), and in `callee_did`'s MIR every path
/// returning variant `ok_val` passes through a `#[cold]` call.
///
/// Handles wrappers like `RawVec::grow_one` -> `RawVecInner::grow_amortized` ->
/// `#[cold] finish_grow` where the early error paths return `Err` and the caller
/// sends `Err` to `#[cold] handle_error`.
fn mir_call_only_ok_variant_cold<'tcx>(
    tcx: TyCtxt<'tcx>,
    cache: &mut FxHashMap<rustc_hir::def_id::DefId, bool>,
    caller_mir: &mir::Body<'tcx>,
    target: mir::BasicBlock,
    dst_local: mir::Local,
    callee_did: rustc_hir::def_id::DefId,
    depth: u8,
) -> bool {
    if depth > 3 || tcx.is_foreign_item(callee_did) || !tcx.is_mir_available(callee_did) {
        return false;
    }
    let bbd = &caller_mir.basic_blocks[target];
    let TerminatorKind::SwitchInt { discr, targets } = &bbd.terminator().kind else {
        return false;
    };
    let discr_local = match discr {
        Operand::Copy(p) | Operand::Move(p) => p.as_local(),
        _ => None,
    };
    let Some(discr_local) = discr_local else { return false };
    let reads_dst_discr = bbd.statements.iter().rev().any(|st| {
        matches!(
            &st.kind,
            StatementKind::Assign(b)
                if matches!(&**b, (lhs, Rvalue::Discriminant(rhs)) if lhs.as_local() == Some(discr_local) && rhs.as_local() == Some(dst_local))
        )
    });
    if !reads_dst_discr {
        return false;
    }
    let block_is_cold_exit = |bb: mir::BasicBlock| -> bool {
        match &caller_mir.basic_blocks[bb].terminator().kind {
            TerminatorKind::Unreachable => true,
            TerminatorKind::Call { func, target, .. } => {
                target.is_none()
                    || matches!(*func.ty(caller_mir, tcx).kind(), ty::FnDef(d, _) if tcx.codegen_fn_attrs(d).flags.contains(CodegenFnAttrFlags::COLD))
            }
            _ => false,
        }
    };
    if !block_is_cold_exit(targets.otherwise()) {
        return false;
    }
    let mut ok_val: Option<u128> = None;
    for (val, bb) in targets.iter() {
        if !block_is_cold_exit(bb) {
            if ok_val.is_some() {
                return false;
            }
            ok_val = Some(val);
        }
    }
    let Some(ok_val) = ok_val else { return false };

    let mir = tcx.optimized_mir(callee_did);
    let n = mir.basic_blocks.len();
    if n == 0 || n > 32 {
        return false;
    }
    // Helper: if `bb` explicitly sets `RETURN_PLACE` to a variant != `ok_val`
    // and never touches it after, any path through `bb` straight to `Return`
    // cannot return `ok_val`.
    let sets_other_variant = |bb: mir::BasicBlock| -> bool {
        for st in mir.basic_blocks[bb].statements.iter().rev() {
            match &st.kind {
                StatementKind::SetDiscriminant { place, variant_index } if place.as_local() == Some(mir::RETURN_PLACE) => {
                    return u128::from(variant_index.as_u32()) != ok_val;
                }
                StatementKind::Assign(b) if b.0.as_local() == Some(mir::RETURN_PLACE) => {
                    return matches!(
                        &b.1,
                        Rvalue::Aggregate(kind, _)
                            if matches!(&**kind, mir::AggregateKind::Adt(_, vi, _, _, _) if u128::from(vi.as_u32()) != ok_val)
                    );
                }
                _ => {}
            }
        }
        false
    };
    let touches_ret = |bb: mir::BasicBlock| -> bool {
        mir.basic_blocks[bb].statements.iter().any(|st| match &st.kind {
            StatementKind::SetDiscriminant { place, .. } => place.local == mir::RETURN_PLACE,
            StatementKind::Assign(b) => b.0.local == mir::RETURN_PLACE,
            _ => false,
        })
    };
    // Follow Goto chains to see if a block that set a non-ok variant goes
    // straight to `Return` without modifying `RETURN_PLACE`.
    let returns_other_variant = |start: mir::BasicBlock| -> bool {
        if !sets_other_variant(start) {
            return false;
        }
        let mut cur = start;
        for _ in 0..8 {
            match &mir.basic_blocks[cur].terminator().kind {
                TerminatorKind::Return => return true,
                TerminatorKind::Goto { target, .. } | TerminatorKind::Drop { target, .. } => {
                    if touches_ret(*target) {
                        return false;
                    }
                    cur = *target;
                }
                _ => return false,
            }
        }
        false
    };

    let mut seen = 1u32 << mir::START_BLOCK.as_u32();
    let mut stack: smallvec::SmallVec<[mir::BasicBlock; 16]> = smallvec::SmallVec::new();
    let mut cold: smallvec::SmallVec<[mir::BasicBlock; 8]> = smallvec::SmallVec::new();
    stack.push(mir::START_BLOCK);
    while let Some(bb) = stack.pop() {
        if returns_other_variant(bb) {
            continue;
        }
        match &mir.basic_blocks[bb].terminator().kind {
            TerminatorKind::Return => return false,
            TerminatorKind::Call { func, target, .. } => {
                let is_cold = target.is_none()
                    || match *func.ty(mir, tcx).kind() {
                        ty::FnDef(d, _) => {
                            let flags = tcx.codegen_fn_attrs(d).flags;
                            flags.contains(CodegenFnAttrFlags::COLD)
                                || mir_returns_through_cold_def(tcx, cache, d, depth + 1)
                        }
                        _ => false,
                    };
                if is_cold {
                    cold.push(bb);
                    continue;
                }
                if let Some(t) = *target {
                    let bit = 1u32 << t.as_u32();
                    if seen & bit == 0 {
                        seen |= bit;
                        stack.push(t);
                    }
                }
            }
            TerminatorKind::Goto { target, .. }
            | TerminatorKind::Assert { target, .. }
            | TerminatorKind::Drop { target, .. } => {
                let bit = 1u32 << target.as_u32();
                if seen & bit == 0 {
                    seen |= bit;
                    stack.push(*target);
                }
            }
            TerminatorKind::SwitchInt { targets, .. } => {
                for &t in targets.all_targets() {
                    let bit = 1u32 << t.as_u32();
                    if seen & bit == 0 {
                        seen |= bit;
                        stack.push(t);
                    }
                }
            }
            TerminatorKind::Unreachable
            | TerminatorKind::UnwindResume
            | TerminatorKind::UnwindTerminate(_) => {}
            _ => return false,
        }
    }
    !cold.is_empty()
}

/// Leaf functions of std's runtime that never unwind. They are not
/// generic and not `#[inline]`: a program calls the copy compiled into
/// libstd, whose body Forge never sees, so nothing infers it (LLVM does,
/// from std's bitcode, when std takes part in LTO). Every `MutexGuard`
/// drop calls the first two; a landing pad for them is dead code.
///
/// * `panic_count::is_zero_slow_path` reads a `const` thread-local `Cell`
///   that has no destructor (`LocalKey::with` cannot fail on those);
/// * the pthread mutex `unlock` and both `drop`s are libc calls
///   (`pthread_mutex_unlock`, `_trylock`, `_destroy`) whose results only
///   `debug_assert!`s read, off in the libstd that ships.
///
/// Matched by the path of the function or, for a method, of its type.
fn std_leaf_never_unwinds<'tcx>(tcx: TyCtxt<'tcx>, instance: Instance<'tcx>) -> bool {
    let did = instance.def_id();
    if did.is_local() || !matches!(instance.def, ty::InstanceKind::Item(_)) || tcx.crate_name(did.krate) != rustc_span::sym::std {
        return false;
    }
    let Some(name) = tcx.opt_item_name(did) else { return false };
    if !matches!(name.as_str(), "is_zero_slow_path" | "unlock" | "drop") {
        return false;
    }
    // Only the libstd that ships with the toolchain (debug assertions off,
    // checked above): a std built from source (`-Zbuild-std`,
    // `FORGE_BUILD_STD`) may have its `debug_assert!`s on, and those panic.
    let src = tcx.used_crate_source(did.krate);
    if !src.rlib.as_ref().is_some_and(|p| p.to_string_lossy().contains("/lib/rustlib/")) {
        return false;
    }
    let parent = tcx.parent(did);
    let owner = if matches!(tcx.def_kind(parent), rustc_hir::def::DefKind::Impl { .. }) {
        match tcx.type_of(parent).skip_binder().kind() {
            ty::Adt(adt, _) => adt.did(),
            _ => return false,
        }
    } else {
        parent
    };
    let owner = tcx.def_path(owner).to_string_no_crate_verbose();
    matches!(
        (owner.as_str(), name.as_str()),
        ("::panicking::panic_count", "is_zero_slow_path")
            | ("::sys::pal::unix::sync::mutex::Mutex", "unlock" | "drop")
            | ("::sys::sync::mutex::pthread::Mutex", "drop")
    )
}

/// An `assume` whose condition is known to be false in this session.
fn assumes_false<'tcx>(fx: &FunctionCx<'_, '_, 'tcx>, stmt: &Statement<'tcx>) -> bool {
    match &stmt.kind {
        StatementKind::Intrinsic(i) => match &**i {
            NonDivergingIntrinsic::Assume(Operand::RuntimeChecks(c)) => !c.value(fx.tcx.sess),
            _ => false,
        },
        _ => false,
    }
}

/// True only for integer SSA expressions known to represent 0 or 1.
fn is_boolean_ssa(f: &forge_ir::Function, value: Value, budget: u8) -> bool {
    use forge_ir::InstData;
    if budget == 0 { return false; }
    match f.value_inst_data(value) {
        Some(InstData::Icmp { .. } | InstData::Fcmp { .. }) => true,
        Some(InstData::Iconst { imm: 0 | 1, .. }) => true,
        Some(InstData::Unary { op: UnaryOp::Uext, arg, .. }) => is_boolean_ssa(f, *arg, budget - 1),
        _ => false,
    }
}

/// A boolean test expressed in terms of whether an SSA value is nonzero.
/// Strip only predicates with equivalent truth, never arbitrary equality
/// against 1: that is equivalent to a nonzero test only for a boolean.
fn condition_truth(f: &forge_ir::Function, mut value: Value, mut nonzero: bool) -> (Value, bool) {
    use forge_ir::InstData;
    for _ in 0..8 {
        value = f.resolve(value);
        match f.value_inst_data(value) {
            Some(InstData::Unary { op: UnaryOp::Uext, arg, .. }) => value = *arg,
            Some(InstData::Icmp { cc: cc @ (IntCC::Eq | IntCC::Ne), args: [a,b] }) => {
                let (inner, constant) = if let Some(k) = f.iconst_value(*b) {
                    (*a, k)
                } else if let Some(k) = f.iconst_value(*a) {
                    (*b, k)
                } else { break; };
                if constant == 0 {
                    nonzero ^= *cc == IntCC::Eq;
                } else if constant == 1 && is_boolean_ssa(f, inner, 8) {
                    nonzero ^= *cc == IntCC::Ne;
                } else {
                    break;
                }
                value = inner;
            }
            _ => break,
        }
    }
    (f.resolve(value), nonzero)
}

fn codegen_fn_body<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, start_block: Block, locals: &mut IndexVec<Local, LocalInfo<'tcx>>) {
    // Entry block params = function params.
    for i in 0..fx.bcx.func.sig.params.len() {
        let ty = fx.bcx.func.sig.params[i].ty;
        fx.bcx.append_block_param(start_block, ty);
    }
    fx.bcx.switch_to_block(start_block);
    fx.bcx.seal_block(start_block);
    // Compute each local's layout once for both SSA analysis and the
    // prelude. Stop before querying any temporary of an uncallable body.
    locals.push(LocalInfo::new(fx.tcx, fx.fn_abi.ret.layout));
    for (local, decl) in fx.mir.local_decls.iter_enumerated().skip(1) {
        let layout = fx.spanned_layout_of(fx.monomorphize(decl.ty), decl.source_info.span);
        if local.index() <= fx.mir.arg_count && layout.is_uninhabited() {
            fx.bcx.trap(1);
            return;
        }
        locals.push(LocalInfo::new(fx.tcx, layout));
    }
    SsaAnalysis { fx, locals }.visit_body(fx.mir);
    crate::abi::codegen_fn_prelude(fx, start_block, locals);

    fx.widening = crate::simd::find_chains(fx);
    let reachable = traversal::mono_reachable_as_bitset(fx.mir, fx.tcx, fx.instance);
    let predecessors = fx.mir.basic_blocks.predecessors();
    let mut entered = FxHashSet::default();
    for (bb, bb_data) in fx.mir.basic_blocks.iter_enumerated() {
        fx.assumed_condition = None;
        let block = fx.get_block(bb);
        fx.bcx.switch_to_block(block);
        // Lowering an incoming MIR edge can introduce intermediate Forge
        // blocks (e.g. landing pads), but emits the whole edge before it
        // moves to the next MIR block. Read directly through completed
        // predecessors instead of building and then removing trivial phis.
        if bb != START_BLOCK && predecessors[bb].iter().all(|&pred| pred < bb) {
            fx.bcx.seal_block(block);
        }
        if !reachable.contains(bb) || (bb_data.is_cleanup && !fx.mcx.unwind) {
            // panic=abort: cleanup blocks are dead.
            fx.bcx.set_cold(block);
            fx.bcx.trap(1);
            continue;
        }
        if bb_data.is_cleanup {
            fx.bcx.set_cold(block);
        }
        if bb_data.statements.iter().any(|s| assumes_false(fx, s)) {
            // `assume(false)`: reaching the block is UB. This is how MIR
            // spells a disabled `if ub_checks() { precondition_check() }`
            // whose else branch was unreachable.
            fx.bcx.set_cold(block);
            fx.bcx.trap(1);
            continue;
        }
        let debug = fx.mcx.module.decls.debug.is_some();
        if debug {
            for stmt in &bb_data.statements {
                let before = fx.bcx.func.insts.len();
                codegen_stmt(fx, stmt);
                let after = fx.bcx.func.insts.len();
                if after > before {
                    stamp_debug_loc(fx, before, after, stmt.source_info, &mut entered);
                }
            }
            let before = fx.bcx.func.insts.len();
            codegen_terminator(fx, bb, bb_data);
            let after = fx.bcx.func.insts.len();
            if after > before {
                stamp_debug_loc(fx, before, after, bb_data.terminator().source_info, &mut entered);
            }
        } else {
            for stmt in &bb_data.statements {
                codegen_stmt(fx, stmt);
            }
            codegen_terminator(fx, bb, bb_data);
        }
    }
}

/// The exception pointer variable of the function.
fn exc_var(fx: &mut FunctionCx<'_, '_, '_>) -> forge_ir::builder::Variable {
    if let Some(v) = fx.exc_var {
        return v;
    }
    let v = fx.bcx.declare_var(fx.ptr_ty());
    fx.exc_var = Some(v);
    v
}

/// Declares the personality routine of the functions with landing pads.
pub(crate) fn declare_personality(fx: &mut FunctionCx<'_, '_, '_>) {
    // WebAssembly has no unwind tables for a personality to read: the
    // engine finds the `try_table` that catches.
    if fx.mcx.module.decls.personality.is_some() || fx.tcx.sess.target.arch == rustc_target::spec::Arch::Wasm32 {
        return;
    }
    let id = match fx.tcx.lang_items().eh_personality() {
        Some(def_id) => fx.mcx.get_func(Instance::mono(fx.tcx, def_id)),
        None => fx.mcx.module.decls.declare_func("rust_eh_personality", Signature::default(), Linkage::Import),
    };
    fx.mcx.module.decls.personality = Some(id);
}

/// The block a call of the current terminator unwinds to, if it needs one.
fn unwind_block<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, action: UnwindAction, span: Span) -> Option<Block> {
    if !fx.mcx.unwind {
        return None;
    }
    let saved = fx.bcx.current_block();
    let pad = match action {
        UnwindAction::Continue | UnwindAction::Unreachable => return None,
        UnwindAction::Cleanup(bb) => {
            if let Some(&b) = fx.landing_pads.get(&bb) {
                return Some(b);
            }
            let pad = fx.bcx.create_block();
            fx.bcx.set_cold(pad);
            fx.bcx.switch_to_block(pad);
            let e = fx.bcx.landingpad();
            let var = exc_var(fx);
            fx.bcx.def_var(var, e);
            let target = fx.get_block(bb);
            fx.bcx.jump(target, &[]);
            fx.landing_pads.insert(bb, pad);
            pad
        }
        UnwindAction::Terminate(reason) => {
            if let Some(&(_, b)) = fx.terminate_pads.iter().find(|(r, _)| *r == reason) {
                return Some(b);
            }
            let pad = fx.bcx.create_block();
            fx.bcx.set_cold(pad);
            fx.bcx.switch_to_block(pad);
            fx.bcx.landingpad();
            codegen_panic_inner(fx, reason.lang_item(), &[], span);
            fx.terminate_pads.push((reason, pad));
            pad
        }
    };
    declare_personality(fx);
    if let Some(b) = saved {
        fx.bcx.switch_to_block(b);
    }
    Some(pad)
}

/// The type descriptor that the `catch (rust_panic&)` handler of
/// `catch_unwind` names on MSVC ([`forge_ir::unwind::MSVC_CATCH_TYPEINFO`]):
/// std's `TypeDescriptor` for panics (`panic_unwind/src/seh.rs`), which
/// `__CxxFrameHandler3` matches by name. One copy per link, as rustc's
/// `__rust_panic_type_info`.
pub(crate) fn define_msvc_catch_typeinfo(mcx: &mut ModuleCx<'_>) {
    use forge_ir::{DataKind, DataReloc, Linkage, Symbol};
    let name = forge_ir::unwind::MSVC_CATCH_TYPEINFO;
    if mcx.module.decls.data_by_name(name).is_some_and(|d| mcx.module.decls.data(d).linkage == Linkage::Weak) {
        return;
    }
    let vtable = mcx.module.declare_data("??_7type_info@@6B@", Linkage::Import, DataKind::ReadOnly);
    let id = mcx.module.declare_data(name, Linkage::Weak, DataKind::ReadOnly);
    let d = &mut mcx.module.decls.datas[id.index()];
    d.align = 8;
    d.bytes = [&[0u8; 16][..], b"rust_panic\0"].concat();
    d.relocs = vec![DataReloc { offset: 0, target: Symbol::Data(vtable), addend: 0, rel32: false }];
}

/// Ends the current block after a call that may unwind to the current
/// unwind destination; the code that follows runs when the call returns.
pub(crate) fn invoke_after_call(fx: &mut FunctionCx<'_, '_, '_>, can_unwind: bool) {
    if let Some(pad) = fx.unwind_dest
        && can_unwind
    {
        let cont = fx.bcx.create_block();
        // On MSVC a terminate pad is `catch (...)`, as rustc makes it: the
        // CRT would otherwise terminate without it when nothing catches.
        let catch = fx.mcx.msvc_eh && fx.terminate_pads.iter().any(|&(_, b)| b == pad);
        fx.bcx.invoke(cont, pad, catch);
        fx.bcx.switch_to_block(cont);
        fx.bcx.seal_block(cont);
    }
}

fn codegen_terminator<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, bb: BasicBlock, bb_data: &'tcx BasicBlockData<'tcx>) {
    if fx.widening.is_some() && crate::simd::codegen_chain_step(fx, bb) {
        return;
    }
    let source_info = bb_data.terminator().source_info;
    fx.unwind_dest = match &bb_data.terminator().kind {
        // On MSVC an exception that leaves cleanup code terminates in the
        // CRT: a call there that must not unwind needs no terminate pad.
        TerminatorKind::Call { unwind: UnwindAction::Terminate(_), .. }
        | TerminatorKind::Drop { unwind: UnwindAction::Terminate(_), .. }
        | TerminatorKind::Assert { unwind: UnwindAction::Terminate(_), .. }
        | TerminatorKind::InlineAsm { unwind: UnwindAction::Terminate(_), .. }
            if fx.mcx.msvc_eh && bb_data.is_cleanup =>
        {
            None
        }
        TerminatorKind::Call { unwind, .. }
        | TerminatorKind::Drop { unwind, .. }
        | TerminatorKind::Assert { unwind, .. }
        | TerminatorKind::InlineAsm { unwind, .. } => {
            unwind_block(fx, *unwind, source_info.span)
        }
        _ => None,
    };
    codegen_terminator_inner(fx, bb_data);
    fx.unwind_dest = None;
}

/// Whether the function being lowered may use `return_call`: the session's
/// `tail-call` feature (`-Ctarget-feature=+tail-call`,
/// `-Ctarget-cpu=bleeding-edge`), or its own
/// `#[target_feature(enable = "tail-call")]`.
fn wasm_tail_call_enabled(fx: &FunctionCx<'_, '_, '_>) -> bool {
    fx.mcx.module.decls.wasm_features.contains(forge_ir::WasmFeatures::TAIL_CALL)
        || fx.tcx.codegen_instance_attrs(fx.instance.def).target_features.iter().any(|f| f.name.as_str() == "tail-call")
}

fn codegen_terminator_inner<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, bb_data: &'tcx BasicBlockData<'tcx>) {
    let source_info = bb_data.terminator().source_info;
    match &bb_data.terminator().kind {
        TerminatorKind::Goto { target, .. } => {
            let block = fx.get_block(*target);
            fx.bcx.jump(block, &[]);
        }
        TerminatorKind::Return => crate::abi::codegen_return(fx),
        TerminatorKind::Assert { cond, expected, msg, target, unwind: _ } => {
            if !fx.tcx.sess.overflow_checks() && msg.is_optional_overflow_check() {
                let target = fx.get_block(*target);
                fx.bcx.jump(target, &[]);
                return;
            }
            let cond = codegen_operand(fx, cond).load_scalar(fx);
            let target = fx.get_block(*target);
            let failure = fx.bcx.create_block();
            fx.bcx.set_cold(failure);
            if *expected {
                fx.bcx.brif(cond, target, &[], failure, &[]);
            } else {
                fx.bcx.brif(cond, failure, &[], target, &[]);
            }
            fx.bcx.switch_to_block(failure);
            fx.bcx.seal_block(failure);
            if matches!(fx.tcx.sess.panic_strategy(), rustc_target::spec::PanicStrategy::ImmediateAbort) {
                fx.bcx.trap(2);
                return;
            }
            match &**msg {
                AssertKind::BoundsCheck { len, index } => {
                    let len = codegen_operand(fx, len).load_scalar(fx);
                    let index = codegen_operand(fx, index).load_scalar(fx);
                    let location = fx.get_caller_location(source_info).load_scalar(fx);
                    codegen_panic_inner(fx, LangItem::PanicBoundsCheck, &[index, len, location], source_info.span);
                }
                AssertKind::MisalignedPointerDereference { required, found } => {
                    let required = codegen_operand(fx, required).load_scalar(fx);
                    let found = codegen_operand(fx, found).load_scalar(fx);
                    let location = fx.get_caller_location(source_info).load_scalar(fx);
                    codegen_panic_inner(
                        fx,
                        LangItem::PanicMisalignedPointerDereference,
                        &[required, found, location],
                        source_info.span,
                    );
                }
                AssertKind::NullPointerDereference => {
                    let location = fx.get_caller_location(source_info).load_scalar(fx);
                    codegen_panic_inner(fx, LangItem::PanicNullPointerDereference, &[location], source_info.span);
                }
                AssertKind::NullReferenceConstructed => {
                    let location = fx.get_caller_location(source_info).load_scalar(fx);
                    codegen_panic_inner(fx, LangItem::PanicNullReferenceConstructed, &[location], source_info.span);
                }
                AssertKind::InvalidEnumConstruction(source) => {
                    let source = codegen_operand(fx, source).load_scalar(fx);
                    let location = fx.get_caller_location(source_info).load_scalar(fx);
                    codegen_panic_inner(
                        fx,
                        LangItem::PanicInvalidEnumConstruction,
                        &[source, location],
                        source_info.span,
                    );
                }
                _ => {
                    let location = fx.get_caller_location(source_info).load_scalar(fx);
                    codegen_panic_inner(fx, msg.panic_function(), &[location], source_info.span);
                }
            }
        }
        TerminatorKind::SwitchInt { discr, targets } => {
            let discr = codegen_operand(fx, discr);
            let switch_ty = discr.layout().ty;
            let discr = discr.load_scalar(fx);
            // Rust's NonZero::new_unchecked emits assume(discriminant ==
            // Some) followed by a second discriminant switch. Since both
            // refer to the same SSA value in this block, the switch already
            // has a known result. Do not add a runtime assertion.
            if let Some((assumed, assumed_nonzero)) = fx.assumed_condition
                && (switch_ty == fx.tcx.types.bool || is_boolean_ssa(fx.bcx.func, discr, 8))
            {
                let (source, nonzero) = condition_truth(fx.bcx.func, discr, true);
                if source == assumed {
                    let known = u128::from(nonzero == assumed_nonzero);
                    let target = targets.iter().find_map(|(v, b)| (v == known).then_some(b)).unwrap_or(targets.otherwise());
                    let target = fx.get_block(target);
                    fx.bcx.jump(target, &[]);
                    return;
                }
            }
            let otherwise = fx.get_block(targets.otherwise());
            let n = targets.iter().count();
            // The tag of a niche-encoded Option can be an integer
            // extension of a comparison. Only two outcomes are reachable
            // then, even if the MIR also has an otherwise edge.
            // Optimized builds keep the switch for the regular CFG passes.
            if n == 2
                && fx.tcx.sess.opts.optimize == rustc_session::config::OptLevel::No
                && is_boolean_ssa(fx.bcx.func, discr, 8)
            {
                let mut dest = [otherwise; 2];
                for (value, target) in targets.iter() {
                    if value <= 1 {
                        dest[value as usize] = fx.get_block(target);
                    }
                }
                fx.bcx.brif(discr, dest[1], &[], dest[0], &[]);
            } else if n == 1 {
                let (val, b) = targets.iter().next().unwrap();
                let b = fx.get_block(b);
                if val == 0 {
                    // discr == 0 ? b : otherwise
                    fx.bcx.brif(discr, otherwise, &[], b, &[]);
                } else if val == 1 && switch_ty == fx.tcx.types.bool {
                    fx.bcx.brif(discr, b, &[], otherwise, &[]);
                } else {
                    let c = fx.iconst_bits(fx.bcx.ty(discr), val);
                    let cmp = fx.bcx.icmp(IntCC::Eq, discr, c);
                    fx.bcx.brif(cmp, b, &[], otherwise, &[]);
                }
            } else {
                let ty = fx.bcx.ty(discr);
                if ty == Type::I128 {
                    // Lower to a compare chain.
                    for (val, b) in targets.iter() {
                        let b = fx.get_block(b);
                        let c = fx.iconst_bits(Type::I128, val);
                        let cmp = fx.bcx.icmp(IntCC::Eq, discr, c);
                        let next = fx.bcx.create_block();
                        fx.bcx.brif(cmp, b, &[], next, &[]);
                        fx.bcx.switch_to_block(next);
                        fx.bcx.seal_block(next);
                    }
                    fx.bcx.jump(otherwise, &[]);
                } else {
                    let cases: Vec<(u64, Block)> =
                        targets.iter().map(|(v, b)| ((v as u64) & ty.mask(), fx.get_block(b))).collect();
                    fx.bcx.switch(discr, &cases, otherwise);
                }
            }
        }
        TerminatorKind::Call { func, args, destination, target, fn_span, .. } => {
            crate::abi::codegen_terminator_call(
                fx,
                mir::SourceInfo { span: *fn_span, ..source_info },
                func,
                args,
                *destination,
                *target,
            );
        }
        TerminatorKind::TailCall { func, args, fn_span } => {
            // `become` of a `#[track_caller]` function gives it no caller
            // to track: rustc's backends say so where they emit the call.
            if let ty::FnDef(def_id, fn_args) = *fx.monomorphize(func.ty(fx.mir, fx.tcx)).kind()
                && Instance::expect_resolve(fx.tcx, fx.typing_env(), def_id, fn_args.no_bound_vars().unwrap(), *fn_span).def.requires_caller_location(fx.tcx)
                && let Some(hir_id) = source_info.scope.lint_root(&fx.mir.source_scopes)
            {
                fx.tcx.emit_node_lint(
                    rustc_lint_defs::builtin::TAIL_CALL_TRACK_CALLER,
                    hir_id,
                    rustc_errors::DiagDecorator(|d| {
                        d.primary_message("tail calling a function marked with `#[track_caller]` has no special effect").span(*fn_span);
                    }),
                );
            }
            let source_info = mir::SourceInfo { span: *fn_span, ..source_info };
            // wasm32 has no tail call unless the feature gives it one, and
            // a call that keeps its caller's frame overflows the stack of a
            // program written for one that does not: refuse it (LLVM does),
            // or mark the call for `forge-wasm` to guarantee.
            if fx.tcx.sess.target.arch == rustc_target::spec::Arch::Wasm32 {
                if !wasm_tail_call_enabled(fx) {
                    fx.tcx.dcx().span_fatal(*fn_span, "explicit tail calls need -Ctarget-feature=+tail-call on wasm32");
                }
                // No copy of this function elsewhere: its tail calls would
                // not be in tail position there.
                let id = fx.mcx.get_func(fx.instance);
                fx.mcx.module.decls.funcs[id.index()].inline = InlineHint::Never;
            }
            crate::abi::codegen_tail_call(fx, source_info, func, args);
        }
        TerminatorKind::InlineAsm { template, operands, options, targets, .. } => {
            codegen_inline_asm(fx, source_info.span, template, operands, *options, targets);
        }
        TerminatorKind::UnwindTerminate(reason) => {
            codegen_panic_inner(fx, reason.lang_item(), &[], source_info.span);
        }
        TerminatorKind::UnwindResume if fx.mcx.unwind => {
            let b = fx.bcx.current_block().unwrap();
            fx.bcx.set_cold(b);
            let var = exc_var(fx);
            let e = fx.bcx.use_var(var);
            let ptr = fx.ptr_ty();
            let id = fx.mcx.lib_func("_Unwind_Resume", &[ptr], &[]);
            fx.mcx.module.decls.funcs[id.index()].cold = true;
            fx.bcx.call(id, &[e], &[]);
            fx.bcx.trap(1);
        }
        TerminatorKind::UnwindResume | TerminatorKind::Unreachable => {
            let b = fx.bcx.current_block().unwrap();
            fx.bcx.set_cold(b);
            fx.bcx.trap(1);
        }
        TerminatorKind::Yield { .. }
        | TerminatorKind::FalseEdge { .. }
        | TerminatorKind::FalseUnwind { .. }
        | TerminatorKind::CoroutineDrop => bug(format_args!("shouldn't exist at codegen {:?}", bb_data.terminator())),
        TerminatorKind::Drop { place, target, .. } => {
            let drop_place = codegen_place(fx, *place);
            crate::abi::codegen_drop(fx, source_info, drop_place, *target);
        }
    }
}

fn codegen_stmt<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, stmt: &Statement<'tcx>) {
    match &stmt.kind {
        StatementKind::SetDiscriminant { place, variant_index } => {
            let place = codegen_place(fx, **place);
            codegen_set_discriminant(fx, place, *variant_index);
        }
        StatementKind::Assign(to_place_and_rval) => {
            let lval = codegen_place(fx, to_place_and_rval.0);
            codegen_rvalue(fx, lval, &to_place_and_rval.1);
        }
        &StatementKind::StorageLive(local) | &StatementKind::StorageDead(local) => {
            if let Some(&Some(slot)) = fx.storage_slots.get(local) {
                let kind =
                    if matches!(stmt.kind, StatementKind::StorageLive(_)) { LifetimeKind::Start } else { LifetimeKind::End };
                fx.bcx.lifetime(kind, slot);
            }
        }
        StatementKind::ConstEvalCounter
        | StatementKind::Nop
        | StatementKind::FakeRead(..)
        | StatementKind::PlaceMention(..)
        | StatementKind::BackwardIncompatibleDropHint { .. }
        | StatementKind::AscribeUserType(..)
        | StatementKind::Coverage(..) => {}
        StatementKind::Intrinsic(intrinsic) => match &**intrinsic {
            NonDivergingIntrinsic::Assume(operand) => {
                // Only record a direct by-value local. A later reread of
                // mutable memory is not the same assumption, and should not
                // acquire an extra load solely for this optimization.
                if fx.emit_nonnull
                    && matches!(operand, Operand::Move(p) | Operand::Copy(p) if p.as_local().is_some())
                    && let Some(value) = codegen_operand(fx, operand).try_scalar()
                {
                    fx.assumed_condition = Some(condition_truth(fx.bcx.func, value, true));
                }
            }
            NonDivergingIntrinsic::CopyNonOverlapping(mir::CopyNonOverlapping { src, dst, count }) => {
                let dst = codegen_operand(fx, dst);
                let pointee = dst.layout().ty.builtin_deref(true).unwrap();
                let elem_size = fx.layout_of(pointee).size.bytes();
                let dst = dst.load_scalar(fx);
                let src = codegen_operand(fx, src).load_scalar(fx);
                let count = codegen_operand(fx, count).load_scalar(fx);
                let bytes = fx.bcx.imul_imm(count, elem_size as i64);
                fx.bcx.memop(MemOpKind::Copy, dst, src, bytes);
            }
        },
    }
}

fn codegen_rvalue<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, lval: CPlace<'tcx>, rvalue: &Rvalue<'tcx>) {
    let dest_layout = lval.layout();
    match *rvalue {
        Rvalue::Use(Operand::Constant(ref c), _) => crate::constant::write_constant_operand(fx, lval, c),
        Rvalue::Use(ref operand, _) => {
            let val = codegen_operand(fx, operand);
            lval.write_cvalue(fx, val);
        }
        Rvalue::Ref(_, _, place) | Rvalue::RawPtr(_, place) => {
            let place = codegen_place(fx, place);
            let r = place.place_ref(fx, dest_layout);
            lval.write_cvalue(fx, r);
        }
        Rvalue::Reborrow(_, _, place) => {
            let cplace = codegen_place(fx, place);
            let val = cplace.to_cvalue(fx);
            lval.write_cvalue_transmute(fx, val);
        }
        Rvalue::ThreadLocalRef(def_id) => {
            let val = crate::constant::codegen_tls_ref(fx, def_id, dest_layout);
            lval.write_cvalue(fx, val);
        }
        Rvalue::BinaryOp(bin_op, ref lhs_rhs) => {
            let lhs = codegen_operand(fx, &lhs_rhs.0);
            let rhs = codegen_operand(fx, &lhs_rhs.1);
            let res = if let Some(op) = bin_op.overflowing_to_wrapping() {
                crate::num::codegen_checked_int_binop(fx, op, lhs, rhs)
            } else {
                crate::num::codegen_binop(fx, bin_op, lhs, rhs)
            };
            lval.write_cvalue(fx, res);
        }
        Rvalue::UnaryOp(un_op, ref operand) => {
            let operand = codegen_operand(fx, operand);
            let layout = operand.layout();
            let res = match un_op {
                UnOp::Not => {
                    let val = operand.load_scalar(fx);
                    match layout.ty.kind() {
                        ty::Bool => {
                            let one = fx.bcx.iconst(Type::I8, 1);
                            CValue::by_val(fx.bcx.bxor(val, one), layout)
                        }
                        ty::Uint(_) | ty::Int(_) => {
                            let ty = fx.bcx.ty(val);
                            CValue::by_val(fx.bcx.unary(UnaryOp::Bnot, ty, val), layout)
                        }
                        _ => bug(format_args!("Not on {:?}", layout.ty)),
                    }
                }
                UnOp::Neg => {
                    let val = operand.load_scalar(fx);
                    let ty = fx.bcx.ty(val);
                    match layout.ty.kind() {
                        ty::Int(_) => CValue::by_val(fx.bcx.unary(UnaryOp::Ineg, ty, val), layout),
                        ty::Float(ty::FloatTy::F128) if ty == Type::V128 => {
                            let bits = fx.bitcast_to(val, Type::I128);
                            let sign = fx.iconst_bits(Type::I128, 1 << 127);
                            let bits = fx.bcx.bxor(bits, sign);
                            CValue::by_val(fx.bitcast_to(bits, ty), layout)
                        }
                        ty::Float(_) => CValue::by_val(fx.bcx.unary(UnaryOp::Fneg, ty, val), layout),
                        _ => bug(format_args!("Neg on {:?}", layout.ty)),
                    }
                }
                UnOp::PtrMetadata => match layout.backend_repr {
                    BackendRepr::Scalar(_) => CValue::zst(dest_layout),
                    BackendRepr::ScalarPair { .. } => CValue::by_val(operand.load_scalar_pair(fx).1, dest_layout),
                    _ => bug(format_args!("PtrMetadata of {:?}", layout.ty)),
                },
            };
            lval.write_cvalue(fx, res);
        }
        Rvalue::Cast(CastKind::PointerCoercion(PointerCoercion::ReifyFnPointer(_), _), ref operand, _) => {
            let from_ty = fx.monomorphize(operand.ty(&fx.mir.local_decls, fx.tcx));
            match *from_ty.kind() {
                ty::FnDef(def_id, args) => {
                    let instance =
                        Instance::resolve_for_fn_ptr(fx.tcx, fx.typing_env(), def_id, args.no_bound_vars().unwrap())
                            .unwrap();
                    let fid = fx.mcx.get_func(instance);
                    let addr = fx.symbol_addr(IrSym::Func(fid));
                    lval.write_cvalue(fx, CValue::by_val(addr, dest_layout));
                }
                _ => bug(format_args!("ReifyFnPointer on {:?}", from_ty)),
            }
        }
        Rvalue::Cast(CastKind::PointerCoercion(PointerCoercion::UnsafeFnPointer, _), ref operand, _) => {
            let operand = codegen_operand(fx, operand);
            lval.write_cvalue(fx, operand.transmute_layout(dest_layout));
        }
        Rvalue::Cast(
            CastKind::PointerCoercion(PointerCoercion::MutToConstPointer | PointerCoercion::ArrayToPointer, _),
            ..,
        ) => bug(format_args!("{rvalue:?} should not appear in codegen")),
        Rvalue::Cast(
            CastKind::IntToInt
            | CastKind::FloatToFloat
            | CastKind::FloatToInt
            | CastKind::IntToFloat
            | CastKind::FnPtrToPtr
            | CastKind::PtrToPtr
            | CastKind::PointerExposeProvenance
            | CastKind::PointerWithExposedProvenance,
            ref operand,
            to_ty,
        ) => {
            let operand = codegen_operand(fx, operand);
            let from_ty = operand.layout().ty;
            let to_ty = fx.monomorphize(to_ty);
            let is_wide = |fx: &FunctionCx<'_, '_, 'tcx>, layout: TyAndLayout<'tcx>| {
                matches!(layout.backend_repr, BackendRepr::ScalarPair { .. })
                    && layout.ty.builtin_deref(true).is_some_and(|p| fx.type_has_metadata(p))
            };
            if is_wide(fx, operand.layout()) {
                if is_wide(fx, dest_layout) {
                    lval.write_cvalue(fx, operand.transmute_layout(dest_layout));
                } else {
                    let (ptr, _) = operand.load_scalar_pair(fx);
                    lval.write_cvalue(fx, CValue::by_val(ptr, dest_layout));
                }
            } else {
                let from = operand.load_scalar(fx);
                let to_ir = match dest_layout.backend_repr {
                    BackendRepr::Scalar(s) => fx.scalar_ty(s),
                    _ => bug(format_args!("cast to non-scalar {to_ty:?}")),
                };
                let res = crate::num::int_or_float_cast(fx, from, type_sign(from_ty), to_ir, type_sign(to_ty));
                lval.write_cvalue(fx, CValue::by_val(res, dest_layout));
            }
        }
        Rvalue::Cast(CastKind::PointerCoercion(PointerCoercion::ClosureFnPointer(_), _), ref operand, _) => {
            let operand = codegen_operand(fx, operand);
            match *operand.layout().ty.kind() {
                ty::Closure(def_id, args) => {
                    let instance = Instance::resolve_closure(fx.tcx, def_id, args, ty::ClosureKind::FnOnce);
                    let fid = fx.mcx.get_func(instance);
                    let addr = fx.symbol_addr(IrSym::Func(fid));
                    lval.write_cvalue(fx, CValue::by_val(addr, dest_layout));
                }
                _ => bug(format_args!("{} cannot be cast to a fn ptr", operand.layout().ty)),
            }
        }
        Rvalue::Cast(CastKind::PointerCoercion(PointerCoercion::Unsize, _), ref operand, _) => {
            let operand = codegen_operand(fx, operand);
            coerce_unsized_into(fx, operand, lval);
        }
        Rvalue::Cast(CastKind::Transmute | CastKind::BoxDerefTransmute | CastKind::Subtype, ref operand, _) => {
            let operand = codegen_operand(fx, operand);
            lval.write_cvalue_transmute(fx, operand);
        }
        Rvalue::Discriminant(place) => {
            let place = codegen_place(fx, place);
            let value = place.to_cvalue(fx);
            codegen_get_discriminant(fx, lval, value, dest_layout);
        }
        Rvalue::Repeat(ref operand, times) => {
            let times = fx.monomorphize(times).try_to_target_usize(fx.tcx).expect("monomorphic const");
            let operand = if let Operand::Constant(c) = operand {
                let (val, ty) = crate::constant::eval_constant(fx, c);
                if dest_layout.is_zst() || val.all_bytes_uninit(fx.tcx) {
                    return;
                }
                // An integer bit pattern (including the bits of a float)
                // covers the whole element. Never splat pointer provenance
                // or the arbitrary bytes of padding and uninitialized data.
                if let Some(int) = val.try_to_scalar_int()
                    && int.size().bytes().checked_mul(times) == Some(dest_layout.size.bytes())
                {
                    let bits = int.to_bits(int.size());
                    let byte = bits as u8;
                    if bits == int.size().truncate(u128::from_le_bytes([byte; 16])) {
                        let dst = lval.to_ptr().get_addr(fx);
                        let v = fx.bcx.iconst(Type::I8, i64::from(byte));
                        let len = fx.bcx.iconst(fx.ptr_ty(), dest_layout.size.bytes() as i64);
                        fx.bcx.memop(MemOpKind::Set, dst, v, len);
                        return;
                    }
                }
                crate::constant::codegen_const_value(fx, val, ty)
            } else {
                codegen_operand(fx, operand)
            };
            if dest_layout.is_zst() {
                return;
            }
            if let Some(shape) = match dest_layout.size.bytes() {
                32 if crate::simd::v256_avx2_enabled(fx) => crate::simd::v256_splat_shape(operand.layout().ty),
                64 if crate::simd::v512_enabled(fx) => crate::simd::v512_splat_shape(operand.layout().ty),
                _ => None,
            } && operand.layout().backend_repr.is_scalar()
                && times == shape.lanes() as u64
            {
                let scalar = operand.load_scalar(fx);
                let v = fx.bcx.splat(shape, scalar);
                lval.write_cvalue(fx, crate::place::CValue::by_val(v, dest_layout));
                return;
            }
            let elem_size = operand.layout().size.bytes();
            if elem_size == 1 {
                // A one-byte element need not be a scalar (`MaybeUninit<AtomicU8>`
                // is a union in memory): then its byte is read from memory.
                let val = if operand.layout().backend_repr.is_scalar() {
                    let val = operand.load_scalar(fx);
                    fx.bitcast_to(val, Type::I8)
                } else {
                    let ptr = operand.force_stack(fx).0;
                    ptr.load(fx, Type::I8, forge_ir::MemFlags::default())
                };
                let addr = lval.to_ptr().get_addr(fx);
                let len = fx.bcx.iconst(fx.ptr_ty(), times as i64);
                fx.bcx.memop(MemOpKind::Set, addr, val, len);
            } else if times <= 8 {
                for i in 0..times {
                    let to = lval.place_constant_index(fx, i);
                    to.write_cvalue(fx, operand);
                }
            } else {
                let loop_block = fx.bcx.create_block();
                let body = fx.bcx.create_block();
                let done = fx.bcx.create_block();
                let ptr = fx.ptr_ty();
                let index = fx.bcx.append_block_param(loop_block, ptr);
                let zero = fx.bcx.iconst(ptr, 0);
                fx.bcx.jump(loop_block, &[zero]);
                fx.bcx.switch_to_block(loop_block);
                let c = fx.bcx.icmp_imm(IntCC::Eq, index, times as i64);
                fx.bcx.brif(c, done, &[], body, &[]);
                fx.bcx.switch_to_block(body);
                fx.bcx.seal_block(body);
                let to = lval.place_index(fx, index);
                to.write_cvalue(fx, operand);
                let next = fx.bcx.iadd_imm(index, 1);
                fx.bcx.jump(loop_block, &[next]);
                fx.bcx.seal_block(loop_block);
                fx.bcx.switch_to_block(done);
                fx.bcx.seal_block(done);
            }
        }
        Rvalue::Aggregate(ref kind, ref operands) if matches!(**kind, AggregateKind::RawPtr(..)) => {
            let [data, meta] = &*operands.raw else { bug(format_args!("RawPtr fields")) };
            let data = codegen_operand(fx, data);
            let meta = codegen_operand(fx, meta);
            let v = if meta.layout().is_zst() {
                data.transmute_layout(dest_layout)
            } else {
                let d = data.load_scalar(fx);
                let m = meta.load_scalar(fx);
                CValue::by_val_pair(d, m, dest_layout)
            };
            lval.write_cvalue(fx, v);
        }
        Rvalue::Aggregate(ref kind, ref operands) => {
            let wide = match dest_layout.size.bytes() {
                32 if crate::simd::v256_avx2_enabled(fx) => Some(256),
                64 if crate::simd::v512_enabled(fx) => Some(512),
                _ => None,
            };
            if let Some(bits) = wide
                && (matches!(**kind, mir::AggregateKind::Array(_)) || dest_layout.ty.is_simd())
                && let Some(first) = operands.raw.first()
                && let Operand::Copy(p0) | Operand::Move(p0) = first
                && operands.raw.iter().all(|o| matches!(o, Operand::Copy(p) | Operand::Move(p) if p == p0))
                && let Some(shape) = crate::simd::v256_splat_shape(fx.monomorphize(first.ty(fx.mir, fx.tcx)))
                    .and_then(|s| if bits == 512 { s.wider() } else { Some(s) })
                && operands.raw.len() == shape.lanes() as usize
            {
                let scalar = codegen_operand(fx, first).load_scalar(fx);
                let v = fx.bcx.splat(shape, scalar);
                lval.write_cvalue(fx, crate::place::CValue::by_val(v, dest_layout));
                return;
            }
            let (variant_index, variant_dest, active_field_index) = match **kind {
                mir::AggregateKind::Adt(_, variant_index, _, _, active_field_index) => {
                    (variant_index, lval.downcast_variant(fx, variant_index), active_field_index)
                }
                _ => (rustc_abi::FIRST_VARIANT, lval, None),
            };
            // Scalar-pair aggregates written to SSA vars: build the pair directly.
            for (i, operand) in operands.iter_enumerated() {
                let field_index = active_field_index.unwrap_or(i);
                let field = |fx: &mut FunctionCx<'_, '_, 'tcx>| {
                    if let mir::AggregateKind::Array(_) = **kind {
                        variant_dest.place_constant_index(fx, u64::from(field_index.as_u32()))
                    } else {
                        variant_dest.place_field(fx, field_index)
                    }
                };
                if let Operand::Constant(c) = operand {
                    let to = field(fx);
                    crate::constant::write_constant_operand(fx, to, c);
                    continue;
                }
                let operand = codegen_operand(fx, operand);
                let to = field(fx);
                to.write_cvalue(fx, operand);
            }
            codegen_set_discriminant(fx, lval, variant_index);
        }
        Rvalue::WrapUnsafeBinder(ref operand, _) => {
            let operand = codegen_operand(fx, operand);
            lval.write_cvalue_transmute(fx, operand);
        }
        Rvalue::CopyForDeref(_) => bug(format_args!("CopyForDeref in codegen")),
    }
}

pub(crate) fn type_sign(ty: Ty<'_>) -> bool {
    matches!(ty.kind(), ty::Int(..))
}

fn codegen_array_len<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, place: CPlace<'tcx>) -> Value {
    match *place.layout().ty.kind() {
        ty::Array(_, len) => {
            let len = fx.monomorphize(len).try_to_target_usize(fx.tcx).expect("monomorphic const") as i64;
            fx.bcx.iconst(fx.ptr_ty(), len)
        }
        ty::Slice(_) | ty::Str => place.to_ptr_unsized().1,
        _ => bug(format_args!("array len of {:?}", place.layout().ty)),
    }
}

pub(crate) fn codegen_place<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, place: Place<'tcx>) -> CPlace<'tcx> {
    let mut cplace = fx.get_local_place(place.local);
    for elem in place.projection {
        match elem {
            PlaceElem::Deref => cplace = cplace.place_deref(fx),
            PlaceElem::OpaqueCast(ty) => bug(format_args!("OpaqueCast({ty}) in codegen")),
            #[cfg(forge_rustc_1_100)]
            PlaceElem::PhantomDeref => bug(format_args!("PhantomDeref in codegen")),
            PlaceElem::UnwrapUnsafeBinder(ty) => {
                let ty = fx.monomorphize(ty);
                cplace = cplace.place_transmute_type(fx, ty);
            }
            PlaceElem::Field(field, _) => cplace = cplace.place_field(fx, field),
            PlaceElem::Index(local) => {
                let index = fx.get_local_place(local).to_cvalue(fx).load_scalar(fx);
                cplace = cplace.place_index(fx, index);
            }
            PlaceElem::ConstantIndex { offset, from_end: false, .. } => cplace = cplace.place_constant_index(fx, offset),
            PlaceElem::ConstantIndex { offset, from_end: true, .. } => {
                let len = codegen_array_len(fx, cplace);
                let index = fx.bcx.iadd_imm(len, -(offset as i64));
                cplace = cplace.place_index(fx, index);
            }
            PlaceElem::Subslice { from, to, from_end } => match cplace.layout().ty.kind() {
                ty::Array(elem_ty, _) => {
                    let elem_layout = fx.layout_of(*elem_ty);
                    let ptr = cplace.to_ptr();
                    let p = ptr.offset_i64(fx, elem_layout.size.bytes() as i64 * from as i64);
                    cplace = CPlace::for_ptr(p, fx.layout_of(Ty::new_array(fx.tcx, *elem_ty, to - from)));
                }
                ty::Slice(elem_ty) => {
                    assert!(from_end);
                    let elem_layout = fx.layout_of(*elem_ty);
                    let (ptr, len) = cplace.to_ptr_unsized();
                    let p = ptr.offset_i64(fx, elem_layout.size.bytes() as i64 * from as i64);
                    let l = fx.bcx.iadd_imm(len, -((from + to) as i64));
                    cplace = CPlace::for_ptr_with_extra(p, l, cplace.layout());
                }
                _ => unreachable!(),
            },
            PlaceElem::Downcast(_, variant) => cplace = cplace.downcast_variant(fx, variant),
        }
    }
    cplace
}

pub(crate) fn codegen_operand<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, operand: &Operand<'tcx>) -> CValue<'tcx> {
    match operand {
        Operand::Move(place) | Operand::Copy(place) => {
            let cplace = codegen_place(fx, *place);
            let value = cplace.to_cvalue(fx);
            // Preserve nonzero validity on a computed 32-bit handle as it
            // crosses a typed by-value wrapper. Avoid marking every copied
            // pointer (which inflates the inliner's instruction budget).
            if let Some(v) = value.try_scalar()
                && fx.bcx.ty(v) == Type::I32
                && matches!(fx.bcx.func.value_inst_data(v), Some(forge_ir::InstData::Binary { op: forge_ir::BinaryOp::Iadd, .. }))
            {
                fx.mark_value(value)
            } else {
                value
            }
        }
        Operand::Constant(const_) => crate::constant::codegen_constant_operand(fx, const_),
        Operand::RuntimeChecks(checks) => {
            let val = checks.value(fx.tcx.sess);
            let layout = fx.layout_of(fx.tcx.types.bool);
            CValue::const_val(fx, layout, val as u128)
        }
    }
}

// ===================================================================== panics

pub(crate) fn codegen_panic_nounwind<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, msg_str: &str, span: Span) {
    let msg_ptr = crate::constant::pointer_for_anonymous_str(fx, msg_str);
    let msg_len = fx.bcx.iconst(fx.ptr_ty(), msg_str.len() as i64);
    codegen_panic_inner(fx, LangItem::PanicNounwind, &[msg_ptr, msg_len], span);
}

pub(crate) fn codegen_panic_inner<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, lang_item: LangItem, args: &[Value], span: Span) {
    let cur = fx.bcx.current_block().unwrap();
    fx.bcx.set_cold(cur);
    if matches!(fx.tcx.sess.panic_strategy(), rustc_target::spec::PanicStrategy::ImmediateAbort) {
        fx.bcx.trap(2);
        return;
    }
    let def_id = fx.tcx.require_lang_item(lang_item, span);
    let instance = Instance::mono(fx.tcx, def_id);
    if rustc_codegen_ssa::base::is_call_from_compiler_builtins_to_upstream_monomorphization(fx.tcx, instance) {
        fx.bcx.trap(2);
        return;
    }
    let symbol_name = crate::instance_symbol_name(fx.tcx, instance);
    let sig = Signature {
        params: args.iter().map(|&a| AbiParam::new(fx.bcx.ty(a))).collect(),
        returns: vec![],
        ..Default::default()
    };
    let id = fx.mcx.module.decls.declare_func(symbol_name, sig, Linkage::Import);
    fx.mcx.module.decls.funcs[id.index()].cold = true;
    if fx.mcx.unwind {
        let can_unwind = fx.mcx.fn_abi(instance).can_unwind;
        fx.mcx.module.decls.funcs[id.index()].nounwind |= !can_unwind;
        fx.bcx.call(id, args, &[]);
        invoke_after_call(fx, can_unwind);
    } else {
        fx.mcx.module.decls.funcs[id.index()].noreturn = true;
        fx.bcx.call(id, args, &[]);
    }
    fx.bcx.trap(1);
}

// ================================================================ ADT helpers

pub(crate) fn codegen_set_discriminant<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, place: CPlace<'tcx>, variant_index: VariantIdx) {
    let layout = place.layout();
    if layout.is_variant_uninhabited(variant_index) {
        return;
    }
    match layout.variants {
        Variants::Empty => unreachable!(),
        Variants::Single { index } => assert_eq!(index, variant_index),
        Variants::Multiple { tag: _, tag_field, tag_encoding: TagEncoding::Direct, variants: _ } => {
            let ptr = place.place_field(fx, tag_field);
            let to = layout.ty.discriminant_for_variant(fx.tcx, variant_index).unwrap().val;
            let to = ptr.layout().size.truncate(to);
            let v = fx.const_scalar_value(ptr.layout(), to);
            ptr.write_cvalue(fx, CValue::by_val(v, ptr.layout()));
        }
        Variants::Multiple {
            tag: _,
            tag_field,
            tag_encoding: TagEncoding::Niche { untagged_variant, ref niche_variants, niche_start },
            variants: _,
        } => {
            if variant_index != untagged_variant {
                let niche = place.place_field(fx, tag_field);
                let niche_value = variant_index.as_u32() - niche_variants.start.as_u32();
                let niche_value = (niche_value as u128).wrapping_add(niche_start);
                let niche_value = niche.layout().size.truncate(niche_value);
                let v = fx.const_scalar_value(niche.layout(), niche_value);
                niche.write_cvalue(fx, CValue::by_val(v, niche.layout()));
            }
        }
    }
}

pub(crate) fn codegen_get_discriminant<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    dest: CPlace<'tcx>,
    value: CValue<'tcx>,
    dest_layout: TyAndLayout<'tcx>,
) {
    let layout = value.layout();
    if layout.is_uninhabited() {
        return;
    }
    let cast_to = match dest_layout.backend_repr {
        BackendRepr::Scalar(s) => fx.scalar_ty(s),
        _ => bug(format_args!("discriminant dest")),
    };
    let (tag_scalar, tag_field, tag_encoding) = match &layout.variants {
        Variants::Empty => unreachable!(),
        Variants::Single { index } => {
            let discr_val = layout
                .ty
                .discriminant_for_variant(fx.tcx, *index)
                .map_or(u128::from(index.as_u32()), |discr| discr.val);
            let v = fx.iconst_bits(cast_to, dest_layout.size.truncate(discr_val));
            dest.write_cvalue(fx, CValue::by_val(v, dest_layout));
            return;
        }
        Variants::Multiple { tag, tag_field, tag_encoding, variants: _ } => (tag, *tag_field, tag_encoding),
    };
    let tag = value.value_field(fx, tag_field);
    let tag = tag.load_scalar(fx);
    let tag_ty = fx.bcx.ty(tag);
    let tag = if tag_ty == Type::V128 {
        fx.bitcast_to(tag, Type::I128)
    } else if tag_ty.is_float() {
        fx.bitcast_to(tag, tag_ty.as_int())
    } else {
        tag
    };
    match *tag_encoding {
        TagEncoding::Direct => {
            let signed = match tag_scalar.primitive() {
                Primitive::Int(_, signed) => signed,
                _ => false,
            };
            let val = fx.bcx.int_cast(tag, cast_to, signed);
            dest.write_cvalue(fx, CValue::by_val(val, dest_layout));
        }
        TagEncoding::Niche { untagged_variant, ref niche_variants, niche_start } => {
            let relative_max = niche_variants.last.as_u32() - niche_variants.start.as_u32();
            let tag_ty = fx.bcx.ty(tag);
            let ns = fx.iconst_bits(tag_ty, niche_start & mask128(tag_ty));
            // For Option and other binary enums the predicate itself is
            // the discriminant. Its polarity follows the layout.
            let tagged = niche_variants.start.as_u32();
            if relative_max == 0 && matches!((tagged, untagged_variant.as_u32()), (0, 1) | (1, 0)) {
                let cc = if tagged == 1 { IntCC::Eq } else { IntCC::Ne };
                let bit = fx.bcx.icmp(cc, tag, ns);
                let discr = fx.bcx.int_cast(bit, cast_to, false);
                dest.write_cvalue(fx, CValue::by_val(discr, dest_layout));
                return;
            }
            let (is_niche, tagged_discr, delta) = if relative_max == 0 {
                let is_niche = fx.bcx.icmp(IntCC::Eq, tag, ns);
                let tagged = fx.bcx.iconst(cast_to, i64::from(tagged));
                (is_niche, tagged, 0)
            } else {
                let relative = fx.bcx.isub(tag, ns);
                let cast_tag = fx.bcx.int_cast(relative, cast_to, false);
                let rm = fx.iconst_bits(tag_ty, relative_max as u128);
                let is_niche = fx.bcx.icmp(IntCC::Ule, relative, rm);
                (is_niche, cast_tag, i64::from(tagged))
            };
            let tagged_discr = if delta == 0 { tagged_discr } else { fx.bcx.iadd_imm(tagged_discr, delta) };
            let untagged = fx.bcx.iconst(cast_to, untagged_variant.as_u32() as i64);
            let discr = fx.bcx.select(is_niche, tagged_discr, untagged);
            dest.write_cvalue(fx, CValue::by_val(discr, dest_layout));
        }
    }
}

fn mask128(ty: Type) -> u128 {
    if ty.bits() >= 128 { u128::MAX } else { (1u128 << ty.bits()) - 1 }
}

pub(crate) fn vtable_flags() -> MemFlags {
    MemFlags::trusted().with(MemFlags::READONLY)
}

pub(crate) fn vtable_entry(fx: &mut FunctionCx<'_, '_, '_>, vtable: Value, idx: usize) -> Value {
    let ptr = fx.ptr_ty();
    fx.bcx.load(ptr, vtable_flags(), vtable, (idx * ptr.bytes() as usize) as i32)
}

/// Computes `(size, align)` of a possibly unsized value.
pub(crate) fn size_and_align_of<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    layout: TyAndLayout<'tcx>,
    info: Option<Value>,
) -> (Value, Value) {
    let ptr = fx.ptr_ty();
    if layout.is_sized() {
        return (
            fx.bcx.iconst(ptr, layout.size.bytes() as i64),
            fx.bcx.iconst(ptr, layout.align.bytes() as i64),
        );
    }
    let ty = layout.ty;
    match ty.kind() {
        ty::Dynamic(..) => (
            vtable_entry(fx, info.unwrap(), ty::COMMON_VTABLE_ENTRIES_SIZE),
            vtable_entry(fx, info.unwrap(), ty::COMMON_VTABLE_ENTRIES_ALIGN),
        ),
        ty::Slice(_) | ty::Str => {
            let unit = layout.field(fx, 0);
            (
                fx.bcx.imul_imm(info.unwrap(), unit.size.bytes() as i64),
                fx.bcx.iconst(ptr, unit.align.bytes() as i64),
            )
        }
        ty::Adt(..) | ty::Tuple(..) => {
            let i = layout.fields.count() - 1;
            let unsized_offset_unadjusted = fx.bcx.iconst(ptr, layout.fields.offset(i).bytes() as i64);
            let sized_align = fx.bcx.iconst(ptr, layout.align.bytes() as i64);
            let field_layout = layout.field(fx, i);
            let (unsized_size, mut unsized_align) = size_and_align_of(fx, field_layout, info);
            if let ty::Adt(def, _) = ty.kind()
                && let Some(packed) = def.repr().pack
            {
                let packed = fx.bcx.iconst(ptr, packed.bytes() as i64);
                let cmp = fx.bcx.icmp(IntCC::Ult, unsized_align, packed);
                unsized_align = fx.bcx.select(cmp, unsized_align, packed);
            }
            let cmp = fx.bcx.icmp(IntCC::Ugt, sized_align, unsized_align);
            let full_align = fx.bcx.select(cmp, sized_align, unsized_align);
            let full_size = fx.bcx.iadd(unsized_offset_unadjusted, unsized_size);
            let addend = fx.bcx.iadd_imm(full_align, -1);
            let add = fx.bcx.iadd(full_size, addend);
            let neg = fx.bcx.unary(UnaryOp::Ineg, ptr, full_align);
            let full_size = fx.bcx.band(add, neg);
            (full_size, full_align)
        }
        // An extern type has neither: asking is a panic when the code runs, as with rustc.
        ty::Foreign(_) => {
            use rustc_middle::ty::print::{with_no_trimmed_paths, with_no_visible_paths};
            let msg = with_no_visible_paths!(with_no_trimmed_paths!(format!(
                "attempted to compute the size or alignment of extern type `{ty}`"
            )));
            codegen_panic_nounwind(fx, &msg, rustc_span::DUMMY_SP);
            // The panic ended the block: what the caller makes of the answer is never run.
            let unreachable = fx.bcx.create_block();
            fx.bcx.switch_to_block(unreachable);
            fx.bcx.seal_block(unreachable);
            fx.bcx.set_cold(unreachable);
            (fx.bcx.iconst(ptr, layout.size.bytes() as i64), fx.bcx.iconst(ptr, layout.align.bytes() as i64))
        }
        _ => fx.tcx.dcx().fatal(format!("size_and_align_of for {ty} is not supported")),
    }
}

fn unsized_info<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, source: Ty<'tcx>, target: Ty<'tcx>, old_info: Option<Value>) -> Value {
    let (source, target) = fx.tcx.struct_lockstep_tails_for_codegen(source, target, fx.typing_env());
    match (&source.kind(), &target.kind()) {
        (&ty::Array(_, len), &ty::Slice(_)) => {
            fx.bcx.iconst(fx.ptr_ty(), len.try_to_target_usize(fx.tcx).expect("monomorphic const") as i64)
        }
        (&ty::Dynamic(data_a, _), &ty::Dynamic(data_b, _)) => {
            let old_info = old_info.expect("missing old info for trait upcasting");
            let b_principal = data_b.principal_def_id();
            if data_a.principal_def_id() == b_principal || b_principal.is_none() {
                return old_info;
            }
            match fx.tcx.supertrait_vtable_slot((source, target)) {
                Some(idx) => vtable_entry(fx, old_info, idx),
                None => old_info,
            }
        }
        (_, ty::Dynamic(data, ..)) => {
            let trait_ref = data.principal().map(|p| fx.tcx.instantiate_bound_regions_with_erased(p));
            crate::constant::vtable_addr(fx, source, trait_ref)
        }
        _ => bug(format_args!("unsized_info: invalid unsizing {source:?} -> {target:?}")),
    }
}

fn unsize_ptr<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    src: Value,
    src_layout: TyAndLayout<'tcx>,
    dst_layout: TyAndLayout<'tcx>,
    old_info: Option<Value>,
) -> (Value, Value) {
    match (&src_layout.ty.kind(), &dst_layout.ty.kind()) {
        (&ty::Ref(_, a, _), &ty::Ref(_, b, _))
        | (&ty::Ref(_, a, _), &ty::RawPtr(b, _))
        | (&ty::RawPtr(a, _), &ty::RawPtr(b, _)) => (src, unsized_info(fx, *a, *b, old_info)),
        (&ty::Adt(def_a, _), &ty::Adt(def_b, _)) => {
            assert_eq!(def_a, def_b);
            if src_layout == dst_layout {
                return (src, old_info.unwrap());
            }
            let mut result = None;
            for i in 0..src_layout.fields.count() {
                let src_f = src_layout.field(fx, i);
                if src_f.is_1zst() {
                    continue;
                }
                let dst_f = dst_layout.field(fx, i);
                result = Some(unsize_ptr(fx, src, src_f, dst_f, old_info));
            }
            result.unwrap()
        }
        _ => bug(format_args!("unsize_ptr: bad types")),
    }
}

pub(crate) fn coerce_unsized_into<'tcx>(fx: &mut FunctionCx<'_, '_, 'tcx>, src: CValue<'tcx>, dst: CPlace<'tcx>) {
    let src_ty = src.layout().ty;
    let dst_ty = dst.layout().ty;
    match (&src_ty.kind(), &dst_ty.kind()) {
        (ty::Pat(a, _), ty::Pat(b, _)) => {
            let src = src.transmute_layout(fx.layout_of(*a));
            let dst = dst.place_transmute_type(fx, *b);
            coerce_unsized_into(fx, src, dst)
        }
        (&ty::Ref(..), &ty::Ref(..)) | (&ty::Ref(..), &ty::RawPtr(..)) | (&ty::RawPtr(..), &ty::RawPtr(..)) => {
            let (base, info) = if fx.layout_of(src.layout().ty.builtin_deref(true).unwrap()).is_unsized() {
                let (old_base, old_info) = src.load_scalar_pair(fx);
                unsize_ptr(fx, old_base, src.layout(), dst.layout(), Some(old_info))
            } else {
                let base = src.load_scalar(fx);
                unsize_ptr(fx, base, src.layout(), dst.layout(), None)
            };
            dst.write_cvalue(fx, CValue::by_val_pair(base, info, dst.layout()));
        }
        (&ty::Adt(def_a, _), &ty::Adt(def_b, _)) => {
            assert_eq!(def_a, def_b);
            for i in 0..def_a.variant(rustc_abi::FIRST_VARIANT).fields.len() {
                let src_f = src.value_field(fx, FieldIdx::new(i));
                let dst_f = dst.place_field(fx, FieldIdx::new(i));
                if dst_f.layout().is_zst() {
                    continue;
                }
                if src_f.layout().ty == dst_f.layout().ty {
                    dst_f.write_cvalue(fx, src_f);
                } else {
                    coerce_unsized_into(fx, src_f, dst_f);
                }
            }
        }
        _ => bug(format_args!("coerce_unsized_into: invalid coercion {src_ty:?} -> {dst_ty:?}")),
    }
}

#[allow(dead_code)]
pub(crate) fn spanned_args<'a, 'tcx>(args: &'a [Spanned<Operand<'tcx>>]) -> impl Iterator<Item = &'a Operand<'tcx>> {
    args.iter().map(|a| &a.node)
}

#[allow(dead_code)]
pub(crate) fn is_virtual(instance: Instance<'_>) -> bool {
    matches!(instance.def, InstanceKind::Virtual(..))
}


/// Inline assembly. Supported: templates with no instructions (only
/// comments/whitespace, e.g. `asm!("/*{0}*/", inout(reg) x)` used as an
/// optimization barrier) and a few no-operand hints/barriers. The asm does
/// nothing, so `inout` operands keep their input value.
fn codegen_inline_asm<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    span: Span,
    template: &[rustc_ast::InlineAsmTemplatePiece],
    operands: &[InlineAsmOperand<'tcx>],
    options: rustc_ast::InlineAsmOptions,
    targets: &[BasicBlock],
) {
    use rustc_ast::InlineAsmTemplatePiece;
    // aarch64: straight-line templates are assembled instruction by instruction.
    if fx.tcx.sess.target.arch == rustc_target::spec::Arch::AArch64
        && !options.contains(rustc_ast::InlineAsmOptions::MAY_UNWIND)
        && crate::asm::try_codegen_aarch64(fx, template, operands, options)
    {
        leave_inline_asm(fx, operands, options, targets, None);
        return;
    }
    let mut text = String::new();
    for piece in template {
        match piece {
            InlineAsmTemplatePiece::String(s) => text.push_str(s),
            InlineAsmTemplatePiece::Placeholder { .. } => text.push_str("{}"),
        }
    }
    // Strip comments and whitespace.
    let mut code = String::new();
    let mut rest = text.as_str();
    while !rest.is_empty() {
        if let Some(r) = rest.strip_prefix("/*") {
            rest = r.find("*/").map_or("", |e| &r[e + 2..]);
        } else if rest.starts_with("//") {
            rest = rest.find('\n').map_or("", |e| &rest[e..]);
        } else {
            let c = rest.chars().next().unwrap();
            if !c.is_whitespace() && c != ';' {
                code.push(c);
            }
            rest = &rest[c.len_utf8()..];
        }
    }
    let code = code.to_ascii_lowercase();
    // `brk #imm` that does not return (std's `__fastfail` on Windows on ARM
    // is `brk 0xF003`): use the trap instruction directly only without
    // operands. Exception handlers can observe input registers, so pass
    // operand-bearing templates through the assembler wrapper.
    if targets.is_empty()
        && operands.is_empty()
        && fx.tcx.sess.target.arch == rustc_target::spec::Arch::AArch64
        && let Some(imm) = code.strip_prefix("brk")
    {
        let imm = imm.trim_start_matches('#');
        let value = match imm.strip_prefix("0x") {
            Some(h) => u16::from_str_radix(h, 16).ok(),
            None => imm.parse::<u16>().ok(),
        };
        if let Some(v) = value.filter(|&v| v >= forge_ir::TRAP_BRK_IMM) {
            fx.bcx.trap(v);
            return;
        }
    }
    // `__cpuid_count`: the instruction, with the features Forge cannot
    // compile code for hidden (see `codegen_cpuid`), unified across Linux,
    // macOS, and Win64.
    if fx.tcx.sess.target.arch == rustc_target::spec::Arch::X86_64
        && code.contains("cpuid")
        && crate::simd::codegen_cpuid(fx, &code, operands)
    {
        leave_inline_asm(fx, operands, options, targets, None);
        return;
    }
    // Inline `asm!("xgetbv", ...)`: native `xgetbv` (`RawCall` kind 1),
    // unmasked so callers see the true OS-enabled XCR0 state.
    if fx.tcx.sess.target.arch == rustc_target::spec::Arch::X86_64
        && code == "xgetbv"
        && crate::simd::codegen_xgetbv(fx, operands)
    {
        leave_inline_asm(fx, operands, options, targets, None);
        return;
    }
    // Any other form of raw `cpuid` detection: report zero so callers cannot
    // bypass Forge's CPUID mask.
    let no_features = code.contains("cpuid");
    let hint = matches!(code.as_str(), "nop" | "pause" | "mfence" | "lfence" | "sfence");
    match code.as_str() {
        "" => {}
        // x86 hints and fences are the exact instruction when the assembler is at hand.
        _ if hint && crate::asm::codegen_x86(fx, template, operands, options, span, false).is_some() => {
            leave_inline_asm(fx, operands, options, targets, None);
            return;
        }
        "nop" | "yield" | "pause" => {}
        "isb" | "isbsy" | "dmbish" | "dmbsy" | "dsbish" | "dsbsy" | "mfence" | "lfence" | "sfence" => {
            fx.bcx.fence(forge_ir::AtomicOrdering::SeqCst)
        }
        _ if no_features => {}
        // Other supported templates: in place on x86-64, else a wrapper for the system assembler.
        _ => {
            let emitted = crate::asm::codegen_x86(fx, template, operands, options, span, true)
                .or_else(|| crate::asm::codegen_out_of_line(fx, template, operands, options));
            let Some(emitted) = emitted else {
                fx.tcx.dcx().span_fatal(
                    span,
                    format!("inline assembly is not supported by rustc_codegen_forge yet (template: `{}`)", text.trim()),
                )
            };
            leave_inline_asm(fx, operands, options, targets, emitted.selector);
            return;
        }
    }
    for op in operands {
        match op {
            InlineAsmOperand::InOut { in_value, out_place: Some(place), .. } if no_features => {
                codegen_operand(fx, in_value);
                let p = codegen_place(fx, *place);
                let zero = fx.bcx.iconst(forge_ir::Type::I32, 0);
                p.write_cvalue(fx, crate::place::CValue::by_val(zero, p.layout()));
            }
            InlineAsmOperand::Out { place: Some(place), .. } if no_features => {
                let p = codegen_place(fx, *place);
                let zero = fx.bcx.iconst(forge_ir::Type::I32, 0);
                p.write_cvalue(fx, crate::place::CValue::by_val(zero, p.layout()));
            }
            InlineAsmOperand::InOut { in_value, out_place: Some(place), .. } => {
                let v = codegen_operand(fx, in_value);
                let p = codegen_place(fx, *place);
                p.write_cvalue(fx, v);
            }
            InlineAsmOperand::In { value, .. } => {
                codegen_operand(fx, value);
            }
            // A template without an instruction jumps to no label.
            InlineAsmOperand::Out { place: None, .. }
            | InlineAsmOperand::InOut { out_place: None, .. }
            | InlineAsmOperand::Const { .. }
            | InlineAsmOperand::SymFn { .. }
            | InlineAsmOperand::SymStatic { .. }
            | InlineAsmOperand::Label { .. } => {}
            InlineAsmOperand::Out { place: Some(_), .. } => fx.tcx.dcx().span_fatal(
                span,
                "inline assembly with outputs and no instruction is not supported by rustc_codegen_forge yet",
            ),
        }
    }
    leave_inline_asm(fx, operands, options, targets, None);
}

/// Ends the block of an `asm!`: where its code jumped to when it has `label`
/// operands and `selector` says which one (`asm::Emitted`), else its
/// destination. Falling through a `noreturn` block is undefined: a trap.
fn leave_inline_asm<'tcx>(
    fx: &mut FunctionCx<'_, '_, 'tcx>,
    operands: &[InlineAsmOperand<'tcx>],
    options: rustc_ast::InlineAsmOptions,
    targets: &[BasicBlock],
    selector: Option<Value>,
) {
    // With `noreturn` every target is a label's.
    let destination = if options.contains(rustc_ast::InlineAsmOptions::NORETURN) { None } else { targets.first() };
    let labels: Vec<(u64, Block)> = operands
        .iter()
        .filter_map(|op| match op {
            InlineAsmOperand::Label { target_index } => Some(fx.get_block(targets[*target_index])),
            _ => None,
        })
        .zip(1..)
        .map(|(block, k)| (k, block))
        .collect();
    match (selector, destination) {
        (Some(selector), Some(&t)) if !labels.is_empty() => {
            let fallthrough = fx.get_block(t);
            fx.bcx.switch(selector, &labels, fallthrough);
        }
        (Some(selector), None) if !labels.is_empty() => {
            let fallthrough = fx.bcx.create_block();
            fx.bcx.switch(selector, &labels, fallthrough);
            fx.bcx.switch_to_block(fallthrough);
            fx.bcx.seal_block(fallthrough);
            fx.bcx.set_cold(fallthrough);
            fx.bcx.trap(1);
        }
        (_, Some(&t)) => {
            let b = fx.get_block(t);
            fx.bcx.jump(b, &[]);
        }
        (_, None) => fx.bcx.trap(1),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn assume_truth_only_strips_tests_of_zero_or_boolean_one() {
        let m = forge_ir::parse::parse_module(r#"
func @f(i32) -> i8 export {
block0(x: i32):
  z = iconst.i32 0
  c = icmp ne x, z
  d = uext.i64 c
  one = iconst.i64 1
  assumed = icmp eq d, one
  invert = icmp eq x, z
  arbitrary = iconst.i32 1
  exact = icmp eq x, arbitrary
  return assumed
}
"#).unwrap();
        let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
        let block = f.entry_block().unwrap();
        let x = f.block_params(block)[0];
        let insts = f.block_insts(block);
        let d = f.first_result(insts[2]);
        let assumed = f.first_result(insts[4]);
        let invert = f.first_result(insts[5]);
        let exact = f.first_result(insts[7]);
        assert!(is_boolean_ssa(f, d, 8));
        assert!(!is_boolean_ssa(f, x, 8));
        assert_eq!(condition_truth(f, assumed, true), (x, true));
        assert_eq!(condition_truth(f, d, true), (x, true));
        assert_eq!(condition_truth(f, invert, true), (x, false));
        assert_eq!(condition_truth(f, exact, true), (exact, true));
    }

    #[test]
    fn declaration_features_keep_function_additions_and_session_x86() {
        rustc_span::create_default_session_globals_then(|| {
            let baseline = FxIndexSet::from_iter(["neon", "fp16"].map(Symbol::intern));
            let features = ["neon", "dotprod"].map(Symbol::intern);
            let result = declaration_target_features(&baseline, features.into_iter(), None).unwrap();
            assert_eq!(result.as_slice(), ["dotprod"]);
            assert!(declaration_target_features(&baseline, baseline.iter().copied(), None).is_none());

            let baseline = FxIndexSet::from_iter(["sse2", "avx"].map(Symbol::intern));
            let avx = forge_ir::TargetFeatures::new(vec!["avx".into()]);
            let features = ["sse2", "avx", "avx2"].map(Symbol::intern);
            let result = declaration_target_features(&baseline, features.into_iter(), avx.as_deref()).unwrap();
            assert_eq!(result.as_slice(), ["avx", "avx2"]);

            let baseline = FxIndexSet::from_iter(["sse2", "avx", "bmi2", "popcnt"].map(Symbol::intern));
            let session = forge_ir::TargetFeatures::new(vec!["avx".into(), "bmi2".into(), "popcnt".into()]);
            let local = ["bmi1", "bmi2", "lzcnt"].map(Symbol::intern);
            let result = declaration_target_features(&baseline, local.into_iter(), session.as_deref()).unwrap();
            assert_eq!(result.as_slice(), ["avx", "bmi1", "bmi2", "lzcnt", "popcnt"]);

            // AArch64 session codegen features (e.g. `-C target-cpu=neoverse-n1` on Linux)
            // propagate onto both unannotated and annotated declarations without blocking
            // intra-crate inlining or baseline cross-crate inlining.
            let a64_baseline = FxIndexSet::from_iter(["neon", "fp-armv8", "crc", "fp16", "lse"].map(Symbol::intern));
            let a64_session = forge_ir::TargetFeatures::new(vec![
                "crc".into(),
                "dotprod".into(),
                "fp16".into(),
                "lse".into(),
            ]);
            let plain_tf = declaration_target_features(&a64_baseline, std::iter::empty(), a64_session.as_deref());
            let lse_tf = declaration_target_features(&a64_baseline, [Symbol::intern("lse")].into_iter(), a64_session.as_deref());
            let sha3_tf = declaration_target_features(&a64_baseline, [Symbol::intern("sha3")].into_iter(), a64_session.as_deref());
            assert_eq!(plain_tf.as_deref().unwrap().as_slice(), ["crc", "dotprod", "fp16", "lse"]);
            assert_eq!(lse_tf, plain_tf);
            assert_eq!(sha3_tf.as_deref().unwrap().as_slice(), ["crc", "dotprod", "fp16", "lse", "sha3"]);

            let mut m = forge_ir::Module::new();
            let plain_a = m.declare_func("plain_a", Signature::new(&[], &[]), Linkage::Local);
            let plain_b = m.declare_func("plain_b", Signature::new(&[], &[]), Linkage::Export);
            let sha3_fn = m.declare_func("sha3_fn", Signature::new(&[], &[]), Linkage::Local);
            let dep_base = m.declare_func("dep_base", Signature::new(&[], &[]), Linkage::Local);
            m.decls.funcs[plain_a.index()].target_features = plain_tf.clone();
            m.decls.funcs[plain_b.index()].target_features = plain_tf;
            m.decls.funcs[sha3_fn.index()].target_features = sha3_tf;
            m.decls.funcs[sha3_fn.index()].explicit_target_features = true;
            let arch = Some(forge_ir::TargetArch::AArch64);
            assert!(m.decls.func(plain_a).target_features_compatible_with_arch(m.decls.func(plain_b), arch));
            assert!(m.decls.func(plain_a).target_features_compatible_with_arch(m.decls.func(sha3_fn), arch));
            assert!(!m.decls.func(sha3_fn).target_features_compatible_with_arch(m.decls.func(plain_b), arch));
            assert!(m.decls.func(dep_base).target_features_compatible_with_arch(m.decls.func(plain_b), arch));
            assert!(!m.decls.func(plain_a).target_features_compatible_with_arch(m.decls.func(dep_base), arch));
        });
    }

    #[test]
    fn definition_explicit_target_features_survive_later_unannotated_import() {
        let session = forge_ir::TargetFeatures::new(vec![
            "crc".into(),
            "dotprod".into(),
            "fp16".into(),
            "lse".into(),
        ]);
        let explicit = forge_ir::TargetFeatures::new(vec![
            "crc".into(),
            "dotprod".into(),
            "fp16".into(),
            "lse".into(),
            "sha3".into(),
        ]);

        // 1) Defined with explicit `#[target_feature(enable = "sha3")]` first,
        //    then re-declared via unannotated `extern "C" { fn foo(); }` import.
        let mut m = forge_ir::Module::new();
        let id = m.declare_func("foo", Signature::new(&[], &[]), Linkage::Export);
        apply_decl_target_features(&mut m.decls.funcs[id.index()], Linkage::Export, explicit.clone(), true);
        let id2 = m.declare_func("foo", Signature::new(&[], &[]), Linkage::Import);
        assert_eq!(id, id2);
        apply_decl_target_features(&mut m.decls.funcs[id2.index()], Linkage::Import, session.clone(), false);
        assert_eq!(m.decls.func(id).target_features(), ["crc", "dotprod", "fp16", "lse", "sha3"]);
        assert!(m.decls.func(id).explicit_target_features);

        // 2) Reverse order: unannotated import first, then definition with explicit features.
        let id = m.declare_func("bar", Signature::new(&[], &[]), Linkage::Import);
        apply_decl_target_features(&mut m.decls.funcs[id.index()], Linkage::Import, session.clone(), false);
        let id2 = m.declare_func("bar", Signature::new(&[], &[]), Linkage::Export);
        assert_eq!(id, id2);
        apply_decl_target_features(&mut m.decls.funcs[id2.index()], Linkage::Export, explicit.clone(), true);
        assert_eq!(m.decls.func(id).target_features(), ["crc", "dotprod", "fp16", "lse", "sha3"]);
        assert!(m.decls.func(id).explicit_target_features);

        // 3) Unannotated import first, then baseline definition (`None`) settles features to `None`.
        let id = m.declare_func("baz", Signature::new(&[], &[]), Linkage::Import);
        apply_decl_target_features(&mut m.decls.funcs[id.index()], Linkage::Import, session.clone(), false);
        let id2 = m.declare_func("baz", Signature::new(&[], &[]), Linkage::Export);
        assert_eq!(id, id2);
        apply_decl_target_features(&mut m.decls.funcs[id2.index()], Linkage::Export, None, false);
        assert!(m.decls.func(id).target_features().is_empty());
        assert!(!m.decls.func(id).explicit_target_features);

        // 4) Explicit import first, then unannotated import keeps explicit features.
        let id = m.declare_func("ext", Signature::new(&[], &[]), Linkage::Import);
        apply_decl_target_features(&mut m.decls.funcs[id.index()], Linkage::Import, explicit, true);
        let id2 = m.declare_func("ext", Signature::new(&[], &[]), Linkage::Import);
        assert_eq!(id, id2);
        apply_decl_target_features(&mut m.decls.funcs[id2.index()], Linkage::Import, session, false);
        assert_eq!(m.decls.func(id).target_features(), ["crc", "dotprod", "fp16", "lse", "sha3"]);
        assert!(m.decls.func(id).explicit_target_features);
    }
}
