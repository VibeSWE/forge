//! `rustc_codegen_forge`: a rustc codegen backend that lowers MIR to Forge IR
//! and compiles it with the Forge backend.
//!
//! Usage:
//! ```text
//! RUSTFLAGS="-Zcodegen-backend=/path/to/librustc_codegen_forge.dylib -Cpanic=abort" cargo +nightly build
//! ```
//!
//! Environment knobs:
//! * `FORGE_DUMP_IR=1`      print the Forge IR of every function to stderr (before optimization)
//! * `FORGE_DUMP_FILTER=s`  only dump functions whose symbol contains `s`
//! * `FORGE_VERIFY=1`       run the IR verifier (always on in debug builds of this crate)
//! * `FORGE_OPT=0..3`       override the optimization level
//! * `FORGE_TIME=1`         print per-CGU timings, one `[forge] ` line each: to stderr, or
//!   under `forge` to the file it copies to its own stderr (`forge_ir::time`)
//! * `FORGE_TIMINGS_LOG=f`  append this crate's backend phases to `f` (`forge timings`)
//! * `FORGE_NO_ALLOC_REDIRECT=1`   an executable calls the `__rust_alloc` shim, not `__rdl_alloc`
//! * `FORGE_NO_ALLOC_FAST_PATH=1`  no direct `malloc`/`free`/`realloc` (64-bit Apple and Linux GNU/musl targets)
//! * `FORGE_EXPORT_RUST_SYMBOLS=1`  Mach-O executables keep exporting mangled Rust names
//! * `FORGE_KEEP_LOCAL_LABELS=1`    Mach-O executables keep std's `GCC_except_table` labels and the aliases of folded functions
//! * `FORGE_PGO_GEN=<dir>`          instrument compiled modules with MST edge counters writing `.fprof` profiles into `<dir>`
//! * `FORGE_PGO_ATOMIC=1`           use atomic counter increments during `FORGE_PGO_GEN`
//! * `FORGE_PGO_GEN_OUT=<dir>`      read by the instrumented program when it exits: write there, not in the `FORGE_PGO_GEN` directory
//! * `FORGE_PGO_USE=<file-or-dir>`  consume merged `.fprof` profile(s) for C³/HFSort hot/cold layout
//!   (neither mode applies to proc-macros and cargo's build scripts: they run during the build)
//! * `__FORGE_LLVM_CODEGEN=1`       LLVM generates the code (see [`ForgeCodegenBackend::llvm`])
//! * `__FORGE_LLVM_CODEGEN=guard`   LLVM checks metadata with the dylib guard armed

#![feature(rustc_private)]
#![allow(clippy::too_many_arguments)]

extern crate rustc_abi;
extern crate rustc_ast;
extern crate rustc_attr_ir;
extern crate rustc_codegen_llvm;
extern crate rustc_codegen_ssa;
extern crate rustc_const_eval;
extern crate rustc_data_structures;
extern crate rustc_errors;
#[cfg(any(windows, forge_elf_std))]
extern crate rustc_fs_util;
extern crate rustc_hir;
extern crate rustc_index;
extern crate rustc_lint_defs;
extern crate rustc_metadata;
extern crate rustc_middle;
#[cfg(test)]
extern crate rustc_serialize;
extern crate rustc_session;
extern crate rustc_span;
#[cfg(forge_rustc_1_100)]
extern crate rustc_structures;
extern crate rustc_symbol_mangling;
extern crate rustc_target;

// Prevents duplicating functions and statics that are already part of the host rustc process.
#[allow(unused_extern_crates)]
extern crate rustc_driver;

mod abi;
mod asm;
mod backend;
mod base;
mod constant;
mod driver;
mod intrinsics;
mod lto;
mod memory;
mod num;
mod place;
mod shims;
mod simd;
#[cfg(all(test, unix))]
mod source_tests;
mod timings;
mod unit_report;

use std::any::Any;

use rustc_codegen_ssa::traits::CodegenBackend;
use rustc_codegen_ssa::{CompiledModules, CrateInfo, TargetConfig};
use rustc_data_structures::unord::UnordSet;
use rustc_middle::dep_graph::WorkProductMap;
use rustc_middle::ty::TyCtxt;
use rustc_session::config::OutputFilenames;
#[cfg(forge_rustc_1_100)]
use rustc_session::{CodegenBackendInit, EarlySession, IncrCompSession, Session};
#[cfg(not(forge_rustc_1_100))]
use rustc_session::{IncrCompSession, Session};
use rustc_span::{Symbol, sym};
use rustc_target::spec::Arch;

#[cfg(forge_rustc_1_100)]
pub(crate) use rustc_structures::{CrateType, NativeLibKind};
#[cfg(not(forge_rustc_1_100))]
pub(crate) use rustc_session::config::CrateType;
#[cfg(not(forge_rustc_1_100))]
pub(crate) use rustc_attr_ir::NativeLibKind;

#[cfg(forge_rustc_1_100)]
pub(crate) type InitSession = EarlySession;
#[cfg(not(forge_rustc_1_100))]
pub(crate) type InitSession = Session;

#[cfg(forge_elf_std)]
mod elf_std;
#[cfg(forge_elf_std)]
#[path = "../build/elf_std_evidence.rs"]
mod elf_std_evidence;

#[cfg(all(test, forge_elf_std))]
#[path = "../build/elf_std.rs"]
mod elf_std_plan;

pub struct ForgeCodegenBackend {
    #[cfg(not(forge_rustc_1_100))]
    thin_lto: std::sync::atomic::AtomicBool,
    /// `__FORGE_LLVM_CODEGEN=1`: LLVM generates this crate's code, and Forge
    /// still answers what decides the crate rustc compiles (the
    /// `cfg(target_feature)` set, the intrinsics whose fallback bodies MIR
    /// inlines). `forge`'s wrapper runs the same rustc command again this
    /// way when the backend fails on a library whose metadata cargo has
    /// already handed to the crates that depend on it: the option string
    /// `-Zcodegen-backend` is part of the crate hash (SVH), so a retry
    /// without it would give them a crate they were not compiled against.
    llvm: Option<Box<dyn CodegenBackend>>,
}

impl ForgeCodegenBackend {
    fn new() -> Self {
        ForgeCodegenBackend {
            #[cfg(not(forge_rustc_1_100))]
            thin_lto: std::sync::atomic::AtomicBool::new(driver::crate_wide_opt(false)),
            llvm: None,
        }
    }
}

/// Import name for `llvm.wasm.memory.size.i32`. The wasm backend
/// (`forge_wasm::lower`) emits `memory.size` in place of calls to it.
pub(crate) const WASM_MEMORY_SIZE: &str = "__forge_wasm_memory_size";
/// Import name for `llvm.wasm.memory.grow.i32`. The wasm backend
/// (`forge_wasm::lower`) emits `memory.grow` in place of calls to it.
pub(crate) const WASM_MEMORY_GROW: &str = "__forge_wasm_memory_grow";
/// Import names for `llvm.wasm.memory.atomic.{wait32,wait64,notify}`
/// (`core::arch::wasm32::memory_atomic_*`, std's futex on a threaded
/// wasm32). The wasm backend emits the instructions in place of calls to
/// them; they are in `forge_ir::wasm_intrinsic`, not pure.
pub(crate) const WASM_MEMORY_ATOMIC_WAIT32: &str = "__forge_wasm_memory_atomic_wait32";
pub(crate) const WASM_MEMORY_ATOMIC_WAIT64: &str = "__forge_wasm_memory_atomic_wait64";
pub(crate) const WASM_MEMORY_ATOMIC_NOTIFY: &str = "__forge_wasm_memory_atomic_notify";

/// Whether `target` uses the x86-64 Win64 ABI and COFF format (`x86_64-pc-windows-gnu`
/// or `x86_64-pc-windows-msvc`).
pub(crate) fn is_win64(target: &rustc_target::spec::Target) -> bool {
    target.arch == Arch::X86_64 && target.is_like_windows
}

#[inline]
pub(crate) fn layout_align(layout: rustc_middle::ty::layout::TyAndLayout<'_>) -> rustc_abi::Align {
    #[cfg(forge_rustc_1_101)]
    {
        layout.align
    }
    #[cfg(not(forge_rustc_1_101))]
    {
        *layout.align
    }
}

fn init_common(sess: &InitSession) {
    use rustc_session::config::LtoCli;
    #[cfg(forge_rustc_1_100)]
    let lto = sess.early_lto();
    #[cfg(not(forge_rustc_1_100))]
    let lto = sess.opts.cg.lto;
    // `-C lto` (cargo's `lto = true`, "fat", "thin") is Forge's
    // whole-program mode (see `lto`): the crate that links reads the
    // Forge IR its dependencies wrote next to their rlibs (cargo builds
    // them with `-C linker-plugin-lto`) and links what has none (the
    // prebuilt std) from its rlib.
    match (sess.target.requires_lto, lto) {
        (true, _) => sess.dcx().fatal("rustc_codegen_forge does not support targets that require LTO"),
        (false, LtoCli::Yes | LtoCli::Fat | LtoCli::NoParam | LtoCli::Thin) if sess.opts.incremental.is_some() => {
            sess.dcx().fatal("rustc_codegen_forge: `-C lto` needs a non-incremental build (set `incremental = false` in the profile)")
        }
        (false, _) => {}
    }
    // Refuse targets Forge has no ABI / object format for before any
    // code is generated.
    if let Err(e) = backend::check_target(&sess.target.llvm_target) {
        sess.dcx().fatal(format!("rustc_codegen_forge: {e}"));
    }
    if sess.target.arch == Arch::Wasm32 {
        // Unwinding is WebAssembly exception handling (`try_table`,
        // `throw`); Forge has no other scheme for wasm32.
        if sess.opts.cg.panic.unwrap_or(sess.target.panic_strategy).unwinds() && !wasm_exception_handling_enabled(sess) {
            sess.dcx().fatal(
                "rustc_codegen_forge: wasm32 panic=unwind needs the `exception-handling` target feature; drop -Ctarget-feature=-exception-handling or use -Cpanic=abort",
            );
        }
        let cli_cpu = sess.opts.cg.target_cpu.as_deref();
        if let Some(e) = wasm1_error(cli_cpu, sess.target.cpu.as_ref(), &sess.target.features, &sess.opts.cg.target_feature) {
            sess.dcx().fatal(e);
        }
    }
    // Exploit mitigations Forge does not implement must not vanish
    // silently: say which ones the code compiled here lacks.
    for missing in unsupported_mitigations(&sess.opts) {
        sess.dcx().warn(format!(
            "rustc_codegen_forge: {missing} is not implemented by the Forge backend; this crate's code is built without it (use `forge build --llvm`, or drop the flag)"
        ));
    }
    // Validate PGO environment configuration once per rustc process.
    if let Err(e) = pgo_mode() {
        sess.dcx().fatal(format!("rustc_codegen_forge: {e}"));
    }
    // rustc's jobserver client (`jobserver::Proxy`) has installed the
    // `jobserver` crate's `SIGUSR1` handler, which neither restarts
    // reads nor resets itself: macOS cannot report that, so say it.
    backend::ir::threads::trust_existing_sigusr1();
}

impl CodegenBackend for ForgeCodegenBackend {
    fn name(&self) -> &'static str {
        "forge"
    }

    #[cfg(forge_rustc_1_100)]
    fn init(&mut self, sess: &EarlySession) -> CodegenBackendInit {
        // LLVM's target machine features; the rest is what Forge says, so
        // that the MIR rustc writes in the metadata is the same.
        let global_backend_features = match self.llvm.as_mut() {
            Some(llvm) => llvm.init(sess).global_backend_features,
            None => {
                init_common(sess);
                vec![]
            }
        };
        CodegenBackendInit {
            global_backend_features,
            replaced_intrinsics: vec![],
            fallback_intrinsics: vec![sym::type_id_eq],
            thin_lto_supported: driver::crate_wide_opt(sess.opts.incremental.is_some()),
        }
    }

    #[cfg(not(forge_rustc_1_100))]
    fn init(&self, sess: &Session) {
        match &self.llvm {
            Some(llvm) => llvm.init(sess),
            None => init_common(sess),
        }
        self.thin_lto.store(driver::crate_wide_opt(sess.opts.incremental.is_some()), std::sync::atomic::Ordering::Relaxed);
    }

    #[cfg(not(forge_rustc_1_100))]
    fn fallback_intrinsics(&self) -> Vec<Symbol> {
        vec![sym::type_id_eq]
    }

    #[cfg(not(forge_rustc_1_100))]
    fn thin_lto_supported(&self) -> bool {
        self.thin_lto.load(std::sync::atomic::Ordering::Relaxed)
    }

    fn target_config(&self, sess: &InitSession) -> TargetConfig {
        // rustc's checks of `-Ctarget-feature` (a name without `+` or `-`,
        // unknown, unstable and forbidden names, features that go
        // together) come with the function its backends compute the
        // enabled features with. Forge answers with the features it
        // implements, below, and keeps the checks.
        let _ = rustc_codegen_ssa::target_features::internal_target_features::<1>(sess, |feature| std::iter::once(feature).collect(), |_| false);
        let target_features = match sess.target.arch {
            // The features of `-Ctarget-cpu`, the target spec, and
            // `-Ctarget-feature`, with rustc's implications, that Forge
            // implements (`AARCH64_CFG_FEATURES`).
            Arch::AArch64 => {
                let cpu = sess.opts.cg.target_cpu.as_deref().unwrap_or(sess.target.cpu.as_ref());
                let host_native = if cpu == "native" {
                    host_aarch64_native_features()
                } else {
                    Vec::new()
                };
                let rust_features = sess.target.rust_target_features();
                let implied = |feature: &str| {
                    rust_features.iter().find(|&&(name, ..)| name == feature).map_or(&[][..], |&(_, _, implied)| implied)
                };
                aarch64_target_config_features(cpu, &sess.target.features, &sess.opts.cg.target_feature, &host_native, &implied)
                    .into_iter()
                    .map(Symbol::intern)
                    .collect()
            }
            // The features of `-Ctarget-cpu` and `-Ctarget-feature`, with rustc's
            // implications, that Forge implements (`X86_CFG_FEATURES`).
            Arch::X86_64 => {
                let cpu = sess.opts.cg.target_cpu.as_deref().unwrap_or(sess.target.cpu.as_ref());
                let host_native = if cpu == "native" {
                    host_x86_native_features()
                } else {
                    Vec::new()
                };
                let rust_features = sess.target.rust_target_features();
                let implied = |feature: &str| {
                    rust_features.iter().find(|&&(name, ..)| name == feature).map_or(&[][..], |&(_, _, implied)| implied)
                };
                x86_target_config_features(cpu, &sess.opts.cg.target_feature, &host_native, &implied)
                    .into_iter()
                    .map(Symbol::intern)
                    .collect()
            }
            Arch::Wasm32 => {
                let cpu = sess.opts.cg.target_cpu.as_deref().unwrap_or(sess.target.cpu.as_ref());
                let mut features: Vec<Symbol> = wasm_cfg_features(cpu, &sess.target.features, &sess.opts.cg.target_feature)
                    .into_iter()
                    .map(Symbol::intern)
                    .collect();
                // One answer for `cfg(target_feature = "simd128")` and the
                // vectorizers (`base.rs` reads it back from the session).
                if wasm_simd_enabled(sess) {
                    features.push(Symbol::intern("simd128"));
                }
                // Likewise `cfg(target_feature = "atomics")` (std's futex
                // locks and thread-locals) and the code of every module:
                // atomic instructions, thread-locals through `__tls_base`.
                if wasm_atomics_enabled(sess) {
                    features.push(Symbol::intern("atomics"));
                }
                // `cfg(target_feature = "tail-call")`, and what lets
                // `forge-wasm` emit `return_call` (`base.rs` reads it back).
                if wasm_tail_call_enabled(sess) {
                    features.push(Symbol::intern("tail-call"));
                }
                // `cfg(target_feature = "exception-handling")`, and what
                // lets `forge-wasm` lower landing pads to `try_table`
                // (`base.rs` reads it back).
                if wasm_exception_handling_enabled(sess) {
                    features.push(Symbol::intern("exception-handling"));
                }
                // `cfg(target_feature = "relaxed-simd")`, and the module's
                // `WasmFeatures::RELAXED_SIMD` (`base.rs`).
                if wasm_relaxed_simd_enabled(sess) {
                    features.push(Symbol::intern("relaxed-simd"));
                }
                features
            }
            _ => vec![],
        };
        TargetConfig {
            internal_target_features: UnordSet::from_iter(target_features),
            has_reliable_f16: false,
            has_reliable_f16_math: false,
            #[cfg(forge_rustc_1_100)]
            has_reliable_f16b: false,
            has_reliable_f128: false,
            has_reliable_f128_math: false,
        }
    }

    fn print_version(&self) {
        println!("Forge backend version: {}", env!("CARGO_PKG_VERSION"));
    }

    /// rustc's own loader, with every dylib query noted for `forge`'s
    /// wrapper (see `unit_report`). With LLVM generating the code
    /// (`__FORGE_LLVM_CODEGEN=1`) the guard stays unarmed: such a unit is not
    /// stored whole on the strength of it.
    fn metadata_loader(&self) -> Box<rustc_metadata::creader::MetadataLoaderDyn> {
        let inner = Box::new(rustc_codegen_ssa::back::metadata::DefaultMetadataLoader);
        Box::new(unit_report::GuardedLoader::new(inner, self.llvm.is_none()))
    }

    fn has_mnemonic(&self, _sess: &Session, mnemonic: &str) -> bool {
        mnemonic == "ret"
    }

    fn provide(&self, providers: &mut rustc_middle::util::Providers) {
        if let Some(llvm) = &self.llvm {
            return llvm.provide(providers);
        }
        let _ = DEFAULT_PARTITION.set(providers.queries.collect_and_partition_mono_items);
        providers.queries.collect_and_partition_mono_items = partition_mono_items;
        // rustc answers this for dependencies only. Each codegen unit asks it
        // of this crate: reading the attributes there would tie every unit to
        // all of them, and an edit of any other one would compile them again.
        providers.queries.is_no_builtins = |tcx, _: rustc_middle::query::LocalCrate| rustc_attr_ir::find_attr!(tcx, crate, NoBuiltins);
    }

    fn target_cpu(&self, sess: &Session) -> String {
        if let Some(llvm) = &self.llvm {
            return llvm.target_cpu(sess);
        }
        match sess.opts.cg.target_cpu {
            Some(ref name) => name,
            None => sess.target.cpu.as_ref(),
        }
        .to_owned()
    }

    fn codegen_crate(&self, tcx: TyCtxt<'_>) -> Box<dyn Any> {
        if let Some(llvm) = &self.llvm {
            return llvm.codegen_crate(tcx);
        }
        if let Err(e) = lto::check_cli_crate_types(tcx.sess, tcx.crate_types()) {
            tcx.dcx().fatal(e);
        }
        if let Err(e) = lto::check_dylib_exports() {
            tcx.dcx().fatal(e);
        }
        driver::init_session_allocator(tcx);
        // For the tests of what `forge` does when the plugin panics.
        if std::env::var("FORGE_TEST_PANIC").is_ok_and(|c| c == tcx.crate_name(rustc_hir::def_id::LOCAL_CRATE).as_str()) {
            panic!("FORGE_TEST_PANIC: asked to panic in this crate");
        }
        if timings::enabled() {
            timings::backend_started(tcx.crate_name(rustc_hir::def_id::LOCAL_CRATE).as_str());
        }
        unit_report::expanded(tcx);
        driver::note_deferred_deps(tcx);
        if let lto::Role::Write(path) = driver::lto_role(tcx) {
            lto::record::begin(tcx);
            lto::c_ir::write(tcx, path);
        }
        if let lto::Role::Link { paths, .. } = driver::lto_role(tcx)
            && std::env::var_os("FORGE_LTO_ONLY").is_none() {
                // The crate's source, as rustc hashed it while reading: all
                // the cache needs to guess that nothing changed.
                let mut hint = lto::Key::new();
                for f in tcx.sess.source_map().files().iter().filter(|f| f.cnum == rustc_hir::def_id::LOCAL_CRATE) {
                    hint.field(format!("{:?}", f.src_hash).as_bytes());
                }
                let program = format!("{:x}", tcx.stable_crate_id(rustc_hir::def_id::LOCAL_CRATE).as_u64());
                lto::prefetch(paths, hint.hex(), program);
            }
        if tcx.sess.opts.incremental.is_none()
            && !tcx.dep_graph.is_fully_enabled()
            && !tcx.sess.opts.unstable_opts.no_codegen
            && tcx.sess.opts.output_types.should_codegen()
        {
            let total_size: usize = tcx
                .collect_and_partition_mono_items(())
                .codegen_units
                .iter()
                .map(|cgu| cgu.size_estimate())
                .sum();
            memory::start(total_size);
        } else {
            memory::start(0);
        }
        driver::lower_ahead(tcx);
        Box::new(rustc_codegen_ssa::base::codegen_crate(driver::ForgeDriver, tcx))
    }

    fn join_codegen(
        &self,
        ongoing_codegen: Box<dyn Any>,
        sess: &Session,
        incr_comp_session: Option<&IncrCompSession>,
        outputs: &OutputFilenames,
        crate_info: &CrateInfo,
    ) -> (CompiledModules, WorkProductMap) {
        if let Some(llvm) = &self.llvm {
            return llvm.join_codegen(ongoing_codegen, sess, incr_comp_session, outputs, crate_info);
        }
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        if let Some(session) = incr_comp_session {
            // The `-working` directory rustc finalizes. Before 1.100 it is
            // also where the previous session's files were linked.
            #[cfg(forge_rustc_1_100)]
            let working = &session.new_session_directory;
            #[cfg(not(forge_rustc_1_100))]
            let working = &session.session_directory;
            unit_report::incremental(working);
        }
        memory::frontend_done();
        let (mut modules, products) = ongoing_codegen
            .downcast::<rustc_codegen_ssa::back::write::OngoingCodegen<driver::ForgeDriver>>()
            .unwrap()
            .join(sess, incr_comp_session, crate_info);
        // The native code of the dependencies that left it to this link.
        match driver::deferred_objects(outputs) {
            Ok(more) => modules.modules.extend(more),
            Err(e) => lto::missing_native_code(sess, e),
        }
        lto::record::release();
        #[cfg(feature = "backend")]
        if let Some(symbol) = lto::record::symbol() {
            match driver::module_record_object(sess, outputs, &symbol) {
                Ok(record) => modules.modules.push(record),
                Err(e) => sess.dcx().fatal(e),
            }
        }
        match driver::lto_assembly_objects(outputs) {
            Ok(more) => modules.modules.extend(more),
            Err(e) => sess.dcx().fatal(e),
        }
        timings::backend_done();
        (modules, products)
    }

    fn link(
        &self,
        sess: &Session,
        mut compiled_modules: CompiledModules,
        mut crate_info: CrateInfo,
        metadata: rustc_metadata::EncodedMetadata,
        outputs: &OutputFilenames,
    ) {
        if let Some(llvm) = &self.llvm {
            return llvm.link(sess, compiled_modules, crate_info, metadata, outputs);
        }
        let link_started = timings::enabled().then(|| (crate_info.local_crate_name.to_string(), timings::now_us()));
        #[cfg(feature = "backend")]
        let apple_ld = apple_ld_executable(sess, &crate_info);
        #[cfg(not(feature = "backend"))]
        let apple_ld = false;
        if apple_ld {
            hide_rust_symbols_of_executable(sess, &mut crate_info);
        }
        let linked_drop_sidecars = lto::filter_dylib_link_exports(sess, &mut crate_info, &compiled_modules);
        if let Err(e) = lto::relink_upstream_objects(sess, &mut crate_info) {
            sess.dcx().fatal(e);
        }
        match lto::upstream_archive_objects(sess, outputs, &crate_info) {
            Ok(more) => compiled_modules.modules.extend(more),
            Err(e) => sess.dcx().fatal(e),
        }
        let strip_list = if apple_ld {
            strip_local_labels(sess, &mut crate_info, &compiled_modules, outputs)
        } else {
            None
        };
        #[cfg(forge_elf_std)]
        let _relaxed = elf_std::link_inputs(sess, &mut crate_info);
        #[cfg(forge_sectioned_std)]
        let _sectioned = windows_std_archive(sess, &mut crate_info);
        let wasm_outputs = wasm_shrink_targets(sess, &crate_info, outputs);
        rustc_codegen_ssa::back::link::link_binary(
            sess,
            &rustc_codegen_ssa::back::archive::ArArchiveBuilderBuilder,
            compiled_modules,
            crate_info,
            metadata,
            outputs,
            self.name(),
        );
        for (obj_path, drop_path) in linked_drop_sidecars {
            if !obj_path.exists() {
                let _ = std::fs::remove_file(drop_path);
            }
        }
        if let Some(p) = strip_list {
            let _ = std::fs::remove_file(p);
        }
        shrink_wasm_outputs(sess, &wasm_outputs);
        if let Some((krate, start)) = link_started {
            timings::linked(&krate, start);
        }
    }
}

/// The linked `.wasm` files to shrink after `link_binary`: executables and
/// cdylibs of an optimized `wasm32` build, unless `FORGE_NO_WASM_SHRINK=1`.
fn wasm_shrink_targets(sess: &Session, crate_info: &CrateInfo, outputs: &OutputFilenames) -> Vec<std::path::PathBuf> {
    if !cfg!(feature = "backend")
        || !sess.target.is_like_wasm
        || sess.opts.optimize == rustc_session::config::OptLevel::No
        || env_flag("FORGE_NO_WASM_SHRINK")
    {
        return Vec::new();
    }
    crate_info
        .crate_types
        .iter()
        .filter(|&&t| matches!(t, CrateType::Executable | CrateType::Cdylib))
        .filter_map(|&t| {
            match rustc_session::output::out_filename(sess, t, outputs, crate_info.local_crate_name) {
                rustc_session::config::OutFileName::Real(p) => Some(p),
                rustc_session::config::OutFileName::Stdout => None,
            }
        })
        .collect()
}

/// Is `bytes` a WebAssembly component, the output of a `wasm32-wasip2`
/// link (`wasm-component-ld`), and not a core module? Both start with
/// `\0asm`; the four bytes after it are the version, `0x0d`, and the layer,
/// `1` (a core module: version `1`, layer `0`).
#[cfg(any(feature = "backend", test))]
fn is_wasm_component(bytes: &[u8]) -> bool {
    bytes.len() >= 8 && bytes[..4] == *b"\0asm" && bytes[4..8] == [0x0d, 0x00, 0x01, 0x00]
}

/// A bad cache entry is a miss. Never publish or use a result without
/// checking it against the current link, including on a cache hit.
#[cfg(feature = "backend")]
fn shrink_linked_wasm(bytes: &[u8], record: Option<&lto::library::Record>) -> Result<Option<Vec<u8>>, String> {
    use forge_wasm::shrink::{check_shrunk, shrink_wasm};
    if let Some(out) = record.and_then(|r| r.read())
        && out.len() < bytes.len()
        && check_shrunk(bytes, &out).is_ok()
    {
        if forge_ir::time::enabled() {
            forge_ir::time::print(format_args!("reused shrunk wasm"));
        }
        return Ok(Some(out));
    }
    let out = shrink_wasm(bytes)?;
    if out.len() >= bytes.len() {
        return Ok(None);
    }
    check_shrunk(bytes, &out).map_err(|e| format!("the result fails its check: {e}"))?;
    if let Some(r) = record {
        r.write(&[], &out);
    }
    Ok(Some(out))
}

/// Re-encode the padded LEB128s `wasm-ld` leaves in each linked module
/// (`forge_wasm::shrink`). A module that fails to parse, or whose shrunk
/// copy fails the structural check against it
/// (`forge_wasm::shrink::check_shrunk`), is left as linked. So is a
/// component, without a warning: the shrinker reads core modules, and the
/// ones a component embeds are not rewritten.
fn shrink_wasm_outputs(sess: &Session, paths: &[std::path::PathBuf]) {
    #[cfg(feature = "backend")]
    for p in paths {
        let Ok(bytes) = std::fs::read(p) else { continue };
        if is_wasm_component(&bytes) {
            continue;
        }
        let record = lto::library::Record::for_linked_wasm(p, &bytes);
        match shrink_linked_wasm(&bytes, record.as_ref()) {
            Ok(Some(out)) => {
                if let Err(e) = std::fs::write(p, out) {
                    sess.dcx().fatal(format!("rustc_codegen_forge: writing {}: {e}", p.display()));
                }
            }
            Ok(None) => {}
            Err(e) => sess.dcx().warn(format!("rustc_codegen_forge: not shrinking {}: {e}", p.display())),
        }
    }
    #[cfg(not(feature = "backend"))]
    let _ = (sess, paths);
}

#[cfg(test)]
mod wasm_component_tests {
    use super::is_wasm_component;

    #[test]
    fn a_component_header_is_told_from_a_core_module_s() {
        // What `wasm-component-ld` writes for `wasm32-wasip2`.
        assert!(is_wasm_component(b"\0asm\x0d\x00\x01\x00"));
        assert!(is_wasm_component(b"\0asm\x0d\x00\x01\x00\x00\x04name"));
        // A core module, which is shrunk.
        assert!(!is_wasm_component(b"\0asm\x01\x00\x00\x00"));
        assert!(!is_wasm_component(b"\0asm\x01\x00\x00\x00\x01\x04\x01\x60\x00\x00"));
        // Another version or layer, another file, a short one: the
        // shrinker's own check reports those.
        for other in [
            &b"\0asm\x0d\x00\x00\x00"[..],
            b"\0asm\x01\x00\x01\x00",
            b"\0asm\x0c\x00\x01\x00",
            b"\0asm\x0d\x00\x01",
            b"\0asm",
            b"",
            b"\x7fELF\x0d\x00\x01\x00",
            b"\x0d\x00\x01\x00\0asm",
        ] {
            assert!(!is_wasm_component(other), "{other:?}");
        }
    }

    /// The shrinker refuses a component: the reason `shrink_wasm_outputs`
    /// skips one first, where it would otherwise warn on every
    /// `wasm32-wasip2` link.
    #[test]
    #[cfg(feature = "backend")]
    fn the_shrinker_only_reads_core_modules() {
        let component = b"\0asm\x0d\x00\x01\x00";
        assert!(is_wasm_component(component));
        assert_eq!(forge_wasm::shrink::shrink_wasm(component).unwrap_err(), "not a WebAssembly 1.0 module");
        let module = b"\0asm\x01\x00\x00\x00";
        assert!(!is_wasm_component(module));
        assert_eq!(forge_wasm::shrink::shrink_wasm(module).unwrap(), module);
    }
}

/// The hardening flags of `opts` whose code generation Forge lacks. The
/// linker-level ones (`relro-level`, PIE, NX stack, `/DYNAMICBASE`,
/// `/NXCOMPAT`) are rustc's linker arguments and apply as with LLVM;
/// overflow checks and debug assertions are MIR, which Forge compiles.
fn unsupported_mitigations(opts: &rustc_session::config::Options) -> Vec<&'static str> {
    use rustc_session::config::{CFGuard, CFProtection};
    // `-Z stack-protector` is implemented (`forge_codegen::stack_protect`).
    let mut missing = Vec::new();
    if opts.cg.control_flow_guard != CFGuard::Disabled {
        missing.push("-C control-flow-guard");
    }
    if opts.unstable_opts.cf_protection != CFProtection::None {
        missing.push("-Z cf-protection");
    }
    if opts.unstable_opts.branch_protection.is_some() {
        missing.push("-Z branch-protection");
    }
    if !opts.unstable_opts.sanitizer.is_empty() {
        missing.push("-Z sanitizer");
    }
    missing
}

/// For optimized, stripped executables, use the archive prepared from the
/// exact same sysroot at backend build time. The original rlib remains the
/// source of types, crate metadata and native library declarations.
#[cfg(forge_sectioned_std)]
fn windows_std_archive(sess: &Session, info: &mut CrateInfo) -> Option<impl Drop + use<>> {
    use rustc_middle::middle::dependency_format::Linkage;
    use rustc_session::config::{DebugInfo, OptLevel, Strip};
    use std::hash::Hasher;

    if sess.target.llvm_target != "x86_64-pc-windows-gnu"
        || info.crate_types != [CrateType::Executable]
        || sess.opts.optimize == OptLevel::No
        || sess.opts.debuginfo != DebugInfo::None
        || sess.opts.cg.strip == Strip::None
        || sess.opts.cg.linker_plugin_lto.enabled()
        || sess.opts.cg.link_dead_code == Some(true)
        || sess.opts.unstable_opts.export_executable_symbols
    {
        return None;
    }
    // Each same-toolchain archive is prepared independently. A custom-built
    // sysroot crate can coexist with the others.
    const ARCHIVES: &[(&str, u64, &[u8])] = include!(concat!(env!("OUT_DIR"), "/native-archives.rs"));
    let formats = info.dependency_formats.get(&CrateType::Executable)?;
    let dir = rustc_fs_util::TempDirBuilder::new().prefix("forge-std-").tempdir_in(std::env::temp_dir()).ok()?;
    for &c in &info.used_crates {
        if formats.get(c) != Some(&Linkage::Static) { continue }
        let Some(src) = info.used_crate_source.get_mut(&c) else { continue };
        let Some(path) = src.rlib.as_ref() else { continue };
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else { continue };
        let Some(&(_, id, bytes)) = ARCHIVES.iter().find(|entry| entry.0 == name) else { continue };
        let Ok(input) = std::fs::File::open(path) else { continue };
        // A compiler input is immutable for the duration of the link.
        let Ok(map) = (unsafe { rustc_data_structures::memmap::Mmap::map(input) }) else { continue };
        let mut hash = std::collections::hash_map::DefaultHasher::new();
        hash.write(&map);
        if hash.finish() != id { continue }
        let replacement = dir.path().join(name);
        if std::fs::write(&replacement, bytes).is_ok() {
            std::sync::Arc::make_mut(src).rlib = Some(replacement);
        }
    }
    Some(dir)
}

/// Limit both symbol-table optimizations to Apple's linker. Ask rustc to
/// resolve the target defaults, `-C linker`, linker flavor and LLD feature
/// before checking the driver and its arguments.
#[cfg(feature = "backend")]
fn apple_ld_executable(sess: &Session, info: &CrateInfo) -> bool {
    use rustc_target::spec::{LinkerFlavor, Lld};

    if !sess.target.is_like_darwin || info.crate_types != [CrateType::Executable] {
        return false;
    }
    let (linker, flavor) = rustc_codegen_ssa::back::link::linker_and_flavor(sess);
    let args = sess.opts.unstable_opts.pre_link_args.iter().chain(&sess.opts.cg.link_args);
    matches!(flavor, LinkerFlavor::Darwin(_, Lld::No))
        && forge::uses_apple_ld(cfg!(target_os = "macos"), &linker, args.map(String::as_str))
}

/// Symbols the symbol table of an executable does not need; the linker is
/// given a strip list for them (`-non_global_symbols_strip_list`, names
/// and wildcard patterns):
///
/// * The LLVM-built objects (std's) name every LSDA with a local
///   `GCC_except_tableN` label, and ld copies each into the executable's
///   symbol table: about 36 bytes of `__LINKEDIT` per table, naming no
///   code (backtraces only use function names). Forge's own tables are
///   linker-private already.
/// * A function folded into an identical one keeps its name as an alias
///   when other objects can reference it: a second name for one address,
///   about 120 bytes each ([`folded_aliases`]).
///
/// Executables on Mach-O only, and not when the user passes strip options;
/// `FORGE_KEEP_LOCAL_LABELS=1` keeps them. Returns the list file, to
/// remove after the link.
fn strip_local_labels(
    sess: &Session,
    crate_info: &mut CrateInfo,
    compiled_modules: &CompiledModules,
    outputs: &OutputFilenames,
) -> Option<std::path::PathBuf> {
    if env_flag("FORGE_KEEP_LOCAL_LABELS") || sess.opts.cg.link_args.iter().any(|a| a.contains("strip_list")) {
        return None;
    }
    let path = outputs.with_extension("forge-strip-list");
    let mut list = b"GCC_except_table*\n".to_vec();
    for name in folded_aliases(crate_info, compiled_modules) {
        list.extend_from_slice(&name);
        list.push(b'\n');
    }
    // `-Wl,` splits at commas.
    if path.to_str().is_none_or(|p| p.contains(',')) || std::fs::write(&path, list).is_err() {
        return None;
    }
    for arg in ["-non_global_symbols_strip_list", path.to_str().unwrap()] {
        crate_info.used_libraries.push(rustc_codegen_ssa::NativeLib {
            kind: NativeLibKind::LinkArg,
            name: Symbol::intern(arg),
            cfg: None,
            verbatim: false,
            dll_imports: Vec::new(),
        });
    }
    Some(path)
}

/// The names identical code folding left as aliases in the objects of this
/// link (the crate's own and its dependencies', std's included: LLVM
/// merges functions too): text symbols other objects can reference, at the
/// address of an earlier symbol of their object. Reading the symbol tables
/// takes 1 to 2 ms (`FORGE_TIME=1` prints it). A backtrace names that
/// address once whichever name the table has. A name that is also a local
/// function of some object (a private copy of the same item) is kept: the
/// list goes by name.
fn folded_aliases(crate_info: &CrateInfo, compiled_modules: &CompiledModules) -> Vec<Vec<u8>> {
    use object::read::archive::ArchiveFile;
    use object::{Object as _, ObjectSymbol as _, SymbolKind};
    use rustc_data_structures::fx::FxHashSet as Set;
    use std::hash::Hasher as _;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[inline]
    fn hash_bytes(bytes: &[u8]) -> u64 {
        let mut h = rustc_hash::FxHasher::default();
        h.write(bytes);
        h.finish()
    }

    fn scan(data: &[u8], aliases: &mut Vec<Vec<u8>>, local_hashes: &mut Set<u64>) {
        let Ok(file) = object::File::parse(data) else { return };
        let mut seen: Set<(Option<object::SectionIndex>, u64)> = Set::default();
        for s in file.symbols() {
            // A weak definition is not folded, and the linker may take
            // another object's: it is no alias, and keeps no address named.
            if !s.is_definition() || s.kind() != SymbolKind::Text || s.is_weak() {
                continue;
            }
            let Ok(name) = s.name_bytes() else { continue };
            // Linker-private and assembler-local names are not in the
            // linked table: they keep no address named.
            if name.is_empty() || name[0] == b'l' || name[0] == b'L' {
                continue;
            }
            let first = seen.insert((s.section_index(), s.address()));
            if s.is_local() {
                local_hashes.insert(hash_bytes(name));
            } else if !first && !name.iter().any(|c| b"*?[\\\n".contains(c)) {
                aliases.push(name.to_vec());
            }
        }
    }

    fn scan_exact_locals(data: &[u8], suspect: &Set<&[u8]>, confirmed: &mut Set<Vec<u8>>) {
        let Ok(file) = object::File::parse(data) else { return };
        for s in file.symbols() {
            if !s.is_definition() || s.kind() != SymbolKind::Text || s.is_weak() || !s.is_local() {
                continue;
            }
            let Ok(name) = s.name_bytes() else { continue };
            if name.is_empty() || name[0] == b'l' || name[0] == b'L' {
                continue;
            }
            if suspect.contains(name) {
                confirmed.insert(name.to_vec());
            }
        }
    }

    let map = |p: &std::path::Path| {
        let file = std::fs::File::open(p).ok()?;
        // The file is an input of this link: nothing writes to it now.
        unsafe { rustc_data_structures::memmap::Mmap::map(file) }.ok()
    };

    let start = std::time::Instant::now();
    // `(is_rlib, path)` in deterministic order.
    let mut inputs: Vec<(bool, &std::path::Path)> = Vec::with_capacity(
        compiled_modules.modules.len() + crate_info.used_crates.len(),
    );
    for m in &compiled_modules.modules {
        if let Some(p) = m.object.as_deref() {
            inputs.push((false, p));
        }
    }
    for &cnum in &crate_info.used_crates {
        if let Some(rlib) = crate_info.used_crate_source.get(&cnum).and_then(|s| s.rlib.as_ref()) {
            inputs.push((true, rlib.as_path()));
        }
    }

    let scan_input = |(is_rlib, path): (bool, &std::path::Path)| -> (Vec<Vec<u8>>, Set<u64>) {
        let mut aliases = Vec::new();
        let mut local_hashes = Set::default();
        let Some(data) = map(path) else { return (aliases, local_hashes) };
        if !is_rlib {
            scan(&data, &mut aliases, &mut local_hashes);
        } else if let Ok(archive) = ArchiveFile::parse(&*data) {
            for member in archive.members().flatten() {
                if member.name().ends_with(b".o")
                    && let Ok(obj) = member.data(&*data)
                {
                    scan(obj, &mut aliases, &mut local_hashes);
                }
            }
        }
        (aliases, local_hashes)
    };

    type ScanResult = (Vec<Vec<u8>>, Set<u64>);
    let results: Vec<ScanResult> = if inputs.len() >= 2 && forge_ir::threads::limit() > 1 {
        let n = inputs.len();
        let slots: Vec<std::sync::Mutex<Option<ScanResult>>> =
            (0..n).map(|_| std::sync::Mutex::new(None)).collect();
        let next = AtomicUsize::new(0);
        forge_ir::threads::run(n, || loop {
            let k = next.fetch_add(1, Ordering::Relaxed);
            if k >= n {
                break;
            }
            let res = scan_input(inputs[k]);
            *slots[k].lock().unwrap() = Some(res);
        });
        slots.into_iter().map(|m| m.into_inner().unwrap().unwrap()).collect()
    } else {
        inputs.iter().copied().map(scan_input).collect()
    };

    let mut aliases = Vec::new();
    let mut local_hashes = Set::default();
    for (a, lh) in &results {
        aliases.extend(a.iter().cloned());
        local_hashes.extend(lh.iter().copied());
    }

    // Only verify exact byte equality for aliases whose 64-bit hash matched a
    // local text symbol, avoiding heap allocations for the tens of thousands of
    // non-matching local symbols across std and dependencies.
    let suspect_hashes: Set<u64> = aliases
        .iter()
        .map(|n| hash_bytes(n))
        .filter(|h| local_hashes.contains(h))
        .collect();
    if !suspect_hashes.is_empty() {
        let suspect: Set<&[u8]> = aliases
            .iter()
            .filter(|n| suspect_hashes.contains(&hash_bytes(n)))
            .map(Vec::as_slice)
            .collect();
        let mut confirmed = Set::default();
        for (&(is_rlib, path), (_, lh)) in inputs.iter().zip(&results) {
            if !suspect_hashes.iter().any(|h| lh.contains(h)) {
                continue;
            }
            let Some(data) = map(path) else { continue };
            if !is_rlib {
                scan_exact_locals(&data, &suspect, &mut confirmed);
            } else if let Ok(archive) = ArchiveFile::parse(&*data) {
                for member in archive.members().flatten() {
                    if member.name().ends_with(b".o")
                        && let Ok(obj) = member.data(&*data)
                    {
                        scan_exact_locals(obj, &suspect, &mut confirmed);
                    }
                }
            }
        }
        aliases.retain(|n| !confirmed.contains(n));
    }

    if forge_ir::time::enabled() {
        forge_ir::time::print(format_args!("{} folded aliases found in {:?}", aliases.len(), start.elapsed()));
    }
    aliases
}

/// A Mach-O executable exports every external symbol it defines: each
/// mangled Rust name gets a node in the export trie although nothing can
/// import it (fat LTO makes them all internal). The linker is told not to
/// export Rust-mangled names; they stay in the symbol table, as local
/// symbols, so backtraces still name them. Unmangled names (`main`,
/// `#[no_mangle]`, C and C++ symbols) stay exported.
fn hide_rust_symbols_of_executable(sess: &Session, crate_info: &mut CrateInfo) {
    if sess.opts.unstable_opts.export_executable_symbols || env_flag("FORGE_EXPORT_RUST_SYMBOLS") {
        return;
    }
    // Whoever passes export options of their own decides.
    if sess.opts.cg.link_args.iter().any(|a| a.contains("export") || a.contains("rdynamic")) {
        return;
    }
    // v0: `_R` then the first tag of the path; legacy: `_ZN..17h<hash>E`,
    // the hash being 16 hexadecimal characters.
    let patterns = ["__R[CMXYNIB]*".to_string(), format!("__ZN*17h{}E", "[0-9a-f]".repeat(16))];
    for p in patterns {
        for arg in ["-unexported_symbol", &p] {
            crate_info.used_libraries.push(rustc_codegen_ssa::NativeLib {
                kind: NativeLibKind::LinkArg,
                name: Symbol::intern(arg),
                cfg: None,
                verbatim: false,
                dll_imports: Vec::new(),
            });
        }
    }
}

/// Metadata-only checks keep LLVM's configuration and query providers.
/// A codegen retry must keep Forge's configuration to match
/// the metadata already handed to downstream crates.
struct GuardedLlvm(Box<dyn CodegenBackend>);

impl CodegenBackend for GuardedLlvm {
    fn metadata_loader(&self) -> Box<rustc_metadata::creader::MetadataLoaderDyn> {
        Box::new(unit_report::GuardedLoader::new(self.0.metadata_loader(), true))
    }

    fn target_cpu(&self, sess: &Session) -> String {
        // rustc skips codegen_crate for checks but still asks for the CPU
        // when building CrateInfo, after parallel metadata encoding is done.
        // Only then is it safe for expanded() to allocate an expansion id.
        rustc_middle::ty::tls::with_opt(|tcx| {
            if let Some(tcx) = tcx {
                unit_report::expanded(tcx);
            }
        });
        self.0.target_cpu(sess)
    }

    fn name(&self) -> &'static str {
        self.0.name()
    }

    #[cfg(forge_rustc_1_100)]
    fn init(&mut self, sess: &EarlySession) -> CodegenBackendInit {
        self.0.init(sess)
    }

    #[cfg(not(forge_rustc_1_100))]
    fn init(&self, sess: &Session) {
        self.0.init(sess);
    }

    #[cfg(not(forge_rustc_1_100))]
    fn replaced_intrinsics(&self) -> Vec<Symbol> {
        self.0.replaced_intrinsics()
    }

    #[cfg(not(forge_rustc_1_100))]
    fn fallback_intrinsics(&self) -> Vec<Symbol> {
        self.0.fallback_intrinsics()
    }

    #[cfg(not(forge_rustc_1_100))]
    fn thin_lto_supported(&self) -> bool {
        self.0.thin_lto_supported()
    }

    fn target_config(&self, sess: &InitSession) -> TargetConfig {
        self.0.target_config(sess)
    }

    fn supported_crate_types(&self, sess: &Session) -> Vec<CrateType> {
        self.0.supported_crate_types(sess)
    }

    fn print(&self, req: &rustc_session::config::PrintRequest, out: &mut String, sess: &Session) {
        self.0.print(req, out, sess);
    }

    fn print_passes(&self) {
        self.0.print_passes();
    }

    fn print_version(&self) {
        self.0.print_version();
    }

    fn has_zstd(&self) -> bool {
        self.0.has_zstd()
    }

    fn has_mnemonic(&self, sess: &Session, mnemonic: &str) -> bool {
        self.0.has_mnemonic(sess, mnemonic)
    }

    fn provide(&self, providers: &mut rustc_middle::util::Providers) {
        self.0.provide(providers);
    }

    fn codegen_crate(&self, tcx: TyCtxt<'_>) -> Box<dyn Any> {
        self.0.codegen_crate(tcx)
    }

    fn join_codegen(
        &self,
        ongoing_codegen: Box<dyn Any>,
        sess: &Session,
        incr_comp_session: Option<&IncrCompSession>,
        outputs: &OutputFilenames,
        crate_info: &CrateInfo,
    ) -> (CompiledModules, WorkProductMap) {
        self.0.join_codegen(ongoing_codegen, sess, incr_comp_session, outputs, crate_info)
    }

    fn link(
        &self,
        sess: &Session,
        compiled_modules: CompiledModules,
        crate_info: CrateInfo,
        metadata: rustc_metadata::EncodedMetadata,
        outputs: &OutputFilenames,
    ) {
        self.0.link(sess, compiled_modules, crate_info, metadata, outputs);
    }
}

/// Entry point for a hot-plugged codegen backend (`-Zcodegen-backend=...`).
#[unsafe(no_mangle)]
pub fn __rustc_codegen_backend() -> Box<dyn CodegenBackend> {
    // The wrapper's settings for rustc's allocator, which has read them by
    // now. The crate (`option_env!`), its macros and the linker must not.
    if std::env::var_os("__FORGE_MALLOC_CONF").is_some() {
        // SAFETY: rustc loads its backend before it starts threads of its
        // own that read the environment.
        unsafe {
            std::env::remove_var("MALLOC_CONF");
            std::env::remove_var("__FORGE_MALLOC_CONF");
        }
    }
    let mode = std::env::var_os("__FORGE_LLVM_CODEGEN");
    if mode.as_deref().is_some_and(|v| v == "guard") {
        return Box::new(GuardedLlvm(rustc_codegen_llvm::LlvmCodegenBackend::new()));
    }
    let mut backend = ForgeCodegenBackend::new();
    if mode.is_some_and(|v| v == "1") {
        backend.llvm = Some(rustc_codegen_llvm::LlvmCodegenBackend::new());
    }
    Box::new(backend)
}

#[cfg(target_arch = "x86_64")]
fn host_x86_native_features() -> Vec<&'static str> {
    let mut out = Vec::new();
    macro_rules! detect {
        ($($feature:tt),*) => {
            $(if std::is_x86_feature_detected!($feature) {
                out.push($feature);
            })*
        };
    }
    detect!(
        "sse3", "ssse3", "sse4.1", "sse4.2", "popcnt", "pclmulqdq", "aes", "sha", "bmi1", "bmi2", "lzcnt", "avx", "avx2",
        "avx512f", "avx512bw", "avx512dq", "avx512vl", "avx512ifma", "fma", "f16c", "cmpxchg16b", "movbe", "xsave",
        "xsaveopt", "xsavec", "xsaves", "avx512vpopcntdq", "avxvnni"
    );
    // `std_detect` has no `lahfsahf`: LAHF/SAHF in 64-bit mode is CPUID
    // 0x8000_0001 ECX bit 0.
    #[allow(unused_unsafe)] // `__cpuid` is safe on newer toolchains.
    let lahfsahf = unsafe {
        use std::arch::x86_64::__cpuid;
        __cpuid(0x8000_0000).eax >= 0x8000_0001 && __cpuid(0x8000_0001).ecx & 1 != 0
    };
    if lahfsahf {
        out.push("lahfsahf");
    }
    out
}

#[cfg(not(target_arch = "x86_64"))]
fn host_x86_native_features() -> Vec<&'static str> {
    Vec::new()
}

/// The x86-64 target features Forge can report in `cfg(target_feature)`, in
/// the order it lists them: the baseline, then the extensions whose
/// intrinsics Forge lowers natively (`codegen_x86_intrinsic_call`) or that
/// have none to lower (`cmpxchg16b`'s is a 128-bit atomic; `lahfsahf` and
/// `movbe` only gate instructions in inline assembly).
///
/// The baseline AVX-512 features (`avx512f`, `avx512bw`, `avx512dq`,
/// `avx512vl`, `avx512ifma`) match the runtime-exposed AVX-512 group: their
/// common intrinsics are lowered natively or via exact models, and any
/// remaining unimplemented intrinsic in those families fails compilation
/// with a `rustc_codegen_forge` diagnostic so `forge` falls back to LLVM
/// when permitted (and errors cleanly under `--no-llvm-fallback` /
/// `FORGE_NO_LLVM_FALLBACK=1`). VPOPCNTDQ is available at compile time
/// for packed dword/qword `simd_ctpop`. Other AVX-512 sub-features (CD, VBMI,
/// VBMI2, BITALG, FP16, VP2INTERSECT) as well as VAES, VPCLMULQDQ, GFNI and
/// the rest stay out of `cfg`, though enabling one of them still enables
/// the features it implies (`avx512f` implies `avx2`, `fma` and `f16c`).
/// An explicit `+avx512bf16` enables compile-time BF16, including inlining
/// stdarch's BF16 dot wrapper; runtime BF16 detection remains masked.
const X86_CFG_FEATURES: [&str; 34] = [
    "x87", "fxsr", "sse", "sse2", "sse3", "ssse3", "sse4.1", "sse4.2", "popcnt", "pclmulqdq", "aes", "sha", "bmi1",
    "bmi2", "lzcnt", "avx", "avx2", "avx512bf16", "avx512bw", "avx512dq", "avx512f", "avx512ifma", "avx512vl",
    "avx512vpopcntdq", "fma", "f16c",
    "cmpxchg16b", "lahfsahf", "movbe", "xsave", "xsaveopt", "xsavec", "xsaves", "avxvnni",
];

/// The features of `-Ctarget-cpu=<cpu>` as LLVM defines the CPU, limited to
/// [`X86_CFG_FEATURES`] and given as its x86-64 level and the rest; the
/// features each one implies come with it. Every CPU has the baseline.
fn x86_cpu_features(cpu: &str) -> [&'static [&'static str]; 2] {
    const V2: &[&str] = &["cmpxchg16b", "lahfsahf", "popcnt", "sse4.2"];
    const V3: &[&str] = &[
        "cmpxchg16b", "lahfsahf", "popcnt", "sse4.2", "avx2", "bmi1", "bmi2", "f16c", "fma", "lzcnt", "movbe", "xsave",
    ];
    match cpu {
        "x86-64-v2" | "nehalem" => [V2, &[]],
        "westmere" => [V2, &["pclmulqdq"]],
        "silvermont" => [V2, &["movbe", "pclmulqdq"]],
        "goldmont" | "goldmont-plus" | "tremont" => {
            [V2, &["aes", "movbe", "pclmulqdq", "sha", "xsave", "xsavec", "xsaveopt", "xsaves"]]
        }
        "sandybridge" | "corei7-avx" => [V2, &["avx", "pclmulqdq", "xsave", "xsaveopt"]],
        "ivybridge" | "core-avx-i" => [V2, &["avx", "f16c", "pclmulqdq", "xsave", "xsaveopt"]],
        "bdver1" => [V2, &["aes", "avx", "lzcnt", "pclmulqdq", "xsave"]],
        "bdver2" => [V2, &["aes", "bmi1", "f16c", "fma", "lzcnt", "pclmulqdq", "xsave"]],
        "bdver3" => [V2, &["aes", "bmi1", "f16c", "fma", "lzcnt", "pclmulqdq", "xsave", "xsaveopt"]],
        "btver2" => [V2, &["aes", "avx", "bmi1", "f16c", "lzcnt", "movbe", "pclmulqdq", "xsave", "xsaveopt"]],
        "x86-64-v3" => [V3, &[]],
        "x86-64-v4" => [V3, &["avx512bw", "avx512dq", "avx512f", "avx512vl"]],
        "haswell" | "core-avx2" | "broadwell" => [V3, &["pclmulqdq", "xsaveopt"]],
        "bdver4" => [V3, &["aes", "pclmulqdq", "xsaveopt"]],
        "skylake" => [V3, &["aes", "pclmulqdq", "xsavec", "xsaveopt", "xsaves"]],
        "skylake-avx512" | "skx" | "cascadelake" | "cooperlake" => {
            [V3, &["aes", "pclmulqdq", "xsavec", "xsaveopt", "xsaves", "avx512f", "avx512bw", "avx512dq", "avx512vl"]]
        }
        "cannonlake" => {
            [V3, &[
                "aes", "pclmulqdq", "sha", "xsavec", "xsaveopt", "xsaves", "avx512f", "avx512bw", "avx512dq",
                "avx512vl", "avx512ifma",
            ]]
        }
        "icelake-client"
        | "icelake-server"
        | "tigerlake"
        | "rocketlake"
        | "sapphirerapids"
        | "emeraldrapids"
        | "graniterapids"
        | "graniterapids-d"
        | "znver4"
        | "znver5" => {
            [V3, &[
                "aes", "pclmulqdq", "sha", "xsavec", "xsaveopt", "xsaves", "avx512f", "avx512bw", "avx512dq",
                "avx512vl", "avx512ifma", "avx512vpopcntdq",
            ]]
        }
        "alderlake"
        | "raptorlake"
        | "meteorlake"
        | "arrowlake"
        | "arrowlake-s"
        | "lunarlake"
        | "pantherlake"
        | "gracemont"
        | "sierraforest"
        | "grandridge"
        | "clearwaterforest"
        | "znver1"
        | "znver2"
        | "znver3" => [V3, &["aes", "pclmulqdq", "sha", "xsavec", "xsaveopt", "xsaves"]],
        _ => [&[], &[]],
    }
}

/// `feature` and every feature it implies, transitively, by `implied` (the
/// features a Rust target feature implies directly, as rustc lists them).
fn implied_closure<'a>(feature: &'a str, implied: &dyn Fn(&str) -> &'static [&'static str]) -> Vec<&'a str> {
    let mut out = vec![feature];
    let mut next = 0;
    while let Some(&f) = out.get(next) {
        for &g in implied(f) {
            if !out.contains(&g) {
                out.push(g);
            }
        }
        next += 1;
    }
    out
}

/// Computes `TargetConfig::internal_target_features` for x86-64 from
/// `-Ctarget-cpu` and `-Ctarget-feature` as rustc computes it for LLVM: the
/// CPU's features, then each `+feature` with every feature it implies and
/// each `-feature` with every feature that implies it, in order. Only
/// [`X86_CFG_FEATURES`] are reported. `implied` gives the features a Rust
/// target feature implies directly (`Target::rust_target_features`).
fn x86_target_config_features(
    cpu: &str,
    target_feature: &str,
    host_native: &[&str],
    implied: &dyn Fn(&str) -> &'static [&'static str],
) -> Vec<&'static str> {
    let mut on = [false; X86_CFG_FEATURES.len()];
    // `+feature` turns on what it implies (itself included), `-feature`
    // turns off what implies it.
    let mut set = |feature: &str, enable: bool| {
        let implied_by_feature = implied_closure(feature, implied);
        for (on, cfg) in on.iter_mut().zip(X86_CFG_FEATURES) {
            let hit = if enable {
                implied_by_feature.contains(&cfg)
            } else {
                implied_closure(cfg, implied).contains(&feature)
            };
            if hit {
                *on = enable;
            }
        }
    };
    let cpu_features = match cpu {
        "native" => [host_native, &[][..]],
        cpu => x86_cpu_features(cpu),
    };
    for feature in ["x87", "fxsr", "sse2"].into_iter().chain(cpu_features.into_iter().flatten().copied()) {
        set(feature, true);
    }
    for token in target_feature.split(',') {
        let token = token.trim();
        if let Some(name) = token.strip_prefix('+') {
            set(name, true);
        } else if let Some(name) = token.strip_prefix('-') {
            set(name, false);
        }
    }
    X86_CFG_FEATURES.into_iter().zip(on).filter_map(|(feature, on)| on.then_some(feature)).collect()
}

#[cfg(target_arch = "aarch64")]
fn host_aarch64_native_features() -> Vec<&'static str> {
    let mut out = Vec::new();
    // Every Apple Silicon Mac is at least an M1; seed with its baseline (which
    // also covers features without `is_aarch64_feature_detected!` probes such
    // as `flagm2`, `lor`, `pan`, `pmuv3`, `ras`, and `vh`), then add any newer
    // features detected at run time (`bti` on M2+).
    #[cfg(target_os = "macos")]
    {
        for group in aarch64_cpu_features("apple-m1") {
            out.extend_from_slice(group);
        }
    }
    macro_rules! detect {
        ($($feature:tt),*) => {
            $(if std::arch::is_aarch64_feature_detected!($feature) && !out.contains(&$feature) {
                out.push($feature);
            })*
        };
    }
    detect!(
        "neon", "aes", "bti", "crc", "dit", "dotprod", "dpb", "dpb2", "flagm", "fp16", "jsconv", "lse", "lse2",
        "paca", "pacg", "rcpc", "rcpc2", "rdm", "sb", "sha2", "sha3", "ssbs"
    );
    out
}

#[cfg(not(target_arch = "aarch64"))]
fn host_aarch64_native_features() -> Vec<&'static str> {
    Vec::new()
}

/// The AArch64 target features Forge can report in `cfg(target_feature)`
/// (plus rustc's internal ABI feature `fp-armv8`, required to match prebuilt
/// `std` without ABI mismatch warnings): baseline `neon`, extensions whose
/// `core::arch::aarch64` intrinsics Forge lowers (`aes`, `crc`, `fp16`,
/// `jsconv`, `rdm`, `sha2`, `sha3`), and atomics / memory-model /
/// inline-asm-only extensions that have no `core::arch` intrinsics to lower
/// (`bti`, `dit`, `dpb`, `dpb2`, `flagm`, `flagm2`, `lor`, `lse`, `lse2`,
/// `paca`, `pacg`, `pan`, `pmuv3`, `ras`, `rcpc`, `rcpc2`, `sb`, `ssbs`,
/// `vh`).
///
/// Extensions whose `core::arch` intrinsics Forge does not lower (`dotprod`,
/// `fcma`, `fhm`, `frintts`, `bf16`, `i8mm`, `sve`, `sve2`, `sme`, `sme2`,
/// `sm4`, `rand`, `mte`, `rcpc3`, etc.) and architecture meta-features
/// (`v8.1a`..`v9a`) stay out, though enabling one still turns on every feature
/// in this table that it implies (for example, `+fhm` implies `fp16` and
/// `+v8.3a` implies `crc`, `jsconv`, `lse`, `rcpc`, `rdm`, ...).
const AARCH64_CFG_FEATURES: [&str; 28] = [
    "neon", "fp-armv8", "aes", "bti", "crc", "dit", "dpb", "dpb2", "flagm", "flagm2", "fp16", "jsconv", "lor", "lse",
    "lse2", "paca", "pacg", "pan", "pmuv3", "ras", "rcpc", "rcpc2", "rdm", "sb", "sha2", "sha3", "ssbs", "vh",
];

/// AArch64 features consumed by `forge-aarch64` / `forge-opt` instruction
/// selection that are propagated session-wide on non-Apple-Silicon targets
/// (where `Aarch64Isa` defaults to an Armv8.0 baseline).
const AARCH64_CODEGEN_FEATURES: [&str; 4] = ["crc", "dotprod", "fp16", "lse"];

/// The features of `-Ctarget-cpu=<cpu>` as LLVM defines the CPU, limited to
/// [`AARCH64_CFG_FEATURES`] plus [`AARCH64_CODEGEN_FEATURES`] (notably
/// `dotprod`, which stays out of `cfg(target_feature)` via
/// [`aarch64_target_config_features`]) and given as a base tier and the rest;
/// the features each one implies come with it. Every CPU starts with `neon`
/// unless the target spec or `-Ctarget-feature` turns it off.
fn aarch64_cpu_features(cpu: &str) -> [&'static [&'static str]; 2] {
    const V8_2: &[&str] = &["crc", "dpb", "fp16", "lor", "lse", "pan", "pmuv3", "ras", "rdm", "vh"];
    const V8_3: &[&str] = &["crc", "dpb", "fp16", "jsconv", "lor", "lse", "paca", "pacg", "pan", "pmuv3", "ras", "rcpc", "rdm", "vh"];
    const V8_4: &[&str] = &[
        "crc", "dit", "dotprod", "dpb", "flagm", "fp16", "jsconv", "lor", "lse", "lse2", "paca", "pacg", "pan",
        "pmuv3", "ras", "rcpc", "rcpc2", "rdm", "vh",
    ];
    const V8_5: &[&str] = &[
        "bti", "crc", "dit", "dotprod", "dpb", "dpb2", "flagm", "flagm2", "fp16", "jsconv", "lor", "lse", "lse2",
        "paca", "pacg", "pan", "pmuv3", "ras", "rcpc", "rcpc2", "rdm", "sb", "ssbs", "vh",
    ];
    match cpu {
        "apple-a7" | "apple-a8" | "apple-a9" | "cyclone" => [&["aes", "pmuv3", "sha2"], &[]],
        "apple-a10" => [&["aes", "crc", "lor", "pan", "pmuv3", "rdm", "sha2", "vh"], &[]],
        "apple-a11" | "a64fx" => [V8_2, &["aes", "sha2"]],
        "apple-a12" => [V8_3, &["aes", "sha2"]],
        "apple-a13" => [V8_4, &["aes", "sha3"]],
        "apple-a14" | "apple-m1" => [V8_4, &["aes", "dpb2", "flagm2", "sb", "sha3", "ssbs"]],
        "apple-a15"
        | "apple-a16"
        | "apple-a17"
        | "apple-m2"
        | "apple-m3"
        | "apple-m4"
        | "apple-m5"
        | "ampere1"
        | "ampere1a"
        | "ampere1b"
        | "oryon-1" => [V8_5, &["aes", "sha3"]],
        "cortex-a34" | "cortex-a35" | "cortex-a53" | "cortex-a57" | "cortex-a72" | "cortex-a73" => {
            [&["aes", "crc", "pmuv3", "sha2"], &[]]
        }
        "cortex-a55" | "cortex-a75" => [V8_2, &["aes", "dotprod", "rcpc", "sha2"]],
        "cortex-a65"
        | "cortex-a76"
        | "cortex-a77"
        | "cortex-a78"
        | "cortex-x1"
        | "neoverse-e1"
        | "neoverse-n1" => [V8_2, &["aes", "dotprod", "rcpc", "sha2", "ssbs"]],
        "cortex-a78c" => [V8_2, &["aes", "dotprod", "flagm", "paca", "pacg", "rcpc", "sha2", "ssbs"]],
        "cortex-a510"
        | "cortex-a520"
        | "cortex-a710"
        | "cortex-a715"
        | "cortex-a720"
        | "cortex-a725"
        | "cortex-x2"
        | "cortex-x3"
        | "cortex-x4"
        | "cortex-x925"
        | "neoverse-n2"
        | "neoverse-n3"
        | "neoverse-v2"
        | "neoverse-v3" => [V8_5, &[]],
        "neoverse-v1" => [V8_4, &["aes", "dpb2", "sha3", "ssbs"]],
        _ => [&[], &[]],
    }
}

/// Resolves which features in `table` are enabled for AArch64 from
/// `-Ctarget-cpu`, `Target::features`, and `-Ctarget-feature`: `neon` plus the
/// CPU's features, then each `+feature` with every feature it implies and each
/// `-feature` with every feature that implies it, in order (target spec
/// features first, then CLI flags).
fn resolve_aarch64_features<const N: usize>(
    table: [&'static str; N],
    cpu: &str,
    target_features: &str,
    cli_features: &str,
    host_native: &[&str],
    implied: &dyn Fn(&str) -> &'static [&'static str],
) -> [bool; N] {
    let mut on = [false; N];
    let mut set = |feature: &str, enable: bool| {
        let implied_by_feature = implied_closure(feature, implied);
        for (on, cfg) in on.iter_mut().zip(table) {
            let hit = if enable {
                implied_by_feature.contains(&cfg)
            } else {
                implied_closure(cfg, implied).contains(&feature)
            };
            if hit {
                *on = enable;
            }
        }
    };
    let cpu_features = match cpu {
        "native" => [host_native, &[][..]],
        cpu => aarch64_cpu_features(cpu),
    };
    for feature in std::iter::once("neon").chain(cpu_features.into_iter().flatten().copied()) {
        set(feature, true);
    }
    for token in target_features.split(',').chain(cli_features.split(',')) {
        let token = token.trim();
        if let Some(name) = token.strip_prefix('+') {
            set(name, true);
        } else if let Some(name) = token.strip_prefix('-') {
            set(name, false);
        }
    }
    on
}

/// Computes `TargetConfig::internal_target_features` for AArch64 from
/// `-Ctarget-cpu`, `Target::features`, and `-Ctarget-feature` as rustc
/// computes it for LLVM: `neon` plus the CPU's features, then each `+feature`
/// with every feature it implies and each `-feature` with every feature that
/// implies it, in order (target spec features first, then CLI flags). Only
/// [`AARCH64_CFG_FEATURES`] are reported.
fn aarch64_target_config_features(
    cpu: &str,
    target_features: &str,
    cli_features: &str,
    host_native: &[&str],
    implied: &dyn Fn(&str) -> &'static [&'static str],
) -> Vec<&'static str> {
    let mut on = resolve_aarch64_features(AARCH64_CFG_FEATURES, cpu, target_features, cli_features, host_native, implied);
    // rustc checks `fp-armv8` in `internal_target_features` for ABI
    // compatibility against prebuilt `std` on hard-float AArch64 targets
    // (it is an internal ABI feature and is not printed by `--print cfg`).
    // Keep it enabled whenever `neon` is enabled (and not explicitly turned
    // off by `-fp-armv8`).
    let fp_armv8_disabled = target_features
        .split(',')
        .chain(cli_features.split(','))
        .map(str::trim)
        .filter_map(|t| match t {
            "+fp-armv8" => Some(false),
            "-fp-armv8" => Some(true),
            _ => None,
        })
        .next_back()
        .unwrap_or(false);
    let neon_idx = AARCH64_CFG_FEATURES.iter().position(|&f| f == "neon").expect("neon in AARCH64_CFG_FEATURES");
    let fp_armv8_idx = AARCH64_CFG_FEATURES.iter().position(|&f| f == "fp-armv8").expect("fp-armv8 in AARCH64_CFG_FEATURES");
    on[fp_armv8_idx] = on[neon_idx] && !fp_armv8_disabled;
    AARCH64_CFG_FEATURES.into_iter().zip(on).filter_map(|(feature, on)| on.then_some(feature)).collect()
}

/// Whether `target` is guaranteed to run on Apple Silicon hardware (matching
/// `Aarch64Isa`'s `apple_silicon` baseline: macOS, Catalyst, simulators, and
/// visionOS, excluding Armv8.0 iOS/tvOS/watchOS device targets).
pub(crate) fn is_apple_silicon_target(target: &rustc_target::spec::Target) -> bool {
    use rustc_target::spec::Os;
    target.arch == Arch::AArch64
        && target.is_like_darwin
        && (matches!(target.os, Os::MacOs | Os::VisionOs)
            || target.llvm_target.ends_with("-simulator")
            || target.llvm_target.ends_with("-sim")
            || target.llvm_target.ends_with("-macabi"))
}

/// Resolves the subset of [`AARCH64_CODEGEN_FEATURES`] (`crc`, `dotprod`,
/// `fp16`, `lse`) enabled for the given AArch64 CPU and target feature flags.
fn aarch64_codegen_features(
    cpu: &str,
    target_features: &str,
    cli_features: &str,
    host_native: &[&str],
    implied: &dyn Fn(&str) -> &'static [&'static str],
) -> Vec<&'static str> {
    let on = resolve_aarch64_features(AARCH64_CODEGEN_FEATURES, cpu, target_features, cli_features, host_native, implied);
    AARCH64_CODEGEN_FEATURES.into_iter().zip(on).filter_map(|(feature, on)| on.then_some(feature)).collect()
}

/// Session-wide AArch64 codegen features (`crc`, `dotprod`, `fp16`, `lse`) to
/// stamp onto function declarations on non-Apple-Silicon targets (Apple Silicon
/// targets already enable all four in `Aarch64Isa`'s baseline).
pub(crate) fn aarch64_session_codegen_features(sess: &Session) -> Vec<&'static str> {
    if sess.target.arch != Arch::AArch64 || is_apple_silicon_target(&sess.target) {
        return Vec::new();
    }
    let cpu = sess.opts.cg.target_cpu.as_deref().unwrap_or(sess.target.cpu.as_ref());
    let host_native = if cpu == "native" {
        host_aarch64_native_features()
    } else {
        Vec::new()
    };
    let rust_features = sess.target.rust_target_features();
    let implied = |feature: &str| {
        rust_features.iter().find(|&&(name, ..)| name == feature).map_or(&[][..], |&(_, _, implied)| implied)
    };
    aarch64_codegen_features(cpu, &sess.target.features, &sess.opts.cg.target_feature, &host_native, &implied)
}

/// The default AArch64 features of `target` before `-Ctarget-cpu` and
/// `-Ctarget-feature` overrides (what the system assembler starts with).
pub(crate) fn aarch64_default_target_features(target: &rustc_target::spec::Target) -> Vec<&'static str> {
    let rust_features = target.rust_target_features();
    let implied = |feature: &str| {
        rust_features.iter().find(|&&(name, ..)| name == feature).map_or(&[][..], |&(_, _, implied)| implied)
    };
    aarch64_target_config_features(target.cpu.as_ref(), &target.features, "", &[], &implied)
}

/// The WebAssembly 2.0 features rustc knows by name (`cfg(target_feature)`)
/// that Forge's wasm32 code always uses.
const WASM_CFG_FEATURES: [&str; 6] = ["bulk-memory", "multivalue", "mutable-globals", "nontrapping-fptoint", "reference-types", "sign-ext"];

/// Those of [`WASM_CFG_FEATURES`] that `-Ctarget-cpu=<cpu>`, the target's
/// own features and `-Ctarget-feature` leave on: all of them in a build
/// Forge compiles. `init` refuses any other ([`wasm1_error`]), and
/// `cfg(target_feature)` must not claim a feature the flags turned off
/// wherever rustc asks before that error stops it.
fn wasm_cfg_features(cpu: &str, target_features: &str, cli_features: &str) -> Vec<&'static str> {
    let resolved = backend::wasm_features::resolve(cpu, [target_features, cli_features]);
    WASM_CFG_FEATURES.into_iter().filter(|feature| resolved.has(feature)).collect()
}

/// The error for a wasm32 build that asks for less than WebAssembly 2.0:
/// a CPU without every target feature Forge's code always uses (`mvp`,
/// `lime1`, a name LLVM does not know), or one of them turned off
/// (`forge_wasm::features`), the last mention of each winning as with
/// LLVM. Forge has no WebAssembly 1.0 (MVP) code generation, and compiling
/// such a build anyway would give a module its engine rejects.
///
/// `cli_cpu` is `-Ctarget-cpu`, which replaces `target_cpu`, the target's
/// own (`mvp` for `wasm32v1-none`): the error only names the flag when the
/// user passed it.
fn wasm1_error(cli_cpu: Option<&str>, target_cpu: &str, target_features: &str, cli_features: &str) -> Option<String> {
    let cpu = cli_cpu.unwrap_or(target_cpu);
    let missing = backend::wasm_features::resolve(cpu, [target_features, cli_features]).missing()?;
    let asked = if backend::wasm_features::resolve(cpu, []).has(missing) {
        format!("-Ctarget-feature=-{missing}")
    } else if cli_cpu.is_some() {
        format!("-Ctarget-cpu={cpu}")
    } else {
        format!("target cpu {cpu}")
    };
    Some(format!(
        "rustc_codegen_forge: wasm32 without `{missing}` ({asked}) requires LLVM; Forge targets WebAssembly 2.0 and does not support WebAssembly 1.0 (MVP)"
    ))
}

/// Whether wasm32 code may use SIMD128: `-Ctarget-feature=+simd128` (or
/// `+relaxed-simd`, or `-Ctarget-cpu=bleeding-edge`), the last of
/// `+simd128`/`-simd128` winning, as with LLVM. Off by default, like the
/// wasm32 targets' base features. `FORGE_WASM_SIMD=1`/`0` overrides it.
pub(crate) fn wasm_simd_enabled(sess: &InitSession) -> bool {
    if let Some(v) = std::env::var_os("FORGE_WASM_SIMD") {
        return !v.is_empty() && v != "0";
    }
    let cpu = sess.opts.cg.target_cpu.as_deref().unwrap_or(sess.target.cpu.as_ref());
    let mut on = cpu == "bleeding-edge";
    for f in sess.target.features.split(',').chain(sess.opts.cg.target_feature.split(',')) {
        match f.trim() {
            "+simd128" | "+relaxed-simd" => on = true,
            "-simd128" => on = false,
            _ => {}
        }
    }
    on
}

/// Whether wasm32 code may share its memory with other threads: the
/// `atomics` feature, from the target (`wasm32-wasip1-threads`),
/// `-Ctarget-feature=+atomics` or `-Ctarget-cpu=bleeding-edge`, the last of
/// `+atomics`/`-atomics` winning, as with LLVM. Atomic operations are then
/// the threads proposal's and thread-locals are per thread.
pub(crate) fn wasm_atomics_enabled(sess: &InitSession) -> bool {
    let cpu = sess.opts.cg.target_cpu.as_deref().unwrap_or(sess.target.cpu.as_ref());
    wasm_atomics_feature(cpu, sess.target.features.split(',').chain(sess.opts.cg.target_feature.split(',')))
}

/// [`wasm_atomics_enabled`] of a CPU and the features in order: the
/// target's, then the command line's.
fn wasm_atomics_feature<'a>(cpu: &str, features: impl Iterator<Item = &'a str>) -> bool {
    let mut on = cpu == "bleeding-edge";
    for f in features {
        match f.trim() {
            "+atomics" => on = true,
            "-atomics" => on = false,
            _ => {}
        }
    }
    on
}

#[cfg(test)]
#[test]
fn wasm_atomics_follow_the_cpu_and_the_last_feature() {
    let on = |cpu: &str, features: &str| wasm_atomics_feature(cpu, features.split(','));
    assert!(!on("generic", ""));
    assert!(!on("generic", "+simd128,+bulk-memory"));
    assert!(!on("mvp", ""));
    assert!(!on("lime1", ""));
    assert!(on("generic", "+atomics"));
    assert!(on("generic", "+bulk-memory, +atomics ,+mutable-globals"));
    assert!(on("bleeding-edge", ""));
    assert!(!on("bleeding-edge", "-atomics"));
    // The target's features come first: the command line overrides them
    // (`wasm32-wasip1-threads` has `+atomics`).
    assert!(!on("generic", "+atomics,+bulk-memory,-atomics"));
    assert!(on("generic", "-atomics,+atomics"));
    // Only the feature itself.
    assert!(!on("generic", "+atomics-extra,atomics,+shared-mem"));
}

/// Whether wasm32 code may use `return_call` / `return_call_indirect`:
/// `-Ctarget-feature=+tail-call` or `-Ctarget-cpu=bleeding-edge`, the last
/// of `+tail-call`/`-tail-call` winning, as with LLVM. Off by default, like
/// the wasm32 targets' base features.
pub(crate) fn wasm_tail_call_enabled(sess: &InitSession) -> bool {
    let cpu = sess.opts.cg.target_cpu.as_deref().unwrap_or(sess.target.cpu.as_ref());
    wasm_feature_enabled(cpu, sess.target.features.split(',').chain(sess.opts.cg.target_feature.split(',')), "tail-call")
}

/// Whether wasm32 code may use WebAssembly exception handling: the
/// `exception-handling` feature. `-Ctarget-cpu=bleeding-edge` enables it,
/// and so does a panic strategy that unwinds (rustc implies the feature
/// there, as unwinding has no other implementation on wasm32); the last of
/// `+exception-handling`/`-exception-handling` wins, as with LLVM. Landing
/// pads are then `try_table`s.
pub(crate) fn wasm_exception_handling_enabled(sess: &InitSession) -> bool {
    let cpu = sess.opts.cg.target_cpu.as_deref().unwrap_or(sess.target.cpu.as_ref());
    let unwinds = sess.opts.cg.panic.unwrap_or(sess.target.panic_strategy).unwinds();
    wasm_exception_handling_feature(cpu, unwinds, sess.target.features.split(',').chain(sess.opts.cg.target_feature.split(',')))
}

/// [`wasm_exception_handling_enabled`] of a CPU, whether panics unwind, and
/// the feature flags in order: the target's, then the command line's.
fn wasm_exception_handling_feature<'a>(cpu: &str, unwinds: bool, flags: impl Iterator<Item = &'a str> + Clone) -> bool {
    // The flags decide alone when one of them names the feature.
    let off = wasm_feature_enabled("generic", flags.clone(), "exception-handling");
    let on = wasm_feature_enabled("bleeding-edge", flags, "exception-handling");
    if on == off { on } else { unwinds || cpu == "bleeding-edge" }
}

#[cfg(test)]
#[test]
fn wasm_exception_handling_follows_the_cpu_the_panic_strategy_and_the_last_flag() {
    let on = |cpu: &str, unwinds: bool, flags: &str| wasm_exception_handling_feature(cpu, unwinds, "".split(',').chain(flags.split(',')));
    for cpu in ["generic", "mvp", "lime1"] {
        // Off unless asked for, or needed to unwind.
        assert!(!on(cpu, false, ""));
        assert!(on(cpu, true, ""));
        assert!(on(cpu, false, "+exception-handling"));
        assert!(on(cpu, false, "+simd128, +exception-handling ,-atomics"));
        // The last flag wins, over the panic strategy too.
        assert!(!on(cpu, false, "+exception-handling,-exception-handling"));
        assert!(on(cpu, false, "-exception-handling,+exception-handling"));
        assert!(!on(cpu, true, "-exception-handling"));
        assert!(!on(cpu, true, "+exception-handling,-exception-handling"));
        // Other features do not decide it.
        assert!(!on(cpu, false, "+tail-call,+exception-handling-x,+xexception-handling"));
    }
    assert!(on("bleeding-edge", false, ""));
    assert!(on("bleeding-edge", true, ""));
    assert!(!on("bleeding-edge", false, "-exception-handling"));
    assert!(!on("bleeding-edge", true, "-exception-handling"));
    assert!(on("bleeding-edge", false, "-exception-handling,+exception-handling"));
}

/// Whether the optional wasm32 feature `name` is on for `-Ctarget-cpu=cpu`
/// and the `+feature`/`-feature` flags `flags` (the target's, then the
/// command line's): `bleeding-edge` enables it, the last flag that names it
/// wins.
fn wasm_feature_enabled<'a>(cpu: &str, flags: impl Iterator<Item = &'a str>, name: &str) -> bool {
    let mut on = cpu == "bleeding-edge";
    for flag in flags {
        match flag.trim().split_at_checked(1) {
            Some(("+", f)) if f == name => on = true,
            Some(("-", f)) if f == name => on = false,
            _ => {}
        }
    }
    on
}

#[cfg(test)]
#[test]
fn wasm_tail_call_follows_the_target_cpu_and_the_last_feature_flag() {
    let on = |cpu: &str, flags: &str| wasm_feature_enabled(cpu, "".split(',').chain(flags.split(',')), "tail-call");
    // Off unless asked for: the wasm32 targets' `generic` and `mvp`/`lime1`.
    for cpu in ["generic", "mvp", "lime1"] {
        assert!(!on(cpu, ""));
        assert!(on(cpu, "+tail-call"));
        assert!(on(cpu, "+simd128, +tail-call ,-atomics"));
        assert!(!on(cpu, "+tail-call,-tail-call"));
        assert!(on(cpu, "-tail-call,+tail-call"));
        // Other features, and names that only contain it, are not it.
        assert!(!on(cpu, "+simd128,+tail-calls,tail-call,++tail-call"));
    }
    assert!(on("bleeding-edge", ""));
    assert!(on("bleeding-edge", "-atomics"));
    assert!(!on("bleeding-edge", "-tail-call"));
    assert!(on("bleeding-edge", "-tail-call,+tail-call"));
}

/// Whether wasm32 code may use relaxed SIMD (the `0xFD 0x100..=0x113`
/// instructions of `core::arch::wasm32`'s `*_relaxed_*` functions):
/// `-Ctarget-feature=+relaxed-simd` or `-Ctarget-cpu=bleeding-edge`. Never
/// without SIMD128 ([`wasm_simd_enabled`]), which it needs: `FORGE_WASM_SIMD=0`
/// turns it off too.
pub(crate) fn wasm_relaxed_simd_enabled(sess: &InitSession) -> bool {
    let cpu = sess.opts.cg.target_cpu.as_deref().unwrap_or(sess.target.cpu.as_ref());
    wasm_relaxed_simd_requested(cpu, sess.target.features.split(',').chain(sess.opts.cg.target_feature.split(',')))
        && wasm_simd_enabled(sess)
}

/// What `-Ctarget-cpu` and the target features (the target's, then
/// `-Ctarget-feature`'s) say of `relaxed-simd`: on with the `bleeding-edge`
/// CPU, then the last of `+relaxed-simd`, `-relaxed-simd` and `-simd128`
/// (turning SIMD128 off turns off what implies it) wins, as with LLVM.
fn wasm_relaxed_simd_requested<'a>(cpu: &str, features: impl Iterator<Item = &'a str>) -> bool {
    let mut on = cpu == "bleeding-edge";
    for f in features {
        match f.trim() {
            "+relaxed-simd" => on = true,
            "-relaxed-simd" | "-simd128" => on = false,
            _ => {}
        }
    }
    on
}

pub(crate) fn env_flag(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| !v.is_empty() && v != "0")
}

/// Validates that `FORGE_PGO_GEN` specifies an output directory (not an explicit
/// `.fprof` file path or an existing non-directory file), preventing silent
/// cross-module/cross-crate overwrites when multiple modules flush at exit.
pub(crate) fn validate_pgo_gen_dir(output_path: &str) -> Result<(), String> {
    let path = std::path::Path::new(output_path);
    if path.extension().is_some_and(|ext| ext.eq_ignore_ascii_case("fprof")) {
        return Err(format!(
            "FORGE_PGO_GEN expects an output directory, not a `.fprof` file path (`{output_path}`); each instrumented module writes its own `.fprof` file into that directory"
        ));
    }
    if let Ok(meta) = std::fs::metadata(path)
        && !meta.is_dir()
    {
        return Err(format!(
            "FORGE_PGO_GEN expects an output directory, but `{output_path}` already exists and is not a directory"
        ));
    }
    Ok(())
}

/// Active native Forge PGO mode for this rustc process, loaded and merged once
/// (cached in a `OnceLock` so `FORGE_PGO_USE` is never re-read per CGU).
pub(crate) fn pgo_mode() -> Result<crate::backend::PgoMode, String> {
    static PGO: std::sync::OnceLock<Result<crate::backend::PgoMode, String>> = std::sync::OnceLock::new();
    PGO.get_or_init(|| {
        let gen_path = std::env::var("FORGE_PGO_GEN").ok().filter(|v| !v.trim().is_empty());
        let use_path = std::env::var("FORGE_PGO_USE").ok().filter(|v| !v.trim().is_empty());
        match (gen_path, use_path) {
            (Some(_), Some(_)) => Err("FORGE_PGO_GEN and FORGE_PGO_USE cannot be set at the same time".to_string()),
            (Some(output_path), None) => {
                validate_pgo_gen_dir(&output_path)?;
                Ok(crate::backend::PgoMode::Gen {
                    output_path,
                    atomic: env_flag("FORGE_PGO_ATOMIC"),
                })
            }
            (None, Some(path)) => {
                let t0 = std::time::Instant::now();
                let profile = crate::backend::ir::pgo::PgoProfile::load(std::path::Path::new(&path))?;
                if forge_ir::time::enabled() {
                    forge_ir::time::print(format_args!(
                        "pgo: loaded {} fns from {} file(s) ({} ignored) at `{}` in {:?}",
                        profile.len(),
                        profile.files_loaded(),
                        profile.files_ignored(),
                        path.escape_debug(),
                        t0.elapsed()
                    ));
                }
                Ok(crate::backend::PgoMode::Use(std::sync::Arc::new(profile)))
            }
            (None, None) => Ok(crate::backend::PgoMode::Off),
        }
    })
    .clone()
}

#[allow(dead_code)]
pub(crate) fn sym_name(s: Symbol) -> String {
    s.as_str().to_string()
}

/// Canonicalizes a `rustc` symbol name for Forge IR.
///
/// Rust/LLVM marks verbatim object symbol names (notably `bindgen`'s
/// `#[link_name = "\u{1}__ZN..."]` on Mach-O, `"\u{1}_ZN..."` on ELF, and
/// `"\u{1}?..."` on Windows MSVC) with a leading `\x01` byte so the target's
/// leading-underscore prefix is not applied.
///
/// * On targets without a leading underscore (ELF, 64-bit COFF, Wasm), `\x01`
///   is stripped directly so `\x01foo` and `foo` unify to one IR symbol.
/// * On Mach-O (which prepends `_` to normal symbols), `\x01_foo` unifies with
///   normal symbol `foo` (both emit `_foo`), while `\x01foo` without a leading
///   underscore keeps its `\x01` marker so `forge-object` emits `foo` verbatim.
pub(crate) fn canonical_symbol_name_for_target(name: &str, darwin: bool) -> &str {
    let Some(raw) = name.strip_prefix('\x01') else {
        return name;
    };
    if darwin {
        raw.strip_prefix('_').unwrap_or(name)
    } else {
        raw
    }
}

pub(crate) fn canonical_symbol_name<'a>(tcx: TyCtxt<'_>, name: &'a str) -> &'a str {
    canonical_symbol_name_for_target(name, tcx.sess.target.is_like_darwin)
}

/// Canonical Forge IR symbol name of a monomorphized instance.
#[inline]
pub(crate) fn instance_symbol_name<'tcx>(tcx: TyCtxt<'tcx>, instance: rustc_middle::ty::Instance<'tcx>) -> &'tcx str {
    canonical_symbol_name(tcx, tcx.symbol_name(instance).name)
}

/// Assembler spelling of a canonical Forge IR symbol name.
#[inline]
pub(crate) fn asm_symbol_name(name: &str, darwin: bool) -> String {
    if let Some(raw) = name.strip_prefix('\x01') {
        raw.to_string()
    } else if darwin {
        format!("_{name}")
    } else {
        name.to_string()
    }
}

type PartitionFn = for<'tcx> fn(TyCtxt<'tcx>, ()) -> rustc_middle::mono::MonoItemPartitions<'tcx>;

/// rustc's `collect_and_partition_mono_items`.
static DEFAULT_PARTITION: std::sync::OnceLock<PartitionFn> = std::sync::OnceLock::new();

/// `'static` key identifying a `MonoItem<'tcx>` inside a collapsed partition so
/// `driver::lower_ahead` can reconstruct the original per-CGU slices for
/// parallel MIR -> Forge IR lowering without storing `'tcx` references.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum MonoItemKey {
    Fn(Symbol),
    Static(rustc_hir::def_id::DefId),
    GlobalAsm(rustc_hir::ItemId),
}

pub(crate) struct CollapsedCgu {
    pub(crate) name: Symbol,
    pub(crate) is_primary: bool,
    pub(crate) size_estimate: usize,
    pub(crate) items: Vec<(MonoItemKey, rustc_middle::mono::MonoItemData)>,
}

pub(crate) struct CollapsedPartition {
    pub(crate) merged_name: Symbol,
    pub(crate) cgus: Vec<CollapsedCgu>,
}

static COLLAPSED_PARTITION: std::sync::Mutex<Option<CollapsedPartition>> = std::sync::Mutex::new(None);

pub(crate) fn mono_item_key<'tcx>(tcx: TyCtxt<'tcx>, item: rustc_middle::mono::MonoItem<'tcx>) -> MonoItemKey {
    match item {
        rustc_middle::mono::MonoItem::Fn(instance) => MonoItemKey::Fn(Symbol::intern(tcx.symbol_name(instance).name)),
        rustc_middle::mono::MonoItem::Static(def_id) => MonoItemKey::Static(def_id),
        rustc_middle::mono::MonoItem::GlobalAsm(item_id) => MonoItemKey::GlobalAsm(item_id),
    }
}

pub(crate) fn take_collapsed_partition(merged_name: Symbol) -> Option<CollapsedPartition> {
    let mut slot = COLLAPSED_PARTITION.lock().unwrap();
    if slot.as_ref().is_some_and(|p| p.merged_name == merged_name) {
        slot.take()
    } else {
        None
    }
}

/// rustc's partitioning, except for a library that writes its module for
/// the whole-program mode (see `lto`) while rustc will not link its CGUs
/// into one (`-C linker-plugin-lto`, or `Lto::No` such as `-C opt-level=0`):
/// its CGUs become one for rustc so the emitted object and sidecar hold the
/// whole crate, while the original multi-CGU slices are preserved in
/// `COLLAPSED_PARTITION` so `driver::lower_ahead` lowers them in parallel and
/// merges the resulting Forge IR modules in memory.
fn partition_mono_items(tcx: TyCtxt<'_>, (): ()) -> rustc_middle::mono::MonoItemPartitions<'_> {
    use rustc_hash::FxHashMap;
    use rustc_middle::mono::{CodegenUnit, MonoItemPartitions};
    *COLLAPSED_PARTITION.lock().unwrap() = None;
    let parts = DEFAULT_PARTITION.get().expect("rustc's partitioning")(tcx, ());
    let sess = tcx.sess;
    if parts.codegen_units.len() <= 1
        || !(sess.opts.cg.linker_plugin_lto.enabled() || sess.lto() == rustc_session::config::Lto::No)
        || !matches!(driver::lto_role(tcx), lto::Role::Write(_))
    {
        return parts;
    }
    let mut one = CodegenUnit::new(parts.codegen_units[0].name());
    for cgu in parts.codegen_units {
        one.items_mut().reserve(cgu.items().len());
        for (&item, &data) in cgu.items() {
            // Merging before lowering would lose which imports belong to
            // each assembly namespace. Keep the native rlib members in
            // this case, as for other libraries without a whole-crate IR.
            if matches!(item, rustc_middle::mono::MonoItem::GlobalAsm(_)) && !sess.target.is_like_wasm {
                return parts;
            }
            one.items_mut().insert(item, data);
        }
    }
    one.compute_size_estimate();
    one.make_primary();
    if driver::frontend_threads(tcx) > 1
        && !env_flag("FORGE_NO_LOWER_AHEAD")
        && !tcx.dep_graph.is_fully_enabled()
        && !sess.opts.unstable_opts.no_codegen
        && sess.opts.output_types.should_codegen()
    {
        let mut seen: FxHashMap<MonoItemKey, rustc_middle::mono::MonoItem<'_>> =
            FxHashMap::with_capacity_and_hasher(one.items().len(), Default::default());
        let mut unique = true;
        for &item in one.items().keys() {
            let key = mono_item_key(tcx, item);
            if let Some(prev) = seen.insert(key, item)
                && prev != item
            {
                unique = false;
                break;
            }
        }
        if unique {
            let mut has_primary = false;
            let mut cgus: Vec<CollapsedCgu> = parts
                .codegen_units
                .iter()
                .map(|cgu| {
                    let is_primary = cgu.is_primary();
                    has_primary |= is_primary;
                    let items = cgu
                        .items_in_deterministic_order(tcx)
                        .into_iter()
                        .map(|(item, data)| (mono_item_key(tcx, item), data))
                        .collect();
                    CollapsedCgu {
                        name: cgu.name(),
                        is_primary,
                        size_estimate: cgu.size_estimate(),
                        items,
                    }
                })
                .collect();
            if !has_primary && let Some(first) = cgus.first_mut() {
                first.is_primary = true;
            }
            *COLLAPSED_PARTITION.lock().unwrap() = Some(CollapsedPartition {
                merged_name: one.name(),
                cgus,
            });
        }
    }
    MonoItemPartitions { codegen_units: tcx.arena.alloc_from_iter([one]), all_mono_items: parts.all_mono_items }
}

#[cfg(all(test, feature = "backend"))]
mod wasm_feature_tests {
    use super::{WASM_CFG_FEATURES, wasm_cfg_features, wasm1_error};

    /// The error of a build for `wasm32-unknown-unknown` or `wasm32-wasip1`
    /// (`generic`, no features of their own) with these flags.
    fn error(cpu: Option<&str>, cli_features: &str) -> Option<String> {
        wasm1_error(cpu, "generic", "", cli_features)
    }

    const TAIL: &str = "requires LLVM; Forge targets WebAssembly 2.0 and does not support WebAssembly 1.0 (MVP)";

    #[test]
    fn webassembly_2_builds_are_accepted() {
        for cpu in [None, Some("generic"), Some("bleeding-edge")] {
            for features in ["", "+simd128", "-simd128", "+simd128,-simd128", "+relaxed-simd,+tail-call", "+bulk-memory,+sign-ext"] {
                assert_eq!(error(cpu, features), None, "{cpu:?} {features}");
                assert_eq!(wasm_cfg_features(cpu.unwrap_or("generic"), "", features), WASM_CFG_FEATURES, "{cpu:?} {features}");
            }
        }
    }

    #[test]
    fn target_cpu_mvp_is_refused() {
        let e = error(Some("mvp"), "").unwrap();
        assert_eq!(
            e,
            "rustc_codegen_forge: wasm32 without `bulk-memory` (-Ctarget-cpu=mvp) requires LLVM; Forge targets WebAssembly 2.0 and does not support WebAssembly 1.0 (MVP)"
        );
        assert!(error(Some("mvp"), "+simd128").is_some());
        assert!(error(Some("mvp"), "+bulk-memory,+sign-ext,+nontrapping-fptoint").is_some());
        // `cfg(target_feature)` says what the flags say, not what Forge emits.
        assert!(wasm_cfg_features("mvp", "", "").is_empty());
        assert_eq!(wasm_cfg_features("mvp", "", "+sign-ext,+bulk-memory"), ["bulk-memory", "sign-ext"]);
        // Every feature back on is WebAssembly 2.0 again.
        let back = "+bulk-memory,+multivalue,+mutable-globals,+nontrapping-fptoint,+reference-types,+sign-ext";
        assert_eq!(error(Some("mvp"), back), None);
        assert_eq!(wasm_cfg_features("mvp", "", back), WASM_CFG_FEATURES);
    }

    /// rustc's `wasm32v1-none` is `mvp` with `+mutable-globals`: the error
    /// does not name a `-Ctarget-cpu` the user never passed.
    #[test]
    fn the_target_cpu_mvp_is_refused_without_naming_a_flag() {
        assert_eq!(
            wasm1_error(None, "mvp", "+mutable-globals", "").unwrap(),
            format!("rustc_codegen_forge: wasm32 without `bulk-memory` (target cpu mvp) {TAIL}")
        );
        assert_eq!(wasm_cfg_features("mvp", "+mutable-globals", ""), ["mutable-globals"]);
        // `-Ctarget-cpu` replaces the target's CPU, and is then the one named.
        assert_eq!(wasm1_error(Some("generic"), "mvp", "+mutable-globals", ""), None);
        assert_eq!(
            wasm1_error(Some("mvp"), "mvp", "+mutable-globals", "").unwrap(),
            format!("rustc_codegen_forge: wasm32 without `bulk-memory` (-Ctarget-cpu=mvp) {TAIL}")
        );
        // A feature the target's CPU has, turned off on the command line.
        assert_eq!(
            wasm1_error(None, "generic", "", "-sign-ext").unwrap(),
            format!("rustc_codegen_forge: wasm32 without `sign-ext` (-Ctarget-feature=-sign-ext) {TAIL}")
        );
    }

    /// `lime1` has `bulk-memory-opt` and `call-indirect-overlong`, not
    /// `bulk-memory` and `reference-types`.
    #[test]
    fn target_cpu_lime1_is_refused() {
        assert_eq!(
            error(Some("lime1"), "").unwrap(),
            format!("rustc_codegen_forge: wasm32 without `bulk-memory` (-Ctarget-cpu=lime1) {TAIL}")
        );
        assert_eq!(
            error(Some("lime1"), "+simd128,+bulk-memory").unwrap(),
            format!("rustc_codegen_forge: wasm32 without `reference-types` (-Ctarget-cpu=lime1) {TAIL}")
        );
        assert_eq!(wasm_cfg_features("lime1", "", ""), ["multivalue", "mutable-globals", "nontrapping-fptoint", "sign-ext"]);
        assert_eq!(error(Some("lime1"), "+bulk-memory,+reference-types"), None);
        assert_eq!(wasm_cfg_features("lime1", "", "+bulk-memory,+reference-types"), WASM_CFG_FEATURES);
        // A feature `lime1` has, turned off: the feature flag is the one named.
        assert_eq!(
            error(Some("lime1"), "+bulk-memory,+reference-types,-sign-ext").unwrap(),
            format!("rustc_codegen_forge: wasm32 without `sign-ext` (-Ctarget-feature=-sign-ext) {TAIL}")
        );
    }

    /// LLVM ignores a CPU name it does not know for WebAssembly and enables
    /// no feature for it.
    #[test]
    fn an_unknown_target_cpu_is_refused() {
        for cpu in ["native", "genric"] {
            assert_eq!(
                error(Some(cpu), "").unwrap(),
                format!("rustc_codegen_forge: wasm32 without `bulk-memory` (-Ctarget-cpu={cpu}) {TAIL}")
            );
            assert!(error(Some(cpu), "+simd128").is_some(), "{cpu}");
            assert!(wasm_cfg_features(cpu, "", "").is_empty(), "{cpu}");
            let back = "+bulk-memory,+multivalue,+mutable-globals,+nontrapping-fptoint,+reference-types,+sign-ext";
            assert_eq!(error(Some(cpu), back), None, "{cpu}");
            assert_eq!(wasm_cfg_features(cpu, "", back), WASM_CFG_FEATURES, "{cpu}");
        }
    }

    #[test]
    fn a_required_feature_turned_off_is_refused() {
        for feature in [
            "bulk-memory",
            "bulk-memory-opt",
            "sign-ext",
            "nontrapping-fptoint",
            "mutable-globals",
            "multivalue",
            "reference-types",
            "call-indirect-overlong",
        ] {
            for cpu in [None, Some("bleeding-edge")] {
                let e = error(cpu, &format!("+simd128,-{feature}")).unwrap_or_else(|| panic!("-{feature} is accepted"));
                assert!(e.contains(&format!("wasm32 without `{feature}` (-Ctarget-feature=-{feature}) requires LLVM")), "{e}");
                assert!(e.ends_with("Forge targets WebAssembly 2.0 and does not support WebAssembly 1.0 (MVP)"), "{e}");
            }
            let cfg = wasm_cfg_features("generic", "", &format!("-{feature}"));
            assert!(!cfg.contains(&feature), "{feature}: {cfg:?}");
        }
        // The flags of the report: both halves of bulk memory.
        assert!(error(None, "-bulk-memory,-bulk-memory-opt").is_some());
        assert_eq!(
            wasm_cfg_features("generic", "", "-bulk-memory,-bulk-memory-opt"),
            ["multivalue", "mutable-globals", "nontrapping-fptoint", "reference-types", "sign-ext"]
        );
    }

    #[test]
    fn the_last_mention_of_a_feature_wins() {
        assert_eq!(error(None, "-bulk-memory,+bulk-memory"), None);
        assert!(error(None, "+bulk-memory,-bulk-memory").is_some());
        assert_eq!(error(None, "-sign-ext,+simd128,+sign-ext"), None);
        assert!(error(None, "+sign-ext,+simd128,-sign-ext").is_some());
        // `-Ctarget-feature` applies after the target's own features.
        assert_eq!(wasm1_error(None, "generic", "-multivalue", "+multivalue"), None);
        assert!(wasm1_error(None, "generic", "+multivalue", "-multivalue").is_some());
        assert_eq!(wasm_cfg_features("generic", "-multivalue", "+multivalue"), WASM_CFG_FEATURES);
    }
}

#[cfg(test)]
mod symbol_name_tests {
    use super::{asm_symbol_name, canonical_symbol_name_for_target};

    #[test]
    fn canonical_symbol_name_handles_x01_across_targets() {
        // Darwin / Mach-O: `\x01_foo` unifies with `foo` (both emit `_foo`),
        // `\x01__ZN...` unifies with `_ZN...` (both emit `__ZN...`), and
        // `\x01raw` keeps `\x01` so the object writer omits the `_` prefix.
        assert_eq!(canonical_symbol_name_for_target("\x01__ZN7SkPaint8setColorEj", true), "_ZN7SkPaint8setColorEj");
        assert_eq!(canonical_symbol_name_for_target("\x01_objc_msgSend", true), "objc_msgSend");
        assert_eq!(canonical_symbol_name_for_target("\x01raw_no_underscore", true), "\x01raw_no_underscore");
        assert_eq!(canonical_symbol_name_for_target("_plain_with_us", true), "_plain_with_us");
        assert_eq!(canonical_symbol_name_for_target("plain", true), "plain");

        // ELF / COFF / Wasm: `\x01` is always stripped.
        assert_eq!(canonical_symbol_name_for_target("\x01_ZN7SkPaint8setColorEj", false), "_ZN7SkPaint8setColorEj");
        assert_eq!(canonical_symbol_name_for_target("\x01?setColor@SkPaint@@QEAAXI@Z", false), "?setColor@SkPaint@@QEAAXI@Z");
        assert_eq!(canonical_symbol_name_for_target("\x01raw", false), "raw");
        assert_eq!(canonical_symbol_name_for_target("plain", false), "plain");
    }

    #[test]
    fn validate_pgo_gen_dir_rejects_fprof_and_regular_files() {
        use super::validate_pgo_gen_dir;

        let dir = std::env::temp_dir().join(format!("forge-pgo-gen-validate-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let existing_file = dir.join("already_a_file");
        std::fs::write(&existing_file, b"hello").unwrap();

        // Explicit `.fprof` file path (non-existent or existing, case-insensitive) must be rejected.
        let err = validate_pgo_gen_dir(&dir.join("out.fprof").to_string_lossy()).unwrap_err();
        assert!(err.contains("output directory"), "{err}");
        let err_upper = validate_pgo_gen_dir(&dir.join("out.FPROF").to_string_lossy()).unwrap_err();
        assert!(err_upper.contains("output directory"), "{err_upper}");

        // Existing regular file at the path must be rejected.
        let err_file = validate_pgo_gen_dir(&existing_file.to_string_lossy()).unwrap_err();
        assert!(err_file.contains("not a directory"), "{err_file}");

        // Existing directory and non-existent directory path are accepted.
        assert!(validate_pgo_gen_dir(&dir.to_string_lossy()).is_ok());
        assert!(validate_pgo_gen_dir(&dir.join("new_prof_dir").to_string_lossy()).is_ok());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn asm_symbol_name_handles_x01_across_targets() {
        assert_eq!(asm_symbol_name("_ZN7SkPaint8setColorEj", true), "__ZN7SkPaint8setColorEj");
        assert_eq!(asm_symbol_name("\x01raw_no_underscore", true), "raw_no_underscore");
        assert_eq!(asm_symbol_name("\x01__ZN7SkPaint8setColorEj", true), "__ZN7SkPaint8setColorEj");
        assert_eq!(asm_symbol_name("_ZN7SkPaint8setColorEj", false), "_ZN7SkPaint8setColorEj");
        assert_eq!(asm_symbol_name("\x01_ZN7SkPaint8setColorEj", false), "_ZN7SkPaint8setColorEj");
    }

    /// End-to-end Rust + C++ link test for `#[link_name = "\u{1}..."]`
    /// (functions and statics, as emitted by `bindgen` for `skia-bindings`)
    /// compiled through `rustc -Zcodegen-backend=librustc_codegen_forge`.
    #[cfg(unix)]
    #[test]
    fn rust_x01_link_name_links_against_cpp_end_to_end() {
        use std::path::PathBuf;
        use std::process::Command;

        let ext = if cfg!(target_os = "macos") { "dylib" } else { "so" };
        let lib_name = format!("librustc_codegen_forge.{ext}");
        let plugin = std::env::var_os("FORGE_BACKEND").map(PathBuf::from).or_else(|| {
            let exe = std::env::current_exe().ok()?;
            exe.ancestors().take(6).map(|d| d.join(&lib_name)).find(|p| p.is_file())
        });
        let Some(plugin) = plugin.filter(|p| p.is_file()) else {
            eprintln!("skipped: {lib_name} not built yet");
            return;
        };
        if !Command::new("c++").arg("--version").output().is_ok_and(|o| o.status.success()) {
            eprintln!("skipped: c++ compiler not available");
            return;
        }

        let dir = std::env::temp_dir().join(format!("forge-x01-link-name-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let cpp_path = dir.join("paint.cpp");
        let obj_path = dir.join("paint.o");
        let lib_path = dir.join("libpaint.a");
        let rs_path = dir.join("main.rs");
        let bin_path = dir.join("main");

        std::fs::write(
            &cpp_path,
            r#"
#include <cstdint>
struct SkPaintLike {
    uint32_t color;
    static const uint32_t kDefaultColor;
    void setColor(uint32_t c);
    uint32_t getColor() const;
};
const uint32_t SkPaintLike::kDefaultColor = 0x11223340u;
void SkPaintLike::setColor(uint32_t c) { color = c; }
uint32_t SkPaintLike::getColor() const { return color; }
"#,
        )
        .unwrap();

        let cxx = Command::new("c++")
            .args(["-std=c++17", "-c"])
            .arg(&cpp_path)
            .arg("-o")
            .arg(&obj_path)
            .output()
            .unwrap();
        assert!(cxx.status.success(), "c++ failed:\n{}", String::from_utf8_lossy(&cxx.stderr));

        let ar = Command::new("ar").args(["rcs"]).arg(&lib_path).arg(&obj_path).output().unwrap();
        assert!(ar.status.success(), "ar failed:\n{}", String::from_utf8_lossy(&ar.stderr));

        let prefix = if cfg!(target_os = "macos") { "_" } else { "" };
        let cpp_std = if cfg!(target_os = "macos") { "c++" } else { "stdc++" };
        let raw_asm = if cfg!(target_arch = "aarch64") {
            r#"core::arch::global_asm!(".globl forge_raw_no_prefix", "forge_raw_no_prefix:", "mov w0, #77", "ret");"#
        } else {
            r#"core::arch::global_asm!(".globl forge_raw_no_prefix", "forge_raw_no_prefix:", "mov eax, 77", "ret");"#
        };
        std::fs::write(
            &rs_path,
            format!(
                r#"
{raw_asm}

#[repr(C)]
struct SkPaintLike {{ color: u32 }}

#[unsafe(no_mangle)]
pub extern "C" fn forge_unified_fn() -> u32 {{ 99 }}

unsafe extern "C" {{
    #[link_name = "\u{{1}}{prefix}_ZN11SkPaintLike13kDefaultColorE"]
    static DEFAULT_COLOR: u32;
    #[link_name = "\u{{1}}{prefix}_ZN11SkPaintLike8setColorEj"]
    fn paint_set_color(this: *mut SkPaintLike, c: u32);
    #[link_name = "\u{{1}}{prefix}_ZNK11SkPaintLike8getColorEv"]
    fn paint_get_color(this: *const SkPaintLike) -> u32;
    #[link_name = "\u{{1}}{prefix}forge_unified_fn"]
    fn unified_alias() -> u32;
    #[link_name = "\u{{1}}forge_raw_no_prefix"]
    fn raw_no_prefix() -> u32;
}}

fn main() {{
    unsafe {{
        let mut p = SkPaintLike {{ color: 0 }};
        paint_set_color(&mut p, DEFAULT_COLOR + 5);
        assert_eq!(paint_get_color(&p), 0x11223345);
        assert_eq!(unified_alias(), 99);
        assert_eq!(raw_no_prefix(), 77);
    }}
}}
"#
            ),
        )
        .unwrap();

        let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
        for opt in ["0", "2"] {
            let out = Command::new(&rustc)
                .arg(format!("-Zcodegen-backend={}", plugin.display()))
                .arg("--edition=2024")
                .arg(format!("-Copt-level={opt}"))
                .arg("-L")
                .arg(format!("native={}", dir.display()))
                .args(["-l", "static=paint", "-l", cpp_std])
                .arg(&rs_path)
                .arg("-o")
                .arg(&bin_path)
                .output()
                .unwrap();
            assert!(
                out.status.success(),
                "rustc -O{opt} failed:\nstdout: {}\nstderr: {}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            let run = Command::new(&bin_path).output().unwrap();
            assert!(run.status.success(), "binary -O{opt} failed:\n{}", String::from_utf8_lossy(&run.stderr));
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    fn find_plugin_for_tests() -> Option<std::path::PathBuf> {
        let ext = if cfg!(target_os = "macos") {
            "dylib"
        } else if cfg!(windows) {
            "dll"
        } else {
            "so"
        };
        let lib_name = if cfg!(windows) {
            format!("rustc_codegen_forge.{ext}")
        } else {
            format!("librustc_codegen_forge.{ext}")
        };
        std::env::var_os("FORGE_BACKEND")
            .map(std::path::PathBuf::from)
            .or_else(|| {
                let exe = std::env::current_exe().ok()?;
                exe.ancestors().take(6).map(|d| d.join(&lib_name)).find(|p| p.is_file())
            })
            .filter(|p| p.is_file())
    }

    struct TempDirGuard(std::path::PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn test_temp_dir(tag: &str) -> TempDirGuard {
        let dir = std::env::temp_dir().join(format!("forge-ui-reg-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        TempDirGuard(dir)
    }

    #[cfg(forge_rustc_1_102)]
    fn rustc_is_nightly(rustc: &std::ffi::OsStr) -> bool {
        std::process::Command::new(rustc)
            .arg("--version")
            .output()
            .ok()
            .is_some_and(|o| String::from_utf8_lossy(&o.stdout).contains("nightly"))
    }

    fn exe_path(dir: &std::path::Path, stem: &str) -> std::path::PathBuf {
        if cfg!(windows) {
            dir.join(format!("{stem}.exe"))
        } else {
            dir.join(stem)
        }
    }

    /// rustc's `tests/ui/limits/vtable.rs`: the type is too big where no
    /// place in the source names it, and the error says so without one.
    #[test]
    fn layout_error_nothing_in_the_source_asked_for_has_no_span() {
        let Some(plugin) = find_plugin_for_tests() else {
            return;
        };
        let dir = test_temp_dir("limits-vtable");
        let rs = dir.0.join("vtable.rs");
        std::fs::write(
            &rs,
            "pub trait Trait {}\nimpl<T> Trait for T {}\npub fn foo(x: &[u8; usize::MAX]) -> &dyn Trait {\n    x as &dyn Trait\n}\n",
        )
        .unwrap();
        let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
        let out = std::process::Command::new(&rustc)
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .args(["--crate-type=lib", "--emit=mir", "-Cdebuginfo=0", "--error-format=json", "--out-dir"])
            .arg(&dir.0)
            .arg(&rs)
            .output()
            .unwrap();
        assert!(!out.status.success(), "expected compilation error");
        let stderr = String::from_utf8_lossy(&out.stderr);
        let error = stderr
            .lines()
            .find(|l| l.contains("\"message\":\"values of the type `[u8; usize::MAX]` are too big for the target architecture\""))
            .unwrap_or_else(|| panic!("{stderr}"));
        assert!(error.contains("\"spans\":[]"), "{error}");
    }

    /// rustc's `tests/ui/layout/size-of-val-raw-too-big-64.rs`: the call that
    /// needs the layout is where the error is.
    #[test]
    fn layout_error_of_size_of_val_points_at_the_call() {
        let Some(plugin) = find_plugin_for_tests() else {
            return;
        };
        let dir = test_temp_dir("size-of-val-too-big");
        let rs = dir.0.join("too_big.rs");
        std::fs::write(
            &rs,
            "#![feature(core_intrinsics)]\n#![allow(internal_features)]\n#[repr(C)]\npub struct Example([u8; isize::MAX as usize], [u16]);\npub fn check(x: *const Example) -> usize {\n    unsafe { std::intrinsics::size_of_val(x) }\n}\n",
        )
        .unwrap();
        let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
        let out = std::process::Command::new(&rustc)
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .args(["--crate-type=lib", "-Cdebuginfo=0", "--error-format=json", "--out-dir"])
            .arg(&dir.0)
            .arg(&rs)
            .output()
            .unwrap();
        assert!(!out.status.success(), "expected compilation error");
        let stderr = String::from_utf8_lossy(&out.stderr);
        let error = stderr.lines().find(|l| l.contains("are too big for the target architecture\",")).unwrap_or_else(|| panic!("{stderr}"));
        assert!(error.contains("\"line_start\":6,\"line_end\":6,\"column_start\":14,\"column_end\":45,\"is_primary\":true"), "{error}");
    }

    /// rustc's `tests/ui/extern/extern-types-field-offset.rs`: the offset of
    /// a field after an extern type needs an alignment nobody knows, which
    /// is a panic when the code runs, not an error when it is compiled.
    #[test]
    fn size_of_an_extern_type_panics_at_run_time() {
        let Some(plugin) = find_plugin_for_tests() else {
            return;
        };
        let dir = test_temp_dir("extern-type-offset");
        let rs = dir.0.join("offset.rs");
        std::fs::write(
            &rs,
            r#"#![feature(extern_types)]
extern "C" {
    type Opaque;
}
struct Newtype(Opaque);
struct S {
    i: i32,
    j: i32,
    a: Newtype,
}
fn main() {
    let buf = [7i32; 4];
    let x: &Newtype = unsafe { &*(&buf as *const _ as *const Newtype) };
    std::hint::black_box(&x.0);
    let x: &S = unsafe { &*(&buf as *const _ as *const S) };
    assert_eq!(*std::hint::black_box(&x.i) + *std::hint::black_box(&x.j), 14);
    eprintln!("sized fields read");
    if std::env::args().count() > 1 {
        std::hint::black_box(&x.a);
    }
}
"#,
        )
        .unwrap();
        let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
        for opt in ["0", "3"] {
            let bin = exe_path(&dir.0, &format!("offset-{opt}"));
            let out = std::process::Command::new(&rustc)
                .arg(format!("-Zcodegen-backend={}", plugin.display()))
                .arg(format!("-Copt-level={opt}"))
                .arg(&rs)
                .arg("-o")
                .arg(&bin)
                .output()
                .unwrap();
            assert!(out.status.success(), "rustc -O{opt} failed:\n{}", String::from_utf8_lossy(&out.stderr));
            let run = std::process::Command::new(&bin).output().unwrap();
            assert!(run.status.success(), "-O{opt}: {}", String::from_utf8_lossy(&run.stderr));
            let run = std::process::Command::new(&bin).arg("unsized").env("RUST_BACKTRACE", "0").output().unwrap();
            let stderr = String::from_utf8_lossy(&run.stderr);
            assert!(!run.status.success(), "-O{opt}: {stderr}");
            assert!(stderr.contains("sized fields read\n"), "-O{opt}: {stderr}");
            assert!(stderr.contains("attempted to compute the size or alignment of extern type `Opaque`"), "-O{opt}: {stderr}");
        }
    }

    /// rustc's `tests/ui/linkage-attr/linkage-attr-does-not-panic-llvm-issue-33992.rs`:
    /// `linkonce` statics are definitions, as `linkonce` functions are.
    #[cfg(unix)]
    #[test]
    fn linkonce_statics_are_weak_definitions() {
        let Some(plugin) = find_plugin_for_tests() else {
            return;
        };
        let dir = test_temp_dir("linkonce-static");
        let rs = dir.0.join("linkonce.rs");
        let bin = exe_path(&dir.0, "linkonce");
        std::fs::write(
            &rs,
            r#"#![feature(linkage)]
#[linkage = "linkonce"]
pub static ONCE: u32 = 4;
#[linkage = "linkonce_odr"]
pub static ONCE_ODR: u32 = 5;
#[linkage = "weak"]
pub static WEAK: u32 = 7;
#[linkage = "weak_odr"]
pub static WEAK_ODR: u32 = 8;
fn main() {
    let all = [&ONCE, &ONCE_ODR, &WEAK, &WEAK_ODR].map(|v| *std::hint::black_box(v));
    assert_eq!(all, [4, 5, 7, 8]);
}
"#,
        )
        .unwrap();
        let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
        let out = std::process::Command::new(&rustc).arg(format!("-Zcodegen-backend={}", plugin.display())).arg(&rs).arg("-o").arg(&bin).output().unwrap();
        assert!(out.status.success(), "rustc failed:\n{}", String::from_utf8_lossy(&out.stderr));
        let run = std::process::Command::new(&bin).output().unwrap();
        assert!(run.status.success(), "{}", String::from_utf8_lossy(&run.stderr));
    }

    /// rustc's `tests/ui/explicit-tail-calls/callee_is_track_caller.rs`: the
    /// warning comes from the backend, where the call is emitted.
    #[test]
    fn tail_call_of_a_track_caller_function_is_a_warning() {
        let Some(plugin) = find_plugin_for_tests() else {
            return;
        };
        let dir = test_temp_dir("tail-call-track-caller");
        let rs = dir.0.join("become.rs");
        let bin = exe_path(&dir.0, "become");
        std::fs::write(
            &rs,
            "#![expect(incomplete_features)]\n#![feature(explicit_tail_calls)]\nfn a(x: u32) -> u32 {\n    become b(x);\n}\n#[track_caller]\nfn b(x: u32) -> u32 {\n    x + 42\n}\nfn c(x: u32) -> u32 {\n    become a(x);\n}\nfn main() {\n    assert_eq!(c(12), 54);\n}\n",
        )
        .unwrap();
        let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
        let out = std::process::Command::new(&rustc)
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .arg("-Zdeduplicate-diagnostics=no")
            .arg(&rs)
            .arg("-o")
            .arg(&bin)
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{stderr}");
        assert_eq!(stderr.matches("warning: tail calling a function marked with `#[track_caller]` has no special effect").count(), 1, "{stderr}");
        assert!(stderr.contains("become.rs:4:12") && stderr.contains("`#[warn(tail_call_track_caller)]` on by default"), "{stderr}");
        assert!(std::process::Command::new(&bin).status().unwrap().success());
    }

    /// rustc's `tests/ui/target-feature/missing-plusminus.rs`: the checks of
    /// `-Ctarget-feature` rustc's own backends make.
    #[test]
    fn target_feature_flag_without_a_sign_is_a_warning() {
        let Some(plugin) = find_plugin_for_tests() else {
            return;
        };
        let dir = test_temp_dir("target-feature-flag");
        let rs = dir.0.join("lib.rs");
        std::fs::write(&rs, "pub fn f() {}\n").unwrap();
        let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
        let out = std::process::Command::new(&rustc)
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .args(["--crate-type=rlib", "-Ctarget-feature=banana", "-Zdeduplicate-diagnostics=no", "--out-dir"])
            .arg(&dir.0)
            .arg(&rs)
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{stderr}");
        assert_eq!(stderr.matches("warning: ignoring feature with missing prefix in `-Ctarget-feature`: `banana`").count(), 1, "{stderr}");
        assert!(stderr.contains("warning: 1 warning emitted"), "{stderr}");
    }

    /// `tests/rust/inline_asm_goto.rs` (`label` operands, and `sym` and
    /// `const` operands that name a symbol) prints what it prints with LLVM.
    #[cfg(all(unix, any(target_arch = "x86_64", target_arch = "aarch64")))]
    #[test]
    fn asm_label_and_symbol_operands_match_llvm_end_to_end() {
        let Some(plugin) = find_plugin_for_tests() else {
            return;
        };
        let dir = test_temp_dir("asm-goto");
        let source = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/rust/inline_asm_goto.rs");
        let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
        let run = |name: &str, flags: &[String]| {
            let bin = exe_path(&dir.0, name);
            let out = std::process::Command::new(&rustc).args(flags).arg(&source).arg("-o").arg(&bin).output().unwrap();
            assert!(out.status.success(), "rustc {flags:?} failed:\n{}", String::from_utf8_lossy(&out.stderr));
            let out = std::process::Command::new(&bin).output().unwrap();
            assert!(out.status.success(), "{name} failed: {:?}\n{}", out.status, String::from_utf8_lossy(&out.stderr));
            String::from_utf8(out.stdout).unwrap()
        };
        let llvm = run("llvm", &["-Copt-level=2".into()]);
        for line in ["jump true false", "sign -5 -1 -1 10", "every_register 6 2013", "calls [111, 222, 333]", "addresses [true, true, true, true] quoted 0x510751"] {
            assert!(llvm.lines().any(|l| l == line), "missing `{line}`:\n{llvm}");
        }
        for opt in ["0", "3"] {
            let forge = run(&format!("forge-{opt}"), &[format!("-Zcodegen-backend={}", plugin.display()), format!("-Copt-level={opt}")]);
            assert_eq!(forge, llvm, "-Copt-level={opt}");
        }
    }

    #[test]
    fn duplicate_main_emits_diagnostic_without_ice() {
        let Some(plugin) = find_plugin_for_tests() else {
            return;
        };
        let dir = test_temp_dir("dupe-main");
        let rs = dir.0.join("dupe.rs");
        let bin = exe_path(&dir.0, "dupe");
        std::fs::write(
            &rs,
            r#"
fn main() {
    extern "Rust" {
        fn main();
    }
    unsafe { main(); }
}
"#,
        )
        .unwrap();
        let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
        let out = std::process::Command::new(&rustc)
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .arg(&rs)
            .arg("-o")
            .arg(&bin)
            .output()
            .unwrap();
        assert!(!out.status.success(), "expected compilation error");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(stderr.contains("entry symbol `main` declared multiple times"), "{stderr}");
        assert!(!stderr.contains("panicked at") && !stderr.contains("internal compiler error"), "{stderr}");
    }

    #[test]
    fn transmute_scalar_pair_differing_field_widths() {
        let Some(plugin) = find_plugin_for_tests() else {
            return;
        };
        let dir = test_temp_dir("niche-transmute");
        let rs = dir.0.join("t.rs");
        let bin = exe_path(&dir.0, "t");
        std::fs::write(
            &rs,
            r#"
#[allow(dead_code)]
enum Foo { A, B }
#[allow(dead_code)]
struct Bar { a: usize, b: usize }

fn main() {
    let v0: Option<(usize, Foo)> = unsafe { std::mem::transmute(Bar { a: 0, b: 0 }) };
    let v1: Option<(usize, Foo)> = unsafe { std::mem::transmute(Bar { a: 1, b: 0 }) };
    assert!(matches!(v0, Some((0, Foo::A))));
    assert!(matches!(v1, Some((1, Foo::A))));
}
"#,
        )
        .unwrap();
        let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
        let out = std::process::Command::new(&rustc)
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .arg("-Cdebug-assertions")
            .arg(&rs)
            .arg("-o")
            .arg(&bin)
            .output()
            .unwrap();
        assert!(out.status.success(), "compile failed:\n{}", String::from_utf8_lossy(&out.stderr));
        let run = std::process::Command::new(&bin).output().unwrap();
        assert!(run.status.success(), "run failed:\n{}", String::from_utf8_lossy(&run.stderr));
    }

    #[test]
    fn anon_constants_deduplicated_at_o0() {
        let Some(plugin) = find_plugin_for_tests() else {
            return;
        };
        let dir = test_temp_dir("anon-dedup-o0");
        let rs = dir.0.join("t.rs");
        let bin = exe_path(&dir.0, "t");
        std::fs::write(
            &rs,
            r#"
#![allow(ambiguous_wide_pointer_comparisons)]
use std::sync::Arc;
use std::task::{Wake, Waker};

trait Foo { fn id(&self) -> usize; }
impl<T> Foo for T { fn id(&self) -> usize { std::mem::size_of::<T>() } }

#[inline(never)]
fn simple_eq(a: *const dyn Foo, b: *const dyn Foo) -> bool { a == b }

fn main() {
    assert!(simple_eq(&0u8 as *const _, &0u8 as *const _));
    assert!(!simple_eq(&0u8 as *const _, &1u8 as *const _));

    const A: [u8; 2] = [b'h', b'i'];
    const B: &'static [u8; 2] = &A;
    const C: *const u8 = B as *const u8;
    assert_eq!(&A as *const u8, C);

    struct NoopWaker;
    impl Wake for NoopWaker { fn wake(self: Arc<Self>) {} }
    let w = Waker::from(Arc::new(NoopWaker));
    let c = w.clone();
    assert!(w.will_wake(&c));
    assert!(c.will_wake(&w));
}
"#,
        )
        .unwrap();
        let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
        let out = std::process::Command::new(&rustc)
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .arg("-Copt-level=0")
            .arg(&rs)
            .arg("-o")
            .arg(&bin)
            .output()
            .unwrap();
        assert!(out.status.success(), "compile failed:\n{}", String::from_utf8_lossy(&out.stderr));
        let run = std::process::Command::new(&bin).output().unwrap();
        assert!(run.status.success(), "run failed:\n{}", String::from_utf8_lossy(&run.stderr));
    }

    #[cfg(forge_rustc_1_102)]
    #[test]
    fn nightly_ui_fixes_end_to_end() {
        let Some(plugin) = find_plugin_for_tests() else {
            return;
        };
        let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
        if !rustc_is_nightly(&rustc) {
            return;
        }
        let dir = test_temp_dir("nightly-ui-fixes");

        // 1. Invalid SIMD and integer intrinsic monomorphizations emit E0511 without ICE.
        let bad_rs = dir.0.join("bad_mono.rs");
        std::fs::write(
            &bad_rs,
            r#"
#![feature(repr_simd, core_intrinsics)]
#![crate_type = "rlib"]
use std::intrinsics;
use std::intrinsics::simd::{simd_add, simd_cast, simd_select, simd_shuffle};

#[derive(Copy, Clone)]
pub struct Foo(i64);

#[repr(simd)]
#[derive(Copy, Clone)]
pub struct U32x4([u32; 4]);

pub unsafe fn bad(x: Foo, v: U32x4) {
    let _ = intrinsics::cttz(x);
    let _ = simd_add(0i32, 1i32);
    let _ = simd_add(x, x);
    let _: i32 = simd_cast(0i32);
    let _ = simd_select(v, 0u32, 1u32);
    let _: U32x4 = simd_shuffle(v, v, const { [0u32; 4] });
}
"#,
        )
        .unwrap();
        let out = std::process::Command::new(&rustc)
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .arg(&bad_rs)
            .arg("-o")
            .arg(dir.0.join("libbad_mono.rlib"))
            .output()
            .unwrap();
        assert!(!out.status.success(), "expected E0511 errors");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(stderr.contains("E0511"), "{stderr}");
        assert!(!stderr.contains("panicked at") && !stderr.contains("internal compiler error"), "{stderr}");

        // 2. Async drop of sync gen block compiles without `ArgAbi left behind` panic.
        let async_rs = dir.0.join("async_gen.rs");
        std::fs::write(
            &async_rs,
            r#"
#![feature(async_drop, gen_blocks)]
#![allow(incomplete_features, unused)]
#![crate_type = "lib"]
pub async fn html() {
    async gen {
        gen { yield };
        yield
    };
}
"#,
        )
        .unwrap();
        let out = std::process::Command::new(&rustc)
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .arg("--edition=2024")
            .arg(&async_rs)
            .arg("-o")
            .arg(dir.0.join("libasync_gen.rlib"))
            .output()
            .unwrap();
        assert!(out.status.success(), "async_gen failed:\n{}", String::from_utf8_lossy(&out.stderr));

        // 3. `#[rustc_align(4096)]` on dyn trait methods + `asm!(..., options(may_unwind))` + const static merge.
        let run_rs = dir.0.join("runtime_fixes.rs");
        let run_bin = exe_path(&dir.0, "runtime_fixes");
        let call_inst = if cfg!(target_arch = "aarch64") { "bl {}" } else { "call {}" };
        std::fs::write(
            &run_rs,
            format!(
                r#"
#![feature(rustc_attrs, fn_align, asm_unwind, adt_const_params, unsized_const_params)]
#![allow(incomplete_features)]
use std::arch::asm;
use std::panic::{{catch_unwind, resume_unwind, AssertUnwindSafe}};

trait Aligned {{
    #[rustc_align(4096)]
    fn foo(&self);
}}

struct DropFlag<'a>(&'a mut bool);
impl Drop for DropFlag<'_> {{
    fn drop(&mut self) {{ *self.0 = false; }}
}}

extern "C-unwind" fn panicky() {{ resume_unwind(Box::new(())); }}

static FOO: usize = 42;
const BAR: &usize = &FOO;
fn check_const<const X: &'static usize>() {{
    assert_eq!(cfg!(opt_mode), std::ptr::eq(X, &FOO));
}}

fn main() {{
    assert_eq!((<dyn Aligned>::foo as fn(_) as usize & !1) % 4096, 0);

    let mut flag = true;
    catch_unwind(AssertUnwindSafe(|| {{
        let _guard = DropFlag(&mut flag);
        unsafe {{
            asm!("{call_inst}", sym panicky, clobber_abi("C"), options(may_unwind));
        }}
    }})).expect_err("expected unwind");
    assert!(!flag, "drop did not run on asm may_unwind");

    check_const::<BAR>();
}}
"#
            ),
        )
        .unwrap();
        for (opt, extra_cfg) in [("0", None), ("2", Some("opt_mode"))] {
            let mut cmd = std::process::Command::new(&rustc);
            cmd.arg(format!("-Zcodegen-backend={}", plugin.display()))
                .arg(format!("-Copt-level={opt}"))
                .arg("-Cpanic=unwind")
                .arg(&run_rs)
                .arg("-o")
                .arg(&run_bin);
            if let Some(cfg) = extra_cfg {
                cmd.args(["--cfg", cfg]);
            }
            let out = cmd.output().unwrap();
            assert!(out.status.success(), "runtime_fixes -O{opt} failed:\n{}", String::from_utf8_lossy(&out.stderr));
            let run = std::process::Command::new(&run_bin).output().unwrap();
            assert!(run.status.success(), "runtime_fixes -O{opt} run failed:\n{}", String::from_utf8_lossy(&run.stderr));
        }

        // 4. Identical inline-asm template used with and without `may_unwind` across
        //    16 codegen units must keep distinct wrapper symbols so `nounwind` never
        //    clobbers `may_unwind` during module merging.
        let cgu_rs = dir.0.join("asm_may_unwind_cgu.rs");
        let cgu_bin = exe_path(&dir.0, "asm_may_unwind_cgu");
        let call_reg = if cfg!(target_arch = "aarch64") { "blr {0}" } else { "call {0}" };
        std::fs::write(
            &cgu_rs,
            format!(
                r#"
#![feature(asm_unwind)]
use std::arch::asm;
use std::panic::{{catch_unwind, resume_unwind, AssertUnwindSafe}};

struct Guard<'a>(&'a mut bool);
impl Drop for Guard<'_> {{
    fn drop(&mut self) {{ *self.0 = true; }}
}}

extern "C" fn noop() {{}}
extern "C-unwind" fn do_unwind() {{ resume_unwind(Box::new(())); }}

mod plain_cgu {{
    use super::asm;
    #[inline(never)]
    pub fn call_plain(f: extern "C" fn()) {{
        unsafe {{ asm!("{call_reg}", in(reg) f, clobber_abi("C")); }}
    }}
}}

mod unwind_cgu {{
    use super::asm;
    #[inline(never)]
    pub fn call_unwind(f: extern "C-unwind" fn()) {{
        unsafe {{ asm!("{call_reg}", in(reg) f, clobber_abi("C"), options(may_unwind)); }}
    }}
}}

fn main() {{
    plain_cgu::call_plain(noop);
    let mut dropped = false;
    catch_unwind(AssertUnwindSafe(|| {{
        let _g = Guard(&mut dropped);
        unwind_cgu::call_unwind(do_unwind);
    }})).expect_err("expected unwind across 16 CGUs");
    assert!(dropped, "Drop guard must run when identical asm template has a plain sibling CGU");
}}
"#
            ),
        )
        .unwrap();
        let out = std::process::Command::new(&rustc)
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .arg("-Copt-level=2")
            .arg("-Ccodegen-units=16")
            .arg("-Cpanic=unwind")
            .arg(&cgu_rs)
            .arg("-o")
            .arg(&cgu_bin)
            .output()
            .unwrap();
        assert!(out.status.success(), "asm_may_unwind_cgu compile failed:\n{}", String::from_utf8_lossy(&out.stderr));
        let run = std::process::Command::new(&cgu_bin).output().unwrap();
        assert!(run.status.success(), "asm_may_unwind_cgu run failed:\n{}", String::from_utf8_lossy(&run.stderr));
    }

    #[test]
    fn thin_lto_inlines_from_unoptimized_default_bitcode_rlib() {
        let Some(plugin) = find_plugin_for_tests() else {
            return;
        };
        let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
        let dir = test_temp_dir("thin-lto-o0-rlib");
        let aux_rs = dir.0.join("aux_dep.rs");
        let main_rs = dir.0.join("main.rs");
        std::fs::write(&aux_rs, "pub fn bar() -> u32 { 3 }\n").unwrap();
        std::fs::write(
            &main_rs,
            r#"
#![allow(function_casts_as_integer)]
extern crate aux_dep as bar;

pub fn foo() -> u32 {
    bar::bar()
}

fn main() {
    assert_eq!(foo(), 3);
    assert_eq!(bar::bar(), 3);
    unsafe {
        let f = foo as usize as *const u8;
        let b = bar::bar as usize as *const u8;
        assert_eq!(*f, *b);
    }
}
"#,
        )
        .unwrap();

        let clean_rustc = || {
            let mut cmd = std::process::Command::new(&rustc);
            cmd.env_remove("CARGO_CRATE_NAME")
                .env_remove("FORGE_LTO")
                .env_remove("RUSTFLAGS")
                .arg(format!("-Zcodegen-backend={}", plugin.display()));
            cmd
        };

        // 1. Default standalone `rustc --crate-type=rlib` (O0, default embed-bitcode=yes)
        //    emits a `.forge-lto` sidecar so downstream `-O -C lto=thin` inlines across crates.
        let out = clean_rustc()
            .args(["--crate-type=rlib", "--crate-name=aux_dep", "-Cprefer-dynamic=no"])
            .arg(&aux_rs)
            .arg("--out-dir")
            .arg(&dir.0)
            .output()
            .unwrap();
        assert!(out.status.success(), "aux compile failed:\n{}", String::from_utf8_lossy(&out.stderr));
        let sidecar = dir.0.join("libaux_dep.forge-lto");
        assert!(sidecar.is_file(), "expected .forge-lto sidecar for default-bitcode rlib");

        let bin = exe_path(&dir.0, "main");
        let out = clean_rustc()
            .args(["-Ccodegen-units=8", "-O", "-Clto=thin", "-Cprefer-dynamic=no"])
            .arg("-L")
            .arg(&dir.0)
            .arg(&main_rs)
            .arg("-o")
            .arg(&bin)
            .output()
            .unwrap();
        assert!(out.status.success(), "main thin-lto compile failed:\n{}", String::from_utf8_lossy(&out.stderr));
        let run = std::process::Command::new(&bin).output().unwrap();
        assert!(run.status.success(), "thin-lto inline check failed:\n{}", String::from_utf8_lossy(&run.stderr));

        // 2. `-C embed-bitcode=no` and `FORGE_LTO=0` still suppress the sidecar.
        for (tag, extra_arg, env_val) in [
            ("nobc", Some("-Cembed-bitcode=no"), None),
            ("lto0", None, Some("0")),
        ] {
            let sub = dir.0.join(tag);
            std::fs::create_dir_all(&sub).unwrap();
            let mut cmd = clean_rustc();
            cmd.args(["--crate-type=rlib", "--crate-name=aux_dep", "-Cprefer-dynamic=no"]);
            if let Some(arg) = extra_arg {
                cmd.arg(arg);
            }
            if let Some(val) = env_val {
                cmd.env("FORGE_LTO", val);
            }
            let out = cmd.arg(&aux_rs).arg("--out-dir").arg(&sub).output().unwrap();
            assert!(out.status.success(), "{tag} aux compile failed:\n{}", String::from_utf8_lossy(&out.stderr));
            assert!(!sub.join("libaux_dep.forge-lto").exists(), "{tag} must not emit .forge-lto sidecar");
        }
    }

    #[cfg(forge_rustc_1_102)]
    #[test]
    fn nightly_simd_and_atomic_e0511_and_ops() {
        let Some(plugin) = find_plugin_for_tests() else {
            return;
        };
        let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
        if !rustc_is_nightly(&rustc) {
            return;
        }
        let dir = test_temp_dir("simd-atomic-e0511");

        // 1. Invalid SIMD reductions, saturating ops, gather/scatter, masked load/store,
        //    integer-only ops on floats, and non-integer/non-pointer atomics all emit E0511
        //    without ICE or IR verifier errors.
        let bad_rs = dir.0.join("bad_e0511.rs");
        std::fs::write(
            &bad_rs,
            r#"
#![feature(repr_simd, core_intrinsics)]
#![allow(warnings)]
#![crate_type = "rlib"]
use std::intrinsics::{self, AtomicOrdering::SeqCst};
use std::intrinsics::simd::*;

#[repr(simd)]
#[derive(Copy, Clone)]
pub struct F32x4(pub [f32; 4]);

#[repr(simd)]
#[derive(Copy, Clone)]
pub struct I32x4(pub [i32; 4]);

#[repr(simd)]
#[derive(Copy, Clone)]
pub struct Ptr4(pub [*mut f32; 4]);

#[derive(Copy, Clone)]
pub struct Wrapper(i64);

pub unsafe fn check_bad_simd(f: F32x4, i: I32x4, p: Ptr4, ptr: *const u8) {
    let _: i32 = simd_reduce_add_ordered(f, 0);
    let _: f32 = simd_reduce_and(f);
    let _: bool = simd_reduce_all(f);
    let _ = simd_saturating_add(f, f);
    let _ = simd_gather(f, i, i);
    let _ = simd_gather(f, p, f);
    simd_scatter(f, i, i);
    simd_masked_store::<_, _, _, { SimdAlign::Element }>(i, ptr, i);
    let _ = simd_funnel_shl(f, f, f);
    let _ = simd_and(f, f);
}

pub unsafe fn check_bad_atomics(b: &mut bool, w: &mut Wrapper, d: &mut &'static dyn Fn()) {
    let _ = intrinsics::atomic_load::<_, { SeqCst }, false>(b);
    intrinsics::atomic_store::<_, { SeqCst }, false>(w, *w);
    let _ = intrinsics::atomic_xchg::<_, { SeqCst }>(d, *d);
    let _ = intrinsics::atomic_cxchg::<_, { SeqCst }, { SeqCst }>(b, false, true);
}
"#,
        )
        .unwrap();
        let out = std::process::Command::new(&rustc)
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .arg(&bad_rs)
            .arg("-o")
            .arg(dir.0.join("libbad_e0511.rlib"))
            .output()
            .unwrap();
        assert!(!out.status.success(), "expected E0511 errors");
        let stderr = String::from_utf8_lossy(&out.stderr);
        let e0511_count = stderr.matches("error[E0511]").count();
        assert_eq!(e0511_count, 14, "expected 14 E0511 diagnostics, got {e0511_count}:\n{stderr}");
        assert!(
            !stderr.contains("panicked at")
                && !stderr.contains("internal compiler error")
                && !stderr.contains("verifier error"),
            "{stderr}"
        );

        // 2. Runtime correctness of float `simd_rem` and integer `simd_funnel_shl` / `simd_funnel_shr`.
        let ok_rs = dir.0.join("simd_ops_ok.rs");
        let ok_bin = exe_path(&dir.0, "simd_ops_ok");
        std::fs::write(
            &ok_rs,
            r#"
#![feature(repr_simd, core_intrinsics)]
use std::intrinsics::simd::{simd_funnel_shl, simd_funnel_shr, simd_rem};

#[repr(simd)]
#[derive(Copy, Clone)]
struct F32x4([f32; 4]);

#[repr(simd)]
#[derive(Copy, Clone)]
struct U32x4([u32; 4]);

fn main() {
    unsafe {
        let r: [f32; 4] = std::mem::transmute(simd_rem(
            F32x4([7.5, -7.5, 10.0, 5.25]),
            F32x4([2.0, 2.0, 3.0, 2.5]),
        ));
        assert_eq!(r, [1.5, -1.5, 1.0, 0.25]);

        let a = U32x4([0x1234_5678, 0xaaaa_0000, 0x0000_0001, 0xdead_beef]);
        let b = U32x4([0x9abc_def0, 0x0000_5555, 0x8000_0000, 0xcafe_babe]);
        let sh = U32x4([0, 16, 1, 8]);
        let shl: [u32; 4] = std::mem::transmute(simd_funnel_shl(a, b, sh));
        assert_eq!(shl, [0x1234_5678, 0x0000_0000, 0x0000_0003, 0xadbe_efca]);
        let shr: [u32; 4] = std::mem::transmute(simd_funnel_shr(a, b, sh));
        assert_eq!(shr, [0x9abc_def0, 0x0000_0000, 0xc000_0000, 0xefca_feba]);
    }
}
"#,
        )
        .unwrap();
        for opt in ["0", "2"] {
            let out = std::process::Command::new(&rustc)
                .arg(format!("-Zcodegen-backend={}", plugin.display()))
                .arg(format!("-Copt-level={opt}"))
                .arg("-Cprefer-dynamic=no")
                .arg(&ok_rs)
                .arg("-o")
                .arg(&ok_bin)
                .output()
                .unwrap();
            assert!(out.status.success(), "simd_ops_ok -O{opt} compile failed:\n{}", String::from_utf8_lossy(&out.stderr));
            let run = std::process::Command::new(&ok_bin).output().unwrap();
            assert!(run.status.success(), "simd_ops_ok -O{opt} run failed:\n{}", String::from_utf8_lossy(&run.stderr));
        }
    }

    #[cfg(all(unix, forge_rustc_1_102))]
    #[test]
    fn eii_functions_statics_and_used_compiler_strip_end_to_end() {
        let Some(plugin) = find_plugin_for_tests() else {
            return;
        };
        let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
        if !rustc_is_nightly(&rustc) {
            return;
        }
        let dir = test_temp_dir("eii-and-used-compiler");

        // 1. EII: default fn, explicit override, #[track_caller], and static same-address.
        let eii_rs = dir.0.join("eii.rs");
        let eii_bin = exe_path(&dir.0, "eii");
        std::fs::write(
            &eii_rs,
            r#"
#![feature(extern_item_impls)]
use std::panic::Location;

#[eii(fn_def)]
pub fn call_def(x: u64) -> u64 { x + 1 }

#[track_caller]
#[eii(fn_ov)]
pub fn call_ov(x: u64) -> u64;

#[fn_ov]
fn impl_ov(x: u64) -> u64 {
    assert!(Location::caller().line() > 0);
    x + 10
}

#[eii(st_expl)]
static ST_DECL: u64;

#[st_expl]
static ST_IMPL: u64 = 77;

fn main() {
    assert_eq!(call_def(5), 6);
    assert_eq!(call_ov(5), 15);
    assert_eq!(ST_DECL, 77);
    assert_eq!(&ST_DECL as *const u64 as usize, &ST_IMPL as *const u64 as usize);
}
"#,
        )
        .unwrap();
        for opt in ["0", "2"] {
            let out = std::process::Command::new(&rustc)
                .arg(format!("-Zcodegen-backend={}", plugin.display()))
                .arg(format!("-Copt-level={opt}"))
                .arg(&eii_rs)
                .arg("-o")
                .arg(&eii_bin)
                .output()
                .unwrap();
            assert!(out.status.success(), "eii -O{opt} compile failed:\n{}", String::from_utf8_lossy(&out.stderr));
            let run = std::process::Command::new(&eii_bin).output().unwrap();
            assert!(run.status.success(), "eii -O{opt} run failed:\n{}", String::from_utf8_lossy(&run.stderr));
        }

        // 1b. Cross-crate EII: empty weak default body in a library crate
        // overridden by a strong implementation writing `*x = 5` in a binary
        // crate at `-O2` must not fold the caller's reload to the initial `0`.
        let eii_lib_rs = dir.0.join("eii_def_lib.rs");
        let eii_rlib = dir.0.join("libeii_def_lib.rlib");
        let eii_bin_rs = dir.0.join("eii_ov_bin.rs");
        let eii_ov_bin = exe_path(&dir.0, "eii_ov");
        std::fs::write(
            &eii_lib_rs,
            r#"
#![feature(extern_item_impls)]

#[eii(on_event)]
pub fn on_event(_x: &mut u64) {}

#[inline(never)]
pub fn run_event() -> u64 {
    let mut event: u64 = 0;
    on_event(&mut event);
    event
}
"#,
        )
        .unwrap();
        std::fs::write(
            &eii_bin_rs,
            r#"
#![feature(extern_item_impls)]

#[eii_def_lib::on_event]
fn custom_on_event(x: &mut u64) {
    *x = 5;
}

fn main() {
    assert_eq!(eii_def_lib::run_event(), 5);
}
"#,
        )
        .unwrap();
        let out = std::process::Command::new(&rustc)
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .arg("--crate-type=rlib")
            .arg("--crate-name=eii_def_lib")
            .arg("-Copt-level=2")
            .arg(&eii_lib_rs)
            .arg("-o")
            .arg(&eii_rlib)
            .output()
            .unwrap();
        assert!(out.status.success(), "eii_def_lib -O2 compile failed:\n{}", String::from_utf8_lossy(&out.stderr));
        let out = std::process::Command::new(&rustc)
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .arg("-Copt-level=2")
            .arg("--extern")
            .arg(format!("eii_def_lib={}", eii_rlib.display()))
            .arg(&eii_bin_rs)
            .arg("-o")
            .arg(&eii_ov_bin)
            .output()
            .unwrap();
        assert!(out.status.success(), "eii_ov_bin -O2 compile failed:\n{}", String::from_utf8_lossy(&out.stderr));
        let run = std::process::Command::new(&eii_ov_bin).output().unwrap();
        assert!(run.status.success(), "eii_ov_bin -O2 run failed:\n{}", String::from_utf8_lossy(&run.stderr));

        // 2. #[used(compiler)] + unused #[no_mangle] referencing an undefined symbol must GC-strip cleanly.
        let strip_rs = dir.0.join("strip.rs");
        let strip_bin = exe_path(&dir.0, "strip");
        std::fs::write(
            &strip_rs,
            r#"
#![feature(used_with_arg)]

unsafe extern "C" {
    unsafe static FORGE_SHOULD_BE_STRIPPED_UNDEF: usize;
}

#[unsafe(no_mangle)]
pub unsafe fn unused_no_mangle_fn() -> usize {
    unsafe { FORGE_SHOULD_BE_STRIPPED_UNDEF }
}

#[used(compiler)]
pub static UNUSED_COMPILER_USED: unsafe fn() -> usize = || unsafe { FORGE_SHOULD_BE_STRIPPED_UNDEF };

fn main() {}
"#,
        )
        .unwrap();
        let out = std::process::Command::new(&rustc)
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .arg("--edition=2024")
            .arg(&strip_rs)
            .arg("-o")
            .arg(&strip_bin)
            .output()
            .unwrap();
        assert!(out.status.success(), "strip compile failed:\n{}", String::from_utf8_lossy(&out.stderr));
        let run = std::process::Command::new(&strip_bin).output().unwrap();
        assert!(run.status.success(), "strip run failed:\n{}", String::from_utf8_lossy(&run.stderr));
    }

    #[cfg(forge_rustc_1_102)]
    #[test]
    fn nightly_sub_8byte_simd_gather_and_e0511_parity() {
        let Some(plugin) = find_plugin_for_tests() else {
            return;
        };
        let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
        if !rustc_is_nightly(&rustc) {
            return;
        }
        let dir = test_temp_dir("simd-sub8-e0511");

        // 1. Sub-8-byte SIMD vectors (1-, 2-, and 4-byte, including 3-lane padded
        //    vectors and 4-byte masks in `simd_gather`/`simd_scatter`) across ABI
        //    boundaries at -O0 and -O2.
        let simd_rs = dir.0.join("sub8_simd.rs");
        let simd_bin = exe_path(&dir.0, "sub8_simd");
        std::fs::write(
            &simd_rs,
            r#"
#![feature(repr_simd, core_intrinsics)]
use std::intrinsics::simd::*;

#[repr(simd)]
#[derive(Copy, Clone)]
struct U8x1([u8; 1]);

#[repr(simd)]
#[derive(Copy, Clone)]
struct U8x2([u8; 2]);

#[repr(simd)]
#[derive(Copy, Clone)]
struct I8x3([i8; 3]);

#[repr(simd)]
#[derive(Copy, Clone)]
struct I16x3([i16; 3]);

#[repr(simd)]
#[derive(Copy, Clone)]
struct I8x4([i8; 4]);

#[repr(simd)]
#[derive(Copy, Clone)]
struct U16x2([u16; 2]);

#[repr(simd)]
#[derive(Copy, Clone)]
struct U32x1([u32; 1]);

#[repr(simd)]
#[derive(Copy, Clone)]
struct Usize4([usize; 4]);

#[repr(simd)]
#[derive(Copy, Clone)]
struct Ptr4([*const usize; 4]);

#[repr(simd)]
#[derive(Copy, Clone)]
struct MutPtr4([*mut usize; 4]);

#[repr(simd)]
#[derive(Copy, Clone)]
struct Idx2([u32; 2]);

#[repr(simd)]
#[derive(Copy, Clone)]
struct Idx4([u32; 4]);

#[inline(never)]
unsafe fn roundtrip_1(a: U8x1) -> U8x1 {
    simd_add(a, simd_splat(7u8))
}

#[inline(never)]
unsafe fn roundtrip_2(a: U8x2, b: U8x2) -> U8x2 {
    const IDX: Idx2 = Idx2([0, 3]);
    simd_shuffle(a, b, IDX)
}

#[inline(never)]
unsafe fn roundtrip_4(mask: I8x4, a: I8x4, b: I8x4) -> I8x4 {
    let sel = simd_select(mask, a, b);
    const IDX: Idx4 = Idx4([3, 2, 1, 0]);
    simd_shuffle(sel, b, IDX)
}

fn main() {
    unsafe {
        let r1: [u8; 1] = std::mem::transmute(roundtrip_1(U8x1([35])));
        assert_eq!(r1, [42]);

        let r2: [u8; 2] = std::mem::transmute(roundtrip_2(U8x2([10, 11]), U8x2([12, 13])));
        assert_eq!(r2, [10, 13]);

        let c3: I16x3 = simd_cast(I8x3([10, -3, -9]));
        let c3_lanes = [
            simd_extract::<_, i16>(c3, 0),
            simd_extract::<_, i16>(c3, 1),
            simd_extract::<_, i16>(c3, 2),
        ];
        assert_eq!(c3_lanes, [10, -3, -9]);

        let mask = I8x4([-1, 0, -1, 0]);
        let r4 = roundtrip_4(mask, I8x4([1, 2, 3, 4]), I8x4([10, 20, 30, 40]));
        let r4_arr: [i8; 4] = std::mem::transmute(r4);
        assert_eq!(r4_arr, [40, 3, 20, 1]);
        assert_eq!(simd_reduce_min::<_, i8>(r4), 1);
        assert_eq!(simd_reduce_max::<_, i8>(r4), 40);

        let sp1: U32x1 = simd_splat(123u32);
        let sp1_c: U32x1 = const { simd_splat(123u32) };
        assert_eq!(simd_extract::<_, u32>(sp1, 0), simd_extract::<_, u32>(sp1_c, 0));

        let sw: [u16; 2] = std::mem::transmute(simd_bswap(U16x2([0x1234, 0xabcd])));
        assert_eq!(sw, [0x3412, 0xcdab]);

        // simd_gather / simd_scatter with 4-byte mask (`I8x4`) and usize lanes.
        let src: [usize; 4] = [10, 11, 12, 13];
        let ptrs = Ptr4(std::array::from_fn(|i| src.as_ptr().add(i)));
        let def = Usize4([90, 91, 92, 93]);
        let g: [usize; 4] = std::mem::transmute(simd_gather(def, ptrs, mask));
        assert_eq!(g, [10, 91, 12, 93]);

        let mut dst: [usize; 4] = [0; 4];
        let mptrs = MutPtr4(std::array::from_fn(|i| dst.as_mut_ptr().add(i)));
        simd_scatter(Usize4([100, 101, 102, 103]), mptrs, mask);
        assert_eq!(dst, [100, 0, 102, 0]);
    }
}
"#,
        )
        .unwrap();
        for opt in ["0", "2"] {
            let out = std::process::Command::new(&rustc)
                .arg(format!("-Zcodegen-backend={}", plugin.display()))
                .arg(format!("-Copt-level={opt}"))
                .arg("-Cprefer-dynamic=no")
                .arg(&simd_rs)
                .arg("-o")
                .arg(&simd_bin)
                .output()
                .unwrap();
            assert!(out.status.success(), "sub8_simd -O{opt} compile failed:\n{}", String::from_utf8_lossy(&out.stderr));
            let run = std::process::Command::new(&simd_bin).output().unwrap();
            assert!(run.status.success(), "sub8_simd -O{opt} run failed:\n{}", String::from_utf8_lossy(&run.stderr));
        }

        // 2. Atomic RMW mismatched rhs, atomic_{max,min,umax,umin} signedness, and
        //    float simd_reduce_{min,max} all emit E0511 cleanly.
        let bad_rs = dir.0.join("bad_e0511_parity.rs");
        std::fs::write(
            &bad_rs,
            r#"
#![feature(repr_simd, core_intrinsics)]
#![allow(warnings)]
#![crate_type = "rlib"]
use std::intrinsics::{self, AtomicOrdering::Relaxed};
use std::intrinsics::simd::{simd_reduce_max, simd_reduce_min};

#[repr(simd)]
#[derive(Copy, Clone)]
pub struct F32x4(pub [f32; 4]);

pub unsafe fn check_e0511_parity(
    u: *mut u32,
    i: *mut i32,
    p: *mut *mut u8,
    f: F32x4,
) {
    let _ = intrinsics::atomic_xadd::<u32, u8, { Relaxed }>(u, 1);
    let _ = intrinsics::atomic_xsub::<*mut u8, u32, { Relaxed }>(p, 1);
    let _ = intrinsics::atomic_and::<u32, u16, { Relaxed }>(u, 1);
    let _ = intrinsics::atomic_nand::<*mut u8, isize, { Relaxed }>(p, 1);
    let _ = intrinsics::atomic_or::<u32, i32, { Relaxed }>(u, 1);
    let _ = intrinsics::atomic_xor::<*mut u8, *mut u8, { Relaxed }>(p, core::ptr::null_mut());
    let _ = intrinsics::atomic_max::<u32, { Relaxed }>(u, 1);
    let _ = intrinsics::atomic_min::<*mut u8, { Relaxed }>(p, core::ptr::null_mut());
    let _ = intrinsics::atomic_umax::<i32, { Relaxed }>(i, 1);
    let _ = intrinsics::atomic_umin::<*mut u8, { Relaxed }>(p, core::ptr::null_mut());
    let _: f32 = simd_reduce_min(f);
    let _: f32 = simd_reduce_max(f);
}
"#,
        )
        .unwrap();
        let out = std::process::Command::new(&rustc)
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .arg(&bad_rs)
            .arg("-o")
            .arg(dir.0.join("libbad_e0511_parity.rlib"))
            .output()
            .unwrap();
        assert!(!out.status.success(), "expected E0511 errors");
        let stderr = String::from_utf8_lossy(&out.stderr);
        let e0511_count = stderr.matches("error[E0511]").count();
        assert_eq!(e0511_count, 12, "expected 12 E0511 diagnostics, got {e0511_count}:\n{stderr}");
        assert!(
            !stderr.contains("panicked at")
                && !stderr.contains("internal compiler error")
                && !stderr.contains("bitcast between differently sized types")
                && !stderr.contains("verifier error"),
            "{stderr}"
        );

        // 3. `simd_rem` on `f128` lanes fails cleanly with a span_fatal instead of
        //    falling through to integer `Urem` on `V128`.
        let f128_rs = dir.0.join("bad_f128_rem.rs");
        std::fs::write(
            &f128_rs,
            r#"
#![feature(repr_simd, core_intrinsics, f128)]
#![allow(warnings)]
#![crate_type = "rlib"]
use std::intrinsics::simd::simd_rem;

#[repr(simd)]
#[derive(Copy, Clone)]
pub struct F128x2(pub [f128; 2]);

pub unsafe fn rem_f128(a: F128x2, b: F128x2) -> F128x2 {
    simd_rem(a, b)
}
"#,
        )
        .unwrap();
        let out = std::process::Command::new(&rustc)
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .arg(&f128_rs)
            .arg("-o")
            .arg(dir.0.join("libbad_f128_rem.rlib"))
            .output()
            .unwrap();
        assert!(!out.status.success(), "expected clean error for f128 simd_rem");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(stderr.contains("simd_rem on f128 lanes is not supported"), "{stderr}");
        assert!(
            !stderr.contains("panicked at")
                && !stderr.contains("internal compiler error")
                && !stderr.contains("verifier error"),
            "{stderr}"
        );

        // 4. Invalid SIMD local layouts preserve the local declaration span.
        let zero_rs = dir.0.join("zero_simd.rs");
        std::fs::write(
            &zero_rs,
            r#"
#![feature(repr_simd)]
#![allow(warnings)]
#[repr(simd)]
struct Simd<T, const N: usize>([T; N]);
fn main() {
    let _empty = Simd([1.0_f64; 0]);
}
"#,
        )
        .unwrap();
        let out = std::process::Command::new(&rustc)
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .arg("-Cprefer-dynamic=no")
            .arg(&zero_rs)
            .arg("-o")
            .arg(exe_path(&dir.0, "zero_simd"))
            .output()
            .unwrap();
        assert!(!out.status.success(), "expected zero-length SIMD layout error");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(stderr.contains("has zero elements"), "{stderr}");
        assert!(stderr.contains("zero_simd.rs:7:9"), "expected local span in error:\n{stderr}");
    }

    #[cfg(forge_rustc_1_102)]
    #[test]
    fn nightly_sub_8byte_simd_cross_backend_abi() {
        let Some(plugin) = find_plugin_for_tests() else {
            return;
        };
        let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
        if !rustc_is_nightly(&rustc) {
            return;
        }
        let dir = test_temp_dir("simd-sub8-cross-abi");
        let lib_rs = dir.0.join("simd_abi_lib.rs");
        let bin_rs = dir.0.join("simd_abi_bin.rs");

        std::fs::write(
            &lib_rs,
            r#"
#![crate_type = "rlib"]
#![feature(repr_simd, core_intrinsics, simd_ffi, f16)]
#![allow(warnings)]

use std::intrinsics::simd::simd_add;
use std::mem::transmute;

#[repr(simd)] #[derive(Copy, Clone)] pub struct U8x1(pub [u8; 1]);
#[repr(simd)] #[derive(Copy, Clone)] pub struct U8x2(pub [u8; 2]);
#[repr(simd)] #[derive(Copy, Clone)] pub struct I8x3(pub [i8; 3]);
#[repr(simd)] #[derive(Copy, Clone)] pub struct I8x4(pub [i8; 4]);
#[repr(simd)] #[derive(Copy, Clone)] pub struct U16x1(pub [u16; 1]);
#[repr(simd)] #[derive(Copy, Clone)] pub struct U16x2(pub [u16; 2]);
#[repr(simd)] #[derive(Copy, Clone)] pub struct I32x1(pub [i32; 1]);
#[repr(simd)] #[derive(Copy, Clone)] pub struct F32x1(pub [f32; 1]);
#[repr(simd)] #[derive(Copy, Clone)] pub struct F16x1(pub [f16; 1]);
#[repr(simd)] #[derive(Copy, Clone)] pub struct F16x2(pub [f16; 2]);
#[repr(transparent)] #[derive(Copy, Clone)] pub struct WrapI8x4(pub I8x4);
#[repr(transparent)] #[derive(Copy, Clone)] pub struct WrapI8x3(pub I8x3);

#[inline(never)] pub fn rust_u8x1(a: U8x1, b: U8x1) -> U8x1 { unsafe { simd_add(a, b) } }
#[inline(never)] pub fn rust_u8x2(a: U8x2, b: U8x2) -> U8x2 { unsafe { simd_add(a, b) } }
#[inline(never)] pub fn rust_i8x3(a: I8x3, b: I8x3) -> I8x3 { unsafe { simd_add(a, b) } }
#[inline(never)] pub fn rust_i8x4(a: I8x4, b: I8x4) -> I8x4 { unsafe { simd_add(a, b) } }
#[inline(never)] pub fn rust_u16x1(a: U16x1, b: U16x1) -> U16x1 { unsafe { simd_add(a, b) } }
#[inline(never)] pub fn rust_u16x2(a: U16x2, b: U16x2) -> U16x2 { unsafe { simd_add(a, b) } }
#[inline(never)] pub fn rust_i32x1(a: I32x1, b: I32x1) -> I32x1 { unsafe { simd_add(a, b) } }
#[inline(never)] pub fn rust_f32x1(a: F32x1, b: F32x1) -> F32x1 { unsafe { simd_add(a, b) } }
#[inline(never)] pub fn rust_f16x1(a: F16x1, b: F16x1) -> F16x1 {
    let x: [u16; 1] = unsafe { transmute(a) };
    let y: [u16; 1] = unsafe { transmute(b) };
    unsafe { transmute([x[0] ^ y[0]]) }
}
#[inline(never)] pub fn rust_f16x2(a: F16x2, b: F16x2) -> F16x2 {
    let x: [u16; 2] = unsafe { transmute(a) };
    let y: [u16; 2] = unsafe { transmute(b) };
    unsafe { transmute([x[0] ^ y[0], x[1] ^ y[1]]) }
}
#[inline(never)] pub fn rust_wrap(a: WrapI8x4, b: WrapI8x3) -> (WrapI8x4, WrapI8x3) {
    (
        WrapI8x4(unsafe { simd_add(a.0, I8x4([1, 2, 3, 4])) }),
        WrapI8x3(unsafe { simd_add(b.0, I8x3([5, 6, 7])) }),
    )
}
#[inline(never)] pub fn rust_i8x3_with_ref(a: I8x3, r: &[u64; 2], out: &mut [i8; 3]) -> u64 {
    let raw: [i8; 4] = unsafe { transmute(a) };
    *out = [raw[0].wrapping_add(1), raw[1].wrapping_add(2), raw[2].wrapping_add(3)];
    r[0] + r[1]
}

#[inline(never)] pub extern "C" fn c_u8x1(a: U8x1, b: U8x1) -> U8x1 { unsafe { simd_add(a, b) } }
#[inline(never)] pub extern "C" fn c_u8x2(a: U8x2, b: U8x2) -> U8x2 { unsafe { simd_add(a, b) } }
#[inline(never)] pub extern "C" fn c_i8x3(a: I8x3, b: I8x3) -> I8x3 { unsafe { simd_add(a, b) } }
#[inline(never)] pub extern "C" fn c_i8x4(a: I8x4, b: I8x4) -> I8x4 { unsafe { simd_add(a, b) } }
#[inline(never)] pub extern "C" fn c_u16x1(a: U16x1, b: U16x1) -> U16x1 { unsafe { simd_add(a, b) } }
#[inline(never)] pub extern "C" fn c_u16x2(a: U16x2, b: U16x2) -> U16x2 { unsafe { simd_add(a, b) } }
#[inline(never)] pub extern "C" fn c_i32x1(a: I32x1, b: I32x1) -> I32x1 { unsafe { simd_add(a, b) } }
#[inline(never)] pub extern "C" fn c_f32x1(a: F32x1, b: F32x1) -> F32x1 { unsafe { simd_add(a, b) } }
#[inline(never)] pub extern "C" fn c_f16x1(a: F16x1, b: F16x1) -> F16x1 { rust_f16x1(a, b) }
#[inline(never)] pub extern "C" fn c_f16x2(a: F16x2, b: F16x2) -> F16x2 { rust_f16x2(a, b) }

#[inline(never)] pub fn stack_u8x1(
    a0: U8x1, _a1: U8x1, _a2: U8x1, _a3: U8x1, _a4: U8x1, _a5: U8x1, _a6: U8x1, a7: U8x1, s0: U8x1, s1: U8x1,
) -> U8x1 { unsafe { simd_add(simd_add(simd_add(a0, a7), s0), s1) } }
#[inline(never)] pub fn stack_u8x2(
    a0: U8x2, _a1: U8x2, _a2: U8x2, _a3: U8x2, _a4: U8x2, _a5: U8x2, _a6: U8x2, a7: U8x2, s0: U8x2, s1: U8x2,
) -> U8x2 { unsafe { simd_add(simd_add(simd_add(a0, a7), s0), s1) } }
#[inline(never)] pub fn stack_i8x3(
    a0: I8x3, _a1: I8x3, a2: I8x3, s0: I8x3, s1: I8x3,
) -> I8x3 { unsafe { simd_add(simd_add(simd_add(a0, a2), s0), s1) } }
#[inline(never)] pub fn stack_i8x4(
    a0: I8x4, _a1: I8x4, _a2: I8x4, _a3: I8x4, _a4: I8x4, _a5: I8x4, _a6: I8x4, a7: I8x4, s0: I8x4, s1: I8x4,
) -> I8x4 { unsafe { simd_add(simd_add(simd_add(a0, a7), s0), s1) } }
#[inline(never)] pub fn stack_u16x1(
    a0: U16x1, _a1: U16x1, _a2: U16x1, _a3: U16x1, _a4: U16x1, _a5: U16x1, _a6: U16x1, a7: U16x1, s0: U16x1, s1: U16x1,
) -> U16x1 { unsafe { simd_add(simd_add(simd_add(a0, a7), s0), s1) } }
#[inline(never)] pub fn stack_u16x2(
    a0: U16x2, _a1: U16x2, _a2: U16x2, _a3: U16x2, _a4: U16x2, _a5: U16x2, _a6: U16x2, a7: U16x2, s0: U16x2, s1: U16x2,
) -> U16x2 { unsafe { simd_add(simd_add(simd_add(a0, a7), s0), s1) } }
#[inline(never)] pub fn stack_i32x1(
    a0: I32x1, _a1: I32x1, _a2: I32x1, _a3: I32x1, _a4: I32x1, _a5: I32x1, _a6: I32x1, a7: I32x1, s0: I32x1, s1: I32x1,
) -> I32x1 { unsafe { simd_add(simd_add(simd_add(a0, a7), s0), s1) } }
#[inline(never)] pub fn stack_f32x1(
    a0: F32x1, _a1: F32x1, _a2: F32x1, _a3: F32x1, _a4: F32x1, _a5: F32x1, _a6: F32x1, a7: F32x1, s0: F32x1, s1: F32x1,
) -> F32x1 { unsafe { simd_add(simd_add(simd_add(a0, a7), s0), s1) } }
#[inline(never)] pub fn stack_f16x1(
    a0: F16x1, _a1: F16x1, _a2: F16x1, _a3: F16x1, _a4: F16x1, _a5: F16x1, _a6: F16x1, a7: F16x1, s0: F16x1, s1: F16x1,
) -> F16x1 { rust_f16x1(rust_f16x1(rust_f16x1(a0, a7), s0), s1) }
#[inline(never)] pub fn stack_f16x2(
    a0: F16x2, _a1: F16x2, _a2: F16x2, _a3: F16x2, _a4: F16x2, _a5: F16x2, _a6: F16x2, a7: F16x2, s0: F16x2, s1: F16x2,
) -> F16x2 { rust_f16x2(rust_f16x2(rust_f16x2(a0, a7), s0), s1) }

#[inline(never)] pub extern "C" fn mixed_stack(
    _g0: u64, _g1: u64, _g2: u64, _g3: u64, _g4: u64, _g5: u64, _g6: u64, _g7: u64,
    _v0: F32x1, _v1: F32x1, _v2: F32x1, _v3: F32x1, _v4: F32x1, _v5: F32x1, _v6: F32x1, _v7: F32x1,
    tag0: u8, s_u8x1: U8x1, tag1: u8, s_f16x1: F16x1, tag2: u8, s_i8x4: I8x4, tag3: u8, s_u8x2: U8x2,
) -> u64 {
    let b1: [u8; 1] = unsafe { transmute(s_u8x1) };
    let h1: [u16; 1] = unsafe { transmute(s_f16x1) };
    let b4: [u8; 4] = unsafe { transmute(s_i8x4) };
    let b2: [u8; 2] = unsafe { transmute(s_u8x2) };
    (tag0 as u64)
        + ((b1[0] as u64) << 8)
        + ((tag1 as u64) << 16)
        + ((h1[0] as u64) << 24)
        + ((tag2 as u64) << 40)
        + ((b4[0] as u64 + b4[1] as u64 + b4[2] as u64 + b4[3] as u64) << 48)
        + ((tag3 as u64 + b2[0] as u64 + b2[1] as u64) << 56)
}

#[inline(never)] pub fn invoke_rust_cb(
    cb_u8x2: fn(U8x2, U8x2) -> U8x2,
    cb_i8x3: fn(I8x3, I8x3) -> I8x3,
    cb_i8x4: fn(I8x4, I8x4) -> I8x4,
    cb_u16x2: fn(U16x2, U16x2) -> U16x2,
    cb_f32x1: fn(F32x1, F32x1) -> F32x1,
    cb_f16x1: fn(F16x1, F16x1) -> F16x1,
    cb_f16x2: fn(F16x2, F16x2) -> F16x2,
    a2: U8x2, b2: U8x2,
    a3: I8x3, b3: I8x3,
    a4: I8x4, b4: I8x4,
    au16: U16x2, bu16: U16x2,
    af32: F32x1, bf32: F32x1,
    af16: F16x1, bf16: F16x1,
    af16_2: F16x2, bf16_2: F16x2,
) -> (U8x2, I8x3, I8x4, U16x2, F32x1, F16x1, F16x2) {
    (
        cb_u8x2(a2, b2),
        cb_i8x3(a3, b3),
        cb_i8x4(a4, b4),
        cb_u16x2(au16, bu16),
        cb_f32x1(af32, bf32),
        cb_f16x1(af16, bf16),
        cb_f16x2(af16_2, bf16_2),
    )
}

#[inline(never)] pub extern "C" fn invoke_c_cb(
    cb_i8x4: extern "C" fn(I8x4, I8x4) -> I8x4,
    cb_i8x3: extern "C" fn(I8x3, I8x3) -> I8x3,
    a4: I8x4, b4: I8x4,
    a3: I8x3, b3: I8x3,
    out4: *mut I8x4,
    out3: *mut I8x3,
) {
    unsafe {
        *out4 = cb_i8x4(a4, b4);
        *out3 = cb_i8x3(a3, b3);
    }
}
"#,
        )
        .unwrap();

        std::fs::write(
            &bin_rs,
            r#"
#![feature(repr_simd, core_intrinsics, simd_ffi, f16)]
#![allow(warnings)]

extern crate simd_abi_lib;
use simd_abi_lib::*;
use std::intrinsics::simd::simd_add;
use std::mem::transmute;

fn cb_u8x2(a: U8x2, b: U8x2) -> U8x2 { unsafe { simd_add(a, b) } }
fn cb_i8x3(a: I8x3, b: I8x3) -> I8x3 { unsafe { simd_add(a, b) } }
fn cb_i8x4(a: I8x4, b: I8x4) -> I8x4 { unsafe { simd_add(a, b) } }
fn cb_u16x2(a: U16x2, b: U16x2) -> U16x2 { unsafe { simd_add(a, b) } }
fn cb_f32x1(a: F32x1, b: F32x1) -> F32x1 { unsafe { simd_add(a, b) } }
fn cb_f16x1(a: F16x1, b: F16x1) -> F16x1 {
    let x: [u16; 1] = unsafe { transmute(a) };
    let y: [u16; 1] = unsafe { transmute(b) };
    unsafe { transmute([x[0] ^ y[0]]) }
}
fn cb_f16x2(a: F16x2, b: F16x2) -> F16x2 {
    let x: [u16; 2] = unsafe { transmute(a) };
    let y: [u16; 2] = unsafe { transmute(b) };
    unsafe { transmute([x[0] ^ y[0], x[1] ^ y[1]]) }
}
extern "C" fn c_cb_i8x4(a: I8x4, b: I8x4) -> I8x4 { unsafe { simd_add(a, b) } }
extern "C" fn c_cb_i8x3(a: I8x3, b: I8x3) -> I8x3 { unsafe { simd_add(a, b) } }

fn i8x3_lanes(v: I8x3) -> [i8; 3] {
    let raw: [i8; 4] = unsafe { transmute(v) };
    [raw[0], raw[1], raw[2]]
}

fn main() {
    unsafe {
        assert_eq!(transmute::<U8x1, [u8; 1]>(rust_u8x1(U8x1([10]), U8x1([32]))), [42]);
        assert_eq!(transmute::<U8x2, [u8; 2]>(rust_u8x2(U8x2([10, 200]), U8x2([3, 50]))), [13, 250]);
        assert_eq!(i8x3_lanes(rust_i8x3(I8x3([10, -20, 30]), I8x3([1, 2, 3]))), [11, -18, 33]);
        assert_eq!(transmute::<I8x4, [i8; 4]>(rust_i8x4(I8x4([10, 20, 30, 40]), I8x4([1, 2, 3, 4]))), [11, 22, 33, 44]);
        assert_eq!(transmute::<U16x1, [u16; 1]>(rust_u16x1(U16x1([0x1234]), U16x1([0x1111]))), [0x2345]);
        assert_eq!(transmute::<U16x2, [u16; 2]>(rust_u16x2(U16x2([0x1234, 0x5678]), U16x2([1, 2]))), [0x1235, 0x567a]);
        assert_eq!(transmute::<I32x1, [i32; 1]>(rust_i32x1(I32x1([0x1234_5678]), I32x1([-8]))), [0x1234_5670]);
        assert_eq!(transmute::<F32x1, [f32; 1]>(rust_f32x1(F32x1([1.5]), F32x1([2.25]))), [3.75]);
        assert_eq!(
            transmute::<F16x1, [u16; 1]>(rust_f16x1(transmute([0x3c00u16]), transmute([0x0f0fu16]))),
            [0x3c00 ^ 0x0f0f]
        );
        assert_eq!(
            transmute::<F16x2, [u16; 2]>(rust_f16x2(transmute([0x3c00u16, 0x4000u16]), transmute([0x0f0fu16, 0x00ffu16]))),
            [0x3c00 ^ 0x0f0f, 0x4000 ^ 0x00ff]
        );

        let (w4, w3) = rust_wrap(WrapI8x4(I8x4([10, 20, 30, 40])), WrapI8x3(I8x3([1, 2, 3])));
        assert_eq!(transmute::<WrapI8x4, [i8; 4]>(w4), [11, 22, 33, 44]);
        assert_eq!(i8x3_lanes(w3.0), [6, 8, 10]);

        let mut out3 = [0i8; 3];
        assert_eq!(rust_i8x3_with_ref(I8x3([5, -10, 20]), &[1000, 234], &mut out3), 1234);
        assert_eq!(out3, [6, -8, 23]);

        assert_eq!(transmute::<U8x1, [u8; 1]>(c_u8x1(U8x1([10]), U8x1([32]))), [42]);
        assert_eq!(transmute::<U8x2, [u8; 2]>(c_u8x2(U8x2([10, 200]), U8x2([3, 50]))), [13, 250]);
        assert_eq!(i8x3_lanes(c_i8x3(I8x3([10, -20, 30]), I8x3([1, 2, 3]))), [11, -18, 33]);
        assert_eq!(transmute::<I8x4, [i8; 4]>(c_i8x4(I8x4([10, 20, 30, 40]), I8x4([1, 2, 3, 4]))), [11, 22, 33, 44]);
        assert_eq!(transmute::<U16x1, [u16; 1]>(c_u16x1(U16x1([0x1234]), U16x1([0x1111]))), [0x2345]);
        assert_eq!(transmute::<U16x2, [u16; 2]>(c_u16x2(U16x2([0x1234, 0x5678]), U16x2([1, 2]))), [0x1235, 0x567a]);
        assert_eq!(transmute::<I32x1, [i32; 1]>(c_i32x1(I32x1([0x1234_5678]), I32x1([-8]))), [0x1234_5670]);
        assert_eq!(transmute::<F32x1, [f32; 1]>(c_f32x1(F32x1([1.5]), F32x1([2.25]))), [3.75]);
        assert_eq!(
            transmute::<F16x1, [u16; 1]>(c_f16x1(transmute([0x3c00u16]), transmute([0x0f0fu16]))),
            [0x3c00 ^ 0x0f0f]
        );
        assert_eq!(
            transmute::<F16x2, [u16; 2]>(c_f16x2(transmute([0x3c00u16, 0x4000u16]), transmute([0x0f0fu16, 0x00ffu16]))),
            [0x3c00 ^ 0x0f0f, 0x4000 ^ 0x00ff]
        );

        assert_eq!(
            transmute::<U8x1, [u8; 1]>(stack_u8x1(
                U8x1([1]), U8x1([0]), U8x1([0]), U8x1([0]), U8x1([0]), U8x1([0]), U8x1([0]), U8x1([2]),
                U8x1([30]), U8x1([40]),
            )),
            [73]
        );
        assert_eq!(
            transmute::<U8x2, [u8; 2]>(stack_u8x2(
                U8x2([1, 2]), U8x2([0, 0]), U8x2([0, 0]), U8x2([0, 0]), U8x2([0, 0]), U8x2([0, 0]), U8x2([0, 0]), U8x2([3, 4]),
                U8x2([10, 20]), U8x2([30, 40]),
            )),
            [44, 66]
        );
        assert_eq!(
            i8x3_lanes(stack_i8x3(
                I8x3([1, 2, 3]), I8x3([99, 99, 99]), I8x3([4, 5, 6]), I8x3([10, 20, 30]), I8x3([40, 50, 60]),
            )),
            [55, 77, 99]
        );
        assert_eq!(
            transmute::<I8x4, [i8; 4]>(stack_i8x4(
                I8x4([1, 2, 3, 4]), I8x4([0; 4]), I8x4([0; 4]), I8x4([0; 4]), I8x4([0; 4]), I8x4([0; 4]), I8x4([0; 4]), I8x4([5, 6, 7, 8]),
                I8x4([10, 20, 30, 40]), I8x4([10, 10, 10, 10]),
            )),
            [26, 38, 50, 62]
        );
        assert_eq!(
            transmute::<U16x1, [u16; 1]>(stack_u16x1(
                U16x1([1]), U16x1([0]), U16x1([0]), U16x1([0]), U16x1([0]), U16x1([0]), U16x1([0]), U16x1([2]),
                U16x1([300]), U16x1([400]),
            )),
            [703]
        );
        assert_eq!(
            transmute::<U16x2, [u16; 2]>(stack_u16x2(
                U16x2([1, 2]), U16x2([0, 0]), U16x2([0, 0]), U16x2([0, 0]), U16x2([0, 0]), U16x2([0, 0]), U16x2([0, 0]), U16x2([3, 4]),
                U16x2([100, 200]), U16x2([300, 400]),
            )),
            [404, 606]
        );
        assert_eq!(
            transmute::<I32x1, [i32; 1]>(stack_i32x1(
                I32x1([1]), I32x1([0]), I32x1([0]), I32x1([0]), I32x1([0]), I32x1([0]), I32x1([0]), I32x1([2]),
                I32x1([1000]), I32x1([2000]),
            )),
            [3003]
        );
        assert_eq!(
            transmute::<F32x1, [f32; 1]>(stack_f32x1(
                F32x1([1.0]), F32x1([0.0]), F32x1([0.0]), F32x1([0.0]), F32x1([0.0]), F32x1([0.0]), F32x1([0.0]), F32x1([2.5]),
                F32x1([10.0]), F32x1([20.25]),
            )),
            [33.75]
        );
        assert_eq!(
            transmute::<F16x1, [u16; 1]>(stack_f16x1(
                transmute([0x0001u16]), transmute([0u16]), transmute([0u16]), transmute([0u16]),
                transmute([0u16]), transmute([0u16]), transmute([0u16]), transmute([0x0020u16]),
                transmute([0x0300u16]), transmute([0x4000u16]),
            )),
            [0x4321]
        );
        assert_eq!(
            transmute::<F16x2, [u16; 2]>(stack_f16x2(
                transmute([0x0001u16, 0x0002u16]), transmute([0u16, 0]), transmute([0u16, 0]), transmute([0u16, 0]),
                transmute([0u16, 0]), transmute([0u16, 0]), transmute([0u16, 0]), transmute([0x0010u16, 0x0020u16]),
                transmute([0x0100u16, 0x0200u16]), transmute([0x1000u16, 0x2000u16]),
            )),
            [0x1111, 0x2222]
        );

        let mixed = mixed_stack(
            0, 1, 2, 3, 4, 5, 6, 7,
            F32x1([0.0]), F32x1([0.0]), F32x1([0.0]), F32x1([0.0]), F32x1([0.0]), F32x1([0.0]), F32x1([0.0]), F32x1([0.0]),
            0x11, U8x1([0x22]), 0x33, transmute([0x5544u16]), 0x66, I8x4([1, 2, 3, 4]), 0x07, U8x2([0x10, 0x20]),
        );
        let expected_mixed = 0x11u64
            + (0x22u64 << 8)
            + (0x33u64 << 16)
            + (0x5544u64 << 24)
            + (0x66u64 << 40)
            + (10u64 << 48)
            + ((0x07u64 + 0x10 + 0x20) << 56);
        assert_eq!(mixed, expected_mixed);

        let (r2, r3, r4, ru16, rf32, rf16, rf16_2) = invoke_rust_cb(
            cb_u8x2, cb_i8x3, cb_i8x4, cb_u16x2, cb_f32x1, cb_f16x1, cb_f16x2,
            U8x2([5, 6]), U8x2([7, 8]),
            I8x3([1, -2, 3]), I8x3([10, 20, 30]),
            I8x4([10, 20, 30, 40]), I8x4([1, 2, 3, 4]),
            U16x2([100, 200]), U16x2([5, 6]),
            F32x1([2.5]), F32x1([4.25]),
            transmute([0x1234u16]), transmute([0x00ffu16]),
            transmute([0x1234u16, 0x5678u16]), transmute([0x00ffu16, 0xff00u16]),
        );
        assert_eq!(transmute::<U8x2, [u8; 2]>(r2), [12, 14]);
        assert_eq!(i8x3_lanes(r3), [11, 18, 33]);
        assert_eq!(transmute::<I8x4, [i8; 4]>(r4), [11, 22, 33, 44]);
        assert_eq!(transmute::<U16x2, [u16; 2]>(ru16), [105, 206]);
        assert_eq!(transmute::<F32x1, [f32; 1]>(rf32), [6.75]);
        assert_eq!(transmute::<F16x1, [u16; 1]>(rf16), [0x1234 ^ 0x00ff]);
        assert_eq!(transmute::<F16x2, [u16; 2]>(rf16_2), [0x1234 ^ 0x00ff, 0x5678 ^ 0xff00]);

        let mut c_out4 = I8x4([0; 4]);
        let mut c_out3 = I8x3([0; 3]);
        invoke_c_cb(
            c_cb_i8x4, c_cb_i8x3,
            I8x4([1, 2, 3, 4]), I8x4([10, 20, 30, 40]),
            I8x3([5, 6, 7]), I8x3([1, 2, 3]),
            &mut c_out4, &mut c_out3,
        );
        assert_eq!(transmute::<I8x4, [i8; 4]>(c_out4), [11, 22, 33, 44]);
        assert_eq!(i8x3_lanes(c_out3), [6, 8, 10]);
    }
}
"#,
        )
        .unwrap();

        for opt in ["0", "2"] {
            for forge_is_bin in [true, false] {
                let tag = format!("o{opt}_{}", if forge_is_bin { "llvm_lib_forge_bin" } else { "forge_lib_llvm_bin" });
                let rlib = dir.0.join(format!("libsimd_abi_lib_{tag}.rlib"));
                let bin = exe_path(&dir.0, &format!("simd_abi_bin_{tag}"));

                let mut lib_cmd = std::process::Command::new(&rustc);
                if !forge_is_bin {
                    lib_cmd.arg(format!("-Zcodegen-backend={}", plugin.display()));
                }
                let out = lib_cmd
                    .arg("--edition=2021")
                    .arg(format!("-Copt-level={opt}"))
                    .arg(&lib_rs)
                    .arg("-o")
                    .arg(&rlib)
                    .output()
                    .unwrap();
                assert!(out.status.success(), "{tag} lib compile failed:\n{}", String::from_utf8_lossy(&out.stderr));

                let mut bin_cmd = std::process::Command::new(&rustc);
                if forge_is_bin {
                    bin_cmd.arg(format!("-Zcodegen-backend={}", plugin.display()));
                }
                let out = bin_cmd
                    .arg("--edition=2021")
                    .arg(format!("-Copt-level={opt}"))
                    .arg("-Cprefer-dynamic=no")
                    .arg("--extern")
                    .arg(format!("simd_abi_lib={}", rlib.display()))
                    .arg(&bin_rs)
                    .arg("-o")
                    .arg(&bin)
                    .output()
                    .unwrap();
                assert!(out.status.success(), "{tag} bin compile failed:\n{}", String::from_utf8_lossy(&out.stderr));

                let run = std::process::Command::new(&bin).output().unwrap();
                assert!(
                    run.status.success(),
                    "{tag} run failed:\nstdout:\n{}\nstderr:\n{}",
                    String::from_utf8_lossy(&run.stdout),
                    String::from_utf8_lossy(&run.stderr)
                );
            }
        }
    }

    #[test]
    fn black_box_large_value_uses_one_stack_slot() {
        let Some(plugin) = find_plugin_for_tests() else {
            return;
        };
        let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
        let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/rust/black_box_large.rs");
        let dir = test_temp_dir("black-box-large");
        let bin = exe_path(&dir.0, "deep");
        for opt in ["1", "2", "3", "s"] {
            let out = std::process::Command::new(&rustc)
                .env("FORGE_NO_LLVM_FALLBACK", "1")
                .arg(format!("-Zcodegen-backend={}", plugin.display()))
                .arg(format!("-Copt-level={opt}"))
                .arg("--edition=2024")
                .arg(&src)
                .arg("-o")
                .arg(&bin)
                .output()
                .unwrap();
            assert!(
                out.status.success(),
                "rustc -O{opt}: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            let run = std::process::Command::new(&bin).output().unwrap();
            assert!(
                run.status.success(),
                "-O{opt}: {}",
                String::from_utf8_lossy(&run.stderr)
            );
            assert_eq!(
                String::from_utf8_lossy(&run.stdout).trim(),
                "3240",
                "-O{opt}"
            );
        }
    }

    /// `become` is a jump at every optimization level: each chain of
    /// `tests/rust/explicit_tail_calls.rs` is a million calls deep. Upstream
    /// `tests/ui/explicit-tail-calls/recursion-etc.rs` overflowed the stack
    /// at opt-level 0, where the call and its return sat in two blocks.
    #[cfg(forge_rustc_1_102)]
    #[test]
    fn explicit_tail_calls_run_in_constant_stack() {
        let Some(plugin) = find_plugin_for_tests() else {
            return;
        };
        let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
        if !rustc_is_nightly(&rustc) {
            return;
        }
        let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/rust/explicit_tail_calls.rs");
        let dir = test_temp_dir("explicit-tail-calls");
        for opt in ["0", "1", "2", "3"] {
            let bin = exe_path(&dir.0, &format!("tail_O{opt}"));
            let out = std::process::Command::new(&rustc)
                .arg(format!("-Zcodegen-backend={}", plugin.display()))
                .arg(format!("-Copt-level={opt}"))
                .arg(&src)
                .arg("-o")
                .arg(&bin)
                .output()
                .unwrap();
            assert!(out.status.success(), "rustc -O{opt} failed:\n{}", String::from_utf8_lossy(&out.stderr));
            let run = std::process::Command::new(&bin).output().unwrap();
            assert!(run.status.success(), "binary -O{opt} failed:\n{}", String::from_utf8_lossy(&run.stderr));
            assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "ok", "-O{opt}");
        }
    }

    /// The addresses of two locals whose scopes ended are two integers:
    /// every way of comparing them gives one answer. Upstream
    /// `tests/ui/codegen/equal-pointers-unequal` (known bug
    /// rust-lang/rust#107975) passes only when the compiler folds `a == b`
    /// to `false` and then gives both locals one address.
    #[test]
    fn local_addresses_compare_consistently() {
        let Some(plugin) = find_plugin_for_tests() else {
            return;
        };
        let dir = test_temp_dir("local-addresses");
        let rs = dir.0.join("t.rs");
        std::fs::write(
            &rs,
            r#"
use std::hint::black_box;
use std::ptr;

#[inline(never)]
fn cmp(a: usize, b: usize) -> bool {
    a == b
}

#[inline(always)]
fn cmp_in(a: usize, b: usize) -> bool {
    a == b
}

macro_rules! agree {
    ($v:ident => $addr:expr) => {{
        let a: usize = {
            let $v = 0u8;
            $addr
        };
        let b: usize = {
            let $v = 0u8;
            $addr
        };
        let equal = cmp(a, b);
        assert_eq!(a == b, equal);
        assert_eq!(cmp_in(a, b), equal);
        assert_eq!(black_box(a) == black_box(b), equal);
        assert_eq!(format!("{}", a == b), equal.to_string());
        assert_eq!(format!("{a}") == format!("{b}"), equal);
        let i = b.wrapping_sub(a);
        assert_eq!(i == 0, equal);
        assert_eq!(format!("{i}") == "0", equal);
        assert_eq!(i == 0, equal);
        let table = [10u8, 20, 30, 40];
        assert_eq!(table.get(i).copied() == Some(10), equal);
    }};
}

fn main() {
    agree!(v => &v as *const u8 as usize);
    agree!(v => ptr::from_ref(&v).addr());
    agree!(v => ptr::from_ref(&v).expose_provenance());
}
"#,
        )
        .unwrap();
        let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
        for opt in ["0", "1", "2", "3"] {
            let bin = exe_path(&dir.0, &format!("t_O{opt}"));
            let out = std::process::Command::new(&rustc)
                .arg(format!("-Zcodegen-backend={}", plugin.display()))
                .arg(format!("-Copt-level={opt}"))
                .arg(&rs)
                .arg("-o")
                .arg(&bin)
                .output()
                .unwrap();
            assert!(out.status.success(), "rustc -O{opt} failed:\n{}", String::from_utf8_lossy(&out.stderr));
            let run = std::process::Command::new(&bin).output().unwrap();
            assert!(run.status.success(), "binary -O{opt} failed:\n{}", String::from_utf8_lossy(&run.stderr));
        }
    }

    #[test]
    fn wasm_relaxed_simd_follows_the_cpu_and_the_last_feature_flag() {
        let on = |cpu: &str, target: &str, cli: &str| super::wasm_relaxed_simd_requested(cpu, target.split(',').chain(cli.split(',')));
        // Off by default, and with SIMD128 alone.
        assert!(!on("generic", "", ""));
        assert!(!on("generic", "", "+simd128"));
        assert!(!on("mvp", "", ""));
        assert!(!on("lime1", "+bulk-memory,+mutable-globals", "+simd128,+tail-call"));
        // `+relaxed-simd`, in the target's features or on the command line.
        assert!(on("generic", "", "+relaxed-simd"));
        assert!(on("generic", "+relaxed-simd", ""));
        assert!(on("generic", "", " +relaxed-simd "));
        assert!(on("generic", "", "+simd128,+relaxed-simd"));
        // The `bleeding-edge` CPU has it unless it is turned off.
        assert!(on("bleeding-edge", "", ""));
        assert!(on("bleeding-edge", "", "-atomics"));
        assert!(!on("bleeding-edge", "", "-relaxed-simd"));
        assert!(!on("bleeding-edge", "", "-simd128"));
        // The last flag wins; without SIMD128 there is no relaxed SIMD.
        assert!(!on("generic", "", "+relaxed-simd,-relaxed-simd"));
        assert!(on("generic", "", "-relaxed-simd,+relaxed-simd"));
        assert!(!on("generic", "", "+relaxed-simd,-simd128"));
        assert!(on("generic", "", "-simd128,+relaxed-simd"));
        assert!(!on("generic", "+relaxed-simd", "-relaxed-simd"));
        assert!(on("generic", "+relaxed-simd", "+simd128"));
        // Other spellings are other features.
        assert!(!on("generic", "", "+relaxed_simd,+relaxed-simd128,relaxed-simd"));
    }

    /// `x86_target_config_features` with rustc's x86-64 feature implications.
    fn x86_cfg(cpu: &str, target_feature: &str, host_native: &[&str]) -> Vec<&'static str> {
        use rustc_target::spec::{Target, TargetTuple};
        let target = Target::expect_builtin(&TargetTuple::from_tuple("x86_64-unknown-linux-gnu"));
        let rust_features = target.rust_target_features();
        let implied = |feature: &str| {
            rust_features.iter().find(|&&(name, ..)| name == feature).map_or(&[][..], |&(_, _, implied)| implied)
        };
        super::x86_target_config_features(cpu, target_feature, host_native, &implied)
    }

    /// What `rustc --print=cfg -Ctarget-cpu=<cpu> -Ctarget-feature=<features>`
    /// reports with LLVM (nightly, so `x87` and `lahfsahf` included), limited to
    /// the features Forge reports.
    #[test]
    fn x86_target_config_matches_llvm() {
        let cases = [
            ("x86-64", "", "x87 fxsr sse sse2"),
            ("x86-64-v2", "", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 popcnt cmpxchg16b lahfsahf"),
            ("x86-64-v3", "", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 popcnt bmi1 bmi2 lzcnt avx avx2 fma f16c cmpxchg16b lahfsahf movbe xsave"),
            ("x86-64-v4", "", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 popcnt bmi1 bmi2 lzcnt avx avx2 avx512bw avx512dq avx512f avx512vl fma f16c cmpxchg16b lahfsahf movbe xsave"),
            ("x86-64", "+cmpxchg16b,+movbe,+f16c,+xsave", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 avx f16c cmpxchg16b movbe xsave"),
            ("x86-64-v3", "-f16c,-movbe,-cmpxchg16b,-xsave", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 popcnt bmi1 bmi2 lzcnt avx avx2 fma lahfsahf"),
            ("x86-64-v3", "-avx", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 popcnt bmi1 bmi2 lzcnt cmpxchg16b lahfsahf movbe xsave"),
            ("x86-64-v3", "-sse4.2", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 popcnt bmi1 bmi2 lzcnt cmpxchg16b lahfsahf movbe xsave"),
            ("x86-64-v3", "-sse3", "x87 fxsr sse sse2 popcnt bmi1 bmi2 lzcnt cmpxchg16b lahfsahf movbe xsave"),
            ("x86-64-v3", "-xsave", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 popcnt bmi1 bmi2 lzcnt avx avx2 fma f16c cmpxchg16b lahfsahf movbe"),
            ("x86-64-v2", "+avx2", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 popcnt avx avx2 cmpxchg16b lahfsahf"),
            ("x86-64", "+f16c", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 avx f16c"),
            ("x86-64", "+fma", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 avx fma"),
            ("x86-64", "+avx512f", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 avx avx2 avx512f fma f16c"),
            ("x86-64", "+avx512bw", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 avx avx2 avx512bw avx512f fma f16c"),
            ("x86-64", "+avx512bf16", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 avx avx2 avx512bf16 avx512bw avx512f fma f16c"),
            ("x86-64", "+avx512bf16,-avx512bf16", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 avx avx2 avx512bw avx512f fma f16c"),
            ("x86-64", "+vaes", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 aes avx avx2"),
            ("x86-64", "+vpclmulqdq", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 pclmulqdq avx"),
            ("x86-64", "+xsavec", "x87 fxsr sse sse2 xsave xsavec"),
            ("x86-64", "+lahfsahf", "x87 fxsr sse sse2 lahfsahf"),
            ("x86-64", "+avx2,-avx", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2"),
            ("x86-64", "-avx,+avx2", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 avx avx2"),
            ("x86-64", "-fxsr", "x87 sse sse2"),
            ("haswell", "-fma", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 popcnt pclmulqdq bmi1 bmi2 lzcnt avx avx2 f16c cmpxchg16b lahfsahf movbe xsave xsaveopt"),
            ("skylake", "-xsave", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 popcnt pclmulqdq aes bmi1 bmi2 lzcnt avx avx2 fma f16c cmpxchg16b lahfsahf movbe"),
            ("haswell", "", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 popcnt pclmulqdq bmi1 bmi2 lzcnt avx avx2 fma f16c cmpxchg16b lahfsahf movbe xsave xsaveopt"),
            ("skylake", "", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 popcnt pclmulqdq aes bmi1 bmi2 lzcnt avx avx2 fma f16c cmpxchg16b lahfsahf movbe xsave xsaveopt xsavec xsaves"),
            ("skylake-avx512", "", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 popcnt pclmulqdq aes bmi1 bmi2 lzcnt avx avx2 avx512bw avx512dq avx512f avx512vl fma f16c cmpxchg16b lahfsahf movbe xsave xsaveopt xsavec xsaves"),
            ("znver4", "", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 popcnt pclmulqdq aes sha bmi1 bmi2 lzcnt avx avx2 avx512bw avx512dq avx512f avx512ifma avx512vl avx512vpopcntdq fma f16c cmpxchg16b lahfsahf movbe xsave xsaveopt xsavec xsaves"),
            ("gracemont", "", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 popcnt pclmulqdq aes sha bmi1 bmi2 lzcnt avx avx2 fma f16c cmpxchg16b lahfsahf movbe xsave xsaveopt xsavec xsaves"),
            ("bdver2", "", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 popcnt pclmulqdq aes bmi1 lzcnt avx fma f16c cmpxchg16b lahfsahf xsave"),
            ("bdver3", "", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 popcnt pclmulqdq aes bmi1 lzcnt avx fma f16c cmpxchg16b lahfsahf xsave xsaveopt"),
            ("bdver4", "", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 popcnt pclmulqdq aes bmi1 bmi2 lzcnt avx avx2 fma f16c cmpxchg16b lahfsahf movbe xsave xsaveopt"),
            ("btver2", "", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 popcnt pclmulqdq aes bmi1 lzcnt avx f16c cmpxchg16b lahfsahf movbe xsave xsaveopt"),
            ("sandybridge", "", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 popcnt pclmulqdq avx cmpxchg16b lahfsahf xsave xsaveopt"),
            ("ivybridge", "", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 popcnt pclmulqdq avx f16c cmpxchg16b lahfsahf xsave xsaveopt"),
            ("bdver1", "", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 popcnt pclmulqdq aes lzcnt avx cmpxchg16b lahfsahf xsave"),
            ("nehalem", "", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 popcnt cmpxchg16b lahfsahf"),
            ("westmere", "", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 popcnt pclmulqdq cmpxchg16b lahfsahf"),
            ("silvermont", "", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 popcnt pclmulqdq cmpxchg16b lahfsahf movbe"),
            ("goldmont", "", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 popcnt pclmulqdq aes sha cmpxchg16b lahfsahf movbe xsave xsaveopt xsavec xsaves"),
        ];
        for (cpu, target_feature, want) in cases {
            let want: Vec<&str> = want.split_whitespace().collect();
            assert_eq!(x86_cfg(cpu, target_feature, &[]), want, "-Ctarget-cpu={cpu} -Ctarget-feature={target_feature}");
        }
    }

    #[test]
    fn x86_target_config_avx_vnni_is_opt_in() {
        let cfg = x86_cfg("x86-64", "+avxvnni", &[]);
        assert!(cfg.contains(&"avxvnni") && cfg.contains(&"avx2") && cfg.contains(&"avx"));
        assert!(!x86_cfg("x86-64", "+avx2", &[]).contains(&"avxvnni"));
        assert!(!x86_cfg("x86-64", "+avxvnni,-avx2", &[]).contains(&"avxvnni"));
    }

    #[test]
    fn x86_target_config_keeps_what_forge_does_not_lower_out_of_cfg() {
        let unlowered = [
            "avx512cd", "avx512vbmi", "avx512vbmi2", "avx512bitalg", "avx512vnni",
            "avx512vp2intersect", "avx512fp16", "vaes", "vpclmulqdq", "gfni", "rdrand", "adx",
        ];
        for (cpu, target_feature) in [
            ("x86-64-v4", ""),
            ("skylake-avx512", ""),
            ("znver4", ""),
            ("x86-64", "+avx512f,+avx512cd,+avx512bw,+avx512dq,+avx512vl,+vaes,+vpclmulqdq,+gfni,+rdrand,+adx"),
        ] {
            let cfg = x86_cfg(cpu, target_feature, &[]);
            for feature in unlowered {
                assert!(!cfg.contains(&feature), "{cpu} {target_feature}: {feature} in {cfg:?}");
            }
        }
        // CPU names are matched exact (case-sensitive and untrimmed, matching
        // LLVM); wrong-case, padded, or unknown CPUs keep the baseline; names
        // without `+` or `-` (rustc warns about them) and unknown features
        // change nothing.
        assert_eq!(x86_cfg(" X86-64-V3", "", &[]), ["x87", "fxsr", "sse", "sse2"]);
        assert_eq!(x86_cfg("X86-64-V3", "", &[]), ["x87", "fxsr", "sse", "sse2"]);
        assert_eq!(x86_cfg("NATIVE", "", &["avx2"]), ["x87", "fxsr", "sse", "sse2"]);
        assert_eq!(x86_cfg("not-a-cpu", "avx2,+not-a-feature,-not-a-feature", &[]), ["x87", "fxsr", "sse", "sse2"]);
    }

    #[test]
    fn x86_target_config_native_reports_the_host_features_forge_lowers() {
        let host = ["avx512f", "avx512bw", "vaes", "f16c", "cmpxchg16b", "movbe", "xsave", "xsavec", "lahfsahf", "bmi2"];
        assert_eq!(
            x86_cfg("native", "", &host),
            [
                "x87", "fxsr", "sse", "sse2", "sse3", "ssse3", "sse4.1", "sse4.2", "aes", "bmi2", "avx", "avx2", "avx512bw",
                "avx512f", "fma", "f16c", "cmpxchg16b", "lahfsahf", "movbe", "xsave", "xsavec"
            ]
        );
        assert_eq!(x86_cfg("native", "-avx,-xsave", &host), [
            "x87", "fxsr", "sse", "sse2", "sse3", "ssse3", "sse4.1", "sse4.2", "aes", "bmi2", "cmpxchg16b", "lahfsahf", "movbe"
        ]);
        assert_eq!(x86_cfg("native", "", &[]), ["x87", "fxsr", "sse", "sse2"]);
    }

    /// Supported AVX-512 features are reported in
    /// `cfg(target_feature)` as LLVM reports them, so code that dispatches
    /// on them at compile time (such as xxhash's
    /// `#[cfg(target_feature = "avx512f")]`) compiles its 512-bit path
    /// (0xtlt/forge#1406). Remaining unimplemented intrinsics in those
    /// families emit a `rustc_codegen_forge` error for clean LLVM fallback
    /// (or hard failure under `--no-llvm-fallback`). CD, VBMI, VBMI2,
    /// BITALG, FP16 and VP2INTERSECT stay out of `cfg`.
    #[test]
    fn x86_target_config_reports_the_avx512_features_forge_lowers() {
        for (cpu, target_feature, want) in [
            ("x86-64-v4", "", "avx512bw avx512dq avx512f avx512vl"),
            ("skylake-avx512", "", "avx512bw avx512dq avx512f avx512vl"),
            ("znver4", "", "avx512bw avx512dq avx512f avx512ifma avx512vl avx512vpopcntdq"),
            ("sapphirerapids", "", "avx512bw avx512dq avx512f avx512ifma avx512vl avx512vpopcntdq"),
            ("cannonlake", "", "avx512bw avx512dq avx512f avx512ifma avx512vl"),
            ("x86-64", "+avx512vpopcntdq", "avx512f avx512vpopcntdq"),
            ("znver4", "-avx512vpopcntdq", "avx512bw avx512dq avx512f avx512ifma avx512vl"),
            ("x86-64", "+avx512f", "avx512f"),
            ("x86-64", "+avx512bw", "avx512bw avx512f"),
            ("x86-64", "+avx512dq", "avx512dq avx512f"),
            ("x86-64", "+avx512vl", "avx512f avx512vl"),
            ("x86-64", "+avx512ifma", "avx512f avx512ifma"),
            // `-avx512f` turns off what implies it, and `-avx` everything
            // that needs AVX.
            ("x86-64", "+avx512bw,-avx512f", ""),
            ("x86-64", "+avx512f,-avx", ""),
        ] {
            let cfg = x86_cfg(cpu, target_feature, &[]);
            let got: Vec<&str> = cfg.iter().copied().filter(|f| f.starts_with("avx512")).collect();
            let want: Vec<&str> = want.split_whitespace().collect();
            assert_eq!(got, want, "-Ctarget-cpu={cpu} -Ctarget-feature={target_feature}");
        }
    }

    /// `aarch64_target_config_features` with rustc's AArch64 feature implications
    /// for a given target tuple, optional `-Ctarget-cpu`, and `-Ctarget-feature`.
    fn aarch64_cfg(tuple: &str, cpu: Option<&str>, cli_features: &str, host_native: &[&str]) -> Vec<&'static str> {
        use rustc_target::spec::{Target, TargetTuple};
        let target = Target::expect_builtin(&TargetTuple::from_tuple(tuple));
        let rust_features = target.rust_target_features();
        let implied = |feature: &str| {
            rust_features.iter().find(|&&(name, ..)| name == feature).map_or(&[][..], |&(_, _, implied)| implied)
        };
        let cpu = cpu.unwrap_or(target.cpu.as_ref());
        super::aarch64_target_config_features(cpu, &target.features, cli_features, host_native, &implied)
    }

    #[test]
    fn aarch64_target_config_matches_llvm() {
        let m1 = "neon fp-armv8 aes crc dit dpb dpb2 flagm flagm2 fp16 jsconv lor lse lse2 paca pacg pan pmuv3 ras rcpc rcpc2 rdm sb sha2 sha3 ssbs vh";
        let m2 = "neon fp-armv8 aes bti crc dit dpb dpb2 flagm flagm2 fp16 jsconv lor lse lse2 paca pacg pan pmuv3 ras rcpc rcpc2 rdm sb sha2 sha3 ssbs vh";
        let cases = [
            ("aarch64-apple-darwin", None, "", m1),
            ("aarch64-apple-darwin", Some("apple-m1"), "", m1),
            ("aarch64-apple-darwin", Some("apple-m2"), "", m2),
            ("aarch64-apple-darwin", Some("apple-m3"), "", m2),
            ("aarch64-apple-darwin", Some("apple-m4"), "", m2),
            ("aarch64-apple-darwin", Some("apple-m5"), "", m2),
            ("aarch64-apple-darwin", Some("generic"), "", "neon fp-armv8"),
            (
                "aarch64-apple-darwin",
                None,
                "-jsconv",
                "neon fp-armv8 aes crc dit dpb dpb2 flagm flagm2 fp16 lor lse lse2 paca pacg pan pmuv3 ras rcpc rcpc2 rdm sb sha2 sha3 ssbs vh",
            ),
            (
                "aarch64-apple-darwin",
                None,
                "-sha2",
                "neon fp-armv8 aes crc dit dpb dpb2 flagm flagm2 fp16 jsconv lor lse lse2 paca pacg pan pmuv3 ras rcpc rcpc2 rdm sb ssbs vh",
            ),
            (
                "aarch64-apple-darwin",
                None,
                "-rcpc",
                "neon fp-armv8 aes crc dit dpb dpb2 flagm flagm2 fp16 jsconv lor lse lse2 paca pacg pan pmuv3 ras rdm sb sha2 sha3 ssbs vh",
            ),
            (
                "aarch64-apple-darwin",
                None,
                "-dpb",
                "neon fp-armv8 aes crc dit flagm flagm2 fp16 jsconv lor lse lse2 paca pacg pan pmuv3 ras rcpc rcpc2 rdm sb sha2 sha3 ssbs vh",
            ),
            (
                "aarch64-apple-darwin",
                None,
                "-fp16",
                "neon fp-armv8 aes crc dit dpb dpb2 flagm flagm2 jsconv lor lse lse2 paca pacg pan pmuv3 ras rcpc rcpc2 rdm sb sha2 sha3 ssbs vh",
            ),
            ("aarch64-apple-ios", None, "", "neon fp-armv8 aes pmuv3 sha2"),
            (
                "aarch64-apple-ios-sim",
                None,
                "",
                "neon fp-armv8 aes crc dpb fp16 jsconv lor lse paca pacg pan pmuv3 ras rcpc rdm sha2 vh",
            ),
            ("aarch64-unknown-linux-gnu", None, "", "neon fp-armv8"),
            ("aarch64-unknown-linux-gnu", Some("generic"), "", "neon fp-armv8"),
            ("aarch64-unknown-linux-gnu", Some("cortex-a53"), "", "neon fp-armv8 aes crc pmuv3 sha2"),
            (
                "aarch64-unknown-linux-gnu",
                Some("cortex-a55"),
                "",
                "neon fp-armv8 aes crc dpb fp16 lor lse pan pmuv3 ras rcpc rdm sha2 vh",
            ),
            (
                "aarch64-unknown-linux-gnu",
                Some("neoverse-n1"),
                "",
                "neon fp-armv8 aes crc dpb fp16 lor lse pan pmuv3 ras rcpc rdm sha2 ssbs vh",
            ),
            (
                "aarch64-unknown-linux-gnu",
                Some("neoverse-n2"),
                "",
                "neon fp-armv8 bti crc dit dpb dpb2 flagm flagm2 fp16 jsconv lor lse lse2 paca pacg pan pmuv3 ras rcpc rcpc2 rdm sb ssbs vh",
            ),
            (
                "aarch64-unknown-linux-gnu",
                Some("neoverse-v1"),
                "",
                "neon fp-armv8 aes crc dit dpb dpb2 flagm fp16 jsconv lor lse lse2 paca pacg pan pmuv3 ras rcpc rcpc2 rdm sha2 sha3 ssbs vh",
            ),
            ("aarch64-unknown-linux-gnu", Some("apple-m1"), "", m1),
            ("aarch64-unknown-linux-gnu", None, "+jsconv,+crc", "neon fp-armv8 crc jsconv"),
            ("aarch64-unknown-linux-gnu", None, "+sha3", "neon fp-armv8 sha2 sha3"),
            ("aarch64-unknown-linux-gnu", None, "+sha3,-sha2", "neon fp-armv8"),
            ("aarch64-unknown-linux-gnu", None, "+rcpc2,-rcpc", "neon fp-armv8"),
            ("aarch64-unknown-linux-gnu", None, "+fhm", "neon fp-armv8 fp16"),
            ("aarch64-unknown-linux-gnu", None, "+sve2", "neon fp-armv8 fp16"),
            ("aarch64-unknown-linux-gnu", None, "+lse128", "neon fp-armv8 lse"),
            ("aarch64-unknown-linux-gnu", None, "+rcpc3", "neon fp-armv8 rcpc rcpc2"),
            (
                "aarch64-unknown-linux-gnu",
                None,
                "+v8.3a",
                "neon fp-armv8 crc dpb jsconv lor lse paca pacg pan ras rcpc rdm vh",
            ),
            ("aarch64-unknown-none", None, "", "neon fp-armv8"),
            ("aarch64-unknown-none-softfloat", None, "", ""),
            (
                "aarch64-unknown-none-softfloat",
                Some("apple-m1"),
                "",
                "crc dit dpb dpb2 flagm flagm2 lor lse lse2 paca pacg pan pmuv3 ras rcpc rcpc2 sb ssbs vh",
            ),
            ("aarch64-unknown-none-softfloat", None, "+aes", "neon fp-armv8 aes"),
            ("aarch64-unknown-none-softfloat", None, "+aes,-neon", ""),
        ];
        for (triple, cpu, flags, want) in cases {
            let want: Vec<&str> = want.split_whitespace().collect();
            assert_eq!(
                aarch64_cfg(triple, cpu, flags, &[]),
                want,
                "--target={triple} -Ctarget-cpu={cpu:?} -Ctarget-feature={flags}"
            );
        }
    }

    #[test]
    fn aarch64_target_config_keeps_what_forge_does_not_lower_out_of_cfg() {
        let unlowered = [
            "dotprod", "fcma", "fhm", "frintts", "bf16", "i8mm", "sve", "sve2", "sme", "sme2",
            "sm4", "rand", "mte", "rcpc3", "v8.1a", "v8.2a", "v8.3a", "v8.4a", "outline-atomics",
        ];
        for (triple, cpu, flags) in [
            ("aarch64-apple-darwin", Some("apple-m1"), ""),
            ("aarch64-apple-darwin", Some("apple-m4"), ""),
            ("aarch64-unknown-linux-gnu", Some("neoverse-n2"), ""),
            (
                "aarch64-unknown-linux-gnu",
                None,
                "+dotprod,+fcma,+fhm,+frintts,+bf16,+i8mm,+sve,+sve2,+sm4,+rand,+mte,+v8.4a",
            ),
        ] {
            let cfg = aarch64_cfg(triple, cpu, flags, &[]);
            for feature in unlowered {
                assert!(!cfg.contains(&feature), "{triple} {cpu:?} {flags}: {feature} in {cfg:?}");
            }
        }
        // CPU names are matched exact (case-sensitive and untrimmed, matching LLVM).
        assert_eq!(aarch64_cfg("aarch64-apple-darwin", Some(" Apple-M1 "), "", &[]), ["neon", "fp-armv8"]);
        assert_eq!(aarch64_cfg("aarch64-apple-darwin", Some("Apple-M1"), "", &[]), ["neon", "fp-armv8"]);
        assert_eq!(aarch64_cfg("aarch64-apple-darwin", Some("NATIVE"), "", &["jsconv"]), ["neon", "fp-armv8"]);
        assert_eq!(
            aarch64_cfg("aarch64-unknown-linux-gnu", Some("not-a-cpu"), "crc,+not-a-feature,-not-a-feature", &[]),
            ["neon", "fp-armv8"]
        );
    }

    #[test]
    fn aarch64_target_config_native_reports_the_host_features_forge_lowers() {
        let host = ["dotprod", "fcma", "frintts", "sve2", "aes", "crc", "jsconv", "lse", "lse2", "rcpc", "rcpc2", "sha3", "bti"];
        assert_eq!(
            aarch64_cfg("aarch64-apple-darwin", Some("native"), "", &host),
            ["neon", "fp-armv8", "aes", "bti", "crc", "fp16", "jsconv", "lse", "lse2", "rcpc", "rcpc2", "sha2", "sha3"]
        );
        assert_eq!(
            aarch64_cfg("aarch64-apple-darwin", Some("native"), "-jsconv,-sha2,-rcpc", &host),
            ["neon", "fp-armv8", "aes", "bti", "crc", "fp16", "lse", "lse2"]
        );
        assert_eq!(aarch64_cfg("aarch64-unknown-linux-gnu", Some("native"), "", &[]), ["neon", "fp-armv8"]);
    }

    #[test]
    fn aarch64_codegen_features_match_cpu_and_flags() {
        use rustc_target::spec::{Target, TargetTuple};
        let codegen = |tuple: &str, cpu: Option<&str>, cli_features: &str, host_native: &[&str]| -> Vec<&'static str> {
            let target = Target::expect_builtin(&TargetTuple::from_tuple(tuple));
            let rust_features = target.rust_target_features();
            let implied = |feature: &str| {
                rust_features.iter().find(|&&(name, ..)| name == feature).map_or(&[][..], |&(_, _, implied)| implied)
            };
            let cpu = cpu.unwrap_or(target.cpu.as_ref());
            super::aarch64_codegen_features(cpu, &target.features, cli_features, host_native, &implied)
        };

        let all = ["crc", "dotprod", "fp16", "lse"];
        assert_eq!(codegen("aarch64-unknown-linux-gnu", None, "", &[]), Vec::<&str>::new());
        assert_eq!(codegen("aarch64-unknown-linux-gnu", Some("cortex-a53"), "", &[]), ["crc"]);
        assert_eq!(codegen("aarch64-unknown-linux-gnu", Some("apple-a11"), "", &[]), ["crc", "fp16", "lse"]);
        assert_eq!(codegen("aarch64-unknown-linux-gnu", Some("neoverse-n1"), "", &[]), all);
        assert_eq!(codegen("aarch64-unknown-linux-gnu", Some("neoverse-n2"), "", &[]), all);
        assert_eq!(codegen("aarch64-unknown-linux-gnu", Some("neoverse-v1"), "", &[]), all);
        assert_eq!(codegen("aarch64-unknown-linux-gnu", Some("ampere1"), "", &[]), all);
        assert_eq!(codegen("aarch64-unknown-linux-gnu", Some("neoverse-n1"), "-lse,-crc,-dotprod,-fp16", &[]), Vec::<&str>::new());
        assert_eq!(codegen("aarch64-unknown-linux-gnu", Some("neoverse-n1"), "-fp16,-dotprod", &[]), ["crc", "lse"]);
        assert_eq!(codegen("aarch64-unknown-linux-gnu", Some("neoverse-n1"), "-neon", &[]), ["crc", "lse"]);
        assert_eq!(codegen("aarch64-unknown-linux-gnu", None, "+lse,+crc,+dotprod,+fp16", &[]), all);
        assert_eq!(codegen("aarch64-unknown-linux-gnu", None, "+v8.1a", &[]), ["crc", "lse"]);
        assert_eq!(codegen("aarch64-unknown-linux-gnu", None, "+v8.4a", &[]), ["crc", "dotprod", "lse"]);
        assert_eq!(codegen("aarch64-unknown-linux-gnu", None, "+fhm,+lse128", &[]), ["fp16", "lse"]);
        assert_eq!(codegen("aarch64-unknown-linux-gnu", Some("native"), "", &["lse", "crc", "dotprod", "fp16"]), all);
        assert_eq!(
            codegen("aarch64-unknown-linux-gnu", Some("native"), "-dotprod", &["lse", "crc", "dotprod", "fp16"]),
            ["crc", "fp16", "lse"]
        );
        assert_eq!(codegen("aarch64-pc-windows-msvc", None, "", &[]), Vec::<&str>::new());
        assert_eq!(codegen("aarch64-pc-windows-msvc", Some("neoverse-n1"), "", &[]), all);
        assert_eq!(codegen("aarch64-apple-ios", None, "", &[]), Vec::<&str>::new());
        assert_eq!(codegen("aarch64-apple-ios", Some("apple-a14"), "", &[]), all);

        let is_apple_silicon = |tuple: &str| {
            let target = Target::expect_builtin(&TargetTuple::from_tuple(tuple));
            super::is_apple_silicon_target(&target)
        };
        assert!(is_apple_silicon("aarch64-apple-darwin"));
        assert!(is_apple_silicon("aarch64-apple-ios-sim"));
        assert!(is_apple_silicon("aarch64-apple-ios-macabi"));
        assert!(is_apple_silicon("aarch64-apple-visionos"));
        assert!(!is_apple_silicon("aarch64-apple-ios"));
        assert!(!is_apple_silicon("aarch64-apple-tvos"));
        assert!(!is_apple_silicon("aarch64-unknown-linux-gnu"));
        assert!(!is_apple_silicon("aarch64-pc-windows-msvc"));
        assert!(!is_apple_silicon("x86_64-apple-darwin"));
    }
}
