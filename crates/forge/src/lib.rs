//! Forge facade: IR module in, object file out.
//!
//! ```text
//! verify -> forge_opt::optimize_module -> verify -> per-function codegen
//! (parallel, one CodegenContext per thread) -> object writer
//! ```

use std::sync::atomic::{AtomicUsize, Ordering};

pub use forge_opt::simplify_c_output;
pub use forge_codegen as codegen;
pub use forge_codegen::{CodegenError, CompiledFunction, FramePointers, TargetIsa, TlsModel, TlsOptions, Triple};
pub use forge_ir as ir;
pub use forge_object::{coalesce_elf_relro, neutralize_unlinked_elf_addrsig, read_ir_payload};
pub use forge_opt::{InlinePolicy, OptLevel};
pub use forge_wasm::features as wasm_features;

/// Profile-guided optimization mode for a module compilation.
#[derive(Clone, Debug, Default)]
pub enum PgoMode {
    #[default]
    Off,
    /// Instrument the module with MST edge counters and emit a self-contained
    /// `.fprof` exit flush routine writing per-module profiles into the
    /// `output_path` directory (overridable at runtime via `FORGE_PGO_GEN_OUT`).
    Gen {
        output_path: String,
        atomic: bool,
    },
    /// Apply a pre-loaded merged `.fprof` profile to guide optimization and
    /// function/block layout.
    Use(std::sync::Arc<ir::pgo::PgoProfile>),
}

#[derive(Clone, Debug)]
pub struct CompileOptions {
    /// LLVM-style target triple, e.g. `aarch64-apple-darwin` or `arm64-apple-macosx11.0.0`.
    pub triple: String,
    pub opt_level: OptLevel,
    /// Run the IR verifier before and after optimization.
    pub verify: bool,
    /// Worker threads for per-function work (0 = available parallelism).
    pub threads: usize,
    /// Put each function in its own section (enables dead-stripping). On
    /// Mach-O every object uses `MH_SUBSECTIONS_VIA_SYMBOLS`, which gives
    /// the same effect, so this flag is currently a no-op there.
    pub function_sections: bool,
    /// See [`forge_object::ObjectOptions::section_groups`].
    pub section_groups: bool,
    /// `(wrapper, target)` symbol names: calls of the imported `wrapper`
    /// go straight to `target` (after optimization, which knows the
    /// wrappers by name). For wrappers the caller knows to only forward,
    /// such as the allocator shim of the crate being linked.
    pub import_redirects: Vec<(String, String)>,
    /// The allocator entry points, when they are known to end in the C
    /// allocator: calls whose alignment is known to be small enough (after
    /// optimization) call the C function directly.
    pub system_alloc: Option<SystemAlloc>,
    /// Private Forge allocator lowering configuration when the final executable's
    /// resolved global allocator domain is Forge. Exclusive with `system_alloc`.
    pub forge_alloc: Option<ForgeAlloc>,
    /// Rust statics visible to other input modules but private to the final
    /// executable. Resolve them after optimization to preserve its inlining
    /// decisions for code that remains live.
    pub private_statics: Vec<String>,
    /// How freely shared bodies are copied (see [`InlinePolicy`]).
    pub inline_policy: InlinePolicy,
    /// ELF thread-local models the output allows (the default, general dynamic, is always valid).
    pub tls: TlsOptions,
    /// Use a single call encoding for imported functions on eagerly bound
    /// x86-64 ELF targets. Leave false when the link policy is unknown.
    pub eager_binding: bool,
    /// Which functions keep a frame record (rustc's frame-pointer policy).
    pub frame_pointers: FramePointers,
    /// Disables the System V x86-64 128-byte red zone (`-C no-redzone` /
    /// `target.disable_redzone`).
    pub disable_redzone: bool,
    /// Static relocation model (`-Crelocation-model=static`): relocated
    /// read-only data on ELF can live in `.rodata` instead of `.data.rel.ro`.
    pub static_reloc: bool,
    /// `-Zno-unique-section-names`: on ELF, per-function and per-object
    /// sections are named `.text`, `.rodata`, ... instead of `.text.<name>`.
    pub no_unique_section_names: bool,
    /// Identical code folding (`-Z merge-functions`, on unless rustc's
    /// MergeFunctions option is `disabled`): functions with the same machine
    /// code share one body, and identical anonymous constants one copy.
    /// Nothing folds at `OptLevel::O0`, and only constants at `OptLevel::O1`:
    /// rustc runs MergeFunctions from `opt-level=2` (and at `s` and `z`).
    pub fold_identical: bool,
    /// Above `OptLevel::O0`, functions with the same machine code share one
    /// body and each keeps its address: the others jump to it (AArch64).
    pub share_bodies: bool,
    /// Native Forge PGO mode (`FORGE_PGO_GEN` / `FORGE_PGO_USE`).
    pub pgo: PgoMode,
    /// Enable the fast `-O0` backend codegen path (ignored above `OptLevel::O0`).
    /// Enabled by `rustc_codegen_forge` for non-proc-macro `-O0` crates; defaults
    /// to `false` so direct IR callers and disassembly tests keep full backend passes.
    pub fast_o0: bool,
    /// Emit x86-64 ELF jump tables in read-only data with PC32 relocations.
    pub relocatable_jump_tables: bool,
    /// Emit unwind tables (`.eh_frame` / compact unwind / `.pdata`).
    /// Follows `rustc`'s `must_emit_unwind_tables()` so `-Cforce-unwind-tables=no`
    /// under `panic = "abort"` omits `.eh_frame`.
    pub unwind_info: bool,
    /// Bytes the object carries in a section that is never loaded and that
    /// the linker leaves out of the image, for tools that optimize across
    /// objects (see [`read_ir_payload`]). Not supported for WebAssembly.
    pub ir_payload: Option<Vec<u8>>,
}

/// Allocator entry points that end in the C allocator the way Rust's
/// `System` does on Unix: `malloc(size)` / `realloc(ptr, new_size)` when
/// `align <= 16 && align <= size`, `free(ptr)` always.
#[derive(Clone, Debug)]
pub struct SystemAlloc {
    /// Symbol names of `alloc(size, align)`, `dealloc(ptr, size, align)`
    /// and `realloc(ptr, old_size, align, new_size)`.
    pub names: [String; 3],
    /// The alignment `malloc` gives blocks of every size (16 on Apple
    /// platforms; 1 when only `align <= size` is known to be enough, and
    /// then a constant size is needed for alignments above 1: a size of
    /// zero is not allowed by the entry points' contract).
    pub malloc_align: u64,
}

/// Private Forge allocator lowering configuration for an executable whose
/// resolved global allocator domain is Forge.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ForgeAlloc {
    /// Mangled symbol names of `__rust_alloc`, `__rust_alloc_zeroed`,
    /// `__rust_dealloc`, and `__rust_realloc`.
    pub names: [String; 4],
    /// Frozen layout identity from `forge_allocator_core::LAYOUT_ID`.
    pub layout_id: u64,
    /// Redirect remaining dynamic/large calls straight to `__forge_v1_*`.
    pub allow_redirect: bool,
    /// Lower constant small `alloc`/`dealloc` calls to `__forge_v1_alloc_class` / `__forge_v1_free_class`.
    pub allow_fast_path: bool,
}

impl Default for CompileOptions {
    fn default() -> Self {
        CompileOptions {
            triple: Triple::host().text,
            opt_level: OptLevel::O0,
            verify: false,
            threads: 0,
            function_sections: true,
            section_groups: false,
            import_redirects: Vec::new(),
            private_statics: Vec::new(),
            inline_policy: InlinePolicy::Default,
            system_alloc: None,
            forge_alloc: None,
            tls: TlsOptions::default(),
            eager_binding: false,
            frame_pointers: FramePointers::default(),
            disable_redzone: false,
            static_reloc: false,
            no_unique_section_names: false,
            fold_identical: true,
            share_bodies: false,
            pgo: PgoMode::Off,
            fast_o0: false,
            relocatable_jump_tables: false,
            unwind_info: true,
            ir_payload: None,
        }
    }
}

#[derive(Debug)]
pub struct Error(pub String);

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Error {}

impl From<CodegenError> for Error {
    fn from(e: CodegenError) -> Self {
        Error(e.to_string())
    }
}

/// Ignore a numeric version suffix, as rustc does when inferring the linker flavor.
pub fn unversioned_linker_name(name: &str) -> &str {
    name.rsplit_once('-')
        .filter(|(_, version)| !version.is_empty() && version.bytes().all(|b| b.is_ascii_digit()))
        .map_or(name, |(stem, _)| stem)
}

/// Zig itself, a `zig-cc` wrapper, or cargo-zigbuild's `zigcc-<target>-<hash>.sh`.
pub fn is_zig_driver(name: &str) -> bool {
    name.split(['-', '_', '.', ' ']).any(|part| matches!(part, "zig" | "zigcc" | "zigc++" | "zigbuild"))
}

/// Whether a Darwin link can use Apple's optional symbol-table flags. A Darwin
/// linker flavor alone is insufficient: cargo-zigbuild's `zigcc-*.sh`
/// looks like a C driver to rustc, and even clang can invoke another ld.
/// Leave unknown wrappers and cross-host toolchains to their own defaults.
pub fn uses_apple_ld<'a>(macos_host: bool, linker: &std::path::Path, mut args: impl Iterator<Item = &'a str>) -> bool {
    let Some(name) = linker.file_name().and_then(|s| s.to_str()) else { return false };
    let driver = unversioned_linker_name(name).rsplit('-').next();
    macos_host
        && !is_zig_driver(name)
        && (matches!(name, "ld" | "ld64") || matches!(driver, Some("cc" | "c++" | "clang" | "clang++" | "gcc" | "g++")))
        && !args.any(|arg| {
            if let Some(ld) = arg.strip_prefix("-fuse-ld=").or_else(|| arg.strip_prefix("--ld-path=")) {
                return !matches!(std::path::Path::new(ld).file_name().and_then(|s| s.to_str()), Some("ld" | "ld64"));
            }
            matches!(arg, "-fuse-ld" | "--ld-path") || arg.starts_with("-B")
        })
}

/// Looks up the instruction-set backend for `triple`.
pub fn lookup_isa(triple: &str) -> Result<Box<dyn TargetIsa>, Error> {
    lookup_isa_with_tls(triple, TlsOptions::default())
}

/// [`lookup_isa`] for an output whose thread-locals may use the models `tls` allows.
pub fn lookup_isa_with_tls(triple: &str, tls: TlsOptions) -> Result<Box<dyn TargetIsa>, Error> {
    lookup_isa_with(triple, tls, FramePointers::default())
}

/// [`lookup_isa_with_tls`] with the output's frame-pointer policy.
pub fn lookup_isa_with(triple: &str, tls: TlsOptions, frame_pointers: FramePointers) -> Result<Box<dyn TargetIsa>, Error> {
    lookup_isa_with_redzone(triple, tls, frame_pointers, false)
}

/// [`lookup_isa_with`] with the output's red-zone policy (`disable_redzone`).
pub fn lookup_isa_with_redzone(
    triple: &str,
    tls: TlsOptions,
    frame_pointers: FramePointers,
    disable_redzone: bool,
) -> Result<Box<dyn TargetIsa>, Error> {
    lookup_isa_for_link(triple, tls, frame_pointers, disable_redzone, false)
}

fn lookup_isa_for_link(
    triple: &str,
    tls: TlsOptions,
    frame_pointers: FramePointers,
    disable_redzone: bool,
    eager: bool,
) -> Result<Box<dyn TargetIsa>, Error> {
    use codegen::{Arch, OperatingSystem as Os};
    let t = Triple::parse(triple).map_err(Error)?;
    let ra = codegen::regalloc::RaOptions::from_env();
    // One arm per supported (architecture, OS) pair: a target without its
    // own ABI and object-format support must be refused, not compiled with
    // another platform's conventions.
    match (t.arch, t.os) {
        (Arch::Aarch64, Os::Darwin | Os::Linux) => Ok(Box::new(forge_aarch64::Aarch64Isa::new(t).with_ra_options(ra))),
        (Arch::X86_64, Os::Darwin | Os::Linux) => {
            // `FORGE_RBP_GPR=1`: see `X64Isa::with_rbp_gpr`.
            let rbp_gpr = std::env::var_os("FORGE_RBP_GPR").is_some();
            Ok(Box::new(forge_x86_64::X64Isa::new(t)
                .with_tls(tls)
                .with_eager_binding(eager)
                .with_frame_pointers(frame_pointers)
                .with_disable_redzone(disable_redzone)
                .with_rbp_gpr(rbp_gpr)
                .with_ra_options(ra)))
        }
        (Arch::Wasm32, Os::Unknown | Os::Wasi) => Ok(forge_wasm::isa(t)),
        (Arch::X86_64, Os::Windows) if matches!(triple, "x86_64-pc-windows-gnu" | "x86_64-pc-windows-msvc") => {
            if std::env::var("FORGE_EXPERIMENTAL_WINDOWS").as_deref() != Ok("1") {
                return Err(Error(format!("target `{triple}` is experimental in Forge: set FORGE_EXPERIMENTAL_WINDOWS=1 to use it")));
            }
            Ok(Box::new(forge_x86_64::X64Isa::new(t).with_ra_options(ra)))
        }
        // Windows ARM64 is opt-in while SEH and DLL data support are incomplete.
        (Arch::Aarch64, Os::Windows) if t.text.contains("msvc") => {
            if std::env::var("FORGE_EXPERIMENTAL_WINDOWS").is_ok_and(|v| v == "1") {
                Ok(Box::new(forge_aarch64::Aarch64Isa::new(t).with_ra_options(ra)))
            } else {
                Err(Error(format!(
                    "target `{triple}` is experimental in Forge: set FORGE_EXPERIMENTAL_WINDOWS=1 to use it"
                )))
            }
        }
        _ => Err(Error(format!(
            "target `{triple}` is not supported by Forge yet (supported: aarch64-apple-darwin, aarch64-unknown-linux-gnu, aarch64-unknown-linux-musl, x86_64-apple-darwin, x86_64-unknown-linux-gnu, x86_64-unknown-linux-musl, wasm32-unknown-unknown, wasm32-wasip1, wasm32-wasip1-threads, wasm32-wasip2)"
        ))),
    }
}

static OPT_NANOS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static CODEGEN_NANOS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Time spent optimizing and generating code (instruction selection to
/// object file) by the compilations of this process so far, summed over
/// threads: the phases `forge timings` reports.
pub fn phase_times() -> (std::time::Duration, std::time::Duration) {
    use std::sync::atomic::Ordering::Relaxed;
    (std::time::Duration::from_nanos(OPT_NANOS.load(Relaxed)), std::time::Duration::from_nanos(CODEGEN_NANOS.load(Relaxed)))
}

static PHASE_TIMES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Turns on [`phase_times`] for this process. Off by default: a build that
/// does not ask for them reads no clock for them.
pub fn enable_phase_times() {
    PHASE_TIMES.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// When the phase starts, if [`phase_times`] are on.
fn phase_start() -> Option<std::time::Instant> {
    PHASE_TIMES.load(std::sync::atomic::Ordering::Relaxed).then(std::time::Instant::now)
}

fn add_phase_time(counter: &std::sync::atomic::AtomicU64, since: Option<std::time::Instant>) {
    if let Some(since) = since {
        let nanos = u64::try_from(since.elapsed().as_nanos()).unwrap_or(u64::MAX);
        counter.fetch_add(nanos, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Statistics of one [`compile_module_with_stats`] run.
#[derive(Clone, Debug, Default)]
pub struct CompileStats {
    pub functions: usize,
    /// IR instructions placed in function layouts (after optimization).
    pub ir_insts: usize,
    pub machine_insts: usize,
    pub code_bytes: usize,
    pub threads_used: usize,
    /// Results from the actual instrumentation or profile matching pass.
    pub instrumented: Option<forge_opt::pgo::PgoInstrumentStats>,
    pub applied: Option<forge_opt::pgo::PgoApplyStats>,
}

/// Optimizes and compiles `module`, returning the bytes of a relocatable
/// object file for `opts.triple`.
pub fn compile_module(module: ir::Module, opts: &CompileOptions) -> Result<Vec<u8>, Error> {
    compile_module_with_stats(module, opts).map(|(o, _)| o)
}

/// Per-definition controls for frontends compiling large translation units.
#[derive(Default)]
pub struct FunctionOptions {
    /// Explicit target section specifications keyed by linker name.
    pub sections: std::collections::BTreeMap<String, String>,
    /// Above this CFG size, use bounded local passes and fast register allocation.
    pub block_budget: Option<usize>,
    /// Leave out the local functions and objects that nothing refers to, at
    /// O0 too. A library may define what only an unused function calls.
    pub remove_unused: bool,
}

/// Compile with explicit function placement or a limit on optimization work.
pub fn compile_module_with_functions(
    module: ir::Module,
    opts: &CompileOptions,
    functions: FunctionOptions,
) -> Result<Vec<u8>, Error> {
    compile_module_inner(
        module,
        opts,
        functions,
        None,
        |triple, decls, funcs, object_opts| {
            forge_object::write_object(triple, decls, funcs, &object_opts)
        },
    )
    .map(|(object, _)| object)
}

/// [`compile_module`] without unwind tables in the object: only for code that
/// nothing unwinds through, such as C compiled without `uwtable`.
pub fn compile_module_without_unwind_tables(
    module: ir::Module,
    opts: &CompileOptions,
) -> Result<Vec<u8>, Error> {
    compile_module_without_unwind_tables_with_stats(module, opts).map(|(object, _)| object)
}

/// Like [`compile_module_with_stats`] for targets omitting unwind tables.
pub fn compile_module_without_unwind_tables_with_stats(
    module: ir::Module,
    opts: &CompileOptions,
) -> Result<(Vec<u8>, CompileStats), Error> {
    compile_module_inner(module, opts, FunctionOptions::default(), None, |triple, decls, funcs, mut object_opts| {
        object_opts.unwind_info = false;
        forge_object::write_object(triple, decls, funcs, &object_opts)
    })
}

pub fn compile_module_with_stats(module: ir::Module, opts: &CompileOptions) -> Result<(Vec<u8>, CompileStats), Error> {
    compile_module_hooked(module, opts, None)
}

/// [`compile_module_with_stats`]; `after_inline` sees the module between
/// the optimizer's two phases (see `forge_opt::optimize_module_hooked`).
pub fn compile_module_hooked(
    module: ir::Module,
    opts: &CompileOptions,
    after_inline: Option<&mut dyn FnMut(&ir::Module)>,
) -> Result<(Vec<u8>, CompileStats), Error> {
    compile_module_inner(
        module,
        opts,
        FunctionOptions::default(),
        after_inline,
        |triple, decls, funcs, object_opts| {
            forge_object::write_object(triple, decls, funcs, &object_opts)
        },
    )
}

/// Optimizes and compiles `module`, streaming the relocatable object file
/// directly into `writer` without materializing the full serialized object
/// in memory. Produces byte-for-byte identical output to [`compile_module`].
pub fn compile_module_to<W: std::io::Write>(
    module: ir::Module,
    opts: &CompileOptions,
    writer: &mut W,
) -> Result<CompileStats, Error> {
    compile_module_hooked_to(module, opts, None, writer)
}

/// [`compile_module_to`]; `after_inline` sees the module between the
/// optimizer's two phases (see `forge_opt::optimize_module_hooked`).
pub fn compile_module_hooked_to<W: std::io::Write>(
    module: ir::Module,
    opts: &CompileOptions,
    after_inline: Option<&mut dyn FnMut(&ir::Module)>,
    writer: &mut W,
) -> Result<CompileStats, Error> {
    compile_module_inner(
        module,
        opts,
        FunctionOptions::default(),
        after_inline,
        |triple, decls, funcs, object_opts| {
            forge_object::write_object_to(triple, decls, funcs, &object_opts, writer)
        },
    )
    .map(|((), stats)| stats)
}

/// Applies a size-focused [`InlinePolicy`] to bodies without an explicit
/// speed preference, preserving stricter sizes (e.g. from LTO deps).
/// `InlinePolicy::Default` and `InlinePolicy::ShareCallees` leave existing
/// per-function settings untouched.
/// Returns the policy for the whole module. As for mixed-profile LTO,
/// one speed override leaves size decisions to the stamped bodies.
fn propagate_opt_size(module: &mut ir::Module, policy: InlinePolicy) -> InlinePolicy {
    let size = match policy {
        InlinePolicy::Size => ir::OptSize::Size,
        InlinePolicy::MinSize => ir::OptSize::MinSize,
        _ => ir::OptSize::None,
    };
    if size == ir::OptSize::None {
        return policy;
    }
    let mut mixed = false;
    for f in module.bodies.iter_mut().flatten() {
        f.inherit_opt_size(size);
        mixed |= f.opt_speed;
    }
    if mixed { InlinePolicy::Default } else { policy }
}

fn compile_module_inner<T>(
    mut module: ir::Module,
    opts: &CompileOptions,
    functions: FunctionOptions,
    after_inline: Option<&mut dyn FnMut(&ir::Module)>,
    emit_object: impl FnOnce(
        &Triple,
        &ir::ModuleDecls,
        &[(ir::FuncId, CompiledFunction)],
        forge_object::ObjectOptions,
    ) -> Result<T, forge_object::ObjectError>,
) -> Result<(T, CompileStats), Error> {
    let isa = lookup_isa_for_link(&opts.triple, opts.tls, opts.frame_pointers, opts.disable_redzone, opts.eager_binding)?;
    // `FORGE_TIME=1`: the wall time of each phase (see `ir::time`).
    let time = ir::time::enabled();
    let mut clock = std::time::Instant::now();
    let mut phases: Vec<(&str, std::time::Duration)> = Vec::new();
    let mut lap = |name: &'static str| {
        if time {
            let now = std::time::Instant::now();
            phases.push((name, now - clock));
            clock = now;
        }
    };
    if opts.verify {
        ir::verify::verify_module(&module).map_err(|e| Error(e.to_string()))?;
    }
    let pgo_target = match isa.triple().format {
        codegen::BinaryFormat::MachO => Some(forge_opt::pgo::PgoTarget::MachO),
        codegen::BinaryFormat::Elf => Some(forge_opt::pgo::PgoTarget::Elf),
        codegen::BinaryFormat::Coff => Some(forge_opt::pgo::PgoTarget::Coff),
        codegen::BinaryFormat::Wasm => None,
    };
    let is_pgo_gen = matches!(opts.pgo, PgoMode::Gen { .. });
    let pre_opt_pgo = after_inline.is_none() && !matches!(opts.pgo, PgoMode::Off);
    let mut pgo_apply_stats = None;
    let mut instrumented = None;
    let mut applied = None;
    if pre_opt_pgo {
        if module.decls.whole_program
            && opts.opt_level != OptLevel::O0
            && std::env::var_os("FORGE_OPT_DEAD_FUNCTIONS").is_none()
        {
            forge_opt::inline::remove_dead_functions(&mut module);
        }
        if module.decls.unwind {
            for body in module.bodies.iter_mut().flatten() {
                ir::unwind::split_unwind_edges(body);
            }
        }
        match &opts.pgo {
            PgoMode::Off => {}
            PgoMode::Gen { output_path, atomic } => {
                if let Some(target) = pgo_target {
                    let pgo_stats = forge_opt::pgo::instrument_module(&mut module, target, output_path, *atomic);
                    instrumented = Some(pgo_stats.clone());
                    if opts.verify {
                        ir::verify::verify_module(&module).map_err(|e| Error(format!("after PGO instrumentation: {e}")))?;
                    }
                    if time {
                        ir::time::print(format_args!(
                            "pgo-gen: instrumented {} fns ({} counters) -> {}",
                            pgo_stats.instrumented_funcs,
                            pgo_stats.total_counters,
                            output_path.escape_debug()
                        ));
                    }
                }
            }
            PgoMode::Use(profile) => {
                pgo_apply_stats = Some(forge_opt::pgo::apply_profile(&mut module, profile));
            }
        }
    }
    // Propagate a size-focused inline policy to individual bodies before
    // optimization so passes that inspect `Function::opt_size` directly
    // (instcombine, muldiv, cfg_simplify, sink, fastpath, etc.) and any
    // `after_inline` hook see the module's size policy, while preserving
    // stricter per-crate settings imported by LTO.
    let policy = propagate_opt_size(&mut module, opts.inline_policy);
    module.decls.dot_product = isa.dot_product();
    let started = phase_start();
    let budget = functions.block_budget.unwrap_or(usize::MAX);
    // Keep explicitly placed bodies intact. Do not copy an oversized CFG into
    // callers, or construct quadratic dataflow sets for it.
    let alone = |name: &str, f: &ir::Function| f.layout.len() > budget || functions.sections.contains_key(name);
    let optimize = |module: &mut ir::Module, after_inline| {
        forge_opt::optimize_module_hooked_for_target_pgo(
            module,
            opts.opt_level,
            after_inline,
            &opts.triple,
            policy,
            pre_opt_pgo && is_pgo_gen,
        );
    };
    let picked: Vec<ir::FuncId> =
        module.defined_funcs().filter(|&(id, f)| alone(&module.decls.func(id).name, f)).map(|(id, _)| id).collect();
    if picked.is_empty() {
        optimize(&mut module, after_inline);
    } else if opts.opt_level != OptLevel::O0
        && after_inline.is_none()
        && let Some(held) = forge_opt::hold::hold(&mut module, |id, _| picked.contains(&id))
    {
        optimize(&mut module, None);
        for id in held.restore(&mut module) {
            let f = module.bodies[id.index()].as_mut().unwrap();
            if f.layout.len() > budget {
                forge_opt::compact::compact(f);
            } else if !f.has_returns_twice {
                forge_opt::optimize_function(f, &module.decls, opts.opt_level);
            }
        }
        forge_opt::inline::remove_dead_functions(&mut module);
    } else {
        module.decls.x86_64 = opts.triple.starts_with("x86_64-");
        module.decls.aarch64 =
            opts.triple.starts_with("aarch64-") || opts.triple.starts_with("arm64-");
        for f in module.bodies.iter_mut().flatten() {
            if opts.opt_level == OptLevel::O0 || f.has_returns_twice {
                continue;
            }
            if f.layout.len() > budget {
                forge_opt::compact::compact(f);
            } else {
                forge_opt::optimize_function(f, &module.decls, opts.opt_level);
            }
        }
        // Local passes skip the inliner's module-wide reachability sweep.
        // Dead internal bodies may still refer to unresolved externs.
        if opts.opt_level != OptLevel::O0 {
            forge_opt::inline::remove_dead_functions(&mut module);
        }
    }
    if functions.remove_unused && opts.opt_level == OptLevel::O0 {
        forge_opt::inline::remove_dead_functions(&mut module);
    }
    add_phase_time(&OPT_NANOS, started);
    lap("optimize");
    if opts.verify {
        ir::verify::verify_module(&module).map_err(|e| Error(format!("after optimization: {e}")))?;
    }
    if module.decls.unwind {
        for body in module.bodies.iter_mut().flatten() {
            ir::unwind::split_unwind_edges(body);
            // Catch clauses whose calls are gone need no type table entry
            // (nor their `typeinfo` at link time).
            body.prune_eh();
        }
        ir::unwind::declare_unwind_resume(&mut module);
    }
    if let Some(fa) = &opts.forge_alloc {
        lower_forge_allocator(&mut module, fa);
        if opts.verify {
            ir::verify::verify_module(&module).map_err(|e| Error(format!("after forge allocator lowering: {e}")))?;
        }
    } else if let Some(sa) = &opts.system_alloc {
        call_system_allocator(&mut module, sa, &opts.import_redirects);
    }
    for (from, to) in &opts.import_redirects {
        module.decls.redirect_import(from, to);
    }
    if opts.opt_level >= OptLevel::O2 {
        forge_opt::share_dealloc_alignments(&mut module);
    }
    if !opts.private_statics.is_empty() {
        for name in &opts.private_statics {
            if let Some(id) = module.decls.data_by_name(name) {
                module.decls.datas[id.index()].linkage = ir::Linkage::Local;
            }
        }
        forge_opt::inline::remove_dead_functions(&mut module);
    }
    let pgo_layout = match &opts.pgo {
        PgoMode::Off => None,
        PgoMode::Gen { output_path, atomic } => {
            if !pre_opt_pgo
                && let Some(target) = pgo_target
            {
                let pgo_stats = forge_opt::pgo::instrument_module(&mut module, target, output_path, *atomic);
                instrumented = Some(pgo_stats.clone());
                if opts.verify {
                    ir::verify::verify_module(&module).map_err(|e| Error(format!("after PGO instrumentation: {e}")))?;
                }
                if time {
                    ir::time::print(format_args!(
                        "pgo-gen: instrumented {} fns ({} counters) -> {}",
                        pgo_stats.instrumented_funcs,
                        pgo_stats.total_counters,
                        output_path.escape_debug()
                    ));
                }
            }
            None
        }
        PgoMode::Use(profile) => {
            let pgo_stats = if let Some(stats) = pgo_apply_stats {
                stats
            } else {
                let stats = forge_opt::pgo::apply_profile(&mut module, profile);
                if opts.opt_level >= OptLevel::O2 {
                    let decls = &module.decls;
                    for body in module.bodies.iter_mut().flatten() {
                        if forge_opt::pgo::has_hot_pgo(body) {
                            let peeled = forge_opt::pgo::peel_hot_switches_func(body);
                            forge_opt::layout::layout(body, Some(decls));
                            if peeled {
                                forge_opt::compact::compact(body);
                            }
                        }
                    }
                    if !module.decls.ptr_32 {
                        forge_opt::pgo_split::run(&mut module);
                    }
                }
                stats
            };
            let layout = forge_opt::pgo::compute_c3_layout(&module);
            if time {
                ir::time::print(format_args!(
                    "pgo: matched {}/{} fns ({} hot, {} cold, {} mismatched)",
                    pgo_stats.matched, pgo_stats.total, pgo_stats.hot, pgo_stats.cold, pgo_stats.mismatched
                ));
            }
            applied = Some(pgo_stats);
            Some(layout)
        }
    };
    // Stamp any helper functions synthesized during optimization or post-opt
    // PGO (cold_outline, cold_args, merge_funcs, share_dealloc_alignments,
    // pgo::instrument_module, etc.) before codegen.
    propagate_opt_size(&mut module, opts.inline_policy);
    // The optimizer compacts stack slots in first-use order. Resolve
    // original variable IDs before slot coloring and machine emission.
    if let Some(debug) = module.decls.debug.as_mut()
        && !debug.vars.is_empty()
        && isa.triple().format != codegen::BinaryFormat::Coff
    {
        debug.vars.retain_mut(|var| {
            let Some(body) = module.bodies.get(var.func.index()).and_then(Option::as_ref) else {
                return false;
            };
            if body.debug_slot_map.is_empty() {
                // A replacement body need not have the original slots.
                return opts.opt_level == OptLevel::O0;
            }
            let Some(slot) = var.slot.and_then(|s| body.debug_slot_map.get(s as usize)) else {
                return false;
            };
            if var.offset != 0
                || !slot.is_valid()
                || body
                    .slots
                    .get(slot.index())
                    .is_none_or(|s| s.size != var.type_size)
            {
                return false;
            }
            var.slot = Some(slot.0);
            true
        });
    }
    lap("prepare");
    let started = phase_start();
    let fast = opts.opt_level == OptLevel::O0 && opts.fast_o0 && !fast_o0_disabled();
    let (mut funcs, mut stats) = compile_functions_with_layout_consuming(
        &*isa,
        &mut module,
        opts.threads,
        pgo_layout.as_ref(),
        fast,
        is_pgo_gen,
        opts.relocatable_jump_tables,
        budget,
    )?;
    if opts.opt_level != OptLevel::O0 && opts.share_bodies {
        forge_object::share_bodies(isa.triple(), &module.decls, &mut funcs);
    }
    stats.instrumented = instrumented;
    stats.applied = applied;
    lap("codegen");
    let object_opts = forge_object::ObjectOptions {
        unwind_info: opts.unwind_info,
        fold_identical: opts.opt_level != OptLevel::O0 && opts.fold_identical && !is_pgo_gen,
        keep_functions: opts.opt_level < OptLevel::O2,
        static_reloc: opts.static_reloc,
        no_unique_section_names: opts.no_unique_section_names,
        function_sections: opts.function_sections,
        section_groups: opts.section_groups,
        function_section_names: functions.sections,
        ir_payload: opts.ir_payload.clone(),
    };
    let obj = emit_object(isa.triple(), &module.decls, &funcs, object_opts)
        .map_err(|e| Error(e.to_string()))?;
    add_phase_time(&CODEGEN_NANOS, started);
    lap("object");
    stats.code_bytes = funcs.iter().map(|(_, f)| f.code.len()).sum();
    // The object is written: remaining declarations and compiled code are
    // freed on another thread (IR bodies were already dropped during codegen).
    // If the thread cannot be started, the closure is dropped here.
    if funcs.len() >= 2048 {
        let _ = std::thread::Builder::new().spawn(move || drop((funcs, module)));
    } else {
        drop(funcs);
        drop(module);
    }
    if time {
        lap("free");
        let text: Vec<String> = phases.iter().map(|(n, d)| format!("{n} {:.1}", d.as_secs_f64() * 1e3)).collect();
        ir::time::print(format_args!("phases (ms): {}", text.join(", ")));
    }
    Ok((obj, stats))
}

/// A library whose native code is deferred: the optimizer's first phase
/// runs, `after_inline` sees the module (see
/// `forge_opt::optimize_module_early`) and the object returned is a stub
/// that only defines the data symbol `marker`. [`compile_module`] on the
/// module the hook saw gives the object this would otherwise have made.
pub fn compile_module_deferred(
    module: ir::Module,
    opts: &CompileOptions,
    after_inline: &mut dyn FnMut(&ir::Module),
    marker: &str,
) -> Result<Vec<u8>, Error> {
    compile_module_deferred_with_marker(module, opts, &mut |m| {
        after_inline(m);
        Ok(marker.to_owned())
    })
}

/// Emit the stub after the sidecar writer supplies its content-dependent
/// symbol. The archive and the sidecar can then be checked as a pair.
pub fn compile_module_deferred_with_marker(
    mut module: ir::Module,
    opts: &CompileOptions,
    after_inline: &mut dyn FnMut(&ir::Module) -> Result<String, String>,
) -> Result<Vec<u8>, Error> {
    let isa = lookup_isa(&opts.triple)?;
    if opts.verify {
        ir::verify::verify_module(&module).map_err(|e| Error(e.to_string()))?;
    }
    let mut marker = Err("deferred module was not written".to_owned());
    let started = phase_start();
    module.decls.x86_64 = opts.triple.starts_with("x86_64-");
    module.decls.aarch64 = opts.triple.starts_with("aarch64-") || opts.triple.starts_with("arm64-");
    module.decls.msvc_eh = opts.triple.ends_with("-windows-msvc");
    module.decls.dot_product = isa.dot_product();
    let policy = propagate_opt_size(&mut module, opts.inline_policy);
    forge_opt::optimize_module_early_with_policy(&mut module, opts.opt_level, policy, &mut |m| marker = after_inline(m));
    add_phase_time(&OPT_NANOS, started);
    stub_object(&*isa, &marker.map_err(Error)?)
}

pub const DEFERRED_SYMBOL_PREFIX: &str = "__forge_deferred_native_code_";

/// Read the archive index, including when its sidecar is missing.
/// Reading individual archive ranges avoids loading object code or metadata.
pub fn deferred_symbol(rlib: &std::path::Path, crate_marker: Option<&str>) -> Option<String> {
    use object::read::{ReadCache, archive::ArchiveFile};
    let file = ReadCache::new(std::fs::File::open(rlib).ok()?);
    let archive = ArchiveFile::parse(&file).ok()?;
    archive.symbols().ok()??.flatten().find_map(|symbol| {
        let name = std::str::from_utf8(symbol.name()).ok()?;
        // Mach-O decorates the marker with a leading underscore. ELF and
        // AMD64 COFF record its IR spelling directly in the archive index.
        let name = [name, name.strip_prefix('_')?].into_iter().find(|s| s.starts_with(DEFERRED_SYMBOL_PREFIX))?;
        let matches_crate = crate_marker.is_none_or(|marker| {
            name == marker || name.strip_prefix(marker).and_then(|s| s.strip_prefix('_'))
                .is_some_and(|id| id.len() == 32 && id.bytes().all(|b| b.is_ascii_hexdigit()))
        });
        matches_crate.then(|| name.to_owned())
    })
}

/// The object [`compile_module_deferred`] returns.
pub fn stub_object(isa: &dyn TargetIsa, marker: &str) -> Result<Vec<u8>, Error> {
    let mut stub = ir::Module::new();
    stub.decls.ptr_32 = isa.pointer_bytes() == 4;
    let id = stub.decls.declare_data(marker, ir::Linkage::Export, ir::DataKind::ReadOnly);
    stub.decls.define_data(id, 1, vec![0], Vec::new());
    let object_opts = forge_object::ObjectOptions { unwind_info: true, fold_identical: false, ..Default::default() };
    forge_object::write_object(isa.triple(), &stub.decls, &[], &object_opts).map_err(|e| Error(e.to_string()))
}

/// Is `x << shift`, for an `x` of `bits` bits, a multiple of `align` (a
/// power of two) whenever it is not zero? Forge IR shifts by the amount
/// masked to the operand's width (`shift & (bits - 1)`), as the machines
/// do: an `i32` shifted by 32 is not shifted at all, so the amount must be
/// masked by the width of the value, not always by 63.
fn shift_meets_align(bits: u32, shift: u64, align: u64) -> bool {
    debug_assert!(bits.is_power_of_two() && align.is_power_of_two());
    (shift & u64::from(bits - 1)) >= u64::from(align.trailing_zeros())
}

/// See [`CompileOptions::forge_alloc`].
///
/// Runs after optimization (`heapfwd`, `heap2stack`, `dse`, constant propagation)
/// so dead or stack-promotable allocations are already gone. Lowers constant small
/// allocator calls directly to `__forge_v1_alloc_class`,
/// `__forge_v1_alloc_zeroed_class`, `__forge_v1_free_class`, and
/// `__forge_v1_realloc_class` (using `forge_allocator_core::size_class`), elides
/// same-class small `realloc` calls, and redirects remaining global allocator
/// calls directly to `__forge_v1_*` when allowed.
fn lower_forge_allocator(module: &mut ir::Module, fa: &ForgeAlloc) {
    use ir::{FuncId, Inst, InstData, Linkage, Signature, Type};

    let is_fast = fa.layout_id == forge_allocator_core::LAYOUT_ID_FAST;
    let is_hardened = fa.layout_id == forge_allocator_core::LAYOUT_ID_HARDENED;
    if module.decls.ptr_32 || (!is_fast && !is_hardened) {
        return;
    }
    let allow_fast_path = fa.allow_fast_path && is_fast;
    if !fa.allow_redirect && !allow_fast_path {
        return;
    }

    const GENERIC: [&str; 4] = [
        "__forge_v1_alloc",
        "__forge_v1_zalloc",
        "__forge_v1_free_sized",
        "__forge_v1_realloc",
    ];
    const CLASS_ALLOC: &str = "__forge_v1_alloc_class";
    const CLASS_ZALLOC: &str = "__forge_v1_alloc_zeroed_class";
    const CLASS_FREE: &str = "__forge_v1_free_class";
    const CLASS_REALLOC: &str = "__forge_v1_realloc_class";

    let generic_sig = |k: usize| match k {
        0 | 1 => Signature::new(&[Type::PTR; 2], &[Type::PTR]),
        2 => Signature::new(&[Type::PTR; 3], &[]),
        _ => Signature::new(&[Type::PTR; 4], &[Type::PTR]),
    };
    let class_alloc_sig = Signature::new(&[Type::PTR], &[Type::PTR]);
    let class_zalloc_sig = Signature::new(&[Type::PTR, Type::PTR], &[Type::PTR]);
    let class_free_sig = Signature::new(&[Type::PTR, Type::PTR], &[]);
    let class_realloc_sig = Signature::new(&[Type::PTR; 4], &[Type::PTR]);

    let can_import = |d: &ir::ModuleDecls, name: &str, sig: &Signature| -> bool {
        d.data_by_name(name).is_none()
            && d.func_by_name(name).is_none_or(|id| {
                let f = d.func(id);
                f.linkage == Linkage::Import && f.sig == *sig
            })
    };

    let d = &module.decls;
    let wrapper_ids: [Option<FuncId>; 4] = std::array::from_fn(|k| {
        d.func_by_name(&fa.names[k])
            .filter(|&id| d.func(id).sig == generic_sig(k))
    });
    let generic_existing: [Option<FuncId>; 4] = std::array::from_fn(|k| {
        d.func_by_name(GENERIC[k])
            .filter(|&id| d.func(id).linkage == Linkage::Import && d.func(id).sig == generic_sig(k))
    });
    if wrapper_ids.iter().all(Option::is_none) && generic_existing.iter().all(Option::is_none) {
        return;
    }

    let can_generic: [bool; 4] = std::array::from_fn(|k| can_import(d, GENERIC[k], &generic_sig(k)));
    let can_class_alloc = allow_fast_path && can_import(d, CLASS_ALLOC, &class_alloc_sig);
    let can_class_zalloc = allow_fast_path && can_import(d, CLASS_ZALLOC, &class_zalloc_sig);
    let can_class_free = allow_fast_path && can_import(d, CLASS_FREE, &class_free_sig);
    let can_class_realloc = allow_fast_path && can_import(d, CLASS_REALLOC, &class_realloc_sig);

    #[derive(Clone, Copy)]
    enum Rewrite {
        AllocClass(usize),
        AllocZeroedClass(usize),
        FreeClass(usize),
        ReallocElide,
        ReallocClass {
            old_class: usize,
            new_class: usize,
            copy_bytes: usize,
        },
        Generic(usize),
    }

    let mut generic_ids: [Option<FuncId>; 4] = generic_existing;
    let mut class_alloc_id: Option<FuncId> = None;
    let mut class_zalloc_id: Option<FuncId> = None;
    let mut class_free_id: Option<FuncId> = None;
    let mut class_realloc_id: Option<FuncId> = None;
    let decls = &mut module.decls;
    let mut todo: Vec<(ir::Block, Inst, Rewrite)> = Vec::new();

    for (func_idx, slot) in module.bodies.iter_mut().enumerate() {
        let Some(body) = slot.as_mut() else { continue };
        let self_id = FuncId::new(func_idx);
        // Never rewrite the exported shim wrappers themselves (in fat LTO).
        if wrapper_ids.contains(&Some(self_id)) {
            continue;
        }
        todo.clear();
        for (block, inst) in body.layout_insts() {
            let InstData::Call { callee, args } = *body.inst(inst) else { continue };
            let (op, is_wrapper) = if let Some(k) = wrapper_ids.iter().position(|&x| x == Some(callee)) {
                (k, true)
            } else if let Some(k) = generic_existing.iter().position(|&x| x == Some(callee)) {
                (k, false)
            } else {
                continue;
            };

            let a = body.list(args);
            let cst = |v: ir::Value| match body.value_inst_data(body.resolve(v)) {
                Some(&InstData::Iconst { imm, .. }) => Some(imm as u64),
                _ => None,
            };
            let is_invoke_call = matches!(
                body.block_insts(block),
                [.., c, t] if *c == inst && matches!(body.inst(*t), InstData::Invoke { .. })
            );

            if op == 0
                && can_class_alloc
                && a.len() == 2
                && body.num_results(inst) == 1
                && let (Some(size), Some(align)) = (cst(a[0]), cst(a[1]))
                && size > 0
                && align.is_power_of_two()
                && let Ok(size_u) = usize::try_from(size)
                && let Ok(align_u) = usize::try_from(align)
                && let Some(class) = forge_allocator_core::size_class(size_u, align_u)
            {
                todo.push((block, inst, Rewrite::AllocClass(class)));
            } else if op == 1
                && can_class_zalloc
                && a.len() == 2
                && body.num_results(inst) == 1
                && let (Some(size), Some(align)) = (cst(a[0]), cst(a[1]))
                && size > 0
                && align.is_power_of_two()
                && let Ok(size_u) = usize::try_from(size)
                && let Ok(align_u) = usize::try_from(align)
                && let Some(class) = forge_allocator_core::size_class(size_u, align_u)
            {
                todo.push((block, inst, Rewrite::AllocZeroedClass(class)));
            } else if op == 2
                && can_class_free
                && a.len() == 3
                && body.num_results(inst) == 0
                && let (Some(size), Some(align)) = (cst(a[1]), cst(a[2]))
                && size > 0
                && align.is_power_of_two()
                && let Ok(size_u) = usize::try_from(size)
                && let Ok(align_u) = usize::try_from(align)
                && let Some(class) = forge_allocator_core::size_class(size_u, align_u)
            {
                todo.push((block, inst, Rewrite::FreeClass(class)));
            } else if op == 3
                && allow_fast_path
                && a.len() == 4
                && body.num_results(inst) == 1
                && let (Some(old_size), Some(align), Some(new_size)) = (cst(a[1]), cst(a[2]), cst(a[3]))
                && old_size > 0
                && new_size > 0
                && align.is_power_of_two()
                && let Ok(old_u) = usize::try_from(old_size)
                && let Ok(align_u) = usize::try_from(align)
                && let Ok(new_u) = usize::try_from(new_size)
                && let (Some(old_class), Some(new_class)) = (
                    forge_allocator_core::size_class(old_u, align_u),
                    forge_allocator_core::size_class(new_u, align_u),
                )
            {
                if old_class == new_class && !is_invoke_call {
                    todo.push((block, inst, Rewrite::ReallocElide));
                } else if new_class > old_class && can_class_realloc {
                    todo.push((
                        block,
                        inst,
                        Rewrite::ReallocClass {
                            old_class,
                            new_class,
                            copy_bytes: old_u.min(new_u),
                        },
                    ));
                } else if is_wrapper && fa.allow_redirect && can_generic[op] {
                    todo.push((block, inst, Rewrite::Generic(op)));
                }
            } else if is_wrapper && fa.allow_redirect && can_generic[op] {
                todo.push((block, inst, Rewrite::Generic(op)));
            }
        }

        if todo.is_empty() {
            continue;
        }

        let mut elided = false;
        for &(block, inst, rewrite) in &todo {
            let InstData::Call { callee: old, args } = *body.inst(inst) else { unreachable!() };
            let old_nounwind = decls.func(old).nounwind;
            match rewrite {
                Rewrite::AllocClass(class) => {
                    let target = *class_alloc_id.get_or_insert_with(|| {
                        let id = decls.declare_func(CLASS_ALLOC, class_alloc_sig.clone(), Linkage::Import);
                        decls.funcs[id.index()].nounwind = true;
                        id
                    });
                    let k_inst = body.make_inst(
                        InstData::Iconst { ty: Type::PTR, imm: class as i64 },
                        &[Type::PTR],
                    );
                    body.copy_loc(inst, k_inst);
                    let k_val = body.first_result(k_inst);
                    let pos = body.blocks[block.index()]
                        .insts
                        .iter()
                        .position(|&x| x == inst)
                        .expect("call instruction present in block");
                    body.blocks[block.index()].insts.insert(pos, k_inst);
                    let new_args = body.make_list(&[k_val]);
                    body.insts[inst.index()] = InstData::Call { callee: target, args: new_args };
                }
                Rewrite::AllocZeroedClass(class) => {
                    let target = *class_zalloc_id.get_or_insert_with(|| {
                        let id = decls.declare_func(CLASS_ZALLOC, class_zalloc_sig.clone(), Linkage::Import);
                        decls.funcs[id.index()].nounwind = true;
                        id
                    });
                    let size_val = body.list(args)[0];
                    let k_inst = body.make_inst(
                        InstData::Iconst { ty: Type::PTR, imm: class as i64 },
                        &[Type::PTR],
                    );
                    body.copy_loc(inst, k_inst);
                    let k_val = body.first_result(k_inst);
                    let pos = body.blocks[block.index()]
                        .insts
                        .iter()
                        .position(|&x| x == inst)
                        .expect("call instruction present in block");
                    body.blocks[block.index()].insts.insert(pos, k_inst);
                    let new_args = body.make_list(&[k_val, size_val]);
                    body.insts[inst.index()] = InstData::Call { callee: target, args: new_args };
                }
                Rewrite::FreeClass(class) => {
                    let target = *class_free_id.get_or_insert_with(|| {
                        let id = decls.declare_func(CLASS_FREE, class_free_sig.clone(), Linkage::Import);
                        decls.funcs[id.index()].nounwind = true;
                        id
                    });
                    let ptr_val = body.list(args)[0];
                    let k_inst = body.make_inst(
                        InstData::Iconst { ty: Type::PTR, imm: class as i64 },
                        &[Type::PTR],
                    );
                    body.copy_loc(inst, k_inst);
                    let k_val = body.first_result(k_inst);
                    let pos = body.blocks[block.index()]
                        .insts
                        .iter()
                        .position(|&x| x == inst)
                        .expect("call instruction present in block");
                    body.blocks[block.index()].insts.insert(pos, k_inst);
                    let new_args = body.make_list(&[ptr_val, k_val]);
                    body.insts[inst.index()] = InstData::Call { callee: target, args: new_args };
                }
                Rewrite::ReallocElide => {
                    let ptr_val = body.list(args)[0];
                    let res_val = body.first_result(inst);
                    body.replace_uses(res_val, ptr_val);
                    let pos = body.blocks[block.index()]
                        .insts
                        .iter()
                        .position(|&x| x == inst)
                        .expect("call instruction present in block");
                    body.blocks[block.index()].insts.remove(pos);
                    elided = true;
                }
                Rewrite::ReallocClass {
                    old_class,
                    new_class,
                    copy_bytes,
                } => {
                    let target = *class_realloc_id.get_or_insert_with(|| {
                        let id = decls.declare_func(CLASS_REALLOC, class_realloc_sig.clone(), Linkage::Import);
                        decls.funcs[id.index()].nounwind = true;
                        id
                    });
                    let ptr_val = body.list(args)[0];
                    let old_k_inst = body.make_inst(
                        InstData::Iconst { ty: Type::PTR, imm: old_class as i64 },
                        &[Type::PTR],
                    );
                    let new_k_inst = body.make_inst(
                        InstData::Iconst { ty: Type::PTR, imm: new_class as i64 },
                        &[Type::PTR],
                    );
                    let copy_inst = body.make_inst(
                        InstData::Iconst { ty: Type::PTR, imm: copy_bytes as i64 },
                        &[Type::PTR],
                    );
                    body.copy_loc(inst, old_k_inst);
                    body.copy_loc(inst, new_k_inst);
                    body.copy_loc(inst, copy_inst);
                    let old_k_val = body.first_result(old_k_inst);
                    let new_k_val = body.first_result(new_k_inst);
                    let copy_val = body.first_result(copy_inst);
                    let pos = body.blocks[block.index()]
                        .insts
                        .iter()
                        .position(|&x| x == inst)
                        .expect("call instruction present in block");
                    body.blocks[block.index()]
                        .insts
                        .splice(pos..pos, [old_k_inst, new_k_inst, copy_inst]);
                    let new_args = body.make_list(&[ptr_val, old_k_val, new_k_val, copy_val]);
                    body.insts[inst.index()] = InstData::Call { callee: target, args: new_args };
                }
                Rewrite::Generic(op) => {
                    let target = *generic_ids[op].get_or_insert_with(|| {
                        let id = decls.declare_func(GENERIC[op], generic_sig(op), Linkage::Import);
                        decls.funcs[id.index()].nounwind |= old_nounwind;
                        id
                    });
                    body.insts[inst.index()] = InstData::Call { callee: target, args };
                }
            }
        }
        if elided {
            body.resolve_all_aliases();
        }
        forge_opt::dce::dce(body);
    }
}

/// See [`CompileOptions::system_alloc`].
fn call_system_allocator(module: &mut ir::Module, sa: &SystemAlloc, redirects: &[(String, String)]) {
    use ir::{InstData, Linkage, Signature, Type};
    let (names, malloc_align) = (&sa.names, sa.malloc_align.max(1));
    const LIBC: [&str; 3] = ["malloc", "free", "realloc"];
    let signature = |k| match k {
        0 => Signature::new(&[Type::PTR], &[Type::PTR]),
        1 => Signature::new(&[Type::PTR], &[]),
        _ => Signature::new(&[Type::PTR, Type::PTR], &[Type::PTR]),
    };
    let ids = [0, 1, 2].map(|k| {
        // A CGU may only take the symbol's address, or have its own local
        // definition with this spelling. Such a declaration cannot serve as
        // the target of the C allocator call.
        let d = &module.decls;
        // Under LTO the executable's __rust_* wrapper can already have
        // inlined, leaving direct calls to the imported __rdl_* function.
        // Only follow the exact forwarding pair supplied by the frontend
        // for a known system allocator, never infer it from a symbol suffix.
        let imported = |name: &str| d.func_by_name(name).filter(|&id| d.func(id).linkage == Linkage::Import);
        let wrapper = imported(&names[k]).or_else(|| {
            let (_, to) = redirects.iter().find(|(from, _)| *from == names[k])?;
            let id = imported(to)?;
            let expected = match k {
                0 => Signature::new(&[Type::PTR; 2], &[Type::PTR]),
                1 => Signature::new(&[Type::PTR; 3], &[]),
                _ => Signature::new(&[Type::PTR; 4], &[Type::PTR]),
            };
            (d.func(id).sig == expected).then_some(id)
        })?;
        if d.data_by_name(LIBC[k]).is_some()
            || d.func_by_name(LIBC[k]).is_some_and(|id| {
                let target = d.func(id);
                target.linkage != Linkage::Import || target.sig != signature(k)
            })
        {
            return None;
        }
        Some(wrapper)
    });
    if ids.iter().all(|i| i.is_none()) {
        return;
    }
    let mut libc: [Option<ir::FuncId>; 3] = [None; 3];
    let decls = &mut module.decls;
    let mut todo: Vec<(ir::Inst, usize)> = Vec::new();
    for body in module.bodies.iter_mut().flatten() {
        todo.clear();
        for (_, i) in body.layout_insts() {
            let InstData::Call { callee, args } = *body.inst(i) else { continue };
            let Some(k) = ids.iter().position(|&x| x == Some(callee)) else { continue };
            let a = body.list(args);
            let cst = |v: ir::Value| match body.value_inst_data(body.resolve(v)) {
                Some(&InstData::Iconst { imm, .. }) => Some(imm as u64),
                _ => None,
            };
            let small = |align: ir::Value, size: ir::Value| {
                let Some(al @ (1 | 2 | 4 | 8 | 16)) = cst(align) else { return false };
                if al <= malloc_align || cst(size).is_some_and(|s| s >= al) {
                    return true;
                }
                // GlobalAlloc requires a nonzero size. An array's byte count
                // divisible by its alignment therefore meets glibc's size test.
                match body.value_inst_data(size) {
                    Some(&InstData::Binary { op: ir::BinaryOp::Ishl, args: [_, bits] }) =>
                        cst(bits).is_some_and(|b| shift_meets_align(body.value_type(size).bits(), b, al)),
                    Some(&InstData::Binary { op: ir::BinaryOp::Imul | ir::BinaryOp::Band, args }) =>
                        args.into_iter().any(|v| cst(v).is_some_and(|k| k.is_multiple_of(al))),
                    _ => false,
                }
            };
            let ok = match k {
                0 => a.len() == 2 && body.num_results(i) == 1 && small(a[1], a[0]),
                1 => a.len() == 3 && body.num_results(i) == 0,
                _ => a.len() == 4 && body.num_results(i) == 1 && small(a[2], a[3]),
            };
            if ok {
                todo.push((i, k));
            }
        }
        for &(i, k) in &todo {
            let InstData::Call { callee: old, args } = *body.inst(i) else { unreachable!() };
            let a = body.list(args);
            let (vals, n): ([ir::Value; 2], usize) = match k {
                0 => ([a[0], a[0]], 1),
                1 => ([a[0], a[0]], 1),
                _ => ([a[0], a[3]], 2),
            };
            let id = *libc[k].get_or_insert_with(|| {
                let id = decls.declare_func(LIBC[k], signature(k), Linkage::Import);
                let nounwind = decls.func(old).nounwind;
                decls.funcs[id.index()].nounwind |= nounwind;
                id
            });
            let args = body.make_list(&vals[..n]);
            body.insts[i.index()] = InstData::Call { callee: id, args };
        }
        // Size and alignment arithmetic can now be dead, in particular
        // the multiply of a vector's capacity by its element size.
        if !todo.is_empty() {
            forge_opt::dce::dce(body);
        }
    }
}

/// Runs the optimizer on `module` (exposed for tools and benchmarks).
pub fn optimize_module(module: &mut ir::Module, level: OptLevel) {
    forge_opt::optimize_module(module, level);
}

/// Writes the object file for already compiled functions.
pub fn codegen_object(isa: &dyn TargetIsa, module: &ir::Module, funcs: &[(ir::FuncId, CompiledFunction)]) -> Vec<u8> {
    forge_object::write_object(isa.triple(), &module.decls, funcs, &forge_object::ObjectOptions { unwind_info: true, fold_identical: false, ..Default::default() })
        .expect("object writing failed")
}

impl CompileStats {
    pub fn code_bytes_or(&self, funcs: &[(ir::FuncId, CompiledFunction)]) -> usize {
        if self.code_bytes > 0 { self.code_bytes } else { funcs.iter().map(|(_, f)| f.code.len()).sum() }
    }
}

/// `FORGE_NO_FAST_O0=1` disables the fast `-O0` backend codegen path.
fn fast_o0_disabled_value(val: Option<&str>) -> bool {
    val.is_some_and(|v| !v.is_empty() && v != "0")
}

fn fast_o0_disabled() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| fast_o0_disabled_value(std::env::var("FORGE_NO_FAST_O0").ok().as_deref()))
}

/// Compiles every defined function of `module` (in parallel when worth it).
/// Results are in `FuncId` order.
pub fn compile_functions(
    isa: &dyn TargetIsa,
    module: &ir::Module,
    threads: usize,
) -> Result<(Vec<(ir::FuncId, CompiledFunction)>, CompileStats), Error> {
    compile_functions_with_layout(isa, module, threads, None, false, false)
}

/// Compiles every defined function of `module`, dropping each IR function body
/// as soon as codegen for that function finishes while leaving `module.decls`
/// intact for object writing. `module.bodies` is taken up front and is left
/// empty even if compilation returns an error.
pub fn compile_functions_consuming(
    isa: &dyn TargetIsa,
    module: &mut ir::Module,
    threads: usize,
) -> Result<(Vec<(ir::FuncId, CompiledFunction)>, CompileStats), Error> {
    compile_functions_with_layout_consuming(isa, module, threads, None, false, false, false, usize::MAX)
}

/// Hints to the system allocator to return freed heap pages to the OS.
pub fn release_free_pages() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        unsafe extern "C" {
            fn malloc_trim(pad: usize) -> core::ffi::c_int;
        }
        // One thread at a time. rustc brings jemalloc, so this can be the
        // first use of glibc's own allocator, and up to some version
        // `malloc_trim` then sets it up without a lock: a second thread got
        // an arena that was half made, or both counted as its first user, and
        // the process died here or when the second one ended.
        static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: glibc `malloc_trim(0)` releases free top-of-heap memory back
        // to the OS, and no other call of ours runs beside it.
        unsafe {
            malloc_trim(0);
        }
    }
}

/// Whether function `id` is placed in a cold section under `layout`.
fn placed_cold(decls: &ir::ModuleDecls, layout: Option<&forge_opt::pgo::PgoLayout>, id: ir::FuncId) -> bool {
    match layout {
        Some(l) => l.is_cold.get(id.index()).copied().unwrap_or(false),
        None => {
            let d = decls.func(id);
            d.cold || d.noreturn
        }
    }
}

/// Whether function `id` may skip optional fetch padding: it must be cold
/// *and* end up in a cold section (a `noreturn`-only declaration is placed
/// in the cold section, as on main, but never skips padding here, and a
/// measured hot PGO entry count overrides a static `cold` hint). Diverging
/// (`-> !`) functions commonly host hot worker/event loops, so `noreturn`
/// alone never skips padding.
fn padding_cold_for(
    decls: &ir::ModuleDecls,
    layout: Option<&forge_opt::pgo::PgoLayout>,
    id: ir::FuncId,
    func: &ir::Function,
) -> bool {
    match layout {
        Some(l) => l.is_cold.get(id.index()).copied().unwrap_or(false),
        None => decls.func(id).cold && func.pgo_entry_count.is_none_or(|count| count == 0),
    }
}

#[allow(clippy::too_many_arguments)]
fn compile_one(
    isa: &dyn TargetIsa,
    decls: &ir::ModuleDecls,
    layout: Option<&forge_opt::pgo::PgoLayout>,
    cache: Option<&ir::body_cache::FunctionCache>,
    relocatable_jump_tables: bool,
    id: ir::FuncId,
    f: &ir::Function,
    ctx: &mut codegen::CodegenContext,
) -> Result<CompiledFunction, CodegenError> {
    let key = cache.and_then(|c| c.key(id, f, decls));
    let mut compile = || {
        ctx.relocatable_jump_tables = relocatable_jump_tables;
        ctx.function_cold = Some(padding_cold_for(decls, layout, id, f));
        let mut compiled = isa.compile_function(decls, f, ctx)?;
        compiled.align = compiled.align.max(decls.func(id).align);
        Ok::<_, CodegenError>(compiled)
    };
    if let (Some(c), Some(key)) = (cache, &key)
        && let Some(compiled) = c.restore(key)
    {
        c.check_hit(&f.name, &compiled, || compile().expect("compiled before"));
        return Ok(compiled);
    }
    let compiled = match &key {
        Some(key) => key.track(compile),
        None => compile(),
    }?;
    if let (Some(c), Some(key)) = (cache, &key) {
        c.record(key, &compiled);
    }
    Ok(compiled)
}

/// Compile into final output slots in the requested order. Each worker
/// takes exclusive access to one input and its corresponding result, so
/// neither IR bodies nor code buffers need per-thread staging vectors.
fn compile_scheduled<T: Send>(
    work: Vec<(ir::FuncId, T)>,
    sizes: &[usize],
    threads: usize,
    fast: bool,
    pgo_gen: bool,
    compile: impl Fn(ir::FuncId, T, &mut codegen::CodegenContext) -> Result<CompiledFunction, CodegenError> + Sync,
) -> Result<(Vec<(ir::FuncId, CompiledFunction)>, CompileStats), Error> {
    use std::sync::Mutex;

    debug_assert_eq!(work.len(), sizes.len());
    let total: usize = sizes.iter().sum();
    // With zero explicit threads the jobserver budget can grow during codegen.
    let max_threads = if threads == 0 { ir::threads::limit() } else { threads };
    let nthreads = max_threads.min(work.len()).min(1 + total / 2000).max(1);
    let mut stats = CompileStats { functions: work.len(), ir_insts: total, threads_used: nthreads, ..Default::default() };
    let mut funcs = Vec::with_capacity(work.len());
    if nthreads <= 1 {
        let mut ctx = codegen::CodegenContext::new();
        ctx.fast = fast;
        ctx.pgo_gen = pgo_gen;
        for (id, body) in work {
            funcs.push((id, compile(id, body, &mut ctx)?));
        }
    } else {
        // Biggest functions first for better load balance.
        let mut order: Vec<usize> = (0..work.len()).collect();
        order.sort_by_key(|&k| std::cmp::Reverse(sizes[k]));
        funcs.extend(work.iter().map(|(id, _)| (*id, CompiledFunction::default())));
        let jobs: Vec<_> = work.into_iter().zip(&mut funcs)
            .map(|((_, body), slot)| Mutex::new(Some((body, slot))))
            .collect();
        let next = AtomicUsize::new(0);
        let first_error = Mutex::new(None::<(usize, CodegenError)>);
        let worker = || {
            let mut ctx = codegen::CodegenContext::new();
            ctx.fast = fast;
            ctx.pgo_gen = pgo_gen;
            loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= order.len() {
                    break;
                }
                let k = order[i];
                let (body, slot) = jobs[k].lock().unwrap().take().unwrap();
                match compile(slot.0, body, &mut ctx) {
                    Ok(cf) => slot.1 = cf,
                    Err(e) => {
                        // Report the same error regardless of worker order.
                        let mut first = first_error.lock().unwrap();
                        if first.as_ref().is_none_or(|(index, _)| k < *index) {
                            *first = Some((k, e));
                        }
                    }
                }
            }
        };
        if threads == 0 {
            stats.threads_used = ir::threads::run(nthreads, worker);
        } else {
            ir::threads::run_exactly(nthreads, worker);
        }
        if let Some((_, e)) = first_error.into_inner().unwrap() {
            return Err(e.into());
        }
    }
    stats.machine_insts = funcs.iter().map(|(_, cf)| cf.num_insts as usize).sum();
    Ok((funcs, stats))
}

/// Compiles every defined function of `module`, emitting them in `layout.order`
/// and marking cold functions with `CompiledFunction::cold = true` when `layout`
/// is supplied.
fn compile_functions_with_layout(
    isa: &dyn TargetIsa,
    module: &ir::Module,
    threads: usize,
    layout: Option<&forge_opt::pgo::PgoLayout>,
    fast: bool,
    relocatable_jump_tables: bool,
) -> Result<(Vec<(ir::FuncId, CompiledFunction)>, CompileStats), Error> {
    let work: Vec<(ir::FuncId, &ir::Function)> = match layout {
        Some(l) => l.order.iter().filter_map(|&id| module.body(id).map(|f| (id, f))).collect(),
        None => module.defined_funcs().collect(),
    };
    let sizes: Vec<usize> = work.iter().map(|(_, f)| f.num_live_insts()).collect();
    let cache = if layout.is_some() {
        None
    } else {
        isa.cache_features().and_then(|features| {
            ir::body_cache::FunctionCache::open(module, "codegen", || (isa.name(), &isa.triple().text, features, fast, relocatable_jump_tables))
        })
    };
    let decls = &module.decls;
    let result = compile_scheduled(work, &sizes, threads, fast, false, |id, f, ctx| {
        let mut cf = compile_one(isa, decls, layout, cache.as_ref(), relocatable_jump_tables, id, f, ctx)?;
        cf.cold = placed_cold(decls, layout, id);
        Ok(cf)
    })?;
    if let Some(c) = cache { c.publish(); }
    Ok(result)
}

/// Like [`compile_functions_with_layout`], but takes `module.bodies` up front
/// and drops each IR function body immediately after compiling it (and
/// updating any `FunctionCache` entry) so IR memory is freed during codegen
/// rather than held through object emission. `module.bodies` is left empty
/// even if compilation returns an error.
#[allow(clippy::too_many_arguments)]
fn compile_functions_with_layout_consuming(
    isa: &dyn TargetIsa,
    module: &mut ir::Module,
    threads: usize,
    layout: Option<&forge_opt::pgo::PgoLayout>,
    fast: bool,
    pgo_gen: bool,
    relocatable_jump_tables: bool,
    budget: usize,
) -> Result<(Vec<(ir::FuncId, CompiledFunction)>, CompileStats), Error> {
    let cache = if pgo_gen || layout.is_some() || module.defined_funcs().any(|(_, f)| f.layout.len() > budget)
    {
        None
    } else {
        isa.cache_features().and_then(|features| {
            ir::body_cache::FunctionCache::open(module, "codegen", || {
                (isa.name(), &isa.triple().text, features, fast, relocatable_jump_tables)
            })
        })
    };
    let mut bodies = std::mem::take(&mut module.bodies);
    let decls = &module.decls;
    let work: Vec<_> = match layout {
        Some(l) => {
            // Profile order can differ from FuncId order and contain imports.
            let mut slots: Vec<_> = bodies.iter_mut().map(|s| s.is_some().then_some(s)).collect();
            l.order.iter().filter_map(|&id| slots.get_mut(id.index())?.take().map(|slot| (id, slot))).collect()
        }
        None => bodies.iter_mut().enumerate()
            .filter_map(|(i, slot)| slot.is_some().then_some((ir::FuncId::new(i), slot)))
            .collect(),
    };
    let sizes: Vec<_> = work.iter().map(|(_, slot)| slot.as_ref().unwrap().num_live_insts()).collect();
    let result = compile_scheduled(work, &sizes, threads, fast, pgo_gen, |id, slot, ctx| {
        ctx.fast = fast || slot.as_ref().unwrap().layout.len() > budget;
        let compiled = compile_one(isa, decls, layout, cache.as_ref(), relocatable_jump_tables, id, slot.as_ref().unwrap(), ctx);
        *slot = None;
        let mut cf = compiled?;
        cf.cold = placed_cold(decls, layout, id);
        Ok(cf)
    })?;
    drop(bodies);
    release_free_pages();
    if let Some(c) = cache { c.publish(); }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn objects_carry_the_ir_payload() {
        let src = "func @f(i64) -> i64 export {\nblock0(x: i64):\n  return x\n}\n";
        let module = || ir::parse::parse_module(src).unwrap();
        let payload: Vec<u8> = (0..=255).cycle().take(1000).collect();
        for triple in ["aarch64-apple-darwin", "x86_64-unknown-linux-gnu", "aarch64-unknown-linux-gnu"] {
            let plain = CompileOptions { triple: triple.into(), ..Default::default() };
            assert_eq!(read_ir_payload(&compile_module(module(), &plain).unwrap()), None);
            let with = CompileOptions { ir_payload: Some(payload.clone()), ..plain };
            for object in [compile_module(module(), &with), compile_module_without_unwind_tables(module(), &with)] {
                assert_eq!(read_ir_payload(&object.unwrap()), Some(&payload[..]), "{triple}");
            }
        }
    }

    #[test]
    fn apple_ld_requires_a_native_driver_without_a_linker_override() {
        let uses = |mac, exe: &str, args: &[&str]| uses_apple_ld(mac, std::path::Path::new(exe), args.iter().copied());
        for exe in [
            "cc", "/usr/bin/clang", "/Xcode/Toolchains/usr/bin/cc", "/usr/bin/ld", "ld64",
            "gcc-15", "clang-21", "cc-15", "aarch64-apple-darwin-clang", "x86_64-apple-darwin-gcc-15",
            "aarch64-apple-darwin-cc", "/opt/bin/clang++-21",
        ] {
            assert!(uses(true, exe, &["-Wl,-dead_strip"]), "{exe}");
            assert!(!uses(false, exe, &[]), "{exe}");
            assert!(!uses(true, exe, &["-fuse-ld=/opt/ld64.lld"]), "{exe}");
        }
        for exe in [
            "zig", "zig-wrapper", "/tmp/zigcc-aarch64-apple-darwin-aeba.sh",
            "zigcc-x86_64-apple-darwin-1bd8.sh", "zig-cc", "cargo-zigbuild", "cargo-zigbuild-cc",
            "ld64.lld", "lld", "rust-lld", "custom-wrapper", "clang-wrapper",
        ] {
            assert!(!uses(true, exe, &[]), "{exe}");
        }
        for arg in ["-fuse-ld=lld", "-fuse-ld=/opt/ld64.lld", "--ld-path=/opt/ld64.lld", "-B/tools"] {
            assert!(!uses(true, "clang", &[arg]), "{arg}");
        }
        assert!(uses(true, "clang", &["--ld-path=/usr/bin/ld"]));
    }

    #[test]
    fn x86_elf_relocatable_switch_places_the_table_outside_the_function() {
        use object::{Object as _, ObjectSection as _, ObjectSymbol as _};
        let mut src = String::from("func @dispatch(i64, i64) -> i64 export {\nblock0(x: i64, y: i64):\n");
        let cases: Vec<_> = (0..12).map(|k| format!("{k}: block{}", k + 1)).collect();
        src += &format!("  switch x, block13 [{}]\n", cases.join(", "));
        for k in 1..=13 {
            src += &format!("block{k}:\n  c{k} = iconst.i64 {k}\n  r{k} = imul y, c{k}\n  return r{k}\n");
        }
        src += "}\n";
        for enabled in [false, true] {
            let opts = CompileOptions {
                triple: "x86_64-unknown-linux-gnu".into(),
                relocatable_jump_tables: enabled,
                ..Default::default()
            };
            let bytes = compile_module(ir::parse::parse_module(&src).unwrap(), &opts).unwrap();
            let obj = object::File::parse(&*bytes).unwrap();
            let text = obj.section_by_name(".text.dispatch").unwrap();
            let ro = obj.section_by_name(".rodata.dispatch");
            if !enabled {
                assert!(ro.is_none() && text.relocations().next().is_none());
                continue;
            }
            let ro = ro.unwrap();
            assert_eq!(ro.kind(), object::SectionKind::ReadOnlyData);
            assert_eq!((ro.size(), ro.relocations().count()), (12 * 4, 12));
            assert_eq!(obj.symbol_by_name("dispatch").unwrap().size(), text.size());
            assert_eq!(text.relocations().count(), 1);
            let (at, lea) = text.relocations().next().unwrap();
            assert_eq!(lea.addend(), -4);
            // RIP-relative lea r11 followed by a sign-extending dword load.
            let code = text.data().unwrap();
            assert_eq!(&code[at as usize - 3..at as usize], &[0x4c, 0x8d, 0x1d]);
            assert_eq!(code[at as usize + 5], 0x63);
            for (offset, r) in ro.relocations() {
                assert!((0..text.size() as i64).contains(&(r.addend() - offset as i64)));
            }
        }
        // The table points back into the code. With `section_groups` it goes
        // with the one function it is for, or it would keep the others.
        let opts = CompileOptions {
            triple: "x86_64-unknown-linux-gnu".into(),
            function_sections: false,
            section_groups: true,
            relocatable_jump_tables: true,
            fold_identical: false,
            ..Default::default()
        };
        let two = format!("{src}\n{}", src.replace("dispatch", "other"));
        let bytes = compile_module(ir::parse::parse_module(&two).unwrap(), &opts).unwrap();
        let obj = object::File::parse(&*bytes).unwrap();
        let targets = |section: &object::Section| {
            let mut to: Vec<_> = section
                .relocations()
                .map(|(_, r)| match r.target() {
                    object::RelocationTarget::Symbol(s) => obj.symbol_by_index(s).unwrap().section_index().unwrap(),
                    t => panic!("{t:?}"),
                })
                .collect();
            to.dedup();
            to
        };
        for name in ["dispatch", "other"] {
            let text = obj.symbol_by_name(name).unwrap().section_index().unwrap();
            let [table] = targets(&obj.section_by_index(text).unwrap())[..] else { panic!("{name}") };
            let table = obj.section_by_index(table).unwrap();
            assert_eq!((table.name(), table.size()), (Ok(".rodata"), 12 * 4), "{name}");
            assert_eq!(targets(&table), [text], "{name}");
        }
    }

    /// `syn` 2's `PrivateIter::advance_back_by` after inlining: `promote`
    /// left the `brif` condition an alias, `compact` mapped it to no value
    /// and the AArch64 lowering indexed its use counts with u32::MAX
    /// (`forge-aarch64/src/lower.rs`, the `Brif` arm). Compiles it end to
    /// end for both native targets at every optimizing level.
    #[test]
    fn syn_advance_back_by_compiles_on_every_target() {
        const IR: &str = r#"
func @advance_back_by(i64, i64) -> i64 export {
  deref_args 0 24
  noalias_args 0
block0(v0: i64, v1: i64):
  v2 = iconst.i64 0
  brif v1, block1, block7
block1:
  v3 = nonnull.i64 v1
  jump block2(v3)
block2(v4: i64):
  v5 = load.i64 notrap v0+16
  store notrap v2, v0+16
  brif v5, block5, block3
block3:
  v6 = load.i64 notrap v0+8
  v7 = load.i64 notrap v0
  v8 = nonnull.i64 v7
  v9 = icmp eq v6, v8
  brif v9, block6, block4
block4:
  v10 = nonnull.i64 v6
  v11 = iconst.i64 -320
  v12 = iadd v10, v11
  store notrap v12, v0+8
  jump block5
block5:
  v13 = nonnull.i64 v4
  v14 = iconst.i64 -1
  v15 = iadd v13, v14
  brif v15, block2(v15), block7
block6:
  v16 = nonnull.i64 v4
  return v16
block7:
  return v2
}
"#;
        for triple in ["arm64-apple-macosx11.0.0", "x86_64-apple-darwin"] {
            for opt_level in [OptLevel::O1, OptLevel::O2, OptLevel::O3] {
                let module = ir::parse::parse_module(IR).unwrap();
                let opts = CompileOptions {
                    triple: triple.to_string(),
                    opt_level,
                    verify: true,
                    threads: 1,
                    function_sections: false,
                    section_groups: false,
                    import_redirects: Vec::new(),
                    system_alloc: None,
                    forge_alloc: None,
                    private_statics: Vec::new(),
                    inline_policy: Default::default(),
                    tls: Default::default(),
                    eager_binding: false,
                    frame_pointers: Default::default(),
                    disable_redzone: false,
                    static_reloc: false,
                    no_unique_section_names: false,
                    fold_identical: true,
                    share_bodies: false,
                    pgo: PgoMode::Off,
                    fast_o0: false,
                    relocatable_jump_tables: false,
                    unwind_info: true,
                    ir_payload: None,
                };
                let object = compile_module(module, &opts).unwrap_or_else(|e| panic!("{triple} {opt_level:?}: {e}"));
                assert!(!object.is_empty());
            }
        }
    }

    #[test]
    fn allocator_fast_path_follows_only_known_system_redirects() {
        let sa = SystemAlloc { names: ["alloc", "dealloc", "resize"].map(str::to_owned), malloc_align: 1 };
        let redirects = [("dealloc".to_owned(), "rdl_dealloc".to_owned())];
        for (decl, args, pairs, expected) in [
            ("rdl_dealloc(i64, i64, i64)", "ptr, size, align", &redirects[..], "free"),
            ("rdl_dealloc(i64, i64, i64)", "ptr, size, align", &[][..], "rdl_dealloc"),
            // A same-shaped name with another argument type is not the shim's target.
            ("rdl_dealloc(i64, i64, f64)", "ptr, size, wide", &redirects[..], "rdl_dealloc"),
        ] {
            let mut m = ir::parse::parse_module(&format!(r#"
decl @{decl} import
func @f(i64, i64) export {{
block0(ptr: i64, cap: i64):
  align = iconst.i64 8
  wide = fconst.f64 0x4020000000000000
  size = imul cap, align
  call @rdl_dealloc({args})
  return
}}
"#)).unwrap();
            ir::verify::verify_module(&m).unwrap();
            call_system_allocator(&mut m, &sa, pairs);
            ir::verify::verify_module(&m).unwrap();
            let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
            let callee = f.layout_insts().find_map(|(_, i)| match *f.inst(i) {
                ir::InstData::Call { callee, .. } => Some(m.decls.func(callee).name.as_str()),
                _ => None,
            });
            assert_eq!(callee, Some(expected));
            assert_eq!(f.to_string().contains("imul "), expected != "free");
        }
    }

    #[test]
    fn allocator_fast_path_respects_existing_libc_declarations() {
        let source = r#"
decl @alloc(i64, i64) -> i64 import
decl @dealloc(i64, i64, i64) import
decl @resize(i64, i64, i64, i64) -> i64 import
func @f() export {
block0:
  v0 = iconst.i64 16
  v1 = call @alloc(v0, v0)
  v2 = call @resize(v1, v0, v0, v0)
  call @dealloc(v2, v0, v0)
  return
}
"#;
        let sa = SystemAlloc { names: ["alloc", "dealloc", "resize"].map(str::to_owned), malloc_align: 1 };
        for (additional, expected) in [
            ("", ["malloc", "realloc", "free"]),
            ("decl @malloc() import", ["alloc", "realloc", "free"]),
            ("decl @realloc(i64, i64) -> f64 import", ["malloc", "resize", "free"]),
            ("data @free local rodata align 1 = \"x\"", ["malloc", "realloc", "dealloc"]),
        ] {
            let mut m = ir::parse::parse_module(&format!("{additional}\n{source}")).unwrap();
            call_system_allocator(&mut m, &sa, &[]);
            ir::verify::verify_module(&m).unwrap();
            let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
            let calls: Vec<_> = f.layout_insts().filter_map(|(_, inst)| match *f.inst(inst) {
                ir::InstData::Call { callee, .. } => Some(m.decls.func(callee).name.as_str()),
                _ => None,
            }).collect();
            assert_eq!(calls, expected);
        }
    }

    /// An array's byte count `x << k` is a multiple of 16 only if the
    /// shift, masked to the width of `x`, is at least 4: an `i64` shifted by
    /// 64, or an `i32` by 32, is not shifted at all.
    #[test]
    fn allocator_fast_path_masks_shifts_by_value_width() {
        for (bits, shifts) in [
            (32, [(3, false), (4, true), (31, true), (32, false), (36, true), (64, false), (u64::MAX, true)]),
            (64, [(3, false), (4, true), (32, true), (63, true), (64, false), (68, true), (u64::MAX, true)]),
        ] {
            for (shift, meets) in shifts {
                assert_eq!(shift_meets_align(bits, shift, 16), meets, "i{bits} << {shift}");
                assert!(shift_meets_align(bits, shift, 1), "i{bits} << {shift}");
            }
        }
        // The calls a system allocator may take, with the size `16 << k`.
        let mut source = String::from("decl @alloc(i64, i64) -> i64 import\nfunc @f() export {\nblock0:\n  a = iconst.i64 16\n");
        for (k, shift) in [4, 32, 64].into_iter().enumerate() {
            source += &format!("  s{k} = iconst.i64 {shift}\n  z{k} = ishl a, s{k}\n  c{k} = call @alloc(z{k}, a)\n");
        }
        source += "  return\n}\n";
        let sa = SystemAlloc { names: ["alloc", "dealloc", "resize"].map(str::to_owned), malloc_align: 1 };
        let mut m = ir::parse::parse_module(&source).unwrap();
        call_system_allocator(&mut m, &sa, &[]);
        ir::verify::verify_module(&m).unwrap();
        let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
        let calls: Vec<_> = f.layout_insts().filter_map(|(_, inst)| match *f.inst(inst) {
            ir::InstData::Call { callee, .. } => Some(m.decls.func(callee).name.as_str()),
            _ => None,
        }).collect();
        assert_eq!(calls, ["malloc", "malloc", "alloc"]);
    }

    #[test]
    fn forge_allocator_static_size_class_and_kill_switches() {
        let source = r#"
decl @__rust_alloc(i64, i64) -> i64 import nounwind
decl @__rust_alloc_zeroed(i64, i64) -> i64 import nounwind
decl @__rust_dealloc(i64, i64, i64) import nounwind
decl @__rust_realloc(i64, i64, i64, i64) -> i64 import nounwind
func @f(i64) -> i64 export {
block0(dyn_n: i64):
  c0 = iconst.i64 0
  c28 = iconst.i64 28
  c32 = iconst.i64 32
  c8 = iconst.i64 8
  c792 = iconst.i64 792
  c65536 = iconst.i64 65536
  c131072 = iconst.i64 131072
  p0 = call @__rust_alloc(c32, c8)
  p1 = call @__rust_alloc(c792, c8)
  p2 = call @__rust_alloc(dyn_n, c8)
  p3 = call @__rust_alloc(c65536, c8)
  p4 = call @__rust_alloc_zeroed(c32, c8)
  p4_dyn = call @__rust_alloc_zeroed(dyn_n, c8)
  p4_big = call @__rust_alloc_zeroed(c65536, c8)
  p0_same = call @__rust_realloc(p0, c32, c8, c28)
  p5 = call @__rust_realloc(p0_same, c28, c8, c792)
  p5_shrunk = call @__rust_realloc(p5, c792, c8, c32)
  p3_big = call @__rust_realloc(p3, c65536, c8, c131072)
  p_zero = call @__rust_realloc(p4, c0, c8, c32)
  call @__rust_dealloc(p5_shrunk, c32, c8)
  call @__rust_dealloc(p1, dyn_n, c8)
  call @__rust_dealloc(p3_big, c131072, c8)
  call @__rust_dealloc(p2, c32, c8)
  call @__rust_dealloc(p4_dyn, dyn_n, c8)
  call @__rust_dealloc(p4_big, c65536, c8)
  return p_zero
}
"#;
        let names = [
            "__rust_alloc",
            "__rust_alloc_zeroed",
            "__rust_dealloc",
            "__rust_realloc",
        ]
        .map(str::to_owned);

        // Full lowering: constant small alloc/zalloc/dealloc/realloc -> *_class,
        // same-class small realloc -> elided, others -> __forge_v1_*.
        let fa = ForgeAlloc {
            names: names.clone(),
            layout_id: forge_allocator_core::LAYOUT_ID,
            allow_redirect: true,
            allow_fast_path: true,
        };
        let mut m = ir::parse::parse_module(source).unwrap();
        lower_forge_allocator(&mut m, &fa);
        ir::verify::verify_module(&m).unwrap();
        let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
        let calls: Vec<(&str, Vec<Option<i64>>)> = f
            .layout_insts()
            .filter_map(|(_, inst)| match *f.inst(inst) {
                ir::InstData::Call { callee, args } => {
                    let const_args = f
                        .list(args)
                        .iter()
                        .map(|&v| match f.value_inst_data(f.resolve(v)) {
                            Some(&ir::InstData::Iconst { imm, .. }) => Some(imm),
                            _ => None,
                        })
                        .collect();
                    Some((m.decls.func(callee).name.as_str(), const_args))
                }
                _ => None,
            })
            .collect();
        let c32_class = forge_allocator_core::size_class(32, 8).unwrap() as i64;
        let c792_class = forge_allocator_core::size_class(792, 8).unwrap() as i64;
        assert_eq!(calls[0], ("__forge_v1_alloc_class", vec![Some(c32_class)]));
        assert_eq!(calls[1], ("__forge_v1_alloc_class", vec![Some(c792_class)]));
        assert_eq!(calls[2].0, "__forge_v1_alloc");
        assert_eq!(calls[3].0, "__forge_v1_alloc");
        assert_eq!(calls[4], ("__forge_v1_alloc_zeroed_class", vec![Some(c32_class), Some(32)]));
        assert_eq!(calls[5].0, "__forge_v1_zalloc");
        assert_eq!(calls[6].0, "__forge_v1_zalloc");
        // Same-class realloc (32 -> 28, both class 3) was elided, so calls[7] is the cross-class growth.
        assert_eq!(
            calls[7],
            ("__forge_v1_realloc_class", vec![None, Some(c32_class), Some(c792_class), Some(28)])
        );
        // Cross-class shrink (792 -> 32) stays on generic __forge_v1_realloc so in-place shrink
        // and OOM-safe shrink fallback are preserved.
        assert_eq!(calls[8].0, "__forge_v1_realloc");
        // Large -> large (both None) and zero-sized realloc must never be elided.
        assert_eq!(calls[9].0, "__forge_v1_realloc");
        assert_eq!(calls[10].0, "__forge_v1_realloc");
        assert_eq!(calls[11], ("__forge_v1_free_class", vec![None, Some(c32_class)]));
        assert_eq!(calls[12].0, "__forge_v1_free_sized");
        assert_eq!(calls[13].0, "__forge_v1_free_sized");
        assert_eq!(calls[14], ("__forge_v1_free_class", vec![None, Some(c32_class)]));
        assert_eq!(calls[15].0, "__forge_v1_free_sized");
        assert_eq!(calls[16].0, "__forge_v1_free_sized");
        assert_eq!(calls.len(), 17);

        // FORGE_NO_ALLOC_FAST_PATH=1 disables *_class AND same-class realloc elision while keeping
        // direct __forge_v1_* redirects.
        let fa_no_fast = ForgeAlloc {
            names: names.clone(),
            layout_id: forge_allocator_core::LAYOUT_ID,
            allow_redirect: true,
            allow_fast_path: false,
        };
        let mut m2 = ir::parse::parse_module(source).unwrap();
        lower_forge_allocator(&mut m2, &fa_no_fast);
        ir::verify::verify_module(&m2).unwrap();
        let f2 = m2.body(m2.decls.func_by_name("f").unwrap()).unwrap();
        let names2: Vec<_> = f2
            .layout_insts()
            .filter_map(|(_, inst)| match *f2.inst(inst) {
                ir::InstData::Call { callee, .. } => Some(m2.decls.func(callee).name.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(names2.len(), 18, "same-class realloc must not be elided when fast path is off");
        assert!(!names2.iter().any(|n| n.contains("_class")));
        assert!(names2.iter().all(|n| n.starts_with("__forge_v1_")));

        // Hardened layout disables all *_class bypasses AND same-class realloc elision even if
        // allow_fast_path were set, keeping direct __forge_v1_* redirects so every operation goes
        // through full hardened validation.
        let fa_hardened = ForgeAlloc {
            names: names.clone(),
            layout_id: forge_allocator_core::LAYOUT_ID_HARDENED,
            allow_redirect: true,
            allow_fast_path: true,
        };
        let mut mh = ir::parse::parse_module(source).unwrap();
        lower_forge_allocator(&mut mh, &fa_hardened);
        ir::verify::verify_module(&mh).unwrap();
        let fh = mh.body(mh.decls.func_by_name("f").unwrap()).unwrap();
        let names_h: Vec<_> = fh
            .layout_insts()
            .filter_map(|(_, inst)| match *fh.inst(inst) {
                ir::InstData::Call { callee, .. } => Some(mh.decls.func(callee).name.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(
            names_h.len(),
            18,
            "hardened profile must not elide same-class realloc"
        );
        assert!(
            !names_h.iter().any(|n| n.contains("_class")),
            "hardened profile must not emit *_class bypasses: {names_h:?}"
        );
        assert!(names_h.iter().all(|n| n.starts_with("__forge_v1_")));

        // FORGE_NO_ALLOC_REDIRECT=1 keeps everything going through __rust_*.
        let fa_no_redir = ForgeAlloc {
            names,
            layout_id: forge_allocator_core::LAYOUT_ID,
            allow_redirect: false,
            allow_fast_path: false,
        };
        let mut m3 = ir::parse::parse_module(source).unwrap();
        lower_forge_allocator(&mut m3, &fa_no_redir);
        ir::verify::verify_module(&m3).unwrap();
        let f3 = m3.body(m3.decls.func_by_name("f").unwrap()).unwrap();
        let names3: Vec<_> = f3
            .layout_insts()
            .filter_map(|(_, inst)| match *f3.inst(inst) {
                ir::InstData::Call { callee, .. } => Some(m3.decls.func(callee).name.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(names3.len(), 18);
        assert!(names3.iter().all(|n| n.starts_with("__rust_")));
    }

    #[test]
    fn forge_allocator_same_class_realloc_under_invoke_is_not_elided() {
        let source = r#"
decl @__rust_alloc(i64, i64) -> i64 import
decl @__rust_alloc_zeroed(i64, i64) -> i64 import
decl @__rust_dealloc(i64, i64, i64) import
decl @__rust_realloc(i64, i64, i64, i64) -> i64 import
func @f(i64) -> i64 export {
block0(p: i64):
  c32 = iconst.i64 32
  c8 = iconst.i64 8
  c28 = iconst.i64 28
  p_same = call @__rust_realloc(p, c32, c8, c28)
  invoke block1, unwind block2
block1:
  return p_same
block2:
  lp = landingpad
  return lp
}
"#;
        let fa = ForgeAlloc {
            names: [
                "__rust_alloc",
                "__rust_alloc_zeroed",
                "__rust_dealloc",
                "__rust_realloc",
            ]
            .map(str::to_owned),
            layout_id: forge_allocator_core::LAYOUT_ID,
            allow_redirect: true,
            allow_fast_path: true,
        };
        let mut m = ir::parse::parse_module(source).unwrap();
        lower_forge_allocator(&mut m, &fa);
        ir::verify::verify_module(&m).unwrap();
        let f = m.body(m.decls.func_by_name("f").unwrap()).unwrap();
        let calls: Vec<&str> = f
            .layout_insts()
            .filter_map(|(_, inst)| match *f.inst(inst) {
                ir::InstData::Call { callee, .. } => Some(m.decls.func(callee).name.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(
            calls,
            vec!["__forge_v1_realloc"],
            "same-class realloc preceding an Invoke must not be elided"
        );
    }

    #[test]
    fn pgo_b3_b4_emits_valid_macho_and_elf_objects_with_cold_split_sections() {
        use object::{Object as _, ObjectSection as _, ObjectSymbol as _};

        let ir = r#"
decl @ext_work(i64) -> i64 import
func @hot_entry(i64, i8) -> i64 export {
block0(x: i64, cold_flag: i8):
  brif cold_flag, block1, block2
block1:
  k1 = iconst.i64 3
  a1 = iadd x, k1
  a2 = imul a1, k1
  a3 = bxor a2, x
  a4 = iadd a3, a1
  a5 = imul a4, k1
  a6 = isub a5, x
  a7 = iadd a6, a3
  a8 = bxor a7, a5
  a9 = iadd a8, k1
  a10 = imul a9, a2
  a11 = iadd a10, a4
  return a11
block2:
  r = call @ext_work(x)
  return r
}
"#;
        let base_mod = ir::parse::parse_module(ir).unwrap();
        let f = base_mod.defined_funcs().next().unwrap().1;
        let hash = ir::pgo::cfg_hash(f);
        let mst = forge_opt::pgo::CfgMst::build(f);
        // Synthesize MST counters matching 1000 executions of block0 -> block2, 0 of block1.
        let mut counters = vec![0u64; mst.num_counters as usize];
        for e in &mst.edges {
            if let Some(ci) = e.counter_idx
                && ((e.src == mst.v_root && e.dst == 0)
                    || (e.src == 0 && mst.rpo[e.dst] == f.layout[2])
                    || (e.dst == mst.v_root && mst.rpo[e.src] == f.layout[2]))
            {
                counters[ci as usize] = 1000;
            }
        }
        let profile = std::sync::Arc::new(ir::pgo::PgoProfile::from_entries(vec![ir::pgo::FuncProfile {
            name: "hot_entry".into(),
            cfg_hash: hash,
            num_blocks: mst.rpo.len() as u32,
            num_counters: mst.num_counters,
            counters,
        }]));

        for triple in ["arm64-apple-macosx11.0.0", "x86_64-unknown-linux-gnu", "aarch64-unknown-linux-gnu"] {
            let opts = CompileOptions {
                triple: triple.to_string(),
                opt_level: OptLevel::O3,
                verify: true,
                threads: 1,
                pgo: PgoMode::Use(profile.clone()),
                ..Default::default()
            };
            let bytes = compile_module(base_mod.clone(), &opts)
                .unwrap_or_else(|e| panic!("PGO compile failed for {triple}: {e}"));
            let obj = object::File::parse(&*bytes).unwrap();
            let mut found_hot = false;
            let mut found_cold_split = false;
            for sym in obj.symbols() {
                let Ok(name) = sym.name() else { continue };
                let Some(sec_idx) = sym.section_index() else { continue };
                let sec_name = obj.section_by_index(sec_idx).unwrap().name().unwrap();
                if name == "hot_entry" || name == "_hot_entry" {
                    found_hot = true;
                    if triple.contains("apple") {
                        assert_eq!(sec_name, "__text");
                    } else {
                        assert!(sec_name.starts_with(".text") && !sec_name.starts_with(".text.unlikely"));
                    }
                }
                if name.contains("hot_entry.cold.") {
                    found_cold_split = true;
                    if triple.contains("apple") {
                        assert_eq!(sec_name, "__text_cold", "{triple}: {name} in {sec_name}");
                    } else {
                        assert!(sec_name.starts_with(".text.unlikely."), "{triple}: {name} in {sec_name}");
                    }
                }
            }
            assert!(found_hot, "{triple}: missing hot_entry");
            assert!(found_cold_split, "{triple}: expected outlined hot_entry.cold.* in cold section");
        }
    }

    /// Every `<f>.cold.<N>` of an object has a function `<f>` in the same
    /// object, and only `<f>` enters it (what BOLT expects of the name),
    /// whatever inlining, merging and folding did to the functions.
    #[test]
    fn pgo_cold_fragments_have_a_parent_that_alone_enters_them() {
        use object::{Object as _, ObjectSection as _, ObjectSymbol as _};

        // Other operations for another `k`: not one function with a parameter.
        let cold = |k: u32| {
            let mut s = format!("block1:\n  k1 = iconst.i64 {k}\n  a1 = iadd x, k1\n");
            for i in 2..14 {
                s += &format!("  a{i} = {} a{}, {}\n", if k >> (i % 6) & 1 == 0 { "imul" } else { "bxor" }, i - 1, ["k1", "x"][i % 2]);
            }
            s + "  call @report(a13)\n  return a13\n"
        };
        let function = |name: &str, attrs: &str, k: u32, hot: &str| {
            format!("func @{name}(i64, i8) -> i64 {attrs} {{\nblock0(x: i64, fail: i8):\n  brif fail, block1, block2\n{}block2:\n{hot}}}\n", cold(k))
        };
        let work = |k: u32| format!("  c = iconst.i64 {k}\n  y = imul x, c\n  r = call @work(y)\n  return r\n");
        let call = |callee: &str| format!("  r = call @{callee}(x, fail)\n  return r\n");
        let ir = [
            "unwind\ndecl @work(i64) -> i64 import\ndecl @report(i64) import\n".to_string(),
            // The same cold code in two functions with other hot code.
            function("left", "export", 3, &work(5)),
            function("right", "export", 3, &work(7)),
            // Inlined in both callers, and gone.
            function("inner", "local alwaysinline", 11, &work(9)),
            function("outer_a", "export", 13, &call("inner")),
            function("outer_b", "export", 17, &call("inner")),
            // Two functions that become one.
            function("_RNvC3foo4twinCs_3bar", "local noinline", 19, &work(21)),
            function("_RNvC3foo4twinCs_3baz", "local noinline", 19, &work(21)),
            function("twins_a", "export", 23, &call("_RNvC3foo4twinCs_3bar")),
            function("twins_b", "export", 29, &call("_RNvC3foo4twinCs_3baz")),
            // Its symbol is shortened in a whole program.
            function("_RNvC3foo5aloneCs_3bar", "local noinline", 31, &work(33)),
            function("lone", "export", 37, &call("_RNvC3foo5aloneCs_3bar")),
        ]
        .concat();
        let mut module = ir::parse::parse_module(&ir).unwrap_or_else(|e| panic!("{e}\n{ir}"));
        // The functions ran 1000 times without entering `block1`.
        let profile = std::sync::Arc::new(ir::pgo::PgoProfile::from_entries(
            module
                .defined_funcs()
                .map(|(id, f)| {
                    let mst = forge_opt::pgo::CfgMst::build(f);
                    let mut counters = vec![0u64; mst.num_counters as usize];
                    for e in &mst.edges {
                        let is_cold = |b: usize| b != mst.v_root && mst.rpo[b] == f.layout[1];
                        if let Some(ci) = e.counter_idx
                            && !is_cold(e.src)
                            && !is_cold(e.dst)
                        {
                            counters[ci as usize] = 1000;
                        }
                    }
                    ir::pgo::FuncProfile {
                        name: module.decls.func(id).name.clone(),
                        cfg_hash: ir::pgo::cfg_hash(f),
                        num_blocks: mst.rpo.len() as u32,
                        num_counters: mst.num_counters,
                        counters,
                    }
                })
                .collect(),
        ));

        for (triple, whole_program, post_opt) in [
            ("x86_64-unknown-linux-gnu", false, false),
            ("x86_64-unknown-linux-gnu", true, false),
            ("x86_64-unknown-linux-gnu", true, true),
            ("aarch64-unknown-linux-gnu", true, false),
            ("x86_64-apple-darwin", true, false),
            ("aarch64-apple-darwin", true, false),
        ] {
            let what = format!("{triple} whole_program={whole_program} post_opt={post_opt}");
            module.decls.whole_program = whole_program;
            let opts = CompileOptions {
                triple: triple.to_string(),
                opt_level: OptLevel::O3,
                verify: true,
                threads: 1,
                fold_identical: true,
                pgo: PgoMode::Use(profile.clone()),
                ..Default::default()
            };
            let mut hook = |_: &ir::Module| {};
            let hook: Option<&mut dyn FnMut(&ir::Module)> = if post_opt { Some(&mut hook) } else { None };
            let (bytes, _) = compile_module_hooked(module.clone(), &opts, hook).unwrap_or_else(|e| panic!("{what}: {e}"));
            let obj = object::File::parse(&*bytes).unwrap();
            let functions: Vec<_> = obj
                .symbols()
                .filter(|s| !matches!(s.kind(), object::SymbolKind::Section | object::SymbolKind::File))
                .filter_map(|s| {
                    let name = s.name().unwrap();
                    let name = if triple.contains("apple") { name.strip_prefix('_').unwrap_or(name) } else { name };
                    let sec = obj.section_by_index(s.section_index()?).unwrap();
                    sec.name().unwrap().contains("text").then(|| (name.to_string(), sec.index(), s.address()))
                })
                .collect();
            let mut fragments = 0;
            let mut own = 0;
            for (name, sec, addr) in &functions {
                own += usize::from(name.contains(".forge_cold."));
                let Some((parent, _)) = ir::cold_fragment_name(name) else {
                    assert!(!name.contains(".cold"), "{what}: {name}");
                    continue;
                };
                fragments += 1;
                assert!(functions.iter().any(|f| f.0 == parent), "{what}: {name} has no parent in {functions:?}");
                let mut entered = 0;
                for from in obj.sections().filter(|s| s.name().unwrap().contains("text")) {
                    for (at, r) in from.relocations() {
                        let object::RelocationTarget::Symbol(target) = r.target() else { continue };
                        let target = obj.symbol_by_index(target).unwrap();
                        if (target.section_index(), target.address()) == (Some(*sec), *addr) {
                            let at = at + from.address();
                            let source = functions.iter().filter(|f| f.1 == from.index() && f.2 <= at).max_by_key(|f| f.2).unwrap();
                            assert_eq!(source.0, parent, "{what}: {name} is entered from {}", source.0);
                            entered += 1;
                        }
                    }
                }
                assert!(entered > 0, "{what}: nothing enters {name}");
            }
            assert!(fragments >= 4, "{what}: {functions:?}");
            // The cold code of `left` and `right` is one function.
            assert!(own >= 1, "{what}: {functions:?}");
            assert!(!functions.iter().any(|f| f.0.starts_with("inner")), "{what}: {functions:?}");
            let alone = if whole_program { "_RNvC3foo5alone.cold.0" } else { "_RNvC3foo5aloneCs_3bar.cold.0" };
            assert!(functions.iter().any(|f| f.0 == alone), "{what}: {functions:?}");
        }
    }

    #[test]
    fn post_opt_pgo_respects_inline_policy_for_splitting_and_switch_peeling() {
        use object::{Object, ObjectSymbol};
        let ir = r#"
decl @ext_work(i64) -> i64 import
decl @arm0(i32) -> i32 import
decl @arm1(i32) -> i32 import
decl @arm2(i32) -> i32 import
decl @arm3(i32) -> i32 import
decl @arm4(i32) -> i32 import
decl @arm_def(i32) -> i32 import
func @hot_entry(i64, i8) -> i64 export {
block0(x: i64, fail: i8):
  brif fail, block1, block2
block1:
  k1 = iconst.i64 3
  a1 = iadd x, k1
  a2 = imul a1, k1
  a3 = bxor a2, x
  a4 = iadd a3, a1
  a5 = imul a4, k1
  a6 = isub a5, x
  a7 = iadd a6, a3
  a8 = bxor a7, a5
  a9 = iadd a8, k1
  a10 = imul a9, a2
  a11 = iadd a10, a4
  return a11
block2:
  r = call @ext_work(x)
  return r
}
func @hot_dispatch(i32) -> i32 export {
block0(tag: i32):
  switch tag, block6 [0: block1, 1: block2, 2: block3, 3: block4, 4: block5]
block1:
  r1 = call @arm0(tag)
  return r1
block2:
  r2 = call @arm1(tag)
  return r2
block3:
  r3 = call @arm2(tag)
  return r3
block4:
  r4 = call @arm3(tag)
  return r4
block5:
  r5 = call @arm4(tag)
  return r5
block6:
  r6 = call @arm_def(tag)
  return r6
}
"#;
        let base_mod = ir::parse::parse_module(ir).unwrap();

        let split_fid = base_mod.decls.func_by_name("hot_entry").unwrap();
        let split_fn = base_mod.body(split_fid).unwrap();
        let split_mst = forge_opt::pgo::CfgMst::build(split_fn);
        let mut split_counters = vec![0u64; split_mst.num_counters as usize];
        for e in &split_mst.edges {
            if let Some(ci) = e.counter_idx
                && ((e.src == split_mst.v_root && e.dst == 0)
                    || (e.src == 0 && split_mst.rpo[e.dst] == split_fn.layout[2])
                    || (e.dst == split_mst.v_root && split_mst.rpo[e.src] == split_fn.layout[2]))
            {
                split_counters[ci as usize] = 1000;
            }
        }

        let sw_fid = base_mod.decls.func_by_name("hot_dispatch").unwrap();
        let sw_fn = base_mod.body(sw_fid).unwrap();
        let sw_mst = forge_opt::pgo::CfgMst::build(sw_fn);
        let mut sw_block_counts = vec![0u64; sw_fn.blocks.len()];
        for (layout_i, cnt) in [(0, 1000), (1, 20), (2, 200), (3, 30), (4, 700), (5, 25), (6, 25)] {
            sw_block_counts[sw_fn.layout[layout_i].index()] = cnt;
        }
        let mut sw_counters = vec![0u64; sw_mst.num_counters as usize];
        for e in &sw_mst.edges {
            let Some(ci) = e.counter_idx else { continue };
            sw_counters[ci as usize] = if e.src == sw_mst.v_root && e.dst == 0 {
                1000
            } else if e.src == 0 {
                sw_block_counts[sw_mst.rpo[e.dst].index()]
            } else if e.dst == sw_mst.v_root {
                sw_block_counts[sw_mst.rpo[e.src].index()]
            } else {
                0
            };
        }

        let profile = std::sync::Arc::new(ir::pgo::PgoProfile::from_entries(vec![
            ir::pgo::FuncProfile {
                name: "hot_entry".into(),
                cfg_hash: ir::pgo::cfg_hash(split_fn),
                num_blocks: split_mst.rpo.len() as u32,
                num_counters: split_mst.num_counters,
                counters: split_counters,
            },
            ir::pgo::FuncProfile {
                name: "hot_dispatch".into(),
                cfg_hash: ir::pgo::cfg_hash(sw_fn),
                num_blocks: sw_mst.rpo.len() as u32,
                num_counters: sw_mst.num_counters,
                counters: sw_counters,
            },
        ]));

        // Pass an `after_inline` hook to force the post-opt PGO path.
        let run_hooked = |inline_policy: InlinePolicy| -> (bool, bool) {
            let opts = CompileOptions {
                triple: "x86_64-unknown-linux-gnu".to_string(),
                opt_level: OptLevel::O2,
                inline_policy,
                verify: true,
                threads: 1,
                relocatable_jump_tables: true,
                pgo: PgoMode::Use(profile.clone()),
                ..Default::default()
            };
            let mut hook = |_: &ir::Module| {};
            let (bytes, _) = compile_module_hooked(base_mod.clone(), &opts, Some(&mut hook))
                .unwrap_or_else(|e| panic!("hooked PGO compile failed for {inline_policy:?}: {e}"));
            let obj = object::File::parse(&*bytes).unwrap();
            let has_cold_split = obj
                .symbols()
                .filter_map(|s| s.name().ok())
                .any(|n| n.contains("hot_entry.cold."));
            // With `relocatable_jump_tables: true`, an unpeeled 5-case dense switch
            // emits `.rodata.hot_dispatch`; peeling 2 dominant cases leaves 3 cases
            // and eliminates the jump table section.
            let has_jump_table = obj.section_by_name(".rodata.hot_dispatch").is_some();
            (has_cold_split, !has_jump_table)
        };

        assert_eq!(
            run_hooked(InlinePolicy::Default),
            (true, true),
            "post-opt PGO at Default must split hot_entry and peel hot_dispatch"
        );
        assert_eq!(
            run_hooked(InlinePolicy::Size),
            (true, false),
            "post-opt PGO at Size (-Os) must still split hot_entry and skip peeling hot_dispatch"
        );
        assert_eq!(
            run_hooked(InlinePolicy::MinSize),
            (false, false),
            "post-opt PGO at MinSize (-Oz) must skip both splitting and switch peeling"
        );
    }

    /// `wasm32-wasip2` (WASI 0.2, whose link makes a component) has the
    /// wasm32 backend of `wasm32-wasip1`: same ABI, same relocatable
    /// objects. The lookup is what `rustc_codegen_forge` checks a session's
    /// target with.
    #[test]
    fn wasm32_wasip2_has_the_wasm_backend() {
        use codegen::{Arch, OperatingSystem as Os};
        for triple in ["wasm32-wasip2", "wasm32-unknown-wasip2"] {
            let t = Triple::parse(triple).unwrap();
            assert_eq!((t.arch, t.os), (Arch::Wasm32, Os::Wasi), "{triple}");
        }
        for triple in ["wasm32-wasip2", "wasm32-wasip1", "wasm32-wasip1-threads", "wasm32-unknown-unknown"] {
            let isa = lookup_isa(triple).unwrap_or_else(|e| panic!("{triple}: {e}"));
            assert_eq!(isa.triple().arch, Arch::Wasm32, "{triple}");
        }
        // A target without a backend is told the list, which names it.
        let e = lookup_isa("aarch64-unknown-none").err().expect("no bare-metal backend").to_string();
        assert!(e.contains("wasm32-wasip1, wasm32-wasip1-threads, wasm32-wasip2)"), "{e}");

        const IR: &str = "ptr32\nfunc @add(i32, i32) -> i32 export {\nblock0(v0: i32, v1: i32):\n  v2 = iadd v0, v1\n  return v2\n}\n";
        let object = |triple: &str| {
            let opts = CompileOptions { triple: triple.to_string(), verify: true, threads: 1, ..Default::default() };
            compile_module(ir::parse::parse_module(IR).unwrap(), &opts).unwrap()
        };
        let p2 = object("wasm32-wasip2");
        // A relocatable core module (the linker makes the component), and
        // the same one as for WASI 0.1.
        assert_eq!(&p2[..8], b"\0asm\x01\x00\x00\x00");
        assert_eq!(p2, object("wasm32-wasip1"));
    }

    #[test]
    fn non_pgo_cold_and_noreturn_functions_emit_to_cold_text_section() {
        use object::{Object, ObjectSection, ObjectSymbol};
        const IR: &str = r#"
func @hot_fn(i64) -> i64 export {
block0(x: i64):
  k = iconst.i64 1
  r = iadd x, k
  return r
}
func @cold_fn(i64) -> i64 export cold {
block0(x: i64):
  k = iconst.i64 2
  r = iadd x, k
  return r
}
func @nr_fn(i64) export noreturn {
block0(x: i64):
  k = iconst.i64 3
  r = iadd x, k
  trap 1
}
"#;
        let m = ir::parse::parse_module(IR).unwrap();
        for triple in ["x86_64-unknown-linux-gnu", "x86_64-apple-darwin", "aarch64-apple-darwin"] {
            let opts = CompileOptions { triple: triple.to_string(), opt_level: OptLevel::O3, verify: true, threads: 1, ..Default::default() };
            let bytes = compile_module(m.clone(), &opts).unwrap();
            let obj = object::File::parse(&*bytes).unwrap();
            let mut saw_hot = false;
            let mut saw_cold = false;
            let mut saw_nr = false;
            for sym in obj.symbols() {
                let Ok(name) = sym.name() else { continue };
                let Some(sec_idx) = sym.section_index() else { continue };
                let sec_name = obj.section_by_index(sec_idx).unwrap().name().unwrap();
                if name == "hot_fn" || name == "_hot_fn" {
                    saw_hot = true;
                    if triple.contains("apple") {
                        assert_eq!(sec_name, "__text");
                    } else {
                        assert!(sec_name.starts_with(".text") && !sec_name.starts_with(".text.unlikely"), "{sec_name}");
                    }
                }
                if name == "cold_fn" || name == "_cold_fn" {
                    saw_cold = true;
                    if triple.contains("apple") {
                        assert_eq!(sec_name, "__text_cold", "{sec_name}");
                    } else {
                        assert!(sec_name.starts_with(".text.unlikely."), "{sec_name}");
                    }
                }
                if name == "nr_fn" || name == "_nr_fn" {
                    saw_nr = true;
                    if triple.contains("apple") {
                        assert_eq!(sec_name, "__text_cold", "{sec_name}");
                    } else {
                        assert!(sec_name.starts_with(".text.unlikely."), "{sec_name}");
                    }
                }
            }
            assert!(saw_hot && saw_cold && saw_nr, "{triple}: missing symbols");
        }
    }

    #[test]
    fn layout_cold_placement_controls_fetch_padding_without_shifting_hot_layout() {
        fn loop_fn(name: &str, attrs: &str) -> String {
            format!(
                "func @{name}(i64, i64) -> i64 export{attrs} {{\nblock0(n: i64, x: i64):\n  z = iconst.i64 0\n  one = iconst.i64 1\n  jump block1(z, x)\nblock1(i: i64, acc: i64):\n  c = icmp ult i, n\n  brif c, block2, block3\nblock2:\n  a = iadd acc, i\n  next = iadd i, one\n  jump block1(next, a)\nblock3:\n  return acc\n}}\n"
            )
        }
        let m = ir::parse::parse_module(&format!("{}{}", loop_fn("hot_fn", ""), loop_fn("cold_fn", " cold"))).unwrap();
        ir::verify::verify_module(&m).unwrap();
        let ids: Vec<_> = m.defined_funcs().map(|(id, _)| id).collect();
        for triple in ["x86_64-unknown-linux-gnu", "x86_64-apple-darwin"] {
            let isa = lookup_isa(triple).unwrap();
            // Padding skips only where cold text is link-isolated from hot
            // text (Mach-O `__text_cold`); on ELF shrinking cold functions
            // would shift hot ones (rust-lld interleaves `.text.unlikely.*`).
            let elf = triple.contains("linux");
            let align = |funcs: &[(ir::FuncId, CompiledFunction)], name: &str| {
                let id = m.decls.func_by_name(name).unwrap();
                let (_, cf) = funcs.iter().find(|(fid, _)| *fid == id).unwrap();
                (cf.align, cf.cold)
            };

            // Without a layout, cold/noreturn declarations route to the cold
            // section; only isolated formats shrink the padding.
            let (plain, _) = compile_functions_with_layout(&*isa, &m, 1, None, false, false).unwrap();
            assert!(align(&plain, "hot_fn").0 >= 16, "{triple}");
            let (a, cold) = align(&plain, "cold_fn");
            assert!(cold, "{triple}: cold_fn routes to the cold section");
            if elf {
                assert!(a >= 16, "{triple}: ELF keeps cold fetch padding");
            } else {
                assert_eq!(a, 4, "{triple}");
            }

            // A layout that keeps a cold-declared function in hot `.text` (as
            // pinned-hot or unmatched PGO does) must not shrink its alignment:
            // that would shift every following hot function's fetch offsets.
            let all_hot = forge_opt::pgo::PgoLayout { order: ids.clone(), is_cold: vec![false; ids.len()] };
            let (pinned, _) = compile_functions_with_layout(&*isa, &m, 1, Some(&all_hot), false, false).unwrap();
            assert!(align(&pinned, "cold_fn").0 >= 16, "{triple}: hot placement was shrunk");
            assert!(!align(&pinned, "cold_fn").1);

            // Conversely a layout that places an ordinary function in a cold
            // section gets the same placement and (outside ELF) padding skip.
            let mut is_cold = vec![false; ids.len()];
            is_cold[m.decls.func_by_name("hot_fn").unwrap().index()] = true;
            let placed = forge_opt::pgo::PgoLayout { order: ids.clone(), is_cold };
            let (cold, _) = compile_functions_with_layout(&*isa, &m, 1, Some(&placed), false, false).unwrap();
            let (a, c) = align(&cold, "hot_fn");
            assert!(c, "{triple}");
            if elf {
                assert!(a >= 16, "{triple}");
            } else {
                assert_eq!(a, 4, "{triple}");
            }
        }
    }

    #[test]
    fn cold_function_padding_does_not_shift_hot_text_bytes() {
        use object::{Object as _, ObjectSection as _, ObjectSymbol as _};
        fn loop_fn(name: &str, attrs: &str) -> String {
            format!(
                "func @{name}(i64, i64) -> i64 export{attrs} {{\nblock0(n: i64, x: i64):\n  z = iconst.i64 0\n  one = iconst.i64 1\n  jump block1(z, x)\nblock1(i: i64, acc: i64):\n  c = icmp ult i, n\n  brif c, block2, block3\nblock2:\n  a = iadd acc, i\n  next = iadd i, one\n  jump block1(next, a)\nblock3:\n  return acc\n}}\n"
            )
        }
        let opts = CompileOptions {
            triple: "x86_64-unknown-linux-gnu".into(),
            opt_level: OptLevel::O3,
            verify: true,
            threads: 1,
            function_sections: false,
            fold_identical: false,
            ..Default::default()
        };
        let hot_only = ir::parse::parse_module(&loop_fn("hot_fn", "")).unwrap();
        let with_cold = ir::parse::parse_module(&format!("{}{}", loop_fn("hot_fn", ""), loop_fn("cold_fn", " cold"))).unwrap();
        let hot_obj = compile_module(hot_only, &opts).unwrap();
        let cold_obj = compile_module(with_cold, &opts).unwrap();
        let (a, b) = (object::File::parse(&*hot_obj).unwrap(), object::File::parse(&*cold_obj).unwrap());
        let sec = |o: &object::File<'_>, name: &str| -> (Vec<u8>, u64) {
            let s = o.section_by_name(name).unwrap();
            (s.data().unwrap().to_vec(), o.symbols().find(|sym| sym.name().ok() == Some("hot_fn")).unwrap().address())
        };
        let (hot_a, addr_a) = sec(&a, ".text");
        let (hot_b, addr_b) = sec(&b, ".text");
        assert_eq!((hot_a, addr_a), (hot_b, addr_b), "cold function shifted hot .text");
        let cold_sec = b.section_by_name(".text.unlikely.").expect("cold section");
        assert!(cold_sec.size() > 0);
        // Shrinking a cold function must not change the cold section's
        // alignment either: rust-lld places input sections at their natural
        // alignment, so a smaller `.text.unlikely.` alignment would shift
        // every following section (see the fetch-padding gate).
        assert!(cold_sec.align() >= 16, "cold section lost its fetch padding alignment: {}", cold_sec.align());
        assert_eq!(cold_sec.align(), b.section_by_name(".text").unwrap().align());
    }

    #[test]
    fn noreturn_functions_route_cold_but_keep_fetch_padding() {
        fn loop_fn(name: &str, attrs: &str) -> String {
            format!(
                "func @{name}(i64, i64) export{attrs} {{\nblock0(n: i64, x: i64):\n  z = iconst.i64 0\n  one = iconst.i64 1\n  jump block1(z, x)\nblock1(i: i64, acc: i64):\n  c = icmp ult i, n\n  brif c, block2, block3\nblock2:\n  a = iadd acc, i\n  next = iadd i, one\n  jump block1(next, a)\nblock3:\n  trap 1\n}}\n"
            )
        }
        let m = ir::parse::parse_module(&format!("{}{}", loop_fn("plain_fn", ""), loop_fn("nr_fn", " noreturn"))).unwrap();
        ir::verify::verify_module(&m).unwrap();
        for triple in ["x86_64-unknown-linux-gnu", "x86_64-apple-darwin"] {
            let isa = lookup_isa(triple).unwrap();
            let (funcs, _) = compile_functions_with_layout(&*isa, &m, 1, None, false, false).unwrap();
            let get = |name: &str| {
                let id = m.decls.func_by_name(name).unwrap();
                &funcs.iter().find(|(fid, _)| *fid == id).unwrap().1
            };
            let (plain, nr) = (get("plain_fn"), get("nr_fn"));
            assert!(!plain.cold, "{triple}");
            assert!(nr.cold, "{triple}: noreturn keeps its cold-section routing");
            assert!(nr.align >= 16, "{triple}: noreturn lost fetch padding");
            assert_eq!(nr.code, plain.code, "{triple}: only placement may differ for a `-> !` loop");
        }
    }

    #[test]
    fn pgo_zero_without_layout_keeps_fetch_padding_for_non_cold_function() {
        // Without a layout a PGO-zero plain function is placed in hot
        // `.text`, so it must keep hot fetch padding; only `cold`-declared
        // functions skip padding there.
        let ir = "func @plain_fn(i64, i64) -> i64 export {\nblock0(n: i64, x: i64):\n  z = iconst.i64 0\n  one = iconst.i64 1\n  jump block1(z, x)\nblock1(i: i64, acc: i64):\n  c = icmp ult i, n\n  brif c, block2, block3\nblock2:\n  a = iadd acc, i\n  next = iadd i, one\n  jump block1(next, a)\nblock3:\n  return acc\n}\n";
        let mk = |pgo: Option<u64>| {
            let mut m = ir::parse::parse_module(ir).unwrap();
            ir::verify::verify_module(&m).unwrap();
            let id = m.decls.func_by_name("plain_fn").unwrap();
            m.bodies[id.index()].as_mut().unwrap().pgo_entry_count = pgo;
            let isa = lookup_isa("x86_64-apple-darwin").unwrap();
            let (funcs, _) = compile_functions_with_layout(&*isa, &m, 1, None, false, false).unwrap();
            let (_, cf) = &funcs[0];
            (cf.align, cf.cold)
        };
        let zero = mk(Some(0));
        assert!(zero.0 >= 16, "base align kept: {zero:?}");
        assert!(!zero.1, "PGO zero alone must not make a plain function cold-placed");
    }

    #[test]
    fn fast_o0_preserves_debug_lines_and_colors_large_stack_frames() {
        // Function with debug locations and >4 KiB of sequential non-overlapping
        // stack slots so fast -O0 keeps line tables intact and still colors large frames.
        let mut ir = String::from(
            "debug \"forge\" \"unit\" \"/src\"\ndfile \"demo.rs\"\ndfunc @big_frame \"big_frame\" 0 1\nfunc @big_frame(i64) -> i64 export {\n",
        );
        for i in 0..8 {
            ir.push_str(&format!("  ss{i} = slot 1024 align 8\n"));
        }
        ir.push_str("block0(x: i64):\n");
        let mut acc = "x".to_string();
        for i in 0..8 {
            let line = 10 + i;
            ir.push_str(&format!(
                "  loc 0 {line} 1\n  lifetime_start ss{i}\n  p{i} = stack_addr ss{i}\n  store {acc}, p{i}\n  v{i} = load.i64 p{i}\n  lifetime_end ss{i}\n"
            ));
            acc = format!("v{i}");
        }
        ir.push_str(&format!("  loc 0 30 1\n  return {acc}\n}}\n"));

        let module = ir::parse::parse_module(&ir).unwrap();
        let isa = lookup_isa("aarch64-apple-darwin").unwrap();
        let mut fast_ctx = codegen::CodegenContext::new();
        fast_ctx.fast = true;
        let mut full_ctx = codegen::CodegenContext::new();
        let func = module.body(ir::FuncId(0)).unwrap();

        let fast_cf = isa.compile_function(&module.decls, func, &mut fast_ctx).unwrap();
        let full_cf = isa.compile_function(&module.decls, func, &mut full_ctx).unwrap();
        assert!(!fast_cf.code.is_empty());
        assert!(!fast_cf.lines.is_empty(), "fast -O0 must preserve debug line entries");
        let fast_lines: Vec<u32> = fast_cf.lines.iter().map(|&(_, raw)| ir::unpack_loc(raw).1).collect();
        assert!(
            fast_lines.contains(&10) && fast_lines.contains(&30),
            "fast -O0 line entries must cover entry and return lines: {fast_lines:?}"
        );
        // Sequential 8 x 1024-byte slots (>4 KiB total) must still be colored
        // into ~1 KiB, producing the same compact unwind/frame size as full -O0.
        assert_eq!(fast_cf.unwind, full_cf.unwind);
        let sub_sp_bytes = fast_cf.code.as_chunks::<4>().0.iter().take(6).find_map(|&c| {
            let inst = u32::from_le_bytes(c);
            // `sub sp, sp, #imm12` (unshifted): bits [31:22]=0b1101000100, rn=31, rd=31.
            ((inst & 0xffc0_03ff) == 0xd100_03ff).then_some((inst >> 10) & 0xfff)
        });
        assert!(
            sub_sp_bytes.is_some_and(|b| b <= 2048),
            "fast -O0 must still color >4 KiB frames into a single <=2 KiB sub sp, got {sub_sp_bytes:?}"
        );

        // CompileOptions::fast_o0 toggles cleanly for both true and false at O0.
        for fast_o0 in [true, false] {
            let opts = CompileOptions {
                triple: "aarch64-apple-darwin".to_string(),
                opt_level: OptLevel::O0,
                verify: true,
                threads: 1,
                fast_o0,
                ..Default::default()
            };
            let bytes = compile_module(module.clone(), &opts).unwrap();
            assert!(!bytes.is_empty());
        }
    }

    #[test]
    fn fast_o0_disabled_treats_empty_and_zero_as_unset() {
        assert!(!fast_o0_disabled_value(None));
        assert!(!fast_o0_disabled_value(Some("")));
        assert!(!fast_o0_disabled_value(Some("0")));
        assert!(fast_o0_disabled_value(Some("1")));
        assert!(fast_o0_disabled_value(Some("yes")));
    }

    #[test]
    fn fast_o0_x86_64_preserves_lines_large_frames_and_o1_plus_byte_identity() {
        let mut ir = String::from(
            "debug \"forge\" \"unit\" \"/src\"\ndfile \"demo.rs\"\ndfunc @big_x86 \"big_x86\" 0 1\nfunc @big_x86(i64, i64) -> i64 export {\n",
        );
        for i in 0..8 {
            ir.push_str(&format!("  ss{i} = slot 1024 align 8\n"));
        }
        ir.push_str("block0(x: i64, y: i64):\n");
        let mut acc = "x".to_string();
        for i in 0..8 {
            let line = 10 + i;
            ir.push_str(&format!(
                "  loc 0 {line} 1\n  lifetime_start ss{i}\n  p{i} = stack_addr ss{i}\n  store {acc}, p{i}\n  v{i} = load.i64 p{i}\n  lifetime_end ss{i}\n"
            ));
            acc = format!("v{i}");
        }
        ir.push_str(&format!(
            "  loc 0 30 1\n  s = ishl {acc}, y\n  d = sdiv s, y\n  r = iadd d, y\n  return r\n}}\n"
        ));

        let module = ir::parse::parse_module(&ir).unwrap();
        for triple in ["x86_64-unknown-linux-gnu", "x86_64-apple-darwin"] {
            let isa = lookup_isa(triple).unwrap();
            let func = module.body(ir::FuncId(0)).unwrap();
            let mut fast_ctx = codegen::CodegenContext::new();
            fast_ctx.fast = true;
            let mut full_ctx = codegen::CodegenContext::new();

            let fast_cf = isa.compile_function(&module.decls, func, &mut fast_ctx).unwrap();
            let full_cf = isa.compile_function(&module.decls, func, &mut full_ctx).unwrap();
            assert!(!fast_cf.code.is_empty(), "{triple}: empty code");
            let fast_lines: Vec<u32> = fast_cf.lines.iter().map(|&(_, raw)| ir::unpack_loc(raw).1).collect();
            assert!(
                fast_lines.contains(&10) && fast_lines.contains(&30),
                "{triple}: fast -O0 line entries must cover entry and return lines: {fast_lines:?}"
            );

            // Reusing the same CodegenContext from fast=true back to fast=false
            // must produce byte-identical output to a fresh fast=false context.
            fast_ctx.fast = false;
            let reset_cf = isa.compile_function(&module.decls, func, &mut fast_ctx).unwrap();
            assert_eq!(reset_cf.code, full_cf.code, "{triple}: stale fast state leaked into full mode");
            assert_eq!(reset_cf.unwind, full_cf.unwind, "{triple}: stale unwind state leaked");

            // At O0, fast_o0 compiles cleanly for both true and false.
            for fast_o0 in [true, false] {
                let opts = CompileOptions {
                    triple: triple.to_string(),
                    opt_level: OptLevel::O0,
                    verify: true,
                    threads: 1,
                    fast_o0,
                    ..Default::default()
                };
                let bytes = compile_module(module.clone(), &opts).unwrap();
                assert!(!bytes.is_empty(), "{triple} fast_o0={fast_o0}");
            }

            // Above O0, fast_o0 is ignored so objects are 100% byte-identical.
            for level in [OptLevel::O1, OptLevel::O2, OptLevel::O3] {
                let mut opts = CompileOptions {
                    triple: triple.to_string(),
                    opt_level: level,
                    verify: true,
                    threads: 1,
                    fast_o0: false,
                    ..Default::default()
                };
                let obj_false = compile_module(module.clone(), &opts).unwrap();
                opts.fast_o0 = true;
                let obj_true = compile_module(module.clone(), &opts).unwrap();
                assert_eq!(obj_false, obj_true, "{triple} {level:?}: fast_o0 must not perturb O1+ output");
            }
        }
    }

    /// Two functions with the same body keep their own code at O0 and O1, and
    /// share it from O2 on (`-Copt-level=s` and `z` are O2 with a size
    /// policy), as rustc runs MergeFunctions. Identical constants share one
    /// copy at O1 too.
    #[test]
    fn identical_functions_fold_only_from_o2() {
        use object::{Object as _, ObjectSymbol as _};
        const IR: &str = r#"
data @__forge_alloc.1 local rodata align 1 = "identical constant"
data @__forge_alloc.2 local rodata align 1 = "identical constant"
func @first(i64) -> i64 export noinline {
block0(x: i64):
  k = iconst.i64 1234567
  y = imul x, k
  return y
}
func @second(i64) -> i64 export noinline {
block0(x: i64):
  k = iconst.i64 1234567
  y = imul x, k
  return y
}
func @texts(ptr) export {
block0(p: ptr):
  a = symbol_addr @__forge_alloc.1
  b = symbol_addr @__forge_alloc.2
  store.ptr a, p+0
  store.ptr b, p+8
  return
}
"#;
        for triple in ["x86_64-unknown-linux-gnu", "aarch64-unknown-linux-gnu", "aarch64-apple-darwin"] {
            for (opt_level, inline_policy, folds) in [
                (OptLevel::O0, InlinePolicy::Default, false),
                (OptLevel::O1, InlinePolicy::Default, false),
                (OptLevel::O2, InlinePolicy::Default, true),
                (OptLevel::O2, InlinePolicy::Size, true),
                (OptLevel::O2, InlinePolicy::MinSize, true),
                (OptLevel::O3, InlinePolicy::Default, true),
            ] {
                let opts = CompileOptions { triple: triple.into(), opt_level, inline_policy, verify: true, threads: 1, ..Default::default() };
                let bytes = compile_module(ir::parse::parse_module(IR).unwrap(), &opts).unwrap();
                let file = object::File::parse(&*bytes).unwrap();
                let place = |name: &str| {
                    let s = file.symbols().find(|s| s.name().is_ok_and(|n| n.trim_start_matches('_') == name)).unwrap();
                    (s.section_index().unwrap(), s.address())
                };
                let what = format!("{triple} {opt_level:?} {inline_policy:?}");
                assert_eq!(place("first") == place("second"), folds, "{what}: functions");
                let texts = bytes.windows(18).filter(|w| w == b"identical constant").count();
                assert_eq!(texts, if opt_level == OptLevel::O0 { 2 } else { 1 }, "{what}: constants");
            }
        }
    }

    fn build_large_test_module(with_debug: bool) -> ir::Module {
        let mut src = String::new();
        if with_debug {
            src.push_str("debug \"forge\" \"unit.rs\" \"/src\"\ndfile \"unit.rs\"\n");
            for i in 0..24 {
                src.push_str(&format!("dfunc @f{i} \"f{i}\" 0 {}\n", 10 + i));
            }
        }
        src.push_str("data @table export rodata align 8 zero 8 reloc 0 @f0\n");
        for i in 0..24 {
            let attr = if i == 23 { " cold" } else { "" };
            src.push_str(&format!("func @f{i}(i64, i64) -> i64 export{attr} {{\nblock0(x: i64, y: i64):\n"));
            let mut acc = "x".to_string();
            // ~120 live instructions per function (~2880 total) so multi-threaded codegen runs >1 worker.
            for step in 0..40 {
                let c = (i * 41 + step + 3) as i64;
                if with_debug && step % 10 == 0 {
                    src.push_str(&format!("  loc 0 {} 1\n", 10 + i + step));
                }
                src.push_str(&format!(
                    "  k{step} = iconst.i64 {c}\n  a{step} = iadd {acc}, k{step}\n  b{step} = bxor a{step}, y\n"
                ));
                acc = format!("b{step}");
            }
            src.push_str(&format!("  return {acc}\n}}\n"));
        }
        ir::parse::parse_module(&src).unwrap()
    }

    #[test]
    fn parallel_codegen_reports_the_first_error_in_output_order() {
        for threads in [1, 2] {
            let work = vec![(ir::FuncId::new(9), "first"), (ir::FuncId::new(3), "second")];
            let failure = compile_scheduled(work, &[1, 4000], threads, false, false, |_, name, _| {
                Err(CodegenError::Invalid(name.into()))
            }).unwrap_err();
            assert_eq!(failure.0, "invalid input: first");
        }
    }

    #[test]
    fn consuming_codegen_preserves_profile_order_around_an_import() {
        let mut m = build_large_test_module(false);
        let mut order: Vec<_> = m.defined_funcs().map(|(id, _)| id).collect();
        order.reverse();
        let imported = order[2];
        m.bodies[imported.index()] = None;
        m.decls.funcs[imported.index()].linkage = ir::Linkage::Import;
        let mut is_cold = vec![false; m.decls.funcs.len()];
        is_cold[order[4].index()] = true;
        let profile = forge_opt::pgo::PgoLayout { order, is_cold };
        let isa = lookup_isa("aarch64-apple-darwin").unwrap();
        let (expected, _) = compile_functions_with_layout(&*isa, &m, 1, Some(&profile), false, false).unwrap();
        let (actual, stats) = compile_functions_with_layout_consuming(&*isa, &mut m, 2, Some(&profile), false, false, false, usize::MAX).unwrap();
        assert!(m.bodies.is_empty());
        assert_eq!(stats.threads_used, 2);
        assert_eq!(actual.len(), expected.len());
        assert_eq!(actual.len() + 1, profile.order.len());
        for ((id, cf), (expected_id, reference)) in actual.iter().zip(&expected) {
            assert_eq!(id, expected_id);
            assert_eq!(cf.code, reference.code);
            assert_eq!(cf.cold, profile.is_cold[id.index()]);
        }
    }

    #[test]
    fn consuming_compile_drops_bodies_and_matches_non_consuming_byte_for_byte() {
        for with_debug in [false, true] {
            let base = build_large_test_module(with_debug);
            for triple in [
                "x86_64-unknown-linux-gnu",
                "aarch64-unknown-linux-gnu",
                "x86_64-apple-darwin",
                "aarch64-apple-darwin",
            ] {
                let isa = lookup_isa(triple).unwrap();
                let obj_opts = forge_object::ObjectOptions {
                    unwind_info: true,
                    fold_identical: true,
                    ..Default::default()
                };

                let (borrowed_1, stats_b1) = compile_functions(&*isa, &base, 1).unwrap();
                let expected_obj = forge_object::write_object(isa.triple(), &base.decls, &borrowed_1, &obj_opts).unwrap();
                assert_eq!(stats_b1.threads_used, 1);

                for threads in [1usize, 4usize] {
                    let mut m_consuming = base.clone();
                    let (consumed, stats_c) = compile_functions_consuming(&*isa, &mut m_consuming, threads).unwrap();
                    assert!(
                        m_consuming.bodies.is_empty(),
                        "{triple} dbg={with_debug} threads={threads}: IR bodies must be dropped during consuming codegen"
                    );
                    assert_eq!(stats_c.functions, stats_b1.functions);
                    assert_eq!(stats_c.ir_insts, stats_b1.ir_insts);
                    assert_eq!(stats_c.machine_insts, stats_b1.machine_insts);
                    if threads > 1 {
                        assert!(stats_c.threads_used > 1, "{triple}: test module must exercise multi-threaded codegen");
                    }

                    let consumed_obj = forge_object::write_object(isa.triple(), &m_consuming.decls, &consumed, &obj_opts).unwrap();
                    assert_eq!(
                        consumed_obj, expected_obj,
                        "{triple} dbg={with_debug} threads={threads}: consuming compile differed from non-consuming"
                    );

                    let mut streamed_obj = Vec::new();
                    forge_object::write_object_to(isa.triple(), &m_consuming.decls, &consumed, &obj_opts, &mut streamed_obj).unwrap();
                    assert_eq!(
                        streamed_obj, expected_obj,
                        "{triple} dbg={with_debug} threads={threads}: streamed object differed from buffered"
                    );
                }

                // End-to-end compile_module vs compile_module_to (1 thread and 4 threads).
                let opts_1 = CompileOptions {
                    triple: triple.to_string(),
                    opt_level: OptLevel::O2,
                    threads: 1,
                    ..Default::default()
                };
                let opts_4 = CompileOptions { threads: 4, ..opts_1.clone() };
                let buffered_1 = compile_module(base.clone(), &opts_1).unwrap();
                let mut streamed_1 = Vec::new();
                let stats_s1 = compile_module_to(base.clone(), &opts_1, &mut streamed_1).unwrap();
                let mut streamed_4 = Vec::new();
                let stats_s4 = compile_module_to(base.clone(), &opts_4, &mut streamed_4).unwrap();
                assert_eq!(streamed_1, buffered_1, "{triple} dbg={with_debug}: compile_module_to(1) != compile_module(1)");
                assert_eq!(streamed_4, buffered_1, "{triple} dbg={with_debug}: compile_module_to(4) != compile_module(1)");
                assert_eq!(stats_s1.code_bytes, stats_s4.code_bytes);
            }
        }
    }

    #[test]
    fn consuming_compile_with_cgu_body_cache_matches_fresh_and_streamed() {
        let dir = std::env::temp_dir().join(format!("forge-consuming-cache-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let cache_opts = ir::body_cache::BodyCacheOptions {
            allow_non_whole_program: true,
            allow_debug: true,
            min_funcs: 1,
            min_insts: 1,
            verify: true,
        };
        for with_debug in [false, true] {
            let base = build_large_test_module(with_debug);
            for threads in [1usize, 4usize] {
                let opts = CompileOptions {
                    triple: "x86_64-unknown-linux-gnu".to_string(),
                    opt_level: OptLevel::O2,
                    threads,
                    ..Default::default()
                };
                let cache_path = dir.join(format!("dbg{with_debug}-t{threads}.fcache"));

                // Cold cache fill via streaming compile_module_to.
                let mut cold_streamed = Vec::new();
                let (cold_res, _) = ir::body_cache::with_body_cache_opts(Some(cache_path.clone()), cache_opts, || {
                    compile_module_to(base.clone(), &opts, &mut cold_streamed)
                });
                cold_res.unwrap();

                // Warm cache hit via streaming compile_module_to (FORGE_CGU_CACHE=1 path).
                let mut warm_streamed = Vec::new();
                let (warm_res, warm_stats) = ir::body_cache::with_body_cache_opts(Some(cache_path.clone()), cache_opts, || {
                    compile_module_to(base.clone(), &opts, &mut warm_streamed)
                });
                warm_res.unwrap();
                assert!(
                    warm_stats.codegen.hits > 0,
                    "dbg={with_debug} threads={threads}: expected codegen cache hits on warm run"
                );

                // Warm cache hit via buffered compile_module_hooked + fresh compare (FORGE_CGU_CACHE=verify path).
                let (verify_cached_res, _) = ir::body_cache::with_body_cache_opts(Some(cache_path.clone()), cache_opts, || {
                    compile_module_hooked(base.clone(), &opts, None)
                });
                let (verify_cached, _) = verify_cached_res.unwrap();
                let (fresh, _) = ir::body_cache::with_body_cache(None, || {
                    compile_module_hooked(base.clone(), &opts, None)
                })
                .unwrap();

                assert_eq!(cold_streamed, fresh, "dbg={with_debug} threads={threads}: cold streamed != fresh");
                assert_eq!(warm_streamed, fresh, "dbg={with_debug} threads={threads}: warm streamed != fresh");
                assert_eq!(verify_cached, fresh, "dbg={with_debug} threads={threads}: verify cached != fresh");
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn unwind_info_option_controls_eh_frame_emission() {
        use object::{Object, ObjectSection};
        let ir = "func @id(i64) -> i64 export {\nblock0(x: i64):\n  return x\n}\n";
        for unwind_info in [true, false] {
            let module = ir::parse::parse_module(ir).unwrap();
            let opts = CompileOptions {
                triple: "x86_64-unknown-linux-gnu".to_string(),
                opt_level: OptLevel::O2,
                verify: true,
                threads: 1,
                unwind_info,
                ..Default::default()
            };
            let bytes = compile_module(module, &opts).unwrap();
            let file = object::File::parse(&*bytes).unwrap();
            let has_eh = file.sections().any(|s| s.name() == Ok(".eh_frame"));
            assert_eq!(has_eh, unwind_info, "expected .eh_frame={unwind_info}");
        }
    }

    #[test]
    fn inline_policy_propagates_opt_size_before_optimization() {
        use object::{Object, ObjectSection, ObjectSymbol};

        // Both functions divide by non-pow2 constant 10. `udiv_plain` starts
        // with `opt_size == None` (just like `rustc_codegen_forge` passes for
        // the root crate's own functions); `udiv_minsize` starts with
        // `opt_size z` (simulating a `-Oz` LTO dependency in a mixed build).
        let src = r#"
func @udiv_plain(i64) -> i64 export {
block0(x: i64):
  ten = iconst.i64 10
  q = udiv x, ten
  return q
}
func @udiv_minsize(i64) -> i64 export {
  opt_size z
block0(x: i64):
  ten = iconst.i64 10
  q = udiv x, ten
  return q
}
"#;
        let base_mod = ir::parse::parse_module(src).unwrap();
        assert_eq!(
            base_mod.body(base_mod.decls.func_by_name("udiv_plain").unwrap()).unwrap().opt_size,
            ir::OptSize::None
        );
        assert_eq!(
            base_mod.body(base_mod.decls.func_by_name("udiv_minsize").unwrap()).unwrap().opt_size,
            ir::OptSize::MinSize
        );

        let inspect_fn = |m: &ir::Module, name: &str| -> (ir::OptSize, bool, bool) {
            let id = m.decls.func_by_name(name).unwrap();
            let f = m.body(id).unwrap();
            let has_udiv = f
                .layout_insts()
                .any(|(_, i)| matches!(f.inst(i), ir::InstData::Binary { op: ir::BinaryOp::Udiv, .. }));
            let has_umulhi = f
                .layout_insts()
                .any(|(_, i)| matches!(f.inst(i), ir::InstData::Binary { op: ir::BinaryOp::Umulhi, .. }));
            (f.opt_size, has_udiv, has_umulhi)
        };

        let aarch64_has_udiv_and_umulh = |obj_bytes: &[u8], sym_name: &str| -> (bool, bool) {
            let obj = object::File::parse(obj_bytes).unwrap();
            let sym = obj
                .symbols()
                .find(|s| s.name().ok() == Some(sym_name))
                .unwrap_or_else(|| panic!("missing symbol {sym_name}"));
            let sec = obj.section_by_index(sym.section_index().unwrap()).unwrap();
            let data = sec.data().unwrap();
            let start = (sym.address() - sec.address()) as usize;
            let end = if sym.size() > 0 { start + sym.size() as usize } else { data.len() };
            let code = &data[start..end];
            let mut has_udiv = false;
            let mut has_umulh = false;
            for &chunk in code.as_chunks::<4>().0 {
                let word = u32::from_le_bytes(chunk);
                // AArch64 64-bit UDIV Xd, Xn, Xm
                if (word & 0xffe0_fc00) == 0x9ac0_0800 {
                    has_udiv = true;
                }
                // AArch64 64-bit UMULH Xd, Xn, Xm
                if (word & 0xffe0_fc00) == 0x9bc0_7c00 {
                    has_umulh = true;
                }
            }
            (has_udiv, has_umulh)
        };

        let run_hooked = |inline_policy: InlinePolicy, speed: bool| {
            let opts = CompileOptions {
                triple: "aarch64-unknown-linux-gnu".to_string(),
                opt_level: OptLevel::O2,
                inline_policy,
                verify: true,
                threads: 1,
                ..Default::default()
            };
            let mut plain_ir = None;
            let mut minsize_ir = None;
            let mut hook = |m: &ir::Module| {
                plain_ir = Some(inspect_fn(m, "udiv_plain"));
                minsize_ir = Some(inspect_fn(m, "udiv_minsize"));
            };
            let mut m = base_mod.clone();
            let id = m.decls.func_by_name("udiv_plain").unwrap();
            m.bodies[id.index()].as_mut().unwrap().opt_speed = speed;
            let (obj_bytes, _) = compile_module_hooked(m, &opts, Some(&mut hook)).unwrap();
            (
                plain_ir.unwrap(),
                minsize_ir.unwrap(),
                aarch64_has_udiv_and_umulh(&obj_bytes, "udiv_plain"),
                aarch64_has_udiv_and_umulh(&obj_bytes, "udiv_minsize"),
            )
        };

        // InlinePolicy::MinSize (-Oz): stamps MinSize before optimize(), so
        // instcombine keeps scalar `udiv` by 10 instead of expanding to magic
        // multiply (in both early IR and final machine code).
        let (plain_ir, minsize_ir, plain_mc, minsize_mc) = run_hooked(InlinePolicy::MinSize, false);
        assert_eq!(plain_ir, (ir::OptSize::MinSize, true, false), "MinSize must keep udiv in early IR");
        assert_eq!(minsize_ir, (ir::OptSize::MinSize, true, false));
        assert_eq!(plain_mc, (true, false), "MinSize must emit hardware udiv instead of umulh");
        assert_eq!(minsize_mc, (true, false));

        // InlinePolicy::Default: leaves per-function opt_size untouched, so
        // `udiv_plain` expands to magic multiply (`umulhi` / `umulh`) while
        // `udiv_minsize` preserves its per-function `MinSize` and keeps `udiv`.
        let (plain_ir, minsize_ir, plain_mc, minsize_mc) = run_hooked(InlinePolicy::Default, false);
        assert_eq!(plain_ir, (ir::OptSize::None, false, true), "Default must expand udiv by 10 to umulhi");
        assert_eq!(minsize_ir, (ir::OptSize::MinSize, true, false), "Default must preserve per-function MinSize");
        assert_eq!(plain_mc, (false, true), "Default must emit magic multiply umulh for udiv_plain");
        assert_eq!(minsize_mc, (true, false), "Default must keep hardware udiv for udiv_minsize");

        // InlinePolicy::Size (-Os): upgrades `None` to `Size` while preserving
        // stricter per-function `MinSize` (`max(Size, MinSize) == MinSize`).
        let (plain_ir, minsize_ir, plain_mc, minsize_mc) = run_hooked(InlinePolicy::Size, false);
        assert_eq!(plain_ir, (ir::OptSize::Size, false, true), "Size upgrades None to Size and keeps magic multiply");
        assert_eq!(minsize_ir, (ir::OptSize::MinSize, true, false), "Size must preserve stricter per-function MinSize");
        assert_eq!(plain_mc, (false, true));
        assert_eq!(minsize_mc, (true, false));

        // An explicit speed override survives both propagation points in an
        // -Oz module. The other body still gets the size pipeline.
        let (fast_ir, small_ir, fast_mc, small_mc) = run_hooked(InlinePolicy::MinSize, true);
        assert_eq!(fast_ir, (ir::OptSize::None, false, true));
        assert_eq!(small_ir, (ir::OptSize::MinSize, true, false));
        assert_eq!((fast_mc, small_mc), ((false, true), (true, false)));

        // Deferred library compilation must also propagate `InlinePolicy::MinSize`
        // before early optimization so serialized LTO bitcode keeps `udiv`.
        let deferred_opts = CompileOptions {
            triple: "aarch64-unknown-linux-gnu".to_string(),
            opt_level: OptLevel::O2,
            inline_policy: InlinePolicy::MinSize,
            verify: true,
            threads: 1,
            ..Default::default()
        };
        let mut deferred_plain = None;
        let mut deferred_hook = |m: &ir::Module| {
            deferred_plain = Some(inspect_fn(m, "udiv_plain"));
        };
        compile_module_deferred(
            base_mod,
            &deferred_opts,
            &mut deferred_hook,
            "__forge_deferred_native_code_test",
        )
        .unwrap();
        assert_eq!(
            deferred_plain.unwrap(),
            (ir::OptSize::MinSize, true, false),
            "compile_module_deferred at MinSize must stamp opt_size and keep udiv before early opt"
        );
    }
}
