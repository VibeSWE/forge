//! The Forge backend API used by the driver. With the `backend` feature
//! disabled, a stub with the same API is used (lets the frontend be
//! type-checked while the backend crates are being worked on).

#[cfg(feature = "backend")]
pub(crate) use forge::{CompileOptions, FramePointers, InlinePolicy, OptLevel, PgoMode, SystemAlloc, TlsModel, TlsOptions, compile_module, compile_module_deferred_with_marker, deferred_symbol, DEFERRED_SYMBOL_PREFIX, compile_module_hooked, ir, phase_times, enable_phase_times};

/// The WebAssembly 2.0 features Forge's wasm32 code needs, and which of
/// them a build's flags leave on.
#[cfg(feature = "backend")]
pub(crate) use forge_wasm::features as wasm_features;

/// The object of wasm32 assembly that only defines tags, or `None` for the
/// system assembler.
#[cfg(feature = "backend")]
pub(crate) use forge_wasm::tag_asm::assemble as assemble_wasm_tags;

/// Whether Forge has a backend for the LLVM-style `triple`.
#[cfg(feature = "backend")]
pub(crate) fn check_target(triple: &str) -> Result<(), String> {
    forge::lookup_isa(triple).map(|_| ()).map_err(|e| e.to_string())
}

#[cfg(not(feature = "backend"))]
mod stub {
    pub(crate) use forge_ir as ir;

    #[derive(Copy, Clone, Debug)]
    pub(crate) enum OptLevel {
        O0,
        O1,
        O2,
        O3,
    }

    #[derive(Copy, Clone, Debug)]
    pub(crate) enum InlinePolicy {
        Default,
        ShareCallees,
        Size,
        MinSize,
    }

    #[derive(Clone, Debug, Default)]
    pub(crate) enum PgoMode {
        #[default]
        Off,
        Gen { output_path: String, atomic: bool },
        Use(std::sync::Arc<ir::pgo::PgoProfile>),
    }

    #[derive(Clone, Debug)]
    pub(crate) struct CompileOptions {
        pub triple: String,
        pub opt_level: OptLevel,
        pub verify: bool,
        pub threads: usize,
        pub function_sections: bool,
        pub private_statics: Vec<String>,
        pub import_redirects: Vec<(String, String)>,
        pub inline_policy: InlinePolicy,
        pub system_alloc: Option<SystemAlloc>,
        pub tls: TlsOptions,
        pub frame_pointers: FramePointers,
        pub disable_redzone: bool,
        pub static_reloc: bool,
        pub no_unique_section_names: bool,
        pub fold_identical: bool,
        pub pgo: PgoMode,
        pub fast_o0: bool,
        pub relocatable_jump_tables: bool,
        pub unwind_info: bool,
    }

    #[derive(Copy, Clone, Debug, Default)]
    pub(crate) enum TlsModel {
        #[default]
        GeneralDynamic,
        LocalDynamic,
        InitialExec,
        LocalExec,
    }

    #[derive(Copy, Clone, Debug, Default)]
    pub(crate) enum FramePointers {
        Always,
        #[default]
        NonLeaf,
        MayOmit,
    }

    #[derive(Copy, Clone, Debug, Default)]
    pub(crate) struct TlsOptions {
        pub shared: bool,
        pub local_definitions: bool,
        pub model: TlsModel,
    }

    #[derive(Clone)]
    pub(crate) struct SystemAlloc {
        pub names: [String; 3],
        pub malloc_align: u64,
    }

    impl std::fmt::Debug for SystemAlloc {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("SystemAlloc")
                .field("names", &self.names)
                .field("malloc_align", &self.malloc_align)
                .finish()
        }
    }

    pub(crate) fn check_target(_triple: &str) -> Result<(), String> {
        Ok(())
    }

    /// Without the wasm32 backend, all assembly is the system assembler's.
    pub(crate) fn assemble_wasm_tags(_text: &str) -> Option<Vec<u8>> {
        None
    }

    /// Without the wasm32 backend, no feature of its own can be missing.
    pub(crate) mod wasm_features {
        pub(crate) struct Resolved;

        impl Resolved {
            pub(crate) fn has(&self, _feature: &str) -> bool {
                true
            }

            pub(crate) fn missing(&self) -> Option<&'static str> {
                None
            }
        }

        pub(crate) fn resolve<'a>(_cpu: &str, _feature_lists: impl IntoIterator<Item = &'a str>) -> Resolved {
            Resolved
        }
    }

    pub(crate) fn compile_module_hooked(
        _m: ir::Module,
        _o: &CompileOptions,
        _after_inline: Option<&mut dyn FnMut(&ir::Module)>,
    ) -> Result<(Vec<u8>, ()), String> {
        // Lets every CGU be lowered (and verified); linking will fail.
        Ok((Vec::new(), ()))
    }

    pub(crate) fn compile_module(_m: ir::Module, _o: &CompileOptions) -> Result<Vec<u8>, String> {
        Ok(Vec::new())
    }

    pub(crate) fn phase_times() -> (std::time::Duration, std::time::Duration) {
        Default::default()
    }

    pub(crate) fn enable_phase_times() {}

    pub(crate) const DEFERRED_SYMBOL_PREFIX: &str = "__forge_deferred_native_code_";

    pub(crate) fn deferred_symbol(_: &std::path::Path, _: Option<&str>) -> Option<String> { None }

    pub(crate) fn compile_module_deferred_with_marker(
        _m: ir::Module,
        _o: &CompileOptions,
        _after_inline: &mut dyn FnMut(&ir::Module) -> Result<String, String>,
    ) -> Result<Vec<u8>, String> {
        Ok(Vec::new())
    }
}
#[cfg(not(feature = "backend"))]
pub(crate) use stub::*;
